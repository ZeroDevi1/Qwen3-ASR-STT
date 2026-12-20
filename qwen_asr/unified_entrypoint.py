"""Single-container, single-port supervisor for Qwen3-ASR + Integrated GPU Diarization.

Startup sequence (when both ENABLE_ASR=1 and ENABLE_DIARIZATION=1):
1. Start the isolated diarization worker subprocess on 127.0.0.1:${DIARIZATION_INTERNAL_PORT}
   and wait until /health/ready returns 200 (all ONNX sessions loaded & warmed up, fixed VRAM locked).
2. Start the unified ASR + Gateway process on ${HOST}:${PORT}, which exposes:
   - /v1/audio/transcriptions, /v1/models, /health/live, /health/ready
   - /v1/audio/diarization (proxied to diarization worker)
   - /diarization/{health,snapshot,finish,file,abandon} (proxied to diarization worker)
3. Monitor both processes:
   - If the diarization worker crashes unexpectedly, restart ONLY the diarization worker with backoff
     while keeping the vLLM ASR engine online.
   - Forward SIGTERM/SIGINT cleanly to all child processes.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _wait_http_ready(url: str, proc: subprocess.Popen[bytes], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    return False


def _terminate_process(proc: subprocess.Popen[bytes] | None, name: str, grace_s: float = 15.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"[unified] Stopping {name} (pid={proc.pid})", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        print(f"[unified] Force killing {name} (pid={proc.pid})", flush=True)
        proc.kill()
        proc.wait(timeout=5.0)


def _spawn_diarization(host: str, port: int) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "qwen_asr.diarization.server:create_diarization_app",
        "--factory",
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        "1",
        "--no-access-log",
    ]
    print(f"[unified] Starting diarization worker on {host}:{port}", flush=True)
    return subprocess.Popen(cmd)


def _spawn_asr() -> subprocess.Popen[bytes]:
    cmd = [sys.executable, "-u", "-m", "qwen_asr.server.concurrent_server"]
    print("[unified] Starting unified ASR + Gateway server", flush=True)
    return subprocess.Popen(cmd)


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # Removed in vLLM >= 0.35 (Model Runner V1 dropped); unset unconditionally before spawning child processes.
    os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)

    server_mode = os.environ.get("QWEN_ASR_SERVER_MODE", "concurrent").strip().lower()
    if server_mode == "legacy":
        os.execv(sys.executable, [sys.executable, "-u", "-m", "qwen_asr.docker_entrypoint"])

    enable_asr = _env_bool("ENABLE_ASR", True)
    enable_diar = _env_bool("ENABLE_DIARIZATION", True)
    diar_optional = _env_bool("DIARIZATION_OPTIONAL", False)
    host = os.environ.get("QWEN_ASR_HOST") or os.environ.get("HOST") or "0.0.0.0"
    port = _env_int("QWEN_ASR_PORT", _env_int("PORT", 8000))
    diar_internal_port = _env_int("DIARIZATION_INTERNAL_PORT", 19100)
    diar_startup_timeout = float(_env_int("DIARIZATION_STARTUP_TIMEOUT_SECONDS", 180))

    if not enable_asr and not enable_diar:
        print("[unified] Both ENABLE_ASR and ENABLE_DIARIZATION are disabled; exiting.", file=sys.stderr, flush=True)
        return 1

    if not enable_asr and enable_diar:
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "qwen_asr.diarization.server:create_diarization_app",
            "--factory",
            "--host",
            host,
            "--port",
            str(port),
            "--workers",
            "1",
        ]
        os.execv(sys.executable, cmd)

    if enable_asr and not enable_diar:
        os.execv(sys.executable, [sys.executable, "-u", "-m", "qwen_asr.server.concurrent_server"])

    # Dual-process isolated mode behind a single external port:
    # 1. Start and warm up diarization worker first so its fixed ~2-3 GiB VRAM is allocated before vLLM profiles GPU.
    stop_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        print(f"[unified] Received signal {signum}, shutting down...", flush=True)
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    diar_proc: subprocess.Popen[bytes] | None = _spawn_diarization("127.0.0.1", diar_internal_port)
    ready_url = f"http://127.0.0.1:{diar_internal_port}/health/ready"
    diar_ok = _wait_http_ready(ready_url, diar_proc, diar_startup_timeout)
    if not diar_ok:
        if diar_optional:
            print(
                "[unified] Warning: diarization worker failed to become ready (DIARIZATION_OPTIONAL=1); "
                "continuing with ASR only.",
                file=sys.stderr,
                flush=True,
            )
            _terminate_process(diar_proc, "diarization")
            diar_proc = None
        else:
            print("[unified] Fatal: diarization worker failed to become ready before ASR startup.", file=sys.stderr, flush=True)
            _terminate_process(diar_proc, "diarization")
            return 1
    else:
        print(f"[unified] Diarization worker ready at {ready_url}", flush=True)

    asr_proc = _spawn_asr()
    diar_restarts = 0
    try:
        while not stop_requested:
            asr_rc = asr_proc.poll()
            if asr_rc is not None:
                print(f"[unified] ASR gateway exited with code {asr_rc}; terminating supervisor.", flush=True)
                return asr_rc

            if diar_proc is not None:
                diar_rc = diar_proc.poll()
                if diar_rc is not None:
                    diar_restarts += 1
                    backoff = min(15.0, 1.5 * diar_restarts)
                    print(
                        f"[unified] Diarization worker exited unexpectedly (rc={diar_rc}); "
                        f"restarting in {backoff:.1f}s (restart #{diar_restarts}) without disturbing ASR.",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(backoff)
                    if not stop_requested:
                        diar_proc = _spawn_diarization("127.0.0.1", diar_internal_port)

            time.sleep(0.5)
        return 0
    finally:
        _terminate_process(asr_proc, "asr-gateway")
        _terminate_process(diar_proc, "diarization")


if __name__ == "__main__":
    raise SystemExit(main())
