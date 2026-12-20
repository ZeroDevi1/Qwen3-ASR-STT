"""GPU speaker diarization HTTP service.

Supports two protocols on the same worker:
1. Universal stateless upload: POST /v1/audio/diarization (multipart file -> speaker spans)
2. Shared-storage incremental & cached file protocol:
   GET /health, POST /snapshot, POST /finish, POST /file, POST /abandon
   (and mirrored under /diarization/* when run standalone without a front proxy).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
from starlette.datastructures import UploadFile as StarletteUploadFile

from .engine import BatchedDiarizer, DiarizerConfig
from .models import ensure_diarization_models, resolve_model_dir

log = logging.getLogger("qwen_asr.diarization.server")

REVISION_PREFIX = "cam-windowed-v1"
DEFAULT_MAX_SESSIONS = 24
DEFAULT_CONCURRENCY = 24
STALE_SECONDS = 120
MIN_SAMPLES = 400
RATE = 16000
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
BPS = RATE * 2
LIMIT = BPS * 30 * 60
KEY_PATTERN = re.compile(r"(audio|live)/[0-9a-f]{12}/[0-9a-f]{12}\.(wav|mp3|m4a|webm|pcm)")


def _env_int(names: tuple[str, ...], default: int) -> int:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    return default


def _env_bool(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            return raw in {"1", "true", "yes", "on"}
    return default


def _resolve_storage_dir() -> Path | None:
    for name in ("DIARIZATION_STORAGE_DIR", "CLINTRACE_STORAGE_DIR"):
        raw = os.environ.get(name, "").strip()
        if raw:
            return Path(raw)
    return None


def _resolve_auth_token(explicit_token: str | None = None) -> str | None:
    if explicit_token:
        return explicit_token.strip()
    for name in ("DIARIZATION_TOKEN",):
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
    for name in ("DIARIZATION_TOKEN_FILE", "CLINTRACE_DIARIZATION_TOKEN_FILE"):
        raw = os.environ.get(name, "").strip()
        if raw:
            p = Path(raw)
            if p.is_file():
                token = p.read_text(encoding="utf-8").strip()
                if token:
                    return token
    return None


def _decode_bytes_to_16k(payload: bytes) -> np.ndarray:
    if not payload:
        raise HTTPException(400, "Uploaded audio file is empty")
    try:
        wav, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
        if sr != RATE:
            out_len = int(len(arr) * RATE // sr)
            if out_len < MIN_SAMPLES:
                raise HTTPException(413, "Audio duration must be between 25 ms and 30 minutes")
            pos = np.arange(out_len, dtype=np.float64) * (sr / RATE)
            arr = np.interp(pos, np.arange(len(arr), dtype=np.float64), arr).astype(np.float32)
        samples = arr
    except HTTPException:
        raise
    except Exception:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="diar_dec_", suffix=".audio", delete=False) as tmp:
                tmp.write(payload)
                tmp_path = tmp.name
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    tmp_path,
                    "-t",
                    "1801",
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ac",
                    "1",
                    "-ar",
                    str(RATE),
                    "pipe:1",
                ],
                capture_output=True,
                check=False,
                timeout=60,
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise HTTPException(400, f"ffmpeg decode failed: {err or 'empty output'}")
        samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()

    if len(samples) < MIN_SAMPLES or len(samples) * 2 > LIMIT:
        raise HTTPException(413, "Audio duration must be between 25 ms and 30 minutes")
    if not np.isfinite(samples).all():
        samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return samples


@dataclass
class Slot:
    state: dict[str, Any] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    task: asyncio.Task[Any] | None = None
    processed: int = 0
    spans: list[dict[str, Any]] = field(default_factory=list)


class ComputeService:
    def __init__(self, root: Path | None, model: BatchedDiarizer) -> None:
        self.root = root.resolve() if root is not None else None
        self.model = model
        self.slots: dict[str, Slot] = {}
        self.finishing: dict[str, asyncio.Task[Any]] = {}
        self.closed: dict[str, float] = {}
        self.max_sessions = _env_int(("DIARIZATION_MAX_SESSIONS", "CLINTRACE_DIARIZATION_MAX_SESSIONS"), DEFAULT_MAX_SESSIONS)
        self.concurrency = _env_int(("DIARIZATION_CONCURRENCY", "CLINTRACE_DIARIZATION_CONCURRENCY"), DEFAULT_CONCURRENCY)
        self.capacity = asyncio.Semaphore(self.concurrency)
        self.active_jobs = 0
        self.requests_total = 0
        self.revision = self._build_revision()

    def _build_revision(self) -> str:
        cfg = self.model.config
        if (
            self.model.embedding_name == "campplus"
            and cfg.cluster_method == "spectral"
            and not cfg.exclude_overlap
            and not self.model.fp16_active
        ):
            return REVISION_PREFIX
        flags = [
            self.model.embedding_name,
            cfg.cluster_method,
            "noov" if cfg.exclude_overlap else "all",
            "fp16" if self.model.fp16_active else "fp32",
        ]
        return f"{REVISION_PREFIX}-{'-'.join(flags)}"

    def _require_root(self) -> Path:
        if self.root is None:
            raise HTTPException(503, "Shared storage directory is not configured for key-based diarization")
        return self.root

    def path(self, key: str, category: str) -> Path:
        root = self._require_root()
        if not KEY_PATTERN.fullmatch(key) or not key.startswith(f"{category}/"):
            raise HTTPException(400, "Invalid storage key")
        resolved = (root / key).resolve()
        if not resolved.is_relative_to(root):
            raise HTTPException(400, "Storage key escapes root")
        if (category == "live") != (resolved.suffix == ".pcm"):
            raise HTTPException(400, "Invalid audio format for category")
        return resolved

    def cache_path(self, key: str) -> Path:
        root = self._require_root()
        return root / "diarization" / (key.removeprefix("audio/") + ".json")

    @staticmethod
    def sample_rate_of(path: Path) -> int:
        meta = path.with_suffix(".json")
        if not meta.is_file():
            return RATE
        try:
            rate = int(json.loads(meta.read_text(encoding="utf-8"))["sample_rate"])
            if MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE:
                return rate
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("Invalid sample_rate metadata for %s; falling back to %d Hz", path.name, RATE)
        return RATE

    @staticmethod
    def read_pcm(path: Path, size: int, sample_rate: int = RATE) -> np.ndarray:
        bps = sample_rate * 2
        limit = bps * 30 * 60
        min_bytes = max(2, int(round(MIN_SAMPLES * sample_rate / RATE)) * 2)
        if size > limit or size < min_bytes or size % 2:
            raise HTTPException(413, "Audio duration must be between 25 ms and 30 minutes")
        if path.suffix == ".wav":
            with wave.open(str(path)) as wav:
                pcm = wav.readframes(size // 2)
        else:
            with path.open("rb") as source:
                pcm = source.read(size)
        if len(pcm) != size:
            raise HTTPException(409, "Audio file is still changing")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if sample_rate != RATE:
            out_len = int(len(samples) * RATE // sample_rate)
            if out_len < MIN_SAMPLES:
                raise HTTPException(413, "Audio duration must be between 25 ms and 30 minutes")
            positions = np.arange(out_len, dtype=np.float64) * (sample_rate / RATE)
            samples = np.interp(positions, np.arange(len(samples), dtype=np.float64), samples).astype(np.float32)
        return samples

    async def diarize_bytes(
        self,
        payload: bytes,
        *,
        cluster_method: str | None = None,
        exclude_overlap: bool | None = None,
        merge_threshold: float | None = None,
    ) -> dict[str, Any]:
        self.requests_total += 1
        async with self.capacity:
            self.active_jobs += 1
            started = time.perf_counter()
            try:
                samples = await asyncio.to_thread(_decode_bytes_to_16k, payload)
                result = await asyncio.to_thread(
                    self.model.diarize,
                    samples,
                    None,
                    cluster_method=cluster_method,
                    exclude_overlap=exclude_overlap,
                    merge_threshold=merge_threshold,
                )
                spans = self.speaker_spans(result)
                elapsed = time.perf_counter() - started
                return {
                    "revision": self.revision,
                    "speakers": len({s["speaker"] for s in spans}),
                    "duration_s": round(float(result["duration"]), 3),
                    "spans": spans,
                    "stats": {
                        "backend": self.revision,
                        "mode": "upload",
                        "embedding_model": result["embedding_model"],
                        "fp16_embedding": result["fp16_embedding"],
                        "cluster_method": result["cluster_method"],
                        "exclude_overlap": result["exclude_overlap"],
                        "speakers": len({s["speaker"] for s in spans}),
                        "spans": len(spans),
                        "seconds": round(elapsed, 3),
                        "diarize_seconds": round(float(result["seconds"]), 3),
                        "segmentation_s": round(float(result["segmentation"]), 3),
                        "features_s": round(float(result["features"]), 3),
                        "embedding_s": round(float(result["embedding"]), 3),
                        "cluster_s": round(float(result["cluster_and_merge"]), 3),
                        "duration_s": round(float(result["duration"]), 3),
                    },
                }
            finally:
                self.active_jobs -= 1

    async def advance(self, key: str, path: Path, size: int, slot: Slot, sample_rate: int = RATE) -> dict[str, Any]:
        async with slot.lock, self.capacity:
            self.active_jobs += 1
            try:
                samples = await asyncio.to_thread(self.read_pcm, path, size, sample_rate)
                result = await asyncio.to_thread(self.model.diarize, samples, slot.state)
                slot.spans = self.speaker_spans(result)
                slot.processed = size
                return result
            except Exception:
                slot.spans = []
                slot.state.clear()
                slot.processed = 0
                raise
            finally:
                self.active_jobs -= 1

    async def watch(self) -> None:
        if self.root is None:
            return
        while True:
            try:
                live_dir = self.root / "live"
                active: set[str] = set()
                self.closed = {key: end for key, end in self.closed.items() if end > time.monotonic()}
                if live_dir.is_dir():
                    for path in live_dir.glob("*/*.pcm"):
                        stat = path.stat()
                        key = str(path.relative_to(self.root))
                        if key in self.closed:
                            continue
                        sample_rate = self.sample_rate_of(path)
                        bps = sample_rate * 2
                        limit = bps * 30 * 60
                        if time.time() - stat.st_mtime > STALE_SECONDS or not 10 * bps <= stat.st_size <= limit:
                            continue
                        active.add(key)
                        slot = self.slots.get(key)
                        if slot is None:
                            if len(self.slots) >= self.max_sessions:
                                continue
                            slot = self.slots.setdefault(key, Slot())
                        if slot.task is not None and not slot.task.done():
                            continue
                        if stat.st_size - slot.processed >= 10 * bps:
                            slot.task = asyncio.create_task(self.advance(key, path, stat.st_size, slot, sample_rate))
                            slot.task.add_done_callback(self.observe)
                for key, slot in list(self.slots.items()):
                    if key not in active and (slot.task is None or slot.task.done()):
                        self.slots.pop(key, None)
            except OSError:
                log.warning("Live diarization directory scan failed")
            await asyncio.sleep(1)

    @staticmethod
    def observe(task: asyncio.Task[Any]) -> None:
        if not task.cancelled() and task.exception() is not None:
            log.warning("Incremental diarization task failed: %s", type(task.exception()).__name__)

    @staticmethod
    def speaker_spans(result: dict[str, Any]) -> list[dict[str, Any]]:
        mapping: dict[int, str] = {}
        spans: list[dict[str, Any]] = []
        for speaker, start, end in result["spans"]:
            name = mapping.setdefault(speaker, f"S{len(mapping) + 1}")
            spans.append({"speaker": name, "start": start, "end": end})
        return spans

    def persist(self, key: str, source: Path, result: dict[str, Any], mode: str, seconds: float) -> dict[str, Any]:
        spans = self.speaker_spans(result)
        payload = {
            "revision": self.revision,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "spans": spans,
            "stats": {
                "backend": self.revision,
                "mode": mode,
                "embedding_model": result["embedding_model"],
                "fp16_embedding": result["fp16_embedding"],
                "cluster_method": result["cluster_method"],
                "speakers": len({span["speaker"] for span in spans}),
                "spans": len(spans),
                "seconds": round(seconds, 3),
                "duration_s": result["duration"],
            },
        }
        target = self.cache_path(key)
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w") as output:
                json.dump(payload, output)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return payload

    async def finish(self, live_key: str, audio_key: str, *, defer: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        path, source = self.path(live_key, "live"), self.path(audio_key, "audio")
        if source.suffix != ".wav":
            raise HTTPException(400, "Finalized live recording must be WAV")
        size = path.stat().st_size
        sample_rate = self.sample_rate_of(path)
        limit = sample_rate * 2 * 30 * 60

        def verify() -> None:
            if size > limit:
                raise HTTPException(413, "Recording exceeds 30-minute limit")
            with wave.open(str(source)) as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, sample_rate):
                    raise HTTPException(400, "Invalid WAV format")
                if wav.readframes(wav.getnframes()) != path.read_bytes():
                    raise HTTPException(409, "WAV content differs from live PCM")

        await asyncio.to_thread(verify)
        self.closed[live_key] = time.monotonic() + STALE_SECONDS
        slot = self.slots.pop(live_key, None) or Slot()

        async def complete() -> dict[str, Any]:
            if slot.task is not None and not slot.task.done():
                await asyncio.gather(asyncio.shield(slot.task), return_exceptions=True)
            result = await self.advance(live_key, source, size, slot, sample_rate)
            return await asyncio.to_thread(
                self.persist, audio_key, source, result, "incremental", time.perf_counter() - started
            )

        if not defer:
            return await complete()
        task = asyncio.create_task(complete())
        self.finishing[audio_key] = task
        task.add_done_callback(self.observe)
        task.add_done_callback(lambda _: self.finishing.pop(audio_key, None))
        return {"pending": True}

    async def file(self, audio_key: str) -> dict[str, Any]:
        self.requests_total += 1
        source = self.path(audio_key, "audio")
        pending = self.finishing.get(audio_key)
        if pending is not None:
            await asyncio.gather(asyncio.shield(pending), return_exceptions=True)
        digest = await asyncio.to_thread(lambda: hashlib.sha256(source.read_bytes()).hexdigest())
        cached = self.cache_path(audio_key)
        if cached.is_file():
            try:
                payload = json.loads(await asyncio.to_thread(cached.read_text))
                if payload["revision"] == self.revision and payload["sha256"] == digest:
                    return {**payload, "stats": {**payload["stats"], "cache_hit": True}}
            except (OSError, ValueError, KeyError):
                log.warning("Invalid diarization cache for %s; recomputing", audio_key)

        async with self.capacity:
            self.active_jobs += 1
            started = time.perf_counter()
            try:

                def compute() -> dict[str, Any]:
                    with tempfile.TemporaryDirectory(prefix="qwen-diar-file-") as folder:
                        wav = Path(folder) / "audio.wav"
                        subprocess.run(
                            [
                                "ffmpeg",
                                "-v",
                                "error",
                                "-nostdin",
                                "-y",
                                "-i",
                                str(source),
                                "-t",
                                "1801",
                                "-ar",
                                "16000",
                                "-ac",
                                "1",
                                "-c:a",
                                "pcm_s16le",
                                str(wav),
                            ],
                            check=True,
                            timeout=60,
                            capture_output=True,
                        )
                        samples, rate = sf.read(wav, dtype="float32")
                        if rate != RATE or samples.nbytes // 2 > LIMIT or len(samples) < MIN_SAMPLES:
                            raise HTTPException(413, "Audio duration unsupported")
                        return self.model.diarize(samples)

                result = await asyncio.to_thread(compute)
                return await asyncio.to_thread(
                    self.persist, audio_key, source, result, "file", time.perf_counter() - started
                )
            finally:
                self.active_jobs -= 1


class FinishInput(BaseModel):
    defer: bool = False
    live_key: str
    audio_key: str


class FileInput(BaseModel):
    audio_key: str


class LiveKeyInput(BaseModel):
    live_key: str


def build_service() -> ComputeService:
    model_dir = resolve_model_dir()
    config = DiarizerConfig.from_env(model_dir)
    offline = _env_bool(("HF_HUB_OFFLINE", "DIARIZATION_OFFLINE"), False)
    allow_download = _env_bool(("DIARIZATION_AUTO_DOWNLOAD",), not offline)
    ensure_diarization_models(model_dir, [config.embedding_model], allow_download=allow_download)

    t0 = time.monotonic()
    model = BatchedDiarizer(config)
    model.diarize(np.zeros(16 * RATE, dtype=np.float32))
    model.warmup_all()
    log.info(
        "Diarization engine ready in %.2fs (model=%s fp16=%s cluster=%s gpu_workers=%d providers=%s)",
        time.monotonic() - t0,
        model.embedding_name,
        model.fp16_active,
        config.cluster_method,
        model.gpu_workers,
        model.providers,
    )
    return ComputeService(_resolve_storage_dir(), model)


def create_diarization_app(service: ComputeService | None = None, token: str | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    secret = _resolve_auth_token(token)
    max_upload_mb = _env_int(("QWEN_ASR_MAX_UPLOAD_MB", "DIARIZATION_MAX_UPLOAD_MB"), 100)
    upload_limit_bytes = max_upload_mb * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or await asyncio.to_thread(build_service)
        watcher = asyncio.create_task(app.state.service.watch())
        try:
            yield
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            pending = [s.task for s in app.state.service.slots.values() if s.task and not s.task.done()]
            pending.extend(app.state.service.finishing.values())
            await asyncio.gather(*pending, return_exceptions=True)
            app.state.service.model.shutdown()

    app = FastAPI(title="Qwen3-ASR Integrated Diarization Service", lifespan=lifespan)

    async def authorized(authorization: str = Header(default="")) -> None:
        if not secret:
            return
        if not hmac.compare_digest(authorization, f"Bearer {secret}"):
            raise HTTPException(401, "Unauthorized")

    def _health_payload(compute: ComputeService) -> dict[str, Any]:
        return {
            "ready": True,
            "backend": compute.revision,
            "storage_enabled": compute.root is not None,
            "auth_enabled": bool(secret),
            "sessions": len(compute.slots),
            "active_jobs": compute.active_jobs,
            "concurrency": compute.concurrency,
            "requests_total": compute.requests_total,
            **compute.model.info(),
        }

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def health_ready() -> dict[str, Any]:
        return _health_payload(app.state.service)

    @app.get("/health", dependencies=[Depends(authorized)])
    @app.get("/diarization/health", dependencies=[Depends(authorized)])
    async def health() -> dict[str, Any]:
        return _health_payload(app.state.service)

    @app.post("/snapshot", dependencies=[Depends(authorized)])
    @app.post("/diarization/snapshot", dependencies=[Depends(authorized)])
    async def snapshot(body: LiveKeyInput) -> dict[str, Any]:
        compute: ComputeService = app.state.service
        compute.path(body.live_key, "live")
        slot = compute.slots.get(body.live_key)
        return {"spans": slot.spans, "processed": slot.processed} if slot else {"spans": [], "processed": 0}

    @app.post("/finish", dependencies=[Depends(authorized)])
    @app.post("/diarization/finish", dependencies=[Depends(authorized)])
    async def finish(body: FinishInput) -> dict[str, Any]:
        return await app.state.service.finish(body.live_key, body.audio_key, defer=body.defer)

    @app.post("/file", dependencies=[Depends(authorized)])
    @app.post("/diarization/file", dependencies=[Depends(authorized)])
    async def file_route(body: FileInput) -> dict[str, Any]:
        return await app.state.service.file(body.audio_key)

    @app.post("/abandon", dependencies=[Depends(authorized)])
    @app.post("/diarization/abandon", dependencies=[Depends(authorized)])
    async def abandon(body: LiveKeyInput) -> dict[str, Any]:
        compute: ComputeService = app.state.service
        compute.path(body.live_key, "live")
        compute.closed[body.live_key] = time.monotonic() + STALE_SECONDS
        compute.slots.pop(body.live_key, None)
        return {"abandoned": True}

    @app.post("/v1/audio/diarization")
    async def diarize_upload(request: Request) -> dict[str, Any]:
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(400, "Missing required multipart file field: file")

        raw_cluster = str(form.get("cluster_method") or "").strip().lower() or None
        raw_overlap = str(form.get("exclude_overlap") or "").strip().lower()
        exclude_overlap: bool | None = None
        if raw_overlap:
            exclude_overlap = raw_overlap in {"1", "true", "yes", "on"}
        raw_merge = str(form.get("merge_threshold") or "").strip()
        merge_threshold: float | None = None
        if raw_merge:
            try:
                merge_threshold = max(0.0, float(raw_merge))
            except ValueError as exc:
                raise HTTPException(400, f"Invalid merge_threshold: {raw_merge}") from exc

        chunks: list[bytes] = []
        total = 0
        try:
            while True:
                piece = await upload.read(1024 * 1024)
                if not piece:
                    break
                total += len(piece)
                if total > upload_limit_bytes:
                    raise HTTPException(413, f"Audio upload exceeds {max_upload_mb} MB limit")
                chunks.append(piece)
            payload = b"".join(chunks)
        finally:
            await upload.close()

        return await app.state.service.diarize_bytes(
            payload,
            cluster_method=raw_cluster,
            exclude_overlap=exclude_overlap,
            merge_threshold=merge_threshold,
        )

    return app
