"""Unified single-port high-concurrency Qwen3-ASR + ForcedAligner + GPU Diarization gateway.

Architecture:
1. Stage 0 (Parallel CPU decode pool): soundfile in-memory decode with ffmpeg pipe fallback for
   non-PCM containers (m4a/mp3/aac/webm), plus silence-valley chunking.
2. Stage 1 (vLLM V1 AsyncLLM continuous batching): all concurrent HTTP requests and long-audio
   chunks share token-level continuous batching with per-request abort isolation on timeout.
3. Stage 2 (Dynamic micro-batch ForcedAligner): dedicated async batcher with short coalescing
   window and duration budget; torch.compile disabled by default to prevent allocator bloat.
4. Integrated Diarization routing on the same port:
   - POST /v1/audio/diarization (stateless upload)
   - GET/POST /diarization/{health,snapshot,finish,file,abandon} (shared-storage incremental protocol)
   - Optional `diarize=true` on POST /v1/audio/transcriptions (parallel ASR + diarization merge)
   Forwarded over loopback to an isolated internal diarization worker process so PyTorch and
   ONNX Runtime CUDA contexts stay cleanly isolated.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile as StarletteUploadFile
from transformers import AutoProcessor
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from qwen_asr.inference.qwen3_asr import ASRTranscription, _resolve_stop_token_ids
from qwen_asr.inference.qwen3_forced_aligner import ForcedAlignItem, ForcedAlignResult, Qwen3ForcedAligner
from qwen_asr.inference.utils import (
    SAMPLE_RATE,
    float_range_normalize,
    merge_languages,
    parse_asr_output,
    split_audio_into_chunks,
    to_mono,
)
from qwen_asr.server.openai_api import (
    MODEL_ALIASES,
    _form_bool,
    _form_list,
    _form_string,
    _json_response,
    _normalize_openai_language,
    _stream_response,
    _validate_model,
    _validate_response_format,
    _validate_temperature,
    _validate_timestamp_granularities,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("qwen_asr.concurrent")


def _env_str(names: tuple[str, ...], default: str) -> str:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
    return default


def _env_bool(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            return raw in {"1", "true", "yes", "on"}
    return default


def _env_int(names: tuple[str, ...], default: int, minimum: int = 1) -> int:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            try:
                return max(minimum, int(raw))
            except ValueError:
                pass
    return default


def _env_float(names: tuple[str, ...], default: float, minimum: float = 0.0) -> float:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            try:
                return max(minimum, float(raw))
            except ValueError:
                pass
    return default


def _log_event(event: str, **fields: Any) -> None:
    payload = {"event": event, "timestamp": datetime.now(timezone.utc).isoformat(), **fields}
    print(f"[asr-concurrent] {json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)}", flush=True)


GPU_PROFILES: dict[str, dict[str, Any]] = {
    "24g": {
        "gpu_memory_utilization": 0.45,
        "max_num_seqs": 12,
        "max_num_batched_tokens": 6144,
        "max_chunk_seconds": 120.0,
        "max_active_chunks": 4,
        "aligner_max_batch_items": 4,
        "aligner_max_batch_seconds": 90.0,
    },
    "32g": {
        "gpu_memory_utilization": 0.55,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 8192,
        "max_chunk_seconds": 120.0,
        "max_active_chunks": 8,
        "aligner_max_batch_items": 6,
        "aligner_max_batch_seconds": 120.0,
    },
    "48g": {
        "gpu_memory_utilization": 0.55,
        "max_num_seqs": 32,
        "max_num_batched_tokens": 16384,
        "max_chunk_seconds": 180.0,
        "max_active_chunks": 16,
        "aligner_max_batch_items": 12,
        "aligner_max_batch_seconds": 240.0,
    },
}


def _resolve_profile() -> tuple[str, dict[str, Any]]:
    raw = os.environ.get("SPEECH_GPU_PROFILE", "32g").strip().lower()
    if raw in GPU_PROFILES:
        return raw, GPU_PROFILES[raw]
    return "32g", GPU_PROFILES["32g"]


@dataclass(frozen=True)
class ServerConfig:
    gpu_profile: str = "32g"
    host: str = "0.0.0.0"
    port: int = 8000
    model_name: str = "Qwen/Qwen3-ASR-1.7B-hf"
    aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    enable_aligner: bool = True
    aligner_torch_compile: bool = False
    gpu_memory_utilization: float = 0.34
    kv_cache_dtype: str = "fp8"
    vllm_dtype: str = "bfloat16"
    mm_encoder_attn_backend: str = ""
    attention_backend: str = ""
    max_model_len: int = 8192
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 8192
    max_new_tokens: int = 2048
    max_chunk_seconds: float = 120.0
    max_active_chunks: int = 8
    enable_prefix_caching: bool = False
    max_concurrent_requests: int = 64
    request_timeout_seconds: float = 300.0
    decode_workers: int = 8
    max_upload_mb: int = 100
    aligner_workers: int = 1
    aligner_batch_window_ms: float = 25.0
    aligner_max_batch_items: int = 6
    aligner_max_batch_seconds: float = 120.0
    uvicorn_limit_concurrency: int = 0
    offline: bool = True
    startup_warmup: bool = True
    diarization_enabled: bool = False
    diarization_optional: bool = False
    diarization_internal_url: str = ""

    @classmethod
    def from_env(cls) -> "ServerConfig":
        profile_name, preset = _resolve_profile()
        diar_enabled = _env_bool(("ENABLE_DIARIZATION",), False)
        diar_port = _env_int(("DIARIZATION_INTERNAL_PORT",), 19100)
        diar_url = _env_str(
            ("DIARIZATION_INTERNAL_URL",),
            f"http://127.0.0.1:{diar_port}" if diar_enabled else "",
        ).rstrip("/")
        return cls(
            gpu_profile=profile_name,
            host=_env_str(("QWEN_ASR_HOST", "HOST"), "0.0.0.0"),
            port=_env_int(("QWEN_ASR_PORT", "PORT"), 8000),
            model_name=_env_str(("QWEN_ASR_MODEL",), "Qwen/Qwen3-ASR-1.7B-hf"),
            aligner_model=_env_str(("QWEN_ASR_ALIGNER_MODEL",), "Qwen/Qwen3-ForcedAligner-0.6B-hf"),
            enable_aligner=_env_bool(("QWEN_ASR_ENABLE_ALIGNER",), True),
            aligner_torch_compile=_env_bool(("QWEN_ASR_ALIGNER_TORCH_COMPILE",), False),
            gpu_memory_utilization=_env_float(
                ("QWEN_ASR_GPU_MEMORY_UTILIZATION", "ASR_STT_GPU_MEM_UTIL"),
                float(preset["gpu_memory_utilization"]),
                0.05,
            ),
            kv_cache_dtype=_env_str(("QWEN_ASR_KV_CACHE_DTYPE",), "fp8"),
            vllm_dtype=_env_str(("QWEN_ASR_VLLM_DTYPE",), "bfloat16"),
            mm_encoder_attn_backend=_env_str(("QWEN_ASR_MM_ENCODER_ATTN_BACKEND",), "TORCH_SDPA"),
            attention_backend=_env_str(("QWEN_ASR_ATTENTION_BACKEND",), ""),
            max_model_len=_env_int(("QWEN_ASR_MAX_MODEL_LEN",), 8192, 512),
            max_num_seqs=_env_int(("QWEN_ASR_MAX_NUM_SEQS", "ASR_STT_MAX_NUM_SEQS"), int(preset["max_num_seqs"]), 1),
            max_num_batched_tokens=_env_int(
                ("QWEN_ASR_MAX_NUM_BATCHED_TOKENS", "ASR_STT_MAX_NUM_BATCHED_TOKENS"),
                int(preset["max_num_batched_tokens"]),
                512,
            ),
            max_new_tokens=_env_int(("QWEN_ASR_MAX_NEW_TOKENS",), 2048, 64),
            max_chunk_seconds=_env_float(
                ("QWEN_ASR_MAX_CHUNK_SECONDS", "ASR_STT_MAX_CHUNK_SECONDS"),
                float(preset["max_chunk_seconds"]),
                15.0,
            ),
            max_active_chunks=_env_int(
                ("QWEN_ASR_MAX_ACTIVE_CHUNKS", "ASR_STT_MAX_ACTIVE_CHUNKS"),
                int(preset["max_active_chunks"]),
                1,
            ),
            enable_prefix_caching=_env_bool(("QWEN_ASR_ENABLE_PREFIX_CACHING",), False),
            max_concurrent_requests=_env_int(("QWEN_ASR_MAX_CONCURRENT_REQUESTS",), 64, 1),
            request_timeout_seconds=_env_float(("QWEN_ASR_REQUEST_TIMEOUT_SECONDS",), 300.0, 5.0),
            decode_workers=_env_int(("QWEN_ASR_DECODE_WORKERS",), 8, 1),
            max_upload_mb=_env_int(("QWEN_ASR_MAX_UPLOAD_MB",), 100, 1),
            aligner_workers=_env_int(("QWEN_ASR_ALIGNER_WORKERS",), 1, 1),
            aligner_batch_window_ms=_env_float(
                ("QWEN_ASR_ALIGNER_BATCH_WINDOW_MS", "ASR_ALIGNER_BATCH_WINDOW_MS"),
                25.0,
                0.0,
            ),
            aligner_max_batch_items=_env_int(
                ("QWEN_ASR_ALIGNER_MAX_BATCH_ITEMS", "ASR_ALIGNER_MAX_BATCH_ITEMS"),
                int(preset["aligner_max_batch_items"]),
                1,
            ),
            aligner_max_batch_seconds=_env_float(
                ("QWEN_ASR_ALIGNER_MAX_BATCH_SECONDS", "ASR_ALIGNER_MAX_BATCH_SECONDS"),
                float(preset["aligner_max_batch_seconds"]),
                10.0,
            ),
            uvicorn_limit_concurrency=_env_int(("UVICORN_LIMIT_CONCURRENCY",), 0, 0),
            offline=_env_bool(("HF_HUB_OFFLINE",), True),
            startup_warmup=_env_bool(("QWEN_ASR_STARTUP_WARMUP",), True),
            diarization_enabled=diar_enabled,
            diarization_optional=_env_bool(("DIARIZATION_OPTIONAL",), False),
            diarization_internal_url=diar_url,
        )


def _decode_with_ffmpeg(payload: bytes) -> np.ndarray:
    """Decode any audio container (including moov-at-end m4a/mp4) to 16 kHz mono float32."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="asr_dec_", suffix=".audio", delete=False) as tmp:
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
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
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
        raise ValueError(f"ffmpeg decode failed (rc={proc.returncode}): {err or 'empty output'}")
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return float_range_normalize(wav)


def decode_audio_bytes(payload: bytes) -> np.ndarray:
    """Decode uploaded audio bytes to normalized 16 kHz mono float32."""
    if not payload:
        raise ValueError("Uploaded audio file is empty")
    try:
        wav, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        wav = to_mono(np.asarray(wav, dtype=np.float32))
        if sr != SAMPLE_RATE:
            import librosa  # noqa: PLC0415

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        wav = float_range_normalize(wav)
    except Exception:
        wav = _decode_with_ffmpeg(payload)

    if wav.size == 0:
        raise ValueError("Decoded audio contains zero samples")
    if not np.isfinite(wav).all():
        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return wav


@dataclass
class _AlignJob:
    wav: np.ndarray
    sr: int
    text: str
    language: str
    duration_s: float
    future: asyncio.Future[ForcedAlignResult]


class DynamicAlignerBatcher:
    """Dynamic micro-batching pipeline for Qwen3ForcedAligner with OOM single-item fallback."""

    def __init__(self, aligner: Qwen3ForcedAligner, config: ServerConfig) -> None:
        self._aligner = aligner
        self._window_s = config.aligner_batch_window_ms / 1000.0
        self._max_items = config.aligner_max_batch_items
        self._max_seconds = config.aligner_max_batch_seconds
        self._workers = max(1, config.aligner_workers)
        self._queue: asyncio.Queue[_AlignJob | None] = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="qwen-aligner")
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._pending_jobs = 0
        self._last_batch_size = 0
        self._batches_total = 0

    def start(self) -> None:
        if not self._worker_tasks:
            for idx in range(self._workers):
                self._worker_tasks.append(asyncio.create_task(self._run_loop(), name=f"qwen-aligner-batcher-{idx}"))

    async def stop(self) -> None:
        if self._worker_tasks:
            for _ in self._worker_tasks:
                await self._queue.put(None)
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
            self._worker_tasks.clear()
        self._executor.shutdown(wait=False)

    @property
    def stats(self) -> dict[str, int]:
        return {
            "aligner_workers": self._workers,
            "aligner_queue_depth": self._queue.qsize(),
            "aligner_pending_jobs": self._pending_jobs,
            "aligner_last_batch_size": self._last_batch_size,
            "aligner_batches_total": self._batches_total,
        }

    async def align_one(self, wav: np.ndarray, text: str, language: str) -> tuple[ForcedAlignResult, int]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[ForcedAlignResult] = loop.create_future()
        job = _AlignJob(
            wav=wav,
            sr=SAMPLE_RATE,
            text=text,
            language=language,
            duration_s=len(wav) / float(SAMPLE_RATE),
            future=future,
        )
        self._pending_jobs += 1
        await self._queue.put(job)
        try:
            result = await future
            return result, self._last_batch_size
        finally:
            self._pending_jobs -= 1

    def _run_batch_sync(self, batch: list[_AlignJob]) -> list[ForcedAlignResult | Exception]:
        audios = [(item.wav, item.sr) for item in batch]
        texts = [item.text for item in batch]
        languages = [item.language for item in batch]
        total_sec = sum(item.duration_s for item in batch)
        try:
            results = self._aligner.align(audio=audios, text=texts, language=languages)
            return list(results)
        except Exception as batch_err:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(batch) == 1:
                if isinstance(batch_err, torch.OutOfMemoryError):
                    try:
                        return list(self._aligner.align(audio=audios, text=texts, language=languages))
                    except Exception as retry_err:
                        return [retry_err]
                return [batch_err]
            logger.warning("Aligner batch size=%d failed (%s), falling back to per-item", len(batch), batch_err)
            isolated: list[ForcedAlignResult | Exception] = []
            for item in batch:
                try:
                    isolated.append(
                        self._aligner.align(audio=[(item.wav, item.sr)], text=[item.text], language=[item.language])[0]
                    )
                except Exception as item_err:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    isolated.append(item_err)
            return isolated
        finally:
            if total_sec >= 30.0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    async def _run_loop(self) -> None:
        loop = asyncio.get_running_loop()
        carry: _AlignJob | None = None
        while True:
            first = carry if carry is not None else await self._queue.get()
            carry = None
            if first is None:
                return
            if first.future.cancelled():
                continue

            batch: list[_AlignJob] = [first]
            batch_sec = first.duration_s
            deadline = time.monotonic() + self._window_s

            while len(batch) < self._max_items and batch_sec < self._max_seconds:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
                if nxt is None:
                    await self._queue.put(None)
                    break
                if nxt.future.cancelled():
                    continue
                if batch and batch_sec + nxt.duration_s > self._max_seconds:
                    carry = nxt
                    break
                batch.append(nxt)
                batch_sec += nxt.duration_s

            self._last_batch_size = len(batch)
            self._batches_total += 1
            outcomes = await loop.run_in_executor(self._executor, self._run_batch_sync, batch)
            for job, outcome in zip(batch, outcomes, strict=True):
                if job.future.cancelled():
                    continue
                if isinstance(outcome, Exception):
                    job.future.set_exception(outcome)
                else:
                    job.future.set_result(outcome)


class ConcurrentAsrRuntime:
    """Coordinates parallel CPU decoding, vLLM AsyncLLM continuous batching, and ForcedAligner micro-batching."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.ready = False
        self.started_at = int(time.time())
        self._engine: AsyncLLM | None = None
        self._processor: Any = None
        self._sampling_params: SamplingParams | None = None
        self._aligner: Qwen3ForcedAligner | None = None
        self._aligner_batcher: DynamicAlignerBatcher | None = None
        self._decode_pool = ThreadPoolExecutor(max_workers=config.decode_workers, thread_name_prefix="asr-decode")
        self._req_semaphore = asyncio.Semaphore(config.max_concurrent_requests)
        self._chunk_semaphore = asyncio.Semaphore(config.max_active_chunks)
        self._active_requests = 0
        self._active_chunks = 0
        self._requests_total = 0
        self._errors_total = 0

    async def startup(self) -> None:
        os.makedirs(os.environ.get("VLLM_CACHE_ROOT", "/tmp/asr-cache/vllm"), exist_ok=True)
        os.makedirs(os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/tmp/asr-cache/torchinductor"), exist_ok=True)
        if "VLLM_USE_V2_MODEL_RUNNER" in os.environ:
            logger.warning("Unsetting deprecated VLLM_USE_V2_MODEL_RUNNER (removed in vLLM >= 0.35)")
            os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)

        t0 = time.monotonic()
        logger.info(
            "Initializing AsyncLLM profile=%s model=%s util=%.2f max_num_seqs=%d max_active_chunks=%d "
            "max_model_len=%d decode_workers=%d kv=%s",
            self.config.gpu_profile,
            self.config.model_name,
            self.config.gpu_memory_utilization,
            self.config.max_num_seqs,
            self.config.max_active_chunks,
            self.config.max_model_len,
            self.config.decode_workers,
            self.config.kv_cache_dtype,
        )
        engine_kwargs: dict[str, Any] = {
            "model": self.config.model_name,
            "dtype": self.config.vllm_dtype,
            "kv_cache_dtype": self.config.kv_cache_dtype,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "max_model_len": self.config.max_model_len,
            "max_num_seqs": self.config.max_num_seqs,
            "max_num_batched_tokens": self.config.max_num_batched_tokens,
            "enable_prefix_caching": self.config.enable_prefix_caching,
            "trust_remote_code": True,
        }
        if self.config.mm_encoder_attn_backend:
            engine_kwargs["mm_encoder_attn_backend"] = self.config.mm_encoder_attn_backend
        if self.config.attention_backend:
            engine_kwargs["attention_backend"] = self.config.attention_backend
        engine_args = AsyncEngineArgs(**engine_kwargs)
        self._engine = AsyncLLM.from_engine_args(engine_args)
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.config.model_name,
                fix_mistral_regex=True,
                local_files_only=self.config.offline,
            )
        except TypeError:
            self._processor = AutoProcessor.from_pretrained(
                self.config.model_name,
                local_files_only=self.config.offline,
            )

        sampling_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": self.config.max_new_tokens,
        }
        stop_token_ids = _resolve_stop_token_ids(self._processor)
        if stop_token_ids:
            sampling_kwargs["stop_token_ids"] = stop_token_ids
        self._sampling_params = SamplingParams(**sampling_kwargs)
        logger.info("AsyncLLM ready in %.2fs (stop_token_ids=%s)", time.monotonic() - t0, stop_token_ids)

        if self.config.enable_aligner:
            t1 = time.monotonic()
            logger.info(
                "Loading ForcedAligner model=%s torch_compile=%s workers=%d",
                self.config.aligner_model,
                self.config.aligner_torch_compile,
                self.config.aligner_workers,
            )
            self._aligner = Qwen3ForcedAligner.from_pretrained(
                self.config.aligner_model,
                dtype=torch.bfloat16,
                device_map="cuda:0",
                torch_compile=self.config.aligner_torch_compile,
                local_files_only=self.config.offline,
            )
            self._aligner_batcher = DynamicAlignerBatcher(self._aligner, self.config)
            self._aligner_batcher.start()
            logger.info("ForcedAligner ready in %.2fs", time.monotonic() - t1)

        if self.config.startup_warmup:
            await self._warmup()

        self.ready = True
        _log_event(
            "server_ready",
            startup_seconds=round(time.monotonic() - t0, 2),
            gpu_profile=self.config.gpu_profile,
            max_num_seqs=self.config.max_num_seqs,
            max_active_chunks=self.config.max_active_chunks,
            decode_workers=self.config.decode_workers,
        )

    async def shutdown(self) -> None:
        self.ready = False
        if self._aligner_batcher is not None:
            await self._aligner_batcher.stop()
        if self._engine is not None:
            self._engine.shutdown()
            self._engine = None
        self._decode_pool.shutdown(wait=False)

    async def _warmup(self) -> None:
        t0 = time.monotonic()
        silence = np.zeros((SAMPLE_RATE // 2,), dtype=np.float32)
        await self._infer_chunk_asr(silence, context="", forced_language="Chinese", max_tokens=16)
        await self._infer_chunk_asr(silence, context="", forced_language=None, max_tokens=16)
        if self._aligner_batcher is not None:
            await self._aligner_batcher.align_one(silence, "测试", "Chinese")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        logger.info("Warmup completed in %.2fs", time.monotonic() - t0)

    def _build_prompt(self, context: str, forced_language: str | None) -> str:
        msgs = [
            {"role": "system", "content": context or ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        base = self._processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        if forced_language:
            base = f"{base}language {forced_language}<asr_text>"
        return base

    async def _infer_chunk_asr(
        self,
        chunk_wav: np.ndarray,
        *,
        context: str,
        forced_language: str | None,
        max_tokens: int | None = None,
    ) -> str:
        assert self._engine is not None and self._sampling_params is not None
        req_id = f"asr_{uuid.uuid4().hex}"
        prompt_text = self._build_prompt(context=context, forced_language=forced_language)
        if max_tokens is None:
            params = self._sampling_params
        else:
            params = SamplingParams(
                temperature=0.0,
                max_tokens=max_tokens,
                stop_token_ids=self._sampling_params.stop_token_ids,
            )
        prompt_input = {
            "prompt": prompt_text,
            "multi_modal_data": {"audio": [chunk_wav]},
        }
        async with self._chunk_semaphore:
            self._active_chunks += 1
            final_text = ""
            finished = False
            try:
                async for output in self._engine.generate(prompt_input, params, req_id):
                    if output.outputs:
                        final_text = output.outputs[0].text
                    if output.finished:
                        finished = True
                return final_text
            finally:
                self._active_chunks -= 1
                if not finished:
                    try:
                        await self._engine.abort(req_id)
                    except Exception:
                        pass

    @staticmethod
    def _offset_align_result(result: ForcedAlignResult, offset_sec: float) -> ForcedAlignResult:
        return ForcedAlignResult(
            items=[
                ForcedAlignItem(
                    text=item.text,
                    start_time=round(item.start_time + offset_sec, 3),
                    end_time=round(item.end_time + offset_sec, 3),
                )
                for item in result.items
            ]
        )

    async def transcribe_bytes(
        self,
        *,
        payload: bytes,
        language: str,
        prompt: str,
        return_time_stamps: bool,
    ) -> ASRTranscription:
        if not self.ready or self._engine is None:
            raise HTTPException(status_code=503, detail="ASR engine is not ready")
        if return_time_stamps and self._aligner_batcher is None:
            raise HTTPException(status_code=400, detail="ForcedAligner is disabled on this server")

        forced_language = _normalize_openai_language(language) if language.strip() else None
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        t_start = time.monotonic()
        self._requests_total += 1

        async with self._req_semaphore:
            self._active_requests += 1
            try:
                loop = asyncio.get_running_loop()
                wav = await loop.run_in_executor(self._decode_pool, decode_audio_bytes, payload)
                duration_s = round(len(wav) / float(SAMPLE_RATE), 3)
                t_decoded = time.monotonic()

                chunks = await loop.run_in_executor(
                    self._decode_pool,
                    split_audio_into_chunks,
                    wav,
                    SAMPLE_RATE,
                    self.config.max_chunk_seconds,
                )

                raw_outputs = await asyncio.wait_for(
                    asyncio.gather(
                        *(
                            self._infer_chunk_asr(
                                chunk_wav,
                                context=prompt,
                                forced_language=forced_language,
                            )
                            for chunk_wav, _offset in chunks
                        )
                    ),
                    timeout=self.config.request_timeout_seconds,
                )
                t_asr = time.monotonic()

                chunk_langs: list[str] = []
                chunk_texts: list[str] = []
                for raw in raw_outputs:
                    lang_pred, text_pred = parse_asr_output(raw, user_language=forced_language)
                    chunk_langs.append(lang_pred)
                    chunk_texts.append(text_pred)

                merged_align: ForcedAlignResult | None = None
                align_batch_size = 0
                if return_time_stamps and self._aligner_batcher is not None:
                    align_tasks = []
                    align_offsets: list[float] = []
                    for (chunk_wav, offset_sec), text_pred, lang_pred in zip(
                        chunks, chunk_texts, chunk_langs, strict=True
                    ):
                        if not text_pred.strip():
                            continue
                        align_offsets.append(offset_sec)
                        align_tasks.append(self._aligner_batcher.align_one(chunk_wav, text_pred, lang_pred))

                    aligned_items: list[ForcedAlignItem] = []
                    if align_tasks:
                        align_outcomes = await asyncio.wait_for(
                            asyncio.gather(*align_tasks),
                            timeout=self.config.request_timeout_seconds,
                        )
                        for offset_sec, (res, bsize) in zip(align_offsets, align_outcomes, strict=True):
                            align_batch_size = max(align_batch_size, bsize)
                            shifted = self._offset_align_result(res, offset_sec)
                            aligned_items.extend(shifted.items)
                    merged_align = ForcedAlignResult(items=aligned_items)

                t_end = time.monotonic()
                _log_event(
                    "transcribe_finished",
                    request_id=req_id,
                    duration_s=duration_s,
                    chunks=len(chunks),
                    decode_s=round(t_decoded - t_start, 3),
                    asr_s=round(t_asr - t_decoded, 3),
                    align_s=round(t_end - t_asr, 3),
                    total_s=round(t_end - t_start, 3),
                    align_batch_size=align_batch_size,
                    active_requests=self._active_requests,
                    active_chunks=self._active_chunks,
                    timestamps=return_time_stamps,
                )
                return ASRTranscription(
                    language=merge_languages(chunk_langs),
                    text="".join(chunk_texts),
                    time_stamps=merged_align,
                    duration=duration_s,
                )
            except asyncio.TimeoutError as exc:
                self._errors_total += 1
                _log_event("transcribe_timeout", request_id=req_id, timeout_s=self.config.request_timeout_seconds)
                raise HTTPException(status_code=504, detail="ASR inference timed out") from exc
            except HTTPException:
                self._errors_total += 1
                raise
            except ValueError as exc:
                self._errors_total += 1
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                self._errors_total += 1
                logger.exception("Transcription failed for %s", req_id)
                raise HTTPException(status_code=500, detail=f"ASR internal error: {exc}") from exc
            finally:
                self._active_requests -= 1

    def health_snapshot(self) -> dict[str, Any]:
        aligner_stats = self._aligner_batcher.stats if self._aligner_batcher is not None else {}
        return {
            "status": "ok" if self.ready else "starting",
            "gpu_profile": self.config.gpu_profile,
            "model": self.config.model_name,
            "aligner_enabled": self._aligner_batcher is not None,
            "active_requests": self._active_requests,
            "active_chunks": self._active_chunks,
            "max_concurrent_requests": self.config.max_concurrent_requests,
            "max_num_seqs": self.config.max_num_seqs,
            "max_active_chunks": self.config.max_active_chunks,
            "decode_workers": self.config.decode_workers,
            "requests_total": self._requests_total,
            "errors_total": self._errors_total,
            **aligner_stats,
        }


def _assign_speaker(start: float, end: float, spans: list[dict[str, Any]]) -> str | None:
    best_speaker: str | None = None
    best_overlap = 0.0
    for span in spans:
        ov = min(end, float(span["end"])) - max(start, float(span["start"]))
        if ov > best_overlap:
            best_overlap = ov
            best_speaker = str(span["speaker"])
    return best_speaker


def create_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = config or ServerConfig.from_env()
    runtime = ConcurrentAsrRuntime(cfg)
    upload_limit_bytes = cfg.max_upload_mb * 1024 * 1024
    diar_client_holder: dict[str, httpx.AsyncClient | None] = {"client": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.diarization_enabled and cfg.diarization_internal_url:
            diar_client_holder["client"] = httpx.AsyncClient(
                base_url=cfg.diarization_internal_url,
                timeout=httpx.Timeout(cfg.request_timeout_seconds, connect=5.0),
                limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
                trust_env=False,
            )
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()
            client = diar_client_holder.get("client")
            if client is not None:
                await client.aclose()
                diar_client_holder["client"] = None

    app = FastAPI(title="Qwen3-ASR Concurrent + Integrated Diarization Gateway", lifespan=lifespan)

    def _get_diar_client() -> httpx.AsyncClient:
        client = diar_client_holder.get("client")
        if client is None:
            raise HTTPException(status_code=503, detail="Diarization service is disabled on this server")
        return client

    async def _proxy_to_diarization(request: Request, target_path: str) -> Response:
        client = _get_diar_client()
        body = await request.body()
        if len(body) > upload_limit_bytes + 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"Payload exceeds {cfg.max_upload_mb} MB limit")
        forward_headers: dict[str, str] = {}
        for header_name in ("authorization", "content-type", "accept"):
            val = request.headers.get(header_name)
            if val:
                forward_headers[header_name] = val
        try:
            upstream = await client.request(
                method=request.method,
                url=target_path,
                params=request.query_params,
                content=body,
                headers=forward_headers,
            )
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail="Diarization worker timed out") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail=f"Diarization worker unavailable: {exc}") from exc

        media_type = upstream.headers.get("content-type", "application/json")
        return Response(content=upstream.content, status_code=upstream.status_code, media_type=media_type)

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        snap = runtime.health_snapshot()
        diar_ready = True
        if cfg.diarization_enabled and cfg.diarization_internal_url:
            client = diar_client_holder.get("client")
            try:
                assert client is not None
                r = await client.get("/health/ready", timeout=3.0)
                if r.status_code == 200:
                    snap["diarization"] = r.json()
                else:
                    diar_ready = False
                    snap["diarization"] = {"ready": False, "status_code": r.status_code}
            except Exception as exc:
                diar_ready = False
                snap["diarization"] = {"ready": False, "error": str(exc)}
        else:
            snap["diarization"] = {"enabled": False}

        overall_ready = runtime.ready and (diar_ready or cfg.diarization_optional)
        snap["status"] = "ok" if overall_ready else "starting"
        return JSONResponse(status_code=200 if overall_ready else 503, content=snap)

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model_name,
                    "object": "model",
                    "created": runtime.started_at,
                    "owned_by": "qwen3-asr-concurrent",
                }
            ],
        }

    @app.get("/v1/models/{requested_model:path}")
    async def retrieve_model(requested_model: str) -> dict[str, Any]:
        _validate_model(requested_model, cfg.model_name)
        return {
            "id": cfg.model_name if requested_model in MODEL_ALIASES else requested_model,
            "object": "model",
            "created": runtime.started_at,
            "owned_by": "qwen3-asr-concurrent",
        }

    @app.api_route("/diarization/{subpath:path}", methods=["GET", "POST"])
    async def diarization_proxy(subpath: str, request: Request) -> Response:
        clean = subpath.lstrip("/")
        if clean not in {"health", "snapshot", "finish", "file", "abandon"}:
            raise HTTPException(status_code=404, detail="Unknown diarization endpoint")
        return await _proxy_to_diarization(request, f"/{clean}")

    @app.post("/v1/audio/diarization")
    async def audio_diarization_proxy(request: Request) -> Response:
        return await _proxy_to_diarization(request, "/v1/audio/diarization")

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        if not runtime.ready:
            raise HTTPException(status_code=503, detail="ASR engine is starting")
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(status_code=400, detail="Missing required multipart file field: file")

        filename = upload.filename or "audio.wav"
        content_type = upload.content_type or "application/octet-stream"
        try:
            model = _form_string(form, "model")
            _validate_model(model, cfg.model_name)

            language = _form_string(form, "language")
            if language.strip():
                try:
                    _normalize_openai_language(language)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

            response_format = _validate_response_format(_form_string(form, "response_format", "json"))
            timestamp_granularities = _validate_timestamp_granularities(_form_list(form, "timestamp_granularities"))
            if timestamp_granularities and response_format != "verbose_json":
                raise HTTPException(
                    status_code=400,
                    detail="timestamp_granularities requires response_format=verbose_json",
                )
            _validate_temperature(_form_string(form, "temperature"))
            stream = _form_bool(form, "stream")
            if stream and response_format not in {"json", "text"}:
                raise HTTPException(status_code=400, detail="stream=true supports response_format json or text")
            prompt = _form_string(form, "prompt")
            diarize_flag = _form_bool(form, "diarize")

            chunks: list[bytes] = []
            total = 0
            while True:
                piece = await upload.read(1024 * 1024)
                if not piece:
                    break
                total += len(piece)
                if total > upload_limit_bytes:
                    raise HTTPException(status_code=413, detail=f"Audio upload exceeds {cfg.max_upload_mb} MB limit")
                chunks.append(piece)
            payload = b"".join(chunks)
        finally:
            await upload.close()

        effective_granularities = ["segment"] if response_format in {"srt", "vtt"} else list(timestamp_granularities)
        need_timestamps = bool(effective_granularities) or (diarize_flag and response_format == "verbose_json")

        async def _run_diarization() -> dict[str, Any] | None:
            if not diarize_flag:
                return None
            client = _get_diar_client()
            resp = await client.post(
                "/v1/audio/diarization",
                files={"file": (filename, payload, content_type)},
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
            return resp.json()

        item, diar_payload = await asyncio.gather(
            runtime.transcribe_bytes(
                payload=payload,
                language=language,
                prompt=prompt,
                return_time_stamps=need_timestamps,
            ),
            _run_diarization(),
        )

        if stream:
            return _stream_response(item)

        resp = _json_response(
            item,
            response_format=response_format,
            timestamp_granularities=timestamp_granularities or (["word"] if diarize_flag and response_format == "verbose_json" else []),
        )
        if diar_payload is not None and response_format == "verbose_json":
            if isinstance(resp, dict):
                body_dict = resp
                status_code = 200
            elif isinstance(resp, JSONResponse):
                body_dict = json.loads(resp.body.decode("utf-8"))
                status_code = resp.status_code
            else:
                return resp
            spans = diar_payload.get("spans", [])
            for key in ("words", "segments"):
                if isinstance(body_dict.get(key), list):
                    for entry in body_dict[key]:
                        if "start" in entry and "end" in entry:
                            entry["speaker"] = _assign_speaker(float(entry["start"]), float(entry["end"]), spans)
            body_dict["diarization"] = diar_payload
            return JSONResponse(content=body_dict, status_code=status_code)
        return resp

    return app


def main() -> None:
    cfg = ServerConfig.from_env()
    uvicorn_kwargs: dict[str, Any] = {
        "host": cfg.host,
        "port": cfg.port,
        "log_level": "info",
        "access_log": True,
    }
    if cfg.uvicorn_limit_concurrency > 0:
        uvicorn_kwargs["limit_concurrency"] = cfg.uvicorn_limit_concurrency
    uvicorn.run(create_app(cfg), **uvicorn_kwargs)


if __name__ == "__main__":
    main()
