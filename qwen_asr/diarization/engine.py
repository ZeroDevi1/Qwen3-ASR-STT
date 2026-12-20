"""High-concurrency GPU speaker diarization engine.

Architecture:
- Stage 1: Batched pyannote segmentation-3.0 ONNX (7-class powerset: silence, 3 single-speaker, 3 overlap)
- Stage 2: Parallel CPU 80-dim Kaldi fbank extraction (`kaldi-native-fbank`)
- Stage 3: Batched pluggable ONNX speaker embedding (`campplus` / `eres2netv2` / custom), optional FP16
- Stage 4: Spectral / normalized spectral / AHC clustering with optional centroid post-merge & incremental stream cache
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans

from .models import DEFAULT_EMBEDDING_MODEL, SEGMENTATION_FILE, resolve_embedding_path

logger = logging.getLogger("qwen_asr.diarization")

SPEECH_THRESHOLD = 0.5
AHC_MAX_RECORDS = 40
MIN_SPAN_TICKS = 10


def _env_str(names: tuple[str, ...], default: str) -> str:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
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


def _env_bool(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            return raw in {"1", "true", "yes", "on"}
    return default


def _profile_defaults() -> dict[str, int]:
    profile = os.environ.get("SPEECH_GPU_PROFILE", "32g").strip().lower()
    if profile == "24g":
        return {"gpu_workers": 2, "batch_size": 24, "seg_batch_size": 12}
    if profile == "48g":
        return {"gpu_workers": 4, "batch_size": 32, "seg_batch_size": 16}
    return {"gpu_workers": 3, "batch_size": 32, "seg_batch_size": 16}


@dataclass(frozen=True)
class DiarizerConfig:
    model_dir: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    provider: str = "cuda"
    device: int = 0
    gpu_workers: int = 3
    ort_intra_threads: int = 4
    seg_workers: int = 3
    feature_workers: int = 6
    batch_size: int = 32
    seg_batch_size: int = 16
    seg_mem_limit_mb: int = 1200
    emb_mem_limit_mb: int = 600
    fp16_embedding: bool = False
    cluster_method: str = "spectral"  # spectral | normalized_spectral | ahc
    exclude_overlap: bool = False
    merge_threshold: float = 0.0  # e.g. 0.78 to merge close speaker centroids in normalized_spectral
    window_seconds: float = 1.5
    step_seconds: float = 0.75
    cache_dir: Path = Path("/tmp/asr-cache/diarization")

    @classmethod
    def from_env(cls, model_dir: Path) -> "DiarizerConfig":
        preset = _profile_defaults()
        gpu_workers = _env_int(
            ("DIARIZATION_GPU_WORKERS", "CLINTRACE_DIARIZATION_GPU_WORKERS"),
            preset["gpu_workers"],
        )
        batch_size = _env_int(
            ("DIARIZATION_BATCH_SIZE", "CLINTRACE_DIARIZATION_BATCH_SIZE"),
            preset["batch_size"],
        )
        seg_batch_size = _env_int(
            ("DIARIZATION_SEG_BATCH_SIZE",),
            min(batch_size, preset["seg_batch_size"]),
        )
        seg_workers = _env_int(("DIARIZATION_SEG_WORKERS",), gpu_workers)
        feature_workers = _env_int(("DIARIZATION_FEATURE_WORKERS",), max(2, gpu_workers * 2))
        embedding_model = _env_str(("DIARIZATION_EMBEDDING_MODEL",), DEFAULT_EMBEDDING_MODEL)
        default_emb_mem = 1400 if "eres2net" in embedding_model.lower() else 600
        return cls(
            model_dir=model_dir,
            embedding_model=embedding_model,
            provider=_env_str(("DIARIZATION_PROVIDER",), "cuda").lower(),
            device=_env_int(("DIARIZATION_DEVICE",), 0, minimum=0),
            gpu_workers=gpu_workers,
            ort_intra_threads=_env_int(("DIARIZATION_ORT_INTRA_THREADS",), 4),
            seg_workers=seg_workers,
            feature_workers=feature_workers,
            batch_size=batch_size,
            seg_batch_size=seg_batch_size,
            seg_mem_limit_mb=_env_int(("DIARIZATION_SEG_MEM_LIMIT_MB",), 1200, minimum=128),
            emb_mem_limit_mb=_env_int(("DIARIZATION_EMB_MEM_LIMIT_MB",), default_emb_mem, minimum=128),
            fp16_embedding=_env_bool(("DIARIZATION_FP16_EMBEDDING",), False),
            cluster_method=_env_str(("DIARIZATION_CLUSTER_METHOD",), "spectral").lower(),
            exclude_overlap=_env_bool(("DIARIZATION_EXCLUDE_OVERLAP",), False),
            merge_threshold=_env_float(("DIARIZATION_MERGE_THRESHOLD",), 0.0, minimum=0.0),
            window_seconds=_env_float(("DIARIZATION_WINDOW_SECONDS",), 1.5, minimum=0.5),
            step_seconds=_env_float(("DIARIZATION_STEP_SECONDS",), 0.75, minimum=0.25),
            cache_dir=Path(_env_str(("DIARIZATION_CACHE_DIR",), "/tmp/asr-cache/diarization")),
        )


def _maybe_convert_fp16(src_path: Path, cache_dir: Path) -> tuple[Path, bool]:
    """Use a pre-exported `<stem>.fp16.onnx` next to `src_path` or in `cache_dir` if available.

    Runtime graph rewriting via onnxconverter-common is intentionally avoided because
    stats-pooling Cast / BatchNormalization graphs in CAM++ and ERes2NetV2 are unsafe to rewrite.
    """
    for candidate in (
        src_path.with_suffix(".fp16.onnx"),
        cache_dir / f"{src_path.stem}.fp16.onnx",
    ):
        if candidate.is_file():
            logger.info("Using pre-exported FP16 embedding model: %s", candidate.name)
            return candidate, True
    logger.info("No pre-exported FP16 model found for %s; using FP32", src_path.name)
    return src_path, False


class BatchedDiarizer:
    """Resident GPU speaker diarizer with configurable pools, pluggable embedding models, and stream caching."""

    def __init__(self, config: DiarizerConfig) -> None:
        self.config = config
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.ort_intra_threads
        options.inter_op_num_threads = 1
        # Disable mem_pattern so varying audio tail batch sizes do not fragment CUDA BFCArena.
        options.enable_mem_pattern = False

        self.batch_size = max(1, config.batch_size)
        self.seg_batch_size = max(1, min(self.batch_size, config.seg_batch_size))
        self.gpu_workers = max(1, config.gpu_workers)
        self.provider = config.provider
        self.seg_lock = Lock()
        self.emb_lock = Lock()
        self.seg_pool = ThreadPoolExecutor(
            max_workers=max(config.seg_workers, self.gpu_workers),
            thread_name_prefix="diar-seg",
        )
        self.feature_pool = ThreadPoolExecutor(
            max_workers=max(2, config.feature_workers),
            thread_name_prefix="diar-fbank",
        )

        selected = "CUDAExecutionProvider" if config.provider in {"cuda", "hybrid"} else "CPUExecutionProvider"

        def _cuda_provider(limit_mb: int) -> list[Any]:
            if config.provider not in {"cuda", "hybrid"}:
                return [selected]
            return [
                (
                    selected,
                    {
                        "device_id": str(config.device),
                        "gpu_mem_limit": str(limit_mb * 1024**2),
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            ]

        seg_providers = ["CPUExecutionProvider"] if config.provider == "hybrid" else _cuda_provider(config.seg_mem_limit_mb)
        emb_providers = _cuda_provider(config.emb_mem_limit_mb)

        seg_path = config.model_dir / SEGMENTATION_FILE
        if not seg_path.is_file():
            raise FileNotFoundError(f"Missing segmentation ONNX model: {seg_path}")

        self.embedding_name, raw_emb_path = resolve_embedding_path(config.model_dir, config.embedding_model)
        if not raw_emb_path.is_file():
            raise FileNotFoundError(f"Missing embedding ONNX model ({config.embedding_model}): {raw_emb_path}")

        self.fp16_active = False
        emb_path = raw_emb_path
        if config.fp16_embedding and config.provider in {"cuda", "hybrid"}:
            emb_path, self.fp16_active = _maybe_convert_fp16(raw_emb_path, config.cache_dir)

        self._seg_sessions: list[ort.InferenceSession] = [
            ort.InferenceSession(str(seg_path), options, providers=seg_providers)
            for _ in range(self.gpu_workers)
        ]
        try:
            self._emb_sessions: list[ort.InferenceSession] = [
                ort.InferenceSession(str(emb_path), options, providers=emb_providers)
                for _ in range(self.gpu_workers)
            ]
        except Exception as exc:
            if self.fp16_active:
                logger.warning("FP16 embedding session init failed (%s); falling back to FP32", exc)
                self.fp16_active = False
                emb_path = raw_emb_path
                self._emb_sessions = [
                    ort.InferenceSession(str(emb_path), options, providers=emb_providers)
                    for _ in range(self.gpu_workers)
                ]
            else:
                raise

        self.seg = self._seg_sessions[0]
        self.emb = self._emb_sessions[0]
        self._seg_input_name = self.seg.get_inputs()[0].name
        self._emb_input_name = self.emb.get_inputs()[0].name
        emb_out_shape = self.emb.get_outputs()[0].shape
        self._emb_dim = int(emb_out_shape[-1]) if emb_out_shape and isinstance(emb_out_shape[-1], int) else 192

        self._seg_queue: queue.Queue[ort.InferenceSession] = queue.Queue()
        self._emb_queue: queue.Queue[ort.InferenceSession] = queue.Queue()
        for session in self._seg_sessions:
            self._seg_queue.put(session)
        for session in self._emb_sessions:
            self._emb_queue.put(session)

        if selected not in self.emb.get_providers() or (
            config.provider == "cuda" and selected not in self.seg.get_providers()
        ):
            raise RuntimeError(
                f"Requested provider {selected} unavailable (seg={self.seg.get_providers()}, emb={self.emb.get_providers()}); "
                "refusing silent CPU fallback."
            )

        self.providers = [self.seg.get_providers(), self.emb.get_providers()]
        # pyannote segmentation-3.0 powerset mapping:
        # 0: silence, 1..3: single speaker, 4..6: 2-speaker overlaps
        self.powerset = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
            dtype=np.float32,
        )
        self._window_frames = max(50, int(round(config.window_seconds * 100)))
        self._step_frames = max(25, int(round(config.step_seconds * 100)))

    @contextmanager
    def _acquire_seg(self) -> Iterator[ort.InferenceSession]:
        if self.gpu_workers == 1 and self.provider == "cuda":
            with self.seg_lock:
                yield self.seg
            return
        session = self._seg_queue.get()
        try:
            yield session
        finally:
            self._seg_queue.put(session)

    @contextmanager
    def _acquire_emb(self) -> Iterator[ort.InferenceSession]:
        if self.gpu_workers == 1:
            with self.emb_lock:
                yield self.emb
            return
        session = self._emb_queue.get()
        try:
            yield session
        finally:
            self._emb_queue.put(session)

    def warmup_all(self) -> None:
        """Warm up every ONNX session at full batch size to stabilize CUDA/cuDNN kernels and BFCArena."""
        silence_batch = np.zeros((min(16, self.seg_batch_size), 1, 160000), dtype=np.float32)
        emb_batch = np.ones((self.batch_size, self._window_frames, 80), dtype=np.float32)
        for seg_session in self._seg_sessions:
            seg_session.run(None, {self._seg_input_name: silence_batch})
        for emb_session in self._emb_sessions:
            out = emb_session.run(None, {self._emb_input_name: emb_batch})[0]
            if out.ndim == 2:
                self._emb_dim = int(out.shape[-1])

    def shutdown(self) -> None:
        self.seg_pool.shutdown(wait=True)
        self.feature_pool.shutdown(wait=True)

    def info(self) -> dict[str, Any]:
        return {
            "embedding_model": self.embedding_name,
            "embedding_dim": self._emb_dim,
            "fp16_embedding": self.fp16_active,
            "cluster_method": self.config.cluster_method,
            "exclude_overlap": self.config.exclude_overlap,
            "merge_threshold": self.config.merge_threshold,
            "gpu_workers": self.gpu_workers,
            "ort_intra_threads": self.config.ort_intra_threads,
            "seg_workers": self.config.seg_workers,
            "feature_workers": self.config.feature_workers,
            "batch_size": self.batch_size,
            "seg_batch_size": self.seg_batch_size,
            "seg_mem_limit_mb": self.config.seg_mem_limit_mb,
            "emb_mem_limit_mb": self.config.emb_mem_limit_mb,
            "providers": self.providers,
        }

    def diarize(
        self,
        samples: np.ndarray,
        state: dict[str, Any] | None = None,
        *,
        cluster_method: str | None = None,
        exclude_overlap: bool | None = None,
        merge_threshold: float | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        duration = len(samples) / 16000.0
        eff_cluster = (cluster_method or self.config.cluster_method).lower()
        eff_exclude_overlap = self.config.exclude_overlap if exclude_overlap is None else exclude_overlap
        eff_merge_threshold = self.config.merge_threshold if merge_threshold is None else merge_threshold

        if state is None:
            feat_fut = self.feature_pool.submit(self._features, samples, None)
            starts, local_masks, new_windows = self._segment(samples, None)
            segmented = time.perf_counter()
            features, features_at = feat_fut.result()
        else:
            starts, local_masks, new_windows = self._segment(samples, state)
            segmented = time.perf_counter()
            features, features_at = self._features(samples, state)

        records, buckets, speech = self._windows(
            features,
            features_at,
            starts,
            local_masks,
            exclude_overlap=eff_exclude_overlap,
        )
        prepared = time.perf_counter()
        embeddings, new_embeddings = self._embed(records, buckets, state)
        embedded = time.perf_counter()
        labels = self._cluster(
            embeddings,
            method=eff_cluster,
            merge_threshold=eff_merge_threshold,
        )
        spans, n_speakers = self._merge(duration, labels, records, features_at, speech)
        finished = time.perf_counter()
        return {
            "seconds": finished - started,
            "duration": duration,
            "speakers": n_speakers,
            "spans": spans,
            "embeddings": len(records),
            "embedding_model": self.embedding_name,
            "fp16_embedding": self.fp16_active,
            "cluster_method": eff_cluster,
            "exclude_overlap": eff_exclude_overlap,
            "segmentation": segmented - started,
            "features": prepared - segmented,
            "embedding": embedded - prepared,
            "cluster_and_merge": finished - embedded,
            "new_segmentation_windows": new_windows,
            "new_embeddings": new_embeddings,
        }

    def _segment(self, samples: np.ndarray, state: dict[str, Any] | None) -> tuple[list[int], list[np.ndarray], int]:
        window = 160000
        starts = list(range(0, max(1, len(samples) - window + 1), 16000))
        if starts[-1] + window < len(samples):
            starts.append(max(0, len(samples) - window))

        def segment(offsets: list[int]) -> np.ndarray:
            batch = np.zeros((len(offsets), 1, window), dtype=np.float32)
            for j, offset in enumerate(offsets):
                chunk = samples[offset : offset + window]
                batch[j, 0, : len(chunk)] = chunk
            if self.provider == "cuda":
                with self._acquire_seg() as seg_session:
                    scores = seg_session.run(None, {self._seg_input_name: batch})[0]
            else:
                scores = self.seg.run(None, {self._seg_input_name: batch})[0]
            return self.powerset[scores.argmax(-1)]

        seg_cache = state.setdefault("segmentation", {}) if state is not None else {}

        def key(offset: int) -> tuple[int, int]:
            return (offset, min(window, len(samples) - offset))

        pending = [offset for offset in starts if key(offset) not in seg_cache]
        chunks = [pending[first : first + self.seg_batch_size] for first in range(0, len(pending), self.seg_batch_size)]
        for offsets, masks in zip(chunks, self.seg_pool.map(segment, chunks), strict=True):
            for offset, mask in zip(offsets, masks, strict=True):
                seg_cache[key(offset)] = mask
        local_masks = [seg_cache[key(offset)] for offset in starts]
        return (starts, local_masks, len(pending))

    @staticmethod
    def _features(samples: np.ndarray, state: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = 80
        opts.mel_opts.low_freq = 20
        opts.mel_opts.high_freq = 0
        if state is not None:
            previous = state.get("received", 0)
            if len(samples) < previous:
                raise ValueError("Audio stream cannot rewind")
            fbank = state.setdefault("fbank", knf.OnlineFbank(opts))
            fbank.accept_waveform(16000, samples[previous:] * 32768.0)
            frames = state.setdefault("frames", [])
            frames.extend(fbank.get_frame(i) for i in range(len(frames), fbank.num_frames_ready))
            state["received"] = len(samples)
            features = np.stack(frames)
        else:
            fbank = knf.OnlineFbank(opts)
            fbank.accept_waveform(16000, samples * 32768.0)
            fbank.input_finished()
            features = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        features_at = (np.arange(len(features)) * 160 + 200) / 16000.0
        return (features, features_at)

    def _windows(
        self,
        features: np.ndarray,
        features_at: np.ndarray,
        starts: list[int],
        local_masks: list[np.ndarray],
        *,
        exclude_overlap: bool = False,
    ) -> tuple[list[tuple[float, np.ndarray]], dict[int, list[tuple[int, np.ndarray]]], np.ndarray]:
        records: list[tuple[float, np.ndarray]] = []
        buckets: dict[int, list[tuple[int, np.ndarray]]] = {}
        speech_votes = np.zeros(len(features), dtype=np.float32)
        overlap_votes = np.zeros(len(features), dtype=np.float32)
        speech_counts = np.zeros(len(features), dtype=np.float32)

        for offset, mask in zip(starts, local_masks, strict=True):
            begin = offset / 16000.0
            ids = np.flatnonzero((features_at >= begin) & (features_at < begin + 10.0))
            if ids.size == 0:
                continue
            mask_ids = np.clip(np.rint((features_at[ids] - begin - 0.03125) / 0.016875).astype(int), 0, len(mask) - 1)
            active_counts = mask[mask_ids].sum(-1)
            speech_votes[ids] += (active_counts >= 1.0).astype(np.float32)
            overlap_votes[ids] += (active_counts >= 2.0).astype(np.float32)
            speech_counts[ids] += 1.0

        denom = np.maximum(speech_counts, 1.0)
        speech = (speech_votes / denom) >= SPEECH_THRESHOLD
        single_speaker = speech & ((overlap_votes / denom) < SPEECH_THRESHOLD)

        length = self._window_frames
        step = self._step_frames
        offsets = list(range(0, max(1, len(features) - length + 1), step))
        if len(features) > length and offsets[-1] + length < len(features):
            offsets.append(len(features) - length)

        eligibility = single_speaker if exclude_overlap else speech
        for start in offsets:
            win_speech = speech[start : start + length]
            if win_speech.mean() < SPEECH_THRESHOLD:
                continue
            if exclude_overlap and eligibility[start : start + length].mean() < 0.35:
                continue
            chunk = features[start : start + length].copy()
            chunk -= chunk.mean(0, keepdims=True)
            idx = len(records)
            records.append((start * 0.01, np.ones(len(chunk), dtype=np.float32)))
            buckets.setdefault(length, []).append((idx, chunk))

        # Fallback: if overlap filtering dropped every window on heavy overlap audio, use standard speech mask.
        if exclude_overlap and not records and speech.any():
            for start in offsets:
                if speech[start : start + length].mean() < SPEECH_THRESHOLD:
                    continue
                chunk = features[start : start + length].copy()
                chunk -= chunk.mean(0, keepdims=True)
                idx = len(records)
                records.append((start * 0.01, np.ones(len(chunk), dtype=np.float32)))
                buckets.setdefault(length, []).append((idx, chunk))

        return (records, buckets, speech)

    def _embed(
        self,
        records: list[tuple[float, np.ndarray]],
        buckets: dict[int, list[tuple[int, np.ndarray]]],
        state: dict[str, Any] | None,
    ) -> tuple[np.ndarray, int]:
        embeddings = np.zeros((len(records), self._emb_dim), dtype=np.float32)
        counts = np.zeros(len(records), dtype=np.float32)
        emb_cache = state.setdefault("embedding", {}) if state is not None else {}
        new_embeddings = 0
        for length, items in sorted(buckets.items()):
            for first in range(0, len(items), self.batch_size):
                group = items[first : first + self.batch_size]
                batch = np.stack(
                    [np.tile(frames, (int(np.ceil(length / len(frames))), 1))[:length] for _, frames in group]
                ).astype(np.float32)
                keys = [hashlib.sha256(frames.tobytes()).digest() for frames in batch]
                missing = [i for i, key in enumerate(keys) if key not in emb_cache]
                if missing:
                    with self._acquire_emb() as emb_session:
                        calculated = emb_session.run(None, {self._emb_input_name: batch[missing]})[0]
                    calculated = np.asarray(calculated, dtype=np.float32)
                    if calculated.ndim == 1:
                        calculated = calculated[None, :]
                    if calculated.shape[-1] != embeddings.shape[-1]:
                        self._emb_dim = int(calculated.shape[-1])
                        embeddings = np.zeros((len(records), self._emb_dim), dtype=np.float32)
                    new_embeddings += len(missing)
                    for i, embedding in zip(missing, calculated, strict=True):
                        emb_cache[keys[i]] = embedding
                output = [emb_cache[key] for key in keys]
                for (idx, _), embedding in zip(group, output, strict=True):
                    embeddings[idx] += embedding / max(float(np.linalg.norm(embedding)), 1e-8)
                    counts[idx] += 1.0
        embeddings /= np.maximum(counts[:, None], 1.0)
        return (embeddings, new_embeddings)

    @staticmethod
    def _post_merge_close_clusters(embeddings: np.ndarray, labels: np.ndarray, merge_threshold: float) -> np.ndarray:
        if merge_threshold <= 0.0 or len(embeddings) <= 1:
            return labels
        labels = labels.copy()
        while True:
            uniq = np.unique(labels)
            if len(uniq) <= 1:
                break
            centroids = []
            for cid in uniq:
                c = embeddings[labels == cid].mean(axis=0)
                c /= max(float(np.linalg.norm(c)), 1e-8)
                centroids.append(c)
            mat = np.stack(centroids)
            sim = mat @ mat.T
            np.fill_diagonal(sim, -1.0)
            best_flat = int(np.argmax(sim))
            i, j = divmod(best_flat, len(uniq))
            if float(sim[i, j]) < merge_threshold:
                break
            labels[labels == uniq[j]] = uniq[i]
        return labels

    @classmethod
    def _cluster(
        cls,
        embeddings: np.ndarray,
        *,
        method: str = "spectral",
        merge_threshold: float = 0.0,
    ) -> np.ndarray:
        n = len(embeddings)
        if n <= 1:
            return np.zeros(n, dtype=int)

        normed = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)

        if method == "ahc" or n < AHC_MAX_RECORDS:
            distances = np.clip(pdist(normed, metric="cosine"), 0.0, 2.0)
            labels = fcluster(linkage(distances, method="average"), 0.6, criterion="distance") - 1
            return cls._post_merge_close_clusters(normed, labels, merge_threshold)

        affinity = np.maximum(normed @ normed.T, 0.0)
        keep = max(6, int(np.ceil(n * 0.02)))
        for row in affinity:
            row[np.argsort(row)[:-keep]] = 0.0
        affinity = (affinity + affinity.T) * 0.5
        np.fill_diagonal(affinity, 0.0)

        if method == "normalized_spectral":
            deg = affinity.sum(axis=1)
            inv_sqrt_deg = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
            norm_aff = affinity * inv_sqrt_deg[:, None] * inv_sqrt_deg[None, :]
            laplacian = np.eye(n, dtype=np.float32) - norm_aff
            max_k = min(10, n - 1)
            values, vectors = eigh(laplacian, subset_by_index=[0, max_k])
            gaps = np.diff(values)
            count = int(np.argmax(gaps)) + 1
            proj = vectors[:, :count]
            proj /= np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8)
            labels = KMeans(n_clusters=count, random_state=0, n_init=10).fit_predict(proj)
            effective_merge = merge_threshold if merge_threshold > 0.0 else 0.78
            return cls._post_merge_close_clusters(normed, labels, effective_merge)

        # Default: original unnormalized Laplacian spectral clustering (verified live5 baseline)
        laplacian = np.diag(affinity.sum(1)) - affinity
        values, vectors = eigh(laplacian, subset_by_index=[0, min(10, n - 1)])
        count = int(np.argmax(np.diff(values))) + 1
        labels = KMeans(n_clusters=count, random_state=0, n_init=10).fit_predict(vectors[:, :count])
        return cls._post_merge_close_clusters(normed, labels, merge_threshold)

    @staticmethod
    def _merge(
        duration: float,
        labels: np.ndarray,
        records: list[tuple[float, np.ndarray]],
        features_at: np.ndarray,
        speech: np.ndarray,
    ) -> tuple[list[list[Any]], int]:
        speaker_ids = np.unique(labels)
        labels = np.searchsorted(speaker_ids, labels)
        n_speakers = len(speaker_ids)
        votes = np.zeros((n_speakers, int(np.ceil(duration * 100))), dtype=np.float32)
        activity = np.zeros_like(votes, dtype=bool)
        if records:
            centers = np.array([begin + len(mask) * 0.005 for begin, mask in records])
            ticks = np.arange(votes.shape[1]) * 0.01
            right = np.clip(np.searchsorted(centers, ticks), 0, len(centers) - 1)
            left = np.maximum(right - 1, 0)
            nearest = np.where(np.abs(ticks - centers[left]) <= np.abs(ticks - centers[right]), left, right)
            voiced = np.interp(ticks, features_at, speech.astype(float), left=0, right=0) >= SPEECH_THRESHOLD
            for speaker in range(n_speakers):
                activity[speaker] = (labels[nearest] == speaker) & voiced
        spans: list[list[Any]] = []
        for speaker, active in enumerate(activity):
            edges = np.diff(np.r_[False, active, False].astype(int))
            for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                if stop - start >= MIN_SPAN_TICKS:
                    spans.append([int(speaker), round(start / 100, 3), round(min(stop / 100, duration), 3)])
        spans.sort(key=lambda row: row[1])
        return (spans, n_speakers)
