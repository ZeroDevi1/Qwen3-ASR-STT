from __future__ import annotations

import hashlib
import io
import os
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASES_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

SEGMENTATION_FILE = "segmentation.onnx"
SEGMENTATION_ARCHIVE = f"{RELEASES_BASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
SEGMENTATION_MEMBER = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
SEGMENTATION_SHA256 = "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"

DEFAULT_EMBEDDING_MODEL = "campplus"


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    filename: str
    url: str
    sha256: str | None = None
    fallback_filenames: tuple[str, ...] = ()


EMBEDDING_REGISTRY: dict[str, EmbeddingSpec] = {
    "campplus": EmbeddingSpec(
        name="campplus",
        filename="embedding.onnx",
        url=f"{RELEASES_BASE}/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        sha256="f682b514c05d947ee3fa91cd6ec6c5c7543479a128373fa29b1faedccd21fd11",
        fallback_filenames=("3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",),
    ),
    "campplus_en": EmbeddingSpec(
        name="campplus_en",
        filename="campplus_en.onnx",
        url=f"{RELEASES_BASE}/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    ),
    "eres2netv2": EmbeddingSpec(
        name="eres2netv2",
        filename="eres2netv2.onnx",
        url=f"{RELEASES_BASE}/speaker-recongition-models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        sha256="eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5",
        fallback_filenames=("3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",),
    ),
    "wespeaker_zh_resnet34": EmbeddingSpec(
        name="wespeaker_zh_resnet34",
        filename="wespeaker_zh_resnet34.onnx",
        url=f"{RELEASES_BASE}/speaker-recongition-models/wespeaker_zh_cnceleb_resnet34_LM.onnx",
        fallback_filenames=("wespeaker_zh_cnceleb_resnet34_LM.onnx",),
    ),
}

DOWNLOAD_TIMEOUT_S = 300


def resolve_model_dir(configured: str | Path | None = None) -> Path:
    if configured is not None:
        return Path(configured)
    for key in ("DIARIZATION_MODEL_DIR", "CLINTRACE_DIARIZATION_DIR"):
        raw = os.environ.get(key, "").strip()
        if raw:
            return Path(raw)
    return Path("/app/persistent/models/diarization")


def resolve_embedding_path(model_dir: Path, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> tuple[str, Path]:
    key = (embedding_model or DEFAULT_EMBEDDING_MODEL).strip()
    candidate = Path(key)
    if candidate.is_absolute() or key.endswith(".onnx"):
        resolved = candidate if candidate.is_absolute() else (model_dir / candidate)
        return resolved.stem, resolved

    spec = EMBEDDING_REGISTRY.get(key.lower())
    if spec is None:
        raise ValueError(
            f"Unknown DIARIZATION_EMBEDDING_MODEL={key!r}. "
            f"Supported: {', '.join(sorted(EMBEDDING_REGISTRY))} or a .onnx path."
        )
    primary = model_dir / spec.filename
    if primary.is_file():
        return spec.name, primary
    for alt in spec.fallback_filenames:
        alt_path = model_dir / alt
        if alt_path.is_file():
            return spec.name, alt_path
    return spec.name, primary


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp:
        return resp.read()


def _write_verified(path: Path, data: bytes, expected_sha256: str | None) -> None:
    if expected_sha256 is not None:
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}: got {digest}, expected {expected_sha256}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def ensure_diarization_models(
    model_dir: Path,
    embedding_models: list[str] | tuple[str, ...] = (DEFAULT_EMBEDDING_MODEL,),
    *,
    allow_download: bool = True,
) -> tuple[Path, list[Path]]:
    seg_path = model_dir / SEGMENTATION_FILE
    if not seg_path.is_file():
        if not allow_download:
            raise FileNotFoundError(f"Missing diarization segmentation model: {seg_path}")
        print(f"[diarization] Downloading {SEGMENTATION_ARCHIVE}", flush=True)
        archive_bytes = _download_bytes(SEGMENTATION_ARCHIVE)
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:bz2") as archive:
            member = archive.extractfile(SEGMENTATION_MEMBER)
            if member is None:
                raise RuntimeError(f"Missing {SEGMENTATION_MEMBER} in archive")
            _write_verified(seg_path, member.read(), SEGMENTATION_SHA256)

    emb_paths: list[Path] = []
    for name in embedding_models:
        spec_key, emb_path = resolve_embedding_path(model_dir, name)
        if not emb_path.is_file():
            spec = EMBEDDING_REGISTRY.get(spec_key.lower())
            if not allow_download or spec is None:
                raise FileNotFoundError(f"Missing diarization embedding model ({name}): {emb_path}")
            print(f"[diarization] Downloading {spec.name} from {spec.url}", flush=True)
            _write_verified(emb_path, _download_bytes(spec.url), spec.sha256)
        elif spec_key in EMBEDDING_REGISTRY and EMBEDDING_REGISTRY[spec_key].sha256:
            expected = EMBEDDING_REGISTRY[spec_key].sha256
            if expected and _sha256(emb_path) != expected:
                print(f"[diarization] Warning: {emb_path.name} checksum differs from default", flush=True)
        emb_paths.append(emb_path)

    return seg_path, emb_paths
