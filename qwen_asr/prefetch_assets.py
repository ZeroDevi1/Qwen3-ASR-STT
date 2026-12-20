from __future__ import annotations

import os

from huggingface_hub import snapshot_download


DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B-hf"
DEFAULT_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
KNOWN_MODEL_CHOICES = {
    "qwen3-asr-1.7b-hf": "Qwen/Qwen3-ASR-1.7B-hf",
    "qwen3-asr-0.6b-hf": "Qwen/Qwen3-ASR-0.6B-hf",
}


def _enabled(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _split_items(value: str | None) -> list[str]:
    if not value:
        return []
    items = []
    for item in value.replace(";", ",").split(","):
        cleaned = item.strip()
        if cleaned:
            items.append(cleaned)
    return items


def _split_models(value: str | None) -> list[str]:
    return [KNOWN_MODEL_CHOICES.get(item, item) for item in _split_items(value)]


def _split_patterns(value: str | None) -> list[str] | None:
    patterns = _split_items(value)
    return patterns or None


def _requested_asr_model_ids() -> list[str]:
    models = _split_models(os.getenv("QWEN_ASR_PREFETCH_MODELS"))
    if not models:
        models = [os.getenv("QWEN_ASR_MODEL", DEFAULT_ASR_MODEL)]
    return list(dict.fromkeys(models))


def requested_model_ids() -> list[str]:
    models = _requested_asr_model_ids()

    if _enabled(os.getenv("QWEN_ASR_PREFETCH_ALIGNER"), default=True):
        models.append(os.getenv("QWEN_ASR_ALIGNER_MODEL", DEFAULT_ALIGNER_MODEL))

    return list(dict.fromkeys(models))


def main() -> None:
    models = _requested_asr_model_ids()
    allow_patterns = _split_patterns(os.getenv("QWEN_ASR_PREFETCH_ALLOW_PATTERNS"))

    for model in models:
        print(f"Prefetching Qwen3-ASR model asset: {model}")
        snapshot_download(repo_id=model, allow_patterns=allow_patterns)

    if _enabled(os.getenv("QWEN_ASR_PREFETCH_ALIGNER"), default=True):
        aligner_model = os.getenv("QWEN_ASR_ALIGNER_MODEL", DEFAULT_ALIGNER_MODEL)
        if aligner_model not in models:
            print(f"Prefetching Qwen3 forced aligner: {aligner_model}")
            snapshot_download(repo_id=aligner_model)

    diar_models = _split_items(os.getenv("DIARIZATION_PREFETCH_MODELS"))
    if diar_models:
        from qwen_asr.diarization.models import ensure_diarization_models, resolve_model_dir  # noqa: PLC0415

        target_dir = resolve_model_dir()
        print(f"Prefetching diarization models ({', '.join(diar_models)}) into {target_dir}")
        ensure_diarization_models(target_dir, diar_models, allow_download=True)


if __name__ == "__main__":
    main()
