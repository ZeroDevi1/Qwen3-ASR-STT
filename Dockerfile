ARG BASE_PYTHON_IMAGE=python:3.13-slim
FROM ${BASE_PYTHON_IMAGE} AS base

ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PYTORCH_EXTRA_INDEX_URL=
ARG REQUIREMENTS_FILE=requirements.in

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/app/persistent/models/huggingface \
    TORCHINDUCTOR_CACHE_DIR=/app/persistent/cache/torchinductor \
    VLLM_CACHE_ROOT=/app/persistent/cache/vllm \
    CUDA_HOME=/usr/local/lib/python3.13/site-packages/nvidia/cu13

WORKDIR /app

RUN if [ -n "${APT_MIRROR}" ] && [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends build-essential ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.in requirements.txt /app/

RUN python -m pip install -i "${PIP_INDEX_URL}" --upgrade pip "setuptools>=78.1.1,<81.0.0" wheel \
    && if [ -n "${PYTORCH_EXTRA_INDEX_URL}" ]; then \
        python -m pip install -i "${PIP_INDEX_URL}" --extra-index-url "${PYTORCH_EXTRA_INDEX_URL}" -r "/app/${REQUIREMENTS_FILE}"; \
    else \
        python -m pip install -i "${PIP_INDEX_URL}" -r "/app/${REQUIREMENTS_FILE}"; \
    fi

# Register all pip-installed NVIDIA CUDA 13 / cuDNN 9 shared libraries with ldconfig so
# both PyTorch (vLLM) and ONNX Runtime CUDAExecutionProvider resolve them cleanly.
RUN python -c "import pathlib, sysconfig; root = pathlib.Path(sysconfig.get_paths()['purelib']) / 'nvidia'; libs = sorted({str(p) for p in root.rglob('lib') if p.is_dir()}); pathlib.Path('/etc/ld.so.conf.d/nvidia-pip.conf').write_text('\n'.join(libs) + '\n'); print('Registered NVIDIA lib dirs:', len(libs))" \
    && ldconfig \
    && if [ -d /usr/local/lib/python3.13/site-packages/nvidia/cu13/lib ]; then \
        ln -sfn lib /usr/local/lib/python3.13/site-packages/nvidia/cu13/lib64; \
        if [ -f /usr/local/lib/python3.13/site-packages/nvidia/cu13/lib/libcudart.so.13 ]; then \
            ln -sfn libcudart.so.13 /usr/local/lib/python3.13/site-packages/nvidia/cu13/lib/libcudart.so; \
        fi; \
    fi

FROM base AS app-builder

COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md VERSION /app/
COPY qwen_asr /app/qwen_asr
COPY assets/qwen3_asr_favicon.webp assets/qwen3_asr_logo_horizontal.webp assets/hangrylabs_logo.webp /app/assets/
COPY testbench /app/testbench

RUN python -m pip install -e . --no-deps

FROM base AS asset-builder

ARG QWEN_ASR_PREFETCH_MODELS=Qwen/Qwen3-ASR-0.6B-hf,Qwen/Qwen3-ASR-1.7B-hf
ARG QWEN_ASR_PREFETCH_ALLOW_PATTERNS=
ARG QWEN_ASR_PREFETCH_ALIGNER=1
ARG QWEN_ASR_ALIGNER_MODEL=Qwen/Qwen3-ForcedAligner-0.6B-hf
ARG DIARIZATION_PREFETCH_MODELS=campplus,eres2netv2
ENV QWEN_ASR_PREFETCH_MODELS=${QWEN_ASR_PREFETCH_MODELS} \
    QWEN_ASR_PREFETCH_ALLOW_PATTERNS=${QWEN_ASR_PREFETCH_ALLOW_PATTERNS} \
    QWEN_ASR_PREFETCH_ALIGNER=${QWEN_ASR_PREFETCH_ALIGNER} \
    QWEN_ASR_ALIGNER_MODEL=${QWEN_ASR_ALIGNER_MODEL} \
    DIARIZATION_PREFETCH_MODELS=${DIARIZATION_PREFETCH_MODELS} \
    DIARIZATION_MODEL_DIR=/app/persistent/models/diarization

COPY qwen_asr/__init__.py qwen_asr/prefetch_assets.py /app/qwen_asr/
COPY qwen_asr/diarization /app/qwen_asr/diarization

RUN python -u -m qwen_asr.prefetch_assets \
    && python -c "import os, pathlib, sys; from qwen_asr.prefetch_assets import requested_model_ids; root=pathlib.Path(os.getenv('HF_HOME','/app/persistent/models/huggingface'))/'hub'; required=requested_model_ids(); missing=[model for model in required if not any((root / ('models--' + model.replace('/', '--')) / 'snapshots').glob('*'))]; print('Validated baked ASR model assets:', ', '.join(required)); print('Missing baked ASR model assets:', ', '.join(missing), file=sys.stderr) if missing else None; sys.exit(1 if missing else 0)"

FROM ${BASE_PYTHON_IMAGE} AS runtime-base

ARG APT_MIRROR=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/app/persistent/models/huggingface \
    TORCHINDUCTOR_CACHE_DIR=/app/persistent/cache/torchinductor \
    VLLM_CACHE_ROOT=/app/persistent/cache/vllm \
    FLASHINFER_WORKSPACE_BASE=/app/persistent/cache/flashinfer \
    TRITON_CACHE_DIR=/app/persistent/cache/triton \
    QWEN_ASR_SETTINGS_PATH=/app/persistent/app/settings.json \
    DIARIZATION_MODEL_DIR=/app/persistent/models/diarization \
    CUDA_HOME=/usr/local/lib/python3.13/site-packages/nvidia/cu13 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TRANSFORMERS_VERBOSITY=error \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.6 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    QWEN_ASR_SERVER_MODE=concurrent \
    SPEECH_GPU_PROFILE=32g \
    ENABLE_ASR=1 \
    ENABLE_DIARIZATION=1 \
    DIARIZATION_OPTIONAL=0 \
    DIARIZATION_INTERNAL_PORT=19100 \
    QWEN_ASR_MODEL=Qwen/Qwen3-ASR-1.7B-hf \
    QWEN_ASR_ALIGNER_MODEL=Qwen/Qwen3-ForcedAligner-0.6B-hf \
    QWEN_ASR_ENABLE_ALIGNER=1 \
    QWEN_ASR_ALIGNER_TORCH_COMPILE=0 \
    QWEN_ASR_KV_CACHE_DTYPE=fp8 \
    QWEN_ASR_VLLM_DTYPE=bfloat16 \
    QWEN_ASR_MAX_MODEL_LEN=8192 \
    QWEN_ASR_MAX_NEW_TOKENS=2048 \
    QWEN_ASR_ENABLE_PREFIX_CACHING=0 \
    QWEN_ASR_MAX_CONCURRENT_REQUESTS=64 \
    QWEN_ASR_REQUEST_TIMEOUT_SECONDS=300 \
    QWEN_ASR_DECODE_WORKERS=8 \
    QWEN_ASR_MAX_UPLOAD_MB=100 \
    QWEN_ASR_ALIGNER_WORKERS=1 \
    QWEN_ASR_ALIGNER_BATCH_WINDOW_MS=25 \
    QWEN_ASR_STARTUP_WARMUP=1 \
    DIARIZATION_EMBEDDING_MODEL=campplus \
    DIARIZATION_CLUSTER_METHOD=spectral \
    DIARIZATION_EXCLUDE_OVERLAP=0 \
    DIARIZATION_FP16_EMBEDDING=0 \
    DIARIZATION_PROVIDER=cuda \
    DIARIZATION_BATCH_SIZE=32 \
    DIARIZATION_SEG_BATCH_SIZE=16 \
    DIARIZATION_SEG_MEM_LIMIT_MB=1200 \
    DIARIZATION_EMB_MEM_LIMIT_MB=600 \
    DIARIZATION_ORT_INTRA_THREADS=4 \
    DIARIZATION_CONCURRENCY=24 \
    DIARIZATION_MAX_SESSIONS=24

WORKDIR /app

RUN if [ -n "${APT_MIRROR}" ] && [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends build-essential ffmpeg libsndfile1 \
    && mkdir -p /app/persistent/models/huggingface /app/persistent/models/diarization /app/persistent/cache/torchinductor /app/persistent/cache/vllm /app/persistent/cache/flashinfer /app/persistent/cache/triton /app/persistent/app /app/persistent/mcp-input \
    && rm -rf /var/lib/apt/lists/*

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=240s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4).read()"]

CMD ["python", "-u", "-m", "qwen_asr.unified_entrypoint"]

FROM runtime-base AS tiny

ENV HF_HUB_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0

COPY --from=base /usr/local /usr/local
COPY --from=base /etc/ld.so.conf.d/nvidia-pip.conf /etc/ld.so.conf.d/nvidia-pip.conf
COPY --from=app-builder /app /app
RUN ldconfig && python -m pip install -e /app --no-deps --no-build-isolation

FROM runtime-base AS baked

COPY --from=base /usr/local /usr/local
COPY --from=base /etc/ld.so.conf.d/nvidia-pip.conf /etc/ld.so.conf.d/nvidia-pip.conf
COPY --from=app-builder /app /app
COPY --from=asset-builder /app/persistent /app/persistent
RUN ldconfig && python -m pip install -e /app --no-deps --no-build-isolation
