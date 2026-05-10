#!/usr/bin/env bash
# Container entrypoint: bootstrap deps, then run the FastAPI backend.
#
# We use lower-bound pins (`>=`) so an already-upgraded library (e.g. a newer
# transformers needed for Gemma 4) is preserved across container restarts.
# Pinning exact versions previously caused silent downgrades that masked
# architecture-not-recognized errors.

set -e
cd /workspace/amdhacks

mkdir -p projects /scratch/hf/transformers /scratch/hf/datasets

# Surface a shared HF cache so every restart reuses downloaded weights.
export HF_HOME="${HF_HOME:-/scratch/hf}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/scratch/hf/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/scratch/hf/datasets}"

# Make python output unbuffered so docker logs is live, not chunked.
export PYTHONUNBUFFERED=1

echo "[entrypoint] HF_HOME=$HF_HOME"
echo "[entrypoint] ensuring Python deps are present"
# The ROCm marketplace image ships an older torchao build. PEFT probes torchao
# during LoRA injection and raises if the installed version is too old, even
# though ROCm Studio does not use torchao quantization for this path.
pip uninstall --yes torchao >/dev/null 2>&1 || true
pip install --quiet --no-input \
  "fastapi>=0.115" \
  "uvicorn[standard]>=0.34" \
  "pydantic>=2.10" \
  "python-multipart>=0.0.20" \
  "requests>=2.32" \
  "pyyaml>=6.0" \
  "httpx>=0.28" \
  "transformers>=5.0" \
  "accelerate>=1.10" \
  "peft>=0.19" \
  "trl>=1.0" \
  "datasets>=4.0" \
  "huggingface_hub>=1.0" \
  "sentencepiece>=0.2" \
  "pypdf>=5.0" || true

echo "[entrypoint] versions actually loaded:"
python -c "
import importlib, importlib.metadata as m
for pkg in ['transformers','peft','trl','accelerate','datasets','huggingface_hub','torch']:
    try:
        print(f'  {pkg:18s} {m.version(pkg)}')
    except Exception as e:
        print(f'  {pkg:18s} (error: {e})')
"

echo "[entrypoint] starting FastAPI on 127.0.0.1:8080"
exec python -m uvicorn backend.main:app \
  --host 127.0.0.1 --port 8080 \
  --log-level info \
  --no-access-log
