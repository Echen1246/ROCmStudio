# ROCm Studio

ROCm Studio is a small web app for fine-tuning and trying a Gemma model on AMD GPUs without asking the user to touch a terminal.

The demo flow is:

1. Create a project.
2. Upload documents or structured training data.
3. Extract and clean examples into `train.jsonl` and `val.jsonl`.
4. Fine-tune `google/gemma-4-E2B-it` with LoRA on an AMD MI300X droplet.
5. Chat with the trained adapter in the Try-It panel.
6. Download the adapter bundle for reuse.

Public demo, while the droplet is running: [rocm-studio.129-212-189-246.nip.io](https://rocm-studio.129-212-189-246.nip.io/)

## Why this exists

Fine-tuning workflows are still too operator-heavy for a short hackathon demo. ROCm Studio wraps the parts that matter for a user-facing fine-tuning loop: file upload, extraction, dataset prep, LoRA training, progress logs, adapter export, and live inference from the browser.

It is intentionally narrow right now. The only model exposed in the UI is Gemma 4 E2B, the training path uses LoRA/PEFT, and the default output is an adapter ZIP instead of a merged full model.

## Stack

- Frontend: React 19, Vite, TypeScript, Tailwind v4, shadcn-style components.
- Backend: FastAPI with file-backed project state under `projects/`.
- Cleaning: deterministic extraction for the basic path, plus an optional Gemma-backed agentic cleaning path.
- Training: TRL `SFTTrainer` + PEFT LoRA.
- Inference: lazy-loaded base model plus the latest successful adapter for a project.
- Hardware target: AMD Instinct MI300X on AMD Developer Cloud, ROCm 7, PyTorch ROCm image.

## Repository layout

```text
backend/      FastAPI routes, project storage, job orchestration
frontend/     Vite React app
workers/      extraction, cleaning, training, adapter export, inference
recipes/      default training/deployment configs
sample_data/  small files for local smoke tests
scripts/      local and droplet helper scripts
projects/     generated runtime data, ignored except for .gitkeep
```

## Local development

Backend:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_backend.sh
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server proxies `/api` to `http://127.0.0.1:8080` by default. Override it when pointing a local frontend at a remote backend:

```bash
VITE_API_TARGET=https://your-droplet-host npm run dev
```

## AMD droplet notes

The live demo was built on:

```text
AMD Instinct MI300X
192 GB VRAM
20 vCPU
240 GB RAM
ROCm 7 / PyTorch ROCm image
```

On the droplet, the app is run from `/workspace/amdhacks` with:

```bash
bash scripts/run_in_container.sh
```

Useful environment variables:

```bash
export HF_TOKEN=<hugging-face-token>
export HF_HOME=/scratch/hf
export TRANSFORMERS_CACHE=/scratch/hf/transformers
export HF_DATASETS_CACHE=/scratch/hf/datasets
export MAX_CONCURRENT_GPU_JOBS=1
```

The Hugging Face token is used to pull gated model weights. Do not commit real tokens or `.env` files.

## Operator tools

Watch the running system from a terminal:

```bash
bash scripts/watch_run.sh health
bash scripts/watch_run.sh logs
bash scripts/watch_run.sh gpu
bash scripts/watch_run.sh jobs
```

Call a project inference endpoint directly:

```bash
curl -X POST "https://rocm-studio.129-212-189-246.nip.io/api/projects/<project_id>/inference" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What did I upload?",
    "max_new_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.95
  }'
```

The endpoint is a POST route. Opening it in a browser address bar sends GET, so the browser will show `Method Not Allowed`.

## Artifacts

Each successful training run writes project artifacts under `projects/<project_id>/`, including:

- cleaned datasets
- job logs
- adapter weights
- adapter bundle ZIP
- training metadata

The generated project directory is ignored by git. Treat it as runtime state, not source.
