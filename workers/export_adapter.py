from __future__ import annotations

import shutil
from pathlib import Path


def export_adapter_bundle(project_dir: Path, run_path: str) -> dict[str, str]:
    from workers.train_lora import LOAD_ADAPTER_SCRIPT, RUN_INFERENCE_SCRIPT

    run_dir = Path(run_path)
    artifact_dir = project_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle_root = artifact_dir / f"{project_dir.name}_adapter_bundle"
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True)

    copy_if_exists(run_dir / "adapter", bundle_root / "adapter")
    copy_if_exists(run_dir / "reports", bundle_root / "reports")
    copy_if_exists(run_dir / "recipes", bundle_root / "recipes")
    copy_if_exists(run_dir / "scripts", bundle_root / "scripts")
    copy_if_exists(project_dir / "datasets" / "latest" / "dataset_report.md", bundle_root / "reports" / "dataset_report.md")
    (bundle_root / "scripts").mkdir(exist_ok=True)
    (bundle_root / "scripts" / "load_adapter.py").write_text(LOAD_ADAPTER_SCRIPT)
    (bundle_root / "scripts" / "run_inference.py").write_text(RUN_INFERENCE_SCRIPT)
    (bundle_root / "README.md").write_text(render_bundle_readme(project_dir.name))
    (bundle_root / "LICENSE_NOTES.md").write_text(
        "# License Notes\n\n"
        "This bundle contains adapter artifacts only. Use of the base model is governed by its own license.\n"
    )
    archive = shutil.make_archive(str(bundle_root), "zip", bundle_root)
    return {"name": Path(archive).name, "path": archive}


def copy_if_exists(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copyfile(source, destination)


def render_bundle_readme(project_name: str) -> str:
    return f"""# ROCm Studio Adapter Bundle

Project: `{project_name}`

This ZIP contains the PEFT/LoRA adapter produced by ROCm Studio. It does **not**
contain the full Gemma base model weights. To use it, download the original base
model from Hugging Face and apply the adapter in `adapter/`.

## Contents

- `adapter/` — PEFT adapter weights, adapter config, tokenizer files
- `reports/` — training, eval, and dataset reports
- `recipes/` — the training recipe used by ROCm Studio
- `scripts/load_adapter.py` — minimal loader for Gemma 4 + this adapter
- `scripts/run_inference.py` — local smoke-test generation script

## Quick Start

```bash
unzip {project_name}_adapter_bundle.zip
cd {project_name}_adapter_bundle
python -m venv .venv
source .venv/bin/activate
pip install --upgrade torch transformers peft accelerate safetensors
export HF_TOKEN=<hugging-face-token>  # only needed if your base model access requires it
python scripts/run_inference.py
```

## Python Usage

```python
from scripts.load_adapter import load_model_and_tokenizer

model, tokenizer = load_model_and_tokenizer("./adapter")
prompt = "What should users know from the uploaded files?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Notes

The adapter must be loaded on top of `google/gemma-4-E2B-it`, matching the base
model used during fine-tuning. The adapter is small enough to share; the base
model license and access requirements remain governed by Hugging Face/Google.
"""
