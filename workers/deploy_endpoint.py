from __future__ import annotations

import json
import os
import time
from pathlib import Path


def deploy_endpoint(project_dir: Path, preset: str, mode: str = "mock") -> dict[str, object]:
    deployment_id = f"dep_{int(time.time())}"
    deployment_dir = project_dir / "deployments" / deployment_id
    deployment_dir.mkdir(parents=True, exist_ok=True)

    project_id = project_dir.name
    public_base = os.environ.get("ROCM_STUDIO_PUBLIC_BASE_URL", "").rstrip("/")
    inference_path = f"/api/projects/{project_id}/inference"
    endpoint_url = f"{public_base}{inference_path}" if public_base else inference_path
    command = (
        "FastAPI in-process Transformers+PEFT inference. The first request "
        "loads Gemma + the LoRA adapter into GPU memory; later requests reuse it."
    )

    deployment = {
        "deployment_id": deployment_id,
        "status": "running",
        "mode": "transformers",
        "preset": preset,
        "endpoint_url": endpoint_url,
        "model_name": "google/gemma-4-E2B-it+adapter",
        "auth_token": None,
        "command": command,
        "curl": (
            f"curl {endpoint_url} "
            "-H 'Content-Type: application/json' "
            "-d '{\"prompt\":\"What should users know from the uploaded files?\",\"max_new_tokens\":128}'"
        ),
    }
    (deployment_dir / "deployment.json").write_text(json.dumps(deployment, indent=2))
    return deployment
