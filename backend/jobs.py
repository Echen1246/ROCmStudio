from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable

from backend.models import CleanRequest, DeployRequest, Job, TrainRequest
from backend.storage import store
from workers.benchmark import benchmark_summary
from workers.deploy_endpoint import deploy_endpoint
from workers.export_adapter import export_adapter_bundle
from workers.parse_files import clean_project
from workers.preflight import run_preflight
from workers.train_lora import train_lora


MAX_CONCURRENT_GPU_JOBS = max(1, int(os.environ.get("MAX_CONCURRENT_GPU_JOBS", "1")))
_GPU_CONDITION = threading.Condition()
_GPU_ACTIVE = 0
_GPU_PENDING: list[str] = []


def run_job(job: Job, work: Callable[[Path, Job], dict[str, object]]) -> None:
    project_dir = store.project_dir(job.project_id)
    try:
        job.status = "running"
        job.logs.append(f"Starting {job.kind} job.")
        store.save_job(job)

        result = work(project_dir, job)
        job.status = "succeeded"
        job.result = result
        job.message = f"{job.kind} job completed."
        job.logs.append(job.message)
        store.save_job(job)
    except Exception as exc:
        job.status = "failed"
        job.error = str(exc)
        job.message = f"{job.kind} job failed."
        job.logs.append(f"Error: {exc}")
        store.save_job(job)


def run_with_gpu_slot(
    active_job: Job,
    label: str,
    work: Callable[[], dict[str, object]],
) -> dict[str, object]:
    global _GPU_ACTIVE

    active_job.logs.append(f"Queued for GPU slot: {label}.")
    store.save_job(active_job)

    with _GPU_CONDITION:
        _GPU_PENDING.append(active_job.job_id)
        while _GPU_ACTIVE >= MAX_CONCURRENT_GPU_JOBS or _GPU_PENDING[0] != active_job.job_id:
            position = _GPU_PENDING.index(active_job.job_id) + 1
            active_job.status = "waiting_for_gpu"
            active_job.message = f"Waiting for GPU slot #{position}."
            active_job.result["gpu_queue"] = {
                "position": position,
                "active": _GPU_ACTIVE,
                "max_concurrent": MAX_CONCURRENT_GPU_JOBS,
            }
            store.save_job(active_job)
            _GPU_CONDITION.wait(timeout=2)

        _GPU_PENDING.pop(0)
        _GPU_ACTIVE += 1
        active_job.status = "running"
        active_job.message = f"GPU slot acquired for {label}."
        active_job.result["gpu_queue"] = {
            "position": 0,
            "active": _GPU_ACTIVE,
            "max_concurrent": MAX_CONCURRENT_GPU_JOBS,
        }
        active_job.logs.append(active_job.message)
        store.save_job(active_job)

    try:
        return work()
    finally:
        with _GPU_CONDITION:
            _GPU_ACTIVE = max(0, _GPU_ACTIVE - 1)
            _GPU_CONDITION.notify_all()


def clean_job(job: Job, request: CleanRequest) -> None:
    def work(project_dir: Path, active_job: Job) -> dict[str, object]:
        active_job.logs.append(
            f"Cleaning uploaded files in {request.cleaning_mode} mode "
            f"with {request.worker_count} worker(s)."
        )
        store.save_job(active_job)

        def _stream(message: str) -> None:
            print(f"[clean] {message}", flush=True)
            active_job.logs.append(message)
            store.save_job(active_job)

        def _clean() -> dict[str, object]:
            return clean_project(
                project_dir,
                request.target_task,
                request.cleaning_agent_model,
                cleaning_mode=request.cleaning_mode,
                worker_count=request.worker_count,
                hf_token=request.hf_token,
                log=_stream,
            )

        if request.cleaning_mode == "agentic":
            manifest = run_with_gpu_slot(active_job, "agentic cleaning", _clean)
        else:
            manifest = _clean()

        project = store.get_project(active_job.project_id)
        project.status = "dataset_ready"
        project.datasets = [manifest]
        project.artifacts = upsert_artifact(
            project.artifacts,
            {"name": "dataset_report.md", "path": str(project_dir / "datasets" / "latest" / "dataset_report.md")},
        )
        store.save_project(project)
        return manifest

    run_job(job, work)


def train_job(job: Job, request: TrainRequest) -> None:
    def work(project_dir: Path, active_job: Job) -> dict[str, object]:
        active_job.logs.append("Running preflight checks.")
        preflight = run_preflight()
        active_job.result["preflight"] = preflight
        store.save_job(active_job)

        resolved_mode = _resolve_train_mode(request.mode, request.hf_token, preflight)
        active_job.logs.append(f"Starting LoRA training path in {resolved_mode} mode.")
        store.save_job(active_job)

        def _stream(message: str) -> None:
            # Mirror to stdout so `docker logs -f` (and the watch_run.sh
            # `logs` mode) shows training progress live; also keep it in the
            # job log array so the side-panel UI sees it.
            print(f"[train] {message}", flush=True)
            active_job.logs.append(message)
            store.save_job(active_job)

        def _progress(update: dict[str, object]) -> None:
            active_job.result["training_progress"] = update
            store.save_job(active_job)

        def _train() -> dict[str, object]:
            return train_lora(
                project_dir,
                request.base_model,
                request.preset,
                resolved_mode,
                epochs=request.epochs,
                hf_token=request.hf_token,
                log=_stream,
                progress=_progress,
            )

        if resolved_mode == "real":
            run = run_with_gpu_slot(active_job, "LoRA fine-tuning", _train)
        else:
            run = _train()

        active_job.logs.append("Packaging adapter bundle.")
        store.save_job(active_job)
        bundle = export_adapter_bundle(project_dir, str(run["run_path"]))

        project = store.get_project(active_job.project_id)
        project.status = "adapter_ready"
        project.base_model = request.base_model
        project.training_runs.append(run)
        project.artifacts = upsert_artifact(project.artifacts, bundle)
        store.save_project(project)
        return {"training_run": run, "adapter_bundle": bundle, "preflight": preflight}

    run_job(job, work)


def _resolve_train_mode(requested: str, hf_token: str | None, preflight: dict) -> str:
    if requested in {"mock", "real"}:
        return requested
    gpu_ok = preflight.get("gpu", {}).get("status") == "pass"
    peft_ok = preflight.get("peft", {}).get("status") == "pass"
    trl_ok = preflight.get("trl", {}).get("status") == "pass"
    if gpu_ok and peft_ok and trl_ok and hf_token:
        return "real"
    return "mock"


def deploy_job(job: Job, request: DeployRequest) -> None:
    def work(project_dir: Path, active_job: Job) -> dict[str, object]:
        active_job.logs.append(f"Starting deployment in {request.mode} mode.")
        store.save_job(active_job)
        deployment = deploy_endpoint(project_dir, request.preset, request.mode)
        deployment["benchmark"] = benchmark_summary(request.preset)

        project = store.get_project(active_job.project_id)
        project.status = "deployed"
        project.deployments.append(deployment)
        store.save_project(project)
        return deployment

    run_job(job, work)


def upsert_artifact(artifacts: list[dict[str, object]], artifact: dict[str, object]) -> list[dict[str, object]]:
    name = artifact.get("name")
    return [item for item in artifacts if item.get("name") != name] + [artifact]
