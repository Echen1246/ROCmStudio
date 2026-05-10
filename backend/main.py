from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.jobs import clean_job, deploy_job, train_job
from backend.models import ChatRequest, CleanRequest, DeployRequest, ProjectCreate, TrainRequest
from backend.storage import store
from workers.preflight import run_preflight
from workers.inference import get_or_create_runner, runner_status
from workers.retrieval_context import retrieve_upload_context


app = FastAPI(title="ROCm Studio API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/preflight")
def preflight() -> dict[str, dict[str, str]]:
    return run_preflight()


class HFConnectRequest(BaseModel):
    token: str = Field(min_length=4, max_length=200)


@app.post("/hf/connect")
def hf_connect(request: HFConnectRequest) -> dict[str, object]:
    """Validate a Hugging Face token via the public whoami-v2 endpoint.

    We never persist the token here; the caller is responsible for keeping it
    in session state and passing it back when a real-mode training/deploy
    job actually needs to pull gated weights.
    """
    headers = {"Authorization": f"Bearer {request.token.strip()}"}
    try:
        response = httpx.get("https://huggingface.co/api/whoami-v2", headers=headers, timeout=10)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Hugging Face: {exc}") from exc

    if response.status_code == 401:
        raise HTTPException(status_code=401, detail="Invalid Hugging Face token.")
    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=response.text[:200])

    payload = response.json()
    return {
        "ok": True,
        "username": payload.get("name") or payload.get("fullname") or "user",
        "full_name": payload.get("fullname"),
        "avatar_url": payload.get("avatarUrl"),
        "email_verified": payload.get("emailVerified", False),
        "type": payload.get("type", "user"),
    }


@app.post("/projects")
def create_project(request: ProjectCreate):
    return store.create_project(request.name)


@app.get("/projects")
def list_projects():
    return store.list_projects()


@app.get("/projects/{project_id}")
def get_project(project_id: str):
    try:
        return store.get_project(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None


@app.post("/projects/{project_id}/upload")
async def upload_files(project_id: str, files: list[UploadFile] = File(...)):
    try:
        store.get_project(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None

    saved = []
    for upload in files:
        saved.append(store.save_upload(project_id, upload.filename or "upload.bin", await upload.read()))
    return {"files": saved}


@app.post("/projects/{project_id}/clean")
def clean(project_id: str, request: CleanRequest, background_tasks: BackgroundTasks):
    return enqueue(project_id, "clean", background_tasks, lambda job: clean_job(job, request))


@app.post("/projects/{project_id}/train")
def train(project_id: str, request: TrainRequest, background_tasks: BackgroundTasks):
    return enqueue(project_id, "train", background_tasks, lambda job: train_job(job, request))


@app.post("/projects/{project_id}/deploy")
def deploy(project_id: str, request: DeployRequest, background_tasks: BackgroundTasks):
    return enqueue(project_id, "deploy", background_tasks, lambda job: deploy_job(job, request))


@app.get("/projects/{project_id}/jobs/{job_id}")
def get_job(project_id: str, job_id: str):
    try:
        return store.get_job(project_id, job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found") from None


@app.get("/projects/{project_id}/artifacts/{artifact_name}")
def download_artifact(project_id: str, artifact_name: str):
    project = store.get_project(project_id)
    artifact = next((item for item in project.artifacts if item.get("name") == artifact_name), None)
    if not artifact:
        raise HTTPException(status_code=404, detail="Artifact not found")
    path = Path(str(artifact["path"]))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact file missing")
    return FileResponse(path, filename=path.name, media_type="application/zip")


@app.post("/v1/chat/completions")
def mock_chat_completion(request: dict):
    messages = request.get("messages", [])
    prompt = messages[-1].get("content", "") if messages else ""
    content = answer_from_demo_policy(prompt)
    return {
        "id": "chatcmpl-rocm-studio-demo",
        "object": "chat.completion",
        "model": request.get("model", "support-bot-v1"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }


@app.post("/projects/{project_id}/chat")
def project_chat(project_id: str, request: ChatRequest):
    store.get_project(project_id)
    return {"role": "assistant", "content": answer_from_demo_policy(request.message)}


class InferenceRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    system_prompt: str | None = None
    run_id: str | None = None
    hf_token: str | None = None


@app.get("/inference/status")
def inference_status() -> dict[str, object]:
    return runner_status()


@app.post("/projects/{project_id}/inference")
def project_inference(project_id: str, request: InferenceRequest) -> dict[str, object]:
    """Generate text using the latest trained adapter for this project.

    Lazy-loads the model on first request (~30-60s for the 5GB Gemma download
    if not cached). Subsequent calls are warm and fast.
    """
    project = store.get_project(project_id)
    run = _resolve_run(project, request.run_id)
    adapter_path = Path(run["adapter_path"])
    if not adapter_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Adapter not found at {adapter_path}. Did training succeed?",
        )

    base_model = run.get("base_model") or project.base_model
    runner = get_or_create_runner(
        base_model=base_model,
        adapter_path=adapter_path,
        hf_token=request.hf_token,
    )

    context = retrieve_upload_context(store.project_dir(project_id), request.prompt)
    system_prompt = _with_uploaded_context(request.system_prompt, context)

    try:
        result = runner.generate(
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            system_prompt=system_prompt,
        )
    except Exception as exc:
        # Surface OOM and other runtime errors with a useful message.
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {exc.__class__.__name__}: {exc}",
        ) from exc

    result["run_id"] = run.get("run_id")
    result["mode"] = run.get("mode", "unknown")
    result["context_used"] = bool(context)
    return result


def _with_uploaded_context(system_prompt: str | None, context: str) -> str | None:
    if not context:
        return system_prompt
    base = system_prompt or "You answer questions using the uploaded files."
    return (
        f"{base}\n\n"
        "Use the uploaded-file context below when it is relevant. If the answer "
        "is in the context, answer directly and do not ask the user to upload it "
        "again.\n\n"
        f"Uploaded-file context:\n{context}"
    )


def _resolve_run(project, run_id: str | None) -> dict[str, object]:
    """Pick the run to serve from. Defaults to the most recent succeeded run."""
    runs = list(project.training_runs or [])
    if not runs:
        raise HTTPException(
            status_code=404,
            detail="No training runs yet. Finish training before testing the model.",
        )
    if run_id:
        for run in runs:
            if run.get("run_id") == run_id:
                return run
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
    # Newest succeeded run wins; otherwise newest run period.
    succeeded = [r for r in runs if r.get("status") == "succeeded"]
    return (succeeded or runs)[-1]


def enqueue(project_id: str, kind: str, background_tasks: BackgroundTasks, runner):
    try:
        store.get_project(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found") from None
    job = store.create_job(project_id, kind, f"{kind} job queued.")
    background_tasks.add_task(runner, job)
    return job


def answer_from_demo_policy(prompt: str) -> str:
    lowered = prompt.lower()
    if "damaged" in lowered or "return" in lowered or "refund" in lowered:
        return "Damaged products may be returned within 60 days with a photo and order number. Unopened products may be returned within 30 days."
    if "shipping" in lowered or "ship" in lowered:
        return "Standard shipping takes 5 to 7 business days. Express shipping takes 2 business days, and orders over $75 qualify for free standard shipping in the United States."
    if "password" in lowered:
        return "Go to Settings, choose Security, then select Reset Password."
    return "I can answer from the uploaded support policies. Try asking about refunds, damaged products, shipping, or password resets."
