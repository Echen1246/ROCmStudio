from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


JobState = Literal[
    "queued",
    "waiting_for_gpu",
    "running",
    "waiting_for_user",
    "succeeded",
    "failed",
    "cancelled",
]


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class Project(BaseModel):
    project_id: str
    name: str
    base_model: str = "google/gemma-4-E2B-it"
    status: str = "created"
    created_at: str
    files: list[dict[str, Any]] = Field(default_factory=list)
    datasets: list[dict[str, Any]] = Field(default_factory=list)
    training_runs: list[dict[str, Any]] = Field(default_factory=list)
    deployments: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)


class Job(BaseModel):
    job_id: str
    project_id: str
    kind: str
    status: JobState = "queued"
    created_at: str
    updated_at: str
    message: str = ""
    logs: list[str] = Field(default_factory=list)
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class CleanRequest(BaseModel):
    target_task: str = "Create a helpful support assistant from the uploaded files."
    output_schema: Literal["chat_messages", "instruction_response"] = "chat_messages"
    cleaning_agent_model: str = "google/gemma-4-E2B-it"
    cleaning_mode: Literal["basic", "agentic"] = "basic"
    worker_count: Literal[1, 3, 6] = 1
    hf_token: str | None = None


class TrainRequest(BaseModel):
    base_model: str = "google/gemma-4-E2B-it"
    preset: Literal["quick_demo", "balanced", "higher_quality"] = "quick_demo"
    epochs: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["mock", "real", "auto"] = "auto"
    hf_token: str | None = None


class DeployRequest(BaseModel):
    preset: Literal["safe", "balanced", "fast"] = "safe"
    mode: Literal["mock", "vllm", "transformers"] = "mock"


class ChatRequest(BaseModel):
    message: str
