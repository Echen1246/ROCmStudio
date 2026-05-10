from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

UTC = timezone.utc
from pathlib import Path
from uuid import uuid4

from backend.models import Job, Project


ROOT = Path(__file__).resolve().parents[1]
PROJECTS_DIR = ROOT / "projects"


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value)
    return "-".join(part for part in cleaned.split("-") if part)[:48] or "project"


class Store:
    def __init__(self, projects_dir: Path = PROJECTS_DIR):
        self.projects_dir = projects_dir
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def create_project(self, name: str) -> Project:
        project_id = f"proj_{slugify(name)}_{uuid4().hex[:8]}"
        project_dir = self.project_dir(project_id)
        for child in ["uploads", "datasets", "runs", "deployments", "artifacts", "logs"]:
            (project_dir / child).mkdir(parents=True, exist_ok=True)
        project = Project(project_id=project_id, name=name, created_at=now_iso())
        self.save_project(project)
        return project

    def list_projects(self) -> list[Project]:
        projects = []
        for path in sorted(self.projects_dir.glob("proj_*/project.json"), reverse=True):
            projects.append(Project.model_validate_json(path.read_text()))
        return projects

    def project_dir(self, project_id: str) -> Path:
        return self.projects_dir / project_id

    def project_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def get_project(self, project_id: str) -> Project:
        path = self.project_path(project_id)
        if not path.exists():
            raise FileNotFoundError(project_id)
        return Project.model_validate_json(path.read_text())

    def save_project(self, project: Project) -> None:
        path = self.project_path(project.project_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(project.model_dump_json(indent=2))

    def save_upload(self, project_id: str, filename: str, content: bytes) -> dict[str, str | int]:
        upload_dir = self.project_dir(project_id) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        target = upload_dir / safe_name
        target.write_bytes(content)
        project = self.get_project(project_id)
        record = {"name": safe_name, "path": str(target), "size_bytes": len(content)}
        project.files = [item for item in project.files if item.get("name") != safe_name]
        project.files.append(record)
        project.status = "files_uploaded"
        self.save_project(project)
        return record

    def create_job(self, project_id: str, kind: str, message: str = "") -> Job:
        timestamp = now_iso()
        job = Job(
            job_id=f"job_{kind}_{uuid4().hex[:8]}",
            project_id=project_id,
            kind=kind,
            status="queued",
            created_at=timestamp,
            updated_at=timestamp,
            message=message,
        )
        self.save_job(job)
        return job

    def job_path(self, project_id: str, job_id: str) -> Path:
        return self.project_dir(project_id) / "logs" / f"{job_id}.json"

    def get_job(self, project_id: str, job_id: str) -> Job:
        path = self.job_path(project_id, job_id)
        if not path.exists():
            raise FileNotFoundError(job_id)
        return Job.model_validate_json(path.read_text())

    def save_job(self, job: Job) -> None:
        job.updated_at = now_iso()
        path = self.job_path(job.project_id, job.job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(job.model_dump_json(indent=2))

    def copy_recipe(self, project_id: str, recipe_name: str, destination: Path) -> None:
        source = ROOT / "recipes" / recipe_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


store = Store()
