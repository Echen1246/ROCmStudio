/**
 * Typed wrapper for the FastAPI backend. In dev, Vite proxies /api/* to
 * 127.0.0.1:8080. In prod, Caddy on the droplet proxies /api/* to the
 * container. So all calls here go through /api/*.
 */

const BASE = "/api"

export type JobState =
  | "queued"
  | "waiting_for_gpu"
  | "running"
  | "waiting_for_user"
  | "succeeded"
  | "failed"
  | "cancelled"

export interface Job {
  job_id: string
  project_id: string
  kind: string
  status: JobState
  created_at: string
  updated_at: string
  message: string
  logs: string[]
  result: Record<string, unknown>
  error: string | null
}

export interface ProjectFile {
  name: string
  size_bytes: number
  uploaded_at?: string
  path: string
}

export interface Project {
  project_id: string
  name: string
  base_model: string
  status: string
  created_at: string
  files: ProjectFile[]
  datasets: Array<Record<string, unknown>>
  training_runs: Array<Record<string, unknown>>
  deployments: Array<Record<string, unknown>>
  artifacts: Array<Record<string, unknown>>
}

export interface PreflightCheck {
  status: "pass" | "warn" | "fail"
  detail: string
}

export type Preflight = Record<string, PreflightCheck>

type BackendPreflightCheck = {
  status: "pass" | "warning" | "warn" | "fail"
  message?: string
  detail?: string
}

export interface HFConnectResponse {
  ok: boolean
  username: string
  full_name?: string | null
  avatar_url?: string | null
  email_verified: boolean
  type: string
}

class ApiError extends Error {
  status: number
  detail: string
  constructor(status: number, detail: string) {
    super(detail || `HTTP ${status}`)
    this.status = status
    this.detail = detail
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: init?.body && !(init.body instanceof FormData)
      ? { "content-type": "application/json", ...(init?.headers ?? {}) }
      : init?.headers,
    ...init,
  })
  const text = await res.text()
  let data: unknown = null
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = text
    }
  }
  if (!res.ok) {
    const detail =
      (data && typeof data === "object" && "detail" in data
        ? String((data as { detail: unknown }).detail)
        : typeof data === "string"
          ? data
          : "Request failed")
    throw new ApiError(res.status, detail)
  }
  return data as T
}

function normalizePreflight(
  raw: Record<string, BackendPreflightCheck>,
): Preflight {
  return Object.fromEntries(
    Object.entries(raw).map(([key, check]) => [
      key,
      {
        status: check.status === "warning" ? "warn" : check.status,
        detail: check.detail ?? check.message ?? "",
      },
    ]),
  ) as Preflight
}

export const api = {
  health: () => request<{ status: string }>("/health"),
  preflight: async () =>
    normalizePreflight(
      await request<Record<string, BackendPreflightCheck>>("/preflight"),
    ),

  hfConnect: (token: string) =>
    request<HFConnectResponse>("/hf/connect", {
      method: "POST",
      body: JSON.stringify({ token }),
    }),

  createProject: (name: string) =>
    request<Project>("/projects", {
      method: "POST",
      body: JSON.stringify({ name }),
    }),
  getProject: (id: string) => request<Project>(`/projects/${id}`),

  uploadFiles: async (projectId: string, files: File[]) => {
    const form = new FormData()
    files.forEach((f) => form.append("files", f))
    return request<{ files: ProjectFile[] }>(`/projects/${projectId}/upload`, {
      method: "POST",
      body: form,
    })
  },

  startClean: (
    projectId: string,
    body: {
      target_task: string
      output_schema: "chat_messages" | "instruction_response"
      cleaning_agent_model?: string
      cleaning_mode?: "basic" | "agentic"
      worker_count?: 1 | 3 | 6
      hf_token?: string | null
    },
  ) =>
    request<Job>(`/projects/${projectId}/clean`, {
      method: "POST",
      body: JSON.stringify({
        cleaning_agent_model: "google/gemma-4-E2B-it",
        ...body,
      }),
    }),

  startTrain: (
    projectId: string,
    body: {
      base_model?: string
      preset?: "quick_demo" | "balanced" | "higher_quality"
      epochs?: number
      mode?: "mock" | "real" | "auto"
      hf_token?: string | null
    },
  ) =>
    request<Job>(`/projects/${projectId}/train`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  startDeploy: (
    projectId: string,
    body: {
      preset?: "safe" | "balanced" | "fast"
      mode?: "mock" | "vllm" | "transformers"
    },
  ) =>
    request<Job>(`/projects/${projectId}/deploy`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  getJob: (projectId: string, jobId: string) =>
    request<Job>(`/projects/${projectId}/jobs/${jobId}`),

  artifactUrl: (projectId: string, name: string) =>
    `${BASE}/projects/${projectId}/artifacts/${encodeURIComponent(name)}`,

  chat: (projectId: string, message: string) =>
    request<{ role: string; content: string }>(`/projects/${projectId}/chat`, {
      method: "POST",
      body: JSON.stringify({ message }),
    }),

  inferenceStatus: () =>
    request<{
      loaded: boolean
      base_model?: string
      adapter_path?: string
      loaded_at?: number | null
      last_used_at?: number | null
    }>("/inference/status"),

  generate: (
    projectId: string,
    body: {
      prompt: string
      max_new_tokens?: number
      temperature?: number
      top_p?: number
      system_prompt?: string | null
      run_id?: string | null
      hf_token?: string | null
    },
  ) =>
    request<{
      content: string
      prompt_tokens: number
      completion_tokens: number
      duration_ms: number
      model: string
      run_id?: string
      mode?: string
    }>(`/projects/${projectId}/inference`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
}

export { ApiError }
