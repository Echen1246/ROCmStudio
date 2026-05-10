import { useEffect, useRef } from "react"
import {
  CircleAlert,
  CircleCheck,
  CircleDot,
  Cpu,
  Download,
  FileText,
  Loader2,
  X,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { Switch } from "@/components/ui/switch"
import { ScrollArea } from "@/components/ui/scroll-area"
import { useWorkflow } from "@/store/workflow"
import { api, type Job, type JobState } from "@/lib/api"
import { cn } from "@/lib/utils"

export function SidePanel() {
  const open = useWorkflow((s) => s.panelOpen)
  const setOpen = useWorkflow((s) => s.setPanelOpen)
  const cleanJob = useWorkflow((s) => s.cleanJob)
  const trainJob = useWorkflow((s) => s.trainJob)
  const deployJob = useWorkflow((s) => s.deployJob)
  const project = useWorkflow((s) => s.project)
  const preflight = useWorkflow((s) => s.preflight)
  const rawLogs = useWorkflow((s) => s.rawLogs)
  const setRawLogs = useWorkflow((s) => s.setRawLogs)

  if (!open) return null

  return (
    <aside
      className={cn(
        "fixed right-0 top-14 z-20 h-[calc(100vh-3.5rem)] w-[420px] xl:w-[460px]",
        "border-l bg-card flex flex-col",
      )}
    >
      <div className="flex items-center justify-between px-5 pt-5 pb-3">
        <div className="flex flex-col gap-0.5">
          <span className="text-[11px] uppercase tracking-[0.14em] text-muted-foreground">
            Run details
          </span>
          <span className="text-sm font-semibold">
            {project?.name ?? "ROCm Studio run"}
          </span>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={() => setOpen(false)}
          aria-label="Hide panel"
        >
          <X />
        </Button>
      </div>

      <Tabs defaultValue="status" className="flex-1 flex flex-col px-5 pb-5">
        <TabsList className="grid grid-cols-4 w-full">
          <TabsTrigger value="status">Status</TabsTrigger>
          <TabsTrigger value="gpu">GPU</TabsTrigger>
          <TabsTrigger value="logs">Logs</TabsTrigger>
          <TabsTrigger value="files">Files</TabsTrigger>
        </TabsList>

        <TabsContent
          value="status"
          className="flex-1 mt-3 flex flex-col gap-3 overflow-y-auto"
        >
          <JobRow label="Cleaning agents" job={cleanJob} />
          <JobRow label="Fine-tuning" job={trainJob} />
          <JobRow label="Deployment" job={deployJob} />
        </TabsContent>

        <TabsContent value="gpu" className="flex-1 mt-3">
          <ScrollArea className="h-[calc(100vh-13rem)] pr-2">
            <div className="flex flex-col gap-2">
              {!preflight && (
                <span className="text-xs text-muted-foreground">Loading…</span>
              )}
              {preflight &&
                Object.entries(preflight).map(([key, check]) => (
                  <div
                    key={key}
                    className="flex items-start justify-between gap-3 rounded-md border bg-background px-3 py-2 text-xs"
                  >
                    <div className="flex flex-col gap-0.5 min-w-0">
                      <span className="font-medium text-foreground">
                        {key}
                      </span>
                      <span className="text-muted-foreground break-words">
                        {check.detail}
                      </span>
                    </div>
                    <CheckBadge status={check.status} />
                  </div>
                ))}
            </div>
          </ScrollArea>
        </TabsContent>

        <TabsContent value="logs" className="flex-1 mt-3 flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Live logs</span>
            <label className="flex items-center gap-2">
              <span>Raw</span>
              <Switch checked={rawLogs} onCheckedChange={setRawLogs} />
            </label>
          </div>
          <LogStream raw={rawLogs} />
        </TabsContent>

        <TabsContent value="files" className="flex-1 mt-3">
          <ArtifactList />
        </TabsContent>
      </Tabs>
    </aside>
  )
}

function statusToTone(s?: JobState | null): {
  tone: "ok" | "fail" | "active" | "idle"
  label: string
} {
  switch (s) {
    case "succeeded":
      return { tone: "ok", label: "Done" }
    case "failed":
      return { tone: "fail", label: "Failed" }
    case "cancelled":
      return { tone: "fail", label: "Cancelled" }
    case "running":
      return { tone: "active", label: "Running" }
    case "queued":
      return { tone: "active", label: "Queued" }
    case "waiting_for_user":
      return { tone: "active", label: "Waiting" }
    default:
      return { tone: "idle", label: "Idle" }
  }
}

function JobRow({ label, job }: { label: string; job: Job | null }) {
  const tone = statusToTone(job?.status)
  const Icon =
    tone.tone === "ok"
      ? CircleCheck
      : tone.tone === "fail"
        ? CircleAlert
        : tone.tone === "active"
          ? Loader2
          : CircleDot

  return (
    <div className="rounded-lg border bg-background px-4 py-3 flex flex-col gap-2">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <Icon
            className={cn(
              "size-4 shrink-0",
              tone.tone === "ok" && "text-[color-mix(in_oklch,var(--success)_70%,var(--foreground))]",
              tone.tone === "fail" && "text-destructive",
              tone.tone === "active" && "text-primary animate-spin",
              tone.tone === "idle" && "text-muted-foreground/60",
            )}
            strokeWidth={tone.tone === "active" ? 2.5 : 2}
          />
          <span className="text-sm font-medium truncate">{label}</span>
        </div>
        <Badge
          variant={
            tone.tone === "ok"
              ? "success"
              : tone.tone === "fail"
                ? "destructive"
                : tone.tone === "active"
                  ? "info"
                  : "muted"
          }
        >
          {tone.label}
        </Badge>
      </div>
      {job && job.message && (
        <p className="text-xs text-muted-foreground leading-relaxed">
          {job.message}
        </p>
      )}
      {job?.status === "running" && <Progress value={progressFor(job)} />}
    </div>
  )
}

function progressFor(job: Job): number {
  const raw = job.result?.training_progress
  if (job.kind === "train" && raw && typeof raw === "object") {
    const percent = (raw as Record<string, unknown>).percent
    if (typeof percent === "number") return Math.max(5, Math.min(99, percent))
  }
  const n = job.logs.length
  if (n === 0) return 5
  if (n < 4) return 25
  if (n < 8) return 55
  if (n < 14) return 78
  return 92
}

function CheckBadge({ status }: { status: "pass" | "warn" | "fail" }) {
  const variant = status === "pass" ? "success" : status === "warn" ? "warning" : "destructive"
  return <Badge variant={variant}>{status}</Badge>
}

function LogStream({ raw }: { raw: boolean }) {
  const trainJob = useWorkflow((s) => s.trainJob)
  const cleanJob = useWorkflow((s) => s.cleanJob)
  const deployJob = useWorkflow((s) => s.deployJob)
  const ref = useRef<HTMLDivElement>(null)

  const lines = [
    ...(cleanJob?.logs.map((l) => `[clean] ${l}`) ?? []),
    ...(trainJob?.logs.map((l) => `[train] ${l}`) ?? []),
    ...(deployJob?.logs.map((l) => `[deploy] ${l}`) ?? []),
  ]

  useEffect(() => {
    ref.current?.scrollTo({ top: ref.current.scrollHeight, behavior: "smooth" })
  }, [lines.length])

  if (lines.length === 0) {
    return (
      <div className="rounded-md border bg-background px-4 py-6 text-sm text-muted-foreground text-center">
        Logs will appear once a run starts.
      </div>
    )
  }

  if (raw) {
    return (
      <div
        ref={ref}
        className="rounded-md border bg-[#0d0e10] text-[12px] text-zinc-200 font-mono p-3 max-h-[calc(100vh-15rem)] overflow-y-auto whitespace-pre-wrap"
      >
        {lines.join("\n")}
      </div>
    )
  }

  return (
    <div
      ref={ref}
      className="rounded-md border bg-background text-xs max-h-[calc(100vh-15rem)] overflow-y-auto"
    >
      <ul className="flex flex-col">
        {lines.map((line, i) => (
          <li
            key={i}
            className="px-3 py-2 border-b last:border-b-0 text-foreground/85 leading-relaxed"
          >
            {line}
          </li>
        ))}
      </ul>
    </div>
  )
}

function ArtifactList() {
  const project = useWorkflow((s) => s.project)
  const trainJob = useWorkflow((s) => s.trainJob)
  if (!project) {
    return (
      <p className="text-xs text-muted-foreground">
        Files appear here after a successful run.
      </p>
    )
  }
  const artifacts = (project.artifacts ?? []).filter((a) => a && (a as { name?: string }).name)
  const adapter =
    trainJob?.result && (trainJob.result as { adapter_zip?: string }).adapter_zip

  return (
    <div className="flex flex-col gap-2">
      {adapter && (
        <a
          href={api.artifactUrl(project.project_id, String(adapter))}
          className="flex items-center justify-between rounded-md border bg-background px-3 py-2 hover:bg-accent transition-colors"
        >
          <span className="flex items-center gap-2 text-sm">
            <Download className="size-4 text-primary" />
            {String(adapter)}
          </span>
          <Badge variant="success">adapter</Badge>
        </a>
      )}
      {artifacts.map((a) => {
        const name = String((a as { name?: string }).name)
        return (
          <a
            key={name}
            href={api.artifactUrl(project.project_id, name)}
            className="flex items-center justify-between rounded-md border bg-background px-3 py-2 hover:bg-accent transition-colors"
          >
            <span className="flex items-center gap-2 text-sm">
              <FileText className="size-4 text-muted-foreground" />
              {name}
            </span>
            <Download className="size-3.5 text-muted-foreground" />
          </a>
        )
      })}
      {artifacts.length === 0 && !adapter && (
        <p className="text-xs text-muted-foreground">
          No artifacts yet. They'll appear here after fine-tuning completes.
        </p>
      )}
      <div className="mt-3 flex items-center gap-2 text-[11px] text-muted-foreground">
        <Cpu className="size-3" /> Project ID: {project.project_id.slice(0, 8)}…
      </div>
    </div>
  )
}
