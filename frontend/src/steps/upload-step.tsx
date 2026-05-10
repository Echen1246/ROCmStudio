import { useCallback, useRef, useState } from "react"
import {
  ArrowRight,
  FileText,
  Loader2,
  Trash2,
  Upload,
  UploadCloud,
} from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { StepShell } from "@/components/step-shell"
import { api, ApiError } from "@/lib/api"
import { useWorkflow } from "@/store/workflow"
import { cn, humanizeBytes } from "@/lib/utils"

const ACCEPTED = [".pdf", ".csv", ".tsv", ".txt", ".md", ".jsonl", ".json"]

export function UploadStep() {
  const setStep = useWorkflow((s) => s.setStep)
  const project = useWorkflow((s) => s.project)
  const setProject = useWorkflow((s) => s.setProject)
  const uploaded = useWorkflow((s) => s.uploadedFiles)
  const appendFiles = useWorkflow((s) => s.appendFiles)

  const [dragOver, setDragOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      setError(null)
      const list = Array.from(files)
      if (list.length === 0) return
      setBusy(true)
      try {
        let pid = project?.project_id
        if (!pid) {
          const created = await api.createProject(
            `Project ${new Date().toLocaleString()}`,
          )
          setProject(created)
          pid = created.project_id
        }
        const res = await api.uploadFiles(pid, list)
        appendFiles(res.files)
      } catch (e) {
        const msg = e instanceof ApiError ? e.detail : (e as Error).message
        setError(msg || "Upload failed.")
      } finally {
        setBusy(false)
      }
    },
    [project, setProject, appendFiles],
  )

  return (
    <StepShell
      eyebrow="Step 3"
      title="Upload your training files."
      description="PDFs, CSVs, JSONL, MD, and TXT are all welcome. We'll parse them on the GPU box and turn them into clean training pairs in the next step."
      footer={
        <Button
          size="lg"
          disabled={uploaded.length === 0 || busy}
          onClick={() => setStep("clean")}
        >
          Continue
          <ArrowRight />
        </Button>
      }
    >
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragOver(false)
          if (e.dataTransfer?.files) handleFiles(e.dataTransfer.files)
        }}
        className={cn(
          "group relative flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed bg-card p-10 text-center transition-colors cursor-pointer",
          dragOver
            ? "border-primary/60 bg-primary/[0.04]"
            : "border-border hover:border-primary/40",
        )}
      >
        <span className="inline-flex size-12 items-center justify-center rounded-full bg-primary/10 text-primary">
          {busy ? (
            <Loader2 className="size-5 animate-spin" />
          ) : (
            <UploadCloud className="size-5" />
          )}
        </span>
        <div className="flex flex-col gap-1">
          <span className="text-base font-semibold">
            {busy ? "Uploading…" : "Drop files here or click to browse"}
          </span>
          <span className="text-sm text-muted-foreground">
            {ACCEPTED.join(" · ")}
          </span>
        </div>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={ACCEPTED.join(",")}
          className="sr-only"
          onChange={(e) => {
            if (e.target.files) handleFiles(e.target.files)
            e.target.value = ""
          }}
        />
      </button>

      {error && (
        <Alert variant="destructive">
          <AlertTitle>Upload failed</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {uploaded.length > 0 && (
        <div className="rounded-xl border bg-card overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b">
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold">Files</span>
              <Badge variant="muted">{uploaded.length}</Badge>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => inputRef.current?.click()}
              className="text-muted-foreground"
            >
              <Upload />
              Add more
            </Button>
          </div>
          <ul>
            {uploaded.map((f, i) => (
              <li
                key={`${f.name}-${i}`}
                className="flex items-center justify-between gap-3 px-4 py-3 border-b last:border-b-0"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <FileText className="size-4 text-muted-foreground shrink-0" />
                  <div className="flex flex-col min-w-0">
                    <span className="text-sm font-medium truncate">
                      {f.name}
                    </span>
                    <span className="text-xs text-muted-foreground">
                      {humanizeBytes(f.size_bytes)} · queued for cleaning
                    </span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="info">queued</Badge>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="text-muted-foreground/70 hover:text-destructive"
                    aria-label="Remove (visual only — file already uploaded)"
                    disabled
                  >
                    <Trash2 className="size-3.5" />
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </StepShell>
  )
}
