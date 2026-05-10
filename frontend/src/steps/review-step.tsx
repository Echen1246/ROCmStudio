import { useState } from "react"
import { Loader2, Play } from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Separator } from "@/components/ui/separator"
import {
  ToggleGroup,
  ToggleGroupItem,
} from "@/components/ui/toggle-group"
import { StepShell } from "@/components/step-shell"
import { api, ApiError } from "@/lib/api"
import { useWorkflow, type TrainPreset } from "@/store/workflow"
import { humanizeBytes } from "@/lib/utils"

const PRESETS: Array<{
  id: TrainPreset
  title: string
  body: string
}> = [
  {
    id: "quick_demo",
    title: "Quick demo",
    body: "Fastest run · smallest adapter",
  },
  {
    id: "balanced",
    title: "Balanced",
    body: "Default quality · standard adapter",
  },
  {
    id: "higher_quality",
    title: "Higher quality",
    body: "More capacity · slower training",
  },
]

const MIN_EPOCHS = 1
const MAX_EPOCHS = 20
const COMMON_EPOCHS = [1, 3, 5, 10, 20]

function clampEpochs(value: number): number {
  if (!Number.isFinite(value)) return MIN_EPOCHS
  return Math.max(MIN_EPOCHS, Math.min(MAX_EPOCHS, Math.round(value)))
}

export function ReviewStep() {
  const setStep = useWorkflow((s) => s.setStep)
  const project = useWorkflow((s) => s.project)
  const uploaded = useWorkflow((s) => s.uploadedFiles)
  const cfg = useWorkflow((s) => s.cleanConfig)
  const baseModel = useWorkflow((s) => s.baseModel)
  const purpose = useWorkflow((s) => s.purpose)
  const trainPreset = useWorkflow((s) => s.trainPreset)
  const setTrainPreset = useWorkflow((s) => s.setTrainPreset)
  const trainEpochs = useWorkflow((s) => s.trainEpochs)
  const setTrainEpochs = useWorkflow((s) => s.setTrainEpochs)
  const hf = useWorkflow((s) => s.hf)
  const hfToken = useWorkflow((s) => s.hfToken)
  const setCleanJob = useWorkflow((s) => s.setCleanJob)
  const setTrainJob = useWorkflow((s) => s.setTrainJob)
  const setDeployJob = useWorkflow((s) => s.setDeployJob)

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const totalBytes = uploaded.reduce((acc, f) => acc + (f.size_bytes ?? 0), 0)

  const start = async () => {
    if (!project) return
    setError(null)
    setBusy(true)
    setCleanJob(null)
    setTrainJob(null)
    setDeployJob(null)
    try {
      const cleanJob = await api.startClean(project.project_id, {
        target_task: cfg.target_task,
        output_schema: "chat_messages",
        cleaning_mode: cfg.mode,
        worker_count: cfg.mode === "agentic" ? (cfg.worker_count as 3 | 6) : 1,
        hf_token: hfToken,
      })
      setCleanJob(cleanJob)
      setStep("run")
    } catch (e) {
      const msg = e instanceof ApiError ? e.detail : (e as Error).message
      setError(msg || "Could not start the run.")
    } finally {
      setBusy(false)
    }
  }

  return (
    <StepShell
      eyebrow="Step 5"
      title="Review your training recipe."
      description="One last look before we light up the GPU."
      footer={
        <Button size="lg" onClick={start} disabled={busy || !project}>
          {busy ? <Loader2 className="animate-spin" /> : <Play />}
          Start training
        </Button>
      }
    >
      <div className="rounded-xl border bg-card p-5 flex flex-col gap-3">
        <div className="text-sm font-semibold">Recipe</div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
          <KV k="Purpose" v={purpose === "deploy" ? "Fine-tune + Deploy" : "Fine-tune + Download"} />
          <KV k="Base model" v={baseModel} />
          <KV k="Files" v={`${uploaded.length} · ${humanizeBytes(totalBytes)}`} />
          <KV
            k="Cleaning"
            v={
              cfg.mode === "agentic"
                ? `Agentic · ${cfg.worker_count} Gemma workers`
                : "Basic parser"
            }
          />
          <KV
            k="Hugging Face"
            v={hf ? `@${hf.username}` : "Not connected (mock mode)"}
          />
          <KV
            k="Mode"
            v={purpose === "deploy" ? "Try-It" : "Download"}
          />
          <KV
            k="Epochs"
            v={`${trainEpochs} ${trainEpochs === 1 ? "pass" : "passes"}`}
          />
        </div>
      </div>

      <div className="rounded-xl border bg-card p-5 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <div className="text-sm font-semibold">Training preset</div>
          <Badge variant="muted">Live ETA during training</Badge>
        </div>
        <ToggleGroup
          type="single"
          value={trainPreset}
          onValueChange={(v) => {
            if (!v) return
            setTrainPreset(v as TrainPreset)
          }}
        >
          {PRESETS.map((p) => (
            <ToggleGroupItem key={p.id} value={p.id} className="flex-1 flex-col h-auto py-3 items-start text-left">
              <span className="text-sm font-semibold">{p.title}</span>
              <span className="text-[11px] text-muted-foreground font-normal">
                {p.body}
              </span>
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </div>

      <div className="rounded-xl border bg-card p-5 flex flex-col gap-4">
        <div className="flex items-start justify-between gap-3">
          <div className="flex flex-col gap-0.5">
            <div className="text-sm font-semibold">Epochs</div>
            <p className="text-xs text-muted-foreground">
              Full passes over the cleaned training examples. More epochs help
              small, focused datasets; larger uploads usually need fewer.
            </p>
          </div>
          <div className="flex w-28 flex-col gap-1">
            <Input
              type="number"
              min={MIN_EPOCHS}
              max={MAX_EPOCHS}
              step={1}
              value={trainEpochs}
              onChange={(e) => setTrainEpochs(clampEpochs(Number(e.target.value)))}
              aria-label="Training epochs"
              className="text-center"
            />
            <Badge variant="info" className="w-full">
              max {MAX_EPOCHS}
            </Badge>
          </div>
        </div>
        <input
          type="range"
          min={MIN_EPOCHS}
          max={MAX_EPOCHS}
          step={1}
          value={trainEpochs}
          onChange={(e) => setTrainEpochs(clampEpochs(Number(e.target.value)))}
          aria-label="Training epochs"
          list="epoch-marks"
          className="epoch-range w-full"
        />
        <datalist id="epoch-marks">
          {COMMON_EPOCHS.map((value) => (
            <option key={value} value={value} />
          ))}
        </datalist>
        <div className="flex flex-wrap gap-2">
          {COMMON_EPOCHS.map((value) => (
            <Button
              key={value}
              type="button"
              variant={trainEpochs === value ? "default" : "outline"}
              size="sm"
              onClick={() => setTrainEpochs(value)}
            >
              {value}
            </Button>
          ))}
        </div>
      </div>

      {!project && (
        <Alert variant="warning">
          <AlertTitle>No project yet</AlertTitle>
          <AlertDescription>
            Go back to Step 3 and upload at least one file to create a project.
          </AlertDescription>
        </Alert>
      )}

      {error && (
        <Alert variant="destructive">
          <AlertTitle>Couldn't start the run</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <Separator />
      <p className="text-xs text-muted-foreground leading-relaxed">
        Clicking <strong>Start training</strong> kicks off cleaning, then
        fine-tuning, then{" "}
        {purpose === "deploy" ? "endpoint deployment" : "adapter packaging"} —
        all on the MI300X GPU. You'll watch progress on the next screen.
      </p>
    </StepShell>
  )
}

function KV({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <span className="text-[11px] uppercase tracking-[0.14em] text-muted-foreground">
        {k}
      </span>
      <span className="text-sm font-medium text-foreground break-words">
        {v}
      </span>
    </div>
  )
}
