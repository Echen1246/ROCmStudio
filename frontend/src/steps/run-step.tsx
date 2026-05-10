import { useEffect, useRef, useState } from "react"
import {
  CircleAlert,
  CircleCheck,
  Loader2,
  PanelRightOpen,
  Sparkles,
} from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { StepShell } from "@/components/step-shell"
import { api, ApiError, type Job } from "@/lib/api"
import { useWorkflow } from "@/store/workflow"

export function RunStep() {
  const setStep = useWorkflow((s) => s.setStep)
  const project = useWorkflow((s) => s.project)
  const purpose = useWorkflow((s) => s.purpose)
  const trainPreset = useWorkflow((s) => s.trainPreset)
  const trainEpochs = useWorkflow((s) => s.trainEpochs)
  const deployPreset = useWorkflow((s) => s.deployPreset)
  const hfToken = useWorkflow((s) => s.hfToken)
  const baseModel = useWorkflow((s) => s.baseModel)
  const cleanJob = useWorkflow((s) => s.cleanJob)
  const trainJob = useWorkflow((s) => s.trainJob)
  const deployJob = useWorkflow((s) => s.deployJob)
  const setCleanJob = useWorkflow((s) => s.setCleanJob)
  const setTrainJob = useWorkflow((s) => s.setTrainJob)
  const setDeployJob = useWorkflow((s) => s.setDeployJob)
  const setProject = useWorkflow((s) => s.setProject)
  const panelOpen = useWorkflow((s) => s.panelOpen)
  const setPanelOpen = useWorkflow((s) => s.setPanelOpen)

  const trainStartedRef = useRef(false)
  const deployStartedRef = useRef(false)
  const finishedRef = useRef(false)
  const [startError, setStartError] = useState<string | null>(null)

  // Poll active jobs
  useEffect(() => {
    if (!project) return
    const ids = [cleanJob?.job_id, trainJob?.job_id, deployJob?.job_id].filter(
      Boolean,
    )
    if (ids.length === 0) return
    const interval = setInterval(async () => {
      try {
        if (cleanJob && !isTerminal(cleanJob.status)) {
          const j = await api.getJob(project.project_id, cleanJob.job_id)
          setCleanJob(j)
        }
        if (trainJob && !isTerminal(trainJob.status)) {
          const j = await api.getJob(project.project_id, trainJob.job_id)
          setTrainJob(j)
        }
        if (deployJob && !isTerminal(deployJob.status)) {
          const j = await api.getJob(project.project_id, deployJob.job_id)
          setDeployJob(j)
        }
      } catch {
        /* keep polling */
      }
    }, 1500)
    return () => clearInterval(interval)
  }, [
    project,
    cleanJob,
    trainJob,
    deployJob,
    setCleanJob,
    setTrainJob,
    setDeployJob,
  ])

  // Chain: clean → train → (maybe) deploy
  useEffect(() => {
    if (!project) return
    if (
      cleanJob?.status === "succeeded" &&
      !trainStartedRef.current &&
      !trainJob
    ) {
      trainStartedRef.current = true
      api
        .startTrain(project.project_id, {
          base_model: baseModel,
          preset: trainPreset,
          epochs: trainEpochs,
          mode: "auto",
          hf_token: hfToken ?? null,
        })
        .then(setTrainJob)
        .catch((e) => {
          const msg = e instanceof ApiError ? e.detail : (e as Error).message
          setStartError(msg || "Could not start training.")
          finishedRef.current = true
        })
    }
  }, [project, cleanJob, trainJob, baseModel, trainPreset, trainEpochs, hfToken, setTrainJob])

  useEffect(() => {
    if (!project) return
    if (
      purpose === "deploy" &&
      trainJob?.status === "succeeded" &&
      !deployStartedRef.current &&
      !deployJob
    ) {
      deployStartedRef.current = true
      api
        .startDeploy(project.project_id, {
          preset: deployPreset,
          mode: "transformers",
        })
        .then(setDeployJob)
        .catch((e) => {
          const msg = e instanceof ApiError ? e.detail : (e as Error).message
          setStartError(msg || "Could not start deployment.")
          finishedRef.current = true
        })
    }
  }, [project, purpose, trainJob, deployJob, deployPreset, setDeployJob])

  // Refresh project + advance to result when terminal state reached
  useEffect(() => {
    if (!project || finishedRef.current) return
    const goal =
      purpose === "deploy" ? deployJob?.status : trainJob?.status
    if (goal === "succeeded") {
      finishedRef.current = true
      api
        .getProject(project.project_id)
        .then((p) => {
          setProject(p)
          setStep("result")
        })
        .catch(() => setStep("result"))
    }
    if (
      cleanJob?.status === "failed" ||
      trainJob?.status === "failed" ||
      deployJob?.status === "failed"
    ) {
      finishedRef.current = true
    }
  }, [
    project,
    purpose,
    cleanJob,
    trainJob,
    deployJob,
    setProject,
    setStep,
  ])

  const phase = derivePhase(cleanJob?.status, trainJob, deployJob?.status, purpose)
  const failed =
    cleanJob?.status === "failed" ||
    trainJob?.status === "failed" ||
    deployJob?.status === "failed"
    || Boolean(startError)

  return (
    <StepShell
      eyebrow="Step 6"
      title={
        failed
          ? "The run needs your attention."
          : "Building your custom Gemma adapter."
      }
      description={
        failed
          ? "Something didn't go as planned. Open the side panel for full logs."
          : "Preparing your dataset, fine-tuning on the MI300X, then activating the Try-It chat endpoint. You can keep this tab open or come back later."
      }
      showBack={false}
    >
      <div className="rounded-xl border bg-card p-6 flex flex-col gap-5">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            {failed ? (
              <CircleAlert className="size-5 text-destructive" />
            ) : phase.complete ? (
              <CircleCheck className="size-5 text-emerald-600" />
            ) : (
              <Loader2 className="size-5 text-primary animate-spin" />
            )}
            <div className="flex flex-col min-w-0">
              <span className="text-sm font-semibold">{phase.label}</span>
              <span className="text-xs text-muted-foreground">
                {phase.detail}
              </span>
            </div>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setPanelOpen(!panelOpen)}
          >
            <PanelRightOpen />
            {panelOpen ? "Hide details" : "Show details"}
          </Button>
        </div>

        <Progress value={phase.progress} />

        <div className="grid grid-cols-3 gap-3">
          <PhaseChip
            label="Clean"
            status={cleanJob?.status ?? "queued"}
          />
          <PhaseChip
            label="Train"
            status={trainJob?.status ?? "queued"}
          />
          <PhaseChip
            label={purpose === "deploy" ? "Deploy" : "Package"}
            status={
              purpose === "deploy"
                ? (deployJob?.status ?? "queued")
                : trainJob?.status === "succeeded"
                  ? "succeeded"
                  : "queued"
            }
          />
        </div>
      </div>

      {failed && (
        <Alert variant="destructive">
          <AlertTitle>Run failed</AlertTitle>
          <AlertDescription>
            {[startError, cleanJob?.error, trainJob?.error, deployJob?.error]
              .filter(Boolean)
              .join(" · ") || "See the Logs tab for details."}
          </AlertDescription>
        </Alert>
      )}

      <div className="flex items-center justify-between gap-3">
        <Button variant="ghost" onClick={() => setStep("review")}>
          Edit recipe
        </Button>
        {failed && (
          <Button onClick={() => setStep("review")}>
            <Sparkles />
            Retry
          </Button>
        )}
      </div>
    </StepShell>
  )
}

function isTerminal(s: string): boolean {
  return s === "succeeded" || s === "failed" || s === "cancelled"
}

function derivePhase(
  clean: string | undefined,
  trainJob: Job | null,
  deploy: string | undefined,
  purpose: "download" | "deploy" | null,
): { label: string; detail: string; progress: number; complete: boolean } {
  const train = trainJob?.status
  const trainingProgress = trainingProgressFor(trainJob)
  if (clean && !isTerminal(clean))
    return {
      label: "Cleaning your files",
      detail: "Preparing and pairing your documents.",
      progress: 18,
      complete: false,
    }
  if (clean === "succeeded" && (!train || !isTerminal(train)))
    return {
      label: "Fine-tuning on MI300X",
      detail: trainingProgress?.detail ?? "LoRA training is running on the GPU.",
      progress: trainingProgress?.percent ?? 60,
      complete: false,
    }
  if (purpose === "deploy" && train === "succeeded" && deploy && !isTerminal(deploy))
    return {
      label: "Deploying endpoint",
      detail: "Activating the FastAPI inference path used by Try-It.",
      progress: 88,
      complete: false,
    }
  const goal = purpose === "deploy" ? deploy : train
  if (goal === "succeeded")
    return {
      label: "All done",
      detail: "Wrapping up artifacts.",
      progress: 100,
      complete: true,
    }
  return {
    label: "Queued",
    detail: "Waiting for the GPU box to pick up the job.",
    progress: 5,
    complete: false,
  }
}

function trainingProgressFor(
  job: Job | null,
): { percent: number; detail: string } | null {
  const raw = job?.result?.training_progress
  if (!raw || typeof raw !== "object") return null
  const progress = raw as Record<string, unknown>
  const percent = typeof progress.percent === "number" ? progress.percent : null
  const step = typeof progress.step === "number" ? progress.step : null
  const maxSteps = typeof progress.max_steps === "number" ? progress.max_steps : null
  const epoch = typeof progress.epoch === "number" ? progress.epoch : null
  const loss = typeof progress.loss === "number" ? progress.loss : null
  if (percent === null) return null
  const detailParts = []
  if (step !== null && maxSteps !== null) detailParts.push(`step ${step}/${maxSteps}`)
  if (epoch !== null) detailParts.push(`epoch ${epoch.toFixed(2)}`)
  if (loss !== null) detailParts.push(`loss ${loss.toFixed(3)}`)
  return {
    percent: Math.max(5, Math.min(99, percent)),
    detail: detailParts.length
      ? detailParts.join(" · ")
      : "Live trainer progress from the GPU.",
  }
}

function PhaseChip({
  label,
  status,
}: {
  label: string
  status: string
}) {
  const tone =
    status === "succeeded"
      ? "bg-[color-mix(in_oklch,var(--success)_15%,transparent)] text-[color-mix(in_oklch,var(--success)_70%,var(--foreground))] border-[color-mix(in_oklch,var(--success)_30%,var(--border))]"
      : status === "failed" || status === "cancelled"
        ? "bg-[color-mix(in_oklch,var(--destructive)_12%,transparent)] text-destructive border-[color-mix(in_oklch,var(--destructive)_30%,var(--border))]"
        : status === "running"
          ? "bg-primary/10 text-primary border-primary/30"
          : "bg-muted text-muted-foreground border-border"

  return (
    <div
      className={`flex flex-col gap-0.5 rounded-md border px-3 py-2 ${tone}`}
    >
      <span className="text-[11px] uppercase tracking-[0.14em] opacity-80">
        {label}
      </span>
      <span className="text-xs font-semibold capitalize">
        {status.replaceAll("_", " ")}
      </span>
    </div>
  )
}
