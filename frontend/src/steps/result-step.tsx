import { Copy, Download, Sparkles } from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { StepShell } from "@/components/step-shell"
import { TryItPanel } from "@/components/try-it-panel"
import { api } from "@/lib/api"
import { useWorkflow } from "@/store/workflow"

export function ResultStep() {
  const project = useWorkflow((s) => s.project)
  const purpose = useWorkflow((s) => s.purpose)
  const trainJob = useWorkflow((s) => s.trainJob)
  const deployJob = useWorkflow((s) => s.deployJob)
  const reset = useWorkflow((s) => s.reset)

  const adapterName =
    (trainJob?.result as { adapter_bundle?: { name?: string } } | undefined)
      ?.adapter_bundle?.name ??
    (trainJob?.result as { adapter_zip?: string } | undefined)?.adapter_zip ??
    project?.artifacts.find((a) =>
      String((a as { name?: string }).name ?? "").endsWith(".zip"),
    )

  const adapterUrl =
    project && adapterName
      ? api.artifactUrl(
          project.project_id,
          String(
            (adapterName as { name?: string } | string) instanceof Object
              ? (adapterName as { name: string }).name
              : adapterName,
          ),
        )
      : null

  const endpointUrl =
    (deployJob?.result as { endpoint_url?: string } | undefined)?.endpoint_url ??
    latestDeploymentUrl(project) ??
    (project
      ? `${window.location.origin}/api/projects/${project.project_id}/inference`
      : "http://127.0.0.1:8080/v1/chat/completions")

  return (
    <StepShell
      eyebrow="Done"
      title={
        purpose === "deploy"
          ? "Your Try-It endpoint is ready."
          : "Your custom Gemma adapter is ready."
      }
      description={
        purpose === "deploy"
          ? "Use the chat panel below, or call the same FastAPI inference route directly."
          : "Download the LoRA bundle below — load it with PEFT on top of Gemma 4 E2B."
      }
      showBack={false}
    >
      {purpose === "deploy" ? (
        <DeployCard endpointUrl={endpointUrl} />
      ) : (
        <DownloadCard adapterUrl={adapterUrl} fileName={String(
          adapterName && typeof adapterName === "object"
            ? (adapterName as { name: string }).name
            : (adapterName as string | null) ?? "adapter.zip",
        )} />
      )}

      {project && <TryItPanel />}

      <div className="flex items-center justify-between">
        <Button variant="ghost" onClick={reset}>
          Start a new project
        </Button>
        <Button variant="outline" asChild>
          <a
            href="https://huggingface.co/google/gemma-4-E2B-it"
            target="_blank"
            rel="noreferrer"
          >
            View base model on HF
          </a>
        </Button>
      </div>
    </StepShell>
  )
}

function latestDeploymentUrl(project: ReturnType<typeof useWorkflow.getState>["project"]): string | null {
  const deployment = project?.deployments.at(-1)
  const endpoint = deployment?.endpoint_url
  return typeof endpoint === "string" ? endpoint : null
}

function DownloadCard({
  adapterUrl,
  fileName,
}: {
  adapterUrl: string | null
  fileName: string
}) {
  return (
    <div className="rounded-xl border bg-card p-5 flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="inline-flex size-9 items-center justify-center rounded-md bg-primary/10 text-primary">
            <Sparkles className="size-4" />
          </span>
          <div className="flex flex-col">
            <span className="text-sm font-semibold">{fileName}</span>
            <span className="text-xs text-muted-foreground">
              PEFT/LoRA adapter · load on top of google/gemma-4-E2B-it
            </span>
          </div>
        </div>
        <Badge variant="success">Ready</Badge>
      </div>
      {adapterUrl ? (
        <Button
          className="w-full"
          onClick={() => {
            window.location.href = adapterUrl
          }}
        >
          <Download />
          Download adapter ZIP
        </Button>
      ) : (
        <Alert variant="warning">
          <AlertTitle>Adapter not packaged yet</AlertTitle>
          <AlertDescription>
            The training job didn't produce a downloadable adapter. Check the
            side panel for details.
          </AlertDescription>
        </Alert>
      )}
      <div className="rounded-md border bg-background p-3 text-xs text-muted-foreground leading-relaxed">
        The ZIP contains the LoRA adapter, reports, recipe, and runnable
        `scripts/load_adapter.py` / `scripts/run_inference.py` examples. It
        does not include the full Gemma base weights.
      </div>
    </div>
  )
}

function DeployCard({ endpointUrl }: { endpointUrl: string }) {
  const curlScript = `curl -X POST "${endpointUrl}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "prompt": "What should users know from the uploaded files?",
    "max_new_tokens": 128,
    "temperature": 0.2
  }'`

  return (
    <div className="rounded-xl border bg-card p-5 flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="inline-flex size-9 items-center justify-center rounded-md bg-primary/10 text-primary">
            <Sparkles className="size-4" />
          </span>
          <div className="flex flex-col">
            <span className="text-sm font-semibold">Try-It request script</span>
            <span className="text-xs text-muted-foreground">
              FastAPI POST · base model plus your LoRA adapter
            </span>
          </div>
        </div>
        <Badge variant="success">Ready</Badge>
      </div>
      <div className="rounded-md border bg-background overflow-hidden">
        <pre className="max-h-64 overflow-auto p-3 text-xs leading-relaxed font-mono whitespace-pre-wrap">
          {curlScript}
        </pre>
      </div>
      <div className="flex items-center gap-2">
        <Button
          className="flex-1"
          onClick={() => navigator.clipboard.writeText(curlScript)}
        >
          <Copy />
          Copy script
        </Button>
        <Button
          variant="outline"
          onClick={() => navigator.clipboard.writeText(endpointUrl)}
        >
          Copy route
        </Button>
      </div>
      <p className="text-xs text-muted-foreground leading-relaxed">
        This route stays available while the ROCm Studio droplet and backend are
        running. The first request may warm-load the model; later requests reuse
        the loaded adapter unless the server restarts or another adapter is
        loaded.
      </p>
    </div>
  )
}
