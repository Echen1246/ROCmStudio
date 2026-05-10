import { ArrowRight, Sparkles } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import {
  ToggleGroup,
  ToggleGroupItem,
} from "@/components/ui/toggle-group"
import { StepShell } from "@/components/step-shell"
import { useWorkflow, type CleanMode } from "@/store/workflow"

const MODES: Array<{ id: CleanMode; title: string; body: string }> = [
  {
    id: "basic",
    title: "Basic",
    body: "Fast parser · deterministic train/val JSONL",
  },
  {
    id: "agentic",
    title: "Agentic",
    body: "Gemma workers · extractor, normalizer, critic",
  },
]

export function CleanStep() {
  const setStep = useWorkflow((s) => s.setStep)
  const cfg = useWorkflow((s) => s.cleanConfig)
  const setCfg = useWorkflow((s) => s.setCleanConfig)

  const applyMode = (mode: CleanMode) => {
    setCfg({
      mode,
      worker_count: mode === "agentic" ? 3 : 1,
      validation_split: mode === "agentic" ? 0.15 : 0.1,
    })
  }

  return (
    <StepShell
      eyebrow="Step 4"
      title="Choose how to clean the dataset."
      description="Basic uses the deterministic parser. Agentic uses one shared Gemma model with logical workers that extract, normalize, and review training examples."
      footer={
        <Button size="lg" onClick={() => setStep("review")}>
          Continue
          <ArrowRight />
        </Button>
      }
    >
      <div className="rounded-xl border bg-card p-5 flex flex-col gap-4">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sparkles className="size-4 text-primary" />
            <span className="text-sm font-semibold">Cleaning mode</span>
          </div>
          <Badge variant="muted">
            {MODES.find((p) => p.id === cfg.mode)?.body}
          </Badge>
        </div>
        <ToggleGroup
          type="single"
          value={cfg.mode}
          onValueChange={(v) => v && applyMode(v as CleanMode)}
        >
          {MODES.map((p) => (
            <ToggleGroupItem key={p.id} value={p.id} className="flex-1">
              {p.title}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </div>

      {cfg.mode === "agentic" && (
        <div className="rounded-xl border bg-card p-5 flex flex-col gap-4">
          <div className="flex items-center justify-between gap-3">
            <div className="flex flex-col gap-0.5">
              <span className="text-sm font-semibold">Gemma worker roles</span>
              <span className="text-xs text-muted-foreground">
                Workers share one loaded model; they split chunk-level cleaning
                roles before the aggregator writes the final dataset.
              </span>
            </div>
            <Badge variant="info">{cfg.worker_count} workers</Badge>
          </div>
          <ToggleGroup
            type="single"
            value={String(cfg.worker_count)}
            onValueChange={(v) => v && setCfg({ worker_count: Number(v) })}
          >
            <ToggleGroupItem value="3" className="flex-1 flex-col h-auto py-3">
              <span className="text-sm font-semibold">3 workers</span>
              <span className="text-[11px] text-muted-foreground font-normal">
                Extractor · Normalizer · Coverage
              </span>
            </ToggleGroupItem>
            <ToggleGroupItem value="6" className="flex-1 flex-col h-auto py-3">
              <span className="text-sm font-semibold">6 workers</span>
              <span className="text-[11px] text-muted-foreground font-normal">
                Adds Safety · Format · Critic
              </span>
            </ToggleGroupItem>
          </ToggleGroup>
        </div>
      )}

      <div className="rounded-xl border bg-card p-5 flex flex-col gap-2">
        <Label htmlFor="task-prompt" className="text-sm font-semibold">
          What should the model do?
        </Label>
        <p className="text-xs text-muted-foreground">
          One sentence. Used to steer the cleaning pass and as the system
          prompt during eval.
        </p>
        <Textarea
          id="task-prompt"
          value={cfg.target_task}
          onChange={(e) => setCfg({ target_task: e.target.value })}
          rows={3}
        />
      </div>
    </StepShell>
  )
}
