import { ArrowRight, Download, Globe } from "lucide-react"

import { Button } from "@/components/ui/button"
import { StepShell } from "@/components/step-shell"
import { useWorkflow, type Purpose } from "@/store/workflow"
import { cn } from "@/lib/utils"

const OPTIONS: Array<{
  id: Purpose
  title: string
  body: string
  icon: React.ReactNode
}> = [
  {
    id: "download",
    title: "Fine-tune + Download",
    body: "Train a LoRA adapter and grab a portable .zip you can use anywhere.",
    icon: <Download className="size-4" />,
  },
  {
    id: "deploy",
    title: "Fine-tune + Deploy",
    body: "Train and serve as an OpenAI-compatible endpoint on your droplet.",
    icon: <Globe className="size-4" />,
  },
]

export function PurposeStep() {
  const purpose = useWorkflow((s) => s.purpose)
  const setPurpose = useWorkflow((s) => s.setPurpose)
  const setStep = useWorkflow((s) => s.setStep)

  return (
    <StepShell
      eyebrow="Step 1"
      title="What do you want at the end?"
      description="Pick the outcome and we'll keep the rest of the workflow tight to it."
      footer={
        <Button
          size="lg"
          disabled={!purpose}
          onClick={() => setStep("model")}
        >
          Continue
          <ArrowRight />
        </Button>
      }
    >
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {OPTIONS.map((opt) => {
          const active = purpose === opt.id
          return (
            <button
              key={opt.id}
              type="button"
              onClick={() => setPurpose(opt.id)}
              className={cn(
                "group relative flex flex-col items-start gap-3 rounded-xl border-2 bg-card p-5 text-left transition-colors cursor-pointer",
                active
                  ? "border-primary bg-[color-mix(in_oklch,var(--primary)_8%,var(--card))] shadow-[0_0_0_4px_color-mix(in_oklch,var(--primary)_18%,transparent)]"
                  : "border-border hover:border-primary/50 hover:bg-[color-mix(in_oklch,var(--primary)_3%,var(--card))]",
              )}
            >
              <div className="flex items-center justify-between w-full">
                <span
                  className={cn(
                    "inline-flex size-9 items-center justify-center rounded-md transition-colors",
                    active
                      ? "bg-primary text-primary-foreground"
                      : "bg-primary/10 text-primary",
                  )}
                >
                  {opt.icon}
                </span>
                <span
                  className={cn(
                    "text-[10px] uppercase tracking-[0.16em] font-semibold rounded-full px-2 py-0.5 transition-colors",
                    active
                      ? "bg-primary text-primary-foreground"
                      : "bg-muted text-muted-foreground/70",
                  )}
                >
                  {active ? "Selected" : "Tap to pick"}
                </span>
              </div>
              <div className="flex flex-col gap-1.5">
                <span className="text-base font-semibold">{opt.title}</span>
                <span className="text-sm text-muted-foreground leading-relaxed">
                  {opt.body}
                </span>
              </div>
            </button>
          )
        })}
      </div>
    </StepShell>
  )
}
