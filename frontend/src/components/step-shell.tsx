import { ArrowLeft } from "lucide-react"

import { Button } from "@/components/ui/button"
import { useWorkflow, WORKFLOW_STEPS, type WorkflowStep } from "@/store/workflow"
import { cn } from "@/lib/utils"

const STEP_LABELS: Record<WorkflowStep, string> = {
  landing: "Welcome",
  purpose: "Purpose",
  model: "Model",
  upload: "Files",
  clean: "Cleaning",
  review: "Review",
  run: "Run",
  result: "Result",
}

export function StepShell({
  eyebrow,
  title,
  description,
  children,
  footer,
  showBack = true,
}: {
  eyebrow?: string
  title: string
  description?: string
  children: React.ReactNode
  footer?: React.ReactNode
  showBack?: boolean
}) {
  const goBack = useWorkflow((s) => s.goBack)
  const history = useWorkflow((s) => s.history)
  const step = useWorkflow((s) => s.step)
  const idx = WORKFLOW_STEPS.indexOf(step)

  return (
    <div className="mx-auto w-full max-w-[760px] px-6 pt-10 pb-24 flex flex-col gap-6">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          {showBack && history.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              onClick={goBack}
              className="-ml-2 text-muted-foreground"
            >
              <ArrowLeft />
              Back
            </Button>
          )}
        </div>
        {idx >= 0 && (
          <div className="flex items-center gap-2 text-xs">
            <span className="font-medium text-foreground/80">
              {STEP_LABELS[step]}
            </span>
            <span className="text-muted-foreground/50">·</span>
            <span className="text-muted-foreground">
              Step {idx + 1} of {WORKFLOW_STEPS.length}
            </span>
          </div>
        )}
      </div>

      <div className="flex flex-col gap-2">
        {eyebrow && (
          <span className="text-[11px] uppercase tracking-[0.14em] font-medium text-primary/80">
            {eyebrow}
          </span>
        )}
        <h1 className="text-3xl md:text-[34px] font-semibold tracking-tight leading-tight">
          {title}
        </h1>
        {description && (
          <p className="text-[15px] text-muted-foreground leading-relaxed max-w-[60ch]">
            {description}
          </p>
        )}
      </div>

      <div className="flex flex-col gap-5">{children}</div>

      {footer && (
        <div className="mt-2 flex items-center justify-end gap-2">{footer}</div>
      )}

      {idx >= 0 && <StepDots count={WORKFLOW_STEPS.length} active={idx} />}
    </div>
  )
}

function StepDots({ count, active }: { count: number; active: number }) {
  return (
    <div className="mt-6 flex items-center justify-center gap-1.5">
      {Array.from({ length: count }).map((_, i) => (
        <span
          key={i}
          className={cn(
            "h-1.5 rounded-full transition-all",
            i === active
              ? "w-6 bg-primary"
              : i < active
                ? "w-1.5 bg-primary/70"
                : "w-1.5 bg-muted-foreground/25",
          )}
        />
      ))}
    </div>
  )
}
