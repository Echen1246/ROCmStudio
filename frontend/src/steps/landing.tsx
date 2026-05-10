import { ArrowRight, Cpu, Database, Sparkles, Wand2 } from "lucide-react"

import { Button } from "@/components/ui/button"
import { useWorkflow } from "@/store/workflow"

export function Landing() {
  const setStep = useWorkflow((s) => s.setStep)

  return (
    <div className="mx-auto w-full max-w-[860px] min-h-[calc(100vh-3.5rem)] px-6 pt-14 md:pt-20 pb-20 flex flex-col items-center text-center gap-10">
      <div className="inline-flex items-center gap-2 rounded-full border bg-card px-3 py-1 text-xs text-muted-foreground">
        <Sparkles className="size-3 text-primary" />
        ROCm Studio · Fine-tuning on AMD MI300X
      </div>

      <div className="flex flex-col items-center gap-5 max-w-[720px]">
        <h1 className="text-[44px] md:text-[56px] font-semibold tracking-[-0.02em] leading-[1.05]">
          Fine-tune a model from your files{" "}
          <span className="text-primary">on AMD GPUs.</span>
        </h1>
        <p className="text-lg text-muted-foreground leading-relaxed max-w-[60ch]">
          Upload docs, let agents clean them, fine-tune Gemma 4 E2B on a remote
          MI300X, then download adapter weights or deploy an API. No terminal
          required.
        </p>
      </div>

      <div className="flex items-center gap-3">
        <Button size="xl" onClick={() => setStep("purpose")}>
          Start workflow
          <ArrowRight />
        </Button>
        <Button variant="ghost" size="lg" asChild>
          <a
            href="https://github.com/ROCm"
            target="_blank"
            rel="noreferrer"
            className="text-muted-foreground"
          >
            How it works
          </a>
        </Button>
      </div>

      <div className="mt-6 grid grid-cols-1 sm:grid-cols-3 gap-3 w-full max-w-[820px]">
        <FeatureCell
          icon={<Database className="size-4" />}
          title="Upload"
          body="Drop in PDFs, CSVs, JSONL, MD, or TXT — agents convert them into clean training pairs."
        />
        <FeatureCell
          icon={<Wand2 className="size-4" />}
          title="Fine-tune"
          body="LoRA on Gemma 4 E2B with sensible defaults. We handle ROCm, dataset splits, and recipes."
        />
        <FeatureCell
          icon={<Cpu className="size-4" />}
          title="Ship"
          body="Download a portable adapter bundle, or deploy a vLLM endpoint with a real OpenAI-style URL."
        />
      </div>
    </div>
  )
}

function FeatureCell({
  icon,
  title,
  body,
}: {
  icon: React.ReactNode
  title: string
  body: string
}) {
  return (
    <div className="flex flex-col items-start text-left gap-2 rounded-xl border bg-card px-5 py-5">
      <span className="inline-flex size-8 items-center justify-center rounded-md bg-primary/10 text-primary">
        {icon}
      </span>
      <div className="text-sm font-semibold">{title}</div>
      <p className="text-[13px] leading-relaxed text-muted-foreground">{body}</p>
    </div>
  )
}
