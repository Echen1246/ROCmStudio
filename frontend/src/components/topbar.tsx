import { useEffect } from "react"
import { Cpu, KeyRound, type LucideIcon } from "lucide-react"

import { useWorkflow } from "@/store/workflow"
import { api, type Preflight } from "@/lib/api"
import { cn } from "@/lib/utils"

function StatusPill({
  icon: Icon,
  label,
  tone,
  detail,
}: {
  icon: LucideIcon
  label: string
  tone: "ok" | "warn" | "fail" | "idle"
  detail?: string
}) {
  const dotClass = {
    ok: "bg-[color-mix(in_oklch,var(--success)_70%,white)]",
    warn: "bg-[color-mix(in_oklch,var(--warning)_70%,white)]",
    fail: "bg-[color-mix(in_oklch,var(--destructive)_75%,white)]",
    idle: "bg-muted-foreground/50",
  }[tone]

  return (
    <div
      className={cn(
        "inline-flex items-center gap-2 h-8 px-2.5 rounded-full border bg-card text-xs text-muted-foreground",
      )}
      title={detail}
    >
      <Icon className="size-3.5 text-muted-foreground" />
      <span className="text-foreground/90 font-medium">{label}</span>
      <span className={cn("size-2 rounded-full", dotClass)} />
    </div>
  )
}

export function Topbar() {
  const hf = useWorkflow((s) => s.hf)
  const preflight = useWorkflow((s) => s.preflight)
  const setPreflight = useWorkflow((s) => s.setPreflight)

  useEffect(() => {
    if (preflight) return
    api
      .preflight()
      .then(setPreflight)
      .catch(() => {})
  }, [preflight, setPreflight])

  const gpu = computeGpuTone(preflight)
  const hfTone: "ok" | "fail" = hf ? "ok" : "fail"
  const loading = !preflight

  return (
    <header className="sticky top-0 z-30 border-b bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex h-14 w-full max-w-[1180px] items-center justify-between px-6">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex size-7 items-center justify-center rounded-md bg-primary/10 text-primary">
            <Cpu className="size-4" />
          </span>
          <div className="flex flex-col leading-tight">
            <span className="text-sm font-semibold tracking-tight">
              ROCm Studio
            </span>
            <span className="text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
              Fine-tune on AMD
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <StatusPill
            icon={KeyRound}
            label={hf ? `HF · ${hf.username}` : "HF: not connected"}
            tone={hfTone}
            detail={
              hf
                ? "Hugging Face token validated for this session"
                : "Connect a Hugging Face token in Step 2 to fetch gated weights"
            }
          />
          <StatusPill
            icon={Cpu}
            label={loading ? "GPU: …" : gpu.label}
            tone={gpu.tone}
            detail={gpu.detail}
          />
        </div>
      </div>
    </header>
  )
}

function computeGpuTone(preflight: Preflight | null): {
  tone: "ok" | "warn" | "fail" | "idle"
  label: string
  detail: string
} {
  if (!preflight) return { tone: "idle", label: "GPU: …", detail: "Checking" }
  // The backend's `gpu` check runs torch.cuda.is_available() — that's the
  // single source of truth for whether real-mode runs will land on a GPU.
  const gpu = preflight.gpu
  if (gpu?.status === "pass") {
    // Friendly device name comes back as "1x MI300X via ROCm 7.0..."; trim it.
    const friendly =
      gpu.detail?.replace(/^\d+x\s+/, "").replace(/\s+via.*$/, "") || "GPU"
    return {
      tone: "ok",
      label: `${friendly || "MI300X"} · ready`,
      detail: gpu.detail || "Accelerator detected",
    }
  }
  return {
    tone: "warn",
    label: "GPU: mock mode",
    detail:
      gpu?.detail ||
      "torch reports no accelerator — runs will use the mock path",
  }
}
