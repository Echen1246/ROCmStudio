import { useState } from "react"
import { ArrowRight, ExternalLink, Loader2, ShieldCheck } from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { StepShell } from "@/components/step-shell"
import { api, ApiError, type HFConnectResponse } from "@/lib/api"
import { useWorkflow } from "@/store/workflow"
import { cn } from "@/lib/utils"

export function ModelStep() {
  const setStep = useWorkflow((s) => s.setStep)
  const baseModel = useWorkflow((s) => s.baseModel)
  const setBaseModel = useWorkflow((s) => s.setBaseModel)
  const hf = useWorkflow((s) => s.hf)
  const setHf = useWorkflow((s) => s.setHf)

  return (
    <StepShell
      eyebrow="Step 2"
      title="Pick your base model."
      description="We're starting with Gemma 4 E2B because it fits in MI300X comfortably and trains in minutes."
      footer={
        <Button size="lg" onClick={() => setStep("upload")}>
          Continue
          <ArrowRight />
        </Button>
      }
    >
      <div className="rounded-xl border bg-card p-5 flex flex-col gap-3">
        <div className="flex items-start justify-between gap-3">
          <div className="flex flex-col gap-1">
            <div className="flex items-center gap-2">
              <span className="text-base font-semibold">
                google/gemma-4-E2B-it
              </span>
              <Badge variant="muted">Hugging Face</Badge>
            </div>
            <span className="text-sm text-muted-foreground">
              ~2B params · instruction-tuned · BF16 weights
            </span>
          </div>
          <Badge variant="success">Selected</Badge>
        </div>

        <Label htmlFor="base-model" className="text-xs text-muted-foreground">
          Override repo ID
        </Label>
        <Input
          id="base-model"
          value={baseModel}
          onChange={(e) => setBaseModel(e.target.value)}
          spellCheck={false}
        />
      </div>

      <HuggingFaceCard hf={hf} setHf={setHf} />
    </StepShell>
  )
}

function HuggingFaceCard({
  hf,
  setHf,
}: {
  hf: HFConnectResponse | null
  setHf: (hf: HFConnectResponse | null, token: string | null) => void
}) {
  const [token, setToken] = useState("")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const connect = async () => {
    setError(null)
    if (!token.trim()) {
      setError("Paste a Hugging Face token first.")
      return
    }
    setLoading(true)
    try {
      const res = await api.hfConnect(token.trim())
      setHf(res, token.trim())
      setToken("")
    } catch (e) {
      const msg = e instanceof ApiError ? e.detail : (e as Error).message
      setError(msg || "Could not validate token.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="rounded-xl border bg-card p-5 flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <ShieldCheck className="size-4 text-primary" />
        <span className="text-sm font-semibold">Connect Hugging Face</span>
        <span
          className={cn(
            "ml-auto text-xs",
            hf ? "text-emerald-600" : "text-muted-foreground",
          )}
        >
          {hf ? `Connected as @${hf.username}` : "Not connected"}
        </span>
      </div>
      <p className="text-sm text-muted-foreground leading-relaxed">
        Paste a HF access token to download gated weights and push the trained
        adapter back to your account. Without one, runs use the mock path with
        sample artifacts.
      </p>
      {hf ? (
        <div className="flex items-center justify-between rounded-md border bg-background px-3 py-2">
          <div className="flex items-center gap-3 min-w-0">
            {hf.avatar_url && (
              <img
                src={hf.avatar_url}
                alt=""
                className="size-8 rounded-full border"
              />
            )}
            <div className="flex flex-col min-w-0">
              <span className="text-sm font-medium truncate">
                {hf.full_name || hf.username}
              </span>
              <span className="text-xs text-muted-foreground truncate">
                @{hf.username} · {hf.type}
              </span>
            </div>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setHf(null, null)}
            className="text-muted-foreground"
          >
            Disconnect
          </Button>
        </div>
      ) : (
        <div className="flex flex-col sm:flex-row items-stretch sm:items-end gap-2">
          <div className="flex-1 flex flex-col gap-1.5">
            <Label htmlFor="hf-token" className="text-xs text-muted-foreground">
              Access token
            </Label>
            <Input
              id="hf-token"
              type="password"
              placeholder="hf_********************************"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              autoComplete="off"
            />
          </div>
          <Button
            onClick={connect}
            disabled={loading}
            className="sm:w-[140px]"
          >
            {loading ? <Loader2 className="animate-spin" /> : null}
            Connect
          </Button>
        </div>
      )}
      {error && (
        <Alert variant="destructive">
          <AlertTitle>Couldn't validate</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}
      <a
        href="https://huggingface.co/settings/tokens"
        target="_blank"
        rel="noreferrer"
        className="text-xs text-muted-foreground hover:text-foreground inline-flex items-center gap-1"
      >
        Create a new token <ExternalLink className="size-3" />
      </a>
    </div>
  )
}
