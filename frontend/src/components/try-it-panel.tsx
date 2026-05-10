import { useEffect, useRef, useState } from "react"
import {
  Bot,
  Eraser,
  Loader2,
  Send,
  Sparkles,
  User,
  Wand2,
} from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { api, ApiError } from "@/lib/api"
import { useWorkflow } from "@/store/workflow"
import { cn } from "@/lib/utils"

type Turn = {
  role: "user" | "assistant"
  content: string
  meta?: { duration_ms: number; tokens: number; mode?: string }
}

const SUGGESTIONS = [
  "What's your refund policy?",
  "Summarize the rules in one sentence.",
  "How do I reset my password?",
]

export function TryItPanel() {
  const project = useWorkflow((s) => s.project)
  const trainJob = useWorkflow((s) => s.trainJob)
  const hfToken = useWorkflow((s) => s.hfToken)
  const cleanCfg = useWorkflow((s) => s.cleanConfig)

  const [prompt, setPrompt] = useState("")
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [advanced, setAdvanced] = useState(false)
  const [maxTokens, setMaxTokens] = useState(256)
  const [temperature, setTemperature] = useState(0.7)
  const [systemPrompt, setSystemPrompt] = useState(cleanCfg.target_task)

  const [warmingUp, setWarmingUp] = useState(false)
  const [warm, setWarm] = useState(false)
  const transcriptRef = useRef<HTMLDivElement>(null)

  // Detect if the model is already loaded server-side so we can skip the
  // "loading model" banner on subsequent visits.
  useEffect(() => {
    api.inferenceStatus().then((s) => setWarm(Boolean(s.loaded))).catch(() => {})
  }, [])

  useEffect(() => {
    transcriptRef.current?.scrollTo({
      top: transcriptRef.current.scrollHeight,
      behavior: "smooth",
    })
  }, [turns.length, busy])

  const trainMode =
    (trainJob?.result as { training_run?: { mode?: string } } | undefined)
      ?.training_run?.mode ?? "unknown"
  const isMockAdapter = trainMode === "mock" || trainMode === "mock_after_real_failure"

  const send = async () => {
    if (!project) {
      setError("No project loaded.")
      return
    }
    const text = prompt.trim()
    if (!text) return

    setError(null)
    setPrompt("")
    setTurns((prev) => [...prev, { role: "user", content: text }])
    setBusy(true)
    if (!warm) setWarmingUp(true)

    try {
      const res = await api.generate(project.project_id, {
        prompt: text,
        max_new_tokens: maxTokens,
        temperature,
        system_prompt: systemPrompt || null,
        hf_token: hfToken,
      })
      setTurns((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.content || "(empty response)",
          meta: {
            duration_ms: res.duration_ms,
            tokens: res.completion_tokens,
            mode: res.mode,
          },
        },
      ])
      setWarm(true)
    } catch (e) {
      const msg = e instanceof ApiError ? e.detail : (e as Error).message
      setError(msg || "Generation failed.")
      // Roll back the user turn so they can retry without losing their text.
      setTurns((prev) => prev.slice(0, -1))
      setPrompt(text)
    } finally {
      setBusy(false)
      setWarmingUp(false)
    }
  }

  return (
    <div className="rounded-xl border bg-card flex flex-col overflow-hidden">
      <div className="flex items-center justify-between px-5 py-4 border-b">
        <div className="flex items-center gap-3">
          <span className="inline-flex size-9 items-center justify-center rounded-md bg-primary/10 text-primary">
            <Wand2 className="size-4" />
          </span>
          <div className="flex flex-col">
            <span className="text-sm font-semibold">Try the model</span>
            <span className="text-xs text-muted-foreground">
              Live inference on the MI300X · base + your LoRA adapter
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {warm && <Badge variant="success">Warm</Badge>}
          {!warm && warmingUp && (
            <Badge variant="info">
              <Loader2 className="size-3 animate-spin" /> Loading
            </Badge>
          )}
          {turns.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setTurns([])}
              className="text-muted-foreground"
            >
              <Eraser />
              Clear
            </Button>
          )}
        </div>
      </div>

      {isMockAdapter && (
        <Alert variant="warning" className="m-4 mb-0">
          <AlertTitle>Mock adapter</AlertTitle>
          <AlertDescription>
            This run produced a placeholder adapter (training fell back to
            mock). The base Gemma model still answers, but it hasn't been
            fine-tuned on your files.
          </AlertDescription>
        </Alert>
      )}

      <div
        ref={transcriptRef}
        className="px-5 py-4 flex flex-col gap-3 max-h-[460px] min-h-[180px] overflow-y-auto"
      >
        {turns.length === 0 && !busy && (
          <EmptyState onPick={(s) => setPrompt(s)} />
        )}
        {turns.map((t, i) => (
          <ChatBubble key={i} turn={t} />
        ))}
        {busy && (
          <div className="flex items-start gap-3">
            <BotAvatar />
            <div className="flex items-center gap-2 text-sm text-muted-foreground rounded-2xl rounded-tl-sm border bg-background px-3 py-2">
              <Loader2 className="size-3.5 animate-spin" />
              {warmingUp
                ? "Loading the model into VRAM (this happens once, ~30–60 s) …"
                : "Generating …"}
            </div>
          </div>
        )}
      </div>

      {error && (
        <Alert variant="destructive" className="mx-4 mb-3">
          <AlertTitle>Generation failed</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <div className="border-t bg-muted/40 p-3 flex flex-col gap-2">
        <div className="flex items-end gap-2">
          <Textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault()
                send()
              }
            }}
            placeholder="Ask anything that should be answered from your uploaded files… (⌘+Enter to send)"
            rows={2}
            className="resize-none bg-background"
          />
          <Button onClick={send} disabled={busy || !prompt.trim()} size="lg">
            {busy ? <Loader2 className="animate-spin" /> : <Send />}
            Send
          </Button>
        </div>
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <button
            type="button"
            onClick={() => setAdvanced((v) => !v)}
            className="hover:text-foreground transition-colors cursor-pointer"
          >
            {advanced ? "Hide" : "Show"} generation settings
          </button>
          <span>⌘ + Enter to send</span>
        </div>
        {advanced && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2">
            <NumberField
              label="Max new tokens"
              value={maxTokens}
              onChange={setMaxTokens}
              min={16}
              max={2048}
              step={16}
            />
            <NumberField
              label="Temperature"
              value={temperature}
              onChange={setTemperature}
              min={0}
              max={2}
              step={0.1}
            />
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="sys" className="text-xs text-muted-foreground">
                System prompt
              </Label>
              <Textarea
                id="sys"
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                rows={2}
                className="resize-none text-xs bg-background"
              />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function EmptyState({ onPick }: { onPick: (s: string) => void }) {
  return (
    <div className="flex flex-col items-center text-center gap-3 py-6">
      <span className="inline-flex size-10 items-center justify-center rounded-full bg-primary/10 text-primary">
        <Sparkles className="size-5" />
      </span>
      <div className="flex flex-col gap-1">
        <span className="text-sm font-semibold">
          Test your fine-tuned model
        </span>
        <span className="text-xs text-muted-foreground max-w-xs">
          The first message takes a moment while we load the weights onto the
          GPU.
        </span>
      </div>
      <div className="flex flex-wrap items-center justify-center gap-1.5 mt-1">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => onPick(s)}
            className="text-[11px] rounded-full border bg-background px-2.5 py-1 text-muted-foreground hover:text-foreground hover:border-primary/40 transition-colors cursor-pointer"
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  )
}

function ChatBubble({ turn }: { turn: Turn }) {
  if (turn.role === "user") {
    return (
      <div className="flex items-start gap-3 justify-end">
        <div className="rounded-2xl rounded-tr-sm bg-primary text-primary-foreground px-3.5 py-2 text-sm leading-relaxed max-w-[78%] whitespace-pre-wrap">
          {turn.content}
        </div>
        <UserAvatar />
      </div>
    )
  }
  return (
    <div className="flex items-start gap-3">
      <BotAvatar />
      <div className="flex flex-col gap-1 max-w-[78%]">
        <div className="rounded-2xl rounded-tl-sm border bg-background px-3.5 py-2 text-sm leading-relaxed whitespace-pre-wrap">
          {turn.content}
        </div>
        {turn.meta && (
          <div className="flex items-center gap-2 text-[10px] text-muted-foreground pl-1">
            <span>{turn.meta.tokens} tokens</span>
            <span>·</span>
            <span>{(turn.meta.duration_ms / 1000).toFixed(1)} s</span>
            {turn.meta.mode && (
              <>
                <span>·</span>
                <span className="uppercase tracking-wider">
                  {turn.meta.mode}
                </span>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function UserAvatar() {
  return (
    <span className="inline-flex size-7 items-center justify-center rounded-full bg-muted text-muted-foreground shrink-0">
      <User className="size-3.5" />
    </span>
  )
}

function BotAvatar() {
  return (
    <span className="inline-flex size-7 items-center justify-center rounded-full bg-primary/10 text-primary shrink-0">
      <Bot className="size-3.5" />
    </span>
  )
}

function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step,
}: {
  label: string
  value: number
  onChange: (n: number) => void
  min: number
  max: number
  step: number
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between">
        <Label className="text-xs text-muted-foreground">{label}</Label>
        <span className="text-xs font-mono text-foreground">{value}</span>
      </div>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
        className={cn(
          "w-full h-1.5 rounded-full appearance-none bg-border",
          "[&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:size-3.5 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-primary [&::-webkit-slider-thumb]:cursor-pointer",
        )}
      />
    </div>
  )
}
