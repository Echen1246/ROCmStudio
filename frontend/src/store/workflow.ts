import { create } from "zustand"

import type {
  HFConnectResponse,
  Job,
  Preflight,
  Project,
  ProjectFile,
} from "@/lib/api"

export type Purpose = "download" | "deploy"

export type CleanMode = "basic" | "agentic"

export type TrainPreset = "quick_demo" | "balanced" | "higher_quality"

export type DeployPreset = "safe" | "balanced" | "fast"

export type WorkflowStep =
  | "landing"
  | "purpose"
  | "model"
  | "upload"
  | "clean"
  | "review"
  | "run"
  | "result"

export const WORKFLOW_STEPS: WorkflowStep[] = [
  "purpose",
  "model",
  "upload",
  "clean",
  "review",
  "run",
  "result",
]

export interface CleanConfig {
  mode: CleanMode
  worker_count: number
  validation_split: number
  target_task: string
}

interface WorkflowState {
  step: WorkflowStep
  history: WorkflowStep[]

  purpose: Purpose | null
  baseModel: string

  hf: HFConnectResponse | null
  hfToken: string | null

  preflight: Preflight | null
  preflightFetchedAt: number | null

  project: Project | null
  uploadedFiles: ProjectFile[]

  cleanConfig: CleanConfig
  trainPreset: TrainPreset
  trainEpochs: number
  deployPreset: DeployPreset

  cleanJob: Job | null
  trainJob: Job | null
  deployJob: Job | null

  panelOpen: boolean
  rawLogs: boolean

  setStep: (step: WorkflowStep) => void
  goBack: () => void
  reset: () => void

  setPurpose: (p: Purpose) => void
  setBaseModel: (m: string) => void

  setHf: (hf: HFConnectResponse | null, token: string | null) => void
  setPreflight: (p: Preflight) => void

  setProject: (p: Project) => void
  appendFiles: (f: ProjectFile[]) => void

  setCleanConfig: (patch: Partial<CleanConfig>) => void
  setTrainPreset: (p: TrainPreset) => void
  setTrainEpochs: (epochs: number) => void
  setDeployPreset: (p: DeployPreset) => void

  setCleanJob: (j: Job | null) => void
  setTrainJob: (j: Job | null) => void
  setDeployJob: (j: Job | null) => void

  setPanelOpen: (v: boolean) => void
  setRawLogs: (v: boolean) => void
}

const defaultClean: CleanConfig = {
  mode: "basic",
  worker_count: 1,
  validation_split: 0.1,
  target_task: "Create a helpful support assistant from the uploaded files.",
}

export const useWorkflow = create<WorkflowState>((set, get) => ({
  step: "landing",
  history: [],

  purpose: null,
  baseModel: "google/gemma-4-E2B-it",

  hf: null,
  hfToken: null,

  preflight: null,
  preflightFetchedAt: null,

  project: null,
  uploadedFiles: [],

  cleanConfig: defaultClean,
  trainPreset: "quick_demo",
  trainEpochs: 1,
  deployPreset: "safe",

  cleanJob: null,
  trainJob: null,
  deployJob: null,

  panelOpen: false,
  rawLogs: false,

  setStep: (step) => {
    const prev = get().step
    set({
      step,
      history: prev === step ? get().history : [...get().history, prev],
      panelOpen: step === "run" || step === "result" ? true : get().panelOpen,
    })
  },
  goBack: () => {
    const hist = [...get().history]
    const prev = hist.pop()
    if (prev) set({ step: prev, history: hist })
  },
  reset: () =>
    set({
      step: "landing",
      history: [],
      project: null,
      uploadedFiles: [],
      cleanJob: null,
      trainJob: null,
      deployJob: null,
      panelOpen: false,
    }),

  setPurpose: (p) => set({ purpose: p }),
  setBaseModel: (m) => set({ baseModel: m }),

  setHf: (hf, token) => set({ hf, hfToken: token }),
  setPreflight: (p) => set({ preflight: p, preflightFetchedAt: Date.now() }),

  setProject: (p) => set({ project: p, uploadedFiles: p.files }),
  appendFiles: (f) =>
    set({ uploadedFiles: [...get().uploadedFiles, ...f] }),

  setCleanConfig: (patch) =>
    set({ cleanConfig: { ...get().cleanConfig, ...patch } }),
  setTrainPreset: (p) => set({ trainPreset: p }),
  setTrainEpochs: (epochs) => set({ trainEpochs: epochs }),
  setDeployPreset: (p) => set({ deployPreset: p }),

  setCleanJob: (j) => set({ cleanJob: j }),
  setTrainJob: (j) => set({ trainJob: j }),
  setDeployJob: (j) => set({ deployJob: j }),

  setPanelOpen: (v) => set({ panelOpen: v }),
  setRawLogs: (v) => set({ rawLogs: v }),
}))
