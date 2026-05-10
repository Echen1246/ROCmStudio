import { useEffect, useState } from "react"
import { AnimatePresence, motion } from "framer-motion"

import { SidePanel } from "@/components/side-panel"
import { Topbar } from "@/components/topbar"
import { TooltipProvider } from "@/components/ui/tooltip"
import { CleanStep } from "@/steps/clean-step"
import { Landing } from "@/steps/landing"
import { ModelStep } from "@/steps/model-step"
import { PurposeStep } from "@/steps/purpose-step"
import { ResultStep } from "@/steps/result-step"
import { ReviewStep } from "@/steps/review-step"
import { RunStep } from "@/steps/run-step"
import { UploadStep } from "@/steps/upload-step"
import { api, type Project } from "@/lib/api"
import { useWorkflow, type Purpose, type WorkflowStep } from "@/store/workflow"
import { cn } from "@/lib/utils"

const STEP_COMPONENTS: Record<WorkflowStep, React.ComponentType> = {
  landing: Landing,
  purpose: PurposeStep,
  model: ModelStep,
  upload: UploadStep,
  clean: CleanStep,
  review: ReviewStep,
  run: RunStep,
  result: ResultStep,
}

function App() {
  const step = useWorkflow((s) => s.step)
  const panelOpen = useWorkflow((s) => s.panelOpen)
  const project = useWorkflow((s) => s.project)
  const setProject = useWorkflow((s) => s.setProject)
  const setPurpose = useWorkflow((s) => s.setPurpose)
  const setBaseModel = useWorkflow((s) => s.setBaseModel)
  const setStep = useWorkflow((s) => s.setStep)
  const [hydrated, setHydrated] = useState(
    () => !new URLSearchParams(window.location.search).get("project"),
  )
  const Component = STEP_COMPONENTS[step]

  useEffect(() => {
    const projectId = new URLSearchParams(window.location.search).get("project")
    if (!projectId) {
      return
    }

    api
      .getProject(projectId)
      .then((loadedProject) => {
        setProject(loadedProject)
        setBaseModel(loadedProject.base_model)
        setPurpose(purposeFor(loadedProject))
        setStep(stepFor(loadedProject))
      })
      .catch(() => {
        const url = new URL(window.location.href)
        url.searchParams.delete("project")
        window.history.replaceState(null, "", url)
      })
      .finally(() => setHydrated(true))
  }, [setBaseModel, setProject, setPurpose, setStep])

  useEffect(() => {
    if (!hydrated) return
    const url = new URL(window.location.href)
    if (project?.project_id) {
      if (url.searchParams.get("project") === project.project_id) return
      url.searchParams.set("project", project.project_id)
      window.history.replaceState(null, "", url)
      return
    }
    if (url.searchParams.has("project")) {
      url.searchParams.delete("project")
      window.history.replaceState(null, "", url)
    }
  }, [hydrated, project?.project_id])

  // Reset scroll on step change so users always land at the top of new content,
  // even after coming back from a long step.
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "auto" })
  }, [step])

  return (
    <TooltipProvider delayDuration={150}>
      <div className="min-h-screen flex flex-col bg-background text-foreground">
        <Topbar />
        <main
          className={cn(
            "flex-1 transition-[padding] duration-300 ease-out",
            panelOpen && "lg:pr-[420px] xl:pr-[460px]",
          )}
        >
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={step}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.18, ease: [0.2, 0.8, 0.2, 1] }}
            >
              <Component />
            </motion.div>
          </AnimatePresence>
        </main>
        <SidePanel />
      </div>
    </TooltipProvider>
  )
}

export default App

function purposeFor(project: Project): Purpose {
  return project.deployments.length > 0 || project.status === "deployed"
    ? "deploy"
    : "download"
}

function stepFor(project: Project): WorkflowStep {
  if (
    project.status === "deployed" ||
    project.status === "adapter_ready" ||
    project.training_runs.length > 0 ||
    project.deployments.length > 0
  ) {
    return "result"
  }
  if (project.datasets.length > 0 || project.status === "dataset_ready") return "review"
  if (project.files.length > 0 || project.status === "files_uploaded") return "clean"
  return "upload"
}
