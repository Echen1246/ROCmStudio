import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"

import { cn } from "@/lib/utils"

const alertVariants = cva(
  "relative w-full rounded-lg border px-4 py-3 text-sm grid grid-cols-[0_1fr] has-[>svg]:grid-cols-[calc(var(--spacing)*4)_1fr] has-[>svg]:gap-x-3 items-start gap-y-1 [&>svg]:size-4 [&>svg]:translate-y-0.5 [&>svg]:text-current",
  {
    variants: {
      variant: {
        default: "bg-card text-card-foreground border",
        destructive:
          "bg-[color-mix(in_oklch,var(--destructive)_8%,var(--card))] text-destructive border-destructive/25 [&>svg]:text-destructive",
        warning:
          "bg-[color-mix(in_oklch,var(--warning)_12%,var(--card))] border-[color-mix(in_oklch,var(--warning)_30%,var(--border))] [&>svg]:text-[color-mix(in_oklch,var(--warning)_60%,var(--foreground))]",
        success:
          "bg-[color-mix(in_oklch,var(--success)_10%,var(--card))] border-[color-mix(in_oklch,var(--success)_30%,var(--border))] [&>svg]:text-[color-mix(in_oklch,var(--success)_60%,var(--foreground))]",
        info: "bg-[color-mix(in_oklch,var(--info)_10%,var(--card))] border-[color-mix(in_oklch,var(--info)_30%,var(--border))] [&>svg]:text-[color-mix(in_oklch,var(--info)_60%,var(--foreground))]",
      },
    },
    defaultVariants: { variant: "default" },
  },
)

const Alert = React.forwardRef<
  HTMLDivElement,
  React.HTMLAttributes<HTMLDivElement> & VariantProps<typeof alertVariants>
>(({ className, variant, ...props }, ref) => (
  <div
    ref={ref}
    role="alert"
    data-slot="alert"
    className={cn(alertVariants({ variant }), className)}
    {...props}
  />
))
Alert.displayName = "Alert"

const AlertTitle = React.forwardRef<
  HTMLParagraphElement,
  React.HTMLAttributes<HTMLHeadingElement>
>(({ className, ...props }, ref) => (
  <div
    ref={ref}
    data-slot="alert-title"
    className={cn("col-start-2 font-medium leading-none tracking-tight", className)}
    {...props}
  />
))
AlertTitle.displayName = "AlertTitle"

const AlertDescription = React.forwardRef<
  HTMLParagraphElement,
  React.HTMLAttributes<HTMLParagraphElement>
>(({ className, ...props }, ref) => (
  <div
    ref={ref}
    data-slot="alert-description"
    className={cn(
      "col-start-2 text-sm text-muted-foreground [&_p]:leading-relaxed",
      className,
    )}
    {...props}
  />
))
AlertDescription.displayName = "AlertDescription"

export { Alert, AlertTitle, AlertDescription }
