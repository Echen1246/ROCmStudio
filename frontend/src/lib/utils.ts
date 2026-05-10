import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function humanizeBytes(bytes: number): string {
  let size = bytes
  for (const unit of ["B", "KB", "MB", "GB", "TB"]) {
    if (size < 1024 || unit === "TB") {
      return unit === "B"
        ? `${Math.round(size)} ${unit}`
        : `${size.toFixed(size >= 100 ? 0 : 1)} ${unit}`
    }
    size /= 1024
  }
  return `${size.toFixed(1)} TB`
}

export function shortId(id: string, len = 8): string {
  return id.length > len ? `${id.slice(0, len)}…` : id
}
