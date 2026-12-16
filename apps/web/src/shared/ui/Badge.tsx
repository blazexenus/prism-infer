import type { HTMLAttributes } from "react";
import { cn } from "../lib/cn.ts";

export type BadgeVariant = "solid" | "outline" | "dashed" | "double" | "muted";
export type BadgeDot = "none" | "solid" | "ring";

export interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: BadgeVariant;
  dot?: BadgeDot;
}

const BADGE_VARIANTS: Record<BadgeVariant, string> = {
  solid:
    "bg-[var(--status-ready-bg)] text-[var(--status-ready-fg)] border border-[var(--status-ready-border)]",
  outline:
    "bg-[var(--surface-elevated)] text-[var(--fg-primary)] border border-[var(--border-default)]",
  dashed:
    "bg-[var(--status-pending-bg)] text-[var(--status-pending-fg)] border border-dashed border-[var(--status-pending-border)]",
  double:
    "bg-[var(--status-warning-bg)] text-[var(--status-warning-fg)] border-[3px] border-double border-[var(--status-warning-border)]",
  muted:
    "bg-[var(--status-muted-bg)] text-[var(--status-muted-fg)] border border-dashed border-[var(--status-muted-border)]",
};

/** Pure monochrome geometric badge for status, tier, and metadata tags. */
export function Badge({
  variant = "outline",
  dot = "none",
  className,
  children,
  ...rest
}: BadgeProps) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-[var(--radius-xs)] px-1.5 py-0.5 font-mono text-[11px] leading-[1.35] font-medium tracking-wide uppercase tabular-nums whitespace-nowrap",
        BADGE_VARIANTS[variant],
        className,
      )}
      {...rest}
    >
      {dot === "solid" ? (
        <span className="h-1.5 w-1.5 rounded-full bg-current shrink-0" aria-hidden="true" />
      ) : null}
      {dot === "ring" ? (
        <span
          className="prism-pending-ring h-2 w-2 rounded-full border-[1.5px] border-current shrink-0"
          aria-hidden="true"
        />
      ) : null}
      <span>{children}</span>
    </span>
  );
}
