import { AlertTriangle, Inbox, Lock, RotateCw, X } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../lib/cn.ts";
import { Button } from "./Button.tsx";

const SKELETON_SLOTS = Array.from({ length: 24 }, (_, n) => `skeleton-slot-${n}`);

export interface SkeletonBlockProps {
  className?: string;
  lines?: number;
}

/** 1. Skeleton state: monochrome placeholder block aligned with layout geometry. */
export function SkeletonBlock({ className, lines = 1 }: SkeletonBlockProps) {
  if (lines <= 1) {
    return (
      <div
        aria-hidden="true"
        className={cn(
          "prism-skeleton h-4 w-full rounded-[var(--radius-xs)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)]",
          className,
        )}
      />
    );
  }
  const count = Math.min(lines, SKELETON_SLOTS.length);
  const slots = SKELETON_SLOTS.slice(0, count);
  return (
    <div aria-hidden="true" className={cn("flex flex-col gap-2", className)}>
      {slots.map((slot, pos) => (
        <div
          key={slot}
          className={cn(
            "prism-skeleton h-3.5 rounded-[var(--radius-xs)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)]",
            pos === count - 1 ? "w-2/3" : "w-full",
          )}
        />
      ))}
    </div>
  );
}

export interface EmptyStateProps {
  title: string;
  description?: string;
  icon?: ReactNode;
  actionLabel?: string;
  onAction?: () => void;
  className?: string;
}

/** 2. Empty state: 1px dashed container with monochrome icon and optional primary CTA. */
export function EmptyState({
  title,
  description,
  icon,
  actionLabel,
  onAction,
  className,
}: EmptyStateProps) {
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center gap-3 rounded-[var(--radius-md)] border border-dashed border-[var(--border-default)] bg-[var(--surface-subtle)] px-6 py-8 text-center",
        className,
      )}
    >
      <div className="text-[var(--fg-muted)]" aria-hidden="true">
        {icon ?? <Inbox className="h-6 w-6 stroke-[1.5]" />}
      </div>
      <div className="space-y-1">
        <p className="text-sm font-semibold text-[var(--fg-primary)]">{title}</p>
        {description ? (
          <p className="max-w-md text-xs leading-relaxed text-[var(--fg-muted)]">{description}</p>
        ) : null}
      </div>
      {actionLabel && onAction ? (
        <Button variant="primary" size="sm" onClick={onAction}>
          {actionLabel}
        </Button>
      ) : null}
    </div>
  );
}

export interface ErrorRetryBannerProps {
  title?: string;
  message: string;
  errorCode?: string;
  onRetry?: () => void;
  retryLabel?: string;
  retrying?: boolean;
  className?: string;
}

/** 4. Error + Retry state: high-contrast inverse/strong-bordered alert with explicit retry action. */
export function ErrorRetryBanner({
  title = "Operation failed",
  message,
  errorCode,
  onRetry,
  retryLabel = "Retry",
  retrying = false,
  className,
}: ErrorRetryBannerProps) {
  return (
    <div
      role="alert"
      className={cn(
        "flex flex-wrap items-start justify-between gap-3 rounded-[var(--radius-sm)] border border-[var(--status-error-border)] bg-[var(--status-error-bg)] px-4 py-3 text-[var(--status-error-fg)]",
        className,
      )}
    >
      <div className="flex items-start gap-2.5 min-w-0">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold tracking-wide uppercase">{title}</span>
            {errorCode ? (
              <span className="rounded-[var(--radius-xs)] border border-current px-1.5 py-0.5 font-mono text-[11px] leading-none tabular-nums">
                {errorCode}
              </span>
            ) : null}
          </div>
          <p className="text-xs leading-relaxed opacity-90 break-words">{message}</p>
        </div>
      </div>
      {onRetry ? (
        <Button
          variant="secondary"
          size="sm"
          loading={retrying}
          onClick={onRetry}
          leftIcon={<RotateCw className="h-3 w-3" aria-hidden="true" />}
        >
          {retryLabel}
        </Button>
      ) : null}
    </div>
  );
}

export interface ForbiddenNoticeProps {
  title?: string;
  reason: string;
  className?: string;
}

/** 5. Forbidden / Read-only state: double-bordered monochrome lock notice. */
export function ForbiddenNotice({
  title = "Action unavailable",
  reason,
  className,
}: ForbiddenNoticeProps) {
  return (
    <div
      role="status"
      className={cn(
        "flex items-start gap-2.5 rounded-[var(--radius-sm)] border-[3px] border-double border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] px-4 py-3 text-[var(--status-warning-fg)]",
        className,
      )}
    >
      <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[var(--fg-secondary)]" aria-hidden="true" />
      <div className="space-y-0.5">
        <p className="text-xs font-semibold uppercase tracking-wide">{title}</p>
        <p className="text-xs leading-relaxed text-[var(--fg-secondary)]">{reason}</p>
      </div>
    </div>
  );
}

export interface PendingSpinnerProps {
  label: string;
  detail?: string;
  progressPercent?: number | null;
  onCancel?: () => void;
  cancelLabel?: string;
  className?: string;
}

/** 6. Pending / Queued / Loading state: pulsing hollow ring, tabular progress, and optional cancel. */
export function PendingSpinner({
  label,
  detail,
  progressPercent,
  onCancel,
  cancelLabel = "Cancel",
  className,
}: PendingSpinnerProps) {
  const clampedPercent =
    typeof progressPercent === "number" && Number.isFinite(progressPercent)
      ? Math.max(0, Math.min(100, progressPercent))
      : null;

  return (
    <div
      role="status"
      aria-live="polite"
      className={cn(
        "flex items-center justify-between gap-3 rounded-[var(--radius-sm)] border border-dashed border-[var(--status-pending-border)] bg-[var(--status-pending-bg)] px-4 py-3 text-[var(--status-pending-fg)]",
        className,
      )}
    >
      <div className="flex items-center gap-2.5 min-w-0">
        <span
          className="prism-pending-ring h-3.5 w-3.5 shrink-0 rounded-full border-2 border-[var(--fg-primary)]"
          aria-hidden="true"
        />
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-[var(--fg-primary)] truncate">{label}</span>
            {clampedPercent !== null ? (
              <span className="font-mono text-xs font-semibold tabular-nums text-[var(--fg-primary)]">
                {clampedPercent.toFixed(0)}%
              </span>
            ) : null}
          </div>
          {detail ? <p className="text-xs text-[var(--fg-muted)] truncate">{detail}</p> : null}
        </div>
      </div>
      {onCancel ? (
        <Button
          variant="ghost"
          size="sm"
          onClick={onCancel}
          leftIcon={<X className="h-3 w-3" aria-hidden="true" />}
        >
          {cancelLabel}
        </Button>
      ) : null}
    </div>
  );
}
