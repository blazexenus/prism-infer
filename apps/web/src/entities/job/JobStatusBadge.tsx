import type { StudioJobKind, StudioJobStatus } from "@prism-infer/sdk";
import { AlertTriangle } from "lucide-react";
import { Badge, type BadgeDot, type BadgeVariant } from "@/shared/ui";

const JOB_STATUS_LABELS: Record<StudioJobStatus, string> = {
  queued: "Queued",
  running: "Running",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
};

const JOB_KIND_LABELS: Record<StudioJobKind, string> = {
  pull: "Pull",
  pack: "Pack",
};

const JOB_STYLE_MAP: Record<StudioJobStatus, { variant: BadgeVariant; dot: BadgeDot }> = {
  queued: { variant: "outline", dot: "none" },
  running: { variant: "dashed", dot: "ring" },
  completed: { variant: "solid", dot: "solid" },
  failed: { variant: "double", dot: "none" },
  cancelled: { variant: "muted", dot: "none" },
};

/** Format background Studio job status label. */
export function formatStudioJobStatus(status: StudioJobStatus): string {
  return JOB_STATUS_LABELS[status];
}

/** Format background Studio job category label. */
export function formatStudioJobKind(kind: StudioJobKind): string {
  return JOB_KIND_LABELS[kind];
}

export interface JobStatusBadgeProps {
  status: StudioJobStatus;
  kind?: StudioJobKind;
  className?: string;
}

/** Pure monochrome geometric badge for `StudioJobStatus` (+ optional `StudioJobKind`). */
export function JobStatusBadge({ status, kind, className }: JobStatusBadgeProps) {
  const style = JOB_STYLE_MAP[status];
  const label = kind
    ? `${formatStudioJobKind(kind)} · ${formatStudioJobStatus(status)}`
    : formatStudioJobStatus(status);

  return (
    <Badge variant={style.variant} dot={style.dot} className={className}>
      {status === "failed" ? (
        <span className="inline-flex items-center gap-1">
          <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span>{label}</span>
        </span>
      ) : (
        label
      )}
    </Badge>
  );
}
