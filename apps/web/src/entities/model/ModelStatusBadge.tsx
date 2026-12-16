import type { EngineRuntimeStatus } from "@prism-infer/sdk";
import { AlertTriangle } from "lucide-react";
import { Badge, type BadgeDot, type BadgeVariant } from "@/shared/ui";
import { formatEngineRuntimeStatus } from "./format.ts";

export interface ModelStatusBadgeProps {
  status: EngineRuntimeStatus;
  className?: string;
}

const STATUS_STYLE_MAP: Record<EngineRuntimeStatus, { variant: BadgeVariant; dot: BadgeDot }> = {
  ready: { variant: "solid", dot: "solid" },
  starting: { variant: "dashed", dot: "ring" },
  sleeping: { variant: "muted", dot: "none" },
  failed: { variant: "double", dot: "none" },
};

/** Pure monochrome geometric status badge for `EngineRuntimeStatus`. */
export function ModelStatusBadge({ status, className }: ModelStatusBadgeProps) {
  const style = STATUS_STYLE_MAP[status];
  return (
    <Badge variant={style.variant} dot={style.dot} className={className}>
      {status === "failed" ? (
        <span className="inline-flex items-center gap-1">
          <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span>{formatEngineRuntimeStatus(status)}</span>
        </span>
      ) : (
        formatEngineRuntimeStatus(status)
      )}
    </Badge>
  );
}
