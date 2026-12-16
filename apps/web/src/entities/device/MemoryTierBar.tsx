import { cn } from "@/shared/lib/cn";
import { formatBytes, formatPercent } from "./format.ts";

export type MemoryTierTone = "primary" | "secondary" | "muted";

export interface MemoryTierBarProps {
  label: string;
  usedBytes?: number;
  totalBytes: number;
  /** Optional normalized `[0, 1]` utilization ratio when exact `usedBytes` is unavailable. */
  ratio?: number;
  tone?: MemoryTierTone;
  detail?: string;
  className?: string;
}

const FILL_CLASSES: Record<MemoryTierTone, string> = {
  primary: "bg-[var(--fg-primary)]",
  secondary: "bg-[var(--fg-secondary)]",
  muted: "bg-[var(--fg-muted)]",
};

/** Pure monochrome high-contrast memory tier utilization bar with tabular legend. */
export function MemoryTierBar({
  label,
  usedBytes,
  totalBytes,
  ratio,
  tone = "primary",
  detail,
  className,
}: MemoryTierBarProps) {
  const safeTotal = Number.isFinite(totalBytes) && totalBytes > 0 ? totalBytes : 0;
  const derivedRatio =
    typeof ratio === "number" && Number.isFinite(ratio)
      ? Math.max(0, Math.min(1, ratio))
      : safeTotal > 0 && typeof usedBytes === "number" && Number.isFinite(usedBytes)
        ? Math.max(0, Math.min(1, usedBytes / safeTotal))
        : 0;
  const effectiveUsed =
    typeof usedBytes === "number" && Number.isFinite(usedBytes)
      ? usedBytes
      : Math.round(safeTotal * derivedRatio);
  const widthPercent = `${(derivedRatio * 100).toFixed(1)}%`;

  return (
    <div className={cn("space-y-1.5", className)}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-[var(--fg-secondary)]">{label}</span>
        <span className="font-mono text-xs tabular-nums text-[var(--fg-primary)]">
          {safeTotal > 0 ? (
            <>
              {formatBytes(effectiveUsed)}{" "}
              <span className="text-[var(--fg-muted)]">/ {formatBytes(safeTotal)}</span>{" "}
              <span className="text-[var(--fg-secondary)]">
                ({formatPercent(derivedRatio, { isRatio: true, decimals: 0 })})
              </span>
            </>
          ) : (
            <span className="text-[var(--fg-muted)]">Not allocated</span>
          )}
        </span>
      </div>
      <div
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(derivedRatio * 100)}
        className="h-2 w-full overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-default)] bg-[var(--surface-subtle)]"
      >
        <div
          className={cn("h-full transition-[width] duration-200", FILL_CLASSES[tone])}
          style={{ width: widthPercent }}
        />
      </div>
      {detail ? <p className="text-[11px] text-[var(--fg-muted)]">{detail}</p> : null}
    </div>
  );
}
