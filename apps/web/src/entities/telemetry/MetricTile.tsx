import { cn } from "@/shared/lib/cn";

export type MetricTileEmphasis = "default" | "strong" | "muted";

export interface MetricTileProps {
  label: string;
  value: string | number;
  unit?: string;
  detail?: string;
  emphasis?: MetricTileEmphasis;
  className?: string;
}

/** Tabular-numeral monochrome telemetry metric card. */
export function MetricTile({
  label,
  value,
  unit,
  detail,
  emphasis = "default",
  className,
}: MetricTileProps) {
  return (
    <div
      className={cn(
        "flex flex-col justify-between gap-2 rounded-[var(--radius-md)] border bg-[var(--surface-elevated)] p-4",
        emphasis === "strong" ? "border-[var(--border-strong)]" : "border-[var(--border-default)]",
        className,
      )}
    >
      <span className="text-xs font-medium text-[var(--fg-secondary)]">{label}</span>
      <div className="flex items-baseline gap-1.5">
        <span
          className={cn(
            "font-mono text-2xl leading-[1.25] font-semibold tracking-tight tabular-nums",
            emphasis === "muted" ? "text-[var(--fg-muted)]" : "text-[var(--fg-primary)]",
          )}
        >
          {value}
        </span>
        {unit ? (
          <span className="font-mono text-xs text-[var(--fg-muted)] tabular-nums">{unit}</span>
        ) : null}
      </div>
      {detail ? (
        <span className="font-mono text-[11px] leading-[1.35] text-[var(--fg-muted)] tabular-nums">
          {detail}
        </span>
      ) : null}
    </div>
  );
}
