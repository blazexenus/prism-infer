const KIB = 1024;
const MIB = KIB * 1024;
const GIB = MIB * 1024;
const TIB = GIB * 1024;

/** Format byte counts into aligned GiB / MiB / KiB / B strings. */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 B";
  }
  if (bytes >= TIB) {
    return `${(bytes / TIB).toFixed(2)} TiB`;
  }
  if (bytes >= GIB) {
    return `${(bytes / GIB).toFixed(2)} GiB`;
  }
  if (bytes >= MIB) {
    return `${(bytes / MIB).toFixed(1)} MiB`;
  }
  if (bytes >= KIB) {
    return `${(bytes / KIB).toFixed(0)} KiB`;
  }
  return `${Math.round(bytes)} B`;
}

export interface FormatPercentOptions {
  /** Treat input in `[0, 1]` range as ratio instead of `[0, 100]` percentage. */
  isRatio?: boolean;
  decimals?: number;
}

/** Format utilization ratio or percentage deterministically. */
export function formatPercent(value: number, options: FormatPercentOptions = {}): string {
  const { isRatio = true, decimals = 1 } = options;
  if (!Number.isFinite(value)) {
    return "0.0%";
  }
  const pct = isRatio ? value * 100 : value;
  const clamped = Math.max(0, Math.min(100, pct));
  return `${clamped.toFixed(decimals)}%`;
}

/** Format estimated memory bandwidth in GB/s. */
export function formatBandwidthGbps(gbps: number): string {
  if (!Number.isFinite(gbps) || gbps <= 0) {
    return "0.0 GB/s";
  }
  return `${gbps.toFixed(1)} GB/s`;
}
