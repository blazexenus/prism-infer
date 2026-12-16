import type { DashboardSnapshot } from "@prism-infer/sdk";
import { formatBytes, formatPercent } from "@/entities/device";
import { MetricTile } from "@/entities/telemetry";

export interface LatencyConcurrencyGridProps {
  snapshot: DashboardSnapshot;
}

function formatUptime(secs: number): string {
  if (!Number.isFinite(secs) || secs < 0) {
    return "0s";
  }
  const hrs = Math.floor(secs / 3600);
  const mins = Math.floor((secs % 3600) / 60);
  const rem = Math.floor(secs % 60);
  if (hrs > 0) {
    return `${hrs}h ${mins}m ${rem}s`;
  }
  if (mins > 0) {
    return `${mins}m ${rem}s`;
  }
  return `${rem}s`;
}

function formatMs(val: number): string {
  if (!Number.isFinite(val)) {
    return "0.0";
  }
  return val.toFixed(1);
}

/** Top row of tabular-numeral KPI metric tiles for engine, latency, Vegas concurrency, and cache. */
export function LatencyConcurrencyGrid({ snapshot }: LatencyConcurrencyGridProps) {
  const { telemetry, concurrency, vegas, exact_cache } = snapshot;

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
      <MetricTile
        label="Engine & Uptime"
        value={formatUptime(snapshot.uptime_secs)}
        detail={`v${snapshot.engine_version} · fmt v${snapshot.format_version} · ${concurrency.completed_requests} done`}
      />
      <MetricTile
        label="TTFT P50"
        value={formatMs(telemetry.ttft_p50_ms)}
        unit="ms"
        emphasis={telemetry.ttft_samples > 0 ? "strong" : "muted"}
        detail={`P95 ${formatMs(telemetry.ttft_p95_ms)} ms · P99 ${formatMs(telemetry.ttft_p99_ms)} ms (${telemetry.ttft_samples})`}
      />
      <MetricTile
        label="TPOT P50"
        value={formatMs(telemetry.tpot_p50_ms)}
        unit="ms/tok"
        emphasis={telemetry.tpot_samples > 0 ? "strong" : "muted"}
        detail={`P95 ${formatMs(telemetry.tpot_p95_ms)} ms · P99 ${formatMs(telemetry.tpot_p99_ms)} ms (${telemetry.tpot_samples})`}
      />
      <MetricTile
        label="Concurrency & Vegas"
        value={`${concurrency.active_requests} / ${concurrency.max_concurrency}`}
        unit="slots"
        detail={`Queue ${concurrency.queued_requests} · cwnd ${vegas.batch_cwnd} · ${vegas.enabled ? `base ${formatMs(vegas.base_ttft_ms)}ms` : "Vegas off"}`}
      />
      <MetricTile
        label="Exact Cache Hit Rate"
        value={formatPercent(exact_cache.hit_ratio, { isRatio: true, decimals: 1 })}
        emphasis={exact_cache.enabled ? "default" : "muted"}
        detail={
          exact_cache.enabled
            ? `${exact_cache.hits} hits / ${exact_cache.misses} miss · ${formatBytes(exact_cache.used_bytes)}`
            : "Exact cache disabled"
        }
      />
    </div>
  );
}
