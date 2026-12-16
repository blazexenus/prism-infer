import type { ConcurrencySnapshot } from "@prism-infer/sdk";
import { MetricTile } from "@/entities/telemetry";
import { Badge, Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui";

export interface LpmSchedulerCardProps {
  concurrency: ConcurrencySnapshot;
}

/** Live LPM scheduler, Radix prefix clustering, preemption, and admission control card. */
export function LpmSchedulerCard({ concurrency }: LpmSchedulerCardProps) {
  const clusterRatePct =
    concurrency.lpm_dispatched_total > 0
      ? ((concurrency.lpm_prefix_clustered_total / concurrency.lpm_dispatched_total) * 100).toFixed(
          1,
        )
      : null;

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>LPM Scheduler &amp; Admission Control</CardTitle>
          <CardDescription>
            Active decode sequences, longest-prefix-match dispatches, and admission gate state.
          </CardDescription>
        </div>
        <Badge
          variant={concurrency.admission_paused ? "double" : "solid"}
          dot={concurrency.admission_paused ? "none" : "solid"}
        >
          Admission: {concurrency.admission_paused ? "Paused" : "Active"}
        </Badge>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
          <MetricTile
            label="Active Decode Seqs"
            value={concurrency.active_decode_seqs}
            unit="seqs"
            emphasis={concurrency.active_decode_seqs > 0 ? "strong" : "default"}
            detail={`Active ${concurrency.active_requests} / ${concurrency.max_concurrency} · Streams ${concurrency.open_http_streams}`}
          />
          <MetricTile
            label="LPM Dispatches"
            value={concurrency.lpm_dispatched_total.toLocaleString()}
            detail={`Total requests ${concurrency.total_requests.toLocaleString()}`}
          />
          <MetricTile
            label="Prefix Clustered"
            value={concurrency.lpm_prefix_clustered_total.toLocaleString()}
            detail={
              clusterRatePct !== null
                ? `${clusterRatePct}% of LPM dispatches`
                : "Awaiting LPM dispatches"
            }
          />
          <MetricTile
            label="Preemption Events"
            value={concurrency.preemption_events.toLocaleString()}
            emphasis={concurrency.preemption_events > 0 ? "strong" : "muted"}
            detail={`Aborted ${concurrency.aborted_requests.toLocaleString()} · Permits ${concurrency.available_permits}`}
          />
          <MetricTile
            label="Admission Status"
            value={concurrency.admission_paused ? "Paused" : "Active"}
            emphasis={concurrency.admission_paused ? "strong" : "default"}
            detail={`Queued ${concurrency.queued_requests} / ${concurrency.max_waiting_requests} max`}
          />
        </div>
      </CardContent>
    </Card>
  );
}
