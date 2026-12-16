import { useQuery } from "@tanstack/react-query";
import { Pause, Play, RefreshCw } from "lucide-react";
import { useState } from "react";
import { useStudio } from "@/shared/platform";
import { Badge, Button, ErrorRetryBanner, ForbiddenNotice, SkeletonBlock } from "@/shared/ui";
import { DeviceTopologyTable } from "./DeviceTopologyTable.tsx";
import { LatencyConcurrencyGrid } from "./LatencyConcurrencyGrid.tsx";
import { LpmSchedulerCard } from "./LpmSchedulerCard.tsx";
import { StorageWaterfallCard } from "./StorageWaterfallCard.tsx";

export type TelemetryMonitorProps = Record<string, never>;

interface SdkFetchError extends Error {
  status?: number;
  code?: string;
}

function makeSdkError(error: unknown, response?: Response): SdkFetchError {
  const status = response?.status ?? 500;
  let message = `Request failed (${status})`;
  let code = `HTTP_${status}`;
  if (
    typeof error === "object" &&
    error !== null &&
    "error" in error &&
    typeof error.error === "object" &&
    error.error !== null
  ) {
    const body = error.error as { message?: unknown; code?: unknown };
    if (typeof body.message === "string" && body.message.trim()) {
      message = body.message;
    }
    if (typeof body.code === "string" && body.code.trim()) {
      code = body.code;
    }
  }
  return Object.assign(new Error(message), { status, code });
}

/** Real-time hardware topology, latency percentiles, and 3-tier memory waterfall telemetry. */
export function TelemetryMonitor(_props: TelemetryMonitorProps) {
  const { sdkClient, connectionMode, remoteBaseUrl } = useStudio();
  const [autoRefresh, setAutoRefresh] = useState(true);
  const intervalMs = autoRefresh ? 3_000 : false;

  const snapshotQuery = useQuery({
    queryKey: ["dashboard-snapshot", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/dashboard/api/snapshot");
      if (error || !data) {
        throw makeSdkError(error, response);
      }
      return data;
    },
    refetchInterval: intervalMs,
  });

  const devicesQuery = useQuery({
    queryKey: ["healthz-devices", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/healthz/devices");
      if (data) {
        return data;
      }
      if (response?.status === 503) {
        const body = await response
          .clone()
          .json()
          .catch(() => null);
        if (body && typeof body === "object") {
          return body as typeof data;
        }
      }
      throw makeSdkError(error, response);
    },
    refetchInterval: intervalMs,
  });

  const topologyQuery = useQuery({
    queryKey: ["admin-topology", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/topology");
      if (error || !data) {
        throw makeSdkError(error, response);
      }
      return data;
    },
    refetchInterval: intervalMs,
  });

  const runtimeQuery = useQuery({
    queryKey: ["studio-runtime", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/studio/runtime");
      if (error || !data) {
        throw makeSdkError(error, response);
      }
      return data;
    },
    refetchInterval: intervalMs,
  });

  const handleRefreshAll = async () => {
    await Promise.all([
      snapshotQuery.refetch(),
      devicesQuery.refetch(),
      topologyQuery.refetch(),
      runtimeQuery.refetch(),
    ]);
  };

  const isInitialLoading =
    snapshotQuery.isPending && devicesQuery.isPending && topologyQuery.isPending;
  const primaryErr =
    (snapshotQuery.error as SdkFetchError | null) ??
    (topologyQuery.error as SdkFetchError | null) ??
    (devicesQuery.error as SdkFetchError | null);

  const isFetching =
    snapshotQuery.isFetching ||
    devicesQuery.isFetching ||
    topologyQuery.isFetching ||
    runtimeQuery.isFetching;
  const devicesErr = devicesQuery.error as SdkFetchError | null;
  const hasDeviceRows =
    Boolean(devicesQuery.data) || (topologyQuery.data?.devices?.length ?? 0) > 0;

  return (
    <section aria-label="Hardware Telemetry and Topology" className="space-y-6 p-4 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-[var(--fg-primary)]">
            Hardware Telemetry &amp; HAL Topology
          </h1>
          <p className="text-xs text-[var(--fg-muted)]">
            Live TTFT/TPOT quantiles, Vegas congestion control, 3-tier memory waterfall, and device
            health.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Badge variant={autoRefresh ? "solid" : "dashed"} dot={autoRefresh ? "solid" : "none"}>
            {autoRefresh ? "Live 3s" : "Paused"}
          </Badge>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setAutoRefresh((prev) => !prev)}
            leftIcon={
              autoRefresh ? (
                <Pause className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
              )
            }
          >
            {autoRefresh ? "Pause" : "Resume"}
          </Button>
          <Button
            variant="secondary"
            size="sm"
            loading={isFetching}
            onClick={() => void handleRefreshAll()}
            leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            Refresh
          </Button>
        </div>
      </header>

      {isInitialLoading ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
            <SkeletonBlock className="h-28" />
            <SkeletonBlock className="h-28" />
            <SkeletonBlock className="h-28" />
            <SkeletonBlock className="h-28" />
            <SkeletonBlock className="h-28" />
          </div>
          <SkeletonBlock className="h-44" />
          <SkeletonBlock className="h-52" />
        </div>
      ) : primaryErr && !snapshotQuery.data ? (
        primaryErr.status === 401 || primaryErr.status === 403 ? (
          <ForbiddenNotice
            title="Authentication Required"
            reason={primaryErr.message || "Configure a valid Bearer API key in Deploy & Settings."}
          />
        ) : (
          <ErrorRetryBanner
            title="Telemetry Stream Unavailable"
            errorCode={primaryErr.code}
            message={primaryErr.message}
            onRetry={() => void handleRefreshAll()}
            retrying={isFetching}
          />
        )
      ) : (
        <>
          {topologyQuery.error ? (
            (topologyQuery.error as SdkFetchError).status === 401 ||
            (topologyQuery.error as SdkFetchError).status === 403 ? (
              <ForbiddenNotice
                title="Admin Topology Restricted"
                reason="Provide an API key in Deploy & Settings to inspect `/admin/v1/topology`."
              />
            ) : (
              <ErrorRetryBanner
                title="Topology Endpoint Error"
                errorCode={(topologyQuery.error as SdkFetchError).code}
                message={(topologyQuery.error as SdkFetchError).message}
                onRetry={() => void topologyQuery.refetch()}
              />
            )
          ) : null}

          {snapshotQuery.data ? (
            <>
              <LatencyConcurrencyGrid snapshot={snapshotQuery.data} />
              <LpmSchedulerCard concurrency={snapshotQuery.data.concurrency} />
              <StorageWaterfallCard
                tiers={snapshotQuery.data.tiers}
                spillover={snapshotQuery.data.spillover}
                prefillTokensTotal={snapshotQuery.data.telemetry.prefill_tokens_total}
                decodeTokensTotal={snapshotQuery.data.telemetry.decode_tokens_total}
                mtpAcceptRate={snapshotQuery.data.telemetry.mtp_accept_rate}
              />
            </>
          ) : null}

          {devicesErr ? (
            devicesErr.status === 401 || devicesErr.status === 403 ? (
              <ForbiddenNotice
                title="Device Health Restricted"
                reason={
                  devicesErr.message ||
                  "Provide an API key in Deploy & Settings to inspect `/healthz/devices`."
                }
              />
            ) : (
              <ErrorRetryBanner
                title="Device Health Endpoint Error"
                errorCode={devicesErr.code}
                message={devicesErr.message}
                onRetry={() => void devicesQuery.refetch()}
                retrying={devicesQuery.isFetching}
              />
            )
          ) : null}

          {!devicesErr || hasDeviceRows ? (
            <DeviceTopologyTable
              halDevice={runtimeQuery.data?.device}
              devicesHealth={devicesQuery.data}
              topology={topologyQuery.data}
            />
          ) : null}
        </>
      )}
    </section>
  );
}
