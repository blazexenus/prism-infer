import type {
  DeviceHealthRecord,
  DevicesHealthzResponse,
  HalDeviceSummary,
  TopologyResponse,
} from "@prism-infer/sdk";

type DeviceHealthStatus = DeviceHealthRecord["status"];

import { formatBandwidthGbps, formatBytes } from "@/entities/device";
import {
  Badge,
  type BadgeDot,
  type BadgeVariant,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
} from "@/shared/ui";

export interface DeviceTopologyTableProps {
  halDevice?: HalDeviceSummary;
  devicesHealth?: DevicesHealthzResponse;
  topology?: TopologyResponse;
}

const HEALTH_BADGE_MAP: Record<
  DeviceHealthStatus,
  { label: string; variant: BadgeVariant; dot: BadgeDot }
> = {
  healthy: { label: "Healthy", variant: "solid", dot: "solid" },
  throttled_degraded: { label: "Throttled", variant: "double", dot: "none" },
  quarantined: { label: "Quarantined", variant: "double", dot: "none" },
};

function CapabilityBadges({ halDevice }: { halDevice?: HalDeviceSummary }) {
  if (!halDevice) {
    return null;
  }
  const flags: { key: string; enabled: boolean }[] = [
    { key: "FP8", enabled: halDevice.supports_hw_fp8 },
    { key: "NVFP4", enabled: halDevice.supports_hw_nvfp4 },
    { key: "W4", enabled: halDevice.supports_w4_kernel },
    { key: "Graph", enabled: halDevice.supports_graph_capture },
    { key: "Metal4", enabled: halDevice.supports_metal4_tensor_ops },
    { key: "Unified", enabled: halDevice.is_unified_memory },
  ];

  return (
    <div className="flex flex-wrap gap-1.5">
      {flags.map((flag) => (
        <Badge key={flag.key} variant={flag.enabled ? "solid" : "muted"}>
          {flag.key}
        </Badge>
      ))}
    </div>
  );
}

/** HAL device capability summary, per-device health table, and compiled plan topology. */
export function DeviceTopologyTable({
  halDevice,
  devicesHealth,
  topology,
}: DeviceTopologyTableProps) {
  const devices: readonly DeviceHealthRecord[] = devicesHealth?.devices ?? topology?.devices ?? [];
  const artifacts = topology?.model_artifacts ?? [];
  const shm = devicesHealth?.shm_supervisor;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>HAL Device &amp; Capability Matrix</CardTitle>
            <CardDescription>
              Hardware abstraction probe, thermal/throttling health, and supported kernel features.
            </CardDescription>
          </div>
          {halDevice ? (
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline">ABI v{halDevice.abi_version}</Badge>
              <Badge variant="outline">{halDevice.backend}</Badge>
              <Badge variant="outline">{halDevice.arch_tag}</Badge>
              <Badge variant="outline">{formatBandwidthGbps(halDevice.est_bandwidth_gbps)}</Badge>
            </div>
          ) : null}
        </CardHeader>

        <CardContent className="space-y-4">
          {halDevice ? (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3">
              <div className="space-y-1">
                <p className="font-mono text-sm font-semibold text-[var(--fg-primary)]">
                  {halDevice.device_name}
                </p>
                <p className="font-mono text-xs text-[var(--fg-muted)] tabular-nums">
                  Safe Budget {formatBytes(halDevice.safe_mem_budget_bytes)} / Total{" "}
                  {formatBytes(halDevice.total_memory_bytes)} · Available{" "}
                  {formatBytes(halDevice.available_memory_bytes)}
                </p>
              </div>
              <CapabilityBadges halDevice={halDevice} />
            </div>
          ) : null}

          {devices.length === 0 ? (
            <EmptyState
              title="No Accelerator Health Records"
              description="Device health records will appear once the HAL probe reports active adapters."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-default)] font-mono text-[11px] uppercase tracking-wider text-[var(--fg-muted)]">
                    <th className="py-2 pr-3">Device</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Dispatchable</th>
                    <th className="py-2 pr-3">Temp</th>
                    <th className="py-2 pr-3">Throttled</th>
                    <th className="py-2 pr-3">VRAM Used / Total</th>
                    <th className="py-2">Weight / Detail</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] font-mono tabular-nums">
                  {devices.map((dev) => {
                    const badgeStyle = HEALTH_BADGE_MAP[dev.status];
                    return (
                      <tr key={dev.device_id} className="hover:bg-[var(--surface-subtle)]">
                        <td className="py-2.5 pr-3 font-semibold text-[var(--fg-primary)]">
                          #{dev.device_id}{" "}
                          {halDevice && dev.device_id === 0 ? `(${halDevice.device_name})` : ""}
                        </td>
                        <td className="py-2.5 pr-3">
                          <Badge variant={badgeStyle.variant} dot={badgeStyle.dot}>
                            {badgeStyle.label}
                          </Badge>
                        </td>
                        <td className="py-2.5 pr-3">
                          <Badge variant={dev.dispatchable ? "solid" : "muted"}>
                            {dev.dispatchable ? "Yes" : "No"}
                          </Badge>
                        </td>
                        <td className="py-2.5 pr-3 text-[var(--fg-primary)]">
                          {Number.isFinite(dev.temp_celsius)
                            ? `${dev.temp_celsius.toFixed(1)} °C`
                            : "--"}
                        </td>
                        <td className="py-2.5 pr-3">
                          <Badge variant={dev.throttled ? "double" : "outline"}>
                            {dev.throttled ? "Throttled" : "Nominal"}
                          </Badge>
                        </td>
                        <td className="py-2.5 pr-3 text-[var(--fg-secondary)]">
                          {formatBytes(dev.vram_used_bytes)} / {formatBytes(dev.vram_total_bytes)}
                        </td>
                        <td className="py-2.5 text-[var(--fg-muted)]">
                          w={dev.routing_weight}
                          {dev.ecc_uncorrected_errors > 0
                            ? ` · ECC ${dev.ecc_uncorrected_errors}`
                            : ""}
                          {dev.detail ? ` · ${dev.detail}` : ""}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {shm ? (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3 font-mono text-xs text-[var(--fg-secondary)] tabular-nums">
              <span>
                SHM Supervisor:{" "}
                <strong className="text-[var(--fg-primary)] uppercase">{shm.overall_state}</strong>
              </span>
              <span>
                Workers {shm.healthy_workers}/{shm.total_workers} healthy · Active leases{" "}
                {shm.active_request_leases} · Orphan reclaimed {shm.reclaimed_orphan_handles}
              </span>
            </div>
          ) : null}
        </CardContent>
      </Card>

      {artifacts.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Compiled Execution Plans</CardTitle>
            <CardDescription>
              Per-model operator graph count, layer topology, and `.prism` artifact fingerprints.
            </CardDescription>
          </CardHeader>
          <CardContent className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {artifacts.map((art) => (
              <div
                key={art.model_id}
                className="rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 space-y-1.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-[var(--fg-primary)]">
                    {art.model_id}
                  </span>
                  {art.exec_plan ? (
                    <Badge variant="outline">{art.exec_plan.model_type}</Badge>
                  ) : null}
                </div>
                {art.exec_plan ? (
                  <p className="font-mono text-[11px] text-[var(--fg-secondary)] tabular-nums">
                    {art.exec_plan.num_layers} layers · {art.exec_plan.op_count} ops · GEMM
                    crossover {art.exec_plan.gemm_crossover} · MTP{" "}
                    {art.exec_plan.has_native_mtp ? "native" : "off"}
                  </p>
                ) : null}
                {art.artifact_meta ? (
                  <p className="font-mono text-[11px] text-[var(--fg-muted)] truncate tabular-nums">
                    {art.artifact_meta.quant_scheme} · {art.artifact_meta.tensor_count} tensors ·{" "}
                    {art.artifact_meta.hal_arch_tag}
                  </p>
                ) : null}
              </div>
            ))}
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
