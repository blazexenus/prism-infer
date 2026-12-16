import type { MemoryTierSnapshot, SpilloverSnapshot } from "@prism-infer/sdk";
import { MemoryTierBar } from "@/entities/device";
import { Badge, Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/shared/ui";

export interface StorageWaterfallCardProps {
  tiers: MemoryTierSnapshot;
  spillover: SpilloverSnapshot;
  prefillTokensTotal: number;
  decodeTokensTotal: number;
  mtpAcceptRate: number;
}

/** Three-tier L1 VRAM / L2 RAM Radix / L3 NVMe storage waterfall utilization card. */
export function StorageWaterfallCard({
  tiers,
  spillover,
  prefillTokensTotal,
  decodeTokensTotal,
  mtpAcceptRate,
}: StorageWaterfallCardProps) {
  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>3-Tier Storage Waterfall (L1 / L2 / L3)</CardTitle>
          <CardDescription>
            Physical VRAM, pinned L2 RAM Radix KV cache, and L3 NVMe cache budgets.
          </CardDescription>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge variant="outline">Prefill {prefillTokensTotal.toLocaleString()}</Badge>
          <Badge variant="outline">Decode {decodeTokensTotal.toLocaleString()}</Badge>
          {mtpAcceptRate > 0 ? (
            <Badge variant="solid">MTP {(mtpAcceptRate * 100).toFixed(1)}%</Badge>
          ) : null}
          <Badge variant={spillover.enabled ? "outline" : "muted"}>
            Spillover {spillover.enabled ? `${spillover.requests_forwarded} fwd` : "off"}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <MemoryTierBar
          label="L1 Device VRAM"
          usedBytes={tiers.vram_used_bytes}
          totalBytes={tiers.vram_total_bytes}
          tone="primary"
          detail="Active weights & resident KV blocks on primary accelerator"
        />
        <MemoryTierBar
          label="L2 Pinned RAM Radix Cache"
          totalBytes={tiers.ram_l2_budget_bytes}
          ratio={tiers.ram_radix_usage_ratio}
          tone="secondary"
          detail="Host pinned prefix KV-cache pool"
        />
        <MemoryTierBar
          label="L3 NVMe Cache"
          usedBytes={tiers.nvme_l3_used_bytes}
          totalBytes={tiers.nvme_l3_budget_bytes}
          tone="muted"
          detail="Local NVMe cold KV & expert spillover cache"
        />
      </CardContent>
    </Card>
  );
}
