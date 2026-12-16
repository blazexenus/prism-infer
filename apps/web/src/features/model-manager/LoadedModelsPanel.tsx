import type {
  ModelListItem,
  ModelSpec,
  ReconcileModelState,
  ResidencyMode,
} from "@prism-infer/sdk";
import { Cpu, Moon, Sun, Trash2 } from "lucide-react";
import { formatPercent } from "@/entities/device";
import { formatPlacementTier, ModelStatusBadge } from "@/entities/model";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  ErrorRetryBanner,
} from "@/shared/ui";

export interface LoadedModelsPanelProps {
  models: readonly ReconcileModelState[];
  modelMetaMap: Readonly<Record<string, ModelListItem>>;
  specMap: Readonly<Record<string, ModelSpec>>;
  busyModelId: string | null;
  actionError: string | null;
  onSwitchResidency: (modelId: string, residency: ResidencyMode) => void;
  onUnloadModel: (modelId: string) => void;
}

/** Deployed model runtime pool table with residency toggle and unload controls. */
export function LoadedModelsPanel({
  models,
  modelMetaMap,
  specMap,
  busyModelId,
  actionError,
  onSwitchResidency,
  onUnloadModel,
}: LoadedModelsPanelProps) {
  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>Deployed Model Pool</CardTitle>
          <CardDescription>
            Live placement tier, estimated TPOT, residency state, and lifecycle controls.
          </CardDescription>
        </div>
        <Badge variant="outline">{models.length} loaded</Badge>
      </CardHeader>
      <CardContent className="space-y-3">
        {actionError ? (
          <ErrorRetryBanner title="Model Operation Failed" message={actionError} />
        ) : null}

        {models.length === 0 ? (
          <EmptyState
            icon={<Cpu className="h-6 w-6 stroke-[1.5]" />}
            title="No Models Loaded in Engine Pool"
            description="Scan a local directory above or enter a ModelSpec to hot-deploy a model."
          />
        ) : (
          <div className="space-y-2.5">
            {models.map((model) => {
              const meta = modelMetaMap[model.model_id];
              const spec = specMap[model.model_id];
              const isBusy = busyModelId === model.model_id;
              const isSleeping = model.runtime_status === "sleeping";

              return (
                <div
                  key={model.model_id}
                  className="flex flex-col gap-3 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-4 lg:flex-row lg:items-center lg:justify-between"
                >
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-semibold text-[var(--fg-primary)]">
                        {model.model_id}
                      </span>
                      <ModelStatusBadge status={model.runtime_status} />
                      {isSleeping && model.placement_tier === "fused" ? (
                        <Badge variant="dashed">On-Demand Standby</Badge>
                      ) : (
                        <Badge variant="outline">{formatPlacementTier(model.placement_tier)}</Badge>
                      )}
                      {meta?.active_backend ? (
                        <Badge variant="outline">{meta.active_backend}</Badge>
                      ) : null}
                      {meta?.quant_scheme ? (
                        <Badge variant="muted">{meta.quant_scheme}</Badge>
                      ) : null}
                      {spec?.residency ? <Badge variant="outline">{spec.residency}</Badge> : null}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs text-[var(--fg-secondary)] tabular-nums">
                      <span>
                        Est. TPOT:{" "}
                        <strong className="text-[var(--fg-primary)]">
                          {typeof model.est_tpot_ms === "number"
                            ? `${model.est_tpot_ms.toFixed(1)} ms`
                            : "--"}
                        </strong>
                      </span>
                      {typeof model.state_pool_usage_ratio === "number" ? (
                        <span>
                          Pool Usage:{" "}
                          <strong className="text-[var(--fg-primary)]">
                            {formatPercent(model.state_pool_usage_ratio, {
                              isRatio: true,
                              decimals: 1,
                            })}
                          </strong>
                        </span>
                      ) : null}
                      {spec?.path ? (
                        <span
                          className="text-[var(--fg-muted)] truncate max-w-xs"
                          title={spec.path}
                        >
                          {spec.path}
                        </span>
                      ) : null}
                      {model.message ? (
                        <span className="text-[var(--fg-muted)] break-all">{model.message}</span>
                      ) : null}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    {isSleeping ? (
                      <Button
                        variant="primary"
                        size="sm"
                        loading={isBusy}
                        onClick={() => onSwitchResidency(model.model_id, "always")}
                        leftIcon={<Sun className="h-3.5 w-3.5" aria-hidden="true" />}
                      >
                        Wake (Always)
                      </Button>
                    ) : (
                      <Button
                        variant="secondary"
                        size="sm"
                        loading={isBusy}
                        onClick={() => onSwitchResidency(model.model_id, "on_demand")}
                        leftIcon={<Moon className="h-3.5 w-3.5" aria-hidden="true" />}
                      >
                        Sleep (On Demand)
                      </Button>
                    )}

                    <Button
                      variant="danger"
                      size="sm"
                      loading={isBusy}
                      onClick={() => onUnloadModel(model.model_id)}
                      leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
                    >
                      Unload
                    </Button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
