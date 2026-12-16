import type { ModelListItem, ModelSpec, ResidencyMode } from "@prism-infer/sdk";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { MessageSquare, RefreshCw } from "lucide-react";
import { useMemo, useState } from "react";
import { useStudio } from "@/shared/platform";
import { Badge, Button, ErrorRetryBanner, ForbiddenNotice, SkeletonBlock } from "@/shared/ui";
import { LoadedModelsPanel } from "./LoadedModelsPanel.tsx";
import { ScanDeployPanel } from "./ScanDeployPanel.tsx";
import { StudioJobsPanel } from "./StudioJobsPanel.tsx";
import {
  DEFAULT_DEPLOY_FORM,
  type DeployFormState,
  extractSdkError,
  toModelSpec,
} from "./types.ts";

export interface ModelManagerProps {
  onNavigateChat?: () => void;
}

/** Local model scanner, incremental model deployment, residency switcher, and Pull/Pack jobs. */
export function ModelManager({ onNavigateChat }: ModelManagerProps) {
  const { sdkClient, connectionMode, remoteBaseUrl } = useStudio();
  const queryClient = useQueryClient();

  const [form, setForm] = useState<DeployFormState>(DEFAULT_DEPLOY_FORM);
  const [isDeploying, setIsDeploying] = useState(false);
  const [deployError, setDeployError] = useState<string | null>(null);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [modelActionError, setModelActionError] = useState<string | null>(null);

  const runtimeQuery = useQuery({
    queryKey: ["studio-runtime", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/studio/runtime");
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data;
    },
    refetchInterval: 8_000,
  });

  const modelsListQuery = useQuery({
    queryKey: ["v1-models", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/v1/models");
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data;
    },
    refetchInterval: 10_000,
  });

  const modelMetaMap = useMemo(() => {
    const map: Record<string, ModelListItem> = {};
    for (const item of modelsListQuery.data?.data ?? []) {
      map[item.id] = item;
    }
    return map;
  }, [modelsListQuery.data?.data]);

  const activeModels = runtimeQuery.data?.models ?? [];
  const activeModelIds = useMemo(() => activeModels.map((m) => m.model_id), [activeModels]);
  const specMap = useMemo(() => {
    const map: Record<string, ModelSpec> = {};
    for (const spec of runtimeQuery.data?.loaded_specs ?? []) {
      map[spec.id] = spec;
    }
    return map;
  }, [runtimeQuery.data?.loaded_specs]);

  const invalidateModelQueries = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ["studio-runtime"] }),
      queryClient.invalidateQueries({ queryKey: ["v1-models"] }),
    ]);
  };

  const handleDeploySubmit = async () => {
    const spec = toModelSpec(form);
    if (!spec.id || !spec.path) {
      setDeployError("Model ID and artifact path are required.");
      return;
    }
    setIsDeploying(true);
    setDeployError(null);

    try {
      const { data, error, response } = await sdkClient.POST("/admin/v1/models/load", {
        body: { model_id: spec.id, spec },
      });
      if (error || !data) {
        const parsed = extractSdkError(error, response);
        setDeployError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      await invalidateModelQueries();
    } catch (err) {
      setDeployError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsDeploying(false);
    }
  };

  const handleSwitchResidency = async (modelId: string, residency: ResidencyMode) => {
    setBusyModelId(modelId);
    setModelActionError(null);
    try {
      const { error, response } = await sdkClient.POST("/admin/v1/models/{model_id}/residency", {
        params: { path: { model_id: modelId } },
        body: { residency, reason: "studio_manual_toggle" },
      });
      if (error) {
        const parsed = extractSdkError(error, response);
        setModelActionError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      await invalidateModelQueries();
    } catch (err) {
      setModelActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyModelId(null);
    }
  };

  const handleUnloadModel = async (modelId: string) => {
    setBusyModelId(modelId);
    setModelActionError(null);
    try {
      const { error, response } = await sdkClient.DELETE("/admin/v1/models/{model_id}", {
        params: { path: { model_id: modelId } },
      });
      if (error) {
        const parsed = extractSdkError(error, response);
        setModelActionError(`${parsed.code ? `[${parsed.code}] ` : ""}${parsed.message}`);
        return;
      }
      await invalidateModelQueries();
    } catch (err) {
      setModelActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyModelId(null);
    }
  };

  const runtimeErr = runtimeQuery.error as (Error & { status?: number; code?: string }) | null;

  return (
    <section aria-label="Model Deployment and Jobs" className="space-y-6 p-4 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-[var(--fg-primary)]">
            Model Deployment &amp; Asset Jobs
          </h1>
          <p className="text-xs text-[var(--fg-muted)]">
            Scan local artifacts, incrementally load or unload pool models, toggle Always/On-Demand
            residency, and manage Pull / Pack jobs.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {runtimeQuery.data ? (
            <Badge variant="outline">
              Engine {runtimeQuery.data.engine_version} · {runtimeQuery.data.device.backend}
            </Badge>
          ) : null}
          <Button
            variant="secondary"
            size="sm"
            loading={runtimeQuery.isFetching}
            onClick={() => void invalidateModelQueries()}
            leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            Refresh Pool
          </Button>
          {onNavigateChat ? (
            <Button
              variant={activeModels.length > 0 ? "primary" : "secondary"}
              size="sm"
              onClick={onNavigateChat}
              leftIcon={<MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Open Chat Playground
            </Button>
          ) : null}
        </div>
      </header>

      {runtimeQuery.isPending ? (
        <div className="space-y-4">
          <SkeletonBlock className="h-36" />
          <SkeletonBlock lines={4} />
        </div>
      ) : runtimeErr ? (
        runtimeErr.status === 401 || runtimeErr.status === 403 ? (
          <ForbiddenNotice
            title="Authentication Required"
            reason={runtimeErr.message || "Configure an API key in Deploy & Settings."}
          />
        ) : (
          <ErrorRetryBanner
            title="Failed to Load Model Pool"
            errorCode={runtimeErr.code}
            message={runtimeErr.message}
            onRetry={() => void runtimeQuery.refetch()}
            retrying={runtimeQuery.isFetching}
          />
        )
      ) : (
        <>
          <ScanDeployPanel
            form={form}
            onFormChange={setForm}
            activeModelIds={activeModelIds}
            isDeploying={isDeploying}
            deployError={deployError}
            onDeploySubmit={() => void handleDeploySubmit()}
          />

          <LoadedModelsPanel
            models={activeModels}
            modelMetaMap={modelMetaMap}
            specMap={specMap}
            busyModelId={busyModelId}
            actionError={modelActionError}
            onSwitchResidency={(id, res) => void handleSwitchResidency(id, res)}
            onUnloadModel={(id) => void handleUnloadModel(id)}
          />
        </>
      )}

      <StudioJobsPanel />
    </section>
  );
}
