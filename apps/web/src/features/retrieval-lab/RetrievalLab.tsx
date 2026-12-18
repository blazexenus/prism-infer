import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, ArrowUpDown, Cpu, Grid3x3 } from "lucide-react";
import { useEffect, useId, useMemo, useState } from "react";
import {
  filterModelListItems,
  formatSelectableModelLabel,
  hasLegacyUntypedModels,
} from "@/entities/model";
import { parseSdkError } from "@/shared/api";
import { useStudio } from "@/shared/platform";
import {
  Badge,
  Button,
  EmptyState,
  ErrorRetryBanner,
  ForbiddenNotice,
  Label,
  Select,
  SkeletonBlock,
} from "@/shared/ui";
import { EmbeddingsPanel } from "./EmbeddingsPanel.tsx";
import { RerankPanel } from "./RerankPanel.tsx";

export interface RetrievalLabProps {
  onNavigateModels?: () => void;
}

/** Embeddings similarity matrix and cross-encoder Rerank verification workbench. */
export function RetrievalLab({ onNavigateModels }: RetrievalLabProps) {
  const { sdkClient, connectionMode, remoteBaseUrl } = useStudio();
  const modelSelectId = useId();
  const [activeTab, setActiveTab] = useState<"embeddings" | "rerank">("embeddings");
  const [selectedModel, setSelectedModel] = useState("");

  const modelsQuery = useQuery({
    queryKey: ["v1-models", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/v1/models");
      if (error || !data) {
        const parsed = parseSdkError(error, response);
        throw Object.assign(new Error(parsed.message), {
          status: parsed.status,
          code: parsed.code,
        });
      }
      return data;
    },
    refetchInterval: 10_000,
  });

  const selectableModels = useMemo(() => {
    const allowedTask = activeTab === "embeddings" ? "embedding" : "rerank";
    return filterModelListItems(modelsQuery.data?.data ?? [], [allowedTask]);
  }, [activeTab, modelsQuery.data?.data]);

  const hasLegacyTaskFallback = useMemo(
    () => hasLegacyUntypedModels(selectableModels),
    [selectableModels],
  );

  useEffect(() => {
    if (selectableModels.length === 0) {
      if (selectedModel !== "") {
        setSelectedModel("");
      }
      return;
    }
    const stillExists = selectableModels.some((m) => m.id === selectedModel);
    if (!stillExists) {
      setSelectedModel(selectableModels[0]?.id ?? "");
    }
  }, [selectableModels, selectedModel]);

  const modelsErr = modelsQuery.error as (Error & { status?: number; code?: string }) | null;

  return (
    <section aria-label="Retrieval Lab" className="space-y-6 p-4 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-[var(--fg-primary)]">
            Retrieval Lab (Embeddings &amp; Rerank)
          </h1>
          <p className="text-xs text-[var(--fg-muted)]">
            Verify vector embeddings, pairwise cosine similarity, and cross-encoder document
            scoring.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-2">
            <Label htmlFor={modelSelectId} className="sr-only">
              Target Model
            </Label>
            <Select
              id={modelSelectId}
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              disabled={selectableModels.length === 0}
              className="h-8 min-w-[190px] font-mono text-xs"
            >
              {selectableModels.length === 0 ? (
                <option value="">
                  {activeTab === "embeddings" ? "No embedding models" : "No rerank models"}
                </option>
              ) : (
                selectableModels.map((model) => (
                  <option key={model.id} value={model.id}>
                    {formatSelectableModelLabel(model)}
                  </option>
                ))
              )}
            </Select>
          </div>

          <div className="flex items-center gap-1" role="tablist" aria-label="Retrieval Mode">
            <Button
              role="tab"
              aria-selected={activeTab === "embeddings"}
              variant={activeTab === "embeddings" ? "primary" : "secondary"}
              size="sm"
              onClick={() => setActiveTab("embeddings")}
              leftIcon={<Grid3x3 className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Embeddings
            </Button>
            <Button
              role="tab"
              aria-selected={activeTab === "rerank"}
              variant={activeTab === "rerank" ? "primary" : "secondary"}
              size="sm"
              onClick={() => setActiveTab("rerank")}
              leftIcon={<ArrowUpDown className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Rerank
            </Button>
          </div>
          <Badge variant="muted">/v1/models</Badge>
        </div>
      </header>

      {hasLegacyTaskFallback ? (
        <div
          role="status"
          className="flex flex-wrap items-center gap-2 rounded-[var(--radius-sm)] border-[3px] border-double border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] px-3 py-2 text-xs text-[var(--status-warning-fg)]"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <Badge variant="double">Task Metadata Missing</Badge>
          <span>
            Server returned models without <code>task</code> classification; displaying unclassified
            models in compatibility fallback mode.
          </span>
        </div>
      ) : null}

      {modelsQuery.isPending ? (
        <div className="space-y-4">
          <SkeletonBlock className="h-44" />
          <SkeletonBlock className="h-44" />
        </div>
      ) : modelsErr ? (
        modelsErr.status === 401 || modelsErr.status === 403 ? (
          <ForbiddenNotice title="Authentication Required" reason={modelsErr.message} />
        ) : (
          <ErrorRetryBanner
            title="Models Endpoint Unavailable"
            errorCode={modelsErr.code}
            message={modelsErr.message}
            onRetry={() => void modelsQuery.refetch()}
            retrying={modelsQuery.isFetching}
          />
        )
      ) : selectableModels.length === 0 ? (
        <EmptyState
          icon={<Cpu className="h-6 w-6 stroke-[1.5]" />}
          title={
            activeTab === "embeddings"
              ? "No Available Embedding Models"
              : "No Available Rerank Models"
          }
          description={`Deploy a ${activeTab === "embeddings" ? "embedding" : "rerank"} model (always-resident or on-demand) in Model Deployment to run retrieval checks.`}
          actionLabel={onNavigateModels ? "Go to Model Deployment" : undefined}
          onAction={onNavigateModels}
        />
      ) : activeTab === "embeddings" ? (
        <EmbeddingsPanel modelId={selectedModel} />
      ) : (
        <RerankPanel modelId={selectedModel} />
      )}
    </section>
  );
}
