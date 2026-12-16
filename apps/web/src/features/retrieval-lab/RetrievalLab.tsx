import { useQuery } from "@tanstack/react-query";
import { ArrowUpDown, Cpu, Grid3x3 } from "lucide-react";
import { useEffect, useId, useMemo, useState } from "react";
import { filterSelectableModels, formatSelectableModelLabel } from "@/entities/model";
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
import { parseRetrievalSdkError } from "./math.ts";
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

  const runtimeQuery = useQuery({
    queryKey: ["studio-runtime", connectionMode, remoteBaseUrl],
    queryFn: async () => {
      const { data, error, response } = await sdkClient.GET("/admin/v1/studio/runtime");
      if (error || !data) {
        const parsed = parseRetrievalSdkError(error, response);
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
    return filterSelectableModels(
      runtimeQuery.data?.models ?? [],
      runtimeQuery.data?.loaded_specs ?? [],
      [allowedTask],
    );
  }, [activeTab, runtimeQuery.data?.loaded_specs, runtimeQuery.data?.models]);

  useEffect(() => {
    if (selectableModels.length === 0) {
      if (selectedModel !== "") {
        setSelectedModel("");
      }
      return;
    }
    const stillExists = selectableModels.some((m) => m.model_id === selectedModel);
    if (!stillExists) {
      setSelectedModel(selectableModels[0]?.model_id ?? "");
    }
  }, [selectableModels, selectedModel]);

  const runtimeErr = runtimeQuery.error as (Error & { status?: number; code?: string }) | null;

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
                  <option key={model.model_id} value={model.model_id}>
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
          <Badge variant="muted">Live API</Badge>
        </div>
      </header>

      {runtimeQuery.isPending ? (
        <div className="space-y-4">
          <SkeletonBlock className="h-44" />
          <SkeletonBlock className="h-44" />
        </div>
      ) : runtimeErr ? (
        runtimeErr.status === 401 || runtimeErr.status === 403 ? (
          <ForbiddenNotice title="Authentication Required" reason={runtimeErr.message} />
        ) : (
          <ErrorRetryBanner
            title="Runtime Unavailable"
            errorCode={runtimeErr.code}
            message={runtimeErr.message}
            onRetry={() => void runtimeQuery.refetch()}
            retrying={runtimeQuery.isFetching}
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
