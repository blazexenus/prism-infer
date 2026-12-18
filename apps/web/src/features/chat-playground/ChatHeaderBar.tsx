import type { ModelListItem } from "@prism-infer/sdk";
import { RefreshCw, SlidersHorizontal, Trash2 } from "lucide-react";
import { useId } from "react";
import { formatSelectableModelLabel, ModelStatusBadge } from "@/entities/model";
import { Badge, Button, Label, Select } from "@/shared/ui";
import type { ChatApiMode } from "./types.ts";

export interface ChatHeaderBarProps {
  models: readonly ModelListItem[];
  selectedModel: string;
  onSelectModel: (modelId: string) => void;
  onRefreshModels: () => void;
  isRefreshing: boolean;
  activeModelState: ModelListItem | null;
  apiMode: ChatApiMode;
  onApiModeChange: (mode: ChatApiMode) => void;
  cacheSalt: string;
  noDiskCache: boolean;
  isStreaming: boolean;
  canClearSession: boolean;
  onClearSession: () => void;
  showParams: boolean;
  onToggleParams: () => void;
}

/** Top control bar for ChatPlayground: model selector, persistence/cache badges, protocol toggle, and params toggle. */
export function ChatHeaderBar({
  models,
  selectedModel,
  onSelectModel,
  onRefreshModels,
  isRefreshing,
  activeModelState,
  apiMode,
  onApiModeChange,
  cacheSalt,
  noDiskCache,
  isStreaming,
  canClearSession,
  onClearSession,
  showParams,
  onToggleParams,
}: ChatHeaderBarProps) {
  const modelSelectId = useId();
  const trimmedSalt = cacheSalt.trim();

  return (
    <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--border-default)] bg-[var(--surface-canvas)] px-4 py-3 sm:px-6">
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="flex items-center gap-1.5">
          <Label htmlFor={modelSelectId} className="sr-only">
            Active Model
          </Label>
          <Select
            id={modelSelectId}
            value={selectedModel}
            onChange={(e) => onSelectModel(e.target.value)}
            disabled={models.length === 0 || isStreaming}
            className="h-8 min-w-[200px] font-mono text-xs"
          >
            {models.length === 0 ? (
              <option value="">No chat models available</option>
            ) : (
              models.map((model) => (
                <option key={model.id} value={model.id}>
                  {formatSelectableModelLabel(model)}
                </option>
              ))
            )}
          </Select>
          <Button
            variant="secondary"
            size="sm"
            onClick={onRefreshModels}
            disabled={isStreaming || isRefreshing}
            aria-label="Refresh available models"
            title="Refresh available models"
            className="h-8 w-8 px-0"
          >
            <RefreshCw
              className={isRefreshing ? "h-3.5 w-3.5 animate-spin" : "h-3.5 w-3.5"}
              aria-hidden="true"
            />
          </Button>
        </div>
        {activeModelState ? <ModelStatusBadge status={activeModelState.runtime_status} /> : null}
        <Badge variant="outline">Browser LocalStorage</Badge>
        {noDiskCache ? (
          <Badge variant="double">No Server Disk Cache</Badge>
        ) : trimmedSalt ? (
          <Badge variant="outline">{`Cache Salt: ${trimmedSalt}`}</Badge>
        ) : (
          <Badge variant="muted">Server Cache: Default</Badge>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <fieldset
          aria-label="API Protocol Mode"
          className="m-0 inline-flex items-center rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-0.5"
        >
          <button
            type="button"
            disabled={isStreaming}
            aria-pressed={apiMode === "openai"}
            onClick={() => onApiModeChange("openai")}
            className={
              apiMode === "openai"
                ? "rounded-[var(--radius-xs)] bg-[var(--accent-primary)] px-2.5 py-1 font-mono text-[11px] font-medium text-[var(--accent-fg)] cursor-pointer disabled:opacity-45"
                : "rounded-[var(--radius-xs)] px-2.5 py-1 font-mono text-[11px] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] cursor-pointer disabled:opacity-45"
            }
          >
            OpenAI
          </button>
          <button
            type="button"
            disabled={isStreaming}
            aria-pressed={apiMode === "anthropic"}
            onClick={() => onApiModeChange("anthropic")}
            className={
              apiMode === "anthropic"
                ? "rounded-[var(--radius-xs)] bg-[var(--accent-primary)] px-2.5 py-1 font-mono text-[11px] font-medium text-[var(--accent-fg)] cursor-pointer disabled:opacity-45"
                : "rounded-[var(--radius-xs)] px-2.5 py-1 font-mono text-[11px] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] cursor-pointer disabled:opacity-45"
            }
          >
            Anthropic
          </button>
        </fieldset>

        <Button
          variant="secondary"
          size="sm"
          onClick={onClearSession}
          disabled={!canClearSession}
          leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
        >
          Clear Turns
        </Button>
        <Button
          variant={showParams ? "primary" : "secondary"}
          size="sm"
          onClick={onToggleParams}
          leftIcon={<SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />}
        >
          Parameters
        </Button>
      </div>
    </header>
  );
}
