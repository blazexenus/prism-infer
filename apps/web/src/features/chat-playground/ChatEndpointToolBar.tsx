import { useId } from "react";
import { Button, Label, Select } from "@/shared/ui";
import type { ChatEndpointMode, ToolChoiceSelection } from "./responsesProtocol.ts";

export interface ChatEndpointToolBarProps {
  effectiveEndpoint: ChatEndpointMode;
  onSelectEndpoint: (endpoint: ChatEndpointMode) => void;
  effectiveToolChoice: ToolChoiceSelection;
  onSelectToolChoice: (selection: ToolChoiceSelection) => void;
  availableToolNames: readonly string[];
  toolsEnabled: boolean;
  onEnableTools: () => void;
  isStreaming: boolean;
}

const ENDPOINT_OPTIONS: readonly { id: ChatEndpointMode; label: string }[] = [
  { id: "chat_completions", label: "/v1/chat/completions" },
  { id: "responses", label: "/v1/responses" },
  { id: "anthropic", label: "/v1/messages" },
];

function parseToolChoiceValue(raw: string): ToolChoiceSelection {
  if (raw === "auto" || raw === "none" || raw === "required" || raw.startsWith("fn:")) {
    return raw as ToolChoiceSelection;
  }
  return "auto";
}

/** Monochrome protocol endpoint (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) & `tool_choice` bar. */
export function ChatEndpointToolBar({
  effectiveEndpoint,
  onSelectEndpoint,
  effectiveToolChoice,
  onSelectToolChoice,
  availableToolNames,
  toolsEnabled,
  onEnableTools,
  isStreaming,
}: ChatEndpointToolBarProps) {
  const toolChoiceId = useId();

  return (
    <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-4 py-2 sm:px-6">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--fg-muted)]">
          Endpoint
        </span>
        <fieldset
          aria-label="API Endpoint Mode"
          className="m-0 inline-flex flex-wrap items-center rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-elevated)] p-0.5"
        >
          {ENDPOINT_OPTIONS.map((option) => {
            const active = effectiveEndpoint === option.id;
            return (
              <button
                key={option.id}
                type="button"
                disabled={isStreaming}
                aria-pressed={active}
                onClick={() => onSelectEndpoint(option.id)}
                className={
                  active
                    ? "rounded-[var(--radius-xs)] bg-[var(--accent-primary)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--accent-fg)] cursor-pointer disabled:opacity-45"
                    : "rounded-[var(--radius-xs)] px-2 py-0.5 font-mono text-[11px] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] cursor-pointer disabled:opacity-45"
                }
              >
                {option.label}
              </button>
            );
          })}
        </fieldset>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <Label htmlFor={toolChoiceId} className="font-mono text-[11px] uppercase tracking-wider">
          tool_choice
        </Label>
        <Select
          id={toolChoiceId}
          aria-label="tool_choice"
          value={effectiveToolChoice}
          disabled={isStreaming || !toolsEnabled}
          onChange={(e) => onSelectToolChoice(parseToolChoiceValue(e.target.value))}
          className="h-7 w-auto min-w-[160px] py-0 font-mono text-xs"
        >
          <option value="auto">auto</option>
          <option value="none">none</option>
          <option value="required">required</option>
          {availableToolNames.map((name) => (
            <option key={name} value={`fn:${name}`}>
              {`function: ${name}`}
            </option>
          ))}
        </Select>
        {!toolsEnabled ? (
          <Button
            variant="secondary"
            size="sm"
            disabled={isStreaming}
            onClick={onEnableTools}
            className="h-7 px-2 text-[11px]"
          >
            Enable Tools
          </Button>
        ) : null}
      </div>
    </div>
  );
}
