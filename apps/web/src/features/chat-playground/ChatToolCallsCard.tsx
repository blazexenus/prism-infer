import { ChevronDown, ChevronRight, Send, Wrench } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge, Button, Label, Textarea } from "@/shared/ui";
import type { ChatToolCall } from "./types.ts";

export interface ToolResultSubmission {
  readonly toolCallId: string;
  readonly toolName: string;
  readonly content: string;
}

export interface ChatToolCallsCardProps {
  turnId: string;
  toolCalls: readonly ChatToolCall[];
  submittedToolCallIds: ReadonlySet<string>;
  isLatestTurn: boolean;
  isLiveTurn: boolean;
  isStreaming: boolean;
  onSubmitToolResults: (results: readonly ToolResultSubmission[]) => void;
}

function formatToolArgs(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    return "{}";
  }
  try {
    return JSON.stringify(JSON.parse(trimmed), null, 2);
  } catch {
    return trimmed;
  }
}

/** Monochrome tool_calls inspector with inline Tool Result fill-and-return loop. */
export function ChatToolCallsCard({
  turnId,
  toolCalls,
  submittedToolCallIds,
  isLatestTurn,
  isLiveTurn,
  isStreaming,
  onSubmitToolResults,
}: ChatToolCallsCardProps) {
  const [draftByCallId, setDraftByCallId] = useState<Record<string, string>>({});
  const [openByCallId, setOpenByCallId] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!isLatestTurn || isLiveTurn) {
      return;
    }
    setOpenByCallId((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const tc of toolCalls) {
        if (!submittedToolCallIds.has(tc.id) && next[tc.id] === undefined) {
          next[tc.id] = true;
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [isLatestTurn, isLiveTurn, submittedToolCallIds, toolCalls]);

  const filledEntries: ToolResultSubmission[] = [];
  for (const tc of toolCalls) {
    const content = (draftByCallId[tc.id] ?? "").trim();
    if (content && !submittedToolCallIds.has(tc.id)) {
      filledEntries.push({
        toolCallId: tc.id,
        toolName: tc.name || "tool",
        content,
      });
    }
  }

  const handleSubmitSingle = (tc: ChatToolCall) => {
    const content = (draftByCallId[tc.id] ?? "").trim();
    if (!content || isStreaming) {
      return;
    }
    onSubmitToolResults([
      {
        toolCallId: tc.id,
        toolName: tc.name || "tool",
        content,
      },
    ]);
    setOpenByCallId((prev) => ({ ...prev, [tc.id]: false }));
  };

  const handleSubmitAllFilled = () => {
    if (filledEntries.length === 0 || isStreaming) {
      return;
    }
    onSubmitToolResults(filledEntries);
    setOpenByCallId((prev) => {
      const next = { ...prev };
      for (const entry of filledEntries) {
        next[entry.toolCallId] = false;
      }
      return next;
    });
  };

  return (
    <div className="mt-3 space-y-2">
      {toolCalls.map((toolCall) => {
        const isSubmitted = submittedToolCallIds.has(toolCall.id);
        const isOpen = Boolean(openByCallId[toolCall.id]);
        const draftValue = draftByCallId[toolCall.id] ?? "";
        const inputId = `${turnId}-tool-result-${toolCall.id}`;

        return (
          <div
            key={toolCall.id}
            className="rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-2.5"
          >
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-[var(--fg-primary)]">
                <Wrench className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{toolCall.name || "tool_use"}</span>
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                {isSubmitted ? <Badge variant="solid">Result Sent</Badge> : null}
                <Badge variant="muted">{toolCall.id}</Badge>
              </div>
            </div>

            <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-[var(--fg-secondary)]">
              {formatToolArgs(toolCall.argumentsJson)}
            </pre>

            {!isLiveTurn ? (
              <div className="mt-2 border-t border-[var(--border-subtle)] pt-2">
                <button
                  type="button"
                  disabled={isStreaming}
                  onClick={() =>
                    setOpenByCallId((prev) => ({
                      ...prev,
                      [toolCall.id]: !prev[toolCall.id],
                    }))
                  }
                  aria-expanded={isOpen}
                  className="inline-flex items-center gap-1.5 font-mono text-[11px] font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-strong)] disabled:opacity-45 cursor-pointer"
                >
                  {isOpen ? (
                    <ChevronDown className="h-3 w-3 shrink-0" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="h-3 w-3 shrink-0" aria-hidden="true" />
                  )}
                  <span>
                    {isSubmitted ? "Send Another Tool Result" : "Fill Tool Result & Return"}
                  </span>
                </button>

                {isOpen ? (
                  <div className="mt-2 space-y-2">
                    <Label htmlFor={inputId} className="font-mono text-[11px]">
                      {`Tool Result for ${toolCall.name || "tool"} (${toolCall.id})`}
                    </Label>
                    <Textarea
                      id={inputId}
                      rows={3}
                      disabled={isStreaming}
                      value={draftValue}
                      onChange={(e) =>
                        setDraftByCallId((prev) => ({
                          ...prev,
                          [toolCall.id]: e.target.value,
                        }))
                      }
                      placeholder='{"result":"ok"}'
                      className="font-mono text-xs"
                    />
                    <div className="flex items-center justify-end gap-2">
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={isStreaming}
                        onClick={() =>
                          setOpenByCallId((prev) => ({
                            ...prev,
                            [toolCall.id]: false,
                          }))
                        }
                      >
                        Cancel
                      </Button>
                      <Button
                        variant="primary"
                        size="sm"
                        disabled={isStreaming || !draftValue.trim()}
                        onClick={() => handleSubmitSingle(toolCall)}
                        leftIcon={<Send className="h-3 w-3" aria-hidden="true" />}
                      >
                        Send Tool Result
                      </Button>
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        );
      })}

      {!isLiveTurn && filledEntries.length > 1 ? (
        <div className="flex justify-end pt-1">
          <Button
            variant="primary"
            size="sm"
            disabled={isStreaming}
            onClick={handleSubmitAllFilled}
            leftIcon={<Send className="h-3 w-3" aria-hidden="true" />}
          >
            {`Submit All Tool Results (${filledEntries.length})`}
          </Button>
        </div>
      ) : null}
    </div>
  );
}
