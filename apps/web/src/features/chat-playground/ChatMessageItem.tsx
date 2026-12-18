import { Brain, ChevronDown, ChevronRight, Pencil, Send, Volume2, Wrench, X } from "lucide-react";
import { useState } from "react";
import { Badge, Button, PendingSpinner, Textarea } from "@/shared/ui";
import { ChatMarkdown } from "./ChatMarkdown.tsx";
import { ChatToolCallsCard, type ToolResultSubmission } from "./ChatToolCallsCard.tsx";
import type { ChatTurn, TurnMetrics } from "./types.ts";

export interface ChatMessageItemProps {
  turn: ChatTurn;
  isLast: boolean;
  isStreaming: boolean;
  isAborting: boolean;
  isEditing: boolean;
  editDraft: string;
  submittedToolCallIds: ReadonlySet<string>;
  onStartEdit: () => void;
  onChangeEditDraft: (next: string) => void;
  onCancelEdit: () => void;
  onConfirmEdit: () => void;
  onStopStreaming: () => void;
  onSubmitToolResults: (results: readonly ToolResultSubmission[]) => void;
}

function ReasoningAccordion({ reasoning, isLive }: { reasoning: string; isLive: boolean }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="mb-3 rounded-[var(--radius-sm)] border border-dashed border-[var(--border-default)] bg-[var(--surface-subtle)]">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-xs font-mono text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-strong)] cursor-pointer"
      >
        <span className="inline-flex items-center gap-1.5">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
          <Brain className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="uppercase tracking-wider">Thinking Process</span>
          {isLive ? (
            <Badge variant="dashed" dot="ring">
              Streaming
            </Badge>
          ) : null}
        </span>
        <span className="text-[11px] text-[var(--fg-muted)] tabular-nums">
          {reasoning.length} chars
        </span>
      </button>
      {expanded ? (
        <div className="border-t border-[var(--border-subtle)] px-3 py-2 font-mono text-xs leading-relaxed text-[var(--fg-secondary)] whitespace-pre-wrap break-words">
          {reasoning}
        </div>
      ) : null}
    </div>
  );
}

function TurnMetricsStrip({ metrics, stopped }: { metrics: TurnMetrics; stopped?: boolean }) {
  const cacheHitPct =
    metrics.cachedTokens !== null && metrics.promptTokens !== null && metrics.promptTokens > 0
      ? Math.round((metrics.cachedTokens / metrics.promptTokens) * 100)
      : null;

  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border-subtle)] pt-2 font-mono text-[11px] text-[var(--fg-muted)] tabular-nums">
      <span>
        TTFT{" "}
        <strong className="font-semibold text-[var(--fg-primary)]">
          {metrics.ttftMs !== null ? `${metrics.ttftMs.toFixed(0)} ms` : "--"}
        </strong>
      </span>
      <span>
        TPOT{" "}
        <strong className="font-semibold text-[var(--fg-primary)]">
          {metrics.tpotMs !== null ? `${metrics.tpotMs.toFixed(1)} ms/tok` : "--"}
        </strong>
      </span>
      <span>
        RATE{" "}
        <strong className="font-semibold text-[var(--fg-primary)]">
          {metrics.tokPerSec !== null ? `${metrics.tokPerSec.toFixed(1)} tok/s` : "--"}
        </strong>
      </span>
      <span>
        TOKENS{" "}
        <strong className="font-semibold text-[var(--fg-primary)]">
          {metrics.promptTokens ?? "--"} / {metrics.completionTokens ?? "--"}
        </strong>
      </span>
      {metrics.cachedTokens !== null ? (
        <span>
          CACHED TOKENS{" "}
          <strong className="font-semibold text-[var(--fg-primary)]">{metrics.cachedTokens}</strong>
          {cacheHitPct !== null ? (
            <span className="ml-1 text-[var(--fg-muted)]">{`(${cacheHitPct}%)`}</span>
          ) : null}
        </span>
      ) : null}
      {metrics.cacheStatus ? (
        <Badge variant={metrics.cacheStatus === "hit" ? "solid" : "outline"}>
          {`CACHE ${metrics.cacheStatus.toUpperCase()}`}
        </Badge>
      ) : null}
      {stopped ? <Badge variant="double">Aborted</Badge> : null}
    </div>
  );
}

function formatToolResultBody(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    return "";
  }
  try {
    return JSON.stringify(JSON.parse(trimmed), null, 2);
  } catch {
    return raw;
  }
}

/** Renders a single user, tool-result, or assistant turn bubble with telemetry and edit-and-resend. */
export function ChatMessageItem({
  turn,
  isLast,
  isStreaming,
  isAborting,
  isEditing,
  editDraft,
  submittedToolCallIds,
  onStartEdit,
  onChangeEditDraft,
  onCancelEdit,
  onConfirmEdit,
  onStopStreaming,
  onSubmitToolResults,
}: ChatMessageItemProps) {
  const isLiveTurn = isStreaming && isLast && turn.role === "assistant";

  if (turn.role === "user") {
    const canSubmitEdit = editDraft.trim().length > 0 || turn.attachments.length > 0;

    return (
      <article
        aria-label="User prompt"
        className="ml-auto max-w-3xl rounded-[var(--radius-md)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-4"
      >
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-secondary)]">
            User
          </span>
          <div className="flex items-center gap-1.5">
            {turn.attachments.length > 0 ? (
              <Badge variant="outline">{turn.attachments.length} attachment(s)</Badge>
            ) : null}
            {!isEditing ? (
              <Button
                variant="ghost"
                size="sm"
                disabled={isStreaming}
                onClick={onStartEdit}
                aria-label="Edit and resend user message"
                className="h-6 px-2 text-[11px]"
                leftIcon={<Pencil className="h-3 w-3" aria-hidden="true" />}
              >
                Edit
              </Button>
            ) : null}
          </div>
        </div>
        {turn.attachments.length > 0 ? (
          <div className="mb-2.5 flex flex-wrap gap-2">
            {turn.attachments.map((att) =>
              att.kind === "audio" ? (
                <div
                  key={att.id}
                  className="inline-flex items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-elevated)] px-2.5 py-1.5"
                >
                  <Volume2
                    className="h-3.5 w-3.5 shrink-0 text-[var(--fg-secondary)]"
                    aria-hidden="true"
                  />
                  <span className="max-w-[160px] truncate font-mono text-[11px] text-[var(--fg-primary)]">
                    {att.name}
                  </span>
                  <Badge variant="outline">{(att.audioFormat ?? "audio").toUpperCase()}</Badge>
                </div>
              ) : att.dataUrl ? (
                <img
                  key={att.id}
                  src={att.dataUrl}
                  alt={att.name}
                  className="h-20 w-20 rounded-[var(--radius-sm)] border border-[var(--border-default)] object-cover"
                />
              ) : (
                <Badge key={att.id} variant="muted">
                  {`${att.name} (trimmed)`}
                </Badge>
              ),
            )}
          </div>
        ) : null}

        {isEditing ? (
          <div className="space-y-2">
            <Textarea
              rows={3}
              value={editDraft}
              onChange={(e) => onChangeEditDraft(e.target.value)}
              disabled={isStreaming}
              aria-label="Edit user prompt"
              className="text-sm"
            />
            <div className="flex items-center justify-end gap-2">
              <Button
                variant="ghost"
                size="sm"
                disabled={isStreaming}
                onClick={onCancelEdit}
                leftIcon={<X className="h-3 w-3" aria-hidden="true" />}
              >
                Cancel
              </Button>
              <Button
                variant="primary"
                size="sm"
                disabled={isStreaming || !canSubmitEdit}
                onClick={onConfirmEdit}
                leftIcon={<Send className="h-3 w-3" aria-hidden="true" />}
              >
                Save &amp; Resend
              </Button>
            </div>
          </div>
        ) : (
          <p className="text-sm leading-relaxed text-[var(--fg-primary)] whitespace-pre-wrap break-words">
            {turn.text}
          </p>
        )}
      </article>
    );
  }

  if (turn.role === "tool") {
    return (
      <article
        aria-label="Tool result"
        className="ml-auto max-w-3xl rounded-[var(--radius-md)] border border-dashed border-[var(--border-default)] bg-[var(--surface-subtle)] p-3.5"
      >
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-secondary)]">
            <Wrench className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{`Tool Result · ${turn.toolName || "tool"}`}</span>
          </span>
          {turn.toolCallId ? <Badge variant="muted">{turn.toolCallId}</Badge> : null}
        </div>
        <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-[var(--fg-primary)] whitespace-pre-wrap break-words">
          {formatToolResultBody(turn.text)}
        </pre>
      </article>
    );
  }

  return (
    <article
      aria-label="Assistant response"
      className="max-w-4xl rounded-[var(--radius-md)] border border-[var(--border-default)] bg-[var(--surface-elevated)] p-4"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-primary)]">
            Assistant
          </span>
          {isLiveTurn ? (
            <Badge variant="dashed" dot="ring">
              Streaming
            </Badge>
          ) : null}
        </div>
      </div>

      {turn.reasoning ? (
        <ReasoningAccordion reasoning={turn.reasoning} isLive={isLiveTurn && !turn.text} />
      ) : null}

      {turn.text ? (
        <ChatMarkdown content={turn.text} />
      ) : !turn.toolCalls?.length && isLiveTurn ? (
        <PendingSpinner
          label={isAborting ? "Aborting stream…" : "Generating completion..."}
          detail={
            isAborting
              ? "Waiting for inference stream cancellation"
              : "Waiting for first token / stream delta"
          }
          onCancel={isAborting ? undefined : onStopStreaming}
          cancelLabel="Stop"
        />
      ) : null}

      {turn.toolCalls && turn.toolCalls.length > 0 ? (
        <ChatToolCallsCard
          turnId={turn.id}
          toolCalls={turn.toolCalls}
          submittedToolCallIds={submittedToolCallIds}
          isLatestTurn={isLast}
          isLiveTurn={isLiveTurn}
          isStreaming={isStreaming}
          onSubmitToolResults={onSubmitToolResults}
        />
      ) : null}

      {turn.error ? (
        <div
          role="alert"
          className="mt-3 rounded-[var(--radius-sm)] border border-[var(--status-error-border)] bg-[var(--status-error-bg)] px-3 py-2 text-xs text-[var(--status-error-fg)]"
        >
          {turn.error}
        </div>
      ) : null}

      {turn.metrics ? <TurnMetricsStrip metrics={turn.metrics} stopped={turn.stopped} /> : null}
    </article>
  );
}
