import { Brain, ChevronDown, ChevronRight, SquareTerminal, Volume2, Wrench } from "lucide-react";
import { type ComponentPropsWithoutRef, useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Badge, EmptyState, PendingSpinner } from "@/shared/ui";
import type { ChatTurn, TurnMetrics } from "./types.ts";

export interface ChatMessageListProps {
  turns: readonly ChatTurn[];
  isStreaming: boolean;
  isAborting?: boolean;
  selectedModel: string;
  onSelectStarterPrompt: (prompt: string) => void;
  onStopStreaming: () => void;
}

const STARTER_PROMPTS = [
  "Summarize the key trade-offs between KV-cache FP8 quantization and full FP16.",
  "Write a concise Rust function that computes cosine similarity over two f32 slices.",
  "Explain PagedAttention and Prefix Radix Caching in 4 bullet points.",
];

const MARKDOWN_COMPONENTS = {
  p(props: ComponentPropsWithoutRef<"p">) {
    return (
      <p className="mb-2.5 last:mb-0 leading-relaxed text-sm text-[var(--fg-primary)]" {...props} />
    );
  },
  h1(props: ComponentPropsWithoutRef<"h1">) {
    return <h1 className="mt-4 mb-2 text-base font-semibold text-[var(--fg-primary)]" {...props} />;
  },
  h2(props: ComponentPropsWithoutRef<"h2">) {
    return <h2 className="mt-3 mb-1.5 text-sm font-semibold text-[var(--fg-primary)]" {...props} />;
  },
  h3(props: ComponentPropsWithoutRef<"h3">) {
    return <h3 className="mt-2.5 mb-1 text-sm font-medium text-[var(--fg-primary)]" {...props} />;
  },
  ul(props: ComponentPropsWithoutRef<"ul">) {
    return <ul className="mb-2.5 list-disc pl-5 space-y-1 text-sm" {...props} />;
  },
  ol(props: ComponentPropsWithoutRef<"ol">) {
    return <ol className="mb-2.5 list-decimal pl-5 space-y-1 text-sm" {...props} />;
  },
  blockquote(props: ComponentPropsWithoutRef<"blockquote">) {
    return (
      <blockquote
        className="my-2 border-l-2 border-[var(--border-strong)] pl-3 text-sm text-[var(--fg-secondary)]"
        {...props}
      />
    );
  },
  pre(props: ComponentPropsWithoutRef<"pre">) {
    return (
      <pre
        className="my-2.5 overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 font-mono text-xs leading-relaxed text-[var(--fg-primary)]"
        {...props}
      />
    );
  },
  code(props: ComponentPropsWithoutRef<"code">) {
    const { className, children, ...rest } = props;
    const isBlock = Boolean(className?.includes("language-"));
    if (isBlock) {
      return (
        <code className={className} {...rest}>
          {children}
        </code>
      );
    }
    return (
      <code
        className="rounded-[var(--radius-xs)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1 py-0.5 font-mono text-xs text-[var(--fg-primary)]"
        {...rest}
      >
        {children}
      </code>
    );
  },
  table(props: ComponentPropsWithoutRef<"table">) {
    return (
      <div className="my-2.5 overflow-x-auto">
        <table className="w-full border-collapse text-xs font-mono" {...props} />
      </div>
    );
  },
  th(props: ComponentPropsWithoutRef<"th">) {
    return (
      <th
        className="border border-[var(--border-default)] bg-[var(--surface-subtle)] px-2.5 py-1.5 text-left font-semibold text-[var(--fg-primary)]"
        {...props}
      />
    );
  },
  td(props: ComponentPropsWithoutRef<"td">) {
    return (
      <td
        className="border border-[var(--border-subtle)] px-2.5 py-1.5 text-[var(--fg-secondary)]"
        {...props}
      />
    );
  },
  a(props: ComponentPropsWithoutRef<"a">) {
    return (
      <a
        className="underline underline-offset-2 text-[var(--fg-primary)] hover:opacity-75"
        target="_blank"
        rel="noreferrer"
        {...props}
      />
    );
  },
};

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
          RADIX HIT{" "}
          <strong className="font-semibold text-[var(--fg-primary)]">{metrics.cachedTokens}</strong>
        </span>
      ) : null}
      {stopped ? <Badge variant="double">Aborted</Badge> : null}
    </div>
  );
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

const NEAR_BOTTOM_THRESHOLD_PX = 48;

/** Ephemeral streaming conversation view with collapsible reasoning & tabular telemetry. */
export function ChatMessageList({
  turns,
  isStreaming,
  isAborting = false,
  selectedModel,
  onSelectStarterPrompt,
  onStopStreaming,
}: ChatMessageListProps) {
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const autoScrollRef = useRef(true);
  const lastScrollTopRef = useRef(0);
  const prevTurnCountRef = useRef(turns.length);

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) {
      return;
    }
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (
      el.scrollTop < lastScrollTopRef.current - 4 &&
      distanceFromBottom > NEAR_BOTTOM_THRESHOLD_PX
    ) {
      autoScrollRef.current = false;
    } else if (distanceFromBottom <= NEAR_BOTTOM_THRESHOLD_PX) {
      autoScrollRef.current = true;
    }
    lastScrollTopRef.current = el.scrollTop;
  };

  useEffect(() => {
    if (turns.length > prevTurnCountRef.current) {
      autoScrollRef.current = true;
    }
    prevTurnCountRef.current = turns.length;

    if (!autoScrollRef.current || turns.length === 0) {
      return;
    }
    const el = scrollContainerRef.current;
    if (!el || typeof window === "undefined") {
      return;
    }
    const prefersReducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const rafId = window.requestAnimationFrame(() => {
      el.scrollTo({
        top: el.scrollHeight,
        behavior: prefersReducedMotion ? "auto" : "smooth",
      });
    });
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [turns]);

  if (turns.length === 0) {
    return (
      <div className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
        <div className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center">
          <EmptyState
            className="w-full"
            icon={<SquareTerminal className="h-6 w-6 stroke-[1.5]" />}
            title="Ephemeral Inference Testbench"
            description={`Session state stays strictly in memory (zero disk history). Select ready model "${selectedModel || "--"}" and send a prompt to measure TTFT, TPOT, and streaming throughput.`}
          />
          <div className="mt-4 grid w-full grid-cols-1 gap-2 sm:grid-cols-3">
            {STARTER_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => onSelectStarterPrompt(prompt)}
                className="rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-elevated)] p-3 text-left text-xs leading-relaxed text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-strong)] cursor-pointer"
              >
                {prompt}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div
      ref={scrollContainerRef}
      onScroll={handleScroll}
      className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 sm:p-6"
    >
      {turns.map((turn, idx) => {
        const isLast = idx === turns.length - 1;
        const isLiveTurn = isStreaming && isLast && turn.role === "assistant";

        if (turn.role === "user") {
          return (
            <article
              key={turn.id}
              aria-label="User prompt"
              className="ml-auto max-w-3xl rounded-[var(--radius-md)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-4"
            >
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-secondary)]">
                  User
                </span>
                {turn.attachments.length > 0 ? (
                  <Badge variant="outline">{turn.attachments.length} attachment(s)</Badge>
                ) : null}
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
                        <Badge variant="outline">
                          {(att.audioFormat ?? "audio").toUpperCase()}
                        </Badge>
                      </div>
                    ) : (
                      <img
                        key={att.id}
                        src={att.dataUrl}
                        alt={att.name}
                        className="h-20 w-20 rounded-[var(--radius-sm)] border border-[var(--border-default)] object-cover"
                      />
                    ),
                  )}
                </div>
              ) : null}
              <p className="text-sm leading-relaxed text-[var(--fg-primary)] whitespace-pre-wrap break-words">
                {turn.text}
              </p>
            </article>
          );
        }

        return (
          <article
            key={turn.id}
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
              <div className="min-w-0 break-words">
                <Markdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
                  {turn.text}
                </Markdown>
              </div>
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
              <div className="mt-3 space-y-2">
                {turn.toolCalls.map((toolCall) => (
                  <div
                    key={toolCall.id}
                    className="rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-2.5"
                  >
                    <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-[var(--fg-primary)]">
                        <Wrench className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>{toolCall.name || "tool_use"}</span>
                      </span>
                      <Badge variant="muted">{toolCall.id}</Badge>
                    </div>
                    <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-[var(--fg-secondary)]">
                      {formatToolArgs(toolCall.argumentsJson)}
                    </pre>
                  </div>
                ))}
              </div>
            ) : null}

            {turn.error ? (
              <div
                role="alert"
                className="mt-3 rounded-[var(--radius-sm)] border border-[var(--status-error-border)] bg-[var(--status-error-bg)] px-3 py-2 text-xs text-[var(--status-error-fg)]"
              >
                {turn.error}
              </div>
            ) : null}

            {turn.metrics ? (
              <TurnMetricsStrip metrics={turn.metrics} stopped={turn.stopped} />
            ) : null}
          </article>
        );
      })}
    </div>
  );
}
