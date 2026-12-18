import { SquareTerminal } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { EmptyState } from "@/shared/ui";
import { ChatMessageItem } from "./ChatMessageItem.tsx";
import type { ToolResultSubmission } from "./ChatToolCallsCard.tsx";
import type { ChatTurn } from "./types.ts";

export interface ChatMessageListProps {
  turns: readonly ChatTurn[];
  isStreaming: boolean;
  isAborting?: boolean;
  selectedModel: string;
  onSelectStarterPrompt: (prompt: string) => void;
  onStopStreaming: () => void;
  onEditAndResend: (turnId: string, nextText: string) => void;
  onSubmitToolResults: (results: readonly ToolResultSubmission[]) => void;
}

const STARTER_PROMPTS = [
  "Summarize the key trade-offs between KV-cache FP8 quantization and full FP16.",
  "Write a concise Rust function that computes cosine similarity over two f32 slices.",
  "Explain PagedAttention and Prefix Radix Caching in 4 bullet points.",
];

const EMPTY_TOOL_CALL_IDS: ReadonlySet<string> = new Set();

function collectSubmittedToolCallIds(
  turns: readonly ChatTurn[],
  assistantIdx: number,
): Set<string> {
  const ids = new Set<string>();
  for (let i = assistantIdx + 1; i < turns.length; i += 1) {
    const t = turns[i];
    if (!t) {
      continue;
    }
    if (t.role === "assistant" && t.toolCalls && t.toolCalls.length > 0) {
      break;
    }
    if (t.role === "tool" && t.toolCallId) {
      ids.add(t.toolCallId);
    }
  }
  return ids;
}

const NEAR_BOTTOM_THRESHOLD_PX = 48;

/** Persistent streaming conversation view with edit-and-resend, tool result loop, and telemetry. */
export function ChatMessageList({
  turns,
  isStreaming,
  isAborting = false,
  selectedModel,
  onSelectStarterPrompt,
  onStopStreaming,
  onEditAndResend,
  onSubmitToolResults,
}: ChatMessageListProps) {
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const autoScrollRef = useRef(true);
  const lastScrollTopRef = useRef(0);
  const prevTurnCountRef = useRef(turns.length);
  const [editingTurnId, setEditingTurnId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");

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
            title="Persistent Inference & Tool Testbench"
            description={`Sessions, parameters, and turns persist in browser localStorage across reloads. Server-side prefix and disk caching for "${selectedModel || "--"}" follow X-Prism-Cache-Salt and X-Prism-No-Disk-Cache headers.`}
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
      {turns.map((turn, idx) => (
        <ChatMessageItem
          key={turn.id}
          turn={turn}
          isLast={idx === turns.length - 1}
          isStreaming={isStreaming}
          isAborting={isAborting}
          isEditing={editingTurnId === turn.id}
          editDraft={editDraft}
          submittedToolCallIds={
            turn.role === "assistant" && turn.toolCalls?.length
              ? collectSubmittedToolCallIds(turns, idx)
              : EMPTY_TOOL_CALL_IDS
          }
          onStartEdit={() => {
            setEditingTurnId(turn.id);
            setEditDraft(turn.text);
          }}
          onChangeEditDraft={setEditDraft}
          onCancelEdit={() => setEditingTurnId(null)}
          onConfirmEdit={() => {
            setEditingTurnId(null);
            onEditAndResend(turn.id, editDraft);
          }}
          onStopStreaming={onStopStreaming}
          onSubmitToolResults={onSubmitToolResults}
        />
      ))}
    </div>
  );
}
