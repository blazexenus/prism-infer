import type { ModelTaskKind } from "@prism-infer/sdk";
import { AlertTriangle, ImagePlus, Send, Square, Volume2, X } from "lucide-react";
import { type ChangeEvent, type KeyboardEvent, useId, useRef } from "react";
import { Badge, Button, ErrorRetryBanner, Label, Textarea } from "@/shared/ui";
import { detectAttachmentSpec, extractBase64FromDataUrl } from "./chatProtocol.ts";
import { type ChatAttachment, createTurnId } from "./types.ts";

export interface ChatComposerProps {
  draft: string;
  onDraftChange: (value: string) => void;
  attachments: readonly ChatAttachment[];
  onAddAttachments: (next: readonly ChatAttachment[]) => void;
  onRemoveAttachment: (id: string) => void;
  composerError: string | null;
  onComposerError: (message: string | null) => void;
  showNonMultimodalWarning: boolean;
  activeModelTask: ModelTaskKind | null;
  isStreaming: boolean;
  isAborting: boolean;
  onSend: () => void;
  onStopStreaming: () => void;
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        resolve(reader.result);
      } else {
        reject(new Error("Failed to read attachment as data URL."));
      }
    };
    reader.onerror = () => {
      reject(reader.error ?? new Error("FileReader failed."));
    };
    reader.readAsDataURL(file);
  });
}

/** Prompt composer with IME-safe Enter handling and multimodal attachment staging. */
export function ChatComposer({
  draft,
  onDraftChange,
  attachments,
  onAddAttachments,
  onRemoveAttachment,
  composerError,
  onComposerError,
  showNonMultimodalWarning,
  activeModelTask,
  isStreaming,
  isAborting,
  onSend,
  onStopStreaming,
}: ChatComposerProps) {
  const promptInputId = useId();
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement | null>(null);

  const handleAttachFiles = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files;
    if (!files || files.length === 0) {
      return;
    }
    onComposerError(null);
    const nextAttachments: ChatAttachment[] = [];
    for (const file of Array.from(files)) {
      const spec = detectAttachmentSpec(file.name, file.type);
      if (!spec) {
        onComposerError(
          `Unsupported attachment "${file.name}". Only images and .wav / .mp3 audio files are supported.`,
        );
        continue;
      }
      try {
        const dataUrl = await readFileAsDataUrl(file);
        if (spec.kind === "audio") {
          const { data } = extractBase64FromDataUrl(dataUrl);
          nextAttachments.push({
            id: createTurnId("aud"),
            kind: "audio",
            name: file.name,
            dataUrl,
            sizeBytes: file.size,
            audioFormat: spec.format,
            base64Data: data,
          });
        } else {
          nextAttachments.push({
            id: createTurnId("img"),
            kind: "image",
            name: file.name,
            dataUrl,
            sizeBytes: file.size,
          });
        }
      } catch (err) {
        onComposerError(err instanceof Error ? err.message : String(err));
      }
    }
    if (nextAttachments.length > 0) {
      onAddAttachments(nextAttachments);
    }
    event.target.value = "";
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      onSend();
    }
  };

  return (
    <div className="shrink-0 border-t border-[var(--border-default)] bg-[var(--surface-canvas)] p-3 sm:p-4">
      {composerError ? (
        <div className="mb-3">
          <ErrorRetryBanner title="Request Rejected" message={composerError} />
        </div>
      ) : null}

      {showNonMultimodalWarning ? (
        <div
          role="status"
          className="mb-3 flex items-center gap-2 rounded-[var(--radius-sm)] border-[3px] border-double border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] px-3 py-2 text-xs text-[var(--status-warning-fg)]"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>
            Model task is &lsquo;{activeModelTask}&rsquo; &mdash; multimodal attachments may be
            rejected
          </span>
        </div>
      ) : null}

      {attachments.length > 0 ? (
        <div className="mb-3 flex flex-wrap gap-2">
          {attachments.map((att) => (
            <div
              key={att.id}
              className="flex items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-1.5"
            >
              {att.kind === "audio" ? (
                <div className="flex h-10 items-center gap-1.5 rounded-[var(--radius-xs)] border border-[var(--border-subtle)] bg-[var(--surface-elevated)] px-2">
                  <Volume2
                    className="h-3.5 w-3.5 shrink-0 text-[var(--fg-secondary)]"
                    aria-hidden="true"
                  />
                  <Badge variant="outline">{(att.audioFormat ?? "audio").toUpperCase()}</Badge>
                </div>
              ) : (
                <img
                  src={att.dataUrl}
                  alt={att.name}
                  className="h-10 w-10 rounded-[var(--radius-xs)] object-cover"
                />
              )}
              <span className="max-w-[140px] truncate font-mono text-[11px] text-[var(--fg-secondary)]">
                {att.name}
              </span>
              <button
                type="button"
                aria-label={`Remove ${att.name}`}
                onClick={() => onRemoveAttachment(att.id)}
                className="rounded-[var(--radius-xs)] p-0.5 text-[var(--fg-muted)] hover:text-[var(--fg-primary)] focus-visible:outline-2 focus-visible:outline-[var(--border-strong)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>
      ) : null}

      <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
        <div className="flex-1">
          <Label htmlFor={promptInputId} className="sr-only">
            Test Prompt
          </Label>
          <Textarea
            id={promptInputId}
            rows={3}
            value={draft}
            onChange={(e) => onDraftChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Enter prompt to test streaming SSE output (Enter to send, Shift+Enter for newline)..."
            disabled={isStreaming}
            className="resize-y"
          />
        </div>
        <div className="flex items-center justify-end gap-2">
          <input
            ref={imageInputRef}
            type="file"
            accept="image/*"
            multiple
            onChange={(e) => void handleAttachFiles(e)}
            className="hidden"
            aria-label="Attach image files"
          />
          <input
            ref={audioInputRef}
            type="file"
            accept=".wav,.mp3,audio/wav,audio/mpeg"
            multiple
            onChange={(e) => void handleAttachFiles(e)}
            className="hidden"
            aria-label="Attach audio files"
          />
          <Button
            variant="secondary"
            size="md"
            onClick={() => imageInputRef.current?.click()}
            disabled={isStreaming}
            aria-label="Attach image"
            leftIcon={<ImagePlus className="h-4 w-4" aria-hidden="true" />}
          >
            Image
          </Button>
          <Button
            variant="secondary"
            size="md"
            onClick={() => audioInputRef.current?.click()}
            disabled={isStreaming}
            aria-label="Attach audio"
            leftIcon={<Volume2 className="h-4 w-4" aria-hidden="true" />}
          >
            Audio
          </Button>
          {isStreaming ? (
            <Button
              variant="danger"
              size="md"
              disabled={isAborting}
              onClick={onStopStreaming}
              leftIcon={<Square className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              {isAborting ? "Aborting…" : "Stop"}
            </Button>
          ) : (
            <Button
              variant="primary"
              size="md"
              onClick={onSend}
              disabled={!draft.trim() && attachments.length === 0}
              leftIcon={<Send className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Send
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
