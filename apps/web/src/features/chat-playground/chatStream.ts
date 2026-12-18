import { buildPrismHeaders } from "@prism-infer/sdk";
import { type PlatformTransport, streamSseEvents } from "@/shared/platform";
import {
  mergeToolCallDeltas,
  parseAnthropicStreamEvent,
  parseOpenAiStreamChunk,
} from "./chatProtocol.ts";
import {
  type ChatApiMode,
  type ChatToolCall,
  type ChatTurn,
  readApiErrorResponse,
} from "./types.ts";

const ANTHROPIC_VERSION_HEADER = "2023-06-01";

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

export interface StreamChatTurnParams {
  transport: PlatformTransport;
  remoteBaseUrl: string;
  apiMode: ChatApiMode;
  payload: unknown;
  cacheSalt?: string;
  noDiskCache?: boolean;
  signal: AbortSignal;
  onUpdate: (patch: Partial<ChatTurn>) => void;
}

/** Execute a streaming OpenAI or Anthropic chat request and emit incremental turn patches. */
export async function streamChatTurn({
  transport,
  remoteBaseUrl,
  apiMode,
  payload,
  cacheSalt,
  noDiskCache,
  signal,
  onUpdate,
}: StreamChatTurnParams): Promise<void> {
  const startedAt = performance.now();
  let firstTokenAt: number | null = null;
  let deltaChunkCount = 0;
  let accumulatedText = "";
  let accumulatedReasoning = "";
  let accumulatedToolCalls: ChatToolCall[] = [];
  let promptTokens: number | null = null;
  let completionTokens: number | null = null;
  let cachedTokens: number | null = null;
  let cacheStatus: string | null = null;

  const routePath = apiMode === "anthropic" ? "/v1/messages" : "/v1/chat/completions";

  try {
    const chatUrl =
      transport.kind === "browser" && remoteBaseUrl
        ? `${remoteBaseUrl.replace(/\/+$/, "")}${routePath}`
        : routePath;
    const prismHeaders = buildPrismHeaders({
      cacheSalt,
      noDiskCache,
      anthropicVersion: apiMode === "anthropic" ? ANTHROPIC_VERSION_HEADER : undefined,
    });
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
      ...prismHeaders,
    };

    const chatRequest = new Request(chatUrl, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal,
    });
    const response = await transport.fetch(chatRequest);

    if (!response.ok) {
      const apiErr = await readApiErrorResponse(response);
      const prefix = apiErr.status === 401 || apiErr.status === 403 ? "[Unauthorized] " : "";
      onUpdate({
        error: `${prefix}${apiErr.code ? `${apiErr.code}: ` : ""}${apiErr.message}`,
      });
      return;
    }

    cacheStatus = response.headers.get("x-prism-cache-status");

    await streamSseEvents(
      response,
      (rawData, eventName) => {
        const chunk =
          apiMode === "anthropic"
            ? parseAnthropicStreamEvent(rawData, eventName)
            : parseOpenAiStreamChunk(rawData);
        if (!chunk) {
          return;
        }
        if (chunk.error) {
          onUpdate({ error: chunk.error });
          return;
        }
        if (chunk.reasoningDelta || chunk.contentDelta || chunk.toolCallDeltas?.length) {
          if (firstTokenAt === null) {
            firstTokenAt = performance.now();
          }
          deltaChunkCount += 1;
        }
        if (chunk.reasoningDelta) {
          accumulatedReasoning += chunk.reasoningDelta;
        }
        if (chunk.contentDelta) {
          accumulatedText += chunk.contentDelta;
        }
        if (chunk.toolCallDeltas?.length) {
          accumulatedToolCalls = mergeToolCallDeltas(accumulatedToolCalls, chunk.toolCallDeltas);
        }
        if (chunk.usage) {
          if (chunk.usage.promptTokens !== null) {
            promptTokens = chunk.usage.promptTokens;
          }
          if (chunk.usage.completionTokens !== null) {
            completionTokens = chunk.usage.completionTokens;
          }
          if (chunk.usage.cachedTokens !== null) {
            cachedTokens = chunk.usage.cachedTokens;
          }
        }
        onUpdate({
          text: accumulatedText,
          reasoning: accumulatedReasoning,
          toolCalls: accumulatedToolCalls.length > 0 ? accumulatedToolCalls : undefined,
        });
      },
      signal,
    );

    const endedAt = performance.now();
    const elapsedMs = Math.max(1, endedAt - startedAt);
    const ttftMs = firstTokenAt !== null ? Math.max(0, firstTokenAt - startedAt) : null;
    const effectiveCompletion = completionTokens ?? (deltaChunkCount > 0 ? deltaChunkCount : null);
    const decodeMs = firstTokenAt !== null ? Math.max(1, endedAt - firstTokenAt) : elapsedMs;
    const tpotMs =
      effectiveCompletion !== null && effectiveCompletion > 1
        ? decodeMs / (effectiveCompletion - 1)
        : null;
    const tokPerSec =
      effectiveCompletion !== null && effectiveCompletion > 0
        ? (effectiveCompletion / elapsedMs) * 1000
        : null;

    onUpdate({
      text: accumulatedText,
      reasoning: accumulatedReasoning,
      toolCalls: accumulatedToolCalls.length > 0 ? accumulatedToolCalls : undefined,
      metrics: {
        ttftMs,
        tpotMs,
        tokPerSec,
        promptTokens,
        completionTokens: effectiveCompletion,
        cachedTokens,
        elapsedMs,
        cacheStatus,
      },
    });
  } catch (err) {
    const endedAt = performance.now();
    const elapsedMs = Math.max(1, endedAt - startedAt);
    const ttftMs = firstTokenAt !== null ? Math.max(0, firstTokenAt - startedAt) : null;
    const aborted = isAbortError(err) || signal.aborted;

    onUpdate({
      text: accumulatedText,
      reasoning: accumulatedReasoning,
      toolCalls: accumulatedToolCalls.length > 0 ? accumulatedToolCalls : undefined,
      stopped: aborted,
      error: aborted ? undefined : err instanceof Error ? err.message : String(err),
      metrics:
        deltaChunkCount > 0
          ? {
              ttftMs,
              tpotMs: null,
              tokPerSec: (deltaChunkCount / elapsedMs) * 1000,
              promptTokens,
              completionTokens: completionTokens ?? deltaChunkCount,
              cachedTokens,
              elapsedMs,
              cacheStatus,
            }
          : undefined,
    });
  }
}
