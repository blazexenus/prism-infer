import { buildPrismHeaders, type PrismSchemas } from "@prism-infer/sdk";
import { streamSseEvents } from "../../shared/platform/sse.ts";
import type { PlatformTransport } from "../../shared/platform/types.ts";
import {
  type BuildChatPayloadInput,
  buildAnthropicMessagesPayload,
  buildOpenAiChatPayload,
  mergeToolCallDeltas,
  validateAndParseToolsJson,
} from "./chatProtocol.ts";
import {
  type ChatToolCall,
  type ChatTurn,
  type ParsedChatChunk,
  readApiErrorResponse,
} from "./types.ts";

export type ChatEndpointMode = "chat_completions" | "responses" | "anthropic";

export type ToolChoiceSelection = "auto" | "none" | "required" | `fn:${string}`;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readOptionalNumber(record: Record<string, unknown>, key: string): number | null {
  const val = record[key];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function readOptionalString(record: Record<string, unknown>, key: string): string | undefined {
  const val = record[key];
  return typeof val === "string" ? val : undefined;
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

/** Extract deduplicated tool function names from the `Tools (JSON array)` editor text. */
export function extractAvailableToolNames(
  toolsJsonText: string,
  endpoint: ChatEndpointMode,
): string[] {
  const validated = validateAndParseToolsJson(
    toolsJsonText,
    endpoint === "anthropic" ? "anthropic" : "openai",
  );
  if (!validated.ok) {
    return [];
  }
  const seen = new Set<string>();
  const names: string[] = [];
  for (const tool of validated.anthropicTools) {
    if (!seen.has(tool.name)) {
      seen.add(tool.name);
      names.push(tool.name);
    }
  }
  return names;
}

/** Normalize the active `tool_choice` selection against currently defined tool names. */
export function normalizeToolChoiceSelection(
  selection: ToolChoiceSelection,
  availableToolNames: readonly string[],
): ToolChoiceSelection {
  if (selection.startsWith("fn:")) {
    const targetName = selection.slice(3);
    return availableToolNames.includes(targetName) ? selection : "auto";
  }
  return selection;
}

/** Serialize UI `tool_choice` selection to the exact wire shape expected by each endpoint. */
export function resolveToolChoiceWireValue(
  selection: ToolChoiceSelection,
  endpoint: ChatEndpointMode,
): unknown {
  if (selection === "auto") {
    return endpoint === "anthropic" ? { type: "auto" } : "auto";
  }
  if (selection === "none") {
    return endpoint === "anthropic" ? { type: "none" } : "none";
  }
  if (selection === "required") {
    return endpoint === "anthropic" ? { type: "any" } : "required";
  }
  const name = selection.slice(3);
  if (endpoint === "anthropic") {
    return { type: "tool", name };
  }
  if (endpoint === "responses") {
    return { type: "function", name };
  }
  return { type: "function", function: { name } };
}

/** Attach `tool_choice` (and guard OpenAI `response_format` conflicts) onto an outgoing payload. */
export function attachToolChoiceToPayload<T extends object>(
  payload: T,
  options: {
    toolsEnabled: boolean;
    structuredOutputEnabled: boolean;
    endpoint: ChatEndpointMode;
    toolChoice: ToolChoiceSelection;
  },
): { ok: true; payload: T & { tool_choice?: unknown } } | { ok: false; error: string } {
  if (!options.toolsEnabled) {
    return { ok: true, payload };
  }
  const isForced = options.toolChoice === "required" || options.toolChoice.startsWith("fn:");
  if (isForced && options.structuredOutputEnabled && options.endpoint !== "anthropic") {
    return {
      ok: false,
      error:
        "Disable JSON Schema Output when tool_choice is set to required or a specific function.",
    };
  }
  return {
    ok: true,
    payload: {
      ...payload,
      tool_choice: resolveToolChoiceWireValue(options.toolChoice, options.endpoint),
    },
  };
}

/** Build a strongly typed `/v1/responses` request payload from UI turns & parameters. */
export function buildResponsesApiPayload(
  input: BuildChatPayloadInput,
  toolChoice: ToolChoiceSelection,
):
  | { ok: true; payload: PrismSchemas["ResponsesApiRequest"] & { tool_choice?: unknown } }
  | { ok: false; error: string } {
  const openAiBuilt = buildOpenAiChatPayload(input);
  if (!openAiBuilt.ok) {
    return openAiBuilt;
  }

  const inputMessages = openAiBuilt.payload.messages.filter((msg) => msg.role !== "system");
  const systemText = input.params.systemPrompt.trim();

  const basePayload: PrismSchemas["ResponsesApiRequest"] = {
    model: openAiBuilt.payload.model,
    input: inputMessages,
    instructions: systemText || null,
    stream: true,
    max_output_tokens: openAiBuilt.payload.max_tokens ?? null,
    temperature: openAiBuilt.payload.temperature ?? null,
    top_p: openAiBuilt.payload.top_p ?? null,
    top_k: openAiBuilt.payload.top_k ?? null,
    min_p: openAiBuilt.payload.min_p ?? null,
    repetition_penalty: openAiBuilt.payload.repetition_penalty ?? null,
    reasoning: { effort: input.params.enableThinking ? "medium" : "none" },
    text: openAiBuilt.payload.response_format
      ? { format: openAiBuilt.payload.response_format }
      : null,
    tools: openAiBuilt.payload.tools,
  };

  return attachToolChoiceToPayload(basePayload, {
    toolsEnabled: input.params.toolsEnabled,
    structuredOutputEnabled: input.params.structuredOutputEnabled,
    endpoint: "responses",
    toolChoice,
  });
}

/** Build the wire payload for any active endpoint (`chat_completions`, `responses`, `anthropic`). */
export function buildEndpointPayload(
  input: BuildChatPayloadInput,
  endpoint: ChatEndpointMode,
  toolChoice: ToolChoiceSelection,
): { ok: true; payload: unknown } | { ok: false; error: string } {
  if (endpoint === "responses") {
    return buildResponsesApiPayload(input, toolChoice);
  }
  const baseBuilt =
    endpoint === "anthropic" ? buildAnthropicMessagesPayload(input) : buildOpenAiChatPayload(input);
  if (!baseBuilt.ok) {
    return baseBuilt;
  }
  return attachToolChoiceToPayload(baseBuilt.payload, {
    toolsEnabled: input.params.toolsEnabled,
    structuredOutputEnabled: input.params.structuredOutputEnabled,
    endpoint,
    toolChoice,
  });
}

/** Parse one `/v1/responses` SSE JSON event (`response.*` or `error`). */
export function parseResponsesStreamEvent(
  rawJson: string,
  eventName?: string,
  nextToolCallIndex = 0,
): ParsedChatChunk | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return null;
  }
  if (!isRecord(parsed)) {
    return null;
  }

  const eventType = readOptionalString(parsed, "type") ?? eventName;
  if (!eventType) {
    return null;
  }

  if (eventType === "error") {
    const errMsg =
      readOptionalString(parsed, "message") ??
      (isRecord(parsed.error) ? readOptionalString(parsed.error, "message") : undefined) ??
      "Responses stream error";
    return { error: errMsg };
  }

  if (eventType === "response.reasoning_summary_text.delta") {
    const delta = readOptionalString(parsed, "delta");
    return delta !== undefined ? { reasoningDelta: delta } : null;
  }

  if (eventType === "response.output_text.delta") {
    const delta = readOptionalString(parsed, "delta");
    return delta !== undefined ? { contentDelta: delta } : null;
  }

  if (eventType === "response.function_call_arguments.done") {
    const id =
      readOptionalString(parsed, "call_id") ??
      readOptionalString(parsed, "item_id") ??
      `fc_${nextToolCallIndex}`;
    const name = readOptionalString(parsed, "name") ?? "tool";
    const argumentsJson = readOptionalString(parsed, "arguments") ?? "";
    return {
      toolCallDeltas: [
        {
          index: nextToolCallIndex,
          id,
          name,
          argumentsDelta: argumentsJson,
        },
      ],
    };
  }

  if (eventType === "response.completed") {
    if (isRecord(parsed.response) && isRecord(parsed.response.usage)) {
      const usageRec = parsed.response.usage;
      const inputTokens = readOptionalNumber(usageRec, "input_tokens");
      const outputTokens = readOptionalNumber(usageRec, "output_tokens");
      const cachedTokens = isRecord(usageRec.input_tokens_details)
        ? readOptionalNumber(usageRec.input_tokens_details, "cached_tokens")
        : null;
      if (inputTokens !== null || outputTokens !== null || cachedTokens !== null) {
        return {
          usage: {
            promptTokens: inputTokens,
            completionTokens: outputTokens,
            cachedTokens,
          },
          isMessageStop: true,
        };
      }
    }
    return { isMessageStop: true };
  }

  return null;
}

export interface StreamResponsesTurnParams {
  transport: PlatformTransport;
  remoteBaseUrl: string;
  payload: unknown;
  cacheSalt?: string;
  noDiskCache?: boolean;
  signal: AbortSignal;
  onUpdate: (patch: Partial<ChatTurn>) => void;
}

/** Execute a streaming `POST /v1/responses` request and emit incremental turn patches. */
export async function streamResponsesTurn({
  transport,
  remoteBaseUrl,
  payload,
  cacheSalt,
  noDiskCache,
  signal,
  onUpdate,
}: StreamResponsesTurnParams): Promise<void> {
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

  const routePath = "/v1/responses";

  try {
    const targetUrl =
      transport.kind === "browser" && remoteBaseUrl
        ? `${remoteBaseUrl.replace(/\/+$/, "")}${routePath}`
        : routePath;
    const prismHeaders = buildPrismHeaders({ cacheSalt, noDiskCache });
    const response = await transport.fetch(
      new Request(targetUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          ...prismHeaders,
        },
        body: JSON.stringify(payload),
        signal,
      }),
    );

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
        const chunk = parseResponsesStreamEvent(rawData, eventName, accumulatedToolCalls.length);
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
