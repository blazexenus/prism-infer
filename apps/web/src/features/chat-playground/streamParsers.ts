import type { ChatToolCall, ParsedChatChunk, ParsedSseUsage, ToolCallDelta } from "./types.ts";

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

/** Parse one OpenAI-compatible SSE `data:` JSON payload into a normalized stream chunk. */
export function parseOpenAiStreamChunk(rawJson: string): ParsedChatChunk | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return null;
  }
  if (!isRecord(parsed)) {
    return null;
  }

  if (isRecord(parsed.error)) {
    const errMsg = readOptionalString(parsed.error, "message") ?? "Stream error from engine";
    return { error: errMsg };
  }

  let contentDelta: string | undefined;
  let reasoningDelta: string | undefined;
  let finishReason: string | undefined;
  const toolCallDeltas: ToolCallDelta[] = [];

  if (Array.isArray(parsed.choices) && parsed.choices.length > 0 && isRecord(parsed.choices[0])) {
    const choice = parsed.choices[0];
    finishReason = readOptionalString(choice, "finish_reason");
    if (isRecord(choice.delta)) {
      contentDelta = readOptionalString(choice.delta, "content");
      reasoningDelta = readOptionalString(choice.delta, "reasoning_content");
      if (Array.isArray(choice.delta.tool_calls)) {
        for (const rawTc of choice.delta.tool_calls) {
          if (!isRecord(rawTc)) {
            continue;
          }
          const index = readOptionalNumber(rawTc, "index") ?? 0;
          const id = readOptionalString(rawTc, "id");
          let name: string | undefined;
          let argumentsDelta: string | undefined;
          if (isRecord(rawTc.function)) {
            name = readOptionalString(rawTc.function, "name");
            argumentsDelta = readOptionalString(rawTc.function, "arguments");
          }
          toolCallDeltas.push({ index, id, name, argumentsDelta });
        }
      }
    }
  }

  let usage: ParsedSseUsage | undefined;
  if (isRecord(parsed.usage)) {
    const promptTokens = readOptionalNumber(parsed.usage, "prompt_tokens");
    const completionTokens = readOptionalNumber(parsed.usage, "completion_tokens");
    if (promptTokens !== null || completionTokens !== null) {
      let cachedTokens: number | null = null;
      if (isRecord(parsed.usage.prompt_tokens_details)) {
        cachedTokens = readOptionalNumber(parsed.usage.prompt_tokens_details, "cached_tokens");
      }
      usage = {
        promptTokens,
        completionTokens,
        cachedTokens,
      };
    }
  }

  return {
    contentDelta,
    reasoningDelta,
    toolCallDeltas: toolCallDeltas.length > 0 ? toolCallDeltas : undefined,
    finishReason,
    usage,
  };
}

/** Parse one Anthropic `/v1/messages` SSE JSON event (`message_start`, `content_block_*`, `message_delta`, `message_stop`). */
export function parseAnthropicStreamEvent(
  rawJson: string,
  eventName?: string,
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
    const errMsg = isRecord(parsed.error)
      ? (readOptionalString(parsed.error, "message") ?? "Anthropic stream error")
      : "Anthropic stream error";
    return { error: errMsg };
  }

  if (eventType === "message_start") {
    if (isRecord(parsed.message) && isRecord(parsed.message.usage)) {
      const usageRec = parsed.message.usage;
      const inputTokens = readOptionalNumber(usageRec, "input_tokens");
      const cacheCreation = readOptionalNumber(usageRec, "cache_creation_input_tokens");
      const cacheRead = readOptionalNumber(usageRec, "cache_read_input_tokens");
      const totalInput =
        inputTokens !== null
          ? inputTokens + (cacheCreation ?? 0) + (cacheRead ?? 0)
          : cacheRead !== null || cacheCreation !== null
            ? (cacheCreation ?? 0) + (cacheRead ?? 0)
            : null;
      if (totalInput !== null || cacheRead !== null) {
        return {
          usage: {
            promptTokens: totalInput,
            completionTokens: null,
            cachedTokens: cacheRead,
          },
        };
      }
    }
    return null;
  }

  if (eventType === "content_block_start") {
    const index = readOptionalNumber(parsed, "index") ?? 0;
    if (!isRecord(parsed.content_block)) {
      return null;
    }
    const blockType = readOptionalString(parsed.content_block, "type");
    if (blockType === "tool_use") {
      const id = readOptionalString(parsed.content_block, "id") ?? `toolu_${index}`;
      const name = readOptionalString(parsed.content_block, "name") ?? "tool";
      const rawInput = parsed.content_block.input;
      const initialArgs =
        isRecord(rawInput) && Object.keys(rawInput).length > 0
          ? JSON.stringify(rawInput)
          : undefined;
      return {
        toolCallDeltas: [{ index, id, name, argumentsDelta: initialArgs }],
      };
    }
    if (blockType === "thinking") {
      const thinking = readOptionalString(parsed.content_block, "thinking");
      return thinking ? { reasoningDelta: thinking } : null;
    }
    if (blockType === "text") {
      const text = readOptionalString(parsed.content_block, "text");
      return text ? { contentDelta: text } : null;
    }
    return null;
  }

  if (eventType === "content_block_delta") {
    const index = readOptionalNumber(parsed, "index") ?? 0;
    if (!isRecord(parsed.delta)) {
      return null;
    }
    const deltaType = readOptionalString(parsed.delta, "type");
    if (deltaType === "text_delta") {
      const text = readOptionalString(parsed.delta, "text");
      return text !== undefined ? { contentDelta: text } : null;
    }
    if (deltaType === "thinking_delta") {
      const thinking = readOptionalString(parsed.delta, "thinking");
      return thinking !== undefined ? { reasoningDelta: thinking } : null;
    }
    if (deltaType === "input_json_delta") {
      const partialJson = readOptionalString(parsed.delta, "partial_json");
      return partialJson !== undefined
        ? { toolCallDeltas: [{ index, argumentsDelta: partialJson }] }
        : null;
    }
    return null;
  }

  if (eventType === "message_delta") {
    const finishReason = isRecord(parsed.delta)
      ? readOptionalString(parsed.delta, "stop_reason")
      : undefined;
    let usage: ParsedSseUsage | undefined;
    if (isRecord(parsed.usage)) {
      const outputTokens = readOptionalNumber(parsed.usage, "output_tokens");
      const inputTokens = readOptionalNumber(parsed.usage, "input_tokens");
      const cacheCreation = readOptionalNumber(parsed.usage, "cache_creation_input_tokens");
      const cacheRead = readOptionalNumber(parsed.usage, "cache_read_input_tokens");
      const totalInput =
        inputTokens !== null ? inputTokens + (cacheCreation ?? 0) + (cacheRead ?? 0) : null;
      if (outputTokens !== null || totalInput !== null || cacheRead !== null) {
        usage = {
          promptTokens: totalInput,
          completionTokens: outputTokens,
          cachedTokens: cacheRead,
        };
      }
    }
    return { finishReason, usage };
  }

  if (eventType === "message_stop") {
    return { isMessageStop: true };
  }

  return null;
}

/** Merge streaming `tool_calls` / `tool_use` deltas into an ordered array of tool calls. */
export function mergeToolCallDeltas(
  existing: readonly ChatToolCall[],
  deltas: readonly ToolCallDelta[],
): ChatToolCall[] {
  const next = [...existing];
  for (const delta of deltas) {
    const idx = Math.max(0, delta.index);
    const pos = next.findIndex((item) => item.index === idx);
    if (pos === -1) {
      next.push({
        index: idx,
        id: delta.id ?? `call_${idx}`,
        name: delta.name ?? "",
        argumentsJson: delta.argumentsDelta ?? "",
      });
      continue;
    }
    const current = next[pos];
    if (!current) {
      continue;
    }
    next[pos] = {
      index: idx,
      id: delta.id ?? current.id,
      name: delta.name ?? current.name,
      argumentsJson: `${current.argumentsJson}${delta.argumentsDelta ?? ""}`,
    };
  }
  return next;
}
