import type { ChatCompletionRequest, PrismSchemas } from "@prism-infer/sdk";

type AnthropicContentBlockIn = PrismSchemas["AnthropicContentBlockIn"];
type AnthropicMessageIn = PrismSchemas["AnthropicMessageIn"];
type AnthropicMessagesRequest = PrismSchemas["AnthropicMessagesRequest"];
type AnthropicToolDef = PrismSchemas["AnthropicToolDef"];

import type {
  ChatApiMode,
  ChatAttachment,
  ChatParams,
  ChatToolCall,
  ChatTurn,
  ParsedChatChunk,
  ParsedSseUsage,
  ToolCallDelta,
} from "./types.ts";

export interface BuildChatPayloadInput {
  modelId: string;
  history: readonly ChatTurn[];
  userText: string;
  attachments: readonly Pick<ChatAttachment, "kind" | "dataUrl" | "audioFormat" | "base64Data">[];
  params: ChatParams;
}

export type OpenAiChatRequestBuildResult =
  | { ok: true; payload: ChatCompletionRequest }
  | { ok: false; error: string };

export type AnthropicMessagesBuildResult =
  | { ok: true; payload: AnthropicMessagesRequest }
  | { ok: false; error: string };

export type ToolsValidationResult =
  | { ok: true; openAiTools: unknown[]; anthropicTools: AnthropicToolDef[] }
  | { ok: false; error: string };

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

/** Detect whether a dropped/selected file is a supported image or `.wav`/`.mp3` audio attachment. */
export function detectAttachmentSpec(
  fileName: string,
  mimeType: string,
): { kind: "image" } | { kind: "audio"; format: "wav" | "mp3" } | null {
  const normalizedMime = mimeType.trim().toLowerCase();
  const normalizedName = fileName.trim().toLowerCase();

  if (normalizedMime.startsWith("image/")) {
    return { kind: "image" };
  }
  if (
    normalizedMime === "audio/wav" ||
    normalizedMime === "audio/x-wav" ||
    normalizedMime === "audio/wave" ||
    normalizedName.endsWith(".wav")
  ) {
    return { kind: "audio", format: "wav" };
  }
  if (
    normalizedMime === "audio/mpeg" ||
    normalizedMime === "audio/mp3" ||
    normalizedName.endsWith(".mp3")
  ) {
    return { kind: "audio", format: "mp3" };
  }
  return null;
}

/** Split a `data:<mime>;base64,<payload>` URI into media type and raw base64 data. */
export function extractBase64FromDataUrl(dataUrl: string): { mimeType: string; data: string } {
  if (!dataUrl.startsWith("data:")) {
    return { mimeType: "", data: dataUrl };
  }
  const commaIdx = dataUrl.indexOf(",");
  if (commaIdx === -1) {
    return { mimeType: "", data: "" };
  }
  const header = dataUrl.slice(5, commaIdx);
  const semiIdx = header.indexOf(";");
  const mimeType = (semiIdx === -1 ? header : header.slice(0, semiIdx)).trim();
  const data = dataUrl.slice(commaIdx + 1);
  return { mimeType, data };
}

function toAnthropicToolDef(item: Record<string, unknown>): AnthropicToolDef | null {
  const directName = readOptionalString(item, "name")?.trim();
  if (directName) {
    const desc = readOptionalString(item, "description") ?? null;
    const inputSchema = item.input_schema ?? item.parameters ?? { type: "object", properties: {} };
    return {
      name: directName,
      description: desc,
      input_schema: inputSchema,
    };
  }
  if (item.type === "function" && isRecord(item.function)) {
    const fnName = readOptionalString(item.function, "name")?.trim();
    if (!fnName) {
      return null;
    }
    const desc = readOptionalString(item.function, "description") ?? null;
    const inputSchema = item.function.parameters ??
      item.function.input_schema ?? { type: "object", properties: {} };
    return {
      name: fnName,
      description: desc,
      input_schema: inputSchema,
    };
  }
  return null;
}

/** Validate and parse a `Tools (JSON array)` editor string into OpenAI & Anthropic tool defs. */
export function validateAndParseToolsJson(
  rawText: string,
  apiMode: ChatApiMode = "openai",
): ToolsValidationResult {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return { ok: true, openAiTools: [], anthropicTools: [] };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    return { ok: false, error: `Invalid Tools JSON: ${detail}` };
  }
  if (!Array.isArray(parsed)) {
    return { ok: false, error: "Tools definition must be a JSON array." };
  }

  const openAiTools: unknown[] = [];
  const anthropicTools: AnthropicToolDef[] = [];

  for (let i = 0; i < parsed.length; i += 1) {
    const entry = parsed[i];
    if (!isRecord(entry)) {
      return { ok: false, error: `Tool entry #${i + 1} must be a JSON object.` };
    }
    const anthropicTool = toAnthropicToolDef(entry);
    if (!anthropicTool) {
      return {
        ok: false,
        error:
          apiMode === "anthropic"
            ? `Tool entry #${i + 1} requires a non-empty 'name' field.`
            : `Tool entry #${i + 1} must define 'function.name' or 'name'.`,
      };
    }
    openAiTools.push(entry);
    anthropicTools.push(anthropicTool);
  }

  return { ok: true, openAiTools, anthropicTools };
}

type OpenAiContentPart = NonNullable<
  Exclude<ChatCompletionRequest["messages"][number]["content"], string | null>
>[number];

function buildOpenAiUserParts(
  text: string,
  attachments: readonly Pick<ChatAttachment, "kind" | "dataUrl" | "audioFormat" | "base64Data">[],
): string | OpenAiContentPart[] {
  if (attachments.length === 0) {
    return text;
  }
  const parts: OpenAiContentPart[] = [];
  if (text.trim()) {
    parts.push({ type: "text", text });
  }
  for (const att of attachments) {
    if (att.kind === "audio") {
      const data = att.base64Data ?? extractBase64FromDataUrl(att.dataUrl).data;
      parts.push({
        type: "input_audio",
        input_audio: {
          data,
          format: att.audioFormat ?? "wav",
        },
      });
    } else {
      parts.push({
        type: "image_url",
        image_url: { url: att.dataUrl },
      });
    }
  }
  return parts;
}

/** Build a strongly typed OpenAI `/v1/chat/completions` payload from UI turns & parameters. */
export function buildOpenAiChatPayload(input: BuildChatPayloadInput): OpenAiChatRequestBuildResult {
  const messages: ChatCompletionRequest["messages"] = [];
  const systemText = input.params.systemPrompt.trim();
  if (systemText) {
    messages.push({ role: "system", content: systemText });
  }

  for (const turn of input.history) {
    if (turn.role === "user") {
      messages.push({
        role: "user",
        content: buildOpenAiUserParts(turn.text, turn.attachments),
      });
    } else if (turn.text) {
      messages.push({ role: "assistant", content: turn.text });
    }
  }

  messages.push({
    role: "user",
    content: buildOpenAiUserParts(input.userText, input.attachments),
  });

  let responseFormat: ChatCompletionRequest["response_format"] = null;
  if (input.params.structuredOutputEnabled) {
    try {
      const parsedSchema: unknown = JSON.parse(input.params.jsonSchemaText);
      responseFormat = {
        type: "json_schema",
        json_schema: {
          name: "studio_response",
          strict: true,
          schema: parsedSchema,
        },
      };
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      return { ok: false, error: `Invalid JSON Schema: ${detail}` };
    }
  }

  let tools: unknown[] | undefined;
  if (input.params.toolsEnabled) {
    const validatedTools = validateAndParseToolsJson(input.params.toolsJsonText, "openai");
    if (!validatedTools.ok) {
      return { ok: false, error: validatedTools.error };
    }
    if (validatedTools.openAiTools.length > 0) {
      tools = validatedTools.openAiTools;
    }
  }

  return {
    ok: true,
    payload: {
      model: input.modelId,
      messages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: input.params.temperature,
      top_p: input.params.topP,
      top_k: input.params.topK,
      min_p: input.params.minP,
      repetition_penalty: input.params.repetitionPenalty,
      max_tokens: input.params.maxTokens,
      enable_thinking: input.params.enableThinking,
      response_format: responseFormat,
      tools,
    },
  };
}

function buildAnthropicUserContent(
  text: string,
  attachments: readonly Pick<ChatAttachment, "kind" | "dataUrl">[],
): { ok: true; content: AnthropicMessageIn["content"] } | { ok: false; error: string } {
  if (attachments.length === 0) {
    return { ok: true, content: text };
  }
  const blocks: AnthropicContentBlockIn[] = [];
  if (text.trim()) {
    blocks.push({ type: "text", text });
  }
  for (const att of attachments) {
    if (att.kind === "audio") {
      return {
        ok: false,
        error:
          "Audio attachments (input_audio) are only supported in OpenAI /v1/chat/completions mode.",
      };
    }
    const { mimeType, data } = extractBase64FromDataUrl(att.dataUrl);
    if (att.dataUrl.startsWith("http://") || att.dataUrl.startsWith("https://")) {
      blocks.push({
        type: "image",
        source: { url: att.dataUrl },
      });
    } else {
      blocks.push({
        type: "image",
        source: {
          media_type: mimeType || "image/png",
          data,
        },
      });
    }
  }
  return { ok: true, content: blocks };
}

/** Build a strongly typed Anthropic `/v1/messages` payload from UI turns & parameters. */
export function buildAnthropicMessagesPayload(
  input: BuildChatPayloadInput,
): AnthropicMessagesBuildResult {
  const messages: AnthropicMessageIn[] = [];

  for (const turn of input.history) {
    if (turn.role === "user") {
      const built = buildAnthropicUserContent(turn.text, turn.attachments);
      if (!built.ok) {
        return built;
      }
      messages.push({ role: "user", content: built.content });
    } else if (turn.text) {
      messages.push({ role: "assistant", content: turn.text });
    }
  }

  const currentUser = buildAnthropicUserContent(input.userText, input.attachments);
  if (!currentUser.ok) {
    return currentUser;
  }
  messages.push({ role: "user", content: currentUser.content });

  let tools: AnthropicToolDef[] | undefined;
  if (input.params.toolsEnabled) {
    const validatedTools = validateAndParseToolsJson(input.params.toolsJsonText, "anthropic");
    if (!validatedTools.ok) {
      return { ok: false, error: validatedTools.error };
    }
    if (validatedTools.anthropicTools.length > 0) {
      tools = validatedTools.anthropicTools;
    }
  }

  const systemText = input.params.systemPrompt.trim();

  return {
    ok: true,
    payload: {
      model: input.modelId,
      messages,
      max_tokens: input.params.maxTokens,
      stream: true,
      system: systemText || null,
      temperature: input.params.temperature,
      top_p: input.params.topP,
      top_k: input.params.topK,
      tools,
    },
  };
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
      const inputTokens = readOptionalNumber(parsed.message.usage, "input_tokens");
      if (inputTokens !== null) {
        return {
          usage: {
            promptTokens: inputTokens,
            completionTokens: null,
            cachedTokens: null,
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
      if (outputTokens !== null) {
        usage = {
          promptTokens: null,
          completionTokens: outputTokens,
          cachedTokens: null,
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
