import type { ChatCompletionRequest, PrismSchemas } from "@prism-infer/sdk";

type AnthropicContentBlockIn = PrismSchemas["AnthropicContentBlockIn"];
type AnthropicMessageIn = PrismSchemas["AnthropicMessageIn"];
type AnthropicMessagesRequest = PrismSchemas["AnthropicMessagesRequest"];
type AnthropicToolDef = PrismSchemas["AnthropicToolDef"];

import type { ChatApiMode, ChatAttachment, ChatParams, ChatTurn } from "./types.ts";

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
    } else if (turn.role === "assistant") {
      const hasToolCalls = Boolean(turn.toolCalls && turn.toolCalls.length > 0);
      if (hasToolCalls || turn.text || turn.reasoning) {
        messages.push({
          role: "assistant",
          content: turn.text || "",
          ...(turn.reasoning ? { reasoning_content: turn.reasoning } : {}),
          ...(hasToolCalls && turn.toolCalls
            ? {
                tool_calls: turn.toolCalls.map((tc) => ({
                  id: tc.id,
                  type: "function",
                  function: {
                    name: tc.name,
                    arguments: tc.argumentsJson,
                  },
                })),
              }
            : {}),
        });
      }
    } else if (turn.role === "tool") {
      messages.push({
        role: "tool",
        tool_call_id: turn.toolCallId ?? "",
        ...(turn.toolName ? { name: turn.toolName } : {}),
        content: turn.text,
      });
    }
  }

  const endsWithToolTurn =
    input.history.length > 0 && input.history[input.history.length - 1]?.role === "tool";
  if (input.userText.length > 0 || input.attachments.length > 0 || !endsWithToolTurn) {
    messages.push({
      role: "user",
      content: buildOpenAiUserParts(input.userText, input.attachments),
    });
  }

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

function parseToolUseInputObject(argumentsJson: string): unknown {
  const trimmed = argumentsJson.trim();
  if (!trimmed) {
    return {};
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return isRecord(parsed) ? parsed : { value: parsed };
  } catch {
    return { raw: argumentsJson };
  }
}

function appendAnthropicUserBlocks(
  messages: AnthropicMessageIn[],
  incomingBlocks: AnthropicContentBlockIn[],
): void {
  const prev = messages[messages.length - 1];
  if (prev && prev.role === "user") {
    if (Array.isArray(prev.content)) {
      prev.content.push(...incomingBlocks);
      return;
    }
    prev.content = [{ type: "text", text: prev.content }, ...incomingBlocks];
    return;
  }
  messages.push({ role: "user", content: incomingBlocks });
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
      if (typeof built.content === "string") {
        messages.push({ role: "user", content: built.content });
      } else {
        appendAnthropicUserBlocks(messages, built.content);
      }
    } else if (turn.role === "assistant") {
      const hasToolCalls = Boolean(turn.toolCalls && turn.toolCalls.length > 0);
      if (hasToolCalls && turn.toolCalls) {
        const blocks: AnthropicContentBlockIn[] = [];
        if (turn.reasoning) {
          blocks.push({ type: "thinking", thinking: turn.reasoning });
        }
        if (turn.text) {
          blocks.push({ type: "text", text: turn.text });
        }
        for (const tc of turn.toolCalls) {
          blocks.push({
            type: "tool_use",
            id: tc.id,
            name: tc.name,
            input: parseToolUseInputObject(tc.argumentsJson),
          });
        }
        messages.push({ role: "assistant", content: blocks });
      } else if (turn.text) {
        messages.push({ role: "assistant", content: turn.text });
      }
    } else if (turn.role === "tool") {
      appendAnthropicUserBlocks(messages, [
        {
          type: "tool_result",
          tool_use_id: turn.toolCallId ?? "",
          content: turn.text,
        },
      ]);
    }
  }

  const endsWithToolTurn =
    input.history.length > 0 && input.history[input.history.length - 1]?.role === "tool";
  if (input.userText.length > 0 || input.attachments.length > 0 || !endsWithToolTurn) {
    const currentUser = buildAnthropicUserContent(input.userText, input.attachments);
    if (!currentUser.ok) {
      return currentUser;
    }
    if (typeof currentUser.content === "string") {
      if (messages[messages.length - 1]?.role === "user") {
        appendAnthropicUserBlocks(messages, [{ type: "text", text: currentUser.content }]);
      } else {
        messages.push({ role: "user", content: currentUser.content });
      }
    } else {
      appendAnthropicUserBlocks(messages, currentUser.content);
    }
  }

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

export {
  mergeToolCallDeltas,
  parseAnthropicStreamEvent,
  parseOpenAiStreamChunk,
} from "./streamParsers.ts";
