import { buildPrismHeaders } from "@prism-infer/sdk";
import {
  buildOpenAiChatPayload,
  type OpenAiChatRequestBuildResult,
  validateAndParseToolsJson,
} from "./chatProtocol.ts";
import type { ChatParams, ChatTurn } from "./types.ts";

export interface BuildChatPayloadInput {
  modelId: string;
  history: readonly ChatTurn[];
  userText: string;
  attachments: readonly {
    kind: "image" | "audio";
    dataUrl: string;
    audioFormat?: "wav" | "mp3";
    base64Data?: string;
  }[];
  params: ChatParams;
}

export type ChatRequestBuildResult = OpenAiChatRequestBuildResult;

/** Build a strongly typed `/v1/chat/completions` payload from UI turns & parameters. */
export function buildChatCompletionPayload(input: BuildChatPayloadInput): ChatRequestBuildResult {
  return buildOpenAiChatPayload(input);
}

function shellSingleQuote(value: string): string {
  return `'${value.replace(/'/g, "'\"'\"'")}'`;
}

/** Generate an equivalent `curl` command reflecting current API mode, model, & parameters. */
export function buildEquivalentCurlCommand(options: {
  endpointBase: string;
  modelId: string;
  params: ChatParams;
  samplePrompt: string;
}): string {
  const base = options.endpointBase.replace(/\/+$/, "");
  const prompt = options.samplePrompt.trim() || "Hello, verify streaming inference latency.";
  const model = options.modelId || "<MODEL_ID>";

  const prismHeaders = buildPrismHeaders({
    cacheSalt: options.params.cacheSalt,
    noDiskCache: options.params.noDiskCache,
  });
  const prismHeaderFlags = Object.entries(prismHeaders).map(
    ([k, v]) => `  -H ${shellSingleQuote(`${k}: ${v}`)} \\`,
  );

  if (options.params.apiMode === "anthropic") {
    const body: Record<string, unknown> = {
      model,
      max_tokens: options.params.maxTokens,
      stream: true,
      temperature: options.params.temperature,
      top_p: options.params.topP,
      top_k: options.params.topK,
      messages: [{ role: "user", content: prompt }],
    };
    if (options.params.systemPrompt.trim()) {
      body.system = options.params.systemPrompt.trim();
    }
    if (options.params.toolsEnabled) {
      const parsedTools = validateAndParseToolsJson(options.params.toolsJsonText, "anthropic");
      if (parsedTools.ok && parsedTools.anthropicTools.length > 0) {
        body.tools = parsedTools.anthropicTools;
      }
    }
    const targetUrl = `${base}/v1/messages`;
    const jsonBody = JSON.stringify(body, null, 2);
    return [
      `curl -N -X POST ${shellSingleQuote(targetUrl)} \\`,
      `  -H "Content-Type: application/json" \\`,
      `  -H "x-api-key: $PRISM_API_KEY" \\`,
      `  -H "anthropic-version: 2023-06-01" \\`,
      ...prismHeaderFlags,
      `  -d ${shellSingleQuote(jsonBody)}`,
    ].join("\n");
  }

  const messages: { role: string; content: string }[] = [];
  if (options.params.systemPrompt.trim()) {
    messages.push({ role: "system", content: options.params.systemPrompt.trim() });
  }
  messages.push({ role: "user", content: prompt });

  const body: Record<string, unknown> = {
    model,
    messages,
    stream: true,
    stream_options: { include_usage: true },
    temperature: options.params.temperature,
    top_p: options.params.topP,
    top_k: options.params.topK,
    min_p: options.params.minP,
    repetition_penalty: options.params.repetitionPenalty,
    max_tokens: options.params.maxTokens,
    enable_thinking: options.params.enableThinking,
  };

  if (options.params.structuredOutputEnabled) {
    try {
      body.response_format = {
        type: "json_schema",
        json_schema: {
          name: "studio_response",
          strict: true,
          schema: JSON.parse(options.params.jsonSchemaText),
        },
      };
    } catch {
      body.response_format = { type: "json_object" };
    }
  }

  if (options.params.toolsEnabled) {
    const parsedTools = validateAndParseToolsJson(options.params.toolsJsonText, "openai");
    if (parsedTools.ok && parsedTools.openAiTools.length > 0) {
      body.tools = parsedTools.openAiTools;
    }
  }

  const targetUrl = `${base}/v1/chat/completions`;
  const jsonBody = JSON.stringify(body, null, 2);

  return [
    `curl -N -X POST ${shellSingleQuote(targetUrl)} \\`,
    `  -H "Content-Type: application/json" \\`,
    `  -H "Authorization: Bearer $PRISM_API_KEY" \\`,
    ...prismHeaderFlags,
    `  -d ${shellSingleQuote(jsonBody)}`,
  ].join("\n");
}
