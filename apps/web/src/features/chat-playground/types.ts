export type ChatMessageRole = "user" | "assistant" | "tool";

export type ChatApiMode = "openai" | "anthropic";

export type ChatAttachmentKind = "image" | "audio";

export interface ChatAttachment {
  readonly id: string;
  readonly kind: ChatAttachmentKind;
  readonly name: string;
  readonly dataUrl: string;
  readonly sizeBytes: number;
  readonly audioFormat?: "wav" | "mp3";
  readonly base64Data?: string;
}

export interface ChatToolCall {
  readonly index: number;
  readonly id: string;
  readonly name: string;
  readonly argumentsJson: string;
}

export interface TurnMetrics {
  readonly ttftMs: number | null;
  readonly tpotMs: number | null;
  readonly tokPerSec: number | null;
  readonly promptTokens: number | null;
  readonly completionTokens: number | null;
  readonly cachedTokens: number | null;
  readonly elapsedMs: number | null;
  readonly cacheStatus?: string | null;
}

export interface ChatTurn {
  readonly id: string;
  readonly role: ChatMessageRole;
  readonly text: string;
  readonly reasoning: string;
  readonly attachments: readonly ChatAttachment[];
  readonly toolCalls?: readonly ChatToolCall[];
  readonly toolCallId?: string;
  readonly toolName?: string;
  readonly metrics?: TurnMetrics;
  readonly error?: string;
  readonly stopped?: boolean;
}

export interface ChatParams {
  apiMode: ChatApiMode;
  systemPrompt: string;
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  repetitionPenalty: number;
  maxTokens: number;
  enableThinking: boolean;
  structuredOutputEnabled: boolean;
  jsonSchemaText: string;
  toolsEnabled: boolean;
  toolsJsonText: string;
  cacheSalt: string;
  noDiskCache: boolean;
}

export const DEFAULT_JSON_SCHEMA_TEXT = JSON.stringify(
  {
    type: "object",
    properties: {
      summary: { type: "string" },
      confidence: { type: "number" },
    },
    required: ["summary", "confidence"],
    additionalProperties: false,
  },
  null,
  2,
);

export const DEFAULT_TOOLS_JSON_TEXT = JSON.stringify(
  [
    {
      type: "function",
      function: {
        name: "get_weather",
        description: "Look up current weather conditions for a city.",
        parameters: {
          type: "object",
          properties: {
            city: { type: "string" },
          },
          required: ["city"],
        },
      },
    },
  ],
  null,
  2,
);

export const DEFAULT_CHAT_PARAMS: ChatParams = {
  apiMode: "openai",
  systemPrompt: "",
  temperature: 0.7,
  topP: 0.9,
  topK: 40,
  minP: 0.05,
  repetitionPenalty: 1.05,
  maxTokens: 1024,
  enableThinking: true,
  structuredOutputEnabled: false,
  jsonSchemaText: DEFAULT_JSON_SCHEMA_TEXT,
  toolsEnabled: false,
  toolsJsonText: DEFAULT_TOOLS_JSON_TEXT,
  cacheSalt: "",
  noDiskCache: false,
};

export interface ParsedSseUsage {
  readonly promptTokens: number | null;
  readonly completionTokens: number | null;
  readonly cachedTokens: number | null;
}

export interface ToolCallDelta {
  readonly index: number;
  readonly id?: string;
  readonly name?: string;
  readonly argumentsDelta?: string;
}

export interface ParsedChatChunk {
  readonly contentDelta?: string;
  readonly reasoningDelta?: string;
  readonly toolCallDeltas?: readonly ToolCallDelta[];
  readonly finishReason?: string;
  readonly usage?: ParsedSseUsage;
  readonly error?: string;
  readonly isMessageStop?: boolean;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readOptionalString(record: Record<string, unknown>, key: string): string | undefined {
  const val = record[key];
  return typeof val === "string" ? val : undefined;
}

/** Create a client-side unique turn or attachment identifier. */
export function createTurnId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

/** Extract structured API error message & status code from a failed HTTP response. */
export async function readApiErrorResponse(
  response: Response,
): Promise<{ status: number; code?: string; message: string }> {
  const status = response.status;
  try {
    const text = await response.text();
    if (!text.trim()) {
      return { status, message: `HTTP ${status} ${response.statusText || "Request failed"}` };
    }
    const parsed: unknown = JSON.parse(text);
    if (isRecord(parsed) && isRecord(parsed.error)) {
      const msg = readOptionalString(parsed.error, "message");
      const code = readOptionalString(parsed.error, "code");
      if (msg) {
        return { status, code, message: msg };
      }
    }
    return { status, message: text.slice(0, 300) };
  } catch {
    return { status, message: `HTTP ${status} ${response.statusText || "Request failed"}` };
  }
}
