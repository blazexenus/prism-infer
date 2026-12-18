import type { ToolChoiceSelection } from "./responsesProtocol.ts";
import {
  type ChatApiMode,
  type ChatAttachment,
  type ChatParams,
  type ChatToolCall,
  type ChatTurn,
  createTurnId,
  DEFAULT_CHAT_PARAMS,
  type TurnMetrics,
} from "./types.ts";

export const CHAT_SESSION_STORE_VERSION = 1;
export const CHAT_SESSION_STORAGE_KEY = "prism.studio.chat.sessions.v1";

export type StorageLike = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export interface ChatSessionRecord {
  readonly id: string;
  readonly title: string;
  readonly modelId: string;
  readonly openAiEndpoint: "chat_completions" | "responses";
  readonly toolChoiceSelection: ToolChoiceSelection;
  readonly params: ChatParams;
  readonly turns: readonly ChatTurn[];
  readonly createdAt: number;
  readonly updatedAt: number;
}

export interface ChatSessionStoreState {
  readonly version: number;
  readonly activeSessionId: string;
  readonly sessions: readonly ChatSessionRecord[];
}

export interface SaveSessionStoreResult {
  readonly persisted: boolean;
  readonly quotaTrimmed: boolean;
  readonly warning?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readString(record: Record<string, unknown>, key: string, fallback = ""): string {
  const val = record[key];
  return typeof val === "string" ? val : fallback;
}

function readNumber(record: Record<string, unknown>, key: string, fallback: number): number {
  const val = record[key];
  return typeof val === "number" && Number.isFinite(val) ? val : fallback;
}

function readOptionalNumber(record: Record<string, unknown>, key: string): number | null {
  const val = record[key];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function readBoolean(record: Record<string, unknown>, key: string, fallback: boolean): boolean {
  const val = record[key];
  return typeof val === "boolean" ? val : fallback;
}

function sanitizeApiMode(raw: unknown): ChatApiMode {
  return raw === "anthropic" ? "anthropic" : "openai";
}

function sanitizeOpenAiEndpoint(raw: unknown): "chat_completions" | "responses" {
  return raw === "responses" ? "responses" : "chat_completions";
}

function sanitizeToolChoice(raw: unknown): ToolChoiceSelection {
  if (raw === "auto" || raw === "none" || raw === "required") {
    return raw;
  }
  if (typeof raw === "string" && raw.startsWith("fn:") && raw.length > 3) {
    return raw as ToolChoiceSelection;
  }
  return "auto";
}

function sanitizeParams(raw: unknown): ChatParams {
  if (!isRecord(raw)) {
    return { ...DEFAULT_CHAT_PARAMS };
  }
  return {
    apiMode: sanitizeApiMode(raw.apiMode),
    systemPrompt: readString(raw, "systemPrompt", DEFAULT_CHAT_PARAMS.systemPrompt),
    temperature: readNumber(raw, "temperature", DEFAULT_CHAT_PARAMS.temperature),
    topP: readNumber(raw, "topP", DEFAULT_CHAT_PARAMS.topP),
    topK: readNumber(raw, "topK", DEFAULT_CHAT_PARAMS.topK),
    minP: readNumber(raw, "minP", DEFAULT_CHAT_PARAMS.minP),
    repetitionPenalty: readNumber(raw, "repetitionPenalty", DEFAULT_CHAT_PARAMS.repetitionPenalty),
    maxTokens: readNumber(raw, "maxTokens", DEFAULT_CHAT_PARAMS.maxTokens),
    enableThinking: readBoolean(raw, "enableThinking", DEFAULT_CHAT_PARAMS.enableThinking),
    structuredOutputEnabled: readBoolean(
      raw,
      "structuredOutputEnabled",
      DEFAULT_CHAT_PARAMS.structuredOutputEnabled,
    ),
    jsonSchemaText: readString(raw, "jsonSchemaText", DEFAULT_CHAT_PARAMS.jsonSchemaText),
    toolsEnabled: readBoolean(raw, "toolsEnabled", DEFAULT_CHAT_PARAMS.toolsEnabled),
    toolsJsonText: readString(raw, "toolsJsonText", DEFAULT_CHAT_PARAMS.toolsJsonText),
    cacheSalt: readString(raw, "cacheSalt", DEFAULT_CHAT_PARAMS.cacheSalt),
    noDiskCache: readBoolean(raw, "noDiskCache", DEFAULT_CHAT_PARAMS.noDiskCache),
  };
}

function sanitizeAttachments(raw: unknown): ChatAttachment[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const out: ChatAttachment[] = [];
  for (const entry of raw) {
    if (!isRecord(entry)) {
      continue;
    }
    const kind = entry.kind === "audio" ? "audio" : entry.kind === "image" ? "image" : null;
    if (!kind) {
      continue;
    }
    const id = readString(entry, "id") || createTurnId("att");
    const name = readString(entry, "name", "attachment");
    const dataUrl = readString(entry, "dataUrl");
    const sizeBytes = readNumber(entry, "sizeBytes", 0);
    const audioFormat =
      entry.audioFormat === "wav" || entry.audioFormat === "mp3" ? entry.audioFormat : undefined;
    const base64Data = typeof entry.base64Data === "string" ? entry.base64Data : undefined;
    out.push({
      id,
      kind,
      name,
      dataUrl,
      sizeBytes,
      ...(audioFormat ? { audioFormat } : {}),
      ...(base64Data !== undefined ? { base64Data } : {}),
    });
  }
  return out;
}

function sanitizeToolCalls(raw: unknown): ChatToolCall[] | undefined {
  if (!Array.isArray(raw) || raw.length === 0) {
    return undefined;
  }
  const out: ChatToolCall[] = [];
  for (const entry of raw) {
    if (!isRecord(entry)) {
      continue;
    }
    out.push({
      index: readNumber(entry, "index", out.length),
      id: readString(entry, "id", `call_${out.length}`),
      name: readString(entry, "name", "tool"),
      argumentsJson: readString(entry, "argumentsJson", "{}"),
    });
  }
  return out.length > 0 ? out : undefined;
}

function sanitizeMetrics(raw: unknown): TurnMetrics | undefined {
  if (!isRecord(raw)) {
    return undefined;
  }
  const cacheStatus = typeof raw.cacheStatus === "string" ? raw.cacheStatus : undefined;
  return {
    ttftMs: readOptionalNumber(raw, "ttftMs"),
    tpotMs: readOptionalNumber(raw, "tpotMs"),
    tokPerSec: readOptionalNumber(raw, "tokPerSec"),
    promptTokens: readOptionalNumber(raw, "promptTokens"),
    completionTokens: readOptionalNumber(raw, "completionTokens"),
    cachedTokens: readOptionalNumber(raw, "cachedTokens"),
    elapsedMs: readOptionalNumber(raw, "elapsedMs"),
    ...(cacheStatus !== undefined ? { cacheStatus } : {}),
  };
}

function sanitizeTurns(raw: unknown): ChatTurn[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const out: ChatTurn[] = [];
  for (const entry of raw) {
    if (!isRecord(entry)) {
      continue;
    }
    const role =
      entry.role === "user" || entry.role === "assistant" || entry.role === "tool"
        ? entry.role
        : null;
    if (!role) {
      continue;
    }
    const toolCalls = sanitizeToolCalls(entry.toolCalls);
    const metrics = sanitizeMetrics(entry.metrics);
    const toolCallId = typeof entry.toolCallId === "string" ? entry.toolCallId : undefined;
    const toolName = typeof entry.toolName === "string" ? entry.toolName : undefined;
    const error = typeof entry.error === "string" ? entry.error : undefined;
    const stopped = typeof entry.stopped === "boolean" ? entry.stopped : undefined;
    out.push({
      id: readString(entry, "id") || createTurnId(role),
      role,
      text: readString(entry, "text"),
      reasoning: readString(entry, "reasoning"),
      attachments: sanitizeAttachments(entry.attachments),
      ...(toolCalls ? { toolCalls } : {}),
      ...(toolCallId !== undefined ? { toolCallId } : {}),
      ...(toolName !== undefined ? { toolName } : {}),
      ...(metrics ? { metrics } : {}),
      ...(error !== undefined ? { error } : {}),
      ...(stopped !== undefined ? { stopped } : {}),
    });
  }
  return out;
}

/** Create a clean session record with optional overrides. */
export function createDefaultSession(
  overrides: Partial<Omit<ChatSessionRecord, "id" | "createdAt" | "updatedAt">> & {
    id?: string;
    now?: number;
  } = {},
): ChatSessionRecord {
  const now = overrides.now ?? Date.now();
  return {
    id: overrides.id ?? createTurnId("sess"),
    title: overrides.title?.trim() || "Session 1",
    modelId: overrides.modelId ?? "",
    openAiEndpoint: overrides.openAiEndpoint ?? "chat_completions",
    toolChoiceSelection: overrides.toolChoiceSelection ?? "auto",
    params: overrides.params ? { ...overrides.params } : { ...DEFAULT_CHAT_PARAMS },
    turns: overrides.turns ? [...overrides.turns] : [],
    createdAt: now,
    updatedAt: now,
  };
}

function defaultStoreState(): ChatSessionStoreState {
  const initial = createDefaultSession({ title: "Session 1" });
  return {
    version: CHAT_SESSION_STORE_VERSION,
    activeSessionId: initial.id,
    sessions: [initial],
  };
}

function getDefaultStorage(): StorageLike | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

/** Load persisted ChatPlayground sessions & parameters safely from `localStorage`. */
export function loadChatSessionStore(storage?: StorageLike | null): ChatSessionStoreState {
  const store = storage === undefined ? getDefaultStorage() : storage;
  if (!store) {
    return defaultStoreState();
  }
  try {
    const raw = store.getItem(CHAT_SESSION_STORAGE_KEY);
    if (!raw) {
      return defaultStoreState();
    }
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed) || parsed.version !== CHAT_SESSION_STORE_VERSION) {
      return defaultStoreState();
    }
    if (!Array.isArray(parsed.sessions) || parsed.sessions.length === 0) {
      return defaultStoreState();
    }

    const sessions: ChatSessionRecord[] = [];
    for (let i = 0; i < parsed.sessions.length; i += 1) {
      const entry = parsed.sessions[i];
      if (!isRecord(entry)) {
        continue;
      }
      const id = readString(entry, "id") || createTurnId("sess");
      const title = readString(entry, "title").trim() || `Session ${i + 1}`;
      sessions.push({
        id,
        title,
        modelId: readString(entry, "modelId"),
        openAiEndpoint: sanitizeOpenAiEndpoint(entry.openAiEndpoint),
        toolChoiceSelection: sanitizeToolChoice(entry.toolChoiceSelection),
        params: sanitizeParams(entry.params),
        turns: sanitizeTurns(entry.turns),
        createdAt: readNumber(entry, "createdAt", Date.now()),
        updatedAt: readNumber(entry, "updatedAt", Date.now()),
      });
    }

    if (sessions.length === 0) {
      return defaultStoreState();
    }

    const requestedActive = readString(parsed, "activeSessionId");
    const activeSessionId = sessions.some((s) => s.id === requestedActive)
      ? requestedActive
      : (sessions[0]?.id ?? "");

    return {
      version: CHAT_SESSION_STORE_VERSION,
      activeSessionId,
      sessions,
    };
  } catch {
    return defaultStoreState();
  }
}

function stripAttachmentBinaries(store: ChatSessionStoreState): ChatSessionStoreState {
  return {
    ...store,
    sessions: store.sessions.map((session) => ({
      ...session,
      turns: session.turns.map((turn) => ({
        ...turn,
        attachments: turn.attachments.map((att) => ({
          id: att.id,
          kind: att.kind,
          name: att.name,
          dataUrl: "",
          sizeBytes: att.sizeBytes,
          ...(att.audioFormat ? { audioFormat: att.audioFormat } : {}),
        })),
      })),
    })),
  };
}

/** Persist ChatPlayground sessions safely, trimming inline attachment binaries on quota errors. */
export function saveChatSessionStore(
  storeState: ChatSessionStoreState,
  storage?: StorageLike | null,
): SaveSessionStoreResult {
  const store = storage === undefined ? getDefaultStorage() : storage;
  if (!store) {
    return { persisted: false, quotaTrimmed: false };
  }

  try {
    store.setItem(CHAT_SESSION_STORAGE_KEY, JSON.stringify(storeState));
    return { persisted: true, quotaTrimmed: false };
  } catch {
    // Retry once without inline base64/dataUrl attachments to preserve text & parameter history.
    try {
      const stripped = stripAttachmentBinaries(storeState);
      store.setItem(CHAT_SESSION_STORAGE_KEY, JSON.stringify(stripped));
      return {
        persisted: true,
        quotaTrimmed: true,
        warning:
          "Browser storage quota exceeded; inline media bytes were trimmed while retaining text turns and parameters.",
      };
    } catch {
      return {
        persisted: false,
        quotaTrimmed: false,
        warning:
          "Browser localStorage quota exceeded or unavailable; changes remain active in memory only.",
      };
    }
  }
}

export function getActiveSession(store: ChatSessionStoreState): ChatSessionRecord {
  const found = store.sessions.find((s) => s.id === store.activeSessionId);
  return found ?? store.sessions[0] ?? createDefaultSession();
}

export function createSessionInStore(
  store: ChatSessionStoreState,
  options: { title?: string; inheritConfig?: boolean } = {},
): ChatSessionStoreState {
  const current = getActiveSession(store);
  const nextIndex = store.sessions.length + 1;
  const created = createDefaultSession({
    title: options.title?.trim() || `Session ${nextIndex}`,
    modelId: current.modelId,
    openAiEndpoint: options.inheritConfig !== false ? current.openAiEndpoint : "chat_completions",
    toolChoiceSelection: options.inheritConfig !== false ? current.toolChoiceSelection : "auto",
    params: options.inheritConfig !== false ? { ...current.params } : { ...DEFAULT_CHAT_PARAMS },
    turns: [],
  });
  return {
    ...store,
    activeSessionId: created.id,
    sessions: [created, ...store.sessions],
  };
}

export function switchSessionInStore(
  store: ChatSessionStoreState,
  sessionId: string,
): ChatSessionStoreState {
  if (!store.sessions.some((s) => s.id === sessionId)) {
    return store;
  }
  return {
    ...store,
    activeSessionId: sessionId,
  };
}

export function renameSessionInStore(
  store: ChatSessionStoreState,
  sessionId: string,
  title: string,
): ChatSessionStoreState {
  const trimmed = title.trim();
  if (!trimmed) {
    return store;
  }
  const now = Date.now();
  return {
    ...store,
    sessions: store.sessions.map((s) =>
      s.id === sessionId ? { ...s, title: trimmed, updatedAt: now } : s,
    ),
  };
}

export function deleteSessionInStore(
  store: ChatSessionStoreState,
  sessionId: string,
): ChatSessionStoreState {
  const remaining = store.sessions.filter((s) => s.id !== sessionId);
  if (remaining.length === 0) {
    const current = getActiveSession(store);
    const fresh = createDefaultSession({
      title: "Session 1",
      modelId: current.modelId,
      openAiEndpoint: current.openAiEndpoint,
      toolChoiceSelection: current.toolChoiceSelection,
      params: { ...current.params },
      turns: [],
    });
    return {
      version: CHAT_SESSION_STORE_VERSION,
      activeSessionId: fresh.id,
      sessions: [fresh],
    };
  }
  const nextActive = remaining.some((s) => s.id === store.activeSessionId)
    ? store.activeSessionId
    : (remaining[0]?.id ?? "");
  return {
    ...store,
    activeSessionId: nextActive,
    sessions: remaining,
  };
}

export function updateActiveSession(
  store: ChatSessionStoreState,
  updater: (session: ChatSessionRecord) => ChatSessionRecord,
): ChatSessionStoreState {
  const now = Date.now();
  let updated = false;
  const nextSessions = store.sessions.map((s) => {
    if (s.id !== store.activeSessionId) {
      return s;
    }
    updated = true;
    const next = updater(s);
    return {
      ...next,
      updatedAt: now,
    };
  });
  if (!updated) {
    return store;
  }
  return {
    ...store,
    sessions: nextSessions,
  };
}

const DEFAULT_TITLE_PATTERN = /^Session \d+$/;

/** Auto-derive a concise title from the first prompt when a session still uses its default name. */
export function maybeDeriveSessionTitle(currentTitle: string, promptText: string): string {
  if (!DEFAULT_TITLE_PATTERN.test(currentTitle.trim())) {
    return currentTitle;
  }
  const collapsed = promptText.replace(/\s+/g, " ").trim();
  if (!collapsed) {
    return currentTitle;
  }
  return collapsed.length > 40 ? `${collapsed.slice(0, 39)}…` : collapsed;
}

export {
  buildSessionExportFilename,
  exportSessionToJson,
  exportSessionToMarkdown,
} from "./sessionExport.ts";
