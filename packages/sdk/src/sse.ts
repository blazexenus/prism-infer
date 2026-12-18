import {
  appendHeaderInit,
  buildPrismHeaders,
  createAbortError,
  createPrismHttpError,
  type PrismHeaderOptions,
} from "./headers.ts";
import type {
  AnthropicContentBlockOut,
  AnthropicMessagesRequest,
  ChatCompletionRequest,
  PrismClient,
  PrismSchemas,
} from "./index.ts";

export interface PrismSseOptions {
  signal?: AbortSignal;
}

export interface PrismSseEvent {
  readonly data: string;
  readonly event?: string;
  readonly id?: string;
}

export interface PrismSseJsonEvent<T = unknown> {
  readonly data: T;
  readonly raw: string;
  readonly event?: string;
  readonly id?: string;
}

export interface PrismStreamRequestOptions extends PrismHeaderOptions {
  headers?: HeadersInit;
  signal?: AbortSignal;
}

export interface ChatCompletionChunkDelta {
  role?: string;
  content?: string | null;
  reasoning_content?: string | null;
  tool_calls?: Array<{
    index: number;
    id?: string;
    type?: string;
    function?: {
      name?: string;
      arguments?: string;
    };
  }>;
}

export interface ChatCompletionChunkChoice {
  index: number;
  delta: ChatCompletionChunkDelta;
  finish_reason?: string | null;
  logprobs?: PrismSchemas["ChatChoiceLogprobs"] | null;
}

export interface ChatCompletionChunk {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: ChatCompletionChunkChoice[];
  usage?: PrismSchemas["UsageStats"] | null;
}

export type AnthropicMessageStreamEvent =
  | {
      type: "message_start";
      message: {
        id: string;
        type: string;
        role: string;
        model: string;
        content: AnthropicContentBlockOut[];
        stop_reason: string | null;
        stop_sequence: string | null;
        usage: PrismSchemas["AnthropicUsage"];
      };
    }
  | {
      type: "content_block_start";
      index: number;
      content_block: AnthropicContentBlockOut;
    }
  | {
      type: "content_block_delta";
      index: number;
      delta:
        | { type: "text_delta"; text: string }
        | { type: "thinking_delta"; thinking: string }
        | { type: "signature_delta"; signature: string }
        | { type: "input_json_delta"; partial_json: string };
    }
  | { type: "content_block_stop"; index: number }
  | {
      type: "message_delta";
      delta: { stop_reason: string; stop_sequence?: string | null };
      usage: PrismSchemas["AnthropicUsage"];
    }
  | { type: "message_stop" }
  | { type: "error"; error: PrismSchemas["AnthropicErrorBody"] }
  | ({ type: string } & Record<string, unknown>);

function findNextSseLineBreak(text: string): {
  index: number;
  isCrLf: boolean;
  incompleteCr: boolean;
} {
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "\n") {
      return { index: i, isCrLf: false, incompleteCr: false };
    }
    if (ch === "\r") {
      if (i === text.length - 1) {
        return { index: i, isCrLf: false, incompleteCr: true };
      }
      return { index: i, isCrLf: text[i + 1] === "\n", incompleteCr: false };
    }
  }
  return { index: -1, isCrLf: false, incompleteCr: false };
}

/**
 * Iterate raw Server-Sent Events from a `Response` stream as an `AsyncIterable`.
 *
 * Handles cross-chunk UTF-8 sequences, `\r\n`/`\n`/`\r` boundaries, multi-line `data:` fields,
 * `event:`/`id:` fields, `[DONE]` termination, non-2xx `PrismHttpError`, and `AbortSignal`.
 */
export async function* iterateSseEvents(
  response: Response,
  options: PrismSseOptions = {},
): AsyncIterable<PrismSseEvent> {
  const signal = options.signal;
  if (signal?.aborted) {
    await response.body?.cancel(signal.reason).catch(() => undefined);
    throw createAbortError(signal.reason);
  }
  if (!response.ok) {
    throw await createPrismHttpError(response);
  }
  if (!response.body) {
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let dataLines: string[] = [];
  let eventName: string | undefined;
  let eventId: string | undefined;
  let aborted = false;
  let completedNormally = false;
  let rejectAbort: ((err: Error) => void) | null = null;

  const onAbort = () => {
    aborted = true;
    const err = createAbortError(signal?.reason);
    void reader.cancel(signal?.reason).catch(() => undefined);
    if (rejectAbort) {
      const rejectFn = rejectAbort;
      rejectAbort = null;
      rejectFn(err);
    }
  };

  if (signal) {
    signal.addEventListener("abort", onAbort, { once: true });
  }

  const takeBufferedEvent = (): { done: true } | { done: false; event: PrismSseEvent | null } => {
    const currentEvent = eventName;
    const currentId = eventId;
    eventName = undefined;
    eventId = undefined;
    if (dataLines.length === 0) {
      return { done: false, event: null };
    }
    const payload = dataLines.join("\n");
    dataLines = [];
    if (payload === "[DONE]") {
      return { done: true };
    }
    return {
      done: false,
      event: {
        data: payload,
        ...(currentEvent !== undefined ? { event: currentEvent } : {}),
        ...(currentId !== undefined ? { id: currentId } : {}),
      },
    };
  };

  const processLine = (
    line: string,
  ): { done: true } | { done: false; event: PrismSseEvent | null } => {
    if (line === "") {
      return takeBufferedEvent();
    }
    if (line.startsWith(":")) {
      return { done: false, event: null };
    }
    const colonIdx = line.indexOf(":");
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      eventName = value;
    } else if (field === "data") {
      dataLines.push(value);
    } else if (field === "id" && !value.includes("\0")) {
      eventId = value;
    }
    return { done: false, event: null };
  };

  const drainReadyLines = (flush: boolean): { stopped: boolean; events: PrismSseEvent[] } => {
    const events: PrismSseEvent[] = [];
    while (buffer.length > 0) {
      const { index, isCrLf, incompleteCr } = findNextSseLineBreak(buffer);
      if (index === -1) {
        break;
      }
      if (incompleteCr && !flush) {
        break;
      }
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + (isCrLf ? 2 : 1));
      const outcome = processLine(line);
      if (outcome.done) {
        return { stopped: true, events };
      }
      if (outcome.event) {
        events.push(outcome.event);
      }
    }
    if (flush && buffer.length > 0) {
      const tail = buffer;
      buffer = "";
      const outcome = processLine(tail);
      if (outcome.done) {
        return { stopped: true, events };
      }
      if (outcome.event) {
        events.push(outcome.event);
      }
    }
    return { stopped: false, events };
  };

  const readNextChunk = (): Promise<ReadableStreamReadResult<Uint8Array>> => {
    if (!signal) {
      return reader.read();
    }
    if (aborted || signal.aborted) {
      return Promise.reject(createAbortError(signal.reason));
    }
    return new Promise<ReadableStreamReadResult<Uint8Array>>((resolve, reject) => {
      rejectAbort = reject;
      reader.read().then(
        (result) => {
          rejectAbort = null;
          resolve(result);
        },
        (err) => {
          rejectAbort = null;
          reject(err);
        },
      );
    });
  };

  try {
    while (true) {
      if (aborted || signal?.aborted) {
        throw createAbortError(signal?.reason);
      }
      const { done, value } = await readNextChunk();
      if (aborted || signal?.aborted) {
        throw createAbortError(signal?.reason);
      }
      if (done) {
        buffer += decoder.decode();
        const drained = drainReadyLines(true);
        for (const ev of drained.events) {
          yield ev;
        }
        if (!drained.stopped) {
          const tailEvent = takeBufferedEvent();
          if (!tailEvent.done && tailEvent.event) {
            yield tailEvent.event;
          }
        }
        completedNormally = true;
        return;
      }
      if (value && value.byteLength > 0) {
        buffer += decoder.decode(value, { stream: true });
        const drained = drainReadyLines(false);
        for (const ev of drained.events) {
          yield ev;
          if (aborted || signal?.aborted) {
            throw createAbortError(signal?.reason);
          }
        }
        if (drained.stopped) {
          completedNormally = true;
          await reader.cancel().catch(() => undefined);
          return;
        }
      }
    }
  } finally {
    rejectAbort = null;
    if (signal) {
      signal.removeEventListener("abort", onAbort);
    }
    if (!completedNormally) {
      await reader.cancel(signal?.reason).catch(() => undefined);
    }
    reader.releaseLock();
  }
}

/** Parse each SSE `data:` payload as JSON and yield typed `PrismSseJsonEvent<T>` items. */
export async function* streamSseJson<T = unknown>(
  response: Response,
  options: PrismSseOptions = {},
): AsyncIterable<PrismSseJsonEvent<T>> {
  for await (const ev of iterateSseEvents(response, options)) {
    let parsed: T;
    try {
      parsed = JSON.parse(ev.data) as T;
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new SyntaxError(`Invalid SSE JSON event payload: ${detail}`);
    }
    yield {
      data: parsed,
      raw: ev.data,
      ...(ev.event !== undefined ? { event: ev.event } : {}),
      ...(ev.id !== undefined ? { id: ev.id } : {}),
    };
  }
}

/**
 * Stream OpenAI-compatible `POST /v1/chat/completions` SSE JSON chunks via `@prism-infer/sdk`.
 */
export async function* streamChatCompletions<T = ChatCompletionChunk>(
  client: PrismClient,
  body: ChatCompletionRequest,
  options: PrismStreamRequestOptions = {},
): AsyncIterable<PrismSseJsonEvent<T>> {
  if (options.signal?.aborted) {
    throw createAbortError(options.signal.reason);
  }
  const mergedHeaders = new Headers({
    Accept: "text/event-stream",
    ...buildPrismHeaders(options),
  });
  appendHeaderInit(mergedHeaders, options.headers);

  const { response, error } = await client.POST("/v1/chat/completions", {
    body: {
      ...body,
      stream: true,
    },
    headers: mergedHeaders,
    signal: options.signal,
    parseAs: "stream",
  });

  if (!response.ok || error !== undefined) {
    throw await createPrismHttpError(response, error);
  }

  yield* streamSseJson<T>(response, { signal: options.signal });
}

/**
 * Stream Anthropic-compatible `POST /v1/messages` SSE JSON events via `@prism-infer/sdk`.
 */
export async function* streamAnthropicMessages<T = AnthropicMessageStreamEvent>(
  client: PrismClient,
  body: AnthropicMessagesRequest,
  options: PrismStreamRequestOptions = {},
): AsyncIterable<PrismSseJsonEvent<T>> {
  if (options.signal?.aborted) {
    throw createAbortError(options.signal.reason);
  }
  const mergedHeaders = new Headers({
    Accept: "text/event-stream",
    ...buildPrismHeaders(options),
  });
  appendHeaderInit(mergedHeaders, options.headers);

  const { response, error } = await client.POST("/v1/messages", {
    body: {
      ...body,
      stream: true,
    },
    headers: mergedHeaders,
    signal: options.signal,
    parseAs: "stream",
  });

  if (!response.ok || error !== undefined) {
    throw await createPrismHttpError(response, error);
  }

  yield* streamSseJson<T>(response, { signal: options.signal });
}
