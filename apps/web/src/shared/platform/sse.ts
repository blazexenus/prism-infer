function createAbortError(reason?: unknown): Error {
  if (reason instanceof Error) {
    return reason;
  }
  if (typeof DOMException !== "undefined") {
    return new DOMException("SSE stream aborted.", "AbortError");
  }
  const err = new Error("SSE stream aborted.");
  err.name = "AbortError";
  return err;
}

function findNextLineBreak(text: string): {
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
 * Zero-dependency, cross-chunk UTF-8 safe Server-Sent Events parser.
 *
 * Handles multi-byte UTF-8 sequences split across chunks, `\r\n` / `\n` / `\r` line endings,
 * multi-line `data:` fields, `[DONE]` termination, and `AbortSignal` cancellation.
 */
export async function streamSseEvents(
  response: Response,
  onEvent: (data: string, eventName?: string) => void | Promise<void>,
  signal?: AbortSignal,
): Promise<void> {
  if (signal?.aborted) {
    throw createAbortError(signal.reason);
  }
  if (!response.ok) {
    throw new Error(`SSE stream failed with HTTP status ${response.status}.`);
  }
  if (!response.body) {
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let dataLines: string[] = [];
  let eventName: string | undefined;
  let aborted = false;

  const onAbort = () => {
    aborted = true;
    void reader.cancel(signal?.reason).catch(() => undefined);
  };

  if (signal) {
    signal.addEventListener("abort", onAbort, { once: true });
  }

  const dispatchBufferedEvent = async (): Promise<boolean> => {
    const currentEvent = eventName;
    eventName = undefined;
    if (dataLines.length === 0) {
      return false;
    }
    const payload = dataLines.join("\n");
    dataLines = [];
    if (payload === "[DONE]") {
      return true;
    }
    await onEvent(payload, currentEvent);
    return false;
  };

  const processLine = async (line: string): Promise<boolean> => {
    if (line === "") {
      return dispatchBufferedEvent();
    }
    if (line.startsWith(":")) {
      return false;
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
    }
    return false;
  };

  const drainLines = async (flush: boolean): Promise<boolean> => {
    while (buffer.length > 0) {
      const { index, isCrLf, incompleteCr } = findNextLineBreak(buffer);
      if (index === -1) {
        break;
      }
      if (incompleteCr && !flush) {
        break;
      }
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + (isCrLf ? 2 : 1));
      const shouldStop = await processLine(line);
      if (shouldStop) {
        return true;
      }
    }
    if (flush && buffer.length > 0) {
      const tail = buffer;
      buffer = "";
      const shouldStop = await processLine(tail);
      if (shouldStop) {
        return true;
      }
    }
    return false;
  };

  try {
    while (true) {
      if (aborted || signal?.aborted) {
        throw createAbortError(signal?.reason);
      }
      const { done, value } = await reader.read();
      if (aborted || signal?.aborted) {
        throw createAbortError(signal?.reason);
      }
      if (done) {
        buffer += decoder.decode();
        const stopped = await drainLines(true);
        if (!stopped) {
          await dispatchBufferedEvent();
        }
        return;
      }
      if (value && value.byteLength > 0) {
        buffer += decoder.decode(value, { stream: true });
        const stopped = await drainLines(false);
        if (stopped) {
          await reader.cancel().catch(() => undefined);
          return;
        }
      }
    }
  } finally {
    if (signal) {
      signal.removeEventListener("abort", onAbort);
    }
    reader.releaseLock();
  }
}
