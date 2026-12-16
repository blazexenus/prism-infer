import assert from "node:assert/strict";
import test from "node:test";
import { streamSseEvents } from "./sse.ts";

function buildChunkedResponse(chunks, status = 200) {
  const stream = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(chunk);
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "text/event-stream; charset=utf-8" },
  });
}

test("decodes multi-byte UTF-8 characters split across chunks", async () => {
  const encoder = new TextEncoder();
  const payload = encoder.encode(
    'data: {"delta":"你好，Prism推理引擎🚀"}\n\ndata: {"delta":"完成"}\n\ndata: [DONE]\n\n',
  );

  // Split directly inside multi-byte UTF-8 codepoints (2-byte slices).
  const chunks = [];
  for (let i = 0; i < payload.length; i += 2) {
    chunks.push(payload.slice(i, i + 2));
  }

  const received = [];
  await streamSseEvents(buildChunkedResponse(chunks), (data) => {
    received.push(data);
  });

  assert.deepEqual(received, ['{"delta":"你好，Prism推理引擎🚀"}', '{"delta":"完成"}']);
});

test("handles multi-line data events, comments, CRLF boundaries, and stops at [DONE]", async () => {
  const encoder = new TextEncoder();
  const part1 = encoder.encode(": keepalive\r\ndata: line-1\r");
  const part2 = encoder.encode("\ndata: line-2\r\n\r\ndata: [DONE]\r\n\r\ndata: ignored\r\n\r\n");

  const received = [];
  await streamSseEvents(buildChunkedResponse([part1, part2]), (data) => {
    received.push(data);
  });

  assert.deepEqual(received, ["line-1\nline-2"]);
});

test("forwards SSE event names alongside payloads for Anthropic-style streams", async () => {
  const encoder = new TextEncoder();
  const raw = [
    'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":12}}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n',
    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
  ].join("");

  const events = [];
  await streamSseEvents(buildChunkedResponse([encoder.encode(raw)]), (data, eventName) => {
    events.push({ eventName, data });
  });

  assert.equal(events.length, 3);
  assert.equal(events[0]?.eventName, "message_start");
  assert.equal(events[1]?.eventName, "content_block_delta");
  assert.equal(events[2]?.eventName, "message_stop");
});

test("aborts cleanly when AbortSignal triggers mid-stream", async () => {
  const encoder = new TextEncoder();
  const controller = new AbortController();
  let streamController = null;

  const stream = new ReadableStream({
    start(ctrl) {
      streamController = ctrl;
      ctrl.enqueue(encoder.encode("data: first\n\n"));
    },
  });

  const received = [];
  const promise = streamSseEvents(
    new Response(stream, { status: 200 }),
    (data) => {
      received.push(data);
      controller.abort();
      if (streamController) {
        try {
          streamController.enqueue(encoder.encode("data: second\n\n"));
        } catch {
          // Stream may already be cancelled.
        }
      }
    },
    controller.signal,
  );

  await assert.rejects(promise, (err) => {
    return err instanceof Error && err.name === "AbortError";
  });
  assert.deepEqual(received, ["first"]);
});
