import assert from "node:assert/strict";
import test from "node:test";
import {
  buildAnthropicMessagesPayload,
  buildOpenAiChatPayload,
  detectAttachmentSpec,
  mergeToolCallDeltas,
  parseAnthropicStreamEvent,
  parseOpenAiStreamChunk,
  validateAndParseToolsJson,
} from "../../features/chat-playground/chatProtocol.ts";
import { buildEquivalentCurlCommand } from "../../features/chat-playground/curlBuilder.ts";
import { DEFAULT_CHAT_PARAMS } from "../../features/chat-playground/types.ts";
import { streamSseEvents } from "./sse.ts";

test("detectAttachmentSpec recognizes images and wav/mp3 audio files", () => {
  assert.deepEqual(detectAttachmentSpec("photo.png", "image/png"), { kind: "image" });
  assert.deepEqual(detectAttachmentSpec("clip.wav", "audio/wav"), { kind: "audio", format: "wav" });
  assert.deepEqual(detectAttachmentSpec("voice.MP3", ""), { kind: "audio", format: "mp3" });
  assert.equal(detectAttachmentSpec("report.pdf", "application/pdf"), null);
});

test("validateAndParseToolsJson validates arrays, objects, and normalizes OpenAI tools for Anthropic", () => {
  const emptyRes = validateAndParseToolsJson("   ", "openai");
  assert.equal(emptyRes.ok, true);
  if (emptyRes.ok) {
    assert.equal(emptyRes.openAiTools.length, 0);
  }

  const badJson = validateAndParseToolsJson("[{bad", "openai");
  assert.equal(badJson.ok, false);

  const nonArray = validateAndParseToolsJson('{"name":"foo"}', "openai");
  assert.equal(nonArray.ok, false);
  if (!nonArray.ok) {
    assert.match(nonArray.error, /JSON array/);
  }

  const missingName = validateAndParseToolsJson('[{"type":"function","function":{}}]', "anthropic");
  assert.equal(missingName.ok, false);

  const valid = validateAndParseToolsJson(
    JSON.stringify([
      {
        type: "function",
        function: {
          name: "lookup_kv",
          description: "Lookup key",
          parameters: { type: "object", properties: { key: { type: "string" } } },
        },
      },
    ]),
    "anthropic",
  );
  assert.equal(valid.ok, true);
  if (valid.ok) {
    assert.equal(valid.anthropicTools.length, 1);
    assert.equal(valid.anthropicTools[0]?.name, "lookup_kv");
    assert.deepEqual(valid.anthropicTools[0]?.input_schema, {
      type: "object",
      properties: { key: { type: "string" } },
    });
  }
});

test("buildOpenAiChatPayload builds image_url, input_audio, and tools fields", () => {
  const res = buildOpenAiChatPayload({
    modelId: "qwen3-vl",
    history: [],
    userText: "Describe the image and audio clip.",
    attachments: [
      {
        kind: "image",
        dataUrl: "data:image/png;base64,iVBORw0KGgo=",
      },
      {
        kind: "audio",
        dataUrl: "data:audio/wav;base64,UklGRg==",
        audioFormat: "wav",
        base64Data: "UklGRg==",
      },
    ],
    params: {
      ...DEFAULT_CHAT_PARAMS,
      systemPrompt: "Be concise.",
      toolsEnabled: true,
    },
  });

  assert.equal(res.ok, true);
  if (!res.ok) {
    return;
  }
  assert.equal(res.payload.model, "qwen3-vl");
  assert.equal(res.payload.messages[0]?.role, "system");
  const userContent = res.payload.messages[1]?.content;
  assert.ok(Array.isArray(userContent));
  assert.deepEqual(userContent[0], { type: "text", text: "Describe the image and audio clip." });
  assert.deepEqual(userContent[1], {
    type: "image_url",
    image_url: { url: "data:image/png;base64,iVBORw0KGgo=" },
  });
  assert.deepEqual(userContent[2], {
    type: "input_audio",
    input_audio: { data: "UklGRg==", format: "wav" },
  });
  assert.ok(Array.isArray(res.payload.tools));
  assert.equal(res.payload.tools.length, 1);
});

test("buildAnthropicMessagesPayload extracts base64 images, converts tools, and rejects audio", () => {
  const audioRejected = buildAnthropicMessagesPayload({
    modelId: "qwen3-8b",
    history: [],
    userText: "Listen",
    attachments: [
      {
        kind: "audio",
        dataUrl: "data:audio/mp3;base64,SUQz",
        audioFormat: "mp3",
        base64Data: "SUQz",
      },
    ],
    params: { ...DEFAULT_CHAT_PARAMS, apiMode: "anthropic" },
  });
  assert.equal(audioRejected.ok, false);

  const built = buildAnthropicMessagesPayload({
    modelId: "qwen3-vl",
    history: [],
    userText: "Inspect image",
    attachments: [
      {
        kind: "image",
        dataUrl: "data:image/jpeg;base64,/9j/4AAQ",
      },
    ],
    params: {
      ...DEFAULT_CHAT_PARAMS,
      apiMode: "anthropic",
      systemPrompt: "You are helpful.",
      toolsEnabled: true,
    },
  });
  assert.equal(built.ok, true);
  if (!built.ok) {
    return;
  }
  assert.equal(built.payload.system, "You are helpful.");
  assert.equal(built.payload.stream, true);
  assert.ok(Array.isArray(built.payload.tools));
  assert.equal(built.payload.tools[0]?.name, "get_weather");
  const userContent = built.payload.messages[0]?.content;
  assert.ok(Array.isArray(userContent));
  assert.deepEqual(userContent[1], {
    type: "image",
    source: { media_type: "image/jpeg", data: "/9j/4AAQ" },
  });
});

test("parseOpenAiStreamChunk decodes content, reasoning, tool_calls, and cached usage", () => {
  const chunk = parseOpenAiStreamChunk(
    JSON.stringify({
      choices: [
        {
          delta: {
            reasoning_content: "thinking...",
            content: "answer",
            tool_calls: [
              {
                index: 0,
                id: "call_1",
                function: { name: "get_weather", arguments: '{"city":' },
              },
            ],
          },
          finish_reason: "tool_calls",
        },
      ],
      usage: {
        prompt_tokens: 24,
        completion_tokens: 9,
        prompt_tokens_details: { cached_tokens: 16 },
      },
    }),
  );
  assert.ok(chunk);
  assert.equal(chunk.reasoningDelta, "thinking...");
  assert.equal(chunk.contentDelta, "answer");
  assert.equal(chunk.finishReason, "tool_calls");
  assert.deepEqual(chunk.usage, {
    promptTokens: 24,
    completionTokens: 9,
    cachedTokens: 16,
  });
  assert.deepEqual(chunk.toolCallDeltas, [
    { index: 0, id: "call_1", name: "get_weather", argumentsDelta: '{"city":' },
  ]);
});

test("parseAnthropicStreamEvent handles thinking, text, tool_use, usage, and message_stop over SSE", async () => {
  const sseLines = [
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":18,"output_tokens":0}}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan step "}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Checking weather. "}}\n\n',
    'event: content_block_start\ndata: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_9","name":"get_weather","input":{}}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"city\\":\\""}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"Tokyo\\"}"}}\n\n',
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":31}}\n\n',
    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
  ].join("");

  const stream = new ReadableStream({
    start(ctrl) {
      ctrl.enqueue(new TextEncoder().encode(sseLines));
      ctrl.close();
    },
  });

  let reasoning = "";
  let text = "";
  let toolCalls = [];
  let inputTokens = null;
  let outputTokens = null;
  let stopReason;
  let sawStop = false;

  await streamSseEvents(new Response(stream, { status: 200 }), (rawData, eventName) => {
    const chunk = parseAnthropicStreamEvent(rawData, eventName);
    if (!chunk) {
      return;
    }
    if (chunk.reasoningDelta) {
      reasoning += chunk.reasoningDelta;
    }
    if (chunk.contentDelta) {
      text += chunk.contentDelta;
    }
    if (chunk.toolCallDeltas) {
      toolCalls = mergeToolCallDeltas(toolCalls, chunk.toolCallDeltas);
    }
    if (chunk.usage?.promptTokens != null) {
      inputTokens = chunk.usage.promptTokens;
    }
    if (chunk.usage?.completionTokens != null) {
      outputTokens = chunk.usage.completionTokens;
    }
    if (chunk.finishReason) {
      stopReason = chunk.finishReason;
    }
    if (chunk.isMessageStop) {
      sawStop = true;
    }
  });

  assert.equal(reasoning, "plan step ");
  assert.equal(text, "Checking weather. ");
  assert.deepEqual(toolCalls, [
    { index: 2, id: "toolu_9", name: "get_weather", argumentsJson: '{"city":"Tokyo"}' },
  ]);
  assert.equal(inputTokens, 18);
  assert.equal(outputTokens, 31);
  assert.equal(stopReason, "tool_use");
  assert.equal(sawStop, true);
});

test("buildEquivalentCurlCommand targets /v1/messages when apiMode is anthropic", () => {
  const curl = buildEquivalentCurlCommand({
    endpointBase: "http://127.0.0.1:18100",
    modelId: "qwen3-8b",
    params: {
      ...DEFAULT_CHAT_PARAMS,
      apiMode: "anthropic",
      toolsEnabled: true,
    },
    samplePrompt: "Weather in Tokyo?",
  });
  assert.match(curl, /\/v1\/messages/);
  assert.match(curl, /anthropic-version: 2023-06-01/);
  assert.match(curl, /get_weather/);
});
