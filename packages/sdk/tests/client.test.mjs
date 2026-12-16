import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import test from "node:test";
import { createPrismClient } from "../src/index.ts";

async function readJsonBody(req) {
  const chunks = [];
  for await (const chunk of req) {
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

test("SDK sends requests to the configured server and preserves explicit headers", { timeout: 5000 }, async (t) => {
  const received = [];
  const server = createServer((req, res) => {
    received.push([req.method, req.url, req.headers.authorization]);
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ data: [] }));
  });
  t.after(() => server.close());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  for (const [apiKey, headers] of [[" fixture ", {}], ["ignored", { Authorization: "test-scope" }], [" ", {}]]) {
    const client = createPrismClient({ baseUrl, apiKey, headers });
    const { data, error } = await client.GET("/v1/models");
    assert.equal(error, undefined);
    assert.deepEqual(data, { data: [] });
  }
  assert.deepEqual(received, [
    ["GET", "/v1/models", "Bearer fixture"],
    ["GET", "/v1/models", "test-scope"],
    ["GET", "/v1/models", undefined],
  ]);
});

test("SDK POST /v1/chat/completions sends tool_choice and decodes response DTO", { timeout: 5000 }, async (t) => {
  const captured = [];
  const server = createServer(async (req, res) => {
    const body = await readJsonBody(req);
    captured.push({ method: req.method, url: req.url, contentType: req.headers["content-type"], body });
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        id: "chatcmpl-1",
        object: "chat.completion",
        created: 1700000000,
        model: body.model,
        choices: [
          {
            index: 0,
            finish_reason: "tool_calls",
            message: {
              role: "assistant",
              content: "",
              tool_calls: [
                {
                  id: "call_1",
                  type: "function",
                  function: { name: "get_weather", arguments: "{\"city\":\"Tokyo\"}" },
                },
              ],
            },
          },
        ],
        usage: {
          prompt_tokens: 18,
          completion_tokens: 9,
          total_tokens: 27,
        },
      }),
    );
  });
  t.after(() => server.close());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const client = createPrismClient({ baseUrl, apiKey: "infer-key" });

  const namedChoice = { type: "function", function: { name: "get_weather" } };
  const tools = [
    {
      type: "function",
      function: {
        name: "get_weather",
        parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
      },
    },
  ];

  const first = await client.POST("/v1/chat/completions", {
    body: {
      model: "qwen3.5-4b",
      messages: [{ role: "user", content: "Weather in Tokyo?" }],
      tools,
      tool_choice: namedChoice,
      max_tokens: 32,
      temperature: 0,
    },
  });
  assert.equal(first.error, undefined);
  assert.equal(first.data?.choices[0]?.finish_reason, "tool_calls");
  assert.equal(first.data?.choices[0]?.message.tool_calls?.[0]?.function.name, "get_weather");

  const second = await client.POST("/v1/chat/completions", {
    body: {
      model: "qwen3.5-4b",
      messages: [{ role: "user", content: "Weather in Tokyo?" }],
      tools,
      tool_choice: "required",
    },
  });
  assert.equal(second.error, undefined);
  assert.equal(captured.length, 2);
  assert.equal(captured[0].method, "POST");
  assert.equal(captured[0].url, "/v1/chat/completions");
  assert.match(captured[0].contentType, /^application\/json/);
  assert.deepEqual(captured[0].body.tool_choice, namedChoice);
  assert.equal(captured[1].body.tool_choice, "required");
});

test("SDK POST /v1/messages sends Anthropic headers, thinking, and tool_choice", { timeout: 5000 }, async (t) => {
  let seen = null;
  const server = createServer(async (req, res) => {
    const body = await readJsonBody(req);
    seen = {
      method: req.method,
      url: req.url,
      apiKey: req.headers["x-api-key"],
      anthropicVersion: req.headers["anthropic-version"],
      body,
    };
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: body.model,
        content: [{ type: "text", text: "ok" }],
        stop_reason: "end_turn",
        stop_sequence: null,
        usage: { input_tokens: 14, output_tokens: 2 },
      }),
    );
  });
  t.after(() => server.close());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const client = createPrismClient({
    baseUrl,
    headers: { "x-api-key": "anth-secret", "anthropic-version": "2023-06-01" },
  });

  const { data, error } = await client.POST("/v1/messages", {
    body: {
      model: "qwen3.5-4b",
      system: "Be concise.",
      messages: [{ role: "user", content: "Ping" }],
      max_tokens: 64,
      thinking: { type: "enabled", budget_tokens: 128 },
      tools: [{ name: "lookup", input_schema: { type: "object" } }],
      tool_choice: { type: "tool", name: "lookup", disable_parallel_tool_use: true },
    },
  });
  assert.equal(error, undefined);
  assert.equal(data?.type, "message");
  assert.equal(data?.stop_reason, "end_turn");
  assert.equal(data?.usage.input_tokens, 14);
  assert.equal(seen?.method, "POST");
  assert.equal(seen?.url, "/v1/messages");
  assert.equal(seen?.apiKey, "anth-secret");
  assert.equal(seen?.anthropicVersion, "2023-06-01");
  assert.deepEqual(seen?.body.thinking, { type: "enabled", budget_tokens: 128 });
  assert.deepEqual(seen?.body.tool_choice, {
    type: "tool",
    name: "lookup",
    disable_parallel_tool_use: true,
  });
});

test("SDK exposes typed ApiErrorEnvelope DTO on 401/403/400 responses", { timeout: 5000 }, async (t) => {
  const server = createServer((req, res) => {
    if (req.url === "/v1/models" && !req.headers.authorization) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          error: {
            type: "authentication_error",
            code: "missing_api_key",
            message: "missing Bearer or x-api-key credential",
          },
        }),
      );
      return;
    }
    if (req.url === "/v1/files" && req.headers["x-prism-no-disk-cache"] === "true") {
      res.writeHead(403, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          error: {
            type: "confidential_policy_error",
            code: "confidential_disk_write_blocked",
            message: "cannot persist batch file to disk when X-Prism-No-Disk-Cache=true",
          },
        }),
      );
      return;
    }
    res.writeHead(400, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        error: {
          type: "invalid_request_error",
          code: "invalid_tool_choice",
          message: "tool_choice='required' requires non-empty tools",
        },
      }),
    );
  });
  t.after(() => server.close());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const client = createPrismClient({ baseUrl });

  const unauth = await client.GET("/v1/models");
  assert.equal(unauth.data, undefined);
  assert.equal(unauth.response.status, 401);
  assert.deepEqual(unauth.error, {
    error: {
      type: "authentication_error",
      code: "missing_api_key",
      message: "missing Bearer or x-api-key credential",
    },
  });

  const forbidden = await client.POST("/v1/files", {
    headers: { "X-Prism-No-Disk-Cache": "true" },
    body: { filename: "jobs.jsonl", purpose: "batch", content: "{}" },
  });
  assert.equal(forbidden.data, undefined);
  assert.equal(forbidden.response.status, 403);
  assert.equal(forbidden.error?.error.code, "confidential_disk_write_blocked");

  const badReq = await client.POST("/v1/chat/completions", {
    body: {
      model: "qwen3.5-4b",
      messages: [{ role: "user", content: "hi" }],
      tool_choice: "required",
    },
  });
  assert.equal(badReq.data, undefined);
  assert.equal(badReq.response.status, 400);
  assert.equal(badReq.error?.error.type, "invalid_request_error");
  assert.equal(badReq.error?.error.code, "invalid_tool_choice");
});

test("SDK supports SSE streaming responses with audit headers", { timeout: 5000 }, async (t) => {
  const server = createServer(async (req, res) => {
    const body = await readJsonBody(req);
    assert.equal(body.stream, true);
    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      "X-Prism-Zeroized": "true",
      "X-Prism-Disk-Write-Bytes": "0",
      "X-Prism-Cache-Status": "bypass",
    });
    res.write("data: {\"id\":\"chatcmpl-s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"4\"}}]}\n\n");
    res.write("data: {\"id\":\"chatcmpl-s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"2\"}}]}\n\n");
    res.end("data: [DONE]\n\n");
  });
  t.after(() => server.close());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const client = createPrismClient({ baseUrl, apiKey: "stream-key" });

  const { data, error, response } = await client.POST("/v1/chat/completions", {
    headers: { "X-Prism-No-Disk-Cache": "true" },
    body: {
      model: "qwen3.5-4b",
      messages: [{ role: "user", content: "17+25=?" }],
      stream: true,
      stream_options: { include_usage: true },
    },
    parseAs: "stream",
  });

  assert.equal(error, undefined);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("x-prism-zeroized"), "true");
  assert.equal(response.headers.get("x-prism-disk-write-bytes"), "0");
  assert.equal(response.headers.get("x-prism-cache-status"), "bypass");
  assert.ok(data instanceof ReadableStream);

  const reader = data.getReader();
  const decoder = new TextDecoder();
  let rawSse = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    rawSse += decoder.decode(value, { stream: true });
  }
  rawSse += decoder.decode();

  const dataLines = rawSse
    .split(/\r?\n/)
    .filter((line) => line.startsWith("data: "))
    .map((line) => line.slice(6));
  assert.equal(dataLines.at(-1), "[DONE]");
  const tokens = dataLines
    .slice(0, -1)
    .map((line) => JSON.parse(line).choices[0].delta.content)
    .join("");
  assert.equal(tokens, "42");
});
