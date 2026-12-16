import assert from "node:assert/strict";
import test from "node:test";
import {
  CHAT_TASK_KINDS,
  filterSelectableModels,
  formatSelectableModelLabel,
} from "../../entities/model/selectors.ts";
import {
  DEFAULT_DEPLOY_FORM,
  toModelSpec,
  validateMaxContextInput,
} from "../../features/model-manager/types.ts";

test("filterSelectableModels keeps ready and sleeping models filtered by task kind", () => {
  const models = [
    { model_id: "qwen-chat", runtime_status: "ready", placement_tier: "optimal" },
    { model_id: "qwen-vl", runtime_status: "sleeping", placement_tier: "fused" },
    { model_id: "bge-embed", runtime_status: "ready", placement_tier: "optimal" },
    { model_id: "bge-rerank", runtime_status: "sleeping", placement_tier: "fused" },
    { model_id: "broken-chat", runtime_status: "failed", placement_tier: "fused" },
    { model_id: "booting-chat", runtime_status: "starting", placement_tier: "optimal" },
    { model_id: "unspec-ready", runtime_status: "ready", placement_tier: "optimal" },
  ];

  const loadedSpecs = [
    {
      id: "qwen-chat",
      path: "/models/qwen-chat.gguf",
      task: "chat",
      quantization: "auto",
      residency: "always",
      kv_cache_dtype: "fp16",
      max_context_len: 0,
    },
    {
      id: "qwen-vl",
      path: "/models/qwen-vl.gguf",
      task: "chat_multimodal",
      quantization: "auto",
      residency: "on_demand",
      kv_cache_dtype: "fp16",
      max_context_len: 0,
    },
    {
      id: "bge-embed",
      path: "/models/bge-embed.gguf",
      task: "embedding",
      quantization: "auto",
      residency: "always",
      kv_cache_dtype: "fp16",
      max_context_len: 0,
    },
    {
      id: "bge-rerank",
      path: "/models/bge-rerank.gguf",
      task: "rerank",
      quantization: "auto",
      residency: "on_demand",
      kv_cache_dtype: "fp16",
      max_context_len: 0,
    },
    {
      id: "broken-chat",
      path: "/models/broken.gguf",
      task: "chat",
      quantization: "auto",
      residency: "always",
      kv_cache_dtype: "fp16",
      max_context_len: 0,
    },
    {
      id: "booting-chat",
      path: "/models/booting.gguf",
      task: "chat",
      quantization: "auto",
      residency: "always",
      kv_cache_dtype: "fp16",
      max_context_len: 0,
    },
  ];

  const chatModels = filterSelectableModels(models, loadedSpecs, CHAT_TASK_KINDS);
  assert.deepEqual(
    chatModels.map((m) => formatSelectableModelLabel(m)),
    ["qwen-chat", "qwen-vl (on-demand)", "unspec-ready"],
  );

  const embedModels = filterSelectableModels(models, loadedSpecs, ["embedding"]);
  assert.deepEqual(
    embedModels.map((m) => formatSelectableModelLabel(m)),
    ["bge-embed", "unspec-ready"],
  );

  const rerankModels = filterSelectableModels(models, loadedSpecs, ["rerank"]);
  assert.deepEqual(
    rerankModels.map((m) => formatSelectableModelLabel(m)),
    ["bge-rerank (on-demand)", "unspec-ready"],
  );
});

test("toModelSpec preserves max_context_len = 0 auto-fit default and validateMaxContextInput enforces rules", () => {
  assert.equal(DEFAULT_DEPLOY_FORM.maxContextLen, 0);

  const autoFitSpec = toModelSpec({
    ...DEFAULT_DEPLOY_FORM,
    modelId: "qwen3-8b",
    path: "/models/qwen3-8b.gguf",
  });
  assert.equal(autoFitSpec.max_context_len, 0);

  const explicitSpec = toModelSpec({
    ...DEFAULT_DEPLOY_FORM,
    modelId: "qwen3-8b",
    path: "/models/qwen3-8b.gguf",
    maxContextLen: 4096,
  });
  assert.equal(explicitSpec.max_context_len, 4096);

  assert.deepEqual(validateMaxContextInput("0"), { ok: true, value: 0 });
  assert.deepEqual(validateMaxContextInput("256"), { ok: true, value: 256 });
  assert.deepEqual(validateMaxContextInput("8192"), { ok: true, value: 8192 });
  assert.equal(validateMaxContextInput("").ok, false);
  assert.equal(validateMaxContextInput("128").ok, false);
  assert.equal(validateMaxContextInput("256.5").ok, false);
  assert.equal(validateMaxContextInput("-1").ok, false);
});
