import assert from "node:assert/strict";
import test from "node:test";
import {
  CHAT_TASK_KINDS,
  filterModelListItems,
  filterSelectableModels,
  formatSelectableModelLabel,
  hasLegacyUntypedModels,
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

test("filterModelListItems filters by ModelListItem.task and degrades gracefully when task is omitted", () => {
  const items = [
    {
      id: "qwen3-chat",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "ready",
      placement_tier: "optimal",
      active_backend: "metal",
      task: "chat",
    },
    {
      id: "qwen3-vl",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "sleeping",
      placement_tier: "fused",
      active_backend: "metal",
      task: "chat_multimodal",
    },
    {
      id: "bge-embed",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "ready",
      placement_tier: "optimal",
      active_backend: "cpu",
      task: "embedding",
    },
    {
      id: "bge-rerank",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "sleeping",
      placement_tier: "fused",
      active_backend: "cpu",
      task: "rerank",
    },
    {
      id: "failed-chat",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "failed",
      placement_tier: "fused",
      active_backend: "cpu",
      task: "chat",
    },
    {
      id: "legacy-no-task",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "ready",
      placement_tier: "optimal",
      active_backend: "metal",
      task: null,
    },
    {
      id: "legacy-omitted-task",
      object: "model",
      owned_by: "prism-infer",
      runtime_status: "sleeping",
      placement_tier: "degraded_ram",
      active_backend: "cpu",
    },
  ];

  const chatItems = filterModelListItems(items, CHAT_TASK_KINDS);
  assert.deepEqual(
    chatItems.map((m) => m.id),
    ["qwen3-chat", "qwen3-vl", "legacy-no-task", "legacy-omitted-task"],
  );
  assert.equal(hasLegacyUntypedModels(chatItems), true);
  assert.deepEqual(
    chatItems.map((m) => formatSelectableModelLabel(m)),
    [
      "qwen3-chat",
      "qwen3-vl (on-demand)",
      "legacy-no-task (task unspecified)",
      "legacy-omitted-task (on-demand, task unspecified)",
    ],
  );

  const typedOnly = chatItems.filter((m) => Boolean(m.task));
  assert.equal(hasLegacyUntypedModels(typedOnly), false);

  const embedItems = filterModelListItems(items, ["embedding"]);
  assert.deepEqual(
    embedItems.map((m) => m.id),
    ["bge-embed", "legacy-no-task", "legacy-omitted-task"],
  );

  const rerankItems = filterModelListItems(items, ["rerank"]);
  assert.deepEqual(
    rerankItems.map((m) => m.id),
    ["bge-rerank", "legacy-no-task", "legacy-omitted-task"],
  );
});
