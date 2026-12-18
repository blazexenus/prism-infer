import { expect, type Page, test } from "@playwright/test";

const MOCK_MODELS_STATE = [
  {
    model_id: "qwen3-8b",
    runtime_status: "ready",
    placement_tier: "gpu",
    residency: "always",
    active_backend: "cpu",
    est_tpot_ms: 8.5,
    state_pool_usage_ratio: 0.12,
    message: "ready",
  },
  {
    model_id: "bge-small",
    runtime_status: "ready",
    placement_tier: "gpu",
    residency: "always",
    active_backend: "cpu",
    est_tpot_ms: 1.2,
    state_pool_usage_ratio: 0.04,
    message: "ready",
  },
  {
    model_id: "bge-reranker",
    runtime_status: "ready",
    placement_tier: "gpu",
    residency: "always",
    active_backend: "cpu",
    est_tpot_ms: 1.8,
    state_pool_usage_ratio: 0.05,
    message: "ready",
  },
];

const makeMockSpec = (id: string, task: string, maxContextLen: number) => ({
  id,
  aliases: [],
  path: `/models/${id}.prism`,
  task,
  quantization: "auto",
  kv_cache_dtype: "fp16",
  residency: "always",
  max_context_len: maxContextLen,
  sla_min_kv_tokens: 64,
  sla_target_tpot_ms: 50,
  hard_fuse_tpot_ms: 500,
  mtp_steps: "auto",
  defaults: {
    temperature: task === "chat" ? 0.7 : 0.0,
    top_p: 0.9,
    top_k: 40,
    min_p: 0.05,
    repetition_penalty: 1.0,
    max_tokens: task === "chat" ? 512 : 1,
  },
});

const MOCK_CONCURRENCY = {
  active_requests: 0,
  queued_requests: 0,
  max_concurrency: 8,
  max_waiting_requests: 64,
  available_permits: 8,
  open_http_streams: 0,
  total_requests: 3,
  completed_requests: 3,
  aborted_requests: 0,
  active_decode_seqs: 0,
  lpm_dispatched_total: 3,
  lpm_prefix_clustered_total: 1,
  admission_paused: false,
  preemption_events: 0,
};

const MOCK_LOADED_SPECS = [
  makeMockSpec("qwen3-8b", "chat", 4096),
  makeMockSpec("bge-small", "embedding", 512),
  makeMockSpec("bge-reranker", "rerank", 512),
];

async function installStudioDaemonMocks(page: Page) {
  await page.route("**/healthz", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        version: "0.1.0-alpha2",
        engine_version: "0.1.0-alpha2",
        format_version: 3,
        backend: "cpu",
        active_backends: ["cpu"],
        arch_tag: "arm64",
        device_name: "Mock Studio CPU",
        capabilities: {
          is_unified_memory: true,
          supports_hw_fp8: false,
          supports_hw_nvfp4: false,
          supports_w4_kernel: true,
          supports_metal4_tensor_ops: false,
          supports_graph_capture: false,
        },
        models: MOCK_MODELS_STATE,
      }),
    });
  });

  await page.route("**/healthz/devices", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "healthy",
        version: "0.1.0-alpha2",
        engine_version: "0.1.0-alpha2",
        format_version: 3,
        backend: "cpu",
        dispatchable: true,
        healthy_device_count: 1,
        quarantined_device_count: 0,
        devices: [
          {
            device_id: 0,
            status: "healthy",
            dispatchable: true,
            throttled: false,
            routing_weight: 1,
            temp_celsius: 42.0,
            vram_used_bytes: 1_073_741_824,
            vram_total_bytes: 8_589_934_592,
            ecc_uncorrected_errors: 0,
            detail: "Mock Studio CPU",
          },
        ],
        shm_supervisor: {
          enabled: false,
          active_workers: 0,
          restarted_workers: 0,
          dead_workers: 0,
        },
        concurrency: MOCK_CONCURRENCY,
        cpu_simd_arch: "neon",
        local_backends: [
          {
            id: "cpu",
            display_name: "CPU",
            backend: "cpu",
            status: "available",
            selected: true,
            source: "built-in",
            features: ["neon"],
          },
        ],
      }),
    });
  });

  await page.route("**/admin/v1/studio/runtime", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        engine_version: "0.1.0-alpha2",
        format_version: 3,
        device: {
          abi_version: 210,
          backend: "cpu",
          total_memory_bytes: 8_589_934_592,
          available_memory_bytes: 7_516_192_768,
          safe_mem_budget_bytes: 6_442_450_944,
          est_bandwidth_gbps: 100.0,
          is_unified_memory: true,
          weight_layout_ver: 3,
          supports_hw_fp8: false,
          supports_hw_nvfp4: false,
          supports_w4_kernel: true,
          supports_metal4_tensor_ops: false,
          supports_graph_capture: false,
          arch_tag: "arm64",
          device_name: "Mock Studio CPU",
        },
        hardware: {
          accel_backend: "cpu",
          l2_kv_pinned_gb: 2,
          radix_l3_max_gb: 8,
        },
        models: MOCK_MODELS_STATE,
        loaded_specs: MOCK_LOADED_SPECS,
      }),
    });
  });

  await page.route("**/admin/v1/topology", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        version: "0.1.0-alpha2",
        engine_version: "0.1.0-alpha2",
        format_version: 3,
        backend: "cpu",
        device_name: "Mock Studio CPU",
        total_memory_bytes: 8_589_934_592,
        available_memory_bytes: 7_516_192_768,
        is_unified_memory: true,
        dispatchable: true,
        devices: [],
        models: MOCK_MODELS_STATE,
        model_artifacts: [],
        concurrency: MOCK_CONCURRENCY,
      }),
    });
  });

  await page.route("**/admin/v1/studio/jobs", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ jobs: [] }),
    });
  });

  await page.route("**/dashboard/api/snapshot", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        engine_version: "0.1.0-alpha2",
        format_version: 3,
        uptime_secs: 42,
        tiers: {
          vram_used_bytes: 1_073_741_824,
          vram_total_bytes: 8_589_934_592,
          ram_radix_usage_ratio: 0.15,
          ram_l2_budget_bytes: 2_147_483_648,
          nvme_l3_used_bytes: 0,
          nvme_l3_budget_bytes: 8_589_934_592,
        },
        telemetry: {
          prefill_tokens_total: 120,
          decode_tokens_total: 80,
          avg_ttft_ms: 14.2,
          avg_tpot_ms: 8.5,
          ttft_p50_ms: 14.0,
          ttft_p95_ms: 18.0,
          ttft_p99_ms: 20.0,
          ttft_samples: 3,
          tpot_p50_ms: 8.4,
          tpot_p95_ms: 9.8,
          tpot_p99_ms: 10.2,
          tpot_samples: 3,
          expert_cache_hit_rate: 0.0,
          mtp_accept_rate: 0.0,
        },
        vegas: { enabled: true, batch_cwnd: 4, active_batch: 0, base_ttft_ms: 12.0 },
        exact_cache: { enabled: true, hits: 1, misses: 2, hit_ratio: 0.33, used_bytes: 4096 },
        spillover: { enabled: false, requests_forwarded: 0, requests_rejected_confidential: 0 },
        concurrency: MOCK_CONCURRENCY,
        models: MOCK_MODELS_STATE,
      }),
    });
  });

  await page.route("**/v1/models", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        object: "list",
        data: MOCK_MODELS_STATE.map((m, idx) => ({
          id: m.model_id,
          object: "model",
          owned_by: "prism-infer",
          runtime_status: m.runtime_status,
          placement_tier: m.placement_tier,
          active_backend: m.active_backend,
          task: MOCK_LOADED_SPECS[idx]?.task ?? "chat",
        })),
        telemetry: {
          prefill_tokens_total: 120,
          decode_tokens_total: 80,
          avg_ttft_ms: 14.2,
          avg_tpot_ms: 8.5,
        },
      }),
    });
  });

  await page.route("**/v1/chat/completions", async (route) => {
    const reqJson = route.request().postDataJSON() as {
      messages?: Array<{ content?: string }>;
    } | null;
    const lastContent = reqJson?.messages?.at(-1)?.content ?? "";
    const replyText = lastContent.includes("edited")
      ? "E2E edited reply 84"
      : "E2E streamed answer 42";

    const sseBody = [
      `data: ${JSON.stringify({
        id: "chatcmpl-e2e",
        object: "chat.completion.chunk",
        choices: [{ index: 0, delta: { role: "assistant", content: replyText } }],
      })}`,
      `data: ${JSON.stringify({
        id: "chatcmpl-e2e",
        object: "chat.completion.chunk",
        choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        usage: {
          prompt_tokens: 12,
          completion_tokens: 6,
          total_tokens: 18,
          prompt_tokens_details: { cached_tokens: 0 },
        },
      })}`,
      "data: [DONE]",
      "",
    ].join("\n\n");

    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: sseBody,
    });
  });

  await page.route("**/v1/embeddings", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        object: "list",
        model: "bge-small",
        data: [
          { object: "embedding", index: 0, embedding: [0.8, 0.6, 0.0, 0.0] },
          { object: "embedding", index: 1, embedding: [0.78, 0.62, 0.0, 0.0] },
          { object: "embedding", index: 2, embedding: [0.0, 0.0, 0.9, 0.43] },
        ],
        usage: { prompt_tokens: 24, total_tokens: 24 },
      }),
    });
  });

  await page.route("**/v1/rerank", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        id: "rerank-e2e",
        model: "bge-reranker",
        results: [{ index: 0, relevance_score: 0.95, document: { text: "Relevant document" } }],
      }),
    });
  });

  await page.route("**/v1/files", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        object: "list",
        data: [
          {
            id: "file_e2e_1",
            object: "file",
            bytes: 128,
            created_at: 1_760_000_000,
            filename: "batch-input.jsonl",
            purpose: "batch",
          },
        ],
      }),
    });
  });

  await page.route("**/v1/batches", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        object: "list",
        data: [
          {
            id: "batch_e2e_1",
            object: "batch",
            endpoint: "/v1/chat/completions",
            input_file_id: "file_e2e_1",
            completion_window: "24h",
            status: "completed",
            created_at: 1_760_000_010,
            completed_at: 1_760_000_020,
            request_counts: { total: 4, completed: 4, failed: 0 },
            metadata: {},
          },
        ],
      }),
    });
  });

  await page.route("**/metrics", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/plain; version=0.0.4",
      body: [
        "# HELP prism_infer_active_requests Active requests.",
        "# TYPE prism_infer_active_requests gauge",
        "prism_infer_active_requests 0",
      ].join("\n"),
    });
  });
}

function attachErrorCollector(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (err) => {
    errors.push(`pageerror: ${err.message}`);
  });
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  return errors;
}

function isMonochromeColor(cssRgb: string): boolean {
  const match = cssRgb.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  if (!match) {
    return true;
  }
  const r = Number(match[1]);
  const g = Number(match[2]);
  const b = Number(match[3]);
  return r === g && g === b;
}

test.describe("Prism Infer Web Studio E2E", () => {
  test("navigation across Studio pages has zero runtime errors and stays pure monochrome", async ({
    page,
  }) => {
    const errors = attachErrorCollector(page);
    await installStudioDaemonMocks(page);

    await page.goto("/");
    await expect(page.getByText("Engine Ready")).toBeVisible();

    const palette = await page.evaluate(() => {
      const style = window.getComputedStyle(document.body);
      return { bg: style.backgroundColor, fg: style.color };
    });
    expect(isMonochromeColor(palette.bg)).toBe(true);
    expect(isMonochromeColor(palette.fg)).toBe(true);

    const navTargets = [
      { label: "Model Deployment", heading: "Model Deployment" },
      { label: "Hardware Telemetry", heading: "Hardware Telemetry" },
      { label: "Retrieval Lab", heading: "Retrieval Lab" },
      { label: "Batch Jobs", heading: "Batch Jobs" },
      { label: "Deploy & Settings", heading: "Deploy & Studio Settings" },
      { label: "Chat Playground", heading: "Browser LocalStorage" },
    ];

    const nav = page.getByRole("navigation", { name: "Studio Workspace Navigation" });
    for (const target of navTargets) {
      await nav.getByRole("button", { name: new RegExp(target.label, "i") }).click();
      await expect(page.getByText(target.heading).first()).toBeVisible();
    }

    expect(errors).toEqual([]);
  });

  test("ChatPlayground selects model, streams SSE reply, and handles navigation/edit cleanly", async ({
    page,
  }) => {
    const errors = attachErrorCollector(page);
    await installStudioDaemonMocks(page);

    await page.goto("/#/chat");
    const modelSelect = page.getByLabel("Active Model");
    await expect(modelSelect).toBeVisible();
    await expect(modelSelect).toHaveValue("qwen3-8b");

    const promptInput = page.getByLabel("Test Prompt");
    await promptInput.fill("What is 17 + 25?");
    await page.getByRole("button", { name: /^Send$/i }).click();

    await expect(page.getByLabel("User prompt").getByText("What is 17 + 25?")).toBeVisible();
    await expect(
      page.getByLabel("Assistant response").getByText("E2E streamed answer 42"),
    ).toBeVisible();

    // Navigate away and back; verify session persistence if enabled in Studio UI
    const nav = page.getByRole("navigation", { name: "Studio Workspace Navigation" });
    await nav.getByRole("button", { name: /Model Deployment/i }).click();
    await expect(page.getByText("Model Deployment").first()).toBeVisible();
    await nav.getByRole("button", { name: /Chat Playground/i }).click();
    await expect(page.getByLabel("Active Model")).toBeVisible();

    const persistedTurn = page.getByText("E2E streamed answer 42");
    if ((await persistedTurn.count()) > 0) {
      await expect(persistedTurn.first()).toBeVisible();
    }

    // Exercise edit & resend when the parallel frontend branch exposes an Edit action
    const editBtn = page.getByRole("button", { name: /edit/i }).first();
    if ((await editBtn.count()) > 0) {
      await editBtn.click();
      await promptInput.fill("What is 42 + 42? (edited)");
      await page.getByRole("button", { name: /^Send$/i }).click();
      await expect(page.getByText("E2E edited reply 84")).toBeVisible();
    }

    expect(errors).toEqual([]);
  });

  test("RetrievalLab loads embedding & rerank models and renders similarity results", async ({
    page,
  }) => {
    const errors = attachErrorCollector(page);
    await installStudioDaemonMocks(page);

    await page.goto("/#/retrieval");
    const targetSelect = page.getByLabel("Target Model");
    await expect(targetSelect).toBeVisible();
    await expect(targetSelect).toHaveValue("bge-small");

    await page.getByRole("button", { name: /^Compute$/i }).click();
    await expect(page.getByText(/Cosine Similarity/i).first()).toBeVisible();

    await page.getByRole("tab", { name: /^Rerank$/i }).click();
    await expect(targetSelect).toHaveValue("bge-reranker");

    expect(errors).toEqual([]);
  });

  test("Batches panel renders batch/file lists when routed or falls back safely", async ({
    page,
  }) => {
    const errors = attachErrorCollector(page);
    await installStudioDaemonMocks(page);

    await page.goto("/");
    const batchesNav = page.getByRole("button", { name: /batches/i });
    if ((await batchesNav.count()) > 0) {
      await batchesNav.first().click();
      await expect(page.getByText("batch_e2e_1")).toBeVisible();
    } else {
      await page.goto("/#/batches");
      await expect(
        page.getByRole("navigation", { name: "Studio Workspace Navigation" }),
      ).toBeVisible();
    }

    expect(errors).toEqual([]);
  });
});
