import type { BatchObject } from "@prism-infer/sdk";
import type { BadgeDot, BadgeVariant } from "@/shared/ui";

export type BatchEndpointOption =
  | "/v1/chat/completions"
  | "/v1/responses"
  | "/v1/messages"
  | "/v1/embeddings"
  | "/v1/rerank";

export const BATCH_ENDPOINT_OPTIONS: readonly {
  readonly value: BatchEndpointOption;
  readonly label: string;
}[] = [
  { value: "/v1/chat/completions", label: "/v1/chat/completions" },
  { value: "/v1/responses", label: "/v1/responses" },
  { value: "/v1/messages", label: "/v1/messages" },
  { value: "/v1/embeddings", label: "/v1/embeddings" },
  { value: "/v1/rerank", label: "/v1/rerank" },
];

export const ACTIVE_BATCH_STATUSES = new Set(["validating", "in_progress", "cancelling"]);

export function isActiveBatchStatus(status: string): boolean {
  return ACTIVE_BATCH_STATUSES.has(status);
}

export function isCancellableBatchStatus(status: string): boolean {
  return status === "validating" || status === "in_progress";
}

export function getBatchStatusBadgeStyle(status: string): {
  variant: BadgeVariant;
  dot: BadgeDot;
  label: string;
} {
  switch (status) {
    case "completed":
      return { variant: "solid", dot: "solid", label: "Completed" };
    case "validating":
      return { variant: "dashed", dot: "ring", label: "Validating" };
    case "in_progress":
      return { variant: "dashed", dot: "ring", label: "In Progress" };
    case "cancelling":
      return { variant: "double", dot: "ring", label: "Cancelling" };
    case "failed":
    case "expired":
      return { variant: "double", dot: "none", label: status === "expired" ? "Expired" : "Failed" };
    case "cancelled":
      return { variant: "muted", dot: "none", label: "Cancelled" };
    default:
      return { variant: "outline", dot: "none", label: status };
  }
}

export function formatUnixSeconds(unixSecs?: number | null): string {
  if (typeof unixSecs !== "number" || !Number.isFinite(unixSecs) || unixSecs <= 0) {
    return "--";
  }
  return new Date(unixSecs * 1000).toLocaleString();
}

export function computeBatchProgressPercent(batch: BatchObject): number {
  const { total, completed, failed } = batch.request_counts;
  if (total <= 0) {
    return batch.status === "completed" ? 100 : 0;
  }
  return Math.max(0, Math.min(100, Math.round(((completed + failed) / total) * 100)));
}

export function buildSampleBatchJsonl(endpoint: BatchEndpointOption, modelId = "qwen3"): string {
  const effectiveModel = modelId.trim() || "qwen3";
  switch (endpoint) {
    case "/v1/embeddings":
      return [
        JSON.stringify({
          custom_id: "req-1",
          method: "POST",
          url: "/v1/embeddings",
          body: { model: effectiveModel, input: "PagedAttention KV cache layout" },
        }),
        JSON.stringify({
          custom_id: "req-2",
          method: "POST",
          url: "/v1/embeddings",
          body: { model: effectiveModel, input: "Prefix Radix tree sharing" },
        }),
      ].join("\n");
    case "/v1/rerank":
      return JSON.stringify({
        custom_id: "req-1",
        method: "POST",
        url: "/v1/rerank",
        body: {
          model: effectiveModel,
          query: "radix prefix cache",
          documents: ["KV prefix caching reduces TTFT.", "Unrelated weather text."],
          top_n: 2,
        },
      });
    case "/v1/messages":
      return JSON.stringify({
        custom_id: "req-1",
        method: "POST",
        url: "/v1/messages",
        body: {
          model: effectiveModel,
          max_tokens: 128,
          messages: [{ role: "user", content: "Summarize batch inference in one sentence." }],
        },
      });
    case "/v1/responses":
      return JSON.stringify({
        custom_id: "req-1",
        method: "POST",
        url: "/v1/responses",
        body: {
          model: effectiveModel,
          input: "Summarize batch inference in one sentence.",
          max_output_tokens: 128,
        },
      });
    default:
      return [
        JSON.stringify({
          custom_id: "req-1",
          method: "POST",
          url: "/v1/chat/completions",
          body: {
            model: effectiveModel,
            messages: [{ role: "user", content: "List 3 benefits of prefix KV caching." }],
            max_tokens: 128,
            temperature: 0,
          },
        }),
        JSON.stringify({
          custom_id: "req-2",
          method: "POST",
          url: "/v1/chat/completions",
          body: {
            model: effectiveModel,
            messages: [{ role: "user", content: "Explain FP8 KV cache in 2 sentences." }],
            max_tokens: 128,
            temperature: 0,
          },
        }),
      ].join("\n");
  }
}

/** Validate non-empty JSONL lines client-side before uploading to `/v1/files`. */
export function validateJsonlLines(
  raw: string,
): { ok: true; lineCount: number } | { ok: false; error: string } {
  const lines = raw.split(/\r?\n/);
  let count = 0;
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i]?.trim() ?? "";
    if (!trimmed) {
      continue;
    }
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        return { ok: false, error: `Line ${i + 1}: expected a JSON object.` };
      }
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      return { ok: false, error: `Line ${i + 1}: invalid JSON (${detail}).` };
    }
    count += 1;
  }
  if (count === 0) {
    return { ok: false, error: "JSONL payload must contain at least one JSON request line." };
  }
  return { ok: true, lineCount: count };
}
