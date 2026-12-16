import type {
  ModelPullSource,
  ModelSpec,
  ModelTaskKind,
  PrismSchemas,
  QuantizationMode,
  ResidencyMode,
} from "@prism-infer/sdk";

export type KvCacheDtype = PrismSchemas["KvCacheDtype"];

export interface DeployFormState {
  modelId: string;
  path: string;
  task: ModelTaskKind;
  quantization: QuantizationMode;
  residency: ResidencyMode;
  kvCacheDtype: KvCacheDtype;
  maxContextLen: number;
}

export const DEFAULT_DEPLOY_FORM: DeployFormState = {
  modelId: "",
  path: "",
  task: "chat",
  quantization: "auto",
  residency: "always",
  kvCacheDtype: "fp16",
  maxContextLen: 0,
};

export const TASK_OPTIONS: readonly { value: ModelTaskKind; label: string }[] = [
  { value: "chat", label: "Chat" },
  { value: "chat_multimodal", label: "Multimodal Chat" },
  { value: "embedding", label: "Embedding" },
  { value: "rerank", label: "Rerank" },
];

export const QUANT_OPTIONS: readonly { value: QuantizationMode; label: string }[] = [
  { value: "auto", label: "Auto" },
  { value: "float", label: "FP16 / BF16" },
  { value: "w8a16", label: "W8A16" },
  { value: "w8_hadamard_auto", label: "W8 Hadamard" },
  { value: "fp8_native", label: "FP8 Native" },
  { value: "w4_hadamard", label: "W4 Hadamard" },
  { value: "nvfp4_native", label: "NVFP4 Native" },
  { value: "gguf_native", label: "GGUF Native" },
];

export const RESIDENCY_OPTIONS: readonly { value: ResidencyMode; label: string }[] = [
  { value: "always", label: "Always Resident" },
  { value: "on_demand", label: "On Demand" },
];

export const KV_DTYPE_OPTIONS: readonly { value: KvCacheDtype; label: string }[] = [
  { value: "fp16", label: "FP16" },
  { value: "fp8", label: "FP8" },
  { value: "int8", label: "INT8" },
];

export const PULL_SOURCE_OPTIONS: readonly { value: ModelPullSource; label: string }[] = [
  { value: "model_scope", label: "ModelScope" },
  { value: "hf_mirror", label: "HF Mirror" },
  { value: "hugging_face", label: "HuggingFace" },
  { value: "offline_bundle", label: "Offline Bundle" },
];

export interface ParsedSdkError {
  readonly status: number;
  readonly code?: string;
  readonly message: string;
}

export function extractSdkError(error: unknown, response?: Response): ParsedSdkError {
  const status = response?.status ?? 500;
  if (
    typeof error === "object" &&
    error !== null &&
    "error" in error &&
    typeof error.error === "object" &&
    error.error !== null
  ) {
    const body = error.error as { message?: unknown; code?: unknown };
    const message =
      typeof body.message === "string" && body.message.trim()
        ? body.message
        : `Request failed with HTTP ${status}`;
    const code = typeof body.code === "string" ? body.code : `HTTP_${status}`;
    return { status, code, message };
  }
  if (error instanceof Error) {
    return { status, code: `HTTP_${status}`, message: error.message };
  }
  return { status, code: `HTTP_${status}`, message: `Request failed with HTTP ${status}` };
}

/** Validate max context input (`0` for auto-fit, or integer >= 256). */
export function validateMaxContextInput(
  raw: string,
): { ok: true; value: number } | { ok: false; error: string } {
  const trimmed = raw.trim();
  if (!trimmed || !/^\d+$/.test(trimmed)) {
    return {
      ok: false,
      error: "Max Context must be 0 (auto-fit) or an integer >= 256.",
    };
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed) || (parsed !== 0 && parsed < 256)) {
    return {
      ok: false,
      error: "Max Context must be 0 (auto-fit) or an integer >= 256.",
    };
  }
  return { ok: true, value: parsed };
}

export function toModelSpec(form: DeployFormState): ModelSpec {
  const normalizedContextLen =
    Number.isInteger(form.maxContextLen) && form.maxContextLen >= 0 ? form.maxContextLen : 0;
  return {
    id: form.modelId.trim(),
    path: form.path.trim(),
    task: form.task,
    quantization: form.quantization,
    residency: form.residency,
    kv_cache_dtype: form.kvCacheDtype,
    max_context_len: normalizedContextLen,
  };
}
