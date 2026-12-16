import type {
  EngineRuntimeStatus,
  ModelTaskKind,
  PlacementTier,
  QuantizationMode,
  ResidencyMode,
} from "@prism-infer/sdk";

const RUNTIME_STATUS_LABELS: Record<EngineRuntimeStatus, string> = {
  starting: "Starting",
  ready: "Ready",
  sleeping: "Sleeping",
  failed: "Failed",
};

const PLACEMENT_TIER_LABELS: Record<PlacementTier, string> = {
  optimal: "Optimal (VRAM)",
  degraded_ram: "Degraded (RAM L2)",
  degraded_nvme: "Degraded (NVMe L3)",
  fused: "Fused (Overloaded)",
};

const QUANTIZATION_MODE_LABELS: Record<QuantizationMode, string> = {
  auto: "Auto",
  float: "FP16 / BF16",
  w8a16: "W8A16",
  w8_hadamard_auto: "W8 Hadamard",
  fp8_native: "FP8 Native",
  w4_hadamard: "W4 Hadamard",
  nvfp4_native: "NVFP4 Native",
  gguf_native: "GGUF Native",
};

const MODEL_TASK_LABELS: Record<ModelTaskKind, string> = {
  chat: "Chat",
  chat_multimodal: "Multimodal Chat",
  embedding: "Embedding",
  rerank: "Rerank",
};

const RESIDENCY_MODE_LABELS: Record<ResidencyMode, string> = {
  always: "Always Resident",
  on_demand: "On Demand",
};

/** Format engine model runtime lifecycle status. */
export function formatEngineRuntimeStatus(status: EngineRuntimeStatus): string {
  return RUNTIME_STATUS_LABELS[status];
}

/** Format 4-tier storage waterfall placement status. */
export function formatPlacementTier(tier: PlacementTier): string {
  return PLACEMENT_TIER_LABELS[tier];
}

/** Format quantization loading scheme label. */
export function formatQuantizationMode(mode: QuantizationMode): string {
  return QUANTIZATION_MODE_LABELS[mode];
}

/** Format model task category label. */
export function formatModelTaskKind(task: ModelTaskKind): string {
  return MODEL_TASK_LABELS[task];
}

/** Format model residency policy label. */
export function formatResidencyMode(residency: ResidencyMode): string {
  return RESIDENCY_MODE_LABELS[residency];
}
