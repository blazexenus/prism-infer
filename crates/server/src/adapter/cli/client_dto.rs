//! Strongly typed HTTP client request/response DTOs for `prism` CLI.

use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, PlacementTier, PrismArtifactMetaJson, ReconcileModelState,
};
use serde::{Deserialize, Serialize};

use crate::domain::{
    ConcurrencySnapshot, DeviceHealthRecord, HealthzCapabilities, TelemetrySummaryDto,
};

#[derive(Debug, Clone, Default)]
pub struct ClientEnvelopeHeaders {
    pub cache_salt: Option<String>,
    pub no_disk_cache: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClientChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClientStreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatClientRequest {
    pub model: String,
    pub messages: Vec<ClientChatMessage>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<ClientStreamOptions>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatUsageClientDto {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatAssistantClientMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoiceClientDto {
    pub index: usize,
    pub message: ChatAssistantClientMessage,
    #[serde(default)]
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatClientResponse {
    pub id: String,
    pub model: String,
    pub choices: Vec<ChatChoiceClientDto>,
    pub usage: ChatUsageClientDto,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct ChatChunkDeltaDto {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct ChatChunkChoiceDto {
    pub delta: ChatChunkDeltaDto,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct ChatChunkDto {
    #[serde(default)]
    pub choices: Vec<ChatChunkChoiceDto>,
    #[serde(default)]
    pub usage: Option<ChatUsageClientDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthzCapabilitiesClientDto {
    pub is_unified_memory: bool,
    pub supports_hw_fp8: bool,
    pub supports_hw_nvfp4: bool,
    pub supports_w4_kernel: bool,
    pub supports_metal4_tensor_ops: bool,
    pub supports_graph_capture: bool,
}

impl From<HealthzCapabilitiesClientDto> for HealthzCapabilities {
    fn from(v: HealthzCapabilitiesClientDto) -> Self {
        Self {
            is_unified_memory: v.is_unified_memory,
            supports_hw_fp8: v.supports_hw_fp8,
            supports_hw_nvfp4: v.supports_hw_nvfp4,
            supports_w4_kernel: v.supports_w4_kernel,
            supports_metal4_tensor_ops: v.supports_metal4_tensor_ops,
            supports_graph_capture: v.supports_graph_capture,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthzClientDto {
    pub status: String,
    pub version: String,
    pub engine_version: String,
    pub format_version: u32,
    pub backend: AccelBackend,
    #[serde(default)]
    pub active_backends: Vec<AccelBackend>,
    pub arch_tag: String,
    pub device_name: String,
    pub capabilities: HealthzCapabilitiesClientDto,
    #[serde(default)]
    pub models: Vec<ReconcileModelState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelListClientItem {
    pub id: String,
    pub object: String,
    pub owned_by: String,
    pub runtime_status: EngineRuntimeStatus,
    pub placement_tier: PlacementTier,
    pub active_backend: AccelBackend,
    #[serde(default)]
    pub quant_scheme: Option<String>,
    #[serde(default)]
    pub weight_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsListClientDto {
    pub object: String,
    pub data: Vec<ModelListClientItem>,
    pub telemetry: TelemetrySummaryDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecPlanClientSummary {
    pub model_type: String,
    pub num_layers: usize,
    pub op_count: usize,
    pub gemm_crossover: usize,
    pub has_native_mtp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelTopologyClientArtifact {
    pub model_id: String,
    #[serde(default)]
    pub artifact_meta: Option<PrismArtifactMetaJson>,
    #[serde(default)]
    pub exec_plan: Option<ExecPlanClientSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyClientDto {
    pub version: String,
    pub engine_version: String,
    pub format_version: u32,
    pub backend: AccelBackend,
    pub device_name: String,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub is_unified_memory: bool,
    pub dispatchable: bool,
    #[serde(default)]
    pub devices: Vec<DeviceHealthRecord>,
    #[serde(default)]
    pub models: Vec<ReconcileModelState>,
    #[serde(default)]
    pub model_artifacts: Vec<ModelTopologyClientArtifact>,
    pub concurrency: ConcurrencySnapshot,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbedClientRequest {
    pub model: String,
    pub input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedClientItem {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedUsageClientDto {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedClientResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<EmbedClientItem>,
    pub usage: EmbedUsageClientDto,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerankClientRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_n: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResultClientItem {
    pub index: usize,
    pub relevance_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankClientResponse {
    pub model: String,
    pub results: Vec<RerankResultClientItem>,
    pub usage: EmbedUsageClientDto,
}

#[derive(Debug, Clone, Default)]
pub struct StreamChatSummary {
    pub content: String,
    pub reasoning_content: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta<'a> {
    Reasoning(&'a str),
    Content(&'a str),
}
