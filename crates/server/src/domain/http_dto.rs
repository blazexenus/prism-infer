//! Framework-agnostic server runtime snapshots, spillover contracts, batch DTOs, and inference payload DTOs.

#![expect(clippy::disallowed_macros)]

use std::collections::{BTreeMap, HashMap};

use prism_engine::frontend::ResponseFormatDto;
use prism_engine::policy::exact_cache::ExactCacheSnapshot;
use prism_engine::runtime::vision::{MediaAttachment, MediaKind};
use prism_engine::scheduler::VegasSnapshot;
use prism_engine::scheduler::telemetry::TelemetryStructuredSummary;
use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, ModelTaskKind, PlacementTier, PrismArtifactMetaJson,
    ReconcileModelState,
};
use serde::{Deserialize, Serialize};

use crate::domain::supervisor::{DeviceHealthRecord, ShmSupervisorSnapshot, SupervisorOverallStatus};

/// Reason local inference could not immediately serve the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpilloverTrigger {
    QueueSaturated,
    WakeWindowTimeout,
}

/// Observable counters for `/dashboard/api/snapshot` & `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct SpilloverSnapshot {
    pub enabled: bool,
    pub requests_forwarded: u64,
    pub requests_rejected_confidential: u64,
    pub requests_failed: u64,
}

/// Request queue & slot accounting snapshot.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct ConcurrencySnapshot {
    pub max_concurrency: usize,
    pub available_permits: usize,
    pub active_requests: usize,
    pub open_http_streams: usize,
    pub queued_requests: usize,
    pub max_waiting_requests: usize,
    pub total_requests: u64,
    pub completed_requests: u64,
    pub aborted_requests: u64,
    pub active_decode_seqs: usize,
    pub lpm_dispatched_total: u64,
    pub lpm_prefix_clustered_total: u64,
    pub admission_paused: bool,
    pub preemption_events: u64,
}

/// Multi-tier memory utilization snapshot for dashboard display.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct MemoryTierSnapshot {
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub ram_radix_usage_ratio: f64,
    pub ram_l2_budget_bytes: u64,
    pub nvme_l3_used_bytes: u64,
    pub nvme_l3_budget_bytes: u64,
}

/// OpenAPI schema mirror of `prism_engine::scheduler::telemetry::TelemetryStructuredSummary`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct TelemetrySummaryDto {
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub mtp_accept_rate: f64,
    pub spec_avg_accept_len: f64,
    pub expert_cache_hit_rate: f64,
    pub expert_cache_hit_rate_ema: f64,
    pub cold_read_bytes_total: u64,
    pub ttft_samples: u64,
    pub ttft_avg_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub tpot_samples: u64,
    pub tpot_avg_ms: f64,
    pub tpot_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub tpot_p99_ms: f64,
}

/// OpenAPI schema mirror of `prism_engine::scheduler::VegasSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct VegasSnapshotDto {
    pub enabled: bool,
    pub batch_cwnd: usize,
    pub active_batch: usize,
    pub base_ttft_ms: f64,
    pub smoothed_ttft_ms: f64,
    pub queue_delay_ms: f64,
    pub interactive_samples: u64,
    pub batch_throttled_total: u64,
}

/// OpenAPI schema mirror of `prism_engine::policy::exact_cache::ExactCacheSnapshot`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ExactCacheSnapshotDto {
    pub enabled: bool,
    pub capacity_bytes: u64,
    pub used_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub bypasses: u64,
    pub hit_ratio: f64,
}

/// OpenAPI schema mirror of `prism_engine::frontend::JsonSchemaSpecDto`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct JsonSchemaSpecSchemaDto {
    #[serde(default)]
    pub name: String,
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

/// OpenAPI schema mirror of `prism_engine::frontend::ResponseFormatDto`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ResponseFormatSchemaDto {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaSpecSchemaDto>,
    #[serde(default)]
    pub regex: Option<String>,
    #[serde(default)]
    pub lark: Option<String>,
    #[serde(default)]
    pub gbnf: Option<String>,
}

/// OpenAPI schema mirror of `prism_engine::frontend::ParsedToolFunction`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ParsedToolFunctionDto {
    pub name: String,
    pub arguments: String,
}

/// OpenAPI schema mirror of `prism_engine::frontend::ParsedToolCall`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ParsedToolCallDto {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedToolFunctionDto,
}

/// Standard OpenAI-compatible error body returned inside [`ApiErrorEnvelope`].
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ApiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// Standard OpenAI-compatible error response envelope.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ApiErrorEnvelope {
    pub error: ApiErrorBody,
}

/// Live telemetry snapshot exposed via `/dashboard/api/snapshot`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct DashboardSnapshot {
    pub engine_version: &'static str,
    pub format_version: u32,
    pub uptime_secs: u64,
    pub tiers: MemoryTierSnapshot,
    #[schema(value_type = TelemetrySummaryDto)]
    pub telemetry: TelemetryStructuredSummary,
    #[schema(value_type = VegasSnapshotDto)]
    pub vegas: VegasSnapshot,
    #[schema(value_type = ExactCacheSnapshotDto)]
    pub exact_cache: ExactCacheSnapshot,
    pub spillover: SpilloverSnapshot,
    pub concurrency: ConcurrencySnapshot,
    pub models: Vec<ReconcileModelState>,
}

/// Readiness classification for a single local HAL backend slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BackendAvailabilityStatusDto {
    Available,
    Standby,
    Unavailable,
    NotBundled,
    NotApplicable,
}

impl BackendAvailabilityStatusDto {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Standby => "standby",
            Self::Unavailable => "unavailable",
            Self::NotBundled => "not_bundled",
            Self::NotApplicable => "not_applicable",
        }
    }
}

impl From<prism_hal::BackendAvailabilityStatus> for BackendAvailabilityStatusDto {
    fn from(status: prism_hal::BackendAvailabilityStatus) -> Self {
        match status {
            prism_hal::BackendAvailabilityStatus::Available => Self::Available,
            prism_hal::BackendAvailabilityStatus::Standby => Self::Standby,
            prism_hal::BackendAvailabilityStatus::Unavailable => Self::Unavailable,
            prism_hal::BackendAvailabilityStatus::NotBundled => Self::NotBundled,
            prism_hal::BackendAvailabilityStatus::NotApplicable => Self::NotApplicable,
        }
    }
}

/// Probe result for a single local compute backend slot exposed via `/healthz/devices` and `prism doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct BackendAvailabilityDto {
    pub id: String,
    pub display_name: String,
    pub backend: AccelBackend,
    pub status: BackendAvailabilityStatusDto,
    pub selected: bool,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl From<&prism_hal::LocalBackendAvailability> for BackendAvailabilityDto {
    fn from(entry: &prism_hal::LocalBackendAvailability) -> Self {
        Self {
            id: entry.id.clone(),
            display_name: entry.display_name.clone(),
            backend: entry.backend,
            status: entry.status.into(),
            selected: entry.selected,
            source: entry.source.clone(),
            device_name: entry.device_name.clone(),
            arch_tag: entry.arch_tag.clone(),
            memory_bytes: entry.memory_bytes,
            features: entry.features.clone(),
            reason: entry.reason.clone(),
        }
    }
}

/// Response payload for `/healthz/devices`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct DevicesHealthzResponse {
    pub status: SupervisorOverallStatus,
    pub version: String,
    pub engine_version: String,
    pub format_version: u32,
    pub backend: AccelBackend,
    pub dispatchable: bool,
    pub healthy_device_count: usize,
    pub quarantined_device_count: usize,
    pub devices: Vec<DeviceHealthRecord>,
    pub shm_supervisor: ShmSupervisorSnapshot,
    pub concurrency: ConcurrencySnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvidia_driver_cuda: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cublaslt_library: Option<String>,
    #[serde(default)]
    pub cpu_simd_arch: String,
    #[serde(default)]
    pub local_backends: Vec<BackendAvailabilityDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_open_fds: Option<u64>,
}

/// OpenAI `/v1/files` response metadata object.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct FileObject {
    pub id: String,
    pub object: String,
    pub bytes: u64,
    pub created_at: u64,
    pub filename: String,
    pub purpose: String,
    pub status: String,
}

/// Response payload for `GET /v1/files`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct FileListResponse {
    pub object: &'static str,
    pub data: Vec<FileObject>,
}

/// Response payload for `DELETE /v1/files/{id}`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct FileDeletedResponse {
    pub id: String,
    pub object: &'static str,
    pub deleted: bool,
}

/// OpenAI `/v1/batches` line completion counts.
#[derive(Debug, Clone, Default, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct BatchRequestCounts {
    pub total: u64,
    pub completed: u64,
    pub failed: u64,
}

/// OpenAI `/v1/batches` job metadata object.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct BatchObject {
    pub id: String,
    pub object: String,
    pub endpoint: String,
    pub input_file_id: String,
    pub completion_window: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_file_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_file_id: Option<String>,
    pub created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancelled_at: Option<u64>,
    pub request_counts: BatchRequestCounts,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

/// Response payload for `GET /v1/batches`.
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct BatchListResponse {
    pub object: &'static str,
    pub data: Vec<BatchObject>,
}

/// OpenAI `POST /v1/batches` request body.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct CreateBatchRequest {
    pub input_file_id: String,
    pub endpoint: String,
    #[serde(default)]
    pub completion_window: Option<String>,
    #[serde(default)]
    pub metadata: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum StopSequencesDto {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequencesDto {
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct ChatMessageDto {
    pub role: String,
    #[serde(default)]
    pub content: ChatContentDto,
    #[serde(default)]
    pub tool_calls: Vec<serde_json::Value>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum ChatContentDto {
    Text(String),
    Parts(Vec<ChatContentPart>),
    Null,
}

impl Default for ChatContentDto {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum ImageUrlDto {
    Url(String),
    Object { url: String },
}

impl ImageUrlDto {
    #[must_use]
    pub fn as_url(&self) -> &str {
        match self {
            Self::Url(s) => s.as_str(),
            Self::Object { url } => url.as_str(),
        }
    }
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct InputAudioDto {
    pub data: String,
    #[serde(default)]
    pub format: Option<String>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct ChatContentPart {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlDto>,
    #[serde(default)]
    pub url: Option<ImageUrlDto>,
    #[serde(default)]
    pub input_audio: Option<InputAudioDto>,
}

impl ChatContentDto {
    #[must_use]
    pub fn into_text_and_media(self) -> (String, Vec<MediaAttachment>) {
        match self {
            Self::Text(s) => (s, Vec::new()),
            Self::Parts(parts) => {
                let mut texts = Vec::new();
                let mut media = Vec::new();
                for p in parts {
                    if p.kind == "image_url" || p.kind == "input_image" || p.image_url.is_some() {
                        if let Some(img) = p.image_url.or(p.url) {
                            media.push(MediaAttachment::from_image_uri(img.as_url()));
                            texts.push("<|image_pad|>".to_owned());
                        }
                    } else if p.kind == "input_audio" || p.input_audio.is_some() {
                        if let Some(audio) = p.input_audio {
                            let fmt = audio.format.as_deref().unwrap_or("wav").trim();
                            let mime = if fmt.contains('/') {
                                fmt.to_owned()
                            } else if fmt.is_empty() {
                                "audio/wav".to_owned()
                            } else {
                                format!("audio/{fmt}")
                            };
                            media.push(MediaAttachment::from_base64(
                                MediaKind::Audio,
                                mime,
                                audio.data,
                            ));
                            texts.push("<|audio_pad|>".to_owned());
                        }
                    } else if let Some(t) = p.text {
                        texts.push(t);
                    }
                }
                (texts.join("\n"), media)
            }
            Self::Null => (String::new(), Vec::new()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingOverrides {
    pub max_tokens: Option<usize>,
    pub default_max_tokens: usize,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum ResponsesInputDto {
    Text(String),
    Messages(Vec<ChatMessageDto>),
}

#[derive(Debug, Default, Deserialize, utoipa::ToSchema)]
pub struct ResponsesTextConfigDto {
    #[serde(default)]
    #[schema(value_type = Option<ResponseFormatSchemaDto>)]
    pub format: Option<ResponseFormatDto>,
}

#[derive(Debug, Default, Deserialize, utoipa::ToSchema)]
pub struct ResponsesReasoningDto {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponsesApiResponse {
    pub id: String,
    pub object: &'static str,
    pub created_at: u64,
    pub status: &'static str,
    pub model: String,
    pub output: Vec<ResponsesOutputItem>,
    pub output_text: String,
    pub usage: ResponsesUsageStats,
}

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
#[serde(tag = "type")]
pub enum ResponsesOutputItem {
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        status: &'static str,
        summary: Vec<ResponsesSummaryText>,
    },
    #[serde(rename = "message")]
    Message {
        id: String,
        role: &'static str,
        status: &'static str,
        content: Vec<ResponsesOutputContent>,
    },
    #[serde(rename = "function_call")]
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        status: &'static str,
    },
}

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponsesSummaryText {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponsesOutputContent {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub text: String,
}

/// Input token cache breakdown inside [`ResponsesUsageStats`].
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponsesInputTokensDetails {
    pub cached_tokens: usize,
}

/// Output token reasoning breakdown inside [`ResponsesUsageStats`].
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponsesOutputTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponsesUsageStats {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<ResponsesInputTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<ResponsesOutputTokensDetails>,
}

/// Hardware capabilities reported by `GET /healthz`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct HealthzCapabilities {
    pub is_unified_memory: bool,
    pub supports_hw_fp8: bool,
    pub supports_hw_nvfp4: bool,
    pub supports_w4_kernel: bool,
    pub supports_metal4_tensor_ops: bool,
    pub supports_graph_capture: bool,
}

/// Response payload for `GET /healthz`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct HealthzResponse {
    pub status: &'static str,
    pub version: &'static str,
    pub engine_version: &'static str,
    pub format_version: u32,
    pub backend: AccelBackend,
    pub active_backends: Vec<AccelBackend>,
    pub arch_tag: String,
    pub device_name: String,
    pub capabilities: HealthzCapabilities,
    pub models: Vec<ReconcileModelState>,
}

/// Single model item returned by `GET /v1/models`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ModelListItem {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
    pub runtime_status: EngineRuntimeStatus,
    pub placement_tier: PlacementTier,
    pub active_backend: AccelBackend,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<ModelTaskKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant_scheme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_fingerprint: Option<String>,
}

/// Response payload for `GET /v1/models`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ModelsListResponse {
    pub object: &'static str,
    pub data: Vec<ModelListItem>,
    #[schema(value_type = TelemetrySummaryDto)]
    pub telemetry: TelemetryStructuredSummary,
}

/// Compiled execution plan summary for `GET /admin/v1/topology`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ExecPlanTopologySummary {
    pub model_type: String,
    pub num_layers: usize,
    pub op_count: usize,
    pub gemm_crossover: usize,
    pub has_native_mtp: bool,
}

/// Per-model artifact & compiled plan summary inside [`TopologyResponse`].
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ModelTopologyArtifact {
    pub model_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_meta: Option<PrismArtifactMetaJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exec_plan: Option<ExecPlanTopologySummary>,
}

/// Response payload for `GET /admin/v1/topology`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct TopologyResponse {
    pub version: &'static str,
    pub engine_version: &'static str,
    pub format_version: u32,
    pub backend: AccelBackend,
    pub device_name: String,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub is_unified_memory: bool,
    pub dispatchable: bool,
    pub devices: Vec<DeviceHealthRecord>,
    pub models: Vec<ReconcileModelState>,
    pub model_artifacts: Vec<ModelTopologyArtifact>,
    pub concurrency: ConcurrencySnapshot,
}

/// Streaming options for OpenAI `/v1/chat/completions`.
#[derive(Debug, Default, Deserialize, utoipa::ToSchema)]
pub struct StreamOptionsDto {
    #[serde(default)]
    pub include_usage: bool,
}

/// String mode for OpenAI Chat Completions and Responses API `tool_choice`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceMode {
    #[default]
    Auto,
    None,
    Required,
}

/// Discriminant `"function"` for named [`ToolChoice`] objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceFunctionType {
    #[default]
    Function,
}

/// Target function name inside OpenAI Chat Completions `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ToolChoiceFunctionTarget {
    pub name: String,
}

/// Chat Completions named function selector (`{"type":"function","function":{"name":"..."}}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ChatToolChoiceNamedFunction {
    #[serde(rename = "type")]
    pub kind: ToolChoiceFunctionType,
    pub function: ToolChoiceFunctionTarget,
}

/// Responses API named function selector (`{"type":"function","name":"..."}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ResponsesToolChoiceNamedFunction {
    #[serde(rename = "type")]
    pub kind: ToolChoiceFunctionType,
    pub name: String,
}

/// Strongly typed `tool_choice` supporting `"auto"`, `"none"`, `"required"`, and named function selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(ToolChoiceMode),
    ChatFunction(ChatToolChoiceNamedFunction),
    ResponsesFunction(ResponsesToolChoiceNamedFunction),
}

impl ToolChoice {
    /// Returns `true` when tool calling is explicitly disabled (`"none"`).
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::Mode(ToolChoiceMode::None))
    }

    /// Returns `true` when the caller requires at least one tool call (`"required"` or named function).
    #[must_use]
    pub const fn is_required(&self) -> bool {
        matches!(
            self,
            Self::Mode(ToolChoiceMode::Required)
                | Self::ChatFunction(_)
                | Self::ResponsesFunction(_)
        )
    }

    /// Returns the forced function name when a specific function is selected.
    #[must_use]
    pub fn forced_function_name(&self) -> Option<&str> {
        match self {
            Self::Mode(_) => None,
            Self::ChatFunction(named) => Some(named.function.name.as_str()),
            Self::ResponsesFunction(named) => Some(named.name.as_str()),
        }
    }
}

/// Discriminant `"content"` for OpenAI Predicted Outputs (`prediction.type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionType {
    #[default]
    Content,
}

/// Discriminant `"text"` for OpenAI Predicted Outputs content parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionContentPartType {
    #[default]
    Text,
}

/// Single text part inside [`PredictionContent::Parts`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct PredictionContentPart {
    #[serde(rename = "type")]
    pub kind: PredictionContentPartType,
    pub text: String,
}

/// Predicted text payload (`string` or array of text content parts).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum PredictionContent {
    Text(String),
    Parts(Vec<PredictionContentPart>),
}

impl PredictionContent {
    /// Consumes and concatenates the predicted text into a single `String`.
    #[must_use]
    pub fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Parts(parts) => parts.into_iter().map(|p| p.text).collect(),
        }
    }

    /// Returns the predicted text as a concatenated `String`.
    #[must_use]
    pub fn to_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts.iter().map(|p| p.text.as_str()).collect(),
        }
    }
}

/// OpenAI Predicted Outputs configuration (`ChatCompletionRequest.prediction`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct PredictionConfig {
    #[serde(rename = "type")]
    pub kind: PredictionType,
    pub content: PredictionContent,
}

/// Request body for `POST /v1/chat/completions`.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessageDto>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSequencesDto>,
    #[serde(default)]
    #[schema(value_type = Option<ResponseFormatSchemaDto>)]
    pub response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    pub stream_options: Option<StreamOptionsDto>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    #[serde(default)]
    #[schema(inline)]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default)]
    #[schema(inline)]
    pub prediction: Option<PredictionConfig>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<u8>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
}

/// Prompt token cache breakdown inside [`UsageStats`].
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

/// Token usage counts for `/v1/chat/completions`.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

/// Assistant message inside [`ChatChoice`].
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct ChatAssistantMessage {
    pub role: &'static str,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Vec<ParsedToolCallDto>>)]
    pub tool_calls: Option<Vec<prism_engine::frontend::ParsedToolCall>>,
}

/// Top-k candidate token log-probability entry inside [`ChatTokenLogprob`].
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ChatTopLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
}

/// Per-token log-probability record inside [`ChatChoiceLogprobs`].
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ChatTokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<ChatTopLogprob>,
}

/// Log-probabilities container attached to [`ChatChoice`] when `logprobs=true`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ChatChoiceLogprobs {
    pub content: Vec<ChatTokenLogprob>,
}

/// Single completion choice inside [`ChatCompletionResponse`].
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatAssistantMessage,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatChoiceLogprobs>,
}

/// Response payload for `POST /v1/chat/completions`.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageStats,
}

/// Input payload for `POST /v1/embeddings`.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Multiple(Vec<String>),
}

impl EmbeddingInput {
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

/// Request body for `POST /v1/embeddings`.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub encoding_format: Option<String>,
}

/// Embedding vector payload serialized as float array or IEEE-754 LE base64 string.
#[derive(Debug, Serialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum EmbeddingVectorDto {
    Float(Vec<f32>),
    Base64(String),
}

/// Single embedding vector item inside [`EmbeddingResponse`].
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct EmbeddingItem {
    pub object: &'static str,
    pub index: usize,
    pub embedding: EmbeddingVectorDto,
}

/// Token usage summary for embeddings and reranking.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

/// Response payload for `POST /v1/embeddings`.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub model: String,
    pub data: Vec<EmbeddingItem>,
    pub usage: EmbeddingUsage,
}

/// Document input item for `POST /v1/rerank`.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum RerankDocumentInput {
    Text(String),
    Object { text: String },
}

impl RerankDocumentInput {
    #[must_use]
    pub fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Object { text } => text,
        }
    }
}

/// Request body for `POST /v1/rerank`.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<RerankDocumentInput>,
    #[serde(default)]
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: Option<bool>,
}

/// Optional document text attached to [`RerankResultItem`] when `return_documents=true`.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct RerankDocumentText {
    pub text: String,
}

/// Single scored document inside [`RerankResponse`].
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct RerankResultItem {
    pub index: usize,
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocumentText>,
}

/// Response payload for `POST /v1/rerank`.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct RerankResponse {
    pub model: String,
    pub results: Vec<RerankResultItem>,
    pub usage: EmbeddingUsage,
}

/// Request body for `POST /v1/responses`.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct ResponsesApiRequest {
    pub model: String,
    pub input: ResponsesInputDto,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSequencesDto>,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    #[serde(default)]
    #[schema(inline)]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default)]
    #[schema(value_type = Option<ResponseFormatSchemaDto>)]
    pub response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    pub text: Option<ResponsesTextConfigDto>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoningDto>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::{
        ChatCompletionRequest, PredictionContent, PredictionType, ResponsesApiRequest, ToolChoice,
        ToolChoiceMode,
    };

    #[test]
    fn tool_choice_deserializes_modes_and_named_function_variants()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            serde_json::from_str::<ToolChoice>(r#""auto""#)?,
            ToolChoice::Mode(ToolChoiceMode::Auto)
        );
        assert_eq!(
            serde_json::from_str::<ToolChoice>(r#""none""#)?,
            ToolChoice::Mode(ToolChoiceMode::None)
        );
        assert_eq!(
            serde_json::from_str::<ToolChoice>(r#""required""#)?,
            ToolChoice::Mode(ToolChoiceMode::Required)
        );
        assert!(serde_json::from_str::<ToolChoice>(r#""unknown""#).is_err());

        let chat_named: ToolChoice =
            serde_json::from_str(r#"{"type":"function","function":{"name":"lookup_weather"}}"#)?;
        assert!(chat_named.is_required());
        assert!(!chat_named.is_none());
        assert_eq!(chat_named.forced_function_name(), Some("lookup_weather"));

        let resp_named: ToolChoice =
            serde_json::from_str(r#"{"type":"function","name":"search_docs"}"#)?;
        assert!(resp_named.is_required());
        assert_eq!(resp_named.forced_function_name(), Some("search_docs"));

        assert!(
            serde_json::from_str::<ToolChoice>(r#"{"type":"unsupported","name":"x"}"#).is_err()
        );
        Ok(())
    }

    #[test]
    fn chat_and_responses_requests_parse_tool_choice_and_prediction()
    -> Result<(), Box<dyn std::error::Error>> {
        let chat_req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "model": "qwen3",
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                "prediction": {"type": "content", "content": "fn main() {}"}
            }"#,
        )?;
        assert_eq!(
            chat_req
                .tool_choice
                .as_ref()
                .and_then(ToolChoice::forced_function_name),
            Some("get_time")
        );
        let pred = chat_req.prediction.ok_or("missing prediction")?;
        assert_eq!(pred.kind, PredictionType::Content);
        assert_eq!(pred.content.to_text(), "fn main() {}");

        let chat_parts_req: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "model": "qwen3",
                "messages": [{"role": "user", "content": "hi"}],
                "prediction": {
                    "type": "content",
                    "content": [
                        {"type": "text", "text": "hello "},
                        {"type": "text", "text": "world"}
                    ]
                }
            }"#,
        )?;
        let parts_pred = chat_parts_req.prediction.ok_or("missing parts prediction")?;
        assert!(matches!(parts_pred.content, PredictionContent::Parts(_)));
        assert_eq!(parts_pred.content.into_text(), "hello world");

        assert!(
            serde_json::from_str::<ChatCompletionRequest>(
                r#"{
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "prediction": {"type": "other", "content": "x"}
                }"#,
            )
            .is_err()
        );

        let resp_req: ResponsesApiRequest = serde_json::from_str(
            r#"{
                "model": "qwen3",
                "input": "hello",
                "tool_choice": "required"
            }"#,
        )?;
        assert_eq!(
            resp_req.tool_choice,
            Some(ToolChoice::Mode(ToolChoiceMode::Required))
        );

        let minimal_chat: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"qwen3","messages":[{"role":"user","content":"hi"}]}"#,
        )?;
        assert!(minimal_chat.tool_choice.is_none());
        assert!(minimal_chat.prediction.is_none());
        Ok(())
    }
}
