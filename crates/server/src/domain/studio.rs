//! Studio control-plane domain contracts (directory scanning, async pull/pack jobs, runtime overview).
//!
//! Zero framework dependencies (`axum`/`reqwest`/`crate::{app,infra,adapter}` are strictly forbidden).

use prism_protocol::{
    AccelBackend, HardwareConfig, ModelPullSource, ModelSpec, ModelTaskKind, QuantizationMode,
    ReconcileModelState,
};
use serde::{Deserialize, Serialize};

/// Discovered local model artifact container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScannedModelFormat {
    Gguf,
    Safetensors,
    Prism,
}

/// Studio asynchronous background job category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum StudioJobKind {
    Pull,
    Pack,
}

/// Studio asynchronous background job lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum StudioJobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// Request body for `POST /admin/v1/studio/scan-models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ScanModelsRequest {
    pub dir: String,
    #[serde(default)]
    pub max_depth: Option<u32>,
}

/// Single discovered local model entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ScannedModelEntry {
    pub suggested_id: String,
    pub path: String,
    pub format: ScannedModelFormat,
    pub size_bytes: u64,
    pub suggested_task: ModelTaskKind,
}

/// Response body for `POST /admin/v1/studio/scan-models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ScanModelsResponse {
    pub root_dir: String,
    pub entries: Vec<ScannedModelEntry>,
}

/// Request body for `POST /admin/v1/studio/jobs/pull`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct StartPullJobRequest {
    #[serde(default)]
    pub source: ModelPullSource,
    pub repo: String,
    pub file: String,
    pub out_dir: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
}

/// Request body for `POST /admin/v1/studio/jobs/pack`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct StartPackJobRequest {
    pub model_dir: String,
    pub output_path: String,
    #[serde(default)]
    pub quantization: QuantizationMode,
}

/// Asynchronous Studio pull/pack job status record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct StudioJobRecord {
    pub id: String,
    pub kind: StudioJobKind,
    pub status: StudioJobStatus,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_pct: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_processed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub created_at_unix_ms: u64,
    pub updated_at_unix_ms: u64,
}

/// Response body for `GET /admin/v1/studio/jobs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct StudioJobListResponse {
    pub jobs: Vec<StudioJobRecord>,
}

/// Strongly typed HAL device capability summary for OpenAPI/Studio overview.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct HalDeviceSummaryDto {
    pub abi_version: u32,
    pub backend: AccelBackend,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub safe_mem_budget_bytes: u64,
    pub est_bandwidth_gbps: f64,
    pub is_unified_memory: bool,
    pub weight_layout_ver: u32,
    pub supports_hw_fp8: bool,
    pub supports_hw_nvfp4: bool,
    pub supports_w4_kernel: bool,
    pub supports_metal4_tensor_ops: bool,
    pub supports_graph_capture: bool,
    pub arch_tag: String,
    pub device_name: String,
}

/// Response body for `GET /admin/v1/studio/runtime`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct StudioRuntimeOverviewResponse {
    pub engine_version: String,
    pub format_version: u32,
    pub device: HalDeviceSummaryDto,
    pub hardware: HardwareConfig,
    pub models: Vec<ReconcileModelState>,
    pub loaded_specs: Vec<ModelSpec>,
}

/// Response body for `DELETE /admin/v1/models/{model_id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct UnloadModelResponse {
    pub model_id: String,
    pub unloaded: bool,
}
