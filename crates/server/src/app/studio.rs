//! Studio control-plane use-cases and ports (zero `axum` / `infra` / `adapter` dependencies).

use std::path::{Component, Path, PathBuf};

use prism_hal::HalDeviceInfo;
use prism_protocol::{ModelTaskKind, QuantizationMode};

use crate::domain::{
    HalDeviceSummaryDto, ScanModelsRequest, ScanModelsResponse, ServerError, StartPackJobRequest,
    StartPullJobRequest, StudioJobListResponse, StudioJobRecord,
};

pub const DEFAULT_SCAN_MAX_DEPTH: u32 = 3;
pub const MAX_SCAN_MAX_DEPTH: u32 = 6;
pub const MAX_STUDIO_JOBS: usize = 64;

/// Port for scanning local directories for servable model artifacts.
pub trait ModelDirectoryScanner: Send + Sync {
    fn scan_models(
        &self,
        root_dir: &Path,
        max_depth: u32,
    ) -> Result<ScanModelsResponse, ServerError>;
}

/// Port for managing asynchronous Studio pull/pack background jobs.
pub trait StudioJobStore: Send + Sync {
    fn list_jobs(&self) -> StudioJobListResponse;
    fn get_job(&self, job_id: &str) -> Option<StudioJobRecord>;
    fn start_pull_job(&self, req: StartPullJobRequest) -> Result<StudioJobRecord, ServerError>;
    fn start_pack_job(&self, req: StartPackJobRequest) -> Result<StudioJobRecord, ServerError>;
    fn cancel_job(&self, job_id: &str) -> Result<StudioJobRecord, ServerError>;
}

/// Validates and normalizes `POST /admin/v1/studio/scan-models` inputs.
pub fn normalize_scan_request(req: &ScanModelsRequest) -> Result<(PathBuf, u32), ServerError> {
    let trimmed = req.dir.trim();
    if trimmed.is_empty() {
        return Err(ServerError::BadRequest {
            code: "invalid_scan_dir",
            message: "scan directory 'dir' cannot be empty".to_owned(),
        });
    }
    let depth = req
        .max_depth
        .unwrap_or(DEFAULT_SCAN_MAX_DEPTH)
        .min(MAX_SCAN_MAX_DEPTH);
    Ok((PathBuf::from(trimmed), depth))
}

/// Infers the most likely [`ModelTaskKind`] from a model directory or filename hint.
#[must_use]
pub fn infer_suggested_task(name_hint: &str) -> ModelTaskKind {
    let lower = name_hint.to_ascii_lowercase();
    if lower.contains("embed") {
        ModelTaskKind::Embedding
    } else if lower.contains("rerank") {
        ModelTaskKind::Rerank
    } else if lower.contains("vl") || lower.contains("vision") {
        ModelTaskKind::ChatMultimodal
    } else {
        ModelTaskKind::Chat
    }
}

/// Normalizes a filesystem name into a clean model identifier candidate.
#[must_use]
pub fn sanitize_model_id(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c| c == '-' || c == '.');
    if trimmed.is_empty() {
        "model".to_owned()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

/// Projects `prism_hal::HalDeviceInfo` into the OpenAPI-typed [`HalDeviceSummaryDto`].
#[must_use]
pub fn hal_device_summary(info: &HalDeviceInfo) -> HalDeviceSummaryDto {
    HalDeviceSummaryDto {
        abi_version: info.abi_version,
        backend: info.backend,
        total_memory_bytes: info.total_memory_bytes,
        available_memory_bytes: info.available_memory_bytes,
        safe_mem_budget_bytes: info.safe_mem_budget_bytes,
        est_bandwidth_gbps: info.est_bandwidth_gbps,
        is_unified_memory: info.is_unified_memory,
        weight_layout_ver: info.weight_layout_ver,
        supports_hw_fp8: info.supports_hw_fp8,
        supports_hw_nvfp4: info.supports_hw_nvfp4,
        supports_w4_kernel: info.supports_w4_kernel,
        supports_metal4_tensor_ops: info.supports_metal4_tensor_ops,
        supports_graph_capture: info.supports_graph_capture,
        arch_tag: info.arch_tag.clone(),
        device_name: info.device_name.clone(),
    }
}

pub fn validate_pull_job_request(req: &StartPullJobRequest) -> Result<(), ServerError> {
    if req.repo.trim().is_empty() {
        return Err(ServerError::BadRequest {
            code: "invalid_pull_request",
            message: "pull 'repo' cannot be empty".to_owned(),
        });
    }
    let file = req.file.trim();
    if file.is_empty()
        || Path::new(file)
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(ServerError::BadRequest {
            code: "invalid_pull_request",
            message: "pull 'file' must be a non-empty relative path without '..'".to_owned(),
        });
    }
    if req.out_dir.trim().is_empty() {
        return Err(ServerError::BadRequest {
            code: "invalid_pull_request",
            message: "pull 'out_dir' cannot be empty".to_owned(),
        });
    }
    Ok(())
}

pub fn validate_pack_job_request(req: &StartPackJobRequest) -> Result<(), ServerError> {
    if req.model_dir.trim().is_empty() {
        return Err(ServerError::BadRequest {
            code: "invalid_pack_request",
            message: "pack 'model_dir' cannot be empty".to_owned(),
        });
    }
    if req.output_path.trim().is_empty() {
        return Err(ServerError::BadRequest {
            code: "invalid_pack_request",
            message: "pack 'output_path' cannot be empty".to_owned(),
        });
    }
    if req.quantization == QuantizationMode::GgufNative {
        return Err(ServerError::BadRequest {
            code: "invalid_pack_quantization",
            message: "gguf_native cannot be packed into .prism; serve GGUF checkpoints directly"
                .to_owned(),
        });
    }
    Ok(())
}

pub fn scan_models_use_case(
    scanner: &dyn ModelDirectoryScanner,
    req: &ScanModelsRequest,
) -> Result<ScanModelsResponse, ServerError> {
    let (dir, depth) = normalize_scan_request(req)?;
    scanner.scan_models(&dir, depth)
}

pub fn start_pull_job_use_case(
    store: &dyn StudioJobStore,
    req: StartPullJobRequest,
) -> Result<StudioJobRecord, ServerError> {
    validate_pull_job_request(&req)?;
    store.start_pull_job(req)
}

pub fn start_pack_job_use_case(
    store: &dyn StudioJobStore,
    req: StartPackJobRequest,
) -> Result<StudioJobRecord, ServerError> {
    validate_pack_job_request(&req)?;
    store.start_pack_job(req)
}

#[must_use]
pub fn list_jobs_use_case(store: &dyn StudioJobStore) -> StudioJobListResponse {
    store.list_jobs()
}

pub fn get_job_use_case(
    store: &dyn StudioJobStore,
    job_id: &str,
) -> Result<StudioJobRecord, ServerError> {
    store.get_job(job_id).ok_or_else(|| ServerError::NotFound {
        code: "studio_job_not_found",
        message: format!("studio job '{job_id}' not found"),
    })
}

pub fn cancel_job_use_case(
    store: &dyn StudioJobStore,
    job_id: &str,
) -> Result<StudioJobRecord, ServerError> {
    store.cancel_job(job_id)
}
