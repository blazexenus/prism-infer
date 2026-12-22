//! Axum HTTP router, shared application state, CORS middleware, and HTTP/error adapters.

pub mod anthropic;
mod audit;
pub mod batches;
pub mod chat;
pub mod dashboard;
mod http_guards;
pub mod openapi;
pub mod security;
pub mod studio;

use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::DefaultBodyLimit;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use prism_engine::error::InferError;
use prism_engine::policy::exact_cache::{CachedPayload, ExactCacheKey};
use prism_engine::policy::pii::RedactSession;
use prism_engine::runtime::pool::ModelPool;
use prism_engine::scheduler::{LpmDispatchQueue, RequestLane};
use prism_protocol::{DefaultSaltPolicy, ExactCacheStatus, ServerConfig};
use tokio::sync::Semaphore;

use crate::app::studio::{ModelDirectoryScanner, StudioJobStore};
use crate::domain::{ApiKeyRejection, RETRY_AFTER_UNAVAILABLE_SECS, ServerError, SpilloverTrigger, SupervisorError};
use crate::infra::enterprise::api_keys::ApiKeyLease;
#[cfg(test)]
use crate::infra::enterprise::spillover::SpilloverForwarded;
use crate::infra::enterprise::{EnterpriseRuntime, HEADER_PRISM_LANE, HEADER_PRISM_PRIORITY};
use crate::infra::studio::{FsModelScanner, InMemoryJobRunner};
use crate::infra::supervisor::{DeviceHealthGuard, DeviceHealthThresholds, ShmSupervisor, ShmSupervisorConfig};

pub(crate) use self::audit::{
    ConfidentialStreamDropGuard, DiskWriteAuditValue, attach_inference_headers,
    attach_streaming_inference_headers,
};
use self::audit::spillover_forwarded_to_response_with_quota;
pub(crate) use crate::domain::{ApiErrorBody, ApiErrorEnvelope};
pub use http_guards::RequestTracker;
pub(crate) use http_guards::CancellableSseStream;
pub(crate) use security::{
    authorize_admin_headers, authorize_admin_mutation, build_cors_layer, validate_admin_paths,
};

const MIN_QUEUE_TIMEOUT_MS: u64 = 100;
pub(crate) const SSE_CHANNEL_CAPACITY: usize = 32;

#[derive(Clone)]
pub struct AppState {
    pub pool: Arc<ModelPool>,
    pub dispatcher: LpmDispatchQueue,
    pub concurrency: Arc<Semaphore>,
    pub queue_timeout_ms: u64,
    pub max_concurrency: usize,
    pub health_guard: Arc<DeviceHealthGuard>,
    pub shm_supervisor: Arc<ShmSupervisor>,
    pub request_tracker: Arc<RequestTracker>,
    pub enterprise: EnterpriseRuntime,
    pub studio_scanner: Arc<dyn ModelDirectoryScanner>,
    pub studio_jobs: Arc<dyn StudioJobStore>,
    pub cors_allowed_origins: Vec<String>,
    pub is_non_loopback_listener: bool,
    pub max_body_bytes: usize,
    pub max_file_upload_bytes: usize,
    pub default_salt_policy: DefaultSaltPolicy,
    pub local_hardware_probe: Arc<prism_hal::LocalHardwareProbeReport>,
    pub(crate) embed_batcher: chat::embed_batcher::EmbedMicroBatcher,
}

impl AppState {
    pub fn new(
        pool: Arc<ModelPool>,
        max_concurrency: usize,
        max_waiting_requests: usize,
        queue_timeout_ms: u64,
    ) -> Self {
        Self::with_enterprise(
            pool,
            max_concurrency,
            max_waiting_requests,
            queue_timeout_ms,
            EnterpriseRuntime::disabled_or_default(max_concurrency.max(1)),
        )
    }

    pub fn with_enterprise(
        pool: Arc<ModelPool>,
        max_concurrency: usize,
        max_waiting_requests: usize,
        queue_timeout_ms: u64,
        enterprise: EnterpriseRuntime,
    ) -> Self {
        let health_guard = Arc::new(DeviceHealthGuard::discover_from_hal(
            pool.device(),
            DeviceHealthThresholds::default(),
        ));
        let shm_supervisor = Arc::new(ShmSupervisor::new(ShmSupervisorConfig::default()));
        if let Err(err) = shm_supervisor.register_in_process_worker("primary", 0) {
            tracing::error!(error = %err, "failed to register primary in-process worker");
        }
        Self::with_supervisor_and_enterprise(
            pool,
            max_concurrency,
            max_waiting_requests,
            queue_timeout_ms,
            health_guard,
            shm_supervisor,
            enterprise,
        )
    }

    pub fn with_supervisor(
        pool: Arc<ModelPool>,
        max_concurrency: usize,
        max_waiting_requests: usize,
        queue_timeout_ms: u64,
        health_guard: Arc<DeviceHealthGuard>,
        shm_supervisor: Arc<ShmSupervisor>,
    ) -> Self {
        Self::with_supervisor_and_enterprise(
            pool,
            max_concurrency,
            max_waiting_requests,
            queue_timeout_ms,
            health_guard,
            shm_supervisor,
            EnterpriseRuntime::disabled_or_default(max_concurrency.max(1)),
        )
    }

    pub fn with_supervisor_and_enterprise(
        pool: Arc<ModelPool>,
        max_concurrency: usize,
        max_waiting_requests: usize,
        queue_timeout_ms: u64,
        health_guard: Arc<DeviceHealthGuard>,
        shm_supervisor: Arc<ShmSupervisor>,
        enterprise: EnterpriseRuntime,
    ) -> Self {
        let max_conc = max_concurrency.max(1);
        let max_wait = max_waiting_requests.max(1);
        let server_defaults = ServerConfig::default();
        let dispatcher = LpmDispatchQueue::new(max_conc, max_wait).with_radix_cache(Arc::clone(pool.radix()));
        let studio_scanner: Arc<dyn ModelDirectoryScanner> = Arc::new(FsModelScanner);
        let studio_jobs: Arc<dyn StudioJobStore> = Arc::new(InMemoryJobRunner::new(Arc::clone(&pool)));
        Self {
            pool,
            dispatcher,
            concurrency: Arc::new(Semaphore::new(max_conc)),
            queue_timeout_ms: queue_timeout_ms.max(MIN_QUEUE_TIMEOUT_MS),
            max_concurrency: max_conc,
            health_guard,
            shm_supervisor,
            request_tracker: Arc::new(RequestTracker::new(max_wait)),
            enterprise,
            studio_scanner,
            studio_jobs,
            cors_allowed_origins: Vec::new(),
            is_non_loopback_listener: false,
            max_body_bytes: server_defaults.max_body_bytes,
            max_file_upload_bytes: server_defaults.max_file_upload_bytes,
            default_salt_policy: DefaultSaltPolicy::LoopbackShared,
            local_hardware_probe: Arc::new(prism_hal::probe_local_hardware_availability(None)),
            embed_batcher: chat::embed_batcher::EmbedMicroBatcher::new(),
        }
    }

    #[must_use]
    pub fn with_local_hardware_probe(
        mut self,
        probe: Arc<prism_hal::LocalHardwareProbeReport>,
    ) -> Self {
        self.local_hardware_probe = probe;
        self
    }

    #[must_use]
    pub fn with_server_security(
        mut self,
        cors_allowed_origins: Vec<String>,
        is_non_loopback_listener: bool,
    ) -> Self {
        self.cors_allowed_origins = cors_allowed_origins;
        self.is_non_loopback_listener = is_non_loopback_listener;
        self
    }

    #[must_use]
    pub const fn with_body_limits(
        mut self,
        max_body_bytes: usize,
        max_file_upload_bytes: usize,
    ) -> Self {
        self.max_body_bytes = max_body_bytes;
        self.max_file_upload_bytes = max_file_upload_bytes;
        self
    }

    #[must_use]
    pub const fn with_default_salt_policy(mut self, policy: DefaultSaltPolicy) -> Self {
        self.default_salt_policy = policy;
        self
    }
}

pub fn build_router(state: AppState) -> Router {
    let cors = build_cors_layer(&state.cors_allowed_origins);
    let max_body_bytes = state.max_body_bytes;
    let max_file_upload_bytes = state.max_file_upload_bytes;
    Router::new()
        .route("/", get(dashboard::handle_root_redirect))
        .route("/healthz", get(chat::handle_healthz))
        .route("/healthz/devices", get(chat::handle_healthz_devices))
        .route("/metrics", get(chat::handle_metrics))
        .route("/dashboard", get(dashboard::handle_dashboard_html))
        .route("/dashboard/", get(dashboard::handle_dashboard_html))
        .route(
            "/dashboard/{*path}",
            get(dashboard::handle_dashboard_asset_route),
        )
        .route("/assets/{*path}", get(dashboard::handle_root_asset_route))
        .route(
            "/dashboard/api/snapshot",
            get(chat::handle_dashboard_snapshot_auth),
        )
        .route("/v1/models", get(chat::handle_list_models))
        .route("/v1/chat/completions", post(chat::handle_chat_completions))
        .route("/v1/messages", post(anthropic::handle_anthropic_messages))
        .route("/v1/responses", post(chat::handle_responses))
        .route("/v1/embeddings", post(chat::handle_embeddings))
        .route("/v1/rerank", post(chat::handle_rerank))
        .route(
            "/v1/files",
            get(batches::handle_list_files)
                .post(batches::handle_upload_file)
                .layer(DefaultBodyLimit::max(max_file_upload_bytes)),
        )
        .route(
            "/v1/files/{id}",
            get(batches::handle_get_file).delete(batches::handle_delete_file),
        )
        .route(
            "/v1/files/{id}/content",
            get(batches::handle_get_file_content),
        )
        .route("/v1/batches", get(batches::handle_list_batches).post(batches::handle_create_batch))
        .route("/v1/batches/{id}", get(batches::handle_get_batch))
        .route("/v1/batches/{id}/cancel", post(batches::handle_cancel_batch))
        .route("/admin/v1/topology", get(chat::handle_topology))
        .route(
            "/admin/v1/models/reconcile",
            post(chat::handle_reconcile_models),
        )
        .route("/admin/v1/models/load", post(chat::handle_load_model))
        .route(
            "/admin/v1/models/{model_id}",
            delete(chat::handle_unload_model),
        )
        .route(
            "/admin/v1/models/{model_id}/residency",
            get(chat::handle_get_residency).post(chat::handle_switch_residency),
        )
        .route("/admin/v1/studio/runtime", get(studio::handle_studio_runtime))
        .route(
            "/admin/v1/studio/scan-models",
            post(studio::handle_studio_scan_models),
        )
        .route("/admin/v1/studio/jobs", get(studio::handle_studio_list_jobs))
        .route(
            "/admin/v1/studio/jobs/{job_id}",
            get(studio::handle_studio_get_job),
        )
        .route(
            "/admin/v1/studio/jobs/{job_id}/cancel",
            post(studio::handle_studio_cancel_job),
        )
        .route(
            "/admin/v1/studio/jobs/pull",
            post(studio::handle_studio_start_pull_job),
        )
        .route(
            "/admin/v1/studio/jobs/pack",
            post(studio::handle_studio_start_pack_job),
        )
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(cors)
        .with_state(state)
}

pub(crate) fn build_error_response(
    status: StatusCode,
    kind: &str,
    code: Option<&'static str>,
    retry_after: Option<&str>,
    message: String,
) -> Response {
    let body = ApiErrorEnvelope {
        error: ApiErrorBody {
            message,
            kind: kind.to_owned(),
            code: code.map(str::to_owned),
        },
    };
    let mut resp = (status, Json(body)).into_response();
    if let Some(secs) = retry_after
        && let Ok(val) = HeaderValue::from_str(secs)
    {
        resp.headers_mut().insert(header::RETRY_AFTER, val);
    }
    resp
}

pub(crate) fn build_error_response_for(
    is_anthropic: bool,
    status: StatusCode,
    kind: &str,
    code: Option<&'static str>,
    retry_after: Option<&str>,
    message: String,
) -> Response {
    if is_anthropic {
        anthropic::build_anthropic_error_response(status, retry_after, message)
    } else {
        build_error_response(status, kind, code, retry_after, message)
    }
}

pub(crate) fn error_response(err: InferError) -> Response {
    error_response_for(false, err)
}

pub(crate) fn classify_infer_error(
    err: &InferError,
) -> (StatusCode, &'static str, Option<&'static str>, Option<&'static str>) {
    match err {
        InferError::ModelNotFound(_) => (StatusCode::NOT_FOUND, "model_not_found", None, None),
        InferError::ContextLengthExceeded { .. } => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("context_length_exceeded"),
            None,
        ),
        InferError::InvalidRequest(_) | InferError::UnsupportedArchitecture(_) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error", None, None)
        }
        InferError::TooManyRequests(_) => (
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            Some("queue_full"),
            Some("1"),
        ),
        InferError::PlacementFused(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            "placement_fused",
            None,
            Some(RETRY_AFTER_UNAVAILABLE_SECS),
        ),
        InferError::Cancelled => (StatusCode::REQUEST_TIMEOUT, "request_cancelled", None, None),
        InferError::Io(_)
        | InferError::Json(_)
        | InferError::Hal(_)
        | InferError::InvalidArtifact(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            None,
            None,
        ),
    }
}

pub(crate) fn error_response_for(is_anthropic: bool, err: InferError) -> Response {
    let (status, kind, code, retry_after) = classify_infer_error(&err);
    build_error_response_for(is_anthropic, status, kind, code, retry_after, err.to_string())
}

pub(crate) fn supervisor_error_response_for(is_anthropic: bool, err: SupervisorError) -> Response {
    let code = match &err {
        SupervisorError::WorkerUnavailable { .. } => Some("worker_recovering"),
        SupervisorError::DeviceQuarantined { .. } => Some("device_unhealthy"),
        SupervisorError::Shm(_) | SupervisorError::Internal(_) => Some("supervisor_unavailable"),
    };
    build_error_response_for(
        is_anthropic,
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        code,
        Some(RETRY_AFTER_UNAVAILABLE_SECS),
        err.to_string(),
    )
}

pub(crate) fn api_key_rejection_response(rej: ApiKeyRejection) -> Response {
    let status = StatusCode::from_u16(rej.status_code).unwrap_or(StatusCode::UNAUTHORIZED);
    let kind = if status == StatusCode::UNAUTHORIZED {
        "authentication_error"
    } else {
        "rate_limit_error"
    };
    let mut resp = build_error_response(
        status,
        kind,
        Some(rej.code),
        rej.retry_after.as_deref(),
        rej.message,
    );
    if status == StatusCode::UNAUTHORIZED {
        resp.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    }
    resp
}

pub(crate) fn api_key_rejection_response_for(is_anthropic: bool, rej: ApiKeyRejection) -> Response {
    if !is_anthropic {
        return api_key_rejection_response(rej);
    }
    let status = StatusCode::from_u16(rej.status_code).unwrap_or(StatusCode::UNAUTHORIZED);
    let mut resp = anthropic::build_anthropic_error_response(
        status,
        rej.retry_after.as_deref(),
        rej.message,
    );
    if status == StatusCode::UNAUTHORIZED {
        resp.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    }
    resp
}

pub(crate) fn server_error_response(err: ServerError) -> Response {
    server_error_response_for(false, err)
}

pub(crate) fn server_error_response_for(is_anthropic: bool, err: ServerError) -> Response {
    match err {
        ServerError::Infer(e) => error_response_for(is_anthropic, e),
        ServerError::Supervisor(e) => supervisor_error_response_for(is_anthropic, e),
        ServerError::ApiKeyRejected(rej) => api_key_rejection_response_for(is_anthropic, rej),
        ServerError::SpilloverBlocked {
            status_code,
            kind,
            code,
            message,
        } => {
            let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::BAD_GATEWAY);
            build_error_response_for(is_anthropic, status, kind, Some(code), None, message)
        }
        ServerError::BatchNotConfigured(msg) => build_error_response_for(
            is_anthropic,
            StatusCode::NOT_IMPLEMENTED,
            "not_implemented",
            Some("batch_dir_not_configured"),
            None,
            msg,
        ),
        ServerError::NotFound { code, message } => build_error_response_for(
            is_anthropic,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some(code),
            None,
            message,
        ),
        ServerError::BadRequest { code, message } => build_error_response_for(
            is_anthropic,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some(code),
            None,
            message,
        ),
        ServerError::ConfidentialBlocked { code, message } => build_error_response_for(
            is_anthropic,
            StatusCode::FORBIDDEN,
            "confidential_policy_error",
            Some(code),
            None,
            message,
        ),
        ServerError::Config(msg) => build_error_response_for(
            is_anthropic,
            StatusCode::BAD_REQUEST,
            "invalid_config_error",
            None,
            None,
            msg,
        ),
        ServerError::Io(e) => error_response_for(is_anthropic, InferError::Io(e)),
        ServerError::Json(e) => error_response_for(is_anthropic, InferError::Json(e)),
    }
}

pub(crate) fn authorize_headers(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<Option<ApiKeyLease>, Response> {
    authorize_headers_for(state, headers, false)
}

pub(crate) fn authorize_headers_for(
    state: &AppState,
    headers: &HeaderMap,
    is_anthropic: bool,
) -> Result<Option<ApiKeyLease>, Response> {
    if !state.enterprise.api_keys.is_enabled() {
        return Ok(None);
    }
    let token = extract_bearer_or_api_key(headers);
    state
        .enterprise
        .api_keys
        .authorize(token.as_deref())
        .map_err(|rej| api_key_rejection_response_for(is_anthropic, rej))
}

#[cfg(test)]
pub(crate) fn spillover_forwarded_to_response(fwd: SpilloverForwarded) -> Response {
    spillover_forwarded_to_response_with_quota(fwd, &[], None)
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn spillover_or_err_with_pii(
    state: &AppState,
    trigger: SpilloverTrigger,
    no_disk_cache: bool,
    endpoint_path: &str,
    outbound_json: &[u8],
    is_anthropic: bool,
    pii_session: Option<RedactSession>,
    api_key_lease: &mut Option<ApiKeyLease>,
) -> Result<Option<Response>, Response> {
    match state
        .enterprise
        .spillover
        .try_forward_with_pii(
            trigger,
            no_disk_cache,
            false,
            endpoint_path,
            outbound_json,
            is_anthropic,
            pii_session,
        )
        .await
    {
        Ok(Some(fwd)) => {
            let mut resp =
                spillover_forwarded_to_response_with_quota(fwd, outbound_json, api_key_lease.take());
            attach_inference_headers(
                &mut resp,
                state.enterprise.config.audit_headers,
                false,
                DiskWriteAuditValue::Exact(0),
                ExactCacheStatus::Bypass,
            );
            Ok(Some(resp))
        }
        Ok(None) => Ok(None),
        Err(err) => {
            let mut blocked_resp = server_error_response_for(is_anthropic, err);
            attach_inference_headers(
                &mut blocked_resp,
                state.enterprise.config.audit_headers,
                no_disk_cache,
                DiskWriteAuditValue::Exact(0),
                ExactCacheStatus::Bypass,
            );
            Err(blocked_resp)
        }
    }
}

pub(crate) fn finish_json_response(
    state: &AppState,
    payload_bytes: Vec<u8>,
    cache_key: Option<ExactCacheKey>,
    cache_eligible: bool,
    cache_status: ExactCacheStatus,
    no_disk_cache: bool,
    disk_write_bytes: u64,
) -> Response {
    if cache_status == ExactCacheStatus::Miss
        && let Some(key) = cache_key
    {
        state.enterprise.exact_cache.insert(
            key,
            CachedPayload {
                content_type: "application/json",
                body: payload_bytes.clone(),
            },
            cache_eligible,
            no_disk_cache,
        );
    }
    let mut resp = Response::new(Body::from(payload_bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    attach_inference_headers(
        &mut resp,
        state.enterprise.config.audit_headers,
        no_disk_cache,
        DiskWriteAuditValue::Exact(if no_disk_cache { 0 } else { disk_write_bytes }),
        cache_status,
    );
    resp
}

#[must_use]
pub(crate) fn cached_hit_response(
    state: &AppState,
    cached: CachedPayload,
    no_disk_cache: bool,
) -> Response {
    let mut resp = Response::new(Body::from(cached.body));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(cached.content_type),
    );
    attach_inference_headers(
        &mut resp,
        state.enterprise.config.audit_headers,
        no_disk_cache,
        DiskWriteAuditValue::Exact(0),
        ExactCacheStatus::Hit,
    );
    resp
}

#[must_use]
pub(crate) fn extract_bearer_or_api_key(headers: &HeaderMap) -> Option<String> {
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let trimmed = auth.trim();
        if trimmed.len() > 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            let tok = trimmed[7..].trim();
            if !tok.is_empty() {
                return Some(tok.to_owned());
            }
        }
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

#[must_use]
pub(crate) fn has_no_disk_cache_header(headers: &HeaderMap) -> bool {
    headers
        .get_all("x-prism-no-disk-cache")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

#[must_use]
pub(crate) fn extract_request_lane(
    headers: &HeaderMap,
    default_priority: i32,
) -> (RequestLane, i32) {
    if let Some(lane_raw) = headers
        .get(HEADER_PRISM_LANE)
        .and_then(|v| v.to_str().ok())
    {
        if lane_raw.trim().eq_ignore_ascii_case("batch") {
            return (RequestLane::Batch, -10);
        }
        if lane_raw.trim().eq_ignore_ascii_case("interactive") {
            return (RequestLane::Interactive, 0);
        }
    }
    if let Some(prio_raw) = headers
        .get(HEADER_PRISM_PRIORITY)
        .and_then(|v| v.to_str().ok())
        && let Ok(prio) = prio_raw.trim().parse::<i32>()
    {
        return (RequestLane::from_priority(prio), prio);
    }
    (
        RequestLane::from_priority(default_priority),
        default_priority,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{Method, Request};
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, HardwareConfig};
    use tower::ServiceExt;

    #[tokio::test]
    async fn router_enforces_configured_body_and_file_upload_limits()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let default_state = AppState::new(Arc::clone(&pool), 1, 4, 1_000);
        assert_eq!(default_state.max_body_bytes, 32 * 1024 * 1024);
        assert_eq!(default_state.max_file_upload_bytes, 256 * 1024 * 1024);

        // Verify payloads exceeding Axum's 2 MiB default succeed past the body-limit layer.
        let default_router = build_router(default_state);
        let over_2mib_req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(vec![b' '; 2 * 1024 * 1024 + 64]))?;
        let over_2mib_resp = default_router.oneshot(over_2mib_req).await?;
        assert_ne!(over_2mib_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let custom_state = AppState::new(pool, 1, 4, 1_000).with_body_limits(128, 512);
        let custom_router = build_router(custom_state);

        let too_large_chat = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(vec![b' '; 256]))?;
        let chat_resp = custom_router.clone().oneshot(too_large_chat).await?;
        assert_eq!(chat_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let allowed_file = Request::builder()
            .method(Method::POST)
            .uri("/v1/files")
            .header(header::CONTENT_TYPE, "application/jsonl")
            .body(Body::from(vec![b'a'; 256]))?;
        let file_ok_resp = custom_router.clone().oneshot(allowed_file).await?;
        assert_ne!(file_ok_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let too_large_file = Request::builder()
            .method(Method::POST)
            .uri("/v1/files")
            .header(header::CONTENT_TYPE, "application/jsonl")
            .body(Body::from(vec![b'a'; 600]))?;
        let file_reject_resp = custom_router.oneshot(too_large_file).await?;
        assert_eq!(file_reject_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        Ok(())
    }

    #[test]
    fn has_no_disk_cache_header_honors_any_true_value_across_duplicate_headers() {
        let mut hdrs = HeaderMap::new();
        hdrs.append("x-prism-no-disk-cache", HeaderValue::from_static("false"));
        assert!(!has_no_disk_cache_header(&hdrs));
        hdrs.append("x-prism-no-disk-cache", HeaderValue::from_static("true"));
        assert!(has_no_disk_cache_header(&hdrs));

        let mut hdrs_one = HeaderMap::new();
        hdrs_one.append("x-prism-no-disk-cache", HeaderValue::from_static("0"));
        hdrs_one.append("x-prism-no-disk-cache", HeaderValue::from_static("1"));
        assert!(has_no_disk_cache_header(&hdrs_one));
    }
}
