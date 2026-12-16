//! OpenAI-compatible HTTP serving endpoints, health probes, Prometheus metrics, and Admin control plane.
//!
//! Implements `/v1/chat/completions` (streaming SSE + non-streaming), `/v1/responses`,
//! `/v1/embeddings`, `/v1/rerank`, `/v1/models`, `/healthz`, `/healthz/devices`, `/metrics`,
//! `/admin/v1/topology`, `/admin/v1/models/reconcile`, and `/admin/v1/models/{model_id}/residency`.

#[path = "chat/metrics.rs"]
mod metrics;
#[path = "chat/retrieval.rs"]
mod retrieval;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use prism_engine::error::InferError;
use prism_engine::frontend::{StructuredGrammarPlan, ToolChoiceConstraint};
use prism_engine::loader::prism_pack::quant_scheme_name;
use prism_engine::policy::exact_cache::{ExactCache, ExactCacheKey};
use prism_engine::policy::normalize_submit_envelope;
use prism_engine::policy::pii::{RedactSession, RedactStreamRestorer};
use prism_engine::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, PreparedChat};
use prism_engine::runtime::encoder::l2_normalize_slice;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::runtime::vision::mix_media_attachments_salt;
use prism_engine::scheduler::{
    LpmDispatchPermit, RequestLane, VegasBatchLease,
};
use prism_engine::scheduler::telemetry::global_telemetry;
use prism_protocol::{
    EngineRuntimeStatus, EngineSubmitEnvelope, ExactCacheStatus, ModelTaskKind,
    ReconcileModelState, ReconcileModelTarget, ReconcileModelsRequest, ReconcileModelsResponse,
    ResidencySwitchRequest,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::adapter::http::{
    AppState, CancellableSseStream, ConfidentialStreamDropGuard, SSE_CHANNEL_CAPACITY,
    attach_streaming_inference_headers, authorize_admin_headers, authorize_admin_mutation,
    authorize_headers, build_error_response, cached_hit_response, error_response,
    extract_request_lane, finish_json_response, spillover_or_err_with_pii,
    supervisor_error_response, validate_admin_paths,
};
use crate::app::dispatch::{
    build_lpm_dispatch_request, build_responses_output_items, canonical_json_bytes,
    collect_messages_and_media, extract_cached_total_tokens, inject_openai_tools_into_messages,
    next_scoped_id, redact_chat_messages, resolve_sampling_params, restore_tool_calls,
};
use crate::domain::{
    ApiErrorBody, ApiErrorEnvelope, BackendAvailabilityDto, ChatAssistantMessage, ChatChoice,
    ChatCompletionRequest, ChatCompletionResponse, DeviceHealthStatus, DevicesHealthzResponse, EmbeddingItem,
    EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, ExecPlanTopologySummary,
    HealthzCapabilities, HealthzResponse, ModelListItem, ModelTopologyArtifact, ModelsListResponse,
    PromptTokensDetails, RETRY_AFTER_UNAVAILABLE_SECS, RerankDocumentInput, RerankRequest,
    RerankResponse, RerankResultItem, ResponsesApiRequest, ResponsesApiResponse,
    ResponsesInputDto, ResponsesUsageStats, SamplingOverrides, ShmOverallState, SpilloverTrigger,
    StopSequencesDto, SupervisorOverallStatus, ToolChoice, ToolChoiceMode, TopologyResponse,
    UnloadModelResponse, UsageStats,
};
use crate::infra::enterprise::api_keys::ApiKeyLease;
use crate::infra::enterprise::redact_json_bytes_for_spillover;
use crate::infra::supervisor::ShmRequestLease;

fn trigger_background_shm_recovery(state: &AppState) {
    let expired = state.shm_supervisor.detect_unhealthy_workers(Instant::now());
    for worker_id in expired {
        let sup = Arc::clone(&state.shm_supervisor);
        tokio::task::spawn_blocking(move || {
            if let Err(err) = sup.recover_worker(&worker_id) {
                tracing::warn!(worker_id = %worker_id, error = %err, "background SHM worker recovery failed");
            }
        });
    }
}

fn probe_http_response<T: Serialize>(dispatchable: bool, body: T) -> Response {
    if dispatchable {
        (StatusCode::OK, Json(body)).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, RETRY_AFTER_UNAVAILABLE_SECS)],
            Json(body),
        )
            .into_response()
    }
}

fn refresh_supervisors(state: &AppState) {
    state.health_guard.refresh(state.pool.device(), false);
    trigger_background_shm_recovery(state);
}

fn build_devices_healthz_payload(state: &AppState) -> DevicesHealthzResponse {
    let devices = state.health_guard.snapshot();
    let shm_supervisor = state.shm_supervisor.snapshot();
    let healthy_device_count = devices.iter().filter(|d| d.dispatchable).count();
    let quarantined_device_count = devices
        .iter()
        .filter(|d| d.status == DeviceHealthStatus::Quarantined)
        .count();
    let throttled_count = devices
        .iter()
        .filter(|d| d.status == DeviceHealthStatus::ThrottledDegraded)
        .count();
    let dispatchable = healthy_device_count > 0
        && shm_supervisor.healthy_workers > 0
        && shm_supervisor.overall_state != ShmOverallState::Faulted;
    let status = if !dispatchable {
        if shm_supervisor.recovering_workers > 0 {
            SupervisorOverallStatus::Recovering
        } else {
            SupervisorOverallStatus::Unhealthy
        }
    } else if quarantined_device_count > 0
        || throttled_count > 0
        || shm_supervisor.recovering_workers > 0
        || shm_supervisor.faulted_workers > 0
    {
        SupervisorOverallStatus::Degraded
    } else {
        SupervisorOverallStatus::Healthy
    };
    let local_backends = state
        .local_hardware_probe
        .backends
        .iter()
        .map(BackendAvailabilityDto::from)
        .collect();
    DevicesHealthzResponse {
        status,
        version: prism_protocol::PRISM_ENGINE_VERSION.to_owned(),
        engine_version: prism_protocol::PRISM_ENGINE_VERSION.to_owned(),
        format_version: prism_protocol::PRISM_FORMAT_VERSION,
        backend: state.pool.device().info().backend,
        dispatchable,
        healthy_device_count,
        quarantined_device_count,
        devices,
        shm_supervisor,
        concurrency: state.request_tracker.snapshot(state),
        nvidia_driver_cuda: state.local_hardware_probe.nvidia_driver_cuda.clone(),
        cublaslt_library: state.local_hardware_probe.cublaslt_library.clone(),
        cpu_simd_arch: state.local_hardware_probe.cpu_simd_arch.clone(),
        local_backends,
    }
}

#[utoipa::path(
    get,
    path = "/healthz",
    tag = "health",
    responses(
        (status = 200, description = "Service & hardware readiness probe", body = HealthzResponse),
        (status = 503, description = "Service or device unavailable", body = HealthzResponse)
    )
)]
pub(crate) async fn handle_healthz(State(state): State<AppState>) -> Response {
    refresh_supervisors(&state);
    let payload = build_devices_healthz_payload(&state);
    let info = state.pool.device().info();
    let body = HealthzResponse {
        status: if payload.dispatchable { "ok" } else { "unhealthy" },
        version: prism_protocol::PRISM_ENGINE_VERSION,
        engine_version: prism_protocol::PRISM_ENGINE_VERSION,
        format_version: prism_protocol::PRISM_FORMAT_VERSION,
        backend: info.backend,
        active_backends: vec![info.backend],
        arch_tag: info.arch_tag.clone(),
        device_name: info.device_name.clone(),
        capabilities: HealthzCapabilities {
            is_unified_memory: info.is_unified_memory,
            supports_hw_fp8: info.supports_hw_fp8,
            supports_hw_nvfp4: info.supports_hw_nvfp4,
            supports_w4_kernel: info.supports_w4_kernel,
            supports_metal4_tensor_ops: info.supports_metal4_tensor_ops,
            supports_graph_capture: info.supports_graph_capture,
        },
        models: state.pool.list_states(),
    };
    probe_http_response(payload.dispatchable, body)
}

#[utoipa::path(
    get,
    path = "/healthz/devices",
    tag = "health",
    responses(
        (status = 200, description = "Detailed device health and SHM supervisor status", body = DevicesHealthzResponse),
        (status = 503, description = "Device quarantined or supervisor faulted", body = DevicesHealthzResponse)
    )
)]
pub(crate) async fn handle_healthz_devices(State(state): State<AppState>) -> Response {
    refresh_supervisors(&state);
    let payload = build_devices_healthz_payload(&state);
    probe_http_response(payload.dispatchable, payload)
}

#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "inference",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "Loaded and configured models with telemetry summary", body = ModelsListResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_list_models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    let default_backend = state.pool.device().info().backend;
    let data = state
        .pool
        .list_states()
        .into_iter()
        .map(|m| {
            let placement = state.pool.placement_decision(&m.model_id);
            let active_backend = placement
                .as_ref()
                .map_or(default_backend, |p| p.active_execution_backend);
            let quant_scheme = state
                .pool
                .artifact_metadata(&m.model_id)
                .map(|a| a.quant_scheme)
                .or_else(|| {
                    placement.map(|p| {
                        quant_scheme_name(p.resolved_quantization).to_owned()
                    })
                });
            let weight_fingerprint = state.pool.weight_fingerprint(&m.model_id);
            ModelListItem {
                id: m.model_id,
                object: "model",
                owned_by: "prism-infer",
                runtime_status: m.runtime_status,
                placement_tier: m.placement_tier,
                active_backend,
                quant_scheme,
                weight_fingerprint,
            }
        })
        .collect();
    Json(ModelsListResponse {
        object: "list",
        data,
        telemetry: global_telemetry()
            .snapshot()
            .structured_summary(),
    })
    .into_response()
}

pub(crate) async fn handle_dashboard_snapshot_auth(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    crate::adapter::http::dashboard::handle_dashboard_snapshot(State(state))
        .await
        .into_response()
}

#[utoipa::path(
    get,
    path = "/metrics",
    tag = "health",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "Prometheus exposition metrics", content_type = "text/plain; version=0.0.4", body = String),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_metrics(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    let out = metrics::render_metrics(&state);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        out,
    )
        .into_response()
}

#[utoipa::path(
    get,
    path = "/admin/v1/topology",
    tag = "admin",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "Cluster device topology, loaded models, and compiled execution plans", body = TopologyResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_topology(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = authorize_admin_headers(&state, &headers) {
        return resp;
    }
    refresh_supervisors(&state);
    let payload = build_devices_healthz_payload(&state);
    let info = state.pool.device().info();
    let models = state.pool.list_states();
    let model_artifacts = models
        .iter()
        .map(|m| {
            let artifact_meta = state.pool.artifact_metadata(&m.model_id);
            let exec_plan = state.pool.compiled_exec_plan(&m.model_id, 1).map(|plan| {
                ExecPlanTopologySummary {
                    model_type: plan.model_type,
                    num_layers: plan.num_layers,
                    op_count: plan.ops.len(),
                    gemm_crossover: plan.gemm_crossover,
                    has_native_mtp: plan.has_native_mtp,
                }
            });
            ModelTopologyArtifact {
                model_id: m.model_id.clone(),
                artifact_meta,
                exec_plan,
            }
        })
        .collect();
    Json(TopologyResponse {
        version: prism_protocol::PRISM_ENGINE_VERSION,
        engine_version: prism_protocol::PRISM_ENGINE_VERSION,
        format_version: prism_protocol::PRISM_FORMAT_VERSION,
        backend: info.backend,
        device_name: info.device_name.clone(),
        total_memory_bytes: info.total_memory_bytes,
        available_memory_bytes: info.available_memory_bytes,
        is_unified_memory: info.is_unified_memory,
        dispatchable: payload.dispatchable,
        devices: payload.devices,
        models,
        model_artifacts,
        concurrency: payload.concurrency,
    })
    .into_response()
}

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<UsageStats>,
}

#[derive(Debug, Serialize)]
struct ChatChunkChoice {
    index: usize,
    delta: ChatChunkDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct ChatChunkToolCall {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: prism_engine::frontend::ParsedToolFunction,
}

#[derive(Debug, Serialize)]
struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ChatChunkToolCall>>,
}

pub(crate) fn check_dispatch_and_bind(
    state: &AppState,
    model_id: &str,
) -> Result<(Arc<AtomicBool>, ShmRequestLease), Response> {
    refresh_supervisors(state);
    let cancel = Arc::new(AtomicBool::new(false));
    let (_dev_id, lease) = state
        .shm_supervisor
        .bind_request_cancel(Some(model_id), Some(&state.health_guard), Arc::clone(&cancel))
        .map_err(supervisor_error_response)?;
    Ok((cancel, lease))
}

pub(crate) fn ensure_not_interrupted(cancel: &AtomicBool) -> Result<(), Response> {
    if cancel.load(Ordering::Acquire) {
        return Err(build_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            Some("worker_recovering"),
            Some(RETRY_AFTER_UNAVAILABLE_SECS),
            "worker interrupted during queue wait".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn extract_submit_envelope(headers: &HeaderMap) -> EngineSubmitEnvelope {
    let raw_salt = headers
        .get("x-prism-cache-salt")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    let no_disk_cache = headers
        .get("x-prism-no-disk-cache")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        });
    let (_, priority) = extract_request_lane(headers, 0);
    normalize_submit_envelope(EngineSubmitEnvelope {
        cache_salt: raw_salt,
        no_disk_cache,
        priority,
        ..Default::default()
    })
}

pub(crate) fn parse_json_bytes<T: for<'de> Deserialize<'de>>(body: &[u8]) -> Result<T, Response> {
    serde_json::from_slice::<T>(body)
        .map_err(|e| error_response(InferError::InvalidRequest(format!("invalid JSON body: {e}"))))
}

pub(crate) struct AcquiredInferSlot {
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) shm_lease: ShmRequestLease,
    pub(crate) permit: LpmDispatchPermit,
    pub(crate) vegas_lease: Option<VegasBatchLease>,
    pub(crate) lane: RequestLane,
    pub(crate) req_start: Instant,
}

pub(crate) fn tool_choice_constraint(choice: Option<&ToolChoice>) -> Option<ToolChoiceConstraint<'_>> {
    choice.map(|c| match c {
        ToolChoice::Mode(ToolChoiceMode::Auto) => ToolChoiceConstraint::Auto,
        ToolChoice::Mode(ToolChoiceMode::None) => ToolChoiceConstraint::None,
        ToolChoice::Mode(ToolChoiceMode::Required) => ToolChoiceConstraint::Required,
        ToolChoice::ChatFunction(named) => ToolChoiceConstraint::Named(named.function.name.as_str()),
        ToolChoice::ResponsesFunction(named) => ToolChoiceConstraint::Named(named.name.as_str()),
    })
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn acquire_infer_slot_with_spillover(
    state: &AppState,
    headers: &HeaderMap,
    model_id: &str,
    prompt: Option<(&Arc<CausalLmModel>, &PreparedChat, usize)>,
    envelope: &EngineSubmitEnvelope,
    endpoint_path: &str,
    outbound_json: &[u8],
    is_anthropic: bool,
    pii_session: &mut Option<RedactSession>,
    api_key_lease: &mut Option<ApiKeyLease>,
) -> Result<AcquiredInferSlot, Response> {
    let req_start = Instant::now();
    let (cancel, shm_lease) = check_dispatch_and_bind(state, model_id)?;
    let (lane, _) = extract_request_lane(headers, envelope.priority);
    let vegas_lease = match state.enterprise.vegas.try_acquire_lane(lane) {
        Ok(lease) => lease,
        Err(err) => {
            if let Some(resp) = spillover_or_err_with_pii(
                state,
                SpilloverTrigger::QueueSaturated,
                envelope.no_disk_cache,
                endpoint_path,
                outbound_json,
                is_anthropic,
                pii_session.take(),
                api_key_lease,
            )
            .await?
            {
                return Err(resp);
            }
            return Err(error_response(err));
        }
    };
    let permit = match acquire_concurrency_with_backpressure(state, model_id, envelope, prompt).await {
        Ok(p) => p,
        Err(InferError::TooManyRequests(msg)) => {
            if let Some(resp) = spillover_or_err_with_pii(
                state,
                SpilloverTrigger::QueueSaturated,
                envelope.no_disk_cache,
                endpoint_path,
                outbound_json,
                is_anthropic,
                pii_session.take(),
                api_key_lease,
            )
            .await?
            {
                return Err(resp);
            }
            return Err(error_response(InferError::TooManyRequests(msg)));
        }
        Err(e) => return Err(error_response(e)),
    };
    ensure_not_interrupted(&cancel)?;
    Ok(AcquiredInferSlot {
        cancel,
        shm_lease,
        permit,
        vegas_lease,
        lane,
        req_start,
    })
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn resolve_causal_with_spillover(
    state: &AppState,
    model_id: &str,
    envelope: &EngineSubmitEnvelope,
    endpoint_path: &str,
    outbound_json: &[u8],
    is_anthropic: bool,
    pii_session: &mut Option<RedactSession>,
    api_key_lease: &mut Option<ApiKeyLease>,
) -> Result<Arc<CausalLmModel>, Response> {
    let model_state = state
        .pool
        .list_states()
        .into_iter()
        .find(|m| m.model_id == model_id);
    if state.enterprise.spillover.is_enabled()
        && let Some(st) = model_state.as_ref()
    {
        if st.runtime_status == EngineRuntimeStatus::Starting {
            if let Some(resp) = spillover_or_err_with_pii(
                state,
                SpilloverTrigger::WakeWindowTimeout,
                envelope.no_disk_cache,
                endpoint_path,
                outbound_json,
                is_anthropic,
                pii_session.take(),
                api_key_lease,
            )
            .await?
            {
                return Err(resp);
            }
        } else if st.runtime_status == EngineRuntimeStatus::Sleeping {
            let pool = Arc::clone(&state.pool);
            let id = model_id.to_owned();
            let wake_timeout = Duration::from_millis(state.queue_timeout_ms.min(2_000));
            let wake_res = tokio::time::timeout(
                wake_timeout,
                tokio::task::spawn_blocking(move || pool.get_causal(&id)),
            )
            .await;
            match wake_res {
                Ok(Ok(Ok(m))) => return Ok(m),
                Ok(Ok(Err(e))) if matches!(e, InferError::PlacementFused(_)) => {
                    if let Some(resp) = spillover_or_err_with_pii(
                        state,
                        SpilloverTrigger::WakeWindowTimeout,
                        envelope.no_disk_cache,
                        endpoint_path,
                        outbound_json,
                        is_anthropic,
                        pii_session.take(),
                        api_key_lease,
                    )
                    .await?
                    {
                        return Err(resp);
                    }
                    return Err(error_response(e));
                }
                Ok(Ok(Err(e))) => return Err(error_response(e)),
                Ok(Err(e)) => {
                    return Err(error_response(InferError::InvalidRequest(format!(
                        "wake worker join error: {e}"
                    ))));
                }
                Err(_) => {
                    if let Some(resp) = spillover_or_err_with_pii(
                        state,
                        SpilloverTrigger::WakeWindowTimeout,
                        envelope.no_disk_cache,
                        endpoint_path,
                        outbound_json,
                        is_anthropic,
                        pii_session.take(),
                        api_key_lease,
                    )
                    .await?
                    {
                        return Err(resp);
                    }
                    return Err(error_response(InferError::TooManyRequests(format!(
                        "model '{model_id}' wake window timed out"
                    ))));
                }
            }
        }
    }

    let result = if model_state.is_some_and(|st| st.runtime_status == EngineRuntimeStatus::Sleeping) {
        let pool = Arc::clone(&state.pool);
        let id = model_id.to_owned();
        tokio::task::spawn_blocking(move || pool.get_causal(&id)).await
            .map_err(|err| error_response(InferError::InvalidRequest(format!("wake worker failed: {err}"))))?
    } else {
        state.pool.get_causal(model_id)
    };
    match result {
        Ok(m) => Ok(m),
        Err(e @ InferError::PlacementFused(_)) => {
            if let Some(resp) = spillover_or_err_with_pii(
                state,
                SpilloverTrigger::WakeWindowTimeout,
                envelope.no_disk_cache,
                endpoint_path,
                outbound_json,
                is_anthropic,
                pii_session.take(),
                api_key_lease,
            )
            .await?
            {
                return Err(resp);
            }
            Err(error_response(e))
        }
        Err(e) => Err(error_response(e)),
    }
}

pub(crate) async fn acquire_concurrency_with_backpressure(
    state: &AppState,
    model_id: &str,
    envelope: &EngineSubmitEnvelope,
    prompt: Option<(&Arc<CausalLmModel>, &PreparedChat, usize)>,
) -> Result<LpmDispatchPermit, InferError> {
    let (req, model_cap) = build_lpm_dispatch_request(model_id, envelope, prompt);
    let probe = prompt.map(|(m, _, _)| Arc::clone(m) as Arc<dyn prism_engine::scheduler::PrefixLookup>);
    let permit = state
        .dispatcher
        .acquire_with_model_cap(
            req,
            Some(state.pool.radix()),
            Duration::from_millis(state.queue_timeout_ms),
            probe,
            model_cap,
        )
        .await?;
    if let Some((_, p, budget)) = prompt {
        permit.update_sequence_stats(p.tokens().len().div_ceil(prism_engine::scheduler::kv_pool::KV_BLOCK_SIZE), budget);
    }
    Ok(permit)
}

#[utoipa::path(
    post,
    path = "/v1/chat/completions",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = ChatCompletionRequest,
    responses(
        (status = 200, description = "OpenAI-compatible chat completion response", body = ChatCompletionResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers(&state, &headers) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: ChatCompletionRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let explicit_thinking = req.enable_thinking.or_else(|| {
        req.reasoning_effort
            .as_deref()
            .map(|e| !e.eq_ignore_ascii_case("none"))
    });
    let grammar_plan = match StructuredGrammarPlan::from_request_with_tool_choice(
        req.response_format.as_ref(),
        tool_choice_constraint(req.tool_choice.as_ref()),
        &req.tools,
        explicit_thinking,
    ) {
        Ok(plan) => plan,
        Err(e) => return error_response(e),
    };
    let tools_disabled = req.tool_choice.as_ref().is_some_and(ToolChoice::is_none);

    let mut envelope = extract_submit_envelope(&headers);
    let mut pii_session = state
        .enterprise
        .config
        .pii_redaction
        .then(|| state.enterprise.pii.start_session());
    let outbound_json = if state.enterprise.config.pii_redaction && state.enterprise.spillover.is_enabled() {
        redact_json_bytes_for_spillover(&body, pii_session.as_mut())
    } else {
        body.to_vec()
    };

    let spec = state.pool.model_spec(&req.model);
    let stop_sequences = req
        .stop
        .map(StopSequencesDto::into_vec)
        .unwrap_or_default();
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);

    let mut messages = Vec::with_capacity(req.messages.len() + usize::from(!tools_disabled && !req.tools.is_empty()));
    let media_attachments =
        match collect_messages_and_media(req.messages, spec.as_ref(), &mut messages) {
            Ok(media) => media,
            Err(e) => return error_response(e),
        };
    redact_chat_messages(&mut messages, pii_session.as_mut());
    let predicted_text = req.prediction.map(|pred| {
        let raw = pred.content.into_text();
        if let Some(sess) = pii_session.as_mut() {
            sess.redact_text(&raw)
        } else {
            raw
        }
    });
    mix_media_attachments_salt(&mut envelope, &media_attachments);

    let canonical_body = canonical_json_bytes(&body);
    let request_hash = ExactCache::hash_parts(&[
        b"chat",
        &canonical_body,
        &[u8::from(state.enterprise.config.pii_redaction)],
    ]);
    let model_name = req.model.clone();

    // Check ExactCache before waking a sleeping model when deterministic parameters are known.
    let mut prechecked_cache: Option<(ExactCacheKey, ExactCacheStatus)> = None;
    if let Some(spec_ref) = spec.as_ref()
        && matches!(
            spec_ref.task,
            ModelTaskKind::Chat | ModelTaskKind::ChatMultimodal
        )
        && !req.stream
        && !envelope.no_disk_cache
        && state.enterprise.exact_cache.is_enabled()
        && state.pool.list_states().into_iter().any(|m| {
            m.model_id == spec_ref.id && m.runtime_status == EngineRuntimeStatus::Sleeping
        })
        && req
            .temperature
            .unwrap_or(spec_ref.defaults.temperature)
            .abs()
            <= f32::EPSILON
        && let Some(weight_fp) = state.pool.weight_fingerprint(&model_name)
    {
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: weight_fp,
            request_hash: request_hash.clone(),
        };
        let (status, cached_hit) =
            state
                .enterprise
                .exact_cache
                .get(&key, true, envelope.no_disk_cache);
        if let Some(hit) = cached_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, envelope.no_disk_cache);
        }
        prechecked_cache = Some((key, status));
    }

    let model = match resolve_causal_with_spillover(
        &state,
        &req.model,
        &envelope,
        "/v1/chat/completions",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };

    let native_tools = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else if model.tokenizer.supports_native_tools() {
        req.tools
    } else {
        inject_openai_tools_into_messages(&req.tools, &mut messages);
        Vec::new()
    };
    let params = resolve_sampling_params(
        SamplingOverrides {
            max_tokens: req.max_tokens,
            default_max_tokens: 512,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            seed: req.seed,
        },
        spec.as_ref(),
        &model,
    );

    let cache_eligible = !req.stream && params.temperature.abs() <= f32::EPSILON;
    let (cache_key, cache_status) = if let Some((key, status)) = prechecked_cache {
        (key, status)
    } else {
        let weight_fp = model.weight_fingerprint().to_owned();
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: weight_fp,
            request_hash,
        };
        let (status, cached_hit) =
            state
                .enterprise
                .exact_cache
                .get(&key, cache_eligible, envelope.no_disk_cache);
        if let Some(hit) = cached_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, envelope.no_disk_cache);
        }
        (key, status)
    };

    let mut prepared = match model.prepare_chat(
        &messages, !media_attachments.is_empty(), grammar_plan.as_ref(), Some(&native_tools), explicit_thinking,
    ) {
        Ok(prompt) if headers.get("x-prism-cache-salt")
            .and_then(|value| value.to_str().ok()).is_some_and(|s| !s.trim().is_empty()) => prompt,
        Ok(prompt) => prompt.request_local(),
        Err(err) => return error_response(err),
    };
    if let Some(pred_text) = predicted_text.as_deref().filter(|s| !s.is_empty()) {
        let pred_tokens = model.tokenizer.encode(pred_text, false);
        if !pred_tokens.is_empty() {
            prepared = prepared.with_predicted_tokens(pred_tokens);
        }
    }
    let slot = match acquire_infer_slot_with_spillover(
        &state,
        &headers,
        &model_name,
        Some((&model, &prepared, params.max_tokens)),
        &envelope,
        "/v1/chat/completions",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let (created, req_id) = next_scoped_id("chatcmpl", '-');

    if !req.stream {
        let pool = Arc::clone(&state.pool);
        let (mut http_guard, worker_guard) =
            state
                .request_tracker
                .begin_request(slot.shm_lease, slot.cancel, slot.permit);
        let vegas = Arc::clone(&state.enterprise.vegas);
        let vegas_lease = slot.vegas_lease;
        let lane = slot.lane;
        let req_start = slot.req_start;
        let res = tokio::task::spawn_blocking(move || {
            let _vegas_lease = vegas_lease;
            if worker_guard.is_cancelled() {
                worker_guard.mark_aborted();
                return Err(InferError::Cancelled);
            }
            let mut parser = prepared.parser(stop_sequences);
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut tool_calls = Vec::new();
            let mut ttft_recorded = false;
            let cancel_flag = worker_guard.cancel_flag();
            let stop_abort = AtomicBool::new(false);
            let gen_req = GenerateChatRequest {
                messages: &messages,
                media: &media_attachments,
                params: &params,
                envelope: &envelope,
                cancel: cancel_flag,
            };

            let out_res = model.generate_prepared_chat(
                &gen_req,
                grammar_plan.as_ref(),
                prepared.with_progress(worker_guard.progress()),
                Some(&stop_abort),
                pool.radix(),
                |piece| {
                    if !ttft_recorded {
                        ttft_recorded = true;
                        vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    let delta = parser.push(piece);
                    content.push_str(&delta.content);
                    reasoning.push_str(&delta.reasoning_content);
                    tool_calls.extend(delta.tool_calls);
                    if delta.hit_stop {
                        stop_abort.store(true, Ordering::Release);
                    }
                },
            );
            let mut out = match out_res {
                Ok(o) => o,
                Err(e) => {
                    worker_guard.mark_aborted();
                    return Err(e);
                }
            };
            if !ttft_recorded {
                vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
            }
            let tail = parser.finish();
            content.push_str(&tail.content);
            reasoning.push_str(&tail.reasoning_content);
            tool_calls.extend(tail.tool_calls);
            if let Some(sess) = pii_session.as_ref() {
                content = sess.restore_text(&content);
                reasoning = sess.restore_text(&reasoning);
                restore_tool_calls(&mut tool_calls, Some(sess));
            }
            if parser.is_stopped() {
                out.finish_reason = "stop".to_owned();
            } else if !tool_calls.is_empty() {
                out.finish_reason = "tool_calls".to_owned();
            }
            worker_guard.mark_completed();
            Ok::<_, InferError>((out, content, reasoning, tool_calls, envelope.no_disk_cache))
        })
        .await;

        http_guard.mark_finished();
        return match res {
            Ok(Ok((out, content, reasoning, tool_calls, no_disk_cache))) => {
                let total_tokens = out.prompt_tokens + out.completion_tokens;
                if let Some(lease) = api_key_lease {
                    lease.record_tokens(total_tokens as u64);
                }
                let disk_write_bytes = if no_disk_cache {
                    0
                } else {
                    out.disk_write_bytes
                };
                let resp_dto = ChatCompletionResponse {
                    id: req_id,
                    object: "chat.completion",
                    created,
                    model: model_name,
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatAssistantMessage {
                            role: "assistant",
                            content,
                            reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                        },
                        finish_reason: out.finish_reason,
                    }],
                    usage: UsageStats {
                        prompt_tokens: out.prompt_tokens,
                        completion_tokens: out.completion_tokens,
                        total_tokens,
                        prompt_tokens_details: Some(PromptTokensDetails {
                            cached_tokens: out.radix_hit_tokens,
                        }),
                    },
                };
                let Ok(bytes) = serde_json::to_vec(&resp_dto) else {
                    return error_response(InferError::InvalidRequest(
                        "failed to serialize chat completion response".to_owned(),
                    ));
                };
                finish_json_response(
                &state,
                    bytes,
                    Some(cache_key),
                    cache_eligible,
                    cache_status,
                    no_disk_cache,
                    disk_write_bytes,
                )
            }
            Ok(Err(e)) => error_response(e),
            Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
        };
    }

    // Streaming SSE response with <1ms disconnect cancellation, UTF-8 holdback, & sliding-window PII restoration
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
    let (http_guard, worker_guard) =
        state
            .request_tracker
            .begin_request(slot.shm_lease, slot.cancel, slot.permit);
    let pool = Arc::clone(&state.pool);
    let vegas = Arc::clone(&state.enterprise.vegas);
    let vegas_lease = slot.vegas_lease;
    let lane = slot.lane;
    let req_start = slot.req_start;
    let audit_headers = state.enterprise.config.audit_headers;
    let no_disk_cache = envelope.no_disk_cache;
    let prompt_tokens_for_quota = {
        let exact = prepared.tokens().len();
        if exact > 0 {
            exact
        } else {
            model.estimate_chat_prompt_tokens(&messages)
        }
    };
    let mut extra_sensitive = vec![outbound_json];
    if let Some(pred) = predicted_text {
        extra_sensitive.push(pred.into_bytes());
    }
    let mut drop_guard = ConfidentialStreamDropGuard::new(
        Arc::clone(&pool),
        no_disk_cache,
        envelope.cache_salt.clone(),
        messages,
        extra_sensitive,
    );

    tokio::task::spawn_blocking(move || {
        let _vegas_lease = vegas_lease;
        if worker_guard.is_cancelled() {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(prompt_tokens_for_quota as u64);
            }
            worker_guard.mark_aborted();
            return;
        }
        let send_chunk = |delta: ChatChunkDelta,
                          finish_reason: Option<String>,
                          usage: Option<UsageStats>|
         -> bool {
            let chunk = ChatCompletionChunk {
                id: req_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: if usage.is_some() && finish_reason.is_none() {
                    Vec::new()
                } else {
                    vec![ChatChunkChoice {
                        index: 0,
                        delta,
                        finish_reason,
                    }]
                },
                usage,
            };
            let Ok(payload) = serde_json::to_string(&chunk) else {
                return false;
            };
            tx.blocking_send(Ok(Event::default().data(payload))).is_ok()
        };

        if !send_chunk(
            ChatChunkDelta {
                role: Some("assistant"),
                content: None,
                reasoning_content: None,
                tool_calls: None,
            },
            None,
            None,
        ) {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(prompt_tokens_for_quota as u64);
            }
            worker_guard.mark_aborted();
            return;
        }

        let mut parser = prepared.parser(stop_sequences);
        let mut content_restorer = RedactStreamRestorer::new();
        let mut reasoning_restorer = RedactStreamRestorer::new();
        let mut emitted_tool_calls = false;
        let mut ttft_recorded = false;
        let mut emitted_pieces = 0usize;
        let mut streamed_text = String::new();
        let track_stream_tokens = api_key_lease.is_some();
        let cancel_flag = worker_guard.cancel_flag();
        let stop_abort = AtomicBool::new(false);
        let gen_req = GenerateChatRequest {
            messages: &drop_guard.messages,
            media: &media_attachments,
            params: &params,
            envelope: &envelope,
            cancel: cancel_flag,
        };

        let out = model.generate_prepared_chat(
            &gen_req,
            grammar_plan.as_ref(),
            prepared.with_progress(worker_guard.progress()),
            Some(&stop_abort),
            pool.radix(),
            |piece| {
                if !ttft_recorded {
                    ttft_recorded = true;
                    vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                }
                if !piece.is_empty() {
                    emitted_pieces = emitted_pieces.saturating_add(1);
                    if track_stream_tokens {
                        streamed_text.push_str(piece);
                    }
                }
                let mut parsed = parser.push(piece);
                if let Some(sess) = pii_session.as_ref() {
                    if !parsed.content.is_empty() {
                        parsed.content = content_restorer.push(&parsed.content, sess);
                    }
                    if !parsed.reasoning_content.is_empty() {
                        parsed.reasoning_content =
                            reasoning_restorer.push(&parsed.reasoning_content, sess);
                    }
                    restore_tool_calls(&mut parsed.tool_calls, Some(sess));
                }
                if !parsed.tool_calls.is_empty() {
                    emitted_tool_calls = true;
                }
                if !parsed.content.is_empty()
                    || !parsed.reasoning_content.is_empty()
                    || !parsed.tool_calls.is_empty()
                {
                    let ok = send_chunk(
                        ChatChunkDelta {
                            role: None,
                            content: (!parsed.content.is_empty()).then_some(parsed.content),
                            reasoning_content: (!parsed.reasoning_content.is_empty())
                                .then_some(parsed.reasoning_content),
                            tool_calls: (!parsed.tool_calls.is_empty()).then(|| {
                                parsed
                                    .tool_calls
                                    .into_iter()
                                    .map(|tc| ChatChunkToolCall {
                                        index: tc.index,
                                        id: tc.id,
                                        kind: tc.kind,
                                        function: tc.function,
                                    })
                                    .collect()
                            }),
                        },
                        None,
                        None,
                    );
                    if !ok {
                        cancel_flag.store(true, Ordering::Release);
                        return;
                    }
                }
                if parsed.hit_stop {
                    stop_abort.store(true, Ordering::Release);
                }
            },
        );

        let mut tail = parser.finish();
        if let Some(sess) = pii_session.as_ref() {
            let mut restored_c = content_restorer.push(&tail.content, sess);
            restored_c.push_str(&content_restorer.finish());
            tail.content = restored_c;
            let mut restored_r = reasoning_restorer.push(&tail.reasoning_content, sess);
            restored_r.push_str(&reasoning_restorer.finish());
            tail.reasoning_content = restored_r;
            restore_tool_calls(&mut tail.tool_calls, Some(sess));
        }
        if !tail.tool_calls.is_empty() {
            emitted_tool_calls = true;
        }
        if !tail.content.is_empty()
            || !tail.reasoning_content.is_empty()
            || !tail.tool_calls.is_empty()
        {
            let _ = send_chunk(
                ChatChunkDelta {
                    role: None,
                    content: (!tail.content.is_empty()).then_some(tail.content),
                    reasoning_content: (!tail.reasoning_content.is_empty())
                        .then_some(tail.reasoning_content),
                    tool_calls: (!tail.tool_calls.is_empty()).then(|| {
                        tail.tool_calls
                            .into_iter()
                            .map(|tc| ChatChunkToolCall {
                                index: tc.index,
                                id: tc.id,
                                kind: tc.kind,
                                function: tc.function,
                            })
                            .collect()
                    }),
                },
                None,
                None,
            );
        }

        match out {
            Ok(done) => {
                if let Some(lease) = api_key_lease {
                    lease.record_tokens((done.prompt_tokens + done.completion_tokens) as u64);
                }
                let finish_reason = if parser.is_stopped() {
                    "stop".to_owned()
                } else if emitted_tool_calls {
                    "tool_calls".to_owned()
                } else {
                    done.finish_reason
                };
                let _ = send_chunk(
                    ChatChunkDelta {
                        role: None,
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    Some(finish_reason),
                    None,
                );
                if include_usage {
                    let _ = send_chunk(
                        ChatChunkDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        None,
                        Some(UsageStats {
                            prompt_tokens: done.prompt_tokens,
                            completion_tokens: done.completion_tokens,
                            total_tokens: done.prompt_tokens + done.completion_tokens,
                            prompt_tokens_details: Some(PromptTokensDetails {
                                cached_tokens: done.radix_hit_tokens,
                            }),
                        }),
                    );
                }
                let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
                worker_guard.mark_completed();
            }
            Err(InferError::Cancelled) => {
                if let Some(lease) = api_key_lease {
                    let completion_tokens = if streamed_text.is_empty() {
                        emitted_pieces
                    } else {
                        model
                            .tokenizer
                            .encode(&streamed_text, false)
                            .len()
                            .max(usize::from(emitted_pieces > 0))
                    };
                    lease.record_tokens((prompt_tokens_for_quota + completion_tokens) as u64);
                }
                worker_guard.mark_aborted();
            }
            Err(err) => {
                if (ttft_recorded || emitted_pieces > 0)
                    && let Some(lease) = api_key_lease
                {
                    let completion_tokens = if streamed_text.is_empty() {
                        emitted_pieces
                    } else {
                        model
                            .tokenizer
                            .encode(&streamed_text, false)
                            .len()
                            .max(usize::from(emitted_pieces > 0))
                    };
                    lease.record_tokens((prompt_tokens_for_quota + completion_tokens) as u64);
                }
                let err_env = ApiErrorEnvelope {
                    error: ApiErrorBody {
                        message: err.to_string(),
                        kind: "internal_error".to_owned(),
                        code: None,
                    },
                };
                if let Ok(payload) = serde_json::to_string(&err_env) {
                    let _ = tx.blocking_send(Ok(Event::default().event("error").data(payload)));
                }
                worker_guard.mark_aborted();
            }
        }
        drop_guard.push_sensitive_text(streamed_text);
        drop(drop_guard);
    });

    let stream = CancellableSseStream {
        inner: ReceiverStream::new(rx),
        http_guard,
    };
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response();
    attach_streaming_inference_headers(
        &mut resp,
        audit_headers,
        no_disk_cache,
        ExactCacheStatus::Bypass,
    );
    resp
}

#[utoipa::path(
    post,
    path = "/v1/embeddings",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = EmbeddingRequest,
    responses(
        (status = 200, description = "OpenAI-compatible embedding vectors", body = EmbeddingResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers(&state, &headers) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: EmbeddingRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let envelope = extract_submit_envelope(&headers);
    let mut pii_session = state
        .enterprise
        .config
        .pii_redaction
        .then(|| state.enterprise.pii.start_session());
    let outbound_json = if state.enterprise.config.pii_redaction && state.enterprise.spillover.is_enabled() {
        redact_json_bytes_for_spillover(&body, pii_session.as_mut())
    } else {
        body.to_vec()
    };

    let Some(spec) = state.pool.model_spec(&req.model) else {
        return error_response(InferError::ModelNotFound(req.model));
    };
    if let Some(st) = state
        .pool
        .list_states()
        .into_iter()
        .find(|m| m.model_id == spec.id)
        && st.runtime_status == EngineRuntimeStatus::Failed
    {
        return error_response(InferError::InvalidRequest(format!(
            "model '{}' is not ready: {}",
            req.model, st.message
        )));
    }
    let mut inputs = req.input.into_vec();
    if let Some(sess) = pii_session.as_mut() {
        for text in &mut inputs {
            *text = sess.redact_text(text);
        }
    }
    let dims = req
        .dimensions
        .or_else(|| spec.default_dimensions.map(|d| d as usize));
    let no_disk_cache = envelope.no_disk_cache;
    let model_name = req.model.clone();
    let weight_fp = retrieval::resolve_reliable_weight_fingerprint(&state.pool, &model_name, &spec);
    let canonical_body = canonical_json_bytes(&body);
    let request_hash = ExactCache::hash_parts(&[
        b"embeddings",
        &canonical_body,
        &[u8::from(state.enterprise.config.pii_redaction)],
    ]);
    let mut cache_key = ExactCacheKey {
        cache_salt: envelope.cache_salt.clone(),
        model_id: model_name.clone(),
        weight_fingerprint: weight_fp.clone(),
        request_hash: request_hash.clone(),
    };
    let (mut cache_status, cached_hit) =
        state
            .enterprise
            .exact_cache
            .get(&cache_key, true, no_disk_cache);
    if let Some(hit) = cached_hit {
        if let Some(lease) = api_key_lease {
            lease.record_tokens(extract_cached_total_tokens(&hit.body));
        }
        return cached_hit_response(&state, hit, no_disk_cache);
    }

    let retrieval_engine = match retrieval::resolve_retrieval_with_spillover(
        &state,
        &spec.id,
        &envelope,
        "/v1/embeddings",
        &outbound_json,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let post_wake_fp =
        retrieval::resolve_reliable_weight_fingerprint(&state.pool, &model_name, &spec);
    if post_wake_fp != weight_fp {
        cache_key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: post_wake_fp,
            request_hash,
        };
        let (post_status, post_hit) =
            state
                .enterprise
                .exact_cache
                .get(&cache_key, true, no_disk_cache);
        if let Some(hit) = post_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, no_disk_cache);
        }
        cache_status = post_status;
    }

    let slot = match acquire_infer_slot_with_spillover(
        &state,
        &headers,
        &model_name,
        None,
        &envelope,
        "/v1/embeddings",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let pool = Arc::clone(&state.pool);
    let (mut http_guard, worker_guard) =
        state
            .request_tracker
            .begin_request(slot.shm_lease, slot.cancel, slot.permit);
    let vegas_lease = slot.vegas_lease;

    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<EmbeddingItem>, usize), InferError> {
        let _vegas_lease = vegas_lease;
        let mut items = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;
        for (idx, text) in inputs.into_iter().enumerate() {
            if worker_guard.is_cancelled() {
                worker_guard.mark_aborted();
                return Err(InferError::Cancelled);
            }
            let (mut vec, toks) =
                retrieval_engine.embed_text_with_policy(&pool, &text, no_disk_cache)?;
            if let Some(d) = dims
                && d > 0
                && d < vec.len()
            {
                vec.truncate(d);
                l2_normalize_slice(&mut vec);
            }
            total_tokens += toks;
            items.push(EmbeddingItem {
                object: "embedding",
                index: idx,
                embedding: vec,
            });
        }
        worker_guard.mark_completed();
        Ok((items, total_tokens))
    })
    .await;

    http_guard.mark_finished();
    match res {
        Ok(Ok((data, total_tokens))) => {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(total_tokens as u64);
            }
            state
                .enterprise
                .vegas
                .observe_ttft_ms(slot.lane, slot.req_start.elapsed().as_secs_f64() * 1000.0);
            let dto = EmbeddingResponse {
                object: "list",
                model: model_name,
                data,
                usage: EmbeddingUsage {
                    prompt_tokens: total_tokens,
                    total_tokens,
                },
            };
            let Ok(bytes) = serde_json::to_vec(&dto) else {
                return error_response(InferError::InvalidRequest(
                    "failed to serialize embedding response".to_owned(),
                ));
            };
            finish_json_response(
                &state,
                bytes,
                Some(cache_key),
                true,
                cache_status,
                no_disk_cache,
                0,
            )
        }
        Ok(Err(e @ InferError::PlacementFused(_))) => {
            if let Ok(Some(resp)) = spillover_or_err_with_pii(
                &state,
                SpilloverTrigger::WakeWindowTimeout,
                no_disk_cache,
                "/v1/embeddings",
                &outbound_json,
                false,
                pii_session.take(),
                &mut api_key_lease,
            )
            .await
            {
                return resp;
            }
            error_response(e)
        }
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[utoipa::path(
    post,
    path = "/v1/rerank",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = RerankRequest,
    responses(
        (status = 200, description = "Cross-encoder rerank scores", body = RerankResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_rerank(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers(&state, &headers) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: RerankRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let envelope = extract_submit_envelope(&headers);
    let mut pii_session = state
        .enterprise
        .config
        .pii_redaction
        .then(|| state.enterprise.pii.start_session());
    let outbound_json = if state.enterprise.config.pii_redaction && state.enterprise.spillover.is_enabled() {
        redact_json_bytes_for_spillover(&body, pii_session.as_mut())
    } else {
        body.to_vec()
    };

    let Some(spec) = state.pool.model_spec(&req.model) else {
        return error_response(InferError::ModelNotFound(req.model));
    };
    if let Some(st) = state
        .pool
        .list_states()
        .into_iter()
        .find(|m| m.model_id == spec.id)
        && st.runtime_status == EngineRuntimeStatus::Failed
    {
        return error_response(InferError::InvalidRequest(format!(
            "model '{}' is not ready: {}",
            req.model, st.message
        )));
    }
    let mut docs: Vec<String> = req
        .documents
        .into_iter()
        .map(RerankDocumentInput::into_text)
        .collect();
    let mut query = req.query;
    if let Some(sess) = pii_session.as_mut() {
        query = sess.redact_text(&query);
        for d in &mut docs {
            *d = sess.redact_text(d);
        }
    }
    let top_n = req.top_n;
    let no_disk_cache = envelope.no_disk_cache;
    let model_name = req.model.clone();
    let weight_fp = retrieval::resolve_reliable_weight_fingerprint(&state.pool, &model_name, &spec);
    let canonical_body = canonical_json_bytes(&body);
    let request_hash = ExactCache::hash_parts(&[
        b"rerank",
        &canonical_body,
        &[u8::from(state.enterprise.config.pii_redaction)],
    ]);
    let mut cache_key = ExactCacheKey {
        cache_salt: envelope.cache_salt.clone(),
        model_id: model_name.clone(),
        weight_fingerprint: weight_fp.clone(),
        request_hash: request_hash.clone(),
    };
    let (mut cache_status, cached_hit) =
        state
            .enterprise
            .exact_cache
            .get(&cache_key, true, no_disk_cache);
    if let Some(hit) = cached_hit {
        if let Some(lease) = api_key_lease {
            lease.record_tokens(extract_cached_total_tokens(&hit.body));
        }
        return cached_hit_response(&state, hit, no_disk_cache);
    }

    let retrieval_engine = match retrieval::resolve_retrieval_with_spillover(
        &state,
        &spec.id,
        &envelope,
        "/v1/rerank",
        &outbound_json,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let post_wake_fp =
        retrieval::resolve_reliable_weight_fingerprint(&state.pool, &model_name, &spec);
    if post_wake_fp != weight_fp {
        cache_key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: post_wake_fp,
            request_hash,
        };
        let (post_status, post_hit) =
            state
                .enterprise
                .exact_cache
                .get(&cache_key, true, no_disk_cache);
        if let Some(hit) = post_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, no_disk_cache);
        }
        cache_status = post_status;
    }

    let slot = match acquire_infer_slot_with_spillover(
        &state,
        &headers,
        &model_name,
        None,
        &envelope,
        "/v1/rerank",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let pool = Arc::clone(&state.pool);
    let (mut http_guard, worker_guard) =
        state
            .request_tracker
            .begin_request(slot.shm_lease, slot.cancel, slot.permit);
    let vegas_lease = slot.vegas_lease;

    let res = tokio::task::spawn_blocking(
        move || -> Result<(Vec<RerankResultItem>, usize), InferError> {
            let _vegas_lease = vegas_lease;
            if worker_guard.is_cancelled() {
                worker_guard.mark_aborted();
                return Err(InferError::Cancelled);
            }
            let (scores, prompt_tokens) = retrieval_engine
                .rerank_documents_batch_with_policy(&pool, &query, &docs, no_disk_cache)?;
            let mut results: Vec<RerankResultItem> = scores
                .into_iter()
                .enumerate()
                .map(|(idx, relevance_score)| RerankResultItem {
                    index: idx,
                    relevance_score,
                })
                .collect();
            results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
            if let Some(n) = top_n
                && n > 0
                && n < results.len()
            {
                results.truncate(n);
            }
            worker_guard.mark_completed();
            Ok((results, prompt_tokens))
        },
    )
    .await;

    http_guard.mark_finished();
    match res {
        Ok(Ok((results, prompt_tokens))) => {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(prompt_tokens as u64);
            }
            state
                .enterprise
                .vegas
                .observe_ttft_ms(slot.lane, slot.req_start.elapsed().as_secs_f64() * 1000.0);
            let dto = RerankResponse {
                model: model_name,
                results,
                usage: EmbeddingUsage {
                    prompt_tokens,
                    total_tokens: prompt_tokens,
                },
            };
            let Ok(bytes) = serde_json::to_vec(&dto) else {
                return error_response(InferError::InvalidRequest(
                    "failed to serialize rerank response".to_owned(),
                ));
            };
            finish_json_response(
                &state,
                bytes,
                Some(cache_key),
                true,
                cache_status,
                no_disk_cache,
                0,
            )
        }
        Ok(Err(e @ InferError::PlacementFused(_))) => {
            if let Ok(Some(resp)) = spillover_or_err_with_pii(
                &state,
                SpilloverTrigger::WakeWindowTimeout,
                no_disk_cache,
                "/v1/rerank",
                &outbound_json,
                false,
                pii_session.take(),
                &mut api_key_lease,
            )
            .await
            {
                return resp;
            }
            error_response(e)
        }
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[utoipa::path(
    post,
    path = "/admin/v1/models/reconcile",
    tag = "admin",
    security(("bearer_auth" = [])),
    request_body = ReconcileModelsRequest,
    responses(
        (status = 200, description = "Reconciled model pool runtime states", body = ReconcileModelsResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_reconcile_models(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let req: ReconcileModelsRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let model_paths: Vec<&str> = req.models.iter().map(|t| t.spec.path.as_str()).collect();
    if let Err(resp) = validate_admin_paths(&state, &model_paths) {
        return resp;
    }
    let pool = Arc::clone(&state.pool);
    match tokio::task::spawn_blocking(move || pool.reconcile(req.models)).await {
        Ok(models) => Json(ReconcileModelsResponse {
            engine_version: prism_protocol::PRISM_ENGINE_VERSION.to_owned(),
            format_version: prism_protocol::PRISM_FORMAT_VERSION,
            models,
        })
        .into_response(),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[utoipa::path(
    post,
    path = "/admin/v1/models/load",
    tag = "admin",
    security(("bearer_auth" = [])),
    request_body = ReconcileModelTarget,
    responses(
        (status = 200, description = "Upserted or loaded single model runtime state", body = ReconcileModelState),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_load_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let target: ReconcileModelTarget = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Err(resp) = validate_admin_paths(&state, &[target.spec.path.as_str()]) {
        return resp;
    }
    if target.model_id.trim().is_empty() && target.spec.id.trim().is_empty() {
        return error_response(InferError::InvalidRequest(
            "model_id must not be empty".to_owned(),
        ));
    }
    let pool = Arc::clone(&state.pool);
    match tokio::task::spawn_blocking(move || pool.upsert_model(target)).await {
        Ok(st) => (StatusCode::OK, Json(st)).into_response(),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[utoipa::path(
    delete,
    path = "/admin/v1/models/{model_id}",
    tag = "admin",
    security(("bearer_auth" = [])),
    params(
        ("model_id" = String, Path, description = "Model identifier")
    ),
    responses(
        (status = 200, description = "Unloaded model from pool", body = UnloadModelResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_unload_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let pool = Arc::clone(&state.pool);
    match tokio::task::spawn_blocking(move || pool.unload_model(&model_id)).await {
        Ok(Ok(st)) => (
            StatusCode::OK,
            Json(UnloadModelResponse {
                model_id: st.model_id,
                unloaded: true,
            }),
        )
            .into_response(),
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum ResponsesStreamEvent {
    #[serde(rename = "response.created")]
    Created { response: ResponsesApiResponse },
    #[serde(rename = "response.reasoning_summary_text.delta")]
    ReasoningDelta { item_id: String, delta: String },
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        item_id: String,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallDone {
        item_id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "response.completed")]
    Completed { response: ResponsesApiResponse },
    #[serde(rename = "error")]
    Error { message: String },
}

impl ResponsesStreamEvent {
    const fn event_name(&self) -> &'static str {
        match self {
            Self::Created { .. } => "response.created",
            Self::ReasoningDelta { .. } => "response.reasoning_summary_text.delta",
            Self::OutputTextDelta { .. } => "response.output_text.delta",
            Self::FunctionCallDone { .. } => "response.function_call_arguments.done",
            Self::Completed { .. } => "response.completed",
            Self::Error { .. } => "error",
        }
    }
}

#[utoipa::path(
    post,
    path = "/v1/responses",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = ResponsesApiRequest,
    responses(
        (status = 200, description = "OpenAI Responses API payload", body = ResponsesApiResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers(&state, &headers) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: ResponsesApiRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let explicit_thinking = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .map(|e| !e.eq_ignore_ascii_case("none"));
    let format_dto = req
        .response_format
        .or_else(|| req.text.and_then(|t| t.format));
    let grammar_plan = match StructuredGrammarPlan::from_request_with_tool_choice(
        format_dto.as_ref(),
        tool_choice_constraint(req.tool_choice.as_ref()),
        &req.tools,
        explicit_thinking,
    ) {
        Ok(plan) => plan,
        Err(e) => return error_response(e),
    };
    let tools_disabled = req.tool_choice.as_ref().is_some_and(ToolChoice::is_none);

    let mut envelope = extract_submit_envelope(&headers);
    let mut pii_session = state
        .enterprise
        .config
        .pii_redaction
        .then(|| state.enterprise.pii.start_session());
    let outbound_json = if state.enterprise.config.pii_redaction && state.enterprise.spillover.is_enabled() {
        redact_json_bytes_for_spillover(&body, pii_session.as_mut())
    } else {
        body.to_vec()
    };

    let spec = state.pool.model_spec(&req.model);
    let mut messages = Vec::new();
    if let Some(sys) = req.instructions
        && !sys.trim().is_empty()
    {
        messages.push(ChatMessageInput {
            role: "system".to_owned(),
            content: sys,
        });
    }
    let media_attachments = match req.input {
        ResponsesInputDto::Text(text) => {
            messages.push(ChatMessageInput {
                role: "user".to_owned(),
                content: text,
            });
            Vec::new()
        }
        ResponsesInputDto::Messages(list) => {
            match collect_messages_and_media(list, spec.as_ref(), &mut messages) {
                Ok(media) => media,
                Err(e) => return error_response(e),
            }
        }
    };
    redact_chat_messages(&mut messages, pii_session.as_mut());
    mix_media_attachments_salt(&mut envelope, &media_attachments);
    let stop_sequences = req
        .stop
        .map(StopSequencesDto::into_vec)
        .unwrap_or_default();

    let canonical_body = canonical_json_bytes(&body);
    let request_hash = ExactCache::hash_parts(&[
        b"responses",
        &canonical_body,
        &[u8::from(state.enterprise.config.pii_redaction)],
    ]);
    let model_name = req.model.clone();

    let mut prechecked_cache: Option<(ExactCacheKey, ExactCacheStatus)> = None;
    if let Some(spec_ref) = spec.as_ref()
        && matches!(
            spec_ref.task,
            ModelTaskKind::Chat | ModelTaskKind::ChatMultimodal
        )
        && !req.stream
        && !envelope.no_disk_cache
        && state.enterprise.exact_cache.is_enabled()
        && state.pool.list_states().into_iter().any(|m| {
            m.model_id == spec_ref.id && m.runtime_status == EngineRuntimeStatus::Sleeping
        })
        && req
            .temperature
            .unwrap_or(spec_ref.defaults.temperature)
            .abs()
            <= f32::EPSILON
        && let Some(weight_fp) = state.pool.weight_fingerprint(&model_name)
    {
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: weight_fp,
            request_hash: request_hash.clone(),
        };
        let (status, cached_hit) =
            state
                .enterprise
                .exact_cache
                .get(&key, true, envelope.no_disk_cache);
        if let Some(hit) = cached_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, envelope.no_disk_cache);
        }
        prechecked_cache = Some((key, status));
    }

    let model = match resolve_causal_with_spillover(
        &state,
        &req.model,
        &envelope,
        "/v1/responses",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };

    let native_tools = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else if model.tokenizer.supports_native_tools() {
        req.tools
    } else {
        inject_openai_tools_into_messages(&req.tools, &mut messages);
        Vec::new()
    };

    let params = resolve_sampling_params(
        SamplingOverrides {
            max_tokens: req.max_output_tokens,
            default_max_tokens: 512,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            seed: req.seed,
        },
        spec.as_ref(),
        &model,
    );

    let cache_eligible = !req.stream && params.temperature.abs() <= f32::EPSILON;
    let (cache_key, cache_status) = if let Some((key, status)) = prechecked_cache {
        (key, status)
    } else {
        let weight_fp = model.weight_fingerprint().to_owned();
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: weight_fp,
            request_hash,
        };
        let (status, cached_hit) =
            state
                .enterprise
                .exact_cache
                .get(&key, cache_eligible, envelope.no_disk_cache);
        if let Some(hit) = cached_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, envelope.no_disk_cache);
        }
        (key, status)
    };

    let prepared = match model.prepare_chat(
        &messages, !media_attachments.is_empty(), grammar_plan.as_ref(), Some(&native_tools), explicit_thinking,
    ) {
        Ok(prompt) if headers.get("x-prism-cache-salt")
            .and_then(|value| value.to_str().ok()).is_some_and(|s| !s.trim().is_empty()) => prompt,
        Ok(prompt) => prompt.request_local(),
        Err(err) => return error_response(err),
    };
    let slot = match acquire_infer_slot_with_spillover(
        &state,
        &headers,
        &model_name,
        Some((&model, &prepared, params.max_tokens)),
        &envelope,
        "/v1/responses",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let (created_at, resp_id) = next_scoped_id("resp", '-');
    let (_, msg_id) = next_scoped_id("msg", '-');
    let pool = Arc::clone(&state.pool);
    let audit_headers = state.enterprise.config.audit_headers;
    let no_disk_cache = envelope.no_disk_cache;

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let (http_guard, worker_guard) =
            state
                .request_tracker
                .begin_request(slot.shm_lease, slot.cancel, slot.permit);
        let vegas = Arc::clone(&state.enterprise.vegas);
        let vegas_lease = slot.vegas_lease;
        let lane = slot.lane;
        let req_start = slot.req_start;
        let prompt_tokens_for_quota = {
            let exact = prepared.tokens().len();
            if exact > 0 {
                exact
            } else {
                model.estimate_chat_prompt_tokens(&messages)
            }
        };
        let mut drop_guard = ConfidentialStreamDropGuard::new(
            Arc::clone(&pool),
            no_disk_cache,
            envelope.cache_salt.clone(),
            messages,
            vec![outbound_json],
        );

        tokio::task::spawn_blocking(move || {
            let _vegas_lease = vegas_lease;
            if worker_guard.is_cancelled() {
                if let Some(lease) = api_key_lease {
                    lease.record_tokens(prompt_tokens_for_quota as u64);
                }
                worker_guard.mark_aborted();
                return;
            }
            let send_ev = |ev: &ResponsesStreamEvent| -> bool {
                let Ok(payload) = serde_json::to_string(ev) else {
                    return false;
                };
                tx.blocking_send(Ok(Event::default().event(ev.event_name()).data(payload)))
                    .is_ok()
            };
            let initial = ResponsesApiResponse {
                id: resp_id.clone(),
                object: "response",
                created_at,
                status: "in_progress",
                model: model_name.clone(),
                output: Vec::new(),
                output_text: String::new(),
                usage: ResponsesUsageStats {
                    input_tokens: 0,
                    output_tokens: 0,
                    total_tokens: 0,
                },
            };
            if !send_ev(&ResponsesStreamEvent::Created { response: initial }) {
                if let Some(lease) = api_key_lease {
                    lease.record_tokens(prompt_tokens_for_quota as u64);
                }
                worker_guard.mark_aborted();
                return;
            }

            let mut parser = prepared.parser(stop_sequences);
            let mut content_restorer = RedactStreamRestorer::new();
            let mut reasoning_restorer = RedactStreamRestorer::new();
            let mut full_reasoning = String::new();
            let mut full_content = String::new();
            let mut all_tools = Vec::new();
            let mut ttft_recorded = false;
            let mut emitted_pieces = 0usize;
            let mut streamed_text = String::new();
            let track_stream_tokens = api_key_lease.is_some();
            let reasoning_item_id = next_scoped_id("rs", '_').1;
            let cancel_flag = worker_guard.cancel_flag();
            let stop_abort = AtomicBool::new(false);
            let gen_req = GenerateChatRequest {
                messages: &drop_guard.messages,
                media: &media_attachments,
                params: &params,
                envelope: &envelope,
                cancel: cancel_flag,
            };

            let out = model.generate_prepared_chat(
                &gen_req,
                grammar_plan.as_ref(),
                prepared.with_progress(worker_guard.progress()),
                Some(&stop_abort),
                pool.radix(),
                |piece| {
                    if !ttft_recorded {
                        ttft_recorded = true;
                        vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    if !piece.is_empty() {
                        emitted_pieces = emitted_pieces.saturating_add(1);
                        if track_stream_tokens {
                            streamed_text.push_str(piece);
                        }
                    }
                    let mut delta = parser.push(piece);
                    if let Some(sess) = pii_session.as_ref() {
                        if !delta.reasoning_content.is_empty() {
                            delta.reasoning_content =
                                reasoning_restorer.push(&delta.reasoning_content, sess);
                        }
                        if !delta.content.is_empty() {
                            delta.content = content_restorer.push(&delta.content, sess);
                        }
                        restore_tool_calls(&mut delta.tool_calls, Some(sess));
                    }
                    if !delta.reasoning_content.is_empty() {
                        full_reasoning.push_str(&delta.reasoning_content);
                        if !send_ev(&ResponsesStreamEvent::ReasoningDelta {
                            item_id: reasoning_item_id.clone(),
                            delta: delta.reasoning_content,
                        }) {
                            cancel_flag.store(true, Ordering::Release);
                            return;
                        }
                    }
                    if !delta.content.is_empty() {
                        full_content.push_str(&delta.content);
                        if !send_ev(&ResponsesStreamEvent::OutputTextDelta {
                            item_id: msg_id.clone(),
                            output_index: usize::from(!full_reasoning.is_empty()),
                            content_index: 0,
                            delta: delta.content,
                        }) {
                            cancel_flag.store(true, Ordering::Release);
                            return;
                        }
                    }
                    for tc in delta.tool_calls {
                        let ok = send_ev(&ResponsesStreamEvent::FunctionCallDone {
                            item_id: next_scoped_id("fc", '_').1,
                            call_id: tc.id.clone(),
                            name: tc.function.name.clone(),
                            arguments: tc.function.arguments.clone(),
                        });
                        all_tools.push(tc);
                        if !ok {
                            cancel_flag.store(true, Ordering::Release);
                            return;
                        }
                    }
                    if delta.hit_stop {
                        stop_abort.store(true, Ordering::Release);
                    }
                },
            );
            let mut tail = parser.finish();
            if let Some(sess) = pii_session.as_ref() {
                let mut r_tail = reasoning_restorer.push(&tail.reasoning_content, sess);
                r_tail.push_str(&reasoning_restorer.finish());
                tail.reasoning_content = r_tail;
                let mut c_tail = content_restorer.push(&tail.content, sess);
                c_tail.push_str(&content_restorer.finish());
                tail.content = c_tail;
                restore_tool_calls(&mut tail.tool_calls, Some(sess));
            }
            if !tail.reasoning_content.is_empty() {
                full_reasoning.push_str(&tail.reasoning_content);
                let _ = send_ev(&ResponsesStreamEvent::ReasoningDelta {
                    item_id: reasoning_item_id,
                    delta: tail.reasoning_content,
                });
            }
            if !tail.content.is_empty() {
                full_content.push_str(&tail.content);
                let _ = send_ev(&ResponsesStreamEvent::OutputTextDelta {
                    item_id: msg_id.clone(),
                    output_index: usize::from(!full_reasoning.is_empty()),
                    content_index: 0,
                    delta: tail.content,
                });
            }
            for tc in tail.tool_calls {
                let _ = send_ev(&ResponsesStreamEvent::FunctionCallDone {
                    item_id: next_scoped_id("fc", '_').1,
                    call_id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    arguments: tc.function.arguments.clone(),
                });
                all_tools.push(tc);
            }

            match out {
                Ok(done) => {
                    if let Some(lease) = api_key_lease {
                        lease.record_tokens((done.prompt_tokens + done.completion_tokens) as u64);
                    }
                    let output = build_responses_output_items(
                        &msg_id,
                        &full_reasoning,
                        &full_content,
                        all_tools,
                    );
                    let completed = ResponsesApiResponse {
                        id: resp_id,
                        object: "response",
                        created_at,
                        status: "completed",
                        model: model_name,
                        output,
                        output_text: full_content.clone(),
                        usage: ResponsesUsageStats {
                            input_tokens: done.prompt_tokens,
                            output_tokens: done.completion_tokens,
                            total_tokens: done.prompt_tokens + done.completion_tokens,
                        },
                    };
                    let _ = send_ev(&ResponsesStreamEvent::Completed {
                        response: completed,
                    });
                    worker_guard.mark_completed();
                }
                Err(InferError::Cancelled) => {
                    if let Some(lease) = api_key_lease {
                        let completion_tokens = if streamed_text.is_empty() {
                            emitted_pieces
                        } else {
                            model
                                .tokenizer
                                .encode(&streamed_text, false)
                                .len()
                                .max(usize::from(emitted_pieces > 0))
                        };
                        lease.record_tokens((prompt_tokens_for_quota + completion_tokens) as u64);
                    }
                    worker_guard.mark_aborted();
                }
                Err(err) => {
                    if (ttft_recorded || emitted_pieces > 0)
                        && let Some(lease) = api_key_lease
                    {
                        let completion_tokens = if streamed_text.is_empty() {
                            emitted_pieces
                        } else {
                            model
                                .tokenizer
                                .encode(&streamed_text, false)
                                .len()
                                .max(usize::from(emitted_pieces > 0))
                        };
                        lease.record_tokens((prompt_tokens_for_quota + completion_tokens) as u64);
                    }
                    let _ = send_ev(&ResponsesStreamEvent::Error {
                        message: err.to_string(),
                    });
                    worker_guard.mark_aborted();
                }
            }
            drop_guard.push_sensitive_text(streamed_text);
            drop_guard.push_sensitive_text(full_reasoning);
            drop_guard.push_sensitive_text(full_content);
            drop(drop_guard);
        });

        let stream = CancellableSseStream {
            inner: ReceiverStream::new(rx),
            http_guard,
        };
        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_streaming_inference_headers(
            &mut resp,
            audit_headers,
            no_disk_cache,
            ExactCacheStatus::Bypass,
        );
        return resp;
    }

    let (mut http_guard, worker_guard) =
        state
            .request_tracker
            .begin_request(slot.shm_lease, slot.cancel, slot.permit);
    let vegas = Arc::clone(&state.enterprise.vegas);
    let vegas_lease = slot.vegas_lease;
    let lane = slot.lane;
    let req_start = slot.req_start;
    let res = tokio::task::spawn_blocking(move || {
        let _vegas_lease = vegas_lease;
        if worker_guard.is_cancelled() {
            worker_guard.mark_aborted();
            return Err(InferError::Cancelled);
        }
        let mut parser = prepared.parser(stop_sequences);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut ttft_recorded = false;
        let cancel_flag = worker_guard.cancel_flag();
        let stop_abort = AtomicBool::new(false);
        let gen_req = GenerateChatRequest {
            messages: &messages,
            media: &media_attachments,
            params: &params,
            envelope: &envelope,
            cancel: cancel_flag,
        };

        let out = match model.generate_prepared_chat(
            &gen_req,
            grammar_plan.as_ref(),
            prepared.with_progress(worker_guard.progress()),
            Some(&stop_abort),
            pool.radix(),
            |piece| {
                if !ttft_recorded {
                    ttft_recorded = true;
                    vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                }
                let delta = parser.push(piece);
                reasoning.push_str(&delta.reasoning_content);
                content.push_str(&delta.content);
                tool_calls.extend(delta.tool_calls);
                if delta.hit_stop {
                    stop_abort.store(true, Ordering::Release);
                }
            },
        ) {
            Ok(o) => o,
            Err(e) => {
                worker_guard.mark_aborted();
                return Err(e);
            }
        };
        if !ttft_recorded {
            vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
        }
        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        content.push_str(&tail.content);
        tool_calls.extend(tail.tool_calls);
        if let Some(sess) = pii_session.as_ref() {
            reasoning = sess.restore_text(&reasoning);
            content = sess.restore_text(&content);
            restore_tool_calls(&mut tool_calls, Some(sess));
        }
        worker_guard.mark_completed();
        Ok::<_, InferError>((out, reasoning, content, tool_calls))
    })
    .await;

    http_guard.mark_finished();
    match res {
        Ok(Ok((out, reasoning, content, tool_calls))) => {
            let total_tokens = out.prompt_tokens + out.completion_tokens;
            if let Some(lease) = api_key_lease {
                lease.record_tokens(total_tokens as u64);
            }
            let disk_write_bytes = if no_disk_cache {
                0
            } else {
                out.disk_write_bytes
            };
            let output = build_responses_output_items(&msg_id, &reasoning, &content, tool_calls);
            let dto = ResponsesApiResponse {
                id: resp_id,
                object: "response",
                created_at,
                status: "completed",
                model: model_name,
                output,
                output_text: content,
                usage: ResponsesUsageStats {
                    input_tokens: out.prompt_tokens,
                    output_tokens: out.completion_tokens,
                    total_tokens,
                },
            };
            let Ok(bytes) = serde_json::to_vec(&dto) else {
                return error_response(InferError::InvalidRequest(
                    "failed to serialize responses payload".to_owned(),
                ));
            };
            finish_json_response(
                &state,
                bytes,
                Some(cache_key),
                cache_eligible,
                cache_status,
                no_disk_cache,
                disk_write_bytes,
            )
        }
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[utoipa::path(
    get,
    path = "/admin/v1/models/{model_id}/residency",
    tag = "admin",
    security(("bearer_auth" = [])),
    params(
        ("model_id" = String, Path, description = "Model identifier")
    ),
    responses(
        (status = 200, description = "Current model residency and placement state", body = ReconcileModelState),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_get_residency(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = authorize_admin_headers(&state, &headers) {
        return resp;
    }
    match state
        .pool
        .list_states()
        .into_iter()
        .find(|m| m.model_id == model_id)
    {
        Some(st) => Json(st).into_response(),
        None => error_response(InferError::ModelNotFound(model_id)),
    }
}

#[utoipa::path(
    post,
    path = "/admin/v1/models/{model_id}/residency",
    tag = "admin",
    security(("bearer_auth" = [])),
    params(
        ("model_id" = String, Path, description = "Model identifier")
    ),
    request_body = ResidencySwitchRequest,
    responses(
        (status = 200, description = "Updated model residency and placement state", body = ReconcileModelState),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_switch_residency(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(model_id): AxumPath<String>,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let req: ResidencySwitchRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let pool = Arc::clone(&state.pool);
    let res = tokio::task::spawn_blocking(move || pool.set_residency(&model_id, req.residency)).await;
    match res {
        Ok(Ok(st)) => Json(st).into_response(),
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[cfg(test)]
#[path = "http_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "chat/audit_tests.rs"]
mod audit_tests;

#[cfg(test)]
mod mm_tests {
    use super::*;
    use axum::http::HeaderValue;
    use crate::adapter::http::build_router;
    use crate::domain::ChatContentDto;
    use crate::infra::enterprise::EnterpriseRuntime;
    use prism_engine::frontend::{ParsedToolCall, ParsedToolFunction};
    use prism_engine::policy::pii::PiiRedactor;
    use prism_engine::policy::validate_request_media_limit;
    use prism_engine::runtime::pool::ModelPool;
    use prism_engine::runtime::vision::{MAX_IMAGES_PER_REQUEST_DEFAULT, MediaAttachment};

    #[test]
    fn chat_content_dto_parses_openai_image_url_and_responses_input_image()
    -> Result<(), Box<dyn std::error::Error>> {
        let openai_json = r#"[
            {"type":"text","text":"describe"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}
        ]"#;
        let dto: ChatContentDto = serde_json::from_str(openai_json)?;
        let (text, media) = dto.into_text_and_media();
        assert_eq!(text, "describe\n<|image_pad|>");
        assert_eq!(media.len(), 1);
        assert_eq!(media[0], MediaAttachment::from_image_uri("data:image/png;base64,AAAA"));

        let resp_json = r#"[
            {"type":"input_text","text":"look"},
            {"type":"input_image","image_url":"data:image/jpeg;base64,BBBB"},
            {"type":"input_image","url":"data:image/webp;base64,CCCC"}
        ]"#;
        let resp_dto: ChatContentDto = serde_json::from_str(resp_json)?;
        let (resp_text, resp_media) = resp_dto.into_text_and_media();
        assert_eq!(resp_text, "look\n<|image_pad|>\n<|image_pad|>");
        assert_eq!(resp_media.len(), 2);
        assert_eq!(
            resp_media[0],
            MediaAttachment::from_image_uri("data:image/jpeg;base64,BBBB")
        );
        assert_eq!(
            resp_media[1],
            MediaAttachment::from_image_uri("data:image/webp;base64,CCCC")
        );
        Ok(())
    }

    #[test]
    fn validate_media_limit_and_salt_mixing_work() {
        let att = MediaAttachment::from_image_uri("data:image/png;base64,AAAA");
        let ok_batch = vec![att.clone(); MAX_IMAGES_PER_REQUEST_DEFAULT];
        assert!(validate_request_media_limit(&ok_batch, None).is_ok());

        let too_many = vec![att.clone(); MAX_IMAGES_PER_REQUEST_DEFAULT + 1];
        assert!(matches!(
            validate_request_media_limit(&too_many, None),
            Err(InferError::InvalidRequest(_))
        ));

        let mut env_a = EngineSubmitEnvelope {
            cache_salt: "tenant:1".to_owned(),
            ..Default::default()
        };
        let mut env_b = env_a.clone();
        mix_media_attachments_salt(&mut env_a, &[]);
        assert_eq!(env_a.cache_salt, "tenant:1");

        mix_media_attachments_salt(&mut env_b, &[att]);
        assert_ne!(env_b.cache_salt, "tenant:1");
        assert!(env_b.cache_salt.starts_with("tenant:1:mm:"));
    }

    #[test]
    fn http_envelope_normalization_assigns_unique_anon_salts_and_preserves_opaque_salts()
    -> Result<(), Box<dyn std::error::Error>> {
        let empty_headers = HeaderMap::new();
        let env_1 = extract_submit_envelope(&empty_headers);
        let env_2 = extract_submit_envelope(&empty_headers);
        assert!(env_1.cache_salt.starts_with("anon:"));
        assert!(env_2.cache_salt.starts_with("anon:"));
        assert_ne!(env_1.cache_salt, env_2.cache_salt);

        let mut ws_headers = HeaderMap::new();
        ws_headers.insert("x-prism-cache-salt", HeaderValue::from_static("   \t  "));
        let env_ws = extract_submit_envelope(&ws_headers);
        assert!(env_ws.cache_salt.starts_with("anon:"));
        assert_ne!(env_ws.cache_salt, env_1.cache_salt);
        assert_ne!(env_ws.cache_salt, env_2.cache_salt);

        let mut explicit_headers = HeaderMap::new();
        explicit_headers.insert(
            "x-prism-cache-salt",
            HeaderValue::from_static("opaque/custom:session#99"),
        );
        explicit_headers.insert("x-prism-no-disk-cache", HeaderValue::from_static("true"));
        let env_exp = extract_submit_envelope(&explicit_headers);
        assert_eq!(env_exp.cache_salt, "opaque/custom:session#99");
        assert!(env_exp.no_disk_cache);
        Ok(())
    }

    #[test]
    fn wave1b_json_canonicalization_tool_call_escaping_and_usage_extraction()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Canonical JSON normalizes key order and whitespace
        let a = canonical_json_bytes(br#"{"b": 1, "a": {"d": 4, "c": 3}}"#);
        let b = canonical_json_bytes(br#"{"a":{"c":3,"d":4},"b":1}"#);
        assert_eq!(a, b);

        // 2. extract_cached_total_tokens handles OpenAI, Anthropic, and missing usage
        assert_eq!(
            extract_cached_total_tokens(br#"{"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}"#),
            15
        );
        assert_eq!(
            extract_cached_total_tokens(br#"{"usage":{"input_tokens":7,"output_tokens":4}}"#),
            11
        );
        assert_eq!(extract_cached_total_tokens(br#"{"id":"no-usage"}"#), 0);

        // 3. restore_tool_calls restores PII inside JSON tool arguments while preserving valid JSON
        let mut sess = PiiRedactor::new().start_session();
        let masked = sess.redact_text("Bearer my_secret_token_99");
        assert!(masked.contains("[[PII_SECRET_1]]"));
        let mut calls = vec![ParsedToolCall {
            index: 0,
            id: "call_1".to_owned(),
            kind: "function",
            function: prism_engine::frontend::ParsedToolFunction {
                name: "auth".to_owned(),
                arguments: format!(r#"{{"token":"{masked}","note":"keep \"quotes\" safe"}}"#),
            },
        }];
        restore_tool_calls(&mut calls, Some(&sess));
        let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments)?;
        assert_eq!(parsed["token"].as_str(), Some("Bearer my_secret_token_99"));
        assert_eq!(parsed["note"].as_str(), Some("keep \"quotes\" safe"));

        // 4. Streaming ChatChunkDelta serializes tool_calls with required "index"
        let chunk = ChatCompletionChunk {
            id: "c1".to_owned(),
            object: "chat.completion.chunk",
            created: 1,
            model: "m".to_owned(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![ChatChunkToolCall {
                        index: 2,
                        id: "call_3".to_owned(),
                        kind: "function",
                        function: ParsedToolFunction {
                            name: "fn_x".to_owned(),
                            arguments: "{}".to_owned(),
                        },
                    }]),
                },
                finish_reason: None,
            }],
            usage: None,
        };
        let chunk_val = serde_json::to_value(&chunk)?;
        assert_eq!(chunk_val["choices"][0]["delta"]["tool_calls"][0]["index"], 2);
        Ok(())
    }

    #[tokio::test]
    async fn wave1b_admin_400_json_and_deleted_or_sleeping_exact_cache_behavior()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_hal::HalDevice;
        use prism_protocol::{
            AccelBackend, EnterpriseConfig, HardwareConfig, KvCacheDtype, ModelSpec,
            ModelTaskKind, QuantizationMode, ResidencyMode,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, TcpStream};

        let tmp = tempfile::tempdir()?;
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(tmp.path().join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(tmp.path().join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let tensors = [
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ];
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(tmp.path().join("model.safetensors"), file_bytes)?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let st = pool.load_model(
            ModelSpec {
                id: "tiny-emb".to_owned(),
                aliases: Vec::new(),
                path: tmp.path().to_string_lossy().into_owned(),
                task: ModelTaskKind::Embedding,
                quantization: QuantizationMode::Float,
                kv_cache_dtype: KvCacheDtype::Fp16,
                residency: ResidencyMode::Always,
                max_context_len: 128,
                sla_min_kv_tokens: 128,
                sla_target_tpot_ms: 50,
                hard_fuse_tpot_ms: 500,
                mtp_steps: "auto".to_owned(),
                default_dimensions: None,
                idle_unload_secs: None,
                mm_max_images_per_req: None,
                mm_max_pixels: None,
                defaults: Default::default(),
            },
            None,
        );
        assert_eq!(st.runtime_status, EngineRuntimeStatus::Ready);

        let ent = EnterpriseRuntime::new(
            EnterpriseConfig {
                exact_cache_mb: 2,
                ..Default::default()
            },
            None,
            2,
        );
        let state = AppState::with_enterprise(Arc::clone(&pool), 2, 8, 2_000, ent);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        async fn call(
            addr: std::net::SocketAddr,
            method: &str,
            path: &str,
            hdrs: &[(&str, &str)],
            body: &str,
        ) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
            let mut stream = TcpStream::connect(addr).await?;
            let mut raw_hdrs = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                body.len()
            );
            for (k, v) in hdrs {
                raw_hdrs.push_str(&format!("{k}: {v}\r\n"));
            }
            stream.write_all(format!("{raw_hdrs}\r\n{body}").as_bytes()).await?;
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).await?;
            let text = String::from_utf8_lossy(&raw).into_owned();
            let (head, b) = text.split_once("\r\n\r\n").ok_or("missing HTTP split")?;
            let code: u16 = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .ok_or("missing status")?
                .parse()?;
            Ok((code, head.to_ascii_lowercase(), b.to_owned()))
        }

        // Malformed JSON on admin endpoints & /v1/batches returns 400 JSON ApiErrorEnvelope (not 422)
        for path in [
            "/admin/v1/models/reconcile",
            "/admin/v1/models/tiny-emb/residency",
        ] {
            let (code, _, resp_body) = call(addr, "POST", path, &[], "{not-json").await?;
            assert_eq!(code, 400, "expected 400 on {path}, got {code}: {resp_body}");
            let err_val: serde_json::Value = serde_json::from_str(&resp_body)?;
            assert!(err_val.get("error").is_some());
        }

        // Populate ExactCache with key order A, hit with reordered key order B
        let salt_hdr = ("X-Prism-Cache-Salt", "emb-tenant");
        let (c1, h1, _) = call(
            addr,
            "POST",
            "/v1/embeddings",
            &[salt_hdr],
            r#"{"model":"tiny-emb","input":"hello"}"#,
        )
        .await?;
        assert_eq!(c1, 200);
        assert!(h1.contains("x-prism-cache-status: miss"));

        let (c2, h2, _) = call(
            addr,
            "POST",
            "/v1/embeddings",
            &[salt_hdr],
            r#"{ "input" : "hello" , "model" : "tiny-emb" }"#,
        )
        .await?;
        assert_eq!(c2, 200);
        assert!(h2.contains("x-prism-cache-status: hit"));

        // Put model to sleep -> ExactCache STILL hits without waking the sleeping model!
        let (c_sleep, _, _) = call(
            addr,
            "POST",
            "/admin/v1/models/tiny-emb/residency",
            &[],
            r#"{"residency":"on_demand","reason":"test"}"#,
        )
        .await?;
        assert_eq!(c_sleep, 200);
        let (c3, h3, _) = call(
            addr,
            "POST",
            "/v1/embeddings",
            &[salt_hdr],
            r#"{"model":"tiny-emb","input":"hello"}"#,
        )
        .await?;
        assert_eq!(c3, 200);
        assert!(h3.contains("x-prism-cache-status: hit"));
        let st_after = pool
            .list_states()
            .into_iter()
            .find(|m| m.model_id == "tiny-emb")
            .ok_or("missing model")?;
        assert_eq!(st_after.runtime_status, EngineRuntimeStatus::Sleeping);

        // Delete model via reconcile -> MUST return 404 ModelNotFound, never stale 200 HIT!
        let (c_del, _, _) = call(
            addr,
            "POST",
            "/admin/v1/models/reconcile",
            &[],
            r#"{"models":[]}"#,
        )
        .await?;
        assert_eq!(c_del, 200);
        let (c4, _, _) = call(
            addr,
            "POST",
            "/v1/embeddings",
            &[salt_hdr],
            r#"{"model":"tiny-emb","input":"hello"}"#,
        )
        .await?;
        assert_eq!(c4, 404);

        server.abort();
        Ok(())
    }
}
