//! Studio control-plane HTTP handlers (`/admin/v1/studio/*`).

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use prism_protocol::{ModelPullSource, PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION};

use crate::adapter::http::chat::parse_json_bytes;
use crate::adapter::http::{
    AppState, authorize_admin_headers, authorize_admin_mutation, server_error_response,
    validate_admin_paths,
};
use crate::app::studio::{
    cancel_job_use_case, get_job_use_case, hal_device_summary, list_jobs_use_case,
    scan_models_use_case, start_pack_job_use_case, start_pull_job_use_case,
};
use crate::domain::{
    ApiErrorEnvelope, ScanModelsRequest, ScanModelsResponse, StartPackJobRequest,
    StartPullJobRequest, StudioJobListResponse, StudioJobRecord, StudioRuntimeOverviewResponse,
};

#[utoipa::path(
    get,
    path = "/admin/v1/studio/runtime",
    tag = "studio",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "Studio runtime overview (versions, HAL device, hardware budget, loaded models)", body = StudioRuntimeOverviewResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_runtime(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = authorize_admin_headers(&state, &headers) {
        return resp;
    }
    let info = state.pool.device().info();
    let overview = StudioRuntimeOverviewResponse {
        engine_version: PRISM_ENGINE_VERSION.to_owned(),
        format_version: PRISM_FORMAT_VERSION,
        device: hal_device_summary(info),
        hardware: state.pool.hardware().clone(),
        models: state.pool.list_states(),
        loaded_specs: state.pool.list_specs(),
    };
    (StatusCode::OK, Json(overview)).into_response()
}

#[utoipa::path(
    post,
    path = "/admin/v1/studio/scan-models",
    tag = "studio",
    security(("bearer_auth" = [])),
    request_body = ScanModelsRequest,
    responses(
        (status = 200, description = "Discovered local GGUF, Safetensors, and .prism artifacts", body = ScanModelsResponse),
        (status = 400, description = "Invalid scan directory or JSON payload", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_scan_models(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let req: ScanModelsRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Err(resp) = validate_admin_paths(&state, &[req.dir.as_str()]) {
        return resp;
    }
    let scanner = state.studio_scanner.clone();
    match tokio::task::spawn_blocking(move || scan_models_use_case(scanner.as_ref(), &req)).await {
        Ok(Ok(res)) => (StatusCode::OK, Json(res)).into_response(),
        Ok(Err(err)) => server_error_response(err),
        Err(join_err) => server_error_response(crate::domain::ServerError::BadRequest {
            code: "scan_worker_failed",
            message: format!("scan worker join error: {join_err}"),
        }),
    }
}

#[utoipa::path(
    get,
    path = "/admin/v1/studio/jobs",
    tag = "studio",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "List recent Studio pull/pack jobs (up to 64 entries)", body = StudioJobListResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_list_jobs(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = authorize_admin_headers(&state, &headers) {
        return resp;
    }
    let res = list_jobs_use_case(state.studio_jobs.as_ref());
    (StatusCode::OK, Json(res)).into_response()
}

#[utoipa::path(
    get,
    path = "/admin/v1/studio/jobs/{job_id}",
    tag = "studio",
    security(("bearer_auth" = [])),
    params(
        ("job_id" = String, Path, description = "Studio job identifier")
    ),
    responses(
        (status = 200, description = "Studio job record", body = StudioJobRecord),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope),
        (status = 404, description = "Job not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_get_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = authorize_admin_headers(&state, &headers) {
        return resp;
    }
    match get_job_use_case(state.studio_jobs.as_ref(), &job_id) {
        Ok(job) => (StatusCode::OK, Json(job)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    post,
    path = "/admin/v1/studio/jobs/pull",
    tag = "studio",
    security(("bearer_auth" = [])),
    request_body = StartPullJobRequest,
    responses(
        (status = 202, description = "Pull job accepted and queued", body = StudioJobRecord),
        (status = 400, description = "Invalid pull job request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_start_pull_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let req: StartPullJobRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let path_check = if req.source == ModelPullSource::OfflineBundle {
        validate_admin_paths(&state, &[req.out_dir.as_str(), req.repo.as_str()])
    } else {
        validate_admin_paths(&state, &[req.out_dir.as_str()])
    };
    if let Err(resp) = path_check {
        return resp;
    }
    match start_pull_job_use_case(state.studio_jobs.as_ref(), req) {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    post,
    path = "/admin/v1/studio/jobs/pack",
    tag = "studio",
    security(("bearer_auth" = [])),
    request_body = StartPackJobRequest,
    responses(
        (status = 202, description = "Pack job accepted and queued", body = StudioJobRecord),
        (status = 400, description = "Invalid pack job request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_start_pack_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    let req: StartPackJobRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Err(resp) = validate_admin_paths(&state, &[req.model_dir.as_str(), req.output_path.as_str()])
    {
        return resp;
    }
    match start_pack_job_use_case(state.studio_jobs.as_ref(), req) {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    post,
    path = "/admin/v1/studio/jobs/{job_id}/cancel",
    tag = "studio",
    security(("bearer_auth" = [])),
    params(
        ("job_id" = String, Path, description = "Studio job identifier")
    ),
    responses(
        (status = 200, description = "Studio job cancelled or already terminal", body = StudioJobRecord),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Forbidden", body = ApiErrorEnvelope),
        (status = 404, description = "Job not found", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_studio_cancel_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = authorize_admin_mutation(&state, &headers) {
        return resp;
    }
    match cancel_job_use_case(state.studio_jobs.as_ref(), &job_id) {
        Ok(job) => (StatusCode::OK, Json(job)).into_response(),
        Err(err) => server_error_response(err),
    }
}
