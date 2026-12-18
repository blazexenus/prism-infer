//! Axum HTTP handlers for `/v1/files` and `/v1/batches`.

pub mod files_http;
mod multipart;

use std::sync::Arc;

use axum::Json;
#[cfg(test)]
use axum::body::Body;
use axum::body::Bytes;
#[cfg(test)]
use axum::http::header;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};

pub(crate) use self::files_http::JsonFileUploadRequest;
pub use self::files_http::{
    handle_delete_file, handle_get_file, handle_get_file_content, handle_list_files,
    handle_upload_file,
};
#[cfg(test)]
use self::files_http::parse_multipart_file;
use crate::adapter::http::chat::parse_json_bytes;
use crate::adapter::http::{
    AppState, authorize_headers, build_error_response, has_no_disk_cache_header,
    server_error_response,
};
use crate::domain::{ApiErrorEnvelope, BatchListResponse, BatchObject, CreateBatchRequest};
use crate::infra::enterprise::api_keys::ApiKeyLease;
use crate::infra::enterprise::batches::{BatchDispatchContext, TenantAccess};

fn authorize_files_or_batches(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<(Option<ApiKeyLease>, TenantAccess), Response> {
    if state.is_non_loopback_listener && !state.enterprise.api_keys.is_enabled() {
        return Err(build_error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            Some("unauthenticated_remote_files_blocked"),
            None,
            "refusing /v1/files* or /v1/batches* operation on a non-loopback listener without authentication: configure [[enterprise.api_keys]]".to_owned(),
        ));
    }
    let lease = authorize_headers(state, headers)?;
    let access = TenantAccess::from_lease(lease.as_ref());
    Ok((lease, access))
}

/// HTTP handler for `GET /v1/batches`.
#[utoipa::path(
    get,
    path = "/v1/batches",
    tag = "batches",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "List of local JSONL batch jobs", body = BatchListResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 501, description = "Batch directory not configured", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_list_batches(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.list_batches(&access) {
        Ok(data) => (StatusCode::OK, Json(BatchListResponse { object: "list", data })).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    post,
    path = "/v1/batches",
    tag = "batches",
    security(("bearer_auth" = [])),
    request_body = CreateBatchRequest,
    responses(
        (status = 200, description = "Created local JSONL batch job", body = BatchObject),
        (status = 400, description = "Invalid batch request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 501, description = "Batch directory not configured", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_create_batch(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let (api_key_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    if has_no_disk_cache_header(&headers) {
        return build_error_response(
            StatusCode::FORBIDDEN,
            "confidential_policy_error",
            Some("confidential_disk_write_blocked"),
            None,
            "cannot schedule persistent disk batch when X-Prism-No-Disk-Cache=true".to_owned(),
        );
    }
    let req: CreateBatchRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.create_batch(
        req,
        BatchDispatchContext {
            pool: Arc::clone(&state.pool),
            concurrency: Arc::clone(&state.concurrency),
            vegas: Arc::clone(&state.enterprise.vegas),
            api_key_lease,
            pii_redaction: state.enterprise.config.pii_redaction,
        },
        &access,
    ) {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    get,
    path = "/v1/batches/{id}",
    tag = "batches",
    security(("bearer_auth" = [])),
    params(
        ("id" = String, Path, description = "Batch job identifier")
    ),
    responses(
        (status = 200, description = "Batch job status metadata", body = BatchObject),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "Batch not found", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_get_batch(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(batch_id): AxumPath<String>,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.get_batch(&batch_id, &access) {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    post,
    path = "/v1/batches/{id}/cancel",
    tag = "batches",
    security(("bearer_auth" = [])),
    params(
        ("id" = String, Path, description = "Batch job identifier")
    ),
    responses(
        (status = 200, description = "Cancelled batch job metadata", body = BatchObject),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "Batch not found", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_cancel_batch(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(batch_id): AxumPath<String>,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.cancel_batch(&batch_id, &access) {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[cfg(test)]
#[path = "batches/tests.rs"]
mod tests;
