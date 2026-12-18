//! Axum HTTP handlers and streaming multipart parser for `/v1/files`.

use std::io::Write as _;

use axum::Json;
use axum::body::{Body, Bytes, HttpBody as _};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::stream;
use http_body_util::BodyExt as _;
use serde::Deserialize;

use super::authorize_files_or_batches;
use super::multipart::{extract_multipart_boundary, is_multipart_form_data, stream_multipart_to_temp};
use crate::adapter::http::{
    AppState, build_error_response, has_no_disk_cache_header, server_error_response,
};
use crate::domain::{ApiErrorEnvelope, FileDeletedResponse, FileListResponse, FileObject};
use crate::infra::enterprise::batches::TempUploadFile;

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct JsonFileUploadRequest {
    #[serde(default = "default_upload_filename")]
    filename: String,
    #[serde(default = "default_upload_purpose")]
    purpose: String,
    content: String,
}

pub(super) fn default_upload_filename() -> String {
    "batch_input.jsonl".to_owned()
}

pub(super) fn default_upload_purpose() -> String {
    "batch".to_owned()
}

pub(super) fn payload_too_large_response(limit: usize, detail: Option<&str>) -> Response {
    let message = detail.map_or_else(
        || format!("upload body exceeds max_file_upload_bytes ({limit})"),
        str::to_owned,
    );
    build_error_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        "invalid_request_error",
        Some("payload_too_large"),
        None,
        message,
    )
}

pub(super) fn bad_multipart_response(msg: String) -> Response {
    build_error_response(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        Some("invalid_multipart_upload"),
        None,
        msg,
    )
}

fn check_initial_body_limit(
    headers: &HeaderMap,
    body: &Body,
    limit: usize,
    detail: Option<&str>,
) -> Result<(), Response> {
    if let Some(raw_len) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        && let Ok(parsed_len) = raw_len.trim().parse::<u64>()
        && parsed_len > limit as u64
    {
        return Err(payload_too_large_response(limit, detail));
    }
    if body.size_hint().lower() > limit as u64 {
        return Err(payload_too_large_response(limit, detail));
    }
    Ok(())
}

async fn read_body_limited(
    mut body: Body,
    max_bytes: usize,
    detail: Option<&str>,
) -> Result<Vec<u8>, Response> {
    let mut out = Vec::new();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|e| {
            build_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("invalid_body_stream"),
                None,
                format!("failed to read upload stream: {e}"),
            )
        })?;
        if let Ok(chunk) = frame.into_data() {
            if out.len().saturating_add(chunk.len()) > max_bytes {
                return Err(payload_too_large_response(max_bytes, detail));
            }
            out.extend_from_slice(&chunk);
        }
    }
    Ok(out)
}

async fn stream_raw_body_to_temp(
    mut body: Body,
    max_bytes: usize,
    temp: &mut TempUploadFile,
) -> Result<u64, Response> {
    let mut written: u64 = 0;
    let file = temp.file_mut().map_err(server_error_response)?;
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|e| {
            build_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("invalid_body_stream"),
                None,
                format!("failed to read upload stream: {e}"),
            )
        })?;
        if let Ok(chunk) = frame.into_data() {
            let next_total = written.saturating_add(chunk.len() as u64);
            if next_total > max_bytes as u64 {
                return Err(payload_too_large_response(max_bytes, None));
            }
            file.write_all(&chunk)
                .map_err(|e| server_error_response(e.into()))?;
            written = next_total;
        }
    }
    Ok(written)
}

/// HTTP handler for `GET /v1/files`.
#[utoipa::path(
    get,
    path = "/v1/files",
    tag = "batches",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "List of uploaded and batch output files", body = FileListResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 501, description = "Batch directory not configured", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_list_files(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.list_files(&access) {
        Ok(data) => (StatusCode::OK, Json(FileListResponse { object: "list", data })).into_response(),
        Err(err) => server_error_response(err),
    }
}

/// HTTP handler for `POST /v1/files` (accepts streaming `multipart/form-data`, bounded JSON, or raw JSONL).
#[utoipa::path(
    post,
    path = "/v1/files",
    tag = "batches",
    security(("bearer_auth" = [])),
    request_body(
        content = JsonFileUploadRequest,
        description = "Batch input file upload (multipart/form-data, application/json, or raw JSONL)",
        content_type = "application/json"
    ),
    responses(
        (status = 200, description = "Uploaded batch input file metadata", body = FileObject),
        (status = 400, description = "Invalid file upload payload", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 403, description = "Disk write blocked by confidential policy", body = ApiErrorEnvelope),
        (status = 413, description = "Upload payload exceeds limit", body = ApiErrorEnvelope),
        (status = 501, description = "Batch directory not configured", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_upload_file(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    if has_no_disk_cache_header(&headers) {
        return build_error_response(
            StatusCode::FORBIDDEN,
            "confidential_policy_error",
            Some("confidential_disk_write_blocked"),
            None,
            "cannot persist batch file to disk when X-Prism-No-Disk-Cache=true".to_owned(),
        );
    }
    let max_bytes = state.max_file_upload_bytes;
    if let Err(resp) = check_initial_body_limit(&headers, &body, max_bytes, None) {
        return resp;
    }
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    let is_multipart = is_multipart_form_data(&content_type);
    let media_type = content_type.split(';').next().map(str::trim).unwrap_or("");
    let is_json = !is_multipart && media_type.eq_ignore_ascii_case("application/json");
    const MIN_JSON_FILE_UPLOAD_CAP_BYTES: usize = 1024 * 1024;
    const MAX_JSON_FILE_UPLOAD_CAP_BYTES: usize = 32 * 1024 * 1024;
    let json_limit = max_bytes.min(
        state
            .max_body_bytes
            .clamp(MIN_JSON_FILE_UPLOAD_CAP_BYTES, MAX_JSON_FILE_UPLOAD_CAP_BYTES),
    );
    let json_limit_msg = format!(
        "application/json file upload exceeds JSON upload limit ({json_limit} bytes); use streaming multipart/form-data upload for large files"
    );
    if is_json
        && let Err(resp) = check_initial_body_limit(&headers, &body, json_limit, Some(&json_limit_msg))
    {
        return resp;
    }

    let multipart_boundary = if is_multipart {
        match extract_multipart_boundary(&content_type) {
            Some(b) => Some(b),
            None => {
                return bad_multipart_response(
                    "multipart/form-data Content-Type is missing boundary parameter".to_owned(),
                );
            }
        }
    } else {
        None
    };

    let mut temp = match state.enterprise.batches.begin_temp_upload() {
        Ok(t) => t,
        Err(err) => return server_error_response(err),
    };

    let (filename, purpose, written_bytes): (String, String, u64) =
        if let Some(boundary) = multipart_boundary {
            match stream_multipart_to_temp(body, &boundary, max_bytes, &mut temp).await {
                Ok(parsed) => parsed,
                Err(resp) => return resp,
            }
        } else if is_json {
            let raw = match read_body_limited(body, json_limit, Some(&json_limit_msg)).await {
                Ok(b) => b,
                Err(resp) => return resp,
            };
            let req = match serde_json::from_slice::<JsonFileUploadRequest>(&raw) {
                Ok(r) => r,
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("invalid_json"),
                        None,
                        format!("invalid JSON file upload payload: {e}"),
                    );
                }
            };
            let payload_bytes = req.content.as_bytes();
            let file = match temp.file_mut() {
                Ok(f) => f,
                Err(err) => return server_error_response(err),
            };
            if let Err(err) = file.write_all(payload_bytes) {
                return server_error_response(err.into());
            }
            (req.filename, req.purpose, payload_bytes.len() as u64)
        } else {
            let written = match stream_raw_body_to_temp(body, max_bytes, &mut temp).await {
                Ok(n) => n,
                Err(resp) => return resp,
            };
            (default_upload_filename(), default_upload_purpose(), written)
        };

    match state
        .enterprise
        .batches
        .commit_temp_upload(temp, &filename, &purpose, written_bytes, &access)
    {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    get,
    path = "/v1/files/{id}",
    tag = "batches",
    security(("bearer_auth" = [])),
    params(
        ("id" = String, Path, description = "Uploaded file identifier")
    ),
    responses(
        (status = 200, description = "Uploaded batch input or output file metadata", body = FileObject),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "File not found", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_get_file(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(file_id): AxumPath<String>,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.get_file(&file_id, &access) {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
        Err(err) => server_error_response(err),
    }
}

/// HTTP handler for `DELETE /v1/files/{id}`.
#[utoipa::path(
    delete,
    path = "/v1/files/{id}",
    tag = "batches",
    security(("bearer_auth" = [])),
    params(
        ("id" = String, Path, description = "File identifier to delete")
    ),
    responses(
        (status = 200, description = "Deleted file confirmation", body = FileDeletedResponse),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "File not found", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_delete_file(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(file_id): AxumPath<String>,
) -> Response {
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    match state.enterprise.batches.delete_file(&file_id, &access) {
        Ok(deleted) => (StatusCode::OK, Json(deleted)).into_response(),
        Err(err) => server_error_response(err),
    }
}

#[utoipa::path(
    get,
    path = "/v1/files/{id}/content",
    tag = "batches",
    security(("bearer_auth" = [])),
    params(
        ("id" = String, Path, description = "Uploaded or batch output file identifier")
    ),
    responses(
        (status = 200, description = "Raw JSONL file content", content_type = "text/plain", body = String),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "File not found", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_get_file_content(
    State(state): State<AppState>,
    headers: HeaderMap,
    AxumPath(file_id): AxumPath<String>,
) -> Response {
    const STREAM_CHUNK_BYTES: usize = 64 * 1024;
    let (_lease, access) = match authorize_files_or_batches(&state, &headers) {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };
    let path = match state
        .enterprise
        .batches
        .resolve_file_data_path(&file_id, &access)
    {
        Ok(p) => p,
        Err(err) => return server_error_response(err),
    };
    let file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return build_error_response(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                Some("file_not_found"),
                None,
                format!("file '{file_id}' not found"),
            );
        }
        Err(err) => return server_error_response(err.into()),
    };
    let content_len = file.metadata().await.ok().map(|m| m.len());
    let file_stream = stream::try_unfold(
        (file, vec![0u8; STREAM_CHUNK_BYTES]),
        |(mut f, mut buf)| async move {
            let n = tokio::io::AsyncReadExt::read(&mut f, &mut buf).await?;
            if n == 0 {
                Ok::<_, std::io::Error>(None)
            } else {
                let chunk = Bytes::copy_from_slice(&buf[..n]);
                Ok(Some((chunk, (f, buf))))
            }
        },
    );
    let mut resp = Response::new(Body::from_stream(file_stream));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    if let Some(len) = content_len
        && let Ok(val) = HeaderValue::from_str(&len.to_string())
    {
        resp.headers_mut().insert(header::CONTENT_LENGTH, val);
    }
    resp
}


#[cfg(test)]
pub(super) use super::multipart::parse_multipart_file;
