//! Axum HTTP handlers and multipart parser for `/v1/files` and `/v1/batches`.

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;

use crate::adapter::http::chat::parse_json_bytes;
use crate::adapter::http::{
    AppState, authorize_headers, build_error_response, has_no_disk_cache_header,
    server_error_response,
};
use crate::domain::{ApiErrorEnvelope, BatchObject, CreateBatchRequest, FileObject};
use crate::infra::enterprise::batches::BatchDispatchContext;

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct JsonFileUploadRequest {
    #[serde(default = "default_upload_filename")]
    filename: String,
    #[serde(default = "default_upload_purpose")]
    purpose: String,
    content: String,
}

fn default_upload_filename() -> String {
    "batch_input.jsonl".to_owned()
}

fn default_upload_purpose() -> String {
    "batch".to_owned()
}

/// HTTP handler for `POST /v1/files` (accepts `multipart/form-data`, JSON, or raw JSONL).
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
        (status = 501, description = "Batch directory not configured", body = ApiErrorEnvelope)
    )
)]
pub async fn handle_upload_file(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    if has_no_disk_cache_header(&headers) {
        return build_error_response(
            StatusCode::FORBIDDEN,
            "confidential_policy_error",
            Some("confidential_disk_write_blocked"),
            None,
            "cannot persist batch file to disk when X-Prism-No-Disk-Cache=true".to_owned(),
        );
    }
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();

    let (filename, purpose, payload): (String, String, Vec<u8>) =
        if let Some(boundary) = extract_multipart_boundary(content_type) {
            match parse_multipart_file(&body, &boundary) {
                Ok(parsed) => parsed,
                Err(msg) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("invalid_multipart_upload"),
                        None,
                        msg,
                    );
                }
            }
        } else if content_type.contains("application/json") {
            match serde_json::from_slice::<JsonFileUploadRequest>(&body) {
                Ok(req) => (req.filename, req.purpose, req.content.into_bytes()),
                Err(e) => {
                    return build_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        Some("invalid_json"),
                        None,
                        format!("invalid JSON file upload payload: {e}"),
                    );
                }
            }
        } else {
            (
                default_upload_filename(),
                default_upload_purpose(),
                body.to_vec(),
            )
        };

    match state
        .enterprise
        .batches
        .store_file(&filename, &purpose, &payload)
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
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    match state.enterprise.batches.get_file(&file_id) {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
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
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    match state.enterprise.batches.read_file_content(&file_id) {
        Ok(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/x-ndjson")],
            bytes,
        )
            .into_response(),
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
    let api_key_lease = match authorize_headers(&state, &headers) {
        Ok(l) => l,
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
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    match state.enterprise.batches.get_batch(&batch_id) {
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
    if let Err(resp) = authorize_headers(&state, &headers) {
        return resp;
    }
    match state.enterprise.batches.cancel_batch(&batch_id) {
        Ok(obj) => (StatusCode::OK, Json(obj)).into_response(),
        Err(err) => server_error_response(err),
    }
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    if !content_type
        .to_ascii_lowercase()
        .contains("multipart/form-data")
    {
        return None;
    }
    for part in content_type.split(';') {
        let trimmed = part.trim();
        if let Some(val) = trimmed
            .strip_prefix("boundary=")
            .or_else(|| trimmed.strip_prefix("BOUNDARY="))
        {
            let clean = val.trim().trim_matches('"');
            if !clean.is_empty() {
                return Some(clean.to_owned());
            }
        }
    }
    None
}

fn parse_multipart_file(body: &[u8], boundary: &str) -> Result<(String, String, Vec<u8>), String> {
    let marker = format!("--{boundary}").into_bytes();
    let mut filename = default_upload_filename();
    let mut purpose = default_upload_purpose();
    let mut file_bytes: Option<Vec<u8>> = None;

    let mut pos = find_subslice(body, &marker).ok_or("missing multipart boundary")?;
    while pos < body.len() {
        pos += marker.len();
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let next_boundary = find_subslice(&body[pos..], &marker)
            .map(|rel| pos + rel)
            .unwrap_or(body.len());
        let part = &body[pos..next_boundary];
        let (hdr_bytes, mut val_bytes) = if let Some(split) = find_subslice(part, b"\r\n\r\n") {
            (&part[..split], &part[split + 4..])
        } else if let Some(split) = find_subslice(part, b"\n\n") {
            (&part[..split], &part[split + 2..])
        } else {
            pos = next_boundary;
            continue;
        };
        if val_bytes.ends_with(b"\r\n") {
            val_bytes = &val_bytes[..val_bytes.len() - 2];
        } else if val_bytes.ends_with(b"\n") {
            val_bytes = &val_bytes[..val_bytes.len() - 1];
        }
        let hdr_str = String::from_utf8_lossy(hdr_bytes);
        let field_name = extract_header_param(&hdr_str, "name");
        if let Some(fname) = extract_header_param(&hdr_str, "filename")
            && !fname.is_empty()
        {
            filename = fname;
        }
        match field_name.as_deref() {
            Some("purpose") => {
                let p = String::from_utf8_lossy(val_bytes).trim().to_owned();
                if !p.is_empty() {
                    purpose = p;
                }
            }
            Some("file") => {
                file_bytes = Some(val_bytes.to_vec());
            }
            _ => {}
        }
        pos = next_boundary;
    }

    let bytes = file_bytes.ok_or_else(|| "multipart upload missing 'file' field".to_owned())?;
    Ok((filename, purpose, bytes))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_header_param(headers: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = headers.find(&needle)? + needle.len();
    let end = headers[start..].find('"')?;
    Some(headers[start..start + end].to_owned())
}

#[cfg(test)]
#[path = "batches/tests.rs"]
mod tests;
