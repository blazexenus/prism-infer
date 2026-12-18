use axum::Json;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::header::{
    AUTHORIZATION, CONNECTION, CONTENT_LENGTH, HOST, ORIGIN, TRANSFER_ENCODING,
};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::TryStreamExt;
use serde::Serialize;

use super::{
    BridgeProxyState, constant_time_eq, extract_presented_api_key, is_explicit_origin_allowed,
    is_tauri_origin, normalize_cors_origins,
};

#[derive(Serialize)]
struct BridgeErrorBody<'a> {
    message: String,
    #[serde(rename = "type")]
    kind: &'a str,
    code: &'a str,
}

#[derive(Serialize)]
struct BridgeErrorEnvelope<'a> {
    error: BridgeErrorBody<'a>,
}

pub(crate) fn build_json_error(
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    message: String,
) -> Response {
    let payload = BridgeErrorEnvelope {
        error: BridgeErrorBody {
            message,
            kind,
            code,
        },
    };
    (status, Json(payload)).into_response()
}

fn extract_http_origin_authority(origin: &str) -> Option<&str> {
    let trimmed = origin.trim();
    let (scheme, rest) = trimmed.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    if rest.is_empty() || rest.contains(['/', '?', '#', '@']) {
        return None;
    }
    Some(rest)
}

fn is_same_host_origin(origin: &str, headers: &HeaderMap) -> bool {
    let Some(origin_authority) = extract_http_origin_authority(origin) else {
        return false;
    };
    let Some(host) = headers
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
    else {
        return false;
    };
    origin_authority.eq_ignore_ascii_case(host)
}

fn check_admin_origin_guard(
    cors_allowed_origins: &[String],
    headers: &HeaderMap,
) -> Result<(), Response> {
    if let Some(sec_fetch_site) = headers.get("sec-fetch-site") {
        let Ok(val) = sec_fetch_site.to_str() else {
            return Err(build_json_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "cross_origin_admin_blocked",
                "invalid Sec-Fetch-Site header on /admin/v1/* endpoint".to_owned(),
            ));
        };
        if val.trim().eq_ignore_ascii_case("cross-site") {
            return Err(build_json_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "cross_origin_admin_blocked",
                "cross-site browser request blocked on /admin/v1/* endpoint".to_owned(),
            ));
        }
    }

    if let Some(origin_val) = headers.get(ORIGIN) {
        let Ok(origin_raw) = origin_val.to_str() else {
            return Err(build_json_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "cross_origin_admin_blocked",
                "invalid Origin header on /admin/v1/* endpoint".to_owned(),
            ));
        };
        let origin = origin_raw.trim().trim_end_matches('/');
        let normalized_allowlist = normalize_cors_origins(cors_allowed_origins.iter().cloned());
        let allowed = is_same_host_origin(origin, headers)
            || is_tauri_origin(origin)
            || is_explicit_origin_allowed(origin, &normalized_allowlist);
        if !allowed {
            return Err(build_json_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "cross_origin_admin_blocked",
                format!("cross-origin request from '{origin}' blocked on /admin/v1/* endpoint"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn is_hop_by_hop_header(lower: &str) -> bool {
    lower == HOST.as_str()
        || lower == CONTENT_LENGTH.as_str()
        || lower == CONNECTION.as_str()
        || lower == TRANSFER_ENCODING.as_str()
}

pub(super) async fn handle_bridge_proxy(
    State(state): State<BridgeProxyState>,
    req: Request<Body>,
) -> Response {
    let path_and_query = req
        .uri()
        .path_and_query()
        .map_or("/", axum::http::uri::PathAndQuery::as_str)
        .to_owned();
    let path_only = req.uri().path().to_owned();

    if path_only.starts_with("/admin/v1/")
        && let Err(resp) = check_admin_origin_guard(&state.cors_allowed_origins, req.headers())
    {
        return resp;
    }

    let upstream_opt = match state.upstream.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let Some(upstream) = upstream_opt else {
        return build_json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "sidecar_unavailable",
            "prism sidecar is not running; inspect sidecar status or restart sidecar".to_owned(),
        );
    };

    let is_health = path_only == "/healthz" || path_only == "/healthz/devices";
    let normalized_path = path_only.trim_start_matches('/');
    let is_admin = normalized_path == "admin/v1" || normalized_path.starts_with("admin/v1/");
    let presented_key = extract_presented_api_key(req.headers()).map(str::to_owned);

    if state.is_non_loopback && !is_health {
        let Some(ref expected_ext_key) = upstream.external_bridge_bearer_key else {
            return build_json_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "unauthenticated_remote_admin_blocked",
                "refusing operation on non-loopback bridge without an active external bearer key"
                    .to_owned(),
            );
        };
        let authorized = presented_key
            .as_deref()
            .is_some_and(|presented| constant_time_eq(presented.as_bytes(), expected_ext_key.as_bytes()));
        if !authorized {
            let status = if state.force_non_loopback && presented_key.is_none() && is_admin {
                StatusCode::FORBIDDEN
            } else {
                StatusCode::UNAUTHORIZED
            };
            return build_json_error(
                status,
                "authentication_error",
                "unauthorized",
                "valid external bridge Bearer API key is required on non-loopback listener"
                    .to_owned(),
            );
        }
        if is_admin {
            return build_json_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "insufficient_api_key_role",
                "external bridge key is restricted to inference endpoints and cannot access /admin/v1/*"
                    .to_owned(),
            );
        }
    }

    let method = match reqwest::Method::from_bytes(req.method().as_str().as_bytes()) {
        Ok(m) => m,
        Err(err) => {
            return build_json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_method",
                format!("invalid HTTP method: {err}"),
            );
        }
    };

    let target_url = format!(
        "{}{}",
        upstream.base_url.trim_end_matches('/'),
        path_and_query
    );
    let mut forward_headers = reqwest::header::HeaderMap::new();
    let mut has_auth = false;
    for (k, v) in req.headers() {
        let lower = k.as_str().to_ascii_lowercase();
        if is_hop_by_hop_header(&lower) {
            continue;
        }
        if lower == AUTHORIZATION.as_str() || lower == "x-api-key" {
            has_auth = true;
        }
        if let (Ok(name), Ok(val)) = (
            reqwest::header::HeaderName::from_bytes(lower.as_bytes()),
            reqwest::header::HeaderValue::from_bytes(v.as_bytes()),
        ) {
            forward_headers.append(name, val);
        }
    }

    if !state.is_non_loopback && !has_auth {
        let bearer = format!("Bearer {}", upstream.session_token);
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&bearer) {
            forward_headers.insert(reqwest::header::AUTHORIZATION, val);
        }
    }

    let req_stream = req
        .into_body()
        .into_data_stream()
        .map_err(std::io::Error::other);
    let builder = state
        .http_client
        .request(method, &target_url)
        .headers(forward_headers)
        .body(reqwest::Body::wrap_stream(req_stream));

    let upstream_resp = match builder.send().await {
        Ok(r) => r,
        Err(err) => {
            return build_json_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "sidecar_upstream_error",
                format!("failed to reach prism sidecar upstream: {err}"),
            );
        }
    };

    let resp_status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp_builder = Response::builder().status(resp_status);
    for (k, v) in upstream_resp.headers() {
        let lower = k.as_str().to_ascii_lowercase();
        if is_hop_by_hop_header(&lower) {
            continue;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_str().as_bytes()),
            HeaderValue::from_bytes(v.as_bytes()),
        ) {
            resp_builder = resp_builder.header(name, val);
        }
    }
    let body = Body::from_stream(
        upstream_resp
            .bytes_stream()
            .map_err(std::io::Error::other),
    );
    resp_builder.body(body).unwrap_or_else(|err| {
        build_json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "response_build_failed",
            format!("failed to build bridge response: {err}"),
        )
    })
}
