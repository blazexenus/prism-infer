//! HTTP security guards: strict CORS policy, admin role/origin checks, and Studio filesystem bounds.

use std::path::{Component, Path, PathBuf};

use axum::http::request::Parts as RequestParts;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::Response;
use prism_protocol::ApiKeyRole;
use tower_http::cors::{AllowOrigin, CorsLayer};

use crate::adapter::http::{AppState, authorize_headers, build_error_response};
use crate::infra::enterprise::api_keys::ApiKeyLease;
use crate::infra::enterprise::{
    HEADER_PRISM_CACHE_STATUS, HEADER_PRISM_DISK_WRITE_BYTES, HEADER_PRISM_ZEROIZED,
};

const TAURI_WEBVIEW_ORIGINS: [&str; 3] = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

/// Returns `true` when `listen` targets a non-loopback address (fail-closed on unparseable hosts).
#[must_use]
pub fn is_non_loopback_listen_addr(listen: &str) -> bool {
    let trimmed = listen.trim();
    if let Ok(sock) = trimmed.parse::<std::net::SocketAddr>() {
        return !sock.ip().is_loopback();
    }
    if let Ok(ip) = trimmed.parse::<std::net::IpAddr>() {
        return !ip.is_loopback();
    }
    if let Some((host, _port)) = trimmed.rsplit_once(':') {
        let host_clean = host.trim().trim_start_matches('[').trim_end_matches(']');
        if host_clean.eq_ignore_ascii_case("localhost") {
            return false;
        }
        if let Ok(ip) = host_clean.parse::<std::net::IpAddr>() {
            return !ip.is_loopback();
        }
    }
    true
}

fn normalize_origin_entry(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn is_tauri_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    TAURI_WEBVIEW_ORIGINS
        .iter()
        .any(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

fn is_explicit_origin_allowed(origin: &str, allowed_origins: &[String]) -> bool {
    let trimmed = origin.trim();
    allowed_origins
        .iter()
        .any(|entry| entry != "*" && trimmed.eq_ignore_ascii_case(entry))
}

/// Builds a controlled CORS layer allowing Tauri WebView origins and explicit `cors_allowed_origins`
/// (or wildcard `Any` only when `"*"` is explicitly configured).
pub fn build_cors_layer(cors_allowed_origins: &[String]) -> CorsLayer {
    let normalized: Vec<String> = cors_allowed_origins
        .iter()
        .filter_map(|s| normalize_origin_entry(s))
        .collect();
    let allow_any = normalized.iter().any(|o| o == "*");
    let allow_origin = if allow_any {
        AllowOrigin::any()
    } else {
        AllowOrigin::predicate(move |origin: &HeaderValue, _parts: &RequestParts| {
            let Ok(origin_str) = origin.to_str() else {
                return false;
            };
            let clean = origin_str.trim().trim_end_matches('/');
            is_tauri_origin(clean) || is_explicit_origin_allowed(clean, &normalized)
        })
    };
    CorsLayer::new()
        .allow_origin(allow_origin)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([
            header::AUTHORIZATION,
            header::CONTENT_TYPE,
            header::ACCEPT,
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("anthropic-version"),
            HeaderName::from_static("x-prism-cache-salt"),
            HeaderName::from_static("x-prism-no-disk-cache"),
            HeaderName::from_static("x-prism-lane"),
            HeaderName::from_static("x-prism-priority"),
        ])
        .expose_headers([
            HeaderName::from_static(HEADER_PRISM_ZEROIZED),
            HeaderName::from_static(HEADER_PRISM_DISK_WRITE_BYTES),
            HeaderName::from_static(HEADER_PRISM_CACHE_STATUS),
            HeaderName::from_static("x-prism-spillover"),
        ])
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
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
    else {
        return false;
    };
    origin_authority.eq_ignore_ascii_case(host)
}

fn check_admin_origin_guard(state: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    if let Some(sec_fetch_site) = headers.get("sec-fetch-site") {
        let Ok(val) = sec_fetch_site.to_str() else {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("cross_origin_admin_blocked"),
                None,
                "invalid Sec-Fetch-Site header on /admin/v1/* endpoint".to_owned(),
            ));
        };
        if val.trim().eq_ignore_ascii_case("cross-site") {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("cross_origin_admin_blocked"),
                None,
                "cross-site browser request blocked on /admin/v1/* endpoint".to_owned(),
            ));
        }
    }

    if let Some(origin_val) = headers.get(header::ORIGIN) {
        let Ok(origin_raw) = origin_val.to_str() else {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("cross_origin_admin_blocked"),
                None,
                "invalid Origin header on /admin/v1/* endpoint".to_owned(),
            ));
        };
        let origin = origin_raw.trim().trim_end_matches('/');
        let normalized_allowlist: Vec<String> = state
            .cors_allowed_origins
            .iter()
            .filter_map(|s| normalize_origin_entry(s))
            .collect();
        let allowed = is_same_host_origin(origin, headers)
            || is_tauri_origin(origin)
            || is_explicit_origin_allowed(origin, &normalized_allowlist);
        if !allowed {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("cross_origin_admin_blocked"),
                None,
                format!("cross-origin request from '{origin}' blocked on /admin/v1/* endpoint"),
            ));
        }
    }
    Ok(())
}

/// Authorizes `/admin/v1/*` requests: enforces browser cross-origin guard,
/// fail-closed non-loopback authentication, and `ApiKeyRole::Admin` whenever
/// `enterprise.api_keys` is enabled.
pub(crate) fn authorize_admin_headers(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<Option<ApiKeyLease>, Response> {
    check_admin_origin_guard(state, headers)?;
    enforce_remote_admin_auth(state)?;
    let lease_opt = authorize_headers(state, headers)?;
    if let Some(ref lease) = lease_opt
        && lease.role() != ApiKeyRole::Admin
    {
        return Err(build_error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            Some("insufficient_api_key_role"),
            None,
            format!(
                "API key scope '{}' has role '{}' and lacks 'admin' permission for /admin/v1/* endpoints",
                lease.scope(),
                lease.role().as_str()
            ),
        ));
    }
    Ok(lease_opt)
}

fn normalized_allowed_roots(state: &AppState) -> Vec<PathBuf> {
    state
        .enterprise
        .config
        .studio_allowed_roots
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// Blocks unauthenticated `/admin/v1/*` operations on non-loopback listeners whenever
/// `enterprise.api_keys` is disabled (`studio_allowed_roots` only enforces path containment
/// and never exempts remote authentication).
pub(crate) fn enforce_remote_admin_auth(state: &AppState) -> Result<(), Response> {
    if state.is_non_loopback_listener && !state.enterprise.api_keys.is_enabled() {
        return Err(build_error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            Some("unauthenticated_remote_admin_blocked"),
            None,
            "refusing /admin/v1/* operation on a non-loopback listener without authentication: configure an [[enterprise.api_keys]] entry with role = \"admin\"".to_owned(),
        ));
    }
    Ok(())
}

/// Authorizes mutating or directory-scanning `/admin/v1/*` requests: enforces browser
/// cross-origin guard, fail-closed non-loopback authentication, and `ApiKeyRole::Admin`.
pub(crate) fn authorize_admin_mutation(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<Option<ApiKeyLease>, Response> {
    authorize_admin_headers(state, headers)
}

fn resolve_path_with_ancestor_guard(raw: &Path) -> Result<PathBuf, &'static str> {
    let abs = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|_| "failed to resolve current working directory")?
            .join(raw)
    };
    if let Ok(canon) = abs.canonicalize() {
        return Ok(canon);
    }
    if abs.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("parent traversal in non-existent path");
    }
    for ancestor in abs.ancestors() {
        if ancestor.as_os_str().is_empty() {
            continue;
        }
        match std::fs::symlink_metadata(ancestor) {
            Ok(meta) => {
                let canon_ancestor = ancestor.canonicalize().map_err(|_| {
                    if meta.file_type().is_symlink() {
                        "dangling symlink in path"
                    } else {
                        "cannot canonicalize existing ancestor path"
                    }
                })?;
                let rel = abs
                    .strip_prefix(ancestor)
                    .map_err(|_| "invalid path prefix relative to ancestor")?;
                let mut resolved = canon_ancestor;
                for comp in rel.components() {
                    match comp {
                        Component::Normal(seg) => resolved.push(seg),
                        Component::CurDir => {}
                        Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                            return Err("parent or root traversal in non-existent path suffix");
                        }
                    }
                }
                return Ok(resolved);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return Err("failed to inspect path ancestor metadata"),
        }
    }
    Err("no existing ancestor directory found for path")
}

/// Validates that all supplied filesystem paths resolve within at least one configured
/// `enterprise.studio_allowed_roots` directory. Loopback listeners permit an empty
/// `studio_allowed_roots`, whereas non-loopback listeners fail closed with
/// `studio_allowed_roots_required_on_non_loopback` when `studio_allowed_roots` is empty.
pub(crate) fn validate_admin_paths(state: &AppState, paths: &[&str]) -> Result<(), Response> {
    let roots = normalized_allowed_roots(state);
    if roots.is_empty() {
        if state.is_non_loopback_listener {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("studio_allowed_roots_required_on_non_loopback"),
                None,
                "refusing filesystem path access or directory scan on a non-loopback listener without enterprise.studio_allowed_roots configured".to_owned(),
            ));
        }
        return Ok(());
    }
    let resolved_roots: Vec<PathBuf> = roots
        .iter()
        .filter_map(|root| resolve_path_with_ancestor_guard(root).ok())
        .collect();
    if resolved_roots.is_empty() {
        return Err(build_error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            Some("path_outside_allowed_roots"),
            None,
            "no configured enterprise.studio_allowed_roots could be resolved".to_owned(),
        ));
    }
    for raw in paths {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("path_outside_allowed_roots"),
                None,
                "empty path is outside enterprise.studio_allowed_roots".to_owned(),
            ));
        }
        let resolved_target = resolve_path_with_ancestor_guard(Path::new(trimmed)).map_err(|reason| {
            build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("path_outside_allowed_roots"),
                None,
                format!("path '{trimmed}' blocked by enterprise.studio_allowed_roots ({reason})"),
            )
        })?;
        if !resolved_roots
            .iter()
            .any(|root| resolved_target.starts_with(root))
        {
            return Err(build_error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                Some("path_outside_allowed_roots"),
                None,
                format!(
                    "path '{trimmed}' (resolved '{}') is outside enterprise.studio_allowed_roots",
                    resolved_target.display()
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_loopback_listen_addr_distinguishes_loopback_and_unspecified_hosts() {
        assert!(!is_non_loopback_listen_addr("127.0.0.1:18100"));
        assert!(!is_non_loopback_listen_addr("[::1]:18100"));
        assert!(!is_non_loopback_listen_addr("localhost:18100"));
        assert!(is_non_loopback_listen_addr("0.0.0.0:18100"));
        assert!(is_non_loopback_listen_addr("[::]:18100"));
        assert!(is_non_loopback_listen_addr("192.168.1.10:18100"));
    }

    #[test]
    fn resolve_path_with_ancestor_guard_blocks_parent_dir_in_nonexistent_suffix()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("allowed");
        std::fs::create_dir_all(&root)?;
        let canon_root = root.canonicalize()?;

        let valid_new = root.join("nested").join("model.prism");
        let resolved = resolve_path_with_ancestor_guard(&valid_new)
            .map_err(|e| format!("expected valid path, got: {e}"))?;
        assert_eq!(resolved, canon_root.join("nested").join("model.prism"));

        let traversal = root.join("nested").join("..").join("..").join("escape.prism");
        assert!(resolve_path_with_ancestor_guard(&traversal).is_err());
        Ok(())
    }

    fn sha256_hex_digest(raw: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = Sha256::digest(raw);
        let mut out = String::with_capacity(64);
        for &b in digest.as_slice() {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    fn build_security_test_state(
        is_non_loopback_listener: bool,
        studio_allowed_roots: Vec<String>,
        api_keys: Vec<prism_protocol::StaticApiKeyConfig>,
    ) -> Result<AppState, Box<dyn std::error::Error>> {
        use std::sync::Arc;
        use prism_engine::runtime::pool::ModelPool;
        use prism_hal::HalDevice;
        use prism_protocol::{AccelBackend, EnterpriseConfig, HardwareConfig};
        use crate::infra::enterprise::EnterpriseRuntime;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let ent = EnterpriseRuntime::new(
            EnterpriseConfig {
                api_keys,
                studio_allowed_roots,
                ..Default::default()
            },
            None,
            2,
        );
        Ok(AppState::with_enterprise(pool, 2, 8, 5_000, ent)
            .with_server_security(Vec::new(), is_non_loopback_listener))
    }

    async fn assert_error_response(
        resp: Response,
        expected_status: StatusCode,
        expected_code: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(resp.status(), expected_status);
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024).await?;
        let env: crate::domain::ApiErrorEnvelope = serde_json::from_slice(&bytes)?;
        assert_eq!(env.error.code.as_deref(), Some(expected_code));
        Ok(())
    }

    #[tokio::test]
    async fn enforce_remote_admin_auth_does_not_exempt_studio_allowed_roots()
    -> Result<(), Box<dyn std::error::Error>> {
        let loopback = build_security_test_state(false, Vec::new(), Vec::new())?;
        assert!(enforce_remote_admin_auth(&loopback).is_ok());

        let remote_no_roots = build_security_test_state(true, Vec::new(), Vec::new())?;
        let err_no_roots = enforce_remote_admin_auth(&remote_no_roots)
            .err()
            .ok_or("expected 403 when non-loopback has no api keys")?;
        assert_error_response(
            err_no_roots,
            StatusCode::FORBIDDEN,
            "unauthenticated_remote_admin_blocked",
        )
        .await?;

        let remote_with_roots =
            build_security_test_state(true, vec!["/models".to_owned()], Vec::new())?;
        let err_with_roots = enforce_remote_admin_auth(&remote_with_roots)
            .err()
            .ok_or("expected 403 even when studio_allowed_roots is configured")?;
        assert_error_response(
            err_with_roots,
            StatusCode::FORBIDDEN,
            "unauthenticated_remote_admin_blocked",
        )
        .await?;

        let remote_with_admin = build_security_test_state(
            true,
            vec!["/models".to_owned()],
            vec![prism_protocol::StaticApiKeyConfig {
                key_sha256: sha256_hex_digest(b"admin-key"),
                role: ApiKeyRole::Admin,
                scope: "admin".to_owned(),
                rpm_limit: 60,
                tpm_limit: 0,
                max_concurrency: 4,
                daily_token_limit: 0,
            }],
        )?;
        assert!(enforce_remote_admin_auth(&remote_with_admin).is_ok());
        Ok(())
    }

    #[tokio::test]
    async fn authorize_admin_mutation_enforces_remote_auth_and_admin_role()
    -> Result<(), Box<dyn std::error::Error>> {
        let remote_no_keys =
            build_security_test_state(true, vec!["/models".to_owned()], Vec::new())?;
        let unauth_resp = authorize_admin_mutation(&remote_no_keys, &HeaderMap::new())
            .err()
            .ok_or("expected 403 for unauthenticated non-loopback mutation")?;
        assert_error_response(
            unauth_resp,
            StatusCode::FORBIDDEN,
            "unauthenticated_remote_admin_blocked",
        )
        .await?;

        let remote_with_keys = build_security_test_state(
            true,
            vec!["/models".to_owned()],
            vec![
                prism_protocol::StaticApiKeyConfig {
                    key_sha256: sha256_hex_digest(b"admin-secret"),
                    role: ApiKeyRole::Admin,
                    scope: "ops-admin".to_owned(),
                    rpm_limit: 60,
                    tpm_limit: 0,
                    max_concurrency: 4,
                    daily_token_limit: 0,
                },
                prism_protocol::StaticApiKeyConfig {
                    key_sha256: sha256_hex_digest(b"infer-secret"),
                    role: ApiKeyRole::Inference,
                    scope: "infer".to_owned(),
                    rpm_limit: 60,
                    tpm_limit: 0,
                    max_concurrency: 4,
                    daily_token_limit: 0,
                },
            ],
        )?;
        let missing_hdr_resp = authorize_admin_mutation(&remote_with_keys, &HeaderMap::new())
            .err()
            .ok_or("expected 401 when api_keys enabled without token")?;
        assert_eq!(missing_hdr_resp.status(), StatusCode::UNAUTHORIZED);

        let mut infer_hdrs = HeaderMap::new();
        infer_hdrs.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer infer-secret"),
        );
        let infer_resp = authorize_admin_mutation(&remote_with_keys, &infer_hdrs)
            .err()
            .ok_or("expected 403 for inference role key")?;
        assert_error_response(
            infer_resp,
            StatusCode::FORBIDDEN,
            "insufficient_api_key_role",
        )
        .await?;

        let mut admin_hdrs = HeaderMap::new();
        admin_hdrs.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer admin-secret"),
        );
        let lease = authorize_admin_mutation(&remote_with_keys, &admin_hdrs)
            .map_err(|resp| format!("unexpected admin auth failure: {}", resp.status()))?;
        assert!(lease.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn authorize_admin_headers_enforces_remote_auth_and_role_for_readonly_routes()
    -> Result<(), Box<dyn std::error::Error>> {
        let loopback_no_keys = build_security_test_state(false, Vec::new(), Vec::new())?;
        let loopback_lease = authorize_admin_headers(&loopback_no_keys, &HeaderMap::new())
            .map_err(|resp| format!("unexpected loopback auth failure: {}", resp.status()))?;
        assert!(loopback_lease.is_none());

        let remote_no_keys = build_security_test_state(true, Vec::new(), Vec::new())?;
        let remote_blocked = authorize_admin_headers(&remote_no_keys, &HeaderMap::new())
            .err()
            .ok_or("expected 403 for unauthenticated non-loopback read-only admin request")?;
        assert_error_response(
            remote_blocked,
            StatusCode::FORBIDDEN,
            "unauthenticated_remote_admin_blocked",
        )
        .await?;

        let remote_with_keys = build_security_test_state(
            true,
            Vec::new(),
            vec![
                prism_protocol::StaticApiKeyConfig {
                    key_sha256: sha256_hex_digest(b"admin-secret"),
                    role: ApiKeyRole::Admin,
                    scope: "ops-admin".to_owned(),
                    rpm_limit: 60,
                    tpm_limit: 0,
                    max_concurrency: 4,
                    daily_token_limit: 0,
                },
                prism_protocol::StaticApiKeyConfig {
                    key_sha256: sha256_hex_digest(b"infer-secret"),
                    role: ApiKeyRole::Inference,
                    scope: "infer".to_owned(),
                    rpm_limit: 60,
                    tpm_limit: 0,
                    max_concurrency: 4,
                    daily_token_limit: 0,
                },
            ],
        )?;

        let mut infer_hdrs = HeaderMap::new();
        infer_hdrs.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer infer-secret"),
        );
        let infer_resp = authorize_admin_headers(&remote_with_keys, &infer_hdrs)
            .err()
            .ok_or("expected 403 for inference key on read-only admin route")?;
        assert_error_response(
            infer_resp,
            StatusCode::FORBIDDEN,
            "insufficient_api_key_role",
        )
        .await?;

        let mut admin_hdrs = HeaderMap::new();
        admin_hdrs.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer admin-secret"),
        );
        let admin_lease = authorize_admin_headers(&remote_with_keys, &admin_hdrs)
            .map_err(|resp| format!("unexpected admin header auth failure: {}", resp.status()))?;
        assert!(admin_lease.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn validate_admin_paths_requires_allowed_roots_on_non_loopback()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let sample_path = tmp.path().join("model.gguf");
        let sample_str = sample_path.to_string_lossy().into_owned();

        let loopback_empty = build_security_test_state(false, Vec::new(), Vec::new())?;
        assert!(validate_admin_paths(&loopback_empty, &[sample_str.as_str()]).is_ok());

        let remote_empty = build_security_test_state(true, Vec::new(), Vec::new())?;
        let blocked = validate_admin_paths(&remote_empty, &[sample_str.as_str()])
            .err()
            .ok_or("expected 403 when studio_allowed_roots is empty on non-loopback")?;
        assert_error_response(
            blocked,
            StatusCode::FORBIDDEN,
            "studio_allowed_roots_required_on_non_loopback",
        )
        .await?;

        let remote_blank =
            build_security_test_state(true, vec!["   ".to_owned()], Vec::new())?;
        let blocked_blank = validate_admin_paths(&remote_blank, &[sample_str.as_str()])
            .err()
            .ok_or("expected 403 when studio_allowed_roots only contains whitespace")?;
        assert_error_response(
            blocked_blank,
            StatusCode::FORBIDDEN,
            "studio_allowed_roots_required_on_non_loopback",
        )
        .await?;

        let remote_configured = build_security_test_state(
            true,
            vec![tmp.path().to_string_lossy().into_owned()],
            Vec::new(),
        )?;
        assert!(validate_admin_paths(&remote_configured, &[sample_str.as_str()]).is_ok());
        Ok(())
    }
}
