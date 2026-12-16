//! Headless B&W fallback `/dashboard` status view, optional `embed-web-ui` SPA serving,
//! and `/dashboard/api/snapshot` JSON endpoint.

use axum::Json;
use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
#[cfg(feature = "embed-web-ui")]
use axum::http::header;
use axum::response::{Html, IntoResponse, Redirect, Response};
use prism_engine::scheduler::telemetry::global_telemetry;
use prism_protocol::{PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION};

use crate::adapter::http::AppState;
use crate::domain::{DashboardSnapshot, MemoryTierSnapshot};

const GIB_BYTES: u64 = 1024 * 1024 * 1024;

const HEADLESS_DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>prism-infer · Telemetry Dashboard</title>
  <style>
    :root { color-scheme: light dark; }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 32px 24px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      background: #ffffff;
      color: #000000;
      line-height: 1.5;
    }
    main { max-width: 720px; margin: 0 auto; border: 1px solid #000000; padding: 20px; }
    h1 { font-size: 16px; margin: 0 0 8px 0; font-weight: 600; }
    p { margin: 8px 0; font-size: 13px; color: #171717; }
    a { color: #000000; }
    pre {
      margin: 16px 0 0 0;
      padding: 12px;
      border: 1px solid #e5e5e5;
      background: #f5f5f5;
      font-size: 12px;
      overflow-x: auto;
    }
  </style>
</head>
<body>
  <main>
    <h1>prism-infer · Telemetry Dashboard (Headless)</h1>
    <p>Web UI bundle is not embedded in this binary (build with <code>--features embed-web-ui</code> to serve the Studio console).</p>
    <p>Live JSON telemetry: <a href="/dashboard/api/snapshot">/dashboard/api/snapshot</a></p>
    <pre id="snapshot">Loading /dashboard/api/snapshot...</pre>
  </main>
  <script>
    fetch('/dashboard/api/snapshot')
      .then(function (r) { return r.json(); })
      .then(function (d) { document.getElementById('snapshot').textContent = JSON.stringify(d, null, 2); })
      .catch(function (e) { document.getElementById('snapshot').textContent = String(e); });
  </script>
</body>
</html>
"#;

#[cfg(feature = "embed-web-ui")]
#[derive(rust_embed::RustEmbed)]
#[folder = "../../apps/web/dist"]
struct WebUiAssets;

/// Builds the live structured telemetry snapshot from engine & server single sources of truth.
#[must_use]
pub fn build_dashboard_snapshot(state: &AppState) -> DashboardSnapshot {
    state.health_guard.refresh(state.pool.device(), false);
    let devices = state.health_guard.snapshot();
    let vram_used_bytes: u64 = devices.iter().map(|d| d.vram_used_bytes).sum();
    let vram_total_bytes: u64 = devices.iter().map(|d| d.vram_total_bytes).sum();
    let hw = state.pool.hardware();
    let tiers = MemoryTierSnapshot {
        vram_used_bytes,
        vram_total_bytes,
        ram_radix_usage_ratio: state.pool.radix().usage_ratio(),
        ram_l2_budget_bytes: hw.effective_l2_kv_pinned_gb().saturating_mul(GIB_BYTES),
        nvme_l3_used_bytes: state.pool.radix().l3_disk_used_bytes(),
        nvme_l3_budget_bytes: hw.radix_l3_max_gb.saturating_mul(GIB_BYTES),
    };
    DashboardSnapshot {
        engine_version: PRISM_ENGINE_VERSION,
        format_version: PRISM_FORMAT_VERSION,
        uptime_secs: state.enterprise.started_at.elapsed().as_secs(),
        tiers,
        telemetry: global_telemetry().snapshot().structured_summary(),
        vegas: state.enterprise.vegas.snapshot(),
        exact_cache: state.enterprise.exact_cache.snapshot(),
        spillover: state.enterprise.spillover.snapshot(),
        concurrency: state.request_tracker.snapshot(state),
        models: state.pool.list_states(),
    }
}

pub(crate) fn normalize_dashboard_asset_path(rel_path: &str) -> &str {
    let trimmed = rel_path.trim_start_matches('/');
    if trimmed.is_empty() {
        return "index.html";
    }
    if trimmed.starts_with("assets/") {
        return trimmed;
    }
    if let Some(idx) = trimmed.find("/assets/") {
        return &trimmed[idx + 1..];
    }
    trimmed
}

pub(crate) fn is_static_asset_path(lookup: &str) -> bool {
    if lookup.starts_with("assets/") {
        return true;
    }
    let Some(ext) = std::path::Path::new(lookup)
        .extension()
        .and_then(|e| e.to_str())
    else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "js" | "mjs"
            | "cjs"
            | "css"
            | "map"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "svg"
            | "ico"
            | "woff"
            | "woff2"
            | "ttf"
            | "otf"
            | "eot"
            | "wasm"
            | "json"
            | "txt"
            | "xml"
            | "webmanifest"
    )
}

#[cfg(feature = "embed-web-ui")]
fn serve_embedded_asset(rel_path: &str) -> Response {
    let lookup = normalize_dashboard_asset_path(rel_path);
    if let Some(file) = WebUiAssets::get(lookup) {
        let mime = mime_guess::from_path(lookup).first_or_octet_stream();
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, mime.as_ref().to_owned())],
            file.data.into_owned(),
        )
            .into_response();
    }
    if is_static_asset_path(lookup) {
        return StatusCode::NOT_FOUND.into_response();
    }
    if let Some(index) = WebUiAssets::get("index.html") {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            index.data.into_owned(),
        )
            .into_response();
    }
    Html(HEADLESS_DASHBOARD_HTML).into_response()
}

pub async fn handle_root_redirect() -> Redirect {
    Redirect::temporary("/dashboard")
}

pub async fn handle_dashboard_html() -> Response {
    #[cfg(feature = "embed-web-ui")]
    {
        serve_embedded_asset("index.html")
    }
    #[cfg(not(feature = "embed-web-ui"))]
    {
        Html(HEADLESS_DASHBOARD_HTML).into_response()
    }
}

pub async fn handle_dashboard_asset(path: &str) -> Response {
    #[cfg(feature = "embed-web-ui")]
    {
        serve_embedded_asset(path)
    }
    #[cfg(not(feature = "embed-web-ui"))]
    {
        let lookup = normalize_dashboard_asset_path(path);
        if is_static_asset_path(lookup) {
            return StatusCode::NOT_FOUND.into_response();
        }
        Html(HEADLESS_DASHBOARD_HTML).into_response()
    }
}

pub async fn handle_dashboard_asset_route(AxumPath(path): AxumPath<String>) -> Response {
    handle_dashboard_asset(&path).await
}

pub async fn handle_root_asset_route(AxumPath(path): AxumPath<String>) -> Response {
    handle_root_asset(&path).await
}

pub async fn handle_root_asset(path: &str) -> Response {
    #[cfg(feature = "embed-web-ui")]
    {
        let trimmed = path.trim_start_matches('/');
        let lookup = format!("assets/{trimmed}");
        if let Some(file) = WebUiAssets::get(&lookup) {
            let mime = mime_guess::from_path(&lookup).first_or_octet_stream();
            return (
                StatusCode::OK,
                [(header::CONTENT_TYPE, mime.as_ref().to_owned())],
                file.data.into_owned(),
            )
                .into_response();
        }
        StatusCode::NOT_FOUND.into_response()
    }
    #[cfg(not(feature = "embed-web-ui"))]
    {
        let _ = path;
        axum::http::StatusCode::NOT_FOUND.into_response()
    }
}

#[utoipa::path(
    get,
    path = "/dashboard/api/snapshot",
    tag = "telemetry",
    security(("bearer_auth" = [])),
    responses(
        (status = 200, description = "Live engine & enterprise telemetry snapshot", body = DashboardSnapshot)
    )
)]
pub async fn handle_dashboard_snapshot(State(state): State<AppState>) -> Json<DashboardSnapshot> {
    Json(build_dashboard_snapshot(&state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_dashboard_html_is_monochrome_and_self_contained() {
        assert!(HEADLESS_DASHBOARD_HTML.contains("prism-infer"));
        assert!(HEADLESS_DASHBOARD_HTML.contains("Telemetry Dashboard"));
        assert!(HEADLESS_DASHBOARD_HTML.contains("/dashboard/api/snapshot"));
        assert!(!HEADLESS_DASHBOARD_HTML.contains("https://"));
    }

    #[tokio::test]
    async fn nested_assets_normalize_and_missing_static_files_return_404() {
        assert_eq!(
            normalize_dashboard_asset_path("nested/route/assets/index-123.js"),
            "assets/index-123.js"
        );
        assert_eq!(
            normalize_dashboard_asset_path("/assets/style.css"),
            "assets/style.css"
        );
        assert!(is_static_asset_path("assets/index-123.js"));
        assert!(is_static_asset_path("favicon.ico"));
        assert!(!is_static_asset_path("models/qwen3.5-4b"));

        let missing_js = handle_dashboard_asset("nested/route/assets/missing-chunk.js").await;
        assert_eq!(missing_js.status(), StatusCode::NOT_FOUND);

        let spa_route = handle_dashboard_asset("models/qwen3.5-4b").await;
        assert_eq!(spa_route.status(), StatusCode::OK);
    }
}
