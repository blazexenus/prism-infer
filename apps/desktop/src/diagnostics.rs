use std::path::Path;
use std::time::Duration;

use prism_protocol::{PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION};
use serde::Serialize;

use crate::DesktopError;
use crate::DesktopRuntime;
use crate::config_store::{DesktopConfigStore, ensure_rustls_provider};
use crate::sidecar::{SidecarStateKind, SidecarStatusSnapshot};
use crate::studio_config::{
    ConnectionMode, HardwarePreferences, ThemePreference, sanitize_remote_host_label,
};
use crate::tcp_bridge::{LocalHttpBridge, LocalHttpBridgeStatus};

const DIAGNOSTICS_PROBE_TIMEOUT_SECS: u64 = 2;

/// Redacted desktop preferences summary included in exported diagnostics (zero secrets, zero prompts).
#[derive(Debug, Clone, Serialize)]
pub struct SanitizedDesktopPreferences {
    pub connection_mode: ConnectionMode,
    pub remote_base_url_configured: bool,
    pub remote_base_url_host: Option<String>,
    pub remote_api_key_configured: bool,
    pub local_http_listen: String,
    pub auto_start_http: bool,
    pub theme: ThemePreference,
    pub recent_scan_dirs_count: usize,
    pub hardware: HardwarePreferences,
    pub hardware_restart_required: bool,
}

/// Redacted sidecar status summary included in exported diagnostics (zero tokens/keys).
#[derive(Debug, Clone, Serialize)]
pub struct SanitizedSidecarStatus {
    pub status: SidecarStateKind,
    pub pid: Option<u32>,
    pub base_url: Option<String>,
    pub uds_path: Option<String>,
    pub restart_count: u64,
    pub last_exit_code: Option<i32>,
    pub last_exit_reason: Option<String>,
    pub stderr_tail: Vec<String>,
    pub external_bridge_bearer_key_configured: bool,
}

impl From<SidecarStatusSnapshot> for SanitizedSidecarStatus {
    fn from(snap: SidecarStatusSnapshot) -> Self {
        Self {
            status: snap.status,
            pid: snap.pid,
            base_url: snap.base_url,
            uds_path: snap.uds_path,
            restart_count: snap.restart_count,
            last_exit_code: snap.last_exit_code,
            last_exit_reason: snap.last_exit_reason,
            stderr_tail: snap.stderr_tail,
            external_bridge_bearer_key_configured: snap.external_bridge_bearer_key.is_some(),
        }
    }
}

/// Sanitized desktop diagnostic snapshot (versions, sidecar status, preferences, live runtime/dashboard).
#[derive(Debug, Clone, Serialize)]
pub struct DesktopDiagnosticsSnapshot {
    pub engine_version: String,
    pub format_version: u32,
    pub desktop_version: String,
    pub preferences: SanitizedDesktopPreferences,
    pub local_http_bridge: LocalHttpBridgeStatus,
    pub sidecar: SanitizedSidecarStatus,
    pub runtime_overview: Option<serde_json::Value>,
    pub dashboard: Option<serde_json::Value>,
}

fn build_sanitized_preferences(config_store: &DesktopConfigStore) -> SanitizedDesktopPreferences {
    let prefs = config_store.preferences();
    let remote_base_url_host = prefs
        .remote_base_url
        .as_deref()
        .and_then(sanitize_remote_host_label);

    SanitizedDesktopPreferences {
        connection_mode: prefs.connection_mode,
        remote_base_url_configured: prefs.remote_base_url.is_some(),
        remote_base_url_host,
        remote_api_key_configured: config_store.has_remote_api_key(),
        local_http_listen: prefs.local_http_listen,
        auto_start_http: prefs.auto_start_http,
        theme: prefs.theme,
        recent_scan_dirs_count: prefs.recent_scan_dirs.len(),
        hardware: prefs.hardware,
        hardware_restart_required: config_store.is_hardware_restart_required(),
    }
}

async fn query_sidecar_json(
    client: &reqwest::Client,
    base_url: &str,
    token: &str,
    path: &str,
) -> Option<serde_json::Value> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let resp = client.get(&url).bearer_auth(token).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<serde_json::Value>().await.ok()
}

/// Builds a secret-free, conversation-free diagnostic snapshot from the live desktop runtime,
/// enriching with live sidecar `/admin/v1/studio/runtime` and `/dashboard/api/snapshot` when reachable.
pub async fn build_diagnostics_snapshot(runtime: &DesktopRuntime) -> DesktopDiagnosticsSnapshot {
    let sidecar_snap = runtime.sidecar.status_snapshot();
    let (runtime_overview, dashboard) = if sidecar_snap.status == SidecarStateKind::Running
        && let Some(ref base_url) = sidecar_snap.base_url
    {
        ensure_rustls_provider();
        if let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_secs(DIAGNOSTICS_PROBE_TIMEOUT_SECS))
            .build()
        {
            let token = runtime.sidecar.session_token();
            let (rt, dash) = tokio::join!(
                query_sidecar_json(&client, base_url, &token, "/admin/v1/studio/runtime"),
                query_sidecar_json(&client, base_url, &token, "/dashboard/api/snapshot"),
            );
            (rt, dash)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    DesktopDiagnosticsSnapshot {
        engine_version: PRISM_ENGINE_VERSION.to_owned(),
        format_version: PRISM_FORMAT_VERSION,
        desktop_version: env!("CARGO_PKG_VERSION").to_owned(),
        preferences: build_sanitized_preferences(&runtime.config_store),
        local_http_bridge: runtime.bridge.status(),
        sidecar: SanitizedSidecarStatus::from(sidecar_snap),
        runtime_overview,
        dashboard,
    }
}

/// Builds a synchronous secret-free diagnostic snapshot without probing the live sidecar over HTTP.
#[must_use]
pub fn build_offline_diagnostics_snapshot(
    config_store: &DesktopConfigStore,
    bridge: &LocalHttpBridge,
    sidecar: SidecarStatusSnapshot,
) -> DesktopDiagnosticsSnapshot {
    DesktopDiagnosticsSnapshot {
        engine_version: PRISM_ENGINE_VERSION.to_owned(),
        format_version: PRISM_FORMAT_VERSION,
        desktop_version: env!("CARGO_PKG_VERSION").to_owned(),
        preferences: build_sanitized_preferences(config_store),
        local_http_bridge: bridge.status(),
        sidecar: SanitizedSidecarStatus::from(sidecar),
        runtime_overview: None,
        dashboard: None,
    }
}

/// Serializes the sanitized diagnostics snapshot into pretty-printed JSON.
pub async fn build_diagnostics_json(runtime: &DesktopRuntime) -> Result<String, DesktopError> {
    let snapshot = build_diagnostics_snapshot(runtime).await;
    Ok(serde_json::to_string_pretty(&snapshot)?)
}

/// Writes the sanitized diagnostics JSON snapshot to a user-selected file path.
pub async fn export_diagnostics_to_path(
    runtime: &DesktopRuntime,
    path: &Path,
) -> Result<String, DesktopError> {
    let json = build_diagnostics_json(runtime).await?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, format!("{json}\n"))?;
    Ok(json)
}
