use std::path::Path;

use prism_protocol::{HardwareConfig, PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION, ReconcileModelState};
use prism_server::adapter::http::dashboard::build_dashboard_snapshot;
use prism_server::app::studio::hal_device_summary;
use prism_server::domain::{DashboardSnapshot, HalDeviceSummaryDto};
use serde::Serialize;

use crate::DesktopError;
use crate::http_ipc::DesktopGateway;
use crate::studio_config::{
    ConnectionMode, HardwarePreferences, ThemePreference, sanitize_remote_host_label,
};
use crate::tcp_bridge::{LocalHttpBridge, LocalHttpBridgeStatus};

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

/// Sanitized desktop diagnostic snapshot (versions, HAL device, hardware budget, model states, telemetry).
#[derive(Debug, Clone, Serialize)]
pub struct DesktopDiagnosticsSnapshot {
    pub engine_version: String,
    pub format_version: u32,
    pub desktop_version: String,
    pub device: HalDeviceSummaryDto,
    pub hardware: HardwareConfig,
    pub preferences: SanitizedDesktopPreferences,
    pub local_http_bridge: LocalHttpBridgeStatus,
    pub models: Vec<ReconcileModelState>,
    pub dashboard: DashboardSnapshot,
}

/// Builds a secret-free, conversation-free diagnostic snapshot from the live desktop runtime.
#[must_use]
pub fn build_diagnostics_snapshot(
    gateway: &DesktopGateway,
    bridge: &LocalHttpBridge,
) -> DesktopDiagnosticsSnapshot {
    let app_state = gateway.app_state();
    let prefs = gateway.preferences();
    let remote_base_url_host = prefs
        .remote_base_url
        .as_deref()
        .and_then(sanitize_remote_host_label);

    let sanitized_prefs = SanitizedDesktopPreferences {
        connection_mode: prefs.connection_mode,
        remote_base_url_configured: prefs.remote_base_url.is_some(),
        remote_base_url_host,
        remote_api_key_configured: gateway.has_remote_api_key(),
        local_http_listen: prefs.local_http_listen,
        auto_start_http: prefs.auto_start_http,
        theme: prefs.theme,
        recent_scan_dirs_count: prefs.recent_scan_dirs.len(),
        hardware: prefs.hardware,
        hardware_restart_required: gateway.is_hardware_restart_required(),
    };

    let device = hal_device_summary(app_state.pool.device().info());
    let hardware = app_state.pool.hardware().clone();
    let models = app_state.pool.list_states();
    let dashboard = build_dashboard_snapshot(app_state);

    DesktopDiagnosticsSnapshot {
        engine_version: PRISM_ENGINE_VERSION.to_owned(),
        format_version: PRISM_FORMAT_VERSION,
        desktop_version: env!("CARGO_PKG_VERSION").to_owned(),
        device,
        hardware,
        preferences: sanitized_prefs,
        local_http_bridge: bridge.status(),
        models,
        dashboard,
    }
}

/// Serializes the sanitized diagnostics snapshot into pretty-printed JSON.
pub fn build_diagnostics_json(
    gateway: &DesktopGateway,
    bridge: &LocalHttpBridge,
) -> Result<String, DesktopError> {
    let snapshot = build_diagnostics_snapshot(gateway, bridge);
    Ok(serde_json::to_string_pretty(&snapshot)?)
}

/// Writes the sanitized diagnostics JSON snapshot to a user-selected file path.
pub fn export_diagnostics_to_path(
    gateway: &DesktopGateway,
    bridge: &LocalHttpBridge,
    path: &Path,
) -> Result<String, DesktopError> {
    let json = build_diagnostics_json(gateway, bridge)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, format!("{json}\n"))?;
    Ok(json)
}
