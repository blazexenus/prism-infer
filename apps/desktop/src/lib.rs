#![forbid(unsafe_code)]
//! `prism-desktop`: Tauri 2 desktop shell supervising a standalone `prism serve` sidecar.
//!
//! Strictly zero-database and zero chat history persistence: stores only minimal
//! UI/connection preferences in OS `app_config_dir/studio.toml` and mints ephemeral
//! 256-bit CSPRNG session/bridge tokens strictly in memory.

#[cfg(feature = "desktop-shell")]
pub mod commands;
pub mod config_store;
pub mod diagnostics;
pub mod remote_proxy;
pub mod sidecar;
pub mod studio_config;
pub mod tcp_bridge;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use prism_protocol::{PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config_store::DesktopConfigStore;
use crate::remote_proxy::RemoteDaemonProxy;
use crate::sidecar::{
    SidecarConnectionInfo, SidecarLaunchOptions, SidecarStatusSnapshot, SidecarSupervisor,
};
use crate::studio_config::{ConnectionMode, DesktopPreferences};
use crate::tcp_bridge::{LocalHttpBridge, LocalHttpBridgeStatus, is_non_loopback_listen_addr};

const CONNECTION_WAIT_TIMEOUT_SECS: u64 = 15;

/// Desktop runtime error type with machine-readable error codes for IPC frames.
#[derive(Debug, Error)]
pub enum DesktopError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("sidecar supervisor error: {0}")]
    Sidecar(String),
    #[error("local http bridge error: {0}")]
    TcpBridge(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl DesktopError {
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config_error",
            Self::InvalidInput(_) => "invalid_input",
            Self::Sidecar(_) => "sidecar_error",
            Self::TcpBridge(_) => "tcp_bridge_error",
            Self::Io(_) => "io_error",
            Self::Json(_) => "json_error",
        }
    }
}

/// Snapshot of desktop runtime state returned by `prism_desktop_state` and `prism_set_connection_mode`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesktopRuntimeState {
    pub connection_mode: ConnectionMode,
    pub local_http_bridge: LocalHttpBridgeStatus,
    pub preferences: DesktopPreferences,
    pub remote_api_key_configured: bool,
    pub hardware_restart_required: bool,
    pub engine_version: String,
    pub format_version: u32,
}

/// Shared desktop runtime supervising the standalone `prism serve` sidecar,
/// optional OpenAI/Anthropic TCP bridge, and `RemoteDaemon` loopback proxy.
pub struct DesktopRuntime {
    pub config_store: Arc<DesktopConfigStore>,
    pub sidecar: Arc<SidecarSupervisor>,
    pub bridge: Arc<LocalHttpBridge>,
    pub remote_proxy: Arc<RemoteDaemonProxy>,
}

impl DesktopRuntime {
    /// Initializes desktop configuration store, sidecar supervisor, bridge, and remote proxy.
    pub fn initialize(config_path: PathBuf) -> Result<Self, DesktopError> {
        Self::initialize_with_resource_dir(config_path, None)
    }

    /// Initializes the desktop runtime with an optional Tauri `resource_dir` for sidecar and HAL lookup.
    pub fn initialize_with_resource_dir(
        config_path: PathBuf,
        resource_dir: Option<PathBuf>,
    ) -> Result<Self, DesktopError> {
        let launch_options = SidecarLaunchOptions {
            resource_dir,
            ..SidecarLaunchOptions::default()
        };
        Self::initialize_with_options(config_path, launch_options)
    }

    /// Initializes the desktop runtime with explicit [`SidecarLaunchOptions`] (for tests and custom wiring).
    pub fn initialize_with_options(
        config_path: PathBuf,
        launch_options: SidecarLaunchOptions,
    ) -> Result<Self, DesktopError> {
        let config_store = DesktopConfigStore::load(config_path)?;
        let sidecar = SidecarSupervisor::new(Arc::clone(&config_store), launch_options)?;
        let bridge = Arc::new(LocalHttpBridge::new()?);
        bridge.attach_upstream_watch(sidecar.subscribe_upstream());
        let remote_proxy = Arc::new(RemoteDaemonProxy::new(
            Arc::clone(&config_store),
            sidecar.session_token(),
        )?);
        Ok(Self {
            config_store,
            sidecar,
            bridge,
            remote_proxy,
        })
    }

    /// Starts the supervised `prism serve` sidecar (and optional `auto_start_http` bridge / remote proxy).
    pub async fn start(&self) -> Result<SidecarStatusSnapshot, DesktopError> {
        self.bridge
            .attach_upstream_watch(self.sidecar.subscribe_upstream());

        let prefs = self.config_store.preferences();
        if prefs.auto_start_http && is_non_loopback_listen_addr(&prefs.local_http_listen) {
            let _ = self.sidecar.set_external_bridge_enabled(true)?;
        }

        let sidecar_res = self.sidecar.start().await;
        self.remote_proxy
            .update_session_token(self.sidecar.session_token());

        if prefs.connection_mode == ConnectionMode::RemoteDaemon
            && let Err(err) = self.remote_proxy.ensure_started().await
        {
            tracing::warn!(error = %err, "failed to start loopback remote proxy during startup");
        }

        if prefs.auto_start_http
            && let Err(err) = self.bridge.start(&prefs.local_http_listen).await
        {
            tracing::warn!(listen = %prefs.local_http_listen, error = %err, "auto_start_http failed");
        }

        sidecar_res
    }

    /// Smoothly restarts the sidecar process with the latest persisted `[hardware]` configuration,
    /// clearing `hardware_restart_required` once healthy.
    pub async fn restart_sidecar(&self) -> Result<SidecarStatusSnapshot, DesktopError> {
        let status = self.sidecar.restart().await?;
        self.remote_proxy
            .update_session_token(self.sidecar.session_token());
        self.bridge.set_upstream(self.sidecar.current_upstream());
        Ok(status)
    }

    /// Switches `connection_mode` and ensures the local loopback remote proxy is running when needed.
    pub async fn set_connection_mode(
        &self,
        mode: ConnectionMode,
        remote_base_url: Option<String>,
        remote_api_key: Option<String>,
    ) -> Result<DesktopRuntimeState, DesktopError> {
        self.config_store
            .set_connection_mode(mode, remote_base_url, remote_api_key)?;
        if mode == ConnectionMode::RemoteDaemon {
            self.remote_proxy
                .update_session_token(self.sidecar.session_token());
            let _ = self.remote_proxy.ensure_started().await?;
        }
        Ok(self.runtime_state())
    }

    /// Toggles the optional OpenAI/Anthropic HTTP bridge, generating a 256-bit external Bearer key
    /// and injecting it into the sidecar whenever bound to a non-loopback address.
    pub async fn toggle_local_http(
        &self,
        enable: bool,
        listen_addr: Option<String>,
    ) -> Result<LocalHttpBridgeStatus, DesktopError> {
        if !enable {
            let status = self.bridge.stop().await;
            let _ = self.sidecar.set_external_bridge_enabled(false);
            self.bridge.set_upstream(self.sidecar.current_upstream());
            return Ok(status);
        }

        let effective_listen = match listen_addr
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(addr) => {
                self.config_store.set_local_http_listen(addr.to_owned())?;
                addr.to_owned()
            }
            None => self.config_store.preferences().local_http_listen,
        };

        let non_loopback = is_non_loopback_listen_addr(&effective_listen);
        if non_loopback {
            let had_key = self.sidecar.external_bridge_bearer_key().is_some();
            let _ = self.sidecar.set_external_bridge_enabled(true)?;
            if !had_key || self.sidecar.current_upstream().is_none() {
                let _ = self.sidecar.restart_for_bridge_key().await?;
                self.remote_proxy
                    .update_session_token(self.sidecar.session_token());
            }
        } else {
            let _ = self.sidecar.set_external_bridge_enabled(false);
        }

        self.bridge.set_upstream(self.sidecar.current_upstream());
        self.bridge.start(&effective_listen).await
    }

    /// Returns the sidecar connection info (waiting briefly if still starting up).
    pub async fn get_sidecar_connection(&self) -> Result<SidecarConnectionInfo, DesktopError> {
        let prefs = self.config_store.preferences();
        let remote_proxy_base_url = if prefs.connection_mode == ConnectionMode::RemoteDaemon {
            self.remote_proxy
                .update_session_token(self.sidecar.session_token());
            Some(self.remote_proxy.ensure_started().await?)
        } else {
            None
        };
        Ok(self
            .sidecar
            .wait_and_get_connection(
                prefs.connection_mode,
                remote_proxy_base_url,
                Duration::from_secs(CONNECTION_WAIT_TIMEOUT_SECS),
            )
            .await)
    }

    /// Gracefully shuts down the HTTP bridge, remote proxy, and supervised sidecar process.
    pub async fn shutdown(&self) {
        let _ = self.bridge.stop().await;
        self.remote_proxy.stop().await;
        let _ = self.sidecar.stop().await;
    }

    /// Returns the current runtime state snapshot for the frontend shell.
    #[must_use]
    pub fn runtime_state(&self) -> DesktopRuntimeState {
        let prefs = self.config_store.preferences();
        DesktopRuntimeState {
            connection_mode: prefs.connection_mode,
            local_http_bridge: self.bridge.status(),
            preferences: prefs,
            remote_api_key_configured: self.config_store.has_remote_api_key(),
            hardware_restart_required: self.config_store.is_hardware_restart_required(),
            engine_version: PRISM_ENGINE_VERSION.to_owned(),
            format_version: PRISM_FORMAT_VERSION,
        }
    }
}
