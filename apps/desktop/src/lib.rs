#![forbid(unsafe_code)]
//! `prism-desktop`: zero-port Tauri 2 desktop runtime for `prism-infer`.
//!
//! Strictly zero-database and zero chat history persistence: stores only minimal
//! UI/connection preferences in OS `app_config_dir/studio.toml`.

#[cfg(feature = "desktop-shell")]
pub mod commands;
pub mod diagnostics;
pub mod http_ipc;
pub mod studio_config;
pub mod tcp_bridge;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use prism_engine::facade::InProcessEngine;
use prism_protocol::{PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION};
use prism_server::adapter::http::AppState;
use prism_server::infra::enterprise::EnterpriseRuntime;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::http_ipc::DesktopGateway;
use crate::studio_config::{ConnectionMode, DesktopPreferences, load_preferences};
use crate::tcp_bridge::{LocalHttpBridge, LocalHttpBridgeStatus};

const DEFAULT_MAX_CONCURRENCY: usize = 8;
const DEFAULT_MAX_WAITING_REQUESTS: usize = 64;
const DEFAULT_QUEUE_TIMEOUT_MS: u64 = 30_000;

/// Desktop runtime error type with machine-readable error codes for IPC frames.
#[derive(Debug, Error)]
pub enum DesktopError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("http ipc error ({code}): {message}")]
    HttpIpc {
        code: &'static str,
        message: String,
    },
    #[error("local http bridge error: {0}")]
    TcpBridge(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("engine error: {0}")]
    Engine(#[from] prism_engine::error::InferError),
}

impl DesktopError {
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config_error",
            Self::InvalidInput(_) => "invalid_input",
            Self::HttpIpc { code, .. } => code,
            Self::TcpBridge(_) => "tcp_bridge_error",
            Self::Io(_) => "io_error",
            Self::Json(_) => "json_error",
            Self::Engine(_) => "engine_error",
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

struct SupervisorGuard(Mutex<Option<tokio::task::AbortHandle>>);

impl SupervisorGuard {
    fn new(handle: Option<tokio::task::AbortHandle>) -> Self {
        Self(Mutex::new(handle))
    }

    fn set_if_empty(&self, spawn_fn: impl FnOnce() -> Option<tokio::task::AbortHandle>) {
        let mut guard = match self.0.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_none() {
            *guard = spawn_fn();
        }
    }

    fn abort(&self) {
        let handle = match self.0.lock() {
            Ok(mut g) => g.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(h) = handle {
            h.abort();
        }
    }
}

impl Drop for SupervisorGuard {
    fn drop(&mut self) {
        self.abort();
    }
}

fn read_prism_hal_dir_env() -> Option<PathBuf> {
    std::env::vars_os()
        .find_map(|(k, v)| (k == "PRISM_HAL_DIR" && !v.is_empty()).then(|| PathBuf::from(v)))
}

fn current_exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

fn spawn_supervisor_task(app_state: AppState) -> Option<tokio::task::AbortHandle> {
    let handle = tokio::runtime::Handle::try_current().ok()?;
    let join = handle.spawn(async move {
        let mut idle = tokio::time::interval(std::time::Duration::from_secs(1));
        idle.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(5));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            tokio::select! {
                _ = idle.tick() => {
                    app_state.pool.unload_idle_at(std::time::Instant::now());
                    continue;
                }
                _ = ticker.tick() => {}
            }
            app_state.health_guard.refresh(app_state.pool.device(), false);
            let _healed = app_state.shm_supervisor.check_and_heal();
            let _yield_decision = app_state.pool.poll_memory_pressure_and_yield();
            let budget = app_state
                .pool
                .granule_pool()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .stats();
            if budget.max_total_granules > 0 {
                app_state.dispatcher.evaluate_pool_pressure(
                    &budget,
                    app_state.pool.arbitrator().available_pinned_bytes(),
                );
            }
        }
    });
    Some(join.abort_handle())
}

/// Shared in-process desktop runtime owning the zero-port HTTP-over-IPC gateway and optional TCP bridge.
pub struct DesktopRuntime {
    pub gateway: Arc<DesktopGateway>,
    pub bridge: Arc<LocalHttpBridge>,
    supervisor: SupervisorGuard,
}

impl DesktopRuntime {
    /// Initializes the in-process HAL device, `ModelPool`, `AppState`, `DesktopGateway`, and `LocalHttpBridge`.
    pub fn initialize(config_path: PathBuf) -> Result<Self, DesktopError> {
        Self::initialize_with_resource_dir(config_path, None)
    }

    /// Initializes the in-process HAL device and desktop runtime, probing an optional Tauri
    /// `resource_dir` (and `resource_dir/hal`) for bundled HAL plugins.
    pub fn initialize_with_resource_dir(
        config_path: PathBuf,
        resource_dir: Option<PathBuf>,
    ) -> Result<Self, DesktopError> {
        let prefs = load_preferences(&config_path)?;
        let exe_dir = current_exe_dir();
        let env_hal_dir = read_prism_hal_dir_env();
        let hw_cfg = prefs.hardware.to_hardware_config_with_resource_discovery(
            exe_dir.as_deref(),
            resource_dir.as_deref(),
            env_hal_dir.as_deref(),
        );
        let engine = InProcessEngine::initialize(hw_cfg)?;
        let pool = engine.pool();
        let enterprise = EnterpriseRuntime::disabled_or_default(DEFAULT_MAX_CONCURRENCY);
        let app_state = AppState::with_enterprise(
            pool,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_MAX_WAITING_REQUESTS,
            DEFAULT_QUEUE_TIMEOUT_MS,
            enterprise,
        );
        Self::from_app_state(app_state, config_path)
    }

    /// Wraps an existing [`AppState`] into a [`DesktopRuntime`] (primarily for tests and custom wiring).
    pub fn from_app_state(app_state: AppState, config_path: PathBuf) -> Result<Self, DesktopError> {
        let supervisor = SupervisorGuard::new(spawn_supervisor_task(app_state.clone()));
        let gateway = Arc::new(DesktopGateway::new(app_state.clone(), config_path)?);
        let bridge = Arc::new(LocalHttpBridge::new(app_state));
        Ok(Self {
            gateway,
            bridge,
            supervisor,
        })
    }

    /// Spawns the background idle-unload and health/memory-pressure supervisor if not already active
    /// and a Tokio runtime handle is available in the current context.
    pub fn ensure_supervisor_started(&self) {
        self.supervisor
            .set_if_empty(|| spawn_supervisor_task(self.gateway.app_state().clone()));
    }

    /// Aborts the background supervisor task immediately during shutdown.
    pub fn shutdown(&self) {
        self.supervisor.abort();
    }

    /// Returns the current runtime state snapshot for the frontend shell.
    #[must_use]
    pub fn runtime_state(&self) -> DesktopRuntimeState {
        let prefs = self.gateway.preferences();
        DesktopRuntimeState {
            connection_mode: prefs.connection_mode,
            local_http_bridge: self.bridge.status(),
            preferences: prefs,
            remote_api_key_configured: self.gateway.has_remote_api_key(),
            hardware_restart_required: self.gateway.is_hardware_restart_required(),
            engine_version: PRISM_ENGINE_VERSION.to_owned(),
            format_version: PRISM_FORMAT_VERSION,
        }
    }
}
