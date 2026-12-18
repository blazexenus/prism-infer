mod discovery;
mod spawn;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, watch};

use crate::DesktopError;
use crate::config_store::{DesktopConfigStore, ensure_rustls_provider};
use crate::studio_config::ConnectionMode;

use self::discovery::{current_exe_dir, read_non_empty_env_path, remove_uds_if_present};
use self::spawn::{ActiveSidecar, read_stderr_tail};

pub use self::discovery::{resolve_sidecar_bin, sidecar_binary_filename};

const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 15;
const HEALTH_POLL_INTERVAL_MS: u64 = 50;
const HEALTH_HTTP_TIMEOUT_MS: u64 = 1_500;
const MONITOR_INTERVAL_MS: u64 = 300;
const MONITOR_HEALTH_EVERY_TICKS: u32 = 6;
#[cfg(unix)]
const GRACEFUL_STOP_TIMEOUT_SECS: u64 = 3;
const STDERR_TAIL_MAX_LINES: usize = 64;
const STDERR_LINE_MAX_CHARS: usize = 1024;
const STDERR_DRAIN_WAIT_MS: u64 = 250;

const TAURI_WEBVIEW_ORIGINS: [&str; 3] = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];
const LOOPBACK_DEV_HOSTS: [&str; 2] = ["localhost", "127.0.0.1"];
const LOOPBACK_DEV_PORTS: [u16; 3] = [5173, 5174, 4173];

fn default_sidecar_cors_origins() -> Vec<String> {
    let mut origins: Vec<String> = TAURI_WEBVIEW_ORIGINS
        .iter()
        .map(|origin| (*origin).to_owned())
        .collect();
    if cfg!(debug_assertions) {
        for port in LOOPBACK_DEV_PORTS {
            for host in LOOPBACK_DEV_HOSTS {
                origins.push(format!("http://{host}:{port}"));
            }
        }
    }
    origins
}

/// Lifecycle state of the managed `prism serve` sidecar child process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarStateKind {
    Starting,
    Running,
    Crashed,
    #[default]
    Stopped,
}

/// Sanitized sidecar health & process status returned by `prism_sidecar_status` and `prism_restart_sidecar`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SidecarStatusSnapshot {
    pub status: SidecarStateKind,
    pub pid: Option<u32>,
    pub base_url: Option<String>,
    pub uds_path: Option<String>,
    pub restart_count: u64,
    pub last_exit_code: Option<i32>,
    pub last_exit_reason: Option<String>,
    pub stderr_tail: Vec<String>,
    pub hardware_restart_required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_bridge_bearer_key: Option<String>,
}

impl fmt::Debug for SidecarStatusSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SidecarStatusSnapshot")
            .field("status", &self.status)
            .field("pid", &self.pid)
            .field("base_url", &self.base_url)
            .field("uds_path", &self.uds_path)
            .field("restart_count", &self.restart_count)
            .field("last_exit_code", &self.last_exit_code)
            .field("last_exit_reason", &self.last_exit_reason)
            .field("stderr_tail", &self.stderr_tail)
            .field("hardware_restart_required", &self.hardware_restart_required)
            .field(
                "external_bridge_bearer_key",
                &self.external_bridge_bearer_key.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// In-memory connection metadata exposed strictly to the Tauri WebView via `prism_get_sidecar_connection`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SidecarConnectionInfo {
    pub base_url: String,
    pub session_token: String,
    pub status: SidecarStateKind,
    pub restart_count: u64,
    pub last_exit_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_bridge_bearer_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uds_path: Option<String>,
    pub connection_mode: ConnectionMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_proxy_base_url: Option<String>,
}

impl fmt::Debug for SidecarConnectionInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SidecarConnectionInfo")
            .field("base_url", &self.base_url)
            .field("session_token", &"[REDACTED]")
            .field("status", &self.status)
            .field("restart_count", &self.restart_count)
            .field("last_exit_reason", &self.last_exit_reason)
            .field(
                "external_bridge_bearer_key",
                &self.external_bridge_bearer_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("uds_path", &self.uds_path)
            .field("connection_mode", &self.connection_mode)
            .field("remote_proxy_base_url", &self.remote_proxy_base_url)
            .finish()
    }
}

/// Live upstream routing info consumed by `LocalHttpBridge`.
#[derive(Clone, PartialEq, Eq)]
pub struct SidecarUpstream {
    pub base_url: String,
    pub session_token: String,
    pub external_bridge_bearer_key: Option<String>,
}

impl fmt::Debug for SidecarUpstream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SidecarUpstream")
            .field("base_url", &self.base_url)
            .field("session_token", &"[REDACTED]")
            .field(
                "external_bridge_bearer_key",
                &self.external_bridge_bearer_key.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// Sidecar discovery & launch options.
#[derive(Debug, Clone)]
pub struct SidecarLaunchOptions {
    pub exe_dir: Option<PathBuf>,
    pub resource_dir: Option<PathBuf>,
    pub env_hal_dir: Option<PathBuf>,
    pub sidecar_bin_override: Option<PathBuf>,
    pub cors_origins: Vec<String>,
    pub startup_timeout: Duration,
}

impl Default for SidecarLaunchOptions {
    fn default() -> Self {
        Self {
            exe_dir: current_exe_dir(),
            resource_dir: None,
            env_hal_dir: read_non_empty_env_path("PRISM_HAL_DIR"),
            sidecar_bin_override: None,
            cors_origins: default_sidecar_cors_origins(),
            startup_timeout: Duration::from_secs(DEFAULT_STARTUP_TIMEOUT_SECS),
        }
    }
}

/// Generates a 256-bit (32-byte) cryptographically random lowercase hex token (64 characters).
pub fn generate_256bit_hex_token() -> Result<String, DesktopError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut raw = [0_u8; 32];
    getrandom::fill(&mut raw).map_err(|err| {
        DesktopError::Sidecar(format!("failed to generate 256-bit CSPRNG token: {err}"))
    })?;
    let mut out = String::with_capacity(64);
    for byte in raw {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    Ok(out)
}

#[derive(Clone)]
struct SidecarMetadata {
    generation: u64,
    status: SidecarStateKind,
    pid: Option<u32>,
    base_url: Option<String>,
    uds_path: Option<PathBuf>,
    session_token: String,
    external_bridge_bearer_key: Option<String>,
    restart_count: u64,
    last_exit_code: Option<i32>,
    last_exit_reason: Option<String>,
    has_started_once: bool,
}

impl SidecarMetadata {
    fn new(session_token: String) -> Self {
        Self {
            generation: 0,
            status: SidecarStateKind::Stopped,
            pid: None,
            base_url: None,
            uds_path: None,
            session_token,
            external_bridge_bearer_key: None,
            restart_count: 0,
            last_exit_code: None,
            last_exit_reason: None,
            has_started_once: false,
        }
    }
}

/// Supervises the standalone `prism serve` sidecar child process, health probe,
/// crash isolation, graceful termination, and 256-bit in-memory token lifecycle.
pub struct SidecarSupervisor {
    config_store: Arc<DesktopConfigStore>,
    launch_options: SidecarLaunchOptions,
    http_client: reqwest::Client,
    lifecycle_lock: AsyncMutex<()>,
    active: Arc<AsyncMutex<Option<ActiveSidecar>>>,
    meta: Arc<RwLock<SidecarMetadata>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    state_watch_tx: watch::Sender<SidecarStateKind>,
    upstream_watch_tx: watch::Sender<Option<SidecarUpstream>>,
}

impl fmt::Debug for SidecarSupervisor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = self.status_snapshot();
        f.debug_struct("SidecarSupervisor")
            .field("status", &status)
            .finish_non_exhaustive()
    }
}

impl Drop for SidecarSupervisor {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.active.try_lock()
            && let Some(mut active) = guard.take()
        {
            active.stopping.store(true, Ordering::SeqCst);
            active.abort_monitor();
            active.drop_stdin();
            let _ = active.child.start_kill();
            let _ = active.child.try_wait();
            remove_uds_if_present(active.uds_path.as_deref());
        }
    }
}

impl SidecarSupervisor {
    /// Constructs a new `SidecarSupervisor` and mints an initial 256-bit CSPRNG session token in memory.
    pub fn new(
        config_store: Arc<DesktopConfigStore>,
        launch_options: SidecarLaunchOptions,
    ) -> Result<Arc<Self>, DesktopError> {
        ensure_rustls_provider();
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_millis(HEALTH_HTTP_TIMEOUT_MS))
            .build()
            .map_err(|err| {
                DesktopError::Sidecar(format!("failed to initialize health HTTP client: {err}"))
            })?;
        let initial_token = generate_256bit_hex_token()?;
        let (state_watch_tx, _rx) = watch::channel(SidecarStateKind::Stopped);
        let (upstream_watch_tx, _urx) = watch::channel(None);

        Ok(Arc::new(Self {
            config_store,
            launch_options,
            http_client,
            lifecycle_lock: AsyncMutex::new(()),
            active: Arc::new(AsyncMutex::new(None)),
            meta: Arc::new(RwLock::new(SidecarMetadata::new(initial_token))),
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_MAX_LINES))),
            state_watch_tx,
            upstream_watch_tx,
        }))
    }

    #[must_use]
    pub fn subscribe_upstream(&self) -> watch::Receiver<Option<SidecarUpstream>> {
        self.upstream_watch_tx.subscribe()
    }

    #[must_use]
    pub fn current_upstream(&self) -> Option<SidecarUpstream> {
        self.upstream_watch_tx.borrow().clone()
    }

    #[must_use]
    pub fn session_token(&self) -> String {
        match self.meta.read() {
            Ok(guard) => guard.session_token.clone(),
            Err(poisoned) => poisoned.into_inner().session_token.clone(),
        }
    }

    #[must_use]
    pub fn external_bridge_bearer_key(&self) -> Option<String> {
        match self.meta.read() {
            Ok(guard) => guard.external_bridge_bearer_key.clone(),
            Err(poisoned) => poisoned.into_inner().external_bridge_bearer_key.clone(),
        }
    }

    /// Generates and sets (or clears) the in-memory 256-bit external bridge bearer key.
    ///
    /// Returns the active key when enabled, or `None` when cleared.
    pub fn set_external_bridge_enabled(&self, enabled: bool) -> Result<Option<String>, DesktopError> {
        let next_key = if enabled {
            let existing = self.external_bridge_bearer_key();
            match existing {
                Some(k) if !k.is_empty() => Some(k),
                _ => Some(generate_256bit_hex_token()?),
            }
        } else {
            None
        };
        match self.meta.write() {
            Ok(mut guard) => guard.external_bridge_bearer_key = next_key.clone(),
            Err(poisoned) => poisoned.into_inner().external_bridge_bearer_key = next_key.clone(),
        }
        Ok(next_key)
    }

    /// Returns a sanitized status snapshot without exposing the internal `session_token`.
    #[must_use]
    pub fn status_snapshot(&self) -> SidecarStatusSnapshot {
        let meta = match self.meta.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let stderr_tail = read_stderr_tail(&self.stderr_tail);
        SidecarStatusSnapshot {
            status: meta.status,
            pid: meta.pid,
            base_url: meta.base_url,
            uds_path: meta
                .uds_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            restart_count: meta.restart_count,
            last_exit_code: meta.last_exit_code,
            last_exit_reason: meta.last_exit_reason,
            stderr_tail,
            hardware_restart_required: self.config_store.is_hardware_restart_required(),
            external_bridge_bearer_key: meta.external_bridge_bearer_key,
        }
    }

    /// Waits briefly if the sidecar is currently in `Starting` state, then returns connection info.
    pub async fn wait_and_get_connection(
        &self,
        connection_mode: ConnectionMode,
        remote_proxy_base_url: Option<String>,
        timeout: Duration,
    ) -> SidecarConnectionInfo {
        let mut rx = self.state_watch_tx.subscribe();
        if *rx.borrow() == SidecarStateKind::Starting {
            let _ = tokio::time::timeout(
                timeout,
                rx.wait_for(|state| *state != SidecarStateKind::Starting),
            )
            .await;
        }
        self.connection_info(connection_mode, remote_proxy_base_url)
    }

    /// Returns connection info immediately without waiting.
    #[must_use]
    pub fn connection_info(
        &self,
        connection_mode: ConnectionMode,
        remote_proxy_base_url: Option<String>,
    ) -> SidecarConnectionInfo {
        let meta = match self.meta.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        SidecarConnectionInfo {
            base_url: meta.base_url.unwrap_or_default(),
            session_token: meta.session_token,
            status: meta.status,
            restart_count: meta.restart_count,
            last_exit_reason: meta.last_exit_reason,
            external_bridge_bearer_key: meta.external_bridge_bearer_key,
            uds_path: meta
                .uds_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            connection_mode,
            remote_proxy_base_url,
        }
    }

    /// Starts the sidecar if not already running (or restarts if previously crashed/stopped).
    pub async fn start(self: &Arc<Self>) -> Result<SidecarStatusSnapshot, DesktopError> {
        let _guard = self.lifecycle_lock.lock().await;
        if let Some(snap) = self.running_snapshot_if_alive().await {
            return Ok(snap);
        }
        self.spawn_and_wait_locked(false).await
    }

    /// Gracefully stops any running sidecar and starts a fresh `prism serve` instance
    /// with updated `studio.toml` hardware configuration and fresh 256-bit `session_token`.
    pub async fn restart(self: &Arc<Self>) -> Result<SidecarStatusSnapshot, DesktopError> {
        let _guard = self.lifecycle_lock.lock().await;
        self.stop_active_locked().await;
        self.spawn_and_wait_locked(true).await
    }

    /// Ensures the sidecar is restarted if an active external bridge key changed.
    pub async fn restart_for_bridge_key(
        self: &Arc<Self>,
    ) -> Result<SidecarStatusSnapshot, DesktopError> {
        let _guard = self.lifecycle_lock.lock().await;
        let is_restart = self.has_started_once();
        self.stop_active_locked().await;
        self.spawn_and_wait_locked(is_restart).await
    }

    /// Gracefully stops the sidecar child process and cleans up its UDS socket.
    pub async fn stop(&self) -> SidecarStatusSnapshot {
        let _guard = self.lifecycle_lock.lock().await;
        self.stop_active_locked().await;
        {
            let mut meta = match self.meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            meta.status = SidecarStateKind::Stopped;
            meta.pid = None;
            meta.base_url = None;
            meta.uds_path = None;
        }
        let _ = self.state_watch_tx.send(SidecarStateKind::Stopped);
        let _ = self.upstream_watch_tx.send(None);
        self.status_snapshot()
    }

    fn has_started_once(&self) -> bool {
        match self.meta.read() {
            Ok(g) => g.has_started_once,
            Err(poisoned) => poisoned.into_inner().has_started_once,
        }
    }

    async fn running_snapshot_if_alive(&self) -> Option<SidecarStatusSnapshot> {
        let mut guard = self.active.lock().await;
        if let Some(ref mut active) = *guard
            && let Ok(None) = active.child.try_wait()
        {
            let status = match self.meta.read() {
                Ok(m) => m.status,
                Err(p) => p.into_inner().status,
            };
            if status == SidecarStateKind::Running {
                drop(guard);
                return Some(self.status_snapshot());
            }
        }
        None
    }
}
