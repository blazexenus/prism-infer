mod proxy;
#[cfg(test)]
mod tests;

use std::future::IntoFuture;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use axum::Router;
use axum::http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, oneshot, watch};
use tokio::task::JoinHandle;
use tower_http::cors::{AllowOrigin, CorsLayer};

use crate::DesktopError;
use crate::config_store::ensure_rustls_provider;
use crate::sidecar::SidecarUpstream;

use self::proxy::handle_bridge_proxy;
pub(crate) use self::proxy::{build_json_error, is_hop_by_hop_header};

const GRACEFUL_STOP_TIMEOUT_SECS: u64 = 5;
const UPSTREAM_CONNECT_TIMEOUT_SECS: u64 = 10;
const UPSTREAM_READ_TIMEOUT_SECS: u64 = 300;
const LOCAL_STUDIO_CORS_HOSTS: [&str; 2] = ["127.0.0.1", "localhost"];
const LOCAL_STUDIO_CORS_PORTS: [u16; 3] = [5174, 5173, 4173];

pub(crate) const TAURI_WEBVIEW_ORIGINS: [&str; 3] = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

/// Returns the default local Web Studio development & preview CORS origins in debug builds.
#[must_use]
pub fn default_local_studio_cors_origins() -> Vec<String> {
    if !cfg!(debug_assertions) {
        return Vec::new();
    }
    let mut origins =
        Vec::with_capacity(LOCAL_STUDIO_CORS_HOSTS.len() * LOCAL_STUDIO_CORS_PORTS.len());
    for host in LOCAL_STUDIO_CORS_HOSTS {
        for port in LOCAL_STUDIO_CORS_PORTS {
            origins.push(format!("http://{host}:{port}"));
        }
    }
    origins
}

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

pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(crate) fn extract_presented_api_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        && let Some((scheme, token)) = auth.split_once(' ')
        && scheme.eq_ignore_ascii_case("bearer")
    {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(super) fn normalize_cors_origins(origins: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut normalized = Vec::new();
    for raw in origins {
        let clean = raw.trim().trim_end_matches('/');
        if clean.is_empty()
            || normalized
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(clean))
        {
            continue;
        }
        normalized.push(clean.to_owned());
    }
    normalized
}

pub(super) fn is_tauri_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    TAURI_WEBVIEW_ORIGINS
        .iter()
        .any(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

pub(super) fn is_explicit_origin_allowed(origin: &str, allowed_origins: &[String]) -> bool {
    let trimmed = origin.trim();
    allowed_origins
        .iter()
        .any(|entry| entry != "*" && trimmed.eq_ignore_ascii_case(entry))
}

pub(crate) fn build_bridge_cors_layer(cors_allowed_origins: &[String]) -> CorsLayer {
    let normalized = normalize_cors_origins(cors_allowed_origins.iter().cloned());
    let allow_any = normalized.iter().any(|o| o == "*");
    let allow_origin = if allow_any {
        AllowOrigin::any()
    } else {
        AllowOrigin::predicate(move |origin: &HeaderValue, _parts| {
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
            AUTHORIZATION,
            CONTENT_TYPE,
            ACCEPT,
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("anthropic-version"),
            HeaderName::from_static("x-prism-cache-salt"),
            HeaderName::from_static("x-prism-no-disk-cache"),
            HeaderName::from_static("x-prism-lane"),
            HeaderName::from_static("x-prism-priority"),
        ])
        .expose_headers([
            HeaderName::from_static("x-prism-zeroized"),
            HeaderName::from_static("x-prism-disk-write-bytes"),
            HeaderName::from_static("x-prism-cache-status"),
            HeaderName::from_static("x-prism-spillover"),
        ])
}

/// Live runtime status of the optional local OpenAI-compatible TCP HTTP bridge.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LocalHttpBridgeStatus {
    pub running: bool,
    pub listen_addr: Option<String>,
    pub last_error: Option<String>,
}

struct RunningBridge {
    listen_addr: String,
    shutdown_tx: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

#[derive(Clone)]
pub(super) struct BridgeProxyState {
    pub(super) upstream: Arc<RwLock<Option<SidecarUpstream>>>,
    pub(super) http_client: reqwest::Client,
    pub(super) cors_allowed_origins: Vec<String>,
    pub(super) is_non_loopback: bool,
    pub(super) force_non_loopback: bool,
}

/// Optional TCP HTTP bridge forwarding external OpenAI/Anthropic/Studio clients to the
/// managed `prism serve` sidecar with fail-closed non-loopback Bearer authentication.
pub struct LocalHttpBridge {
    upstream: Arc<RwLock<Option<SidecarUpstream>>>,
    http_client: reqwest::Client,
    cors_allowed_origins: Arc<Mutex<Vec<String>>>,
    running: AsyncMutex<Option<RunningBridge>>,
    status: Arc<Mutex<LocalHttpBridgeStatus>>,
    force_non_loopback: bool,
    upstream_watch_task: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for LocalHttpBridge {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.upstream_watch_task.lock()
            && let Some(handle) = guard.take()
        {
            handle.abort();
        }
    }
}

impl LocalHttpBridge {
    /// Creates a [`LocalHttpBridge`] preconfigured with local Studio development CORS origins.
    pub fn new() -> Result<Self, DesktopError> {
        Self::with_cors_allowed_origins(default_local_studio_cors_origins())
    }

    /// Creates a [`LocalHttpBridge`] with an explicit CORS origin allowlist.
    pub fn with_cors_allowed_origins(
        cors_allowed_origins: Vec<String>,
    ) -> Result<Self, DesktopError> {
        ensure_rustls_provider();
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(UPSTREAM_CONNECT_TIMEOUT_SECS))
            .read_timeout(Duration::from_secs(UPSTREAM_READ_TIMEOUT_SECS))
            .build()
            .map_err(|err| {
                DesktopError::TcpBridge(format!("failed to initialize bridge HTTP client: {err}"))
            })?;
        let normalized = normalize_cors_origins(cors_allowed_origins);
        Ok(Self {
            upstream: Arc::new(RwLock::new(None)),
            http_client,
            cors_allowed_origins: Arc::new(Mutex::new(normalized)),
            running: AsyncMutex::new(None),
            status: Arc::new(Mutex::new(LocalHttpBridgeStatus::default())),
            force_non_loopback: false,
            upstream_watch_task: Mutex::new(None),
        })
    }

    /// Creates a [`LocalHttpBridge`] that enforces non-loopback security rules even when bound to
    /// `127.0.0.1:0` in tests.
    pub fn with_forced_non_loopback_security(
        cors_allowed_origins: Vec<String>,
    ) -> Result<Self, DesktopError> {
        let mut bridge = Self::with_cors_allowed_origins(cors_allowed_origins)?;
        bridge.force_non_loopback = true;
        Ok(bridge)
    }

    /// Attaches a watch receiver from `SidecarSupervisor` so upstream URL/tokens stay synchronized.
    pub fn attach_upstream_watch(&self, mut rx: watch::Receiver<Option<SidecarUpstream>>) {
        self.set_upstream(rx.borrow().clone());
        let upstream_ref = Arc::clone(&self.upstream);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let task = handle.spawn(async move {
                while rx.changed().await.is_ok() {
                    let next = rx.borrow().clone();
                    match upstream_ref.write() {
                        Ok(mut guard) => *guard = next,
                        Err(poisoned) => *poisoned.into_inner() = next,
                    }
                }
            });
            let prev = match self.upstream_watch_task.lock() {
                Ok(mut guard) => guard.replace(task),
                Err(poisoned) => poisoned.into_inner().replace(task),
            };
            if let Some(old) = prev {
                old.abort();
            }
        }
    }

    /// Updates the upstream sidecar routing info directly.
    pub fn set_upstream(&self, next: Option<SidecarUpstream>) {
        match self.upstream.write() {
            Ok(mut guard) => *guard = next,
            Err(poisoned) => *poisoned.into_inner() = next,
        }
    }

    /// Returns the currently configured CORS allowed origins for the next bridge start.
    #[must_use]
    pub fn cors_allowed_origins(&self) -> Vec<String> {
        match self.cors_allowed_origins.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Replaces the configured CORS allowed origins (takes effect on the next [`LocalHttpBridge::start`]).
    pub fn set_cors_allowed_origins(&self, origins: Vec<String>) {
        let normalized = normalize_cors_origins(origins);
        match self.cors_allowed_origins.lock() {
            Ok(mut guard) => *guard = normalized,
            Err(poisoned) => *poisoned.into_inner() = normalized,
        }
    }

    #[must_use]
    pub fn status(&self) -> LocalHttpBridgeStatus {
        match self.status.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn set_status(&self, next: LocalHttpBridgeStatus) {
        match self.status.lock() {
            Ok(mut guard) => *guard = next,
            Err(poisoned) => *poisoned.into_inner() = next,
        }
    }

    /// Starts the local OpenAI-compatible HTTP bridge on `listen_addr` (e.g. `127.0.0.1:18100` or `0.0.0.0:18100`).
    pub async fn start(&self, listen_addr: &str) -> Result<LocalHttpBridgeStatus, DesktopError> {
        let trimmed = listen_addr.trim();
        if trimmed.is_empty() {
            let msg = "listen_addr cannot be empty".to_owned();
            self.set_status(LocalHttpBridgeStatus {
                running: false,
                listen_addr: None,
                last_error: Some(msg.clone()),
            });
            return Err(DesktopError::InvalidInput(msg));
        }

        let mut guard = self.running.lock().await;
        if let Some(prev) = guard.take() {
            Self::shutdown_bridge(prev).await;
        }

        let listener = match tokio::net::TcpListener::bind(trimmed).await {
            Ok(l) => l,
            Err(err) => {
                let msg = format!("failed to bind {trimmed}: {err}");
                self.set_status(LocalHttpBridgeStatus {
                    running: false,
                    listen_addr: None,
                    last_error: Some(msg.clone()),
                });
                return Err(DesktopError::TcpBridge(msg));
            }
        };
        let listener_non_loopback = listener.local_addr().map_or_else(
            |_| is_non_loopback_listen_addr(trimmed),
            |addr| !addr.ip().is_loopback(),
        );
        let is_non_loopback = self.force_non_loopback || listener_non_loopback;
        let bound_addr = listener
            .local_addr()
            .map_or_else(|_| trimmed.to_owned(), |addr| addr.to_string());

        let cors_origins = self.cors_allowed_origins();
        let state = BridgeProxyState {
            upstream: Arc::clone(&self.upstream),
            http_client: self.http_client.clone(),
            cors_allowed_origins: cors_origins.clone(),
            is_non_loopback,
            force_non_loopback: self.force_non_loopback,
        };
        let router = Router::new()
            .fallback(handle_bridge_proxy)
            .layer(build_bridge_cors_layer(&cors_origins))
            .with_state(state);

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let status_ref = Arc::clone(&self.status);
        let bound_for_task = bound_addr.clone();

        let task = tokio::spawn(async move {
            let serve_result = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .into_future()
                .await;

            if let Err(err) = serve_result {
                tracing::error!(listen = %bound_for_task, error = %err, "local HTTP bridge exited with error");
                let next = LocalHttpBridgeStatus {
                    running: false,
                    listen_addr: None,
                    last_error: Some(err.to_string()),
                };
                match status_ref.lock() {
                    Ok(mut st) => *st = next,
                    Err(poisoned) => *poisoned.into_inner() = next,
                }
            }
        });

        let snapshot = LocalHttpBridgeStatus {
            running: true,
            listen_addr: Some(bound_addr.clone()),
            last_error: None,
        };
        self.set_status(snapshot.clone());
        *guard = Some(RunningBridge {
            listen_addr: bound_addr,
            shutdown_tx,
            task,
        });
        Ok(snapshot)
    }

    /// Gracefully stops the local HTTP bridge if running.
    pub async fn stop(&self) -> LocalHttpBridgeStatus {
        let mut guard = self.running.lock().await;
        if let Some(active) = guard.take() {
            Self::shutdown_bridge(active).await;
        }
        let snapshot = LocalHttpBridgeStatus {
            running: false,
            listen_addr: None,
            last_error: None,
        };
        self.set_status(snapshot.clone());
        snapshot
    }

    async fn shutdown_bridge(bridge: RunningBridge) {
        let RunningBridge {
            listen_addr,
            shutdown_tx,
            mut task,
        } = bridge;
        let _ = shutdown_tx.send(());
        match tokio::time::timeout(Duration::from_secs(GRACEFUL_STOP_TIMEOUT_SECS), &mut task).await
        {
            Ok(Ok(())) => {}
            Ok(Err(join_err)) => {
                tracing::warn!(listen = %listen_addr, error = %join_err, "local HTTP bridge task join failed");
            }
            Err(_) => {
                tracing::warn!(listen = %listen_addr, "local HTTP bridge shutdown timed out; aborting task");
                task.abort();
                let _ = task.await;
            }
        }
    }
}
