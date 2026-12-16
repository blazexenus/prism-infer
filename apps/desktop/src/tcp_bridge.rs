use std::future::IntoFuture;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prism_server::adapter::http::{AppState, build_router};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio::task::JoinHandle;

use crate::DesktopError;

const GRACEFUL_STOP_TIMEOUT_SECS: u64 = 5;
const LOCAL_STUDIO_CORS_HOSTS: [&str; 2] = ["127.0.0.1", "localhost"];
const LOCAL_STUDIO_CORS_PORTS: [u16; 3] = [5174, 5173, 4173];

/// Returns the default local Web Studio development & preview CORS origins.
#[must_use]
pub fn default_local_studio_cors_origins() -> Vec<String> {
    let mut origins =
        Vec::with_capacity(LOCAL_STUDIO_CORS_HOSTS.len() * LOCAL_STUDIO_CORS_PORTS.len());
    for host in LOCAL_STUDIO_CORS_HOSTS {
        for port in LOCAL_STUDIO_CORS_PORTS {
            origins.push(format!("http://{host}:{port}"));
        }
    }
    origins
}

fn normalize_cors_origins(origins: impl IntoIterator<Item = String>) -> Vec<String> {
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

fn default_cors_origins_for_state(app_state: &AppState) -> Vec<String> {
    normalize_cors_origins(
        default_local_studio_cors_origins()
            .into_iter()
            .chain(app_state.cors_allowed_origins.iter().cloned()),
    )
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

/// Optional local TCP HTTP listener sharing the exact same in-process [`AppState`] (zero duplicate model loads).
pub struct LocalHttpBridge {
    app_state: AppState,
    cors_allowed_origins: Arc<Mutex<Vec<String>>>,
    running: AsyncMutex<Option<RunningBridge>>,
    status: Arc<Mutex<LocalHttpBridgeStatus>>,
}

impl LocalHttpBridge {
    /// Creates a [`LocalHttpBridge`] preconfigured with local Studio development CORS origins.
    #[must_use]
    pub fn new(app_state: AppState) -> Self {
        let origins = default_cors_origins_for_state(&app_state);
        Self {
            app_state,
            cors_allowed_origins: Arc::new(Mutex::new(origins)),
            running: AsyncMutex::new(None),
            status: Arc::new(Mutex::new(LocalHttpBridgeStatus::default())),
        }
    }

    /// Creates a [`LocalHttpBridge`] with an explicit CORS origin allowlist.
    #[must_use]
    pub fn with_cors_allowed_origins(
        app_state: AppState,
        cors_allowed_origins: Vec<String>,
    ) -> Self {
        let normalized = normalize_cors_origins(cors_allowed_origins);
        Self {
            app_state,
            cors_allowed_origins: Arc::new(Mutex::new(normalized)),
            running: AsyncMutex::new(None),
            status: Arc::new(Mutex::new(LocalHttpBridgeStatus::default())),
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

    /// Starts the local OpenAI-compatible HTTP bridge on `listen_addr` (e.g. `127.0.0.1:18100` or `127.0.0.1:0`).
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
            |_| prism_server::adapter::http::security::is_non_loopback_listen_addr(trimmed),
            |addr| !addr.ip().is_loopback(),
        );
        let is_non_loopback = self.app_state.is_non_loopback_listener || listener_non_loopback;
        let bound_addr = listener
            .local_addr()
            .map_or_else(|_| trimmed.to_owned(), |addr| addr.to_string());

        let cors_origins = self.cors_allowed_origins();
        let router = build_router(
            self.app_state
                .clone()
                .with_server_security(cors_origins, is_non_loopback),
        );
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

#[cfg(test)]
mod tests {
    use prism_engine::facade::InProcessEngine;
    use prism_engine::loader::pull::ensure_rustls_provider;
    use prism_protocol::{AccelBackend, HardwareConfig};
    use prism_server::adapter::http::AppState;
    use prism_server::infra::enterprise::EnterpriseRuntime;
    use reqwest::header::{ACCESS_CONTROL_ALLOW_ORIGIN, ORIGIN};

    use super::{LocalHttpBridge, default_local_studio_cors_origins};

    fn build_test_app_state() -> Result<AppState, Box<dyn std::error::Error>> {
        ensure_rustls_provider();
        let engine = InProcessEngine::initialize(HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            ..HardwareConfig::default()
        })?;
        let enterprise = EnterpriseRuntime::disabled_or_default(4);
        Ok(AppState::with_enterprise(
            engine.pool(),
            4,
            16,
            5_000,
            enterprise,
        ))
    }

    #[tokio::test]
    async fn local_http_bridge_allows_default_studio_dev_origins_and_custom_origins()
    -> Result<(), Box<dyn std::error::Error>> {
        let state = build_test_app_state()?;
        let bridge = LocalHttpBridge::new(state.clone());
        let status = bridge.start("127.0.0.1:0").await?;
        let addr = status
            .listen_addr
            .ok_or("expected listen_addr on running bridge")?;
        let client = reqwest::Client::new();

        let default_origins = default_local_studio_cors_origins();
        let dev_origin = default_origins
            .first()
            .map(String::as_str)
            .ok_or("expected default local Studio CORS origin")?;
        let allowed_resp = client
            .get(format!("http://{addr}/healthz"))
            .header(ORIGIN, dev_origin)
            .send()
            .await?;
        assert_eq!(allowed_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            allowed_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some(dev_origin)
        );

        let blocked_resp = client
            .get(format!("http://{addr}/healthz"))
            .header(ORIGIN, "https://untrusted.example")
            .send()
            .await?;
        assert!(
            blocked_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none()
        );
        let _ = bridge.stop().await;

        let custom_bridge = LocalHttpBridge::with_cors_allowed_origins(
            state,
            vec!["https://studio.local:8443/".to_owned()],
        );
        assert_eq!(
            custom_bridge.cors_allowed_origins(),
            vec!["https://studio.local:8443"]
        );
        let custom_status = custom_bridge.start("127.0.0.1:0").await?;
        let custom_addr = custom_status
            .listen_addr
            .ok_or("expected listen_addr on custom bridge")?;
        let custom_resp = client
            .get(format!("http://{custom_addr}/healthz"))
            .header(ORIGIN, "https://studio.local:8443")
            .send()
            .await?;
        assert_eq!(
            custom_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("https://studio.local:8443")
        );
        let _ = custom_bridge.stop().await;
        Ok(())
    }
}
