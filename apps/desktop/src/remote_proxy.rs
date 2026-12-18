use std::future::IntoFuture;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use axum::http::StatusCode;
use axum::response::Response;
use futures::TryStreamExt;
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio::task::JoinHandle;

use crate::DesktopError;
use crate::config_store::{DesktopConfigStore, ensure_rustls_provider};
use crate::studio_config::validate_remote_base_url;
use crate::tcp_bridge::{
    build_bridge_cors_layer, build_json_error, constant_time_eq, default_local_studio_cors_origins,
    extract_presented_api_key, is_hop_by_hop_header,
};

const REMOTE_CONNECT_TIMEOUT_SECS: u64 = 15;
const REMOTE_READ_TIMEOUT_SECS: u64 = 300;
const GRACEFUL_STOP_TIMEOUT_SECS: u64 = 3;

struct RunningRemoteProxy {
    base_url: String,
    shutdown_tx: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

#[derive(Clone)]
struct RemoteProxyState {
    config_store: Arc<DesktopConfigStore>,
    http_client: reqwest::Client,
    session_token: Arc<RwLock<String>>,
}

/// Loopback-only streaming HTTP proxy used in `ConnectionMode::RemoteDaemon` so the Tauri
/// WebView can issue native `fetch()` requests (FormData/Blob/SSE) without relaxing CSP or
/// exposing `remote_api_key` into JavaScript memory.
pub struct RemoteDaemonProxy {
    config_store: Arc<DesktopConfigStore>,
    http_client: reqwest::Client,
    session_token: Arc<RwLock<String>>,
    running: AsyncMutex<Option<RunningRemoteProxy>>,
}

impl RemoteDaemonProxy {
    pub fn new(
        config_store: Arc<DesktopConfigStore>,
        initial_session_token: String,
    ) -> Result<Self, DesktopError> {
        ensure_rustls_provider();
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS))
            .read_timeout(Duration::from_secs(REMOTE_READ_TIMEOUT_SECS))
            .build()
            .map_err(|err| {
                DesktopError::Config(format!("failed to initialize remote proxy HTTP client: {err}"))
            })?;
        Ok(Self {
            config_store,
            http_client,
            session_token: Arc::new(RwLock::new(initial_session_token)),
            running: AsyncMutex::new(None),
        })
    }

    pub fn update_session_token(&self, token: String) {
        match self.session_token.write() {
            Ok(mut guard) => *guard = token,
            Err(poisoned) => *poisoned.into_inner() = token,
        }
    }

    /// Starts (or returns the already-running) loopback remote proxy URL (`http://127.0.0.1:<port>`).
    pub async fn ensure_started(&self) -> Result<String, DesktopError> {
        let mut guard = self.running.lock().await;
        if let Some(ref active) = *guard {
            return Ok(active.base_url.clone());
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let base_url = format!("http://{addr}");

        let cors_origins = default_local_studio_cors_origins();
        let state = RemoteProxyState {
            config_store: Arc::clone(&self.config_store),
            http_client: self.http_client.clone(),
            session_token: Arc::clone(&self.session_token),
        };
        let router = Router::new()
            .fallback(handle_remote_proxy)
            .layer(build_bridge_cors_layer(&cors_origins))
            .with_state(state);

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .into_future()
                .await;
        });

        *guard = Some(RunningRemoteProxy {
            base_url: base_url.clone(),
            shutdown_tx,
            task,
        });
        Ok(base_url)
    }

    /// Gracefully stops the loopback remote proxy if active.
    pub async fn stop(&self) {
        let active_opt = {
            let mut guard = self.running.lock().await;
            guard.take()
        };
        if let Some(RunningRemoteProxy {
            shutdown_tx,
            mut task,
            ..
        }) = active_opt
        {
            let _ = shutdown_tx.send(());
            if tokio::time::timeout(Duration::from_secs(GRACEFUL_STOP_TIMEOUT_SECS), &mut task)
                .await
                .is_err()
            {
                task.abort();
                let _ = task.await;
            }
        }
    }
}

fn remote_error_response(
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    message: String,
) -> Response {
    build_json_error(status, kind, code, message)
}

fn format_error_chain(err: &dyn std::error::Error) -> String {
    let mut parts = vec![err.to_string()];
    let mut current = err.source();
    while let Some(source) = current {
        parts.push(source.to_string());
        current = source.source();
    }
    parts.join(": ")
}

fn classify_remote_reqwest_error(err: &reqwest::Error) -> Response {
    let detail = format_error_chain(err);
    let lower = detail.to_ascii_lowercase();
    if err.is_timeout() {
        remote_error_response(
            StatusCode::GATEWAY_TIMEOUT,
            "server_error",
            "remote_timeout",
            format!(
                "Remote daemon request timed out — verify server responsiveness and network latency ({detail})"
            ),
        )
    } else if lower.contains("tls")
        || lower.contains("certificate")
        || lower.contains("handshake")
    {
        remote_error_response(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "remote_tls_error",
            format!(
                "TLS handshake/certificate error connecting to remote daemon ({detail})"
            ),
        )
    } else if err.is_connect() {
        remote_error_response(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "remote_unreachable",
            format!(
                "Cannot connect to remote daemon — check host, port, and firewall ({detail})"
            ),
        )
    } else {
        remote_error_response(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "remote_request_failed",
            format!("remote daemon request failed: {detail}"),
        )
    }
}

async fn handle_remote_proxy(State(state): State<RemoteProxyState>, req: Request<Body>) -> Response {
    let expected_token = match state.session_token.read() {
        Ok(g) => g.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let presented = extract_presented_api_key(req.headers());
    if !presented.is_some_and(|tok| constant_time_eq(tok.as_bytes(), expected_token.as_bytes())) {
        return remote_error_response(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "valid desktop session token required".to_owned(),
        );
    }

    let prefs = state.config_store.preferences();
    let Some(raw_remote_url) = prefs.remote_base_url else {
        return remote_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "remote_not_configured",
            "remote_base_url is not configured".to_owned(),
        );
    };
    let remote_base = match validate_remote_base_url(&raw_remote_url) {
        Ok(u) => u,
        Err(err) => {
            return remote_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_remote_url",
                err.to_string(),
            );
        }
    };

    let path_and_query = req
        .uri()
        .path_and_query()
        .map_or("/", axum::http::uri::PathAndQuery::as_str);
    let target_url = format!("{remote_base}{path_and_query}");

    let method = match reqwest::Method::from_bytes(req.method().as_str().as_bytes()) {
        Ok(m) => m,
        Err(err) => {
            return remote_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_method",
                format!("invalid HTTP method: {err}"),
            );
        }
    };

    let mut forward_headers = reqwest::header::HeaderMap::new();
    for (k, v) in req.headers() {
        let lower = k.as_str().to_ascii_lowercase();
        if is_hop_by_hop_header(&lower)
            || lower == AUTHORIZATION.as_str()
            || lower == "x-api-key"
        {
            continue;
        }
        if let (Ok(name), Ok(val)) = (
            reqwest::header::HeaderName::from_bytes(lower.as_bytes()),
            reqwest::header::HeaderValue::from_bytes(v.as_bytes()),
        ) {
            forward_headers.append(name, val);
        }
    }

    if let Some(remote_key) = state.config_store.remote_api_key()
        && let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {remote_key}"))
    {
        forward_headers.insert(reqwest::header::AUTHORIZATION, val);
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
        Err(err) => return classify_remote_reqwest_error(&err),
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
        remote_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "response_build_failed",
            format!("failed to build remote proxy response: {err}"),
        )
    })
}
