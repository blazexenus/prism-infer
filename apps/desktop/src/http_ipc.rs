use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::header::{AUTHORIZATION, CONNECTION, CONTENT_LENGTH, HOST, TRANSFER_ENCODING};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request};
use futures::StreamExt;
use prism_engine::loader::pull::ensure_rustls_provider;
use prism_server::adapter::http::{AppState, build_router};
use prism_server::domain::ScanModelsRequest;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tower::ServiceExt;

use crate::DesktopError;
use crate::studio_config::{
    ConnectionMode, DesktopPreferences, HardwarePreferences, ThemePreference, load_preferences,
    record_recent_scan_dir, save_preferences, validate_hardware_preferences,
    validate_remote_base_url,
};

const REMOTE_CONNECT_TIMEOUT_SECS: u64 = 15;
const REMOTE_READ_TIMEOUT_SECS: u64 = 300;

/// Streaming HTTP-over-IPC request envelope sent from the Web/Desktop UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpIpcRequest {
    pub request_id: String,
    pub method: String,
    pub uri: String,
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    #[serde(default)]
    pub body: Vec<u8>,
}

/// Streaming HTTP-over-IPC response frame emitted over Tauri `Channel<HttpIpcFrame>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HttpIpcFrame {
    Head {
        status: u16,
        headers: Vec<(String, String)>,
    },
    Chunk {
        data: Vec<u8>,
    },
    End,
    Error {
        code: String,
        message: String,
    },
}

struct InFlightGuard {
    in_flight: Arc<Mutex<HashMap<String, oneshot::Sender<()>>>>,
    request_id: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.in_flight.lock() {
            map.remove(&self.request_id);
        }
    }
}

/// Zero-port in-process Axum gateway & remote `prism` streaming proxy.
pub struct DesktopGateway {
    app_state: AppState,
    router: Router,
    http_client: reqwest::Client,
    config_path: PathBuf,
    boot_hardware: HardwarePreferences,
    preferences: Arc<RwLock<DesktopPreferences>>,
    remote_api_key: Arc<RwLock<Option<String>>>,
    in_flight: Arc<Mutex<HashMap<String, oneshot::Sender<()>>>>,
}

impl DesktopGateway {
    /// Constructs a `DesktopGateway` sharing `app_state` and loading `studio.toml` from `config_path`.
    pub fn new(app_state: AppState, config_path: PathBuf) -> Result<Self, DesktopError> {
        ensure_rustls_provider();
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(REMOTE_CONNECT_TIMEOUT_SECS))
            .read_timeout(Duration::from_secs(REMOTE_READ_TIMEOUT_SECS))
            .build()
            .map_err(|err| {
                DesktopError::Config(format!("failed to initialize reqwest client: {err}"))
            })?;
        let prefs = load_preferences(&config_path)?;
        let boot_hardware = prefs.hardware.clone();
        let router = build_router(app_state.clone());
        Ok(Self {
            app_state,
            router,
            http_client,
            config_path,
            boot_hardware,
            preferences: Arc::new(RwLock::new(prefs)),
            remote_api_key: Arc::new(RwLock::new(None)),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    #[must_use]
    pub const fn app_state(&self) -> &AppState {
        &self.app_state
    }

    #[must_use]
    pub fn config_path(&self) -> &PathBuf {
        &self.config_path
    }

    #[must_use]
    pub fn preferences(&self) -> DesktopPreferences {
        match self.preferences.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    #[must_use]
    pub fn has_remote_api_key(&self) -> bool {
        match self.remote_api_key.read() {
            Ok(guard) => guard.as_deref().is_some_and(|s| !s.is_empty()),
            Err(poisoned) => poisoned
                .into_inner()
                .as_deref()
                .is_some_and(|s| !s.is_empty()),
        }
    }

    /// Switches between `LocalEngine` and `RemoteDaemon`, persisting non-secret prefs to `studio.toml`
    /// and holding any optional `remote_api_key` strictly in memory.
    pub fn set_connection_mode(
        &self,
        mode: ConnectionMode,
        remote_base_url: Option<String>,
        remote_api_key: Option<String>,
    ) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences_with(
            |next| {
                let previous_url = next.remote_base_url.clone();

                if let Some(raw_url) = remote_base_url {
                    let trimmed = raw_url.trim();
                    if trimmed.is_empty() {
                        next.remote_base_url = None;
                    } else {
                        next.remote_base_url = Some(validate_remote_base_url(trimmed)?);
                    }
                }

                if mode == ConnectionMode::RemoteDaemon {
                    let url = next.remote_base_url.as_deref().ok_or_else(|| {
                        DesktopError::InvalidInput(
                            "remote_base_url is required when switching to remote_daemon mode"
                                .to_owned(),
                        )
                    })?;
                    next.remote_base_url = Some(validate_remote_base_url(url)?);
                }

                next.connection_mode = mode;
                Ok(previous_url != next.remote_base_url)
            },
            |_saved, url_changed| match remote_api_key {
                Some(raw_key) => {
                    let trimmed = raw_key.trim();
                    let next_key = (!trimmed.is_empty()).then(|| trimmed.to_owned());
                    self.write_remote_api_key(next_key);
                }
                None if url_changed => {
                    self.write_remote_api_key(None);
                }
                None => {}
            },
        )
    }

    /// Updates `theme` preference and persists `studio.toml`.
    pub fn set_theme(&self, theme: ThemePreference) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences(|next| {
            next.theme = theme;
            Ok(())
        })
    }

    /// Updates persisted `local_http_listen` address in `studio.toml`.
    pub fn set_local_http_listen(
        &self,
        listen_addr: String,
    ) -> Result<DesktopPreferences, DesktopError> {
        let trimmed = listen_addr.trim();
        if trimmed.is_empty() {
            return Err(DesktopError::InvalidInput(
                "local_http_listen cannot be empty".to_owned(),
            ));
        }
        let owned = trimmed.to_owned();
        self.update_preferences(|next| {
            next.local_http_listen = owned;
            Ok(())
        })
    }

    #[must_use]
    pub fn is_hardware_restart_required(&self) -> bool {
        self.preferences().hardware != self.boot_hardware
    }

    /// Validates and persists hardware preferences in `studio.toml`.
    ///
    /// Returns `true` when the saved configuration differs from the boot-time hardware configuration
    /// and therefore requires an application restart to take effect.
    pub fn set_hardware_config(
        &self,
        mut hardware: HardwarePreferences,
    ) -> Result<bool, DesktopError> {
        hardware.prism_cache_dir = hardware.prism_cache_dir.trim().to_owned();
        hardware.hal_plugin_dir = hardware.hal_plugin_dir.trim().to_owned();
        validate_hardware_preferences(&hardware)?;

        let saved = self.update_preferences(|next| {
            next.hardware = hardware;
            Ok(())
        })?;

        Ok(saved.hardware != self.boot_hardware)
    }

    /// Updates `auto_start_http` preference in `studio.toml`.
    pub fn set_auto_start_http(&self, enabled: bool) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences(|next| {
            next.auto_start_http = enabled;
            Ok(())
        })
    }

    /// Signals cancellation for an in-flight `prism_http_ipc` request, dropping its stream immediately.
    #[must_use]
    pub fn abort_request(&self, request_id: &str) -> bool {
        let key = request_id.trim();
        if key.is_empty() {
            return false;
        }
        let sender = match self.in_flight.lock() {
            Ok(mut map) => map.remove(key),
            Err(poisoned) => poisoned.into_inner().remove(key),
        };
        if let Some(tx) = sender {
            let _ = tx.send(());
            true
        } else {
            false
        }
    }

    /// Executes an HTTP-over-IPC request against either the in-process router or the remote daemon,
    /// streaming `Head -> Chunk* -> End` frames to `on_frame`.
    pub async fn execute<F>(
        &self,
        req: HttpIpcRequest,
        mut on_frame: F,
    ) -> Result<(), DesktopError>
    where
        F: FnMut(HttpIpcFrame) -> Result<(), DesktopError> + Send,
    {
        let request_id = req.request_id.trim().to_owned();
        if request_id.is_empty() {
            let err = DesktopError::HttpIpc {
                code: "invalid_request_id",
                message: "request_id cannot be empty".to_owned(),
            };
            emit_error_frame(&mut on_frame, &err);
            return Err(err);
        }

        let uri = match validate_relative_uri(&req.uri) {
            Ok(u) => u,
            Err(err) => {
                emit_error_frame(&mut on_frame, &err);
                return Err(err);
            }
        };

        let (abort_tx, abort_rx) = oneshot::channel::<()>();
        {
            let mut map = match self.in_flight.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(prev_tx) = map.insert(request_id.clone(), abort_tx) {
                let _ = prev_tx.send(());
            }
        }
        let _guard = InFlightGuard {
            in_flight: Arc::clone(&self.in_flight),
            request_id,
        };

        let prefs = self.preferences();
        match prefs.connection_mode {
            ConnectionMode::LocalEngine => {
                self.execute_local(req, uri, abort_rx, on_frame).await
            }
            ConnectionMode::RemoteDaemon => {
                let remote_url = match prefs.remote_base_url {
                    Some(url) => match validate_remote_base_url(&url) {
                        Ok(valid) => valid,
                        Err(err) => {
                            emit_error_frame(&mut on_frame, &err);
                            return Err(err);
                        }
                    },
                    None => {
                        let err = DesktopError::HttpIpc {
                            code: "remote_not_configured",
                            message: "remote_base_url is not configured".to_owned(),
                        };
                        emit_error_frame(&mut on_frame, &err);
                        return Err(err);
                    }
                };
                self.execute_remote(req, uri, &remote_url, abort_rx, on_frame)
                    .await
            }
        }
    }

    async fn execute_local<F>(
        &self,
        req: HttpIpcRequest,
        uri: String,
        mut abort_rx: oneshot::Receiver<()>,
        mut on_frame: F,
    ) -> Result<(), DesktopError>
    where
        F: FnMut(HttpIpcFrame) -> Result<(), DesktopError> + Send,
    {
        let method = Method::from_bytes(req.method.trim().as_bytes()).map_err(|err| {
            let desktop_err = DesktopError::HttpIpc {
                code: "invalid_method",
                message: format!("invalid HTTP method '{}': {err}", req.method),
            };
            emit_error_frame(&mut on_frame, &desktop_err);
            desktop_err
        })?;

        let is_scan_request =
            method == Method::POST && uri_path_only(&uri) == "/admin/v1/studio/scan-models";
        let scan_dir_candidate = if is_scan_request {
            serde_json::from_slice::<ScanModelsRequest>(&req.body)
                .ok()
                .map(|r| r.dir)
        } else {
            None
        };

        let mut builder = Request::builder().method(method).uri(&uri);
        for (k, v) in &req.headers {
            let lower = k.trim().to_ascii_lowercase();
            if is_hop_by_hop_header(&lower) {
                continue;
            }
            if let (Ok(name), Ok(val)) = (
                HeaderName::from_bytes(lower.as_bytes()),
                HeaderValue::from_str(v),
            ) {
                builder = builder.header(name, val);
            }
        }

        let http_req = builder.body(Body::from(req.body)).map_err(|err| {
            let desktop_err = DesktopError::HttpIpc {
                code: "invalid_request",
                message: format!("failed to build local HTTP request: {err}"),
            };
            emit_error_frame(&mut on_frame, &desktop_err);
            desktop_err
        })?;

        let response = tokio::select! {
            biased;
            _ = &mut abort_rx => {
                let _ = on_frame(HttpIpcFrame::End);
                return Ok(());
            }
            res = self.router.clone().oneshot(http_req) => {
                match res {
                    Ok(resp) => resp,
                    Err(err) => {
                        let desktop_err = DesktopError::HttpIpc {
                            code: "local_router_failed",
                            message: format!("in-process router failed: {err}"),
                        };
                        emit_error_frame(&mut on_frame, &desktop_err);
                        return Err(desktop_err);
                    }
                }
            }
        };

        let status = response.status().as_u16();
        if status == 200
            && let Some(dir) = scan_dir_candidate
        {
            self.record_scan_dir(&dir);
        }

        let resp_headers = collect_header_pairs(response.headers());
        on_frame(HttpIpcFrame::Head {
            status,
            headers: resp_headers,
        })?;

        let mut stream = response.into_body().into_data_stream();
        loop {
            tokio::select! {
                biased;
                _ = &mut abort_rx => {
                    drop(stream);
                    let _ = on_frame(HttpIpcFrame::End);
                    return Ok(());
                }
                next_chunk = stream.next() => {
                    match next_chunk {
                        Some(Ok(bytes)) => {
                            if !bytes.is_empty() {
                                on_frame(HttpIpcFrame::Chunk {
                                    data: bytes.to_vec(),
                                })?;
                            }
                        }
                        Some(Err(err)) => {
                            let desktop_err = DesktopError::HttpIpc {
                                code: "local_stream_error",
                                message: format!("failed to read local response chunk: {err}"),
                            };
                            emit_error_frame(&mut on_frame, &desktop_err);
                            return Err(desktop_err);
                        }
                        None => {
                            on_frame(HttpIpcFrame::End)?;
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    async fn execute_remote<F>(
        &self,
        req: HttpIpcRequest,
        uri: String,
        base_url: &str,
        mut abort_rx: oneshot::Receiver<()>,
        mut on_frame: F,
    ) -> Result<(), DesktopError>
    where
        F: FnMut(HttpIpcFrame) -> Result<(), DesktopError> + Send,
    {
        let method = reqwest::Method::from_bytes(req.method.trim().as_bytes()).map_err(|err| {
            let desktop_err = DesktopError::HttpIpc {
                code: "invalid_method",
                message: format!("invalid HTTP method '{}': {err}", req.method),
            };
            emit_error_frame(&mut on_frame, &desktop_err);
            desktop_err
        })?;

        let full_url = format!("{base_url}{uri}");
        let mut header_map = reqwest::header::HeaderMap::new();
        let mut has_auth = false;

        for (k, v) in &req.headers {
            let lower = k.trim().to_ascii_lowercase();
            if is_hop_by_hop_header(&lower) {
                continue;
            }
            if lower == AUTHORIZATION.as_str() {
                has_auth = true;
            }
            if let (Ok(name), Ok(val)) = (
                reqwest::header::HeaderName::from_bytes(lower.as_bytes()),
                reqwest::header::HeaderValue::from_str(v),
            ) {
                header_map.insert(name, val);
            }
        }

        let mut builder = self.http_client.request(method, &full_url).headers(header_map);
        if !has_auth
            && let Some(key) = self.read_remote_api_key()
        {
            builder = builder.bearer_auth(key);
        }
        if !req.body.is_empty() {
            builder = builder.body(req.body);
        }

        let response = tokio::select! {
            biased;
            _ = &mut abort_rx => {
                let _ = on_frame(HttpIpcFrame::End);
                return Ok(());
            }
            res = builder.send() => {
                match res {
                    Ok(resp) => resp,
                    Err(err) => {
                        let desktop_err = classify_remote_request_error(&err);
                        emit_error_frame(&mut on_frame, &desktop_err);
                        return Err(desktop_err);
                    }
                }
            }
        };

        let status = response.status().as_u16();
        let resp_headers = response
            .headers()
            .iter()
            .filter_map(|(k, v)| {
                v.to_str()
                    .ok()
                    .map(|val| (k.as_str().to_owned(), val.to_owned()))
            })
            .collect();

        on_frame(HttpIpcFrame::Head {
            status,
            headers: resp_headers,
        })?;

        let mut stream = response.bytes_stream();
        loop {
            tokio::select! {
                biased;
                _ = &mut abort_rx => {
                    drop(stream);
                    let _ = on_frame(HttpIpcFrame::End);
                    return Ok(());
                }
                next_chunk = stream.next() => {
                    match next_chunk {
                        Some(Ok(bytes)) => {
                            if !bytes.is_empty() {
                                on_frame(HttpIpcFrame::Chunk {
                                    data: bytes.to_vec(),
                                })?;
                            }
                        }
                        Some(Err(err)) => {
                            let desktop_err = DesktopError::HttpIpc {
                                code: "remote_stream_error",
                                message: format!("failed to read remote stream chunk: {err}"),
                            };
                            emit_error_frame(&mut on_frame, &desktop_err);
                            return Err(desktop_err);
                        }
                        None => {
                            on_frame(HttpIpcFrame::End)?;
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    fn record_scan_dir(&self, dir: &str) {
        if let Err(err) = self.update_preferences(|next| {
            record_recent_scan_dir(next, dir);
            Ok(())
        }) {
            tracing::warn!(error = %err, "failed to persist recent_scan_dirs to studio.toml");
        }
    }

    fn update_preferences(
        &self,
        mutate: impl FnOnce(&mut DesktopPreferences) -> Result<(), DesktopError>,
    ) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences_with(mutate, |_, ()| {})
    }

    /// Atomically reads, mutates, persists to `studio.toml`, and commits in-memory preferences
    /// under a single `RwLock` write guard to prevent TOCTOU lost updates.
    fn update_preferences_with<R>(
        &self,
        mutate: impl FnOnce(&mut DesktopPreferences) -> Result<R, DesktopError>,
        on_committed: impl FnOnce(&DesktopPreferences, R),
    ) -> Result<DesktopPreferences, DesktopError> {
        let mut guard = match self.preferences.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut next = guard.clone();
        let outcome = mutate(&mut next)?;
        save_preferences(&self.config_path, &next)?;
        *guard = next.clone();
        on_committed(&next, outcome);
        Ok(next)
    }

    fn read_remote_api_key(&self) -> Option<String> {
        match self.remote_api_key.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn write_remote_api_key(&self, key: Option<String>) {
        match self.remote_api_key.write() {
            Ok(mut guard) => *guard = key,
            Err(poisoned) => *poisoned.into_inner() = key,
        }
    }
}

fn validate_relative_uri(raw: &str) -> Result<String, DesktopError> {
    if raw.is_empty()
        || raw.contains('\r')
        || raw.contains('\n')
        || raw.contains('\0')
        || !raw.starts_with('/')
        || raw.starts_with("//")
    {
        return Err(DesktopError::HttpIpc {
            code: "invalid_uri",
            message: format!("IPC URI must be a relative path starting with '/': {raw}"),
        });
    }
    let path_part = uri_path_only(raw);
    if path_part.contains("://") {
        return Err(DesktopError::HttpIpc {
            code: "invalid_uri",
            message: format!("IPC URI cannot contain an absolute scheme: {raw}"),
        });
    }
    Ok(raw.to_owned())
}

fn uri_path_only(uri: &str) -> &str {
    uri.split('?').next().unwrap_or(uri)
}

fn is_hop_by_hop_header(lower: &str) -> bool {
    lower == HOST.as_str()
        || lower == CONTENT_LENGTH.as_str()
        || lower == CONNECTION.as_str()
        || lower == TRANSFER_ENCODING.as_str()
}

fn collect_header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(k, v)| {
            v.to_str()
                .ok()
                .map(|val| (k.as_str().to_owned(), val.to_owned()))
        })
        .collect()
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

fn classify_remote_request_error(err: &reqwest::Error) -> DesktopError {
    let detail = format_error_chain(err);
    let lower = detail.to_ascii_lowercase();
    if err.is_timeout() {
        DesktopError::HttpIpc {
            code: "remote_timeout",
            message: format!(
                "Remote daemon request timed out — verify server responsiveness and network latency ({detail})"
            ),
        }
    } else if lower.contains("tls")
        || lower.contains("certificate")
        || lower.contains("handshake")
    {
        DesktopError::HttpIpc {
            code: "remote_tls_error",
            message: format!(
                "TLS handshake/certificate error connecting to remote daemon ({detail})"
            ),
        }
    } else if err.is_connect() {
        DesktopError::HttpIpc {
            code: "remote_unreachable",
            message: format!(
                "Cannot connect to remote daemon — check host, port, and firewall ({detail})"
            ),
        }
    } else {
        DesktopError::HttpIpc {
            code: "remote_request_failed",
            message: format!("remote daemon request failed: {detail}"),
        }
    }
}

fn emit_error_frame<F>(on_frame: &mut F, err: &DesktopError)
where
    F: FnMut(HttpIpcFrame) -> Result<(), DesktopError>,
{
    let _ = on_frame(HttpIpcFrame::Error {
        code: err.code().to_owned(),
        message: err.to_string(),
    });
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use prism_engine::facade::InProcessEngine;
    use prism_protocol::{AccelBackend, HardwareConfig};
    use prism_server::adapter::http::AppState;
    use prism_server::infra::enterprise::EnterpriseRuntime;

    use super::DesktopGateway;
    use crate::studio_config::{ThemePreference, load_preferences};

    #[test]
    fn concurrent_preference_updates_do_not_overwrite_each_other()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg_path = tmp.path().join("studio.toml");
        let engine = InProcessEngine::initialize(HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            ..HardwareConfig::default()
        })?;
        let enterprise = EnterpriseRuntime::disabled_or_default(4);
        let state = AppState::with_enterprise(engine.pool(), 4, 16, 5_000, enterprise);
        let gateway = Arc::new(DesktopGateway::new(state, cfg_path.clone())?);

        let barrier = Arc::new(Barrier::new(4));
        let gw1 = Arc::clone(&gateway);
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            gw1.set_theme(ThemePreference::Dark)
        });

        let gw2 = Arc::clone(&gateway);
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            b2.wait();
            gw2.set_auto_start_http(true)
        });

        let gw3 = Arc::clone(&gateway);
        let b3 = Arc::clone(&barrier);
        let t3 = std::thread::spawn(move || {
            b3.wait();
            gw3.set_local_http_listen("127.0.0.1:18999".to_owned())
        });

        let gw4 = Arc::clone(&gateway);
        let b4 = Arc::clone(&barrier);
        let t4 = std::thread::spawn(move || {
            b4.wait();
            gw4.record_scan_dir("/tmp/concurrent-scan-dir");
        });

        t1.join().map_err(|_| "theme thread panicked")??;
        t2.join().map_err(|_| "auto_start thread panicked")??;
        t3.join().map_err(|_| "listen thread panicked")??;
        t4.join().map_err(|_| "scan thread panicked")?;

        let mem = gateway.preferences();
        let disk = load_preferences(&cfg_path)?;
        assert_eq!(mem, disk);
        assert_eq!(disk.theme, ThemePreference::Dark);
        assert!(disk.auto_start_http);
        assert_eq!(disk.local_http_listen, "127.0.0.1:18999");
        assert_eq!(disk.recent_scan_dirs, vec!["/tmp/concurrent-scan-dir"]);
        Ok(())
    }
}
