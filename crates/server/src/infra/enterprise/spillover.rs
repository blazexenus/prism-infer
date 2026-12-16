//! Minimal `Local-First` failover spillover switch (disabled by default, framework-agnostic).
//!
//! Only activates when `enterprise.spillover.enabled == true`, the local queue is saturated
//! or an `on_demand` model misses its wake window, `no_disk_cache == false`, and ZERO
//! response bytes have been sent to the client. Confidential (`no_disk_cache == true`) requests
//! are strictly Fail-Closed (`403 Forbidden`) and never leave the host.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use futures::{Stream, StreamExt};
use prism_engine::loader::pull::ensure_rustls_provider;
use prism_engine::policy::pii::{RedactSession, RedactStreamRestorer};
use prism_protocol::SpilloverConfig;

use crate::domain::{ServerError, SpilloverSnapshot, SpilloverTrigger};

#[derive(Debug, Default)]
struct SpilloverStats {
    requests_forwarded: AtomicU64,
    requests_rejected_confidential: AtomicU64,
    requests_failed: AtomicU64,
}

/// Framework-agnostic upstream response body produced by [`SpilloverClient`].
pub enum SpilloverBody {
    Bytes(Vec<u8>),
    Stream(Pin<Box<dyn Stream<Item = Result<Vec<u8>, std::io::Error>> + Send>>),
}

/// Framework-agnostic upstream response forwarded from spillover endpoint.
pub struct SpilloverForwarded {
    pub status_code: u16,
    pub content_type: String,
    pub body: SpilloverBody,
}

/// Single-upstream fallback forwarder initialized with an optional pre-resolved API key.
/// Never calls `std::env::var` inside library code; secrets are injected from CLI bootstrap.
#[derive(Debug, Clone)]
pub struct SpilloverClient {
    config: SpilloverConfig,
    api_key: Option<String>,
    client: Arc<OnceLock<Result<reqwest::Client, String>>>,
    stats: Arc<SpilloverStats>,
}

impl SpilloverClient {
    #[must_use]
    pub fn new(config: SpilloverConfig, api_key: Option<String>) -> Self {
        Self {
            config,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            client: Arc::new(OnceLock::new()),
            stats: Arc::new(SpilloverStats::default()),
        }
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.config.enabled && !self.config.base_url.trim().is_empty()
    }

    fn http_client(&self) -> Result<&reqwest::Client, String> {
        let res = self.client.get_or_init(|| {
            ensure_rustls_provider();
            reqwest::Client::builder()
                .timeout(Duration::from_millis(self.config.timeout_ms.max(100)))
                .build()
                .map_err(|e| format!("failed to build spillover HTTP client: {e}"))
        });
        res.as_ref().map_err(Clone::clone)
    }

    /// Evaluates spillover eligibility and either:
    /// - returns `Ok(None)` when spillover is disabled or first byte was already sent;
    /// - returns `Err(ServerError::SpilloverBlocked { status_code: 403, .. })` when `no_disk_cache == true`;
    /// - forwards `raw_json_body` to the single configured `base_url` and returns `Ok(Some(SpilloverForwarded))`.
    pub async fn try_forward(
        &self,
        trigger: SpilloverTrigger,
        no_disk_cache: bool,
        first_byte_sent: bool,
        endpoint_path: &str,
        raw_json_body: &[u8],
        is_anthropic: bool,
    ) -> Result<Option<SpilloverForwarded>, ServerError> {
        self.try_forward_with_pii(
            trigger,
            no_disk_cache,
            first_byte_sent,
            endpoint_path,
            raw_json_body,
            is_anthropic,
            None,
        )
        .await
    }

    /// Evaluates spillover eligibility, streams SSE upstream responses without full buffering,
    /// and restores `[[PII_...]]` placeholders via `pii_session` before returning to the adapter.
    #[expect(clippy::too_many_arguments)]
    pub async fn try_forward_with_pii(
        &self,
        trigger: SpilloverTrigger,
        no_disk_cache: bool,
        first_byte_sent: bool,
        endpoint_path: &str,
        raw_json_body: &[u8],
        is_anthropic: bool,
        pii_session: Option<RedactSession>,
    ) -> Result<Option<SpilloverForwarded>, ServerError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        if no_disk_cache {
            self.stats
                .requests_rejected_confidential
                .fetch_add(1, Ordering::Relaxed);
            return Err(ServerError::SpilloverBlocked {
                status_code: 403,
                kind: "confidential_policy_error",
                code: "confidential_spillover_blocked",
                message: "confidential request (no_disk_cache=true) is blocked from external spillover"
                    .to_owned(),
            });
        }
        if first_byte_sent {
            return Ok(None);
        }

        let client = match self.http_client() {
            Ok(c) => c,
            Err(msg) => {
                self.stats.requests_failed.fetch_add(1, Ordering::Relaxed);
                return Err(ServerError::SpilloverBlocked {
                    status_code: 502,
                    kind: "spillover_error",
                    code: "spillover_client_error",
                    message: msg,
                });
            }
        };

        let base = self.config.base_url.trim().trim_end_matches('/');
        let path = endpoint_path.trim_start_matches('/');
        let target_url = format!("{base}/{path}");

        let mut req = client
            .post(&target_url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(raw_json_body.to_vec());
        if let Some(key) = &self.api_key {
            if is_anthropic {
                req = req.header("x-api-key", key);
            }
            req = req.bearer_auth(key);
        }

        let trigger_label = match trigger {
            SpilloverTrigger::QueueSaturated => "queue_saturated",
            SpilloverTrigger::WakeWindowTimeout => "wake_timeout",
        };
        tracing::info!(
            trigger = trigger_label,
            endpoint = endpoint_path,
            "forwarding non-confidential request to spillover endpoint"
        );

        let upstream = match req.send().await {
            Ok(r) => r,
            Err(err) => {
                self.stats.requests_failed.fetch_add(1, Ordering::Relaxed);
                return Err(ServerError::SpilloverBlocked {
                    status_code: 502,
                    kind: "spillover_error",
                    code: "spillover_upstream_unreachable",
                    message: format!("spillover request failed: {err}"),
                });
            }
        };

        let status_code = upstream.status().as_u16();
        let content_type = upstream
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_owned();
        let is_sse = content_type
            .to_ascii_lowercase()
            .contains("text/event-stream");
        let active_session = pii_session.filter(RedactSession::has_redactions);

        let body = if is_sse {
            let raw_stream = upstream
                .bytes_stream()
                .map(|res| res.map(|chunk| chunk.to_vec()));
            if let Some(sess) = active_session {
                SpilloverBody::Stream(Box::pin(build_pii_restoring_sse_stream(
                    raw_stream,
                    Arc::new(sess),
                )))
            } else {
                SpilloverBody::Stream(Box::pin(
                    raw_stream.map(|res| res.map_err(std::io::Error::other)),
                ))
            }
        } else {
            let bytes = match upstream.bytes().await {
                Ok(b) => b,
                Err(err) => {
                    self.stats.requests_failed.fetch_add(1, Ordering::Relaxed);
                    return Err(ServerError::SpilloverBlocked {
                        status_code: 502,
                        kind: "spillover_error",
                        code: "spillover_upstream_read_failed",
                        message: format!("spillover response read failed: {err}"),
                    });
                }
            };
            if let Some(sess) = active_session {
                SpilloverBody::Bytes(restore_json_or_text_bytes(&bytes, &sess))
            } else {
                SpilloverBody::Bytes(bytes.to_vec())
            }
        };

        self.stats
            .requests_forwarded
            .fetch_add(1, Ordering::Relaxed);
        Ok(Some(SpilloverForwarded {
            status_code,
            content_type,
            body,
        }))
    }

    #[must_use]
    pub fn snapshot(&self) -> SpilloverSnapshot {
        SpilloverSnapshot {
            enabled: self.is_enabled(),
            requests_forwarded: self.stats.requests_forwarded.load(Ordering::Relaxed),
            requests_rejected_confidential: self
                .stats
                .requests_rejected_confidential
                .load(Ordering::Relaxed),
            requests_failed: self.stats.requests_failed.load(Ordering::Relaxed),
        }
    }
}

fn restore_json_or_text_bytes(raw: &[u8], sess: &RedactSession) -> Vec<u8> {
    if let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(raw) {
        restore_json_value_strings(&mut val, sess);
        if let Ok(encoded) = serde_json::to_vec(&val) {
            return encoded;
        }
    }
    sess.restore_text(&String::from_utf8_lossy(raw)).into_bytes()
}

fn restore_json_value_strings(val: &mut serde_json::Value, sess: &RedactSession) {
    match val {
        serde_json::Value::String(s) => *s = sess.restore_text(s),
        serde_json::Value::Array(arr) => {
            for item in arr {
                restore_json_value_strings(item, sess);
            }
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if !matches!(k.as_str(), "id" | "model" | "object" | "type" | "role") {
                    restore_json_value_strings(v, sess);
                }
            }
        }
        _ => {}
    }
}

fn restore_json_value_streaming(
    val: &mut serde_json::Value,
    path: &str,
    restorers: &mut HashMap<String, RedactStreamRestorer>,
    sess: &RedactSession,
) {
    match val {
        serde_json::Value::String(s) => {
            let restorer = restorers.entry(path.to_owned()).or_default();
            *s = restorer.push(s, sess);
        }
        serde_json::Value::Array(arr) => {
            for (idx, item) in arr.iter_mut().enumerate() {
                let child_path = format!("{path}[{idx}]");
                restore_json_value_streaming(item, &child_path, restorers, sess);
            }
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if !matches!(k.as_str(), "id" | "model" | "object" | "type" | "role") {
                    let child_path = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    restore_json_value_streaming(v, &child_path, restorers, sess);
                }
            }
        }
        _ => {}
    }
}

struct SsePiiState {
    upstream: Pin<Box<dyn Stream<Item = Result<Vec<u8>, reqwest::Error>> + Send>>,
    raw_buf: Vec<u8>,
    restorers: HashMap<String, RedactStreamRestorer>,
    session: Arc<RedactSession>,
    done: bool,
}

fn process_sse_line(
    line_with_ending: &str,
    restorers: &mut HashMap<String, RedactStreamRestorer>,
    sess: &RedactSession,
) -> String {
    let (line, ending) = if let Some(stripped) = line_with_ending.strip_suffix("\r\n") {
        (stripped, "\r\n")
    } else if let Some(stripped) = line_with_ending.strip_suffix('\n') {
        (stripped, "\n")
    } else {
        (line_with_ending, "")
    };
    if let Some(after_data) = line.strip_prefix("data:") {
        let trimmed = after_data.trim_start();
        if trimmed == "[DONE]" {
            return format!("data: [DONE]{ending}");
        }
        if let Ok(mut val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            restore_json_value_streaming(&mut val, "", restorers, sess);
            if let Ok(serialized) = serde_json::to_string(&val) {
                return format!("data: {serialized}{ending}");
            }
        }
        return format!("data: {}{ending}", sess.restore_text(trimmed));
    }
    line_with_ending.to_owned()
}

fn build_pii_restoring_sse_stream(
    upstream: impl Stream<Item = Result<Vec<u8>, reqwest::Error>> + Send + 'static,
    session: Arc<RedactSession>,
) -> impl Stream<Item = Result<Vec<u8>, std::io::Error>> + Send + 'static {
    let state = SsePiiState {
        upstream: Box::pin(upstream),
        raw_buf: Vec::new(),
        restorers: HashMap::new(),
        session,
        done: false,
    };
    futures::stream::unfold(state, |mut st| async move {
        if st.done {
            return None;
        }
        loop {
            let mut out = String::new();
            while let Some(nl_pos) = st.raw_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = st.raw_buf.drain(..=nl_pos).collect();
                let line_str = String::from_utf8_lossy(&line_bytes);
                out.push_str(&process_sse_line(&line_str, &mut st.restorers, &st.session));
            }
            if !out.is_empty() {
                return Some((Ok(out.into_bytes()), st));
            }
            match st.upstream.next().await {
                Some(Ok(chunk)) => {
                    st.raw_buf.extend_from_slice(&chunk);
                }
                Some(Err(err)) => {
                    st.done = true;
                    return Some((Err(std::io::Error::other(err)), st));
                }
                None => {
                    st.done = true;
                    if !st.raw_buf.is_empty() {
                        let tail_raw = String::from_utf8_lossy(&st.raw_buf).into_owned();
                        st.raw_buf.clear();
                        let processed =
                            process_sse_line(&tail_raw, &mut st.restorers, &st.session);
                        if !processed.is_empty() {
                            return Some((Ok(processed.into_bytes()), st));
                        }
                    }
                    return None;
                }
            }
        }
    })
}
