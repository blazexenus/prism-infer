//! Streaming confidential-zeroization DropGuard, audit header helpers, and spillover quota tracking.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use futures::Stream;
use prism_engine::runtime::pool::ModelPool;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_protocol::ExactCacheStatus;

use crate::infra::enterprise::api_keys::ApiKeyLease;
use crate::infra::enterprise::spillover::{SpilloverBody, SpilloverForwarded};
use crate::infra::enterprise::{
    HEADER_PRISM_CACHE_STATUS, HEADER_PRISM_DISK_WRITE_BYTES, HEADER_PRISM_ZEROIZED,
};

/// Audit value emitted for `X-Prism-Disk-Write-Bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiskWriteAuditValue {
    Exact(u64),
    Streaming,
}

impl DiskWriteAuditValue {
    fn header_value(self) -> Option<HeaderValue> {
        match self {
            Self::Exact(bytes) => HeaderValue::from_str(&bytes.to_string()).ok(),
            Self::Streaming => Some(HeaderValue::from_static("streaming")),
        }
    }
}

/// Attaches `X-Prism-Zeroized`, `X-Prism-Disk-Write-Bytes` (when `audit_headers == true`),
/// and `X-Prism-Cache-Status` (`HIT|MISS|BYPASS`) onto an inference response.
pub(crate) fn attach_inference_headers(
    resp: &mut Response,
    audit_headers: bool,
    zeroized: bool,
    disk_write: DiskWriteAuditValue,
    cache_status: ExactCacheStatus,
) {
    if audit_headers {
        let zero_val = if zeroized {
            HeaderValue::from_static("true")
        } else {
            HeaderValue::from_static("false")
        };
        resp.headers_mut().insert(HEADER_PRISM_ZEROIZED, zero_val);
        if let Some(bytes_val) = disk_write.header_value() {
            resp.headers_mut()
                .insert(HEADER_PRISM_DISK_WRITE_BYTES, bytes_val);
        }
    }
    resp.headers_mut().insert(
        HEADER_PRISM_CACHE_STATUS,
        HeaderValue::from_static(cache_status.as_str()),
    );
}

/// Attaches audit headers onto an SSE streaming response (`0` when confidential, `streaming` otherwise).
pub(crate) fn attach_streaming_inference_headers(
    resp: &mut Response,
    audit_headers: bool,
    no_disk_cache: bool,
    cache_status: ExactCacheStatus,
) {
    let disk_write = if no_disk_cache {
        DiskWriteAuditValue::Exact(0)
    } else {
        DiskWriteAuditValue::Streaming
    };
    attach_inference_headers(resp, audit_headers, no_disk_cache, disk_write, cache_status);
}

/// RAII DropGuard ensuring confidential (`no_disk_cache == true`) streaming request buffers
/// are physically zeroized on normal completion, SSE disconnect cancellation, or panic unwind.
pub(crate) struct ConfidentialStreamDropGuard {
    pool: Arc<ModelPool>,
    no_disk_cache: bool,
    cache_salt: String,
    pub(crate) messages: Vec<ChatMessageInput>,
    extra_buffers: Vec<Vec<u8>>,
}

impl ConfidentialStreamDropGuard {
    pub(crate) fn new(
        pool: Arc<ModelPool>,
        no_disk_cache: bool,
        cache_salt: String,
        messages: Vec<ChatMessageInput>,
        extra_buffers: Vec<Vec<u8>>,
    ) -> Self {
        Self {
            pool,
            no_disk_cache,
            cache_salt,
            messages,
            extra_buffers,
        }
    }

    pub(crate) fn push_sensitive_text(&mut self, text: String) {
        if self.no_disk_cache && !text.is_empty() {
            self.extra_buffers.push(text.into_bytes());
        }
    }
}

impl Drop for ConfidentialStreamDropGuard {
    fn drop(&mut self) {
        if !self.no_disk_cache {
            return;
        }
        let dev = self.pool.device();
        for msg in &mut self.messages {
            let mut raw = std::mem::take(&mut msg.content).into_bytes();
            dev.secure_zero_bytes(&mut raw);
        }
        for buf in &mut self.extra_buffers {
            dev.secure_zero_bytes(buf);
        }
        if self.cache_salt.starts_with("anon:") {
            self.pool.radix().purge_salt(&self.cache_salt);
        }
    }
}

/// Extracts token usage from JSON spillover or cached payloads (`OpenAI`, `Anthropic`, `Responses`).
#[must_use]
pub(crate) fn extract_spillover_total_tokens(body: &[u8]) -> u64 {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return 0;
    };
    extract_usage_tokens_from_value(&val).unwrap_or(0)
}

fn extract_usage_tokens_from_value(val: &serde_json::Value) -> Option<u64> {
    let usage = val
        .get("usage")
        .or_else(|| val.get("response").and_then(|r| r.get("usage")))?;
    if let Some(total) = usage.get("total_tokens").and_then(serde_json::Value::as_u64) {
        return Some(total);
    }
    let anthropic_input = usage.get("input_tokens").and_then(serde_json::Value::as_u64).map(|i| {
        let cc = usage
            .get("cache_creation_input_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let cr = usage
            .get("cache_read_input_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        i.saturating_add(cc).saturating_add(cr)
    });
    let prompt = usage
        .get("prompt_tokens")
        .and_then(serde_json::Value::as_u64)
        .or(anthropic_input);
    let completion = usage
        .get("completion_tokens")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| usage.get("output_tokens").and_then(serde_json::Value::as_u64));
    match (prompt, completion) {
        (Some(p), Some(c)) => Some(p.saturating_add(c)),
        (Some(p), None) => Some(p),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

struct SpilloverQuotaStream {
    inner: Pin<Box<dyn Stream<Item = Result<Vec<u8>, std::io::Error>> + Send>>,
    lease: Option<ApiKeyLease>,
    line_buf: Vec<u8>,
    observed_input_tokens: u64,
    observed_output_tokens: u64,
    observed_total_tokens: Option<u64>,
    fallback_bytes: usize,
    is_success: bool,
    recorded: bool,
}

impl SpilloverQuotaStream {
    fn new(
        inner: Pin<Box<dyn Stream<Item = Result<Vec<u8>, std::io::Error>> + Send>>,
        lease: ApiKeyLease,
        is_success: bool,
    ) -> Self {
        Self {
            inner,
            lease: Some(lease),
            line_buf: Vec::new(),
            observed_input_tokens: 0,
            observed_output_tokens: 0,
            observed_total_tokens: None,
            fallback_bytes: 0,
            is_success,
            recorded: false,
        }
    }

    fn inspect_chunk(&mut self, chunk: &[u8]) {
        const MAX_LINE_BUF_BYTES: usize = 256 * 1024;
        self.fallback_bytes = self.fallback_bytes.saturating_add(chunk.len());
        self.line_buf.extend_from_slice(chunk);
        while let Some(nl_pos) = self.line_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.line_buf.drain(..=nl_pos).collect();
            self.inspect_sse_line(&line_bytes);
        }
        if self.line_buf.len() > MAX_LINE_BUF_BYTES {
            self.line_buf.clear();
        }
    }

    fn inspect_sse_line(&mut self, line_bytes: &[u8]) {
        let Ok(raw_line) = std::str::from_utf8(line_bytes) else {
            return;
        };
        let line = raw_line.trim();
        let Some(after_data) = line.strip_prefix("data:") else {
            return;
        };
        let payload = after_data.trim_start();
        if payload.is_empty() || payload == "[DONE]" {
            return;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
            return;
        };
        if let Some(total) = extract_usage_tokens_from_value(&val) {
            self.observed_total_tokens = Some(
                self.observed_total_tokens
                    .map_or(total, |prev| prev.max(total)),
            );
        }
        if let Some(msg_input) = val
            .get("message")
            .and_then(|m| m.get("usage"))
            .and_then(|u| u.get("input_tokens"))
            .and_then(serde_json::Value::as_u64)
        {
            self.observed_input_tokens = self.observed_input_tokens.max(msg_input);
        }
        if let Some(delta_out) = val
            .get("usage")
            .and_then(|u| u.get("output_tokens"))
            .and_then(serde_json::Value::as_u64)
        {
            self.observed_output_tokens = self.observed_output_tokens.max(delta_out);
        }
    }

    fn flush_record(&mut self) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        if !self.line_buf.is_empty() {
            let tail = std::mem::take(&mut self.line_buf);
            self.inspect_sse_line(&tail);
        }
        if let Some(lease) = self.lease.take() {
            let sum_parts = self
                .observed_input_tokens
                .saturating_add(self.observed_output_tokens);
            let tokens = self
                .observed_total_tokens
                .map_or(sum_parts, |total| total.max(sum_parts));
            let final_tokens = if tokens > 0 {
                tokens
            } else if self.is_success && self.fallback_bytes > 0 {
                (self.fallback_bytes as u64 / 4).max(1)
            } else {
                0
            };
            lease.record_tokens(final_tokens);
        }
    }
}

impl Stream for SpilloverQuotaStream {
    type Item = Result<Vec<u8>, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = Pin::new(&mut self.inner).poll_next(cx);
        match &poll {
            Poll::Ready(Some(Ok(chunk))) => self.inspect_chunk(chunk),
            Poll::Ready(None) => self.flush_record(),
            _ => {}
        }
        poll
    }
}

impl Drop for SpilloverQuotaStream {
    fn drop(&mut self) {
        self.flush_record();
    }
}

pub(crate) fn spillover_forwarded_to_response_with_quota(
    fwd: SpilloverForwarded,
    outbound_json: &[u8],
    api_key_lease: Option<ApiKeyLease>,
) -> Response {
    let status = StatusCode::from_u16(fwd.status_code).unwrap_or(StatusCode::BAD_GATEWAY);
    let is_success = status.is_success();
    let body = match fwd.body {
        SpilloverBody::Bytes(bytes) => {
            if let Some(lease) = api_key_lease {
                let parsed = extract_spillover_total_tokens(&bytes);
                let tokens = if parsed > 0 {
                    parsed
                } else if is_success {
                    ((outbound_json.len().saturating_add(bytes.len()) / 4) as u64).max(1)
                } else {
                    0
                };
                lease.record_tokens(tokens);
            }
            Body::from(bytes)
        }
        SpilloverBody::Stream(stream) => match api_key_lease {
            Some(lease) => Body::from_stream(SpilloverQuotaStream::new(stream, lease, is_success)),
            None => Body::from_stream(stream),
        },
    };
    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    if let Ok(val) = HeaderValue::from_str(&fwd.content_type) {
        resp.headers_mut().insert(header::CONTENT_TYPE, val);
    }
    resp.headers_mut()
        .insert("x-prism-spillover", HeaderValue::from_static("true"));
    resp
}
