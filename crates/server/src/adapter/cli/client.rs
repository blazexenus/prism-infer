//! Strongly typed HTTP client and cross-chunk UTF-8 safe SSE parser for `prism` CLI.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use prism_engine::loader::pull::ensure_rustls_provider;
use prism_protocol::{ReconcileModelState, ReconcileModelTarget};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;

use crate::domain::{ApiErrorEnvelope, DevicesHealthzResponse, UnloadModelResponse};

use super::CliError;
use super::client_dto::{
    ChatChunkDto, ChatClientRequest, ChatClientResponse, ClientEnvelopeHeaders, EmbedClientRequest,
    EmbedClientResponse, HealthzClientDto, ModelsListClientDto, RerankClientRequest,
    RerankClientResponse, StreamChatSummary, StreamDelta, TopologyClientDto,
};
use super::format::daemon_unreachable_message;

const STREAM_POLL_INTERVAL_MS: u64 = 20;
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 15;

/// Incremental UTF-8 byte decoder buffering partial multi-byte codepoints across TCP chunks.
#[derive(Debug, Default)]
pub struct Utf8ChunkBuffer {
    pending: Vec<u8>,
}

impl Utf8ChunkBuffer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        self.drain(false)
    }

    pub fn finish(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, final_flush: bool) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            let skip = bad_len.min(self.pending.len());
                            self.pending.drain(..skip);
                        }
                        None => {
                            if final_flush && !self.pending.is_empty() {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

/// Cross-chunk SSE event parser backed by [`Utf8ChunkBuffer`].
#[derive(Debug, Default)]
pub struct SseDecoder {
    utf8: Utf8ChunkBuffer,
    line_buf: String,
    event_name: Option<String>,
    data_lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

impl SseDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_chunk(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        let text = self.utf8.push(bytes);
        self.line_buf.push_str(&text);
        self.drain_lines(false)
    }

    pub fn finish(&mut self) -> Vec<SseEvent> {
        let tail = self.utf8.finish();
        self.line_buf.push_str(&tail);
        self.drain_lines(true)
    }

    fn drain_lines(&mut self, flush_eof: bool) -> Vec<SseEvent> {
        let mut events = Vec::new();
        while let Some(pos) = self.line_buf.find('\n') {
            let mut line = self.line_buf[..pos].to_owned();
            self.line_buf.drain(..=pos);
            if line.ends_with('\r') {
                line.pop();
            }
            self.process_line(&line, &mut events);
        }
        if flush_eof && !self.line_buf.is_empty() {
            let mut line = std::mem::take(&mut self.line_buf);
            if line.ends_with('\r') {
                line.pop();
            }
            self.process_line(&line, &mut events);
        }
        if flush_eof && !self.data_lines.is_empty() {
            self.flush_event(&mut events);
        }
        events
    }

    fn process_line(&mut self, line: &str, events: &mut Vec<SseEvent>) {
        if line.is_empty() {
            self.flush_event(events);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.event_name = Some(rest.trim_start().to_owned());
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.data_lines.push(rest.trim_start().to_owned());
        }
    }

    fn flush_event(&mut self, events: &mut Vec<SseEvent>) {
        if self.data_lines.is_empty() && self.event_name.is_none() {
            return;
        }
        let data = self.data_lines.join("\n");
        let event = self.event_name.take();
        self.data_lines.clear();
        events.push(SseEvent { event, data });
    }
}

/// Typed HTTP client for `prism` daemon endpoints.
#[derive(Debug, Clone)]
pub struct PrismHttpClient {
    base_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

impl PrismHttpClient {
    pub fn new(
        base_url: String,
        api_key: Option<String>,
        timeout_secs: u64,
    ) -> Result<Self, CliError> {
        ensure_rustls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
            .read_timeout(Duration::from_secs(timeout_secs.max(1)))
            .build()?;
        Ok(Self {
            base_url,
            api_key,
            client,
        })
    }

    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }

    fn base_headers(&self, envelope: Option<&ClientEnvelopeHeaders>) -> Result<HeaderMap, CliError> {
        let mut headers = HeaderMap::new();
        if let Some(key) = self.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
            let mut val = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|e| CliError::usage(format!("invalid API key header: {e}")))?;
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
        }
        if let Some(env) = envelope {
            if let Some(salt) = env.cache_salt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let val = HeaderValue::from_str(salt)
                    .map_err(|e| CliError::usage(format!("invalid cache salt header: {e}")))?;
                headers.insert(HeaderName::from_static("x-prism-cache-salt"), val);
            }
            if env.no_disk_cache {
                headers.insert(
                    HeaderName::from_static("x-prism-no-disk-cache"),
                    HeaderValue::from_static("true"),
                );
            }
        }
        Ok(headers)
    }

    fn map_send_err(&self, err: reqwest::Error) -> CliError {
        if err.is_connect() || err.is_timeout() {
            CliError::runtime(daemon_unreachable_message(&self.base_url, &err.to_string()))
        } else {
            CliError::runtime(format!("HTTP request to {} failed: {err}", self.base_url))
        }
    }

    async fn decode_json<T: for<'de> Deserialize<'de>>(
        &self,
        resp: reqwest::Response,
    ) -> Result<T, CliError> {
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| self.map_send_err(e))?;
        if !status.is_success() {
            return Err(parse_http_error(status, &bytes));
        }
        serde_json::from_slice::<T>(&bytes).map_err(|e| {
            CliError::runtime(format!(
                "failed to decode server response ({}): {e}",
                status.as_u16()
            ))
        })
    }

    async fn get_probe<T: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
    ) -> Result<(u16, T), CliError> {
        let headers = self.base_headers(None)?;
        let resp = self
            .client
            .get(self.endpoint(path))
            .headers(headers)
            .send()
            .await
            .map_err(|e| self.map_send_err(e))?;
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| self.map_send_err(e))?;
        if status.as_u16() != 200 && status.as_u16() != 503 {
            return Err(parse_http_error(status, &bytes));
        }
        let dto = serde_json::from_slice::<T>(&bytes)?;
        Ok((status.as_u16(), dto))
    }

    async fn get_json<T: for<'de> Deserialize<'de>>(&self, path: &str) -> Result<T, CliError> {
        let headers = self.base_headers(None)?;
        let resp = self
            .client
            .get(self.endpoint(path))
            .headers(headers)
            .send()
            .await
            .map_err(|e| self.map_send_err(e))?;
        self.decode_json(resp).await
    }

    async fn post_json<Req: serde::Serialize, Resp: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: &Req,
        envelope: Option<&ClientEnvelopeHeaders>,
    ) -> Result<Resp, CliError> {
        let headers = self.base_headers(envelope)?;
        let resp = self
            .client
            .post(self.endpoint(path))
            .headers(headers)
            .header(CONTENT_TYPE, "application/json")
            .json(body)
            .send()
            .await
            .map_err(|e| self.map_send_err(e))?;
        self.decode_json(resp).await
    }

    pub async fn healthz(&self) -> Result<(u16, HealthzClientDto), CliError> {
        self.get_probe("/healthz").await
    }

    pub async fn healthz_devices(&self) -> Result<(u16, DevicesHealthzResponse), CliError> {
        self.get_probe("/healthz/devices").await
    }

    pub async fn metrics_text(&self) -> Result<String, CliError> {
        let headers = self.base_headers(None)?;
        let resp = self
            .client
            .get(self.endpoint("/metrics"))
            .headers(headers)
            .send()
            .await
            .map_err(|e| self.map_send_err(e))?;
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| self.map_send_err(e))?;
        if !status.is_success() {
            return Err(parse_http_error(status, &bytes));
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub async fn list_models(&self) -> Result<ModelsListClientDto, CliError> {
        self.get_json("/v1/models").await
    }

    pub async fn topology(&self) -> Result<TopologyClientDto, CliError> {
        self.get_json("/admin/v1/topology").await
    }

    pub async fn load_model(
        &self,
        target: &ReconcileModelTarget,
    ) -> Result<ReconcileModelState, CliError> {
        self.post_json("/admin/v1/models/load", target, None).await
    }

    pub async fn unload_model(&self, model_id: &str) -> Result<UnloadModelResponse, CliError> {
        let headers = self.base_headers(None)?;
        let path = format!("/admin/v1/models/{model_id}");
        let resp = self
            .client
            .delete(self.endpoint(&path))
            .headers(headers)
            .send()
            .await
            .map_err(|e| self.map_send_err(e))?;
        self.decode_json(resp).await
    }

    pub async fn embed(
        &self,
        req: &EmbedClientRequest,
        envelope: &ClientEnvelopeHeaders,
    ) -> Result<EmbedClientResponse, CliError> {
        self.post_json("/v1/embeddings", req, Some(envelope)).await
    }

    pub async fn rerank(
        &self,
        req: &RerankClientRequest,
        envelope: &ClientEnvelopeHeaders,
    ) -> Result<RerankClientResponse, CliError> {
        self.post_json("/v1/rerank", req, Some(envelope)).await
    }

    pub async fn chat_completion(
        &self,
        req: &ChatClientRequest,
        envelope: &ClientEnvelopeHeaders,
    ) -> Result<ChatClientResponse, CliError> {
        self.chat_completion_payload(req, envelope).await
    }

    pub async fn chat_completion_payload<Req: serde::Serialize>(
        &self,
        req: &Req,
        envelope: &ClientEnvelopeHeaders,
    ) -> Result<ChatClientResponse, CliError> {
        self.post_json("/v1/chat/completions", req, Some(envelope))
            .await
    }

    pub async fn chat_completion_stream<F>(
        &self,
        req: &ChatClientRequest,
        envelope: &ClientEnvelopeHeaders,
        cancel: &AtomicBool,
        on_delta: F,
    ) -> Result<StreamChatSummary, CliError>
    where
        F: FnMut(StreamDelta<'_>),
    {
        self.chat_completion_stream_payload(req, envelope, cancel, on_delta)
            .await
    }

    pub async fn chat_completion_stream_payload<Req: serde::Serialize, F>(
        &self,
        req: &Req,
        envelope: &ClientEnvelopeHeaders,
        cancel: &AtomicBool,
        mut on_delta: F,
    ) -> Result<StreamChatSummary, CliError>
    where
        F: FnMut(StreamDelta<'_>),
    {
        let headers = self.base_headers(Some(envelope))?;
        let started = Instant::now();
        let mut resp = self
            .client
            .post(self.endpoint("/v1/chat/completions"))
            .headers(headers)
            .json(req)
            .send()
            .await
            .map_err(|e| self.map_send_err(e))?;
        let status = resp.status();
        if !status.is_success() {
            let bytes = resp.bytes().await.map_err(|e| self.map_send_err(e))?;
            return Err(parse_http_error(status, &bytes));
        }

        let mut decoder = SseDecoder::new();
        let mut summary = StreamChatSummary::default();
        let mut done = false;

        loop {
            if cancel.load(Ordering::Acquire) {
                drop(resp);
                return Err(CliError::interrupted("generation interrupted"));
            }
            let next_chunk = tokio::select! {
                chunk_res = resp.chunk() => chunk_res.map_err(|e| self.map_send_err(e))?,
                () = wait_for_cancel(cancel) => {
                    drop(resp);
                    return Err(CliError::interrupted("generation interrupted"));
                }
            };
            let Some(chunk) = next_chunk else {
                break;
            };
            for ev in decoder.push_chunk(&chunk) {
                if handle_sse_event(&ev, &started, &mut summary, &mut on_delta)? {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
        }
        if !done {
            for ev in decoder.finish() {
                if handle_sse_event(&ev, &started, &mut summary, &mut on_delta)? {
                    break;
                }
            }
        }
        summary.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(summary)
    }
}

async fn wait_for_cancel(cancel: &AtomicBool) {
    let mut ticker = tokio::time::interval(Duration::from_millis(STREAM_POLL_INTERVAL_MS));
    while !cancel.load(Ordering::Acquire) {
        ticker.tick().await;
    }
}

fn handle_sse_event<F>(
    ev: &SseEvent,
    started: &Instant,
    summary: &mut StreamChatSummary,
    on_delta: &mut F,
) -> Result<bool, CliError>
where
    F: FnMut(StreamDelta<'_>),
{
    let data = ev.data.trim();
    if data.is_empty() {
        return Ok(false);
    }
    if data == "[DONE]" {
        return Ok(true);
    }
    if ev.event.as_deref() == Some("error") {
        if let Ok(err_env) = serde_json::from_str::<ApiErrorEnvelope>(data) {
            return Err(CliError::runtime(err_env.error.message));
        }
        return Err(CliError::runtime(data.to_owned()));
    }
    let chunk: ChatChunkDto = serde_json::from_str(data)?;
    if let Some(usage) = chunk.usage {
        summary.prompt_tokens = usage.prompt_tokens;
        summary.completion_tokens = usage.completion_tokens;
    }
    for choice in chunk.choices {
        if let Some(fr) = choice.finish_reason {
            summary.finish_reason = fr;
        }
        if let Some(reasoning) = choice.delta.reasoning_content
            && !reasoning.is_empty()
        {
            if summary.ttft_ms.is_none() {
                summary.ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            summary.reasoning_content.push_str(&reasoning);
            on_delta(StreamDelta::Reasoning(&reasoning));
        }
        if let Some(content) = choice.delta.content
            && !content.is_empty()
        {
            if summary.ttft_ms.is_none() {
                summary.ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            summary.content.push_str(&content);
            on_delta(StreamDelta::Content(&content));
        }
    }
    Ok(false)
}

fn parse_http_error(status: reqwest::StatusCode, bytes: &[u8]) -> CliError {
    if let Ok(env) = serde_json::from_slice::<ApiErrorEnvelope>(bytes) {
        let code_part = env
            .error
            .code
            .as_deref()
            .map_or_else(String::new, |c| format!(" [{c}]"));
        return CliError::runtime(format!(
            "HTTP {}{code_part}: {}",
            status.as_u16(),
            env.error.message
        ));
    }
    let body = String::from_utf8_lossy(bytes);
    CliError::runtime(format!("HTTP {}: {}", status.as_u16(), body.trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_decoder_reassembles_split_multibyte_utf8_chunks()
    -> Result<(), Box<dyn std::error::Error>> {
        let text = "你好🚀世界";
        let payload = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\ndata: [DONE]\n\n"
        );
        let bytes = payload.as_bytes();
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        for chunk in bytes.chunks(3) {
            events.extend(decoder.push_chunk(chunk));
        }
        events.extend(decoder.finish());
        assert_eq!(events.len(), 2);
        let chunk: ChatChunkDto = serde_json::from_str(&events[0].data)?;
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some(text));
        assert_eq!(events[1].data, "[DONE]");
        Ok(())
    }
}
