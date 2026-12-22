use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use clap::ValueEnum;
use regex_lite::Regex;
use serde::Serialize;
use serde_json::Value;

use crate::util::{run_command_with_timeout, sha256_bytes, wait_child_with_timeout};

const HOST: &str = "127.0.0.1";
const OUTPUT_TOKENS: u64 = 32;
const CHAT: &str = "/v1/chat/completions";
const FORBIDDEN_STARTUP_SCRIPTS: &[&str] = &["start.cmd", "start.sh", "start.command"];
const REQUIRED_PROM_METRICS: &[&str] = &[
    "prism_infer_active_requests",
    "prism_infer_max_concurrency",
    "prism_infer_requests_total",
    "prism_infer_tokens_total",
    "prism_infer_state_pool_blocks_used",
    "prism_infer_ttft_seconds_bucket",
    "prism_infer_tpot_seconds_bucket",
];

static TOKEN_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackendArg {
    Auto,
    Cpu,
    Metal,
    Cuda,
    Vulkan,
}

impl BackendArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
        }
    }
}

pub struct VerifyArgs {
    pub package: PathBuf,
    pub model: Option<PathBuf>,
    pub allow_no_model: bool,
    pub backend: BackendArg,
    pub runs: usize,
    pub thinking: bool,
    pub batch_dir: Option<String>,
}

#[derive(Serialize)]
struct MetricsCheckReport {
    line_count: usize,
    has_help: bool,
    no_model_all_collapse: bool,
}

#[derive(Serialize)]
struct SecurityChecksReport {
    auth_401_missing: bool,
    auth_401_invalid: bool,
    admin_403_role: bool,
    admin_403_origin: bool,
    no_disk_cache_403_files: bool,
}

#[derive(Serialize)]
struct FilesBatchesReport {
    mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    batch_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    deleted: Option<bool>,
}

#[derive(Serialize)]
struct ProtocolErrorsReport {
    messages_error_envelope: bool,
    responses_error_envelope: bool,
    embeddings_error_envelope: bool,
    rerank_error_envelope: bool,
}

#[derive(Serialize)]
struct ExtendedEndpointsReport {
    messages_sync_and_sse: bool,
    responses_sync_and_sse: bool,
    embeddings: String,
    rerank: String,
}

#[derive(Serialize)]
struct DoctorSummary {
    selected_backend: String,
    selected_id: Value,
    available_backends: Vec<Value>,
}

#[derive(Serialize)]
struct BenchmarkSample {
    ms: f64,
    prompt_tokens: Value,
    text_sha256: String,
}

struct BenchmarkReport {
    thinking: bool,
    output_tokens: u64,
    no_disk_cache_verified: bool,
    default_prefix_cache_hit_tokens: u64,
    samples: Vec<BenchmarkSample>,
    median_ms: f64,
}

#[derive(Serialize)]
struct VerifyReport {
    startup_seconds: f64,
    doctor: DoctorSummary,
    studio_assets: Vec<String>,
    security_checks: SecurityChecksReport,
    protocol_errors: ProtocolErrorsReport,
    files_batches: FilesBatchesReport,
    metrics_check: MetricsCheckReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_verification_skipped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    extended_endpoints: Option<ExtendedEndpointsReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    no_disk_cache_verified: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_prefix_cache_hit_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    samples: Option<Vec<BenchmarkSample>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    median_ms: Option<f64>,
}

#[derive(Serialize)]
struct MessageItem {
    role: &'static str,
    content: &'static str,
}

#[derive(Serialize)]
struct FileUploadPayload<'a> {
    filename: &'static str,
    purpose: &'static str,
    content: &'a str,
}

#[derive(Serialize)]
struct BatchCreatePayload<'a> {
    input_file_id: &'a str,
    endpoint: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_window: Option<&'static str>,
}

#[derive(Serialize)]
struct EmptyObject {}

#[derive(Serialize)]
struct AnthropicThinking {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct AnthropicMessagesPayload {
    model: &'static str,
    max_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AnthropicThinking>,
    messages: Vec<MessageItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct ResponsesReasoning {
    effort: &'static str,
}

#[derive(Serialize)]
struct ResponsesPayload {
    model: &'static str,
    input: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ResponsesReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct EmbeddingsPayload {
    model: &'static str,
    input: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encoding_format: Option<&'static str>,
}

#[derive(Serialize)]
struct RerankPayload {
    model: &'static str,
    query: &'static str,
    documents: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    return_documents: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_n: Option<u32>,
}

#[derive(Serialize)]
struct ChatCompletionPayload<'a> {
    model: &'static str,
    messages: Vec<ChatMessageRef<'a>>,
    max_tokens: u64,
    temperature: u32,
    seed: u32,
    repetition_penalty: u32,
    enable_thinking: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct ChatMessageRef<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Serialize)]
struct BatchSampleLine {
    custom_id: &'static str,
    method: &'static str,
    url: &'static str,
    body: BatchSampleLineBody,
}

#[derive(Serialize)]
struct BatchSampleLineBody {
    model: &'static str,
    messages: Vec<MessageItem>,
}

type RawHttpResponse = (u16, HashMap<String, String>, Vec<u8>);

enum HttpError {
    Transient(String),
    Fatal(String),
}

impl From<HttpError> for String {
    fn from(err: HttpError) -> Self {
        match err {
            HttpError::Transient(s) | HttpError::Fatal(s) => s,
        }
    }
}

fn serialize_body<T: Serialize>(value: &T) -> Result<Vec<u8>, HttpError> {
    serde_json::to_vec(value)
        .map_err(|e| HttpError::Fatal(format!("failed to serialize request payload: {e}")))
}

fn request_raw(
    port: u16,
    path: &str,
    body: Option<&[u8]>,
    is_json_body: bool,
    headers: &[(&str, &str)],
    method: Option<&str>,
    timeout_secs: u64,
) -> Result<RawHttpResponse, HttpError> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let timeout = Duration::from_secs(timeout_secs);
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| HttpError::Transient(format!("connect {addr}{path} failed: {e}")))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| HttpError::Fatal(format!("set_read_timeout failed: {e}")))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| HttpError::Fatal(format!("set_write_timeout failed: {e}")))?;

    let req_method = method.unwrap_or(if body.is_some() { "POST" } else { "GET" });
    let has_content_type = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-type"));

    let mut req = format!(
        "{req_method} {path} HTTP/1.1\r\nHost: {HOST}:{port}\r\nConnection: close\r\n"
    );
    if let Some(payload) = body {
        if is_json_body && !has_content_type {
            req.push_str("Content-Type: application/json\r\n");
        }
        req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("host")
            || k.eq_ignore_ascii_case("connection")
            || k.eq_ignore_ascii_case("content-length")
        {
            continue;
        }
        req.push_str(k);
        req.push_str(": ");
        req.push_str(v);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .map_err(|e| HttpError::Transient(format!("write request headers failed: {e}")))?;
    if let Some(payload) = body
        && !payload.is_empty()
    {
        stream
            .write_all(payload)
            .map_err(|e| HttpError::Transient(format!("write request body failed: {e}")))?;
    }
    stream
        .flush()
        .map_err(|e| HttpError::Transient(format!("flush request failed: {e}")))?;

    let mut reader = BufReader::new(stream);
    let mut header_lines = Vec::new();
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| HttpError::Transient(format!("read status line from {path} failed: {e}")))?;
    if status_line.is_empty() {
        return Err(HttpError::Transient(format!(
            "empty HTTP response from {path}"
        )));
    }
    let status_code = parse_status_code(&status_line)?;

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| HttpError::Transient(format!("read header line failed: {e}")))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_lines.push(line);
    }

    let mut resp_headers = HashMap::new();
    for line in header_lines {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if let Some((k, v)) = trimmed.split_once(':') {
            resp_headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = resp_headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let data = if is_chunked {
        read_chunked_body(&mut reader)
            .map_err(|e| HttpError::Transient(format!("read chunked body from {path}: {e}")))?
    } else if let Some(cl_str) = resp_headers.get("content-length") {
        let len: usize = cl_str
            .parse()
            .map_err(|e| HttpError::Fatal(format!("invalid Content-Length '{cl_str}': {e}")))?;
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| HttpError::Transient(format!("read exact body from {path}: {e}")))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|e| HttpError::Transient(format!("read body to EOF from {path}: {e}")))?;
        buf
    };

    Ok((status_code, resp_headers, data))
}

fn request_raw_json<T: Serialize>(
    port: u16,
    path: &str,
    payload: &T,
    headers: &[(&str, &str)],
    method: Option<&str>,
    timeout_secs: u64,
) -> Result<RawHttpResponse, HttpError> {
    let bytes = serialize_body(payload)?;
    request_raw(
        port,
        path,
        Some(&bytes),
        true,
        headers,
        method,
        timeout_secs,
    )
}

fn parse_status_code(status_line: &str) -> Result<u16, HttpError> {
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/") {
        return Err(HttpError::Fatal(format!(
            "invalid HTTP status line: {status_line:?}"
        )));
    }
    let code_str = parts.next().ok_or_else(|| {
        HttpError::Fatal(format!("missing HTTP status code in: {status_line:?}"))
    })?;
    code_str
        .parse::<u16>()
        .map_err(|e| HttpError::Fatal(format!("invalid HTTP status code '{code_str}': {e}")))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF in chunk size",
            ));
        }
        let size_hex = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_hex, 16).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid chunk size '{size_hex}': {e}"),
            )
        })?;
        if chunk_len == 0 {
            loop {
                let mut trailer = String::new();
                let tn = reader.read_line(&mut trailer)?;
                if tn == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            break;
        }
        let mut chunk = vec![0u8; chunk_len];
        reader.read_exact(&mut chunk)?;
        out.extend_from_slice(&chunk);
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if &crlf != b"\r\n" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing CRLF after chunk payload",
            ));
        }
    }
    Ok(out)
}

fn request_bytes(
    port: u16,
    path: &str,
    body: Option<&[u8]>,
    is_json_body: bool,
    headers: &[(&str, &str)],
    method: Option<&str>,
) -> Result<Vec<u8>, String> {
    let (status, _, data) =
        request_raw(port, path, body, is_json_body, headers, method, 90).map_err(String::from)?;
    if status != 200 {
        let preview = String::from_utf8_lossy(&data[..data.len().min(300)]);
        return Err(format!("{path} returned {status}: {preview:?}"));
    }
    Ok(data)
}

fn request_post_json(
    port: u16,
    path: &str,
    payload: &impl Serialize,
    headers: &[(&str, &str)],
) -> Result<Value, String> {
    let body = serialize_body(payload).map_err(String::from)?;
    let bytes = request_bytes(port, path, Some(&body), true, headers, None)?;
    serde_json::from_slice(&bytes)
        .map_err(|e| format!("invalid JSON response from {path}: {e}"))
}

fn request_get_json(
    port: u16,
    path: &str,
    headers: &[(&str, &str)],
    method: Option<&str>,
) -> Result<Value, String> {
    let bytes = request_bytes(port, path, None, false, headers, method)?;
    serde_json::from_slice(&bytes)
        .map_err(|e| format!("invalid JSON response from {path}: {e}"))
}

fn extract_error_code(data: &[u8]) -> Option<String> {
    let parsed: Value = serde_json::from_slice(data).ok()?;
    let code = parsed.get("error")?.get("code")?;
    match code {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

pub fn validate_openai_error_envelope(
    data: &[u8],
    expected_types: &[&str],
) -> Result<Value, String> {
    let parsed: Value =
        serde_json::from_slice(data).map_err(|e| format!("Invalid OpenAI error JSON: {e}"))?;
    let err = parsed
        .get("error")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("Invalid OpenAI error envelope: {parsed}"))?;
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if msg.is_empty() {
        return Err(format!("Invalid OpenAI error envelope: {parsed}"));
    }
    if !expected_types.is_empty() {
        let err_type = err.get("type").and_then(Value::as_str).unwrap_or("");
        if !expected_types.contains(&err_type) {
            return Err(format!(
                "Unexpected OpenAI error.type '{err_type}', expected {expected_types:?}"
            ));
        }
    }
    Ok(parsed)
}

pub fn validate_anthropic_error_envelope(
    data: &[u8],
    expected_types: &[&str],
) -> Result<Value, String> {
    let parsed: Value = serde_json::from_slice(data)
        .map_err(|e| format!("Invalid Anthropic error JSON: {e}"))?;
    if parsed.get("type").and_then(Value::as_str) != Some("error") {
        return Err(format!("Invalid Anthropic error envelope root: {parsed}"));
    }
    let err = parsed
        .get("error")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("Invalid Anthropic error body: {parsed}"))?;
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if msg.is_empty() {
        return Err(format!("Invalid Anthropic error body: {parsed}"));
    }
    if !expected_types.is_empty() {
        let err_type = err.get("type").and_then(Value::as_str).unwrap_or("");
        if !expected_types.contains(&err_type) {
            return Err(format!(
                "Unexpected Anthropic error.type '{err_type}', expected {expected_types:?}"
            ));
        }
    }
    Ok(parsed)
}

pub fn parse_sse_events(raw: &str) -> Vec<(Option<String>, String)> {
    let mut events = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut data_lines: Vec<String> = Vec::new();

    for line in raw.lines() {
        if line.trim().is_empty() {
            if cur_event.is_some() || !data_lines.is_empty() {
                events.push((cur_event.take(), data_lines.join("\n")));
                data_lines.clear();
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            cur_event = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.trim_start().to_string());
        }
    }
    if cur_event.is_some() || !data_lines.is_empty() {
        events.push((cur_event, data_lines.join("\n")));
    }
    events
}

pub fn decode_base64_embedding(encoded: &str) -> Result<Vec<f32>, String> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| format!("failed to decode base64 embedding: {e}"))?;
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err(format!(
            "Invalid base64 embedding byte length: {}",
            raw.len()
        ));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

pub fn validate_anthropic_messages_response(body: &Value) -> Result<String, String> {
    if body.get("type").and_then(Value::as_str) != Some("message")
        || body.get("role").and_then(Value::as_str) != Some("assistant")
    {
        return Err(format!("Invalid Anthropic /v1/messages response: {body}"));
    }
    let content = body
        .get("content")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| format!("Empty Anthropic content blocks: {body}"))?;
    let usage = body
        .get("usage")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("Invalid Anthropic usage: {body}"))?;
    let in_tok = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let out_tok = usage
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if in_tok == 0 || out_tok == 0 {
        return Err(format!("Invalid Anthropic usage: {body}"));
    }

    let mut text = String::new();
    for block in content {
        if block.get("type").and_then(Value::as_str) == Some("text")
            && let Some(piece) = block.get("text").and_then(Value::as_str)
        {
            text.push_str(piece);
        }
    }
    Ok(text)
}

pub fn validate_anthropic_messages_stream(raw: &str) -> Result<String, String> {
    let events = parse_sse_events(raw);
    let names: Vec<&str> = events
        .iter()
        .filter_map(|(ev, _)| ev.as_deref())
        .collect();
    for required in [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ] {
        if !names.contains(&required) {
            return Err(format!(
                "Missing Anthropic SSE event '{required}' in {names:?}"
            ));
        }
    }
    let mut pieces = String::new();
    for (ev, data) in &events {
        if ev.as_deref() == Some("content_block_delta") {
            let parsed: Value = serde_json::from_str(data)
                .map_err(|e| format!("invalid Anthropic SSE delta JSON: {e}"))?;
            if let Some(delta) = parsed.get("delta")
                && delta.get("type").and_then(Value::as_str) == Some("text_delta")
                && let Some(t) = delta.get("text").and_then(Value::as_str)
            {
                pieces.push_str(t);
            }
        }
    }
    Ok(pieces)
}

pub fn validate_responses_payload(body: &Value) -> Result<String, String> {
    if body.get("object").and_then(Value::as_str) != Some("response")
        || body.get("status").and_then(Value::as_str) != Some("completed")
    {
        return Err(format!("Invalid /v1/responses payload: {body}"));
    }
    let total = body
        .get("usage")
        .and_then(|u| u.get("total_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if total == 0 {
        return Err(format!("Invalid /v1/responses usage: {body}"));
    }
    Ok(body
        .get("output_text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string())
}

pub fn validate_responses_stream(raw: &str) -> Result<String, String> {
    let events = parse_sse_events(raw);
    let mut types = Vec::new();
    let mut pieces = String::new();
    for (ev, data) in events {
        if data == "[DONE]" {
            continue;
        }
        let parsed: Value = serde_json::from_str(&data)
            .map_err(|e| format!("invalid /v1/responses SSE JSON: {e}"))?;
        let ev_type = parsed
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or(ev);
        if let Some(t) = ev_type {
            if t == "response.output_text.delta"
                && let Some(delta) = parsed.get("delta").and_then(Value::as_str)
            {
                pieces.push_str(delta);
            }
            types.push(t);
        }
    }
    for required in [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.output_text.delta",
        "response.output_item.done",
        "response.completed",
    ] {
        if !types.iter().any(|t| t == required) {
            return Err(format!(
                "Missing /v1/responses SSE event '{required}' in {types:?}"
            ));
        }
    }
    Ok(pieces)
}

fn validate_prometheus_metrics(
    prom_text: &str,
    expected_models: Option<&[String]>,
) -> Result<MetricsCheckReport, String> {
    if prom_text.trim().is_empty() {
        return Err("Empty /metrics response".to_string());
    }
    if prom_text.contains(r#"model="all""#) {
        return Err(
            r#"Prometheus metrics collapsed multi-model labels into model="all""#.to_string(),
        );
    }
    let lines: Vec<&str> = prom_text.lines().collect();
    if !lines.iter().any(|l| l.starts_with("# HELP "))
        || !lines.iter().any(|l| l.starts_with("# TYPE "))
    {
        return Err("Missing Prometheus # HELP or # TYPE headers".to_string());
    }
    for metric in REQUIRED_PROM_METRICS {
        if !lines.iter().any(|l| l.starts_with(metric)) {
            return Err(format!("Missing core Prometheus metric '{metric}'"));
        }
    }
    if let Some(models) = expected_models {
        for model_id in models {
            let pat1 = format!(r#"model="{model_id}""#);
            let pat2 = format!(r#"model_id="{model_id}""#);
            if !prom_text.contains(&pat1) && !prom_text.contains(&pat2) {
                return Err(format!(
                    "Missing per-model Prometheus series for '{model_id}'"
                ));
            }
        }
    }
    Ok(MetricsCheckReport {
        line_count: lines.len(),
        has_help: true,
        no_model_all_collapse: true,
    })
}

fn assert_no_startup_scripts(folder: &Path) -> Result<(), String> {
    for name in FORBIDDEN_STARTUP_SCRIPTS {
        let candidate = folder.join(name);
        if fs::symlink_metadata(&candidate).is_ok() {
            return Err(format!(
                "Unexpected startup script present in CLI package: {}",
                candidate.display()
            ));
        }
    }
    Ok(())
}

fn toml_has_batch_dir(toml_text: &str) -> Result<bool, String> {
    let re = Regex::new(r#"(?m)^\s*batch_dir\s*=\s*"[^"\s]+""#)
        .map_err(|e| format!("batch_dir regex error: {e}"))?;
    Ok(re.is_match(toml_text))
}

fn inject_batch_dir(toml_text: &str, batch_dir: &Path) -> Result<String, String> {
    let escaped = batch_dir
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let re = Regex::new(r"(?m)^\s*\[enterprise\]\s*$")
        .map_err(|e| format!("enterprise section regex error: {e}"))?;
    if let Some(m) = re.find(toml_text) {
        let mut out = String::with_capacity(toml_text.len() + escaped.len() + 32);
        out.push_str(&toml_text[..m.end()]);
        out.push_str("\nbatch_dir = \"");
        out.push_str(&escaped);
        out.push('"');
        out.push_str(&toml_text[m.end()..]);
        Ok(out)
    } else {
        Ok(format!(
            "{toml_text}\n\n[enterprise]\nbatch_dir = \"{escaped}\"\n"
        ))
    }
}

fn generate_random_hex_16bytes() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let seq = TOKEN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let seed = format!("{nanos}:{pid}:{seq}");
    sha256_bytes(seed.as_bytes())[..32].to_string()
}

struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn poll_exit(&mut self) -> Result<Option<std::process::ExitStatus>, String> {
        let Some(child) = self.child.as_mut() else {
            return Ok(None);
        };
        child
            .try_wait()
            .map_err(|e| format!("failed to poll server process: {e}"))
    }

    fn shutdown(&mut self) -> Result<(), String> {
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        match child.try_wait() {
            Ok(Some(_)) => Ok(()),
            Ok(None) => {
                terminate_gracefully(&mut child);
                match wait_child_with_timeout(&mut child, Duration::from_secs(25)) {
                    Ok(_) => Ok(()),
                    Err(e) => Err(format!("server shutdown failed: {e}")),
                }
            }
            Err(e) => Err(format!("failed checking server exit status: {e}")),
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take()
            && matches!(child.try_wait(), Ok(None))
        {
            terminate_gracefully(&mut child);
            let _ = wait_child_with_timeout(&mut child, Duration::from_secs(5));
        }
    }
}

#[cfg(unix)]
fn terminate_gracefully(child: &mut Child) {
    let _ = Command::new("kill")
        .arg("-TERM")
        .arg(child.id().to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(not(unix))]
fn terminate_gracefully(child: &mut Child) {
    // Headless console processes on Windows have no HWND message loop so `taskkill /PID`
    // without `/F` fails silently; terminate the process tree forcefully and fall back to
    // `Child::kill` (TerminateProcess).
    let status = Command::new("taskkill")
        .args(["/F", "/T", "/PID", &child.id().to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if !matches!(status, Ok(s) if s.success()) {
        let _ = child.kill();
    }
}

fn chat_payload(text: &str, thinking: bool, stream: Option<bool>) -> ChatCompletionPayload<'_> {
    ChatCompletionPayload {
        model: "test",
        messages: vec![ChatMessageRef {
            role: "user",
            content: text,
        }],
        max_tokens: OUTPUT_TOKENS,
        temperature: 0,
        seed: 7,
        repetition_penalty: 1,
        enable_thinking: thinking,
        stream,
    }
}

fn verify_security_and_no_disk_cache(
    port: u16,
    admin_key: &str,
    infer_key: &str,
) -> Result<SecurityChecksReport, String> {
    let admin_auth = format!("Bearer {admin_key}");
    let infer_auth = format!("Bearer {infer_key}");

    let (st_missing, _, body_missing) =
        request_raw(port, "/v1/models", None, false, &[], None, 90).map_err(String::from)?;
    if st_missing != 401 || extract_error_code(&body_missing).as_deref() != Some("missing_api_key")
    {
        return Err(format!(
            "Expected 401 missing_api_key on /v1/models, got {st_missing}: {:?}",
            String::from_utf8_lossy(&body_missing[..body_missing.len().min(200)])
        ));
    }

    let (st_invalid, _, body_invalid) = request_raw(
        port,
        "/v1/models",
        None,
        false,
        &[("Authorization", "Bearer invalid-verify-release-key")],
        None,
        90,
    )
    .map_err(String::from)?;
    if st_invalid != 401 || extract_error_code(&body_invalid).as_deref() != Some("invalid_api_key")
    {
        return Err(format!(
            "Expected 401 invalid_api_key on /v1/models, got {st_invalid}: {:?}",
            String::from_utf8_lossy(&body_invalid[..body_invalid.len().min(200)])
        ));
    }

    let (st_dash, _, _) =
        request_raw(port, "/dashboard/api/snapshot", None, false, &[], None, 90)
            .map_err(String::from)?;
    if st_dash != 401 {
        return Err(format!(
            "Expected 401 on unauthenticated /dashboard/api/snapshot, got {st_dash}"
        ));
    }

    let (st_role, _, body_role) = request_raw(
        port,
        "/admin/v1/studio/runtime",
        None,
        false,
        &[("Authorization", &infer_auth)],
        None,
        90,
    )
    .map_err(String::from)?;
    if st_role != 403
        || extract_error_code(&body_role).as_deref() != Some("insufficient_api_key_role")
    {
        return Err(format!(
            "Expected 403 insufficient_api_key_role, got {st_role}: {:?}",
            String::from_utf8_lossy(&body_role[..body_role.len().min(200)])
        ));
    }

    let (st_origin, _, body_origin) = request_raw(
        port,
        "/admin/v1/studio/runtime",
        None,
        false,
        &[
            ("Authorization", &admin_auth),
            ("Origin", "https://untrusted.example"),
        ],
        None,
        90,
    )
    .map_err(String::from)?;
    if st_origin != 403
        || extract_error_code(&body_origin).as_deref() != Some("cross_origin_admin_blocked")
    {
        return Err(format!(
            "Expected 403 cross_origin_admin_blocked, got {st_origin}: {:?}",
            String::from_utf8_lossy(&body_origin[..body_origin.len().min(200)])
        ));
    }

    let files_payload = FileUploadPayload {
        filename: "verify.jsonl",
        purpose: "batch",
        content: "{}",
    };
    let (st_files, _, body_files) = request_raw_json(
        port,
        "/v1/files",
        &files_payload,
        &[
            ("Authorization", &admin_auth),
            ("X-Prism-No-Disk-Cache", "true"),
        ],
        None,
        90,
    )
    .map_err(String::from)?;
    if st_files != 403
        || extract_error_code(&body_files).as_deref() != Some("confidential_disk_write_blocked")
    {
        return Err(format!(
            "Expected 403 confidential_disk_write_blocked, got {st_files}: {:?}",
            String::from_utf8_lossy(&body_files[..body_files.len().min(200)])
        ));
    }

    Ok(SecurityChecksReport {
        auth_401_missing: true,
        auth_401_invalid: true,
        admin_403_role: true,
        admin_403_origin: true,
        no_disk_cache_403_files: true,
    })
}

fn verify_files_and_batches(
    port: u16,
    auth_headers: &[(&str, &str)],
    batch_configured: bool,
) -> Result<FilesBatchesReport, String> {
    if !batch_configured {
        let post_files = serialize_body(&FileUploadPayload {
            filename: "verify.jsonl",
            purpose: "batch",
            content: "{}\n",
        })
        .map_err(String::from)?;
        let post_batches = serialize_body(&BatchCreatePayload {
            input_file_id: "file-missing",
            endpoint: "/v1/chat/completions",
            completion_window: None,
        })
        .map_err(String::from)?;
        let checks: [(&str, &str, Option<&[u8]>); 4] = [
            ("GET", "/v1/files", None),
            ("POST", "/v1/files", Some(&post_files)),
            ("GET", "/v1/batches", None),
            ("POST", "/v1/batches", Some(&post_batches)),
        ];
        for (method, path, body) in checks {
            let (st, _, data) = request_raw(
                port,
                path,
                body,
                body.is_some(),
                auth_headers,
                Some(method),
                90,
            )
            .map_err(String::from)?;
            if st != 501 {
                return Err(format!(
                    "Expected 501 when batch_dir unset on {method} {path}, got {st}: {:?}",
                    String::from_utf8_lossy(&data[..data.len().min(200)])
                ));
            }
            validate_openai_error_envelope(&data, &[])?;
        }
        return Ok(FilesBatchesReport {
            mode: "unconfigured_501",
            file_id: None,
            batch_id: None,
            deleted: None,
        });
    }

    let sample_line = serde_json::to_string(&BatchSampleLine {
        custom_id: "verify-1",
        method: "POST",
        url: "/v1/chat/completions",
        body: BatchSampleLineBody {
            model: "test",
            messages: vec![MessageItem {
                role: "user",
                content: "hi",
            }],
        },
    })
    .map_err(|e| format!("failed to serialize sample_line: {e}"))?;

    let upload_content = format!("{sample_line}\n");
    let upload_body = FileUploadPayload {
        filename: "verify.jsonl",
        purpose: "batch",
        content: &upload_content,
    };
    let uploaded = request_post_json(port, "/v1/files", &upload_body, auth_headers)?;
    let file_id = uploaded
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Unexpected /v1/files upload response: {uploaded}"))?
        .to_string();
    if uploaded.get("filename").and_then(Value::as_str) != Some("verify.jsonl") {
        return Err(format!("Unexpected /v1/files upload response: {uploaded}"));
    }

    let listed = request_get_json(port, "/v1/files", auth_headers, None)?;
    let has_file = listed
        .get("data")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .any(|item| item.get("id").and_then(Value::as_str) == Some(file_id.as_str()))
        });
    if !has_file {
        return Err(format!(
            "Uploaded file {file_id} missing from GET /v1/files"
        ));
    }

    let fetched = request_get_json(port, &format!("/v1/files/{file_id}"), auth_headers, None)?;
    if fetched.get("id").and_then(Value::as_str) != Some(file_id.as_str()) {
        return Err(format!("GET /v1/files/{file_id} mismatch: {fetched}"));
    }

    let content_bytes = request_bytes(
        port,
        &format!("/v1/files/{file_id}/content"),
        None,
        false,
        auth_headers,
        None,
    )?;
    let content = String::from_utf8(content_bytes)
        .map_err(|e| format!("non-UTF8 /v1/files/{file_id}/content: {e}"))?;
    if !content.contains(&sample_line) {
        return Err(format!(
            "Unexpected /v1/files/{file_id}/content: {content:?}"
        ));
    }

    let batches_list = request_get_json(port, "/v1/batches", auth_headers, None)?;
    if batches_list.get("object").and_then(Value::as_str) != Some("list")
        || !batches_list.get("data").is_some_and(Value::is_array)
    {
        return Err(format!(
            "Unexpected GET /v1/batches payload: {batches_list}"
        ));
    }

    let create_batch_body = BatchCreatePayload {
        input_file_id: &file_id,
        endpoint: "/v1/chat/completions",
        completion_window: Some("24h"),
    };
    let created_batch = request_post_json(port, "/v1/batches", &create_batch_body, auth_headers)?;
    let batch_id = created_batch
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Unexpected POST /v1/batches payload: {created_batch}"))?
        .to_string();
    if created_batch.get("input_file_id").and_then(Value::as_str) != Some(file_id.as_str()) {
        return Err(format!(
            "Unexpected POST /v1/batches payload: {created_batch}"
        ));
    }

    let got_batch = request_get_json(port, &format!("/v1/batches/{batch_id}"), auth_headers, None)?;
    if got_batch.get("id").and_then(Value::as_str) != Some(batch_id.as_str()) {
        return Err(format!("GET /v1/batches/{batch_id} mismatch: {got_batch}"));
    }

    let cancelled_batch = request_post_json(
        port,
        &format!("/v1/batches/{batch_id}/cancel"),
        &EmptyObject {},
        auth_headers,
    )?;
    if cancelled_batch.get("id").and_then(Value::as_str) != Some(batch_id.as_str()) {
        return Err(format!(
            "POST /v1/batches/{batch_id}/cancel mismatch: {cancelled_batch}"
        ));
    }

    let deleted = request_get_json(
        port,
        &format!("/v1/files/{file_id}"),
        auth_headers,
        Some("DELETE"),
    )?;
    if deleted.get("id").and_then(Value::as_str) != Some(file_id.as_str())
        || deleted.get("deleted").and_then(Value::as_bool) != Some(true)
    {
        return Err(format!(
            "Unexpected DELETE /v1/files/{file_id} payload: {deleted}"
        ));
    }

    let (st_after, _, _) = request_raw(
        port,
        &format!("/v1/files/{file_id}"),
        None,
        false,
        auth_headers,
        None,
        90,
    )
    .map_err(String::from)?;
    if st_after != 404 {
        return Err(format!(
            "Expected 404 after deleting file {file_id}, got {st_after}"
        ));
    }

    Ok(FilesBatchesReport {
        mode: "full_lifecycle",
        file_id: Some(file_id),
        batch_id: Some(batch_id),
        deleted: Some(true),
    })
}

fn verify_protocol_error_semantics(
    port: u16,
    auth_headers: &[(&str, &str)],
) -> Result<ProtocolErrorsReport, String> {
    let msg_missing = AnthropicMessagesPayload {
        model: "__missing_model__",
        max_tokens: 8,
        temperature: None,
        thinking: None,
        messages: vec![MessageItem {
            role: "user",
            content: "hi",
        }],
        stream: None,
    };
    let (st_msg_404, _, body_msg_404) =
        request_raw_json(port, "/v1/messages", &msg_missing, auth_headers, None, 90)
            .map_err(String::from)?;
    if st_msg_404 != 404 {
        return Err(format!(
            "Expected 404 on missing model /v1/messages, got {st_msg_404}: {:?}",
            String::from_utf8_lossy(&body_msg_404[..body_msg_404.len().min(200)])
        ));
    }
    validate_anthropic_error_envelope(&body_msg_404, &["not_found_error"])?;

    let (st_msg_400, _, body_msg_400) = request_raw(
        port,
        "/v1/messages",
        Some(b"{bad-json"),
        true,
        auth_headers,
        None,
        90,
    )
    .map_err(String::from)?;
    if st_msg_400 != 400 {
        return Err(format!(
            "Expected 400 on invalid JSON /v1/messages, got {st_msg_400}"
        ));
    }
    validate_anthropic_error_envelope(&body_msg_400, &["invalid_request_error"])?;

    let resp_missing = ResponsesPayload {
        model: "__missing_model__",
        input: "hi",
        max_output_tokens: None,
        temperature: None,
        reasoning: None,
        stream: None,
    };
    let (st_resp_404, _, body_resp_404) =
        request_raw_json(port, "/v1/responses", &resp_missing, auth_headers, None, 90)
            .map_err(String::from)?;
    if st_resp_404 != 404 {
        return Err(format!(
            "Expected 404 on missing model /v1/responses, got {st_resp_404}"
        ));
    }
    validate_openai_error_envelope(&body_resp_404, &[])?;

    let emb_bad = EmbeddingsPayload {
        model: "test",
        input: vec!["hi"],
        encoding_format: Some("xml"),
    };
    let (st_emb_400, _, body_emb_400) =
        request_raw_json(port, "/v1/embeddings", &emb_bad, auth_headers, None, 90)
            .map_err(String::from)?;
    if st_emb_400 != 400 {
        return Err(format!(
            "Expected 400 on invalid encoding_format /v1/embeddings, got {st_emb_400}"
        ));
    }
    validate_openai_error_envelope(&body_emb_400, &[])?;

    let emb_missing = EmbeddingsPayload {
        model: "__missing_model__",
        input: vec!["hi"],
        encoding_format: None,
    };
    let (st_emb_404, _, body_emb_404) = request_raw_json(
        port,
        "/v1/embeddings",
        &emb_missing,
        auth_headers,
        None,
        90,
    )
    .map_err(String::from)?;
    if st_emb_404 != 404 {
        return Err(format!(
            "Expected 404 on missing model /v1/embeddings, got {st_emb_404}"
        ));
    }
    validate_openai_error_envelope(&body_emb_404, &[])?;

    let rr_missing = RerankPayload {
        model: "__missing_model__",
        query: "q",
        documents: vec!["d1"],
        return_documents: None,
        top_n: None,
    };
    let (st_rr_404, _, body_rr_404) =
        request_raw_json(port, "/v1/rerank", &rr_missing, auth_headers, None, 90)
            .map_err(String::from)?;
    if st_rr_404 != 404 {
        return Err(format!(
            "Expected 404 on missing model /v1/rerank, got {st_rr_404}"
        ));
    }
    validate_openai_error_envelope(&body_rr_404, &[])?;

    Ok(ProtocolErrorsReport {
        messages_error_envelope: true,
        responses_error_envelope: true,
        embeddings_error_envelope: true,
        rerank_error_envelope: true,
    })
}

fn verify_extended_model_endpoints(
    port: u16,
    auth_headers: &[(&str, &str)],
) -> Result<ExtendedEndpointsReport, String> {
    let msg_req = AnthropicMessagesPayload {
        model: "test",
        max_tokens: OUTPUT_TOKENS,
        temperature: Some(0),
        thinking: Some(AnthropicThinking { kind: "disabled" }),
        messages: vec![MessageItem {
            role: "user",
            content: "Answer just the number. 17+25=?",
        }],
        stream: None,
    };
    let msg_body = request_post_json(port, "/v1/messages", &msg_req, auth_headers)?;
    if validate_anthropic_messages_response(&msg_body)?.trim() != "42" {
        return Err(format!("Unexpected /v1/messages answer: {msg_body}"));
    }

    let msg_stream_req = AnthropicMessagesPayload {
        model: "test",
        max_tokens: OUTPUT_TOKENS,
        temperature: Some(0),
        thinking: Some(AnthropicThinking { kind: "disabled" }),
        messages: vec![MessageItem {
            role: "user",
            content: "Answer just the number. 17+25=?",
        }],
        stream: Some(true),
    };
    let msg_stream_bytes = serialize_body(&msg_stream_req).map_err(String::from)?;
    let msg_sse = String::from_utf8(request_bytes(
        port,
        "/v1/messages",
        Some(&msg_stream_bytes),
        true,
        auth_headers,
        None,
    )?)
    .map_err(|e| format!("non-UTF8 /v1/messages stream: {e}"))?;
    if validate_anthropic_messages_stream(&msg_sse)?.trim() != "42" {
        return Err(format!("Unexpected /v1/messages SSE stream: {msg_sse:?}"));
    }

    let resp_req = ResponsesPayload {
        model: "test",
        input: "Answer just the number. 17+25=?",
        max_output_tokens: Some(OUTPUT_TOKENS),
        temperature: Some(0),
        reasoning: Some(ResponsesReasoning { effort: "none" }),
        stream: None,
    };
    let resp_body = request_post_json(port, "/v1/responses", &resp_req, auth_headers)?;
    if validate_responses_payload(&resp_body)?.trim() != "42" {
        return Err(format!("Unexpected /v1/responses answer: {resp_body}"));
    }

    let resp_stream_req = ResponsesPayload {
        model: "test",
        input: "Answer just the number. 17+25=?",
        max_output_tokens: Some(OUTPUT_TOKENS),
        temperature: Some(0),
        reasoning: Some(ResponsesReasoning { effort: "none" }),
        stream: Some(true),
    };
    let resp_stream_bytes = serialize_body(&resp_stream_req).map_err(String::from)?;
    let resp_sse = String::from_utf8(request_bytes(
        port,
        "/v1/responses",
        Some(&resp_stream_bytes),
        true,
        auth_headers,
        None,
    )?)
    .map_err(|e| format!("non-UTF8 /v1/responses stream: {e}"))?;
    if validate_responses_stream(&resp_sse)?.trim() != "42" {
        return Err(format!("Unexpected /v1/responses SSE stream: {resp_sse:?}"));
    }

    let emb_float_req = EmbeddingsPayload {
        model: "test",
        input: vec!["hello"],
        encoding_format: Some("float"),
    };
    let (st_emb, _, raw_emb) = request_raw_json(
        port,
        "/v1/embeddings",
        &emb_float_req,
        auth_headers,
        None,
        90,
    )
    .map_err(String::from)?;
    let emb_status = if st_emb == 200 {
        let emb_float_json: Value = serde_json::from_slice(&raw_emb)
            .map_err(|e| format!("invalid /v1/embeddings float JSON: {e}"))?;
        let emb_float = emb_float_json["data"][0]["embedding"]
            .as_array()
            .ok_or_else(|| "missing float embedding array".to_string())?;
        let emb_b64_req = EmbeddingsPayload {
            model: "test",
            input: vec!["hello"],
            encoding_format: Some("base64"),
        };
        let emb_b64_json =
            request_post_json(port, "/v1/embeddings", &emb_b64_req, auth_headers)?;
        let emb_b64 = emb_b64_json["data"][0]["embedding"]
            .as_str()
            .ok_or_else(|| "missing base64 embedding string".to_string())?;
        let decoded = decode_base64_embedding(emb_b64)?;
        if emb_float.is_empty() || decoded.len() != emb_float.len() {
            return Err(format!(
                "Embedding dimension mismatch float={} vs base64={}",
                emb_float.len(),
                decoded.len()
            ));
        }
        format!("200:dim={}", emb_float.len())
    } else if st_emb == 400 || st_emb == 404 {
        validate_openai_error_envelope(&raw_emb, &[])?;
        format!("{st_emb}_validated")
    } else {
        return Err(format!(
            "Unexpected /v1/embeddings status {st_emb}: {:?}",
            String::from_utf8_lossy(&raw_emb[..raw_emb.len().min(200)])
        ));
    };

    let rr_req = RerankPayload {
        model: "test",
        query: "capital of France",
        documents: vec!["Paris is in France.", "Bananas are yellow."],
        return_documents: Some(true),
        top_n: Some(2),
    };
    let (st_rr, _, raw_rr) =
        request_raw_json(port, "/v1/rerank", &rr_req, auth_headers, None, 90)
            .map_err(String::from)?;
    let rr_status = if st_rr == 200 {
        let rr_json: Value = serde_json::from_slice(&raw_rr)
            .map_err(|e| format!("invalid /v1/rerank JSON: {e}"))?;
        let results = rr_json
            .get("results")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("missing results in /v1/rerank: {rr_json}"))?;
        if results.len() != 2 || !results[0].get("document").is_some_and(Value::is_object) {
            return Err(format!(
                "Unexpected /v1/rerank return_documents payload: {results:?}"
            ));
        }
        "200:return_documents".to_string()
    } else if st_rr == 400 || st_rr == 404 {
        validate_openai_error_envelope(&raw_rr, &[])?;
        format!("{st_rr}_validated")
    } else {
        return Err(format!(
            "Unexpected /v1/rerank status {st_rr}: {:?}",
            String::from_utf8_lossy(&raw_rr[..raw_rr.len().min(200)])
        ));
    };

    Ok(ExtendedEndpointsReport {
        messages_sync_and_sse: true,
        responses_sync_and_sse: true,
        embeddings: emb_status,
        rerank: rr_status,
    })
}

fn benchmark(
    port: u16,
    args: &VerifyArgs,
    auth_headers: &[(&str, &str)],
) -> Result<BenchmarkReport, String> {
    let question = chat_payload("Answer just the number. 17+25=?", false, None);
    let first = request_post_json(port, CHAT, &question, auth_headers)?;
    let answer = &first["choices"][0]["message"];
    let ans_content = answer["content"].as_str().unwrap_or("");
    let has_reasoning = answer
        .get("reasoning_content")
        .is_some_and(|v| !v.is_null() && v.as_str() != Some(""));
    if ans_content.trim() != "42" || has_reasoning {
        return Err(format!(
            "Incorrect short answer or reasoning leak: {answer}"
        ));
    }

    let mut no_disk_headers = auth_headers.to_vec();
    no_disk_headers.push(("X-Prism-No-Disk-Cache", "true"));
    for attempt in 0..2 {
        let (st_ndc, hdr_ndc, body_ndc) =
            request_raw_json(port, CHAT, &question, &no_disk_headers, None, 90)
                .map_err(String::from)?;
        if st_ndc != 200 {
            return Err(format!(
                "no_disk_cache chat failed on attempt {}: {st_ndc} {:?}",
                attempt + 1,
                String::from_utf8_lossy(&body_ndc[..body_ndc.len().min(200)])
            ));
        }
        let zeroized = hdr_ndc.get("x-prism-zeroized").map(String::as_str);
        let disk_bytes = hdr_ndc.get("x-prism-disk-write-bytes").map(String::as_str);
        let cache_status = hdr_ndc
            .get("x-prism-cache-status")
            .map(|s| s.to_ascii_lowercase());
        if zeroized != Some("true")
            || disk_bytes != Some("0")
            || cache_status.as_deref() != Some("bypass")
        {
            return Err(format!("Missing no_disk_cache audit headers: {hdr_ndc:?}"));
        }
        let ndc_json: Value = serde_json::from_slice(&body_ndc)
            .map_err(|e| format!("invalid no_disk_cache JSON: {e}"))?;
        let ndc_msg = &ndc_json["choices"][0]["message"];
        let ndc_content = ndc_msg["content"].as_str().unwrap_or("");
        let ndc_reasoning = ndc_msg
            .get("reasoning_content")
            .is_some_and(|v| !v.is_null() && v.as_str() != Some(""));
        if ndc_content.trim() != "42" || ndc_reasoning {
            return Err(format!(
                "Incorrect no_disk_cache answer or reasoning leak: {ndc_msg}"
            ));
        }
    }

    let stream_question = chat_payload("Answer just the number. 17+25=?", false, Some(true));
    let stream_bytes = serialize_body(&stream_question).map_err(String::from)?;
    let raw_stream = String::from_utf8(request_bytes(
        port,
        CHAT,
        Some(&stream_bytes),
        true,
        auth_headers,
        None,
    )?)
    .map_err(|e| format!("non-UTF8 chat stream: {e}"))?;
    let events: Vec<&str> = raw_stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    if events.last().copied() != Some("[DONE]") {
        return Err("Incomplete response stream".to_string());
    }
    let mut pieces = String::new();
    for event in &events[..events.len() - 1] {
        let parsed: Value = serde_json::from_str(event)
            .map_err(|e| format!("invalid chat stream event JSON: {e}"))?;
        if let Some(choices) = parsed["choices"].as_array() {
            for choice in choices {
                if let Some(c) = choice["delta"]["content"].as_str() {
                    pieces.push_str(c);
                }
            }
        }
    }
    if pieces.trim() != "42" {
        return Err(format!("Unexpected stream: {pieces:?}"));
    }

    let query = chat_payload(
        "Write the numbers one to fifty in ascending order",
        args.thinking,
        None,
    );
    let warm_first = request_post_json(port, CHAT, &query, auth_headers)?;
    let warm_second = request_post_json(port, CHAT, &query, auth_headers)?;
    let warm_cached = warm_second["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    if warm_cached == 0 {
        return Err(format!(
            "Expected default prefix cache reuse on repeat request: first={} second={}",
            warm_first["usage"], warm_second["usage"]
        ));
    }

    let mut samples = Vec::new();
    let mut ms_values = Vec::new();
    let bench_nonce = &generate_random_hex_16bytes()[..12];

    for i in 0..=args.runs {
        let salt = format!("verify-cold-{bench_nonce}-{i}");
        let mut cold_headers = auth_headers.to_vec();
        cold_headers.push(("X-Prism-Cache-Salt", &salt));
        let begin = Instant::now();
        let out = request_post_json(port, CHAT, &query, &cold_headers)?;
        let ms = begin.elapsed().as_secs_f64() * 1000.0;
        let usage = &out["usage"];
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        let completion = usage["completion_tokens"].as_u64().unwrap_or(0);
        if cached != 0 || completion != OUTPUT_TOKENS {
            return Err(format!("Unmatched work: {usage}"));
        }
        let msg = &out["choices"][0]["message"];
        let text = format!(
            "{}{}",
            msg["reasoning_content"].as_str().unwrap_or(""),
            msg["content"].as_str().unwrap_or("")
        );
        if text.trim().is_empty() {
            return Err("Empty generation".to_string());
        }
        if i > 0 {
            let ms_rounded = (ms * 100.0).round() / 100.0;
            ms_values.push(ms_rounded);
            samples.push(BenchmarkSample {
                ms: ms_rounded,
                prompt_tokens: usage["prompt_tokens"].clone(),
                text_sha256: sha256_bytes(text.trim().as_bytes()),
            });
        }
    }

    ms_values.sort_by(f64::total_cmp);
    let median_ms = if ms_values.len() % 2 == 1 {
        ms_values[ms_values.len() / 2]
    } else {
        let mid = ms_values.len() / 2;
        (ms_values[mid - 1] + ms_values[mid]) / 2.0
    };

    Ok(BenchmarkReport {
        thinking: args.thinking,
        output_tokens: OUTPUT_TOKENS,
        no_disk_cache_verified: true,
        default_prefix_cache_hit_tokens: warm_cached,
        samples,
        median_ms,
    })
}

pub fn run_verify_release(args: VerifyArgs) -> Result<(), String> {
    if args.runs < 1 {
        return Err("--runs must be positive".to_string());
    }
    if args.model.is_none() && !args.allow_no_model {
        return Err("--model is required unless --allow-no-model is explicitly set".to_string());
    }

    let folder = fs::canonicalize(&args.package)
        .map_err(|e| format!("failed to resolve package {}: {e}", args.package.display()))?;
    assert_no_startup_scripts(&folder)?;
    let exe_name = if cfg!(windows) { "prism.exe" } else { "prism" };
    let exe = folder.join(exe_name);
    let config = folder.join("engine.toml");

    let mut check_cfg_cmd = Command::new(&exe);
    check_cfg_cmd
        .arg("check-config")
        .arg("--config")
        .arg(&config)
        .stdout(Stdio::piped());
    let check_cfg_out = run_command_with_timeout(&mut check_cfg_cmd, Duration::from_secs(30), true)?;
    if !check_cfg_out.stdout.is_empty() {
        let _ = io::stderr().write_all(&check_cfg_out.stdout);
    }
    if !check_cfg_out.stderr.is_empty() {
        let _ = io::stderr().write_all(&check_cfg_out.stderr);
    }
    if !check_cfg_out.status.success() {
        return Err(format!(
            "check-config failed with status {}",
            check_cfg_out.status
        ));
    }

    let mut doctor_cmd = Command::new(&exe);
    doctor_cmd.args(["--json", "doctor"]);
    let doctor_out = run_command_with_timeout(&mut doctor_cmd, Duration::from_secs(30), true)?;
    if !doctor_out.status.success() {
        return Err(format!(
            "doctor failed with status {}: {}",
            doctor_out.status,
            String::from_utf8_lossy(&doctor_out.stderr)
        ));
    }
    let doctor_report: Value = serde_json::from_slice(&doctor_out.stdout)
        .map_err(|e| format!("invalid doctor JSON: {e}"))?;
    let selected_backend = doctor_report
        .get("selected_backend")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Invalid doctor report: {doctor_report}"))?
        .to_string();
    let backends = doctor_report
        .get("backends")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| format!("Invalid doctor report: {doctor_report}"))?;
    let available_backends: Vec<Value> = backends
        .iter()
        .filter(|b| b.get("status").and_then(Value::as_str) == Some("available"))
        .filter_map(|b| b.get("id").cloned())
        .collect();
    if available_backends.is_empty() {
        return Err(format!(
            "No available backend reported by doctor: {doctor_report}"
        ));
    }
    let doctor_summary = DoctorSummary {
        selected_backend,
        selected_id: doctor_report
            .get("selected_id")
            .cloned()
            .unwrap_or(Value::Null),
        available_backends,
    };

    let listener = TcpListener::bind((HOST, 0))
        .map_err(|e| format!("failed to bind ephemeral port on {HOST}: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to inspect local_addr: {e}"))?
        .port();
    drop(listener);

    let admin_key = format!("prism-verify-admin-{}", generate_random_hex_16bytes());
    let infer_key = format!("prism-verify-infer-{}", generate_random_hex_16bytes());
    let infer_sha256 = sha256_bytes(infer_key.as_bytes());

    let tmp = tempfile::tempdir().map_err(|e| format!("failed to create tempdir: {e}"))?;
    let runtime_config = tmp.path().join("engine.toml");
    let mut base_toml = fs::read_to_string(&config)
        .map_err(|e| format!("failed to read {}: {e}", config.display()))?
        .trim_end()
        .to_string();
    let mut batch_configured = toml_has_batch_dir(&base_toml)?;
    if let Some(ref bd) = args.batch_dir {
        let target_batch = if bd == "auto" {
            tmp.path().join("batches")
        } else {
            fs::canonicalize(bd).unwrap_or_else(|_| PathBuf::from(bd))
        };
        fs::create_dir_all(&target_batch)
            .map_err(|e| format!("failed to create batch_dir {}: {e}", target_batch.display()))?;
        base_toml = inject_batch_dir(&base_toml, &target_batch)?;
        batch_configured = true;
    }

    let final_toml = format!(
        "{base_toml}\n\n[[enterprise.api_keys]]\nkey_sha256 = \"{infer_sha256}\"\nrole = \"inference\"\nscope = \"verify-release-inference\"\n"
    );
    fs::write(&runtime_config, final_toml)
        .map_err(|e| format!("failed to write runtime config: {e}"))?;

    let mut serve_cmd = Command::new(&exe);
    serve_cmd
        .arg("serve")
        .arg("--config")
        .arg(&runtime_config)
        .arg("--tcp")
        .arg(format!("{HOST}:{port}"))
        .arg("--backend")
        .arg(args.backend.as_str())
        .arg("--prism-cache-dir")
        .arg(tmp.path());
    if let Some(ref model_path) = args.model {
        let resolved_model = fs::canonicalize(model_path)
            .map_err(|e| format!("failed to resolve model {}: {e}", model_path.display()))?;
        serve_cmd
            .arg("--model-dir")
            .arg(resolved_model)
            .args(["--served-model-name", "test", "--max-model-len", "2048"]);
    }
    serve_cmd
        .current_dir(tmp.path())
        .env("PRISM_ADMIN_API_KEY", &admin_key)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    let begin = Instant::now();
    let child = serve_cmd
        .spawn()
        .map_err(|e| format!("failed to start prism serve: {e}"))?;
    let mut guard = ChildGuard::new(child);

    let status_json: Value = loop {
        if let Some(exit_status) = guard.poll_exit()? {
            return Err(format!(
                "Startup failed or exited early, exit status {exit_status}"
            ));
        }
        if begin.elapsed() >= Duration::from_secs(180) {
            return Err("Startup timed out after 180s".to_string());
        }
        match request_raw(port, "/healthz", None, false, &[], None, 2) {
            Ok((200, _, body)) => {
                let parsed: Value = serde_json::from_slice(&body)
                    .map_err(|e| format!("invalid /healthz JSON: {e}"))?;
                break parsed;
            }
            Ok((code, _, _)) => {
                return Err(format!("/healthz returned unexpected status {code}"));
            }
            Err(HttpError::Transient(_)) => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(HttpError::Fatal(e)) => return Err(e),
        }
    };

    let startup_seconds = (begin.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
    let expected_version = fs::read_to_string(folder.join("VERSION"))
        .map_err(|e| format!("failed to read package VERSION: {e}"))?;
    if status_json.get("version").and_then(Value::as_str) != Some(expected_version.trim()) {
        return Err("Binary and VERSION disagree".to_string());
    }

    let html = String::from_utf8(request_bytes(port, "/dashboard", None, false, &[], None)?)
        .map_err(|e| format!("non-UTF8 /dashboard HTML: {e}"))?;
    let assets_re = Regex::new(r"\./assets/([\w.-]+)")
        .map_err(|e| format!("assets regex error: {e}"))?;
    let assets: Vec<String> = assets_re
        .captures_iter(&html)
        .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
        .collect();
    if assets.len() < 2 {
        return Err("Missing Studio assets".to_string());
    }
    for asset in &assets {
        let bytes = request_bytes(port, &format!("/assets/{asset}"), None, false, &[], None)?;
        if bytes.len() < 500 {
            return Err("Missing Studio assets".to_string());
        }
    }

    let security_checks = verify_security_and_no_disk_cache(port, &admin_key, &infer_key)?;
    let infer_bearer = format!("Bearer {infer_key}");
    let admin_bearer = format!("Bearer {admin_key}");
    let auth_headers = [("Authorization", infer_bearer.as_str())];
    let admin_headers = [("Authorization", admin_bearer.as_str())];

    let models_json = request_get_json(port, "/v1/models", &auth_headers, None)?;
    let models = models_json
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing data array in /v1/models: {models_json}"))?;

    let protocol_errors = verify_protocol_error_semantics(port, &auth_headers)?;
    let files_batches = verify_files_and_batches(port, &admin_headers, batch_configured)?;

    let (prom_status, prom_headers, prom_bytes) =
        request_raw(port, "/metrics", None, false, &auth_headers, None, 90)
            .map_err(String::from)?;
    if prom_status != 200
        || !prom_headers
            .get("content-type")
            .is_some_and(|ct| ct.contains("text/plain"))
    {
        return Err(format!(
            "Unexpected /metrics response: {prom_status} {prom_headers:?}"
        ));
    }
    let model_ids: Vec<String> = models
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let prom_text =
        String::from_utf8(prom_bytes).map_err(|e| format!("non-UTF8 /metrics body: {e}"))?;
    let metrics_check = validate_prometheus_metrics(
        &prom_text,
        if model_ids.is_empty() {
            None
        } else {
            Some(&model_ids)
        },
    )?;

    let report = if let Some(ref model_path) = args.model {
        if models.len() != 1
            || models[0].get("runtime_status").and_then(Value::as_str) != Some("ready")
        {
            return Err(format!("Model unavailable: {models:?}"));
        }
        let backend = models[0]
            .get("active_backend")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("missing active_backend in {models:?}"))?
            .to_string();
        if args.backend != BackendArg::Auto && backend != args.backend.as_str() {
            return Err(format!(
                "Requested {}, got {backend}",
                args.backend.as_str()
            ));
        }
        let extended = verify_extended_model_endpoints(port, &auth_headers)?;
        let bench = benchmark(port, &args, &auth_headers)?;
        let model_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
            .to_string();
        VerifyReport {
            startup_seconds,
            doctor: doctor_summary,
            studio_assets: assets,
            security_checks,
            protocol_errors,
            files_batches,
            metrics_check,
            model_verification_skipped: None,
            model: Some(model_name),
            backend: Some(backend),
            extended_endpoints: Some(extended),
            thinking: Some(bench.thinking),
            output_tokens: Some(bench.output_tokens),
            no_disk_cache_verified: Some(bench.no_disk_cache_verified),
            default_prefix_cache_hit_tokens: Some(bench.default_prefix_cache_hit_tokens),
            samples: Some(bench.samples),
            median_ms: Some(bench.median_ms),
        }
    } else {
        if !models.is_empty() {
            return Err("Expected an empty model list".to_string());
        }
        VerifyReport {
            startup_seconds,
            doctor: doctor_summary,
            studio_assets: assets,
            security_checks,
            protocol_errors,
            files_batches,
            metrics_check,
            model_verification_skipped: Some(true),
            model: None,
            backend: None,
            extended_endpoints: None,
            thinking: None,
            output_tokens: None,
            no_disk_cache_verified: None,
            default_prefix_cache_hit_tokens: None,
            samples: None,
            median_ms: None,
        }
    };

    guard.shutdown()?;
    let json_out = serde_json::to_string(&report)
        .map_err(|e| format!("failed to serialize verify result: {e}"))?;
    println!("{json_out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_http_client_content_length_and_chunked() -> Result<(), String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();

        let handle = std::thread::spawn(move || {
            for stream_res in listener.incoming().take(2) {
                let Ok(mut stream) = stream_res else { break };
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.contains("/chunked") {
                    let resp = concat!(
                        "HTTP/1.1 200 OK\r\n",
                        "Content-Type: text/event-stream\r\n",
                        "Transfer-Encoding: chunked\r\n",
                        "\r\n",
                        "5\r\nhello\r\n",
                        "6\r\n world\r\n",
                        "0\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let body = br#"{"ok":true}"#;
                    let resp = format!(
                        "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Custom: val\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                }
            }
        });

        let (st1, hdr1, body1) =
            request_raw(port, "/json", None, false, &[], None, 5).map_err(String::from)?;
        assert_eq!(st1, 201);
        assert_eq!(hdr1.get("x-custom").map(String::as_str), Some("val"));
        assert_eq!(body1, br#"{"ok":true}"#);

        let (st2, _, body2) =
            request_raw(port, "/chunked", None, false, &[], None, 5).map_err(String::from)?;
        assert_eq!(st2, 200);
        assert_eq!(body2, b"hello world");

        let _ = handle.join();
        Ok(())
    }

    #[test]
    fn test_batch_dir_toml_injection() -> Result<(), String> {
        let base = "[server]\nport = 8080\n[enterprise]\nenabled = true\n";
        assert!(!toml_has_batch_dir(base)?);
        let injected = inject_batch_dir(base, Path::new("/tmp/batches"))?;
        assert!(toml_has_batch_dir(&injected)?);
        assert!(injected.contains("batch_dir = \"/tmp/batches\""));

        let no_ent = "[server]\nport = 8080";
        let injected2 = inject_batch_dir(no_ent, Path::new("/tmp/b2"))?;
        assert!(injected2.contains("[enterprise]\nbatch_dir = \"/tmp/b2\""));
        Ok(())
    }

    #[test]
    fn test_sse_and_envelope_validators() -> Result<(), String> {
        let sse = "event: message_start\ndata: {}\n\nevent: content_block_start\ndata: {}\n\nevent: content_block_delta\ndata: {\"delta\":{\"type\":\"text_delta\",\"text\":\"42\"}}\n\nevent: content_block_stop\ndata: {}\n\nevent: message_delta\ndata: {}\n\nevent: message_stop\ndata: {}\n\n";
        assert_eq!(validate_anthropic_messages_stream(sse)?, "42");

        let resp_sse = "data: {\"type\":\"response.created\"}\n\ndata: {\"type\":\"response.in_progress\"}\n\ndata: {\"type\":\"response.output_item.added\"}\n\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"42\"}\n\ndata: {\"type\":\"response.output_item.done\"}\n\ndata: {\"type\":\"response.completed\"}\n\ndata: [DONE]\n\n";
        assert_eq!(validate_responses_stream(resp_sse)?, "42");

        let b64 = base64::engine::general_purpose::STANDARD.encode(
            [1.0f32, -2.5f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<u8>>(),
        );
        assert_eq!(decode_base64_embedding(&b64)?, vec![1.0f32, -2.5f32]);

        let prom = "# HELP prism_infer_active_requests active\n# TYPE prism_infer_active_requests gauge\nprism_infer_active_requests{model=\"m1\"} 0\nprism_infer_max_concurrency 4\nprism_infer_requests_total 1\nprism_infer_tokens_total 10\nprism_infer_state_pool_blocks_used 0\nprism_infer_ttft_seconds_bucket 1\nprism_infer_tpot_seconds_bucket 1\n";
        assert!(validate_prometheus_metrics(prom, Some(&["m1".to_string()])).is_ok());
        assert!(validate_prometheus_metrics(&prom.replace("m1", "all"), None).is_err());

        assert!(
            validate_openai_error_envelope(
                br#"{"error":{"message":"bad","type":"invalid_request_error"}}"#,
                &["invalid_request_error"]
            )
            .is_ok()
        );
        assert!(
            validate_anthropic_error_envelope(
                br#"{"type":"error","error":{"type":"not_found_error","message":"missing"}}"#,
                &["not_found_error"]
            )
            .is_ok()
        );
        Ok(())
    }
}
