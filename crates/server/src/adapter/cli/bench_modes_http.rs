//! HTTP streaming client (OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`) and mode runners for `prism bench`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use prism_engine::loader::pull::ensure_rustls_provider;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::domain::{
    ApiErrorEnvelope, DevicesHealthzResponse, PredictionConfig, PredictionContent, PredictionType,
};

use super::super::super::CliError;
use super::super::super::client::SseDecoder;
use super::super::super::client_dto::{ChatClientRequest, ClientChatMessage, ClientStreamOptions};
use super::super::bench_metrics::{BenchProbeClient, HttpResourceMonitor, HttpServerSample};
use super::super::{
    BenchMode, BenchReport, BenchRunSample, BenchSummaryMeta, BenchTask, build_context_prompt,
    build_multiturn_followup, summarize_bench,
};
use super::{
    BenchExecConfig, DEFAULT_CONNECT_TIMEOUT_SECS, ExecTurnOutcome, StreamTurnOpts,
    envelope_for_run, sample_from_outcome, should_cancel_sample, wait_cancel,
};

const ANTHROPIC_API_VERSION: &str = "2023-06-01";

#[derive(Debug, Deserialize)]
struct BenchPromptTokensDetailsDto {
    #[serde(default)]
    cached_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct BenchUsageDto {
    prompt_tokens: usize,
    completion_tokens: usize,
    #[serde(default)]
    prompt_tokens_details: Option<BenchPromptTokensDetailsDto>,
}

#[derive(Debug, Deserialize)]
struct BenchChunkDeltaDto {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BenchChunkChoiceDto {
    delta: BenchChunkDeltaDto,
}

#[derive(Debug, Deserialize)]
struct BenchSseChunkDto {
    #[serde(default)]
    choices: Vec<BenchChunkChoiceDto>,
    #[serde(default)]
    usage: Option<BenchUsageDto>,
}

#[derive(Debug, Serialize)]
struct AnthropicBenchRequest {
    model: String,
    messages: Vec<ClientChatMessage>,
    max_tokens: usize,
    stream: bool,
    temperature: f32,
}

#[derive(Debug, Default)]
struct AnthropicUsageTracker {
    input_tokens: usize,
    cache_creation_input_tokens: usize,
    cache_read_input_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseUsageDto {
    #[serde(default)]
    input_tokens: Option<usize>,
    #[serde(default)]
    cache_creation_input_tokens: Option<usize>,
    #[serde(default)]
    cache_read_input_tokens: Option<usize>,
    #[serde(default)]
    output_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseMessageStartDto {
    #[serde(default)]
    usage: Option<AnthropicSseUsageDto>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseDeltaDto {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseErrorBodyDto {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSsePayloadDto {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    message: Option<AnthropicSseMessageStartDto>,
    #[serde(default)]
    delta: Option<AnthropicSseDeltaDto>,
    #[serde(default)]
    usage: Option<AnthropicSseUsageDto>,
    #[serde(default)]
    error: Option<AnthropicSseErrorBodyDto>,
}

#[derive(Debug, Deserialize)]
struct AnthropicHttpErrorEnvelopeDto {
    error: AnthropicSseErrorBodyDto,
}

#[derive(Clone)]
pub(crate) struct BenchHttpClient {
    base_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

impl BenchHttpClient {
    pub(crate) fn new(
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

    fn auth_headers_optional(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(key) = self
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            && let Ok(mut val) = HeaderValue::from_str(&format!("Bearer {key}"))
        {
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
        }
        headers
    }

    fn headers(
        &self,
        cache_salt: &str,
        no_disk_cache: bool,
        is_anthropic: bool,
    ) -> Result<HeaderMap, CliError> {
        let mut headers = HeaderMap::new();
        if let Some(key) = self
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            let mut bearer = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|e| CliError::usage(format!("invalid API key header: {e}")))?;
            bearer.set_sensitive(true);
            headers.insert(AUTHORIZATION, bearer);
            if is_anthropic {
                let mut x_key = HeaderValue::from_str(key)
                    .map_err(|e| CliError::usage(format!("invalid x-api-key header: {e}")))?;
                x_key.set_sensitive(true);
                headers.insert(HeaderName::from_static("x-api-key"), x_key);
            }
        }
        if is_anthropic {
            headers.insert(
                HeaderName::from_static("anthropic-version"),
                HeaderValue::from_static(ANTHROPIC_API_VERSION),
            );
        }
        let salt_val = HeaderValue::from_str(cache_salt)
            .map_err(|e| CliError::usage(format!("invalid cache salt header: {e}")))?;
        headers.insert(HeaderName::from_static("x-prism-cache-salt"), salt_val);
        if no_disk_cache {
            headers.insert(
                HeaderName::from_static("x-prism-no-disk-cache"),
                HeaderValue::from_static("true"),
            );
        }
        Ok(headers)
    }

    pub(in super::super) async fn query_server_sample(&self) -> Option<HttpServerSample> {
        let headers = self.auth_headers_optional();
        let url = format!("{}/healthz/devices", self.base_url.trim_end_matches('/'));
        let resp = self.client.get(url).headers(headers).send().await.ok()?;
        if !resp.status().is_success() && resp.status().as_u16() != 503 {
            return None;
        }
        let dto = resp.json::<DevicesHealthzResponse>().await.ok()?;
        Some(HttpServerSample::from_healthz(&dto))
    }

    pub(in super::super) async fn query_metrics_text(&self) -> Option<String> {
        let headers = self.auth_headers_optional();
        let url = format!("{}/metrics", self.base_url.trim_end_matches('/'));
        let resp = self.client.get(url).headers(headers).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.text().await.ok()
    }

    async fn stream_turn(
        &self,
        task: BenchTask,
        model_id: &str,
        messages: Vec<ClientChatMessage>,
        turn: StreamTurnOpts<'_>,
        global_cancel: &AtomicBool,
    ) -> Result<ExecTurnOutcome, CliError> {
        match task {
            BenchTask::Chat => self.stream_chat(model_id, messages, turn, global_cancel).await,
            BenchTask::Messages => {
                self.stream_messages(model_id, messages, turn, global_cancel)
                    .await
            }
            BenchTask::Embedding | BenchTask::Rerank => Err(CliError::usage(
                "streaming chat/messages runner does not accept retrieval tasks",
            )),
        }
    }

    async fn stream_chat(
        &self,
        model_id: &str,
        messages: Vec<ClientChatMessage>,
        turn: StreamTurnOpts<'_>,
        global_cancel: &AtomicBool,
    ) -> Result<ExecTurnOutcome, CliError> {
        let headers = self.headers(turn.cache_salt, turn.no_disk_cache, false)?;
        let prediction = turn
            .prediction
            .filter(|s| !s.is_empty())
            .map(|text| PredictionConfig {
                kind: PredictionType::Content,
                content: PredictionContent::Text(text.to_owned()),
            });
        let req = ChatClientRequest {
            model: model_id.to_owned(),
            messages,
            stream: true,
            max_tokens: Some(turn.max_tokens),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            seed: None,
            enable_thinking: None,
            prediction,
            stream_options: Some(ClientStreamOptions {
                include_usage: true,
            }),
        };
        let url = format!(
            "{}/v1/chat/completions",
            self.base_url.trim_end_matches('/')
        );
        let started = Instant::now();
        let mut resp = self
            .client
            .post(url)
            .headers(headers)
            .header(CONTENT_TYPE, "application/json")
            .json(&req)
            .send()
            .await
            .map_err(|e| CliError::runtime(format!("HTTP request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| CliError::runtime(format!("HTTP read failed: {e}")))?;
            return Err(parse_http_err(status, &bytes));
        }

        let mut decoder = SseDecoder::new();
        let mut out = ExecTurnOutcome::default();
        let mut ttft_ms: Option<f64> = None;
        let mut done = false;
        loop {
            if global_cancel.load(Ordering::Acquire) {
                drop(resp);
                return Err(CliError::interrupted("benchmark interrupted"));
            }
            let next = tokio::select! {
                chunk = resp.chunk() => chunk.map_err(|e| CliError::runtime(format!("stream read failed: {e}")))?,
                () = wait_cancel(global_cancel) => {
                    drop(resp);
                    return Err(CliError::interrupted("benchmark interrupted"));
                }
            };
            let Some(chunk) = next else { break };
            for ev in decoder.push_chunk(&chunk) {
                if apply_sse_event(&ev.event, &ev.data, &started, &mut ttft_ms, &mut out)? {
                    done = true;
                    break;
                }
                if turn.cancel_mid_stream && ttft_ms.is_some() {
                    drop(resp);
                    out.cancelled = true;
                    out.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    out.ttft_ms = ttft_ms.unwrap_or(out.elapsed_ms);
                    return Ok(out);
                }
            }
            if done {
                break;
            }
        }
        if !done {
            for ev in decoder.finish() {
                if apply_sse_event(&ev.event, &ev.data, &started, &mut ttft_ms, &mut out)? {
                    break;
                }
            }
        }
        out.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        out.ttft_ms = ttft_ms.unwrap_or(out.elapsed_ms);
        Ok(out)
    }

    async fn stream_messages(
        &self,
        model_id: &str,
        messages: Vec<ClientChatMessage>,
        turn: StreamTurnOpts<'_>,
        global_cancel: &AtomicBool,
    ) -> Result<ExecTurnOutcome, CliError> {
        let headers = self.headers(turn.cache_salt, turn.no_disk_cache, true)?;
        let req = AnthropicBenchRequest {
            model: model_id.to_owned(),
            messages,
            max_tokens: turn.max_tokens,
            stream: true,
            temperature: 0.0,
        };
        let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));
        let started = Instant::now();
        let mut resp = self
            .client
            .post(url)
            .headers(headers)
            .header(CONTENT_TYPE, "application/json")
            .json(&req)
            .send()
            .await
            .map_err(|e| CliError::runtime(format!("HTTP request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| CliError::runtime(format!("HTTP read failed: {e}")))?;
            return Err(parse_http_err(status, &bytes));
        }

        let mut decoder = SseDecoder::new();
        let mut out = ExecTurnOutcome::default();
        let mut usage_tracker = AnthropicUsageTracker::default();
        let mut ttft_ms: Option<f64> = None;
        let mut done = false;
        loop {
            if global_cancel.load(Ordering::Acquire) {
                drop(resp);
                return Err(CliError::interrupted("benchmark interrupted"));
            }
            let next = tokio::select! {
                chunk = resp.chunk() => chunk.map_err(|e| CliError::runtime(format!("stream read failed: {e}")))?,
                () = wait_cancel(global_cancel) => {
                    drop(resp);
                    return Err(CliError::interrupted("benchmark interrupted"));
                }
            };
            let Some(chunk) = next else { break };
            for ev in decoder.push_chunk(&chunk) {
                if apply_anthropic_sse_event(
                    &ev.event,
                    &ev.data,
                    &started,
                    &mut ttft_ms,
                    &mut usage_tracker,
                    &mut out,
                )? {
                    done = true;
                    break;
                }
                if turn.cancel_mid_stream && ttft_ms.is_some() {
                    drop(resp);
                    out.cancelled = true;
                    out.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    out.ttft_ms = ttft_ms.unwrap_or(out.elapsed_ms);
                    return Ok(out);
                }
            }
            if done {
                break;
            }
        }
        if !done {
            for ev in decoder.finish() {
                if apply_anthropic_sse_event(
                    &ev.event,
                    &ev.data,
                    &started,
                    &mut ttft_ms,
                    &mut usage_tracker,
                    &mut out,
                )? {
                    break;
                }
            }
        }
        out.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        out.ttft_ms = ttft_ms.unwrap_or(out.elapsed_ms);
        Ok(out)
    }
}

fn apply_sse_event(
    event: &Option<String>,
    raw_data: &str,
    started: &Instant,
    ttft_ms: &mut Option<f64>,
    out: &mut ExecTurnOutcome,
) -> Result<bool, CliError> {
    let data = raw_data.trim();
    if data.is_empty() {
        return Ok(false);
    }
    if data == "[DONE]" {
        return Ok(true);
    }
    if event.as_deref() == Some("error") {
        if let Ok(err_env) = serde_json::from_str::<ApiErrorEnvelope>(data) {
            return Err(CliError::runtime(err_env.error.message));
        }
        return Err(CliError::runtime(data.to_owned()));
    }
    let chunk: BenchSseChunkDto = serde_json::from_str(data)?;
    if let Some(usage) = chunk.usage {
        out.prompt_tokens = usage.prompt_tokens;
        out.completion_tokens = usage.completion_tokens;
        out.cached_tokens = usage.prompt_tokens_details.map_or(0, |d| d.cached_tokens);
    }
    for choice in chunk.choices {
        if let Some(reasoning) = choice.delta.reasoning_content
            && !reasoning.is_empty()
            && ttft_ms.is_none()
        {
            *ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(content) = choice.delta.content
            && !content.is_empty()
        {
            if ttft_ms.is_none() {
                *ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            out.content.push_str(&content);
        }
    }
    Ok(false)
}

fn apply_anthropic_usage(
    usage: &AnthropicSseUsageDto,
    tracker: &mut AnthropicUsageTracker,
    out: &mut ExecTurnOutcome,
) {
    if let Some(input) = usage.input_tokens {
        tracker.input_tokens = input;
    }
    if let Some(cache_create) = usage.cache_creation_input_tokens {
        tracker.cache_creation_input_tokens = cache_create;
    }
    if let Some(cache_read) = usage.cache_read_input_tokens {
        tracker.cache_read_input_tokens = cache_read;
    }
    if let Some(output) = usage.output_tokens {
        out.completion_tokens = output;
    }
    out.cached_tokens = tracker.cache_read_input_tokens;
    out.prompt_tokens = tracker
        .input_tokens
        .saturating_add(tracker.cache_creation_input_tokens)
        .saturating_add(tracker.cache_read_input_tokens);
}

fn apply_anthropic_sse_event(
    event: &Option<String>,
    raw_data: &str,
    started: &Instant,
    ttft_ms: &mut Option<f64>,
    tracker: &mut AnthropicUsageTracker,
    out: &mut ExecTurnOutcome,
) -> Result<bool, CliError> {
    let data = raw_data.trim();
    if data.is_empty() {
        return Ok(false);
    }
    if event.as_deref() == Some("error") {
        if let Ok(parsed) = serde_json::from_str::<AnthropicSsePayloadDto>(data)
            && let Some(msg) = parsed.error.and_then(|e| e.message)
        {
            return Err(CliError::runtime(msg));
        }
        return Err(CliError::runtime(data.to_owned()));
    }
    let payload: AnthropicSsePayloadDto = serde_json::from_str(data)?;
    let kind = event.as_deref().or(payload.kind.as_deref()).unwrap_or("");
    match kind {
        "error" => {
            let msg = payload
                .error
                .and_then(|e| e.message)
                .unwrap_or_else(|| data.to_owned());
            return Err(CliError::runtime(msg));
        }
        "message_start" => {
            if let Some(usage) = payload.message.and_then(|m| m.usage) {
                apply_anthropic_usage(&usage, tracker, out);
            }
        }
        "content_block_delta" => {
            if let Some(delta) = payload.delta {
                if let Some(thinking) = delta.thinking
                    && !thinking.is_empty()
                    && ttft_ms.is_none()
                {
                    *ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                if (delta.kind.as_deref() == Some("text_delta") || delta.text.is_some())
                    && let Some(text) = delta.text
                    && !text.is_empty()
                {
                    if ttft_ms.is_none() {
                        *ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    out.content.push_str(&text);
                }
            }
        }
        "message_delta" => {
            if let Some(usage) = payload.usage {
                apply_anthropic_usage(&usage, tracker, out);
            }
        }
        "message_stop" => return Ok(true),
        _ => {}
    }
    Ok(false)
}

fn parse_http_err(status: reqwest::StatusCode, bytes: &[u8]) -> CliError {
    if let Ok(env) = serde_json::from_slice::<ApiErrorEnvelope>(bytes) {
        let code = env
            .error
            .code
            .as_deref()
            .map_or_else(String::new, |c| format!(" [{c}]"));
        return CliError::runtime(format!(
            "HTTP {}{code}: {}",
            status.as_u16(),
            env.error.message
        ));
    }
    if let Ok(env) = serde_json::from_slice::<AnthropicHttpErrorEnvelopeDto>(bytes) {
        let code = env
            .error
            .kind
            .as_deref()
            .map_or_else(String::new, |c| format!(" [{c}]"));
        let msg = env
            .error
            .message
            .unwrap_or_else(|| String::from_utf8_lossy(bytes).trim().to_owned());
        return CliError::runtime(format!("HTTP {}{code}: {msg}", status.as_u16()));
    }
    CliError::runtime(format!(
        "HTTP {}: {}",
        status.as_u16(),
        String::from_utf8_lossy(bytes).trim()
    ))
}

pub(crate) async fn run_http_modes(
    client: BenchHttpClient,
    model_id: &str,
    cfg: &BenchExecConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<BenchReport, CliError> {
    let base_msgs = vec![ClientChatMessage {
        role: "user".to_owned(),
        content: cfg.prompt_text.clone(),
    }];
    let prediction = cfg.prediction.as_deref();
    for idx in 0..cfg.warmup {
        let (salt, no_disk) = envelope_for_run(cfg, &format!("w{idx}"), true);
        let _ = client
            .stream_turn(
                cfg.task,
                model_id,
                base_msgs.clone(),
                StreamTurnOpts {
                    max_tokens: cfg.max_tokens,
                    cache_salt: &salt,
                    no_disk_cache: no_disk,
                    cancel_mid_stream: false,
                    prediction,
                },
                cancel,
            )
            .await?;
    }

    let monitor = HttpResourceMonitor::start(BenchProbeClient::Bench(client.clone())).await;
    let wall_start = Instant::now();
    let samples = match cfg.mode {
        BenchMode::Single => {
            let mut out = Vec::with_capacity(cfg.runs);
            for idx in 0..cfg.runs {
                let (salt, no_disk) = envelope_for_run(cfg, &format!("s{idx}"), false);
                let mid_cancel = should_cancel_sample(idx, cfg.mix_cancel_rate);
                let res = client
                    .stream_turn(
                        cfg.task,
                        model_id,
                        base_msgs.clone(),
                        StreamTurnOpts {
                            max_tokens: cfg.max_tokens,
                            cache_salt: &salt,
                            no_disk_cache: no_disk,
                            cancel_mid_stream: mid_cancel,
                            prediction,
                        },
                        cancel,
                    )
                    .await?;
                out.push(sample_from_outcome(idx + 1, &res));
            }
            out
        }
        BenchMode::MultiTurn => {
            let mut history = Vec::with_capacity(cfg.turns * 2);
            let mut out = Vec::with_capacity(cfg.turns);
            for turn in 0..cfg.turns {
                let content = if turn == 0 {
                    cfg.prompt_text.clone()
                } else {
                    build_multiturn_followup(turn, cfg.prompt_len)
                };
                history.push(ClientChatMessage {
                    role: "user".to_owned(),
                    content,
                });
                let (salt, no_disk) = envelope_for_run(cfg, &format!("t{turn}"), false);
                let mid_cancel = should_cancel_sample(turn, cfg.mix_cancel_rate);
                let res = client
                    .stream_turn(
                        cfg.task,
                        model_id,
                        history.clone(),
                        StreamTurnOpts {
                            max_tokens: cfg.max_tokens,
                            cache_salt: &salt,
                            no_disk_cache: no_disk,
                            cancel_mid_stream: mid_cancel,
                            prediction,
                        },
                        cancel,
                    )
                    .await?;
                out.push(sample_from_outcome(turn + 1, &res));
                let reply = if res.content.trim().is_empty() {
                    "ok".to_owned()
                } else {
                    res.content
                };
                history.push(ClientChatMessage {
                    role: "assistant".to_owned(),
                    content: reply,
                });
            }
            out
        }
        BenchMode::LongContext => {
            let mut out = Vec::with_capacity(cfg.context_lens.len());
            for (idx, &ctx_words) in cfg.context_lens.iter().enumerate() {
                let msgs = vec![ClientChatMessage {
                    role: "user".to_owned(),
                    content: build_context_prompt(cfg.base_prompt.as_deref(), ctx_words),
                }];
                let (salt, no_disk) = envelope_for_run(cfg, &format!("lc{idx}"), false);
                let mid_cancel = should_cancel_sample(idx, cfg.mix_cancel_rate);
                let res = client
                    .stream_turn(
                        cfg.task,
                        model_id,
                        msgs,
                        StreamTurnOpts {
                            max_tokens: cfg.max_tokens,
                            cache_salt: &salt,
                            no_disk_cache: no_disk,
                            cancel_mid_stream: mid_cancel,
                            prediction,
                        },
                        cancel,
                    )
                    .await?;
                out.push(sample_from_outcome(idx + 1, &res));
            }
            out
        }
        BenchMode::Concurrent => {
            let sem = Arc::new(Semaphore::new(cfg.concurrency.max(1)));
            let mut set = JoinSet::new();
            for idx in 0..cfg.runs {
                let permit = Arc::clone(&sem)
                    .acquire_owned()
                    .await
                    .map_err(|_| CliError::runtime("concurrency semaphore closed"))?;
                let c = client.clone();
                let task = cfg.task;
                let mid = model_id.to_owned();
                let msgs = base_msgs.clone();
                let max_tokens = cfg.max_tokens;
                let pred = cfg.prediction.clone();
                let (salt, no_disk) = envelope_for_run(cfg, &format!("c{idx}"), false);
                let mid_cancel = should_cancel_sample(idx, cfg.mix_cancel_rate);
                let cancel_flag = Arc::clone(cancel);
                set.spawn(async move {
                    let _permit = permit;
                    let res = c
                        .stream_turn(
                            task,
                            &mid,
                            msgs,
                            StreamTurnOpts {
                                max_tokens,
                                cache_salt: &salt,
                                no_disk_cache: no_disk,
                                cancel_mid_stream: mid_cancel,
                                prediction: pred.as_deref(),
                            },
                            &cancel_flag,
                        )
                        .await?;
                    Ok::<BenchRunSample, CliError>(sample_from_outcome(idx + 1, &res))
                });
            }
            let mut out = Vec::with_capacity(cfg.runs);
            while let Some(joined) = set.join_next().await {
                out.push(
                    joined
                        .map_err(|e| CliError::runtime(format!("concurrent task failed: {e}")))??,
                );
            }
            out.sort_by_key(|s| s.run);
            out
        }
        BenchMode::DecodeFloor => {
            return Err(CliError::usage(
                "--mode decode-floor runs standalone hardware benchmarks without a model target",
            ));
        }
    };
    let wall_elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let resources = monitor.finish().await;

    Ok(summarize_bench(
        BenchSummaryMeta {
            model_id,
            route: "http",
            task: cfg.task,
            mode: cfg.mode,
            concurrency: cfg.concurrency,
            warmup: cfg.warmup,
            wall_elapsed_ms,
            peak_vram_bytes: resources.peak_vram_bytes,
            peak_rss_bytes: resources.peak_rss_bytes,
            peak_open_fds: resources.peak_open_fds,
            physical_disk_read_bytes: resources.physical_disk_read_bytes,
        },
        samples,
    ))
}
