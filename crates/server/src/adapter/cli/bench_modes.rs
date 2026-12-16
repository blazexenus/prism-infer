//! Mode runners (`single`, `multi-turn`, `long-context`, `concurrent`) for `prism bench`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use prism_engine::facade::InProcessEngine;
use prism_engine::loader::pull::ensure_rustls_provider;
use prism_engine::runtime::causal_lm::SamplingParams;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_protocol::EngineSubmitEnvelope;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::domain::ApiErrorEnvelope;

use super::super::CliError;
use super::super::client::SseDecoder;
use super::super::client_dto::{ChatClientRequest, ClientChatMessage, ClientStreamOptions};
use super::{
    BenchMode, BenchReport, BenchRunSample, build_context_prompt, build_multiturn_followup,
    build_sample, summarize_bench,
};

const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 15;
const STREAM_POLL_INTERVAL_MS: u64 = 20;

pub(super) struct BenchExecConfig {
    pub(super) mode: BenchMode,
    pub(super) base_prompt: Option<String>,
    pub(super) prompt_text: String,
    pub(super) prompt_len: usize,
    pub(super) warmup: usize,
    pub(super) runs: usize,
    pub(super) turns: usize,
    pub(super) context_lens: Vec<usize>,
    pub(super) concurrency: usize,
    pub(super) max_tokens: usize,
    pub(super) reuse_prefix: bool,
    pub(super) session_id: String,
}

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

#[derive(Debug, Default)]
struct ExecTurnOutcome {
    content: String,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    elapsed_ms: f64,
}

#[derive(Clone)]
pub(super) struct BenchHttpClient {
    base_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

impl BenchHttpClient {
    pub(super) fn new(
        base_url: String,
        api_key: Option<String>,
        timeout_secs: u64,
    ) -> Result<Self, CliError> {
        ensure_rustls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
            .read_timeout(Duration::from_secs(timeout_secs.max(1)))
            .build()?;
        Ok(Self { base_url, api_key, client })
    }

    fn headers(&self, cache_salt: &str, no_disk_cache: bool) -> Result<HeaderMap, CliError> {
        let mut headers = HeaderMap::new();
        if let Some(key) = self.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
            let mut val = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|e| CliError::usage(format!("invalid API key header: {e}")))?;
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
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

    async fn stream_chat(
        &self,
        model_id: &str,
        messages: Vec<ClientChatMessage>,
        max_tokens: usize,
        cache_salt: &str,
        no_disk_cache: bool,
        cancel: &AtomicBool,
    ) -> Result<ExecTurnOutcome, CliError> {
        let headers = self.headers(cache_salt, no_disk_cache)?;
        let req = ChatClientRequest {
            model: model_id.to_owned(),
            messages,
            stream: true,
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            seed: None,
            enable_thinking: None,
            stream_options: Some(ClientStreamOptions { include_usage: true }),
        };
        let url = format!("{}/v1/chat/completions", self.base_url.trim_end_matches('/'));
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
            let bytes = resp.bytes().await.map_err(|e| CliError::runtime(format!("HTTP read failed: {e}")))?;
            return Err(parse_http_err(status, &bytes));
        }

        let mut decoder = SseDecoder::new();
        let mut out = ExecTurnOutcome::default();
        let mut ttft_ms: Option<f64> = None;
        let mut done = false;
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(CliError::interrupted("benchmark interrupted"));
            }
            let next = tokio::select! {
                chunk = resp.chunk() => chunk.map_err(|e| CliError::runtime(format!("stream read failed: {e}")))?,
                () = wait_cancel(cancel) => return Err(CliError::interrupted("benchmark interrupted")),
            };
            let Some(chunk) = next else { break };
            for ev in decoder.push_chunk(&chunk) {
                if apply_sse_event(&ev.event, &ev.data, &started, &mut ttft_ms, &mut out)? {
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
                if apply_sse_event(&ev.event, &ev.data, &started, &mut ttft_ms, &mut out)? {
                    break;
                }
            }
        }
        out.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        out.ttft_ms = ttft_ms.unwrap_or(out.elapsed_ms);
        Ok(out)
    }
}

async fn wait_cancel(cancel: &AtomicBool) {
    let mut ticker = tokio::time::interval(Duration::from_millis(STREAM_POLL_INTERVAL_MS));
    while !cancel.load(Ordering::Acquire) {
        ticker.tick().await;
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
        if let Ok(env) = serde_json::from_str::<ApiErrorEnvelope>(data) {
            return Err(CliError::runtime(env.error.message));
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

fn parse_http_err(status: reqwest::StatusCode, bytes: &[u8]) -> CliError {
    if let Ok(env) = serde_json::from_slice::<ApiErrorEnvelope>(bytes) {
        let code = env.error.code.as_deref().map_or_else(String::new, |c| format!(" [{c}]"));
        return CliError::runtime(format!("HTTP {}{code}: {}", status.as_u16(), env.error.message));
    }
    CliError::runtime(format!("HTTP {}: {}", status.as_u16(), String::from_utf8_lossy(bytes).trim()))
}

fn envelope_for_run(cfg: &BenchExecConfig, label: &str, is_warmup: bool) -> (String, bool) {
    if cfg.reuse_prefix && (!is_warmup || cfg.mode == BenchMode::Single) {
        (format!("bench-session-{}", cfg.session_id), false)
    } else if is_warmup {
        (format!("bench-warmup-{}-{label}", cfg.session_id), true)
    } else {
        (format!("bench-run-{}-{label}", cfg.session_id), true)
    }
}

fn sample_from_outcome(run: usize, out: &ExecTurnOutcome) -> BenchRunSample {
    build_sample(
        run,
        out.prompt_tokens,
        out.cached_tokens,
        out.completion_tokens,
        out.ttft_ms,
        out.elapsed_ms,
    )
}

fn run_in_process_once(
    engine: &InProcessEngine,
    model_id: &str,
    msgs: &[ChatMessageInput],
    max_tokens: usize,
    cache_salt: &str,
    no_disk_cache: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<ExecTurnOutcome, CliError> {
    if cancel.load(Ordering::Acquire) {
        return Err(CliError::interrupted("benchmark interrupted"));
    }
    let params = SamplingParams { max_tokens, temperature: 0.0, ..SamplingParams::default() };
    let env = EngineSubmitEnvelope {
        cache_salt: cache_salt.to_owned(),
        no_disk_cache,
        ..EngineSubmitEnvelope::default()
    };
    let started = Instant::now();
    let mut ttft_ms: Option<f64> = None;
    let out = engine.chat(model_id, msgs, &params, &env, cancel, |_| {
        if ttft_ms.is_none() {
            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
        }
    })?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(ExecTurnOutcome {
        content: out.text,
        prompt_tokens: out.prompt_tokens,
        cached_tokens: out.radix_hit_tokens,
        completion_tokens: out.completion_tokens,
        ttft_ms: ttft_ms.unwrap_or(elapsed_ms),
        elapsed_ms,
    })
}

pub(super) fn run_in_process_modes(
    engine: &InProcessEngine,
    model_id: &str,
    cfg: &BenchExecConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<BenchReport, CliError> {
    let base_msgs = [ChatMessageInput {
        role: "user".to_owned(),
        content: cfg.prompt_text.clone(),
    }];
    for idx in 0..cfg.warmup {
        let (salt, no_disk) = envelope_for_run(cfg, &format!("w{idx}"), true);
        let _ = run_in_process_once(engine, model_id, &base_msgs, cfg.max_tokens, &salt, no_disk, cancel)?;
    }

    let wall_start = Instant::now();
    let samples = match cfg.mode {
        BenchMode::Single => (0..cfg.runs)
            .map(|idx| {
                let (salt, no_disk) = envelope_for_run(cfg, &format!("s{idx}"), false);
                run_in_process_once(engine, model_id, &base_msgs, cfg.max_tokens, &salt, no_disk, cancel)
                    .map(|out| sample_from_outcome(idx + 1, &out))
            })
            .collect::<Result<Vec<_>, _>>()?,
        BenchMode::MultiTurn => {
            let mut history = Vec::with_capacity(cfg.turns * 2);
            let mut out = Vec::with_capacity(cfg.turns);
            for turn in 0..cfg.turns {
                let content = if turn == 0 {
                    cfg.prompt_text.clone()
                } else {
                    build_multiturn_followup(turn, cfg.prompt_len)
                };
                history.push(ChatMessageInput { role: "user".to_owned(), content });
                let (salt, no_disk) = envelope_for_run(cfg, &format!("t{turn}"), false);
                let res = run_in_process_once(engine, model_id, &history, cfg.max_tokens, &salt, no_disk, cancel)?;
                out.push(sample_from_outcome(turn + 1, &res));
                let reply = if res.content.trim().is_empty() { "ok".to_owned() } else { res.content };
                history.push(ChatMessageInput { role: "assistant".to_owned(), content: reply });
            }
            out
        }
        BenchMode::LongContext => cfg
            .context_lens
            .iter()
            .enumerate()
            .map(|(idx, &ctx_words)| {
                let msgs = [ChatMessageInput {
                    role: "user".to_owned(),
                    content: build_context_prompt(cfg.base_prompt.as_deref(), ctx_words),
                }];
                let (salt, no_disk) = envelope_for_run(cfg, &format!("lc{idx}"), false);
                run_in_process_once(engine, model_id, &msgs, cfg.max_tokens, &salt, no_disk, cancel)
                    .map(|out| sample_from_outcome(idx + 1, &out))
            })
            .collect::<Result<Vec<_>, _>>()?,
        BenchMode::Concurrent => {
            let total = cfg.runs;
            let workers = cfg.concurrency.min(total).max(1);
            let next_idx = AtomicUsize::new(0);
            let collected = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= total {
                                    break;
                                }
                                let (salt, no_disk) = envelope_for_run(cfg, &format!("c{idx}"), false);
                                match run_in_process_once(
                                    engine, model_id, &base_msgs, cfg.max_tokens, &salt, no_disk, cancel,
                                ) {
                                    Ok(out) => local.push(Ok(sample_from_outcome(idx + 1, &out))),
                                    Err(err) => {
                                        local.push(Err(err));
                                        break;
                                    }
                                }
                            }
                            local
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| {
                        h.join().unwrap_or_else(|_| vec![Err(CliError::runtime("concurrent worker panicked"))])
                    })
                    .collect::<Vec<_>>()
            });
            let mut out = collected.into_iter().collect::<Result<Vec<_>, _>>()?;
            out.sort_by_key(|s| s.run);
            out
        }
    };
    let wall_elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    Ok(summarize_bench(
        model_id,
        "in_process",
        cfg.mode,
        cfg.concurrency,
        cfg.warmup,
        wall_elapsed_ms,
        samples,
    ))
}

pub(super) async fn run_http_modes(
    client: BenchHttpClient,
    model_id: &str,
    cfg: &BenchExecConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<BenchReport, CliError> {
    let base_msgs = vec![ClientChatMessage {
        role: "user".to_owned(),
        content: cfg.prompt_text.clone(),
    }];
    for idx in 0..cfg.warmup {
        let (salt, no_disk) = envelope_for_run(cfg, &format!("w{idx}"), true);
        let _ = client
            .stream_chat(model_id, base_msgs.clone(), cfg.max_tokens, &salt, no_disk, cancel)
            .await?;
    }

    let wall_start = Instant::now();
    let samples = match cfg.mode {
        BenchMode::Single => {
            let mut out = Vec::with_capacity(cfg.runs);
            for idx in 0..cfg.runs {
                let (salt, no_disk) = envelope_for_run(cfg, &format!("s{idx}"), false);
                let res = client
                    .stream_chat(model_id, base_msgs.clone(), cfg.max_tokens, &salt, no_disk, cancel)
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
                history.push(ClientChatMessage { role: "user".to_owned(), content });
                let (salt, no_disk) = envelope_for_run(cfg, &format!("t{turn}"), false);
                let res = client
                    .stream_chat(model_id, history.clone(), cfg.max_tokens, &salt, no_disk, cancel)
                    .await?;
                out.push(sample_from_outcome(turn + 1, &res));
                let reply = if res.content.trim().is_empty() { "ok".to_owned() } else { res.content };
                history.push(ClientChatMessage { role: "assistant".to_owned(), content: reply });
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
                let res = client
                    .stream_chat(model_id, msgs, cfg.max_tokens, &salt, no_disk, cancel)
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
                let mid = model_id.to_owned();
                let msgs = base_msgs.clone();
                let max_tokens = cfg.max_tokens;
                let (salt, no_disk) = envelope_for_run(cfg, &format!("c{idx}"), false);
                let cancel_flag = Arc::clone(cancel);
                set.spawn(async move {
                    let _permit = permit;
                    let res = c.stream_chat(&mid, msgs, max_tokens, &salt, no_disk, &cancel_flag).await?;
                    Ok::<BenchRunSample, CliError>(sample_from_outcome(idx + 1, &res))
                });
            }
            let mut out = Vec::with_capacity(cfg.runs);
            while let Some(joined) = set.join_next().await {
                out.push(joined.map_err(|e| CliError::runtime(format!("concurrent task failed: {e}")))??);
            }
            out.sort_by_key(|s| s.run);
            out
        }
    };
    let wall_elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    Ok(summarize_bench(
        model_id,
        "http",
        cfg.mode,
        cfg.concurrency,
        cfg.warmup,
        wall_elapsed_ms,
        samples,
    ))
}
