//! Mode runners (`single`, `multi-turn`, `long-context`, `concurrent`) for `prism bench`.


#[path = "bench_modes_http.rs"]
mod bench_modes_http;
pub(super) use self::bench_modes_http::{BenchHttpClient, run_http_modes};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use prism_engine::error::InferError;
use prism_engine::facade::InProcessEngine;
use prism_engine::policy::normalize_submit_envelope;
use prism_engine::runtime::causal_lm::{GenerateChatRequest, SamplingParams};
use prism_engine::runtime::tokenizer::{ChatMessageInput, StructuredChatMessage};
use prism_protocol::EngineSubmitEnvelope;


use crate::app::proc_metrics::{sample_self_open_fds, sample_self_rss_bytes};

use super::super::CliError;
use super::bench_metrics::{max_opt, sample_in_process_disk_read_bytes};
use super::{
    BenchMode, BenchReport, BenchRunSample, BenchSummaryMeta, BenchTask, build_context_prompt,
    build_multiturn_followup, build_sample, summarize_bench,
};

pub(super) const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 15;
const STREAM_POLL_INTERVAL_MS: u64 = 20;

pub(super) struct BenchExecConfig {
    pub(super) task: BenchTask,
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
    pub(super) rerank_docs: usize,
    pub(super) reuse_prefix: bool,
    pub(super) mix_cancel_rate: f64,
    pub(super) prediction: Option<String>,
    pub(super) session_id: String,
}

#[derive(Debug, Default)]
pub(super) struct ExecTurnOutcome {
    pub(super) content: String,
    pub(super) prompt_tokens: usize,
    pub(super) cached_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) ttft_ms: f64,
    pub(super) elapsed_ms: f64,
    pub(super) cancelled: bool,
}

#[derive(Clone, Copy)]
pub(super) struct StreamTurnOpts<'a> {
    pub(super) max_tokens: usize,
    pub(super) cache_salt: &'a str,
    pub(super) no_disk_cache: bool,
    pub(super) cancel_mid_stream: bool,
    pub(super) prediction: Option<&'a str>,
}

pub(super) fn sample_in_process_vram_bytes(engine: &InProcessEngine) -> Option<u64> {
    if let Ok(health) = engine.pool().device().query_device_health() {
        return Some(health.vram_used_bytes);
    }
    let info = engine.device_info();
    (info.total_memory_bytes >= info.available_memory_bytes)
        .then(|| info.total_memory_bytes - info.available_memory_bytes)
}

#[must_use]
pub(super) fn should_cancel_sample(sample_idx: usize, mix_cancel_rate: f64) -> bool {
    if mix_cancel_rate <= 0.0 {
        return false;
    }
    if mix_cancel_rate >= 1.0 {
        return true;
    }
    let prev = ((sample_idx as f64) * mix_cancel_rate).floor();
    let curr = (((sample_idx + 1) as f64) * mix_cancel_rate).floor();
    curr > prev
}

pub(super) async fn wait_cancel(cancel: &AtomicBool) {
    let mut ticker = tokio::time::interval(Duration::from_millis(STREAM_POLL_INTERVAL_MS));
    while !cancel.load(Ordering::Acquire) {
        ticker.tick().await;
    }
}

pub(super) fn envelope_for_run(cfg: &BenchExecConfig, label: &str, is_warmup: bool) -> (String, bool) {
    if cfg.reuse_prefix && (!is_warmup || cfg.mode == BenchMode::Single) {
        (format!("bench-session-{}", cfg.session_id), false)
    } else if is_warmup {
        (format!("bench-warmup-{}-{label}", cfg.session_id), true)
    } else {
        (format!("bench-run-{}-{label}", cfg.session_id), true)
    }
}

pub(super) fn sample_from_outcome(run: usize, out: &ExecTurnOutcome) -> BenchRunSample {
    build_sample(
        run,
        out.prompt_tokens,
        out.cached_tokens,
        out.completion_tokens,
        out.ttft_ms,
        out.elapsed_ms,
        out.cancelled,
    )
}

/// Runs a single in-process chat turn using the exact same `StreamingDeltaParser` TTFT boundary
/// (from entering generation to first visible content or reasoning token) as the HTTP path.
fn run_in_process_once(
    engine: &InProcessEngine,
    model_id: &str,
    msgs: &[ChatMessageInput],
    turn: StreamTurnOpts<'_>,
    global_cancel: &Arc<AtomicBool>,
) -> Result<ExecTurnOutcome, CliError> {
    let max_tokens = turn.max_tokens;
    let cache_salt = turn.cache_salt;
    let no_disk_cache = turn.no_disk_cache;
    let cancel_mid_stream = turn.cancel_mid_stream;
    if global_cancel.load(Ordering::Acquire) {
        return Err(CliError::interrupted("benchmark interrupted"));
    }
    let params = SamplingParams {
        max_tokens,
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let env = normalize_submit_envelope(EngineSubmitEnvelope {
        cache_salt: cache_salt.to_owned(),
        no_disk_cache,
        ..EngineSubmitEnvelope::default()
    });
    let structured: Vec<StructuredChatMessage> = msgs
        .iter()
        .map(|m| StructuredChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        })
        .collect();
    let req_cancel = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    let model = engine.pool().get_causal(model_id)?;
    let mut prepared = model.prepare_chat_structured(&structured, false, None, None, None)?;
    if let Some(pred_text) = turn.prediction.filter(|s| !s.is_empty()) {
        let pred_tokens = model.tokenizer.encode(pred_text, false);
        if !pred_tokens.is_empty() {
            prepared = prepared.with_predicted_tokens(pred_tokens);
        }
    }
    let mut parser = prepared.parser(Vec::new());
    let mut ttft_ms: Option<f64> = None;
    let mut content = String::new();
    let gen_req = GenerateChatRequest {
        messages: msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &req_cancel,
    };

    let res = model.generate_prepared_chat(
        &gen_req,
        None,
        prepared,
        None,
        engine.pool().radix(),
        |piece| {
            if global_cancel.load(Ordering::Acquire) {
                req_cancel.store(true, Ordering::Release);
                return;
            }
            let delta = parser.push(piece);
            if !delta.reasoning_content.is_empty() && ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            if !delta.content.is_empty() {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                content.push_str(&delta.content);
            }
            if cancel_mid_stream && ttft_ms.is_some() {
                req_cancel.store(true, Ordering::Release);
            }
        },
    );

    match res {
        Ok(out) => {
            if global_cancel.load(Ordering::Acquire) {
                return Err(CliError::interrupted("benchmark interrupted"));
            }
            let tail = parser.finish();
            if (!tail.reasoning_content.is_empty() || !tail.content.is_empty()) && ttft_ms.is_none()
            {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            content.push_str(&tail.content);
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(ExecTurnOutcome {
                content: if content.is_empty() { out.text } else { content },
                prompt_tokens: out.prompt_tokens,
                cached_tokens: out.radix_hit_tokens,
                completion_tokens: out.completion_tokens,
                ttft_ms: ttft_ms.unwrap_or(elapsed_ms),
                elapsed_ms,
                cancelled: false,
            })
        }
        Err(InferError::Cancelled) if !global_cancel.load(Ordering::Acquire) && cancel_mid_stream => {
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(ExecTurnOutcome {
                content,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                ttft_ms: ttft_ms.unwrap_or(elapsed_ms),
                elapsed_ms,
                cancelled: true,
            })
        }
        Err(err) => Err(err.into()),
    }
}

pub(super) fn run_in_process_modes(
    engine: &InProcessEngine,
    model_id: &str,
    cfg: &BenchExecConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<BenchReport, CliError> {
    let mut peak_vram = sample_in_process_vram_bytes(engine);
    let mut peak_rss = sample_self_rss_bytes();
    let mut peak_open_fds = sample_self_open_fds();
    let base_msgs = [ChatMessageInput {
        role: "user".to_owned(),
        content: cfg.prompt_text.clone(),
    }];
    let prediction = cfg.prediction.as_deref();
    for idx in 0..cfg.warmup {
        let (salt, no_disk) = envelope_for_run(cfg, &format!("w{idx}"), true);
        let _ = run_in_process_once(
            engine,
            model_id,
            &base_msgs,
            StreamTurnOpts {
                max_tokens: cfg.max_tokens,
                cache_salt: &salt,
                no_disk_cache: no_disk,
                cancel_mid_stream: false,
                prediction,
            },
            cancel,
        )?;
    }

    let start_disk_read = sample_in_process_disk_read_bytes(engine);
    let wall_start = Instant::now();
    let samples = match cfg.mode {
        BenchMode::Single => (0..cfg.runs)
            .map(|idx| {
                let (salt, no_disk) = envelope_for_run(cfg, &format!("s{idx}"), false);
                let mid_cancel = should_cancel_sample(idx, cfg.mix_cancel_rate);
                run_in_process_once(
                    engine,
                    model_id,
                    &base_msgs,
                    StreamTurnOpts {
                        max_tokens: cfg.max_tokens,
                        cache_salt: &salt,
                        no_disk_cache: no_disk,
                        cancel_mid_stream: mid_cancel,
                        prediction,
                    },
                    cancel,
                )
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
                history.push(ChatMessageInput {
                    role: "user".to_owned(),
                    content,
                });
                let (salt, no_disk) = envelope_for_run(cfg, &format!("t{turn}"), false);
                let mid_cancel = should_cancel_sample(turn, cfg.mix_cancel_rate);
                let res = run_in_process_once(
                    engine,
                    model_id,
                    &history,
                    StreamTurnOpts {
                        max_tokens: cfg.max_tokens,
                        cache_salt: &salt,
                        no_disk_cache: no_disk,
                        cancel_mid_stream: mid_cancel,
                        prediction,
                    },
                    cancel,
                )?;
                out.push(sample_from_outcome(turn + 1, &res));
                let reply = if res.content.trim().is_empty() {
                    "ok".to_owned()
                } else {
                    res.content
                };
                history.push(ChatMessageInput {
                    role: "assistant".to_owned(),
                    content: reply,
                });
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
                let mid_cancel = should_cancel_sample(idx, cfg.mix_cancel_rate);
                run_in_process_once(
                    engine,
                    model_id,
                    &msgs,
                    StreamTurnOpts {
                        max_tokens: cfg.max_tokens,
                        cache_salt: &salt,
                        no_disk_cache: no_disk,
                        cancel_mid_stream: mid_cancel,
                        prediction,
                    },
                    cancel,
                )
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
                                let (salt, no_disk) =
                                    envelope_for_run(cfg, &format!("c{idx}"), false);
                                let mid_cancel = should_cancel_sample(idx, cfg.mix_cancel_rate);
                                match run_in_process_once(
                                    engine,
                                    model_id,
                                    &base_msgs,
                                    StreamTurnOpts {
                                        max_tokens: cfg.max_tokens,
                                        cache_salt: &salt,
                                        no_disk_cache: no_disk,
                                        cancel_mid_stream: mid_cancel,
                                        prediction,
                                    },
                                    cancel,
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
                        h.join().unwrap_or_else(|_| {
                            vec![Err(CliError::runtime("concurrent worker panicked"))]
                        })
                    })
                    .collect::<Vec<_>>()
            });
            let mut out = collected.into_iter().collect::<Result<Vec<_>, _>>()?;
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
    let end_disk_read = sample_in_process_disk_read_bytes(engine);
    peak_vram = max_opt(peak_vram, sample_in_process_vram_bytes(engine));
    peak_rss = max_opt(peak_rss, sample_self_rss_bytes());
    peak_open_fds = max_opt(peak_open_fds, sample_self_open_fds());

    Ok(summarize_bench(
        BenchSummaryMeta {
            model_id,
            route: "in_process",
            task: cfg.task,
            mode: cfg.mode,
            concurrency: cfg.concurrency,
            warmup: cfg.warmup,
            wall_elapsed_ms,
            peak_vram_bytes: peak_vram,
            peak_rss_bytes: peak_rss,
            peak_open_fds,
            physical_disk_read_bytes: Some(end_disk_read.saturating_sub(start_disk_read)),
        },
        samples,
    ))
}

