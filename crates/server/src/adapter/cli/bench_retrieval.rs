//! Embedding and Rerank benchmark runners for `prism bench --task embedding|rerank`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use prism_engine::facade::InProcessEngine;
use prism_protocol::EngineSubmitEnvelope;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::app::proc_metrics::{sample_self_open_fds, sample_self_rss_bytes};

use super::super::CliError;
use super::super::client::PrismHttpClient;
use super::super::client_dto::{ClientEnvelopeHeaders, EmbedClientRequest, RerankClientRequest};
use super::bench_metrics::{
    BenchProbeClient, HttpResourceMonitor, max_opt, sample_in_process_disk_read_bytes,
};
use super::bench_modes::{BenchExecConfig, sample_in_process_vram_bytes};
use super::{
    BenchMode, BenchReport, BenchRunSample, BenchSummaryMeta, BenchTask, build_context_prompt,
    summarize_bench,
};

fn build_rerank_docs(count: usize, words_per_doc: usize, base: Option<&str>) -> Vec<String> {
    (0..count.max(1))
        .map(|i| {
            format!(
                "document {} {}",
                i + 1,
                build_context_prompt(base, words_per_doc.max(4))
            )
        })
        .collect()
}

pub(super) fn run_in_process_retrieval(
    engine: &InProcessEngine,
    model_id: &str,
    cfg: &BenchExecConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<BenchReport, CliError> {
    let mut peak_vram = sample_in_process_vram_bytes(engine);
    let mut peak_rss = sample_self_rss_bytes();
    let mut peak_open_fds = sample_self_open_fds();
    let docs = build_rerank_docs(cfg.rerank_docs, cfg.prompt_len, cfg.base_prompt.as_deref());

    for idx in 0..cfg.warmup {
        if cancel.load(Ordering::Acquire) {
            return Err(CliError::interrupted("benchmark interrupted"));
        }
        let env = EngineSubmitEnvelope {
            cache_salt: format!("bench-warmup-{}-{idx}", cfg.session_id),
            no_disk_cache: !cfg.reuse_prefix,
            ..EngineSubmitEnvelope::default()
        };
        run_in_process_retrieval_once(engine, model_id, cfg.task, &cfg.prompt_text, &docs, &env)?;
    }

    let start_disk_read = sample_in_process_disk_read_bytes(engine);
    let wall_start = Instant::now();
    let prompts: Vec<String> = match cfg.mode {
        BenchMode::LongContext => cfg
            .context_lens
            .iter()
            .map(|&len| build_context_prompt(cfg.base_prompt.as_deref(), len))
            .collect(),
        BenchMode::Single | BenchMode::Concurrent => (0..cfg.runs)
            .map(|_| cfg.prompt_text.clone())
            .collect(),
        BenchMode::MultiTurn => {
            return Err(CliError::usage(
                "--mode multi-turn is only supported for --task chat or --task messages",
            ));
        }
        BenchMode::DecodeFloor => {
            return Err(CliError::usage(
                "--mode decode-floor runs standalone hardware benchmarks without a model target",
            ));
        }
    };

    let samples = if cfg.mode == BenchMode::Concurrent {
        let total = prompts.len();
        let workers = cfg.concurrency.min(total).max(1);
        let next_idx = AtomicUsize::new(0);
        let collected = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            if cancel.load(Ordering::Acquire) {
                                local.push(Err(CliError::interrupted("benchmark interrupted")));
                                break;
                            }
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= total {
                                break;
                            }
                            let env = EngineSubmitEnvelope {
                                cache_salt: if cfg.reuse_prefix {
                                    format!("bench-session-{}", cfg.session_id)
                                } else {
                                    format!("bench-run-{}-{idx}", cfg.session_id)
                                },
                                no_disk_cache: !cfg.reuse_prefix,
                                ..EngineSubmitEnvelope::default()
                            };
                            let res = run_in_process_retrieval_once(
                                engine,
                                model_id,
                                cfg.task,
                                &prompts[idx],
                                &docs,
                                &env,
                            )
                            .map(|(toks, elapsed_ms)| BenchRunSample {
                                run: idx + 1,
                                prompt_tokens: toks,
                                cached_tokens: 0,
                                completion_tokens: 0,
                                ttft_ms: elapsed_ms,
                                tpot_ms: 0.0,
                                elapsed_ms,
                                decode_tok_s: 0.0,
                                cancelled: false,
                            });
                            local.push(res);
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| {
                    h.join().unwrap_or_else(|_| {
                        vec![Err(CliError::runtime("concurrent retrieval worker panicked"))]
                    })
                })
                .collect::<Vec<_>>()
        });
        let mut out = collected.into_iter().collect::<Result<Vec<_>, _>>()?;
        out.sort_by_key(|s| s.run);
        out
    } else {
        let mut out = Vec::with_capacity(prompts.len());
        for (idx, prompt) in prompts.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(CliError::interrupted("benchmark interrupted"));
            }
            let env = EngineSubmitEnvelope {
                cache_salt: if cfg.reuse_prefix {
                    format!("bench-session-{}", cfg.session_id)
                } else {
                    format!("bench-run-{}-{idx}", cfg.session_id)
                },
                no_disk_cache: !cfg.reuse_prefix,
                ..EngineSubmitEnvelope::default()
            };
            let (toks, elapsed_ms) = run_in_process_retrieval_once(
                engine,
                model_id,
                cfg.task,
                prompt,
                &docs,
                &env,
            )?;
            out.push(BenchRunSample {
                run: idx + 1,
                prompt_tokens: toks,
                cached_tokens: 0,
                completion_tokens: 0,
                ttft_ms: elapsed_ms,
                tpot_ms: 0.0,
                elapsed_ms,
                decode_tok_s: 0.0,
                cancelled: false,
            });
        }
        out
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

fn run_in_process_retrieval_once(
    engine: &InProcessEngine,
    model_id: &str,
    task: BenchTask,
    prompt: &str,
    docs: &[String],
    env: &EngineSubmitEnvelope,
) -> Result<(usize, f64), CliError> {
    let started = Instant::now();
    let toks = match task {
        BenchTask::Embedding => {
            let (_vec, toks) = engine.embed_with_envelope(model_id, prompt, None, env)?;
            toks
        }
        BenchTask::Rerank => {
            let mut total = 0usize;
            for doc in docs {
                let (_score, toks) = engine.rerank_with_envelope(model_id, prompt, doc, env)?;
                total += toks;
            }
            total
        }
        BenchTask::Chat | BenchTask::Messages => 0,
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok((toks, elapsed_ms))
}

pub(super) async fn run_http_retrieval(
    client: PrismHttpClient,
    model_id: &str,
    cfg: &BenchExecConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<BenchReport, CliError> {
    let docs = build_rerank_docs(cfg.rerank_docs, cfg.prompt_len, cfg.base_prompt.as_deref());

    for idx in 0..cfg.warmup {
        if cancel.load(Ordering::Acquire) {
            return Err(CliError::interrupted("benchmark interrupted"));
        }
        let env = ClientEnvelopeHeaders {
            cache_salt: Some(format!("bench-warmup-{}-{idx}", cfg.session_id)),
            no_disk_cache: !cfg.reuse_prefix,
        };
        run_http_retrieval_once(&client, model_id, cfg.task, &cfg.prompt_text, &docs, &env).await?;
    }

    let prompts: Vec<String> = match cfg.mode {
        BenchMode::LongContext => cfg
            .context_lens
            .iter()
            .map(|&len| build_context_prompt(cfg.base_prompt.as_deref(), len))
            .collect(),
        BenchMode::Single | BenchMode::Concurrent => (0..cfg.runs)
            .map(|_| cfg.prompt_text.clone())
            .collect(),
        BenchMode::MultiTurn => {
            return Err(CliError::usage(
                "--mode multi-turn is only supported for --task chat or --task messages",
            ));
        }
        BenchMode::DecodeFloor => {
            return Err(CliError::usage(
                "--mode decode-floor runs standalone hardware benchmarks without a model target",
            ));
        }
    };

    let monitor = HttpResourceMonitor::start(BenchProbeClient::Prism(client.clone())).await;
    let wall_start = Instant::now();
    let samples = if cfg.mode == BenchMode::Concurrent {
        let sem = Arc::new(Semaphore::new(cfg.concurrency.max(1)));
        let mut set = JoinSet::new();
        for (idx, prompt) in prompts.into_iter().enumerate() {
            let permit = Arc::clone(&sem)
                .acquire_owned()
                .await
                .map_err(|_| CliError::runtime("concurrency semaphore closed"))?;
            let c = client.clone();
            let mid = model_id.to_owned();
            let task = cfg.task;
            let docs_c = docs.clone();
            let env = ClientEnvelopeHeaders {
                cache_salt: Some(if cfg.reuse_prefix {
                    format!("bench-session-{}", cfg.session_id)
                } else {
                    format!("bench-run-{}-{idx}", cfg.session_id)
                }),
                no_disk_cache: !cfg.reuse_prefix,
            };
            let cancel_c = Arc::clone(cancel);
            set.spawn(async move {
                let _permit = permit;
                if cancel_c.load(Ordering::Acquire) {
                    return Err(CliError::interrupted("benchmark interrupted"));
                }
                let (toks, elapsed_ms) =
                    run_http_retrieval_once(&c, &mid, task, &prompt, &docs_c, &env).await?;
                Ok::<BenchRunSample, CliError>(BenchRunSample {
                    run: idx + 1,
                    prompt_tokens: toks,
                    cached_tokens: 0,
                    completion_tokens: 0,
                    ttft_ms: elapsed_ms,
                    tpot_ms: 0.0,
                    elapsed_ms,
                    decode_tok_s: 0.0,
                    cancelled: false,
                })
            });
        }
        let mut out = Vec::new();
        while let Some(joined) = set.join_next().await {
            out.push(
                joined.map_err(|e| CliError::runtime(format!("concurrent task failed: {e}")))??,
            );
        }
        out.sort_by_key(|s| s.run);
        out
    } else {
        let mut out = Vec::with_capacity(prompts.len());
        for (idx, prompt) in prompts.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(CliError::interrupted("benchmark interrupted"));
            }
            let env = ClientEnvelopeHeaders {
                cache_salt: Some(if cfg.reuse_prefix {
                    format!("bench-session-{}", cfg.session_id)
                } else {
                    format!("bench-run-{}-{idx}", cfg.session_id)
                }),
                no_disk_cache: !cfg.reuse_prefix,
            };
            let (toks, elapsed_ms) =
                run_http_retrieval_once(&client, model_id, cfg.task, prompt, &docs, &env).await?;
            out.push(BenchRunSample {
                run: idx + 1,
                prompt_tokens: toks,
                cached_tokens: 0,
                completion_tokens: 0,
                ttft_ms: elapsed_ms,
                tpot_ms: 0.0,
                elapsed_ms,
                decode_tok_s: 0.0,
                cancelled: false,
            });
        }
        out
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

async fn run_http_retrieval_once(
    client: &PrismHttpClient,
    model_id: &str,
    task: BenchTask,
    prompt: &str,
    docs: &[String],
    env: &ClientEnvelopeHeaders,
) -> Result<(usize, f64), CliError> {
    let started = Instant::now();
    let toks = match task {
        BenchTask::Embedding => {
            let resp = client
                .embed(
                    &EmbedClientRequest {
                        model: model_id.to_owned(),
                        input: vec![prompt.to_owned()],
                        dimensions: None,
                    },
                    env,
                )
                .await?;
            resp.usage.prompt_tokens
        }
        BenchTask::Rerank => {
            let resp = client
                .rerank(
                    &RerankClientRequest {
                        model: model_id.to_owned(),
                        query: prompt.to_owned(),
                        documents: docs.to_vec(),
                        top_n: None,
                    },
                    env,
                )
                .await?;
            resp.usage.prompt_tokens
        }
        BenchTask::Chat | BenchTask::Messages => 0,
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok((toks, elapsed_ms))
}
