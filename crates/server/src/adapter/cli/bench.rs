//! `prism bench` latency (TTFT / TPOT) and throughput benchmark subcommand.

#[path = "bench_modes.rs"]
mod bench_modes;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Args, ValueEnum};
use prism_engine::facade::InProcessEngine;
use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, HardwareConfig, KvCacheDtype, ModelTaskKind,
    QuantizationMode,
};
use serde::Serialize;

use crate::app::config::{build_cli_model_spec, parse_backend, parse_quantization};

use self::bench_modes::{BenchExecConfig, BenchHttpClient, run_http_modes, run_in_process_modes};
use super::format::{print_json, render_table};
use super::{CliContext, CliError, LocalModelTarget, ResolvedTarget};

const DEFAULT_PROMPT_WORDS: usize = 64;
const DEFAULT_BENCH_MAX_TOKENS: usize = 128;
const DEFAULT_WARMUP_RUNS: usize = 1;
const DEFAULT_BENCH_RUNS: usize = 3;
const DEFAULT_BENCH_TURNS: usize = 5;
const DEFAULT_BENCH_CONCURRENCY: usize = 1;
const DEFAULT_CONTEXT_LENS: [usize; 3] = [512, 2048, 8192];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BenchMode {
    #[default]
    Single,
    MultiTurn,
    LongContext,
    Concurrent,
}

impl BenchMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::MultiTurn => "multi-turn",
            Self::LongContext => "long-context",
            Self::Concurrent => "concurrent",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum KvCacheDtypeArg {
    #[default]
    Fp16,
    Fp8,
    Int8,
}

impl From<KvCacheDtypeArg> for KvCacheDtype {
    fn from(value: KvCacheDtypeArg) -> Self {
        match value {
            KvCacheDtypeArg::Fp16 => Self::Fp16,
            KvCacheDtypeArg::Fp8 => Self::Fp8,
            KvCacheDtypeArg::Int8 => Self::Int8,
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path.
    pub target: String,
    /// Benchmark workload mode (`single`, `multi-turn`, `long-context`, `concurrent`).
    #[arg(long, value_enum, default_value_t = BenchMode::Single)]
    pub mode: BenchMode,
    /// Explicit benchmark prompt (overrides `--prompt-len`).
    #[arg(long)]
    pub prompt: Option<String>,
    /// Approximate synthetic prompt word count when `--prompt` is omitted.
    #[arg(long, default_value_t = DEFAULT_PROMPT_WORDS)]
    pub prompt_len: usize,
    /// Number of conversation turns for `--mode multi-turn`.
    #[arg(long, default_value_t = DEFAULT_BENCH_TURNS)]
    pub turns: usize,
    /// Comma-separated target prompt word lengths for `--mode long-context` (e.g. `512,2048,8192`).
    #[arg(long, value_name = "CSV")]
    pub context_lens: Option<String>,
    /// Maximum concurrent requests for `--mode concurrent`.
    #[arg(long, default_value_t = DEFAULT_BENCH_CONCURRENCY)]
    pub concurrency: usize,
    /// Reuse Radix/prefix cache across runs/turns with a stable session `cache_salt` and disk cache enabled.
    #[arg(long, default_value_t = false)]
    pub reuse_prefix: bool,
    /// KV cache storage dtype for local in-process benchmarks (`fp16`, `fp8`, `int8`).
    #[arg(long, value_enum, default_value_t = KvCacheDtypeArg::Fp16)]
    pub kv_cache_dtype: KvCacheDtypeArg,
    /// Maximum tokens to generate per measured run.
    #[arg(long, default_value_t = DEFAULT_BENCH_MAX_TOKENS)]
    pub max_tokens: usize,
    /// Unmeasured warmup iterations before recording metrics.
    #[arg(long, default_value_t = DEFAULT_WARMUP_RUNS)]
    pub warmup: usize,
    /// Number of measured iterations (for `single` and `concurrent` modes).
    #[arg(long, default_value_t = DEFAULT_BENCH_RUNS)]
    pub runs: usize,
    /// Hardware acceleration backend for local in-process benchmarks.
    #[arg(long, default_value = "auto")]
    pub backend: String,
    /// Quantization mode for local in-process benchmarks.
    #[arg(long, default_value = "auto")]
    pub quantization: String,
    /// Maximum context length for local in-process benchmarks.
    #[arg(long)]
    pub max_model_len: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
struct BenchRunSample {
    run: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    tpot_ms: f64,
    elapsed_ms: f64,
    decode_tok_s: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    model: String,
    route: &'static str,
    mode: BenchMode,
    concurrency: usize,
    warmup: usize,
    runs: usize,
    avg_ttft_ms: f64,
    p50_ttft_ms: f64,
    p95_ttft_ms: f64,
    p99_ttft_ms: f64,
    avg_tpot_ms: f64,
    p95_tpot_ms: f64,
    p99_tpot_ms: f64,
    avg_decode_tok_s: f64,
    total_throughput_tok_s: f64,
    avg_prefix_hit_ratio: f64,
    samples: Vec<BenchRunSample>,
}

pub async fn execute_bench(ctx: &CliContext, args: BenchArgs) -> Result<(), CliError> {
    if args.runs == 0 || args.max_tokens == 0 || args.turns == 0 || args.concurrency == 0 {
        return Err(CliError::usage(
            "--runs, --max-tokens, --turns, and --concurrency must be >= 1",
        ));
    }
    let context_lens = match args.context_lens.as_deref() {
        Some(raw) => parse_context_lens(raw)?,
        None => DEFAULT_CONTEXT_LENS.to_vec(),
    };
    let base_prompt = args
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let prompt_text = match &base_prompt {
        Some(p) => p.clone(),
        None => build_synthetic_prompt(args.prompt_len.max(1)),
    };
    let session_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let exec_cfg = BenchExecConfig {
        mode: args.mode,
        base_prompt,
        prompt_text,
        prompt_len: args.prompt_len.max(1),
        warmup: args.warmup,
        runs: args.runs,
        turns: args.turns,
        context_lens,
        concurrency: args.concurrency,
        max_tokens: args.max_tokens,
        reuse_prefix: args.reuse_prefix,
        session_id: format!("{}-{session_nanos}", std::process::id()),
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let sig_cancel = Arc::clone(&cancel);
    let sig_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            sig_cancel.store(true, Ordering::Release);
        }
    });

    let report_res = match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let accel = parse_backend(&args.backend)?;
            let quant = parse_quantization(&args.quantization)?;
            let kv_dtype = KvCacheDtype::from(args.kv_cache_dtype);
            let (engine, model_id) = init_in_process_for_bench(
                ctx,
                &local,
                accel,
                quant,
                kv_dtype,
                args.max_model_len,
            )?;
            let c_flag = Arc::clone(&cancel);
            tokio::task::spawn_blocking(move || {
                run_in_process_modes(&engine, &model_id, &exec_cfg, &c_flag)
            })
            .await
            .map_err(|e| CliError::runtime(format!("bench worker join error: {e}")))?
        }
        ResolvedTarget::Http { model_id, .. } => {
            let client =
                BenchHttpClient::new(ctx.host.clone(), ctx.api_key.clone(), ctx.timeout_secs)?;
            run_http_modes(client, &model_id, &exec_cfg, &cancel).await
        }
    };
    sig_task.abort();

    let report = report_res?;
    if ctx.json {
        return print_json(&report);
    }

    let style = ctx.style();
    println!(
        "{} {}  route={}  mode={}  concurrency={}  warmup={}  runs={}",
        style.bold("prism bench"),
        style.bold(&report.model),
        report.route,
        report.mode.as_str(),
        report.concurrency,
        report.warmup,
        report.runs
    );
    let rows: Vec<Vec<String>> = report
        .samples
        .iter()
        .map(|s| {
            vec![
                s.run.to_string(),
                s.prompt_tokens.to_string(),
                s.cached_tokens.to_string(),
                s.completion_tokens.to_string(),
                format!("{:.2} ms", s.ttft_ms),
                format!("{:.2} ms", s.tpot_ms),
                format!("{:.1} tok/s", s.decode_tok_s),
            ]
        })
        .collect();
    print!(
        "{}",
        render_table(
            &["RUN", "PROMPT", "CACHED", "GEN", "TTFT", "TPOT", "THROUGHPUT"],
            &rows,
            &[true, true, true, true, true, true, true],
            style,
        )
    );
    println!(
        "Summary: avg_ttft={:.2} ms  p50_ttft={:.2} ms  p95_ttft={:.2} ms  p99_ttft={:.2} ms  \
         avg_tpot={:.2} ms  p95_tpot={:.2} ms  p99_tpot={:.2} ms  avg_decode={:.1} tok/s  \
         total_throughput={:.1} tok/s  prefix_hit={:.1}%",
        report.avg_ttft_ms,
        report.p50_ttft_ms,
        report.p95_ttft_ms,
        report.p99_ttft_ms,
        report.avg_tpot_ms,
        report.p95_tpot_ms,
        report.p99_tpot_ms,
        report.avg_decode_tok_s,
        report.total_throughput_tok_s,
        report.avg_prefix_hit_ratio * 100.0
    );
    Ok(())
}

fn init_in_process_for_bench(
    ctx: &CliContext,
    local: &LocalModelTarget,
    backend: AccelBackend,
    quantization: QuantizationMode,
    kv_cache_dtype: KvCacheDtype,
    max_model_len: Option<u32>,
) -> Result<(InProcessEngine, String), CliError> {
    let hal_dir = ctx.effective_hal_dir(backend);
    let mut hardware = HardwareConfig {
        accel_backend: backend,
        ..HardwareConfig::default()
    };
    if let Some(dir) = hal_dir {
        hardware.hal_plugin_dir = dir.to_string_lossy().into_owned();
    }
    let engine = InProcessEngine::initialize(hardware)?;
    let mut spec = build_cli_model_spec(
        &local.model_path,
        Some(local.model_id.clone()),
        ModelTaskKind::Chat,
        quantization,
        max_model_len.unwrap_or(0),
    );
    spec.kv_cache_dtype = kv_cache_dtype;
    let state = engine.load_model(spec, local.prism_override.as_deref());
    if state.runtime_status == EngineRuntimeStatus::Failed {
        return Err(CliError::runtime(format!(
            "failed to load local model '{}': {}",
            local.model_path.display(),
            state.message
        )));
    }
    Ok((engine, state.model_id))
}

fn parse_context_lens(raw: &str) -> Result<Vec<usize>, CliError> {
    let mut lens = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage("--context-lens contains an empty item"));
        }
        let val: usize = trimmed.parse().map_err(|_| {
            CliError::usage(format!("invalid integer '{trimmed}' in --context-lens"))
        })?;
        if val == 0 {
            return Err(CliError::usage("--context-lens entries must be >= 1"));
        }
        lens.push(val);
    }
    if lens.is_empty() {
        return Err(CliError::usage("--context-lens must contain at least one value"));
    }
    Ok(lens)
}

fn build_sample(
    run: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    elapsed_ms: f64,
) -> BenchRunSample {
    let decode_window_ms = (elapsed_ms - ttft_ms).max(0.0);
    let tpot_ms = if completion_tokens > 1 && decode_window_ms > 0.0 {
        decode_window_ms / ((completion_tokens - 1) as f64)
    } else if completion_tokens > 0 {
        elapsed_ms / (completion_tokens as f64)
    } else {
        0.0
    };
    let decode_tok_s = if tpot_ms > 0.0 { 1000.0 / tpot_ms } else { 0.0 };
    BenchRunSample {
        run,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        ttft_ms,
        tpot_ms,
        elapsed_ms,
        decode_tok_s,
    }
}

fn percentile_of(values: &[f64], pct: usize) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(f64::total_cmp);
    let idx = ((finite.len().saturating_sub(1)) * pct) / 100;
    finite.get(idx).copied().unwrap_or(0.0)
}

fn summarize_bench(
    model_id: &str,
    route: &'static str,
    mode: BenchMode,
    concurrency: usize,
    warmup: usize,
    wall_elapsed_ms: f64,
    samples: Vec<BenchRunSample>,
) -> BenchReport {
    let n = samples.len().max(1) as f64;
    let avg_ttft_ms = samples.iter().map(|s| s.ttft_ms).sum::<f64>() / n;
    let avg_tpot_ms = samples.iter().map(|s| s.tpot_ms).sum::<f64>() / n;
    let avg_decode_tok_s = samples.iter().map(|s| s.decode_tok_s).sum::<f64>() / n;
    let avg_prefix_hit_ratio = samples
        .iter()
        .map(|s| {
            if s.prompt_tokens > 0 {
                (s.cached_tokens as f64 / s.prompt_tokens as f64).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .sum::<f64>()
        / n;
    let total_completion: usize = samples.iter().map(|s| s.completion_tokens).sum();
    let total_throughput_tok_s = if wall_elapsed_ms > 0.0 {
        (total_completion as f64) / (wall_elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let ttfts: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
    let tpots: Vec<f64> = samples.iter().map(|s| s.tpot_ms).collect();

    BenchReport {
        model: model_id.to_owned(),
        route,
        mode,
        concurrency,
        warmup,
        runs: samples.len(),
        avg_ttft_ms,
        p50_ttft_ms: percentile_of(&ttfts, 50),
        p95_ttft_ms: percentile_of(&ttfts, 95),
        p99_ttft_ms: percentile_of(&ttfts, 99),
        avg_tpot_ms,
        p95_tpot_ms: percentile_of(&tpots, 95),
        p99_tpot_ms: percentile_of(&tpots, 99),
        avg_decode_tok_s,
        total_throughput_tok_s,
        avg_prefix_hit_ratio,
        samples,
    }
}

fn build_synthetic_prompt(words: usize) -> String {
    const SEED_WORDS: &[&str] = &[
        "summarize", "local", "inference", "latency", "memory", "bandwidth", "kernel", "dispatch",
    ];
    let mut out = String::with_capacity(words * 8);
    for i in 0..words {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(SEED_WORDS[i % SEED_WORDS.len()]);
    }
    out
}

fn build_context_prompt(base_prompt: Option<&str>, target_words: usize) -> String {
    if let Some(raw) = base_prompt {
        let seed: Vec<&str> = raw.split_whitespace().collect();
        if !seed.is_empty() {
            let mut out = String::with_capacity(target_words * 8);
            for i in 0..target_words {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(seed[i % seed.len()]);
            }
            return out;
        }
    }
    build_synthetic_prompt(target_words.max(1))
}

fn build_multiturn_followup(turn_idx: usize, prompt_len: usize) -> String {
    let followup_words = (prompt_len / 4).clamp(4, 16);
    format!(
        "turn {} {}",
        turn_idx + 1,
        build_synthetic_prompt(followup_words)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_context_lens_validates_positive_csv_values() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(parse_context_lens("512, 2048,8192")?, vec![512, 2048, 8192]);
        assert!(parse_context_lens("").is_err());
        assert!(parse_context_lens("0,16").is_err());
        assert!(parse_context_lens("16,abc").is_err());
        Ok(())
    }

    #[test]
    fn summarize_bench_computes_percentiles_and_prefix_hit_ratio() {
        let samples = vec![
            build_sample(1, 100, 0, 20, 10.0, 105.0),
            build_sample(2, 120, 90, 20, 4.0, 80.0),
            build_sample(3, 140, 105, 20, 6.0, 90.0),
        ];
        let report = summarize_bench("qwen3", "http", BenchMode::MultiTurn, 1, 1, 275.0, samples);
        assert_eq!(report.mode, BenchMode::MultiTurn);
        assert_eq!(report.runs, 3);
        assert_eq!(report.p50_ttft_ms, 6.0);
        assert_eq!(report.p95_ttft_ms, 6.0);
        assert!(report.avg_prefix_hit_ratio > 0.45 && report.avg_prefix_hit_ratio < 0.55);
        assert!(report.total_throughput_tok_s > 200.0);
    }
}
