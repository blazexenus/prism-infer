//! `prism bench` latency (TTFT / TPOT), QPS, Anthropic `/v1/messages`, L3 decode-floor, and Wave P0 schema benchmark subcommand.

#[path = "bench_metrics.rs"]
mod bench_metrics;
#[path = "bench_modes.rs"]
mod bench_modes;
#[path = "bench_report.rs"]
mod bench_report;
#[path = "bench_retrieval.rs"]
mod bench_retrieval;
#[cfg(test)]
#[path = "bench_tests.rs"]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Args, ValueEnum};
use prism_engine::facade::InProcessEngine;
use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, KvCacheDtype, ModelTaskKind, QuantizationMode};
use serde::Serialize;

use crate::app::config::{parse_backend, parse_quantization};

use self::bench_modes::{BenchExecConfig, BenchHttpClient, run_http_modes, run_in_process_modes};
use self::bench_report::{
    DecodeFloorReportDto, format_bench_table, format_decode_floor_table, render_bench_csv,
    render_decode_floor_csv,
};
pub(super) use self::bench_report::{BenchSummaryMeta, summarize_bench};
use self::bench_retrieval::{run_http_retrieval, run_in_process_retrieval};
use super::format::MonoStyle;
use super::{CliContext, CliError, KvCacheDtypeArg, LocalModelTarget, ResolvedTarget};

const DEFAULT_PROMPT_WORDS: usize = 64;
const DEFAULT_BENCH_MAX_TOKENS: usize = 128;
const DEFAULT_WARMUP_RUNS: usize = 1;
const DEFAULT_BENCH_RUNS: usize = 3;
const DEFAULT_BENCH_TURNS: usize = 5;
const DEFAULT_BENCH_CONCURRENCY: usize = 1;
const DEFAULT_RERANK_DOCS: usize = 4;
const DEFAULT_CONTEXT_LENS: [usize; 3] = [512, 2048, 8192];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchTask {
    #[default]
    Chat,
    Messages,
    Embedding,
    Rerank,
}

impl BenchTask {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Messages => "messages",
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
        }
    }

    #[must_use]
    pub const fn is_generative(self) -> bool {
        matches!(self, Self::Chat | Self::Messages)
    }

    #[must_use]
    pub const fn to_model_task_kind(self) -> ModelTaskKind {
        match self {
            Self::Chat | Self::Messages => ModelTaskKind::Chat,
            Self::Embedding => ModelTaskKind::Embedding,
            Self::Rerank => ModelTaskKind::Rerank,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BenchMode {
    #[default]
    Single,
    MultiTurn,
    LongContext,
    Concurrent,
    DecodeFloor,
}

impl BenchMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::MultiTurn => "multi-turn",
            Self::LongContext => "long-context",
            Self::Concurrent => "concurrent",
            Self::DecodeFloor => "decode-floor",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum BenchOutputFormat {
    #[default]
    Table,
    Json,
    Csv,
}

#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path (optional for `--mode decode-floor`).
    pub target: Option<String>,
    /// Benchmark endpoint task (`chat`, `messages`, `embedding`, `rerank`).
    #[arg(long, value_enum, default_value_t = BenchTask::Chat)]
    pub task: BenchTask,
    /// Benchmark workload mode (`single`, `multi-turn`, `long-context`, `concurrent`, `decode-floor`).
    #[arg(long, value_enum, default_value_t = BenchMode::Single)]
    pub mode: BenchMode,
    /// Output format (`table`, `json`, `csv`; overridden by global `--json`).
    #[arg(long, value_enum, default_value_t = BenchOutputFormat::Table)]
    pub format: BenchOutputFormat,
    /// Write rendered output to a file path while preserving stdout output.
    #[arg(long, alias = "out", value_name = "PATH")]
    pub output: Option<PathBuf>,
    /// Explicit benchmark prompt/query (overrides `--prompt-len`).
    #[arg(long)]
    pub prompt: Option<String>,
    /// Optional predicted output text for OpenAI Predicted Outputs (`prediction: { type: "content", content: TEXT }`).
    #[arg(long, value_name = "TEXT")]
    pub prediction: Option<String>,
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
    /// Maximum tokens to generate per measured run (`--task chat` or `--task messages`).
    #[arg(long, default_value_t = DEFAULT_BENCH_MAX_TOKENS)]
    pub max_tokens: usize,
    /// Candidate document count per request for `--task rerank`.
    #[arg(long, default_value_t = DEFAULT_RERANK_DOCS)]
    pub rerank_docs: usize,
    /// Fraction `[0.0..=1.0]` of streaming chat/messages runs to cancel mid-stream to validate cancellation robustness.
    #[arg(long, default_value_t = 0.0)]
    pub mix_cancel_rate: f64,
    /// Unmeasured warmup iterations before recording metrics.
    #[arg(long, default_value_t = DEFAULT_WARMUP_RUNS)]
    pub warmup: usize,
    /// Number of measured iterations (for `single` and `concurrent` modes).
    #[arg(long, default_value_t = DEFAULT_BENCH_RUNS)]
    pub runs: usize,
    /// Hardware acceleration backend for local in-process or `--mode decode-floor` benchmarks.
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
pub(super) struct BenchRunSample {
    pub(super) run: usize,
    pub(super) prompt_tokens: usize,
    pub(super) cached_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) ttft_ms: f64,
    pub(super) tpot_ms: f64,
    pub(super) elapsed_ms: f64,
    pub(super) decode_tok_s: f64,
    pub(super) cancelled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct BenchReport {
    pub(super) model: String,
    pub(super) route: &'static str,
    pub(super) task: BenchTask,
    pub(super) mode: BenchMode,
    pub(super) concurrency: usize,
    pub(super) warmup: usize,
    pub(super) runs: usize,
    pub(super) qps: f64,
    pub(super) avg_latency_ms: f64,
    pub(super) p50_latency_ms: f64,
    pub(super) p95_latency_ms: f64,
    pub(super) p99_latency_ms: f64,
    pub(super) avg_ttft_ms: f64,
    pub(super) p50_ttft_ms: f64,
    pub(super) p95_ttft_ms: f64,
    pub(super) p99_ttft_ms: f64,
    pub(super) avg_tpot_ms: f64,
    pub(super) p95_tpot_ms: f64,
    pub(super) p99_tpot_ms: f64,
    pub(super) avg_decode_tok_s: f64,
    pub(super) total_throughput_tok_s: f64,
    pub(super) avg_prefix_hit_ratio: f64,
    pub(super) cached_tokens: u64,
    pub(super) cancelled_count: u64,
    pub(super) peak_vram_bytes: Option<u64>,
    pub(super) peak_rss_bytes: Option<u64>,
    pub(super) peak_open_fds: Option<u64>,
    pub(super) physical_disk_read_bytes: Option<u64>,
    pub(super) host_os: &'static str,
    pub(super) host_arch: &'static str,
    pub(super) samples: Vec<BenchRunSample>,
}

fn write_bench_output(path: &Path, content: &str) -> Result<(), CliError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            CliError::runtime(format!(
                "failed to create output directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    std::fs::write(path, content).map_err(|e| {
        CliError::runtime(format!(
            "failed to write benchmark output to {}: {e}",
            path.display()
        ))
    })
}

fn emit_formatted_output(
    output_path: Option<&Path>,
    stdout_text: &str,
    file_text: &str,
) -> Result<(), CliError> {
    if let Some(path) = output_path {
        write_bench_output(path, file_text)?;
    }
    print!("{stdout_text}");
    Ok(())
}

async fn execute_decode_floor_bench(
    ctx: &CliContext,
    args: &BenchArgs,
    output_format: BenchOutputFormat,
) -> Result<(), CliError> {
    let accel = parse_backend(&args.backend)?;
    let effective_hal = ctx.effective_hal_dir(accel);
    let report = tokio::task::spawn_blocking(move || -> Result<DecodeFloorReportDto, CliError> {
        let device = HalDevice::initialize(accel, effective_hal.as_deref())?;
        let ledger = device.measure_tier_a_decode_floor_ledger()?;
        Ok(DecodeFloorReportDto::from(ledger))
    })
    .await
    .map_err(|e| CliError::runtime(format!("decode-floor worker join error: {e}")))??;

    match output_format {
        BenchOutputFormat::Json => {
            let rendered = format!("{}\n", serde_json::to_string_pretty(&report)?);
            emit_formatted_output(args.output.as_deref(), &rendered, &rendered)
        }
        BenchOutputFormat::Csv => {
            let rendered = render_decode_floor_csv(&report);
            emit_formatted_output(args.output.as_deref(), &rendered, &rendered)
        }
        BenchOutputFormat::Table => {
            let stdout_text = format_decode_floor_table(ctx.style(), &report);
            let file_text = format_decode_floor_table(MonoStyle::new(false), &report);
            emit_formatted_output(args.output.as_deref(), &stdout_text, &file_text)
        }
    }
}

pub async fn execute_bench(ctx: &CliContext, args: BenchArgs) -> Result<(), CliError> {
    let output_format = if ctx.json {
        BenchOutputFormat::Json
    } else {
        args.format
    };

    if args.mode == BenchMode::DecodeFloor {
        return execute_decode_floor_bench(ctx, &args, output_format).await;
    }

    let target = args
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| CliError::usage("TARGET is required unless --mode decode-floor is set"))?;

    if args.runs == 0
        || args.max_tokens == 0
        || args.turns == 0
        || args.concurrency == 0
        || args.rerank_docs == 0
    {
        return Err(CliError::usage(
            "--runs, --max-tokens, --turns, --concurrency, and --rerank-docs must be >= 1",
        ));
    }
    if !args.mix_cancel_rate.is_finite() || !(0.0..=1.0).contains(&args.mix_cancel_rate) {
        return Err(CliError::usage(
            "--mix-cancel-rate must be a finite number between 0.0 and 1.0",
        ));
    }
    if !args.task.is_generative() && args.mode == BenchMode::MultiTurn {
        return Err(CliError::usage(
            "--mode multi-turn is only supported for --task chat or --task messages",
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
    let prediction = args.prediction.clone().filter(|s| !s.is_empty());
    let session_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let exec_cfg = BenchExecConfig {
        task: args.task,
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
        rerank_docs: args.rerank_docs,
        reuse_prefix: args.reuse_prefix,
        mix_cancel_rate: args.mix_cancel_rate,
        prediction,
        session_id: format!("{}-{session_nanos}", std::process::id()),
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let sig_cancel = Arc::clone(&cancel);
    let sig_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            sig_cancel.store(true, Ordering::Release);
        }
    });

    let report_res = match ctx.resolve_target(target) {
        ResolvedTarget::InProcess(local) => {
            let accel = parse_backend(&args.backend)?;
            let quant = parse_quantization(&args.quantization)?;
            let kv_dtype = KvCacheDtype::from(args.kv_cache_dtype);
            let (engine, model_id) = init_in_process_for_bench(
                ctx,
                &local,
                accel,
                args.task.to_model_task_kind(),
                quant,
                kv_dtype,
                args.max_model_len,
            )?;
            let c_flag = Arc::clone(&cancel);
            tokio::task::spawn_blocking(move || match exec_cfg.task {
                BenchTask::Chat | BenchTask::Messages => {
                    run_in_process_modes(&engine, &model_id, &exec_cfg, &c_flag)
                }
                BenchTask::Embedding | BenchTask::Rerank => {
                    run_in_process_retrieval(&engine, &model_id, &exec_cfg, &c_flag)
                }
            })
            .await
            .map_err(|e| CliError::runtime(format!("bench worker join error: {e}")))?
        }
        ResolvedTarget::Http { model_id, .. } => match exec_cfg.task {
            BenchTask::Chat | BenchTask::Messages => {
                let client =
                    BenchHttpClient::new(ctx.host.clone(), ctx.api_key.clone(), ctx.timeout_secs)?;
                run_http_modes(client, &model_id, &exec_cfg, &cancel).await
            }
            BenchTask::Embedding | BenchTask::Rerank => {
                let client = ctx.http_client()?;
                run_http_retrieval(client, &model_id, &exec_cfg, &cancel).await
            }
        },
    };
    sig_task.abort();

    let report = report_res?;
    match output_format {
        BenchOutputFormat::Json => {
            let rendered = format!("{}\n", serde_json::to_string_pretty(&report)?);
            emit_formatted_output(args.output.as_deref(), &rendered, &rendered)
        }
        BenchOutputFormat::Csv => {
            let rendered = render_bench_csv(&report);
            emit_formatted_output(args.output.as_deref(), &rendered, &rendered)
        }
        BenchOutputFormat::Table => {
            let stdout_text = format_bench_table(ctx.style(), &report);
            let file_text = format_bench_table(MonoStyle::new(false), &report);
            emit_formatted_output(args.output.as_deref(), &stdout_text, &file_text)
        }
    }
}

fn init_in_process_for_bench(
    ctx: &CliContext,
    local: &LocalModelTarget,
    backend: AccelBackend,
    task: ModelTaskKind,
    quantization: QuantizationMode,
    kv_cache_dtype: KvCacheDtype,
    max_model_len: Option<u32>,
) -> Result<(InProcessEngine, String), CliError> {
    ctx.init_in_process_with_kv_dtype(
        local,
        backend,
        task,
        quantization,
        kv_cache_dtype,
        max_model_len,
    )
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
        return Err(CliError::usage(
            "--context-lens must contain at least one value",
        ));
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
    cancelled: bool,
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
        cancelled,
    }
}

fn build_synthetic_prompt(words: usize) -> String {
    const SEED_WORDS: &[&str] = &[
        "summarize",
        "local",
        "inference",
        "latency",
        "memory",
        "bandwidth",
        "kernel",
        "dispatch",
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
