//! Pure-Rust Wave P0 L1-L5 full-stack stress benchmark, baseline persistence, and regression diff gate.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::util::{read_version, run_command_with_timeout, sha256_bytes};

const BASELINE_SCHEMA_VERSION: u32 = 1;
const BENCH_TARGET_MODEL_ID: &str = "bench-target";
const LOOPBACK_HOST: &str = "127.0.0.1";
const DEFAULT_REGRESSION_THRESHOLD_PCT: f64 = 5.0;
const QUICK_DEFAULT_MAX_TOKENS: usize = 64;
const FULL_DEFAULT_MAX_TOKENS: usize = 128;
const QUICK_DEFAULT_SOAK_SECS: u64 = 0;
const FULL_DEFAULT_SOAK_SECS: u64 = 60;
const SERVER_STARTUP_TIMEOUT_SECS: u64 = 420;
const HEALTH_POLL_INTERVAL_MS: u64 = 100;
const SOAK_SLEEP_INTERVAL_MS: u64 = 100;
const SOAK_REQUEST_MAX_TOKENS: usize = 16;
const HTTP_HEALTH_TIMEOUT_SECS: u64 = 5;
const HTTP_PROBE_TIMEOUT_SECS: u64 = 120;
const BENCH_SUBCMD_TIMEOUT_SECS: u64 = 900;
const DECODE_FLOOR_TIMEOUT_SECS: u64 = 300;
const LLAMA_BENCH_TIMEOUT_SECS: u64 = 600;
const GIT_CMD_TIMEOUT_SECS: u64 = 10;
const HOMEBREW_LLAMA_BENCH_PATH: &str = "/opt/homebrew/bin/llama-bench";

const L4_PREDICTION_PROMPT: &str = "Update only DEFAULT_TIMEOUT_SECS from 30 to 45 in the following Rust snippet and return ONLY the updated code block verbatim:\n```rust\npub const DEFAULT_TIMEOUT_SECS: u64 = 30;\npub fn clamp_budget(limit: usize, requested: usize) -> usize {\n    requested.min(limit).max(1)\n}\n```";
const L4_PREDICTION_MATCH_TEXT: &str = "```rust\npub const DEFAULT_TIMEOUT_SECS: u64 = 45;\npub fn clamp_budget(limit: usize, requested: usize) -> usize {\n    requested.min(limit).max(1)\n}\n```";
const L4_PREDICTION_MISS_TEXT: &str = "Unrelated historical prose discussing maritime cartography, brass sextant tolerances, barometric corrections, and northern trade winds across winter routes.";

static KEY_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StressProfile {
    #[default]
    Quick,
    Full,
}

impl StressProfile {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Full => "full",
        }
    }

    #[must_use]
    pub const fn default_max_tokens(self) -> usize {
        match self {
            Self::Quick => QUICK_DEFAULT_MAX_TOKENS,
            Self::Full => FULL_DEFAULT_MAX_TOKENS,
        }
    }

    #[must_use]
    pub const fn default_soak_secs(self) -> u64 {
        match self {
            Self::Quick => QUICK_DEFAULT_SOAK_SECS,
            Self::Full => FULL_DEFAULT_SOAK_SECS,
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct StressBenchArgs {
    /// Benchmark profile (`quick` or `full`).
    #[arg(long, value_enum, default_value_t = StressProfile::Quick)]
    pub profile: StressProfile,

    /// Compare two baseline JSON files (`BASE_JSON HEAD_JSON`) and fail on regression.
    #[arg(long, num_args = 2, value_names = ["BASE_JSON", "HEAD_JSON"])]
    pub compare: Option<Vec<PathBuf>>,

    /// Allowed regression percentage threshold for `--compare` (default `5.0`).
    #[arg(long, default_value_t = DEFAULT_REGRESSION_THRESHOLD_PCT)]
    pub regression_threshold_pct: f64,

    /// Path to `prism` binary (auto-probes `target/release/prism` then `target/debug/prism`).
    #[arg(long, value_name = "PATH")]
    pub prism_bin: Option<PathBuf>,

    /// Primary stress model path (`.gguf`, model directory, or `.prism`).
    #[arg(long, value_name = "PATH")]
    pub model: Option<PathBuf>,

    /// Optional auxiliary embedding model path for L1 retrieval benchmark.
    #[arg(long, value_name = "PATH")]
    pub embed_model: Option<PathBuf>,

    /// Optional auxiliary rerank model path for L1 retrieval benchmark.
    #[arg(long, value_name = "PATH")]
    pub rerank_model: Option<PathBuf>,

    /// Hardware acceleration backend (`auto|metal|cuda|rocm|cann|vulkan|cpu`).
    #[arg(long, default_value = "auto")]
    pub backend: String,

    /// Quantization mode (`auto|float|w8a16|w8_hadamard_auto|fp8_native|w4_hadamard|nvfp4_native|gguf_native`).
    #[arg(long, default_value = "auto")]
    pub quantization: String,

    /// Max generated tokens per measured run (`quick`: 64, `full`: 128).
    #[arg(long)]
    pub max_tokens: Option<usize>,

    /// Soak endurance test duration in seconds (`quick`: 0, `full`: 60).
    #[arg(long)]
    pub soak_secs: Option<u64>,

    /// Optional `llama-bench` binary path (auto-probed in `PATH` and `/opt/homebrew/bin/llama-bench`).
    #[arg(long, value_name = "PATH")]
    pub llama_bench: Option<PathBuf>,

    /// Host label for filenames and report header (default `<os>-<arch>`).
    #[arg(long)]
    pub host_label: Option<String>,

    /// Output directory for JSON and Markdown baselines (default `<repo>/target/bench-baselines`).
    #[arg(long, value_name = "PATH")]
    pub out_dir: Option<PathBuf>,

    /// Skip L1/L2/L4 daemon workloads (allows running L3 Decode Floor without `--model`).
    #[arg(long, default_value_t = false)]
    pub skip_l1_l2: bool,

    /// Skip L3 HAL Decode Floor microbenchmark.
    #[arg(long, default_value_t = false)]
    pub skip_l3: bool,

    /// Skip L5 `llama-bench` apples-to-apples comparison.
    #[arg(long, default_value_t = false)]
    pub skip_l5: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelFloorEntryReport {
    pub backend: String,
    pub op: String,
    pub quant: String,
    pub rows: usize,
    pub cols: usize,
    pub bytes_moved_per_iter: u64,
    pub measured_gbps: f64,
    pub floor_gbps: f64,
    pub efficiency_pct: f64,
    pub below_floor_gate: bool,
    pub gap_gbps: f64,
    pub avg_us: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeFloorReport {
    pub backend: String,
    pub device_name: String,
    pub hardware_floor_gbps: f64,
    pub host_floor_gbps: f64,
    pub floor_gate_pct: f64,
    pub passing_count: usize,
    pub below_gate_count: usize,
    #[serde(default)]
    pub host_os: String,
    #[serde(default)]
    pub host_arch: String,
    #[serde(default)]
    pub entries: Vec<KernelFloorEntryReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRunSampleDto {
    pub run: usize,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub elapsed_ms: f64,
    pub decode_tok_s: f64,
    #[serde(default)]
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReportDto {
    pub model: String,
    pub route: String,
    pub task: String,
    pub mode: String,
    pub concurrency: usize,
    pub warmup: usize,
    pub runs: usize,
    pub qps: f64,
    pub avg_latency_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
    pub avg_ttft_ms: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub p99_ttft_ms: f64,
    pub avg_tpot_ms: f64,
    pub p95_tpot_ms: f64,
    pub p99_tpot_ms: f64,
    pub avg_decode_tok_s: f64,
    pub total_throughput_tok_s: f64,
    pub avg_prefix_hit_ratio: f64,
    pub cached_tokens: u64,
    pub cancelled_count: u64,
    #[serde(default)]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default)]
    pub peak_rss_bytes: Option<u64>,
    #[serde(default)]
    pub peak_open_fds: Option<u64>,
    #[serde(default)]
    pub physical_disk_read_bytes: Option<u64>,
    #[serde(default)]
    pub host_os: String,
    #[serde(default)]
    pub host_arch: String,
    #[serde(default)]
    pub samples: Vec<BenchRunSampleDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedBenchScenario {
    pub name: String,
    pub layer: String,
    pub report: BenchReportDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L4ColdStartReport {
    pub model_path: String,
    pub backend: String,
    pub quantization: String,
    pub ready_ms: f64,
    pub cold_start_first_token_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L2PostCancelHealth {
    pub post_cancel_active_requests: usize,
    pub post_cancel_open_http_streams: usize,
    pub post_cancel_aborted_requests: u64,
    pub dispatchable: bool,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ResourceSnapshot {
    pub vram_used_bytes: Option<u64>,
    pub process_rss_bytes: Option<u64>,
    pub process_open_fds: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L2SoakReport {
    pub duration_secs: u64,
    pub actual_elapsed_secs: f64,
    pub requests_total: u64,
    pub requests_failed: u64,
    pub start: ResourceSnapshot,
    pub end: ResourceSnapshot,
    pub rss_growth_pct: Option<f64>,
    pub vram_growth_pct: Option<f64>,
    pub fd_delta: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L4PredictedOutputsComparison {
    pub match_avg_latency_ms: f64,
    pub miss_avg_latency_ms: f64,
    pub latency_speedup_ratio: Option<f64>,
    pub match_decode_tok_s: f64,
    pub miss_decode_tok_s: f64,
    pub throughput_speedup_ratio: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaBenchRunMetric {
    pub n_prompt: usize,
    pub n_gen: usize,
    pub avg_ts: f64,
    #[serde(default)]
    pub stddev_ts: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L5LlamaCppReport {
    pub llama_bench_bin: String,
    pub gguf_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_number: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_n_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backends: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_info: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_info: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp128_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp512_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tg_n_gen: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tg_tok_s: Option<f64>,
    #[serde(default)]
    pub prompt_runs: Vec<LlamaBenchRunMetric>,
    #[serde(default)]
    pub gen_runs: Vec<LlamaBenchRunMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prism_decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prism_vs_llama_decode_ratio: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveP0Baseline {
    pub schema_version: u32,
    pub generated_at_unix_secs: u64,
    pub git_commit: String,
    pub prism_version: String,
    pub host_label: String,
    pub host_os: String,
    pub host_arch: String,
    pub profile: StressProfile,
    pub backend: String,
    pub quantization: String,
    pub max_tokens: usize,
    pub soak_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l3_decode_floor: Option<DecodeFloorReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l4_cold_start: Option<L4ColdStartReport>,
    #[serde(default)]
    pub scenarios: Vec<NamedBenchScenario>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_post_cancel_health: Option<L2PostCancelHealth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_soak: Option<L2SoakReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l4_predicted_outputs: Option<L4PredictedOutputsComparison>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l5_llama_cpp: Option<L5LlamaCppReport>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetricDirection {
    HigherIsBetter,
    LowerIsBetter,
}

#[derive(Debug, Clone)]
pub struct CompareRow {
    pub target: String,
    pub metric: String,
    pub base_value: f64,
    pub head_value: f64,
    pub delta_pct: f64,
    pub regressed: bool,
}

#[derive(Debug, Clone)]
pub struct CompareReport {
    pub threshold_pct: f64,
    pub rows: Vec<CompareRow>,
    pub regressions: Vec<CompareRow>,
}

#[derive(Debug, Serialize)]
struct ChatProbeMessage<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Debug, Serialize)]
struct ChatProbeRequest<'a> {
    model: &'static str,
    messages: [ChatProbeMessage<'a>; 1],
    max_tokens: usize,
    temperature: f32,
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct DevicesHealthzWire {
    #[serde(default)]
    dispatchable: bool,
    #[serde(default)]
    devices: Vec<DeviceHealthWire>,
    #[serde(default)]
    concurrency: ConcurrencyWire,
    #[serde(default)]
    process_rss_bytes: Option<u64>,
    #[serde(default)]
    process_open_fds: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct DeviceHealthWire {
    #[serde(default)]
    vram_used_bytes: u64,
}

#[derive(Debug, Default, Deserialize)]
struct ConcurrencyWire {
    #[serde(default)]
    active_requests: usize,
    #[serde(default)]
    open_http_streams: usize,
    #[serde(default)]
    aborted_requests: u64,
}

#[derive(Debug, Deserialize)]
struct LlamaBenchJsonRow {
    #[serde(default)]
    build_commit: Option<String>,
    #[serde(default)]
    build_number: Option<u64>,
    #[serde(default)]
    cpu_info: Option<String>,
    #[serde(default)]
    gpu_info: Option<String>,
    #[serde(default)]
    backends: Option<String>,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    model_size: Option<u64>,
    #[serde(default)]
    model_n_params: Option<u64>,
    #[serde(default)]
    n_prompt: usize,
    #[serde(default)]
    n_gen: usize,
    #[serde(default)]
    avg_ts: f64,
    #[serde(default)]
    stddev_ts: Option<f64>,
}

/// RAII process guard ensuring `prism serve` is always killed and reaped on drop.
struct ServerChildGuard {
    child: Option<Child>,
}

impl ServerChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn poll_exit(&mut self) -> Result<Option<ExitStatus>, String> {
        let Some(child) = self.child.as_mut() else {
            return Ok(None);
        };
        child
            .try_wait()
            .map_err(|e| format!("failed polling prism serve child status: {e}"))
    }

    fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ServerChildGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Entry point for `cargo xtask stress-bench`.
pub fn run_stress_bench(repo_root: &Path, args: StressBenchArgs) -> Result<(), String> {
    if !args.regression_threshold_pct.is_finite() || args.regression_threshold_pct < 0.0 {
        return Err(format!(
            "--regression-threshold-pct must be a finite number >= 0.0, got {}",
            args.regression_threshold_pct
        ));
    }

    if let Some(paths) = args.compare.as_deref() {
        return run_compare_mode(paths, args.regression_threshold_pct);
    }

    if !args.skip_l1_l2 && args.model.is_none() {
        return Err(
            "--model <PATH> is required unless --skip-l1-l2 or --compare <BASE> <HEAD> is specified"
                .to_string(),
        );
    }

    let max_tokens = args
        .max_tokens
        .unwrap_or_else(|| args.profile.default_max_tokens());
    if max_tokens == 0 {
        return Err("--max-tokens must be >= 1".to_string());
    }
    let soak_secs = args
        .soak_secs
        .unwrap_or_else(|| args.profile.default_soak_secs());

    let prism_bin = resolve_prism_bin(repo_root, args.prism_bin.as_deref())?;
    let host_label = args
        .host_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH));
    let out_dir = match args.out_dir {
        Some(ref p) if p.is_absolute() => p.clone(),
        Some(ref p) => repo_root.join(p),
        None => repo_root.join("target").join("bench-baselines"),
    };
    let git_commit = resolve_git_short_commit(repo_root);
    let prism_version = read_version(repo_root).unwrap_or_else(|_| "unknown".to_string());
    let generated_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let mut baseline = WaveP0Baseline {
        schema_version: BASELINE_SCHEMA_VERSION,
        generated_at_unix_secs,
        git_commit: git_commit.clone(),
        prism_version,
        host_label: host_label.clone(),
        host_os: std::env::consts::OS.to_string(),
        host_arch: std::env::consts::ARCH.to_string(),
        profile: args.profile,
        backend: args.backend.clone(),
        quantization: args.quantization.clone(),
        max_tokens,
        soak_secs,
        model_path: args
            .model
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        l3_decode_floor: None,
        l4_cold_start: None,
        scenarios: Vec::new(),
        l2_post_cancel_health: None,
        l2_soak: None,
        l4_predicted_outputs: None,
        l5_llama_cpp: None,
    };

    if !args.skip_l3 {
        eprintln!("[stress-bench] Running L3 Decode Floor (backend={})...", args.backend);
        baseline.l3_decode_floor = Some(run_l3_decode_floor(&prism_bin, &args.backend)?);
    }

    if !args.skip_l1_l2
        && let Some(ref model_path) = args.model
    {
        let canonical_model = fs::canonicalize(model_path).map_err(|e| {
            format!(
                "failed to resolve --model path '{}': {e}",
                model_path.display()
            )
        })?;
        baseline.model_path = Some(canonical_model.to_string_lossy().into_owned());
        run_daemon_stress_suite(
            &DaemonStressConfig {
                prism_bin: &prism_bin,
                model_path: &canonical_model,
                backend: &args.backend,
                quantization: &args.quantization,
                profile: args.profile,
                max_tokens,
                soak_secs,
            },
            &mut baseline,
        )?;
    }

    if let Some(ref embed_path) = args.embed_model {
        let canonical = fs::canonicalize(embed_path).map_err(|e| {
            format!(
                "failed to resolve --embed-model path '{}': {e}",
                embed_path.display()
            )
        })?;
        eprintln!("[stress-bench] Running L1 Embedding benchmark...");
        let report = run_local_retrieval_bench(
            &prism_bin,
            &canonical,
            "embedding",
            &args.backend,
            &args.quantization,
            None,
        )?;
        baseline.scenarios.push(NamedBenchScenario {
            name: "l1_embedding".to_string(),
            layer: "L1".to_string(),
            report,
        });
    }

    if let Some(ref rerank_path) = args.rerank_model {
        let canonical = fs::canonicalize(rerank_path).map_err(|e| {
            format!(
                "failed to resolve --rerank-model path '{}': {e}",
                rerank_path.display()
            )
        })?;
        eprintln!("[stress-bench] Running L1 Rerank benchmark...");
        let report = run_local_retrieval_bench(
            &prism_bin,
            &canonical,
            "rerank",
            &args.backend,
            &args.quantization,
            Some(10),
        )?;
        baseline.scenarios.push(NamedBenchScenario {
            name: "l1_rerank".to_string(),
            layer: "L1".to_string(),
            report,
        });
    }

    if !args.skip_l5
        && let Some(ref model_path) = args.model
    {
        baseline.l5_llama_cpp = run_l5_llama_bench_if_available(
            args.llama_bench.as_deref(),
            model_path,
            max_tokens,
            &baseline.scenarios,
        )?;
    }

    fs::create_dir_all(&out_dir).map_err(|e| {
        format!(
            "failed to create baseline output directory '{}': {e}",
            out_dir.display()
        )
    })?;

    let safe_host = sanitize_filename_token(&host_label);
    let safe_commit = sanitize_filename_token(&git_commit);
    let json_path = out_dir.join(format!("baseline-{safe_host}-{safe_commit}.json"));
    let md_path = out_dir.join(format!("baseline-{safe_host}-{safe_commit}.md"));

    let json_body = serde_json::to_string_pretty(&baseline)
        .map_err(|e| format!("failed to serialize baseline JSON: {e}"))?;
    fs::write(&json_path, format!("{json_body}\n"))
        .map_err(|e| format!("failed to write '{}': {e}", json_path.display()))?;

    let md_body = render_markdown_report(&baseline);
    fs::write(&md_path, &md_body)
        .map_err(|e| format!("failed to write '{}': {e}", md_path.display()))?;

    println!("Wave P0 stress-bench baseline written:");
    println!("  JSON:     {}", json_path.display());
    println!("  Markdown: {}", md_path.display());
    Ok(())
}

struct DaemonStressConfig<'a> {
    prism_bin: &'a Path,
    model_path: &'a Path,
    backend: &'a str,
    quantization: &'a str,
    profile: StressProfile,
    max_tokens: usize,
    soak_secs: u64,
}

fn run_daemon_stress_suite(
    cfg: &DaemonStressConfig<'_>,
    baseline: &mut WaveP0Baseline,
) -> Result<(), String> {
    let prism_bin = cfg.prism_bin;
    let model_path = cfg.model_path;
    let backend = cfg.backend;
    let quantization = cfg.quantization;
    let profile = cfg.profile;
    let max_tokens = cfg.max_tokens;
    let soak_secs = cfg.soak_secs;
    let port = pick_ephemeral_port()?;
    let admin_key = generate_ephemeral_key("stress-admin");
    let infer_key = generate_ephemeral_key("stress-infer");
    let tmp_dir =
        tempfile::tempdir().map_err(|e| format!("failed to create temporary directory: {e}"))?;
    let log_path = tmp_dir.path().join("prism-serve.log");

    let log_file = File::create(&log_path)
        .map_err(|e| format!("failed to create server log '{}': {e}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("failed to clone server log handle: {e}"))?;

    let mut serve_cmd = Command::new(prism_bin);
    serve_cmd
        .arg("serve")
        .arg("--no-auto-config")
        .arg("--tcp")
        .arg(format!("{LOOPBACK_HOST}:{port}"))
        .arg("--model-dir")
        .arg(model_path)
        .arg("--served-model-name")
        .arg(BENCH_TARGET_MODEL_ID)
        .arg("--backend")
        .arg(backend)
        .arg("--quantization")
        .arg(quantization)
        .arg("--prism-cache-dir")
        .arg(tmp_dir.path())
        .current_dir(tmp_dir.path())
        .env("PRISM_ADMIN_API_KEY", &admin_key)
        .env("PRISM_INFERENCE_API_KEY", &infer_key)
        .env_remove("PRISM_API_KEY")
        .env_remove("PRISM_HOST")
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    eprintln!(
        "[stress-bench] Starting isolated prism serve on {LOOPBACK_HOST}:{port} (L4 cold start)..."
    );
    let t0 = Instant::now();
    let child = serve_cmd
        .spawn()
        .map_err(|e| format!("failed to spawn prism serve '{}': {e}", prism_bin.display()))?;
    let mut guard = ServerChildGuard::new(child);

    wait_server_ready(port, &mut guard, &log_path)?;
    let ready_ms = t0.elapsed().as_secs_f64() * 1000.0;

    send_first_token_probe(port, &infer_key)?;
    let cold_start_first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;

    baseline.l4_cold_start = Some(L4ColdStartReport {
        model_path: model_path.to_string_lossy().into_owned(),
        backend: backend.to_string(),
        quantization: quantization.to_string(),
        ready_ms,
        cold_start_first_token_ms,
    });

    let base_url = format!("http://{LOOPBACK_HOST}:{port}");
    let max_tok_str = max_tokens.to_string();

    // L1 End-to-End Baseline scenarios
    eprintln!("[stress-bench] Running L1 scenarios against {base_url}...");
    let l1_single = run_http_prism_bench(
        prism_bin,
        &base_url,
        &infer_key,
        &[
            "--task",
            "chat",
            "--mode",
            "single",
            "--prompt-len",
            "128",
            "--max-tokens",
            &max_tok_str,
            "--warmup",
            "1",
            "--runs",
            "3",
        ],
    )?;
    baseline.scenarios.push(NamedBenchScenario {
        name: "l1_chat_single".to_string(),
        layer: "L1".to_string(),
        report: l1_single,
    });

    let l1_multi_turn = run_http_prism_bench(
        prism_bin,
        &base_url,
        &infer_key,
        &[
            "--task",
            "chat",
            "--mode",
            "multi-turn",
            "--turns",
            "4",
            "--reuse-prefix",
            "--max-tokens",
            "64",
            "--warmup",
            "1",
            "--runs",
            "1",
        ],
    )?;
    baseline.scenarios.push(NamedBenchScenario {
        name: "l1_chat_multi_turn_prefix".to_string(),
        layer: "L1".to_string(),
        report: l1_multi_turn,
    });

    let l1_messages = run_http_prism_bench(
        prism_bin,
        &base_url,
        &infer_key,
        &[
            "--task",
            "messages",
            "--mode",
            "single",
            "--prompt-len",
            "64",
            "--max-tokens",
            "64",
            "--warmup",
            "1",
            "--runs",
            "2",
        ],
    )?;
    baseline.scenarios.push(NamedBenchScenario {
        name: "l1_messages_anthropic".to_string(),
        layer: "L1".to_string(),
        report: l1_messages,
    });

    if profile == StressProfile::Full {
        let l1_long_ctx = run_http_prism_bench(
            prism_bin,
            &base_url,
            &infer_key,
            &[
                "--task",
                "chat",
                "--mode",
                "long-context",
                "--context-lens",
                "512,2048",
                "--max-tokens",
                "32",
                "--warmup",
                "1",
                "--runs",
                "1",
            ],
        )?;
        baseline.scenarios.push(NamedBenchScenario {
            name: "l1_chat_long_context".to_string(),
            layer: "L1".to_string(),
            report: l1_long_ctx,
        });
    }

    // L2 High Concurrency + 30% Chaos Cancel
    eprintln!("[stress-bench] Running L2 concurrent + 30% chaos cancel...");
    let l2_c4 = run_http_prism_bench(
        prism_bin,
        &base_url,
        &infer_key,
        &[
            "--task",
            "chat",
            "--mode",
            "concurrent",
            "--concurrency",
            "4",
            "--runs",
            "8",
            "--mix-cancel-rate",
            "0.30",
            "--max-tokens",
            "48",
            "--warmup",
            "0",
        ],
    )?;
    baseline.scenarios.push(NamedBenchScenario {
        name: "l2_concurrent_cancel".to_string(),
        layer: "L2".to_string(),
        report: l2_c4,
    });

    if profile == StressProfile::Full {
        let l2_c8 = run_http_prism_bench(
            prism_bin,
            &base_url,
            &infer_key,
            &[
                "--task",
                "chat",
                "--mode",
                "concurrent",
                "--concurrency",
                "8",
                "--runs",
                "16",
                "--mix-cancel-rate",
                "0.30",
                "--max-tokens",
                "48",
                "--warmup",
                "0",
            ],
        )?;
        baseline.scenarios.push(NamedBenchScenario {
            name: "l2_concurrent_cancel_c8".to_string(),
            layer: "L2".to_string(),
            report: l2_c8,
        });
    }

    let post_cancel_wire = fetch_devices_healthz(port, &admin_key)?;
    baseline.l2_post_cancel_health = Some(L2PostCancelHealth {
        post_cancel_active_requests: post_cancel_wire.concurrency.active_requests,
        post_cancel_open_http_streams: post_cancel_wire.concurrency.open_http_streams,
        post_cancel_aborted_requests: post_cancel_wire.concurrency.aborted_requests,
        dispatchable: post_cancel_wire.dispatchable,
    });

    if soak_secs > 0 {
        eprintln!("[stress-bench] Running L2 soak test for {soak_secs}s...");
        baseline.l2_soak = Some(run_l2_soak(port, &admin_key, &infer_key, soak_secs)?);
    }

    // L4 Predicted Outputs A/B comparison
    eprintln!("[stress-bench] Running L4 Predicted Outputs match vs miss...");
    let pred_match = run_http_prism_bench(
        prism_bin,
        &base_url,
        &infer_key,
        &[
            "--task",
            "chat",
            "--mode",
            "single",
            "--prompt",
            L4_PREDICTION_PROMPT,
            "--prediction",
            L4_PREDICTION_MATCH_TEXT,
            "--max-tokens",
            "64",
            "--warmup",
            "0",
            "--runs",
            "2",
        ],
    )?;
    let pred_miss = run_http_prism_bench(
        prism_bin,
        &base_url,
        &infer_key,
        &[
            "--task",
            "chat",
            "--mode",
            "single",
            "--prompt",
            L4_PREDICTION_PROMPT,
            "--prediction",
            L4_PREDICTION_MISS_TEXT,
            "--max-tokens",
            "64",
            "--warmup",
            "0",
            "--runs",
            "2",
        ],
    )?;

    let latency_speedup_ratio = (pred_match.avg_latency_ms > 0.0)
        .then(|| pred_miss.avg_latency_ms / pred_match.avg_latency_ms);
    let throughput_speedup_ratio = (pred_miss.avg_decode_tok_s > 0.0)
        .then(|| pred_match.avg_decode_tok_s / pred_miss.avg_decode_tok_s);

    baseline.l4_predicted_outputs = Some(L4PredictedOutputsComparison {
        match_avg_latency_ms: pred_match.avg_latency_ms,
        miss_avg_latency_ms: pred_miss.avg_latency_ms,
        latency_speedup_ratio,
        match_decode_tok_s: pred_match.avg_decode_tok_s,
        miss_decode_tok_s: pred_miss.avg_decode_tok_s,
        throughput_speedup_ratio,
    });

    baseline.scenarios.push(NamedBenchScenario {
        name: "l4_prediction_match".to_string(),
        layer: "L4".to_string(),
        report: pred_match,
    });
    baseline.scenarios.push(NamedBenchScenario {
        name: "l4_prediction_miss".to_string(),
        layer: "L4".to_string(),
        report: pred_miss,
    });

    guard.shutdown();
    Ok(())
}

fn run_l3_decode_floor(prism_bin: &Path, backend: &str) -> Result<DecodeFloorReport, String> {
    let mut cmd = Command::new(prism_bin);
    cmd.args([
        "bench",
        "--mode",
        "decode-floor",
        "--backend",
        backend,
        "--format",
        "json",
    ])
    .env_remove("PRISM_HOST")
    .env_remove("PRISM_API_KEY");

    let output = run_command_with_timeout(
        &mut cmd,
        Duration::from_secs(DECODE_FLOOR_TIMEOUT_SECS),
        true,
    )?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "prism bench --mode decode-floor failed ({}): {}",
            output.status,
            truncate_preview(stderr.trim(), 600)
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("decode-floor stdout is not valid UTF-8: {e}"))?;
    serde_json::from_str::<DecodeFloorReport>(stdout.trim())
        .map_err(|e| format!("failed to parse DecodeFloorReport JSON: {e}"))
}

fn run_http_prism_bench(
    prism_bin: &Path,
    base_url: &str,
    api_key: &str,
    extra_args: &[&str],
) -> Result<BenchReportDto, String> {
    let mut cmd = Command::new(prism_bin);
    cmd.arg("--host")
        .arg(base_url)
        .arg("bench")
        .arg(BENCH_TARGET_MODEL_ID)
        .arg("--format")
        .arg("json")
        .args(extra_args)
        .env("PRISM_API_KEY", api_key)
        .env_remove("PRISM_HOST");

    let output = run_command_with_timeout(
        &mut cmd,
        Duration::from_secs(BENCH_SUBCMD_TIMEOUT_SECS),
        true,
    )?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "prism bench {:?} failed ({}): {}",
            extra_args,
            output.status,
            truncate_preview(stderr.trim(), 600)
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("prism bench stdout is not valid UTF-8: {e}"))?;
    serde_json::from_str::<BenchReportDto>(stdout.trim())
        .map_err(|e| format!("failed to parse BenchReport JSON for {:?}: {e}", extra_args))
}

fn run_local_retrieval_bench(
    prism_bin: &Path,
    model_path: &Path,
    task: &str,
    backend: &str,
    quantization: &str,
    rerank_docs: Option<usize>,
) -> Result<BenchReportDto, String> {
    let mut cmd = Command::new(prism_bin);
    cmd.arg("bench")
        .arg(model_path)
        .args([
            "--task",
            task,
            "--backend",
            backend,
            "--quantization",
            quantization,
            "--format",
            "json",
            "--warmup",
            "1",
            "--runs",
            "5",
        ])
        .env_remove("PRISM_HOST")
        .env_remove("PRISM_API_KEY");
    if let Some(docs) = rerank_docs {
        cmd.arg("--rerank-docs").arg(docs.to_string());
    }

    let output = run_command_with_timeout(
        &mut cmd,
        Duration::from_secs(BENCH_SUBCMD_TIMEOUT_SECS),
        true,
    )?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "prism bench --task {task} failed ({}): {}",
            output.status,
            truncate_preview(stderr.trim(), 600)
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("prism bench --task {task} stdout is not valid UTF-8: {e}"))?;
    serde_json::from_str::<BenchReportDto>(stdout.trim())
        .map_err(|e| format!("failed to parse BenchReport JSON for --task {task}: {e}"))
}

fn run_l2_soak(
    port: u16,
    admin_key: &str,
    infer_key: &str,
    soak_secs: u64,
) -> Result<L2SoakReport, String> {
    let start_wire = fetch_devices_healthz(port, admin_key)?;
    let start_snap = snapshot_from_devices_wire(&start_wire);

    let deadline = Duration::from_secs(soak_secs);
    let soak_begin = Instant::now();
    let mut requests_total: u64 = 0;
    let mut requests_failed: u64 = 0;

    let payload = ChatProbeRequest {
        model: BENCH_TARGET_MODEL_ID,
        messages: [ChatProbeMessage {
            role: "user",
            content: "Reply with one concise sentence about system stability.",
        }],
        max_tokens: SOAK_REQUEST_MAX_TOKENS,
        temperature: 0.0,
        stream: false,
    };
    let payload_bytes = serde_json::to_vec(&payload)
        .map_err(|e| format!("failed to serialize soak chat payload: {e}"))?;

    while soak_begin.elapsed() < deadline {
        requests_total = requests_total.saturating_add(1);
        match http_request_raw(
            port,
            "POST",
            "/v1/chat/completions",
            Some(&payload_bytes),
            Some(infer_key),
            HTTP_PROBE_TIMEOUT_SECS,
        ) {
            Ok((200, _)) => {}
            Ok((status, body)) => {
                requests_failed = requests_failed.saturating_add(1);
                eprintln!(
                    "[stress-bench] soak request #{requests_total} returned HTTP {status}: {}",
                    truncate_preview(&String::from_utf8_lossy(&body), 160)
                );
            }
            Err(err) => {
                requests_failed = requests_failed.saturating_add(1);
                eprintln!("[stress-bench] soak request #{requests_total} failed: {err}");
            }
        }
        if soak_begin.elapsed() < deadline {
            std::thread::sleep(Duration::from_millis(SOAK_SLEEP_INTERVAL_MS));
        }
    }

    let actual_elapsed_secs = soak_begin.elapsed().as_secs_f64();
    let end_wire = fetch_devices_healthz(port, admin_key)?;
    let end_snap = snapshot_from_devices_wire(&end_wire);

    let rss_growth_pct = compute_growth_pct(start_snap.process_rss_bytes, end_snap.process_rss_bytes);
    let vram_growth_pct = compute_growth_pct(start_snap.vram_used_bytes, end_snap.vram_used_bytes);
    let fd_delta = match (start_snap.process_open_fds, end_snap.process_open_fds) {
        (Some(s), Some(e)) => Some(signed_u64_delta(e, s)),
        _ => None,
    };

    Ok(L2SoakReport {
        duration_secs: soak_secs,
        actual_elapsed_secs,
        requests_total,
        requests_failed,
        start: start_snap,
        end: end_snap,
        rss_growth_pct,
        vram_growth_pct,
        fd_delta,
    })
}

fn run_l5_llama_bench_if_available(
    explicit_llama_bench: Option<&Path>,
    model_path: &Path,
    max_tokens: usize,
    scenarios: &[NamedBenchScenario],
) -> Result<Option<L5LlamaCppReport>, String> {
    let Some(llama_bin) = find_llama_bench(explicit_llama_bench)? else {
        eprintln!("[stress-bench] L5 skipped: llama-bench not found in PATH or {HOMEBREW_LLAMA_BENCH_PATH}.");
        return Ok(None);
    };
    let Some(gguf_path) = resolve_gguf_for_llama_bench(model_path)? else {
        eprintln!(
            "[stress-bench] L5 skipped: '{}' does not resolve to a standalone .gguf file.",
            model_path.display()
        );
        return Ok(None);
    };

    eprintln!(
        "[stress-bench] Running L5 llama-bench ({}) on {}...",
        llama_bin.display(),
        gguf_path.display()
    );
    let mut cmd = Command::new(&llama_bin);
    cmd.arg("-m")
        .arg(&gguf_path)
        .args(["-p", "128,512", "-n"])
        .arg(max_tokens.to_string())
        .args(["-r", "3", "-o", "json"]);

    let output = run_command_with_timeout(
        &mut cmd,
        Duration::from_secs(LLAMA_BENCH_TIMEOUT_SECS),
        true,
    )?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "llama-bench failed ({}): {}",
            output.status,
            truncate_preview(stderr.trim(), 600)
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("llama-bench stdout is not valid UTF-8: {e}"))?;

    let mut report = parse_llama_bench_json(
        &stdout,
        &llama_bin.to_string_lossy(),
        &gguf_path.to_string_lossy(),
    )?;

    if let Some(prism_single) = scenarios
        .iter()
        .find(|s| s.name == "l1_chat_single")
        .map(|s| s.report.avg_decode_tok_s)
    {
        report.prism_decode_tok_s = Some(prism_single);
        if let Some(llama_tg) = report.tg_tok_s
            && llama_tg > 0.0
        {
            report.prism_vs_llama_decode_ratio = Some(prism_single / llama_tg);
        }
    }

    Ok(Some(report))
}

/// Parses `llama-bench -o json` output array into a structured [`L5LlamaCppReport`].
pub fn parse_llama_bench_json(
    raw_json: &str,
    llama_bench_bin: &str,
    gguf_path: &str,
) -> Result<L5LlamaCppReport, String> {
    let rows: Vec<LlamaBenchJsonRow> = serde_json::from_str(raw_json.trim())
        .map_err(|e| format!("failed to parse llama-bench JSON array: {e}"))?;
    if rows.is_empty() {
        return Err("llama-bench returned an empty JSON array".to_string());
    }

    let first = &rows[0];
    let mut prompt_runs = Vec::new();
    let mut gen_runs = Vec::new();
    let mut pp128_tok_s = None;
    let mut pp512_tok_s = None;
    let mut tg_n_gen = None;
    let mut tg_tok_s = None;

    for row in &rows {
        if row.n_prompt > 0 && row.n_gen == 0 {
            if row.n_prompt == 128 {
                pp128_tok_s = Some(row.avg_ts);
            } else if row.n_prompt == 512 {
                pp512_tok_s = Some(row.avg_ts);
            }
            prompt_runs.push(LlamaBenchRunMetric {
                n_prompt: row.n_prompt,
                n_gen: row.n_gen,
                avg_ts: row.avg_ts,
                stddev_ts: row.stddev_ts,
            });
        } else if row.n_prompt == 0 && row.n_gen > 0 {
            if tg_tok_s.is_none() {
                tg_n_gen = Some(row.n_gen);
                tg_tok_s = Some(row.avg_ts);
            }
            gen_runs.push(LlamaBenchRunMetric {
                n_prompt: row.n_prompt,
                n_gen: row.n_gen,
                avg_ts: row.avg_ts,
                stddev_ts: row.stddev_ts,
            });
        }
    }

    Ok(L5LlamaCppReport {
        llama_bench_bin: llama_bench_bin.to_string(),
        gguf_path: gguf_path.to_string(),
        build_commit: first.build_commit.clone(),
        build_number: first.build_number,
        model_type: first.model_type.clone(),
        model_size: first.model_size,
        model_n_params: first.model_n_params,
        backends: first.backends.clone(),
        gpu_info: first.gpu_info.clone(),
        cpu_info: first.cpu_info.clone(),
        pp128_tok_s,
        pp512_tok_s,
        tg_n_gen,
        tg_tok_s,
        prompt_runs,
        gen_runs,
        prism_decode_tok_s: None,
        prism_vs_llama_decode_ratio: None,
    })
}

/// Resolves a model file or directory to a primary `.gguf` file for `llama-bench`, skipping `mmproj*.gguf`.
pub fn resolve_gguf_for_llama_bench(model_path: &Path) -> Result<Option<PathBuf>, String> {
    if model_path.is_file() {
        return Ok(is_primary_gguf_file(model_path).then(|| model_path.to_path_buf()));
    }
    if !model_path.is_dir() {
        return Ok(None);
    }

    let entries = fs::read_dir(model_path).map_err(|e| {
        format!(
            "failed to read model directory '{}' while locating .gguf: {e}",
            model_path.display()
        )
    })?;

    let mut candidates: Vec<(bool, u64, String, PathBuf)> = Vec::new();
    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("failed reading directory entry: {e}"))?;
        let path = entry.path();
        if !path.is_file() || !is_primary_gguf_file(&path) {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_first_shard = name.contains("-00001-of-");
        let size = entry.metadata().map_or(0, |m| m.len());
        candidates.push((is_first_shard, size, name, path));
    }

    candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    Ok(candidates.into_iter().next().map(|(_, _, _, path)| path))
}

fn is_primary_gguf_file(path: &Path) -> bool {
    let is_gguf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !is_gguf {
        return false;
    }
    let name_lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    !name_lower.contains("mmproj")
}

/// Evaluates metric diffs between two baselines without failing.
#[must_use]
pub fn evaluate_baseline_diff(
    base: &WaveP0Baseline,
    head: &WaveP0Baseline,
    threshold_pct: f64,
) -> CompareReport {
    let mut rows = Vec::new();

    let head_scenarios: BTreeMap<&str, &NamedBenchScenario> = head
        .scenarios
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    for base_sc in &base.scenarios {
        let Some(head_sc) = head_scenarios.get(base_sc.name.as_str()) else {
            continue;
        };
        let target = base_sc.name.as_str();
        push_f64_diff(
            &mut rows,
            target,
            "avg_decode_tok_s",
            base_sc.report.avg_decode_tok_s,
            head_sc.report.avg_decode_tok_s,
            MetricDirection::HigherIsBetter,
            threshold_pct,
        );
        push_f64_diff(
            &mut rows,
            target,
            "avg_ttft_ms",
            base_sc.report.avg_ttft_ms,
            head_sc.report.avg_ttft_ms,
            MetricDirection::LowerIsBetter,
            threshold_pct,
        );
        push_f64_diff(
            &mut rows,
            target,
            "p95_latency_ms",
            base_sc.report.p95_latency_ms,
            head_sc.report.p95_latency_ms,
            MetricDirection::LowerIsBetter,
            threshold_pct,
        );
        if let (Some(b), Some(h)) = (base_sc.report.peak_vram_bytes, head_sc.report.peak_vram_bytes)
        {
            push_f64_diff(
                &mut rows,
                target,
                "peak_vram_bytes",
                b as f64,
                h as f64,
                MetricDirection::LowerIsBetter,
                threshold_pct,
            );
        }
        if let (Some(b), Some(h)) = (base_sc.report.peak_rss_bytes, head_sc.report.peak_rss_bytes) {
            push_f64_diff(
                &mut rows,
                target,
                "peak_rss_bytes",
                b as f64,
                h as f64,
                MetricDirection::LowerIsBetter,
                threshold_pct,
            );
        }
    }

    if let (Some(base_l3), Some(head_l3)) = (&base.l3_decode_floor, &head.l3_decode_floor) {
        let head_entries: BTreeMap<(&str, &str, &str), &KernelFloorEntryReport> = head_l3
            .entries
            .iter()
            .map(|e| ((e.backend.as_str(), e.op.as_str(), e.quant.as_str()), e))
            .collect();

        for base_entry in &base_l3.entries {
            let key = (
                base_entry.backend.as_str(),
                base_entry.op.as_str(),
                base_entry.quant.as_str(),
            );
            let Some(head_entry) = head_entries.get(&key) else {
                continue;
            };
            let target = format!(
                "l3:{}/{}/{}",
                base_entry.backend, base_entry.op, base_entry.quant
            );
            push_f64_diff(
                &mut rows,
                &target,
                "measured_gbps",
                base_entry.measured_gbps,
                head_entry.measured_gbps,
                MetricDirection::HigherIsBetter,
                threshold_pct,
            );
        }
    }

    let regressions: Vec<CompareRow> = rows.iter().filter(|r| r.regressed).cloned().collect();
    CompareReport {
        threshold_pct,
        rows,
        regressions,
    }
}

/// Compares two baselines and returns `Err` when any metric regresses beyond `threshold_pct`.
pub fn compare_baselines(
    base: &WaveP0Baseline,
    head: &WaveP0Baseline,
    threshold_pct: f64,
) -> Result<CompareReport, String> {
    let report = evaluate_baseline_diff(base, head, threshold_pct);
    if report.regressions.is_empty() {
        return Ok(report);
    }
    let summary: Vec<String> = report
        .regressions
        .iter()
        .map(|r| {
            format!(
                "{}.{} ({:.2} -> {:.2}, {:+.2}%)",
                r.target, r.metric, r.base_value, r.head_value, r.delta_pct
            )
        })
        .collect();
    Err(format!(
        "baseline regression detected: {} metric(s) exceeded threshold {:.2}%: {}",
        report.regressions.len(),
        threshold_pct,
        summary.join("; ")
    ))
}

fn push_f64_diff(
    rows: &mut Vec<CompareRow>,
    target: &str,
    metric: &str,
    base_value: f64,
    head_value: f64,
    direction: MetricDirection,
    threshold_pct: f64,
) {
    if !base_value.is_finite() || base_value <= 0.0 {
        return;
    }
    let (delta_pct, regressed) = if !head_value.is_finite() {
        (f64::NAN, true)
    } else {
        let delta = ((head_value - base_value) / base_value) * 100.0;
        let is_bad = match direction {
            MetricDirection::HigherIsBetter => delta < -threshold_pct,
            MetricDirection::LowerIsBetter => delta > threshold_pct,
        };
        (delta, is_bad)
    };
    rows.push(CompareRow {
        target: target.to_string(),
        metric: metric.to_string(),
        base_value,
        head_value,
        delta_pct,
        regressed,
    });
}

fn run_compare_mode(paths: &[PathBuf], threshold_pct: f64) -> Result<(), String> {
    let [base_path, head_path] = paths else {
        return Err("--compare requires exactly 2 paths: <BASE_JSON> <HEAD_JSON>".to_string());
    };
    let base = load_baseline_file(base_path)?;
    let head = load_baseline_file(head_path)?;
    let report = evaluate_baseline_diff(&base, &head, threshold_pct);

    println!(
        "Wave P0 Baseline Diff (threshold = {:.2}%): {} vs {}",
        report.threshold_pct,
        base_path.display(),
        head_path.display()
    );
    println!(
        "{:<34} {:<18} {:>14} {:>14} {:>10} {:<10}",
        "TARGET", "METRIC", "BASE", "HEAD", "DELTA", "STATUS"
    );
    println!("{}", "-".repeat(106));
    for row in &report.rows {
        let status = if row.regressed { "REGRESSION" } else { "OK" };
        println!(
            "{:<34} {:<18} {:>14.2} {:>14.2} {:>+9.2}% {:<10}",
            row.target, row.metric, row.base_value, row.head_value, row.delta_pct, status
        );
    }

    let verified = compare_baselines(&base, &head, threshold_pct)?;
    println!(
        "PASS: {} metric(s) compared, 0 regressions beyond {:.2}%.",
        verified.rows.len(),
        verified.threshold_pct
    );
    Ok(())
}

fn load_baseline_file(path: &Path) -> Result<WaveP0Baseline, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read baseline file '{}': {e}", path.display()))?;
    serde_json::from_str::<WaveP0Baseline>(&raw)
        .map_err(|e| format!("failed to parse baseline JSON '{}': {e}", path.display()))
}

/// Renders a complete human-readable Markdown summary report covering L1-L5 sections.
#[must_use]
pub fn render_markdown_report(baseline: &WaveP0Baseline) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Prism-Infer Wave P0 Stress-Bench Baseline ({} @ {})",
        baseline.host_label, baseline.git_commit
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "- **Schema Version**: `{}`", baseline.schema_version);
    let _ = writeln!(out, "- **Prism Version**: `{}`", baseline.prism_version);
    let _ = writeln!(
        out,
        "- **Host**: `{}` (`{}/{}`)",
        baseline.host_label, baseline.host_os, baseline.host_arch
    );
    let _ = writeln!(
        out,
        "- **Profile**: `{}` | **Backend**: `{}` | **Quantization**: `{}`",
        baseline.profile.as_str(),
        baseline.backend,
        baseline.quantization
    );
    let _ = writeln!(
        out,
        "- **Max Tokens**: `{}` | **Soak Duration**: `{}s` | **Generated Unix**: `{}`",
        baseline.max_tokens, baseline.soak_secs, baseline.generated_at_unix_secs
    );
    if let Some(ref model) = baseline.model_path {
        let _ = writeln!(out, "- **Model**: `{model}`");
    }

    // L1 Section
    let _ = writeln!(out);
    let _ = writeln!(out, "## L1 End-to-End Baseline");
    let l1_scenarios: Vec<&NamedBenchScenario> = baseline
        .scenarios
        .iter()
        .filter(|s| s.layer == "L1")
        .collect();
    if l1_scenarios.is_empty() {
        let _ = writeln!(out, "_Skipped or no L1 scenarios recorded._");
    } else {
        append_scenarios_table(&mut out, &l1_scenarios);
    }

    // L2 Section
    let _ = writeln!(out);
    let _ = writeln!(out, "## L2 Concurrency, Chaos Cancellation & Soak Endurance");
    let l2_scenarios: Vec<&NamedBenchScenario> = baseline
        .scenarios
        .iter()
        .filter(|s| s.layer == "L2")
        .collect();
    if l2_scenarios.is_empty() {
        let _ = writeln!(out, "_Skipped or no L2 scenarios recorded._");
    } else {
        append_scenarios_table(&mut out, &l2_scenarios);
    }

    if let Some(ref health) = baseline.l2_post_cancel_health {
        let _ = writeln!(out);
        let _ = writeln!(out, "### L2 Post-Cancel Resource Hygiene (`/healthz/devices`)");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Dispatchable | Post-Cancel Active Requests | Post-Cancel Open HTTP Streams | Aborted Requests |"
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            health.dispatchable,
            health.post_cancel_active_requests,
            health.post_cancel_open_http_streams,
            health.post_cancel_aborted_requests
        );
    }

    if let Some(ref soak) = baseline.l2_soak {
        let _ = writeln!(out);
        let _ = writeln!(out, "### L2 Soak Stability");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Duration (s) | Requests | Failed | Start RSS | End RSS | RSS Growth | Start VRAM | End VRAM | VRAM Growth | FD Delta |"
        );
        let _ = writeln!(
            out,
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        let _ = writeln!(
            out,
            "| {:.1} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            soak.actual_elapsed_secs,
            soak.requests_total,
            soak.requests_failed,
            format_opt_bytes(soak.start.process_rss_bytes),
            format_opt_bytes(soak.end.process_rss_bytes),
            format_opt_pct(soak.rss_growth_pct),
            format_opt_bytes(soak.start.vram_used_bytes),
            format_opt_bytes(soak.end.vram_used_bytes),
            format_opt_pct(soak.vram_growth_pct),
            format_opt_i64(soak.fd_delta)
        );
    }

    // L3 Section
    let _ = writeln!(out);
    let _ = writeln!(out, "## L3 HAL Decode Floor");
    if let Some(ref l3) = baseline.l3_decode_floor {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- **Backend**: `{}` | **Device**: `{}` | **HW Floor**: `{:.2} GB/s` | **Host Floor**: `{:.2} GB/s` | **Gate**: `{:.1}%` (`{}` pass / `{}` below)",
            l3.backend,
            l3.device_name,
            l3.hardware_floor_gbps,
            l3.host_floor_gbps,
            l3.floor_gate_pct,
            l3.passing_count,
            l3.below_gate_count
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Backend | Op | Quant | Shape | Measured (GB/s) | Floor (GB/s) | Efficiency | Avg (us) | Gate |"
        );
        let _ = writeln!(
            out,
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"
        );
        for e in &l3.entries {
            let gate = if e.below_floor_gate { "BELOW" } else { "PASS" };
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{}` | `{}x{}` | {:.2} | {:.2} | {:.1}% | {:.1} | {} |",
                e.backend,
                e.op,
                e.quant,
                e.rows,
                e.cols,
                e.measured_gbps,
                e.floor_gbps,
                e.efficiency_pct,
                e.avg_us,
                gate
            );
        }
    } else {
        let _ = writeln!(out, "_Skipped._");
    }

    // L4 Section
    let _ = writeln!(out);
    let _ = writeln!(out, "## L4 Cold Start & Predicted Outputs");
    if let Some(ref cold) = baseline.l4_cold_start {
        let _ = writeln!(out);
        let _ = writeln!(out, "### L4 Cold-Start Mount Timing");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Ready (ms) | Cold-Start First Token (ms) | Backend | Quantization |");
        let _ = writeln!(out, "| ---: | ---: | --- | --- |");
        let _ = writeln!(
            out,
            "| {:.2} | {:.2} | `{}` | `{}` |",
            cold.ready_ms, cold.cold_start_first_token_ms, cold.backend, cold.quantization
        );
    }

    let l4_scenarios: Vec<&NamedBenchScenario> = baseline
        .scenarios
        .iter()
        .filter(|s| s.layer == "L4")
        .collect();
    if !l4_scenarios.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "### L4 Predicted Outputs Scenarios");
        append_scenarios_table(&mut out, &l4_scenarios);
    }

    if let Some(ref po) = baseline.l4_predicted_outputs {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Match Avg Latency (ms) | Miss Avg Latency (ms) | Latency Speedup | Match Decode (tok/s) | Miss Decode (tok/s) | Throughput Ratio |"
        );
        let _ = writeln!(out, "| ---: | ---: | ---: | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| {:.2} | {:.2} | {} | {:.2} | {:.2} | {} |",
            po.match_avg_latency_ms,
            po.miss_avg_latency_ms,
            format_opt_ratio(po.latency_speedup_ratio),
            po.match_decode_tok_s,
            po.miss_decode_tok_s,
            format_opt_ratio(po.throughput_speedup_ratio)
        );
    }
    if baseline.l4_cold_start.is_none() && l4_scenarios.is_empty() {
        let _ = writeln!(out, "_Skipped._");
    }

    // L5 Section
    let _ = writeln!(out);
    let _ = writeln!(out, "## L5 Same-Host Comparison vs `llama.cpp`");
    if let Some(ref l5) = baseline.l5_llama_cpp {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- **Binary**: `{}` | **GGUF**: `{}` | **Build**: `{}` (`{}`)",
            l5.llama_bench_bin,
            l5.gguf_path,
            l5.build_commit.as_deref().unwrap_or("unknown"),
            l5.build_number
                .map_or_else(|| "n/a".to_string(), |n| n.to_string())
        );
        if let Some(ref model_type) = l5.model_type {
            let _ = writeln!(
                out,
                "- **Model Type**: `{model_type}` | **Backends**: `{}`",
                l5.backends.as_deref().unwrap_or("unknown")
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| pp128 (tok/s) | pp512 (tok/s) | tg{} (tok/s) | Prism Decode (tok/s) | Prism / llama.cpp |",
            l5.tg_n_gen
                .map_or_else(|| "N".to_string(), |n| n.to_string())
        );
        let _ = writeln!(out, "| ---: | ---: | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} |",
            format_opt_f64(l5.pp128_tok_s),
            format_opt_f64(l5.pp512_tok_s),
            format_opt_f64(l5.tg_tok_s),
            format_opt_f64(l5.prism_decode_tok_s),
            format_opt_ratio(l5.prism_vs_llama_decode_ratio)
        );
    } else {
        let _ = writeln!(out, "_Skipped or `llama-bench` / `.gguf` unavailable._");
    }

    out
}

fn append_scenarios_table(out: &mut String, scenarios: &[&NamedBenchScenario]) {
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Scenario | Task | Mode | Conc | Decode (tok/s) | Total (tok/s) | Avg TTFT (ms) | P95 Latency (ms) | Prefix Hit | Cancelled | Peak VRAM | Peak RSS |"
    );
    let _ = writeln!(
        out,
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for sc in scenarios {
        let r = &sc.report;
        let _ = writeln!(
            out,
            "| `{}` | `{}` | `{}` | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.1}% | {} | {} | {} |",
            sc.name,
            r.task,
            r.mode,
            r.concurrency,
            r.avg_decode_tok_s,
            r.total_throughput_tok_s,
            r.avg_ttft_ms,
            r.p95_latency_ms,
            r.avg_prefix_hit_ratio * 100.0,
            r.cancelled_count,
            format_opt_bytes(r.peak_vram_bytes),
            format_opt_bytes(r.peak_rss_bytes),
        );
    }
}

fn resolve_prism_bin(repo_root: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
        }
        return Err(format!(
            "specified --prism-bin does not exist or is not a file: '{}'",
            path.display()
        ));
    }

    let exe_name = if cfg!(windows) { "prism.exe" } else { "prism" };
    let release = repo_root.join("target").join("release").join(exe_name);
    if release.is_file() {
        return Ok(release);
    }
    let debug = repo_root.join("target").join("debug").join(exe_name);
    if debug.is_file() {
        return Ok(debug);
    }
    Err(format!(
        "prism binary not found at '{}' or '{}'; build with `cargo build --release -p prism-server --bin prism` or pass --prism-bin <PATH>",
        release.display(),
        debug.display()
    ))
}

fn find_llama_bench(explicit: Option<&Path>) -> Result<Option<PathBuf>, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(Some(
                fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
            ));
        }
        return Err(format!(
            "specified --llama-bench does not exist or is not a file: '{}'",
            path.display()
        ));
    }

    let exe_name = if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    };
    if let Some(path_var) = std::env::vars_os().find_map(|(k, v)| (k == "PATH").then_some(v)) {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Ok(Some(candidate));
            }
        }
    }

    let homebrew = Path::new(HOMEBREW_LLAMA_BENCH_PATH);
    if homebrew.is_file() {
        return Ok(Some(homebrew.to_path_buf()));
    }
    Ok(None)
}

fn resolve_git_short_commit(repo_root: &Path) -> String {
    let mut cmd = Command::new("git");
    cmd.args(["rev-parse", "--short", "HEAD"])
        .current_dir(repo_root);
    match run_command_with_timeout(&mut cmd, Duration::from_secs(GIT_CMD_TIMEOUT_SECS), true) {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if s.is_empty() {
                "unknown".to_string()
            } else {
                s
            }
        }
        _ => "unknown".to_string(),
    }
}

fn pick_ephemeral_port() -> Result<u16, String> {
    let listener = TcpListener::bind((LOOPBACK_HOST, 0))
        .map_err(|e| format!("failed to bind ephemeral loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed reading ephemeral socket address: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn generate_ephemeral_key(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    let seq = KEY_SEQ.fetch_add(1, Ordering::Relaxed);
    let seed = format!("{prefix}:{nanos}:{pid}:{seq}");
    format!("prism-{prefix}-{}", &sha256_bytes(seed.as_bytes())[..32])
}

fn wait_server_ready(
    port: u16,
    guard: &mut ServerChildGuard,
    log_path: &Path,
) -> Result<(), String> {
    let start = Instant::now();
    let deadline = Duration::from_secs(SERVER_STARTUP_TIMEOUT_SECS);
    loop {
        if let Some(status) = guard.poll_exit()? {
            let tail = read_log_tail(log_path, 1200);
            return Err(format!(
                "prism serve exited early with {status} before becoming ready.\nServer log tail:\n{tail}"
            ));
        }
        if start.elapsed() >= deadline {
            let tail = read_log_tail(log_path, 1200);
            return Err(format!(
                "prism serve did not become ready within {SERVER_STARTUP_TIMEOUT_SECS}s.\nServer log tail:\n{tail}"
            ));
        }

        if let Ok((200, body)) = http_request_raw(
            port,
            "GET",
            "/healthz",
            None,
            None,
            HTTP_HEALTH_TIMEOUT_SECS,
        ) {
            let parsed: Value = serde_json::from_slice(&body)
                .map_err(|e| format!("invalid JSON from /healthz: {e}"))?;
            if let Some(models) = parsed.get("models").and_then(Value::as_array)
                && let Some(target) = models.iter().find(|m| {
                    m.get("model_id").and_then(Value::as_str) == Some(BENCH_TARGET_MODEL_ID)
                })
            {
                match target.get("runtime_status").and_then(Value::as_str) {
                    Some("ready") => return Ok(()),
                    Some("failed") => {
                        let msg = target
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown model load failure");
                        return Err(format!(
                            "prism serve failed to load '{BENCH_TARGET_MODEL_ID}': {msg}"
                        ));
                    }
                    _ => {}
                }
            } else {
                return Ok(());
            }
        }
        std::thread::sleep(Duration::from_millis(HEALTH_POLL_INTERVAL_MS));
    }
}

fn send_first_token_probe(port: u16, infer_key: &str) -> Result<(), String> {
    let payload = ChatProbeRequest {
        model: BENCH_TARGET_MODEL_ID,
        messages: [ChatProbeMessage {
            role: "user",
            content: "Hi",
        }],
        max_tokens: 1,
        temperature: 0.0,
        stream: false,
    };
    let bytes = serde_json::to_vec(&payload)
        .map_err(|e| format!("failed to serialize cold-start probe payload: {e}"))?;
    let (status, body) = http_request_raw(
        port,
        "POST",
        "/v1/chat/completions",
        Some(&bytes),
        Some(infer_key),
        HTTP_PROBE_TIMEOUT_SECS,
    )?;
    if status != 200 {
        return Err(format!(
            "cold-start first-token probe returned HTTP {status}: {}",
            truncate_preview(&String::from_utf8_lossy(&body), 400)
        ));
    }
    Ok(())
}

fn fetch_devices_healthz(port: u16, admin_key: &str) -> Result<DevicesHealthzWire, String> {
    let (status, body) = http_request_raw(
        port,
        "GET",
        "/healthz/devices",
        None,
        Some(admin_key),
        HTTP_HEALTH_TIMEOUT_SECS,
    )?;
    if status != 200 && status != 503 {
        return Err(format!(
            "GET /healthz/devices returned unexpected HTTP {status}: {}",
            truncate_preview(&String::from_utf8_lossy(&body), 300)
        ));
    }
    serde_json::from_slice::<DevicesHealthzWire>(&body)
        .map_err(|e| format!("failed to parse /healthz/devices JSON: {e}"))
}

fn snapshot_from_devices_wire(wire: &DevicesHealthzWire) -> ResourceSnapshot {
    let vram_used_bytes = (!wire.devices.is_empty())
        .then(|| wire.devices.iter().map(|d| d.vram_used_bytes).sum());
    ResourceSnapshot {
        vram_used_bytes,
        process_rss_bytes: wire.process_rss_bytes,
        process_open_fds: wire.process_open_fds,
    }
}

fn http_request_raw(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    bearer_key: Option<&str>,
    timeout_secs: u64,
) -> Result<(u16, Vec<u8>), String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("connect {addr}{path} failed: {e}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| format!("set_read_timeout failed: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("set_write_timeout failed: {e}"))?;

    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {LOOPBACK_HOST}:{port}\r\nConnection: close\r\n"
    );
    if let Some(key) = bearer_key {
        let _ = write!(req, "Authorization: Bearer {key}\r\n");
    }
    if let Some(payload) = body {
        let _ = write!(
            req,
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        );
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write HTTP headers to {path} failed: {e}"))?;
    if let Some(payload) = body
        && !payload.is_empty()
    {
        stream
            .write_all(payload)
            .map_err(|e| format!("write HTTP body to {path} failed: {e}"))?;
    }
    stream
        .flush()
        .map_err(|e| format!("flush HTTP request to {path} failed: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read HTTP status line from {path} failed: {e}"))?;
    let status_code = parse_http_status_code(&status_line)?;

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read HTTP header line from {path} failed: {e}"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let data = if is_chunked {
        read_chunked_http_body(&mut reader)
            .map_err(|e| format!("read chunked body from {path} failed: {e}"))?
    } else if let Some(cl) = headers.get("content-length") {
        let len: usize = cl
            .parse()
            .map_err(|e| format!("invalid Content-Length '{cl}' from {path}: {e}"))?;
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("read body from {path} failed: {e}"))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|e| format!("read body to EOF from {path} failed: {e}"))?;
        buf
    };

    Ok((status_code, data))
}

fn parse_http_status_code(status_line: &str) -> Result<u16, String> {
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/") {
        return Err(format!("invalid HTTP status line: {status_line:?}"));
    }
    let code = parts
        .next()
        .ok_or_else(|| format!("missing HTTP status code in {status_line:?}"))?;
    code.parse::<u16>()
        .map_err(|e| format!("invalid HTTP status code '{code}': {e}"))
}

fn read_chunked_http_body<R: BufRead>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading chunk size",
            ));
        }
        let hex = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let len = usize::from_str_radix(hex, 16)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk '{hex}': {e}")))?;
        if len == 0 {
            loop {
                let mut trailer = String::new();
                let tn = reader.read_line(&mut trailer)?;
                if tn == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            break;
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        out.extend_from_slice(&buf);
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

fn compute_growth_pct(start: Option<u64>, end: Option<u64>) -> Option<f64> {
    let (Some(s), Some(e)) = (start, end) else {
        return None;
    };
    if s == 0 {
        return None;
    }
    Some(((e as f64 - s as f64) / s as f64) * 100.0)
}

fn signed_u64_delta(end: u64, start: u64) -> i64 {
    let diff = i128::from(end) - i128::from(start);
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

fn sanitize_filename_token(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    if out.is_empty() {
        "unknown".to_string()
    } else {
        out
    }
}

fn truncate_preview(raw: &str, max_chars: usize) -> String {
    if raw.chars().count() <= max_chars {
        return raw.to_string();
    }
    let prefix: String = raw.chars().take(max_chars).collect();
    format!("{prefix}...")
}

fn read_log_tail(path: &Path, max_bytes: usize) -> String {
    let Ok(bytes) = fs::read(path) else {
        return "<unavailable>".to_string();
    };
    let slice = if bytes.len() > max_bytes {
        &bytes[bytes.len() - max_bytes..]
    } else {
        &bytes[..]
    };
    String::from_utf8_lossy(slice).into_owned()
}

fn format_opt_bytes(val: Option<u64>) -> String {
    let Some(b) = val else {
        return "-".to_string();
    };
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let bf = b as f64;
    if bf >= GIB {
        format!("{:.2} GiB", bf / GIB)
    } else if bf >= MIB {
        format!("{:.1} MiB", bf / MIB)
    } else {
        format!("{b} B")
    }
}

fn format_opt_f64(val: Option<f64>) -> String {
    val.map_or_else(|| "-".to_string(), |v| format!("{v:.2}"))
}

fn format_opt_pct(val: Option<f64>) -> String {
    val.map_or_else(|| "-".to_string(), |v| format!("{v:+.2}%"))
}

fn format_opt_ratio(val: Option<f64>) -> String {
    val.map_or_else(|| "-".to_string(), |v| format!("{v:.2}x"))
}

fn format_opt_i64(val: Option<i64>) -> String {
    val.map_or_else(|| "-".to_string(), |v| format!("{v:+}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bench_report(
        task: &str,
        mode: &str,
        decode_tok_s: f64,
        ttft_ms: f64,
        p95_ms: f64,
        vram: Option<u64>,
        rss: Option<u64>,
    ) -> BenchReportDto {
        BenchReportDto {
            model: "bench-target".to_string(),
            route: "http".to_string(),
            task: task.to_string(),
            mode: mode.to_string(),
            concurrency: 1,
            warmup: 1,
            runs: 3,
            qps: 1.5,
            avg_latency_ms: p95_ms * 0.9,
            p50_latency_ms: p95_ms * 0.85,
            p95_latency_ms: p95_ms,
            p99_latency_ms: p95_ms * 1.05,
            avg_ttft_ms: ttft_ms,
            p50_ttft_ms: ttft_ms,
            p95_ttft_ms: ttft_ms * 1.1,
            p99_ttft_ms: ttft_ms * 1.15,
            avg_tpot_ms: 12.0,
            p95_tpot_ms: 13.0,
            p99_tpot_ms: 14.0,
            avg_decode_tok_s: decode_tok_s,
            total_throughput_tok_s: decode_tok_s,
            avg_prefix_hit_ratio: 0.75,
            cached_tokens: 256,
            cancelled_count: 0,
            peak_vram_bytes: vram,
            peak_rss_bytes: rss,
            peak_open_fds: Some(42),
            physical_disk_read_bytes: Some(0),
            host_os: "macos".to_string(),
            host_arch: "aarch64".to_string(),
            samples: Vec::new(),
        }
    }

    fn sample_baseline() -> WaveP0Baseline {
        WaveP0Baseline {
            schema_version: BASELINE_SCHEMA_VERSION,
            generated_at_unix_secs: 1_700_000_000,
            git_commit: "abc1234".to_string(),
            prism_version: "0.1.0".to_string(),
            host_label: "macos-aarch64".to_string(),
            host_os: "macos".to_string(),
            host_arch: "aarch64".to_string(),
            profile: StressProfile::Quick,
            backend: "metal".to_string(),
            quantization: "auto".to_string(),
            max_tokens: 64,
            soak_secs: 30,
            model_path: Some("/models/qwen2.5-7b-q4_k_m.gguf".to_string()),
            l3_decode_floor: Some(DecodeFloorReport {
                backend: "metal".to_string(),
                device_name: "Apple M3 Max".to_string(),
                hardware_floor_gbps: 380.0,
                host_floor_gbps: 360.0,
                floor_gate_pct: 70.0,
                passing_count: 1,
                below_gate_count: 0,
                host_os: "macos".to_string(),
                host_arch: "aarch64".to_string(),
                entries: vec![KernelFloorEntryReport {
                    backend: "metal".to_string(),
                    op: "gemv".to_string(),
                    quant: "q4_k".to_string(),
                    rows: 4096,
                    cols: 4096,
                    bytes_moved_per_iter: 9_437_184,
                    measured_gbps: 300.0,
                    floor_gbps: 380.0,
                    efficiency_pct: 78.9,
                    below_floor_gate: false,
                    gap_gbps: 80.0,
                    avg_us: 31.4,
                }],
            }),
            l4_cold_start: Some(L4ColdStartReport {
                model_path: "/models/qwen2.5-7b-q4_k_m.gguf".to_string(),
                backend: "metal".to_string(),
                quantization: "auto".to_string(),
                ready_ms: 1250.5,
                cold_start_first_token_ms: 1410.2,
            }),
            scenarios: vec![
                NamedBenchScenario {
                    name: "l1_chat_single".to_string(),
                    layer: "L1".to_string(),
                    report: sample_bench_report(
                        "chat",
                        "single",
                        100.0,
                        40.0,
                        680.0,
                        Some(4_000_000_000),
                        Some(500_000_000),
                    ),
                },
                NamedBenchScenario {
                    name: "l2_concurrent_cancel".to_string(),
                    layer: "L2".to_string(),
                    report: sample_bench_report(
                        "chat",
                        "concurrent",
                        85.0,
                        65.0,
                        920.0,
                        Some(4_200_000_000),
                        Some(520_000_000),
                    ),
                },
                NamedBenchScenario {
                    name: "l4_prediction_match".to_string(),
                    layer: "L4".to_string(),
                    report: sample_bench_report(
                        "chat",
                        "single",
                        140.0,
                        35.0,
                        320.0,
                        Some(4_000_000_000),
                        Some(500_000_000),
                    ),
                },
                NamedBenchScenario {
                    name: "l4_prediction_miss".to_string(),
                    layer: "L4".to_string(),
                    report: sample_bench_report(
                        "chat",
                        "single",
                        95.0,
                        38.0,
                        510.0,
                        Some(4_000_000_000),
                        Some(500_000_000),
                    ),
                },
            ],
            l2_post_cancel_health: Some(L2PostCancelHealth {
                post_cancel_active_requests: 0,
                post_cancel_open_http_streams: 0,
                post_cancel_aborted_requests: 2,
                dispatchable: true,
            }),
            l2_soak: Some(L2SoakReport {
                duration_secs: 30,
                actual_elapsed_secs: 30.2,
                requests_total: 40,
                requests_failed: 0,
                start: ResourceSnapshot {
                    vram_used_bytes: Some(4_000_000_000),
                    process_rss_bytes: Some(500_000_000),
                    process_open_fds: Some(36),
                },
                end: ResourceSnapshot {
                    vram_used_bytes: Some(4_020_000_000),
                    process_rss_bytes: Some(505_000_000),
                    process_open_fds: Some(36),
                },
                rss_growth_pct: Some(1.0),
                vram_growth_pct: Some(0.5),
                fd_delta: Some(0),
            }),
            l4_predicted_outputs: Some(L4PredictedOutputsComparison {
                match_avg_latency_ms: 290.0,
                miss_avg_latency_ms: 460.0,
                latency_speedup_ratio: Some(460.0 / 290.0),
                match_decode_tok_s: 140.0,
                miss_decode_tok_s: 95.0,
                throughput_speedup_ratio: Some(140.0 / 95.0),
            }),
            l5_llama_cpp: Some(L5LlamaCppReport {
                llama_bench_bin: "/opt/homebrew/bin/llama-bench".to_string(),
                gguf_path: "/models/qwen2.5-7b-q4_k_m.gguf".to_string(),
                build_commit: Some("deadbeef".to_string()),
                build_number: Some(4500),
                model_type: Some("qwen2 7B Q4_K - Medium".to_string()),
                model_size: Some(4_683_073_024),
                model_n_params: Some(7_615_616_512),
                backends: Some("Metal".to_string()),
                gpu_info: Some("Apple M3 Max".to_string()),
                cpu_info: Some("Apple M3 Max".to_string()),
                pp128_tok_s: Some(1820.5),
                pp512_tok_s: Some(2110.3),
                tg_n_gen: Some(64),
                tg_tok_s: Some(92.4),
                prompt_runs: Vec::new(),
                gen_runs: Vec::new(),
                prism_decode_tok_s: Some(100.0),
                prism_vs_llama_decode_ratio: Some(100.0 / 92.4),
            }),
        }
    }

    #[test]
    fn compare_baselines_passes_within_threshold() -> Result<(), String> {
        let base = sample_baseline();
        let mut head = sample_baseline();
        // -3% throughput drop and +2% TTFT increase stay within 5% threshold.
        head.scenarios[0].report.avg_decode_tok_s = 97.0;
        head.scenarios[0].report.avg_ttft_ms = 40.8;
        if let Some(ref mut l3) = head.l3_decode_floor {
            l3.entries[0].measured_gbps = 291.0; // -3%
        }

        let report = compare_baselines(&base, &head, 5.0)?;
        assert!(report.regressions.is_empty());
        assert!(!report.rows.is_empty());
        Ok(())
    }

    #[test]
    fn compare_baselines_fails_on_8pct_throughput_drop() {
        let base = sample_baseline();
        let mut head = sample_baseline();
        // 8% throughput regression (100.0 -> 92.0) exceeds 5% threshold.
        head.scenarios[0].report.avg_decode_tok_s = 92.0;

        let err = match compare_baselines(&base, &head, 5.0) {
            Ok(_) => panic!("expected regression error for 8% throughput drop"),
            Err(e) => e,
        };
        assert!(err.contains("baseline regression detected: 1 metric(s) exceeded threshold 5.00%"));
        assert!(err.contains("l1_chat_single.avg_decode_tok_s"));
        assert!(err.contains("-8.00%"));
    }

    #[test]
    fn compare_baselines_detects_l3_decode_floor_and_memory_regressions() {
        let base = sample_baseline();
        let mut head = sample_baseline();
        head.scenarios[0].report.peak_vram_bytes = Some(4_400_000_000); // +10%
        if let Some(ref mut l3) = head.l3_decode_floor {
            l3.entries[0].measured_gbps = 270.0; // -10%
        }

        let err = match compare_baselines(&base, &head, 5.0) {
            Ok(_) => panic!("expected regression error for L3 and VRAM regressions"),
            Err(e) => e,
        };
        assert!(err.contains("2 metric(s)"));
        assert!(err.contains("l1_chat_single.peak_vram_bytes"));
        assert!(err.contains("l3:metal/gemv/q4_k.measured_gbps"));
    }

    #[test]
    fn parse_llama_bench_json_extracts_pp_and_tg() -> Result<(), String> {
        let raw = r#"[
            {
                "build_commit": "f1a2b3c",
                "build_number": 5123,
                "cpu_info": "Apple M3 Max",
                "gpu_info": "Apple M3 Max",
                "backends": "Metal",
                "model_filename": "/tmp/qwen.gguf",
                "model_type": "qwen2 7B Q4_K - Medium",
                "model_size": 4683073024,
                "model_n_params": 7615616512,
                "n_prompt": 128,
                "n_gen": 0,
                "avg_ts": 1842.75,
                "stddev_ts": 12.4
            },
            {
                "build_commit": "f1a2b3c",
                "build_number": 5123,
                "n_prompt": 512,
                "n_gen": 0,
                "avg_ts": 2295.10,
                "stddev_ts": 18.2
            },
            {
                "build_commit": "f1a2b3c",
                "build_number": 5123,
                "n_prompt": 0,
                "n_gen": 64,
                "avg_ts": 94.62,
                "stddev_ts": 0.45
            }
        ]"#;

        let parsed = parse_llama_bench_json(raw, "/opt/homebrew/bin/llama-bench", "/tmp/qwen.gguf")?;
        assert_eq!(parsed.build_commit.as_deref(), Some("f1a2b3c"));
        assert_eq!(parsed.build_number, Some(5123));
        assert_eq!(parsed.backends.as_deref(), Some("Metal"));
        assert_eq!(parsed.pp128_tok_s, Some(1842.75));
        assert_eq!(parsed.pp512_tok_s, Some(2295.10));
        assert_eq!(parsed.tg_n_gen, Some(64));
        assert_eq!(parsed.tg_tok_s, Some(94.62));
        assert_eq!(parsed.prompt_runs.len(), 2);
        assert_eq!(parsed.gen_runs.len(), 1);
        Ok(())
    }

    #[test]
    fn resolve_gguf_for_llama_bench_skips_mmproj() -> Result<(), String> {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let mmproj = dir.path().join("mmproj-model-f16.gguf");
        let main_gguf = dir.path().join("qwen2.5-vl-7b-q4_k_m.gguf");
        fs::write(&mmproj, vec![0u8; 4096]).map_err(|e| e.to_string())?;
        fs::write(&main_gguf, vec![0u8; 1024]).map_err(|e| e.to_string())?;

        let selected = resolve_gguf_for_llama_bench(dir.path())?;
        assert_eq!(selected.as_deref(), Some(main_gguf.as_path()));

        // Direct mmproj file is also skipped.
        let skipped = resolve_gguf_for_llama_bench(&mmproj)?;
        assert_eq!(skipped, None);
        Ok(())
    }

    #[test]
    fn render_markdown_report_contains_all_l1_to_l5_sections() {
        let baseline = sample_baseline();
        let md = render_markdown_report(&baseline);

        assert!(md.contains("# Prism-Infer Wave P0 Stress-Bench Baseline"));
        assert!(md.contains("## L1 End-to-End Baseline"));
        assert!(md.contains("`l1_chat_single`"));
        assert!(md.contains("## L2 Concurrency, Chaos Cancellation & Soak Endurance"));
        assert!(md.contains("### L2 Post-Cancel Resource Hygiene (`/healthz/devices`)"));
        assert!(md.contains("### L2 Soak Stability"));
        assert!(md.contains("## L3 HAL Decode Floor"));
        assert!(md.contains("Apple M3 Max"));
        assert!(md.contains("## L4 Cold Start & Predicted Outputs"));
        assert!(md.contains("### L4 Cold-Start Mount Timing"));
        assert!(md.contains("`l4_prediction_match`"));
        assert!(md.contains("`l4_prediction_miss`"));
        assert!(md.contains("## L5 Same-Host Comparison vs `llama.cpp`"));
        assert!(md.contains("1820.50"));
        assert!(md.contains("92.40"));
    }
}
