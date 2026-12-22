//! Clap CLI argument definitions for `prism`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use prism_protocol::ApiKeyRole;
use prism_server::adapter::cli::DEFAULT_HTTP_TIMEOUT_SECS;
use prism_server::adapter::cli::bench::BenchArgs;
use prism_server::adapter::cli::doctor::DoctorArgs;
use prism_server::adapter::cli::local_models::{PsArgs, RmArgs};
use prism_server::adapter::cli::manage::{
    CheckConfigArgs, DumpOpenapiArgs, InfoArgs, LoadArgs, OptimizeLayoutArgs, PackArgs,
    UnloadArgs,
};
use prism_server::adapter::cli::pull_cli::PullArgs;
use prism_server::adapter::cli::retrieval::{EmbedArgs, RerankArgs};
use prism_server::adapter::cli::run::{ChatArgs, RunArgs};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub(crate) enum CliApiKeyRole {
    /// Full-access key authorized for both `/v1/*` inference and `/admin/v1/*` control routes.
    #[default]
    Admin,
    /// Inference-only key restricted to `/v1/*` inference endpoints.
    Inference,
}

impl From<CliApiKeyRole> for ApiKeyRole {
    fn from(value: CliApiKeyRole) -> Self {
        match value {
            CliApiKeyRole::Admin => Self::Admin,
            CliApiKeyRole::Inference => Self::Inference,
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "prism", version = env!("CARGO_PKG_VERSION"))]
pub(crate) struct Cli {
    /// Target daemon base URL (overrides `PRISM_HOST`; default `http://127.0.0.1:18100`).
    #[arg(long, global = true, alias = "remote", value_name = "URL")]
    pub(crate) host: Option<String>,
    /// Bearer API key for client requests (`PRISM_API_KEY`) or static auth key(s) for `prism serve` (repeatable).
    #[arg(long, global = true, value_name = "KEY")]
    pub(crate) api_key: Vec<String>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true, default_value_t = false)]
    pub(crate) json: bool,
    /// Disable monochrome ANSI escape styling (also honors `NO_COLOR`).
    #[arg(long, global = true, default_value_t = false)]
    pub(crate) no_color: bool,
    /// HTTP idle read timeout in seconds.
    #[arg(long, global = true, value_name = "SECS", default_value_t = DEFAULT_HTTP_TIMEOUT_SECS)]
    pub(crate) timeout: u64,
    /// Override HAL plugin directory (overrides `PRISM_HAL_DIR`).
    #[arg(long, global = true, value_name = "DIR")]
    pub(crate) hal_plugin_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Debug, Clone, Args)]
pub(crate) struct ServeArgs {
    /// Path to declarative `engine.toml` configuration file.
    #[arg(long)]
    pub(crate) config: Option<PathBuf>,
    /// Disable auto-detection of `./engine.toml` in the current working directory.
    #[arg(long, default_value_t = false)]
    pub(crate) no_auto_config: bool,
    /// TCP listen address (overrides `[server].listen`; default `127.0.0.1:18100`).
    #[arg(long)]
    pub(crate) tcp: Option<String>,
    #[arg(long)]
    pub(crate) served_model_name: Option<String>,
    /// Hardware acceleration backend (`auto|metal|cuda|rocm|cann|vulkan|cpu`).
    #[arg(long)]
    pub(crate) backend: Option<String>,
    /// Maximum context length (0 = auto-fit up to native max_position_embeddings based on device memory).
    #[arg(long)]
    pub(crate) max_model_len: Option<u32>,
    /// Maximum concurrent in-flight requests (default `8`).
    #[arg(long)]
    pub(crate) max_concurrency: Option<usize>,
    #[arg(long)]
    pub(crate) model_dir: Option<PathBuf>,
    #[arg(long)]
    pub(crate) prism: Option<PathBuf>,
    /// Model task kind (`chat|chat_multimodal|embedding|rerank`; default `chat`).
    #[arg(long)]
    pub(crate) task: Option<String>,
    /// Quantization mode (`auto|float|w8a16|w8_hadamard_auto|fp8_native|w4_hadamard|nvfp4_native|gguf_native`).
    #[arg(long)]
    pub(crate) quantization: Option<String>,
    #[arg(long)]
    pub(crate) hal_plugin_dir: Option<PathBuf>,
    #[arg(long)]
    pub(crate) prism_cache_dir: Option<PathBuf>,
    #[arg(long)]
    pub(crate) prism_max_disk_gb: Option<u64>,
    /// Execution mode (`online` | `offline-batch`; default `online`).
    #[arg(long)]
    pub(crate) mode: Option<String>,
    /// Role assigned to static `--api-key` entries (`admin` or `inference`; default `admin`).
    #[arg(long, value_enum, default_value_t = CliApiKeyRole::Admin)]
    pub(crate) api_key_role: CliApiKeyRole,
    /// Additional CORS allowed origin (repeatable; merges into `[server].cors_allowed_origins`).
    #[arg(long = "cors-origin", value_name = "ORIGIN")]
    pub(crate) cors_origins: Vec<String>,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Run a single-shot prompt against a local artifact or running `prism` daemon.
    Run(RunArgs),
    /// Start an interactive zero-disk-history chat REPL (`"""` multiline, `/help`).
    Chat(ChatArgs),
    /// Inspect health, device topology, and concurrency status of a running `prism` daemon.
    Status,
    /// List loaded models on a running `prism` daemon (or local cache via `--local`).
    #[command(visible_alias = "models", visible_alias = "ls")]
    Ps(PsArgs),
    /// Safely remove a locally cached/downloaded model directory or file.
    Rm(RmArgs),
    /// Load or upsert a model onto a running `prism` daemon.
    Load(LoadArgs),
    /// Unload a model from a running `prism` daemon.
    Unload(UnloadArgs),
    /// Inspect model architecture, quantization, or compiled execution plan.
    Info(InfoArgs),
    /// Probe local hardware backends, config, disk space, and port availability.
    Doctor(DoctorArgs),
    /// Benchmark TTFT, TPOT, QPS, latency, Anthropic `/v1/messages`, or L3 decode-floor bandwidth.
    Bench(BenchArgs),
    /// Generate dense embeddings via a local artifact or running `prism` daemon.
    Embed(EmbedArgs),
    /// Score and rank documents against a query via a local artifact or running `prism` daemon.
    Rerank(RerankArgs),
    /// Start the `prism` HTTP serving daemon (standalone `engine.toml` or CLI flags).
    Serve(ServeArgs),
    /// Stream-pack a HuggingFace / Safetensors checkpoint directory into a 16KB-aligned `.prism` container.
    Pack(PackArgs),
    /// Reorder `.prism v3` MoE expert blobs by `expert_heat.bin` for sequential NVMe prefetching.
    #[command(name = "optimize-layout")]
    OptimizeLayout(OptimizeLayoutArgs),
    /// Pull and verify model artifacts or repositories from HuggingFace, HF-Mirror, ModelScope, or offline bundle.
    Pull(PullArgs),
    /// Strictly validate `engine.toml` and emit a secret-free diagnostic report or JSON Schema.
    #[command(name = "check-config")]
    CheckConfig(CheckConfigArgs),
    /// Export OpenAPI 3.1 JSON specification for SDK generation.
    #[command(name = "dump-openapi")]
    DumpOpenapi(DumpOpenapiArgs),
}
