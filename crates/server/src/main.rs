#![forbid(unsafe_code)]
//! `prism` standalone heterogeneous inference CLI & HTTP daemon binary.
//!
//! Supports direct local model execution (`prism run ./model.gguf`), interactive REPL
//! (`prism chat`), HTTP daemon control (`status`/`ps`/`load`/`unload`/`info`/`bench`/`embed`/`rerank`),
//! and declarative `engine.toml` serving (`serve`/`check-config`).

#[path = "main/listener.rs"]
mod listener;

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use prism_engine::runtime::pool::ModelPool;
use prism_hal::HalDevice;
use prism_protocol::{PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION, WorkerIsolation};
use prism_server::adapter::cli::bench::{BenchArgs, execute_bench};
use prism_server::adapter::cli::doctor::{DoctorArgs, execute_doctor};
use prism_server::adapter::cli::manage::{
    CheckConfigArgs, DumpOpenapiArgs, InfoArgs, LoadArgs, OptimizeLayoutArgs, PackArgs, PullArgs,
    UnloadArgs, execute_check_config, execute_dump_openapi, execute_info, execute_load,
    execute_optimize_layout, execute_pack, execute_ps, execute_pull, execute_status,
    execute_unload,
};
use prism_server::adapter::cli::repl::execute_chat;
use prism_server::adapter::cli::retrieval::{EmbedArgs, RerankArgs, execute_embed, execute_rerank};
use prism_server::adapter::cli::run::{ChatArgs, RunArgs, execute_run};
use prism_server::adapter::cli::{CliContext, CliError, DEFAULT_HTTP_TIMEOUT_SECS};
use prism_server::adapter::http::security::is_non_loopback_listen_addr;
use prism_server::adapter::http::{AppState, build_router};
use prism_server::app::config::resolve_serve_plan;
use prism_server::domain::ServeCliArgs;
use prism_server::infra::config::{
    SUBPROCESS_SHM_ADVISORY, inject_env_admin_api_keys, load_engine_toml_file,
};
use prism_server::infra::enterprise::EnterpriseRuntime;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(name = "prism", version = env!("CARGO_PKG_VERSION"))]
struct Cli {
    /// Target daemon base URL (overrides `PRISM_HOST`; default `http://127.0.0.1:18100`).
    #[arg(long, global = true, alias = "remote", value_name = "URL")]
    host: Option<String>,
    /// Bearer API key for HTTP requests (overrides `PRISM_API_KEY`).
    #[arg(long, global = true, value_name = "KEY")]
    api_key: Option<String>,
    /// Emit machine-readable JSON output.
    #[arg(long, global = true, default_value_t = false)]
    json: bool,
    /// Disable monochrome ANSI escape styling (also honors `NO_COLOR`).
    #[arg(long, global = true, default_value_t = false)]
    no_color: bool,
    /// HTTP idle read timeout in seconds.
    #[arg(long, global = true, value_name = "SECS", default_value_t = DEFAULT_HTTP_TIMEOUT_SECS)]
    timeout: u64,
    /// Override HAL plugin directory (overrides `PRISM_HAL_DIR`).
    #[arg(long, global = true, value_name = "DIR")]
    hal_plugin_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Args)]
struct ServeArgs {
    /// Path to declarative `engine.toml` configuration file.
    #[arg(long)]
    config: Option<PathBuf>,
    /// TCP listen address (overrides `[server].listen`; default `127.0.0.1:18100`).
    #[arg(long)]
    tcp: Option<String>,
    #[arg(long)]
    served_model_name: Option<String>,
    /// Hardware acceleration backend (`auto|metal|cuda|rocm|cann|vulkan|cpu`).
    #[arg(long)]
    backend: Option<String>,
    /// Maximum context length (0 = auto-fit up to native max_position_embeddings based on device memory).
    #[arg(long)]
    max_model_len: Option<u32>,
    /// Maximum concurrent in-flight requests (default `8`).
    #[arg(long)]
    max_concurrency: Option<usize>,
    #[arg(long)]
    model_dir: Option<PathBuf>,
    #[arg(long)]
    prism: Option<PathBuf>,
    /// Model task kind (`chat|chat_multimodal|embedding|rerank`; default `chat`).
    #[arg(long)]
    task: Option<String>,
    /// Quantization mode (`auto|float|w8a16|w8_hadamard_auto|fp8_native|w4_hadamard|nvfp4_native|gguf_native`).
    #[arg(long)]
    quantization: Option<String>,
    #[arg(long)]
    hal_plugin_dir: Option<PathBuf>,
    #[arg(long)]
    prism_cache_dir: Option<PathBuf>,
    #[arg(long)]
    prism_max_disk_gb: Option<u64>,
    /// Execution mode (`online` | `offline-batch`; default `online`).
    #[arg(long)]
    mode: Option<String>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a single-shot prompt against a local artifact or running `prism` daemon.
    Run(RunArgs),
    /// Start an interactive zero-disk-history chat REPL (`"""` multiline, `/help`).
    Chat(ChatArgs),
    /// Inspect health, device topology, and concurrency status of a running `prism` daemon.
    Status,
    /// List loaded models on a running `prism` daemon.
    #[command(visible_alias = "models", visible_alias = "ls")]
    Ps,
    /// Load or upsert a model onto a running `prism` daemon.
    Load(LoadArgs),
    /// Unload a model from a running `prism` daemon.
    Unload(UnloadArgs),
    /// Inspect model architecture, quantization, or compiled execution plan.
    Info(InfoArgs),
    /// Probe local hardware backends, driver/plugin availability, and CPU SIMD ISA.
    Doctor(DoctorArgs),
    /// Benchmark TTFT, TPOT, and decode throughput against a local artifact or daemon.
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
    /// Pull and SHA-256 verify model artifacts from ModelScope, HF-Mirror, HuggingFace, or offline bundle.
    Pull(PullArgs),
    /// Strictly validate `engine.toml` and emit a secret-free diagnostic report or JSON Schema.
    #[command(name = "check-config")]
    CheckConfig(CheckConfigArgs),
    /// Export OpenAPI 3.1 JSON specification for SDK generation.
    #[command(name = "dump-openapi")]
    DumpOpenapi(DumpOpenapiArgs),
}

#[derive(Serialize)]
struct CliErrorJson<'a> {
    error: &'a str,
    exit_code: u8,
}

/// Reads an environment variable during CLI bootstrap only (never inside library business modules).
fn read_non_empty_env(var_name: &str) -> Option<String> {
    let key = var_name.trim();
    if key.is_empty() {
        return None;
    }
    std::env::vars_os().find_map(|(k, v)| {
        (k == key)
            .then(|| v.to_string_lossy().into_owned())
            .filter(|s| !s.trim().is_empty())
    })
}

fn current_exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

fn build_cli_context(cli: &Cli) -> CliContext {
    let env_host = read_non_empty_env("PRISM_HOST");
    let explicit_host = cli.host.is_some() || env_host.is_some();
    let raw_host = cli
        .host
        .clone()
        .or(env_host)
        .unwrap_or_else(CliContext::default_host);
    let host = CliContext::normalize_host(&raw_host);
    let api_key = cli
        .api_key
        .clone()
        .or_else(|| read_non_empty_env("PRISM_API_KEY"));
    let no_color_env = read_non_empty_env("NO_COLOR").is_some();
    let use_ansi = !cli.no_color && !no_color_env && std::io::stdout().is_terminal();

    CliContext {
        host,
        explicit_host,
        api_key,
        json: cli.json,
        use_ansi,
        timeout_secs: cli.timeout,
        hal_plugin_dir: cli.hal_plugin_dir.clone(),
        exe_dir: current_exe_dir(),
        env_hal_dir: read_non_empty_env("PRISM_HAL_DIR").map(PathBuf::from),
        hf_token: read_non_empty_env("HF_TOKEN"),
        modelscope_token: read_non_empty_env("MODELSCOPE_API_TOKEN"),
    }
}

fn default_log_level(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Serve(_)
        | Commands::Pack(_)
        | Commands::OptimizeLayout(_)
        | Commands::Pull(_)
        | Commands::CheckConfig(_)
        | Commands::DumpOpenapi(_) => "info",
        _ => "warn",
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(err) => err.exit(),
    };

    let default_level = default_log_level(&cli.command);
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_level)),
        )
        .init();

    let ctx = build_cli_context(&cli);
    let outcome = dispatch(cli.command, &ctx).await;
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            if ctx.json {
                if let Ok(rendered) = serde_json::to_string_pretty(&CliErrorJson {
                    error: &err.message,
                    exit_code: err.code.code(),
                }) {
                    eprintln!("{rendered}");
                } else {
                    eprintln!("{}", err.message);
                }
            } else {
                eprintln!("{} {}", ctx.style().error_prefix(), err.message);
            }
            err.code.as_exit_code()
        }
    }
}

async fn dispatch(command: Commands, ctx: &CliContext) -> Result<(), CliError> {
    match command {
        Commands::Run(args) => execute_run(ctx, args).await,
        Commands::Chat(args) => execute_chat(ctx, args).await,
        Commands::Status => execute_status(ctx).await,
        Commands::Ps => execute_ps(ctx).await,
        Commands::Load(args) => execute_load(ctx, args).await,
        Commands::Unload(args) => execute_unload(ctx, args).await,
        Commands::Info(args) => execute_info(ctx, args).await,
        Commands::Doctor(args) => execute_doctor(ctx, args),
        Commands::Bench(args) => execute_bench(ctx, args).await,
        Commands::Embed(args) => execute_embed(ctx, args).await,
        Commands::Rerank(args) => execute_rerank(ctx, args).await,
        Commands::Serve(args) => execute_serve(ctx, args).await,
        Commands::Pack(args) => execute_pack(ctx, args),
        Commands::OptimizeLayout(args) => execute_optimize_layout(args),
        Commands::Pull(args) => execute_pull(ctx, args).await,
        Commands::CheckConfig(args) => execute_check_config(args),
        Commands::DumpOpenapi(args) => execute_dump_openapi(args),
    }
}

async fn execute_serve(ctx: &CliContext, args: ServeArgs) -> Result<(), CliError> {
    let parsed_cfg = args.config.as_deref().map(load_engine_toml_file).transpose()?;
    let plan = resolve_serve_plan(
        ServeCliArgs {
            tcp: args.tcp,
            served_model_name: args.served_model_name,
            backend: args.backend,
            max_model_len: args.max_model_len,
            max_concurrency: args.max_concurrency,
            model_dir: args.model_dir,
            prism: args.prism,
            task: args.task,
            quantization: args.quantization,
            hal_plugin_dir: args.hal_plugin_dir.or_else(|| ctx.hal_plugin_dir.clone()),
            prism_cache_dir: args.prism_cache_dir,
            prism_max_disk_gb: args.prism_max_disk_gb,
            mode: args.mode,
        },
        parsed_cfg,
        ctx.exe_dir.as_deref(),
        ctx.env_hal_dir.as_deref(),
    )?;

    let local_probe = Arc::new(prism_hal::probe_local_hardware_availability(
        plan.hal_plugin_dir.as_deref(),
    ));
    tracing::info!(
        selected_backend = ?local_probe.selected_backend,
        selected_id = %local_probe.selected_id,
        cpu_simd_arch = %local_probe.cpu_simd_arch,
        summary = %local_probe.format_compact_summary(),
        "probed local backend availability summary"
    );

    let device = HalDevice::initialize(plan.hardware.accel_backend, plan.hal_plugin_dir.as_deref())?;
    let info = device.info().clone();
    tracing::info!(
        engine_version = PRISM_ENGINE_VERSION,
        format_version = PRISM_FORMAT_VERSION,
        run_mode = plan.run_mode.as_str(),
        backend = ?info.backend,
        device_name = %info.device_name,
        arch_tag = %info.arch_tag,
        total_memory_bytes = info.total_memory_bytes,
        available_memory_bytes = info.available_memory_bytes,
        is_unified_memory = info.is_unified_memory,
        supports_hw_fp8 = info.supports_hw_fp8,
        supports_hw_nvfp4 = info.supports_hw_nvfp4,
        supports_w4_kernel = info.supports_w4_kernel,
        supports_metal4_tensor_ops = info.supports_metal4_tensor_ops,
        supports_graph_capture = info.supports_graph_capture,
        hal_plugin_dir = ?plan.hal_plugin_dir,
        "probed active HAL device capabilities"
    );

    if plan.hardware.worker_isolation == WorkerIsolation::SubprocessShm {
        tracing::warn!(
            worker_isolation = ?plan.hardware.worker_isolation,
            "{SUBPROCESS_SHM_ADVISORY}"
        );
    }

    let pool = Arc::new(ModelPool::with_run_mode(device, plan.hardware, plan.run_mode));
    for (spec, prism_override) in plan.models {
        let state = pool.load_model(spec, prism_override.as_deref());
        tracing::info!(
            model_id = %state.model_id,
            status = ?state.runtime_status,
            tier = ?state.placement_tier,
            est_tpot_ms = state.est_tpot_ms,
            msg = %state.message,
            "initial model load finished"
        );
    }

    let mut enterprise_cfg = plan.enterprise;
    let env_admin_key = read_non_empty_env("PRISM_ADMIN_API_KEY");
    let env_admin_key_sha256 = read_non_empty_env("PRISM_ADMIN_API_KEY_SHA256");
    let injected_prefixes = inject_env_admin_api_keys(
        &mut enterprise_cfg,
        env_admin_key.as_deref(),
        env_admin_key_sha256.as_deref(),
    )?;
    drop(env_admin_key);
    drop(env_admin_key_sha256);
    for prefix in &injected_prefixes {
        tracing::info!(
            role = "admin",
            scope = "env-admin",
            key_sha256_prefix = %prefix,
            "injected admin API key from environment"
        );
    }
    let spillover_api_key = read_non_empty_env(&enterprise_cfg.spillover.api_key_env);
    let enterprise_runtime =
        EnterpriseRuntime::new(enterprise_cfg, spillover_api_key, plan.max_concurrency);

    let uds_trimmed = plan.server.uds_path.trim();
    #[cfg(not(unix))]
    if !uds_trimmed.is_empty() {
        return Err(prism_server::domain::ServerError::Config(
            "server.uds_path is only supported on Unix platforms; configure server.listen instead"
                .to_owned(),
        )
        .into());
    }
    #[cfg(unix)]
    let (uds_listener, _uds_guard) = if uds_trimmed.is_empty() {
        (None, None)
    } else {
        let (listener, guard) = listener::bind_unix_listener(Path::new(uds_trimmed))?;
        (Some(listener), Some(guard))
    };

    let listener = tokio::net::TcpListener::bind(&plan.server.listen).await?;
    let is_non_loopback_listener = listener.local_addr().map_or_else(
        |_| is_non_loopback_listen_addr(&plan.server.listen),
        |addr| !addr.ip().is_loopback(),
    );
    let app_state = AppState::with_enterprise(
        pool,
        plan.max_concurrency,
        plan.server.max_waiting_requests,
        plan.server.queue_timeout_ms,
        enterprise_runtime,
    )
    .with_server_security(plan.server.cors_allowed_origins.clone(), is_non_loopback_listener)
    .with_body_limits(
        plan.server.max_body_bytes,
        plan.server.max_file_upload_bytes,
    )
    .with_local_hardware_probe(Arc::clone(&local_probe));

    let drain_timeout_secs = plan.server.drain_timeout_secs;
    let sup_state = app_state.clone();
    let sup_handle = tokio::spawn(async move {
        let mut idle = tokio::time::interval(std::time::Duration::from_secs(1));
        idle.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(5));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            tokio::select! {
                _ = idle.tick() => {
                    sup_state.pool.unload_idle_at(std::time::Instant::now());
                    continue;
                }
                _ = ticker.tick() => {}
            }
            sup_state.health_guard.refresh(sup_state.pool.device(), false);
            let _healed = sup_state.shm_supervisor.check_and_heal();
            let _yield_decision = sup_state.pool.poll_memory_pressure_and_yield();
            let budget = sup_state
                .pool
                .granule_pool()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .stats();
            if budget.max_total_granules > 0 {
                sup_state.dispatcher.evaluate_pool_pressure(
                    &budget,
                    sup_state.pool.arbitrator().available_pinned_bytes(),
                );
            }
        }
    });

    let router = build_router(app_state);
    #[cfg(unix)]
    tracing::info!(
        listen = %plan.server.listen,
        uds_path = if uds_trimmed.is_empty() { None } else { Some(uds_trimmed) },
        is_non_loopback_listener,
        drain_timeout_secs,
        "prism listening"
    );
    #[cfg(not(unix))]
    tracing::info!(
        listen = %plan.server.listen,
        is_non_loopback_listener,
        drain_timeout_secs,
        "prism listening"
    );
    #[cfg(unix)]
    let serve_res = listener::serve_with_graceful_drain(
        listener,
        uds_listener,
        router,
        drain_timeout_secs,
        listener::shutdown_signal(),
    )
    .await;
    #[cfg(not(unix))]
    let serve_res = listener::serve_with_graceful_drain(
        listener,
        router,
        drain_timeout_secs,
        listener::shutdown_signal(),
    )
    .await;
    sup_handle.abort();
    serve_res
}

#[cfg(test)]
mod tests {
    use prism_protocol::{QuantizationMode, RunMode};
    use prism_server::app::config::{parse_quantization, parse_run_mode};

    use super::*;

    #[test]
    fn cli_parses_all_subcommands_aliases_and_global_flags()
    -> Result<(), Box<dyn std::error::Error>> {
        let serve = Cli::try_parse_from([
            "prism",
            "serve",
            "--mode",
            "offline-batch",
            "--backend",
            "cpu",
        ])?;
        assert!(matches!(serve.command, Commands::Serve(ref s) if s.mode.as_deref() == Some("offline-batch")));
        assert_eq!(parse_run_mode("online")?, RunMode::OnlineServe);
        assert_eq!(parse_run_mode("offline-batch")?, RunMode::OfflineBatch);
        assert_eq!(parse_quantization("gguf_native")?, QuantizationMode::GgufNative);
        assert_eq!(parse_quantization("gguf")?, QuantizationMode::GgufNative);

        assert!(
            Cli::try_parse_from([
                "prism",
                "repack-v3",
                "--model-dir",
                "/tmp/gguf",
                "--output",
                "/tmp/out.prism",
            ])
            .is_err(),
            "repack-v3 subcommand must be removed"
        );

        let run = Cli::try_parse_from([
            "prism", "--host", "http://127.0.0.1:18100", "--json", "--no-color", "--timeout", "45",
            "run", "qwen3-8b", "hello", "world", "--think",
        ])?;
        assert!(run.json && run.no_color && run.timeout == 45);
        assert!(matches!(run.command, Commands::Run(_)));

        let chat = Cli::try_parse_from(["prism", "--remote", "10.0.0.2:18100", "chat", "qwen3"])?;
        assert_eq!(chat.host.as_deref(), Some("10.0.0.2:18100"));
        assert!(matches!(chat.command, Commands::Chat(_)));

        for sub in [["prism", "status"], ["prism", "ps"], ["prism", "models"], ["prism", "ls"]] {
            assert!(Cli::try_parse_from(sub).is_ok());
        }
        assert!(Cli::try_parse_from(["prism", "load", "m1", "--path", "/tmp/m"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "unload", "m1"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "info", "m1"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "bench", "m1", "--runs", "2"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "embed", "m1", "hi"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "rerank", "m1", "--query", "q", "d1"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "optimize-layout", "--prism", "a", "--heat", "b", "--output", "c"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "pull", "--source", "modelscope", "--repo", "Qwen/Qwen3-8B", "--file", "m.prism", "--out", "/tmp/m"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "check-config", "--config", "config/engine.example.toml"]).is_ok());
        assert!(Cli::try_parse_from(["prism", "dump-openapi", "--out", "target/openapi.json"]).is_ok());
        Ok(())
    }
}
