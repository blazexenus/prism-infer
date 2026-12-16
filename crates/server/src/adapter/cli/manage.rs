//! Control-plane & lifecycle CLI subcommands (`status`, `ps`, `load`, `unload`, `info`, `pack`, `optimize-layout`, `pull`, `check-config`, `dump-openapi`).

use std::path::{Path, PathBuf};

use clap::Args;
use prism_engine::loader::prism_pack::{
    PrismReader, optimize_prism_v3_layout, pack_model_dir_to_prism,
};
use prism_engine::loader::pull::{PullRequest, parse_pull_source, pull_model_file_with_auth};
use prism_engine::placement::config::ModelArchConfig;
use prism_hal::{HalDevice, PRISM_HAL_ABI_VERSION, cpu_simd_arch_tag};
use prism_protocol::{
    AccelBackend, DEFAULT_HAL_PLUGIN_DIR, ModelPullSource, PRISM_ENGINE_VERSION,
    PRISM_FORMAT_VERSION, ReconcileModelState, ReconcileModelTarget, ResidencyMode,
};
use serde::Serialize;

use crate::app::config::{
    build_cli_model_spec, parse_backend, parse_quantization, parse_task, resolve_hal_plugin_dir,
};
use crate::domain::DevicesHealthzResponse;
use crate::infra::config::{check_config_file, generate_config_json_schema};

use super::client_dto::{HealthzClientDto, TopologyClientDto};
use super::format::{format_bytes, print_json, render_table};
use super::{CliContext, CliError, ResolvedTarget};

#[derive(Debug, Clone, Args)]
pub struct LoadArgs {
    /// Model identifier (or local model directory/file path when `--path` is omitted).
    pub model: String,
    /// Model directory or `.prism`/`.gguf` file path on the target daemon host.
    #[arg(long)]
    pub path: Option<PathBuf>,
    /// Model task kind (`chat|chat_multimodal|embedding|rerank`).
    #[arg(long, default_value = "chat")]
    pub task: String,
    /// Quantization mode (`auto|float|w8a16|w8_hadamard_auto|fp8_native|w4_hadamard|nvfp4_native|gguf_native`).
    #[arg(long, default_value = "auto")]
    pub quantization: String,
    /// Residency mode (`always|on_demand`).
    #[arg(long, default_value = "always")]
    pub residency: String,
    /// Maximum context length (`0` = auto-fit).
    #[arg(long, default_value_t = 0)]
    pub max_model_len: u32,
}

#[derive(Debug, Clone, Args)]
pub struct UnloadArgs {
    /// Loaded model identifier to unload.
    pub model_id: String,
}

#[derive(Debug, Clone, Args)]
pub struct InfoArgs {
    /// Optional model ID on daemon or local `.gguf` / `.prism` / Safetensors path (omit to probe host HAL hardware).
    pub target: Option<String>,
}

#[derive(Debug, Clone, Args)]
pub struct PackArgs {
    #[arg(long)]
    pub model_dir: PathBuf,
    #[arg(long, alias = "out")]
    pub output: PathBuf,
    #[arg(long, default_value = "w8_hadamard_auto")]
    pub quantization: String,
    #[arg(long, default_value = "auto")]
    pub backend: String,
    #[arg(long)]
    pub hal_plugin_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct OptimizeLayoutArgs {
    #[arg(long)]
    pub prism: PathBuf,
    #[arg(long)]
    pub heat: PathBuf,
    #[arg(long, alias = "out")]
    pub output: PathBuf,
}

#[derive(Debug, Clone, Args)]
pub struct PullArgs {
    #[arg(long)]
    pub source: String,
    #[arg(long)]
    pub repo: String,
    #[arg(long)]
    pub file: String,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub sha256: Option<String>,
    #[arg(long)]
    pub revision: Option<String>,
}

#[derive(Debug, Clone, Args)]
pub struct CheckConfigArgs {
    /// Path to declarative `engine.toml` configuration file.
    #[arg(long, required_unless_present = "schema")]
    pub config: Option<PathBuf>,
    /// Print the JSON Schema for `EngineConfigDoc` instead of validating a config file.
    #[arg(long, default_value_t = false)]
    pub schema: bool,
}

#[derive(Debug, Clone, Args)]
pub struct DumpOpenapiArgs {
    /// Optional output file path (prints to stdout when omitted).
    #[arg(long)]
    pub out: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct StatusReportJson {
    host: String,
    http_status: u16,
    healthz: HealthzClientDto,
    devices: DevicesHealthzResponse,
    #[serde(skip_serializing_if = "Option::is_none")]
    topology: Option<TopologyClientDto>,
}

#[derive(Debug, Serialize)]
struct LocalModelInfoJson {
    route: &'static str,
    model_id: String,
    path: String,
    model_type: String,
    architectures: Vec<String>,
    num_hidden_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    num_experts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact_meta: Option<prism_protocol::PrismArtifactMetaJson>,
}

#[derive(Debug, Serialize)]
struct RemoteModelInfoJson {
    route: &'static str,
    host: String,
    model_id: String,
    state: ReconcileModelState,
    #[serde(skip_serializing_if = "Option::is_none")]
    active_backend: Option<prism_protocol::AccelBackend>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant_scheme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weight_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact_meta: Option<prism_protocol::PrismArtifactMetaJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exec_plan: Option<super::client_dto::ExecPlanClientSummary>,
}

pub async fn execute_status(ctx: &CliContext) -> Result<(), CliError> {
    let client = ctx.http_client()?;
    let (code, healthz) = client.healthz().await?;
    let (_, devices) = client.healthz_devices().await?;
    let topology = client.topology().await.ok();

    if ctx.json {
        return print_json(&StatusReportJson {
            host: client.base_url().to_owned(),
            http_status: code,
            healthz,
            devices,
            topology,
        });
    }

    let style = ctx.style();
    println!(
        "{}  {}  {} (v{}, format v{})",
        style.bold("prism"),
        style.dispatchable_badge(devices.dispatchable),
        style.dim(client.base_url()),
        healthz.engine_version,
        healthz.format_version
    );
    println!(
        "Device: {} ({:?}, {}) · Concurrency: {}/{} active, {} queued · Models: {}",
        style.bold(&healthz.device_name),
        healthz.backend,
        healthz.arch_tag,
        devices.concurrency.active_requests,
        devices.concurrency.max_concurrency,
        devices.concurrency.queued_requests,
        healthz.models.len()
    );
    if !devices.devices.is_empty() {
        let rows: Vec<Vec<String>> = devices
            .devices
            .iter()
            .map(|d| {
                vec![
                    d.device_id.to_string(),
                    format!("{:?}", d.status),
                    format!("{:.1} C", d.temp_celsius),
                    format!("{} / {}", format_bytes(d.vram_used_bytes), format_bytes(d.vram_total_bytes)),
                ]
            })
            .collect();
        print!(
            "{}",
            render_table(&["DEV", "STATUS", "TEMP", "MEMORY"], &rows, &[true, false, true, true], style)
        );
    }
    Ok(())
}

pub async fn execute_ps(ctx: &CliContext) -> Result<(), CliError> {
    let client = ctx.http_client()?;
    let list = client.list_models().await?;
    if ctx.json {
        return print_json(&list);
    }

    let style = ctx.style();
    if list.data.is_empty() {
        println!("{}", style.dim("no models loaded"));
        return Ok(());
    }
    let rows: Vec<Vec<String>> = list
        .data
        .iter()
        .map(|m| {
            let fp = m.weight_fingerprint.as_deref().map_or("-", |s| if s.len() > 12 { &s[..12] } else { s });
            vec![
                style.bold(&m.id),
                style.status_badge(m.runtime_status),
                m.placement_tier.as_str().to_owned(),
                m.active_backend.as_str().to_owned(),
                m.quant_scheme.clone().unwrap_or_else(|| "-".to_owned()),
                style.dim(fp),
            ]
        })
        .collect();
    print!(
        "{}",
        render_table(
            &["MODEL", "STATUS", "TIER", "BACKEND", "QUANT", "FINGERPRINT"],
            &rows,
            &[false; 6],
            style,
        )
    );
    Ok(())
}

pub async fn execute_load(ctx: &CliContext, args: LoadArgs) -> Result<(), CliError> {
    let (model_id, path) = match args.path {
        Some(p) => (args.model, p),
        None => {
            let candidate = PathBuf::from(&args.model);
            let derived = candidate
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("default")
                .to_owned();
            (derived, candidate)
        }
    };
    let task = parse_task(&args.task)?;
    let quant = parse_quantization(&args.quantization)?;
    let residency = parse_residency(&args.residency)?;
    let mut spec = build_cli_model_spec(&path, Some(model_id.clone()), task, quant, args.max_model_len);
    spec.residency = residency;

    let client = ctx.http_client()?;
    let state = client
        .load_model(&ReconcileModelTarget { model_id, spec })
        .await?;
    if ctx.json {
        return print_json(&state);
    }
    let style = ctx.style();
    println!(
        "{}  {}  tier={}  est_tpot={:.1} ms  {}",
        style.bold(&state.model_id),
        style.status_badge(state.runtime_status),
        state.placement_tier.as_str(),
        state.est_tpot_ms,
        style.dim(&state.message)
    );
    Ok(())
}

pub async fn execute_unload(ctx: &CliContext, args: UnloadArgs) -> Result<(), CliError> {
    let client = ctx.http_client()?;
    let resp = client.unload_model(&args.model_id).await?;
    if ctx.json {
        return print_json(&resp);
    }
    let style = ctx.style();
    println!("{} unloaded ({})", style.bold(&resp.model_id), resp.unloaded);
    Ok(())
}

fn is_prism_ext(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("prism"))
}

#[derive(Debug, Serialize)]
struct HostHardwareInfoJson {
    route: &'static str,
    engine_version: &'static str,
    format_version: u32,
    hal_abi_version: u32,
    backend: AccelBackend,
    device_name: String,
    arch_tag: String,
    cpu_simd_arch: &'static str,
    total_memory_bytes: u64,
    available_memory_bytes: u64,
    is_unified_memory: bool,
    supports_hw_fp8: bool,
    supports_hw_nvfp4: bool,
    supports_w4_kernel: bool,
    supports_metal4_tensor_ops: bool,
    supports_graph_capture: bool,
    hal_plugin_dir: Option<String>,
}

pub async fn execute_info(ctx: &CliContext, args: InfoArgs) -> Result<(), CliError> {
    let style = ctx.style();
    let Some(target) = args.target else {
        let effective_hal = resolve_hal_plugin_dir(
            ctx.hal_plugin_dir.as_deref(),
            None,
            ctx.exe_dir.as_deref(),
            ctx.env_hal_dir.as_deref(),
            Path::new(DEFAULT_HAL_PLUGIN_DIR),
            AccelBackend::Auto,
        );
        let device = HalDevice::initialize(AccelBackend::Auto, effective_hal.as_deref())?;
        let info = device.info();
        let cpu_simd = cpu_simd_arch_tag();
        if ctx.json {
            return print_json(&HostHardwareInfoJson {
                route: "host_hal",
                engine_version: PRISM_ENGINE_VERSION,
                format_version: PRISM_FORMAT_VERSION,
                hal_abi_version: PRISM_HAL_ABI_VERSION,
                backend: info.backend,
                device_name: info.device_name.clone(),
                arch_tag: info.arch_tag.clone(),
                cpu_simd_arch: cpu_simd,
                total_memory_bytes: info.total_memory_bytes,
                available_memory_bytes: info.available_memory_bytes,
                is_unified_memory: info.is_unified_memory,
                supports_hw_fp8: info.supports_hw_fp8,
                supports_hw_nvfp4: info.supports_hw_nvfp4,
                supports_w4_kernel: info.supports_w4_kernel,
                supports_metal4_tensor_ops: info.supports_metal4_tensor_ops,
                supports_graph_capture: info.supports_graph_capture,
                hal_plugin_dir: effective_hal.map(|p| p.display().to_string()),
            });
        }
        println!(
            "{} {}  {}",
            style.bold("prism"),
            PRISM_ENGINE_VERSION,
            style.dim(&format!("(format v{PRISM_FORMAT_VERSION} · HAL ABI {PRISM_HAL_ABI_VERSION})"))
        );
        println!(
            "  device: {}  backend={}  arch={}  cpu_simd={}",
            style.bold(&info.device_name),
            info.backend.as_str(),
            info.arch_tag,
            cpu_simd
        );
        println!(
            "  memory: {} available / {} total{}",
            format_bytes(info.available_memory_bytes),
            format_bytes(info.total_memory_bytes),
            if info.is_unified_memory { " (UMA)" } else { "" }
        );
        println!(
            "  caps: fp8={} nvfp4={} w4={} metal4_tensor_ops={} graph_capture={}",
            info.supports_hw_fp8,
            info.supports_hw_nvfp4,
            info.supports_w4_kernel,
            info.supports_metal4_tensor_ops,
            info.supports_graph_capture
        );
        return Ok(());
    };
    match ctx.resolve_target(&target) {
        ResolvedTarget::InProcess(local) => {
            let prism_path = local
                .prism_override
                .as_deref()
                .or_else(|| is_prism_ext(&local.model_path).then_some(local.model_path.as_path()));
            let artifact_meta = prism_path
                .and_then(|p| PrismReader::open(p).ok())
                .map(|r| r.metadata().clone());
            let arch_dir = if local.model_path.is_file() && is_prism_ext(&local.model_path) {
                local.model_path.parent().unwrap_or(&local.model_path)
            } else {
                &local.model_path
            };
            let arch = ModelArchConfig::from_model_dir(arch_dir)?;
            if ctx.json {
                return print_json(&LocalModelInfoJson {
                    route: "in_process",
                    model_id: local.model_id,
                    path: local.model_path.display().to_string(),
                    model_type: arch.model_type,
                    architectures: arch.architectures,
                    num_hidden_layers: arch.num_hidden_layers,
                    hidden_size: arch.hidden_size,
                    vocab_size: arch.vocab_size,
                    max_position_embeddings: arch.max_position_embeddings,
                    num_experts: arch.num_experts,
                    artifact_meta,
                });
            }
            println!("{} {}", style.bold(&local.model_id), style.dim("(local artifact)"));
            println!("  path: {}  type: {}", local.model_path.display(), arch.model_type);
            println!(
                "  layers={} hidden={} vocab={} max_ctx={} experts={}",
                arch.num_hidden_layers,
                arch.hidden_size,
                arch.vocab_size,
                arch.max_position_embeddings,
                arch.num_experts
            );
            if let Some(meta) = artifact_meta {
                println!(
                    "  prism v{} quant={} abi={} tensors={} arch={}",
                    meta.format_version,
                    meta.quant_scheme,
                    meta.hal_abi_version,
                    meta.tensor_count,
                    meta.hal_arch_tag
                );
            }
            Ok(())
        }
        ResolvedTarget::Http { model_id, .. } => {
            let client = ctx.http_client()?;
            let (_, healthz) = client.healthz().await?;
            let state = healthz
                .models
                .into_iter()
                .find(|m| m.model_id == model_id)
                .ok_or_else(|| CliError::runtime(format!("model '{model_id}' not found on daemon")))?;
            let list_item = client
                .list_models()
                .await
                .ok()
                .and_then(|l| l.data.into_iter().find(|m| m.id == model_id));
            let topo_art = client
                .topology()
                .await
                .ok()
                .and_then(|t| t.model_artifacts.into_iter().find(|a| a.model_id == model_id));

            let active_backend = list_item.as_ref().map(|m| m.active_backend);
            let quant_scheme = list_item.as_ref().and_then(|m| m.quant_scheme.clone());
            let weight_fingerprint = list_item.as_ref().and_then(|m| m.weight_fingerprint.clone());
            let artifact_meta = topo_art.as_ref().and_then(|a| a.artifact_meta.clone());
            let exec_plan = topo_art.and_then(|a| a.exec_plan);

            if ctx.json {
                return print_json(&RemoteModelInfoJson {
                    route: "http",
                    host: client.base_url().to_owned(),
                    model_id,
                    state,
                    active_backend,
                    quant_scheme,
                    weight_fingerprint,
                    artifact_meta,
                    exec_plan,
                });
            }
            println!(
                "{}  {}  tier={}  est_tpot={:.1} ms",
                style.bold(&state.model_id),
                style.status_badge(state.runtime_status),
                state.placement_tier.as_str(),
                state.est_tpot_ms
            );
            if let Some(b) = active_backend {
                println!(
                    "  backend={}  quant={}",
                    b.as_str(),
                    quant_scheme.as_deref().unwrap_or("-")
                );
            }
            if let Some(ep) = exec_plan {
                println!(
                    "  exec_plan: type={} layers={} ops={} crossover={} mtp={}",
                    ep.model_type, ep.num_layers, ep.op_count, ep.gemm_crossover, ep.has_native_mtp
                );
            }
            Ok(())
        }
    }
}

pub fn execute_pack(ctx: &CliContext, args: PackArgs) -> Result<(), CliError> {
    let accel = parse_backend(&args.backend)?;
    let effective_hal = resolve_hal_plugin_dir(
        args.hal_plugin_dir.as_deref().or(ctx.hal_plugin_dir.as_deref()),
        None,
        ctx.exe_dir.as_deref(),
        ctx.env_hal_dir.as_deref(),
        Path::new(DEFAULT_HAL_PLUGIN_DIR),
        accel,
    );
    let device = HalDevice::initialize(accel, effective_hal.as_deref())?;
    let quant = parse_quantization(&args.quantization)?;
    let meta = pack_model_dir_to_prism(&device, &args.model_dir, &args.output, quant)?;
    tracing::info!(
        output = %args.output.display(),
        engine_version = %meta.engine_version,
        format_version = meta.format_version,
        quant_scheme = %meta.quant_scheme,
        tensor_count = meta.tensor_count,
        "packed 16KB-aligned .prism artifact successfully"
    );
    print_json(&meta)
}

pub fn execute_optimize_layout(args: OptimizeLayoutArgs) -> Result<(), CliError> {
    let report = optimize_prism_v3_layout(&args.prism, &args.heat, &args.output)?;
    tracing::info!(
        output = %args.output.display(),
        format_version = report.format_version,
        layers_optimized = report.layers_optimized,
        experts_reordered = report.experts_reordered,
        "optimized .prism v3 expert layout by heat profile successfully"
    );
    print_json(&report)
}

pub async fn execute_pull(ctx: &CliContext, args: PullArgs) -> Result<(), CliError> {
    let parsed_source = parse_pull_source(&args.source)?;
    let auth_token = match parsed_source {
        ModelPullSource::ModelScope => ctx.modelscope_token.as_deref(),
        ModelPullSource::HfMirror | ModelPullSource::HuggingFace => ctx.hf_token.as_deref(),
        ModelPullSource::OfflineBundle => None,
    };
    let report = pull_model_file_with_auth(
        PullRequest {
            source: parsed_source,
            repo: args.repo,
            file: args.file,
            out_dir: args.out,
            sha256: args.sha256,
            revision: args.revision,
        },
        auth_token,
    )
    .await?;
    tracing::info!(
        source = report.source.as_str(),
        repo = %report.repo,
        file = %report.file,
        output_path = %report.output_path,
        bytes_written = report.bytes_written,
        verified = report.verified,
        "pulled model artifact successfully"
    );
    print_json(&report)
}

pub fn execute_check_config(args: CheckConfigArgs) -> Result<(), CliError> {
    if let Some(ref cfg_path) = args.config {
        let report = check_config_file(cfg_path)?;
        tracing::info!(
            config = %cfg_path.display(),
            listen = %report.listen,
            models = report.models.len(),
            api_keys = report.api_keys.len(),
            engine_version = PRISM_ENGINE_VERSION,
            format_version = PRISM_FORMAT_VERSION,
            "engine configuration validated successfully"
        );
        if !args.schema {
            print_json(&report)?;
        }
    }
    if args.schema {
        let json_schema = generate_config_json_schema()?;
        print_json(&json_schema)?;
    }
    Ok(())
}

pub fn execute_dump_openapi(args: DumpOpenapiArgs) -> Result<(), CliError> {
    let spec_json = crate::adapter::http::openapi::build_openapi_json()?;
    if let Some(out_path) = args.out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, format!("{spec_json}\n"))?;
        tracing::info!(out = %out_path.display(), "exported OpenAPI 3.1 specification");
    } else {
        println!("{spec_json}");
    }
    Ok(())
}

fn parse_residency(raw: &str) -> Result<ResidencyMode, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "always" => Ok(ResidencyMode::Always),
        "on_demand" | "on-demand" => Ok(ResidencyMode::OnDemand),
        other => Err(CliError::usage(format!(
            "unsupported --residency '{other}' (expected always or on_demand)"
        ))),
    }
}
