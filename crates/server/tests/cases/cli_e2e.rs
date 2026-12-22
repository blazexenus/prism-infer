use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::AtomicBool;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use axum::routing::post;
use prism_hal::{HalDevice, PRISM_HAL_ABI_VERSION};
use prism_protocol::{
    AccelBackend, ApiKeyRole, EngineRuntimeStatus, EnterpriseConfig, PRISM_FORMAT_VERSION,
    PrismArtifactMetaJson, ReconcileModelState, SpilloverConfig, StaticApiKeyConfig,
};
use prism_server::adapter::cli::client::{PrismHttpClient, SseDecoder, Utf8ChunkBuffer};
use prism_server::adapter::cli::client_dto::{
    ChatClientRequest, ClientChatMessage, ClientEnvelopeHeaders, ClientStreamOptions,
    EmbedClientResponse, ExecPlanClientSummary, HealthzClientDto, ModelsListClientDto,
    RerankClientResponse, StreamDelta, TopologyClientDto,
};
use prism_server::adapter::cli::format::{MonoStyle, format_bytes, render_table, visible_width};
use prism_server::adapter::cli::{
    CliContext, DEFAULT_HTTP_TIMEOUT_SECS, LocalModelTarget, ResolvedTarget,
};
use prism_server::adapter::http::{AppState, build_router};
use prism_server::domain::{
    BackendAvailabilityDto, BackendAvailabilityStatusDto, DevicesHealthzResponse,
    UnloadModelResponse,
};
use prism_server::infra::enterprise::EnterpriseRuntime;
use serde::Deserialize;
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio_stream::wrappers::ReceiverStream;

use crate::common::{TestResult, load_tiny_pool, sha256_hex, write_tiny_qwen3_dir};

const CLI_TIMEOUT_SECS_STR: &str = "15";
const EXIT_SUCCESS: i32 = 0;
const EXIT_RUNTIME_ERROR: i32 = 1;
const EXIT_USAGE_ERROR: i32 = 2;

const ALL_SUBCOMMANDS: [&str; 17] = [
    "run",
    "chat",
    "status",
    "ps",
    "load",
    "unload",
    "info",
    "doctor",
    "bench",
    "embed",
    "rerank",
    "serve",
    "pack",
    "optimize-layout",
    "pull",
    "check-config",
    "dump-openapi",
];

#[derive(Debug, Deserialize)]
struct DoctorReportJsonDto {
    engine_version: String,
    format_version: u32,
    os: String,
    arch: String,
    abi_version: u32,
    plugin_dir: Option<String>,
    nvidia_driver_cuda_version: Option<i32>,
    nvidia_driver_cuda: Option<String>,
    cublaslt_library: Option<String>,
    cpu_simd_arch: String,
    selected_backend: AccelBackend,
    selected_id: String,
    backends: Vec<BackendAvailabilityDto>,
}

#[derive(Debug, Deserialize)]
struct CliErrorJsonDto {
    error: String,
    exit_code: u8,
}

#[derive(Debug, Deserialize)]
struct StatusReportJsonDto {
    host: String,
    http_status: u16,
    healthz: HealthzClientDto,
    devices: DevicesHealthzResponse,
    topology: Option<TopologyClientDto>,
}

#[derive(Debug, Deserialize)]
struct RunJsonOutputDto {
    model: String,
    route: String,
    content: String,
    finish_reason: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    elapsed_ms: f64,
    tokens_per_sec: f64,
}

#[derive(Debug, Deserialize)]
struct BenchRunSampleDto {
    run: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    tpot_ms: f64,
    elapsed_ms: f64,
    decode_tok_s: f64,
}

#[derive(Debug, Deserialize)]
struct BenchReportDto {
    model: String,
    route: String,
    mode: String,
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
    samples: Vec<BenchRunSampleDto>,
}

#[derive(Debug, Deserialize)]
struct LocalModelInfoJsonDto {
    route: String,
    model_id: String,
    path: String,
    model_type: String,
    architectures: Vec<String>,
    num_hidden_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    num_experts: usize,
    artifact_meta: Option<PrismArtifactMetaJson>,
}

#[derive(Debug, Deserialize)]
struct RemoteModelInfoJsonDto {
    route: String,
    host: String,
    model_id: String,
    state: ReconcileModelState,
    active_backend: Option<AccelBackend>,
    quant_scheme: Option<String>,
    weight_fingerprint: Option<String>,
    artifact_meta: Option<PrismArtifactMetaJson>,
    exec_plan: Option<ExecPlanClientSummary>,
}

#[derive(Debug, Deserialize)]
struct ConfigCheckModelSummaryDto {
    id: String,
}

#[derive(Debug, Deserialize)]
struct ConfigCheckReportDto {
    engine_version: String,
    format_version: u32,
    listen: String,
    models: Vec<ConfigCheckModelSummaryDto>,
}

#[derive(Debug, Deserialize)]
struct OpenApiHeaderDto {
    openapi: String,
}

struct CmdOutcome {
    code: i32,
    stdout: String,
    stderr: String,
}

fn prism_bin() -> &'static str {
    env!("CARGO_BIN_EXE_prism")
}

fn parse_json_ctx<T: for<'de> Deserialize<'de>>(
    label: &str,
    raw: &str,
) -> Result<T, Box<dyn std::error::Error>> {
    serde_json::from_str::<T>(raw)
        .map_err(|e| format!("{label}: JSON parse failed ({e}); raw={raw:?}").into())
}

async fn run_prism(args: &[&str], envs: &[(&str, &str)], stdin_bytes: Option<&[u8]>) -> Result<CmdOutcome, Box<dyn std::error::Error>> {
    let mut cmd = Command::new(prism_bin());
    cmd.args(args);
    cmd.env_remove("PRISM_HOST");
    cmd.env_remove("PRISM_API_KEY");
    cmd.env_remove("PRISM_HAL_DIR");
    cmd.env_remove("NO_COLOR");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    if let Some(input) = stdin_bytes {
        use tokio::io::AsyncWriteExt;
        if let Some(mut child_stdin) = child.stdin.take() {
            child_stdin.write_all(input).await?;
            child_stdin.shutdown().await?;
        }
    }
    let out = child.wait_with_output().await?;
    Ok(CmdOutcome {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

async fn spawn_router_server(state: AppState) -> Result<(String, tokio::task::JoinHandle<()>), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    Ok((format!("http://{addr}"), handle))
}

fn default_test_ctx(explicit_host: bool, host: Option<&str>) -> CliContext {
    CliContext {
        host: host
            .map(CliContext::normalize_host)
            .unwrap_or_else(CliContext::default_host),
        explicit_host,
        api_key: None,
        json: false,
        use_ansi: false,
        timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
        hal_plugin_dir: None,
        exe_dir: None,
        env_hal_dir: None,
        env_vram_budget_mb: None,
        env_pinned_ram_budget_mb: None,
        env_allow_degraded_offload: false,
        hf_token: None,
        modelscope_token: None,
    }
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_synthetic_gguf_v3(path: &Path) -> TestResult {
    const GGUF_TYPE_U32: u32 = 4;
    const GGUF_TYPE_STRING: u32 = 8;
    const GGML_TYPE_F32: u32 = 0;
    const ALIGNMENT: usize = 32;

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&7u64.to_le_bytes());

    let kv_strings = [("general.architecture", "qwen3")];
    for (k, v) in kv_strings {
        push_gguf_str(&mut buf, k);
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        push_gguf_str(&mut buf, v);
    }

    let kv_u32s = [
        ("qwen3.block_count", 2u32),
        ("qwen3.embedding_length", 64u32),
        ("qwen3.attention.head_count", 4u32),
        ("qwen3.attention.head_count_kv", 2u32),
        ("qwen3.context_length", 2048u32),
        ("qwen3.expert_count", 4u32),
    ];
    for (k, v) in kv_u32s {
        push_gguf_str(&mut buf, k);
        buf.extend_from_slice(&GGUF_TYPE_U32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    push_gguf_str(&mut buf, "token_embd.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&64u64.to_le_bytes());
    buf.extend_from_slice(&16u64.to_le_bytes());
    buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    while !buf.len().is_multiple_of(ALIGNMENT) {
        buf.push(0);
    }
    for _ in 0..(64 * 16) {
        buf.extend_from_slice(&0.01_f32.to_le_bytes());
    }
    let mut file = std::fs::File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

#[tokio::test]
async fn cli_clap_parses_all_17_subcommands_aliases_and_rejects_removed() -> TestResult {
    let root_help = run_prism(&["--help"], &[], None).await?;
    assert_eq!(root_help.code, EXIT_SUCCESS, "stderr: {}", root_help.stderr);
    for sub in ALL_SUBCOMMANDS {
        assert!(
            root_help.stdout.contains(sub),
            "root --help missing subcommand '{sub}': {}",
            root_help.stdout
        );
        let sub_help = run_prism(&[sub, "--help"], &[], None).await?;
        assert_eq!(
            sub_help.code, EXIT_SUCCESS,
            "subcommand '{sub} --help' failed: {}",
            sub_help.stderr
        );
    }

    for alias in ["models", "ls"] {
        let alias_help = run_prism(&[alias, "--help"], &[], None).await?;
        assert_eq!(
            alias_help.code, EXIT_SUCCESS,
            "alias '{alias} --help' failed: {}",
            alias_help.stderr
        );
    }

    let removed = run_prism(
        &["repack-v3", "--model-dir", "/tmp/a", "--output", "/tmp/b"],
        &[],
        None,
    )
    .await?;
    assert_eq!(
        removed.code, EXIT_USAGE_ERROR,
        "removed repack-v3 must fail with Clap usage error code 2"
    );

    let unknown = run_prism(&["nonexistent-subcommand"], &[], None).await?;
    assert_eq!(unknown.code, EXIT_USAGE_ERROR);

    let missing_cfg = run_prism(&["check-config"], &[], None).await?;
    assert_eq!(
        missing_cfg.code, EXIT_USAGE_ERROR,
        "check-config without --config or --schema must fail with exit 2"
    );

    let schema_out = run_prism(
        &["--json", "--no-color", "--timeout", CLI_TIMEOUT_SECS_STR, "check-config", "--schema"],
        &[],
        None,
    )
    .await?;
    assert_eq!(schema_out.code, EXIT_SUCCESS, "stderr: {}", schema_out.stderr);
    let schema_val: serde_json::Value = serde_json::from_str(&schema_out.stdout)?;
    assert!(
        schema_val.get("$schema").is_some() || schema_val.get("properties").is_some(),
        "unexpected schema JSON: {}",
        schema_out.stdout
    );

    let tmp = tempfile::tempdir()?;
    let toml_path = tmp.path().join("engine.toml");
    let model_dir = tmp.path().join("tiny-model");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    let toml_body = format!(
        "[server]\nlisten = \"127.0.0.1:18100\"\n\n[hardware]\naccel_backend = \"cpu\"\n\n[[models]]\nid = \"cfg-qwen\"\npath = '{}'\ntask = \"chat\"\nquantization = \"float\"\n",
        model_dir.display()
    );
    std::fs::write(&toml_path, toml_body)?;
    let toml_arg = toml_path.to_string_lossy().into_owned();
    let cfg_out = run_prism(&["check-config", "--config", &toml_arg], &[], None).await?;
    assert_eq!(cfg_out.code, EXIT_SUCCESS, "stderr: {}", cfg_out.stderr);
    let report: ConfigCheckReportDto = serde_json::from_str(&cfg_out.stdout)?;
    assert_eq!(report.format_version, PRISM_FORMAT_VERSION);
    assert_eq!(report.listen, "127.0.0.1:18100");
    assert_eq!(report.models.len(), 1);
    assert_eq!(report.models[0].id, "cfg-qwen");
    assert!(!report.engine_version.is_empty());

    let openapi_path = tmp.path().join("openapi.json");
    let openapi_arg = openapi_path.to_string_lossy().into_owned();
    let openapi_out = run_prism(&["dump-openapi", "--out", &openapi_arg], &[], None).await?;
    assert_eq!(openapi_out.code, EXIT_SUCCESS, "stderr: {}", openapi_out.stderr);
    let openapi_bytes = std::fs::read(&openapi_path)?;
    let openapi_hdr: OpenApiHeaderDto = serde_json::from_slice(&openapi_bytes)?;
    assert!(openapi_hdr.openapi.starts_with("3.1"));

    Ok(())
}

#[tokio::test]
async fn cli_doctor_reports_local_backends_json_and_monochrome_table() -> TestResult {
    let json_out = run_prism(&["--json", "--no-color", "doctor"], &[], None).await?;
    assert_eq!(json_out.code, EXIT_SUCCESS, "stderr: {}", json_out.stderr);
    let report: DoctorReportJsonDto = parse_json_ctx("doctor_json", &json_out.stdout)?;
    assert!(!report.engine_version.is_empty());
    assert_eq!(report.format_version, PRISM_FORMAT_VERSION);
    assert_eq!(report.abi_version, PRISM_HAL_ABI_VERSION);
    assert!(!report.os.is_empty());
    assert!(!report.arch.is_empty());
    assert!(!report.cpu_simd_arch.is_empty());
    assert!(!report.selected_id.is_empty());
    assert_ne!(report.selected_backend, AccelBackend::Auto);
    assert!(!report.backends.is_empty());

    assert_eq!(report.nvidia_driver_cuda_version.is_some(), report.nvidia_driver_cuda.is_some());
    assert!(report.cublaslt_library.as_deref().is_none_or(|s| !s.is_empty()));
    assert!(report.plugin_dir.as_deref().is_none_or(|s| !s.is_empty()));

    let tmp_plugin_dir = tempfile::tempdir()?;
    let plugin_dir_arg = tmp_plugin_dir.path().to_string_lossy().into_owned();
    let plugin_out = run_prism(
        &["--json", "--no-color", "doctor", "--hal-plugin-dir", &plugin_dir_arg],
        &[],
        None,
    )
    .await?;
    assert_eq!(plugin_out.code, EXIT_SUCCESS, "stderr: {}", plugin_out.stderr);
    let plugin_report: DoctorReportJsonDto = parse_json_ctx("doctor_plugin_dir", &plugin_out.stdout)?;
    assert_eq!(plugin_report.plugin_dir.as_deref(), Some(plugin_dir_arg.as_str()));

    let cpu_slot = report
        .backends
        .iter()
        .find(|entry| entry.id == "cpu")
        .ok_or("doctor output missing cpu backend slot")?;
    assert_eq!(cpu_slot.backend, AccelBackend::Cpu);
    assert!(
        matches!(
            cpu_slot.status,
            BackendAvailabilityStatusDto::Available | BackendAvailabilityStatusDto::Standby
        ),
        "unexpected cpu backend status: {:?}",
        cpu_slot.status
    );

    let human_out = run_prism(&["--no-color", "doctor"], &[], None).await?;
    assert_eq!(human_out.code, EXIT_SUCCESS, "stderr: {}", human_out.stderr);
    assert!(human_out.stdout.contains("BACKEND"));
    assert!(human_out.stdout.contains("Selected Backend:"));
    assert!(human_out.stdout.contains("(cpu)"));

    Ok(())
}

#[tokio::test]
async fn cli_hybrid_router_resolves_host_local_artifacts_and_default_loopback() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("qwen-local.gguf");
    write_synthetic_gguf_v3(&gguf_path)?;

    let prism_path = tmp.path().join("packed-local.prism");
    std::fs::write(&prism_path, b"PRSM")?;

    let st_dir = tmp.path().join("safetensors-dir");
    std::fs::create_dir_all(&st_dir)?;
    write_tiny_qwen3_dir(&st_dir)?;
    let st_file = st_dir.join("model.safetensors");

    let default_ctx = default_test_ctx(false, None);
    assert_eq!(default_ctx.host, "http://127.0.0.1:18100");

    assert_eq!(
        default_ctx.resolve_target(&gguf_path.to_string_lossy()),
        ResolvedTarget::InProcess(LocalModelTarget {
            model_path: gguf_path.clone(),
            model_id: "qwen-local".to_owned(),
            prism_override: None,
        })
    );
    assert_eq!(
        default_ctx.resolve_target(&prism_path.to_string_lossy()),
        ResolvedTarget::InProcess(LocalModelTarget {
            model_path: prism_path.clone(),
            model_id: "packed-local".to_owned(),
            prism_override: Some(prism_path.clone()),
        })
    );
    assert_eq!(
        default_ctx.resolve_target(&st_dir.to_string_lossy()),
        ResolvedTarget::InProcess(LocalModelTarget {
            model_path: st_dir.clone(),
            model_id: "safetensors-dir".to_owned(),
            prism_override: None,
        })
    );
    assert_eq!(
        default_ctx.resolve_target(&st_file.to_string_lossy()),
        ResolvedTarget::InProcess(LocalModelTarget {
            model_path: st_dir.clone(),
            model_id: "safetensors-dir".to_owned(),
            prism_override: None,
        })
    );
    assert_eq!(
        default_ctx.resolve_target("qwen3-8b"),
        ResolvedTarget::Http {
            model_id: "qwen3-8b".to_owned(),
            base_url: "http://127.0.0.1:18100".to_owned(),
        }
    );

    // Explicit --host / --remote / PRISM_HOST MUST override local artifact detection.
    let remote_ctx = default_test_ctx(true, Some("10.10.0.8:19200/"));
    assert_eq!(remote_ctx.host, "http://10.10.0.8:19200");
    assert_eq!(
        remote_ctx.resolve_target(&gguf_path.to_string_lossy()),
        ResolvedTarget::Http {
            model_id: gguf_path.to_string_lossy().into_owned(),
            base_url: "http://10.10.0.8:19200".to_owned(),
        }
    );
    assert_eq!(
        remote_ctx.resolve_target(&st_dir.to_string_lossy()),
        ResolvedTarget::Http {
            model_id: st_dir.to_string_lossy().into_owned(),
            base_url: "http://10.10.0.8:19200".to_owned(),
        }
    );
    assert_eq!(
        CliContext::normalize_host("https://infer.internal:8443/"),
        "https://infer.internal:8443"
    );
    assert_eq!(CliContext::normalize_host("   "), "http://127.0.0.1:18100");

    // Verify CLI binary precedence: --host overrides PRISM_HOST, and --host forces HTTP even on local path.
    let model_dir = tmp.path().join("live-dir");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    let pool = load_tiny_pool(&model_dir, "host-override-qwen")?;
    let (live_url, server_handle) = spawn_router_server(AppState::new(pool, 4, 16, 5_000)).await?;

    let dead_listener = TcpListener::bind("127.0.0.1:0").await?;
    let dead_url = format!("http://{}", dead_listener.local_addr()?);
    drop(dead_listener);

    let override_out = run_prism(
        &["--host", &live_url, "--json", "status"],
        &[("PRISM_HOST", &dead_url)],
        None,
    )
    .await?;
    assert_eq!(
        override_out.code, EXIT_SUCCESS,
        "--host must override PRISM_HOST: stderr={}",
        override_out.stderr
    );
    let status_dto: StatusReportJsonDto = serde_json::from_str(&override_out.stdout)?;
    assert_eq!(status_dto.host, live_url);

    // Local path with --remote targeting live server lacking that model ID routes via HTTP -> 404.
    let local_gguf_arg = gguf_path.to_string_lossy().into_owned();
    let forced_http = run_prism(
        &["--remote", &live_url, "--json", "info", &local_gguf_arg],
        &[],
        None,
    )
    .await?;
    assert_eq!(
        forced_http.code, EXIT_RUNTIME_ERROR,
        "explicit --remote must force HTTP lookup rather than local GGUF inspection"
    );
    let err_json: CliErrorJsonDto = serde_json::from_str(&forced_http.stderr)?;
    assert_eq!(err_json.exit_code, 1);
    assert!(
        err_json.error.contains("not found on daemon"),
        "unexpected error: {}",
        err_json.error
    );

    server_handle.abort();
    Ok(())
}

#[tokio::test]
async fn cli_http_e2e_status_ps_load_unload_run_embed_rerank_bench_and_unreachable() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let primary_dir = tmp.path().join("primary");
    let secondary_dir = tmp.path().join("secondary");
    std::fs::create_dir_all(&primary_dir)?;
    std::fs::create_dir_all(&secondary_dir)?;
    write_tiny_qwen3_dir(&primary_dir)?;
    let cfg_path = primary_dir.join("config.json");
    let cfg_raw = std::fs::read_to_string(&cfg_path)?;
    std::fs::write(
        &cfg_path,
        cfg_raw.replace("\"max_position_embeddings\": 128", "\"max_position_embeddings\": 512"),
    )?;
    write_tiny_qwen3_dir(&secondary_dir)?;

    let dev = prism_hal::HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = std::sync::Arc::new(prism_engine::runtime::pool::ModelPool::new(
        dev,
        prism_protocol::HardwareConfig::default(),
    ));
    let st = pool.load_model(
        prism_protocol::ModelSpec {
            id: "cli-qwen".to_owned(),
            aliases: Vec::new(),
            path: primary_dir.to_string_lossy().into_owned(),
            task: prism_protocol::ModelTaskKind::Chat,
            quantization: prism_protocol::QuantizationMode::Float,
            kv_cache_dtype: prism_protocol::KvCacheDtype::Fp16,
            residency: prism_protocol::ResidencyMode::Always,
            max_context_len: 512,
            sla_min_kv_tokens: 512,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        },
        None,
    );
    if st.runtime_status != EngineRuntimeStatus::Ready {
        return Err(format!("model load failed: {}", st.message).into());
    }
    let (base_url, server_handle) = spawn_router_server(AppState::new(pool, 4, 16, 5_000)).await?;

    // 1. status --json
    let status_out = run_prism(&["--host", &base_url, "--json", "status"], &[], None).await?;
    assert_eq!(status_out.code, EXIT_SUCCESS, "stderr: {}", status_out.stderr);
    let status_dto: StatusReportJsonDto = parse_json_ctx("status", &status_out.stdout)?;
    assert_eq!(status_dto.http_status, 200);
    assert_eq!(status_dto.host, base_url);
    assert_eq!(status_dto.healthz.status, "ok");
    assert_eq!(status_dto.healthz.format_version, PRISM_FORMAT_VERSION);
    assert!(status_dto.devices.dispatchable);
    assert!(!status_dto.devices.cpu_simd_arch.is_empty());
    assert!(
        status_dto
            .devices
            .local_backends
            .iter()
            .any(|b| b.id == "cpu")
    );
    assert!(status_dto.topology.is_some());
    assert!(
        status_dto
            .healthz
            .models
            .iter()
            .any(|m| m.model_id == "cli-qwen" && m.runtime_status == EngineRuntimeStatus::Ready)
    );

    // 2. ps + aliases (models, ls) --json
    for cmd_name in ["ps", "models", "ls"] {
        let ps_out = run_prism(&["--host", &base_url, "--json", cmd_name], &[], None).await?;
        assert_eq!(ps_out.code, EXIT_SUCCESS, "stderr: {}", ps_out.stderr);
        let list: ModelsListClientDto = parse_json_ctx(cmd_name, &ps_out.stdout)?;
        assert_eq!(list.object, "list");
        assert_eq!(list.data.len(), 1);
        assert_eq!(list.data[0].id, "cli-qwen");
        assert_eq!(list.data[0].runtime_status, EngineRuntimeStatus::Ready);
    }

    // 3. load --json + verify ps sees 2 models
    let sec_path = secondary_dir.to_string_lossy().into_owned();
    let load_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "load",
            "cli-qwen-2",
            "--path",
            &sec_path,
            "--task",
            "chat",
            "--quantization",
            "float",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(load_out.code, EXIT_SUCCESS, "stderr: {}", load_out.stderr);
    let loaded_state: ReconcileModelState = parse_json_ctx("load", &load_out.stdout)?;
    assert_eq!(loaded_state.model_id, "cli-qwen-2");
    assert_eq!(loaded_state.runtime_status, EngineRuntimeStatus::Ready);

    let ps_after_load = run_prism(&["--host", &base_url, "--json", "ps"], &[], None).await?;
    assert_eq!(ps_after_load.code, EXIT_SUCCESS, "stderr: {}", ps_after_load.stderr);
    let list_two: ModelsListClientDto = parse_json_ctx("ps_after_load", &ps_after_load.stdout)?;
    assert_eq!(list_two.data.len(), 2);

    // 4. info (remote HTTP) --json
    let info_out =
        run_prism(&["--host", &base_url, "--json", "info", "cli-qwen"], &[], None).await?;
    assert_eq!(info_out.code, EXIT_SUCCESS, "stderr: {}", info_out.stderr);
    let remote_info: RemoteModelInfoJsonDto = parse_json_ctx("info", &info_out.stdout)?;
    assert_eq!(remote_info.route, "http");
    assert_eq!(remote_info.host, base_url);
    assert_eq!(remote_info.model_id, "cli-qwen");
    assert_eq!(remote_info.state.runtime_status, EngineRuntimeStatus::Ready);
    assert_eq!(remote_info.active_backend, Some(AccelBackend::Cpu));
    assert!(remote_info.quant_scheme.is_some());
    assert!(remote_info.weight_fingerprint.is_some());
    assert!(remote_info.artifact_meta.is_none());
    let exec_plan = remote_info
        .exec_plan
        .ok_or("remote info should include compiled exec_plan")?;
    assert_eq!(exec_plan.model_type, "qwen3");
    assert_eq!(exec_plan.num_layers, 1);

    // 5. run (positional prompt + --json, piped stdin + --json, streaming text, missing prompt -> exit 2)
    let run_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "run",
            "cli-qwen",
            "hello",
            "world",
            "--max-tokens",
            "3",
            "--temperature",
            "0",
            "--seed",
            "7",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(run_out.code, EXIT_SUCCESS, "stderr: {}", run_out.stderr);
    let run_dto: RunJsonOutputDto = parse_json_ctx("run", &run_out.stdout)?;
    assert_eq!(run_dto.model, "cli-qwen");
    assert_eq!(run_dto.route, "http");
    assert!(!run_dto.content.contains('\u{FFFD}'));
    assert_eq!(run_dto.finish_reason, "stop");
    assert!(run_dto.prompt_tokens > 0);
    assert!(run_dto.completion_tokens > 0);
    assert_eq!(
        run_dto.total_tokens,
        run_dto.prompt_tokens + run_dto.completion_tokens
    );
    assert!(run_dto.elapsed_ms >= 0.0 && run_dto.tokens_per_sec.is_finite());

    let stdin_run = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "run",
            "cli-qwen",
            "--max-tokens",
            "2",
            "--temperature",
            "0",
        ],
        &[],
        Some(b"hello"),
    )
    .await?;
    assert_eq!(stdin_run.code, EXIT_SUCCESS, "stderr: {}", stdin_run.stderr);
    let stdin_dto: RunJsonOutputDto = parse_json_ctx("stdin_run", &stdin_run.stdout)?;
    assert_eq!(stdin_dto.model, "cli-qwen");
    assert!(stdin_dto.completion_tokens > 0);

    let stream_run = run_prism(
        &[
            "--host",
            &base_url,
            "--no-color",
            "run",
            "cli-qwen",
            "hello",
            "--max-tokens",
            "2",
            "--temperature",
            "0",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(stream_run.code, EXIT_SUCCESS, "stderr: {}", stream_run.stderr);
    assert!(!stream_run.stdout.contains("\x1b["));

    let empty_prompt = run_prism(
        &["--host", &base_url, "run", "cli-qwen"],
        &[],
        Some(b"   "),
    )
    .await?;
    assert_eq!(
        empty_prompt.code, EXIT_USAGE_ERROR,
        "empty prompt must fail with usage exit code 2"
    );

    // 6. embed --json
    let embed_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "embed",
            "cli-qwen",
            "hello",
            "world",
            "--dimensions",
            "8",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(embed_out.code, EXIT_SUCCESS, "stderr: {}", embed_out.stderr);
    let embed_dto: EmbedClientResponse = parse_json_ctx("embed", &embed_out.stdout)?;
    assert_eq!(embed_dto.object, "list");
    assert_eq!(embed_dto.model, "cli-qwen");
    assert_eq!(embed_dto.data.len(), 2);
    assert!(embed_dto.usage.prompt_tokens > 0);
    for item in &embed_dto.data {
        assert_eq!(item.embedding.len(), 8);
        assert!(item.embedding.iter().all(|v| v.is_finite()));
        let norm: f32 = item.embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "expected L2-normalized embedding, got norm={norm}");
    }

    // 7. rerank --json
    let rerank_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "rerank",
            "cli-qwen",
            "--query",
            "hello",
            "hello world",
            "yes",
            "--top-n",
            "1",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(rerank_out.code, EXIT_SUCCESS, "stderr: {}", rerank_out.stderr);
    let rerank_dto: RerankClientResponse = parse_json_ctx("rerank", &rerank_out.stdout)?;
    assert_eq!(rerank_dto.model, "cli-qwen");
    assert_eq!(rerank_dto.results.len(), 1);
    let score = rerank_dto.results[0].relevance_score;
    assert!(score.is_finite() && (0.0..=1.0).contains(&score));

    // 8. bench --json
    let bench_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "bench",
            "cli-qwen",
            "--prompt",
            "hello world",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--max-tokens",
            "2",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(bench_out.code, EXIT_SUCCESS, "stderr: {}", bench_out.stderr);
    let bench_dto: BenchReportDto = parse_json_ctx("bench", &bench_out.stdout)?;
    assert_eq!(bench_dto.model, "cli-qwen");
    assert_eq!(bench_dto.route, "http");
    assert_eq!(bench_dto.mode, "single");
    assert_eq!(bench_dto.concurrency, 1);
    assert_eq!(bench_dto.warmup, 1);
    assert_eq!(bench_dto.runs, 2);
    assert_eq!(bench_dto.samples.len(), 2);
    for (idx, sample) in bench_dto.samples.iter().enumerate() {
        assert_eq!(sample.run, idx + 1);
        assert!(sample.prompt_tokens > 0);
        assert_eq!(sample.cached_tokens, 0);
        assert!(sample.completion_tokens > 0);
        assert!(sample.ttft_ms >= 0.0 && sample.tpot_ms >= 0.0 && sample.elapsed_ms >= 0.0);
        assert!(sample.decode_tok_s.is_finite());
    }
    assert!(
        bench_dto.avg_ttft_ms >= 0.0
            && bench_dto.p50_ttft_ms >= 0.0
            && bench_dto.p95_ttft_ms >= 0.0
            && bench_dto.p99_ttft_ms >= 0.0
    );
    assert!(
        bench_dto.avg_tpot_ms >= 0.0
            && bench_dto.p95_tpot_ms >= 0.0
            && bench_dto.p99_tpot_ms >= 0.0
            && bench_dto.avg_decode_tok_s.is_finite()
            && bench_dto.total_throughput_tok_s.is_finite()
            && bench_dto.avg_prefix_hit_ratio == 0.0
    );

    // 9. unload --json + verify ps returns to 1 model
    let unload_out =
        run_prism(&["--host", &base_url, "--json", "unload", "cli-qwen-2"], &[], None).await?;
    assert_eq!(unload_out.code, EXIT_SUCCESS, "stderr: {}", unload_out.stderr);
    let unload_dto: UnloadModelResponse = parse_json_ctx("unload", &unload_out.stdout)?;
    assert_eq!(unload_dto.model_id, "cli-qwen-2");
    assert!(unload_dto.unloaded);

    let ps_after_unload = run_prism(&["--host", &base_url, "--json", "ps"], &[], None).await?;
    assert_eq!(ps_after_unload.code, EXIT_SUCCESS, "stderr: {}", ps_after_unload.stderr);
    let list_one: ModelsListClientDto = parse_json_ctx("ps_after_unload", &ps_after_unload.stdout)?;
    assert_eq!(list_one.data.len(), 1);

    // 10. 404 negative case on nonexistent model
    let missing_model = run_prism(
        &["--host", &base_url, "--json", "run", "missing-model", "hello"],
        &[],
        None,
    )
    .await?;
    assert_eq!(missing_model.code, EXIT_RUNTIME_ERROR);
    let missing_err: CliErrorJsonDto = parse_json_ctx("missing_model", &missing_model.stderr)?;
    assert_eq!(missing_err.exit_code, 1);
    assert!(
        missing_err.error.contains("HTTP 404"),
        "expected HTTP 404 error envelope, got: {}",
        missing_err.error
    );

    server_handle.abort();

    // 11. Unreachable daemon Fail-Fast hint check
    let dead_listener = TcpListener::bind("127.0.0.1:0").await?;
    let dead_url = format!("http://{}", dead_listener.local_addr()?);
    drop(dead_listener);

    let unreachable = run_prism(
        &["--host", &dead_url, "--timeout", "2", "--json", "status"],
        &[],
        None,
    )
    .await?;
    assert_eq!(unreachable.code, EXIT_RUNTIME_ERROR);
    let unreachable_err: CliErrorJsonDto = parse_json_ctx("unreachable", &unreachable.stderr)?;
    assert_eq!(unreachable_err.exit_code, 1);
    assert!(
        unreachable_err.error.contains("cannot connect to prism daemon"),
        "missing unreachable header: {}",
        unreachable_err.error
    );
    assert!(
        unreachable_err.error.contains("prism serve --model-dir"),
        "missing serve hint: {}",
        unreachable_err.error
    );

    Ok(())
}

#[tokio::test]
async fn cli_auth_401_and_403_rbac_negative_seams() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("auth-model");
    let extra_dir = tmp.path().join("extra-model");
    std::fs::create_dir_all(&model_dir)?;
    std::fs::create_dir_all(&extra_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    write_tiny_qwen3_dir(&extra_dir)?;

    let pool = load_tiny_pool(&model_dir, "auth-qwen")?;
    let inf_key = "cli-inf-key-001";
    let admin_key = "cli-admin-key-002";
    let cfg = EnterpriseConfig {
        audit_headers: false,
        pii_redaction: false,
        exact_cache_mb: 0,
        batch_dir: None,
        vegas_ttft_control: false,
        spillover: SpilloverConfig::default(),
        api_keys: vec![
            StaticApiKeyConfig {
                key_sha256: sha256_hex(inf_key.as_bytes()),
                role: ApiKeyRole::Inference,
                scope: "cli-inf".to_owned(),
                rpm_limit: 60,
                tpm_limit: 100_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            },
            StaticApiKeyConfig {
                key_sha256: sha256_hex(admin_key.as_bytes()),
                role: ApiKeyRole::Admin,
                scope: "cli-admin".to_owned(),
                rpm_limit: 60,
                tpm_limit: 100_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            },
        ],
        studio_allowed_roots: Vec::new(),
    };
    let state = AppState::with_enterprise(pool, 4, 16, 5_000, EnterpriseRuntime::new(cfg, None, 4));
    let (base_url, server_handle) = spawn_router_server(state).await?;

    // 1. Missing API key on protected routes -> 401
    for args in [
        vec!["--host", &base_url, "--json", "ps"],
        vec!["--host", &base_url, "--json", "run", "auth-qwen", "hello"],
        vec!["--host", &base_url, "--json", "embed", "auth-qwen", "hello"],
        vec![
            "--host",
            &base_url,
            "--json",
            "rerank",
            "auth-qwen",
            "--query",
            "hello",
            "hello",
        ],
        vec!["--host", &base_url, "--json", "unload", "auth-qwen"],
    ] {
        let out = run_prism(&args, &[], None).await?;
        assert_eq!(out.code, EXIT_RUNTIME_ERROR, "expected 401 failure for {args:?}");
        let err_dto: CliErrorJsonDto = serde_json::from_str(&out.stderr)?;
        assert!(
            err_dto.error.contains("HTTP 401"),
            "expected HTTP 401 for {args:?}, got: {}",
            err_dto.error
        );
    }

    // 2. Wrong API key -> 401
    let wrong_out = run_prism(
        &["--host", &base_url, "--api-key", "wrong-secret", "--json", "ps"],
        &[],
        None,
    )
    .await?;
    assert_eq!(wrong_out.code, EXIT_RUNTIME_ERROR);
    let wrong_err: CliErrorJsonDto = serde_json::from_str(&wrong_out.stderr)?;
    assert!(wrong_err.error.contains("HTTP 401"), "got: {}", wrong_err.error);

    // 3. Inference role key can call ps / run, but MUST receive 403 on admin load/unload & topology
    let inf_ps = run_prism(
        &["--host", &base_url, "--api-key", inf_key, "--json", "ps"],
        &[],
        None,
    )
    .await?;
    assert_eq!(inf_ps.code, EXIT_SUCCESS, "stderr: {}", inf_ps.stderr);

    let extra_str = extra_dir.to_string_lossy().into_owned();
    let inf_load = run_prism(
        &[
            "--host",
            &base_url,
            "--api-key",
            inf_key,
            "--json",
            "load",
            "extra-qwen",
            "--path",
            &extra_str,
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(inf_load.code, EXIT_RUNTIME_ERROR);
    let inf_load_err: CliErrorJsonDto = serde_json::from_str(&inf_load.stderr)?;
    assert!(
        inf_load_err.error.contains("HTTP 403"),
        "expected HTTP 403 on inference-role load, got: {}",
        inf_load_err.error
    );

    let inf_unload = run_prism(
        &["--host", &base_url, "--api-key", inf_key, "--json", "unload", "auth-qwen"],
        &[],
        None,
    )
    .await?;
    assert_eq!(inf_unload.code, EXIT_RUNTIME_ERROR);
    let inf_unload_err: CliErrorJsonDto = serde_json::from_str(&inf_unload.stderr)?;
    assert!(
        inf_unload_err.error.contains("HTTP 403"),
        "expected HTTP 403 on inference-role unload, got: {}",
        inf_unload_err.error
    );

    // status with inference key degrades topology to None while keeping healthz 200
    let inf_status = run_prism(
        &["--host", &base_url, "--api-key", inf_key, "--json", "status"],
        &[],
        None,
    )
    .await?;
    assert_eq!(inf_status.code, EXIT_SUCCESS, "stderr: {}", inf_status.stderr);
    let inf_status_dto: StatusReportJsonDto = serde_json::from_str(&inf_status.stdout)?;
    assert!(inf_status_dto.topology.is_none());

    // 4. Admin role key via --api-key overrides wrong PRISM_API_KEY env var and succeeds on status/load/unload
    let admin_status = run_prism(
        &["--host", &base_url, "--api-key", admin_key, "--json", "status"],
        &[("PRISM_API_KEY", "bad-env-key")],
        None,
    )
    .await?;
    assert_eq!(admin_status.code, EXIT_SUCCESS, "stderr: {}", admin_status.stderr);
    let admin_status_dto: StatusReportJsonDto = serde_json::from_str(&admin_status.stdout)?;
    assert!(admin_status_dto.topology.is_some());

    let admin_load = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "load",
            "extra-qwen",
            "--path",
            &extra_str,
            "--quantization",
            "float",
        ],
        &[("PRISM_API_KEY", admin_key)],
        None,
    )
    .await?;
    assert_eq!(admin_load.code, EXIT_SUCCESS, "stderr: {}", admin_load.stderr);

    let admin_unload = run_prism(
        &["--host", &base_url, "--api-key", admin_key, "--json", "unload", "extra-qwen"],
        &[],
        None,
    )
    .await?;
    assert_eq!(admin_unload.code, EXIT_SUCCESS, "stderr: {}", admin_unload.stderr);

    server_handle.abort();
    Ok(())
}

#[tokio::test]
async fn cli_sse_cross_chunk_chinese_utf8_real_http_stream() -> TestResult {
    let expected_text = "你好，世界！多字节中文流式输出🚀测试完成。";
    let sse_frame_1 = format!(
        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{expected_text}\"}}}}]}}\n\n"
    );
    let sse_frame_2 = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":12,\"total_tokens\":18}}\n\ndata: [DONE]\n\n";

    // Find byte boundary inside multi-byte Chinese char '中' and 4-byte emoji '🚀' to force split mid-codepoint.
    let split_zh = sse_frame_1
        .find('中')
        .ok_or("missing Chinese char in test fixture")?
        + 1;
    let split_emoji = sse_frame_1
        .find('🚀')
        .ok_or("missing emoji in test fixture")?
        + 2;
    let raw_bytes = sse_frame_1.as_bytes();
    let chunk_a = raw_bytes[..split_zh].to_vec();
    let chunk_b = raw_bytes[split_zh..split_emoji].to_vec();
    let chunk_c = raw_bytes[split_emoji..].to_vec();
    let chunk_d = sse_frame_2.as_bytes().to_vec();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let parts = vec![chunk_a.clone(), chunk_b.clone(), chunk_c.clone(), chunk_d.clone()];
            async move {
                let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                tokio::spawn(async move {
                    for part in parts {
                        if tx.send(Ok(Bytes::from(part))).await.is_err() {
                            break;
                        }
                        tokio::task::yield_now().await;
                    }
                });
                Response::builder()
                    .header(CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(ReceiverStream::new(rx)))
                    .unwrap_or_else(|_| Response::new(Body::empty()))
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base_url = format!("http://{addr}");

    let client = PrismHttpClient::new(base_url.clone(), None, 10)?;
    let cancel = AtomicBool::new(false);
    let mut streamed = String::new();
    let summary = client
        .chat_completion_stream(
            &ChatClientRequest {
                model: "sse-zh-model".to_owned(),
                messages: vec![ClientChatMessage {
                    role: "user".to_owned(),
                    content: "你好".to_owned(),
                }],
                stream: true,
                max_tokens: Some(32),
                temperature: Some(0.0),
                top_p: None,
                top_k: None,
                min_p: None,
                repetition_penalty: None,
                seed: None,
                enable_thinking: None,
                prediction: None,
                stream_options: Some(ClientStreamOptions {
                    include_usage: true,
                }),
            },
            &ClientEnvelopeHeaders::default(),
            &cancel,
            |delta| {
                if let StreamDelta::Content(piece) = delta {
                    streamed.push_str(piece);
                }
            },
        )
        .await?;

    assert_eq!(streamed, expected_text);
    assert_eq!(summary.content, expected_text);
    assert!(!summary.content.contains('\u{FFFD}'));
    assert_eq!(summary.finish_reason, "stop");
    assert_eq!(summary.prompt_tokens, 6);
    assert_eq!(summary.completion_tokens, 12);

    // Also verify `prism run` streaming text mode (without --json) against the same split-UTF8 SSE route.
    let cli_stream = run_prism(
        &["--host", &base_url, "--no-color", "run", "sse-zh-model", "你好"],
        &[],
        None,
    )
    .await?;
    assert_eq!(cli_stream.code, EXIT_SUCCESS, "stderr: {}", cli_stream.stderr);
    assert_eq!(cli_stream.stdout.trim(), expected_text);
    assert!(!cli_stream.stdout.contains('\u{FFFD}'));

    // Unit-level byte-by-byte UTF-8 and SSE event framing verification
    let mut utf8_buf = Utf8ChunkBuffer::new();
    let mut reassembled = String::new();
    for byte_slice in expected_text.as_bytes().chunks(1) {
        reassembled.push_str(&utf8_buf.push(byte_slice));
    }
    reassembled.push_str(&utf8_buf.finish());
    assert_eq!(reassembled, expected_text);

    let mut bad_buf = Utf8ChunkBuffer::new();
    assert_eq!(bad_buf.push(&[0xE4, 0xB8]), "");
    assert_eq!(bad_buf.finish(), "\u{FFFD}");

    let mut sse = SseDecoder::new();
    let mut decoded_events = Vec::new();
    for slice in "event: error\ndata: {\"error\":{\"message\":\"boom\"}}\n\n"
        .as_bytes()
        .chunks(2)
    {
        decoded_events.extend(sse.push_chunk(slice));
    }
    decoded_events.extend(sse.finish());
    assert_eq!(decoded_events.len(), 1);
    assert_eq!(decoded_events[0].event.as_deref(), Some("error"));

    server.abort();
    Ok(())
}

#[tokio::test]
async fn cli_info_local_hal_probe_synthetic_gguf_and_prism_pack() -> TestResult {
    // 1. Direct HAL device probe sanity
    let hal_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let hal_info = hal_dev.info();
    assert!(!hal_info.device_name.trim().is_empty());
    assert!(!hal_info.arch_tag.trim().is_empty());

    // 2. Synthetic GGUF v3 header parsing via `prism info <file.gguf> --json`
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("synthetic-qwen3.gguf");
    write_synthetic_gguf_v3(&gguf_path)?;
    let gguf_arg = gguf_path.to_string_lossy().into_owned();
    let gguf_out = run_prism(&["--json", "info", &gguf_arg], &[], None).await?;
    assert_eq!(gguf_out.code, EXIT_SUCCESS, "stderr: {}", gguf_out.stderr);
    let gguf_info: LocalModelInfoJsonDto = serde_json::from_str(&gguf_out.stdout)?;
    assert_eq!(gguf_info.route, "in_process");
    assert_eq!(gguf_info.model_id, "synthetic-qwen3");
    assert!(gguf_info.path.ends_with("synthetic-qwen3.gguf"));
    assert_eq!(gguf_info.num_hidden_layers, 2);
    assert_eq!(gguf_info.hidden_size, 64);
    assert_eq!(gguf_info.vocab_size, 16);
    assert_eq!(gguf_info.max_position_embeddings, 2048);
    assert_eq!(gguf_info.num_experts, 4);
    assert!(gguf_info.artifact_meta.is_none());

    // 3. Local Safetensors dir `prism info <dir> --json` + `prism pack` + `prism info <packed.prism> --json`
    let model_dir = tmp.path().join("tiny-pack-src");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;

    let dir_arg = model_dir.to_string_lossy().into_owned();
    let dir_info_out = run_prism(&["--json", "info", &dir_arg], &[], None).await?;
    assert_eq!(dir_info_out.code, EXIT_SUCCESS, "stderr: {}", dir_info_out.stderr);
    let dir_info: LocalModelInfoJsonDto = serde_json::from_str(&dir_info_out.stdout)?;
    assert_eq!(dir_info.route, "in_process");
    assert_eq!(dir_info.model_type, "qwen3");
    assert_eq!(dir_info.architectures, vec!["Qwen3ForCausalLM"]);
    assert_eq!(dir_info.num_hidden_layers, 1);
    assert_eq!(dir_info.hidden_size, 16);
    assert_eq!(dir_info.vocab_size, 16);

    let packed_path = model_dir.join("tiny-packed.prism");
    let packed_arg = packed_path.to_string_lossy().into_owned();
    let pack_out = run_prism(
        &[
            "pack",
            "--model-dir",
            &dir_arg,
            "--output",
            &packed_arg,
            "--backend",
            "cpu",
            "--quantization",
            "float",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(pack_out.code, EXIT_SUCCESS, "stderr: {}", pack_out.stderr);
    let packed_meta: PrismArtifactMetaJson = serde_json::from_str(&pack_out.stdout)?;
    assert_eq!(packed_meta.format_version, PRISM_FORMAT_VERSION);
    assert_eq!(packed_meta.hal_abi_version, PRISM_HAL_ABI_VERSION);
    assert!(packed_meta.tensor_count > 0);
    assert!(!packed_meta.hal_arch_tag.trim().is_empty());

    let prism_info_out = run_prism(&["--json", "info", &packed_arg], &[], None).await?;
    assert_eq!(prism_info_out.code, EXIT_SUCCESS, "stderr: {}", prism_info_out.stderr);
    let prism_info: LocalModelInfoJsonDto = serde_json::from_str(&prism_info_out.stdout)?;
    assert_eq!(prism_info.route, "in_process");
    assert_eq!(prism_info.model_id, "tiny-packed");
    let art_meta = prism_info
        .artifact_meta
        .ok_or("expected artifact_meta when inspecting .prism file")?;
    assert_eq!(art_meta.format_version, PRISM_FORMAT_VERSION);
    assert_eq!(art_meta.hal_abi_version, PRISM_HAL_ABI_VERSION);
    assert_eq!(art_meta.tensor_count, packed_meta.tensor_count);

    // 4. Local in-process `prism run <model_dir> "hello" --backend cpu --quantization float --json`
    let local_run = run_prism(
        &[
            "--json",
            "run",
            &dir_arg,
            "hello",
            "--backend",
            "cpu",
            "--quantization",
            "float",
            "--max-tokens",
            "2",
            "--temperature",
            "0",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(local_run.code, EXIT_SUCCESS, "stderr: {}", local_run.stderr);
    let local_run_dto: RunJsonOutputDto = serde_json::from_str(&local_run.stdout)?;
    assert_eq!(local_run_dto.route, "in_process");
    assert_eq!(local_run_dto.model, "tiny-pack-src");
    assert!(local_run_dto.completion_tokens > 0);

    Ok(())
}

#[tokio::test]
async fn cli_monochrome_bw_layout_and_no_color_contract() -> TestResult {
    let on = MonoStyle::new(true);
    let off = MonoStyle::new(false);
    assert!(on.is_enabled());
    assert!(!off.is_enabled());

    let badges = [
        on.status_badge(EngineRuntimeStatus::Ready),
        on.status_badge(EngineRuntimeStatus::Starting),
        on.status_badge(EngineRuntimeStatus::Sleeping),
        on.status_badge(EngineRuntimeStatus::Failed),
        on.dispatchable_badge(true),
        on.dispatchable_badge(false),
        on.error_prefix(),
    ];
    for badge in badges {
        for forbidden in ["\x1b[3", "\x1b[4", "\x1b[9", "\x1b[10"] {
            assert!(
                !badge.contains(forbidden),
                "chromatic ANSI code '{forbidden}' forbidden by B&W spec: {badge:?}"
            );
        }
    }

    let table = render_table(
        &["MODEL", "MEM"],
        &[
            vec![on.bold("qwen3"), format_bytes(2048)],
            vec![on.dim("embed"), format_bytes(1_048_576)],
        ],
        &[false, true],
        on,
    );
    let lines: Vec<&str> = table.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(visible_width(lines[0]), visible_width(lines[2]));
    assert_eq!(visible_width(lines[1]), visible_width(lines[3]));
    assert!(table.contains("2.0 KiB"));
    assert!(table.contains("1.0 MiB"));

    // CliContext::style disables ANSI whenever json=true
    let mut json_ctx = default_test_ctx(false, None);
    json_ctx.use_ansi = true;
    json_ctx.json = true;
    assert!(!json_ctx.style().is_enabled());

    // Live human-readable CLI output with NO_COLOR=1 and --no-color must contain zero CSI sequences.
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("bw-model");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    let pool = load_tiny_pool(&model_dir, "bw-qwen")?;
    let (base_url, server_handle) = spawn_router_server(AppState::new(pool, 4, 16, 5_000)).await?;

    let status_plain = run_prism(
        &["--host", &base_url, "status"],
        &[("NO_COLOR", "1")],
        None,
    )
    .await?;
    assert_eq!(status_plain.code, EXIT_SUCCESS, "stderr: {}", status_plain.stderr);
    assert!(!status_plain.stdout.contains("\x1b["));
    assert!(status_plain.stdout.contains("prism"));
    assert!(status_plain.stdout.contains("healthy"));

    let ps_plain = run_prism(
        &["--host", &base_url, "--no-color", "ps"],
        &[],
        None,
    )
    .await?;
    assert_eq!(ps_plain.code, EXIT_SUCCESS, "stderr: {}", ps_plain.stderr);
    assert!(!ps_plain.stdout.contains("\x1b["));
    assert!(ps_plain.stdout.contains("MODEL"));
    assert!(ps_plain.stdout.contains("bw-qwen"));

    server_handle.abort();
    Ok(())
}

#[tokio::test]
async fn cli_bench_modes_multiturn_long_context_concurrent_and_kv_dtype() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("bench-modes-model");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    let cfg_path = model_dir.join("config.json");
    let cfg_raw = std::fs::read_to_string(&cfg_path)?;
    std::fs::write(
        &cfg_path,
        cfg_raw.replace("\"max_position_embeddings\": 128", "\"max_position_embeddings\": 2048"),
    )?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = std::sync::Arc::new(prism_engine::runtime::pool::ModelPool::new(
        dev,
        prism_protocol::HardwareConfig::default(),
    ));
    let st = pool.load_model(
        prism_protocol::ModelSpec {
            id: "bench-qwen".to_owned(),
            aliases: Vec::new(),
            path: model_dir.to_string_lossy().into_owned(),
            task: prism_protocol::ModelTaskKind::Chat,
            quantization: prism_protocol::QuantizationMode::Float,
            kv_cache_dtype: prism_protocol::KvCacheDtype::Fp16,
            residency: prism_protocol::ResidencyMode::Always,
            max_context_len: 2048,
            sla_min_kv_tokens: 2048,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        },
        None,
    );
    if st.runtime_status != EngineRuntimeStatus::Ready {
        return Err(format!("model load failed: {}", st.message).into());
    }
    let (base_url, server_handle) = spawn_router_server(AppState::new(pool, 4, 16, 5_000)).await?;

    // 1. Multi-turn with --reuse-prefix: monotonic prompt growth and monotonic cached_tokens prefix hits.
    let mt_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "bench",
            "bench-qwen",
            "--mode",
            "multi-turn",
            "--turns",
            "3",
            "--reuse-prefix",
            "--max-tokens",
            "4",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(mt_out.code, EXIT_SUCCESS, "stderr: {}", mt_out.stderr);
    let mt_dto: BenchReportDto = parse_json_ctx("bench_multi_turn", &mt_out.stdout)?;
    assert_eq!(mt_dto.route, "http");
    assert_eq!(mt_dto.mode, "multi-turn");
    assert_eq!(mt_dto.runs, 3);
    assert_eq!(mt_dto.samples.len(), 3);
    assert!(mt_dto.samples[0].prompt_tokens < mt_dto.samples[1].prompt_tokens);
    assert!(mt_dto.samples[1].prompt_tokens < mt_dto.samples[2].prompt_tokens);
    assert_eq!(mt_dto.samples[0].cached_tokens, 0);
    assert!(mt_dto.samples[1].cached_tokens > 0);
    assert!(mt_dto.samples[2].cached_tokens > mt_dto.samples[1].cached_tokens);
    assert!(mt_dto.avg_prefix_hit_ratio > 0.0);
    assert!(mt_dto.p50_ttft_ms >= 0.0 && mt_dto.p99_ttft_ms >= mt_dto.p95_ttft_ms);
    assert!(mt_dto.p95_tpot_ms >= 0.0 && mt_dto.p99_tpot_ms >= mt_dto.p95_tpot_ms);
    assert!(mt_dto.total_throughput_tok_s.is_finite());

    // 2. Long-context sweep (--context-lens 16,32): monotonic prompt_tokens across sweep points.
    let lc_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "bench",
            "bench-qwen",
            "--mode",
            "long-context",
            "--context-lens",
            "16,32",
            "--max-tokens",
            "2",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(lc_out.code, EXIT_SUCCESS, "stderr: {}", lc_out.stderr);
    let lc_dto: BenchReportDto = parse_json_ctx("bench_long_context", &lc_out.stdout)?;
    assert_eq!(lc_dto.mode, "long-context");
    assert_eq!(lc_dto.runs, 2);
    assert_eq!(lc_dto.samples.len(), 2);
    assert!(lc_dto.samples[0].prompt_tokens < lc_dto.samples[1].prompt_tokens);

    // 3. Concurrent HTTP fan-out.
    let conc_out = run_prism(
        &[
            "--host",
            &base_url,
            "--json",
            "bench",
            "bench-qwen",
            "--mode",
            "concurrent",
            "--concurrency",
            "2",
            "--runs",
            "4",
            "--prompt-len",
            "8",
            "--max-tokens",
            "2",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(conc_out.code, EXIT_SUCCESS, "stderr: {}", conc_out.stderr);
    let conc_dto: BenchReportDto = parse_json_ctx("bench_concurrent", &conc_out.stdout)?;
    assert_eq!(conc_dto.mode, "concurrent");
    assert_eq!(conc_dto.concurrency, 2);
    assert_eq!(conc_dto.runs, 4);
    assert_eq!(conc_dto.samples.len(), 4);
    assert!(conc_dto.total_throughput_tok_s > 0.0);

    // 4. Local in-process multi-turn with --kv-cache-dtype fp8.
    let dir_arg = model_dir.to_string_lossy().into_owned();
    let local_out = run_prism(
        &[
            "--json",
            "bench",
            &dir_arg,
            "--mode",
            "multi-turn",
            "--turns",
            "2",
            "--reuse-prefix",
            "--kv-cache-dtype",
            "fp8",
            "--backend",
            "cpu",
            "--quantization",
            "float",
            "--prompt-len",
            "8",
            "--max-tokens",
            "2",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(local_out.code, EXIT_SUCCESS, "stderr: {}", local_out.stderr);
    let local_dto: BenchReportDto = parse_json_ctx("bench_local_fp8", &local_out.stdout)?;
    assert_eq!(local_dto.route, "in_process");
    assert_eq!(local_dto.mode, "multi-turn");
    assert_eq!(local_dto.samples.len(), 2);
    assert!(local_dto.samples[1].cached_tokens > 0);

    // 5. Usage errors fail fast with exit code 2.
    let bad_turns = run_prism(
        &["--host", &base_url, "bench", "bench-qwen", "--turns", "0"],
        &[],
        None,
    )
    .await?;
    assert_eq!(bad_turns.code, EXIT_USAGE_ERROR);

    let bad_lens = run_prism(
        &[
            "--host",
            &base_url,
            "bench",
            "bench-qwen",
            "--mode",
            "long-context",
            "--context-lens",
            "0,16",
        ],
        &[],
        None,
    )
    .await?;
    assert_eq!(bad_lens.code, EXIT_USAGE_ERROR);

    server_handle.abort();
    Ok(())
}
