//! Server configuration loader port, CLI flag parsers, HAL search ordering, and sanitized report builder.

use std::path::{Path, PathBuf};

use prism_protocol::{
    AccelBackend, CacheConfig, DEFAULT_HAL_PLUGIN_DIR, EnterpriseConfig, HardwareConfig,
    KvCacheDtype, ModelDefaults, ModelSpec, ModelTaskKind, PRISM_ENGINE_VERSION,
    PRISM_FORMAT_VERSION, QuantizationMode, ResidencyMode, RunMode, ServerConfig,
};

use crate::domain::{
    ConfigCheckReport, ConfigModelSummary, ParsedEngineToml, ResolvedServePlan,
    SanitizedApiKeySummary, ServeCliArgs, ServerError,
};

/// Port abstraction for loading and parsing declarative `engine.toml` documents.
pub trait ServerConfigLoader: Send + Sync {
    fn load_from_str(&self, raw: &str) -> Result<ParsedEngineToml, ServerError>;
    fn load_from_file(&self, path: &Path) -> Result<ParsedEngineToml, ServerError>;
}

/// Builds a secret-free diagnostic summary of a parsed `engine.toml`.
#[must_use]
pub fn build_sanitized_config_report(parsed: &ParsedEngineToml) -> ConfigCheckReport {
    let api_keys = parsed
        .enterprise
        .api_keys
        .iter()
        .map(|k| {
            let trimmed = k.key_sha256.trim();
            let prefix = if trimmed.len() >= 8 {
                format!("{}...", &trimmed[..8])
            } else if trimmed.is_empty() {
                "<empty>".to_owned()
            } else {
                "<malformed>".to_owned()
            };
            SanitizedApiKeySummary {
                scope: k.scope.clone(),
                role: k.role,
                key_sha256_prefix: prefix,
                rpm_limit: k.rpm_limit,
                tpm_limit: k.tpm_limit,
                max_concurrency: k.max_concurrency,
                daily_token_limit: k.daily_token_limit,
            }
        })
        .collect();

    let models = parsed
        .models
        .iter()
        .map(|m| ConfigModelSummary {
            id: m.id.clone(),
            aliases: m.aliases.clone(),
            task: m.task,
            quantization: m.quantization,
            residency: m.residency,
            max_context_len: m.max_context_len,
        })
        .collect();

    ConfigCheckReport {
        engine_version: PRISM_ENGINE_VERSION.to_owned(),
        format_version: PRISM_FORMAT_VERSION,
        listen: parsed.server.listen.clone(),
        accel_backend: parsed.hardware.accel_backend,
        worker_isolation: parsed.hardware.worker_isolation,
        hal_plugin_dir: parsed.hardware.hal_plugin_dir.clone(),
        explicit_hal_plugin_dir: parsed
            .explicit_hal_plugin_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        audit_headers: parsed.enterprise.audit_headers,
        pii_redaction: parsed.enterprise.pii_redaction,
        exact_cache_mb: parsed.enterprise.exact_cache_mb,
        vegas_ttft_control: parsed.enterprise.vegas_ttft_control,
        batch_dir_configured: parsed.enterprise.normalized_batch_dir().is_some(),
        spillover_enabled: parsed.enterprise.spillover.enabled,
        spillover_base_url_configured: !parsed.enterprise.spillover.base_url.trim().is_empty(),
        spillover_api_key_env_configured: !parsed
            .enterprise
            .spillover
            .api_key_env
            .trim()
            .is_empty(),
        cache: parsed.cache,
        api_keys,
        models,
    }
}

pub fn parse_run_mode(raw: &str) -> Result<RunMode, ServerError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "online" | "online-serve" | "online_serve" => Ok(RunMode::OnlineServe),
        "offline-batch" | "offline_batch" => Ok(RunMode::OfflineBatch),
        other => Err(ServerError::Config(format!(
            "unsupported --mode '{other}' (expected online or offline-batch)"
        ))),
    }
}

pub fn parse_backend(raw: &str) -> Result<AccelBackend, ServerError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(AccelBackend::Auto),
        "metal" => Ok(AccelBackend::Metal),
        "cuda" => Ok(AccelBackend::Cuda),
        "rocm" => Ok(AccelBackend::Rocm),
        "cann" => Ok(AccelBackend::Cann),
        "vulkan" => Ok(AccelBackend::Vulkan),
        "cpu" => Ok(AccelBackend::Cpu),
        other => Err(ServerError::Config(format!(
            "unsupported --backend '{other}' (expected one of: auto, metal, cuda, rocm, cann, vulkan, cpu)"
        ))),
    }
}

pub fn parse_quantization(raw: &str) -> Result<QuantizationMode, ServerError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(QuantizationMode::Auto),
        "float" | "f32" | "fp16" | "bf16" => Ok(QuantizationMode::Float),
        "w8" | "w8a16" => Ok(QuantizationMode::W8a16),
        "w8_hadamard" | "w8_hadamard_auto" => Ok(QuantizationMode::W8HadamardAuto),
        "fp8" | "fp8_native" => Ok(QuantizationMode::Fp8Native),
        "w4" | "w4_hadamard" => Ok(QuantizationMode::W4Hadamard),
        "nvfp4" | "nvfp4_native" => Ok(QuantizationMode::Nvfp4Native),
        "gguf_native" | "gguf" => Ok(QuantizationMode::GgufNative),
        other => Err(ServerError::Config(format!(
            "unsupported --quantization '{other}' (expected auto, float, w8a16, w8_hadamard_auto, fp8_native, w4_hadamard, nvfp4_native, gguf_native)"
        ))),
    }
}

pub fn parse_task(raw: &str) -> Result<ModelTaskKind, ServerError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "chat" | "causal" | "generation" => Ok(ModelTaskKind::Chat),
        "chat_multimodal" | "multimodal" | "vlm" => Ok(ModelTaskKind::ChatMultimodal),
        "embedding" | "embed" => Ok(ModelTaskKind::Embedding),
        "rerank" | "reranker" => Ok(ModelTaskKind::Rerank),
        other => Err(ServerError::Config(format!(
            "unsupported --task '{other}' (expected chat, chat_multimodal, embedding, or rerank)"
        ))),
    }
}

#[must_use]
pub fn hal_plugin_filename(backend: AccelBackend) -> Option<&'static str> {
    let suffix = match backend {
        AccelBackend::Cuda => "cuda",
        AccelBackend::Rocm => "rocm",
        AccelBackend::Cann => "cann",
        AccelBackend::Vulkan => "vulkan",
        AccelBackend::Auto | AccelBackend::Metal | AccelBackend::Cpu => return None,
    };
    Some(if cfg!(target_os = "windows") {
        match suffix {
            "cuda" => "prism_hal_cuda.dll",
            "rocm" => "prism_hal_rocm.dll",
            "cann" => "prism_hal_cann.dll",
            _ => "prism_hal_vulkan.dll",
        }
    } else if cfg!(target_os = "macos") {
        match suffix {
            "cuda" => "libprism_hal_cuda.dylib",
            "rocm" => "libprism_hal_rocm.dylib",
            "cann" => "libprism_hal_cann.dylib",
            _ => "libprism_hal_vulkan.dylib",
        }
    } else {
        match suffix {
            "cuda" => "libprism_hal_cuda.so",
            "rocm" => "libprism_hal_rocm.so",
            "cann" => "libprism_hal_cann.so",
            _ => "libprism_hal_vulkan.so",
        }
    })
}

#[must_use]
pub fn dir_contains_hal_plugin(dir: &Path, backend: AccelBackend) -> bool {
    if !dir.is_dir() {
        return false;
    }
    match backend {
        AccelBackend::Auto => [
            AccelBackend::Cuda,
            AccelBackend::Rocm,
            AccelBackend::Cann,
            AccelBackend::Vulkan,
        ]
        .into_iter()
        .filter_map(hal_plugin_filename)
        .any(|fname| dir.join(fname).is_file()),
        other => hal_plugin_filename(other).is_some_and(|fname| dir.join(fname).is_file()),
    }
}

/// Resolves HAL plugin directory precedence:
/// 1. Explicit `--hal-plugin-dir` CLI flag
/// 2. Explicit `hardware.hal_plugin_dir` from `engine.toml`
/// 3. Default standalone search order: executable sibling dir -> `PRISM_HAL_DIR` -> `/usr/lib/prism-infer/hal`
#[must_use]
pub fn resolve_hal_plugin_dir(
    cli_dir: Option<&Path>,
    config_dir: Option<&Path>,
    exe_dir: Option<&Path>,
    env_dir: Option<&Path>,
    default_system_dir: &Path,
    backend: AccelBackend,
) -> Option<PathBuf> {
    if let Some(dir) = cli_dir.filter(|p| !p.as_os_str().is_empty()) {
        return Some(dir.to_path_buf());
    }
    if let Some(dir) = config_dir.filter(|p| !p.as_os_str().is_empty()) {
        return Some(dir.to_path_buf());
    }
    let candidates: Vec<PathBuf> = [exe_dir, env_dir, Some(default_system_dir)]
        .into_iter()
        .flatten()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .collect();
    if let Some(with_plugin) = candidates
        .iter()
        .find(|dir| dir_contains_hal_plugin(dir, backend))
    {
        return Some(with_plugin.clone());
    }
    candidates.into_iter().find(|dir| dir.is_dir())
}

#[must_use]
pub fn build_cli_model_spec(
    model_dir: &Path,
    served_model_name: Option<String>,
    task: ModelTaskKind,
    quantization: QuantizationMode,
    max_model_len: u32,
) -> ModelSpec {
    let model_id = served_model_name.unwrap_or_else(|| {
        model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("default")
            .to_owned()
    });
    ModelSpec {
        id: model_id,
        aliases: Vec::new(),
        path: model_dir.to_string_lossy().into_owned(),
        task,
        quantization,
        kv_cache_dtype: KvCacheDtype::default(),
        residency: ResidencyMode::Always,
        max_context_len: max_model_len,
        sla_min_kv_tokens: max_model_len,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 250,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: ModelDefaults::default(),
    }
}

/// Resolves optional `engine.toml` path for `prism serve`.
///
/// Precedence:
/// 1. Explicit `--config <PATH>` -> `Some((path, false))`
/// 2. `--no-auto-config` -> `None` (prevents host `./engine.toml` from polluting managed instances)
/// 3. `./engine.toml` if present in `cwd` -> `Some((cwd/engine.toml, true))`
#[must_use]
pub fn resolve_auto_config_path(
    explicit_config: Option<&Path>,
    no_auto_config: bool,
    cwd: &Path,
) -> Option<(PathBuf, bool)> {
    if let Some(cfg) = explicit_config {
        return Some((cfg.to_path_buf(), false));
    }
    if no_auto_config {
        return None;
    }
    let candidate = cwd.join("engine.toml");
    candidate.is_file().then_some((candidate, true))
}

pub fn resolve_serve_plan(
    cli: ServeCliArgs,
    cfg: Option<ParsedEngineToml>,
    exe_dir: Option<&Path>,
    env_hal_dir: Option<&Path>,
) -> Result<ResolvedServePlan, ServerError> {
    let (mut server, mut hardware, cfg_hal_dir, mut raw_models, enterprise, cache) = match cfg {
        Some(c) => (
            c.server,
            c.hardware,
            c.explicit_hal_plugin_dir,
            c.models,
            c.enterprise,
            c.cache,
        ),
        None => (
            ServerConfig::default(),
            HardwareConfig::default(),
            None,
            Vec::new(),
            EnterpriseConfig::default(),
            CacheConfig::default(),
        ),
    };

    if let Some(tcp) = cli.tcp.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        server.listen = tcp.to_owned();
    } else if server.listen.trim().is_empty() {
        server.listen = "127.0.0.1:18100".to_owned();
    }
    for origin in &cli.cors_origins {
        let clean = origin.trim().trim_end_matches('/');
        if !clean.is_empty()
            && !server
                .cors_allowed_origins
                .iter()
                .any(|existing| existing.trim().trim_end_matches('/').eq_ignore_ascii_case(clean))
        {
            server.cors_allowed_origins.push(clean.to_owned());
        }
    }

    if let Some(backend_raw) = &cli.backend {
        hardware.accel_backend = parse_backend(backend_raw)?;
    }
    if let Some(cdir) = &cli.prism_cache_dir {
        hardware.prism_cache_dir = cdir.to_string_lossy().into_owned();
    }
    if let Some(max_gb) = cli.prism_max_disk_gb {
        hardware.prism_max_disk_gb = max_gb;
    }

    let resolved_hal = resolve_hal_plugin_dir(
        cli.hal_plugin_dir.as_deref(),
        cfg_hal_dir.as_deref(),
        exe_dir,
        env_hal_dir,
        Path::new(DEFAULT_HAL_PLUGIN_DIR),
        hardware.accel_backend,
    );
    if let Some(dir) = &resolved_hal {
        hardware.hal_plugin_dir = dir.to_string_lossy().into_owned();
    }

    let cli_task = cli.task.as_deref().map(parse_task).transpose()?;
    let cli_quant = cli
        .quantization
        .as_deref()
        .map(parse_quantization)
        .transpose()?;

    let mut models: Vec<(ModelSpec, Option<PathBuf>)> =
        raw_models.drain(..).map(|m| (m, None)).collect();

    if let Some(dir) = cli.model_dir {
        let target_idx = if let Some(name) = &cli.served_model_name {
            models.iter().position(|(m, _)| &m.id == name)
        } else if models.len() == 1 {
            Some(0)
        } else {
            None
        };

        if let Some(idx) = target_idx {
            let (spec, prism_ov) = &mut models[idx];
            if let Some(name) = cli.served_model_name {
                spec.id = name;
            }
            spec.path = dir.to_string_lossy().into_owned();
            if let Some(t) = cli_task {
                spec.task = t;
            }
            if let Some(q) = cli_quant {
                spec.quantization = q;
            }
            if let Some(ctx) = cli.max_model_len {
                spec.max_context_len = ctx;
                spec.sla_min_kv_tokens = ctx;
            }
            if cli.prism.is_some() {
                *prism_ov = cli.prism;
            }
        } else {
            let spec = build_cli_model_spec(
                &dir,
                cli.served_model_name,
                cli_task.unwrap_or(ModelTaskKind::Chat),
                cli_quant.unwrap_or(QuantizationMode::Auto),
                cli.max_model_len.unwrap_or(0),
            );
            models.push((spec, cli.prism));
        }
    } else if !models.is_empty() {
        let target_idx = if let Some(name) = &cli.served_model_name {
            models
                .iter()
                .position(|(m, _)| &m.id == name)
                .or_else(|| (models.len() == 1).then_some(0))
        } else if models.len() == 1 {
            Some(0)
        } else {
            None
        };
        if let Some(idx) = target_idx {
            let (spec, prism_ov) = &mut models[idx];
            if let Some(name) = cli.served_model_name {
                spec.id = name;
            }
            if let Some(t) = cli_task {
                spec.task = t;
            }
            if let Some(q) = cli_quant {
                spec.quantization = q;
            }
            if let Some(ctx) = cli.max_model_len {
                spec.max_context_len = ctx;
                spec.sla_min_kv_tokens = ctx;
            }
            if cli.prism.is_some() {
                *prism_ov = cli.prism;
            }
        }
    }

    let run_mode = cli
        .mode
        .as_deref()
        .map(parse_run_mode)
        .transpose()?
        .unwrap_or(RunMode::OnlineServe);

    Ok(ResolvedServePlan {
        server,
        hardware,
        hal_plugin_dir: resolved_hal,
        max_concurrency: cli.max_concurrency.unwrap_or(8).max(1),
        run_mode,
        models,
        enterprise,
        cache,
    })
}

#[cfg(test)]
mod tests {
    use prism_protocol::{CacheConfig, DefaultSaltPolicy, EnterpriseConfig, HardwareConfig, ServerConfig};

    use super::build_sanitized_config_report;
    use crate::domain::ParsedEngineToml;

    #[test]
    fn sanitized_config_report_includes_cache_default_salt_policy()
    -> Result<(), Box<dyn std::error::Error>> {
        let parsed = ParsedEngineToml {
            server: ServerConfig::default(),
            hardware: HardwareConfig::default(),
            explicit_hal_plugin_dir: None,
            models: Vec::new(),
            enterprise: EnterpriseConfig::default(),
            cache: CacheConfig {
                default_salt_policy: DefaultSaltPolicy::ApiKeyScoped,
            },
        };
        let report = build_sanitized_config_report(&parsed);
        assert_eq!(report.cache.default_salt_policy, DefaultSaltPolicy::ApiKeyScoped);
        let json = serde_json::to_value(&report)?;
        assert_eq!(json["cache"]["default_salt_policy"].as_str(), Some("api_key_scoped"));
        Ok(())
    }
}
