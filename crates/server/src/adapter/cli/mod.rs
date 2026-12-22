//! Unified `prism` CLI subcommand router, hybrid local/HTTP dispatch, and context wiring.

pub mod bench;
pub mod client;
pub mod client_dto;
pub mod doctor;
pub mod format;
pub mod local_models;
pub mod manage;
pub mod pull_cli;
pub mod repl;
pub mod retrieval;
pub mod run;

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, ValueEnum};
use prism_engine::facade::InProcessEngine;
use prism_protocol::{
    AccelBackend, DEFAULT_HAL_PLUGIN_DIR, EngineRuntimeStatus, HardwareConfig, KvCacheDtype, ModelTaskKind,
    QuantizationMode, ServerConfig,
};

use crate::app::config::{build_cli_model_spec, resolve_hal_plugin_dir};
use crate::domain::ServerError;

use self::client::PrismHttpClient;
use self::format::MonoStyle;

pub const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 300;
const EXIT_SUCCESS_CODE: u8 = 0;
const EXIT_RUNTIME_ERROR_CODE: u8 = 1;
const EXIT_USAGE_ERROR_CODE: u8 = 2;
const EXIT_INTERRUPTED_CODE: u8 = 130;

/// Standardized CLI exit codes (`0` ok, `1` runtime/API error, `2` usage error, `130` Ctrl-C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliExitCode {
    Success,
    RuntimeError,
    UsageError,
    Interrupted,
}

impl CliExitCode {
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Success => EXIT_SUCCESS_CODE,
            Self::RuntimeError => EXIT_RUNTIME_ERROR_CODE,
            Self::UsageError => EXIT_USAGE_ERROR_CODE,
            Self::Interrupted => EXIT_INTERRUPTED_CODE,
        }
    }

    #[must_use]
    pub fn as_exit_code(self) -> ExitCode {
        ExitCode::from(self.code())
    }
}

/// Typed CLI execution error carrying standardized exit code semantics.
#[derive(Debug)]
pub struct CliError {
    pub code: CliExitCode,
    pub message: String,
}

impl CliError {
    #[must_use]
    pub fn runtime(message: impl Into<String>) -> Self {
        Self {
            code: CliExitCode::RuntimeError,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn usage(message: impl Into<String>) -> Self {
        Self {
            code: CliExitCode::UsageError,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn interrupted(message: impl Into<String>) -> Self {
        Self {
            code: CliExitCode::Interrupted,
            message: message.into(),
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

impl From<ServerError> for CliError {
    fn from(err: ServerError) -> Self {
        Self::runtime(err.to_string())
    }
}

impl From<prism_engine::error::InferError> for CliError {
    fn from(err: prism_engine::error::InferError) -> Self {
        Self::runtime(err.to_string())
    }
}

impl From<prism_hal::HalError> for CliError {
    fn from(err: prism_hal::HalError) -> Self {
        Self::runtime(err.to_string())
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::runtime(err.to_string())
    }
}

impl From<serde_json::Error> for CliError {
    fn from(err: serde_json::Error) -> Self {
        Self::runtime(err.to_string())
    }
}

impl From<reqwest::Error> for CliError {
    fn from(err: reqwest::Error) -> Self {
        Self::runtime(err.to_string())
    }
}

/// Immutable runtime context injected strictly from `main.rs` CLI flags and bootstrap env vars.
#[derive(Debug, Clone)]
pub struct CliContext {
    pub host: String,
    pub explicit_host: bool,
    pub api_key: Option<String>,
    pub json: bool,
    pub use_ansi: bool,
    pub timeout_secs: u64,
    pub hal_plugin_dir: Option<PathBuf>,
    pub exe_dir: Option<PathBuf>,
    pub env_hal_dir: Option<PathBuf>,
    pub env_vram_budget_mb: Option<u64>,
    pub env_pinned_ram_budget_mb: Option<u64>,
    pub env_allow_degraded_offload: bool,
    pub hf_token: Option<String>,
    pub modelscope_token: Option<String>,
}

impl CliContext {
    #[must_use]
    pub const fn style(&self) -> MonoStyle {
        MonoStyle::new(self.use_ansi && !self.json)
    }

    #[must_use]
    pub fn default_host() -> String {
        Self::normalize_host(&ServerConfig::default().listen)
    }

    #[must_use]
    pub fn normalize_host(raw: &str) -> String {
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return format!("http://{}", ServerConfig::default().listen);
        }
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            trimmed.to_owned()
        } else {
            format!("http://{trimmed}")
        }
    }

    #[must_use]
    pub fn effective_hal_dir(&self, backend: AccelBackend) -> Option<PathBuf> {
        resolve_hal_plugin_dir(
            self.hal_plugin_dir.as_deref(),
            None,
            self.exe_dir.as_deref(),
            self.env_hal_dir.as_deref(),
            Path::new(DEFAULT_HAL_PLUGIN_DIR),
            backend,
        )
    }

    pub fn http_client(&self) -> Result<PrismHttpClient, CliError> {
        PrismHttpClient::new(
            self.host.clone(),
            self.api_key.clone(),
            self.timeout_secs.max(1),
        )
    }

    /// Hybrid route resolution:
    /// 1. Explicit `--host` / `--remote` / `PRISM_HOST` -> always HTTP.
    /// 2. Existing local `.gguf` / `.prism` / `.safetensors` path (or directory) -> `InProcessEngine`.
    /// 3. Otherwise -> HTTP targeting `self.host` (default `http://127.0.0.1:18100`).
    #[must_use]
    pub fn resolve_target(&self, target: &str) -> ResolvedTarget {
        if !self.explicit_host
            && let Some(local) = detect_local_model_path(Path::new(target))
        {
            return ResolvedTarget::InProcess(local);
        }
        ResolvedTarget::Http {
            model_id: target.to_owned(),
            base_url: self.host.clone(),
        }
    }

    /// Initializes an [`InProcessEngine`] and loads a single local model artifact with explicit KV dtype.
    pub fn init_in_process_with_kv_dtype(
        &self,
        local: &LocalModelTarget,
        backend: AccelBackend,
        task: ModelTaskKind,
        quantization: QuantizationMode,
        kv_cache_dtype: KvCacheDtype,
        max_model_len: Option<u32>,
    ) -> Result<(InProcessEngine, String), CliError> {
        let hal_dir = self.effective_hal_dir(backend);
        let mut hardware = HardwareConfig {
            accel_backend: backend,
            ..HardwareConfig::default()
        };
        if let Some(mb) = self.env_vram_budget_mb.filter(|&mb| mb > 0) {
            hardware.vram_budget_mb = Some(mb);
        }
        if let Some(mb) = self.env_pinned_ram_budget_mb {
            hardware.pinned_ram_budget_mb = Some(mb);
        }
        let allow_degraded = self.env_allow_degraded_offload;
        if let Some(dir) = hal_dir {
            hardware.hal_plugin_dir = dir.to_string_lossy().into_owned();
        }
        let engine = if allow_degraded {
            InProcessEngine::initialize_with_run_mode(
                hardware,
                prism_protocol::EnterpriseConfig::default(),
                prism_protocol::RunMode::OfflineBatch,
            )?
        } else {
            InProcessEngine::initialize(hardware)?
        };
        let mut spec = build_cli_model_spec(
            &local.model_path,
            Some(local.model_id.clone()),
            task,
            quantization,
            max_model_len.unwrap_or(0),
        );
        spec.kv_cache_dtype = kv_cache_dtype;
        if allow_degraded {
            spec.hard_fuse_tpot_ms = spec.hard_fuse_tpot_ms.max(2_000);
        }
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

    /// Initializes an [`InProcessEngine`] and loads a single local model artifact.
    pub fn init_in_process(
        &self,
        local: &LocalModelTarget,
        backend: AccelBackend,
        task: ModelTaskKind,
        quantization: QuantizationMode,
        max_model_len: Option<u32>,
    ) -> Result<(InProcessEngine, String), CliError> {
        self.init_in_process_with_kv_dtype(
            local,
            backend,
            task,
            quantization,
            KvCacheDtype::Fp16,
            max_model_len,
        )
    }
}

/// Resolved local artifact path & model identifier for in-process execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalModelTarget {
    pub model_path: PathBuf,
    pub model_id: String,
    pub prism_override: Option<PathBuf>,
}

/// Hybrid execution target for inference/inspection commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedTarget {
    InProcess(LocalModelTarget),
    Http { model_id: String, base_url: String },
}

/// Detects whether `path` refers to an existing local `.gguf`, `.prism`, or Safetensors model.
#[must_use]
pub fn detect_local_model_path(path: &Path) -> Option<LocalModelTarget> {
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("local-model")
            .to_owned();
        return match ext.as_str() {
            "gguf" => Some(LocalModelTarget {
                model_path: path.to_path_buf(),
                model_id: stem,
                prism_override: None,
            }),
            "prism" => Some(LocalModelTarget {
                model_path: path.to_path_buf(),
                model_id: stem,
                prism_override: Some(path.to_path_buf()),
            }),
            "safetensors" => {
                let dir = path.parent().filter(|p| !p.as_os_str().is_empty())?;
                let dir_id = dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(stem.as_str())
                    .to_owned();
                Some(LocalModelTarget {
                    model_path: dir.to_path_buf(),
                    model_id: dir_id,
                    prism_override: None,
                })
            }
            _ => None,
        };
    }

    if path.is_dir() && dir_looks_like_model(path) {
        let model_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("local-model")
            .to_owned();
        return Some(LocalModelTarget {
            model_path: path.to_path_buf(),
            model_id,
            prism_override: None,
        });
    }

    None
}

fn dir_looks_like_model(dir: &Path) -> bool {
    if dir.join("config.json").is_file() {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("gguf")
                        || ext.eq_ignore_ascii_case("prism")
                        || ext.eq_ignore_ascii_case("safetensors")
                })
    })
}

/// KV cache dtype CLI selector shared across `run`, `chat`, and `bench`.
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

/// Shared sampling and execution parameters for `run` and `chat`.
#[derive(Debug, Clone, Args)]
pub struct ChatParamsArgs {
    /// Optional system prompt prepended to conversation messages.
    #[arg(long)]
    pub system: Option<String>,
    /// Sampling temperature.
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Nucleus sampling top-p threshold.
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Top-k sampling limit.
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Min-p sampling threshold.
    #[arg(long)]
    pub min_p: Option<f32>,
    /// Repetition penalty factor.
    #[arg(long, alias = "repetition-penalty")]
    pub repeat_penalty: Option<f32>,
    /// Maximum tokens to generate per response.
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Deterministic RNG seed.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Explicitly enable model thinking/reasoning mode.
    #[arg(long, conflicts_with = "no_think")]
    pub think: bool,
    /// Explicitly disable model thinking/reasoning mode.
    #[arg(long, conflicts_with = "think")]
    pub no_think: bool,
    /// Hardware acceleration backend for local in-process runs (`auto|metal|cuda|rocm|cann|vulkan|cpu`).
    #[arg(long, default_value = "auto")]
    pub backend: String,
    /// Quantization mode for local in-process runs (`auto|float|w8a16|w8_hadamard_auto|fp8_native|w4_hadamard|nvfp4_native|gguf_native`).
    #[arg(long, default_value = "auto")]
    pub quantization: String,
    /// Maximum context length for local in-process runs (0 = auto-fit).
    #[arg(long)]
    pub max_model_len: Option<u32>,
    /// Disable token streaming and print the complete response at once.
    #[arg(long, default_value_t = false)]
    pub no_stream: bool,
    /// Optional Radix prefix-cache isolation salt.
    #[arg(long)]
    pub cache_salt: Option<String>,
    /// Disable L3 NVMe persistence and force volatile zeroization.
    #[arg(long, default_value_t = false)]
    pub no_disk_cache: bool,
    /// Attach one or more local image files (encoded as base64 data URIs).
    #[arg(long = "image", value_name = "PATH")]
    pub images: Vec<PathBuf>,
    /// Attach one or more local audio files (encoded as base64 data URIs).
    #[arg(long = "audio", value_name = "PATH")]
    pub audio: Vec<PathBuf>,
    /// Enforce JSON Schema structured output (file path or inline JSON schema object).
    #[arg(long = "json-schema", value_name = "PATH_OR_JSON")]
    pub json_schema: Option<String>,
    /// KV cache storage dtype for local in-process execution (`fp16`, `fp8`, `int8`).
    #[arg(long = "kv-cache-dtype", value_enum, default_value_t = KvCacheDtypeArg::Fp16)]
    pub kv_cache_dtype: KvCacheDtypeArg,
}

impl ChatParamsArgs {
    #[must_use]
    pub const fn enable_thinking(&self) -> Option<bool> {
        if self.think {
            Some(true)
        } else if self.no_think {
            Some(false)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx(explicit_host: bool) -> CliContext {
        CliContext {
            host: CliContext::default_host(),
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

    #[test]
    fn hybrid_router_respects_explicit_host_and_local_artifacts()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let gguf = tmp.path().join("tiny.gguf");
        std::fs::write(&gguf, b"GGUF")?;
        let prism_file = tmp.path().join("model.prism");
        std::fs::write(&prism_file, b"PRSM")?;
        let st_dir = tmp.path().join("qwen-local");
        std::fs::create_dir_all(&st_dir)?;
        std::fs::write(st_dir.join("config.json"), b"{}")?;

        let gguf_str = gguf.to_string_lossy().into_owned();
        let prism_str = prism_file.to_string_lossy().into_owned();
        let st_str = st_dir.to_string_lossy().into_owned();

        let local_ctx = test_ctx(false);
        assert!(matches!(local_ctx.resolve_target(&gguf_str), ResolvedTarget::InProcess(_)));
        assert!(matches!(local_ctx.resolve_target(&prism_str), ResolvedTarget::InProcess(_)));
        assert!(matches!(local_ctx.resolve_target(&st_str), ResolvedTarget::InProcess(_)));
        assert!(matches!(local_ctx.resolve_target("qwen3-8b"), ResolvedTarget::Http { .. }));

        let remote_ctx = test_ctx(true);
        assert!(matches!(remote_ctx.resolve_target(&gguf_str), ResolvedTarget::Http { .. }));
        Ok(())
    }
}
