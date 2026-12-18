//! Declarative server configuration domain models (`engine.toml` schema & CLI resolve plan).

#![expect(clippy::disallowed_macros)]

use std::path::PathBuf;

use prism_protocol::{
    AccelBackend, ApiKeyRole, CacheConfig, EnterpriseConfig, HardwareConfig, ModelSpec,
    ModelTaskKind, QuantizationMode, ResidencyMode, RunMode, ServerConfig, WorkerIsolation,
};
use serde::{Deserialize, Serialize};

/// Compatibility wrapper supporting both `[[models]]` array-of-tables and `[models]` single table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ModelsSection {
    Many(Vec<ModelSpec>),
    One(ModelSpec),
}

impl Default for ModelsSection {
    fn default() -> Self {
        Self::Many(Vec::new())
    }
}

impl ModelsSection {
    #[must_use]
    pub fn into_vec(self) -> Vec<ModelSpec> {
        match self {
            Self::Many(v) => v,
            Self::One(m) => vec![m],
        }
    }
}

/// Top-level standalone `engine.toml` schema (strictly rejects unknown top-level keys).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineConfigDoc {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub hardware: HardwareConfig,
    #[serde(default)]
    pub models: ModelsSection,
    #[serde(default)]
    pub enterprise: EnterpriseConfig,
    #[serde(default)]
    pub cache: CacheConfig,
}

/// Normalized TOML configuration parse result retaining whether `hardware.hal_plugin_dir` was explicitly set.
#[derive(Debug, Clone)]
pub struct ParsedEngineToml {
    pub server: ServerConfig,
    pub hardware: HardwareConfig,
    pub explicit_hal_plugin_dir: Option<PathBuf>,
    pub models: Vec<ModelSpec>,
    pub enterprise: EnterpriseConfig,
    pub cache: CacheConfig,
}

/// Raw CLI overrides passed to `prism serve`.
#[derive(Debug, Clone)]
pub struct ServeCliArgs {
    pub tcp: Option<String>,
    pub served_model_name: Option<String>,
    pub backend: Option<String>,
    pub max_model_len: Option<u32>,
    pub max_concurrency: Option<usize>,
    pub model_dir: Option<PathBuf>,
    pub prism: Option<PathBuf>,
    pub task: Option<String>,
    pub quantization: Option<String>,
    pub hal_plugin_dir: Option<PathBuf>,
    pub prism_cache_dir: Option<PathBuf>,
    pub prism_max_disk_gb: Option<u64>,
    pub mode: Option<String>,
    pub cors_origins: Vec<String>,
}

/// Merged runtime serving plan produced by combining `engine.toml` and CLI flags.
#[derive(Debug, Clone)]
pub struct ResolvedServePlan {
    pub server: ServerConfig,
    pub hardware: HardwareConfig,
    pub hal_plugin_dir: Option<PathBuf>,
    pub max_concurrency: usize,
    pub run_mode: RunMode,
    pub models: Vec<(ModelSpec, Option<PathBuf>)>,
    pub enterprise: EnterpriseConfig,
    pub cache: CacheConfig,
}

/// Sanitized model entry summary for `check-config` diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema, utoipa::ToSchema)]
pub struct ConfigModelSummary {
    pub id: String,
    pub aliases: Vec<String>,
    pub task: ModelTaskKind,
    pub quantization: QuantizationMode,
    pub residency: ResidencyMode,
    pub max_context_len: u32,
}

/// Sanitized API key entry summary (masks full SHA-256 digest and never holds plaintext keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema, utoipa::ToSchema)]
pub struct SanitizedApiKeySummary {
    pub scope: String,
    pub role: ApiKeyRole,
    pub key_sha256_prefix: String,
    pub rpm_limit: u32,
    pub tpm_limit: u64,
    pub max_concurrency: u32,
    pub daily_token_limit: u64,
}

/// Redacted `check-config` validation output emitted for standalone ops inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema, utoipa::ToSchema)]
pub struct ConfigCheckReport {
    pub engine_version: String,
    pub format_version: u32,
    pub listen: String,
    pub accel_backend: AccelBackend,
    pub worker_isolation: WorkerIsolation,
    pub hal_plugin_dir: String,
    pub explicit_hal_plugin_dir: Option<String>,
    pub audit_headers: bool,
    pub pii_redaction: bool,
    pub exact_cache_mb: u64,
    pub vegas_ttft_control: bool,
    pub batch_dir_configured: bool,
    pub spillover_enabled: bool,
    pub spillover_base_url_configured: bool,
    pub spillover_api_key_env_configured: bool,
    pub cache: CacheConfig,
    pub api_keys: Vec<SanitizedApiKeySummary>,
    pub models: Vec<ConfigModelSummary>,
}
