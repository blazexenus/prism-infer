#![forbid(unsafe_code)]
#![cfg_attr(feature = "schema", expect(clippy::disallowed_macros))]
//! `prism-infer` zero-IO pure protocol contracts.

use serde::{Deserialize, Serialize};

/// Default system HAL plugin search directory when neither executable sibling dir nor `PRISM_HAL_DIR` provides plugins.
pub const DEFAULT_HAL_PLUGIN_DIR: &str = "/usr/lib/prism-infer/hal";

/// Single source of truth for crate/engine version (inherited from `VERSION` -> `[workspace.package].version`).
pub const PRISM_ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// `.prism` 16KB page-aligned zero-copy weight container format version.
pub const PRISM_FORMAT_VERSION: u32 = 3;

/// Strongly typed version & fingerprint metadata JSON embedded in `.prism` weight packages and disk cache manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PrismArtifactMetaJson {
    #[serde(default = "default_engine_version")]
    pub engine_version: String,
    #[serde(default = "default_prism_format_version")]
    pub format_version: u32,
    pub hal_abi_version: u32,
    pub weight_layout_ver: u32,
    pub hal_arch_tag: String,
    pub source_sha256: String,
    pub quant_scheme: String,
    pub tensor_count: usize,
    pub created_at_unix_ms: u64,
}

/// Hardware acceleration backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AccelBackend {
    #[default]
    Auto,
    Metal,
    Cuda,
    Rocm,
    Cann,
    Vulkan,
    Cpu,
}

impl AccelBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Cann => "cann",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }
}

/// Cross-platform native NPU coprocessor backend identifier (aligned with `PrismCoprocVTable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CoprocBackend {
    AppleAne,
    IntelNpu,
    AmdXdna,
    QualcommQnn,
    ArmEdgeNpu,
    RiscvNpu,
    WindowsMl,
}

impl CoprocBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AppleAne => "apple_ane",
            Self::IntelNpu => "intel_npu",
            Self::AmdXdna => "amd_xdna",
            Self::QualcommQnn => "qualcomm_qnn",
            Self::ArmEdgeNpu => "arm_edge_npu",
            Self::RiscvNpu => "riscv_npu",
            Self::WindowsMl => "windows_ml",
        }
    }
}

/// In-process vs SHM-isolated worker execution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum WorkerIsolation {
    #[default]
    Auto,
    InProcess,
    SubprocessShm,
}

/// Model task category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ModelTaskKind {
    #[default]
    Chat,
    ChatMultimodal,
    Embedding,
    Rerank,
}

/// Quantization loading mode (native `.prism` modes + direct GGUF passthrough).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum QuantizationMode {
    /// Waterfall routes automatically by memory budget & hardware capabilities.
    #[default]
    Auto,
    Float,
    W8a16,
    W8HadamardAuto,
    Fp8Native,
    /// Universal 4-bit symmetric grouped quantization (adaptive Hadamard + INT4 + FP16 scale).
    W4Hadamard,
    /// NVIDIA Blackwell (`sm_120+`) native NVFP4; automatically falls back to `W4Hadamard` on older GPUs.
    Nvfp4Native,
    /// GGUF pre-quantized checkpoint direct block-dot passthrough (never repackaged into `.prism`).
    GgufNative,
}

/// KV Cache physical storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum KvCacheDtype {
    #[default]
    Fp16,
    Fp8,
    Int8,
}

/// Engine execution mode: online interactive serving vs offline sequential batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RunMode {
    #[default]
    OnlineServe,
    OfflineBatch,
}

impl RunMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnlineServe => "online_serve",
            Self::OfflineBatch => "offline_batch",
        }
    }
}

/// Model residency policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ResidencyMode {
    #[default]
    Always,
    OnDemand,
}

/// Strongly typed multi-model pool runtime status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EngineRuntimeStatus {
    #[default]
    Starting,
    Ready,
    Sleeping,
    Failed,
}

impl EngineRuntimeStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Sleeping => "sleeping",
            Self::Failed => "failed",
        }
    }
}

/// Four-tier storage waterfall placement tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlacementTier {
    #[default]
    Optimal,
    DegradedRam,
    DegradedNvme,
    Fused,
}

impl PlacementTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "optimal",
            Self::DegradedRam => "degraded_ram",
            Self::DegradedNvme => "degraded_nvme",
            Self::Fused => "fused",
        }
    }
}

/// `[server]` section configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ServerConfig {
    #[serde(default = "default_listen_addr")]
    pub listen: String,
    #[serde(default)]
    pub uds_path: String,
    #[serde(default = "default_drain_timeout_secs")]
    pub drain_timeout_secs: u64,
    #[serde(default = "default_max_waiting_requests")]
    pub max_waiting_requests: usize,
    #[serde(default = "default_queue_timeout_ms")]
    pub queue_timeout_ms: u64,
    #[serde(default)]
    pub cors_allowed_origins: Vec<String>,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default = "default_max_file_upload_bytes")]
    pub max_file_upload_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen_addr(),
            uds_path: String::new(),
            drain_timeout_secs: default_drain_timeout_secs(),
            max_waiting_requests: default_max_waiting_requests(),
            queue_timeout_ms: default_queue_timeout_ms(),
            cors_allowed_origins: Vec::new(),
            max_body_bytes: default_max_body_bytes(),
            max_file_upload_bytes: default_max_file_upload_bytes(),
        }
    }
}

/// `[hardware]` hardware & cache budget configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct HardwareConfig {
    #[serde(default)]
    pub accel_backend: AccelBackend,
    #[serde(default)]
    pub worker_isolation: WorkerIsolation,
    #[serde(default = "default_vram_utilization_cap")]
    pub vram_utilization_cap: f64,
    #[serde(default = "default_radix_l2_pinned_gb")]
    pub radix_l2_pinned_gb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_kv_pinned_gb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_pinned_gb: Option<u64>,
    /// Optional hard VRAM budget override in MiB (also read from `PRISM_VRAM_BUDGET_MB`).
    /// Caps safe VRAM budget for deterministic offload testing or multi-tenant isolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_budget_mb: Option<u64>,
    /// Optional hard host pinned-RAM budget override in MiB for MoE expert staging
    /// (also read from `PRISM_PINNED_RAM_BUDGET_MB`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_ram_budget_mb: Option<u64>,
    #[serde(default = "default_radix_l3_nvme_dir")]
    pub radix_l3_nvme_dir: String,
    #[serde(default = "default_radix_l3_max_gb")]
    pub radix_l3_max_gb: u64,
    #[serde(default = "default_prism_cache_dir")]
    pub prism_cache_dir: String,
    #[serde(default = "default_prism_max_disk_gb")]
    pub prism_max_disk_gb: u64,
    #[serde(default = "default_nvme_expert_staging_slots")]
    pub nvme_expert_staging_slots: u32,
    #[serde(default = "default_hal_plugin_dir")]
    pub hal_plugin_dir: String,
}

impl Default for HardwareConfig {
    fn default() -> Self {
        Self {
            accel_backend: AccelBackend::Auto,
            worker_isolation: WorkerIsolation::Auto,
            vram_utilization_cap: default_vram_utilization_cap(),
            radix_l2_pinned_gb: default_radix_l2_pinned_gb(),
            l2_kv_pinned_gb: None,
            moe_pinned_gb: None,
            vram_budget_mb: None,
            pinned_ram_budget_mb: None,
            radix_l3_nvme_dir: default_radix_l3_nvme_dir(),
            radix_l3_max_gb: default_radix_l3_max_gb(),
            prism_cache_dir: default_prism_cache_dir(),
            prism_max_disk_gb: default_prism_max_disk_gb(),
            nvme_expert_staging_slots: default_nvme_expert_staging_slots(),
            hal_plugin_dir: default_hal_plugin_dir(),
        }
    }
}

impl HardwareConfig {
    /// Returns the effective host pinned RAM budget (GiB) reserved for Radix L2 KV cache.
    ///
    /// Honors explicit `l2_kv_pinned_gb` directly; otherwise falls back cleanly to a
    /// non-overlapping split of legacy `radix_l2_pinned_gb` (never double-counting bytes).
    #[must_use]
    pub const fn effective_l2_kv_pinned_gb(&self) -> u64 {
        match (self.l2_kv_pinned_gb, self.moe_pinned_gb) {
            (Some(kv), _) => kv,
            (None, Some(moe)) => self.radix_l2_pinned_gb.saturating_sub(moe),
            (None, None) => self.radix_l2_pinned_gb / 4,
        }
    }

    /// Returns the effective host pinned RAM budget (GiB) reserved for MoE expert staging.
    ///
    /// Honors explicit `moe_pinned_gb` directly; otherwise falls back cleanly to a
    /// non-overlapping split of legacy `radix_l2_pinned_gb` (never double-counting bytes).
    #[must_use]
    pub const fn effective_moe_pinned_gb(&self) -> u64 {
        match (self.l2_kv_pinned_gb, self.moe_pinned_gb) {
            (_, Some(moe)) => moe,
            (Some(kv), None) => self.radix_l2_pinned_gb.saturating_sub(kv),
            (None, None) => self
                .radix_l2_pinned_gb
                .saturating_sub(self.radix_l2_pinned_gb / 4),
        }
    }

    /// Returns an optional explicit VRAM budget override in bytes from `vram_budget_mb`.
    #[must_use]
    pub const fn effective_vram_budget_override_bytes(&self) -> Option<u64> {
        match self.vram_budget_mb {
            Some(mb) => Some(mb.saturating_mul(1024 * 1024)),
            None => None,
        }
    }

    /// Returns an optional explicit MoE host pinned-RAM budget override in bytes from `pinned_ram_budget_mb`.
    #[must_use]
    pub const fn effective_pinned_ram_budget_override_bytes(&self) -> Option<u64> {
        match self.pinned_ram_budget_mb {
            Some(mb) => Some(mb.saturating_mul(1024 * 1024)),
            None => None,
        }
    }

    /// Returns the effective host pinned RAM budget in bytes reserved for MoE expert staging,
    /// honoring byte-exact `pinned_ram_budget_mb` overrides first.
    #[must_use]
    pub const fn effective_moe_pinned_bytes(&self) -> u64 {
        match self.effective_pinned_ram_budget_override_bytes() {
            Some(bytes) => bytes,
            None => self.effective_moe_pinned_gb().saturating_mul(1024 * 1024 * 1024),
        }
    }
}

/// `[models.defaults]` default sampling configuration.
///
/// Tracks which fields were explicitly provided during deserialization so that
/// explicit values matching system defaults (e.g. `temperature = 0.6`) still
/// take precedence over `generation_config.json` in the 3-tier sampling chain.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelDefaults {
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    #[serde(default = "default_max_tokens_limit")]
    pub max_tokens_limit: u32,
    #[serde(skip)]
    explicit_fields: u8,
}

impl PartialEq for ModelDefaults {
    fn eq(&self, other: &Self) -> bool {
        self.temperature == other.temperature
            && self.top_p == other.top_p
            && self.top_k == other.top_k
            && self.repetition_penalty == other.repetition_penalty
            && self.max_tokens_limit == other.max_tokens_limit
    }
}

impl ModelDefaults {
    const MASK_TEMPERATURE: u8 = 1 << 0;
    const MASK_TOP_P: u8 = 1 << 1;
    const MASK_TOP_K: u8 = 1 << 2;
    const MASK_REPETITION_PENALTY: u8 = 1 << 3;
    const MASK_MAX_TOKENS_LIMIT: u8 = 1 << 4;

    /// Returns `true` if `temperature` was explicitly set in configuration.
    #[must_use]
    pub const fn has_explicit_temperature(&self) -> bool {
        (self.explicit_fields & Self::MASK_TEMPERATURE) != 0
    }

    /// Returns `true` if `top_p` was explicitly set in configuration.
    #[must_use]
    pub const fn has_explicit_top_p(&self) -> bool {
        (self.explicit_fields & Self::MASK_TOP_P) != 0
    }

    /// Returns `true` if `top_k` was explicitly set in configuration.
    #[must_use]
    pub const fn has_explicit_top_k(&self) -> bool {
        (self.explicit_fields & Self::MASK_TOP_K) != 0
    }

    /// Returns `true` if `repetition_penalty` was explicitly set in configuration.
    #[must_use]
    pub const fn has_explicit_repetition_penalty(&self) -> bool {
        (self.explicit_fields & Self::MASK_REPETITION_PENALTY) != 0
    }

    /// Returns `true` if `max_tokens_limit` was explicitly set in configuration.
    #[must_use]
    pub const fn has_explicit_max_tokens_limit(&self) -> bool {
        (self.explicit_fields & Self::MASK_MAX_TOKENS_LIMIT) != 0
    }

    /// Returns `Some(temperature)` if explicitly set in configuration, else `None`.
    #[must_use]
    pub const fn explicit_temperature(&self) -> Option<f32> {
        if self.has_explicit_temperature() {
            Some(self.temperature)
        } else {
            None
        }
    }

    /// Returns `Some(top_p)` if explicitly set in configuration, else `None`.
    #[must_use]
    pub const fn explicit_top_p(&self) -> Option<f32> {
        if self.has_explicit_top_p() {
            Some(self.top_p)
        } else {
            None
        }
    }

    /// Returns `Some(top_k)` if explicitly set in configuration, else `None`.
    #[must_use]
    pub const fn explicit_top_k(&self) -> Option<u32> {
        if self.has_explicit_top_k() {
            Some(self.top_k)
        } else {
            None
        }
    }

    /// Returns `Some(repetition_penalty)` if explicitly set in configuration, else `None`.
    #[must_use]
    pub const fn explicit_repetition_penalty(&self) -> Option<f32> {
        if self.has_explicit_repetition_penalty() {
            Some(self.repetition_penalty)
        } else {
            None
        }
    }

    /// Returns `Some(max_tokens_limit)` if explicitly set in configuration, else `None`.
    #[must_use]
    pub const fn explicit_max_tokens_limit(&self) -> Option<u32> {
        if self.has_explicit_max_tokens_limit() {
            Some(self.max_tokens_limit)
        } else {
            None
        }
    }

    /// Sets `temperature` and marks it as explicitly configured.
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self.explicit_fields |= Self::MASK_TEMPERATURE;
        self
    }

    /// Sets `top_p` and marks it as explicitly configured.
    #[must_use]
    pub const fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = top_p;
        self.explicit_fields |= Self::MASK_TOP_P;
        self
    }

    /// Sets `top_k` and marks it as explicitly configured.
    #[must_use]
    pub const fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = top_k;
        self.explicit_fields |= Self::MASK_TOP_K;
        self
    }

    /// Sets `repetition_penalty` and marks it as explicitly configured.
    #[must_use]
    pub const fn with_repetition_penalty(mut self, repetition_penalty: f32) -> Self {
        self.repetition_penalty = repetition_penalty;
        self.explicit_fields |= Self::MASK_REPETITION_PENALTY;
        self
    }

    /// Sets `max_tokens_limit` and marks it as explicitly configured.
    #[must_use]
    pub const fn with_max_tokens_limit(mut self, max_tokens_limit: u32) -> Self {
        self.max_tokens_limit = max_tokens_limit;
        self.explicit_fields |= Self::MASK_MAX_TOKENS_LIMIT;
        self
    }
}

impl Default for ModelDefaults {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: default_top_k(),
            repetition_penalty: default_repetition_penalty(),
            max_tokens_limit: default_max_tokens_limit(),
            explicit_fields: 0,
        }
    }
}

impl<'de> Deserialize<'de> for ModelDefaults {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawModelDefaults {
            #[serde(default)]
            temperature: Option<f32>,
            #[serde(default)]
            top_p: Option<f32>,
            #[serde(default)]
            top_k: Option<u32>,
            #[serde(default)]
            repetition_penalty: Option<f32>,
            #[serde(default)]
            max_tokens_limit: Option<u32>,
        }

        let raw = RawModelDefaults::deserialize(deserializer)?;
        let mut explicit_fields = 0u8;
        let temperature = match raw.temperature {
            Some(v) => {
                explicit_fields |= Self::MASK_TEMPERATURE;
                v
            }
            None => default_temperature(),
        };
        let top_p = match raw.top_p {
            Some(v) => {
                explicit_fields |= Self::MASK_TOP_P;
                v
            }
            None => default_top_p(),
        };
        let top_k = match raw.top_k {
            Some(v) => {
                explicit_fields |= Self::MASK_TOP_K;
                v
            }
            None => default_top_k(),
        };
        let repetition_penalty = match raw.repetition_penalty {
            Some(v) => {
                explicit_fields |= Self::MASK_REPETITION_PENALTY;
                v
            }
            None => default_repetition_penalty(),
        };
        let max_tokens_limit = match raw.max_tokens_limit {
            Some(v) => {
                explicit_fields |= Self::MASK_MAX_TOKENS_LIMIT;
                v
            }
            None => default_max_tokens_limit(),
        };

        Ok(Self {
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            max_tokens_limit,
            explicit_fields,
        })
    }
}

/// `[[models]]` declarative single-model specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelSpec {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub path: String,
    #[serde(default)]
    pub task: ModelTaskKind,
    #[serde(default)]
    pub quantization: QuantizationMode,
    #[serde(default)]
    pub kv_cache_dtype: KvCacheDtype,
    #[serde(default)]
    pub residency: ResidencyMode,
    #[serde(default = "default_max_context_len")]
    pub max_context_len: u32,
    #[serde(default = "default_sla_min_kv_tokens")]
    pub sla_min_kv_tokens: u32,
    #[serde(default = "default_sla_target_tpot_ms")]
    pub sla_target_tpot_ms: u32,
    #[serde(default = "default_hard_fuse_tpot_ms")]
    pub hard_fuse_tpot_ms: u32,
    #[serde(default = "default_mtp_steps")]
    pub mtp_steps: String,
    #[serde(default)]
    pub default_dimensions: Option<u32>,
    #[serde(default)]
    pub idle_unload_secs: Option<u64>,
    #[serde(default)]
    pub mm_max_images_per_req: Option<u32>,
    #[serde(default)]
    pub mm_max_pixels: Option<u64>,
    #[serde(default)]
    pub defaults: ModelDefaults,
}

/// Exact cache lookup outcome (`X-Prism-Cache-Status` header).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ExactCacheStatus {
    Hit,
    Miss,
    #[default]
    Bypass,
}

impl ExactCacheStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "HIT",
            Self::Miss => "MISS",
            Self::Bypass => "BYPASS",
        }
    }
}

/// Model artifact pull source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ModelPullSource {
    #[default]
    ModelScope,
    HfMirror,
    HuggingFace,
    OfflineBundle,
}

impl ModelPullSource {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelScope => "modelscope",
            Self::HfMirror => "hf_mirror",
            Self::HuggingFace => "hugging_face",
            Self::OfflineBundle => "offline_bundle",
        }
    }
}

/// `[enterprise.spillover]` minimal local-first failover spillover configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SpilloverConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key_env: String,
    #[serde(default = "default_spillover_timeout_ms")]
    pub timeout_ms: u64,
}

impl Default for SpilloverConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_url: String::new(),
            api_key_env: String::new(),
            timeout_ms: default_spillover_timeout_ms(),
        }
    }
}

/// Static API key authorization role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ApiKeyRole {
    #[default]
    Inference,
    Admin,
}

impl ApiKeyRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inference => "inference",
            Self::Admin => "admin",
        }
    }
}

/// `[[enterprise.api_keys]]` static API Key rate-limiting configuration.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct StaticApiKeyConfig {
    pub key_sha256: String,
    #[serde(default)]
    pub role: ApiKeyRole,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub rpm_limit: u32,
    #[serde(default)]
    pub tpm_limit: u64,
    #[serde(default)]
    pub max_concurrency: u32,
    #[serde(default)]
    pub daily_token_limit: u64,
}

/// `[enterprise]` zero-database standalone enterprise feature configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EnterpriseConfig {
    #[serde(default = "default_enterprise_audit_headers")]
    pub audit_headers: bool,
    #[serde(default)]
    pub pii_redaction: bool,
    #[serde(default)]
    pub exact_cache_mb: u64,
    #[serde(default)]
    pub batch_dir: Option<String>,
    #[serde(default = "default_enterprise_vegas_ttft_control")]
    pub vegas_ttft_control: bool,
    #[serde(default)]
    pub spillover: SpilloverConfig,
    #[serde(default)]
    pub api_keys: Vec<StaticApiKeyConfig>,
    #[serde(default)]
    pub studio_allowed_roots: Vec<String>,
}

impl Default for EnterpriseConfig {
    fn default() -> Self {
        Self {
            audit_headers: default_enterprise_audit_headers(),
            pii_redaction: false,
            exact_cache_mb: 0,
            batch_dir: None,
            vegas_ttft_control: default_enterprise_vegas_ttft_control(),
            spillover: SpilloverConfig::default(),
            api_keys: Vec::new(),
            studio_allowed_roots: Vec::new(),
        }
    }
}

impl EnterpriseConfig {
    /// Returns the trimmed non-empty local batch directory if configured.
    #[must_use]
    pub fn normalized_batch_dir(&self) -> Option<&str> {
        self.batch_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

/// Default prefix-cache isolation salt policy when a request omits explicit `cache_salt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DefaultSaltPolicy {
    #[default]
    LoopbackShared,
    ApiKeyScoped,
    RequestLocal,
}

impl DefaultSaltPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoopbackShared => "loopback_shared",
            Self::ApiKeyScoped => "api_key_scoped",
            Self::RequestLocal => "request_local",
        }
    }
}

/// `[cache]` prefix-cache isolation configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CacheConfig {
    #[serde(default)]
    pub default_salt_policy: DefaultSaltPolicy,
}

/// Standalone `engine.toml` and embedded host configuration DTO.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NativeInferConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub hardware: HardwareConfig,
    #[serde(default)]
    pub models: Vec<ModelSpec>,
    #[serde(default)]
    pub enterprise: EnterpriseConfig,
    #[serde(default)]
    pub cache: CacheConfig,
}

/// In-process inference submission governance envelope.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EngineSubmitEnvelope {
    /// Opaque tenant/session prefix-cache isolation string.
    #[serde(default)]
    pub cache_salt: String,
    /// Strict confidentiality hard lock: disables L3 NVMe persistence and forces volatile zeroization.
    #[serde(default)]
    pub no_disk_cache: bool,
    /// Dual-lane scheduling priority (`interactive = 0` vs `batch = -10`).
    #[serde(default)]
    pub priority: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
}

/// Single model reconciliation target (`POST /admin/v1/models/reconcile`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ReconcileModelTarget {
    pub model_id: String,
    pub spec: ModelSpec,
}

/// Multi-model pool reconciliation request.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ReconcileModelsRequest {
    #[serde(default)]
    pub models: Vec<ReconcileModelTarget>,
}

/// Single model runtime snapshot inside the multi-model pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ReconcileModelState {
    pub model_id: String,
    pub runtime_status: EngineRuntimeStatus,
    pub placement_tier: PlacementTier,
    #[serde(default)]
    pub est_tpot_ms: f64,
    #[serde(default)]
    pub state_pool_usage_ratio: f64,
    #[serde(default)]
    pub message: String,
}

/// Multi-model reconciliation response carrying single-source engine version metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ReconcileModelsResponse {
    #[serde(default = "default_engine_version")]
    pub engine_version: String,
    #[serde(default = "default_prism_format_version")]
    pub format_version: u32,
    #[serde(default)]
    pub models: Vec<ReconcileModelState>,
}

impl Default for ReconcileModelsResponse {
    fn default() -> Self {
        Self {
            engine_version: default_engine_version(),
            format_version: default_prism_format_version(),
            models: Vec::new(),
        }
    }
}

/// Model residency transition request (`Always` vs `OnDemand`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResidencySwitchRequest {
    pub residency: ResidencyMode,
    #[serde(default)]
    pub reason: String,
}

/// OpenAI-compatible Predicted Outputs text content part (`{ "type": "text", "text": "..." }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PredictionContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

/// OpenAI-compatible Predicted Outputs content payload (`string` or array of text parts).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum PredictionContent {
    Text(String),
    Parts(Vec<PredictionContentPart>),
}

/// OpenAI-compatible Predicted Outputs configuration (`prediction`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PredictionConfig {
    Content { content: PredictionContent },
}

impl PredictionConfig {
    /// Extracts and concatenates predicted text content without panicking.
    #[must_use]
    pub fn text_content(&self) -> String {
        match self {
            Self::Content { content } => match content {
                PredictionContent::Text(text) => text.clone(),
                PredictionContent::Parts(parts) => {
                    parts.iter().map(|part| part.text.as_str()).collect()
                }
            },
        }
    }
}

fn default_listen_addr() -> String {
    "127.0.0.1:18100".to_owned()
}

const fn default_drain_timeout_secs() -> u64 {
    20
}

const fn default_max_waiting_requests() -> usize {
    128
}

const fn default_queue_timeout_ms() -> u64 {
    30_000
}

const fn default_max_body_bytes() -> usize {
    32 * 1024 * 1024
}

const fn default_max_file_upload_bytes() -> usize {
    256 * 1024 * 1024
}

const fn default_vram_utilization_cap() -> f64 {
    0.92
}

const fn default_radix_l2_pinned_gb() -> u64 {
    8
}

fn default_radix_l3_nvme_dir() -> String {
    "/var/cache/prism-infer/radix-l3".to_owned()
}

const fn default_radix_l3_max_gb() -> u64 {
    64
}

fn default_engine_version() -> String {
    PRISM_ENGINE_VERSION.to_owned()
}

const fn default_prism_format_version() -> u32 {
    PRISM_FORMAT_VERSION
}

fn default_prism_cache_dir() -> String {
    "/var/cache/prism-infer/prism".to_owned()
}

const fn default_prism_max_disk_gb() -> u64 {
    512
}

const fn default_nvme_expert_staging_slots() -> u32 {
    4
}

fn default_hal_plugin_dir() -> String {
    DEFAULT_HAL_PLUGIN_DIR.to_owned()
}

const fn default_temperature() -> f32 {
    0.6
}

const fn default_top_p() -> f32 {
    0.95
}

const fn default_top_k() -> u32 {
    20
}

const fn default_repetition_penalty() -> f32 {
    1.05
}

const fn default_max_tokens_limit() -> u32 {
    16384
}

const fn default_max_context_len() -> u32 {
    131072
}

const fn default_sla_min_kv_tokens() -> u32 {
    131072
}

const fn default_sla_target_tpot_ms() -> u32 {
    35
}

const fn default_hard_fuse_tpot_ms() -> u32 {
    250
}

fn default_mtp_steps() -> String {
    "auto".to_owned()
}

const fn default_enterprise_audit_headers() -> bool {
    true
}

const fn default_enterprise_vegas_ttft_control() -> bool {
    true
}

const fn default_spillover_timeout_ms() -> u64 {
    15_000
}

#[cfg(test)]
mod tests {
    use super::{
        AccelBackend, CoprocBackend, EngineRuntimeStatus, EngineSubmitEnvelope, NativeInferConfig,
        PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION, PlacementTier, PrismArtifactMetaJson,
        ReconcileModelsResponse, ResidencyMode, RunMode,
    };

    #[test]
    fn runtime_status_and_placement_tier_serialize_as_snake_case() {
        assert_eq!(
            serde_json::to_string(&EngineRuntimeStatus::Ready).unwrap_or_default(),
            "\"ready\""
        );
        assert_eq!(
            serde_json::to_string(&PlacementTier::DegradedNvme).unwrap_or_default(),
            "\"degraded_nvme\""
        );
        assert_eq!(
            serde_json::to_string(&AccelBackend::Vulkan).unwrap_or_default(),
            "\"vulkan\""
        );
        assert_eq!(
            serde_json::from_str::<AccelBackend>("\"vulkan\"").unwrap_or_else(|e| panic!("{e}")),
            AccelBackend::Vulkan
        );
        for (variant, expected) in [
            (CoprocBackend::AppleAne, "\"apple_ane\""),
            (CoprocBackend::IntelNpu, "\"intel_npu\""),
            (CoprocBackend::AmdXdna, "\"amd_xdna\""),
            (CoprocBackend::QualcommQnn, "\"qualcomm_qnn\""),
            (CoprocBackend::ArmEdgeNpu, "\"arm_edge_npu\""),
            (CoprocBackend::RiscvNpu, "\"riscv_npu\""),
            (CoprocBackend::WindowsMl, "\"windows_ml\""),
        ] {
            let encoded = serde_json::to_string(&variant).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(encoded, expected);
            let decoded: CoprocBackend =
                serde_json::from_str(&encoded).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(decoded, variant);
            assert_eq!(expected.trim_matches('"'), variant.as_str());
        }
    }

    #[test]
    fn default_native_infer_config_deserializes_from_minimal_json() {
        let cfg: NativeInferConfig =
            serde_json::from_str(r#"{"enabled":false}"#).unwrap_or_else(|e| panic!("{e}"));
        assert!(!cfg.enabled);
        assert_eq!(cfg.hardware.nvme_expert_staging_slots, 4);
        assert_eq!(cfg.hardware.prism_cache_dir, "/var/cache/prism-infer/prism");
        assert_eq!(cfg.hardware.prism_max_disk_gb, 512);
        assert_eq!(cfg.hardware.hal_plugin_dir, super::DEFAULT_HAL_PLUGIN_DIR);
        assert_eq!(cfg.hardware.hal_plugin_dir, "/usr/lib/prism-infer/hal");
        assert_eq!(cfg.server.drain_timeout_secs, 20);
        assert_eq!(cfg.server.max_body_bytes, 32 * 1024 * 1024);
        assert_eq!(cfg.server.max_file_upload_bytes, 256 * 1024 * 1024);
        let env = EngineSubmitEnvelope {
            cache_salt: "opaque-tenant-salt/session#20".to_owned(),
            no_disk_cache: true,
            ..Default::default()
        };
        assert_eq!(env.cache_salt, "opaque-tenant-salt/session#20");
        assert!(env.no_disk_cache);
        assert_eq!(ResidencyMode::default(), ResidencyMode::Always);

        let rec = ReconcileModelsResponse::default();
        assert_eq!(rec.engine_version, PRISM_ENGINE_VERSION);
        assert_eq!(rec.format_version, PRISM_FORMAT_VERSION);

        let meta = PrismArtifactMetaJson {
            engine_version: PRISM_ENGINE_VERSION.to_owned(),
            format_version: PRISM_FORMAT_VERSION,
            hal_abi_version: 200,
            weight_layout_ver: 2,
            hal_arch_tag: "apple_metal".to_owned(),
            source_sha256: "0123456789abcdef".to_owned(),
            quant_scheme: "w4_hadamard".to_owned(),
            tensor_count: 12,
            created_at_unix_ms: 1_700_000_000_000,
        };
        let encoded = serde_json::to_string(&meta).unwrap_or_else(|e| panic!("{e}"));
        assert!(encoded.contains(PRISM_ENGINE_VERSION));
    }

    #[test]
    fn hardware_config_splits_legacy_pinned_budget_without_double_spend() {
        let legacy = super::HardwareConfig {
            radix_l2_pinned_gb: 24,
            ..Default::default()
        };
        assert_eq!(legacy.effective_l2_kv_pinned_gb(), 6);
        assert_eq!(legacy.effective_moe_pinned_gb(), 18);
        assert_eq!(
            legacy.effective_l2_kv_pinned_gb() + legacy.effective_moe_pinned_gb(),
            24
        );

        let explicit = super::HardwareConfig {
            radix_l2_pinned_gb: 8,
            l2_kv_pinned_gb: Some(4),
            moe_pinned_gb: Some(20),
            ..Default::default()
        };
        assert_eq!(explicit.effective_l2_kv_pinned_gb(), 4);
        assert_eq!(explicit.effective_moe_pinned_gb(), 20);

        let partial_kv = super::HardwareConfig {
            radix_l2_pinned_gb: 10,
            l2_kv_pinned_gb: Some(3),
            moe_pinned_gb: None,
            ..Default::default()
        };
        assert_eq!(partial_kv.effective_l2_kv_pinned_gb(), 3);
        assert_eq!(partial_kv.effective_moe_pinned_gb(), 7);

        let partial_moe = super::HardwareConfig {
            radix_l2_pinned_gb: 10,
            l2_kv_pinned_gb: None,
            moe_pinned_gb: Some(8),
            ..Default::default()
        };
        assert_eq!(partial_moe.effective_l2_kv_pinned_gb(), 2);
        assert_eq!(partial_moe.effective_moe_pinned_gb(), 8);
    }

    #[test]
    fn run_mode_defaults_to_online_serve_and_format_version_is_v3() {
        assert_eq!(PRISM_FORMAT_VERSION, 3);
        assert_eq!(RunMode::default(), RunMode::OnlineServe);
        assert_eq!(RunMode::OnlineServe.as_str(), "online_serve");
        assert_eq!(RunMode::OfflineBatch.as_str(), "offline_batch");
        assert_eq!(
            serde_json::to_string(&RunMode::OnlineServe).unwrap_or_default(),
            "\"online_serve\""
        );
        assert_eq!(
            serde_json::to_string(&RunMode::OfflineBatch).unwrap_or_default(),
            "\"offline_batch\""
        );
        let parsed: RunMode =
            serde_json::from_str("\"offline_batch\"").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(parsed, RunMode::OfflineBatch);
    }

    #[test]
    fn enterprise_config_defaults_and_enums_serialize_cleanly() {
        let cfg = super::EnterpriseConfig::default();
        assert!(cfg.audit_headers);
        assert!(!cfg.pii_redaction);
        assert_eq!(cfg.exact_cache_mb, 0);
        assert!(cfg.normalized_batch_dir().is_none());
        assert!(cfg.vegas_ttft_control);
        assert!(!cfg.spillover.enabled);
        assert_eq!(cfg.spillover.timeout_ms, 15_000);
        assert!(cfg.api_keys.is_empty());
        assert!(cfg.studio_allowed_roots.is_empty());
        assert!(
            super::ServerConfig::default()
                .cors_allowed_origins
                .is_empty()
        );
        assert_eq!(super::ApiKeyRole::default(), super::ApiKeyRole::Inference);
        assert_eq!(super::ApiKeyRole::Inference.as_str(), "inference");
        assert_eq!(super::ApiKeyRole::Admin.as_str(), "admin");
        let min_key: super::StaticApiKeyConfig =
            serde_json::from_str(r#"{"key_sha256":"00"}"#).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(min_key.role, super::ApiKeyRole::Inference);

        let with_empty_dir = super::EnterpriseConfig {
            batch_dir: Some("   ".to_owned()),
            ..Default::default()
        };
        assert!(with_empty_dir.normalized_batch_dir().is_none());

        assert_eq!(super::ExactCacheStatus::Hit.as_str(), "HIT");
        assert_eq!(super::ExactCacheStatus::Miss.as_str(), "MISS");
        assert_eq!(super::ExactCacheStatus::Bypass.as_str(), "BYPASS");
        assert_eq!(
            serde_json::to_string(&super::ExactCacheStatus::Hit).unwrap_or_default(),
            "\"HIT\""
        );
        assert_eq!(super::ModelPullSource::ModelScope.as_str(), "modelscope");
        assert_eq!(super::ModelPullSource::HfMirror.as_str(), "hf_mirror");
        assert_eq!(super::ModelPullSource::HuggingFace.as_str(), "hugging_face");
        assert_eq!(
            super::ModelPullSource::OfflineBundle.as_str(),
            "offline_bundle"
        );
        assert_eq!(
            serde_json::to_string(&super::ModelPullSource::HuggingFace).unwrap_or_default(),
            "\"hugging_face\""
        );
    }

    #[test]
    fn server_config_body_limits_roundtrip_and_default_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        let defaults = super::ServerConfig::default();
        assert_eq!(defaults.max_body_bytes, 32 * 1024 * 1024);
        assert_eq!(defaults.max_file_upload_bytes, 256 * 1024 * 1024);

        let from_empty: super::ServerConfig = serde_json::from_str("{}")?;
        assert_eq!(from_empty.max_body_bytes, 32 * 1024 * 1024);
        assert_eq!(from_empty.max_file_upload_bytes, 256 * 1024 * 1024);

        let custom = super::ServerConfig {
            max_body_bytes: 64 * 1024 * 1024,
            max_file_upload_bytes: 512 * 1024 * 1024,
            ..Default::default()
        };
        let encoded = serde_json::to_string(&custom)?;
        let decoded: super::ServerConfig = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, custom);
        Ok(())
    }

    #[cfg(all(feature = "openapi", feature = "schema"))]
    #[test]
    fn openapi_and_json_schema_features_compile_cleanly() {
        let schema = schemars::schema_for!(NativeInferConfig);
        let json = serde_json::to_string(&schema).unwrap_or_default();
        assert!(json.contains("ServerConfig"));
        assert!(json.contains("HardwareConfig"));
        assert!(json.contains("CacheConfig"));
        let _openapi_schema = <NativeInferConfig as utoipa::PartialSchema>::schema();
        let pred_schema = schemars::schema_for!(super::PredictionConfig);
        let pred_json = serde_json::to_string(&pred_schema).unwrap_or_default();
        assert!(pred_json.contains("PredictionContent"));
        let _pred_openapi = <super::PredictionConfig as utoipa::PartialSchema>::schema();
    }

    #[test]
    fn model_defaults_tracks_explicit_fields_even_when_equal_to_system_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        let programmatic = super::ModelDefaults::default();
        assert!(!programmatic.has_explicit_temperature());
        assert!(!programmatic.has_explicit_top_p());
        assert!(!programmatic.has_explicit_top_k());
        assert!(!programmatic.has_explicit_repetition_penalty());
        assert!(!programmatic.has_explicit_max_tokens_limit());
        assert_eq!(programmatic.explicit_temperature(), None);

        let from_empty: super::ModelDefaults = serde_json::from_str("{}")?;
        assert_eq!(from_empty, programmatic);
        assert!(!from_empty.has_explicit_temperature());
        assert!(!from_empty.has_explicit_top_p());
        assert!(!from_empty.has_explicit_top_k());
        assert!(!from_empty.has_explicit_repetition_penalty());
        assert!(!from_empty.has_explicit_max_tokens_limit());

        let explicit_same_as_default: super::ModelDefaults = serde_json::from_str(
            r#"{"temperature":0.6,"top_p":0.95,"top_k":20,"repetition_penalty":1.05,"max_tokens_limit":16384}"#,
        )?;
        assert_eq!(explicit_same_as_default, programmatic);
        assert!(explicit_same_as_default.has_explicit_temperature());
        assert!(explicit_same_as_default.has_explicit_top_p());
        assert!(explicit_same_as_default.has_explicit_top_k());
        assert!(explicit_same_as_default.has_explicit_repetition_penalty());
        assert!(explicit_same_as_default.has_explicit_max_tokens_limit());
        assert_eq!(explicit_same_as_default.explicit_top_k(), Some(20));

        let partial: super::ModelDefaults = serde_json::from_str(r#"{"top_p":0.95}"#)?;
        assert!(!partial.has_explicit_temperature());
        assert!(partial.has_explicit_top_p());
        assert!(!partial.has_explicit_top_k());
        assert!(!partial.has_explicit_repetition_penalty());
        assert!(!partial.has_explicit_max_tokens_limit());
        assert_eq!(partial.explicit_top_p(), Some(0.95));

        let roundtrip: super::ModelDefaults =
            serde_json::from_str(&serde_json::to_string(&programmatic)?)?;
        assert_eq!(roundtrip, programmatic);
        Ok(())
    }

    #[test]
    fn default_salt_policy_and_cache_config_defaults_and_deserialize()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            super::DefaultSaltPolicy::default(),
            super::DefaultSaltPolicy::LoopbackShared
        );
        for (variant, expected) in [
            (super::DefaultSaltPolicy::LoopbackShared, "loopback_shared"),
            (super::DefaultSaltPolicy::ApiKeyScoped, "api_key_scoped"),
            (super::DefaultSaltPolicy::RequestLocal, "request_local"),
        ] {
            assert_eq!(variant.as_str(), expected);
            let encoded = serde_json::to_string(&variant)?;
            assert_eq!(encoded, format!("\"{expected}\""));
            let decoded: super::DefaultSaltPolicy = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, variant);
        }

        let default_cache = super::CacheConfig::default();
        assert_eq!(
            default_cache.default_salt_policy,
            super::DefaultSaltPolicy::LoopbackShared
        );

        let from_empty_cache: super::CacheConfig = serde_json::from_str("{}")?;
        assert_eq!(from_empty_cache, default_cache);

        let api_scoped: super::CacheConfig =
            serde_json::from_str(r#"{"default_salt_policy":"api_key_scoped"}"#)?;
        assert_eq!(
            api_scoped.default_salt_policy,
            super::DefaultSaltPolicy::ApiKeyScoped
        );

        let min_cfg: NativeInferConfig = serde_json::from_str(r#"{"enabled":false}"#)?;
        assert_eq!(min_cfg.cache, default_cache);

        let explicit_cfg: NativeInferConfig =
            serde_json::from_str(r#"{"cache":{"default_salt_policy":"request_local"}}"#)?;
        assert_eq!(
            explicit_cfg.cache.default_salt_policy,
            super::DefaultSaltPolicy::RequestLocal
        );
        Ok(())
    }

    #[test]
    fn prediction_config_deserializes_text_and_parts_and_extracts_text_content()
    -> Result<(), Box<dyn std::error::Error>> {
        let text_cfg: super::PredictionConfig =
            serde_json::from_str(r#"{"type":"content","content":"fn main() {}"}"#)?;
        assert_eq!(
            text_cfg,
            super::PredictionConfig::Content {
                content: super::PredictionContent::Text("fn main() {}".to_owned()),
            }
        );
        assert_eq!(text_cfg.text_content(), "fn main() {}");
        let text_roundtrip: super::PredictionConfig =
            serde_json::from_str(&serde_json::to_string(&text_cfg)?)?;
        assert_eq!(text_roundtrip, text_cfg);

        let parts_json = r#"{"type":"content","content":[{"type":"text","text":"fn main() "},{"type":"text","text":"{\n    println!(\"ok\");\n}"}]}"#;
        let parts_cfg: super::PredictionConfig = serde_json::from_str(parts_json)?;
        assert_eq!(
            parts_cfg,
            super::PredictionConfig::Content {
                content: super::PredictionContent::Parts(vec![
                    super::PredictionContentPart {
                        kind: "text".to_owned(),
                        text: "fn main() ".to_owned(),
                    },
                    super::PredictionContentPart {
                        kind: "text".to_owned(),
                        text: "{\n    println!(\"ok\");\n}".to_owned(),
                    },
                ]),
            }
        );
        assert_eq!(
            parts_cfg.text_content(),
            "fn main() {\n    println!(\"ok\");\n}"
        );
        let parts_roundtrip: super::PredictionConfig =
            serde_json::from_str(&serde_json::to_string(&parts_cfg)?)?;
        assert_eq!(parts_roundtrip, parts_cfg);

        let empty_parts: super::PredictionConfig =
            serde_json::from_str(r#"{"type":"content","content":[]}"#)?;
        assert_eq!(empty_parts.text_content(), "");

        let invalid = serde_json::from_str::<super::PredictionConfig>(
            r#"{"type":"unknown","content":"ignored"}"#,
        );
        assert!(invalid.is_err());
        Ok(())
    }
}
