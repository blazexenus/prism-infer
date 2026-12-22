//! L2 Four-tier placement waterfall solver (`Optimal | DegradedRam | DegradedNvme | Fused`)
//! with platform-aware `safe_mem_budget_bytes`, Windows WDDM ~88% safety factor,
//! automatic W4 / NVFP4 routing, Host Pinned RAM offloading (`DegradedRam`), and
//! 100B+ MoE expert-level async LRU prefetch budgeting (`DegradedNvme`, rejecting sync `mmap`).

use std::path::Path;

use prism_hal::{AsyncStorageEngine, HalDeviceInfo};
pub use prism_hal::StorageTierKind;
use prism_protocol::{AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec, QuantizationMode};

pub use prism_protocol::PlacementTier;

use crate::error::InferError;
use crate::placement::arbitrator::{GlobalMemoryArbitrator, HostMemorySnapshot, is_wsl2_runtime};
use crate::placement::config::ModelArchConfig;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Windows WDDM safe VRAM ratio (~88%: ~14.0 GiB on a 16 GiB RTX 5080).
pub const WINDOWS_WDDM_SAFE_VRAM_RATIO: f64 = 0.88;
const WINDOWS_WDDM_MIN_RESERVE_BYTES: u64 = 1536 * BYTES_PER_MIB;
const WINDOWS_WDDM_RESERVE_TOTAL_RATIO: f64 = 0.08;
const MACOS_UMA_SAFE_RATIO: f64 = 0.90;
const COMPUTE_HEADLESS_SAFE_RATIO: f64 = 0.95;

const GRAPH_ACTIVATION_POOL_BYTES: u64 = 256 * BYTES_PER_MIB;
const MAX_WORKSPACE_ARENA_BYTES: u64 = 256 * BYTES_PER_MIB;

const HOST_PINNED_FALLBACK_BW_GBPS: f64 = 24.0;
const PCIE_TRANSFER_OVERHEAD_MS: f64 = 1.5;
const NVME_ASYNC_PREFETCH_BW_GBPS: f64 = 6.0;
const DENSE_OFFLOAD_MIN_TOK_PER_SEC: f64 = 5.0;
const MIN_NVME_STAGING_SLOTS: u32 = 2;

/// OS/driver memory safety profile governing `safe_mem_budget_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramSafetyProfile {
    AppleUma,
    WindowsWddm,
    ComputeHeadless,
}

impl VramSafetyProfile {
    /// Detects the active VRAM safety profile from `HalDeviceInfo`.
    /// Non-Windows CUDA compute hosts default to `ComputeHeadless` (avoiding false
    /// WDDM classification when another process holds >5% VRAM); callers may override
    /// via `PlacementOptions::platform_override`.
    pub fn detect(device: &HalDeviceInfo) -> Self {
        if device.backend == AccelBackend::Metal || device.is_unified_memory {
            return Self::AppleUma;
        }
        if device.backend == AccelBackend::Cuda
            && (cfg!(target_os = "windows") || is_wsl2_runtime())
        {
            return Self::WindowsWddm;
        }
        Self::ComputeHeadless
    }
}

/// Phase-2 NVMe expert offload IO strategy (strictly async; synchronous `mmap` weights rejected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeIoStrategy {
    /// Router-guided asynchronous direct IO into pinned staging slots with expert-level LRU.
    AsyncLruPrefetch,
}

/// Optional placement controls for `solve_placement_with_options`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlacementOptions {
    pub allow_degraded_offload: bool,
    pub platform_override: Option<VramSafetyProfile>,
}

/// Storage-tier admission status for Tier-3 online random expert paging (`DegradedNvme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StorageGuardrailStatus {
    /// Placement did not require Tier-3 disk expert paging (`Optimal`, `DegradedRam`, or capacity `Fused`).
    #[default]
    NotRequired,
    /// Verified `NvmeLocal` tier: online `DegradedNvme` random expert paging permitted.
    AllowedNvmeLocal,
    /// Local `SataSsd` tier: online `DegradedNvme` permitted with sequential/random IOPS bandwidth warning.
    AllowedSataSsdWithWarning,
    /// Synthetic / unbacked path where no physical storage medium could be probed.
    AllowedUnprobedSynthetic,
    /// Rejected (`NetworkShare` / `HddRotational` / explicit `Unknown`): sync `.prism` to local NVMe or use `--mode offline-batch`.
    RejectedOfflineBatchRequired,
}

/// Pure storage-tier admission decision for Tier-3 online random expert paging (`DegradedNvme`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageGuardrailOutcome {
    pub status: StorageGuardrailStatus,
    pub allow_online_degraded_nvme: bool,
    pub message: Option<String>,
}

/// Evaluates whether online random expert paging (`DegradedNvme`) is permitted on `tier`.
///
/// Per `docs/infer/06` §1.1:
/// - `NvmeLocal` is allowed;
/// - `SataSsd` is allowed with a bandwidth warning;
/// - `HddRotational` and `NetworkShare` (`SMB`/`NAS`/`NFS`) are strictly rejected with
///   `OfflineBatchRequired` instructing the caller to sync `.prism` to local NVMe cache or use `--mode offline-batch`.
#[must_use]
pub fn evaluate_storage_guardrail(
    tier: StorageTierKind,
    is_explicit_or_verified: bool,
) -> StorageGuardrailOutcome {
    match tier {
        StorageTierKind::NvmeLocal => StorageGuardrailOutcome {
            status: StorageGuardrailStatus::AllowedNvmeLocal,
            allow_online_degraded_nvme: true,
            message: None,
        },
        StorageTierKind::SataSsd => StorageGuardrailOutcome {
            status: StorageGuardrailStatus::AllowedSataSsdWithWarning,
            allow_online_degraded_nvme: true,
            message: Some(
                "[warning: SATA SSD (~0.55 GB/s) is below Tier-3A NVMe bandwidth; B=1 online expert paging may stall — prefer local NVMe cache or --mode offline-batch]".to_owned(),
            ),
        },
        StorageTierKind::HddRotational => StorageGuardrailOutcome {
            status: StorageGuardrailStatus::RejectedOfflineBatchRequired,
            allow_online_degraded_nvme: false,
            message: Some(
                "Rejected (OfflineBatchRequired): online DegradedNvme random expert paging is forbidden on HddRotational storage (8-12ms seek latency); sync .prism to local NVMe cache or run with --mode offline-batch".to_owned(),
            ),
        },
        StorageTierKind::NetworkShare => StorageGuardrailOutcome {
            status: StorageGuardrailStatus::RejectedOfflineBatchRequired,
            allow_online_degraded_nvme: false,
            message: Some(
                "Rejected (OfflineBatchRequired): online DegradedNvme random expert paging is forbidden across NetworkShare (SMB/NAS/NFS); sync .prism to local NVMe cache or run with --mode offline-batch".to_owned(),
            ),
        },
        StorageTierKind::Unknown if is_explicit_or_verified => StorageGuardrailOutcome {
            status: StorageGuardrailStatus::RejectedOfflineBatchRequired,
            allow_online_degraded_nvme: false,
            message: Some(
                "Rejected (OfflineBatchRequired): online DegradedNvme random expert paging requires verified NvmeLocal (or local SataSsd), got Unknown storage tier; sync .prism to local NVMe cache or run with --mode offline-batch".to_owned(),
            ),
        },
        StorageTierKind::Unknown => StorageGuardrailOutcome {
            status: StorageGuardrailStatus::AllowedUnprobedSynthetic,
            allow_online_degraded_nvme: true,
            message: None,
        },
    }
}

/// Execution phase for phase-aware cold MoE expert dispatch (`docs/infer/06` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColdExpertPhase {
    Decode,
    Prefill,
}

/// Cold MoE expert execution strategy selected by roofline phase + runtime telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColdExpertExecutionMode {
    /// Batched H2D DMA transfer of cold experts to GPU Tensor Cores (amortized for Prefill M >= 4..8).
    GpuBatchDma,
    /// Host CPU SIMD in-place execution (`gemv_ggml_cpu_simd`) by the `HostRam` Single-Winner (Decode M <= 4).
    CpuSimdInPlace,
    /// Static hot-expert subset in VRAM without dynamic cold-expert paging/prefetch thrashing.
    StaticHotSet,
}

/// Actual physical KV element width and per-head scale byte width allocated by the target engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActualKvLayout {
    pub bytes_per_elem: u8,
    pub scale_bytes_per_head: u8,
}

/// Resolves the physical KV byte layout for an explicit [`KvCacheDtype`] and target device:
/// - Vulkan `VkGraphModel`: INT8 + FP32 per-head scale (`1 byte/elem + 4-byte FP32 scale per head`)
/// - Metal / CUDA `MetalCausalGraph` / `CudaGraphModel`:
///   - `Fp16`: `2 bytes/elem + 0 scale`
///   - `Fp8`: `1 byte/elem + 0 scale`
///   - `Int8`: `1 byte/elem + 2-byte FP16 scale per head`
/// - CPU `SequenceKvState` (or non-graph fallback): `f32` (`4 bytes/elem + 0 scale`)
#[must_use]
pub const fn resolve_kv_layout_for_dtype(
    device: &HalDeviceInfo,
    kv_cache_dtype: KvCacheDtype,
    force_cpu_fallback: bool,
) -> ActualKvLayout {
    if !force_cpu_fallback && device.supports_graph_capture {
        match device.backend {
            AccelBackend::Vulkan => {
                return ActualKvLayout {
                    bytes_per_elem: 1,
                    scale_bytes_per_head: 4,
                };
            }
            AccelBackend::Metal | AccelBackend::Cuda => {
                let (bytes_per_elem, scale_bytes_per_head) = match kv_cache_dtype {
                    KvCacheDtype::Fp16 => (2, 0),
                    KvCacheDtype::Fp8 => (1, 0),
                    KvCacheDtype::Int8 => (1, 2),
                };
                return ActualKvLayout {
                    bytes_per_elem,
                    scale_bytes_per_head,
                };
            }
            AccelBackend::Auto | AccelBackend::Rocm | AccelBackend::Cann | AccelBackend::Cpu => {}
        }
    }
    ActualKvLayout {
        bytes_per_elem: 4,
        scale_bytes_per_head: 0,
    }
}

/// Resolves the physical KV byte layout actually allocated by the execution path for `spec`.
#[must_use]
pub const fn resolve_actual_kv_layout(
    device: &HalDeviceInfo,
    spec: &ModelSpec,
    force_cpu_fallback: bool,
) -> ActualKvLayout {
    resolve_kv_layout_for_dtype(device, spec.kv_cache_dtype, force_cpu_fallback)
}

/// Selects the phase-aware cold expert execution mode (`Decode` CPU SIMD vs `Prefill` GPU batch DMA).
#[must_use]
pub fn select_cold_expert_execution_mode(
    phase: ColdExpertPhase,
    num_tokens: usize,
    prefill_batch_threshold: usize,
    has_host_ram_cpu_winner: bool,
    is_unified_memory: bool,
    hit_rate_ema: Option<f64>,
) -> ColdExpertExecutionMode {
    if let Some(ema) = hit_rate_ema
        && ema.is_finite()
        && ema >= 0.94
    {
        return ColdExpertExecutionMode::StaticHotSet;
    }
    let threshold = prefill_batch_threshold.max(4);
    match phase {
        ColdExpertPhase::Prefill if num_tokens >= threshold => ColdExpertExecutionMode::GpuBatchDma,
        ColdExpertPhase::Decode => {
            if has_host_ram_cpu_winner && !is_unified_memory {
                ColdExpertExecutionMode::CpuSimdInPlace
            } else {
                ColdExpertExecutionMode::GpuBatchDma
            }
        }
        ColdExpertPhase::Prefill => {
            if !has_host_ram_cpu_winner || is_unified_memory {
                ColdExpertExecutionMode::GpuBatchDma
            } else {
                ColdExpertExecutionMode::CpuSimdInPlace
            }
        }
    }
}

/// Layer/tier residency breakdown produced by the Waterfall solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayerResidencyBreakdown {
    pub gpu_resident_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub nvme_expert_bytes: u64,
    pub gpu_expert_layers: usize,
    pub ram_expert_layers: usize,
    pub nvme_expert_layers: usize,
}

/// Phase-2 100B+ MoE expert-level async LRU + prefetch queue budget plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPrefetchPlan {
    pub strategy: NvmeIoStrategy,
    pub sync_mmap_rejected: bool,
    pub staging_slots: u32,
    pub prefetch_queue_depth: u32,
    pub bytes_per_expert: u64,
    pub total_routed_experts: usize,
    pub lru_cache_capacity_experts: usize,
    pub lru_cache_budget_bytes: u64,
    pub prefetch_staging_bytes: u64,
    pub active_experts_per_layer: usize,
    pub lookahead_layers: usize,
    pub estimated_nvme_miss_bytes_per_tok: u64,
}

/// Complete placement decision returned by the L2 Waterfall solver.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementDecision {
    pub tier: PlacementTier,
    pub resolved_quantization: QuantizationMode,
    pub est_tpot_ms: f64,
    pub estimated_weight_bytes: u64,
    pub estimated_kv_bytes: u64,
    pub usable_vram_bytes: u64,
    pub wddm_safe_budget_bytes: u64,
    pub residency: LayerResidencyBreakdown,
    pub expert_prefetch_plan: Option<ExpertPrefetchPlan>,
    pub sync_mmap_forbidden: bool,
    pub reason: String,
    pub actual_kv_bytes_per_elem: u8,
    pub kv_scale_bytes_per_head: u8,
    pub vram_hot_expert_slots_per_layer: usize,
    pub cold_expert_prefill_policy: ColdExpertExecutionMode,
    pub cold_expert_decode_policy: ColdExpertExecutionMode,
    pub prefetch_depth: u32,
    pub pinned_moe_budget_bytes: u64,
    pub measured_cold_read_bytes: u64,
    pub measured_hit_rate_ema: Option<f64>,
    pub active_execution_backend: AccelBackend,
    pub storage_tier: StorageTierKind,
    pub storage_guardrail: StorageGuardrailStatus,
}

impl PlacementDecision {
    /// Calibrates runtime offload latency and prefetch depth using measured cold-read bytes
    /// and expert cache hit-rate EMA (replacing static `sqrt(cached_ratio)` estimates).
    pub fn calibrate_with_telemetry(
        &mut self,
        cold_read_bytes: u64,
        hit_rate_ema: f64,
        observed_tpot_ms: f64,
    ) {
        let ema = if hit_rate_ema.is_finite() {
            hit_rate_ema.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.measured_cold_read_bytes = cold_read_bytes;
        self.measured_hit_rate_ema = Some(ema);

        let cold_transfer_ms =
            (cold_read_bytes as f64 / BYTES_PER_GIB as f64) / HOST_PINNED_FALLBACK_BW_GBPS * 1000.0;
        let measured_est = if observed_tpot_ms.is_finite() && observed_tpot_ms > 0.0 {
            observed_tpot_ms
        } else {
            self.est_tpot_ms.saturating_add_f64_compat(cold_transfer_ms * (1.0 - ema))
        };
        if measured_est.is_finite() && measured_est > 0.0 {
            self.est_tpot_ms = if self.est_tpot_ms > 0.0 {
                self.est_tpot_ms * 0.35 + measured_est * 0.65
            } else {
                measured_est
            };
        }

        if let Some(plan) = self.expert_prefetch_plan.as_mut() {
            let active_expert_bytes = (plan.active_experts_per_layer as u64)
                .saturating_mul(plan.bytes_per_expert)
                .saturating_mul(plan.lookahead_layers.max(1) as u64);
            let miss_ratio = 1.0 - ema;
            plan.estimated_nvme_miss_bytes_per_tok = if cold_read_bytes > 0 {
                ((active_expert_bytes as f64) * miss_ratio)
                    .round()
                    .max((cold_read_bytes as f64) * miss_ratio) as u64
            } else {
                ((active_expert_bytes as f64) * miss_ratio).round() as u64
            };
        }

        // Bevy anti-thrash guardrail: disable/tighten prefetch when hit-rate EMA collapses under cold churn.
        if self.tier == PlacementTier::Optimal || self.tier == PlacementTier::Fused {
            self.prefetch_depth = 0;
            return;
        }
        if ema < 0.25 && cold_read_bytes > 0 {
            self.prefetch_depth = 0;
            self.cold_expert_decode_policy = ColdExpertExecutionMode::CpuSimdInPlace;
        } else if ema < 0.45 && cold_read_bytes > 0 {
            self.prefetch_depth = self.prefetch_depth.min(1);
            self.cold_expert_decode_policy = ColdExpertExecutionMode::CpuSimdInPlace;
        } else if ema >= 0.94 {
            self.prefetch_depth = 0;
            self.cold_expert_decode_policy = ColdExpertExecutionMode::StaticHotSet;
        } else if ema >= 0.70 {
            let baseline = self
                .expert_prefetch_plan
                .as_ref()
                .map_or(2, |p| p.prefetch_queue_depth.max(2));
            self.prefetch_depth = self.prefetch_depth.max(baseline);
        }
    }

    /// Reconciles the placement decision after model initialization confirms the actual
    /// execution backend (e.g. if GPU graph build fell back to CPU `SequenceKvState` F32).
    pub fn reconcile_with_runtime_backend(
        &mut self,
        actual_backend: AccelBackend,
        spec: &ModelSpec,
        arch: &ModelArchConfig,
    ) {
        self.active_execution_backend = actual_backend;
        if actual_backend == AccelBackend::Cpu {
            let cpu_layout = ActualKvLayout {
                bytes_per_elem: 4,
                scale_bytes_per_head: 0,
            };
            self.actual_kv_bytes_per_elem = cpu_layout.bytes_per_elem;
            self.kv_scale_bytes_per_head = cpu_layout.scale_bytes_per_head;
            let tier3_cap = (self.tier == PlacementTier::DegradedNvme
                && spec.max_context_len == 0
                && spec.sla_min_kv_tokens == 0)
                .then_some(8192);
            self.estimated_kv_bytes = estimate_kv_bytes_with_cap(spec, arch, cpu_layout, tier3_cap);
            if self.residency.gpu_resident_bytes > 0 {
                self.residency.pinned_ram_bytes = self
                    .residency
                    .pinned_ram_bytes
                    .saturating_add(self.residency.gpu_resident_bytes);
                self.residency.gpu_resident_bytes = 0;
                self.residency.ram_expert_layers = self
                    .residency
                    .ram_expert_layers
                    .saturating_add(self.residency.gpu_expert_layers);
                self.residency.gpu_expert_layers = 0;
                self.vram_hot_expert_slots_per_layer = 0;
                if self.tier == PlacementTier::Optimal {
                    self.tier = PlacementTier::DegradedRam;
                }
                if !self.reason.contains("CPU SequenceKvState fallback") {
                    self.reason
                        .push_str(" [runtime: CPU SequenceKvState fallback (4B/elem KV)]");
                }
            }
        }
    }
}

trait F64SaturateExt {
    fn saturating_add_f64_compat(self, rhs: f64) -> f64;
}

impl F64SaturateExt for f64 {
    fn saturating_add_f64_compat(self, rhs: f64) -> f64 {
        let sum = self + rhs;
        if sum.is_finite() { sum } else { self }
    }
}

/// Computes Windows WDDM safe VRAM budget:
/// `min(available - max(1536 MiB, 8% total), 88% total)`.
pub fn compute_wddm_safe_budget(total_bytes: u64, available_bytes: u64) -> u64 {
    let pct_reserve = (total_bytes as f64 * WINDOWS_WDDM_RESERVE_TOTAL_RATIO) as u64;
    let reserve = pct_reserve.max(WINDOWS_WDDM_MIN_RESERVE_BYTES);
    let after_reserve = available_bytes.saturating_sub(reserve);
    let ratio_cap = (total_bytes as f64 * WINDOWS_WDDM_SAFE_VRAM_RATIO) as u64;
    if ratio_cap > 0 {
        after_reserve.min(ratio_cap)
    } else {
        after_reserve
    }
}

/// Computes platform-aware safe VRAM budget prior to deducting runtime activation pools.
/// Explicit `hw.vram_utilization_cap` is enforced as an upper bound on all platforms.
pub fn compute_safe_vram_budget(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    profile: VramSafetyProfile,
) -> u64 {
    let cap = hw.vram_utilization_cap.clamp(0.2, 0.98);
    let cap_base = if device.total_memory_bytes > 0 {
        device.total_memory_bytes
    } else {
        device.available_memory_bytes
    };
    let explicit_cap_bytes = (cap_base as f64 * cap) as u64;

    let base_budget = if profile == VramSafetyProfile::WindowsWddm {
        if device.safe_mem_budget_bytes > 0 {
            let ratio_cap = (device.total_memory_bytes as f64 * WINDOWS_WDDM_SAFE_VRAM_RATIO) as u64;
            if ratio_cap > 0 {
                device.safe_mem_budget_bytes.min(ratio_cap)
            } else {
                device.safe_mem_budget_bytes
            }
        } else {
            compute_wddm_safe_budget(device.total_memory_bytes, device.available_memory_bytes)
        }
    } else if device.safe_mem_budget_bytes > 0 {
        device.safe_mem_budget_bytes
    } else {
        let profile_ratio = match profile {
            VramSafetyProfile::AppleUma => MACOS_UMA_SAFE_RATIO,
            VramSafetyProfile::ComputeHeadless => COMPUTE_HEADLESS_SAFE_RATIO,
            VramSafetyProfile::WindowsWddm => WINDOWS_WDDM_SAFE_VRAM_RATIO,
        };
        (device.available_memory_bytes as f64 * profile_ratio) as u64
    };

    let bounded = if explicit_cap_bytes > 0 {
        base_budget.min(explicit_cap_bytes)
    } else {
        base_budget
    };
    if let Some(override_bytes) = hw.effective_vram_budget_override_bytes() {
        bounded.min(override_bytes)
    } else {
        bounded
    }
}

fn bytes_per_param(quant: QuantizationMode) -> f64 {
    match quant {
        QuantizationMode::Float => 4.0,
        QuantizationMode::Auto
        | QuantizationMode::W8a16
        | QuantizationMode::W8HadamardAuto
        | QuantizationMode::Fp8Native => 1.08,
        QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native => 0.56,
        QuantizationMode::GgufNative => 0.60,
    }
}

/// Validates that a [`ModelSpec`]'s requested quantization mode is compatible with its
/// checkpoint format.
///
/// GGUF checkpoints are pre-quantized and only permit `QuantizationMode::Auto` or
/// `QuantizationMode::GgufNative`.
pub fn validate_spec_quantization(spec: &ModelSpec) -> Result<(), InferError> {
    let spec_path = Path::new(spec.path.trim());
    if crate::loader::gguf::is_gguf_checkpoint_path(spec_path)
        && !matches!(
            spec.quantization,
            QuantizationMode::Auto | QuantizationMode::GgufNative
        )
    {
        return Err(InferError::InvalidRequest(format!(
            "model '{}' points to a GGUF checkpoint ({}) which uses native GGML quantization and cannot be re-quantized as {:?}; use quantization = \"auto\" or \"gguf_native\"",
            spec.id,
            spec.path.trim(),
            spec.quantization
        )));
    }
    Ok(())
}

/// Resolves hardware-compatible quantization mode with graceful legacy-GPU fallback.
fn resolve_quantization_for_hardware(
    device: &HalDeviceInfo,
    requested: QuantizationMode,
    params: u64,
    kv_bytes: u64,
    usable_vram_bytes: u64,
) -> QuantizationMode {
    let best_w8 = if device.supports_hw_fp8 {
        QuantizationMode::Fp8Native
    } else {
        QuantizationMode::W8HadamardAuto
    };
    let best_w4 = if device.supports_hw_nvfp4 {
        QuantizationMode::Nvfp4Native
    } else {
        QuantizationMode::W4Hadamard
    };

    match requested {
        QuantizationMode::Auto => {
            let w8_total = ((params as f64 * bytes_per_param(best_w8)) as u64).saturating_add(kv_bytes);
            if w8_total <= usable_vram_bytes {
                best_w8
            } else {
                // Automatic 4-bit routing: Blackwell sm_120+ -> NVFP4, legacy GPUs/Mac -> W4_HADAMARD
                best_w4
            }
        }
        QuantizationMode::Fp8Native => {
            if device.supports_hw_fp8 {
                QuantizationMode::Fp8Native
            } else {
                QuantizationMode::W8HadamardAuto
            }
        }
        QuantizationMode::Nvfp4Native => {
            if device.supports_hw_nvfp4 {
                QuantizationMode::Nvfp4Native
            } else {
                QuantizationMode::W4Hadamard
            }
        }
        other => other,
    }
}

fn estimate_kv_bytes_for_layout(
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    layout: ActualKvLayout,
) -> u64 {
    estimate_kv_bytes_with_cap(spec, arch, layout, None)
}

fn estimate_kv_bytes_with_cap(
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    layout: ActualKvLayout,
    auto_ctx_cap: Option<usize>,
) -> u64 {
    let kv_elem_bytes = u64::from(layout.bytes_per_elem);
    let kv_scale_bytes = u64::from(layout.scale_bytes_per_head);
    let native_ctx = arch.max_position_embeddings as u64;
    let target_ctx = if spec.max_context_len == 0 {
        match auto_ctx_cap {
            Some(cap) => native_ctx.min(cap as u64),
            None => native_ctx,
        }
    } else {
        u64::from(spec.max_context_len).min(native_ctx)
    };
    let kv_tokens = if spec.sla_min_kv_tokens > 0 {
        target_ctx.min(u64::from(spec.sla_min_kv_tokens))
    } else {
        target_ctx
    };
    let mut total = 0_u64;
    for l in 0..arch.num_hidden_layers {
        if arch.is_linear_attention_layer(l) {
            // Account for GDN recurrent conv_state + ssm_state in FP32.
            let conv_dim = (2 * arch.linear_num_key_heads * arch.linear_key_head_dim
                + arch.linear_num_value_heads * arch.linear_value_head_dim) as u64;
            let conv_bytes = conv_dim
                .saturating_mul(arch.linear_conv_kernel_dim.saturating_sub(1) as u64)
                .saturating_mul(4);
            let ssm_bytes = (arch.linear_num_value_heads as u64)
                .saturating_mul(arch.linear_key_head_dim as u64)
                .saturating_mul(arch.linear_value_head_dim as u64)
                .saturating_mul(4);
            total = total.saturating_add(conv_bytes).saturating_add(ssm_bytes);
            continue;
        }
        if arch.kv_source_layer(l).is_some() {
            continue;
        }
        let is_swa = arch.is_sliding_attention_layer(l);
        let l_tokens = if is_swa {
            arch.sliding_window
                .map_or(kv_tokens, |w| (w as u64).saturating_add(512).min(kv_tokens))
        } else {
            kv_tokens
        };
        let l_kvh = if is_swa {
            arch.num_key_value_heads as u64
        } else {
            arch.num_global_key_value_heads
                .unwrap_or(arch.num_key_value_heads) as u64
        };
        let l_hd = if is_swa {
            arch.head_dim as u64
        } else {
            arch.global_head_dim.unwrap_or(arch.head_dim) as u64
        };
        let per_side_per_tok = l_kvh
            .saturating_mul(l_hd)
            .saturating_mul(kv_elem_bytes)
            .saturating_add(l_kvh.saturating_mul(kv_scale_bytes));
        total = total.saturating_add(2_u64.saturating_mul(per_side_per_tok).saturating_mul(l_tokens));
    }
    total
}

fn split_backbone_and_expert_bytes(
    arch: &ModelArchConfig,
    weight_bytes: u64,
    bpp: f64,
) -> (u64, u64) {
    if !arch.is_moe() {
        return (weight_bytes, 0);
    }
    let routed_params = (arch.num_hidden_layers as u64)
        .saturating_mul(arch.num_experts as u64)
        .saturating_mul(3)
        .saturating_mul(arch.hidden_size as u64)
        .saturating_mul(arch.moe_intermediate_size as u64);
    let routed_bytes = ((routed_params as f64) * bpp) as u64;
    let clamped_routed = routed_bytes.min(weight_bytes);
    (weight_bytes.saturating_sub(clamped_routed), clamped_routed)
}

fn active_bytes_per_token(
    arch: &ModelArchConfig,
    backbone_bytes: u64,
    routed_expert_bytes: u64,
) -> u64 {
    if !arch.is_moe() || arch.num_experts == 0 {
        return backbone_bytes;
    }
    let active_ratio =
        (arch.num_experts_per_tok.max(1) as f64 / arch.num_experts as f64).min(1.0);
    let active_expert_bytes = (routed_expert_bytes as f64 * active_ratio) as u64;
    backbone_bytes.saturating_add(active_expert_bytes)
}

struct ExpertPrefetchInput<'a> {
    arch: &'a ModelArchConfig,
    hw: &'a HardwareConfig,
    usable_vram_bytes: u64,
    pinned_ram_budget: u64,
    backbone_and_kv_bytes: u64,
    routed_expert_bytes: u64,
    gpu_bw_gbps: f64,
}

fn build_expert_prefetch_plan(
    inp: &ExpertPrefetchInput<'_>,
) -> (ExpertPrefetchPlan, LayerResidencyBreakdown, f64) {
    let arch = inp.arch;
    let hw = inp.hw;
    let usable_vram_bytes = inp.usable_vram_bytes;
    let pinned_ram_budget = inp.pinned_ram_budget;
    let backbone_and_kv_bytes = inp.backbone_and_kv_bytes;
    let routed_expert_bytes = inp.routed_expert_bytes;
    let gpu_bw_gbps = inp.gpu_bw_gbps;
    let layers = arch.num_hidden_layers.max(1);
    let total_experts = layers.saturating_mul(arch.num_experts.max(1));
    let active_per_layer = arch.num_experts_per_tok.max(1).min(arch.num_experts.max(1));
    let bytes_per_expert = (routed_expert_bytes / total_experts.max(1) as u64).max(1);

    let staging_slots = hw.nvme_expert_staging_slots.max(MIN_NVME_STAGING_SLOTS);
    let prefetch_queue_depth = staging_slots.saturating_mul(active_per_layer as u32);
    let prefetch_staging_bytes = u64::from(staging_slots)
        .saturating_mul(active_per_layer as u64)
        .saturating_mul(bytes_per_expert);

    let memory_pool = usable_vram_bytes.saturating_add(pinned_ram_budget);
    let lru_cache_budget_bytes =
        memory_pool.saturating_sub(backbone_and_kv_bytes.saturating_add(prefetch_staging_bytes));
    let lru_cache_capacity_experts =
        (lru_cache_budget_bytes / bytes_per_expert) as usize;

    let cached_ratio = (lru_cache_capacity_experts as f64 / total_experts.max(1) as f64).min(1.0);
    // Conservative Zipf hot-expert locality bonus bounded to [0.05, 0.90] hit rate.
    let est_hit_rate = (cached_ratio.sqrt()).clamp(0.05, 0.90);
    let active_expert_bytes = (layers as u64)
        .saturating_mul(active_per_layer as u64)
        .saturating_mul(bytes_per_expert);
    let miss_bytes_per_tok =
        ((active_expert_bytes as f64) * (1.0 - est_hit_rate)).round() as u64;

    let gpu_resident_bytes = backbone_and_kv_bytes.min(usable_vram_bytes);
    let pinned_ram_bytes = lru_cache_budget_bytes.min(pinned_ram_budget);
    let nvme_expert_bytes = routed_expert_bytes.saturating_sub(lru_cache_budget_bytes);

    let experts_per_layer_bytes = routed_expert_bytes / layers as u64;
    let gpu_spare = usable_vram_bytes.saturating_sub(backbone_and_kv_bytes);
    let gpu_expert_layers = gpu_spare
        .checked_div(experts_per_layer_bytes)
        .map_or(0, |v| v.min(layers as u64) as usize);
    let ram_expert_layers = pinned_ram_bytes
        .checked_div(experts_per_layer_bytes)
        .map_or(0, |v| v.min(layers.saturating_sub(gpu_expert_layers) as u64) as usize);
    let nvme_expert_layers = layers.saturating_sub(gpu_expert_layers + ram_expert_layers);

    let gpu_tpot = (gpu_resident_bytes as f64 / BYTES_PER_GIB as f64) / gpu_bw_gbps * 1000.0;
    let ram_active_bytes = ((active_expert_bytes as f64) * est_hit_rate) as u64;
    let ram_tpot =
        (ram_active_bytes as f64 / BYTES_PER_GIB as f64) / HOST_PINNED_FALLBACK_BW_GBPS * 1000.0;
    let nvme_tpot =
        (miss_bytes_per_tok as f64 / BYTES_PER_GIB as f64) / NVME_ASYNC_PREFETCH_BW_GBPS * 1000.0;
    // Async prefetch overlaps NVMe DMA with compute; model as max(compute, 0.75 * nvme) + PCIe sync.
    let est_tpot_ms = (gpu_tpot + ram_tpot).max(nvme_tpot * 0.75) + PCIE_TRANSFER_OVERHEAD_MS;

    let plan = ExpertPrefetchPlan {
        strategy: NvmeIoStrategy::AsyncLruPrefetch,
        sync_mmap_rejected: true,
        staging_slots,
        prefetch_queue_depth,
        bytes_per_expert,
        total_routed_experts: total_experts,
        lru_cache_capacity_experts,
        lru_cache_budget_bytes,
        prefetch_staging_bytes,
        active_experts_per_layer: active_per_layer,
        lookahead_layers: (staging_slots as usize).min(layers).max(1),
        estimated_nvme_miss_bytes_per_tok: miss_bytes_per_tok,
    };
    let residency = LayerResidencyBreakdown {
        gpu_resident_bytes,
        pinned_ram_bytes,
        nvme_expert_bytes,
        gpu_expert_layers,
        ram_expert_layers,
        nvme_expert_layers,
    };
    (plan, residency, est_tpot_ms)
}

/// Evaluates `PlacementTier`, resolved quantization, and estimated TPOT (ms/token)
/// using platform-aware `safe_mem_budget_bytes`.
pub fn solve_placement(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    spec: &ModelSpec,
    arch: &ModelArchConfig,
) -> PlacementDecision {
    solve_placement_with_options(device, hw, spec, arch, PlacementOptions::default())
}

/// Evaluates full Waterfall placement with explicit platform/offload options.
pub fn solve_placement_with_options(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    options: PlacementOptions,
) -> PlacementDecision {
    let profile = options
        .platform_override
        .unwrap_or_else(|| VramSafetyProfile::detect(device));
    let mut host_mem = HostMemorySnapshot::probe();
    host_mem.is_windows = profile == VramSafetyProfile::WindowsWddm;
    solve_placement_with_host_memory(device, hw, spec, arch, options, host_mem, None)
}

/// Evaluates full Waterfall placement bound to a live `GlobalMemoryArbitrator`.
pub fn solve_placement_with_arbitrator(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    options: PlacementOptions,
    arbitrator: &GlobalMemoryArbitrator,
) -> PlacementDecision {
    solve_placement_with_env(
        device,
        hw,
        spec,
        arch,
        options,
        PlacementSolverEnv {
            host_memory: arbitrator.host_memory(),
            arbitrator_avail_pinned_bytes: Some(arbitrator.available_pinned_bytes()),
            storage_tier: None,
        },
    )
}

/// Evaluates full Waterfall placement with an explicit [`StorageTierKind`] override.
pub fn solve_placement_with_storage_tier(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    options: PlacementOptions,
    storage_tier: StorageTierKind,
) -> PlacementDecision {
    let profile = options
        .platform_override
        .unwrap_or_else(|| VramSafetyProfile::detect(device));
    let mut host_mem = HostMemorySnapshot::probe();
    host_mem.is_windows = profile == VramSafetyProfile::WindowsWddm;
    solve_placement_with_env(
        device,
        hw,
        spec,
        arch,
        options,
        PlacementSolverEnv {
            host_memory: host_mem,
            arbitrator_avail_pinned_bytes: None,
            storage_tier: Some(storage_tier),
        },
    )
}

/// Evaluates full Waterfall placement with deterministic host memory snapshot and optional
/// arbitrator pinned-RAM ceiling (used both by `ModelPool` and deterministic unit tests).
pub fn solve_placement_with_host_memory(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    options: PlacementOptions,
    host_memory: HostMemorySnapshot,
    arbitrator_avail_pinned_bytes: Option<u64>,
) -> PlacementDecision {
    solve_placement_with_env(
        device,
        hw,
        spec,
        arch,
        options,
        PlacementSolverEnv {
            host_memory,
            arbitrator_avail_pinned_bytes,
            storage_tier: None,
        },
    )
}

/// Deterministic host memory + storage tier context for [`solve_placement_with_env`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacementSolverEnv {
    pub host_memory: HostMemorySnapshot,
    pub arbitrator_avail_pinned_bytes: Option<u64>,
    pub storage_tier: Option<StorageTierKind>,
}

/// Evaluates full Waterfall placement with deterministic host memory snapshot, optional
/// arbitrator pinned-RAM ceiling, and explicit/probed [`StorageTierKind`] guardrail.
pub fn solve_placement_with_env(
    device: &HalDeviceInfo,
    hw: &HardwareConfig,
    spec: &ModelSpec,
    arch: &ModelArchConfig,
    options: PlacementOptions,
    env: PlacementSolverEnv,
) -> PlacementDecision {
    let host_memory = env.host_memory;
    let arbitrator_avail_pinned_bytes = env.arbitrator_avail_pinned_bytes;
    let (resolved_storage_tier, storage_verified) =
        resolve_storage_tier_for_placement(spec, hw, env.storage_tier);
    let profile = options
        .platform_override
        .unwrap_or_else(|| VramSafetyProfile::detect(device));
    let safe_budget = compute_safe_vram_budget(device, hw, profile);
    let wddm_safe_budget_bytes = if profile == VramSafetyProfile::WindowsWddm {
        safe_budget
    } else {
        compute_wddm_safe_budget(device.total_memory_bytes, device.available_memory_bytes)
    };

    let sandbox_overhead = (GRAPH_ACTIVATION_POOL_BYTES + MAX_WORKSPACE_ARENA_BYTES)
        .min(safe_budget / 16);
    let usable_vram_bytes = safe_budget.saturating_sub(sandbox_overhead);

    let params = arch.estimated_param_count();
    let kv_layout = resolve_actual_kv_layout(device, spec, false);
    let kv_bytes = estimate_kv_bytes_for_layout(spec, arch, kv_layout);
    let spec_path = Path::new(spec.path.trim());
    let is_gguf = crate::loader::gguf::is_gguf_checkpoint_path(spec_path);
    let gguf_file_bytes = if is_gguf && spec.path.trim().to_ascii_lowercase().ends_with(".gguf") {
        std::fs::metadata(spec_path).ok().map(|m| m.len())
    } else if spec_path.is_dir() {
        crate::loader::gguf::collect_primary_gguf_shards(spec_path)
            .ok()
            .filter(|shards| !shards.is_empty())
            .map(|shards| {
                shards
                    .iter()
                    .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
                    .sum::<u64>()
            })
            .filter(|&sum| sum > 0)
    } else {
        None
    };
    let resolved_quant = if is_gguf || spec.quantization == QuantizationMode::GgufNative {
        QuantizationMode::GgufNative
    } else {
        resolve_quantization_for_hardware(
            device,
            spec.quantization,
            params,
            kv_bytes,
            usable_vram_bytes,
        )
    };
    let bpp = bytes_per_param(resolved_quant);
    let weight_bytes = gguf_file_bytes.unwrap_or((params as f64 * bpp) as u64);
    let effective_bpp = if params > 0 && gguf_file_bytes.is_some() {
        weight_bytes as f64 / params as f64
    } else {
        bpp
    };
    let total_needed = weight_bytes.saturating_add(kv_bytes);
    let tier3_kv_bytes = if spec.max_context_len == 0 && spec.sla_min_kv_tokens == 0 {
        estimate_kv_bytes_with_cap(spec, arch, kv_layout, Some(8192))
    } else {
        kv_bytes
    };
    let tier3_total_needed = weight_bytes.saturating_add(tier3_kv_bytes);

    let (backbone_bytes, routed_expert_bytes) =
        split_backbone_and_expert_bytes(arch, weight_bytes, effective_bpp);
    let active_bytes = active_bytes_per_token(arch, backbone_bytes, routed_expert_bytes);

    let configured_moe_pinned_bytes = hw.effective_moe_pinned_bytes();
    let os_capped_moe_bytes = if host_memory.total_ram_bytes > 0 {
        GlobalMemoryArbitrator::compute_pinned_ceiling_bytes(
            configured_moe_pinned_bytes,
            host_memory.free_ram_bytes,
            host_memory.total_ram_bytes,
            host_memory.is_windows,
        )
    } else {
        configured_moe_pinned_bytes
    };
    let pinned_ram_budget = match arbitrator_avail_pinned_bytes {
        Some(avail) => os_capped_moe_bytes.min(avail),
        None => os_capped_moe_bytes,
    };
    let nvme_weight_budget = if resolved_storage_tier == StorageTierKind::NvmeLocal {
        hw.prism_max_disk_gb
            .max(256)
            .saturating_mul(BYTES_PER_GIB)
            .max(weight_bytes)
    } else {
        hw.prism_max_disk_gb
            .max(256)
            .saturating_mul(BYTES_PER_GIB)
    };
    let ram_total_budget = usable_vram_bytes.saturating_add(pinned_ram_budget);
    let nvme_total_budget = ram_total_budget.saturating_add(nvme_weight_budget);
    let gpu_bw = device.est_bandwidth_gbps.max(10.0);
    let has_cpu_host_winner = !device.is_unified_memory && device.backend != AccelBackend::Cpu;
    let default_cold_decode = select_cold_expert_execution_mode(
        ColdExpertPhase::Decode,
        1,
        4,
        has_cpu_host_winner,
        device.is_unified_memory,
        None,
    );
    let default_cold_prefill = select_cold_expert_execution_mode(
        ColdExpertPhase::Prefill,
        8,
        4,
        has_cpu_host_winner,
        device.is_unified_memory,
        None,
    );

    let make_draft = |tier: PlacementTier,
                      est_tpot_ms: f64,
                      residency: LayerResidencyBreakdown,
                      expert_prefetch_plan: Option<ExpertPrefetchPlan>,
                      vram_hot_expert_slots_per_layer: usize,
                      cold_expert_prefill_policy: ColdExpertExecutionMode,
                      cold_expert_decode_policy: ColdExpertExecutionMode,
                      prefetch_depth: u32,
                      storage_guardrail: StorageGuardrailStatus,
                      reason: String|
     -> PlacementDecision {
        finalize_decision(
            DecisionDraft {
                tier,
                resolved_quantization: resolved_quant,
                est_tpot_ms,
                estimated_weight_bytes: weight_bytes,
                estimated_kv_bytes: kv_bytes,
                usable_vram_bytes,
                wddm_safe_budget_bytes,
                residency,
                expert_prefetch_plan,
                reason,
                actual_kv_bytes_per_elem: kv_layout.bytes_per_elem,
                kv_scale_bytes_per_head: kv_layout.scale_bytes_per_head,
                vram_hot_expert_slots_per_layer,
                cold_expert_prefill_policy,
                cold_expert_decode_policy,
                prefetch_depth,
                pinned_moe_budget_bytes: pinned_ram_budget,
                active_execution_backend: device.backend,
                storage_tier: resolved_storage_tier,
                storage_guardrail,
            },
            spec,
        )
    };

    // Tier 1: Optimal (FullGpu)
    if total_needed <= usable_vram_bytes {
        let est_tpot_ms = (active_bytes as f64 / BYTES_PER_GIB as f64) / gpu_bw * 1000.0;
        let layers = arch.num_hidden_layers;
        let hot_slots = if arch.is_moe() { arch.num_experts } else { 0 };
        let residency = LayerResidencyBreakdown {
            gpu_resident_bytes: weight_bytes,
            gpu_expert_layers: if arch.is_moe() { layers } else { 0 },
            ..LayerResidencyBreakdown::default()
        };
        return make_draft(
            PlacementTier::Optimal,
            est_tpot_ms,
            residency,
            None,
            hot_slots,
            ColdExpertExecutionMode::StaticHotSet,
            ColdExpertExecutionMode::StaticHotSet,
            0,
            StorageGuardrailStatus::NotRequired,
            format!(
                "fits in fast device memory with {:?} ({:.2} GiB <= {:.2} GiB)",
                resolved_quant,
                total_needed as f64 / BYTES_PER_GIB as f64,
                usable_vram_bytes as f64 / BYTES_PER_GIB as f64
            ),
        );
    }

    // Tier 2: DegradedRam (GPU + Host Pinned RAM)
    if total_needed <= ram_total_budget {
        let layers = arch.num_hidden_layers.max(1);
        let backbone_and_kv = backbone_bytes.saturating_add(kv_bytes);

        if arch.is_moe() && backbone_and_kv <= usable_vram_bytes {
            let spare_vram = usable_vram_bytes.saturating_sub(backbone_and_kv);
            let expert_per_layer = (routed_expert_bytes / layers as u64).max(1);
            let gpu_expert_layers = (spare_vram / expert_per_layer).min(layers as u64) as usize;
            let ram_expert_layers = layers.saturating_sub(gpu_expert_layers);
            let gpu_expert_bytes = (gpu_expert_layers as u64).saturating_mul(expert_per_layer);
            let pinned_ram_bytes = routed_expert_bytes.saturating_sub(gpu_expert_bytes);
            let gpu_resident_bytes = backbone_bytes.saturating_add(gpu_expert_bytes);
            let single_expert_bytes = (routed_expert_bytes
                / layers.saturating_mul(arch.num_experts.max(1)).max(1) as u64)
                .max(1);
            let hot_slots_per_layer = ((spare_vram / layers as u64) / single_expert_bytes)
                .min(arch.num_experts as u64) as usize;
            let active_ratio =
                (arch.num_experts_per_tok.max(1) as f64 / arch.num_experts.max(1) as f64).min(1.0);
            let active_gpu =
                backbone_bytes.saturating_add((gpu_expert_bytes as f64 * active_ratio) as u64);
            let active_ram = (pinned_ram_bytes as f64 * active_ratio) as u64;
            let est_tpot_ms = ((active_gpu as f64 / BYTES_PER_GIB as f64) / gpu_bw
                + (active_ram as f64 / BYTES_PER_GIB as f64) / HOST_PINNED_FALLBACK_BW_GBPS)
                * 1000.0
                + PCIE_TRANSFER_OVERHEAD_MS;
            let residency = LayerResidencyBreakdown {
                gpu_resident_bytes,
                pinned_ram_bytes,
                gpu_expert_layers,
                ram_expert_layers,
                ..LayerResidencyBreakdown::default()
            };
            let prefetch_depth = hw.nvme_expert_staging_slots.max(MIN_NVME_STAGING_SLOTS);
            return make_draft(
                PlacementTier::DegradedRam,
                est_tpot_ms,
                residency,
                None,
                hot_slots_per_layer,
                default_cold_prefill,
                default_cold_decode,
                prefetch_depth,
                StorageGuardrailStatus::NotRequired,
                format!(
                    "MoE P0+P1+P2 pinned on GPU; {gpu_expert_layers}/{layers} expert layers on GPU, {ram_expert_layers}/{layers} spilled to host pinned RAM ({:?})",
                    resolved_quant
                ),
            );
        }

        let gpu_weight_cap = usable_vram_bytes.saturating_sub(kv_bytes);
        let gpu_resident_bytes = weight_bytes.min(gpu_weight_cap);
        let pinned_ram_bytes = weight_bytes.saturating_sub(gpu_resident_bytes);
        let host_bw = if device.is_unified_memory { gpu_bw } else { HOST_PINNED_FALLBACK_BW_GBPS };
        let est_tpot_ms = ((gpu_resident_bytes as f64 / BYTES_PER_GIB as f64) / gpu_bw
            + (pinned_ram_bytes as f64 / BYTES_PER_GIB as f64) / host_bw)
            * 1000.0
            + if device.is_unified_memory { 0.0 } else { PCIE_TRANSFER_OVERHEAD_MS };
        let est_tok_s = if est_tpot_ms > 0.0 { 1000.0 / est_tpot_ms } else { 0.0 };
        let residency = LayerResidencyBreakdown {
            gpu_resident_bytes,
            pinned_ram_bytes,
            ..LayerResidencyBreakdown::default()
        };
        if !arch.is_moe() && est_tok_s < DENSE_OFFLOAD_MIN_TOK_PER_SEC && !options.allow_degraded_offload {
            return make_draft(
                PlacementTier::Fused,
                est_tpot_ms,
                residency,
                None,
                0,
                ColdExpertExecutionMode::StaticHotSet,
                ColdExpertExecutionMode::StaticHotSet,
                0,
                StorageGuardrailStatus::NotRequired,
                format!(
                    "dense P2 host-RAM spill estimated at {est_tok_s:.2} tok/s (< {DENSE_OFFLOAD_MIN_TOK_PER_SEC:.1} tok/s guard); fused unless degraded offload explicitly allowed"
                ),
            );
        }
        return make_draft(
            PlacementTier::DegradedRam,
            est_tpot_ms,
            residency,
            None,
            0,
            default_cold_prefill,
            default_cold_decode,
            if arch.is_moe() { MIN_NVME_STAGING_SLOTS } else { 0 },
            StorageGuardrailStatus::NotRequired,
            format!(
                "exceeds fast VRAM budget ({:?}); spilling {:.2} GiB cold weights to host pinned RAM",
                resolved_quant,
                pinned_ram_bytes as f64 / BYTES_PER_GIB as f64
            ),
        );
    }

    // Tier 3: DegradedNvme (100B+ MoE expert-level async LRU + prefetch; NO sync mmap)
    if tier3_total_needed <= nvme_total_budget {
        let fuse_tpot = f64::from(spec.hard_fuse_tpot_ms.saturating_add(1));
        if !arch.is_moe() {
            return make_draft(
                PlacementTier::Fused,
                fuse_tpot,
                LayerResidencyBreakdown::default(),
                None,
                0,
                ColdExpertExecutionMode::StaticHotSet,
                ColdExpertExecutionMode::StaticHotSet,
                0,
                StorageGuardrailStatus::NotRequired,
                "dense model exceeds VRAM + host pinned RAM; synchronous mmap weight streaming is strictly rejected".to_owned(),
            );
        }
        let backbone_and_kv = backbone_bytes.saturating_add(tier3_kv_bytes);
        let backbone_budget = usable_vram_bytes.saturating_add(pinned_ram_budget / 2);
        if hw.nvme_expert_staging_slots == 0 || backbone_and_kv > backbone_budget {
            return make_draft(
                PlacementTier::Fused,
                fuse_tpot,
                LayerResidencyBreakdown::default(),
                None,
                0,
                ColdExpertExecutionMode::StaticHotSet,
                ColdExpertExecutionMode::StaticHotSet,
                0,
                StorageGuardrailStatus::NotRequired,
                "MoE backbone or NVMe staging slots insufficient for async expert LRU offload".to_owned(),
            );
        }
        let guardrail = evaluate_storage_guardrail(resolved_storage_tier, storage_verified);
        if !guardrail.allow_online_degraded_nvme {
            let reject_reason = guardrail.message.unwrap_or_else(|| {
                "Rejected (OfflineBatchRequired): storage tier does not permit online DegradedNvme random expert paging; sync .prism to local NVMe cache or use --mode offline-batch".to_owned()
            });
            return make_draft(
                PlacementTier::Fused,
                fuse_tpot,
                LayerResidencyBreakdown::default(),
                None,
                0,
                ColdExpertExecutionMode::StaticHotSet,
                ColdExpertExecutionMode::StaticHotSet,
                0,
                guardrail.status,
                reject_reason,
            );
        }
        let (plan, residency, est_tpot_ms) = build_expert_prefetch_plan(&ExpertPrefetchInput {
            arch,
            hw,
            usable_vram_bytes,
            pinned_ram_budget,
            backbone_and_kv_bytes: backbone_and_kv,
            routed_expert_bytes,
            gpu_bw_gbps: gpu_bw,
        });
        let layers = arch.num_hidden_layers.max(1);
        let hot_slots_per_layer = (plan.lru_cache_capacity_experts / layers).min(arch.num_experts);
        let prefetch_depth = plan.prefetch_queue_depth;
        let mut reason = format!(
            "100B+ MoE DegradedNvme async LRU prefetch ({:?}, sync_mmap=forbidden, slots={}, lru_cap={} experts, storage={})",
            resolved_quant,
            plan.staging_slots,
            plan.lru_cache_capacity_experts,
            resolved_storage_tier.as_str()
        );
        if let Some(warn) = guardrail.message {
            reason.push(' ');
            reason.push_str(&warn);
        }
        let mut decision = make_draft(
            PlacementTier::DegradedNvme,
            est_tpot_ms,
            residency,
            Some(plan),
            hot_slots_per_layer,
            default_cold_prefill,
            default_cold_decode,
            prefetch_depth,
            guardrail.status,
            reason,
        );
        decision.estimated_kv_bytes = tier3_kv_bytes;
        return decision;
    }

    // Tier 4: Fused
    make_draft(
        PlacementTier::Fused,
        (weight_bytes as f64 / BYTES_PER_GIB as f64) * 1000.0,
        LayerResidencyBreakdown::default(),
        None,
        0,
        ColdExpertExecutionMode::StaticHotSet,
        ColdExpertExecutionMode::StaticHotSet,
        0,
        StorageGuardrailStatus::NotRequired,
        "model footprint exceeds VRAM + host pinned RAM + NVMe expert staging budget".to_owned(),
    )
}

fn resolve_storage_tier_for_placement(
    spec: &ModelSpec,
    hw: &HardwareConfig,
    explicit: Option<StorageTierKind>,
) -> (StorageTierKind, bool) {
    if let Some(tier) = explicit {
        return (tier, true);
    }
    let raw_path = spec.path.trim();
    let lower = raw_path.to_ascii_lowercase();
    let is_unc_network = lower.starts_with("\\\\?\\unc\\")
        || (raw_path.starts_with("\\\\")
            && !raw_path.starts_with("\\\\?\\")
            && !raw_path.starts_with("\\\\.\\"));
    if is_unc_network
        || lower.starts_with("smb://")
        || lower.starts_with("cifs://")
        || lower.starts_with("nfs://")
        || lower.starts_with("afp://")
    {
        return (StorageTierKind::NetworkShare, true);
    }
    if raw_path.is_empty() || raw_path.starts_with("logical://") {
        let l3_dir = hw.radix_l3_nvme_dir.trim();
        if !l3_dir.is_empty()
            && Path::new(l3_dir).exists()
            && let Ok(probe) = AsyncStorageEngine::probe_path_tier(Path::new(l3_dir))
        {
            return (probe.tier_kind, true);
        }
        return (StorageTierKind::Unknown, false);
    }

    let candidate = Path::new(raw_path);
    let has_real_backing = candidate.exists()
        || candidate
            .parent()
            .is_some_and(|p| !p.as_os_str().is_empty() && p.exists());
    if !has_real_backing {
        return (StorageTierKind::Unknown, false);
    }
    match AsyncStorageEngine::probe_path_tier(candidate) {
        Ok(probe) => (probe.tier_kind, true),
        Err(_) => (StorageTierKind::Unknown, true),
    }
}

struct DecisionDraft {
    tier: PlacementTier,
    resolved_quantization: QuantizationMode,
    est_tpot_ms: f64,
    estimated_weight_bytes: u64,
    estimated_kv_bytes: u64,
    usable_vram_bytes: u64,
    wddm_safe_budget_bytes: u64,
    residency: LayerResidencyBreakdown,
    expert_prefetch_plan: Option<ExpertPrefetchPlan>,
    reason: String,
    actual_kv_bytes_per_elem: u8,
    kv_scale_bytes_per_head: u8,
    vram_hot_expert_slots_per_layer: usize,
    cold_expert_prefill_policy: ColdExpertExecutionMode,
    cold_expert_decode_policy: ColdExpertExecutionMode,
    prefetch_depth: u32,
    pinned_moe_budget_bytes: u64,
    active_execution_backend: AccelBackend,
    storage_tier: StorageTierKind,
    storage_guardrail: StorageGuardrailStatus,
}

fn finalize_decision(draft: DecisionDraft, spec: &ModelSpec) -> PlacementDecision {
    let tpot_ceiling_ms = if draft.tier == PlacementTier::DegradedNvme
        && draft.storage_tier == StorageTierKind::NvmeLocal
    {
        f64::from(spec.hard_fuse_tpot_ms.max(15_000))
    } else {
        f64::from(spec.hard_fuse_tpot_ms.max(1))
    };
    let final_tier = if draft.est_tpot_ms > tpot_ceiling_ms {
        PlacementTier::Fused
    } else {
        draft.tier
    };
    PlacementDecision {
        tier: final_tier,
        resolved_quantization: draft.resolved_quantization,
        est_tpot_ms: draft.est_tpot_ms,
        estimated_weight_bytes: draft.estimated_weight_bytes,
        estimated_kv_bytes: draft.estimated_kv_bytes,
        usable_vram_bytes: draft.usable_vram_bytes,
        wddm_safe_budget_bytes: draft.wddm_safe_budget_bytes,
        residency: draft.residency,
        expert_prefetch_plan: draft.expert_prefetch_plan,
        sync_mmap_forbidden: true,
        reason: draft.reason,
        actual_kv_bytes_per_elem: draft.actual_kv_bytes_per_elem,
        kv_scale_bytes_per_head: draft.kv_scale_bytes_per_head,
        vram_hot_expert_slots_per_layer: draft.vram_hot_expert_slots_per_layer,
        cold_expert_prefill_policy: draft.cold_expert_prefill_policy,
        cold_expert_decode_policy: draft.cold_expert_decode_policy,
        prefetch_depth: draft.prefetch_depth,
        pinned_moe_budget_bytes: draft.pinned_moe_budget_bytes,
        measured_cold_read_bytes: 0,
        measured_hit_rate_ema: None,
        active_execution_backend: draft.active_execution_backend,
        storage_tier: draft.storage_tier,
        storage_guardrail: draft.storage_guardrail,
    }
}

#[cfg(test)]
mod tests {
    use prism_hal::{HalDeviceInfo, StorageTierKind};
    use prism_protocol::{
        AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec, PlacementTier, QuantizationMode,
    };

    use super::{
        PlacementOptions, StorageGuardrailStatus, VramSafetyProfile, solve_placement,
        solve_placement_with_storage_tier,
    };
    use crate::placement::config::ModelArchConfig;

    fn make_rtx5080() -> HalDeviceInfo {
        let gib = 1024_u64 * 1024 * 1024;
        HalDeviceInfo {
            abi_version: 200,
            backend: AccelBackend::Cuda,
            total_memory_bytes: 16 * gib,
            available_memory_bytes: 15 * gib,
            safe_mem_budget_bytes: 14 * gib,
            est_bandwidth_gbps: 960.0,
            is_unified_memory: false,
            weight_layout_ver: 2,
            supports_hw_fp8: true,
            supports_hw_nvfp4: true,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: "sm_120".to_owned(),
            device_name: "RTX 5080".to_owned(),
        }
    }

    fn make_110b_moe() -> Result<(ModelArchConfig, ModelSpec, HardwareConfig), Box<dyn std::error::Error>> {
        let moe_110b_json = r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 4096,
            "intermediate_size": 8192,
            "moe_intermediate_size": 1536,
            "num_experts": 128,
            "num_experts_per_tok": 4,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#;
        let arch = ModelArchConfig::from_json_str(moe_110b_json)?;
        let hw = HardwareConfig {
            radix_l2_pinned_gb: 24,
            moe_pinned_gb: Some(24),
            radix_l3_max_gb: 128,
            nvme_expert_staging_slots: 4,
            ..HardwareConfig::default()
        };
        let spec = ModelSpec {
            id: "moe-110b-a4b".to_owned(),
            aliases: Vec::new(),
            path: "logical://moe-110b-a4b".to_owned(),
            task: Default::default(),
            quantization: QuantizationMode::Auto,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: Default::default(),
            max_context_len: 8192,
            sla_min_kv_tokens: 8192,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 250,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        Ok((arch, spec, hw))
    }

    #[test]
    fn storage_guardrail_rejects_network_share_and_hdd_while_nvme_local_succeeds()
    -> Result<(), Box<dyn std::error::Error>> {
        let rtx5080 = make_rtx5080();
        let (arch, mut spec, hw) = make_110b_moe()?;
        let opts = PlacementOptions {
            allow_degraded_offload: true,
            platform_override: Some(VramSafetyProfile::WindowsWddm),
        };

        // 1. NvmeLocal permits online DegradedNvme expert paging.
        let dec_nvme = solve_placement_with_storage_tier(
            &rtx5080,
            &hw,
            &spec,
            &arch,
            opts,
            StorageTierKind::NvmeLocal,
        );
        assert_eq!(dec_nvme.tier, PlacementTier::DegradedNvme);
        assert_eq!(dec_nvme.storage_tier, StorageTierKind::NvmeLocal);
        assert_eq!(
            dec_nvme.storage_guardrail,
            StorageGuardrailStatus::AllowedNvmeLocal
        );
        assert!(dec_nvme.expert_prefetch_plan.is_some());

        // 2. SataSsd allows DegradedNvme with an explicit warning.
        let dec_sata = solve_placement_with_storage_tier(
            &rtx5080,
            &hw,
            &spec,
            &arch,
            opts,
            StorageTierKind::SataSsd,
        );
        assert_eq!(dec_sata.tier, PlacementTier::DegradedNvme);
        assert_eq!(
            dec_sata.storage_guardrail,
            StorageGuardrailStatus::AllowedSataSsdWithWarning
        );
        assert!(dec_sata.reason.contains("warning:"));
        assert!(dec_sata.reason.contains("SATA SSD"));

        // 3. NetworkShare (SMB/NAS) strictly forbids online DegradedNvme random paging.
        let dec_smb = solve_placement_with_storage_tier(
            &rtx5080,
            &hw,
            &spec,
            &arch,
            opts,
            StorageTierKind::NetworkShare,
        );
        assert_eq!(dec_smb.tier, PlacementTier::Fused);
        assert_eq!(
            dec_smb.storage_guardrail,
            StorageGuardrailStatus::RejectedOfflineBatchRequired
        );
        assert!(dec_smb.expert_prefetch_plan.is_none());
        assert_eq!(dec_smb.prefetch_depth, 0);
        assert!(dec_smb.reason.contains("Rejected"));
        assert!(dec_smb.reason.contains("OfflineBatchRequired"));
        assert!(dec_smb.reason.contains("--mode offline-batch"));

        // 4. HddRotational strictly forbids online DegradedNvme random paging.
        let dec_hdd = solve_placement_with_storage_tier(
            &rtx5080,
            &hw,
            &spec,
            &arch,
            opts,
            StorageTierKind::HddRotational,
        );
        assert_eq!(dec_hdd.tier, PlacementTier::Fused);
        assert_eq!(
            dec_hdd.storage_guardrail,
            StorageGuardrailStatus::RejectedOfflineBatchRequired
        );
        assert!(dec_hdd.expert_prefetch_plan.is_none());
        assert!(dec_hdd.reason.contains("OfflineBatchRequired"));
        assert!(dec_hdd.reason.contains("--mode offline-batch"));

        // 5. Explicit Unknown tier also rejects DegradedNvme.
        let dec_unknown = solve_placement_with_storage_tier(
            &rtx5080,
            &hw,
            &spec,
            &arch,
            opts,
            StorageTierKind::Unknown,
        );
        assert_eq!(dec_unknown.tier, PlacementTier::Fused);
        assert_eq!(
            dec_unknown.storage_guardrail,
            StorageGuardrailStatus::RejectedOfflineBatchRequired
        );

        // 6. Auto-probing an SMB/UNC ModelSpec path automatically rejects DegradedNvme.
        spec.path = r"\\nas-storage\models\moe-110b.prism".to_owned();
        let dec_unc = solve_placement(&rtx5080, &hw, &spec, &arch);
        assert_eq!(dec_unc.tier, PlacementTier::Fused);
        assert_eq!(dec_unc.storage_tier, StorageTierKind::NetworkShare);
        assert_eq!(
            dec_unc.storage_guardrail,
            StorageGuardrailStatus::RejectedOfflineBatchRequired
        );
        Ok(())
    }

    #[test]
    fn network_share_still_permits_optimal_vram_residency() -> Result<(), Box<dyn std::error::Error>>
    {
        let rtx5080 = make_rtx5080();
        let qwen_small = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": 151936,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 32768
            }"#,
        )?;
        let (_, mut spec, hw) = make_110b_moe()?;
        spec.id = "qwen3-1.7b".to_owned();
        spec.path = "smb://nas.local/models/qwen3-1.7b.prism".to_owned();
        let dec = solve_placement_with_storage_tier(
            &rtx5080,
            &hw,
            &spec,
            &qwen_small,
            PlacementOptions::default(),
            StorageTierKind::NetworkShare,
        );
        assert_eq!(dec.tier, PlacementTier::Optimal);
        assert_eq!(
            dec.storage_guardrail,
            StorageGuardrailStatus::NotRequired
        );
        Ok(())
    }

    #[test]
    fn large_229b_moe_on_16gb_vram_31gb_ram_local_nvme_resolves_degraded_nvme()
    -> Result<(), Box<dyn std::error::Error>> {
        let gib = 1024_u64 * 1024 * 1024;
        let rtx5080 = make_rtx5080();
        let minimax_like = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "minimax_m2",
                "architectures": ["MiniMaxM2ForCausalLM"],
                "vocab_size": 200064,
                "hidden_size": 3072,
                "intermediate_size": 3072,
                "moe_intermediate_size": 1536,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 62,
                "num_attention_heads": 48,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 196608
            }"#,
        )?;
        let hw = HardwareConfig {
            radix_l3_max_gb: 64,
            nvme_expert_staging_slots: 4,
            ..HardwareConfig::default()
        };
        let mut spec = make_110b_moe()?.1;
        spec.id = "minimax-m2.5-q4km".to_owned();
        spec.max_context_len = 0;
        spec.sla_min_kv_tokens = 0;
        spec.hard_fuse_tpot_ms = 250;

        let host_mem = crate::placement::arbitrator::HostMemorySnapshot {
            total_ram_bytes: 31 * gib,
            free_ram_bytes: 24 * gib,
            is_windows: false,
        };
        let dec = super::solve_placement_with_env(
            &rtx5080,
            &hw,
            &spec,
            &minimax_like,
            PlacementOptions {
                allow_degraded_offload: false,
                platform_override: Some(VramSafetyProfile::WindowsWddm),
            },
            super::PlacementSolverEnv {
                host_memory: host_mem,
                arbitrator_avail_pinned_bytes: Some(20 * gib),
                storage_tier: Some(StorageTierKind::NvmeLocal),
            },
        );
        assert_eq!(dec.tier, PlacementTier::DegradedNvme);
        assert_eq!(dec.storage_guardrail, StorageGuardrailStatus::AllowedNvmeLocal);
        assert!(dec.expert_prefetch_plan.is_some());
        assert!(dec.estimated_kv_bytes < 4 * gib);
        Ok(())
    }

    #[test]
    fn gguf_checkpoint_resolves_gguf_native_with_actual_shard_bytes_and_rejects_requant()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let gguf_dir = tmp.path().join("qwen3_gguf");
        std::fs::create_dir_all(&gguf_dir)?;
        let main_shard = gguf_dir.join("Qwen3-4B-Q4_K_M.gguf");
        let mmproj_sidecar = gguf_dir.join("Qwen3-4B-mmproj.gguf");
        let shard_size = 64 * 1024_usize;
        std::fs::write(&main_shard, vec![0xABu8; shard_size])?;
        std::fs::write(&mmproj_sidecar, vec![0xCDu8; 32 * 1024])?;

        let rtx5080 = make_rtx5080();
        let hw = HardwareConfig::default();
        let arch = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": 151936,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 32768
            }"#,
        )?;
        let mut spec = make_110b_moe()?.1;
        spec.id = "qwen3-4b-gguf".to_owned();
        spec.path = gguf_dir.to_string_lossy().into_owned();
        spec.quantization = QuantizationMode::Auto;

        super::validate_spec_quantization(&spec)?;
        let dec = solve_placement(&rtx5080, &hw, &spec, &arch);
        assert_eq!(dec.tier, PlacementTier::Optimal);
        assert_eq!(dec.resolved_quantization, QuantizationMode::GgufNative);
        assert_eq!(dec.estimated_weight_bytes, shard_size as u64);
        assert!(dec.reason.contains("GgufNative"), "reason={}", dec.reason);
        assert!(!dec.reason.contains("Fp8Native"));
        assert!(!dec.reason.contains("W8HadamardAuto"));

        spec.quantization = QuantizationMode::GgufNative;
        super::validate_spec_quantization(&spec)?;

        for forbidden in [
            QuantizationMode::W4Hadamard,
            QuantizationMode::W8HadamardAuto,
            QuantizationMode::Fp8Native,
            QuantizationMode::Nvfp4Native,
            QuantizationMode::Float,
        ] {
            spec.quantization = forbidden;
            let err = super::validate_spec_quantization(&spec)
                .err()
                .ok_or("expected GGUF re-quantization rejection")?;
            assert!(
                err.to_string().contains("native GGML quantization"),
                "unexpected error for {forbidden:?}: {err}"
            );
        }
        Ok(())
    }

    #[test]
    fn vulkan_graph_capture_resolves_kv8_layout_with_cpu_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut vk_dev = make_rtx5080();
        vk_dev.backend = AccelBackend::Vulkan;
        vk_dev.supports_graph_capture = true;
        let (_, mut spec, _) = make_110b_moe()?;

        let vk_kv8 = super::resolve_actual_kv_layout(&vk_dev, &spec, false);
        assert_eq!(vk_kv8.bytes_per_elem, 1);
        assert_eq!(vk_kv8.scale_bytes_per_head, 4);

        let fallback = super::resolve_actual_kv_layout(&vk_dev, &spec, true);
        assert_eq!(fallback.bytes_per_elem, 4);
        assert_eq!(fallback.scale_bytes_per_head, 0);

        vk_dev.supports_graph_capture = false;
        let non_graph = super::resolve_actual_kv_layout(&vk_dev, &spec, false);
        assert_eq!(non_graph.bytes_per_elem, 4);
        assert_eq!(non_graph.scale_bytes_per_head, 0);

        for backend in [AccelBackend::Metal, AccelBackend::Cuda] {
            let mut gpu = make_rtx5080();
            gpu.backend = backend;
            for (dtype, exp_elem, exp_scale) in [
                (KvCacheDtype::Fp16, 2, 0),
                (KvCacheDtype::Fp8, 1, 0),
                (KvCacheDtype::Int8, 1, 2),
            ] {
                spec.kv_cache_dtype = dtype;
                let layout = super::resolve_actual_kv_layout(&gpu, &spec, false);
                assert_eq!(layout.bytes_per_elem, exp_elem);
                assert_eq!(layout.scale_bytes_per_head, exp_scale);
            }
        }
        Ok(())
    }

    #[test]
    fn real_existing_path_always_marks_storage_verified_and_synthetic_path_stays_unverified()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_, mut spec, _) = make_110b_moe()?;
        let hw = HardwareConfig::default();

        // Synthetic non-existent path stays unverified (`AllowedUnprobedSynthetic` allowed).
        spec.path = "/nonexistent-prism-synthetic-root/model.gguf".to_owned();
        let (syn_tier, syn_verified) =
            super::resolve_storage_tier_for_placement(&spec, &hw, None);
        assert_eq!(syn_tier, StorageTierKind::Unknown);
        assert!(!syn_verified);

        // Real existing path always returns `verified = true` so even Unknown tiers cannot bypass guardrails.
        let tmp = tempfile::tempdir()?;
        let real_file = tmp.path().join("model.gguf");
        std::fs::write(&real_file, b"stub")?;
        spec.path = real_file.to_string_lossy().into_owned();
        let (_, real_verified) = super::resolve_storage_tier_for_placement(&spec, &hw, None);
        assert!(real_verified);
        Ok(())
    }
}
