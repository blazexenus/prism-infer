//! L2 Master `GlobalMemoryArbitrator`, `MemoryDomain` Lease Accounting,
//! `HostRam` Contention Guard, Windows Pinned Cap, and Best-Effort 2MB HugePages.
//!
//! Enforces physical boundaries from `docs/infer/06-tiered-offload-and-storage-engine.md`:
//! 1. Deduplicates multi-API exposures sharing a physical `device_uuid` (CUDA/Metal > Vulkan > CPU).
//! 2. Tracks VRAM/RAM leases per `MemoryDomain` with RAII `MemoryLeaseGuard` (zero lease leaks).
//! 3. Guards `HostRam(numa_id)`: Single-Winner during Decode (`batch_size <= 4`), excluding weak
//!    display iGPUs (`< 2.0 TFLOPS`) and promoting large UMA iGPUs to Tier-1 primary GPU; unlocks
//!    concurrent dGPU + strong iGPU + NPU during Prefill (`batch_size >= 8`) & static side models
//!    (strictly rejecting `CoprocWorkloadKind::DynamicMoeRouting` per D2).
//! 4. Caps host pinned allocations (`Windows: min(cfg, free/2, total-8GiB)`,
//!    `non-Windows: min(cfg, free*75/100)`) and probes 2MB HugePages with clean 4KB fallback.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use prism_hal::{
    CoprocCaps, CoprocRuntime, CoprocWorkloadKind, DeviceTopologyInfo, HalDevice, HalError,
    MemoryDomain, OsMemoryPressureLevel, OsMemoryPressureMonitor, OsMemoryPressureSnapshot,
};
use prism_protocol::{AccelBackend, CoprocBackend, HardwareConfig};
use thiserror::Error;

use crate::error::InferError;

pub const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
pub const WINDOWS_OS_HEADROOM_BYTES: u64 = 8 * BYTES_PER_GIB;
pub const LOW_RAM_CONSERVATIVE_THRESHOLD_BYTES: u64 = 20 * BYTES_PER_GIB;
pub const LOW_RAM_OS_HEADROOM_BYTES: u64 = 4 * BYTES_PER_GIB;
pub const HUGE_PAGE_2MB_BYTES: usize = 2 * 1024 * 1024;
pub const STANDARD_PAGE_4KB_BYTES: usize = 4096;
pub const DECODE_SINGLE_WINNER_MAX_BATCH: usize = 4;
pub const PREFILL_CONCURRENT_MIN_BATCH: usize = 8;
pub const LARGE_UMA_PROMOTE_BYTES: u64 = 32 * BYTES_PER_GIB;
pub const DEFAULT_GRANULE_BYTES: u64 = 2 * 1024 * 1024;
pub const DEFAULT_PRESSURE_WARNING_RATIO: f64 = 0.70;
pub const DEFAULT_PRESSURE_CRITICAL_RATIO: f64 = 0.35;
pub const DEFAULT_PRESSURE_COOLDOWN_MS: u64 = 5_000;
pub const DEFAULT_PRESSURE_RECOVERY_STEP: f64 = 0.20;

/// Returns `true` when running inside WSL2 with Windows WDDM GPU paravirtualization (`/dev/dxg`).
#[must_use]
pub fn is_wsl2_runtime() -> bool {
    #[cfg(target_os = "linux")]
    {
        static IS_WSL2: OnceLock<bool> = OnceLock::new();
        *IS_WSL2.get_or_init(|| std::path::Path::new("/dev/dxg").exists())
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Snapshot of physical host system memory used for pinned RAM ceiling calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemorySnapshot {
    pub total_ram_bytes: u64,
    pub free_ram_bytes: u64,
    pub is_windows: bool,
}

impl HostMemorySnapshot {
    /// Safely probes host physical RAM via the HAL CPU health probe (cross-platform, zero `unsafe`).
    #[must_use]
    pub fn probe() -> Self {
        static CPU_PROBE: OnceLock<Option<HalDevice>> = OnceLock::new();
        let is_windows_or_wsl2 = cfg!(target_os = "windows") || is_wsl2_runtime();
        let cpu_dev = CPU_PROBE.get_or_init(|| HalDevice::initialize(AccelBackend::Cpu, None).ok());
        if let Some(dev) = cpu_dev.as_ref()
            && let Ok(health) = dev.query_device_health()
            && health.vram_total_bytes > 0
        {
            let free = health.vram_total_bytes.saturating_sub(health.vram_used_bytes);
            return Self {
                total_ram_bytes: health.vram_total_bytes,
                free_ram_bytes: free,
                is_windows: is_windows_or_wsl2,
            };
        }
        if let Some(dev) = cpu_dev.as_ref() {
            let info = dev.info();
            if info.total_memory_bytes > 0 {
                return Self {
                    total_ram_bytes: info.total_memory_bytes,
                    free_ram_bytes: info.available_memory_bytes,
                    is_windows: is_windows_or_wsl2,
                };
            }
        }
        Self {
            total_ram_bytes: 0,
            free_ram_bytes: 0,
            is_windows: is_windows_or_wsl2,
        }
    }
}

/// HugePage allocation policy for Tier-2 pinned staging arenas (D4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HugePagePolicy {
    #[default]
    BestEffort2Mb,
    Standard4Kb,
}

/// Effective page size resolved after OS/privilege probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedPageSize {
    Huge2Mb,
    Standard4Kb,
}

/// Descriptor documenting active page size and clean fallback status (never fails startup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HugePageAllocationPlan {
    pub policy: HugePagePolicy,
    pub resolved_page_size: ResolvedPageSize,
    pub page_bytes: usize,
    pub hugepages_available: bool,
    pub fallback_reason: Option<String>,
}

impl HugePageAllocationPlan {
    /// Probes OS hugepage readiness under `policy`, cleanly recording 4KB fallback when unavailable.
    #[must_use]
    pub fn probe(policy: HugePagePolicy) -> Self {
        let (os_supported, pool_or_priv_ok) = detect_host_2mb_hugepages();
        Self::probe_with_flags(policy, os_supported, pool_or_priv_ok)
    }

    /// Deterministic probe helper for unit tests across OS/privilege combinations.
    #[must_use]
    pub fn probe_with_flags(
        policy: HugePagePolicy,
        os_hugepages_available: bool,
        privilege_granted: bool,
    ) -> Self {
        match policy {
            HugePagePolicy::Standard4Kb => Self {
                policy,
                resolved_page_size: ResolvedPageSize::Standard4Kb,
                page_bytes: STANDARD_PAGE_4KB_BYTES,
                hugepages_available: false,
                fallback_reason: None,
            },
            HugePagePolicy::BestEffort2Mb => {
                if os_hugepages_available && privilege_granted {
                    Self {
                        policy,
                        resolved_page_size: ResolvedPageSize::Huge2Mb,
                        page_bytes: HUGE_PAGE_2MB_BYTES,
                        hugepages_available: true,
                        fallback_reason: None,
                    }
                } else {
                    let reason = if !privilege_granted {
                        "2MB hugepages privilege/nr_hugepages unavailable; falling back cleanly to 4KB standard pages"
                    } else {
                        "OS 2MB hugepage pool unavailable; falling back cleanly to 4KB standard pages"
                    };
                    Self {
                        policy,
                        resolved_page_size: ResolvedPageSize::Standard4Kb,
                        page_bytes: STANDARD_PAGE_4KB_BYTES,
                        hugepages_available: false,
                        fallback_reason: Some(reason.to_owned()),
                    }
                }
            }
        }
    }

    /// Rounds `bytes` up to a whole multiple of the resolved page size.
    #[must_use]
    pub const fn align_bytes(&self, bytes: u64) -> u64 {
        let align = self.page_bytes as u64;
        if align <= 1 || bytes == 0 {
            return bytes;
        }
        bytes.saturating_add(align - 1) / align * align
    }
}

fn detect_host_2mb_hugepages() -> (bool, bool) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            let mut free_pages: u64 = 0;
            let mut page_kb: u64 = 0;
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("HugePages_Free:") {
                    free_pages = rest.trim().parse::<u64>().unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("Hugepagesize:") {
                    let num = rest.split_whitespace().next().unwrap_or("0");
                    page_kb = num.parse::<u64>().unwrap_or(0);
                }
            }
            let ok = free_pages > 0 && page_kb == 2048;
            return (ok, ok);
        }
        (false, false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        // Safe-Rust probe without SeLockMemoryPrivilege / superpage syscalls: fall back to 4KB.
        (false, false)
    }
}

/// Errors returned by `GlobalMemoryArbitrator` budget checks and workload admission.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ArbitratorError {
    #[error(
        "memory domain {domain:?} budget exceeded: requested={requested_bytes}, available={available_bytes}, budget={budget_bytes}"
    )]
    BudgetExceeded {
        domain: MemoryDomain,
        requested_bytes: u64,
        available_bytes: u64,
        budget_bytes: u64,
    },
    #[error(
        "pinned host RAM ceiling exceeded: requested={requested_bytes}, available={available_bytes}, ceiling={ceiling_bytes}"
    )]
    PinnedCeilingExceeded {
        requested_bytes: u64,
        available_bytes: u64,
        ceiling_bytes: u64,
    },
    #[error("NPU rejected dynamic MoE routing per D2: {0}")]
    DynamicMoeRoutingForbidden(String),
    #[error(
        "granule pool exhausted for {kind:?}: requested={requested_granules}, free={free_granules}, ceiling={ceiling_granules}"
    )]
    GranulePoolExhausted {
        kind: GranuleKind,
        requested_granules: usize,
        free_granules: usize,
        ceiling_granules: usize,
    },
    #[error(
        "granule transfer insufficient from {from:?} to {to:?}: requested={requested_granules}, held={held_granules}"
    )]
    GranuleTransferInsufficient {
        from: GranuleKind,
        to: GranuleKind,
        requested_granules: usize,
        held_granules: usize,
    },
    #[error("memory arbitrator state lock poisoned")]
    LockPoisoned,
}

impl From<ArbitratorError> for InferError {
    fn from(err: ArbitratorError) -> Self {
        match err {
            ArbitratorError::DynamicMoeRoutingForbidden(_) => Self::InvalidRequest(err.to_string()),
            ArbitratorError::BudgetExceeded { .. }
            | ArbitratorError::PinnedCeilingExceeded { .. }
            | ArbitratorError::GranulePoolExhausted { .. }
            | ArbitratorError::GranuleTransferInsufficient { .. } => {
                Self::PlacementFused(err.to_string())
            }
            ArbitratorError::LockPoisoned => Self::InvalidRequest(err.to_string()),
        }
    }
}

/// Consumer category inside the shared fixed-size [`GranulePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GranuleKind {
    KvSlab,
    MoeExpertSlot,
}

/// Point-in-time accounting snapshot of [`GranulePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GranulePoolStats {
    pub granule_bytes: u64,
    pub max_total_granules: usize,
    pub effective_ceiling_granules: usize,
    pub kv_granules: usize,
    pub moe_granules: usize,
    pub free_granules: usize,
}

/// Shared fixed-size granule pool unifying KV slab and MoE expert slot accounting.
///
/// Supports zero-OS-reallocation granule transfers between KV and MoE consumers inside a
/// single capacity ceiling, plus prioritized pressure shrink (cold MoE slots first, then
/// evictable KV slabs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GranulePool {
    granule_bytes: u64,
    max_total_granules: usize,
    effective_ceiling_granules: usize,
    kv_granules: usize,
    moe_granules: usize,
}

impl GranulePool {
    #[must_use]
    pub const fn new(max_total_granules: usize) -> Self {
        Self::with_granule_bytes(max_total_granules, DEFAULT_GRANULE_BYTES)
    }

    #[must_use]
    pub const fn with_granule_bytes(max_total_granules: usize, granule_bytes: u64) -> Self {
        let unit = if granule_bytes == 0 { 1 } else { granule_bytes };
        Self {
            granule_bytes: unit,
            max_total_granules,
            effective_ceiling_granules: max_total_granules,
            kv_granules: 0,
            moe_granules: 0,
        }
    }

    #[must_use]
    pub fn from_budget_bytes(total_budget_bytes: u64, granule_bytes: u64) -> Self {
        let unit = if granule_bytes == 0 {
            DEFAULT_GRANULE_BYTES
        } else {
            granule_bytes
        };
        let total = usize::try_from(total_budget_bytes / unit).unwrap_or(usize::MAX);
        Self::with_granule_bytes(total, unit)
    }

    #[must_use]
    pub const fn granule_bytes(&self) -> u64 {
        self.granule_bytes
    }

    #[must_use]
    pub const fn max_total_granules(&self) -> usize {
        self.max_total_granules
    }

    #[must_use]
    pub const fn effective_ceiling_granules(&self) -> usize {
        self.effective_ceiling_granules
    }

    #[must_use]
    pub const fn max_total_bytes(&self) -> u64 {
        (self.max_total_granules as u64).saturating_mul(self.granule_bytes)
    }

    #[must_use]
    pub const fn effective_ceiling_bytes(&self) -> u64 {
        (self.effective_ceiling_granules as u64).saturating_mul(self.granule_bytes)
    }

    #[must_use]
    pub const fn kv_granules(&self) -> usize {
        self.kv_granules
    }

    #[must_use]
    pub const fn moe_granules(&self) -> usize {
        self.moe_granules
    }

    #[must_use]
    pub const fn used_granules(&self) -> usize {
        self.kv_granules.saturating_add(self.moe_granules)
    }

    #[must_use]
    pub const fn free_granules(&self) -> usize {
        self.effective_ceiling_granules
            .saturating_sub(self.used_granules())
    }

    #[must_use]
    pub const fn overage_granules(&self) -> usize {
        self.used_granules()
            .saturating_sub(self.effective_ceiling_granules)
    }

    #[must_use]
    pub const fn bytes_for_granules(&self, granules: usize) -> u64 {
        (granules as u64).saturating_mul(self.granule_bytes)
    }

    #[must_use]
    pub fn granules_for_bytes_ceil(&self, bytes: u64) -> usize {
        let count = bytes.div_ceil(self.granule_bytes);
        usize::try_from(count).unwrap_or(usize::MAX)
    }

    #[must_use]
    pub const fn kv_bytes(&self) -> u64 {
        self.bytes_for_granules(self.kv_granules)
    }

    #[must_use]
    pub const fn moe_bytes(&self) -> u64 {
        self.bytes_for_granules(self.moe_granules)
    }

    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.bytes_for_granules(self.used_granules())
    }

    #[must_use]
    pub const fn free_bytes(&self) -> u64 {
        self.bytes_for_granules(self.free_granules())
    }

    #[must_use]
    pub const fn stats(&self) -> GranulePoolStats {
        GranulePoolStats {
            granule_bytes: self.granule_bytes,
            max_total_granules: self.max_total_granules,
            effective_ceiling_granules: self.effective_ceiling_granules,
            kv_granules: self.kv_granules,
            moe_granules: self.moe_granules,
            free_granules: self.free_granules(),
        }
    }

    /// Acquires `count` granules for `kind` within `effective_ceiling_granules`.
    pub fn acquire_granules(
        &mut self,
        kind: GranuleKind,
        count: usize,
    ) -> Result<(), ArbitratorError> {
        let free = self.free_granules();
        if count > free {
            return Err(ArbitratorError::GranulePoolExhausted {
                kind,
                requested_granules: count,
                free_granules: free,
                ceiling_granules: self.effective_ceiling_granules,
            });
        }
        match kind {
            GranuleKind::KvSlab => {
                self.kv_granules = self.kv_granules.saturating_add(count);
            }
            GranuleKind::MoeExpertSlot => {
                self.moe_granules = self.moe_granules.saturating_add(count);
            }
        }
        Ok(())
    }

    /// Releases up to `count` granules from `kind`, returning the actual released granule count.
    pub fn release_granules(&mut self, kind: GranuleKind, count: usize) -> usize {
        match kind {
            GranuleKind::KvSlab => {
                let released = count.min(self.kv_granules);
                self.kv_granules -= released;
                released
            }
            GranuleKind::MoeExpertSlot => {
                let released = count.min(self.moe_granules);
                self.moe_granules -= released;
                released
            }
        }
    }

    /// Transfers `count` granules from `from` to `to` in-pool with zero OS reallocation,
    /// conserving total `kv_granules + moe_granules`.
    pub fn transfer_granules(
        &mut self,
        from: GranuleKind,
        to: GranuleKind,
        count: usize,
    ) -> Result<(), ArbitratorError> {
        if from == to || count == 0 {
            return Ok(());
        }
        let held = match from {
            GranuleKind::KvSlab => self.kv_granules,
            GranuleKind::MoeExpertSlot => self.moe_granules,
        };
        if count > held {
            return Err(ArbitratorError::GranuleTransferInsufficient {
                from,
                to,
                requested_granules: count,
                held_granules: held,
            });
        }
        match (from, to) {
            (GranuleKind::KvSlab, GranuleKind::MoeExpertSlot) => {
                self.kv_granules -= count;
                self.moe_granules = self.moe_granules.saturating_add(count);
            }
            (GranuleKind::MoeExpertSlot, GranuleKind::KvSlab) => {
                self.moe_granules -= count;
                self.kv_granules = self.kv_granules.saturating_add(count);
            }
            _ => {}
        }
        Ok(())
    }

    /// Adjusts `effective_ceiling_granules` according to pressure `ratio` in `[0.0, 1.0]`
    /// and returns `(kv_reclaim_granules, moe_reclaim_granules)` required to satisfy it.
    ///
    /// Prioritizes reclaiming cold MoE expert slots first, then evictable KV slabs so
    /// active inference requests are protected.
    pub fn apply_pressure_ceiling(&mut self, ratio: f64) -> (usize, usize) {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let target_ceiling = ((self.max_total_granules as f64) * clamped).floor() as usize;
        self.effective_ceiling_granules = target_ceiling.min(self.max_total_granules);

        let excess = self
            .used_granules()
            .saturating_sub(self.effective_ceiling_granules);
        if excess == 0 {
            return (0, 0);
        }
        let moe_reclaim = excess.min(self.moe_granules);
        let remaining = excess.saturating_sub(moe_reclaim);
        let kv_reclaim = remaining.min(self.kv_granules);
        (kv_reclaim, moe_reclaim)
    }
}

/// Configuration for [`MemoryPressureYieldController`] hysteresis and target ratios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPressureYieldConfig {
    pub normal_ratio: f64,
    pub warning_ratio: f64,
    pub critical_ratio: f64,
    pub cooldown_ms: u64,
    pub recovery_step: f64,
}

impl Default for MemoryPressureYieldConfig {
    fn default() -> Self {
        Self {
            normal_ratio: 1.00,
            warning_ratio: DEFAULT_PRESSURE_WARNING_RATIO,
            critical_ratio: DEFAULT_PRESSURE_CRITICAL_RATIO,
            cooldown_ms: DEFAULT_PRESSURE_COOLDOWN_MS,
            recovery_step: DEFAULT_PRESSURE_RECOVERY_STEP,
        }
    }
}

impl MemoryPressureYieldConfig {
    #[must_use]
    fn sanitized(self) -> Self {
        let normal_ratio = if self.normal_ratio.is_finite() && self.normal_ratio > 0.0 {
            self.normal_ratio.clamp(0.05, 1.0)
        } else {
            1.0
        };
        let warning_ratio = if self.warning_ratio.is_finite() {
            self.warning_ratio.clamp(0.0, normal_ratio)
        } else {
            DEFAULT_PRESSURE_WARNING_RATIO.min(normal_ratio)
        };
        let critical_ratio = if self.critical_ratio.is_finite() {
            self.critical_ratio.clamp(0.0, warning_ratio)
        } else {
            DEFAULT_PRESSURE_CRITICAL_RATIO.min(warning_ratio)
        };
        let recovery_step = if self.recovery_step.is_finite() && self.recovery_step > 0.0 {
            self.recovery_step.clamp(0.01, 1.0)
        } else {
            DEFAULT_PRESSURE_RECOVERY_STEP
        };
        Self {
            normal_ratio,
            warning_ratio,
            critical_ratio,
            cooldown_ms: self.cooldown_ms,
            recovery_step,
        }
    }
}

/// Safe-step-boundary action emitted by [`MemoryPressureYieldController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum YieldDecision {
    Hold,
    Shrink {
        target_ratio: f64,
        level: OsMemoryPressureLevel,
        reclaim_bytes: u64,
    },
    Recover {
        target_ratio: f64,
    },
}

/// Cumulative metrics snapshot for [`MemoryPressureYieldController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPressureYieldStats {
    pub yield_events: u64,
    pub recover_events: u64,
    pub reclaimed_bytes_total: u64,
    pub current_ratio: f64,
    pub last_level: OsMemoryPressureLevel,
}

/// OS memory-pressure dynamic yield & hysteresis recovery controller.
///
/// Reacts immediately at safe step boundaries to `Warning` (`0.70`) and `Critical` (`0.35`)
/// OS memory pressure signals, and enforces a continuous `cooldown_ms` stability window
/// in `Normal` before gradually stepping budget ratios back up to `1.00`.
pub struct MemoryPressureYieldController {
    config: MemoryPressureYieldConfig,
    total_budget_bytes: u64,
    current_ratio: f64,
    last_level: OsMemoryPressureLevel,
    normal_stable_since_ms: Option<u64>,
    yield_events: u64,
    recover_events: u64,
    reclaimed_bytes_total: u64,
    monitor: Option<OsMemoryPressureMonitor>,
}

impl std::fmt::Debug for MemoryPressureYieldController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryPressureYieldController")
            .field("config", &self.config)
            .field("total_budget_bytes", &self.total_budget_bytes)
            .field("current_ratio", &self.current_ratio)
            .field("last_level", &self.last_level)
            .field("normal_stable_since_ms", &self.normal_stable_since_ms)
            .field("yield_events", &self.yield_events)
            .field("recover_events", &self.recover_events)
            .field("reclaimed_bytes_total", &self.reclaimed_bytes_total)
            .field("has_monitor", &self.monitor.is_some())
            .finish()
    }
}

impl MemoryPressureYieldController {
    #[must_use]
    pub fn new(total_budget_bytes: u64, config: MemoryPressureYieldConfig) -> Self {
        let cfg = config.sanitized();
        Self {
            config: cfg,
            total_budget_bytes,
            current_ratio: cfg.normal_ratio,
            last_level: OsMemoryPressureLevel::Normal,
            normal_stable_since_ms: None,
            yield_events: 0,
            recover_events: 0,
            reclaimed_bytes_total: 0,
            monitor: None,
        }
    }

    /// Initializes the controller with an attached live [`OsMemoryPressureMonitor`].
    pub fn with_monitor(
        total_budget_bytes: u64,
        config: MemoryPressureYieldConfig,
    ) -> Result<Self, HalError> {
        let monitor = OsMemoryPressureMonitor::new()?;
        let mut ctrl = Self::new(total_budget_bytes, config);
        ctrl.monitor = Some(monitor);
        Ok(ctrl)
    }

    pub fn attach_monitor(&mut self, monitor: OsMemoryPressureMonitor) {
        self.monitor = Some(monitor);
    }

    pub fn set_total_budget_bytes(&mut self, total_budget_bytes: u64) {
        self.total_budget_bytes = total_budget_bytes;
    }

    #[must_use]
    pub const fn total_budget_bytes(&self) -> u64 {
        self.total_budget_bytes
    }

    #[must_use]
    pub const fn config(&self) -> MemoryPressureYieldConfig {
        self.config
    }

    #[must_use]
    pub fn target_budget_bytes(&self) -> u64 {
        self.budget_bytes_for_ratio(self.current_ratio)
    }

    #[must_use]
    pub const fn stats(&self) -> MemoryPressureYieldStats {
        MemoryPressureYieldStats {
            yield_events: self.yield_events,
            recover_events: self.recover_events,
            reclaimed_bytes_total: self.reclaimed_bytes_total,
            current_ratio: self.current_ratio,
            last_level: self.last_level,
        }
    }

    /// Polls the native OS memory pressure monitor (initializing lazily on first poll)
    /// and drives the hysteresis state machine at `now_ms`.
    pub fn poll_and_evaluate(
        &mut self,
        now_ms: u64,
    ) -> Result<(OsMemoryPressureSnapshot, YieldDecision), HalError> {
        if self.monitor.is_none() {
            self.monitor = Some(OsMemoryPressureMonitor::new()?);
        }
        let snapshot = match self.monitor.as_ref() {
            Some(mon) => mon.poll()?,
            None => {
                return Err(HalError::Unavailable(
                    "OsMemoryPressureMonitor unavailable".to_owned(),
                ));
            }
        };
        let decision = self.evaluate_snapshot(&snapshot, now_ms);
        Ok((snapshot, decision))
    }

    /// Deterministic snapshot-driven hysteresis evaluation for tests and explicit poll loops.
    pub fn evaluate_snapshot(
        &mut self,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
    ) -> YieldDecision {
        let effective_level = if snapshot.low_memory_signaled {
            OsMemoryPressureLevel::Critical
        } else {
            snapshot.level
        };
        self.last_level = effective_level;

        match effective_level {
            OsMemoryPressureLevel::Critical => {
                self.normal_stable_since_ms = None;
                self.apply_shrink(self.config.critical_ratio, OsMemoryPressureLevel::Critical)
            }
            OsMemoryPressureLevel::Warning => {
                self.normal_stable_since_ms = None;
                self.apply_shrink(self.config.warning_ratio, OsMemoryPressureLevel::Warning)
            }
            OsMemoryPressureLevel::Normal => {
                if self.current_ratio >= self.config.normal_ratio - 1e-9 {
                    self.current_ratio = self.config.normal_ratio;
                    self.normal_stable_since_ms = None;
                    return YieldDecision::Hold;
                }
                let since = match self.normal_stable_since_ms {
                    Some(ts) => ts.min(now_ms),
                    None => {
                        self.normal_stable_since_ms = Some(now_ms);
                        now_ms
                    }
                };
                if now_ms.saturating_sub(since) < self.config.cooldown_ms {
                    return YieldDecision::Hold;
                }
                let candidate =
                    (self.current_ratio + self.config.recovery_step).min(self.config.normal_ratio);
                let next_ratio = if self.config.normal_ratio - candidate <= 1e-9 {
                    self.config.normal_ratio
                } else {
                    candidate
                };
                self.current_ratio = next_ratio;
                self.recover_events = self.recover_events.saturating_add(1);
                self.normal_stable_since_ms = if next_ratio < self.config.normal_ratio {
                    Some(now_ms)
                } else {
                    None
                };
                YieldDecision::Recover {
                    target_ratio: next_ratio,
                }
            }
        }
    }

    /// Evaluates `snapshot` and synchronizes the new pressure ceiling into `pool`,
    /// returning `(YieldDecision, (kv_reclaim_granules, moe_reclaim_granules))`.
    pub fn evaluate_and_apply_granules(
        &mut self,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
        pool: &mut GranulePool,
    ) -> (YieldDecision, (usize, usize)) {
        let decision = self.evaluate_snapshot(snapshot, now_ms);
        let reclaim = match decision {
            YieldDecision::Shrink { target_ratio, .. }
            | YieldDecision::Recover { target_ratio } => pool.apply_pressure_ceiling(target_ratio),
            YieldDecision::Hold => (0, 0),
        };
        (decision, reclaim)
    }

    fn budget_bytes_for_ratio(&self, ratio: f64) -> u64 {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        ((self.total_budget_bytes as f64) * clamped).floor() as u64
    }

    fn apply_shrink(&mut self, target_ratio: f64, level: OsMemoryPressureLevel) -> YieldDecision {
        if self.current_ratio <= target_ratio + 1e-9 {
            return YieldDecision::Hold;
        }
        let prev_bytes = self.budget_bytes_for_ratio(self.current_ratio);
        let next_bytes = self.budget_bytes_for_ratio(target_ratio);
        let reclaim_bytes = prev_bytes.saturating_sub(next_bytes);
        self.current_ratio = target_ratio;
        self.yield_events = self.yield_events.saturating_add(1);
        self.reclaimed_bytes_total = self.reclaimed_bytes_total.saturating_add(reclaim_bytes);
        YieldDecision::Shrink {
            target_ratio,
            level,
            reclaim_bytes,
        }
    }
}

/// Arbitrated execution tier role assigned to each deduplicated physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineTierRole {
    /// Tier-1 primary GPU (discrete GPU, or promoted large UMA iGPU when no dGPU exists).
    PrimaryGpu,
    /// Secondary discrete GPU or strong iGPU (`>= 2.0 TFLOPS`) unlocked for compute-bound bursts.
    SecondaryGpu,
    /// Host CPU SIMD engine sharing `HostRam(numa_id)`.
    HostCpu,
    /// Weak integrated display GPU (`< 2.0 TFLOPS`) masked to preserve DDR5 + DWM VRAM headroom.
    MaskedDisplayIgpu,
}

/// Deduplicated physical compute engine tracked by `GlobalMemoryArbitrator`.
#[derive(Debug, Clone, PartialEq)]
pub struct ArbitratedDevice {
    pub topology: DeviceTopologyInfo,
    pub role: EngineTierRole,
    pub suppressed_duplicate_backends: Vec<AccelBackend>,
}

/// Execution phase used by `HostRam` contention guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadPhase {
    Decode {
        batch_size: usize,
    },
    Prefill {
        batch_size: usize,
    },
    ResidentSideModel {
        kind: CoprocWorkloadKind,
        bucket_m: u32,
    },
}

/// Arbitration decision detailing active engines, `HostRam` single-winner/concurrent routing,
/// masked weak iGPUs, and D2-validated NPU participation.
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleDecision {
    pub phase: WorkloadPhase,
    pub primary_gpu: Option<DeviceTopologyInfo>,
    pub active_compute_devices: Vec<DeviceTopologyInfo>,
    pub host_ram_winners: Vec<(u32, DeviceTopologyInfo)>,
    pub masked_weak_igpus: Vec<DeviceTopologyInfo>,
    pub admitted_npus: Vec<CoprocBackend>,
    pub concurrent_npu_allowed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DomainKey {
    is_host_ram: bool,
    index: u32,
}

impl From<MemoryDomain> for DomainKey {
    fn from(domain: MemoryDomain) -> Self {
        Self {
            is_host_ram: domain.is_host_ram(),
            index: domain.domain_index(),
        }
    }
}

#[derive(Debug, Default)]
struct DomainAccounting {
    budget_bytes: u64,
    leased_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveLeaseInfo {
    pub lease_id: u64,
    pub domain: MemoryDomain,
    pub bytes: u64,
    pub is_pinned_host_ram: bool,
    pub purpose: String,
}

#[derive(Debug)]
struct ArbitratorState {
    domains: BTreeMap<DomainKey, DomainAccounting>,
    pinned_ceiling_bytes: u64,
    pinned_leased_bytes: u64,
    next_lease_id: u64,
    active_leases: HashMap<u64, ActiveLeaseInfo>,
    coprocs: Vec<CoprocCaps>,
}

/// RAII memory lease guard that automatically returns leased VRAM/RAM bytes on `Drop`.
#[derive(Debug)]
pub struct MemoryLeaseGuard {
    state: Arc<Mutex<ArbitratorState>>,
    lease_id: u64,
    domain: MemoryDomain,
    bytes: u64,
    is_pinned_host_ram: bool,
    purpose: String,
}

impl MemoryLeaseGuard {
    #[must_use]
    pub const fn lease_id(&self) -> u64 {
        self.lease_id
    }

    #[must_use]
    pub const fn domain(&self) -> MemoryDomain {
        self.domain
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn is_pinned_host_ram(&self) -> bool {
        self.is_pinned_host_ram
    }

    #[must_use]
    pub fn purpose(&self) -> &str {
        &self.purpose
    }
}

impl Drop for MemoryLeaseGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.active_leases.remove(&self.lease_id);
            let dkey = DomainKey::from(self.domain);
            if let Some(acct) = guard.domains.get_mut(&dkey) {
                acct.leased_bytes = acct.leased_bytes.saturating_sub(self.bytes);
            }
            if self.is_pinned_host_ram {
                guard.pinned_leased_bytes = guard.pinned_leased_bytes.saturating_sub(self.bytes);
            }
        }
    }
}

/// Master memory and heterogeneous device arbitrator (`docs/infer/06` §2.1).
pub struct GlobalMemoryArbitrator {
    devices: Vec<ArbitratedDevice>,
    host_memory: HostMemorySnapshot,
    huge_page_plan: HugePageAllocationPlan,
    state: Arc<Mutex<ArbitratorState>>,
}

impl std::fmt::Debug for GlobalMemoryArbitrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalMemoryArbitrator")
            .field("devices", &self.devices.len())
            .field("host_memory", &self.host_memory)
            .field("huge_page_plan", &self.huge_page_plan)
            .finish()
    }
}

impl GlobalMemoryArbitrator {
    /// Initializes an arbitrator from a primary `HalDevice`, `HardwareConfig`, and probed host RAM.
    #[must_use]
    pub fn from_hal_device(device: &HalDevice, hardware: &HardwareConfig) -> Self {
        let mut topologies = vec![device.topology_info()];
        if device.backend() != AccelBackend::Cpu
            && let Ok(cpu) = HalDevice::initialize(AccelBackend::Cpu, None)
        {
            topologies.push(cpu.topology_info());
        }
        let host_memory = HostMemorySnapshot::probe();
        let configured_pinned = hardware
            .effective_l2_kv_pinned_gb()
            .saturating_mul(BYTES_PER_GIB)
            .saturating_add(hardware.effective_moe_pinned_bytes());
        Self::from_topologies(&topologies, host_memory, configured_pinned, HugePagePolicy::BestEffort2Mb)
    }

    /// Initializes an arbitrator from explicit device topologies and host memory (deterministic for tests).
    #[must_use]
    pub fn from_topologies(
        raw_topologies: &[DeviceTopologyInfo],
        host_memory: HostMemorySnapshot,
        configured_total_pinned_bytes: u64,
        huge_page_policy: HugePagePolicy,
    ) -> Self {
        let deduped = deduplicate_devices(raw_topologies);
        let devices = assign_device_roles(deduped);
        let mut domains: BTreeMap<DomainKey, DomainAccounting> = BTreeMap::new();
        for dev in &devices {
            if dev.role == EngineTierRole::MaskedDisplayIgpu {
                continue;
            }
            let dkey = DomainKey::from(dev.topology.memory_domain);
            let entry = domains.entry(dkey).or_default();
            let candidate_budget = if dev.topology.memory_domain.is_host_ram() {
                host_memory.total_ram_bytes.max(dev.topology.vram_bytes)
            } else {
                dev.topology.vram_bytes
            };
            entry.budget_bytes = entry.budget_bytes.max(candidate_budget);
        }
        if host_memory.total_ram_bytes > 0 {
            let host_key = DomainKey::from(MemoryDomain::HostRam(0));
            let entry = domains.entry(host_key).or_default();
            entry.budget_bytes = entry.budget_bytes.max(host_memory.total_ram_bytes);
        }

        let pinned_ceiling_bytes = Self::compute_pinned_ceiling_bytes(
            configured_total_pinned_bytes,
            host_memory.free_ram_bytes,
            host_memory.total_ram_bytes,
            host_memory.is_windows,
        );
        let huge_page_plan = HugePageAllocationPlan::probe(huge_page_policy);

        Self {
            devices,
            host_memory,
            huge_page_plan,
            state: Arc::new(Mutex::new(ArbitratorState {
                domains,
                pinned_ceiling_bytes,
                pinned_leased_bytes: 0,
                next_lease_id: 1,
                active_leases: HashMap::new(),
                coprocs: Vec::new(),
            })),
        }
    }

    /// Computes platform-safe pinned host memory ceiling:
    /// - Windows / WSL2: `min(configured, free_ram / 2, total_ram.saturating_sub(8 GiB))`
    /// - Low-RAM non-Windows (`total_ram <= 20 GiB`): `min(configured, free_ram / 2, total_ram.saturating_sub(4 GiB))`
    /// - Standard non-Windows (`total_ram > 20 GiB`): `min(configured, free_ram * 75 / 100)`
    #[must_use]
    pub const fn compute_pinned_ceiling_bytes(
        configured_bytes: u64,
        free_ram_bytes: u64,
        total_ram_bytes: u64,
        is_windows: bool,
    ) -> u64 {
        if is_windows {
            let half_free = free_ram_bytes / 2;
            let os_reserve = total_ram_bytes.saturating_sub(WINDOWS_OS_HEADROOM_BYTES);
            let min_cap = if half_free < os_reserve {
                half_free
            } else {
                os_reserve
            };
            if configured_bytes < min_cap {
                configured_bytes
            } else {
                min_cap
            }
        } else {
            let pct_cap = ((free_ram_bytes as u128).saturating_mul(75) / 100) as u64;
            let cap = if total_ram_bytes > 0
                && total_ram_bytes <= LOW_RAM_CONSERVATIVE_THRESHOLD_BYTES
            {
                let half_free = free_ram_bytes / 2;
                let os_reserve = total_ram_bytes.saturating_sub(LOW_RAM_OS_HEADROOM_BYTES);
                let tight = if half_free < os_reserve {
                    half_free
                } else {
                    os_reserve
                };
                if pct_cap < tight { pct_cap } else { tight }
            } else {
                pct_cap
            };
            if configured_bytes < cap {
                configured_bytes
            } else {
                cap
            }
        }
    }

    #[must_use]
    pub fn host_memory(&self) -> HostMemorySnapshot {
        self.host_memory
    }

    #[must_use]
    pub fn huge_page_plan(&self) -> &HugePageAllocationPlan {
        &self.huge_page_plan
    }

    #[must_use]
    pub fn deduplicated_devices(&self) -> &[ArbitratedDevice] {
        &self.devices
    }

    #[must_use]
    pub fn primary_gpu(&self) -> Option<&ArbitratedDevice> {
        self.devices
            .iter()
            .find(|d| d.role == EngineTierRole::PrimaryGpu)
    }

    #[must_use]
    pub fn has_host_ram_cpu_winner(&self, numa_node: u32) -> bool {
        self.schedule_workload(WorkloadPhase::Decode { batch_size: 1 })
            .map(|sched| {
                sched.host_ram_winners.iter().any(|(node, dev)| {
                    *node == numa_node && dev.backend == AccelBackend::Cpu
                })
            })
            .unwrap_or(false)
    }

    /// Registers an active `CoprocRuntime` if its plugin loaded cleanly.
    pub fn register_coproc_runtime(&self, runtime: &CoprocRuntime) {
        if let Some(caps) = runtime.caps() {
            self.register_coproc_caps(caps.clone());
        }
    }

    /// Registers NPU capabilities for `Prefill` and static side-model scheduling.
    pub fn register_coproc_caps(&self, caps: CoprocCaps) {
        if let Ok(mut guard) = self.state.lock()
            && !guard.coprocs.iter().any(|c| c.backend == caps.backend)
        {
            guard.coprocs.push(caps);
        }
    }

    /// Registers or raises the tracked capacity budget for `domain`.
    pub fn set_domain_budget(&self, domain: MemoryDomain, budget_bytes: u64) {
        if let Ok(mut guard) = self.state.lock() {
            let dkey = DomainKey::from(domain);
            guard.domains.entry(dkey).or_default().budget_bytes = budget_bytes;
        }
    }

    #[must_use]
    pub fn pinned_ceiling_bytes(&self) -> u64 {
        self.state
            .lock()
            .map_or(0, |guard| guard.pinned_ceiling_bytes)
    }

    #[must_use]
    pub fn pinned_leased_bytes(&self) -> u64 {
        self.state
            .lock()
            .map_or(0, |guard| guard.pinned_leased_bytes)
    }

    #[must_use]
    pub fn available_pinned_bytes(&self) -> u64 {
        self.state.lock().map_or(0, |guard| {
            guard
                .pinned_ceiling_bytes
                .saturating_sub(guard.pinned_leased_bytes)
        })
    }

    #[must_use]
    pub fn domain_budget_bytes(&self, domain: MemoryDomain) -> u64 {
        let dkey = DomainKey::from(domain);
        self.state.lock().map_or(0, |guard| {
            guard.domains.get(&dkey).map_or(0, |a| a.budget_bytes)
        })
    }

    #[must_use]
    pub fn leased_bytes(&self, domain: MemoryDomain) -> u64 {
        let dkey = DomainKey::from(domain);
        self.state.lock().map_or(0, |guard| {
            guard.domains.get(&dkey).map_or(0, |a| a.leased_bytes)
        })
    }

    #[must_use]
    pub fn available_bytes(&self, domain: MemoryDomain) -> u64 {
        let dkey = DomainKey::from(domain);
        self.state.lock().map_or(0, |guard| {
            guard
                .domains
                .get(&dkey)
                .map_or(0, |a| a.budget_bytes.saturating_sub(a.leased_bytes))
        })
    }

    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        self.state
            .lock()
            .map_or(0, |guard| guard.active_leases.len())
    }

    #[must_use]
    pub fn active_leases(&self) -> Vec<ActiveLeaseInfo> {
        self.state
            .lock()
            .map_or_else(|_| Vec::new(), |guard| guard.active_leases.values().cloned().collect())
    }

    /// Acquires an RAII lease on `domain`, enforcing its capacity budget.
    pub fn try_acquire_lease(
        &self,
        domain: MemoryDomain,
        bytes: u64,
        purpose: impl Into<String>,
    ) -> Result<MemoryLeaseGuard, ArbitratorError> {
        self.try_acquire_lease_inner(domain, bytes, false, purpose)
    }

    /// Acquires an RAII pinned host RAM lease against `MemoryDomain::HostRam(numa_node)`
    /// AND the global OS pinned ceiling (preventing KV + MoE double-spend or OS OOM).
    pub fn try_acquire_pinned_host_lease(
        &self,
        numa_node: u32,
        bytes: u64,
        purpose: impl Into<String>,
    ) -> Result<MemoryLeaseGuard, ArbitratorError> {
        self.try_acquire_lease_inner(MemoryDomain::HostRam(numa_node), bytes, true, purpose)
    }

    fn try_acquire_lease_inner(
        &self,
        domain: MemoryDomain,
        bytes: u64,
        is_pinned_host_ram: bool,
        purpose: impl Into<String>,
    ) -> Result<MemoryLeaseGuard, ArbitratorError> {
        let purpose = purpose.into();
        let mut guard = self
            .state
            .lock()
            .map_err(|_| ArbitratorError::LockPoisoned)?;

        if is_pinned_host_ram {
            if !domain.is_host_ram() {
                return Err(ArbitratorError::PinnedCeilingExceeded {
                    requested_bytes: bytes,
                    available_bytes: 0,
                    ceiling_bytes: guard.pinned_ceiling_bytes,
                });
            }
            let avail_pinned = guard
                .pinned_ceiling_bytes
                .saturating_sub(guard.pinned_leased_bytes);
            if bytes > avail_pinned {
                return Err(ArbitratorError::PinnedCeilingExceeded {
                    requested_bytes: bytes,
                    available_bytes: avail_pinned,
                    ceiling_bytes: guard.pinned_ceiling_bytes,
                });
            }
        }

        let dkey = DomainKey::from(domain);
        let acct = guard.domains.entry(dkey).or_default();
        let avail_domain = acct.budget_bytes.saturating_sub(acct.leased_bytes);
        if bytes > avail_domain {
            return Err(ArbitratorError::BudgetExceeded {
                domain,
                requested_bytes: bytes,
                available_bytes: avail_domain,
                budget_bytes: acct.budget_bytes,
            });
        }

        acct.leased_bytes = acct.leased_bytes.saturating_add(bytes);
        if is_pinned_host_ram {
            guard.pinned_leased_bytes = guard.pinned_leased_bytes.saturating_add(bytes);
        }
        let lease_id = guard.next_lease_id;
        guard.next_lease_id = guard.next_lease_id.saturating_add(1);
        guard.active_leases.insert(
            lease_id,
            ActiveLeaseInfo {
                lease_id,
                domain,
                bytes,
                is_pinned_host_ram,
                purpose: purpose.clone(),
            },
        );
        Ok(MemoryLeaseGuard {
            state: Arc::clone(&self.state),
            lease_id,
            domain,
            bytes,
            is_pinned_host_ram,
            purpose,
        })
    }

    /// Evaluates the `HostRam` Contention Guard and NPU admission policy for `phase`.
    pub fn schedule_workload(
        &self,
        phase: WorkloadPhase,
    ) -> Result<ScheduleDecision, ArbitratorError> {
        if let WorkloadPhase::ResidentSideModel { kind, bucket_m } = phase {
            if !kind.is_static_npu_eligible() {
                return Err(ArbitratorError::DynamicMoeRoutingForbidden(
                    "CoprocWorkloadKind::DynamicMoeRouting is strictly rejected on static-graph NPUs (D2)"
                        .to_owned(),
                ));
            }
            if bucket_m == 0 {
                return Err(ArbitratorError::DynamicMoeRoutingForbidden(
                    "static bucket_m must be non-zero".to_owned(),
                ));
            }
        }

        let primary_gpu = self.primary_gpu().map(|d| d.topology);
        let masked_weak_igpus: Vec<DeviceTopologyInfo> = self
            .devices
            .iter()
            .filter(|d| d.role == EngineTierRole::MaskedDisplayIgpu)
            .map(|d| d.topology)
            .collect();

        let is_decode_bandwidth_bound = match phase {
            WorkloadPhase::Decode { batch_size } => batch_size <= DECODE_SINGLE_WINNER_MAX_BATCH,
            WorkloadPhase::Prefill { batch_size } => batch_size < PREFILL_CONCURRENT_MIN_BATCH,
            WorkloadPhase::ResidentSideModel { .. } => false,
        };

        let mut active_compute_devices = Vec::new();
        let mut host_candidates: BTreeMap<u32, Vec<&ArbitratedDevice>> = BTreeMap::new();

        for dev in &self.devices {
            if dev.role == EngineTierRole::MaskedDisplayIgpu {
                continue;
            }
            match dev.topology.memory_domain {
                MemoryDomain::DedicatedVram(_) => {
                    active_compute_devices.push(dev.topology);
                }
                MemoryDomain::HostRam(numa_id) => {
                    host_candidates.entry(numa_id).or_default().push(dev);
                }
            }
        }

        let mut host_ram_winners = Vec::new();
        let has_dedicated_dgpu = self
            .devices
            .iter()
            .any(|d| d.topology.memory_domain.is_dedicated_vram() && d.role != EngineTierRole::MaskedDisplayIgpu);

        for (numa_id, candidates) in host_candidates {
            if is_decode_bandwidth_bound {
                // Single-Winner inside each `HostRam(numa_id)` domain during Decode (M <= 4).
                if let Some(winner) = select_host_ram_decode_winner(&candidates, has_dedicated_dgpu)
                {
                    host_ram_winners.push((numa_id, winner.topology));
                    active_compute_devices.push(winner.topology);
                }
            } else {
                // Compute-bound Prefill (M >= 8) / ResidentSideModel: allow concurrent strong iGPU + CPU.
                for cand in candidates {
                    host_ram_winners.push((numa_id, cand.topology));
                    active_compute_devices.push(cand.topology);
                }
            }
        }

        let mut admitted_npus = Vec::new();
        let concurrent_npu_allowed = !is_decode_bandwidth_bound;
        if concurrent_npu_allowed
            && let Ok(guard) = self.state.lock()
        {
            let target_bucket = match phase {
                WorkloadPhase::Prefill { batch_size } => Some(batch_size as u32),
                WorkloadPhase::ResidentSideModel { bucket_m, .. } => Some(bucket_m),
                WorkloadPhase::Decode { .. } => None,
            };
            for cap in &guard.coprocs {
                let bucket_ok = match target_bucket {
                    Some(m) => cap.bucket_m_shapes.is_empty() || cap.bucket_m_shapes.contains(&m),
                    None => false,
                };
                if bucket_ok {
                    admitted_npus.push(cap.backend);
                }
            }
        }

        Ok(ScheduleDecision {
            phase,
            primary_gpu,
            active_compute_devices,
            host_ram_winners,
            masked_weak_igpus,
            admitted_npus,
            concurrent_npu_allowed,
        })
    }
}

const fn backend_priority(backend: AccelBackend) -> u8 {
    match backend {
        AccelBackend::Metal | AccelBackend::Cuda | AccelBackend::Rocm | AccelBackend::Cann => 3,
        AccelBackend::Vulkan => 2,
        AccelBackend::Auto => 1,
        AccelBackend::Cpu => 0,
    }
}

fn deduplicate_devices(raw: &[DeviceTopologyInfo]) -> Vec<(DeviceTopologyInfo, Vec<AccelBackend>)> {
    let mut chosen: Vec<(DeviceTopologyInfo, Vec<AccelBackend>)> = Vec::new();
    for &cand in raw {
        if let Some(existing) = chosen
            .iter_mut()
            .find(|(dev, _)| dev.is_same_physical_device(&cand))
        {
            let cand_rank = (
                backend_priority(cand.backend),
                cand.tflops_fp16.to_bits(),
                cand.vram_bytes,
            );
            let cur_rank = (
                backend_priority(existing.0.backend),
                existing.0.tflops_fp16.to_bits(),
                existing.0.vram_bytes,
            );
            if cand_rank > cur_rank {
                if !existing.1.contains(&existing.0.backend) {
                    existing.1.push(existing.0.backend);
                }
                existing.0 = cand;
            } else if !existing.1.contains(&cand.backend) {
                existing.1.push(cand.backend);
            }
        } else {
            chosen.push((cand, Vec::new()));
        }
    }
    chosen
}

fn assign_device_roles(
    deduped: Vec<(DeviceTopologyInfo, Vec<AccelBackend>)>,
) -> Vec<ArbitratedDevice> {
    let best_dgpu_idx = deduped
        .iter()
        .enumerate()
        .filter(|(_, (t, _))| t.memory_domain.is_dedicated_vram() && !t.is_weak_igpu())
        .max_by(|(_, (a, _)), (_, (b, _))| {
            a.tflops_fp16
                .total_cmp(&b.tflops_fp16)
                .then_with(|| a.vram_bytes.cmp(&b.vram_bytes))
                .then_with(|| backend_priority(a.backend).cmp(&backend_priority(b.backend)))
        })
        .map(|(idx, _)| idx);

    let promoted_uma_idx = if best_dgpu_idx.is_none() {
        deduped
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| t.is_igpu && !t.is_weak_igpu())
            .max_by(|(_, (a, _)), (_, (b, _))| {
                a.tflops_fp16
                    .total_cmp(&b.tflops_fp16)
                    .then_with(|| a.vram_bytes.cmp(&b.vram_bytes))
            })
            .map(|(idx, _)| idx)
    } else {
        None
    };

    let primary_idx = best_dgpu_idx.or(promoted_uma_idx);
    deduped
        .into_iter()
        .enumerate()
        .map(|(idx, (topology, suppressed_duplicate_backends))| {
            let role = if topology.is_weak_igpu() {
                EngineTierRole::MaskedDisplayIgpu
            } else if primary_idx == Some(idx) {
                EngineTierRole::PrimaryGpu
            } else if topology.backend == AccelBackend::Cpu {
                EngineTierRole::HostCpu
            } else {
                EngineTierRole::SecondaryGpu
            };
            ArbitratedDevice {
                topology,
                role,
                suppressed_duplicate_backends,
            }
        })
        .collect()
}

fn select_host_ram_decode_winner<'a>(
    candidates: &[&'a ArbitratedDevice],
    has_dedicated_dgpu: bool,
) -> Option<&'a ArbitratedDevice> {
    if !has_dedicated_dgpu
        && let Some(promoted) = candidates
            .iter()
            .copied()
            .find(|d| d.role == EngineTierRole::PrimaryGpu)
    {
        return Some(promoted);
    }
    if has_dedicated_dgpu
        && let Some(cpu) = candidates
            .iter()
            .copied()
            .find(|d| d.role == EngineTierRole::HostCpu)
    {
        return Some(cpu);
    }
    candidates.iter().copied().max_by(|a, b| {
        a.topology
            .tflops_fp16
            .total_cmp(&b.topology.tflops_fp16)
            .then_with(|| a.topology.vram_bytes.cmp(&b.topology.vram_bytes))
    })
}

/// Helper alias exposed for callers checking whether a topology is a large UMA Tier-1 candidate.
#[must_use]
pub const fn is_large_uma_igpu(topo: &DeviceTopologyInfo) -> bool {
    topo.is_igpu && !topo.is_weak_igpu() && topo.vram_bytes >= LARGE_UMA_PROMOTE_BYTES
}

#[cfg(test)]
mod tests {
    use prism_hal::{
        CoprocCaps, CoprocWorkloadKind, HalDeviceInfo, topology_from_device_info,
    };
    use prism_protocol::{AccelBackend, CoprocBackend};

    use super::*;

    fn make_device_info(
        backend: AccelBackend,
        name: &str,
        arch_tag: &str,
        total_gb: u64,
        bw: f64,
        unified: bool,
    ) -> DeviceTopologyInfo {
        let total = total_gb * BYTES_PER_GIB;
        let info = HalDeviceInfo {
            abi_version: 200,
            backend,
            total_memory_bytes: total,
            available_memory_bytes: total,
            safe_mem_budget_bytes: total,
            est_bandwidth_gbps: bw,
            is_unified_memory: unified,
            weight_layout_ver: 2,
            supports_hw_fp8: false,
            supports_hw_nvfp4: false,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: arch_tag.to_owned(),
            device_name: name.to_owned(),
        };
        topology_from_device_info(&info)
    }

    fn make_coproc_caps(backend: CoprocBackend, buckets: Vec<u32>) -> CoprocCaps {
        CoprocCaps {
            abi_version: 200,
            backend,
            peak_tops_int8: 45.0,
            peak_tflops_fp16: 22.0,
            shared_mem_budget_bytes: 2 * BYTES_PER_GIB,
            supports_zero_copy_shared_buf: true,
            supports_async_events: true,
            supported_quant_mask: 0b111,
            bucket_m_shapes: buckets,
            numa_node: 0,
            device_name: "Test NPU".to_owned(),
            driver_version: "1.0".to_owned(),
        }
    }

    #[test]
    fn deduplicates_cuda_and_vulkan_same_uuid_preferring_native_l1() {
        let rtx_cuda = make_device_info(
            AccelBackend::Cuda,
            "NVIDIA GeForce RTX 5080 (CUDA)",
            "sm_120",
            16,
            960.0,
            false,
        );
        let rtx_vulkan = make_device_info(
            AccelBackend::Vulkan,
            "NVIDIA GeForce RTX 5080 (Vulkan)",
            "vulkan_1_3",
            16,
            960.0,
            false,
        );
        let cpu = make_device_info(
            AccelBackend::Cpu,
            "AMD Ryzen 9 9950X (CPU)",
            "x86_64",
            64,
            90.0,
            false,
        );

        // Pass Vulkan BEFORE CUDA to prove priority wins over order!
        let arb = GlobalMemoryArbitrator::from_topologies(
            &[rtx_vulkan, rtx_cuda, cpu],
            HostMemorySnapshot {
                total_ram_bytes: 64 * BYTES_PER_GIB,
                free_ram_bytes: 48 * BYTES_PER_GIB,
                is_windows: false,
            },
            16 * BYTES_PER_GIB,
            HugePagePolicy::BestEffort2Mb,
        );

        let devs = arb.deduplicated_devices();
        assert_eq!(devs.len(), 2);
        let primary = arb
            .primary_gpu()
            .unwrap_or_else(|| panic!("expected primary GPU"));
        assert_eq!(primary.topology.backend, AccelBackend::Cuda);
        assert_eq!(primary.suppressed_duplicate_backends, vec![AccelBackend::Vulkan]);
    }

    #[test]
    fn raii_lease_guard_enforces_budgets_and_releases_on_drop()
    -> Result<(), Box<dyn std::error::Error>> {
        let rtx_cuda = make_device_info(
            AccelBackend::Cuda,
            "NVIDIA GeForce RTX 5080 (CUDA)",
            "sm_120",
            16,
            960.0,
            false,
        );
        let cpu = make_device_info(
            AccelBackend::Cpu,
            "Host CPU",
            "x86_64",
            32,
            80.0,
            false,
        );
        let arb = GlobalMemoryArbitrator::from_topologies(
            &[rtx_cuda, cpu],
            HostMemorySnapshot {
                total_ram_bytes: 32 * BYTES_PER_GIB,
                free_ram_bytes: 20 * BYTES_PER_GIB,
                is_windows: true,
            },
            24 * BYTES_PER_GIB,
            HugePagePolicy::BestEffort2Mb,
        );
        // Windows pinned cap: min(24 GiB, 20/2 = 10 GiB, 32 - 8 = 24 GiB) == 10 GiB
        assert_eq!(arb.pinned_ceiling_bytes(), 10 * BYTES_PER_GIB);

        {
            let g1 = arb.try_acquire_lease(MemoryDomain::DedicatedVram(0), 10 * BYTES_PER_GIB, "weights")?;
            assert_eq!(arb.leased_bytes(MemoryDomain::DedicatedVram(0)), 10 * BYTES_PER_GIB);
            assert_eq!(arb.available_bytes(MemoryDomain::DedicatedVram(0)), 6 * BYTES_PER_GIB);

            let over = arb.try_acquire_lease(MemoryDomain::DedicatedVram(0), 7 * BYTES_PER_GIB, "kv");
            assert!(matches!(over, Err(ArbitratorError::BudgetExceeded { .. })));

            let p1 = arb.try_acquire_pinned_host_lease(0, 6 * BYTES_PER_GIB, "moe_staging")?;
            let p_over = arb.try_acquire_pinned_host_lease(0, 5 * BYTES_PER_GIB, "l2_kv");
            assert!(matches!(
                p_over,
                Err(ArbitratorError::PinnedCeilingExceeded { .. })
            ));
            assert_eq!(arb.active_lease_count(), 2);
            drop(p1);
            drop(g1);
        }

        assert_eq!(arb.active_lease_count(), 0);
        assert_eq!(arb.leased_bytes(MemoryDomain::DedicatedVram(0)), 0);
        assert_eq!(arb.pinned_leased_bytes(), 0);
        assert_eq!(arb.available_pinned_bytes(), 10 * BYTES_PER_GIB);
        Ok(())
    }

    #[test]
    fn host_ram_contention_guard_masks_weak_igpu_promotes_uma_and_rejects_npu_moe()
    -> Result<(), Box<dyn std::error::Error>> {
        let weak_igpu = make_device_info(
            AccelBackend::Vulkan,
            "Intel(R) UHD Graphics 770 (Vulkan)",
            "vulkan_1_3",
            32,
            60.0,
            true,
        );
        let strong_uma = make_device_info(
            AccelBackend::Vulkan,
            "AMD Radeon 8060S Strix Halo (Vulkan)",
            "vulkan_1_3",
            128,
            256.0,
            true,
        );
        let cpu = make_device_info(
            AccelBackend::Cpu,
            "AMD Ryzen AI Max+ 395 (CPU)",
            "x86_64",
            128,
            256.0,
            true,
        );

        let arb_uma = GlobalMemoryArbitrator::from_topologies(
            &[weak_igpu, strong_uma, cpu],
            HostMemorySnapshot {
                total_ram_bytes: 128 * BYTES_PER_GIB,
                free_ram_bytes: 96 * BYTES_PER_GIB,
                is_windows: false,
            },
            32 * BYTES_PER_GIB,
            HugePagePolicy::BestEffort2Mb,
        );
        arb_uma.register_coproc_caps(make_coproc_caps(CoprocBackend::AmdXdna, vec![8, 64, 256]));

        // Strong UMA iGPU (8060S) promoted to Tier-1 PrimaryGpu; weak UHD masked
        let primary = arb_uma
            .primary_gpu()
            .unwrap_or_else(|| panic!("expected promoted UMA primary GPU"));
        assert!(primary.topology.is_same_physical_device(&strong_uma));
        assert!(is_large_uma_igpu(&primary.topology));

        // Decode (batch_size <= 4): Single-Winner in HostRam(0) -> strong UMA iGPU only, CPU & weak UHD excluded
        let decode_sched = arb_uma.schedule_workload(WorkloadPhase::Decode { batch_size: 2 })?;
        assert_eq!(decode_sched.masked_weak_igpus.len(), 1);
        assert_eq!(decode_sched.host_ram_winners.len(), 1);
        assert!(decode_sched.host_ram_winners[0].1.is_same_physical_device(&strong_uma));
        assert!(!decode_sched.concurrent_npu_allowed);

        // Prefill (batch_size >= 8): concurrent strong iGPU + CPU + NPU (still masking weak UHD!)
        let prefill_sched = arb_uma.schedule_workload(WorkloadPhase::Prefill { batch_size: 8 })?;
        assert_eq!(prefill_sched.masked_weak_igpus.len(), 1);
        assert_eq!(prefill_sched.host_ram_winners.len(), 2);
        assert!(prefill_sched.concurrent_npu_allowed);
        assert_eq!(prefill_sched.admitted_npus, vec![CoprocBackend::AmdXdna]);

        // Side model Embedding admitted on NPU, while DynamicMoeRouting is strictly rejected (D2)
        let embed_sched = arb_uma.schedule_workload(WorkloadPhase::ResidentSideModel {
            kind: CoprocWorkloadKind::Embedding,
            bucket_m: 64,
        })?;
        assert_eq!(embed_sched.admitted_npus, vec![CoprocBackend::AmdXdna]);

        let moe_err = arb_uma.schedule_workload(WorkloadPhase::ResidentSideModel {
            kind: CoprocWorkloadKind::DynamicMoeRouting,
            bucket_m: 64,
        });
        assert!(matches!(
            moe_err,
            Err(ArbitratorError::DynamicMoeRoutingForbidden(_))
        ));
        Ok(())
    }

    #[test]
    fn windows_pinned_ceiling_and_hugepage_best_effort_fallback() {
        // Windows: min(configured=40 GiB, free=32/2=16 GiB, total=24-8=16 GiB) -> 16 GiB
        assert_eq!(
            GlobalMemoryArbitrator::compute_pinned_ceiling_bytes(
                40 * BYTES_PER_GIB,
                32 * BYTES_PER_GIB,
                24 * BYTES_PER_GIB,
                true,
            ),
            16 * BYTES_PER_GIB
        );
        // Windows tiny 8 GiB total RAM -> total - 8 GiB = 0
        assert_eq!(
            GlobalMemoryArbitrator::compute_pinned_ceiling_bytes(
                4 * BYTES_PER_GIB,
                4 * BYTES_PER_GIB,
                8 * BYTES_PER_GIB,
                true,
            ),
            0
        );
        // Non-Windows: min(configured=24 GiB, free=20*0.75=15 GiB) -> 15 GiB
        assert_eq!(
            GlobalMemoryArbitrator::compute_pinned_ceiling_bytes(
                24 * BYTES_PER_GIB,
                20 * BYTES_PER_GIB,
                32 * BYTES_PER_GIB,
                false,
            ),
            15 * BYTES_PER_GIB
        );
        // Low-RAM non-Windows (<=20 GiB, e.g. 16 GiB Linux/WSL2 VM): deducts 4 GiB OS headroom & free/2
        assert_eq!(
            GlobalMemoryArbitrator::compute_pinned_ceiling_bytes(
                16 * BYTES_PER_GIB,
                14 * BYTES_PER_GIB,
                16 * BYTES_PER_GIB,
                false,
            ),
            7 * BYTES_PER_GIB
        );
        assert_eq!(
            GlobalMemoryArbitrator::compute_pinned_ceiling_bytes(
                16 * BYTES_PER_GIB,
                12 * BYTES_PER_GIB,
                10 * BYTES_PER_GIB,
                false,
            ),
            6 * BYTES_PER_GIB
        );

        let no_priv = HugePageAllocationPlan::probe_with_flags(HugePagePolicy::BestEffort2Mb, true, false);
        assert_eq!(no_priv.resolved_page_size, ResolvedPageSize::Standard4Kb);
        assert_eq!(no_priv.page_bytes, 4096);
        assert!(!no_priv.hugepages_available);
        assert!(no_priv.fallback_reason.is_some());

        let granted = HugePageAllocationPlan::probe_with_flags(HugePagePolicy::BestEffort2Mb, true, true);
        assert_eq!(granted.resolved_page_size, ResolvedPageSize::Huge2Mb);
        assert_eq!(granted.page_bytes, 2 * 1024 * 1024);
        assert!(granted.hugepages_available);
        assert!(granted.fallback_reason.is_none());
        assert_eq!(granted.align_bytes(4097), 2 * 1024 * 1024);
    }

    fn make_pressure_snapshot(
        level: OsMemoryPressureLevel,
        low_memory_signaled: bool,
    ) -> OsMemoryPressureSnapshot {
        OsMemoryPressureSnapshot {
            level,
            available_bytes: match level {
                OsMemoryPressureLevel::Normal => 16 * BYTES_PER_GIB,
                OsMemoryPressureLevel::Warning => 4 * BYTES_PER_GIB,
                OsMemoryPressureLevel::Critical => BYTES_PER_GIB,
            },
            total_bytes: 32 * BYTES_PER_GIB,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            low_memory_signaled,
            source_tag: "test_probe".to_owned(),
        }
    }

    #[test]
    fn granule_pool_conserves_capacity_on_kv_moe_transfers_and_reclaims_moe_first()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut pool = GranulePool::new(10);
        assert_eq!(pool.granule_bytes(), DEFAULT_GRANULE_BYTES);
        assert_eq!(pool.max_total_granules(), 10);
        assert_eq!(pool.free_granules(), 10);

        pool.acquire_granules(GranuleKind::KvSlab, 6)?;
        pool.acquire_granules(GranuleKind::MoeExpertSlot, 4)?;
        assert_eq!(pool.used_granules(), 10);
        assert_eq!(pool.free_granules(), 0);

        // Over-acquire must fail without exceeding ceiling
        let over = pool.acquire_granules(GranuleKind::KvSlab, 1);
        assert!(matches!(over, Err(ArbitratorError::GranulePoolExhausted { .. })));

        // Zero-allocation in-pool transfer from MoE to KV conserves total = 10 even at 100% full
        pool.transfer_granules(GranuleKind::MoeExpertSlot, GranuleKind::KvSlab, 2)?;
        assert_eq!(pool.kv_granules(), 8);
        assert_eq!(pool.moe_granules(), 2);
        assert_eq!(pool.used_granules(), 10);

        // Insufficient transfer is rejected cleanly
        let bad_xfer = pool.transfer_granules(GranuleKind::MoeExpertSlot, GranuleKind::KvSlab, 3);
        assert!(matches!(
            bad_xfer,
            Err(ArbitratorError::GranuleTransferInsufficient { .. })
        ));

        // Pressure ceiling 0.70 -> ceiling = 7, excess = 3:
        // must reclaim all 2 MoE granules first, then 1 KV granule!
        let (kv_reclaim, moe_reclaim) = pool.apply_pressure_ceiling(0.70);
        assert_eq!((kv_reclaim, moe_reclaim), (1, 2));
        assert_eq!(pool.effective_ceiling_granules(), 7);
        assert_eq!(pool.overage_granules(), 3);

        // Once L3 releases those granules at safe step boundary, overage drops to 0
        assert_eq!(pool.release_granules(GranuleKind::MoeExpertSlot, moe_reclaim), 2);
        assert_eq!(pool.release_granules(GranuleKind::KvSlab, kv_reclaim), 1);
        assert_eq!(pool.used_granules(), 7);
        assert_eq!(pool.overage_granules(), 0);
        assert_eq!(pool.apply_pressure_ceiling(0.70), (0, 0));

        // Recovery back to 1.00 restores full capacity ceiling
        assert_eq!(pool.apply_pressure_ceiling(1.0), (0, 0));
        assert_eq!(pool.effective_ceiling_granules(), 10);
        assert_eq!(pool.free_granules(), 3);
        Ok(())
    }

    #[test]
    fn memory_pressure_controller_enforces_hysteresis_and_coordinates_granule_pool() {
        let mut pool = GranulePool::new(100);
        assert!(pool.acquire_granules(GranuleKind::KvSlab, 60).is_ok());
        assert!(pool.acquire_granules(GranuleKind::MoeExpertSlot, 40).is_ok());

        let total_bytes = pool.max_total_bytes();
        let cfg = MemoryPressureYieldConfig {
            normal_ratio: 1.00,
            warning_ratio: 0.70,
            critical_ratio: 0.35,
            cooldown_ms: 5_000,
            recovery_step: 0.35,
        };
        let mut ctrl = MemoryPressureYieldController::new(total_bytes, cfg);

        // Normal at baseline -> Hold
        let (d0, r0) = ctrl.evaluate_and_apply_granules(
            &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
            0,
            &mut pool,
        );
        assert_eq!(d0, YieldDecision::Hold);
        assert_eq!(r0, (0, 0));

        // Warning -> immediate shrink to 0.70 (reclaim 30 granules: 30 MoE, 0 KV)
        let (d1, r1) = ctrl.evaluate_and_apply_granules(
            &make_pressure_snapshot(OsMemoryPressureLevel::Warning, false),
            1_000,
            &mut pool,
        );
        assert!(matches!(
            d1,
            YieldDecision::Shrink {
                level: OsMemoryPressureLevel::Warning,
                target_ratio,
                reclaim_bytes,
            } if (target_ratio - 0.70).abs() < 1e-9 && reclaim_bytes > 0
        ));
        assert_eq!(r1, (0, 30));
        pool.release_granules(GranuleKind::MoeExpertSlot, r1.1);

        // Critical -> immediate shrink to 0.35 (reclaim remaining 10 MoE + 25 KV = 35 granules)
        let (d2, r2) = ctrl.evaluate_and_apply_granules(
            &make_pressure_snapshot(OsMemoryPressureLevel::Critical, true),
            2_000,
            &mut pool,
        );
        assert!(matches!(
            d2,
            YieldDecision::Shrink {
                level: OsMemoryPressureLevel::Critical,
                target_ratio,
                ..
            } if (target_ratio - 0.35).abs() < 1e-9
        ));
        assert_eq!(r2, (25, 10));
        pool.release_granules(GranuleKind::MoeExpertSlot, r2.1);
        pool.release_granules(GranuleKind::KvSlab, r2.0);
        assert_eq!(pool.used_granules(), 35);

        // Normal returns at t=3_000, t=5_000, t=7_999 (< cooldown_ms=5_000) -> MUST Hold (no thrash!)
        assert_eq!(
            ctrl.evaluate_snapshot(
                &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
                3_000
            ),
            YieldDecision::Hold
        );
        assert_eq!(
            ctrl.evaluate_snapshot(
                &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
                7_999
            ),
            YieldDecision::Hold
        );
        // Transient Warning jitter at t=8_000 resets cooldown timer (already at 0.35 so Hold)
        assert_eq!(
            ctrl.evaluate_snapshot(
                &make_pressure_snapshot(OsMemoryPressureLevel::Warning, false),
                8_000
            ),
            YieldDecision::Hold
        );
        assert_eq!(
            ctrl.evaluate_snapshot(
                &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
                8_500
            ),
            YieldDecision::Hold
        );
        assert_eq!(
            ctrl.evaluate_snapshot(
                &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
                13_499
            ),
            YieldDecision::Hold
        );

        // Continuous Normal past cooldown (8_500 + 5_000 = 13_500) -> step 1 recovery to 0.70
        let (rec1, _) = ctrl.evaluate_and_apply_granules(
            &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
            13_500,
            &mut pool,
        );
        assert!(matches!(
            rec1,
            YieldDecision::Recover { target_ratio } if (target_ratio - 0.70).abs() < 1e-9
        ));
        assert_eq!(pool.effective_ceiling_granules(), 70);

        // Must wait another cooldown window before stepping from 0.70 -> 1.00
        assert_eq!(
            ctrl.evaluate_snapshot(
                &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
                16_000
            ),
            YieldDecision::Hold
        );
        let (rec2, _) = ctrl.evaluate_and_apply_granules(
            &make_pressure_snapshot(OsMemoryPressureLevel::Normal, false),
            18_500,
            &mut pool,
        );
        assert!(matches!(
            rec2,
            YieldDecision::Recover { target_ratio } if (target_ratio - 1.00).abs() < 1e-9
        ));
        assert_eq!(pool.effective_ceiling_granules(), 100);

        let stats = ctrl.stats();
        assert_eq!(stats.yield_events, 2);
        assert_eq!(stats.recover_events, 2);
        assert!(stats.reclaimed_bytes_total > 0);
        assert!((stats.current_ratio - 1.00).abs() < 1e-9);
        assert_eq!(stats.last_level, OsMemoryPressureLevel::Normal);
    }

    #[test]
    fn memory_pressure_controller_polls_live_hal_monitor()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut ctrl = MemoryPressureYieldController::with_monitor(
            4 * BYTES_PER_GIB,
            MemoryPressureYieldConfig::default(),
        )?;
        let (snap, decision) = ctrl.poll_and_evaluate(100)?;
        assert!(snap.total_bytes > 0);
        assert!(!snap.source_tag.is_empty());
        assert_eq!(ctrl.stats().last_level, snap.level);
        if snap.level == OsMemoryPressureLevel::Normal && !snap.low_memory_signaled {
            assert_eq!(decision, YieldDecision::Hold);
        }
        Ok(())
    }
}
