//! L3/L4 Multi-model pool manager aligned with `POST /admin/v1/models/reconcile`
//! and `POST /admin/v1/models/{id}/residency`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use prism_hal::memory_pressure::OsMemoryBudgetSnapshot;
use prism_hal::{
    HalDevice, OsMemoryPressureLevel, OsMemoryPressureMonitor, OsMemoryPressureSnapshot,
    StorageTierKind,
};
use prism_protocol::{
    EngineRuntimeStatus, HardwareConfig, ModelSpec, PlacementTier, PrismArtifactMetaJson,
    QuantizationMode, ReconcileModelState, ReconcileModelTarget, ResidencyMode, RunMode,
};

use crate::error::InferError;
use crate::placement::arbitrator::{
    GlobalMemoryArbitrator, GranuleKind, GranulePool, MemoryLeaseGuard,
    MemoryPressureYieldConfig, MemoryPressureYieldController, MemoryPressureYieldStats,
    YieldDecision,
};
use crate::placement::config::{ModelArchConfig, ModelFamily};
use crate::placement::solver::{
    ColdExpertExecutionMode, ExpertPrefetchPlan, LayerResidencyBreakdown, NvmeIoStrategy,
    PlacementDecision, PlacementOptions, PlacementSolverEnv, StorageGuardrailStatus,
    solve_placement_with_env,
};
use crate::loader::prism_pack::{PrismReader, ensure_or_pack_prism_cache, evict_prism_cache_lru};
use crate::scheduler::expert_cache::{ExpertCachePool, TieredExpertPool};
use crate::scheduler::radix::RadixPrefixCache;
use crate::scheduler::telemetry::global_telemetry;
use crate::runtime::causal_lm::CausalLmModel;
use crate::runtime::encoder::BertEncoderModel;
use crate::runtime::exec_plan::ExecPlan;

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
const BYTES_PER_MIB: u64 = 1024 * 1024;
const STEP_BOUNDARY_YIELD_POLL_INTERVAL: u64 = 16;
const RECOVERY_MIN_FREE_RAM_PCT: u64 = 20;
const RECOVERY_MAX_GPU_USED_PCT: u64 = 75;
const RECOVERY_MIN_STABLE_NORMAL_POLLS: u64 = 2;

#[derive(Clone)]
pub enum LoadedEngine {
    Causal(Arc<CausalLmModel>),
    Encoder(Arc<BertEncoderModel>),
}

/// Synchronized MoE expert cache telemetry view across `ManagedModelEntry.expert_cache`
/// and live `CausalLmModel` (`NvmeExpertPager` / `MetalCausalGraph`) caches.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ModelExpertCacheMetrics {
    pub resident_slots: usize,
    pub capacity_slots: usize,
    pub resident_bytes: u64,
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_ratio: f64,
    pub cold_read_bytes: u64,
}

/// Outcome returned by [`ModelPool`] memory-pressure yield evaluation and cache shedding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPressureYieldOutcome {
    pub decision: YieldDecision,
    pub radix_freed_bytes: usize,
    pub expert_cache_freed_bytes: usize,
    pub nvme_pager_freed_bytes: usize,
    pub ram_experts_freed_bytes: usize,
    pub logical_evicted_bytes: usize,
    pub physical_reclaimed_bytes: usize,
    pub background_work_paused: bool,
    pub read_ahead_paused: bool,
}

impl MemoryPressureYieldOutcome {
    const fn hold(
        decision: YieldDecision,
        background_work_paused: bool,
        read_ahead_paused: bool,
    ) -> Self {
        Self {
            decision,
            radix_freed_bytes: 0,
            expert_cache_freed_bytes: 0,
            nvme_pager_freed_bytes: 0,
            ram_experts_freed_bytes: 0,
            logical_evicted_bytes: 0,
            physical_reclaimed_bytes: 0,
            background_work_paused,
            read_ahead_paused,
        }
    }
}

pub struct ManagedModelEntry {
    pub spec: ModelSpec,
    wake: Arc<Mutex<()>>,
    prism_override: Option<PathBuf>,
    idle_since: Mutex<Option<Instant>>,
    pub runtime_status: EngineRuntimeStatus,
    pub placement_tier: PlacementTier,
    pub est_tpot_ms: f64,
    pub message: String,
    pub artifact_meta: Option<PrismArtifactMetaJson>,
    pub placement_decision: Option<PlacementDecision>,
    pub weight_fingerprint: Option<String>,
    pub last_reload_error: Option<String>,
    pub engine: Option<LoadedEngine>,
    expert_cache: Option<Arc<Mutex<ExpertCachePool>>>,
    tiered_expert_pool: Option<Arc<Mutex<TieredExpertPool>>>,
    _vram_lease: Option<MemoryLeaseGuard>,
    _ram_lease: Option<MemoryLeaseGuard>,
}

struct StepYieldGuard<'a>(&'a AtomicBool);

impl Drop for StepYieldGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct PoolPressureState {
    radix: Arc<RadixPrefixCache>,
    granule_pool: Arc<Mutex<GranulePool>>,
    pressure_controller: Arc<Mutex<MemoryPressureYieldController>>,
    os_budget_monitor: Mutex<Option<OsMemoryPressureMonitor>>,
    last_budget_snapshot: Mutex<Option<OsMemoryBudgetSnapshot>>,
    background_work_paused: AtomicBool,
    read_ahead_paused: AtomicBool,
    normal_stable_polls: AtomicU64,
    watermark_stable_since_ms: AtomicU64,
    yield_in_progress: AtomicBool,
    models: Weak<RwLock<BTreeMap<String, ManagedModelEntry>>>,
}

impl PoolPressureState {
    fn entry_expert_cache_metrics(entry: &ManagedModelEntry) -> Option<ModelExpertCacheMetrics> {
        let mut metrics = ModelExpertCacheMetrics::default();
        let mut has_any = false;
        let mut ema_fallback: Option<f64> = None;

        if let Some(cache) = &entry.expert_cache
            && let Ok(ec) = cache.lock()
        {
            has_any = true;
            metrics.resident_slots = ec.resident_count();
            metrics.capacity_slots = ec.capacity();
            metrics.resident_bytes = ec.resident_bytes();
            metrics.budget_bytes = ec.active_budget_bytes();
            metrics.cold_read_bytes = ec.cold_read_bytes_total();
            ema_fallback = ec.hit_rate_ema();
        }

        if let Some(tiered) = &entry.tiered_expert_pool
            && let Ok(tp) = tiered.lock()
        {
            has_any = true;
            let st = tp.snapshot_stats();
            let hits = st.tier1_hits.saturating_add(st.tier2_hits);
            metrics.hits = metrics.hits.saturating_add(hits);
            metrics.misses = metrics.misses.saturating_add(st.tier3_nvme_reads);
            metrics.cold_read_bytes = metrics.cold_read_bytes.max(st.nvme_bytes_read);
            if metrics.resident_slots == 0 {
                metrics.resident_slots = st.vram_resident.saturating_add(st.ram_resident);
                metrics.capacity_slots = st.vram_capacity.saturating_add(st.ram_capacity);
            }
            metrics.resident_bytes = metrics.resident_bytes.max(tp.ram_resident_bytes() as u64);
            if let Some(b) = tp.ram_byte_budget() {
                metrics.budget_bytes = metrics.budget_bytes.max(b as u64);
            }
        }

        if let Some(LoadedEngine::Causal(causal)) = &entry.engine {
            if let Some(nvme_stats) = causal.nvme_expert_pool_stats() {
                has_any = true;
                let hits = nvme_stats.tier1_hits.saturating_add(nvme_stats.tier2_hits);
                let misses = nvme_stats.tier3_nvme_reads;
                metrics.hits = metrics.hits.saturating_add(hits);
                metrics.misses = metrics.misses.saturating_add(misses);
                metrics.cold_read_bytes = metrics
                    .cold_read_bytes
                    .max(nvme_stats.nvme_bytes_read);
                if metrics.resident_slots == 0 {
                    metrics.resident_slots = nvme_stats
                        .vram_resident
                        .saturating_add(nvme_stats.ram_resident);
                    metrics.capacity_slots = nvme_stats
                        .vram_capacity
                        .saturating_add(nvme_stats.ram_capacity);
                }
                if let Some(used) = causal.nvme_expert_ram_used_bytes() {
                    metrics.resident_bytes = metrics.resident_bytes.max(used as u64);
                }
                if let Some(budget) = causal.nvme_expert_ram_budget_bytes() {
                    metrics.budget_bytes = metrics.budget_bytes.max(budget as u64);
                }
            }
            if let Some((g_hits, g_misses)) =
                causal.metal_graph().and_then(|g| g.expert_cache_stats())
            {
                has_any = true;
                metrics.hits = metrics.hits.saturating_add(g_hits);
                metrics.misses = metrics.misses.saturating_add(g_misses);
            }
        }

        if !has_any {
            return None;
        }
        let total = metrics.hits.saturating_add(metrics.misses);
        metrics.hit_ratio = if total > 0 {
            (metrics.hits as f64 / total as f64).clamp(0.0, 1.0)
        } else {
            ema_fallback.unwrap_or(0.0).clamp(0.0, 1.0)
        };
        Some(metrics)
    }

    fn sync_state_pool_telemetry(&self) {
        if let Ok(gp) = self.granule_pool.lock() {
            let st = gp.stats();
            global_telemetry().record_state_pool_blocks(
                gp.used_granules() as u64,
                st.max_total_granules as u64,
            );
        }
    }

    fn sync_expert_cache_telemetry(&self) {
        self.sync_state_pool_telemetry();
        let Some(models) = self.models.upgrade() else {
            return;
        };
        let Ok(guard) = models.read() else {
            return;
        };
        let tc = global_telemetry();
        for (model_id, entry) in guard.iter() {
            if let Some(m) = Self::entry_expert_cache_metrics(entry) {
                tc.record_model_expert_cache_hit_ratio(model_id, m.hit_ratio);
            }
        }
    }

    fn poll_live_budget(&self, non_blocking: bool) -> Option<OsMemoryBudgetSnapshot> {
        let mut guard = if non_blocking {
            self.os_budget_monitor.try_lock().ok()?
        } else {
            self.os_budget_monitor.lock().ok()?
        };
        if guard.is_none() {
            *guard = OsMemoryPressureMonitor::new().ok();
        }
        let budget = guard.as_ref()?.poll_with_budget().ok()?;
        drop(guard);
        let cache_guard = if non_blocking {
            self.last_budget_snapshot.try_lock().ok()
        } else {
            self.last_budget_snapshot.lock().ok()
        };
        if let Some(mut g) = cache_guard {
            *g = Some(budget.clone());
        }
        Some(budget)
    }

    fn passes_recovery_watermark(
        pressure: &OsMemoryPressureSnapshot,
        budget: Option<&OsMemoryBudgetSnapshot>,
    ) -> bool {
        if pressure.level != OsMemoryPressureLevel::Normal || pressure.low_memory_signaled {
            return false;
        }
        if pressure.total_bytes > 0
            && pressure.available_bytes.saturating_mul(100)
                < pressure.total_bytes.saturating_mul(RECOVERY_MIN_FREE_RAM_PCT)
        {
            return false;
        }
        if let Some(b) = budget
            && b.gpu_budget_bytes > 0
            && b.gpu_current_usage_bytes.saturating_mul(100)
                >= b.gpu_budget_bytes.saturating_mul(RECOVERY_MAX_GPU_USED_PCT)
        {
            return false;
        }
        true
    }

    fn poll_step_boundary_yield(&self, step_idx: u64) -> YieldDecision {
        if !step_idx.is_multiple_of(STEP_BOUNDARY_YIELD_POLL_INTERVAL) {
            return YieldDecision::Hold;
        }
        if self
            .yield_in_progress
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return YieldDecision::Hold;
        }
        let _guard = StepYieldGuard(&self.yield_in_progress);
        let Some(budget) = self.poll_live_budget(true) else {
            return YieldDecision::Hold;
        };
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        self.evaluate_snapshot_core(&budget.pressure, Some(&budget), now_ms, true)
            .decision
    }

    fn evaluate_snapshot_core(
        &self,
        snapshot: &OsMemoryPressureSnapshot,
        budget: Option<&OsMemoryBudgetSnapshot>,
        now_ms: u64,
        non_blocking: bool,
    ) -> MemoryPressureYieldOutcome {
        let mut effective = snapshot.clone();
        if let Some(b) = budget {
            let gpu_level = prism_hal::memory_pressure::classify_gpu_budget_pressure(
                effective.level,
                b.gpu_budget_bytes,
                b.gpu_current_usage_bytes,
            );
            if gpu_level > effective.level {
                effective.level = gpu_level;
            }
            if gpu_level == OsMemoryPressureLevel::Critical {
                effective.low_memory_signaled = true;
            }
        }

        let decision = {
            let ctrl_res = if non_blocking {
                self.pressure_controller.try_lock().ok()
            } else {
                self.pressure_controller.lock().ok()
            };
            let Some(mut ctrl) = ctrl_res else {
                return MemoryPressureYieldOutcome::hold(
                    YieldDecision::Hold,
                    self.background_work_paused.load(Ordering::Acquire),
                    self.read_ahead_paused.load(Ordering::Acquire),
                );
            };
            let under_pressure =
                effective.level != OsMemoryPressureLevel::Normal || effective.low_memory_signaled;
            if under_pressure {
                self.normal_stable_polls.store(0, Ordering::Release);
                self.watermark_stable_since_ms.store(u64::MAX, Ordering::Release);
                ctrl.evaluate_snapshot(&effective, now_ms)
            } else {
                let stats = ctrl.stats();
                let cfg = ctrl.config();
                let already_shrunk = stats.current_ratio < cfg.normal_ratio - 1e-9
                    || self.background_work_paused.load(Ordering::Acquire)
                    || self.read_ahead_paused.load(Ordering::Acquire);
                if !already_shrunk {
                    self.normal_stable_polls.store(0, Ordering::Release);
                    self.watermark_stable_since_ms.store(u64::MAX, Ordering::Release);
                    ctrl.evaluate_snapshot(&effective, now_ms)
                } else if !Self::passes_recovery_watermark(&effective, budget) {
                    self.normal_stable_polls.store(0, Ordering::Release);
                    self.watermark_stable_since_ms.store(u64::MAX, Ordering::Release);
                    if stats.current_ratio <= cfg.warning_ratio + 1e-9 {
                        let mut hold_snap = effective;
                        hold_snap.level = OsMemoryPressureLevel::Warning;
                        hold_snap.low_memory_signaled = false;
                        ctrl.evaluate_snapshot(&hold_snap, now_ms)
                    } else {
                        YieldDecision::Hold
                    }
                } else {
                    let prev_since = self.watermark_stable_since_ms.load(Ordering::Acquire);
                    let since = if prev_since == u64::MAX || now_ms < prev_since {
                        self.watermark_stable_since_ms.store(now_ms, Ordering::Release);
                        now_ms
                    } else {
                        prev_since
                    };
                    let stable = self.normal_stable_polls.fetch_add(1, Ordering::AcqRel) + 1;
                    // Gate BEFORE calling `ctrl.evaluate_snapshot`: calling it while suppressed
                    // advances `ctrl.current_ratio` without applying `Recover`, causing permanent livelock.
                    if stable >= RECOVERY_MIN_STABLE_NORMAL_POLLS
                        && now_ms.saturating_sub(since) >= cfg.cooldown_ms
                    {
                        ctrl.evaluate_snapshot(&effective, now_ms)
                    } else {
                        YieldDecision::Hold
                    }
                }
            }
        };
        self.apply_pressure_decision_with_mode(decision, non_blocking)
    }

    fn apply_pressure_decision_with_mode(
        &self,
        decision: YieldDecision,
        non_blocking: bool,
    ) -> MemoryPressureYieldOutcome {
        let ratio = match decision {
            YieldDecision::Shrink { target_ratio, .. } => {
                self.background_work_paused.store(true, Ordering::Release);
                self.read_ahead_paused.store(true, Ordering::Release);
                target_ratio
            }
            YieldDecision::Recover { target_ratio } => {
                if target_ratio >= 1.0 - 1e-9 {
                    self.background_work_paused.store(false, Ordering::Release);
                    self.read_ahead_paused.store(false, Ordering::Release);
                    self.normal_stable_polls.store(0, Ordering::Release);
                    self.watermark_stable_since_ms.store(u64::MAX, Ordering::Release);
                } else if target_ratio >= 0.70 {
                    self.read_ahead_paused.store(false, Ordering::Release);
                }
                target_ratio
            }
            YieldDecision::Hold => {
                if !non_blocking {
                    self.sync_expert_cache_telemetry();
                }
                return MemoryPressureYieldOutcome::hold(
                    decision,
                    self.background_work_paused.load(Ordering::Acquire),
                    self.read_ahead_paused.load(Ordering::Acquire),
                );
            }
        };

        let gp_res = if non_blocking {
            self.granule_pool.try_lock().ok()
        } else {
            self.granule_pool.lock().ok()
        };
        if let Some(mut gp) = gp_res {
            let (kv_reclaim, moe_reclaim) = gp.apply_pressure_ceiling(ratio);
            if moe_reclaim > 0 {
                let _ = gp.release_granules(GranuleKind::MoeExpertSlot, moe_reclaim);
            }
            if kv_reclaim > 0 {
                let _ = gp.release_granules(GranuleKind::KvSlab, kv_reclaim);
            }
        }

        let radix_freed_bytes = self.radix.apply_memory_pressure_ratio(ratio);
        let mut expert_cache_freed_bytes = 0usize;
        let mut nvme_pager_freed_bytes = 0usize;
        let mut tiered_ram_freed_bytes = 0usize;
        let mut tiered_logical_vram_bytes = 0usize;

        let models_arc = self.models.upgrade();
        let models_res = models_arc.as_ref().and_then(|m| {
            if non_blocking {
                m.try_read().ok()
            } else {
                m.read().ok()
            }
        });
        if let Some(guard) = models_res {
            let ra_paused = self.read_ahead_paused.load(Ordering::Acquire);
            for entry in guard.values() {
                // Metadata-only W-TinyLFU ExpertCachePool: accounted strictly in
                // `logical_evicted_bytes`, NEVER in `physical_reclaimed_bytes`.
                if let Some(cache) = &entry.expert_cache {
                    let ec_res = if non_blocking {
                        cache.try_lock().ok()
                    } else {
                        cache.lock().ok()
                    };
                    if let Some(mut ec) = ec_res {
                        expert_cache_freed_bytes = expert_cache_freed_bytes
                            .saturating_add(ec.apply_memory_pressure_ratio(ratio));
                    }
                }
                if let Some(tiered) = &entry.tiered_expert_pool {
                    let tp_res = if non_blocking {
                        tiered.try_lock().ok()
                    } else {
                        tiered.lock().ok()
                    };
                    if let Some(mut tp) = tp_res {
                        let out = tp.apply_memory_pressure_ratio_detailed(ratio);
                        if !ra_paused {
                            tp.resume_read_ahead();
                        }
                        tiered_ram_freed_bytes = tiered_ram_freed_bytes
                            .saturating_add(out.physical_ram_freed_bytes);
                        tiered_logical_vram_bytes = tiered_logical_vram_bytes
                            .saturating_add(out.logical_vram_evicted_bytes);
                    }
                }
                if let Some(LoadedEngine::Causal(causal)) = &entry.engine {
                    nvme_pager_freed_bytes = nvme_pager_freed_bytes
                        .saturating_add(causal.apply_memory_pressure_ratio_with_mode(ratio, non_blocking));
                }
            }
        }
        if !non_blocking {
            self.sync_expert_cache_telemetry();
        }
        let ram_experts_freed_bytes = tiered_ram_freed_bytes.saturating_add(nvme_pager_freed_bytes);
        let logical_evicted_bytes = expert_cache_freed_bytes.saturating_add(tiered_logical_vram_bytes);
        let physical_reclaimed_bytes = radix_freed_bytes.saturating_add(ram_experts_freed_bytes);
        MemoryPressureYieldOutcome {
            decision,
            radix_freed_bytes,
            expert_cache_freed_bytes,
            nvme_pager_freed_bytes,
            ram_experts_freed_bytes,
            logical_evicted_bytes,
            physical_reclaimed_bytes,
            background_work_paused: self.background_work_paused.load(Ordering::Acquire),
            read_ahead_paused: self.read_ahead_paused.load(Ordering::Acquire),
        }
    }
}

pub struct ModelPool {
    device: HalDevice,
    hardware: HardwareConfig,
    run_mode: RunMode,
    arbitrator: Arc<GlobalMemoryArbitrator>,
    _kv_pinned_lease: Option<MemoryLeaseGuard>,
    radix: Arc<RadixPrefixCache>,
    granule_pool: Arc<Mutex<GranulePool>>,
    pressure_controller: Arc<Mutex<MemoryPressureYieldController>>,
    pressure: Arc<PoolPressureState>,
    models: Arc<RwLock<BTreeMap<String, ManagedModelEntry>>>,
}

impl ModelPool {
    pub fn new(device: HalDevice, hardware: HardwareConfig) -> Self {
        Self::with_run_mode(device, hardware, RunMode::OnlineServe)
    }

    pub fn with_run_mode(device: HalDevice, hardware: HardwareConfig, run_mode: RunMode) -> Self {
        let arbitrator = Arc::new(GlobalMemoryArbitrator::from_hal_device(&device, &hardware));
        let topo = device.topology_info();
        let l3_dir = if hardware.radix_l3_nvme_dir.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(&hardware.radix_l3_nvme_dir))
        };
        let kv_configured_bytes = hardware
            .effective_l2_kv_pinned_gb()
            .saturating_mul(BYTES_PER_GIB);
        let kv_capped_bytes = kv_configured_bytes.min(arbitrator.available_pinned_bytes());
        let kv_pinned_lease = if kv_capped_bytes > 0 {
            arbitrator
                .try_acquire_pinned_host_lease(topo.numa_node, kv_capped_bytes, "radix_l2_kv")
                .ok()
        } else {
            None
        };
        let actual_kv_bytes = kv_pinned_lease.as_ref().map_or(0, MemoryLeaseGuard::bytes);
        let ram_mb = (actual_kv_bytes / BYTES_PER_MIB) as usize;
        let l3_max_bytes = hardware.radix_l3_max_gb.saturating_mul(BYTES_PER_GIB);
        let radix = Arc::new(RadixPrefixCache::with_nvme_limit(
            device.clone(),
            ram_mb,
            l3_dir,
            l3_max_bytes,
        ));
        let moe_configured_bytes = hardware.effective_moe_pinned_bytes();
        let unified_budget_bytes = actual_kv_bytes.saturating_add(moe_configured_bytes);
        let mut gp = GranulePool::from_budget_bytes(unified_budget_bytes, 64 * BYTES_PER_MIB);
        let init_kv_granules = gp.granules_for_bytes_ceil(actual_kv_bytes).min(gp.free_granules());
        let _ = gp.acquire_granules(GranuleKind::KvSlab, init_kv_granules);
        let granule_pool = Arc::new(Mutex::new(gp));
        let pressure_ctrl = MemoryPressureYieldController::new(
            unified_budget_bytes,
            MemoryPressureYieldConfig::default(),
        );
        let pressure_controller = Arc::new(Mutex::new(pressure_ctrl));
        let models = Arc::new(RwLock::new(BTreeMap::new()));
        let pressure = Arc::new(PoolPressureState {
            radix: Arc::clone(&radix),
            granule_pool: Arc::clone(&granule_pool),
            pressure_controller: Arc::clone(&pressure_controller),
            os_budget_monitor: Mutex::new(None),
            last_budget_snapshot: Mutex::new(None),
            background_work_paused: AtomicBool::new(false),
            read_ahead_paused: AtomicBool::new(false),
            normal_stable_polls: AtomicU64::new(0),
            watermark_stable_since_ms: AtomicU64::new(u64::MAX),
            yield_in_progress: AtomicBool::new(false),
            models: Arc::downgrade(&models),
        });
        let pool = Self {
            device,
            hardware,
            run_mode,
            arbitrator,
            _kv_pinned_lease: kv_pinned_lease,
            radix,
            granule_pool,
            pressure_controller,
            pressure,
            models,
        };
        pool.sync_state_pool_telemetry();
        pool
    }

    pub const fn run_mode(&self) -> RunMode {
        self.run_mode
    }

    pub fn hardware(&self) -> &HardwareConfig {
        &self.hardware
    }

    pub fn device(&self) -> &HalDevice {
        &self.device
    }

    pub fn arbitrator(&self) -> &Arc<GlobalMemoryArbitrator> {
        &self.arbitrator
    }

    pub fn radix(&self) -> &Arc<RadixPrefixCache> {
        &self.radix
    }

    pub fn granule_pool(&self) -> &Arc<Mutex<GranulePool>> {
        &self.granule_pool
    }

    pub fn pressure_controller(&self) -> &Arc<Mutex<MemoryPressureYieldController>> {
        &self.pressure_controller
    }

    /// Returns cumulative memory pressure yield/recovery metrics from the pool controller.
    #[must_use]
    pub fn memory_pressure_yield_stats(&self) -> Option<MemoryPressureYieldStats> {
        self.pressure_controller.lock().ok().map(|c| c.stats())
    }

    /// Returns a handle to the managed [`ExpertCachePool`] for `model_id`, if attached.
    #[must_use]
    pub fn expert_cache(&self, model_id: &str) -> Option<Arc<Mutex<ExpertCachePool>>> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        guard.get(&resolved)?.expert_cache.as_ref().map(Arc::clone)
    }

    /// Computes unified expert cache metrics for `model_id`, reconciling `ManagedModelEntry.expert_cache`
    /// with live `CausalLmModel` (`NvmeExpertPager` / `MetalCausalGraph`) statistics.
    #[must_use]
    pub fn model_expert_cache_metrics(&self, model_id: &str) -> Option<ModelExpertCacheMetrics> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        let entry = guard.get(&resolved)?;
        Self::entry_expert_cache_metrics(entry)
    }

    fn entry_expert_cache_metrics(entry: &ManagedModelEntry) -> Option<ModelExpertCacheMetrics> {
        PoolPressureState::entry_expert_cache_metrics(entry)
    }

    fn sync_state_pool_telemetry(&self) {
        self.pressure.sync_state_pool_telemetry();
    }

    /// Synchronizes all loaded models' `ManagedModelEntry.expert_cache` and `NvmeExpertPager`
    /// hit ratios and state-pool block counts to [`global_telemetry`].
    pub fn sync_expert_cache_telemetry(&self) {
        self.pressure.sync_expert_cache_telemetry();
    }

    /// Returns the live count of sequences actively decoding across all loaded causal models.
    #[must_use]
    pub fn total_active_decode_seqs(&self) -> usize {
        let Ok(guard) = self.models.read() else {
            return 0;
        };
        guard
            .values()
            .filter_map(|entry| match &entry.engine {
                Some(LoadedEngine::Causal(causal)) => Some(causal.active_decode_seqs()),
                _ => None,
            })
            .sum()
    }

    /// Attaches an external `ExpertCachePool` for a loaded model so OS memory pressure
    /// triggers coordinated KV + MoE expert shedding at safe step boundaries.
    pub fn register_expert_cache(&self, model_id: &str, pool: Arc<Mutex<ExpertCachePool>>) {
        if let Ok(resolved) = self.resolve_model_key(model_id)
            && let Ok(mut guard) = self.models.write()
            && let Some(entry) = guard.get_mut(&resolved)
        {
            entry.expert_cache = Some(pool);
        }
    }

    /// Attaches a 3-tier [`TieredExpertPool`] for `model_id` so OS memory pressure pauses
    /// its lookahead prefetcher and drops Tier-2 RAM [`AlignedIoBuffer`] allocations physically.
    pub fn register_tiered_expert_pool(&self, model_id: &str, pool: Arc<Mutex<TieredExpertPool>>) {
        if let Ok(resolved) = self.resolve_model_key(model_id)
            && let Ok(mut guard) = self.models.write()
            && let Some(entry) = guard.get_mut(&resolved)
        {
            entry.tiered_expert_pool = Some(pool);
        }
    }

    /// Returns a handle to the managed [`TieredExpertPool`] for `model_id`, if attached.
    #[must_use]
    pub fn tiered_expert_pool(&self, model_id: &str) -> Option<Arc<Mutex<TieredExpertPool>>> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        guard.get(&resolved)?.tiered_expert_pool.as_ref().map(Arc::clone)
    }

    /// Gate flag for gateway / background batch & embedding admission under Tier-1 yield.
    #[must_use]
    pub fn is_background_work_paused(&self) -> bool {
        self.pressure.background_work_paused.load(Ordering::Acquire)
    }

    /// Gate flag indicating speculative `ReadAhead` prefetching is suppressed under pressure.
    #[must_use]
    pub fn is_read_ahead_paused(&self) -> bool {
        self.pressure.read_ahead_paused.load(Ordering::Acquire)
    }

    /// Returns the most recent OS memory + Metal/DXGI GPU budget snapshot captured on live poll.
    #[must_use]
    pub fn last_memory_budget_snapshot(&self) -> Option<OsMemoryBudgetSnapshot> {
        self.pressure
            .last_budget_snapshot
            .lock()
            .ok()
            .and_then(|g| g.clone())
    }

    /// Lightweight non-blocking hook intended for decode safe step boundaries.
    ///
    /// Samples live OS memory + GPU working-set pressure every 16 steps without allocating
    /// or blocking hot decode threads on contended mutexes.
    pub fn poll_step_boundary_yield(&self, step_idx: u64) -> YieldDecision {
        self.pressure.poll_step_boundary_yield(step_idx)
    }

    /// Polls live OS memory + Metal/DXGI GPU budget pressure and executes coordinated
    /// 3-tier yield / hysteresis recovery across Radix, Tier-2 RAM experts, and background gates.
    pub fn poll_memory_pressure_and_yield(&self) -> YieldDecision {
        let Some(budget) = self.pressure.poll_live_budget(false) else {
            return YieldDecision::Hold;
        };
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        self.pressure
            .evaluate_snapshot_core(&budget.pressure, Some(&budget), now_ms, false)
            .decision
    }

    /// Evaluates a deterministic OS memory pressure snapshot (for step-boundary hooks & tests)
    /// and invokes coordinated shedding/recovery.
    pub fn evaluate_memory_pressure_snapshot(
        &self,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
    ) -> YieldDecision {
        self.evaluate_memory_pressure_snapshot_with_outcome(snapshot, now_ms)
            .decision
    }

    /// Evaluates a deterministic OS memory pressure snapshot and returns physical vs logical
    /// reclaimed byte counts across Radix prefix cache, `TieredExpertPool`, and `ExpertCachePool`.
    pub fn evaluate_memory_pressure_snapshot_with_outcome(
        &self,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
    ) -> MemoryPressureYieldOutcome {
        self.pressure.evaluate_snapshot_core(snapshot, None, now_ms, false)
    }

    /// Evaluates a combined OS memory + GPU working-set budget snapshot and returns physical vs
    /// logical reclaimed byte counts alongside Tier-1 gate states.
    pub fn evaluate_memory_budget_snapshot_with_outcome(
        &self,
        budget: &OsMemoryBudgetSnapshot,
        now_ms: u64,
    ) -> MemoryPressureYieldOutcome {
        self.pressure
            .evaluate_snapshot_core(&budget.pressure, Some(budget), now_ms, false)
    }

    /// Loads or replaces a single model in the pool.
    ///
    /// Preserves any existing live `Ready` entry if the replacement fails to load.
    pub fn load_model(&self, spec: ModelSpec, prism_override: Option<&Path>) -> ReconcileModelState {
        if spec.residency == ResidencyMode::OnDemand {
            let mut models = self.models.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            if !models.get(&spec.id).is_some_and(|entry| entry.engine.is_some()) {
                let entry = ManagedModelEntry {
                    wake: Arc::new(Mutex::new(())),
                    prism_override: prism_override.map(Path::to_owned),
                    idle_since: Mutex::new(None),
                    spec: spec.clone(),
                    runtime_status: EngineRuntimeStatus::Sleeping,
                    placement_tier: PlacementTier::Fused,
                    est_tpot_ms: 0.0,
                    message: "registered for on-demand loading".to_owned(),
                    artifact_meta: None,
                    placement_decision: None,
                    weight_fingerprint: None,
                    last_reload_error: None,
                    engine: None,
                    expert_cache: None,
                    tiered_expert_pool: None,
                    _vram_lease: None,
                    _ram_lease: None,
                };
                let state = self.state_from_entry(&spec.id, &entry);
                models.insert(spec.id, entry);
                return state;
            }
        }
        // Validate a replacement before retiring a working model.
        let (state, loaded) = self.load_model_with_outcome(spec.clone(), prism_override);
        if loaded && spec.residency == ResidencyMode::OnDemand {
            return self.set_residency(&spec.id, ResidencyMode::OnDemand)
                .unwrap_or_else(|err| ReconcileModelState {
                    message: err.to_string(), runtime_status: EngineRuntimeStatus::Failed, ..state
                });
        }
        state
    }

    fn load_model_with_outcome(
        &self,
        spec: ModelSpec,
        prism_override: Option<&Path>,
    ) -> (ReconcileModelState, bool) {
        let _ = self.poll_memory_pressure_and_yield();
        let model_id = spec.id.clone();
        match self.build_entry(&spec, prism_override) {
            Ok(entry) => {
                let state = self.state_from_entry(&model_id, &entry);
                let mut guard = self.models.write().unwrap_or_else(std::sync::PoisonError::into_inner);
                let old = guard.insert(model_id, entry);
                self.sync_expert_budget(&guard);
                drop(guard);
                drop(old);
                self.sync_expert_cache_telemetry();
                (state, true)
            }
            Err(err) => {
                let err_msg = err.to_string();
                if let Ok(mut guard) = self.models.write() {
                    if let Some(existing) = guard.get_mut(&model_id)
                        && existing.runtime_status == EngineRuntimeStatus::Ready
                        && existing.engine.is_some()
                    {
                        existing.last_reload_error = Some(err_msg.clone());
                        let mut preserved_state = self.state_from_entry(&model_id, existing);
                        preserved_state.message =
                            format!("hot-reload failed ({err_msg}); kept active Ready model");
                        return (preserved_state, false);
                    }
                    let failed_entry = ManagedModelEntry {
                        wake: Arc::new(Mutex::new(())),
                        prism_override: None,
                        idle_since: Mutex::new(None),
                        spec: spec.clone(),
                        runtime_status: EngineRuntimeStatus::Failed,
                        placement_tier: PlacementTier::Fused,
                        est_tpot_ms: 0.0,
                        message: err_msg.clone(),
                        artifact_meta: None,
                        placement_decision: None,
                        weight_fingerprint: None,
                        last_reload_error: Some(err_msg.clone()),
                        engine: None,
                        expert_cache: None,
                        tiered_expert_pool: None,
                        _vram_lease: None,
                        _ram_lease: None,
                    };
                    let state = self.state_from_entry(&model_id, &failed_entry);
                    guard.insert(model_id, failed_entry);
                    return (state, false);
                }
                (
                    ReconcileModelState {
                        model_id,
                        runtime_status: EngineRuntimeStatus::Failed,
                        placement_tier: PlacementTier::Fused,
                        est_tpot_ms: 0.0,
                        state_pool_usage_ratio: self.radix.usage_ratio(),
                        message: err_msg,
                    },
                    false,
                )
            }
        }
    }

    fn build_entry(&self, spec: &ModelSpec, prism_override: Option<&Path>) -> Result<ManagedModelEntry, InferError> {
        let path = Path::new(&spec.path);
        let (model_dir, prism_path) = if let Some(pp) = prism_override {
            (path, Some(pp))
        } else if spec.path.ends_with(".prism") {
            (path.parent().unwrap_or(path), Some(path))
        } else {
            (path, None)
        };

        let mut entry = self.try_load_entry(spec, model_dir, prism_path)?;
        entry.prism_override = prism_override.map(Path::to_owned);
        Ok(entry)
    }

    // Rebuild from live leases so a pressure shrink cannot release another model's slots.
    fn sync_expert_budget(&self, models: &BTreeMap<String, ManagedModelEntry>) {
        let bytes = models
            .values()
            .filter(|e| {
                e.expert_cache.is_some()
                    || matches!(&e.engine, Some(LoadedEngine::Causal(c)) if c.has_nvme_paged_experts())
            })
            .filter_map(|e| {
                e._ram_lease.as_ref().map(MemoryLeaseGuard::bytes).or_else(|| {
                    match &e.engine {
                        Some(LoadedEngine::Causal(c)) => {
                            c.nvme_expert_ram_budget_bytes().map(|b| b as u64)
                        }
                        _ => None,
                    }
                })
            })
            .fold(0u64, |n, b| n.saturating_add(b));
        let mut gp = self.granule_pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = gp.moe_granules();
        gp.release_granules(GranuleKind::MoeExpertSlot, old);
        let slots = gp.granules_for_bytes_ceil(bytes).min(gp.free_granules());
        if let Err(err) = gp.acquire_granules(GranuleKind::MoeExpertSlot, slots) {
            tracing::error!(%err, "failed to reconcile expert budget");
        }
    }

    fn sleep(entry: &mut ManagedModelEntry) {
        entry.engine = None;
        entry.expert_cache = None;
        entry.tiered_expert_pool = None;
        entry._vram_lease = None;
        entry._ram_lease = None;
        entry.runtime_status = EngineRuntimeStatus::Sleeping;
        entry.message = "put to sleep (weights released)".to_owned();
    }

    /// Begin counting only after the last borrower releases the model, never at request start.
    pub fn unload_idle_at(&self, now: Instant) {
        let mut models = self.models.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut changed = false;
        for entry in models.values_mut() {
            let Some(seconds) = entry.spec.idle_unload_secs else { continue };
            if entry.spec.residency != ResidencyMode::OnDemand { continue; }
            let busy = match &entry.engine {
                Some(LoadedEngine::Causal(m)) => Arc::strong_count(m) > 1,
                Some(LoadedEngine::Encoder(m)) => Arc::strong_count(m) > 1,
                None => continue,
            };
            let since = entry.idle_since.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
            if busy {
                *since = None;
            } else if now.saturating_duration_since(*since.get_or_insert(now)) >= Duration::from_secs(seconds) {
                Self::sleep(entry);
                changed = true;
            }
        }
        if changed { self.sync_expert_budget(&models); }
    }

    fn reconcile_single_target(&self, target: ReconcileModelTarget) -> ReconcileModelState {
        let mut spec = target.spec;
        if spec.id.trim().is_empty() {
            spec.id = target.model_id.clone();
        }
        let already_ready = self.models.read().ok().and_then(|g| {
            g.get(&spec.id).and_then(|e| {
                let expected_status = match spec.residency {
                    ResidencyMode::Always => EngineRuntimeStatus::Ready,
                    ResidencyMode::OnDemand => EngineRuntimeStatus::Sleeping,
                };
                if e.spec == spec
                    && (e.runtime_status == expected_status
                        || e.runtime_status == EngineRuntimeStatus::Ready)
                {
                    Some(self.state_from_entry(&spec.id, e))
                } else {
                    None
                }
            })
        });
        if let Some(st) = already_ready {
            return st;
        }
        self.load_model(spec, None)
    }

    /// Upserts/loads a single model without unloading any other existing models in the pool.
    ///
    /// Reuses the same `OnDemand` -> sleep / already-ready / hot-reload preservation semantics
    /// as [`Self::reconcile`].
    pub fn upsert_model(&self, target: ReconcileModelTarget) -> ReconcileModelState {
        self.reconcile_single_target(target)
    }

    /// Removes a single model from the pool, releasing its weights and memory leases on drop.
    pub fn unload_model(&self, model_id: &str) -> Result<ReconcileModelState, InferError> {
        let resolved = self.resolve_model_key(model_id)?;
        let removed = {
            let mut guard = self
                .models
                .write()
                .map_err(|_| InferError::InvalidRequest("model pool lock poisoned".to_owned()))?;
            let entry = guard.remove(&resolved)
                .ok_or_else(|| InferError::ModelNotFound(model_id.to_owned()))?;
            self.sync_expert_budget(&guard);
            entry
        };
        let mut state = self.state_from_entry(&resolved, &removed);
        state.runtime_status = EngineRuntimeStatus::Sleeping;
        state.message = "unloaded from model pool".to_owned();
        global_telemetry().remove_model_expert_cache_hit_ratio(&resolved);
        self.sync_state_pool_telemetry();
        drop(removed);
        Ok(state)
    }

    /// Reconciles the pool to match the exact set of desired targets (`POST /admin/v1/models/reconcile`).
    /// If hot-reloading an existing `Ready` model fails, the existing `Ready` entry is preserved.
    pub fn reconcile(&self, targets: Vec<ReconcileModelTarget>) -> Vec<ReconcileModelState> {
        let desired_ids: std::collections::HashSet<String> =
            targets.iter().map(|t| t.model_id.clone()).collect();

        let mut removed_ids = Vec::new();
        if let Ok(mut guard) = self.models.write() {
            for id in guard.keys() {
                if !desired_ids.contains(id) {
                    removed_ids.push(id.clone());
                }
            }
            guard.retain(|id, _| desired_ids.contains(id));
            self.sync_expert_budget(&guard);
        }
        for id in removed_ids {
            global_telemetry().remove_model_expert_cache_hit_ratio(&id);
        }

        let mut results = Vec::with_capacity(targets.len());
        for target in targets {
            results.push(self.reconcile_single_target(target));
        }
        results
    }

    /// Switches residency mode (`Always` vs `OnDemand`); sleeping releases weights and memory leases.
    pub fn set_residency(
        &self,
        model_id: &str,
        residency: ResidencyMode,
    ) -> Result<ReconcileModelState, InferError> {
        let mut guard = self
            .models
            .write()
            .map_err(|_| InferError::InvalidRequest("model pool lock poisoned".to_owned()))?;
        let entry = guard
            .get_mut(model_id)
            .ok_or_else(|| InferError::ModelNotFound(model_id.to_owned()))?;
        if residency == ResidencyMode::Always && entry.engine.is_none() {
            let mut spec = entry.spec.clone();
            spec.residency = residency;
            let artifact = entry.prism_override.clone();
            drop(guard);
            return Ok(self.load_model(spec, artifact.as_deref()));
        }
        entry.spec.residency = residency;
        if residency == ResidencyMode::OnDemand {
            Self::sleep(entry);
        }
        let state = self.state_from_entry(model_id, entry);
        self.sync_expert_budget(&guard);
        Ok(state)
    }

    pub fn list_states(&self) -> Vec<ReconcileModelState> {
        self.sync_expert_cache_telemetry();
        let Ok(guard) = self.models.read() else {
            return Vec::new();
        };
        guard
            .iter()
            .map(|(id, e)| self.state_from_entry(id, e))
            .collect()
    }

    /// Returns specs for all currently registered models in deterministic order (sorted by `id`).
    pub fn list_specs(&self) -> Vec<ModelSpec> {
        let Ok(guard) = self.models.read() else {
            return Vec::new();
        };
        let mut specs: Vec<ModelSpec> = guard.values().map(|e| e.spec.clone()).collect();
        specs.sort_by(|a, b| a.id.cmp(&b.id));
        specs
    }

    pub fn placement_decision(&self, model_id: &str) -> Option<PlacementDecision> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        let entry = guard.get(&resolved)?;
        match &entry.engine {
            Some(LoadedEngine::Causal(causal)) => Some(causal.effective_placement_decision()),
            _ => entry.placement_decision.clone(),
        }
    }

    pub fn weight_fingerprint(&self, model_id: &str) -> Option<String> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        let entry = guard.get(&resolved)?;
        match &entry.engine {
            Some(LoadedEngine::Causal(causal)) => Some(causal.weight_fingerprint().to_owned()),
            _ => entry.weight_fingerprint.clone(),
        }
    }

    pub fn last_reload_error(&self, model_id: &str) -> Option<String> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        guard.get(&resolved).and_then(|e| e.last_reload_error.clone())
    }

    fn state_from_entry(&self, model_id: &str, entry: &ManagedModelEntry) -> ReconcileModelState {
        let (placement_tier, est_tpot_ms, message) = match &entry.engine {
            Some(LoadedEngine::Causal(causal)) => {
                let live = causal.effective_placement_decision();
                (live.tier, live.est_tpot_ms, live.reason)
            }
            _ => (entry.placement_tier, entry.est_tpot_ms, entry.message.clone()),
        };
        ReconcileModelState {
            model_id: model_id.to_owned(),
            runtime_status: entry.runtime_status,
            placement_tier,
            est_tpot_ms,
            state_pool_usage_ratio: self.radix.usage_ratio(),
            message,
        }
    }

    pub fn get_causal(&self, model_id: &str) -> Result<Arc<CausalLmModel>, InferError> {
        match self.get_any_engine(model_id)? {
            LoadedEngine::Causal(m) => Ok(m),
            LoadedEngine::Encoder(_) => Err(InferError::InvalidRequest(format!(
                "model '{model_id}' is an encoder model, not a chat/causal LM"
            ))),
        }
    }

    pub fn get_encoder(&self, model_id: &str) -> Result<Arc<BertEncoderModel>, InferError> {
        match self.get_any_engine(model_id)? {
            LoadedEngine::Encoder(m) => Ok(m),
            LoadedEngine::Causal(_) => Err(InferError::InvalidRequest(format!(
                "model '{model_id}' is a causal LM, not an encoder model"
            ))),
        }
    }

    pub fn model_spec(&self, model_id: &str) -> Option<ModelSpec> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        guard.get(&resolved).map(|e| e.spec.clone())
    }

    pub fn artifact_metadata(&self, model_id: &str) -> Option<PrismArtifactMetaJson> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        guard.get(&resolved).and_then(|e| e.artifact_meta.clone())
    }

    pub fn compiled_exec_plan(&self, model_id: &str, batch_size: usize) -> Option<ExecPlan> {
        let resolved = self.resolve_model_key(model_id).ok()?;
        let guard = self.models.read().ok()?;
        match &guard.get(&resolved)?.engine {
            Some(LoadedEngine::Causal(m)) => Some(m.compile_exec_plan(batch_size)),
            _ => None,
        }
    }

    pub fn embed_text(&self, model_id: &str, text: &str) -> Result<(Vec<f32>, usize), InferError> {
        self.embed_text_with_policy(model_id, text, false)
    }

    pub fn embed_text_with_policy(
        &self,
        model_id: &str,
        text: &str,
        no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        match self.get_any_engine(model_id)? {
            LoadedEngine::Encoder(m) => m.embed(&self.device, text, None),
            LoadedEngine::Causal(m) => m.embed_last_token_with_policy(text, no_disk_cache),
        }
    }

    pub fn embed_batch(
        &self,
        model_id: &str,
        texts: &[String],
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        self.embed_batch_with_policy(model_id, texts, false)
    }

    pub fn embed_batch_with_policy(
        &self,
        model_id: &str,
        texts: &[String],
        no_disk_cache: bool,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        match self.get_any_engine(model_id)? {
            LoadedEngine::Encoder(m) => {
                m.embed_batch_with_policy(&self.device, texts, None, no_disk_cache)
            }
            LoadedEngine::Causal(m) => m.embed_batch_last_hidden_with_policy(texts, no_disk_cache),
        }
    }

    pub fn rerank_document(
        &self,
        model_id: &str,
        query: &str,
        document: &str,
    ) -> Result<f32, InferError> {
        Ok(self
            .rerank_document_with_policy(model_id, query, document, false)?
            .0)
    }

    pub fn rerank_document_with_policy(
        &self,
        model_id: &str,
        query: &str,
        document: &str,
        no_disk_cache: bool,
    ) -> Result<(f32, usize), InferError> {
        match self.get_any_engine(model_id)? {
            LoadedEngine::Encoder(m) => m.rerank_score(&self.device, query, document),
            LoadedEngine::Causal(m) => m.rerank_yes_no_with_policy(query, document, no_disk_cache),
        }
    }

    pub fn rerank_documents_batch(
        &self,
        model_id: &str,
        query: &str,
        documents: &[String],
    ) -> Result<Vec<f32>, InferError> {
        Ok(self
            .rerank_documents_batch_with_policy(model_id, query, documents, false)?
            .0)
    }

    pub fn rerank_documents_batch_with_policy(
        &self,
        model_id: &str,
        query: &str,
        documents: &[String],
        no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        match self.get_any_engine(model_id)? {
            LoadedEngine::Encoder(m) => {
                m.rerank_batch_with_policy(&self.device, query, documents, no_disk_cache)
            }
            LoadedEngine::Causal(m) => {
                m.rerank_batch_yes_no_with_policy(query, documents, no_disk_cache)
            }
        }
    }

    fn get_any_engine(&self, model_id: &str) -> Result<LoadedEngine, InferError> {
        let resolved = self.resolve_model_key(model_id)?;
        let lookup = || {
            let guard = self.models.read()
                .map_err(|_| InferError::InvalidRequest("pool lock poisoned".to_owned()))?;
            let entry = guard.get(&resolved)
                .ok_or_else(|| InferError::ModelNotFound(model_id.to_owned()))?;
            if let Some(engine) = &entry.engine {
                *entry.idle_since.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                return Ok(Ok(engine.clone()));
            }
            if entry.runtime_status != EngineRuntimeStatus::Sleeping {
                return Err(InferError::InvalidRequest(format!("model '{model_id}' is not ready: {}", entry.message)));
            }
            Ok(Err((Arc::clone(&entry.wake), entry.spec.clone(), entry.prism_override.clone())))
        };
        let gate = match lookup()? {
            Ok(engine) => return Ok(engine),
            Err((gate, _, _)) => gate,
        };
        let _loading = gate.lock()
            .map_err(|_| InferError::InvalidRequest("wake lock poisoned".to_owned()))?;
        let (current, spec, artifact) = match lookup()? {
            Ok(engine) => return Ok(engine),
            Err(cold) => cold,
        };
        if !Arc::ptr_eq(&gate, &current) {
            return Err(InferError::Cancelled);
        }
        let result = self.build_entry(&spec, artifact.as_deref());
        let mut guard = self.models.write()
            .map_err(|_| InferError::InvalidRequest("pool lock poisoned".to_owned()))?;
        let entry = guard.get_mut(&resolved)
            .ok_or_else(|| InferError::ModelNotFound(model_id.to_owned()))?;
        // An admin may have replaced or removed the model during I/O.
        if !Arc::ptr_eq(&gate, &entry.wake) {
            return Err(InferError::Cancelled);
        }
        match result {
            Ok(ready) => *entry = ready,
            Err(err) => {
                entry.runtime_status = EngineRuntimeStatus::Failed;
                entry.message = err.to_string();
                entry.last_reload_error = Some(entry.message.clone());
                return Err(err);
            }
        }
        let engine = entry.engine.clone().ok_or(InferError::ModelNotFound(resolved))?;
        self.sync_expert_budget(&guard);
        Ok(engine)
    }

    fn resolve_model_key(&self, requested: &str) -> Result<String, InferError> {
        let guard = self
            .models
            .read()
            .map_err(|_| InferError::InvalidRequest("pool lock poisoned".to_owned()))?;
        if guard.contains_key(requested) {
            return Ok(requested.to_owned());
        }
        for (id, entry) in guard.iter() {
            if entry.spec.aliases.iter().any(|a| a == requested) {
                return Ok(id.clone());
            }
        }
        Err(InferError::ModelNotFound(requested.to_owned()))
    }

    /// Resolves the active [`PlacementDecision`] for `(spec, arch)` honoring [`RunMode`].
    ///
    /// In [`RunMode::OfflineBatch`], sequential layer-major scan (`zero random paging`) is permitted
    /// even over `HddRotational` or `NetworkShare` storage tiers instead of fusing on `OfflineBatchRequired`.
    pub fn resolve_placement_decision(
        &self,
        spec: &ModelSpec,
        arch: &ModelArchConfig,
        storage_tier_override: Option<StorageTierKind>,
    ) -> Result<PlacementDecision, InferError> {
        crate::placement::solver::validate_spec_quantization(spec)?;
        let mut decision = solve_placement_with_env(
            self.device.info(),
            &self.hardware,
            spec,
            arch,
            PlacementOptions {
                allow_degraded_offload: self.run_mode == RunMode::OfflineBatch,
                platform_override: None,
            },
            PlacementSolverEnv {
                host_memory: self.arbitrator.host_memory(),
                arbitrator_avail_pinned_bytes: Some(self.arbitrator.available_pinned_bytes()),
                storage_tier: storage_tier_override,
            },
        );

        if self.run_mode == RunMode::OfflineBatch {
            let can_offline_seq = decision.storage_guardrail
                == StorageGuardrailStatus::RejectedOfflineBatchRequired
                || (decision.tier == PlacementTier::Fused && arch.is_moe());
            if decision.tier == PlacementTier::Fused && can_offline_seq {
                let layers = arch.num_hidden_layers.max(1);
                let total_experts = layers.saturating_mul(arch.num_experts.max(1));
                let active_per_layer = arch.num_experts_per_tok.max(1).min(arch.num_experts.max(1));
                let est_expert_bytes =
                    (decision.estimated_weight_bytes / total_experts.max(1) as u64).max(1);
                decision.tier = PlacementTier::DegradedNvme;
                decision.prefetch_depth = 0;
                decision.cold_expert_prefill_policy = ColdExpertExecutionMode::GpuBatchDma;
                decision.cold_expert_decode_policy = ColdExpertExecutionMode::GpuBatchDma;
                decision.sync_mmap_forbidden = true;
                decision.residency = LayerResidencyBreakdown {
                    gpu_resident_bytes: decision
                        .estimated_weight_bytes
                        .min(decision.usable_vram_bytes),
                    nvme_expert_bytes: decision
                        .estimated_weight_bytes
                        .saturating_sub(decision.usable_vram_bytes),
                    nvme_expert_layers: layers,
                    ..LayerResidencyBreakdown::default()
                };
                if decision.expert_prefetch_plan.is_none() && arch.is_moe() {
                    decision.expert_prefetch_plan = Some(ExpertPrefetchPlan {
                        strategy: NvmeIoStrategy::AsyncLruPrefetch,
                        sync_mmap_rejected: true,
                        staging_slots: self.hardware.nvme_expert_staging_slots.max(2),
                        prefetch_queue_depth: 0,
                        bytes_per_expert: est_expert_bytes,
                        total_routed_experts: total_experts,
                        lru_cache_capacity_experts: 0,
                        lru_cache_budget_bytes: 0,
                        prefetch_staging_bytes: 0,
                        active_experts_per_layer: active_per_layer,
                        lookahead_layers: 1,
                        estimated_nvme_miss_bytes_per_tok: 0,
                    });
                }
                decision.reason = format!(
                    "offline-batch sequential layer-major scan enabled over {} (zero random paging)",
                    decision.storage_tier.as_str()
                );
            } else if decision.tier == PlacementTier::DegradedNvme {
                decision.prefetch_depth = 0;
                decision.cold_expert_prefill_policy = ColdExpertExecutionMode::GpuBatchDma;
                decision.cold_expert_decode_policy = ColdExpertExecutionMode::GpuBatchDma;
                if let Some(plan) = decision.expert_prefetch_plan.as_mut() {
                    plan.prefetch_queue_depth = 0;
                }
                if !decision.reason.contains("offline-batch") {
                    decision
                        .reason
                        .push_str(" [offline-batch sequential layer-major scan, zero random paging]");
                }
            }
        }

        if decision.tier == PlacementTier::Fused {
            return Err(InferError::PlacementFused(format!(
                "{} (est_tpot_ms={:.1} > hard_fuse={})",
                decision.reason, decision.est_tpot_ms, spec.hard_fuse_tpot_ms
            )));
        }
        CausalLmModel::reconcile_frontier_arch_placement(arch, spec, &mut decision);
        Ok(decision)
    }

    fn try_load_entry(
        &self,
        spec: &ModelSpec,
        model_dir: &Path,
        prism_path: Option<&Path>,
    ) -> Result<ManagedModelEntry, InferError> {
        CausalLmModel::parse_draft_limit(&spec.mtp_steps)?;
        let arch = ModelArchConfig::from_model_dir(model_dir)?;
        let decision = self.resolve_placement_decision(spec, &arch, None)?;

        let mut auto_prism_buf: Option<PathBuf> = None;
        let mut artifact_meta: Option<PrismArtifactMetaJson> = None;
        if let Some(pp) = prism_path {
            if let Ok(reader) = PrismReader::open(pp) {
                artifact_meta = Some(reader.metadata().clone());
            }
        } else if arch.family != ModelFamily::BertEncoder
            && !crate::loader::gguf::is_gguf_checkpoint_path(model_dir)
            && model_dir.is_dir()
            && !matches!(
                decision.resolved_quantization,
                QuantizationMode::Float | QuantizationMode::GgufNative
            )
            && self.should_use_prism_cache()
        {
            let cache_dir = Path::new(self.hardware.prism_cache_dir.trim());
            match ensure_or_pack_prism_cache(
                &self.device,
                model_dir,
                cache_dir,
                self.hardware.prism_max_disk_gb,
                decision.resolved_quantization,
            ) {
                Ok((packed_path, meta)) => {
                    let max_bytes = self
                        .hardware
                        .prism_max_disk_gb
                        .saturating_mul(BYTES_PER_GIB);
                    if max_bytes > 0 {
                        let _ = evict_prism_cache_lru(cache_dir, max_bytes);
                    }
                    artifact_meta = Some(meta);
                    auto_prism_buf = Some(packed_path);
                }
                Err(err) => {
                    tracing::warn!(
                        model_id = %spec.id,
                        cache_dir = %cache_dir.display(),
                        error = %err,
                        "automatic .prism cache pack skipped; falling back to direct checkpoint load"
                    );
                }
            }
        }
        let effective_prism = prism_path.or(auto_prism_buf.as_deref());

        let (engine, actual_decision, weight_fingerprint) = match arch.family {
            ModelFamily::BertEncoder => {
                let enc = Arc::new(BertEncoderModel::load(
                    &self.device,
                    model_dir,
                    arch,
                    spec.quantization,
                )?);
                (LoadedEngine::Encoder(enc), decision, None)
            }
            ModelFamily::Qwen3 | ModelFamily::Qwen2 | ModelFamily::Llama | ModelFamily::Gemma => {
                if decision.pinned_moe_budget_bytes > 0 {
                    self.device
                        .set_moe_pinned_budget_bytes(decision.pinned_moe_budget_bytes);
                }
                let req_ctx = (spec.max_context_len > 0).then_some(spec.max_context_len as usize);
                let causal = Arc::new(CausalLmModel::load_with_placement(
                    &self.device,
                    model_dir,
                    effective_prism,
                    arch,
                    spec,
                    decision,
                    req_ctx,
                )?);
                let weak_pressure = Arc::downgrade(&self.pressure);
                causal.set_step_boundary_yield_hook(Arc::new(move |step_idx| {
                    if let Some(pressure) = weak_pressure.upgrade() {
                        let _ = pressure.poll_step_boundary_yield(step_idx);
                    }
                }));
                let live_decision = causal.effective_placement_decision();
                let fp = causal.weight_fingerprint().to_owned();
                (LoadedEngine::Causal(causal), live_decision, Some(fp))
            }
        };

        let topo = self.device.topology_info();
        let vram_lease = if actual_decision.residency.gpu_resident_bytes > 0 {
            Some(self.arbitrator.try_acquire_lease(
                topo.memory_domain,
                actual_decision.residency.gpu_resident_bytes,
                format!("model:{}:resident", spec.id),
            )?)
        } else {
            None
        };
        let ram_lease = if actual_decision.residency.pinned_ram_bytes > 0 {
            if actual_decision.active_execution_backend == prism_protocol::AccelBackend::Cpu {
                // CPU/Rust fallback keeps weights in standard pageable host RAM rather than
                // OS DMA-pinned memory, so lease against HostRam without tripping the 8 GiB
                // Windows DMA pinned ceiling.
                Some(self.arbitrator.try_acquire_lease(
                    prism_hal::MemoryDomain::HostRam(topo.numa_node),
                    actual_decision.residency.pinned_ram_bytes,
                    format!("model:{}:host_ram", spec.id),
                )?)
            } else {
                let pinned_req = if actual_decision.pinned_moe_budget_bytes > 0 {
                    actual_decision
                        .residency
                        .pinned_ram_bytes
                        .min(actual_decision.pinned_moe_budget_bytes)
                } else {
                    actual_decision.residency.pinned_ram_bytes
                };
                Some(self.arbitrator.try_acquire_pinned_host_lease(
                    topo.numa_node,
                    pinned_req,
                    format!("model:{}:moe_pinned", spec.id),
                )?)
            }
        } else {
            None
        };

        let expert_cache = if let Some(plan) = &actual_decision.expert_prefetch_plan {
            let cap = plan.lru_cache_capacity_experts.max(1);
            Some(Arc::new(Mutex::new(ExpertCachePool::with_expert_bytes(
                cap,
                plan.bytes_per_expert.max(1),
            ))))
        } else if actual_decision.vram_hot_expert_slots_per_layer > 0 {
            Some(Arc::new(Mutex::new(ExpertCachePool::new(
                actual_decision.vram_hot_expert_slots_per_layer,
            ))))
        } else {
            None
        };
        Ok(ManagedModelEntry {
            wake: Arc::new(Mutex::new(())),
            prism_override: None,
            idle_since: Mutex::new(None),
            spec: spec.clone(),
            runtime_status: EngineRuntimeStatus::Ready,
            placement_tier: actual_decision.tier,
            est_tpot_ms: actual_decision.est_tpot_ms,
            message: actual_decision.reason.clone(),
            artifact_meta,
            placement_decision: Some(actual_decision),
            weight_fingerprint,
            last_reload_error: None,
            engine: Some(engine),
            expert_cache,
            tiered_expert_pool: None,
            _vram_lease: vram_lease,
            _ram_lease: ram_lease,
        })
    }

    fn should_use_prism_cache(&self) -> bool {
        let raw = self.hardware.prism_cache_dir.trim();
        if raw.is_empty() || self.hardware.prism_max_disk_gb == 0 {
            return false;
        }
        if raw == "/var/cache/prism-infer/prism" {
            return Path::new(raw).is_dir();
        }
        true
    }
}

#[cfg(test)]
mod tests;
