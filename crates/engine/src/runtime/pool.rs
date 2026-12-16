//! L3/L4 Multi-model pool manager aligned with `POST /admin/v1/models/reconcile`
//! and `POST /admin/v1/models/{id}/residency`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use prism_hal::{HalDevice, OsMemoryPressureSnapshot, StorageTierKind};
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
use crate::scheduler::expert_cache::ExpertCachePool;
use crate::scheduler::radix::RadixPrefixCache;
use crate::scheduler::telemetry::global_telemetry;
use crate::runtime::causal_lm::CausalLmModel;
use crate::runtime::encoder::BertEncoderModel;
use crate::runtime::exec_plan::ExecPlan;

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
const BYTES_PER_MIB: u64 = 1024 * 1024;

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
    _vram_lease: Option<MemoryLeaseGuard>,
    _ram_lease: Option<MemoryLeaseGuard>,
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
    models: RwLock<BTreeMap<String, ManagedModelEntry>>,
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
        let moe_configured_bytes = hardware.effective_moe_pinned_gb().saturating_mul(BYTES_PER_GIB);
        let unified_budget_bytes = actual_kv_bytes.saturating_add(moe_configured_bytes);
        let mut gp = GranulePool::from_budget_bytes(unified_budget_bytes, 64 * BYTES_PER_MIB);
        let init_kv_granules = gp.granules_for_bytes_ceil(actual_kv_bytes).min(gp.free_granules());
        let _ = gp.acquire_granules(GranuleKind::KvSlab, init_kv_granules);
        let granule_pool = Arc::new(Mutex::new(gp));
        let pressure_ctrl = MemoryPressureYieldController::with_monitor(
            unified_budget_bytes,
            MemoryPressureYieldConfig::default(),
        )
        .unwrap_or_else(|_| {
            MemoryPressureYieldController::new(
                unified_budget_bytes,
                MemoryPressureYieldConfig::default(),
            )
        });
        let pressure_controller = Arc::new(Mutex::new(pressure_ctrl));
        let pool = Self {
            device,
            hardware,
            run_mode,
            arbitrator,
            _kv_pinned_lease: kv_pinned_lease,
            radix,
            granule_pool,
            pressure_controller,
            models: RwLock::new(BTreeMap::new()),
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

    /// Synchronizes all loaded models' `ManagedModelEntry.expert_cache` and `NvmeExpertPager`
    /// hit ratios and state-pool block counts to [`global_telemetry`].
    pub fn sync_expert_cache_telemetry(&self) {
        self.sync_state_pool_telemetry();
        let Ok(guard) = self.models.read() else {
            return;
        };
        let tc = global_telemetry();
        for (model_id, entry) in guard.iter() {
            if let Some(m) = Self::entry_expert_cache_metrics(entry) {
                tc.record_model_expert_cache_hit_ratio(model_id, m.hit_ratio);
            }
        }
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

    /// Polls live OS memory pressure and executes coordinated `GranulePool` + `RadixPrefixCache`
    /// + `ExpertCachePool` + `NvmeExpertPager` shedding/recovery at safe boundaries.
    pub fn poll_memory_pressure_and_yield(&self) -> YieldDecision {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let decision = {
            let Ok(mut ctrl) = self.pressure_controller.lock() else {
                return YieldDecision::Hold;
            };
            match ctrl.poll_and_evaluate(now_ms) {
                Ok((_, decision)) => decision,
                Err(_) => return YieldDecision::Hold,
            }
        };
        let _ = self.apply_pressure_decision(decision);
        decision
    }

    /// Evaluates a deterministic OS memory pressure snapshot (for step-boundary hooks & tests)
    /// and invokes `GranulePool` + `RadixPrefixCache` + `ExpertCachePool` + `NvmeExpertPager` shedding/recovery.
    pub fn evaluate_memory_pressure_snapshot(
        &self,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
    ) -> YieldDecision {
        self.evaluate_memory_pressure_snapshot_with_outcome(snapshot, now_ms)
            .decision
    }

    /// Evaluates a deterministic OS memory pressure snapshot and returns reclaimed byte counts
    /// across Radix prefix cache, `ManagedModelEntry.expert_cache`, and `CausalLmModel` cold pagers.
    pub fn evaluate_memory_pressure_snapshot_with_outcome(
        &self,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
    ) -> MemoryPressureYieldOutcome {
        let decision = {
            let Ok(mut ctrl) = self.pressure_controller.lock() else {
                return MemoryPressureYieldOutcome {
                    decision: YieldDecision::Hold,
                    radix_freed_bytes: 0,
                    expert_cache_freed_bytes: 0,
                    nvme_pager_freed_bytes: 0,
                };
            };
            ctrl.evaluate_snapshot(snapshot, now_ms)
        };
        self.apply_pressure_decision(decision)
    }

    fn apply_pressure_decision(&self, decision: YieldDecision) -> MemoryPressureYieldOutcome {
        let ratio = match decision {
            YieldDecision::Shrink { target_ratio, .. }
            | YieldDecision::Recover { target_ratio } => target_ratio,
            YieldDecision::Hold => {
                self.sync_expert_cache_telemetry();
                return MemoryPressureYieldOutcome {
                    decision,
                    radix_freed_bytes: 0,
                    expert_cache_freed_bytes: 0,
                    nvme_pager_freed_bytes: 0,
                };
            }
        };
        if let Ok(mut gp) = self.granule_pool.lock() {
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
        if let Ok(guard) = self.models.read() {
            for entry in guard.values() {
                if let Some(cache) = &entry.expert_cache
                    && let Ok(mut ec) = cache.lock()
                {
                    expert_cache_freed_bytes = expert_cache_freed_bytes
                        .saturating_add(ec.apply_memory_pressure_ratio(ratio));
                }
                if let Some(LoadedEngine::Causal(causal)) = &entry.engine {
                    nvme_pager_freed_bytes = nvme_pager_freed_bytes
                        .saturating_add(causal.apply_memory_pressure_ratio(ratio));
                }
            }
        }
        self.sync_expert_cache_telemetry();
        MemoryPressureYieldOutcome {
            decision,
            radix_freed_bytes,
            expert_cache_freed_bytes,
            nvme_pager_freed_bytes,
        }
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
                let mut scores = Vec::with_capacity(documents.len());
                let mut total_toks = 0usize;
                for doc in documents {
                    let (score, toks) = m.rerank_score(&self.device, query, doc)?;
                    scores.push(score);
                    total_toks = total_toks.saturating_add(toks);
                }
                Ok((scores, total_toks))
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
mod tests {
    use prism_protocol::{AccelBackend, KvCacheDtype, ModelTaskKind, QuantizationMode};

    use super::*;

    fn write_safetensors(
        path: &Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(
                    shape.iter().map(|&d| serde_json::Value::from(d)).collect(),
                ),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn pool_embed_text_and_rerank_document_support_causal_models_and_residency()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 512,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], embed),
                ("model.norm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ],
        )?;

        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let pool = ModelPool::new(dev, HardwareConfig::default());
        let spec = ModelSpec {
            id: "qwen3-causal-pool".to_owned(),
            aliases: vec!["embed-alias".to_owned()],
            path: dir.to_string_lossy().into_owned(),
            task: ModelTaskKind::Embedding,
            quantization: QuantizationMode::W4Hadamard,
            kv_cache_dtype: KvCacheDtype::Fp16,
            residency: ResidencyMode::Always,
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
        };
        let mut cold = spec.clone();
        cold.id = "on-demand".to_owned();
        cold.aliases.clear();
        cold.residency = ResidencyMode::OnDemand;
        cold.idle_unload_secs = Some(2);
        let initial = pool.load_model(cold, None);
        assert_eq!(initial.runtime_status, EngineRuntimeStatus::Sleeping);
        assert!(pool.weight_fingerprint("on-demand").is_none());
        let first = pool.get_causal("on-demand")?;
        let other = pool.get_causal("on-demand")?;
        assert!(Arc::ptr_eq(&first, &other));
        let now = std::time::Instant::now();
        pool.unload_idle_at(now + std::time::Duration::from_secs(10));
        assert_eq!(pool.list_states()[0].runtime_status, EngineRuntimeStatus::Ready);
        drop((first, other));
        pool.unload_idle_at(now + std::time::Duration::from_secs(11));
        pool.unload_idle_at(now + std::time::Duration::from_secs(12));
        assert_eq!(pool.list_states()[0].runtime_status, EngineRuntimeStatus::Ready);
        pool.unload_idle_at(now + std::time::Duration::from_secs(13));
        assert_eq!(pool.list_states()[0].runtime_status, EngineRuntimeStatus::Sleeping);
        let _awake = pool.get_causal("on-demand")?;
        pool.unload_model("on-demand")?;

        let state = pool.load_model(spec, None);
        assert_eq!(state.runtime_status, EngineRuntimeStatus::Ready);

        let (vec, tok_cnt) = pool.embed_text("embed-alias", "hello world")?;
        assert_eq!(vec.len(), 16);
        assert!(tok_cnt >= 2);
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        let score = pool.rerank_document("qwen3-causal-pool", "hello", "world")?;
        assert!((0.0..=1.0).contains(&score) && score.is_finite());

        // Unknown model IDs must return 404 ModelNotFound even when pool has 1 model (no silent wildcard routing)
        assert!(matches!(
            pool.embed_text("wrong-model-id", "hello"),
            Err(InferError::ModelNotFound(_))
        ));

        // Sleep and verify wake-on-demand via embed_text
        pool.set_residency("qwen3-causal-pool", ResidencyMode::OnDemand)?;
        let (vec2, _) = pool.embed_text("qwen3-causal-pool", "hello")?;
        assert_eq!(vec2.len(), 16);
        Ok(())
    }

    #[test]
    fn reconcile_preserves_ready_model_on_failed_hot_reload_and_tracks_real_placement()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir_v1 = tmp.path().join("v1");
        std::fs::create_dir_all(&dir_v1)?;
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 512,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir_v1.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir_v1.join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        write_safetensors(
            &dir_v1.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], embed),
                ("model.norm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ],
        )?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = ModelPool::new(
            dev,
            HardwareConfig {
                accel_backend: AccelBackend::Cpu,
                l2_kv_pinned_gb: Some(1),
                moe_pinned_gb: Some(2),
                prism_cache_dir: String::new(),
                prism_max_disk_gb: 0,
                ..HardwareConfig::default()
            },
        );
        assert!(pool.arbitrator().pinned_leased_bytes() <= 1024 * 1024 * 1024);

        let spec_v1 = ModelSpec {
            id: "hot-model".to_owned(),
            aliases: Vec::new(),
            path: dir_v1.to_string_lossy().into_owned(),
            task: ModelTaskKind::Embedding,
            quantization: QuantizationMode::Float,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: ResidencyMode::Always,
            max_context_len: 256,
            sla_min_kv_tokens: 256,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let initial = pool.reconcile(vec![ReconcileModelTarget {
            model_id: "hot-model".to_owned(),
            spec: spec_v1.clone(),
        }]);
        assert_eq!(initial.len(), 1);
        assert_eq!(initial[0].runtime_status, EngineRuntimeStatus::Ready);
        let fp_v1 = pool
            .weight_fingerprint("hot-model")
            .ok_or("missing weight_fingerprint for v1")?;
        let live_dec = pool
            .placement_decision("hot-model")
            .ok_or("missing placement_decision for v1")?;
        // On CPU SequenceKvState, actual_kv_bytes_per_elem is 4 and scale_bytes_per_head is 0 even when Fp8 was configured.
        assert_eq!(live_dec.actual_kv_bytes_per_elem, 4);
        assert_eq!(live_dec.kv_scale_bytes_per_head, 0);

        // Attempt broken hot-reload pointing to non-existent directory
        let mut spec_broken = spec_v1;
        spec_broken.path = tmp.path().join("missing-v2").to_string_lossy().into_owned();
        let reload_res = pool.reconcile(vec![ReconcileModelTarget {
            model_id: "hot-model".to_owned(),
            spec: spec_broken,
        }]);
        assert_eq!(reload_res.len(), 1);
        assert_eq!(reload_res[0].runtime_status, EngineRuntimeStatus::Ready);
        assert!(reload_res[0].message.contains("hot-reload failed"));
        assert!(pool.last_reload_error("hot-model").is_some());

        // Pool MUST keep serving traffic with the original Ready v1 model!
        let states = pool.list_states();
        assert_eq!(states.len(), 1);
        assert_eq!(states[0].runtime_status, EngineRuntimeStatus::Ready);
        assert_eq!(pool.weight_fingerprint("hot-model"), Some(fp_v1));
        let (vec, _) = pool.embed_text("hot-model", "hello world")?;
        assert_eq!(vec.len(), 16);
        Ok(())
    }

    #[test]
    fn offline_batch_mode_allows_sequential_layer_major_scan_over_hdd_and_network_share()
    -> Result<(), Box<dyn std::error::Error>> {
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
        let spec = ModelSpec {
            id: "moe-110b".to_owned(),
            aliases: Vec::new(),
            path: "smb://nas.local/models/moe-110b".to_owned(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::W4Hadamard,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: ResidencyMode::Always,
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
        let hw = HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            l2_kv_pinned_gb: Some(1),
            moe_pinned_gb: Some(2),
            radix_l3_max_gb: 256,
            nvme_expert_staging_slots: 4,
            prism_cache_dir: String::new(),
            prism_max_disk_gb: 0,
            ..HardwareConfig::default()
        };

        let dev_online = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let online_pool = ModelPool::with_run_mode(dev_online, hw.clone(), RunMode::OnlineServe);
        assert_eq!(online_pool.run_mode(), RunMode::OnlineServe);
        let err_hdd = online_pool
            .resolve_placement_decision(&spec, &arch, Some(StorageTierKind::HddRotational))
            .err()
            .ok_or("OnlineServe must reject HddRotational DegradedNvme")?;
        assert!(matches!(err_hdd, InferError::PlacementFused(_)));

        let dev_batch = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let batch_pool = ModelPool::with_run_mode(dev_batch, hw, RunMode::OfflineBatch);
        assert_eq!(batch_pool.run_mode(), RunMode::OfflineBatch);
        for tier in [StorageTierKind::HddRotational, StorageTierKind::NetworkShare] {
            let dec = batch_pool.resolve_placement_decision(&spec, &arch, Some(tier))?;
            assert_eq!(dec.tier, PlacementTier::DegradedNvme);
            assert_eq!(dec.prefetch_depth, 0);
            assert_eq!(dec.cold_expert_prefill_policy, ColdExpertExecutionMode::GpuBatchDma);
            assert_eq!(dec.cold_expert_decode_policy, ColdExpertExecutionMode::GpuBatchDma);
            assert!(dec.reason.contains("offline-batch sequential layer-major scan"));
        }
        Ok(())
    }

    #[test]
    fn model_pool_pressure_yield_sheds_radix_and_expert_cache_and_recovers()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_hal::{OsMemoryPressureLevel, OsMemoryPressureSnapshot};

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let hw = HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            l2_kv_pinned_gb: Some(1),
            moe_pinned_gb: Some(1),
            prism_cache_dir: String::new(),
            prism_max_disk_gb: 0,
            ..HardwareConfig::default()
        };
        let pool = ModelPool::new(dev, hw);
        pool.radix().insert_prefix("s", "m", vec![1, 2, 3], vec![1.0; 1024], true);
        assert!(pool.radix().usage_ratio() > 0.0);

        let expert_cache = Arc::new(Mutex::new(ExpertCachePool::with_expert_bytes(10, 4096)));
        if let Ok(mut ec) = expert_cache.lock() {
            for e in 0..10u16 {
                let (_, handle) = ec.resolve_topk_pinned(0, &[e]);
                ec.release_step_pins(handle);
            }
            assert_eq!(ec.resident_count(), 10);
        }
        if let Ok(mut guard) = pool.models.write() {
            guard.insert(
                "dummy".to_owned(),
                ManagedModelEntry {
                    wake: Arc::new(Mutex::new(())),
                    prism_override: None,
                    idle_since: Mutex::new(None),
                    spec: ModelSpec {
                        id: "dummy".to_owned(),
                        aliases: Vec::new(),
                        path: String::new(),
                        task: ModelTaskKind::Chat,
                        quantization: QuantizationMode::Auto,
                        kv_cache_dtype: KvCacheDtype::Fp8,
                        residency: ResidencyMode::Always,
                        max_context_len: 4096,
                        sla_min_kv_tokens: 0,
                        sla_target_tpot_ms: 35,
                        hard_fuse_tpot_ms: 250,
                        mtp_steps: "auto".to_owned(),
                        default_dimensions: None,
                        idle_unload_secs: None,
                        mm_max_images_per_req: None,
                        mm_max_pixels: None,
                        defaults: Default::default(),
                    },
                    runtime_status: EngineRuntimeStatus::Ready,
                    placement_tier: PlacementTier::Optimal,
                    est_tpot_ms: 1.0,
                    message: String::new(),
                    artifact_meta: None,
                    placement_decision: None,
                    weight_fingerprint: None,
                    last_reload_error: None,
                    engine: None,
                    expert_cache: Some(Arc::clone(&expert_cache)),
                    _vram_lease: None,
                    _ram_lease: None,
                },
            );
        }

        let crit = OsMemoryPressureSnapshot {
            level: OsMemoryPressureLevel::Critical,
            available_bytes: 0,
            total_bytes: 1024 * 1024 * 1024,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            low_memory_signaled: true,
            source_tag: "test_crit".to_owned(),
        };
        let dec = pool.evaluate_memory_pressure_snapshot(&crit, 1_000);
        assert!(matches!(dec, YieldDecision::Shrink { .. }));
        if let Ok(ec) = expert_cache.lock() {
            assert!(ec.resident_count() <= 4);
        }
        if let Ok(gp) = pool.granule_pool().lock() {
            assert!(gp.effective_ceiling_granules() < gp.max_total_granules());
        }
        Ok(())
    }

    #[test]
    fn model_pool_rejects_explicit_requantization_on_gguf_checkpoint()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let gguf_dir = tmp.path().join("gguf_model");
        std::fs::create_dir_all(&gguf_dir)?;
        std::fs::write(gguf_dir.join("model-Q4_K_M.gguf"), b"GGUF")?;
        std::fs::write(
            gguf_dir.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936,"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":32768}"#,
        )?;

        let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = ModelPool::new(device, HardwareConfig::default());
        let spec = ModelSpec {
            id: "gguf-requant-forbidden".to_owned(),
            aliases: Vec::new(),
            path: gguf_dir.to_string_lossy().into_owned(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::W4Hadamard,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: ResidencyMode::Always,
            max_context_len: 4096,
            sla_min_kv_tokens: 0,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 250,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let state = pool.load_model(spec, None);
        assert_eq!(state.runtime_status, EngineRuntimeStatus::Failed);
        assert!(
            state.message.contains("native GGML quantization"),
            "unexpected failure message: {}",
            state.message
        );
        Ok(())
    }

    #[test]
    fn pool_upsert_list_specs_and_unload_are_incremental_and_sorted()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir_a = tmp.path().join("alpha");
        let dir_z = tmp.path().join("zeta");
        for dir in [&dir_a, &dir_z] {
            std::fs::create_dir_all(dir)?;
            let cfg = r#"{
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": 16,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "max_position_embeddings": 512,
                "tie_word_embeddings": true,
                "eos_token_id": 15
            }"#;
            std::fs::write(dir.join("config.json"), cfg)?;
            let tok = r#"{
                "added_tokens": [
                    {"id": 14, "content": "<|im_start|>", "special": true},
                    {"id": 15, "content": "<|im_end|>", "special": true}
                ],
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                        "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                        "<|im_start|>": 14, "<|im_end|>": 15
                    },
                    "merges": []
                }
            }"#;
            std::fs::write(dir.join("tokenizer.json"), tok)?;
            let ones_16 = vec![1.0f32; 16];
            let ones_8 = vec![1.0f32; 8];
            let eye_16: Vec<f32> = (0..16 * 16)
                .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
                .collect();
            let kv_w = vec![0.02f32; 8 * 16];
            let mlp_up = vec![0.02f32; 32 * 16];
            let mlp_down = vec![0.02f32; 16 * 32];
            let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
            write_safetensors(
                &dir.join("model.safetensors"),
                &[
                    ("model.embed_tokens.weight", vec![16, 16], embed),
                    ("model.norm.weight", vec![16], ones_16.clone()),
                    ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                    ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                    ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                    ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                    ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                    ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                    ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                    ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                    ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                    ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                    ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
                ],
            )?;
        }

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = ModelPool::new(dev, HardwareConfig::default());
        let make_spec = |id: &str, dir: &Path, residency: ResidencyMode| ModelSpec {
            id: id.to_owned(),
            aliases: Vec::new(),
            path: dir.to_string_lossy().into_owned(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::Float,
            kv_cache_dtype: KvCacheDtype::Fp16,
            residency,
            max_context_len: 128,
            sla_min_kv_tokens: 128,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };

        let st_z = pool.upsert_model(ReconcileModelTarget {
            model_id: "zeta".to_owned(),
            spec: make_spec("zeta", &dir_z, ResidencyMode::Always),
        });
        assert_eq!(st_z.runtime_status, EngineRuntimeStatus::Ready);
        assert_eq!(pool.total_active_decode_seqs(), 0);

        let st_a = pool.upsert_model(ReconcileModelTarget {
            model_id: "alpha".to_owned(),
            spec: make_spec("alpha", &dir_a, ResidencyMode::OnDemand),
        });
        assert_eq!(st_a.runtime_status, EngineRuntimeStatus::Sleeping);

        let specs = pool.list_specs();
        let spec_ids: Vec<&str> = specs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(spec_ids, vec!["alpha", "zeta"]);

        let unloaded = pool.unload_model("zeta")?;
        assert_eq!(unloaded.model_id, "zeta");
        assert!(matches!(
            pool.unload_model("zeta"),
            Err(InferError::ModelNotFound(_))
        ));

        let remaining_ids: Vec<String> = pool.list_specs().into_iter().map(|s| s.id).collect();
        assert_eq!(remaining_ids, vec!["alpha".to_owned()]);
        assert_eq!(pool.total_active_decode_seqs(), 0);
        Ok(())
    }

    #[test]
    fn pool_syncs_expert_cache_telemetry_and_reports_cpu_for_frontier_models()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_hal::{OsMemoryPressureLevel, OsMemoryPressureSnapshot};

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = ModelPool::new(dev, HardwareConfig::default());

        // 1. Sync ManagedModelEntry.expert_cache metrics into ModelExpertCacheMetrics & Prometheus.
        let expert_cache = Arc::new(Mutex::new(ExpertCachePool::with_expert_bytes(4, 4096)));
        if let Ok(mut ec) = expert_cache.lock() {
            let (_, h1) = ec.resolve_topk_pinned(0, &[0, 1]);
            ec.release_step_pins(h1);
            let (_, h2) = ec.resolve_topk_pinned(0, &[0, 1]);
            ec.release_step_pins(h2);
        }
        if let Ok(mut guard) = pool.models.write() {
            guard.insert(
                "pool-moe-telemetry".to_owned(),
                ManagedModelEntry {
                    wake: Arc::new(Mutex::new(())),
                    prism_override: None,
                    idle_since: Mutex::new(None),
                    spec: ModelSpec {
                        id: "pool-moe-telemetry".to_owned(),
                        aliases: Vec::new(),
                        path: String::new(),
                        task: ModelTaskKind::Chat,
                        quantization: QuantizationMode::Auto,
                        kv_cache_dtype: KvCacheDtype::Fp8,
                        residency: ResidencyMode::Always,
                        max_context_len: 4096,
                        sla_min_kv_tokens: 0,
                        sla_target_tpot_ms: 35,
                        hard_fuse_tpot_ms: 250,
                        mtp_steps: "auto".to_owned(),
                        default_dimensions: None,
                        idle_unload_secs: None,
                        mm_max_images_per_req: None,
                        mm_max_pixels: None,
                        defaults: Default::default(),
                    },
                    runtime_status: EngineRuntimeStatus::Ready,
                    placement_tier: PlacementTier::Optimal,
                    est_tpot_ms: 1.0,
                    message: String::new(),
                    artifact_meta: None,
                    placement_decision: None,
                    weight_fingerprint: None,
                    last_reload_error: None,
                    engine: None,
                    expert_cache: Some(Arc::clone(&expert_cache)),
                    _vram_lease: None,
                    _ram_lease: None,
                },
            );
        }
        pool.radix().insert_prefix("s", "m", vec![1, 2, 3, 4], vec![1.0; 256], false);
        let crit = OsMemoryPressureSnapshot {
            level: OsMemoryPressureLevel::Critical,
            available_bytes: 0,
            total_bytes: 1024 * 1024 * 1024,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            low_memory_signaled: true,
            source_tag: "test_crit_outcome".to_owned(),
        };
        let outcome = pool.evaluate_memory_pressure_snapshot_with_outcome(&crit, 2_000);
        assert!(matches!(outcome.decision, YieldDecision::Shrink { .. }));
        assert!(outcome.expert_cache_freed_bytes > 0);
        let ec_metrics = pool
            .model_expert_cache_metrics("pool-moe-telemetry")
            .ok_or("missing model_expert_cache_metrics")?;
        assert!(ec_metrics.hit_ratio > 0.0);
        let prom = global_telemetry().render_prometheus();
        assert!(prom.contains("prism_infer_expert_cache_hit_ratio{model=\"pool-moe-telemetry\"}"));
        assert!(prom.contains("prism_infer_state_pool_blocks_total"));
        let _ = pool.unload_model("pool-moe-telemetry");

        // 2. Frontier arch (e.g. MLA / Mamba-2 / iRoPE) resolves honestly to Cpu backend.
        let mla_arch = ModelArchConfig::from_json_str(
            r#"{"model_type":"deepseek_v2","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"kv_lora_rank":32,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":32}"#,
        )?;
        let mla_spec = ModelSpec {
            id: "mla-cpu-honest".to_owned(),
            aliases: Vec::new(),
            path: String::new(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::Auto,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: ResidencyMode::Always,
            max_context_len: 1024,
            sla_min_kv_tokens: 1024,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 250,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let dec = pool.resolve_placement_decision(&mla_spec, &mla_arch, None)?;
        assert_eq!(dec.active_execution_backend, AccelBackend::Cpu);
        Ok(())
    }
}
