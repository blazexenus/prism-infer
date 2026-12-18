//! L3 Dynamic MoE `ExpertCachePool` with W-TinyLFU Admission, Pin-Lease Protection,
//! Phase-Aware Cold-Expert Routing, and Real Telemetry Feedback (`docs/infer/02`, `03` §3.3, `06` §2.4).
//!
//! - **W-TinyLFU**: 1% Window LRU + 4-bit Count-Min Sketch frequency estimator (with periodic
//!   halving/aging) guarding an 80/20 SLRU Main segment (`Protected` / `Probation`) so one-shot
//!   cold bursts never flush hot experts.
//! - **Step Pin-Lease Protection**: `resolve_topk_pinned` increments per-slot reference-counted
//!   pin leases (`PinnedStepHandle`), preventing concurrent/overlapping async H2D copies or kernels
//!   from evicting in-flight experts until `release_step_pins` completes.

pub mod tiered;

use std::collections::HashMap;

pub use crate::placement::solver::{
    ColdExpertExecutionMode, ColdExpertPhase, PlacementDecision, select_cold_expert_execution_mode,
};
pub use tiered::{
    AdaptiveLookaheadConfig, ColdExpertDispatchLane, ColdExpertRouteQuery, ExpertTierHit,
    NvmeExpertBacking, TieredExpertPool, TieredPoolStats, TieredPressureShrinkOutcome,
    TieredResolveStep, select_cold_expert_dispatch_lane,
};

use super::telemetry::global_telemetry;

const CMS_ROWS: usize = 4;
const CMS_MAX_COUNT: u8 = 15;
const EMA_ALPHA: f64 = 0.25;
const DEFAULT_PREFILL_BATCH_THRESHOLD: usize = 4;

/// Unique key identifying one MoE expert slice `(layer_idx, expert_id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer_idx: u16,
    pub expert_id: u16,
}

/// Resolution result for an expert lookup in the VRAM cache pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertResidency {
    /// Expert is already resident in VRAM at `slot_idx`.
    VramHit { slot_idx: usize },
    /// Expert was promoted into `slot_idx` (evicting `evicted` if occupied) via async H2D copy.
    Promoted {
        slot_idx: usize,
        evicted: Option<ExpertKey>,
    },
    /// Pool has zero capacity or all slots are pinned by in-flight steps; fall back to Pinned-RAM UVA read.
    PinnedZeroCopy,
}

/// RAII-style step token returned by [`ExpertCachePool::resolve_topk_pinned`].
/// Slots referenced by this handle stay pinned across async H2D DMA and kernel execution
/// until passed to [`ExpertCachePool::release_step_pins`].
#[must_use = "call ExpertCachePool::release_step_pins(handle) after async H2D copy / kernel completion"]
#[derive(Debug, PartialEq, Eq)]
pub struct PinnedStepHandle {
    step_id: u64,
    slot_indices: Vec<usize>,
}

impl PinnedStepHandle {
    #[must_use]
    pub const fn step_id(&self) -> u64 {
        self.step_id
    }

    #[must_use]
    pub fn pinned_slots(&self) -> &[usize] {
        &self.slot_indices
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheSegment {
    Window,
    Probation,
    Protected,
}

#[derive(Debug, Clone)]
struct CacheSlot {
    key: Option<ExpertKey>,
    last_used_tick: u64,
    pin_count: u32,
    segment: CacheSegment,
}

/// Compact 4-bit Count-Min Sketch frequency estimator with periodic aging (halving).
#[derive(Debug, Clone)]
struct CountMinSketch4 {
    rows: [Vec<u8>; CMS_ROWS],
    width: usize,
    sample_count: usize,
    reset_threshold: usize,
}

impl CountMinSketch4 {
    fn new(capacity_slots: usize) -> Self {
        let width = capacity_slots.saturating_mul(32).next_power_of_two().max(64);
        let packed_bytes = width.div_ceil(2);
        let reset_threshold = capacity_slots.max(16).saturating_mul(10);
        Self {
            rows: [
                vec![0; packed_bytes],
                vec![0; packed_bytes],
                vec![0; packed_bytes],
                vec![0; packed_bytes],
            ],
            width,
            sample_count: 0,
            reset_threshold,
        }
    }

    fn slot_hash(key: ExpertKey, row_idx: usize, width: usize) -> usize {
        const SEEDS: [u64; CMS_ROWS] = [
            0x9E37_79B9_7F4A_7C15,
            0xBF58_476D_1CE4_E5B9,
            0x94D0_49BB_1331_11EB,
            0xD6E8_FEB8_6659_FD93,
        ];
        let packed = (u64::from(key.layer_idx) << 16) | u64::from(key.expert_id);
        let mut x = packed ^ SEEDS[row_idx];
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x as usize) & (width - 1)
    }

    fn get_nibble(row: &[u8], idx: usize) -> u8 {
        let byte = row[idx >> 1];
        if (idx & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    }

    fn set_nibble(row: &mut [u8], idx: usize, val: u8) {
        let v = val.min(CMS_MAX_COUNT);
        let byte = &mut row[idx >> 1];
        if (idx & 1) == 0 {
            *byte = (*byte & 0xF0) | v;
        } else {
            *byte = (*byte & 0x0F) | (v << 4);
        }
    }

    fn increment(&mut self, key: ExpertKey) {
        for r in 0..CMS_ROWS {
            let idx = Self::slot_hash(key, r, self.width);
            let cur = Self::get_nibble(&self.rows[r], idx);
            if cur < CMS_MAX_COUNT {
                Self::set_nibble(&mut self.rows[r], idx, cur + 1);
            }
        }
        self.sample_count = self.sample_count.saturating_add(1);
        if self.sample_count >= self.reset_threshold {
            self.age_halve();
        }
    }

    fn estimate(&self, key: ExpertKey) -> u8 {
        let mut min_val = CMS_MAX_COUNT;
        for r in 0..CMS_ROWS {
            let idx = Self::slot_hash(key, r, self.width);
            let v = Self::get_nibble(&self.rows[r], idx);
            if v < min_val {
                min_val = v;
            }
        }
        min_val
    }

    fn age_halve(&mut self) {
        for row in &mut self.rows {
            for b in row.iter_mut() {
                let lo = (*b & 0x0F) >> 1;
                let hi = ((*b >> 4) & 0x0F) >> 1;
                *b = lo | (hi << 4);
            }
        }
        self.sample_count >>= 1;
    }
}

/// Fixed-capacity VRAM W-TinyLFU cache pool for MoE expert weights with step-level pin leases.
#[derive(Debug)]
pub struct ExpertCachePool {
    slots: Vec<CacheSlot>,
    index: HashMap<ExpertKey, usize>,
    sketch: CountMinSketch4,
    max_capacity_slots: usize,
    active_capacity_slots: usize,
    window_cap: usize,
    protected_cap: usize,
    tick: u64,
    next_step_id: u64,
    bytes_per_expert: u64,
    cold_read_bytes_total: u64,
    hit_rate_ema: Option<f64>,
    total_hits: u64,
    total_misses: u64,
    prefetch_depth: u32,
}

impl ExpertCachePool {
    #[must_use]
    pub fn new(capacity_slots: usize) -> Self {
        Self::with_expert_bytes(capacity_slots, 0)
    }

    #[must_use]
    pub fn with_expert_bytes(capacity_slots: usize, bytes_per_expert: u64) -> Self {
        let slots = (0..capacity_slots)
            .map(|_| CacheSlot {
                key: None,
                last_used_tick: 0,
                pin_count: 0,
                segment: CacheSegment::Window,
            })
            .collect();
        let window_cap = if capacity_slots == 0 {
            0
        } else {
            (capacity_slots / 100).max(1)
        };
        let main_cap = capacity_slots.saturating_sub(window_cap);
        let protected_cap = (main_cap.saturating_mul(80)) / 100;
        Self {
            slots,
            index: HashMap::with_capacity(capacity_slots),
            sketch: CountMinSketch4::new(capacity_slots),
            max_capacity_slots: capacity_slots,
            active_capacity_slots: capacity_slots,
            window_cap,
            protected_cap,
            tick: 0,
            next_step_id: 1,
            bytes_per_expert,
            cold_read_bytes_total: 0,
            hit_rate_ema: None,
            total_hits: 0,
            total_misses: 0,
            prefetch_depth: if capacity_slots > 0 { 2 } else { 0 },
        }
    }

    pub fn set_bytes_per_expert(&mut self, bytes: u64) {
        self.bytes_per_expert = bytes;
    }

    #[must_use]
    pub fn bytes_per_expert(&self) -> u64 {
        self.bytes_per_expert
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.active_capacity_slots
    }

    #[must_use]
    pub fn max_capacity(&self) -> usize {
        self.max_capacity_slots
    }

    #[must_use]
    pub fn active_budget_bytes(&self) -> u64 {
        (self.active_capacity_slots as u64).saturating_mul(self.bytes_per_expert)
    }

    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        (self.resident_count() as u64).saturating_mul(self.bytes_per_expert)
    }

    #[must_use]
    pub fn is_key_pinned(&self, key: ExpertKey) -> bool {
        self.index
            .get(&key)
            .and_then(|&idx| self.slots.get(idx))
            .is_some_and(|s| s.pin_count > 0)
    }

    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.index.len()
    }

    #[must_use]
    pub fn cold_read_bytes_total(&self) -> u64 {
        self.cold_read_bytes_total
    }

    #[must_use]
    pub fn hit_rate_ema(&self) -> Option<f64> {
        self.hit_rate_ema
    }

    #[must_use]
    pub fn prefetch_depth(&self) -> u32 {
        self.prefetch_depth
    }

    #[must_use]
    pub fn pinned_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.pin_count > 0).count()
    }

    #[must_use]
    pub fn slot_pin_count(&self, slot_idx: usize) -> u32 {
        self.slots.get(slot_idx).map_or(0, |s| s.pin_count)
    }

    #[must_use]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.index.contains_key(&key)
    }

    #[must_use]
    pub fn frequency_estimate(&self, key: ExpertKey) -> u8 {
        self.sketch.estimate(key)
    }

    /// Force-clears all pin counts (prefer [`Self::release_step_pins`] for overlapping steps).
    pub fn unpin_all(&mut self) {
        for slot in &mut self.slots {
            slot.pin_count = 0;
        }
    }

    /// Releases step-level pin leases acquired by [`Self::resolve_topk_pinned`].
    pub fn release_step_pins(&mut self, handle: PinnedStepHandle) {
        for idx in handle.slot_indices {
            if let Some(slot) = self.slots.get_mut(idx) {
                slot.pin_count = slot.pin_count.saturating_sub(1);
            }
        }
    }

    /// Resolves Top-K experts for `layer_idx` and returns a [`PinnedStepHandle`] keeping all
    /// resolved slots pinned across async H2D copy and kernel execution until `release_step_pins`.
    pub fn resolve_topk_pinned(
        &mut self,
        layer_idx: u16,
        expert_ids: &[u16],
    ) -> (Vec<ExpertResidency>, PinnedStepHandle) {
        let step_id = self.next_step_id;
        self.next_step_id = self.next_step_id.saturating_add(1);

        if self.slots.is_empty() {
            let misses = expert_ids.len() as u64;
            let cold_bytes = misses.saturating_mul(self.bytes_per_expert);
            self.record_step_telemetry(0, misses, cold_bytes);
            return (
                vec![ExpertResidency::PinnedZeroCopy; expert_ids.len()],
                PinnedStepHandle {
                    step_id,
                    slot_indices: Vec::new(),
                },
            );
        }

        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        let mut results = Vec::with_capacity(expert_ids.len());
        let mut pinned_slots: Vec<usize> = Vec::with_capacity(expert_ids.len());
        let mut hits = 0u64;
        let mut misses = 0u64;

        // First pass: mark existing hits as pinned BEFORE any eviction so misses cannot evict siblings.
        for &eid in expert_ids {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            if let Some(&slot_idx) = self.index.get(&key) {
                self.sketch.increment(key);
                self.slots[slot_idx].last_used_tick = now;
                if !pinned_slots.contains(&slot_idx) {
                    self.slots[slot_idx].pin_count =
                        self.slots[slot_idx].pin_count.saturating_add(1);
                    pinned_slots.push(slot_idx);
                }
                if self.slots[slot_idx].segment == CacheSegment::Probation {
                    self.promote_to_protected(slot_idx);
                }
            }
        }

        // Second pass: resolve hits and promote misses via W-TinyLFU admission without evicting pinned slots.
        for &eid in expert_ids {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            if let Some(&slot_idx) = self.index.get(&key) {
                hits += 1;
                if !pinned_slots.contains(&slot_idx) {
                    self.slots[slot_idx].pin_count =
                        self.slots[slot_idx].pin_count.saturating_add(1);
                    pinned_slots.push(slot_idx);
                }
                results.push(ExpertResidency::VramHit { slot_idx });
                continue;
            }
            misses += 1;
            self.sketch.increment(key);
            if let Some((slot_idx, evicted)) = self.admit_or_evict_wtinylfu(key, now) {
                if !pinned_slots.contains(&slot_idx) {
                    self.slots[slot_idx].pin_count =
                        self.slots[slot_idx].pin_count.saturating_add(1);
                    pinned_slots.push(slot_idx);
                }
                results.push(ExpertResidency::Promoted { slot_idx, evicted });
            } else {
                results.push(ExpertResidency::PinnedZeroCopy);
            }
        }

        let cold_bytes = misses.saturating_mul(self.bytes_per_expert);
        self.record_step_telemetry(hits, misses, cold_bytes);
        self.calibrate_prefetch_depth();
        (
            results,
            PinnedStepHandle {
                step_id,
                slot_indices: pinned_slots,
            },
        )
    }

    /// Backward-compatible synchronous helper that resolves Top-K and immediately releases pins.
    pub fn resolve_topk(&mut self, layer_idx: u16, expert_ids: &[u16]) -> Vec<ExpertResidency> {
        let (results, handle) = self.resolve_topk_pinned(layer_idx, expert_ids);
        self.release_step_pins(handle);
        results
    }

    /// Phase-aware cold-expert execution router (`Decode` CPU SIMD vs `Prefill` GPU batch DMA).
    #[must_use]
    pub fn route_cold_experts(
        &self,
        phase: ColdExpertPhase,
        num_tokens: usize,
        has_host_ram_cpu_winner: bool,
        is_unified_memory: bool,
    ) -> ColdExpertExecutionMode {
        select_cold_expert_execution_mode(
            phase,
            num_tokens,
            DEFAULT_PREFILL_BATCH_THRESHOLD,
            has_host_ram_cpu_winner,
            is_unified_memory,
            self.hit_rate_ema,
        )
    }

    /// Adjusts internal prefetch depth using observed EMA hit rate (anti-thrash guardrail).
    pub fn calibrate_prefetch_depth(&mut self) {
        if self.active_capacity_slots == 0 {
            self.prefetch_depth = 0;
            return;
        }
        let Some(ema) = self.hit_rate_ema else {
            return;
        };
        if ema < 0.25 && self.total_misses >= self.active_capacity_slots as u64 {
            self.prefetch_depth = 0;
        } else if ema < 0.45 && self.total_misses >= self.active_capacity_slots as u64 {
            self.prefetch_depth = 1;
        } else if ema >= 0.70 {
            self.prefetch_depth = self.prefetch_depth.max(2);
        }
    }

    /// Shrinks the pool's active budget to `target_bytes` at a safe step boundary, evicting
    /// unpinned cold experts in W-TinyLFU / lowest-reuse-density order and returning real
    /// freed bytes. Pinned in-flight experts are NEVER evicted.
    pub fn shrink_to_budget_bytes(&mut self, target_bytes: usize) -> usize {
        let target_slots = if self.bytes_per_expert == 0 {
            if target_bytes == 0 {
                0
            } else {
                self.max_capacity_slots
            }
        } else {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            (target_bytes / unit).min(self.max_capacity_slots)
        };
        self.active_capacity_slots = target_slots;
        self.recompute_segment_caps();
        if self.active_capacity_slots == 0 {
            self.prefetch_depth = 0;
        }

        let evicted = self.evict_cold_unpinned_to_active_cap();
        let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
        evicted.saturating_mul(unit)
    }

    /// Applies an OS memory pressure ratio in `[0.0, 1.0]` relative to `max_capacity`.
    ///
    /// When `ratio` tightens the budget, evicts cold unpinned experts and returns real freed
    /// bytes; when `ratio` relaxes above the current active budget, expands capacity smoothly
    /// for subsequent refill and returns `0`.
    pub fn apply_memory_pressure_ratio(&mut self, ratio: f64) -> usize {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let target_slots = ((self.max_capacity_slots as f64) * clamped).floor() as usize;
        let target_slots = target_slots.min(self.max_capacity_slots);
        if target_slots > self.active_capacity_slots {
            self.active_capacity_slots = target_slots;
            self.recompute_segment_caps();
            if self.prefetch_depth == 0 && self.active_capacity_slots > 0 {
                self.prefetch_depth = 2;
                self.calibrate_prefetch_depth();
            }
            return 0;
        }
        let target_bytes_u64 = (target_slots as u64).saturating_mul(self.bytes_per_expert);
        let target_bytes = usize::try_from(target_bytes_u64).unwrap_or(usize::MAX);
        self.shrink_to_budget_bytes(target_bytes)
    }

    /// Restores active cache budget up to `full_budget_bytes` (capped at `max_capacity`)
    /// when OS memory pressure subsides, allowing smooth backfill on subsequent steps.
    pub fn restore_budget_bytes(&mut self, full_budget_bytes: usize) -> usize {
        let target_slots = if self.bytes_per_expert == 0 {
            if full_budget_bytes == 0 {
                0
            } else {
                self.max_capacity_slots
            }
        } else {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            (full_budget_bytes / unit).min(self.max_capacity_slots)
        };
        if target_slots > self.active_capacity_slots {
            self.active_capacity_slots = target_slots;
            self.recompute_segment_caps();
            if self.prefetch_depth == 0 && self.active_capacity_slots > 0 {
                self.prefetch_depth = 2;
                self.calibrate_prefetch_depth();
            }
        }
        usize::try_from(self.active_budget_bytes()).unwrap_or(usize::MAX)
    }

    fn recompute_segment_caps(&mut self) {
        self.window_cap = if self.active_capacity_slots == 0 {
            0
        } else {
            (self.active_capacity_slots / 100).max(1)
        };
        let main_cap = self.active_capacity_slots.saturating_sub(self.window_cap);
        self.protected_cap = (main_cap.saturating_mul(80)) / 100;
    }

    fn evict_cold_unpinned_to_active_cap(&mut self) -> usize {
        let mut evicted = 0usize;
        while self.resident_count() > self.active_capacity_slots {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| {
                    let key = slot.key?;
                    if slot.pin_count > 0 {
                        return None;
                    }
                    let tier = match slot.segment {
                        CacheSegment::Window | CacheSegment::Probation => 0u8,
                        CacheSegment::Protected => 1u8,
                    };
                    let freq = self.sketch.estimate(key);
                    Some((idx, (tier, freq, slot.last_used_tick)))
                })
                .min_by_key(|&(_, score)| score)
                .map(|(idx, _)| idx);

            let Some(victim_idx) = victim else {
                break;
            };
            if let Some(old_key) = self.slots[victim_idx].key.take() {
                self.index.remove(&old_key);
            }
            self.slots[victim_idx].last_used_tick = 0;
            self.slots[victim_idx].segment = CacheSegment::Window;
            evicted = evicted.saturating_add(1);
        }
        evicted
    }

    /// Feeds this pool's measured `cold_read_bytes_total` and `hit_rate_ema` back into `decision`.
    pub fn calibrate_placement(&self, decision: &mut PlacementDecision, observed_tpot_ms: f64) {
        let ema = self.hit_rate_ema.unwrap_or(0.0);
        decision.calibrate_with_telemetry(self.cold_read_bytes_total, ema, observed_tpot_ms);
    }

    fn record_step_telemetry(&mut self, hits: u64, misses: u64, cold_bytes: u64) {
        self.total_hits = self.total_hits.saturating_add(hits);
        self.total_misses = self.total_misses.saturating_add(misses);
        self.cold_read_bytes_total = self.cold_read_bytes_total.saturating_add(cold_bytes);
        let total = hits.saturating_add(misses);
        if total > 0 {
            let sample = (hits as f64 / total as f64).clamp(0.0, 1.0);
            self.hit_rate_ema = Some(match self.hit_rate_ema {
                None => sample,
                Some(prev) => (1.0 - EMA_ALPHA) * prev + EMA_ALPHA * sample,
            });
        }
        global_telemetry().record_expert_cache_with_cold_bytes(hits, misses, cold_bytes);
    }

    fn promote_to_protected(&mut self, slot_idx: usize) {
        self.slots[slot_idx].segment = CacheSegment::Protected;
        let protected_count = self
            .slots
            .iter()
            .filter(|s| s.key.is_some() && s.segment == CacheSegment::Protected)
            .count();
        if protected_count > self.protected_cap
            && let Some((demote_idx, _)) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(idx, s)| {
                    *idx != slot_idx && s.key.is_some() && s.segment == CacheSegment::Protected
                })
                .min_by_key(|(_, s)| s.last_used_tick)
        {
            self.slots[demote_idx].segment = CacheSegment::Probation;
        }
    }

    fn admit_or_evict_wtinylfu(
        &mut self,
        incoming: ExpertKey,
        now: u64,
    ) -> Option<(usize, Option<ExpertKey>)> {
        if self.active_capacity_slots == 0 {
            return None;
        }
        let _ = self.evict_cold_unpinned_to_active_cap();

        // 1. Prefer an empty slot while under active_capacity_slots, rotating oldest Window item into Probation if Window is full.
        if self.resident_count() < self.active_capacity_slots
            && let Some((empty_idx, _)) = self.slots.iter().enumerate().find(|(_, s)| s.key.is_none())
        {
            let window_count = self
                .slots
                .iter()
                .filter(|s| s.key.is_some() && s.segment == CacheSegment::Window)
                .count();
            if window_count >= self.window_cap
                && let Some((oldest_win_idx, _)) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.key.is_some() && s.segment == CacheSegment::Window)
                    .min_by_key(|(_, s)| s.last_used_tick)
            {
                self.slots[oldest_win_idx].segment = CacheSegment::Probation;
            }
            self.slots[empty_idx] = CacheSlot {
                key: Some(incoming),
                last_used_tick: now,
                pin_count: 0,
                segment: CacheSegment::Window,
            };
            self.index.insert(incoming, empty_idx);
            return Some((empty_idx, None));
        }

        // 2. Pool is full: only unpinned slots (`pin_count == 0`) are eligible for eviction.
        let win_victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.key.is_some() && s.pin_count == 0 && s.segment == CacheSegment::Window
            })
            .min_by_key(|(_, s)| s.last_used_tick)
            .map(|(idx, _)| idx);

        let main_victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.key.is_some() && s.pin_count == 0 && s.segment == CacheSegment::Probation
            })
            .min_by_key(|(_, s)| s.last_used_tick)
            .map(|(idx, _)| idx)
            .or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        s.key.is_some() && s.pin_count == 0 && s.segment == CacheSegment::Protected
                    })
                    .min_by_key(|(_, s)| s.last_used_tick)
                    .map(|(idx, _)| idx)
            });

        match (win_victim, main_victim) {
            (Some(win_idx), Some(main_idx)) => {
                let win_key = self.slots[win_idx].key?;
                let main_key = self.slots[main_idx].key?;
                let win_freq = self.sketch.estimate(win_key);
                let main_freq = self.sketch.estimate(main_key);
                let main_is_probation = self.slots[main_idx].segment == CacheSegment::Probation;
                let win_newer =
                    self.slots[win_idx].last_used_tick > self.slots[main_idx].last_used_tick;
                let admit_win_to_main =
                    win_freq > main_freq || (main_is_probation && win_freq == main_freq && win_newer);

                if admit_win_to_main {
                    // Promote Window victim logically into Main Probation without copying it,
                    // and reuse Main victim's physical VRAM slot for the incoming Window entry.
                    self.slots[win_idx].segment = CacheSegment::Probation;
                    let evicted = self.slots[main_idx].key.take();
                    if let Some(old_key) = evicted {
                        self.index.remove(&old_key);
                    }
                    self.slots[main_idx] = CacheSlot {
                        key: Some(incoming),
                        last_used_tick: now,
                        pin_count: 0,
                        segment: CacheSegment::Window,
                    };
                    self.index.insert(incoming, main_idx);
                    Some((main_idx, evicted))
                } else {
                    // Reject cold candidate from Main: evict Window victim in-place, preserving Main hot experts.
                    let evicted = self.slots[win_idx].key.take();
                    if let Some(old_key) = evicted {
                        self.index.remove(&old_key);
                    }
                    self.slots[win_idx] = CacheSlot {
                        key: Some(incoming),
                        last_used_tick: now,
                        pin_count: 0,
                        segment: CacheSegment::Window,
                    };
                    self.index.insert(incoming, win_idx);
                    Some((win_idx, evicted))
                }
            }
            (Some(win_idx), None) => {
                // All Main slots are pinned; cycle only inside unpinned Window.
                let evicted = self.slots[win_idx].key.take();
                if let Some(old_key) = evicted {
                    self.index.remove(&old_key);
                }
                self.slots[win_idx] = CacheSlot {
                    key: Some(incoming),
                    last_used_tick: now,
                    pin_count: 0,
                    segment: CacheSegment::Window,
                };
                self.index.insert(incoming, win_idx);
                Some((win_idx, evicted))
            }
            (None, Some(main_idx)) => {
                // All Window slots are pinned; apply TinyLFU filter directly against unpinned Main victim.
                let main_key = self.slots[main_idx].key?;
                let in_freq = self.sketch.estimate(incoming);
                let main_freq = self.sketch.estimate(main_key);
                let main_is_probation = self.slots[main_idx].segment == CacheSegment::Probation;
                if in_freq > main_freq || (main_is_probation && in_freq >= main_freq) {
                    let evicted = self.slots[main_idx].key.take();
                    if let Some(old_key) = evicted {
                        self.index.remove(&old_key);
                    }
                    self.slots[main_idx] = CacheSlot {
                        key: Some(incoming),
                        last_used_tick: now,
                        pin_count: 0,
                        segment: CacheSegment::Probation,
                    };
                    self.index.insert(incoming, main_idx);
                    Some((main_idx, evicted))
                } else {
                    None
                }
            }
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDeviceInfo;
    use prism_protocol::{AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec};

    use crate::placement::config::ModelArchConfig;
    use crate::placement::solver::{PlacementOptions, VramSafetyProfile, solve_placement_with_host_memory};
    use crate::placement::arbitrator::HostMemorySnapshot;

    use super::*;

    #[test]
    fn pinned_slots_cannot_be_evicted_across_overlapping_steps_until_release() {
        let mut pool = ExpertCachePool::with_expert_bytes(3, 1024);

        // Step 1 pins (0, 1) and (0, 2) across async H2D copy + kernel execution
        let (r1, h1) = pool.resolve_topk_pinned(0, &[1, 2]);
        assert!(matches!(r1[0], ExpertResidency::Promoted { .. }));
        assert!(matches!(r1[1], ExpertResidency::Promoted { .. }));
        assert_eq!(pool.pinned_slot_count(), 2);

        // Overlapping Step 2 shares (0, 2) and loads (0, 3); all 3 slots are now pinned!
        let (r2, h2) = pool.resolve_topk_pinned(0, &[2, 3]);
        assert!(matches!(r2[0], ExpertResidency::VramHit { .. }));
        assert!(matches!(r2[1], ExpertResidency::Promoted { evicted: None, .. }));
        assert_eq!(pool.pinned_slot_count(), 3);

        // Overlapping Step 3 arrives while Step 1 & Step 2 are still in flight:
        // ZERO pinned experts can be evicted, so (0, 99) must fall back to PinnedZeroCopy!
        let (r3, h3) = pool.resolve_topk_pinned(0, &[99]);
        assert_eq!(r3, vec![ExpertResidency::PinnedZeroCopy]);
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 1 }));
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 2 }));
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 3 }));
        assert_eq!(pool.cold_read_bytes_total(), 4096);

        // Releasing Step 1 unpins (0, 1), while (0, 2) stays pinned because Step 2 is still in flight!
        pool.release_step_pins(h1);
        assert_eq!(pool.pinned_slot_count(), 2);

        // Step 4 can now evict unpinned (0, 1), NEVER touching still-pinned (0, 2) or (0, 3)!
        let (r4, h4) = pool.resolve_topk_pinned(0, &[4]);
        assert!(matches!(
            r4[0],
            ExpertResidency::Promoted {
                evicted: Some(ExpertKey { layer_idx: 0, expert_id: 1 }),
                ..
            }
        ));
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 2 }));
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 3 }));

        pool.release_step_pins(h2);
        pool.release_step_pins(h3);
        pool.release_step_pins(h4);
        assert_eq!(pool.pinned_slot_count(), 0);
    }

    #[test]
    fn wtinylfu_protects_hot_experts_from_cold_scan_burst() {
        let mut pool = ExpertCachePool::with_expert_bytes(10, 4096);

        // Warm 9 hot experts (ids 0..9) repeatedly so Count-Min Sketch establishes high frequency
        for _ in 0..6 {
            let h = pool.resolve_topk_pinned(0, &[0, 1, 2, 3, 4, 5, 6, 7, 8]).1;
            pool.release_step_pins(h);
        }
        // Admit 10th entry into the Window slot so all 9 hot experts sit in Main
        let (_, init_w) = pool.resolve_topk_pinned(0, &[999]);
        pool.release_step_pins(init_w);
        assert_eq!(pool.resident_count(), 10);

        // Stream a 100-item one-shot cold scan burst (ids 1000..1100)
        for cold_id in 1000..1100u16 {
            let (_, h) = pool.resolve_topk_pinned(0, &[cold_id]);
            pool.release_step_pins(h);
        }

        // All 9 hot experts must remain 100% resident in VRAM despite the 100-item cold burst!
        for hot_id in 0..9u16 {
            assert!(
                pool.contains(ExpertKey {
                    layer_idx: 0,
                    expert_id: hot_id,
                }),
                "W-TinyLFU failed to protect hot expert {hot_id} against cold scan burst"
            );
        }
    }

    #[test]
    fn cms_aging_halves_stale_frequencies_and_phase_routing_with_telemetry_feedback_works()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut cms = CountMinSketch4::new(16);
        let stale_key = ExpertKey {
            layer_idx: 0,
            expert_id: 1,
        };
        for _ in 0..12 {
            cms.increment(stale_key);
        }
        assert_eq!(cms.estimate(stale_key), 12);
        // Trigger reset_threshold (16 * 10 = 160 increments) on other keys to force periodic halving
        for i in 2..200u16 {
            cms.increment(ExpertKey {
                layer_idx: 1,
                expert_id: i,
            });
        }
        assert!(
            cms.estimate(stale_key) < 12,
            "Count-Min Sketch must age stale counts via periodic halving"
        );

        let mut pool = ExpertCachePool::with_expert_bytes(4, 1024 * 1024);
        assert_eq!(
            pool.route_cold_experts(ColdExpertPhase::Decode, 1, true, false),
            ColdExpertExecutionMode::CpuSimdInPlace
        );
        assert_eq!(
            pool.route_cold_experts(ColdExpertPhase::Prefill, 16, true, false),
            ColdExpertExecutionMode::GpuBatchDma
        );

        // Simulate low-hit thrash misses so hit_rate_ema falls and cold_read_bytes accumulates
        for id in 0..20u16 {
            let (_, h) = pool.resolve_topk_pinned(0, &[id]);
            pool.release_step_pins(h);
        }
        assert!(pool.cold_read_bytes_total() > 0);
        assert!(pool.hit_rate_ema().is_some_and(|ema| ema < 0.25));
        assert_eq!(pool.prefetch_depth(), 0);

        let moe_json = r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 1408,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128
        }"#;
        let arch = ModelArchConfig::from_json_str(moe_json)?;
        let gib = 1024 * 1024 * 1024_u64;
        let rtx = HalDeviceInfo {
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
        };
        let hw = HardwareConfig {
            moe_pinned_gb: Some(24),
            ..HardwareConfig::default()
        };
        let spec = ModelSpec {
            id: "moe".to_owned(),
            aliases: Vec::new(),
            path: "logical://moe".to_owned(),
            task: Default::default(),
            quantization: Default::default(),
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: Default::default(),
            max_context_len: 4096,
            sla_min_kv_tokens: 4096,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let mut decision = solve_placement_with_host_memory(
            &rtx,
            &hw,
            &spec,
            &arch,
            PlacementOptions {
                allow_degraded_offload: true,
                platform_override: Some(VramSafetyProfile::WindowsWddm),
            },
            HostMemorySnapshot {
                total_ram_bytes: 64 * gib,
                free_ram_bytes: 48 * gib,
                is_windows: true,
            },
            None,
        );
        pool.calibrate_placement(&mut decision, 45.0);
        assert_eq!(decision.measured_cold_read_bytes, pool.cold_read_bytes_total());
        assert_eq!(decision.prefetch_depth, 0);
        Ok(())
    }

    #[test]
    fn expert_cache_pressure_shrink_protects_hot_and_pinned_slots_and_restores_backfill() {
        let mut pool = ExpertCachePool::with_expert_bytes(8, 4096);

        // Warm hot experts 1 and 2 heavily so they promote to Protected with high frequency
        for _ in 0..5 {
            let (_, h) = pool.resolve_topk_pinned(0, &[1, 2]);
            pool.release_step_pins(h);
        }
        // Populate remaining 6 slots with cold one-shot experts 10..16
        for id in 10..16u16 {
            let (_, h) = pool.resolve_topk_pinned(0, &[id]);
            pool.release_step_pins(h);
        }
        assert_eq!(pool.resident_count(), 8);
        assert_eq!(pool.resident_bytes(), 8 * 4096);

        // Pin cold expert 10 in an active in-flight step
        let (_, pin_h) = pool.resolve_topk_pinned(0, &[10]);
        assert_eq!(pool.pinned_slot_count(), 1);

        // Apply 0.50 pressure ratio -> target 4 slots (16384 bytes), evicting 4 unpinned cold experts
        let freed = pool.apply_memory_pressure_ratio(0.50);
        assert_eq!(freed, 4 * 4096);
        assert_eq!(pool.capacity(), 4);
        assert_eq!(pool.resident_count(), 4);
        assert_eq!(pool.resident_bytes(), 4 * 4096);
        // Both hot Protected experts and the pinned expert MUST survive!
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 1 }));
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 2 }));
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 10 }));

        // Trying to shrink to 0 while slot 10 is pinned leaves pinned slot 10 intact
        let freed2 = pool.shrink_to_budget_bytes(0);
        assert_eq!(freed2, 3 * 4096);
        assert_eq!(pool.resident_count(), 1);
        assert!(pool.contains(ExpertKey { layer_idx: 0, expert_id: 10 }));
        pool.release_step_pins(pin_h);

        // With active_capacity_slots == 0, new admissions fall back to PinnedZeroCopy
        let (zero_res, zero_h) = pool.resolve_topk_pinned(0, &[99]);
        assert_eq!(zero_res, vec![ExpertResidency::PinnedZeroCopy]);
        pool.release_step_pins(zero_h);

        // Restore full budget -> smooth backfill up to 8 slots works again!
        let restored = pool.restore_budget_bytes(8 * 4096);
        assert_eq!(restored, 8 * 4096);
        assert_eq!(pool.capacity(), 8);
        let (backfill, bh) = pool.resolve_topk_pinned(0, &[20, 21, 22]);
        assert!(
            backfill
                .iter()
                .all(|r| matches!(r, ExpertResidency::Promoted { .. }))
        );
        pool.release_step_pins(bh);
        assert_eq!(pool.resident_count(), 4);
    }
}
