//! Step/chunk-level GPU slot interleaving, priority arbitration, live `ContinuousBatchPlanner`
//! integration, and `< 10ms` cascading hardware cancellation for `MetalCausalGraph`.

mod planner;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use prism_hal::HalDevice;
use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::scheduler::{ChunkedPrefillConfig, RequestPriority};

use super::super::kv_prefix_pool::{GpuKvPrefixPool, MetalPrefixSnapshotSlots};

use self::planner::{
    PlannerKvConfig, PlannerRuntime, admit_planner_sequence, build_planner_runtime,
    clear_retained_slot_blocks, pick_unleased_slot, retain_slot_blocks_on_success,
    sync_snapshot_from_pool,
};

const CONDVAR_POLL_SLICE: Duration = Duration::from_millis(1);
const URGENT_CLEANUP_WAIT_CAP: Duration = Duration::from_millis(8);

/// Scheduling priority tier mapped from `EngineSubmitEnvelope::priority`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum StepPriority {
    Low = 0,
    #[default]
    Normal = 1,
    High = 2,
    Critical = 3,
}

impl StepPriority {
    #[must_use]
    pub const fn from_envelope(raw: i32) -> Self {
        if raw >= 10 {
            Self::Critical
        } else if raw > 0 {
            Self::High
        } else if raw < 0 {
            Self::Low
        } else {
            Self::Normal
        }
    }

    #[must_use]
    pub const fn to_request_priority(self) -> RequestPriority {
        match self {
            Self::Low => RequestPriority::Low,
            Self::Normal => RequestPriority::Normal,
            Self::High | Self::Critical => RequestPriority::High,
        }
    }
}

/// Snapshot of live multi-slot step interleaving and `ContinuousBatchPlanner` counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchRuntimeStats {
    pub kv_slot_count: usize,
    pub active_leased_slots: usize,
    pub interleaved_slot_switches: u64,
    pub planner_admissions_total: u64,
    pub planner_steps_committed: u64,
    pub cancelled_requests_total: u64,
}

#[derive(Debug, Clone, Copy)]
struct SlotWaiter {
    req_id: u64,
    priority: StepPriority,
    wait_seq: u64,
}

#[derive(Debug, Clone, Copy)]
struct StepWaiter {
    urgent_cleanup: bool,
    priority: StepPriority,
    wait_seq: u64,
}

struct CoordinatorState {
    next_req_id: u64,
    next_wait_seq: u64,
    leased_slots: Vec<Option<u64>>,
    needs_reset: Vec<bool>,
    needs_secure_reset: Vec<bool>,
    active_hw_slot: Option<usize>,
    slot_waiters: Vec<SlotWaiter>,
    step_holder: Option<u64>,
    waiting_steps: Vec<StepWaiter>,
    planner_runtime: Option<PlannerRuntime>,
    last_step_micros: BTreeMap<u64, u64>,
    stats: BatchRuntimeStats,
}

/// Coordinates exclusive slot ownership (microsecond lease/release) and step/chunk-level
/// priority GPU execution (`MetalStepArbiter`) across concurrent `MetalCausalGraph` requests.
pub(in super::super) struct MetalExecutionCoordinator {
    slot_count: usize,
    num_layers: usize,
    kv_dim: usize,
    gpu_paged_kv_active: bool,
    gpu_physical_blocks: usize,
    state: Mutex<CoordinatorState>,
    slot_cv: Condvar,
    step_cv: Condvar,
}

pub(in super::super) struct SlotLeaseArgs<'a> {
    pub(in super::super) model_id: &'a str,
    pub(in super::super) cache_salt: &'a str,
    pub(in super::super) prompt_tokens: &'a [u32],
    pub(in super::super) max_new_tokens: usize,
    pub(in super::super) priority: StepPriority,
    pub(in super::super) allow_reuse: bool,
    pub(in super::super) no_disk_cache: bool,
    pub(in super::super) check_stop_abort: bool,
    pub(in super::super) min_sliding_window: Option<usize>,
    pub(in super::super) device: &'a HalDevice,
    pub(in super::super) max_seq_len: usize,
    pub(in super::super) prefill_config: ChunkedPrefillConfig,
    pub(in super::super) metal_kv_prefix: &'a Mutex<GpuKvPrefixPool>,
    pub(in super::super) cancel: &'a AtomicBool,
    pub(in super::super) stop_abort: Option<&'a AtomicBool>,
}

/// RAII lease on one physical GPU KV cache slot `[0..kv_slot_count)`.
/// Automatically returns the slot lease and cleans up planner state if dropped before release.
pub(in super::super) struct OneshotSlotLeaseArgs<'a> {
    pub(in super::super) cache_salt: &'a str,
    pub(in super::super) prompt_tokens: &'a [u32],
    pub(in super::super) priority: StepPriority,
    pub(in super::super) allow_reuse: bool,
    pub(in super::super) no_disk_cache: bool,
    pub(in super::super) metal_kv_prefix: &'a Mutex<GpuKvPrefixPool>,
    pub(in super::super) cancel: &'a AtomicBool,
}

pub(in super::super) struct SlotLeaseGuard<'a> {
    coordinator: &'a MetalExecutionCoordinator,
    pub(in super::super) req_id: u64,
    pub(in super::super) slot_idx: usize,
    pub(in super::super) no_disk_cache: bool,
    pub(in super::super) slot_dirtied: bool,
    pub(in super::super) paged_prefix_hit_tokens: usize,
    oneshot: bool,
    released: bool,
}

impl Drop for SlotLeaseGuard<'_> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.coordinator.release_slot_inner(
            self.req_id,
            self.slot_idx,
            self.slot_dirtied,
            self.no_disk_cache && self.slot_dirtied,
            self.oneshot,
        );
    }
}

/// RAII permit granting exclusive step/chunk access to `MetalCausalGraph` on `slot_idx`.
pub(in super::super) struct StepPermit<'a> {
    coordinator: &'a MetalExecutionCoordinator,
    req_id: u64,
}

impl Drop for StepPermit<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.coordinator.state.lock()
            && state.step_holder == Some(self.req_id)
        {
            state.step_holder = None;
        }
        self.coordinator.step_cv.notify_all();
    }
}

pub(in super::super) struct StepAcquireArgs<'a> {
    pub(in super::super) req_id: u64,
    pub(in super::super) slot_idx: usize,
    pub(in super::super) priority: StepPriority,
    pub(in super::super) urgent_cleanup: bool,
    pub(in super::super) check_stop_abort: bool,
    pub(in super::super) graph: &'a MetalCausalGraph,
    pub(in super::super) metal_kv_prefix: &'a Mutex<GpuKvPrefixPool>,
    pub(in super::super) metal_prefix_snapshot: &'a RwLock<MetalPrefixSnapshotSlots>,
    pub(in super::super) cancel: &'a AtomicBool,
    pub(in super::super) stop_abort: Option<&'a AtomicBool>,
}

fn is_aborted(cancel: &AtomicBool, stop_abort: Option<&AtomicBool>, check_stop: bool) -> bool {
    cancel.load(Ordering::Acquire)
        || (check_stop && stop_abort.is_some_and(|s| s.load(Ordering::Acquire)))
}

impl MetalExecutionCoordinator {
    #[cfg(all(test, target_os = "macos"))]
    #[must_use]
    pub(in super::super) fn new(slot_count: usize) -> Self {
        Self::new_with_paged_kv(slot_count, 1, 1, false, 0)
    }

    #[must_use]
    pub(in super::super) fn new_with_paged_kv(
        slot_count: usize,
        num_layers: usize,
        kv_dim: usize,
        gpu_paged_kv_active: bool,
        gpu_physical_blocks: usize,
    ) -> Self {
        let slots = if gpu_paged_kv_active && gpu_physical_blocks > 0 {
            slot_count.clamp(1, prism_hal::metal_graph::PRISM_MAX_PAGED_SEQS as usize)
        } else {
            slot_count.max(1)
        };
        Self {
            slot_count: slots,
            num_layers: num_layers.max(1),
            kv_dim: kv_dim.max(1),
            gpu_paged_kv_active,
            gpu_physical_blocks,
            state: Mutex::new(CoordinatorState {
                next_req_id: 1,
                next_wait_seq: 1,
                leased_slots: vec![None; slots],
                needs_reset: vec![false; slots],
                needs_secure_reset: vec![false; slots],
                active_hw_slot: None,
                slot_waiters: Vec::new(),
                step_holder: None,
                waiting_steps: Vec::new(),
                planner_runtime: None,
                last_step_micros: BTreeMap::new(),
                stats: BatchRuntimeStats {
                    kv_slot_count: slots,
                    ..Default::default()
                },
            }),
            slot_cv: Condvar::new(),
            step_cv: Condvar::new(),
        }
    }

    #[must_use]
    pub(in super::super) fn snapshot_stats(&self) -> BatchRuntimeStats {
        let Ok(state) = self.state.lock() else {
            return BatchRuntimeStats {
                kv_slot_count: self.slot_count,
                ..Default::default()
            };
        };
        let mut stats = state.stats;
        stats.active_leased_slots = state.leased_slots.iter().flatten().count();
        stats
    }

    /// Returns a point-in-time boolean mask indicating which hardware KV slots are actively leased.
    pub(in super::super) fn leased_slot_mask(&self) -> Vec<bool> {
        let Ok(state) = self.state.lock() else {
            return vec![false; self.slot_count];
        };
        state.leased_slots.iter().map(Option::is_some).collect()
    }

    pub(in super::super) fn record_cancelled(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.stats.cancelled_requests_total =
                state.stats.cancelled_requests_total.saturating_add(1);
        }
    }

    pub(in super::super) fn record_active_hw_slot(&self, slot_idx: Option<usize>) {
        if let Ok(mut state) = self.state.lock() {
            if let Some(slot) = slot_idx
                && state.active_hw_slot.is_some_and(|prev| prev != slot)
            {
                state.stats.interleaved_slot_switches =
                    state.stats.interleaved_slot_switches.saturating_add(1);
            }
            state.active_hw_slot = slot_idx;
        }
    }

    /// Acquires an exclusive logical slot lease `[0..kv_slot_count)` and registers the request
    /// in the live `ContinuousBatchPlanner`. Respects cancellation within `<= 1ms`.
    pub(in super::super) fn acquire_slot_lease<'a>(
        &'a self,
        args: SlotLeaseArgs<'_>,
    ) -> Result<SlotLeaseGuard<'a>, InferError> {
        if is_aborted(args.cancel, args.stop_abort, args.check_stop_abort) {
            self.record_cancelled();
            return Err(InferError::Cancelled);
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal coordinator lock poisoned".to_owned()))?;
        if state.planner_runtime.is_none() {
            state.planner_runtime = Some(build_planner_runtime(
                PlannerKvConfig {
                    max_seqs: self.slot_count,
                    max_seq_len: args.max_seq_len,
                    num_layers: self.num_layers,
                    kv_dim: self.kv_dim,
                    gpu_paged_kv_active: self.gpu_paged_kv_active,
                    gpu_physical_blocks: self.gpu_physical_blocks,
                    prefill_config: args.prefill_config.clone(),
                },
                args.device,
            )?);
        }

        let req_id = state.next_req_id;
        state.next_req_id = state.next_req_id.saturating_add(1);
        let wait_seq = state.next_wait_seq;
        state.next_wait_seq = state.next_wait_seq.saturating_add(1);
        state.slot_waiters.push(SlotWaiter {
            req_id,
            priority: args.priority,
            wait_seq,
        });

        loop {
            if is_aborted(args.cancel, args.stop_abort, args.check_stop_abort) {
                state.slot_waiters.retain(|w| w.req_id != req_id);
                state.stats.cancelled_requests_total =
                    state.stats.cancelled_requests_total.saturating_add(1);
                self.slot_cv.notify_all();
                return Err(InferError::Cancelled);
            }
            let has_free_slot = state.leased_slots.iter().any(Option::is_none);
            let best_idx = state
                .slot_waiters
                .iter()
                .enumerate()
                .max_by_key(|(_, w)| (w.priority, Reverse(w.wait_seq)))
                .map(|(idx, _)| idx);
            if has_free_slot && best_idx.is_some_and(|idx| state.slot_waiters[idx].req_id == req_id) {
                if let Some(idx) = best_idx {
                    state.slot_waiters.swap_remove(idx);
                }
                break;
            }
            if has_free_slot {
                self.slot_cv.notify_all();
            }
            let (next_state, _) = self
                .slot_cv
                .wait_timeout(state, CONDVAR_POLL_SLICE)
                .map_err(|_| {
                    InferError::InvalidRequest("metal coordinator slot wait poisoned".to_owned())
                })?;
            state = next_state;
        }

        let match_min_swa = if self.gpu_paged_kv_active {
            None
        } else {
            args.min_sliding_window
        };
        let chosen_slot = {
            let prefix_guard = args.metal_kv_prefix.lock().map_err(|_| {
                InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned())
            })?;
            pick_unleased_slot(
                &prefix_guard,
                &state.leased_slots,
                args.cache_salt,
                args.prompt_tokens,
                match_min_swa,
                args.allow_reuse,
                args.no_disk_cache,
            )
        };
        state.leased_slots[chosen_slot] = Some(req_id);

        let leased_snapshot = state.leased_slots.clone();
        let mut paged_prefix_hit_tokens = 0usize;
        if let Some(rt) = state.planner_runtime.as_mut() {
            match admit_planner_sequence(rt, &leased_snapshot, chosen_slot, req_id, &args) {
                Ok(hit) => {
                    paged_prefix_hit_tokens = hit;
                }
                Err(err) => {
                    state.leased_slots[chosen_slot] = None;
                    self.slot_cv.notify_all();
                    return Err(err);
                }
            }
            state.stats.planner_admissions_total =
                state.stats.planner_admissions_total.saturating_add(1);
        }

        Ok(SlotLeaseGuard {
            coordinator: self,
            req_id,
            slot_idx: chosen_slot,
            no_disk_cache: args.no_disk_cache,
            slot_dirtied: false,
            paged_prefix_hit_tokens,
            oneshot: false,
            released: false,
        })
    }

    /// Lightweight slot lease for oneshot retrieval operations (embedding / rerank) that
    /// bypasses `ContinuousBatchPlanner` admission and Paged KV block allocation.
    pub(in super::super) fn acquire_oneshot_slot_lease<'a>(
        &'a self,
        args: OneshotSlotLeaseArgs<'_>,
    ) -> Result<SlotLeaseGuard<'a>, InferError> {
        if args.cancel.load(Ordering::Acquire) {
            self.record_cancelled();
            return Err(InferError::Cancelled);
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal coordinator lock poisoned".to_owned()))?;
        let req_id = state.next_req_id;
        state.next_req_id = state.next_req_id.saturating_add(1);
        let wait_seq = state.next_wait_seq;
        state.next_wait_seq = state.next_wait_seq.saturating_add(1);
        state.slot_waiters.push(SlotWaiter {
            req_id,
            priority: args.priority,
            wait_seq,
        });

        loop {
            if args.cancel.load(Ordering::Acquire) {
                state.slot_waiters.retain(|w| w.req_id != req_id);
                state.stats.cancelled_requests_total =
                    state.stats.cancelled_requests_total.saturating_add(1);
                self.slot_cv.notify_all();
                return Err(InferError::Cancelled);
            }
            let has_free_slot = state.leased_slots.iter().any(Option::is_none);
            let best_idx = state
                .slot_waiters
                .iter()
                .enumerate()
                .max_by_key(|(_, w)| (w.priority, Reverse(w.wait_seq)))
                .map(|(idx, _)| idx);
            if has_free_slot && best_idx.is_some_and(|idx| state.slot_waiters[idx].req_id == req_id) {
                if let Some(idx) = best_idx {
                    state.slot_waiters.swap_remove(idx);
                }
                break;
            }
            if has_free_slot {
                self.slot_cv.notify_all();
            }
            let (next_state, _) = self
                .slot_cv
                .wait_timeout(state, CONDVAR_POLL_SLICE)
                .map_err(|_| {
                    InferError::InvalidRequest("metal coordinator slot wait poisoned".to_owned())
                })?;
            state = next_state;
        }

        let chosen_slot = {
            let prefix_guard = args.metal_kv_prefix.lock().map_err(|_| {
                InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned())
            })?;
            pick_unleased_slot(
                &prefix_guard,
                &state.leased_slots,
                args.cache_salt,
                args.prompt_tokens,
                None,
                args.allow_reuse,
                args.no_disk_cache,
            )
        };
        state.leased_slots[chosen_slot] = Some(req_id);

        Ok(SlotLeaseGuard {
            coordinator: self,
            req_id,
            slot_idx: chosen_slot,
            no_disk_cache: args.no_disk_cache,
            slot_dirtied: false,
            paged_prefix_hit_tokens: 0,
            oneshot: true,
            released: false,
        })
    }

    /// Explicitly returns a slot lease, recording whether the hardware slot requires deferred reset.
    pub(in super::super) fn release_slot_lease(
        &self,
        mut lease: SlotLeaseGuard<'_>,
        needs_reset: bool,
        secure_zero: bool,
    ) {
        lease.released = true;
        self.release_slot_inner(
            lease.req_id,
            lease.slot_idx,
            needs_reset,
            secure_zero,
            lease.oneshot,
        );
    }

    /// Releases a completed reusable slot lease while retaining its Paged KV physical blocks
    /// for same-salt follow-up turns and cross-request CoW prefix sharing.
    pub(in super::super) fn release_slot_lease_retained(
        &self,
        mut lease: SlotLeaseGuard<'_>,
        cache_salt: String,
        kv_tokens: Vec<u32>,
    ) {
        lease.released = true;
        if let Ok(mut state) = self.state.lock() {
            state.last_step_micros.remove(&lease.req_id);
            if let Some(rt) = state.planner_runtime.as_mut() {
                retain_slot_blocks_on_success(
                    rt,
                    lease.slot_idx,
                    lease.req_id,
                    cache_salt,
                    kv_tokens,
                );
            }
            if state.leased_slots.get(lease.slot_idx).and_then(|v| *v) == Some(lease.req_id) {
                state.leased_slots[lease.slot_idx] = None;
            }
        }
        self.slot_cv.notify_all();
    }

    fn release_slot_inner(
        &self,
        req_id: u64,
        slot_idx: usize,
        needs_reset: bool,
        secure_zero: bool,
        oneshot: bool,
    ) {
        if let Ok(mut state) = self.state.lock() {
            state.last_step_micros.remove(&req_id);
            if !oneshot
                && let Some(rt) = state.planner_runtime.as_mut()
            {
                clear_retained_slot_blocks(rt, slot_idx, secure_zero);
                let _ = rt.planner.cancel_request(req_id, &mut rt.kv);
            }
            if state.leased_slots.get(slot_idx).and_then(|v| *v) == Some(req_id) {
                state.leased_slots[slot_idx] = None;
                if needs_reset {
                    state.needs_reset[slot_idx] = true;
                    state.needs_secure_reset[slot_idx] |= secure_zero;
                }
            }
        }
        self.slot_cv.notify_all();
    }

    /// Acquires exclusive step/chunk execution rights (`MetalStepArbiter`), ordered by
    /// `(urgent_cleanup, StepPriority, FIFO)`, waking on `Condvar` every `1ms` for cancellation.
    pub(in super::super) fn acquire_step_token<'a>(
        &'a self,
        args: StepAcquireArgs<'_>,
    ) -> Result<StepPermit<'a>, InferError> {
        self.acquire_step_token_with_timeout(args, None)
            .and_then(|opt| opt.ok_or(InferError::Cancelled))
    }

    /// Attempts an urgent step permit (e.g. confidential cancel scrubbing) bounded by `timeout`.
    pub(in super::super) fn try_acquire_urgent_cleanup_step<'a>(
        &'a self,
        args: StepAcquireArgs<'_>,
    ) -> Result<Option<StepPermit<'a>>, InferError> {
        self.acquire_step_token_with_timeout(args, Some(URGENT_CLEANUP_WAIT_CAP))
    }

    /// Immediately claims the GPU step token only when completely uncontended.
    pub(in super::super) fn try_acquire_step_immediate(
        &self,
        req_id: u64,
        slot_idx: usize,
        graph: &MetalCausalGraph,
    ) -> Option<StepPermit<'_>> {
        let Ok(mut state) = self.state.lock() else {
            return None;
        };
        if state.step_holder.is_some() || !state.waiting_steps.is_empty() {
            return None;
        }
        state.step_holder = Some(req_id);
        drop(state);

        let permit = StepPermit {
            coordinator: self,
            req_id,
        };
        let hw_slot_cap = graph.kv_slot_count() as usize;
        if (!self.gpu_paged_kv_active || slot_idx < hw_slot_cap)
            && graph.select_kv_slot(slot_idx as u32).is_err()
        {
            drop(permit);
            return None;
        }
        if let Ok(mut state) = self.state.lock() {
            let switched = state.active_hw_slot.is_some_and(|prev| prev != slot_idx);
            state.active_hw_slot = Some(slot_idx);
            if switched {
                state.stats.interleaved_slot_switches =
                    state.stats.interleaved_slot_switches.saturating_add(1);
            }
            state.needs_reset[slot_idx] = false;
            state.needs_secure_reset[slot_idx] = false;
        }
        Some(permit)
    }

    fn acquire_step_token_with_timeout<'a>(
        &'a self,
        args: StepAcquireArgs<'_>,
        timeout: Option<Duration>,
    ) -> Result<Option<StepPermit<'a>>, InferError> {
        if !args.urgent_cleanup && is_aborted(args.cancel, args.stop_abort, args.check_stop_abort) {
            return Err(InferError::Cancelled);
        }

        let started = Instant::now();
        let (switched_slot, reset_flags) = {
            let mut state = self.state.lock().map_err(|_| {
                InferError::InvalidRequest("metal coordinator step lock poisoned".to_owned())
            })?;
            let wait_seq = state.next_wait_seq;
            state.next_wait_seq = state.next_wait_seq.saturating_add(1);
            state.waiting_steps.push(StepWaiter {
                urgent_cleanup: args.urgent_cleanup,
                priority: args.priority,
                wait_seq,
            });

            loop {
                if !args.urgent_cleanup
                    && is_aborted(args.cancel, args.stop_abort, args.check_stop_abort)
                {
                    state.waiting_steps.retain(|w| w.wait_seq != wait_seq);
                    self.step_cv.notify_all();
                    return Err(InferError::Cancelled);
                }

                let best_idx = state
                    .waiting_steps
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, w)| (w.urgent_cleanup, w.priority, Reverse(w.wait_seq)))
                    .map(|(idx, _)| idx);

                if state.step_holder.is_none()
                    && best_idx.is_some_and(|idx| state.waiting_steps[idx].wait_seq == wait_seq)
                {
                    if let Some(idx) = best_idx {
                        state.waiting_steps.swap_remove(idx);
                    }
                    state.step_holder = Some(args.req_id);
                    break;
                }

                if let Some(cap) = timeout
                    && started.elapsed() >= cap
                {
                    state.waiting_steps.retain(|w| w.wait_seq != wait_seq);
                    self.step_cv.notify_all();
                    return Ok(None);
                }

                if state.step_holder.is_none() {
                    self.step_cv.notify_all();
                }

                let wait_slice = match timeout {
                    Some(cap) => cap.saturating_sub(started.elapsed()).min(CONDVAR_POLL_SLICE),
                    None => CONDVAR_POLL_SLICE,
                };
                if wait_slice.is_zero() {
                    state.waiting_steps.retain(|w| w.wait_seq != wait_seq);
                    self.step_cv.notify_all();
                    return Ok(None);
                }
                let (next_state, _) = self
                    .step_cv
                    .wait_timeout(state, wait_slice)
                    .map_err(|_| {
                        InferError::InvalidRequest("metal coordinator step wait poisoned".to_owned())
                    })?;
                state = next_state;
            }

            let switched = state
                .active_hw_slot
                .is_some_and(|prev| prev != args.slot_idx);
            let prev_hw = state.active_hw_slot;
            let reset_flags = if args.urgent_cleanup {
                (false, false)
            } else {
                (
                    state.needs_reset[args.slot_idx],
                    state.needs_secure_reset[args.slot_idx],
                )
            };
            (switched || prev_hw != Some(args.slot_idx), reset_flags)
        };

        let permit = StepPermit {
            coordinator: self,
            req_id: args.req_id,
        };
        let hw_slot_cap = args.graph.kv_slot_count() as usize;
        if !self.gpu_paged_kv_active || args.slot_idx < hw_slot_cap {
            if switched_slot || reset_flags.0 {
                args.graph.select_kv_slot(args.slot_idx as u32)?;
            }
            if reset_flags.0 {
                if let Ok(mut guard) = args.metal_kv_prefix.lock() {
                    guard.clear_slot(args.slot_idx);
                    sync_snapshot_from_pool(&guard, args.metal_prefix_snapshot);
                }
                args.graph
                    .reset_kv_slot(args.slot_idx as u32, reset_flags.1)?;
            }
        }
        if switched_slot || reset_flags.0 || args.urgent_cleanup {
            let mut state = self.state.lock().map_err(|_| {
                InferError::InvalidRequest("metal coordinator step lock poisoned".to_owned())
            })?;
            if switched_slot {
                if state.active_hw_slot.is_some_and(|prev| prev != args.slot_idx) {
                    state.stats.interleaved_slot_switches =
                        state.stats.interleaved_slot_switches.saturating_add(1);
                }
                state.active_hw_slot = Some(args.slot_idx);
            }
            if reset_flags.0 || args.urgent_cleanup {
                state.needs_reset[args.slot_idx] = false;
                state.needs_secure_reset[args.slot_idx] = false;
            }
        }
        Ok(Some(permit))
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn acquire_step_preserves_reset_flags_when_ffi_select_or_reset_fails()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_hal::metal_graph::{
            METAL_ACT_SWIGLU, METAL_QUANT_W8, MetalCausalGraph, MetalGraphConfig,
            MetalGraphLayerRef, MetalLayerKindRef, MetalWeightRef,
        };
        use prism_protocol::AccelBackend;

        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if dev.backend() != AccelBackend::Metal {
            return Ok(());
        }
        let vocab_size = 16usize;
        let hidden_size = 64usize;
        let inter_size = 64usize;
        let head_dim = 16usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let group_size = 64usize;
        let embed = vec![0.01f32; vocab_size * hidden_size];
        let norm_ones = vec![1.0f32; hidden_size];
        let q_w8 = vec![1i8; hidden_size * hidden_size];
        let q_s = vec![0.02f32; hidden_size];
        let kv_w8 = vec![1i8; (num_kv_heads * head_dim) * hidden_size];
        let kv_s = vec![0.02f32; num_kv_heads * head_dim];
        let mlp_w8 = vec![1i8; inter_size * hidden_size];
        let mlp_s = vec![0.02f32; inter_size];
        let layers = [MetalGraphLayerRef {
            input_norm: &norm_ones,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::W8(&q_w8, &q_s),
                q_b: None,
                k: MetalWeightRef::W8(&kv_w8, &kv_s),
                k_b: None,
                v: MetalWeightRef::W8(&kv_w8, &kv_s),
                v_b: None,
                o: MetalWeightRef::W8(&q_w8, &q_s),
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                partial_rotary_dim: None,
                rope_theta: 100.0,
            },
            post_attn_norm: &norm_ones,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: inter_size as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::W8(&mlp_w8, &mlp_s)),
            up: Some(MetalWeightRef::W8(&mlp_w8, &mlp_s)),
            down: Some(MetalWeightRef::W8(&mlp_w8, &mlp_s)),
            gemma4_moe: None,
            gemma4_ple: None,
        }];
        let graph = MetalCausalGraph::create_for_device(
            &dev,
            MetalGraphConfig {
                vocab_size,
                hidden_size,
                intermediate_size: inter_size,
                num_layers: 1,
                num_q_heads,
                num_kv_heads,
                head_dim,
                max_seq_len: 32,
                group_size,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 100.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                embed_scale: 1.0,
                rope_attn_factor: 1.0,
                kv_slot_count: 1,
                ..Default::default()
            },
            &embed,
            &norm_ones,
            None,
            &layers,
        )?;
        let out_of_range_slot = graph.kv_slot_count() as usize;
        let coordinator = MetalExecutionCoordinator::new(out_of_range_slot + 1);
        let prefix_pool = Mutex::new(GpuKvPrefixPool::new(out_of_range_slot + 1));
        let prefix_snap = RwLock::new(vec![None; out_of_range_slot + 1]);
        let cancel = AtomicBool::new(false);

        if let Ok(mut st) = coordinator.state.lock() {
            st.needs_reset[out_of_range_slot] = true;
            st.needs_secure_reset[out_of_range_slot] = true;
        }
        let err = coordinator.acquire_step_token(StepAcquireArgs {
            req_id: 42,
            slot_idx: out_of_range_slot,
            priority: StepPriority::Normal,
            urgent_cleanup: false,
            check_stop_abort: false,
            graph: &graph,
            metal_kv_prefix: &prefix_pool,
            metal_prefix_snapshot: &prefix_snap,
            cancel: &cancel,
            stop_abort: None,
        });
        assert!(err.is_err());

        let st = coordinator
            .state
            .lock()
            .map_err(|_| "coordinator lock poisoned")?;
        assert!(st.needs_reset[out_of_range_slot]);
        assert!(st.needs_secure_reset[out_of_range_slot]);
        assert!(st.step_holder.is_none());
        drop(st);

        // Slot 0 remains acquirable with no leaked step_holder.
        let permit = coordinator.acquire_step_token(StepAcquireArgs {
            req_id: 43,
            slot_idx: 0,
            priority: StepPriority::Normal,
            urgent_cleanup: false,
            check_stop_abort: false,
            graph: &graph,
            metal_kv_prefix: &prefix_pool,
            metal_prefix_snapshot: &prefix_snap,
            cancel: &cancel,
            stop_abort: None,
        })?;
        drop(permit);
        Ok(())
    }
}
