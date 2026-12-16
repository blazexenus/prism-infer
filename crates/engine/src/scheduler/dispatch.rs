//! Production Priority + Prefix-Aware Async Request Dispatcher (`LpmDispatchQueue`).
//!
//! Combines `LpmWaitQueue` (LPM prefix clustering + priority bucketing + anti-starvation aging),
//! `PreemptionPolicy` (dynamic watermark hysteresis protecting High-priority requests under memory
//! pressure), bounded waiting capacity (`429 TooManyRequests`), and `tokio::sync::oneshot`
//! zero-poll wakeup with RAII cancellation cleanup and zero permit leaks.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::Serialize;
use tokio::sync::oneshot;

use crate::error::InferError;
use crate::scheduler::core::{
    ActiveSequenceInfo, DEFAULT_AGING_THRESHOLD_STEPS, LpmWaitQueue, PreemptionPlan,
    PreemptionPolicy, QueuedRequest, RequestPriority,
};
use crate::scheduler::kv_pool::KV_BLOCK_SIZE;
use crate::scheduler::radix::RadixPrefixCache;

const DEFAULT_ESTIMATED_DECODE_TOKENS: usize = 128;

/// Admission request descriptor submitted to [`LpmDispatchQueue::acquire`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LpmDispatchRequest {
    pub priority: RequestPriority,
    pub cache_salt: String,
    pub model_id: String,
    pub prompt_tokens: Vec<u32>,
    pub no_disk_cache: bool,
}

/// Point-in-time telemetry snapshot of [`LpmDispatchQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LpmDispatchSnapshot {
    pub max_concurrency: usize,
    pub active_slots: usize,
    pub available_slots: usize,
    pub waiting_requests: usize,
    pub max_waiting_requests: usize,
    pub dispatched_total: u64,
    pub prefix_clustered_dispatches: u64,
    pub admission_paused: bool,
    pub preemption_events: u64,
}

/// A live, nonblocking cache probe bound to the exact model used for generation.
pub trait PrefixLookup: Send + Sync {
    fn matched_tokens(&self, radix: &RadixPrefixCache, request: &QueuedRequest) -> usize;
}

struct WaiterEntry {
    lookup: Option<Arc<dyn PrefixLookup>>,
    priority: RequestPriority,
    model_max_in_flight: Option<usize>,
    tx: oneshot::Sender<LpmDispatchPermit>,
}

struct PendingWake {
    request_id: u64,
    tx: oneshot::Sender<LpmDispatchPermit>,
    permit: LpmDispatchPermit,
    counted_dispatch: bool,
    counted_cluster: bool,
}

struct LpmDispatchState {
    wait_queue: LpmWaitQueue,
    paused_low: Vec<QueuedRequest>,
    waiters: HashMap<u64, WaiterEntry>,
    active_sequences: HashMap<u64, ActiveSequenceInfo>,
    active_models: HashMap<u64, String>,
    active_by_model: HashMap<String, usize>,
    reclaim: HashSet<u64>,
    kv_bytes: HashMap<u64, u64>,
    preemption: PreemptionPolicy,
    active_slots: usize,
    scheduler_step: u64,
    admitted_seq: u64,
    dispatched_total: u64,
    prefix_clustered_dispatches: u64,
    preemption_events: u64,
}

struct LpmDispatchInner {
    max_concurrency: usize,
    max_waiting_requests: usize,
    aging_threshold_steps: u64,
    next_request_id: AtomicU64,
    radix: Option<Arc<RadixPrefixCache>>,
    state: Mutex<LpmDispatchState>,
}

impl std::fmt::Debug for LpmDispatchInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LpmDispatchInner")
            .field("max_concurrency", &self.max_concurrency)
            .field("max_waiting_requests", &self.max_waiting_requests)
            .finish_non_exhaustive()
    }
}

impl LpmDispatchInner {
    fn lock_state(&self) -> MutexGuard<'_, LpmDispatchState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn alloc_request_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::Relaxed)
    }

    fn sweep_closed_waiters_locked(state: &mut LpmDispatchState) {
        let closed_ids: Vec<u64> = state
            .waiters
            .iter()
            .filter_map(|(&id, entry)| entry.tx.is_closed().then_some(id))
            .collect();
        for id in closed_ids {
            state.waiters.remove(&id);
            let _ = state.wait_queue.remove(id);
            state.paused_low.retain(|r| r.request_id != id);
        }
    }

    fn can_admit_model_locked(
        state: &LpmDispatchState,
        model_id: &str,
        model_max_in_flight: Option<usize>,
    ) -> bool {
        let Some(cap) = model_max_in_flight else {
            return true;
        };
        let active = state.active_by_model.get(model_id).copied().unwrap_or(0);
        active < cap.max(1)
    }

    fn waiter_can_admit_locked(state: &LpmDispatchState, request_id: u64, model_id: &str) -> bool {
        let cap = state
            .waiters
            .get(&request_id)
            .and_then(|w| w.model_max_in_flight);
        Self::can_admit_model_locked(state, model_id, cap)
    }

    fn release_active_slot_locked(state: &mut LpmDispatchState, request_id: u64) {
        state.active_slots = state.active_slots.saturating_sub(1);
        if let Some(model_id) = state.active_models.remove(&request_id)
            && let Some(count) = state.active_by_model.get_mut(&model_id)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.active_by_model.remove(&model_id);
            }
        }
        state.active_sequences.remove(&request_id);
        state.reclaim.remove(&request_id);
        state.kv_bytes.remove(&request_id);
    }

    fn record_admission_locked(
        self: &Arc<Self>,
        state: &mut LpmDispatchState,
        chosen: &QueuedRequest,
    ) -> (LpmDispatchPermit, bool) {
        let is_clustered = chosen.matched_prefix_len > 0;
        state.dispatched_total = state.dispatched_total.saturating_add(1);
        if is_clustered {
            state.prefix_clustered_dispatches = state.prefix_clustered_dispatches.saturating_add(1);
        }
        state.active_slots = state.active_slots.saturating_add(1);
        state
            .active_models
            .insert(chosen.request_id, chosen.model_id.clone());
        let model_active = state
            .active_by_model
            .entry(chosen.model_id.clone())
            .or_insert(0);
        *model_active = model_active.saturating_add(1);
        state.admitted_seq = state.admitted_seq.saturating_add(1);
        let blocks = chosen.prompt_tokens.len().div_ceil(KV_BLOCK_SIZE).max(1);
        state.active_sequences.insert(
            chosen.request_id,
            ActiveSequenceInfo {
                request_id: chosen.request_id,
                priority: chosen.priority,
                admitted_seq: state.admitted_seq,
                allocated_blocks: blocks,
                remaining_decode_tokens: DEFAULT_ESTIMATED_DECODE_TOKENS,
                no_disk_cache: chosen.no_disk_cache,
            },
        );
        let permit = LpmDispatchPermit {
            inner: Arc::clone(self),
            request_id: chosen.request_id,
            armed: true,
        };
        (permit, is_clustered)
    }

    fn collect_ready_wakes_locked(
        self: &Arc<Self>,
        state: &mut LpmDispatchState,
    ) -> VecDeque<PendingWake> {
        Self::sweep_closed_waiters_locked(state);
        if let Some(radix) = self.radix.as_deref() {
            for req in &mut state.wait_queue.pending {
                req.matched_prefix_len = match state.waiters.get(&req.request_id).and_then(|w| w.lookup.as_ref()) {
                    Some(probe) => probe.matched_tokens(radix, req),
                    None => radix.cached_prefix_len(&req.cache_salt, &req.model_id, "", &req.prompt_tokens, req.no_disk_cache),
                };
            }
        }
        let mut wakes = VecDeque::new();
        let mut deferred = Vec::new();
        while state.active_slots < self.max_concurrency && !state.wait_queue.is_empty() {
            // Keep capped-model waiters in queue without blocking other models or unlimited requests.
            let mut idx = 0;
            while idx < state.wait_queue.pending.len() {
                let req = &state.wait_queue.pending[idx];
                if Self::waiter_can_admit_locked(state, req.request_id, &req.model_id) {
                    idx += 1;
                } else {
                    deferred.push(state.wait_queue.pending.swap_remove(idx));
                }
            }
            if state.wait_queue.is_empty() {
                break;
            }
            state.scheduler_step = state.scheduler_step.saturating_add(1);
            let step = state.scheduler_step;
            let Some(chosen) = state.wait_queue.pop_next(step) else {
                break;
            };
            let Some(waiter) = state.waiters.remove(&chosen.request_id) else {
                continue;
            };
            if waiter.tx.is_closed() {
                continue;
            }
            let (permit, is_clustered) = self.record_admission_locked(state, &chosen);
            wakes.push_back(PendingWake {
                request_id: chosen.request_id,
                tx: waiter.tx,
                permit,
                counted_dispatch: true,
                counted_cluster: is_clustered,
            });
        }
        if !deferred.is_empty() {
            state.wait_queue.pending.extend(deferred);
        }
        wakes
    }

    fn deliver_wakes(self: &Arc<Self>, mut wakes: VecDeque<PendingWake>) {
        while let Some(wake) = wakes.pop_front() {
            if let Err(mut returned_permit) = wake.tx.send(wake.permit) {
                // Disarm before dropping so we never recurse across `Drop`.
                returned_permit.armed = false;
                let mut state = self.lock_state();
                Self::release_active_slot_locked(&mut state, wake.request_id);
                if wake.counted_dispatch {
                    state.dispatched_total = state.dispatched_total.saturating_sub(1);
                }
                if wake.counted_cluster {
                    state.prefix_clustered_dispatches =
                        state.prefix_clustered_dispatches.saturating_sub(1);
                }
                wakes.extend(self.collect_ready_wakes_locked(&mut state));
            }
        }
    }

    fn release_and_wake(self: &Arc<Self>, request_id: u64) {
        let wakes = {
            let mut state = self.lock_state();
            Self::release_active_slot_locked(&mut state, request_id);
            self.collect_ready_wakes_locked(&mut state)
        };
        if !wakes.is_empty() {
            self.deliver_wakes(wakes);
        }
    }

    fn remove_ticket(&self, request_id: u64) {
        let mut state = self.lock_state();
        state.waiters.remove(&request_id);
        let _ = state.wait_queue.remove(request_id);
        state.paused_low.retain(|r| r.request_id != request_id);
    }
}

struct WaitTicketGuard {
    inner: Arc<LpmDispatchInner>,
    request_id: u64,
    active: bool,
}

impl WaitTicketGuard {
    fn new(inner: Arc<LpmDispatchInner>, request_id: u64) -> Self {
        Self {
            inner,
            request_id,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }

    fn cancel_now(&mut self) {
        if self.active {
            self.active = false;
            self.inner.remove_ticket(self.request_id);
        }
    }
}

impl Drop for WaitTicketGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.inner.remove_ticket(self.request_id);
        }
    }
}

/// RAII dispatch permit owning one active execution slot.
///
/// Dropping this permit atomically frees the slot and wakes the next highest-scoring
/// waiter in [`LpmWaitQueue`].
#[derive(Debug)]
pub struct LpmDispatchPermit {
    inner: Arc<LpmDispatchInner>,
    request_id: u64,
    armed: bool,
}

/// Non-owning progress handle. Only the permit controls admission lifetime.
pub struct DecodeProgress {
    inner: Arc<LpmDispatchInner>,
    id: u64,
}

impl DecodeProgress {
    pub(crate) fn checkpoint(&self, allocated: usize, remaining: usize, bytes: u64) -> bool {
        let mut state = self.inner.lock_state();
        if let Some(active) = state.active_sequences.get_mut(&self.id) {
            active.allocated_blocks = allocated;
            active.remaining_decode_tokens = remaining;
            state.kv_bytes.insert(self.id, bytes);
        }
        state.reclaim.remove(&self.id)
    }

    /// Shed unused CPU KV capacity at a decode boundary and retain a block for
    /// speculative verification. Grow incrementally instead of restoring the whole allocation.
    pub(crate) fn cpu_step(
        &self, kv: &mut super::kv_pool::SequenceKvState, remaining: usize, max_seq: usize,
    ) -> usize {
        let reclaim = self.checkpoint(kv.total_allocated_blocks(), remaining, kv.used_bytes() as u64);
        let mut freed = 0;
        for layer in &mut kv.layers {
            if layer.kv_dim == 0 || layer.sliding_window.is_some() { continue; }
            if reclaim {
                freed += layer.shrink_free_blocks_to(1);
            }
            let required = layer.seq_len.saturating_add(KV_BLOCK_SIZE).min(max_seq);
            if layer.max_seq_len < required {
                layer.restore_max_seq_len(required.next_multiple_of(KV_BLOCK_SIZE).min(max_seq));
            }
        }
        if freed > 0 {
            tracing::info!(request_id = self.id, freed_bytes = freed, "released inactive CPU KV capacity");
        }
        freed
    }
}

impl LpmDispatchPermit {
    pub fn progress(&self) -> DecodeProgress {
        DecodeProgress { inner: Arc::clone(&self.inner), id: self.request_id }
    }

    /// Returns the monotonic request identifier assigned upon admission.
    #[must_use]
    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    /// Updates live block allocation and remaining decode token budget for watermark evaluation.
    pub fn update_sequence_stats(&self, allocated_blocks: usize, remaining_decode_tokens: usize) {
        let mut state = self.inner.lock_state();
        if let Some(info) = state.active_sequences.get_mut(&self.request_id) {
            info.allocated_blocks = allocated_blocks;
            info.remaining_decode_tokens = remaining_decode_tokens;
        }
    }
}

impl Drop for LpmDispatchPermit {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        self.inner.release_and_wake(self.request_id);
    }
}

/// Priority- and prefix-aware bounded async request dispatcher for `prism-engine`.
#[derive(Debug, Clone)]
pub struct LpmDispatchQueue {
    inner: Arc<LpmDispatchInner>,
}

impl LpmDispatchQueue {
    /// Creates a dispatcher with `max_concurrency` active slots and `max_waiting_requests` queue bound.
    #[must_use]
    pub fn new(max_concurrency: usize, max_waiting_requests: usize) -> Self {
        Self::with_options(
            max_concurrency,
            max_waiting_requests,
            DEFAULT_AGING_THRESHOLD_STEPS,
            PreemptionPolicy::default(),
        )
    }

    /// Creates a dispatcher with explicit aging interval and preemption policy.
    #[must_use]
    pub fn with_options(
        max_concurrency: usize,
        max_waiting_requests: usize,
        aging_threshold_steps: u64,
        preemption: PreemptionPolicy,
    ) -> Self {
        Self {
            inner: Arc::new(LpmDispatchInner {
                max_concurrency: max_concurrency.max(1),
                max_waiting_requests,
                aging_threshold_steps,
                next_request_id: AtomicU64::new(1),
                radix: None,
                state: Mutex::new(LpmDispatchState {
                    wait_queue: LpmWaitQueue::new(aging_threshold_steps),
                    paused_low: Vec::new(),
                    waiters: HashMap::new(),
                    active_sequences: HashMap::new(),
                    active_models: HashMap::new(),
                    active_by_model: HashMap::new(),
                    reclaim: HashSet::new(),
                    kv_bytes: HashMap::new(),
                    preemption,
                    active_slots: 0,
                    scheduler_step: 0,
                    admitted_seq: 0,
                    dispatched_total: 0,
                    prefix_clustered_dispatches: 0,
                    preemption_events: 0,
                }),
            }),
        }
    }

    /// Attaches a shared [`RadixPrefixCache`] so permit release refreshes prefix scores before popping.
    #[must_use]
    pub fn with_radix_cache(self, radix: Arc<RadixPrefixCache>) -> Self {
        let preemption = self.inner.lock_state().preemption.clone();
        Self {
            inner: Arc::new(LpmDispatchInner {
                max_concurrency: self.inner.max_concurrency,
                max_waiting_requests: self.inner.max_waiting_requests,
                aging_threshold_steps: self.inner.aging_threshold_steps,
                next_request_id: AtomicU64::new(
                    self.inner.next_request_id.load(Ordering::Relaxed),
                ),
                radix: Some(radix),
                state: Mutex::new(LpmDispatchState {
                    wait_queue: LpmWaitQueue::new(self.inner.aging_threshold_steps),
                    paused_low: Vec::new(),
                    waiters: HashMap::new(),
                    active_sequences: HashMap::new(),
                    active_models: HashMap::new(),
                    active_by_model: HashMap::new(),
                    reclaim: HashSet::new(),
                    kv_bytes: HashMap::new(),
                    preemption,
                    active_slots: 0,
                    scheduler_step: 0,
                    admitted_seq: 0,
                    dispatched_total: 0,
                    prefix_clustered_dispatches: 0,
                    preemption_events: 0,
                }),
            }),
        }
    }

    /// Acquires an execution slot, honoring priority, prefix clustering, preemption pause, and timeout.
    pub async fn acquire(
        &self,
        req: LpmDispatchRequest,
        radix: Option<&RadixPrefixCache>,
        timeout: Duration,
    ) -> Result<LpmDispatchPermit, InferError> {
        self.acquire_with_model_cap(req, radix, timeout, None, None)
            .await
    }

    pub async fn acquire_with_lookup(
        &self,
        req: LpmDispatchRequest,
        radix: Option<&RadixPrefixCache>,
        timeout: Duration,
        lookup: Option<Arc<dyn PrefixLookup>>,
    ) -> Result<LpmDispatchPermit, InferError> {
        self.acquire_with_model_cap(req, radix, timeout, lookup, None)
            .await
    }

    /// Acquires an execution slot while enforcing an optional per-model in-flight cap.
    pub async fn acquire_with_model_cap(
        &self,
        req: LpmDispatchRequest,
        radix: Option<&RadixPrefixCache>,
        timeout: Duration,
        lookup: Option<Arc<dyn PrefixLookup>>,
        model_max_in_flight: Option<usize>,
    ) -> Result<LpmDispatchPermit, InferError> {
        let model_max_in_flight = model_max_in_flight.map(|cap| cap.max(1));
        let (rx, request_id, wakes) = {
            let mut state = self.inner.lock_state();
            LpmDispatchInner::sweep_closed_waiters_locked(&mut state);
            let effective_radix = radix.or(self.inner.radix.as_deref());
            let paused_for_req =
                state.preemption.is_admission_paused() && req.priority == RequestPriority::Low;
            let request_id = self.inner.alloc_request_id();
            let can_admit_model = LpmDispatchInner::can_admit_model_locked(
                &state,
                &req.model_id,
                model_max_in_flight,
            );
            let has_eligible_waiter = state.wait_queue.pending.iter().any(|pending_req| {
                LpmDispatchInner::waiter_can_admit_locked(
                    &state,
                    pending_req.request_id,
                    &pending_req.model_id,
                )
            });

            // Fast-path: uncontended global & model slot, no eligible waiters ahead, and not paused for Low.
            if state.active_slots < self.inner.max_concurrency
                && can_admit_model
                && !has_eligible_waiter
                && !paused_for_req
            {
                state.scheduler_step = state.scheduler_step.saturating_add(1);
                let step = state.scheduler_step;
                let mut q_req = QueuedRequest {
                    request_id,
                    priority: req.priority,
                    cache_salt: req.cache_salt,
                    model_id: req.model_id,
                    prompt_tokens: req.prompt_tokens,
                    matched_prefix_len: 0,
                    enqueue_step: step,
                    no_disk_cache: req.no_disk_cache,
                };
                if let Some(r) = effective_radix {
                    q_req.matched_prefix_len = match lookup.as_ref() {
                        Some(probe) => probe.matched_tokens(r, &q_req),
                        None => r.cached_prefix_len(&q_req.cache_salt, &q_req.model_id, "", &q_req.prompt_tokens, q_req.no_disk_cache),
                    };
                }
                let held_ineligible = std::mem::take(&mut state.wait_queue.pending);
                state.wait_queue.push(q_req);
                let chosen = state.wait_queue.pop_next(step);
                state.wait_queue.pending = held_ineligible;
                if let Some(chosen) = chosen {
                    let (permit, _) = self.inner.record_admission_locked(&mut state, &chosen);
                    return Ok(permit);
                }
                return Err(InferError::InvalidRequest(
                    "dispatch fast-path failed to pop enqueued ticket".to_owned(),
                ));
            }

            let waiting = state.wait_queue.len().saturating_add(state.paused_low.len());
            if waiting >= self.inner.max_waiting_requests {
                return Err(InferError::TooManyRequests(format!(
                    "waiting queue full ({waiting}/{})",
                    self.inner.max_waiting_requests
                )));
            }

            let mut q_req = QueuedRequest {
                request_id,
                priority: req.priority,
                cache_salt: req.cache_salt,
                model_id: req.model_id,
                prompt_tokens: req.prompt_tokens,
                matched_prefix_len: 0,
                enqueue_step: state.scheduler_step,
                no_disk_cache: req.no_disk_cache,
            };
            if let Some(r) = effective_radix {
                q_req.matched_prefix_len = match lookup.as_ref() {
                    Some(probe) => probe.matched_tokens(r, &q_req),
                    None => r.cached_prefix_len(&q_req.cache_salt, &q_req.model_id, "", &q_req.prompt_tokens, q_req.no_disk_cache),
                };
            }
            let (tx, rx) = oneshot::channel();
            state.waiters.insert(
                request_id,
                WaiterEntry {
                    lookup,
                    priority: req.priority,
                    model_max_in_flight,
                    tx,
                },
            );

            if paused_for_req {
                state.paused_low.push(q_req);
                (rx, request_id, VecDeque::new())
            } else {
                state.wait_queue.push(q_req);
                let wakes = self.inner.collect_ready_wakes_locked(&mut state);
                (rx, request_id, wakes)
            }
        };

        if !wakes.is_empty() {
            self.inner.deliver_wakes(wakes);
        }

        // Declare `ticket_guard` BEFORE `rx` so dropping this future on external cancellation
        // drops `rx` first (releasing any already-sent permit outside any lock) then cleans up the ticket.
        let mut ticket_guard = WaitTicketGuard::new(Arc::clone(&self.inner), request_id);
        let mut rx = rx;
        match tokio::time::timeout(timeout, &mut rx).await {
            Ok(Ok(permit)) => {
                ticket_guard.disarm();
                Ok(permit)
            }
            Ok(Err(_)) => {
                ticket_guard.cancel_now();
                Err(InferError::TooManyRequests(
                    "dispatch waiter channel closed".to_owned(),
                ))
            }
            Err(_) => {
                drop(rx);
                ticket_guard.cancel_now();
                Err(InferError::TooManyRequests(format!(
                    "request queue timeout after {}ms",
                    timeout.as_millis()
                )))
            }
        }
    }

    /// Evaluates live KV memory pressure against [`PreemptionPolicy`] and updates admission pause state.
    pub fn evaluate_memory_pressure(
        &self,
        free_blocks: usize,
        total_blocks: usize,
        available_pinned_blocks: usize,
    ) -> PreemptionPlan {
        self.evaluate_pressure(free_blocks, total_blocks, available_pinned_blocks, None)
    }

    /// Convert physical KV sizes and pinned memory into the same units as the pool.
    pub fn evaluate_pool_pressure(
        &self, pool: &crate::placement::arbitrator::GranulePoolStats, pinned_bytes: u64,
    ) -> PreemptionPlan {
        let unit = pool.granule_bytes.max(1);
        self.evaluate_pressure(
            pool.free_granules, pool.effective_ceiling_granules,
            (pinned_bytes / unit) as usize, Some(unit),
        )
    }

    fn evaluate_pressure(
        &self, free_blocks: usize, total_blocks: usize, available_pinned_blocks: usize,
        bytes_per_unit: Option<u64>,
    ) -> PreemptionPlan {
        let (plan, wakes) = {
            let mut state = self.inner.lock_state();
            let was_paused = state.preemption.is_admission_paused();
            let active: Vec<ActiveSequenceInfo> = state.active_sequences.values().copied()
                .map(|mut seq| {
                    if let Some(unit) = bytes_per_unit {
                        let bytes = state.kv_bytes.get(&seq.request_id).copied().unwrap_or(0);
                        seq.allocated_blocks = bytes.div_ceil(unit) as usize;
                    }
                    seq
                }).collect();
            let plan = state.preemption.evaluate(
                free_blocks,
                total_blocks,
                available_pinned_blocks,
                &active,
            );
            // In-flight generation owns its KV. The supervisor only posts requests,
            // and decode workers reclaim inactive tails at their next safe boundary.
            if plan.admission_paused {
                state.reclaim.extend(plan.victims.iter().map(|victim| victim.request_id));
            } else {
                state.reclaim.clear();
            }
            if !plan.victims.is_empty() || (!was_paused && plan.admission_paused) {
                state.preemption_events = state.preemption_events.saturating_add(1);
            }

            let wakes = if !was_paused && plan.admission_paused {
                let low_ids: Vec<u64> = state
                    .active_low_waiter_ids_in_queue();
                for id in low_ids {
                    if let Some(req) = state.wait_queue.remove(id) {
                        state.paused_low.push(req);
                    }
                }
                VecDeque::new()
            } else if was_paused && !plan.admission_paused {
                let resumed = std::mem::take(&mut state.paused_low);
                for req in resumed {
                    state.wait_queue.push(req);
                }
                self.inner.collect_ready_wakes_locked(&mut state)
            } else {
                VecDeque::new()
            };
            (plan, wakes)
        };
        if !wakes.is_empty() {
            self.inner.deliver_wakes(wakes);
        }
        plan
    }

    /// Returns a point-in-time snapshot of slots, queue depth, clustering, and preemption counters.
    #[must_use]
    pub fn snapshot(&self) -> LpmDispatchSnapshot {
        let state = self.inner.lock_state();
        let waiting = state.wait_queue.len().saturating_add(state.paused_low.len());
        LpmDispatchSnapshot {
            max_concurrency: self.inner.max_concurrency,
            active_slots: state.active_slots,
            available_slots: self.inner.max_concurrency.saturating_sub(state.active_slots),
            waiting_requests: waiting,
            max_waiting_requests: self.inner.max_waiting_requests,
            dispatched_total: state.dispatched_total,
            prefix_clustered_dispatches: state.prefix_clustered_dispatches,
            admission_paused: state.preemption.is_admission_paused(),
            preemption_events: state.preemption_events,
        }
    }

    /// Returns the number of currently available concurrency slots.
    #[must_use]
    pub fn available_permits(&self) -> usize {
        let state = self.inner.lock_state();
        self.inner.max_concurrency.saturating_sub(state.active_slots)
    }

    /// Returns the number of requests currently waiting in the queue (including paused Low requests).
    #[must_use]
    pub fn current_waiting(&self) -> usize {
        let state = self.inner.lock_state();
        state.wait_queue.len().saturating_add(state.paused_low.len())
    }
}

impl LpmDispatchState {
    fn active_low_waiter_ids_in_queue(&self) -> Vec<u64> {
        self.waiters
            .iter()
            .filter_map(|(&id, entry)| {
                (entry.priority == RequestPriority::Low
                    && !self.paused_low.iter().any(|r| r.request_id == id))
                .then_some(id)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;
    use tokio::sync::mpsc;

    use super::*;

    fn req(
        priority: RequestPriority,
        salt: &str,
        model: &str,
        tokens: Vec<u32>,
    ) -> LpmDispatchRequest {
        LpmDispatchRequest {
            priority,
            cache_salt: salt.to_owned(),
            model_id: model.to_owned(),
            prompt_tokens: tokens,
            no_disk_cache: false,
        }
    }

    #[tokio::test]
    async fn priority_ordering_jumps_high_and_aging_prevents_low_starvation()
    -> Result<(), Box<dyn std::error::Error>> {
        let queue = LpmDispatchQueue::with_options(1, 16, 3, PreemptionPolicy::default());
        let holder = queue
            .acquire(req(RequestPriority::Normal, "s0", "m1", vec![1]), None, Duration::from_secs(1))
            .await?;
        assert_eq!(queue.available_permits(), 0);

        let (order_tx, mut order_rx) = mpsc::unbounded_channel();

        // 1. Enqueue Low first (at step 1)
        let q1 = queue.clone();
        let tx1 = order_tx.clone();
        let t_low = tokio::spawn(async move {
            if let Ok(p) = q1
                .acquire(req(RequestPriority::Low, "s_low", "m1", vec![2]), None, Duration::from_secs(2))
                .await
            {
                let _ = tx1.send("low");
                drop(p);
            }
        });
        tokio::task::yield_now().await;

        // 2. Enqueue three Normal requests (so when Normal#1, Normal#2 run, Low ages >= 3 steps -> Normal!)
        let q2 = queue.clone();
        let tx2 = order_tx.clone();
        let t_n1 = tokio::spawn(async move {
            if let Ok(p) = q2
                .acquire(req(RequestPriority::Normal, "s_n1", "m1", vec![3]), None, Duration::from_secs(2))
                .await
            {
                let _ = tx2.send("normal-1");
                drop(p);
            }
        });
        tokio::task::yield_now().await;

        let q3 = queue.clone();
        let tx3 = order_tx.clone();
        let t_n2 = tokio::spawn(async move {
            if let Ok(p) = q3
                .acquire(req(RequestPriority::Normal, "s_n2", "m1", vec![4]), None, Duration::from_secs(2))
                .await
            {
                let _ = tx3.send("normal-2");
                drop(p);
            }
        });
        tokio::task::yield_now().await;

        // 3. Enqueue High last -> must jump ahead of Normal and Low!
        let q4 = queue.clone();
        let tx4 = order_tx.clone();
        let t_high = tokio::spawn(async move {
            if let Ok(p) = q4
                .acquire(req(RequestPriority::High, "s_high", "m1", vec![5]), None, Duration::from_secs(2))
                .await
            {
                let _ = tx4.send("high");
                drop(p);
            }
        });
        tokio::task::yield_now().await;
        assert_eq!(queue.current_waiting(), 4);

        drop(holder);
        let first = order_rx.recv().await.ok_or("missing first dispatch")?;
        assert_eq!(first, "high", "High priority must jump ahead of queued Normal/Low");

        // Enqueue one more Normal request after High ran: Low (enqueue_step=1) has now aged
        // past threshold (3 steps) -> promotes to Normal with earlier enqueue_step than n3!
        let q5 = queue.clone();
        let tx5 = order_tx.clone();
        let t_n3 = tokio::spawn(async move {
            if let Ok(p) = q5
                .acquire(req(RequestPriority::Normal, "s_n3", "m1", vec![6]), None, Duration::from_secs(2))
                .await
            {
                let _ = tx5.send("normal-3");
                drop(p);
            }
        });

        let mut remaining = Vec::new();
        for _ in 0..4 {
            remaining.push(order_rx.recv().await.ok_or("missing dispatch")?);
        }
        let low_pos = remaining
            .iter()
            .position(|&s| s == "low")
            .ok_or("low request missing")?;
        let n3_pos = remaining
            .iter()
            .position(|&s| s == "normal-3")
            .ok_or("normal-3 missing")?;
        assert!(
            low_pos < n3_pos,
            "aged Low must preempt newer Normal arrival (order={remaining:?})"
        );

        let _ = tokio::join!(t_low, t_n1, t_n2, t_high, t_n3);
        assert_eq!(queue.available_permits(), 1);
        assert_eq!(queue.current_waiting(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn lpm_clustering_prefers_longest_matching_prefix_and_tracks_counter()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let radix = Arc::new(RadixPrefixCache::new(dev, 8, None));
        let queue = LpmDispatchQueue::new(1, 16).with_radix_cache(Arc::clone(&radix));

        // Holder occupies the single slot under ("tenant:x", "qwen3")
        let holder = queue
            .acquire(
                req(RequestPriority::Normal, "tenant:x", "qwen3", vec![10, 20, 30, 40]),
                Some(&radix),
                Duration::from_secs(1),
            )
            .await?;

        let (tx, mut rx) = mpsc::unbounded_channel();

        // Enqueue unrelated salt first, then short prefix, then long prefix last.
        let q1 = queue.clone();
        let r1 = Arc::clone(&radix);
        let tx1 = tx.clone();
        let t_unrelated = tokio::spawn(async move {
            if let Ok(p) = q1
                .acquire(
                    req(RequestPriority::Normal, "tenant:other", "qwen3", vec![99, 98]),
                    Some(&r1),
                    Duration::from_secs(2),
                )
                .await
            {
                let _ = tx1.send("unrelated");
                drop(p);
            }
        });
        tokio::task::yield_now().await;

        let q2 = queue.clone();
        let r2 = Arc::clone(&radix);
        let tx2 = tx.clone();
        let t_short = tokio::spawn(async move {
            if let Ok(p) = q2
                .acquire(
                    req(RequestPriority::Normal, "tenant:x", "qwen3", vec![10, 20, 999]),
                    Some(&r2),
                    Duration::from_secs(2),
                )
                .await
            {
                let _ = tx2.send("short-prefix");
                drop(p);
            }
        });
        tokio::task::yield_now().await;

        // Dynamically insert the long prefix into Radix while requests are already waiting!
        radix.insert_prefix(
            "tenant:x",
            "qwen3",
            vec![10, 20, 30, 40],
            vec![1.0_f32; 16],
            false,
        );

        let q3 = queue.clone();
        let r3 = Arc::clone(&radix);
        let tx3 = tx.clone();
        let t_long = tokio::spawn(async move {
            if let Ok(p) = q3
                .acquire(
                    req(RequestPriority::Normal, "tenant:x", "qwen3", vec![10, 20, 30, 40, 50]),
                    Some(&r3),
                    Duration::from_secs(2),
                )
                .await
            {
                let _ = tx3.send("long-prefix");
                drop(p);
            }
        });
        tokio::task::yield_now().await;

        drop(holder);
        let mut order = Vec::new();
        for _ in 0..3 {
            order.push(rx.recv().await.ok_or("missing lpm wake")?);
        }
        assert_eq!(order[0], "long-prefix");
        assert_eq!(order[1], "short-prefix");
        assert_eq!(order[2], "unrelated");

        let snap = queue.snapshot();
        assert_eq!(snap.dispatched_total, 4);
        assert!(snap.prefix_clustered_dispatches >= 2);
        let _ = tokio::join!(t_unrelated, t_short, t_long);
        Ok(())
    }

    #[tokio::test]
    async fn timeout_and_dropped_waiter_clean_up_tickets_without_leaking_permits()
    -> Result<(), Box<dyn std::error::Error>> {
        let queue = LpmDispatchQueue::new(1, 2);
        let holder = queue
            .acquire(req(RequestPriority::Normal, "s1", "m1", vec![1]), None, Duration::from_secs(1))
            .await?;

        // 1. Waiter that times out must be removed cleanly and return TooManyRequests.
        let timeout_res = queue
            .acquire(
                req(RequestPriority::Normal, "s2", "m1", vec![2]),
                None,
                Duration::from_millis(15),
            )
            .await;
        assert!(matches!(timeout_res, Err(InferError::TooManyRequests(_))));
        assert_eq!(queue.current_waiting(), 0);

        // 2. Cancelled (aborted/dropped) waiter + healthy waiter behind it.
        let q_cancel = queue.clone();
        let cancel_handle = tokio::spawn(async move {
            q_cancel
                .acquire(
                    req(RequestPriority::High, "s_cancel", "m1", vec![3]),
                    None,
                    Duration::from_secs(5),
                )
                .await
        });
        tokio::task::yield_now().await;

        let q_ok = queue.clone();
        let ok_handle = tokio::spawn(async move {
            q_ok.acquire(
                req(RequestPriority::Normal, "s_ok", "m1", vec![4]),
                None,
                Duration::from_secs(2),
            )
            .await
        });
        tokio::task::yield_now().await;
        assert_eq!(queue.current_waiting(), 2);

        // Queue capacity = 2 -> 3rd waiter must immediately receive TooManyRequests.
        let overflow = queue
            .acquire(
                req(RequestPriority::Normal, "s_overflow", "m1", vec![5]),
                None,
                Duration::from_secs(1),
            )
            .await;
        assert!(matches!(overflow, Err(InferError::TooManyRequests(_))));

        // Abort the High waiter before dropping `holder` -> `s_ok` MUST still receive the slot!
        cancel_handle.abort();
        let _ = cancel_handle.await;
        drop(holder);

        let ok_permit = ok_handle.await??;
        assert_eq!(queue.available_permits(), 0);
        assert_eq!(queue.current_waiting(), 0);
        drop(ok_permit);
        assert_eq!(queue.available_permits(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn memory_pressure_pauses_low_allows_high_and_resumes_above_watermark()
    -> Result<(), Box<dyn std::error::Error>> {
        let queue = LpmDispatchQueue::new(2, 8);
        // Active Low request registered in `active_sequences`.
        let low_active = queue
            .acquire(req(RequestPriority::Low, "s_act", "m1", vec![1; 16]), None, Duration::from_secs(1))
            .await?;

        // Trigger pressure below trigger watermark (total=1000 => trigger=20, resume=70; free=5 < 20).
        let plan = queue.evaluate_memory_pressure(5, 1000, 64);
        assert!(plan.admission_paused);
        assert!(!plan.victims.is_empty());
        assert!(queue.snapshot().admission_paused);
        assert_eq!(queue.snapshot().preemption_events, 1);
        let mut kv = crate::scheduler::kv_pool::SequenceKvState {
            layers: vec![crate::scheduler::kv_pool::LayerKvCache::new(256, 8)],
            no_disk_cache: true,
        };
        kv.layers[0].append(&[1.0; 8], &[2.0; 8])?;
        let handle = low_active.progress();
        let before = kv.used_bytes();
        let freed = handle.cpu_step(&mut kv, 200, 256);
        assert_eq!(freed, before - kv.used_bytes());
        assert!(freed > 0);
        assert_eq!(kv.layers[0].key_at(0), &[1.0; 8]);
        for i in 1..201 {
            handle.cpu_step(&mut kv, 201 - i, 256);
            kv.layers[0].append(&[3.0; 8], &[4.0; 8])?;
        }
        assert_eq!(kv.seq_len(), 201);
        assert_eq!(kv.layers[0].val_at(0), &[2.0; 8]);

        // Low priority is paused while admission_paused == true (times out if not resumed).
        let low_blocked = queue
            .acquire(
                req(RequestPriority::Low, "s_low_blocked", "m1", vec![2]),
                None,
                Duration::from_millis(20),
            )
            .await;
        assert!(matches!(low_blocked, Err(InferError::TooManyRequests(_))));

        // High priority MUST still proceed immediately even while admission_paused == true!
        let high_permit = queue
            .acquire(
                req(RequestPriority::High, "s_high_ok", "m1", vec![3]),
                None,
                Duration::from_millis(50),
            )
            .await?;
        drop(high_permit);

        // Queue a Low request while paused, then recover memory pressure above resume watermark (>= 70).
        let q_resume = queue.clone();
        let low_waiting = tokio::spawn(async move {
            q_resume
                .acquire(
                    req(RequestPriority::Low, "s_low_resume", "m1", vec![4]),
                    None,
                    Duration::from_secs(2),
                )
                .await
        });
        tokio::task::yield_now().await;
        assert_eq!(queue.current_waiting(), 1);

        let resumed_plan = queue.evaluate_memory_pressure(100, 1000, 64);
        assert!(!resumed_plan.admission_paused);
        assert!(!queue.snapshot().admission_paused);

        let resumed_permit = low_waiting.await??;
        drop(resumed_permit);
        drop(low_active);
        assert_eq!(queue.available_permits(), 2);
        assert_eq!(queue.current_waiting(), 0);
        Ok(())
    }
}

#[cfg(test)]
#[path = "dispatch/model_cap_tests.rs"]
mod model_cap_tests;
