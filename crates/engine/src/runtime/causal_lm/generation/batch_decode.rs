//! Deadlock-free, panic-safe, cancel-safe Leader-Follower batched decode rendezvous
//! for multi-slot `MetalCausalGraph::forward_batch_tokens`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use prism_hal::HalError;
use prism_hal::metal_graph::{MetalCausalGraph, MetalSampleParams, PRISM_MAX_KV_SLOTS};

use crate::error::InferError;

use super::interleave::StepPriority;
use super::metal_loop::MetalStepTarget;
use super::super::CausalLmModel;

const COALESCE_WINDOW: Duration = Duration::from_micros(250);
const FOLLOWER_POLL_SLICE: Duration = Duration::from_millis(1);

/// Owned GPU sampling parameters carried inside a queued batched decode ticket.
#[derive(Debug, Clone)]
pub struct OwnedSampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub rng_seed: u64,
    pub history_tokens: Vec<u32>,
}

impl OwnedSampleParams {
    #[must_use]
    pub fn as_metal_params(&self) -> MetalSampleParams<'_> {
        MetalSampleParams {
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            top_k: self.top_k,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            rng_seed: self.rng_seed,
            history_tokens: &self.history_tokens,
            vocab_bitmask: None,
        }
    }
}

/// Caller ticket submitted for one multi-slot batched decode step.
pub(super) struct BatchDecodeTicket {
    pub(super) slot_idx: usize,
    pub(super) priority: StepPriority,
    pub(super) token_id: u32,
    pub(super) pos: usize,
    pub(super) ple_tok: Option<Vec<f32>>,
    pub(super) sample_params: Option<OwnedSampleParams>,
}

struct PendingTicket {
    ticket_id: u64,
    slot_idx: usize,
    priority: StepPriority,
    token_id: u32,
    pos: usize,
    ple_tok: Option<Vec<f32>>,
    sample_params: Option<OwnedSampleParams>,
}

struct BatchQueueState {
    next_ticket_id: u64,
    active_decoders: usize,
    leader_active: bool,
    pending: Vec<PendingTicket>,
    completed: BTreeMap<u64, Result<u32, InferError>>,
    batched_steps_total: u64,
    batched_tokens_total: u64,
}

/// Snapshot of batched decode coordinator execution counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchedDecodeStats {
    pub batched_steps_total: u64,
    pub batched_tokens_total: u64,
}

/// Coordinates Leader-Follower micro-batching for concurrent Metal decode steps.
///
/// Lock ordering invariant: `self.state` is NEVER held while acquiring `StepPermit`
/// or executing any GPU command on `MetalCausalGraph`.
pub(in super::super) struct BatchDecodeCoordinator {
    active_decoders_fast: AtomicUsize,
    state: Mutex<BatchQueueState>,
    cv: Condvar,
}

/// RAII guard tracking one active batch-eligible decoder thread.
/// Decrementing notifies any waiting Leader immediately so it does not stall for `COALESCE_WINDOW`.
pub(super) struct BatchDecoderGuard<'a> {
    coord: &'a BatchDecodeCoordinator,
}

impl Drop for BatchDecoderGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .coord
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.active_decoders = state.active_decoders.saturating_sub(1);
        self.coord
            .active_decoders_fast
            .fetch_sub(1, Ordering::AcqRel);
        self.coord.cv.notify_all();
    }
}

/// Panic-safe RAII guard ensuring `leader_active` is always cleared and in-flight followers
/// are woken with an error if the Leader unwinds unexpectedly.
struct LeaderGuard<'a> {
    coord: &'a BatchDecodeCoordinator,
    in_flight_ids: Vec<u64>,
    disarmed: bool,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut state = self
            .coord
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for tid in self.in_flight_ids.drain(..) {
            state.completed.insert(
                tid,
                Err(InferError::InvalidRequest(
                    "batched decode leader exited unexpectedly".to_owned(),
                )),
            );
        }
        state.leader_active = false;
        self.coord.cv.notify_all();
    }
}

enum LeaderStepResult<'a> {
    Resolved(Result<u32, InferError>),
    Continue(MutexGuard<'a, BatchQueueState>),
}

impl BatchDecodeCoordinator {
    #[must_use]
    pub(in super::super) fn new() -> Self {
        Self {
            active_decoders_fast: AtomicUsize::new(0),
            state: Mutex::new(BatchQueueState {
                next_ticket_id: 1,
                active_decoders: 0,
                leader_active: false,
                pending: Vec::new(),
                completed: BTreeMap::new(),
                batched_steps_total: 0,
                batched_tokens_total: 0,
            }),
            cv: Condvar::new(),
        }
    }

    /// Lock-free count of active batch-eligible decode loops (`<= 1` bypasses coalescing with zero overhead).
    #[inline]
    #[must_use]
    pub(super) fn active_decoders(&self) -> usize {
        self.active_decoders_fast.load(Ordering::Acquire)
    }

    #[must_use]
    pub(in super::super) fn stats(&self) -> BatchedDecodeStats {
        let Ok(state) = self.state.lock() else {
            return BatchedDecodeStats::default();
        };
        BatchedDecodeStats {
            batched_steps_total: state.batched_steps_total,
            batched_tokens_total: state.batched_tokens_total,
        }
    }

    /// Registers a batch-eligible decoder loop for its lifetime.
    pub(super) fn enter_decoder(&self) -> BatchDecoderGuard<'_> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.active_decoders = state.active_decoders.saturating_add(1);
        self.active_decoders_fast.fetch_add(1, Ordering::AcqRel);
        BatchDecoderGuard { coord: self }
    }

    /// Submits one decode step ticket and either leads a coalesced GPU batch or waits as a Follower.
    pub(super) fn submit_and_wait(
        &self,
        model: &CausalLmModel,
        step: MetalStepTarget<'_>,
        ticket: BatchDecodeTicket,
    ) -> Result<u32, InferError> {
        if step.cancel.load(Ordering::Acquire) {
            return Err(InferError::Cancelled);
        }
        let mut state = self.state.lock().map_err(|_| {
            InferError::InvalidRequest("batch decode coordinator lock poisoned".to_owned())
        })?;
        let ticket_id = state.next_ticket_id;
        state.next_ticket_id = state.next_ticket_id.saturating_add(1);
        state.pending.push(PendingTicket {
            ticket_id,
            slot_idx: ticket.slot_idx,
            priority: ticket.priority,
            token_id: ticket.token_id,
            pos: ticket.pos,
            ple_tok: ticket.ple_tok,
            sample_params: ticket.sample_params,
        });

        loop {
            if let Some(res) = state.completed.remove(&ticket_id) {
                return res;
            }
            if !state.leader_active {
                match self.run_as_leader(model, step, ticket_id, state)? {
                    LeaderStepResult::Resolved(res) => return res,
                    LeaderStepResult::Continue(next_state) => {
                        state = next_state;
                        continue;
                    }
                }
            }

            let target = state
                .active_decoders
                .clamp(1, PRISM_MAX_KV_SLOTS as usize);
            if state.pending.len() >= target {
                self.cv.notify_all();
            }
            if step.cancel.load(Ordering::Acquire)
                && let Some(pos) = state.pending.iter().position(|t| t.ticket_id == ticket_id)
            {
                state.pending.remove(pos);
                self.cv.notify_all();
                return Err(InferError::Cancelled);
            }
            let (next_state, _) = self
                .cv
                .wait_timeout(state, FOLLOWER_POLL_SLICE)
                .map_err(|_| {
                    InferError::InvalidRequest("batch decode coordinator wait poisoned".to_owned())
                })?;
            state = next_state;
        }
    }

    fn run_as_leader<'a>(
        &'a self,
        model: &CausalLmModel,
        step: MetalStepTarget<'_>,
        my_ticket_id: u64,
        mut state: MutexGuard<'a, BatchQueueState>,
    ) -> Result<LeaderStepResult<'a>, InferError> {
        state.leader_active = true;
        let mut leader_guard = LeaderGuard {
            coord: self,
            in_flight_ids: Vec::new(),
            disarmed: false,
        };

        // Coalesce up to `active_decoders.min(PRISM_MAX_KV_SLOTS)` peer tickets within 250 µs.
        let deadline = Instant::now() + COALESCE_WINDOW;
        loop {
            if step.cancel.load(Ordering::Acquire) {
                if let Some(pos) = state.pending.iter().position(|t| t.ticket_id == my_ticket_id) {
                    state.pending.remove(pos);
                }
                state.leader_active = false;
                leader_guard.disarmed = true;
                self.cv.notify_all();
                return Ok(LeaderStepResult::Resolved(Err(InferError::Cancelled)));
            }
            let target = state
                .active_decoders
                .clamp(1, PRISM_MAX_KV_SLOTS as usize);
            if state.pending.len() >= target {
                break;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            let (next_state, wait_res) = self.cv.wait_timeout(state, rem).map_err(|_| {
                InferError::InvalidRequest("batch decode coordinator wait poisoned".to_owned())
            })?;
            state = next_state;
            if wait_res.timed_out() {
                break;
            }
        }

        let drained = drain_compatible_batch(&mut state.pending, my_ticket_id);
        if drained.is_empty() {
            state.leader_active = false;
            leader_guard.disarmed = true;
            self.cv.notify_all();
            return Ok(LeaderStepResult::Continue(state));
        }

        leader_guard.in_flight_ids = drained.iter().map(|t| t.ticket_id).collect();
        // STRICT LOCK ORDER: release batch-queue mutex BEFORE acquiring StepPermit or running GPU.
        drop(state);

        let batch_priority = drained
            .iter()
            .map(|t| t.priority)
            .max()
            .unwrap_or(step.priority);
        let leader_step = MetalStepTarget {
            priority: batch_priority,
            ..step
        };
        let step_permit = match leader_step.acquire(model, false) {
            Ok(permit) => permit,
            Err(InferError::Cancelled) => {
                // Only this Leader was cancelled before GPU execution; re-queue followers cleanly.
                let mut st = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut requeued: Vec<PendingTicket> = drained
                    .into_iter()
                    .filter(|t| t.ticket_id != my_ticket_id)
                    .collect();
                requeued.append(&mut st.pending);
                st.pending = requeued;
                st.leader_active = false;
                leader_guard.in_flight_ids.clear();
                leader_guard.disarmed = true;
                self.cv.notify_all();
                return Ok(LeaderStepResult::Resolved(Err(InferError::Cancelled)));
            }
            Err(err) => {
                let err_msg = err.to_string();
                let mut st = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for t in drained {
                    if t.ticket_id != my_ticket_id {
                        st.completed.insert(
                            t.ticket_id,
                            Err(InferError::InvalidRequest(err_msg.clone())),
                        );
                    }
                }
                st.leader_active = false;
                leader_guard.in_flight_ids.clear();
                leader_guard.disarmed = true;
                self.cv.notify_all();
                return Ok(LeaderStepResult::Resolved(Err(err)));
            }
        };

        let (results, used_batched_kernel) =
            execute_drained_batch(model, step.graph, step.slot_idx, &drained);
        drop(step_permit);

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if used_batched_kernel && drained.len() >= 2 {
            st.batched_steps_total = st.batched_steps_total.saturating_add(1);
            st.batched_tokens_total = st.batched_tokens_total.saturating_add(drained.len() as u64);
        }
        let mut my_result: Option<Result<u32, InferError>> = None;
        for (ticket, res) in drained.into_iter().zip(results) {
            if ticket.ticket_id == my_ticket_id {
                my_result = Some(res);
            } else {
                st.completed.insert(ticket.ticket_id, res);
            }
        }
        st.leader_active = false;
        leader_guard.in_flight_ids.clear();
        leader_guard.disarmed = true;
        self.cv.notify_all();

        if let Some(res) = my_result {
            Ok(LeaderStepResult::Resolved(res))
        } else {
            Ok(LeaderStepResult::Continue(st))
        }
    }
}

fn drain_compatible_batch(pending: &mut Vec<PendingTicket>, leader_ticket_id: u64) -> Vec<PendingTicket> {
    let max_batch = PRISM_MAX_KV_SLOTS as usize;
    let mut drained = Vec::with_capacity(pending.len().min(max_batch));
    let mut seen_slots = 0u32;
    let mut want_ple: Option<bool> = None;

    if let Some(pos) = pending.iter().position(|t| t.ticket_id == leader_ticket_id) {
        let first = pending.remove(pos);
        if first.slot_idx < max_batch {
            seen_slots |= 1u32 << first.slot_idx;
            want_ple = Some(first.ple_tok.is_some());
            drained.push(first);
        } else {
            pending.insert(pos, first);
        }
    }

    let mut remaining = Vec::new();
    for ticket in pending.drain(..) {
        let has_ple = ticket.ple_tok.is_some();
        let ple_ok = want_ple.is_none_or(|w| w == has_ple);
        let slot_ok = ticket.slot_idx < max_batch && (seen_slots & (1u32 << ticket.slot_idx)) == 0;
        if drained.len() < max_batch && ple_ok && slot_ok {
            want_ple = Some(has_ple);
            seen_slots |= 1u32 << ticket.slot_idx;
            drained.push(ticket);
        } else {
            remaining.push(ticket);
        }
    }
    *pending = remaining;
    drained
}

fn execute_drained_batch(
    model: &CausalLmModel,
    graph: &MetalCausalGraph,
    leader_slot_idx: usize,
    drained: &[PendingTicket],
) -> (Vec<Result<u32, InferError>>, bool) {
    if drained.len() == 1 {
        let res = execute_single_ticket(model, graph, leader_slot_idx, &drained[0], false);
        return (vec![res], false);
    }

    let batch_size = drained.len();
    let mut token_ids = Vec::with_capacity(batch_size);
    let mut positions = Vec::with_capacity(batch_size);
    let mut kv_slots = Vec::with_capacity(batch_size);
    let has_ple = drained[0].ple_tok.is_some();
    let mut ple_batch = if has_ple {
        let row_len = drained[0].ple_tok.as_ref().map_or(0, Vec::len);
        Vec::with_capacity(batch_size * row_len)
    } else {
        Vec::new()
    };
    let any_sampled = drained.iter().any(|t| t.sample_params.is_some());
    let mut sample_params = if any_sampled {
        Vec::with_capacity(batch_size)
    } else {
        Vec::new()
    };

    for ticket in drained {
        token_ids.push(ticket.token_id);
        positions.push(ticket.pos as u32);
        kv_slots.push(ticket.slot_idx as u32);
        if let Some(ple) = ticket.ple_tok.as_deref() {
            ple_batch.extend_from_slice(ple);
        }
        if any_sampled {
            sample_params.push(
                ticket
                    .sample_params
                    .as_ref()
                    .map_or_else(MetalSampleParams::default, OwnedSampleParams::as_metal_params),
            );
        }
    }

    let mut out_tokens = vec![0u32; batch_size];
    let batch_input = prism_hal::metal_graph::BatchDecodeInput {
        token_ids: &token_ids,
        positions: &positions,
        kv_slots: &kv_slots,
        ple_tok_batch: has_ple.then_some(ple_batch.as_slice()),
        sample_params: any_sampled.then_some(sample_params.as_slice()),
    };
    match graph.forward_batch_tokens(&batch_input, None, &mut out_tokens) {
        Ok(()) => (out_tokens.into_iter().map(Ok).collect(), true),
        Err(HalError::Unavailable(_)) => {
            let results = drained
                .iter()
                .map(|t| execute_single_ticket(model, graph, leader_slot_idx, t, true))
                .collect();
            (results, false)
        }
        Err(err) => {
            let msg = err.to_string();
            let results = (0..batch_size)
                .map(|_| Err(InferError::Hal(HalError::KernelFailed(msg.clone()))))
                .collect();
            (results, false)
        }
    }
}

fn execute_single_ticket(
    model: &CausalLmModel,
    graph: &MetalCausalGraph,
    leader_slot_idx: usize,
    ticket: &PendingTicket,
    force_select: bool,
) -> Result<u32, InferError> {
    if force_select || ticket.slot_idx != leader_slot_idx {
        if let Err(err) = graph.select_kv_slot(ticket.slot_idx as u32) {
            model.step_coordinator.record_active_hw_slot(None);
            return Err(err.into());
        }
        model
            .step_coordinator
            .record_active_hw_slot(Some(ticket.slot_idx));
    }
    if let Some(ple) = ticket.ple_tok.as_deref() {
        graph.set_ple_tok(ple)?;
    }
    if let Some(sp) = ticket.sample_params.as_ref() {
        let sampled_out =
            graph.forward_token_sampled(ticket.token_id, ticket.pos, &sp.as_metal_params())?;
        if sampled_out.nan_detected {
            return Err(InferError::InvalidArtifact(
                "numerical divergence: device sampler reported no finite allowed logit".to_owned(),
            ));
        }
        Ok(sampled_out.token_id)
    } else {
        Ok(graph.forward_token(ticket.token_id, ticket.pos, None)?)
    }
}
