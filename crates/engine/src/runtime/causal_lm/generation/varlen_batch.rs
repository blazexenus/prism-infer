//! Unified token-budget mixed Prefill + Decode coordinator for Phase 2 `forward_varlen_batch`.
//!
//! Coalesces pending 1-token Decode steps and chunked Prefill slices within
//! `PRISM_MAX_VARLEN_TOKENS` (512) and `PRISM_MAX_PAGED_SEQS` (64) into one GPU
//! `VarlenBatchInput` pass with live `GranulePagedKvAllocator` `BlockTable` slices,
//! automatically falling back to `forward_batch_tokens` / `forward_token` / `prefill_tokens`
//! when the backend returns `HalError::Unavailable` or Phase 2 is disabled.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use prism_hal::metal_graph::{PRISM_MAX_PAGED_SEQS, PRISM_MAX_VARLEN_TOKENS};

use crate::error::InferError;

use super::batch_decode::OwnedSampleParams;
use super::interleave::StepPriority;
use super::varlen_fallback::{drain_mixed_varlen_batch, run_varlen_or_fallback};
pub use super::varlen_fallback::VarlenBatchBackend;

const COALESCE_WINDOW: Duration = Duration::from_micros(250);
const FOLLOWER_POLL_SLICE: Duration = Duration::from_millis(1);

/// Cumulative execution counters for [`VarlenBatchCoordinator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VarlenBatchStats {
    pub varlen_steps_total: u64,
    pub varlen_tokens_total: u64,
    pub mixed_prefill_decode_steps_total: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub fallback_steps_total: u64,
}

/// Phase classification of a scheduled varlen step ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarlenTicketKind {
    Decode,
    PrefillChunk,
}

/// Caller ticket submitted for one coalesced varlen prefill/decode step.
#[derive(Debug, Clone)]
pub struct VarlenStepTicket {
    pub req_id: u64,
    pub seq_id: usize,
    pub slot_idx: usize,
    pub kind: VarlenTicketKind,
    pub priority: StepPriority,
    pub start_pos: usize,
    pub tokens: Vec<u32>,
    pub block_table: Vec<u32>,
    pub emit_final_output: bool,
    pub wants_logits: bool,
    pub vocab_size: usize,
    pub ple_batch: Option<Vec<f32>>,
    pub sample_params: Option<OwnedSampleParams>,
}

/// Per-caller result returned by [`VarlenBatchCoordinator`].
#[derive(Debug, Clone)]
pub struct VarlenStepOutcome {
    pub consumed_tokens: usize,
    pub next_token: Option<u32>,
    pub logits: Option<Vec<f32>>,
    pub used_varlen_kernel: bool,
}

pub(super) struct PendingVarlenTicket {
    pub(super) ticket_id: u64,
    pub(super) ticket: VarlenStepTicket,
}

pub(super) struct DrainedSlice {
    pub(super) ticket_id: u64,
    pub(super) ticket: VarlenStepTicket,
    pub(super) take_len: usize,
    pub(super) emit_output: bool,
}

struct VarlenQueueState {
    next_ticket_id: u64,
    active_participants: usize,
    leader_active: bool,
    pending: Vec<PendingVarlenTicket>,
    completed: BTreeMap<u64, Result<VarlenStepOutcome, InferError>>,
    stats: VarlenBatchStats,
}

/// RAII guard tracking one active varlen-capable request participant.
pub struct VarlenParticipantGuard<'a> {
    coord: &'a VarlenBatchCoordinator,
}

impl Drop for VarlenParticipantGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.coord.lock_state();
        st.active_participants = st.active_participants.saturating_sub(1);
        self.coord
            .active_participants_fast
            .fetch_sub(1, Ordering::AcqRel);
        self.coord.cv.notify_all();
    }
}

struct VarlenLeaderGuard<'a> {
    coord: &'a VarlenBatchCoordinator,
    in_flight_ids: Vec<u64>,
    disarmed: bool,
}

impl Drop for VarlenLeaderGuard<'_> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut st = self.coord.lock_state();
        for tid in self.in_flight_ids.drain(..) {
            st.completed.insert(
                tid,
                Err(InferError::InvalidRequest(
                    "varlen batch leader exited unexpectedly".to_owned(),
                )),
            );
        }
        st.leader_active = false;
        self.coord.cv.notify_all();
    }
}

enum LeaderStep<'a> {
    Resolved(Result<VarlenStepOutcome, InferError>),
    Continue(MutexGuard<'a, VarlenQueueState>),
}

/// Deadlock-free, panic-safe, cancel-safe Leader-Follower coordinator for unified
/// mixed Prefill + Decode varlen GPU batches.
///
/// Lock ordering invariant: `self.state` is NEVER held while acquiring GPU `StepPermit`
/// or calling into [`VarlenBatchBackend`].
pub struct VarlenBatchCoordinator {
    active_participants_fast: AtomicUsize,
    varlen_active: AtomicBool,
    state: Mutex<VarlenQueueState>,
    cv: Condvar,
}

impl VarlenBatchCoordinator {
    #[must_use]
    pub fn new(varlen_active: bool) -> Self {
        Self {
            active_participants_fast: AtomicUsize::new(0),
            varlen_active: AtomicBool::new(varlen_active),
            state: Mutex::new(VarlenQueueState {
                next_ticket_id: 1,
                active_participants: 0,
                leader_active: false,
                pending: Vec::new(),
                completed: BTreeMap::new(),
                stats: VarlenBatchStats::default(),
            }),
            cv: Condvar::new(),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, VarlenQueueState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.varlen_active.load(Ordering::Acquire)
    }

    pub fn set_active(&self, active: bool) {
        self.varlen_active.store(active, Ordering::Release);
    }

    #[must_use]
    pub fn stats(&self) -> VarlenBatchStats {
        self.state
            .lock()
            .map_or_else(|_| VarlenBatchStats::default(), |st| st.stats)
    }

    #[must_use]
    pub fn enter_participant(&self) -> VarlenParticipantGuard<'_> {
        let mut st = self.lock_state();
        st.active_participants = st.active_participants.saturating_add(1);
        self.active_participants_fast.fetch_add(1, Ordering::AcqRel);
        VarlenParticipantGuard { coord: self }
    }

    /// Submits one decode or prefill-chunk ticket and either leads a coalesced
    /// `forward_varlen_batch` pass or awaits the Leader's batch completion.
    pub fn submit_and_wait_with_backend<B, P, F>(
        &self,
        backend: &B,
        mut acquire_permit: F,
        cancel: &AtomicBool,
        ticket: VarlenStepTicket,
    ) -> Result<VarlenStepOutcome, InferError>
    where
        B: VarlenBatchBackend + ?Sized,
        F: FnMut(StepPriority) -> Result<P, InferError>,
    {
        if cancel.load(Ordering::Acquire) {
            return Err(InferError::Cancelled);
        }
        if ticket.tokens.is_empty() {
            return Err(InferError::InvalidRequest(
                "varlen batch ticket tokens must not be empty".to_owned(),
            ));
        }

        let mut state = self.state.lock().map_err(|_| {
            InferError::InvalidRequest("varlen batch coordinator lock poisoned".to_owned())
        })?;
        let ticket_id = state.next_ticket_id;
        state.next_ticket_id = state.next_ticket_id.saturating_add(1);
        state.pending.push(PendingVarlenTicket { ticket_id, ticket });

        loop {
            if let Some(res) = state.completed.remove(&ticket_id) {
                return res;
            }
            if !state.leader_active {
                match self.run_as_leader(backend, &mut acquire_permit, cancel, ticket_id, state)? {
                    LeaderStep::Resolved(res) => return res,
                    LeaderStep::Continue(next_st) => {
                        state = next_st;
                        continue;
                    }
                }
            }
            let target = state
                .active_participants
                .clamp(1, PRISM_MAX_PAGED_SEQS as usize);
            let pending_toks: usize = state.pending.iter().map(|t| t.ticket.tokens.len()).sum();
            if state.pending.len() >= target || pending_toks >= PRISM_MAX_VARLEN_TOKENS as usize {
                self.cv.notify_all();
            }
            if cancel.load(Ordering::Acquire)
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
                    InferError::InvalidRequest("varlen batch coordinator wait poisoned".to_owned())
                })?;
            state = next_state;
        }
    }

    fn run_as_leader<'a, B, P, F>(
        &'a self,
        backend: &B,
        acquire_permit: &mut F,
        cancel: &AtomicBool,
        my_ticket_id: u64,
        mut state: MutexGuard<'a, VarlenQueueState>,
    ) -> Result<LeaderStep<'a>, InferError>
    where
        B: VarlenBatchBackend + ?Sized,
        F: FnMut(StepPriority) -> Result<P, InferError>,
    {
        state.leader_active = true;
        let mut guard = VarlenLeaderGuard {
            coord: self,
            in_flight_ids: Vec::new(),
            disarmed: false,
        };

        let deadline = Instant::now() + COALESCE_WINDOW;
        loop {
            if cancel.load(Ordering::Acquire) {
                if let Some(pos) = state.pending.iter().position(|t| t.ticket_id == my_ticket_id) {
                    state.pending.remove(pos);
                }
                state.leader_active = false;
                guard.disarmed = true;
                self.cv.notify_all();
                return Ok(LeaderStep::Resolved(Err(InferError::Cancelled)));
            }
            let target = state
                .active_participants
                .clamp(1, PRISM_MAX_PAGED_SEQS as usize);
            let pending_toks: usize = state.pending.iter().map(|t| t.ticket.tokens.len()).sum();
            if state.pending.len() >= target || pending_toks >= PRISM_MAX_VARLEN_TOKENS as usize {
                break;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            let (next_state, wait_res) = self.cv.wait_timeout(state, rem).map_err(|_| {
                InferError::InvalidRequest("varlen batch coordinator wait poisoned".to_owned())
            })?;
            state = next_state;
            if wait_res.timed_out() {
                break;
            }
        }

        let drained = drain_mixed_varlen_batch(&mut state.pending, my_ticket_id);
        if drained.is_empty() {
            state.leader_active = false;
            guard.disarmed = true;
            self.cv.notify_all();
            return Ok(LeaderStep::Continue(state));
        }
        guard.in_flight_ids = drained.iter().map(|d| d.ticket_id).collect();
        let batch_priority = drained
            .iter()
            .map(|d| d.ticket.priority)
            .max()
            .unwrap_or(StepPriority::Normal);
        drop(state);

        let permit = match acquire_permit(batch_priority) {
            Ok(p) => p,
            Err(InferError::Cancelled) => {
                let mut st = self.lock_state();
                let mut requeued: Vec<_> = drained
                    .into_iter()
                    .filter(|d| d.ticket_id != my_ticket_id)
                    .map(|d| PendingVarlenTicket {
                        ticket_id: d.ticket_id,
                        ticket: d.ticket,
                    })
                    .collect();
                requeued.append(&mut st.pending);
                st.pending = requeued;
                st.leader_active = false;
                guard.in_flight_ids.clear();
                guard.disarmed = true;
                self.cv.notify_all();
                return Ok(LeaderStep::Resolved(Err(InferError::Cancelled)));
            }
            Err(err) => {
                let msg = err.to_string();
                let mut st = self.lock_state();
                for d in drained {
                    if d.ticket_id != my_ticket_id {
                        st.completed.insert(
                            d.ticket_id,
                            Err(InferError::InvalidRequest(msg.clone())),
                        );
                    }
                }
                st.leader_active = false;
                guard.in_flight_ids.clear();
                guard.disarmed = true;
                self.cv.notify_all();
                return Ok(LeaderStep::Resolved(Err(err)));
            }
        };

        let exec = run_varlen_or_fallback(
            backend,
            self.is_active(),
            || self.set_active(false),
            &drained,
        );
        drop(permit);

        let mut st = self.lock_state();
        if exec.used_varlen_kernel {
            st.stats.varlen_steps_total = st.stats.varlen_steps_total.saturating_add(1);
            st.stats.varlen_tokens_total = st
                .stats
                .varlen_tokens_total
                .saturating_add(exec.total_tokens as u64);
            st.stats.prefill_tokens_total = st
                .stats
                .prefill_tokens_total
                .saturating_add(exec.prefill_tokens as u64);
            st.stats.decode_tokens_total = st
                .stats
                .decode_tokens_total
                .saturating_add(exec.decode_tokens as u64);
            if exec.prefill_tokens > 0 && exec.decode_tokens > 0 {
                st.stats.mixed_prefill_decode_steps_total =
                    st.stats.mixed_prefill_decode_steps_total.saturating_add(1);
            }
        } else {
            st.stats.fallback_steps_total = st.stats.fallback_steps_total.saturating_add(1);
        }

        let mut my_result: Option<Result<VarlenStepOutcome, InferError>> = None;
        for (d, res) in drained.into_iter().zip(exec.outcomes) {
            if d.ticket_id == my_ticket_id {
                my_result = Some(res);
            } else {
                st.completed.insert(d.ticket_id, res);
            }
        }
        st.leader_active = false;
        guard.in_flight_ids.clear();
        guard.disarmed = true;
        self.cv.notify_all();

        match my_result {
            Some(res) => Ok(LeaderStep::Resolved(res)),
            None => Ok(LeaderStep::Continue(st)),
        }
    }
}
