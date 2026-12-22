//! Step-coordinated Metal GPU execution helpers for embedding (with concurrent micro-batching)
//! and cross-encoder reranking (with shared-prefix sub-batching and concurrent coalescing).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;

use super::super::CausalLmModel;
use super::super::kv_prefix_pool::compute_slot_prefix_match;
use super::interleave::{OneshotSlotLeaseArgs, StepAcquireArgs, StepPriority};

const EMBED_COALESCE_WINDOW: Duration = Duration::from_micros(250);
const EMBED_FOLLOWER_POLL_SLICE: Duration = Duration::from_millis(1);
pub(in super::super) const MAX_EMBED_BATCH_SEQS: usize = 64;

/// Snapshot of concurrent embedding micro-batcher execution counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmbedBatchStats {
    pub batched_calls_total: u64,
    pub batched_seqs_total: u64,
}

/// Snapshot of concurrent rerank micro-batcher execution counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RerankBatchStats {
    pub batched_calls_total: u64,
    pub batched_reqs_total: u64,
    pub batched_docs_total: u64,
}

/// Greedily partitions sequence lengths into contiguous chunks bounded by both
/// `max_seqs_per_chunk` and `max_tokens_per_chunk`.
pub(super) fn plan_embed_batch_chunks(
    seq_lens: &[usize],
    max_seqs_per_chunk: usize,
    max_tokens_per_chunk: usize,
) -> Vec<Range<usize>> {
    if seq_lens.is_empty() {
        return Vec::new();
    }
    let seq_cap = max_seqs_per_chunk.max(1);
    let tok_cap = max_tokens_per_chunk.max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < seq_lens.len() {
        let mut end = start + 1;
        let mut sum_toks = seq_lens[start];
        while end < seq_lens.len()
            && (end - start) < seq_cap
            && sum_toks.saturating_add(seq_lens[end]) <= tok_cap
        {
            sum_toks = sum_toks.saturating_add(seq_lens[end]);
            end += 1;
        }
        chunks.push(start..end);
        start = end;
    }
    chunks
}

/// Greedily partitions rerank document suffix lengths into sub-batches where
/// `prefix_len + sum(doc_lens[sub]) <= max_allowed`.
pub(super) fn plan_rerank_sub_batches(
    prefix_len: usize,
    doc_lens: &[usize],
    max_allowed: usize,
) -> Vec<Range<usize>> {
    if doc_lens.is_empty() {
        return Vec::new();
    }
    let mut batches = Vec::new();
    let mut start = 0usize;
    while start < doc_lens.len() {
        let mut end = start + 1;
        let mut sum_docs = doc_lens[start];
        while end < doc_lens.len()
            && prefix_len
                .saturating_add(sum_docs)
                .saturating_add(doc_lens[end])
                <= max_allowed
        {
            sum_docs = sum_docs.saturating_add(doc_lens[end]);
            end += 1;
        }
        batches.push(start..end);
        start = end;
    }
    batches
}

struct PendingEmbedTicket {
    ticket_id: u64,
    tokens: Vec<u32>,
    no_disk_cache: bool,
}

struct EmbedQueueState {
    next_ticket_id: u64,
    in_flight: usize,
    leader_active: bool,
    pending: Vec<PendingEmbedTicket>,
    completed: BTreeMap<u64, Result<Vec<f32>, InferError>>,
    batched_calls_total: u64,
    batched_seqs_total: u64,
}

/// Leader-Follower concurrent embedding micro-batcher for `MetalCausalGraph::prefill_last_hidden_batch`.
///
/// When `in_flight <= 1`, callers bypass coalescing completely with zero latency overhead.
pub(in super::super) struct EmbedBatchCoordinator {
    in_flight_fast: AtomicUsize,
    state: Mutex<EmbedQueueState>,
    cv: Condvar,
}

struct EmbedBatchGuard<'a> {
    coord: &'a EmbedBatchCoordinator,
}

impl Drop for EmbedBatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .coord
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.in_flight = state.in_flight.saturating_sub(1);
        self.coord.in_flight_fast.fetch_sub(1, Ordering::AcqRel);
        self.coord.cv.notify_all();
    }
}

struct EmbedLeaderGuard<'a> {
    coord: &'a EmbedBatchCoordinator,
    in_flight_ids: Vec<u64>,
    disarmed: bool,
}

impl Drop for EmbedLeaderGuard<'_> {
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
                    "embedding batch leader exited unexpectedly".to_owned(),
                )),
            );
        }
        state.leader_active = false;
        self.coord.cv.notify_all();
    }
}

enum EmbedLeaderStep<'a> {
    Resolved(Result<Vec<f32>, InferError>),
    Continue(MutexGuard<'a, EmbedQueueState>),
}

impl EmbedBatchCoordinator {
    #[must_use]
    pub(in super::super) fn new() -> Self {
        Self {
            in_flight_fast: AtomicUsize::new(0),
            state: Mutex::new(EmbedQueueState {
                next_ticket_id: 1,
                in_flight: 0,
                leader_active: false,
                pending: Vec::new(),
                completed: BTreeMap::new(),
                batched_calls_total: 0,
                batched_seqs_total: 0,
            }),
            cv: Condvar::new(),
        }
    }

    #[inline]
    #[must_use]
    fn in_flight(&self) -> usize {
        self.in_flight_fast.load(Ordering::Acquire)
    }

    #[must_use]
    pub(in super::super) fn stats(&self) -> EmbedBatchStats {
        let Ok(state) = self.state.lock() else {
            return EmbedBatchStats::default();
        };
        EmbedBatchStats {
            batched_calls_total: state.batched_calls_total,
            batched_seqs_total: state.batched_seqs_total,
        }
    }

    fn enter(&self) -> EmbedBatchGuard<'_> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.in_flight = state.in_flight.saturating_add(1);
        self.in_flight_fast.fetch_add(1, Ordering::AcqRel);
        EmbedBatchGuard { coord: self }
    }

    fn submit_and_wait(
        &self,
        model: &CausalLmModel,
        graph: &MetalCausalGraph,
        tokens: Vec<u32>,
        no_disk_cache: bool,
    ) -> Result<Vec<f32>, InferError> {
        let mut state = self.state.lock().map_err(|_| {
            InferError::InvalidRequest("embed batch coordinator lock poisoned".to_owned())
        })?;
        let ticket_id = state.next_ticket_id;
        state.next_ticket_id = state.next_ticket_id.saturating_add(1);
        state.pending.push(PendingEmbedTicket {
            ticket_id,
            tokens,
            no_disk_cache,
        });

        loop {
            if let Some(res) = state.completed.remove(&ticket_id) {
                return res;
            }
            if !state.leader_active {
                match self.run_as_leader(model, graph, ticket_id, state)? {
                    EmbedLeaderStep::Resolved(res) => return res,
                    EmbedLeaderStep::Continue(next_state) => {
                        state = next_state;
                        continue;
                    }
                }
            }

            let target = state.in_flight.clamp(1, MAX_EMBED_BATCH_SEQS);
            if state.pending.len() >= target {
                self.cv.notify_all();
            }
            let (next_state, _) = self
                .cv
                .wait_timeout(state, EMBED_FOLLOWER_POLL_SLICE)
                .map_err(|_| {
                    InferError::InvalidRequest("embed batch coordinator wait poisoned".to_owned())
                })?;
            state = next_state;
        }
    }

    fn run_as_leader<'a>(
        &'a self,
        model: &CausalLmModel,
        graph: &MetalCausalGraph,
        my_ticket_id: u64,
        mut state: MutexGuard<'a, EmbedQueueState>,
    ) -> Result<EmbedLeaderStep<'a>, InferError> {
        state.leader_active = true;
        let mut leader_guard = EmbedLeaderGuard {
            coord: self,
            in_flight_ids: Vec::new(),
            disarmed: false,
        };

        let deadline = Instant::now() + EMBED_COALESCE_WINDOW;
        loop {
            let target = state.in_flight.clamp(1, MAX_EMBED_BATCH_SEQS);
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
                InferError::InvalidRequest("embed batch coordinator wait poisoned".to_owned())
            })?;
            state = next_state;
            if wait_res.timed_out() {
                break;
            }
        }

        let max_seq_len = graph.max_seq_len();
        let drained = drain_embed_batch(&mut state.pending, my_ticket_id, max_seq_len);
        if drained.is_empty() {
            state.leader_active = false;
            leader_guard.disarmed = true;
            self.cv.notify_all();
            return Ok(EmbedLeaderStep::Continue(state));
        }

        leader_guard.in_flight_ids = drained.iter().map(|t| t.ticket_id).collect();
        // STRICT LOCK ORDER: release embed-batch mutex BEFORE acquiring slot lease / step permit.
        drop(state);

        let any_no_disk_cache = drained.iter().any(|t| t.no_disk_cache);
        let seq_refs: Vec<&[u32]> = drained.iter().map(|t| t.tokens.as_slice()).collect();
        let batch_exec = execute_embed_seqs(model, graph, &seq_refs, any_no_disk_cache);

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut my_result: Option<Result<Vec<f32>, InferError>> = None;
        match batch_exec {
            Ok((hiddens, used_batch_kernel)) => {
                if used_batch_kernel && drained.len() >= 2 {
                    st.batched_calls_total = st.batched_calls_total.saturating_add(1);
                    st.batched_seqs_total =
                        st.batched_seqs_total.saturating_add(drained.len() as u64);
                }
                for (ticket, hidden) in drained.into_iter().zip(hiddens) {
                    if ticket.ticket_id == my_ticket_id {
                        my_result = Some(Ok(hidden));
                    } else {
                        st.completed.insert(ticket.ticket_id, Ok(hidden));
                    }
                }
            }
            Err(err) => {
                let err_msg = err.to_string();
                for ticket in drained {
                    if ticket.ticket_id == my_ticket_id {
                        my_result = Some(Err(InferError::InvalidRequest(err_msg.clone())));
                    } else {
                        st.completed.insert(
                            ticket.ticket_id,
                            Err(InferError::InvalidRequest(err_msg.clone())),
                        );
                    }
                }
            }
        }
        st.leader_active = false;
        leader_guard.in_flight_ids.clear();
        leader_guard.disarmed = true;
        self.cv.notify_all();

        if let Some(res) = my_result {
            Ok(EmbedLeaderStep::Resolved(res))
        } else {
            Ok(EmbedLeaderStep::Continue(st))
        }
    }
}

fn drain_embed_batch(
    pending: &mut Vec<PendingEmbedTicket>,
    leader_ticket_id: u64,
    max_seq_len: usize,
) -> Vec<PendingEmbedTicket> {
    let mut drained = Vec::with_capacity(pending.len().min(MAX_EMBED_BATCH_SEQS));
    let mut total_tokens = 0usize;

    if let Some(pos) = pending.iter().position(|t| t.ticket_id == leader_ticket_id) {
        let first = pending.remove(pos);
        total_tokens = first.tokens.len();
        drained.push(first);
    }

    let mut remaining = Vec::new();
    for ticket in pending.drain(..) {
        if drained.len() < MAX_EMBED_BATCH_SEQS
            && total_tokens.saturating_add(ticket.tokens.len()) <= max_seq_len
        {
            total_tokens = total_tokens.saturating_add(ticket.tokens.len());
            drained.push(ticket);
        } else {
            remaining.push(ticket);
        }
    }
    *pending = remaining;
    drained
}

fn execute_embed_seqs(
    model: &CausalLmModel,
    graph: &MetalCausalGraph,
    seqs: &[&[u32]],
    any_no_disk_cache: bool,
) -> Result<(Vec<Vec<f32>>, bool), InferError> {
    let h = model.arch.hidden_size;
    if seqs.is_empty() {
        return Ok((Vec::new(), false));
    }
    if seqs.len() == 1 {
        let toks = seqs[0];
        let hidden = model.run_metal_oneshot_slot(graph, "__embed__", toks, any_no_disk_cache, |g| {
            let mut out = vec![0.0f32; h];
            g.prefill_last_hidden(toks, 0, &mut out)?;
            Ok(out)
        })?;
        return Ok((vec![hidden], false));
    }

    let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
    let mut packed_ids = Vec::with_capacity(total_tokens);
    let mut offsets = Vec::with_capacity(seqs.len() + 1);
    offsets.push(0u32);
    for toks in seqs {
        packed_ids.extend_from_slice(toks);
        offsets.push(packed_ids.len() as u32);
    }

    model.run_metal_oneshot_slot_indexed(
        graph,
        "__embed__",
        &packed_ids,
        any_no_disk_cache,
        |g, slot_idx| {
            let mut out_hiddens = vec![0.0f32; seqs.len() * h];
            if g.prefill_last_hidden_batch(&packed_ids, &offsets, &mut out_hiddens)
                .is_ok()
            {
                let vecs = out_hiddens
                    .chunks_exact(h)
                    .map(|slice| slice.to_vec())
                    .collect();
                return Ok((vecs, true));
            }
            // Graceful fallback when backend/head_dim does not support `prefill_last_hidden_batch`.
            let mut vecs = Vec::with_capacity(seqs.len());
            for toks in seqs {
                g.reset_kv_slot(slot_idx as u32, any_no_disk_cache)?;
                let mut hidden = vec![0.0f32; h];
                g.prefill_last_hidden(toks, 0, &mut hidden)?;
                vecs.push(hidden);
            }
            Ok((vecs, false))
        },
    )
}

struct PendingRerankTicket {
    ticket_id: u64,
    prefix_ids: Vec<u32>,
    encoded_docs: Vec<Vec<u32>>,
    full_prompts: Vec<Vec<u32>>,
    total_prompt_tokens: usize,
    max_allowed: usize,
    no_disk_cache: bool,
    yes_id: usize,
    no_id: usize,
}

struct RerankQueueState {
    next_ticket_id: u64,
    in_flight: usize,
    leader_active: bool,
    pending: Vec<PendingRerankTicket>,
    completed: BTreeMap<u64, Result<Vec<f32>, InferError>>,
    batched_calls_total: u64,
    batched_reqs_total: u64,
    batched_docs_total: u64,
}

/// Leader-Follower concurrent cross-encoder rerank micro-batcher (`250µs` coalesce window).
///
/// At `in_flight <= 1`, requests bypass coalescing with zero delay and run the shared-prefix
/// `prefill_rerank_batch` fast path. Under concurrent load (`c >= 2`), multiple small rerank
/// requests coalesce all `(query, doc)` prompts into a single `prefill_last_hidden_batch` pass.
pub(in super::super) struct RerankBatchCoordinator {
    in_flight_fast: AtomicUsize,
    state: Mutex<RerankQueueState>,
    cv: Condvar,
}

pub(in super::super) struct RerankBatchGuard<'a> {
    coord: &'a RerankBatchCoordinator,
}

impl Drop for RerankBatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .coord
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.in_flight = state.in_flight.saturating_sub(1);
        self.coord.in_flight_fast.fetch_sub(1, Ordering::AcqRel);
        self.coord.cv.notify_all();
    }
}

struct RerankLeaderGuard<'a> {
    coord: &'a RerankBatchCoordinator,
    in_flight_ids: Vec<u64>,
    disarmed: bool,
}

impl Drop for RerankLeaderGuard<'_> {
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
                    "rerank batch leader exited unexpectedly".to_owned(),
                )),
            );
        }
        state.leader_active = false;
        self.coord.cv.notify_all();
    }
}

enum RerankLeaderStep<'a> {
    Resolved(Result<Vec<f32>, InferError>),
    Continue(MutexGuard<'a, RerankQueueState>),
}

pub(in super::super) struct RerankBatchSubmitArgs {
    pub(in super::super) prefix_ids: Vec<u32>,
    pub(in super::super) encoded_docs: Vec<Vec<u32>>,
    pub(in super::super) full_prompts: Vec<Vec<u32>>,
    pub(in super::super) total_prompt_tokens: usize,
    pub(in super::super) max_allowed: usize,
    pub(in super::super) no_disk_cache: bool,
    pub(in super::super) yes_id: usize,
    pub(in super::super) no_id: usize,
}

impl RerankBatchCoordinator {
    #[must_use]
    pub(in super::super) fn new() -> Self {
        Self {
            in_flight_fast: AtomicUsize::new(0),
            state: Mutex::new(RerankQueueState {
                next_ticket_id: 1,
                in_flight: 0,
                leader_active: false,
                pending: Vec::new(),
                completed: BTreeMap::new(),
                batched_calls_total: 0,
                batched_reqs_total: 0,
                batched_docs_total: 0,
            }),
            cv: Condvar::new(),
        }
    }

    #[inline]
    #[must_use]
    pub(in super::super) fn in_flight(&self) -> usize {
        self.in_flight_fast.load(Ordering::Acquire)
    }

    #[must_use]
    pub(in super::super) fn stats(&self) -> RerankBatchStats {
        let Ok(state) = self.state.lock() else {
            return RerankBatchStats::default();
        };
        RerankBatchStats {
            batched_calls_total: state.batched_calls_total,
            batched_reqs_total: state.batched_reqs_total,
            batched_docs_total: state.batched_docs_total,
        }
    }

    pub(in super::super) fn enter(&self) -> RerankBatchGuard<'_> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.in_flight = state.in_flight.saturating_add(1);
        self.in_flight_fast.fetch_add(1, Ordering::AcqRel);
        RerankBatchGuard { coord: self }
    }

    pub(in super::super) fn submit_and_wait(
        &self,
        model: &CausalLmModel,
        graph: &MetalCausalGraph,
        args: RerankBatchSubmitArgs,
    ) -> Result<Vec<f32>, InferError> {
        let mut state = self.state.lock().map_err(|_| {
            InferError::InvalidRequest("rerank batch coordinator lock poisoned".to_owned())
        })?;
        let ticket_id = state.next_ticket_id;
        state.next_ticket_id = state.next_ticket_id.saturating_add(1);
        state.pending.push(PendingRerankTicket {
            ticket_id,
            prefix_ids: args.prefix_ids,
            encoded_docs: args.encoded_docs,
            full_prompts: args.full_prompts,
            total_prompt_tokens: args.total_prompt_tokens,
            max_allowed: args.max_allowed,
            no_disk_cache: args.no_disk_cache,
            yes_id: args.yes_id,
            no_id: args.no_id,
        });

        loop {
            if let Some(res) = state.completed.remove(&ticket_id) {
                return res;
            }
            if !state.leader_active {
                match self.run_as_leader(model, graph, ticket_id, state)? {
                    RerankLeaderStep::Resolved(res) => return res,
                    RerankLeaderStep::Continue(next_state) => {
                        state = next_state;
                        continue;
                    }
                }
            }

            let target = state.in_flight.clamp(1, MAX_EMBED_BATCH_SEQS);
            if state.pending.len() >= target {
                self.cv.notify_all();
            }
            let (next_state, _) = self
                .cv
                .wait_timeout(state, EMBED_FOLLOWER_POLL_SLICE)
                .map_err(|_| {
                    InferError::InvalidRequest("rerank batch coordinator wait poisoned".to_owned())
                })?;
            state = next_state;
        }
    }

    fn run_as_leader<'a>(
        &'a self,
        model: &CausalLmModel,
        graph: &MetalCausalGraph,
        my_ticket_id: u64,
        mut state: MutexGuard<'a, RerankQueueState>,
    ) -> Result<RerankLeaderStep<'a>, InferError> {
        state.leader_active = true;
        let mut leader_guard = RerankLeaderGuard {
            coord: self,
            in_flight_ids: Vec::new(),
            disarmed: false,
        };

        let deadline = Instant::now() + EMBED_COALESCE_WINDOW;
        loop {
            let target = state.in_flight.clamp(1, MAX_EMBED_BATCH_SEQS);
            let pending_docs: usize = state.pending.iter().map(|t| t.full_prompts.len()).sum();
            if state.pending.len() >= target || pending_docs >= MAX_EMBED_BATCH_SEQS {
                break;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            let (next_state, wait_res) = self.cv.wait_timeout(state, rem).map_err(|_| {
                InferError::InvalidRequest("rerank batch coordinator wait poisoned".to_owned())
            })?;
            state = next_state;
            if wait_res.timed_out() {
                break;
            }
        }

        let max_seq_len = graph.max_seq_len();
        let drained = drain_rerank_batch(&mut state.pending, my_ticket_id, max_seq_len);
        if drained.is_empty() {
            state.leader_active = false;
            leader_guard.disarmed = true;
            self.cv.notify_all();
            return Ok(RerankLeaderStep::Continue(state));
        }

        leader_guard.in_flight_ids = drained.iter().map(|t| t.ticket_id).collect();
        // STRICT LOCK ORDER: release rerank-batch mutex BEFORE acquiring slot lease / step permit.
        drop(state);

        let (batch_exec, total_docs, used_coalesced_kernel) =
            execute_rerank_coalesced(model, graph, &drained);

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if used_coalesced_kernel && drained.len() >= 2 {
            st.batched_calls_total = st.batched_calls_total.saturating_add(1);
            st.batched_reqs_total = st.batched_reqs_total.saturating_add(drained.len() as u64);
            st.batched_docs_total = st.batched_docs_total.saturating_add(total_docs as u64);
        }

        let mut my_result: Option<Result<Vec<f32>, InferError>> = None;
        for (ticket, res) in drained.into_iter().zip(batch_exec) {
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
            Ok(RerankLeaderStep::Resolved(res))
        } else {
            Ok(RerankLeaderStep::Continue(st))
        }
    }
}

fn drain_rerank_batch(
    pending: &mut Vec<PendingRerankTicket>,
    leader_ticket_id: u64,
    max_seq_len: usize,
) -> Vec<PendingRerankTicket> {
    let mut drained = Vec::new();
    let Some(pos) = pending.iter().position(|t| t.ticket_id == leader_ticket_id) else {
        return drained;
    };
    let first = pending.remove(pos);
    let mut total_seqs = first.full_prompts.len();
    let mut total_tokens = first.total_prompt_tokens;
    let first_budget = max_seq_len.min(first.max_allowed);
    let can_coalesce_first = total_seqs > 0
        && total_seqs < MAX_EMBED_BATCH_SEQS
        && total_tokens <= first_budget;
    drained.push(first);
    if !can_coalesce_first {
        return drained;
    }

    let mut remaining = Vec::new();
    for ticket in pending.drain(..) {
        let budget = max_seq_len.min(ticket.max_allowed);
        let t_seqs = ticket.full_prompts.len();
        let t_toks = ticket.total_prompt_tokens;
        if t_seqs > 0
            && total_seqs.saturating_add(t_seqs) <= MAX_EMBED_BATCH_SEQS
            && total_tokens.saturating_add(t_toks) <= budget
        {
            total_seqs = total_seqs.saturating_add(t_seqs);
            total_tokens = total_tokens.saturating_add(t_toks);
            drained.push(ticket);
        } else {
            remaining.push(ticket);
        }
    }
    *pending = remaining;
    drained
}

fn execute_rerank_coalesced(
    model: &CausalLmModel,
    graph: &MetalCausalGraph,
    drained: &[PendingRerankTicket],
) -> (Vec<Result<Vec<f32>, InferError>>, usize, bool) {
    let total_docs: usize = drained.iter().map(|t| t.full_prompts.len()).sum();
    if drained.len() == 1 {
        let t = &drained[0];
        let res = model
            .rerank_batch_metal_shared_prefix(MetalRerankBatchArgs {
                graph,
                prefix_ids: t.prefix_ids.clone(),
                encoded_docs: &t.encoded_docs,
                total_prompt_tokens: t.total_prompt_tokens,
                max_allowed: t.max_allowed,
                no_disk_cache: t.no_disk_cache,
                yes_id: t.yes_id,
                no_id: t.no_id,
            })
            .map(|(scores, _)| scores);
        return (vec![res], total_docs, false);
    }

    let h = model.arch.hidden_size;
    let total_tokens: usize = drained
        .iter()
        .flat_map(|t| t.full_prompts.iter())
        .map(Vec::len)
        .sum();
    let any_no_disk_cache = drained.iter().any(|t| t.no_disk_cache);
    let mut packed_ids = Vec::with_capacity(total_tokens);
    let mut offsets = Vec::with_capacity(total_docs + 1);
    offsets.push(0u32);
    for t in drained {
        for p in &t.full_prompts {
            packed_ids.extend_from_slice(p);
            offsets.push(packed_ids.len() as u32);
        }
    }

    let batch_res = model.run_metal_oneshot_slot_indexed(
        graph,
        "__rerank_batch__",
        &packed_ids,
        any_no_disk_cache,
        |g, _slot_idx| {
            let mut out_hiddens = vec![0.0f32; total_docs * h];
            if g.prefill_last_hidden_batch(&packed_ids, &offsets, &mut out_hiddens)
                .is_ok()
            {
                Ok(Some(out_hiddens))
            } else {
                Ok(None)
            }
        },
    );

    if let Ok(Some(out_hiddens)) = batch_res {
        let mut results = Vec::with_capacity(drained.len());
        let mut doc_cursor = 0usize;
        for t in drained {
            let count = t.full_prompts.len();
            let mut scores = Vec::with_capacity(count);
            let mut score_err: Option<InferError> = None;
            for d in 0..count {
                let idx = doc_cursor + d;
                match model.score_yes_no_hidden(&out_hiddens[idx * h..(idx + 1) * h], t.yes_id, t.no_id) {
                    Ok(s) => scores.push(s),
                    Err(e) => {
                        score_err = Some(e);
                        break;
                    }
                }
            }
            doc_cursor += count;
            if let Some(err) = score_err {
                results.push(Err(err));
            } else {
                results.push(Ok(scores));
            }
        }
        return (results, total_docs, true);
    }

    // Fallback when `prefill_last_hidden_batch` is unsupported on this backend/head_dim:
    // run each ticket cleanly outside the oneshot slot lock via shared-prefix path.
    let results = drained
        .iter()
        .map(|t| {
            model
                .rerank_batch_metal_shared_prefix(MetalRerankBatchArgs {
                    graph,
                    prefix_ids: t.prefix_ids.clone(),
                    encoded_docs: &t.encoded_docs,
                    total_prompt_tokens: t.total_prompt_tokens,
                    max_allowed: t.max_allowed,
                    no_disk_cache: t.no_disk_cache,
                    yes_id: t.yes_id,
                    no_id: t.no_id,
                })
                .map(|(scores, _)| scores)
        })
        .collect();
    (results, total_docs, false)
}

pub(in super::super) struct MetalRerankBatchArgs<'a> {
    pub(in super::super) graph: &'a MetalCausalGraph,
    pub(in super::super) prefix_ids: Vec<u32>,
    pub(in super::super) encoded_docs: &'a [Vec<u32>],
    pub(in super::super) total_prompt_tokens: usize,
    pub(in super::super) max_allowed: usize,
    pub(in super::super) no_disk_cache: bool,
    pub(in super::super) yes_id: usize,
    pub(in super::super) no_id: usize,
}

impl CausalLmModel {
    fn acquire_oneshot_metal_slot(
        &self,
        cache_salt: &str,
        tokens: &[u32],
        allow_reuse: bool,
        no_disk_cache: bool,
    ) -> Result<super::interleave::SlotLeaseGuard<'_>, InferError> {
        let never_cancel = AtomicBool::new(false);
        self.step_coordinator
            .acquire_oneshot_slot_lease(OneshotSlotLeaseArgs {
                cache_salt,
                prompt_tokens: tokens,
                priority: StepPriority::Normal,
                allow_reuse,
                no_disk_cache,
                metal_kv_prefix: &self.metal_kv_prefix,
                cancel: &never_cancel,
            })
    }

    /// Runs an embedding forward through the concurrent micro-batcher (zero-delay fast path at `c = 1`).
    pub(in super::super) fn embed_metal_microbatched(
        &self,
        graph: &MetalCausalGraph,
        ids: &[u32],
        no_disk_cache: bool,
    ) -> Result<Vec<f32>, InferError> {
        let _guard = self.embed_batch.enter();
        if self.embed_batch.in_flight() <= 1 {
            let h = self.arch.hidden_size;
            return self.run_metal_oneshot_slot(graph, "__embed__", ids, no_disk_cache, |g| {
                let mut hidden = vec![0.0f32; h];
                g.prefill_last_hidden(ids, 0, &mut hidden)?;
                Ok(hidden)
            });
        }
        self.embed_batch
            .submit_and_wait(self, graph, ids.to_vec(), no_disk_cache)
    }

    /// Packs a multi-text embedding request into `MAX_EMBED_BATCH_SEQS` (64) / `max_seq_len` chunks
    /// and executes each chunk in a single `prefill_last_hidden_batch` pass.
    pub(in super::super) fn embed_metal_batch_chunked(
        &self,
        graph: &MetalCausalGraph,
        tokenized: &[Vec<u32>],
        no_disk_cache: bool,
    ) -> Result<Vec<Vec<f32>>, InferError> {
        let seq_lens: Vec<usize> = tokenized.iter().map(Vec::len).collect();
        let chunks = plan_embed_batch_chunks(&seq_lens, MAX_EMBED_BATCH_SEQS, graph.max_seq_len());
        let mut all_hiddens = Vec::with_capacity(tokenized.len());
        for range in chunks {
            let seq_refs: Vec<&[u32]> = tokenized[range].iter().map(Vec::as_slice).collect();
            let (chunk_hiddens, _) = execute_embed_seqs(self, graph, &seq_refs, no_disk_cache)?;
            all_hiddens.extend(chunk_hiddens);
        }
        Ok(all_hiddens)
    }

    /// Runs a clean single-turn uncached Metal operation (embedding or fallback rerank)
    /// under `MetalExecutionCoordinator` lightweight slot lease + step arbitration.
    pub(in super::super) fn run_metal_oneshot_slot<T, F>(
        &self,
        graph: &MetalCausalGraph,
        cache_salt: &str,
        tokens: &[u32],
        no_disk_cache: bool,
        op: F,
    ) -> Result<T, InferError>
    where
        F: FnOnce(&MetalCausalGraph) -> Result<T, prism_hal::HalError>,
    {
        self.run_metal_oneshot_slot_indexed(graph, cache_salt, tokens, no_disk_cache, |g, _| op(g))
    }

    fn run_metal_oneshot_slot_indexed<T, F>(
        &self,
        graph: &MetalCausalGraph,
        cache_salt: &str,
        tokens: &[u32],
        no_disk_cache: bool,
        op: F,
    ) -> Result<T, InferError>
    where
        F: FnOnce(&MetalCausalGraph, usize) -> Result<T, prism_hal::HalError>,
    {
        let never_cancel = AtomicBool::new(false);
        let mut slot_lease =
            self.acquire_oneshot_metal_slot(cache_salt, tokens, false, no_disk_cache)?;
        let slot_idx = slot_lease.slot_idx;
        let step_permit = self.step_coordinator.acquire_step_token(StepAcquireArgs {
            req_id: slot_lease.req_id,
            slot_idx,
            priority: StepPriority::Normal,
            urgent_cleanup: false,
            check_stop_abort: false,
            graph,
            metal_kv_prefix: &self.metal_kv_prefix,
            metal_prefix_snapshot: &self.metal_prefix_snapshot,
            cancel: &never_cancel,
            stop_abort: None,
        })?;
        {
            let mut guard = self.metal_kv_prefix.lock().map_err(|_| {
                InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned())
            })?;
            guard.clear_slot(slot_idx);
            self.sync_metal_prefix_snapshot(&guard);
        }
        slot_lease.slot_dirtied = true;
        graph.select_kv_slot(slot_idx as u32)?;
        graph.reset_kv_slot(slot_idx as u32, no_disk_cache)?;
        let res = op(graph, slot_idx);
        let dirty = if no_disk_cache {
            graph.reset_kv_slot(slot_idx as u32, true).is_err()
        } else {
            res.is_err()
        };
        drop(step_permit);
        self.step_coordinator
            .release_slot_lease(slot_lease, dirty, no_disk_cache && dirty);
        Ok(res?)
    }

    pub(in super::super) fn rerank_batch_metal_shared_prefix(
        &self,
        args: MetalRerankBatchArgs<'_>,
    ) -> Result<(Vec<f32>, usize), InferError> {
        let MetalRerankBatchArgs {
            graph,
            prefix_ids,
            encoded_docs,
            total_prompt_tokens,
            max_allowed,
            no_disk_cache,
            yes_id,
            no_id,
        } = args;
        let never_cancel = AtomicBool::new(false);
        let mut slot_lease = self.acquire_oneshot_metal_slot(
            "__rerank__",
            &prefix_ids,
            !no_disk_cache,
            no_disk_cache,
        )?;
        let slot_idx = slot_lease.slot_idx;
        let leased_mask = self.step_coordinator.leased_slot_mask();
        let step_permit = self.step_coordinator.acquire_step_token(StepAcquireArgs {
            req_id: slot_lease.req_id,
            slot_idx,
            priority: StepPriority::Normal,
            urgent_cleanup: false,
            check_stop_abort: false,
            graph,
            metal_kv_prefix: &self.metal_kv_prefix,
            metal_prefix_snapshot: &self.metal_prefix_snapshot,
            cancel: &never_cancel,
            stop_abort: None,
        })?;
        let mut guard = self.metal_kv_prefix.lock().map_err(|_| {
            InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned())
        })?;
        if no_disk_cache {
            for s in guard.slots_for_salt("__rerank__") {
                if s == slot_idx || !leased_mask.get(s).copied().unwrap_or(false) {
                    guard.clear_slot(s);
                    graph.reset_kv_slot(s as u32, true)?;
                }
            }
            self.sync_metal_prefix_snapshot(&guard);
        }
        let mut prefix_cached_len = if no_disk_cache {
            0
        } else {
            guard
                .slots
                .get(slot_idx)
                .and_then(Option::as_ref)
                .map_or(0, |e| {
                    compute_slot_prefix_match(
                        &e.cache_salt,
                        &e.tokens,
                        "__rerank__",
                        &prefix_ids,
                        None,
                        true,
                    )
                })
        };
        graph.select_kv_slot(slot_idx as u32)?;
        if prefix_cached_len == 0 {
            guard.clear_slot(slot_idx);
            self.sync_metal_prefix_snapshot(&guard);
            graph.reset_kv_slot(slot_idx as u32, no_disk_cache)?;
        }
        slot_lease.slot_dirtied = true;

        let doc_lens: Vec<usize> = encoded_docs.iter().map(Vec::len).collect();
        let all_non_empty = doc_lens.iter().all(|&len| len > 0);
        let h = self.arch.hidden_size;
        let mut scores = Vec::with_capacity(encoded_docs.len());
        let mut done_docs = 0usize;

        if encoded_docs.len() >= 2 && all_non_empty {
            let sub_batches = plan_rerank_sub_batches(prefix_ids.len(), &doc_lens, max_allowed);
            let mut batch_cur_cached = prefix_cached_len;
            for range in sub_batches {
                let sub_docs = &encoded_docs[range.clone()];
                let sub_doc_tokens: usize = sub_docs.iter().map(Vec::len).sum();
                let mut concat_tokens = Vec::with_capacity(sub_doc_tokens);
                let mut doc_offsets = Vec::with_capacity(sub_docs.len() + 1);
                doc_offsets.push(0u32);
                for ids in sub_docs {
                    concat_tokens.extend_from_slice(ids);
                    doc_offsets.push(concat_tokens.len() as u32);
                }
                let mut hiddens = vec![0.0f32; sub_docs.len() * h];
                if graph
                    .prefill_rerank_batch(
                        &prefix_ids,
                        batch_cur_cached,
                        &concat_tokens,
                        &doc_offsets,
                        &mut hiddens,
                    )
                    .is_ok()
                {
                    batch_cur_cached = prefix_ids.len();
                    for d in 0..sub_docs.len() {
                        scores.push(self.score_yes_no_hidden(
                            &hiddens[d * h..(d + 1) * h],
                            yes_id,
                            no_id,
                        )?);
                    }
                    done_docs = range.end;
                } else {
                    if done_docs == 0 {
                        guard.clear_slot(slot_idx);
                        self.sync_metal_prefix_snapshot(&guard);
                        graph.reset_kv_slot(slot_idx as u32, no_disk_cache)?;
                        prefix_cached_len = 0;
                    } else {
                        // Prefix KV is already resident from earlier sub-batches; finish remaining serially.
                        prefix_cached_len = prefix_ids.len();
                    }
                    break;
                }
            }
            if done_docs == encoded_docs.len() {
                if no_disk_cache {
                    guard.clear_slot(slot_idx);
                    let _ = graph.reset_kv_slot(slot_idx as u32, true);
                } else {
                    guard.touch(slot_idx, "__rerank__".to_owned(), prefix_ids);
                }
                self.sync_metal_prefix_snapshot(&guard);
                drop(guard);
                drop(step_permit);
                self.step_coordinator
                    .release_slot_lease(slot_lease, false, false);
                return Ok((scores, total_prompt_tokens));
            }
        }

        let mut hidden = vec![0.0f32; h];
        if prefix_cached_len < prefix_ids.len()
            && let Err(err) = graph.prefill_last_hidden(
                &prefix_ids[prefix_cached_len..],
                prefix_cached_len,
                &mut hidden,
            )
        {
            guard.clear_slot(slot_idx);
            self.sync_metal_prefix_snapshot(&guard);
            let dirty = graph.reset_kv_slot(slot_idx as u32, no_disk_cache).is_err();
            drop(guard);
            drop(step_permit);
            self.step_coordinator
                .release_slot_lease(slot_lease, dirty, no_disk_cache && dirty);
            return Err(err.into());
        }

        for suffix_ids in &encoded_docs[done_docs..] {
            if !suffix_ids.is_empty()
                && let Err(err) =
                    graph.prefill_last_hidden(suffix_ids, prefix_ids.len(), &mut hidden)
            {
                if no_disk_cache {
                    guard.clear_slot(slot_idx);
                    self.sync_metal_prefix_snapshot(&guard);
                    let _ = graph.reset_kv_slot(slot_idx as u32, true);
                }
                return Err(err.into());
            }
            scores.push(self.score_yes_no_hidden(&hidden, yes_id, no_id)?);
        }
        if no_disk_cache {
            guard.clear_slot(slot_idx);
            let _ = graph.reset_kv_slot(slot_idx as u32, true);
        } else {
            guard.touch(slot_idx, "__rerank__".to_owned(), prefix_ids);
        }
        self.sync_metal_prefix_snapshot(&guard);
        drop(guard);
        drop(step_permit);
        self.step_coordinator
            .release_slot_lease(slot_lease, false, false);
        Ok((scores, total_prompt_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rerank_sub_batches_split_long_documents_without_dropping_any_item() {
        let doc_lens = [80usize, 90, 120, 60, 150];
        let batches = plan_rerank_sub_batches(100, &doc_lens, 300);
        assert_eq!(batches, vec![0..2, 2..4, 4..5]);
        let covered: Vec<usize> = batches.iter().flat_map(|r| r.clone()).collect();
        assert_eq!(covered, vec![0, 1, 2, 3, 4]);
        for r in batches {
            let sum_docs: usize = doc_lens[r].iter().sum();
            assert!(100 + sum_docs <= 300);
        }
    }

    #[test]
    fn embed_batch_chunks_respect_both_seq_limit_64_and_token_budget() {
        let short_lens = vec![4usize; 130];
        let seq_chunks = plan_embed_batch_chunks(&short_lens, MAX_EMBED_BATCH_SEQS, 4096);
        assert_eq!(MAX_EMBED_BATCH_SEQS, 64);
        assert_eq!(seq_chunks, vec![0..64, 64..128, 128..130]);

        let mixed_lens = [100usize, 150, 200, 120, 80];
        let tok_chunks = plan_embed_batch_chunks(&mixed_lens, 64, 300);
        assert_eq!(tok_chunks, vec![0..2, 2..3, 3..5]);
    }
}
