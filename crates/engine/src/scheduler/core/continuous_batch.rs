//! B > 1 Continuous Batch Planner: mixed chunked-prefill + multi-sequence decode stepping,
//! [`BlockTable`] binding, desktop memory-pressure yielding, and real
//! `PreemptionAction::SwapToPinnedRam` / `Recompute` execution state transitions.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use prism_hal::OsMemoryPressureSnapshot;

use super::{
    ChunkDecision, ChunkedPrefillConfig, ChunkedPrefillController, DEFAULT_AGING_THRESHOLD_STEPS,
    DEFAULT_SWAP_MIN_REMAINING_TOKENS, LpmWaitQueue, PreemptionAction, PreemptionPolicy,
    PrefillMode, QueuedRequest, RequestPriority,
};
use crate::error::InferError;
use crate::placement::arbitrator::{GranulePool, MemoryPressureYieldController, YieldDecision};
use crate::scheduler::kv_pool::{BlockTable, GranulePagedKvAllocator, KV_BLOCK_SIZE};

#[path = "continuous_batch_preempt.rs"]
mod preempt;
#[cfg(test)]
#[path = "continuous_batch_tests.rs"]
mod tests;

/// Execution lifecycle phase of a sequence inside [`ContinuousBatchPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceExecPhase {
    Prefilling,
    Decoding,
    SwappedPinned,
    RecomputeQueued,
}

/// Configuration for [`ContinuousBatchPlanner`].
#[derive(Debug, Clone)]
pub struct ContinuousBatchConfig {
    pub max_batch_size: usize,
    pub default_max_new_tokens: usize,
    pub aging_threshold_steps: u64,
    pub swap_min_remaining_tokens: usize,
    pub protect_high_priority: bool,
    pub prefill_config: ChunkedPrefillConfig,
}

impl ContinuousBatchConfig {
    #[must_use]
    pub fn new(max_batch_size: usize, prefill_config: ChunkedPrefillConfig) -> Self {
        Self {
            max_batch_size,
            default_max_new_tokens: 128,
            aging_threshold_steps: DEFAULT_AGING_THRESHOLD_STEPS,
            swap_min_remaining_tokens: DEFAULT_SWAP_MIN_REMAINING_TOKENS,
            protect_high_priority: true,
            prefill_config,
        }
    }
}

/// Tracked per-sequence execution state inside [`ContinuousBatchPlanner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchSequenceState {
    pub request_id: u64,
    pub priority: RequestPriority,
    pub admitted_seq: u64,
    pub enqueue_step: u64,
    pub cache_salt: String,
    pub model_id: String,
    pub prompt_tokens: Vec<u32>,
    pub matched_prefix_len: usize,
    pub prefilled_tokens: usize,
    pub decoded_tokens: usize,
    pub max_new_tokens: usize,
    pub no_disk_cache: bool,
    pub phase: SequenceExecPhase,
}

impl BatchSequenceState {
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.prefilled_tokens.saturating_add(self.decoded_tokens)
    }

    #[must_use]
    pub fn remaining_decode_tokens(&self) -> usize {
        self.max_new_tokens.saturating_sub(self.decoded_tokens)
    }
}

/// Scheduled prefill chunk bound to a sequence's physical [`BlockTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillChunkItem {
    pub request_id: u64,
    pub start_pos: usize,
    pub chunk_len: usize,
    pub tokens: Vec<u32>,
    pub block_table: BlockTable,
}

/// Scheduled single-token decode step bound to a sequence's physical [`BlockTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeStepItem {
    pub request_id: u64,
    pub token_pos: usize,
    pub block_table: BlockTable,
}

/// Real preemption transition executed against [`GranulePagedKvAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreemptionExecution {
    pub request_id: u64,
    pub action: PreemptionAction,
    pub freed_blocks: usize,
    pub volatile_zeroed: bool,
}

/// Output plan for one `B >= 1` continuous batching scheduler step.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchStepPlan {
    pub step_index: u64,
    pub prefill_mode: PrefillMode,
    pub chunk_decision: ChunkDecision,
    pub admitted: Vec<u64>,
    pub swapped_in: Vec<u64>,
    pub preemptions: Vec<PreemptionExecution>,
    pub decode_steps: Vec<DecodeStepItem>,
    pub prefill_steps: Vec<PrefillChunkItem>,
    pub admission_paused: bool,
    pub yield_decision: Option<YieldDecision>,
}

impl BatchStepPlan {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.decode_steps.is_empty() && self.prefill_steps.is_empty()
    }

    #[must_use]
    pub fn active_batch_size(&self) -> usize {
        self.decode_steps.len().saturating_add(self.prefill_steps.len())
    }

    #[must_use]
    pub fn total_scheduled_tokens(&self) -> usize {
        let prefill_tokens: usize = self.prefill_steps.iter().map(|p| p.chunk_len).sum();
        self.decode_steps.len().saturating_add(prefill_tokens)
    }
}

/// B > 1 continuous batch planner coordinating LPM queue admission, dual-mode chunked prefill,
/// paged KV `BlockTable` binding, desktop memory-pressure yielding, and LIFO preemption.
#[derive(Debug)]
pub struct ContinuousBatchPlanner {
    pub(super) config: ContinuousBatchConfig,
    step_index: u64,
    next_admitted_seq: u64,
    pub(super) wait_queue: LpmWaitQueue,
    pub(super) queued_max_new: BTreeMap<u64, usize>,
    prefill_ctrl: ChunkedPrefillController,
    pub(super) preemption_policy: PreemptionPolicy,
    pub(super) sequences: BTreeMap<u64, BatchSequenceState>,
}

impl ContinuousBatchPlanner {
    pub fn new(config: ContinuousBatchConfig) -> Result<Self, InferError> {
        if config.max_batch_size == 0 {
            return Err(InferError::InvalidRequest(
                "ContinuousBatchConfig requires max_batch_size >= 1".to_owned(),
            ));
        }
        let prefill_ctrl = ChunkedPrefillController::new(config.prefill_config.clone())?;
        let wait_queue = LpmWaitQueue::new(config.aging_threshold_steps);
        let preemption_policy =
            PreemptionPolicy::new(config.swap_min_remaining_tokens, config.protect_high_priority);
        Ok(Self {
            config,
            step_index: 0,
            next_admitted_seq: 1,
            wait_queue,
            queued_max_new: BTreeMap::new(),
            prefill_ctrl,
            preemption_policy,
            sequences: BTreeMap::new(),
        })
    }

    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub fn waiting_count(&self) -> usize {
        self.wait_queue.len()
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.sequences
            .values()
            .filter(|s| matches!(s.phase, SequenceExecPhase::Prefilling | SequenceExecPhase::Decoding))
            .count()
    }

    #[must_use]
    pub fn active_decode_count(&self) -> usize {
        self.sequences
            .values()
            .filter(|s| s.phase == SequenceExecPhase::Decoding)
            .count()
    }

    #[must_use]
    pub fn active_prefill_count(&self) -> usize {
        self.sequences
            .values()
            .filter(|s| s.phase == SequenceExecPhase::Prefilling)
            .count()
    }

    #[must_use]
    pub fn swapped_count(&self) -> usize {
        self.sequences
            .values()
            .filter(|s| s.phase == SequenceExecPhase::SwappedPinned)
            .count()
    }

    #[must_use]
    pub fn sequence_state(&self, request_id: u64) -> Option<&BatchSequenceState> {
        self.sequences.get(&request_id)
    }

    pub fn observe_decode_latency_ms(&mut self, decode_ms: f64) {
        self.prefill_ctrl.observe_decode_latency_ms(decode_ms);
    }

    /// Enqueues a request into the LPM wait queue with an explicit decode budget.
    pub fn enqueue(&mut self, req: QueuedRequest, max_new_tokens: usize) -> Result<(), InferError> {
        if req.prompt_tokens.is_empty() {
            return Err(InferError::InvalidRequest(
                "cannot enqueue request with empty prompt_tokens".to_owned(),
            ));
        }
        if self.sequences.contains_key(&req.request_id)
            || self.queued_max_new.contains_key(&req.request_id)
        {
            return Err(InferError::InvalidRequest(format!(
                "duplicate request_id {} in ContinuousBatchPlanner",
                req.request_id
            )));
        }
        self.queued_max_new.insert(req.request_id, max_new_tokens.max(1));
        self.wait_queue.push(req);
        Ok(())
    }

    /// Admits waiting or swapped-in sequences up to `max_batch_size` honoring LPM & priority.
    pub fn admit_ready_requests(&mut self, kv: &mut GranulePagedKvAllocator) -> Result<Vec<u64>, InferError> {
        let _ = self.run_preemptions(kv)?;
        let _ = self.try_swap_in_resumed(kv, None)?;
        self.try_admit_waiting(kv, None)
    }

    /// Synchronizes a sequence's matched prefix length after GPU/Radix slot preparation.
    pub fn sync_prefilled_tokens(
        &mut self,
        request_id: u64,
        prefilled_tokens: usize,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<(), InferError> {
        let Some(seq) = self.sequences.get_mut(&request_id) else {
            return Ok(());
        };
        let clamped = prefilled_tokens.min(seq.prompt_tokens.len());
        seq.matched_prefix_len = clamped;
        seq.prefilled_tokens = clamped;
        seq.phase = if clamped >= seq.prompt_tokens.len() {
            SequenceExecPhase::Decoding
        } else {
            SequenceExecPhase::Prefilling
        };
        kv.ensure_tokens_capacity(request_id, clamped.max(1))?;
        Ok(())
    }

    /// Cancels a waiting, active, or swapped request and frees/zeroes its KV blocks.
    pub fn cancel_request(&mut self, request_id: u64, kv: &mut GranulePagedKvAllocator) -> bool {
        let mut found = self.wait_queue.remove(request_id).is_some();
        found |= self.queued_max_new.remove(&request_id).is_some();
        if self.sequences.remove(&request_id).is_some() {
            kv.release_sequence(request_id);
            found = true;
        }
        found
    }

    /// Plans one mixed chunked-prefill + multi-sequence decode step without OS pressure signal.
    pub fn plan_step(&mut self, kv: &mut GranulePagedKvAllocator) -> Result<BatchStepPlan, InferError> {
        self.plan_step_internal(kv, None)
    }

    /// Plans the next single-sequence GPU execution step for `request_id` while factoring in all
    /// concurrently active decode/prefill sequences for `Solo` vs `Piggyback` chunk sizing.
    pub fn plan_step_for_request(
        &mut self,
        request_id: u64,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<BatchStepPlan, InferError> {
        let mut preemptions = self.run_preemptions(kv)?;
        let swapped_in = self.try_swap_in_resumed(kv, None)?;
        let admitted = self.try_admit_waiting(kv, None)?;
        preemptions.extend(self.ensure_decode_headroom(kv)?);

        let decode_ids = self.ordered_phase_ids(SequenceExecPhase::Decoding);
        let prefill_ids = self.ordered_phase_ids(SequenceExecPhase::Prefilling);
        let pending_prefill_tokens: usize = prefill_ids
            .iter()
            .filter_map(|id| self.sequences.get(id))
            .map(|s| s.prompt_tokens.len().saturating_sub(s.prefilled_tokens))
            .sum();
        let chunk_decision = self.prefill_ctrl.plan_chunk(decode_ids.len(), pending_prefill_tokens);

        let target_decode: Vec<u64> = decode_ids
            .into_iter()
            .filter(|&id| id == request_id)
            .collect();
        let target_prefill: Vec<u64> = prefill_ids
            .into_iter()
            .filter(|&id| id == request_id)
            .collect();
        let decode_steps = self.build_decode_steps(&target_decode, kv);
        let prefill_steps = if target_prefill.is_empty() {
            Vec::new()
        } else {
            let budget = if chunk_decision.chunk_tokens == 0 {
                super::CHUNK_ALIGNMENT
            } else {
                chunk_decision.chunk_tokens
            };
            self.build_prefill_steps(&target_prefill, budget, kv)?
        };

        Ok(BatchStepPlan {
            step_index: self.step_index,
            prefill_mode: chunk_decision.mode,
            chunk_decision,
            admitted,
            swapped_in,
            preemptions,
            decode_steps,
            prefill_steps,
            admission_paused: self.preemption_policy.is_admission_paused(),
            yield_decision: None,
        })
    }

    /// Evaluates desktop OS memory pressure, yields `GranulePool` & paged KV ceilings at this
    /// safe step boundary, executes real preemptions, and builds the next `BatchStepPlan`.
    pub fn plan_step_with_pressure(
        &mut self,
        kv: &mut GranulePagedKvAllocator,
        snapshot: &OsMemoryPressureSnapshot,
        now_ms: u64,
        yield_ctrl: &mut MemoryPressureYieldController,
        granule_pool: &mut GranulePool,
    ) -> Result<BatchStepPlan, InferError> {
        let (decision, _) = yield_ctrl.evaluate_and_apply_granules(snapshot, now_ms, granule_pool);
        kv.apply_granule_pool_ceiling(granule_pool);
        self.plan_step_internal(kv, Some(decision))
    }

    fn plan_step_internal(
        &mut self,
        kv: &mut GranulePagedKvAllocator,
        yield_decision: Option<YieldDecision>,
    ) -> Result<BatchStepPlan, InferError> {
        let mut preemptions = self.run_preemptions(kv)?;
        let swapped_in = self.try_swap_in_resumed(kv, yield_decision)?;
        let admitted = self.try_admit_waiting(kv, yield_decision)?;
        preemptions.extend(self.ensure_decode_headroom(kv)?);

        let decode_ids = self.ordered_phase_ids(SequenceExecPhase::Decoding);
        let prefill_ids = self.ordered_phase_ids(SequenceExecPhase::Prefilling);
        let pending_prefill_tokens: usize = prefill_ids
            .iter()
            .filter_map(|id| self.sequences.get(id))
            .map(|s| s.prompt_tokens.len().saturating_sub(s.prefilled_tokens))
            .sum();
        let chunk_decision = self.prefill_ctrl.plan_chunk(decode_ids.len(), pending_prefill_tokens);

        let decode_steps = self.build_decode_steps(&decode_ids, kv);
        let prefill_steps = self.build_prefill_steps(&prefill_ids, chunk_decision.chunk_tokens, kv)?;

        Ok(BatchStepPlan {
            step_index: self.step_index,
            prefill_mode: chunk_decision.mode,
            chunk_decision,
            admitted,
            swapped_in,
            preemptions,
            decode_steps,
            prefill_steps,
            admission_paused: self.preemption_policy.is_admission_paused(),
            yield_decision,
        })
    }

    fn build_decode_steps(
        &self,
        decode_ids: &[u64],
        kv: &mut GranulePagedKvAllocator,
    ) -> Vec<DecodeStepItem> {
        let mut decode_steps = Vec::with_capacity(decode_ids.len());
        for &id in decode_ids {
            let Some(target_tokens) = self.sequences.get(&id).map(|s| s.total_tokens() + 1) else {
                continue;
            };
            if kv.ensure_tokens_capacity(id, target_tokens).is_err() {
                continue;
            }
            if let Some(block_table) = kv.sequence_block_table(id).cloned() {
                decode_steps.push(DecodeStepItem {
                    request_id: id,
                    token_pos: target_tokens - 1,
                    block_table,
                });
            }
        }
        decode_steps
    }

    fn build_prefill_steps(
        &self,
        prefill_ids: &[u64],
        mut remaining_budget: usize,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<Vec<PrefillChunkItem>, InferError> {
        let mut prefill_steps = Vec::new();
        for &id in prefill_ids {
            if remaining_budget == 0 {
                break;
            }
            let Some((start_pos, unprefilled)) = self.sequences.get(&id).map(|s| {
                (s.prefilled_tokens, s.prompt_tokens.len().saturating_sub(s.prefilled_tokens))
            }) else {
                continue;
            };
            let current_cap = kv
                .sequence_block_table(id)
                .map_or(0, |t| t.logical_blocks() * KV_BLOCK_SIZE);
            let max_reach = current_cap.saturating_add(kv.free_block_count() * KV_BLOCK_SIZE);
            let take = unprefilled.min(remaining_budget).min(max_reach.saturating_sub(start_pos));
            if take == 0 {
                continue;
            }
            let target_tokens = start_pos + take;
            kv.ensure_tokens_capacity(id, target_tokens)?;
            let (Some(seq), Some(block_table)) =
                (self.sequences.get(&id), kv.sequence_block_table(id).cloned())
            else {
                continue;
            };
            prefill_steps.push(PrefillChunkItem {
                request_id: id,
                start_pos,
                chunk_len: take,
                tokens: seq.prompt_tokens[start_pos..target_tokens].to_vec(),
                block_table,
            });
            remaining_budget = remaining_budget.saturating_sub(take);
        }
        Ok(prefill_steps)
    }

    fn try_admit_waiting(
        &mut self,
        kv: &mut GranulePagedKvAllocator,
        yield_decision: Option<YieldDecision>,
    ) -> Result<Vec<u64>, InferError> {
        if self.preemption_policy.is_admission_paused()
            || kv.overage_blocks() > 0
            || matches!(yield_decision, Some(YieldDecision::Shrink { .. }))
        {
            return Ok(Vec::new());
        }
        let mut admitted = Vec::new();
        while self.active_count() < self.config.max_batch_size {
            let Some(req) = self.wait_queue.pop_next(self.step_index) else {
                break;
            };
            let matched = req.matched_prefix_len.min(req.prompt_tokens.len());
            if kv.free_block_count() < BlockTable::required_blocks_for_tokens(matched.max(1)) {
                self.wait_queue.push(req);
                break;
            }
            kv.allocate_sequence(req.request_id, &req.cache_salt, matched, req.no_disk_cache)?;
            let max_new = self
                .queued_max_new
                .remove(&req.request_id)
                .unwrap_or(self.config.default_max_new_tokens);
            let phase = if matched >= req.prompt_tokens.len() {
                SequenceExecPhase::Decoding
            } else {
                SequenceExecPhase::Prefilling
            };
            let admitted_seq = self.next_admitted_seq;
            self.next_admitted_seq = self.next_admitted_seq.saturating_add(1);
            let req_id = req.request_id;
            self.sequences.insert(
                req_id,
                BatchSequenceState {
                    request_id: req_id,
                    priority: req.priority,
                    admitted_seq,
                    enqueue_step: req.enqueue_step,
                    cache_salt: req.cache_salt,
                    model_id: req.model_id,
                    prompt_tokens: req.prompt_tokens,
                    matched_prefix_len: matched,
                    prefilled_tokens: matched,
                    decoded_tokens: 0,
                    max_new_tokens: max_new,
                    no_disk_cache: req.no_disk_cache,
                    phase,
                },
            );
            admitted.push(req_id);
        }
        Ok(admitted)
    }

    pub(super) fn ordered_phase_ids(&self, phase: SequenceExecPhase) -> Vec<u64> {
        let mut items: Vec<(Reverse<RequestPriority>, u64, u64)> = self
            .sequences
            .values()
            .filter(|s| s.phase == phase)
            .map(|s| (Reverse(s.priority), s.admitted_seq, s.request_id))
            .collect();
        items.sort_unstable();
        items.into_iter().map(|(_, _, id)| id).collect()
    }

    /// Commits progress from `plan`, advances `step_index`, and releases finished sequences.
    pub fn commit_step(
        &mut self,
        plan: &BatchStepPlan,
        eos_request_ids: &[u64],
        kv: &mut GranulePagedKvAllocator,
    ) -> Vec<u64> {
        for p in &plan.prefill_steps {
            if let Some(seq) = self.sequences.get_mut(&p.request_id) {
                seq.prefilled_tokens = (p.start_pos + p.chunk_len).min(seq.prompt_tokens.len());
                if seq.prefilled_tokens >= seq.prompt_tokens.len() {
                    seq.phase = SequenceExecPhase::Decoding;
                }
            }
        }
        for d in &plan.decode_steps {
            if let Some(seq) = self.sequences.get_mut(&d.request_id) {
                seq.decoded_tokens = seq.decoded_tokens.saturating_add(1);
            }
        }
        let finished: Vec<u64> = self
            .sequences
            .values()
            .filter(|s| {
                eos_request_ids.contains(&s.request_id)
                    || (s.phase == SequenceExecPhase::Decoding && s.decoded_tokens >= s.max_new_tokens)
            })
            .map(|s| s.request_id)
            .collect();
        for &id in &finished {
            self.sequences.remove(&id);
            kv.release_sequence(id);
        }
        self.step_index = self.step_index.saturating_add(1);
        finished
    }

    /// Advances decode progress for a single request (including multi-token speculative acceptances),
    /// releasing its KV allocation upon completion or EOS.
    pub fn commit_decoded_tokens(
        &mut self,
        request_id: u64,
        decoded_count: usize,
        eos: bool,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<bool, InferError> {
        let mut finished = eos;
        if let Some(seq) = self.sequences.get_mut(&request_id) {
            if decoded_count > 0 {
                let target_tokens = seq.total_tokens().saturating_add(decoded_count);
                let _ = kv.ensure_tokens_capacity(request_id, target_tokens);
                seq.decoded_tokens = seq.decoded_tokens.saturating_add(decoded_count);
            }
            if seq.phase == SequenceExecPhase::Decoding && seq.decoded_tokens >= seq.max_new_tokens {
                finished = true;
            }
        } else {
            finished = true;
        }
        if finished {
            self.sequences.remove(&request_id);
            kv.release_sequence(request_id);
        }
        self.step_index = self.step_index.saturating_add(1);
        Ok(finished)
    }
}
