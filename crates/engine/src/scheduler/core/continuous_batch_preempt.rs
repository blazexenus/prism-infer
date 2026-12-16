//! Preemption, desktop pressure-overage eviction, and L2 pinned-RAM swap-in helpers for
//! [`ContinuousBatchPlanner`].

use std::cmp::Reverse;

use super::{
    ContinuousBatchPlanner, PreemptionExecution, SequenceExecPhase,
};
use crate::error::InferError;
use crate::placement::arbitrator::YieldDecision;
use crate::scheduler::core::{
    ActiveSequenceInfo, PreemptionAction, PreemptionVictim, QueuedRequest, RequestPriority,
};
use crate::scheduler::kv_pool::{BlockTable, GranulePagedKvAllocator};

impl ContinuousBatchPlanner {
    pub(super) fn active_info_snapshot(&self, kv: &GranulePagedKvAllocator) -> Vec<ActiveSequenceInfo> {
        self.sequences
            .values()
            .filter(|s| matches!(s.phase, SequenceExecPhase::Prefilling | SequenceExecPhase::Decoding))
            .map(|s| ActiveSequenceInfo {
                request_id: s.request_id,
                priority: s.priority,
                admitted_seq: s.admitted_seq,
                allocated_blocks: kv
                    .sequence_block_table(s.request_id)
                    .map_or(0, BlockTable::logical_blocks),
                remaining_decode_tokens: s.remaining_decode_tokens(),
                no_disk_cache: s.no_disk_cache,
            })
            .collect()
    }

    pub(super) fn run_preemptions(
        &mut self,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<Vec<PreemptionExecution>, InferError> {
        let active = self.active_info_snapshot(kv);
        let plan = self.preemption_policy.evaluate(
            kv.free_block_count(),
            kv.effective_writable_blocks(),
            kv.available_pinned_blocks(),
            &active,
        );
        let mut executions = Vec::with_capacity(plan.victims.len());
        for victim in plan.victims {
            executions.push(self.execute_victim(victim, kv)?);
        }
        while kv.overage_blocks() > 0 {
            let Some(victim) = self.pick_extra_lifo_victim(kv) else {
                break;
            };
            executions.push(self.execute_victim(victim, kv)?);
        }
        Ok(executions)
    }

    pub(super) fn ensure_decode_headroom(
        &mut self,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<Vec<PreemptionExecution>, InferError> {
        let mut executions = Vec::new();
        loop {
            let needed: usize = self
                .sequences
                .values()
                .filter(|s| s.phase == SequenceExecPhase::Decoding)
                .map(|s| {
                    let cur_blocks = kv
                        .sequence_block_table(s.request_id)
                        .map_or(0, BlockTable::logical_blocks);
                    BlockTable::required_blocks_for_tokens(s.total_tokens() + 1)
                        .saturating_sub(cur_blocks)
                })
                .sum();
            if needed <= kv.free_block_count() {
                break;
            }
            let Some(victim) = self.pick_extra_lifo_victim(kv) else {
                break;
            };
            executions.push(self.execute_victim(victim, kv)?);
        }
        Ok(executions)
    }

    fn pick_extra_lifo_victim(&self, kv: &GranulePagedKvAllocator) -> Option<PreemptionVictim> {
        let active = self.active_info_snapshot(kv);
        if active.is_empty() {
            return None;
        }
        let non_high: Vec<&ActiveSequenceInfo> = active
            .iter()
            .filter(|s| !self.config.protect_high_priority || s.priority != RequestPriority::High)
            .collect();
        let candidates: Vec<&ActiveSequenceInfo> = if !non_high.is_empty() {
            non_high
        } else if active.len() > 1 {
            let leader_id = active
                .iter()
                .min_by_key(|s| (s.admitted_seq, s.request_id))
                .map(|s| s.request_id);
            active.iter().filter(|s| Some(s.request_id) != leader_id).collect()
        } else {
            active.iter().collect()
        };
        let chosen = candidates
            .into_iter()
            .max_by_key(|s| (Reverse(s.priority), s.admitted_seq, s.request_id))?;
        let action = self.preemption_policy.decide_action(chosen, kv.available_pinned_blocks());
        Some(PreemptionVictim {
            request_id: chosen.request_id,
            action,
            freed_blocks: chosen.allocated_blocks,
            requires_volatile_zero: chosen.no_disk_cache,
        })
    }

    fn execute_victim(
        &mut self,
        victim: PreemptionVictim,
        kv: &mut GranulePagedKvAllocator,
    ) -> Result<PreemptionExecution, InferError> {
        match victim.action {
            PreemptionAction::SwapToPinnedRam => {
                let freed = kv.swap_out_to_pinned_ram(victim.request_id)?;
                if let Some(seq) = self.sequences.get_mut(&victim.request_id) {
                    seq.phase = SequenceExecPhase::SwappedPinned;
                }
                Ok(PreemptionExecution {
                    request_id: victim.request_id,
                    action: PreemptionAction::SwapToPinnedRam,
                    freed_blocks: freed,
                    volatile_zeroed: victim.requires_volatile_zero,
                })
            }
            PreemptionAction::Recompute => {
                let freed = kv.release_sequence(victim.request_id);
                if let Some(seq) = self.sequences.remove(&victim.request_id) {
                    self.queued_max_new.insert(seq.request_id, seq.max_new_tokens);
                    self.wait_queue.push(QueuedRequest {
                        request_id: seq.request_id,
                        priority: seq.priority,
                        cache_salt: seq.cache_salt,
                        model_id: seq.model_id,
                        prompt_tokens: seq.prompt_tokens,
                        matched_prefix_len: 0,
                        enqueue_step: seq.enqueue_step,
                        no_disk_cache: seq.no_disk_cache,
                    });
                }
                Ok(PreemptionExecution {
                    request_id: victim.request_id,
                    action: PreemptionAction::Recompute,
                    freed_blocks: freed,
                    volatile_zeroed: victim.requires_volatile_zero,
                })
            }
        }
    }

    pub(super) fn try_swap_in_resumed(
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
        let swapped_ids = self.ordered_phase_ids(SequenceExecPhase::SwappedPinned);
        let mut restored = Vec::new();
        for id in swapped_ids {
            if self.active_count() >= self.config.max_batch_size {
                break;
            }
            let needed = self
                .sequences
                .get(&id)
                .map_or(0, |s| BlockTable::required_blocks_for_tokens(s.total_tokens()));
            if needed > kv.free_block_count() {
                continue;
            }
            kv.swap_in_from_pinned_ram(id)?;
            if let Some(seq) = self.sequences.get_mut(&id) {
                seq.phase = if seq.prefilled_tokens >= seq.prompt_tokens.len() {
                    SequenceExecPhase::Decoding
                } else {
                    SequenceExecPhase::Prefilling
                };
            }
            restored.push(id);
        }
        Ok(restored)
    }
}
