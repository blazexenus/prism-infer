//! Live `ContinuousBatchPlanner` + unleased Metal KV slot selection helpers
//! for [`super::MetalExecutionCoordinator`].

use std::sync::RwLock;

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::scheduler::kv_pool::{GranulePagedKvAllocator, KV_BLOCK_SIZE, PagedKvLayout};
use crate::scheduler::{
    CHUNK_ALIGNMENT, ChunkedPrefillConfig, ChunkedPrefillController, ContinuousBatchConfig,
    ContinuousBatchPlanner, PrefillMode, QueuedRequest,
};

use super::super::super::kv_prefix_pool::{
    GpuKvPrefixPool, MetalPrefixSnapshotSlots, compute_slot_prefix_match,
};
use super::MetalExecutionCoordinator;

pub(super) struct PlannerRuntime {
    pub(super) planner: ContinuousBatchPlanner,
    pub(super) kv: GranulePagedKvAllocator,
}

pub(super) fn build_planner_runtime(
    slot_count: usize,
    max_seq_len: usize,
    prefill_config: ChunkedPrefillConfig,
    device: &HalDevice,
) -> Result<PlannerRuntime, InferError> {
    let slots = slot_count.max(1);
    let blocks_per_slot = max_seq_len
        .max(64)
        .saturating_add(KV_BLOCK_SIZE)
        .div_ceil(KV_BLOCK_SIZE);
    let active_blocks = slots.saturating_mul(blocks_per_slot);
    let headroom = (slots.saturating_mul(4)).max(active_blocks / 10 + 16);
    let total_blocks = active_blocks
        .saturating_add(headroom)
        .max(slots.saturating_mul(8) + 16);
    let kv = GranulePagedKvAllocator::with_total_blocks(
        total_blocks,
        PagedKvLayout::new(1, 1, 0),
        device.clone(),
    )?;
    let planner = ContinuousBatchPlanner::new(ContinuousBatchConfig::new(slots, prefill_config))?;
    Ok(PlannerRuntime { planner, kv })
}

pub(super) fn pick_unleased_slot(
    pool: &GpuKvPrefixPool,
    leased: &[Option<u64>],
    cache_salt: &str,
    prompt_tokens: &[u32],
    min_sliding_window: Option<usize>,
    allow_reuse: bool,
    no_disk_cache: bool,
) -> usize {
    if leased.iter().all(Option::is_none) {
        if allow_reuse && !no_disk_cache && !prompt_tokens.is_empty() {
            return pool
                .select_slot_for_prompt(
                    cache_salt,
                    prompt_tokens,
                    min_sliding_window,
                    true,
                    false,
                )
                .0;
        }
        return pool.pick_free_or_lru_slot();
    }
    if allow_reuse && !no_disk_cache && !prompt_tokens.is_empty() {
        let mut best: Option<(usize, usize, u64)> = None;
        for (idx, entry_opt) in pool.slots.iter().enumerate() {
            if leased.get(idx).and_then(|v| *v).is_some() {
                continue;
            }
            let Some(entry) = entry_opt else {
                continue;
            };
            let matched = compute_slot_prefix_match(
                &entry.cache_salt,
                &entry.tokens,
                cache_salt,
                prompt_tokens,
                min_sliding_window,
                false,
            );
            if matched > 0
                && best.is_none_or(|(_, best_len, best_seq)| {
                    matched > best_len
                        || (matched == best_len && entry.last_used_seq > best_seq)
                })
            {
                best = Some((idx, matched, entry.last_used_seq));
            }
        }
        if let Some((idx, _, _)) = best {
            return idx;
        }
    }

    if let Some((idx, _)) = pool
        .slots
        .iter()
        .enumerate()
        .find(|(idx, slot)| leased.get(*idx).and_then(|v| *v).is_none() && slot.is_none())
    {
        return idx;
    }

    pool.slots
        .iter()
        .enumerate()
        .filter(|(idx, _)| leased.get(*idx).and_then(|v| *v).is_none())
        .min_by_key(|(_, slot)| slot.as_ref().map_or(0, |e| e.last_used_seq))
        .map_or(0, |(idx, _)| idx)
}

pub(in super::super::super) fn sync_snapshot_from_pool(
    pool: &GpuKvPrefixPool,
    snapshot_lock: &RwLock<MetalPrefixSnapshotSlots>,
) {
    let snapshot: MetalPrefixSnapshotSlots = pool
        .slots
        .iter()
        .map(|slot| slot.as_ref().map(|e| (e.cache_salt.clone(), e.tokens.clone())))
        .collect();
    let replaced = match snapshot_lock.write() {
        Ok(mut guard) => std::mem::replace(&mut *guard, snapshot),
        Err(poisoned) => std::mem::replace(&mut *poisoned.into_inner(), snapshot),
    };
    drop(replaced);
}

pub(super) fn admit_planner_sequence(
    rt: &mut PlannerRuntime,
    req_id: u64,
    args: &super::SlotLeaseArgs<'_>,
) -> Result<(), InferError> {
    let tokens = if args.prompt_tokens.is_empty() {
        vec![0]
    } else {
        args.prompt_tokens.to_vec()
    };
    let enqueue_step = rt.planner.step_index();
    rt.planner.enqueue(
        QueuedRequest {
            request_id: req_id,
            priority: args.priority.to_request_priority(),
            cache_salt: args.cache_salt.to_owned(),
            model_id: args.model_id.to_owned(),
            prompt_tokens: tokens,
            matched_prefix_len: 0,
            enqueue_step,
            no_disk_cache: args.no_disk_cache,
        },
        args.max_new_tokens.max(1),
    )?;
    if let Err(err) = rt.planner.admit_ready_requests(&mut rt.kv) {
        rt.planner.cancel_request(req_id, &mut rt.kv);
        return Err(err);
    }
    Ok(())
}

impl MetalExecutionCoordinator {
    pub(in super::super::super) fn sync_prefilled_tokens(
        &self,
        req_id: u64,
        prefilled_tokens: usize,
    ) -> Result<(), InferError> {
        let Ok(mut state) = self.state.lock() else {
            return Ok(());
        };
        if let Some(rt) = state.planner_runtime.as_mut() {
            rt.planner
                .sync_prefilled_tokens(req_id, prefilled_tokens, &mut rt.kv)?;
        }
        Ok(())
    }

    /// Computes chunk budget for `req_id` via `ContinuousBatchPlanner` + local `ChunkedPrefillController`,
    /// tightening chunks to `CHUNK_ALIGNMENT` (`64`) under concurrent request pressure.
    pub(in super::super::super) fn plan_prefill_chunk(
        &self,
        req_id: u64,
        prefill_ctrl: &mut ChunkedPrefillController,
        fallback_active_decode: usize,
        pending: usize,
    ) -> Result<(usize, Option<crate::scheduler::BatchStepPlan>), InferError> {
        let Ok(mut state) = self.state.lock() else {
            let chunk = prefill_ctrl
                .plan_chunk(fallback_active_decode, pending)
                .chunk_tokens
                .max(1)
                .min(pending);
            return Ok((chunk, None));
        };
        let leased = state.leased_slots.iter().flatten().count();
        let concurrent =
            leased > 1 || !state.slot_waiters.is_empty() || !state.waiting_steps.is_empty();

        let (planned_chunk, plan_opt) = if let Some(rt) = state.planner_runtime.as_mut() {
            let plan = rt.planner.plan_step_for_request(req_id, &mut rt.kv)?;
            let planner_chunk = plan
                .prefill_steps
                .iter()
                .map(|p| p.chunk_len)
                .sum::<usize>();
            let ctrl_dec = prefill_ctrl.plan_chunk(
                plan.chunk_decision
                    .decode_reserved_tokens
                    .max(fallback_active_decode),
                pending,
            );
            let combined = if planner_chunk > 0 {
                planner_chunk.min(ctrl_dec.chunk_tokens.max(CHUNK_ALIGNMENT))
            } else if ctrl_dec.mode == PrefillMode::Piggyback {
                CHUNK_ALIGNMENT
            } else {
                ctrl_dec.chunk_tokens.max(1)
            };
            (combined.min(pending).max(1), Some(plan))
        } else {
            let chunk = prefill_ctrl
                .plan_chunk(fallback_active_decode, pending)
                .chunk_tokens
                .max(1)
                .min(pending);
            (chunk, None)
        };
        let chunk_len = if concurrent {
            planned_chunk.clamp(1, CHUNK_ALIGNMENT)
        } else {
            planned_chunk
        };
        Ok((chunk_len, plan_opt))
    }

    pub(in super::super::super) fn commit_prefill_chunk(
        &self,
        req_id: u64,
        plan: Option<crate::scheduler::BatchStepPlan>,
        tokens_consumed: usize,
        chunk_end_pos: usize,
    ) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if let Some(rt) = state.planner_runtime.as_mut() {
            if let Some(p) = plan
                && !p.prefill_steps.is_empty()
            {
                let _ = rt.planner.commit_step(&p, &[], &mut rt.kv);
            }
            if tokens_consumed > 0 {
                let _ = rt
                    .planner
                    .sync_prefilled_tokens(req_id, chunk_end_pos, &mut rt.kv);
            }
            state.stats.planner_steps_committed =
                state.stats.planner_steps_committed.saturating_add(1);
        }
    }

    pub(in super::super::super) fn plan_decode_step(
        &self,
        req_id: u64,
    ) -> Result<Option<crate::scheduler::BatchStepPlan>, InferError> {
        let Ok(mut state) = self.state.lock() else {
            return Ok(None);
        };
        let Some(rt) = state.planner_runtime.as_mut() else {
            return Ok(None);
        };
        Ok(Some(rt.planner.plan_step_for_request(req_id, &mut rt.kv)?))
    }

    pub(in super::super::super) fn commit_decode_step(
        &self,
        req_id: u64,
        accepted_count: usize,
        eos: bool,
        elapsed_us: u64,
    ) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if elapsed_us > 0 {
            state.last_step_micros.insert(req_id, elapsed_us);
        }
        if let Some(rt) = state.planner_runtime.as_mut() {
            let _ = rt
                .planner
                .commit_decoded_tokens(req_id, accepted_count, eos, &mut rt.kv);
            if elapsed_us > 0 {
                rt.planner
                    .observe_decode_latency_ms(elapsed_us as f64 / 1_000.0);
            }
            state.stats.planner_steps_committed =
                state.stats.planner_steps_committed.saturating_add(1);
        }
    }
}
