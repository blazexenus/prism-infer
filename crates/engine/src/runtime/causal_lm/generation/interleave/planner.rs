//! Live `ContinuousBatchPlanner` + unleased Metal KV slot selection helpers
//! for [`super::MetalExecutionCoordinator`].

use std::sync::RwLock;

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::scheduler::kv_pool::{
    GranulePagedKvAllocator, KV_BLOCK_SIZE, PagedKvLayout, compute_prefix_block_hashes,
};
use crate::scheduler::{
    CHUNK_ALIGNMENT, ChunkedPrefillConfig, ChunkedPrefillController, ContinuousBatchConfig,
    ContinuousBatchPlanner, PrefillMode, QueuedRequest,
};

use super::super::super::kv_prefix_pool::{
    GpuKvPrefixPool, MetalPrefixSnapshotSlots, compute_slot_prefix_match,
};
use super::MetalExecutionCoordinator;

pub(super) struct RetainedSlotBlocks {
    pub(super) cache_salt: String,
    pub(super) tokens: Vec<u32>,
    pub(super) phys_blocks: Vec<usize>,
    pub(super) last_used_seq: u64,
}

pub(super) struct PlannerRuntime {
    pub(super) planner: ContinuousBatchPlanner,
    pub(super) kv: GranulePagedKvAllocator,
    pub(super) gpu_paged_kv_active: bool,
    pub(super) retained_slots: Vec<Option<RetainedSlotBlocks>>,
    pub(super) retain_seq: u64,
}

pub(super) struct PlannerKvConfig {
    pub(super) max_seqs: usize,
    pub(super) max_seq_len: usize,
    pub(super) num_layers: usize,
    pub(super) kv_dim: usize,
    pub(super) gpu_paged_kv_active: bool,
    pub(super) gpu_physical_blocks: usize,
    pub(super) prefill_config: ChunkedPrefillConfig,
}

pub(super) fn build_planner_runtime(
    cfg: PlannerKvConfig,
    device: &HalDevice,
) -> Result<PlannerRuntime, InferError> {
    let slots = cfg.max_seqs.max(1);
    let total_blocks = if cfg.gpu_paged_kv_active && cfg.gpu_physical_blocks > 0 {
        cfg.gpu_physical_blocks.saturating_add(1).max(2)
    } else {
        let blocks_per_slot = cfg
            .max_seq_len
            .max(64)
            .saturating_add(KV_BLOCK_SIZE)
            .div_ceil(KV_BLOCK_SIZE);
        let active_blocks = slots.saturating_mul(blocks_per_slot);
        let headroom = (slots.saturating_mul(4)).max(active_blocks / 10 + 16);
        active_blocks
            .saturating_add(headroom)
            .max(slots.saturating_mul(8) + 16)
    };
    let layout = PagedKvLayout::new(cfg.num_layers.max(1), cfg.kv_dim.max(1), 0);
    let kv = GranulePagedKvAllocator::with_device_resident_blocks(
        total_blocks,
        layout,
        device.clone(),
    )?;
    let planner = ContinuousBatchPlanner::new(ContinuousBatchConfig::new(slots, cfg.prefill_config))?;
    Ok(PlannerRuntime {
        planner,
        kv,
        gpu_paged_kv_active: cfg.gpu_paged_kv_active,
        retained_slots: (0..slots).map(|_| None).collect(),
        retain_seq: 0,
    })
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

    if let Some((idx, _)) = pool
        .slots
        .iter()
        .enumerate()
        .filter(|(idx, _)| leased.get(*idx).and_then(|v| *v).is_none())
        .min_by_key(|(_, slot)| slot.as_ref().map_or(0, |e| e.last_used_seq))
    {
        return idx;
    }
    leased.iter().position(Option::is_none).unwrap_or(0)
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

pub(super) fn evict_retained_blocks_for_budget(
    rt: &mut PlannerRuntime,
    leased: &[Option<u64>],
    needed_free_blocks: usize,
) {
    while rt.kv.free_block_count() < needed_free_blocks {
        let victim = rt
            .retained_slots
            .iter()
            .enumerate()
            .filter(|(idx, slot)| {
                slot.is_some() && leased.get(*idx).and_then(|v| *v).is_none()
            })
            .min_by_key(|(_, slot)| slot.as_ref().map_or(u64::MAX, |s| s.last_used_seq))
            .map(|(idx, _)| idx);
        let Some(victim_idx) = victim else {
            break;
        };
        if let Some(old) = rt.retained_slots[victim_idx].take() {
            rt.kv.release_detached_blocks(&old.phys_blocks, false);
        }
    }
}

pub(super) fn retain_slot_blocks_on_success(
    rt: &mut PlannerRuntime,
    slot_idx: usize,
    req_id: u64,
    cache_salt: String,
    kv_tokens: Vec<u32>,
) {
    if !rt.gpu_paged_kv_active || slot_idx >= rt.retained_slots.len() {
        let _ = rt.planner.cancel_request(req_id, &mut rt.kv);
        return;
    }
    if kv_tokens.len() >= KV_BLOCK_SIZE {
        let hashes = compute_prefix_block_hashes(&kv_tokens);
        let _ = rt.kv.register_prefix_blocks(req_id, &hashes);
    }
    if let Some(old) = rt.retained_slots[slot_idx].take() {
        rt.kv.release_detached_blocks(&old.phys_blocks, false);
    }
    let detached = rt.kv.detach_sequence_blocks(req_id);
    let _ = rt.planner.cancel_request(req_id, &mut rt.kv);
    if let Some(phys_blocks) = detached {
        rt.retain_seq = rt.retain_seq.saturating_add(1);
        rt.retained_slots[slot_idx] = Some(RetainedSlotBlocks {
            cache_salt,
            tokens: kv_tokens,
            phys_blocks,
            last_used_seq: rt.retain_seq,
        });
    }
}

pub(super) fn clear_retained_slot_blocks(
    rt: &mut PlannerRuntime,
    slot_idx: usize,
    secure_zero: bool,
) {
    if let Some(old) = rt.retained_slots.get_mut(slot_idx).and_then(Option::take) {
        rt.kv.release_detached_blocks(&old.phys_blocks, secure_zero);
    }
}

pub(super) fn admit_planner_sequence(
    rt: &mut PlannerRuntime,
    leased: &[Option<u64>],
    slot_idx: usize,
    req_id: u64,
    args: &super::SlotLeaseArgs<'_>,
) -> Result<usize, InferError> {
    let tokens = if args.prompt_tokens.is_empty() {
        vec![0]
    } else {
        args.prompt_tokens.to_vec()
    };
    let match_min_swa = if rt.gpu_paged_kv_active {
        None
    } else {
        args.min_sliding_window
    };
    let retained_opt = rt.retained_slots.get_mut(slot_idx).and_then(Option::take);
    let mut retained_match = 0usize;
    let retained_candidate = if let Some(ret) = retained_opt {
        if rt.gpu_paged_kv_active && args.allow_reuse && !args.no_disk_cache && !tokens.is_empty() {
            let m = compute_slot_prefix_match(
                &ret.cache_salt,
                &ret.tokens,
                args.cache_salt,
                &tokens,
                match_min_swa,
                false,
            );
            if m > 0 {
                retained_match = m;
                Some(ret)
            } else {
                rt.kv.release_detached_blocks(&ret.phys_blocks, false);
                None
            }
        } else {
            rt.kv.release_detached_blocks(&ret.phys_blocks, args.no_disk_cache);
            None
        }
    } else {
        None
    };

    let prefix_hashes = if rt.gpu_paged_kv_active
        && !args.no_disk_cache
        && args.allow_reuse
        && tokens.len() > KV_BLOCK_SIZE
    {
        compute_prefix_block_hashes(&tokens[..tokens.len().saturating_sub(1)])
    } else {
        Vec::new()
    };
    let cow_matched_blocks = if !prefix_hashes.is_empty() {
        rt.kv
            .matching_prefix_blocks(args.cache_salt, &prefix_hashes, args.no_disk_cache)
    } else {
        0
    };
    let cow_hit_tokens = cow_matched_blocks
        .saturating_mul(KV_BLOCK_SIZE)
        .min(tokens.len().saturating_sub(1));
    let retained_to_bind = if cow_hit_tokens > retained_match {
        if let Some(ret) = retained_candidate {
            rt.kv.release_detached_blocks(&ret.phys_blocks, false);
        }
        None
    } else {
        retained_candidate
    };
    evict_retained_blocks_for_budget(rt, leased, 2);
    let enqueue_step = rt.planner.step_index();
    rt.planner.enqueue(
        QueuedRequest {
            request_id: req_id,
            priority: args.priority.to_request_priority(),
            cache_salt: args.cache_salt.to_owned(),
            model_id: args.model_id.to_owned(),
            prompt_tokens: tokens.clone(),
            matched_prefix_len: 0,
            enqueue_step,
            no_disk_cache: args.no_disk_cache,
        },
        args.max_new_tokens.max(1),
    )?;
    if let Err(err) = rt.planner.admit_ready_requests(&mut rt.kv) {
        if let Some(ret) = retained_to_bind {
            rt.kv.release_detached_blocks(&ret.phys_blocks, false);
        }
        rt.planner.cancel_request(req_id, &mut rt.kv);
        return Err(err);
    }

    let mut paged_hit_tokens = 0usize;
    if let Some(ret) = retained_to_bind {
        if let Ok(bound) = rt
            .kv
            .bind_retained_prefix_blocks(req_id, &ret.phys_blocks, retained_match)
            && bound > 0
        {
            paged_hit_tokens = bound.min(tokens.len().saturating_sub(1));
            let _ = rt
                .planner
                .sync_prefilled_tokens(req_id, paged_hit_tokens, &mut rt.kv);
        }
    } else if !prefix_hashes.is_empty()
        && let Ok(shared_blocks) = rt.kv.share_prefix_blocks(req_id, args.cache_salt, &prefix_hashes)
        && rt.gpu_paged_kv_active
        && shared_blocks > 0
    {
        paged_hit_tokens = shared_blocks
            .saturating_mul(KV_BLOCK_SIZE)
            .min(tokens.len().saturating_sub(1));
        let _ = rt
            .planner
            .sync_prefilled_tokens(req_id, paged_hit_tokens, &mut rt.kv);
    }
    Ok(paged_hit_tokens)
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

        let (planned_chunk, plan_opt, active_decode, active_prefill) =
            if let Some(rt) = state.planner_runtime.as_mut() {
                let active_decode = rt.planner.active_decode_count();
                let active_prefill = rt.planner.active_prefill_count().max(1);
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
                (
                    combined.min(pending).max(1),
                    Some(plan),
                    active_decode,
                    active_prefill,
                )
            } else {
                let chunk = prefill_ctrl
                    .plan_chunk(fallback_active_decode, pending)
                    .chunk_tokens
                    .max(1)
                    .min(pending);
                (chunk, None, fallback_active_decode, leased.max(1))
            };
        let chunk_len = if concurrent {
            if active_decode == 0 && fallback_active_decode == 0 {
                let cap = ((512 / active_prefill.max(1)) & !63).clamp(CHUNK_ALIGNMENT, 512);
                planned_chunk.clamp(1, cap)
            } else {
                planned_chunk.clamp(1, CHUNK_ALIGNMENT)
            }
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

    /// Plans one decode step and returns live `BlockTable` physical block IDs (`u32`)
    /// under a single coordinator mutex acquisition.
    pub(in super::super::super) fn plan_decode_step_and_block_table(
        &self,
        req_id: u64,
        required_tokens: usize,
    ) -> Result<Vec<u32>, InferError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal coordinator lock poisoned".to_owned()))?;
        let state_ref = &mut *state;
        let Some(rt) = state_ref.planner_runtime.as_mut() else {
            let needed = required_tokens.max(1).div_ceil(KV_BLOCK_SIZE);
            return Ok((1..=needed).map(|i| i as u32).collect());
        };
        let _ = rt.planner.plan_step_for_request(req_id, &mut rt.kv)?;
        Self::block_table_u32_with_runtime(rt, &state_ref.leased_slots, req_id, required_tokens)
    }

    /// Ensures physical blocks for `required_tokens` and returns the live `BlockTable`
    /// physical block IDs (`u32`) for `VarlenBatchInput`.
    pub(in super::super::super) fn block_table_u32_for_request(
        &self,
        req_id: u64,
        required_tokens: usize,
    ) -> Result<Vec<u32>, InferError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal coordinator lock poisoned".to_owned()))?;
        let state_ref = &mut *state;
        let Some(rt) = state_ref.planner_runtime.as_mut() else {
            let needed = required_tokens.max(1).div_ceil(KV_BLOCK_SIZE);
            return Ok((1..=needed).map(|i| i as u32).collect());
        };
        Self::block_table_u32_with_runtime(rt, &state_ref.leased_slots, req_id, required_tokens)
    }

    fn block_table_u32_with_runtime(
        rt: &mut PlannerRuntime,
        leased_slots: &[Option<u64>],
        req_id: u64,
        required_tokens: usize,
    ) -> Result<Vec<u32>, InferError> {
        let cur_blocks = rt
            .kv
            .sequence_block_table(req_id)
            .map_or(0, |t| t.logical_blocks());
        let extra_needed = required_tokens
            .max(1)
            .div_ceil(KV_BLOCK_SIZE)
            .saturating_sub(cur_blocks);
        if extra_needed > 0 {
            evict_retained_blocks_for_budget(rt, leased_slots, extra_needed);
        }
        rt.kv.ensure_tokens_capacity(req_id, required_tokens.max(1))?;
        let Some(table) = rt.kv.sequence_block_table(req_id) else {
            return Err(InferError::InvalidRequest(format!(
                "missing BlockTable for active sequence {req_id}"
            )));
        };
        Ok(table
            .physical_blocks()
            .iter()
            .map(|&id| u32::try_from(id).unwrap_or(0))
            .collect())
    }

    /// Registers full 16-token prompt blocks in the CoW prefix index on prefill completion.
    pub(in super::super::super) fn register_cow_prefix_blocks(
        &self,
        req_id: u64,
        tokens: &[u32],
        no_disk_cache: bool,
    ) -> Result<usize, InferError> {
        if no_disk_cache || tokens.len() < KV_BLOCK_SIZE {
            return Ok(0);
        }
        let Ok(mut state) = self.state.lock() else {
            return Ok(0);
        };
        let Some(rt) = state.planner_runtime.as_mut() else {
            return Ok(0);
        };
        let hashes = compute_prefix_block_hashes(tokens);
        rt.kv.register_prefix_blocks(req_id, &hashes)
    }

    /// Returns a snapshot of live `GranulePagedKvAllocator` stats if initialized.
    pub(in super::super::super) fn paged_kv_stats(&self) -> Option<crate::scheduler::kv_pool::PagedKvStats> {
        let Ok(state) = self.state.lock() else {
            return None;
        };
        state.planner_runtime.as_ref().map(|rt| rt.kv.stats())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::*;
    use crate::runtime::causal_lm::generation::interleave::{SlotLeaseArgs, StepPriority};

    #[test]
    fn bos_1token_retained_slot_match_does_not_block_global_cow_prefix_hit()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut rt = build_planner_runtime(
            PlannerKvConfig {
                max_seqs: 4,
                max_seq_len: 512,
                num_layers: 2,
                kv_dim: 64,
                gpu_paged_kv_active: true,
                gpu_physical_blocks: 128,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
            },
            &dev,
        )?;
        let cancel = AtomicBool::new(false);
        let prefix_pool = Mutex::new(GpuKvPrefixPool::new(4));
        let leased = vec![None; 4];

        // Request 1 on slot 0 establishes a 64-token (4-block) shared prefix in global CoW index.
        let mut prompt1: Vec<u32> = vec![1];
        prompt1.extend(100..163_u32);
        prompt1.push(900);
        let hit1 = admit_planner_sequence(
            &mut rt,
            &leased,
            0,
            1,
            &SlotLeaseArgs {
                model_id: "m",
                cache_salt: "tenant:cow",
                prompt_tokens: &prompt1,
                max_new_tokens: 8,
                priority: StepPriority::Normal,
                allow_reuse: true,
                no_disk_cache: false,
                check_stop_abort: false,
                min_sliding_window: None,
                device: &dev,
                max_seq_len: 512,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
                metal_kv_prefix: &prefix_pool,
                cancel: &cancel,
                stop_abort: None,
            },
        )?;
        assert_eq!(hit1, 0);
        rt.planner.sync_prefilled_tokens(1, prompt1.len(), &mut rt.kv)?;
        retain_slot_blocks_on_success(&mut rt, 0, 1, "tenant:cow".to_owned(), prompt1.clone());

        // Request 2 on slot 1 leaves an unrelated prompt sharing only `<bos>` = 1 at pos 0.
        let mut prompt2: Vec<u32> = vec![1];
        prompt2.extend(5000..5035_u32);
        let _ = admit_planner_sequence(
            &mut rt,
            &leased,
            1,
            2,
            &SlotLeaseArgs {
                model_id: "m",
                cache_salt: "tenant:cow",
                prompt_tokens: &prompt2,
                max_new_tokens: 8,
                priority: StepPriority::Normal,
                allow_reuse: true,
                no_disk_cache: false,
                check_stop_abort: false,
                min_sliding_window: None,
                device: &dev,
                max_seq_len: 512,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
                metal_kv_prefix: &prefix_pool,
                cancel: &cancel,
                stop_abort: None,
            },
        )?;
        rt.planner.sync_prefilled_tokens(2, prompt2.len(), &mut rt.kv)?;
        retain_slot_blocks_on_success(&mut rt, 1, 2, "tenant:cow".to_owned(), prompt2);

        // Request 3 lands on slot 1 (which has `<bos>` 1-token retained match) while sharing 64 tokens
        // with Request 1 in global CoW prefix_index. Global CoW (64 > 1) must win.
        let mut prompt3: Vec<u32> = vec![1];
        prompt3.extend(100..163_u32);
        prompt3.push(777);
        let hit3 = admit_planner_sequence(
            &mut rt,
            &leased,
            1,
            3,
            &SlotLeaseArgs {
                model_id: "m",
                cache_salt: "tenant:cow",
                prompt_tokens: &prompt3,
                max_new_tokens: 8,
                priority: StepPriority::Normal,
                allow_reuse: true,
                no_disk_cache: false,
                check_stop_abort: false,
                min_sliding_window: None,
                device: &dev,
                max_seq_len: 512,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
                metal_kv_prefix: &prefix_pool,
                cancel: &cancel,
                stop_abort: None,
            },
        )?;
        assert_eq!(hit3, 64);
        assert!(rt.kv.cow_stats().cow_prefix_hits_total >= 4);
        let _ = rt.planner.cancel_request(3, &mut rt.kv);
        clear_retained_slot_blocks(&mut rt, 0, false);
        assert_eq!(rt.kv.stats().used_blocks, 0);
        Ok(())
    }

    #[test]
    fn gpu_paged_kv_active_ignores_min_sliding_window_prefix_zeroing()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut rt = build_planner_runtime(
            PlannerKvConfig {
                max_seqs: 2,
                max_seq_len: 512,
                num_layers: 2,
                kv_dim: 64,
                gpu_paged_kv_active: true,
                gpu_physical_blocks: 128,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
            },
            &dev,
        )?;
        let cancel = AtomicBool::new(false);
        let prefix_pool = Mutex::new(GpuKvPrefixPool::new(2));
        let leased = vec![None; 2];

        let prompt1: Vec<u32> = (1..=80_u32).collect();
        let _ = admit_planner_sequence(
            &mut rt,
            &leased,
            0,
            1,
            &SlotLeaseArgs {
                model_id: "m",
                cache_salt: "tenant:swa",
                prompt_tokens: &prompt1,
                max_new_tokens: 8,
                priority: StepPriority::Normal,
                allow_reuse: true,
                no_disk_cache: false,
                check_stop_abort: false,
                min_sliding_window: Some(32),
                device: &dev,
                max_seq_len: 512,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
                metal_kv_prefix: &prefix_pool,
                cancel: &cancel,
                stop_abort: None,
            },
        )?;
        rt.planner.sync_prefilled_tokens(1, prompt1.len(), &mut rt.kv)?;
        retain_slot_blocks_on_success(&mut rt, 0, 1, "tenant:swa".to_owned(), prompt1);

        // Diverges at pos 65 (< 80) while min_sliding_window = Some(32): under Paged KV, prefix reuse
        // must NOT be zeroed to 0.
        let mut prompt2: Vec<u32> = (1..=65_u32).collect();
        prompt2.push(9999);
        let hit2 = admit_planner_sequence(
            &mut rt,
            &leased,
            0,
            2,
            &SlotLeaseArgs {
                model_id: "m",
                cache_salt: "tenant:swa",
                prompt_tokens: &prompt2,
                max_new_tokens: 8,
                priority: StepPriority::Normal,
                allow_reuse: true,
                no_disk_cache: false,
                check_stop_abort: false,
                min_sliding_window: Some(32),
                device: &dev,
                max_seq_len: 512,
                prefill_config: ChunkedPrefillConfig::new(256, 10.0, 0.1),
                metal_kv_prefix: &prefix_pool,
                cancel: &cancel,
                stop_abort: None,
            },
        )?;
        assert_eq!(hit2, 65);
        Ok(())
    }
}
