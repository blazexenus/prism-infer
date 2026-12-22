//! Wave 4 Metal KV/GDN multi-slot routing, L2/L3 eviction/restore, and non-blocking prefix lookup.

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::scheduler::ChunkedPrefillController;
use crate::scheduler::kv_pool::GdnAnchorBoundary;
use crate::scheduler::nvme_kv::NvmeKvTierPool;

use super::super::super::kv_prefix_pool::compute_slot_prefix_match;
use super::super::super::{CausalLmModel, GpuKvPrefixPool};
use super::super::chunked_prefill::MetalChunkPrefillArgs;
use super::super::interleave::StepAcquireArgs;
use super::gdn_anchors::{
    CaptureMetalGdnAnchorArgs, DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES, MetalGdnAnchorCache,
};
use super::slot_swap::{EvictSlotArgs, MetalSlotSwapPool};

/// Consolidated Wave 4 Metal runtime state (GPU GDN anchor cache + L2/L3 KV slot swap pool).
pub(crate) struct MetalWave4Runtime {
    pub(crate) gdn_anchors: MetalGdnAnchorCache,
    pub(crate) slot_swap: MetalSlotSwapPool,
}

impl MetalWave4Runtime {
    pub(crate) fn new() -> Self {
        Self {
            gdn_anchors: MetalGdnAnchorCache::new(DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES),
            slot_swap: MetalSlotSwapPool::new(),
        }
    }
}

pub(crate) struct PrepareMetalSlotArgs<'a> {
    pub(crate) graph: &'a MetalCausalGraph,
    pub(crate) leased_slot: usize,
    pub(crate) leased_slots: &'a [bool],
    pub(crate) cache_salt: &'a str,
    pub(crate) prompt_ids: &'a [u32],
    pub(crate) min_sliding_window: Option<usize>,
    pub(crate) allow_reuse: bool,
    pub(crate) no_disk_cache: bool,
    pub(crate) has_gdn: bool,
    pub(crate) nvme: Option<&'a NvmeKvTierPool>,
}

pub(in crate::runtime::causal_lm::generation) struct MetalSlotPrepareOutcome {
    pub(in crate::runtime::causal_lm::generation) radix_hit_tokens: usize,
    pub(in crate::runtime::causal_lm::generation) disk_write_bytes: u64,
}

struct EvictSlotEntryArgs<'a> {
    graph: &'a MetalCausalGraph,
    wave4: &'a mut MetalWave4Runtime,
    slot_idx: usize,
    evicted: super::super::super::GpuKvSlotEntry,
    min_swa: Option<usize>,
    no_disk_cache: bool,
    nvme: Option<&'a NvmeKvTierPool>,
}

impl CausalLmModel {
    fn lock_wave4(&self) -> Result<std::sync::MutexGuard<'_, MetalWave4Runtime>, InferError> {
        self.metal_wave4
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal wave4 lock poisoned".to_owned()))
    }

    fn evict_slot_entry_to_l2_l3(&self, args: EvictSlotEntryArgs<'_>) -> u64 {
        let EvictSlotEntryArgs {
            graph,
            wave4,
            slot_idx,
            evicted,
            min_swa,
            no_disk_cache,
            nvme,
        } = args;
        if min_swa.is_some_and(|w| evicted.tokens.len() > w) {
            return 0;
        }
        match wave4.slot_swap.evict_slot_tracked(EvictSlotArgs {
            graph,
            device: &self.device,
            slot_idx: slot_idx as u32,
            cache_salt: &evicted.cache_salt,
            tokens: &evicted.tokens,
            no_disk_cache,
            nvme,
        }) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(slot = slot_idx, error = %err, "metal slot L2/L3 swap skipped");
                0
            }
        }
    }

    pub(in crate::runtime::causal_lm::generation) fn prepare_metal_slot_for_run(
        &self,
        guard: &mut GpuKvPrefixPool,
        args: PrepareMetalSlotArgs<'_>,
    ) -> Result<MetalSlotPrepareOutcome, InferError> {
        let PrepareMetalSlotArgs {
            graph,
            leased_slot,
            leased_slots,
            cache_salt,
            prompt_ids,
            min_sliding_window,
            allow_reuse,
            no_disk_cache,
            has_gdn,
            nvme,
        } = args;
        let slot_idx = leased_slot.min(guard.slots.len().saturating_sub(1));
        let mut wave4 = self.lock_wave4()?;
        if no_disk_cache {
            wave4.slot_swap.purge_salt(cache_salt);
            wave4.gdn_anchors.purge_salt(cache_salt, &self.device);
            for s in guard.slots_for_salt(cache_salt) {
                if s == slot_idx || !leased_slots.get(s).copied().unwrap_or(true) {
                    guard.clear_slot(s);
                    self.sync_metal_prefix_snapshot(guard);
                    graph.reset_kv_slot(s as u32, true)?;
                }
            }
            if let Some(evicted) = guard.slots[slot_idx].take() {
                let _ = self.evict_slot_entry_to_l2_l3(EvictSlotEntryArgs {
                    graph,
                    wave4: &mut wave4,
                    slot_idx,
                    evicted,
                    min_swa: min_sliding_window,
                    no_disk_cache: false,
                    nvme: None,
                });
            }
            self.sync_metal_prefix_snapshot(guard);
            graph.select_kv_slot(slot_idx as u32)?;
            graph.reset_kv_slot(slot_idx as u32, true)?;
            return Ok(MetalSlotPrepareOutcome {
                radix_hit_tokens: 0,
                disk_write_bytes: 0,
            });
        }

        if allow_reuse && has_gdn {
            return self.prepare_gdn_metal_slot(
                guard,
                &mut wave4,
                &PrepareMetalSlotArgs {
                    graph,
                    leased_slot: slot_idx,
                    leased_slots,
                    cache_salt,
                    prompt_ids,
                    min_sliding_window,
                    allow_reuse,
                    no_disk_cache,
                    has_gdn,
                    nvme,
                },
            );
        }

        let mut disk_write_bytes = 0u64;
        if allow_reuse {
            let res_hit = guard
                .slots
                .get(slot_idx)
                .and_then(Option::as_ref)
                .map_or(0, |entry| {
                    compute_slot_prefix_match(
                        &entry.cache_salt,
                        &entry.tokens,
                        cache_salt,
                        prompt_ids,
                        min_sliding_window,
                        false,
                    )
                });
            let swapped_best =
                wave4
                    .slot_swap
                    .find_best_match(cache_salt, prompt_ids, min_sliding_window);
            if let Some((swap_id, swap_hit)) = swapped_best
                && swap_hit > res_hit
            {
                if let Some(evicted) = guard.slots[slot_idx].take() {
                    disk_write_bytes = disk_write_bytes.saturating_add(
                        self.evict_slot_entry_to_l2_l3(EvictSlotEntryArgs {
                            graph,
                            wave4: &mut wave4,
                            slot_idx,
                            evicted,
                            min_swa: min_sliding_window,
                            no_disk_cache: false,
                            nvme,
                        }),
                    );
                }
                if let Ok(meta) = wave4.slot_swap.restore_entry_into_slot(
                    swap_id,
                    graph,
                    &self.device,
                    slot_idx as u32,
                    nvme,
                ) {
                    graph.select_kv_slot(slot_idx as u32)?;
                    guard.touch(slot_idx, cache_salt.to_owned(), meta.tokens);
                    self.sync_metal_prefix_snapshot(guard);
                    return Ok(MetalSlotPrepareOutcome {
                        radix_hit_tokens: swap_hit,
                        disk_write_bytes,
                    });
                }
            }
            if res_hit > 0 {
                graph.select_kv_slot(slot_idx as u32)?;
                return Ok(MetalSlotPrepareOutcome {
                    radix_hit_tokens: res_hit,
                    disk_write_bytes,
                });
            }
        }

        if let Some(evicted) = guard.slots[slot_idx].take()
            && allow_reuse
        {
            disk_write_bytes = disk_write_bytes.saturating_add(self.evict_slot_entry_to_l2_l3(
                EvictSlotEntryArgs {
                    graph,
                    wave4: &mut wave4,
                    slot_idx,
                    evicted,
                    min_swa: min_sliding_window,
                    no_disk_cache: false,
                    nvme,
                },
            ));
        }
        guard.clear_slot(slot_idx);
        self.sync_metal_prefix_snapshot(guard);
        graph.select_kv_slot(slot_idx as u32)?;
        graph.reset_kv_slot(slot_idx as u32, false)?;
        Ok(MetalSlotPrepareOutcome {
            radix_hit_tokens: 0,
            disk_write_bytes,
        })
    }

    fn prepare_gdn_metal_slot(
        &self,
        guard: &mut GpuKvPrefixPool,
        wave4: &mut MetalWave4Runtime,
        args: &PrepareMetalSlotArgs<'_>,
    ) -> Result<MetalSlotPrepareOutcome, InferError> {
        let PrepareMetalSlotArgs {
            graph,
            leased_slot,
            cache_salt,
            prompt_ids,
            min_sliding_window,
            nvme,
            ..
        } = *args;
        let fp = self.weight_fingerprint();
        let mut best_resident: Option<(usize, usize, u64, Vec<u8>)> = None;
        if let Some(entry) = guard.slots.get(leased_slot).and_then(Option::as_ref)
            && entry.cache_salt == cache_salt
            && let Some(anchor) = wave4.gdn_anchors.match_longest_with_kv_tokens(
                cache_salt,
                &self.model_id,
                fp,
                prompt_ids,
                &entry.tokens,
                min_sliding_window,
            )
        {
            best_resident = Some((
                leased_slot,
                anchor.tokens.len(),
                entry.last_used_seq,
                anchor.gdn_bytes.clone(),
            ));
        }

        let mut best_swapped: Option<(u64, usize, u64, Vec<u8>)> = None;
        for meta in wave4.slot_swap.entries() {
            if meta.cache_salt != cache_salt || meta.no_disk_cache {
                continue;
            }
            if let Some(anchor) = wave4.gdn_anchors.match_longest_with_kv_tokens(
                cache_salt,
                &self.model_id,
                fp,
                prompt_ids,
                &meta.tokens,
                min_sliding_window,
            ) {
                let len = anchor.tokens.len();
                let seq = meta.last_used_seq;
                if best_swapped
                    .as_ref()
                    .is_none_or(|(_, blen, bseq, _)| (len, seq) > (*blen, *bseq))
                {
                    best_swapped = Some((meta.request_id, len, seq, anchor.gdn_bytes.clone()));
                }
            }
        }

        let mut disk_write_bytes = 0u64;
        let res_len = best_resident.as_ref().map_or(0, |(_, len, _, _)| *len);
        let swap_len = best_swapped.as_ref().map_or(0, |(_, len, _, _)| *len);
        if let Some((swap_id, len, _, gdn_bytes)) = best_swapped
            && swap_len > res_len
        {
            let target_slot = leased_slot;
            if let Some(evicted) = guard.slots[target_slot].take() {
                disk_write_bytes = disk_write_bytes.saturating_add(
                    self.evict_slot_entry_to_l2_l3(EvictSlotEntryArgs {
                        graph,
                        wave4,
                        slot_idx: target_slot,
                        evicted,
                        min_swa: min_sliding_window,
                        no_disk_cache: false,
                        nvme,
                    }),
                );
            }
            if let Ok(meta) = wave4.slot_swap.restore_entry_into_slot(
                swap_id,
                graph,
                &self.device,
                target_slot as u32,
                nvme,
            ) {
                graph.select_kv_slot(target_slot as u32)?;
                graph.gdn_restore(&gdn_bytes)?;
                guard.touch(target_slot, cache_salt.to_owned(), meta.tokens);
                self.sync_metal_prefix_snapshot(guard);
                return Ok(MetalSlotPrepareOutcome {
                    radix_hit_tokens: len,
                    disk_write_bytes,
                });
            }
        }

        if let Some((res_slot, len, _, gdn_bytes)) = best_resident {
            graph.select_kv_slot(res_slot as u32)?;
            graph.gdn_restore(&gdn_bytes)?;
            return Ok(MetalSlotPrepareOutcome {
                radix_hit_tokens: len,
                disk_write_bytes,
            });
        }

        let slot_idx = leased_slot;
        if let Some(evicted) = guard.slots[slot_idx].take() {
            disk_write_bytes = disk_write_bytes.saturating_add(self.evict_slot_entry_to_l2_l3(
                EvictSlotEntryArgs {
                    graph,
                    wave4,
                    slot_idx,
                    evicted,
                    min_swa: min_sliding_window,
                    no_disk_cache: false,
                    nvme,
                },
            ));
        }
        guard.clear_slot(slot_idx);
        self.sync_metal_prefix_snapshot(guard);
        graph.select_kv_slot(slot_idx as u32)?;
        graph.reset_kv_slot(slot_idx as u32, false)?;
        Ok(MetalSlotPrepareOutcome {
            radix_hit_tokens: 0,
            disk_write_bytes,
        })
    }

    pub(crate) fn capture_metal_gdn_anchor(
        &self,
        graph: &MetalCausalGraph,
        cache_salt: &str,
        tokens: &[u32],
        boundary: GdnAnchorBoundary,
        no_disk_cache: bool,
    ) -> Result<(), InferError> {
        if self.gdn_layer_count == 0 || no_disk_cache || tokens.is_empty() {
            return Ok(());
        }
        let mut wave4 = self.lock_wave4()?;
        let _ = wave4.gdn_anchors.capture_from_graph(
            CaptureMetalGdnAnchorArgs {
                graph,
                cache_salt,
                model_id: &self.model_id,
                weight_fingerprint: self.weight_fingerprint(),
                tokens,
                boundary,
                no_disk_cache: false,
            },
            &self.device,
        )?;
        Ok(())
    }

    pub(in crate::runtime::causal_lm::generation) fn prefill_metal_with_gdn_checkpoints(
        &self,
        prefill_ctrl: &mut ChunkedPrefillController,
        args: MetalChunkPrefillArgs<'_>,
        prompt_ids: &[u32],
        checkpoints: &[(usize, GdnAnchorBoundary)],
        cache_salt: &str,
    ) -> Result<u32, InferError> {
        let MetalChunkPrefillArgs {
            graph,
            req_id,
            slot_idx,
            priority,
            slot_dirtied,
            start_pos,
            emit_final_logits,
            logits,
            ple,
            mut q4_ple,
            cancel,
            stop_abort,
            use_varlen,
            ..
        } = args;
        let mut cur_pos = start_pos;
        let mut last_id = 0u32;
        for &(cp_end, boundary) in checkpoints {
            if cp_end <= cur_pos || cp_end > prompt_ids.len() {
                continue;
            }
            let is_final = cp_end == prompt_ids.len();
            last_id = self.prefill_metal_chunked(
                prefill_ctrl,
                MetalChunkPrefillArgs {
                    graph,
                    req_id,
                    slot_idx,
                    priority,
                    slot_dirtied,
                    tokens: &prompt_ids[cur_pos..cp_end],
                    start_pos: cur_pos,
                    emit_final_logits: is_final && emit_final_logits,
                    logits,
                    ple,
                    q4_ple: q4_ple.as_mut().map(|(l, p)| (*l, &mut **p)),
                    cancel,
                    stop_abort,
                    use_varlen,
                },
            )?;
            let _step_permit = self.step_coordinator.acquire_step_token(StepAcquireArgs {
                req_id,
                slot_idx,
                priority,
                urgent_cleanup: false,
                check_stop_abort: true,
                graph,
                metal_kv_prefix: &self.metal_kv_prefix,
                metal_prefix_snapshot: &self.metal_prefix_snapshot,
                cancel,
                stop_abort,
            })?;
            self.capture_metal_gdn_anchor(
                graph,
                cache_salt,
                &prompt_ids[..cp_end],
                boundary,
                false,
            )?;
            cur_pos = cp_end;
        }
        if cur_pos < prompt_ids.len() {
            last_id = self.prefill_metal_chunked(
                prefill_ctrl,
                MetalChunkPrefillArgs {
                    graph,
                    req_id,
                    slot_idx,
                    priority,
                    slot_dirtied,
                    tokens: &prompt_ids[cur_pos..],
                    start_pos: cur_pos,
                    emit_final_logits,
                    logits,
                    ple,
                    q4_ple,
                    cancel,
                    stop_abort,
                    use_varlen,
                },
            )?;
        }
        Ok(last_id)
    }

    pub(in crate::runtime::causal_lm::generation) fn reclaim_metal_slots_to_l2_l3(
        &self,
        graph: &MetalCausalGraph,
        guard: &mut GpuKvPrefixPool,
        active_slot: usize,
        leased_slots: &[bool],
        no_disk_cache: bool,
        nvme: Option<&NvmeKvTierPool>,
    ) -> Result<u64, InferError> {
        let min_swa = self.min_sliding_window();
        let mut wave4 = self.lock_wave4()?;
        let mut disk_write_bytes = 0u64;
        for index in 0..guard.slots.len() {
            if index != active_slot
                && !leased_slots.get(index).copied().unwrap_or(false)
                && let Some(evicted) = guard.slots[index].take()
            {
                let written = self.evict_slot_entry_to_l2_l3(EvictSlotEntryArgs {
                    graph,
                    wave4: &mut wave4,
                    slot_idx: index,
                    evicted,
                    min_swa,
                    no_disk_cache,
                    nvme: if no_disk_cache { None } else { nvme },
                });
                disk_write_bytes = disk_write_bytes.saturating_add(written);
                graph.reset_kv_slot(index as u32, true)?;
            }
        }
        self.sync_metal_prefix_snapshot(guard);
        graph.select_kv_slot(active_slot as u32)?;
        Ok(disk_write_bytes)
    }

    #[must_use]
    pub(crate) fn matched_metal_gdn_tokens_nonblocking(
        &self,
        cache_salt: &str,
        prompt_tokens: &[u32],
    ) -> usize {
        let fp = self.weight_fingerprint();
        let min_swa = self.min_sliding_window();
        // Copy matching resident token lists while briefly holding the read lock, then drop
        // `metal_prefix_snapshot` BEFORE locking `metal_wave4` to preserve strict lock ordering
        // (`metal_wave4` -> `metal_prefix_snapshot`) and prevent AB-BA deadlocks under concurrency.
        let matching_slots: Vec<Vec<u32>> = {
            let snap_guard = match self.metal_prefix_snapshot.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            snap_guard
                .iter()
                .flatten()
                .filter(|(s, _)| s == cache_salt)
                .map(|(_, kv_toks)| kv_toks.clone())
                .collect()
        };
        let Ok(wave4) = self.metal_wave4.lock() else {
            return 0;
        };
        let mut best = matching_slots
            .iter()
            .map(|kv_toks| {
                wave4.gdn_anchors.peek_longest_match_len(
                    cache_salt,
                    &self.model_id,
                    fp,
                    prompt_tokens,
                    kv_toks,
                    min_swa,
                )
            })
            .max()
            .unwrap_or(0);
        for meta in wave4.slot_swap.entries() {
            if meta.cache_salt == cache_salt && !meta.no_disk_cache {
                best = best.max(wave4.gdn_anchors.peek_longest_match_len(
                    cache_salt,
                    &self.model_id,
                    fp,
                    prompt_tokens,
                    &meta.tokens,
                    min_swa,
                ));
            }
        }
        best
    }

    #[must_use]
    pub(crate) fn matched_metal_non_gdn_with_swap(
        &self,
        cache_salt: &str,
        prompt_tokens: &[u32],
    ) -> usize {
        let mut best = self.lookup_metal_prefix_nonblocking(cache_salt, prompt_tokens);
        if let Ok(wave4) = self.metal_wave4.lock()
            && let Some((_, swap_hit)) =
                wave4
                    .slot_swap
                    .find_best_match(cache_salt, prompt_tokens, self.min_sliding_window())
        {
            best = best.max(swap_hit);
        }
        best
    }

    pub(crate) fn purge_metal_wave4_salt(&self, cache_salt: &str) {
        if let Ok(mut wave4) = self.lock_wave4() {
            wave4.slot_swap.purge_salt(cache_salt);
            wave4.gdn_anchors.purge_salt(cache_salt, &self.device);
        }
    }
}
