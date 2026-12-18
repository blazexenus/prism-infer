//! Step-coordinated Metal GPU execution helpers for embedding and cross-encoder reranking.

use std::sync::atomic::AtomicBool;

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;

use super::super::CausalLmModel;
use super::super::kv_prefix_pool::compute_slot_prefix_match;
use super::interleave::{SlotLeaseArgs, StepAcquireArgs, StepPriority};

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
        graph: &MetalCausalGraph,
        cache_salt: &str,
        tokens: &[u32],
        max_new_tokens: usize,
        allow_reuse: bool,
        no_disk_cache: bool,
    ) -> Result<super::interleave::SlotLeaseGuard<'_>, InferError> {
        let never_cancel = AtomicBool::new(false);
        self.step_coordinator.acquire_slot_lease(SlotLeaseArgs {
            model_id: &self.model_id,
            cache_salt,
            prompt_tokens: tokens,
            max_new_tokens,
            priority: StepPriority::Normal,
            allow_reuse,
            no_disk_cache,
            check_stop_abort: false,
            min_sliding_window: None,
            device: &self.device,
            max_seq_len: graph.max_seq_len(),
            prefill_config: self.resolve_chunked_prefill_config(),
            metal_kv_prefix: &self.metal_kv_prefix,
            cancel: &never_cancel,
            stop_abort: None,
        })
    }

    /// Runs a clean single-turn uncached Metal operation (embedding or fallback rerank)
    /// under `MetalExecutionCoordinator` slot lease + step arbitration.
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
        let never_cancel = AtomicBool::new(false);
        let mut slot_lease =
            self.acquire_oneshot_metal_slot(graph, cache_salt, tokens, 1, false, no_disk_cache)?;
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
        let res = op(graph);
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
            graph,
            "__rerank__",
            &prefix_ids,
            encoded_docs.len().max(1),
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

        let total_doc_tokens: usize = encoded_docs.iter().map(Vec::len).sum();
        let all_non_empty = encoded_docs.iter().all(|ids| !ids.is_empty());
        if encoded_docs.len() >= 2
            && all_non_empty
            && prefix_ids.len() + total_doc_tokens <= max_allowed
        {
            let mut concat_tokens = Vec::with_capacity(total_doc_tokens);
            let mut doc_offsets = Vec::with_capacity(encoded_docs.len() + 1);
            doc_offsets.push(0u32);
            for ids in encoded_docs {
                concat_tokens.extend_from_slice(ids);
                doc_offsets.push(concat_tokens.len() as u32);
            }
            let mut hiddens = vec![0.0f32; encoded_docs.len() * self.arch.hidden_size];
            if graph
                .prefill_rerank_batch(
                    &prefix_ids,
                    prefix_cached_len,
                    &concat_tokens,
                    &doc_offsets,
                    &mut hiddens,
                )
                .is_ok()
            {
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
                let h = self.arch.hidden_size;
                let scores = (0..encoded_docs.len())
                    .map(|d| self.score_yes_no_tied_hidden(&hiddens[d * h..(d + 1) * h], yes_id, no_id))
                    .collect();
                return Ok((scores, total_prompt_tokens));
            }
            guard.clear_slot(slot_idx);
            self.sync_metal_prefix_snapshot(&guard);
            graph.reset_kv_slot(slot_idx as u32, no_disk_cache)?;
            prefix_cached_len = 0;
        }

        let mut hidden = vec![0.0f32; self.arch.hidden_size];
        if prefix_cached_len < prefix_ids.len()
            && let Err(err) =
                graph.prefill_last_hidden(&prefix_ids[prefix_cached_len..], prefix_cached_len, &mut hidden)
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

        let mut scores = Vec::with_capacity(encoded_docs.len());
        for suffix_ids in encoded_docs {
            if !suffix_ids.is_empty()
                && let Err(err) = graph.prefill_last_hidden(suffix_ids, prefix_ids.len(), &mut hidden)
            {
                if no_disk_cache {
                    guard.clear_slot(slot_idx);
                    self.sync_metal_prefix_snapshot(&guard);
                    let _ = graph.reset_kv_slot(slot_idx as u32, true);
                }
                return Err(err.into());
            }
            scores.push(self.score_yes_no_tied_hidden(&hidden, yes_id, no_id));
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
