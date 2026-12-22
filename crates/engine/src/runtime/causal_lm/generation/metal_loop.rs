//! Multi-slot coordinated Metal generation orchestration, chunked/mixed prefill, and cleanup.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::scheduler::kv_pool::GdnAnchorBoundary;

use super::StopTokenSet;
use super::async_decode::{PrepareMetalSlotArgs, compute_gdn_prefill_checkpoints};
use super::interleave::{SlotLeaseArgs, SlotLeaseGuard, StepAcquireArgs, StepPermit, StepPriority};
use super::metal_decode::{MetalDecodeCtx, MetalDecodeScratch};
use super::metal_prefill::{PleUploadState, PrefillPhaseConfig};
use super::super::CausalLmModel;
use super::super::grammar::GrammarController;
use super::super::multimodal::PreparedMultimodalPrompt;
use super::super::sampling::DeviceSamplingPlan;
use super::super::spec_offload::{SpecGenerationOutput, SpecOffloadConfig};
use super::super::types::{GenerateChatRequest, LayerAttention, SamplingExtensions, TokenLogprob};

pub(super) struct MetalGraphRunCtx<'a> {
    pub(super) progress: Option<&'a crate::scheduler::DecodeProgress>,
    pub(super) reusable: bool,
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) prepared: &'a PreparedMultimodalPrompt,
    pub(super) req: &'a GenerateChatRequest<'a>,
    pub(super) effective_salt: &'a str,
    pub(super) sampling_ext: &'a SamplingExtensions,
    pub(super) logprob_sink: Option<&'a Arc<Mutex<Vec<TokenLogprob>>>>,
    pub(super) spec_cfg: &'a SpecOffloadConfig,
    pub(super) stop_abort: Option<&'a AtomicBool>,
    pub(super) nvme: Option<&'a crate::scheduler::nvme_kv::NvmeKvTierPool>,
}

#[derive(Clone, Copy)]
pub(super) struct MetalStepTarget<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) req_id: u64,
    pub(super) slot_idx: usize,
    pub(super) priority: StepPriority,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
}

impl<'a> MetalStepTarget<'a> {
    pub(super) fn acquire<'m>(
        self,
        model: &'m CausalLmModel,
        check_stop_abort: bool,
    ) -> Result<StepPermit<'m>, InferError> {
        model.step_coordinator.acquire_step_token(StepAcquireArgs {
            req_id: self.req_id,
            slot_idx: self.slot_idx,
            priority: self.priority,
            urgent_cleanup: false,
            check_stop_abort,
            graph: self.graph,
            metal_kv_prefix: &model.metal_kv_prefix,
            metal_prefix_snapshot: &model.metal_prefix_snapshot,
            cancel: self.cancel,
            stop_abort: self.stop_abort,
        })
    }

    pub(super) fn try_urgent_cleanup<'m>(
        self,
        model: &'m CausalLmModel,
    ) -> Result<Option<StepPermit<'m>>, InferError> {
        model
            .step_coordinator
            .try_acquire_urgent_cleanup_step(StepAcquireArgs {
                req_id: self.req_id,
                slot_idx: self.slot_idx,
                priority: StepPriority::Critical,
                urgent_cleanup: true,
                check_stop_abort: false,
                graph: self.graph,
                metal_kv_prefix: &model.metal_kv_prefix,
                metal_prefix_snapshot: &model.metal_prefix_snapshot,
                cancel: self.cancel,
                stop_abort: self.stop_abort,
            })
    }
}

impl CausalLmModel {
    pub(super) fn generate_chat_metal_graph<F>(
        &self,
        ctx: MetalGraphRunCtx<'_>,
        grammar: Option<&mut GrammarController>,
        on_delta: F,
    ) -> Result<SpecGenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let graph = ctx.graph;
        let prompt_ids = &ctx.prepared.prompt_ids;
        let params = ctx.req.params;
        let envelope = ctx.req.envelope;
        let cancel = ctx.req.cancel;
        let plan = DeviceSamplingPlan::from_params_with_ext(params, ctx.sampling_ext);
        let has_presence_penalty = ctx.sampling_ext.presence_penalty.abs() > 1e-4;
        let has_logit_bias = !ctx.sampling_ext.logit_bias.is_empty();
        let wants_logprobs = ctx.sampling_ext.logprobs;
        let needs_host_logits_sampling =
            has_presence_penalty || has_logit_bias || wants_logprobs;
        let greedy_gpu = grammar.is_none()
            && !needs_host_logits_sampling
            && params.temperature <= 1e-5
            && (params.repetition_penalty - 1.0).abs() <= 1e-4
            && params.frequency_penalty.abs() <= 1e-4;
        let mut logits = if greedy_gpu {
            Vec::new()
        } else {
            vec![0.0f32; self.arch.vocab_size]
        };

        let priority = StepPriority::from_envelope(envelope.priority);
        let max_gen = params
            .max_tokens
            .min(graph.max_seq_len().saturating_sub(prompt_ids.len()));
        let has_gdn = self.gdn_layer_count > 0;
        let has_qsa = self
            .layers
            .iter()
            .any(|l| matches!(&l.attn, LayerAttention::FullAttn(a) if a.qsa_indexer.is_some()));
        let has_shadow_state = has_gdn || has_qsa;
        let allow_reuse = ctx.reusable && !envelope.no_disk_cache;
        let mut slot_lease = self.step_coordinator.acquire_slot_lease(SlotLeaseArgs {
            model_id: &self.model_id,
            cache_salt: ctx.effective_salt,
            prompt_tokens: prompt_ids,
            max_new_tokens: max_gen.max(1),
            priority,
            allow_reuse,
            no_disk_cache: envelope.no_disk_cache,
            check_stop_abort: true,
            min_sliding_window: self.min_sliding_window(),
            device: &self.device,
            max_seq_len: graph.max_seq_len(),
            prefill_config: self.resolve_chunked_prefill_config(),
            metal_kv_prefix: &self.metal_kv_prefix,
            cancel,
            stop_abort: ctx.stop_abort,
        })?;
        let step = MetalStepTarget {
            graph,
            req_id: slot_lease.req_id,
            slot_idx: slot_lease.slot_idx,
            priority,
            cancel,
            stop_abort: ctx.stop_abort,
        };

        let stop_tokens = StopTokenSet::from_model(self);
        let has_mrope = ctx.prepared.has_mrope();
        let mrope_sec = ctx.prepared.mrope_sections_t_h();
        let mut mrope_tok_emb = if has_mrope {
            vec![0.0f32; self.arch.hidden_size]
        } else {
            Vec::new()
        };
        let cache_before = graph.expert_cache_stats();

        let run_res = (|| -> Result<(SpecGenerationOutput, Vec<u32>, bool), InferError> {
            // Multi-slot GPU KV/GDN reuse backed by MetalGdnAnchorCache + L2/L3 slot swap.
            // Sample `leased_slot_mask()` strictly AFTER acquiring `_prep_permit` so concurrent
            // slot leases cannot be cleared using a stale mask snapshot, and keep slot prep
            // inside `run_res` so any pre-decode error runs `release_metal_on_error`.
            let slot_prep = if step.slot_idx < graph.kv_slot_count() as usize {
                let _prep_permit = step.acquire(self, true)?;
                let leased_mask = self.step_coordinator.leased_slot_mask();
                let mut guard = self.metal_kv_prefix.lock().map_err(|_| {
                    InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned())
                })?;
                match self.prepare_metal_slot_for_run(
                    &mut guard,
                    PrepareMetalSlotArgs {
                        graph,
                        leased_slot: step.slot_idx,
                        leased_slots: &leased_mask,
                        cache_salt: ctx.effective_salt,
                        prompt_ids,
                        min_sliding_window: self.min_sliding_window(),
                        allow_reuse,
                        no_disk_cache: envelope.no_disk_cache,
                        has_gdn,
                        nvme: ctx.nvme,
                    },
                ) {
                    Ok(prep) => prep,
                    Err(err) => {
                        slot_lease.slot_dirtied = true;
                        return Err(err);
                    }
                }
            } else {
                super::async_decode::slot_router::MetalSlotPrepareOutcome {
                    radix_hit_tokens: 0,
                    disk_write_bytes: 0,
                }
            };
            let has_q4_ple = self
                .qwen4
                .as_ref()
                .is_some_and(|q| !q.ple_layers.is_empty());
            let spec_verify_req = ctx.spec_cfg.enabled
                && greedy_gpu
                && self.min_sliding_window().is_none()
                && !has_mrope
                && self.gemma4_ple.is_none()
                && self.arch.num_kv_shared_layers == 0
                && !has_q4_ple
                && ctx.spec_cfg.max_draft_tokens > 0
                && graph.supports_verify_tokens();
            let use_varlen_decode_base = self.varlen_batch.is_active()
                && !has_mrope
                && !spec_verify_req;
            let use_varlen_req = use_varlen_decode_base
                && !ctx.prepared.has_media()
                && !self.has_qsa_layers;
            let mut _varlen_participant = use_varlen_req
                .then(|| self.varlen_batch.enter_participant());
            let paged_varlen_req = self.phase2_status.paged_kv_enabled && use_varlen_req;
            let radix_hit_tokens = if paged_varlen_req {
                if has_gdn || self.has_qsa_layers {
                    slot_lease
                        .paged_prefix_hit_tokens
                        .min(slot_prep.radix_hit_tokens)
                } else {
                    slot_lease.paged_prefix_hit_tokens
                }
            } else {
                slot_prep.radix_hit_tokens
            };
            let disk_write_bytes = slot_prep.disk_write_bytes;
            if let Err(err) = self
                .step_coordinator
                .sync_prefilled_tokens(step.req_id, radix_hit_tokens)
            {
                slot_lease.slot_dirtied = true;
                return Err(err);
            }
            let gdn_checkpoints = if has_gdn && allow_reuse {
                compute_gdn_prefill_checkpoints(
                    prompt_ids,
                    radix_hit_tokens,
                    &[stop_tokens.im_end_id, stop_tokens.turn_end_id, stop_tokens.eot_id],
                    self.tokenizer.token_id("<think>"),
                )
            } else {
                Vec::new()
            };
            let mut ple_state = PleUploadState::new(self, prompt_ids, radix_hit_tokens);
            let mut scratch = MetalDecodeScratch {
                slot_dirtied: &mut slot_lease.slot_dirtied,
                logits: &mut logits,
                mrope_tok_emb: &mut mrope_tok_emb,
                ple: &mut ple_state,
            };
            let initial_next_id = self.run_metal_prefill_phase(
                &ctx,
                step,
                PrefillPhaseConfig {
                    radix_hit_tokens,
                    greedy_gpu,
                    has_gdn,
                    has_mrope,
                    mrope_sec,
                    gdn_checkpoints: &gdn_checkpoints,
                    use_varlen: use_varlen_req,
                },
                &mut scratch,
            )?;
            let _ = self
                .step_coordinator
                .sync_prefilled_tokens(step.req_id, prompt_ids.len());
            if allow_reuse {
                let _ = self.step_coordinator.register_cow_prefix_blocks(
                    step.req_id,
                    prompt_ids,
                    envelope.no_disk_cache,
                );
            }
            crate::scheduler::telemetry::global_telemetry()
                .record_prefill_tokens(prompt_ids.len().saturating_sub(radix_hit_tokens) as u64);
            self.poll_step_boundary_yield_at(0);
            if _varlen_participant.is_none()
                && use_varlen_decode_base
                && self.has_qsa_layers
                && max_gen > 0
            {
                _varlen_participant = Some(self.varlen_batch.enter_participant());
            }

            self.run_metal_decode_loop(
                MetalDecodeCtx {
                    run: &ctx,
                    step,
                    stop_tokens: &stop_tokens,
                    plan: &plan,
                    greedy_gpu,
                    needs_host_logits_sampling,
                    has_presence_penalty,
                    wants_logprobs,
                    allow_reuse,
                    has_gdn,
                    has_shadow_state,
                    has_mrope,
                    mrope_sec,
                    max_gen,
                    radix_hit_tokens,
                    initial_next_id,
                    disk_write_bytes,
                    cache_before,
                },
                scratch,
                grammar,
                on_delta,
            )
        })();

        match run_res {
            Ok((out, kv_tokens, stop_aborted)) => {
                self.release_metal_on_success(
                    &ctx,
                    step,
                    slot_lease,
                    kv_tokens,
                    allow_reuse,
                    has_gdn && !stop_aborted,
                );
                Ok(out)
            }
            Err(e) => {
                self.release_metal_on_error(&ctx, step, slot_lease, matches!(e, InferError::Cancelled));
                Err(e)
            }
        }
    }

    fn release_metal_on_success(
        &self,
        run: &MetalGraphRunCtx<'_>,
        step: MetalStepTarget<'_>,
        slot_lease: SlotLeaseGuard<'_>,
        kv_tokens: Vec<u32>,
        allow_reuse: bool,
        capture_gdn_anchor: bool,
    ) {
        let no_disk_cache = run.req.envelope.no_disk_cache;
        let is_hw_slot = step.slot_idx < run.graph.kv_slot_count() as usize;
        if !allow_reuse {
            if is_hw_slot && let Ok(mut guard) = self.metal_kv_prefix.lock() {
                guard.clear_slot(step.slot_idx);
                self.sync_metal_prefix_snapshot(&guard);
            }
            let mut deferred_reset = false;
            if no_disk_cache {
                self.purge_metal_wave4_salt(run.effective_salt);
                deferred_reset = is_hw_slot && slot_lease.slot_dirtied;
                if is_hw_slot
                    && slot_lease.slot_dirtied
                    && let Ok(Some(_urgent_permit)) = step.try_urgent_cleanup(self)
                {
                    deferred_reset = run.graph.reset_kv_slot(step.slot_idx as u32, true).is_err();
                }
            }
            self.step_coordinator.release_slot_lease(
                slot_lease,
                deferred_reset,
                no_disk_cache && deferred_reset,
            );
            return;
        }
        if capture_gdn_anchor
            && !step.cancel.load(Ordering::Acquire)
            && let Ok(_anchor_permit) = step.acquire(self, false)
        {
            let _ = self.capture_metal_gdn_anchor(
                run.graph,
                run.effective_salt,
                &kv_tokens,
                GdnAnchorBoundary::TurnEnd,
                false,
            );
        }
        // Keep full-turn resident in-RAM prefix (`prompt_ids + generated_ids`) for same-salt follow-up turns.
        if is_hw_slot && let Ok(mut guard) = self.metal_kv_prefix.lock() {
            guard.touch(step.slot_idx, run.effective_salt.to_owned(), kv_tokens.clone());
            self.sync_metal_prefix_snapshot(&guard);
        }
        self.step_coordinator.release_slot_lease_retained(
            slot_lease,
            run.effective_salt.to_owned(),
            kv_tokens,
        );
    }

    fn release_metal_on_error(
        &self,
        run: &MetalGraphRunCtx<'_>,
        step: MetalStepTarget<'_>,
        slot_lease: SlotLeaseGuard<'_>,
        is_cancelled: bool,
    ) {
        if is_cancelled {
            self.step_coordinator.record_cancelled();
        }
        let is_hw_slot = step.slot_idx < run.graph.kv_slot_count() as usize;
        if is_hw_slot && let Ok(mut guard) = self.metal_kv_prefix.lock() {
            guard.clear_slot(step.slot_idx);
            self.sync_metal_prefix_snapshot(&guard);
        }
        let no_disk_cache = run.req.envelope.no_disk_cache;
        if no_disk_cache {
            self.purge_metal_wave4_salt(run.effective_salt);
        }
        let mut deferred_reset = is_hw_slot && slot_lease.slot_dirtied;
        if is_hw_slot && slot_lease.slot_dirtied {
            if no_disk_cache {
                if let Ok(Some(_cleanup_permit)) = step.try_urgent_cleanup(self) {
                    let _ = run.graph.cancel_pending_async();
                    deferred_reset = run.graph.reset_kv_slot(step.slot_idx as u32, true).is_err();
                }
            } else if let Some(_cleanup_permit) = self.step_coordinator.try_acquire_step_immediate(
                step.req_id,
                step.slot_idx,
                run.graph,
            ) {
                let _ = run.graph.cancel_pending_async();
                deferred_reset = run.graph.reset_kv_slot(step.slot_idx as u32, false).is_err();
            }
        }
        self.step_coordinator.release_slot_lease(
            slot_lease,
            deferred_reset,
            no_disk_cache && deferred_reset,
        );
    }
}
