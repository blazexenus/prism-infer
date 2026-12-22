//! Decode loop, speculative tree/linear verification, and async double-buffering for Metal.

use std::sync::atomic::Ordering;
use std::time::Instant;

use prism_hal::metal_graph::MetalSampleParams;

use crate::error::InferError;
use crate::runtime::tokenizer::IncrementalUtf8Decoder;
use crate::scheduler::kv_pool::{DEFAULT_GDN_ANCHOR_INTERVAL, GdnAnchorBoundary, KV_BLOCK_SIZE};
use crate::scheduler::{
    PromptLookupSpeculator, SpeculativeBudgetConfig, SpeculativeStepBudgetController,
};

use super::StopTokenSet;
use super::async_decode::MetalAsyncAdvanceArgs;
use super::batch_decode::{BatchDecodeTicket, OwnedSampleParams};
use super::metal_loop::{MetalGraphRunCtx, MetalStepTarget};
use super::metal_prefill::PleUploadState;
use super::varlen_batch::{VarlenStepTicket, VarlenTicketKind};
use super::tree_verify::{
    SpecDraftPickParams, SpecDraftProposal, SpecVerifyEmitState, SpecVerifyExecArgs,
    choose_metal_spec_draft, dispatch_metal_spec_verify_step,
};
use super::super::CausalLmModel;
use super::super::grammar::{GrammarController, ThinkGatePhase};
use super::super::sampling::{DeviceSamplingPlan, sample_logits_fused, sample_next_token};
use super::super::spec_offload::SpecGenerationOutput;
use super::super::types::GenerationOutput;

pub(super) struct MetalDecodeCtx<'a> {
    pub(super) run: &'a MetalGraphRunCtx<'a>,
    pub(super) step: MetalStepTarget<'a>,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) plan: &'a DeviceSamplingPlan,
    pub(super) greedy_gpu: bool,
    pub(super) needs_host_logits_sampling: bool,
    pub(super) has_presence_penalty: bool,
    pub(super) wants_logprobs: bool,
    pub(super) allow_reuse: bool,
    pub(super) has_gdn: bool,
    pub(super) has_shadow_state: bool,
    pub(super) has_mrope: bool,
    pub(super) mrope_sec: [u32; 2],
    pub(super) max_gen: usize,
    pub(super) radix_hit_tokens: usize,
    pub(super) initial_next_id: u32,
    pub(super) disk_write_bytes: u64,
    pub(super) cache_before: Option<(u64, u64)>,
}

pub(super) struct MetalDecodeScratch<'a> {
    pub(super) slot_dirtied: &'a mut bool,
    pub(super) logits: &'a mut Vec<f32>,
    pub(super) mrope_tok_emb: &'a mut Vec<f32>,
    pub(super) ple: &'a mut PleUploadState<'a>,
}

#[inline]
pub(super) fn step_xorshift64(rng_state: &mut u64) {
    if *rng_state == 0 {
        *rng_state = 1;
    }
    *rng_state ^= *rng_state >> 12;
    *rng_state ^= *rng_state << 25;
    *rng_state ^= *rng_state >> 27;
}

impl CausalLmModel {
    fn reclaim_metal_slots_locked(
        &self,
        run: &MetalGraphRunCtx<'_>,
        slot_idx: usize,
        disk_write_bytes: &mut u64,
    ) -> Result<(), InferError> {
        let reclaim_mask = self.step_coordinator.leased_slot_mask();
        let mut guard = self.metal_kv_prefix.lock().map_err(|_| {
            InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned())
        })?;
        let written = self.reclaim_metal_slots_to_l2_l3(
            run.graph,
            &mut guard,
            slot_idx,
            &reclaim_mask,
            run.req.envelope.no_disk_cache,
            run.nvme,
        )?;
        *disk_write_bytes = disk_write_bytes.saturating_add(written);
        Ok(())
    }

    pub(super) fn run_metal_decode_loop<F>(
        &self,
        ctx: MetalDecodeCtx<'_>,
        scratch: MetalDecodeScratch<'_>,
        mut grammar: Option<&mut GrammarController>,
        mut on_delta: F,
    ) -> Result<(SpecGenerationOutput, Vec<u32>, bool), InferError>
    where
        F: FnMut(&str),
    {
        let run = ctx.run;
        let graph = run.graph;
        let prompt_ids = &run.prepared.prompt_ids;
        let params = run.req.params;
        let envelope = run.req.envelope;
        let cancel = run.req.cancel;
        let stop_abort = run.stop_abort;
        let step = ctx.step;

        let telemetry = crate::scheduler::telemetry::global_telemetry();
        let t_decode_start = Instant::now();
        let _decode_guard = self.enter_decode_guard();
        let host_ple_required = self.gemma4_ple.is_some() && !graph.has_gpu_ple_table();
        let varlen_eligible = !ctx.has_mrope;
        let batch_eligible = !ctx.needs_host_logits_sampling
            && !ctx.has_mrope
            && graph.supports_batched_decode()
            && (ctx.greedy_gpu || graph.supports_device_sampling())
            && self.qwen4.is_none()
            && self.nvme_pager.is_none()
            && !self.has_qsa_layers
            && grammar.is_none();
        let _batch_decoder_guard = batch_eligible.then(|| self.batch_decode.enter_decoder());

        let mut generated_ids: Vec<u32> = Vec::new();
        let mut emitted_text = String::new();
        let mut utf8_dec = IncrementalUtf8Decoder::new();
        let mut rng_state = params.seed.max(1);
        let mut finish_reason = "length".to_owned();
        let mut next_id = ctx.initial_next_id;
        let mut disk_write_bytes = ctx.disk_write_bytes;

        let has_sliding_window = self.min_sliding_window().is_some();
        let has_predicted_tokens = run
            .spec_cfg
            .predicted_tokens
            .as_deref()
            .is_some_and(|p| !p.is_empty());
        let can_speculate = run.spec_cfg.enabled
            && ctx.greedy_gpu
            && !has_sliding_window
            && !ctx.has_mrope
            && self.gemma4_ple.is_none()
            && self.arch.num_kv_shared_layers == 0
            && self.qwen4.as_ref().is_none_or(|q| q.ple_layers.is_empty())
            && run.spec_cfg.max_draft_tokens > 0
            && (run.spec_cfg.forced_draft_tokens.is_some()
                || has_predicted_tokens
                || PromptLookupSpeculator::should_enable(1, self.gemm_crossover.max(4)))
            && graph.supports_verify_tokens();
        let can_tree_verify =
            can_speculate && !has_sliding_window && graph.supports_verify_tree_tokens();
        let speculator = if can_speculate {
            PromptLookupSpeculator::new(2, 4).ok()
        } else {
            None
        };
        let mut budget_ctrl = SpeculativeStepBudgetController::new(SpeculativeBudgetConfig {
            min_draft_tokens: 1,
            max_draft_tokens: run.spec_cfg.max_draft_tokens.clamp(1, 7),
            initial_draft_tokens: run.spec_cfg.max_draft_tokens.clamp(1, 7),
            ..Default::default()
        })?;
        let mut spec_context: Vec<u32> = if can_speculate {
            prompt_ids.to_vec()
        } else {
            Vec::new()
        };
        let kv_estimate = self.effective_placement_decision().estimated_kv_bytes;
        let mut pos = prompt_ids.len();
        let mut kv_tokens = prompt_ids.to_vec();
        let mut stop_aborted = false;
        let mut device_sampled_ready = false;
        let mut spec_drafted_tokens = 0u64;
        let mut spec_accepted_tokens = 0u64;
        let mut spec_verify_steps = 0u64;
        let mut spec_rollbacks = 0u64;
        let mut spec_verify_time_us = 0u64;
        let mut forced_used = false;
        let mut zero_accept_streak = 0usize;
        let mut spec_collapsed = false;
        let can_async_step = !ctx.needs_host_logits_sampling
            && graph.supports_async_device_sampling()
            && !ctx.has_mrope
            && !host_ple_required
            && self.qwen4.as_ref().is_none_or(|q| q.ple_layers.is_empty());

        let mut decode_step_idx = 0u64;
        while generated_ids.len() < ctx.max_gen {
            if cancel.load(Ordering::Acquire) {
                return Err(InferError::Cancelled);
            }
            if stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
                stop_aborted = true;
                finish_reason = "stop".to_owned();
                break;
            }
            if decode_step_idx > 0 {
                self.poll_step_boundary_yield_at(decode_step_idx);
            }
            decode_step_idx = decode_step_idx.saturating_add(1);
            let sampled = if ctx.greedy_gpu || device_sampled_ready {
                next_id
            } else {
                ctx.plan.apply_bias(scratch.logits, run.sampling_ext);
                if let Some(ctrl) = grammar.as_deref_mut() {
                    ctrl.apply_mask(scratch.logits, &emitted_text)?;
                }
                if ctx.has_presence_penalty {
                    sample_logits_fused(
                        scratch.logits,
                        &generated_ids,
                        None,
                        ctx.plan,
                        &mut rng_state,
                    )?
                } else {
                    sample_next_token(scratch.logits, &generated_ids, params, &mut rng_state)?
                }
            };
            if ctx.stop_tokens.is_stop(sampled) {
                finish_reason = "stop".to_owned();
                break;
            }
            if ctx.wants_logprobs
                && let Some(sink) = run.logprob_sink
            {
                let lp = ctx
                    .plan
                    .score_token_logprob(scratch.logits, sampled, run.sampling_ext);
                let mut guard_lp = sink.lock().map_err(|_| {
                    InferError::InvalidRequest("logprob sink lock poisoned".to_owned())
                })?;
                guard_lp.push(lp);
            }
            generated_ids.push(sampled);

            let use_varlen_decode = varlen_eligible
                && !can_speculate
                && self.varlen_batch.is_active()
                && generated_ids.len() < ctx.max_gen
                && pos < graph.max_seq_len();
            let use_batched_decode = !use_varlen_decode
                && batch_eligible
                && self.batch_decode.active_decoders() >= 2
                && generated_ids.len() < ctx.max_gen
                && pos < graph.max_seq_len();
            let use_async_step = can_async_step
                && !can_speculate
                && !use_varlen_decode
                && !use_batched_decode
                && generated_ids.len() < ctx.max_gen
                && pos < graph.max_seq_len()
                && !grammar
                    .as_deref()
                    .is_some_and(|g| g.phase != ThinkGatePhase::GrammarActive);
            if use_async_step {
                let _step_permit = step.acquire(self, false)?;
                *scratch.slot_dirtied = true;
                let t_step = Instant::now();
                let _ = self.step_coordinator.plan_decode_step(step.req_id)?;
                let step_outcome = self.advance_metal_async_decode_step(
                    MetalAsyncAdvanceArgs {
                        graph,
                        sampled,
                        greedy_gpu: ctx.greedy_gpu,
                        params,
                        generated_ids: &generated_ids,
                        pos: &mut pos,
                        rng_state: &mut rng_state,
                        cancel,
                        stop_abort,
                    },
                    grammar.as_deref_mut(),
                    &mut utf8_dec,
                    &mut emitted_text,
                    &mut kv_tokens,
                    &mut on_delta,
                )?;
                let Some(tok_out) = step_outcome else {
                    drop(_step_permit);
                    self.step_coordinator.commit_decode_step(
                        step.req_id,
                        1,
                        true,
                        t_step.elapsed().as_micros() as u64,
                    );
                    stop_aborted = true;
                    finish_reason = "stop".to_owned();
                    break;
                };
                next_id = tok_out;
                device_sampled_ready = true;
                if let Some(progress) = run.progress
                    && progress.checkpoint(
                        pos.div_ceil(KV_BLOCK_SIZE),
                        ctx.max_gen.saturating_sub(generated_ids.len()),
                        kv_estimate,
                    )
                {
                    self.reclaim_metal_slots_locked(run, step.slot_idx, &mut disk_write_bytes)?;
                }
                if ctx.has_gdn
                    && ctx.allow_reuse
                    && kv_tokens.len().is_multiple_of(DEFAULT_GDN_ANCHOR_INTERVAL)
                {
                    self.capture_metal_gdn_anchor(
                        graph,
                        run.effective_salt,
                        &kv_tokens,
                        GdnAnchorBoundary::IntervalStep,
                        false,
                    )?;
                }
                drop(_step_permit);
                self.step_coordinator.commit_decode_step(
                    step.req_id,
                    1,
                    false,
                    t_step.elapsed().as_micros() as u64,
                );
                continue;
            }

            if let Some(progress) = run.progress
                && progress.checkpoint(
                    pos.div_ceil(KV_BLOCK_SIZE),
                    ctx.max_gen.saturating_sub(generated_ids.len()),
                    kv_estimate,
                )
            {
                let _reclaim_permit = step.acquire(self, false)?;
                self.reclaim_metal_slots_locked(run, step.slot_idx, &mut disk_write_bytes)?;
            }
            if can_speculate {
                spec_context.push(sampled);
            }
            let delta = utf8_dec.push_token(&self.tokenizer, sampled);
            if !delta.is_empty() {
                on_delta(&delta);
                emitted_text.push_str(&delta);
            }
            if stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
                stop_aborted = true;
                finish_reason = "stop".to_owned();
                break;
            }
            if let Some(ctrl) = grammar.as_deref_mut() {
                ctrl.on_sampled(sampled, &emitted_text, &self.tokenizer)?;
            }
            if generated_ids.len() >= ctx.max_gen || pos >= graph.max_seq_len() {
                finish_reason = "length".to_owned();
                break;
            }

            if can_speculate && !spec_collapsed && !use_batched_decode && !use_varlen_decode {
                let proposal = choose_metal_spec_draft(
                    run.spec_cfg,
                    &mut budget_ctrl,
                    speculator.as_ref(),
                    &spec_context,
                    &generated_ids,
                    &mut forced_used,
                    SpecDraftPickParams {
                        gemm_crossover: self.gemm_crossover,
                        rem_gen: ctx.max_gen.saturating_sub(generated_ids.len()),
                        rem_ctx: graph.max_seq_len().saturating_sub(pos + 1),
                        can_tree_verify,
                        has_predicted_tokens,
                    },
                );
                if !matches!(proposal, SpecDraftProposal::None) {
                    let _step_permit = step.acquire(self, false)?;
                    *scratch.slot_dirtied = true;
                    let t_step = Instant::now();
                    let _ = self.step_coordinator.plan_decode_step(step.req_id)?;
                    let (drafted_len, step_outcome) = dispatch_metal_spec_verify_step(
                        SpecVerifyExecArgs {
                            graph,
                            proposal: &proposal,
                            sampled,
                            pos,
                            max_gen: ctx.max_gen,
                            has_shadow_state: ctx.has_shadow_state,
                            has_sliding_window,
                            stop_tokens: ctx.stop_tokens,
                            tokenizer: &self.tokenizer,
                            cancel,
                            stop_abort,
                        },
                        SpecVerifyEmitState {
                            generated_ids: &mut generated_ids,
                            spec_context: &mut spec_context,
                            kv_tokens: &mut kv_tokens,
                            utf8_dec: &mut utf8_dec,
                            emitted_text: &mut emitted_text,
                        },
                        &mut on_delta,
                    )?;
                    drop(_step_permit);
                    if let Some(out) = step_outcome {
                        if out.hit_eos {
                            finish_reason = "stop".to_owned();
                        }
                        if out.rolled_back {
                            spec_rollbacks = spec_rollbacks.saturating_add(1);
                        }
                        spec_drafted_tokens = spec_drafted_tokens.saturating_add(drafted_len as u64);
                        spec_accepted_tokens =
                            spec_accepted_tokens.saturating_add(out.accepted_drafts as u64);
                        spec_verify_steps = spec_verify_steps.saturating_add(1);
                        spec_verify_time_us = spec_verify_time_us.saturating_add(out.verify_us);
                        if out.accepted_drafts == 0 && drafted_len > 0 {
                            zero_accept_streak = zero_accept_streak.saturating_add(1);
                            let collapse_limit = if spec_accepted_tokens == 0 { 2 } else { 3 };
                            if has_predicted_tokens && zero_accept_streak >= collapse_limit {
                                spec_collapsed = true;
                            }
                        } else if out.accepted_drafts > 0 {
                            zero_accept_streak = 0;
                        }
                        telemetry.record_spec_step(
                            drafted_len as u64,
                            out.accepted_drafts as u64,
                            out.verify_us,
                        );
                        telemetry.record_mtp_step(drafted_len as u64, out.accepted_drafts as u64);
                        budget_ctrl.observe_step(drafted_len, out.accepted_drafts);
                        pos += out.total_nodes_committed;
                        self.step_coordinator.commit_decode_step(
                            step.req_id,
                            out.total_nodes_committed,
                            out.hit_eos,
                            t_step.elapsed().as_micros() as u64,
                        );
                        if out.hit_eos {
                            break;
                        }
                        next_id = out.next_id;
                        continue;
                    }
                }
            }

            if use_varlen_decode {
                if cancel.load(Ordering::Acquire) {
                    return Err(InferError::Cancelled);
                }
                let ple_tok = scratch
                    .ple
                    .compute_step_ple_vec(sampled, graph.has_gpu_ple_table())?;
                let wants_logits = ctx.needs_host_logits_sampling
                    || grammar.is_some()
                    || (!ctx.greedy_gpu && !graph.supports_device_sampling());
                let sample_params = if ctx.greedy_gpu || wants_logits {
                    None
                } else {
                    Some(OwnedSampleParams {
                        temperature: params.temperature,
                        top_p: params.top_p,
                        min_p: params.min_p,
                        top_k: u32::try_from(params.top_k).unwrap_or(u32::MAX),
                        repetition_penalty: params.repetition_penalty,
                        frequency_penalty: params.frequency_penalty,
                        rng_seed: rng_state,
                        history_tokens: generated_ids.clone(),
                    })
                };
                *scratch.slot_dirtied = true;
                let t_step = Instant::now();
                let block_table = self
                    .step_coordinator
                    .plan_decode_step_and_block_table(step.req_id, pos + 1)?;
                let outcome = self.varlen_batch.submit_and_wait_with_backend(
                    graph,
                    |prio| {
                        let mut target = step;
                        target.priority = prio;
                        target.acquire(self, false)
                    },
                    cancel,
                    VarlenStepTicket {
                        req_id: step.req_id,
                        seq_id: step.slot_idx,
                        slot_idx: step.slot_idx,
                        kind: VarlenTicketKind::Decode,
                        priority: step.priority,
                        start_pos: pos,
                        tokens: vec![sampled],
                        block_table,
                        emit_final_output: true,
                        wants_logits,
                        vocab_size: self.arch.vocab_size,
                        ple_batch: ple_tok,
                        sample_params,
                    },
                )?;
                scratch.ple.commit_step_ple_token(sampled);
                if !ctx.greedy_gpu && !wants_logits && params.temperature > 1e-5 {
                    step_xorshift64(&mut rng_state);
                }
                if let Some(src_logits) = outcome.logits.as_deref()
                    && scratch.logits.len() >= src_logits.len()
                {
                    scratch.logits[..src_logits.len()].copy_from_slice(src_logits);
                    device_sampled_ready = false;
                } else if let Some(tok_out) = outcome.next_token {
                    next_id = tok_out;
                    device_sampled_ready = true;
                }
                kv_tokens.push(sampled);
                pos += 1;
                if ctx.has_gdn
                    && ctx.allow_reuse
                    && kv_tokens.len().is_multiple_of(DEFAULT_GDN_ANCHOR_INTERVAL)
                {
                    let _anchor_permit = step.acquire(self, false)?;
                    self.capture_metal_gdn_anchor(
                        graph,
                        run.effective_salt,
                        &kv_tokens,
                        GdnAnchorBoundary::IntervalStep,
                        false,
                    )?;
                }
                self.step_coordinator.commit_decode_step(
                    step.req_id,
                    1,
                    false,
                    t_step.elapsed().as_micros() as u64,
                );
                continue;
            }

            if use_batched_decode {
                if cancel.load(Ordering::Acquire) {
                    return Err(InferError::Cancelled);
                }
                // Compute Gemma-4 PLE vector on CPU lock-free BEFORE submitting the ticket (skipped when GPU-resident).
                let ple_tok = if host_ple_required {
                    scratch.ple.compute_gemma4_ple_vec(sampled)?
                } else {
                    None
                };
                let sample_params = if ctx.greedy_gpu {
                    None
                } else {
                    Some(OwnedSampleParams {
                        temperature: params.temperature,
                        top_p: params.top_p,
                        min_p: params.min_p,
                        top_k: u32::try_from(params.top_k).unwrap_or(u32::MAX),
                        repetition_penalty: params.repetition_penalty,
                        frequency_penalty: params.frequency_penalty,
                        rng_seed: rng_state,
                        history_tokens: generated_ids.clone(),
                    })
                };
                *scratch.slot_dirtied = true;
                let t_step = Instant::now();
                let _ = self.step_coordinator.plan_decode_step(step.req_id)?;
                let tok_out = self.batch_decode.submit_and_wait(
                    self,
                    step,
                    BatchDecodeTicket {
                        slot_idx: step.slot_idx,
                        priority: step.priority,
                        token_id: sampled,
                        pos,
                        ple_tok,
                        sample_params,
                    },
                )?;
                if !ctx.greedy_gpu && params.temperature > 1e-5 {
                    step_xorshift64(&mut rng_state);
                }
                next_id = tok_out;
                device_sampled_ready = true;
                kv_tokens.push(sampled);
                pos += 1;
                if ctx.has_gdn
                    && ctx.allow_reuse
                    && kv_tokens.len().is_multiple_of(DEFAULT_GDN_ANCHOR_INTERVAL)
                {
                    let _anchor_permit = step.acquire(self, false)?;
                    self.capture_metal_gdn_anchor(
                        graph,
                        run.effective_salt,
                        &kv_tokens,
                        GdnAnchorBoundary::IntervalStep,
                        false,
                    )?;
                }
                self.step_coordinator.commit_decode_step(
                    step.req_id,
                    1,
                    false,
                    t_step.elapsed().as_micros() as u64,
                );
                continue;
            }

            if cancel.load(Ordering::Acquire) {
                return Err(InferError::Cancelled);
            }
            let use_device_sampling = !ctx.greedy_gpu
                && !ctx.needs_host_logits_sampling
                && graph.supports_device_sampling()
                && !grammar
                    .as_deref()
                    .is_some_and(GrammarController::requires_host_fallback);
            let vocab_bitmask = if use_device_sampling {
                match grammar.as_deref_mut() {
                    Some(ctrl) => ctrl.active_bitmask()?,
                    None => None,
                }
            } else {
                None
            };
            let _step_permit = step.acquire(self, false)?;
            *scratch.slot_dirtied = true;
            let t_step = Instant::now();
            let _ = self.step_coordinator.plan_decode_step(step.req_id)?;
            let decode_step = pos.saturating_sub(prompt_ids.len());
            let rope_pos = run.prepared.decode_rope_pos(decode_step);
            let use_mrope_embed = ctx.has_mrope && rope_pos != pos;
            if host_ple_required || use_mrope_embed || scratch.ple.has_q4_ple() {
                scratch.ple.upload(graph, sampled, use_mrope_embed)?;
            }
            if use_mrope_embed {
                self.token_scaled_embed(sampled, scratch.mrope_tok_emb);
                let rp = rope_pos as u32;
                next_id = graph.forward_embed_mrope(
                    scratch.mrope_tok_emb,
                    pos,
                    [rp, rp, rp],
                    ctx.mrope_sec,
                    if ctx.greedy_gpu {
                        None
                    } else {
                        Some(scratch.logits)
                    },
                )?;
                device_sampled_ready = false;
            } else if use_device_sampling {
                let sample_params = MetalSampleParams {
                    temperature: params.temperature,
                    top_p: params.top_p,
                    min_p: params.min_p,
                    top_k: u32::try_from(params.top_k).unwrap_or(u32::MAX),
                    repetition_penalty: params.repetition_penalty,
                    frequency_penalty: params.frequency_penalty,
                    rng_seed: rng_state,
                    history_tokens: &generated_ids,
                    vocab_bitmask: vocab_bitmask.filter(|m| !m.is_empty()),
                };
                let sampled_out = graph.forward_token_sampled(sampled, pos, &sample_params)?;
                if sampled_out.nan_detected {
                    return Err(InferError::InvalidArtifact(
                        "numerical divergence: device sampler reported no finite allowed logit"
                            .to_owned(),
                    ));
                }
                if params.temperature > 1e-5 {
                    step_xorshift64(&mut rng_state);
                }
                next_id = sampled_out.token_id;
                device_sampled_ready = true;
            } else {
                next_id = graph.forward_token(
                    sampled,
                    pos,
                    if ctx.greedy_gpu {
                        None
                    } else {
                        Some(scratch.logits)
                    },
                )?;
                device_sampled_ready = false;
            }
            kv_tokens.push(sampled);
            pos += 1;
            if ctx.has_gdn
                && ctx.allow_reuse
                && kv_tokens.len().is_multiple_of(DEFAULT_GDN_ANCHOR_INTERVAL)
            {
                self.capture_metal_gdn_anchor(
                    graph,
                    run.effective_salt,
                    &kv_tokens,
                    GdnAnchorBoundary::IntervalStep,
                    false,
                )?;
            }
            drop(_step_permit);
            self.step_coordinator.commit_decode_step(
                step.req_id,
                1,
                false,
                t_step.elapsed().as_micros() as u64,
            );
        }

        // Populate KV for the final sampled token on clean length termination so follow-up turns
        // reuse the entire `prompt_ids + generated_ids` sequence without re-prefilling the last token.
        if ctx.allow_reuse
            && !stop_aborted
            && !cancel.load(Ordering::Acquire)
            && finish_reason == "length"
            && !generated_ids.is_empty()
            && kv_tokens.len() + 1 == prompt_ids.len() + generated_ids.len()
            && pos < graph.max_seq_len()
        {
            let _tail_permit = step.acquire(self, false)?;
            *scratch.slot_dirtied = true;
            let last_tok = generated_ids[generated_ids.len() - 1];
            let decode_step = pos.saturating_sub(prompt_ids.len());
            let rope_pos = run.prepared.decode_rope_pos(decode_step);
            let use_mrope_embed = ctx.has_mrope && rope_pos != pos;
            if use_mrope_embed {
                scratch.ple.upload(graph, last_tok, true)?;
                self.token_scaled_embed(last_tok, scratch.mrope_tok_emb);
                let rp = rope_pos as u32;
                let _ = graph.forward_embed_mrope(
                    scratch.mrope_tok_emb,
                    pos,
                    [rp, rp, rp],
                    ctx.mrope_sec,
                    None,
                )?;
            } else if varlen_eligible && !can_speculate && self.varlen_batch.is_active() {
                let block_table = self
                    .step_coordinator
                    .block_table_u32_for_request(step.req_id, pos + 1)?;
                let ple_tok = scratch
                    .ple
                    .compute_step_ple_vec(last_tok, graph.has_gpu_ple_table())?;
                let seqs = [prism_hal::metal_graph::VarlenSeqDesc {
                    seq_id: step.slot_idx as u32,
                    token_offset: 0,
                    token_count: 1,
                    start_pos: pos as u32,
                    block_table_offset: 0,
                    num_blocks: block_table.len() as u32,
                }];
                let toks = [last_tok];
                let poses = [pos as u32];
                let mask = [false];
                let input = prism_hal::metal_graph::VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &block_table,
                    token_ids: &toks,
                    positions: &poses,
                    output_mask: &mask,
                    ple_tok_batch: ple_tok.as_deref(),
                    sample_params: None,
                };
                match graph.forward_varlen_batch(&input, None, &mut []) {
                    Ok(()) => {
                        scratch.ple.commit_step_ple_token(last_tok);
                    }
                    Err(prism_hal::HalError::Unavailable(_)) => {
                        if host_ple_required || scratch.ple.has_q4_ple() {
                            scratch.ple.upload(graph, last_tok, false)?;
                        }
                        let _ = graph.forward_token(last_tok, pos, None)?;
                    }
                    Err(err) => return Err(err.into()),
                }
            } else {
                if host_ple_required || scratch.ple.has_q4_ple() {
                    scratch.ple.upload(graph, last_tok, false)?;
                }
                let _ = graph.forward_token(last_tok, pos, None)?;
            }
            kv_tokens.push(last_tok);
        }

        let tail = utf8_dec.finish();
        if !tail.is_empty() {
            on_delta(&tail);
            emitted_text.push_str(&tail);
        }

        if !generated_ids.is_empty() {
            let dec_us = t_decode_start.elapsed().as_micros() as u64;
            let tpot_us = dec_us / generated_ids.len() as u64;
            telemetry.record_decode_tokens(generated_ids.len() as u64);
            telemetry.record_tpot_us(tpot_us);
            self.record_observed_decode_tpot_us(tpot_us.max(1));
        }
        if let (Some((bh, bm)), Some((ah, am))) = (ctx.cache_before, graph.expert_cache_stats()) {
            telemetry.record_expert_cache(ah.saturating_sub(bh), am.saturating_sub(bm));
        }
        Ok((
            SpecGenerationOutput {
                output: GenerationOutput {
                    text: emitted_text,
                    prompt_tokens: prompt_ids.len(),
                    completion_tokens: generated_ids.len(),
                    finish_reason,
                    radix_hit_tokens: ctx.radix_hit_tokens,
                    disk_write_bytes: if envelope.no_disk_cache {
                        0
                    } else {
                        disk_write_bytes
                    },
                },
                generated_ids,
                spec_drafted_tokens,
                spec_accepted_tokens,
                spec_verify_steps,
                spec_rollbacks,
                spec_verify_time_us,
                spec_cold_read_bytes_saved: 0,
            },
            kv_tokens,
            stop_aborted,
        ))
    }
}
