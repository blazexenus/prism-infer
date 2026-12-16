//! Chat generation orchestration across CPU/hybrid Radix and Full-GPU MetalCausalGraph paths.

pub mod async_decode;
mod chunked_prefill;
mod tree_verify;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use prism_hal::metal_graph::{MetalCausalGraph, MetalSampleParams};

use self::async_decode::{
    MetalAsyncAdvanceArgs, PrepareMetalSlotArgs, compute_gdn_prefill_checkpoints,
};
use self::chunked_prefill::MetalChunkPrefillArgs;
use self::tree_verify::{
    LinearVerifyStepArgs, TreeVerifyStepArgs, try_verify_linear_tokens_metal,
    try_verify_suffix_tree_metal,
};
use crate::error::InferError;
use crate::frontend::StructuredGrammarPlan;
use crate::scheduler::kv_pool::{
    DEFAULT_GDN_ANCHOR_INTERVAL, GdnAnchorBoundary, GdnAnchorSnapshot, KV_BLOCK_SIZE,
};
use crate::scheduler::radix::RadixPrefixCache;
use crate::scheduler::{
    ChunkedPrefillController, PromptLookupSpeculator, SpeculativeBudgetConfig,
    SpeculativeStepBudgetController,
};
use crate::runtime::tokenizer::{ChatMessageInput, HfTokenizer, IncrementalUtf8Decoder};

use super::CausalLmModel;
use super::grammar::GrammarController;
use super::multimodal::PreparedMultimodalPrompt;
use super::prefill::RequestStateGuard;
use super::sampling::sample_next_token;
use super::spec_offload::{
    CpuDecodeLoopInputs, SpecGenerationOutput, SpecOffloadConfig, run_cpu_spec_decode_loop,
};
use super::types::{GenerateChatRequest, GenerationOutput};

/// One rendering for queue admission, streaming parser state and execution.
/// Vision encoders still run only after admission.
pub struct PreparedChat {
    prompt: String,
    text: Option<PreparedMultimodalPrompt>,
    fingerprint: String,
    started: Instant,
    progress: Option<crate::scheduler::DecodeProgress>,
    predicted_tokens: Option<Vec<u32>>,
    reusable: bool,
}

impl PreparedChat {
    /// Anonymous request salts are one-shot. Avoid building snapshots that cannot hit.
    pub fn request_local(mut self) -> Self {
        self.reusable = false;
        self
    }

    pub fn with_progress(mut self, progress: crate::scheduler::DecodeProgress) -> Self {
        self.progress = Some(progress);
        self
    }

    /// Attaches OpenAI Predicted Outputs token IDs for edit/rewrite speculative acceleration.
    #[must_use]
    pub fn with_predicted_tokens(mut self, predicted_tokens: Vec<u32>) -> Self {
        self.predicted_tokens = (!predicted_tokens.is_empty()).then_some(predicted_tokens);
        self
    }

    pub fn tokens(&self) -> &[u32] {
        self.text.as_ref().map_or(&[], |text| text.prompt_ids.as_slice())
    }

    pub fn parser(&self, stops: Vec<String>) -> crate::frontend::StreamingDeltaParser {
        crate::frontend::StreamingDeltaParser::for_prompt(stops, &self.prompt)
    }
}

pub(super) struct ChatSpecRunOptions<'a> {
    pub(super) spec_cfg: &'a SpecOffloadConfig,
    pub(super) grammar_plan: Option<&'a StructuredGrammarPlan>,
    pub(super) prepared: PreparedChat,
    pub(super) stop_abort: Option<&'a AtomicBool>,
}

impl crate::scheduler::PrefixLookup for CausalLmModel {
    fn matched_tokens(&self, radix: &RadixPrefixCache, request: &crate::scheduler::QueuedRequest) -> usize {
        let tokens = &request.prompt_tokens;
        let salt = &request.cache_salt;
        if tokens.is_empty() || self.frontier.has_request_state(&self.layers) { return 0; }
        if self.metal_graph.is_some() {
            if request.no_disk_cache { return 0; }
            if self.gdn_layer_count > 0 {
                return self.matched_metal_gdn_tokens_nonblocking(salt, tokens);
            }
            return self.matched_metal_non_gdn_with_swap(salt, tokens);
        }
        let fp = self.weight_fingerprint();
        if self.gdn_layer_count > 0 {
            if request.no_disk_cache { return 0; }
            let pos = radix.cached_anchor_len(salt, &self.model_id, fp, tokens);
            return if radix.cached_prefix_len(salt, &self.model_id, fp, &tokens[..pos], false) == pos {
                pos
            } else { 0 };
        }
        radix.cached_prefix_len(salt, &self.model_id, fp, tokens, request.no_disk_cache)
            .min(tokens.len().saturating_sub(1))
    }
}

impl CausalLmModel {
    pub(super) fn build_adaptive_prefill_controller(&self) -> ChunkedPrefillController {
        let mut ctrl = self.build_prefill_controller();
        let observed_us = self.observed_decode_tpot_us();
        if observed_us > 0 {
            ctrl.observe_decode_latency_ms(observed_us as f64 / 1_000.0);
        }
        ctrl
    }

    pub fn prepare_chat(
        &self,
        messages: &[ChatMessageInput],
        has_media: bool,
        grammar: Option<&StructuredGrammarPlan>,
        tools: Option<&[serde_json::Value]>,
        explicit_thinking: Option<bool>,
    ) -> Result<PreparedChat, InferError> {
        let started = Instant::now();
        let thinking = match grammar {
            Some(plan) if plan.auto_disable_thinking => Some(false),
            Some(plan) if plan.delay_until_think_close => Some(true),
            _ => explicit_thinking,
        };
        let prompt = self.tokenizer.format_chat_prompt_ext(
            messages, tools.filter(|t| !t.is_empty()), thinking,
        );
        HfTokenizer::validate_input_len(&prompt)?;
        let text = if has_media { None } else { Some(self.prepare_multimodal_prompt(&prompt, &[])?) };
        let prompt_tokens = text.as_ref().map_or(0, |p| p.prompt_ids.len());
        let max_model_len = self.effective_max_context_len();
        if prompt_tokens >= max_model_len {
            return Err(InferError::ContextLengthExceeded { prompt_tokens, max_model_len });
        }
        Ok(PreparedChat {
            prompt,
            text,
            fingerprint: self.weight_fingerprint.clone(),
            started,
            progress: None,
            predicted_tokens: None,
            reusable: true,
        })
    }

    pub fn generate_prepared_chat<F>(
        &self,
        req: &GenerateChatRequest<'_>,
        grammar_plan: Option<&StructuredGrammarPlan>,
        mut prepared: PreparedChat,
        stop_abort: Option<&AtomicBool>,
        radix: &RadixPrefixCache,
        on_token: F,
    ) -> Result<GenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let mut spec_cfg = SpecOffloadConfig::auto_for_model(self);
        if let Some(predicted_tokens) = prepared.predicted_tokens.take() {
            spec_cfg = spec_cfg.with_predicted_tokens(predicted_tokens);
        }
        self.generate_chat_with_spec_config(
            req,
            ChatSpecRunOptions {
                spec_cfg: &spec_cfg,
                grammar_plan,
                prepared,
                stop_abort,
            },
            radix,
            on_token,
        )
        .map(|res| res.output)
    }

    pub(super) fn generate_chat_with_spec_config<F>(
        &self,
        req: &GenerateChatRequest<'_>,
        opts: ChatSpecRunOptions<'_>,
        radix: &RadixPrefixCache,
        on_token: F,
    ) -> Result<SpecGenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let ChatSpecRunOptions {
            spec_cfg,
            grammar_plan,
            prepared,
            stop_abort,
        } = opts;
        if prepared.fingerprint != self.weight_fingerprint || prepared.text.is_some() != req.media.is_empty() {
            return Err(InferError::InvalidRequest("prepared chat does not match model or media".to_owned()));
        }
        let PreparedChat { prompt, text, started, reusable, progress, .. } = prepared;
        let mut first = true;
        let mut emit = on_token;
        let on_token = move |piece: &str| {
            if first && !piece.is_empty() {
                first = false;
                crate::scheduler::telemetry::global_telemetry().record_ttft_ms(started.elapsed().as_millis() as u64);
            }
            emit(piece);
        };
        let params = req.params;
        let envelope = req.envelope;
        let cancel = req.cancel;
        let prepared = match text {
            Some(text) => text,
            None => self.prepare_multimodal_prompt(&prompt, req.media)?,
        };
        let prompt_ids = &prepared.prompt_ids;
        let has_media = prepared.has_media();

        let max_ctx = self.effective_max_context_len();
        if prompt_ids.len() >= max_ctx {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens: prompt_ids.len(),
                max_model_len: max_ctx,
            });
        }

        let mut grammar = if let Some(plan) = grammar_plan {
            Some(GrammarController::new(
                self,
                plan,
                &prompt,
                self.arch.vocab_size,
            )?)
        } else {
            None
        };

        // Ultra-fast Full-GPU Single-CommandBuffer Metal path (Apple Silicon UMA).
        // Never fall through to CPU path when metal_graph owns the layers (self.layers is cleared).
        if let Some(graph) = &self.metal_graph {
            return self.generate_chat_metal_graph(
                MetalGraphRunCtx {
                    graph,
                    prepared: &prepared,
                    reusable,
                    progress: progress.as_ref(),
                    req,
                    spec_cfg,
                    stop_abort,
                    nvme: radix.nvme_pool().map(std::sync::Arc::as_ref),
                },
                grammar.as_mut(),
                on_token,
            );
        }

        let device = &self.device;
        let max_seq = (prompt_ids.len() + params.max_tokens + 2).min(max_ctx);
        // RAII guard ensures KV, GDN recurrent slots, and scratchpad volatile-zero on EVERY exit path.
        let mut state = RequestStateGuard::allocate(self, max_seq, envelope.no_disk_cache);

        // L3 Radix prefix + sparse GDN anchor lookup isolated by (cache_salt, model_id, weight_fingerprint)
        let has_recurrent = self.gdn_layer_count > 0;
        let has_frontier_state = self.frontier.has_request_state(&self.layers);
        let weight_fp = self.weight_fingerprint();
        let mut start_pos = 0usize;
        if reusable && !has_media && !has_frontier_state {
            if !has_recurrent {
                if let Some((hit_len, snap)) = radix.match_prefix_versioned(
                    &envelope.cache_salt,
                    &self.model_id,
                    weight_fp,
                    prompt_ids,
                    envelope.no_disk_cache,
                ) && state.kv.restore_prefix(hit_len, &snap).is_ok()
                {
                    // Exact replay still needs logits. Re-evaluate just the final input token.
                    start_pos = hit_len.min(prompt_ids.len().saturating_sub(1));
                    if start_pos < hit_len {
                        for layer in &mut state.kv.layers {
                            layer.seq_len = layer.seq_len.min(start_pos);
                        }
                    }
                }
            } else if !envelope.no_disk_cache
                && let Some(anchor) = radix.match_gdn_anchor_versioned(
                    &envelope.cache_salt,
                    &self.model_id,
                    weight_fp,
                    prompt_ids,
                )
                && anchor.token_pos > 0
                && anchor.token_pos < prompt_ids.len()
                && anchor.layers.len() == state.gdn_states.len()
            {
                let kv_ok = if state.kv.layers.iter().any(|l| l.kv_dim > 0) {
                    radix
                        .match_prefix_versioned(
                            &envelope.cache_salt,
                            &self.model_id,
                            weight_fp,
                            &prompt_ids[..anchor.token_pos],
                            false,
                        )
                        .is_some_and(|(hit_len, snap)| {
                            hit_len == anchor.token_pos
                                && state.kv.restore_prefix(hit_len, &snap).is_ok()
                        })
                } else {
                    true
                };
                if kv_ok {
                    let mut gdn_ok = true;
                    for (dst, src) in state.gdn_states.iter_mut().zip(anchor.layers.iter()) {
                        if dst.copy_from_state(src).is_err() {
                            gdn_ok = false;
                            break;
                        }
                    }
                    if gdn_ok {
                        start_pos = anchor.token_pos;
                    } else {
                        state.kv.release(device);
                        for dst in &mut state.gdn_states {
                            dst.reset_fast();
                        }
                    }
                }
            }
        }
        let radix_hit_tokens = start_pos;
        let telemetry = crate::scheduler::telemetry::global_telemetry();

        // Prefill remaining prompt tokens (adaptive ChunkedPrefillController for dense FullAttn models)
        let mut logits = vec![0.0f32; self.arch.vocab_size];
        let remaining = &prompt_ids[start_pos..];
        let mut disk_write_bytes = 0u64;
        if self.can_use_batch_prefill(remaining.len(), has_media, prompt_ids.len()) {
            let mut prefill_ctrl = self.build_adaptive_prefill_controller();
            let mut offset = 0usize;
            while offset < remaining.len() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(InferError::Cancelled);
                }
                let pending = remaining.len() - offset;
                let active_decode = self.active_decode_seqs();
                let chunk_len = prefill_ctrl
                    .plan_chunk(active_decode, pending)
                    .chunk_tokens
                    .max(1)
                    .min(pending);
                let end = offset + chunk_len;
                let is_last_chunk = end == remaining.len();
                self.forward_prefill_batch(
                    device,
                    &remaining[offset..end],
                    start_pos + offset,
                    &mut state.kv,
                    state.frontier_req_id,
                    is_last_chunk.then_some(&mut logits),
                )?;
                offset = end;
            }
        } else {
            let cpu_gdn_checkpoints = if has_recurrent
                && reusable
                && !envelope.no_disk_cache
                && !has_media
                && !has_frontier_state
            {
                let stop_tokens = StopTokenSet::from_model(self);
                compute_gdn_prefill_checkpoints(
                    prompt_ids,
                    start_pos,
                    &[
                        stop_tokens.im_end_id,
                        stop_tokens.turn_end_id,
                        stop_tokens.eot_id,
                    ],
                    self.tokenizer.token_id("<think>"),
                )
            } else {
                Vec::new()
            };
            for (idx, &tok) in prompt_ids.iter().enumerate().skip(start_pos) {
                if cancel.load(Ordering::Relaxed) {
                    return Err(InferError::Cancelled);
                }
                let need_logits = idx + 1 == prompt_ids.len();
                let out_logits = if need_logits {
                    Some(logits.as_mut_slice())
                } else {
                    None
                };
                state.scratch.mrope_coords = prepared.position_3d_at(idx);
                if let Some(vis_vec) = prepared.embedding_at(idx) {
                    self.forward_embed(
                        vis_vec,
                        idx,
                        &mut state.kv,
                        &mut state.gdn_states,
                        &mut state.scratch,
                        out_logits,
                    )?;
                } else {
                    self.forward_token(
                        tok,
                        idx,
                        &mut state.kv,
                        &mut state.gdn_states,
                        &mut state.scratch,
                        out_logits,
                    )?;
                }
                if let Some(&(_, boundary)) =
                    cpu_gdn_checkpoints.iter().find(|&&(cp, _)| cp == idx + 1)
                {
                    let snap = state.kv.snapshot_prefix(idx + 1);
                    if !snap.is_empty() {
                        disk_write_bytes = disk_write_bytes.saturating_add(
                            radix.insert_prefix_versioned_tracked(
                                &envelope.cache_salt,
                                &self.model_id,
                                weight_fp,
                                prompt_ids[..idx + 1].to_vec(),
                                snap,
                                false,
                            ),
                        );
                    }
                    radix.insert_gdn_anchor_versioned(
                        &envelope.cache_salt,
                        &self.model_id,
                        weight_fp,
                        prompt_ids[..idx + 1].to_vec(),
                        GdnAnchorSnapshot {
                            token_pos: idx + 1,
                            boundary,
                            layers: state.gdn_states.clone(),
                            no_disk_cache: false,
                            last_used_seq: 0,
                        },
                    );
                }
            }
            state.scratch.mrope_coords = None;
        }

        telemetry.record_prefill_tokens(prompt_ids.len().saturating_sub(radix_hit_tokens) as u64);

        // Cache full prompt KV snapshot + sparse GDN TurnEnd anchor into L3 Radix
        if reusable && !has_media && !has_frontier_state && prompt_ids.len() >= 4
            && (has_recurrent || radix_hit_tokens + 1 < prompt_ids.len())
        {
            if !has_recurrent {
                let snap = state.kv.snapshot_prefix(prompt_ids.len());
                disk_write_bytes = disk_write_bytes.saturating_add(
                    radix.insert_prefix_versioned_tracked(
                        &envelope.cache_salt,
                        &self.model_id,
                        weight_fp,
                        prompt_ids.clone(),
                        snap,
                        envelope.no_disk_cache,
                    ),
                );
            } else if !envelope.no_disk_cache {
                let snap = state.kv.snapshot_prefix(prompt_ids.len());
                if !snap.is_empty() {
                    disk_write_bytes = disk_write_bytes.saturating_add(
                        radix.insert_prefix_versioned_tracked(
                            &envelope.cache_salt,
                            &self.model_id,
                            weight_fp,
                            prompt_ids.clone(),
                            snap,
                            false,
                        ),
                    );
                }
                radix.insert_gdn_anchor_versioned(
                    &envelope.cache_salt,
                    &self.model_id,
                    weight_fp,
                    prompt_ids.clone(),
                    GdnAnchorSnapshot {
                        token_pos: prompt_ids.len(),
                        boundary: GdnAnchorBoundary::TurnEnd,
                        layers: state.gdn_states.clone(),
                        no_disk_cache: false,
                        last_used_seq: 0,
                    },
                );
            }
        }

        // Autoregressive / SpecOffload decode loop delegated cleanly to `spec_offload.rs`.
        let stop_tokens = StopTokenSet::from_model(self);
        let decode_rope = |step_idx: usize| prepared.decode_rope_pos(step_idx);
        let decode_mrope = |step_idx: usize| prepared.decode_mrope_coords(step_idx);
        let loop_res = {
            let _decode_guard = self.enter_decode_guard();
            let t_decode_phase = Instant::now();
            let res = run_cpu_spec_decode_loop(CpuDecodeLoopInputs {
                model: self,
                prompt_ids,
                max_seq,
                params,
                spec_cfg,
                cancel,
                stop_abort,
                stop_tokens: &stop_tokens,
                grammar: grammar.as_mut(),
                state: &mut state,
                progress: progress.as_ref(),
                initial_logits: logits,
                has_media,
                radix_hit_tokens,
                decode_rope_fn: &decode_rope,
                decode_mrope_fn: &decode_mrope,
                on_token,
            })?;
            if res.output.completion_tokens > 0 {
                let dec_us = t_decode_phase.elapsed().as_micros() as u64;
                let tpot_us = (dec_us / res.output.completion_tokens as u64).max(1);
                self.record_observed_decode_tpot_us(tpot_us);
            }
            res
        };
        let generated_ids = loop_res.generated_ids;
        let stop_aborted = loop_res.stop_aborted;
        let mut processed_len = loop_res.processed_len;

        // Register full conversation sequence (`prompt_ids + generated_ids`) on clean completion
        // so subsequent multi-turn prompts hit the entire prior turn in L3 Radix.
        if reusable && !has_media
            && !has_frontier_state
            && !generated_ids.is_empty()
            && !stop_aborted
            && !cancel.load(Ordering::Relaxed)
        {
            let mut full_tokens = Vec::with_capacity(prompt_ids.len() + generated_ids.len());
            full_tokens.extend_from_slice(prompt_ids);
            full_tokens.extend_from_slice(&generated_ids);
            if processed_len + 1 == full_tokens.len() && full_tokens.len() <= max_seq {
                let last_idx = generated_ids.len() - 1;
                let last_tok = generated_ids[last_idx];
                let rope_pos = prepared.decode_rope_pos(last_idx);
                state.scratch.mrope_coords = prepared.decode_mrope_coords(last_idx);
                self.forward_token(
                    last_tok,
                    rope_pos,
                    &mut state.kv,
                    &mut state.gdn_states,
                    &mut state.scratch,
                    None,
                )?;
                state.scratch.mrope_coords = None;
                processed_len += 1;
            }
            let reg_len = full_tokens.len().min(processed_len);
            if reg_len > prompt_ids.len() && reg_len >= 4 {
                let reg_tokens = full_tokens[..reg_len].to_vec();
                if !has_recurrent {
                    let snap = state.kv.snapshot_prefix(reg_len);
                    disk_write_bytes = disk_write_bytes.saturating_add(
                        radix.insert_prefix_versioned_tracked(
                            &envelope.cache_salt,
                            &self.model_id,
                            weight_fp,
                            reg_tokens,
                            snap,
                            envelope.no_disk_cache,
                        ),
                    );
                } else if !envelope.no_disk_cache {
                    let snap = state.kv.snapshot_prefix(reg_len);
                    if !snap.is_empty() {
                        disk_write_bytes = disk_write_bytes.saturating_add(
                            radix.insert_prefix_versioned_tracked(
                                &envelope.cache_salt,
                                &self.model_id,
                                weight_fp,
                                reg_tokens.clone(),
                                snap,
                                false,
                            ),
                        );
                    }
                    radix.insert_gdn_anchor_versioned(
                        &envelope.cache_salt,
                        &self.model_id,
                        weight_fp,
                        reg_tokens,
                        GdnAnchorSnapshot {
                            token_pos: reg_len,
                            boundary: GdnAnchorBoundary::TurnEnd,
                            layers: state.gdn_states.clone(),
                            no_disk_cache: false,
                            last_used_seq: 0,
                        },
                    );
                }
            }
        }

        let mut output = loop_res.output;
        output.disk_write_bytes = if envelope.no_disk_cache {
            0
        } else {
            disk_write_bytes
        };

        Ok(SpecGenerationOutput {
            output,
            generated_ids,
            spec_drafted_tokens: loop_res.spec_drafted_tokens,
            spec_accepted_tokens: loop_res.spec_accepted_tokens,
            spec_verify_steps: loop_res.spec_verify_steps,
            spec_rollbacks: loop_res.spec_rollbacks,
            spec_verify_time_us: loop_res.spec_verify_time_us,
            spec_cold_read_bytes_saved: loop_res.spec_cold_read_bytes_saved,
        })
    }

    fn generate_chat_metal_graph<F>(
        &self,
        ctx: MetalGraphRunCtx<'_>,
        mut grammar: Option<&mut GrammarController>,
        mut on_delta: F,
    ) -> Result<SpecGenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let MetalGraphRunCtx {
            graph,
            progress,
            reusable,
            prepared,
            req,
            spec_cfg,
            stop_abort,
            nvme,
        } = ctx;
        let prompt_ids = &prepared.prompt_ids;
        let has_media = prepared.has_media();
        let params = req.params;
        let envelope = req.envelope;
        let cancel = req.cancel;
        let greedy_gpu = grammar.is_none()
            && params.temperature <= 1e-5
            && (params.repetition_penalty - 1.0).abs() <= 1e-4
            && params.frequency_penalty.abs() <= 1e-4;
        let mut logits = if greedy_gpu {
            Vec::new()
        } else {
            vec![0.0f32; self.arch.vocab_size]
        };

        let mut guard = self
            .metal_kv_prefix
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned()))?;

        // Multi-slot GPU KV/GDN reuse backed by MetalGdnAnchorCache + L2/L3 slot swap
        let has_gdn = self.gdn_layer_count > 0;
        let allow_reuse = reusable && !has_media && !envelope.no_disk_cache;
        let slot_prep = self.prepare_metal_slot_for_run(
            &mut guard,
            PrepareMetalSlotArgs {
                graph,
                cache_salt: &envelope.cache_salt,
                prompt_ids,
                min_sliding_window: self.min_sliding_window(),
                allow_reuse,
                no_disk_cache: envelope.no_disk_cache,
                has_gdn,
                nvme,
            },
        )?;
        let slot_idx = slot_prep.slot_idx;
        let radix_hit_tokens = slot_prep.radix_hit_tokens;
        let mut disk_write_bytes = slot_prep.disk_write_bytes;
        let stop_tokens = StopTokenSet::from_model(self);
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

        let run_res = (|| -> Result<(SpecGenerationOutput, Vec<u32>, bool), InferError> {
            let mut ple_tok_buf = self.gemma4_ple.as_ref().map(|p| {
                vec![0.0f32; self.arch.num_hidden_layers * p.ple_dim]
            });
            let q4_ple_layers = self
                .qwen4
                .as_ref()
                .map_or(&[][..], |q| q.ple_layers.as_slice());
            let mut q4_ple_prevs: Vec<Vec<u32>> = q4_ple_layers
                .iter()
                .map(|p| {
                    let win = p.ngram_size.saturating_sub(1);
                    let mut prev = vec![p.eos_token_id; win];
                    if win > 0 && radix_hit_tokens > 0 {
                        let prefix = &prompt_ids[..radix_hit_tokens];
                        let take = prefix.len().min(win);
                        prev[win - take..].copy_from_slice(&prefix[prefix.len() - take..]);
                    }
                    prev
                })
                .collect();
            let mut q4_ple_bufs: Vec<Vec<f32>> = q4_ple_layers
                .iter()
                .map(|p| vec![0.0f32; p.ple_embed_dim])
                .collect();
            let mut upload_ple_tok = |tok_id: u32| -> Result<(), InferError> {
                if let (Some(ple), Some(buf)) = (&self.gemma4_ple, ple_tok_buf.as_mut()) {
                    let tid = (tok_id as usize).min(ple.embed_tokens_per_layer.rows().saturating_sub(1));
                    ple.embed_tokens_per_layer.read_row_into(tid, buf)?;
                    let scale = (ple.ple_dim as f32).sqrt();
                    for v in buf.iter_mut() {
                        *v *= scale;
                    }
                    graph.set_ple_tok(buf)?;
                }
                for ((ple, prev), buf) in q4_ple_layers
                    .iter()
                    .zip(q4_ple_prevs.iter_mut())
                    .zip(q4_ple_bufs.iter_mut())
                {
                    ple.lookup_ngram_embed(tok_id, prev, buf)?;
                    graph.set_qwen4_ple_layer_embed(ple.layer_idx, buf)?;
                }
                Ok(())
            };
            let has_mrope = prepared.has_mrope();
            let mrope_sec = prepared.mrope_sections_t_h();
            let mut mrope_tok_emb = if has_mrope {
                vec![0.0f32; self.arch.hidden_size]
            } else {
                Vec::new()
            };

            let cache_before = graph.expert_cache_stats();
            let mut prefill_ctrl = self.build_adaptive_prefill_controller();
            let rem = &prompt_ids[radix_hit_tokens..];
            let mut next_id = if !has_media
                && self.qwen4.is_none()
                && self.gemma4_ple.is_some()
                && graph.supports_prefill_tokens_ple()
            {
                let ple = self.gemma4_ple.as_ref().ok_or_else(|| {
                    InferError::InvalidArtifact("missing gemma4_ple state".to_owned())
                })?;
                self.prefill_metal_chunked(
                    &mut prefill_ctrl,
                    MetalChunkPrefillArgs {
                        graph,
                        tokens: rem,
                        start_pos: radix_hit_tokens,
                        emit_final_logits: !greedy_gpu,
                        logits: &mut logits,
                        ple: Some(ple),
                        cancel,
                        stop_abort,
                    },
                )?
            } else if has_media
                || self.gemma4_ple.is_some()
                || self.qwen4.is_some()
            {
                let zero_ple_tok = self
                    .gemma4_ple
                    .as_ref()
                    .map(|p| vec![0.0f32; self.arch.num_hidden_layers * p.ple_dim]);
                let zero_q4_ples: Vec<(usize, Vec<f32>)> = q4_ple_layers
                    .iter()
                    .map(|p| (p.layer_idx, vec![0.0f32; p.ple_embed_dim]))
                    .collect();
                let mut last_id = 0u32;
                let can_batch_text = !has_mrope
                    && self.qwen4.is_none()
                    && (self.gemma4_ple.is_none() || graph.supports_prefill_tokens_ple());
                let mut i = 0usize;
                while i < rem.len() {
                    if cancel.load(Ordering::Relaxed)
                        || stop_abort.is_some_and(|s| s.load(Ordering::Acquire))
                    {
                        return Err(InferError::Cancelled);
                    }
                    let pos = radix_hit_tokens + i;
                    if let Some(vis_vec) = prepared.embedding_at(pos) {
                        let is_last = i + 1 == rem.len();
                        let out_logits = if is_last && !greedy_gpu {
                            Some(&mut logits[..])
                        } else {
                            None
                        };
                        if let Some(zeros) = &zero_ple_tok {
                            graph.set_ple_tok(zeros)?;
                        }
                        for (layer_idx, zeros) in &zero_q4_ples {
                            graph.set_qwen4_ple_layer_embed(*layer_idx, zeros)?;
                        }
                        if has_mrope && let Some([ct, ch, cw]) = prepared.position_3d_at(pos) {
                            last_id = graph.forward_embed_mrope(
                                vis_vec,
                                pos,
                                [ct.max(0) as u32, ch.max(0) as u32, cw.max(0) as u32],
                                mrope_sec,
                                out_logits,
                            )?;
                        } else {
                            last_id = graph.forward_embed(vis_vec, pos, out_logits)?;
                        }
                        i += 1;
                    } else if can_batch_text {
                        let mut end = i + 1;
                        while end < rem.len() && prepared.embedding_at(radix_hit_tokens + end).is_none() {
                            end += 1;
                        }
                        let seg = &rem[i..end];
                        let is_last = end == rem.len();
                        last_id = self.prefill_metal_chunked(
                            &mut prefill_ctrl,
                            MetalChunkPrefillArgs {
                                graph,
                                tokens: seg,
                                start_pos: pos,
                                emit_final_logits: is_last && !greedy_gpu,
                                logits: &mut logits,
                                ple: self.gemma4_ple.as_ref(),
                                cancel,
                                stop_abort,
                            },
                        )?;
                        i = end;
                    } else {
                        let tok = rem[i];
                        let is_last = i + 1 == rem.len();
                        let out_logits = if is_last && !greedy_gpu {
                            Some(&mut logits[..])
                        } else {
                            None
                        };
                        upload_ple_tok(tok)?;
                        if has_mrope && let Some([ct, ch, cw]) = prepared.position_3d_at(pos) {
                            self.token_scaled_embed(tok, &mut mrope_tok_emb);
                            last_id = graph.forward_embed_mrope(
                                &mrope_tok_emb,
                                pos,
                                [ct.max(0) as u32, ch.max(0) as u32, cw.max(0) as u32],
                                mrope_sec,
                                out_logits,
                            )?;
                        } else {
                            last_id = graph.forward_token(tok, pos, out_logits)?;
                        }
                        if let Some(&(_, boundary)) =
                            gdn_checkpoints.iter().find(|&&(cp, _)| cp == pos + 1)
                        {
                            self.capture_metal_gdn_anchor(
                                graph,
                                &envelope.cache_salt,
                                &prompt_ids[..pos + 1],
                                boundary,
                                envelope.no_disk_cache,
                            )?;
                        }
                        i += 1;
                    }
                }
                last_id
            } else if !gdn_checkpoints.is_empty() {
                self.prefill_metal_with_gdn_checkpoints(
                    &mut prefill_ctrl,
                    MetalChunkPrefillArgs {
                        graph,
                        tokens: rem,
                        start_pos: radix_hit_tokens,
                        emit_final_logits: !greedy_gpu,
                        logits: &mut logits,
                        ple: None,
                        cancel,
                        stop_abort,
                    },
                    prompt_ids,
                    &gdn_checkpoints,
                    &envelope.cache_salt,
                )?
            } else {
                self.prefill_metal_chunked(
                    &mut prefill_ctrl,
                    MetalChunkPrefillArgs {
                        graph,
                        tokens: rem,
                        start_pos: radix_hit_tokens,
                        emit_final_logits: !greedy_gpu,
                        logits: &mut logits,
                        ple: None,
                        cancel,
                        stop_abort,
                    },
                )?
            };

            let telemetry = crate::scheduler::telemetry::global_telemetry();
            telemetry.record_prefill_tokens(prompt_ids.len().saturating_sub(radix_hit_tokens) as u64);
            let t_decode_start = std::time::Instant::now();
            let _decode_guard = self.enter_decode_guard();

            let mut generated_ids: Vec<u32> = Vec::new();
            let mut emitted_text = String::new();
            let mut utf8_dec = IncrementalUtf8Decoder::new();
            let mut rng_state = params.seed.max(1);
            let mut finish_reason = "length".to_owned();

            let max_gen = params
                .max_tokens
                .min(graph.max_seq_len().saturating_sub(prompt_ids.len()));
            let can_speculate = spec_cfg.enabled
                && greedy_gpu
                && !has_mrope
                && self.gemma4_ple.is_none()
                && self.arch.num_kv_shared_layers == 0
                && self.qwen4.as_ref().is_none_or(|q| q.ple_layers.is_empty())
                && spec_cfg.max_draft_tokens > 0
                && (spec_cfg.forced_draft_tokens.is_some()
                    || PromptLookupSpeculator::should_enable(1, self.gemm_crossover.max(4)))
                && graph.supports_verify_tokens();
            let speculator = if can_speculate {
                PromptLookupSpeculator::new(2, 4).ok()
            } else {
                None
            };
            let mut budget_ctrl = SpeculativeStepBudgetController::new(SpeculativeBudgetConfig {
                min_draft_tokens: 1,
                max_draft_tokens: spec_cfg.max_draft_tokens.clamp(1, 7),
                initial_draft_tokens: spec_cfg.max_draft_tokens.clamp(1, 7),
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
            let can_async_step = graph.supports_async_device_sampling()
                && !has_mrope
                && self.gemma4_ple.is_none()
                && self.qwen4.as_ref().is_none_or(|q| q.ple_layers.is_empty());
            while generated_ids.len() < max_gen {
                if cancel.load(Ordering::Relaxed) {
                    return Err(InferError::Cancelled);
                }
                if stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
                    stop_aborted = true;
                    finish_reason = "stop".to_owned();
                    break;
                }
                let sampled = if greedy_gpu || device_sampled_ready {
                    next_id
                } else {
                    if let Some(ctrl) = grammar.as_deref_mut() {
                        ctrl.apply_mask(&mut logits, &emitted_text)?;
                    }
                    sample_next_token(&logits, &generated_ids, params, &mut rng_state)?
                };
                if stop_tokens.is_stop(sampled) {
                    finish_reason = "stop".to_owned();
                    break;
                }
                generated_ids.push(sampled);
                let use_async_step = can_async_step
                    && !can_speculate
                    && generated_ids.len() < max_gen
                    && pos < graph.max_seq_len()
                    && !grammar
                        .as_deref()
                        .is_some_and(|g| g.phase != super::grammar::ThinkGatePhase::GrammarActive);
                if use_async_step {
                    match self.advance_metal_async_decode_step(
                        MetalAsyncAdvanceArgs {
                            graph,
                            sampled,
                            greedy_gpu,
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
                    )? {
                        None => {
                            stop_aborted = true;
                            finish_reason = "stop".to_owned();
                            break;
                        }
                        Some(tok_out) => {
                            next_id = tok_out;
                            device_sampled_ready = true;
                        }
                    }
                    if let Some(progress) = progress
                        && progress.checkpoint(
                            pos.div_ceil(KV_BLOCK_SIZE),
                            max_gen.saturating_sub(generated_ids.len()),
                            kv_estimate,
                        )
                    {
                        let written = self.reclaim_metal_slots_to_l2_l3(
                            graph,
                            &mut guard,
                            slot_idx,
                            envelope.no_disk_cache,
                            nvme,
                        )?;
                        disk_write_bytes = disk_write_bytes.saturating_add(written);
                    }
                    if has_gdn && allow_reuse && kv_tokens.len().is_multiple_of(DEFAULT_GDN_ANCHOR_INTERVAL) {
                        self.capture_metal_gdn_anchor(
                            graph,
                            &envelope.cache_salt,
                            &kv_tokens,
                            GdnAnchorBoundary::IntervalStep,
                            false,
                        )?;
                    }
                    continue;
                }
                if let Some(progress) = progress {
                    let reclaim = progress.checkpoint(
                        pos.div_ceil(KV_BLOCK_SIZE),
                        max_gen.saturating_sub(generated_ids.len()),
                        kv_estimate,
                    );
                    if reclaim {
                        let written = self.reclaim_metal_slots_to_l2_l3(
                            graph,
                            &mut guard,
                            slot_idx,
                            envelope.no_disk_cache,
                            nvme,
                        )?;
                        disk_write_bytes = disk_write_bytes.saturating_add(written);
                    }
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
                if generated_ids.len() >= max_gen || pos >= graph.max_seq_len() {
                    finish_reason = "length".to_owned();
                    break;
                }
                if can_speculate {
                    let rem_gen = max_gen.saturating_sub(generated_ids.len());
                    let rem_ctx = graph.max_seq_len().saturating_sub(pos + 1);
                    let budget = if rem_gen >= 2 && rem_ctx >= 1 {
                        budget_ctrl
                            .recommend_budget(
                                1,
                                self.gemm_crossover.max(4),
                                spec_cfg.vram_utilization_hint,
                                spec_cfg.admission_paused,
                                rem_gen,
                                rem_ctx + 1,
                            )
                            .draft_tokens
                            .min(rem_gen - 1)
                            .min(rem_ctx)
                    } else {
                        0
                    };
                    let forced_slice = if budget > 0
                        && let Some(forced) = spec_cfg.forced_draft_tokens.as_ref()
                        && !forced_used
                        && !forced.is_empty()
                    {
                        forced_used = true;
                        Some(forced[..forced.len().min(budget)].to_vec())
                    } else {
                        None
                    };
                    let suffix_tree = if forced_slice.is_none()
                        && budget > 0
                        && let Some(spec) = speculator.as_ref()
                    {
                        Some(spec.propose_suffix_tree(&spec_context, budget))
                    } else {
                        None
                    };
                    let (drafted_len, step_outcome) = if let Some(tree) = suffix_tree.as_ref()
                        && graph.supports_verify_tree_tokens()
                        && tree.is_multi_branch()
                        && tree.len() < prism_hal::metal_graph::PRISM_MAX_TREE_VERIFY_TOKENS
                    {
                        (
                            tree.len(),
                            try_verify_suffix_tree_metal(
                                TreeVerifyStepArgs {
                                    graph,
                                    tree,
                                    sampled,
                                    pos,
                                    max_gen,
                                    has_gdn,
                                    stop_tokens: &stop_tokens,
                                    tokenizer: &self.tokenizer,
                                },
                                &mut generated_ids,
                                &mut spec_context,
                                &mut kv_tokens,
                                &mut utf8_dec,
                                &mut emitted_text,
                                &mut on_delta,
                            )?,
                        )
                    } else {
                        let draft = forced_slice
                            .or_else(|| suffix_tree.map(|t| t.tokens))
                            .unwrap_or_default();
                        let len = draft.len();
                        let out = try_verify_linear_tokens_metal(
                            LinearVerifyStepArgs {
                                graph,
                                draft: &draft,
                                sampled,
                                pos,
                                has_gdn,
                                stop_tokens: &stop_tokens,
                                tokenizer: &self.tokenizer,
                            },
                            &mut generated_ids,
                            &mut spec_context,
                            &mut kv_tokens,
                            &mut utf8_dec,
                            &mut emitted_text,
                            &mut on_delta,
                        )?;
                        (len, out)
                    };
                    if let Some(out) = step_outcome {
                        if out.hit_eos {
                            finish_reason = "stop".to_owned();
                        }
                        if out.rolled_back {
                            spec_rollbacks = spec_rollbacks.saturating_add(1);
                        }
                        spec_drafted_tokens =
                            spec_drafted_tokens.saturating_add(drafted_len as u64);
                        spec_accepted_tokens =
                            spec_accepted_tokens.saturating_add(out.accepted_drafts as u64);
                        spec_verify_steps = spec_verify_steps.saturating_add(1);
                        spec_verify_time_us = spec_verify_time_us.saturating_add(out.verify_us);
                        telemetry.record_spec_step(
                            drafted_len as u64,
                            out.accepted_drafts as u64,
                            out.verify_us,
                        );
                        telemetry.record_mtp_step(drafted_len as u64, out.accepted_drafts as u64);
                        budget_ctrl.observe_step(drafted_len, out.accepted_drafts);
                        pos += out.total_nodes_committed;
                        if out.hit_eos {
                            break;
                        }
                        next_id = out.next_id;
                        continue;
                    }
                }
                upload_ple_tok(sampled)?;
                let decode_step = pos.saturating_sub(prompt_ids.len());
                let rope_pos = prepared.decode_rope_pos(decode_step);
                if has_mrope && rope_pos != pos {
                    self.token_scaled_embed(sampled, &mut mrope_tok_emb);
                    let rp = rope_pos as u32;
                    next_id = graph.forward_embed_mrope(
                        &mrope_tok_emb,
                        pos,
                        [rp, rp, rp],
                        mrope_sec,
                        if greedy_gpu { None } else { Some(&mut logits) },
                    )?;
                    device_sampled_ready = false;
                } else if !greedy_gpu
                    && graph.supports_device_sampling()
                    && !grammar
                        .as_deref()
                        .is_some_and(GrammarController::requires_host_fallback)
                {
                    let vocab_bitmask = match grammar.as_deref_mut() {
                        Some(ctrl) => ctrl.active_bitmask()?,
                        None => None,
                    };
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
                        if greedy_gpu { None } else { Some(&mut logits) },
                    )?;
                    device_sampled_ready = false;
                }
                kv_tokens.push(sampled);
                pos += 1;
                if has_gdn && allow_reuse && kv_tokens.len().is_multiple_of(DEFAULT_GDN_ANCHOR_INTERVAL) {
                    self.capture_metal_gdn_anchor(
                        graph,
                        &envelope.cache_salt,
                        &kv_tokens,
                        GdnAnchorBoundary::IntervalStep,
                        false,
                    )?;
                }
            }

            // Populate KV for the final sampled token on clean length termination so follow-up turns
            // reuse the entire `prompt_ids + generated_ids` sequence without re-prefilling the last token.
            if allow_reuse
                && !stop_aborted
                && !cancel.load(Ordering::Relaxed)
                && finish_reason == "length"
                && !generated_ids.is_empty()
                && kv_tokens.len() + 1 == prompt_ids.len() + generated_ids.len()
                && pos < graph.max_seq_len()
            {
                let last_tok = generated_ids[generated_ids.len() - 1];
                upload_ple_tok(last_tok)?;
                let decode_step = pos.saturating_sub(prompt_ids.len());
                let rope_pos = prepared.decode_rope_pos(decode_step);
                if has_mrope && rope_pos != pos {
                    self.token_scaled_embed(last_tok, &mut mrope_tok_emb);
                    let rp = rope_pos as u32;
                    let _ = graph.forward_embed_mrope(
                        &mrope_tok_emb,
                        pos,
                        [rp, rp, rp],
                        mrope_sec,
                        None,
                    )?;
                } else {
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
            if let (Some((bh, bm)), Some((ah, am))) = (cache_before, graph.expert_cache_stats()) {
                telemetry.record_expert_cache(ah.saturating_sub(bh), am.saturating_sub(bm));
            }
            Ok((
                SpecGenerationOutput {
                    output: GenerationOutput {
                        text: emitted_text,
                        prompt_tokens: prompt_ids.len(),
                        completion_tokens: generated_ids.len(),
                        finish_reason,
                        radix_hit_tokens,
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
        })();

        match run_res {
            Ok((out, kv_tokens, stop_aborted)) => {
                if !allow_reuse {
                    guard.clear_slot(slot_idx);
                    if envelope.no_disk_cache {
                        self.purge_metal_wave4_salt(&envelope.cache_salt);
                        let _ = graph.reset_kv_slot(slot_idx as u32, true);
                    }
                } else {
                    if has_gdn && !stop_aborted && !cancel.load(Ordering::Relaxed) {
                        let _ = self.capture_metal_gdn_anchor(
                            graph,
                            &envelope.cache_salt,
                            &kv_tokens,
                            GdnAnchorBoundary::TurnEnd,
                            false,
                        );
                    }
                    // Keep full-turn resident in-RAM prefix (`prompt_ids + generated_ids`) for same-salt follow-up turns.
                    guard.touch(slot_idx, envelope.cache_salt.clone(), kv_tokens);
                }
                self.sync_metal_prefix_snapshot(&guard);
                Ok(out)
            }
            Err(e) => {
                guard.clear_slot(slot_idx);
                if envelope.no_disk_cache {
                    self.purge_metal_wave4_salt(&envelope.cache_salt);
                }
                self.sync_metal_prefix_snapshot(&guard);
                let _ = graph.reset_kv_slot(slot_idx as u32, envelope.no_disk_cache);
                Err(e)
            }
        }
    }
}

#[inline]
fn step_xorshift64(rng_state: &mut u64) {
    if *rng_state == 0 {
        *rng_state = 1;
    }
    *rng_state ^= *rng_state >> 12;
    *rng_state ^= *rng_state << 25;
    *rng_state ^= *rng_state >> 27;
}

struct MetalGraphRunCtx<'a> {
    progress: Option<&'a crate::scheduler::DecodeProgress>,
    reusable: bool,
    graph: &'a MetalCausalGraph,
    prepared: &'a PreparedMultimodalPrompt,
    req: &'a GenerateChatRequest<'a>,
    spec_cfg: &'a SpecOffloadConfig,
    stop_abort: Option<&'a AtomicBool>,
    nvme: Option<&'a crate::scheduler::nvme_kv::NvmeKvTierPool>,
}

pub(super) struct StopTokenSet<'a> {
    eos_token_ids: &'a [u32],
    im_end_id: Option<u32>,
    turn_end_id: Option<u32>,
    eot_id: Option<u32>,
}

impl<'a> StopTokenSet<'a> {
    fn from_model(model: &'a CausalLmModel) -> Self {
        Self {
            eos_token_ids: &model.arch.eos_token_ids,
            im_end_id: model.tokenizer.token_id("<|im_end|>"),
            turn_end_id: model.tokenizer.token_id("<turn|>"),
            eot_id: model.tokenizer.token_id("<end_of_turn>"),
        }
    }

    pub(super) fn is_stop(&self, tok: u32) -> bool {
        self.eos_token_ids.contains(&tok)
            || self.im_end_id == Some(tok)
            || self.turn_end_id == Some(tok)
            || self.eot_id == Some(tok)
    }
}

#[cfg(test)]
mod tests;
