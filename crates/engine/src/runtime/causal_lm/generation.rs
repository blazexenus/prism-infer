//! Chat generation orchestration across CPU/hybrid Radix and Full-GPU MetalCausalGraph paths.

pub mod async_decode;
pub(super) mod batch_decode;
mod chunked_prefill;
mod ext_decode;
pub mod interleave;
mod metal_decode;
mod metal_loop;
mod metal_prefill;
pub(super) mod metal_retrieval;
mod tree_verify;
pub mod varlen_batch;
mod varlen_fallback;

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use self::async_decode::compute_gdn_prefill_checkpoints;
use self::ext_decode::{CpuExtDecodeInputs, run_cpu_ext_decode_loop};
use self::metal_loop::MetalGraphRunCtx;
use crate::error::InferError;
use crate::frontend::StructuredGrammarPlan;
use crate::scheduler::ChunkedPrefillController;
use crate::scheduler::kv_pool::{GdnAnchorBoundary, GdnAnchorSnapshot};
use crate::scheduler::radix::RadixPrefixCache;
use crate::runtime::tokenizer::{
    ChatMessageInput, HfTokenizer, StructuredChatMessage,
};
use crate::runtime::vision::{MediaAttachment, mix_media_attachments_salt};

use super::CausalLmModel;
use super::grammar::GrammarController;
use super::multimodal::PreparedMultimodalPrompt;
use super::prefill::RequestStateGuard;
use super::spec_offload::{
    CpuDecodeLoopInputs, SpecGenerationOutput, SpecOffloadConfig, run_cpu_spec_decode_loop,
};
use super::types::{GenerateChatRequest, GenerationOutput, SamplingExtensions, TokenLogprob};

/// One rendering for queue admission, streaming parser state and execution.
/// Vision encoders still run only after admission.
pub struct PreparedChat {
    prompt: String,
    text: Option<PreparedMultimodalPrompt>,
    fingerprint: String,
    started: Instant,
    progress: Option<crate::scheduler::DecodeProgress>,
    predicted_tokens: Option<Vec<u32>>,
    sampling_ext: SamplingExtensions,
    logprob_sink: Option<Arc<Mutex<Vec<TokenLogprob>>>>,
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

    /// Attaches extended sampling controls (`presence_penalty`, `logit_bias`, `logprobs`, `thinking_budget`).
    #[must_use]
    pub fn with_sampling_extensions(mut self, ext: SamplingExtensions) -> Self {
        self.sampling_ext = ext;
        self
    }

    /// Attaches a sink receiving per-token log-probability records when `logprobs` is enabled.
    #[must_use]
    pub fn with_logprob_sink(mut self, sink: Arc<Mutex<Vec<TokenLogprob>>>) -> Self {
        self.logprob_sink = Some(sink);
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
        let thinking = resolve_prepare_thinking(grammar, explicit_thinking);
        let prompt = self.tokenizer.format_chat_prompt_ext(
            messages,
            tools.filter(|t| !t.is_empty()),
            thinking,
        );
        self.finish_prepare_chat(prompt, has_media, started)
    }

    /// Prepares structured chat messages (`name`, `tool_call_id`, `reasoning_content`,
    /// `tool_calls`) via [`HfTokenizer::apply_chat_template_structured`].
    pub fn prepare_chat_structured(
        &self,
        messages: &[StructuredChatMessage],
        has_media: bool,
        grammar: Option<&StructuredGrammarPlan>,
        tools: Option<&[serde_json::Value]>,
        explicit_thinking: Option<bool>,
    ) -> Result<PreparedChat, InferError> {
        let started = Instant::now();
        let thinking = resolve_prepare_thinking(grammar, explicit_thinking);
        let prompt = self.tokenizer.apply_chat_template_structured(
            messages,
            tools.filter(|t| !t.is_empty()),
            thinking,
        );
        self.finish_prepare_chat(prompt, has_media, started)
    }

    fn finish_prepare_chat(
        &self,
        prompt: String,
        has_media: bool,
        started: Instant,
    ) -> Result<PreparedChat, InferError> {
        HfTokenizer::validate_input_len(&prompt)?;
        let text = if has_media {
            None
        } else {
            Some(self.prepare_multimodal_prompt(&prompt, &[])?)
        };
        let prompt_tokens = text.as_ref().map_or(0, |p| p.prompt_ids.len());
        let max_model_len = self.effective_max_context_len();
        if prompt_tokens >= max_model_len {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens,
                max_model_len,
            });
        }
        Ok(PreparedChat {
            prompt,
            text,
            fingerprint: self.weight_fingerprint.clone(),
            started,
            progress: None,
            predicted_tokens: None,
            sampling_ext: SamplingExtensions::default(),
            logprob_sink: None,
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
        let PreparedChat {
            prompt,
            text,
            started,
            reusable,
            progress,
            sampling_ext,
            logprob_sink,
            ..
        } = prepared;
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
        let effective_salt = effective_cache_salt(&envelope.cache_salt, req.media);
        let mut _volatile_vision_guard = VolatileVisionCacheGuard {
            multimodal: &self.multimodal,
            salt: None,
        };
        let prepared = match text {
            Some(text) => text,
            None if reusable => {
                let vision_salt =
                    resolve_vision_feature_cache_salt(&effective_salt, envelope.no_disk_cache);
                if envelope.no_disk_cache {
                    _volatile_vision_guard.salt = Some(vision_salt.as_ref().to_owned());
                }
                self.prepare_multimodal_prompt_with_cache(
                    &prompt,
                    req.media,
                    vision_salt.as_ref(),
                    envelope.no_disk_cache,
                )?
            }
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
            Some(
                GrammarController::new(self, plan, &prompt, self.arch.vocab_size)?
                    .with_thinking_budget(sampling_ext.thinking_budget),
            )
        } else if sampling_ext.thinking_budget.is_some() {
            Some(GrammarController::new_thinking_budget_only(
                Arc::clone(&self.tok_env),
                &self.tokenizer,
                &prompt,
                self.arch.vocab_size,
                sampling_ext.thinking_budget,
            ))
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
                    effective_salt: effective_salt.as_ref(),
                    sampling_ext: &sampling_ext,
                    logprob_sink: logprob_sink.as_ref(),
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
        let allow_cpu_prefix_reuse =
            reusable && !has_frontier_state && (!has_media || !envelope.no_disk_cache);
        let weight_fp = self.weight_fingerprint();
        let mut start_pos = 0usize;
        if allow_cpu_prefix_reuse {
            if !has_recurrent {
                if let Some((hit_len, snap)) = radix.match_prefix_versioned(
                    effective_salt.as_ref(),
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
                    effective_salt.as_ref(),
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
                            effective_salt.as_ref(),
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
                if cancel.load(Ordering::Acquire) {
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
                && allow_cpu_prefix_reuse
                && !envelope.no_disk_cache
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
                if cancel.load(Ordering::Acquire) {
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
                                effective_salt.as_ref(),
                                &self.model_id,
                                weight_fp,
                                prompt_ids[..idx + 1].to_vec(),
                                snap,
                                false,
                            ),
                        );
                    }
                    radix.insert_gdn_anchor_versioned(
                        effective_salt.as_ref(),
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
        if allow_cpu_prefix_reuse && prompt_ids.len() >= 4
            && (has_recurrent || radix_hit_tokens + 1 < prompt_ids.len())
        {
            if !has_recurrent {
                let snap = state.kv.snapshot_prefix(prompt_ids.len());
                disk_write_bytes = disk_write_bytes.saturating_add(
                    radix.insert_prefix_versioned_tracked(
                        effective_salt.as_ref(),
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
                            effective_salt.as_ref(),
                            &self.model_id,
                            weight_fp,
                            prompt_ids.clone(),
                            snap,
                            false,
                        ),
                    );
                }
                radix.insert_gdn_anchor_versioned(
                    effective_salt.as_ref(),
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
        let needs_cpu_ext_loop = sampling_ext.presence_penalty.abs() > 1e-4
            || !sampling_ext.logit_bias.is_empty()
            || sampling_ext.logprobs;
        let (
            mut output,
            generated_ids,
            mut processed_len,
            stop_aborted,
            spec_drafted_tokens,
            spec_accepted_tokens,
            spec_verify_steps,
            spec_rollbacks,
            spec_verify_time_us,
            spec_cold_read_bytes_saved,
        ) = {
            let _decode_guard = self.enter_decode_guard();
            let t_decode_phase = Instant::now();
            if needs_cpu_ext_loop {
                let res = run_cpu_ext_decode_loop(CpuExtDecodeInputs {
                    model: self,
                    prompt_ids,
                    max_seq,
                    params,
                    sampling_ext: &sampling_ext,
                    logprob_sink: logprob_sink.as_ref(),
                    cancel,
                    stop_abort,
                    stop_tokens: &stop_tokens,
                    grammar: grammar.as_mut(),
                    state: &mut state,
                    progress: progress.as_ref(),
                    initial_logits: logits,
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
                (
                    res.output,
                    res.generated_ids,
                    res.processed_len,
                    res.stop_aborted,
                    0u64,
                    0u64,
                    0u64,
                    0u64,
                    0u64,
                    0u64,
                )
            } else {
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
                (
                    res.output,
                    res.generated_ids,
                    res.processed_len,
                    res.stop_aborted,
                    res.spec_drafted_tokens,
                    res.spec_accepted_tokens,
                    res.spec_verify_steps,
                    res.spec_rollbacks,
                    res.spec_verify_time_us,
                    res.spec_cold_read_bytes_saved,
                )
            }
        };

        // Register full conversation sequence (`prompt_ids + generated_ids`) on clean completion
        // so subsequent multi-turn prompts hit the entire prior turn in L3 Radix.
        if allow_cpu_prefix_reuse
            && !generated_ids.is_empty()
            && !stop_aborted
            && !cancel.load(Ordering::Acquire)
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
                            effective_salt.as_ref(),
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
                                effective_salt.as_ref(),
                                &self.model_id,
                                weight_fp,
                                reg_tokens.clone(),
                                snap,
                                false,
                            ),
                        );
                    }
                    radix.insert_gdn_anchor_versioned(
                        effective_salt.as_ref(),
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

        output.disk_write_bytes = if envelope.no_disk_cache {
            0
        } else {
            disk_write_bytes
        };

        Ok(SpecGenerationOutput {
            output,
            generated_ids,
            spec_drafted_tokens,
            spec_accepted_tokens,
            spec_verify_steps,
            spec_rollbacks,
            spec_verify_time_us,
            spec_cold_read_bytes_saved,
        })
    }
}

fn resolve_prepare_thinking(
    grammar: Option<&StructuredGrammarPlan>,
    explicit_thinking: Option<bool>,
) -> Option<bool> {
    match grammar {
        Some(plan) if plan.auto_disable_thinking => Some(false),
        Some(plan) if plan.delay_until_think_close => Some(true),
        _ => explicit_thinking,
    }
}

static VOLATILE_VISION_SALT_SEQ: AtomicU64 = AtomicU64::new(1);

fn strip_media_salt_marker(salt: &str) -> &str {
    match salt.rsplit_once(":mm:") {
        Some((base, hex)) if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
            base
        }
        _ => salt,
    }
}

fn has_media_salt_marker(salt: &str) -> bool {
    strip_media_salt_marker(salt).len() != salt.len()
}

fn resolve_vision_feature_cache_salt<'a>(
    effective_salt: &'a str,
    no_disk_cache: bool,
) -> Cow<'a, str> {
    let base_salt = strip_media_salt_marker(effective_salt);
    if no_disk_cache {
        let seq = VOLATILE_VISION_SALT_SEQ.fetch_add(1, Ordering::Relaxed);
        Cow::Owned(format!("volatile:{seq}:{base_salt}"))
    } else {
        Cow::Borrowed(base_salt)
    }
}

struct VolatileVisionCacheGuard<'a> {
    multimodal: &'a crate::runtime::vision_encoder::MultimodalRegistry,
    salt: Option<String>,
}

impl Drop for VolatileVisionCacheGuard<'_> {
    fn drop(&mut self) {
        if let Some(salt) = self.salt.take() {
            self.multimodal.purge_feature_cache_salt(&salt);
        }
    }
}

fn effective_cache_salt<'a>(base_salt: &'a str, media: &[MediaAttachment]) -> Cow<'a, str> {
    if media.is_empty() || has_media_salt_marker(base_salt) {
        Cow::Borrowed(base_salt)
    } else {
        let mut env = prism_protocol::EngineSubmitEnvelope {
            cache_salt: base_salt.to_owned(),
            ..Default::default()
        };
        mix_media_attachments_salt(&mut env, media);
        Cow::Owned(env.cache_salt)
    }
}

pub(super) struct StopTokenSet<'a> {
    pub(super) eos_token_ids: &'a [u32],
    pub(super) im_end_id: Option<u32>,
    pub(super) turn_end_id: Option<u32>,
    pub(super) eot_id: Option<u32>,
}

impl<'a> StopTokenSet<'a> {
    pub(super) fn from_model(model: &'a CausalLmModel) -> Self {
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
