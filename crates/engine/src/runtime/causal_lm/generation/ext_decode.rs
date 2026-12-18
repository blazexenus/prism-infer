//! CPU extended sampling decode loop supporting `presence_penalty`, `logit_bias`,
//! `logprobs` collection, and `GrammarController` (`thinking_budget`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::error::InferError;
use crate::runtime::tokenizer::IncrementalUtf8Decoder;
use crate::scheduler::DecodeProgress;

use super::super::CausalLmModel;
use super::super::grammar::GrammarController;
use super::super::prefill::RequestStateGuard;
use super::super::sampling::{DeviceSamplingPlan, sample_logits_fused};
use super::super::types::{GenerationOutput, SamplingExtensions, SamplingParams, TokenLogprob};
use super::StopTokenSet;

pub(super) struct CpuExtDecodeInputs<'a, 'm, F> {
    pub(super) model: &'a CausalLmModel,
    pub(super) prompt_ids: &'a [u32],
    pub(super) max_seq: usize,
    pub(super) params: &'a SamplingParams,
    pub(super) sampling_ext: &'a SamplingExtensions,
    pub(super) logprob_sink: Option<&'a Arc<Mutex<Vec<TokenLogprob>>>>,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) grammar: Option<&'a mut GrammarController>,
    pub(super) state: &'a mut RequestStateGuard<'m>,
    pub(super) progress: Option<&'a DecodeProgress>,
    pub(super) initial_logits: Vec<f32>,
    pub(super) radix_hit_tokens: usize,
    pub(super) decode_rope_fn: &'a dyn Fn(usize) -> usize,
    pub(super) decode_mrope_fn: &'a dyn Fn(usize) -> Option<[i32; 3]>,
    pub(super) on_token: F,
}

pub(super) struct CpuExtDecodeOutcome {
    pub(super) output: GenerationOutput,
    pub(super) generated_ids: Vec<u32>,
    pub(super) processed_len: usize,
    pub(super) stop_aborted: bool,
}

pub(super) fn run_cpu_ext_decode_loop<F>(
    mut inp: CpuExtDecodeInputs<'_, '_, F>,
) -> Result<CpuExtDecodeOutcome, InferError>
where
    F: FnMut(&str),
{
    let model = inp.model;
    let params = inp.params;
    let telemetry = crate::scheduler::telemetry::global_telemetry();
    let t_decode_start = Instant::now();

    let mut logits = inp.initial_logits;
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut emitted_text = String::new();
    let mut utf8_dec = IncrementalUtf8Decoder::new();
    let mut rng_state = params.seed.max(1);
    let mut finish_reason = "length".to_owned();
    let mut stop_aborted = false;
    let mut processed_len = inp.prompt_ids.len();
    let plan = DeviceSamplingPlan::from_params_with_ext(params, inp.sampling_ext);

    while generated_ids.len() < params.max_tokens {
        if inp.cancel.load(Ordering::Acquire) {
            return Err(InferError::Cancelled);
        }
        if inp.stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
            stop_aborted = true;
            finish_reason = "stop".to_owned();
            break;
        }
        if let Some(progress) = inp.progress {
            progress.cpu_step(
                &mut inp.state.kv,
                params.max_tokens - generated_ids.len(),
                inp.max_seq,
            );
        }

        plan.apply_bias(&mut logits, inp.sampling_ext);
        if let Some(ctrl) = inp.grammar.as_deref_mut() {
            ctrl.apply_mask(&mut logits, &emitted_text)?;
        }
        let next_id = sample_logits_fused(&logits, &generated_ids, None, &plan, &mut rng_state)?;
        if inp.stop_tokens.is_stop(next_id) {
            finish_reason = "stop".to_owned();
            break;
        }
        if inp.sampling_ext.logprobs
            && let Some(sink) = inp.logprob_sink
        {
            let lp = plan.score_token_logprob(&logits, next_id, inp.sampling_ext);
            let mut guard_lp = sink.lock().map_err(|_| {
                InferError::InvalidRequest("logprob sink lock poisoned".to_owned())
            })?;
            guard_lp.push(lp);
        }

        generated_ids.push(next_id);
        let delta = utf8_dec.push_token(&model.tokenizer, next_id);
        if !delta.is_empty() {
            (inp.on_token)(&delta);
            emitted_text.push_str(&delta);
        }
        if inp.stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
            stop_aborted = true;
            finish_reason = "stop".to_owned();
            break;
        }
        if let Some(ctrl) = inp.grammar.as_deref_mut() {
            ctrl.on_sampled(next_id, &emitted_text, &model.tokenizer)?;
        }

        let pos = processed_len;
        if pos + 1 >= inp.max_seq || generated_ids.len() >= params.max_tokens {
            finish_reason = "length".to_owned();
            break;
        }

        let decode_step = pos.saturating_sub(inp.prompt_ids.len());
        let rope_pos = (inp.decode_rope_fn)(decode_step);
        inp.state.scratch.mrope_coords = (inp.decode_mrope_fn)(decode_step);
        model.forward_token(
            next_id,
            rope_pos,
            &mut inp.state.kv,
            &mut inp.state.gdn_states,
            &mut inp.state.scratch,
            Some(&mut logits),
        )?;
        inp.state.scratch.mrope_coords = None;
        processed_len += 1;
    }

    let tail = utf8_dec.finish();
    if !tail.is_empty() {
        (inp.on_token)(&tail);
        emitted_text.push_str(&tail);
    }
    if !generated_ids.is_empty() {
        let dec_us = t_decode_start.elapsed().as_micros() as u64;
        telemetry.record_decode_tokens(generated_ids.len() as u64);
        telemetry.record_tpot_us(dec_us / generated_ids.len() as u64);
    }

    Ok(CpuExtDecodeOutcome {
        output: GenerationOutput {
            text: emitted_text,
            prompt_tokens: inp.prompt_ids.len(),
            completion_tokens: generated_ids.len(),
            finish_reason,
            radix_hit_tokens: inp.radix_hit_tokens,
            disk_write_bytes: 0,
        },
        generated_ids,
        processed_len,
        stop_aborted,
    })
}
