//! Wave 4 Metal 1-step double-buffered async decode, L2/L3 slot swap, and GPU GDN anchor cache.

pub mod gdn_anchors;
pub mod slot_router;
pub mod slot_swap;

pub use gdn_anchors::{
    CaptureMetalGdnAnchorArgs, DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES, InsertMetalGdnAnchorArgs,
    MetalGdnAnchor, MetalGdnAnchorCache, compute_gdn_prefill_checkpoints,
};
pub(crate) use slot_router::{MetalWave4Runtime, PrepareMetalSlotArgs};
pub use slot_swap::{
    EvictMetalSlotArgs, MetalSlotSwapPool, MetalSwapTier, RestoreMetalSlotArgs,
    SwappedMetalSlotMeta, evict_metal_slot_to_l2_l3, restore_metal_slot_from_l2_l3,
};

use std::sync::atomic::{AtomicBool, Ordering};

use prism_hal::metal_graph::{MetalCausalGraph, MetalSampleParams, SampledToken};

use crate::error::InferError;
use crate::runtime::tokenizer::{HfTokenizer, IncrementalUtf8Decoder};

use super::super::grammar::{GrammarController, ThinkGatePhase};
use super::super::{CausalLmModel, SamplingParams};
use super::metal_decode::step_xorshift64;

struct AsyncDrainGuard<'a> {
    graph: &'a MetalCausalGraph,
    armed: bool,
}

impl Drop for AsyncDrainGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.graph.cancel_pending_async();
        }
    }
}

/// Inputs for one 1-step double-buffered asynchronous Metal decode pass.
pub struct MetalAsyncStepInput<'a> {
    pub graph: &'a MetalCausalGraph,
    pub token_id: u32,
    pub pos: usize,
    pub sample_params: &'a MetalSampleParams<'a>,
    pub tokenizer: &'a HfTokenizer,
    pub cancel: &'a AtomicBool,
    pub stop_abort: Option<&'a AtomicBool>,
}

/// Mutable host text state updated concurrently while GPU step N executes.
pub struct MetalAsyncStepState<'a> {
    pub utf8_dec: &'a mut IncrementalUtf8Decoder,
    pub emitted_text: &'a mut String,
}

/// Result of [`run_metal_async_decode_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalAsyncStepOutcome {
    Completed { sampled: SampledToken },
    StopAborted,
}

/// Submits GPU step N (`submit_token_sampled`) and overlaps execution with host step N-1
/// UTF-8 decoding, SSE delta emission, and cancellation/stop checks before awaiting step N.
pub fn run_metal_async_decode_step<F>(
    input: MetalAsyncStepInput<'_>,
    state: MetalAsyncStepState<'_>,
    on_delta: &mut F,
) -> Result<MetalAsyncStepOutcome, InferError>
where
    F: FnMut(&str),
{
    if input.cancel.load(Ordering::Acquire) {
        return Err(InferError::Cancelled);
    }
    if input.stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
        return Ok(MetalAsyncStepOutcome::StopAborted);
    }
    input
        .graph
        .submit_token_sampled(input.token_id, input.pos, input.sample_params)?;
    let mut drain = AsyncDrainGuard {
        graph: input.graph,
        armed: true,
    };

    let delta = state.utf8_dec.push_token(input.tokenizer, input.token_id);
    if !delta.is_empty() {
        on_delta(&delta);
        state.emitted_text.push_str(&delta);
    }

    if input.cancel.load(Ordering::Acquire) {
        return Err(InferError::Cancelled);
    }
    if input.stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
        return Ok(MetalAsyncStepOutcome::StopAborted);
    }

    let sampled = input.graph.await_token_sampled()?;
    drain.armed = false;
    if sampled.nan_detected {
        return Err(InferError::InvalidArtifact(
            "numerical divergence: device sampler reported no finite allowed logit".to_owned(),
        ));
    }
    Ok(MetalAsyncStepOutcome::Completed { sampled })
}

pub(super) struct MetalAsyncAdvanceArgs<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) sampled: u32,
    pub(super) greedy_gpu: bool,
    pub(super) params: &'a SamplingParams,
    pub(super) generated_ids: &'a [u32],
    pub(super) pos: &'a mut usize,
    pub(super) rng_state: &'a mut u64,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
}

impl CausalLmModel {
    pub(super) fn advance_metal_async_decode_step<F>(
        &self,
        args: MetalAsyncAdvanceArgs<'_>,
        grammar: Option<&mut GrammarController>,
        utf8_dec: &mut IncrementalUtf8Decoder,
        emitted_text: &mut String,
        kv_tokens: &mut Vec<u32>,
        on_delta: &mut F,
    ) -> Result<Option<u32>, InferError>
    where
        F: FnMut(&str),
    {
        let MetalAsyncAdvanceArgs {
            graph,
            sampled,
            greedy_gpu,
            params,
            generated_ids,
            pos,
            rng_state,
            cancel,
            stop_abort,
        } = args;
        let vocab_bitmask = match grammar {
            Some(ctrl) if ctrl.phase == ThinkGatePhase::GrammarActive => {
                ctrl.on_sampled(sampled, "", &self.tokenizer)?;
                ctrl.active_bitmask()?
            }
            Some(_) => None,
            None => None,
        };
        let sample_params = if greedy_gpu {
            MetalSampleParams::default()
        } else {
            MetalSampleParams {
                temperature: params.temperature,
                top_p: params.top_p,
                min_p: params.min_p,
                top_k: u32::try_from(params.top_k).unwrap_or(u32::MAX),
                repetition_penalty: params.repetition_penalty,
                frequency_penalty: params.frequency_penalty,
                rng_seed: *rng_state,
                history_tokens: generated_ids,
                vocab_bitmask: vocab_bitmask.filter(|m| !m.is_empty()),
            }
        };
        let outcome = run_metal_async_decode_step(
            MetalAsyncStepInput {
                graph,
                token_id: sampled,
                pos: *pos,
                sample_params: &sample_params,
                tokenizer: &self.tokenizer,
                cancel,
                stop_abort,
            },
            MetalAsyncStepState {
                utf8_dec,
                emitted_text,
            },
            on_delta,
        )?;
        kv_tokens.push(sampled);
        *pos += 1;
        match outcome {
            MetalAsyncStepOutcome::StopAborted => Ok(None),
            MetalAsyncStepOutcome::Completed { sampled: out_tok } => {
                if !greedy_gpu && params.temperature > 1e-5 {
                    step_xorshift64(rng_state);
                }
                Ok(Some(out_tok.token_id))
            }
        }
    }
}
