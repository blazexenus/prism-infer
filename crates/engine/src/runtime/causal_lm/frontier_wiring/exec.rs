//! Live execution helpers for Phase 2C frontier layers (`MLA`, `Mamba-2`, `QSA`, `Engram`, `DSpark`, `Sinks`, `mHC`).

use prism_hal::HalDevice;
use rayon::prelude::*;

use crate::error::InferError;
use crate::scheduler::kv_pool::LayerKvCache;
use crate::runtime::mamba2::{Mamba2Layer, Mamba2LayerState, Mamba2Scratch};
use crate::runtime::mla::dsa::DsaIndexerCache;
use crate::runtime::mla::loader::MlaLayer;
use crate::runtime::mla::MlaLatentCache;

use super::super::ops::attn_softmax_with_sink;
use super::super::qwen4::Qwen4QsaIndexer;
use super::shadow::{lock_checked, lock_unpoison};
use super::FrontierRuntimeState;

pub(in crate::runtime::causal_lm) struct QsaSelectArgs<'a> {
    pub(in crate::runtime::causal_lm) req_id: u64,
    pub(in crate::runtime::causal_lm) layer_idx: usize,
    pub(in crate::runtime::causal_lm) indexer: &'a Qwen4QsaIndexer,
    pub(in crate::runtime::causal_lm) norm_x: &'a [f32],
    pub(in crate::runtime::causal_lm) kv_seq_len: usize,
    pub(in crate::runtime::causal_lm) start_t: usize,
    pub(in crate::runtime::causal_lm) eps: f32,
}

pub(in crate::runtime::causal_lm) struct FrontierPrefillInput<'a> {
    pub(in crate::runtime::causal_lm) req_id: u64,
    pub(in crate::runtime::causal_lm) layer_idx: usize,
    pub(in crate::runtime::causal_lm) norm_x_seq: &'a [f32],
    pub(in crate::runtime::causal_lm) seq_len: usize,
}

pub(in crate::runtime::causal_lm) struct FullAttnRowParams<'a> {
    pub(in crate::runtime::causal_lm) q_heads: usize,
    pub(in crate::runtime::causal_lm) kv_heads: usize,
    pub(in crate::runtime::causal_lm) head_dim: usize,
    pub(in crate::runtime::causal_lm) scale: f32,
    pub(in crate::runtime::causal_lm) attn_softcap: Option<f32>,
    pub(in crate::runtime::causal_lm) attn_sinks: Option<&'a [f32]>,
    pub(in crate::runtime::causal_lm) start_t: usize,
    pub(in crate::runtime::causal_lm) valid_len: usize,
    pub(in crate::runtime::causal_lm) active_indices: Option<&'a [usize]>,
}

impl FrontierRuntimeState {
    fn with_mla_slot<F>(&self, req_id: u64, layer_idx: usize, f: F) -> Result<(), InferError>
    where
        F: FnOnce(&mut MlaLatentCache, Option<&mut DsaIndexerCache>) -> Result<(), InferError>,
    {
        let mut guard = lock_checked(&self.mla_caches, "mla_caches")?;
        let entry = guard.get_mut(&req_id).ok_or_else(|| {
            InferError::InvalidRequest("missing MLA per-request cache".to_owned())
        })?;
        let slot = entry
            .layers
            .get_mut(layer_idx)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                InferError::InvalidRequest(format!("missing MLA layer {layer_idx} cache"))
            })?;
        f(&mut slot.0, slot.1.as_mut())
    }

    fn with_mamba2_slot<F>(&self, req_id: u64, layer_idx: usize, f: F) -> Result<(), InferError>
    where
        F: FnOnce(&mut Mamba2LayerState, &mut Mamba2Scratch) -> Result<(), InferError>,
    {
        let mut guard = lock_checked(&self.mamba2_states, "mamba2_states")?;
        let entry = guard.get_mut(&req_id).ok_or_else(|| {
            InferError::InvalidRequest("missing Mamba-2 per-request state".to_owned())
        })?;
        let slot = entry
            .layer_to_slot
            .get(layer_idx)
            .copied()
            .flatten()
            .ok_or_else(|| {
                InferError::InvalidRequest(format!("missing Mamba-2 layer {layer_idx} state"))
            })?;
        let state = entry.states.get_mut(slot).ok_or_else(|| {
            InferError::InvalidRequest("Mamba-2 state slot out of bounds".to_owned())
        })?;
        f(state, &mut entry.scratch)
    }

    pub(in crate::runtime::causal_lm) fn forward_mla_decode(
        &self,
        device: &HalDevice,
        req_id: u64,
        layer_idx: usize,
        mla: &MlaLayer,
        norm_x: &[f32],
        o_buf: &mut [f32],
    ) -> Result<(), InferError> {
        self.with_mla_slot(req_id, layer_idx, |cache, idx_cache| {
            let out = mla.forward_decode_step(device, norm_x, cache, idx_cache)?;
            if out.len() != o_buf.len() {
                return Err(InferError::InvalidRequest(
                    "MLA decode output length mismatch".to_owned(),
                ));
            }
            o_buf.copy_from_slice(&out);
            Ok(())
        })
    }

    pub(in crate::runtime::causal_lm) fn forward_mla_prefill(
        &self,
        device: &HalDevice,
        mla: &MlaLayer,
        inp: FrontierPrefillInput<'_>,
        o_buf: &mut [f32],
    ) -> Result<(), InferError> {
        self.with_mla_slot(inp.req_id, inp.layer_idx, |cache, idx_cache| {
            let out =
                mla.forward_prefill(device, inp.norm_x_seq, inp.seq_len, cache, idx_cache)?;
            if out.len() > o_buf.len() {
                return Err(InferError::InvalidRequest(
                    "MLA prefill output length mismatch".to_owned(),
                ));
            }
            o_buf[..out.len()].copy_from_slice(&out);
            Ok(())
        })
    }

    pub(in crate::runtime::causal_lm) fn forward_mamba2_decode(
        &self,
        device: &HalDevice,
        req_id: u64,
        layer_idx: usize,
        mamba: &Mamba2Layer,
        norm_x: &[f32],
        o_buf: &mut [f32],
    ) -> Result<(), InferError> {
        self.with_mamba2_slot(req_id, layer_idx, |state, scratch| {
            mamba.forward_decode(device, norm_x, state, scratch, o_buf)
        })
    }

    pub(in crate::runtime::causal_lm) fn forward_mamba2_prefill(
        &self,
        device: &HalDevice,
        mamba: &Mamba2Layer,
        inp: FrontierPrefillInput<'_>,
        o_buf: &mut [f32],
    ) -> Result<(), InferError> {
        self.with_mamba2_slot(inp.req_id, inp.layer_idx, |state, scratch| {
            mamba.forward_prefill(device, inp.norm_x_seq, inp.seq_len, state, scratch, o_buf)
        })
    }

    pub(in crate::runtime::causal_lm) fn qsa_append_and_select(
        &self,
        device: &HalDevice,
        args: QsaSelectArgs<'_>,
    ) -> Result<Vec<usize>, InferError> {
        let QsaSelectArgs {
            req_id,
            layer_idx,
            indexer,
            norm_x,
            kv_seq_len,
            start_t,
            eps,
        } = args;
        let mut guard = lock_checked(&self.qsa_states, "qsa_states")?;
        let states = guard.get_mut(&req_id).ok_or_else(|| {
            InferError::InvalidRequest("missing QSA per-request state".to_owned())
        })?;
        let qsa_state = states
            .get_mut(layer_idx)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                InferError::InvalidRequest(format!("missing QSA layer {layer_idx} state"))
            })?;
        indexer.append_key(qsa_state, device, norm_x, eps)?;
        let effective_len = kv_seq_len.min(qsa_state.seq_len());
        let mut active = indexer.select_active_tokens(qsa_state, device, norm_x, effective_len, eps)?;
        if start_t > 0 {
            active.retain(|&pos| pos >= start_t && pos < kv_seq_len);
            if active.is_empty() && kv_seq_len > start_t {
                active.push(kv_seq_len - 1);
            }
        }
        Ok(active)
    }

    pub(in crate::runtime::causal_lm) fn apply_engram_step(
        &self,
        device: &HalDevice,
        req_id: u64,
        layer_idx: usize,
        token_id: Option<u32>,
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let Some(Some(engram)) = self.engram_layers.get(layer_idx) else {
            return Ok(());
        };
        let mut guard = lock_checked(&self.engram_states, "engram_states")?;
        let states = guard.get_mut(&req_id).ok_or_else(|| {
            InferError::InvalidRequest("missing Engram per-request state".to_owned())
        })?;
        let st = states
            .get_mut(layer_idx)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                InferError::InvalidRequest(format!("missing Engram layer {layer_idx} state"))
            })?;
        let tok = token_id.unwrap_or_else(|| engram.config().pad_token_id);
        engram.forward_step(device, tok, st, hidden)
    }

    pub(in crate::runtime::causal_lm) fn propose_dspark_draft(
        &self,
        device: &HalDevice,
        req_id: u64,
        context_hidden: &[f32],
        budget: usize,
    ) -> Result<Option<Vec<u32>>, InferError> {
        let Some(drafter) = &self.dspark_drafter else {
            return Ok(None);
        };
        if budget == 0 {
            return Ok(None);
        }
        let mut guard = lock_checked(&self.dspark_states, "dspark_states")?;
        let st = guard.get_mut(&req_id).ok_or_else(|| {
            InferError::InvalidRequest("missing DSpark per-request state".to_owned())
        })?;
        let block = drafter.draft_block(device, context_hidden, st)?;
        let mut ids = block.token_ids();
        ids.truncate(budget);
        Ok((!ids.is_empty()).then_some(ids))
    }

    pub(in crate::runtime::causal_lm) fn commit_dspark_accepted(&self, req_id: u64, tokens: &[u32]) {
        if self.dspark_drafter.is_none() {
            return;
        }
        let mut guard = lock_unpoison(&self.dspark_states);
        if let Some(st) = guard.get_mut(&req_id) {
            st.commit_accepted(tokens);
        }
    }
}

pub(in crate::runtime::causal_lm) fn attend_full_attn_row(
    q_row: &[f32],
    layer_kv: &LayerKvCache,
    params: FullAttnRowParams<'_>,
    out_row: &mut [f32],
) {
    let head_dim = params.head_dim;
    let heads_per_kv = (params.q_heads / params.kv_heads.max(1)).max(1);
    let n_attend = params
        .active_indices
        .map_or_else(|| params.valid_len.saturating_sub(params.start_t), <[usize]>::len);
    if n_attend == 0 {
        out_row.fill(0.0);
        return;
    }

    out_row
        .par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(head, out_slice)| {
            out_slice.fill(0.0);
            let kv_h = head / heads_per_kv;
            let q_slice = &q_row[head * head_dim..(head + 1) * head_dim];
            let k_off = kv_h * head_dim;
            let mut scores = vec![0.0f32; n_attend];
            let mut max_s = f32::NEG_INFINITY;
            for (i, slot) in scores.iter_mut().enumerate() {
                let t = params.active_indices.map_or(params.start_t + i, |idx| idx[i]);
                let k_slice = &layer_kv.key_at(t)[k_off..k_off + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_slice[d] * k_slice[d];
                }
                let mut val = dot * params.scale;
                if let Some(cap) = params.attn_softcap {
                    val = cap * (val / cap).tanh();
                }
                *slot = val;
                if val > max_s {
                    max_s = val;
                }
            }
            if let Some(sinks) = params.attn_sinks {
                let sink_logit = sinks.get(head).copied().unwrap_or(sinks[0]);
                attn_softmax_with_sink(&mut scores, sink_logit);
            } else {
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for sc in &mut scores {
                    *sc *= inv_sum;
                }
            }
            for (i, &p) in scores.iter().enumerate() {
                let t = params.active_indices.map_or(params.start_t + i, |idx| idx[i]);
                let v_slice = &layer_kv.val_at(t)[k_off..k_off + head_dim];
                for d in 0..head_dim {
                    out_slice[d] += p * v_slice[d];
                }
            }
        });
}

pub(in crate::runtime::causal_lm) fn collapse_mhc_streams(
    n_streams: usize,
    hidden_size: usize,
    streams: &[f32],
    out: &mut [f32],
) {
    if n_streams == 0 || out.len() != hidden_size || streams.len() < n_streams * hidden_size {
        return;
    }
    out.fill(0.0);
    for s in 0..n_streams {
        let src = &streams[s * hidden_size..(s + 1) * hidden_size];
        for (dst, &val) in out.iter_mut().zip(src.iter()) {
            *dst += val;
        }
    }
    let inv = 1.0 / (n_streams as f32);
    for dst in out.iter_mut() {
        *dst *= inv;
    }
}
