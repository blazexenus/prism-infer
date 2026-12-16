//! Batched GEMM prefill, KV/GDN state allocation, and RAII volatile-zero request state guard.

use prism_hal::HalDevice;
use rayon::prelude::*;

use crate::error::InferError;
use crate::scheduler::kv_pool::{GdnLayerState, LayerKvCache, SequenceKvState};
use crate::scheduler::{ChunkedPrefillConfig, ChunkedPrefillController};

use super::CausalLmModel;
use super::frontier_wiring::{
    attend_full_attn_row, FrontierPrefillInput, FullAttnRowParams, QsaSelectArgs,
};
use super::ops::{
    apply_layer_rope_if_enabled, apply_mlp_act_mul_clamped, apply_mlp_act_mul_gpt_oss,
    compute_irope_temperature_scale, is_geglu_act, safe_sigmoid, split_q_and_gate,
};
use super::types::{DecodeScratch, LayerAttention, MlpBlock, RopeLayerSpec};

/// RAII guard guaranteeing per-request `kv`, `gdn_states`, frontier, and `scratch` buffers are
/// volatile-zeroed on `Drop` whenever `no_disk_cache == true` (including `?` errors and `Cancelled`).
pub(super) struct RequestStateGuard<'a> {
    model: &'a CausalLmModel,
    pub(super) kv: SequenceKvState,
    pub(super) gdn_states: Vec<GdnLayerState>,
    pub(super) scratch: DecodeScratch,
    pub(super) frontier_req_id: u64,
}

impl<'a> RequestStateGuard<'a> {
    pub(super) fn allocate(model: &'a CausalLmModel, max_seq: usize, no_disk_cache: bool) -> Self {
        let frontier_req_id = model
            .frontier
            .allocate_request(&model.layers, max_seq, no_disk_cache);
        let mut scratch = DecodeScratch::allocate(&model.arch, &model.layers);
        scratch.frontier_req_id = frontier_req_id;
        Self {
            model,
            kv: model.allocate_kv_state(max_seq, no_disk_cache),
            gdn_states: model.allocate_gdn_states(no_disk_cache),
            scratch,
            frontier_req_id,
        }
    }
}

impl Drop for RequestStateGuard<'_> {
    fn drop(&mut self) {
        self.model.frontier.release_request(
            self.frontier_req_id,
            &self.model.device,
            self.kv.no_disk_cache,
        );
        self.model
            .release_request_state(&mut self.kv, &mut self.gdn_states, &mut self.scratch);
    }
}

impl CausalLmModel {
    pub(super) fn build_prefill_controller(&self) -> ChunkedPrefillController {
        let ms_per_tok = (self.prefill_us_per_tok / 1_000.0).clamp(0.01, 50.0);
        let cfg = ChunkedPrefillConfig::new(512, 20.0, ms_per_tok);
        ChunkedPrefillController::new(cfg).unwrap_or_else(|_| {
            ChunkedPrefillController::new(ChunkedPrefillConfig::new(512, 20.0, 0.25))
                .unwrap_or_else(|_| unreachable!())
        })
    }

    pub(super) fn forward_last_hidden(&self, token_ids: &[u32]) -> Result<Vec<f32>, InferError> {
        let h = self.arch.hidden_size;
        let max_seq = token_ids.len() + 2;
        let mut state = RequestStateGuard::allocate(self, max_seq, true);

        let mut last_norm = vec![0.0f32; h];
        if self.can_use_batch_prefill(token_ids.len(), false, token_ids.len()) {
            let mut ctrl = self.build_prefill_controller();
            let mut offset = 0usize;
            while offset < token_ids.len() {
                let pending = token_ids.len() - offset;
                let step = ctrl.plan_chunk(0, pending).chunk_tokens.max(1).min(pending);
                let end = offset + step;
                let is_last = end == token_ids.len();
                self.forward_prefill_batch_hidden(
                    &self.device,
                    &token_ids[offset..end],
                    offset,
                    &mut state.kv,
                    state.frontier_req_id,
                    is_last.then_some(&mut last_norm),
                )?;
                offset = end;
            }
        } else {
            for (idx, &tok) in token_ids.iter().enumerate() {
                let is_last = idx + 1 == token_ids.len();
                self.forward_token_internal(
                    tok,
                    idx,
                    &mut state.kv,
                    &mut state.gdn_states,
                    &mut state.scratch,
                    is_last,
                )?;
            }
            last_norm.copy_from_slice(&state.scratch.norm_x);
        }

        Ok(last_norm)
    }

    pub(super) fn can_use_batch_prefill(
        &self,
        seq_len: usize,
        has_media: bool,
        total_len: usize,
    ) -> bool {
        let has_recurrent = self.gdn_layer_count > 0;
        let min_swa = self.min_sliding_window();
        seq_len >= self.gemm_crossover.min(4)
            && !has_media
            && !has_recurrent
            && !self.arch.is_moe()
            && !self.arch.enable_moe_block
            && !self.arch.is_gemma4
            && self.gemma4_ple.is_none()
            && self.qwen4.is_none()
            && self.arch.num_kv_shared_layers == 0
            && !self.frontier.has_mhc()
            && !self.frontier.has_engram()
            && min_swa.is_none_or(|w| total_len <= w)
    }

    pub(super) fn min_sliding_window(&self) -> Option<usize> {
        self.arch.sliding_window.filter(|&w| {
            w > 0
                && (0..self.arch.num_hidden_layers)
                    .any(|idx| self.arch.is_sliding_attention_layer(idx))
        })
    }

    pub(super) fn allocate_kv_state(&self, max_seq: usize, no_disk_cache: bool) -> SequenceKvState {
        let layers = self
            .layers
            .iter()
            .map(|l| match &l.attn {
                LayerAttention::FullAttn(a) => {
                    if a.kv_source_layer.is_some() {
                        LayerKvCache::new(0, 0)
                    } else {
                        let kv_dim = a.num_kv_heads * a.head_dim;
                        match a.sliding_window {
                            Some(w) if w > 0 => LayerKvCache::new_sliding_window(max_seq, kv_dim, w),
                            _ => LayerKvCache::new(max_seq, kv_dim),
                        }
                    }
                }
                LayerAttention::LinearGdn(_)
                | LayerAttention::Mla(_)
                | LayerAttention::Mamba2(_) => LayerKvCache::new(0, 0),
            })
            .collect();
        SequenceKvState {
            layers,
            no_disk_cache,
        }
    }

    pub(super) fn allocate_gdn_states(&self, no_disk_cache: bool) -> Vec<GdnLayerState> {
        let mut states = Vec::with_capacity(self.gdn_layer_count);
        for l in &self.layers {
            if let LayerAttention::LinearGdn(g) = &l.attn {
                let mut st = GdnLayerState::new(
                    g.dims.conv_dim(),
                    g.dims.conv_kernel,
                    g.dims.num_v_heads,
                    g.dims.k_head_dim,
                    g.dims.v_head_dim,
                );
                if no_disk_cache {
                    st.reset_fast();
                }
                states.push(st);
            }
        }
        states
    }

    pub(super) fn release_request_state(
        &self,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
    ) {
        kv.release(&self.device);
        for st in gdn_states {
            if kv.no_disk_cache {
                st.secure_clear(&self.device);
            } else {
                st.reset_fast();
            }
        }
        if kv.no_disk_cache {
            scratch.secure_zero(&self.device);
        }
    }

    /// Batched GEMM prefill over `chunk_tokens` starting at `start_pos`.
    /// Reads weights once per chunk instead of once per token (5-15x faster TTFT).
    pub(super) fn forward_prefill_batch(
        &self,
        device: &HalDevice,
        chunk_tokens: &[u32],
        start_pos: usize,
        kv: &mut SequenceKvState,
        req_id: u64,
        logits_out: Option<&mut [f32]>,
    ) -> Result<(), InferError> {
        let mut last_norm = vec![0.0f32; self.arch.hidden_size];
        self.forward_prefill_batch_hidden(
            device,
            chunk_tokens,
            start_pos,
            kv,
            req_id,
            logits_out.is_some().then_some(&mut last_norm),
        )?;
        if let Some(out) = logits_out {
            self.project_vocab_logits(&last_norm, out)?;
        }
        Ok(())
    }

    fn forward_prefill_batch_hidden(
        &self,
        device: &HalDevice,
        chunk_tokens: &[u32],
        start_pos: usize,
        kv: &mut SequenceKvState,
        req_id: u64,
        last_norm_out: Option<&mut [f32]>,
    ) -> Result<(), InferError> {
        let seq = chunk_tokens.len();
        let h = self.arch.hidden_size;
        let q_heads = self.arch.num_attention_heads;
        let kv_heads = self.arch.num_key_value_heads;
        let is_geglu = is_geglu_act(&self.arch.hidden_act);
        let attn_softcap = self.arch.attn_logit_softcapping.filter(|&c| c > 0.0);

        let max_head_dim = self
            .layers
            .iter()
            .filter_map(|l| match &l.attn {
                LayerAttention::FullAttn(a) => Some(a.head_dim),
                _ => None,
            })
            .max()
            .unwrap_or(self.arch.head_dim)
            .max(1);
        let max_q_dim = q_heads * max_head_dim;
        let max_q_raw_dim = if self.arch.attn_output_gate {
            max_q_dim * 2
        } else {
            max_q_dim
        };
        let max_kv_dim = kv_heads * max_head_dim;

        let mut x = vec![0.0f32; seq * h];
        let emb_scale = self.arch.embed_scale();
        let apply_emb_scale = (emb_scale - 1.0).abs() > 1e-6;
        for (s, &tok) in chunk_tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.arch.vocab_size.saturating_sub(1));
            let dst = &mut x[s * h..(s + 1) * h];
            dst.copy_from_slice(&self.embed_tokens[tid * h..(tid + 1) * h]);
            if apply_emb_scale {
                for v in dst {
                    *v *= emb_scale;
                }
            }
        }

        let mut norm_x = vec![0.0f32; seq * h];
        let mut q_raw = vec![0.0f32; seq * max_q_raw_dim];
        let mut q = vec![0.0f32; seq * max_q_dim];
        let mut attn_gate = vec![0.0f32; seq * max_q_dim];
        let mut k = vec![0.0f32; seq * max_kv_dim];
        let mut v = vec![0.0f32; seq * max_kv_dim];
        let mut attn_out = vec![0.0f32; seq * max_q_dim];
        let mut o_buf = vec![0.0f32; seq * h];
        let mut head_tmp = vec![0.0f32; max_head_dim];
        let inter = self.arch.intermediate_size;
        let mut gate = vec![0.0f32; seq * inter];
        let mut up = vec![0.0f32; seq * inter];
        let mut act = vec![0.0f32; seq * inter];
        let mut down = vec![0.0f32; seq * h];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            for s in 0..seq {
                device.rmsnorm_f32(
                    &x[s * h..(s + 1) * h],
                    &layer.input_norm,
                    self.arch.rms_norm_eps,
                    &mut norm_x[s * h..(s + 1) * h],
                )?;
            }

            match &layer.attn {
                LayerAttention::FullAttn(attn) => {
                    let head_dim = attn.head_dim;
                    let q_dim = q_heads * head_dim;
                    let kv_dim = kv_heads * head_dim;
                    let scale = if self.arch.is_gemma4 {
                        1.0
                    } else {
                        1.0 / (head_dim as f32).sqrt()
                    };

                    if attn.attn_output_gate {
                        let q_out = q_dim * 2;
                        attn.q_proj.forward_batch_with_crossover(
                            device,
                            seq,
                            self.gemm_crossover,
                            &norm_x,
                            &mut q_raw[..seq * q_out],
                        )?;
                        for s in 0..seq {
                            split_q_and_gate(
                                &q_raw[s * q_out..(s + 1) * q_out],
                                q_heads,
                                head_dim,
                                &mut q[s * q_dim..(s + 1) * q_dim],
                                &mut attn_gate[s * q_dim..(s + 1) * q_dim],
                            );
                        }
                    } else {
                        attn.q_proj.forward_batch_with_crossover(
                            device,
                            seq,
                            self.gemm_crossover,
                            &norm_x,
                            &mut q[..seq * q_dim],
                        )?;
                    }
                    let k_proj = attn.k_proj.as_ref().ok_or_else(|| {
                        InferError::InvalidRequest(
                            "batched prefill does not support KV-shared layers".to_owned(),
                        )
                    })?;
                    k_proj.forward_batch_with_crossover(
                        device,
                        seq,
                        self.gemm_crossover,
                        &norm_x,
                        &mut k[..seq * kv_dim],
                    )?;
                    if let Some(vp) = &attn.v_proj {
                        vp.forward_batch_with_crossover(
                            device,
                            seq,
                            self.gemm_crossover,
                            &norm_x,
                            &mut v[..seq * kv_dim],
                        )?;
                    } else {
                        v[..seq * kv_dim].copy_from_slice(&k[..seq * kv_dim]);
                    }

                    let use_irope_scale = self.arch.attn_temperature_tuning
                        && (attn.is_nope || self.arch.no_rope_layers.is_empty());
                    for s in 0..seq {
                        let pos = start_pos + s;
                        let q_row = &mut q[s * q_dim..(s + 1) * q_dim];
                        let k_row = &mut k[s * kv_dim..(s + 1) * kv_dim];
                        let v_row = &v[s * kv_dim..(s + 1) * kv_dim];

                        if let Some(qn) = &attn.q_norm {
                            super::decode::apply_qk_norm_inplace(
                                device,
                                q_row,
                                qn,
                                q_heads,
                                head_dim,
                                self.arch.rms_norm_eps,
                                &mut head_tmp[..head_dim],
                            )?;
                        }
                        if let Some(kn) = &attn.k_norm {
                            super::decode::apply_qk_norm_inplace(
                                device,
                                k_row,
                                kn,
                                kv_heads,
                                head_dim,
                                self.arch.rms_norm_eps,
                                &mut head_tmp[..head_dim],
                            )?;
                        }

                        let rope_spec = RopeLayerSpec {
                            head_dim,
                            rotary_dim: attn.rotary_dim,
                            theta: attn.rope_theta,
                            scale: attn.rope_scale,
                            is_sliding: attn.is_sliding,
                        };
                        apply_layer_rope_if_enabled(
                            device,
                            &self.arch,
                            q_heads,
                            pos,
                            rope_spec,
                            attn.is_nope,
                            q_row,
                        )?;
                        apply_layer_rope_if_enabled(
                            device,
                            &self.arch,
                            kv_heads,
                            pos,
                            rope_spec,
                            attn.is_nope,
                            k_row,
                        )?;
                        if use_irope_scale {
                            let temp_scale = compute_irope_temperature_scale(
                                pos,
                                self.arch.attn_scale_floor,
                                self.arch.attn_scale,
                            );
                            if (temp_scale - 1.0).abs() > 1e-6 {
                                for qv in q_row.iter_mut() {
                                    *qv *= temp_scale;
                                }
                            }
                        }
                        kv.layers[layer_idx].append(k_row, v_row)?;
                    }

                    let layer_kv = &kv.layers[layer_idx];
                    let swa_window = attn.sliding_window;
                    if let Some(indexer) = attn.qsa_indexer.as_deref() {
                        for s in 0..seq {
                            let valid_len = start_pos + s + 1;
                            let start_t = swa_window.map_or(0, |w| valid_len.saturating_sub(w));
                            let active = self.frontier.qsa_append_and_select(
                                device,
                                QsaSelectArgs {
                                    req_id,
                                    layer_idx,
                                    indexer,
                                    norm_x: &norm_x[s * h..(s + 1) * h],
                                    kv_seq_len: valid_len,
                                    start_t,
                                    eps: self.arch.rms_norm_eps,
                                },
                            )?;
                            attend_full_attn_row(
                                &q[s * q_dim..(s + 1) * q_dim],
                                layer_kv,
                                FullAttnRowParams {
                                    q_heads,
                                    kv_heads,
                                    head_dim,
                                    scale,
                                    attn_softcap,
                                    attn_sinks: attn.attn_sinks.as_deref(),
                                    start_t,
                                    valid_len,
                                    active_indices: Some(&active),
                                },
                                &mut attn_out[s * q_dim..(s + 1) * q_dim],
                            );
                        }
                    } else {
                        attn_out[..seq * q_dim]
                            .par_chunks_mut(q_dim)
                            .enumerate()
                            .for_each(|(s, out_row)| {
                                let valid_len = start_pos + s + 1;
                                let start_t = swa_window.map_or(0, |w| valid_len.saturating_sub(w));
                                attend_full_attn_row(
                                    &q[s * q_dim..(s + 1) * q_dim],
                                    layer_kv,
                                    FullAttnRowParams {
                                        q_heads,
                                        kv_heads,
                                        head_dim,
                                        scale,
                                        attn_softcap,
                                        attn_sinks: attn.attn_sinks.as_deref(),
                                        start_t,
                                        valid_len,
                                        active_indices: None,
                                    },
                                    out_row,
                                );
                            });
                    }

                    if attn.attn_output_gate {
                        for (o, &g) in attn_out[..seq * q_dim]
                            .iter_mut()
                            .zip(attn_gate[..seq * q_dim].iter())
                        {
                            *o *= safe_sigmoid(g);
                        }
                    }

                    attn.o_proj.forward_batch_with_crossover(
                        device,
                        seq,
                        self.gemm_crossover,
                        &attn_out[..seq * q_dim],
                        &mut o_buf,
                    )?;
                }
                LayerAttention::Mla(mla) => {
                    self.frontier.forward_mla_prefill(
                        device,
                        mla,
                        FrontierPrefillInput {
                            req_id,
                            layer_idx,
                            norm_x_seq: &norm_x,
                            seq_len: seq,
                        },
                        &mut o_buf,
                    )?;
                }
                LayerAttention::Mamba2(mamba) => {
                    self.frontier.forward_mamba2_prefill(
                        device,
                        mamba,
                        FrontierPrefillInput {
                            req_id,
                            layer_idx,
                            norm_x_seq: &norm_x,
                            seq_len: seq,
                        },
                        &mut o_buf,
                    )?;
                }
                LayerAttention::LinearGdn(_) => {
                    return Err(InferError::InvalidRequest(
                        "batched prefill does not support GDN layers".to_owned(),
                    ));
                }
            }
            if let Some(apn) = &layer.attn_post_norm {
                for s in 0..seq {
                    device.rmsnorm_f32(
                        &o_buf[s * h..(s + 1) * h],
                        apn,
                        self.arch.rms_norm_eps,
                        &mut norm_x[s * h..(s + 1) * h],
                    )?;
                }
                for i in 0..seq * h {
                    x[i] += norm_x[i];
                }
            } else {
                for i in 0..seq * h {
                    x[i] += o_buf[i];
                }
            }

            if !layer.skip_mlp {
                for s in 0..seq {
                    device.rmsnorm_f32(
                        &x[s * h..(s + 1) * h],
                        &layer.post_attn_norm,
                        self.arch.rms_norm_eps,
                        &mut norm_x[s * h..(s + 1) * h],
                    )?;
                }

                if let MlpBlock::Dense(dense) = &layer.mlp {
                    let d_inter = dense.gate_proj.out_dim();
                    dense.gate_proj.forward_batch_with_crossover(
                        device,
                        seq,
                        self.gemm_crossover,
                        &norm_x,
                        &mut gate[..seq * d_inter],
                    )?;
                    dense.up_proj.forward_batch_with_crossover(
                        device,
                        seq,
                        self.gemm_crossover,
                        &norm_x,
                        &mut up[..seq * d_inter],
                    )?;
                    if self.arch.is_gpt_oss {
                        apply_mlp_act_mul_gpt_oss(
                            self.arch.swiglu_limit.unwrap_or(7.0),
                            &gate[..seq * d_inter],
                            &up[..seq * d_inter],
                            &mut act[..seq * d_inter],
                        );
                    } else {
                        apply_mlp_act_mul_clamped(
                            device,
                            is_geglu,
                            self.arch.swiglu_limit,
                            &gate[..seq * d_inter],
                            &up[..seq * d_inter],
                            &mut act[..seq * d_inter],
                        )?;
                    }
                    dense.down_proj.forward_batch_with_crossover(
                        device,
                        seq,
                        self.gemm_crossover,
                        &act[..seq * d_inter],
                        &mut down,
                    )?;
                    if let Some(mpn) = &layer.mlp_post_norm {
                        for s in 0..seq {
                            device.rmsnorm_f32(
                                &down[s * h..(s + 1) * h],
                                mpn,
                                self.arch.rms_norm_eps,
                                &mut norm_x[s * h..(s + 1) * h],
                            )?;
                        }
                        for i in 0..seq * h {
                            x[i] += norm_x[i];
                        }
                    } else {
                        for i in 0..seq * h {
                            x[i] += down[i];
                        }
                    }
                }
            }

            if (layer.layer_scalar - 1.0).abs() > 1e-6 {
                for v in &mut x {
                    *v *= layer.layer_scalar;
                }
            }
        }

        if let Some(last_norm) = last_norm_out {
            let last_x = &x[(seq - 1) * h..seq * h];
            device.rmsnorm_f32(last_x, &self.final_norm, self.arch.rms_norm_eps, last_norm)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, QuantizationMode};

    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::CausalLmModel;

    fn write_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut data_buf = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, shape, values) in tensors {
            let start = data_buf.len();
            for &v in values {
                data_buf.extend_from_slice(&v.to_le_bytes());
            }
            let end = data_buf.len();
            let mut meta = serde_json::Map::new();
            meta.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            meta.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| d.into()).collect()),
            );
            meta.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(meta));
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data_buf);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn batched_prefill_matches_single_token_with_gemma_embed_scale_and_skips_gemma4()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "gemma3_text",
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let zeros_16 = vec![0.0f32; 16];
        let dual_norm_a: Vec<f32> = (0..16).map(|i| (i as f32) * 0.03).collect();
        let dual_norm_b: Vec<f32> = (0..16).map(|i| -0.05 + (i as f32) * 0.02).collect();
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], embed),
                ("model.norm.weight", vec![16], zeros_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], zeros_16),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], dual_norm_a.clone()),
                ("model.layers.0.pre_feedforward_layernorm.weight", vec![16], dual_norm_b.clone()),
                ("model.layers.0.post_feedforward_layernorm.weight", vec![16], dual_norm_a),
                ("model.layers.0.layer_scalar", vec![1], vec![0.85f32]),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ],
        )?;

        let dev = Arc::new(HalDevice::initialize(AccelBackend::Cpu, None)?);
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let mut model = CausalLmModel::load_with_quant(
            &dev,
            "gemma3-prefill-test".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::Float,
        )?;
        assert!(model.can_use_batch_prefill(5, false, 5));

        let tokens = [0u32, 1, 2, 3, 4];
        let batched = model.forward_last_hidden(&tokens)?;

        let mut kv = model.allocate_kv_state(tokens.len() + 2, true);
        let mut gdn = model.allocate_gdn_states(true);
        let mut scratch = super::DecodeScratch::allocate(&model.arch, &model.layers);
        for (idx, &t) in tokens.iter().enumerate() {
            model.forward_token_internal(t, idx, &mut kv, &mut gdn, &mut scratch, idx + 1 == tokens.len())?;
        }
        for (a, b) in batched.iter().zip(scratch.norm_x.iter()) {
            assert!((a - b).abs() < 1e-4, "batch {a} vs single {b}");
        }

        model.arch.is_gemma4 = true;
        assert!(!model.can_use_batch_prefill(5, false, 5));
        Ok(())
    }
}
