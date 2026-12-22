//! L4 ModernBERT Bidirectional Encoder (RoPE + alternating Local SWA / Global Attention + GeGLU).

#[cfg(test)]
mod tests;

use prism_hal::{
    EncoderArchKind, EncoderGraphConfig, EncoderLayerRef, GpuEncoderGraph, HalDevice,
};
use prism_protocol::QuantizationMode;
use rayon::prelude::*;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{load_linear, read_ln_param};

const DEFAULT_LOCAL_ATTENTION: usize = 128;
const DEFAULT_LOCAL_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_GLOBAL_ROPE_THETA: f32 = 160_000.0;

pub(super) struct LayerNormParam {
    pub(super) weight: Vec<f32>,
    pub(super) bias: Option<Vec<f32>>,
}

struct ModernBertLayer {
    attn_norm: Option<LayerNormParam>,
    wqkv: LinearLayer,
    wo: LinearLayer,
    mlp_norm: LayerNormParam,
    mlp_wi: LinearLayer,
    mlp_wo: LinearLayer,
    is_global: bool,
    rope_theta: f32,
}

pub(super) struct ModernBertGpuLoaded {
    pub(super) graph: GpuEncoderGraph,
    pub(super) head_dense: Option<LinearLayer>,
    pub(super) head_norm: Option<LayerNormParam>,
    pub(super) classifier: Option<LinearLayer>,
}

pub(super) struct ModernBertEngine {
    vocab_size: usize,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    local_attention: usize,
    rms_norm_eps: f32,
    tok_embeddings: Vec<f32>,
    emb_norm: LayerNormParam,
    layers: Vec<ModernBertLayer>,
    final_norm: LayerNormParam,
    head_dense: Option<LinearLayer>,
    head_norm: Option<LayerNormParam>,
}

pub(super) fn is_modernbert_checkpoint(arch: &ModelArchConfig, store: &SafeTensorsStore) -> bool {
    arch.is_modernbert
        || arch.model_type.eq_ignore_ascii_case("modernbert")
        || store.contains("model.embeddings.tok_embeddings.weight")
        || store.contains("embeddings.tok_embeddings.weight")
}

impl ModernBertEngine {
    pub(super) fn load(
        device: &HalDevice,
        store: &SafeTensorsStore,
        arch: &ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<(Self, Option<LinearLayer>), InferError> {
        let prefix = if store.contains("model.embeddings.tok_embeddings.weight") {
            "model."
        } else {
            ""
        };
        let h = arch.hidden_size;
        let num_heads = arch.num_attention_heads;
        let num_kv_heads = arch.num_key_value_heads.max(1);
        let head_dim = if arch.head_dim > 0 {
            arch.head_dim
        } else {
            h.checked_div(num_heads).unwrap_or(0)
        };
        if h == 0
            || num_heads == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(InferError::InvalidArtifact(format!(
                "invalid ModernBERT dimensions: hidden_size={h}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
            )));
        }

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let expected_qkv_out = q_dim + 2 * kv_dim;

        let (tok_shape, tok_embeddings) =
            store.read_f32(&format!("{prefix}embeddings.tok_embeddings.weight"))?;
        if tok_shape.len() != 2 || tok_shape[0] == 0 || tok_shape[1] != h {
            return Err(InferError::InvalidArtifact(format!(
                "expected 2D [vocab, {h}] for tok_embeddings, got {tok_shape:?}"
            )));
        }
        let vocab_size = tok_shape[0];
        let emb_norm = read_optional_ln_bias(store, &format!("{prefix}embeddings.norm"), h)?;

        let local_attention = arch.local_attention.unwrap_or(DEFAULT_LOCAL_ATTENTION).max(1);
        let global_every = arch.global_attn_every_n_layers;
        let local_theta = arch
            .local_rope_theta
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_LOCAL_ROPE_THETA);
        let global_theta = arch
            .global_rope_theta
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_GLOBAL_ROPE_THETA);

        let mut layers = Vec::with_capacity(arch.num_hidden_layers);
        for idx in 0..arch.num_hidden_layers {
            let lp = format!("{prefix}layers.{idx}");
            let attn_norm = if has_ln_weight(store, &format!("{lp}.attn_norm")) {
                Some(read_optional_ln_bias(store, &format!("{lp}.attn_norm"), h)?)
            } else if idx == 0 {
                None
            } else {
                return Err(InferError::InvalidArtifact(format!(
                    "missing {lp}.attn_norm.weight in ModernBERT checkpoint"
                )));
            };

            let wqkv = load_linear(store, device, &format!("{lp}.attn.Wqkv"), quant)?;
            if wqkv.in_dim() != h || wqkv.out_dim() != expected_qkv_out {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.attn.Wqkv shape [{}, {}], expected [{expected_qkv_out}, {h}]",
                    wqkv.out_dim(),
                    wqkv.in_dim()
                )));
            }
            let wo = load_linear(store, device, &format!("{lp}.attn.Wo"), quant)?;
            if wo.in_dim() != q_dim || wo.out_dim() != h {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.attn.Wo shape [{}, {}], expected [{h}, {q_dim}]",
                    wo.out_dim(),
                    wo.in_dim()
                )));
            }

            let mlp_norm = read_optional_ln_bias(store, &format!("{lp}.mlp_norm"), h)?;
            let mlp_wi = load_linear(store, device, &format!("{lp}.mlp.Wi"), quant)?;
            if mlp_wi.in_dim() != h || mlp_wi.out_dim() < 2 || !mlp_wi.out_dim().is_multiple_of(2)
            {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.mlp.Wi shape [{}, {}]",
                    mlp_wi.out_dim(),
                    mlp_wi.in_dim()
                )));
            }
            let inter = mlp_wi.out_dim() / 2;
            let mlp_wo = load_linear(store, device, &format!("{lp}.mlp.Wo"), quant)?;
            if mlp_wo.in_dim() != inter || mlp_wo.out_dim() != h {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.mlp.Wo shape [{}, {}], expected [{h}, {inter}]",
                    mlp_wo.out_dim(),
                    mlp_wo.in_dim()
                )));
            }

            let is_global = global_every == 0 || idx.is_multiple_of(global_every);
            let rope_theta = if is_global { global_theta } else { local_theta };
            layers.push(ModernBertLayer {
                attn_norm,
                wqkv,
                wo,
                mlp_norm,
                mlp_wi,
                mlp_wo,
                is_global,
                rope_theta,
            });
        }

        let final_norm = read_optional_ln_bias(store, &format!("{prefix}final_norm"), h)?;

        let head_dense = load_optional_linear(
            store,
            device,
            &["head.dense", &format!("{prefix}head.dense")],
            QuantizationMode::Float,
        )?;
        let head_norm =
            read_first_optional_ln(store, &["head.norm", &format!("{prefix}head.norm")], h)?;
        let classifier = load_optional_linear(
            store,
            device,
            &["classifier", &format!("{prefix}classifier")],
            QuantizationMode::Float,
        )?;

        Ok((
            Self {
                vocab_size,
                hidden_size: h,
                num_heads,
                num_kv_heads,
                head_dim,
                local_attention,
                rms_norm_eps: arch.rms_norm_eps,
                tok_embeddings,
                emb_norm,
                layers,
                final_norm,
                head_dense,
                head_norm,
            },
            classifier,
        ))
    }

    #[cfg(test)]
    pub(super) fn forward_hidden(
        &self,
        device: &HalDevice,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, InferError> {
        self.forward_hidden_batch(device, &[token_ids])
    }

    pub(super) fn forward_hidden_batch(
        &self,
        device: &HalDevice,
        seq_tokens: &[&[u32]],
    ) -> Result<Vec<f32>, InferError> {
        let total_toks: usize = seq_tokens.iter().map(|s| s.len()).sum();
        if total_toks == 0 {
            return Ok(Vec::new());
        }
        let h = self.hidden_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let heads_per_kv = (self.num_heads / self.num_kv_heads).max(1);
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let half_win = self.local_attention / 2;

        let mut seq_offsets = Vec::with_capacity(seq_tokens.len());
        let mut flat_tokens = Vec::with_capacity(total_toks);
        let mut flat_local_pos = Vec::with_capacity(total_toks);
        let mut cursor = 0usize;
        for &toks in seq_tokens {
            seq_offsets.push(cursor);
            for (local_pos, &tok) in toks.iter().enumerate() {
                flat_tokens.push(tok);
                flat_local_pos.push(local_pos);
            }
            cursor += toks.len();
        }

        let mut hidden = vec![0.0f32; total_toks * h];
        let max_vid = self.vocab_size.saturating_sub(1);
        hidden
            .par_chunks_mut(h)
            .enumerate()
            .try_for_each(|(idx, dst)| -> Result<(), InferError> {
                let wid = (flat_tokens[idx] as usize).min(max_vid);
                let w_slice = &self.tok_embeddings[wid * h..(wid + 1) * h];
                device.layernorm_f32(
                    w_slice,
                    &self.emb_norm.weight,
                    self.emb_norm.bias.as_deref(),
                    self.rms_norm_eps,
                    dst,
                )?;
                Ok(())
            })?;

        let max_inter = self
            .layers
            .iter()
            .map(|l| l.mlp_wi.out_dim() / 2)
            .max()
            .unwrap_or(0);
        let mut norm_buf = vec![0.0f32; total_toks * h];
        let mut qkv_buf = vec![0.0f32; total_toks * qkv_dim];
        let mut q = vec![0.0f32; total_toks * q_dim];
        let mut k = vec![0.0f32; total_toks * kv_dim];
        let mut v = vec![0.0f32; total_toks * kv_dim];
        let mut head_ctx = vec![0.0f32; total_toks * q_dim];
        let mut ctx = vec![0.0f32; total_toks * q_dim];
        let mut attn_proj = vec![0.0f32; total_toks * h];
        let mut mlp_wi_out = vec![0.0f32; total_toks * max_inter * 2];
        let mut mlp_act = vec![0.0f32; total_toks * max_inter];
        let mut mlp_proj = vec![0.0f32; total_toks * h];

        for layer in &self.layers {
            if let Some(norm) = &layer.attn_norm {
                apply_batched_layernorm(
                    device,
                    total_toks,
                    &hidden,
                    norm,
                    self.rms_norm_eps,
                    &mut norm_buf,
                )?;
            } else {
                norm_buf.copy_from_slice(&hidden);
            }

            layer.wqkv.forward_batch(device, total_toks, &norm_buf, &mut qkv_buf)?;
            q.par_chunks_mut(q_dim)
                .zip(k.par_chunks_mut(kv_dim))
                .zip(v.par_chunks_mut(kv_dim))
                .zip(qkv_buf.par_chunks(qkv_dim))
                .enumerate()
                .try_for_each(|(g_idx, (((q_row, k_row), v_row), row))| -> Result<(), InferError> {
                    let local_pos = flat_local_pos[g_idx];
                    q_row.copy_from_slice(&row[..q_dim]);
                    k_row.copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                    v_row.copy_from_slice(&row[q_dim + kv_dim..]);
                    device.rope_f32(self.num_heads, self.head_dim, local_pos, layer.rope_theta, q_row)?;
                    device.rope_f32(self.num_kv_heads, self.head_dim, local_pos, layer.rope_theta, k_row)?;
                    Ok(())
                })?;

            {
                let mut tasks: Vec<(usize, usize, usize, &mut [f32])> =
                    Vec::with_capacity(seq_tokens.len() * self.num_heads);
                let mut rest = head_ctx.as_mut_slice();
                for (b_idx, &toks) in seq_tokens.iter().enumerate() {
                    let seq_b = toks.len();
                    let tok_off = seq_offsets[b_idx];
                    for head in 0..self.num_heads {
                        let (slice, next) = rest.split_at_mut(seq_b * self.head_dim);
                        rest = next;
                        tasks.push((tok_off, seq_b, head, slice));
                    }
                }
                tasks.into_par_iter().try_for_each(
                    |(tok_off, seq_b, head, out_head_slice)| -> Result<(), InferError> {
                        let kv_head = head / heads_per_kv;
                        let q_off = head * self.head_dim;
                        let kv_off = kv_head * self.head_dim;
                        let mut scores = vec![0.0f32; seq_b];
                        let mut probs = vec![0.0f32; seq_b];
                        for i in 0..seq_b {
                            let (j_start, j_end) = if layer.is_global {
                                (0, seq_b)
                            } else {
                                (i.saturating_sub(half_win), (i + half_win + 1).min(seq_b))
                            };
                            let win_len = j_end - j_start;
                            let q_vec = &q[(tok_off + i) * q_dim + q_off
                                ..(tok_off + i) * q_dim + q_off + self.head_dim];
                            for (idx_j, j) in (j_start..j_end).enumerate() {
                                let k_vec = &k[(tok_off + j) * kv_dim + kv_off
                                    ..(tok_off + j) * kv_dim + kv_off + self.head_dim];
                                let mut dot = 0.0f32;
                                for d in 0..self.head_dim {
                                    dot += q_vec[d] * k_vec[d];
                                }
                                scores[idx_j] = dot * scale;
                            }
                            device.softmax_f32(&scores[..win_len], &mut probs[..win_len])?;
                            let out_vec =
                                &mut out_head_slice[i * self.head_dim..(i + 1) * self.head_dim];
                            out_vec.fill(0.0);
                            for (idx_j, j) in (j_start..j_end).enumerate() {
                                let p = probs[idx_j];
                                let v_vec = &v[(tok_off + j) * kv_dim + kv_off
                                    ..(tok_off + j) * kv_dim + kv_off + self.head_dim];
                                for d in 0..self.head_dim {
                                    out_vec[d] += p * v_vec[d];
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
            }

            {
                let mut ctx_rest = ctx.as_mut_slice();
                let mut hctx_rest = head_ctx.as_slice();
                for &toks in seq_tokens {
                    let seq_b = toks.len();
                    let (ctx_b, c_next) = ctx_rest.split_at_mut(seq_b * q_dim);
                    ctx_rest = c_next;
                    let (hctx_b, h_next) = hctx_rest.split_at(seq_b * q_dim);
                    hctx_rest = h_next;
                    ctx_b.par_chunks_mut(q_dim).enumerate().for_each(|(i, dst_row)| {
                        for head in 0..self.num_heads {
                            let src = &hctx_b[(head * seq_b + i) * self.head_dim
                                ..(head * seq_b + i + 1) * self.head_dim];
                            dst_row[head * self.head_dim..(head + 1) * self.head_dim]
                                .copy_from_slice(src);
                        }
                    });
                }
            }

            layer.wo.forward_batch(device, total_toks, &ctx, &mut attn_proj)?;
            for (h_val, &a_val) in hidden.iter_mut().zip(attn_proj.iter()) {
                *h_val += a_val;
            }

            apply_batched_layernorm(
                device,
                total_toks,
                &hidden,
                &layer.mlp_norm,
                self.rms_norm_eps,
                &mut norm_buf,
            )?;

            let inter = layer.mlp_wi.out_dim() / 2;
            layer.mlp_wi.forward_batch(
                device,
                total_toks,
                &norm_buf,
                &mut mlp_wi_out[..total_toks * inter * 2],
            )?;
            mlp_act[..total_toks * inter]
                .par_chunks_mut(inter)
                .zip(mlp_wi_out[..total_toks * inter * 2].par_chunks(inter * 2))
                .try_for_each(|(act_row, row)| -> Result<(), InferError> {
                    let mut gelu_tmp = vec![0.0f32; inter];
                    device.gelu_f32(&row[..inter], &mut gelu_tmp)?;
                    for d in 0..inter {
                        act_row[d] = gelu_tmp[d] * row[inter + d];
                    }
                    Ok(())
                })?;
            layer.mlp_wo.forward_batch(
                device,
                total_toks,
                &mlp_act[..total_toks * inter],
                &mut mlp_proj,
            )?;
            for (h_val, &m_val) in hidden.iter_mut().zip(mlp_proj.iter()) {
                *h_val += m_val;
            }
        }

        apply_batched_layernorm(
            device,
            total_toks,
            &hidden,
            &self.final_norm,
            self.rms_norm_eps,
            &mut norm_buf,
        )?;
        Ok(norm_buf)
    }

    pub(super) fn pool_cls(
        &self,
        device: &HalDevice,
        cls_vec: &[f32],
        pooled: &mut [f32],
    ) -> Result<(), InferError> {
        pool_cls_batch_with_head(
            device,
            ModernBertHeadRef {
                hidden_size: self.hidden_size,
                rms_norm_eps: self.rms_norm_eps,
                head_dense: self.head_dense.as_ref(),
                head_norm: self.head_norm.as_ref(),
            },
            1,
            cls_vec,
            pooled,
        )
    }

    pub(super) fn load_gpu_graph(
        device: &HalDevice,
        store: &SafeTensorsStore,
        arch: &ModelArchConfig,
    ) -> Result<ModernBertGpuLoaded, InferError> {
        let prefix = if store.contains("model.embeddings.tok_embeddings.weight") {
            "model."
        } else {
            ""
        };
        let h = arch.hidden_size;
        let num_heads = arch.num_attention_heads;
        let num_kv_heads = arch.num_key_value_heads.max(1);
        let head_dim = if arch.head_dim > 0 {
            arch.head_dim
        } else {
            h.checked_div(num_heads).unwrap_or(0)
        };
        if h == 0
            || num_heads == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(InferError::InvalidArtifact(format!(
                "invalid ModernBERT dimensions: hidden_size={h}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
            )));
        }

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let expected_qkv_out = q_dim + 2 * kv_dim;

        let (tok_shape, tok_embeddings) =
            store.read_f32(&format!("{prefix}embeddings.tok_embeddings.weight"))?;
        if tok_shape.len() != 2 || tok_shape[0] == 0 || tok_shape[1] != h {
            return Err(InferError::InvalidArtifact(format!(
                "expected 2D [vocab, {h}] for tok_embeddings, got {tok_shape:?}"
            )));
        }
        let vocab_size = tok_shape[0];
        let emb_norm = read_optional_ln_bias(store, &format!("{prefix}embeddings.norm"), h)?;

        let local_attention = arch.local_attention.unwrap_or(DEFAULT_LOCAL_ATTENTION).max(1);
        let global_every = arch.global_attn_every_n_layers;
        let local_theta = arch
            .local_rope_theta
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_LOCAL_ROPE_THETA);
        let global_theta = arch
            .global_rope_theta
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_GLOBAL_ROPE_THETA);

        struct HostModernBertLayer {
            is_global: bool,
            inter_dim: usize,
            rope_theta: f32,
            attn_norm: Option<LayerNormParam>,
            qkv_w: Vec<f32>,
            qkv_b: Option<Vec<f32>>,
            o_w: Vec<f32>,
            o_b: Option<Vec<f32>>,
            mlp_norm: LayerNormParam,
            ffn1_w: Vec<f32>,
            ffn1_b: Option<Vec<f32>>,
            ffn2_w: Vec<f32>,
            ffn2_b: Option<Vec<f32>>,
        }

        let mut host_layers = Vec::with_capacity(arch.num_hidden_layers);
        for idx in 0..arch.num_hidden_layers {
            let lp = format!("{prefix}layers.{idx}");
            let attn_norm = if has_ln_weight(store, &format!("{lp}.attn_norm")) {
                Some(read_optional_ln_bias(store, &format!("{lp}.attn_norm"), h)?)
            } else if idx == 0 {
                None
            } else {
                return Err(InferError::InvalidArtifact(format!(
                    "missing {lp}.attn_norm.weight in ModernBERT checkpoint"
                )));
            };

            let qkv = super::read_linear_f32(store, &format!("{lp}.attn.Wqkv"))?;
            if qkv.in_dim != h || qkv.out_dim != expected_qkv_out {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.attn.Wqkv shape [{}, {}], expected [{expected_qkv_out}, {h}]",
                    qkv.out_dim, qkv.in_dim
                )));
            }
            let wo = super::read_linear_f32(store, &format!("{lp}.attn.Wo"))?;
            if wo.in_dim != q_dim || wo.out_dim != h {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.attn.Wo shape [{}, {}], expected [{h}, {q_dim}]",
                    wo.out_dim, wo.in_dim
                )));
            }

            let mlp_norm = read_optional_ln_bias(store, &format!("{lp}.mlp_norm"), h)?;
            let wi = super::read_linear_f32(store, &format!("{lp}.mlp.Wi"))?;
            if wi.in_dim != h || wi.out_dim < 2 || !wi.out_dim.is_multiple_of(2) {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.mlp.Wi shape [{}, {}]",
                    wi.out_dim, wi.in_dim
                )));
            }
            let inter = wi.out_dim / 2;
            let mlp_wo = super::read_linear_f32(store, &format!("{lp}.mlp.Wo"))?;
            if mlp_wo.in_dim != inter || mlp_wo.out_dim != h {
                return Err(InferError::InvalidArtifact(format!(
                    "unexpected {lp}.mlp.Wo shape [{}, {}], expected [{h}, {inter}]",
                    mlp_wo.out_dim, mlp_wo.in_dim
                )));
            }

            let is_global = global_every == 0 || idx.is_multiple_of(global_every);
            let rope_theta = if is_global { global_theta } else { local_theta };
            host_layers.push(HostModernBertLayer {
                is_global,
                inter_dim: inter,
                rope_theta,
                attn_norm,
                qkv_w: qkv.weights,
                qkv_b: qkv.bias,
                o_w: wo.weights,
                o_b: wo.bias,
                mlp_norm,
                ffn1_w: wi.weights,
                ffn1_b: wi.bias,
                ffn2_w: mlp_wo.weights,
                ffn2_b: mlp_wo.bias,
            });
        }

        let final_norm = read_optional_ln_bias(store, &format!("{prefix}final_norm"), h)?;
        let sliding_window =
            u32::try_from(local_attention).unwrap_or(DEFAULT_LOCAL_ATTENTION as u32);
        let layer_refs: Vec<EncoderLayerRef<'_>> = host_layers
            .iter()
            .map(|layer| EncoderLayerRef {
                is_global: layer.is_global,
                sliding_window,
                inter_dim: layer.inter_dim,
                rope_theta: layer.rope_theta,
                attn_norm_w: layer.attn_norm.as_ref().map(|n| n.weight.as_slice()),
                attn_norm_b: layer.attn_norm.as_ref().and_then(|n| n.bias.as_deref()),
                qkv_w: &layer.qkv_w,
                qkv_b: layer.qkv_b.as_deref(),
                o_w: &layer.o_w,
                o_b: layer.o_b.as_deref(),
                attn_out_ln_w: None,
                attn_out_ln_b: None,
                mlp_norm_w: Some(layer.mlp_norm.weight.as_slice()),
                mlp_norm_b: layer.mlp_norm.bias.as_deref(),
                ffn1_w: &layer.ffn1_w,
                ffn1_b: layer.ffn1_b.as_deref(),
                ffn2_w: &layer.ffn2_w,
                ffn2_b: layer.ffn2_b.as_deref(),
                ffn_out_ln_w: None,
                ffn_out_ln_b: None,
            })
            .collect();

        let cfg = EncoderGraphConfig {
            arch_kind: EncoderArchKind::ModernBert,
            vocab_size,
            hidden_size: h,
            num_layers: host_layers.len(),
            num_q_heads: num_heads,
            num_kv_heads,
            head_dim,
            max_pos: 0,
            pos_offset: 0,
            type_vocab_size: 0,
            eps: arch.rms_norm_eps,
            word_emb: &tok_embeddings,
            pos_emb: None,
            type_emb: None,
            emb_ln_w: &emb_norm.weight,
            emb_ln_b: emb_norm.bias.as_deref(),
            final_ln_w: Some(&final_norm.weight),
            final_ln_b: final_norm.bias.as_deref(),
        };

        let graph = GpuEncoderGraph::create(device, &cfg, &layer_refs).map_err(InferError::from)?;
        drop(layer_refs);
        drop(host_layers);
        drop(tok_embeddings);

        let head_dense = load_optional_linear(
            store,
            device,
            &["head.dense", &format!("{prefix}head.dense")],
            QuantizationMode::Float,
        )?;
        let head_norm =
            read_first_optional_ln(store, &["head.norm", &format!("{prefix}head.norm")], h)?;
        let classifier = load_optional_linear(
            store,
            device,
            &["classifier", &format!("{prefix}classifier")],
            QuantizationMode::Float,
        )?;

        Ok(ModernBertGpuLoaded {
            graph,
            head_dense,
            head_norm,
            classifier,
        })
    }
}

pub(super) struct ModernBertHeadRef<'a> {
    pub(super) hidden_size: usize,
    pub(super) rms_norm_eps: f32,
    pub(super) head_dense: Option<&'a LinearLayer>,
    pub(super) head_norm: Option<&'a LayerNormParam>,
}

pub(super) fn pool_cls_batch_with_head(
    device: &HalDevice,
    head: ModernBertHeadRef<'_>,
    num_seqs: usize,
    cls_vecs: &[f32],
    pooled: &mut [f32],
) -> Result<(), InferError> {
    if num_seqs == 0 {
        return Ok(());
    }
    let total = num_seqs * head.hidden_size;
    if let Some(hd) = head.head_dense {
        let mut tmp = vec![0.0f32; total];
        hd.forward_batch(device, num_seqs, &cls_vecs[..total], &mut tmp)?;
        device.gelu_f32(&tmp, &mut pooled[..total])?;
    } else {
        pooled[..total].copy_from_slice(&cls_vecs[..total]);
    }
    if let Some(norm) = head.head_norm {
        let mut tmp = vec![0.0f32; total];
        apply_batched_layernorm(
            device,
            num_seqs,
            &pooled[..total],
            norm,
            head.rms_norm_eps,
            &mut tmp,
        )?;
        pooled[..total].copy_from_slice(&tmp);
    }
    Ok(())
}

fn apply_batched_layernorm(
    device: &HalDevice,
    seq: usize,
    input: &[f32],
    norm: &LayerNormParam,
    eps: f32,
    out: &mut [f32],
) -> Result<(), InferError> {
    let h = norm.weight.len();
    input[..seq * h]
        .par_chunks(h)
        .zip(out[..seq * h].par_chunks_mut(h))
        .try_for_each(|(in_row, out_row)| -> Result<(), InferError> {
            device.layernorm_f32(in_row, &norm.weight, norm.bias.as_deref(), eps, out_row)?;
            Ok(())
        })
}

fn has_ln_weight(store: &SafeTensorsStore, prefix: &str) -> bool {
    store.contains(&format!("{prefix}.weight")) || store.contains(&format!("{prefix}.gamma"))
}

fn read_optional_ln_bias(
    store: &SafeTensorsStore,
    prefix: &str,
    hidden_size: usize,
) -> Result<LayerNormParam, InferError> {
    let (_, weight) = read_ln_param(store, prefix, true)?;
    if weight.len() != hidden_size {
        return Err(InferError::InvalidArtifact(format!(
            "expected length {hidden_size} for {prefix}.weight, got {}",
            weight.len()
        )));
    }
    let has_bias =
        store.contains(&format!("{prefix}.bias")) || store.contains(&format!("{prefix}.beta"));
    let bias = if has_bias {
        let (_, bias_vec) = read_ln_param(store, prefix, false)?;
        if bias_vec.len() != hidden_size {
            return Err(InferError::InvalidArtifact(format!(
                "expected length {hidden_size} for {prefix}.bias, got {}",
                bias_vec.len()
            )));
        }
        Some(bias_vec)
    } else {
        None
    };
    Ok(LayerNormParam { weight, bias })
}

fn read_first_optional_ln(
    store: &SafeTensorsStore,
    prefixes: &[&str],
    hidden_size: usize,
) -> Result<Option<LayerNormParam>, InferError> {
    for prefix in prefixes {
        if has_ln_weight(store, prefix) {
            return Ok(Some(read_optional_ln_bias(store, prefix, hidden_size)?));
        }
    }
    Ok(None)
}

fn load_optional_linear(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefixes: &[&str],
    quant: QuantizationMode,
) -> Result<Option<LinearLayer>, InferError> {
    for prefix in prefixes {
        if store.contains(&format!("{prefix}.weight")) {
            return Ok(Some(load_linear(store, device, prefix, quant)?));
        }
    }
    Ok(None)
}
