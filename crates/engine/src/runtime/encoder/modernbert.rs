//! L4 ModernBERT Bidirectional Encoder (RoPE + alternating Local SWA / Global Attention + GeGLU).

#[cfg(test)]
mod tests;

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{load_linear, read_ln_param};

const DEFAULT_LOCAL_ATTENTION: usize = 128;
const DEFAULT_LOCAL_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_GLOBAL_ROPE_THETA: f32 = 160_000.0;

struct LayerNormParam {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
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

    pub(super) fn forward_hidden(
        &self,
        device: &HalDevice,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, InferError> {
        let seq = token_ids.len();
        if seq == 0 {
            return Ok(Vec::new());
        }
        let h = self.hidden_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let heads_per_kv = (self.num_heads / self.num_kv_heads).max(1);
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let half_win = self.local_attention / 2;

        let mut hidden = vec![0.0f32; seq * h];
        for (s, &tok_id) in token_ids.iter().enumerate() {
            let wid = (tok_id as usize).min(self.vocab_size.saturating_sub(1));
            let w_slice = &self.tok_embeddings[wid * h..(wid + 1) * h];
            device.layernorm_f32(
                w_slice,
                &self.emb_norm.weight,
                self.emb_norm.bias.as_deref(),
                self.rms_norm_eps,
                &mut hidden[s * h..(s + 1) * h],
            )?;
        }

        let max_inter = self
            .layers
            .iter()
            .map(|l| l.mlp_wi.out_dim() / 2)
            .max()
            .unwrap_or(0);
        let mut norm_buf = vec![0.0f32; seq * h];
        let mut qkv_buf = vec![0.0f32; seq * qkv_dim];
        let mut q = vec![0.0f32; seq * q_dim];
        let mut k = vec![0.0f32; seq * kv_dim];
        let mut v = vec![0.0f32; seq * kv_dim];
        let mut ctx = vec![0.0f32; seq * q_dim];
        let mut attn_proj = vec![0.0f32; seq * h];
        let mut scores = vec![0.0f32; seq];
        let mut probs = vec![0.0f32; seq];
        let mut mlp_wi_out = vec![0.0f32; seq * max_inter * 2];
        let mut gelu_tmp = vec![0.0f32; max_inter];
        let mut mlp_act = vec![0.0f32; seq * max_inter];
        let mut mlp_proj = vec![0.0f32; seq * h];

        for layer in &self.layers {
            if let Some(norm) = &layer.attn_norm {
                apply_batched_layernorm(
                    device,
                    seq,
                    &hidden,
                    norm,
                    self.rms_norm_eps,
                    &mut norm_buf,
                )?;
            } else {
                norm_buf.copy_from_slice(&hidden);
            }

            layer.wqkv.forward_batch(device, seq, &norm_buf, &mut qkv_buf)?;
            for s in 0..seq {
                let row = &qkv_buf[s * qkv_dim..(s + 1) * qkv_dim];
                let q_row = &mut q[s * q_dim..(s + 1) * q_dim];
                let k_row = &mut k[s * kv_dim..(s + 1) * kv_dim];
                q_row.copy_from_slice(&row[..q_dim]);
                k_row.copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                v[s * kv_dim..(s + 1) * kv_dim].copy_from_slice(&row[q_dim + kv_dim..]);

                device.rope_f32(self.num_heads, self.head_dim, s, layer.rope_theta, q_row)?;
                device.rope_f32(self.num_kv_heads, self.head_dim, s, layer.rope_theta, k_row)?;
            }

            ctx.fill(0.0);
            for head in 0..self.num_heads {
                let kv_head = head / heads_per_kv;
                let q_off = head * self.head_dim;
                let kv_off = kv_head * self.head_dim;
                for i in 0..seq {
                    let (j_start, j_end) = if layer.is_global {
                        (0, seq)
                    } else {
                        (i.saturating_sub(half_win), (i + half_win + 1).min(seq))
                    };
                    let win_len = j_end - j_start;
                    let q_vec = &q[i * q_dim + q_off..i * q_dim + q_off + self.head_dim];
                    for (idx_j, j) in (j_start..j_end).enumerate() {
                        let k_vec = &k[j * kv_dim + kv_off..j * kv_dim + kv_off + self.head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..self.head_dim {
                            dot += q_vec[d] * k_vec[d];
                        }
                        scores[idx_j] = dot * scale;
                    }
                    device.softmax_f32(&scores[..win_len], &mut probs[..win_len])?;
                    let out_vec = &mut ctx[i * q_dim + q_off..i * q_dim + q_off + self.head_dim];
                    for (idx_j, j) in (j_start..j_end).enumerate() {
                        let p = probs[idx_j];
                        let v_vec = &v[j * kv_dim + kv_off..j * kv_dim + kv_off + self.head_dim];
                        for d in 0..self.head_dim {
                            out_vec[d] += p * v_vec[d];
                        }
                    }
                }
            }

            layer.wo.forward_batch(device, seq, &ctx, &mut attn_proj)?;
            for (h_val, &a_val) in hidden.iter_mut().zip(attn_proj.iter()) {
                *h_val += a_val;
            }

            apply_batched_layernorm(
                device,
                seq,
                &hidden,
                &layer.mlp_norm,
                self.rms_norm_eps,
                &mut norm_buf,
            )?;

            let inter = layer.mlp_wi.out_dim() / 2;
            layer
                .mlp_wi
                .forward_batch(device, seq, &norm_buf, &mut mlp_wi_out[..seq * inter * 2])?;
            for s in 0..seq {
                let row = &mlp_wi_out[s * inter * 2..(s + 1) * inter * 2];
                device.gelu_f32(&row[..inter], &mut gelu_tmp[..inter])?;
                let act_row = &mut mlp_act[s * inter..(s + 1) * inter];
                for d in 0..inter {
                    act_row[d] = gelu_tmp[d] * row[inter + d];
                }
            }
            layer
                .mlp_wo
                .forward_batch(device, seq, &mlp_act[..seq * inter], &mut mlp_proj)?;
            for (h_val, &m_val) in hidden.iter_mut().zip(mlp_proj.iter()) {
                *h_val += m_val;
            }
        }

        apply_batched_layernorm(
            device,
            seq,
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
        if let Some(hd) = &self.head_dense {
            let mut tmp = vec![0.0f32; self.hidden_size];
            hd.forward_vec(device, cls_vec, &mut tmp)?;
            device.gelu_f32(&tmp, pooled)?;
        } else {
            pooled.copy_from_slice(cls_vec);
        }
        if let Some(norm) = &self.head_norm {
            let mut tmp = vec![0.0f32; self.hidden_size];
            device.layernorm_f32(
                pooled,
                &norm.weight,
                norm.bias.as_deref(),
                self.rms_norm_eps,
                &mut tmp,
            )?;
            pooled.copy_from_slice(&tmp);
        }
        Ok(())
    }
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
    for s in 0..seq {
        let range = s * h..(s + 1) * h;
        device.layernorm_f32(
            &input[range.clone()],
            &norm.weight,
            norm.bias.as_deref(),
            eps,
            &mut out[range],
        )?;
    }
    Ok(())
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
