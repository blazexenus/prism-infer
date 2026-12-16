//! Conformer layer primitives for [`super::Gemma4AudioEncoder`].

use prism_hal::HalDevice;

use super::subsample::{read_rms_vec, silu_inplace};
use crate::error::InferError;
use crate::placement::config::AudioConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::vision_encoder::ops::{
    ClippableLinear, add_residual_inplace, pattern_weights, rmsnorm_weighted_batch,
};

#[derive(Debug, Clone)]
pub(super) struct ConformerFfn {
    pre_layer_norm: Vec<f32>,
    ffw_layer_1: ClippableLinear,
    ffw_layer_2: ClippableLinear,
    post_layer_norm: Option<Vec<f32>>,
}

impl ConformerFfn {
    fn load(shards: &SafeTensorsStore, fp: &str, h: usize) -> Result<Self, InferError> {
        let pre_layer_norm = read_rms_vec(shards, &format!("{fp}.pre_layer_norm.weight"), h)?;
        let ffw_layer_1 = ClippableLinear::load_required(shards, &format!("{fp}.ffw_layer_1"))?;
        let ffw_layer_2 = ClippableLinear::load_required(shards, &format!("{fp}.ffw_layer_2"))?;
        if ffw_layer_1.in_dim != h
            || ffw_layer_2.in_dim != ffw_layer_1.out_dim
            || ffw_layer_2.out_dim != h
        {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 Conformer FFN '{fp}' dims mismatch hidden_size={h}"
            )));
        }
        let post_key = format!("{fp}.post_layer_norm.weight");
        let post_layer_norm = if shards.contains(&post_key) {
            Some(read_rms_vec(shards, &post_key, h)?)
        } else {
            None
        };
        Ok(Self {
            pre_layer_norm,
            ffw_layer_1,
            ffw_layer_2,
            post_layer_norm,
        })
    }

    fn synthetic(
        h: usize,
        inter: usize,
        scale: f32,
        clamp: (Option<f32>, Option<f32>),
    ) -> Result<Self, InferError> {
        Ok(Self {
            pre_layer_norm: vec![1.0; h],
            ffw_layer_1: ClippableLinear::synthetic(inter, h, false, scale, clamp, clamp)?,
            ffw_layer_2: ClippableLinear::synthetic(h, inter, false, scale * 0.8, clamp, clamp)?,
            post_layer_norm: Some(vec![1.0; h]),
        })
    }

    fn forward_residual(
        &self,
        device: &HalDevice,
        seq_len: usize,
        hidden: &mut [f32],
        residual_weight: f32,
        eps: f32,
    ) -> Result<(), InferError> {
        let h = self.ffw_layer_1.in_dim;
        let inter = self.ffw_layer_1.out_dim;
        let mut norm_x = vec![0.0_f32; seq_len * h];
        let mut mid = vec![0.0_f32; seq_len * inter];
        let mut out = vec![0.0_f32; seq_len * h];
        let mut post_buf = vec![0.0_f32; seq_len * h];

        rmsnorm_weighted_batch(device, seq_len, h, hidden, &self.pre_layer_norm, eps, &mut norm_x)?;
        self.ffw_layer_1.forward_batch(device, seq_len, &norm_x, &mut mid)?;
        silu_inplace(&mut mid);
        self.ffw_layer_2.forward_batch(device, seq_len, &mid, &mut out)?;

        let delta: &[f32] = if let Some(post_w) = &self.post_layer_norm {
            rmsnorm_weighted_batch(device, seq_len, h, &out, post_w, eps, &mut post_buf)?;
            &post_buf
        } else {
            &out
        };
        for (dst, &d) in hidden.iter_mut().zip(delta.iter()) {
            *dst += residual_weight * d;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(super) struct ConformerAttention {
    norm_pre_attn: Vec<f32>,
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    per_dim_scale: Vec<f32>,
    relative_k_proj: ClippableLinear,
    post: ClippableLinear,
    norm_post_attn: Vec<f32>,
}

impl ConformerAttention {
    fn load(shards: &SafeTensorsStore, lp: &str, cfg: &AudioConfig) -> Result<Self, InferError> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let ap = format!("{lp}.self_attn");
        let norm_pre_attn = read_rms_vec(shards, &format!("{lp}.norm_pre_attn.weight"), h)?;
        let q_proj = ClippableLinear::load_required(shards, &format!("{ap}.q_proj"))?;
        let k_proj = ClippableLinear::load_required(shards, &format!("{ap}.k_proj"))?;
        let v_proj = ClippableLinear::load_required(shards, &format!("{ap}.v_proj"))?;
        let per_dim_scale = load_per_dim_scale(shards, &ap, head_dim)?;
        let relative_k_proj =
            ClippableLinear::load_required(shards, &format!("{ap}.relative_k_proj"))?;
        let post_prefix = if shards.contains(&format!("{ap}.post.weight"))
            || shards.contains(&format!("{ap}.post.linear.weight"))
        {
            format!("{ap}.post")
        } else {
            format!("{ap}.o_proj")
        };
        let post = ClippableLinear::load_required(shards, &post_prefix)?;
        let norm_post_attn = read_rms_vec(shards, &format!("{lp}.norm_post_attn.weight"), h)?;

        for (name, lin) in [
            ("q_proj", &q_proj),
            ("k_proj", &k_proj),
            ("v_proj", &v_proj),
            ("relative_k_proj", &relative_k_proj),
            ("post", &post),
        ] {
            if lin.in_dim != h || lin.out_dim != h {
                return Err(InferError::InvalidArtifact(format!(
                    "Gemma-4 Conformer self_attn.{name} shape [{}, {}] != [{h}, {h}]",
                    lin.out_dim, lin.in_dim
                )));
            }
        }
        Ok(Self {
            norm_pre_attn,
            q_proj,
            k_proj,
            v_proj,
            per_dim_scale,
            relative_k_proj,
            post,
            norm_post_attn,
        })
    }

    fn synthetic(
        h: usize,
        head_dim: usize,
        scale: f32,
        clamp: (Option<f32>, Option<f32>),
    ) -> Result<Self, InferError> {
        Ok(Self {
            norm_pre_attn: vec![1.0; h],
            q_proj: ClippableLinear::synthetic(h, h, false, scale, clamp, clamp)?,
            k_proj: ClippableLinear::synthetic(h, h, false, scale * 1.1, clamp, clamp)?,
            v_proj: ClippableLinear::synthetic(h, h, false, scale * 0.9, clamp, clamp)?,
            per_dim_scale: vec![0.0; head_dim],
            relative_k_proj: ClippableLinear::synthetic(h, h, false, scale * 0.7, clamp, clamp)?,
            post: ClippableLinear::synthetic(h, h, false, scale * 0.8, clamp, clamp)?,
            norm_post_attn: vec![1.0; h],
        })
    }

    fn forward_residual(
        &self,
        device: &HalDevice,
        seq_len: usize,
        cfg: &AudioConfig,
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let h = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim();
        let eps = cfg.rms_norm_eps;
        let ctx_left = cfg.attention_context_left;
        let ctx_right = cfg.attention_context_right;
        let cap = cfg.attention_logit_cap;

        let mut norm_x = vec![0.0_f32; seq_len * h];
        let mut q = vec![0.0_f32; seq_len * h];
        let mut k = vec![0.0_f32; seq_len * h];
        let mut v = vec![0.0_f32; seq_len * h];
        rmsnorm_weighted_batch(device, seq_len, h, hidden, &self.norm_pre_attn, eps, &mut norm_x)?;
        self.q_proj.forward_batch(device, seq_len, &norm_x, &mut q)?;
        self.k_proj.forward_batch(device, seq_len, &norm_x, &mut k)?;
        self.v_proj.forward_batch(device, seq_len, &norm_x, &mut v)?;

        // Gemma-4 PerDimScale: softplus(per_dim_scale) / (ln(2) * sqrt(head_dim))
        let r_softplus_0 = 1.0_f32 / std::f32::consts::LN_2;
        let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
        let dim_scales: Vec<f32> = self
            .per_dim_scale
            .iter()
            .map(|&s| softplus_f32(s) * r_softplus_0 * inv_sqrt_d)
            .collect();
        for tok in q.chunks_exact_mut(head_dim) {
            for (q_d, &sc) in tok.iter_mut().zip(dim_scales.iter()) {
                *q_d *= sc;
            }
        }

        let left_reach = ctx_left.saturating_sub(1);
        let chunk_size = cfg.attention_chunk_size.max(1);
        let num_rel = left_reach + ctx_right + 1;
        let rel_pos_emb = build_relative_sinusoidal_embeddings(left_reach, ctx_right, h);
        let mut rel_k = vec![0.0_f32; num_rel * h];
        self.relative_k_proj
            .forward_batch(device, num_rel, &rel_pos_emb, &mut rel_k)?;

        let mut ctx = vec![0.0_f32; seq_len * h];
        let max_win = num_rel.min(seq_len);
        let mut scores = Vec::with_capacity(max_win);
        let mut probs = vec![0.0_f32; max_win];

        for chunk_base in (0..seq_len).step_by(chunk_size) {
            let chunk_end = (chunk_base + chunk_size).min(seq_len);
            let chunk_kv_min = chunk_base.saturating_sub(left_reach);
            let chunk_kv_max = (chunk_end - 1 + ctx_right).min(seq_len - 1);
            for qh in 0..num_heads {
                let h_off = qh * head_dim;
                for t in chunk_base..chunk_end {
                    let s_start = t.saturating_sub(left_reach).max(chunk_kv_min);
                    let s_end = (t + ctx_right).min(chunk_kv_max);
                    let win_len = s_end - s_start + 1;
                    scores.clear();
                    let q_vec = &q[t * h + h_off..t * h + h_off + head_dim];

                    for s in s_start..=s_end {
                        let k_vec = &k[s * h + h_off..s * h + h_off + head_dim];
                        let rel_idx = (s as isize - t as isize + left_reach as isize) as usize;
                        let rk_vec = &rel_k[rel_idx * h + h_off..rel_idx * h + h_off + head_dim];
                        let mut logit = 0.0_f32;
                        for d in 0..head_dim {
                            logit += q_vec[d] * (k_vec[d] + rk_vec[d]);
                        }
                        scores.push((logit / cap).tanh() * cap);
                    }

                    device.softmax_f32(&scores, &mut probs[..win_len])?;
                    let out_vec = &mut ctx[t * h + h_off..t * h + h_off + head_dim];
                    for (offset, &p) in probs[..win_len].iter().enumerate() {
                        let v_vec = &v[(s_start + offset) * h + h_off
                            ..(s_start + offset) * h + h_off + head_dim];
                        for (dst, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                            *dst += p * vv;
                        }
                    }
                }
            }
        }

        let mut post_out = vec![0.0_f32; seq_len * h];
        let mut normed = vec![0.0_f32; seq_len * h];
        self.post.forward_batch(device, seq_len, &ctx, &mut post_out)?;
        rmsnorm_weighted_batch(device, seq_len, h, &post_out, &self.norm_post_attn, eps, &mut normed)?;
        add_residual_inplace(hidden, &normed)
    }
}

#[derive(Debug, Clone)]
pub(super) struct ConformerLConv1d {
    pre_layer_norm: Vec<f32>,
    linear_start: ClippableLinear,
    kernel_size: usize,
    depthwise_weight: Vec<f32>,
    depthwise_bias: Option<Vec<f32>>,
    conv_norm: Vec<f32>,
    linear_end: ClippableLinear,
}

impl ConformerLConv1d {
    fn load(shards: &SafeTensorsStore, lp: &str, cfg: &AudioConfig) -> Result<Self, InferError> {
        let h = cfg.hidden_size;
        let k = cfg.conv_kernel_size;
        let cp = format!("{lp}.lconv1d");
        let pre_layer_norm = read_rms_vec(shards, &format!("{cp}.pre_layer_norm.weight"), h)?;
        let linear_start = ClippableLinear::load_required(shards, &format!("{cp}.linear_start"))?;
        if linear_start.in_dim != h || linear_start.out_dim != 2 * h {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 Conformer lconv1d.linear_start shape [{}, {}] != [{}, {h}]",
                linear_start.out_dim,
                linear_start.in_dim,
                2 * h
            )));
        }
        let dw_name = format!("{cp}.depthwise_conv1d.weight");
        let (dw_shape, depthwise_weight) = shards.read_f32(&dw_name)?;
        let valid_shape = match dw_shape.as_slice() {
            [c, 1, ks] | [c, ks] | [c, 1, 1, ks] => *c == h && *ks == k,
            _ => false,
        };
        if !valid_shape {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 depthwise_conv1d '{dw_name}' shape {dw_shape:?} != [{h}, 1, {k}]"
            )));
        }
        let dw_bias_name = format!("{cp}.depthwise_conv1d.bias");
        let depthwise_bias = if shards.contains(&dw_bias_name) {
            Some(read_rms_vec(shards, &dw_bias_name, h)?)
        } else {
            None
        };
        let conv_norm = read_rms_vec(shards, &format!("{cp}.conv_norm.weight"), h)?;
        let linear_end = ClippableLinear::load_required(shards, &format!("{cp}.linear_end"))?;
        if linear_end.in_dim != h || linear_end.out_dim != h {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 Conformer lconv1d.linear_end shape [{}, {}] != [{h}, {h}]",
                linear_end.out_dim, linear_end.in_dim
            )));
        }

        Ok(Self {
            pre_layer_norm,
            linear_start,
            kernel_size: k,
            depthwise_weight,
            depthwise_bias,
            conv_norm,
            linear_end,
        })
    }

    fn synthetic(
        h: usize,
        kernel_size: usize,
        scale: f32,
        clamp: (Option<f32>, Option<f32>),
    ) -> Result<Self, InferError> {
        Ok(Self {
            pre_layer_norm: vec![1.0; h],
            linear_start: ClippableLinear::synthetic(2 * h, h, false, scale, clamp, clamp)?,
            kernel_size,
            depthwise_weight: pattern_weights(h, kernel_size, 0.2),
            depthwise_bias: None,
            conv_norm: vec![1.0; h],
            linear_end: ClippableLinear::synthetic(h, h, false, scale * 0.9, clamp, clamp)?,
        })
    }

    fn forward_residual(
        &self,
        device: &HalDevice,
        seq_len: usize,
        h: usize,
        eps: f32,
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let mut norm_x = vec![0.0_f32; seq_len * h];
        let mut start_out = vec![0.0_f32; seq_len * 2 * h];
        let mut glu = vec![0.0_f32; seq_len * h];
        let mut dw_out = vec![0.0_f32; seq_len * h];
        let mut conv_normed = vec![0.0_f32; seq_len * h];
        let mut end_out = vec![0.0_f32; seq_len * h];

        rmsnorm_weighted_batch(device, seq_len, h, hidden, &self.pre_layer_norm, eps, &mut norm_x)?;
        self.linear_start
            .forward_batch(device, seq_len, &norm_x, &mut start_out)?;

        // GLU: a * sigmoid(b)
        for t in 0..seq_len {
            let src = &start_out[t * 2 * h..(t + 1) * 2 * h];
            let dst = &mut glu[t * h..(t + 1) * h];
            for c in 0..h {
                let gate = 1.0_f32 / (1.0_f32 + (-src[h + c]).exp());
                dst[c] = src[c] * gate;
            }
        }

        // Causal depthwise Conv1d: left-pad (kernel_size - 1) zeros, 0 right pad.
        let k = self.kernel_size;
        for t in 0..seq_len {
            let dst = &mut dw_out[t * h..(t + 1) * h];
            for c in 0..h {
                let mut acc = self.depthwise_bias.as_ref().map_or(0.0_f32, |b| b[c]);
                let w_row = &self.depthwise_weight[c * k..(c + 1) * k];
                for (j, &w) in w_row.iter().enumerate() {
                    let src_t = (t as isize) - ((k - 1 - j) as isize);
                    if src_t >= 0 {
                        acc += w * glu[(src_t as usize) * h + c];
                    }
                }
                dst[c] = acc;
            }
        }

        rmsnorm_weighted_batch(device, seq_len, h, &dw_out, &self.conv_norm, eps, &mut conv_normed)?;
        silu_inplace(&mut conv_normed);
        self.linear_end
            .forward_batch(device, seq_len, &conv_normed, &mut end_out)?;
        add_residual_inplace(hidden, &end_out)
    }
}

#[derive(Debug, Clone)]
pub(super) struct ConformerLayer {
    feed_forward1: ConformerFfn,
    self_attn: ConformerAttention,
    lconv1d: ConformerLConv1d,
    feed_forward2: ConformerFfn,
    norm_out: Vec<f32>,
}

impl ConformerLayer {
    pub(super) fn load(
        shards: &SafeTensorsStore,
        lp: &str,
        cfg: &AudioConfig,
    ) -> Result<Self, InferError> {
        let h = cfg.hidden_size;
        Ok(Self {
            feed_forward1: ConformerFfn::load(shards, &format!("{lp}.feed_forward1"), h)?,
            self_attn: ConformerAttention::load(shards, lp, cfg)?,
            lconv1d: ConformerLConv1d::load(shards, lp, cfg)?,
            feed_forward2: ConformerFfn::load(shards, &format!("{lp}.feed_forward2"), h)?,
            norm_out: read_rms_vec(shards, &format!("{lp}.norm_out.weight"), h)?,
        })
    }

    pub(super) fn synthetic(layer_idx: usize, cfg: &AudioConfig) -> Result<Self, InferError> {
        let h = cfg.hidden_size;
        let inter = h * 4;
        let s = 0.02 + (layer_idx as f32) * 0.003;
        let clamp = if cfg.use_clipped_linears {
            (Some(-16.0), Some(16.0))
        } else {
            (None, None)
        };
        Ok(Self {
            feed_forward1: ConformerFfn::synthetic(h, inter, s, clamp)?,
            self_attn: ConformerAttention::synthetic(h, cfg.head_dim(), s, clamp)?,
            lconv1d: ConformerLConv1d::synthetic(h, cfg.conv_kernel_size, s, clamp)?,
            feed_forward2: ConformerFfn::synthetic(h, inter, s * 0.9, clamp)?,
            norm_out: vec![1.0; h],
        })
    }

    pub(super) fn forward(
        &self,
        device: &HalDevice,
        seq_len: usize,
        cfg: &AudioConfig,
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        self.feed_forward1
            .forward_residual(device, seq_len, hidden, cfg.residual_weight, eps)?;
        self.self_attn.forward_residual(device, seq_len, cfg, hidden)?;
        self.lconv1d
            .forward_residual(device, seq_len, h, eps, hidden)?;
        self.feed_forward2
            .forward_residual(device, seq_len, hidden, cfg.residual_weight, eps)?;

        let mut normed = vec![0.0_f32; seq_len * h];
        rmsnorm_weighted_batch(device, seq_len, h, hidden, &self.norm_out, eps, &mut normed)?;
        hidden.copy_from_slice(&normed);
        Ok(())
    }
}

fn load_per_dim_scale(
    shards: &SafeTensorsStore,
    attn_prefix: &str,
    head_dim: usize,
) -> Result<Vec<f32>, InferError> {
    let candidates = [
        format!("{attn_prefix}.per_dim_scale.per_dim_scale"),
        format!("{attn_prefix}.per_dim_scale"),
        format!("{attn_prefix}.per_dim_scale.weight"),
    ];
    for key in &candidates {
        if shards.contains(key) {
            return read_rms_vec(shards, key, head_dim);
        }
    }
    Err(InferError::InvalidArtifact(format!(
        "missing Gemma-4 audio per_dim_scale tensor under '{attn_prefix}'"
    )))
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn build_relative_sinusoidal_embeddings(
    ctx_left: usize,
    ctx_right: usize,
    hidden_size: usize,
) -> Vec<f32> {
    let num_rel = ctx_left + ctx_right + 1;
    let half = hidden_size / 2;
    let mut out = vec![0.0_f32; num_rel * hidden_size];
    if half == 0 {
        return out;
    }
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_timescale_inc = 10_000.0_f64.ln() / denom;
    let inv_timescales: Vec<f64> = (0..half)
        .map(|i| (-(i as f64) * log_timescale_inc).exp())
        .collect();

    for idx in 0..num_rel {
        let rel_pos = (idx as isize - ctx_left as isize) as f64;
        let row = &mut out[idx * hidden_size..(idx + 1) * hidden_size];
        for (i, &inv_t) in inv_timescales.iter().enumerate() {
            let (s, c) = (rel_pos * inv_t).sin_cos();
            row[i] = s as f32;
            row[half + i] = c as f32;
        }
    }
    out
}
