//! Shared MLA GEMM, NeoX/interleaved RoPE, and uncompressed reference decode helpers.

use prism_hal::{GemmShape, HalDevice};

use crate::error::InferError;

use super::{MlaAttentionBlock, MlaLatentCache};

const DEFAULT_ROPE_THETA: f32 = 10_000.0;

pub(crate) fn gemm_row(
    device: &HalDevice,
    n: usize,
    k: usize,
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    let shape = GemmShape { m: 1, n, k, trans_b: true };
    Ok(device.gemm_f32(shape, x, w, out)?)
}

pub(crate) struct MlaRopeParams<'a> {
    pub num_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub pos: usize,
    pub theta: f32,
    pub interleaved: bool,
    pub inv_freqs: Option<&'a [f64]>,
}

/// Applies NeoX (half-split) or interleaved RoPE according to [`MlaRopeParams`].
pub(crate) fn apply_mla_rope(
    device: &HalDevice,
    p: &MlaRopeParams<'_>,
    buf: &mut [f32],
) -> Result<(), InferError> {
    let rdim = p.rope_dim.min(p.head_dim & !1);
    if rdim == 0 {
        return Ok(());
    }
    if !p.interleaved && rdim == p.head_dim && p.inv_freqs.is_none() {
        return Ok(device.rope_f32(p.num_heads, p.head_dim, p.pos, p.theta, buf)?);
    }
    let half = rdim / 2;
    let base = f64::from(if p.theta.is_finite() && p.theta > 0.0 {
        p.theta
    } else {
        DEFAULT_ROPE_THETA
    });
    let pos_f = p.pos as f64;
    for h in 0..p.num_heads {
        let head = &mut buf[h * p.head_dim..(h + 1) * p.head_dim];
        for i in 0..half {
            let freq = p
                .inv_freqs
                .and_then(|freqs| freqs.get(i).copied())
                .unwrap_or_else(|| 1.0 / base.powf((2 * i) as f64 / rdim as f64));
            let (s, c) = (pos_f * freq).sin_cos();
            let (c, s) = (c as f32, s as f32);
            if p.interleaved {
                let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            } else {
                let (x0, x1) = (head[i], head[i + half]);
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

pub(super) fn run_uncompressed_decode_step(
    block: &MlaAttentionBlock,
    device: &HalDevice,
    hidden: &[f32],
    cache: &mut MlaLatentCache,
) -> Result<Vec<f32>, InferError> {
    let pos = cache.seq_len();
    let (c_kv, k_rope) = block.compress_kv(device, hidden, pos)?;
    cache.append_token(&c_kv, &k_rope)?;
    let (q_nope, q_rope) = block.project_q(device, hidden, pos)?;

    let cfg = block.config();
    let seq_len = cache.seq_len();
    let rank = cfg.kv_lora_rank;
    let rope_dim = cfg.qk_rope_head_dim;
    let nope_dim = cfg.qk_nope_head_dim;
    let v_dim = cfg.v_head_dim;
    let kv_head_stride = (nope_dim + v_dim) * rank;
    let scale = block.effective_scale();
    let w_ukv = block.w_ukv();

    let mut head_outs = vec![0.0_f32; cfg.num_heads * v_dim];
    let mut scores = vec![0.0_f32; seq_len];
    let mut probs = vec![0.0_f32; seq_len];
    let mut k_nope_j = vec![0.0_f32; nope_dim];
    let mut v_j = vec![0.0_f32; v_dim];

    for h in 0..cfg.num_heads {
        let qn_h = &q_nope[h * nope_dim..(h + 1) * nope_dim];
        let qr_h = &q_rope[h * rope_dim..(h + 1) * rope_dim];
        let w_uk_h = &w_ukv[h * kv_head_stride..h * kv_head_stride + nope_dim * rank];
        let w_uv_h = &w_ukv[h * kv_head_stride + nope_dim * rank..(h + 1) * kv_head_stride];

        for (j, score_slot) in scores.iter_mut().enumerate().take(seq_len) {
            let (ck, kr) = cache.latent_at(j).ok_or_else(|| {
                InferError::InvalidArtifact("MLA cache index out of bounds".to_owned())
            })?;
            gemm_row(device, nope_dim, rank, ck, w_uk_h, &mut k_nope_j)?;
            let dot_nope: f32 = qn_h.iter().zip(k_nope_j.iter()).map(|(a, b)| a * b).sum();
            let dot_rope: f32 = qr_h.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
            *score_slot = (dot_nope + dot_rope) * scale;
        }
        device.softmax_f32(&scores, &mut probs)?;

        let v_out = &mut head_outs[h * v_dim..(h + 1) * v_dim];
        for (j, &p) in probs.iter().enumerate() {
            if let Some((ck, _)) = cache.latent_at(j) {
                gemm_row(device, v_dim, rank, ck, w_uv_h, &mut v_j)?;
                for (dst, &val) in v_out.iter_mut().zip(v_j.iter()) {
                    *dst += p * val;
                }
            }
        }
    }

    let mut output = vec![0.0_f32; cfg.hidden_size];
    block.project_output(device, &head_outs, &mut output)?;
    Ok(output)
}
