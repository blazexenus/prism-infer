//! L4 Multi-head Latent Attention (MLA), DSA/CSA Sparse Indexer, Store Loader & Tree Verify Mask.
//!
//! Supports DeepSeek-V2-Lite (`q_lora_rank == None`), DeepSeek-V3/V4 (`q_lora_rank > 0`, optional
//! `o_lora_rank`), full weight-absorbed decode, uncompressed reference decode, and speculative
//! `MlaLatentCache` snapshot/rollback.

mod cache;
pub mod dsa;
pub mod loader;
mod ops;
mod store_helpers;
mod tree;

#[cfg(test)]
mod tests;

pub use cache::{MlaCacheSnapshot, MlaLatentCache};
pub use tree::{TreeVerifyMask, TreeVerifyOutcome};

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;

pub(crate) use ops::{MlaRopeParams, apply_mla_rope, gemm_row};

const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;

/// Configuration for a Multi-head Latent Attention (MLA) layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub q_lora_rank: Option<usize>,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl Default for MlaConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            num_heads: 16,
            kv_lora_rank: 512,
            q_lora_rank: Some(1536),
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            rope_theta: DEFAULT_ROPE_THETA,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
        }
    }
}

impl MlaConfig {
    /// Builds and validates an `MlaConfig` from an L2 `ModelArchConfig`.
    pub fn from_arch(arch: &ModelArchConfig) -> Result<Self, InferError> {
        if !arch.is_mla() {
            return Err(InferError::InvalidRequest(
                "ModelArchConfig is not MLA (kv_lora_rank == 0)".to_owned(),
            ));
        }
        let qk_nope_head_dim = if arch.qk_nope_head_dim > 0 {
            arch.qk_nope_head_dim
        } else {
            arch.head_dim
        };
        let v_head_dim = if arch.v_head_dim > 0 {
            arch.v_head_dim
        } else {
            qk_nope_head_dim
        };
        let cfg = Self {
            hidden_size: arch.hidden_size,
            num_heads: arch.num_attention_heads,
            kv_lora_rank: arch.kv_lora_rank,
            q_lora_rank: (arch.q_lora_rank > 0).then_some(arch.q_lora_rank),
            qk_nope_head_dim,
            qk_rope_head_dim: arch.qk_rope_head_dim,
            v_head_dim,
            rope_theta: arch.rope_theta,
            rms_norm_eps: arch.rms_norm_eps,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub const fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Per-token compressed latent width (`kv_lora_rank + qk_rope_head_dim`).
    pub const fn latent_slot_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    pub fn validate(&self) -> Result<(), InferError> {
        if self.hidden_size == 0
            || self.num_heads == 0
            || self.kv_lora_rank == 0
            || self.qk_nope_head_dim == 0
            || self.qk_rope_head_dim == 0
            || self.v_head_dim == 0
        {
            return Err(InferError::InvalidRequest(
                "MLA dimensions must all be non-zero".to_owned(),
            ));
        }
        if !self.qk_rope_head_dim.is_multiple_of(2) {
            return Err(InferError::InvalidRequest(
                "MLA qk_rope_head_dim must be even".to_owned(),
            ));
        }
        if matches!(self.q_lora_rank, Some(0)) {
            return Err(InferError::InvalidRequest(
                "MLA q_lora_rank must be > 0 when present".to_owned(),
            ));
        }
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return Err(InferError::InvalidRequest(
                "MLA rope_theta and rms_norm_eps must be positive finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Optional low-rank output projection (`o_a_proj -> o_b_proj`) used by DeepSeek-V4 / compressed MLA.
#[derive(Debug, Clone)]
pub struct MlaOutputLora {
    pub rank: usize,
    pub w_oa: Vec<f32>,
    pub w_ob: Vec<f32>,
}

/// Output of `MlaAttentionBlock::project_q_with_latent`.
#[derive(Debug, Clone)]
pub struct ProjectedQuery {
    pub q_latent_norm: Option<Vec<f32>>,
    pub q_nope: Vec<f32>,
    pub q_rope: Vec<f32>,
}

/// Projection weights for a Multi-head Latent Attention block (row-major `[out, in]`).
#[derive(Debug, Clone)]
pub struct MlaProjectionWeights {
    pub w_dq: Option<Vec<f32>>,
    pub q_a_layernorm: Option<Vec<f32>>,
    pub w_uq: Vec<f32>,
    pub w_dkv_kr: Vec<f32>,
    pub kv_a_layernorm: Vec<f32>,
    pub w_ukv: Vec<f32>,
    pub w_o: Vec<f32>,
}

/// Multi-head Latent Attention execution block supporting latent compression & weight absorption.
#[derive(Debug, Clone)]
pub struct MlaAttentionBlock {
    config: MlaConfig,
    weights: MlaProjectionWeights,
    o_lora: Option<MlaOutputLora>,
    rope_interleaved: bool,
    attn_scale: Option<f32>,
    rope_inv_freqs: Option<Vec<f64>>,
}

impl MlaAttentionBlock {
    pub fn new(config: MlaConfig, weights: MlaProjectionWeights) -> Result<Self, InferError> {
        Self::new_with_o_lora(config, weights, None)
    }

    pub fn new_with_o_lora(
        config: MlaConfig,
        weights: MlaProjectionWeights,
        o_lora: Option<MlaOutputLora>,
    ) -> Result<Self, InferError> {
        config.validate()?;
        let q_in_dim = match config.q_lora_rank {
            Some(rank) => {
                let dq_ok = weights.w_dq.as_ref().is_some_and(|w| w.len() == rank * config.hidden_size);
                let norm_ok = weights.q_a_layernorm.as_ref().is_some_and(|g| g.len() == rank);
                if !dq_ok || !norm_ok {
                    return Err(InferError::InvalidArtifact(
                        "MLA q_lora_rank requires matching w_dq and q_a_layernorm".to_owned(),
                    ));
                }
                rank
            }
            None => config.hidden_size,
        };
        let expected_uq = config.num_heads * config.qk_head_dim() * q_in_dim;
        let expected_dkv = config.latent_slot_dim() * config.hidden_size;
        let expected_ukv =
            config.num_heads * (config.qk_nope_head_dim + config.v_head_dim) * config.kv_lora_rank;
        let v_total = config.num_heads * config.v_head_dim;

        if weights.w_uq.len() != expected_uq
            || weights.w_dkv_kr.len() != expected_dkv
            || weights.kv_a_layernorm.len() != config.kv_lora_rank
            || weights.w_ukv.len() != expected_ukv
        {
            return Err(InferError::InvalidArtifact(
                "MLA projection weight dimension mismatch".to_owned(),
            ));
        }

        if let Some(ref ol) = o_lora {
            validate_o_lora(ol, config.hidden_size, v_total)?;
        } else if weights.w_o.len() != config.hidden_size * v_total {
            return Err(InferError::InvalidArtifact(
                "MLA w_o projection dimension mismatch".to_owned(),
            ));
        }

        Ok(Self {
            config,
            weights,
            o_lora,
            rope_interleaved: false,
            attn_scale: None,
            rope_inv_freqs: None,
        })
    }

    pub fn with_o_lora(
        mut self,
        rank: usize,
        w_oa: Vec<f32>,
        w_ob: Vec<f32>,
    ) -> Result<Self, InferError> {
        let ol = MlaOutputLora { rank, w_oa, w_ob };
        validate_o_lora(
            &ol,
            self.config.hidden_size,
            self.config.num_heads * self.config.v_head_dim,
        )?;
        self.o_lora = Some(ol);
        Ok(self)
    }

    #[must_use]
    pub const fn with_rope_interleaved(mut self, interleaved: bool) -> Self {
        self.rope_interleaved = interleaved;
        self
    }

    #[must_use]
    pub const fn with_attn_scale(mut self, scale: Option<f32>) -> Self {
        self.attn_scale = scale;
        self
    }

    #[must_use]
    pub fn with_rope_inv_freqs(mut self, inv_freqs: Option<Vec<f64>>) -> Self {
        self.rope_inv_freqs = inv_freqs.filter(|v| !v.is_empty());
        self
    }

    pub const fn config(&self) -> &MlaConfig {
        &self.config
    }

    pub fn o_lora_rank(&self) -> Option<usize> {
        self.o_lora.as_ref().map(|o| o.rank)
    }

    pub fn effective_scale(&self) -> f32 {
        self.attn_scale
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or_else(|| 1.0_f32 / (self.config.qk_head_dim() as f32).sqrt())
    }

    /// Compresses `hidden` into normalized latent `c_kv` and decoupled RoPE `k_rope` at `pos`.
    pub fn compress_kv(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), InferError> {
        if hidden.len() != self.config.hidden_size {
            return Err(InferError::InvalidRequest(
                "MLA hidden state dimension mismatch".to_owned(),
            ));
        }
        let slot_dim = self.config.latent_slot_dim();
        let mut raw = vec![0.0_f32; slot_dim];
        gemm_row(device, slot_dim, self.config.hidden_size, hidden, &self.weights.w_dkv_kr, &mut raw)?;
        let mut c_kv = vec![0.0_f32; self.config.kv_lora_rank];
        device.rmsnorm_f32(
            &raw[..self.config.kv_lora_rank],
            &self.weights.kv_a_layernorm,
            self.config.rms_norm_eps,
            &mut c_kv,
        )?;
        let mut k_rope = raw[self.config.kv_lora_rank..].to_vec();
        apply_mla_rope(
            device,
            &MlaRopeParams {
                num_heads: 1,
                head_dim: self.config.qk_rope_head_dim,
                rope_dim: self.config.qk_rope_head_dim,
                pos,
                theta: self.config.rope_theta,
                interleaved: self.rope_interleaved,
                inv_freqs: self.rope_inv_freqs.as_deref(),
            },
            &mut k_rope,
        )?;
        Ok((c_kv, k_rope))
    }

    /// Projects `hidden` into optional `q_latent_norm`, `q_nope`, and `q_rope` at `pos`.
    pub fn project_q_with_latent(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        pos: usize,
    ) -> Result<ProjectedQuery, InferError> {
        if hidden.len() != self.config.hidden_size {
            return Err(InferError::InvalidRequest(
                "MLA hidden state dimension mismatch".to_owned(),
            ));
        }
        let q_latent_norm = match (
            self.config.q_lora_rank,
            self.weights.w_dq.as_deref(),
            self.weights.q_a_layernorm.as_deref(),
        ) {
            (Some(rank), Some(w_dq), Some(norm_w)) => {
                let mut q_latent = vec![0.0_f32; rank];
                gemm_row(device, rank, self.config.hidden_size, hidden, w_dq, &mut q_latent)?;
                let mut q_norm = vec![0.0_f32; rank];
                device.rmsnorm_f32(&q_latent, norm_w, self.config.rms_norm_eps, &mut q_norm)?;
                Some(q_norm)
            }
            _ => None,
        };
        let q_in = q_latent_norm.as_deref().unwrap_or(hidden);
        let q_total = self.config.num_heads * self.config.qk_head_dim();
        let mut q_full = vec![0.0_f32; q_total];
        gemm_row(device, q_total, q_in.len(), q_in, &self.weights.w_uq, &mut q_full)?;

        let nope_dim = self.config.qk_nope_head_dim;
        let rope_dim = self.config.qk_rope_head_dim;
        let head_dim = self.config.qk_head_dim();
        let mut q_nope = vec![0.0_f32; self.config.num_heads * nope_dim];
        let mut q_rope = vec![0.0_f32; self.config.num_heads * rope_dim];

        for h in 0..self.config.num_heads {
            let src = &q_full[h * head_dim..(h + 1) * head_dim];
            q_nope[h * nope_dim..(h + 1) * nope_dim].copy_from_slice(&src[..nope_dim]);
            q_rope[h * rope_dim..(h + 1) * rope_dim].copy_from_slice(&src[nope_dim..]);
        }
        apply_mla_rope(
            device,
            &MlaRopeParams {
                num_heads: self.config.num_heads,
                head_dim: rope_dim,
                rope_dim,
                pos,
                theta: self.config.rope_theta,
                interleaved: self.rope_interleaved,
                inv_freqs: self.rope_inv_freqs.as_deref(),
            },
            &mut q_rope,
        )?;
        Ok(ProjectedQuery {
            q_latent_norm,
            q_nope,
            q_rope,
        })
    }

    /// Projects `hidden` into `(q_nope [num_heads, qk_nope_head_dim], q_rope [num_heads, qk_rope_head_dim])`.
    pub fn project_q(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), InferError> {
        let pq = self.project_q_with_latent(device, hidden, pos)?;
        Ok((pq.q_nope, pq.q_rope))
    }

    /// Absorbs `W_UK` into `q_nope`, producing `[num_heads, kv_lora_rank]` for latent dot products.
    pub fn absorb_q_nope(&self, q_nope: &[f32]) -> Vec<f32> {
        let rank = self.config.kv_lora_rank;
        let nope_dim = self.config.qk_nope_head_dim;
        let kv_head_stride = (nope_dim + self.config.v_head_dim) * rank;
        let mut absorbed = vec![0.0_f32; self.config.num_heads * rank];

        for h in 0..self.config.num_heads {
            let q_h = &q_nope[h * nope_dim..(h + 1) * nope_dim];
            let w_uk_h = &self.weights.w_ukv[h * kv_head_stride..h * kv_head_stride + nope_dim * rank];
            let dst = &mut absorbed[h * rank..(h + 1) * rank];
            for (d, &q_val) in q_h.iter().enumerate() {
                for (r, &w) in w_uk_h[d * rank..(d + 1) * rank].iter().enumerate() {
                    dst[r] += q_val * w;
                }
            }
        }
        absorbed
    }

    /// Projects concatenated per-head outputs `[num_heads * v_head_dim]` into `[hidden_size]`.
    pub fn project_output(
        &self,
        device: &HalDevice,
        head_outs: &[f32],
        output: &mut [f32],
    ) -> Result<(), InferError> {
        let v_total = self.config.num_heads * self.config.v_head_dim;
        if head_outs.len() != v_total || output.len() != self.config.hidden_size {
            return Err(InferError::InvalidRequest(
                "MLA output projection dimension mismatch".to_owned(),
            ));
        }
        if let Some(ref ol) = self.o_lora {
            let mut o_latent = vec![0.0_f32; ol.rank];
            gemm_row(device, ol.rank, v_total, head_outs, &ol.w_oa, &mut o_latent)?;
            gemm_row(device, self.config.hidden_size, ol.rank, &o_latent, &ol.w_ob, output)?;
        } else {
            gemm_row(device, self.config.hidden_size, v_total, head_outs, &self.weights.w_o, output)?;
        }
        Ok(())
    }

    /// Runs one causal decode step using weight-absorbed latent attention over `cache`.
    pub fn forward_decode_step(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        cache: &mut MlaLatentCache,
    ) -> Result<Vec<f32>, InferError> {
        self.forward_decode_step_subset(device, hidden, cache, None)
    }

    /// Runs one decode step over `cache` restricted to `active_positions` when provided (DSA/CSA).
    pub fn forward_decode_step_subset(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        cache: &mut MlaLatentCache,
        active_positions: Option<&[usize]>,
    ) -> Result<Vec<f32>, InferError> {
        let pos = cache.seq_len();
        let (c_kv, k_rope) = self.compress_kv(device, hidden, pos)?;
        cache.append_token(&c_kv, &k_rope)?;
        let (q_nope, q_rope) = self.project_q(device, hidden, pos)?;
        self.attend_absorbed_at(device, &q_nope, &q_rope, cache, active_positions)
    }

    /// Computes weight-absorbed attention using pre-projected `(q_nope, q_rope)` over `cache`.
    pub(crate) fn attend_absorbed_at(
        &self,
        device: &HalDevice,
        q_nope: &[f32],
        q_rope: &[f32],
        cache: &MlaLatentCache,
        active_positions: Option<&[usize]>,
    ) -> Result<Vec<f32>, InferError> {
        let q_abs = self.absorb_q_nope(q_nope);
        let rank = self.config.kv_lora_rank;
        let rope_dim = self.config.qk_rope_head_dim;
        let v_dim = self.config.v_head_dim;
        let nope_dim = self.config.qk_nope_head_dim;
        let kv_head_stride = (nope_dim + v_dim) * rank;
        let scale = self.effective_scale();
        let seq_len = cache.seq_len();
        let n_attend = active_positions.map_or(seq_len, <[usize]>::len);
        if n_attend == 0 {
            return Err(InferError::InvalidRequest(
                "MLA attention requires at least one key position".to_owned(),
            ));
        }

        let mut head_outs = vec![0.0_f32; self.config.num_heads * v_dim];
        let mut scores = vec![0.0_f32; n_attend];
        let mut probs = vec![0.0_f32; n_attend];
        let mut latent_ctx = vec![0.0_f32; rank];

        for h in 0..self.config.num_heads {
            let qa_h = &q_abs[h * rank..(h + 1) * rank];
            let qr_h = &q_rope[h * rope_dim..(h + 1) * rope_dim];

            for i in 0..n_attend {
                let kv_pos = active_positions.map_or(i, |p| p[i]);
                let (ck, kr) = cache.latent_at(kv_pos).ok_or_else(|| {
                    InferError::InvalidArtifact(format!("MLA cache index {kv_pos} out of bounds"))
                })?;
                let dot_nope: f32 = qa_h.iter().zip(ck.iter()).map(|(a, b)| a * b).sum();
                let dot_rope: f32 = qr_h.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                scores[i] = (dot_nope + dot_rope) * scale;
            }
            device.softmax_f32(&scores, &mut probs)?;

            latent_ctx.fill(0.0);
            for (i, &p) in probs.iter().enumerate() {
                let kv_pos = active_positions.map_or(i, |pos_list| pos_list[i]);
                if let Some((ck, _)) = cache.latent_at(kv_pos) {
                    for (dst, &val) in latent_ctx.iter_mut().zip(ck.iter()) {
                        *dst += p * val;
                    }
                }
            }
            let w_uv_h =
                &self.weights.w_ukv[h * kv_head_stride + nope_dim * rank..(h + 1) * kv_head_stride];
            let v_out = &mut head_outs[h * v_dim..(h + 1) * v_dim];
            gemm_row(device, v_dim, rank, &latent_ctx, w_uv_h, v_out)?;
        }

        let mut output = vec![0.0_f32; self.config.hidden_size];
        self.project_output(device, &head_outs, &mut output)?;
        Ok(output)
    }

    pub(crate) fn w_ukv(&self) -> &[f32] {
        &self.weights.w_ukv
    }

    /// Reference uncompressed decode step expanding `K_nope = W_UK * c_kv` and `V = W_UV * c_kv` explicitly.
    pub fn forward_decode_uncompressed_step(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        cache: &mut MlaLatentCache,
    ) -> Result<Vec<f32>, InferError> {
        ops::run_uncompressed_decode_step(self, device, hidden, cache)
    }
}

fn validate_o_lora(ol: &MlaOutputLora, hidden_size: usize, v_total: usize) -> Result<(), InferError> {
    if ol.rank == 0 || ol.w_oa.len() != ol.rank * v_total || ol.w_ob.len() != hidden_size * ol.rank {
        return Err(InferError::InvalidArtifact(
            "MLA o_lora_rank projection dimension mismatch".to_owned(),
        ));
    }
    Ok(())
}
