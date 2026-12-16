//! Unified DeepSeek Sparse Attention (DSA) & Compressed Sparse Attention (CSA) indexer.
//!
//! Implements the Lightning Indexer (`wq_b`, `wk`, optional `weights_proj`, `k_norm`),
//! multi-scale `compress_ratios` block mean-pooling, top-k sparse token/block selection, and
//! `TreeVerifyMask` integration for multi-branch speculative tree verification.

use std::collections::{BTreeMap, BTreeSet};

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::runtime::linear::LinearLayer;

pub use super::cache::DsaIndexerCache;
use super::{MlaRopeParams, TreeVerifyMask, apply_mla_rope};

/// Configuration for a DSA/CSA sparse indexer.
#[derive(Debug, Clone, PartialEq)]
pub struct DsaIndexerConfig {
    pub hidden_size: usize,
    pub q_lora_rank: Option<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub rope_dim: usize,
    pub compress_ratios: Vec<usize>,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub rope_interleaved: bool,
}

impl DsaIndexerConfig {
    /// Derives an optional `DsaIndexerConfig` from L2 `ModelArchConfig`.
    /// Returns `Ok(None)` when all DSA indexer dimensions are zero.
    pub fn from_arch(arch: &ModelArchConfig) -> Result<Option<Self>, InferError> {
        if arch.index_n_heads == 0 && arch.index_head_dim == 0 && arch.index_topk == 0 {
            return Ok(None);
        }
        let rope_dim = if arch.qk_rope_head_dim > 0 {
            arch.qk_rope_head_dim.min(arch.index_head_dim) & !1
        } else {
            arch.index_head_dim & !1
        };
        let mut compress_ratios = Vec::new();
        for &r in &arch.compress_ratios {
            if r == 0 {
                return Err(InferError::InvalidRequest(
                    "DSA compress_ratios entries must all be >= 1".to_owned(),
                ));
            }
            if !compress_ratios.contains(&r) {
                compress_ratios.push(r);
            }
        }
        if compress_ratios.is_empty() {
            compress_ratios.push(1);
        }
        let cfg = Self {
            hidden_size: arch.hidden_size,
            q_lora_rank: (arch.q_lora_rank > 0).then_some(arch.q_lora_rank),
            index_n_heads: arch.index_n_heads,
            index_head_dim: arch.index_head_dim,
            index_topk: arch.index_topk,
            rope_dim,
            compress_ratios,
            rope_theta: arch.rope_theta,
            rms_norm_eps: arch.rms_norm_eps,
            rope_interleaved: arch.rope_interleaved,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    pub fn validate(&self) -> Result<(), InferError> {
        if self.hidden_size == 0
            || self.index_n_heads == 0
            || self.index_head_dim == 0
            || self.index_topk == 0
        {
            return Err(InferError::InvalidRequest(
                "DSA indexer dimensions must all be non-zero".to_owned(),
            ));
        }
        if matches!(self.q_lora_rank, Some(0)) {
            return Err(InferError::InvalidRequest(
                "DSA q_lora_rank must be > 0 when present".to_owned(),
            ));
        }
        if self.rope_dim > self.index_head_dim || !self.rope_dim.is_multiple_of(2) {
            return Err(InferError::InvalidRequest(
                "DSA rope_dim must be even and <= index_head_dim".to_owned(),
            ));
        }
        if self.compress_ratios.is_empty() || self.compress_ratios.contains(&0) {
            return Err(InferError::InvalidRequest(
                "DSA compress_ratios must be non-empty with entries >= 1".to_owned(),
            ));
        }
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return Err(InferError::InvalidRequest(
                "DSA rope_theta and rms_norm_eps must be positive finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Weights for [`DsaSparseIndexer`].
#[derive(Debug)]
pub struct DsaIndexerWeights {
    pub wq_b: LinearLayer,
    pub wk: LinearLayer,
    pub weights_proj: Option<LinearLayer>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm_weight: Option<Vec<f32>>,
    pub k_norm_bias: Option<Vec<f32>>,
}

impl DsaIndexerWeights {
    pub fn from_f32_parts(
        device: &HalDevice,
        cfg: &DsaIndexerConfig,
        wq_b: Vec<f32>,
        wk: Vec<f32>,
        weights_proj: Option<Vec<f32>>,
        k_norm_weight: Option<Vec<f32>>,
        k_norm_bias: Option<Vec<f32>>,
    ) -> Result<Self, InferError> {
        cfg.validate()?;
        let q_in = cfg.q_lora_rank.unwrap_or(cfg.hidden_size);
        let q_out = cfg.index_n_heads * cfg.index_head_dim;
        let wq_b = LinearLayer::from_f32(device, q_out, q_in, wq_b, None, QuantizationMode::Float)?;
        let wk = LinearLayer::from_f32(
            device,
            cfg.index_head_dim,
            cfg.hidden_size,
            wk,
            None,
            QuantizationMode::Float,
        )?;
        let weights_proj = match weights_proj {
            Some(wp) => Some(LinearLayer::from_f32(
                device,
                cfg.index_n_heads,
                cfg.hidden_size,
                wp,
                None,
                QuantizationMode::Float,
            )?),
            None => None,
        };
        Ok(Self {
            wq_b,
            wk,
            weights_proj,
            q_norm: None,
            k_norm_weight,
            k_norm_bias,
        })
    }
}

/// Pooled CSA key block `[start_pos..end_pos)` selected at compression scale `ratio`.
#[derive(Debug, Clone, PartialEq)]
pub struct CsaBlockSpan {
    pub ratio: usize,
    pub block_idx: usize,
    pub start_pos: usize,
    pub end_pos: usize,
    pub score: f32,
}

/// Result of DSA/CSA sparse top-k selection for a single query token.
#[derive(Debug, Clone, PartialEq)]
pub struct DsaSelection {
    pub selected_tokens: Vec<usize>,
    pub selected_blocks: Vec<CsaBlockSpan>,
}

/// Per-node sparse selection for EAGLE-3 multi-branch tree verification (`TreeVerifyMask`).
#[derive(Debug, Clone, PartialEq)]
pub struct DsaTreeNodeSelection {
    pub node_idx: usize,
    pub depth: usize,
    pub prefix_tokens: Vec<usize>,
    pub tree_ancestors: Vec<usize>,
    pub selected_blocks: Vec<CsaBlockSpan>,
}

/// Unified DeepSeek Sparse Attention (DSA) & Compressed Sparse Attention (CSA) indexer.
#[derive(Debug)]
pub struct DsaSparseIndexer {
    config: DsaIndexerConfig,
    weights: DsaIndexerWeights,
}

impl DsaSparseIndexer {
    pub fn new(config: DsaIndexerConfig, weights: DsaIndexerWeights) -> Result<Self, InferError> {
        config.validate()?;
        let q_in = config.q_lora_rank.unwrap_or(config.hidden_size);
        let q_out = config.index_n_heads * config.index_head_dim;
        if weights.wq_b.out_dim() != q_out || weights.wq_b.in_dim() != q_in {
            return Err(InferError::InvalidArtifact(format!(
                "DSA wq_b shape [{}, {}] != expected [{q_out}, {q_in}]",
                weights.wq_b.out_dim(),
                weights.wq_b.in_dim()
            )));
        }
        if weights.wk.out_dim() != config.index_head_dim || weights.wk.in_dim() != config.hidden_size {
            return Err(InferError::InvalidArtifact(format!(
                "DSA wk shape [{}, {}] != expected [{}, {}]",
                weights.wk.out_dim(),
                weights.wk.in_dim(),
                config.index_head_dim,
                config.hidden_size
            )));
        }
        if let Some(ref wp) = weights.weights_proj
            && (wp.out_dim() != config.index_n_heads || wp.in_dim() != config.hidden_size)
        {
            return Err(InferError::InvalidArtifact(
                "DSA weights_proj dimension mismatch".to_owned(),
            ));
        }
        if weights.q_norm.as_ref().is_some_and(|w| w.len() != config.index_head_dim)
            || weights.k_norm_weight.as_ref().is_some_and(|w| w.len() != config.index_head_dim)
            || weights.k_norm_bias.as_ref().is_some_and(|b| b.len() != config.index_head_dim)
        {
            return Err(InferError::InvalidArtifact(
                "DSA norm weight/bias length must equal index_head_dim".to_owned(),
            ));
        }
        Ok(Self { config, weights })
    }

    pub const fn config(&self) -> &DsaIndexerConfig {
        &self.config
    }

    /// Projects indexer queries (`[index_n_heads * index_head_dim]`) and per-head weights (`[index_n_heads]`).
    pub fn project_query(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        q_latent: Option<&[f32]>,
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), InferError> {
        if hidden.len() != self.config.hidden_size {
            return Err(InferError::InvalidRequest("DSA hidden dimension mismatch".to_owned()));
        }
        let q_in = match (self.config.q_lora_rank, q_latent) {
            (Some(rank), Some(ql)) => {
                if ql.len() != rank {
                    return Err(InferError::InvalidRequest("DSA q_latent dimension mismatch".to_owned()));
                }
                ql
            }
            (Some(_), None) => {
                return Err(InferError::InvalidRequest(
                    "DSA indexer requires q_latent when q_lora_rank > 0".to_owned(),
                ));
            }
            (None, _) => hidden,
        };

        let d = self.config.index_head_dim;
        let nh = self.config.index_n_heads;
        let mut q_idx = vec![0.0_f32; nh * d];
        self.weights.wq_b.forward_vec(device, q_in, &mut q_idx)?;

        if let Some(ref q_norm_w) = self.weights.q_norm {
            let mut tmp = vec![0.0_f32; d];
            for h in 0..nh {
                let slice = &mut q_idx[h * d..(h + 1) * d];
                device.rmsnorm_f32(slice, q_norm_w, self.config.rms_norm_eps, &mut tmp)?;
                slice.copy_from_slice(&tmp);
            }
        }
        apply_mla_rope(
            device,
            &MlaRopeParams {
                num_heads: nh,
                head_dim: d,
                rope_dim: self.config.rope_dim,
                pos,
                theta: self.config.rope_theta,
                interleaved: self.config.rope_interleaved,
                inv_freqs: None,
            },
            &mut q_idx,
        )?;

        let mut head_weights = vec![1.0_f32 / (nh as f32); nh];
        if let Some(ref wp) = self.weights.weights_proj {
            wp.forward_vec(device, hidden, &mut head_weights)?;
        }
        Ok((q_idx, head_weights))
    }

    /// Projects and normalizes a single indexer key vector (`[index_head_dim]`) at `pos`.
    pub fn project_key(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, InferError> {
        if hidden.len() != self.config.hidden_size {
            return Err(InferError::InvalidRequest("DSA hidden dimension mismatch".to_owned()));
        }
        let d = self.config.index_head_dim;
        let mut k_idx = vec![0.0_f32; d];
        self.weights.wk.forward_vec(device, hidden, &mut k_idx)?;
        if let Some(ref w) = self.weights.k_norm_weight {
            if let Some(ref b) = self.weights.k_norm_bias {
                apply_layernorm_inplace(&mut k_idx, w, b, self.config.rms_norm_eps);
            } else {
                let mut tmp = vec![0.0_f32; d];
                device.rmsnorm_f32(&k_idx, w, self.config.rms_norm_eps, &mut tmp)?;
                k_idx.copy_from_slice(&tmp);
            }
        }
        apply_mla_rope(
            device,
            &MlaRopeParams {
                num_heads: 1,
                head_dim: d,
                rope_dim: self.config.rope_dim,
                pos,
                theta: self.config.rope_theta,
                interleaved: self.config.rope_interleaved,
                inv_freqs: None,
            },
            &mut k_idx,
        )?;
        Ok(k_idx)
    }

    /// DeepSeek-V3.2 Lightning Indexer score: `sum_h w_h * ReLU(dot(q_h, k) / sqrt(d))`.
    pub fn score_key(&self, q_idx: &[f32], head_weights: &[f32], key_vec: &[f32]) -> f32 {
        let d = self.config.index_head_dim;
        let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();
        let mut total = 0.0_f32;
        for (h, &w) in head_weights.iter().enumerate().take(self.config.index_n_heads) {
            let q_h = &q_idx[h * d..(h + 1) * d];
            let dot: f32 = q_h.iter().zip(key_vec.iter()).map(|(a, b)| a * b).sum();
            total += w * (dot * inv_sqrt_d).max(0.0);
        }
        total
    }

    /// Mean-pools `[0..prefix_len)` keys in `cache` into blocks of size `ratio`.
    pub fn pool_blocks(
        cache: &DsaIndexerCache,
        prefix_len: usize,
        ratio: usize,
    ) -> Vec<(usize, usize, Vec<f32>)> {
        let limit = prefix_len.min(cache.seq_len());
        let step = ratio.max(1);
        let d = cache.index_head_dim();
        let mut blocks = Vec::with_capacity(limit.div_ceil(step));
        let mut start = 0usize;
        while start < limit {
            let end = (start + step).min(limit);
            let mut mean = vec![0.0_f32; d];
            for pos in start..end {
                if let Some(k) = cache.key_at(pos) {
                    for (dst, &val) in mean.iter_mut().zip(k.iter()) {
                        *dst += val;
                    }
                }
            }
            let inv = 1.0_f32 / ((end - start) as f32);
            for dst in &mut mean {
                *dst *= inv;
            }
            blocks.push((start, end, mean));
            start = end;
        }
        blocks
    }

    /// Selects top-k sparse KV positions over `0..kv_len` across configured `compress_ratios`.
    pub fn select_topk(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        q_latent: Option<&[f32]>,
        pos: usize,
        cache: &DsaIndexerCache,
        max_kv_len: usize,
    ) -> Result<DsaSelection, InferError> {
        let kv_len = max_kv_len.min(cache.seq_len());
        if kv_len == 0 {
            return Ok(DsaSelection {
                selected_tokens: Vec::new(),
                selected_blocks: Vec::new(),
            });
        }
        let (q_idx, head_weights) = self.project_query(device, hidden, q_latent, pos)?;
        Ok(self.select_topk_with_budget(
            &q_idx,
            &head_weights,
            pos,
            cache,
            kv_len,
            self.config.index_topk,
        ))
    }

    /// Integrates DSA/CSA selection with EAGLE-3 [`TreeVerifyMask`] for multi-branch verification.
    pub fn select_for_tree(
        &self,
        device: &HalDevice,
        tree_hidden: &[f32],
        tree_q_latent: Option<&[f32]>,
        prefix_cache: &DsaIndexerCache,
        tree_keys: &[f32],
        mask: &TreeVerifyMask,
    ) -> Result<Vec<DsaTreeNodeSelection>, InferError> {
        let tree_len = mask.tree_len();
        let h_dim = self.config.hidden_size;
        let k_dim = self.config.index_head_dim;
        if tree_hidden.len() != tree_len * h_dim || tree_keys.len() != tree_len * k_dim {
            return Err(InferError::InvalidRequest(
                "DSA tree verification slice length mismatch".to_owned(),
            ));
        }
        if let (Some(rank), Some(ql)) = (self.config.q_lora_rank, tree_q_latent)
            && ql.len() != tree_len * rank
        {
            return Err(InferError::InvalidRequest("DSA tree q_latent length mismatch".to_owned()));
        }

        let base_len = prefix_cache.seq_len();
        let mut results = Vec::with_capacity(tree_len);
        for (node_idx, &depth) in mask.depths().iter().enumerate() {
            let hidden_i = &tree_hidden[node_idx * h_dim..(node_idx + 1) * h_dim];
            let q_lat_i = match (self.config.q_lora_rank, tree_q_latent) {
                (Some(rank), Some(ql)) => Some(&ql[node_idx * rank..(node_idx + 1) * rank]),
                _ => None,
            };
            let pos = base_len + depth;
            let (q_idx, head_weights) = self.project_query(device, hidden_i, q_lat_i, pos)?;
            let tree_ancestors: Vec<usize> = (0..tree_len)
                .filter(|&cand| mask.is_ancestor(node_idx, cand))
                .collect();
            let prefix_budget = self.config.index_topk.saturating_sub(tree_ancestors.len());
            let (prefix_tokens, selected_blocks) = if base_len > 0 && prefix_budget > 0 {
                let sel = self.select_topk_with_budget(
                    &q_idx,
                    &head_weights,
                    base_len.saturating_sub(1),
                    prefix_cache,
                    base_len,
                    prefix_budget,
                );
                (sel.selected_tokens, sel.selected_blocks)
            } else {
                (Vec::new(), Vec::new())
            };
            results.push(DsaTreeNodeSelection {
                node_idx,
                depth,
                prefix_tokens,
                tree_ancestors,
                selected_blocks,
            });
        }
        Ok(results)
    }

    fn select_topk_with_budget(
        &self,
        q_idx: &[f32],
        head_weights: &[f32],
        query_pos: usize,
        cache: &DsaIndexerCache,
        kv_len: usize,
        budget: usize,
    ) -> DsaSelection {
        let mut selected_blocks = Vec::new();
        let mut candidate_scores: BTreeMap<usize, f32> = BTreeMap::new();

        if kv_len <= budget {
            for &ratio in &self.config.compress_ratios {
                for (block_idx, (start_pos, end_pos, mean_k)) in
                    Self::pool_blocks(cache, kv_len, ratio).into_iter().enumerate()
                {
                    let score = self.score_key(q_idx, head_weights, &mean_k);
                    selected_blocks.push(CsaBlockSpan { ratio, block_idx, start_pos, end_pos, score });
                }
            }
            return DsaSelection {
                selected_tokens: (0..kv_len).collect(),
                selected_blocks,
            };
        }

        for &ratio in &self.config.compress_ratios {
            let mut scored: Vec<(usize, usize, usize, f32)> = Self::pool_blocks(cache, kv_len, ratio)
                .into_iter()
                .enumerate()
                .map(|(block_idx, (start, end, mean_k))| {
                    (block_idx, start, end, self.score_key(q_idx, head_weights, &mean_k))
                })
                .collect();
            scored.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));

            let take_blocks = budget.div_ceil(ratio).min(scored.len());
            for (block_idx, start_pos, end_pos, score) in scored.into_iter().take(take_blocks) {
                selected_blocks.push(CsaBlockSpan { ratio, block_idx, start_pos, end_pos, score });
                for pos in start_pos..end_pos {
                    let tok_score = cache
                        .key_at(pos)
                        .map_or(score, |k| self.score_key(q_idx, head_weights, k));
                    candidate_scores
                        .entry(pos)
                        .and_modify(|s| *s = s.max(tok_score))
                        .or_insert(tok_score);
                }
            }
        }

        if query_pos < kv_len {
            let self_score = cache
                .key_at(query_pos)
                .map_or(f32::MAX, |k| self.score_key(q_idx, head_weights, k));
            candidate_scores.insert(query_pos, self_score.max(f32::MAX / 2.0));
        }

        let mut ranked: Vec<(usize, f32)> = candidate_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        let chosen: BTreeSet<usize> = ranked.into_iter().take(budget).map(|(pos, _)| pos).collect();
        DsaSelection {
            selected_tokens: chosen.into_iter().collect(),
            selected_blocks,
        }
    }
}

fn apply_layernorm_inplace(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0_f32 / (var + eps).sqrt();
    for ((v, &w), &b) in x.iter_mut().zip(weight.iter()).zip(bias.iter()) {
        *v = (*v - mean) * inv_std * w + b;
    }
}
