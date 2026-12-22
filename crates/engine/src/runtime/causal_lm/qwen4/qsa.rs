//! Qwen4 (`qwen4exp`) QSA Sparse Attention Indexer and per-request compressed key cache.

use std::collections::BTreeSet;

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{opt_read_norm_candidates, try_load_linear_candidates};

/// Qwen4 (`qwen4exp`) QSA Sparse Attention Indexer loaded from `*.indexer.*` weights.
#[derive(Debug)]
pub struct Qwen4QsaIndexer {
    hidden_size: usize,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    budget: usize,
    compress_ratio: usize,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    q_norm: Option<Vec<f32>>,
    k_norm_weight: Option<Vec<f32>>,
    k_norm_bias: Option<Vec<f32>>,
    weights_proj: Option<LinearLayer>,
}

/// Per-request compressed key block cache for [`Qwen4QsaIndexer`].
#[derive(Debug, Clone)]
pub struct QsaIndexerState {
    token_keys: Vec<f32>,
    block_keys: Vec<f32>,
    seq_len: usize,
    key_stride: usize,
    compress_ratio: usize,
}

/// Bit-exact rollback snapshot for [`QsaIndexerState`] during speculative decode verification.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerShadow {
    token_keys: Vec<f32>,
    block_keys: Vec<f32>,
    seq_len: usize,
}

impl QsaIndexerState {
    #[must_use]
    pub fn new(indexer: &Qwen4QsaIndexer) -> Self {
        Self::with_dims(indexer.kv_heads * indexer.head_dim, indexer.compress_ratio)
    }

    #[must_use]
    pub fn with_dims(key_stride: usize, compress_ratio: usize) -> Self {
        Self { token_keys: Vec::new(), block_keys: Vec::new(), seq_len: 0, key_stride, compress_ratio: compress_ratio.max(1) }
    }

    /// Captures a bit-exact rollback snapshot of all cached token keys and compressed blocks.
    #[must_use]
    pub fn capture(&self) -> QsaIndexerShadow {
        QsaIndexerShadow { token_keys: self.token_keys.clone(), block_keys: self.block_keys.clone(), seq_len: self.seq_len }
    }

    /// Restores cached token keys and compressed blocks bit-exactly from `shadow`.
    pub fn restore(&mut self, shadow: &QsaIndexerShadow) {
        self.token_keys.clear();
        self.token_keys.extend_from_slice(&shadow.token_keys);
        self.block_keys.clear();
        self.block_keys.extend_from_slice(&shadow.block_keys);
        self.seq_len = shadow.seq_len;
    }

    /// Clears all cached token keys and compressed blocks while preserving configuration.
    pub fn clear(&mut self) {
        self.token_keys.clear();
        self.block_keys.clear();
        self.seq_len = 0;
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize { self.seq_len }

    #[must_use]
    pub const fn num_blocks(&self) -> usize {
        match self.block_keys.len().checked_div(self.key_stride) {
            Some(n) => n,
            None => 0,
        }
    }

    #[must_use]
    pub const fn compress_ratio(&self) -> usize { self.compress_ratio }

    #[must_use]
    pub fn token_key(&self, pos: usize) -> Option<&[f32]> {
        (pos < self.seq_len && self.key_stride > 0)
            .then(|| &self.token_keys[pos * self.key_stride..(pos + 1) * self.key_stride])
    }

    #[must_use]
    pub fn block_key(&self, block_idx: usize) -> Option<&[f32]> {
        let s = block_idx.checked_mul(self.key_stride)?;
        let e = s.checked_add(self.key_stride)?;
        (self.key_stride > 0 && e <= self.block_keys.len()).then(|| &self.block_keys[s..e])
    }

    fn push_key(&mut self, key: &[f32]) -> Result<(), InferError> {
        if self.key_stride == 0 || key.len() != self.key_stride {
            return Err(InferError::InvalidRequest(format!(
                "QsaIndexerState::push_key length mismatch: got {}, expected {}",
                key.len(),
                self.key_stride
            )));
        }
        self.token_keys.extend_from_slice(key);
        let pos = self.seq_len;
        self.seq_len += 1;

        let ratio = self.compress_ratio.max(1);
        let block_idx = pos / ratio;
        let block_start = block_idx * ratio;
        let count = self.seq_len - block_start;
        if count == 1 {
            self.block_keys.extend_from_slice(key);
        } else {
            let stride = self.key_stride;
            let dst = &mut self.block_keys[block_idx * stride..(block_idx + 1) * stride];
            dst.fill(0.0);
            for t in block_start..self.seq_len {
                for (d, &s) in dst.iter_mut().zip(self.token_keys[t * stride..(t + 1) * stride].iter()) {
                    *d += s;
                }
            }
            let inv = 1.0_f32 / (count as f32);
            for d in dst.iter_mut() {
                *d *= inv;
            }
        }
        Ok(())
    }
}

impl Qwen4QsaIndexer {
    /// Attempts to load QSA indexer weights for `layer_prefix` from `store`.
    ///
    /// Supports HF (`model.layers.{i}.self_attn.indexer.*` / `model.layers.{i}.indexer.*`)
    /// and GGUF mapped (`blk.{i}.indexer.*`) naming. Returns `Ok(None)` when absent.
    pub fn try_load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        layer_prefix: &str,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        let pfx = indexer_prefixes(layer_prefix);
        let q_cands = expand_suffixes(&pfx, &["q_proj.weight", "q_proj", "wq_b.weight", "wq_b"]);
        let k_cands = expand_suffixes(&pfx, &["k_proj.weight", "k_proj", "wk.weight", "wk"]);
        let fused_qk_cands = expand_suffixes(&pfx, &["index_qk_proj.weight", "index_qk_proj"]);

        let (q_proj, k_proj) = if let Some(q_proj) =
            try_load_linear_candidates(store, device, &q_cands, quant)?
        {
            let k_proj =
                try_load_linear_candidates(store, device, &k_cands, quant)?.ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "QSA indexer at '{layer_prefix}' missing k_proj"
                    ))
                })?;
            (q_proj, k_proj)
        } else if k_cands.iter().any(|name| store.contains(name)) {
            return Err(InferError::InvalidArtifact(format!(
                "QSA indexer at '{layer_prefix}' has k_proj without q_proj"
            )));
        } else if let Some(fused_name) = fused_qk_cands.iter().find(|name| store.contains(name)) {
            load_split_index_qk_proj(store, device, arch, fused_name, quant)?
        } else {
            return Ok(None);
        };
        let wp_cands = expand_suffixes(&pfx, &["weights_proj.weight", "weights_proj"]);
        let weights_proj = try_load_linear_candidates(store, device, &wp_cands, quant)?;
        let q_norm = opt_read_norm_candidates(
            store,
            &expand_suffixes(
                &pfx,
                &[
                    "q_norm.weight",
                    "q_norm",
                    "q_layernorm.weight",
                    "q_layernorm",
                ],
            ),
            arch.unit_offset_rmsnorm,
        )?;
        let k_norm_bias = opt_read_norm_candidates(
            store,
            &expand_suffixes(&pfx, &["k_norm.bias", "k_layernorm.bias"]),
            false,
        )?;
        let k_norm_weight = opt_read_norm_candidates(
            store,
            &expand_suffixes(
                &pfx,
                &[
                    "k_norm.weight",
                    "k_norm",
                    "k_layernorm.weight",
                    "k_layernorm",
                ],
            ),
            arch.unit_offset_rmsnorm && k_norm_bias.is_none(),
        )?;

        Self::from_parts(arch, q_proj, k_proj, q_norm, k_norm_weight, k_norm_bias, weights_proj).map(Some)
    }

    fn from_parts(
        arch: &ModelArchConfig,
        q_proj: LinearLayer,
        k_proj: LinearLayer,
        q_norm: Option<Vec<f32>>,
        k_norm_weight: Option<Vec<f32>>,
        k_norm_bias: Option<Vec<f32>>,
        weights_proj: Option<LinearLayer>,
    ) -> Result<Self, InferError> {
        let hidden_size = if arch.hidden_size > 0 { arch.hidden_size } else { q_proj.in_dim() };
        if q_proj.in_dim() != hidden_size || k_proj.in_dim() != hidden_size {
            return Err(InferError::InvalidArtifact(format!(
                "QSA in_dim mismatch: q={}, k={}, expected={hidden_size}",
                q_proj.in_dim(),
                k_proj.in_dim()
            )));
        }
        let head_dim = resolve_head_dim(arch, &q_proj, &k_proj, k_norm_weight.as_deref())?;
        let kv_heads = if arch.indexer_kv_heads > 0 { arch.indexer_kv_heads } else { (k_proj.out_dim() / head_dim).max(1) };
        let n_heads = if arch.indexer_n_heads > 0 { arch.indexer_n_heads } else { (q_proj.out_dim() / head_dim).max(1) };
        if q_proj.out_dim() != n_heads * head_dim || k_proj.out_dim() != kv_heads * head_dim {
            return Err(InferError::InvalidArtifact(format!(
                "QSA q/k out_dim mismatch: q={}, k={}, n_heads={n_heads}, kv_heads={kv_heads}, head_dim={head_dim}",
                q_proj.out_dim(),
                k_proj.out_dim()
            )));
        }
        if let Some(ref wp) = weights_proj
            && (wp.out_dim() != n_heads || wp.in_dim() != hidden_size)
        {
            return Err(InferError::InvalidArtifact(format!(
                "QSA weights_proj shape [{}, {}] != [{n_heads}, {hidden_size}]",
                wp.out_dim(),
                wp.in_dim()
            )));
        }
        validate_norm_len("q_norm", q_norm.as_deref(), n_heads, head_dim)?;
        validate_norm_len("k_norm.weight", k_norm_weight.as_deref(), kv_heads, head_dim)?;
        validate_norm_len("k_norm.bias", k_norm_bias.as_deref(), kv_heads, head_dim)?;

        Ok(Self {
            hidden_size, n_heads, kv_heads, head_dim,
            budget: arch.indexer_budget, compress_ratio: arch.indexer_compress_ratio.max(1),
            q_proj, k_proj, q_norm, k_norm_weight, k_norm_bias, weights_proj,
        })
    }

    #[must_use]
    pub fn new_state(&self) -> QsaIndexerState { QsaIndexerState::new(self) }

    #[must_use]
    pub const fn budget(&self) -> usize { self.budget }

    #[must_use]
    pub const fn compress_ratio(&self) -> usize { self.compress_ratio }

    #[must_use]
    pub const fn n_heads(&self) -> usize { self.n_heads }

    #[must_use]
    pub const fn kv_heads(&self) -> usize { self.kv_heads }

    #[must_use]
    pub const fn head_dim(&self) -> usize { self.head_dim }

    #[must_use]
    pub(in crate::runtime::causal_lm) const fn hidden_size(&self) -> usize { self.hidden_size }

    #[must_use]
    pub(in crate::runtime::causal_lm) const fn q_proj(&self) -> &LinearLayer { &self.q_proj }

    #[must_use]
    pub(in crate::runtime::causal_lm) const fn k_proj(&self) -> &LinearLayer { &self.k_proj }

    #[must_use]
    pub(in crate::runtime::causal_lm) fn weights_proj(&self) -> Option<&LinearLayer> {
        self.weights_proj.as_ref()
    }

    #[must_use]
    pub(in crate::runtime::causal_lm) fn q_norm(&self) -> Option<&[f32]> {
        self.q_norm.as_deref()
    }

    #[must_use]
    pub(in crate::runtime::causal_lm) fn k_norm_weight(&self) -> Option<&[f32]> {
        self.k_norm_weight.as_deref()
    }

    #[must_use]
    pub(in crate::runtime::causal_lm) fn k_norm_bias(&self) -> Option<&[f32]> {
        self.k_norm_bias.as_deref()
    }

    pub(in crate::runtime::causal_lm) fn for_each_linear(&self, mut f: impl FnMut(&LinearLayer)) {
            f(&self.q_proj);
            f(&self.k_proj);
            if let Some(wp) = self.weights_proj.as_ref() {
                f(wp);
            }
        }
    
    pub(in crate::runtime::causal_lm) fn for_each_linear_mut(
        &mut self,
        mut f: impl FnMut(&mut LinearLayer),
    ) {
        f(&mut self.q_proj);
        f(&mut self.k_proj);
        if let Some(wp) = self.weights_proj.as_mut() {
            f(wp);
        }
    }

    /// Projects and normalizes the indexer key from `hidden` and appends it to `state`.
    pub fn append_key(
        &self,
        state: &mut QsaIndexerState,
        device: &HalDevice,
        hidden: &[f32],
        eps: f32,
    ) -> Result<(), InferError> {
        if hidden.len() != self.hidden_size {
            return Err(InferError::InvalidRequest(format!(
                "Qwen4QsaIndexer::append_key hidden len {} != {}", hidden.len(), self.hidden_size
            )));
        }
        let mut k_vec = vec![0.0_f32; self.kv_heads * self.head_dim];
        self.k_proj.forward_vec(device, hidden, &mut k_vec)?;
        apply_head_norm(
            device, &mut k_vec, self.kv_heads, self.head_dim,
            self.k_norm_weight.as_deref(), self.k_norm_bias.as_deref(), eps,
        )?;
        state.push_key(&k_vec)
    }

    /// Selects active KV token indices for `hidden` over `0..seq_len`.
    ///
    /// Returns `0..seq_len` when `seq_len <= budget` (zero distortion on short contexts).
    /// Otherwise scores compressed blocks, retains sink + recent local tokens, and returns
    /// ascending deduplicated top-budget indices.
    pub fn select_active_tokens(
        &self,
        state: &QsaIndexerState,
        device: &HalDevice,
        hidden: &[f32],
        seq_len: usize,
        eps: f32,
    ) -> Result<Vec<usize>, InferError> {
        if hidden.len() != self.hidden_size {
            return Err(InferError::InvalidRequest(format!(
                "Qwen4QsaIndexer::select_active_tokens hidden len {} != {}", hidden.len(), self.hidden_size
            )));
        }
        let expected_stride = self.kv_heads * self.head_dim;
        if state.key_stride != expected_stride {
            return Err(InferError::InvalidRequest(format!(
                "Qwen4QsaIndexer state key_stride {} != {expected_stride}", state.key_stride
            )));
        }
        let effective_len = seq_len.min(state.seq_len);
        if effective_len == 0 { return Ok(Vec::new()); }
        if self.budget == 0 || effective_len <= self.budget { return Ok((0..effective_len).collect()); }

        let mut q_idx = vec![0.0_f32; self.n_heads * self.head_dim];
        self.q_proj.forward_vec(device, hidden, &mut q_idx)?;
        apply_head_norm(device, &mut q_idx, self.n_heads, self.head_dim, self.q_norm.as_deref(), None, eps)?;

        let mut head_weights = vec![1.0_f32 / (self.n_heads as f32); self.n_heads];
        if let Some(ref wp) = self.weights_proj { wp.forward_vec(device, hidden, &mut head_weights)?; }

        let mut chosen = BTreeSet::new();
        let sink_keep = if self.budget >= 64 { 4 } else { usize::from(self.budget >= 8) };
        let local_keep = if self.budget >= 16 { (self.budget / 8).clamp(1, 128) } else { 1 };
        chosen.extend(0..sink_keep.min(effective_len));
        chosen.extend(effective_len.saturating_sub(local_keep)..effective_len);

        let remaining = self.budget.saturating_sub(chosen.len());
        if remaining > 0 {
            self.fill_top_block_tokens(state, &q_idx, &head_weights, effective_len, remaining, &mut chosen);
        }
        Ok(chosen.into_iter().collect())
    }

    fn fill_top_block_tokens(
        &self,
        state: &QsaIndexerState,
        q_idx: &[f32],
        head_weights: &[f32],
        effective_len: usize,
        remaining: usize,
        chosen: &mut BTreeSet<usize>,
    ) {
        let ratio = state.compress_ratio.max(1);
        let num_blocks = effective_len.div_ceil(ratio);
        let mut scored_blocks = Vec::with_capacity(num_blocks);
        let mut scratch_mean = vec![0.0_f32; self.kv_heads * self.head_dim];

        for block_idx in 0..num_blocks {
            let start = block_idx * ratio;
            let end = (start + ratio).min(effective_len);
            let full_block_end = ((block_idx + 1) * ratio).min(state.seq_len);
            let block_score = if end == full_block_end
                && let Some(blk_k) = state.block_key(block_idx)
            {
                self.score_key(q_idx, head_weights, blk_k)
            } else {
                compute_mean_key(state, start, end, &mut scratch_mean);
                self.score_key(q_idx, head_weights, &scratch_mean)
            };
            scored_blocks.push((block_idx, start, end, block_score));
        }
        scored_blocks.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| b.0.cmp(&a.0)));

        let mut candidates = Vec::new();
        for (_, start, end, block_score) in scored_blocks {
            for pos in start..end {
                if !chosen.contains(&pos) {
                    let s = state.token_key(pos).map_or(block_score, |k| self.score_key(q_idx, head_weights, k));
                    candidates.push((pos, s));
                }
            }
            if candidates.len() >= remaining {
                break;
            }
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        chosen.extend(candidates.into_iter().take(remaining).map(|(pos, _)| pos));
    }

    fn score_key(&self, q_idx: &[f32], head_weights: &[f32], key_vec: &[f32]) -> f32 {
        let d = self.head_dim;
        let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();
        let mut total = 0.0_f32;
        for (h, &w) in head_weights.iter().enumerate().take(self.n_heads) {
            let kh = (h * self.kv_heads) / self.n_heads;
            let q_h = &q_idx[h * d..(h + 1) * d];
            let k_h = &key_vec[kh * d..(kh + 1) * d];
            let dot: f32 = q_h.iter().zip(k_h.iter()).map(|(a, b)| a * b).sum();
            total += w * (dot * inv_sqrt_d).max(0.0);
        }
        total
    }
}

fn compute_mean_key(state: &QsaIndexerState, start: usize, end: usize, out: &mut [f32]) {
    out.fill(0.0);
    let count = end.saturating_sub(start);
    if count == 0 {
        return;
    }
    for pos in start..end {
        if let Some(k) = state.token_key(pos) {
            for (d, &s) in out.iter_mut().zip(k.iter()) {
                *d += s;
            }
        }
    }
    let inv = 1.0_f32 / (count as f32);
    for d in out.iter_mut() {
        *d *= inv;
    }
}

fn apply_head_norm(
    device: &HalDevice,
    buf: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<(), InferError> {
    let Some(w) = weight else { return Ok(()); };
    let mut tmp = vec![0.0_f32; head_dim];
    for h in 0..num_heads {
        let slice = &mut buf[h * head_dim..(h + 1) * head_dim];
        let w_slice = if w.len() == head_dim { w } else { &w[h * head_dim..(h + 1) * head_dim] };
        if let Some(b) = bias {
            let b_slice = if b.len() == head_dim { b } else { &b[h * head_dim..(h + 1) * head_dim] };
            let n = slice.len() as f32;
            let mean = slice.iter().sum::<f32>() / n;
            let var = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv_std = 1.0_f32 / (var + eps).sqrt();
            for ((v, &wv), &bv) in slice.iter_mut().zip(w_slice.iter()).zip(b_slice.iter()) {
                *v = (*v - mean) * inv_std * wv + bv;
            }
        } else {
            device.rmsnorm_f32(slice, w_slice, eps, &mut tmp)?;
            slice.copy_from_slice(&tmp);
        }
    }
    Ok(())
}

fn resolve_head_dim(
    arch: &ModelArchConfig,
    q_proj: &LinearLayer,
    k_proj: &LinearLayer,
    k_norm: Option<&[f32]>,
) -> Result<usize, InferError> {
    let d = if arch.indexer_head_dim > 0 {
        arch.indexer_head_dim
    } else if let Some(kn) = k_norm.filter(|w| !w.is_empty()) {
        if arch.indexer_kv_heads > 0 && kn.len() == arch.indexer_kv_heads * (k_proj.out_dim() / arch.indexer_kv_heads) {
            kn.len() / arch.indexer_kv_heads
        } else {
            kn.len()
        }
    } else if arch.indexer_kv_heads > 0 && k_proj.out_dim().is_multiple_of(arch.indexer_kv_heads) {
        k_proj.out_dim() / arch.indexer_kv_heads
    } else if arch.indexer_n_heads > 0 && q_proj.out_dim().is_multiple_of(arch.indexer_n_heads) {
        q_proj.out_dim() / arch.indexer_n_heads
    } else {
        k_proj.out_dim()
    };
    if d == 0 {
        return Err(InferError::InvalidArtifact("QSA indexer head_dim resolved to 0".to_owned()));
    }
    Ok(d)
}

fn validate_norm_len(label: &str, norm: Option<&[f32]>, heads: usize, head_dim: usize) -> Result<(), InferError> {
    if let Some(w) = norm && w.len() != head_dim && w.len() != heads * head_dim {
        return Err(InferError::InvalidArtifact(format!("QSA {label} len {} != {head_dim} or {}", w.len(), heads * head_dim)));
    }
    Ok(())
}

fn indexer_prefixes(layer_prefix: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(6);
    for cand in [format!("{layer_prefix}.self_attn.indexer"), format!("{layer_prefix}.indexer"), format!("{layer_prefix}.linear_attn.indexer")] {
        if !out.contains(&cand) { out.push(cand); }
    }
    if let Some(idx) = layer_prefix.rsplit('.').next().and_then(|s| s.parse::<usize>().ok()) {
        for cand in [format!("blk.{idx}.indexer"), format!("model.layers.{idx}.self_attn.indexer"), format!("model.layers.{idx}.indexer")] {
            if !out.contains(&cand) { out.push(cand); }
        }
    }
    out
}

fn load_split_index_qk_proj(
    store: &SafeTensorsStore,
    device: &HalDevice,
    arch: &ModelArchConfig,
    tensor_name: &str,
    quant: QuantizationMode,
) -> Result<(LinearLayer, LinearLayer), InferError> {
    let (shape, data) = store.read_f32(tensor_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "QSA fused tensor '{tensor_name}' must be 2D, got {shape:?}"
        )));
    }
    let total_rows = shape[0];
    let in_dim = shape[1];
    let head_dim = arch.indexer_head_dim;
    let n_heads = arch.indexer_n_heads;
    let kv_heads = arch.indexer_kv_heads;
    if head_dim == 0 || n_heads == 0 || kv_heads == 0 {
        return Err(InferError::InvalidArtifact(format!(
            "QSA fused tensor '{tensor_name}' requires non-zero indexer_head_dim ({head_dim}), indexer_n_heads ({n_heads}), and indexer_kv_heads ({kv_heads})"
        )));
    }
    let q_rows = n_heads.saturating_mul(head_dim);
    let k_rows = kv_heads.saturating_mul(head_dim);
    if total_rows != q_rows.saturating_add(k_rows) {
        return Err(InferError::InvalidArtifact(format!(
            "QSA fused tensor '{tensor_name}' row count {total_rows} != q_rows({q_rows}) + k_rows({k_rows})"
        )));
    }
    let split = q_rows.saturating_mul(in_dim);
    if data.len() < split.saturating_add(k_rows.saturating_mul(in_dim)) {
        return Err(InferError::InvalidArtifact(format!(
            "QSA fused tensor '{tensor_name}' truncated data len {}",
            data.len()
        )));
    }
    let q_proj = LinearLayer::from_f32(device, q_rows, in_dim, data[..split].to_vec(), None, quant)?;
    let k_proj = LinearLayer::from_f32(device, k_rows, in_dim, data[split..].to_vec(), None, quant)?;
    Ok((q_proj, k_proj))
}

fn expand_suffixes(prefixes: &[String], suffixes: &[&str]) -> Vec<String> {
    prefixes.iter().flat_map(|p| suffixes.iter().map(move |s| format!("{p}.{s}"))).collect()
}

#[cfg(test)]
mod tests {
    use prism_protocol::AccelBackend;

    use super::super::tests::write_test_safetensors;
    use super::*;

    fn identity(n: usize) -> Vec<f32> {
        let mut m = vec![0.0_f32; n * n];
        for i in 0..n { m[i * n + i] = 1.0; }
        m
    }

    #[test]
    fn qsa_short_context_dense_passthrough_and_long_context_top_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let h = 4usize;
        let eye = identity(h);
        let mut q_w = eye.clone();
        q_w.extend_from_slice(&eye);
        let tensors = vec![
            ("model.layers.0.self_attn.indexer.q_proj.weight", vec![2 * h, h], q_w),
            ("model.layers.0.self_attn.indexer.k_proj.weight", vec![h, h], eye),
            ("model.layers.0.self_attn.indexer.k_norm.weight", vec![h], vec![1.0; h]),
            ("model.layers.0.self_attn.indexer.weights_proj.weight", vec![2, h], vec![0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
        ];
        let st_path = tmp.path().join("model.safetensors");
        write_test_safetensors(&st_path, &tensors)?;
        let store = SafeTensorsStore::open_file(&st_path)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            hidden_size: h, indexer_budget: 4, indexer_compress_ratio: 2,
            indexer_n_heads: 2, indexer_kv_heads: 1, indexer_head_dim: h,
            unit_offset_rmsnorm: false, ..ModelArchConfig::default()
        };

        assert!(Qwen4QsaIndexer::try_load(&store, &dev, &arch, "model.layers.1", QuantizationMode::Float)?.is_none());
        let indexer = Qwen4QsaIndexer::try_load(&store, &dev, &arch, "model.layers.0", QuantizationMode::Float)?
            .ok_or("expected layer 0 QSA indexer")?;
        assert_eq!((indexer.budget(), indexer.compress_ratio(), indexer.n_heads(), indexer.kv_heads(), indexer.head_dim()), (4, 2, 2, 1, h));

        let mut state = indexer.new_state();
        assert_eq!(state.compress_ratio(), 2);
        let (h_match, h_orth, h_neg) = ([4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0]);
        for hidden in [&h_orth, &h_orth, &h_match, &h_match] {
            indexer.append_key(&mut state, &dev, hidden, 1e-6)?;
        }
        assert_eq!(indexer.select_active_tokens(&state, &dev, &h_match, 4, 1e-6)?, vec![0, 1, 2, 3]);

        for hidden in [&h_neg, &h_neg, &h_orth, &h_orth, &h_neg, &h_neg] {
            indexer.append_key(&mut state, &dev, hidden, 1e-6)?;
        }
        assert_eq!((state.seq_len(), state.num_blocks()), (10, 5));
        let long_sel = indexer.select_active_tokens(&state, &dev, &h_match, 10, 1e-6)?;
        assert_eq!(long_sel.len(), 4);
        assert!(long_sel.windows(2).all(|w| w[0] < w[1]));
        assert!(long_sel.contains(&9) && long_sel.contains(&2) && long_sel.contains(&3));
        Ok(())
    }

    #[test]
    fn qsa_indexer_shadow_rollback_is_bit_exact_and_loads_gguf_blk_names()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let h = 4usize;
        let eye = identity(h);
        let tensors = vec![
            ("blk.3.indexer.q_proj.weight", vec![h, h], eye.clone()),
            ("blk.3.indexer.k_proj.weight", vec![h, h], eye),
            ("blk.3.indexer.k_norm.weight", vec![h], vec![0.0; h]),
        ];
        let st_path = tmp.path().join("model.safetensors");
        write_test_safetensors(&st_path, &tensors)?;
        let store = SafeTensorsStore::open_file(&st_path)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            hidden_size: h, indexer_budget: 4, indexer_compress_ratio: 2,
            indexer_n_heads: 1, indexer_kv_heads: 1, indexer_head_dim: h,
            unit_offset_rmsnorm: true, ..ModelArchConfig::default()
        };

        let indexer = Qwen4QsaIndexer::try_load(&store, &dev, &arch, "model.layers.3", QuantizationMode::Float)?
            .ok_or("expected blk.3.indexer.* fallback load")?;
        let mut state = indexer.new_state();
        for hidden in [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]] {
            indexer.append_key(&mut state, &dev, &hidden, 1e-6)?;
        }
        let shadow = state.capture();
        let (expected_tokens, expected_blocks) = (state.token_keys.clone(), state.block_keys.clone());
        indexer.append_key(&mut state, &dev, &[0.0, 0.0, 0.0, 1.0], 1e-6)?;
        indexer.append_key(&mut state, &dev, &[1.0, 1.0, 1.0, 1.0], 1e-6)?;
        assert_eq!(state.seq_len(), 5);

        state.restore(&shadow);
        assert_eq!(state.seq_len(), 3);
        assert_eq!(state.token_keys, expected_tokens);
        assert_eq!(state.block_keys, expected_blocks);

        state.clear();
        assert_eq!((state.seq_len(), state.num_blocks()), (0, 0));
        Ok(())
    }

    #[test]
    fn qsa_indexer_loads_real_qwen4_fused_index_qk_proj_and_layernorms()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let h = 4usize;
        let eye = identity(h);
        let mut fused_qk = Vec::with_capacity(3 * h * h);
        fused_qk.extend_from_slice(&eye);
        fused_qk.extend_from_slice(&eye);
        fused_qk.extend_from_slice(&eye);
        let tensors = vec![
            (
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
                vec![3 * h, h],
                fused_qk,
            ),
            (
                "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
                vec![h],
                vec![0.0; h],
            ),
            (
                "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
                vec![h],
                vec![0.0; h],
            ),
        ];
        let st_path = tmp.path().join("model.safetensors");
        write_test_safetensors(&st_path, &tensors)?;
        let store = SafeTensorsStore::open_file(&st_path)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            hidden_size: h,
            indexer_budget: 4,
            indexer_compress_ratio: 2,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: h,
            unit_offset_rmsnorm: true,
            ..ModelArchConfig::default()
        };

        let indexer = Qwen4QsaIndexer::try_load(
            &store,
            &dev,
            &arch,
            "model.language_model.layers.3",
            QuantizationMode::Float,
        )?
        .ok_or("expected fused index_qk_proj QSA indexer")?;
        assert_eq!(
            (
                indexer.n_heads(),
                indexer.kv_heads(),
                indexer.head_dim(),
                indexer.q_proj().out_dim(),
                indexer.k_proj().out_dim(),
            ),
            (2, 1, h, 2 * h, h)
        );
        assert!(indexer.q_norm().is_some());
        assert!(indexer.k_norm_weight().is_some());
        let mut state = indexer.new_state();
        for hidden in [
            [0.0, 4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0],
            [4.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0, 0.0],
            [-4.0, 0.0, 0.0, 0.0],
            [-4.0, 0.0, 0.0, 0.0],
        ] {
            indexer.append_key(&mut state, &dev, &hidden, 1e-6)?;
        }
        let sel = indexer.select_active_tokens(&state, &dev, &[4.0, 0.0, 0.0, 0.0], 6, 1e-6)?;
        assert_eq!(sel.len(), 4);
        assert!(sel.contains(&2) && sel.contains(&3) && sel.contains(&5));
        Ok(())
    }
}
