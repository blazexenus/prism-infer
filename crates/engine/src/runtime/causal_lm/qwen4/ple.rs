//! On-demand sharded Per-Layer N-gram Embedding (`Qwen4MoeTextPLELayer`) and per-request state.

use std::sync::Mutex;

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::{SafeTensorRowReader, SafeTensorsStore};
use crate::runtime::linear::LinearLayer;

use super::super::ops::safe_silu;
use super::{
    grouped_rmsnorm_f32, load_linear_f32_candidates, read_unit_offset_norm_candidates, safe_sigmoid,
};

#[path = "ple_cache.rs"]
mod ple_cache;
use self::ple_cache::PleRowLruCache;

/// On-demand sharded Per-Layer N-gram Embedding (`Qwen4MoeTextPLELayer`).
pub(in crate::runtime::causal_lm) struct Qwen4PleLayer {
    pub(in crate::runtime::causal_lm) layer_idx: usize,
    pub(in crate::runtime::causal_lm) hc_count: usize,
    pub(in crate::runtime::causal_lm) hidden_size: usize,
    pub(in crate::runtime::causal_lm) ple_embed_dim: usize,
    pub(in crate::runtime::causal_lm) ngram_size: usize,
    pub(in crate::runtime::causal_lm) heads_per_ngram: usize,
    pub(in crate::runtime::causal_lm) eos_token_id: u32,
    pub(in crate::runtime::causal_lm) conv_kernel: usize,
    pub(in crate::runtime::causal_lm) conv_dilation: usize,
    pub(in crate::runtime::causal_lm) layer_multipliers: Vec<i64>,
    pub(in crate::runtime::causal_lm) head_vocab_sizes: Vec<i64>,
    pub(in crate::runtime::causal_lm) head_offsets: Vec<i64>,
    pub(in crate::runtime::causal_lm) shards: Vec<SafeTensorRowReader>,
    pub(in crate::runtime::causal_lm) shard_row_starts: Vec<usize>,
    row_cache: Mutex<PleRowLruCache>,
    pub(in crate::runtime::causal_lm) key_proj: LinearLayer,
    pub(in crate::runtime::causal_lm) value_proj: LinearLayer,
    pub(in crate::runtime::causal_lm) norm_key: Vec<f32>,
    pub(in crate::runtime::causal_lm) norm_query: Vec<f32>,
    pub(in crate::runtime::causal_lm) norm_conv: Vec<f32>,
    pub(in crate::runtime::causal_lm) conv1d_weight: Vec<f32>,
}

/// Per-request mutable state for one `Qwen4PleLayer` (n-gram token history + dilated conv1d ring).
pub struct Qwen4PleState {
    prev_tokens: Vec<u32>,
    conv_ring: Vec<f32>,
    conv_cursor: usize,
    state_len: usize,
    hc_hidden: usize,
}

/// Atomic rollback snapshot for `Qwen4PleState` during speculative MTP verification.
#[derive(Debug, Clone)]
pub struct Qwen4PleShadow {
    prev_tokens: Vec<u32>,
    conv_ring: Vec<f32>,
    conv_cursor: usize,
}

impl Qwen4PleState {
    pub(in crate::runtime::causal_lm) fn new(layer: &Qwen4PleLayer) -> Self {
        let context_len = layer.ngram_size.saturating_sub(1);
        let state_len = layer.conv_kernel.saturating_sub(1) * layer.conv_dilation;
        let hc_hidden = layer.hc_count * layer.hidden_size;
        Self {
            prev_tokens: vec![layer.eos_token_id; context_len],
            conv_ring: vec![0.0; state_len * hc_hidden],
            conv_cursor: 0,
            state_len,
            hc_hidden,
        }
    }

    #[must_use]
    pub fn capture_shadow(&self) -> Qwen4PleShadow {
        Qwen4PleShadow {
            prev_tokens: self.prev_tokens.clone(),
            conv_ring: self.conv_ring.clone(),
            conv_cursor: self.conv_cursor,
        }
    }

    pub fn rollback_shadow(&mut self, shadow: &Qwen4PleShadow) {
        self.prev_tokens.copy_from_slice(&shadow.prev_tokens);
        self.conv_ring.copy_from_slice(&shadow.conv_ring);
        self.conv_cursor = shadow.conv_cursor;
    }

    pub(in crate::runtime::causal_lm) fn secure_zero(&mut self, device: &HalDevice) {
        device.secure_zero_f32(&mut self.conv_ring);
        self.prev_tokens.fill(0);
        self.conv_cursor = 0;
    }
}

impl Qwen4PleLayer {
    pub(in crate::runtime::causal_lm) fn load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        layer_idx: usize,
        layer_prefix: &str,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        let pp = format!("{layer_prefix}.ple");
        let ep_hf = format!("{pp}.ple_embedding");
        let ep_flat = format!("{layer_prefix}.ple_embedding");
        let blk_prefix = format!("blk.{layer_idx}");
        let ep = if store.contains(&format!("{ep_hf}.layer_multipliers")) {
            ep_hf
        } else if store.contains(&format!("{ep_flat}.layer_multipliers")) {
            ep_flat
        } else {
            format!("{blk_prefix}.ple.ple_embedding")
        };
        let read_i64_or_gguf_meta = |tensor_name: &str, gguf_keys: &[&str]| -> Result<Vec<i64>, InferError> {
            if store.contains(tensor_name) {
                return store.read_i64(tensor_name).map(|(_, v)| v);
            }
            if let Some(gguf) = store.gguf_store() {
                for key in gguf_keys {
                    if let Some(vals) = gguf.metadata.get(*key).and_then(|v| v.as_i64_vec()) {
                        return Ok(vals);
                    }
                }
            }
            Err(InferError::InvalidArtifact(format!(
                "missing PLE metadata/tensor '{tensor_name}' (also tried GGUF keys: {})",
                gguf_keys.join(", ")
            )))
        };
        let layer_multipliers = read_i64_or_gguf_meta(
            &format!("{ep}.layer_multipliers"),
            &["qwen4exp.ple.layer_multipliers", "qwen4.ple.layer_multipliers"],
        )?;
        let head_vocab_sizes = read_i64_or_gguf_meta(
            &format!("{ep}.ngram_heads_vocab_sizes"),
            &["qwen4exp.ple.head_vocab_sizes", "qwen4.ple.head_vocab_sizes"],
        )?;
        let head_offsets = read_i64_or_gguf_meta(
            &format!("{ep}.ngram_heads_offsets"),
            &["qwen4exp.ple.head_offsets", "qwen4.ple.head_offsets"],
        )?;

        let mut shards = Vec::new();
        let mut shard_row_starts = Vec::new();
        let mut running_rows = 0usize;
        if store.contains(&format!("{ep}.ngram_embedding.weight")) {
            let reader = store.open_row_reader(&format!("{ep}.ngram_embedding.weight"))?;
            shard_row_starts.push(0);
            shards.push(reader);
        } else if store.contains(&format!("{ep}.ngram_embedding")) {
            let reader = store.open_row_reader(&format!("{ep}.ngram_embedding"))?;
            shard_row_starts.push(0);
            shards.push(reader);
        } else if store.contains("per_layer_token_embd.weight") {
            let reader = store.open_row_reader("per_layer_token_embd.weight")?;
            shard_row_starts.push(0);
            shards.push(reader);
        } else if store.contains("per_layer_token_embd") {
            let reader = store.open_row_reader("per_layer_token_embd")?;
            shard_row_starts.push(0);
            shards.push(reader);
        } else {
            let mut shard_idx = 0usize;
            loop {
                let name = format!("{ep}.ngram_embedding.shard_{shard_idx}.weight");
                if !store.contains(&name) {
                    break;
                }
                let reader = store.open_row_reader(&name)?;
                shard_row_starts.push(running_rows);
                running_rows += reader.rows();
                shards.push(reader);
                shard_idx += 1;
            }
        }
        if shards.is_empty() {
            return Err(InferError::InvalidArtifact(format!(
                "missing PLE ngram_embedding tensors under '{ep}'"
            )));
        }

        let key_cands = [
            format!("{pp}.key_proj.weight"),
            format!("{pp}.key_proj"),
            format!("{blk_prefix}.ple_key.weight"),
            format!("{blk_prefix}.ple_key"),
        ];
        let val_cands = [
            format!("{pp}.value_proj.weight"),
            format!("{pp}.value_proj"),
            format!("{blk_prefix}.ple_value.weight"),
            format!("{blk_prefix}.ple_value"),
        ];
        let nk_cands = [
            format!("{pp}.norm_key.weight"),
            format!("{pp}.norm_key"),
            format!("{blk_prefix}.ple_norm_key.weight"),
            format!("{blk_prefix}.ple_norm_key"),
            format!("{blk_prefix}.ple_key_norm.weight"),
            format!("{blk_prefix}.ple_key_norm"),
        ];
        let nq_cands = [
            format!("{pp}.norm_query.weight"),
            format!("{pp}.norm_query"),
            format!("{blk_prefix}.ple_norm_query.weight"),
            format!("{blk_prefix}.ple_norm_query"),
            format!("{blk_prefix}.ple_query_norm.weight"),
            format!("{blk_prefix}.ple_query_norm"),
        ];
        let nc_cands = [
            format!("{pp}.norm_conv.weight"),
            format!("{pp}.norm_conv"),
            format!("{blk_prefix}.ple_norm_conv.weight"),
            format!("{blk_prefix}.ple_norm_conv"),
            format!("{blk_prefix}.ple_conv_norm.weight"),
            format!("{blk_prefix}.ple_conv_norm"),
        ];
        let conv_cands = [
            format!("{pp}.conv1d.weight"),
            format!("{pp}.conv1d"),
            format!("{blk_prefix}.ple_conv1d.weight"),
            format!("{blk_prefix}.ple_conv1d"),
        ];

        let key_proj = load_linear_f32_candidates(store, device, &key_cands, quant, "ple_key")?;
        let value_proj =
            load_linear_f32_candidates(store, device, &val_cands, quant, "ple_value")?;
        let norm_key = read_unit_offset_norm_candidates(store, &nk_cands, "ple_norm_key")?;
        let norm_query = read_unit_offset_norm_candidates(store, &nq_cands, "ple_norm_query")?;
        let norm_conv = read_unit_offset_norm_candidates(store, &nc_cands, "ple_norm_conv")?;
        let conv_name = conv_cands
            .iter()
            .find(|name| store.contains(name))
            .ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "missing Qwen4 PLE conv1d tensor (tried: {})",
                    conv_cands.join(", ")
                ))
            })?;
        let (_, conv1d_weight) = store.read_f32(conv_name)?;

        let eos_token_id = arch.eos_token_ids.first().copied().unwrap_or(0);
        let ngram_size = arch.ngram_size.max(2);
        let heads_per_ngram = arch.heads_per_ngram.max(1);
        let ple_embed_dim = arch.ple_embed_dim.max(value_proj.in_dim());
        let head_dim = ple_embed_dim / ((ngram_size - 1) * heads_per_ngram).max(1);
        Ok(Self {
            layer_idx,
            hc_count: arch.hc_count.max(1),
            hidden_size: arch.hidden_size,
            ple_embed_dim,
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            conv_kernel: arch.ple_conv_kernel_size.max(1),
            conv_dilation: ngram_size,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            shards,
            shard_row_starts,
            row_cache: Mutex::new(PleRowLruCache::new(head_dim)),
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    fn compute_global_rows_for_token(
        &self,
        token_id: u32,
        prev_tokens: &mut [u32],
        out_rows: &mut Vec<usize>,
    ) {
        let eos = self.eos_token_id;
        let mut shifted = vec![eos; self.ngram_size];
        shifted[0] = token_id;
        let ctx_len = prev_tokens.len();
        let mut broken = false;
        for (shift, slot) in shifted.iter_mut().enumerate().skip(1) {
            if broken || shift > ctx_len {
                break;
            }
            let prev = prev_tokens[ctx_len - shift];
            if prev == eos {
                broken = true;
            } else {
                *slot = prev;
            }
        }
        if ctx_len > 0 {
            prev_tokens.copy_within(1.., 0);
            prev_tokens[ctx_len - 1] = token_id;
        }
        out_rows.clear();
        for ngram in 2..=self.ngram_size {
            let start_head = (ngram - 2) * self.heads_per_ngram;
            let mut mixed = i64::from(shifted[0]).wrapping_mul(self.layer_multipliers[0]);
            for (&tok_s, &mult) in shifted[1..ngram].iter().zip(&self.layer_multipliers[1..ngram]) {
                mixed ^= i64::from(tok_s).wrapping_mul(mult);
            }
            for offset_h in 0..self.heads_per_ngram {
                let head_idx = start_head + offset_h;
                let v_size = self.head_vocab_sizes[head_idx];
                let v_off = self.head_offsets[head_idx];
                out_rows.push((mixed.rem_euclid(v_size) + v_off) as usize);
            }
        }
    }

    #[inline]
    fn locate_shard(&self, global_row: usize) -> (usize, usize) {
        let shard_idx = match self.shard_row_starts.binary_search(&global_row) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        (shard_idx, global_row - self.shard_row_starts[shard_idx])
    }

    /// Looks up sharded N-gram PLE embeddings for `token_id` and updates `prev_tokens` in place.
    /// Uses a single lock acquisition for cache hits and shard-sorted disk reads for misses.
    pub(in crate::runtime::causal_lm) fn lookup_ngram_embed(
        &self,
        token_id: u32,
        prev_tokens: &mut [u32],
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram;
        let head_dim = self.ple_embed_dim / ngram_heads.max(1);
        let mut rows = Vec::with_capacity(ngram_heads);
        self.compute_global_rows_for_token(token_id, prev_tokens, &mut rows);

        let mut misses: Vec<(usize, usize, usize, usize)> = Vec::new();
        if let Ok(mut cache) = self.row_cache.lock() {
            for (head_idx, &global_row) in rows.iter().enumerate() {
                let dst = &mut out[head_idx * head_dim..(head_idx + 1) * head_dim];
                if !cache.get_into(global_row, dst) {
                    let (shard_idx, local_row) = self.locate_shard(global_row);
                    misses.push((shard_idx, local_row, global_row, head_idx));
                }
            }
        } else {
            for (head_idx, &global_row) in rows.iter().enumerate() {
                let (shard_idx, local_row) = self.locate_shard(global_row);
                misses.push((shard_idx, local_row, global_row, head_idx));
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        misses.sort_unstable_by_key(|&(s, r, _, _)| (s, r));
        for &(shard_idx, local_row, _, head_idx) in &misses {
            let dst = &mut out[head_idx * head_dim..(head_idx + 1) * head_dim];
            self.shards[shard_idx].read_row_into(local_row, dst)?;
        }
        if let Ok(mut cache) = self.row_cache.lock() {
            for &(_, _, global_row, head_idx) in &misses {
                let src = &out[head_idx * head_dim..(head_idx + 1) * head_dim];
                cache.insert(global_row, src);
            }
        }
        Ok(())
    }

    /// Batch lookup across a prefill chunk: deduplicates and sorts all missed n-gram rows by
    /// `(shard_idx, local_row)` so 128-shard 41GB PLE reads happen sequentially with a single
    /// cache check/insert roundtrip instead of random page-fault stalls.
    pub(in crate::runtime::causal_lm) fn lookup_ngram_embed_batch(
        &self,
        tokens: &[u32],
        prev_tokens: &mut [u32],
        out_batch: &mut [f32],
        row_stride: usize,
        col_offset: usize,
    ) -> Result<(), InferError> {
        let ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram;
        let head_dim = self.ple_embed_dim / ngram_heads.max(1);
        let mut all_reqs: Vec<(usize, usize, usize)> = Vec::with_capacity(tokens.len() * ngram_heads);
        let mut tok_rows = Vec::with_capacity(ngram_heads);
        for (t_idx, &tok) in tokens.iter().enumerate() {
            self.compute_global_rows_for_token(tok, prev_tokens, &mut tok_rows);
            for (head_idx, &global_row) in tok_rows.iter().enumerate() {
                all_reqs.push((t_idx, head_idx, global_row));
            }
        }

        // (shard_idx, local_row, global_row, t_idx, head_idx)
        let mut misses: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        if let Ok(mut cache) = self.row_cache.lock() {
            for &(t_idx, head_idx, global_row) in &all_reqs {
                let base = t_idx * row_stride + col_offset + head_idx * head_dim;
                let dst = &mut out_batch[base..base + head_dim];
                if !cache.get_into(global_row, dst) {
                    let (shard_idx, local_row) = self.locate_shard(global_row);
                    misses.push((shard_idx, local_row, global_row, t_idx, head_idx));
                }
            }
        } else {
            for &(t_idx, head_idx, global_row) in &all_reqs {
                let (shard_idx, local_row) = self.locate_shard(global_row);
                misses.push((shard_idx, local_row, global_row, t_idx, head_idx));
            }
        }
        if misses.is_empty() {
            return Ok(());
        }

        misses.sort_unstable_by_key(|&(s, r, _, _, _)| (s, r));
        let mut unique_rows: Vec<(usize, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < misses.len() {
            let (shard_idx, local_row, global_row, t0, h0) = misses[i];
            let base0 = t0 * row_stride + col_offset + h0 * head_dim;
            self.shards[shard_idx].read_row_into(local_row, &mut out_batch[base0..base0 + head_dim])?;
            unique_rows.push((global_row, t0, h0));
            let mut j = i + 1;
            while j < misses.len() && misses[j].2 == global_row {
                let (_, _, _, tj, hj) = misses[j];
                let basej = tj * row_stride + col_offset + hj * head_dim;
                if basej != base0 {
                    // Copy from the already-read first occurrence without re-reading disk.
                    let (src_start, dst_start) = (base0, basej);
                    out_batch.copy_within(src_start..src_start + head_dim, dst_start);
                }
                j += 1;
            }
            i = j;
        }

        if let Ok(mut cache) = self.row_cache.lock() {
            for (global_row, t0, h0) in unique_rows {
                let base0 = t0 * row_stride + col_offset + h0 * head_dim;
                cache.insert(global_row, &out_batch[base0..base0 + head_dim]);
            }
        }
        Ok(())
    }

    pub(in crate::runtime::causal_lm) fn apply_step(
        &self,
        device: &HalDevice,
        token_id: u32,
        eps: f32,
        state: &mut Qwen4PleState,
        hyper: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.hidden_size;
        let hc = self.hc_count;
        let hc_h = hc * h;
        let mut embeddings = vec![0.0f32; self.ple_embed_dim];
        self.lookup_ngram_embed(token_id, &mut state.prev_tokens, &mut embeddings)?;

        let mut key_raw = vec![0.0f32; hc_h];
        let mut key_normed = vec![0.0f32; hc_h];
        let mut query_normed = vec![0.0f32; hc_h];
        let mut value = vec![0.0f32; h];
        self.key_proj.forward_vec(device, &embeddings, &mut key_raw)?;
        self.value_proj.forward_vec(device, &embeddings, &mut value)?;
        grouped_rmsnorm_f32(device, &key_raw, &self.norm_key, h, eps, &mut key_normed)?;
        grouped_rmsnorm_f32(device, hyper, &self.norm_query, h, eps, &mut query_normed)?;

        let inv_sqrt_h = 1.0 / (h as f32).sqrt();
        let mut gated = vec![0.0f32; hc_h];
        for s in 0..hc {
            let base = s * h;
            let mut dot = 0.0f32;
            for d in 0..h {
                dot += key_normed[base + d] * query_normed[base + d];
            }
            let mut g = dot * inv_sqrt_h;
            g = g.abs().max(1e-6).sqrt() * g.signum();
            let sig = safe_sigmoid(g);
            for d in 0..h {
                gated[base + d] = sig * value[d];
            }
        }

        let mut gated_normed = vec![0.0f32; hc_h];
        grouped_rmsnorm_f32(device, &gated, &self.norm_conv, h, eps, &mut gated_normed)?;

        // Dilated depthwise causal conv1d + SiLU
        let k = self.conv_kernel;
        let dil = self.conv_dilation;
        let slen = state.state_len;
        let cur_idx = state.conv_cursor;
        for c in 0..hc_h {
            let w_base = c * k;
            let mut acc = self.conv1d_weight[w_base + k - 1] * gated_normed[c];
            for tap in 0..(k - 1) {
                let lag = (k - 1 - tap) * dil;
                let ring_pos = (cur_idx + slen - lag) % slen;
                acc += self.conv1d_weight[w_base + tap]
                    * state.conv_ring[ring_pos * state.hc_hidden + c];
            }
            hyper[c] += gated[c] + safe_silu(acc);
        }

        if slen > 0 {
            let dst = &mut state.conv_ring[cur_idx * state.hc_hidden..(cur_idx + 1) * state.hc_hidden];
            dst.copy_from_slice(&gated_normed);
            state.conv_cursor = (cur_idx + 1) % slen;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_ple_shadow_rollback_works() {
        let mut state = Qwen4PleState {
            prev_tokens: vec![1, 2],
            conv_ring: vec![0.5; 8],
            conv_cursor: 1,
            state_len: 2,
            hc_hidden: 4,
        };
        let shadow = state.capture_shadow();
        state.prev_tokens = vec![9, 10];
        state.conv_ring.fill(9.0);
        state.conv_cursor = 0;
        state.rollback_shadow(&shadow);
        assert_eq!(state.prev_tokens, vec![1, 2]);
        assert_eq!(state.conv_cursor, 1);
        assert!(state.conv_ring.iter().all(|&v| (v - 0.5).abs() < 1e-6));
    }
}
