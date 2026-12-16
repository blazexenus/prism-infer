//! Engram N-gram O(1) Conditional Memory with context-aware gating and shadow rollback.

use std::sync::Arc;

use half::f16;
use prism_hal::{HalDevice, ReadOnlyMmap};
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::prism_pack::{O1LookupTable, O1TableKind};
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{load_linear_f32, safe_sigmoid, safe_silu};

const DEFAULT_ENGRAM_NGRAM_SIZE: usize = 4;
const DEFAULT_HEADS_PER_ORDER: usize = 2;
const HASH_MIX_A: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_MIX_B: u64 = 0xBF58_476D_1CE4_E5B9;
const HASH_MIX_C: u64 = 0x94D0_49BB_1331_11EB;

/// Configuration for an [`EngramLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngramConfig {
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub ngram_size: usize,
    pub heads_per_order: usize,
    pub table_dim: usize,
    pub conv_kernel_size: usize,
    pub conv_dilation: usize,
    pub pad_token_id: u32,
    pub rms_norm_eps: f32,
}

impl EngramConfig {
    /// Builds an [`EngramConfig`] from [`ModelArchConfig`] for `layer_idx`.
    pub fn from_arch(
        arch: &ModelArchConfig,
        layer_idx: usize,
        heads_per_order: usize,
        conv_kernel_size: usize,
    ) -> Result<Self, InferError> {
        if arch.hidden_size == 0 || arch.engram_table_dim == 0 {
            return Err(InferError::InvalidRequest(
                "EngramConfig requires hidden_size > 0 and engram_table_dim > 0".to_owned(),
            ));
        }
        let ngram_size = if arch.engram_ngram_size == 0 {
            DEFAULT_ENGRAM_NGRAM_SIZE
        } else {
            arch.engram_ngram_size.max(2)
        };
        let heads = heads_per_order.max(1);
        let total_heads = (ngram_size - 1) * heads;
        if !arch.engram_table_dim.is_multiple_of(total_heads) {
            return Err(InferError::InvalidRequest(format!(
                "engram_table_dim {} must be divisible by total_heads {total_heads}",
                arch.engram_table_dim
            )));
        }
        let pad_token_id = arch
            .bos_token_id
            .or_else(|| arch.eos_token_ids.first().copied())
            .unwrap_or(0);
        Ok(Self {
            layer_idx,
            hidden_size: arch.hidden_size,
            ngram_size,
            heads_per_order: heads,
            table_dim: arch.engram_table_dim,
            conv_kernel_size,
            conv_dilation: ngram_size,
            pad_token_id,
            rms_norm_eps: arch.rms_norm_eps,
        })
    }

    #[must_use]
    pub const fn total_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_order
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.table_dim / self.total_heads()
    }
}

/// Backing storage for O(1) resident Engram embedding lookup without disk seeks.
pub enum O1ByteBacking {
    Host(Vec<u8>),
    Mmap(Arc<ReadOnlyMmap>),
}

impl O1ByteBacking {
    #[must_use]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Host(buf) => buf.as_slice(),
            Self::Mmap(mmap) => mmap.as_slice(),
        }
    }
}

/// Host-resident or [`O1LookupTable`]-indexed embedding table for O(1) retrieval.
pub enum EngramTable {
    FlatHost { rows: usize, row_dim: usize, data: Vec<f32> },
    O1Indexed { lookup: O1LookupTable, row_dim: usize, backing: O1ByteBacking },
}

impl EngramTable {
    /// Creates a flat host-resident embedding table of shape `[rows, row_dim]`.
    pub fn from_flat(rows: usize, row_dim: usize, data: Vec<f32>) -> Result<Self, InferError> {
        if rows == 0 || row_dim == 0 || data.len() != rows * row_dim {
            return Err(InferError::InvalidRequest("EngramTable flat dimensions mismatch".to_owned()));
        }
        Ok(Self::FlatHost { rows, row_dim, data })
    }

    /// Creates an [`O1LookupTable`]-indexed resident embedding table with zero disk seek.
    pub fn from_o1_lookup(lookup: O1LookupTable, row_dim: usize, backing: O1ByteBacking) -> Result<Self, InferError> {
        if row_dim == 0 {
            return Err(InferError::InvalidRequest("EngramTable row_dim must be > 0".to_owned()));
        }
        Ok(Self::O1Indexed { lookup, row_dim, backing })
    }

    #[must_use]
    pub const fn row_dim(&self) -> usize {
        match self {
            Self::FlatHost { row_dim, .. } | Self::O1Indexed { row_dim, .. } => *row_dim,
        }
    }

    /// Reads one head row `slot_id` into `out` in O(1) without any disk seek.
    pub fn lookup_row_into(&self, slot_id: usize, out: &mut [f32]) -> Result<(), InferError> {
        match self {
            Self::FlatHost { rows, row_dim, data } => {
                if slot_id >= *rows || out.len() != *row_dim {
                    return Err(InferError::InvalidArtifact(format!(
                        "Engram flat slot {slot_id} out of bounds for [{rows}x{row_dim}]"
                    )));
                }
                let start = slot_id * *row_dim;
                out.copy_from_slice(&data[start..start + *row_dim]);
                Ok(())
            }
            Self::O1Indexed { lookup, row_dim, backing } => {
                if out.len() != *row_dim {
                    return Err(InferError::InvalidRequest(format!("Engram O(1) out len {} != {row_dim}", out.len())));
                }
                let key = u32::try_from(slot_id)
                    .map_err(|_| InferError::InvalidRequest("Engram slot_id exceeds u32".to_owned()))?;
                let span = lookup
                    .get(O1TableKind::Engram, key)
                    .ok_or_else(|| InferError::InvalidArtifact(format!("missing Engram O1 slot {key}")))?;
                let start = usize::try_from(span.file_offset)
                    .map_err(|_| InferError::InvalidArtifact("Engram O(1) offset overflow".to_owned()))?;
                let len = usize::try_from(span.byte_len)
                    .map_err(|_| InferError::InvalidArtifact("Engram O(1) span length overflow".to_owned()))?;
                let bytes = backing.as_slice();
                let end = start
                    .checked_add(len)
                    .filter(|&e| e <= bytes.len())
                    .ok_or_else(|| InferError::InvalidArtifact("Engram O(1) span out of bounds".to_owned()))?;
                decode_row_bytes(&bytes[start..end], *row_dim, out)
            }
        }
    }
}

fn decode_row_bytes(raw: &[u8], row_dim: usize, out: &mut [f32]) -> Result<(), InferError> {
    if raw.len() == row_dim * 4 {
        for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
            *dst = f32::from_le_bytes(b);
        }
        return Ok(());
    }
    if raw.len() == row_dim * 2 {
        for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
            *dst = f16::from_le_bytes(b).to_f32();
        }
        return Ok(());
    }
    Err(InferError::InvalidArtifact(format!(
        "Engram O(1) row byte len {} does not match f32/f16 row_dim {row_dim}",
        raw.len()
    )))
}

/// Snapshot of [`EngramRequestState`] for exact speculative-decoding rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramShadow {
    prev_tokens: Vec<u32>,
    conv_ring: Vec<f32>,
    conv_cursor: usize,
    steps_processed: usize,
}

/// Per-request mutable token-window and conv-ring state for [`EngramLayer`].
#[derive(Debug, Clone)]
pub struct EngramRequestState {
    prev_tokens: Vec<u32>,
    conv_ring: Vec<f32>,
    conv_cursor: usize,
    conv_state_len: usize,
    hidden_size: usize,
    steps_processed: usize,
}

impl EngramRequestState {
    /// Allocates fresh request state sized for `layer`.
    #[must_use]
    pub fn new(layer: &EngramLayer) -> Self {
        let context_len = layer.config.ngram_size.saturating_sub(1);
        let conv_state_len = layer.config.conv_kernel_size.saturating_sub(1) * layer.config.conv_dilation;
        Self {
            prev_tokens: vec![layer.config.pad_token_id; context_len],
            conv_ring: vec![0.0_f32; conv_state_len * layer.config.hidden_size],
            conv_cursor: 0,
            conv_state_len,
            hidden_size: layer.config.hidden_size,
            steps_processed: 0,
        }
    }

    #[must_use]
    pub fn prev_tokens(&self) -> &[u32] {
        &self.prev_tokens
    }

    #[must_use]
    pub const fn steps_processed(&self) -> usize {
        self.steps_processed
    }

    /// Captures an exact snapshot before speculative draft verification.
    #[must_use]
    pub fn capture_shadow(&self) -> EngramShadow {
        EngramShadow {
            prev_tokens: self.prev_tokens.clone(),
            conv_ring: self.conv_ring.clone(),
            conv_cursor: self.conv_cursor,
            steps_processed: self.steps_processed,
        }
    }

    /// Restores the exact rolling N-gram window and conv buffer from `shadow`.
    pub fn rollback_shadow(&mut self, shadow: &EngramShadow) -> Result<(), InferError> {
        if self.prev_tokens.len() != shadow.prev_tokens.len()
            || self.conv_ring.len() != shadow.conv_ring.len()
        {
            return Err(InferError::InvalidRequest(
                "EngramShadow dimension mismatch during rollback".to_owned(),
            ));
        }
        self.prev_tokens.copy_from_slice(&shadow.prev_tokens);
        self.conv_ring.copy_from_slice(&shadow.conv_ring);
        self.conv_cursor = shadow.conv_cursor;
        self.steps_processed = shadow.steps_processed;
        Ok(())
    }
}

/// Hash bucket layout and prime multipliers for deterministic N-gram indexing.
#[derive(Debug, Clone)]
pub struct EngramHashLayout {
    pub head_vocab_sizes: Vec<usize>,
    pub head_offsets: Vec<usize>,
    pub multipliers: Vec<u64>,
}

/// Projection and RMSNorm weights for [`EngramLayer`].
pub struct EngramProjections {
    pub key_proj: LinearLayer,
    pub value_proj: LinearLayer,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub conv: Option<EngramConvSmoother>,
}

/// Optional causal depthwise conv1d smoother attached to [`EngramLayer`].
pub struct EngramConvSmoother {
    pub norm_conv: Vec<f32>,
    pub conv1d_weight: Vec<f32>,
}

/// Engram 4-gram O(1) Conditional Memory layer.
pub struct EngramLayer {
    config: EngramConfig,
    table: EngramTable,
    layout: EngramHashLayout,
    projections: EngramProjections,
}

impl EngramLayer {
    /// Constructs an [`EngramLayer`] from explicit components and validates dimensions.
    pub fn new(
        config: EngramConfig,
        table: EngramTable,
        layout: EngramHashLayout,
        projections: EngramProjections,
    ) -> Result<Self, InferError> {
        let total_heads = config.total_heads();
        if table.row_dim() != config.head_dim() {
            return Err(InferError::InvalidRequest(format!(
                "EngramTable row_dim {} != head_dim {}",
                table.row_dim(),
                config.head_dim()
            )));
        }
        if layout.head_vocab_sizes.len() != total_heads
            || layout.head_offsets.len() != total_heads
            || layout.head_vocab_sizes.contains(&0)
        {
            return Err(InferError::InvalidRequest(
                "Engram head_vocab_sizes / head_offsets mismatch".to_owned(),
            ));
        }
        if layout.multipliers.len() < config.ngram_size {
            return Err(InferError::InvalidRequest(
                "Engram multipliers shorter than ngram_size".to_owned(),
            ));
        }
        if projections.key_proj.in_dim() != config.table_dim
            || projections.key_proj.out_dim() != config.hidden_size
            || projections.value_proj.in_dim() != config.table_dim
            || projections.value_proj.out_dim() != config.hidden_size
            || projections.norm_key.len() != config.hidden_size
            || projections.norm_query.len() != config.hidden_size
        {
            return Err(InferError::InvalidRequest(
                "Engram projection or RMSNorm dimension mismatch".to_owned(),
            ));
        }
        if let Some(c) = &projections.conv
            && (config.conv_kernel_size < 2
                || c.norm_conv.len() != config.hidden_size
                || c.conv1d_weight.len() != config.hidden_size * config.conv_kernel_size)
        {
            return Err(InferError::InvalidRequest(
                "Engram conv smoother dimension mismatch".to_owned(),
            ));
        }
        Ok(Self {
            config,
            table,
            layout,
            projections,
        })
    }

    /// Generates deterministic odd 64-bit prime multipliers for N-gram positions `0..ngram_size`.
    #[must_use]
    pub fn default_multipliers(layer_idx: usize, ngram_size: usize) -> Vec<u64> {
        (0..ngram_size)
            .map(|pos| {
                let mut z = HASH_MIX_A
                    .wrapping_add((layer_idx as u64).wrapping_mul(HASH_MIX_B))
                    .wrapping_add((pos as u64 + 1).wrapping_mul(HASH_MIX_C));
                z = (z ^ (z >> 30)).wrapping_mul(HASH_MIX_B);
                z = (z ^ (z >> 27)).wrapping_mul(HASH_MIX_C);
                (z ^ (z >> 31)) | 1
            })
            .collect()
    }

    /// Attempts to load an [`EngramLayer`] under `prefix` from [`SafeTensorsStore`].
    pub fn try_load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        layer_idx: usize,
        prefix: &str,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        let embed_name = format!("{prefix}.engram.embedding.weight");
        if !store.contains(&embed_name) {
            return Ok(None);
        }
        let (emb_shape, emb_data) = store.read_f32(&embed_name)?;
        if emb_shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                "expected 2D Engram embedding '{embed_name}', got {emb_shape:?}"
            )));
        }
        let heads_per_order = DEFAULT_HEADS_PER_ORDER;
        let conv_kernel = if store.contains(&format!("{prefix}.engram.conv1d.weight")) {
            let (c_shape, _) = store.read_f32(&format!("{prefix}.engram.conv1d.weight"))?;
            *c_shape.last().unwrap_or(&0)
        } else {
            0
        };
        let config = EngramConfig::from_arch(arch, layer_idx, heads_per_order, conv_kernel)?;
        let table = EngramTable::from_flat(emb_shape[0], emb_shape[1], emb_data)?;
        let total_heads = config.total_heads();
        let per_head_rows = (emb_shape[0] / total_heads).max(1);
        let head_vocab_sizes = vec![per_head_rows; total_heads];
        let head_offsets = (0..total_heads).map(|i| i * per_head_rows).collect();
        let multipliers = Self::default_multipliers(layer_idx, config.ngram_size);
        let key_proj = load_linear_f32(store, device, &format!("{prefix}.engram.key_proj"), quant)?;
        let value_proj =
            load_linear_f32(store, device, &format!("{prefix}.engram.value_proj"), quant)?;
        let (_, norm_key) = store.read_f32(&format!("{prefix}.engram.norm_key.weight"))?;
        let (_, norm_query) = store.read_f32(&format!("{prefix}.engram.norm_query.weight"))?;
        let conv = if conv_kernel >= 2 {
            let (_, norm_conv) = store.read_f32(&format!("{prefix}.engram.norm_conv.weight"))?;
            let (_, conv1d_weight) = store.read_f32(&format!("{prefix}.engram.conv1d.weight"))?;
            Some(EngramConvSmoother {
                norm_conv,
                conv1d_weight,
            })
        } else {
            None
        };
        Self::new(
            config,
            table,
            EngramHashLayout {
                head_vocab_sizes,
                head_offsets,
                multipliers,
            },
            EngramProjections {
                key_proj,
                value_proj,
                norm_key,
                norm_query,
                conv,
            },
        )
        .map(Some)
    }

    #[must_use]
    pub const fn config(&self) -> EngramConfig {
        self.config
    }

    /// Computes deterministic multi-head N-gram slot indices for `(token_id, prev_tokens)`.
    #[must_use]
    pub fn compute_ngram_slots(&self, token_id: u32, prev_tokens: &[u32]) -> Vec<usize> {
        let n_max = self.config.ngram_size;
        let mut window = vec![self.config.pad_token_id; n_max];
        window[0] = token_id;
        let hist_len = prev_tokens.len();
        for shift in 1..n_max {
            if shift <= hist_len {
                window[shift] = prev_tokens[hist_len - shift];
            }
        }
        let mut slots = Vec::with_capacity(self.config.total_heads());
        for order in 2..=n_max {
            let start_head = (order - 2) * self.config.heads_per_order;
            let mut mixed = HASH_MIX_A.wrapping_add((order as u64).wrapping_mul(HASH_MIX_C));
            for (&tok, &mult) in window[..order].iter().zip(&self.layout.multipliers[..order]) {
                mixed = (mixed ^ u64::from(tok).wrapping_mul(mult)).wrapping_mul(HASH_MIX_B);
                mixed ^= mixed >> 30;
            }
            for head_off in 0..self.config.heads_per_order {
                let head_idx = start_head + head_off;
                let h = mixed
                    .wrapping_add(((head_off as u64) + 1).wrapping_mul(HASH_MIX_C))
                    .wrapping_mul(HASH_MIX_A);
                let bucket =
                    ((h ^ (h >> 29)) % (self.layout.head_vocab_sizes[head_idx] as u64)) as usize;
                slots.push(self.layout.head_offsets[head_idx] + bucket);
            }
        }
        slots
    }

    /// Performs O(1) multi-head N-gram embedding lookup without mutating request state.
    pub fn lookup_embedding(
        &self,
        token_id: u32,
        prev_tokens: &[u32],
        out: &mut [f32],
    ) -> Result<(), InferError> {
        if out.len() != self.config.table_dim {
            return Err(InferError::InvalidRequest(format!(
                "Engram lookup out len {} != {}",
                out.len(),
                self.config.table_dim
            )));
        }
        let head_dim = self.config.head_dim();
        let slots = self.compute_ngram_slots(token_id, prev_tokens);
        for (head_idx, slot) in slots.into_iter().enumerate() {
            let dst = &mut out[head_idx * head_dim..(head_idx + 1) * head_dim];
            self.table.lookup_row_into(slot, dst)?;
        }
        Ok(())
    }

    /// Runs one Engram conditional-memory step, fusing gated memory into `hidden` and advancing `state`.
    pub fn forward_step(
        &self,
        device: &HalDevice,
        token_id: u32,
        state: &mut EngramRequestState,
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.config.hidden_size;
        if hidden.len() != h {
            return Err(InferError::InvalidRequest(format!(
                "Engram hidden len {} != {h}",
                hidden.len()
            )));
        }
        let mut embed = vec![0.0_f32; self.config.table_dim];
        self.lookup_embedding(token_id, &state.prev_tokens, &mut embed)?;

        let mut key_raw = vec![0.0_f32; h];
        let mut value = vec![0.0_f32; h];
        self.projections.key_proj.forward_vec(device, &embed, &mut key_raw)?;
        self.projections.value_proj.forward_vec(device, &embed, &mut value)?;

        let mut key_normed = vec![0.0_f32; h];
        let mut query_normed = vec![0.0_f32; h];
        device.rmsnorm_f32(&key_raw, &self.projections.norm_key, self.config.rms_norm_eps, &mut key_normed)?;
        device.rmsnorm_f32(hidden, &self.projections.norm_query, self.config.rms_norm_eps, &mut query_normed)?;

        let dot: f32 = key_normed.iter().zip(query_normed.iter()).map(|(&k, &q)| k * q).sum();
        let gate = safe_sigmoid(dot / (h as f32).sqrt());
        let gated: Vec<f32> = value.iter().map(|&v| gate * v).collect();

        if let Some(conv) = &self.projections.conv {
            self.apply_conv_smoothing(device, &gated, conv, state, hidden)?;
        } else {
            for (dst, &g) in hidden.iter_mut().zip(gated.iter()) {
                *dst += g;
            }
        }

        let ctx_len = state.prev_tokens.len();
        if ctx_len > 0 {
            state.prev_tokens.copy_within(1.., 0);
            state.prev_tokens[ctx_len - 1] = token_id;
        }
        state.steps_processed += 1;
        Ok(())
    }

    fn apply_conv_smoothing(
        &self,
        device: &HalDevice,
        gated: &[f32],
        conv: &EngramConvSmoother,
        state: &mut EngramRequestState,
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.config.hidden_size;
        let k = self.config.conv_kernel_size;
        let dil = self.config.conv_dilation;
        let slen = state.conv_state_len;
        let mut gated_normed = vec![0.0_f32; h];
        device.rmsnorm_f32(gated, &conv.norm_conv, self.config.rms_norm_eps, &mut gated_normed)?;

        let cur_idx = state.conv_cursor;
        for c in 0..h {
            let w_base = c * k;
            let mut acc = conv.conv1d_weight[w_base + k - 1] * gated_normed[c];
            if slen > 0 {
                for tap in 0..(k - 1) {
                    let lag = (k - 1 - tap) * dil;
                    let ring_pos = (cur_idx + slen - (lag % slen)) % slen;
                    acc += conv.conv1d_weight[w_base + tap]
                        * state.conv_ring[ring_pos * state.hidden_size + c];
                }
            }
            hidden[c] += gated[c] + safe_silu(acc);
        }
        if slen > 0 {
            let dst = &mut state.conv_ring[cur_idx * h..(cur_idx + 1) * h];
            dst.copy_from_slice(&gated_normed);
            state.conv_cursor = (cur_idx + 1) % slen;
        }
        Ok(())
    }
}
