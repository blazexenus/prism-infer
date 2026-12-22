//! L3 Unified Paged KV / SWA Ring / GDN Linear-Recurrence State Pool
//! (static pre-allocation, zero runtime malloc, volatile zero on sensitive release).

use std::collections::BTreeMap;

use prism_hal::HalDevice;

use crate::error::InferError;

/// Fixed Paged KV block size (tokens per physical block).
pub const KV_BLOCK_SIZE: usize = 16;
/// Default token interval for periodic GDN sparse anchor checkpoints.
pub const DEFAULT_GDN_ANCHOR_INTERVAL: usize = 2048;

pub mod paged;
pub use self::paged::{
    BlockTable, CowPrefixStats, GranulePagedKvAllocator, PagedKvLayout, PagedKvStats,
    ZERO_PADDING_BLOCK_ID, compute_prefix_block_hashes,
};
mod snapshot;
pub use self::snapshot::{kv_snapshot_allows_prefix_slice, slice_kv_snapshot_prefix};

/// Per-layer KV cache buffer for a single sequence slot (Full Attention or SWA ring).
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub seq_len: usize,
    pub max_seq_len: usize,
    pub kv_dim: usize,
    pub sliding_window: Option<usize>,
}

impl LayerKvCache {
    pub fn new(max_seq_len: usize, kv_dim: usize) -> Self {
        Self {
            k: vec![0.0; max_seq_len * kv_dim],
            v: vec![0.0; max_seq_len * kv_dim],
            seq_len: 0,
            max_seq_len,
            kv_dim,
            sliding_window: None,
        }
    }

    /// Allocates an SWA ring KV layer holding `ceil(window_tokens / 16)` physical blocks.
    pub fn new_sliding_window(max_seq_len: usize, kv_dim: usize, window_tokens: usize) -> Self {
        let window = window_tokens.max(1);
        let ring_slots = window.div_ceil(KV_BLOCK_SIZE).max(1) * KV_BLOCK_SIZE;
        Self {
            k: vec![0.0; ring_slots * kv_dim],
            v: vec![0.0; ring_slots * kv_dim],
            seq_len: 0,
            max_seq_len,
            kv_dim,
            sliding_window: Some(window),
        }
    }

    /// Validated constructor for an SWA ring KV layer.
    pub fn try_new_sliding_window(max_seq_len: usize, kv_dim: usize, window_tokens: usize) -> Result<Self, InferError> {
        if window_tokens == 0 || kv_dim == 0 {
            return Err(InferError::InvalidRequest("SWA window_tokens and kv_dim must be > 0".to_owned()));
        }
        Ok(Self::new_sliding_window(max_seq_len, kv_dim, window_tokens))
    }

    #[inline]
    fn slot_index(&self, pos: usize) -> usize {
        match self.sliding_window {
            Some(w) if w > 0 => pos % w,
            _ => pos,
        }
    }

    pub fn block_size(&self) -> usize {
        KV_BLOCK_SIZE
    }

    /// Number of 16-token physical blocks pre-allocated for this layer.
    pub fn allocated_blocks(&self) -> usize {
        if self.kv_dim == 0 {
            return match self.sliding_window {
                Some(w) => w.max(1).div_ceil(KV_BLOCK_SIZE),
                None => self.max_seq_len.div_ceil(KV_BLOCK_SIZE),
            };
        }
        let allocated_slots = self.k.len() / self.kv_dim;
        allocated_slots.div_ceil(KV_BLOCK_SIZE)
    }

    /// Number of 16-token physical blocks currently occupied by retained tokens.
    pub fn active_blocks(&self) -> usize {
        self.retained_tokens().div_ceil(KV_BLOCK_SIZE)
    }

    /// Bytes currently held by this layer's K and V buffers.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.k
            .len()
            .saturating_add(self.v.len())
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Number of free (inactive, safely shrinkable) 16-token blocks in this layer.
    ///
    /// Active SWA rings (`seq_len > 0`) report `0` free blocks because modulo indexing
    /// requires the full ring window until the sequence completes or is released.
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        if self.sliding_window.is_some() && self.seq_len > 0 {
            return 0;
        }
        self.allocated_blocks().saturating_sub(self.active_blocks())
    }

    /// Reclaims trailing inactive KV blocks down to `target_free_blocks`, returning real
    /// freed bytes. Active blocks serving in-flight tokens are NEVER evicted.
    pub fn shrink_free_blocks_to(&mut self, target_free_blocks: usize) -> usize {
        let free_before = self.free_block_count();
        if free_before <= target_free_blocks || self.kv_dim == 0 {
            return 0;
        }
        let before_bytes = self.used_bytes();
        if self.sliding_window.is_some() {
            // Only reachable when seq_len == 0: release full idle SWA ring when shrinking to 0.
            if target_free_blocks == 0 {
                self.k.fill(0.0);
                self.v.fill(0.0);
                self.k = Vec::new();
                self.v = Vec::new();
                return before_bytes;
            }
            return 0;
        }

        let keep_blocks = self.active_blocks().saturating_add(target_free_blocks);
        let new_max_seq = keep_blocks.saturating_mul(KV_BLOCK_SIZE).min(self.max_seq_len);
        let new_len = new_max_seq.saturating_mul(self.kv_dim);
        if new_len >= self.k.len() {
            return 0;
        }
        self.k[new_len..].fill(0.0);
        self.v[new_len..].fill(0.0);
        if new_len == 0 {
            self.k = Vec::new();
            self.v = Vec::new();
        } else {
            self.k.truncate(new_len);
            self.k.shrink_to_fit();
            self.v.truncate(new_len);
            self.v.shrink_to_fit();
        }
        self.max_seq_len = new_max_seq;
        before_bytes.saturating_sub(self.used_bytes())
    }

    /// Restores pre-allocated KV capacity up to `target_max_seq_len` after memory pressure recedes.
    pub fn restore_max_seq_len(&mut self, target_max_seq_len: usize) {
        if self.kv_dim == 0 {
            return;
        }
        if let Some(w) = self.sliding_window {
            self.max_seq_len = self.max_seq_len.max(target_max_seq_len);
            if self.k.is_empty() && target_max_seq_len > 0 {
                let ring_slots = w.max(1).div_ceil(KV_BLOCK_SIZE).max(1) * KV_BLOCK_SIZE;
                let needed = ring_slots.saturating_mul(self.kv_dim);
                self.k = vec![0.0; needed];
                self.v = vec![0.0; needed];
            }
            return;
        }
        if target_max_seq_len <= self.max_seq_len {
            return;
        }
        let needed = target_max_seq_len.saturating_mul(self.kv_dim);
        if self.k.len() < needed {
            self.k.resize(needed, 0.0);
        }
        if self.v.len() < needed {
            self.v.resize(needed, 0.0);
        }
        self.max_seq_len = target_max_seq_len;
    }

    /// Oldest logical token position still retained in this layer.
    pub fn window_start(&self) -> usize {
        self.sliding_window.map_or(0, |w| self.seq_len.saturating_sub(w))
    }

    /// Total logical tokens currently retained (capped by `sliding_window` in SWA mode).
    pub fn retained_tokens(&self) -> usize {
        self.sliding_window.map_or(self.seq_len, |w| self.seq_len.min(w))
    }

    pub fn append(&mut self, k_vec: &[f32], v_vec: &[f32]) -> Result<usize, InferError> {
        if self.seq_len >= self.max_seq_len {
            return Err(InferError::InvalidRequest(format!("KV cache full (max_seq_len={})", self.max_seq_len)));
        }
        if k_vec.len() != self.kv_dim || v_vec.len() != self.kv_dim {
            return Err(InferError::InvalidRequest("KV vector dim mismatch".to_owned()));
        }
        let pos = self.seq_len;
        let start = self.slot_index(pos) * self.kv_dim;
        self.k[start..start + self.kv_dim].copy_from_slice(k_vec);
        self.v[start..start + self.kv_dim].copy_from_slice(v_vec);
        self.seq_len += 1;
        Ok(pos)
    }

    pub fn key_at(&self, pos: usize) -> &[f32] {
        let start = self.slot_index(pos) * self.kv_dim;
        &self.k[start..start + self.kv_dim]
    }

    pub fn val_at(&self, pos: usize) -> &[f32] {
        let start = self.slot_index(pos) * self.kv_dim;
        &self.v[start..start + self.kv_dim]
    }

    /// Bounds- and window-checked key lookup; returns `None` for evicted SWA positions.
    pub fn try_key_at(&self, pos: usize) -> Option<&[f32]> {
        (pos < self.seq_len && pos >= self.window_start()).then(|| self.key_at(pos))
    }

    /// Bounds- and window-checked value lookup; returns `None` for evicted SWA positions.
    pub fn try_val_at(&self, pos: usize) -> Option<&[f32]> {
        (pos < self.seq_len && pos >= self.window_start()).then(|| self.val_at(pos))
    }

    pub fn secure_clear(&mut self, device: &HalDevice) {
        device.secure_zero_f32(&mut self.k);
        device.secure_zero_f32(&mut self.v);
        self.seq_len = 0;
    }

    pub fn reset_fast(&mut self) {
        self.seq_len = 0;
    }
}

/// Complete multi-layer sequence KV state (GQA / SWA KV; GDN recurrent state lives in `GdnLayerState`).
#[derive(Debug, Clone)]
pub struct SequenceKvState {
    pub layers: Vec<LayerKvCache>,
    pub no_disk_cache: bool,
}

impl SequenceKvState {
    pub fn allocate(
        num_layers: usize,
        max_seq_len: usize,
        kv_dim: usize,
        no_disk_cache: bool,
    ) -> Self {
        let layers = (0..num_layers).map(|_| LayerKvCache::new(max_seq_len, kv_dim)).collect();
        Self { layers, no_disk_cache }
    }

    /// Allocates a hybrid multi-layer sequence state with per-layer optional SWA windows.
    pub fn allocate_hybrid(
        max_seq_len: usize,
        kv_dim: usize,
        layer_windows: &[Option<usize>],
        no_disk_cache: bool,
    ) -> Self {
        let layers = layer_windows
            .iter()
            .map(|window| match window {
                Some(w) => LayerKvCache::new_sliding_window(max_seq_len, kv_dim, *w),
                None => LayerKvCache::new(max_seq_len, kv_dim),
            })
            .collect();
        Self { layers, no_disk_cache }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.iter().map(|l| l.seq_len).max().unwrap_or(0)
    }

    pub fn total_allocated_blocks(&self) -> usize {
        self.layers.iter().map(LayerKvCache::allocated_blocks).sum()
    }

    pub fn total_active_blocks(&self) -> usize {
        self.layers.iter().map(LayerKvCache::active_blocks).sum()
    }

    /// Total bytes currently held by all KV layer buffers in this sequence.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.layers.iter().map(LayerKvCache::used_bytes).sum()
    }

    /// Total free (inactive, safely shrinkable) 16-token blocks across all layers.
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.layers.iter().map(LayerKvCache::free_block_count).sum()
    }

    /// Shrinks inactive free blocks across layers down to `target_free_blocks`, returning
    /// real freed bytes while preserving all active sequence blocks untouched.
    pub fn shrink_free_blocks_to(&mut self, target_free_blocks: usize) -> usize {
        let current_free = self.free_block_count();
        if current_free <= target_free_blocks {
            return 0;
        }
        let mut to_reclaim = current_free - target_free_blocks;
        let mut freed_bytes = 0usize;
        for layer in &mut self.layers {
            if to_reclaim == 0 {
                break;
            }
            let layer_free = layer.free_block_count();
            if layer_free == 0 {
                continue;
            }
            let reclaim_here = layer_free.min(to_reclaim);
            let keep_here = layer_free - reclaim_here;
            freed_bytes = freed_bytes.saturating_add(layer.shrink_free_blocks_to(keep_here));
            let after_free = layer.free_block_count();
            to_reclaim = to_reclaim.saturating_sub(layer_free.saturating_sub(after_free));
        }
        freed_bytes
    }

    /// Restores pre-allocated layer capacity up to `target_max_seq_len` on pressure recovery.
    pub fn restore_max_seq_len(&mut self, target_max_seq_len: usize) {
        for layer in &mut self.layers {
            layer.restore_max_seq_len(target_max_seq_len);
        }
    }

    /// Exports a compact snapshot of active KV tokens `[0..tokens]` for Radix prefix caching.
    /// Correctly handles hybrid SWA + Global layers even when `tokens > sliding_window`.
    pub fn snapshot_prefix(&self, tokens: usize) -> Vec<f32> {
        snapshot::snapshot_sequence_prefix(&self.layers, tokens)
    }

    /// Restores a Radix KV snapshot into `[0..tokens]` without re-running prefill.
    /// Supports hybrid SWA ring layers when `tokens > sliding_window` by restoring the
    /// retained `[tokens - w .. tokens]` tail into its exact modulo ring slots.
    pub fn restore_prefix(&mut self, tokens: usize, snapshot: &[f32]) -> Result<(), InferError> {
        snapshot::restore_sequence_prefix(&mut self.layers, tokens, snapshot)
    }

    /// Securely zeroes all KV buffers when `no_disk_cache` is set.
    pub fn release(&mut self, device: &HalDevice) {
        if self.no_disk_cache {
            for layer in &mut self.layers {
                layer.secure_clear(device);
            }
        } else {
            for layer in &mut self.layers {
                layer.reset_fast();
            }
        }
    }
}

/// Dimension specification for a Gated DeltaNet (GDN) recurrent layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnLayerSpec {
    pub conv_dim: usize,
    pub conv_kernel: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
}

/// Per-layer Gated DeltaNet (GDN) recurrent state: short causal `conv1d` buffer + SSM matrix `S`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnLayerState {
    pub conv_state: Vec<f32>,
    pub ssm_state: Vec<f32>,
    pub conv_dim: usize,
    pub conv_kernel: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
}

impl GdnLayerState {
    pub fn new(
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
    ) -> Self {
        let conv_len = conv_dim.saturating_mul(conv_kernel);
        let ssm_len = num_v_heads.saturating_mul(k_head_dim).saturating_mul(v_head_dim);
        Self {
            conv_state: vec![0.0; conv_len],
            ssm_state: vec![0.0; ssm_len],
            conv_dim,
            conv_kernel,
            num_v_heads,
            k_head_dim,
            v_head_dim,
        }
    }

    pub fn from_spec(spec: GdnLayerSpec) -> Self {
        Self::new(spec.conv_dim, spec.conv_kernel, spec.num_v_heads, spec.k_head_dim, spec.v_head_dim)
    }

    pub fn total_elems(&self) -> usize {
        self.conv_state.len().saturating_add(self.ssm_state.len())
    }

    /// Volatile secure zeroing of both `conv_state` and `ssm_state`.
    pub fn secure_clear(&mut self, device: &HalDevice) {
        device.secure_zero_f32(&mut self.conv_state);
        device.secure_zero_f32(&mut self.ssm_state);
    }

    pub fn reset_fast(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }

    pub fn copy_from_state(&mut self, src: &Self) -> Result<(), InferError> {
        if self.conv_dim != src.conv_dim
            || self.conv_kernel != src.conv_kernel
            || self.num_v_heads != src.num_v_heads
            || self.k_head_dim != src.k_head_dim
            || self.v_head_dim != src.v_head_dim
            || self.conv_state.len() != src.conv_state.len()
            || self.ssm_state.len() != src.ssm_state.len()
        {
            return Err(InferError::InvalidArtifact("GDN anchor snapshot dimension mismatch".to_owned()));
        }
        self.conv_state.copy_from_slice(&src.conv_state);
        self.ssm_state.copy_from_slice(&src.ssm_state);
        Ok(())
    }
}

/// Boundary trigger for sparse GDN anchor checkpointing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GdnAnchorBoundary {
    SystemPromptEnd,
    TurnEnd,
    IntervalStep,
}

/// Sparse GDN checkpoint attached to a Radix prefix node (System / Turn / 2048-token boundaries).
#[derive(Debug, Clone)]
pub struct GdnAnchorSnapshot {
    pub token_pos: usize,
    pub boundary: GdnAnchorBoundary,
    pub layers: Vec<GdnLayerState>,
    pub no_disk_cache: bool,
    pub last_used_seq: u64,
}

impl GdnAnchorSnapshot {
    pub fn total_elems(&self) -> usize {
        self.layers.iter().map(GdnLayerState::total_elems).sum()
    }

    /// Volatile zeroing of all layer buffers inside this anchor snapshot.
    pub fn secure_zero(&mut self, device: &HalDevice) {
        for layer in &mut self.layers {
            layer.secure_clear(device);
        }
    }
}

/// Speculative MTP shadow checkpoint for atomic GDN recurrent state rollback.
#[derive(Debug, Clone)]
pub struct RecurrentShadowCheckpoint {
    pub token_pos: usize,
    pub layers: Vec<GdnLayerState>,
}

impl RecurrentShadowCheckpoint {
    pub fn secure_zero(&mut self, device: &HalDevice) {
        for layer in &mut self.layers {
            layer.secure_clear(device);
        }
        self.token_pos = 0;
    }
}

/// Dedicated per-sequence GDN recurrent slot (isolated from Paged KV blocks).
#[derive(Debug, Clone)]
pub struct RecurrentStateSlot {
    pub slot_id: usize,
    pub layers: Vec<GdnLayerState>,
    pub no_disk_cache: bool,
    pub token_pos: usize,
    pub anchor_interval_tokens: usize,
}

impl RecurrentStateSlot {
    pub fn new(slot_id: usize, num_gdn_layers: usize, spec: GdnLayerSpec, no_disk_cache: bool) -> Self {
        let layers = (0..num_gdn_layers).map(|_| GdnLayerState::from_spec(spec)).collect();
        Self {
            slot_id,
            layers,
            no_disk_cache,
            token_pos: 0,
            anchor_interval_tokens: DEFAULT_GDN_ANCHOR_INTERVAL,
        }
    }

    /// Determines whether an anchor checkpoint should be captured at `token_pos`.
    /// Never checkpoints at arbitrary 16-token KV block boundaries.
    pub fn should_capture_anchor(
        &self,
        token_pos: usize,
        explicit_boundary: Option<GdnAnchorBoundary>,
    ) -> Option<GdnAnchorBoundary> {
        match explicit_boundary {
            Some(GdnAnchorBoundary::SystemPromptEnd) => Some(GdnAnchorBoundary::SystemPromptEnd),
            Some(GdnAnchorBoundary::TurnEnd) => Some(GdnAnchorBoundary::TurnEnd),
            Some(GdnAnchorBoundary::IntervalStep) | None => {
                if token_pos > 0
                    && self.anchor_interval_tokens > 0
                    && token_pos.is_multiple_of(self.anchor_interval_tokens)
                {
                    Some(GdnAnchorBoundary::IntervalStep)
                } else {
                    None
                }
            }
        }
    }

    /// Captures a sparse GDN anchor snapshot at `token_pos`.
    pub fn capture_anchor(&self, token_pos: usize, boundary: GdnAnchorBoundary) -> GdnAnchorSnapshot {
        GdnAnchorSnapshot {
            token_pos,
            boundary,
            layers: self.layers.clone(),
            no_disk_cache: self.no_disk_cache,
            last_used_seq: 0,
        }
    }

    /// O(1) slice restoration from a sparse `GdnAnchorSnapshot` without re-allocating slot buffers.
    pub fn restore_anchor(&mut self, anchor: &GdnAnchorSnapshot) -> Result<usize, InferError> {
        if self.layers.len() != anchor.layers.len() {
            return Err(InferError::InvalidArtifact("GDN anchor layer count mismatch".to_owned()));
        }
        for (dst, src) in self.layers.iter_mut().zip(anchor.layers.iter()) {
            dst.copy_from_state(src)?;
        }
        self.token_pos = anchor.token_pos;
        Ok(anchor.token_pos)
    }

    /// Captures a pre-speculation shadow checkpoint for atomic MTP rollback.
    #[must_use]
    pub fn capture_shadow(&self) -> RecurrentShadowCheckpoint {
        RecurrentShadowCheckpoint {
            token_pos: self.token_pos,
            layers: self.layers.clone(),
        }
    }

    /// Atomically rolls back GDN recurrent state to a pre-speculation shadow checkpoint.
    pub fn rollback_shadow(&mut self, shadow: &RecurrentShadowCheckpoint) -> Result<(), InferError> {
        if self.layers.len() != shadow.layers.len() {
            return Err(InferError::InvalidArtifact(
                "GDN shadow checkpoint layer count mismatch".to_owned(),
            ));
        }
        for (dst, src) in self.layers.iter_mut().zip(shadow.layers.iter()) {
            dst.copy_from_state(src)?;
        }
        self.token_pos = shadow.token_pos;
        Ok(())
    }

    /// Releases this slot, performing HAL volatile zeroing when `no_disk_cache` is set.
    pub fn release(&mut self, device: &HalDevice) {
        for layer in &mut self.layers {
            if self.no_disk_cache {
                layer.secure_clear(device);
            } else {
                layer.reset_fast();
            }
        }
        self.token_pos = 0;
    }
}

/// Static pre-allocated pool of `RecurrentStateSlot`s (zero runtime `malloc`).
#[derive(Debug)]
pub struct RecurrentStatePool {
    slots: Vec<RecurrentStateSlot>,
    in_use: Vec<bool>,
    num_gdn_layers: usize,
    spec: GdnLayerSpec,
}

impl RecurrentStatePool {
    pub fn new(capacity: usize, num_gdn_layers: usize, spec: GdnLayerSpec) -> Self {
        let slots = (0..capacity)
            .map(|id| RecurrentStateSlot::new(id, num_gdn_layers, spec, false))
            .collect();
        Self {
            slots,
            in_use: vec![false; capacity],
            num_gdn_layers,
            spec,
        }
    }

    pub fn free_slots(&self) -> usize {
        self.in_use.iter().filter(|used| !**used).count()
    }

    /// Total bytes held across all recurrent slot buffers in this pool.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| {
                slot.layers
                    .iter()
                    .map(|l| l.total_elems().saturating_mul(std::mem::size_of::<f32>()))
                    .sum::<usize>()
            })
            .sum()
    }

    /// Count of idle slots that currently retain allocated backing buffers.
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.slots
            .iter()
            .zip(self.in_use.iter())
            .filter(|(slot, used)| !**used && !slot.layers.is_empty())
            .count()
    }

    /// Releases backing buffers of idle slots down to `target_free_slots`, returning real
    /// freed bytes. Active in-use slots are NEVER disturbed.
    pub fn shrink_free_blocks_to(&mut self, target_free_slots: usize) -> usize {
        let current_free = self.free_block_count();
        if current_free <= target_free_slots {
            return 0;
        }
        let mut to_reclaim = current_free - target_free_slots;
        let mut freed_bytes = 0usize;
        for (slot, used) in self.slots.iter_mut().zip(self.in_use.iter()) {
            if to_reclaim == 0 {
                break;
            }
            if *used || slot.layers.is_empty() {
                continue;
            }
            let slot_bytes: usize = slot
                .layers
                .iter()
                .map(|l| l.total_elems().saturating_mul(std::mem::size_of::<f32>()))
                .sum();
            slot.layers = Vec::new();
            slot.token_pos = 0;
            freed_bytes = freed_bytes.saturating_add(slot_bytes);
            to_reclaim -= 1;
        }
        freed_bytes
    }

    pub fn acquire(&mut self, no_disk_cache: bool) -> Option<&mut RecurrentStateSlot> {
        let idx = self.in_use.iter().position(|used| !*used)?;
        self.in_use[idx] = true;
        if self.slots[idx].layers.is_empty() && self.num_gdn_layers > 0 {
            self.slots[idx].layers = (0..self.num_gdn_layers)
                .map(|_| GdnLayerState::from_spec(self.spec))
                .collect();
        }
        self.slots[idx].no_disk_cache = no_disk_cache;
        self.slots[idx].token_pos = 0;
        Some(&mut self.slots[idx])
    }

    pub fn release(&mut self, slot_id: usize, device: &HalDevice) {
        if let Some(slot) = self.slots.get_mut(slot_id) {
            slot.release(device);
        }
        if let Some(flag) = self.in_use.get_mut(slot_id) {
            *flag = false;
        }
    }
}

#[derive(Debug, Clone)]
struct AnchoredEntry {
    prefix_tokens: Vec<u32>,
    snapshot: GdnAnchorSnapshot,
}

/// LRU-managed sparse GDN anchor store isolated by `(cache_salt, model_id)`.
#[derive(Debug)]
pub struct GdnAnchorStore {
    buckets: BTreeMap<(String, String), Vec<AnchoredEntry>>,
    max_snapshots: usize,
    total_snapshots: usize,
    tick: u64,
}

impl GdnAnchorStore {
    pub fn new(max_snapshots: usize) -> Self {
        Self { buckets: BTreeMap::new(), max_snapshots: max_snapshots.max(1), total_snapshots: 0, tick: 0 }
    }

    pub fn len(&self) -> usize {
        self.total_snapshots
    }

    pub fn is_empty(&self) -> bool {
        self.total_snapshots == 0
    }

    /// Stores a sparse anchor snapshot, evicting LRU entries and volatile-zeroing sensitive ones.
    pub fn insert_anchor(
        &mut self,
        cache_salt: &str,
        model_id: &str,
        prefix_tokens: Vec<u32>,
        mut snapshot: GdnAnchorSnapshot,
        device: &HalDevice,
    ) {
        if prefix_tokens.is_empty() {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        snapshot.last_used_seq = self.tick;

        let key = (cache_salt.to_owned(), model_id.to_owned());
        let bucket = self.buckets.entry(key).or_default();
        if let Some(existing) = bucket.iter_mut().find(|e| e.prefix_tokens == prefix_tokens) {
            if existing.snapshot.no_disk_cache {
                existing.snapshot.secure_zero(device);
            }
            existing.snapshot = snapshot;
            return;
        }
        bucket.push(AnchoredEntry { prefix_tokens, snapshot });
        self.total_snapshots = self.total_snapshots.saturating_add(1);

        while self.total_snapshots > self.max_snapshots {
            let oldest = self
                .buckets
                .iter()
                .flat_map(|(bkey, entries)| {
                    entries.iter().enumerate().map(move |(idx, e)| (bkey, idx, e.snapshot.last_used_seq))
                })
                .min_by_key(|(_, _, seq)| *seq)
                .map(|(bkey, idx, _)| (bkey.clone(), idx));
            let Some((evict_key, evict_idx)) = oldest else {
                break;
            };
            if let Some(entries) = self.buckets.get_mut(&evict_key) {
                let mut evicted = entries.swap_remove(evict_idx);
                self.total_snapshots = self.total_snapshots.saturating_sub(1);
                if evicted.snapshot.no_disk_cache {
                    evicted.snapshot.secure_zero(device);
                }
            }
        }
    }

    /// Finds the nearest cached ancestor anchor matching a prefix of `prompt_tokens`.
    pub fn find_nearest_ancestor(
        &mut self,
        cache_salt: &str,
        model_id: &str,
        prompt_tokens: &[u32],
    ) -> Option<&GdnAnchorSnapshot> {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        let key = (cache_salt.to_owned(), model_id.to_owned());
        let entries = self.buckets.get_mut(&key)?;
        let best_idx = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.prefix_tokens.len() <= prompt_tokens.len() && prompt_tokens.starts_with(&e.prefix_tokens))
            .max_by_key(|(_, e)| e.prefix_tokens.len())
            .map(|(idx, _)| idx)?;
        entries[best_idx].snapshot.last_used_seq = tick;
        Some(&entries[best_idx].snapshot)
    }

    /// Purges all anchors for `cache_salt`, volatile-zeroing any `no_disk_cache` entries.
    pub fn purge_salt(&mut self, cache_salt: &str, device: &HalDevice) {
        let keys: Vec<(String, String)> =
            self.buckets.keys().filter(|(s, _)| s == cache_salt).cloned().collect();
        for key in keys {
            if let Some(mut entries) = self.buckets.remove(&key) {
                for entry in &mut entries {
                    self.total_snapshots = self.total_snapshots.saturating_sub(1);
                    if entry.snapshot.no_disk_cache {
                        entry.snapshot.secure_zero(device);
                    }
                }
            }
        }
    }

    /// Total state buffer bytes currently retained across all sparse GDN anchors.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.buckets
            .values()
            .flat_map(|entries| entries.iter())
            .map(|e| e.snapshot.total_elems().saturating_mul(std::mem::size_of::<f32>()))
            .sum()
    }

    /// Evicts oldest-used GDN anchors until `used_bytes() <= target_bytes`, volatile-zeroing
    /// `no_disk_cache` entries and returning real freed bytes.
    pub fn shrink_to_budget_bytes(&mut self, target_bytes: usize, device: &HalDevice) -> usize {
        let before = self.used_bytes();
        let mut current = before;
        while current > target_bytes {
            let oldest = self
                .buckets
                .iter()
                .flat_map(|(bkey, entries)| {
                    entries
                        .iter()
                        .enumerate()
                        .map(move |(idx, e)| (bkey, idx, e.snapshot.last_used_seq))
                })
                .min_by_key(|(_, _, seq)| *seq)
                .map(|(bkey, idx, _)| (bkey.clone(), idx));
            let Some((evict_key, evict_idx)) = oldest else {
                break;
            };
            let Some(entries) = self.buckets.get_mut(&evict_key) else {
                break;
            };
            let mut evicted = entries.swap_remove(evict_idx);
            self.total_snapshots = self.total_snapshots.saturating_sub(1);
            let freed = evicted
                .snapshot
                .total_elems()
                .saturating_mul(std::mem::size_of::<f32>());
            if evicted.snapshot.no_disk_cache {
                evicted.snapshot.secure_zero(device);
            }
            current = current.saturating_sub(freed);
            if entries.is_empty() {
                self.buckets.remove(&evict_key);
            }
        }
        before.saturating_sub(self.used_bytes())
    }
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::*;

    #[test]
    fn kv_pool_shrink_free_blocks_preserves_active_tokens_and_reports_real_freed_bytes()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut seq = SequenceKvState::allocate(2, 64, 8, false);
        // 2 layers * 64 slots * 8 dims * 2 (K+V) * 4 bytes = 8192 bytes, 8 free blocks
        assert_eq!(seq.used_bytes(), 8192);
        assert_eq!(seq.free_block_count(), 8);

        // Append 17 tokens into both layers -> 2 active blocks per layer (32 token slots each)
        let k = vec![1.25f32; 8];
        let v = vec![2.50f32; 8];
        for step in 0..17 {
            let mut kt = k.clone();
            let mut vt = v.clone();
            kt[0] = step as f32;
            vt[0] = (step * 10) as f32;
            for layer in &mut seq.layers {
                layer.append(&kt, &vt)?;
            }
        }
        assert_eq!(seq.total_active_blocks(), 4);
        assert_eq!(seq.free_block_count(), 4);

        // Shrink down to 0 free blocks -> must keep all 4 active blocks and free exactly 4096 bytes
        let freed = seq.shrink_free_blocks_to(0);
        assert_eq!(freed, 4096);
        assert_eq!(seq.used_bytes(), 4096);
        assert_eq!(seq.free_block_count(), 0);
        assert_eq!(seq.total_active_blocks(), 4);

        // Verify active tokens are 100% intact and further shrink is a no-op (never evicts active!)
        assert_eq!(seq.shrink_free_blocks_to(0), 0);
        for layer in &seq.layers {
            assert_eq!(layer.seq_len, 17);
            for pos in 0..17 {
                assert_eq!(layer.try_key_at(pos).map(|s| s[0]), Some(pos as f32));
                assert_eq!(layer.try_val_at(pos).map(|s| s[0]), Some((pos * 10) as f32));
            }
        }

        // Restore capacity smoothly on pressure recovery
        seq.restore_max_seq_len(64);
        assert_eq!(seq.used_bytes(), 8192);
        assert_eq!(seq.free_block_count(), 4);
        Ok(())
    }

    #[test]
    fn swa_active_ring_is_protected_while_idle_swa_can_release_to_zero()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut active_swa = LayerKvCache::new_sliding_window(128, 4, 24);
        active_swa.append(&[1.0; 4], &[2.0; 4])?;
        assert_eq!(active_swa.free_block_count(), 0);
        assert_eq!(active_swa.shrink_free_blocks_to(0), 0);

        let mut idle_swa = LayerKvCache::new_sliding_window(128, 4, 24);
        let initial_bytes = idle_swa.used_bytes();
        assert!(initial_bytes > 0);
        assert_eq!(idle_swa.free_block_count(), 2);
        let freed = idle_swa.shrink_free_blocks_to(0);
        assert_eq!(freed, initial_bytes);
        assert_eq!(idle_swa.used_bytes(), 0);
        assert_eq!(idle_swa.free_block_count(), 0);

        idle_swa.restore_max_seq_len(128);
        assert_eq!(idle_swa.used_bytes(), initial_bytes);
        Ok(())
    }

    #[test]
    fn recurrent_state_pool_and_gdn_anchor_store_yield_only_inactive_or_oldest_entries()
    -> Result<(), Box<dyn std::error::Error>> {
        let spec = GdnLayerSpec {
            conv_dim: 4,
            conv_kernel: 2,
            num_v_heads: 2,
            k_head_dim: 4,
            v_head_dim: 4,
        };
        let mut rpool = RecurrentStatePool::new(3, 2, spec);
        let initial_bytes = rpool.used_bytes();
        assert_eq!(rpool.free_block_count(), 3);

        // Acquire slot 0 (active request)
        let active_id = rpool
            .acquire(false)
            .map(|s| s.slot_id)
            .unwrap_or_else(|| panic!("expected slot"));
        assert_eq!(active_id, 0);
        assert_eq!(rpool.free_block_count(), 2);

        // Shrink free idle slots to 0 -> frees 2 idle slots, NEVER touches active slot 0
        let freed = rpool.shrink_free_blocks_to(0);
        assert_eq!(freed, (initial_bytes * 2) / 3);
        assert_eq!(rpool.used_bytes(), initial_bytes / 3);
        assert_eq!(rpool.free_block_count(), 0);

        // Acquiring an idle shrunk slot lazily re-allocates its backing state
        let reacquired = rpool
            .acquire(false)
            .unwrap_or_else(|| panic!("expected lazy re-hydration of idle slot"));
        assert_eq!(reacquired.layers.len(), 2);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut anchors = GdnAnchorStore::new(4);
        let slot = RecurrentStateSlot::new(0, 1, spec, true);
        anchors.insert_anchor(
            "s1",
            "m1",
            vec![1],
            slot.capture_anchor(1, GdnAnchorBoundary::TurnEnd),
            &dev,
        );
        anchors.insert_anchor(
            "s1",
            "m1",
            vec![1, 2],
            slot.capture_anchor(2, GdnAnchorBoundary::TurnEnd),
            &dev,
        );
        let one_anchor_bytes = anchors.used_bytes() / 2;
        let anchor_freed = anchors.shrink_to_budget_bytes(one_anchor_bytes, &dev);
        assert_eq!(anchor_freed, one_anchor_bytes);
        assert_eq!(anchors.len(), 1);
        Ok(())
    }
}
