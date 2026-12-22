//! Unified Granule Pool Paged KV Allocator (`KV_BLOCK_SIZE = 16`).
//!
//! Pre-allocates a fixed physical block pool sized from [`GranulePool`], permanently reserves
//! `Block 0` as a read-only zero-padded dummy block, maintains per-sequence [`BlockTable`]s,
//! supports L2 pinned-RAM swap (`swap_out_to_pinned_ram` / `swap_in_from_pinned_ram`), L3 NVMe
//! spill/restore via [`crate::scheduler::nvme_kv::NvmeKvTierPool`], and enforces strict
//! `no_disk_cache = true` zero-disk + volatile `secure_zero` guarantees on swap/eviction/drop.

use std::collections::{BTreeMap, VecDeque};

use prism_hal::HalDevice;

use super::KV_BLOCK_SIZE;
use crate::error::InferError;
use crate::placement::arbitrator::GranulePool;

#[path = "paged_cow.rs"]
mod paged_cow;
#[path = "paged_tier.rs"]
mod paged_tier;

pub use self::paged_cow::{CowPrefixStats, compute_prefix_block_hashes};
#[cfg(test)]
#[path = "paged_tests.rs"]
mod tests;

/// Permanently reserved read-only zero-padded dummy block ID.
pub const ZERO_PADDING_BLOCK_ID: usize = 0;

/// Geometry and L2 pinned-RAM capacity configuration for [`GranulePagedKvAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvLayout {
    pub num_layers: usize,
    pub kv_dim: usize,
    pub max_pinned_blocks: usize,
}

impl PagedKvLayout {
    #[must_use]
    pub const fn new(num_layers: usize, kv_dim: usize, max_pinned_blocks: usize) -> Self {
        Self {
            num_layers,
            kv_dim,
            max_pinned_blocks,
        }
    }

    /// Number of `f32` elements (K + V across all layers) stored in a single 16-token block.
    pub fn block_floats(&self) -> Result<usize, InferError> {
        if self.num_layers == 0 || self.kv_dim == 0 {
            return Err(InferError::InvalidRequest(
                "PagedKvLayout requires num_layers > 0 and kv_dim > 0".to_owned(),
            ));
        }
        self.num_layers
            .checked_mul(KV_BLOCK_SIZE)
            .and_then(|v| v.checked_mul(self.kv_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| InferError::InvalidRequest("PagedKvLayout block_floats overflow".to_owned()))
    }

    /// Byte size of one physical KV block.
    pub fn block_bytes(&self) -> Result<usize, InferError> {
        self.block_floats()?
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| InferError::InvalidRequest("PagedKvLayout block_bytes overflow".to_owned()))
    }
}

/// Per-sequence logical-to-physical KV block mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockTable {
    pub request_id: u64,
    pub cache_salt: String,
    pub no_disk_cache: bool,
    pub num_tokens: usize,
    logical_to_physical: Vec<usize>,
}

impl BlockTable {
    /// Minimum physical blocks needed to hold `tokens` tokens.
    #[must_use]
    pub const fn required_blocks_for_tokens(tokens: usize) -> usize {
        tokens.div_ceil(KV_BLOCK_SIZE)
    }

    #[must_use]
    pub fn logical_blocks(&self) -> usize {
        self.logical_to_physical.len()
    }

    #[must_use]
    pub fn physical_blocks(&self) -> &[usize] {
        &self.logical_to_physical
    }

    /// Maps a logical block index to its physical block ID (`>= 1`).
    #[must_use]
    pub fn physical_block(&self, logical_idx: usize) -> Option<usize> {
        self.logical_to_physical.get(logical_idx).copied()
    }

    /// Resolves a token position to `(physical_block_id, offset_within_block)`.
    #[must_use]
    pub fn physical_for_token(&self, token_pos: usize) -> Option<(usize, usize)> {
        if token_pos >= self.num_tokens {
            return None;
        }
        self.physical_block(token_pos / KV_BLOCK_SIZE)
            .map(|phys| (phys, token_pos % KV_BLOCK_SIZE))
    }

    /// Returns a fixed-length block table slice padded with [`ZERO_PADDING_BLOCK_ID`].
    #[must_use]
    pub fn padded_blocks(&self, total_slots: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(total_slots);
        let take = self.logical_to_physical.len().min(total_slots);
        out.extend_from_slice(&self.logical_to_physical[..take]);
        out.resize(total_slots, ZERO_PADDING_BLOCK_ID);
        out
    }
}

/// Point-in-time accounting snapshot of [`GranulePagedKvAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvStats {
    pub total_blocks: usize,
    pub total_writable_blocks: usize,
    pub effective_writable_blocks: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
    pub pinned_used_blocks: usize,
    pub pinned_free_blocks: usize,
    pub nvme_spilled_blocks: usize,
    pub block_bytes: usize,
}

#[derive(Debug, Clone)]
pub(super) struct SwappedPinnedSeq {
    cache_salt: String,
    no_disk_cache: bool,
    num_tokens: usize,
    blocks: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub(super) struct SpilledNvmeSeq {
    cache_salt: String,
    num_tokens: usize,
    block_hashes: Vec<[u8; 32]>,
}

/// Fixed-size pre-allocated paged KV allocator backed by [`GranulePool`] budgets.
pub struct GranulePagedKvAllocator {
    layout: PagedKvLayout,
    pub(super) block_floats: usize,
    block_bytes: usize,
    pub(super) blocks: Vec<Vec<f32>>,
    pub(super) allocated: Vec<bool>,
    pub(super) ref_counts: Vec<u32>,
    pub(super) prefix_index: BTreeMap<(String, [u8; 32]), usize>,
    pub(super) physical_prefix_keys: Vec<Option<(String, [u8; 32])>>,
    pub(super) device_resident: bool,
    pub(super) cow_copies_total: u64,
    pub(super) cow_prefix_hits_total: u64,
    free_list: VecDeque<usize>,
    effective_writable_blocks: usize,
    pub(super) sequences: BTreeMap<u64, BlockTable>,
    pub(super) swapped_pinned: BTreeMap<u64, SwappedPinnedSeq>,
    pub(super) pinned_used_blocks: usize,
    pub(super) spilled_nvme: BTreeMap<u64, SpilledNvmeSeq>,
    pub(super) device: HalDevice,
}

impl GranulePagedKvAllocator {
    /// Creates an allocator whose fixed physical pool is sized from `pool.max_total_bytes()`.
    pub fn from_granule_pool(
        pool: &GranulePool,
        layout: PagedKvLayout,
        device: HalDevice,
    ) -> Result<Self, InferError> {
        let block_bytes = layout.block_bytes()?;
        let total_blocks = usize::try_from(pool.max_total_bytes() / (block_bytes as u64))
            .unwrap_or(usize::MAX);
        let effective = Self::ceiling_writable_from_pool(pool, block_bytes, total_blocks);
        let mut alloc = Self::with_total_blocks(total_blocks, layout, device)?;
        alloc.effective_writable_blocks = effective;
        Ok(alloc)
    }

    /// Creates an allocator with an explicit pre-allocated physical block count (`>= 2`, including `Block 0`).
    pub fn with_total_blocks(
        total_blocks: usize,
        layout: PagedKvLayout,
        device: HalDevice,
    ) -> Result<Self, InferError> {
        Self::init_pool(total_blocks, layout, device, false)
    }

    /// Creates a metadata-tracked device-resident allocator (for GPU Paged KV pools) with real
    /// geometry and zero duplicate host `f32` block allocation unless host writes occur.
    pub fn with_device_resident_blocks(
        total_blocks: usize,
        layout: PagedKvLayout,
        device: HalDevice,
    ) -> Result<Self, InferError> {
        Self::init_pool(total_blocks, layout, device, true)
    }

    fn init_pool(
        total_blocks: usize,
        layout: PagedKvLayout,
        device: HalDevice,
        device_resident: bool,
    ) -> Result<Self, InferError> {
        if total_blocks < 2 {
            return Err(InferError::InvalidRequest(
                "GranulePagedKvAllocator requires at least 2 physical blocks (Block 0 + >= 1 writable)"
                    .to_owned(),
            ));
        }
        let block_floats = layout.block_floats()?;
        let block_bytes = layout.block_bytes()?;
        let blocks = if device_resident {
            vec![Vec::new(); total_blocks]
        } else {
            (0..total_blocks).map(|_| vec![0.0_f32; block_floats]).collect()
        };
        let mut allocated = vec![false; total_blocks];
        allocated[ZERO_PADDING_BLOCK_ID] = true;
        Ok(Self {
            layout,
            block_floats,
            block_bytes,
            blocks,
            allocated,
            ref_counts: vec![0; total_blocks],
            prefix_index: BTreeMap::new(),
            physical_prefix_keys: vec![None; total_blocks],
            device_resident,
            cow_copies_total: 0,
            cow_prefix_hits_total: 0,
            free_list: (1..total_blocks).collect(),
            effective_writable_blocks: total_blocks - 1,
            sequences: BTreeMap::new(),
            swapped_pinned: BTreeMap::new(),
            pinned_used_blocks: 0,
            spilled_nvme: BTreeMap::new(),
            device,
        })
    }

    fn ceiling_writable_from_pool(pool: &GranulePool, block_bytes: usize, total_blocks: usize) -> usize {
        let kv_granules = pool
            .effective_ceiling_granules()
            .saturating_sub(pool.moe_granules());
        let ceiling_blocks =
            usize::try_from(pool.bytes_for_granules(kv_granules) / (block_bytes as u64))
                .unwrap_or(usize::MAX);
        ceiling_blocks.saturating_sub(1).min(total_blocks.saturating_sub(1))
    }

    /// Updates the writable block ceiling to reflect [`GranulePool`] pressure changes.
    pub fn apply_granule_pool_ceiling(&mut self, pool: &GranulePool) {
        self.effective_writable_blocks =
            Self::ceiling_writable_from_pool(pool, self.block_bytes, self.blocks.len());
    }

    #[must_use]
    pub const fn layout(&self) -> PagedKvLayout {
        self.layout
    }

    #[must_use]
    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[must_use]
    pub fn total_writable_blocks(&self) -> usize {
        self.blocks.len().saturating_sub(1)
    }

    #[must_use]
    pub const fn effective_writable_blocks(&self) -> usize {
        self.effective_writable_blocks
    }

    #[must_use]
    pub fn used_blocks(&self) -> usize {
        self.total_writable_blocks().saturating_sub(self.free_list.len())
    }

    /// Writable physical blocks currently available within the active pressure ceiling.
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.effective_writable_blocks.saturating_sub(self.used_blocks())
    }

    /// Physical blocks exceeding `effective_writable_blocks` after a pressure shrink.
    #[must_use]
    pub fn overage_blocks(&self) -> usize {
        self.used_blocks().saturating_sub(self.effective_writable_blocks)
    }

    #[must_use]
    pub fn available_pinned_blocks(&self) -> usize {
        self.layout.max_pinned_blocks.saturating_sub(self.pinned_used_blocks)
    }

    #[must_use]
    pub fn stats(&self) -> PagedKvStats {
        let nvme_spilled_blocks = self.spilled_nvme.values().map(|s| s.block_hashes.len()).sum();
        PagedKvStats {
            total_blocks: self.blocks.len(),
            total_writable_blocks: self.total_writable_blocks(),
            effective_writable_blocks: self.effective_writable_blocks,
            used_blocks: self.used_blocks(),
            free_blocks: self.free_block_count(),
            pinned_used_blocks: self.pinned_used_blocks,
            pinned_free_blocks: self.available_pinned_blocks(),
            nvme_spilled_blocks,
            block_bytes: self.block_bytes,
        }
    }

    /// Read-only view of the permanently zero-padded `Block 0` sentinel.
    #[must_use]
    pub fn zero_padding_block(&self) -> &[f32] {
        &self.blocks[ZERO_PADDING_BLOCK_ID]
    }

    /// Read-only view of any physical block (including `Block 0`).
    pub fn read_block(&self, physical_block_id: usize) -> Result<&[f32], InferError> {
        self.blocks
            .get(physical_block_id)
            .map(Vec::as_slice)
            .ok_or_else(|| InferError::InvalidRequest("physical block ID out of range".to_owned()))
    }

    /// Mutable access to a writable physical block; rejects `Block 0` permanently.
    pub fn write_block_mut(&mut self, physical_block_id: usize) -> Result<&mut [f32], InferError> {
        if physical_block_id == ZERO_PADDING_BLOCK_ID {
            return Err(InferError::InvalidRequest(
                "Block 0 is permanently reserved read-only zero-padding sentinel".to_owned(),
            ));
        }
        if !self.allocated.get(physical_block_id).copied().unwrap_or(false) {
            return Err(InferError::InvalidRequest(
                "cannot write to unallocated physical block".to_owned(),
            ));
        }
        if self.device_resident && self.blocks[physical_block_id].is_empty() {
            self.blocks[physical_block_id].resize(self.block_floats, 0.0);
        }
        Ok(&mut self.blocks[physical_block_id])
    }

    pub(super) fn alloc_physical_block(&mut self) -> Result<usize, InferError> {
        if self.free_block_count() == 0 {
            return Err(InferError::TooManyRequests("paged KV physical block pool exhausted".to_owned()));
        }
        while let Some(id) = self.free_list.pop_front() {
            if id != ZERO_PADDING_BLOCK_ID && !self.allocated[id] {
                self.allocated[id] = true;
                self.ref_counts[id] = 1;
                return Ok(id);
            }
        }
        Err(InferError::TooManyRequests("paged KV physical block pool exhausted".to_owned()))
    }

    pub(super) fn alloc_n_blocks(
        &mut self,
        count: usize,
        secure_zero_on_rollback: bool,
    ) -> Result<Vec<usize>, InferError> {
        if count > self.free_block_count() {
            return Err(InferError::TooManyRequests(format!(
                "insufficient KV blocks: need {count}, free {}",
                self.free_block_count()
            )));
        }
        let mut phys = Vec::with_capacity(count);
        for _ in 0..count {
            match self.alloc_physical_block() {
                Ok(id) => phys.push(id),
                Err(err) => {
                    for id in phys {
                        let _ = self.free_physical_block(id, secure_zero_on_rollback);
                    }
                    return Err(err);
                }
            }
        }
        Ok(phys)
    }

    pub(super) fn free_physical_block_ref(
        &mut self,
        block_id: usize,
        secure_zero: bool,
    ) -> Result<bool, InferError> {
        if block_id == ZERO_PADDING_BLOCK_ID {
            return Err(InferError::InvalidRequest(
                "Block 0 is permanently reserved and cannot be freed".to_owned(),
            ));
        }
        if block_id >= self.blocks.len() || !self.allocated[block_id] {
            return Err(InferError::InvalidRequest("invalid or unallocated physical KV block".to_owned()));
        }
        self.ref_counts[block_id] = self.ref_counts[block_id].saturating_sub(1);
        if self.ref_counts[block_id] > 0 {
            return Ok(false);
        }
        self.evict_physical_prefix_key(block_id);
        if secure_zero && !self.blocks[block_id].is_empty() {
            self.device.secure_zero_f32(&mut self.blocks[block_id]);
        }
        self.allocated[block_id] = false;
        self.free_list.push_back(block_id);
        Ok(true)
    }

    pub(super) fn free_physical_block(&mut self, block_id: usize, secure_zero: bool) -> Result<(), InferError> {
        self.free_physical_block_ref(block_id, secure_zero).map(|_| ())
    }

    /// Allocates a new sequence `BlockTable` with capacity for `initial_tokens`.
    pub fn allocate_sequence(
        &mut self,
        request_id: u64,
        cache_salt: impl Into<String>,
        initial_tokens: usize,
        no_disk_cache: bool,
    ) -> Result<&BlockTable, InferError> {
        if self.sequences.contains_key(&request_id)
            || self.swapped_pinned.contains_key(&request_id)
            || self.spilled_nvme.contains_key(&request_id)
        {
            return Err(InferError::InvalidRequest(format!(
                "sequence {request_id} already exists in paged KV pool"
            )));
        }
        let needed = BlockTable::required_blocks_for_tokens(initial_tokens);
        let phys = self.alloc_n_blocks(needed, no_disk_cache)?;
        self.sequences.insert(
            request_id,
            BlockTable {
                request_id,
                cache_salt: cache_salt.into(),
                no_disk_cache,
                num_tokens: initial_tokens,
                logical_to_physical: phys,
            },
        );
        self.sequences
            .get(&request_id)
            .ok_or_else(|| InferError::InvalidRequest("sequence missing after insert".to_owned()))
    }

    #[must_use]
    pub fn sequence_block_table(&self, request_id: u64) -> Option<&BlockTable> {
        self.sequences.get(&request_id)
    }

    /// Ensures physical blocks are allocated to hold `target_tokens` and updates `num_tokens`.
    pub fn ensure_tokens_capacity(&mut self, request_id: u64, target_tokens: usize) -> Result<usize, InferError> {
        let (current_blocks, no_disk_cache) = {
            let table = self.sequences.get(&request_id).ok_or_else(|| {
                InferError::InvalidRequest(format!("unknown resident sequence {request_id}"))
            })?;
            (table.logical_to_physical.len(), table.no_disk_cache)
        };
        let extra = BlockTable::required_blocks_for_tokens(target_tokens).saturating_sub(current_blocks);
        let newly = self.alloc_n_blocks(extra, no_disk_cache)?;
        if let Some(table) = self.sequences.get_mut(&request_id) {
            table.logical_to_physical.extend(newly);
            table.num_tokens = table.num_tokens.max(target_tokens);
        }
        Ok(extra)
    }

    fn slot_offsets(&self, layer_idx: usize, offset_in_block: usize) -> Result<(usize, usize), InferError> {
        if layer_idx >= self.layout.num_layers || offset_in_block >= KV_BLOCK_SIZE {
            return Err(InferError::InvalidRequest("KV layer or block slot out of range".to_owned()));
        }
        let half_layer = KV_BLOCK_SIZE * self.layout.kv_dim;
        let layer_base = layer_idx * half_layer * 2;
        Ok((
            layer_base + offset_in_block * self.layout.kv_dim,
            layer_base + half_layer + offset_in_block * self.layout.kv_dim,
        ))
    }

    /// Writes K/V vectors for `(layer_idx, token_pos)` into the mapped physical block.
    pub fn write_token_kv(
        &mut self,
        request_id: u64,
        layer_idx: usize,
        token_pos: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> Result<(), InferError> {
        if k_vec.len() != self.layout.kv_dim || v_vec.len() != self.layout.kv_dim {
            return Err(InferError::InvalidRequest("KV vector dim mismatch".to_owned()));
        }
        let (_, offset) = self
            .sequences
            .get(&request_id)
            .and_then(|t| t.physical_for_token(token_pos))
            .ok_or_else(|| InferError::InvalidRequest("token_pos out of sequence range".to_owned()))?;
        let phys_id = self.cow_ensure_writable(request_id, token_pos / KV_BLOCK_SIZE)?;
        let (k_off, v_off) = self.slot_offsets(layer_idx, offset)?;
        let dim = self.layout.kv_dim;
        let blk = self.write_block_mut(phys_id)?;
        blk[k_off..k_off + dim].copy_from_slice(k_vec);
        blk[v_off..v_off + dim].copy_from_slice(v_vec);
        Ok(())
    }

    /// Reads K/V slices for `(layer_idx, token_pos)` from the mapped physical block.
    pub fn read_token_kv(
        &self,
        request_id: u64,
        layer_idx: usize,
        token_pos: usize,
    ) -> Result<(&[f32], &[f32]), InferError> {
        let (phys_id, offset) = self
            .sequences
            .get(&request_id)
            .and_then(|t| t.physical_for_token(token_pos))
            .ok_or_else(|| InferError::InvalidRequest("token_pos out of sequence range".to_owned()))?;
        let (k_off, v_off) = self.slot_offsets(layer_idx, offset)?;
        let dim = self.layout.kv_dim;
        let blk = self.read_block(phys_id)?;
        Ok((&blk[k_off..k_off + dim], &blk[v_off..v_off + dim]))
    }

    /// Releases a sequence from resident, L2 pinned, or L3 spilled state; returns freed physical blocks.
    pub fn release_sequence(&mut self, request_id: u64) -> usize {
        let mut freed = 0usize;
        if let Some(table) = self.sequences.remove(&request_id) {
            for phys_id in table.logical_to_physical {
                if self
                    .free_physical_block_ref(phys_id, table.no_disk_cache)
                    .unwrap_or(false)
                {
                    freed += 1;
                }
            }
        }
        if let Some(mut pinned) = self.swapped_pinned.remove(&request_id) {
            self.pinned_used_blocks = self.pinned_used_blocks.saturating_sub(pinned.blocks.len());
            if pinned.no_disk_cache {
                for blk in &mut pinned.blocks {
                    self.device.secure_zero_f32(blk);
                }
            }
        }
        self.spilled_nvme.remove(&request_id);
        freed
    }
}

impl Drop for GranulePagedKvAllocator {
    fn drop(&mut self) {
        let ids: Vec<u64> = self
            .sequences
            .iter()
            .filter(|(_, t)| t.no_disk_cache)
            .map(|(id, _)| *id)
            .chain(
                self.swapped_pinned
                    .iter()
                    .filter(|(_, s)| s.no_disk_cache)
                    .map(|(id, _)| *id),
            )
            .collect();
        for id in ids {
            let _ = self.release_sequence(id);
        }
    }
}
