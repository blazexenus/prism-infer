//! GPU <-> L2 Pinned RAM <-> L3 NVMe block-level Metal KV slot eviction and restoration
//! backed by [`GranulePagedKvAllocator`].

use prism_hal::HalDevice;
use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::scheduler::kv_pool::{
    GranulePagedKvAllocator, KV_BLOCK_SIZE, PagedKvLayout,
};
use crate::scheduler::nvme_kv::NvmeKvTierPool;

const DEFAULT_MAX_SWAP_SESSIONS: usize = 32;
const DEFAULT_SWAP_POOL_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const MIN_SWAP_POOL_BLOCKS: usize = 8;
const MAX_SWAP_POOL_BLOCKS: usize = 512;

/// Backing tier holding an evicted Metal GPU KV slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalSwapTier {
    L2PinnedRam,
    L3Nvme,
}

/// Metadata describing an evicted Metal KV slot stored in L2 Pinned RAM or L3 NVMe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwappedMetalSlotMeta {
    pub request_id: u64,
    pub cache_salt: String,
    pub tokens: Vec<u32>,
    pub block_tokens: u32,
    pub num_blocks: usize,
    pub kv_block_bytes: usize,
    pub no_disk_cache: bool,
    pub tier: MetalSwapTier,
    pub disk_write_bytes: u64,
    pub last_used_seq: u64,
}

/// Inputs for [`evict_metal_slot_to_l2_l3`].
pub struct EvictMetalSlotArgs<'a> {
    pub graph: &'a MetalCausalGraph,
    pub device: &'a HalDevice,
    pub slot_idx: u32,
    pub request_id: u64,
    pub cache_salt: &'a str,
    pub tokens: &'a [u32],
    pub no_disk_cache: bool,
    pub prefer_l3_nvme: bool,
    pub paged_kv: &'a mut GranulePagedKvAllocator,
    pub nvme: Option<&'a NvmeKvTierPool>,
}

/// Inputs for [`MetalSlotSwapPool::evict_slot_tracked`].
pub struct EvictSlotArgs<'a> {
    pub graph: &'a MetalCausalGraph,
    pub device: &'a HalDevice,
    pub slot_idx: u32,
    pub cache_salt: &'a str,
    pub tokens: &'a [u32],
    pub no_disk_cache: bool,
    pub nvme: Option<&'a NvmeKvTierPool>,
}

/// Inputs for [`restore_metal_slot_from_l2_l3`].
pub struct RestoreMetalSlotArgs<'a> {
    pub graph: &'a MetalCausalGraph,
    pub device: &'a HalDevice,
    pub target_slot_idx: u32,
    pub meta: &'a SwappedMetalSlotMeta,
    pub paged_kv: &'a mut GranulePagedKvAllocator,
    pub nvme: Option<&'a NvmeKvTierPool>,
}

fn pack_bytes_into_f32_block(src: &[u8], dst: &mut [f32]) {
    dst.fill(0.0);
    let (chunks, rem) = src.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        dst[idx] = f32::from_bits(u32::from_le_bytes(*chunk));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        dst[chunks.len()] = f32::from_bits(u32::from_le_bytes(tail));
    }
}

fn unpack_f32_block_into_bytes(src: &[f32], dst: &mut [u8]) {
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        chunk.copy_from_slice(&src[idx].to_bits().to_le_bytes());
    }
    if !rem.is_empty() {
        let tail = src[chunks.len()].to_bits().to_le_bytes();
        rem.copy_from_slice(&tail[..rem.len()]);
    }
}

/// Evicts a Metal GPU KV slot to L2 Pinned RAM or L3 NVMe through [`GranulePagedKvAllocator`].
///
/// Respects `no_disk_cache = true` (zero bytes on disk + volatile `secure_zero`).
pub fn evict_metal_slot_to_l2_l3(
    args: EvictMetalSlotArgs<'_>,
) -> Result<SwappedMetalSlotMeta, InferError> {
    let EvictMetalSlotArgs {
        graph,
        device,
        slot_idx,
        request_id,
        cache_salt,
        tokens,
        no_disk_cache,
        prefer_l3_nvme,
        paged_kv,
        nvme,
    } = args;
    if tokens.is_empty() {
        return Err(InferError::InvalidRequest(
            "cannot evict empty Metal KV slot".to_owned(),
        ));
    }
    let block_tokens = KV_BLOCK_SIZE as u32;
    let metal_blk_bytes = graph.kv_block_bytes(block_tokens)?;
    if metal_blk_bytes == 0 {
        graph.reset_kv_slot(slot_idx, no_disk_cache)?;
        return Ok(SwappedMetalSlotMeta {
            request_id,
            cache_salt: cache_salt.to_owned(),
            tokens: tokens.to_vec(),
            block_tokens,
            num_blocks: 0,
            kv_block_bytes: 0,
            no_disk_cache,
            tier: MetalSwapTier::L2PinnedRam,
            disk_write_bytes: 0,
            last_used_seq: 0,
        });
    }
    let paged_blk_bytes = paged_kv.layout().block_bytes()?;
    if paged_blk_bytes < metal_blk_bytes {
        return Err(InferError::InvalidRequest(format!(
            "paged_kv block_bytes ({paged_blk_bytes}) < Metal kv_block_bytes ({metal_blk_bytes})"
        )));
    }
    let max_blocks = graph.max_seq_len() / KV_BLOCK_SIZE;
    let ceil_blocks = tokens.len().div_ceil(KV_BLOCK_SIZE).min(max_blocks);
    let full_blocks = (tokens.len() / KV_BLOCK_SIZE).min(max_blocks);
    if ceil_blocks == 0 {
        return Err(InferError::InvalidRequest(
            "Metal max_seq_len smaller than KV_BLOCK_SIZE".to_owned(),
        ));
    }

    let mut export_buf = vec![0u8; ceil_blocks * metal_blk_bytes];
    let ceil_indices: Vec<u32> = (0..ceil_blocks as u32).collect();
    let (num_blocks, stored_len) =
        match graph.export_kv_blocks(slot_idx, block_tokens, &ceil_indices, &mut export_buf) {
            Ok(()) => (ceil_blocks, tokens.len().min(ceil_blocks * KV_BLOCK_SIZE)),
            Err(err) => {
                if full_blocks > 0 && full_blocks < ceil_blocks {
                    export_buf.truncate(full_blocks * metal_blk_bytes);
                    let full_indices: Vec<u32> = (0..full_blocks as u32).collect();
                    graph.export_kv_blocks(slot_idx, block_tokens, &full_indices, &mut export_buf)?;
                    (full_blocks, full_blocks * KV_BLOCK_SIZE)
                } else {
                    if no_disk_cache {
                        device.secure_zero_bytes(&mut export_buf);
                        let _ = graph.reset_kv_slot(slot_idx, true);
                    }
                    return Err(err.into());
                }
            }
        };

    graph.reset_kv_slot(slot_idx, no_disk_cache)?;
    paged_kv.allocate_sequence(request_id, cache_salt, stored_len, no_disk_cache)?;
    let phys_blocks: Vec<usize> = paged_kv
        .sequence_block_table(request_id)
        .ok_or_else(|| InferError::InvalidRequest("missing allocated paged block table".to_owned()))?
        .physical_blocks()
        .to_vec();
    if phys_blocks.len() != num_blocks {
        paged_kv.release_sequence(request_id);
        if no_disk_cache {
            device.secure_zero_bytes(&mut export_buf);
        }
        return Err(InferError::InvalidRequest(
            "paged KV block count mismatch during Metal slot eviction".to_owned(),
        ));
    }
    for (b_idx, &phys_id) in phys_blocks.iter().enumerate() {
        let src = &export_buf[b_idx * metal_blk_bytes..(b_idx + 1) * metal_blk_bytes];
        let dst = paged_kv.write_block_mut(phys_id)?;
        pack_bytes_into_f32_block(src, dst);
    }
    if no_disk_cache {
        device.secure_zero_bytes(&mut export_buf);
    }

    let (tier, spilled_blocks) =
        spill_resident_to_tier(paged_kv, request_id, no_disk_cache, prefer_l3_nvme, nvme)?;
    let disk_write_bytes = if tier == MetalSwapTier::L3Nvme && !no_disk_cache {
        (spilled_blocks as u64).saturating_mul(paged_blk_bytes as u64)
    } else {
        0
    };
    Ok(SwappedMetalSlotMeta {
        request_id,
        cache_salt: cache_salt.to_owned(),
        tokens: tokens[..stored_len].to_vec(),
        block_tokens,
        num_blocks,
        kv_block_bytes: metal_blk_bytes,
        no_disk_cache,
        tier,
        disk_write_bytes,
        last_used_seq: 0,
    })
}

fn spill_resident_to_tier(
    paged_kv: &mut GranulePagedKvAllocator,
    request_id: u64,
    no_disk_cache: bool,
    prefer_l3_nvme: bool,
    nvme: Option<&NvmeKvTierPool>,
) -> Result<(MetalSwapTier, usize), InferError> {
    if prefer_l3_nvme {
        if let Some(nvme_pool) = nvme {
            match paged_kv.spill_sequence_to_nvme(request_id, nvme_pool) {
                Ok(blocks) => return Ok((MetalSwapTier::L3Nvme, blocks)),
                Err(err) => {
                    paged_kv.release_sequence(request_id);
                    return Err(err);
                }
            }
        }
        if no_disk_cache {
            paged_kv.release_sequence(request_id);
            return Err(InferError::InvalidRequest(
                "L3 NVMe spill denied by no_disk_cache hard lock".to_owned(),
            ));
        }
    }
    match paged_kv.swap_out_to_pinned_ram(request_id) {
        Ok(_) => Ok((MetalSwapTier::L2PinnedRam, 0)),
        Err(InferError::TooManyRequests(_)) if !no_disk_cache => {
            if let Some(nvme_pool) = nvme {
                match paged_kv.spill_sequence_to_nvme(request_id, nvme_pool) {
                    Ok(blocks) => Ok((MetalSwapTier::L3Nvme, blocks)),
                    Err(err) => {
                        paged_kv.release_sequence(request_id);
                        Err(err)
                    }
                }
            } else {
                paged_kv.release_sequence(request_id);
                Err(InferError::TooManyRequests(
                    "L2 pinned RAM full and no L3 NVMe pool attached".to_owned(),
                ))
            }
        }
        Err(err) => {
            paged_kv.release_sequence(request_id);
            Err(err)
        }
    }
}

/// Restores an evicted Metal KV slot from L2 Pinned RAM or L3 NVMe back into `target_slot_idx`.
pub fn restore_metal_slot_from_l2_l3(args: RestoreMetalSlotArgs<'_>) -> Result<usize, InferError> {
    let RestoreMetalSlotArgs {
        graph,
        device,
        target_slot_idx,
        meta,
        paged_kv,
        nvme,
    } = args;
    if meta.num_blocks == 0 || meta.kv_block_bytes == 0 {
        graph.reset_kv_slot(target_slot_idx, meta.no_disk_cache)?;
        return Ok(meta.tokens.len());
    }
    match meta.tier {
        MetalSwapTier::L2PinnedRam => {
            paged_kv.swap_in_from_pinned_ram(meta.request_id)?;
        }
        MetalSwapTier::L3Nvme => {
            let nvme_pool = nvme.ok_or_else(|| {
                InferError::InvalidRequest("missing NvmeKvTierPool to restore L3 Metal slot".to_owned())
            })?;
            paged_kv.restore_sequence_from_nvme(meta.request_id, nvme_pool)?;
        }
    }
    let phys_blocks: Vec<usize> = paged_kv
        .sequence_block_table(meta.request_id)
        .ok_or_else(|| InferError::InvalidRequest("missing restored paged block table".to_owned()))?
        .physical_blocks()
        .to_vec();
    if phys_blocks.len() != meta.num_blocks {
        paged_kv.release_sequence(meta.request_id);
        return Err(InferError::InvalidArtifact(
            "restored paged KV block count mismatch".to_owned(),
        ));
    }
    let mut import_buf = vec![0u8; meta.num_blocks * meta.kv_block_bytes];
    for (b_idx, &phys_id) in phys_blocks.iter().enumerate() {
        let src = paged_kv.read_block(phys_id)?;
        let dst = &mut import_buf[b_idx * meta.kv_block_bytes..(b_idx + 1) * meta.kv_block_bytes];
        unpack_f32_block_into_bytes(src, dst);
    }
    paged_kv.release_sequence(meta.request_id);

    let indices: Vec<u32> = (0..meta.num_blocks as u32).collect();
    graph.reset_kv_slot(target_slot_idx, meta.no_disk_cache)?;
    let res = graph.import_kv_blocks(target_slot_idx, meta.block_tokens, &indices, &import_buf);
    if meta.no_disk_cache {
        device.secure_zero_bytes(&mut import_buf);
    }
    res?;
    Ok(meta.tokens.len())
}

/// Model-scoped L2/L3 slot swap manager backed by [`GranulePagedKvAllocator`].
pub struct MetalSlotSwapPool {
    paged_kv: Option<GranulePagedKvAllocator>,
    entries: Vec<SwappedMetalSlotMeta>,
    next_request_id: u64,
    tick: u64,
}

impl MetalSlotSwapPool {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            paged_kv: None,
            entries: Vec::new(),
            next_request_id: 1,
            tick: 0,
        }
    }

    fn ensure_allocator(
        &mut self,
        graph: &MetalCausalGraph,
        device: &HalDevice,
    ) -> Result<&mut GranulePagedKvAllocator, InferError> {
        if self.paged_kv.is_none() {
            let blk_bytes = graph.kv_block_bytes(KV_BLOCK_SIZE as u32)?.max(128);
            let floats_needed = blk_bytes.div_ceil(std::mem::size_of::<f32>());
            let kv_dim = floats_needed.div_ceil(2 * KV_BLOCK_SIZE).max(1);
            let max_blocks_by_budget = (DEFAULT_SWAP_POOL_BUDGET_BYTES / blk_bytes)
                .clamp(MIN_SWAP_POOL_BLOCKS, MAX_SWAP_POOL_BLOCKS);
            let min_needed = (graph.max_seq_len() / KV_BLOCK_SIZE).max(1) + 2;
            let total_blocks = max_blocks_by_budget.max(min_needed).min(MAX_SWAP_POOL_BLOCKS);
            let layout = PagedKvLayout::new(1, kv_dim, total_blocks);
            let alloc = GranulePagedKvAllocator::with_total_blocks(total_blocks, layout, device.clone())?;
            self.paged_kv = Some(alloc);
        }
        self.paged_kv
            .as_mut()
            .ok_or_else(|| InferError::InvalidRequest("paged KV allocator missing".to_owned()))
    }

    #[must_use]
    pub fn entries(&self) -> &[SwappedMetalSlotMeta] {
        &self.entries
    }

    pub fn evict_slot(
        &mut self,
        graph: &MetalCausalGraph,
        device: &HalDevice,
        slot_idx: u32,
        cache_salt: &str,
        tokens: &[u32],
        nvme: Option<&NvmeKvTierPool>,
    ) -> Result<(), InferError> {
        self.evict_slot_tracked(EvictSlotArgs {
            graph,
            device,
            slot_idx,
            cache_salt,
            tokens,
            no_disk_cache: false,
            nvme,
        })
        .map(|_| ())
    }

    /// Evicts a Metal slot to L2 pinned RAM or L3 NVMe and returns exact L3 NVMe bytes written
    /// (`0` when `no_disk_cache` is true or evicted to L2 pinned RAM).
    pub fn evict_slot_tracked(&mut self, args: EvictSlotArgs<'_>) -> Result<u64, InferError> {
        let EvictSlotArgs {
            graph,
            device,
            slot_idx,
            cache_salt,
            tokens,
            no_disk_cache,
            nvme,
        } = args;
        if tokens.is_empty() {
            return Ok(0);
        }
        if self.entries.len() >= DEFAULT_MAX_SWAP_SESSIONS {
            self.evict_oldest();
        }
        let req_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        loop {
            let _ = self.ensure_allocator(graph, device)?;
            let res = {
                let Some(paged_kv) = self.paged_kv.as_mut() else {
                    return Ok(0);
                };
                evict_metal_slot_to_l2_l3(EvictMetalSlotArgs {
                    graph,
                    device,
                    slot_idx,
                    request_id: req_id,
                    cache_salt,
                    tokens,
                    no_disk_cache,
                    prefer_l3_nvme: false,
                    paged_kv,
                    nvme,
                })
            };
            match res {
                Ok(mut meta) => {
                    let disk_bytes = if no_disk_cache { 0 } else { meta.disk_write_bytes };
                    self.tick = self.tick.saturating_add(1);
                    meta.last_used_seq = self.tick;
                    self.entries.push(meta);
                    return Ok(disk_bytes);
                }
                Err(InferError::TooManyRequests(_)) if !self.entries.is_empty() => {
                    self.evict_oldest();
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Finds the best swapped slot matching `(cache_salt, prompt_tokens)` without mutating state.
    #[must_use]
    pub fn find_best_match(
        &self,
        cache_salt: &str,
        prompt_tokens: &[u32],
        min_sliding_window: Option<usize>,
    ) -> Option<(u64, usize)> {
        let cap = prompt_tokens.len().saturating_sub(1);
        if cap == 0 {
            return None;
        }
        self.entries
            .iter()
            .filter_map(|e| {
                if e.cache_salt != cache_salt || e.no_disk_cache {
                    return None;
                }
                let matched = e
                    .tokens
                    .iter()
                    .zip(prompt_tokens.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(cap);
                if min_sliding_window.is_some_and(|w| e.tokens.len() > w && matched < e.tokens.len()) {
                    return None;
                }
                (matched > 0).then_some((e.request_id, matched, e.last_used_seq))
            })
            .max_by_key(|(_, matched, seq)| (*matched, *seq))
            .map(|(id, matched, _)| (id, matched))
    }

    /// Restores swapped entry `request_id` into `target_slot_idx`, returning `(tokens, restored_len)`.
    pub fn restore_entry_into_slot(
        &mut self,
        request_id: u64,
        graph: &MetalCausalGraph,
        device: &HalDevice,
        target_slot_idx: u32,
        nvme: Option<&NvmeKvTierPool>,
    ) -> Result<SwappedMetalSlotMeta, InferError> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.request_id == request_id)
            .ok_or_else(|| InferError::InvalidRequest("swapped slot entry not found".to_owned()))?;
        let meta = self.entries.swap_remove(pos);
        let Some(paged_kv) = self.paged_kv.as_mut() else {
            return Err(InferError::InvalidRequest(
                "paged KV allocator missing on restore".to_owned(),
            ));
        };
        restore_metal_slot_from_l2_l3(RestoreMetalSlotArgs {
            graph,
            device,
            target_slot_idx,
            meta: &meta,
            paged_kv,
            nvme,
        })?;
        Ok(meta)
    }

    pub fn purge_salt(&mut self, cache_salt: &str) {
        let mut idx = 0usize;
        while idx < self.entries.len() {
            if self.entries[idx].cache_salt == cache_salt {
                let removed = self.entries.swap_remove(idx);
                if let Some(paged_kv) = self.paged_kv.as_mut() {
                    paged_kv.release_sequence(removed.request_id);
                }
            } else {
                idx += 1;
            }
        }
    }

    fn evict_oldest(&mut self) {
        let Some((idx, _)) = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used_seq)
        else {
            return;
        };
        let removed = self.entries.swap_remove(idx);
        if let Some(paged_kv) = self.paged_kv.as_mut() {
            paged_kv.release_sequence(removed.request_id);
        }
    }
}

impl Default for MetalSlotSwapPool {
    fn default() -> Self {
        Self::new()
    }
}
