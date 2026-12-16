//! L2 pinned RAM swap and L3 NVMe spill/restore tiering for [`GranulePagedKvAllocator`].

use sha2::{Digest, Sha256};

use super::{
    BlockTable, GranulePagedKvAllocator, SpilledNvmeSeq, SwappedPinnedSeq, ZERO_PADDING_BLOCK_ID,
};
use crate::error::InferError;
use crate::scheduler::nvme_kv::NvmeKvTierPool;

const PAGED_NVME_HASH_DOMAIN: &[u8] = b"prism.paged_kv.nvme.block.v1\0";

impl GranulePagedKvAllocator {
    /// Swaps a resident sequence out to L2 pinned RAM, freeing its physical blocks.
    ///
    /// When `no_disk_cache == true`, physical blocks are volatile-zeroed upon release and
    /// zero bytes ever touch disk.
    pub fn swap_out_to_pinned_ram(&mut self, request_id: u64) -> Result<usize, InferError> {
        let block_count = self
            .sequences
            .get(&request_id)
            .map(|t| t.logical_to_physical.len())
            .ok_or_else(|| {
                InferError::InvalidRequest(format!("sequence {request_id} is not resident"))
            })?;
        if block_count > self.available_pinned_blocks() {
            return Err(InferError::TooManyRequests(format!(
                "L2 pinned RAM full for request {request_id}: need {block_count}, free {}",
                self.available_pinned_blocks()
            )));
        }
        let table = self.sequences.remove(&request_id).ok_or_else(|| {
            InferError::InvalidRequest(format!("sequence {request_id} vanished"))
        })?;
        let mut pinned_blocks = Vec::with_capacity(block_count);
        for &phys_id in &table.logical_to_physical {
            pinned_blocks.push(self.blocks[phys_id].clone());
        }
        for &phys_id in &table.logical_to_physical {
            self.free_physical_block(phys_id, table.no_disk_cache)?;
        }
        self.pinned_used_blocks = self.pinned_used_blocks.saturating_add(block_count);
        self.swapped_pinned.insert(
            request_id,
            SwappedPinnedSeq {
                cache_salt: table.cache_salt,
                no_disk_cache: table.no_disk_cache,
                num_tokens: table.num_tokens,
                blocks: pinned_blocks,
            },
        );
        Ok(block_count)
    }

    /// Swaps a sequence back from L2 pinned RAM into freshly allocated physical blocks.
    pub fn swap_in_from_pinned_ram(&mut self, request_id: u64) -> Result<usize, InferError> {
        let needed = self
            .swapped_pinned
            .get(&request_id)
            .map(|s| s.blocks.len())
            .ok_or_else(|| {
                InferError::InvalidRequest(format!("sequence {request_id} is not in pinned RAM"))
            })?;
        let new_phys = self.alloc_n_blocks(needed, true)?;
        let mut swapped = self.swapped_pinned.remove(&request_id).ok_or_else(|| {
            InferError::InvalidRequest(format!("sequence {request_id} vanished from pinned RAM"))
        })?;
        self.pinned_used_blocks = self.pinned_used_blocks.saturating_sub(needed);
        for (&phys_id, pinned) in new_phys.iter().zip(swapped.blocks.iter_mut()) {
            self.blocks[phys_id].copy_from_slice(pinned);
            if swapped.no_disk_cache {
                self.device.secure_zero_f32(pinned);
            }
        }
        self.sequences.insert(
            request_id,
            BlockTable {
                request_id,
                cache_salt: swapped.cache_salt,
                no_disk_cache: swapped.no_disk_cache,
                num_tokens: swapped.num_tokens,
                logical_to_physical: new_phys,
            },
        );
        Ok(needed)
    }

    /// Spills a resident (or L2-pinned `no_disk_cache`) sequence to L3 NVMe via [`NvmeKvTierPool`].
    ///
    /// Fail-Closed invariant: if `no_disk_cache == true`, writes 0 bytes to NVMe, volatile-zeroes
    /// all sequence memory, releases its blocks, and returns `Err`.
    pub fn spill_sequence_to_nvme(
        &mut self,
        request_id: u64,
        nvme: &NvmeKvTierPool,
    ) -> Result<usize, InferError> {
        if let Some(pinned) = self.swapped_pinned.get(&request_id)
            && pinned.no_disk_cache
        {
            let salt = pinned.cache_salt.clone();
            let mut probe = vec![0.0_f32; self.block_floats];
            let _ = nvme.spill_block_sync(&salt, [0_u8; 32], &mut probe, true);
            self.release_sequence(request_id);
            return Err(InferError::InvalidRequest(
                "L3 NVMe spill denied by no_disk_cache hard lock".to_owned(),
            ));
        }
        let table = self.sequences.remove(&request_id).ok_or_else(|| {
            InferError::InvalidRequest(format!("sequence {request_id} is not resident"))
        })?;
        if table.no_disk_cache {
            let mut probe = vec![0.0_f32; self.block_floats];
            let _ = nvme.spill_block_sync(&table.cache_salt, [0_u8; 32], &mut probe, true);
            for &phys_id in &table.logical_to_physical {
                let _ = self.free_physical_block(phys_id, true);
            }
            return Err(InferError::InvalidRequest(
                "L3 NVMe spill denied by no_disk_cache hard lock".to_owned(),
            ));
        }
        let count = table.logical_to_physical.len();
        let mut hashes = Vec::with_capacity(count);
        for (logical_idx, &phys_id) in table.logical_to_physical.iter().enumerate() {
            if phys_id == ZERO_PADDING_BLOCK_ID {
                continue;
            }
            let hash = compute_block_hash(request_id, logical_idx, &table.cache_salt);
            let mut copy = self.blocks[phys_id].clone();
            if let Err(err) = nvme.spill_block_sync(&table.cache_salt, hash, &mut copy, false) {
                for rollback_hash in hashes {
                    let _ = nvme.remove_block_sync(&table.cache_salt, rollback_hash);
                }
                self.sequences.insert(request_id, table);
                return Err(err);
            }
            hashes.push(hash);
        }
        for &phys_id in &table.logical_to_physical {
            self.free_physical_block(phys_id, false)?;
        }
        self.spilled_nvme.insert(
            request_id,
            SpilledNvmeSeq {
                cache_salt: table.cache_salt,
                num_tokens: table.num_tokens,
                block_hashes: hashes,
            },
        );
        Ok(count)
    }

    /// Restores a sequence from L3 NVMe back into resident physical blocks.
    pub fn restore_sequence_from_nvme(
        &mut self,
        request_id: u64,
        nvme: &NvmeKvTierPool,
    ) -> Result<usize, InferError> {
        let spilled = self.spilled_nvme.get(&request_id).ok_or_else(|| {
            InferError::InvalidRequest(format!("sequence {request_id} not found in NVMe spill index"))
        })?;
        let needed = spilled.block_hashes.len();
        if needed > self.free_block_count() {
            return Err(InferError::TooManyRequests(format!(
                "insufficient KV blocks to restore {request_id} from NVMe: need {needed}, free {}",
                self.free_block_count()
            )));
        }
        let mut loaded_blocks = Vec::with_capacity(needed);
        for &hash in &spilled.block_hashes {
            let data = nvme
                .load_block_sync(&spilled.cache_salt, hash, false)?
                .ok_or_else(|| InferError::InvalidArtifact("missing spilled NVMe KV block".to_owned()))?;
            if data.len() != self.block_floats {
                return Err(InferError::InvalidArtifact("NVMe KV block size mismatch".to_owned()));
            }
            loaded_blocks.push(data);
        }
        let new_phys = self.alloc_n_blocks(needed, false)?;
        let spilled = self.spilled_nvme.remove(&request_id).ok_or_else(|| {
            InferError::InvalidRequest(format!("sequence {request_id} vanished from NVMe index"))
        })?;
        for (&phys_id, data) in new_phys.iter().zip(loaded_blocks.iter()) {
            self.blocks[phys_id].copy_from_slice(data);
        }
        for &hash in &spilled.block_hashes {
            let _ = nvme.remove_block_sync(&spilled.cache_salt, hash);
        }
        self.sequences.insert(
            request_id,
            BlockTable {
                request_id,
                cache_salt: spilled.cache_salt,
                no_disk_cache: false,
                num_tokens: spilled.num_tokens,
                logical_to_physical: new_phys,
            },
        );
        Ok(needed)
    }
}

fn compute_block_hash(request_id: u64, logical_idx: usize, cache_salt: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(PAGED_NVME_HASH_DOMAIN);
    hasher.update(request_id.to_le_bytes());
    hasher.update((logical_idx as u64).to_le_bytes());
    hasher.update(cache_salt.as_bytes());
    hasher.finalize().into()
}
