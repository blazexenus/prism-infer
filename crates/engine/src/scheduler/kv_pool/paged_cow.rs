//! Copy-on-Write (CoW) reference-counted physical blocks and content-addressed prefix
//! sharing for [`GranulePagedKvAllocator`].
//!
//! Enforces strict tenant isolation via `(cache_salt, block_hash)` and `no_disk_cache` hard locks.

use sha2::{Digest, Sha256};

use super::super::KV_BLOCK_SIZE;
use super::{GranulePagedKvAllocator, ZERO_PADDING_BLOCK_ID};
use crate::error::InferError;

const PAGED_COW_HASH_DOMAIN: &[u8] = b"prism.paged_kv.cow.prefix.v1\0";

/// Point-in-time CoW and content-addressed prefix sharing telemetry for [`GranulePagedKvAllocator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CowPrefixStats {
    pub prefix_cached_blocks: usize,
    pub shared_physical_blocks: usize,
    pub total_block_refs: usize,
    pub cow_copies_total: u64,
    pub cow_prefix_hits_total: u64,
}

/// Computes chained SHA-256 content-addressed hashes for every full 16-token prefix block.
///
/// Trailing partial blocks (`< 16` tokens) are excluded because they are mutable during prefill/decode.
#[must_use]
pub fn compute_prefix_block_hashes(tokens: &[u32]) -> Vec<[u8; 32]> {
    let full_blocks = tokens.len() / KV_BLOCK_SIZE;
    let mut hashes = Vec::with_capacity(full_blocks);
    let mut prev = [0_u8; 32];
    for chunk in tokens.as_chunks::<KV_BLOCK_SIZE>().0 {
        let mut hasher = Sha256::new();
        hasher.update(PAGED_COW_HASH_DOMAIN);
        hasher.update(prev);
        for &tok in chunk {
            hasher.update(tok.to_le_bytes());
        }
        let next: [u8; 32] = hasher.finalize().into();
        hashes.push(next);
        prev = next;
    }
    hashes
}

impl GranulePagedKvAllocator {
    /// Returns the current reference count of `physical_block_id` (`0` if unallocated or out of range).
    #[must_use]
    pub fn ref_count(&self, physical_block_id: usize) -> u32 {
        self.ref_counts.get(physical_block_id).copied().unwrap_or(0)
    }

    /// Returns a snapshot of CoW reference counts and prefix sharing metrics.
    #[must_use]
    pub fn cow_stats(&self) -> CowPrefixStats {
        let mut shared_physical_blocks = 0usize;
        let mut total_block_refs = 0usize;
        for &rc in self.ref_counts.iter().skip(1) {
            if rc > 0 {
                total_block_refs = total_block_refs.saturating_add(rc as usize);
                if rc > 1 {
                    shared_physical_blocks += 1;
                }
            }
        }
        CowPrefixStats {
            prefix_cached_blocks: self.prefix_index.len(),
            shared_physical_blocks,
            total_block_refs,
            cow_copies_total: self.cow_copies_total,
            cow_prefix_hits_total: self.cow_prefix_hits_total,
        }
    }

    /// Counts consecutive cached full-block prefix hits for `(cache_salt, prefix_hashes)`.
    /// Always returns `0` when `no_disk_cache` is `true`.
    #[must_use]
    pub fn matching_prefix_blocks(
        &self,
        cache_salt: &str,
        prefix_hashes: &[[u8; 32]],
        no_disk_cache: bool,
    ) -> usize {
        if no_disk_cache || prefix_hashes.is_empty() {
            return 0;
        }
        let mut matched = 0usize;
        for &hash in prefix_hashes {
            let Some(&phys_id) = self.prefix_index.get(&(cache_salt.to_owned(), hash)) else {
                break;
            };
            if phys_id == ZERO_PADDING_BLOCK_ID
                || !self.allocated.get(phys_id).copied().unwrap_or(false)
                || self.ref_counts.get(phys_id).copied().unwrap_or(0) == 0
            {
                break;
            }
            matched += 1;
        }
        matched
    }

    /// Attaches existing physical prefix blocks matching `(cache_salt, prefix_hashes)` to
    /// `request_id` in O(1) per block by bumping physical reference counts (zero KV copy).
    ///
    /// Enforces strict `cache_salt` tenant equality and `no_disk_cache` isolation.
    pub fn share_prefix_blocks(
        &mut self,
        request_id: u64,
        cache_salt: &str,
        prefix_hashes: &[[u8; 32]],
    ) -> Result<usize, InferError> {
        let (table_salt, no_disk_cache) = {
            let table = self.sequences.get(&request_id).ok_or_else(|| {
                InferError::InvalidRequest(format!("unknown resident sequence {request_id}"))
            })?;
            (table.cache_salt.clone(), table.no_disk_cache)
        };
        if table_salt != cache_salt {
            return Err(InferError::InvalidRequest(format!(
                "cache_salt tenant isolation violation for sequence {request_id}"
            )));
        }
        if no_disk_cache || prefix_hashes.is_empty() {
            return Ok(0);
        }

        let mut matched_phys = Vec::new();
        for &hash in prefix_hashes {
            let Some(&phys_id) = self.prefix_index.get(&(cache_salt.to_owned(), hash)) else {
                break;
            };
            if phys_id == ZERO_PADDING_BLOCK_ID
                || !self.allocated.get(phys_id).copied().unwrap_or(false)
                || self.ref_counts.get(phys_id).copied().unwrap_or(0) == 0
            {
                break;
            }
            matched_phys.push(phys_id);
        }
        if matched_phys.is_empty() {
            return Ok(0);
        }

        let mut replaced_old = Vec::new();
        {
            let table = self.sequences.get_mut(&request_id).ok_or_else(|| {
                InferError::InvalidRequest(format!("sequence {request_id} vanished"))
            })?;
            for (logical_idx, &phys_id) in matched_phys.iter().enumerate() {
                if logical_idx < table.logical_to_physical.len() {
                    let old_phys = table.logical_to_physical[logical_idx];
                    if old_phys != phys_id {
                        self.ref_counts[phys_id] = self.ref_counts[phys_id].saturating_add(1);
                        table.logical_to_physical[logical_idx] = phys_id;
                        replaced_old.push(old_phys);
                    }
                } else {
                    self.ref_counts[phys_id] = self.ref_counts[phys_id].saturating_add(1);
                    table.logical_to_physical.push(phys_id);
                }
            }
            let covered_tokens = matched_phys.len().saturating_mul(KV_BLOCK_SIZE);
            table.num_tokens = table.num_tokens.max(covered_tokens);
        }
        for old_phys in replaced_old {
            let _ = self.free_physical_block(old_phys, false);
        }
        self.cow_prefix_hits_total = self
            .cow_prefix_hits_total
            .saturating_add(matched_phys.len() as u64);
        Ok(matched_phys.len())
    }

    /// Registers full 16-token blocks of `request_id` in the content-addressed prefix index.
    /// No-op (`Ok(0)`) when `no_disk_cache == true`.
    pub fn register_prefix_blocks(
        &mut self,
        request_id: u64,
        prefix_hashes: &[[u8; 32]],
    ) -> Result<usize, InferError> {
        let (cache_salt, no_disk_cache, full_blocks, phys_list) = {
            let table = self.sequences.get(&request_id).ok_or_else(|| {
                InferError::InvalidRequest(format!("unknown resident sequence {request_id}"))
            })?;
            (
                table.cache_salt.clone(),
                table.no_disk_cache,
                table.num_tokens / KV_BLOCK_SIZE,
                table.logical_to_physical.clone(),
            )
        };
        if no_disk_cache || prefix_hashes.is_empty() || full_blocks == 0 {
            return Ok(0);
        }
        let limit = prefix_hashes.len().min(full_blocks).min(phys_list.len());
        let mut registered = 0usize;
        for (logical_idx, &hash) in prefix_hashes[..limit].iter().enumerate() {
            let phys_id = phys_list[logical_idx];
            if phys_id == ZERO_PADDING_BLOCK_ID
                || !self.allocated.get(phys_id).copied().unwrap_or(false)
                || self.ref_counts.get(phys_id).copied().unwrap_or(0) == 0
            {
                continue;
            }
            let key = (cache_salt.clone(), hash);
            if !self.prefix_index.contains_key(&key)
                && self
                    .physical_prefix_keys
                    .get(phys_id)
                    .is_some_and(Option::is_none)
            {
                self.prefix_index.insert(key.clone(), phys_id);
                self.physical_prefix_keys[phys_id] = Some(key);
                registered += 1;
            }
        }
        Ok(registered)
    }

    /// Ensures `logical_block_idx` for `request_id` is exclusively writable (`ref_count == 1`).
    ///
    /// If `ref_count > 1`, allocates a fresh physical block, copies the KV payload, decrements the
    /// shared block's refcount, and updates the sequence's [`super::BlockTable`].
    pub fn cow_ensure_writable(
        &mut self,
        request_id: u64,
        logical_block_idx: usize,
    ) -> Result<usize, InferError> {
        let phys_id = self
            .sequences
            .get(&request_id)
            .and_then(|t| t.physical_block(logical_block_idx))
            .ok_or_else(|| {
                InferError::InvalidRequest(format!(
                    "logical block {logical_block_idx} out of range for sequence {request_id}"
                ))
            })?;
        if phys_id == ZERO_PADDING_BLOCK_ID {
            return Err(InferError::InvalidRequest(
                "Block 0 is permanently reserved read-only zero-padding sentinel".to_owned(),
            ));
        }
        if !self.allocated.get(phys_id).copied().unwrap_or(false) {
            return Err(InferError::InvalidRequest(
                "cannot CoW unallocated physical KV block".to_owned(),
            ));
        }
        if self.ref_counts[phys_id] <= 1 {
            return Ok(phys_id);
        }

        let new_phys = self.alloc_physical_block()?;
        self.copy_physical_block_data(phys_id, new_phys);
        self.ref_counts[phys_id] = self.ref_counts[phys_id].saturating_sub(1);
        if let Some(table) = self.sequences.get_mut(&request_id) {
            table.logical_to_physical[logical_block_idx] = new_phys;
        }
        self.cow_copies_total = self.cow_copies_total.saturating_add(1);
        Ok(new_phys)
    }

    /// Detaches `request_id`'s physical block list without decrementing refcounts so a
    /// coordinator can retain resident GPU prefix blocks across turns (APC).
    pub fn detach_sequence_blocks(&mut self, request_id: u64) -> Option<Vec<usize>> {
        self.sequences
            .remove(&request_id)
            .map(|table| table.logical_to_physical)
    }

    /// Releases previously detached physical blocks back to the pool.
    pub fn release_detached_blocks(&mut self, phys_blocks: &[usize], secure_zero: bool) {
        for &phys_id in phys_blocks {
            let _ = self.free_physical_block_ref(phys_id, secure_zero);
        }
    }

    /// Transfers ownership of `retained_blocks` into `request_id`'s `BlockTable` up to
    /// `matched_tokens`, releasing any unused trailing retained blocks and any superseded
    /// fresh blocks. If the partial tail block is shared (`ref_count > 1`), clamps
    /// `matched_tokens` down to a full `KV_BLOCK_SIZE` boundary so concurrent readers are
    /// never mutated in place.
    pub fn bind_retained_prefix_blocks(
        &mut self,
        request_id: u64,
        retained_blocks: &[usize],
        matched_tokens: usize,
    ) -> Result<usize, InferError> {
        let mut effective_tokens = matched_tokens;
        if effective_tokens == 0 || retained_blocks.is_empty() {
            self.release_detached_blocks(retained_blocks, false);
            return Ok(0);
        }
        let max_cover = retained_blocks.len().saturating_mul(KV_BLOCK_SIZE);
        effective_tokens = effective_tokens.min(max_cover);
        let partial = effective_tokens % KV_BLOCK_SIZE;
        if partial != 0 {
            let tail_idx = effective_tokens / KV_BLOCK_SIZE;
            let tail_phys = retained_blocks[tail_idx];
            if self.ref_counts.get(tail_phys).copied().unwrap_or(0) > 1 {
                effective_tokens = tail_idx.saturating_mul(KV_BLOCK_SIZE);
            } else {
                self.evict_physical_prefix_key(tail_phys);
            }
        }
        let keep_blocks = effective_tokens.div_ceil(KV_BLOCK_SIZE);
        if keep_blocks == 0 {
            self.release_detached_blocks(retained_blocks, false);
            return Ok(0);
        }

        let mut replaced_old = Vec::new();
        {
            let table = self.sequences.get_mut(&request_id).ok_or_else(|| {
                InferError::InvalidRequest(format!("unknown resident sequence {request_id}"))
            })?;
            for (logical_idx, &phys_id) in retained_blocks[..keep_blocks].iter().enumerate() {
                if logical_idx < table.logical_to_physical.len() {
                    let old_phys = table.logical_to_physical[logical_idx];
                    if old_phys != phys_id {
                        table.logical_to_physical[logical_idx] = phys_id;
                        replaced_old.push(old_phys);
                    }
                } else {
                    table.logical_to_physical.push(phys_id);
                }
            }
            table.num_tokens = table.num_tokens.max(effective_tokens);
        }
        for old_phys in replaced_old {
            let _ = self.free_physical_block_ref(old_phys, false);
        }
        if keep_blocks < retained_blocks.len() {
            self.release_detached_blocks(&retained_blocks[keep_blocks..], false);
        }
        Ok(effective_tokens)
    }

    pub(super) fn evict_physical_prefix_key(&mut self, block_id: usize) {
        if let Some(Some(key)) = self.physical_prefix_keys.get_mut(block_id).map(Option::take) {
            self.prefix_index.remove(&key);
        }
    }

    fn copy_physical_block_data(&mut self, src_id: usize, dst_id: usize) {
        if src_id == dst_id {
            return;
        }
        let has_host_src = !self.blocks[src_id].is_empty();
        if !has_host_src {
            return;
        }
        if self.blocks[dst_id].is_empty() {
            self.blocks[dst_id].resize(self.block_floats, 0.0);
        }
        if src_id < dst_id {
            let (left, right) = self.blocks.split_at_mut(dst_id);
            right[0].copy_from_slice(&left[src_id]);
        } else {
            let (left, right) = self.blocks.split_at_mut(src_id);
            left[dst_id].copy_from_slice(&right[0]);
        }
    }
}
