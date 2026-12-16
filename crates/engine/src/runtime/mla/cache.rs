//! Latent KV and DSA Indexer caches with speculative snapshot/rollback and volatile zeroing.

use prism_hal::{HalDevice, HalStateKind};

use crate::error::InferError;

/// Snapshot of an [`MlaLatentCache`] prefix for speculative tree verification and rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct MlaCacheSnapshot {
    pub tokens: usize,
    pub payload: Vec<f32>,
}

/// Low-rank compressed MLA KV latent cache (`HalStateKind::MlaLatent`).
#[derive(Debug, Clone)]
pub struct MlaLatentCache {
    pub c_kv: Vec<f32>,
    pub k_rope: Vec<f32>,
    seq_len: usize,
    max_seq_len: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    no_disk_cache: bool,
}

impl MlaLatentCache {
    pub fn new(
        max_seq_len: usize,
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
        no_disk_cache: bool,
    ) -> Result<Self, InferError> {
        if max_seq_len == 0 || kv_lora_rank == 0 || qk_rope_head_dim == 0 {
            return Err(InferError::InvalidRequest(
                "MlaLatentCache dimensions must be non-zero".to_owned(),
            ));
        }
        if !qk_rope_head_dim.is_multiple_of(2) {
            return Err(InferError::InvalidRequest(
                "MlaLatentCache qk_rope_head_dim must be even".to_owned(),
            ));
        }
        Ok(Self {
            c_kv: vec![0.0; max_seq_len.saturating_mul(kv_lora_rank)],
            k_rope: vec![0.0; max_seq_len.saturating_mul(qk_rope_head_dim)],
            seq_len: 0,
            max_seq_len,
            kv_lora_rank,
            qk_rope_head_dim,
            no_disk_cache,
        })
    }

    pub const fn state_kind(&self) -> HalStateKind {
        HalStateKind::MlaLatent
    }

    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub const fn kv_lora_rank(&self) -> usize {
        self.kv_lora_rank
    }

    pub const fn qk_rope_head_dim(&self) -> usize {
        self.qk_rope_head_dim
    }

    pub const fn no_disk_cache(&self) -> bool {
        self.no_disk_cache
    }

    /// Memory compression factor relative to standard `[2 * num_kv_heads * head_dim]` KV.
    pub fn compression_ratio(&self, num_kv_heads: usize, head_dim: usize) -> f32 {
        let standard = (2usize.saturating_mul(num_kv_heads).saturating_mul(head_dim)) as f32;
        let latent = (self.kv_lora_rank.saturating_add(self.qk_rope_head_dim)) as f32;
        if latent <= 0.0 { 0.0 } else { standard / latent }
    }

    pub fn append_token(&mut self, c_kv_vec: &[f32], k_rope_vec: &[f32]) -> Result<usize, InferError> {
        if self.seq_len >= self.max_seq_len {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens: self.seq_len + 1,
                max_model_len: self.max_seq_len,
            });
        }
        if c_kv_vec.len() != self.kv_lora_rank || k_rope_vec.len() != self.qk_rope_head_dim {
            return Err(InferError::InvalidRequest(
                "MLA latent vector dimension mismatch".to_owned(),
            ));
        }
        let pos = self.seq_len;
        let c_start = pos * self.kv_lora_rank;
        let r_start = pos * self.qk_rope_head_dim;
        self.c_kv[c_start..c_start + self.kv_lora_rank].copy_from_slice(c_kv_vec);
        self.k_rope[r_start..r_start + self.qk_rope_head_dim].copy_from_slice(k_rope_vec);
        self.seq_len += 1;
        Ok(pos)
    }

    pub fn latent_at(&self, pos: usize) -> Option<(&[f32], &[f32])> {
        if pos >= self.seq_len {
            return None;
        }
        let c_start = pos * self.kv_lora_rank;
        let r_start = pos * self.qk_rope_head_dim;
        Some((
            &self.c_kv[c_start..c_start + self.kv_lora_rank],
            &self.k_rope[r_start..r_start + self.qk_rope_head_dim],
        ))
    }

    pub fn snapshot(&self) -> MlaCacheSnapshot {
        MlaCacheSnapshot {
            tokens: self.seq_len,
            payload: self.snapshot_prefix(self.seq_len),
        }
    }

    pub fn restore(&mut self, device: &HalDevice, snap: &MlaCacheSnapshot) -> Result<(), InferError> {
        let old_len = self.seq_len;
        self.restore_prefix(snap.tokens, &snap.payload)?;
        if self.no_disk_cache && old_len > snap.tokens {
            self.zero_range(device, snap.tokens, old_len);
        }
        Ok(())
    }

    pub fn rollback_to(&mut self, device: &HalDevice, target_len: usize) -> Result<(), InferError> {
        if target_len > self.seq_len {
            return Err(InferError::InvalidRequest(format!(
                "MLA rollback target {target_len} exceeds seq_len {}",
                self.seq_len
            )));
        }
        let old_len = self.seq_len;
        self.seq_len = target_len;
        if self.no_disk_cache && old_len > target_len {
            self.zero_range(device, target_len, old_len);
        }
        Ok(())
    }

    pub fn snapshot_prefix(&self, tokens: usize) -> Vec<f32> {
        let take = tokens.min(self.seq_len);
        let c_elems = take * self.kv_lora_rank;
        let r_elems = take * self.qk_rope_head_dim;
        let mut out = Vec::with_capacity(c_elems + r_elems);
        out.extend_from_slice(&self.c_kv[..c_elems]);
        out.extend_from_slice(&self.k_rope[..r_elems]);
        out
    }

    pub fn restore_prefix(&mut self, tokens: usize, snapshot: &[f32]) -> Result<(), InferError> {
        if tokens > self.max_seq_len {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens: tokens,
                max_model_len: self.max_seq_len,
            });
        }
        let c_elems = tokens * self.kv_lora_rank;
        let r_elems = tokens * self.qk_rope_head_dim;
        if snapshot.len() != c_elems + r_elems {
            return Err(InferError::InvalidArtifact(
                "corrupted MLA latent snapshot length".to_owned(),
            ));
        }
        self.c_kv[..c_elems].copy_from_slice(&snapshot[..c_elems]);
        self.k_rope[..r_elems].copy_from_slice(&snapshot[c_elems..]);
        self.seq_len = tokens;
        Ok(())
    }

    /// Releases the cache, performing volatile zeroing when `no_disk_cache` is active.
    pub fn release(&mut self, device: &HalDevice) {
        if self.no_disk_cache {
            device.secure_zero_f32(&mut self.c_kv);
            device.secure_zero_f32(&mut self.k_rope);
        }
        self.seq_len = 0;
    }

    fn zero_range(&mut self, device: &HalDevice, start_pos: usize, end_pos: usize) {
        let c_start = start_pos * self.kv_lora_rank;
        let c_end = (end_pos * self.kv_lora_rank).min(self.c_kv.len());
        if c_start < c_end {
            device.secure_zero_f32(&mut self.c_kv[c_start..c_end]);
        }
        let r_start = start_pos * self.qk_rope_head_dim;
        let r_end = (end_pos * self.qk_rope_head_dim).min(self.k_rope.len());
        if r_start < r_end {
            device.secure_zero_f32(&mut self.k_rope[r_start..r_end]);
        }
    }
}

/// Per-layer cached indexer keys (`[seq_len, index_head_dim]`) with rollback and secure zeroing.
#[derive(Debug, Clone)]
pub struct DsaIndexerCache {
    k_tokens: Vec<f32>,
    seq_len: usize,
    max_seq_len: usize,
    index_head_dim: usize,
    no_disk_cache: bool,
}

impl DsaIndexerCache {
    pub fn new(
        max_seq_len: usize,
        index_head_dim: usize,
        no_disk_cache: bool,
    ) -> Result<Self, InferError> {
        if max_seq_len == 0 || index_head_dim == 0 {
            return Err(InferError::InvalidRequest(
                "DsaIndexerCache dimensions must be non-zero".to_owned(),
            ));
        }
        Ok(Self {
            k_tokens: vec![0.0_f32; max_seq_len.saturating_mul(index_head_dim)],
            seq_len: 0,
            max_seq_len,
            index_head_dim,
            no_disk_cache,
        })
    }

    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub const fn index_head_dim(&self) -> usize {
        self.index_head_dim
    }

    pub fn append_key(&mut self, k_vec: &[f32]) -> Result<usize, InferError> {
        if self.seq_len >= self.max_seq_len {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens: self.seq_len + 1,
                max_model_len: self.max_seq_len,
            });
        }
        if k_vec.len() != self.index_head_dim {
            return Err(InferError::InvalidRequest(
                "DSA indexer key dimension mismatch".to_owned(),
            ));
        }
        let pos = self.seq_len;
        let start = pos * self.index_head_dim;
        self.k_tokens[start..start + self.index_head_dim].copy_from_slice(k_vec);
        self.seq_len += 1;
        Ok(pos)
    }

    pub fn key_at(&self, pos: usize) -> Option<&[f32]> {
        if pos >= self.seq_len {
            return None;
        }
        let start = pos * self.index_head_dim;
        Some(&self.k_tokens[start..start + self.index_head_dim])
    }

    pub fn rollback_to(&mut self, device: &HalDevice, target_len: usize) -> Result<(), InferError> {
        if target_len > self.seq_len {
            return Err(InferError::InvalidRequest(format!(
                "DSA cache rollback target {target_len} exceeds seq_len {}",
                self.seq_len
            )));
        }
        if self.no_disk_cache && self.seq_len > target_len {
            let s = target_len * self.index_head_dim;
            let e = self.seq_len * self.index_head_dim;
            device.secure_zero_f32(&mut self.k_tokens[s..e]);
        }
        self.seq_len = target_len;
        Ok(())
    }

    pub fn release(&mut self, device: &HalDevice) {
        if self.no_disk_cache {
            device.secure_zero_f32(&mut self.k_tokens);
        }
        self.seq_len = 0;
    }
}
