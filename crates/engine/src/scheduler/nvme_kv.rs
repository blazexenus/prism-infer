//! L3 NVMe Asynchronous KV Tier Pool (`NvmeKvTierPool`)
//!
//! Provides asynchronous `(cache_salt, block_hash)` KV spill/restore over NVMe SSD storage
//! with LRU eviction, byte accounting counters, and a Fail-Closed `no_disk_cache` hard lock
//! that refuses any disk write and invokes `HalDevice::secure_zero_f32`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use prism_hal::HalDevice;
use sha2::{Digest, Sha256};

use crate::error::InferError;

const NVME_KEY_DOMAIN: &[u8] = b"prism.l3.nvme.kv.v1\0";
const NVME_BLOCK_EXT: &str = "nvkv";
const BYTES_PER_F32: usize = std::mem::size_of::<f32>();

/// Cache key `(cache_salt, block_hash)` identifying an L3 NVMe KV block.
pub type NvmeBlockKey = (String, [u8; 32]);

struct EvictedDiskBlock {
    salt: String,
    block_hash: [u8; 32],
    path: PathBuf,
}

struct PreparedSpill {
    stale_paths: Vec<PathBuf>,
    evicted: Vec<EvictedDiskBlock>,
    tick: u64,
}

/// Receipt returned after an L3 NVMe block spill operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmeSpillReceipt {
    pub path: PathBuf,
    pub bytes_written: u64,
    pub evicted_blocks: usize,
}

#[derive(Debug, Clone)]
struct NvmeBlockMeta {
    path: PathBuf,
    size_bytes: u64,
    num_floats: usize,
    last_used_seq: u64,
}

#[derive(Debug, Default)]
struct NvmePoolIndex {
    entries: BTreeMap<(String, [u8; 32]), NvmeBlockMeta>,
    used_bytes: u64,
    tick: u64,
}

/// Asynchronous L3 NVMe KV tiered cache pool keyed by `(cache_salt, block_hash)`.
pub struct NvmeKvTierPool {
    root_dir: PathBuf,
    max_disk_bytes: u64,
    device: HalDevice,
    index: Mutex<NvmePoolIndex>,
    bytes_written_total: AtomicU64,
    bytes_read_total: AtomicU64,
    rejected_writes_total: AtomicU64,
    evictions_total: AtomicU64,
    temp_nonce: AtomicU64,
}

impl NvmeKvTierPool {
    /// Creates an L3 NVMe KV pool rooted at `root_dir` with capacity `max_disk_bytes`.
    /// Rejects rotational HDD storage (`prism_hal::is_rotational_disk`) to prevent
    /// disk-thrash tail-latency collapses.
    pub fn new(root_dir: PathBuf, max_disk_bytes: u64, device: HalDevice) -> Result<Self, InferError> {
        if root_dir.as_os_str().is_empty() {
            return Err(InferError::InvalidRequest(
                "NVMe KV root_dir must not be empty".to_owned(),
            ));
        }
        if max_disk_bytes < BYTES_PER_F32 as u64 {
            return Err(InferError::InvalidRequest(
                "NVMe KV max_disk_bytes must be at least 4 bytes".to_owned(),
            ));
        }
        if prism_hal::is_rotational_disk(&root_dir) {
            return Err(InferError::InvalidRequest(format!(
                "L3 NVMe KV tier rejected rotational HDD directory {}",
                root_dir.display()
            )));
        }
        Ok(Self {
            root_dir,
            max_disk_bytes,
            device,
            index: Mutex::new(NvmePoolIndex::default()),
            bytes_written_total: AtomicU64::new(0),
            bytes_read_total: AtomicU64::new(0),
            rejected_writes_total: AtomicU64::new(0),
            evictions_total: AtomicU64::new(0),
            temp_nonce: AtomicU64::new(1),
        })
    }

    fn lock_index(&self) -> MutexGuard<'_, NvmePoolIndex> {
        self.index.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub const fn max_disk_bytes(&self) -> u64 {
        self.max_disk_bytes
    }

    /// Computes the deterministic `.nvkv` file path for `(cache_salt, block_hash)`.
    pub fn block_path(&self, cache_salt: &str, block_hash: &[u8; 32]) -> PathBuf {
        block_file_path(&self.root_dir, cache_salt, block_hash)
    }

    /// Total bytes written to NVMe storage across the lifetime of this pool.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written_total.load(Ordering::Relaxed)
    }

    /// Total bytes read back from NVMe storage across the lifetime of this pool.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read_total.load(Ordering::Relaxed)
    }

    /// Number of spill attempts rejected due to `no_disk_cache == true`.
    pub fn rejected_writes(&self) -> u64 {
        self.rejected_writes_total.load(Ordering::Relaxed)
    }

    /// Total number of blocks evicted under LRU capacity pressure.
    pub fn eviction_count(&self) -> u64 {
        self.evictions_total.load(Ordering::Relaxed)
    }

    /// Current logical bytes occupied by live blocks in the L3 NVMe pool.
    pub fn used_bytes_sync(&self) -> u64 {
        self.lock_index().used_bytes
    }

    /// Current number of live blocks indexed in the L3 NVMe pool.
    pub fn entry_count_sync(&self) -> usize {
        self.lock_index().entries.len()
    }

    /// Current logical bytes occupied by live blocks in the L3 NVMe pool.
    pub async fn used_bytes(&self) -> u64 {
        self.used_bytes_sync()
    }

    /// Current number of live blocks indexed in the L3 NVMe pool.
    pub async fn entry_count(&self) -> usize {
        self.entry_count_sync()
    }

    fn validate_spill_request(
        &self,
        cache_salt: &str,
        block_hash: &[u8; 32],
        kv_data: &mut [f32],
        no_disk_cache: bool,
    ) -> Result<(u64, PathBuf), InferError> {
        if no_disk_cache {
            self.device.secure_zero_f32(kv_data);
            self.rejected_writes_total.fetch_add(1, Ordering::Relaxed);
            return Err(InferError::InvalidRequest(
                "L3 NVMe spill denied by no_disk_cache hard lock".to_owned(),
            ));
        }
        if cache_salt.is_empty() || kv_data.is_empty() {
            return Err(InferError::InvalidRequest(
                "L3 NVMe spill requires non-empty cache_salt and kv_data".to_owned(),
            ));
        }
        let byte_len = u64::try_from(kv_data.len().saturating_mul(BYTES_PER_F32))
            .map_err(|_| InferError::InvalidRequest("NVMe KV block size overflow".to_owned()))?;
        if byte_len > self.max_disk_bytes {
            return Err(InferError::InvalidRequest(format!(
                "NVMe KV block ({byte_len} bytes) exceeds max_disk_bytes ({})",
                self.max_disk_bytes
            )));
        }
        let final_path = block_file_path(&self.root_dir, cache_salt, block_hash);
        Ok((byte_len, final_path))
    }

    fn check_existing_candidate(
        &self,
        key: &(String, [u8; 32]),
        num_floats: usize,
    ) -> Option<PathBuf> {
        let mut guard = self.lock_index();
        guard.tick = guard.tick.saturating_add(1);
        let tick = guard.tick;
        let existing = guard.entries.get_mut(key)?;
        if existing.num_floats == num_floats {
            existing.last_used_seq = tick;
            return Some(existing.path.clone());
        }
        None
    }

    fn prepare_evictions_before_spill(
        &self,
        key: &NvmeBlockKey,
        byte_len: u64,
    ) -> PreparedSpill {
        let mut guard = self.lock_index();
        guard.tick = guard.tick.saturating_add(1);
        let tick = guard.tick;
        let mut stale_paths = Vec::new();
        if let Some(prev) = guard.entries.remove(key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.size_bytes);
            stale_paths.push(prev.path);
        }
        let evicted = evict_for_capacity_in_memory(&mut guard, self.max_disk_bytes, byte_len);
        PreparedSpill {
            stale_paths,
            evicted,
            tick,
        }
    }

    fn commit_spill_to_index(
        &self,
        key: NvmeBlockKey,
        final_path: PathBuf,
        byte_len: u64,
        num_floats: usize,
        tick: u64,
    ) -> Vec<EvictedDiskBlock> {
        let mut guard = self.lock_index();
        if let Some(prev) = guard.entries.remove(&key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.size_bytes);
        }
        let extra_evicted =
            evict_for_capacity_in_memory(&mut guard, self.max_disk_bytes, byte_len);
        guard.used_bytes = guard.used_bytes.saturating_add(byte_len);
        guard.entries.insert(
            key,
            NvmeBlockMeta {
                path: final_path,
                size_bytes: byte_len,
                num_floats,
                last_used_seq: tick,
            },
        );
        extra_evicted
    }

    fn lookup_load_target(&self, key: &(String, [u8; 32])) -> Option<(PathBuf, u64)> {
        let mut guard = self.lock_index();
        guard.tick = guard.tick.saturating_add(1);
        let tick = guard.tick;
        let meta = guard.entries.get_mut(key)?;
        meta.last_used_seq = tick;
        Some((meta.path.clone(), meta.size_bytes))
    }

    fn evict_missing_entry(&self, key: &(String, [u8; 32]), expected_path: &Path) {
        let mut guard = self.lock_index();
        if guard
            .entries
            .get(key)
            .is_some_and(|meta| meta.path == expected_path)
            && let Some(removed) = guard.entries.remove(key)
        {
            guard.used_bytes = guard.used_bytes.saturating_sub(removed.size_bytes);
        }
    }

    fn validate_and_decode_loaded(
        &self,
        path: &Path,
        expected_bytes: u64,
        bytes: &[u8],
    ) -> Result<Vec<f32>, InferError> {
        if bytes.len() as u64 != expected_bytes || !bytes.len().is_multiple_of(BYTES_PER_F32) {
            return Err(InferError::InvalidArtifact(format!(
                "corrupted NVMe KV block {}: expected {} bytes, got {}",
                path.display(),
                expected_bytes,
                bytes.len()
            )));
        }
        self.bytes_read_total
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(decode_f32_le(bytes))
    }

    fn collect_purge_paths(&self, cache_salt: &str) -> Vec<PathBuf> {
        let mut guard = self.lock_index();
        let keys: Vec<(String, [u8; 32])> = guard
            .entries
            .keys()
            .filter(|(salt, _)| salt == cache_salt)
            .cloned()
            .collect();
        let mut paths = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(meta) = guard.entries.remove(&key) {
                guard.used_bytes = guard.used_bytes.saturating_sub(meta.size_bytes);
                paths.push(meta.path);
            }
        }
        paths
    }

    /// Synchronously spills a KV block `(cache_salt, block_hash)` to NVMe without holding
    /// the pool index lock across disk I/O, returning `(receipt, evicted_keys)`.
    pub fn spill_block_sync_tracked(
        &self,
        cache_salt: &str,
        block_hash: [u8; 32],
        kv_data: &mut [f32],
        no_disk_cache: bool,
    ) -> Result<(NvmeSpillReceipt, Vec<NvmeBlockKey>), InferError> {
        let (byte_len, final_path) =
            self.validate_spill_request(cache_salt, &block_hash, kv_data, no_disk_cache)?;
        let key = (cache_salt.to_owned(), block_hash);
        let num_floats = kv_data.len();

        if let Some(existing_path) = self.check_existing_candidate(&key, num_floats)
            && existing_path.exists()
        {
            return Ok((
                NvmeSpillReceipt {
                    path: existing_path,
                    bytes_written: 0,
                    evicted_blocks: 0,
                },
                Vec::new(),
            ));
        }

        let prepared = self.prepare_evictions_before_spill(&key, byte_len);
        for path in prepared.stale_paths {
            remove_file_if_present_sync(&path)?;
        }
        let mut evicted_keys = Vec::with_capacity(prepared.evicted.len());
        for ev in prepared.evicted {
            remove_file_if_present_sync(&ev.path)?;
            evicted_keys.push((ev.salt, ev.block_hash));
        }

        let payload = encode_f32_le(kv_data);
        let nonce = self.temp_nonce.fetch_add(1, Ordering::Relaxed);
        write_atomic_sync(&self.root_dir, &final_path, nonce, &payload)?;

        let extra_evicted = self.commit_spill_to_index(
            key,
            final_path.clone(),
            byte_len,
            num_floats,
            prepared.tick,
        );
        for ev in extra_evicted {
            if ev.path != final_path {
                remove_file_if_present_sync(&ev.path)?;
            }
            evicted_keys.push((ev.salt, ev.block_hash));
        }

        let evicted_blocks = evicted_keys.len();
        if evicted_blocks > 0 {
            self.evictions_total
                .fetch_add(evicted_blocks as u64, Ordering::Relaxed);
        }
        self.bytes_written_total
            .fetch_add(byte_len, Ordering::Relaxed);

        Ok((
            NvmeSpillReceipt {
                path: final_path,
                bytes_written: byte_len,
                evicted_blocks,
            },
            evicted_keys,
        ))
    }

    /// Synchronously spills a KV block `(cache_salt, block_hash)` to NVMe.
    pub fn spill_block_sync(
        &self,
        cache_salt: &str,
        block_hash: [u8; 32],
        kv_data: &mut [f32],
        no_disk_cache: bool,
    ) -> Result<NvmeSpillReceipt, InferError> {
        self.spill_block_sync_tracked(cache_salt, block_hash, kv_data, no_disk_cache)
            .map(|(receipt, _)| receipt)
    }

    /// Synchronously loads a KV block `(cache_salt, block_hash)` back from NVMe.
    pub fn load_block_sync(
        &self,
        cache_salt: &str,
        block_hash: [u8; 32],
        no_disk_cache: bool,
    ) -> Result<Option<Vec<f32>>, InferError> {
        if no_disk_cache {
            return Err(InferError::InvalidRequest(
                "L3 NVMe load denied by no_disk_cache hard lock".to_owned(),
            ));
        }
        if cache_salt.is_empty() {
            return Ok(None);
        }
        let key = (cache_salt.to_owned(), block_hash);
        let Some((path, expected_bytes)) = self.lookup_load_target(&key) else {
            return Ok(None);
        };
        let bytes = match std::fs::read(&path) {
            Ok(data) => data,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.evict_missing_entry(&key, &path);
                return Ok(None);
            }
            Err(err) => return Err(InferError::Io(err)),
        };
        self.validate_and_decode_loaded(&path, expected_bytes, &bytes)
            .map(Some)
    }

    /// Synchronously removes a single `(cache_salt, block_hash)` entry and its disk file.
    pub fn remove_block_sync(
        &self,
        cache_salt: &str,
        block_hash: [u8; 32],
    ) -> Result<bool, InferError> {
        let key = (cache_salt.to_owned(), block_hash);
        let removed = {
            let mut guard = self.lock_index();
            let entry = guard.entries.remove(&key);
            if let Some(ref meta) = entry {
                guard.used_bytes = guard.used_bytes.saturating_sub(meta.size_bytes);
            }
            entry
        };
        let Some(meta) = removed else {
            return Ok(false);
        };
        remove_file_if_present_sync(&meta.path)?;
        Ok(true)
    }

    /// Synchronously purges all NVMe blocks belonging to `cache_salt` and deletes their files.
    pub fn purge_salt_sync(&self, cache_salt: &str) -> Result<usize, InferError> {
        let paths = self.collect_purge_paths(cache_salt);
        let count = paths.len();
        for path in paths {
            remove_file_if_present_sync(&path)?;
        }
        Ok(count)
    }

    /// Spills a KV block `(cache_salt, block_hash)` to NVMe asynchronously.
    ///
    /// Fail-Closed invariant: when `no_disk_cache == true`, immediately zeroes `kv_data`
    /// via `HalDevice::secure_zero_f32`, performs zero disk writes, and returns an error.
    pub async fn spill_block(
        &self,
        cache_salt: &str,
        block_hash: [u8; 32],
        kv_data: &mut [f32],
        no_disk_cache: bool,
    ) -> Result<NvmeSpillReceipt, InferError> {
        let (byte_len, final_path) =
            self.validate_spill_request(cache_salt, &block_hash, kv_data, no_disk_cache)?;
        let key = (cache_salt.to_owned(), block_hash);
        let num_floats = kv_data.len();

        if let Some(existing_path) = self.check_existing_candidate(&key, num_floats)
            && tokio::fs::try_exists(&existing_path).await.unwrap_or(false)
        {
            return Ok(NvmeSpillReceipt {
                path: existing_path,
                bytes_written: 0,
                evicted_blocks: 0,
            });
        }

        let prepared = self.prepare_evictions_before_spill(&key, byte_len);
        for path in prepared.stale_paths {
            remove_file_if_present(&path).await?;
        }
        let mut evicted_blocks = prepared.evicted.len();
        for ev in prepared.evicted {
            remove_file_if_present(&ev.path).await?;
        }

        let payload = encode_f32_le(kv_data);
        let nonce = self.temp_nonce.fetch_add(1, Ordering::Relaxed);
        write_atomic(&self.root_dir, &final_path, nonce, &payload).await?;

        let extra_evicted = self.commit_spill_to_index(
            key,
            final_path.clone(),
            byte_len,
            num_floats,
            prepared.tick,
        );
        evicted_blocks = evicted_blocks.saturating_add(extra_evicted.len());
        for ev in extra_evicted {
            if ev.path != final_path {
                remove_file_if_present(&ev.path).await?;
            }
        }

        if evicted_blocks > 0 {
            self.evictions_total
                .fetch_add(evicted_blocks as u64, Ordering::Relaxed);
        }
        self.bytes_written_total
            .fetch_add(byte_len, Ordering::Relaxed);

        Ok(NvmeSpillReceipt {
            path: final_path,
            bytes_written: byte_len,
            evicted_blocks,
        })
    }

    /// Loads a KV block `(cache_salt, block_hash)` back from NVMe asynchronously.
    ///
    /// Fail-Closed invariant: when `no_disk_cache == true`, refuses any disk access.
    pub async fn load_block(
        &self,
        cache_salt: &str,
        block_hash: [u8; 32],
        no_disk_cache: bool,
    ) -> Result<Option<Vec<f32>>, InferError> {
        if no_disk_cache {
            return Err(InferError::InvalidRequest(
                "L3 NVMe load denied by no_disk_cache hard lock".to_owned(),
            ));
        }
        if cache_salt.is_empty() {
            return Ok(None);
        }
        let key = (cache_salt.to_owned(), block_hash);
        let Some((path, expected_bytes)) = self.lookup_load_target(&key) else {
            return Ok(None);
        };

        let bytes = match tokio::fs::read(&path).await {
            Ok(data) => data,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.evict_missing_entry(&key, &path);
                return Ok(None);
            }
            Err(err) => return Err(InferError::Io(err)),
        };

        self.validate_and_decode_loaded(&path, expected_bytes, &bytes)
            .map(Some)
    }

    /// Purges all NVMe blocks belonging to `cache_salt` and deletes their backing files.
    pub async fn purge_salt(&self, cache_salt: &str) -> Result<usize, InferError> {
        let paths = self.collect_purge_paths(cache_salt);
        let removed_count = paths.len();
        for path in paths {
            remove_file_if_present(&path).await?;
        }
        Ok(removed_count)
    }
}

fn evict_for_capacity_in_memory(
    guard: &mut NvmePoolIndex,
    max_disk_bytes: u64,
    incoming_bytes: u64,
) -> Vec<EvictedDiskBlock> {
    let mut evicted = Vec::new();
    while guard.used_bytes.saturating_add(incoming_bytes) > max_disk_bytes {
        let Some(oldest_key) = guard
            .entries
            .iter()
            .min_by_key(|(_, meta)| meta.last_used_seq)
            .map(|(k, _)| k.clone())
        else {
            break;
        };
        if let Some(meta) = guard.entries.remove(&oldest_key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(meta.size_bytes);
            evicted.push(EvictedDiskBlock {
                salt: oldest_key.0,
                block_hash: oldest_key.1,
                path: meta.path,
            });
        }
    }
    evicted
}

fn write_atomic_sync(
    root_dir: &Path,
    final_path: &Path,
    nonce: u64,
    payload: &[u8],
) -> Result<(), InferError> {
    std::fs::create_dir_all(root_dir)?;
    let file_stem = final_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("block");
    let tmp_path = root_dir.join(format!(".{file_stem}.{}.{nonce}.tmp", std::process::id()));
    let mut file = File::create(&tmp_path)?;
    if let Err(err) = file.write_all(payload) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(InferError::Io(err));
    }
    drop(file);
    if let Err(err) = std::fs::rename(&tmp_path, final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(InferError::Io(err));
    }
    Ok(())
}

fn remove_file_if_present_sync(path: &Path) -> Result<(), InferError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(InferError::Io(err)),
    }
}

async fn write_atomic(
    root_dir: &Path,
    final_path: &Path,
    nonce: u64,
    payload: &[u8],
) -> Result<(), InferError> {
    tokio::fs::create_dir_all(root_dir).await?;
    let file_stem = final_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("block");
    let tmp_path = root_dir.join(format!(".{file_stem}.{}.{nonce}.tmp", std::process::id()));
    if let Err(err) = tokio::fs::write(&tmp_path, payload).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(InferError::Io(err));
    }
    if let Err(err) = tokio::fs::rename(&tmp_path, final_path).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(InferError::Io(err));
    }
    Ok(())
}

async fn remove_file_if_present(path: &Path) -> Result<(), InferError> {
    match tokio::fs::remove_file(path).await {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(InferError::Io(err)),
    }
}

fn block_file_path(root_dir: &Path, cache_salt: &str, block_hash: &[u8; 32]) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(NVME_KEY_DOMAIN);
    hasher.update(cache_salt.as_bytes());
    hasher.update(b"\0");
    hasher.update(block_hash);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    root_dir.join(format!("{hex}.{NVME_BLOCK_EXT}"))
}

fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(BYTES_PER_F32));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect()
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::NvmeKvTierPool;

    #[tokio::test]
    async fn nvme_kv_enforces_no_disk_cache_zero_bytes_and_volatile_zeroing()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let tmp = tempfile::tempdir()?;
        let nvme_dir = tmp.path().join("nvme-l3-locked");
        let pool = NvmeKvTierPool::new(nvme_dir.clone(), 1024, dev)?;

        let mut sensitive = vec![1.25_f32, -2.5, 3.75, 9.0];
        let hash = [0xAB_u8; 32];
        let res = pool
            .spill_block("org:1:ws:2:rank:30", hash, &mut sensitive, true)
            .await;

        assert!(res.is_err());
        assert_eq!(pool.bytes_written(), 0);
        assert_eq!(pool.rejected_writes(), 1);
        assert_eq!(pool.entry_count().await, 0);
        assert!(sensitive.iter().all(|&v| v == 0.0));
        assert!(!nvme_dir.exists());

        let load_res = pool.load_block("org:1:ws:2:rank:30", hash, true).await;
        assert!(load_res.is_err());
        assert_eq!(pool.bytes_read(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn nvme_kv_roundtrips_isolates_salts_and_evicts_lru()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let tmp = tempfile::tempdir()?;
        let nvme_dir = tmp.path().join("nvme-l3");
        // Capacity = 32 bytes (2 blocks of 4 f32 = 16 bytes each)
        let pool = NvmeKvTierPool::new(nvme_dir, 32, dev)?;

        let h1 = [1_u8; 32];
        let h2 = [2_u8; 32];
        let h3 = [3_u8; 32];
        let mut b1 = vec![1.0_f32, 2.0, 3.0, 4.0];
        let mut b2 = vec![5.0_f32, 6.0, 7.0, 8.0];
        let mut b3 = vec![9.0_f32, 10.0, 11.0, 12.0];

        let r1 = pool.spill_block("tenant:a", h1, &mut b1, false).await?;
        assert_eq!(r1.bytes_written, 16);
        let _r2 = pool.spill_block("tenant:a", h2, &mut b2, false).await?;
        assert_eq!(pool.bytes_written(), 32);
        assert_eq!(pool.used_bytes().await, 32);

        // Touch b1 so b2 becomes the LRU victim
        let loaded_b1 = pool
            .load_block("tenant:a", h1, false)
            .await?
            .ok_or_else(|| std::io::Error::other("missing b1"))?;
        assert_eq!(loaded_b1, b1);
        assert_eq!(pool.bytes_read(), 16);

        // Cross-tenant isolation even with identical block_hash
        assert!(pool.load_block("tenant:b", h1, false).await?.is_none());

        // Spilling b3 evicts b2 (LRU)
        let r3 = pool.spill_block("tenant:a", h3, &mut b3, false).await?;
        assert_eq!(r3.evicted_blocks, 1);
        assert_eq!(pool.eviction_count(), 1);
        assert_eq!(pool.entry_count().await, 2);
        assert!(pool.load_block("tenant:a", h2, false).await?.is_none());
        assert_eq!(pool.load_block("tenant:a", h3, false).await?, Some(b3));

        // Purge tenant:a cleans up remaining files
        let purged = pool.purge_salt("tenant:a").await?;
        assert_eq!(purged, 2);
        assert_eq!(pool.used_bytes().await, 0);
        Ok(())
    }
}
