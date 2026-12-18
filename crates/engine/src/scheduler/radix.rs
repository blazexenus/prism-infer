//! L3 Three-tier Radix Prefix Cache (L1/L2 RAM -> L3 NVMe SSD + Sparse GDN Anchor Store)
//! with strict `cache_salt` tenant isolation, rotational HDD rejection, atomic `.nvkv`
//! disk spills, disk-wide `purge_salt` deletion, and `no_disk_cache` volatile-zero hard lock.

use std::collections::BTreeMap;
use std::fmt::Write as _;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use prism_hal::HalDevice;
use sha2::{Digest, Sha256};

mod prefix_split;
#[cfg(test)]
mod split_tests;

use self::prefix_split::{find_best_disk_match, find_best_ram_match};
use crate::scheduler::kv_pool::{
    GdnAnchorSnapshot, kv_snapshot_allows_prefix_slice, slice_kv_snapshot_prefix,
};
use crate::scheduler::nvme_kv::NvmeKvTierPool;

const MEDIA_SALT_DOMAIN: &[u8] = b"prism.radix.media_salt.v1\0";
const L3_DISK_DOMAIN: &[u8] = b"prism.radix.l3.nvkv.v3\0";
const DEFAULT_L3_MAX_DISK_BYTES: u64 = 64 * 1024 * 1024 * 1024;
const MIN_DEFAULT_GDN_ANCHOR_BYTES: usize = 64 * 1024;

type RadixBucketKey = (String, String, String);
#[cfg(test)]
type BeforeDiskWriteHook = Arc<dyn Fn(&Path) + Send + Sync>;

/// Mixes a tenant/taint `base_salt` with ordered media-frame SHA-256 digests (`[u8; 32]`)
/// so multimodal prefixes are strictly isolated by both tenant salt and exact media frame content.
pub fn mix_media_frame_salt(base_salt: &str, media_frame_hashes: &[[u8; 32]]) -> String {
    if media_frame_hashes.is_empty() {
        return base_salt.to_owned();
    }
    let mut hasher = Sha256::new();
    hasher.update(MEDIA_SALT_DOMAIN);
    hasher.update((base_salt.len() as u64).to_le_bytes());
    hasher.update(base_salt.as_bytes());
    hasher.update((media_frame_hashes.len() as u64).to_le_bytes());
    for frame_hash in media_frame_hashes {
        hasher.update(frame_hash);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    format!("{base_salt}:mm:{hex}")
}

#[derive(Debug, Clone)]
struct RadixEntry {
    tokens: Vec<u32>,
    kv_snapshot: Vec<f32>,
    no_disk_cache: bool,
    last_used_seq: u64,
}

#[derive(Debug, Clone)]
struct L3DiskEntry {
    tokens: Vec<u32>,
    block_hash: [u8; 32],
    last_used_seq: u64,
    allows_prefix_slice: bool,
}

#[derive(Debug, Default)]
struct RadixInner {
    /// Keyed by `(cache_salt, model_id, weight_fingerprint)` for strict multi-tenant,
    /// taint-rank, and hot-reload model weight version isolation.
    buckets: BTreeMap<RadixBucketKey, Vec<RadixEntry>>,
    l3_disk_buckets: BTreeMap<RadixBucketKey, Vec<L3DiskEntry>>,
    purge_epochs: BTreeMap<String, u64>,
    total_floats: usize,
    active_max_floats_in_ram: usize,
    pressure_baseline_floats: Option<usize>,
    tick: u64,
}

struct PendingDiskSpill {
    key: RadixBucketKey,
    tokens: Vec<u32>,
    kv_snapshot: Vec<f32>,
    last_used_seq: u64,
    purge_epoch: u64,
}

/// Computes the real physical byte footprint of a [`GdnAnchorSnapshot`] and its token prefix
/// (`conv_state` floats + `ssm_state` recurrent floats + `prefix_tokens` u32 IDs).
#[must_use]
pub fn gdn_anchor_physical_bytes(prefix_tokens: &[u32], snapshot: &GdnAnchorSnapshot) -> usize {
    let float_bytes = snapshot
        .total_elems()
        .saturating_mul(std::mem::size_of::<f32>());
    let token_bytes = prefix_tokens
        .len()
        .saturating_mul(std::mem::size_of::<u32>());
    float_bytes.saturating_add(token_bytes)
}

#[derive(Debug, Clone)]
struct ByteAnchoredEntry {
    prefix_tokens: Vec<u32>,
    snapshot: GdnAnchorSnapshot,
    byte_size: usize,
    created_seq: u64,
}

#[derive(Debug)]
struct ByteBudgetGdnAnchorStore {
    buckets: BTreeMap<(String, String), Vec<ByteAnchoredEntry>>,
    max_bytes: usize,
    total_bytes: usize,
    total_snapshots: usize,
    pressure_baseline_bytes: Option<usize>,
    tick: u64,
}

impl ByteBudgetGdnAnchorStore {
    fn new(max_bytes: usize) -> Self {
        Self {
            buckets: BTreeMap::new(),
            max_bytes,
            total_bytes: 0,
            total_snapshots: 0,
            pressure_baseline_bytes: None,
            tick: 0,
        }
    }

    fn set_budget_bytes(&mut self, max_bytes: usize, device: &HalDevice) {
        self.max_bytes = max_bytes;
        self.evict_until_bytes(self.max_bytes, device);
    }

    fn insert_anchor(
        &mut self,
        cache_salt: &str,
        model_id: &str,
        prefix_tokens: Vec<u32>,
        mut snapshot: GdnAnchorSnapshot,
        device: &HalDevice,
    ) {
        if prefix_tokens.is_empty() {
            if snapshot.no_disk_cache {
                snapshot.secure_zero(device);
            }
            return;
        }
        let byte_size = gdn_anchor_physical_bytes(&prefix_tokens, &snapshot);
        if byte_size > self.max_bytes {
            if snapshot.no_disk_cache {
                snapshot.secure_zero(device);
            }
            return;
        }

        self.tick = self.tick.saturating_add(1);
        snapshot.last_used_seq = self.tick;

        let key = (cache_salt.to_owned(), model_id.to_owned());
        let bucket = self.buckets.entry(key).or_default();
        if let Some(existing) = bucket.iter_mut().find(|e| e.prefix_tokens == prefix_tokens) {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(existing.byte_size)
                .saturating_add(byte_size);
            existing.snapshot.secure_zero(device);
            existing.snapshot = snapshot;
            existing.byte_size = byte_size;
            existing.created_seq = self.tick;
        } else {
            bucket.push(ByteAnchoredEntry {
                prefix_tokens,
                snapshot,
                byte_size,
                created_seq: self.tick,
            });
            self.total_bytes = self.total_bytes.saturating_add(byte_size);
            self.total_snapshots = self.total_snapshots.saturating_add(1);
        }

        self.evict_to_budget(device);
    }

    fn evict_to_budget(&mut self, device: &HalDevice) {
        self.evict_until_bytes(self.max_bytes, device);
    }

    fn evict_until_bytes(&mut self, limit_bytes: usize, device: &HalDevice) {
        while self.total_bytes > limit_bytes {
            let victim = self
                .buckets
                .iter()
                .flat_map(|(bkey, entries)| {
                    entries.iter().enumerate().map(move |(idx, entry)| {
                        let is_superseded = entries.iter().any(|other| {
                            other.created_seq > entry.created_seq
                                && other.prefix_tokens.len() > entry.prefix_tokens.len()
                                && other.prefix_tokens.starts_with(&entry.prefix_tokens)
                        });
                        // Deprioritize superseded intermediate anchors so active session tips stay resident.
                        (bkey, idx, !is_superseded, entry.snapshot.last_used_seq)
                    })
                })
                .min_by_key(|(_, _, keep_priority, seq)| (*keep_priority, *seq))
                .map(|(bkey, idx, _, _)| (bkey.clone(), idx));
            let Some((evict_key, evict_idx)) = victim else {
                break;
            };
            let remove_bucket = if let Some(entries) = self.buckets.get_mut(&evict_key) {
                let mut evicted = entries.swap_remove(evict_idx);
                self.total_bytes = self.total_bytes.saturating_sub(evicted.byte_size);
                self.total_snapshots = self.total_snapshots.saturating_sub(1);
                evicted.snapshot.secure_zero(device);
                entries.is_empty()
            } else {
                false
            };
            if remove_bucket {
                self.buckets.remove(&evict_key);
            }
        }
    }

    fn find_nearest_ancestor(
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
            .filter(|(_, e)| {
                e.prefix_tokens.len() <= prompt_tokens.len()
                    && prompt_tokens.starts_with(&e.prefix_tokens)
            })
            .max_by_key(|(_, e)| e.prefix_tokens.len())
            .map(|(idx, _)| idx)?;
        entries[best_idx].snapshot.last_used_seq = tick;
        Some(&entries[best_idx].snapshot)
    }

    fn purge_salt(&mut self, cache_salt: &str, device: &HalDevice) {
        let keys: Vec<(String, String)> = self
            .buckets
            .keys()
            .filter(|(s, _)| s == cache_salt)
            .cloned()
            .collect();
        for key in keys {
            if let Some(mut entries) = self.buckets.remove(&key) {
                for entry in &mut entries {
                    self.total_bytes = self.total_bytes.saturating_sub(entry.byte_size);
                    self.total_snapshots = self.total_snapshots.saturating_sub(1);
                    entry.snapshot.secure_zero(device);
                }
            }
        }
    }
}

pub struct RadixPrefixCache {
    inner: Mutex<RadixInner>,
    gdn_anchors: Mutex<ByteBudgetGdnAnchorStore>,
    max_floats_in_ram: usize,
    base_gdn_budget_bytes: AtomicUsize,
    nvme_pool: Option<Arc<NvmeKvTierPool>>,
    device: HalDevice,
    #[cfg(test)]
    before_disk_write_hook: Mutex<Option<BeforeDiskWriteHook>>,
}

impl RadixPrefixCache {
    fn lock_inner(&self) -> MutexGuard<'_, RadixInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn new(device: HalDevice, max_mb_in_ram: usize, l3_nvme_dir: Option<PathBuf>) -> Self {
        Self::with_nvme_limit(
            device,
            max_mb_in_ram,
            l3_nvme_dir,
            DEFAULT_L3_MAX_DISK_BYTES,
        )
    }

    pub fn with_nvme_limit(
        device: HalDevice,
        max_mb_in_ram: usize,
        l3_nvme_dir: Option<PathBuf>,
        l3_max_disk_bytes: u64,
    ) -> Self {
        let max_floats = max_mb_in_ram
            .max(1)
            .saturating_mul(1024 * 1024 / std::mem::size_of::<f32>());
        let default_gdn_budget_bytes = (max_floats.saturating_mul(std::mem::size_of::<f32>()) / 4)
            .max(MIN_DEFAULT_GDN_ANCHOR_BYTES);
        let nvme_pool = l3_nvme_dir.and_then(|dir| {
            if dir.as_os_str().is_empty() || l3_max_disk_bytes < std::mem::size_of::<f32>() as u64
            {
                return None;
            }
            match NvmeKvTierPool::new(dir.clone(), l3_max_disk_bytes, device.clone()) {
                Ok(pool) => Some(Arc::new(pool)),
                Err(err) => {
                    tracing::warn!(
                        path = %dir.display(),
                        error = %err,
                        "disabling L3 NVMe KV tier"
                    );
                    None
                }
            }
        });
        Self {
            inner: Mutex::new(RadixInner {
                active_max_floats_in_ram: max_floats,
                ..RadixInner::default()
            }),
            gdn_anchors: Mutex::new(ByteBudgetGdnAnchorStore::new(default_gdn_budget_bytes)),
            max_floats_in_ram: max_floats,
            base_gdn_budget_bytes: AtomicUsize::new(default_gdn_budget_bytes),
            nvme_pool,
            device,
            #[cfg(test)]
            before_disk_write_hook: Mutex::new(None),
        }
    }

    /// Returns the attached L3 NVMe KV tier pool when disk spillover is active.
    #[must_use]
    pub fn nvme_pool(&self) -> Option<&Arc<NvmeKvTierPool>> {
        self.nvme_pool.as_ref()
    }

    /// Total bytes written to the L3 NVMe KV tier across the lifetime of this cache.
    #[must_use]
    pub fn nvme_bytes_written(&self) -> u64 {
        self.nvme_pool
            .as_ref()
            .map_or(0, |pool| pool.bytes_written())
    }

    /// Total bytes read back from the L3 NVMe KV tier across the lifetime of this cache.
    #[must_use]
    pub fn nvme_bytes_read(&self) -> u64 {
        self.nvme_pool.as_ref().map_or(0, |pool| pool.bytes_read())
    }

    /// Total blocks evicted from the L3 NVMe KV tier under disk capacity pressure.
    #[must_use]
    pub fn nvme_eviction_count(&self) -> u64 {
        self.nvme_pool
            .as_ref()
            .map_or(0, |pool| pool.eviction_count())
    }

    /// Configured L3 NVMe disk capacity limit in bytes (`0` when L3 NVMe is disabled).
    #[must_use]
    pub fn l3_max_disk_bytes(&self) -> u64 {
        self.nvme_pool
            .as_ref()
            .map_or(0, |pool| pool.max_disk_bytes())
    }

    /// Configures the physical byte budget (`max_gdn_anchor_bytes`) for sparse GDN anchors,
    /// evicting LRU anchors immediately if existing cached entries exceed the new budget.
    #[must_use]
    pub fn with_gdn_anchor_budget_bytes(self, max_gdn_anchor_bytes: usize) -> Self {
        self.base_gdn_budget_bytes
            .store(max_gdn_anchor_bytes, std::sync::atomic::Ordering::Relaxed);
        if let Ok(mut guard) = self.gdn_anchors.lock() {
            guard.set_budget_bytes(max_gdn_anchor_bytes, &self.device);
        }
        self
    }

    /// Total physical host RAM bytes currently retained across L1/L2 KV snapshots
    /// (`Vec<f32>`) and sparse GDN anchor snapshots.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let kv_bytes = self
            .lock_inner()
            .total_floats
            .saturating_mul(std::mem::size_of::<f32>());
        kv_bytes.saturating_add(self.gdn_anchor_used_bytes())
    }

    /// Active soft RAM budget (bytes) enforced by the prefix KV tier after pressure scaling.
    #[must_use]
    pub fn active_ram_budget_bytes(&self) -> usize {
        self.lock_inner()
            .active_max_floats_in_ram
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Unscaled maximum RAM budget (bytes) configured at construction.
    #[must_use]
    pub const fn max_ram_budget_bytes(&self) -> usize {
        self.max_floats_in_ram
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Applies an OS memory pressure ratio (`0.0..=1.0`) to both RAM KV prefix budget and
    /// GDN anchor budget, evicting oldest entries to L3 disk (or dropping/zeroing `Vec<f32>`
    /// payloads directly) outside the mutex lock and returning freed RAM bytes.
    pub fn apply_memory_pressure_ratio(&self, ratio: f64) -> usize {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let target_floats = ((self.max_floats_in_ram as f64) * clamped).floor() as usize;
        let mut pending_spills: Vec<PendingDiskSpill> = Vec::new();
        let l3_limit = self.l3_max_disk_bytes();
        let freed_floats = {
            let mut guard = self.lock_inner();
            let prev_active = guard.active_max_floats_in_ram;
            guard.active_max_floats_in_ram = target_floats;
            let shrink_limit = if clamped >= 1.0 - 1e-9 {
                guard.pressure_baseline_floats = None;
                target_floats
            } else if target_floats > prev_active {
                target_floats
            } else {
                let resident_now = guard.total_floats;
                let baseline = guard
                    .pressure_baseline_floats
                    .unwrap_or(resident_now)
                    .max(resident_now);
                guard.pressure_baseline_floats = Some(baseline);
                let resident_target = ((baseline as f64) * clamped).floor() as usize;
                target_floats.min(resident_target)
            };
            Self::evict_ram_over_limit(
                &mut guard,
                &self.device,
                shrink_limit,
                self.nvme_pool.is_some(),
                l3_limit,
                &mut pending_spills,
            )
        };
        if let Some(pool) = self.nvme_pool.as_deref() {
            for spill in pending_spills {
                let _ = self.commit_l3_disk_spill_outside_lock(pool, spill);
            }
        }
        let base_gdn = self.base_gdn_budget_bytes.load(Ordering::Relaxed);
        let target_gdn = ((base_gdn as f64) * clamped).floor() as usize;
        let mut freed_gdn = 0usize;
        if let Ok(mut gdn) = self.gdn_anchors.lock() {
            let before = gdn.total_bytes;
            let prev_max = gdn.max_bytes;
            gdn.max_bytes = target_gdn;
            let limit_gdn = if clamped >= 1.0 - 1e-9 {
                gdn.pressure_baseline_bytes = None;
                target_gdn
            } else if target_gdn > prev_max {
                target_gdn
            } else {
                let baseline = gdn.pressure_baseline_bytes.unwrap_or(before).max(before);
                gdn.pressure_baseline_bytes = Some(baseline);
                let resident_target = ((baseline as f64) * clamped).floor() as usize;
                target_gdn.min(resident_target)
            };
            gdn.evict_until_bytes(limit_gdn, &self.device);
            freed_gdn = before.saturating_sub(gdn.total_bytes);
        }
        freed_floats
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_add(freed_gdn)
    }

    fn evict_ram_over_limit(
        guard: &mut RadixInner,
        device: &HalDevice,
        limit_floats: usize,
        has_l3_dir: bool,
        l3_max_disk_bytes: u64,
        pending_spills: &mut Vec<PendingDiskSpill>,
    ) -> usize {
        let mut freed_floats = 0usize;
        while guard.total_floats > limit_floats {
            let mut oldest: Option<(RadixBucketKey, usize, u64)> = None;
            for (bkey, entries) in &guard.buckets {
                for (idx, entry) in entries.iter().enumerate() {
                    if oldest.as_ref().is_none_or(|o| entry.last_used_seq < o.2) {
                        oldest = Some((bkey.clone(), idx, entry.last_used_seq));
                    }
                }
            }
            let Some((evict_key, evict_idx, _)) = oldest else {
                break;
            };
            let mut remove_bucket = false;
            if let Some(entries) = guard.buckets.get_mut(&evict_key) {
                let mut evicted = entries.swap_remove(evict_idx);
                let evicted_floats = evicted.kv_snapshot.len();
                guard.total_floats = guard.total_floats.saturating_sub(evicted_floats);
                freed_floats = freed_floats.saturating_add(evicted_floats);
                if evicted.no_disk_cache {
                    device.secure_zero_f32(&mut evicted.kv_snapshot);
                } else if has_l3_dir {
                    let byte_len =
                        (evicted.kv_snapshot.len() * std::mem::size_of::<f32>()) as u64;
                    if byte_len > 0 && byte_len <= l3_max_disk_bytes {
                        let purge_epoch =
                            guard.purge_epochs.get(&evict_key.0).copied().unwrap_or(0);
                        pending_spills.push(PendingDiskSpill {
                            key: evict_key.clone(),
                            tokens: evicted.tokens,
                            kv_snapshot: evicted.kv_snapshot,
                            last_used_seq: evicted.last_used_seq,
                            purge_epoch,
                        });
                    }
                }
                remove_bucket = entries.is_empty();
            }
            if remove_bucket {
                guard.buckets.remove(&evict_key);
            } else if let Some(entries) = guard.buckets.get_mut(&evict_key)
                && entries.capacity() > entries.len().saturating_mul(2).max(8)
            {
                entries.shrink_to_fit();
            }
        }
        freed_floats
    }

    /// Returns the total physical bytes currently occupied by cached GDN anchor snapshots.
    #[must_use]
    pub fn gdn_anchor_used_bytes(&self) -> usize {
        self.gdn_anchors.lock().map_or(0, |g| g.total_bytes)
    }

    /// Returns the configured physical byte budget for cached GDN anchor snapshots.
    #[must_use]
    pub fn gdn_anchor_budget_bytes(&self) -> usize {
        self.gdn_anchors.lock().map_or(0, |g| g.max_bytes)
    }

    /// Returns the number of cached GDN anchor snapshots currently retained.
    #[must_use]
    pub fn gdn_anchor_count(&self) -> usize {
        self.gdn_anchors.lock().map_or(0, |g| g.total_snapshots)
    }

    /// Finds the longest cached prefix matching `tokens` within `(cache_salt, model_id, "")`
    /// across L1/L2 RAM and (when `!no_disk_cache`) L3 NVMe SSD.
    pub fn match_prefix(
        &self,
        cache_salt: &str,
        model_id: &str,
        tokens: &[u32],
        no_disk_cache: bool,
    ) -> Option<(usize, Vec<f32>)> {
        self.match_prefix_versioned(cache_salt, model_id, "", tokens, no_disk_cache)
    }

    /// Finds the longest cached prefix matching `tokens` within
    /// `(cache_salt, model_id, weight_fingerprint)` across L1/L2 RAM and L3 NVMe SSD.
    /// Metadata only. Admission must never clone KV buffers, promote LRU entries or read disk.
    pub fn cached_prefix_len(
        &self, salt: &str, model: &str, fingerprint: &str, tokens: &[u32], no_disk: bool,
    ) -> usize {
        if tokens.is_empty() { return 0; }
        let key = (salt.to_owned(), model.to_owned(), fingerprint.to_owned());
        let guard = self.lock_inner();
        let ram_best = guard
            .buckets
            .get(&key)
            .map_or(0, |entries| {
                find_best_ram_match(entries, tokens).map_or(0, |(_, len, _)| len)
            });
        let disk_best = if no_disk {
            0
        } else {
            guard
                .l3_disk_buckets
                .get(&key)
                .map_or(0, |entries| {
                    find_best_disk_match(entries, tokens, ram_best).map_or(0, |(_, len, _)| len)
                })
        };
        ram_best.max(disk_best)
    }

    pub fn cached_anchor_len(&self, salt: &str, model: &str, fingerprint: &str, tokens: &[u32]) -> usize {
        let key = (salt.to_owned(), gdn_versioned_model_key(model, fingerprint));
        let anchors = self.gdn_anchors.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        anchors.buckets.get(&key).into_iter().flatten()
            .filter(|e| e.prefix_tokens.len() < tokens.len() && tokens.starts_with(&e.prefix_tokens))
            .map(|e| e.prefix_tokens.len()).max().unwrap_or(0)
    }

    pub fn match_prefix_versioned(
        &self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        tokens: &[u32],
        no_disk_cache: bool,
    ) -> Option<(usize, Vec<f32>)> {
        if tokens.is_empty() {
            return None;
        }
        let mut guard = self.lock_inner();
        guard.tick = guard.tick.saturating_add(1);
        let tick = guard.tick;
        let key = (
            cache_salt.to_owned(),
            model_id.to_owned(),
            weight_fingerprint.to_owned(),
        );

        let best_ram = guard
            .buckets
            .get(&key)
            .and_then(|entries| find_best_ram_match(entries, tokens));
        let best_ram_len = best_ram.map_or(0, |(_, len, _)| len);

        // Also check L3 NVMe prefix index when `!no_disk_cache` in case a longer evicted prefix lives on SSD.
        let mut best_disk: Option<([u8; 32], usize, bool)> = None;
        if !no_disk_cache
            && self.nvme_pool.is_some()
            && let Some(d_entries) = guard.l3_disk_buckets.get_mut(&key)
            && let Some((d_idx, d_len, needs_slice)) = find_best_disk_match(d_entries, tokens, best_ram_len)
        {
            d_entries[d_idx].last_used_seq = tick;
            best_disk = Some((d_entries[d_idx].block_hash, d_len, needs_slice));
        }

        if best_disk.is_none()
            && let Some((idx, hit_len, needs_slice)) = best_ram
            && let Some(entries) = guard.buckets.get_mut(&key)
        {
            let snap = if needs_slice {
                slice_kv_snapshot_prefix(&entries[idx].kv_snapshot, hit_len)
            } else {
                Some(entries[idx].kv_snapshot.clone())
            };
            if let Some(snap) = snap {
                entries[idx].last_used_seq = tick;
                return Some((hit_len, snap));
            }
        }
        drop(guard);

        if let Some((block_hash, hit_len, needs_slice)) = best_disk
            && let Some(pool) = self.nvme_pool.as_deref()
        {
            if let Ok(Some(floats)) = pool.load_block_sync(cache_salt, block_hash, no_disk_cache) {
                let maybe_snap = if needs_slice {
                    slice_kv_snapshot_prefix(&floats, hit_len)
                } else {
                    Some(floats)
                };
                if let Some(snap) = maybe_snap {
                    return Some((hit_len, snap));
                }
            }
            // Stale file missing on disk or evicted: remove index entry and fall back to RAM match if any.
            let mut guard = self.lock_inner();
            let mut remove_disk_bucket = false;
            if let Some(d_entries) = guard.l3_disk_buckets.get_mut(&key)
                && let Some(pos) = d_entries.iter().position(|e| e.block_hash == block_hash)
            {
                d_entries.swap_remove(pos);
                remove_disk_bucket = d_entries.is_empty();
            }
            if remove_disk_bucket {
                guard.l3_disk_buckets.remove(&key);
            }
            // Eviction can reorder the bucket while disk I/O runs. Re-check the tokens.
            if let Some(entries) = guard.buckets.get_mut(&key)
                && let Some((ram_idx, ram_len, ram_slice)) = find_best_ram_match(entries, tokens)
            {
                let snap = if ram_slice {
                    slice_kv_snapshot_prefix(&entries[ram_idx].kv_snapshot, ram_len)
                } else {
                    Some(entries[ram_idx].kv_snapshot.clone())
                };
                if let Some(snap) = snap {
                    entries[ram_idx].last_used_seq = tick;
                    return Some((ram_len, snap));
                }
            }
        }
        None
    }

    /// Inserts a prefix KV snapshot under `(cache_salt, model_id, "")`.
    pub fn insert_prefix(
        &self,
        cache_salt: &str,
        model_id: &str,
        tokens: Vec<u32>,
        kv_snapshot: Vec<f32>,
        no_disk_cache: bool,
    ) {
        let _ = self.insert_prefix_versioned_tracked(
            cache_salt,
            model_id,
            "",
            tokens,
            kv_snapshot,
            no_disk_cache,
        );
    }

    /// Inserts a prefix KV snapshot under `(cache_salt, model_id, "")` and returns
    /// the exact L3 NVMe bytes written during this call (`0` when `no_disk_cache` entries evict).
    pub fn insert_prefix_tracked(
        &self,
        cache_salt: &str,
        model_id: &str,
        tokens: Vec<u32>,
        kv_snapshot: Vec<f32>,
        no_disk_cache: bool,
    ) -> u64 {
        self.insert_prefix_versioned_tracked(
            cache_salt,
            model_id,
            "",
            tokens,
            kv_snapshot,
            no_disk_cache,
        )
    }

    /// Inserts a prefix KV snapshot isolated by `(cache_salt, model_id, weight_fingerprint)`.
    /// Evicted L3 disk spills are written atomically OUTSIDE `self.inner.lock()` to prevent
    /// synchronous disk IO from stalling concurrent cache readers/writers.
    pub fn insert_prefix_versioned(
        &self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        tokens: Vec<u32>,
        kv_snapshot: Vec<f32>,
        no_disk_cache: bool,
    ) {
        let _ = self.insert_prefix_versioned_tracked(
            cache_salt,
            model_id,
            weight_fingerprint,
            tokens,
            kv_snapshot,
            no_disk_cache,
        );
    }

    /// Inserts a prefix KV snapshot isolated by `(cache_salt, model_id, weight_fingerprint)` and
    /// returns the exact L3 NVMe bytes written during this call (`0` when `no_disk_cache` entries evict).
    pub fn insert_prefix_versioned_tracked(
        &self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        tokens: Vec<u32>,
        mut kv_snapshot: Vec<f32>,
        no_disk_cache: bool,
    ) -> u64 {
        if tokens.is_empty() || kv_snapshot.is_empty() {
            if no_disk_cache {
                self.device.secure_zero_f32(&mut kv_snapshot);
            }
            return 0;
        }

        let mut pending_spills: Vec<PendingDiskSpill> = Vec::new();
        let l3_limit = self.l3_max_disk_bytes();
        {
            let mut guard = self.lock_inner();
            guard.tick = guard.tick.saturating_add(1);
            let tick = guard.tick;
            let floats = kv_snapshot.len();
            let key = (
                cache_salt.to_owned(),
                model_id.to_owned(),
                weight_fingerprint.to_owned(),
            );

            let bucket = guard.buckets.entry(key).or_default();
            if let Some(existing) = bucket.iter_mut().find(|e| e.tokens == tokens) {
                existing.last_used_seq = tick;
                if no_disk_cache {
                    self.device.secure_zero_f32(&mut kv_snapshot);
                }
                return 0;
            }
            bucket.push(RadixEntry {
                tokens,
                kv_snapshot,
                no_disk_cache,
                last_used_seq: tick,
            });
            guard.total_floats = guard.total_floats.saturating_add(floats);

            // Evict oldest RAM entries when over RAM cap; collect non-confidential entries for
            // lock-free L3 disk spill after releasing `guard`.
            let limit = guard.active_max_floats_in_ram;
            Self::evict_ram_over_limit(
                &mut guard,
                &self.device,
                limit,
                self.nvme_pool.is_some(),
                l3_limit,
                &mut pending_spills,
            );
        }
        // `self.inner` mutex guard is strictly dropped before any disk IO runs.

        let mut bytes_written = 0u64;
        if let Some(pool) = self.nvme_pool.as_deref() {
            for spill in pending_spills {
                bytes_written = bytes_written
                    .saturating_add(self.commit_l3_disk_spill_outside_lock(pool, spill));
            }
        }
        bytes_written
    }

    /// Inserts a sparse GDN recurrent anchor alongside KV prefix snapshots (isolated by `(cache_salt, model_id, "")`).
    pub fn insert_gdn_anchor(
        &self,
        cache_salt: &str,
        model_id: &str,
        prefix_tokens: Vec<u32>,
        snapshot: GdnAnchorSnapshot,
    ) {
        self.insert_gdn_anchor_versioned(cache_salt, model_id, "", prefix_tokens, snapshot);
    }

    /// Inserts a sparse GDN recurrent anchor isolated by `(cache_salt, model_id, weight_fingerprint)`.
    pub fn insert_gdn_anchor_versioned(
        &self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        prefix_tokens: Vec<u32>,
        snapshot: GdnAnchorSnapshot,
    ) {
        let versioned_model = gdn_versioned_model_key(model_id, weight_fingerprint);
        if let Ok(mut guard) = self.gdn_anchors.lock() {
            guard.insert_anchor(
                cache_salt,
                &versioned_model,
                prefix_tokens,
                snapshot,
                &self.device,
            );
        }
    }

    /// Matches the nearest sparse GDN recurrent anchor prefix (`< prompt_tokens.len()`) for `(cache_salt, model_id, "")`.
    pub fn match_gdn_anchor(
        &self,
        cache_salt: &str,
        model_id: &str,
        prompt_tokens: &[u32],
    ) -> Option<GdnAnchorSnapshot> {
        self.match_gdn_anchor_versioned(cache_salt, model_id, "", prompt_tokens)
    }

    /// Matches the nearest sparse GDN recurrent anchor prefix (`< prompt_tokens.len()`)
    /// isolated by `(cache_salt, model_id, weight_fingerprint)`.
    pub fn match_gdn_anchor_versioned(
        &self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        prompt_tokens: &[u32],
    ) -> Option<GdnAnchorSnapshot> {
        if prompt_tokens.len() < 2 {
            return None;
        }
        let searchable = &prompt_tokens[..prompt_tokens.len() - 1];
        let versioned_model = gdn_versioned_model_key(model_id, weight_fingerprint);
        let mut guard = self.gdn_anchors.lock().ok()?;
        guard
            .find_nearest_ancestor(cache_salt, &versioned_model, searchable)
            .cloned()
    }

    pub fn usage_ratio(&self) -> f64 {
        let guard = self.lock_inner();
        if self.max_floats_in_ram == 0 {
            return 0.0;
        }
        (guard.total_floats as f64 / self.max_floats_in_ram as f64).min(1.0)
    }

    pub fn l3_disk_used_bytes(&self) -> u64 {
        self.nvme_pool
            .as_ref()
            .map_or(0, |pool| pool.used_bytes_sync())
    }

    /// Purges all RAM KV prefixes, GDN sparse anchors, AND L3 NVMe disk files for `cache_salt`,
    /// volatile-zeroing all `no_disk_cache` sensitive buffers (disk deletion executes outside mutex).
    pub fn purge_salt(&self, cache_salt: &str) {
        {
            let mut guard = self.lock_inner();
            let epoch_entry = guard.purge_epochs.entry(cache_salt.to_owned()).or_insert(0);
            *epoch_entry = epoch_entry.saturating_add(1);

            let ram_keys: Vec<RadixBucketKey> = guard
                .buckets
                .keys()
                .filter(|(s, _, _)| s == cache_salt)
                .cloned()
                .collect();
            for key in ram_keys {
                if let Some(mut entries) = guard.buckets.remove(&key) {
                    for entry in &mut entries {
                        guard.total_floats =
                            guard.total_floats.saturating_sub(entry.kv_snapshot.len());
                        if entry.no_disk_cache {
                            self.device.secure_zero_f32(&mut entry.kv_snapshot);
                        }
                    }
                }
            }

            let disk_keys: Vec<RadixBucketKey> = guard
                .l3_disk_buckets
                .keys()
                .filter(|(s, _, _)| s == cache_salt)
                .cloned()
                .collect();
            for key in disk_keys {
                let _ = guard.l3_disk_buckets.remove(&key);
            }
        }
        if let Some(pool) = self.nvme_pool.as_deref() {
            let _ = pool.purge_salt_sync(cache_salt);
        }
        if let Ok(mut gdn) = self.gdn_anchors.lock() {
            gdn.purge_salt(cache_salt, &self.device);
        }
    }

    fn commit_l3_disk_spill_outside_lock(
        &self,
        pool: &NvmeKvTierPool,
        mut spill: PendingDiskSpill,
    ) -> u64 {
        let byte_len = (spill.kv_snapshot.len() * std::mem::size_of::<f32>()) as u64;
        if byte_len == 0 || byte_len > pool.max_disk_bytes() {
            return 0;
        }
        let block_hash = radix_block_hash(&spill.key.1, &spill.key.2, &spill.tokens);
        let allows_prefix_slice = kv_snapshot_allows_prefix_slice(&spill.kv_snapshot, 1);

        #[cfg(test)]
        if let Ok(hook_guard) = self.before_disk_write_hook.lock()
            && let Some(hook) = hook_guard.as_ref()
        {
            let target_path = pool.block_path(&spill.key.0, &block_hash);
            hook(&target_path);
        }

        let Ok((receipt, evicted_keys)) = pool.spill_block_sync_tracked(
            &spill.key.0,
            block_hash,
            &mut spill.kv_snapshot,
            false,
        ) else {
            return 0;
        };

        let mut purged_salt: Option<String> = None;
        {
            let mut guard = self.lock_inner();
            let current_epoch = guard.purge_epochs.get(&spill.key.0).copied().unwrap_or(0);
            if current_epoch != spill.purge_epoch {
                // `purge_salt` ran concurrently while we were writing outside the lock: abort and remove.
                purged_salt = Some(spill.key.0);
            } else {
                for (ev_salt, ev_hash) in evicted_keys {
                    prune_disk_entry_by_hash(&mut guard.l3_disk_buckets, &ev_salt, ev_hash);
                }
                let d_bucket = guard.l3_disk_buckets.entry(spill.key).or_default();
                if let Some(prev_pos) = d_bucket.iter().position(|e| e.tokens == spill.tokens) {
                    let _ = d_bucket.swap_remove(prev_pos);
                }
                d_bucket.push(L3DiskEntry {
                    tokens: spill.tokens,
                    block_hash,
                    last_used_seq: spill.last_used_seq,
                    allows_prefix_slice,
                });
            }
        }
        if let Some(salt) = purged_salt {
            let _ = pool.remove_block_sync(&salt, block_hash);
        }
        receipt.bytes_written
    }
}

fn prune_disk_entry_by_hash(
    disk_buckets: &mut BTreeMap<RadixBucketKey, Vec<L3DiskEntry>>,
    cache_salt: &str,
    block_hash: [u8; 32],
) {
    let mut empty_keys = Vec::new();
    for (bkey, entries) in disk_buckets.iter_mut() {
        if bkey.0 != cache_salt {
            continue;
        }
        entries.retain(|e| e.block_hash != block_hash);
        if entries.is_empty() {
            empty_keys.push(bkey.clone());
        }
    }
    for key in empty_keys {
        disk_buckets.remove(&key);
    }
}

fn gdn_versioned_model_key(model_id: &str, weight_fingerprint: &str) -> String {
    format!("{}:{model_id}:{weight_fingerprint}", model_id.len())
}

fn radix_block_hash(model_id: &str, weight_fingerprint: &str, tokens: &[u32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(L3_DISK_DOMAIN);
    hasher.update((model_id.len() as u64).to_le_bytes());
    hasher.update(model_id.as_bytes());
    hasher.update((weight_fingerprint.len() as u64).to_le_bytes());
    hasher.update(weight_fingerprint.as_bytes());
    hasher.update((tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use crate::scheduler::kv_pool::{GdnAnchorBoundary, GdnAnchorSnapshot, GdnLayerState};

    use super::RadixPrefixCache;

    #[test]
    fn disk_spill_executes_without_holding_global_mutex_and_isolates_weight_fingerprints()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cache = Arc::new(RadixPrefixCache::with_nvme_limit(
            dev,
            1,
            Some(tmp.path().to_path_buf()),
            16 * 1024 * 1024,
        ));

        let hook_ran = Arc::new(AtomicBool::new(false));
        let mutex_was_unlocked = Arc::new(AtomicBool::new(false));
        let cache_weak = Arc::downgrade(&cache);
        let hook_ran_clone = Arc::clone(&hook_ran);
        let unlocked_clone = Arc::clone(&mutex_was_unlocked);
        if let Ok(mut hook) = cache.before_disk_write_hook.lock() {
            *hook = Some(Arc::new(move |_path| {
                hook_ran_clone.store(true, Ordering::SeqCst);
                if let Some(c) = cache_weak.upgrade() {
                    let lock_free = c.inner.try_lock().is_ok();
                    unlocked_clone.store(lock_free, Ordering::SeqCst);
                }
            }));
        }

        // Insert two 200,000-float entries (> 1MB = 262,144 floats cap) to trigger L3 spill
        cache.insert_prefix_versioned(
            "org:1:rank:10",
            "qwen3",
            "sha256:v1",
            vec![1, 2, 3, 4],
            vec![1.5_f32; 200_000],
            false,
        );
        cache.insert_prefix_versioned(
            "org:1:rank:10",
            "qwen3",
            "sha256:v2",
            vec![1, 2, 3, 4],
            vec![2.5_f32; 200_000],
            false,
        );

        assert!(hook_ran.load(Ordering::SeqCst));
        assert!(
            mutex_was_unlocked.load(Ordering::SeqCst),
            "RadixPrefixCache::inner mutex MUST NOT be held during L3 disk spill IO"
        );
        assert!(cache.l3_disk_used_bytes() > 0);

        // Same (cache_salt, model_id, tokens) with different weight_fingerprint MUST NOT collide!
        let v1_hit = cache
            .match_prefix_versioned("org:1:rank:10", "qwen3", "sha256:v1", &[1, 2, 3, 4, 5], false)
            .ok_or("expected v1 L3 disk hit")?;
        assert_eq!(v1_hit.0, 4);
        assert!((v1_hit.1[0] - 1.5).abs() < 1e-6);

        let v2_hit = cache
            .match_prefix_versioned("org:1:rank:10", "qwen3", "sha256:v2", &[1, 2, 3, 4, 5], false)
            .ok_or("expected v2 RAM hit")?;
        assert_eq!(v2_hit.0, 4);
        assert!((v2_hit.1[0] - 2.5).abs() < 1e-6);

        assert!(
            cache
                .match_prefix_versioned("org:1:rank:10", "qwen3", "sha256:v3", &[1, 2, 3, 4, 5], false)
                .is_none()
        );

        // GDN anchors are also strictly isolated by weight_fingerprint and purged by salt
        cache.insert_gdn_anchor_versioned(
            "org:1:rank:10",
            "qwen3",
            "sha256:v1",
            vec![1, 2, 3],
            GdnAnchorSnapshot {
                token_pos: 3,
                boundary: GdnAnchorBoundary::TurnEnd,
                layers: vec![GdnLayerState::new(4, 2, 1, 2, 2)],
                no_disk_cache: false,
                last_used_seq: 0,
            },
        );
        assert!(
            cache
                .match_gdn_anchor_versioned("org:1:rank:10", "qwen3", "sha256:v1", &[1, 2, 3, 4])
                .is_some()
        );
        assert!(
            cache
                .match_gdn_anchor_versioned("org:1:rank:10", "qwen3", "sha256:v2", &[1, 2, 3, 4])
                .is_none()
        );

        cache.purge_salt("org:1:rank:10");
        assert_eq!(cache.l3_disk_used_bytes(), 0);
        assert!(
            cache
                .match_prefix_versioned("org:1:rank:10", "qwen3", "sha256:v1", &[1, 2, 3, 4, 5], false)
                .is_none()
        );
        assert!(
            cache
                .match_gdn_anchor_versioned("org:1:rank:10", "qwen3", "sha256:v1", &[1, 2, 3, 4])
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn gdn_anchor_eviction_uses_physical_byte_budget_instead_of_fixed_128_count()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

        // 1. Small anchors (> 128 count) fit comfortably within a 64 KiB physical byte budget.
        let small_cache =
            RadixPrefixCache::new(dev.clone(), 1, None).with_gdn_anchor_budget_bytes(64 * 1024);
        for i in 0..200u32 {
            let snap = GdnAnchorSnapshot {
                token_pos: 2,
                boundary: GdnAnchorBoundary::TurnEnd,
                layers: vec![GdnLayerState::new(4, 2, 1, 2, 2)],
                no_disk_cache: false,
                last_used_seq: 0,
            };
            small_cache.insert_gdn_anchor_versioned(
                "org:1:rank:10",
                "qwen3.5",
                "fp:a",
                vec![i + 1, i + 1000],
                snap,
            );
        }
        assert_eq!(small_cache.gdn_anchor_count(), 200);
        assert!(small_cache.gdn_anchor_used_bytes() <= 64 * 1024);
        assert!(
            small_cache
                .match_gdn_anchor_versioned("org:1:rank:10", "qwen3.5", "fp:a", &[1, 1000, 9999])
                .is_some()
        );

        // 2. Large anchors trigger LRU eviction strictly by physical byte footprint.
        let make_large_snap = |val: f32| {
            let mut layer = GdnLayerState::new(16, 4, 4, 8, 8);
            layer.conv_state.fill(val);
            layer.ssm_state.fill(val);
            GdnAnchorSnapshot {
                token_pos: 4,
                boundary: GdnAnchorBoundary::SystemPromptEnd,
                layers: vec![layer],
                no_disk_cache: true,
                last_used_seq: 0,
            }
        };
        let tokens_a = vec![1, 2, 3, 4];
        let tokens_b = vec![10, 20, 30, 40];
        let tokens_c = vec![100, 200, 300, 400];
        let snap_a = make_large_snap(1.0);
        let one_anchor_bytes = super::gdn_anchor_physical_bytes(&tokens_a, &snap_a);
        let budget = one_anchor_bytes * 2;
        let tight_cache =
            RadixPrefixCache::new(dev, 1, None).with_gdn_anchor_budget_bytes(budget);
        assert_eq!(tight_cache.gdn_anchor_budget_bytes(), budget);

        tight_cache.insert_gdn_anchor_versioned("salt", "qwen3.5", "fp:1", tokens_a, snap_a);
        tight_cache.insert_gdn_anchor_versioned(
            "salt",
            "qwen3.5",
            "fp:1",
            tokens_b,
            make_large_snap(2.0),
        );
        assert_eq!(tight_cache.gdn_anchor_count(), 2);
        assert_eq!(tight_cache.gdn_anchor_used_bytes(), budget);

        // Touch A so B becomes LRU.
        let hit_a = tight_cache
            .match_gdn_anchor_versioned("salt", "qwen3.5", "fp:1", &[1, 2, 3, 4, 5])
            .ok_or("expected anchor A hit")?;
        assert!((hit_a.layers[0].ssm_state[0] - 1.0).abs() < 1e-6);

        // Insert C -> must evict B (LRU) while keeping A and C within physical budget.
        tight_cache.insert_gdn_anchor_versioned(
            "salt",
            "qwen3.5",
            "fp:1",
            tokens_c,
            make_large_snap(3.0),
        );
        assert_eq!(tight_cache.gdn_anchor_count(), 2);
        assert_eq!(tight_cache.gdn_anchor_used_bytes(), budget);
        assert!(
            tight_cache
                .match_gdn_anchor_versioned("salt", "qwen3.5", "fp:1", &[1, 2, 3, 4, 5])
                .is_some()
        );
        assert!(
            tight_cache
                .match_gdn_anchor_versioned("salt", "qwen3.5", "fp:1", &[10, 20, 30, 40, 50])
                .is_none()
        );
        assert!(
            tight_cache
                .match_gdn_anchor_versioned("salt", "qwen3.5", "fp:1", &[100, 200, 300, 400, 500])
                .is_some()
        );

        // Oversized single anchor (> budget) must not evict valid smaller anchors.
        let mut oversized = make_large_snap(9.0);
        oversized.layers.push(GdnLayerState::new(32, 4, 8, 8, 8));
        tight_cache.insert_gdn_anchor_versioned(
            "salt",
            "qwen3.5",
            "fp:1",
            vec![7, 8, 9, 10],
            oversized,
        );
        assert_eq!(tight_cache.gdn_anchor_count(), 2);
        assert_eq!(tight_cache.gdn_anchor_used_bytes(), budget);

        tight_cache.purge_salt("salt");
        assert_eq!(tight_cache.gdn_anchor_count(), 0);
        assert_eq!(tight_cache.gdn_anchor_used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn empty_buckets_pruned_and_pressure_sheds_ram_and_gdn_anchors()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        // 1 MiB RAM limit = 262_144 f32s; insert 2 buckets of 150_000 floats each so bucket1 is evicted.
        let cache = RadixPrefixCache::new(dev.clone(), 1, None).with_gdn_anchor_budget_bytes(8192);
        cache.insert_prefix_versioned("salt_a", "m1", "fp1", vec![1, 2], vec![1.0; 150_000], true);
        cache.insert_prefix_versioned("salt_b", "m1", "fp1", vec![3, 4], vec![2.0; 150_000], true);
        if let Ok(guard) = cache.inner.lock() {
            assert_eq!(guard.buckets.len(), 1);
            assert!(guard.buckets.contains_key(&(
                "salt_b".to_owned(),
                "m1".to_owned(),
                "fp1".to_owned()
            )));
        }

        // Oversized non-confidential GDN anchor (no_disk_cache=false) must NOT wipe caller's state on drop/skip,
        // and pressure shedding evicts RAM KV + GDN anchors.
        let snap_ok = GdnAnchorSnapshot {
            token_pos: 2,
            boundary: GdnAnchorBoundary::TurnEnd,
            layers: vec![GdnLayerState::new(4, 2, 1, 2, 2)],
            no_disk_cache: false,
            last_used_seq: 0,
        };
        cache.insert_gdn_anchor_versioned("salt_b", "m1", "fp1", vec![1, 2], snap_ok);
        assert_eq!(cache.gdn_anchor_count(), 1);
        let freed = cache.apply_memory_pressure_ratio(0.0);
        assert!(freed > 0);
        assert_eq!(cache.gdn_anchor_count(), 0);
        assert_eq!(cache.usage_ratio(), 0.0);
        Ok(())
    }

    #[test]
    fn radix_nvme_pool_tracks_telemetry_eviction_no_disk_cache_and_purge()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let nvme_dir = tmp.path().join("nvme-telemetry");
        // RAM limit = 1 MiB (262_144 f32s); Disk limit = 1_600_000 bytes (fits two 200k-f32 = 800KB blocks).
        let disk_limit = 2 * 200_000 * std::mem::size_of::<f32>() as u64;
        let cache = RadixPrefixCache::with_nvme_limit(
            dev,
            1,
            Some(nvme_dir.clone()),
            disk_limit,
        );
        assert_eq!(cache.l3_max_disk_bytes(), disk_limit);
        assert_eq!(cache.nvme_bytes_written(), 0);
        assert_eq!(cache.nvme_bytes_read(), 0);
        assert_eq!(cache.nvme_eviction_count(), 0);

        // Confidential entry (`no_disk_cache = true`) must NEVER spill to NVMe even under RAM eviction.
        assert_eq!(
            cache.insert_prefix_tracked("secret:tenant", "m1", vec![1, 2], vec![9.0; 200_000], true),
            0
        );
        // Second confidential/non-confidential entry evicts first from RAM.
        assert_eq!(
            cache.insert_prefix_tracked("tenant:a", "m1", vec![1, 2, 3], vec![1.0; 200_000], false),
            0
        );
        assert_eq!(cache.nvme_bytes_written(), 0);
        assert_eq!(cache.l3_disk_used_bytes(), 0);

        // Spill entry 1 (`tenant:a`) onto NVMe when entry 2 (`tenant:a`) enters RAM.
        let one_block_bytes = (200_000 * std::mem::size_of::<f32>()) as u64;
        assert_eq!(
            cache.insert_prefix_tracked("tenant:a", "m1", vec![4, 5, 6], vec![2.0; 200_000], false),
            one_block_bytes
        );
        assert_eq!(cache.nvme_bytes_written(), one_block_bytes);
        assert_eq!(cache.l3_disk_used_bytes(), one_block_bytes);

        // Reload spilled entry 1 -> updates `nvme_bytes_read()`.
        let hit1 = cache
            .match_prefix("tenant:a", "m1", &[1, 2, 3, 99], false)
            .ok_or("expected entry 1 L3 NVMe hit")?;
        assert_eq!(hit1.0, 3);
        assert_eq!(cache.nvme_bytes_read(), one_block_bytes);

        // Spill entry 2 & entry 3 -> forces 3rd block onto disk, evicting LRU block (`nvme_eviction_count == 1`).
        cache.insert_prefix("tenant:b", "m1", vec![7, 8, 9], vec![3.0; 200_000], false);
        cache.insert_prefix("tenant:b", "m1", vec![10, 11, 12], vec![4.0; 200_000], false);
        assert_eq!(cache.l3_disk_used_bytes(), disk_limit);
        assert_eq!(cache.nvme_eviction_count(), 1);
        assert_eq!(cache.nvme_bytes_written(), 3 * one_block_bytes);

        // Purging tenant:b removes its disk block and leaves tenant:a intact (or 0 if evicted).
        cache.purge_salt("tenant:a");
        cache.purge_salt("tenant:b");
        assert_eq!(cache.l3_disk_used_bytes(), 0);
        Ok(())
    }

    #[test]
    fn pressure_ratio_shrinks_partially_filled_large_budget_kv_and_gdn_physically()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cache = RadixPrefixCache::new(dev, 64, None).with_gdn_anchor_budget_bytes(8 * 1024 * 1024);
        for idx in 0..8u32 {
            cache.insert_prefix_versioned(
                &format!("tenant:{idx}"), "m1", "fp:1",
                vec![idx + 1, idx + 100], vec![1.25_f32; 131_072], false,
            );
            let mut layer = GdnLayerState::new(16, 4, 4, 8, 8);
            layer.conv_state.fill(idx as f32);
            layer.ssm_state.fill(idx as f32);
            let snap = GdnAnchorSnapshot {
                token_pos: 2, boundary: GdnAnchorBoundary::TurnEnd, layers: vec![layer],
                no_disk_cache: false, last_used_seq: 0,
            };
            cache.insert_gdn_anchor_versioned("tenant:gdn", "m1", "fp:1", vec![idx + 1, idx + 200], snap);
        }
        let initial_resident = cache.resident_bytes();
        assert!(initial_resident >= 4 * 1024 * 1024);
        let freed_warn = cache.apply_memory_pressure_ratio(0.70);
        let after_warn = cache.resident_bytes();
        assert!(freed_warn > 0 && initial_resident.saturating_sub(after_warn) == freed_warn);
        assert!(after_warn < initial_resident);
        assert_eq!(cache.apply_memory_pressure_ratio(0.70), 0);
        assert_eq!(cache.resident_bytes(), after_warn);
        let freed_crit = cache.apply_memory_pressure_ratio(0.35);
        let after_crit = cache.resident_bytes();
        assert!(freed_crit > 0 && after_warn.saturating_sub(after_crit) == freed_crit);
        assert!(after_crit <= initial_resident / 2);
        assert_eq!(cache.apply_memory_pressure_ratio(1.0), 0);
        assert_eq!(cache.active_ram_budget_bytes(), 64 * 1024 * 1024);
        assert_eq!(cache.gdn_anchor_budget_bytes(), 8 * 1024 * 1024);
        Ok(())
    }
}
