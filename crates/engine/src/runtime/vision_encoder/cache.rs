//! Bounded in-memory LRU cache for single-attachment multimodal encoder features.
//!
//! Strictly keyed by `(media_sha256, encoder_fingerprint, preprocess_cfg_hash, dtype_tag, cache_salt)`
//! with zero disk persistence. Entries tagged `no_disk_cache == true` set `volatile_zeroize = true`
//! so every `f32` embedding element is overwritten with `0.0` in safe Rust on eviction or `Drop`.

use std::collections::{HashMap, VecDeque};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::InferError;
use crate::placement::config::VisionConfig;
use crate::runtime::vision::{EncodedMediaSpan, MediaKind, MultimodalEncoder};

/// Default upper bound on cached encoded feature bytes (64 MiB).
pub const DEFAULT_VISION_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Default upper bound on cached attachment entries (64 entries).
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 64;
/// Feature buffer element type tag (`f32`).
pub const CACHE_DTYPE_TAG_F32: u8 = 1;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Multi-tenant & config-isolated lookup key for [`VisionFeatureCache`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VisionFeatureCacheKey {
    pub media_sha256: [u8; 32],
    pub encoder_fingerprint: u64,
    pub preprocess_cfg_hash: u64,
    pub dtype_tag: u8,
    pub cache_salt: String,
}

/// Atomic counters tracking hits, misses, encoder invocations, evictions, and volatile zeroing.
#[derive(Debug, Default)]
pub struct VisionFeatureCacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    encode_calls: AtomicU64,
    evictions: AtomicU64,
    volatile_zeroized_entries: AtomicU64,
    volatile_zeroized_floats: AtomicU64,
}

impl VisionFeatureCacheStats {
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn encode_calls(&self) -> u64 {
        self.encode_calls.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn volatile_zeroized_entries(&self) -> u64 {
        self.volatile_zeroized_entries.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn volatile_zeroized_floats(&self) -> u64 {
        self.volatile_zeroized_floats.load(Ordering::Relaxed)
    }
}

/// Point-in-time snapshot of [`VisionFeatureCache`] occupancy and counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionFeatureCacheSnapshot {
    pub max_bytes: usize,
    pub max_entries: usize,
    pub used_bytes: usize,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub encode_calls: u64,
    pub evictions: u64,
    pub volatile_zeroized_entries: u64,
    pub volatile_zeroized_floats: u64,
}

/// Overwrites every element of `buf` with `0.0` using `black_box` to inhibit dead-store elimination.
pub fn volatile_zeroize_f32_slice(buf: &mut [f32]) {
    for val in buf.iter_mut() {
        *val = 0.0_f32;
    }
    black_box(buf);
}

#[derive(Debug)]
struct CachedFeatureEntry {
    span: EncodedMediaSpan,
    byte_size: usize,
    volatile_zeroize: bool,
    stats: Arc<VisionFeatureCacheStats>,
}

impl Drop for CachedFeatureEntry {
    fn drop(&mut self) {
        if self.volatile_zeroize {
            let count = self.span.embeddings.len();
            volatile_zeroize_f32_slice(&mut self.span.embeddings);
            self.stats
                .volatile_zeroized_entries
                .fetch_add(1, Ordering::Relaxed);
            self.stats
                .volatile_zeroized_floats
                .fetch_add(count as u64, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Default)]
struct VisionFeatureCacheInner {
    map: HashMap<VisionFeatureCacheKey, CachedFeatureEntry>,
    lru: VecDeque<VisionFeatureCacheKey>,
    used_bytes: usize,
}

/// Thread-safe bounded LRU memory cache for single-attachment encoded features.
#[derive(Debug)]
pub struct VisionFeatureCache {
    max_bytes: usize,
    max_entries: usize,
    inner: Mutex<VisionFeatureCacheInner>,
    stats: Arc<VisionFeatureCacheStats>,
}

impl Default for VisionFeatureCache {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionFeatureCache {
    /// Creates a cache with the default limits (`64 MiB` / `64` entries).
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_VISION_CACHE_MAX_BYTES, DEFAULT_VISION_CACHE_MAX_ENTRIES)
    }

    /// Creates a cache with explicit byte and entry limits.
    #[must_use]
    pub fn with_limits(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            max_bytes,
            max_entries,
            inner: Mutex::new(VisionFeatureCacheInner::default()),
            stats: Arc::new(VisionFeatureCacheStats::default()),
        }
    }

    /// Returns a shared handle to atomic cache counters (observable even after cache `Drop`).
    #[must_use]
    pub fn stats_handle(&self) -> Arc<VisionFeatureCacheStats> {
        Arc::clone(&self.stats)
    }

    /// Returns a snapshot of current cache occupancy and counters.
    #[must_use]
    pub fn snapshot(&self) -> VisionFeatureCacheSnapshot {
        let (used_bytes, entries) = self
            .inner
            .lock()
            .map_or((0, 0), |g| (g.used_bytes, g.map.len()));
        VisionFeatureCacheSnapshot {
            max_bytes: self.max_bytes,
            max_entries: self.max_entries,
            used_bytes,
            entries,
            hits: self.stats.hits(),
            misses: self.stats.misses(),
            encode_calls: self.stats.encode_calls(),
            evictions: self.stats.evictions(),
            volatile_zeroized_entries: self.stats.volatile_zeroized_entries(),
            volatile_zeroized_floats: self.stats.volatile_zeroized_floats(),
        }
    }

    /// Looks up `key`; on miss, runs `encode_fn`, validates the span, and inserts it into LRU.
    ///
    /// Never writes to disk. When `no_disk_cache == true`, marks the entry `volatile_zeroize = true`
    /// so its `Vec<f32>` buffer is explicitly zeroed on eviction or `Drop`.
    pub fn get_or_encode_with<F>(
        &self,
        key: VisionFeatureCacheKey,
        no_disk_cache: bool,
        encode_fn: F,
    ) -> Result<EncodedMediaSpan, InferError>
    where
        F: FnOnce() -> Result<EncodedMediaSpan, InferError>,
    {
        if self.max_bytes > 0 && self.max_entries > 0 {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.map.get_mut(&key) {
                if no_disk_cache {
                    entry.volatile_zeroize = true;
                }
                let hit_span = entry.span.clone();
                touch_lru(&mut guard.lru, &key);
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit_span);
            }
        }

        self.stats.misses.fetch_add(1, Ordering::Relaxed);
        self.stats.encode_calls.fetch_add(1, Ordering::Relaxed);
        let span = encode_fn()?;
        span.validate()?;

        let entry_bytes = span.embeddings.len().saturating_mul(std::mem::size_of::<f32>());
        if self.max_bytes == 0 || self.max_entries == 0 || entry_bytes > self.max_bytes {
            return Ok(span);
        }

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.map.get_mut(&key) {
            if no_disk_cache {
                existing.volatile_zeroize = true;
            }
            let hit_span = existing.span.clone();
            touch_lru(&mut guard.lru, &key);
            return Ok(hit_span);
        }

        while guard.map.len() >= self.max_entries
            || guard.used_bytes.saturating_add(entry_bytes) > self.max_bytes
        {
            let Some(victim_key) = guard.lru.pop_front() else {
                break;
            };
            if let Some(evicted) = guard.map.remove(&victim_key) {
                guard.used_bytes = guard.used_bytes.saturating_sub(evicted.byte_size);
                self.stats.evictions.fetch_add(1, Ordering::Relaxed);
                drop(evicted);
            }
        }

        guard.used_bytes = guard.used_bytes.saturating_add(entry_bytes);
        guard.lru.push_back(key.clone());
        guard.map.insert(
            key,
            CachedFeatureEntry {
                span: span.clone(),
                byte_size: entry_bytes,
                volatile_zeroize: no_disk_cache,
                stats: Arc::clone(&self.stats),
            },
        );
        Ok(span)
    }

    /// Removes all entries matching `cache_salt`, triggering volatile zeroing for `no_disk_cache` entries.
    pub fn purge_salt(&self, cache_salt: &str) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let keys: Vec<VisionFeatureCacheKey> = guard
            .map
            .keys()
            .filter(|k| k.cache_salt == cache_salt)
            .cloned()
            .collect();
        for key in keys {
            if let Some(removed) = guard.map.remove(&key) {
                guard.used_bytes = guard.used_bytes.saturating_sub(removed.byte_size);
                self.stats.evictions.fetch_add(1, Ordering::Relaxed);
                drop(removed);
            }
            remove_lru(&mut guard.lru, &key);
        }
    }

    /// Clears all cached entries, triggering volatile zeroing for `no_disk_cache` entries.
    pub fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lru.clear();
        guard.used_bytes = 0;
        for (_, entry) in guard.map.drain() {
            self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            drop(entry);
        }
    }
}

fn touch_lru(lru: &mut VecDeque<VisionFeatureCacheKey>, key: &VisionFeatureCacheKey) {
    remove_lru(lru, key);
    lru.push_back(key.clone());
}

fn remove_lru(lru: &mut VecDeque<VisionFeatureCacheKey>, key: &VisionFeatureCacheKey) {
    if let Some(pos) = lru.iter().position(|existing| existing == key) {
        lru.remove(pos);
    }
}

fn fnv_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_update_str(hash: &mut u64, s: &str) {
    fnv_update(hash, &(s.len() as u64).to_le_bytes());
    fnv_update(hash, s.as_bytes());
}

/// Computes a deterministic 64-bit hash covering preprocessing & vision geometry parameters.
#[must_use]
pub fn compute_preprocess_cfg_hash(
    vision_cfg: Option<&VisionConfig>,
    kind: MediaKind,
    mime_type: &str,
    output_hidden_size: usize,
) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    fnv_update_str(&mut h, kind.as_str());
    fnv_update_str(&mut h, mime_type);
    fnv_update(&mut h, &(output_hidden_size as u64).to_le_bytes());
    if let Some(cfg) = vision_cfg {
        fnv_update(&mut h, &[1]);
        fnv_update_str(&mut h, &cfg.model_type);
        fnv_update(&mut h, &(cfg.hidden_size as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.intermediate_size as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.num_hidden_layers as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.num_attention_heads as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.head_dim as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.patch_size as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.pooling_kernel_size as u64).to_le_bytes());
        fnv_update(&mut h, &(cfg.spatial_merge_size as u64).to_le_bytes());
        fnv_update(&mut h, &cfg.rope_theta.to_bits().to_le_bytes());
        fnv_update(&mut h, &cfg.rms_norm_eps.to_bits().to_le_bytes());
        fnv_update(&mut h, &[u8::from(cfg.use_clipped_linears)]);
        fnv_update(&mut h, &(cfg.max_image_side as u64).to_le_bytes());
        fnv_update(&mut h, &[u8::from(cfg.do_normalize)]);
        for v in cfg.image_mean {
            fnv_update(&mut h, &v.to_bits().to_le_bytes());
        }
        for v in cfg.image_std {
            fnv_update(&mut h, &v.to_bits().to_le_bytes());
        }
        fnv_update(&mut h, &(cfg.temporal_patch_size as u64).to_le_bytes());
        match cfg.mrope_section {
            Some(sec) => {
                fnv_update(&mut h, &[1]);
                for v in sec {
                    fnv_update(&mut h, &(v as u64).to_le_bytes());
                }
            }
            None => fnv_update(&mut h, &[0]),
        }
        match cfg.window_size {
            Some(ws) => {
                fnv_update(&mut h, &[1]);
                fnv_update(&mut h, &(ws as u64).to_le_bytes());
            }
            None => fnv_update(&mut h, &[0]),
        }
        fnv_update(&mut h, &(cfg.fullatt_block_indexes.len() as u64).to_le_bytes());
        for &idx in &cfg.fullatt_block_indexes {
            fnv_update(&mut h, &(idx as u64).to_le_bytes());
        }
    } else {
        fnv_update(&mut h, &[0]);
    }
    h
}

/// Computes a deterministic 64-bit encoder fingerprint within a [`super::MultimodalRegistry`].
#[must_use]
pub fn compute_encoder_fingerprint(
    encoder_slot: usize,
    encoder: &dyn MultimodalEncoder,
    preprocess_cfg_hash: u64,
) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    fnv_update(&mut h, &(encoder_slot as u64).to_le_bytes());
    fnv_update(&mut h, &(encoder.output_hidden_size() as u64).to_le_bytes());
    fnv_update(&mut h, &preprocess_cfg_hash.to_le_bytes());
    for kind in encoder.supported_kinds() {
        fnv_update_str(&mut h, kind.as_str());
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::vision::MediaKind;

    fn dummy_span(sha256: [u8; 32], fill_val: f32, floats: usize) -> EncodedMediaSpan {
        EncodedMediaSpan {
            kind: MediaKind::Image,
            num_tokens: 1,
            hidden_size: floats,
            embeddings: vec![fill_val; floats],
            sha256,
            grid_thw: None,
            spatial_merge_size: 1,
        }
    }

    fn key(tag: u8, salt: &str) -> VisionFeatureCacheKey {
        VisionFeatureCacheKey {
            media_sha256: [tag; 32],
            encoder_fingerprint: 42,
            preprocess_cfg_hash: 7,
            dtype_tag: CACHE_DTYPE_TAG_F32,
            cache_salt: salt.to_owned(),
        }
    }

    #[test]
    fn cache_hits_misses_salt_isolation_and_lru_eviction_work()
    -> Result<(), Box<dyn std::error::Error>> {
        // 2 entries max, 32 bytes max (2 entries of 4 f32 = 16 bytes each)
        let cache = VisionFeatureCache::with_limits(32, 2);
        let k1 = key(1, "tenant:a");
        let k1_salt_b = key(1, "tenant:b");
        let k2 = key(2, "tenant:a");
        let k3 = key(3, "tenant:a");

        // Miss -> encode -> hit
        let s1 = cache.get_or_encode_with(k1.clone(), false, || Ok(dummy_span([1; 32], 0.5, 4)))?;
        let s1_again =
            cache.get_or_encode_with(k1.clone(), false, || panic!("must not re-encode on cache hit"))?;
        assert_eq!(s1, s1_again);

        // Salt change isolates and misses
        let _s1_b =
            cache.get_or_encode_with(k1_salt_b.clone(), false, || Ok(dummy_span([1; 32], 0.75, 4)))?;
        let snap = cache.snapshot();
        assert_eq!((snap.hits, snap.misses, snap.encode_calls, snap.entries), (1, 2, 2, 2));

        // Touch k1 so k1_salt_b is LRU, then insert k2 -> evicts k1_salt_b
        let _ = cache.get_or_encode_with(k1.clone(), false, || panic!("k1 should still be cached"))?;
        let _ = cache.get_or_encode_with(k2, false, || Ok(dummy_span([2; 32], 0.25, 4)))?;
        let snap = cache.snapshot();
        assert_eq!((snap.entries, snap.evictions), (2, 1));

        // Insert k3 -> evicts k1
        let _ = cache.get_or_encode_with(k3, false, || Ok(dummy_span([3; 32], 0.9, 4)))?;
        let snap = cache.snapshot();
        assert_eq!((snap.entries, snap.evictions), (2, 2));
        // Non-no_disk_cache entries should not report volatile zeroing
        assert_eq!(snap.volatile_zeroized_entries, 0);
        Ok(())
    }

    #[test]
    fn no_disk_cache_volatile_zeroizes_on_eviction_and_drop()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut raw_buf = vec![1.25_f32, -2.5, 3.75, 4.0];
        volatile_zeroize_f32_slice(&mut raw_buf);
        assert!(raw_buf.iter().all(|&v| v == 0.0));

        let cache = VisionFeatureCache::with_limits(64, 1);
        let stats = cache.stats_handle();

        // First no_disk_cache entry (8 floats = 32 bytes)
        let _ = cache.get_or_encode_with(key(10, "secret"), true, || {
            Ok(dummy_span([10; 32], 0.42, 8))
        })?;
        assert_eq!(stats.volatile_zeroized_entries(), 0);

        // Second no_disk_cache entry (6 floats = 24 bytes) evicts the first
        let _ = cache.get_or_encode_with(key(11, "secret"), true, || {
            Ok(dummy_span([11; 32], 0.84, 6))
        })?;
        assert_eq!(stats.evictions(), 1);
        assert_eq!(stats.volatile_zeroized_entries(), 1);
        assert_eq!(stats.volatile_zeroized_floats(), 8);

        // Dropping the cache volatile-zeroes the remaining entry
        drop(cache);
        assert_eq!(stats.volatile_zeroized_entries(), 2);
        assert_eq!(stats.volatile_zeroized_floats(), 14);
        Ok(())
    }
}
