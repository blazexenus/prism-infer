//! Pure in-memory bounded-byte deterministic `ExactCache` (`temperature == 0.0`, Embedding, Rerank).
//!
//! Strictly keyed by `(cache_salt, model_id, weight_fingerprint, request_hash)` and
//! physically never writes to disk. Requests with `no_disk_cache == true` bypass cache.

use std::collections::{HashMap, VecDeque};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use prism_protocol::ExactCacheStatus;
use serde::Serialize;
use sha2::{Digest, Sha256};

/// Cached response bytes plus HTTP content-type.
#[derive(Debug, Clone)]
pub struct CachedPayload {
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

/// Strict multi-tenant isolation key for `ExactCache`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactCacheKey {
    pub cache_salt: String,
    pub model_id: String,
    pub weight_fingerprint: String,
    pub request_hash: String,
}

/// Snapshot of `ExactCache` capacity and hit/miss counters for `/dashboard` & `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ExactCacheSnapshot {
    pub enabled: bool,
    pub capacity_bytes: u64,
    pub used_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub bypasses: u64,
    pub hit_ratio: f64,
}

#[derive(Debug)]
struct StoredEntry {
    payload: CachedPayload,
    byte_size: usize,
}

#[derive(Debug, Default)]
struct ExactCacheInner {
    map: HashMap<ExactCacheKey, StoredEntry>,
    lru: VecDeque<ExactCacheKey>,
    used_bytes: usize,
}

impl Drop for ExactCacheInner {
    fn drop(&mut self) {
        for (_, mut entry) in self.map.drain() {
            entry.payload.body.fill(0);
            black_box(&entry.payload.body);
        }
    }
}

#[derive(Debug, Default)]
struct ExactCacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    bypasses: AtomicU64,
}

/// Pure in-memory LRU exact cache disabled when `capacity_bytes == 0`.
#[derive(Debug, Clone)]
pub struct ExactCache {
    capacity_bytes: usize,
    inner: Arc<Mutex<ExactCacheInner>>,
    stats: Arc<ExactCacheStats>,
}

impl ExactCache {
    #[must_use]
    pub fn new(exact_cache_mb: u64) -> Self {
        let capacity_bytes = usize::try_from(exact_cache_mb.saturating_mul(1024 * 1024))
            .unwrap_or(usize::MAX);
        Self {
            capacity_bytes,
            inner: Arc::new(Mutex::new(ExactCacheInner::default())),
            stats: Arc::new(ExactCacheStats::default()),
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.capacity_bytes > 0
    }

    /// Computes a canonical SHA-256 request hash from length-delimited byte segments.
    #[must_use]
    pub fn hash_parts(parts: &[&[u8]]) -> String {
        let mut hasher = Sha256::new();
        for part in parts {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        let digest = hasher.finalize();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in digest.as_slice() {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        out
    }

    /// Records a bypass decision (used when `exact_cache_mb == 0`, `no_disk_cache == true`,
    /// `temperature > 0.0`, or streaming).
    pub fn record_bypass(&self) -> ExactCacheStatus {
        self.stats.bypasses.fetch_add(1, Ordering::Relaxed);
        ExactCacheStatus::Bypass
    }

    /// Looks up a deterministic payload. Respects `no_disk_cache` and `eligible` flags.
    pub fn get(
        &self,
        key: &ExactCacheKey,
        eligible: bool,
        no_disk_cache: bool,
    ) -> (ExactCacheStatus, Option<CachedPayload>) {
        if !self.is_enabled() || !eligible || no_disk_cache {
            return (self.record_bypass(), None);
        }
        let Ok(mut guard) = self.inner.lock() else {
            return (self.record_bypass(), None);
        };
        if let Some(entry) = guard.map.get(key) {
            let payload = entry.payload.clone();
            touch_lru(&mut guard.lru, key);
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            (ExactCacheStatus::Hit, Some(payload))
        } else {
            self.stats.misses.fetch_add(1, Ordering::Relaxed);
            (ExactCacheStatus::Miss, None)
        }
    }

    /// Inserts a deterministic payload into memory if enabled and `no_disk_cache == false`.
    pub fn insert(
        &self,
        key: ExactCacheKey,
        payload: CachedPayload,
        eligible: bool,
        no_disk_cache: bool,
    ) {
        if !self.is_enabled() || !eligible || no_disk_cache {
            return;
        }
        let entry_bytes = key.cache_salt.len()
            + key.model_id.len()
            + key.weight_fingerprint.len()
            + key.request_hash.len()
            + payload.body.len();
        if entry_bytes > self.capacity_bytes {
            return;
        }
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if let Some(mut old) = guard.map.remove(&key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old.byte_size);
            old.payload.body.fill(0);
            black_box(&old.payload.body);
            remove_lru(&mut guard.lru, &key);
        }
        while guard.used_bytes.saturating_add(entry_bytes) > self.capacity_bytes {
            let Some(victim_key) = guard.lru.pop_front() else {
                break;
            };
            if let Some(mut evicted) = guard.map.remove(&victim_key) {
                guard.used_bytes = guard.used_bytes.saturating_sub(evicted.byte_size);
                evicted.payload.body.fill(0);
                black_box(&evicted.payload.body);
            }
        }
        guard.used_bytes = guard.used_bytes.saturating_add(entry_bytes);
        guard.lru.push_back(key.clone());
        guard.map.insert(
            key,
            StoredEntry {
                payload,
                byte_size: entry_bytes,
            },
        );
    }

    /// Purges and zeroes all entries belonging to `cache_salt`.
    pub fn purge_salt(&self, cache_salt: &str) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        let keys: Vec<ExactCacheKey> = guard
            .map
            .keys()
            .filter(|k| k.cache_salt == cache_salt)
            .cloned()
            .collect();
        for k in keys {
            if let Some(mut entry) = guard.map.remove(&k) {
                guard.used_bytes = guard.used_bytes.saturating_sub(entry.byte_size);
                entry.payload.body.fill(0);
                black_box(&entry.payload.body);
            }
            remove_lru(&mut guard.lru, &k);
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> ExactCacheSnapshot {
        let (used_bytes, entries) = self
            .inner
            .lock()
            .map_or((0, 0), |g| (g.used_bytes as u64, g.map.len()));
        let hits = self.stats.hits.load(Ordering::Relaxed);
        let misses = self.stats.misses.load(Ordering::Relaxed);
        let bypasses = self.stats.bypasses.load(Ordering::Relaxed);
        let lookups = hits.saturating_add(misses);
        let hit_ratio = if lookups == 0 {
            0.0
        } else {
            hits as f64 / lookups as f64
        };
        ExactCacheSnapshot {
            enabled: self.is_enabled(),
            capacity_bytes: self.capacity_bytes as u64,
            used_bytes,
            entries,
            hits,
            misses,
            bypasses,
            hit_ratio,
        }
    }
}

fn touch_lru(lru: &mut VecDeque<ExactCacheKey>, key: &ExactCacheKey) {
    remove_lru(lru, key);
    lru.push_back(key.clone());
}

fn remove_lru(lru: &mut VecDeque<ExactCacheKey>, key: &ExactCacheKey) {
    if let Some(pos) = lru.iter().position(|k| k == key) {
        lru.remove(pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cache_isolates_tenant_salt_weight_fingerprint_and_respects_no_disk_cache() {
        let disabled = ExactCache::new(0);
        let req_hash = ExactCache::hash_parts(&[b"chat", b"hello"]);
        let key_a = ExactCacheKey {
            cache_salt: "tenant-a".to_owned(),
            model_id: "qwen3".to_owned(),
            weight_fingerprint: "fp-v1".to_owned(),
            request_hash: req_hash.clone(),
        };
        assert_eq!(disabled.get(&key_a, true, false).0, ExactCacheStatus::Bypass);

        let cache = ExactCache::new(1);
        assert_eq!(cache.get(&key_a, true, false).0, ExactCacheStatus::Miss);
        cache.insert(
            key_a.clone(),
            CachedPayload {
                content_type: "application/json",
                body: b"{\"ok\":1}".to_vec(),
            },
            true,
            false,
        );
        let (status_hit, hit_val) = cache.get(&key_a, true, false);
        assert_eq!(status_hit, ExactCacheStatus::Hit);
        assert_eq!(
            hit_val.as_ref().map(|v| v.body.as_slice()),
            Some(b"{\"ok\":1}".as_slice())
        );

        // Different tenant salt must miss
        let key_b = ExactCacheKey {
            cache_salt: "tenant-b".to_owned(),
            ..key_a.clone()
        };
        assert_eq!(cache.get(&key_b, true, false).0, ExactCacheStatus::Miss);

        // Different weight_fingerprint (hot reload) must miss
        let key_reloaded = ExactCacheKey {
            weight_fingerprint: "fp-v2".to_owned(),
            ..key_a.clone()
        };
        assert_eq!(
            cache.get(&key_reloaded, true, false).0,
            ExactCacheStatus::Miss
        );

        // High-confidentiality no_disk_cache=true must bypass even when entry exists
        assert_eq!(
            cache.get(&key_a, true, true).0,
            ExactCacheStatus::Bypass
        );

        // Non-deterministic (temperature > 0 -> eligible=false) must bypass
        assert_eq!(
            cache.get(&key_a, false, false).0,
            ExactCacheStatus::Bypass
        );

        // Purge salt clears tenant-a entries
        cache.purge_salt("tenant-a");
        assert_eq!(cache.get(&key_a, true, false).0, ExactCacheStatus::Miss);
    }

    #[test]
    fn exact_cache_evicts_lru_within_byte_budget() {
        let cache = ExactCache::new(1); // 1 MiB
        let big = vec![b'x'; 600 * 1024];
        let k1 = ExactCacheKey {
            cache_salt: "s".to_owned(),
            model_id: "m".to_owned(),
            weight_fingerprint: "w".to_owned(),
            request_hash: "1".to_owned(),
        };
        let k2 = ExactCacheKey {
            request_hash: "2".to_owned(),
            ..k1.clone()
        };
        cache.insert(
            k1.clone(),
            CachedPayload {
                content_type: "application/json",
                body: big.clone(),
            },
            true,
            false,
        );
        cache.insert(
            k2.clone(),
            CachedPayload {
                content_type: "application/json",
                body: big,
            },
            true,
            false,
        );
        // k1 (600KB) + k2 (600KB) > 1MiB -> k1 evicted
        assert_eq!(cache.get(&k1, true, false).0, ExactCacheStatus::Miss);
        assert_eq!(cache.get(&k2, true, false).0, ExactCacheStatus::Hit);
        assert!(cache.snapshot().used_bytes <= 1024 * 1024);
    }
}
