//! Bounded Clock (second-chance LRU) flat-slab host row cache for 128-shard Qwen4 PLE tables.

use std::collections::HashMap;

/// Bounded Clock (second-chance LRU) flat-slab host row cache for 41GB 128-shard Qwen4 PLE tables.
/// Avoids per-row `Vec<f32>` heap churn and eliminates clear-all thrashing spikes on warm/cold transitions.
pub(super) struct PleRowLruCache {
    head_dim: usize,
    capacity: usize,
    slab: Vec<f32>,
    keys: Vec<usize>,
    ref_bits: Vec<u8>,
    index: HashMap<usize, usize>,
    clock_hand: usize,
    len: usize,
    hits: u64,
    misses: u64,
}

impl PleRowLruCache {
    const DEFAULT_BUDGET_BYTES: usize = 32 * 1024 * 1024;
    const MIN_SLOTS: usize = 256;
    const MAX_SLOTS: usize = 65_536;

    pub(super) fn new(head_dim: usize) -> Self {
        let row_bytes = head_dim.max(1).saturating_mul(std::mem::size_of::<f32>());
        let capacity = (Self::DEFAULT_BUDGET_BYTES / row_bytes).clamp(Self::MIN_SLOTS, Self::MAX_SLOTS);
        Self::with_capacity(head_dim.max(1), capacity)
    }

    pub(super) fn with_capacity(head_dim: usize, capacity: usize) -> Self {
        let cap = capacity.max(1);
        let hd = head_dim.max(1);
        Self {
            head_dim: hd,
            capacity: cap,
            slab: Vec::new(),
            keys: Vec::new(),
            ref_bits: Vec::new(),
            index: HashMap::with_capacity(cap.min(4096)),
            clock_hand: 0,
            len: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub(super) fn get_into(&mut self, global_row: usize, dst: &mut [f32]) -> bool {
        if let Some(&slot) = self.index.get(&global_row) {
            let base = slot * self.head_dim;
            dst.copy_from_slice(&self.slab[base..base + self.head_dim]);
            self.ref_bits[slot] = 1;
            self.hits += 1;
            true
        } else {
            self.misses += 1;
            false
        }
    }

    pub(super) fn insert(&mut self, global_row: usize, src: &[f32]) {
        if src.len() != self.head_dim {
            return;
        }
        if let Some(&slot) = self.index.get(&global_row) {
            let base = slot * self.head_dim;
            self.slab[base..base + self.head_dim].copy_from_slice(src);
            self.ref_bits[slot] = 1;
            return;
        }
        if self.len < self.capacity {
            let slot = self.len;
            self.slab.extend_from_slice(src);
            self.keys.push(global_row);
            self.ref_bits.push(1);
            self.index.insert(global_row, slot);
            self.len += 1;
            return;
        }
        // Clock (second-chance LRU) eviction: preserves hot n-gram rows instead of clearing the whole table.
        loop {
            let hand = self.clock_hand;
            self.clock_hand = (hand + 1) % self.capacity;
            if self.ref_bits[hand] == 0 {
                let evicted = self.keys[hand];
                self.index.remove(&evicted);
                let base = hand * self.head_dim;
                self.slab[base..base + self.head_dim].copy_from_slice(src);
                self.keys[hand] = global_row;
                self.ref_bits[hand] = 1;
                self.index.insert(global_row, hand);
                return;
            }
            self.ref_bits[hand] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_row_clock_lru_preserves_hot_entries_on_eviction_without_clear_all_spike() {
        let mut cache = PleRowLruCache::with_capacity(4, 3);
        cache.insert(10, &[1.0, 2.0, 3.0, 4.0]);
        cache.insert(20, &[5.0, 6.0, 7.0, 8.0]);
        cache.insert(30, &[9.0, 10.0, 11.0, 12.0]);

        let mut buf = [0.0f32; 4];
        assert!(cache.get_into(10, &mut buf));
        assert_eq!(buf, [1.0, 2.0, 3.0, 4.0]);

        cache.insert(40, &[13.0, 14.0, 15.0, 16.0]);
        assert!(cache.get_into(30, &mut buf));
        assert_eq!(buf, [9.0, 10.0, 11.0, 12.0]);
        cache.insert(50, &[17.0, 18.0, 19.0, 20.0]);

        assert_eq!(cache.len, 3);
        assert!(cache.get_into(30, &mut buf));
        assert!(cache.get_into(50, &mut buf));
        assert!(!cache.get_into(20, &mut buf));
        assert!(cache.hits >= 4 && cache.misses >= 1);
    }
}
