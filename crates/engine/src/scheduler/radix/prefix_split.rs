//! Block-aligned common-prefix matching helpers for `RadixPrefixCache`.

use crate::scheduler::kv_pool::{KV_BLOCK_SIZE, kv_snapshot_allows_prefix_slice};

use super::{L3DiskEntry, RadixEntry};

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn aligned_common_prefix_len(tokens: &[u32], entry_tokens: &[u32]) -> usize {
    (common_prefix_len(tokens, entry_tokens) / KV_BLOCK_SIZE) * KV_BLOCK_SIZE
}

pub(super) fn find_best_ram_match(
    entries: &[RadixEntry],
    tokens: &[u32],
) -> Option<(usize, usize, bool)> {
    let mut best: Option<(usize, usize, bool)> = None;
    for (idx, entry) in entries.iter().enumerate() {
        let (cand_len, needs_slice) =
            if entry.tokens.len() <= tokens.len() && tokens.starts_with(&entry.tokens) {
                (entry.tokens.len(), false)
            } else {
                let aligned = aligned_common_prefix_len(tokens, &entry.tokens);
                if aligned >= KV_BLOCK_SIZE
                    && kv_snapshot_allows_prefix_slice(&entry.kv_snapshot, aligned)
                {
                    (aligned, true)
                } else {
                    continue;
                }
            };
        let is_better = best.is_none_or(|(_, best_len, best_slice)| {
            cand_len > best_len || (cand_len == best_len && best_slice && !needs_slice)
        });
        if is_better {
            best = Some((idx, cand_len, needs_slice));
        }
    }
    best
}

pub(super) fn find_best_disk_match(
    entries: &[L3DiskEntry],
    tokens: &[u32],
    min_len_exclusive: usize,
) -> Option<(usize, usize, bool)> {
    let mut best: Option<(usize, usize, bool)> = None;
    let mut best_len = min_len_exclusive;
    for (idx, entry) in entries.iter().enumerate() {
        let (cand_len, needs_slice) =
            if entry.tokens.len() <= tokens.len() && tokens.starts_with(&entry.tokens) {
                (entry.tokens.len(), false)
            } else if entry.allows_prefix_slice {
                let aligned = aligned_common_prefix_len(tokens, &entry.tokens);
                if aligned >= KV_BLOCK_SIZE {
                    (aligned, true)
                } else {
                    continue;
                }
            } else {
                continue;
            };
        if cand_len > best_len
            || (cand_len == best_len && best.is_some_and(|(_, _, s)| s && !needs_slice))
        {
            best_len = cand_len;
            best = Some((idx, cand_len, needs_slice));
        }
    }
    best
}
