//! GPU Gated DeltaNet (GDN) multi-turn anchor checkpoint cache (`MetalGdnAnchorCache`).
//!
//! Captures `MetalCausalGraph::gdn_snapshot` checkpoints at turn boundaries (before `<think>` /
//! `<|im_end|>`), `prompt_end`, `turn_end`, and every 2048 tokens so Hybrid GDN models (Qwen3.5 /
//! Qwen4) match the longest strict-prefix anchor even when chat templates or BPE merges alter
//! trailing tokens across turns.

use std::collections::BTreeMap;

use prism_hal::HalDevice;
use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::scheduler::kv_pool::{DEFAULT_GDN_ANCHOR_INTERVAL, GdnAnchorBoundary};

/// Default per-model byte budget (256 MiB) for resident GPU GDN anchor snapshots.
/// Large enough to hold multiple 32-layer GDN anchors (`TurnEnd`, pre-`<think>`, `prompt_end`,
/// `turn_end`) simultaneously so template-stripped trailing tokens never evict the reusable boundary.
pub const DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Single cached GPU GDN recurrent snapshot anchored at `tokens`.
#[derive(Debug, Clone)]
pub struct MetalGdnAnchor {
    pub tokens: Vec<u32>,
    pub gdn_bytes: Vec<u8>,
    pub boundary: GdnAnchorBoundary,
    pub last_used_seq: u64,
    pub created_seq: u64,
}

impl MetalGdnAnchor {
    fn byte_footprint(&self) -> usize {
        self.gdn_bytes
            .len()
            .saturating_add(self.tokens.len().saturating_mul(std::mem::size_of::<u32>()))
    }
}

type AnchorBucketKey = (String, String, String);

/// Byte-budgeted LRU store of GPU GDN state snapshots isolated by
/// `(cache_salt, model_id, weight_fingerprint)`.
#[derive(Debug)]
pub struct MetalGdnAnchorCache {
    buckets: BTreeMap<AnchorBucketKey, Vec<MetalGdnAnchor>>,
    max_bytes: usize,
    total_bytes: usize,
    total_anchors: usize,
    tick: u64,
}

/// Inputs for inserting a GPU GDN anchor into [`MetalGdnAnchorCache`].
pub struct InsertMetalGdnAnchorArgs<'a> {
    pub cache_salt: &'a str,
    pub model_id: &'a str,
    pub weight_fingerprint: &'a str,
    pub tokens: Vec<u32>,
    pub gdn_bytes: Vec<u8>,
    pub boundary: GdnAnchorBoundary,
    pub no_disk_cache: bool,
}

/// Inputs for capturing and storing a GPU GDN anchor from [`MetalCausalGraph`].
pub struct CaptureMetalGdnAnchorArgs<'a> {
    pub graph: &'a MetalCausalGraph,
    pub cache_salt: &'a str,
    pub model_id: &'a str,
    pub weight_fingerprint: &'a str,
    pub tokens: &'a [u32],
    pub boundary: GdnAnchorBoundary,
    pub no_disk_cache: bool,
}

impl MetalGdnAnchorCache {
    /// Creates an empty GDN anchor cache enforcing `max_bytes` resident byte cap.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            buckets: BTreeMap::new(),
            max_bytes: max_bytes.max(1024),
            total_bytes: 0,
            total_anchors: 0,
            tick: 0,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.total_anchors
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_anchors == 0
    }

    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Inserts or replaces an anchor snapshot for `tokens`, honoring `no_disk_cache` zeroing.
    pub fn insert_anchor(&mut self, args: InsertMetalGdnAnchorArgs<'_>, device: &HalDevice) {
        let InsertMetalGdnAnchorArgs {
            cache_salt,
            model_id,
            weight_fingerprint,
            tokens,
            mut gdn_bytes,
            boundary,
            no_disk_cache,
        } = args;
        if no_disk_cache || tokens.is_empty() || gdn_bytes.is_empty() {
            device.secure_zero_bytes(&mut gdn_bytes);
            return;
        }
        let footprint = gdn_bytes
            .len()
            .saturating_add(tokens.len().saturating_mul(std::mem::size_of::<u32>()));
        if footprint > self.max_bytes {
            device.secure_zero_bytes(&mut gdn_bytes);
            return;
        }

        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        let key = (
            cache_salt.to_owned(),
            model_id.to_owned(),
            weight_fingerprint.to_owned(),
        );
        let bucket = self.buckets.entry(key).or_default();
        if let Some(existing) = bucket.iter_mut().find(|e| e.tokens == tokens) {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(existing.byte_footprint())
                .saturating_add(footprint);
            device.secure_zero_bytes(&mut existing.gdn_bytes);
            existing.gdn_bytes = gdn_bytes;
            existing.boundary = boundary;
            existing.last_used_seq = tick;
            existing.created_seq = tick;
        } else {
            bucket.push(MetalGdnAnchor {
                tokens,
                gdn_bytes,
                boundary,
                last_used_seq: tick,
                created_seq: tick,
            });
            self.total_bytes = self.total_bytes.saturating_add(footprint);
            self.total_anchors = self.total_anchors.saturating_add(1);
        }
        self.evict_to_budget(device);
    }

    /// Snapshots active GDN state from `graph` into this cache for `tokens`.
    pub fn capture_from_graph(
        &mut self,
        args: CaptureMetalGdnAnchorArgs<'_>,
        device: &HalDevice,
    ) -> Result<bool, InferError> {
        let CaptureMetalGdnAnchorArgs {
            graph,
            cache_salt,
            model_id,
            weight_fingerprint,
            tokens,
            boundary,
            no_disk_cache,
        } = args;
        if no_disk_cache || tokens.is_empty() {
            return Ok(false);
        }
        let need = match graph.gdn_state_bytes() {
            Ok(0) => return Ok(false),
            Ok(n) => n,
            Err(prism_hal::HalError::Unavailable(_)) => return Ok(false),
            Err(err) => return Err(err.into()),
        };
        let mut buf = vec![0u8; need];
        if let Err(err) = graph.gdn_snapshot(&mut buf) {
            device.secure_zero_bytes(&mut buf);
            if matches!(err, prism_hal::HalError::Unavailable(_)) {
                return Ok(false);
            }
            return Err(err.into());
        }
        self.insert_anchor(
            InsertMetalGdnAnchorArgs {
                cache_salt,
                model_id,
                weight_fingerprint,
                tokens: tokens.to_vec(),
                gdn_bytes: buf,
                boundary,
                no_disk_cache: false,
            },
            device,
        );
        Ok(true)
    }

    /// Finds the longest cached anchor whose `tokens` are a strict prefix of `prompt_tokens`.
    pub fn match_longest_strict_prefix(
        &mut self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        prompt_tokens: &[u32],
    ) -> Option<&MetalGdnAnchor> {
        let key = (
            cache_salt.to_owned(),
            model_id.to_owned(),
            weight_fingerprint.to_owned(),
        );
        let bucket = self.buckets.get_mut(&key)?;
        let best_idx = bucket
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.tokens.is_empty()
                    && e.tokens.len() < prompt_tokens.len()
                    && prompt_tokens.starts_with(&e.tokens)
            })
            .max_by_key(|(_, e)| (e.tokens.len(), e.last_used_seq))
            .map(|(idx, _)| idx)?;
        self.tick = self.tick.saturating_add(1);
        bucket[best_idx].last_used_seq = self.tick;
        Some(&bucket[best_idx])
    }

    /// Finds the longest cached anchor that is both a strict prefix of `prompt_tokens` and
    /// safely covered by `kv_tokens` (respecting SWA ring-wrap constraints).
    pub fn match_longest_with_kv_tokens(
        &mut self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        prompt_tokens: &[u32],
        kv_tokens: &[u32],
        min_sliding_window: Option<usize>,
    ) -> Option<&MetalGdnAnchor> {
        let key = (
            cache_salt.to_owned(),
            model_id.to_owned(),
            weight_fingerprint.to_owned(),
        );
        let bucket = self.buckets.get_mut(&key)?;
        let best_idx = bucket
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                anchor_matches_kv(e, prompt_tokens, kv_tokens, min_sliding_window)
            })
            .max_by_key(|(_, e)| (e.tokens.len(), e.last_used_seq))
            .map(|(idx, _)| idx)?;
        self.tick = self.tick.saturating_add(1);
        bucket[best_idx].last_used_seq = self.tick;
        Some(&bucket[best_idx])
    }

    /// Non-mutating prefix hit-length probe used by admission `PrefixLookup`.
    #[must_use]
    pub fn peek_longest_match_len(
        &self,
        cache_salt: &str,
        model_id: &str,
        weight_fingerprint: &str,
        prompt_tokens: &[u32],
        kv_tokens: &[u32],
        min_sliding_window: Option<usize>,
    ) -> usize {
        let key = (
            cache_salt.to_owned(),
            model_id.to_owned(),
            weight_fingerprint.to_owned(),
        );
        let Some(bucket) = self.buckets.get(&key) else {
            return 0;
        };
        bucket
            .iter()
            .filter(|e| anchor_matches_kv(e, prompt_tokens, kv_tokens, min_sliding_window))
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Removes and volatile-zeroes all cached GDN anchors belonging to `cache_salt`.
    pub fn purge_salt(&mut self, cache_salt: &str, device: &HalDevice) {
        let keys: Vec<AnchorBucketKey> = self
            .buckets
            .keys()
            .filter(|(s, _, _)| s == cache_salt)
            .cloned()
            .collect();
        for key in keys {
            if let Some(mut entries) = self.buckets.remove(&key) {
                for entry in &mut entries {
                    self.total_bytes = self.total_bytes.saturating_sub(entry.byte_footprint());
                    self.total_anchors = self.total_anchors.saturating_sub(1);
                    device.secure_zero_bytes(&mut entry.gdn_bytes);
                }
            }
        }
    }

    fn evict_to_budget(&mut self, device: &HalDevice) {
        while self.total_bytes > self.max_bytes {
            let victim = self
                .buckets
                .iter()
                .flat_map(|(bkey, entries)| {
                    entries.iter().enumerate().map(move |(idx, entry)| {
                        let is_superseded = entry.boundary != GdnAnchorBoundary::TurnEnd
                            && entries.iter().any(|other| {
                                other.created_seq > entry.created_seq
                                    && other.tokens.len() > entry.tokens.len()
                                    && other.tokens.starts_with(&entry.tokens)
                            });
                        (bkey, idx, !is_superseded, entry.last_used_seq)
                    })
                })
                .min_by_key(|(_, _, keep_priority, seq)| (*keep_priority, *seq))
                .map(|(bkey, idx, _, _)| (bkey.clone(), idx));
            let Some((evict_key, evict_idx)) = victim else {
                break;
            };
            let remove_bucket = if let Some(entries) = self.buckets.get_mut(&evict_key) {
                let mut evicted = entries.swap_remove(evict_idx);
                self.total_bytes = self.total_bytes.saturating_sub(evicted.byte_footprint());
                self.total_anchors = self.total_anchors.saturating_sub(1);
                device.secure_zero_bytes(&mut evicted.gdn_bytes);
                entries.is_empty()
            } else {
                false
            };
            if remove_bucket {
                self.buckets.remove(&evict_key);
            }
        }
    }
}

fn anchor_matches_kv(
    entry: &MetalGdnAnchor,
    prompt_tokens: &[u32],
    kv_tokens: &[u32],
    min_sliding_window: Option<usize>,
) -> bool {
    let len = entry.tokens.len();
    if len == 0 || len >= prompt_tokens.len() || len > kv_tokens.len() {
        return false;
    }
    if min_sliding_window.is_some_and(|w| kv_tokens.len() > w && len < kv_tokens.len()) {
        return false;
    }
    prompt_tokens.starts_with(&entry.tokens) && kv_tokens.starts_with(&entry.tokens)
}

/// Computes sorted prefill split points `(end_pos, boundary)` inside `(start_pos..=prompt.len()]`
/// for Hybrid GDN checkpoint capture at turn boundaries, `<think>`, every 2048 tokens, and `prompt_end`.
pub fn compute_gdn_prefill_checkpoints(
    prompt_ids: &[u32],
    start_pos: usize,
    turn_end_tokens: &[Option<u32>],
    think_open_id: Option<u32>,
) -> Vec<(usize, GdnAnchorBoundary)> {
    let total = prompt_ids.len();
    if start_pos >= total {
        return Vec::new();
    }
    let mut points: Vec<(usize, GdnAnchorBoundary)> = Vec::new();

    let first_interval = ((start_pos / DEFAULT_GDN_ANCHOR_INTERVAL) + 1) * DEFAULT_GDN_ANCHOR_INTERVAL;
    let mut step = first_interval;
    while step < total {
        points.push((step, GdnAnchorBoundary::IntervalStep));
        step = step.saturating_add(DEFAULT_GDN_ANCHOR_INTERVAL);
    }

    if let Some(last_end) = (start_pos..total)
        .rev()
        .find(|&idx| turn_end_tokens.iter().any(|opt| *opt == Some(prompt_ids[idx])))
    {
        let boundary_pos = last_end + 1;
        if boundary_pos > start_pos && boundary_pos < total {
            points.push((boundary_pos, GdnAnchorBoundary::TurnEnd));
        }
    }

    if let Some(think_tok) = think_open_id
        && let Some(think_pos) = (start_pos..total).rev().find(|&idx| prompt_ids[idx] == think_tok)
        && think_pos > start_pos
    {
        points.push((think_pos, GdnAnchorBoundary::SystemPromptEnd));
    }

    points.push((total, GdnAnchorBoundary::SystemPromptEnd));
    points.sort_by_key(|(pos, _)| *pos);
    points.dedup_by_key(|(pos, _)| *pos);
    points
}
