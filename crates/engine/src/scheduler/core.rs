//! L3 Scheduler Core:
//! - `LpmWaitQueue`: Longest Prefix Match cache-aware wait queue with priority bucketing and anti-starvation aging.
//! - `ChunkedPrefillController`: Adaptive Dual-Mode Chunked Prefill (Solo vs Piggyback 64-aligned budget).
//! - `PreemptionPolicy`: Dynamic watermark hysteresis with priority-aware LIFO preemption (`Recompute` vs `SwapToPinnedRam`).
//! - `PromptLookupSpeculator`: Zero-overhead N-gram prompt lookup speculative draft & verification.

use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tokio::sync::Notify;

use crate::error::InferError;
use crate::scheduler::radix::RadixPrefixCache;

/// Token alignment required by Tensor Core / Gated DeltaNet chunkwise kernels.
pub const CHUNK_ALIGNMENT: usize = 64;
/// Minimum Piggyback ITL budget in milliseconds.
pub const MIN_PIGGYBACK_BUDGET_MS: f64 = 15.0;
/// Maximum Piggyback ITL budget in milliseconds.
pub const MAX_PIGGYBACK_BUDGET_MS: f64 = 60.0;
/// Multiplier applied to EMA `base_tpot_ms` to derive Piggyback prefill budget.
pub const TPOT_BUDGET_MULTIPLIER: f64 = 1.5;
/// Force at least one minimum prefill chunk every N steps under extreme decode load.
pub const DEFAULT_STARVATION_INTERVAL_STEPS: u64 = 4;
/// Default number of scheduler steps before a waiting request gains one priority tier.
pub const DEFAULT_AGING_THRESHOLD_STEPS: u64 = 16;
/// Default remaining decode token budget threshold separating `Recompute` from `SwapToPinnedRam`.
pub const DEFAULT_SWAP_MIN_REMAINING_TOKENS: usize = 32;
/// Default minimum N-gram length for prompt-lookup speculative drafting.
pub const DEFAULT_PROMPT_LOOKUP_MIN_NGRAM: usize = 2;
/// Default maximum N-gram length for prompt-lookup speculative drafting.
pub const DEFAULT_PROMPT_LOOKUP_MAX_NGRAM: usize = 5;
/// Default speculative draft length in tokens (`4..=8`).
pub const DEFAULT_PROMPT_LOOKUP_DRAFT_LEN: usize = 6;

const WATERMARK_TRIGGER_PCT: usize = 2;
const WATERMARK_RESUME_PCT: usize = 5;
const WATERMARK_PCT_DENOM: usize = 100;
const TRIGGER_BLOCKS_PER_SEQ: usize = 2;
const RESUME_EXTRA_BLOCKS_PER_SEQ: usize = 4;
const SPECULATIVE_BATCH_DIVISOR: usize = 4;

fn align_down_64(tokens: usize) -> usize {
    (tokens / CHUNK_ALIGNMENT) * CHUNK_ALIGNMENT
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn update_lpm_from_radix(req: &mut QueuedRequest, radix: &RadixPrefixCache) {
    req.matched_prefix_len = radix.cached_prefix_len(
        &req.cache_salt, &req.model_id, "", &req.prompt_tokens, req.no_disk_cache,
    );
}

/// Request scheduling priority tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum RequestPriority {
    Low = 0,
    #[default]
    Normal = 1,
    High = 2,
}

impl RequestPriority {
    /// Promotes priority by `tiers` levels, saturating at `RequestPriority::High`.
    pub fn promote_by_tiers(self, tiers: u64) -> Self {
        match (self as u64).saturating_add(tiers) {
            0 => Self::Low,
            1 => Self::Normal,
            _ => Self::High,
        }
    }
}

/// A queued inference request awaiting admission into an active L3 execution batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedRequest {
    pub request_id: u64,
    pub priority: RequestPriority,
    pub cache_salt: String,
    pub model_id: String,
    pub prompt_tokens: Vec<u32>,
    pub matched_prefix_len: usize,
    pub enqueue_step: u64,
    pub no_disk_cache: bool,
}

/// Cache-aware wait queue ordering by `(effective_priority DESC, LPM_prefix_len DESC, enqueue_step ASC)`.
#[derive(Debug, Clone)]
pub struct LpmWaitQueue {
    pub(super) pending: Vec<QueuedRequest>,
    aging_threshold_steps: u64,
    last_dispatched: Option<(String, String, Vec<u32>)>,
}

impl Default for LpmWaitQueue {
    fn default() -> Self {
        Self::new(DEFAULT_AGING_THRESHOLD_STEPS)
    }
}

impl LpmWaitQueue {
    /// Creates an LPM wait queue with the given anti-starvation aging interval (in scheduler steps).
    pub fn new(aging_threshold_steps: u64) -> Self {
        Self {
            pending: Vec::new(),
            aging_threshold_steps,
            last_dispatched: None,
        }
    }

    pub fn push(&mut self, req: QueuedRequest) {
        self.pending.push(req);
    }

    /// Enqueues a request after querying `RadixPrefixCache` for its longest cached prefix.
    pub fn push_with_radix(&mut self, mut req: QueuedRequest, radix: &RadixPrefixCache) {
        update_lpm_from_radix(&mut req, radix);
        self.pending.push(req);
    }

    /// Re-scores all queued requests against the current `RadixPrefixCache` state.
    pub fn refresh_lpm(&mut self, radix: &RadixPrefixCache) {
        for req in &mut self.pending {
            update_lpm_from_radix(req, radix);
        }
    }

    fn effective_priority(&self, req: &QueuedRequest, current_step: u64) -> RequestPriority {
        if self.aging_threshold_steps == 0 {
            return req.priority;
        }
        let boosts = current_step.saturating_sub(req.enqueue_step) / self.aging_threshold_steps;
        req.priority.promote_by_tiers(boosts)
    }

    fn lpm_score(&self, req: &QueuedRequest) -> usize {
        let cluster_prefix = match &self.last_dispatched {
            Some((salt, model, tokens)) if salt == &req.cache_salt && model == &req.model_id => {
                common_prefix_len(&req.prompt_tokens, tokens)
            }
            _ => 0,
        };
        req.matched_prefix_len.max(cluster_prefix)
    }

    /// Pops the highest-priority, longest-prefix-matching request (with aging anti-starvation).
    pub fn pop_next(&mut self, current_step: u64) -> Option<QueuedRequest> {
        let best_idx = self
            .pending
            .iter()
            .enumerate()
            .max_by_key(|(_, req)| {
                (
                    self.effective_priority(req, current_step),
                    self.lpm_score(req),
                    Reverse(req.enqueue_step),
                    Reverse(req.request_id),
                )
            })
            .map(|(idx, _)| idx)?;

        let mut chosen = self.pending.swap_remove(best_idx);
        chosen.matched_prefix_len = self.lpm_score(&chosen);
        self.last_dispatched = (!chosen.no_disk_cache).then(|| (
            chosen.cache_salt.clone(),
            chosen.model_id.clone(),
            chosen.prompt_tokens.clone(),
        ));
        Some(chosen)
    }

    /// Removes a specific request (e.g. on client disconnect / cascade abort).
    pub fn remove(&mut self, request_id: u64) -> Option<QueuedRequest> {
        let idx = self.pending.iter().position(|r| r.request_id == request_id)?;
        Some(self.pending.swap_remove(idx))
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.last_dispatched = None;
    }
}

/// Active dual-mode prefill operating regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillMode {
    Solo,
    Piggyback,
}

/// Hardware-profiled parameters for `ChunkedPrefillController`.
#[derive(Debug, Clone)]
pub struct ChunkedPrefillConfig {
    pub max_prefill_chunk: usize,
    pub cancel_budget_ms: Option<f64>,
    pub initial_tpot_ms: f64,
    pub prefill_ms_per_tok: f64,
    pub ema_alpha: f64,
    pub starvation_interval_steps: u64,
}

impl ChunkedPrefillConfig {
    pub fn new(max_prefill_chunk: usize, initial_tpot_ms: f64, prefill_ms_per_tok: f64) -> Self {
        Self {
            max_prefill_chunk,
            cancel_budget_ms: None,
            initial_tpot_ms,
            prefill_ms_per_tok,
            ema_alpha: 0.2,
            starvation_interval_steps: DEFAULT_STARVATION_INTERVAL_STEPS,
        }
    }
}

/// Per-step prefill chunk budget decision produced by `ChunkedPrefillController`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkDecision {
    pub mode: PrefillMode,
    pub chunk_tokens: usize,
    pub decode_reserved_tokens: usize,
    pub budget_ms: f64,
    pub starved_override: bool,
}

/// Adaptive dual-mode chunked prefill controller (Solo large-chunk vs Piggyback ITL-bounded).
#[derive(Debug, Clone)]
pub struct ChunkedPrefillController {
    config: ChunkedPrefillConfig,
    base_tpot_ms: f64,
    starved_steps: u64,
}

impl ChunkedPrefillController {
    pub fn new(config: ChunkedPrefillConfig) -> Result<Self, InferError> {
        if config.max_prefill_chunk < CHUNK_ALIGNMENT {
            return Err(InferError::InvalidRequest(format!(
                "max_prefill_chunk must be >= {CHUNK_ALIGNMENT}"
            )));
        }
        if !config.initial_tpot_ms.is_finite() || config.initial_tpot_ms <= 0.0 {
            return Err(InferError::InvalidRequest("initial_tpot_ms must be > 0".to_owned()));
        }
        if !config.prefill_ms_per_tok.is_finite() || config.prefill_ms_per_tok <= 0.0 {
            return Err(InferError::InvalidRequest("prefill_ms_per_tok must be > 0".to_owned()));
        }
        if !config.ema_alpha.is_finite() || config.ema_alpha <= 0.0 || config.ema_alpha > 1.0 {
            return Err(InferError::InvalidRequest("ema_alpha must be in (0, 1]".to_owned()));
        }
        if let Some(cancel_ms) = config.cancel_budget_ms
            && (!cancel_ms.is_finite() || cancel_ms <= 0.0)
        {
            return Err(InferError::InvalidRequest("cancel_budget_ms must be > 0".to_owned()));
        }
        Ok(Self {
            base_tpot_ms: config.initial_tpot_ms,
            config,
            starved_steps: 0,
        })
    }

    pub fn base_tpot_ms(&self) -> f64 {
        self.base_tpot_ms
    }

    /// Updates runtime EMA `base_tpot_ms` from an observed real Decode step duration.
    pub fn observe_decode_latency_ms(&mut self, decode_ms: f64) {
        if decode_ms.is_finite() && decode_ms > 0.0 {
            let alpha = self.config.ema_alpha;
            self.base_tpot_ms = alpha * decode_ms + (1.0 - alpha) * self.base_tpot_ms;
        }
    }

    /// Computes the Solo-mode 64-aligned chunk ceiling.
    pub fn solo_chunk_size(&self) -> usize {
        let hw_max = align_down_64(self.config.max_prefill_chunk).max(CHUNK_ALIGNMENT);
        let Some(cancel_ms) = self.config.cancel_budget_ms else {
            return hw_max;
        };
        let raw = (cancel_ms / self.config.prefill_ms_per_tok).floor();
        let cancel_cap = if raw.is_finite() && raw >= 0.0 {
            align_down_64(raw as usize).max(CHUNK_ALIGNMENT)
        } else {
            hw_max
        };
        hw_max.min(cancel_cap)
    }

    /// Computes the clamped Piggyback time budget `clamp(base_tpot_ms * 1.5, 15.0, 60.0)`.
    pub fn piggyback_budget_ms(&self) -> f64 {
        (self.base_tpot_ms * TPOT_BUDGET_MULTIPLIER)
            .clamp(MIN_PIGGYBACK_BUDGET_MS, MAX_PIGGYBACK_BUDGET_MS)
    }

    /// Computes the 64-aligned Piggyback chunk token budget (minimum 64).
    pub fn piggyback_chunk_size(&self) -> usize {
        let raw = (self.piggyback_budget_ms() / self.config.prefill_ms_per_tok).floor();
        let tokens = if raw.is_finite() && raw >= 0.0 {
            raw as usize
        } else {
            CHUNK_ALIGNMENT
        };
        align_down_64(tokens).max(CHUNK_ALIGNMENT).min(self.solo_chunk_size())
    }

    /// Plans the prefill chunk for the next step given active decode sequences and pending tokens.
    pub fn plan_chunk(&mut self, active_decode_seqs: usize, pending_prefill_tokens: usize) -> ChunkDecision {
        if pending_prefill_tokens == 0 {
            self.starved_steps = 0;
            let mode = if active_decode_seqs == 0 { PrefillMode::Solo } else { PrefillMode::Piggyback };
            return ChunkDecision {
                mode,
                chunk_tokens: 0,
                decode_reserved_tokens: active_decode_seqs,
                budget_ms: if mode == PrefillMode::Solo { 0.0 } else { self.piggyback_budget_ms() },
                starved_override: false,
            };
        }
        if active_decode_seqs == 0 {
            self.starved_steps = 0;
            let chunk_tokens = self.solo_chunk_size().min(pending_prefill_tokens);
            return ChunkDecision {
                mode: PrefillMode::Solo,
                chunk_tokens,
                decode_reserved_tokens: 0,
                budget_ms: chunk_tokens as f64 * self.config.prefill_ms_per_tok,
                starved_override: false,
            };
        }

        let budget_ms = self.piggyback_budget_ms();
        let remaining = align_down_64(self.piggyback_chunk_size().saturating_sub(active_decode_seqs));
        if remaining >= CHUNK_ALIGNMENT {
            self.starved_steps = 0;
            return ChunkDecision {
                mode: PrefillMode::Piggyback,
                chunk_tokens: remaining.min(pending_prefill_tokens),
                decode_reserved_tokens: active_decode_seqs,
                budget_ms,
                starved_override: false,
            };
        }

        self.starved_steps = self.starved_steps.saturating_add(1);
        let interval = self.config.starvation_interval_steps;
        let starved_override = interval > 0 && self.starved_steps >= interval;
        if starved_override {
            self.starved_steps = 0;
        }
        ChunkDecision {
            mode: PrefillMode::Piggyback,
            chunk_tokens: if starved_override { CHUNK_ALIGNMENT.min(pending_prefill_tokens) } else { 0 },
            decode_reserved_tokens: active_decode_seqs,
            budget_ms,
            starved_override,
        }
    }
}

/// Action taken when preempting a victim sequence under KV memory pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptionAction {
    Recompute,
    SwapToPinnedRam,
}

/// Dynamic hysteresis watermarks computed from active sequences and total pool blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watermarks {
    pub trigger_free_blocks: usize,
    pub resume_free_blocks: usize,
}

/// Metadata for an active sequence eligible for watermark evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveSequenceInfo {
    pub request_id: u64,
    pub priority: RequestPriority,
    /// Monotonic sequence number assigned at admission (higher = younger, for LIFO).
    pub admitted_seq: u64,
    pub allocated_blocks: usize,
    pub remaining_decode_tokens: usize,
    pub no_disk_cache: bool,
}

/// Selected preemption victim and eviction/swap disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreemptionVictim {
    pub request_id: u64,
    pub action: PreemptionAction,
    pub freed_blocks: usize,
    pub requires_volatile_zero: bool,
}

/// Result of evaluating pool pressure against dynamic hysteresis watermarks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreemptionPlan {
    pub admission_paused: bool,
    pub watermarks: Watermarks,
    pub victims: Vec<PreemptionVictim>,
}

/// Dynamic watermark preemption policy: protects high-priority requests and evicts lowest-priority LIFO.
#[derive(Debug, Clone)]
pub struct PreemptionPolicy {
    swap_min_remaining_tokens: usize,
    protect_high_priority: bool,
    admission_paused: bool,
}

impl Default for PreemptionPolicy {
    fn default() -> Self {
        Self::new(DEFAULT_SWAP_MIN_REMAINING_TOKENS, true)
    }
}

impl PreemptionPolicy {
    pub fn new(swap_min_remaining_tokens: usize, protect_high_priority: bool) -> Self {
        Self { swap_min_remaining_tokens, protect_high_priority, admission_paused: false }
    }

    pub fn is_admission_paused(&self) -> bool {
        self.admission_paused
    }

    /// Computes dynamic hysteresis watermarks:
    /// `trigger = max(active_seqs * 2, total_blocks * 2%)`, `resume = trigger + max(active_seqs * 4, total_blocks * 5%)`.
    pub fn compute_watermarks(active_seqs: usize, total_blocks: usize) -> Watermarks {
        let pct_trigger = total_blocks.saturating_mul(WATERMARK_TRIGGER_PCT) / WATERMARK_PCT_DENOM;
        let trigger_free_blocks = active_seqs.saturating_mul(TRIGGER_BLOCKS_PER_SEQ).max(pct_trigger);
        let pct_resume = total_blocks.saturating_mul(WATERMARK_RESUME_PCT) / WATERMARK_PCT_DENOM;
        let extra = active_seqs.saturating_mul(RESUME_EXTRA_BLOCKS_PER_SEQ).max(pct_resume);
        Watermarks {
            trigger_free_blocks,
            resume_free_blocks: trigger_free_blocks.saturating_add(extra),
        }
    }

    /// Chooses `SwapToPinnedRam` when remaining decode budget justifies preserving state and pinned RAM fits;
    /// otherwise chooses `Recompute`.
    pub fn decide_action(&self, seq: &ActiveSequenceInfo, available_pinned_blocks: usize) -> PreemptionAction {
        if seq.remaining_decode_tokens > self.swap_min_remaining_tokens
            && available_pinned_blocks >= seq.allocated_blocks
        {
            PreemptionAction::SwapToPinnedRam
        } else {
            PreemptionAction::Recompute
        }
    }

    /// Evaluates pool free blocks and selects LIFO victims (lowest priority first) if below `trigger_free`.
    pub fn evaluate(
        &mut self,
        free_blocks: usize,
        total_blocks: usize,
        mut available_pinned_blocks: usize,
        active: &[ActiveSequenceInfo],
    ) -> PreemptionPlan {
        let watermarks = Self::compute_watermarks(active.len(), total_blocks);
        if free_blocks < watermarks.trigger_free_blocks {
            self.admission_paused = true;
        } else if free_blocks >= watermarks.resume_free_blocks {
            self.admission_paused = false;
        }
        if free_blocks >= watermarks.trigger_free_blocks {
            return PreemptionPlan { admission_paused: self.admission_paused, watermarks, victims: Vec::new() };
        }

        let mut candidates: Vec<&ActiveSequenceInfo> = active
            .iter()
            .filter(|seq| !self.protect_high_priority || seq.priority != RequestPriority::High)
            .collect();
        // Livelock breaker: when ALL active sequences are High priority (>1 active) and free blocks
        // fall below trigger watermark, allow preempting younger High requests while protecting the
        // oldest High leader so forward progress is guaranteed.
        if candidates.is_empty()
            && active.len() > 1
            && let Some(leader_id) = active
                .iter()
                .min_by_key(|s| (s.admitted_seq, s.request_id))
                .map(|s| s.request_id)
        {
            candidates = active
                .iter()
                .filter(|seq| seq.request_id != leader_id)
                .collect();
        }
        candidates.sort_by_key(|seq| (seq.priority, Reverse(seq.admitted_seq), Reverse(seq.request_id)));

        let mut victims = Vec::new();
        let mut simulated_free = free_blocks;
        for cand in candidates {
            if simulated_free >= watermarks.trigger_free_blocks {
                break;
            }
            let action = self.decide_action(cand, available_pinned_blocks);
            if action == PreemptionAction::SwapToPinnedRam {
                available_pinned_blocks = available_pinned_blocks.saturating_sub(cand.allocated_blocks);
            }
            simulated_free = simulated_free.saturating_add(cand.allocated_blocks);
            victims.push(PreemptionVictim {
                request_id: cand.request_id,
                action,
                freed_blocks: cand.allocated_blocks,
                requires_volatile_zero: cand.no_disk_cache,
            });
        }

        PreemptionPlan { admission_paused: self.admission_paused, watermarks, victims }
    }
}

pub mod continuous_batch;
pub use self::continuous_batch::{
    BatchSequenceState, BatchStepPlan, ContinuousBatchConfig, ContinuousBatchPlanner,
    DecodeStepItem, PreemptionExecution, PrefillChunkItem, SequenceExecPhase,
};

#[path = "suffix_tree.rs"]
mod suffix_tree;
pub use suffix_tree::{MAX_SUFFIX_TREE_NODES, SuffixDraftTree};

/// Outcome of verifying a speculative draft against target-model tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftVerification {
    pub accepted_count: usize,
    pub committed_tokens: Vec<u32>,
    pub acceptance_rate: f64,
}

/// Lightweight zero-extra-model N-gram prompt-lookup speculative drafter and verifier.
#[derive(Debug, Clone)]
pub struct PromptLookupSpeculator {
    min_ngram: usize,
    max_ngram: usize,
}

impl Default for PromptLookupSpeculator {
    fn default() -> Self {
        Self { min_ngram: DEFAULT_PROMPT_LOOKUP_MIN_NGRAM, max_ngram: DEFAULT_PROMPT_LOOKUP_MAX_NGRAM }
    }
}

impl PromptLookupSpeculator {
    pub fn new(min_ngram: usize, max_ngram: usize) -> Result<Self, InferError> {
        if min_ngram == 0 || min_ngram > max_ngram {
            return Err(InferError::InvalidRequest(
                "PromptLookupSpeculator requires 1 <= min_ngram <= max_ngram".to_owned(),
            ));
        }
        Ok(Self { min_ngram, max_ngram })
    }

    /// Enables speculative decoding only in the memory-bandwidth-bound regime (`active_batch <= M_cross / 4`).
    pub fn should_enable(active_batch: usize, m_cross: usize) -> bool {
        active_batch > 0 && active_batch <= m_cross / SPECULATIVE_BATCH_DIVISOR
    }

    /// Searches `context` for the longest recent N-gram suffix match (`max_ngram..=min_ngram`)
    /// and returns up to `max_draft` continuation tokens.
    pub fn propose_draft(&self, context: &[u32], max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || context.len() <= self.min_ngram {
            return Vec::new();
        }
        let top_n = self.max_ngram.min(context.len() - 1);
        for n in (self.min_ngram..=top_n).rev() {
            let needle = &context[context.len() - n..];
            for start in (0..context.len() - n).rev() {
                if &context[start..start + n] == needle {
                    let tail_start = start + n;
                    let tail_end = (tail_start + max_draft).min(context.len());
                    return context[tail_start..tail_end].to_vec();
                }
            }
        }
        Vec::new()
    }

    /// Searches multi-length suffixes across `context` (longest match prioritized, tie-broken
    /// by continuation occurrence frequency and recency) and returns up to `max_draft` tokens.
    pub fn propose_suffix_draft(&self, context: &[u32], max_draft: usize) -> Vec<u32> {
        suffix_tree::propose_suffix_draft_impl(context, self.min_ngram, self.max_ngram, max_draft)
    }

    /// Builds a frequency-ranked SuffixDecoding draft tree (`<= 8` nodes, valid `parent_indices`
    /// with root `0 -> -1`), emitting a 2-branch tree when a prefix node has multiple frequent
    /// continuations and falling back cleanly to a single chain otherwise.
    pub fn propose_suffix_tree(&self, context: &[u32], max_tokens: usize) -> SuffixDraftTree {
        suffix_tree::propose_suffix_tree_impl(context, self.min_ngram, self.max_ngram, max_tokens)
    }

    /// Verifies `draft` tokens against `target_tokens` (length `draft.len()` or `draft.len() + 1`).
    pub fn verify_draft(&self, draft: &[u32], target_tokens: &[u32]) -> DraftVerification {
        let accepted_count = draft.iter().zip(target_tokens.iter()).take_while(|(d, t)| d == t).count();
        let mut committed_tokens = Vec::with_capacity(accepted_count + 1);
        committed_tokens.extend_from_slice(&draft[..accepted_count]);
        if let Some(&correction_or_bonus) = target_tokens.get(accepted_count) {
            committed_tokens.push(correction_or_bonus);
        }
        let acceptance_rate = if draft.is_empty() { 0.0 } else { accepted_count as f64 / draft.len() as f64 };
        DraftVerification { accepted_count, committed_tokens, acceptance_rate }
    }
}

/// Default minimum speculative draft horizon when enabled.
pub const DEFAULT_SPEC_MIN_DRAFT_TOKENS: usize = 1;
/// Default maximum speculative draft horizon (`Verify` batch `1 + K <= 8`).
pub const DEFAULT_SPEC_MAX_DRAFT_TOKENS: usize = 4;
/// VRAM utilization watermark above which draft horizon scales down.
pub const DEFAULT_SPEC_VRAM_PRESSURE_WATERMARK: f64 = 0.85;
/// VRAM utilization hard watermark above which speculation pauses (`K = 0`).
pub const DEFAULT_SPEC_VRAM_PAUSE_WATERMARK: f64 = 0.95;

/// Configuration for [`SpeculativeStepBudgetController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeBudgetConfig {
    pub min_draft_tokens: usize,
    pub max_draft_tokens: usize,
    pub initial_draft_tokens: usize,
    pub ema_alpha: f64,
    pub low_accept_threshold: f64,
    pub high_accept_threshold: f64,
    pub collapse_accept_threshold: f64,
    pub vram_pressure_watermark: f64,
    pub vram_pause_watermark: f64,
}

impl Default for SpeculativeBudgetConfig {
    fn default() -> Self {
        Self {
            min_draft_tokens: DEFAULT_SPEC_MIN_DRAFT_TOKENS,
            max_draft_tokens: DEFAULT_SPEC_MAX_DRAFT_TOKENS,
            initial_draft_tokens: 3,
            ema_alpha: 0.25,
            low_accept_threshold: 0.9,
            high_accept_threshold: 2.0,
            collapse_accept_threshold: 0.25,
            vram_pressure_watermark: DEFAULT_SPEC_VRAM_PRESSURE_WATERMARK,
            vram_pause_watermark: DEFAULT_SPEC_VRAM_PAUSE_WATERMARK,
        }
    }
}

/// Per-step speculative draft budget hint emitted by L3 scheduler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeBudgetHint {
    pub draft_tokens: usize,
    pub throttled_by_vram: bool,
    pub throttled_by_acceptance: bool,
    pub avg_accept_len_ema: f64,
}

/// Adaptive speculative step budget controller that scales draft horizon `K` down
/// when `avg_accept_len` drops or VRAM pressure rises.
#[derive(Debug, Clone)]
pub struct SpeculativeStepBudgetController {
    config: SpeculativeBudgetConfig,
    current_k: usize,
    avg_accept_len_ema: f64,
    steps_observed: u64,
    throttled_by_acceptance: bool,
}

impl SpeculativeStepBudgetController {
    pub fn new(config: SpeculativeBudgetConfig) -> Result<Self, InferError> {
        if config.min_draft_tokens == 0 || config.min_draft_tokens > config.max_draft_tokens {
            return Err(InferError::InvalidRequest(
                "SpeculativeBudgetConfig requires 1 <= min_draft_tokens <= max_draft_tokens"
                    .to_owned(),
            ));
        }
        if !config.ema_alpha.is_finite() || config.ema_alpha <= 0.0 || config.ema_alpha > 1.0 {
            return Err(InferError::InvalidRequest(
                "SpeculativeBudgetConfig ema_alpha must be in (0, 1]".to_owned(),
            ));
        }
        if !config.low_accept_threshold.is_finite()
            || !config.high_accept_threshold.is_finite()
            || !config.collapse_accept_threshold.is_finite()
            || !config.vram_pressure_watermark.is_finite()
            || !config.vram_pause_watermark.is_finite()
        {
            return Err(InferError::InvalidRequest(
                "SpeculativeBudgetConfig thresholds must be finite".to_owned(),
            ));
        }
        let initial_k = config
            .initial_draft_tokens
            .clamp(config.min_draft_tokens, config.max_draft_tokens);
        Ok(Self {
            config,
            current_k: initial_k,
            avg_accept_len_ema: initial_k as f64,
            steps_observed: 0,
            throttled_by_acceptance: false,
        })
    }

    #[must_use]
    pub const fn current_draft_horizon(&self) -> usize {
        self.current_k
    }

    #[must_use]
    pub const fn avg_accept_len_ema(&self) -> f64 {
        self.avg_accept_len_ema
    }

    /// Updates `avg_accept_len_ema` after a verify round and tunes `current_k` up or down.
    pub fn observe_step(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let accepted_f = accepted.min(drafted) as f64;
        if !accepted_f.is_finite() {
            return;
        }
        if self.steps_observed == 0 {
            self.avg_accept_len_ema = accepted_f;
        } else {
            let a = self.config.ema_alpha;
            self.avg_accept_len_ema = a * accepted_f + (1.0 - a) * self.avg_accept_len_ema;
        }
        self.steps_observed = self.steps_observed.saturating_add(1);

        if self.steps_observed >= 2 && self.avg_accept_len_ema < self.config.collapse_accept_threshold
        {
            self.current_k = 0;
            self.throttled_by_acceptance = true;
        } else if self.avg_accept_len_ema < self.config.low_accept_threshold {
            let next_k = self.current_k.saturating_sub(1);
            self.current_k = next_k.max(self.config.min_draft_tokens);
            self.throttled_by_acceptance = true;
        } else if self.avg_accept_len_ema >= self.config.high_accept_threshold {
            let next_k = self.current_k.max(self.config.min_draft_tokens).saturating_add(1);
            self.current_k = next_k.min(self.config.max_draft_tokens);
            self.throttled_by_acceptance = false;
        } else {
            self.throttled_by_acceptance = false;
        }
    }

    /// Produces the step-level draft budget hint incorporating batch crossover, VRAM pressure,
    /// preemption admission state, and remaining decode/context capacity.
    #[must_use]
    pub fn recommend_budget(
        &self,
        active_batch: usize,
        m_cross: usize,
        vram_utilization: f64,
        admission_paused: bool,
        remaining_tokens: usize,
        remaining_ctx: usize,
    ) -> SpeculativeBudgetHint {
        if !PromptLookupSpeculator::should_enable(active_batch, m_cross)
            || remaining_tokens < 2
            || remaining_ctx < 2
        {
            return SpeculativeBudgetHint {
                draft_tokens: 0,
                throttled_by_vram: false,
                throttled_by_acceptance: self.throttled_by_acceptance,
                avg_accept_len_ema: self.avg_accept_len_ema,
            };
        }
        let util = if vram_utilization.is_finite() {
            vram_utilization.clamp(0.0, 1.0)
        } else {
            1.0
        };
        if admission_paused || util >= self.config.vram_pause_watermark {
            return SpeculativeBudgetHint {
                draft_tokens: 0,
                throttled_by_vram: true,
                throttled_by_acceptance: self.throttled_by_acceptance,
                avg_accept_len_ema: self.avg_accept_len_ema,
            };
        }
        let mut k = self.current_k;
        let mut throttled_by_vram = false;
        if util >= self.config.vram_pressure_watermark {
            throttled_by_vram = true;
            if k > 0 {
                k = (k / 2).max(self.config.min_draft_tokens).min(2);
            }
        }
        let max_by_capacity = remaining_tokens.min(remaining_ctx).min(7);
        k = k.min(max_by_capacity);
        SpeculativeBudgetHint {
            draft_tokens: k,
            throttled_by_vram,
            throttled_by_acceptance: self.throttled_by_acceptance,
            avg_accept_len_ema: self.avg_accept_len_ema,
        }
    }
}

#[cfg(test)]
mod spec_budget_tests {
    use super::*;

    #[test]
    fn speculative_budget_tunes_down_on_low_accept_and_high_vram_pressure()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut ctrl = SpeculativeStepBudgetController::new(SpeculativeBudgetConfig {
            min_draft_tokens: 1,
            max_draft_tokens: 4,
            initial_draft_tokens: 4,
            ..Default::default()
        })?;

        let healthy = ctrl.recommend_budget(1, 8, 0.50, false, 32, 64);
        assert_eq!(healthy.draft_tokens, 4);
        assert!(!healthy.throttled_by_vram);

        // High VRAM pressure halves/clamps K down cleanly.
        let pressured = ctrl.recommend_budget(1, 8, 0.90, false, 32, 64);
        assert!(pressured.throttled_by_vram);
        assert!(pressured.draft_tokens <= 2 && pressured.draft_tokens >= 1);

        // Admission paused or >= 95% VRAM pauses speculation (K = 0).
        let paused = ctrl.recommend_budget(1, 8, 0.96, false, 32, 64);
        assert!(paused.throttled_by_vram);
        assert_eq!(paused.draft_tokens, 0);

        // Repeated zero-accept rounds drive avg_accept_len_ema down and reduce horizon.
        for _ in 0..8 {
            ctrl.observe_step(4, 0);
        }
        let collapsed = ctrl.recommend_budget(1, 8, 0.40, false, 32, 64);
        assert!(collapsed.throttled_by_acceptance);
        assert_eq!(collapsed.draft_tokens, 0);
        Ok(())
    }
}

/// Dual-lane request isolation class separating interactive chat from background batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestLane {
    #[default]
    Interactive,
    Batch,
}

impl RequestLane {
    /// Maps an `EngineSubmitEnvelope` priority (`0` interactive vs `< 0` batch) to a lane.
    #[must_use]
    pub const fn from_priority(priority: i32) -> Self {
        if priority < 0 {
            Self::Batch
        } else {
            Self::Interactive
        }
    }
}

/// Parameters for the pure in-memory Vegas TTFT dual-lane congestion controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VegasTtftConfig {
    pub enabled: bool,
    pub min_batch_concurrency: usize,
    pub max_batch_concurrency: usize,
    pub initial_batch_concurrency: usize,
    pub alpha_ms: f64,
    pub beta_ms: f64,
    pub ema_alpha: f64,
}

impl Default for VegasTtftConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_batch_concurrency: 1,
            max_batch_concurrency: 4,
            initial_batch_concurrency: 2,
            alpha_ms: 15.0,
            beta_ms: 60.0,
            ema_alpha: 0.25,
        }
    }
}

/// Observable snapshot of [`VegasTtftController`] for `/dashboard/api/snapshot` & `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct VegasSnapshot {
    pub enabled: bool,
    pub batch_cwnd: usize,
    pub active_batch: usize,
    pub base_ttft_ms: f64,
    pub smoothed_ttft_ms: f64,
    pub queue_delay_ms: f64,
    pub interactive_samples: u64,
    pub batch_throttled_total: u64,
}

#[derive(Debug)]
struct VegasCounters {
    batch_cwnd: AtomicUsize,
    active_batch: AtomicUsize,
    batch_throttled_total: AtomicU64,
    batch_slot_notify: Notify,
}

#[derive(Debug)]
struct VegasControlState {
    base_ttft_ms: Option<f64>,
    smoothed_ttft_ms: Option<f64>,
    interactive_samples: u64,
}

/// RAII lease representing one admitted request in [`RequestLane::Batch`].
#[derive(Debug)]
pub struct VegasBatchLease {
    counters: Arc<VegasCounters>,
}

impl Drop for VegasBatchLease {
    fn drop(&mut self) {
        self.counters.active_batch.fetch_sub(1, Ordering::AcqRel);
        self.counters.batch_slot_notify.notify_waiters();
    }
}

/// Pure in-memory Vegas TTFT adaptive congestion controller protecting `Interactive` SLA
/// against concurrent `Batch` load.
#[derive(Debug, Clone)]
pub struct VegasTtftController {
    config: VegasTtftConfig,
    counters: Arc<VegasCounters>,
    state: Arc<Mutex<VegasControlState>>,
}

impl VegasTtftController {
    pub fn new(config: VegasTtftConfig) -> Result<Self, InferError> {
        if config.min_batch_concurrency == 0
            || config.min_batch_concurrency > config.max_batch_concurrency
        {
            return Err(InferError::InvalidRequest(
                "VegasTtftConfig requires 1 <= min_batch_concurrency <= max_batch_concurrency"
                    .to_owned(),
            ));
        }
        if !config.alpha_ms.is_finite()
            || !config.beta_ms.is_finite()
            || config.alpha_ms < 0.0
            || config.beta_ms < config.alpha_ms
        {
            return Err(InferError::InvalidRequest(
                "VegasTtftConfig requires 0 <= alpha_ms <= beta_ms".to_owned(),
            ));
        }
        if !config.ema_alpha.is_finite() || config.ema_alpha <= 0.0 || config.ema_alpha > 1.0 {
            return Err(InferError::InvalidRequest(
                "VegasTtftConfig ema_alpha must be in (0, 1]".to_owned(),
            ));
        }
        let init_cwnd = config
            .initial_batch_concurrency
            .clamp(config.min_batch_concurrency, config.max_batch_concurrency);
        Ok(Self {
            config,
            counters: Arc::new(VegasCounters {
                batch_cwnd: AtomicUsize::new(init_cwnd),
                active_batch: AtomicUsize::new(0),
                batch_throttled_total: AtomicU64::new(0),
                batch_slot_notify: Notify::new(),
            }),
            state: Arc::new(Mutex::new(VegasControlState {
                base_ttft_ms: None,
                smoothed_ttft_ms: None,
                interactive_samples: 0,
            })),
        })
    }

    #[must_use]
    pub fn with_enabled(enabled: bool, max_batch_concurrency: usize) -> Self {
        let max_batch = max_batch_concurrency.max(1);
        let cfg = VegasTtftConfig {
            enabled,
            min_batch_concurrency: 1,
            max_batch_concurrency: max_batch,
            initial_batch_concurrency: (max_batch / 2).max(1),
            ..VegasTtftConfig::default()
        };
        Self::new(cfg).unwrap_or_else(|_| Self {
            config: VegasTtftConfig {
                enabled,
                min_batch_concurrency: 1,
                max_batch_concurrency: 1,
                initial_batch_concurrency: 1,
                ..VegasTtftConfig::default()
            },
            counters: Arc::new(VegasCounters {
                batch_cwnd: AtomicUsize::new(1),
                active_batch: AtomicUsize::new(0),
                batch_throttled_total: AtomicU64::new(0),
                batch_slot_notify: Notify::new(),
            }),
            state: Arc::new(Mutex::new(VegasControlState {
                base_ttft_ms: None,
                smoothed_ttft_ms: None,
                interactive_samples: 0,
            })),
        })
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Acquires a dual-lane admission slot. `Interactive` requests always pass without batch throttling.
    pub fn try_acquire_lane(&self, lane: RequestLane) -> Result<Option<VegasBatchLease>, InferError> {
        if !self.config.enabled || lane == RequestLane::Interactive {
            return Ok(None);
        }
        loop {
            let cwnd = self.counters.batch_cwnd.load(Ordering::Acquire);
            let active = self.counters.active_batch.load(Ordering::Acquire);
            if active >= cwnd {
                self.counters
                    .batch_throttled_total
                    .fetch_add(1, Ordering::Relaxed);
                return Err(InferError::TooManyRequests(format!(
                    "vegas batch lane window full ({active}/{cwnd})"
                )));
            }
            if self
                .counters
                .active_batch
                .compare_exchange_weak(active, active + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(Some(VegasBatchLease {
                    counters: Arc::clone(&self.counters),
                }));
            }
        }
    }

    /// Acquires a batch-lane admission slot asynchronously using `Notify` (zero busy-poll).
    /// Returns `Ok(None)` immediately if `cancel_flag` is set before admission.
    pub async fn acquire_batch_lane_notified(
        &self,
        cancel_flag: &AtomicBool,
        cancel_notify: &Notify,
    ) -> Result<Option<VegasBatchLease>, InferError> {
        if !self.config.enabled {
            return Ok(None);
        }
        loop {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(InferError::Cancelled);
            }
            let slot_notified = self.counters.batch_slot_notify.notified();
            let cancelled = cancel_notify.notified();
            tokio::pin!(slot_notified);
            tokio::pin!(cancelled);
            slot_notified.as_mut().enable();
            cancelled.as_mut().enable();
            match self.try_acquire_lane(RequestLane::Batch) {
                Ok(lease) => return Ok(lease),
                Err(_) => {
                    tokio::select! {
                        () = slot_notified => {}
                        () = cancelled => {}
                    }
                }
            }
        }
    }

    /// Feeds an observed TTFT (ms) sample into the Vegas controller to adapt `batch_cwnd`.
    pub fn observe_ttft_ms(&self, lane: RequestLane, ttft_ms: f64) {
        if !self.config.enabled || !ttft_ms.is_finite() || ttft_ms < 0.0 {
            return;
        }
        let sample = ttft_ms.max(0.1);
        let Ok(mut guard) = self.state.lock() else {
            return;
        };
        if lane == RequestLane::Batch && guard.interactive_samples > 0 {
            return;
        }
        if lane == RequestLane::Interactive {
            guard.interactive_samples = guard.interactive_samples.saturating_add(1);
        }
        let base = match guard.base_ttft_ms {
            Some(prev) => prev.min(sample),
            None => sample,
        };
        guard.base_ttft_ms = Some(base);
        let smoothed = match guard.smoothed_ttft_ms {
            Some(prev) => self.config.ema_alpha * sample + (1.0 - self.config.ema_alpha) * prev,
            None => sample,
        };
        guard.smoothed_ttft_ms = Some(smoothed);

        if lane == RequestLane::Interactive {
            let queue_delay_ms = (smoothed - base).max(0.0);
            let cur_cwnd = self.counters.batch_cwnd.load(Ordering::Acquire);
            let next_cwnd = if queue_delay_ms > self.config.beta_ms {
                if queue_delay_ms > self.config.beta_ms * 2.0 {
                    (cur_cwnd / 2).max(self.config.min_batch_concurrency)
                } else {
                    cur_cwnd
                        .saturating_sub(1)
                        .max(self.config.min_batch_concurrency)
                }
            } else if queue_delay_ms < self.config.alpha_ms {
                cur_cwnd
                    .saturating_add(1)
                    .min(self.config.max_batch_concurrency)
            } else {
                cur_cwnd
            };
            self.counters.batch_cwnd.store(next_cwnd, Ordering::Release);
            if next_cwnd > cur_cwnd {
                self.counters.batch_slot_notify.notify_waiters();
            }
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> VegasSnapshot {
        let (base, smoothed, interactive_samples) = self
            .state
            .lock()
            .map(|g| (g.base_ttft_ms, g.smoothed_ttft_ms, g.interactive_samples))
            .unwrap_or((None, None, 0));
        let base_ttft_ms = base.unwrap_or(0.0);
        let smoothed_ttft_ms = smoothed.unwrap_or(0.0);
        VegasSnapshot {
            enabled: self.config.enabled,
            batch_cwnd: self.counters.batch_cwnd.load(Ordering::Acquire),
            active_batch: self.counters.active_batch.load(Ordering::Acquire),
            base_ttft_ms,
            smoothed_ttft_ms,
            queue_delay_ms: (smoothed_ttft_ms - base_ttft_ms).max(0.0),
            interactive_samples,
            batch_throttled_total: self.counters.batch_throttled_total.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod vegas_tests {
    use super::*;

    #[test]
    fn vegas_ttft_controller_shrinks_and_recovers_batch_cwnd_and_never_blocks_interactive()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctrl = VegasTtftController::new(VegasTtftConfig {
            enabled: true,
            min_batch_concurrency: 1,
            max_batch_concurrency: 4,
            initial_batch_concurrency: 3,
            alpha_ms: 10.0,
            beta_ms: 40.0,
            ema_alpha: 0.5,
        })?;

        // Establish low baseline interactive TTFT -> cwnd grows toward max (4)
        ctrl.observe_ttft_ms(RequestLane::Interactive, 20.0);
        assert_eq!(ctrl.snapshot().batch_cwnd, 4);

        // High TTFT spike pushes queue_delay > beta_ms -> cwnd shrinks down to min (1)
        for _ in 0..4 {
            ctrl.observe_ttft_ms(RequestLane::Interactive, 200.0);
        }
        assert_eq!(ctrl.snapshot().batch_cwnd, 1);

        // Batch lane admits 1 request and rejects 2nd while full
        let b1 = ctrl.try_acquire_lane(RequestLane::Batch)?;
        assert!(b1.is_some());
        assert!(matches!(
            ctrl.try_acquire_lane(RequestLane::Batch),
            Err(InferError::TooManyRequests(_))
        ));
        assert_eq!(ctrl.snapshot().batch_throttled_total, 1);

        // Interactive lane is NEVER blocked by saturated batch window
        let i1 = ctrl.try_acquire_lane(RequestLane::Interactive)?;
        assert!(i1.is_none());

        drop(b1);
        let b2 = ctrl.try_acquire_lane(RequestLane::Batch)?;
        assert!(b2.is_some());
        drop(b2);

        // Return to low interactive TTFT -> cwnd expands again
        for _ in 0..8 {
            ctrl.observe_ttft_ms(RequestLane::Interactive, 20.0);
        }
        assert!(ctrl.snapshot().batch_cwnd > 1);
        Ok(())
    }
}
