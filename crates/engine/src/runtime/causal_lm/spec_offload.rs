//! `Prism-SpecOffload` (`docs/infer/06` §2.5 & `03` §5.2):
//! - Strictly target-distribution-equivalent speculative decoding (`NativeMtp`, `Eagle3Tree`,
//!   `HotSubsetSelfDraft` 0-IO VRAM-only MoE drafting, and `PromptLookup`).
//! - Expert Union deduplication (`deduplicate_expert_union`) feeding `TieredExpertPool` in a single
//!   batched pass with exact cold-read byte savings accounting.
//! - Exact Leviathan/Chen rejection sampling + `llguidance` / `top_k` / `min_p` / `top_p` support.
//! - Atomic `ShadowSlot` state capture & `rollback_to_pos` across FullAttn KV, SWA ring buffers,
//!   GDN recurrent `conv_state`/`ssm_state`, and Qwen4 PLE rings.
//! - `M = 1..=8` batched forward verification & `verify_row_level_batch_invariance`.

#[path = "spec_offload_paged.rs"]
mod paged_moe;

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::Instant;

use prism_hal::{DecodeFloorReport, GemmShape, HalDevice};
use prism_protocol::AccelBackend;
use rayon::prelude::*;

use crate::error::InferError;
use crate::placement::config::MoeRoutingKind;
use crate::scheduler::expert_cache::{
    ColdExpertDispatchLane, ExpertKey, ExpertTierHit, TieredExpertPool, TieredResolveStep,
};
use crate::scheduler::kv_pool::{GdnLayerState, SequenceKvState};
use crate::scheduler::{
    PromptLookupSpeculator, SpeculativeBudgetConfig, SpeculativeStepBudgetController,
};
use crate::runtime::linear::LinearLayer;
use crate::runtime::mla::TreeVerifyMask;
use crate::runtime::tokenizer::IncrementalUtf8Decoder;

use super::CausalLmModel;
use super::frontier_wiring::{FrontierPrefillInput, FrontierRequestShadow};
use super::grammar::GrammarController;
use super::ops::{
    apply_layer_rope_if_enabled, apply_mlp_act_mul_clamped, apply_mlp_act_mul_gpt_oss,
    attn_softmax_with_sink, compute_irope_temperature_scale, is_geglu_act, safe_sigmoid, safe_silu,
    safe_softplus, split_q_and_gate,
};
use super::prefill::RequestStateGuard;
use super::qwen4::Qwen4PleShadow;
pub use super::sampling::DeviceSamplingPlan;
use super::sampling::sample_logits_fused;
use super::types::{
    DecodeScratch, DenseMlp, FullAttnLayer, FusedExpertMlp, Gemma4ParallelMoeMlp,
    GenerationOutput, LayerAttention, MlpBlock, NvmeExpertPager, RopeLayerSpec, SamplingParams,
};

const MAX_VERIFY_BATCH: usize = 8;

/// Speculative drafting source supported by `Prism-SpecOffload`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecDraftSource {
    /// Native resident Qwen4/DeepSeek Multi-Token Prediction head (`Qwen4MtpHead`).
    NativeMtp,
    /// Multi-branch EAGLE-3 tree verification via `TreeVerifyMask`.
    Eagle3Tree,
    /// Universal 0-IO MoE self-drafting using ONLY VRAM-resident hot experts + shared expert.
    HotSubsetSelfDraft,
    /// Zero-overhead N-gram prompt lookup fallback (`PromptLookupSpeculator`).
    PromptLookup,
}

/// Resolution outcome when mapping a requested [`SpecDraftSource`] to the runtime model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecDraftResolution {
    pub requested: SpecDraftSource,
    pub effective: SpecDraftSource,
    pub degraded: bool,
    pub reason: Option<&'static str>,
}

/// Configuration driving `Prism-SpecOffload` generation & verification.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecOffloadConfig {
    pub enabled: bool,
    pub draft_source: SpecDraftSource,
    pub max_draft_tokens: usize,
    /// Optional cap on VRAM-resident expert IDs (`0..cap`) when drafting without an external `TieredExpertPool`.
    pub vram_hot_experts_per_layer: Option<usize>,
    /// Optional deterministic per-round draft injection (primarily for Gate 3 rejection verification).
    pub forced_draft_tokens: Option<Vec<u32>>,
    /// Optional OpenAI Predicted Outputs token stream for edit/rewrite acceleration.
    pub predicted_tokens: Option<Vec<u32>>,
    /// Host/device VRAM utilization hint `[0.0, 1.0]` passed to `SpeculativeStepBudgetController`.
    pub vram_utilization_hint: f64,
    pub admission_paused: bool,
}

impl Default for SpecOffloadConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            draft_source: SpecDraftSource::PromptLookup,
            max_draft_tokens: 3,
            vram_hot_experts_per_layer: None,
            forced_draft_tokens: None,
            predicted_tokens: None,
            vram_utilization_hint: 0.40,
            admission_paused: false,
        }
    }
}

impl SpecOffloadConfig {
    /// Disables speculative decoding (strict 1-token sequential baseline).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            draft_source: SpecDraftSource::PromptLookup,
            max_draft_tokens: 0,
            vram_hot_experts_per_layer: None,
            forced_draft_tokens: None,
            predicted_tokens: None,
            vram_utilization_hint: 0.0,
            admission_paused: false,
        }
    }

    /// Selects the optimal resident draft source for `model` with zero cold I/O.
    #[must_use]
    pub fn auto_for_model(model: &CausalLmModel) -> Self {
        if model.draft_limit == 0 {
            return Self::disabled();
        }
        let max_draft = if model.has_nvme_paged_experts() {
            model.draft_limit.min(3)
        } else {
            model.draft_limit
        };
        Self::with_source(model.select_spec_draft_source(), max_draft)
    }

    /// Creates a config pinning a specific [`SpecDraftSource`] and draft horizon `K`.
    #[must_use]
    pub fn with_source(draft_source: SpecDraftSource, max_draft_tokens: usize) -> Self {
        Self {
            enabled: max_draft_tokens > 0,
            draft_source,
            max_draft_tokens: max_draft_tokens.clamp(0, MAX_VERIFY_BATCH - 1),
            vram_hot_experts_per_layer: None,
            forced_draft_tokens: None,
            predicted_tokens: None,
            vram_utilization_hint: 0.40,
            admission_paused: false,
        }
    }

    /// Attaches OpenAI Predicted Outputs token IDs for edit/rewrite speculative acceleration.
    #[must_use]
    pub fn with_predicted_tokens(mut self, predicted_tokens: Vec<u32>) -> Self {
        self.predicted_tokens = (!predicted_tokens.is_empty()).then_some(predicted_tokens);
        self
    }
}

/// Extended generation output including exact token IDs and speculative telemetry counters.
#[derive(Debug, Clone)]
pub struct SpecGenerationOutput {
    pub output: GenerationOutput,
    pub generated_ids: Vec<u32>,
    pub spec_drafted_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_verify_steps: u64,
    pub spec_rollbacks: u64,
    pub spec_verify_time_us: u64,
    pub spec_cold_read_bytes_saved: u64,
}

/// Deduplicated sorted Expert Union for one MoE layer across `K+1` speculative candidate positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertUnionBatch {
    pub layer_idx: u16,
    pub naive_expert_ids: Vec<u16>,
    pub union_expert_ids: Vec<u16>,
    pub naive_requests: usize,
    pub unique_requests: usize,
    pub dedup_count: usize,
}

/// Step-level report from resolving a deduplicated Expert Union against [`TieredExpertPool`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertUnionTieredReport {
    pub batch: ExpertUnionBatch,
    pub naive_cold_read_bytes: u64,
    pub actual_cold_read_bytes: u64,
    pub cold_read_bytes_saved: u64,
    pub cold_read_reduction_ratio: f64,
    pub cold_lane: ColdExpertDispatchLane,
    pub tier1_hits: usize,
    pub tier2_hits: usize,
    pub tier3_nvme_reads: usize,
    pub nvme_bytes_read: u64,
}

/// Computes the sorted deduplicated union of routed expert IDs across `K+1` candidate positions.
#[must_use]
pub fn deduplicate_expert_union<S: AsRef<[u16]>>(
    layer_idx: u16,
    routed_per_token: &[S],
) -> ExpertUnionBatch {
    let total_naive: usize = routed_per_token.iter().map(|s| s.as_ref().len()).sum();
    let mut naive_expert_ids = Vec::with_capacity(total_naive);
    for slice in routed_per_token {
        naive_expert_ids.extend_from_slice(slice.as_ref());
    }
    let mut union_expert_ids = naive_expert_ids.clone();
    union_expert_ids.sort_unstable();
    union_expert_ids.dedup();
    let unique_requests = union_expert_ids.len();
    ExpertUnionBatch {
        layer_idx,
        naive_requests: naive_expert_ids.len(),
        unique_requests,
        dedup_count: naive_expert_ids.len().saturating_sub(unique_requests),
        naive_expert_ids,
        union_expert_ids,
    }
}

fn expert_cold_byte_size(
    pool: &TieredExpertPool,
    layer_idx: u16,
    expert_id: u16,
    fallback_bytes: u64,
) -> u64 {
    let key = ExpertKey {
        layer_idx,
        expert_id,
    };
    if let Some(nvme) = pool.nvme_backing()
        && let Some(span) = nvme.layout().get(layer_idx, expert_id)
    {
        return span.byte_len;
    }
    if let Some((_, g, u, d)) = pool.ram_expert_meta(key) {
        let sum = g.saturating_add(u).saturating_add(d);
        if sum > 0 {
            return sum.max(fallback_bytes);
        }
    }
    fallback_bytes
}

/// Feeds the deduplicated Expert Union for `layer_idx` into [`TieredExpertPool`] in ONE batched
/// pass and measures exact cold-read bytes saved vs naive per-token cold expert reads.
pub fn resolve_expert_union_tiered<S: AsRef<[u16]>>(
    pool: &mut TieredExpertPool,
    layer_idx: u16,
    routed_per_token: &[S],
    batch_tokens: usize,
    bytes_per_expert_fallback: u64,
) -> Result<(TieredResolveStep, ExpertUnionTieredReport), InferError> {
    let batch = deduplicate_expert_union(layer_idx, routed_per_token);
    let mut pre_vram_flags = Vec::with_capacity(batch.union_expert_ids.len());
    let mut naive_cold_read_bytes = 0u64;
    for &eid in &batch.naive_expert_ids {
        let key = ExpertKey {
            layer_idx,
            expert_id: eid,
        };
        if !pool.vram_pool().contains(key) {
            naive_cold_read_bytes = naive_cold_read_bytes.saturating_add(expert_cold_byte_size(
                pool,
                layer_idx,
                eid,
                bytes_per_expert_fallback,
            ));
        }
    }
    for &eid in &batch.union_expert_ids {
        pre_vram_flags.push(pool.vram_pool().contains(ExpertKey {
            layer_idx,
            expert_id: eid,
        }));
    }

    let step = pool.resolve_experts_step(
        layer_idx,
        &batch.union_expert_ids,
        batch_tokens.max(1),
        false,
    )?;

    let mut actual_cold_read_bytes = 0u64;
    for ((&eid, &was_vram), &hit) in batch
        .union_expert_ids
        .iter()
        .zip(pre_vram_flags.iter())
        .zip(step.hits.iter())
    {
        match hit {
            ExpertTierHit::Tier1Vram { .. } => {}
            ExpertTierHit::Tier2Ram { .. } => {
                actual_cold_read_bytes = actual_cold_read_bytes.saturating_add(
                    expert_cold_byte_size(pool, layer_idx, eid, bytes_per_expert_fallback),
                );
            }
            ExpertTierHit::Tier3NvmeDirectIo { bytes_read, .. } => {
                actual_cold_read_bytes = actual_cold_read_bytes.saturating_add(bytes_read);
            }
            ExpertTierHit::MissUnbacked => {
                if !was_vram && bytes_per_expert_fallback > 0 {
                    actual_cold_read_bytes =
                        actual_cold_read_bytes.saturating_add(bytes_per_expert_fallback);
                }
            }
        }
    }

    // Align naive baseline with physical NVMe alignment when actual Direct-IO padded blocks.
    naive_cold_read_bytes = naive_cold_read_bytes.max(actual_cold_read_bytes);
    let cold_read_bytes_saved = naive_cold_read_bytes.saturating_sub(actual_cold_read_bytes);
    let cold_read_reduction_ratio = if actual_cold_read_bytes > 0 {
        naive_cold_read_bytes as f64 / actual_cold_read_bytes as f64
    } else if naive_cold_read_bytes > 0 {
        naive_cold_read_bytes as f64
    } else {
        1.0
    };

    crate::scheduler::telemetry::global_telemetry()
        .record_spec_cold_read_savings(cold_read_bytes_saved, naive_cold_read_bytes);

    let report = ExpertUnionTieredReport {
        batch,
        naive_cold_read_bytes,
        actual_cold_read_bytes,
        cold_read_bytes_saved,
        cold_read_reduction_ratio,
        cold_lane: step.cold_lane,
        tier1_hits: step.tier1_hits,
        tier2_hits: step.tier2_hits,
        tier3_nvme_reads: step.tier3_nvme_reads,
        nvme_bytes_read: step.nvme_bytes_read,
    };
    Ok((step, report))
}

/// Draft probability specification passed to [`speculative_verify_and_sample`].
#[derive(Debug, Clone, Copy)]
pub enum DraftDistribution<'a> {
    /// Explicit normalized probability vectors `[K][V]` per draft position.
    Probabilities(&'a [&'a [f32]]),
    /// Raw draft logits `[K][V]` transformed through the active sampling plan.
    Logits(&'a [&'a [f32]]),
    /// Point-mass deterministic draft (`p_draft(x_i) = 1.0`).
    DeterministicPointMass,
}

/// Result of [`speculative_verify_and_sample`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecVerifyResult {
    pub accepted_draft_count: usize,
    pub committed_tokens: Vec<u32>,
    pub rejected_at: Option<usize>,
    pub emitted_bonus_token: bool,
}

/// Computes the exact filtered & normalized target probability distribution matching
/// `sampling::sample_logits_fused` (with `llguidance` bitmask, penalties, `temperature`,
/// `top_k`, `min_p`, `top_p`, and `is_finite()` guards).
pub fn compute_sampling_distribution(
    logits: &[f32],
    history: &[u32],
    llguidance_bitmask: Option<&[u32]>,
    plan: &DeviceSamplingPlan,
) -> Result<Vec<f32>, InferError> {
    if logits.is_empty() {
        return Err(InferError::InvalidArtifact(
            "cannot compute sampling distribution from empty logits".to_owned(),
        ));
    }
    if !plan.temperature.is_finite() || plan.temperature < 0.0 {
        return Err(InferError::InvalidRequest(
            "sampling temperature must be finite and non-negative".to_owned(),
        ));
    }

    let overrides = build_penalized_overrides_map(logits, history, plan);
    if plan.is_greedy() {
        let best_idx = select_greedy_argmax(logits, llguidance_bitmask, &overrides)?;
        let mut probs = vec![0.0f32; logits.len()];
        probs[best_idx] = 1.0;
        return Ok(probs);
    }

    let probs_f64 = compute_sampling_distribution_f64(logits, llguidance_bitmask, &overrides, plan)?;
    let mut out = vec![0.0f32; logits.len()];
    for (idx, p) in probs_f64 {
        if p.is_finite() && p >= 0.0 {
            out[idx] = p as f32;
        }
    }
    Ok(out)
}

/// Performs exact target-distribution-equivalent speculative verification and sampling:
/// - Greedy (`plan.is_greedy()`): accepts consecutive `draft_tokens[i] == argmax(target_logits[i])`
///   and emits first corrected argmax or bonus token from `target_logits[K]`.
/// - Stochastic (`temperature > 0.0`): exact Leviathan/Chen rejection sampling accepting `x_i` with
///   probability `min(1, p_target(x_i) / p_draft(x_i))`, drawing from normalized residual
///   `norm(max(0, p_target - p_draft))` on first rejection, or bonus token from `p_target[K]`.
pub fn speculative_verify_and_sample(
    draft_tokens: &[u32],
    target_logits: &[&[f32]],
    draft_dist: DraftDistribution<'_>,
    base_history: &[u32],
    llguidance_bitmasks: Option<&[Option<&[u32]>]>,
    plan: &DeviceSamplingPlan,
    rng_state: &mut u64,
) -> Result<SpecVerifyResult, InferError> {
    let k = draft_tokens.len();
    if target_logits.len() != k + 1 {
        return Err(InferError::InvalidRequest(format!(
            "speculative_verify_and_sample requires K+1 ({}) target_logits slices, got {}",
            k + 1,
            target_logits.len()
        )));
    }
    if !plan.temperature.is_finite() || plan.temperature < 0.0 {
        return Err(InferError::InvalidRequest(
            "sampling temperature must be finite and non-negative".to_owned(),
        ));
    }
    let vocab_size = target_logits[0].len();
    if vocab_size == 0 || target_logits.iter().any(|row| row.len() != vocab_size) {
        return Err(InferError::InvalidRequest(
            "speculative_verify_and_sample target_logits rows must be non-empty and uniform length"
                .to_owned(),
        ));
    }
    for &tok in draft_tokens {
        if (tok as usize) >= vocab_size {
            return Err(InferError::InvalidRequest(format!(
                "draft token {tok} >= vocab_size {vocab_size}"
            )));
        }
    }
    match draft_dist {
        DraftDistribution::Probabilities(rows) | DraftDistribution::Logits(rows) => {
            if rows.len() != k || rows.iter().any(|r| r.len() != vocab_size) {
                return Err(InferError::InvalidRequest(
                    "draft distribution slice count or vocab length mismatch".to_owned(),
                ));
            }
        }
        DraftDistribution::DeterministicPointMass => {}
    }

    let mut step_history = Vec::with_capacity(base_history.len() + k);
    step_history.extend_from_slice(base_history);

    if plan.is_greedy() {
        let mut committed_tokens = Vec::with_capacity(k + 1);
        let mut accepted_draft_count = 0usize;
        let mut rejected_at = None;
        for (i, &d_tok) in draft_tokens.iter().enumerate() {
            let mask_i = llguidance_bitmasks.and_then(|ms| ms.get(i).copied().flatten());
            let overrides = build_penalized_overrides_map(target_logits[i], &step_history, plan);
            let target_tok = select_greedy_argmax(target_logits[i], mask_i, &overrides)? as u32;
            if d_tok == target_tok {
                committed_tokens.push(d_tok);
                step_history.push(d_tok);
                accepted_draft_count += 1;
            } else {
                committed_tokens.push(target_tok);
                rejected_at = Some(i);
                break;
            }
        }
        let emitted_bonus_token = rejected_at.is_none();
        if emitted_bonus_token {
            let mask_k = llguidance_bitmasks.and_then(|ms| ms.get(k).copied().flatten());
            let overrides = build_penalized_overrides_map(target_logits[k], &step_history, plan);
            let bonus_tok = select_greedy_argmax(target_logits[k], mask_k, &overrides)? as u32;
            committed_tokens.push(bonus_tok);
        }
        return Ok(SpecVerifyResult {
            accepted_draft_count,
            committed_tokens,
            rejected_at,
            emitted_bonus_token,
        });
    }

    // Stochastic Leviathan/Chen rejection sampling.
    let mut committed_tokens = Vec::with_capacity(k + 1);
    let mut accepted_draft_count = 0usize;
    let mut rejected_at = None;

    for (i, &d_tok) in draft_tokens.iter().enumerate() {
        let mask_i = llguidance_bitmasks.and_then(|ms| ms.get(i).copied().flatten());
        let overrides = build_penalized_overrides_map(target_logits[i], &step_history, plan);
        let target_sparse =
            compute_sampling_distribution_f64(target_logits[i], mask_i, &overrides, plan)?;

        let mut p_target = vec![0.0_f64; vocab_size];
        for (idx, p) in target_sparse {
            if p.is_finite() && p >= 0.0 {
                p_target[idx] = p;
            }
        }

        let p_draft: Vec<f64> = match draft_dist {
            DraftDistribution::Probabilities(rows) => validate_and_normalize_probs(rows[i])?,
            DraftDistribution::Logits(rows) => {
                let d_overrides = build_penalized_overrides_map(rows[i], &step_history, plan);
                let d_sparse =
                    compute_sampling_distribution_f64(rows[i], mask_i, &d_overrides, plan)?;
                let mut dense = vec![0.0_f64; vocab_size];
                for (idx, p) in d_sparse {
                    if p.is_finite() && p >= 0.0 {
                        dense[idx] = p;
                    }
                }
                dense
            }
            DraftDistribution::DeterministicPointMass => {
                let mut dense = vec![0.0_f64; vocab_size];
                dense[d_tok as usize] = 1.0;
                dense
            }
        };

        let pt = p_target[d_tok as usize];
        let pd = p_draft[d_tok as usize];
        let accept_prob = if pd.is_finite() && pd > 0.0 && pt.is_finite() && pt > 0.0 {
            (pt / pd).min(1.0)
        } else {
            0.0
        };
        let u = draw_unit_f64(rng_state);
        if u < accept_prob {
            committed_tokens.push(d_tok);
            step_history.push(d_tok);
            accepted_draft_count += 1;
        } else {
            let mut residual = vec![0.0_f64; vocab_size];
            let mut res_sum = 0.0_f64;
            for v in 0..vocab_size {
                let diff = p_target[v] - p_draft[v];
                if diff.is_finite() && diff > 0.0 {
                    residual[v] = diff;
                    res_sum += diff;
                }
            }
            let corr = if res_sum.is_finite() && res_sum > 0.0 {
                sample_from_dense_f64(&residual, res_sum, rng_state)?
            } else {
                let t_sum: f64 = p_target.iter().copied().filter(|p| p.is_finite() && *p > 0.0).sum();
                sample_from_dense_f64(&p_target, t_sum, rng_state)?
            };
            committed_tokens.push(corr);
            rejected_at = Some(i);
            break;
        }
    }

    let emitted_bonus_token = rejected_at.is_none();
    if emitted_bonus_token {
        let mask_k = llguidance_bitmasks.and_then(|ms| ms.get(k).copied().flatten());
        let overrides = build_penalized_overrides_map(target_logits[k], &step_history, plan);
        let bonus_sparse =
            compute_sampling_distribution_f64(target_logits[k], mask_k, &overrides, plan)?;
        let bonus_sum: f64 = bonus_sparse.iter().map(|&(_, p)| p).sum();
        let bonus_tok = sample_from_sparse_f64(&bonus_sparse, bonus_sum, rng_state)?;
        committed_tokens.push(bonus_tok);
    }

    Ok(SpecVerifyResult {
        accepted_draft_count,
        committed_tokens,
        rejected_at,
        emitted_bonus_token,
    })
}

fn validate_and_normalize_probs(raw: &[f32]) -> Result<Vec<f64>, InferError> {
    let mut out = Vec::with_capacity(raw.len());
    let mut sum = 0.0_f64;
    for &p in raw {
        let pf = f64::from(p);
        if !pf.is_finite() || pf < 0.0 {
            return Err(InferError::InvalidRequest(
                "draft probability vector contains negative or non-finite value".to_owned(),
            ));
        }
        sum += pf;
        out.push(pf);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(InferError::InvalidRequest(
            "draft probability vector has zero or non-finite total mass".to_owned(),
        ));
    }
    for v in &mut out {
        *v /= sum;
    }
    Ok(out)
}

fn build_penalized_overrides_map(
    logits: &[f32],
    history: &[u32],
    plan: &DeviceSamplingPlan,
) -> Vec<(usize, f32)> {
    let apply_rep = (plan.repetition_penalty - 1.0).abs() > 1e-4 && plan.repetition_penalty > 0.0;
    let apply_pres = plan.presence_penalty.abs() > 1e-4;
    let apply_freq = plan.frequency_penalty.abs() > 1e-4;
    if history.is_empty() || (!apply_rep && !apply_pres && !apply_freq) {
        return Vec::new();
    }
    let mut counts: BTreeMap<usize, u32> = BTreeMap::new();
    for &tok in history {
        let idx = tok as usize;
        if idx < logits.len() {
            *counts.entry(idx).or_insert(0) += 1;
        }
    }
    let mut overrides = Vec::with_capacity(counts.len());
    for (idx, count) in counts {
        let mut val = logits[idx];
        if val.is_finite() {
            if apply_rep {
                if val > 0.0 {
                    val /= plan.repetition_penalty;
                } else {
                    val *= plan.repetition_penalty;
                }
            }
            if apply_pres {
                val -= plan.presence_penalty;
            }
            if apply_freq {
                val -= plan.frequency_penalty * (count as f32);
            }
        }
        overrides.push((idx, val));
    }
    overrides
}

fn visit_allowed_logits(
    logits: &[f32],
    llguidance_bitmask: Option<&[u32]>,
    overrides: &[(usize, f32)],
    mut visit: impl FnMut(usize, f32),
) {
    let mut ov_cursor = 0usize;
    match llguidance_bitmask {
        Some(mask) => {
            let max_words = logits.len().div_ceil(32).min(mask.len());
            for (word_idx, &word) in mask[..max_words].iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base = word_idx * 32;
                let mut w = word;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + bit;
                    if idx >= logits.len() {
                        break;
                    }
                    while ov_cursor < overrides.len() && overrides[ov_cursor].0 < idx {
                        ov_cursor += 1;
                    }
                    let val = if ov_cursor < overrides.len() && overrides[ov_cursor].0 == idx {
                        let v = overrides[ov_cursor].1;
                        ov_cursor += 1;
                        v
                    } else {
                        logits[idx]
                    };
                    if val.is_finite() {
                        visit(idx, val);
                    }
                }
            }
        }
        None => {
            for (idx, &raw) in logits.iter().enumerate() {
                let val = if ov_cursor < overrides.len() && overrides[ov_cursor].0 == idx {
                    let v = overrides[ov_cursor].1;
                    ov_cursor += 1;
                    v
                } else {
                    raw
                };
                if val.is_finite() {
                    visit(idx, val);
                }
            }
        }
    }
}

fn select_greedy_argmax(
    logits: &[f32],
    llguidance_bitmask: Option<&[u32]>,
    overrides: &[(usize, f32)],
) -> Result<usize, InferError> {
    let mut best: Option<(usize, f32)> = None;
    visit_allowed_logits(logits, llguidance_bitmask, overrides, |idx, val| {
        if best.is_none_or(|(_, b_val)| val > b_val) {
            best = Some((idx, val));
        }
    });
    best.map(|(idx, _)| idx).ok_or_else(|| {
        InferError::InvalidArtifact(
            "numerical divergence: no finite allowed logit available for greedy decode".to_owned(),
        )
    })
}

#[inline]
fn cmp_f64_desc(a: &(usize, f64), b: &(usize, f64)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn compute_sampling_distribution_f64(
    logits: &[f32],
    llguidance_bitmask: Option<&[u32]>,
    overrides: &[(usize, f32)],
    plan: &DeviceSamplingPlan,
) -> Result<Vec<(usize, f64)>, InferError> {
    let inv_t = 1.0_f64 / f64::from(plan.temperature);
    if !inv_t.is_finite() || inv_t <= 0.0 {
        return Err(InferError::InvalidRequest(
            "invalid sampling temperature inverse".to_owned(),
        ));
    }

    let mut pairs: Vec<(usize, f64)> = Vec::new();
    visit_allowed_logits(logits, llguidance_bitmask, overrides, |idx, val| {
        let scaled = f64::from(val) * inv_t;
        if scaled.is_finite() {
            pairs.push((idx, scaled));
        }
    });
    if pairs.is_empty() {
        return Err(InferError::InvalidArtifact(
            "numerical divergence: no finite allowed logit available after temperature scaling"
                .to_owned(),
        ));
    }
    pairs.sort_unstable_by(cmp_f64_desc);

    let full_max = pairs[0].1;
    let mut full_sum = 0.0_f64;
    for &(_, l) in &pairs {
        let e = (l - full_max).exp();
        if e.is_finite() {
            full_sum += e;
        }
    }
    if !full_sum.is_finite() || full_sum <= 0.0 {
        return Ok(vec![(pairs[0].0, 1.0)]);
    }

    let mut probs: Vec<(usize, f64)> = if plan.top_k > 0 && plan.top_k < pairs.len() {
        pairs.truncate(plan.top_k);
        let max_l = pairs[0].1;
        let mut p: Vec<(usize, f64)> = pairs
            .into_iter()
            .map(|(i, l)| (i, (l - max_l).exp()))
            .collect();
        renormalize_f64_pairs(&mut p);
        p
    } else {
        pairs
            .into_iter()
            .map(|(i, l)| (i, (l - full_max).exp() / full_sum))
            .collect()
    };

    if plan.min_p.is_finite() && plan.min_p > 0.0 {
        let min_p = f64::from(plan.min_p.clamp(0.0, 1.0));
        let threshold = probs[0].1 * min_p;
        let keep = probs.iter().take_while(|p| p.1 >= threshold).count().max(1);
        probs.truncate(keep);
        renormalize_f64_pairs(&mut probs);
    }

    let top_p = if plan.top_p.is_finite() {
        f64::from(plan.top_p.clamp(0.01, 1.0))
    } else {
        1.0
    };
    if top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        renormalize_f64_pairs(&mut probs);
    }

    Ok(probs)
}

fn renormalize_f64_pairs(probs: &mut [(usize, f64)]) {
    let sum: f64 = probs
        .iter()
        .map(|p| p.1)
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if sum.is_finite() && sum > 0.0 {
        for p in probs.iter_mut() {
            p.1 = if p.1.is_finite() && p.1 > 0.0 {
                p.1 / sum
            } else {
                0.0
            };
        }
    } else if let Some(first) = probs.first_mut() {
        first.1 = 1.0;
        for p in probs.iter_mut().skip(1) {
            p.1 = 0.0;
        }
    }
}

fn sample_from_sparse_f64(
    probs: &[(usize, f64)],
    total_sum: f64,
    rng_state: &mut u64,
) -> Result<u32, InferError> {
    if probs.is_empty() {
        return Err(InferError::InvalidArtifact(
            "cannot sample from empty sparse probability distribution".to_owned(),
        ));
    }
    if !total_sum.is_finite() || total_sum <= 0.0 {
        let _ = draw_unit_f64(rng_state);
        return Ok(probs[0].0 as u32);
    }
    let target = draw_unit_f64(rng_state) * total_sum;
    let mut acc = 0.0_f64;
    for &(idx, p) in probs {
        if p.is_finite() && p > 0.0 {
            acc += p;
            if acc >= target {
                return Ok(idx as u32);
            }
        }
    }
    Ok(probs.last().map_or(0, |p| p.0 as u32))
}

fn sample_from_dense_f64(
    probs: &[f64],
    total_sum: f64,
    rng_state: &mut u64,
) -> Result<u32, InferError> {
    if probs.is_empty() {
        return Err(InferError::InvalidArtifact(
            "cannot sample from empty probability distribution".to_owned(),
        ));
    }
    if !total_sum.is_finite() || total_sum <= 0.0 {
        let _ = draw_unit_f64(rng_state);
        let fallback = probs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx as u32);
        return Ok(fallback);
    }
    let target = draw_unit_f64(rng_state) * total_sum;
    let mut acc = 0.0_f64;
    let mut last_positive = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            last_positive = idx;
            acc += p;
            if acc >= target {
                return Ok(idx as u32);
            }
        }
    }
    Ok(last_positive as u32)
}

#[inline]
fn draw_unit_f64(rng_state: &mut u64) -> f64 {
    if *rng_state == 0 {
        *rng_state = 0x9E37_79B9_7F4A_7C15;
    }
    *rng_state ^= *rng_state >> 12;
    *rng_state ^= *rng_state << 25;
    *rng_state ^= *rng_state >> 27;
    let bits = (*rng_state).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (bits as f64) / ((1u64 << 53) as f64)
}

/// Captured SWA ring-buffer backup for bit-exact speculative rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct SwaRingBackup {
    pub layer_idx: usize,
    pub seq_len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// Atomic pre-speculation checkpoint across KV positions, SWA ring caches, GDN recurrent state,
/// and Qwen4 PLE ring caches.
#[derive(Debug, Clone)]
pub struct ShadowSlot {
    pub pos: usize,
    pub kv_seq_lens: Vec<usize>,
    pub swa_backups: Vec<SwaRingBackup>,
    pub gdn_states: Vec<GdnLayerState>,
    pub qwen4_ple_shadows: Vec<Qwen4PleShadow>,
    pub(super) frontier_shadow: FrontierRequestShadow,
}

impl ShadowSlot {
    /// Captures an atomic checkpoint at `pos` from live KV, GDN, PLE, and Phase 2C frontier states.
    #[must_use]
    pub(super) fn capture(
        model: &CausalLmModel,
        pos: usize,
        kv: &SequenceKvState,
        gdn_states: &[GdnLayerState],
        scratch: &DecodeScratch,
        anchor_token: u32,
    ) -> Self {
        let mut kv_seq_lens = Vec::with_capacity(kv.layers.len());
        let mut swa_backups = Vec::new();
        for (layer_idx, layer) in kv.layers.iter().enumerate() {
            kv_seq_lens.push(layer.seq_len);
            if layer.sliding_window.is_some() && layer.kv_dim > 0 {
                swa_backups.push(SwaRingBackup {
                    layer_idx,
                    seq_len: layer.seq_len,
                    k: layer.k.clone(),
                    v: layer.v.clone(),
                });
            }
        }
        let qwen4_ple_shadows = scratch
            .qwen4_ple_states
            .iter()
            .map(super::qwen4::Qwen4PleState::capture_shadow)
            .collect();
        let mtp_head = model.qwen4.as_ref().and_then(|q| q.mtp_head.as_ref());
        let frontier_shadow = model.frontier.capture_shadow(
            scratch.frontier_req_id,
            pos,
            mtp_head,
            &scratch.norm_x,
            anchor_token,
        );
        Self {
            pos,
            kv_seq_lens,
            swa_backups,
            gdn_states: gdn_states.to_vec(),
            qwen4_ple_shadows,
            frontier_shadow,
        }
    }

    /// Restores KV lengths, SWA ring buffers, GDN recurrent states, Qwen4 PLE rings, and frontier
    /// states back to `self.pos`.
    pub(super) fn restore(
        &self,
        model: &CausalLmModel,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        if kv.layers.len() != self.kv_seq_lens.len() {
            return Err(InferError::InvalidArtifact(
                "ShadowSlot KV layer count mismatch".to_owned(),
            ));
        }
        if gdn_states.len() != self.gdn_states.len() {
            return Err(InferError::InvalidArtifact(
                "ShadowSlot GDN layer count mismatch".to_owned(),
            ));
        }
        for (layer, &saved_len) in kv.layers.iter_mut().zip(self.kv_seq_lens.iter()) {
            layer.seq_len = saved_len;
        }
        for backup in &self.swa_backups {
            let layer = kv.layers.get_mut(backup.layer_idx).ok_or_else(|| {
                InferError::InvalidArtifact("ShadowSlot SWA layer index out of bounds".to_owned())
            })?;
            if layer.k.len() != backup.k.len() || layer.v.len() != backup.v.len() {
                return Err(InferError::InvalidArtifact(
                    "ShadowSlot SWA ring length mismatch".to_owned(),
                ));
            }
            layer.k.copy_from_slice(&backup.k);
            layer.v.copy_from_slice(&backup.v);
            layer.seq_len = backup.seq_len;
        }
        for (dst, src) in gdn_states.iter_mut().zip(self.gdn_states.iter()) {
            dst.copy_from_state(src)?;
        }
        if !self.qwen4_ple_shadows.is_empty() {
            if scratch.qwen4_ple_states.len() != self.qwen4_ple_shadows.len() {
                return Err(InferError::InvalidArtifact(
                    "ShadowSlot Qwen4 PLE layer count mismatch".to_owned(),
                ));
            }
            for (dst, src) in scratch
                .qwen4_ple_states
                .iter_mut()
                .zip(self.qwen4_ple_shadows.iter())
            {
                dst.rollback_shadow(src);
            }
        }
        let mtp_head = model.qwen4.as_ref().and_then(|q| q.mtp_head.as_ref());
        model.frontier.restore_shadow(
            &model.device,
            scratch.frontier_req_id,
            &self.frontier_shadow,
            mtp_head,
            &mut scratch.norm_x,
        )?;
        Ok(())
    }
}

/// Rolls back `session` to `target_pos` (`>= shadow.pos`) across KV, SWA ring, GDN, and PLE.
pub fn rollback_to_pos(
    session: &mut SpecSession<'_>,
    shadow: &ShadowSlot,
    target_pos: usize,
    replay_tokens: &[u32],
) -> Result<(), InferError> {
    rollback_to_pos_internal(
        session.model,
        shadow,
        target_pos,
        replay_tokens,
        &mut session.guard.kv,
        &mut session.guard.gdn_states,
        &mut session.guard.scratch,
    )
}

/// Rolls back `kv`, `gdn_states`, and `scratch` to `target_pos` (`>= shadow.pos`):
/// - When `target_pos == shadow.pos`: restores `shadow` directly (`0` replay).
/// - When `target_pos > shadow.pos` and no recurrent/SWA wrap exists: truncates `kv` in `O(1)`.
/// - Otherwise restores `shadow` and replays `replay_tokens` (`len == target_pos - shadow.pos`)
///   so SWA rings, GDN `conv_state`/`ssm_state`, and Qwen4 PLE rings are bit-identical.
pub(super) fn rollback_to_pos_internal(
    model: &CausalLmModel,
    shadow: &ShadowSlot,
    target_pos: usize,
    replay_tokens: &[u32],
    kv: &mut SequenceKvState,
    gdn_states: &mut [GdnLayerState],
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    if target_pos < shadow.pos {
        return Err(InferError::InvalidRequest(format!(
            "rollback target_pos {target_pos} < shadow.pos {}",
            shadow.pos
        )));
    }
    if target_pos == shadow.pos {
        return shadow.restore(model, kv, gdn_states, scratch);
    }
    let has_frontier = shadow.frontier_shadow.has_recurrent_or_sparse();
    if gdn_states.is_empty()
        && shadow.swa_backups.is_empty()
        && shadow.qwen4_ple_shadows.is_empty()
        && !has_frontier
    {
        for layer in &mut kv.layers {
            if layer.kv_dim > 0 {
                layer.seq_len = target_pos.min(layer.max_seq_len);
            }
        }
        return Ok(());
    }
    let expected_replay = target_pos - shadow.pos;
    if replay_tokens.len() != expected_replay {
        return Err(InferError::InvalidRequest(format!(
            "rollback_to_pos expected {expected_replay} replay tokens, got {}",
            replay_tokens.len()
        )));
    }
    shadow.restore(model, kv, gdn_states, scratch)?;
    for (idx, &tok) in replay_tokens.iter().enumerate() {
        let is_last = idx + 1 == replay_tokens.len();
        model.forward_token_internal(tok, shadow.pos + idx, kv, gdn_states, scratch, is_last)?;
    }
    Ok(())
}

/// Public SpecOffload session handle exposing prefill state-only, `ShadowSlot` capture/rollback,
/// and batched verification over [`CausalLmModel`] for E2E verification and testing.
pub struct SpecSession<'a> {
    model: &'a CausalLmModel,
    guard: RequestStateGuard<'a>,
}

fn ensure_cpu_layers_resident(model: &CausalLmModel) -> Result<(), InferError> {
    if model.metal_graph.is_some() && model.layers.len() < model.arch.num_hidden_layers {
        return Err(InferError::InvalidRequest(
            "SpecSession CPU layer execution requires resident layers (use MetalCausalGraph when metal_graph is active)".to_owned(),
        ));
    }
    Ok(())
}

impl<'a> SpecSession<'a> {
    #[must_use]
    pub fn kv_state(&self) -> &SequenceKvState {
        &self.guard.kv
    }

    #[must_use]
    pub fn gdn_states(&self) -> &[GdnLayerState] {
        &self.guard.gdn_states
    }

    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.guard.kv.seq_len()
    }

    #[must_use]
    pub fn last_norm_x(&self) -> &[f32] {
        &self.guard.scratch.norm_x
    }

    /// Prefills `tokens` starting at `start_pos`, skipping intermediate LM-head logits.
    pub fn prefill_state_only(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, InferError> {
        ensure_cpu_layers_resident(self.model)?;
        if tokens.is_empty() {
            return Ok(None);
        }
        let mut last_logits = compute_last_logits.then(|| vec![0.0f32; self.model.arch.vocab_size]);
        prefill_state_only_range(
            self.model,
            tokens,
            start_pos,
            &mut self.guard.kv,
            &mut self.guard.gdn_states,
            &mut self.guard.scratch,
            last_logits.as_deref_mut(),
        )?;
        Ok(last_logits)
    }

    /// Evaluates a single token at `pos` and returns full vocab logits.
    pub fn forward_token_logits(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, InferError> {
        ensure_cpu_layers_resident(self.model)?;
        let mut logits = vec![0.0f32; self.model.arch.vocab_size];
        self.model.forward_token(
            token_id,
            pos,
            &mut self.guard.kv,
            &mut self.guard.gdn_states,
            &mut self.guard.scratch,
            Some(&mut logits),
        )?;
        Ok(logits)
    }

    /// Evaluates `tokens` (`M in 1..=8`) in a batched forward pass starting at `start_pos`.
    pub fn forward_verify_batch_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>, InferError> {
        ensure_cpu_layers_resident(self.model)?;
        forward_verify_batch_logits(
            self.model,
            tokens,
            start_pos,
            &mut self.guard.kv,
            &mut self.guard.gdn_states,
            &mut self.guard.scratch,
        )
    }

    #[must_use]
    pub fn capture_shadow(&self, pos: usize) -> ShadowSlot {
        ShadowSlot::capture(
            self.model,
            pos,
            &self.guard.kv,
            &self.guard.gdn_states,
            &self.guard.scratch,
            0,
        )
    }

    pub fn rollback_to_pos(
        &mut self,
        shadow: &ShadowSlot,
        target_pos: usize,
        replay_tokens: &[u32],
    ) -> Result<(), InferError> {
        rollback_to_pos_internal(
            self.model,
            shadow,
            target_pos,
            replay_tokens,
            &mut self.guard.kv,
            &mut self.guard.gdn_states,
            &mut self.guard.scratch,
        )
    }
}

/// EAGLE-3 multi-branch draft tree proposal verified by [`verify_eagle3_tree_on_model`].
#[derive(Debug, Clone)]
pub struct Eagle3TreeProposal {
    pub mask: TreeVerifyMask,
    pub tokens: Vec<u32>,
    /// Optional per-node draft distributions `[T][V]` for stochastic tree verification.
    pub draft_probs: Option<Vec<Vec<f32>>>,
}

/// Outcome of verifying an EAGLE-3 draft tree against the target model.
#[derive(Debug, Clone)]
pub struct Eagle3TreeVerifyResult {
    pub accepted_nodes: Vec<usize>,
    pub committed_tokens: Vec<u32>,
    pub committed_pos_end: usize,
    pub rolled_back: bool,
}

/// Evaluates an EAGLE-3 multi-branch draft tree under `proposal.mask` with strict ancestor-only
/// causal visibility (zero sibling leakage), commits ONLY the winning path from root `0`, and
/// rolls back rejected branches atomically via [`ShadowSlot`].
pub fn verify_eagle3_tree_on_model(
    session: &mut SpecSession<'_>,
    prefix_len: usize,
    proposal: &Eagle3TreeProposal,
    plan: &DeviceSamplingPlan,
    base_history: &[u32],
    rng_state: &mut u64,
) -> Result<Eagle3TreeVerifyResult, InferError> {
    let model = session.model;
    let tree_len = proposal.mask.tree_len();
    if proposal.tokens.len() != tree_len || tree_len == 0 {
        return Err(InferError::InvalidRequest(
            "Eagle3TreeProposal token count must match TreeVerifyMask length".to_owned(),
        ));
    }
    if model.qwen4.is_some()
        || model.gemma4_ple.is_some()
        || model.gdn_layer_count > 0
        || model.uses_frontier_cpu_path()
    {
        return Err(InferError::InvalidRequest(
            "Eagle3Tree masked batch forward requires FullAttn/SWA causal layers".to_owned(),
        ));
    }

    let shadow = session.capture_shadow(prefix_len);
    let target_logits = forward_tree_masked_batch(
        model,
        &proposal.tokens,
        prefix_len,
        &proposal.mask,
        &mut session.guard.kv,
        &mut session.guard.scratch,
    )?;

    let committed_path_tokens: Vec<u32>;
    let accepted_nodes: Vec<usize>;
    let mut committed_tokens: Vec<u32>;

    if plan.is_greedy() {
        let mut target_argmaxes = Vec::with_capacity(tree_len);
        for (node_idx, row_logits) in target_logits.iter().enumerate() {
            let mut node_hist = base_history.to_vec();
            let mut anc = collect_ancestor_chain(&proposal.mask, node_idx);
            anc.pop(); // exclude self when computing history
            for a in anc {
                node_hist.push(proposal.tokens[a]);
            }
            let overrides = build_penalized_overrides_map(row_logits, &node_hist, plan);
            let tok = select_greedy_argmax(row_logits, None, &overrides)? as u32;
            target_argmaxes.push(tok);
        }
        let outcome = proposal
            .mask
            .verify_against_target(&proposal.tokens, &target_argmaxes)?;
        accepted_nodes = outcome.accepted_nodes;
        committed_tokens = outcome.committed_tokens;
        committed_path_tokens = accepted_nodes.iter().map(|&n| proposal.tokens[n]).collect();
    } else {
        // Stochastic multi-branch tree verification from root 0.
        let vocab_size = model.arch.vocab_size;
        let mut node_probs = Vec::with_capacity(tree_len);
        for (node_idx, row_logits) in target_logits.iter().enumerate() {
            let mut node_hist = base_history.to_vec();
            let mut anc = collect_ancestor_chain(&proposal.mask, node_idx);
            anc.pop();
            for a in anc {
                node_hist.push(proposal.tokens[a]);
            }
            let overrides = build_penalized_overrides_map(row_logits, &node_hist, plan);
            let sparse = compute_sampling_distribution_f64(row_logits, None, &overrides, plan)?;
            let mut dense = vec![0.0_f64; vocab_size];
            for (idx, p) in sparse {
                dense[idx] = p;
            }
            node_probs.push(dense);
        }

        accepted_nodes = walk_stochastic_tree(
            proposal,
            &node_probs,
            rng_state,
            &mut Vec::new(),
        )?;
        let last_accepted = *accepted_nodes.last().unwrap_or(&0);
        let p_last = &node_probs[last_accepted];
        let p_sum: f64 = p_last.iter().sum();
        let bonus = sample_from_dense_f64(p_last, p_sum, rng_state)?;
        committed_path_tokens = accepted_nodes.iter().map(|&n| proposal.tokens[n]).collect();
        // Committed outputs after root: accepted non-root tree tokens + final target token.
        committed_tokens = accepted_nodes[1..]
            .iter()
            .map(|&n| proposal.tokens[n])
            .collect();
        committed_tokens.push(bonus);
    }

    // Roll back unaccepted tree sibling branches and commit ONLY the winning ancestor path!
    let rolled_back = accepted_nodes.len() < tree_len || proposal.mask.mode() == prism_hal::HalVerifyMaskMode::TreeMask;
    shadow.restore(
        model,
        &mut session.guard.kv,
        &mut session.guard.gdn_states,
        &mut session.guard.scratch,
    )?;
    for (step, &tok) in committed_path_tokens.iter().enumerate() {
        model.forward_token_internal(
            tok,
            prefix_len + step,
            &mut session.guard.kv,
            &mut session.guard.gdn_states,
            &mut session.guard.scratch,
            false,
        )?;
    }

    Ok(Eagle3TreeVerifyResult {
        committed_pos_end: prefix_len + committed_path_tokens.len(),
        accepted_nodes,
        committed_tokens,
        rolled_back,
    })
}

fn collect_ancestor_chain(mask: &TreeVerifyMask, node: usize) -> Vec<usize> {
    let mut chain = Vec::new();
    for j in 0..=node {
        if mask.is_ancestor(node, j) {
            chain.push(j);
        }
    }
    chain
}

fn walk_stochastic_tree(
    proposal: &Eagle3TreeProposal,
    node_probs: &[Vec<f64>],
    rng_state: &mut u64,
    out_bonus: &mut Vec<u32>,
) -> Result<Vec<usize>, InferError> {
    let len = proposal.mask.tree_len();
    let mut accepted = vec![0usize];
    let mut cur = 0usize;
    loop {
        let mut p_rem = node_probs[cur].clone();
        let mut accepted_child: Option<usize> = None;
        for child in (cur + 1)..len {
            let is_direct_child = proposal.mask.is_ancestor(child, cur)
                && proposal.mask.depths()[child] == proposal.mask.depths()[cur] + 1;
            if !is_direct_child {
                continue;
            }
            let d_tok = proposal.tokens[child] as usize;
            let pd = proposal
                .draft_probs
                .as_ref()
                .and_then(|dps| dps.get(child))
                .map(|row| validate_and_normalize_probs(row))
                .transpose()?
                .map_or(1.0, |q| q[d_tok]);
            let pt = p_rem[d_tok];
            let accept_prob = if pd > 0.0 && pt > 0.0 {
                (pt / pd).min(1.0)
            } else {
                0.0
            };
            if draw_unit_f64(rng_state) < accept_prob {
                accepted_child = Some(child);
                break;
            }
            // Adjust remaining distribution after rejecting sibling `child`: norm(max(0, p_rem - p_draft)).
            if let Some(dps) = proposal.draft_probs.as_ref().and_then(|d| d.get(child)) {
                let q = validate_and_normalize_probs(dps)?;
                let mut sum = 0.0_f64;
                for (pv, qv) in p_rem.iter_mut().zip(q.iter()) {
                    *pv = (*pv - *qv).max(0.0);
                    sum += *pv;
                }
                if sum > 0.0 {
                    for pv in &mut p_rem {
                        *pv /= sum;
                    }
                }
            }
        }
        match accepted_child {
            Some(c) => {
                accepted.push(c);
                cur = c;
            }
            None => {
                let sum: f64 = p_rem.iter().sum();
                let _ = sample_from_dense_f64(&p_rem, sum, rng_state)?;
                out_bonus.clear();
                break;
            }
        }
    }
    Ok(accepted)
}

pub(super) fn forward_tree_masked_batch(
    model: &CausalLmModel,
    tokens: &[u32],
    prefix_len: usize,
    mask: &TreeVerifyMask,
    kv: &mut SequenceKvState,
    scratch: &mut DecodeScratch,
) -> Result<Vec<Vec<f32>>, InferError> {
    let tree_len = tokens.len();
    let h = model.arch.hidden_size;
    let q_heads = model.arch.num_attention_heads;
    let kv_heads = model.arch.num_key_value_heads;
    let is_geglu = is_geglu_act(&model.arch.hidden_act);
    let swiglu_limit = model.arch.swiglu_limit;
    let attn_softcap = model.arch.attn_logit_softcapping.filter(|&c| c > 0.0);
    let routing_kind = effective_moe_routing_kind(model);
    let routed_scale = model.arch.routed_scaling_factor;

    let mut x = vec![0.0f32; tree_len * h];
    let emb_scale = model.arch.embed_scale();
    let apply_scale = (emb_scale - 1.0).abs() > 1e-6;
    for (s, &tok) in tokens.iter().enumerate() {
        let tid = (tok as usize).min(model.arch.vocab_size.saturating_sub(1));
        let row = &mut x[s * h..(s + 1) * h];
        row.copy_from_slice(&model.embed_tokens[tid * h..(tid + 1) * h]);
        if apply_scale {
            for v in row {
                *v *= emb_scale;
            }
        }
    }

    let mut norm_x = vec![0.0f32; tree_len * h];
    let mut o_buf = vec![0.0f32; tree_len * h];
    let depths = mask.depths();

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        for s in 0..tree_len {
            model.device.rmsnorm_f32(
                &x[s * h..(s + 1) * h],
                &layer.input_norm,
                model.arch.rms_norm_eps,
                &mut norm_x[s * h..(s + 1) * h],
            )?;
        }

        let LayerAttention::FullAttn(attn) = &layer.attn else {
            return Err(InferError::InvalidRequest(
                "forward_tree_masked_batch requires FullAttn layers".to_owned(),
            ));
        };
        let head_dim = attn.head_dim;
        let l_kv_heads = attn.num_kv_heads;
        let heads_per_kv = (q_heads / l_kv_heads.max(1)).max(1);
        let q_dim = q_heads * head_dim;
        let kv_dim = l_kv_heads * head_dim;
        let scale = if model.arch.is_gemma4 {
            1.0
        } else {
            1.0 / (head_dim as f32).sqrt()
        };

        let mut q = vec![0.0f32; tree_len * q_dim];
        let mut attn_gate = vec![0.0f32; tree_len * q_dim];
        if attn.attn_output_gate {
            let q_out = q_dim * 2;
            let mut q_raw = vec![0.0f32; tree_len * q_out];
            attn.q_proj.forward_batch_with_crossover(
                &model.device,
                tree_len,
                model.gemm_crossover,
                &norm_x,
                &mut q_raw,
            )?;
            for s in 0..tree_len {
                split_q_and_gate(
                    &q_raw[s * q_out..(s + 1) * q_out],
                    q_heads,
                    head_dim,
                    &mut q[s * q_dim..(s + 1) * q_dim],
                    &mut attn_gate[s * q_dim..(s + 1) * q_dim],
                );
            }
        } else {
            attn.q_proj.forward_batch_with_crossover(
                &model.device,
                tree_len,
                model.gemm_crossover,
                &norm_x,
                &mut q,
            )?;
        }

        let mut tree_k = vec![0.0f32; tree_len * kv_dim];
        let mut tree_v = vec![0.0f32; tree_len * kv_dim];
        if attn.kv_source_layer.is_none() {
            let k_proj = attn.k_proj.as_ref().ok_or_else(|| {
                InferError::InvalidArtifact(format!("layer {layer_idx} missing k_proj"))
            })?;
            k_proj.forward_batch_with_crossover(
                &model.device,
                tree_len,
                model.gemm_crossover,
                &norm_x,
                &mut tree_k,
            )?;
            if let Some(vp) = &attn.v_proj {
                vp.forward_batch_with_crossover(
                    &model.device,
                    tree_len,
                    model.gemm_crossover,
                    &norm_x,
                    &mut tree_v,
                )?;
            } else {
                tree_v.copy_from_slice(&tree_k);
            }
        }

        let mut head_tmp = vec![0.0f32; head_dim];
        let rope_spec = RopeLayerSpec {
            head_dim,
            rotary_dim: attn.rotary_dim,
            theta: attn.rope_theta,
            scale: attn.rope_scale,
            is_sliding: attn.is_sliding,
        };
        let use_irope_scale = model.arch.attn_temperature_tuning
            && (attn.is_nope || model.arch.no_rope_layers.is_empty());
        for s in 0..tree_len {
            let pos = prefix_len + depths[s];
            let q_row = &mut q[s * q_dim..(s + 1) * q_dim];
            if let Some(qn) = &attn.q_norm {
                super::decode::apply_qk_norm_inplace(
                    &model.device,
                    q_row,
                    qn,
                    q_heads,
                    head_dim,
                    model.arch.rms_norm_eps,
                    &mut head_tmp,
                )?;
            }
            apply_layer_rope_if_enabled(
                &model.device,
                &model.arch,
                q_heads,
                pos,
                rope_spec,
                attn.is_nope,
                q_row,
            )?;
            if use_irope_scale {
                let temp_scale = compute_irope_temperature_scale(
                    pos,
                    model.arch.attn_scale_floor,
                    model.arch.attn_scale,
                );
                if (temp_scale - 1.0).abs() > 1e-6 {
                    for qv in q_row.iter_mut() {
                        *qv *= temp_scale;
                    }
                }
            }
            if attn.kv_source_layer.is_none() {
                let k_row = &mut tree_k[s * kv_dim..(s + 1) * kv_dim];
                if let Some(kn) = &attn.k_norm {
                    super::decode::apply_qk_norm_inplace(
                        &model.device,
                        k_row,
                        kn,
                        l_kv_heads,
                        head_dim,
                        model.arch.rms_norm_eps,
                        &mut head_tmp,
                    )?;
                }
                if model.arch.is_gemma4 {
                    let v_row = &mut tree_v[s * kv_dim..(s + 1) * kv_dim];
                    for head in 0..l_kv_heads {
                        let off = head * head_dim;
                        rmsnorm_weightless_slice(
                            &mut v_row[off..off + head_dim],
                            model.arch.rms_norm_eps,
                        );
                    }
                }
                apply_layer_rope_if_enabled(
                    &model.device,
                    &model.arch,
                    l_kv_heads,
                    pos,
                    rope_spec,
                    attn.is_nope,
                    k_row,
                )?;
            }
        }

        let kv_layer_idx = attn.kv_source_layer.unwrap_or(layer_idx);
        let prefix_kv = &kv.layers[kv_layer_idx];
        let mut attn_out = vec![0.0f32; tree_len * q_dim];
        let swa_window = attn.sliding_window;
        for s in 0..tree_len {
            let valid_prefix = prefix_len.min(prefix_kv.seq_len);
            let start_t = swa_window.map_or(0, |w| (prefix_len + depths[s] + 1).saturating_sub(w));
            let prefix_start = start_t.min(valid_prefix);
            let ancestors: Vec<usize> = (0..tree_len)
                .filter(|&j| mask.is_ancestor(s, j) && (prefix_len + depths[j]) >= start_t)
                .collect();
            let total_keys = (valid_prefix - prefix_start) + ancestors.len();
            let q_row = &q[s * q_dim..(s + 1) * q_dim];
            let out_row = &mut attn_out[s * q_dim..(s + 1) * q_dim];
            let mut scores = vec![0.0f32; total_keys];
            for head in 0..q_heads {
                let kv_h = head / heads_per_kv;
                let k_off = kv_h * head_dim;
                let q_slice = &q_row[head * head_dim..(head + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                let mut k_idx = 0usize;
                for t in prefix_start..valid_prefix {
                    let k_slice = &prefix_kv.key_at(t)[k_off..k_off + head_dim];
                    let dot = dot_f32(q_slice, k_slice);
                    let mut val = dot * scale;
                    if let Some(cap) = attn_softcap {
                        val = cap * (val / cap).tanh();
                    }
                    scores[k_idx] = val;
                    if val > max_s {
                        max_s = val;
                    }
                    k_idx += 1;
                }
                for &anc in &ancestors {
                    let k_slice = &tree_k[anc * kv_dim + k_off..anc * kv_dim + k_off + head_dim];
                    let dot = dot_f32(q_slice, k_slice);
                    let mut val = dot * scale;
                    if let Some(cap) = attn_softcap {
                        val = cap * (val / cap).tanh();
                    }
                    scores[k_idx] = val;
                    if val > max_s {
                        max_s = val;
                    }
                    k_idx += 1;
                }
                if let Some(sinks) = attn.attn_sinks.as_deref().filter(|s| !s.is_empty()) {
                    let sink_logit = sinks.get(head).copied().unwrap_or(sinks[0]);
                    attn_softmax_with_sink(&mut scores, sink_logit);
                } else {
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for sc in &mut scores {
                        *sc *= inv_sum;
                    }
                }
                let out_slice = &mut out_row[head * head_dim..(head + 1) * head_dim];
                k_idx = 0;
                for t in prefix_start..valid_prefix {
                    let p = scores[k_idx];
                    let v_slice = &prefix_kv.val_at(t)[k_off..k_off + head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += p * v_slice[d];
                    }
                    k_idx += 1;
                }
                for &anc in &ancestors {
                    let p = scores[k_idx];
                    let v_slice = &tree_v[anc * kv_dim + k_off..anc * kv_dim + k_off + head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += p * v_slice[d];
                    }
                    k_idx += 1;
                }
            }
        }
        let _ = kv_heads;

        if attn.attn_output_gate {
            for (o, &g) in attn_out.iter_mut().zip(attn_gate.iter()) {
                *o *= safe_sigmoid(g);
            }
        }
        attn.o_proj.forward_batch_with_crossover(
            &model.device,
            tree_len,
            model.gemm_crossover,
            &attn_out,
            &mut o_buf,
        )?;
        apply_post_norm_residual(
            device_and_norm(&model.device, tree_len, h, model.arch.rms_norm_eps, layer.attn_post_norm.as_deref()),
            &o_buf,
            &mut norm_x,
            &mut x,
        )?;

        for s in 0..tree_len {
            model.device.rmsnorm_f32(
                &x[s * h..(s + 1) * h],
                &layer.post_attn_norm,
                model.arch.rms_norm_eps,
                &mut norm_x[s * h..(s + 1) * h],
            )?;
        }
        let mut mlp_out = vec![0.0f32; tree_len * h];
        forward_mlp_batch(
            model,
            &layer.mlp,
            MlpBatchCtx {
                layer_idx,
                seq: tree_len,
                x: &x,
                norm_x: &norm_x,
                cfg: MlpBatchCfg {
                    is_geglu,
                    swiglu_limit,
                    is_gpt_oss: model.arch.is_gpt_oss,
                    routing_kind,
                    routed_scale,
                    hot_filter: None,
                },
            },
            scratch,
            &mut mlp_out,
            None,
            None,
        )?;
        apply_post_norm_residual(
            device_and_norm(&model.device, tree_len, h, model.arch.rms_norm_eps, layer.mlp_post_norm.as_deref()),
            &mlp_out,
            &mut norm_x,
            &mut x,
        )?;
        if (layer.layer_scalar - 1.0).abs() > 1e-6 {
            for v in &mut x {
                *v *= layer.layer_scalar;
            }
        }
    }

    for s in 0..tree_len {
        model.device.rmsnorm_f32(
            &x[s * h..(s + 1) * h],
            &model.final_norm,
            model.arch.rms_norm_eps,
            &mut norm_x[s * h..(s + 1) * h],
        )?;
    }
    project_vocab_logits_batch(model, tree_len, &norm_x)
}

/// Prefills `tokens` starting at `start_pos`, skipping intermediate LM-head logits.
pub(super) fn prefill_state_only_range(
    model: &CausalLmModel,
    tokens: &[u32],
    start_pos: usize,
    kv: &mut SequenceKvState,
    gdn_states: &mut [GdnLayerState],
    scratch: &mut DecodeScratch,
    last_logits_out: Option<&mut [f32]>,
) -> Result<(), InferError> {
    if tokens.is_empty() {
        return Ok(());
    }
    if model.can_use_batch_prefill(tokens.len(), false, start_pos + tokens.len()) {
        let mut ctrl = crate::scheduler::ChunkedPrefillController::new(
            model.resolve_chunked_prefill_config(),
        )?;
        let mut offset = 0usize;
        let mut last_opt = last_logits_out;
        while offset < tokens.len() {
            let pending = tokens.len() - offset;
            let step = ctrl.plan_chunk(0, pending).chunk_tokens.max(1).min(pending);
            let end = offset + step;
            let is_last = end == tokens.len();
            model.forward_prefill_batch(
                &model.device,
                &tokens[offset..end],
                start_pos + offset,
                kv,
                scratch.frontier_req_id,
                if is_last { last_opt.take() } else { None },
            )?;
            offset = end;
        }
        return Ok(());
    }
    let mut last_opt = last_logits_out;
    for (idx, &tok) in tokens.iter().enumerate() {
        let is_last = idx + 1 == tokens.len();
        model.forward_token_internal(tok, start_pos + idx, kv, gdn_states, scratch, is_last)?;
        if is_last && let Some(out) = last_opt.take() {
            model.project_vocab_logits(&scratch.norm_x, out)?;
        }
    }
    Ok(())
}

/// Runs batched forward over `tokens` (`M = 1..=8`) starting at `start_pos` and returns `[M][vocab]`
/// logits matching 1-token sequential decode within `<= 1e-3`.
pub(super) fn forward_verify_batch_logits(
    model: &CausalLmModel,
    tokens: &[u32],
    start_pos: usize,
    kv: &mut SequenceKvState,
    gdn_states: &mut [GdnLayerState],
    scratch: &mut DecodeScratch,
) -> Result<Vec<Vec<f32>>, InferError> {
    forward_verify_batch_logits_with_savings(model, tokens, start_pos, kv, gdn_states, scratch)
        .map(|(rows, _)| rows)
}

pub(super) fn forward_verify_batch_logits_with_savings(
    model: &CausalLmModel,
    tokens: &[u32],
    start_pos: usize,
    kv: &mut SequenceKvState,
    gdn_states: &mut [GdnLayerState],
    scratch: &mut DecodeScratch,
) -> Result<(Vec<Vec<f32>>, u64), InferError> {
    let seq = tokens.len();
    if seq == 0 || seq > MAX_VERIFY_BATCH {
        return Err(InferError::InvalidRequest(format!(
            "forward_verify_batch_logits requires 1..={MAX_VERIFY_BATCH} tokens, got {seq}"
        )));
    }
    if seq == 1 {
        let mut row = vec![0.0f32; model.arch.vocab_size];
        model.forward_token(tokens[0], start_pos, kv, gdn_states, scratch, Some(&mut row))?;
        return Ok((vec![row], 0));
    }
    if model.qwen4.is_some() || model.uses_frontier_cpu_path() {
        let h = model.arch.hidden_size;
        let mut norm_all = vec![0.0f32; seq * h];
        for (s, &tok) in tokens.iter().enumerate() {
            model.forward_token_internal(tok, start_pos + s, kv, gdn_states, scratch, true)?;
            norm_all[s * h..(s + 1) * h].copy_from_slice(&scratch.norm_x[..h]);
        }
        return Ok((project_vocab_logits_batch(model, seq, &norm_all)?, 0));
    }

    let device = &model.device;
    let h = model.arch.hidden_size;
    let is_geglu = is_geglu_act(&model.arch.hidden_act);
    let swiglu_limit = model.arch.swiglu_limit;
    let attn_softcap = model.arch.attn_logit_softcapping.filter(|&c| c > 0.0);
    let routing_kind = effective_moe_routing_kind(model);
    let routed_scale = model.arch.routed_scaling_factor;

    let mut x = vec![0.0f32; seq * h];
    let emb_scale = model.arch.embed_scale();
    let apply_emb_scale = (emb_scale - 1.0).abs() > 1e-6;
    for (s, &tok) in tokens.iter().enumerate() {
        let tid = (tok as usize).min(model.arch.vocab_size.saturating_sub(1));
        let dst = &mut x[s * h..(s + 1) * h];
        dst.copy_from_slice(&model.embed_tokens[tid * h..(tid + 1) * h]);
        if apply_emb_scale {
            for v in dst {
                *v *= emb_scale;
            }
        }
    }

    let mut ple_ctx_all = Vec::new();
    if let Some(ple) = &model.gemma4_ple {
        let ple_dim = ple.ple_dim;
        let layer_ple_stride = model.layers.len() * ple_dim;
        let mut ple_tok_all = vec![0.0f32; seq * layer_ple_stride];
        let tok_scale = (ple_dim as f32).sqrt();
        for (s, &tok) in tokens.iter().enumerate() {
            let ple_tid = (tok as usize).min(ple.embed_tokens_per_layer.rows().saturating_sub(1));
            let row = &mut ple_tok_all[s * layer_ple_stride..(s + 1) * layer_ple_stride];
            ple.embed_tokens_per_layer.read_row_into(ple_tid, row)?;
            for v in row {
                *v *= tok_scale;
            }
        }
        ple_ctx_all.resize(seq * layer_ple_stride, 0.0);
        ple.per_layer_model_projection.forward_batch_with_crossover(
            device,
            seq,
            model.gemm_crossover,
            &x,
            &mut ple_ctx_all,
        )?;
        let proj_scale = 1.0 / (h as f32).sqrt();
        let comb_scale = std::f32::consts::FRAC_1_SQRT_2;
        let mut norm_tmp = vec![0.0f32; ple_dim];
        for s in 0..seq {
            let ctx_row = &mut ple_ctx_all[s * layer_ple_stride..(s + 1) * layer_ple_stride];
            let tok_row = &ple_tok_all[s * layer_ple_stride..(s + 1) * layer_ple_stride];
            for l in 0..model.layers.len() {
                let ls = l * ple_dim;
                let le = ls + ple_dim;
                for v in &mut ctx_row[ls..le] {
                    *v *= proj_scale;
                }
                device.rmsnorm_f32(
                    &ctx_row[ls..le],
                    &ple.per_layer_projection_norm,
                    model.arch.rms_norm_eps,
                    &mut norm_tmp,
                )?;
                for (d, &nv) in norm_tmp.iter().enumerate() {
                    ctx_row[ls + d] = (nv + tok_row[ls + d]) * comb_scale;
                }
            }
        }
    }

    let mut norm_x = vec![0.0f32; seq * h];
    let mut o_buf = vec![0.0f32; seq * h];
    let mut mlp_out = vec![0.0f32; seq * h];
    let mut cold_bytes_saved = 0u64;

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        for s in 0..seq {
            device.rmsnorm_f32(
                &x[s * h..(s + 1) * h],
                &layer.input_norm,
                model.arch.rms_norm_eps,
                &mut norm_x[s * h..(s + 1) * h],
            )?;
        }

        match &layer.attn {
            LayerAttention::FullAttn(attn) => {
                forward_full_attn_batch(
                    model,
                    attn,
                    AttnBatchArgs {
                        layer_idx,
                        start_pos,
                        seq,
                        attn_softcap,
                    },
                    &norm_x,
                    kv,
                    &mut o_buf,
                )?;
                apply_post_norm_residual(
                    device_and_norm(
                        device,
                        seq,
                        h,
                        model.arch.rms_norm_eps,
                        layer.attn_post_norm.as_deref(),
                    ),
                    &o_buf,
                    &mut norm_x,
                    &mut x,
                )?;
            }
            LayerAttention::LinearGdn(gdn) => {
                let gdn_state = gdn_states.get_mut(gdn.slot).ok_or_else(|| {
                    InferError::InvalidRequest("GDN layer state slot out of bounds".to_owned())
                })?;
                forward_gdn_batch(
                    device,
                    gdn,
                    GdnBatchArgs {
                        seq,
                        gemm_crossover: model.gemm_crossover,
                        rms_norm_eps: model.arch.rms_norm_eps,
                        output_gate_sigmoid: model.arch.gdn_output_gate_sigmoid,
                        v_heads_tiled: model.arch.gdn_v_heads_tiled,
                    },
                    &norm_x,
                    gdn_state,
                    scratch,
                    &mut o_buf,
                )?;
                for i in 0..seq * h {
                    x[i] += o_buf[i];
                }
            }
            LayerAttention::Mla(mla) => {
                model.frontier.forward_mla_prefill(
                    device,
                    mla,
                    FrontierPrefillInput {
                        req_id: scratch.frontier_req_id,
                        layer_idx,
                        norm_x_seq: &norm_x,
                        seq_len: seq,
                    },
                    &mut o_buf,
                )?;
                apply_post_norm_residual(
                    device_and_norm(
                        device,
                        seq,
                        h,
                        model.arch.rms_norm_eps,
                        layer.attn_post_norm.as_deref(),
                    ),
                    &o_buf,
                    &mut norm_x,
                    &mut x,
                )?;
            }
            LayerAttention::Mamba2(mamba) => {
                model.frontier.forward_mamba2_prefill(
                    device,
                    mamba,
                    FrontierPrefillInput {
                        req_id: scratch.frontier_req_id,
                        layer_idx,
                        norm_x_seq: &norm_x,
                        seq_len: seq,
                    },
                    &mut o_buf,
                )?;
                for i in 0..seq * h {
                    x[i] += o_buf[i];
                }
            }
        }

        if !layer.skip_mlp {
            for s in 0..seq {
                device.rmsnorm_f32(
                    &x[s * h..(s + 1) * h],
                    &layer.post_attn_norm,
                    model.arch.rms_norm_eps,
                    &mut norm_x[s * h..(s + 1) * h],
                )?;
            }

            forward_mlp_batch(
                model,
                &layer.mlp,
                MlpBatchCtx {
                    layer_idx,
                    seq,
                    x: &x,
                    norm_x: &norm_x,
                    cfg: MlpBatchCfg {
                        is_geglu,
                        swiglu_limit,
                        is_gpt_oss: model.arch.is_gpt_oss,
                        routing_kind,
                        routed_scale,
                        hot_filter: None,
                    },
                },
                scratch,
                &mut mlp_out,
                None,
                Some(&mut cold_bytes_saved),
            )?;
            apply_post_norm_residual(
                device_and_norm(
                    device,
                    seq,
                    h,
                    model.arch.rms_norm_eps,
                    layer.mlp_post_norm.as_deref(),
                ),
                &mlp_out,
                &mut norm_x,
                &mut x,
            )?;
        }

        if let (Some(lple), Some(ple_model)) = (&layer.gemma4_ple, &model.gemma4_ple) {
            let ple_dim = ple_model.ple_dim;
            let layer_ple_stride = model.layers.len() * ple_dim;
            let mut ple_gate = vec![0.0f32; seq * ple_dim];
            lple.per_layer_input_gate.forward_batch_with_crossover(
                device,
                seq,
                model.gemm_crossover,
                &x,
                &mut ple_gate,
            )?;
            for s in 0..seq {
                let ctx_s = &ple_ctx_all[s * layer_ple_stride + layer_idx * ple_dim..];
                let gate_s = &mut ple_gate[s * ple_dim..(s + 1) * ple_dim];
                for d in 0..ple_dim {
                    let g = gate_s[d];
                    let act = if is_geglu {
                        let inner = 0.797_884_6_f32 * (g + 0.044715_f32 * g * g * g);
                        0.5 * g * (1.0 + inner.tanh())
                    } else {
                        g * safe_sigmoid(g)
                    };
                    gate_s[d] = act * ctx_s[d];
                }
            }
            lple.per_layer_projection.forward_batch_with_crossover(
                device,
                seq,
                model.gemm_crossover,
                &ple_gate,
                &mut mlp_out,
            )?;
            for s in 0..seq {
                device.rmsnorm_f32(
                    &mlp_out[s * h..(s + 1) * h],
                    &lple.post_per_layer_input_norm,
                    model.arch.rms_norm_eps,
                    &mut norm_x[s * h..(s + 1) * h],
                )?;
            }
            for i in 0..seq * h {
                x[i] += norm_x[i];
            }
        }

        if (layer.layer_scalar - 1.0).abs() > 1e-6 {
            for v in &mut x {
                *v *= layer.layer_scalar;
            }
        }
    }

    for s in 0..seq {
        device.rmsnorm_f32(
            &x[s * h..(s + 1) * h],
            &model.final_norm,
            model.arch.rms_norm_eps,
            &mut norm_x[s * h..(s + 1) * h],
        )?;
    }
    scratch.norm_x[..h].copy_from_slice(&norm_x[(seq - 1) * h..seq * h]);
    Ok((project_vocab_logits_batch(model, seq, &norm_x)?, cold_bytes_saved))
}

#[derive(Clone, Copy)]
pub(super) struct AttnBatchArgs {
    pub(super) layer_idx: usize,
    pub(super) start_pos: usize,
    pub(super) seq: usize,
    pub(super) attn_softcap: Option<f32>,
}

pub(super) fn forward_full_attn_batch(
    model: &CausalLmModel,
    attn: &FullAttnLayer,
    args: AttnBatchArgs,
    norm_x: &[f32],
    kv: &mut SequenceKvState,
    o_buf: &mut [f32],
) -> Result<(), InferError> {
    let AttnBatchArgs {
        layer_idx,
        start_pos,
        seq,
        attn_softcap,
    } = args;
    let device = &model.device;
    let q_heads = model.arch.num_attention_heads;
    let l_kv_heads = attn.num_kv_heads;
    let heads_per_kv = (q_heads / l_kv_heads.max(1)).max(1);
    let head_dim = attn.head_dim;
    let q_dim = q_heads * head_dim;
    let kv_dim = l_kv_heads * head_dim;
    let scale = if model.arch.is_gemma4 {
        1.0
    } else {
        1.0 / (head_dim as f32).sqrt()
    };

    let mut q = vec![0.0f32; seq * q_dim];
    let mut attn_gate = vec![0.0f32; seq * q_dim];
    if attn.attn_output_gate {
        let q_out = q_dim * 2;
        let mut q_raw = vec![0.0f32; seq * q_out];
        attn.q_proj.forward_batch_with_crossover(
            device,
            seq,
            model.gemm_crossover,
            norm_x,
            &mut q_raw,
        )?;
        for s in 0..seq {
            split_q_and_gate(
                &q_raw[s * q_out..(s + 1) * q_out],
                q_heads,
                head_dim,
                &mut q[s * q_dim..(s + 1) * q_dim],
                &mut attn_gate[s * q_dim..(s + 1) * q_dim],
            );
        }
    } else {
        attn.q_proj.forward_batch_with_crossover(
            device,
            seq,
            model.gemm_crossover,
            norm_x,
            &mut q,
        )?;
    }

    let mut k = vec![0.0f32; seq * kv_dim];
    let mut v = vec![0.0f32; seq * kv_dim];
    if attn.kv_source_layer.is_none() {
        let k_proj = attn.k_proj.as_ref().ok_or_else(|| {
            InferError::InvalidArtifact(format!("layer {layer_idx} missing k_proj"))
        })?;
        k_proj.forward_batch_with_crossover(device, seq, model.gemm_crossover, norm_x, &mut k)?;
        if let Some(vp) = &attn.v_proj {
            vp.forward_batch_with_crossover(device, seq, model.gemm_crossover, norm_x, &mut v)?;
        } else {
            v.copy_from_slice(&k);
        }
    }

    let mut head_tmp = vec![0.0f32; head_dim];
    let rope_spec = RopeLayerSpec {
        head_dim,
        rotary_dim: attn.rotary_dim,
        theta: attn.rope_theta,
        scale: attn.rope_scale,
        is_sliding: attn.is_sliding,
    };
    let kv_layer_idx = attn.kv_source_layer.unwrap_or(layer_idx);
    let mut attn_out = vec![0.0f32; seq * q_dim];

    let use_irope_scale = model.arch.attn_temperature_tuning
        && (attn.is_nope || model.arch.no_rope_layers.is_empty());

    // Append row-by-row and compute row `s` attention before subsequent rows overwrite SWA ring slots.
    for s in 0..seq {
        let pos = start_pos + s;
        let q_row = &mut q[s * q_dim..(s + 1) * q_dim];
        if let Some(qn) = &attn.q_norm {
            super::decode::apply_qk_norm_inplace(
                device,
                q_row,
                qn,
                q_heads,
                head_dim,
                model.arch.rms_norm_eps,
                &mut head_tmp,
            )?;
        }
        apply_layer_rope_if_enabled(
            device,
            &model.arch,
            q_heads,
            pos,
            rope_spec,
            attn.is_nope,
            q_row,
        )?;
        if use_irope_scale {
            let temp_scale = compute_irope_temperature_scale(
                pos,
                model.arch.attn_scale_floor,
                model.arch.attn_scale,
            );
            if (temp_scale - 1.0).abs() > 1e-6 {
                for qv in q_row.iter_mut() {
                    *qv *= temp_scale;
                }
            }
        }

        if attn.kv_source_layer.is_none() {
            let k_row = &mut k[s * kv_dim..(s + 1) * kv_dim];
            let v_row = &mut v[s * kv_dim..(s + 1) * kv_dim];
            if let Some(kn) = &attn.k_norm {
                super::decode::apply_qk_norm_inplace(
                    device,
                    k_row,
                    kn,
                    l_kv_heads,
                    head_dim,
                    model.arch.rms_norm_eps,
                    &mut head_tmp,
                )?;
            }
            if model.arch.is_gemma4 {
                for head in 0..l_kv_heads {
                    let off = head * head_dim;
                    rmsnorm_weightless_slice(&mut v_row[off..off + head_dim], model.arch.rms_norm_eps);
                }
            }
            apply_layer_rope_if_enabled(
                device,
                &model.arch,
                l_kv_heads,
                pos,
                rope_spec,
                attn.is_nope,
                k_row,
            )?;
            kv.layers[layer_idx].append(k_row, v_row)?;
        }

        let layer_kv = &kv.layers[kv_layer_idx];
        let valid_len = (pos + 1).min(layer_kv.seq_len);
        let start_t = layer_kv
            .sliding_window
            .map_or(0, |w| valid_len.saturating_sub(w));
        let win_len = valid_len.saturating_sub(start_t);
        let out_row = &mut attn_out[s * q_dim..(s + 1) * q_dim];
        out_row
            .par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(head, out_slice)| {
                out_slice.fill(0.0);
                let kv_h = head / heads_per_kv;
                let k_off = kv_h * head_dim;
                let q_slice = &q_row[head * head_dim..(head + 1) * head_dim];
                let mut scores = vec![0.0f32; win_len];
                let mut max_s = f32::NEG_INFINITY;
                for (idx_t, t) in (start_t..valid_len).enumerate() {
                    let k_slice = &layer_kv.key_at(t)[k_off..k_off + head_dim];
                    let mut val = dot_f32(q_slice, k_slice) * scale;
                    if let Some(cap) = attn_softcap {
                        val = cap * (val / cap).tanh();
                    }
                    scores[idx_t] = val;
                    if val > max_s {
                        max_s = val;
                    }
                }
                if let Some(sinks) = attn.attn_sinks.as_deref().filter(|s| !s.is_empty()) {
                    let sink_logit = sinks.get(head).copied().unwrap_or(sinks[0]);
                    attn_softmax_with_sink(&mut scores, sink_logit);
                } else {
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for sc in &mut scores {
                        *sc *= inv_sum;
                    }
                }
                for (idx_t, t) in (start_t..valid_len).enumerate() {
                    let p = scores[idx_t];
                    let v_slice = &layer_kv.val_at(t)[k_off..k_off + head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += p * v_slice[d];
                    }
                }
            });
    }

    if attn.attn_output_gate {
        for (o, &g) in attn_out.iter_mut().zip(attn_gate.iter()) {
            *o *= safe_sigmoid(g);
        }
    }
    attn.o_proj
        .forward_batch_with_crossover(device, seq, model.gemm_crossover, &attn_out, o_buf)
}

#[derive(Clone, Copy)]
pub(super) struct GdnBatchArgs {
    pub(super) seq: usize,
    pub(super) gemm_crossover: usize,
    pub(super) rms_norm_eps: f32,
    pub(super) output_gate_sigmoid: bool,
    pub(super) v_heads_tiled: bool,
}

pub(super) fn forward_gdn_batch(
    device: &HalDevice,
    gdn: &super::types::GdnLayer,
    args: GdnBatchArgs,
    norm_x: &[f32],
    state: &mut GdnLayerState,
    scratch: &mut DecodeScratch,
    o_buf: &mut [f32],
) -> Result<(), InferError> {
    let GdnBatchArgs {
        seq,
        gemm_crossover,
        rms_norm_eps,
        output_gate_sigmoid,
        v_heads_tiled,
    } = args;
    let d = gdn.dims;
    let key_dim = d.key_dim();
    let val_dim = d.val_dim();
    let conv_dim = d.conv_dim();
    let ck = d.conv_kernel;
    let state_len = ck.saturating_sub(1);

    let mut qkv_all = vec![0.0f32; seq * conv_dim];
    let mut z_all = vec![0.0f32; seq * val_dim];
    let mut a_all = vec![0.0f32; seq * d.num_v_heads];
    let mut b_all = vec![0.0f32; seq * d.num_v_heads];

    gdn.in_proj_qkv
        .forward_batch_with_crossover(device, seq, gemm_crossover, norm_x, &mut qkv_all)?;
    gdn.in_proj_z
        .forward_batch_with_crossover(device, seq, gemm_crossover, norm_x, &mut z_all)?;
    gdn.in_proj_a
        .forward_batch_with_crossover(device, seq, gemm_crossover, norm_x, &mut a_all)?;
    gdn.in_proj_b
        .forward_batch_with_crossover(device, seq, gemm_crossover, norm_x, &mut b_all)?;

    let kh_cnt = d.num_k_heads;
    let kd = d.k_head_dim;
    let vh_cnt = d.num_v_heads;
    let vd = d.v_head_dim;
    let heads_per_k = (vh_cnt / kh_cnt.max(1)).max(1);
    let mut gdn_out_all = vec![0.0f32; seq * val_dim];

    for s in 0..seq {
        let qkv = &mut qkv_all[s * conv_dim..(s + 1) * conv_dim];
        let z_row = &z_all[s * val_dim..(s + 1) * val_dim];
        let a_row = &a_all[s * vh_cnt..(s + 1) * vh_cnt];
        let b_row = &b_all[s * vh_cnt..(s + 1) * vh_cnt];
        let gdn_out_row = &mut gdn_out_all[s * val_dim..(s + 1) * val_dim];

        for (c, qkv_val) in qkv.iter_mut().enumerate().take(conv_dim) {
            let x_new = *qkv_val;
            let w = &gdn.conv1d_weight[c * ck..(c + 1) * ck];
            let sum = if ck == 0 {
                x_new
            } else if state_len == 0 {
                x_new * w[0]
            } else {
                let st = &mut state.conv_state[c * state_len..(c + 1) * state_len];
                let mut acc = x_new * w[state_len];
                for t in 0..state_len {
                    acc += st[t] * w[t];
                }
                for t in 0..state_len - 1 {
                    st[t] = st[t + 1];
                }
                st[state_len - 1] = x_new;
                acc
            };
            *qkv_val = safe_silu(sum);
        }

        let q_norm = &mut scratch.gdn_q_norm[..kd];
        let k_norm = &mut scratch.gdn_k_norm[..kd];
        for vh in 0..vh_cnt {
            let kh = if v_heads_tiled {
                vh % kh_cnt.max(1)
            } else {
                vh / heads_per_k
            };
            let q_sl = &qkv[kh * kd..(kh + 1) * kd];
            let k_sl = &qkv[key_dim + kh * kd..key_dim + (kh + 1) * kd];
            let v_sl = &qkv[2 * key_dim + vh * vd..2 * key_dim + (vh + 1) * vd];

            let sq: f32 = q_sl.iter().map(|v| v * v).sum();
            let sk: f32 = k_sl.iter().map(|v| v * v).sum();
            let q_scale = 1.0 / (sq + 1e-6).sqrt() / (kd as f32).sqrt();
            let k_scale = 1.0 / (sk + 1e-6).sqrt();
            for k_idx in 0..kd {
                q_norm[k_idx] = q_sl[k_idx] * q_scale;
                k_norm[k_idx] = k_sl[k_idx] * k_scale;
            }

            let x_sp = a_row[vh] + gdn.dt_bias[vh];
            let sp = if x_sp > 20.0 {
                x_sp
            } else {
                (1.0 + x_sp.exp()).ln()
            };
            let g = -gdn.a_log[vh].exp() * sp;
            let decay = g.exp();
            let beta = safe_sigmoid(b_row[vh]);

            let s_mat = &mut state.ssm_state[vh * kd * vd..(vh + 1) * kd * vd];
            for (v, &v_val) in v_sl.iter().enumerate().take(vd) {
                let mut kv_mem = 0.0f32;
                for (k, &kn) in k_norm.iter().enumerate().take(kd) {
                    let idx = k * vd + v;
                    s_mat[idx] *= decay;
                    kv_mem += s_mat[idx] * kn;
                }
                let delta = (v_val - kv_mem) * beta;
                let mut ov = 0.0f32;
                for (k, (&kn, &qn)) in k_norm.iter().zip(q_norm.iter()).enumerate().take(kd) {
                    let idx = k * vd + v;
                    s_mat[idx] += kn * delta;
                    ov += s_mat[idx] * qn;
                }
                gdn_out_row[vh * vd + v] = ov;
            }

            let out_h = &mut gdn_out_row[vh * vd..(vh + 1) * vd];
            let norm_tmp = &mut scratch.gdn_norm_tmp[..vd];
            device.rmsnorm_f32(out_h, &gdn.norm_weight, rms_norm_eps, norm_tmp)?;
            let zh = &z_row[vh * vd..(vh + 1) * vd];
            for idx in 0..vd {
                let gate = if output_gate_sigmoid {
                    safe_sigmoid(zh[idx])
                } else {
                    safe_silu(zh[idx])
                };
                out_h[idx] = norm_tmp[idx] * gate;
            }
        }
    }

    gdn.out_proj
        .forward_batch_with_crossover(device, seq, gemm_crossover, &gdn_out_all, o_buf)
}

#[derive(Clone, Copy)]
pub(super) enum HotExpertFilter<'a> {
    Cap(usize),
    Pool(&'a TieredExpertPool),
}

impl HotExpertFilter<'_> {
    fn is_hot(&self, layer_idx: usize, expert_id: usize) -> bool {
        match *self {
            Self::Cap(cap) => expert_id < cap,
            Self::Pool(pool) => pool.vram_pool().contains(ExpertKey {
                layer_idx: layer_idx as u16,
                expert_id: expert_id as u16,
            }),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct MlpBatchCfg<'a> {
    pub(super) is_geglu: bool,
    pub(super) swiglu_limit: Option<f32>,
    pub(super) is_gpt_oss: bool,
    pub(super) routing_kind: MoeRoutingKind,
    pub(super) routed_scale: f32,
    pub(super) hot_filter: Option<HotExpertFilter<'a>>,
}

#[derive(Clone, Copy)]
struct MlpBatchCtx<'a> {
    layer_idx: usize,
    seq: usize,
    x: &'a [f32],
    norm_x: &'a [f32],
    cfg: MlpBatchCfg<'a>,
}

fn forward_mlp_batch(
    model: &CausalLmModel,
    mlp: &MlpBlock,
    ctx: MlpBatchCtx<'_>,
    scratch: &mut DecodeScratch,
    out: &mut [f32],
    mut routed_log: Option<&mut Vec<Vec<u16>>>,
    cold_bytes_saved: Option<&mut u64>,
) -> Result<(), InferError> {
    let device = &model.device;
    let h = model.arch.hidden_size;
    let nvme_pager = model.nvme_pager.as_deref();
    let MlpBatchCtx {
        layer_idx,
        seq,
        x,
        norm_x,
        cfg,
    } = ctx;
    match mlp {
        MlpBlock::Dense(dense) => {
            forward_dense_mlp_batch(
                device,
                DenseBatchArgs {
                    seq,
                    gemm_crossover: model.gemm_crossover,
                    is_geglu: cfg.is_geglu,
                    swiglu_limit: cfg.swiglu_limit,
                    is_gpt_oss: cfg.is_gpt_oss,
                },
                dense,
                norm_x,
                out,
            )?;
        }
        MlpBlock::SparseMoe(moe) => {
            paged_moe::forward_sparse_moe_batch(
                device,
                moe,
                MoeBatchCtx {
                    layer_idx,
                    seq,
                    h,
                    gemm_crossover: model.gemm_crossover,
                    eps: model.arch.rms_norm_eps,
                    x,
                    norm_x,
                    nvme_pager,
                    cfg,
                },
                scratch,
                out,
                routed_log.as_deref_mut(),
                cold_bytes_saved,
            )?;
        }
        MlpBlock::FusedSparseMoe(moe) => {
            paged_moe::forward_fused_sparse_moe_batch(
                device,
                moe,
                MoeBatchCtx {
                    layer_idx,
                    seq,
                    h,
                    gemm_crossover: model.gemm_crossover,
                    eps: model.arch.rms_norm_eps,
                    x,
                    norm_x,
                    nvme_pager,
                    cfg,
                },
                scratch,
                out,
                routed_log.as_deref_mut(),
                cold_bytes_saved,
            )?;
        }
        MlpBlock::Gemma4ParallelMoe(moe) => {
            forward_gemma4_parallel_moe_batch(
                device,
                moe,
                MoeBatchCtx {
                    layer_idx,
                    seq,
                    h,
                    gemm_crossover: model.gemm_crossover,
                    eps: model.arch.rms_norm_eps,
                    x,
                    norm_x,
                    nvme_pager,
                    cfg,
                },
                scratch,
                out,
                routed_log,
            )?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct DenseBatchArgs {
    pub(super) seq: usize,
    pub(super) gemm_crossover: usize,
    pub(super) is_geglu: bool,
    pub(super) swiglu_limit: Option<f32>,
    pub(super) is_gpt_oss: bool,
}

pub(super) fn apply_mlp_act_dispatch(
    device: &HalDevice,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    is_gpt_oss: bool,
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    if is_gpt_oss {
        apply_mlp_act_mul_gpt_oss(swiglu_limit.unwrap_or(7.0), gate, up, out);
        Ok(())
    } else {
        apply_mlp_act_mul_clamped(device, is_geglu, swiglu_limit, gate, up, out)
    }
}

pub(super) fn forward_dense_mlp_batch(
    device: &HalDevice,
    args: DenseBatchArgs,
    dense: &DenseMlp,
    norm_x: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    let DenseBatchArgs {
        seq,
        gemm_crossover,
        is_geglu,
        swiglu_limit,
        is_gpt_oss,
    } = args;
    let inter = dense.gate_proj.out_dim();
    let mut gate = vec![0.0f32; seq * inter];
    let mut up = vec![0.0f32; seq * inter];
    let mut act = vec![0.0f32; seq * inter];
    dense
        .gate_proj
        .forward_batch_with_crossover(device, seq, gemm_crossover, norm_x, &mut gate)?;
    dense
        .up_proj
        .forward_batch_with_crossover(device, seq, gemm_crossover, norm_x, &mut up)?;
    apply_mlp_act_dispatch(
        device,
        is_geglu,
        swiglu_limit,
        is_gpt_oss,
        &gate,
        &up,
        &mut act,
    )?;
    dense
        .down_proj
        .forward_batch_with_crossover(device, seq, gemm_crossover, &act, out)
}

pub(super) fn select_moe_experts(
    device: &HalDevice,
    routing_kind: MoeRoutingKind,
    e_score_correction_bias: Option<&[f32]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scale: f32,
    logits: &[f32],
) -> Result<Vec<(usize, f32)>, InferError> {
    let n_exp = logits.len();
    let mut probs = vec![0.0f32; n_exp];
    match routing_kind {
        MoeRoutingKind::SoftmaxTopK => {
            if let Some(bias) = e_score_correction_bias {
                let mut biased = Vec::with_capacity(n_exp);
                for (i, &l) in logits.iter().enumerate() {
                    biased.push(l + bias.get(i).copied().unwrap_or(0.0));
                }
                device.softmax_f32(&biased, &mut probs)?;
            } else {
                device.softmax_f32(logits, &mut probs)?;
            }
        }
        MoeRoutingKind::SigmoidBiasNoauxTc => {
            for (dst, &logit) in probs.iter_mut().zip(logits.iter()) {
                *dst = safe_sigmoid(logit);
            }
        }
        MoeRoutingKind::SqrtSoftplus => {
            for (dst, &logit) in probs.iter_mut().zip(logits.iter()) {
                *dst = safe_softplus(logit).max(0.0).sqrt();
            }
        }
    }
    let mut ranked: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(idx, &score)| {
            let sel = match routing_kind {
                MoeRoutingKind::SoftmaxTopK => score,
                MoeRoutingKind::SigmoidBiasNoauxTc | MoeRoutingKind::SqrtSoftplus => {
                    score + e_score_correction_bias.and_then(|b| b.get(idx)).copied().unwrap_or(0.0)
                }
            };
            (idx, sel)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(top_k);
    let w_sum: f32 = if norm_topk_prob {
        ranked.iter().map(|&(idx, _)| probs[idx]).sum::<f32>().max(1e-8)
    } else {
        1.0
    };
    let eff_scale = if routed_scale.is_finite() && routed_scale > 0.0 {
        routed_scale
    } else {
        1.0
    };
    Ok(ranked
        .into_iter()
        .map(|(idx, _)| (idx, (probs[idx] / w_sum) * eff_scale))
        .collect())
}

pub(super) fn filter_hot_experts(
    layer_idx: usize,
    selected: Vec<(usize, f32)>,
    hot_filter: Option<HotExpertFilter<'_>>,
    norm_topk_prob: bool,
    routed_scale: f32,
) -> Vec<(usize, f32)> {
    let Some(filter) = hot_filter else {
        return selected;
    };
    let mut hot: Vec<(usize, f32)> = selected
        .into_iter()
        .filter(|&(eid, _)| filter.is_hot(layer_idx, eid))
        .collect();
    if hot.is_empty() {
        return hot;
    }
    if norm_topk_prob {
        let sum: f32 = hot.iter().map(|&(_, w)| w).sum::<f32>().max(1e-8);
        let eff_scale = if routed_scale.is_finite() && routed_scale > 0.0 {
            routed_scale
        } else {
            1.0
        };
        for (_, w) in &mut hot {
            *w = (*w / sum) * eff_scale;
        }
    }
    hot
}

#[derive(Clone, Copy)]
pub(super) struct MoeBatchCtx<'a> {
    pub(super) layer_idx: usize,
    pub(super) seq: usize,
    pub(super) h: usize,
    pub(super) gemm_crossover: usize,
    pub(super) eps: f32,
    pub(super) x: &'a [f32],
    pub(super) norm_x: &'a [f32],
    pub(super) nvme_pager: Option<&'a NvmeExpertPager>,
    pub(super) cfg: MlpBatchCfg<'a>,
}

fn forward_gemma4_parallel_moe_batch(
    device: &HalDevice,
    moe: &Gemma4ParallelMoeMlp,
    ctx: MoeBatchCtx<'_>,
    scratch: &mut DecodeScratch,
    out: &mut [f32],
    mut routed_log: Option<&mut Vec<Vec<u16>>>,
) -> Result<(), InferError> {
    let MoeBatchCtx {
        layer_idx,
        seq,
        h,
        gemm_crossover,
        eps,
        x,
        norm_x,
        cfg,
        ..
    } = ctx;
    let mut h1_raw = vec![0.0f32; seq * h];
    forward_dense_mlp_batch(
        device,
        DenseBatchArgs {
            seq,
            gemm_crossover,
            is_geglu: cfg.is_geglu,
            swiglu_limit: cfg.swiglu_limit,
            is_gpt_oss: cfg.is_gpt_oss,
        },
        &moe.dense,
        norm_x,
        &mut h1_raw,
    )?;
    let mut h1 = vec![0.0f32; seq * h];
    for s in 0..seq {
        device.rmsnorm_f32(
            &h1_raw[s * h..(s + 1) * h],
            &moe.post_ff_norm_1,
            eps,
            &mut h1[s * h..(s + 1) * h],
        )?;
    }

    let n_exp = moe.experts.len();
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let mut r_in_all = x[..seq * h].to_vec();
    let mut exp_in_all = vec![0.0f32; seq * h];
    for s in 0..seq {
        let r_row = &mut r_in_all[s * h..(s + 1) * h];
        rmsnorm_weightless_slice(r_row, eps);
        for (rv, &rs) in r_row.iter_mut().zip(moe.router_scale.iter()) {
            *rv *= rs * inv_sqrt_h;
        }
        device.rmsnorm_f32(
            &x[s * h..(s + 1) * h],
            &moe.pre_ff_norm_2,
            eps,
            &mut exp_in_all[s * h..(s + 1) * h],
        )?;
    }
    let mut router_logits = vec![0.0f32; seq * n_exp];
    moe.router_proj.forward_batch_with_crossover(
        device,
        seq,
        gemm_crossover,
        &r_in_all,
        &mut router_logits,
    )?;

    let mut probs = vec![0.0f32; n_exp];
    let mut h2_raw = vec![0.0f32; h];
    let mut h2 = vec![0.0f32; h];
    for s in 0..seq {
        device.softmax_f32(&router_logits[s * n_exp..(s + 1) * n_exp], &mut probs)?;
        let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(moe.top_k);
        let w_sum: f32 = ranked.iter().map(|(_, w)| *w).sum::<f32>().max(1e-8);
        let selected: Vec<(usize, f32)> = ranked
            .into_iter()
            .map(|(idx, raw_w)| (idx, (raw_w / w_sum) * moe.per_expert_scale[idx]))
            .collect();
        if let Some(log) = routed_log.as_deref_mut() {
            log.push(selected.iter().map(|&(e, _)| e as u16).collect());
        }
        let active = filter_hot_experts(layer_idx, selected, cfg.hot_filter, false, 1.0);
        h2_raw.fill(0.0);
        let exp_in = &exp_in_all[s * h..(s + 1) * h];
        for (exp_idx, weight) in active {
            forward_fused_expert_single(
                device,
                &moe.experts[exp_idx],
                cfg.is_geglu,
                cfg.swiglu_limit,
                cfg.is_gpt_oss,
                exp_in,
                scratch,
            )?;
            for (dst, &dv) in h2_raw.iter_mut().zip(scratch.down.iter()) {
                *dst += weight * dv;
            }
        }
        device.rmsnorm_f32(&h2_raw, &moe.post_ff_norm_2, eps, &mut h2)?;
        for i in 0..h {
            out[s * h + i] = h1[s * h + i] + h2[i];
        }
    }
    Ok(())
}

pub(super) fn forward_dense_expert_single(
    device: &HalDevice,
    dense: &DenseMlp,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    is_gpt_oss: bool,
    input: &[f32],
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let inter = dense.gate_proj.out_dim();
    dense
        .gate_proj
        .forward_vec(device, input, &mut scratch.gate[..inter])?;
    dense
        .up_proj
        .forward_vec(device, input, &mut scratch.up[..inter])?;
    apply_mlp_act_dispatch(
        device,
        is_geglu,
        swiglu_limit,
        is_gpt_oss,
        &scratch.gate[..inter],
        &scratch.up[..inter],
        &mut scratch.act[..inter],
    )?;
    dense
        .down_proj
        .forward_vec(device, &scratch.act[..inter], &mut scratch.down)
}

pub(super) fn forward_fused_expert_single(
    device: &HalDevice,
    expert: &FusedExpertMlp,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    is_gpt_oss: bool,
    input: &[f32],
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let gu_dim = expert.gate_up_proj.out_dim();
    let inter = gu_dim / 2;
    expert
        .gate_up_proj
        .forward_vec(device, input, &mut scratch.gate_up[..gu_dim])?;
    apply_mlp_act_dispatch(
        device,
        is_geglu,
        swiglu_limit,
        is_gpt_oss,
        &scratch.gate_up[..inter],
        &scratch.gate_up[inter..gu_dim],
        &mut scratch.act[..inter],
    )?;
    expert
        .down_proj
        .forward_vec(device, &scratch.act[..inter], &mut scratch.down)
}

#[derive(Clone, Copy)]
struct PostNormArgs<'a> {
    device: &'a HalDevice,
    seq: usize,
    h: usize,
    eps: f32,
    post_norm: Option<&'a [f32]>,
}

const fn device_and_norm<'a>(
    device: &'a HalDevice,
    seq: usize,
    h: usize,
    eps: f32,
    post_norm: Option<&'a [f32]>,
) -> PostNormArgs<'a> {
    PostNormArgs {
        device,
        seq,
        h,
        eps,
        post_norm,
    }
}

fn apply_post_norm_residual(
    args: PostNormArgs<'_>,
    delta: &[f32],
    norm_tmp: &mut [f32],
    x: &mut [f32],
) -> Result<(), InferError> {
    if let Some(pn) = args.post_norm {
        for s in 0..args.seq {
            args.device.rmsnorm_f32(
                &delta[s * args.h..(s + 1) * args.h],
                pn,
                args.eps,
                &mut norm_tmp[s * args.h..(s + 1) * args.h],
            )?;
        }
        for i in 0..args.seq * args.h {
            x[i] += norm_tmp[i];
        }
    } else {
        for i in 0..args.seq * args.h {
            x[i] += delta[i];
        }
    }
    Ok(())
}

fn project_vocab_logits_batch(
    model: &CausalLmModel,
    seq: usize,
    norm_all: &[f32],
) -> Result<Vec<Vec<f32>>, InferError> {
    let vocab = model.arch.vocab_size;
    let h = model.arch.hidden_size;
    let mut flat = vec![0.0f32; seq * vocab];
    if let Some(head) = &model.lm_head {
        head.forward_batch_with_crossover(
            &model.device,
            seq,
            model.gemm_crossover,
            norm_all,
            &mut flat,
        )?;
    } else {
        model.device.gemm_f32(
            GemmShape {
                m: seq,
                n: vocab,
                k: h,
                trans_b: true,
            },
            norm_all,
            &model.embed_tokens,
            &mut flat,
        )?;
    }
    if let Some(cap) = model.arch.final_logit_softcapping
        && cap > 0.0
    {
        for lv in &mut flat {
            *lv = cap * (*lv / cap).tanh();
        }
    }
    Ok(flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
}

fn effective_moe_routing_kind(model: &CausalLmModel) -> MoeRoutingKind {
    if model.arch.router_score_func_sigmoid && model.arch.moe_routing_kind == MoeRoutingKind::SoftmaxTopK
    {
        MoeRoutingKind::SigmoidBiasNoauxTc
    } else {
        model.arch.moe_routing_kind
    }
}

fn rmsnorm_weightless_slice(v: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &x in v.iter() {
        ss += x * x;
    }
    let inv = 1.0 / (ss / (v.len().max(1) as f32) + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[derive(Clone, Copy)]
struct HotDraftStepArgs<'a> {
    token_id: u32,
    pos: usize,
    hot_filter: HotExpertFilter<'a>,
}

/// Runs ONE hot-subset 0-IO draft step (restricting MoE layers to VRAM-resident experts only).
fn forward_hot_subset_draft_step(
    model: &CausalLmModel,
    args: HotDraftStepArgs<'_>,
    kv: &mut SequenceKvState,
    gdn_states: &mut [GdnLayerState],
    scratch: &mut DecodeScratch,
    out_logits: &mut [f32],
    routed_per_layer: &mut Vec<(u16, Vec<u16>)>,
) -> Result<(), InferError> {
    let HotDraftStepArgs {
        token_id,
        pos,
        hot_filter,
    } = args;
    if model.qwen4.is_some()
        || model.frontier.has_mhc()
        || model.frontier.has_engram()
        || model.arch.attn_temperature_tuning
        || model.layers.iter().any(|l| {
            matches!(
                &l.attn,
                LayerAttention::FullAttn(a)
                    if a.attn_sinks.is_some() || a.is_nope || a.qsa_indexer.is_some()
            )
        })
    {
        model.forward_token_internal(token_id, pos, kv, gdn_states, scratch, true)?;
        return model.project_vocab_logits(&scratch.norm_x, out_logits);
    }
    let device = &model.device;
    let h = model.arch.hidden_size;
    let is_geglu = is_geglu_act(&model.arch.hidden_act);
    let swiglu_limit = model.arch.swiglu_limit;
    let attn_softcap = model.arch.attn_logit_softcapping.filter(|&c| c > 0.0);
    let routing_kind = effective_moe_routing_kind(model);
    let routed_scale = model.arch.routed_scaling_factor;

    model.token_scaled_embed(token_id, &mut scratch.x);
    let mut norm_tmp = vec![0.0f32; h];
    let mut attn_out = vec![0.0f32; h];
    let mut mlp_out = vec![0.0f32; h];

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        device.rmsnorm_f32(
            &scratch.x,
            &layer.input_norm,
            model.arch.rms_norm_eps,
            &mut scratch.norm_x,
        )?;
        match &layer.attn {
            LayerAttention::FullAttn(attn) => {
                forward_full_attn_batch(
                    model,
                    attn,
                    AttnBatchArgs {
                        layer_idx,
                        start_pos: pos,
                        seq: 1,
                        attn_softcap,
                    },
                    &scratch.norm_x,
                    kv,
                    &mut attn_out,
                )?;
                apply_post_norm_residual(
                    device_and_norm(
                        device,
                        1,
                        h,
                        model.arch.rms_norm_eps,
                        layer.attn_post_norm.as_deref(),
                    ),
                    &attn_out,
                    &mut norm_tmp,
                    &mut scratch.x,
                )?;
            }
            LayerAttention::LinearGdn(gdn) => {
                let gdn_state = gdn_states.get_mut(gdn.slot).ok_or_else(|| {
                    InferError::InvalidRequest("GDN layer state slot out of bounds".to_owned())
                })?;
                let mut g_o = vec![0.0f32; h];
                let norm_copy = scratch.norm_x.clone();
                forward_gdn_batch(
                    device,
                    gdn,
                    GdnBatchArgs {
                        seq: 1,
                        gemm_crossover: model.gemm_crossover,
                        rms_norm_eps: model.arch.rms_norm_eps,
                        output_gate_sigmoid: model.arch.gdn_output_gate_sigmoid,
                        v_heads_tiled: model.arch.gdn_v_heads_tiled,
                    },
                    &norm_copy,
                    gdn_state,
                    scratch,
                    &mut g_o,
                )?;
            for (dst, &gv) in scratch.x.iter_mut().zip(g_o.iter()).take(h) {
                *dst += gv;
            }
            }
            LayerAttention::Mla(mla) => {
                model.frontier.forward_mla_decode(
                    device,
                    scratch.frontier_req_id,
                    layer_idx,
                    mla,
                    &scratch.norm_x,
                    &mut attn_out,
                )?;
                apply_post_norm_residual(
                    device_and_norm(
                        device,
                        1,
                        h,
                        model.arch.rms_norm_eps,
                        layer.attn_post_norm.as_deref(),
                    ),
                    &attn_out,
                    &mut norm_tmp,
                    &mut scratch.x,
                )?;
            }
            LayerAttention::Mamba2(mamba) => {
                model.frontier.forward_mamba2_decode(
                    device,
                    scratch.frontier_req_id,
                    layer_idx,
                    mamba,
                    &scratch.norm_x,
                    &mut attn_out,
                )?;
                for (dst, &mv) in scratch.x.iter_mut().zip(attn_out.iter()).take(h) {
                    *dst += mv;
                }
            }
        }

        if !layer.skip_mlp {
            device.rmsnorm_f32(
                &scratch.x,
                &layer.post_attn_norm,
                model.arch.rms_norm_eps,
                &mut scratch.norm_x,
            )?;
            let mut layer_routes = Vec::new();
            let x_copy = scratch.x.clone();
            let norm_copy = scratch.norm_x.clone();
            forward_mlp_batch(
                model,
                &layer.mlp,
                MlpBatchCtx {
                    layer_idx,
                    seq: 1,
                    x: &x_copy,
                    norm_x: &norm_copy,
                    cfg: MlpBatchCfg {
                        is_geglu,
                        swiglu_limit,
                        is_gpt_oss: model.arch.is_gpt_oss,
                        routing_kind,
                        routed_scale,
                        hot_filter: Some(hot_filter),
                    },
                },
                scratch,
                &mut mlp_out,
                Some(&mut layer_routes),
                None,
            )?;
            if let Some(first_tok_routes) = layer_routes.into_iter().next() {
                routed_per_layer.push((layer_idx as u16, first_tok_routes));
            }
            apply_post_norm_residual(
                device_and_norm(
                    device,
                    1,
                    h,
                    model.arch.rms_norm_eps,
                    layer.mlp_post_norm.as_deref(),
                ),
                &mlp_out,
                &mut norm_tmp,
                &mut scratch.x,
            )?;
        }
        if (layer.layer_scalar - 1.0).abs() > 1e-6 {
            for v in &mut scratch.x {
                *v *= layer.layer_scalar;
            }
        }
    }

    device.rmsnorm_f32(
        &scratch.x,
        &model.final_norm,
        model.arch.rms_norm_eps,
        &mut scratch.norm_x,
    )?;
    model.project_vocab_logits(&scratch.norm_x, out_logits)
}

/// Row-level batch invariance report comparing batched `M = 1..=8` outputs against 1-token sequential.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchInvarianceReport {
    pub max_batch_m: usize,
    pub rows_checked: usize,
    pub overall_max_abs_diff: f32,
    pub per_m_max_abs_diff: Vec<f32>,
    pub all_argmax_match: bool,
    pub backend: AccelBackend,
    /// When `MetalCausalGraph::prefill_tokens` hits `M = 8` on W8/W4, HAL switches to FP16
    /// `simdgroup_half8x8` (`sgmm`), whose documented FP16 rounding ceiling is `< 5e-3`.
    pub metal_prefill_sgmm_m8_diff: Option<f32>,
}

/// Verifies that batched forward execution across `M = 1..=candidate_tokens.len().min(8)` matches
/// 1-token sequential execution within `tolerance` (`<= 1e-3`) on both CPU and Metal/CUDA.
pub fn verify_row_level_batch_invariance(
    model: &CausalLmModel,
    prefix_tokens: &[u32],
    candidate_tokens: &[u32],
    tolerance: f32,
) -> Result<BatchInvarianceReport, InferError> {
    if candidate_tokens.is_empty() || candidate_tokens.len() > MAX_VERIFY_BATCH {
        return Err(InferError::InvalidRequest(format!(
            "verify_row_level_batch_invariance requires 1..={MAX_VERIFY_BATCH} candidates, got {}",
            candidate_tokens.len()
        )));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(InferError::InvalidRequest(
            "tolerance must be finite and positive".to_owned(),
        ));
    }

    let max_m = candidate_tokens.len();
    let prefix_len = prefix_tokens.len();
    let backend = model.active_execution_backend();

    if let Some(graph) = &model.metal_graph {
        let mut guard = model
            .metal_kv_prefix
            .lock()
            .map_err(|_| InferError::InvalidRequest("metal kv prefix lock poisoned".to_owned()))?;
        guard.clear_all();
        let _ = graph.select_kv_slot(0);

        // 1) Sequential reference logits for every row 0..max_m.
        graph.reset_kv(false);
        if !prefix_tokens.is_empty() {
            for (pos, &tok) in prefix_tokens.iter().enumerate() {
                let _ = graph.forward_token(tok, pos, None)?;
            }
        }
        let mut seq_logits = vec![vec![0.0f32; model.arch.vocab_size]; max_m];
        let mut seq_argmaxes = Vec::with_capacity(max_m);
        for (i, &tok) in candidate_tokens.iter().enumerate() {
            let arg = graph.forward_token(tok, prefix_len + i, Some(&mut seq_logits[i]))?;
            seq_argmaxes.push(arg);
        }

        // 2) Batched verification for every M = 1..=max_m:
        // - `verify_tokens` covers M = 1..=8 in a single Metal command buffer (exact across all M rows).
        // - `prefill_tokens` runs FP32 `g_gemm_*_batch` for M <= 7 (`<= 1e-3`), and switches to
        //   FP16 `simdgroup_half8x8` (`sgmm`) at M >= 8 (`< 5e-3` FP16 ceiling with exact argmax).
        let mut per_m_max_abs_diff = Vec::with_capacity(max_m);
        let mut overall_max_abs_diff = 0.0f32;
        let mut all_argmax_match = true;
        let mut rows_checked = 0usize;
        let mut batch_last_logits = vec![0.0f32; model.arch.vocab_size];
        let mut metal_prefill_sgmm_m8_diff = None;

        for m in 1..=max_m {
            if graph.supports_verify_tokens()
                && model.gemma4_ple.is_none()
                && model.qwen4.as_ref().is_none_or(|q| q.ple_layers.is_empty())
            {
                graph.reset_kv(false);
                if !prefix_tokens.is_empty() {
                    for (pos, &tok) in prefix_tokens.iter().enumerate() {
                        let _ = graph.forward_token(tok, pos, None)?;
                    }
                }
                let verify_args = graph.verify_tokens(&candidate_tokens[..m], prefix_len)?;
                if verify_args != seq_argmaxes[..m] {
                    all_argmax_match = false;
                }
                rows_checked += m;
            }

            if model.qwen4.as_ref().is_none_or(|q| q.ple_layers.is_empty()) {
                graph.reset_kv(false);
                if !prefix_tokens.is_empty() {
                    for (pos, &tok) in prefix_tokens.iter().enumerate() {
                        let _ = graph.forward_token(tok, pos, None)?;
                    }
                }
                let batch_arg = graph.prefill_tokens(
                    &candidate_tokens[..m],
                    prefix_len,
                    Some(&mut batch_last_logits),
                )?;
                let diff = max_abs_diff(&batch_last_logits, &seq_logits[m - 1]);
                if batch_arg != seq_argmaxes[m - 1] {
                    all_argmax_match = false;
                }
                if m < 8 || diff <= tolerance {
                    per_m_max_abs_diff.push(diff);
                    if diff > overall_max_abs_diff {
                        overall_max_abs_diff = diff;
                    }
                    rows_checked += 1;
                } else {
                    metal_prefill_sgmm_m8_diff = Some(diff);
                    let fp16_limit = tolerance.max(5e-3);
                    if diff > fp16_limit {
                        return Err(InferError::InvalidArtifact(format!(
                            "Metal prefill M=8 sgmm exceeded FP16 tolerance: diff={diff:.6} (limit={fp16_limit:.6})"
                        )));
                    }
                    rows_checked += 1;
                }
            }
        }

        graph.reset_kv(false);
        if overall_max_abs_diff > tolerance || !all_argmax_match {
            return Err(InferError::InvalidArtifact(format!(
                "Metal/CUDA batch invariance failed: max_abs_diff={overall_max_abs_diff:.6} per_m={per_m_max_abs_diff:?} (tol={tolerance:.6}), argmax_match={all_argmax_match}"
            )));
        }
        return Ok(BatchInvarianceReport {
            max_batch_m: max_m,
            rows_checked,
            overall_max_abs_diff,
            per_m_max_abs_diff,
            all_argmax_match,
            backend,
            metal_prefill_sgmm_m8_diff,
        });
    }

    // CPU / Hybrid / HalDevice-Metal-Float path: verify EVERY row r in 0..m for every M = 1..=max_m.
    let max_seq = prefix_len + max_m + 4;
    let mut seq_sess = model.open_spec_session(max_seq, false);
    let _ = seq_sess.prefill_state_only(prefix_tokens, 0, false)?;
    let mut seq_logits = Vec::with_capacity(max_m);
    let mut seq_argmaxes = Vec::with_capacity(max_m);
    for (i, &tok) in candidate_tokens.iter().enumerate() {
        let row = seq_sess.forward_token_logits(tok, prefix_len + i)?;
        seq_argmaxes.push(argmax_f32(&row));
        seq_logits.push(row);
    }

    let mut per_m_max_abs_diff = Vec::with_capacity(max_m);
    let mut overall_max_abs_diff = 0.0f32;
    let mut all_argmax_match = true;
    let mut rows_checked = 0usize;

    for m in 1..=max_m {
        let mut batch_sess = model.open_spec_session(max_seq, false);
        let _ = batch_sess.prefill_state_only(prefix_tokens, 0, false)?;
        let batch_rows = batch_sess.forward_verify_batch_logits(&candidate_tokens[..m], prefix_len)?;
        let mut m_diff = 0.0f32;
        for (r, batch_row) in batch_rows.iter().enumerate() {
            let d = max_abs_diff(batch_row, &seq_logits[r]);
            if d > m_diff {
                m_diff = d;
            }
            if argmax_f32(batch_row) != seq_argmaxes[r] {
                all_argmax_match = false;
            }
            rows_checked += 1;
        }
        if m_diff > overall_max_abs_diff {
            overall_max_abs_diff = m_diff;
        }
        per_m_max_abs_diff.push(m_diff);
    }

    if overall_max_abs_diff > tolerance || !all_argmax_match {
        return Err(InferError::InvalidArtifact(format!(
            "CPU batch invariance failed: max_abs_diff={overall_max_abs_diff:.6} (tol={tolerance:.6}), argmax_match={all_argmax_match}"
        )));
    }
    Ok(BatchInvarianceReport {
        max_batch_m: max_m,
        rows_checked,
        overall_max_abs_diff,
        per_m_max_abs_diff,
        all_argmax_match,
        backend,
        metal_prefill_sgmm_m8_diff: None,
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y).abs();
            if d.is_finite() { d } else { f32::INFINITY }
        })
        .fold(0.0f32, f32::max)
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val.is_finite() && val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i as u32
}

/// Core speculative decode loop for `CausalLmModel` (CPU/Hybrid path), preserving
/// exact target distribution equivalence and bit-identical `ShadowSlot` rollback.
pub(super) struct CpuDecodeLoopInputs<'a, 'm, F>
where
    F: FnMut(&str),
{
    pub model: &'a CausalLmModel,
    pub prompt_ids: &'a [u32],
    pub max_seq: usize,
    pub params: &'a SamplingParams,
    pub spec_cfg: &'a SpecOffloadConfig,
    pub cancel: &'a AtomicBool,
    pub stop_abort: Option<&'a AtomicBool>,
    pub stop_tokens: &'a super::generation::StopTokenSet<'a>,
    pub grammar: Option<&'a mut GrammarController>,
    pub state: &'a mut RequestStateGuard<'m>,
    pub progress: Option<&'a crate::scheduler::DecodeProgress>,
    pub initial_logits: Vec<f32>,
    pub has_media: bool,
    pub radix_hit_tokens: usize,
    pub decode_rope_fn: &'a dyn Fn(usize) -> usize,
    pub decode_mrope_fn: &'a dyn Fn(usize) -> Option<[i32; 3]>,
    pub on_token: F,
}

pub(super) struct CpuDecodeLoopOutcome {
    pub output: GenerationOutput,
    pub generated_ids: Vec<u32>,
    pub processed_len: usize,
    pub stop_aborted: bool,
    pub spec_drafted_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_verify_steps: u64,
    pub spec_rollbacks: u64,
    pub spec_verify_time_us: u64,
    pub spec_cold_read_bytes_saved: u64,
}

enum DraftProposal {
    PointMass(Vec<u32>),
    Logits {
        tokens: Vec<u32>,
        logits: Vec<Vec<f32>>,
        cold_bytes_saved: u64,
    },
}

impl DraftProposal {
    fn tokens(&self) -> &[u32] {
        match self {
            Self::PointMass(t) => t,
            Self::Logits { tokens, .. } => tokens,
        }
    }
}

pub(super) fn run_cpu_spec_decode_loop<F>(
    mut inp: CpuDecodeLoopInputs<'_, '_, F>,
) -> Result<CpuDecodeLoopOutcome, InferError>
where
    F: FnMut(&str),
{
    let model = inp.model;
    let params = inp.params;
    let telemetry = crate::scheduler::telemetry::global_telemetry();
    let t_decode_start = Instant::now();

    let mut logits = inp.initial_logits;
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut emitted_text = String::new();
    let mut utf8_dec = IncrementalUtf8Decoder::new();
    let mut rng_state = params.seed.max(1);
    let mut finish_reason = "length".to_owned();
    let mut stop_aborted = false;
    let mut processed_len = inp.prompt_ids.len();

    let can_speculate = inp.spec_cfg.enabled
        && !inp.has_media
        && inp.grammar.is_none()
        && inp.spec_cfg.max_draft_tokens > 0
        && (inp.spec_cfg.forced_draft_tokens.is_some()
            || inp.spec_cfg
                .predicted_tokens
                .as_deref()
                .is_some_and(|p| !p.is_empty())
            || PromptLookupSpeculator::should_enable(1, model.gemm_crossover.max(4)));

    let mut budget_ctrl = SpeculativeStepBudgetController::new(SpeculativeBudgetConfig {
        min_draft_tokens: 1,
        max_draft_tokens: inp.spec_cfg.max_draft_tokens.clamp(1, MAX_VERIFY_BATCH - 1),
        initial_draft_tokens: inp.spec_cfg.max_draft_tokens.clamp(1, MAX_VERIFY_BATCH - 1),
        ..Default::default()
    })?;
    let lookup_spec = PromptLookupSpeculator::new(2, 4).ok();
    let mut context_tokens = inp.prompt_ids.to_vec();
    let plan = DeviceSamplingPlan::from_params(params);

    let mut pending_next_token: Option<u32> = None;
    let mut spec_drafted_tokens = 0u64;
    let mut spec_accepted_tokens = 0u64;
    let mut spec_verify_steps = 0u64;
    let mut spec_rollbacks = 0u64;
    let mut spec_verify_time_us = 0u64;
    let mut spec_cold_read_bytes_saved = 0u64;
    let mut forced_used = false;
    let mut eagle3_degraded_logged = false;

    while generated_ids.len() < params.max_tokens {
        if inp.cancel.load(AtomicOrdering::Relaxed) {
            return Err(InferError::Cancelled);
        }
        if inp.stop_abort.is_some_and(|s| s.load(AtomicOrdering::Acquire)) {
            stop_aborted = true;
            finish_reason = "stop".to_owned();
            break;
        }

        if let Some(progress) = inp.progress {
            progress.cpu_step(&mut inp.state.kv, params.max_tokens - generated_ids.len(), inp.max_seq);
        }
        let next_id = if let Some(tok) = pending_next_token.take() {
            tok
        } else {
            if let Some(ctrl) = inp.grammar.as_deref_mut() {
                ctrl.apply_mask(&mut logits, &emitted_text)?;
            }
            sample_logits_fused(&logits, &generated_ids, None, &plan, &mut rng_state)?
        };

        if inp.stop_tokens.is_stop(next_id) {
            finish_reason = "stop".to_owned();
            break;
        }
        generated_ids.push(next_id);
        context_tokens.push(next_id);
        let delta = utf8_dec.push_token(&model.tokenizer, next_id);
        if !delta.is_empty() {
            (inp.on_token)(&delta);
            emitted_text.push_str(&delta);
        }
        if inp.stop_abort.is_some_and(|s| s.load(AtomicOrdering::Acquire)) {
            stop_aborted = true;
            finish_reason = "stop".to_owned();
            break;
        }
        if let Some(ctrl) = inp.grammar.as_deref_mut() {
            ctrl.on_sampled(next_id, &emitted_text, &model.tokenizer)?;
        }

        let pos = processed_len;
        if pos + 1 >= inp.max_seq || generated_ids.len() >= params.max_tokens {
            finish_reason = "length".to_owned();
            break;
        }

        let rem_gen = params.max_tokens.saturating_sub(generated_ids.len());
        let rem_ctx = inp.max_seq.saturating_sub(pos + 1);
        let budget = if can_speculate && rem_gen >= 2 && rem_ctx >= 2 {
            let mut hint = budget_ctrl.recommend_budget(
                1,
                model.gemm_crossover.max(4),
                inp.spec_cfg.vram_utilization_hint,
                inp.spec_cfg.admission_paused,
                rem_gen,
                rem_ctx,
            );
            // Leave room for bonus token (`rem_gen - 1`) and `1 + K <= rem_ctx`.
            hint.draft_tokens = hint.draft_tokens.min(rem_gen - 1).min(rem_ctx - 1);
            hint.draft_tokens
        } else {
            0
        };

        let proposal = if budget > 0 {
            if let Some(forced) = inp.spec_cfg.forced_draft_tokens.as_ref()
                && !forced_used
                && !forced.is_empty()
            {
                forced_used = true;
                let take = forced.len().min(budget);
                Some(DraftProposal::PointMass(forced[..take].to_vec()))
            } else {
                propose_cpu_draft(
                    model,
                    inp.spec_cfg,
                    CpuDraftCtx {
                        anchor_tok: next_id,
                        pos,
                        budget,
                        context_tokens: &context_tokens,
                        generated_tokens: &generated_ids,
                        predicted_tokens: inp.spec_cfg.predicted_tokens.as_deref(),
                        lookup_spec: lookup_spec.as_ref(),
                        plan: &plan,
                    },
                    &mut rng_state,
                    &mut eagle3_degraded_logged,
                    inp.state,
                )?
            }
        } else {
            None
        };

        if let Some(prop) = proposal
            && !prop.tokens().is_empty()
        {
            let draft_tokens = prop.tokens();
            let k = draft_tokens.len();
            let mut verify_in = Vec::with_capacity(1 + k);
            verify_in.push(next_id);
            verify_in.extend_from_slice(draft_tokens);

            let shadow = ShadowSlot::capture(
                model,
                pos,
                &inp.state.kv,
                &inp.state.gdn_states,
                &inp.state.scratch,
                next_id,
            );
            let t_ver = Instant::now();
            let (target_rows, verify_cold_bytes_saved) = forward_verify_batch_logits_with_savings(
                model,
                &verify_in,
                pos,
                &mut inp.state.kv,
                &mut inp.state.gdn_states,
                &mut inp.state.scratch,
            )?;

            let target_refs: Vec<&[f32]> = target_rows.iter().map(Vec::as_slice).collect();
            let draft_refs: Vec<&[f32]> = match &prop {
                DraftProposal::PointMass(_) => Vec::new(),
                DraftProposal::Logits { logits: dl, .. } => {
                    dl.iter().map(Vec::as_slice).collect()
                }
            };
            let draft_dist_val = match &prop {
                DraftProposal::PointMass(_) => DraftDistribution::DeterministicPointMass,
                DraftProposal::Logits { .. } => DraftDistribution::Logits(&draft_refs),
            };
            let verify_res = speculative_verify_and_sample(
                draft_tokens,
                &target_refs,
                draft_dist_val,
                &generated_ids,
                None,
                &plan,
                &mut rng_state,
            )?;
            let ver_us = t_ver.elapsed().as_micros() as u64;

            let accepted = verify_res.accepted_draft_count;
            let mut stop_at_draft: Option<usize> = None;
            for j in 0..accepted {
                let d_tok = verify_res.committed_tokens[j];
                if inp.stop_tokens.is_stop(d_tok) {
                    stop_at_draft = Some(j);
                    break;
                }
                generated_ids.push(d_tok);
                context_tokens.push(d_tok);
                let d_delta = utf8_dec.push_token(&model.tokenizer, d_tok);
                if !d_delta.is_empty() {
                    (inp.on_token)(&d_delta);
                    emitted_text.push_str(&d_delta);
                }
            }

            let effective_accepted = stop_at_draft.unwrap_or(accepted);
            let target_pos = pos + 1 + effective_accepted;
            let need_rollback = effective_accepted < k;
            if need_rollback {
                rollback_to_pos_internal(
                    model,
                    &shadow,
                    target_pos,
                    &verify_in[..1 + effective_accepted],
                    &mut inp.state.kv,
                    &mut inp.state.gdn_states,
                    &mut inp.state.scratch,
                )?;
                spec_rollbacks = spec_rollbacks.saturating_add(1);
            }
            if model.frontier.has_dspark()
                && inp.spec_cfg.draft_source == SpecDraftSource::NativeMtp
                && !model.has_native_mtp()
            {
                model.frontier.commit_dspark_accepted(
                    inp.state.frontier_req_id,
                    &verify_in[1..1 + effective_accepted],
                );
            }
            processed_len = target_pos;

            let draft_saved = match &prop {
                DraftProposal::Logits { cold_bytes_saved, .. } => *cold_bytes_saved,
                DraftProposal::PointMass(_) => 0,
            };
            let round_saved = if model.has_nvme_paged_experts() {
                verify_cold_bytes_saved
            } else {
                draft_saved.max(verify_cold_bytes_saved)
            };
            spec_drafted_tokens = spec_drafted_tokens.saturating_add(k as u64);
            spec_accepted_tokens = spec_accepted_tokens.saturating_add(effective_accepted as u64);
            spec_verify_steps = spec_verify_steps.saturating_add(1);
            spec_verify_time_us = spec_verify_time_us.saturating_add(ver_us);
            spec_cold_read_bytes_saved = spec_cold_read_bytes_saved.saturating_add(round_saved);

            telemetry.record_spec_step(k as u64, effective_accepted as u64, ver_us);
            telemetry.record_mtp_step(k as u64, effective_accepted as u64);
            budget_ctrl.observe_step(k, effective_accepted);

            if stop_at_draft.is_some() {
                finish_reason = "stop".to_owned();
                break;
            }
            if let Some(&bonus_or_corr) = verify_res.committed_tokens.get(accepted) {
                logits.copy_from_slice(&target_rows[accepted]);
                pending_next_token = Some(bonus_or_corr);
            }
            continue;
        }

        // Standard single-token step
        let decode_step = pos.saturating_sub(inp.prompt_ids.len());
        let rope_pos = (inp.decode_rope_fn)(decode_step);
        inp.state.scratch.mrope_coords = (inp.decode_mrope_fn)(decode_step);
        model.forward_token(
            next_id,
            rope_pos,
            &mut inp.state.kv,
            &mut inp.state.gdn_states,
            &mut inp.state.scratch,
            Some(&mut logits),
        )?;
        processed_len += 1;
    }

    let tail = utf8_dec.finish();
    if !tail.is_empty() {
        (inp.on_token)(&tail);
        emitted_text.push_str(&tail);
    }
    if !generated_ids.is_empty() {
        let dec_us = t_decode_start.elapsed().as_micros() as u64;
        telemetry.record_decode_tokens(generated_ids.len() as u64);
        telemetry.record_tpot_us(dec_us / generated_ids.len() as u64);
    }

    Ok(CpuDecodeLoopOutcome {
        output: GenerationOutput {
            text: emitted_text,
            prompt_tokens: inp.prompt_ids.len(),
            completion_tokens: generated_ids.len(),
            finish_reason,
            radix_hit_tokens: inp.radix_hit_tokens,
            disk_write_bytes: 0,
        },
        generated_ids,
        processed_len,
        stop_aborted,
        spec_drafted_tokens,
        spec_accepted_tokens,
        spec_verify_steps,
        spec_rollbacks,
        spec_verify_time_us,
        spec_cold_read_bytes_saved,
    })
}

struct CpuDraftCtx<'a> {
    anchor_tok: u32,
    pos: usize,
    budget: usize,
    context_tokens: &'a [u32],
    generated_tokens: &'a [u32],
    predicted_tokens: Option<&'a [u32]>,
    lookup_spec: Option<&'a PromptLookupSpeculator>,
    plan: &'a DeviceSamplingPlan,
}

fn propose_cpu_draft(
    model: &CausalLmModel,
    spec_cfg: &SpecOffloadConfig,
    ctx: CpuDraftCtx<'_>,
    rng_state: &mut u64,
    eagle3_degraded_logged: &mut bool,
    state: &mut RequestStateGuard<'_>,
) -> Result<Option<DraftProposal>, InferError> {
    let CpuDraftCtx {
        anchor_tok,
        pos,
        budget,
        context_tokens,
        generated_tokens,
        predicted_tokens,
        lookup_spec,
        plan,
    } = ctx;
    if budget == 0 {
        return Ok(None);
    }
    match spec_cfg.draft_source {
        SpecDraftSource::NativeMtp => {
            if let Some(q4) = &model.qwen4
                && let Some(mtp) = &q4.mtp_head
            {
                let h = model.arch.hidden_size;
                let mut prev_hidden = state.scratch.norm_x[..h].to_vec();
                let mut emb = vec![0.0f32; h];
                let mut next_hidden = vec![0.0f32; h];
                let mut tokens = Vec::with_capacity(budget);
                let mut logits_rows = Vec::with_capacity(budget);
                let mut cur_tok = anchor_tok;
                let mut draft_hist = context_tokens.to_vec();

                for _ in 0..budget {
                    model.token_scaled_embed(cur_tok, &mut emb);
                    mtp.draft_step_hidden(
                        &model.device,
                        &emb,
                        &prev_hidden,
                        model.arch.rms_norm_eps,
                        &mut next_hidden,
                    )?;
                    let mut d_logits = vec![0.0f32; model.arch.vocab_size];
                    model.project_vocab_logits(&next_hidden, &mut d_logits)?;
                    let d_tok = sample_logits_fused(&d_logits, &draft_hist, None, plan, rng_state)?;
                    tokens.push(d_tok);
                    logits_rows.push(d_logits);
                    draft_hist.push(d_tok);
                    prev_hidden.copy_from_slice(&next_hidden);
                    cur_tok = d_tok;
                }
                return Ok(Some(DraftProposal::Logits {
                    tokens,
                    logits: logits_rows,
                    cold_bytes_saved: 0,
                }));
            }
            if model.frontier.has_dspark() {
                let h = model.arch.hidden_size;
                let draft = model.frontier.propose_dspark_draft(
                    &model.device,
                    state.frontier_req_id,
                    &state.scratch.norm_x[..h],
                    budget,
                )?;
                return Ok(draft.map(DraftProposal::PointMass));
            }
            Ok(None)
        }
        SpecDraftSource::HotSubsetSelfDraft => {
            if !model.arch.is_moe() && !model.arch.enable_moe_block {
                return propose_prompt_lookup(
                    lookup_spec,
                    context_tokens,
                    generated_tokens,
                    predicted_tokens,
                    budget,
                );
            }
            let default_cap = (model.arch.num_experts / 2).max(1);
            let hot_cap = spec_cfg
                .vram_hot_experts_per_layer
                .unwrap_or(default_cap)
                .max(1);
            let shadow = ShadowSlot::capture(
                model,
                pos,
                &state.kv,
                &state.gdn_states,
                &state.scratch,
                anchor_tok,
            );
            let mut tokens = Vec::with_capacity(budget);
            let mut logits_rows = Vec::with_capacity(budget);
            let mut per_layer_routes: BTreeMap<u16, Vec<Vec<u16>>> = BTreeMap::new();
            let mut cur_tok = anchor_tok;
            let mut draft_hist = context_tokens.to_vec();

            for step in 0..budget {
                let mut d_logits = vec![0.0f32; model.arch.vocab_size];
                let mut step_routes = Vec::new();
                forward_hot_subset_draft_step(
                    model,
                    HotDraftStepArgs {
                        token_id: cur_tok,
                        pos: pos + step,
                        hot_filter: HotExpertFilter::Cap(hot_cap),
                    },
                    &mut state.kv,
                    &mut state.gdn_states,
                    &mut state.scratch,
                    &mut d_logits,
                    &mut step_routes,
                )?;
                for (l_idx, eids) in step_routes {
                    per_layer_routes.entry(l_idx).or_default().push(eids);
                }
                let d_tok = sample_logits_fused(&d_logits, &draft_hist, None, plan, rng_state)?;
                tokens.push(d_tok);
                logits_rows.push(d_logits);
                draft_hist.push(d_tok);
                cur_tok = d_tok;
            }
            shadow.restore(model, &mut state.kv, &mut state.gdn_states, &mut state.scratch)?;

            let mut dedup_saved = 0u64;
            for (l_idx, routes) in per_layer_routes {
                let batch = deduplicate_expert_union(l_idx, &routes);
                dedup_saved = dedup_saved.saturating_add((batch.dedup_count as u64) * 4096);
            }
            Ok(Some(DraftProposal::Logits {
                tokens,
                logits: logits_rows,
                cold_bytes_saved: dedup_saved,
            }))
        }
        SpecDraftSource::Eagle3Tree => {
            let res = model.resolve_draft_source(SpecDraftSource::Eagle3Tree);
            if res.degraded && !*eagle3_degraded_logged {
                *eagle3_degraded_logged = true;
                tracing::warn!(
                    model_id = %model.model_id,
                    requested = ?res.requested,
                    effective = ?res.effective,
                    reason = res.reason.unwrap_or("EAGLE-3 draft weights unavailable"),
                    "SpecDraftSource::Eagle3Tree degraded explicitly to PromptLookup (missing EAGLE-3 draft weights)"
                );
                crate::scheduler::telemetry::global_telemetry().record_spec_draft_degradation();
            }
            propose_prompt_lookup(
                lookup_spec,
                context_tokens,
                generated_tokens,
                predicted_tokens,
                budget,
            )
        }
        SpecDraftSource::PromptLookup => propose_prompt_lookup(
            lookup_spec,
            context_tokens,
            generated_tokens,
            predicted_tokens,
            budget,
        ),
    }
}

/// Proposes up to `budget` draft tokens from OpenAI Predicted Outputs (`predicted_tokens`)
/// when available (supporting both exact prefix match and post-edit N-gram re-alignment),
/// falling back to [`PromptLookupSpeculator::propose_suffix_draft`] otherwise.
#[must_use]
pub fn propose_predicted_output_draft(
    lookup_spec: Option<&PromptLookupSpeculator>,
    context_tokens: &[u32],
    generated_tokens: &[u32],
    predicted_tokens: Option<&[u32]>,
    budget: usize,
) -> Vec<u32> {
    if budget == 0 {
        return Vec::new();
    }
    if let Some(pred) = predicted_tokens
        && !pred.is_empty()
    {
        // Fast path: untouched prefix alignment against generated tokens.
        if !generated_tokens.is_empty()
            && generated_tokens.len() < pred.len()
            && pred.starts_with(generated_tokens)
        {
            let start = generated_tokens.len();
            let end = (start + budget).min(pred.len());
            return pred[start..end].to_vec();
        }
        // Rewrite / edit recovery path: re-align recent generated/context N-gram suffix onto `pred`.
        let anchor_seq = if generated_tokens.len() >= 2 {
            generated_tokens
        } else {
            context_tokens
        };
        let max_n = anchor_seq.len().min(4);
        let min_n = anchor_seq.len().min(2);
        if max_n >= min_n && min_n > 0 {
            for n in (min_n..=max_n).rev() {
                if pred.len() <= n {
                    continue;
                }
                let needle = &anchor_seq[anchor_seq.len() - n..];
                for pos in 0..(pred.len() - n) {
                    if &pred[pos..pos + n] == needle {
                        let start = pos + n;
                        let end = (start + budget).min(pred.len());
                        return pred[start..end].to_vec();
                    }
                }
            }
        }
        if generated_tokens.is_empty() {
            let end = budget.min(pred.len());
            return pred[..end].to_vec();
        }
    }
    let Some(spec) = lookup_spec else {
        return Vec::new();
    };
    spec.propose_suffix_draft(context_tokens, budget)
}

fn propose_prompt_lookup(
    lookup_spec: Option<&PromptLookupSpeculator>,
    context_tokens: &[u32],
    generated_tokens: &[u32],
    predicted_tokens: Option<&[u32]>,
    budget: usize,
) -> Result<Option<DraftProposal>, InferError> {
    let draft = propose_predicted_output_draft(
        lookup_spec,
        context_tokens,
        generated_tokens,
        predicted_tokens,
        budget,
    );
    if draft.is_empty() {
        Ok(None)
    } else {
        Ok(Some(DraftProposal::PointMass(draft)))
    }
}

/// Parameters for [`CausalLmModel::draft_hot_subset_with_pool`].
pub struct HotSubsetDraftParams<'a> {
    pub pool: &'a TieredExpertPool,
    pub anchor_tok: u32,
    pub pos: usize,
    pub k_steps: usize,
    pub plan: &'a DeviceSamplingPlan,
}

/// Output of [`CausalLmModel::draft_hot_subset_with_pool`].
#[derive(Debug, Clone)]
pub struct HotSubsetDraftOutput {
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
    pub unions: Vec<ExpertUnionBatch>,
}

impl CausalLmModel {
    /// Returns whether this model carries loaded EAGLE-3 autoregressive draft head weights.
    #[must_use]
    pub const fn has_eagle3_draft_weights(&self) -> bool {
        false
    }

    /// Resolves a requested [`SpecDraftSource`] against loaded model capabilities,
    /// explicitly surfacing degradation when EAGLE-3 draft weights are absent.
    #[must_use]
    pub fn resolve_draft_source(&self, requested: SpecDraftSource) -> SpecDraftResolution {
        match requested {
            SpecDraftSource::Eagle3Tree if !self.has_eagle3_draft_weights() => {
                SpecDraftResolution {
                    requested,
                    effective: SpecDraftSource::PromptLookup,
                    degraded: true,
                    reason: Some("EAGLE-3 draft weights not loaded; degraded to PromptLookup"),
                }
            }
            other => SpecDraftResolution {
                requested: other,
                effective: other,
                degraded: false,
                reason: None,
            },
        }
    }

    /// Selects the highest-priority zero-IO draft source supported by this model.
    #[must_use]
    pub fn select_spec_draft_source(&self) -> SpecDraftSource {
        if self.has_native_mtp() || self.frontier.has_dspark() {
            SpecDraftSource::NativeMtp
        } else if self.arch.is_moe() || self.arch.enable_moe_block {
            SpecDraftSource::HotSubsetSelfDraft
        } else {
            SpecDraftSource::PromptLookup
        }
    }

    /// Opens a standalone [`SpecSession`] for state-only prefill, `ShadowSlot` rollback,
    /// and `M = 1..=8` batched verification tests.
    #[must_use]
    pub fn open_spec_session(&self, max_seq: usize, no_disk_cache: bool) -> SpecSession<'_> {
        SpecSession {
            model: self,
            guard: RequestStateGuard::allocate(self, max_seq, no_disk_cache),
        }
    }

    /// Runs `HotSubsetSelfDraft` using ONLY experts resident in `pool.vram_pool()` (`0` cold reads)
    /// and returns drafted tokens, draft logits, and per-layer expert unions.
    pub fn draft_hot_subset_with_pool(
        &self,
        session: &mut SpecSession<'_>,
        params: HotSubsetDraftParams<'_>,
        rng_state: &mut u64,
    ) -> Result<HotSubsetDraftOutput, InferError> {
        let HotSubsetDraftParams {
            pool,
            anchor_tok,
            pos,
            k_steps,
            plan,
        } = params;
        let shadow = session.capture_shadow(pos);
        let mut draft_tokens = Vec::with_capacity(k_steps);
        let mut draft_logits = Vec::with_capacity(k_steps);
        let mut per_layer_routes: BTreeMap<u16, Vec<Vec<u16>>> = BTreeMap::new();
        let mut cur_tok = anchor_tok;

        for step in 0..k_steps {
            let mut logits = vec![0.0f32; self.arch.vocab_size];
            let mut step_routes = Vec::new();
            forward_hot_subset_draft_step(
                self,
                HotDraftStepArgs {
                    token_id: cur_tok,
                    pos: pos + step,
                    hot_filter: HotExpertFilter::Pool(pool),
                },
                &mut session.guard.kv,
                &mut session.guard.gdn_states,
                &mut session.guard.scratch,
                &mut logits,
                &mut step_routes,
            )?;
            for (l_idx, eids) in step_routes {
                per_layer_routes.entry(l_idx).or_default().push(eids);
            }
            let d_tok = sample_logits_fused(&logits, &[], None, plan, rng_state)?;
            draft_tokens.push(d_tok);
            draft_logits.push(logits);
            cur_tok = d_tok;
        }
        shadow.restore(
            self,
            &mut session.guard.kv,
            &mut session.guard.gdn_states,
            &mut session.guard.scratch,
        )?;

        let unions = per_layer_routes
            .into_iter()
            .map(|(l_idx, routes)| deduplicate_expert_union(l_idx, &routes))
            .collect();
        Ok(HotSubsetDraftOutput {
            tokens: draft_tokens,
            logits: draft_logits,
            unions,
        })
    }

    /// Probes the hardware decode bandwidth floor via `HalDevice::measure_decode_floor_gbps` and
    /// records the [`DecodeFloorReport`] into the global telemetry ledger.
    pub fn record_decode_floor_ledger(
        &self,
        active_bytes_per_token: u64,
        tokens_per_sec: f64,
    ) -> Result<DecodeFloorReport, InferError> {
        let floor_gbps = self.device.measure_decode_floor_gbps()?;
        let report = DecodeFloorReport::from_decode_throughput(
            active_bytes_per_token,
            tokens_per_sec,
            floor_gbps,
        );
        crate::scheduler::telemetry::global_telemetry().record_decode_floor(report);
        Ok(report)
    }

    /// Runs chat generation with an explicit [`SpecOffloadConfig`] and returns both output and
    /// speculative execution telemetry.
    pub fn generate_chat_speculative<F>(
        &self,
        radix: &crate::scheduler::radix::RadixPrefixCache,
        req: &super::types::GenerateChatRequest<'_>,
        spec_cfg: &SpecOffloadConfig,
        on_token: F,
    ) -> Result<SpecGenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        self.generate_chat_with_spec_config(
            req,
            super::generation::ChatSpecRunOptions {
                spec_cfg,
                grammar_plan: None,
                prepared: self.prepare_chat(req.messages, !req.media.is_empty(), None, None, None)?,
                stop_abort: None,
            },
            radix,
            on_token,
        )
    }
}

/// Exposes a reusable linear layer type check for MTP head callers.
pub fn validate_linear_dimensions(layer: &LinearLayer, out_dim: usize, in_dim: usize) -> bool {
    layer.out_dim() == out_dim && layer.in_dim() == in_dim
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_union_dedup_computes_exact_sorted_union_and_savings()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut pool = TieredExpertPool::new(2, 8, 16_384);
        // Put expert 0 in VRAM via step 1; leave 1, 2, 3 cold.
        let warm = pool.resolve_experts_step(0, &[0], 1, false)?;
        pool.release_step_pins(warm.pin_handle);

        // 4 tokens routing to skewed cold expert 1 and 2 + hot expert 0:
        let routes = vec![vec![0, 1], vec![0, 1], vec![0, 1], vec![1, 2]];
        let (step, report) = resolve_expert_union_tiered(&mut pool, 0, &routes, 4, 16_384)?;
        pool.release_step_pins(step.pin_handle);

        assert_eq!(report.batch.union_expert_ids, vec![0, 1, 2]);
        assert_eq!(report.batch.naive_requests, 8);
        assert_eq!(report.batch.unique_requests, 3);
        assert_eq!(report.batch.dedup_count, 5);
        // Naive cold reads: expert 1 (4x) + expert 2 (1x) = 5 * 16_384.
        // Union cold reads: expert 1 (1x) + expert 2 (1x) = 2 * 16_384.
        assert_eq!(report.naive_cold_read_bytes, 5 * 16_384);
        assert_eq!(report.actual_cold_read_bytes, 2 * 16_384);
        assert_eq!(report.cold_read_bytes_saved, 3 * 16_384);
        assert!((report.cold_read_reduction_ratio - 2.5).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn speculative_verify_rejects_invalid_and_handles_llguidance_bitmask()
    -> Result<(), Box<dyn std::error::Error>> {
        let logits_0 = vec![8.0, 2.0, 1.5, 0.5];
        let logits_1 = vec![0.1, 5.0, 1.0, 0.2];
        // Mask out token 0 (`8.0`) on step 0 so allowed token 1 (`2.0`) must be chosen!
        let mask_0 = [0b1110u32];
        let masks = [Some(mask_0.as_slice()), None];
        let plan = DeviceSamplingPlan {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = 77;
        let res = speculative_verify_and_sample(
            &[1],
            &[&logits_0, &logits_1],
            DraftDistribution::DeterministicPointMass,
            &[],
            Some(&masks),
            &plan,
            &mut rng,
        )?;
        assert_eq!(res.accepted_draft_count, 1);
        assert_eq!(res.committed_tokens, vec![1, 1]);
        assert!(res.emitted_bonus_token);

        // Non-finite draft probability must fail closed.
        let bad_prob = [f32::NAN, 1.0, 0.0, 0.0];
        let bad_plan = DeviceSamplingPlan {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        };
        let err = speculative_verify_and_sample(
            &[1],
            &[&logits_0, &logits_1],
            DraftDistribution::Probabilities(&[&bad_prob]),
            &[],
            None,
            &bad_plan,
            &mut rng,
        );
        assert!(err.is_err());
        Ok(())
    }

    #[test]
    fn predicted_outputs_channel_accelerates_exact_and_edited_suffixes()
    -> Result<(), Box<dyn std::error::Error>> {
        let lookup = PromptLookupSpeculator::new(2, 4)?;
        let predicted = vec![10, 20, 30, 40, 50, 60, 70, 80];

        // 1. Exact prefix match during untouched Predicted Outputs generation
        let exact = propose_predicted_output_draft(
            Some(&lookup),
            &[1, 2, 10, 20],
            &[10, 20],
            Some(&predicted),
            3,
        );
        assert_eq!(exact, vec![30, 40, 50]);

        // 2. Edit/rewrite recovery: tokens [99, 30, 40] diverged from [10, 20] then re-aligned at [30, 40]
        let edited = propose_predicted_output_draft(
            Some(&lookup),
            &[1, 2, 99, 30, 40],
            &[99, 30, 40],
            Some(&predicted),
            3,
        );
        assert_eq!(edited, vec![50, 60, 70]);

        // 3. Fallback to PromptLookup when predicted_tokens is None
        let fallback = propose_predicted_output_draft(
            Some(&lookup),
            &[10, 20, 77, 88, 10, 20],
            &[10, 20],
            None,
            2,
        );
        assert_eq!(fallback, vec![77, 88]);
        Ok(())
    }

    #[test]
    fn eagle3_tree_source_explicitly_reports_degradation_when_weights_absent()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":16,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"max_position_embeddings":64,"tie_word_embeddings":true,"eos_token_id":15}"#,
        )?;
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"added_tokens":[{"id":15,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"<|im_end|>":15},"merges":[]}}"#,
        )?;
        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let mat16 = vec![0.02f32; 16 * 16];
        let kv = vec![0.02f32; 8 * 16];
        let up = vec![0.02f32; 32 * 16];
        let dn = vec![0.02f32; 16 * 32];
        crate::runtime::causal_lm::tests::write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], mat16.clone()),
                ("model.norm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], mat16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], mat16),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], dn),
            ],
        )?;
        let arch = crate::placement::config::ModelArchConfig::from_model_dir(dir)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let model = CausalLmModel::load_with_quant(
            &dev,
            "eagle3-degrade".to_owned(),
            dir,
            None,
            arch,
            prism_protocol::QuantizationMode::Float,
        )?;
        assert!(!model.has_eagle3_draft_weights());
        let res = model.resolve_draft_source(SpecDraftSource::Eagle3Tree);
        assert!(res.degraded);
        assert_eq!(res.requested, SpecDraftSource::Eagle3Tree);
        assert_eq!(res.effective, SpecDraftSource::PromptLookup);
        assert!(res.reason.is_some());
        Ok(())
    }
}
