//! O(V) linear-time partial-selection and device-ready fused token sampling
//! (optional `llguidance` bitmask, repetition/presence/frequency penalties, finite-logit
//! validation, `select_nth_unstable_by` / `min_p` threshold extraction, `top_p` nucleus, `xorshift64*`).

#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::error::InferError;

use super::types::SamplingParams;

/// Device-ready sampling plan capturing all parameters for fused GPU or CPU `O(V)` sampling.
///
/// Maps 1:1 to a single device-side fused sampling dispatch (applying `llguidance` bitmask,
/// repetition/presence/frequency penalties, `top_k`/`min_p`/`top_p` filtering, and RNG draw)
/// returning only the sampled token ID without copying full-vocab logits back to host.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceSamplingPlan {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl DeviceSamplingPlan {
    /// Builds a [`DeviceSamplingPlan`] from [`SamplingParams`].
    #[must_use]
    pub const fn from_params(params: &SamplingParams) -> Self {
        Self {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
            min_p: params.min_p,
            repetition_penalty: params.repetition_penalty,
            presence_penalty: 0.0,
            frequency_penalty: params.frequency_penalty,
            seed: params.seed,
        }
    }

    /// Returns `true` when sampling reduces to deterministic argmax (`temperature <= 1e-5`).
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-5
    }
}

impl Default for DeviceSamplingPlan {
    fn default() -> Self {
        Self::from_params(&SamplingParams::default())
    }
}

impl From<&SamplingParams> for DeviceSamplingPlan {
    fn from(params: &SamplingParams) -> Self {
        Self::from_params(params)
    }
}

pub(super) fn sample_next_token(
    logits: &[f32],
    history: &[u32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> Result<u32, InferError> {
    let plan = DeviceSamplingPlan::from_params(params);
    sample_logits_fused(logits, history, None, &plan, rng_state)
}

/// Fused `O(V)` token sampler eliminating full-vocabulary `O(V log V)` sorts.
///
/// Performs:
/// 1. Optional `llguidance` bitmask filtering + repetition/presence/frequency penalties +
///    `is_finite()` validation in a single fused pass without cloning the vocabulary buffer.
/// 2. Deterministic greedy argmax when `plan.is_greedy()`.
/// 3. Linear-time `select_nth_unstable_by` (for `top_k > 0` or progressive `top_p`) or
///    single-pass max + `min_p` threshold filtering before sorting only the tiny surviving candidates.
/// 4. `min_p` renormalization, `top_p` nucleus truncation, and deterministic `xorshift64*` draw.
pub fn sample_logits_fused(
    logits: &[f32],
    history: &[u32],
    llguidance_bitmask: Option<&[u32]>,
    plan: &DeviceSamplingPlan,
    rng_state: &mut u64,
) -> Result<u32, InferError> {
    if logits.is_empty() {
        return Err(InferError::InvalidArtifact(
            "cannot sample from empty vocabulary logits".to_owned(),
        ));
    }
    if !plan.temperature.is_finite() || plan.temperature < 0.0 {
        return Err(InferError::InvalidRequest(
            "sampling temperature must be finite and non-negative".to_owned(),
        ));
    }

    let overrides = build_penalized_overrides(logits, history, plan);

    if plan.is_greedy() {
        let mut best: Option<(usize, f32)> = None;
        visit_allowed_finite_logits(logits, llguidance_bitmask, &overrides, |idx, val| {
            if best.is_none_or(|(_, best_val)| val > best_val) {
                best = Some((idx, val));
            }
        });
        return best.map(|(idx, _)| idx as u32).ok_or_else(|| {
            InferError::InvalidArtifact(
                "numerical divergence: no finite allowed logit available for greedy decode"
                    .to_owned(),
            )
        });
    }

    let inv_t = 1.0 / plan.temperature;
    let mut probs = if plan.top_k > 0 {
        extract_top_k_probs(logits, llguidance_bitmask, &overrides, inv_t, plan)?
    } else if plan.min_p > 0.0 {
        extract_min_p_probs(logits, llguidance_bitmask, &overrides, inv_t, plan)?
    } else {
        return sample_unbounded_top_p(
            logits,
            llguidance_bitmask,
            &overrides,
            inv_t,
            plan.top_p,
            rng_state,
        );
    };

    if probs.len() == 1 {
        let _ = draw_unit_f32(rng_state);
        return Ok(probs[0].0 as u32);
    }

    apply_top_p_and_draw(&mut probs, plan.top_p, rng_state)
}

fn build_penalized_overrides(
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
                if count <= 64 {
                    for _ in 0..count {
                        val -= plan.frequency_penalty;
                    }
                } else {
                    val -= plan.frequency_penalty * (count as f32);
                }
            }
        }
        overrides.push((idx, val));
    }
    overrides
}

fn visit_allowed_finite_logits(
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

#[inline]
fn cmp_candidate_desc(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn extract_top_k_probs(
    logits: &[f32],
    llguidance_bitmask: Option<&[u32]>,
    overrides: &[(usize, f32)],
    inv_t: f32,
    plan: &DeviceSamplingPlan,
) -> Result<Vec<(usize, f32)>, InferError> {
    let initial_cap = if llguidance_bitmask.is_some() {
        plan.top_k.min(logits.len())
    } else {
        logits.len()
    };
    let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(initial_cap);
    visit_allowed_finite_logits(logits, llguidance_bitmask, overrides, |idx, val| {
        let scaled = val * inv_t;
        if scaled.is_finite() {
            candidates.push((idx, scaled));
        }
    });
    if candidates.is_empty() {
        return Err(InferError::InvalidArtifact(
            "numerical divergence: no finite allowed logit available after temperature scaling"
                .to_owned(),
        ));
    }
    if plan.top_k < candidates.len() {
        candidates.select_nth_unstable_by(plan.top_k - 1, cmp_candidate_desc);
        candidates.truncate(plan.top_k);
    }
    candidates.sort_unstable_by(cmp_candidate_desc);

    let max_l = candidates[0].1;
    let mut probs: Vec<(usize, f32)> = candidates
        .into_iter()
        .map(|(i, l)| (i, (l - max_l).exp()))
        .collect();
    normalize_and_apply_min_p(&mut probs, plan.min_p);
    Ok(probs)
}

fn extract_min_p_probs(
    logits: &[f32],
    llguidance_bitmask: Option<&[u32]>,
    overrides: &[(usize, f32)],
    inv_t: f32,
    plan: &DeviceSamplingPlan,
) -> Result<Vec<(usize, f32)>, InferError> {
    let mut max_entry: Option<(usize, f32)> = None;
    visit_allowed_finite_logits(logits, llguidance_bitmask, overrides, |idx, val| {
        let scaled = val * inv_t;
        if scaled.is_finite() && max_entry.is_none_or(|(_, m)| scaled > m) {
            max_entry = Some((idx, scaled));
        }
    });
    let Some((max_idx, max_l)) = max_entry else {
        return Err(InferError::InvalidArtifact(
            "numerical divergence: no finite allowed logit available after temperature scaling"
                .to_owned(),
        ));
    };

    let min_p_clamped = plan.min_p.clamp(0.0, 1.0);
    // Slightly relaxed exponential threshold guards against 1-ULP division rounding before exact min_p filter.
    let prefilter_exp = min_p_clamped * 0.999;
    let mut sum_all = 0.0f32;
    let mut candidates: Vec<(usize, f32, f32)> = Vec::new();
    visit_allowed_finite_logits(logits, llguidance_bitmask, overrides, |idx, val| {
        let scaled = val * inv_t;
        if scaled.is_finite() {
            let exp_v = (scaled - max_l).exp();
            sum_all += exp_v;
            if idx == max_idx || exp_v >= prefilter_exp {
                candidates.push((idx, scaled, exp_v));
            }
        }
    });
    if !sum_all.is_finite() || sum_all <= 0.0 || candidates.is_empty() {
        return Ok(vec![(max_idx, 1.0)]);
    }

    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut probs: Vec<(usize, f32)> = candidates
        .into_iter()
        .map(|(i, _, exp_v)| (i, exp_v / sum_all))
        .collect();
    let max_p = probs[0].1;
    let threshold = max_p * min_p_clamped;
    let keep = probs
        .iter()
        .take_while(|p| p.1 >= threshold)
        .count()
        .max(1);
    probs.truncate(keep);
    renormalize_probs(&mut probs);
    Ok(probs)
}

fn sample_unbounded_top_p(
    logits: &[f32],
    llguidance_bitmask: Option<&[u32]>,
    overrides: &[(usize, f32)],
    inv_t: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> Result<u32, InferError> {
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    let mut max_entry: Option<(usize, f32)> = None;
    visit_allowed_finite_logits(logits, llguidance_bitmask, overrides, |idx, val| {
        let scaled = val * inv_t;
        if scaled.is_finite() {
            if max_entry.is_none_or(|(_, m)| scaled > m) {
                max_entry = Some((idx, scaled));
            }
            candidates.push((idx, scaled));
        }
    });
    let Some((max_idx, max_l)) = max_entry else {
        return Err(InferError::InvalidArtifact(
            "numerical divergence: no finite allowed logit available after temperature scaling"
                .to_owned(),
        ));
    };

    let sum_all: f32 = candidates.iter().map(|&(_, l)| (l - max_l).exp()).sum();
    if !sum_all.is_finite() || sum_all <= 0.0 {
        let _ = draw_unit_f32(rng_state);
        return Ok(max_idx as u32);
    }

    let top_p_clamped = top_p.clamp(0.01, 1.0);
    if top_p_clamped >= 1.0 {
        let target = draw_unit_f32(rng_state) * sum_all;
        let mut acc = 0.0f32;
        for &(idx, l) in &candidates {
            acc += (l - max_l).exp();
            if acc >= target {
                return Ok(idx as u32);
            }
        }
        return Ok(candidates.last().map_or(max_idx as u32, |c| c.0 as u32));
    }

    // Progressive O(V) partial selection: expand top-k window (64, 256, 1024, ...) until nucleus mass >= top_p.
    let mut cursor = 0usize;
    let mut cum = 0.0f32;
    let mut k = 64usize;
    while cursor < candidates.len() {
        let rem = candidates.len() - cursor;
        let take = k.min(rem);
        if take < rem {
            candidates[cursor..].select_nth_unstable_by(take - 1, cmp_candidate_desc);
        }
        candidates[cursor..cursor + take].sort_unstable_by(cmp_candidate_desc);
        let mut reached = false;
        for i in 0..take {
            cum += (candidates[cursor + i].1 - max_l).exp() / sum_all;
            if cum >= top_p_clamped {
                candidates.truncate(cursor + i + 1);
                reached = true;
                break;
            }
        }
        if reached {
            break;
        }
        cursor += take;
        k = k.saturating_mul(4);
    }

    let probs: Vec<(usize, f32)> = candidates
        .into_iter()
        .map(|(idx, l)| (idx, (l - max_l).exp() / sum_all))
        .collect();
    draw_from_probs(&probs, rng_state, &mut probs.iter().map(|p| p.1).sum())
}

fn normalize_and_apply_min_p(probs: &mut Vec<(usize, f32)>, min_p: f32) {
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    if !sum.is_finite() || sum <= 0.0 {
        probs.truncate(1);
        if let Some(first) = probs.first_mut() {
            first.1 = 1.0;
        }
        return;
    }
    for p in probs.iter_mut() {
        p.1 /= sum;
    }
    if min_p > 0.0 {
        let max_p = probs.first().map_or(0.0, |p| p.1);
        let threshold = max_p * min_p.clamp(0.0, 1.0);
        let keep = probs
            .iter()
            .take_while(|p| p.1 >= threshold)
            .count()
            .max(1);
        probs.truncate(keep);
        renormalize_probs(probs);
    }
}

fn renormalize_probs(probs: &mut [(usize, f32)]) {
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            p.1 /= sum;
        }
    }
}

fn apply_top_p_and_draw(
    probs: &mut Vec<(usize, f32)>,
    top_p: f32,
    rng_state: &mut u64,
) -> Result<u32, InferError> {
    let top_p_clamped = top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for p in probs.iter() {
        cum += p.1;
        keep += 1;
        if cum >= top_p_clamped {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let mut renorm: f32 = probs.iter().map(|p| p.1).sum();
    draw_from_probs(probs, rng_state, &mut renorm)
}

fn draw_from_probs(
    probs: &[(usize, f32)],
    rng_state: &mut u64,
    renorm: &mut f32,
) -> Result<u32, InferError> {
    if !renorm.is_finite() || *renorm <= 0.0 {
        let _ = draw_unit_f32(rng_state);
        return Ok(probs.first().map_or(0, |p| p.0 as u32));
    }
    let target = draw_unit_f32(rng_state) * *renorm;
    let mut acc = 0.0f32;
    for (idx, p) in probs {
        acc += *p;
        if acc >= target {
            return Ok(*idx as u32);
        }
    }
    Ok(probs.last().map_or(0, |p| p.0 as u32))
}

#[inline]
fn draw_unit_f32(rng_state: &mut u64) -> f32 {
    if *rng_state == 0 {
        *rng_state = 1;
    }
    *rng_state ^= *rng_state >> 12;
    *rng_state ^= *rng_state << 25;
    *rng_state ^= *rng_state >> 27;
    ((*rng_state).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u64 << 24) as f32)
}
