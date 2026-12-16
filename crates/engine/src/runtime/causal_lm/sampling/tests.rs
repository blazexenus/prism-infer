use std::collections::HashSet;

use super::{
    DeviceSamplingPlan, SamplingParams, build_penalized_overrides, cmp_candidate_desc,
    draw_unit_f32, sample_logits_fused, sample_next_token,
};

fn reference_full_sort_sample(
    logits: &[f32],
    history: &[u32],
    llguidance_bitmask: Option<&[u32]>,
    plan: &DeviceSamplingPlan,
    rng_state: &mut u64,
) -> Result<u32, Box<dyn std::error::Error>> {
    let overrides = build_penalized_overrides(logits, history, plan);
    let mut ov_idx = 0usize;
    let mut adjusted = Vec::new();
    for (idx, &raw) in logits.iter().enumerate() {
        let val = if ov_idx < overrides.len() && overrides[ov_idx].0 == idx {
            let v = overrides[ov_idx].1;
            ov_idx += 1;
            v
        } else {
            raw
        };
        let allowed = llguidance_bitmask.is_none_or(|mask| {
            let w = idx / 32;
            w < mask.len() && (mask[w] & (1u32 << (idx % 32))) != 0
        });
        if allowed && val.is_finite() {
            adjusted.push((idx, val));
        }
    }
    if adjusted.is_empty() {
        return Err("no finite allowed logits".into());
    }
    if plan.is_greedy() {
        adjusted.sort_unstable_by(cmp_candidate_desc);
        return Ok(adjusted[0].0 as u32);
    }

    let inv_t = 1.0 / plan.temperature;
    let mut pairs: Vec<(usize, f32)> = adjusted
        .into_iter()
        .map(|(i, v)| (i, v * inv_t))
        .filter(|(_, v)| v.is_finite())
        .collect();
    pairs.sort_unstable_by(cmp_candidate_desc);

    let full_sum_l = pairs.first().map_or(0.0, |p| p.1);
    let full_sum: f32 = pairs.iter().map(|&(_, l)| (l - full_sum_l).exp()).sum();

    if plan.top_k > 0 && plan.top_k < pairs.len() {
        pairs.truncate(plan.top_k);
    }
    let max_l = pairs.first().map_or(0.0, |p| p.1);
    let mut probs: Vec<(usize, f32)> = if plan.top_k > 0 {
        let mut p: Vec<(usize, f32)> = pairs.into_iter().map(|(i, l)| (i, (l - max_l).exp())).collect();
        let s: f32 = p.iter().map(|x| x.1).sum();
        for x in &mut p {
            x.1 /= s;
        }
        p
    } else {
        pairs
            .into_iter()
            .map(|(i, l)| (i, (l - full_sum_l).exp() / full_sum))
            .collect()
    };

    if plan.min_p > 0.0 {
        let max_p = probs[0].1;
        let threshold = max_p * plan.min_p.clamp(0.0, 1.0);
        let keep = probs.iter().take_while(|p| p.1 >= threshold).count().max(1);
        probs.truncate(keep);
        let s: f32 = probs.iter().map(|p| p.1).sum();
        for p in &mut probs {
            p.1 /= s;
        }
    }

    let top_p = plan.top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for p in &probs {
        cum += p.1;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|p| p.1).sum();
    let target = draw_unit_f32(rng_state) * renorm;
    let mut acc = 0.0f32;
    for (idx, p) in &probs {
        acc += *p;
        if acc >= target {
            return Ok(*idx as u32);
        }
    }
    Ok(probs.last().map_or(0, |p| p.0 as u32))
}

#[test]
fn frequency_and_dedup_repetition_penalties_work_and_nan_is_rejected()
-> Result<(), Box<dyn std::error::Error>> {
    let logits = vec![2.0, 1.5, 0.0];
    let history = vec![0, 0, 0];
    let params = SamplingParams {
        temperature: 0.0,
        frequency_penalty: 0.5,
        ..Default::default()
    };
    let mut rng = 42;
    assert_eq!(sample_next_token(&logits, &history, &params, &mut rng)?, 1);

    // Repetition penalty is applied ONCE per unique token in history (2.0 / 1.2 = 1.666 > 1.5)
    let rep_params = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 1.2,
        ..Default::default()
    };
    assert_eq!(sample_next_token(&logits, &history, &rep_params, &mut rng)?, 0);

    // All-NaN logits fail fast instead of picking +NaN via total_cmp
    let nan_logits = vec![f32::NAN, f32::NAN];
    assert!(sample_next_token(&nan_logits, &[], &rep_params, &mut rng).is_err());
    Ok(())
}

#[test]
fn min_p_filters_low_probability_tail_and_renormalizes_before_top_p()
-> Result<(), Box<dyn std::error::Error>> {
    let logits = vec![5.0, 0.0, -5.0];
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.2,
        ..Default::default()
    };
    let mut rng = 7;
    for _ in 0..16 {
        assert_eq!(sample_next_token(&logits, &[], &params, &mut rng)?, 0);
    }
    Ok(())
}

#[test]
fn nan_and_inf_logits_never_poison_greedy_or_non_greedy_sampling()
-> Result<(), Box<dyn std::error::Error>> {
    let logits = vec![f32::NAN, f32::INFINITY, 1.25, f32::NEG_INFINITY, 3.5, f32::NAN];
    let mut rng = 99;

    let greedy = DeviceSamplingPlan {
        temperature: 0.0,
        ..Default::default()
    };
    assert_eq!(sample_logits_fused(&logits, &[], None, &greedy, &mut rng)?, 4);

    for (top_k, min_p, top_p) in [(2, 0.0, 0.9), (0, 0.1, 0.95), (0, 0.0, 0.95)] {
        let plan = DeviceSamplingPlan {
            temperature: 0.8,
            top_k,
            min_p,
            top_p,
            ..Default::default()
        };
        for _ in 0..16 {
            let tok = sample_logits_fused(&logits, &[], None, &plan, &mut rng)?;
            assert!(tok == 2 || tok == 4, "non-finite logit leaked token {tok}");
        }
    }

    // Mask allowing only non-finite indices [0, 1, 3] must fail cleanly
    let bad_mask = [0b001011u32];
    assert!(sample_logits_fused(&logits, &[], Some(&bad_mask), &greedy, &mut rng).is_err());
    let empty_mask: [u32; 0] = [];
    assert!(sample_logits_fused(&logits, &[], Some(&empty_mask), &greedy, &mut rng).is_err());
    Ok(())
}

#[test]
fn llguidance_bitmask_and_penalties_fused_non_greedy_sampling_is_deterministic()
-> Result<(), Box<dyn std::error::Error>> {
    let logits = vec![6.0, 4.0, 3.8, 3.5, 3.2, -2.0, 5.5];
    // Allow tokens {1, 2, 3, 4} (bitmask = 0b0001_1110 = 0x1E); disallow token 0 (6.0) and 6 (5.5).
    let mask = [0b0001_1110u32];
    let history = vec![1, 1, 2];
    let plan = DeviceSamplingPlan {
        temperature: 0.85,
        top_k: 3,
        top_p: 0.92,
        min_p: 0.08,
        repetition_penalty: 1.15,
        presence_penalty: 0.25,
        frequency_penalty: 0.3,
        seed: 1234,
    };

    let mut rng_a = 1234u64;
    let mut rng_b = 1234u64;
    let mut seen = HashSet::new();
    for _ in 0..64 {
        let a = sample_logits_fused(&logits, &history, Some(&mask), &plan, &mut rng_a)?;
        let b = sample_logits_fused(&logits, &history, Some(&mask), &plan, &mut rng_b)?;
        assert_eq!(a, b);
        assert_eq!(rng_a, rng_b);
        assert!((1..=4).contains(&a), "sampled masked-out token {a}");
        seen.insert(a);
    }
    assert!(seen.len() >= 2, "expected non-greedy diversity within allowed tokens");
    Ok(())
}

#[test]
fn large_vocab_152064_partial_selection_matches_full_sort_reference()
-> Result<(), Box<dyn std::error::Error>> {
    const VOCAB: usize = 152_064;
    let mut logits = vec![-12.0f32; VOCAB];
    for (i, slot) in logits.iter_mut().enumerate() {
        *slot = -6.0 + ((i.wrapping_mul(2654435761) % 1000) as f32) * 0.004;
    }
    // Inject peaked high-logit cluster + NaN/-Inf traps
    logits[12] = f32::NAN;
    logits[50_000] = f32::NEG_INFINITY;
    logits[152_000] = f32::INFINITY;
    let hot_tokens = [17usize, 42, 1_024, 9_999, 44_444, 88_888, 120_001, 151_999];
    for (rank, &tok) in hot_tokens.iter().enumerate() {
        logits[tok] = 9.5 - (rank as f32) * 0.45;
    }

    let history = vec![17u32, 17, 1_024, 88_888];
    let mut mask = vec![u32::MAX; VOCAB.div_ceil(32)];
    // Mask out token 17 (bit 17 of word 0) and 44_444 via llguidance bitmask
    mask[0] &= !(1u32 << 17);
    mask[44_444 / 32] &= !(1u32 << (44_444 % 32));

    let configs = [
        (
            "top_k+min_p+top_p_unmasked",
            None,
            DeviceSamplingPlan {
                temperature: 0.7,
                top_k: 40,
                min_p: 0.05,
                top_p: 0.9,
                repetition_penalty: 1.1,
                presence_penalty: 0.2,
                frequency_penalty: 0.15,
                seed: 777,
            },
        ),
        (
            "top_k+min_p+top_p_masked",
            Some(mask.as_slice()),
            DeviceSamplingPlan {
                temperature: 0.7,
                top_k: 40,
                min_p: 0.05,
                top_p: 0.9,
                repetition_penalty: 1.1,
                presence_penalty: 0.2,
                frequency_penalty: 0.15,
                seed: 777,
            },
        ),
        (
            "min_p_only_masked",
            Some(mask.as_slice()),
            DeviceSamplingPlan {
                temperature: 0.9,
                top_k: 0,
                min_p: 0.05,
                top_p: 0.9,
                repetition_penalty: 1.05,
                presence_penalty: 0.0,
                frequency_penalty: 0.1,
                seed: 888,
            },
        ),
        (
            "top_p_progressive_select",
            Some(mask.as_slice()),
            DeviceSamplingPlan {
                temperature: 0.8,
                top_k: 0,
                min_p: 0.0,
                top_p: 0.95,
                repetition_penalty: 1.1,
                presence_penalty: 0.1,
                frequency_penalty: 0.0,
                seed: 999,
            },
        ),
        (
            "greedy_masked",
            Some(mask.as_slice()),
            DeviceSamplingPlan {
                temperature: 0.0,
                top_k: 0,
                min_p: 0.0,
                top_p: 1.0,
                repetition_penalty: 1.1,
                presence_penalty: 0.0,
                frequency_penalty: 0.2,
                seed: 111,
            },
        ),
    ];

    for (label, maybe_mask, plan) in configs {
        let mut rng_fast = plan.seed;
        let mut rng_ref = plan.seed;
        for step in 0..8 {
            let got = sample_logits_fused(&logits, &history, maybe_mask, &plan, &mut rng_fast)?;
            let expected =
                reference_full_sort_sample(&logits, &history, maybe_mask, &plan, &mut rng_ref)?;
            assert_eq!(got, expected, "mismatch on {label} step {step}");
            assert_eq!(rng_fast, rng_ref, "rng drift on {label} step {step}");
        }
    }
    Ok(())
}
