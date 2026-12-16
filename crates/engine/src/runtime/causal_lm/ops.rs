//! Elementwise activations, Q-gate splitting, and partial/scaled RoPE helpers.

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;

use super::types::RopeLayerSpec;

#[inline]
pub(super) fn safe_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(super) fn safe_silu(x: f32) -> f32 {
    x * safe_sigmoid(x)
}

#[inline]
pub(super) fn safe_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
pub(super) fn is_geglu_act(hidden_act: &str) -> bool {
    matches!(
        hidden_act.to_ascii_lowercase().as_str(),
        "gelu_pytorch_tanh" | "gelu" | "gelu_new" | "gelu_fast"
    )
}

pub(super) fn apply_mlp_act_mul(
    device: &HalDevice,
    is_geglu: bool,
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    if !is_geglu {
        return Ok(device.silu_mul_f32(gate, up, out)?);
    }
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let inner = 0.797_884_6_f32 * (g + 0.044715_f32 * g * g * g);
        *o = 0.5 * g * (1.0 + inner.tanh()) * u;
    }
    Ok(())
}

pub(super) fn apply_mlp_act_mul_gpt_oss(
    limit: f32,
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
) {
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let gc = g.min(limit);
        let uc = u.clamp(-limit, limit) + 1.0;
        let act = gc * safe_sigmoid(1.702_f32 * gc);
        *o = act * uc;
    }
}

pub(super) fn apply_mlp_act_mul_clamped(
    device: &HalDevice,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    let Some(limit) = swiglu_limit.filter(|&l| l.is_finite() && l > 0.0) else {
        return apply_mlp_act_mul(device, is_geglu, gate, up, out);
    };
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let gc = g.min(limit);
        let uc = u.clamp(-limit, limit);
        let act = if is_geglu {
            let inner = 0.797_884_6_f32 * (gc + 0.044715_f32 * gc * gc * gc);
            0.5 * gc * (1.0 + inner.tanh())
        } else {
            safe_silu(gc)
        };
        *o = act * uc;
    }
    Ok(())
}

pub(super) fn split_q_and_gate(
    q_raw: &[f32],
    num_heads: usize,
    head_dim: usize,
    q_out: &mut [f32],
    gate_out: &mut [f32],
) {
    for hd in 0..num_heads {
        let src = &q_raw[hd * head_dim * 2..(hd + 1) * head_dim * 2];
        q_out[hd * head_dim..(hd + 1) * head_dim].copy_from_slice(&src[..head_dim]);
        gate_out[hd * head_dim..(hd + 1) * head_dim].copy_from_slice(&src[head_dim..]);
    }
}

pub(super) fn apply_partial_rope_f32(
    device: &HalDevice,
    arch: &ModelArchConfig,
    num_heads: usize,
    pos: usize,
    spec: RopeLayerSpec,
    qk: &mut [f32],
) -> Result<(), InferError> {
    let head_dim = spec.head_dim;
    let rdim = spec.rotary_dim.min(head_dim & !1);
    if rdim == 0 {
        return Ok(());
    }
    let is_plain_neox = !arch.rope_interleaved
        && rdim == head_dim
        && (spec.scale - 1.0).abs() <= 1e-6
        && (arch.rope_attn_factor() - 1.0).abs() <= 1e-6
        && arch
            .rope_type
            .as_deref()
            .is_none_or(|rt| rt.eq_ignore_ascii_case("default"));
    if is_plain_neox {
        return Ok(device.rope_f32(num_heads, head_dim, pos, spec.theta, qk)?);
    }

    let half = rdim / 2;
    let (inv_freqs, mscale) = if spec.is_sliding {
        let theta_f = f64::from(if spec.theta.is_finite() && spec.theta > 0.0 {
            spec.theta
        } else {
            10_000.0
        });
        let freqs = (0..half)
            .map(|i| 1.0 / theta_f.powf((2 * i) as f64 / rdim as f64))
            .collect();
        (freqs, 1.0_f32)
    } else {
        arch.compute_rope_inv_freqs(
            rdim,
            head_dim,
            Some(spec.theta),
            arch.max_position_embeddings.max(pos + 1),
        )
    };
    let pos_f = pos as f64;
    let interleaved = arch.rope_interleaved;
    for h in 0..num_heads {
        let head = &mut qk[h * head_dim..(h + 1) * head_dim];
        for (i, &freq) in inv_freqs.iter().enumerate().take(half) {
            let (s, c) = (pos_f * freq).sin_cos();
            let (c, s) = ((c as f32) * mscale, (s as f32) * mscale);
            if interleaved {
                let idx0 = 2 * i;
                let idx1 = idx0 + 1;
                let x0 = head[idx0];
                let x1 = head[idx1];
                head[idx0] = x0 * c - x1 * s;
                head[idx1] = x0 * s + x1 * c;
            } else {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

pub(super) fn layer_rotary_dim(arch: &ModelArchConfig, is_sliding: bool, head_dim: usize) -> usize {
    if is_sliding && arch.is_gemma4 {
        return head_dim & !1;
    }
    if head_dim == arch.head_dim {
        return arch.rotary_dim();
    }
    let factor = if arch.partial_rotary_factor.is_finite() && arch.partial_rotary_factor > 0.0 {
        arch.partial_rotary_factor.min(1.0)
    } else {
        1.0
    };
    let raw = ((head_dim as f32) * factor).round() as usize;
    (raw & !1).min(head_dim & !1)
}

pub(super) fn layer_rope_params(arch: &ModelArchConfig, is_sliding: bool) -> (f32, f32) {
    if is_sliding {
        (arch.rope_local_base_freq.unwrap_or(arch.rope_theta), 1.0)
    } else {
        let rt = arch.rope_type.as_deref().unwrap_or("default");
        let is_scaled = rt.eq_ignore_ascii_case("linear")
            || rt.eq_ignore_ascii_case("yarn")
            || rt.eq_ignore_ascii_case("dynamic")
            || rt.eq_ignore_ascii_case("llama3")
            || rt.eq_ignore_ascii_case("proportional");
        let scale = if is_scaled {
            if let Some(factor) = arch
                .rope_scaling_factor
                .filter(|v| v.is_finite() && *v > 0.0)
            {
                factor
            } else if let Some(orig) = arch
                .rope_original_max_position_embeddings
                .or(arch.rope_orig_max_pos)
                .filter(|&v| v > 0)
                && arch.max_position_embeddings > orig
            {
                (arch.max_position_embeddings as f32 / orig as f32).max(1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };
        (arch.rope_theta, scale)
    }
}

/// Numerically stable Attention Sink softmax matching OpenAI `gpt-oss`.
///
/// Includes `exp(sink_logit - max_val)` in the softmax denominator without allocating
/// any value mass to the sink, so `scores` sums to `<= 1.0` (strictly `< 1.0` when sink mass > 0).
pub(crate) fn attn_softmax_with_sink(scores: &mut [f32], sink_logit: f32) {
    if scores.is_empty() {
        return;
    }
    let mut max_val = sink_logit;
    for &s in scores.iter() {
        if s > max_val {
            max_val = s;
        }
    }
    if !max_val.is_finite() {
        if max_val == f32::INFINITY && sink_logit != f32::INFINITY {
            let inf_count = scores.iter().filter(|&&s| s == f32::INFINITY).count();
            let p = if inf_count > 0 {
                1.0 / (inf_count as f32)
            } else {
                0.0
            };
            for s in scores.iter_mut() {
                *s = if *s == f32::INFINITY { p } else { 0.0 };
            }
        } else {
            scores.fill(0.0);
        }
        return;
    }

    let mut denom = (sink_logit - max_val).exp();
    for s in scores.iter_mut() {
        let e = (*s - max_val).exp();
        *s = e;
        denom += e;
    }
    let inv_denom = if denom > 0.0 && denom.is_finite() {
        1.0 / denom
    } else {
        0.0
    };
    for s in scores.iter_mut() {
        *s *= inv_denom;
    }
}

/// Computes Llama-4 iRoPE position-dependent attention temperature scale:
/// `1.0 + attn_scale * ln(floor((pos + 1) / floor_scale) + 1)`.
#[must_use]
pub(crate) fn compute_irope_temperature_scale(
    pos: usize,
    floor_scale: f32,
    attn_scale: f32,
) -> f32 {
    if !floor_scale.is_finite()
        || floor_scale <= 0.0
        || !attn_scale.is_finite()
        || attn_scale == 0.0
    {
        return 1.0;
    }
    let pos_plus_one = (pos as f64) + 1.0;
    let bucket = (pos_plus_one / f64::from(floor_scale)).floor().max(0.0);
    (1.0 + f64::from(attn_scale) * bucket.ln_1p()) as f32
}

/// Applies layer RoPE via [`apply_partial_rope_f32`], skipping NoPE layers when `is_nope == true`.
pub(super) fn apply_layer_rope_if_enabled(
    device: &HalDevice,
    arch: &ModelArchConfig,
    num_heads: usize,
    pos: usize,
    spec: RopeLayerSpec,
    is_nope: bool,
    qk: &mut [f32],
) -> Result<(), InferError> {
    if is_nope {
        return Ok(());
    }
    apply_partial_rope_f32(device, arch, num_heads, pos, spec, qk)
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;

    use super::{
        RopeLayerSpec, apply_layer_rope_if_enabled, attn_softmax_with_sink,
        compute_irope_temperature_scale,
    };

    #[test]
    fn attn_softmax_with_sink_satisfies_invariants_across_sink_extremes() {
        let mut normal = [1.0f32, 2.0, 0.5];
        attn_softmax_with_sink(&mut normal, 1.5);
        let sum: f32 = normal.iter().sum();
        assert!(sum > 0.0 && sum < 1.0, "expected 0 < sum < 1, got {sum}");
        assert!(normal.iter().all(|v| v.is_finite() && *v >= 0.0));

        let mut huge_sink = [1.0f32, 2.0, -3.0];
        attn_softmax_with_sink(&mut huge_sink, 10_000.0);
        let huge_sum: f32 = huge_sink.iter().sum();
        assert!(huge_sink.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(huge_sum < 1e-6, "huge sink should absorb mass, got {huge_sum}");

        let mut extreme_sink = [1e30_f32, 1e30_f32];
        attn_softmax_with_sink(&mut extreme_sink, 1e30_f32);
        let ext_sum: f32 = extreme_sink.iter().sum();
        assert!(extreme_sink.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((ext_sum - 2.0 / 3.0).abs() < 1e-5, "got {ext_sum}");

        let mut tiny_sink = [0.0f32, 1.0];
        attn_softmax_with_sink(&mut tiny_sink, -10_000.0);
        let tiny_sum: f32 = tiny_sink.iter().sum();
        assert!(tiny_sink.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((tiny_sum - 1.0).abs() < 1e-6);

        let mut neg_extreme = [-1e30_f32, -1e30_f32];
        attn_softmax_with_sink(&mut neg_extreme, -1e30_f32);
        assert!(neg_extreme.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((neg_extreme.iter().sum::<f32>() - 2.0 / 3.0).abs() < 1e-5);

        let mut inf_sink = [1.0f32, 2.0];
        attn_softmax_with_sink(&mut inf_sink, f32::INFINITY);
        assert_eq!(inf_sink, [0.0, 0.0]);

        let mut empty: [f32; 0] = [];
        attn_softmax_with_sink(&mut empty, 5.0);
    }

    #[test]
    fn compute_irope_temperature_scale_matches_llama4_schedule() {
        assert!((compute_irope_temperature_scale(0, 8192.0, 0.1) - 1.0).abs() < 1e-6);
        assert!((compute_irope_temperature_scale(8190, 8192.0, 0.1) - 1.0).abs() < 1e-6);

        let s1 = compute_irope_temperature_scale(8191, 8192.0, 0.1);
        let expected_s1 = 1.0 + 0.1 * 2.0_f32.ln();
        assert!((s1 - expected_s1).abs() < 1e-6, "got {s1}, expected {expected_s1}");

        let s2 = compute_irope_temperature_scale(16383, 8192.0, 0.1);
        let expected_s2 = 1.0 + 0.1 * 3.0_f32.ln();
        assert!((s2 - expected_s2).abs() < 1e-6, "got {s2}, expected {expected_s2}");
        assert!(s2 > s1);

        assert!((compute_irope_temperature_scale(500, 0.0, 0.1) - 1.0).abs() < 1e-6);
        assert!((compute_irope_temperature_scale(500, 8192.0, 0.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn apply_layer_rope_if_enabled_skips_nope_and_rotates_rope() -> Result<(), InferError> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            head_dim: 4,
            partial_rotary_factor: 1.0,
            rope_theta: 10_000.0,
            ..ModelArchConfig::default()
        };
        let spec = RopeLayerSpec {
            head_dim: 4,
            rotary_dim: 4,
            theta: 10_000.0,
            scale: 1.0,
            is_sliding: false,
        };
        let orig = [1.0f32, 2.0, 3.0, 4.0];

        let mut nope_qk = orig;
        apply_layer_rope_if_enabled(&dev, &arch, 1, 5, spec, true, &mut nope_qk)?;
        assert_eq!(nope_qk, orig);

        let mut rope_qk = orig;
        apply_layer_rope_if_enabled(&dev, &arch, 1, 5, spec, false, &mut rope_qk)?;
        assert_ne!(rope_qk, orig);
        let norm_orig: f32 = orig.iter().map(|x| x * x).sum();
        let norm_rot: f32 = rope_qk.iter().map(|x| x * x).sum();
        assert!((norm_orig - norm_rot).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn apply_layer_rope_if_enabled_dynamic_rope_uses_coherent_context_basis()
    -> Result<(), InferError> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            head_dim: 4,
            partial_rotary_factor: 1.0,
            max_position_embeddings: 64,
            rope_theta: 10_000.0,
            rope_type: Some("dynamic".to_owned()),
            rope_scaling_factor: Some(2.0),
            rope_original_max_position_embeddings: Some(32),
            ..ModelArchConfig::default()
        };
        let spec = RopeLayerSpec {
            head_dim: 4,
            rotary_dim: 4,
            theta: 10_000.0,
            scale: 2.0,
            is_sliding: false,
        };
        let (expected_freqs, mscale) = arch.compute_rope_inv_freqs(4, 4, Some(10_000.0), 64);
        let orig = [1.0f32, 0.5, -0.5, 2.0];
        for pos in [5usize, 40usize] {
            let mut got = orig;
            apply_layer_rope_if_enabled(&dev, &arch, 1, pos, spec, false, &mut got)?;
            let mut expected = orig;
            for (i, &freq) in expected_freqs.iter().enumerate().take(2) {
                let (s, c) = ((pos as f64) * freq).sin_cos();
                let (c, s) = ((c as f32) * mscale, (s as f32) * mscale);
                let x0 = expected[i];
                let x1 = expected[i + 2];
                expected[i] = x0 * c - x1 * s;
                expected[i + 2] = x0 * s + x1 * c;
            }
            for (g, e) in got.iter().zip(expected.iter()) {
                assert!((g - e).abs() < 1e-6, "pos={pos}: got={g}, expected={e}");
            }
        }
        Ok(())
    }
}
