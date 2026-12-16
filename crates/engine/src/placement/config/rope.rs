use serde::Deserialize;

use super::ModelArchConfig;

#[derive(Debug, Default, Deserialize)]
pub(in crate::placement) struct RawRopeParams {
    #[serde(default)]
    pub(in crate::placement) rope_theta: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) factor: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub(in crate::placement) beta_fast: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) beta_slow: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) mscale: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) mscale_all_dim: Option<f32>,
    #[serde(default, alias = "attn_factor")]
    pub(in crate::placement) attention_factor: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) low_freq_factor: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) high_freq_factor: Option<f32>,
    #[serde(default)]
    pub(in crate::placement) rope_type: Option<String>,
    #[serde(default, rename = "type")]
    pub(in crate::placement) legacy_type: Option<String>,
    #[serde(default)]
    pub(in crate::placement) full_attention: Option<Box<RawRopeParams>>,
    #[serde(default)]
    pub(in crate::placement) sliding_attention: Option<Box<RawRopeParams>>,
}

impl RawRopeParams {
    pub(in crate::placement) fn resolved_rope_type(&self) -> Option<String> {
        self.rope_type.clone().or_else(|| self.legacy_type.clone())
    }
}

impl ModelArchConfig {
    fn resolved_orig_max_position_embeddings(&self) -> usize {
        self.rope_original_max_position_embeddings
            .or(self.rope_orig_max_pos)
            .filter(|&v| v > 0)
            .unwrap_or(self.max_position_embeddings)
            .max(1)
    }

    fn effective_rope_factor(&self) -> f64 {
        if let Some(f) = self
            .rope_scaling_factor
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            return f64::from(f).max(1.0);
        }
        if let Some(orig) = self
            .rope_original_max_position_embeddings
            .or(self.rope_orig_max_pos)
            .filter(|&v| v > 0)
            && self.max_position_embeddings > orig
        {
            return (self.max_position_embeddings as f64 / orig as f64).max(1.0);
        }
        1.0
    }

    /// Returns the RoPE attention magnitude correction factor (`attn_factor`),
    /// honoring an explicit override or computing YaRN `mscale / mscale_all_dim` when configured.
    #[must_use]
    pub fn rope_attn_factor(&self) -> f32 {
        if let Some(af) = self
            .rope_attention_factor
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            return af;
        }
        let rt = self.rope_type.as_deref().unwrap_or("default");
        if !rt.eq_ignore_ascii_case("yarn") {
            return 1.0;
        }
        let factor = self.effective_rope_factor();
        if factor <= 1.0 {
            return 1.0;
        }
        let get_mscale = |scale: f64, m: f64| -> f64 {
            if scale <= 1.0 || m <= 0.0 {
                1.0
            } else {
                0.1 * m * scale.ln() + 1.0
            }
        };
        let m = self
            .rope_mscale
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(1.0, f64::from);
        let m_all = self
            .rope_mscale_all_dim
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(0.0, f64::from);
        (get_mscale(factor, m) / get_mscale(factor, m_all)) as f32
    }

    /// Computes `(inv_freqs, attn_factor)` for `rdim` (`rdim / 2` frequency pairs) supporting
    /// `default`, `linear`, `proportional` (Gemma-4), `dynamic` (NTK), `llama3`, and `yarn`.
    pub fn compute_rope_inv_freqs(
        &self,
        rdim: usize,
        head_dim_for_proportional: usize,
        theta_override: Option<f32>,
        seq_len_hint: usize,
    ) -> (Vec<f64>, f32) {
        let half = rdim / 2;
        if half == 0 {
            return (Vec::new(), 1.0);
        }
        let base_theta = theta_override.unwrap_or(self.rope_theta);
        let mut theta = if base_theta.is_finite() && base_theta > 0.0 {
            f64::from(base_theta)
        } else {
            10_000.0
        };
        let rt = self.rope_type.as_deref().unwrap_or("default");
        let factor = self.effective_rope_factor();
        let orig_max = self.resolved_orig_max_position_embeddings() as f64;

        // Gemma-4 proportional RoPE uses full `head_dim` in the exponent denominator.
        if rt.eq_ignore_ascii_case("proportional") {
            let denom = head_dim_for_proportional.max(rdim).max(2) as f64;
            let scale = if self.rope_scaling_factor.unwrap_or(1.0) > 0.0 {
                factor
            } else {
                1.0
            };
            let freqs = (0..half)
                .map(|i| 1.0 / (theta.powf((2 * i) as f64 / denom) * scale))
                .collect();
            return (freqs, 1.0);
        }

        if rt.eq_ignore_ascii_case("dynamic")
            && factor >= 1.0
            && (seq_len_hint as f64) > orig_max
            && rdim > 2
        {
            let ratio = (factor * (seq_len_hint as f64) / orig_max) - (factor - 1.0);
            if ratio > 1.0 {
                theta *= ratio.powf(rdim as f64 / (rdim - 2) as f64);
            }
        }

        let mut inv_freqs: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / rdim as f64))
            .collect();

        if rt.eq_ignore_ascii_case("linear") && factor > 1.0 {
            for f in &mut inv_freqs {
                *f /= factor;
            }
            return (inv_freqs, self.rope_attn_factor());
        }

        if rt.eq_ignore_ascii_case("llama3") && factor > 1.0 {
            let low_factor = f64::from(self.rope_low_freq_factor.unwrap_or(1.0)).max(1e-3);
            let high_factor =
                f64::from(self.rope_high_freq_factor.unwrap_or(4.0)).max(low_factor + 1e-3);
            let low_wavelen = orig_max / low_factor;
            let high_wavelen = orig_max / high_factor;
            for f in &mut inv_freqs {
                let wavelen = (2.0 * std::f64::consts::PI) / (*f).max(1e-18);
                if wavelen > low_wavelen {
                    *f /= factor;
                } else if wavelen > high_wavelen {
                    let smooth = (orig_max / wavelen - low_factor) / (high_factor - low_factor);
                    *f = (1.0 - smooth) * (*f / factor) + smooth * (*f);
                }
            }
            return (inv_freqs, self.rope_attn_factor());
        }

        if rt.eq_ignore_ascii_case("yarn") && factor > 1.0 {
            let beta_fast = f64::from(self.rope_beta_fast.unwrap_or(32.0));
            let beta_slow = f64::from(self.rope_beta_slow.unwrap_or(1.0));
            if theta > 1.0 {
                let find_corr_dim = |rotations: f64| -> f64 {
                    (rdim as f64 * (orig_max / (rotations * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let low = find_corr_dim(beta_fast).floor().max(0.0);
                let high = find_corr_dim(beta_slow)
                    .ceil()
                    .min(rdim.saturating_sub(1) as f64)
                    .max(low);
                let denom = if (high - low).abs() < 1e-6 {
                    1e-3
                } else {
                    high - low
                };
                for (i, f) in inv_freqs.iter_mut().enumerate() {
                    let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
                    let interp = *f / factor;
                    *f = interp * ramp + (*f) * (1.0 - ramp);
                }
            }
            return (inv_freqs, self.rope_attn_factor());
        }

        (inv_freqs, self.rope_attn_factor())
    }

    /// Precomputes RoPE `(cos, sin)` tables of shape `[max_pos, rotary_dim() / 2]`.
    pub fn build_rope_cos_sin_cache(&self, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let rdim = self.rotary_dim();
        let half = rdim / 2;
        if max_pos == 0 || half == 0 {
            return (Vec::new(), Vec::new());
        }
        let (inv_freqs, mscale) =
            self.compute_rope_inv_freqs(rdim, self.head_dim, None, max_pos);

        let total = max_pos.saturating_mul(half);
        let mut cos_table = Vec::with_capacity(total);
        let mut sin_table = Vec::with_capacity(total);
        for pos in 0..max_pos {
            let pos_f = pos as f64;
            for &inv_freq in &inv_freqs {
                let angle = pos_f * inv_freq;
                cos_table.push((angle.cos() as f32) * mscale);
                sin_table.push((angle.sin() as f32) * mscale);
            }
        }
        (cos_table, sin_table)
    }
}
