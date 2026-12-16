use super::{meta_f32, meta_usize};
use crate::loader::gguf::{GgufStore, GgufValue};

/// Parsed RoPE dimensions, NeoX/interleaved layout, and scaling metadata from GGUF.
pub(super) struct GgufRopeConfig {
    pub(super) partial_rotary_factor: f32,
    pub(super) rope_interleaved: bool,
    pub(super) rope_local_base_freq: Option<f32>,
    pub(super) rope_type: Option<String>,
    pub(super) rope_scaling_factor: Option<f32>,
    pub(super) rope_orig_max_pos: Option<usize>,
    pub(super) rope_beta_fast: Option<f32>,
    pub(super) rope_beta_slow: Option<f32>,
    pub(super) rope_mscale: Option<f32>,
    pub(super) rope_mscale_all_dim: Option<f32>,
    pub(super) rope_attention_factor: Option<f32>,
    pub(super) rope_low_freq_factor: Option<f32>,
    pub(super) rope_high_freq_factor: Option<f32>,
}

/// Parses RoPE layout and YaRN/Llama3/Dynamic scaling parameters from GGUF metadata.
pub(super) fn parse_gguf_rope_config(
    store: &GgufStore,
    arch: &str,
    lower: &str,
    head_dim: usize,
) -> GgufRopeConfig {
    let mut partial_rotary_factor = store
        .metadata
        .get(&format!("{arch}.rope.dimension_count"))
        .and_then(GgufValue::as_usize)
        .filter(|&v| v > 0 && head_dim > 0)
        .map_or(1.0, |v| (v as f32 / head_dim as f32).clamp(0.0, 1.0));
    let rope_interleaved = match store.metadata.get(&format!("{arch}.rope.is_neox")) {
        Some(GgufValue::Bool(is_neox)) => !*is_neox,
        _ => matches!(
            lower,
            "llama"
                | "smollm3"
                | "mistral"
                | "mistral3"
                | "mixtral"
                | "deepseek"
                | "deepseek2"
                | "internlm2"
                | "baichuan"
                | "yi"
                | "command-r"
        ),
    };
    let rope_local_base_freq = store
        .metadata
        .get(&format!("{arch}.rope.freq_base_swa"))
        .and_then(GgufValue::as_f32)
        .filter(|&v| v > 0.0);
    let mut rope_type = store
        .metadata
        .get(&format!("{arch}.rope.scaling.type"))
        .and_then(GgufValue::as_str)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
        .map(str::to_owned);

    // Gemma-4 GGUF checkpoints encode proportional partial RoPE via `rope_freqs.weight`
    // (leading `active` entries = 1.0, trailing entries = 1e30 frequency suppression).
    if let Some(prop_factor) = detect_proportional_rope_freqs_factor(store) {
        partial_rotary_factor = prop_factor;
        if rope_type.is_none() {
            rope_type = Some("proportional".to_owned());
        }
    }
    let rope_scaling_factor = meta_f32(store, arch, &["rope.scaling.factor"]);
    let rope_orig_max_pos = meta_usize(
        store,
        arch,
        &[
            "rope.scaling.original_context_length",
            "rope.scaling.orig_ctx_len",
        ],
    );
    let rope_beta_fast = meta_f32(
        store,
        arch,
        &["rope.scaling.yarn_beta_fast", "rope.scaling.beta_fast"],
    );
    let rope_beta_slow = meta_f32(
        store,
        arch,
        &["rope.scaling.yarn_beta_slow", "rope.scaling.beta_slow"],
    );
    // llama.cpp exports `yarn_log_multiplier = 0.1 * mscale` (e.g. 0.0707 for DeepSeek-V2
    // where HF `mscale = mscale_all_dim = 0.707`). Normalize values `< 0.5` to HF convention.
    let yarn_log_mult = meta_f32(store, arch, &["rope.scaling.yarn_log_multiplier"])
        .map(|v| if v > 0.0 && v < 0.5 { v * 10.0 } else { v });
    let rope_mscale = meta_f32(store, arch, &["rope.scaling.mscale"]).or(yarn_log_mult);
    let rope_mscale_all_dim = meta_f32(
        store,
        arch,
        &[
            "rope.scaling.mscale_all_dim",
            "rope.scaling.yarn_mscale_all_dim",
        ],
    )
    .or(yarn_log_mult);
    let rope_attention_factor = meta_f32(
        store,
        arch,
        &[
            "rope.scaling.attn_factor",
            "rope.scaling.yarn_attn_factor",
            "rope.scaling.attention_factor",
        ],
    );
    let rope_low_freq_factor = meta_f32(
        store,
        arch,
        &[
            "rope.scaling.low_freq_factor",
            "rope.scaling.llama3.low_freq_factor",
        ],
    );
    let rope_high_freq_factor = meta_f32(
        store,
        arch,
        &[
            "rope.scaling.high_freq_factor",
            "rope.scaling.llama3.high_freq_factor",
        ],
    );

    GgufRopeConfig {
        partial_rotary_factor,
        rope_interleaved,
        rope_local_base_freq,
        rope_type,
        rope_scaling_factor,
        rope_orig_max_pos,
        rope_beta_fast,
        rope_beta_slow,
        rope_mscale,
        rope_mscale_all_dim,
        rope_attention_factor,
        rope_low_freq_factor,
        rope_high_freq_factor,
    }
}

/// Detects llama.cpp Gemma-4 proportional RoPE masks encoded in `rope_freqs.weight`,
/// where the leading `active` frequency factors are `~1.0` and all trailing entries
/// suppress rotation with huge divisors (`>= 1e6`, typically `1e30`).
fn detect_proportional_rope_freqs_factor(store: &GgufStore) -> Option<f32> {
    if !store.tensors.contains_key("rope_freqs.weight") {
        return None;
    }
    let (_, vals) = store.read_f32("rope_freqs.weight").ok()?;
    let n = vals.len();
    if n < 2 {
        return None;
    }
    let active = vals
        .iter()
        .take_while(|&&v| v.is_finite() && (v - 1.0).abs() < 1e-3)
        .count();
    if active == 0 || active >= n {
        return None;
    }
    let rest_suppressed = vals[active..]
        .iter()
        .all(|&v| !v.is_finite() || v >= 1e6);
    if !rest_suppressed {
        return None;
    }
    Some((active as f32 / n as f32).clamp(0.0, 1.0))
}
