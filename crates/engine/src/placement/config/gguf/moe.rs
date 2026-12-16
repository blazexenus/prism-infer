use super::{meta_f32, meta_usize};
use crate::placement::config::MoeRoutingKind;
use crate::loader::gguf::{GgufStore, GgufValue};

/// Parsed sparse MoE hyperparameters extracted from GGUF metadata and tensor keys.
pub(super) struct GgufMoeConfig {
    pub(super) moe_intermediate_size: usize,
    pub(super) shared_expert_intermediate_size: usize,
    pub(super) norm_topk_prob: bool,
    pub(super) routed_scaling_factor: f32,
    pub(super) moe_routing_kind: MoeRoutingKind,
    pub(super) router_score_func_sigmoid: bool,
    pub(super) swiglu_limit: Option<f32>,
    pub(super) decoder_sparse_step: Option<usize>,
    pub(super) mlp_only_layers: Vec<usize>,
}

/// Parses MoE expert dimensions, gating strategy, and sparse/dense layer layout from GGUF.
pub(super) fn parse_gguf_moe_config(
    store: &GgufStore,
    arch: &str,
    num_layers: usize,
    num_experts: usize,
    intermediate_size: usize,
) -> GgufMoeConfig {
    let moe_intermediate_size = store
        .metadata
        .get(&format!("{arch}.expert_feed_forward_length"))
        .and_then(GgufValue::as_usize)
        .filter(|&v| v > 0)
        .unwrap_or(intermediate_size);
    let shared_expert_count = store
        .metadata
        .get(&format!("{arch}.expert_shared_count"))
        .and_then(GgufValue::as_usize)
        .unwrap_or(0);
    let shared_expert_ffn = store
        .metadata
        .get(&format!("{arch}.expert_shared_feed_forward_length"))
        .and_then(GgufValue::as_usize)
        .unwrap_or(moe_intermediate_size);
    let shared_expert_intermediate_size = if shared_expert_count > 0 {
        shared_expert_count.saturating_mul(shared_expert_ffn)
    } else if store.tensors.contains_key("blk.0.ffn_gate_shexp.weight") {
        store
            .tensors
            .get("blk.0.ffn_gate_shexp.weight")
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(0)
    } else {
        0
    };
    let norm_topk_prob = match store.metadata.get(&format!("{arch}.expert_weights_norm")) {
        Some(GgufValue::Bool(b)) => *b,
        // DeepSeek-V2-Lite (`deepseek2` with SoftmaxTopK and no explicit override) keeps raw
        // top-k softmax probabilities unnormalized so routed experts balance with shared experts.
        _ => !arch.eq_ignore_ascii_case("deepseek2"),
    };
    let routed_scaling_factor = store
        .metadata
        .get(&format!("{arch}.expert_weights_scale"))
        .and_then(GgufValue::as_f32)
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0);
    let moe_routing_kind = resolve_gguf_moe_routing_kind(store, arch);
    let router_score_func_sigmoid = matches!(moe_routing_kind, MoeRoutingKind::SigmoidBiasNoauxTc);
    let is_gpt_oss = arch.to_ascii_lowercase().contains("gpt-oss")
        || arch.to_ascii_lowercase().contains("gpt_oss");
    let swiglu_limit = meta_f32(
        store,
        arch,
        &["swiglu_limit", "swiglu_clamp", "swiglu_clamp_exp"],
    )
    .or(is_gpt_oss.then_some(7.0));
    let decoder_sparse_step = meta_usize(store, arch, &["decoder_sparse_step", "moe_every_n_layers"]);
    let mut mlp_only_layers: Vec<usize> = store
        .metadata
        .get(&format!("{arch}.mlp_only_layers"))
        .and_then(GgufValue::as_u32_slice)
        .map(|s| s.iter().map(|&v| v as usize).collect())
        .unwrap_or_default();
    if let Some(leading_dense) =
        meta_usize(store, arch, &["leading_dense_block_count", "first_k_dense_replace"])
    {
        for idx in 0..leading_dense {
            if !mlp_only_layers.contains(&idx) {
                mlp_only_layers.push(idx);
            }
        }
    }
    if mlp_only_layers.is_empty()
        && decoder_sparse_step.is_none()
        && num_experts > 1
        && !store.tensors.is_empty()
    {
        for idx in 0..num_layers {
            let has_dense_gate = store
                .tensors
                .contains_key(&format!("blk.{idx}.ffn_gate.weight"));
            let has_moe_gate = store
                .tensors
                .contains_key(&format!("blk.{idx}.ffn_gate_inp.weight"))
                || store
                    .tensors
                    .contains_key(&format!("blk.{idx}.ffn_gate_exps.weight"))
                || store
                    .tensors
                    .contains_key(&format!("blk.{idx}.ffn_gate.0.weight"));
            if has_dense_gate && !has_moe_gate {
                mlp_only_layers.push(idx);
            }
        }
    }
    mlp_only_layers.sort_unstable();
    mlp_only_layers.dedup();

    GgufMoeConfig {
        moe_intermediate_size,
        shared_expert_intermediate_size,
        norm_topk_prob,
        routed_scaling_factor,
        moe_routing_kind,
        router_score_func_sigmoid,
        swiglu_limit,
        decoder_sparse_step,
        mlp_only_layers,
    }
}

/// Resolves the sparse MoE router scoring strategy from GGUF gating/topk metadata and tensors.
fn resolve_gguf_moe_routing_kind(store: &GgufStore, arch: &str) -> MoeRoutingKind {
    match store.metadata.get(&format!("{arch}.expert_gating_func")) {
        Some(GgufValue::U32(2) | GgufValue::I32(2)) => {
            return MoeRoutingKind::SigmoidBiasNoauxTc;
        }
        Some(GgufValue::U32(4) | GgufValue::I32(4)) => {
            return MoeRoutingKind::SqrtSoftplus;
        }
        Some(GgufValue::String(s)) => {
            if s.eq_ignore_ascii_case("sqrtsoftplus") || s.eq_ignore_ascii_case("sqrt_softplus") {
                return MoeRoutingKind::SqrtSoftplus;
            }
            if s.eq_ignore_ascii_case("sigmoid")
                || s.eq_ignore_ascii_case("sigmoid_bias")
                || s.eq_ignore_ascii_case("noaux_tc")
            {
                return MoeRoutingKind::SigmoidBiasNoauxTc;
            }
        }
        _ => {}
    }
    for key in [
        format!("{arch}.expert_topk_method"),
        format!("{arch}.topk_method"),
    ] {
        if store
            .metadata
            .get(&key)
            .and_then(GgufValue::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("noaux_tc"))
        {
            return MoeRoutingKind::SigmoidBiasNoauxTc;
        }
    }
    if store
        .tensors
        .keys()
        .any(|k| k.ends_with(".exp_probs_b.bias"))
    {
        return MoeRoutingKind::SigmoidBiasNoauxTc;
    }
    MoeRoutingKind::SoftmaxTopK
}
