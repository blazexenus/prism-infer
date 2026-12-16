//! Physical KV layout slot-budget resolution for MetalCausalGraph multi-slot pools.

use prism_protocol::KvCacheDtype;

use crate::placement::config::ModelArchConfig;

use super::super::types::{CausalLayer, LayerAttention};

pub(super) const fn metal_kv_physical_bytes_layout(kv_cache_dtype: KvCacheDtype) -> (u64, u64) {
    match kv_cache_dtype {
        KvCacheDtype::Fp16 => (2, 0),
        KvCacheDtype::Fp8 => (1, 0),
        KvCacheDtype::Int8 => (1, 2),
    }
}

pub(super) fn resolve_metal_kv_slot_count(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    kv_cache_dtype: KvCacheDtype,
    max_seq_len: usize,
    safe_budget: u64,
    slots_compatible: bool,
) -> u32 {
    if !slots_compatible || safe_budget == 0 {
        return 1;
    }
    let eff_max_seq = max_seq_len.max(1) as u64;
    let (elem_bytes, scale_bytes_per_head) = metal_kv_physical_bytes_layout(kv_cache_dtype);
    let mut per_slot_kv_bytes: u64 = 0;
    for (idx, l) in layers.iter().enumerate() {
        if let LayerAttention::FullAttn(attn) = &l.attn
            && attn.kv_source_layer.is_none()
        {
            let sw = if arch.is_sliding_attention_layer(idx) {
                arch.sliding_window.unwrap_or(0)
            } else {
                0
            };
            let cap = if sw > 0 {
                (sw as u64).saturating_add(512).min(eff_max_seq)
            } else {
                eff_max_seq
            };
            let kvh = attn.num_kv_heads as u64;
            let hd = attn.head_dim as u64;
            let per_tok = 2u64
                .saturating_mul(kvh)
                .saturating_mul(hd.saturating_mul(elem_bytes).saturating_add(scale_bytes_per_head));
            per_slot_kv_bytes = per_slot_kv_bytes.saturating_add(cap.saturating_mul(per_tok));
        }
    }
    if per_slot_kv_bytes == 0 {
        1
    } else if per_slot_kv_bytes.saturating_mul(4) <= safe_budget.saturating_mul(15) / 100 {
        4
    } else if per_slot_kv_bytes.saturating_mul(2) <= safe_budget.saturating_mul(25) / 100 {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use prism_protocol::KvCacheDtype;

    use super::{metal_kv_physical_bytes_layout, resolve_metal_kv_slot_count};
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::types::{
        CausalLayer, DenseMlp, FullAttnLayer, LayerAttention, MlpBlock,
    };
    use crate::runtime::linear::{LinearLayer, LinearStorage};

    #[test]
    fn kv_cache_dtype_slot_sizing_respects_physical_layout_and_25pct_budget() {
        assert_eq!(metal_kv_physical_bytes_layout(KvCacheDtype::Fp8), (1, 0));
        assert_eq!(metal_kv_physical_bytes_layout(KvCacheDtype::Int8), (1, 2));
        assert_eq!(metal_kv_physical_bytes_layout(KvCacheDtype::Fp16), (2, 0));

        let dummy_lin = || LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; 4],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        let layer = CausalLayer {
            input_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            skip_mlp: false,
            gemma4_ple: None,
            attn: LayerAttention::FullAttn(FullAttnLayer {
                q_proj: dummy_lin(),
                k_proj: Some(dummy_lin()),
                v_proj: Some(dummy_lin()),
                o_proj: dummy_lin(),
                q_norm: None,
                k_norm: None,
                attn_sinks: None,
                qsa_indexer: None,
                kv_source_layer: None,
                num_kv_heads: 4,
                head_dim: 128,
                rotary_dim: 128,
                is_nope: false,
                is_sliding: false,
                sliding_window: None,
                attn_output_gate: false,
                rope_theta: 10_000.0,
                rope_scale: 1.0,
            }),
            mlp: MlpBlock::Dense(DenseMlp {
                gate_proj: dummy_lin(),
                up_proj: dummy_lin(),
                down_proj: dummy_lin(),
            }),
        };
        let layers = [layer];
        let arch = ModelArchConfig::default();
        let max_seq = 1000usize;
        let budget = 10_000_000_u64;
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp8, max_seq, budget, true),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, max_seq, budget, true),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp16, max_seq, budget, true),
            1
        );
        assert_eq!(
            resolve_metal_kv_slot_count(
                &arch,
                &layers,
                KvCacheDtype::Fp16,
                max_seq,
                16_384_000,
                true,
            ),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(
                &arch,
                &layers,
                KvCacheDtype::Fp8,
                max_seq,
                budget,
                false,
            ),
            1
        );
    }
}
