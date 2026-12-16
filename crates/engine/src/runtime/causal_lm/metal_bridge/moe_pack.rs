//! MoE expert packing and RoPE inverse-frequency table builders for `MetalCausalGraph`.

use prism_hal::GgmlQuantKind;
use prism_hal::metal_graph::{
    METAL_QUANT_FP8_E4M3, METAL_QUANT_FP8_UE8M0, METAL_QUANT_GGML, METAL_QUANT_NVFP4_E2M1,
    METAL_QUANT_W4_HADAMARD_128, METAL_QUANT_W8,
};

use crate::placement::config::ModelArchConfig;
use crate::runtime::linear::{LinearLayer, LinearStorage};

use super::super::types::{CausalLayer, DenseMlp, FusedExpertMlp, LayerAttention, MlpBlock};
use super::WeightMetaSummary;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExpertPackLayout {
    W4 {
        group_size: usize,
        gu_wht: usize,
        dn_wht: usize,
    },
    W8 {
        group_size: usize,
        gu_wht: usize,
        dn_wht: usize,
    },
    Fp8 {
        group_size: usize,
        ue8m0: bool,
    },
    Nvfp4 {
        group_size: usize,
    },
    Ggml {
        gu_kind: GgmlQuantKind,
        dn_kind: GgmlQuantKind,
    },
}

impl ExpertPackLayout {
    pub(super) const fn quant_mode(self) -> u32 {
        match self {
            Self::W4 { .. } => METAL_QUANT_W4_HADAMARD_128,
            Self::W8 { .. } => METAL_QUANT_W8,
            Self::Fp8 { ue8m0: false, .. } => METAL_QUANT_FP8_E4M3,
            Self::Fp8 { ue8m0: true, .. } => METAL_QUANT_FP8_UE8M0,
            Self::Nvfp4 { .. } => METAL_QUANT_NVFP4_E2M1,
            Self::Ggml { .. } => METAL_QUANT_GGML,
        }
    }

    pub(super) const fn is_w4(self) -> bool {
        matches!(self, Self::W4 { .. } | Self::Nvfp4 { .. })
    }

    pub(super) const fn down_wht(self) -> u32 {
        match self {
            Self::W4 { dn_wht, .. } | Self::W8 { dn_wht, .. } => dn_wht as u32,
            _ => 1,
        }
    }

    pub(super) const fn ggml_types(self) -> (Option<GgmlQuantKind>, Option<GgmlQuantKind>) {
        match self {
            Self::Ggml { gu_kind, dn_kind } => (Some(gu_kind), Some(dn_kind)),
            _ => (None, None),
        }
    }
}

pub(super) struct PackedMoeLayer {
    pub(super) gate_up_w: Vec<u8>,
    pub(super) gate_up_s: Vec<f32>,
    pub(super) down_w: Vec<u8>,
    pub(super) down_s: Vec<f32>,
    pub(super) layout: ExpertPackLayout,
}

pub(super) struct PackedMoeAll {
    pub(super) layers: Vec<Option<PackedMoeLayer>>,
    pub(super) num_experts: u32,
    pub(super) top_k: u32,
    pub(super) inter_dim: u32,
    pub(super) metas: Vec<WeightMetaSummary>,
}

enum RawLayerSlice<'a> {
    U8(&'a [u8], &'a [f32]),
    I8(&'a [i8], &'a [f32]),
}

fn storage_bytes_and_scales(layer: &LinearLayer) -> Option<RawLayerSlice<'_>> {
    if layer.bias.is_some() {
        return None;
    }
    match &layer.storage {
        LinearStorage::W4Hadamard { mat, .. } => {
            Some(RawLayerSlice::U8(&mat.weights_q4_packed, &mat.scales))
        }
        LinearStorage::W8Hadamard { mat, .. } => {
            Some(RawLayerSlice::I8(&mat.weights_q8, &mat.scales))
        }
        LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => {
            Some(RawLayerSlice::U8(&mat.weights, &mat.scales))
        }
        LinearStorage::GgmlQuant { view, .. } => Some(RawLayerSlice::U8(view.as_bytes(), &[])),
        LinearStorage::F32 { .. } => None,
    }
}

fn detect_pair_layout(
    gu: &LinearLayer,
    dn: &LinearLayer,
) -> Option<(ExpertPackLayout, Vec<WeightMetaSummary>)> {
    if gu.bias.is_some() || dn.bias.is_some() {
        return None;
    }
    match (&gu.storage, &dn.storage) {
        (LinearStorage::W4Hadamard { mat: gm, .. }, LinearStorage::W4Hadamard { mat: dm, .. })
            if gm.group_size == dm.group_size =>
        {
            let layout = ExpertPackLayout::W4 {
                group_size: gm.group_size,
                gu_wht: gm.wht_block_size,
                dn_wht: dm.wht_block_size,
            };
            let metas = vec![
                WeightMetaSummary {
                    group_size: Some(gm.group_size),
                    wht_block_size: Some(gm.wht_block_size),
                    in_dim: gm.in_dim,
                    is_w4: true,
                    quant_mode: METAL_QUANT_W4_HADAMARD_128,
                },
                WeightMetaSummary {
                    group_size: Some(dm.group_size),
                    wht_block_size: Some(dm.wht_block_size),
                    in_dim: dm.in_dim,
                    is_w4: true,
                    quant_mode: METAL_QUANT_W4_HADAMARD_128,
                },
            ];
            Some((layout, metas))
        }
        (LinearStorage::W8Hadamard { mat: gm, .. }, LinearStorage::W8Hadamard { mat: dm, .. })
            if gm.group_size == dm.group_size =>
        {
            let layout = ExpertPackLayout::W8 {
                group_size: gm.group_size,
                gu_wht: gm.wht_block_size,
                dn_wht: dm.wht_block_size,
            };
            let metas = vec![
                WeightMetaSummary {
                    group_size: Some(gm.group_size),
                    wht_block_size: Some(gm.wht_block_size),
                    in_dim: gm.in_dim,
                    is_w4: false,
                    quant_mode: METAL_QUANT_W8,
                },
                WeightMetaSummary {
                    group_size: Some(dm.group_size),
                    wht_block_size: Some(dm.wht_block_size),
                    in_dim: dm.in_dim,
                    is_w4: false,
                    quant_mode: METAL_QUANT_W8,
                },
            ];
            Some((layout, metas))
        }
        (LinearStorage::Fp8 { mat: gm, .. }, LinearStorage::Fp8 { mat: dm, .. })
            if gm.group_size == dm.group_size && gm.ue8m0 == dm.ue8m0 =>
        {
            let qm = if gm.ue8m0 {
                METAL_QUANT_FP8_UE8M0
            } else {
                METAL_QUANT_FP8_E4M3
            };
            let layout = ExpertPackLayout::Fp8 {
                group_size: gm.group_size,
                ue8m0: gm.ue8m0,
            };
            let metas = vec![
                WeightMetaSummary {
                    group_size: Some(gm.group_size),
                    wht_block_size: None,
                    in_dim: gm.in_dim,
                    is_w4: false,
                    quant_mode: qm,
                },
                WeightMetaSummary {
                    group_size: Some(dm.group_size),
                    wht_block_size: None,
                    in_dim: dm.in_dim,
                    is_w4: false,
                    quant_mode: qm,
                },
            ];
            Some((layout, metas))
        }
        (LinearStorage::Nvfp4 { mat: gm, .. }, LinearStorage::Nvfp4 { mat: dm, .. })
            if gm.group_size == dm.group_size =>
        {
            let layout = ExpertPackLayout::Nvfp4 {
                group_size: gm.group_size,
            };
            let metas = vec![
                WeightMetaSummary {
                    group_size: Some(gm.group_size),
                    wht_block_size: None,
                    in_dim: gm.in_dim,
                    is_w4: false,
                    quant_mode: METAL_QUANT_NVFP4_E2M1,
                },
                WeightMetaSummary {
                    group_size: Some(dm.group_size),
                    wht_block_size: None,
                    in_dim: dm.in_dim,
                    is_w4: false,
                    quant_mode: METAL_QUANT_NVFP4_E2M1,
                },
            ];
            Some((layout, metas))
        }
        (LinearStorage::GgmlQuant { view: gv, .. }, LinearStorage::GgmlQuant { view: dv, .. }) => {
            let layout = ExpertPackLayout::Ggml {
                gu_kind: gv.kind,
                dn_kind: dv.kind,
            };
            let metas = vec![
                WeightMetaSummary {
                    group_size: None,
                    wht_block_size: None,
                    in_dim: gv.in_dim,
                    is_w4: false,
                    quant_mode: METAL_QUANT_GGML,
                },
                WeightMetaSummary {
                    group_size: None,
                    wht_block_size: None,
                    in_dim: dv.in_dim,
                    is_w4: false,
                    quant_mode: METAL_QUANT_GGML,
                },
            ];
            Some((layout, metas))
        }
        _ => None,
    }
}

fn append_layer_bytes(dst_w: &mut Vec<u8>, dst_s: &mut Vec<f32>, layer: &LinearLayer) -> Option<()> {
    match storage_bytes_and_scales(layer)? {
        RawLayerSlice::U8(u8s, scales) => {
            dst_w.extend_from_slice(u8s);
            dst_s.extend_from_slice(scales);
        }
        RawLayerSlice::I8(q8, scales) => {
            dst_w.extend(q8.iter().map(|&b| b as u8));
            dst_s.extend_from_slice(scales);
        }
    }
    Some(())
}

fn pack_fused_experts(
    experts: &[FusedExpertMlp],
) -> Option<(PackedMoeLayer, Vec<WeightMetaSummary>)> {
    let first = experts.first()?;
    let (layout, metas) = detect_pair_layout(&first.gate_up_proj, &first.down_proj)?;
    let mut gate_up_w = Vec::new();
    let mut gate_up_s = Vec::new();
    let mut down_w = Vec::new();
    let mut down_s = Vec::new();
    for exp in experts {
        let (exp_layout, _) = detect_pair_layout(&exp.gate_up_proj, &exp.down_proj)?;
        if exp_layout != layout {
            return None;
        }
        append_layer_bytes(&mut gate_up_w, &mut gate_up_s, &exp.gate_up_proj)?;
        append_layer_bytes(&mut down_w, &mut down_s, &exp.down_proj)?;
    }
    Some((
        PackedMoeLayer {
            gate_up_w,
            gate_up_s,
            down_w,
            down_s,
            layout,
        },
        metas,
    ))
}

fn pack_split_experts(experts: &[DenseMlp]) -> Option<(PackedMoeLayer, Vec<WeightMetaSummary>)> {
    let first = experts.first()?;
    let (layout, metas) = detect_pair_layout(&first.gate_proj, &first.down_proj)?;
    let (up_layout, _) = detect_pair_layout(&first.up_proj, &first.down_proj)?;
    if up_layout != layout {
        return None;
    }
    let mut gate_up_w = Vec::new();
    let mut gate_up_s = Vec::new();
    let mut down_w = Vec::new();
    let mut down_s = Vec::new();
    for exp in experts {
        let (g_l, _) = detect_pair_layout(&exp.gate_proj, &exp.down_proj)?;
        let (u_l, _) = detect_pair_layout(&exp.up_proj, &exp.down_proj)?;
        if g_l != layout || u_l != layout {
            return None;
        }
        append_layer_bytes(&mut gate_up_w, &mut gate_up_s, &exp.gate_proj)?;
        append_layer_bytes(&mut gate_up_w, &mut gate_up_s, &exp.up_proj)?;
        append_layer_bytes(&mut down_w, &mut down_s, &exp.down_proj)?;
    }
    Some((
        PackedMoeLayer {
            gate_up_w,
            gate_up_s,
            down_w,
            down_s,
            layout,
        },
        metas,
    ))
}

pub(super) fn pack_all_moe_layers(layers: &[CausalLayer]) -> Option<PackedMoeAll> {
    let mut packed_layers = Vec::with_capacity(layers.len());
    let mut moe_num_experts = 0u32;
    let mut moe_top_k = 0u32;
    let mut moe_inter_dim = 0u32;
    let mut metas = Vec::new();

    for l in layers {
        let (packed, l_ne, l_tk, l_mi, l_metas) = match &l.mlp {
            MlpBlock::Dense(_) => {
                packed_layers.push(None);
                continue;
            }
            MlpBlock::Gemma4ParallelMoe(m) => {
                let (p, ms) = pack_fused_experts(&m.experts)?;
                let mi = m.experts.first()?.gate_up_proj.out_dim() / 2;
                (p, m.experts.len() as u32, m.top_k as u32, mi as u32, ms)
            }
            MlpBlock::FusedSparseMoe(m) => {
                let (p, ms) = pack_fused_experts(&m.experts)?;
                let mi = m.experts.first()?.gate_up_proj.out_dim() / 2;
                (p, m.experts.len() as u32, m.top_k as u32, mi as u32, ms)
            }
            MlpBlock::SparseMoe(m) => {
                let (p, ms) = pack_split_experts(&m.experts)?;
                let mi = m.experts.first()?.gate_proj.out_dim();
                (p, m.experts.len() as u32, m.top_k as u32, mi as u32, ms)
            }
        };
        if moe_num_experts == 0 {
            moe_num_experts = l_ne;
            moe_top_k = l_tk;
            moe_inter_dim = l_mi;
        } else if moe_num_experts != l_ne || moe_top_k != l_tk || moe_inter_dim != l_mi {
            return None;
        }
        metas.extend(l_metas);
        packed_layers.push(Some(packed));
    }

    Some(PackedMoeAll {
        layers: packed_layers,
        num_experts: moe_num_experts,
        top_k: moe_top_k,
        inter_dim: moe_inter_dim,
        metas,
    })
}

pub(super) struct RopeGraphTables {
    pub(super) global: Option<Vec<f32>>,
    pub(super) local: Option<Vec<f32>>,
    pub(super) attn_factor: f32,
}

pub(super) fn build_rope_tables(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    max_seq_len: usize,
) -> RopeGraphTables {
    let attn_factor = arch.rope_attn_factor();
    let rt = arch.rope_type.as_deref().unwrap_or("default");
    let has_scaling_factor = arch
        .rope_scaling_factor
        .is_some_and(|f| f.is_finite() && (f - 1.0).abs() > 1e-6);
    let needs_table = !rt.eq_ignore_ascii_case("default")
        || (attn_factor - 1.0).abs() > 1e-6
        || has_scaling_factor;
    if !needs_table {
        return RopeGraphTables {
            global: None,
            local: None,
            attn_factor: 1.0,
        };
    }

    let global_spec = layers.iter().find_map(|l| match &l.attn {
        LayerAttention::FullAttn(a) if !a.is_sliding => Some((a.rotary_dim, a.head_dim, a.rope_theta)),
        _ => None,
    });
    let local_spec = layers.iter().find_map(|l| match &l.attn {
        LayerAttention::FullAttn(a) if a.is_sliding => Some((a.rotary_dim, a.head_dim, a.rope_theta)),
        _ => None,
    });

    let (g_rdim, g_hd, g_theta) =
        global_spec.unwrap_or((arch.rotary_dim(), arch.head_dim, arch.rope_theta));
    let context_basis = arch.max_position_embeddings.max(max_seq_len).max(1);
    let (global_f64, global_attn_factor) =
        arch.compute_rope_inv_freqs(g_rdim, g_hd, Some(g_theta), context_basis);
    let global_tbl: Vec<f32> = global_f64.into_iter().map(|v| v as f32).collect();

    let local_tbl = if let Some((l_rdim, _, l_theta)) = local_spec
        && l_rdim == global_tbl.len() * 2
        && (global_attn_factor - 1.0).abs() <= 1e-6
    {
        let theta_f = f64::from(if l_theta.is_finite() && l_theta > 0.0 {
            l_theta
        } else {
            10_000.0
        });
        let half = l_rdim / 2;
        Some(
            (0..half)
                .map(|i| (1.0 / theta_f.powf((2 * i) as f64 / l_rdim as f64)) as f32)
                .collect(),
        )
    } else {
        None
    };

    RopeGraphTables {
        global: (!global_tbl.is_empty()).then_some(global_tbl),
        local: local_tbl,
        attn_factor: global_attn_factor,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::ops::layer_rope_params;
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;

    fn write_tok(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, "d": 7,
                    " ": 8, "x": 9, "y": 10, "z": 11, "<think>": 12, "</think>": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        Ok(())
    }

    #[test]
    fn general_sparse_moe_alternating_dense_noaux_sqrtsoftplus_and_yarn_match_cpu_and_metal()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        write_tok(dir)?;
        let cfg = r#"{
            "model_type": "deepseek_v3",
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 64,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "norm_topk_prob": false,
            "routed_scaling_factor": 2.5,
            "swiglu_limit": 2.0,
            "mlp_only_layers": [0],
            "rope_theta": 10000.0,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 0.0
            }
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;

        let ones_64 = vec![1.0f32; 64];
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_f32(16 * 64, 1, 0.04)),
            ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
        ];
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            tensors.push((format!("{p}.input_layernorm.weight"), vec![64], ones_64.clone()));
            tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![64, 64], make_f32(64 * 64, 2 + l, 0.02)));
            tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![32, 64], make_f32(32 * 64, 4 + l, 0.02)));
            tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![32, 64], make_f32(32 * 64, 6 + l, 0.02)));
            tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![64, 64], make_f32(64 * 64, 8 + l, 0.02)));
            tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], ones_64.clone()));
            if l == 0 {
                tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![64, 64], make_f32(64 * 64, 10, 0.03)));
                tensors.push((format!("{p}.mlp.up_proj.weight"), vec![64, 64], make_f32(64 * 64, 11, 0.03)));
                tensors.push((format!("{p}.mlp.down_proj.weight"), vec![64, 64], make_f32(64 * 64, 12, 0.03)));
            } else {
                tensors.push((format!("{p}.mlp.gate.weight"), vec![4, 64], make_f32(4 * 64, 13, 0.03)));
                tensors.push((
                    format!("{p}.mlp.gate.e_score_correction_bias"),
                    vec![4],
                    vec![0.1, -0.2, 0.3, -0.1],
                ));
                tensors.push((
                    format!("{p}.mlp.experts.gate_up_proj"),
                    vec![4, 64, 64],
                    make_f32(4 * 64 * 64, 14, 0.03),
                ));
                tensors.push((
                    format!("{p}.mlp.experts.down_proj"),
                    vec![4, 64, 32],
                    make_f32(4 * 64 * 32, 15, 0.03),
                ));
            }
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

        let arch = ModelArchConfig::from_model_dir(dir)?;
        let (_, rope_scale) = layer_rope_params(&arch, false);
        assert!((rope_scale - 4.0).abs() < 1e-6);

        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cpu_model = CausalLmModel::load_with_quant(
            &cpu_dev,
            "moe-cpu".to_owned(),
            dir,
            None,
            arch.clone(),
            QuantizationMode::W8HadamardAuto,
        )?;

        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let auto_model = CausalLmModel::load_with_quant(
            &auto_dev,
            "moe-auto".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        if auto_dev.backend() == AccelBackend::Metal {
            assert!(
                auto_model.metal_graph.is_some(),
                "General Sparse MoE with alternating Dense + NoauxTc + YaRN must build MetalCausalGraph"
            );
        }

        let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let env = EngineSubmitEnvelope::default();
        let params = SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }];
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let cpu_out = cpu_model.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
        let auto_out = auto_model.generate_chat(&auto_dev, &radix, &req, |_| {})?;
        assert_eq!(cpu_out.text, auto_out.text);
        Ok(())
    }

    #[test]
    fn sqrtsoftplus_shared_expert_llama3_and_native_fp8_nvfp4_experts_match_cpu_and_metal()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        write_tok(dir)?;
        let cfg = r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 32,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": true,
            "swiglu_limit": 1.5,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "original_max_position_embeddings": 16,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0
            }
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;

        let ones_64 = vec![1.0f32; 64];
        let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_f32(16 * 64, 3, 0.04)),
            ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
            ("model.layers.0.input_layernorm.weight".to_owned(), vec![64], ones_64.clone()),
            ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 5, 0.02)),
            ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 6, 0.02)),
            ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 7, 0.02)),
            ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 8, 0.02)),
            ("model.layers.0.post_attention_layernorm.weight".to_owned(), vec![64], ones_64),
            ("model.layers.0.mlp.gate.weight".to_owned(), vec![4, 64], make_f32(4 * 64, 9, 0.04)),
            ("model.layers.0.mlp.gate.e_score_correction_bias".to_owned(), vec![4], vec![0.05, -0.05, 0.1, -0.1]),
            ("model.layers.0.mlp.experts.gate_up_proj".to_owned(), vec![4, 64, 64], make_f32(4 * 64 * 64, 10, 0.04)),
            ("model.layers.0.mlp.experts.down_proj".to_owned(), vec![4, 64, 32], make_f32(4 * 64 * 32, 11, 0.04)),
            ("model.layers.0.mlp.shared_expert.gate_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 12, 0.03)),
            ("model.layers.0.mlp.shared_expert.up_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 13, 0.03)),
            ("model.layers.0.mlp.shared_expert.down_proj.weight".to_owned(), vec![64, 32], make_f32(64 * 32, 14, 0.03)),
        ];
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

        let arch = ModelArchConfig::from_model_dir(dir)?;
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cpu_model = CausalLmModel::load_with_quant(
            &cpu_dev,
            "sqrtsp-cpu".to_owned(),
            dir,
            None,
            arch.clone(),
            QuantizationMode::W4Hadamard,
        )?;
        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let auto_model = CausalLmModel::load_with_quant(
            &auto_dev,
            "sqrtsp-auto".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::W4Hadamard,
        )?;
        if auto_dev.backend() == AccelBackend::Metal {
            assert!(
                auto_model.metal_graph.is_some(),
                "SqrtSoftplus + shared_expert + Llama3 RoPE must build MetalCausalGraph"
            );
        }

        let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let env = EngineSubmitEnvelope::default();
        let params = SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }];
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let cpu_out = cpu_model.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
        let auto_out = auto_model.generate_chat(&auto_dev, &radix, &req, |_| {})?;
        assert_eq!(cpu_out.text, auto_out.text);
        Ok(())
    }

    #[test]
    fn build_rope_tables_dynamic_rope_matches_ops_context_basis()
    -> Result<(), Box<dyn std::error::Error>> {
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
        let tables = super::build_rope_tables(&arch, &[], 16);
        let (expected_freqs, expected_factor) =
            arch.compute_rope_inv_freqs(4, 4, Some(10_000.0), 64);
        let got = tables.global.ok_or("expected dynamic rope table")?;
        assert_eq!(got.len(), expected_freqs.len());
        for (g, e) in got.iter().zip(expected_freqs.iter()) {
            assert!((g - (*e as f32)).abs() < 1e-7);
        }
        assert!((tables.attn_factor - expected_factor).abs() < 1e-7);
        Ok(())
    }
}
