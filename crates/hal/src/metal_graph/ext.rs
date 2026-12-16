//! Phase 2A HAL Graph extensions: GGML/FP8/NVFP4 slot packing, general Sparse MoE validation,
//! and GPU RoPE scaling table validation.

use std::ptr;

use crate::HalError;
use crate::ggml_quant::GgmlQuantKind;

use super::{
    MAX_ATTN_HEAD_DIM, MetalGemma4MoeRef, MetalGraphConfig, MetalGraphLayerRef, MetalLayerKindRef,
    SLOT_DOWN, SLOT_GATE, SLOT_UP,
};

pub const METAL_QUANT_W8: u32 = 0;
pub const METAL_QUANT_W4_HADAMARD_128: u32 = 1;
pub const METAL_QUANT_FP8_E4M3: u32 = 2;
pub const METAL_QUANT_FP8_UE8M0: u32 = 3;
pub const METAL_QUANT_NVFP4_E2M1: u32 = 4;
pub const METAL_QUANT_GGML: u32 = 5;

pub const METAL_MOE_NONE: u32 = 0;
pub const METAL_MOE_GEMMA4_PARALLEL: u32 = 1;
pub const METAL_MOE_SPARSE_SOFTMAX: u32 = 2;
pub const METAL_MOE_SIGMOID_BIAS_NOAUX_TC: u32 = 3;
pub const METAL_MOE_SQRTSOFTPLUS: u32 = 4;

pub const METAL_SLOT_QUANT_VALID: u32 = 0x8000_0000;

#[must_use]
pub const fn pack_slot_quant(quant_mode: u32, ggml_type_id: u32) -> u32 {
    METAL_SLOT_QUANT_VALID | (quant_mode & 0xFF) | ((ggml_type_id & 0xFF) << 8)
}

pub(super) fn validate_quant_slices(
    w_len: usize,
    s_len: usize,
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
    packed_nibbles: bool,
    label: &str,
) -> Result<(), HalError> {
    let groups = in_dim.div_ceil(group_size);
    let need_s = out_dim.saturating_mul(groups);
    let row_w = if packed_nibbles {
        in_dim.div_ceil(2)
    } else {
        in_dim
    };
    let need_w = out_dim.saturating_mul(row_w);
    if w_len < need_w || s_len < need_s {
        return Err(HalError::InvalidArgument(format!(
            "metal graph {label} buffer length mismatch"
        )));
    }
    Ok(())
}

pub(super) fn validate_ggml_slice(
    w_len: usize,
    out_dim: usize,
    in_dim: usize,
    kind: GgmlQuantKind,
    label: &str,
) -> Result<(), HalError> {
    let rb = kind.row_bytes(in_dim)?;
    let need = out_dim
        .checked_mul(rb)
        .ok_or_else(|| HalError::InvalidArgument(format!("metal graph {label} size overflow")))?;
    if w_len < need {
        return Err(HalError::InvalidArgument(format!(
            "metal graph {label} GGML buffer length {w_len} < expected {need}"
        )));
    }
    Ok(())
}

pub(super) fn resolve_moe_quant(moe: &MetalGemma4MoeRef<'_>) -> Result<(u32, u32, u32), HalError> {
    let eff_mode = if moe.quant_mode == METAL_QUANT_W8 && moe.is_w4 {
        METAL_QUANT_W4_HADAMARD_128
    } else {
        moe.quant_mode
    };
    if eff_mode > METAL_QUANT_GGML {
        return Err(HalError::InvalidArgument(format!(
            "metal graph invalid MoE quant_mode: {eff_mode}"
        )));
    }
    if eff_mode == METAL_QUANT_GGML {
        let gu_kind = moe.ggml_type.ok_or_else(|| {
            HalError::InvalidArgument(
                "metal graph MoE with METAL_QUANT_GGML requires ggml_type".to_owned(),
            )
        })?;
        let dn_kind = moe.down_ggml_type.unwrap_or(gu_kind);
        let gu_id = gu_kind.ggml_type_id();
        let dn_pack = pack_slot_quant(METAL_QUANT_GGML, dn_kind.ggml_type_id());
        return Ok((eff_mode, gu_id, dn_pack));
    }
    Ok((eff_mode, 0, pack_slot_quant(eff_mode, 0)))
}

pub(super) fn validate_phase2a_cfg(
    cfg: &MetalGraphConfig<'_>,
    layers: &[MetalGraphLayerRef<'_>],
) -> Result<(), HalError> {
    if cfg.moe_mode > METAL_MOE_SQRTSOFTPLUS {
        return Err(HalError::InvalidArgument(format!(
            "metal graph invalid moe_mode: {}",
            cfg.moe_mode
        )));
    }
    if !cfg.swiglu_limit.is_finite() || !cfg.rope_attn_factor.is_finite() {
        return Err(HalError::InvalidArgument(
            "metal graph non-finite swiglu_limit or rope_attn_factor".to_owned(),
        ));
    }
    for (name, tbl) in [
        ("rope_inv_freq_global", cfg.rope_inv_freq_global),
        ("rope_inv_freq_local", cfg.rope_inv_freq_local),
    ] {
        if let Some(vals) = tbl
            && (vals.is_empty() || !vals.iter().all(|v| v.is_finite()))
        {
            return Err(HalError::InvalidArgument(format!(
                "metal graph {name} must be non-empty and finite"
            )));
        }
    }
    if let (Some(g), Some(l)) = (cfg.rope_inv_freq_global, cfg.rope_inv_freq_local)
        && g.len() != l.len()
    {
        return Err(HalError::InvalidArgument(format!(
            "metal graph rope_inv_freq_global len {} != local len {}",
            g.len(),
            l.len()
        )));
    }
    let table_len = cfg
        .rope_inv_freq_global
        .or(cfg.rope_inv_freq_local)
        .map_or(0, <[f32]>::len);
    if table_len > 0 {
        for layer in layers {
            if let MetalLayerKindRef::FullAttention {
                sliding_window,
                head_dim,
                partial_rotary_dim,
                ..
            } = layer.kind
            {
                let eff_hd = if head_dim > 0 {
                    head_dim as usize
                } else {
                    cfg.head_dim
                };
                if eff_hd > MAX_ATTN_HEAD_DIM {
                    continue;
                }
                let eff_rot = match partial_rotary_dim {
                    Some(super::METAL_PARTIAL_ROTARY_NOPE) => 0,
                    Some(0) => eff_hd,
                    Some(u32::MAX) | None => match cfg.partial_rotary_dim {
                        super::METAL_PARTIAL_ROTARY_NOPE => 0,
                        0 => eff_hd,
                        r => r as usize,
                    },
                    Some(r) => r as usize,
                };
                let needed_half = eff_rot / 2;
                let has_table = if sliding_window > 0 {
                    cfg.rope_inv_freq_local.is_some()
                } else {
                    cfg.rope_inv_freq_global.is_some()
                };
                if has_table && table_len < needed_half {
                    return Err(HalError::InvalidArgument(format!(
                        "metal graph rope_inv_freq_len {table_len} < needed half rotary dim {needed_half}"
                    )));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn validate_phase2a_moe(
    cfg: &MetalGraphConfig<'_>,
    moe: &MetalGemma4MoeRef<'_>,
    h: usize,
) -> Result<(), HalError> {
    let ne = cfg.moe_num_experts as usize;
    let mi = cfg.moe_inter_dim as usize;
    let requires_gemma4_norms = cfg.moe_mode == METAL_MOE_GEMMA4_PARALLEL
        || (cfg.moe_mode == METAL_MOE_NONE && cfg.qwen4_hc_count == 0);
    let check_opt_f32 =
        |buf: &[f32], need: usize| (requires_gemma4_norms || !buf.is_empty()) && buf.len() < need;
    if moe.router_proj_w.len() < ne.saturating_mul(h)
        || check_opt_f32(moe.router_scale, h)
        || check_opt_f32(moe.per_expert_scale, ne)
        || check_opt_f32(moe.pre_norm_2, h)
        || check_opt_f32(moe.post_norm_1, h)
        || check_opt_f32(moe.post_norm_2, h)
        || moe.router_bias.is_some_and(|b| b.len() < ne)
        || moe.shared_expert_gate.is_some_and(|g| g.len() < h)
    {
        return Err(HalError::InvalidArgument(
            "metal graph layer moe parameter buffer too small".to_owned(),
        ));
    }
    let (eff_mode, _, _) = resolve_moe_quant(moe)?;
    if eff_mode == METAL_QUANT_GGML {
        let gu_kind = moe.ggml_type.ok_or_else(|| {
            HalError::InvalidArgument("metal graph MoE missing ggml_type".to_owned())
        })?;
        let dn_kind = moe.down_ggml_type.unwrap_or(gu_kind);
        validate_ggml_slice(
            moe.gate_up_w.len(),
            ne.saturating_mul(2usize.saturating_mul(mi)),
            h,
            gu_kind,
            "moe_gate_up",
        )?;
        validate_ggml_slice(
            moe.down_w.len(),
            ne.saturating_mul(h),
            mi,
            dn_kind,
            "moe_down",
        )?;
        return Ok(());
    }
    let packed =
        eff_mode == METAL_QUANT_W4_HADAMARD_128 || eff_mode == METAL_QUANT_NVFP4_E2M1;
    validate_quant_slices(
        moe.gate_up_w.len(),
        moe.gate_up_s.len(),
        ne.saturating_mul(2usize.saturating_mul(mi)),
        h,
        cfg.group_size,
        packed,
        "moe_gate_up",
    )?;
    validate_quant_slices(
        moe.down_w.len(),
        moe.down_s.len(),
        ne.saturating_mul(h),
        mi,
        cfg.group_size,
        packed,
        "moe_down",
    )?;
    Ok(())
}

pub(super) fn build_rope_raw_fields(
    cfg: &MetalGraphConfig<'_>,
) -> (u32, f32, *const f32, *const f32) {
    let len = cfg
        .rope_inv_freq_global
        .or(cfg.rope_inv_freq_local)
        .map_or(0, |s| s.len() as u32);
    let global_ptr = cfg
        .rope_inv_freq_global
        .map_or(ptr::null(), <[f32]>::as_ptr);
    let local_ptr = cfg
        .rope_inv_freq_local
        .map_or(ptr::null(), <[f32]>::as_ptr);
    (len, cfg.rope_attn_factor, global_ptr, local_ptr)
}

pub(super) struct MlpAndMoeRaw {
    pub gate_w: *const u8,
    pub gate_s: *const f32,
    pub up_w: *const u8,
    pub up_s: *const f32,
    pub down_w: *const u8,
    pub down_s: *const f32,
    pub moe_is_w4: u32,
    pub moe_quant_mode: u32,
    pub moe_ggml_type: u32,
    pub moe_down_quant_type: u32,
}

pub(super) fn populate_mlp_and_moe_raw(
    layer: &MetalGraphLayerRef<'_>,
    slot_quant_types: &mut [u32; 12],
    raw_mask: &mut u32,
) -> MlpAndMoeRaw {
    let mut resolve_opt = |slot: u32, w: Option<super::MetalWeightRef<'_>>| {
        if let Some(weight) = w {
            let (wp, sp, legacy_code) = weight.raw_parts();
            *raw_mask |= legacy_code << (slot * 2);
            slot_quant_types[slot as usize] = weight.slot_quant_code();
            (wp, sp)
        } else {
            (ptr::null(), ptr::null())
        }
    };
    let (gate_w, gate_s) = resolve_opt(SLOT_GATE, layer.gate);
    let (up_w, up_s) = resolve_opt(SLOT_UP, layer.up);
    let (down_w, down_s) = resolve_opt(SLOT_DOWN, layer.down);

    let (moe_is_w4, moe_quant_mode, moe_ggml_type, moe_down_quant_type) =
        if let Some(moe) = layer.gemma4_moe.as_ref() {
            if let Ok((eff_mode, gu_ggml_id, dn_pack)) = resolve_moe_quant(moe) {
                let is_w4_compat = u32::from(
                    eff_mode == METAL_QUANT_W4_HADAMARD_128 || eff_mode == METAL_QUANT_NVFP4_E2M1,
                );
                (
                    is_w4_compat,
                    pack_slot_quant(eff_mode, gu_ggml_id),
                    gu_ggml_id,
                    dn_pack,
                )
            } else {
                (u32::from(moe.is_w4), 0, 0, 0)
            }
        } else {
            (0, 0, 0, 0)
        };
    MlpAndMoeRaw {
        gate_w,
        gate_s,
        up_w,
        up_s,
        down_w,
        down_s,
        moe_is_w4,
        moe_quant_mode,
        moe_ggml_type,
        moe_down_quant_type,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_graph::{
        METAL_ACT_SWIGLU, MetalWeightRef, build_raw_layer_desc, build_raw_model_config,
        validate_graph_inputs,
    };

    fn sample_cfg<'a>(
        rope_global: Option<&'a [f32]>,
        rope_local: Option<&'a [f32]>,
    ) -> MetalGraphConfig<'a> {
        MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 32,
            wht_block_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_GGML,
            partial_rotary_dim: 0,
            attn_output_gate: 0,
            act_kind: METAL_ACT_SWIGLU,
            moe_mode: METAL_MOE_SIGMOID_BIAS_NOAUX_TC,
            swiglu_limit: 7.0,
            rope_inv_freq_global: rope_global,
            rope_inv_freq_local: rope_local,
            rope_attn_factor: 1.25,
            moe_num_experts: 4,
            moe_top_k: 2,
            moe_inter_dim: 64,
            ..Default::default()
        }
    }

    #[test]
    fn slot_quant_packing_and_phase2a_raw_abi_fields_roundtrip() {
        let packed = pack_slot_quant(METAL_QUANT_GGML, GgmlQuantKind::Mxfp4.ggml_type_id());
        assert_ne!(packed & METAL_SLOT_QUANT_VALID, 0);
        assert_eq!(packed & 0xFF, METAL_QUANT_GGML);
        assert_eq!((packed >> 8) & 0xFF, 39);

        let inv_freq = [1.0_f32; 16];
        let cfg = sample_cfg(Some(&inv_freq), Some(&inv_freq));
        let lm_bytes = vec![0u8; cfg.vocab_size * GgmlQuantKind::Q6K.block_bytes()];
        let lm = MetalWeightRef::Ggml {
            kind: GgmlQuantKind::Q6K,
            weights: &lm_bytes,
        };
        let raw_cfg = build_raw_model_config(&cfg, Some(lm));
        assert_eq!(raw_cfg.lm_head_ggml_type, 14);
        assert_eq!(raw_cfg.moe_mode, METAL_MOE_SIGMOID_BIAS_NOAUX_TC);
        assert_eq!(raw_cfg.swiglu_limit, 7.0);
        assert_eq!(raw_cfg.rope_inv_freq_len, 16);
        assert_eq!(raw_cfg.rope_attn_factor, 1.25);
        assert!(!raw_cfg.rope_inv_freq_global.is_null());
        assert!(!raw_cfg.rope_inv_freq_local.is_null());
    }

    #[test]
    fn phase2a_ggml_fp8_nvfp4_alternating_moe_and_rope_validation() {
        let inv_freq = [0.5_f32; 16];
        let cfg = sample_cfg(Some(&inv_freq), Some(&inv_freq));
        let embed = vec![0.0_f32; cfg.vocab_size * cfg.hidden_size];
        let final_norm = vec![1.0_f32; cfg.hidden_size];
        let norm = vec![1.0_f32; cfg.hidden_size];

        let q_fp8_w = vec![0u8; (4 * 32) * 64];
        let q_fp8_s = vec![1.0_f32; (4 * 32) * 2];
        let kv_nvfp4_w = vec![0u8; (2 * 32) * 32];
        let kv_nvfp4_s = vec![1.0_f32; (2 * 32) * 2];
        let o_mxfp4_w = vec![0u8; 64 * (4 * 32 / 32) * 17];
        let gate_w8_w = vec![0i8; 128 * 64];
        let gate_w8_s = vec![1.0_f32; 128 * 2];
        let down_w8_w = vec![0i8; 64 * 128];
        let down_w8_s = vec![1.0_f32; 64 * 4];

        let attn_kind = MetalLayerKindRef::FullAttention {
            q: MetalWeightRef::Fp8 {
                weights: &q_fp8_w,
                scales: &q_fp8_s,
                ue8m0: true,
            },
            q_b: None,
            k: MetalWeightRef::Nvfp4 {
                weights: &kv_nvfp4_w,
                scales: &kv_nvfp4_s,
            },
            k_b: None,
            v: MetalWeightRef::Nvfp4 {
                weights: &kv_nvfp4_w,
                scales: &kv_nvfp4_s,
            },
            v_b: None,
            o: MetalWeightRef::Ggml {
                kind: GgmlQuantKind::Mxfp4,
                weights: &o_mxfp4_w,
            },
            o_b: None,
            q_norm: None,
            k_norm: None,
            sliding_window: 0,
            num_kv_heads: 0,
            head_dim: 0,
            partial_rotary_dim: None,
            rope_theta: 0.0,
        };

        let dense_layer = MetalGraphLayerRef {
            input_norm: &norm,
            kind: attn_kind,
            post_attn_norm: &norm,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: 0,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::W8(&gate_w8_w, &gate_w8_s)),
            up: Some(MetalWeightRef::W8(&gate_w8_w, &gate_w8_s)),
            down: Some(MetalWeightRef::W8(&down_w8_w, &down_w8_s)),
            gemma4_moe: None,
            gemma4_ple: None,
        };

        let router_w = vec![0.1_f32; 4 * 64];
        let router_bias = vec![0.01_f32; 4];
        let moe_gu_w = vec![0u8; 4 * 2 * 64 * (64 / 32) * 17];
        let moe_dn_w = vec![0u8; 4 * 64 * (64 / 32) * 18];
        let moe_layer = MetalGraphLayerRef {
            input_norm: &norm,
            kind: attn_kind,
            post_attn_norm: &norm,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: 0,
            kv_source_layer: -1,
            moe_has_dense_mlp: false,
            gate: None,
            up: None,
            down: None,
            gemma4_moe: Some(MetalGemma4MoeRef {
                router_proj_w: &router_w,
                router_bias: Some(&router_bias),
                gate_up_w: &moe_gu_w,
                down_w: &moe_dn_w,
                quant_mode: METAL_QUANT_GGML,
                ggml_type: Some(GgmlQuantKind::Mxfp4),
                down_ggml_type: Some(GgmlQuantKind::Iq4Nl),
                ..Default::default()
            }),
            gemma4_ple: None,
        };

        assert!(validate_graph_inputs(&cfg, &embed, &final_norm, None, &[dense_layer, moe_layer]).is_ok());

        let raw_dense = build_raw_layer_desc(&dense_layer);
        assert_eq!(raw_dense.moe_has_dense_mlp, 1);
        assert_eq!(raw_dense.slot_quant_types[0], pack_slot_quant(METAL_QUANT_FP8_UE8M0, 0));
        assert_eq!(raw_dense.slot_quant_types[1], pack_slot_quant(METAL_QUANT_NVFP4_E2M1, 0));
        assert_eq!(raw_dense.slot_quant_types[3], pack_slot_quant(METAL_QUANT_GGML, 39));

        let raw_moe = build_raw_layer_desc(&moe_layer);
        assert_eq!(raw_moe.moe_has_dense_mlp, 0);
        assert!(raw_moe.gate_w.is_null());
        assert!(!raw_moe.moe_router_bias.is_null());
        assert_eq!(raw_moe.moe_ggml_type, 39);
        assert_eq!(raw_moe.moe_quant_mode, pack_slot_quant(METAL_QUANT_GGML, 39));
        assert_eq!(raw_moe.moe_down_quant_type, pack_slot_quant(METAL_QUANT_GGML, 20));

        // Reject mismatched global/local RoPE table lengths
        let bad_rope = MetalGraphConfig {
            rope_inv_freq_local: Some(&inv_freq[..8]),
            ..cfg
        };
        assert!(matches!(
            validate_graph_inputs(&bad_rope, &embed, &final_norm, None, &[dense_layer, moe_layer]),
            Err(HalError::InvalidArgument(_))
        ));

        // Reject sparse layer missing both dense MLP and MoE
        let mut empty_mlp = moe_layer;
        empty_mlp.gemma4_moe = None;
        assert!(matches!(
            validate_graph_inputs(&cfg, &embed, &final_norm, None, &[dense_layer, empty_mlp]),
            Err(HalError::InvalidArgument(_))
        ));

        // NoPE layers skip rope_inv_freq_len checks and reject short shared_expert_gate buffers.
        let mut nope_layer = dense_layer;
        if let MetalLayerKindRef::FullAttention {
            ref mut partial_rotary_dim,
            ..
        } = nope_layer.kind
        {
            *partial_rotary_dim = Some(crate::metal_graph::METAL_PARTIAL_ROTARY_NOPE);
        }
        let short_rope_nope_cfg = MetalGraphConfig {
            partial_rotary_dim: 32,
            rope_inv_freq_global: Some(&inv_freq[..4]),
            rope_inv_freq_local: Some(&inv_freq[..4]),
            num_layers: 1,
            ..cfg
        };
        assert!(validate_graph_inputs(&short_rope_nope_cfg, &embed, &final_norm, None, &[nope_layer]).is_ok());

        let mut short_sg_layer = moe_layer;
        let short_sg = vec![0.1_f32; 8];
        if let Some(ref mut mm) = short_sg_layer.gemma4_moe {
            mm.shared_expert_gate = Some(&short_sg);
        }
        assert!(matches!(
            validate_graph_inputs(&cfg, &embed, &final_norm, None, &[dense_layer, short_sg_layer]),
            Err(HalError::InvalidArgument(_))
        ));
    }

    #[test]
    fn phase2b_all_25_ggml_kinds_slot_packing_and_validation() {
        let new_kinds = [
            GgmlQuantKind::Q41,
            GgmlQuantKind::Q2K,
            GgmlQuantKind::Iq2Xxs,
            GgmlQuantKind::Iq2Xs,
            GgmlQuantKind::Iq3Xxs,
            GgmlQuantKind::Iq1S,
            GgmlQuantKind::Iq3S,
            GgmlQuantKind::Iq2S,
            GgmlQuantKind::Iq1M,
            GgmlQuantKind::Tq10,
            GgmlQuantKind::Tq20,
        ];
        for &kind in &new_kinds {
            let packed = pack_slot_quant(METAL_QUANT_GGML, kind.ggml_type_id());
            assert_ne!(packed & METAL_SLOT_QUANT_VALID, 0);
            assert_eq!(packed & 0xFF, METAL_QUANT_GGML);
            assert_eq!((packed >> 8) & 0xFF, kind.ggml_type_id());
            let rb = kind.row_bytes(256);
            assert!(rb.is_ok(), "row_bytes failed for {kind:?}");
            if let Ok(bytes_per_row) = rb {
                let buf = vec![0u8; 4 * bytes_per_row];
                assert!(validate_ggml_slice(buf.len(), 4, 256, kind, "slot").is_ok());
            }
        }
    }
}
