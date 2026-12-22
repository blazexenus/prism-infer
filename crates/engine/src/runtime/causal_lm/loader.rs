//! SafeTensors model loader and shared GDN/attention validation helpers.

mod moe;
mod nvme_pager;

use std::path::Path;

use llguidance::toktrie::TokEnv;
use prism_hal::{GgmlQuantKind, HalDevice};
use prism_protocol::{AccelBackend, QuantizationMode};

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::placement::solver::PlacementDecision;
use crate::loader::prism_pack::PrismTensorEncoding;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;
use crate::runtime::mamba2::Mamba2Layer;
use crate::runtime::mla::loader::MlaLayer;
use crate::runtime::tokenizer::HfTokenizer;
use crate::runtime::vision_encoder::MultimodalRegistry;

use self::moe::{LoadMlpCtx, NvmeGgufExpertCollector};
use self::nvme_pager::build_nvme_expert_pager;
use super::frontier_wiring::{
    FrontierRuntimeState, load_optional_attn_sinks, try_load_qsa_indexer,
};
use super::ops::{layer_rope_params, layer_rotary_dim};
use super::qwen4::{Qwen4GatedResidual, Qwen4ModelState, Qwen4MtpHead, Qwen4PleLayer};
use super::types::{
    CausalLayer, DenseMlp, FullAttnLayer, GdnDims, GdnLayer, Gemma4PleLayer, Gemma4PleModel,
    LayerAttention, LinearSlotCounters, MlpBlock, ModelInitParts,
};

pub(super) struct LoadModelPartsInput<'a> {
    pub(super) device: &'a HalDevice,
    pub(super) model_id: String,
    pub(super) model_dir: &'a Path,
    pub(super) prism_path: Option<&'a Path>,
    pub(super) arch: ModelArchConfig,
    pub(super) tokenizer: HfTokenizer,
    pub(super) tok_env: TokEnv,
    pub(super) quant: QuantizationMode,
    pub(super) placement: &'a PlacementDecision,
}

pub(super) fn load_model_parts(inp: LoadModelPartsInput<'_>) -> Result<ModelInitParts, InferError> {
    let LoadModelPartsInput {
        device,
        model_id,
        model_dir,
        prism_path,
        arch,
        tokenizer,
        tok_env,
        quant,
        placement,
    } = inp;
    let store = if let Some(pp) = prism_path {
        SafeTensorsStore::open_file(pp)?
    } else {
        SafeTensorsStore::open_dir(model_dir)?
    };
    let prefix = detect_effective_prefix(&store, &arch);
    let unit_offset = arch.unit_offset_rmsnorm;

    let embed_tensor_name = if store.contains(&format!("{prefix}embed_tokens.weight")) {
        format!("{prefix}embed_tokens.weight")
    } else {
        format!("{prefix}embeddings.weight")
    };
    let is_qwen4_hc = arch.is_qwen4 && arch.hc_count > 1;
    let final_norm = if is_qwen4_hc {
        Vec::new()
    } else if !store.contains(&format!("{prefix}norm.weight"))
        && store.contains(&format!("{prefix}norm_f.weight"))
    {
        read_norm_weight(&store, &format!("{prefix}norm_f.weight"), unit_offset)?
    } else {
        read_norm_weight(&store, &format!("{prefix}norm.weight"), unit_offset)?
    };

    let gemma4_ple = if arch.is_gemma4
        && arch.hidden_size_per_layer_input > 0
        && store.contains(&format!("{prefix}embed_tokens_per_layer.weight"))
        && store.contains(&format!("{prefix}per_layer_model_projection.weight"))
    {
        let embed_tokens_per_layer =
            store.open_row_reader(&format!("{prefix}embed_tokens_per_layer.weight"))?;
        let per_layer_model_projection = load_linear_with_resident(&store, device, &format!("{prefix}per_layer_model_projection"), quant, should_eager_register_resident(device))?;
        let per_layer_projection_norm = read_norm_weight(
            &store,
            &format!("{prefix}per_layer_projection_norm.weight"),
            unit_offset,
        )?;
        Some(Gemma4PleModel {
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_norm,
            ple_dim: arch.hidden_size_per_layer_input,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(arch.num_hidden_layers);
    let mut slots = LinearSlotCounters::default();
    let mut qwen4_attn_hcs = Vec::new();
    let mut qwen4_mlp_hcs = Vec::new();
    let mut qwen4_ple_layers = Vec::new();
    let mut nvme_collector = NvmeGgufExpertCollector::default();

    for idx in 0..arch.num_hidden_layers {
        let p = format!("{prefix}layers.{idx}");
        let (input_norm, post_attn_norm, attn_post_norm, mlp_post_norm) = if is_qwen4_hc {
            qwen4_attn_hcs.push(Qwen4GatedResidual::load(
                &store,
                device,
                &arch,
                &format!("{p}.attn_hyper_connection"),
                true,
            )?);
            qwen4_mlp_hcs.push(Qwen4GatedResidual::load(
                &store,
                device,
                &arch,
                &format!("{p}.mlp_hyper_connection"),
                true,
            )?);
            if arch.ple_layer_ids.contains(&(idx + 1)) {
                qwen4_ple_layers.push(Qwen4PleLayer::load(
                    &store, device, &arch, idx, &p, quant,
                )?);
            }
            (Vec::new(), Vec::new(), None, None)
        } else {
            let input_norm = if store.contains(&format!("{p}.input_layernorm.weight")) {
                read_norm_weight(&store, &format!("{p}.input_layernorm.weight"), unit_offset)?
            } else if store.contains(&format!("{p}.norm.weight")) {
                read_norm_weight(&store, &format!("{p}.norm.weight"), unit_offset)?
            } else {
                read_norm_weight(&store, &format!("{p}.input_layernorm.weight"), unit_offset)?
            };
            let has_mlp_weights = store.contains(&format!("{p}.post_attention_layernorm.weight"))
                || store.contains(&format!("{p}.pre_feedforward_layernorm.weight"))
                || store.contains(&format!("{p}.mlp.gate_proj.weight"))
                || store.contains(&format!("{p}.mlp.gate_up_proj.weight"))
                || arch.is_layer_moe(idx);
            if arch.is_mamba2_layer(idx) && !has_mlp_weights {
                (input_norm, Vec::new(), None, None)
            } else {
                let pre_ff_name = format!("{p}.pre_feedforward_layernorm.weight");
                let (post_attn_norm, attn_post_norm) = if store.contains(&pre_ff_name) {
                    let attn_post = read_norm_weight(
                        &store,
                        &format!("{p}.post_attention_layernorm.weight"),
                        unit_offset,
                    )?;
                    let pre_ff = read_norm_weight(&store, &pre_ff_name, unit_offset)?;
                    (pre_ff, Some(attn_post))
                } else {
                    let post_attn = read_norm_weight(
                        &store,
                        &format!("{p}.post_attention_layernorm.weight"),
                        unit_offset,
                    )?;
                    (post_attn, None)
                };
                let mlp_post_norm = opt_read_norm_weight(
                    &store,
                    &format!("{p}.post_feedforward_layernorm.weight"),
                    unit_offset,
                )?;
                (input_norm, post_attn_norm, attn_post_norm, mlp_post_norm)
            }
        };
        let attn = load_safetensors_layer_attn(&store, device, &arch, idx, &p, quant, &mut slots)?;
        let layer_scalar = if store.contains(&format!("{p}.layer_scalar")) {
            let (_, vals) = store.read_f32(&format!("{p}.layer_scalar"))?;
            vals.first().copied().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(1.0)
        } else {
            1.0
        };
        let layer_ple = if gemma4_ple.is_some()
            && store.contains(&format!("{p}.per_layer_input_gate.weight"))
        {
            Some(Gemma4PleLayer {
                per_layer_input_gate: load_linear_with_resident(&store, device, &format!("{p}.per_layer_input_gate"), quant, should_eager_register_resident(device))?,
                per_layer_projection: load_linear_with_resident(&store, device, &format!("{p}.per_layer_projection"), quant, should_eager_register_resident(device))?,
                post_per_layer_input_norm: read_norm_weight(
                    &store,
                    &format!("{p}.post_per_layer_input_norm.weight"),
                    unit_offset,
                )?,
            })
        } else {
            None
        };
        let skip_mlp = !is_qwen4_hc
            && arch.is_mamba2_layer(idx)
            && post_attn_norm.is_empty()
            && !store.contains(&format!("{p}.mlp.gate_proj.weight"))
            && !store.contains(&format!("{p}.mlp.gate_up_proj.weight"))
            && !arch.is_layer_moe(idx);
        let mlp = if skip_mlp {
            let stub = || LinearLayer::from_f32(device, 1, 1, vec![0.0], None, QuantizationMode::Float);
            MlpBlock::Dense(DenseMlp {
                gate_proj: stub()?,
                up_proj: stub()?,
                down_proj: stub()?,
            })
        } else {
            moe::load_safetensors_mlp(
                LoadMlpCtx {
                    store: &store,
                    device,
                    arch: &arch,
                    layer_idx: idx,
                    p: &p,
                    quant,
                    placement,
                },
                &mut nvme_collector,
            )?
        };
        layers.push(CausalLayer {
            input_norm,
            attn,
            post_attn_norm,
            attn_post_norm,
            mlp_post_norm,
            gemma4_ple: layer_ple,
            layer_scalar,
            skip_mlp,
            mlp,
        });
    }

    let qwen4 = if is_qwen4_hc {
        let final_mixer = Qwen4GatedResidual::load_final_mixer(
            &store,
            device,
            &arch,
            &prefix,
        )?;
        let mtp_head = Qwen4MtpHead::try_load_from_dir(model_dir, &store, device, &arch, quant)?;
        if mtp_head.is_some() {
            tracing::info!(model_id = %model_id, "native Qwen4 MTP head detected and loaded");
        }
        Some(Qwen4ModelState {
            hc_count: arch.hc_count,
            attn_hcs: qwen4_attn_hcs,
            mlp_hcs: qwen4_mlp_hcs,
            final_mixer,
            ple_layers: qwen4_ple_layers,
            mtp_head,
        })
    } else {
        None
    };

    let frontier = FrontierRuntimeState::load_from_store(&store, device, &arch, &prefix, quant)?;

    let lm_quant = lm_head_quant_mode(quant);
    let lm_head = if arch.tie_word_embeddings {
        None
    } else if store.contains("lm_head.weight") {
        Some(load_linear_with_resident(&store, device, "lm_head", lm_quant, should_eager_register_resident(device))?)
    } else {
        let prefixed_lm = format!("{prefix}lm_head");
        if store.contains(&format!("{prefixed_lm}.weight")) {
            Some(load_linear_with_resident(&store, device, &prefixed_lm, lm_quant, should_eager_register_resident(device))?)
        } else {
            None
        }
    };

    let mut multimodal = MultimodalRegistry::from_model_dir(&arch, &store)?;
    if !multimodal.has_any()
        && store.prism_reader().is_some()
        && model_dir.is_dir()
        && let Ok(sibling_store) = SafeTensorsStore::open_dir(model_dir)
    {
        multimodal = MultimodalRegistry::from_model_dir(&arch, &sibling_store)?;
    }

    let nvme_pager = build_nvme_expert_pager(
        device,
        &store,
        model_dir,
        prism_path,
        placement,
        nvme_collector,
        &model_id,
    )?;

    let embed_ggml_view = if store.is_gguf() {
        store.ggml_2d_view(&embed_tensor_name)
    } else {
        None
    };
    let needs_full_cpu_embed = qwen4.as_ref().is_some_and(|q| q.mtp_head.is_some())
        || frontier.dspark_drafter.is_some();
    let can_skip_cpu_embed_f32 = !needs_full_cpu_embed
        && device.supports_ggml_embed_lookup()
        && embed_ggml_view.as_ref().is_some_and(|v| {
            v.out_dim == arch.vocab_size
                && v.in_dim == arch.hidden_size
                && v.in_dim.is_multiple_of(v.kind.block_elems())
                && prism_hal::supports_ggml_embed_type(v.kind)
        });
    let embed_tokens = if can_skip_cpu_embed_f32 {
        if let Some(view) = embed_ggml_view.as_ref() {
            tracing::info!(
                model_id = %model_id,
                tensor = %embed_tensor_name,
                kind = ?view.kind,
                bytes = view.byte_len,
                "skipping CPU F32 embedding dequantization; using direct GPU GGML embedding lookup"
            );
        }
        Vec::new()
    } else {
        let (_, vals) = store.read_f32(&embed_tensor_name)?;
        vals
    };

    Ok(ModelInitParts {
        model_id,
        arch,
        tokenizer,
        tok_env,
        embed_tokens,
        embed_ggml_view,
        layers,
        gdn_layer_count: slots.gdn,
        final_norm,
        lm_head,
        gemma4_ple,
        qwen4,
        frontier,
        multimodal,
        nvme_pager,
        quant,
    })
}

fn detect_effective_prefix(store: &SafeTensorsStore, arch: &ModelArchConfig) -> String {
    let mut candidates: Vec<&str> = Vec::with_capacity(5);
    if !arch.weight_prefix.is_empty() {
        candidates.push(arch.weight_prefix.as_str());
    }
    let detected = store.detect_weight_prefix();
    if !candidates.contains(&detected) {
        candidates.push(detected);
    }
    for pfx in ["model.language_model.", "model.", "backbone.", ""] {
        if !candidates.contains(&pfx) {
            candidates.push(pfx);
        }
    }
    for pfx in candidates {
        if store.contains(&format!("{pfx}embed_tokens.weight"))
            || store.contains(&format!("{pfx}embeddings.weight"))
        {
            return pfx.to_owned();
        }
    }
    detected.to_owned()
}

fn lm_head_quant_mode(quant: QuantizationMode) -> QuantizationMode {
    match quant {
        QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native => {
            QuantizationMode::W8HadamardAuto
        }
        other => other,
    }
}

pub(super) fn read_norm_weight(
    store: &SafeTensorsStore,
    name: &str,
    unit_offset: bool,
) -> Result<Vec<f32>, InferError> {
    let (_, mut w) = store.read_f32(name)?;
    if unit_offset {
        for v in &mut w {
            *v += 1.0;
        }
    }
    Ok(w)
}

fn opt_read_norm_weight(
    store: &SafeTensorsStore,
    name: &str,
    unit_offset: bool,
) -> Result<Option<Vec<f32>>, InferError> {
    if store.contains(name) {
        Ok(Some(read_norm_weight(store, name, unit_offset)?))
    } else {
        Ok(None)
    }
}

fn load_safetensors_layer_attn(
    store: &SafeTensorsStore,
    device: &HalDevice,
    arch: &ModelArchConfig,
    idx: usize,
    p: &str,
    quant: QuantizationMode,
    slots: &mut LinearSlotCounters,
) -> Result<LayerAttention, InferError> {
    if arch.is_mamba2_layer(idx) {
        return Ok(LayerAttention::Mamba2(Box::new(
            Mamba2Layer::load_from_store(store, device, arch, idx, quant)?,
        )));
    }
    if arch.is_linear_attention_layer(idx) {
        let lp = format!("{p}.linear_attn");
        let fused_qkvg_name = format!("blk.{idx}.attn_qkv_gate.weight");
        let fused_ba_name = format!("blk.{idx}.ssm_beta_alpha.weight");
        let (in_proj_qkv, in_proj_z) = if store.contains(&format!("{lp}.in_proj_qkv.weight")) {
            (
                load_linear_with_resident(store, device, &format!("{lp}.in_proj_qkv"), quant, should_eager_register_resident(device))?,
                load_linear_with_resident(store, device, &format!("{lp}.in_proj_z"), quant, should_eager_register_resident(device))?,
            )
        } else if store.contains(&fused_qkvg_name) {
            let (conv_shape_peek, _) = store.read_f32(&format!("{lp}.conv1d.weight"))?;
            let conv_dim = conv_shape_peek.first().copied().unwrap_or(0);
            let shape = store.tensor_shape(&fused_qkvg_name)?;
            if shape.len() != 2 || conv_dim == 0 || shape[0] <= conv_dim {
                return Err(InferError::InvalidArtifact(format!(
                    "invalid fused GDN tensor '{fused_qkvg_name}' shape={shape:?} conv_dim={conv_dim}"
                )));
            }
            let val_dim = shape[0] - conv_dim;
            let in_dim = shape[1];
            if let Some(view) = store.ggml_2d_view(&fused_qkvg_name)
                && let (Some(qkv_v), Some(z_v)) =
                    (view.slice_rows(0, conv_dim), view.slice_rows(conv_dim, val_dim))
            {
                (
                    LinearLayer::from_ggml_view_with_resident(device, qkv_v, None, should_eager_register_resident(device)),
                    LinearLayer::from_ggml_view_with_resident(device, z_v, None, should_eager_register_resident(device)),
                )
            } else {
                let qkv_elems = conv_dim * in_dim;
                let z_elems = val_dim * in_dim;
                let qkv_w = store.read_f32_slice(&fused_qkvg_name, 0, qkv_elems)?;
                let z_w = store.read_f32_slice(&fused_qkvg_name, qkv_elems, z_elems)?;
                (
                    LinearLayer::from_f32(device, conv_dim, in_dim, qkv_w, None, quant)?,
                    LinearLayer::from_f32(device, val_dim, in_dim, z_w, None, quant)?,
                )
            }
        } else {
            return Err(InferError::InvalidArtifact(format!(
                "layer {idx} declared as linear_attention but missing GDN tensor '{lp}.in_proj_qkv.weight'"
            )));
        };

        let (in_proj_a, in_proj_b) = if store.contains(&format!("{lp}.in_proj_a.weight")) {
            (
                load_linear_with_resident(store, device, &format!("{lp}.in_proj_a"), quant, should_eager_register_resident(device))?,
                load_linear_with_resident(store, device, &format!("{lp}.in_proj_b"), quant, should_eager_register_resident(device))?,
            )
        } else if store.contains(&fused_ba_name) {
            let shape = store.tensor_shape(&fused_ba_name)?;
            if shape.len() != 2 || shape[0] < 2 || !shape[0].is_multiple_of(2) {
                return Err(InferError::InvalidArtifact(format!(
                    "invalid fused GDN beta+alpha tensor '{fused_ba_name}' shape={shape:?}"
                )));
            }
            let half = shape[0] / 2;
            let in_dim = shape[1];
            // llama.cpp `ssm_beta_alpha` stores [beta (0..half), alpha (half..2*half)].
            if let Some(view) = store.ggml_2d_view(&fused_ba_name)
                && let (Some(b_v), Some(a_v)) =
                    (view.slice_rows(0, half), view.slice_rows(half, half))
            {
                (
                    LinearLayer::from_ggml_view_with_resident(device, a_v, None, should_eager_register_resident(device)),
                    LinearLayer::from_ggml_view_with_resident(device, b_v, None, should_eager_register_resident(device)),
                )
            } else {
                let elems = half * in_dim;
                let b_w = store.read_f32_slice(&fused_ba_name, 0, elems)?;
                let a_w = store.read_f32_slice(&fused_ba_name, elems, elems)?;
                (
                    LinearLayer::from_f32(device, half, in_dim, a_w, None, quant)?,
                    LinearLayer::from_f32(device, half, in_dim, b_w, None, quant)?,
                )
            }
        } else {
            return Err(InferError::InvalidArtifact(format!(
                "layer {idx} missing GDN alpha/beta tensors ('{lp}.in_proj_a.weight' or '{fused_ba_name}')"
            )));
        };
        let out_proj = load_linear_with_resident(store, device, &format!("{lp}.out_proj"), quant, should_eager_register_resident(device))?;
        let (conv_shape, conv1d_weight) = store.read_f32(&format!("{lp}.conv1d.weight"))?;
        let (_, mut a_log) = store.read_f32(&format!("{lp}.A_log"))?;
        // llama.cpp exports Qwen3.5 GDN `blk.{i}.ssm_a` as pre-evaluated `-exp(A_log) < 0`.
        // Convert back to `A_log = ln(-ssm_a)` so `-exp(A_log)` matches both Rust & GPU kernels.
        if store.is_gguf() && !a_log.is_empty() && a_log.iter().all(|&v| v < 0.0 && v.is_finite()) {
            for v in &mut a_log {
                *v = (-*v).max(1e-12_f32).ln();
            }
        }
        let (_, dt_bias) = store.read_f32(&format!("{lp}.dt_bias"))?;
        // Qwen3.5 `linear_attn.norm.weight` uses standard RMSNorm scaling (NEVER + 1.0).
        let (_, norm_weight) = store.read_f32(&format!("{lp}.norm.weight"))?;

        let dims = resolve_and_validate_gdn_dims(
            arch,
            GdnActualShapes {
                conv_dim: in_proj_qkv.out_dim(),
                val_dim: in_proj_z.out_dim(),
                num_v_heads: in_proj_a.out_dim(),
                conv_shape: &conv_shape,
                conv_len: conv1d_weight.len(),
                a_log_len: a_log.len(),
                dt_bias_len: dt_bias.len(),
                norm_w_len: norm_weight.len(),
            },
        )?;

        let slot = slots.gdn;
        slots.gdn += 1;
        return Ok(LayerAttention::LinearGdn(GdnLayer {
            slot,
            dims,
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            out_proj,
            conv1d_weight,
            a_log,
            dt_bias,
            norm_weight,
        }));
    }
    if arch.is_mla() {
        return Ok(LayerAttention::Mla(Box::new(MlaLayer::load_from_store(
            store, device, arch, idx, quant,
        )?)));
    }

    let num_kv_heads = arch.layer_num_kv_heads(idx);
    let head_dim = arch.layer_head_dim(idx);
    let q_dim = arch.num_attention_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let kv_source_layer = arch.kv_source_layer(idx);

    // Support fused `self_attn.qkv_proj` (Phi-3 / Phi-4 / InternLM2 / Baichuan) as well as split Q/K/V.
    let has_split_q = store.contains(&format!("{p}.self_attn.q_proj.weight"));
    let qkv_weight_name = format!("{p}.self_attn.qkv_proj.weight");
    let (q_proj, attn_output_gate, k_proj, v_proj, k_norm) =
        if !has_split_q && store.contains(&qkv_weight_name) {
            let qkv_shape = store.tensor_shape(&qkv_weight_name)?;
            if qkv_shape.len() != 2 {
                return Err(InferError::InvalidArtifact(format!(
                    "expected 2D weight for {qkv_weight_name}, got {qkv_shape:?}"
                )));
            }
            let in_dim = qkv_shape[1];
            let expected_out = q_dim + 2 * kv_dim;
            if qkv_shape[0] != expected_out {
                return Err(InferError::InvalidArtifact(format!(
                    "fused qkv_proj out_dim {} != expected {} (q={q_dim}, kv={kv_dim})",
                    qkv_shape[0], expected_out
                )));
            }
            let (q_b, k_b, v_b) =
                match opt_read_f32(store, &format!("{p}.self_attn.qkv_proj.bias"))? {
                    Some(b) => {
                        if b.len() != expected_out {
                            return Err(InferError::InvalidArtifact(format!(
                                "fused qkv_proj bias len {} != expected {} (q={q_dim}, kv={kv_dim})",
                                b.len(),
                                expected_out
                            )));
                        }
                        (
                            Some(b[..q_dim].to_vec()),
                            Some(b[q_dim..q_dim + kv_dim].to_vec()),
                            Some(b[q_dim + kv_dim..].to_vec()),
                        )
                    }
                    None => (None, None, None),
                };
            let q_elems = q_dim.checked_mul(in_dim).ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "qkv_proj q slice overflow on '{qkv_weight_name}'"
                ))
            })?;
            let kv_elems = kv_dim.checked_mul(in_dim).ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "qkv_proj kv slice overflow on '{qkv_weight_name}'"
                ))
            })?;
            let qp = {
                let q_w = store.read_f32_slice(&qkv_weight_name, 0, q_elems)?;
                LinearLayer::from_f32(device, q_dim, in_dim, q_w, q_b, quant)?
            };
            let gate = validate_attn_output_gate(arch, idx, q_dim, &qp)?;
            if kv_source_layer.is_some() {
                (qp, gate, None, None, None)
            } else {
                let kp = {
                    let k_w = store.read_f32_slice(&qkv_weight_name, q_elems, kv_elems)?;
                    LinearLayer::from_f32(device, kv_dim, in_dim, k_w, k_b, quant)?
                };
                let v_offset = q_elems.checked_add(kv_elems).ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "qkv_proj v offset overflow on '{qkv_weight_name}'"
                    ))
                })?;
                let vp = {
                    let v_w = store.read_f32_slice(&qkv_weight_name, v_offset, kv_elems)?;
                    LinearLayer::from_f32(device, kv_dim, in_dim, v_w, v_b, quant)?
                };
                let kn = opt_read_norm_weight(
                    store,
                    &format!("{p}.self_attn.k_norm.weight"),
                    arch.unit_offset_rmsnorm,
                )?;
                (qp, gate, Some(kp), Some(vp), kn)
            }
        } else {
            let qp = load_linear_with_resident(store, device, &format!("{p}.self_attn.q_proj"), quant, should_eager_register_resident(device))?;
            let gate = validate_attn_output_gate(arch, idx, q_dim, &qp)?;
            let (kp, vp, kn) = if kv_source_layer.is_some() {
                (None, None, None)
            } else {
                let kp = load_linear_with_resident(store, device, &format!("{p}.self_attn.k_proj"), quant, should_eager_register_resident(device))?;
                let vp = if store.contains(&format!("{p}.self_attn.v_proj.weight")) {
                    Some(load_linear_with_resident(store, device, &format!("{p}.self_attn.v_proj"), quant, should_eager_register_resident(device))?)
                } else if arch.attention_k_eq_v {
                    None
                } else {
                    return Err(InferError::InvalidArtifact(format!(
                        "missing tensor '{p}.self_attn.v_proj.weight'"
                    )));
                };
                let kn = opt_read_norm_weight(
                    store,
                    &format!("{p}.self_attn.k_norm.weight"),
                    arch.unit_offset_rmsnorm,
                )?;
                (Some(kp), vp, kn)
            };
            (qp, gate, kp, vp, kn)
        };
    let o_proj = load_linear_with_resident(store, device, &format!("{p}.self_attn.o_proj"), quant, should_eager_register_resident(device))?;
    let unit = arch.unit_offset_rmsnorm;
    let q_norm = opt_read_norm_weight(store, &format!("{p}.self_attn.q_norm.weight"), unit)?;

    let is_sliding = arch.is_sliding_attention_layer(idx);
    let sliding_window = if is_sliding {
        arch.sliding_window.filter(|&w| w > 0)
    } else {
        None
    };
    let (rope_theta, rope_scale) = layer_rope_params(arch, is_sliding);
    let rotary_dim = layer_rotary_dim(arch, is_sliding, head_dim);
    let attn_sinks = load_optional_attn_sinks(store, arch, p, idx)?;
    let is_nope = arch.is_nope_layer(idx);
    let qsa_indexer = try_load_qsa_indexer(store, device, arch, p, quant)?.map(Box::new);

    Ok(LayerAttention::FullAttn(FullAttnLayer {
        num_kv_heads,
        head_dim,
        rotary_dim,
        rope_theta,
        rope_scale,
        is_sliding,
        sliding_window,
        attn_output_gate,
        is_nope,
        attn_sinks,
        qsa_indexer,
        kv_source_layer,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
    }))
}

pub(super) fn validate_attn_output_gate(
    arch: &ModelArchConfig,
    idx: usize,
    q_dim: usize,
    q_proj: &LinearLayer,
) -> Result<bool, InferError> {
    if !arch.attn_output_gate {
        return Ok(false);
    }
    if q_proj.out_dim() != q_dim * 2 {
        return Err(InferError::InvalidArtifact(format!(
            "layer {idx} attn_output_gate expects q_proj out_dim={}, got {}",
            q_dim * 2,
            q_proj.out_dim()
        )));
    }
    Ok(true)
}

pub(super) struct GdnActualShapes<'a> {
    pub(super) conv_dim: usize,
    pub(super) val_dim: usize,
    pub(super) num_v_heads: usize,
    pub(super) conv_shape: &'a [usize],
    pub(super) conv_len: usize,
    pub(super) a_log_len: usize,
    pub(super) dt_bias_len: usize,
    pub(super) norm_w_len: usize,
}

pub(super) fn resolve_and_validate_gdn_dims(
    arch: &ModelArchConfig,
    actual: GdnActualShapes<'_>,
) -> Result<GdnDims, InferError> {
    let conv_kernel = if arch.linear_conv_kernel_dim > 0 {
        arch.linear_conv_kernel_dim
    } else {
        actual.conv_shape.last().copied().unwrap_or(0)
    };
    let num_v_heads = if arch.linear_num_value_heads > 0 {
        arch.linear_num_value_heads
    } else {
        actual.num_v_heads
    };
    let v_head_dim = if arch.linear_value_head_dim > 0 {
        arch.linear_value_head_dim
    } else {
        actual.val_dim.checked_div(num_v_heads).unwrap_or(0)
    };
    let num_k_heads = if arch.linear_num_key_heads > 0 {
        arch.linear_num_key_heads
    } else {
        num_v_heads
    };
    let k_head_dim = if arch.linear_key_head_dim > 0 {
        arch.linear_key_head_dim
    } else if num_k_heads > 0 && actual.conv_dim > actual.val_dim {
        (actual.conv_dim - actual.val_dim) / (2 * num_k_heads)
    } else {
        0
    };

    if conv_kernel == 0
        || num_k_heads == 0
        || k_head_dim == 0
        || num_v_heads == 0
        || v_head_dim == 0
        || !num_v_heads.is_multiple_of(num_k_heads)
    {
        return Err(InferError::InvalidArtifact(
            "invalid GDN head or conv kernel dimensions".to_owned(),
        ));
    }

    let dims = GdnDims {
        conv_kernel,
        num_k_heads,
        k_head_dim,
        num_v_heads,
        v_head_dim,
    };
    if actual.conv_dim != dims.conv_dim()
        || actual.val_dim != dims.val_dim()
        || actual.conv_len != dims.conv_dim() * conv_kernel
        || actual.a_log_len != num_v_heads
        || actual.dt_bias_len != num_v_heads
        || actual.norm_w_len != v_head_dim
    {
        return Err(InferError::InvalidArtifact(format!(
            "GDN tensor shape mismatch: conv_dim={}/{} val_dim={}/{} conv_len={} a_log={} dt_bias={} norm={}",
            actual.conv_dim,
            dims.conv_dim(),
            actual.val_dim,
            dims.val_dim(),
            actual.conv_len,
            actual.a_log_len,
            actual.dt_bias_len,
            actual.norm_w_len
        )));
    }
    let valid_conv_shape = actual.conv_shape == [dims.conv_dim(), conv_kernel]
        || actual.conv_shape == [dims.conv_dim(), 1, conv_kernel];
    if !valid_conv_shape {
        return Err(InferError::InvalidArtifact(format!(
            "unexpected GDN conv1d.weight shape {:?}",
            actual.conv_shape
        )));
    }
    Ok(dims)
}

pub(super) fn should_eager_register_resident(device: &HalDevice) -> bool {
    !matches!(
        device.backend(),
        AccelBackend::Metal | AccelBackend::Cuda | AccelBackend::Vulkan
    )
}

pub(super) fn load_linear(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    load_linear_with_resident(store, device, prefix, quant, true)
}

pub(super) fn load_linear_with_resident(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
    eager_resident: bool,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let bias = opt_read_f32(store, &format!("{prefix}.bias"))?;

    // 1. Pre-packed `.prism` container: zero-copy / zero-requantization W8/W4/GGML/Float loading.
    if let Some(prism) = store.prism_reader()
        && let Some(entry) = prism.entry(&weight_name)
    {
        if entry.shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                "expected 2D weight for {weight_name}, got {:?}",
                entry.shape
            )));
        }
        if let Some(view) = prism.raw_2d_view(&weight_name) {
            return Ok(LinearLayer::from_ggml_view_with_resident(
                device,
                view,
                bias,
                eager_resident,
            ));
        }
        return match entry.encoding {
            PrismTensorEncoding::W8Hadamard => Ok(LinearLayer::from_w8_matrix(
                device,
                prism.read_w8_matrix(&weight_name)?,
                bias,
            )),
            PrismTensorEncoding::W4Hadamard => Ok(LinearLayer::from_w4_matrix(
                device,
                prism.read_w4_matrix(&weight_name)?,
                bias,
            )),
            PrismTensorEncoding::F32 | PrismTensorEncoding::F16 | PrismTensorEncoding::Bf16 => {
                let (shape, weights) = prism.read_f32(&weight_name)?;
                LinearLayer::from_f32(
                    device,
                    shape[0],
                    shape[1],
                    weights,
                    bias,
                    QuantizationMode::Float,
                )
            }
            PrismTensorEncoding::I64 => Err(InferError::InvalidArtifact(format!(
                ".prism linear weight '{weight_name}' cannot be I64"
            ))),
        };
    }

    // 2. Native quantized GGUF (all 11 quantized formats, plus F16/BF16 passthrough in Float mode):
    //    execute GGML blocks directly over `ReadOnlyMmap` with ZERO double lossy quantization!
    if let Some(view) = store.ggml_2d_view(&weight_name) {
        let is_prequant_gguf = !matches!(
            view.kind,
            GgmlQuantKind::F32 | GgmlQuantKind::F16 | GgmlQuantKind::Bf16
        );
        if is_prequant_gguf
            || (matches!(quant, QuantizationMode::Float | QuantizationMode::GgufNative)
                && view.kind != GgmlQuantKind::F32)
        {
            return Ok(LinearLayer::from_ggml_view_with_resident(
                device,
                view,
                bias,
                eager_resident,
            ));
        }
    }

    // 3. Native Safetensors FP8 / NVFP4 / MXFP4: preserve native quantization without F32 bloat.
    if let Some(view) = store.native_quant_2d_view(&weight_name)? {
        return Ok(LinearLayer::from_native_quant_view(device, view, bias));
    }

    // 4. Unquantized Safetensors / F16-BF16-F32 GGUF -> single-pass quantization or Float.
    let (shape, weights) = store.read_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    LinearLayer::from_f32(device, shape[0], shape[1], weights, bias, quant)
}

pub(super) fn opt_read_f32(
    store: &SafeTensorsStore,
    name: &str,
) -> Result<Option<Vec<f32>>, InferError> {
    if store.contains(name) {
        Ok(Some(store.read_f32(name)?.1))
    } else {
        Ok(None)
    }
}


#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, QuantizationMode};

    use super::*;
    use crate::runtime::linear::LinearStorage;

    fn assert_linear_bit_exact(
        actual: &LinearLayer,
        expected: &LinearLayer,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let actual_bias = actual.bias.as_ref().map(|v| {
            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        });
        let expected_bias = expected.bias.as_ref().map(|v| {
            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        });
        assert_eq!(actual_bias, expected_bias);
        match (&actual.storage, &expected.storage) {
            (
                LinearStorage::F32 {
                    out_dim: ao,
                    in_dim: ai,
                    weights: aw,
                    ..
                },
                LinearStorage::F32 {
                    out_dim: eo,
                    in_dim: ei,
                    weights: ew,
                    ..
                },
            ) => {
                assert_eq!((ao, ai), (eo, ei));
                let abits: Vec<u32> = aw.iter().map(|x| x.to_bits()).collect();
                let ebits: Vec<u32> = ew.iter().map(|x| x.to_bits()).collect();
                assert_eq!(abits, ebits);
            }
            (
                LinearStorage::W8Hadamard { mat: am, .. },
                LinearStorage::W8Hadamard { mat: em, .. },
            ) => {
                assert_eq!(am.out_dim, em.out_dim);
                assert_eq!(am.in_dim, em.in_dim);
                assert_eq!(am.weights_q8, em.weights_q8);
                let ascales: Vec<u32> = am.scales.iter().map(|x| x.to_bits()).collect();
                let escales: Vec<u32> = em.scales.iter().map(|x| x.to_bits()).collect();
                assert_eq!(ascales, escales);
            }
            other => return Err(format!("unexpected storage pair: {other:?}").into()),
        }
        Ok(())
    }

    fn write_safetensors_map(
        path: &Path,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{shape_str}],"data_offsets":[{start},{end}]}}"#
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut f = File::create(path)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        f.write_all(&payload)?;
        Ok(())
    }

    #[test]
    fn fused_qkv_proj_streaming_matches_full_tensor_slice_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let st_path = tmp.path().join("qkv.safetensors");
        let q_dim = 64usize;
        let kv_dim = 32usize;
        let in_dim = 32usize;
        let total_out = q_dim + 2 * kv_dim;
        let qkv_vals: Vec<f32> = (0..total_out * in_dim)
            .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03125)
            .collect();
        let qkv_bias: Vec<f32> = (0..total_out)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.0625)
            .collect();
        let o_vals: Vec<f32> = (0..in_dim * q_dim)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.015625)
            .collect();

        let to_le = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let qkv_bytes = to_le(&qkv_vals);
        let bias_bytes = to_le(&qkv_bias);
        let o_bytes = to_le(&o_vals);
        write_safetensors_map(
            &st_path,
            &[
                (
                    "model.layers.0.self_attn.qkv_proj.weight",
                    "F32",
                    &[total_out, in_dim],
                    &qkv_bytes,
                ),
                (
                    "model.layers.0.self_attn.qkv_proj.bias",
                    "F32",
                    &[total_out],
                    &bias_bytes,
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    "F32",
                    &[in_dim, q_dim],
                    &o_bytes,
                ),
            ],
        )?;

        let store = SafeTensorsStore::open_file(&st_path)?;
        let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            hidden_size: in_dim,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            ..Default::default()
        };

        let (_, full_w) = store.read_f32("model.layers.0.self_attn.qkv_proj.weight")?;
        let (_, full_b) = store.read_f32("model.layers.0.self_attn.qkv_proj.bias")?;

        for quant in [QuantizationMode::Float, QuantizationMode::W8HadamardAuto] {
            let mut slots = LinearSlotCounters::default();
            let LayerAttention::FullAttn(attn) = load_safetensors_layer_attn(
                &store,
                &device,
                &arch,
                0,
                "model.layers.0",
                quant,
                &mut slots,
            )?
            else {
                return Err("expected FullAttn layer".into());
            };

            let exp_q = LinearLayer::from_f32(
                &device,
                q_dim,
                in_dim,
                full_w[..q_dim * in_dim].to_vec(),
                Some(full_b[..q_dim].to_vec()),
                quant,
            )?;
            let exp_k = LinearLayer::from_f32(
                &device,
                kv_dim,
                in_dim,
                full_w[q_dim * in_dim..(q_dim + kv_dim) * in_dim].to_vec(),
                Some(full_b[q_dim..q_dim + kv_dim].to_vec()),
                quant,
            )?;
            let exp_v = LinearLayer::from_f32(
                &device,
                kv_dim,
                in_dim,
                full_w[(q_dim + kv_dim) * in_dim..].to_vec(),
                Some(full_b[q_dim + kv_dim..].to_vec()),
                quant,
            )?;

            assert_linear_bit_exact(&attn.q_proj, &exp_q)?;
            let k_proj = attn.k_proj.as_ref().ok_or("missing k_proj")?;
            let v_proj = attn.v_proj.as_ref().ok_or("missing v_proj")?;
            assert_linear_bit_exact(k_proj, &exp_k)?;
            assert_linear_bit_exact(v_proj, &exp_v)?;
        }

        // Validation guard: out_dim mismatch fails cleanly
        let bad_path = tmp.path().join("bad_qkv.safetensors");
        let bad_vals = to_le(&vec![0.0f32; (total_out - 2) * in_dim]);
        write_safetensors_map(
            &bad_path,
            &[(
                "model.layers.0.self_attn.qkv_proj.weight",
                "F32",
                &[total_out - 2, in_dim],
                &bad_vals,
            )],
        )?;
        let bad_store = SafeTensorsStore::open_file(&bad_path)?;
        let mut slots = LinearSlotCounters::default();
        let err = load_safetensors_layer_attn(
            &bad_store,
            &device,
            &arch,
            0,
            "model.layers.0",
            QuantizationMode::Float,
            &mut slots,
        );
        assert!(matches!(err, Err(InferError::InvalidArtifact(_))));

        Ok(())
    }
}
