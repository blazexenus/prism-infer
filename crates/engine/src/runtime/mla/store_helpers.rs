//! Shared SafeTensors / `.prism` / GGUF tensor candidate resolution helpers for MLA & DSA.

use prism_hal::{GgmlQuantKind, HalDevice};
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::prism_pack::PrismTensorEncoding;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

pub(super) fn detect_layer_prefix(
    store: &SafeTensorsStore,
    arch: &ModelArchConfig,
    layer_idx: usize,
) -> Result<String, InferError> {
    let mut candidates = Vec::with_capacity(5);
    if !arch.weight_prefix.is_empty() {
        candidates.push(arch.weight_prefix.as_str());
    }
    let detected = store.detect_weight_prefix();
    if !candidates.contains(&detected) {
        candidates.push(detected);
    }
    for pfx in ["model.", "model.language_model.", ""] {
        if !candidates.contains(&pfx) {
            candidates.push(pfx);
        }
    }
    for pfx in candidates {
        let probe = format!("{pfx}layers.{layer_idx}.self_attn.kv_a_proj_with_mqa.weight");
        if store.contains(&probe) {
            return Ok(pfx.to_owned());
        }
    }
    if store.contains(&format!("blk.{layer_idx}.attn_kv_a_mqa.weight")) {
        return Ok("model.".to_owned());
    }
    Err(InferError::InvalidArtifact(format!(
        "layer {layer_idx} missing MLA tensor 'self_attn.kv_a_proj_with_mqa.weight'"
    )))
}

pub(super) fn read_first_f32(
    store: &SafeTensorsStore,
    candidates: &[String],
    label: &str,
) -> Result<(Vec<usize>, Vec<f32>), InferError> {
    for name in candidates {
        if store.contains(name) {
            return store.read_f32(name);
        }
    }
    Err(InferError::InvalidArtifact(format!(
        "missing MLA tensor '{label}' (tried: {})",
        candidates.join(", ")
    )))
}

pub(super) fn read_norm_candidates(
    store: &SafeTensorsStore,
    candidates: &[String],
    unit_offset: bool,
    label: &str,
) -> Result<Vec<f32>, InferError> {
    let (_, mut w) = read_first_f32(store, candidates, label)?;
    if unit_offset {
        for v in &mut w {
            *v += 1.0;
        }
    }
    Ok(w)
}

pub(super) fn opt_read_norm_candidates(
    store: &SafeTensorsStore,
    candidates: &[String],
    unit_offset: bool,
) -> Result<Option<Vec<f32>>, InferError> {
    for name in candidates {
        if store.contains(name) {
            let (_, mut w) = store.read_f32(name)?;
            if unit_offset {
                for v in &mut w {
                    *v += 1.0;
                }
            }
            return Ok(Some(w));
        }
    }
    Ok(None)
}

pub(super) fn try_load_linear_candidates(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefixes: &[String],
    quant: QuantizationMode,
) -> Result<Option<LinearLayer>, InferError> {
    for prefix in prefixes {
        if store.contains(&format!("{prefix}.weight")) {
            return Ok(Some(load_linear_by_prefix(store, device, prefix, quant)?));
        }
    }
    Ok(None)
}

pub(super) fn load_linear_candidates(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefixes: &[String],
    quant: QuantizationMode,
    label: &str,
) -> Result<LinearLayer, InferError> {
    try_load_linear_candidates(store, device, prefixes, quant)?.ok_or_else(|| {
        InferError::InvalidArtifact(format!(
            "missing DSA linear tensor '{label}' (tried: {})",
            prefixes.join(", ")
        ))
    })
}

fn load_linear_by_prefix(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let bias_name = format!("{prefix}.bias");
    let bias = if store.contains(&bias_name) {
        Some(store.read_f32(&bias_name)?.1)
    } else {
        None
    };

    if let Some(prism) = store.prism_reader()
        && let Some(entry) = prism.entry(&weight_name)
    {
        if entry.shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                "expected 2D weight for {weight_name}, got {:?}",
                entry.shape
            )));
        }
        return match entry.encoding {
            PrismTensorEncoding::W8Hadamard => {
                Ok(LinearLayer::from_w8_matrix(device, prism.read_w8_matrix(&weight_name)?, bias))
            }
            PrismTensorEncoding::W4Hadamard => {
                Ok(LinearLayer::from_w4_matrix(device, prism.read_w4_matrix(&weight_name)?, bias))
            }
            PrismTensorEncoding::F32 | PrismTensorEncoding::F16 | PrismTensorEncoding::Bf16 => {
                let (shape, weights) = prism.read_f32(&weight_name)?;
                LinearLayer::from_f32(device, shape[0], shape[1], weights, bias, QuantizationMode::Float)
            }
            PrismTensorEncoding::I64 => Err(InferError::InvalidArtifact(format!(
                ".prism linear weight '{weight_name}' cannot be I64"
            ))),
        };
    }

    if let Some(view) = store.ggml_2d_view(&weight_name) {
        let is_prequant_gguf = !matches!(
            view.kind,
            GgmlQuantKind::F32 | GgmlQuantKind::F16 | GgmlQuantKind::Bf16
        );
        if is_prequant_gguf || (quant == QuantizationMode::Float && view.kind != GgmlQuantKind::F32) {
            return Ok(LinearLayer::from_ggml_view(device, view, bias));
        }
    }

    if let Some(view) = store.native_quant_2d_view(&weight_name)? {
        return Ok(LinearLayer::from_native_quant_view(device, view, bias));
    }

    let (shape, weights) = store.read_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    LinearLayer::from_f32(device, shape[0], shape[1], weights, bias, quant)
}
