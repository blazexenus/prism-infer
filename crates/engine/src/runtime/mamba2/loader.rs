//! Unified HF Safetensors, `.prism`, and GGUF weight loader for Mamba-2 SSD layers.

use prism_hal::{GgmlQuantKind, HalDevice};
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::prism_pack::PrismTensorEncoding;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::kernel::{Mamba2Dims, Mamba2Layer};

const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
const A_LOG_CLAMP_ABS: f32 = 20.0;

/// Returns all layer indices in `0..arch.num_hidden_layers` dispatched as Mamba-2 SSM layers.
#[must_use]
pub fn mamba2_layer_indices(arch: &ModelArchConfig) -> Vec<usize> {
    (0..arch.num_hidden_layers)
        .filter(|&idx| arch.is_mamba2_layer(idx))
        .collect()
}

impl Mamba2Layer {
    /// Loads a Mamba-2 SSD mixer layer from `store` for `layer_idx`.
    ///
    /// Supports HuggingFace Safetensors (`{prefix}layers.{i}.mixer.*` / `.mamba.*`), `.prism`
    /// archives, and GGUF mapped tensor names (`blk.{i}.ssm_*`), honoring hybrid patterns
    /// (`hybrid_override_pattern`, `layer_types`, `model_type`).
    pub fn load_from_store(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        layer_idx: usize,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        if !arch.is_mamba2_layer(layer_idx) {
            return Err(InferError::InvalidArtifact(format!(
                "layer {layer_idx} is not a Mamba-2 SSM layer (model_type={}, pattern={:?})",
                arch.model_type, arch.hybrid_override_pattern
            )));
        }

        let mp = resolve_mixer_prefix(store, arch, layer_idx)?;
        let in_proj = load_linear_from_store(store, device, &format!("{mp}.in_proj"), quant)?;
        let out_proj = load_linear_from_store(store, device, &format!("{mp}.out_proj"), quant)?;

        let (conv_shape, conv1d_weight) = store.read_f32(&format!("{mp}.conv1d.weight"))?;
        let conv1d_bias = opt_read_f32(store, &format!("{mp}.conv1d.bias"))?;
        let (_, a_raw) = store.read_f32(&format!("{mp}.A_log"))?;
        let (_, d) = store.read_f32(&format!("{mp}.D"))?;
        let (_, dt_bias) = store.read_f32(&format!("{mp}.dt_bias"))?;
        let (_, norm_weight) = store.read_f32(&format!("{mp}.norm.weight"))?;

        let a = convert_a_param(store, layer_idx, a_raw)?;
        let dims = resolve_and_validate_dims(
            arch,
            layer_idx,
            LoadedShapes {
                in_dim: in_proj.in_dim(),
                in_proj_out: in_proj.out_dim(),
                out_proj_in: out_proj.in_dim(),
                out_proj_out: out_proj.out_dim(),
                conv_shape: &conv_shape,
                conv_len: conv1d_weight.len(),
                conv_bias_len: conv1d_bias.as_ref().map(Vec::len),
                a_len: a.len(),
                d_len: d.len(),
                dt_bias_len: dt_bias.len(),
                norm_w_len: norm_weight.len(),
            },
        )?;

        Ok(Self {
            dims,
            in_proj,
            conv1d_weight,
            conv1d_bias,
            a,
            d,
            dt_bias,
            norm_weight,
            out_proj,
        })
    }
}

fn resolve_mixer_prefix(
    store: &SafeTensorsStore,
    arch: &ModelArchConfig,
    layer_idx: usize,
) -> Result<String, InferError> {
    let mut candidates = Vec::with_capacity(10);
    if !arch.weight_prefix.is_empty() {
        candidates.push(format!("{}layers.{layer_idx}.mixer", arch.weight_prefix));
        candidates.push(format!("{}layers.{layer_idx}.mamba", arch.weight_prefix));
    }
    let detected = store.detect_weight_prefix();
    if !detected.is_empty() && detected != arch.weight_prefix {
        candidates.push(format!("{detected}layers.{layer_idx}.mixer"));
        candidates.push(format!("{detected}layers.{layer_idx}.mamba"));
    }
    for base in ["backbone.", "model.", ""] {
        candidates.push(format!("{base}layers.{layer_idx}.mixer"));
        candidates.push(format!("{base}layers.{layer_idx}.mamba"));
    }
    for cand in candidates {
        if store.contains(&format!("{cand}.in_proj.weight")) {
            return Ok(cand);
        }
    }
    Err(InferError::InvalidArtifact(format!(
        "missing Mamba-2 weights for layer {layer_idx} (expected mixer.in_proj.weight or blk.{layer_idx}.ssm_in.weight)"
    )))
}

fn convert_a_param(
    store: &SafeTensorsStore,
    layer_idx: usize,
    a_raw: Vec<f32>,
) -> Result<Vec<f32>, InferError> {
    if store.gguf_store().is_some() {
        if a_raw.iter().any(|v| !v.is_finite() || *v > 0.0) {
            return Err(InferError::InvalidArtifact(format!(
                "invalid GGUF ssm_a values at layer {layer_idx}: expected finite <= 0.0"
            )));
        }
        return Ok(a_raw);
    }
    if a_raw.iter().any(|v| !v.is_finite()) {
        return Err(InferError::InvalidArtifact(format!(
            "non-finite Mamba-2 A_log at layer {layer_idx}"
        )));
    }
    Ok(a_raw
        .into_iter()
        .map(|v| -v.clamp(-A_LOG_CLAMP_ABS, A_LOG_CLAMP_ABS).exp())
        .collect())
}

struct LoadedShapes<'a> {
    in_dim: usize,
    in_proj_out: usize,
    out_proj_in: usize,
    out_proj_out: usize,
    conv_shape: &'a [usize],
    conv_len: usize,
    conv_bias_len: Option<usize>,
    a_len: usize,
    d_len: usize,
    dt_bias_len: usize,
    norm_w_len: usize,
}

fn resolve_and_validate_dims(
    arch: &ModelArchConfig,
    layer_idx: usize,
    s: LoadedShapes<'_>,
) -> Result<Mamba2Dims, InferError> {
    let hidden_size = if arch.hidden_size > 0 {
        arch.hidden_size
    } else {
        s.in_dim
    };
    let nheads = if arch.ssm_num_heads > 0 {
        arch.ssm_num_heads
    } else {
        s.a_len
    };
    let d_conv = if arch.ssm_conv_kernel > 0 {
        arch.ssm_conv_kernel
    } else {
        s.conv_shape.last().copied().unwrap_or(0)
    };
    let headdim = if arch.ssm_head_dim > 0 {
        arch.ssm_head_dim
    } else {
        s.out_proj_in.checked_div(nheads).unwrap_or(0)
    };
    let d_inner = nheads.saturating_mul(headdim);
    let ngroups = if arch.ssm_ngroups > 0 {
        arch.ssm_ngroups
    } else {
        1
    };
    let actual_conv_dim = s.conv_shape.first().copied().unwrap_or(0);
    let d_state = if arch.ssm_state_size > 0 {
        arch.ssm_state_size
    } else if actual_conv_dim > d_inner && ngroups > 0 {
        (actual_conv_dim - d_inner) / (2 * ngroups)
    } else {
        0
    };
    let expand = if arch.ssm_expand > 0 {
        arch.ssm_expand
    } else {
        d_inner.checked_div(hidden_size).unwrap_or(1).max(1)
    };
    let rms_norm_eps = if arch.rms_norm_eps.is_finite() && arch.rms_norm_eps > 0.0 {
        arch.rms_norm_eps
    } else {
        DEFAULT_RMS_NORM_EPS
    };

    let dims = Mamba2Dims {
        hidden_size,
        nheads,
        headdim,
        d_state,
        ngroups,
        d_conv,
        expand,
        rms_norm_eps,
        norm_before_gate: false,
    };
    dims.validate()?;

    validate_tensor_shapes(&dims, layer_idx, &s)?;
    Ok(dims)
}

fn validate_tensor_shapes(
    dims: &Mamba2Dims,
    layer_idx: usize,
    s: &LoadedShapes<'_>,
) -> Result<(), InferError> {
    if s.in_dim != dims.hidden_size
        || s.out_proj_out != dims.hidden_size
        || s.in_proj_out != dims.in_proj_dim()
        || s.out_proj_in != dims.d_inner()
    {
        return Err(InferError::InvalidArtifact(format!(
            "Mamba-2 layer {layer_idx} projection shape mismatch: in_proj=({},{}) expected ({},{}), out_proj=({},{}) expected ({},{})",
            s.in_proj_out,
            s.in_dim,
            dims.in_proj_dim(),
            dims.hidden_size,
            s.out_proj_out,
            s.out_proj_in,
            dims.hidden_size,
            dims.d_inner()
        )));
    }
    let conv_dim = dims.conv_dim();
    let valid_conv_shape = s.conv_shape == [conv_dim, dims.d_conv]
        || s.conv_shape == [conv_dim, 1, dims.d_conv];
    if !valid_conv_shape || s.conv_len != conv_dim.saturating_mul(dims.d_conv) {
        return Err(InferError::InvalidArtifact(format!(
            "Mamba-2 layer {layer_idx} conv1d.weight shape {:?} (len={}) != expected [{conv_dim}, 1, {}]",
            s.conv_shape, s.conv_len, dims.d_conv
        )));
    }
    if let Some(bias_len) = s.conv_bias_len
        && bias_len != conv_dim
    {
        return Err(InferError::InvalidArtifact(format!(
            "Mamba-2 layer {layer_idx} conv1d.bias len {bias_len} != {conv_dim}"
        )));
    }
    let valid_d = s.d_len == dims.nheads || s.d_len == dims.d_inner();
    let valid_norm = s.norm_w_len == dims.d_inner() || s.norm_w_len == dims.group_size();
    if s.a_len != dims.nheads || s.dt_bias_len != dims.nheads || !valid_d || !valid_norm {
        return Err(InferError::InvalidArtifact(format!(
            "Mamba-2 layer {layer_idx} vector dim mismatch: A={} dt_bias={} D={} norm={} (nheads={}, d_inner={})",
            s.a_len,
            s.dt_bias_len,
            s.d_len,
            s.norm_w_len,
            dims.nheads,
            dims.d_inner()
        )));
    }
    Ok(())
}

fn opt_read_f32(store: &SafeTensorsStore, name: &str) -> Result<Option<Vec<f32>>, InferError> {
    if store.contains(name) {
        Ok(Some(store.read_f32(name)?.1))
    } else {
        Ok(None)
    }
}

fn load_linear_from_store(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let bias = opt_read_f32(store, &format!("{prefix}.bias"))?;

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

    if let Some(view) = store.ggml_2d_view(&weight_name) {
        let is_prequant_gguf = !matches!(
            view.kind,
            GgmlQuantKind::F32 | GgmlQuantKind::F16 | GgmlQuantKind::Bf16
        );
        if is_prequant_gguf
            || (quant == QuantizationMode::Float && view.kind != GgmlQuantKind::F32)
        {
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
