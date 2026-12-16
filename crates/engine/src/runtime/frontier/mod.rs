//! Frontier Phase 2C operator module (`mHC`, `Engram`, `DSpark`).

pub mod dspark;
pub mod engram;
pub mod mhc;

pub use dspark::{
    DSparkBlockDrafter, DSparkCandidate, DSparkConfig, DSparkDraftBlock, DSparkShadow, DSparkState,
};
pub use engram::{
    EngramConfig, EngramConvSmoother, EngramHashLayout, EngramLayer, EngramProjections,
    EngramRequestState, EngramShadow, EngramTable, O1ByteBacking,
};
pub use mhc::{DEFAULT_MHC_SINKHORN_ITERS, MhcConfig, MhcResidualBlock, sinkhorn_knopp_project};

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

#[inline]
pub(crate) fn safe_sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(crate) fn safe_silu(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    x * safe_sigmoid(x)
}

pub(crate) fn load_linear_f32(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let (shape, weights) = store.read_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    let bias = if store.contains(&format!("{prefix}.bias")) {
        let (b_shape, b_vals) = store.read_f32(&format!("{prefix}.bias"))?;
        if b_shape.len() != 1 || b_vals.len() != shape[0] {
            return Err(InferError::InvalidArtifact(format!(
                "expected 1D bias [{}] for {prefix}.bias, got {b_shape:?}",
                shape[0]
            )));
        }
        Some(b_vals)
    } else {
        None
    };
    LinearLayer::from_f32(device, shape[0], shape[1], weights, bias, quant)
}

pub(crate) fn log_softmax_argmax(logits: &[f32]) -> Result<(u32, f32, f32), InferError> {
    if logits.is_empty() {
        return Err(InferError::InvalidRequest(
            "cannot compute log_softmax_argmax over empty logits".to_owned(),
        ));
    }
    let mut max_idx = 0usize;
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        if !raw.is_finite() {
            continue;
        }
        let v = f64::from(raw);
        if v > max_val {
            max_val = v;
            max_idx = idx;
        }
    }
    if !max_val.is_finite() {
        return Err(InferError::InvalidArtifact(
            "logits contain only non-finite values".to_owned(),
        ));
    }
    let mut sum_exp = 0.0_f64;
    for &raw in logits {
        if raw.is_finite() {
            sum_exp += (f64::from(raw) - max_val).exp();
        }
    }
    let log_z = sum_exp.ln();
    let best_log_prob = (-log_z) as f32;
    let best_prob = (f64::from(best_log_prob).exp() as f32).clamp(0.0, 1.0);
    let token_id = u32::try_from(max_idx)
        .map_err(|_| InferError::InvalidRequest("vocab index exceeds u32".to_owned()))?;
    Ok((token_id, best_log_prob, best_prob))
}

#[cfg(test)]
mod tests;
