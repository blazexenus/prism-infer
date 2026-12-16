//! Exact GGML block dequantization into `f32` for all 25 HAL-supported tensor formats.
//!
//! Delegates directly to `prism_hal::dequant_ggml_row` so there is a single
//! canonical dequantization implementation across L2 and L5.

use prism_hal::dequant_ggml_row;

use crate::error::InferError;

use super::GgmlType;

/// Dequantizes `n_blocks` contiguous GGML blocks from `raw` into `out` (`out.len() == n_blocks * blk_elems`).
pub(super) fn dequantize_blocks(
    ggml_type: GgmlType,
    raw: &[u8],
    out: &mut [f32],
) -> Result<(), InferError> {
    if out.is_empty() {
        return Ok(());
    }
    if let Some(kind) = ggml_type.to_hal_quant_kind() {
        dequant_ggml_row(kind, out.len(), raw, out)?;
        return Ok(());
    }
    match ggml_type {
        GgmlType::Other(code) => Err(InferError::UnsupportedArchitecture(format!(
            "unsupported GGML tensor type code {code}"
        ))),
        other => Err(InferError::UnsupportedArchitecture(format!(
            "unsupported GGML tensor type {other:?}"
        ))),
    }
}
