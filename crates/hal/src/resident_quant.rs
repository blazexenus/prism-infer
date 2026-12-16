//! Device-resident quantized GEMV helpers (`FP8`, `NVFP4`, `W4A32`).

use crate::ffi::GemvResidentQuantFn;
use crate::{HalBufferDtype, HalDevice, HalError, HalResidentBuffer, W8GemvShape};

/// Dispatch descriptor for a resident quantized GEMV kernel.
pub(crate) struct ResidentGemvSpec<'a> {
    pub(crate) kernel: GemvResidentQuantFn,
    pub(crate) label: &'a str,
    pub(crate) shape: W8GemvShape,
    pub(crate) weight_dtype: HalBufferDtype,
    pub(crate) packed_nibbles: bool,
}

fn resolve_resident_kernel(
    supported: bool,
    kernel: Option<GemvResidentQuantFn>,
    unsupported_msg: &str,
    missing_symbol_msg: &str,
) -> Result<GemvResidentQuantFn, HalError> {
    if !supported {
        return Err(HalError::Unavailable(unsupported_msg.to_owned()));
    }
    kernel.ok_or_else(|| HalError::Unavailable(missing_symbol_msg.to_owned()))
}

impl HalDevice {
    /// Returns `true` when the active GPU HAL backend supports native device-resident FP8 GEMV.
    #[must_use]
    pub fn supports_fp8_resident(&self) -> bool {
        self.info.supports_hw_fp8 && self.vtable.gemv_fp8_resident_fn.is_some()
    }

    /// Returns `true` when the active GPU HAL backend supports native device-resident NVFP4 GEMV.
    #[must_use]
    pub fn supports_nvfp4_resident(&self) -> bool {
        self.info.supports_hw_nvfp4 && self.vtable.gemv_nvfp4_resident_fn.is_some()
    }

    pub(crate) fn gemv_resident_quant(
        &self,
        spec: ResidentGemvSpec<'_>,
        x: &[f32],
        weights: &HalResidentBuffer,
        scales: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let W8GemvShape {
            out_dim,
            in_dim,
            group_size,
        } = spec.shape;
        if out_dim == 0 || in_dim == 0 || x.len() < in_dim || y.len() < out_dim || group_size == 0 {
            return Err(HalError::InvalidArgument(format!(
                "{} buffer length mismatch",
                spec.label
            )));
        }
        let row_w = if spec.packed_nibbles {
            in_dim.div_ceil(2)
        } else {
            in_dim
        };
        let req_w = out_dim.checked_mul(row_w).ok_or_else(|| {
            HalError::InvalidArgument(format!("{} weight size overflow", spec.label))
        })?;
        let req_s = out_dim
            .checked_mul(in_dim.div_ceil(group_size))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                HalError::InvalidArgument(format!("{} scale size overflow", spec.label))
            })?;
        weights.validate_for(
            self.info.backend,
            spec.weight_dtype,
            req_w,
            &format!("{}(weights)", spec.label),
        )?;
        scales.validate_for(
            self.info.backend,
            HalBufferDtype::F32,
            req_s,
            &format!("{}(scales)", spec.label),
        )?;
        let rc = unsafe {
            (spec.kernel)(
                out_dim,
                in_dim,
                group_size,
                x.as_ptr(),
                weights.handle(),
                scales.handle(),
                y.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "{} returned {rc}",
                spec.label
            )));
        }
        Ok(())
    }

    /// Resident zero-copy FP8 E4M3 GEMV via symbol-probed `prism_cuda_dispatch_gemv_fp8`.
    pub fn gemv_fp8_resident(
        &self,
        shape: W8GemvShape,
        x: &[f32],
        weights_fp8: &HalResidentBuffer,
        scales: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let kernel = resolve_resident_kernel(
            self.info.supports_hw_fp8,
            self.vtable.gemv_fp8_resident_fn,
            "hardware FP8 not supported by active HAL device",
            "prism_cuda_dispatch_gemv_fp8 not exported by HAL",
        )?;
        self.gemv_resident_quant(
            ResidentGemvSpec {
                kernel,
                label: "gemv_fp8_resident",
                shape,
                weight_dtype: HalBufferDtype::U8,
                packed_nibbles: false,
            },
            x,
            weights_fp8,
            scales,
            y,
        )
    }

    /// Resident zero-copy NVFP4 E2M1 GEMV via symbol-probed `prism_cuda_dispatch_gemv_nvfp4`.
    pub fn gemv_nvfp4_resident(
        &self,
        shape: W8GemvShape,
        x: &[f32],
        weights_nvfp4: &HalResidentBuffer,
        scales: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let kernel = resolve_resident_kernel(
            self.info.supports_hw_nvfp4,
            self.vtable.gemv_nvfp4_resident_fn,
            "hardware NVFP4 not supported by active HAL device",
            "prism_cuda_dispatch_gemv_nvfp4 not exported by HAL",
        )?;
        self.gemv_resident_quant(
            ResidentGemvSpec {
                kernel,
                label: "gemv_nvfp4_resident",
                shape,
                weight_dtype: HalBufferDtype::U8,
                packed_nibbles: true,
            },
            x,
            weights_nvfp4,
            scales,
            y,
        )
    }
}
