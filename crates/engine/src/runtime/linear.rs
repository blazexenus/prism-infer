//! L4 Linear projection layer supporting F32 (Metal resident / Accelerate GEMM),
//! `.prism v2` W8/W4 Hadamard (Metal resident simdgroup / Rayon + ARM64 NEON GEMV),
//! native Safetensors `FP8`/`NVFP4`/`MXFP4`, and zero-double-quantization GGML raw blocks (`GgmlQuant`).

mod native_quant;

use prism_hal::{
    GemmShape, GgmlQuantKind, HalBufferDtype, HalDevice, HalResidentBuffer, W8GemvShape,
    dequant_ggml_row, gemm_ggml_cpu_simd, gemv_ggml_cpu_simd,
};
use prism_protocol::QuantizationMode;
use rayon::prelude::*;

use crate::error::InferError;
use crate::loader::gguf::GgmlRawView;
use crate::loader::prism_pack::{
    DEFAULT_GROUP_SIZE, DEFAULT_WHT_BLOCK_SIZE, QuantizedW4Matrix, QuantizedW8Matrix,
    quantize_matrix_w4_hadamard, quantize_matrix_w8_hadamard,
};
use crate::loader::safetensors::{NativeQuantKind, NativeQuantView};

use self::native_quant::{
    NativeBatchArgs, NativeQuantMat, dequant_native_quant_matrix, forward_batch_dequant_gemm,
    forward_vec_fp8, forward_vec_nvfp4, fp8_row_dot, nvfp4_row_dot,
};

/// Minimum MACs before dispatching single-vector GEMV to Metal GPU.
/// For 3B+ models (`hidden=2048, inter=11008`, ~22M MACs per MLP projection),
/// resident Metal simdgroup + fused SwiGLU saturates UMA bandwidth.
const METAL_RESIDENT_GEMV_MIN_OPS: usize = 8 * 1024 * 1024;
const RAYON_W8_ROW_CHUNK: usize = 32;
const W8_BATCH_DEQUANT_BLOCK_ROWS: usize = 512;

#[derive(Debug)]
pub struct NativeQuantMatrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    pub ue8m0: bool,
    pub weights: Vec<u8>,
    pub scales: Vec<f32>,
}

#[derive(Debug)]
pub enum LinearStorage {
    F32 {
        out_dim: usize,
        in_dim: usize,
        weights: Vec<f32>,
        resident: Option<HalResidentBuffer>,
    },
    W8Hadamard {
        mat: Box<QuantizedW8Matrix>,
        resident_w: Option<HalResidentBuffer>,
        resident_s: Option<HalResidentBuffer>,
    },
    W4Hadamard {
        mat: Box<QuantizedW4Matrix>,
        resident_w: Option<HalResidentBuffer>,
        resident_s: Option<HalResidentBuffer>,
    },
    /// Zero-copy, zero-double-quantization GGML block matrix (all 14 HAL GGML formats).
    GgmlQuant {
        view: GgmlRawView,
        resident: Option<HalResidentBuffer>,
    },
    /// Native Safetensors FP8 E4M3 matrix (`[out_dim, in_dim]`) with f32/UE8M0 group scales.
    Fp8 {
        mat: Box<NativeQuantMatrix>,
        resident_w: Option<HalResidentBuffer>,
        resident_s: Option<HalResidentBuffer>,
    },
    /// Native Safetensors packed E2M1 matrix (`NVFP4` / `MXFP4`) with f32 group scales.
    Nvfp4 {
        mat: Box<NativeQuantMatrix>,
        resident_w: Option<HalResidentBuffer>,
        resident_s: Option<HalResidentBuffer>,
    },
}

#[derive(Debug)]
pub struct LinearLayer {
    pub storage: LinearStorage,
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    /// Releases any per-layer GPU resident buffers (used before Full-GPU graph takes VRAM ownership).
    pub fn release_resident(&mut self) {
            match &mut self.storage {
                LinearStorage::F32 { resident, .. } => *resident = None,
                LinearStorage::W8Hadamard {
                    resident_w,
                    resident_s,
                    ..
                }
                | LinearStorage::W4Hadamard {
                    resident_w,
                    resident_s,
                    ..
                }
                | LinearStorage::Fp8 {
                    resident_w,
                    resident_s,
                    ..
                }
                | LinearStorage::Nvfp4 {
                    resident_w,
                    resident_s,
                    ..
                } => {
                    *resident_w = None;
                    *resident_s = None;
                }
                LinearStorage::GgmlQuant { resident, .. } => *resident = None,
            }
        }
    
        /// Registers GPU-resident weight buffers if this layer is eligible and not yet resident.
        pub fn register_resident_if_eligible(&mut self, device: &HalDevice) {
            match &mut self.storage {
                LinearStorage::F32 {
                    out_dim,
                    in_dim,
                    weights,
                    resident,
                } => {
                    if resident.is_none()
                        && out_dim.saturating_mul(*in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS
                    {
                        *resident = device.register_f32_buffer(weights);
                    }
                }
                LinearStorage::W8Hadamard {
                    mat,
                    resident_w,
                    resident_s,
                } => {
                    if mat.out_dim.saturating_mul(mat.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS {
                        if resident_w.is_none() {
                            *resident_w = mat
                                .mmap_span
                                .as_ref()
                                .and_then(|sp| {
                                    device.register_mmap_slice(
                                        &sp.mmap,
                                        sp.data_offset,
                                        sp.data_len,
                                        HalBufferDtype::I8,
                                    )
                                })
                                .or_else(|| device.register_i8_buffer(&mat.weights_q8));
                        }
                        if resident_s.is_none() {
                            *resident_s = mat
                                .mmap_span
                                .as_ref()
                                .and_then(|sp| {
                                    device.register_mmap_slice(
                                        &sp.mmap,
                                        sp.scales_offset,
                                        sp.scales_len,
                                        HalBufferDtype::F32,
                                    )
                                })
                                .or_else(|| device.register_f32_buffer(&mat.scales));
                        }
                    }
                }
                LinearStorage::W4Hadamard {
                    mat,
                    resident_w,
                    resident_s,
                } => {
                    if mat.out_dim.saturating_mul(mat.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS {
                        if resident_w.is_none() {
                            *resident_w = mat
                                .mmap_span
                                .as_ref()
                                .and_then(|sp| {
                                    device.register_mmap_slice(
                                        &sp.mmap,
                                        sp.data_offset,
                                        sp.data_len,
                                        HalBufferDtype::U8,
                                    )
                                })
                                .or_else(|| device.register_u8_buffer(&mat.weights_q4_packed));
                        }
                        if resident_s.is_none() {
                            *resident_s = mat
                                .mmap_span
                                .as_ref()
                                .and_then(|sp| {
                                    device.register_mmap_slice(
                                        &sp.mmap,
                                        sp.scales_offset,
                                        sp.scales_len,
                                        HalBufferDtype::F32,
                                    )
                                })
                                .or_else(|| device.register_f32_buffer(&mat.scales));
                        }
                    }
                }
                LinearStorage::GgmlQuant { view, resident } => {
                    if resident.is_none()
                        && device.supports_ggml_resident()
                        && view.out_dim.saturating_mul(view.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS
                    {
                        *resident = device.register_u8_buffer(view.as_bytes());
                    }
                }
                LinearStorage::Fp8 {
                    mat,
                    resident_w,
                    resident_s,
                } => {
                    if mat.out_dim.saturating_mul(mat.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS
                        && device.supports_fp8_resident()
                    {
                        if resident_w.is_none() {
                            *resident_w = device.register_u8_buffer(&mat.weights);
                        }
                        if resident_s.is_none() {
                            *resident_s = device.register_f32_buffer(&mat.scales);
                        }
                    }
                }
                LinearStorage::Nvfp4 {
                    mat,
                    resident_w,
                    resident_s,
                } => {
                    if mat.out_dim.saturating_mul(mat.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS
                        && device.supports_nvfp4_resident()
                    {
                        if resident_w.is_none() {
                            *resident_w = device.register_u8_buffer(&mat.weights);
                        }
                        if resident_s.is_none() {
                            *resident_s = device.register_f32_buffer(&mat.scales);
                        }
                    }
                }
            }
        }
    
        /// Advises the OS page cache (`MADV_DONTNEED`) to release any mmap pages backing this layer.
        pub fn advise_dontneed(&self) {
            match &self.storage {
                LinearStorage::GgmlQuant { view, .. } => view.advise_dontneed(),
                LinearStorage::W8Hadamard { mat, .. } => {
                    if let Some(sp) = &mat.mmap_span {
                        sp.mmap.advise_dontneed(sp.data_offset, sp.data_len);
                        sp.mmap.advise_dontneed(sp.scales_offset, sp.scales_len);
                    }
                }
                LinearStorage::W4Hadamard { mat, .. } => {
                    if let Some(sp) = &mat.mmap_span {
                        sp.mmap.advise_dontneed(sp.data_offset, sp.data_len);
                        sp.mmap.advise_dontneed(sp.scales_offset, sp.scales_len);
                    }
                }
                LinearStorage::F32 { .. }
                | LinearStorage::Fp8 { .. }
                | LinearStorage::Nvfp4 { .. } => {}
            }
        }

    pub fn from_f32(
        device: &HalDevice,
        out_dim: usize,
        in_dim: usize,
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        let storage = match quant {
            QuantizationMode::Float | QuantizationMode::GgufNative => {
                let resident = if out_dim.saturating_mul(in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS {
                    device.register_f32_buffer(&weights)
                } else {
                    None
                };
                LinearStorage::F32 {
                    out_dim,
                    in_dim,
                    weights,
                    resident,
                }
            }
            QuantizationMode::Auto
            | QuantizationMode::W8a16
            | QuantizationMode::W8HadamardAuto
            | QuantizationMode::Fp8Native => {
                let mat = quantize_matrix_w8_hadamard(
                    device,
                    out_dim,
                    in_dim,
                    &weights,
                    DEFAULT_GROUP_SIZE,
                    DEFAULT_WHT_BLOCK_SIZE,
                )?;
                Self::storage_from_w8(device, mat)
            }
            QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native => {
                let mat = quantize_matrix_w4_hadamard(
                    device,
                    out_dim,
                    in_dim,
                    &weights,
                    DEFAULT_GROUP_SIZE,
                    DEFAULT_WHT_BLOCK_SIZE,
                )?;
                Self::storage_from_w4(device, mat)
            }
        };
        Ok(Self { storage, bias })
    }

    pub fn from_w8_matrix(
        device: &HalDevice,
        mat: QuantizedW8Matrix,
        bias: Option<Vec<f32>>,
    ) -> Self {
        Self {
            storage: Self::storage_from_w8(device, mat),
            bias,
        }
    }

    pub fn from_w4_matrix(
        device: &HalDevice,
        mat: QuantizedW4Matrix,
        bias: Option<Vec<f32>>,
    ) -> Self {
        Self {
            storage: Self::storage_from_w4(device, mat),
            bias,
        }
    }

    pub fn from_ggml_view(device: &HalDevice, view: GgmlRawView, bias: Option<Vec<f32>>) -> Self {
            Self::from_ggml_view_with_resident(device, view, bias, true)
        }
    
        pub fn from_ggml_view_with_resident(
            device: &HalDevice,
            view: GgmlRawView,
            bias: Option<Vec<f32>>,
            eager_resident: bool,
        ) -> Self {
            let resident = if eager_resident
                && device.supports_ggml_resident()
                && view.out_dim.saturating_mul(view.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS
            {
                device.register_u8_buffer(view.as_bytes())
            } else {
                None
            };
            Self {
                storage: LinearStorage::GgmlQuant { view, resident },
                bias,
            }
        }

    pub fn from_native_quant_view(
        device: &HalDevice,
        view: NativeQuantView,
        bias: Option<Vec<f32>>,
    ) -> Self {
        let out_dim = view.out_dim;
        let in_dim = view.in_dim;
        let group_size = view.group_size.max(1);
        let weights = view.weights.as_bytes().to_vec();
        let scales = view.scales_f32;
        let large_enough = out_dim.saturating_mul(in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS;
        let storage = match view.kind {
            NativeQuantKind::Fp8E4M3 { ue8m0_scales } => {
                let (resident_w, resident_s) = if large_enough && device.supports_fp8_resident() {
                    (
                        device.register_u8_buffer(&weights),
                        device.register_f32_buffer(&scales),
                    )
                } else {
                    (None, None)
                };
                LinearStorage::Fp8 {
                    mat: Box::new(NativeQuantMatrix {
                        out_dim,
                        in_dim,
                        group_size,
                        ue8m0: ue8m0_scales,
                        weights,
                        scales,
                    }),
                    resident_w,
                    resident_s,
                }
            }
            NativeQuantKind::Nvfp4E2M1 | NativeQuantKind::Mxfp4E2M1 => {
                let (resident_w, resident_s) = if large_enough && device.supports_nvfp4_resident() {
                    (
                        device.register_u8_buffer(&weights),
                        device.register_f32_buffer(&scales),
                    )
                } else {
                    (None, None)
                };
                LinearStorage::Nvfp4 {
                    mat: Box::new(NativeQuantMatrix {
                        out_dim,
                        in_dim,
                        group_size,
                        ue8m0: false,
                        weights,
                        scales,
                    }),
                    resident_w,
                    resident_s,
                }
            }
        };
        Self { storage, bias }
    }

    fn storage_from_w8(device: &HalDevice, mat: QuantizedW8Matrix) -> LinearStorage {
        let (resident_w, resident_s) =
            if mat.out_dim.saturating_mul(mat.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS {
                let rw = mat
                    .mmap_span
                    .as_ref()
                    .and_then(|sp| {
                        device.register_mmap_slice(
                            &sp.mmap,
                            sp.data_offset,
                            sp.data_len,
                            HalBufferDtype::I8,
                        )
                    })
                    .or_else(|| device.register_i8_buffer(&mat.weights_q8));
                let rs = mat
                    .mmap_span
                    .as_ref()
                    .and_then(|sp| {
                        device.register_mmap_slice(
                            &sp.mmap,
                            sp.scales_offset,
                            sp.scales_len,
                            HalBufferDtype::F32,
                        )
                    })
                    .or_else(|| device.register_f32_buffer(&mat.scales));
                (rw, rs)
            } else {
                (None, None)
            };
        LinearStorage::W8Hadamard {
            mat: Box::new(mat),
            resident_w,
            resident_s,
        }
    }

    fn storage_from_w4(device: &HalDevice, mat: QuantizedW4Matrix) -> LinearStorage {
        let (resident_w, resident_s) =
            if mat.out_dim.saturating_mul(mat.in_dim) >= METAL_RESIDENT_GEMV_MIN_OPS {
                let rw = mat
                    .mmap_span
                    .as_ref()
                    .and_then(|sp| {
                        device.register_mmap_slice(
                            &sp.mmap,
                            sp.data_offset,
                            sp.data_len,
                            HalBufferDtype::U8,
                        )
                    })
                    .or_else(|| device.register_u8_buffer(&mat.weights_q4_packed));
                let rs = mat
                    .mmap_span
                    .as_ref()
                    .and_then(|sp| {
                        device.register_mmap_slice(
                            &sp.mmap,
                            sp.scales_offset,
                            sp.scales_len,
                            HalBufferDtype::F32,
                        )
                    })
                    .or_else(|| device.register_f32_buffer(&mat.scales));
                (rw, rs)
            } else {
                (None, None)
            };
        LinearStorage::W4Hadamard {
            mat: Box::new(mat),
            resident_w,
            resident_s,
        }
    }

    pub const fn out_dim(&self) -> usize {
        match &self.storage {
            LinearStorage::F32 { out_dim, .. } => *out_dim,
            LinearStorage::W8Hadamard { mat, .. } => mat.out_dim,
            LinearStorage::W4Hadamard { mat, .. } => mat.out_dim,
            LinearStorage::GgmlQuant { view, .. } => view.out_dim,
            LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => mat.out_dim,
        }
    }

    pub const fn in_dim(&self) -> usize {
        match &self.storage {
            LinearStorage::F32 { in_dim, .. } => *in_dim,
            LinearStorage::W8Hadamard { mat, .. } => mat.in_dim,
            LinearStorage::W4Hadamard { mat, .. } => mat.in_dim,
            LinearStorage::GgmlQuant { view, .. } => view.in_dim,
            LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => mat.in_dim,
        }
    }

    pub const fn ggml_kind(&self) -> Option<GgmlQuantKind> {
        match &self.storage {
            LinearStorage::GgmlQuant { view, .. } => Some(view.kind),
            _ => None,
        }
    }

    /// Materializes the `[out_dim, in_dim]` weight matrix in row-major `f32` (undoing any
    /// Walsh-Hadamard rotation or block quantization). Intended for small load-time adapters
    /// such as Qwen4 PLE projections rather than hot decode paths.
    pub fn dequantize_to_f32(&self, device: &HalDevice) -> Result<Vec<f32>, InferError> {
        match &self.storage {
            LinearStorage::F32 {
                out_dim,
                in_dim,
                weights,
                ..
            } => {
                if weights.len() != out_dim.saturating_mul(*in_dim) {
                    return Err(InferError::InvalidArtifact(
                        "F32 linear weight length mismatch".to_owned(),
                    ));
                }
                Ok(weights.clone())
            }
            LinearStorage::GgmlQuant { view, .. } => {
                let row_bytes = view.kind.row_bytes(view.in_dim)?;
                let raw = view.as_bytes();
                let need = view.out_dim.saturating_mul(row_bytes);
                if raw.len() < need {
                    return Err(InferError::InvalidArtifact(
                        "GGML linear weight buffer smaller than declared shape".to_owned(),
                    ));
                }
                let mut out = vec![0.0f32; view.out_dim.saturating_mul(view.in_dim)];
                for r in 0..view.out_dim {
                    dequant_ggml_row(
                        view.kind,
                        view.in_dim,
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &mut out[r * view.in_dim..(r + 1) * view.in_dim],
                    )?;
                }
                Ok(out)
            }
            LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => {
                let is_nvfp4 = matches!(&self.storage, LinearStorage::Nvfp4 { .. });
                dequant_native_quant_matrix(
                    NativeQuantMat {
                        out_dim: mat.out_dim,
                        in_dim: mat.in_dim,
                        group_size: mat.group_size,
                        weights: &mat.weights,
                        scales: &mat.scales,
                        resident_w: None,
                        resident_s: None,
                    },
                    is_nvfp4,
                )
            }
            LinearStorage::W8Hadamard { mat, .. } => {
                if mat.group_size == 0 {
                    return Err(InferError::InvalidArtifact(
                        "W8Hadamard linear group_size must be > 0".to_owned(),
                    ));
                }
                let groups_per_row = mat.in_dim.div_ceil(mat.group_size);
                let mut out = vec![0.0f32; mat.out_dim.saturating_mul(mat.in_dim)];
                for r in 0..mat.out_dim {
                    let w_row = &mat.weights_q8[r * mat.in_dim..(r + 1) * mat.in_dim];
                    let s_row = &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                    let dst = &mut out[r * mat.in_dim..(r + 1) * mat.in_dim];
                    for (g, &scale) in s_row.iter().enumerate() {
                        let start = g * mat.group_size;
                        let end = (start + mat.group_size).min(mat.in_dim);
                        for (j, slot) in dst.iter_mut().enumerate().take(end).skip(start) {
                            *slot = f32::from(w_row[j]) * scale;
                        }
                    }
                    if mat.wht_block_size > 1 {
                        device.wht_block_f32(mat.wht_block_size, dst)?;
                    }
                }
                Ok(out)
            }
            LinearStorage::W4Hadamard { mat, .. } => {
                if mat.group_size == 0 {
                    return Err(InferError::InvalidArtifact(
                        "W4Hadamard linear group_size must be > 0".to_owned(),
                    ));
                }
                let packed_row = mat.in_dim.div_ceil(2);
                let groups_per_row = mat.in_dim.div_ceil(mat.group_size);
                let mut out = vec![0.0f32; mat.out_dim.saturating_mul(mat.in_dim)];
                for r in 0..mat.out_dim {
                    let w_row = &mat.weights_q4_packed[r * packed_row..(r + 1) * packed_row];
                    let s_row = &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                    let dst = &mut out[r * mat.in_dim..(r + 1) * mat.in_dim];
                    for (g, &scale) in s_row.iter().enumerate() {
                        let start = g * mat.group_size;
                        let end = (start + mat.group_size).min(mat.in_dim);
                        for (j, slot) in dst.iter_mut().enumerate().take(end).skip(start) {
                            let byte = w_row[j >> 1];
                            let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                            *slot = ((i32::from(nib)) - 8) as f32 * scale;
                        }
                    }
                    if mat.wht_block_size > 1 {
                        device.wht_block_f32(mat.wht_block_size, dst)?;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Computes `y_r = dot(W[row, :], x) + bias[row]` for a small set of selected output rows.
    /// Avoids full-vocab GEMV when scoring e.g. `yes`/`no` rerank tokens on non-tied `lm_head`.
    pub fn dot_selected_rows(
        &self,
        device: &HalDevice,
        rows: &[usize],
        x: &[f32],
    ) -> Result<Vec<f32>, InferError> {
        let out_dim = self.out_dim();
        let in_dim = self.in_dim();
        if x.len() < in_dim {
            return Err(InferError::InvalidRequest(format!(
                "dot_selected_rows input len {} < in_dim {in_dim}",
                x.len()
            )));
        }
        for &r in rows {
            if r >= out_dim {
                return Err(InferError::InvalidRequest(format!(
                    "dot_selected_rows row {r} out of range (out_dim={out_dim})"
                )));
            }
        }
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let x_slice = &x[..in_dim];
        let mut out = Vec::with_capacity(rows.len());
        match &self.storage {
            LinearStorage::F32 { weights, .. } => {
                for &r in rows {
                    let w_row = &weights[r * in_dim..(r + 1) * in_dim];
                    let mut dot = 0.0f32;
                    for (&xv, &wv) in x_slice.iter().zip(w_row.iter()) {
                        dot += xv * wv;
                    }
                    out.push(dot);
                }
            }
            LinearStorage::W8Hadamard { mat, .. } => {
                if mat.group_size == 0 {
                    return Err(InferError::InvalidArtifact(
                        "W8Hadamard linear group_size must be > 0".to_owned(),
                    ));
                }
                let mut x_rot_buf = Vec::new();
                let x_in: &[f32] = if mat.wht_block_size > 1 {
                    x_rot_buf.extend_from_slice(x_slice);
                    device.wht_block_f32(mat.wht_block_size, &mut x_rot_buf)?;
                    &x_rot_buf
                } else {
                    x_slice
                };
                let groups_per_row = in_dim.div_ceil(mat.group_size);
                for &r in rows {
                    let w_row = &mat.weights_q8[r * in_dim..(r + 1) * in_dim];
                    let s_row = &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                    let mut acc = 0.0f32;
                    for (g, &scale) in s_row.iter().enumerate() {
                        let start = g * mat.group_size;
                        let end = (start + mat.group_size).min(in_dim);
                        let mut dot = 0.0f32;
                        for j in start..end {
                            dot += f32::from(w_row[j]) * x_in[j];
                        }
                        acc += dot * scale;
                    }
                    out.push(acc);
                }
            }
            LinearStorage::W4Hadamard { mat, .. } => {
                if mat.group_size == 0 {
                    return Err(InferError::InvalidArtifact(
                        "W4Hadamard linear group_size must be > 0".to_owned(),
                    ));
                }
                let mut x_rot_buf = Vec::new();
                let x_in: &[f32] = if mat.wht_block_size > 1 {
                    x_rot_buf.extend_from_slice(x_slice);
                    device.wht_block_f32(mat.wht_block_size, &mut x_rot_buf)?;
                    &x_rot_buf
                } else {
                    x_slice
                };
                let packed_row = in_dim.div_ceil(2);
                let groups_per_row = in_dim.div_ceil(mat.group_size);
                for &r in rows {
                    let w_row = &mat.weights_q4_packed[r * packed_row..(r + 1) * packed_row];
                    let s_row = &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                    let mut acc = 0.0f32;
                    for (g, &scale) in s_row.iter().enumerate() {
                        let start = g * mat.group_size;
                        let end = (start + mat.group_size).min(in_dim);
                        let mut dot = 0.0f32;
                        for j in start..end {
                            let byte = w_row[j >> 1];
                            let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                            dot += ((i32::from(nib)) - 8) as f32 * x_in[j];
                        }
                        acc += dot * scale;
                    }
                    out.push(acc);
                }
            }
            LinearStorage::GgmlQuant { view, .. } => {
                let row_bytes = view.kind.row_bytes(in_dim)?;
                let raw = view.as_bytes();
                let mut row_buf = vec![0.0f32; in_dim];
                for &r in rows {
                    let start = r * row_bytes;
                    let end = start + row_bytes;
                    if end > raw.len() {
                        return Err(InferError::InvalidArtifact(
                            "GGML linear row out of bounds".to_owned(),
                        ));
                    }
                    dequant_ggml_row(view.kind, in_dim, &raw[start..end], &mut row_buf)?;
                    let mut dot = 0.0f32;
                    for (&xv, &wv) in x_slice.iter().zip(row_buf.iter()) {
                        dot += xv * wv;
                    }
                    out.push(dot);
                }
            }
            LinearStorage::Fp8 { mat, .. } => {
                let groups_per_row = in_dim.div_ceil(mat.group_size.max(1));
                for &r in rows {
                    let w_row = &mat.weights[r * in_dim..(r + 1) * in_dim];
                    let s_row = &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                    out.push(fp8_row_dot(w_row, s_row, x_slice, in_dim, mat.group_size.max(1)));
                }
            }
            LinearStorage::Nvfp4 { mat, .. } => {
                let packed_row = in_dim.div_ceil(2);
                let groups_per_row = in_dim.div_ceil(mat.group_size.max(1));
                for &r in rows {
                    let w_row = &mat.weights[r * packed_row..(r + 1) * packed_row];
                    let s_row = &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                    out.push(nvfp4_row_dot(w_row, s_row, x_slice, in_dim, mat.group_size.max(1)));
                }
            }
        }
        if let Some(bias) = &self.bias {
            for (val, &r) in out.iter_mut().zip(rows.iter()) {
                if let Some(&b) = bias.get(r) {
                    *val += b;
                }
            }
        }
        Ok(out)
    }

    /// Computes `y = x * W^T + bias` for a single vector `x[in_dim] -> y[out_dim]`.
    pub fn forward_vec(
        &self,
        device: &HalDevice,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), InferError> {
        match &self.storage {
            LinearStorage::F32 {
                out_dim,
                in_dim,
                weights,
                resident,
            } => {
                if let Some(res_buf) = resident {
                    device.gemv_f32_resident(*out_dim, *in_dim, x, res_buf, y)?;
                } else {
                    device.gemm_f32(
                        GemmShape {
                            m: 1,
                            n: *out_dim,
                            k: *in_dim,
                            trans_b: true,
                        },
                        x,
                        weights,
                        y,
                    )?;
                }
            }
            LinearStorage::W8Hadamard {
                mat,
                resident_w,
                resident_s,
            } => {
                let mut x_rot_buf = Vec::new();
                let x_in: &[f32] = if mat.wht_block_size > 1 {
                    x_rot_buf.extend_from_slice(x);
                    device.wht_block_f32(mat.wht_block_size, &mut x_rot_buf)?;
                    &x_rot_buf
                } else {
                    x
                };

                if let (Some(rw), Some(rs)) = (resident_w, resident_s) {
                    device.gemv_w8a32_resident(
                        W8GemvShape {
                            out_dim: mat.out_dim,
                            in_dim: mat.in_dim,
                            group_size: mat.group_size,
                        },
                        x_in,
                        rw,
                        rs,
                        y,
                    )?;
                } else if mat.out_dim >= RAYON_W8_ROW_CHUNK * 2 {
                    let in_dim = mat.in_dim;
                    let group_size = mat.group_size;
                    let groups_per_row = in_dim.div_ceil(group_size);
                    let w_all = &mat.weights_q8;
                    let s_all = &mat.scales;
                    y[..mat.out_dim]
                        .par_chunks_mut(RAYON_W8_ROW_CHUNK)
                        .enumerate()
                        .try_for_each(|(chunk_idx, y_chunk)| -> Result<(), InferError> {
                            let row_start = chunk_idx * RAYON_W8_ROW_CHUNK;
                            let rows = y_chunk.len();
                            let w_slice = &w_all[row_start * in_dim..(row_start + rows) * in_dim];
                            let s_slice = &s_all
                                [row_start * groups_per_row..(row_start + rows) * groups_per_row];
                            device.gemv_w8a32(
                                W8GemvShape {
                                    out_dim: rows,
                                    in_dim,
                                    group_size,
                                },
                                x_in,
                                w_slice,
                                s_slice,
                                y_chunk,
                            )?;
                            Ok(())
                        })?;
                } else {
                    device.gemv_w8a32(
                        W8GemvShape {
                            out_dim: mat.out_dim,
                            in_dim: mat.in_dim,
                            group_size: mat.group_size,
                        },
                        x_in,
                        &mat.weights_q8,
                        &mat.scales,
                        y,
                    )?;
                }
            }
            LinearStorage::W4Hadamard {
                mat,
                resident_w,
                resident_s,
            } => {
                let mut x_rot_buf = Vec::new();
                let x_in: &[f32] = if mat.wht_block_size > 1 {
                    x_rot_buf.extend_from_slice(x);
                    device.wht_block_f32(mat.wht_block_size, &mut x_rot_buf)?;
                    &x_rot_buf
                } else {
                    x
                };

                if let (Some(rw), Some(rs)) = (resident_w, resident_s) {
                    device.gemv_w4a32_resident(
                        W8GemvShape {
                            out_dim: mat.out_dim,
                            in_dim: mat.in_dim,
                            group_size: mat.group_size,
                        },
                        x_in,
                        rw,
                        rs,
                        y,
                    )?;
                } else if mat.out_dim >= RAYON_W8_ROW_CHUNK * 2 {
                    let in_dim = mat.in_dim;
                    let group_size = mat.group_size;
                    let packed_row_bytes = in_dim.div_ceil(2);
                    let groups_per_row = in_dim.div_ceil(group_size);
                    let w_all = &mat.weights_q4_packed;
                    let s_all = &mat.scales;
                    y[..mat.out_dim]
                        .par_chunks_mut(RAYON_W8_ROW_CHUNK)
                        .enumerate()
                        .try_for_each(|(chunk_idx, y_chunk)| -> Result<(), InferError> {
                            let row_start = chunk_idx * RAYON_W8_ROW_CHUNK;
                            let rows = y_chunk.len();
                            let w_slice = &w_all[row_start * packed_row_bytes
                                ..(row_start + rows) * packed_row_bytes];
                            let s_slice = &s_all
                                [row_start * groups_per_row..(row_start + rows) * groups_per_row];
                            device.gemv_w4a32(
                                W8GemvShape {
                                    out_dim: rows,
                                    in_dim,
                                    group_size,
                                },
                                x_in,
                                w_slice,
                                s_slice,
                                y_chunk,
                            )?;
                            Ok(())
                        })?;
                } else {
                    device.gemv_w4a32(
                        W8GemvShape {
                            out_dim: mat.out_dim,
                            in_dim: mat.in_dim,
                            group_size: mat.group_size,
                        },
                        x_in,
                        &mat.weights_q4_packed,
                        &mat.scales,
                        y,
                    )?;
                }
            }
            LinearStorage::GgmlQuant { view, resident } => {
                if let Some(buf) = resident {
                    device.gemv_ggml_resident(
                        view.kind,
                        view.out_dim,
                        view.in_dim,
                        x,
                        buf,
                        &mut y[..view.out_dim],
                    )?;
                } else {
                    gemv_ggml_cpu_simd(
                        view.kind,
                        view.out_dim,
                        view.in_dim,
                        view.as_bytes(),
                        x,
                        &mut y[..view.out_dim],
                    )?;
                }
            }
            LinearStorage::Fp8 {
                mat,
                resident_w,
                resident_s,
            } => {
                forward_vec_fp8(
                    device,
                    NativeQuantMat {
                        out_dim: mat.out_dim,
                        in_dim: mat.in_dim,
                        group_size: mat.group_size,
                        weights: &mat.weights,
                        scales: &mat.scales,
                        resident_w: resident_w.as_ref(),
                        resident_s: resident_s.as_ref(),
                    },
                    x,
                    y,
                )?;
            }
            LinearStorage::Nvfp4 {
                mat,
                resident_w,
                resident_s,
            } => {
                forward_vec_nvfp4(
                    device,
                    NativeQuantMat {
                        out_dim: mat.out_dim,
                        in_dim: mat.in_dim,
                        group_size: mat.group_size,
                        weights: &mat.weights,
                        scales: &mat.scales,
                        resident_w: resident_w.as_ref(),
                        resident_s: resident_s.as_ref(),
                    },
                    x,
                    y,
                )?;
            }
        }
        if let Some(bias) = &self.bias {
            for (yv, &bv) in y.iter_mut().zip(bias.iter()) {
                *yv += bv;
            }
        }
        Ok(())
    }

    /// Computes batched `Y[seq, out_dim] = X[seq, in_dim] * W^T + bias` using default crossover `4`.
    pub fn forward_batch(
        &self,
        device: &HalDevice,
        seq_len: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), InferError> {
        self.forward_batch_with_crossover(device, seq_len, 4, x, y)
    }

    /// Computes batched `Y[seq, out_dim] = X[seq, in_dim] * W^T + bias` using calibrated `gemm_crossover`.
    pub fn forward_batch_with_crossover(
            &self,
            device: &HalDevice,
            seq_len: usize,
            gemm_crossover: usize,
            x: &[f32],
            y: &mut [f32],
        ) -> Result<(), InferError> {
            let crossover = gemm_crossover.max(2);
            let use_gemm = seq_len >= crossover;
            crate::scheduler::telemetry::global_telemetry().record_gemm_dispatch(use_gemm);
            match &self.storage {
                LinearStorage::F32 {
                    out_dim,
                    in_dim,
                    weights,
                    ..
                } => {
                    device.gemm_f32(
                        GemmShape {
                            m: seq_len,
                            n: *out_dim,
                            k: *in_dim,
                            trans_b: true,
                        },
                        x,
                        weights,
                        y,
                    )?;
                    if let Some(bias) = &self.bias {
                        for s in 0..seq_len {
                            let row = &mut y[s * *out_dim..(s + 1) * *out_dim];
                            for (yv, &bv) in row.iter_mut().zip(bias.iter()) {
                                *yv += bv;
                            }
                        }
                    }
                }
                LinearStorage::W8Hadamard { mat, .. } => {
                    if !use_gemm {
                        for s in 0..seq_len {
                            let x_row = &x[s * mat.in_dim..(s + 1) * mat.in_dim];
                            let y_row = &mut y[s * mat.out_dim..(s + 1) * mat.out_dim];
                            self.forward_vec(device, x_row, y_row)?;
                        }
                        return Ok(());
                    }
    
                    // Rotate all input rows once if WHT is enabled
                    let in_dim = mat.in_dim;
                    let out_dim = mat.out_dim;
                    let group_size = mat.group_size;
                    let groups_per_row = in_dim.div_ceil(group_size);
                    let mut x_rot_storage = Vec::new();
                    let x_mat: &[f32] = if mat.wht_block_size > 1 {
                        x_rot_storage.extend_from_slice(&x[..seq_len * in_dim]);
                        device.wht_block_f32(mat.wht_block_size, &mut x_rot_storage)?;
                        &x_rot_storage
                    } else {
                        x
                    };
    
                    // Blocked dequantize into L2-resident tile + AMX/BLAS SGEMM
                    let mut w_tile = vec![0.0f32; W8_BATCH_DEQUANT_BLOCK_ROWS * in_dim];
                    let mut y_tile = vec![0.0f32; seq_len * W8_BATCH_DEQUANT_BLOCK_ROWS];
                    let mut row_start = 0usize;
                    while row_start < out_dim {
                        let rows = (out_dim - row_start).min(W8_BATCH_DEQUANT_BLOCK_ROWS);
                        let tile_slice = &mut w_tile[..rows * in_dim];
                        tile_slice
                            .par_chunks_mut(in_dim)
                            .enumerate()
                            .for_each(|(r_off, dst_row)| {
                                let r = row_start + r_off;
                                let w_row = &mat.weights_q8[r * in_dim..(r + 1) * in_dim];
                                let s_row =
                                    &mat.scales[r * groups_per_row..(r + 1) * groups_per_row];
                                for (g, &scale) in s_row.iter().enumerate() {
                                    let start = g * group_size;
                                    let end = (start + group_size).min(in_dim);
                                    for j in start..end {
                                        dst_row[j] = f32::from(w_row[j]) * scale;
                                    }
                                }
                            });
    
                        device.gemm_f32(
                            GemmShape {
                                m: seq_len,
                                n: rows,
                                k: in_dim,
                                trans_b: true,
                            },
                            x_mat,
                            tile_slice,
                            &mut y_tile[..seq_len * rows],
                        )?;
    
                        for s in 0..seq_len {
                            let dst = &mut y[s * out_dim + row_start..s * out_dim + row_start + rows];
                            let src = &y_tile[s * rows..(s + 1) * rows];
                            dst.copy_from_slice(src);
                            if let Some(bias) = &self.bias {
                                let b_slice = &bias[row_start..row_start + rows];
                                for (yv, &bv) in dst.iter_mut().zip(b_slice.iter()) {
                                    *yv += bv;
                                }
                            }
                        }
                        row_start += rows;
                    }
                }
                LinearStorage::W4Hadamard { mat, .. } => {
                    for s in 0..seq_len {
                        let x_row = &x[s * mat.in_dim..(s + 1) * mat.in_dim];
                        let y_row = &mut y[s * mat.out_dim..(s + 1) * mat.out_dim];
                        self.forward_vec(device, x_row, y_row)?;
                    }
                }
                LinearStorage::GgmlQuant { view, resident } => {
                    if let Some(buf) = resident {
                        for s in 0..seq_len {
                            let x_row = &x[s * view.in_dim..(s + 1) * view.in_dim];
                            let y_row = &mut y[s * view.out_dim..(s + 1) * view.out_dim];
                            device.gemv_ggml_resident(
                                view.kind,
                                view.out_dim,
                                view.in_dim,
                                x_row,
                                buf,
                                y_row,
                            )?;
                        }
                    } else {
                        gemm_ggml_cpu_simd(
                            view.kind,
                            seq_len,
                            view.out_dim,
                            view.in_dim,
                            view.as_bytes(),
                            x,
                            &mut y[..seq_len * view.out_dim],
                        )?;
                    }
                    if let Some(bias) = &self.bias {
                        for s in 0..seq_len {
                            let row = &mut y[s * view.out_dim..(s + 1) * view.out_dim];
                            for (yv, &bv) in row.iter_mut().zip(bias.iter()) {
                                *yv += bv;
                            }
                        }
                    }
                }
                LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => {
                    let is_nvfp4 = matches!(&self.storage, LinearStorage::Nvfp4 { .. });
                    if !use_gemm {
                        for s in 0..seq_len {
                            let x_row = &x[s * mat.in_dim..(s + 1) * mat.in_dim];
                            let y_row = &mut y[s * mat.out_dim..(s + 1) * mat.out_dim];
                            self.forward_vec(device, x_row, y_row)?;
                        }
                        return Ok(());
                    }
                    forward_batch_dequant_gemm(
                        device,
                        NativeQuantMat {
                            out_dim: mat.out_dim,
                            in_dim: mat.in_dim,
                            group_size: mat.group_size,
                            weights: &mat.weights,
                            scales: &mat.scales,
                            resident_w: None,
                            resident_s: None,
                        },
                        NativeBatchArgs {
                            seq_len,
                            is_nvfp4,
                            bias: self.bias.as_deref(),
                        },
                        x,
                        y,
                    )?;
                }
            }
            Ok(())
        }
    }
    
    #[cfg(test)]
    mod tests {
        use std::sync::Arc;
    
        use prism_hal::{GgmlQuantKind, HalDevice, ReadOnlyMmap};
        use prism_protocol::AccelBackend;
    
        use super::{LinearLayer, LinearStorage};
        use crate::loader::gguf::GgmlRawView;
    
        #[test]
        fn lazy_ggml_view_skips_eager_resident_and_recovers_on_fallback()
        -> Result<(), Box<dyn std::error::Error>> {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("q8_0.bin");
            let out_dim = 512usize;
            let in_dim = 16_384usize; // 512 * 16384 = 8M MACs >= METAL_RESIDENT_GEMV_MIN_OPS
            let blocks_per_row = in_dim / 32;
            let mut raw = vec![0u8; out_dim * blocks_per_row * 34];
            for r in 0..out_dim {
                let off = r * blocks_per_row * 34;
                raw[off..off + 2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
            }
            std::fs::write(&path, &raw)?;
            let mmap = Arc::new(ReadOnlyMmap::open(&path)?);
            let view = GgmlRawView {
                kind: GgmlQuantKind::Q80,
                out_dim,
                in_dim,
                mmap,
                byte_offset: 0,
                byte_len: raw.len(),
            };
    
            let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
            let mut lazy = LinearLayer::from_ggml_view_with_resident(&dev, view.clone(), None, false);
            assert!(matches!(
                &lazy.storage,
                LinearStorage::GgmlQuant { resident: None, .. }
            ));
            lazy.register_resident_if_eligible(&dev);
            if dev.supports_ggml_resident() {
                assert!(matches!(
                    &lazy.storage,
                    LinearStorage::GgmlQuant {
                        resident: Some(_),
                        ..
                    }
                ));
            }
            lazy.advise_dontneed();
            lazy.release_resident();
            assert!(matches!(
                &lazy.storage,
                LinearStorage::GgmlQuant { resident: None, .. }
            ));
    
            let eager = LinearLayer::from_ggml_view(&dev, view, None);
            if dev.supports_ggml_resident() {
                assert!(matches!(
                    &eager.storage,
                    LinearStorage::GgmlQuant {
                        resident: Some(_),
                        ..
                    }
                ));
            }
            Ok(())
        }
}
