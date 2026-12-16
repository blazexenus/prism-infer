//! L4 Linear projection layer supporting F32 (Metal resident / Accelerate GEMM),
//! `.prism v2` W8/W4 Hadamard (Metal resident simdgroup / Rayon + ARM64 NEON GEMV),
//! native Safetensors `FP8`/`NVFP4`/`MXFP4`, and zero-double-quantization GGML raw blocks (`GgmlQuant`).

mod native_quant;

use prism_hal::{
    GemmShape, GgmlQuantKind, HalBufferDtype, HalDevice, HalResidentBuffer, W8GemvShape,
    gemm_ggml_cpu_simd, gemv_ggml_cpu_simd,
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
    NativeBatchArgs, NativeQuantMat, forward_batch_dequant_gemm, forward_vec_fp8, forward_vec_nvfp4,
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
        let resident = if device.supports_ggml_resident()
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
