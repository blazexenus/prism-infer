//! Bounded-RSS (`<= 16 MiB` working buffer) streaming row-chunked 2D linear quantization
//! and large float tensor streaming for `.prism` v2 packing.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::loader::safetensors::SafeTensorsStore;

use super::{
    DEFAULT_GROUP_SIZE, DEFAULT_WHT_BLOCK_SIZE, DescriptorSpec, PrismTensorEncoding,
    StreamingPrismWriter, adaptive_hadamard_block,
};

/// Maximum working F32 chunk buffer bytes (`16 MiB`) per streaming 2D quantization step,
/// keeping total packer RSS strictly `< 512 MB` even on 100B+ checkpoints.
pub const STREAMING_QUANT_CHUNK_BUDGET_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on rows quantized per streaming chunk.
pub const STREAMING_QUANT_MAX_CHUNK_ROWS: usize = 256;

/// Computes bounded rows-per-chunk so each working F32 chunk stays `<= 16 MiB` (and `<= 256` rows).
#[must_use]
pub const fn streaming_quant_chunk_rows(in_dim: usize) -> usize {
    if in_dim == 0 {
        return 1;
    }
    let max_elems = STREAMING_QUANT_CHUNK_BUDGET_BYTES / std::mem::size_of::<f32>();
    let by_mem = max_elems / in_dim;
    if by_mem == 0 {
        1
    } else if by_mem > STREAMING_QUANT_MAX_CHUNK_ROWS {
        STREAMING_QUANT_MAX_CHUNK_ROWS
    } else {
        by_mem
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RowQuantParams {
    pub(super) in_dim: usize,
    pub(super) group_size: usize,
    pub(super) wht_block_size: usize,
}

pub(super) fn quantize_w8_rows_into(
    device: &HalDevice,
    params: RowQuantParams,
    rows_f32: &[f32],
    row_buf: &mut [f32],
    q_out: &mut [i8],
    scales_out: &mut [f32],
) -> Result<(), InferError> {
    let RowQuantParams {
        in_dim,
        group_size,
        wht_block_size,
    } = params;
    if group_size == 0 || in_dim == 0 {
        if rows_f32.is_empty() && q_out.is_empty() && scales_out.is_empty() {
            return Ok(());
        }
        return Err(InferError::InvalidArtifact(
            "quantize_w8_rows_into shape mismatch".to_owned(),
        ));
    }
    if row_buf.len() != in_dim || !rows_f32.len().is_multiple_of(in_dim) {
        return Err(InferError::InvalidArtifact(
            "quantize_w8_rows_into shape mismatch".to_owned(),
        ));
    }
    let chunk_rows = rows_f32.len() / in_dim;
    let groups_per_row = in_dim.div_ceil(group_size);
    if q_out.len() != chunk_rows * in_dim || scales_out.len() != chunk_rows * groups_per_row {
        return Err(InferError::InvalidArtifact(
            "quantize_w8_rows_into output buffer mismatch".to_owned(),
        ));
    }
    let use_wht = wht_block_size > 1;
    for row in 0..chunk_rows {
        row_buf.copy_from_slice(&rows_f32[row * in_dim..(row + 1) * in_dim]);
        if use_wht {
            device.wht_block_f32(wht_block_size, row_buf)?;
        }
        let q_row = &mut q_out[row * in_dim..(row + 1) * in_dim];
        let s_row = &mut scales_out[row * groups_per_row..(row + 1) * groups_per_row];

        for (g, scale_slot) in s_row.iter_mut().enumerate() {
            let start = g * group_size;
            let end = (start + group_size).min(in_dim);
            let mut max_abs = 0.0f32;
            for &v in &row_buf[start..end] {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
            *scale_slot = scale;
            let inv = 1.0 / scale;
            for idx in start..end {
                q_row[idx] = (row_buf[idx] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    Ok(())
}

pub(super) fn quantize_w4_rows_into(
    device: &HalDevice,
    params: RowQuantParams,
    rows_f32: &[f32],
    row_buf: &mut [f32],
    q_out: &mut [u8],
    scales_out: &mut [f32],
) -> Result<(), InferError> {
    let RowQuantParams {
        in_dim,
        group_size,
        wht_block_size,
    } = params;
    if group_size == 0 || in_dim == 0 {
        if rows_f32.is_empty() && q_out.is_empty() && scales_out.is_empty() {
            return Ok(());
        }
        return Err(InferError::InvalidArtifact(
            "quantize_w4_rows_into shape mismatch".to_owned(),
        ));
    }
    if row_buf.len() != in_dim || !rows_f32.len().is_multiple_of(in_dim) {
        return Err(InferError::InvalidArtifact(
            "quantize_w4_rows_into shape mismatch".to_owned(),
        ));
    }
    let chunk_rows = rows_f32.len() / in_dim;
    let packed_row_bytes = in_dim.div_ceil(2);
    let groups_per_row = in_dim.div_ceil(group_size);
    if q_out.len() != chunk_rows * packed_row_bytes
        || scales_out.len() != chunk_rows * groups_per_row
    {
        return Err(InferError::InvalidArtifact(
            "quantize_w4_rows_into output buffer mismatch".to_owned(),
        ));
    }
    let use_wht = wht_block_size > 1;
    for row in 0..chunk_rows {
        row_buf.copy_from_slice(&rows_f32[row * in_dim..(row + 1) * in_dim]);
        if use_wht {
            device.wht_block_f32(wht_block_size, row_buf)?;
        }
        let q_row = &mut q_out[row * packed_row_bytes..(row + 1) * packed_row_bytes];
        let s_row = &mut scales_out[row * groups_per_row..(row + 1) * groups_per_row];

        for (g, scale_slot) in s_row.iter_mut().enumerate() {
            let start = g * group_size;
            let end = (start + group_size).min(in_dim);
            let mut max_abs = 0.0f32;
            for &v in &row_buf[start..end] {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
            *scale_slot = scale;
            let inv = 1.0 / scale;
            let mut idx = start;
            while idx < end {
                let q0 = ((row_buf[idx] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                let q1 = if idx + 1 < end {
                    ((row_buf[idx + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8
                } else {
                    8u8
                };
                q_row[idx >> 1] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                idx += 2;
            }
        }
    }
    Ok(())
}

struct TempSidecarGuard(PathBuf);

impl Drop for TempSidecarGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

enum ScalesAccumulator {
    InMemory(Vec<u8>),
    TempFile {
        writer: BufWriter<File>,
        _cleanup: TempSidecarGuard,
        path: PathBuf,
        bytes_written: u64,
    },
}

impl ScalesAccumulator {
    fn new(expected_bytes: usize, writer_tmp_path: &Path) -> Result<Self, InferError> {
        if expected_bytes <= STREAMING_QUANT_CHUNK_BUDGET_BYTES {
            Ok(Self::InMemory(Vec::with_capacity(expected_bytes)))
        } else {
            let sidecar_path = PathBuf::from(format!("{}.scales", writer_tmp_path.display()));
            let file = File::create(&sidecar_path)?;
            Ok(Self::TempFile {
                writer: BufWriter::with_capacity(256 * 1024, file),
                _cleanup: TempSidecarGuard(sidecar_path.clone()),
                path: sidecar_path,
                bytes_written: 0,
            })
        }
    }

    fn push_scales(&mut self, scales: &[f32]) -> Result<(), InferError> {
        match self {
            Self::InMemory(buf) => {
                for &s in scales {
                    buf.extend_from_slice(&s.to_le_bytes());
                }
                Ok(())
            }
            Self::TempFile {
                writer,
                bytes_written,
                ..
            } => {
                for &s in scales {
                    writer.write_all(&s.to_le_bytes())?;
                }
                *bytes_written += std::mem::size_of_val(scales) as u64;
                Ok(())
            }
        }
    }

    fn flush_into_prism_writer(
        self,
        prism_writer: &mut StreamingPrismWriter,
    ) -> Result<u64, InferError> {
        match self {
            Self::InMemory(buf) => {
                prism_writer.writer.write_all(&buf)?;
                let len = buf.len() as u64;
                prism_writer.cursor += len;
                Ok(len)
            }
            Self::TempFile {
                mut writer,
                path,
                bytes_written,
                ..
            } => {
                writer.flush()?;
                drop(writer);
                let mut reader = BufReader::with_capacity(256 * 1024, File::open(&path)?);
                let mut copy_buf = [0u8; 64 * 1024];
                loop {
                    let n = reader.read(&mut copy_buf)?;
                    if n == 0 {
                        break;
                    }
                    prism_writer.writer.write_all(&copy_buf[..n])?;
                }
                prism_writer.cursor += bytes_written;
                Ok(bytes_written)
            }
        }
    }
}

/// Streams a 2D linear tensor `[out_dim, in_dim]` from `store` in bounded row chunks
/// (`<= 16 MiB` F32 buffer, `<= 256` rows/chunk), applies adaptive WHT + W4/W8 Hadamard
/// quantization per chunk, and writes quantized weights directly into `writer` without ever
/// materializing a full-matrix `Vec<f32>`.
pub(super) fn stream_quantize_2d_linear_to_writer(
    idx: usize,
    name: &str,
    logical_shape: &[usize],
    quant: QuantizationMode,
    device: &HalDevice,
    store: &SafeTensorsStore,
    writer: &mut StreamingPrismWriter,
) -> Result<PrismTensorEncoding, InferError> {
    if logical_shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "stream_quantize_2d_linear_to_writer requires 2D tensor '{name}', got {logical_shape:?}"
        )));
    }
    let (out_dim, in_dim) = (logical_shape[0], logical_shape[1]);
    let is_w4 = matches!(quant, QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native);
    let encoding = if is_w4 {
        PrismTensorEncoding::W4Hadamard
    } else {
        PrismTensorEncoding::W8Hadamard
    };
    let group_size = DEFAULT_GROUP_SIZE;
    let wht_block_size = adaptive_hadamard_block(in_dim, DEFAULT_WHT_BLOCK_SIZE);
    let groups_per_row = in_dim.div_ceil(group_size);
    let chunk_rows = streaming_quant_chunk_rows(in_dim);
    let row_q_bytes = if is_w4 { in_dim.div_ceil(2) } else { in_dim };
    let total_scale_bytes = out_dim
        .saturating_mul(groups_per_row)
        .saturating_mul(std::mem::size_of::<f32>());

    let mut row_buf = vec![0.0f32; in_dim];
    let mut s_chunk = vec![0.0f32; chunk_rows.saturating_mul(groups_per_row)];
    let mut q_w8_chunk = if is_w4 {
        Vec::new()
    } else {
        vec![0i8; chunk_rows.saturating_mul(in_dim)]
    };
    let mut q_w4_chunk = if is_w4 {
        vec![0u8; chunk_rows.saturating_mul(row_q_bytes)]
    } else {
        Vec::new()
    };
    let mut scales_acc = ScalesAccumulator::new(total_scale_bytes, &writer.tmp_path)?;

    let params = RowQuantParams {
        in_dim,
        group_size,
        wht_block_size,
    };
    let data_offset = writer.align_cursor()?;
    let mut row_start = 0usize;
    while row_start < out_dim {
        let rows = (out_dim - row_start).min(chunk_rows);
        let elem_offset = row_start.saturating_mul(in_dim);
        let elem_count = rows.saturating_mul(in_dim);
        let chunk_f32 = store.read_f32_slice(name, elem_offset, elem_count)?;
        let s_slice = &mut s_chunk[..rows * groups_per_row];

        if is_w4 {
            let q_slice = &mut q_w4_chunk[..rows * row_q_bytes];
            quantize_w4_rows_into(device, params, &chunk_f32, &mut row_buf, q_slice, s_slice)?;
            writer.writer.write_all(q_slice)?;
        } else {
            let q_slice = &mut q_w8_chunk[..rows * in_dim];
            quantize_w8_rows_into(device, params, &chunk_f32, &mut row_buf, q_slice, s_slice)?;
            writer.writer.write_all(bytemuck::cast_slice::<i8, u8>(q_slice))?;
        }
        writer.cursor += (rows * row_q_bytes) as u64;
        scales_acc.push_scales(s_slice)?;
        row_start += rows;
    }

    let data_len = writer.cursor - data_offset;
    let scales_offset = writer.align_cursor()?;
    let scales_len = scales_acc.flush_into_prism_writer(writer)?;

    writer.record_descriptor(DescriptorSpec {
        idx,
        shape: logical_shape,
        encoding,
        group_size,
        wht_block_size,
        data_offset,
        data_len,
        scales_offset,
        scales_len,
    })?;
    Ok(encoding)
}

/// Streams a large non-quantized float tensor as F32 in bounded `<= 16 MiB` element chunks.
pub(super) fn stream_float_tensor_to_writer(
    idx: usize,
    name: &str,
    shape: &[usize],
    store: &SafeTensorsStore,
    writer: &mut StreamingPrismWriter,
) -> Result<(), InferError> {
    let total_elems = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| InferError::InvalidArtifact(format!("tensor '{name}' element overflow")))?;
    let max_chunk_elems = STREAMING_QUANT_CHUNK_BUDGET_BYTES / std::mem::size_of::<f32>();
    if total_elems <= max_chunk_elems {
        let (actual_shape, vals) = store.read_f32(name)?;
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        return writer.write_single_section(idx, &actual_shape, PrismTensorEncoding::F32, &bytes);
    }

    let data_offset = writer.align_cursor()?;
    let mut byte_buf = Vec::with_capacity(max_chunk_elems * std::mem::size_of::<f32>());
    let mut offset = 0usize;
    while offset < total_elems {
        let count = (total_elems - offset).min(max_chunk_elems);
        let chunk = store.read_f32_slice(name, offset, count)?;
        byte_buf.clear();
        for &v in &chunk {
            byte_buf.extend_from_slice(&v.to_le_bytes());
        }
        writer.writer.write_all(&byte_buf)?;
        writer.cursor += byte_buf.len() as u64;
        offset += count;
    }
    let data_len = writer.cursor - data_offset;
    writer.record_descriptor(DescriptorSpec {
        idx,
        shape,
        encoding: PrismTensorEncoding::F32,
        group_size: 0,
        wht_block_size: 1,
        data_offset,
        data_len,
        scales_offset: 0,
        scales_len: 0,
    })
}
