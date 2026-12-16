//! Native Safetensors quantization helpers (`UE8M0` microscaling, `F8_E4M3`, `NVFP4`, `MXFP4`).
//!
//! Provides zero-copy `Arc<ReadOnlyMmap>` spans and expanded group scales so L4 loaders can
//! load mixed `FP8 + FP4` checkpoints directly into GPU/HAL kernels without F32 bloat.

use std::sync::Arc;

use half::{bf16, f16};
use prism_hal::ReadOnlyMmap;

use crate::error::InferError;

use super::{SafeDtype, SafeTensorsStore};

const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decoded companion scale tuple `(scale_shape, f32_values, is_ue8m0)`.
pub type CompanionScaleF32 = (Vec<usize>, Vec<f32>, bool);

/// Zero-copy byte span backed by a shared `ReadOnlyMmap` safetensors shard.
#[derive(Debug, Clone)]
pub struct SafeTensorsRawSpan {
    pub mmap: Arc<ReadOnlyMmap>,
    pub byte_offset: usize,
    pub byte_len: usize,
}

impl SafeTensorsRawSpan {
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap.as_slice()[self.byte_offset..self.byte_offset + self.byte_len]
    }
}

/// Native low-bit tensor encoding discovered in a Safetensors checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeQuantKind {
    /// Native FP8 E4M3 weights (`1 byte/elem`) with f32/bf16/f16/f8 or UE8M0 scales.
    Fp8E4M3 { ue8m0_scales: bool },
    /// Native NVFP4 packed E2M1 weights (`2 nibbles/byte`) with FP8/float group scales.
    Nvfp4E2M1,
    /// Native MXFP4 packed E2M1 weights (`2 nibbles/byte`) with UE8M0 group scales.
    Mxfp4E2M1,
}

/// Zero-copy 2D native quantized tensor view ready for L4 `LinearStorage` / HAL dispatch.
#[derive(Debug, Clone)]
pub struct NativeQuantView {
    pub kind: NativeQuantKind,
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    pub weights: SafeTensorsRawSpan,
    pub scales_f32: Vec<f32>,
    pub scales_ue8m0: Option<Vec<u8>>,
}

/// Decodes an OCP MX `UE8M0` unsigned 8-bit exponent byte (`2^(exp - 127)`).
#[must_use]
pub fn ue8m0_to_f32(bits: u8) -> f32 {
    if bits == 255 {
        f32::NAN
    } else if bits == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(u32::from(bits) << 23)
    }
}

/// Decodes a 4-bit FP4 `E2M1` nibble (`sign:1, exp:2, mant:1`) into `f32`.
#[must_use]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[usize::from(nibble & 0x07)];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

/// Decodes IEEE-like FP8 E4M3FN byte to `f32`.
#[must_use]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((bits >> 3) & 0x0f) as i32;
    let mant = (bits & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0_f32.powi(-6)
    } else if exp == 15 && mant == 7.0 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0_f32.powi(exp - 7)
    }
}

pub(super) struct CompanionScaleData {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
    pub raw_ue8m0: Option<Vec<u8>>,
}

pub(super) fn infer_block_dim(dim: usize, scale_blocks: usize, preferred_block: usize) -> usize {
    if scale_blocks == 0 || dim == 0 {
        return 1;
    }
    if scale_blocks == dim {
        return 1;
    }
    if scale_blocks == 1 {
        return dim;
    }
    if dim.div_ceil(preferred_block) == scale_blocks {
        return preferred_block;
    }
    if dim.is_multiple_of(scale_blocks) {
        return dim / scale_blocks;
    }
    dim.div_ceil(scale_blocks).max(1)
}

pub(super) fn decode_scale_bytes(
    dtype: SafeDtype,
    raw: &[u8],
    name: &str,
) -> Result<(Vec<f32>, Option<Vec<u8>>), InferError> {
    match dtype {
        SafeDtype::F8E8M0 | SafeDtype::U8 => {
            let vals = raw.iter().map(|&b| ue8m0_to_f32(b)).collect();
            Ok((vals, Some(raw.to_vec())))
        }
        SafeDtype::F32 | SafeDtype::F16 | SafeDtype::BF16 | SafeDtype::F8E4M3 | SafeDtype::F64 => {
            let vals = decode_float_bytes(dtype, raw, name)?;
            Ok((vals, None))
        }
        other => Err(InferError::InvalidArtifact(format!(
            "companion scale tensor '{name}' has unsupported dtype {other:?}"
        ))),
    }
}

pub(super) fn decode_float_bytes(
    dtype: SafeDtype,
    raw: &[u8],
    name: &str,
) -> Result<Vec<f32>, InferError> {
    let count = raw.len() / dtype.element_size();
    let mut out = vec![0.0f32; count];
    decode_float_bytes_into(dtype, raw, name, &mut out)?;
    Ok(out)
}

pub(super) fn decode_float_bytes_into(
    dtype: SafeDtype,
    raw: &[u8],
    name: &str,
    out: &mut [f32],
) -> Result<(), InferError> {
    match dtype {
        SafeDtype::F64 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<8>().0.iter()) {
                *dst = f64::from_le_bytes(b) as f32;
            }
        }
        SafeDtype::F32 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                *dst = f32::from_le_bytes(b);
            }
        }
        SafeDtype::F16 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *dst = f16::from_le_bytes(b).to_f32();
            }
        }
        SafeDtype::BF16 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *dst = bf16::from_le_bytes(b).to_f32();
            }
        }
        SafeDtype::F8E4M3 => {
            for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                *dst = fp8_e4m3_to_f32(b);
            }
        }
        SafeDtype::F8E8M0 => {
            for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                *dst = ue8m0_to_f32(b);
            }
        }
        other => {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{name}' has non-float dtype {other:?}"
            )));
        }
    }
    Ok(())
}

pub(super) fn decode_packed_e2m1_slice(
    raw: &[u8],
    elem_offset: usize,
    elem_count: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(elem_count);
    let byte_start = elem_offset / 2;
    let mut skip_low = (elem_offset % 2) == 1;
    for &byte in &raw[byte_start..] {
        if out.len() >= elem_count {
            break;
        }
        if !skip_low {
            out.push(e2m1_to_f32(byte & 0x0F));
            if out.len() >= elem_count {
                break;
            }
        }
        skip_low = false;
        out.push(e2m1_to_f32(byte >> 4));
    }
    out
}

pub(super) fn apply_block_scale_slice(
    shape: &[usize],
    elem_offset: usize,
    values: &mut [f32],
    scale_shape: &[usize],
    scale_vals: &[f32],
    preferred_block: usize,
) {
    if scale_vals.is_empty() || values.is_empty() {
        return;
    }
    if scale_vals.len() == 1 {
        let s = scale_vals[0];
        for v in values.iter_mut() {
            *v *= s;
        }
        return;
    }
    if shape.len() == 2 {
        let (rows, cols) = (shape[0], shape[1]);
        if cols == 0 {
            return;
        }
        if scale_vals.len() == rows {
            for (i, v) in values.iter_mut().enumerate() {
                let r = (elem_offset + i) / cols;
                if let Some(&s) = scale_vals.get(r) {
                    *v *= s;
                }
            }
            return;
        }
        if scale_shape.len() == 2 && scale_shape[0] > 0 && scale_shape[1] > 0 {
            let (sb_r, sb_c) = (scale_shape[0], scale_shape[1]);
            let blk_r = infer_block_dim(rows, sb_r, preferred_block);
            let blk_c = infer_block_dim(cols, sb_c, preferred_block);
            for (i, v) in values.iter_mut().enumerate() {
                let flat = elem_offset + i;
                let r = flat / cols;
                let c = flat % cols;
                let sr = (r / blk_r).min(sb_r - 1);
                let sc = (c / blk_c).min(sb_c - 1);
                if let Some(&s) = scale_vals.get(sr * sb_c + sc) {
                    *v *= s;
                }
            }
        }
    } else if shape.len() == 3 && shape[0] > 0 {
        let (num_exp, rows, cols) = (shape[0], shape[1], shape[2]);
        let expert_elems = rows.saturating_mul(cols);
        if expert_elems == 0 || cols == 0 {
            return;
        }
        if scale_shape == [num_exp] || scale_shape == [num_exp, 1] {
            for (i, v) in values.iter_mut().enumerate() {
                let e = (elem_offset + i) / expert_elems;
                if let Some(&s) = scale_vals.get(e) {
                    *v *= s;
                }
            }
            return;
        }
        if scale_shape.len() == 3 && scale_shape[0] == num_exp {
            let (sb_r, sb_c) = (scale_shape[1], scale_shape[2]);
            if sb_r == 0 || sb_c == 0 {
                return;
            }
            let blk_r = infer_block_dim(rows, sb_r, preferred_block);
            let blk_c = infer_block_dim(cols, sb_c, preferred_block);
            let scale_expert_elems = sb_r * sb_c;
            for (i, v) in values.iter_mut().enumerate() {
                let flat = elem_offset + i;
                let e = flat / expert_elems;
                let rem = flat % expert_elems;
                let r = rem / cols;
                let c = rem % cols;
                let sr = (r / blk_r).min(sb_r - 1);
                let sc = (c / blk_c).min(sb_c - 1);
                if let Some(&s) = scale_vals.get(e * scale_expert_elems + sr * sb_c + sc) {
                    *v *= s;
                }
            }
        }
    }
}

fn expand_2d_scales(
    out_dim: usize,
    in_dim: usize,
    scale_shape: &[usize],
    scale_vals: &[f32],
    raw_ue8m0: Option<&[u8]>,
    preferred_block: usize,
) -> (usize, Vec<f32>, Option<Vec<u8>>) {
    if scale_vals.is_empty() || out_dim == 0 || in_dim == 0 {
        return (in_dim.max(1), vec![1.0; out_dim], None);
    }
    if scale_vals.len() == 1 {
        let s = scale_vals[0];
        let u = raw_ue8m0.and_then(|r| r.first().copied()).map(|b| vec![b; out_dim]);
        return (in_dim, vec![s; out_dim], u);
    }
    if scale_vals.len() == out_dim && (scale_shape.len() == 1 || scale_shape == [out_dim, 1]) {
        return (
            in_dim,
            scale_vals.to_vec(),
            raw_ue8m0.map(<[u8]>::to_vec),
        );
    }
    if scale_shape.len() == 2 && scale_shape[0] > 0 && scale_shape[1] > 0 {
        let (sb_r, sb_c) = (scale_shape[0], scale_shape[1]);
        let blk_r = infer_block_dim(out_dim, sb_r, preferred_block);
        let blk_c = infer_block_dim(in_dim, sb_c, preferred_block);
        let groups_per_row = in_dim.div_ceil(blk_c);
        let mut expanded = vec![0.0_f32; out_dim * groups_per_row];
        let mut expanded_u8 = raw_ue8m0.map(|_| vec![0_u8; out_dim * groups_per_row]);
        for r in 0..out_dim {
            let sr = (r / blk_r).min(sb_r - 1);
            for g in 0..groups_per_row {
                let sc = g.min(sb_c - 1);
                let src_idx = sr * sb_c + sc;
                let dst_idx = r * groups_per_row + g;
                expanded[dst_idx] = scale_vals.get(src_idx).copied().unwrap_or(1.0);
                if let (Some(dst_u8), Some(src_u8)) = (&mut expanded_u8, raw_ue8m0) {
                    dst_u8[dst_idx] = src_u8.get(src_idx).copied().unwrap_or(127);
                }
            }
        }
        return (blk_c, expanded, expanded_u8);
    }
    (in_dim, vec![1.0; out_dim], None)
}

impl SafeTensorsStore {
    /// Returns a zero-copy mmap byte span for a native Safetensors tensor.
    pub fn raw_tensor_span(
        &self,
        name: &str,
    ) -> Result<(super::TensorMeta, SafeTensorsRawSpan), InferError> {
        if self.gguf.is_some() || self.prism.is_some() {
            return Err(InferError::InvalidArtifact(format!(
                "raw_tensor_span only supports native .safetensors shards ('{name}')"
            )));
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
        let mmap = Arc::clone(self.shards.get(meta.shard_idx).ok_or_else(|| {
            InferError::InvalidArtifact(format!("invalid shard index for '{}'", meta.name))
        })?);
        let byte_offset = usize::try_from(meta.data_start).map_err(|_| {
            InferError::InvalidArtifact(format!("data_start overflow for '{}'", meta.name))
        })?;
        let end = byte_offset.checked_add(meta.data_len).ok_or_else(|| {
            InferError::InvalidArtifact(format!("data_end overflow for '{}'", meta.name))
        })?;
        if end > mmap.len() {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{}' range {byte_offset}..{end} exceeds shard len {}",
                meta.name,
                mmap.len()
            )));
        }
        Ok((
            meta.clone(),
            SafeTensorsRawSpan {
                mmap,
                byte_offset,
                byte_len: meta.data_len,
            },
        ))
    }

    /// Finds the companion scale tensor key for `weight_name`, if present.
    #[must_use]
    pub fn find_companion_scale_key<'a>(&'a self, weight_name: &str) -> Option<&'a str> {
        let direct_candidates = [
            format!("{weight_name}_scale_inv"),
            format!("{weight_name}_scale"),
            format!("{weight_name}_scales"),
        ];
        for cand in &direct_candidates {
            if let Some((k, _)) = self.tensors.get_key_value(cand.as_str()) {
                return Some(k.as_str());
            }
        }
        if let Some(stem) = weight_name.strip_suffix(".weight") {
            for suffix in [".scale_inv", ".scale", ".scales"] {
                let cand = format!("{stem}{suffix}");
                if let Some((k, _)) = self.tensors.get_key_value(&cand) {
                    return Some(k.as_str());
                }
            }
        }
        if let Some(stem) = weight_name.strip_suffix("_blocks") {
            for suffix in ["_scales", "_scale", "_scale_inv"] {
                let cand = format!("{stem}{suffix}");
                if let Some((k, _)) = self.tensors.get_key_value(&cand) {
                    return Some(k.as_str());
                }
            }
        }
        None
    }

    pub(super) fn find_companion_aux_keys(&self, weight_name: &str) -> Vec<String> {
        let mut keys = Vec::new();
        for suffix in ["_scale_2", "_input_scale"] {
            let cand = format!("{weight_name}{suffix}");
            if self.tensors.contains_key(&cand) {
                keys.push(cand);
            }
        }
        if let Some(stem) = weight_name.strip_suffix(".weight") {
            for suffix in [".scale_2", ".input_scale", ".weight_scale_2"] {
                let cand = format!("{stem}{suffix}");
                if self.tensors.contains_key(&cand) {
                    keys.push(cand);
                }
            }
        }
        if let Some(stem) = weight_name.strip_suffix("_blocks") {
            let cand = format!("{stem}_scale_2");
            if self.tensors.contains_key(&cand) {
                keys.push(cand);
            }
        }
        keys
    }

    fn read_optional_scale2(&self, weight_name: &str) -> Result<Option<f32>, InferError> {
        let mut candidates = vec![format!("{weight_name}_scale_2")];
        if let Some(stem) = weight_name.strip_suffix(".weight") {
            candidates.push(format!("{stem}.scale_2"));
            candidates.push(format!("{stem}.weight_scale_2"));
        }
        if let Some(stem) = weight_name.strip_suffix("_blocks") {
            candidates.push(format!("{stem}_scale_2"));
        }
        for key in candidates {
            if let Some(meta) = self.tensors.get(&key) {
                let raw = self.safetensors_slice(meta)?;
                let (vals, _) = decode_scale_bytes(meta.dtype, raw, &key)?;
                if vals.len() == 1 {
                    return Ok(Some(vals[0]));
                }
            }
        }
        Ok(None)
    }

    pub(super) fn read_companion_scale_data(
        &self,
        weight_name: &str,
    ) -> Result<Option<CompanionScaleData>, InferError> {
        let Some(scale_key) = self.find_companion_scale_key(weight_name) else {
            return Ok(None);
        };
        let meta = &self.tensors[scale_key];
        let raw = self.safetensors_slice(meta)?;
        let (mut values, mut raw_ue8m0) = decode_scale_bytes(meta.dtype, raw, scale_key)?;
        if let Some(scale_2) = self.read_optional_scale2(weight_name)? {
            for v in &mut values {
                *v *= scale_2;
            }
            raw_ue8m0 = None;
        }
        Ok(Some(CompanionScaleData {
            shape: meta.shape.clone(),
            values,
            raw_ue8m0,
        }))
    }

    /// Reads companion scales as `(scale_shape, f32_values, is_ue8m0)` for a quantized weight tensor.
    pub fn read_companion_scale_f32(
        &self,
        weight_name: &str,
    ) -> Result<Option<CompanionScaleF32>, InferError> {
        let Some(data) = self.read_companion_scale_data(weight_name)? else {
            return Ok(None);
        };
        let is_ue8m0 = data.raw_ue8m0.is_some();
        Ok(Some((data.shape, data.values, is_ue8m0)))
    }

    /// Returns a zero-copy 2D native `FP8` / `NVFP4` / `MXFP4` view for Safetensors weights.
    ///
    /// Supports mixed `FP8 + FP4` tensors within a single checkpoint by inspecting each tensor's
    /// dtype and companion scale metadata individually.
    pub fn native_quant_2d_view(&self, name: &str) -> Result<Option<NativeQuantView>, InferError> {
        if self.gguf.is_some() || self.prism.is_some() {
            return Ok(None);
        }
        let Some(meta) = self.tensors.get(name) else {
            return Ok(None);
        };
        if meta.shape.len() != 2 {
            return Ok(None);
        }
        match meta.dtype {
            SafeDtype::F8E4M3 => {
                let (out_dim, in_dim) = (meta.shape[0], meta.shape[1]);
                let (_, span) = self.raw_tensor_span(name)?;
                let Some(scale_data) = self.read_companion_scale_data(name)? else {
                    return Ok(Some(NativeQuantView {
                        kind: NativeQuantKind::Fp8E4M3 {
                            ue8m0_scales: false,
                        },
                        out_dim,
                        in_dim,
                        group_size: in_dim.max(1),
                        weights: span,
                        scales_f32: vec![1.0; out_dim],
                        scales_ue8m0: None,
                    }));
                };
                let ue8m0_scales = scale_data.raw_ue8m0.is_some();
                let (group_size, scales_f32, scales_ue8m0) = expand_2d_scales(
                    out_dim,
                    in_dim,
                    &scale_data.shape,
                    &scale_data.values,
                    scale_data.raw_ue8m0.as_deref(),
                    128,
                );
                Ok(Some(NativeQuantView {
                    kind: NativeQuantKind::Fp8E4M3 { ue8m0_scales },
                    out_dim,
                    in_dim,
                    group_size,
                    weights: span,
                    scales_f32,
                    scales_ue8m0,
                }))
            }
            SafeDtype::U8 => {
                let Some(scale_data) = self.read_companion_scale_data(name)? else {
                    return Ok(None);
                };
                let (out_dim, packed_cols) = (meta.shape[0], meta.shape[1]);
                let in_dim = packed_cols.saturating_mul(2);
                let is_ue8m0 = scale_data.raw_ue8m0.is_some();
                let kind = if is_ue8m0 {
                    NativeQuantKind::Mxfp4E2M1
                } else {
                    NativeQuantKind::Nvfp4E2M1
                };
                let preferred_block = if is_ue8m0 { 32 } else { 16 };
                let (group_size, scales_f32, scales_ue8m0) = expand_2d_scales(
                    out_dim,
                    in_dim,
                    &scale_data.shape,
                    &scale_data.values,
                    scale_data.raw_ue8m0.as_deref(),
                    preferred_block,
                );
                let (_, span) = self.raw_tensor_span(name)?;
                Ok(Some(NativeQuantView {
                    kind,
                    out_dim,
                    in_dim,
                    group_size,
                    weights: span,
                    scales_f32,
                    scales_ue8m0,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Returns a zero-copy 2D view for one expert slice of a 3D `[E, out, in]` FP8 or FP4 tensor.
    pub fn native_quant_3d_expert_view(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Result<Option<NativeQuantView>, InferError> {
        if self.gguf.is_some() || self.prism.is_some() {
            return Ok(None);
        }
        let Some(meta) = self.tensors.get(name) else {
            return Ok(None);
        };
        if meta.shape.len() != 3 || expert_idx >= meta.shape[0] {
            return Ok(None);
        }
        if !matches!(meta.dtype, SafeDtype::F8E4M3 | SafeDtype::U8) {
            return Ok(None);
        }
        let scale_data = self.read_companion_scale_data(name)?;
        if meta.dtype == SafeDtype::U8 && scale_data.is_none() {
            return Ok(None);
        }
        let (num_exp, out_dim, raw_cols) = (meta.shape[0], meta.shape[1], meta.shape[2]);
        let expert_bytes = out_dim.saturating_mul(raw_cols);
        let (_, full_span) = self.raw_tensor_span(name)?;
        let byte_offset = full_span
            .byte_offset
            .checked_add(expert_idx.saturating_mul(expert_bytes))
            .ok_or_else(|| {
                InferError::InvalidArtifact(format!("3D expert offset overflow for '{name}'"))
            })?;
        let span = SafeTensorsRawSpan {
            mmap: full_span.mmap,
            byte_offset,
            byte_len: expert_bytes,
        };
        let in_dim = if meta.dtype == SafeDtype::U8 {
            raw_cols.saturating_mul(2)
        } else {
            raw_cols
        };
        let Some(sd) = scale_data else {
            return Ok(Some(NativeQuantView {
                kind: NativeQuantKind::Fp8E4M3 {
                    ue8m0_scales: false,
                },
                out_dim,
                in_dim,
                group_size: in_dim.max(1),
                weights: span,
                scales_f32: vec![1.0; out_dim],
                scales_ue8m0: None,
            }));
        };
        let is_ue8m0 = sd.raw_ue8m0.is_some();
        let kind = match meta.dtype {
            SafeDtype::F8E4M3 => NativeQuantKind::Fp8E4M3 {
                ue8m0_scales: is_ue8m0,
            },
            SafeDtype::U8 if is_ue8m0 => NativeQuantKind::Mxfp4E2M1,
            SafeDtype::U8 => NativeQuantKind::Nvfp4E2M1,
            _ => unreachable!(),
        };
        let preferred_block = if meta.dtype == SafeDtype::F8E4M3 {
            128
        } else if is_ue8m0 {
            32
        } else {
            16
        };
        let (exp_s_shape, exp_s_vals, exp_s_u8): (Vec<usize>, &[f32], Option<&[u8]>) =
            if sd.shape.len() == 3 && sd.shape[0] == num_exp {
                let stride = sd.shape[1].saturating_mul(sd.shape[2]);
                let start = expert_idx.saturating_mul(stride);
                let end = (start + stride).min(sd.values.len());
                (
                    vec![sd.shape[1], sd.shape[2]],
                    &sd.values[start..end],
                    sd.raw_ue8m0.as_deref().map(|u| &u[start..end]),
                )
            } else if sd.shape == [num_exp] || sd.shape == [num_exp, 1] {
                let s = sd.values.get(expert_idx..expert_idx + 1).unwrap_or(&sd.values);
                (
                    vec![1],
                    s,
                    sd.raw_ue8m0
                        .as_deref()
                        .and_then(|u| u.get(expert_idx..expert_idx + 1)),
                )
            } else {
                (sd.shape.clone(), sd.values.as_slice(), sd.raw_ue8m0.as_deref())
            };
        let (group_size, scales_f32, scales_ue8m0) = expand_2d_scales(
            out_dim,
            in_dim,
            &exp_s_shape,
            exp_s_vals,
            exp_s_u8,
            preferred_block,
        );
        Ok(Some(NativeQuantView {
            kind,
            out_dim,
            in_dim,
            group_size,
            weights: span,
            scales_f32,
            scales_ue8m0,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use super::*;

    #[test]
    fn ue8m0_and_e2m1_decoders_match_ocp_mx_and_nvfp4_spec() {
        assert_eq!(ue8m0_to_f32(127), 1.0_f32);
        assert_eq!(ue8m0_to_f32(128), 2.0_f32);
        assert_eq!(ue8m0_to_f32(126), 0.5_f32);
        assert_eq!(ue8m0_to_f32(0), 2.0_f32.powi(-127));
        assert!(ue8m0_to_f32(255).is_nan());

        let expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (idx, &mag) in expected.iter().enumerate() {
            assert_eq!(e2m1_to_f32(idx as u8), mag);
            assert_eq!(e2m1_to_f32((idx as u8) | 0x08), -mag);
        }
    }

    #[test]
    fn mixed_fp8_ue8m0_and_nvfp4_and_mxfp4_load_cleanly_in_one_checkpoint()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mixed_fp8_fp4.safetensors");

        // Tensor 1: q.weight [2, 4] F8_E4M3 (0x38 = 1.0), q.weight_scale_inv [2, 2] F8_E8M0 ([127, 128, 126, 129] -> [1.0, 2.0, 0.5, 4.0])
        // Tensor 2: k.weight [2, 16] U8 (logical [2, 32] NVFP4: nibble 0x2 = 1.0, 0x9 = -0.5 -> byte 0x92),
        //           k.weight_scale [2, 2] F8_E4M3 (0x38 = 1.0, 0x40 = 2.0), k.weight_scale_2 [1] F32 (0.5)
        // Tensor 3: v.weight [1, 16] U8 (logical [1, 32] MXFP4: byte 0x31 -> low=0.5, high=1.5),
        //           v.weight_scale [1, 1] F8_E8M0 ([128] -> 2.0)
        // Offsets:
        // q.weight:        0..8
        // q.scale_inv:     8..12
        // k.weight:       12..44
        // k.weight_scale: 44..48
        // k.weight_scale2:48..52
        // v.weight:       52..68
        // v.weight_scale: 68..69
        let header = r#"{
            "q.weight":{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[0,8]},
            "q.weight_scale_inv":{"dtype":"F8_E8M0","shape":[2,2],"data_offsets":[8,12]},
            "k.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[12,44]},
            "k.weight_scale":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[44,48]},
            "k.weight_scale_2":{"dtype":"F32","shape":[1],"data_offsets":[48,52]},
            "v.weight":{"dtype":"U8","shape":[1,16],"data_offsets":[52,68]},
            "v.weight_scale":{"dtype":"F8_E8M0","shape":[1,1],"data_offsets":[68,69]}
        }"#;
        let mut f = File::create(&path)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        f.write_all(&[0x38_u8; 8])?; // q.weight
        f.write_all(&[127, 128, 126, 129])?; // q.weight_scale_inv (UE8M0)
        f.write_all(&[0x92_u8; 32])?; // k.weight (NVFP4)
        f.write_all(&[0x38, 0x40, 0x40, 0x38])?; // k.weight_scale (F8_E4M3: 1.0, 2.0, 2.0, 1.0)
        f.write_all(&0.5_f32.to_le_bytes())?; // k.weight_scale_2
        f.write_all(&[0x31_u8; 16])?; // v.weight (MXFP4)
        f.write_all(&[128_u8])?; // v.weight_scale (UE8M0: 2.0)
        drop(f);

        let store = SafeTensorsStore::open_file(&path)?;
        assert_eq!(
            store.primary_tensor_names(),
            vec![
                "k.weight".to_owned(),
                "q.weight".to_owned(),
                "v.weight".to_owned()
            ]
        );

        let q_view = store.native_quant_2d_view("q.weight")?.ok_or("missing q view")?;
        assert_eq!(
            q_view.kind,
            NativeQuantKind::Fp8E4M3 { ue8m0_scales: true }
        );
        assert_eq!(q_view.group_size, 2);
        assert_eq!(q_view.scales_f32, vec![1.0, 2.0, 0.5, 4.0]);
        assert_eq!(q_view.scales_ue8m0, Some(vec![127, 128, 126, 129]));
        let (q_shape, q_f32) = store.read_f32("q.weight")?;
        assert_eq!(q_shape, vec![2, 4]);
        assert_eq!(q_f32, vec![1.0, 1.0, 2.0, 2.0, 0.5, 0.5, 4.0, 4.0]);

        let k_view = store.native_quant_2d_view("k.weight")?.ok_or("missing k view")?;
        assert_eq!(k_view.kind, NativeQuantKind::Nvfp4E2M1);
        assert_eq!((k_view.out_dim, k_view.in_dim), (2, 32));
        assert_eq!(k_view.group_size, 16);
        assert_eq!(k_view.scales_f32, vec![0.5, 1.0, 1.0, 0.5]);
        let (k_shape, k_f32) = store.read_f32("k.weight")?;
        assert_eq!(k_shape, vec![2, 32]);
        // row 0: first 16 elems scaled by 0.5 (1.0*0.5=0.5, -0.5*0.5=-0.25), next 16 by 1.0
        assert_eq!(k_f32[0], 0.5);
        assert_eq!(k_f32[1], -0.25);
        assert_eq!(k_f32[16], 1.0);
        assert_eq!(k_f32[17], -0.5);

        let v_view = store.native_quant_2d_view("v.weight")?.ok_or("missing v view")?;
        assert_eq!(v_view.kind, NativeQuantKind::Mxfp4E2M1);
        assert_eq!((v_view.out_dim, v_view.in_dim), (1, 32));
        assert_eq!(v_view.group_size, 32);
        assert_eq!(v_view.scales_f32, vec![2.0]);
        assert_eq!(v_view.scales_ue8m0, Some(vec![128]));
        let v_slice = store.read_f32_slice("v.weight", 1, 3)?;
        assert_eq!(v_slice, vec![3.0, 1.0, 3.0]);
        Ok(())
    }
}
