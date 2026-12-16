//! Shared neural primitives and image preprocessing helpers for L4 vision encoders.

use image::RgbImage;
use image::imageops::FilterType;
use prism_hal::{GemmShape, HalDevice};

use crate::error::InferError;
use crate::loader::safetensors::SafeTensorsStore;

/// Default maximum image side length (px) enforced by [`resize_and_align_rgb8`].
pub const DEFAULT_MAX_IMAGE_SIDE: usize = 288;

/// Linear projection with optional input/output activation clamping (`Gemma4VisionClippableLinear`).
#[derive(Debug, Clone)]
pub struct ClippableLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub input_min: Option<f32>,
    pub input_max: Option<f32>,
    pub output_min: Option<f32>,
    pub output_max: Option<f32>,
}

impl ClippableLinear {
    /// Builds a validated linear layer from raw weights, optional bias, and clamp bounds.
    pub fn from_parts(
        out_dim: usize,
        in_dim: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        input_bounds: (Option<f32>, Option<f32>),
        output_bounds: (Option<f32>, Option<f32>),
    ) -> Result<Self, InferError> {
        if out_dim == 0 || in_dim == 0 {
            return Err(InferError::InvalidArtifact("ClippableLinear dimensions must be non-zero".to_owned()));
        }
        let expected = out_dim.checked_mul(in_dim).ok_or_else(|| InferError::InvalidArtifact("ClippableLinear weight overflow".to_owned()))?;
        if weight.len() != expected {
            return Err(InferError::InvalidArtifact(format!(
                "ClippableLinear weight len {} != expected {expected} ({out_dim}x{in_dim})",
                weight.len()
            )));
        }
        if bias.as_ref().is_some_and(|b| b.len() != out_dim) {
            return Err(InferError::InvalidArtifact("ClippableLinear bias length mismatch".to_owned()));
        }
        validate_clamp_pair("input", input_bounds.0, input_bounds.1)?;
        validate_clamp_pair("output", output_bounds.0, output_bounds.1)?;
        Ok(Self {
            out_dim,
            in_dim,
            weight,
            bias,
            input_min: input_bounds.0,
            input_max: input_bounds.1,
            output_min: output_bounds.0,
            output_max: output_bounds.1,
        })
    }

    /// Builds a deterministic synthetic linear layer for unit and integration tests.
    pub fn synthetic(
        out_dim: usize,
        in_dim: usize,
        with_bias: bool,
        scale: f32,
        input_bounds: (Option<f32>, Option<f32>),
        output_bounds: (Option<f32>, Option<f32>),
    ) -> Result<Self, InferError> {
        let bias = with_bias.then(|| vec![0.0; out_dim]);
        Self::from_parts(out_dim, in_dim, pattern_weights(out_dim, in_dim, scale), bias, input_bounds, output_bounds)
    }

    /// Loads `{prefix}.linear.weight` (falling back to `{prefix}.weight`), optional bias, and clamp scalars.
    pub fn load_required(shards: &SafeTensorsStore, prefix: &str) -> Result<Self, InferError> {
        let linear_w = format!("{prefix}.linear.weight");
        let (w_name, bias_name) = if shards.contains(&linear_w) {
            (linear_w, format!("{prefix}.linear.bias"))
        } else {
            (format!("{prefix}.weight"), format!("{prefix}.bias"))
        };
        let (shape, weight) = shards.read_f32(&w_name)?;
        if shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!("expected 2D weight for '{w_name}', got {shape:?}")));
        }
        let bias = if shards.contains(&bias_name) { Some(shards.read_f32(&bias_name)?.1) } else { None };
        let input_bounds = (read_opt_scalar(shards, &format!("{prefix}.input_min"))?, read_opt_scalar(shards, &format!("{prefix}.input_max"))?);
        let output_bounds = (read_opt_scalar(shards, &format!("{prefix}.output_min"))?, read_opt_scalar(shards, &format!("{prefix}.output_max"))?);
        Self::from_parts(shape[0], shape[1], weight, bias, input_bounds, output_bounds)
    }

    /// Computes `Y[seq_len, out_dim] = clamp_out(clamp_in(X) * W^T + bias)`.
    pub fn forward_batch(
        &self,
        device: &HalDevice,
        seq_len: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), InferError> {
        if seq_len == 0 {
            return Err(InferError::InvalidRequest("ClippableLinear seq_len must be non-zero".to_owned()));
        }
        let expected_x = seq_len.checked_mul(self.in_dim).ok_or_else(|| InferError::InvalidRequest("ClippableLinear input overflow".to_owned()))?;
        let expected_y = seq_len.checked_mul(self.out_dim).ok_or_else(|| InferError::InvalidRequest("ClippableLinear output overflow".to_owned()))?;
        if x.len() != expected_x || y.len() != expected_y {
            return Err(InferError::InvalidRequest(format!(
                "ClippableLinear buffer mismatch: x={} (exp {expected_x}), y={} (exp {expected_y})",
                x.len(),
                y.len()
            )));
        }

        let clamped_buf: Vec<f32>;
        let x_in: &[f32] = if self.input_min.is_some() || self.input_max.is_some() {
            clamped_buf = x.iter().map(|&v| clamp_optional(v, self.input_min, self.input_max)).collect();
            &clamped_buf
        } else {
            x
        };

        let shape = GemmShape { m: seq_len, n: self.out_dim, k: self.in_dim, trans_b: true };
        device.gemm_f32(shape, x_in, &self.weight, y)?;

        if let Some(bias) = &self.bias {
            for row in y.chunks_exact_mut(self.out_dim) {
                for (dst, &b) in row.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
        }
        if self.output_min.is_some() || self.output_max.is_some() {
            for v in y.iter_mut() {
                *v = clamp_optional(*v, self.output_min, self.output_max);
            }
        }
        Ok(())
    }
}

/// Shared normalization layer covering standard RMSNorm, weightless RMSNorm, and LayerNorm.
#[derive(Debug, Clone)]
pub enum VisionNorm {
    Rms { weight: Vec<f32> },
    RmsWeightless,
    Layer { weight: Vec<f32>, bias: Option<Vec<f32>> },
}

impl VisionNorm {
    /// Loads LayerNorm if `{prefix}.bias` exists, otherwise standard RMSNorm.
    pub fn load_auto(shards: &SafeTensorsStore, prefix: &str) -> Result<Self, InferError> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let (_, weight) = shards.read_f32(&w_name)?;
        if shards.contains(&b_name) {
            let (_, bias) = shards.read_f32(&b_name)?;
            if bias.len() != weight.len() {
                return Err(InferError::InvalidArtifact(format!(
                    "LayerNorm '{b_name}' len {} != weight len {}",
                    bias.len(),
                    weight.len()
                )));
            }
            Ok(Self::Layer { weight, bias: Some(bias) })
        } else {
            Ok(Self::Rms { weight })
        }
    }

    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        match self {
            Self::Rms { weight } | Self::Layer { weight, .. } => Some(weight.len()),
            Self::RmsWeightless => None,
        }
    }

    /// Applies normalization across `[rows, dim]`.
    pub fn forward_batch(
        &self,
        device: &HalDevice,
        rows: usize,
        dim: usize,
        x: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), InferError> {
        match self {
            Self::Rms { weight } => rmsnorm_weighted_batch(device, rows, dim, x, weight, eps, out),
            Self::RmsWeightless => rmsnorm_weightless_batch(rows, dim, x, eps, out),
            Self::Layer { weight, bias } => {
                validate_batch_norm_dims(rows, dim, x.len(), out.len(), Some(weight.len()))?;
                for r in 0..rows {
                    let s = r * dim;
                    device.layernorm_f32(&x[s..s + dim], weight, bias.as_deref(), eps, &mut out[s..s + dim])?;
                }
                Ok(())
            }
        }
    }
}

/// Applies standard weighted RMSNorm across `[rows, dim]`.
pub fn rmsnorm_weighted_batch(device: &HalDevice, rows: usize, dim: usize, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), InferError> {
    validate_batch_norm_dims(rows, dim, x.len(), out.len(), Some(weight.len()))?;
    for r in 0..rows {
        let s = r * dim;
        device.rmsnorm_f32(&x[s..s + dim], weight, eps, &mut out[s..s + dim])?;
    }
    Ok(())
}

/// Applies weightless RMSNorm across `[rows, dim]` into `out`.
pub fn rmsnorm_weightless_batch(rows: usize, dim: usize, x: &[f32], eps: f32, out: &mut [f32]) -> Result<(), InferError> {
    validate_batch_norm_dims(rows, dim, x.len(), out.len(), None)?;
    for r in 0..rows {
        let s = r * dim;
        let inv = compute_inv_rms(&x[s..s + dim], eps);
        for (d, &v) in out[s..s + dim].iter_mut().zip(x[s..s + dim].iter()) {
            *d = v * inv;
        }
    }
    Ok(())
}

/// Applies weightless RMSNorm in-place across `[rows, dim]`.
pub fn rmsnorm_weightless_inplace(rows: usize, dim: usize, x: &mut [f32], eps: f32) -> Result<(), InferError> {
    validate_batch_norm_dims(rows, dim, x.len(), x.len(), None)?;
    for row in x.chunks_exact_mut(dim) {
        let inv = compute_inv_rms(row, eps);
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// 2D RoPE layout selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rope2dStyle {
    /// Gemma-4 Vision: axis-0 rotates `[0..head_dim/2]` and axis-1 rotates `[head_dim/2..head_dim]`.
    SplitHalves,
    /// Qwen-VL Vision: `[0..head_dim/4]` uses axis-0 and `[head_dim/4..head_dim/2]` uses axis-1,
    /// paired with `[head_dim/2..head_dim]` via full-head `rotate_half`.
    ConcatAxes,
}

/// Applies 2D rotary embeddings to `qk` of shape `[seq_len, num_heads, head_dim]`.
pub fn apply_rope_2d_f32(
    num_heads: usize,
    head_dim: usize,
    coords: &[(i32, i32)],
    theta: f32,
    style: Rope2dStyle,
    qk: &mut [f32],
) -> Result<(), InferError> {
    if num_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(InferError::InvalidRequest("apply_rope_2d_f32 requires non-zero even head_dim".to_owned()));
    }
    let expected = coords
        .len()
        .checked_mul(num_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| InferError::InvalidRequest("apply_rope_2d_f32 size overflow".to_owned()))?;
    if qk.len() != expected {
        return Err(InferError::InvalidRequest(format!(
            "apply_rope_2d_f32 buffer len {} != expected {expected}",
            qk.len()
        )));
    }
    let half = head_dim / 2;
    let quarter = half / 2;
    if quarter == 0 {
        return Ok(());
    }
    let theta_f = if theta.is_finite() && theta > 0.0 { f64::from(theta) } else { 10_000.0 };
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|i| 1.0 / theta_f.powf((2 * i) as f64 / half as f64))
        .collect();

    for (tok_idx, &(pos0, pos1)) in coords.iter().enumerate() {
        let tok_slice = &mut qk[tok_idx * num_heads * head_dim..(tok_idx + 1) * num_heads * head_dim];
        for h in 0..num_heads {
            let head = &mut tok_slice[h * head_dim..(h + 1) * head_dim];
            for (i, &freq) in inv_freq.iter().enumerate() {
                match style {
                    Rope2dStyle::SplitHalves => {
                        rotate_pair(head, i, i + quarter, f64::from(pos0) * freq);
                        rotate_pair(head, half + i, half + i + quarter, f64::from(pos1) * freq);
                    }
                    Rope2dStyle::ConcatAxes => {
                        rotate_pair(head, i, i + half, f64::from(pos0) * freq);
                        rotate_pair(head, quarter + i, quarter + i + half, f64::from(pos1) * freq);
                    }
                }
            }
        }
    }
    Ok(())
}

/// PyTorch `gelu(approximate="tanh")` activation.
#[inline]
#[must_use]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Computes `out[i] = gelu_pytorch_tanh(gate[i]) * up[i]`.
pub fn geglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), InferError> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(InferError::InvalidRequest("geglu_f32 buffer length mismatch".to_owned()));
    }
    for ((&g, &u), dst) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        *dst = gelu_pytorch_tanh(g) * u;
    }
    Ok(())
}

/// Computes `out[i] = gelu_pytorch_tanh(x[i])`.
pub fn gelu_tanh_f32(x: &[f32], out: &mut [f32]) -> Result<(), InferError> {
    if x.len() != out.len() {
        return Err(InferError::InvalidRequest("gelu_tanh_f32 buffer length mismatch".to_owned()));
    }
    for (&src, dst) in x.iter().zip(out.iter_mut()) {
        *dst = gelu_pytorch_tanh(src);
    }
    Ok(())
}

/// Geometry and scaling parameters for [`bidirectional_mha_f32`].
#[derive(Debug, Clone, Copy)]
pub struct AttentionShape {
    pub seq_len: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
}

/// Computes bidirectional multi-head self-attention (supports MHA and GQA),
/// vectorized via `HalDevice::gemm_f32` (`Q_h * K_h^T` and `Probs * V_h`).
pub fn bidirectional_mha_f32(
    device: &HalDevice,
    shape: AttentionShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    let AttentionShape { seq_len, q_heads, kv_heads, head_dim, scale } = shape;
    if seq_len == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(InferError::InvalidRequest("bidirectional_mha_f32 invalid head geometry".to_owned()));
    }
    let (q_dim, kv_dim) = (q_heads * head_dim, kv_heads * head_dim);
    if q.len() != seq_len * q_dim || k.len() != seq_len * kv_dim || v.len() != seq_len * kv_dim || out.len() != seq_len * q_dim {
        return Err(InferError::InvalidRequest("bidirectional_mha_f32 buffer length mismatch".to_owned()));
    }
    let heads_per_kv = q_heads / kv_heads;
    out.fill(0.0);

    let mut q_h = vec![0.0_f32; seq_len * head_dim];
    let mut k_h = vec![0.0_f32; seq_len * head_dim];
    let mut v_h = vec![0.0_f32; seq_len * head_dim];
    let mut scores = vec![0.0_f32; seq_len * seq_len];
    let mut probs = vec![0.0_f32; seq_len * seq_len];
    let mut out_h = vec![0.0_f32; seq_len * head_dim];
    let mut cached_kv_idx: Option<usize> = None;

    for qh in 0..q_heads {
        let q_off = qh * head_dim;
        let kv_idx = qh / heads_per_kv;
        let kv_off = kv_idx * head_dim;
        for t in 0..seq_len {
            q_h[t * head_dim..(t + 1) * head_dim]
                .copy_from_slice(&q[t * q_dim + q_off..t * q_dim + q_off + head_dim]);
        }
        if cached_kv_idx != Some(kv_idx) {
            for t in 0..seq_len {
                k_h[t * head_dim..(t + 1) * head_dim]
                    .copy_from_slice(&k[t * kv_dim + kv_off..t * kv_dim + kv_off + head_dim]);
                v_h[t * head_dim..(t + 1) * head_dim]
                    .copy_from_slice(&v[t * kv_dim + kv_off..t * kv_dim + kv_off + head_dim]);
            }
            cached_kv_idx = Some(kv_idx);
        }

        device.gemm_f32(
            GemmShape { m: seq_len, n: seq_len, k: head_dim, trans_b: true },
            &q_h,
            &k_h,
            &mut scores,
        )?;
        for s in &mut scores {
            *s *= scale;
        }
        for row in 0..seq_len {
            let rs = row * seq_len;
            device.softmax_f32(&scores[rs..rs + seq_len], &mut probs[rs..rs + seq_len])?;
        }
        device.gemm_f32(
            GemmShape { m: seq_len, n: head_dim, k: seq_len, trans_b: false },
            &probs,
            &v_h,
            &mut out_h,
        )?;
        for t in 0..seq_len {
            out[t * q_dim + q_off..t * q_dim + q_off + head_dim]
                .copy_from_slice(&out_h[t * head_dim..(t + 1) * head_dim]);
        }
    }
    Ok(())
}

/// Resizes an RGB8 image so both dimensions are positive multiples of `align` and <= `max_side`.
pub fn resize_and_align_rgb8(
    width: usize,
    height: usize,
    rgb: &[u8],
    align: usize,
    max_side: usize,
) -> Result<(usize, usize, Vec<u8>), InferError> {
    if width == 0 || height == 0 || align == 0 || max_side == 0 {
        return Err(InferError::InvalidRequest("image dimensions, alignment, and max_side must be non-zero".to_owned()));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| InferError::InvalidRequest("RGB8 buffer size overflow".to_owned()))?;
    if rgb.len() != expected {
        return Err(InferError::InvalidRequest(format!("RGB8 buffer len {} != expected {expected}", rgb.len())));
    }

    let max_aligned = (max_side / align).max(1) * align;
    let longest = width.max(height) as f64;
    let scale = if longest > max_aligned as f64 { max_aligned as f64 / longest } else { 1.0 };
    let snap = |v: f64| ((((v * scale).round() as usize).max(1) + align / 2) / align).max(1) * align;
    let new_w = snap(width as f64).min(max_aligned);
    let new_h = snap(height as f64).min(max_aligned);

    if new_w == width && new_h == height {
        return Ok((width, height, rgb.to_vec()));
    }

    let w_u32 = u32::try_from(width).map_err(|_| InferError::InvalidRequest("image width exceeds u32".to_owned()))?;
    let h_u32 = u32::try_from(height).map_err(|_| InferError::InvalidRequest("image height exceeds u32".to_owned()))?;
    let nw_u32 = u32::try_from(new_w).map_err(|_| InferError::InvalidRequest("aligned width exceeds u32".to_owned()))?;
    let nh_u32 = u32::try_from(new_h).map_err(|_| InferError::InvalidRequest("aligned height exceeds u32".to_owned()))?;
    let src = RgbImage::from_raw(w_u32, h_u32, rgb.to_vec())
        .ok_or_else(|| InferError::InvalidRequest("failed to build RGB8 image buffer for resize".to_owned()))?;
    Ok((new_w, new_h, image::imageops::resize(&src, nw_u32, nh_u32, FilterType::Triangle).into_raw()))
}

/// Rescales RGB8 pixels into `[0.0, 1.0]` `f32` via `pixel / 255.0` (used when `do_normalize == false`).
#[must_use]
pub fn rescale_rgb8_pixels(rgb: &[u8]) -> Vec<f32> {
    rgb.iter().map(|&px| f32::from(px) / 255.0).collect()
}

/// Normalizes RGB8 pixels into `f32` via `(pixel / 255.0 - mean[c]) / std[c]`.
#[must_use]
pub fn normalize_rgb8_pixels(rgb: &[u8], mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rgb.len());
    for px in rgb.as_chunks::<3>().0 {
        out.push((f32::from(px[0]) / 255.0 - mean[0]) / std[0]);
        out.push((f32::from(px[1]) / 255.0 - mean[1]) / std[1]);
        out.push((f32::from(px[2]) / 255.0 - mean[2]) / std[2]);
    }
    out
}

/// Preprocesses RGB8 pixels: scales to `[0, 1]` and optionally applies per-channel normalization.
#[must_use]
pub fn preprocess_rgb8_pixels(rgb: &[u8], do_normalize: bool, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    if do_normalize {
        normalize_rgb8_pixels(rgb, mean, std)
    } else {
        rescale_rgb8_pixels(rgb)
    }
}

/// Adds `src` elementwise into `dst`.
pub fn add_residual_inplace(dst: &mut [f32], src: &[f32]) -> Result<(), InferError> {
    if dst.len() != src.len() {
        return Err(InferError::InvalidRequest("residual buffer length mismatch".to_owned()));
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
    Ok(())
}

/// Generates deterministic non-zero weights `[rows, cols]` for synthetic tests.
#[must_use]
pub fn pattern_weights(rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols).map(|i| (((i % 13) as f32) - 6.0) * 0.1 * scale).collect()
}

#[inline]
fn clamp_optional(v: f32, lo: Option<f32>, hi: Option<f32>) -> f32 {
    let v = lo.map_or(v, |l| v.max(l));
    hi.map_or(v, |h| v.min(h))
}

#[inline]
fn compute_inv_rms(row: &[f32], eps: f32) -> f32 {
    let ss: f32 = row.iter().map(|&v| v * v).sum();
    1.0 / (ss / (row.len().max(1) as f32) + eps).sqrt()
}

#[inline]
fn rotate_pair(head: &mut [f32], i0: usize, i1: usize, angle: f64) {
    let (s, c) = angle.sin_cos();
    let (c, s) = (c as f32, s as f32);
    let (x0, x1) = (head[i0], head[i1]);
    head[i0] = x0 * c - x1 * s;
    head[i1] = x0 * s + x1 * c;
}

fn validate_batch_norm_dims(
    rows: usize,
    dim: usize,
    x_len: usize,
    out_len: usize,
    weight_len: Option<usize>,
) -> Result<(), InferError> {
    if rows == 0 || dim == 0 {
        return Err(InferError::InvalidRequest("norm rows and dim must be non-zero".to_owned()));
    }
    let expected = rows.checked_mul(dim).ok_or_else(|| InferError::InvalidRequest("norm size overflow".to_owned()))?;
    if x_len != expected || out_len != expected {
        return Err(InferError::InvalidRequest(format!(
            "norm buffer mismatch: x={x_len}, out={out_len}, expected={expected}"
        )));
    }
    if let Some(wl) = weight_len
        && wl != dim
    {
        return Err(InferError::InvalidRequest(format!("norm weight len {wl} != dim {dim}")));
    }
    Ok(())
}

fn validate_clamp_pair(kind: &str, min: Option<f32>, max: Option<f32>) -> Result<(), InferError> {
    if min.is_some_and(f32::is_nan) || max.is_some_and(f32::is_nan) {
        return Err(InferError::InvalidArtifact(format!("ClippableLinear {kind} bound is NaN")));
    }
    if let (Some(lo), Some(hi)) = (min, max)
        && lo > hi
    {
        return Err(InferError::InvalidArtifact(format!(
            "ClippableLinear {kind}_min ({lo}) > {kind}_max ({hi})"
        )));
    }
    Ok(())
}

fn read_opt_scalar(shards: &SafeTensorsStore, name: &str) -> Result<Option<f32>, InferError> {
    if !shards.contains(name) {
        return Ok(None);
    }
    let (shape, vals) = shards.read_f32(name)?;
    if vals.len() != 1 || (!shape.is_empty() && shape != [1]) {
        return Err(InferError::InvalidArtifact(format!(
            "scalar bound '{name}' expected 0D/1-elem tensor, got shape {shape:?}"
        )));
    }
    Ok(Some(vals[0]))
}
