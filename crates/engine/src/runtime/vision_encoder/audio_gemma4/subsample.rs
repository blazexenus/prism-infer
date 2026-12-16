//! 2D Subsampling Conv2d projection and shared math helpers for [`super::Gemma4AudioEncoder`].

use prism_hal::{GemmShape, HalDevice};

use crate::error::InferError;
use crate::placement::config::AudioConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::vision_encoder::ops::{
    ClippableLinear, pattern_weights, rmsnorm_weighted_batch,
};

#[derive(Debug, Clone)]
pub(super) struct SubsampleConvProjection {
    c0: usize,
    c1: usize,
    expected_f_out: usize,
    conv0_weight: Vec<f32>,
    conv0_bias: Option<Vec<f32>>,
    norm0: Vec<f32>,
    conv1_weight: Vec<f32>,
    conv1_bias: Option<Vec<f32>>,
    norm1: Vec<f32>,
    input_proj_linear: ClippableLinear,
}

impl SubsampleConvProjection {
    pub(super) fn load(
        shards: &SafeTensorsStore,
        prefix: &str,
        cfg: &AudioConfig,
    ) -> Result<Self, InferError> {
        let [c0, c1] = cfg.subsampling_conv_channels;
        let sp = format!("{prefix}audio_tower.subsample_conv_projection");
        let (conv0_weight, conv0_bias) =
            read_conv2d_3x3(shards, &format!("{sp}.layer0.conv"), c0, 1)?;
        let norm0 = read_rms_vec(shards, &format!("{sp}.layer0.norm.weight"), c0)?;
        let (conv1_weight, conv1_bias) =
            read_conv2d_3x3(shards, &format!("{sp}.layer1.conv"), c1, c0)?;
        let norm1 = read_rms_vec(shards, &format!("{sp}.layer1.norm.weight"), c1)?;

        let input_proj_linear =
            ClippableLinear::load_required(shards, &format!("{sp}.input_proj_linear"))?;
        let f_out = cfg.feature_size.div_ceil(2).div_ceil(2);
        let expected_in_dim = f_out * c1;
        if input_proj_linear.out_dim != cfg.hidden_size
            || input_proj_linear.in_dim != expected_in_dim
        {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 audio input_proj_linear shape [{}, {}] != expected [{}, {expected_in_dim}]",
                input_proj_linear.out_dim, input_proj_linear.in_dim, cfg.hidden_size
            )));
        }

        Ok(Self {
            c0,
            c1,
            expected_f_out: f_out,
            conv0_weight,
            conv0_bias,
            norm0,
            conv1_weight,
            conv1_bias,
            norm1,
            input_proj_linear,
        })
    }

    pub(super) fn synthetic(cfg: &AudioConfig) -> Result<Self, InferError> {
        let [c0, c1] = cfg.subsampling_conv_channels;
        let f_out = cfg.feature_size.div_ceil(2).div_ceil(2);
        let flat_dim = f_out * c1;
        let clamp = if cfg.use_clipped_linears {
            (Some(-16.0), Some(16.0))
        } else {
            (None, None)
        };
        Ok(Self {
            c0,
            c1,
            expected_f_out: f_out,
            conv0_weight: pattern_weights(c0, 9, 0.05),
            conv0_bias: None,
            norm0: vec![1.0; c0],
            conv1_weight: pattern_weights(c1, c0 * 9, 0.03),
            conv1_bias: None,
            norm1: vec![1.0; c1],
            input_proj_linear: ClippableLinear::synthetic(
                cfg.hidden_size,
                flat_dim,
                false,
                0.03,
                clamp,
                clamp,
            )?,
        })
    }

    /// Runs `layer0 -> RMSNorm -> ReLU -> layer1 -> RMSNorm -> ReLU -> flatten -> input_proj_linear`.
    /// Returns `(t_subsampled, hidden_states[t_subsampled, hidden_size])`.
    pub(super) fn forward(
        &self,
        device: &HalDevice,
        num_frames: usize,
        num_mels: usize,
        mel: &[f32],
        eps: f32,
    ) -> Result<(usize, Vec<f32>), InferError> {
        let (t0, f0, hw0_hwc) = conv2d_3x3_stride2_pad1_hwc(
            device,
            Conv2dShape {
                in_c: 1,
                out_c: self.c0,
                in_h: num_frames,
                in_w: num_mels,
            },
            mel,
            &self.conv0_weight,
            self.conv0_bias.as_deref(),
        )?;
        let mut hw0_norm = vec![0.0_f32; hw0_hwc.len()];
        rmsnorm_weighted_batch(device, t0 * f0, self.c0, &hw0_hwc, &self.norm0, eps, &mut hw0_norm)?;
        relu_inplace(&mut hw0_norm);
        let l0_chw = permute_hwc_to_chw(self.c0, t0 * f0, &hw0_norm);

        let (t1, f1, hw1_hwc) = conv2d_3x3_stride2_pad1_hwc(
            device,
            Conv2dShape {
                in_c: self.c0,
                out_c: self.c1,
                in_h: t0,
                in_w: f0,
            },
            &l0_chw,
            &self.conv1_weight,
            self.conv1_bias.as_deref(),
        )?;
        if f1 != self.expected_f_out {
            return Err(InferError::InvalidRequest(format!(
                "subsampled mel frequency dim {f1} != expected {}",
                self.expected_f_out
            )));
        }
        let mut flat = vec![0.0_f32; hw1_hwc.len()];
        rmsnorm_weighted_batch(device, t1 * f1, self.c1, &hw1_hwc, &self.norm1, eps, &mut flat)?;
        relu_inplace(&mut flat);

        let mut hidden = vec![0.0_f32; t1 * self.input_proj_linear.out_dim];
        self.input_proj_linear
            .forward_batch(device, t1, &flat, &mut hidden)?;
        Ok((t1, hidden))
    }
}

pub(super) fn read_rms_vec(
    shards: &SafeTensorsStore,
    name: &str,
    expected_dim: usize,
) -> Result<Vec<f32>, InferError> {
    let (_, w) = shards.read_f32(name)?;
    if w.len() != expected_dim {
        return Err(InferError::InvalidArtifact(format!(
            "Gemma-4 audio norm '{name}' len {} != expected {expected_dim}",
            w.len()
        )));
    }
    Ok(w)
}

#[inline]
pub(super) fn silu_inplace(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v /= 1.0_f32 + (-*v).exp();
    }
}

fn read_conv2d_3x3(
    shards: &SafeTensorsStore,
    conv_prefix: &str,
    expected_out_c: usize,
    expected_in_c: usize,
) -> Result<(Vec<f32>, Option<Vec<f32>>), InferError> {
    let w_name = format!("{conv_prefix}.weight");
    let (shape, weight) = shards.read_f32(&w_name)?;
    if shape != [expected_out_c, expected_in_c, 3, 3] {
        return Err(InferError::InvalidArtifact(format!(
            "Gemma-4 Conv2d '{w_name}' shape {shape:?} != [{expected_out_c}, {expected_in_c}, 3, 3]"
        )));
    }
    let b_name = format!("{conv_prefix}.bias");
    let bias = if shards.contains(&b_name) {
        Some(read_rms_vec(shards, &b_name, expected_out_c)?)
    } else {
        None
    };
    Ok((weight, bias))
}

struct Conv2dShape {
    in_c: usize,
    out_c: usize,
    in_h: usize,
    in_w: usize,
}

/// Vectorized `3x3` Conv2d (`stride = 2, pad = 1`) via `im2col` + `HalDevice::gemm_f32`,
/// returning `(out_h, out_w, out_hwc[out_h * out_w, out_c])` directly in HWC layout.
fn conv2d_3x3_stride2_pad1_hwc(
    device: &HalDevice,
    shape: Conv2dShape,
    input_chw: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Result<(usize, usize, Vec<f32>), InferError> {
    let Conv2dShape {
        in_c,
        out_c,
        in_h,
        in_w,
    } = shape;
    let out_h = in_h.div_ceil(2);
    let out_w = in_w.div_ceil(2);
    let hw_in = in_h * in_w;
    let hw_out = out_h * out_w;
    let k_dim = in_c * 9;
    let mut col = vec![0.0_f32; hw_out * k_dim];

    for oh in 0..out_h {
        let ih_base = (oh * 2) as isize - 1;
        for ow in 0..out_w {
            let iw_base = (ow * 2) as isize - 1;
            let dst_patch = &mut col[(oh * out_w + ow) * k_dim..(oh * out_w + ow + 1) * k_dim];
            for ic in 0..in_c {
                let ic_in = &input_chw[ic * hw_in..(ic + 1) * hw_in];
                let patch_c = &mut dst_patch[ic * 9..(ic + 1) * 9];
                for kh in 0..3_isize {
                    let ih = ih_base + kh;
                    if ih < 0 || ih >= in_h as isize {
                        continue;
                    }
                    let row_off = (ih as usize) * in_w;
                    let k_row = (kh as usize) * 3;
                    for kw in 0..3_isize {
                        let iw = iw_base + kw;
                        if iw >= 0 && iw < in_w as isize {
                            patch_c[k_row + (kw as usize)] = ic_in[row_off + (iw as usize)];
                        }
                    }
                }
            }
        }
    }

    let mut out_hwc = vec![0.0_f32; hw_out * out_c];
    device.gemm_f32(
        GemmShape {
            m: hw_out,
            n: out_c,
            k: k_dim,
            trans_b: true,
        },
        &col,
        weight,
        &mut out_hwc,
    )?;
    if let Some(b) = bias {
        for row in out_hwc.chunks_exact_mut(out_c) {
            for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                *dst += bv;
            }
        }
    }
    Ok((out_h, out_w, out_hwc))
}

fn permute_hwc_to_chw(c: usize, hw: usize, src: &[f32]) -> Vec<f32> {
    let mut dst = vec![0.0_f32; c * hw];
    for ch in 0..c {
        for idx in 0..hw {
            dst[ch * hw + idx] = src[idx * c + ch];
        }
    }
    dst
}

#[inline]
fn relu_inplace(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}
