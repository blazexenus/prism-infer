use prism_hal::{GemmShape, HalDevice};
use sha2::{Digest, Sha256};

use super::media::MEDIA_FRAME_DOMAIN;
use crate::error::InferError;
use crate::placement::config::VisionConfig;

/// Configuration for spatial/temporal ViT patch extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionPatchConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub channels: usize,
}

impl Default for VisionPatchConfig {
    fn default() -> Self {
        Self {
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            channels: 3,
        }
    }
}

impl VisionPatchConfig {
    /// Derives patch-extraction geometry from a unified L2 [`VisionConfig`].
    pub fn from_vision_config(cfg: &VisionConfig) -> Result<Self, InferError> {
        cfg.validate()?;
        let patch_cfg = Self {
            patch_size: cfg.patch_size,
            temporal_patch_size: cfg.temporal_patch_size,
            spatial_merge_size: cfg.spatial_merge_size.max(cfg.pooling_kernel_size),
            channels: 3,
        };
        patch_cfg.validate()?;
        Ok(patch_cfg)
    }

    pub const fn patch_dim(&self) -> usize {
        self.channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub fn validate(&self) -> Result<(), InferError> {
        if self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.spatial_merge_size == 0
            || self.channels == 0
        {
            return Err(InferError::InvalidRequest(
                "VisionPatchConfig dimensions must be non-zero".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Extracted vision patch tensor `[num_patches, patch_dim]` with spatial-merge ordering and digest.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionPatchGrid {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub spatial_merge_size: usize,
    pub patch_dim: usize,
    pub num_patches: usize,
    pub patches: Vec<f32>,
    pub media_sha256: [u8; 32],
}

impl VisionPatchGrid {
    /// Number of post-merge vision tokens passed to the LLM backbone.
    pub const fn merged_token_count(&self) -> usize {
        self.grid_t
            * (self.grid_h / self.spatial_merge_size)
            * (self.grid_w / self.spatial_merge_size)
    }

    /// Extracts patches from `frames` (`[height, width, channels]` each) in spatial-merge order.
    pub fn extract_from_frames(
        config: &VisionPatchConfig,
        width: usize,
        height: usize,
        frames: &[&[f32]],
    ) -> Result<Self, InferError> {
        config.validate()?;
        if frames.is_empty() || width == 0 || height == 0 {
            return Err(InferError::InvalidRequest(
                "VisionPatchGrid requires non-empty frames and non-zero dimensions".to_owned(),
            ));
        }
        let align = config.patch_size * config.spatial_merge_size;
        if !height.is_multiple_of(align) || !width.is_multiple_of(align) {
            return Err(InferError::InvalidRequest(format!(
                "image ({width}x{height}) must be divisible by patch_size*merge_size ({align})"
            )));
        }
        let frame_elems = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(config.channels))
            .ok_or_else(|| InferError::InvalidRequest("vision frame size overflow".to_owned()))?;

        let mut hasher = Sha256::new();
        hasher.update(MEDIA_FRAME_DOMAIN);
        hasher.update((frames.len() as u64).to_le_bytes());
        hasher.update((width as u64).to_le_bytes());
        hasher.update((height as u64).to_le_bytes());
        hasher.update((config.channels as u64).to_le_bytes());
        for (idx, frame) in frames.iter().enumerate() {
            if frame.len() != frame_elems {
                return Err(InferError::InvalidRequest(format!(
                    "frame {idx} length {} != expected {frame_elems}",
                    frame.len()
                )));
            }
            for &val in *frame {
                hasher.update(val.to_le_bytes());
            }
        }
        let media_sha256: [u8; 32] = hasher.finalize().into();

        let grid_t = frames.len().div_ceil(config.temporal_patch_size);
        let grid_h = height / config.patch_size;
        let grid_w = width / config.patch_size;
        let merge = config.spatial_merge_size;
        let patch_dim = config.patch_dim();
        let num_patches = grid_t * grid_h * grid_w;
        let mut patches = Vec::with_capacity(num_patches * patch_dim);

        for t_blk in 0..grid_t {
            for hb in 0..(grid_h / merge) {
                for wb in 0..(grid_w / merge) {
                    for mh in 0..merge {
                        for mw in 0..merge {
                            let y0 = (hb * merge + mh) * config.patch_size;
                            let x0 = (wb * merge + mw) * config.patch_size;
                            append_single_patch(frames, width, config, t_blk, y0, x0, &mut patches);
                        }
                    }
                }
            }
        }

        Ok(Self {
            grid_t,
            grid_h,
            grid_w,
            spatial_merge_size: merge,
            patch_dim,
            num_patches,
            patches,
            media_sha256,
        })
    }

    /// Projects extracted patches `[num_patches, patch_dim]` -> `[num_patches, out_dim]` via HAL GEMM.
    pub fn project_patches(
        &self,
        device: &HalDevice,
        proj_weight: &[f32],
        proj_bias: Option<&[f32]>,
        out_dim: usize,
    ) -> Result<Vec<f32>, InferError> {
        if out_dim == 0 || proj_weight.len() != out_dim * self.patch_dim {
            return Err(InferError::InvalidRequest(
                "vision patch projection weight shape mismatch".to_owned(),
            ));
        }
        if proj_bias.is_some_and(|b| b.len() != out_dim) {
            return Err(InferError::InvalidRequest(
                "vision patch projection bias length mismatch".to_owned(),
            ));
        }
        let mut out = vec![0.0_f32; self.num_patches * out_dim];
        let shape = GemmShape {
            m: self.num_patches,
            n: out_dim,
            k: self.patch_dim,
            trans_b: true,
        };
        device.gemm_f32(shape, &self.patches, proj_weight, &mut out)?;
        if let Some(bias) = proj_bias {
            for patch_out in out.chunks_exact_mut(out_dim) {
                for (dst, &b) in patch_out.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
        }
        Ok(out)
    }
}

fn append_single_patch(
    frames: &[&[f32]],
    width: usize,
    config: &VisionPatchConfig,
    t_blk: usize,
    y0: usize,
    x0: usize,
    dst: &mut Vec<f32>,
) {
    let ch = config.channels;
    for dt in 0..config.temporal_patch_size {
        let frame = frames[(t_blk * config.temporal_patch_size + dt).min(frames.len() - 1)];
        for dy in 0..config.patch_size {
            let row_start = ((y0 + dy) * width + x0) * ch;
            dst.extend_from_slice(&frame[row_start..row_start + config.patch_size * ch]);
        }
    }
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::{VisionPatchConfig, VisionPatchGrid};
    use crate::runtime::vision::{MediaPixelFormat, compute_media_frame_sha256, digest_to_hex};

    #[test]
    fn vision_patch_grid_extracts_projects_and_hashes_frames()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cfg = VisionPatchConfig {
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            channels: 3,
        };
        let frame_a: Vec<f32> = (0..4 * 4 * 3).map(|i| i as f32 * 0.01).collect();
        let mut frame_b = frame_a.clone();
        frame_b[0] += 0.5;

        let grid_a = VisionPatchGrid::extract_from_frames(&cfg, 4, 4, &[frame_a.as_slice()])?;
        let grid_b = VisionPatchGrid::extract_from_frames(&cfg, 4, 4, &[frame_b.as_slice()])?;
        assert_eq!(
            (
                grid_a.grid_t,
                grid_a.grid_h,
                grid_a.grid_w,
                grid_a.num_patches
            ),
            (1, 2, 2, 4)
        );
        assert_eq!(grid_a.merged_token_count(), 1);
        assert_eq!(grid_a.patches.len(), 4 * 24);
        assert_ne!(grid_a.media_sha256, grid_b.media_sha256);

        let emb = grid_a.project_patches(
            &dev,
            &vec![0.1_f32; 8 * grid_a.patch_dim],
            Some(&[0.25_f32; 8]),
            8,
        )?;
        assert_eq!(emb.len(), 4 * 8);
        assert!(emb.iter().all(|v| v.is_finite()));

        let sha = compute_media_frame_sha256(4, 4, MediaPixelFormat::Rgb8, &[128_u8; 4 * 4 * 3])?;
        assert_eq!(digest_to_hex(&sha).len(), 64);
        Ok(())
    }
}
