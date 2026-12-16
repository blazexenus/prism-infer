use prism_hal::HalPosition3D;

use crate::error::InferError;

const DEFAULT_MROPE_THETA: f32 = 1_000_000.0;

/// Segment descriptor for constructing interleaved text + vision 3D M-RoPE coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultimodalPosSegment {
    Text {
        token_count: usize,
    },
    VisionGrid {
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
        spatial_merge_size: usize,
    },
}

/// L4 3D M-RoPE coordinate slot (`[3, total_tokens]` planar: temporal, height, width),
/// backed by `HalPosition3D` (`HAL_ABI_VERSION = 200`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PositionIds3D {
    inner: HalPosition3D,
}

impl PositionIds3D {
    pub fn from_text(positions: &[i32]) -> Result<Self, InferError> {
        Ok(Self {
            inner: HalPosition3D::from_text(positions)?,
        })
    }

    pub fn from_3d(temporal: &[i32], height: &[i32], width: &[i32]) -> Result<Self, InferError> {
        Ok(Self {
            inner: HalPosition3D::from_3d(temporal, height, width)?,
        })
    }

    /// Builds `[3, total_tokens]` M-RoPE coordinates across interleaved text and vision segments.
    pub fn from_multimodal_segments(segments: &[MultimodalPosSegment]) -> Result<Self, InferError> {
        let (mut t_axis, mut h_axis, mut w_axis) = (Vec::new(), Vec::new(), Vec::new());
        let mut cursor: i32 = 0;

        for seg in segments {
            match *seg {
                MultimodalPosSegment::Text { token_count } => {
                    for offset in 0..token_count {
                        let p = add_pos_offset(cursor, offset)?;
                        t_axis.push(p);
                        h_axis.push(p);
                        w_axis.push(p);
                    }
                    cursor = add_pos_offset(cursor, token_count)?;
                }
                MultimodalPosSegment::VisionGrid {
                    grid_t,
                    grid_h,
                    grid_w,
                    spatial_merge_size,
                } => {
                    if spatial_merge_size == 0
                        || !grid_h.is_multiple_of(spatial_merge_size)
                        || !grid_w.is_multiple_of(spatial_merge_size)
                    {
                        return Err(InferError::InvalidRequest(
                            "VisionGrid dimensions must be divisible by spatial_merge_size"
                                .to_owned(),
                        ));
                    }
                    let (mh, mw) = (grid_h / spatial_merge_size, grid_w / spatial_merge_size);
                    for t in 0..grid_t {
                        for h in 0..mh {
                            for w in 0..mw {
                                t_axis.push(add_pos_offset(cursor, t)?);
                                h_axis.push(add_pos_offset(cursor, h)?);
                                w_axis.push(add_pos_offset(cursor, w)?);
                            }
                        }
                    }
                    cursor = add_pos_offset(cursor, grid_t.max(mh).max(mw))?;
                }
            }
        }
        Self::from_3d(&t_axis, &h_axis, &w_axis)
    }

    pub const fn as_hal(&self) -> &HalPosition3D {
        &self.inner
    }

    pub fn into_hal(self) -> HalPosition3D {
        self.inner
    }

    pub fn position_ids_3d(&self) -> &[i32] {
        self.inner.position_ids_3d()
    }

    pub const fn total_tokens(&self) -> usize {
        self.inner.total_tokens()
    }

    pub const fn is_multimodal(&self) -> bool {
        self.inner.is_multimodal()
    }

    pub fn axis_temporal(&self) -> &[i32] {
        self.inner.axis_temporal()
    }

    pub fn axis_height(&self) -> &[i32] {
        self.inner.axis_height()
    }

    pub fn axis_width(&self) -> &[i32] {
        self.inner.axis_width()
    }

    pub fn token_coords(&self, token_idx: usize) -> Option<[i32; 3]> {
        self.inner.token_coords(token_idx)
    }

    /// Applies 3D M-RoPE rotation to `qk_tokens` (`[total_tokens, num_heads, head_dim]`).
    pub fn apply_mrope_f32(
        &self,
        num_heads: usize,
        head_dim: usize,
        mrope_section: [usize; 3],
        theta: f32,
        qk_tokens: &mut [f32],
    ) -> Result<(), InferError> {
        let total = self.total_tokens();
        if num_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(InferError::InvalidRequest(
                "apply_mrope_f32 requires non-zero even head_dim".to_owned(),
            ));
        }
        let half = head_dim / 2;
        let section_sum = mrope_section[0] + mrope_section[1] + mrope_section[2];
        if section_sum != half {
            return Err(InferError::InvalidRequest(format!(
                "mrope_section sum {section_sum} != head_dim/2 ({half})"
            )));
        }
        let expected_len = total * num_heads * head_dim;
        if qk_tokens.len() != expected_len {
            return Err(InferError::InvalidRequest(format!(
                "apply_mrope_f32 buffer len {} != expected {expected_len}",
                qk_tokens.len()
            )));
        }
        let theta_f = if theta.is_finite() && theta > 0.0 {
            f64::from(theta)
        } else {
            f64::from(DEFAULT_MROPE_THETA)
        };

        for tok in 0..total {
            let [pt, ph, pw] = self.token_coords(tok).ok_or_else(|| {
                InferError::InvalidRequest("M-RoPE token coordinate missing".to_owned())
            })?;
            let tok_slice =
                &mut qk_tokens[tok * num_heads * head_dim..(tok + 1) * num_heads * head_dim];
            for h in 0..num_heads {
                let head = &mut tok_slice[h * head_dim..(h + 1) * head_dim];
                for i in 0..half {
                    let pos = if i < mrope_section[0] {
                        pt
                    } else if i < mrope_section[0] + mrope_section[1] {
                        ph
                    } else {
                        pw
                    };
                    let freq = 1.0 / theta_f.powf((2 * i) as f64 / head_dim as f64);
                    let (s, c) = (f64::from(pos) * freq).sin_cos();
                    let (c, s) = (c as f32, s as f32);
                    let (x0, x1) = (head[i], head[i + half]);
                    head[i] = x0 * c - x1 * s;
                    head[i + half] = x0 * s + x1 * c;
                }
            }
        }
        Ok(())
    }
}

fn add_pos_offset(cursor: i32, offset: usize) -> Result<i32, InferError> {
    i32::try_from(offset)
        .ok()
        .and_then(|o| cursor.checked_add(o))
        .ok_or_else(|| InferError::InvalidRequest("M-RoPE position overflow".to_owned()))
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::{MultimodalPosSegment, PositionIds3D};

    #[test]
    fn position_ids_3d_builds_multimodal_coords_and_matches_1d_rope_on_text()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pos = PositionIds3D::from_multimodal_segments(&[
            MultimodalPosSegment::Text { token_count: 2 },
            MultimodalPosSegment::VisionGrid {
                grid_t: 1,
                grid_h: 4,
                grid_w: 4,
                spatial_merge_size: 2,
            },
            MultimodalPosSegment::Text { token_count: 1 },
        ])?;
        assert!(pos.is_multimodal());
        assert_eq!(pos.total_tokens(), 7);
        assert_eq!(pos.position_ids_3d().len(), 21);
        assert_eq!(pos.token_coords(0), Some([0, 0, 0]));
        assert_eq!(pos.token_coords(2), Some([2, 2, 2]));
        assert_eq!(pos.token_coords(5), Some([2, 3, 3]));
        assert_eq!(pos.token_coords(6), Some([4, 4, 4]));

        let text_pos = PositionIds3D::from_text(&[3])?;
        let mut qk_mrope = vec![1.0_f32, -0.5, 2.0, 0.25, -1.5, 0.75, 0.5, -2.0];
        let mut qk_hal = qk_mrope.clone();
        text_pos.apply_mrope_f32(1, 8, [1, 2, 1], 10_000.0, &mut qk_mrope)?;
        dev.rope_f32(1, 8, 3, 10_000.0, &mut qk_hal)?;
        for (a, b) in qk_mrope.iter().zip(qk_hal.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "mrope vs hal rope mismatch: {a} vs {b}"
            );
        }
        Ok(())
    }
}
