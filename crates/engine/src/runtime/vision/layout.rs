use prism_hal::HalDevice;

use super::media::{MediaAttachment, MediaKind};
use super::mrope::{MultimodalPosSegment, PositionIds3D};
use crate::error::InferError;
use crate::placement::config::VisionConfig;

/// Output embeddings and grid geometry produced by a [`MultimodalEncoder`] for one attachment.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedMediaSpan {
    pub kind: MediaKind,
    pub num_tokens: usize,
    pub hidden_size: usize,
    pub embeddings: Vec<f32>,
    pub sha256: [u8; 32],
    /// Pre-merge `[grid_t, grid_h, grid_w]` for 2D/3D Vision grids; `None` for 1D modalities (Audio).
    pub grid_thw: Option<[usize; 3]>,
    pub spatial_merge_size: usize,
}

impl EncodedMediaSpan {
    pub fn validate(&self) -> Result<(), InferError> {
        if self.num_tokens == 0 || self.hidden_size == 0 {
            return Err(InferError::InvalidRequest(
                "EncodedMediaSpan num_tokens and hidden_size must be non-zero".to_owned(),
            ));
        }
        let expected_len = self
            .num_tokens
            .checked_mul(self.hidden_size)
            .ok_or_else(|| {
                InferError::InvalidRequest("EncodedMediaSpan embedding size overflow".to_owned())
            })?;
        if self.embeddings.len() != expected_len {
            return Err(InferError::InvalidRequest(format!(
                "EncodedMediaSpan embeddings len {} != expected {expected_len}",
                self.embeddings.len()
            )));
        }
        if let Some([gt, gh, gw]) = self.grid_thw {
            if self.spatial_merge_size == 0
                || !gh.is_multiple_of(self.spatial_merge_size)
                || !gw.is_multiple_of(self.spatial_merge_size)
            {
                return Err(InferError::InvalidRequest(
                    "EncodedMediaSpan grid_thw dimensions must be divisible by spatial_merge_size"
                        .to_owned(),
                ));
            }
            let grid_tokens = gt
                .checked_mul(gh / self.spatial_merge_size)
                .and_then(|v| v.checked_mul(gw / self.spatial_merge_size))
                .ok_or_else(|| {
                    InferError::InvalidRequest("EncodedMediaSpan grid token overflow".to_owned())
                })?;
            if grid_tokens != self.num_tokens {
                return Err(InferError::InvalidRequest(format!(
                    "EncodedMediaSpan grid token count {grid_tokens} != num_tokens {}",
                    self.num_tokens
                )));
            }
        }
        Ok(())
    }
}

/// Placement slot aligning an [`EncodedMediaSpan`] into a tokenized prompt sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct MultimodalSpanSlot {
    pub token_offset: usize,
    pub span: EncodedMediaSpan,
}

/// Unified token, embedding-splice, and 3D M-RoPE layout for an interleaved multimodal prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct MultimodalTokenLayout {
    pub token_ids: Vec<u32>,
    pub media_spans: Vec<MultimodalSpanSlot>,
}

impl MultimodalTokenLayout {
    #[must_use]
    pub fn text_only(token_ids: Vec<u32>) -> Self {
        Self {
            token_ids,
            media_spans: Vec::new(),
        }
    }

    pub fn from_parts(
        token_ids: Vec<u32>,
        media_spans: Vec<MultimodalSpanSlot>,
    ) -> Result<Self, InferError> {
        let mut prev_end = 0usize;
        for slot in &media_spans {
            slot.span.validate()?;
            if slot.token_offset < prev_end {
                return Err(InferError::InvalidRequest(
                    "MultimodalTokenLayout spans must be strictly sorted and non-overlapping"
                        .to_owned(),
                ));
            }
            let end = slot
                .token_offset
                .checked_add(slot.span.num_tokens)
                .ok_or_else(|| {
                    InferError::InvalidRequest("MultimodalTokenLayout offset overflow".to_owned())
                })?;
            if end > token_ids.len() {
                return Err(InferError::InvalidRequest(format!(
                    "MultimodalTokenLayout span {end} exceeds token_ids len {}",
                    token_ids.len()
                )));
            }
            prev_end = end;
        }
        Ok(Self {
            token_ids,
            media_spans,
        })
    }

    /// Expands each occurrence of `placeholder_token_id` in `raw_token_ids` to `span.num_tokens`.
    pub fn expand_placeholders(
        raw_token_ids: &[u32],
        placeholder_token_id: u32,
        spans: &[EncodedMediaSpan],
    ) -> Result<Self, InferError> {
        for span in spans {
            span.validate()?;
        }
        let mut token_ids = Vec::with_capacity(raw_token_ids.len());
        let mut media_spans = Vec::with_capacity(spans.len());
        let mut span_idx = 0usize;

        for &tok in raw_token_ids {
            if tok == placeholder_token_id {
                let span = spans.get(span_idx).ok_or_else(|| {
                    InferError::InvalidRequest(format!(
                        "prompt contains more placeholder tokens than encoded media spans ({})",
                        spans.len()
                    ))
                })?;
                let token_offset = token_ids.len();
                token_ids.extend(std::iter::repeat_n(placeholder_token_id, span.num_tokens));
                media_spans.push(MultimodalSpanSlot {
                    token_offset,
                    span: span.clone(),
                });
                span_idx += 1;
            } else {
                token_ids.push(tok);
            }
        }
        if span_idx != spans.len() {
            return Err(InferError::InvalidRequest(format!(
                "encoded media span count {} != prompt placeholder count {span_idx}",
                spans.len()
            )));
        }
        Ok(Self {
            token_ids,
            media_spans,
        })
    }

    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.token_ids.len()
    }

    #[must_use]
    pub fn has_media(&self) -> bool {
        !self.media_spans.is_empty()
    }

    #[must_use]
    pub fn media_digests(&self) -> Vec<[u8; 32]> {
        self.media_spans.iter().map(|s| s.span.sha256).collect()
    }

    /// Builds `PositionIds3D` for either 3D M-RoPE (`use_mrope = true`, Qwen-VL) or 1D sequential positions (Gemma-4).
    pub fn build_position_ids_3d(&self, use_mrope: bool) -> Result<PositionIds3D, InferError> {
        if !use_mrope || self.media_spans.is_empty() {
            let positions: Vec<i32> = (0..self.token_ids.len())
                .map(|i| {
                    i32::try_from(i).map_err(|_| {
                        InferError::InvalidRequest(
                            "prompt length exceeds i32 position range".to_owned(),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            return PositionIds3D::from_text(&positions);
        }

        let mut segments = Vec::new();
        let mut cursor = 0usize;
        for slot in &self.media_spans {
            if slot.token_offset > cursor {
                segments.push(MultimodalPosSegment::Text {
                    token_count: slot.token_offset - cursor,
                });
            }
            if let Some([grid_t, grid_h, grid_w]) = slot.span.grid_thw {
                segments.push(MultimodalPosSegment::VisionGrid {
                    grid_t,
                    grid_h,
                    grid_w,
                    spatial_merge_size: slot.span.spatial_merge_size,
                });
            } else {
                segments.push(MultimodalPosSegment::Text {
                    token_count: slot.span.num_tokens,
                });
            }
            cursor = slot.token_offset + slot.span.num_tokens;
        }
        if cursor < self.token_ids.len() {
            segments.push(MultimodalPosSegment::Text {
                token_count: self.token_ids.len() - cursor,
            });
        }
        PositionIds3D::from_multimodal_segments(&segments)
    }

    /// Overwrites placeholder token rows in `token_embeddings` (`[total_tokens, hidden_size]`) with encoded media spans.
    pub fn splice_embeddings(
        &self,
        hidden_size: usize,
        token_embeddings: &mut [f32],
    ) -> Result<(), InferError> {
        let expected_total = self
            .token_ids
            .len()
            .checked_mul(hidden_size)
            .ok_or_else(|| {
                InferError::InvalidRequest("token_embeddings size overflow".to_owned())
            })?;
        if token_embeddings.len() != expected_total {
            return Err(InferError::InvalidRequest(format!(
                "token_embeddings len {} != expected {expected_total}",
                token_embeddings.len()
            )));
        }
        for slot in &self.media_spans {
            if slot.span.hidden_size != hidden_size {
                return Err(InferError::InvalidRequest(format!(
                    "EncodedMediaSpan hidden_size {} != backbone hidden_size {hidden_size}",
                    slot.span.hidden_size
                )));
            }
            let start = slot.token_offset.checked_mul(hidden_size).ok_or_else(|| {
                InferError::InvalidRequest("splice start offset overflow".to_owned())
            })?;
            let end = start
                .checked_add(slot.span.embeddings.len())
                .ok_or_else(|| {
                    InferError::InvalidRequest("splice end offset overflow".to_owned())
                })?;
            token_embeddings[start..end].copy_from_slice(&slot.span.embeddings);
        }
        Ok(())
    }
}

/// Unified encoder contract for Vision (Gemma-4 / Qwen-VL) and future Audio modalities.
pub trait MultimodalEncoder: Send + Sync {
    /// Returns the modalities supported by this encoder.
    fn supported_kinds(&self) -> &[MediaKind];

    fn supports_kind(&self, kind: MediaKind) -> bool {
        self.supported_kinds().contains(&kind)
    }

    /// Embedding width produced for the LLM backbone.
    fn output_hidden_size(&self) -> usize;

    /// Returns the active [`VisionConfig`] when the encoder handles [`MediaKind::Image`].
    fn vision_config(&self) -> Option<&VisionConfig> {
        None
    }

    /// Encodes a single multimodal attachment into LLM-space embeddings.
    fn encode_media(
        &self,
        device: &HalDevice,
        attachment: &MediaAttachment,
    ) -> Result<EncodedMediaSpan, InferError>;

    /// Encodes a slice of attachments sequentially.
    fn encode_batch(
        &self,
        device: &HalDevice,
        attachments: &[MediaAttachment],
    ) -> Result<Vec<EncodedMediaSpan>, InferError> {
        attachments
            .iter()
            .map(|att| self.encode_media(device, att))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::{EncodedMediaSpan, MultimodalEncoder, MultimodalTokenLayout};
    use crate::error::InferError;
    use crate::placement::config::VisionConfig;
    use crate::runtime::vision::{MediaAttachment, MediaKind, VisionPatchConfig};

    struct StubVisionEncoder {
        cfg: VisionConfig,
        out_dim: usize,
    }

    impl MultimodalEncoder for StubVisionEncoder {
        fn supported_kinds(&self) -> &[MediaKind] {
            &[MediaKind::Image]
        }

        fn output_hidden_size(&self) -> usize {
            self.out_dim
        }

        fn vision_config(&self) -> Option<&VisionConfig> {
            Some(&self.cfg)
        }

        fn encode_media(
            &self,
            _device: &HalDevice,
            attachment: &MediaAttachment,
        ) -> Result<EncodedMediaSpan, InferError> {
            if !self.supports_kind(attachment.kind) {
                return Err(InferError::InvalidRequest(
                    "unsupported modality".to_owned(),
                ));
            }
            Ok(EncodedMediaSpan {
                kind: attachment.kind,
                num_tokens: 4,
                hidden_size: self.out_dim,
                embeddings: vec![0.75_f32; 4 * self.out_dim],
                sha256: attachment.sha256,
                grid_thw: Some([1, 4, 4]),
                spatial_merge_size: 2,
            })
        }
    }

    #[test]
    fn multimodal_token_layout_expands_splices_and_builds_positions()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let encoder: Arc<dyn MultimodalEncoder> = Arc::new(StubVisionEncoder {
            cfg: VisionConfig::gemma4_default(),
            out_dim: 4,
        });
        assert!(encoder.vision_config().is_some());
        let patch_cfg = VisionPatchConfig::from_vision_config(&VisionConfig::gemma4_default())?;
        assert_eq!(
            (patch_cfg.patch_size, patch_cfg.spatial_merge_size),
            (16, 3)
        );

        let att = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
        let spans = encoder.encode_batch(&dev, &[att])?;
        let layout = MultimodalTokenLayout::expand_placeholders(&[1, 258_880, 2], 258_880, &spans)?;
        assert_eq!(
            layout.token_ids,
            vec![1, 258_880, 258_880, 258_880, 258_880, 2]
        );
        assert!(layout.has_media());
        assert_eq!(layout.media_digests().len(), 1);

        let pos_1d = layout.build_position_ids_3d(false)?;
        assert_eq!(pos_1d.total_tokens(), 6);
        assert_eq!(pos_1d.token_coords(5), Some([5, 5, 5]));

        let pos_mrope = layout.build_position_ids_3d(true)?;
        assert_eq!(pos_mrope.total_tokens(), 6);
        assert_eq!(pos_mrope.token_coords(0), Some([0, 0, 0]));
        assert_eq!(pos_mrope.token_coords(4), Some([1, 2, 2]));
        assert_eq!(pos_mrope.token_coords(5), Some([3, 3, 3]));

        let mut emb = vec![0.0_f32; 6 * 4];
        layout.splice_embeddings(4, &mut emb)?;
        assert_eq!(&emb[0..4], &[0.0_f32; 4]);
        assert_eq!(&emb[4..20], &vec![0.75_f32; 16]);
        assert_eq!(&emb[20..24], &[0.0_f32; 4]);
        Ok(())
    }
}
