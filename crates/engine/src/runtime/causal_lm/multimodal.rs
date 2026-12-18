//! Multimodal prompt placeholder expansion and continuous vision embedding injection.

use crate::error::InferError;
use crate::runtime::tokenizer::HfTokenizer;
use crate::runtime::vision::{MediaAttachment, MediaKind, MultimodalPosSegment, PositionIds3D};

use super::CausalLmModel;

const IMAGE_PAD_PLACEHOLDER: &str = "<|image_pad|>";
const AUDIO_PAD_PLACEHOLDER: &str = "<|audio_pad|>";

/// Expanded token sequence and per-position multimodal embeddings for a chat request.
pub(super) struct PreparedMultimodalPrompt {
    pub(super) prompt_ids: Vec<u32>,
    hidden_size: usize,
    embed_pool: Vec<f32>,
    pos_to_embed: Vec<Option<usize>>,
    positions_3d: Option<PositionIds3D>,
    mrope_sections: Option<[usize; 3]>,
    mrope_next_text_pos: usize,
}

impl PreparedMultimodalPrompt {
    pub(super) fn text_only(prompt_ids: Vec<u32>) -> Self {
        let next_pos = prompt_ids.len();
        Self {
            prompt_ids,
            hidden_size: 0,
            embed_pool: Vec::new(),
            pos_to_embed: Vec::new(),
            positions_3d: None,
            mrope_sections: None,
            mrope_next_text_pos: next_pos,
        }
    }

    pub(super) fn has_media(&self) -> bool {
        !self.embed_pool.is_empty()
    }

    pub(super) fn has_mrope(&self) -> bool {
        self.positions_3d.is_some() && self.mrope_sections.is_some()
    }

    pub(super) fn mrope_sections_t_h(&self) -> [u32; 2] {
        self.mrope_sections
            .map_or([0, 0], |s| [s[0] as u32, s[1] as u32])
    }

    pub(super) fn embedding_at(&self, pos: usize) -> Option<&[f32]> {
        let off = self.pos_to_embed.get(pos).copied().flatten()?;
        self.embed_pool.get(off..off + self.hidden_size)
    }

    pub(super) fn position_3d_at(&self, pos: usize) -> Option<[i32; 3]> {
        self.positions_3d.as_ref()?.token_coords(pos)
    }

    /// Continuous RoPE text position for autoregressive decode step `decode_offset` (`0, 1, ...`),
    /// avoiding phase jumps after spatially merged 2D/3D vision grids.
    pub(super) fn decode_rope_pos(&self, decode_offset: usize) -> usize {
        self.mrope_next_text_pos.saturating_add(decode_offset)
    }

    pub(super) fn decode_mrope_coords(&self, decode_offset: usize) -> Option<[i32; 3]> {
        if !self.has_mrope() {
            return None;
        }
        let p = i32::try_from(self.decode_rope_pos(decode_offset)).unwrap_or(i32::MAX);
        Some([p, p, p])
    }
}

impl CausalLmModel {
    pub(super) fn prepare_multimodal_prompt(
        &self,
        prompt: &str,
        media: &[MediaAttachment],
    ) -> Result<PreparedMultimodalPrompt, InferError> {
        self.prepare_multimodal_prompt_inner(prompt, media, None)
    }

    pub(super) fn prepare_multimodal_prompt_with_cache(
        &self,
        prompt: &str,
        media: &[MediaAttachment],
        cache_salt: &str,
        no_disk_cache: bool,
    ) -> Result<PreparedMultimodalPrompt, InferError> {
        self.prepare_multimodal_prompt_inner(prompt, media, Some((cache_salt, no_disk_cache)))
    }

    fn prepare_multimodal_prompt_inner(
        &self,
        prompt: &str,
        media: &[MediaAttachment],
        cache_policy: Option<(&str, bool)>,
    ) -> Result<PreparedMultimodalPrompt, InferError> {
        if media.is_empty() {
            let mut prompt_ids = self.tokenizer.encode(prompt, false);
            if prompt_ids.is_empty() {
                prompt_ids.push(self.arch.bos_token_id.unwrap_or(0));
            }
            return Ok(PreparedMultimodalPrompt::text_only(prompt_ids));
        }

        let mut has_image = false;
        let mut has_audio = false;
        for att in media {
            if !self.multimodal.has_kind(att.kind) {
                return Err(InferError::InvalidRequest(format!(
                    "no multimodal encoder registered for modality '{}'",
                    att.kind.as_str()
                )));
            }
            match att.kind {
                MediaKind::Image => has_image = true,
                MediaKind::Audio => has_audio = true,
            }
        }

        let image_pad_tok = self.tokenizer.token_id(IMAGE_PAD_PLACEHOLDER);
        let audio_pad_tok = self.tokenizer.token_id(AUDIO_PAD_PLACEHOLDER);
        let image_token_id = self.arch.image_token_id.or(image_pad_tok);
        let audio_token_id = self.arch.audio_token_id.or(audio_pad_tok);

        if has_image && image_token_id.is_none() {
            return Err(InferError::InvalidRequest(
                "model has no image_token_id or <|image_pad|> token for multimodal prompt"
                    .to_owned(),
            ));
        }
        if has_audio && audio_token_id.is_none() {
            return Err(InferError::InvalidRequest(
                "model has no audio_token_id or <|audio_pad|> token for multimodal prompt"
                    .to_owned(),
            ));
        }

        let raw_ids = encode_prompt_with_media_placeholders(
            &self.tokenizer,
            prompt,
            image_token_id,
            image_pad_tok,
            audio_token_id,
            audio_pad_tok,
        );

        let placeholder_kind = |tok: u32| -> Option<MediaKind> {
            if image_token_id == Some(tok) || image_pad_tok == Some(tok) {
                Some(MediaKind::Image)
            } else if audio_token_id == Some(tok) || audio_pad_tok == Some(tok) {
                Some(MediaKind::Audio)
            } else {
                None
            }
        };

        let placeholder_kinds: Vec<MediaKind> = raw_ids
            .iter()
            .filter_map(|&tok| placeholder_kind(tok))
            .collect();
        if placeholder_kinds.len() != media.len() {
            return Err(InferError::InvalidRequest(format!(
                "media attachment count {} != prompt media placeholder count {}",
                media.len(),
                placeholder_kinds.len()
            )));
        }
        for (idx, (&ph_kind, att)) in placeholder_kinds.iter().zip(media.iter()).enumerate() {
            if ph_kind != att.kind {
                return Err(InferError::InvalidRequest(format!(
                    "media attachment #{idx} modality '{}' does not match prompt placeholder '{}'",
                    att.kind.as_str(),
                    ph_kind.as_str()
                )));
            }
        }

        let mut spans = Vec::with_capacity(media.len());
        for att in media {
            let span = match cache_policy {
                Some((cache_salt, no_disk_cache)) => {
                    self.multimodal
                        .encode_media_cached(&self.device, att, cache_salt, no_disk_cache)?
                }
                None => self.multimodal.encode_media(&self.device, att)?,
            };
            span.validate()?;
            if span.hidden_size != self.arch.hidden_size {
                return Err(InferError::InvalidRequest(format!(
                    "encoded media hidden_size {} != model hidden_size {}",
                    span.hidden_size, self.arch.hidden_size
                )));
            }
            spans.push(span);
        }

        let h = self.arch.hidden_size;
        let mrope_sections = self.arch.vision.as_ref().and_then(|v| v.mrope_section);
        let use_mrope = mrope_sections.is_some() && spans.iter().any(|s| s.grid_thw.is_some());
        let mut prompt_ids = Vec::with_capacity(raw_ids.len());
        let mut pos_to_embed = Vec::with_capacity(raw_ids.len());
        let mut embed_pool = Vec::new();
        let mut mrope_segments: Vec<MultimodalPosSegment> = Vec::new();
        let mut pending_text = 0usize;
        let mut span_idx = 0usize;

        for (raw_idx, &tok) in raw_ids.iter().enumerate() {
            let Some(kind) = placeholder_kind(tok) else {
                prompt_ids.push(tok);
                pos_to_embed.push(None);
                pending_text += 1;
                continue;
            };
            let span = spans.get(span_idx).ok_or_else(|| {
                InferError::InvalidRequest(format!(
                    "prompt contains more media placeholders than attachments ({})",
                    spans.len()
                ))
            })?;
            let (bos_media, media_tok, eos_media) = match kind {
                MediaKind::Image => (
                    self.arch.boi_token_id,
                    image_token_id.unwrap_or(tok),
                    self.arch.eoi_token_id,
                ),
                MediaKind::Audio => (
                    self.arch.boa_token_id,
                    audio_token_id.unwrap_or(tok),
                    self.arch.eoa_token_id,
                ),
            };
            let has_prev_bos = raw_idx > 0 && bos_media == Some(raw_ids[raw_idx - 1]);
            let has_next_eos = raw_idx + 1 < raw_ids.len() && eos_media == Some(raw_ids[raw_idx + 1]);

            if let Some(b_tok) = bos_media
                && !has_prev_bos
            {
                prompt_ids.push(b_tok);
                pos_to_embed.push(None);
                pending_text += 1;
            }
            if use_mrope && pending_text > 0 {
                mrope_segments.push(MultimodalPosSegment::Text {
                    token_count: pending_text,
                });
                pending_text = 0;
            }
            for chunk in span.embeddings.chunks_exact(h) {
                let off = embed_pool.len();
                embed_pool.extend_from_slice(chunk);
                prompt_ids.push(media_tok);
                pos_to_embed.push(Some(off));
            }
            if use_mrope {
                if let Some([grid_t, grid_h, grid_w]) = span.grid_thw {
                    mrope_segments.push(MultimodalPosSegment::VisionGrid {
                        grid_t,
                        grid_h,
                        grid_w,
                        spatial_merge_size: span.spatial_merge_size,
                    });
                } else {
                    pending_text += span.num_tokens;
                }
            }
            if let Some(e_tok) = eos_media
                && !has_next_eos
            {
                prompt_ids.push(e_tok);
                pos_to_embed.push(None);
                pending_text += 1;
            }
            span_idx += 1;
        }

        if span_idx != spans.len() {
            return Err(InferError::InvalidRequest(format!(
                "media attachment count {} != prompt media placeholder count {span_idx}",
                spans.len()
            )));
        }
        if prompt_ids.is_empty() {
            prompt_ids.push(self.arch.bos_token_id.unwrap_or(0));
            pos_to_embed.push(None);
            pending_text += 1;
        }
        let positions_3d = if use_mrope {
            if pending_text > 0 {
                mrope_segments.push(MultimodalPosSegment::Text {
                    token_count: pending_text,
                });
            }
            Some(PositionIds3D::from_multimodal_segments(&mrope_segments)?)
        } else {
            None
        };

        let mrope_next_text_pos = positions_3d
            .as_ref()
            .and_then(|p| p.position_ids_3d().iter().copied().max())
            .map_or(prompt_ids.len(), |max_c| (max_c + 1).max(0) as usize);

        Ok(PreparedMultimodalPrompt {
            prompt_ids,
            hidden_size: h,
            embed_pool,
            pos_to_embed,
            positions_3d,
            mrope_sections: use_mrope.then_some(mrope_sections).flatten(),
            mrope_next_text_pos,
        })
    }
}

fn encode_prompt_with_media_placeholders(
    tokenizer: &HfTokenizer,
    prompt: &str,
    image_token_id: Option<u32>,
    image_pad_tok: Option<u32>,
    audio_token_id: Option<u32>,
    audio_pad_tok: Option<u32>,
) -> Vec<u32> {
    let need_img_split = image_token_id.is_some()
        && prompt.contains(IMAGE_PAD_PLACEHOLDER)
        && image_pad_tok != image_token_id;
    let need_aud_split = audio_token_id.is_some()
        && prompt.contains(AUDIO_PAD_PLACEHOLDER)
        && audio_pad_tok != audio_token_id;
    if !need_img_split && !need_aud_split {
        return tokenizer.encode(prompt, false);
    }
    let mut ids = Vec::new();
    let mut rest = prompt;
    while !rest.is_empty() {
        let img_pos = if need_img_split {
            rest.find(IMAGE_PAD_PLACEHOLDER)
        } else {
            None
        };
        let aud_pos = if need_aud_split {
            rest.find(AUDIO_PAD_PLACEHOLDER)
        } else {
            None
        };
        let next = match (img_pos, aud_pos) {
            (Some(i), Some(a)) if i <= a => Some((i, IMAGE_PAD_PLACEHOLDER.len(), image_token_id)),
            (Some(_), Some(a)) => Some((a, AUDIO_PAD_PLACEHOLDER.len(), audio_token_id)),
            (Some(i), None) => Some((i, IMAGE_PAD_PLACEHOLDER.len(), image_token_id)),
            (None, Some(a)) => Some((a, AUDIO_PAD_PLACEHOLDER.len(), audio_token_id)),
            (None, None) => None,
        };
        let Some((idx, pat_len, Some(tok_id))) = next else {
            ids.extend(tokenizer.encode(rest, false));
            break;
        };
        if idx > 0 {
            ids.extend(tokenizer.encode(&rest[..idx], false));
        }
        ids.push(tok_id);
        rest = &rest[idx + pat_len..];
    }
    ids
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

    struct StubImageEncoder {
        hidden_size: usize,
        num_tokens: usize,
        calls: Arc<AtomicUsize>,
    }

    impl MultimodalEncoder for StubImageEncoder {
        fn supported_kinds(&self) -> &[MediaKind] {
            &[MediaKind::Image]
        }

        fn output_hidden_size(&self) -> usize {
            self.hidden_size
        }

        fn encode_media(
            &self,
            _device: &HalDevice,
            attachment: &MediaAttachment,
        ) -> Result<EncodedMediaSpan, InferError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(EncodedMediaSpan {
                kind: MediaKind::Image,
                num_tokens: self.num_tokens,
                hidden_size: self.hidden_size,
                embeddings: vec![0.125_f32; self.num_tokens * self.hidden_size],
                sha256: attachment.sha256,
                grid_thw: None,
                spatial_merge_size: 1,
            })
        }
    }

    fn write_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut data_buf = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, shape, values) in tensors {
            let start = data_buf.len();
            for &v in values {
                data_buf.extend_from_slice(&v.to_le_bytes());
            }
            let end = data_buf.len();
            let mut meta = serde_json::Map::new();
            meta.insert(
                "dtype".to_owned(),
                serde_json::Value::String("F32".to_owned()),
            );
            meta.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| d.into()).collect()),
            );
            meta.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(meta));
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data_buf);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn multimodal_placeholder_expansion_and_cpu_forward_embed_work()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "gemma4",
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "image_token_id": 12,
            "boi_token_id": 11,
            "eoi_token_id": 13,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 11, "content": "<|image>", "special": true},
                {"id": 12, "content": "<|image|>", "special": true},
                {"id": 13, "content": "<image|>", "special": true},
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, " ": 7,
                    "u": 8, "s": 9, "\n": 10, "<|image>": 11, "<|image|>": 12, "<image|>": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], embed),
                ("model.norm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ],
        )?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let mut model = CausalLmModel::load_with_quant(
            &dev,
            "gemma4-mm-test".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::Float,
        )?;
        let encode_calls = Arc::new(AtomicUsize::new(0));
        model.multimodal.register(Arc::new(StubImageEncoder {
            hidden_size: 16,
            num_tokens: 3,
            calls: Arc::clone(&encode_calls),
        }));

        let att = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
        // Mismatched placeholder counts must fail before calling ViT encode_media.
        assert!(matches!(
            model.prepare_multimodal_prompt("hello world", std::slice::from_ref(&att)),
            Err(InferError::InvalidRequest(_))
        ));
        assert!(matches!(
            model.prepare_multimodal_prompt(
                "two <|image_pad|> <|image_pad|> slots",
                std::slice::from_ref(&att),
            ),
            Err(InferError::InvalidRequest(_))
        ));
        assert_eq!(encode_calls.load(Ordering::SeqCst), 0);

        // Cached prompt preparation: hit on same attachment + same salt, miss on different salt or image.
        let cached_1 = model.prepare_multimodal_prompt_with_cache(
            "hello <|image_pad|> world",
            std::slice::from_ref(&att),
            "salt:alpha",
            true,
        )?;
        let cached_2 = model.prepare_multimodal_prompt_with_cache(
            "hello <|image_pad|> world",
            std::slice::from_ref(&att),
            "salt:alpha",
            true,
        )?;
        assert_eq!(encode_calls.load(Ordering::SeqCst), 1);
        assert_eq!(cached_1.prompt_ids, cached_2.prompt_ids);
        let _cached_other_salt = model.prepare_multimodal_prompt_with_cache(
            "hello <|image_pad|> world",
            std::slice::from_ref(&att),
            "salt:beta",
            true,
        )?;
        assert_eq!(encode_calls.load(Ordering::SeqCst), 2);
        let att_other = MediaAttachment::from_base64(MediaKind::Image, "image/png", "BBBB");
        let _cached_other_img = model.prepare_multimodal_prompt_with_cache(
            "hello <|image_pad|> world",
            std::slice::from_ref(&att_other),
            "salt:alpha",
            true,
        )?;
        assert_eq!(encode_calls.load(Ordering::SeqCst), 3);
        let cache_stats = model.multimodal.feature_cache_stats();
        assert_eq!((cache_stats.hits, cache_stats.misses), (1, 3));

        // Legacy uncached prepare_multimodal_prompt remains 100% compatible and invokes encoder directly.
        encode_calls.store(0, Ordering::SeqCst);
        let prepared = model
            .prepare_multimodal_prompt("hello <|image_pad|> world", std::slice::from_ref(&att))?;
        assert_eq!(encode_calls.load(Ordering::SeqCst), 1);
        assert!(prepared.has_media());
        assert!(prepared.prompt_ids.contains(&11));
        assert_eq!(prepared.prompt_ids.iter().filter(|&&t| t == 12).count(), 3);
        assert!(prepared.prompt_ids.contains(&13));
        let vis_positions: Vec<usize> = (0..prepared.prompt_ids.len())
            .filter(|&p| prepared.embedding_at(p).is_some())
            .collect();
        assert_eq!(vis_positions.len(), 3);

        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let env = EngineSubmitEnvelope::default();
        let params = SamplingParams {
            max_tokens: 3,
            temperature: 0.0,
            ..Default::default()
        };
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "<|image_pad|> hello".to_owned(),
        }];
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &[att],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let out = model.generate_chat(&dev, &radix, &req, |_| {})?;
        assert_eq!(out.radix_hit_tokens, 0);
        assert!(out.prompt_tokens >= 5);
        assert!(out.completion_tokens <= 3);
        Ok(())
    }
}
