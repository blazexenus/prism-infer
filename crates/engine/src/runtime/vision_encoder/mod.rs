//! L4 Multimodal Vision Encoders (`Gemma4VisionEncoder`, `QwenVlVisionEncoder`)
//! and modality-agnostic [`MultimodalRegistry`] for zero-intrusion Vision/Audio dispatch.

pub mod audio_gemma4;
pub mod cache;
pub mod gemma4;
pub mod gemma4_unified;
pub mod ops;
pub mod qwen_vl;

use std::sync::Arc;

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::placement::config::{AudioConfig, ModelArchConfig, ModelFamily, VisionConfig};
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

pub use audio_gemma4::Gemma4AudioEncoder;
pub use cache::{
    CACHE_DTYPE_TAG_F32, DEFAULT_VISION_CACHE_MAX_BYTES, DEFAULT_VISION_CACHE_MAX_ENTRIES,
    VisionFeatureCache, VisionFeatureCacheKey, VisionFeatureCacheSnapshot, VisionFeatureCacheStats,
};
pub use gemma4::Gemma4VisionEncoder;
pub use gemma4_unified::Gemma4UnifiedVisionEncoder;
pub use ops::{
    AttentionShape, ClippableLinear, DEFAULT_MAX_IMAGE_SIDE, Rope2dStyle, VisionNorm,
    add_residual_inplace, apply_rope_2d_f32, bidirectional_mha_f32, geglu_f32, gelu_pytorch_tanh,
    gelu_tanh_f32, normalize_rgb8_pixels, pattern_weights, preprocess_rgb8_pixels,
    rescale_rgb8_pixels, resize_and_align_rgb8, rmsnorm_weighted_batch, rmsnorm_weightless_batch,
    rmsnorm_weightless_inplace,
};
pub use qwen_vl::QwenVlVisionEncoder;

/// Registry holding modality-specific [`MultimodalEncoder`] implementations.
///
/// New modalities (e.g. `MediaKind::Audio`) register into this container without
/// modifying upstream request routing or existing vision encoders.
#[derive(Default)]
pub struct MultimodalRegistry {
    encoders: Vec<Arc<dyn MultimodalEncoder>>,
    feature_cache: VisionFeatureCache,
}

impl MultimodalRegistry {
    /// Creates an empty registry with no encoders registered.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            encoders: Vec::new(),
            feature_cache: VisionFeatureCache::new(),
        }
    }

    /// Configures explicit byte and entry bounds for the in-memory feature cache, clearing prior entries.
    #[must_use]
    pub fn with_feature_cache_limits(mut self, max_bytes: usize, max_entries: usize) -> Self {
        self.feature_cache = VisionFeatureCache::with_limits(max_bytes, max_entries);
        self
    }

    /// Registers a multimodal encoder implementation into the registry.
    pub fn register(&mut self, encoder: Arc<dyn MultimodalEncoder>) {
        self.encoders.push(encoder);
        self.feature_cache.clear();
    }

    /// Returns `true` if at least one multimodal encoder is registered.
    #[must_use]
    pub fn has_any(&self) -> bool {
        !self.encoders.is_empty()
    }

    /// Returns `true` if at least one registered encoder handles `kind`.
    #[must_use]
    pub fn has_kind(&self, kind: MediaKind) -> bool {
        self.encoders.iter().any(|enc| enc.supports_kind(kind))
    }

    /// Returns the first registered encoder supporting `kind`, if any.
    #[must_use]
    pub fn encoder_for(&self, kind: MediaKind) -> Option<&Arc<dyn MultimodalEncoder>> {
        self.encoders.iter().find(|enc| enc.supports_kind(kind))
    }

    fn encoder_with_slot_for(
        &self,
        kind: MediaKind,
    ) -> Option<(usize, &Arc<dyn MultimodalEncoder>)> {
        self.encoders
            .iter()
            .enumerate()
            .find(|(_, enc)| enc.supports_kind(kind))
    }

    /// Returns a point-in-time snapshot of the registry's feature cache statistics.
    #[must_use]
    pub fn feature_cache_stats(&self) -> VisionFeatureCacheSnapshot {
        self.feature_cache.snapshot()
    }

    /// Returns a shared handle to the feature cache's atomic counters.
    #[must_use]
    pub fn feature_cache_stats_handle(&self) -> Arc<VisionFeatureCacheStats> {
        self.feature_cache.stats_handle()
    }

    /// Purges all cached feature entries belonging to `cache_salt`.
    pub fn purge_feature_cache_salt(&self, cache_salt: &str) {
        self.feature_cache.purge_salt(cache_salt);
    }

    /// Dispatches `attachment` to the matching registered encoder.
    pub fn encode_media(
        &self,
        device: &HalDevice,
        attachment: &MediaAttachment,
    ) -> Result<EncodedMediaSpan, InferError> {
        let encoder = self.encoder_for(attachment.kind).ok_or_else(|| {
            InferError::InvalidRequest(format!(
                "no multimodal encoder registered for modality '{}'",
                attachment.kind.as_str()
            ))
        })?;
        encoder.encode_media(device, attachment)
    }

    /// Dispatches `attachment` through the bounded in-memory LRU feature cache keyed by
    /// `(media_sha256, encoder_fingerprint, preprocess_cfg_hash, dtype_tag, cache_salt)`.
    ///
    /// Cache hits return the cached [`EncodedMediaSpan`] without re-running the encoder.
    /// When `no_disk_cache == true`, features are never persisted to disk and are marked
    /// `volatile_zeroize = true` so their `Vec<f32>` buffers are overwritten with `0.0` on
    /// LRU eviction or `Drop`.
    pub fn encode_media_cached(
        &self,
        device: &HalDevice,
        attachment: &MediaAttachment,
        cache_salt: &str,
        no_disk_cache: bool,
    ) -> Result<EncodedMediaSpan, InferError> {
        let (encoder_slot, encoder) = self.encoder_with_slot_for(attachment.kind).ok_or_else(|| {
            InferError::InvalidRequest(format!(
                "no multimodal encoder registered for modality '{}'",
                attachment.kind.as_str()
            ))
        })?;
        let preprocess_cfg_hash = cache::compute_preprocess_cfg_hash(
            encoder.vision_config(),
            attachment.kind,
            &attachment.mime_type,
            encoder.output_hidden_size(),
        );
        let encoder_fingerprint = cache::compute_encoder_fingerprint(
            encoder_slot,
            encoder.as_ref(),
            preprocess_cfg_hash,
        );
        let key = VisionFeatureCacheKey {
            media_sha256: attachment.sha256,
            encoder_fingerprint,
            preprocess_cfg_hash,
            dtype_tag: CACHE_DTYPE_TAG_F32,
            cache_salt: cache_salt.to_owned(),
        };
        self.feature_cache
            .get_or_encode_with(key, no_disk_cache, || encoder.encode_media(device, attachment))
    }

    /// Auto-detects and loads multimodal encoders from model architecture metadata and safetensors shards.
    pub fn from_model_dir(
        arch: &ModelArchConfig,
        shards: &SafeTensorsStore,
    ) -> Result<Self, InferError> {
        let mut registry = Self::empty();
        let has_gemma4_vision = has_gemma4_vision_weights(shards);
        let has_gemma4_unified_vision = has_gemma4_unified_vision_weights(shards);
        let vision_cfg = match arch.vision.as_ref() {
            Some(cfg) => Some(cfg.clone()),
            None if arch.is_gemma4 && (has_gemma4_vision || has_gemma4_unified_vision) => {
                Some(VisionConfig::gemma4_default())
            }
            None => None,
        };

        if let Some(vision_cfg) = vision_cfg {
            let vmt = vision_cfg.model_type.to_ascii_lowercase();
            let has_qwen_patch = shards.contains("visual.patch_embed.proj.weight")
                || shards.contains("model.visual.patch_embed.proj.weight");
            let has_qwen_qkv = shards.contains("visual.blocks.0.attn.qkv.weight")
                || shards.contains("model.visual.blocks.0.attn.qkv.weight");
            let has_qwen_weights = has_qwen_patch && has_qwen_qkv;

            if (arch.is_gemma4 || vmt.starts_with("gemma4"))
                || ((has_gemma4_vision || has_gemma4_unified_vision) && !has_qwen_weights)
            {
                if has_gemma4_unified_vision {
                    let encoder =
                        Gemma4UnifiedVisionEncoder::from_safetensors(arch, &vision_cfg, shards)?;
                    registry.register(Arc::new(encoder));
                } else if has_gemma4_vision {
                    let encoder = Gemma4VisionEncoder::from_safetensors(arch, &vision_cfg, shards)?;
                    registry.register(Arc::new(encoder));
                } else {
                    tracing::warn!(
                        model_type = %vision_cfg.model_type,
                        "vision_config present but gemma4 vision_tower/vision_embedder weights absent in safetensors; skipping vision encoder"
                    );
                }
            } else if vmt.contains("qwen")
                || matches!(arch.family, ModelFamily::Qwen2 | ModelFamily::Qwen3)
                || arch.is_qwen35
                || arch.is_qwen4
                || has_qwen_weights
            {
                if has_qwen_weights {
                    let encoder = QwenVlVisionEncoder::from_safetensors(arch, &vision_cfg, shards)?;
                    registry.register(Arc::new(encoder));
                } else {
                    tracing::warn!(
                        model_type = %vision_cfg.model_type,
                        "vision_config present but qwen visual weights absent in safetensors; skipping vision encoder"
                    );
                }
            } else if shards.gguf_store().is_some() {
                // External GGUF mmproj sidecar for an encoder architecture not yet implemented
                // (e.g. Mistral Pixtral); keep text inference functional and fail-fast on image requests.
                tracing::warn!(
                    model_type = %vision_cfg.model_type,
                    "skipping unimplemented GGUF multimodal projector; text chat remains available"
                );
            } else {
                return Err(InferError::UnsupportedArchitecture(format!(
                    "unsupported vision encoder model_type '{}'",
                    vision_cfg.model_type
                )));
            }
        }

        let has_gemma4_audio = has_gemma4_audio_weights(shards);
        let audio_cfg = match arch.audio.as_ref() {
            Some(cfg) => Some(cfg.clone()),
            None if has_gemma4_audio => Some(AudioConfig::gemma4_default()),
            None => None,
        };
        if let Some(audio_cfg) = audio_cfg {
            let amt = audio_cfg.model_type.to_ascii_lowercase();
            if arch.is_gemma4
                || amt.starts_with("gemma4")
                || amt.starts_with("gemma_4")
                || has_gemma4_audio
            {
                if has_gemma4_audio {
                    let encoder = Gemma4AudioEncoder::from_safetensors(arch, &audio_cfg, shards)?;
                    registry.register(Arc::new(encoder));
                } else {
                    tracing::warn!(
                        model_type = %audio_cfg.model_type,
                        "audio_config present but gemma4 audio_tower weights absent in safetensors; skipping audio encoder"
                    );
                }
            } else {
                return Err(InferError::UnsupportedArchitecture(format!(
                    "unsupported audio encoder model_type '{}'",
                    audio_cfg.model_type
                )));
            }
        }

        Ok(registry)
    }
}

fn has_gemma4_vision_weights(shards: &SafeTensorsStore) -> bool {
    let has_patch = shards.contains("model.vision_tower.patch_embedder.input_proj.weight")
        || shards.contains("model.vision_tower.patch_embedder.input_proj.linear.weight")
        || shards.contains("vision_tower.patch_embedder.input_proj.weight")
        || shards.contains("vision_tower.patch_embedder.input_proj.linear.weight");
    let has_proj = shards.contains("model.embed_vision.embedding_projection.weight")
        || shards.contains("model.embed_vision.embedding_projection.linear.weight")
        || shards.contains("embed_vision.embedding_projection.weight")
        || shards.contains("embed_vision.embedding_projection.linear.weight");
    has_patch && has_proj
}

fn has_gemma4_unified_vision_weights(shards: &SafeTensorsStore) -> bool {
    let has_patch_dense = shards.contains("model.vision_embedder.patch_dense.weight")
        || shards.contains("vision_embedder.patch_dense.weight");
    let has_proj = shards.contains("model.embed_vision.embedding_projection.weight")
        || shards.contains("model.embed_vision.embedding_projection.linear.weight")
        || shards.contains("embed_vision.embedding_projection.weight")
        || shards.contains("embed_vision.embedding_projection.linear.weight");
    has_patch_dense && has_proj
}

fn has_gemma4_audio_weights(shards: &SafeTensorsStore) -> bool {
    shards.contains("model.audio_tower.output_proj.weight")
        || shards.contains("model.audio_tower.output_proj.linear.weight")
        || shards.contains("audio_tower.output_proj.weight")
        || shards.contains("audio_tower.output_proj.linear.weight")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use base64::Engine as _;
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::{
        ClippableLinear, DEFAULT_MAX_IMAGE_SIDE, Gemma4VisionEncoder, MultimodalRegistry,
        QwenVlVisionEncoder, resize_and_align_rgb8,
    };
    use crate::placement::config::VisionConfig;
    use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

    struct StubAudioEncoder;

    impl MultimodalEncoder for StubAudioEncoder {
        fn supported_kinds(&self) -> &[MediaKind] {
            &[MediaKind::Audio]
        }

        fn output_hidden_size(&self) -> usize {
            8
        }

        fn encode_media(
            &self,
            _device: &HalDevice,
            attachment: &MediaAttachment,
        ) -> Result<EncodedMediaSpan, InferError> {
            Ok(EncodedMediaSpan {
                kind: MediaKind::Audio,
                num_tokens: 2,
                hidden_size: 8,
                embeddings: vec![0.25; 16],
                sha256: attachment.sha256,
                grid_thw: None,
                spatial_merge_size: 1,
            })
        }
    }

    use crate::error::InferError;

    #[test]
    fn registry_supports_zero_intrusion_audio_and_resize_bounds()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut reg = MultimodalRegistry::empty();
        assert!(!reg.has_kind(MediaKind::Image));
        assert!(!reg.has_kind(MediaKind::Audio));

        let mut g_cfg = VisionConfig::gemma4_default();
        g_cfg.hidden_size = 16;
        g_cfg.intermediate_size = 32;
        g_cfg.num_hidden_layers = 1;
        g_cfg.num_attention_heads = 2;
        g_cfg.head_dim = 8;
        reg.register(Arc::new(Gemma4VisionEncoder::from_synthetic(g_cfg, 8)?));
        reg.register(Arc::new(StubAudioEncoder));
        assert!(reg.has_kind(MediaKind::Image));
        assert!(reg.has_kind(MediaKind::Audio));

        let audio = MediaAttachment::from_base64(MediaKind::Audio, "audio/wav", "AAAA");
        let audio_span = reg.encode_media(&dev, &audio)?;
        assert_eq!(audio_span.kind, MediaKind::Audio);
        assert_eq!(audio_span.num_tokens, 2);

        // Verify ClippableLinear input & output clamping
        let lin = ClippableLinear::from_parts(
            1,
            2,
            vec![1.0, 1.0],
            None,
            (Some(-1.0), Some(1.0)),
            (Some(-0.5), Some(1.5)),
        )?;
        let mut out = vec![0.0_f32; 1];
        lin.forward_batch(&dev, 1, &[5.0, 5.0], &mut out)?;
        assert!((out[0] - 1.5).abs() < 1e-5);

        // Verify resize_and_align_rgb8 enforces max_side=288 and align=48
        let big = vec![128_u8; 640 * 480 * 3];
        let (nw, nh, resized) = resize_and_align_rgb8(640, 480, &big, 48, DEFAULT_MAX_IMAGE_SIDE)?;
        assert!(nw <= DEFAULT_MAX_IMAGE_SIDE && nh <= DEFAULT_MAX_IMAGE_SIDE);
        assert_eq!((nw % 48, nh % 48), (0, 0));
        assert_eq!(resized.len(), nw * nh * 3);

        // Smoke-check QwenVlVisionEncoder synthetic construction
        let mut q_cfg = VisionConfig::qwen_vl_default();
        q_cfg.hidden_size = 16;
        q_cfg.intermediate_size = 32;
        q_cfg.num_hidden_layers = 1;
        q_cfg.num_attention_heads = 2;
        q_cfg.head_dim = 8;
        let _qwen = QwenVlVisionEncoder::from_synthetic(q_cfg, 16)?;
        Ok(())
    }

    fn write_test_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn from_model_dir_loads_gemma4_and_qwen_vl_safetensors() -> Result<(), Box<dyn std::error::Error>> {
        use crate::placement::config::ModelArchConfig;
        use crate::loader::safetensors::SafeTensorsStore;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let tmp = tempfile::tempdir()?;

        // 1. Gemma-4 safetensors with ClippableLinear bounds & factorized 2D pos table
        let gemma_json = r#"{
            "model_type": "gemma4",
            "text_config": { "model_type": "gemma4_text", "vocab_size": 16, "hidden_size": 12, "num_hidden_layers": 1, "num_attention_heads": 2 },
            "vision_config": { "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 4, "patch_size": 4, "pooling_kernel_size": 2, "rope_theta": 100.0 }
        }"#;
        let gemma_arch = ModelArchConfig::from_json_str(gemma_json)?;
        let g_path = tmp.path().join("gemma4.safetensors");
        let w8x8 = vec![0.02_f32; 8 * 8];
        let w16x8 = vec![0.02_f32; 16 * 8];
        let w8x16 = vec![0.02_f32; 8 * 16];
        let ones8 = vec![1.0_f32; 8];
        let ones4 = vec![1.0_f32; 4];
        write_test_safetensors(
            &g_path,
            &[
                ("model.vision_tower.patch_embedder.input_proj.weight", vec![8, 48], vec![0.01; 8 * 48]),
                ("model.vision_tower.patch_embedder.position_embedding_table", vec![2, 16, 8], vec![0.005; 2 * 16 * 8]),
                ("model.vision_tower.encoder.layers.0.input_layernorm.weight", vec![8], ones8.clone()),
                ("model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.vision_tower.encoder.layers.0.self_attn.q_proj.input_min", vec![], vec![-8.0]),
                ("model.vision_tower.encoder.layers.0.self_attn.q_proj.output_max", vec![], vec![8.0]),
                ("model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight", vec![8, 8], w8x8),
                ("model.vision_tower.encoder.layers.0.self_attn.q_norm.weight", vec![4], ones4.clone()),
                ("model.vision_tower.encoder.layers.0.self_attn.k_norm.weight", vec![4], ones4),
                ("model.vision_tower.encoder.layers.0.post_attention_layernorm.weight", vec![8], ones8.clone()),
                ("model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight", vec![8], ones8.clone()),
                ("model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight", vec![16, 8], w16x8.clone()),
                ("model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight", vec![16, 8], w16x8),
                ("model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight", vec![8, 16], w8x16),
                ("model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight", vec![8], ones8),
                ("model.embed_vision.embedding_projection.weight", vec![12, 8], vec![0.03; 12 * 8]),
            ],
        )?;
        let g_reg = MultimodalRegistry::from_model_dir(&gemma_arch, &SafeTensorsStore::open_file(&g_path)?)?;
        assert!(g_reg.has_kind(MediaKind::Image));

        // 2. Qwen-VL safetensors with 5D Conv3d patch_embed and merger
        let qwen_json = r#"{
            "model_type": "qwen2_5_vl",
            "vocab_size": 16, "hidden_size": 12, "num_hidden_layers": 1, "num_attention_heads": 2,
            "vision_config": { "hidden_size": 8, "intermediate_size": 16, "depth": 1, "num_heads": 2, "patch_size": 4, "spatial_merge_size": 2 }
        }"#;
        let qwen_arch = ModelArchConfig::from_json_str(qwen_json)?;
        let q_path = tmp.path().join("qwen_vl.safetensors");
        let ones8 = vec![1.0_f32; 8];
        write_test_safetensors(
            &q_path,
            &[
                ("visual.patch_embed.proj.weight", vec![8, 3, 2, 4, 4], vec![0.01; 8 * 3 * 2 * 4 * 4]),
                ("visual.blocks.0.norm1.weight", vec![8], ones8.clone()),
                ("visual.blocks.0.attn.qkv.weight", vec![24, 8], vec![0.02; 24 * 8]),
                ("visual.blocks.0.attn.proj.weight", vec![8, 8], vec![0.02; 64]),
                ("visual.blocks.0.norm2.weight", vec![8], ones8.clone()),
                ("visual.blocks.0.mlp.gate_proj.weight", vec![16, 8], vec![0.02; 128]),
                ("visual.blocks.0.mlp.up_proj.weight", vec![16, 8], vec![0.02; 128]),
                ("visual.blocks.0.mlp.down_proj.weight", vec![8, 16], vec![0.02; 128]),
                ("visual.merger.ln_q.weight", vec![8], ones8),
                ("visual.merger.mlp.0.weight", vec![32, 32], vec![0.01; 32 * 32]),
                ("visual.merger.mlp.2.weight", vec![12, 32], vec![0.02; 12 * 32]),
            ],
        )?;
        let q_reg = MultimodalRegistry::from_model_dir(&qwen_arch, &SafeTensorsStore::open_file(&q_path)?)?;
        assert!(q_reg.has_kind(MediaKind::Image));

        // Encode a small PNG through both loaded registries
        let mut png = Vec::new();
        image::RgbImage::from_pixel(8, 8, image::Rgb([10, 200, 100]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
        let att = MediaAttachment::from_base64(
            MediaKind::Image,
            "image/png",
            base64::engine::general_purpose::STANDARD.encode(&png),
        );
        let g_span = g_reg.encode_media(&dev, &att)?;
        let q_span = q_reg.encode_media(&dev, &att)?;
        assert_eq!((g_span.hidden_size, g_span.num_tokens), (12, 1));
        assert_eq!((q_span.hidden_size, q_span.num_tokens), (12, 1));
        Ok(())
    }

    #[test]
    fn from_model_dir_registers_gemma4_audio_alongside_vision()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::placement::config::ModelArchConfig;
        use crate::loader::safetensors::SafeTensorsStore;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let tmp = tempfile::tempdir()?;
        let omni_json = r#"{
            "model_type": "gemma4",
            "text_config": { "model_type": "gemma4_text", "vocab_size": 16, "hidden_size": 12, "num_hidden_layers": 1, "num_attention_heads": 2 },
            "vision_config": { "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 4, "patch_size": 4, "pooling_kernel_size": 2, "rope_theta": 100.0 },
            "audio_config": { "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "output_proj_dims": 10, "subsampling_conv_channels": [4, 2], "feature_size": 16 }
        }"#;
        let omni_arch = ModelArchConfig::from_json_str(omni_json)?;
        let st_path = tmp.path().join("gemma4_omni.safetensors");
        let (w8, w16x8, w8x16, o8, o4, o2) = (
            vec![0.02_f32; 64], vec![0.02_f32; 128], vec![0.02_f32; 128],
            vec![1.0_f32; 8], vec![1.0_f32; 4], vec![1.0_f32; 2],
        );
        let mut specs: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.vision_tower.patch_embedder.input_proj.weight".into(), vec![8, 48], vec![0.01; 384]),
            ("model.vision_tower.patch_embedder.position_embedding_table".into(), vec![2, 16, 8], vec![0.005; 256]),
            ("model.embed_vision.embedding_projection.weight".into(), vec![12, 8], vec![0.03; 96]),
            ("model.audio_tower.subsample_conv_projection.layer0.conv.weight".into(), vec![4, 1, 3, 3], vec![0.05; 36]),
            ("model.audio_tower.subsample_conv_projection.layer0.norm.weight".into(), vec![4], o4.clone()),
            ("model.audio_tower.subsample_conv_projection.layer1.conv.weight".into(), vec![2, 4, 3, 3], vec![0.03; 72]),
            ("model.audio_tower.subsample_conv_projection.layer1.norm.weight".into(), vec![2], o2),
            ("model.audio_tower.subsample_conv_projection.input_proj_linear.weight".into(), vec![8, 8], w8.clone()),
            ("model.audio_tower.conformer.0.self_attn.per_dim_scale.per_dim_scale".into(), vec![4], vec![0.0; 4]),
            ("model.audio_tower.conformer.0.lconv1d.depthwise_conv1d.weight".into(), vec![8, 1, 5], vec![0.04; 40]),
            ("model.audio_tower.output_proj.weight".into(), vec![10, 8], vec![0.02; 80]),
            ("model.audio_tower.output_proj.bias".into(), vec![10], vec![0.01; 10]),
            ("model.embed_audio.embedding_projection.weight".into(), vec![12, 10], vec![0.03; 120]),
        ];
        for n in [
            "vision_tower.encoder.layers.0.input_layernorm", "vision_tower.encoder.layers.0.post_attention_layernorm",
            "vision_tower.encoder.layers.0.pre_feedforward_layernorm", "vision_tower.encoder.layers.0.post_feedforward_layernorm",
            "audio_tower.conformer.0.feed_forward1.pre_layer_norm", "audio_tower.conformer.0.norm_pre_attn",
            "audio_tower.conformer.0.norm_post_attn", "audio_tower.conformer.0.lconv1d.pre_layer_norm",
            "audio_tower.conformer.0.lconv1d.conv_norm", "audio_tower.conformer.0.feed_forward2.pre_layer_norm",
            "audio_tower.conformer.0.norm_out",
        ] {
            specs.push((format!("model.{n}.weight"), vec![8], o8.clone()));
        }
        for n in ["q_norm", "k_norm"] {
            specs.push((format!("model.vision_tower.encoder.layers.0.self_attn.{n}.weight"), vec![4], o4.clone()));
        }
        for (p, s, d) in [
            ("vision_tower.encoder.layers.0.self_attn.q_proj", vec![8, 8], &w8),
            ("vision_tower.encoder.layers.0.self_attn.k_proj", vec![8, 8], &w8),
            ("vision_tower.encoder.layers.0.self_attn.v_proj", vec![8, 8], &w8),
            ("vision_tower.encoder.layers.0.self_attn.o_proj", vec![8, 8], &w8),
            ("vision_tower.encoder.layers.0.mlp.gate_proj", vec![16, 8], &w16x8),
            ("vision_tower.encoder.layers.0.mlp.up_proj", vec![16, 8], &w16x8),
            ("vision_tower.encoder.layers.0.mlp.down_proj", vec![8, 16], &w8x16),
            ("audio_tower.conformer.0.feed_forward1.ffw_layer_1", vec![16, 8], &w16x8),
            ("audio_tower.conformer.0.feed_forward1.ffw_layer_2", vec![8, 16], &w8x16),
            ("audio_tower.conformer.0.self_attn.q_proj", vec![8, 8], &w8),
            ("audio_tower.conformer.0.self_attn.k_proj", vec![8, 8], &w8),
            ("audio_tower.conformer.0.self_attn.v_proj", vec![8, 8], &w8),
            ("audio_tower.conformer.0.self_attn.relative_k_proj", vec![8, 8], &w8),
            ("audio_tower.conformer.0.self_attn.post", vec![8, 8], &w8),
            ("audio_tower.conformer.0.lconv1d.linear_start", vec![16, 8], &w16x8),
            ("audio_tower.conformer.0.lconv1d.linear_end", vec![8, 8], &w8),
            ("audio_tower.conformer.0.feed_forward2.ffw_layer_1", vec![16, 8], &w16x8),
            ("audio_tower.conformer.0.feed_forward2.ffw_layer_2", vec![8, 16], &w8x16),
        ] {
            specs.push((format!("model.{p}.linear.weight"), s, d.clone()));
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> =
            specs.iter().map(|(n, s, d)| (n.as_str(), s.clone(), d.clone())).collect();
        write_test_safetensors(&st_path, &borrowed)?;

        let reg = MultimodalRegistry::from_model_dir(&omni_arch, &SafeTensorsStore::open_file(&st_path)?)?;
        assert!(reg.has_kind(MediaKind::Image));
        assert!(reg.has_kind(MediaKind::Audio));

        let mut png = Vec::new();
        image::RgbImage::from_pixel(8, 8, image::Rgb([10, 200, 100]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
        let img_span = reg.encode_media(&dev, &MediaAttachment::from_base64(
            MediaKind::Image, "image/png", base64::engine::general_purpose::STANDARD.encode(&png),
        ))?;
        assert_eq!((img_span.kind, img_span.hidden_size), (MediaKind::Image, 12));

        let mut wav = Vec::with_capacity(44 + 640);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + 640_u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&16_000_u32.to_le_bytes());
        wav.extend_from_slice(&32_000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&640_u32.to_le_bytes());
        wav.resize(44 + 640, 1);
        let aud_span = reg.encode_media(&dev, &MediaAttachment::from_base64(
            MediaKind::Audio, "audio/wav", base64::engine::general_purpose::STANDARD.encode(&wav),
        ))?;
        assert_eq!((aud_span.kind, aud_span.hidden_size, aud_span.grid_thw), (MediaKind::Audio, 12, None));
        Ok(())
    }

    #[test]
    fn registry_encode_media_cached_hits_isolates_salts_evicts_and_volatile_zeroizes()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingImageEncoder {
            calls: Arc<AtomicUsize>,
        }

        impl MultimodalEncoder for CountingImageEncoder {
            fn supported_kinds(&self) -> &[MediaKind] {
                &[MediaKind::Image]
            }

            fn output_hidden_size(&self) -> usize {
                4
            }

            fn encode_media(
                &self,
                _device: &HalDevice,
                attachment: &MediaAttachment,
            ) -> Result<EncodedMediaSpan, InferError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(EncodedMediaSpan {
                    kind: MediaKind::Image,
                    num_tokens: 2,
                    hidden_size: 4,
                    embeddings: vec![n as f32; 8],
                    sha256: attachment.sha256,
                    grid_thw: None,
                    spatial_merge_size: 1,
                })
            }
        }

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let calls = Arc::new(AtomicUsize::new(0));
        // Capacity: 2 entries * (8 floats * 4 bytes = 32 bytes) = 64 bytes
        let mut reg = MultimodalRegistry::empty().with_feature_cache_limits(64, 2);
        reg.register(Arc::new(CountingImageEncoder {
            calls: Arc::clone(&calls),
        }));
        let stats_handle = reg.feature_cache_stats_handle();

        let img_a = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
        let img_b = MediaAttachment::from_base64(MediaKind::Image, "image/png", "BBBB");
        let img_c = MediaAttachment::from_base64(MediaKind::Image, "image/png", "CCCC");

        // 1. Same image + same salt -> 1 encode call, 2nd call is zero-reencode hit
        let span_a1 = reg.encode_media_cached(&dev, &img_a, "tenant:1", true)?;
        let span_a2 = reg.encode_media_cached(&dev, &img_a, "tenant:1", true)?;
        assert_eq!(span_a1, span_a2);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(reg.feature_cache_stats().hits, 1);
        assert_eq!(reg.feature_cache_stats().misses, 1);

        // 2. Same image + different salt -> isolated miss
        let span_a_other_salt = reg.encode_media_cached(&dev, &img_a, "tenant:2", true)?;
        assert_ne!(span_a_other_salt.embeddings, span_a1.embeddings);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // 3. Different image -> miss; capacity=2 evicts LRU (img_a @ tenant:1) and volatile-zeroes 8 floats
        let _span_b = reg.encode_media_cached(&dev, &img_b, "tenant:1", true)?;
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(stats_handle.evictions(), 1);
        assert_eq!(stats_handle.volatile_zeroized_entries(), 1);
        assert_eq!(stats_handle.volatile_zeroized_floats(), 8);

        // 4. Another image -> evicts (img_a @ tenant:2)
        let _span_c = reg.encode_media_cached(&dev, &img_c, "tenant:1", true)?;
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(stats_handle.evictions(), 2);
        assert_eq!(stats_handle.volatile_zeroized_entries(), 2);
        assert_eq!(stats_handle.volatile_zeroized_floats(), 16);

        // 5. Dropping registry volatile-zeroes remaining 2 no_disk_cache entries (16 more floats)
        drop(reg);
        assert_eq!(stats_handle.volatile_zeroized_entries(), 4);
        assert_eq!(stats_handle.volatile_zeroized_floats(), 32);
        Ok(())
    }
}
