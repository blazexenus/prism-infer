//! Encoder-free Gemma-4 Unified Vision Embedder (`Gemma4UnifiedVisionEncoder`).
//!
//! Implements the `gemma4_unified_vision` pipeline (e.g. `gemma-4-12B-it`):
//! `raw_48x48_patches -> patch_ln1 -> patch_dense -> patch_ln2 -> +pos_embedding(x,y) -> pos_norm -> rmsnorm_weightless -> embedding_projection`.

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::loader::safetensors::SafeTensorsStore;
use crate::placement::config::{ModelArchConfig, VisionConfig};
use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

use super::{
    ClippableLinear, VisionNorm, preprocess_rgb8_pixels, resize_and_align_rgb8,
    rmsnorm_weightless_inplace,
};

const SUPPORTED_IMAGE_KINDS: [MediaKind; 1] = [MediaKind::Image];

/// Encoder-free Gemma-4 Unified Vision Embedder (`vision_embedder` + `embed_vision`).
#[derive(Debug, Clone)]
pub struct Gemma4UnifiedVisionEncoder {
    config: VisionConfig,
    model_patch_size: usize,
    mm_embed_dim: usize,
    llm_hidden_size: usize,
    max_pos: usize,
    patch_ln1: VisionNorm,
    patch_dense: ClippableLinear,
    patch_ln2: VisionNorm,
    /// Factorized 2D position table of shape `[max_pos, 2, mm_embed_dim]` (`[x, 0]` + `[y, 1]`).
    pos_embedding: Vec<f32>,
    pos_norm: VisionNorm,
    embedding_projection: ClippableLinear,
}

impl Gemma4UnifiedVisionEncoder {
    /// Loads a `gemma4_unified_vision` embedder from safetensors shards.
    pub fn from_safetensors(
        _arch: &ModelArchConfig,
        vision_cfg: &VisionConfig,
        shards: &SafeTensorsStore,
    ) -> Result<Self, InferError> {
        vision_cfg.validate()?;
        let model_patch_size = vision_cfg
            .patch_size
            .checked_mul(vision_cfg.pooling_kernel_size)
            .filter(|&p| p > 0)
            .ok_or_else(|| {
                InferError::InvalidArtifact(
                    "gemma4_unified_vision invalid patch_size * pooling_kernel_size".to_owned(),
                )
            })?;
        let patch_dim = model_patch_size
            .checked_mul(model_patch_size)
            .and_then(|area| area.checked_mul(3))
            .ok_or_else(|| {
                InferError::InvalidArtifact("gemma4_unified_vision patch_dim overflow".to_owned())
            })?;

        let prefix = if shards.contains("model.vision_embedder.patch_dense.weight") {
            "model."
        } else {
            ""
        };

        let patch_ln1 = VisionNorm::load_auto(shards, &format!("{prefix}vision_embedder.patch_ln1"))?;
        if patch_ln1.dim() != Some(patch_dim) {
            return Err(InferError::InvalidArtifact(format!(
                "gemma4_unified patch_ln1 dim {:?} != expected patch_dim {patch_dim} (model_patch_size={model_patch_size})",
                patch_ln1.dim()
            )));
        }

        let patch_dense =
            ClippableLinear::load_required(shards, &format!("{prefix}vision_embedder.patch_dense"))?;
        if patch_dense.in_dim != patch_dim {
            return Err(InferError::InvalidArtifact(format!(
                "gemma4_unified patch_dense in_dim {} != expected patch_dim {patch_dim}",
                patch_dense.in_dim
            )));
        }
        let mm_embed_dim = patch_dense.out_dim;

        let patch_ln2 = VisionNorm::load_auto(shards, &format!("{prefix}vision_embedder.patch_ln2"))?;
        if patch_ln2.dim() != Some(mm_embed_dim) {
            return Err(InferError::InvalidArtifact(format!(
                "gemma4_unified patch_ln2 dim {:?} != mm_embed_dim {mm_embed_dim}",
                patch_ln2.dim()
            )));
        }

        let pos_name = format!("{prefix}vision_embedder.pos_embedding");
        let (pos_shape, pos_embedding) = shards.read_f32(&pos_name)?;
        let max_pos = match pos_shape.as_slice() {
            [max_p, 2, h] if *max_p > 0 && *h == mm_embed_dim => *max_p,
            _ => {
                return Err(InferError::InvalidArtifact(format!(
                    "gemma4_unified pos_embedding '{pos_name}' shape {pos_shape:?} != [max_pos, 2, {mm_embed_dim}]"
                )));
            }
        };

        let pos_norm = VisionNorm::load_auto(shards, &format!("{prefix}vision_embedder.pos_norm"))?;
        if pos_norm.dim() != Some(mm_embed_dim) {
            return Err(InferError::InvalidArtifact(format!(
                "gemma4_unified pos_norm dim {:?} != mm_embed_dim {mm_embed_dim}",
                pos_norm.dim()
            )));
        }

        let embedding_projection = ClippableLinear::load_required(
            shards,
            &format!("{prefix}embed_vision.embedding_projection"),
        )?;
        if embedding_projection.in_dim != mm_embed_dim {
            return Err(InferError::InvalidArtifact(format!(
                "gemma4_unified embedding_projection in_dim {} != mm_embed_dim {mm_embed_dim}",
                embedding_projection.in_dim
            )));
        }

        Ok(Self {
            config: vision_cfg.clone(),
            model_patch_size,
            mm_embed_dim,
            llm_hidden_size: embedding_projection.out_dim,
            max_pos,
            patch_ln1,
            patch_dense,
            patch_ln2,
            pos_embedding,
            pos_norm,
            embedding_projection,
        })
    }

    fn add_pos_embedding(&self, coords: &[(usize, usize)], hidden: &mut [f32]) -> Result<(), InferError> {
        let h = self.mm_embed_dim;
        for (patch_idx, &(px, py)) in coords.iter().enumerate() {
            if px >= self.max_pos || py >= self.max_pos {
                return Err(InferError::InvalidRequest(format!(
                    "gemma4_unified patch coord ({px}, {py}) exceeds max_pos {}",
                    self.max_pos
                )));
            }
            let tx_start = (px * 2) * h;
            let ty_start = (py * 2 + 1) * h;
            let tx = &self.pos_embedding[tx_start..tx_start + h];
            let ty = &self.pos_embedding[ty_start..ty_start + h];
            let dst = &mut hidden[patch_idx * h..(patch_idx + 1) * h];
            for d in 0..h {
                dst[d] += tx[d] + ty[d];
            }
        }
        Ok(())
    }
}

impl MultimodalEncoder for Gemma4UnifiedVisionEncoder {
    fn supported_kinds(&self) -> &[MediaKind] {
        &SUPPORTED_IMAGE_KINDS
    }

    fn output_hidden_size(&self) -> usize {
        self.llm_hidden_size
    }

    fn vision_config(&self) -> Option<&VisionConfig> {
        Some(&self.config)
    }

    fn encode_media(
        &self,
        device: &HalDevice,
        attachment: &MediaAttachment,
    ) -> Result<EncodedMediaSpan, InferError> {
        if !self.supports_kind(attachment.kind) {
            return Err(InferError::InvalidRequest(format!(
                "Gemma4UnifiedVisionEncoder does not support '{}' modality",
                attachment.kind.as_str()
            )));
        }
        let (orig_w, orig_h, rgb8) = attachment.decode_rgb8()?;
        let (width, height, aligned_rgb) = resize_and_align_rgb8(
            orig_w,
            orig_h,
            &rgb8,
            self.model_patch_size,
            self.config.max_image_side,
        )?;
        let pixels = preprocess_rgb8_pixels(
            &aligned_rgb,
            self.config.do_normalize,
            self.config.image_mean,
            self.config.image_std,
        );

        let grid_h = height / self.model_patch_size;
        let grid_w = width / self.model_patch_size;
        let num_patches = grid_h * grid_w;
        let patch_dim = self.model_patch_size * self.model_patch_size * 3;
        let h = self.mm_embed_dim;
        let eps = self.config.rms_norm_eps;

        let mut patches = Vec::with_capacity(num_patches * patch_dim);
        let mut coords = Vec::with_capacity(num_patches);
        for py in 0..grid_h {
            for px in 0..grid_w {
                coords.push((px, py));
                let (y0, x0) = (py * self.model_patch_size, px * self.model_patch_size);
                for dy in 0..self.model_patch_size {
                    let row_start = ((y0 + dy) * width + x0) * 3;
                    patches.extend_from_slice(&pixels[row_start..row_start + self.model_patch_size * 3]);
                }
            }
        }

        let mut ln1_out = vec![0.0_f32; num_patches * patch_dim];
        self.patch_ln1
            .forward_batch(device, num_patches, patch_dim, &patches, eps, &mut ln1_out)?;

        let mut dense_out = vec![0.0_f32; num_patches * h];
        self.patch_dense
            .forward_batch(device, num_patches, &ln1_out, &mut dense_out)?;

        let mut hidden = vec![0.0_f32; num_patches * h];
        self.patch_ln2
            .forward_batch(device, num_patches, h, &dense_out, eps, &mut hidden)?;

        self.add_pos_embedding(&coords, &mut hidden)?;

        let mut normed = vec![0.0_f32; num_patches * h];
        self.pos_norm
            .forward_batch(device, num_patches, h, &hidden, eps, &mut normed)?;

        rmsnorm_weightless_inplace(num_patches, h, &mut normed, eps)?;

        let mut projected = vec![0.0_f32; num_patches * self.llm_hidden_size];
        self.embedding_projection
            .forward_batch(device, num_patches, &normed, &mut projected)?;

        let span = EncodedMediaSpan {
            kind: MediaKind::Image,
            num_tokens: num_patches,
            hidden_size: self.llm_hidden_size,
            embeddings: projected,
            sha256: attachment.sha256,
            grid_thw: Some([1, grid_h, grid_w]),
            spatial_merge_size: 1,
        };
        span.validate()?;
        Ok(span)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use base64::Engine as _;
    use image::{ImageFormat, Rgb, RgbImage};
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::Gemma4UnifiedVisionEncoder;
    use crate::loader::safetensors::SafeTensorsStore;
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::vision::{MediaAttachment, MediaKind};
    use crate::runtime::vision_encoder::MultimodalRegistry;

    fn make_png_data_uri(w: u32, h: u32) -> Result<String, Box<dyn std::error::Error>> {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let r = if x < w / 2 { 240 } else { 30 };
                let g = if y < h / 2 { 20 } else { 200 };
                img.put_pixel(x, y, Rgb([r, g, 40]));
            }
        }
        let mut bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)?;
        Ok(format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        ))
    }

    fn write_f32_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut payload = Vec::new();
        for (name, shape, data) in tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_json: Vec<String> = shape.iter().map(ToString::to_string).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_json.join(",")
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut file_bytes = Vec::with_capacity(8 + header.len() + payload.len());
        file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        file_bytes.extend_from_slice(&payload);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn gemma4_unified_vision_auto_registers_and_encodes_with_pos_emb()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg_json = r#"{
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": 32
            },
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "mm_embed_dim": 4,
                "mm_posemb_size": 8,
                "model_patch_size": 4,
                "patch_size": 2,
                "pooling_kernel_size": 2,
                "rms_norm_eps": 1e-6
            }
        }"#;
        let proc_json = r#"{
            "image_processor": {
                "do_normalize": false,
                "image_mean": [0.0, 0.0, 0.0],
                "image_std": [1.0, 1.0, 1.0]
            }
        }"#;
        std::fs::write(tmp.path().join("config.json"), cfg_json)?;
        std::fs::write(tmp.path().join("processor_config.json"), proc_json)?;

        let arch = ModelArchConfig::from_model_dir(tmp.path())?;
        let vision_cfg = arch
            .vision
            .as_ref()
            .ok_or("missing parsed gemma4_unified vision_config")?;
        assert!(!vision_cfg.do_normalize);
        assert_eq!(vision_cfg.hidden_size, 4);

        // model_patch_size = 2 * 2 = 4 => patch_dim = 4 * 4 * 3 = 48.
        let patch_dim = 48usize;
        let h = 4usize;
        let max_pos = 8usize;
        let mut dense_w = vec![0.0_f32; h * patch_dim];
        for r in 0..h {
            dense_w[r * patch_dim + r] = 1.0;
        }
        let mut pos_emb = vec![0.0_f32; max_pos * 2 * h];
        // Differentiate x=0 vs x=1 and y=0 vs y=1 so spatial position visibly shifts embeddings.
        for d in 0..h {
            pos_emb[2 * h + d] = (d as f32 + 1.0) * 0.5;
            pos_emb[3 * h + d] = -((d as f32 + 1.0) * 0.25);
        }
        let mut proj_w = vec![0.0_f32; h * h];
        for i in 0..h {
            proj_w[i * h + i] = 2.0;
        }

        let st_path = tmp.path().join("model.safetensors");
        write_f32_safetensors(
            &st_path,
            &[
                ("model.vision_embedder.patch_ln1.weight", vec![patch_dim], vec![1.0; patch_dim]),
                ("model.vision_embedder.patch_ln1.bias", vec![patch_dim], vec![0.0; patch_dim]),
                ("model.vision_embedder.patch_dense.weight", vec![h, patch_dim], dense_w),
                ("model.vision_embedder.patch_dense.bias", vec![h], vec![0.1, -0.1, 0.2, -0.2]),
                ("model.vision_embedder.patch_ln2.weight", vec![h], vec![1.0; h]),
                ("model.vision_embedder.patch_ln2.bias", vec![h], vec![0.0; h]),
                ("model.vision_embedder.pos_embedding", vec![max_pos, 2, h], pos_emb),
                ("model.vision_embedder.pos_norm.weight", vec![h], vec![1.0; h]),
                ("model.vision_embedder.pos_norm.bias", vec![h], vec![0.0; h]),
                ("model.embed_vision.embedding_projection.weight", vec![h, h], proj_w),
            ],
        )?;

        let shards = SafeTensorsStore::open_dir(tmp.path())?;
        let reg = MultimodalRegistry::from_model_dir(&arch, &shards)?;
        assert!(reg.has_kind(MediaKind::Image));

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let att = MediaAttachment::from_image_uri(&make_png_data_uri(8, 8)?);
        let span = reg.encode_media(&dev, &att)?;
        assert_eq!(span.num_tokens, 4); // (8/4) * (8/4)
        assert_eq!(span.hidden_size, 4);
        assert_eq!(span.grid_thw, Some([1, 2, 2]));
        assert_eq!(span.spatial_merge_size, 1);
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
        // rmsnorm_weightless produces unit RMS; identity*2.0 projection produces RMS == 2.0 per token.
        for tok in span.embeddings.chunks_exact(h) {
            let rms = (tok.iter().map(|v| v * v).sum::<f32>() / (h as f32)).sqrt();
            assert!((rms - 2.0).abs() < 1e-3, "expected projected token RMS ~2.0, got {rms}");
        }
        // Top-left (0,0) and bottom-right (1,1) patches differ due to color + pos_embedding.
        assert_ne!(&span.embeddings[0..4], &span.embeddings[12..16]);

        // Adversarial: bad pos_embedding shape must fail closed.
        let bad_dir = tempfile::tempdir()?;
        write_f32_safetensors(
            &bad_dir.path().join("model.safetensors"),
            &[
                ("model.vision_embedder.patch_ln1.weight", vec![patch_dim], vec![1.0; patch_dim]),
                ("model.vision_embedder.patch_ln1.bias", vec![patch_dim], vec![0.0; patch_dim]),
                ("model.vision_embedder.patch_dense.weight", vec![h, patch_dim], vec![0.0; h * patch_dim]),
                ("model.vision_embedder.patch_dense.bias", vec![h], vec![0.0; h]),
                ("model.vision_embedder.patch_ln2.weight", vec![h], vec![1.0; h]),
                ("model.vision_embedder.patch_ln2.bias", vec![h], vec![0.0; h]),
                ("model.vision_embedder.pos_embedding", vec![2, max_pos, h], vec![0.0; 2 * max_pos * h]),
                ("model.vision_embedder.pos_norm.weight", vec![h], vec![1.0; h]),
                ("model.vision_embedder.pos_norm.bias", vec![h], vec![0.0; h]),
                ("model.embed_vision.embedding_projection.weight", vec![h, h], vec![0.0; h * h]),
            ],
        )?;
        let bad_shards = SafeTensorsStore::open_dir(bad_dir.path())?;
        assert!(Gemma4UnifiedVisionEncoder::from_safetensors(&arch, vision_cfg, &bad_shards).is_err());
        Ok(())
    }
}
