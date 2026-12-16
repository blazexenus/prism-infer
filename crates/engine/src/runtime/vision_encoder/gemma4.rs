//! Gemma-4 Vision Tower (`Gemma4VisionEncoder`) implementing [`MultimodalEncoder`].

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::placement::config::{ModelArchConfig, VisionConfig};
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

use super::{
    AttentionShape, ClippableLinear, Rope2dStyle, add_residual_inplace, apply_rope_2d_f32,
    bidirectional_mha_f32, geglu_f32, preprocess_rgb8_pixels, resize_and_align_rgb8,
    rmsnorm_weighted_batch, rmsnorm_weightless_inplace,
};

const SUPPORTED_IMAGE_KINDS: [MediaKind; 1] = [MediaKind::Image];

#[derive(Debug, Clone)]
enum PositionEmbeddingTable {
    /// Factorized 2D lookup table of shape `[2, max_side, hidden_size]` (`x` then `y`).
    Factorized2d { max_side: usize, data: Vec<f32> },
    /// Flat 1D patch position table of shape `[max_patches, hidden_size]`.
    Flat { max_patches: usize, data: Vec<f32> },
}

impl PositionEmbeddingTable {
    fn load(shards: &SafeTensorsStore, name: &str, hidden_size: usize) -> Result<Self, InferError> {
        let (shape, data) = shards.read_f32(name)?;
        match shape.as_slice() {
            [2, max_side, h] if *max_side > 0 && *h == hidden_size => Ok(Self::Factorized2d {
                max_side: *max_side,
                data,
            }),
            [max_patches, h] if *max_patches > 0 && *h == hidden_size => Ok(Self::Flat {
                max_patches: *max_patches,
                data,
            }),
            _ => Err(InferError::InvalidArtifact(format!(
                "invalid Gemma-4 position_embedding_table '{name}' shape {shape:?} (hidden_size={hidden_size})"
            ))),
        }
    }

    fn add_to_hidden(&self, coords: &[(i32, i32)], h: usize, hidden: &mut [f32]) -> Result<(), InferError> {
        match self {
            Self::Factorized2d { max_side, data } => {
                let axis_stride = max_side * h;
                for (patch_idx, &(px, py)) in coords.iter().enumerate() {
                    let x = usize::try_from(px).map_err(|_| InferError::InvalidRequest("negative patch x".to_owned()))?;
                    let y = usize::try_from(py).map_err(|_| InferError::InvalidRequest("negative patch y".to_owned()))?;
                    if x >= *max_side || y >= *max_side {
                        return Err(InferError::InvalidRequest(format!(
                            "patch coord ({x}, {y}) exceeds position_embedding_table max_side {max_side}"
                        )));
                    }
                    let tx = &data[x * h..(x + 1) * h];
                    let ty = &data[axis_stride + y * h..axis_stride + (y + 1) * h];
                    let dst = &mut hidden[patch_idx * h..(patch_idx + 1) * h];
                    for d in 0..h {
                        dst[d] += tx[d] + ty[d];
                    }
                }
            }
            Self::Flat { max_patches, data } => {
                if coords.len() > *max_patches {
                    return Err(InferError::InvalidRequest(format!(
                        "patch count {} exceeds position_embedding_table max_patches {max_patches}",
                        coords.len()
                    )));
                }
                let side = (*max_patches as f64).sqrt().round() as usize;
                let is_square = side * side == *max_patches;
                let stride = if is_square {
                    side
                } else {
                    coords
                        .iter()
                        .filter_map(|&(px, _)| usize::try_from(px).ok())
                        .max()
                        .map_or(1, |m| m + 1)
                };
                for (patch_idx, &(px, py)) in coords.iter().enumerate() {
                    let x = usize::try_from(px)
                        .map_err(|_| InferError::InvalidRequest("negative patch x".to_owned()))?;
                    let y = usize::try_from(py)
                        .map_err(|_| InferError::InvalidRequest("negative patch y".to_owned()))?;
                    if is_square && (x >= stride || y >= stride) {
                        return Err(InferError::InvalidRequest(format!(
                            "patch coord ({x}, {y}) exceeds flat position_embedding_table grid {stride}x{stride}"
                        )));
                    }
                    let pos_idx = y
                        .checked_mul(stride)
                        .and_then(|base| base.checked_add(x))
                        .ok_or_else(|| {
                            InferError::InvalidRequest("flat position index overflow".to_owned())
                        })?;
                    if pos_idx >= *max_patches {
                        return Err(InferError::InvalidRequest(format!(
                            "patch coord ({x}, {y}) maps to index {pos_idx} >= max_patches {max_patches}"
                        )));
                    }
                    let src = &data[pos_idx * h..(pos_idx + 1) * h];
                    let dst = &mut hidden[patch_idx * h..(patch_idx + 1) * h];
                    for d in 0..h {
                        dst[d] += src[d];
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Gemma4VisionLayer {
    input_layernorm: Vec<f32>,
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    o_proj: ClippableLinear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    pre_feedforward_layernorm: Vec<f32>,
    gate_proj: ClippableLinear,
    up_proj: ClippableLinear,
    down_proj: ClippableLinear,
    post_feedforward_layernorm: Vec<f32>,
}

/// Pure Rust Gemma-4 Vision Encoder (`vision_tower` + `embed_vision`).
#[derive(Debug, Clone)]
pub struct Gemma4VisionEncoder {
    config: VisionConfig,
    llm_hidden_size: usize,
    input_proj: ClippableLinear,
    position_embedding_table: PositionEmbeddingTable,
    layers: Vec<Gemma4VisionLayer>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    embedding_projection: ClippableLinear,
}

impl Gemma4VisionEncoder {
    /// Loads a Gemma-4 vision encoder from safetensors shards.
    pub fn from_safetensors(
        _arch: &ModelArchConfig,
        vision_cfg: &VisionConfig,
        shards: &SafeTensorsStore,
    ) -> Result<Self, InferError> {
        vision_cfg.validate()?;
        let h = vision_cfg.hidden_size;
        let head_dim = vision_cfg.head_dim;
        let prefix = if shards.contains("model.vision_tower.patch_embedder.input_proj.weight")
            || shards.contains("model.vision_tower.patch_embedder.input_proj.linear.weight")
        {
            "model."
        } else {
            ""
        };

        let input_proj = load_gemma4_patch_input_proj(
            shards,
            &format!("{prefix}vision_tower.patch_embedder.input_proj"),
            h,
            vision_cfg.patch_size,
        )?;

        let position_embedding_table = PositionEmbeddingTable::load(
            shards,
            &format!("{prefix}vision_tower.patch_embedder.position_embedding_table"),
            h,
        )?;

        let mut layers = Vec::with_capacity(vision_cfg.num_hidden_layers);
        for i in 0..vision_cfg.num_hidden_layers {
            let lp = format!("{prefix}vision_tower.encoder.layers.{i}");
            let layer = Gemma4VisionLayer {
                input_layernorm: read_rms_vec(shards, &format!("{lp}.input_layernorm.weight"), h)?,
                q_proj: ClippableLinear::load_required(shards, &format!("{lp}.self_attn.q_proj"))?,
                k_proj: ClippableLinear::load_required(shards, &format!("{lp}.self_attn.k_proj"))?,
                v_proj: ClippableLinear::load_required(shards, &format!("{lp}.self_attn.v_proj"))?,
                o_proj: ClippableLinear::load_required(shards, &format!("{lp}.self_attn.o_proj"))?,
                q_norm: read_rms_vec(shards, &format!("{lp}.self_attn.q_norm.weight"), head_dim)?,
                k_norm: read_rms_vec(shards, &format!("{lp}.self_attn.k_norm.weight"), head_dim)?,
                post_attention_layernorm: read_rms_vec(shards, &format!("{lp}.post_attention_layernorm.weight"), h)?,
                pre_feedforward_layernorm: read_rms_vec(shards, &format!("{lp}.pre_feedforward_layernorm.weight"), h)?,
                gate_proj: ClippableLinear::load_required(shards, &format!("{lp}.mlp.gate_proj"))?,
                up_proj: ClippableLinear::load_required(shards, &format!("{lp}.mlp.up_proj"))?,
                down_proj: ClippableLinear::load_required(shards, &format!("{lp}.mlp.down_proj"))?,
                post_feedforward_layernorm: read_rms_vec(shards, &format!("{lp}.post_feedforward_layernorm.weight"), h)?,
            };
            validate_layer_dims(i, vision_cfg, &layer)?;
            layers.push(layer);
        }

        let std_bias_name = format!("{prefix}vision_tower.std_bias");
        let std_scale_name = format!("{prefix}vision_tower.std_scale");
        let (std_bias, std_scale) =
            if shards.contains(&std_bias_name) && shards.contains(&std_scale_name) {
                (
                    Some(read_rms_vec(shards, &std_bias_name, h)?),
                    Some(read_rms_vec(shards, &std_scale_name, h)?),
                )
            } else {
                (None, None)
            };

        let embedding_projection = ClippableLinear::load_required(shards, &format!("{prefix}embed_vision.embedding_projection"))?;
        if embedding_projection.in_dim != h {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 embedding_projection in_dim {} != vision hidden_size {h}",
                embedding_projection.in_dim
            )));
        }

        Ok(Self {
            config: vision_cfg.clone(),
            llm_hidden_size: embedding_projection.out_dim,
            input_proj,
            position_embedding_table,
            layers,
            std_bias,
            std_scale,
            embedding_projection,
        })
    }

    /// Constructs a deterministic synthetic Gemma-4 vision encoder for unit and integration tests.
    pub fn from_synthetic(vision_cfg: VisionConfig, llm_hidden_size: usize) -> Result<Self, InferError> {
        vision_cfg.validate()?;
        if llm_hidden_size == 0 {
            return Err(InferError::InvalidRequest("llm_hidden_size must be non-zero".to_owned()));
        }
        let h = vision_cfg.hidden_size;
        let inter = vision_cfg.intermediate_size;
        let q_dim = vision_cfg.num_attention_heads * vision_cfg.head_dim;
        let patch_dim = vision_cfg.patch_size * vision_cfg.patch_size * 3;
        let input_proj = ClippableLinear::synthetic(h, patch_dim, false, 0.03, (None, None), (None, None))?;

        let max_side = 64usize;
        let pos_data: Vec<f32> = (0..2 * max_side * h).map(|i| ((i % 13) as f32 - 6.0) * 0.005).collect();
        let position_embedding_table = PositionEmbeddingTable::Factorized2d { max_side, data: pos_data };

        let clamp = if vision_cfg.use_clipped_linears { (Some(-16.0), Some(16.0)) } else { (None, None) };
        let mut layers = Vec::with_capacity(vision_cfg.num_hidden_layers);
        for l in 0..vision_cfg.num_hidden_layers {
            let s = 0.02 + (l as f32) * 0.005;
            layers.push(Gemma4VisionLayer {
                input_layernorm: vec![1.0; h],
                q_proj: ClippableLinear::synthetic(q_dim, h, false, s, clamp, clamp)?,
                k_proj: ClippableLinear::synthetic(q_dim, h, false, s * 1.1, clamp, clamp)?,
                v_proj: ClippableLinear::synthetic(q_dim, h, false, s * 0.9, clamp, clamp)?,
                o_proj: ClippableLinear::synthetic(h, q_dim, false, s * 0.8, clamp, clamp)?,
                q_norm: vec![1.0; vision_cfg.head_dim],
                k_norm: vec![1.0; vision_cfg.head_dim],
                post_attention_layernorm: vec![1.0; h],
                pre_feedforward_layernorm: vec![1.0; h],
                gate_proj: ClippableLinear::synthetic(inter, h, false, s, clamp, clamp)?,
                up_proj: ClippableLinear::synthetic(inter, h, false, s * 1.2, clamp, clamp)?,
                down_proj: ClippableLinear::synthetic(h, inter, false, s * 0.7, clamp, clamp)?,
                post_feedforward_layernorm: vec![1.0; h],
            });
        }
        let embedding_projection = ClippableLinear::synthetic(llm_hidden_size, h, false, 0.04, (None, None), (None, None))?;
        Ok(Self {
            config: vision_cfg,
            llm_hidden_size,
            input_proj,
            position_embedding_table,
            layers,
            std_bias: None,
            std_scale: None,
            embedding_projection,
        })
    }

    fn forward_layers(
        &self,
        device: &HalDevice,
        num_patches: usize,
        coords: &[(i32, i32)],
        hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let (h, q_heads, head_dim) = (self.config.hidden_size, self.config.num_attention_heads, self.config.head_dim);
        let (q_dim, eps, inter) = (q_heads * head_dim, self.config.rms_norm_eps, self.config.intermediate_size);

        let max_kv_dim = self
            .layers
            .iter()
            .map(|l| l.k_proj.out_dim)
            .max()
            .unwrap_or(0);
        let mut norm_x = vec![0.0_f32; num_patches * h];
        let mut q = vec![0.0_f32; num_patches * q_dim];
        let mut q_normed = vec![0.0_f32; num_patches * q_dim];
        let mut k_buf = vec![0.0_f32; num_patches * max_kv_dim];
        let mut k_normed_buf = vec![0.0_f32; num_patches * max_kv_dim];
        let mut v_buf = vec![0.0_f32; num_patches * max_kv_dim];
        let mut attn_ctx = vec![0.0_f32; num_patches * q_dim];
        let mut attn_out = vec![0.0_f32; num_patches * h];
        let mut post_buf = vec![0.0_f32; num_patches * h];
        let mut gate = vec![0.0_f32; num_patches * inter];
        let mut up = vec![0.0_f32; num_patches * inter];
        let mut ffn_mid = vec![0.0_f32; num_patches * inter];
        let mut down = vec![0.0_f32; num_patches * h];

        for layer in &self.layers {
            let kv_dim = layer.k_proj.out_dim;
            let kv_heads = kv_dim / head_dim;
            let k = &mut k_buf[..num_patches * kv_dim];
            let k_normed = &mut k_normed_buf[..num_patches * kv_dim];
            let v = &mut v_buf[..num_patches * kv_dim];

            rmsnorm_weighted_batch(device, num_patches, h, hidden, &layer.input_layernorm, eps, &mut norm_x)?;
            layer.q_proj.forward_batch(device, num_patches, &norm_x, &mut q)?;
            layer.k_proj.forward_batch(device, num_patches, &norm_x, k)?;
            layer.v_proj.forward_batch(device, num_patches, &norm_x, v)?;

            rmsnorm_weighted_batch(device, num_patches * q_heads, head_dim, &q, &layer.q_norm, eps, &mut q_normed)?;
            rmsnorm_weighted_batch(device, num_patches * kv_heads, head_dim, k, &layer.k_norm, eps, k_normed)?;
            rmsnorm_weightless_inplace(num_patches * kv_heads, head_dim, v, eps)?;

            apply_rope_2d_f32(q_heads, head_dim, coords, self.config.rope_theta, Rope2dStyle::SplitHalves, &mut q_normed)?;
            apply_rope_2d_f32(kv_heads, head_dim, coords, self.config.rope_theta, Rope2dStyle::SplitHalves, k_normed)?;

            bidirectional_mha_f32(
                device,
                AttentionShape { seq_len: num_patches, q_heads, kv_heads, head_dim, scale: 1.0 },
                &q_normed,
                k_normed,
                v,
                &mut attn_ctx,
            )?;
            layer.o_proj.forward_batch(device, num_patches, &attn_ctx, &mut attn_out)?;
            rmsnorm_weighted_batch(device, num_patches, h, &attn_out, &layer.post_attention_layernorm, eps, &mut post_buf)?;
            add_residual_inplace(hidden, &post_buf)?;

            rmsnorm_weighted_batch(device, num_patches, h, hidden, &layer.pre_feedforward_layernorm, eps, &mut norm_x)?;
            layer.gate_proj.forward_batch(device, num_patches, &norm_x, &mut gate)?;
            layer.up_proj.forward_batch(device, num_patches, &norm_x, &mut up)?;
            geglu_f32(&gate, &up, &mut ffn_mid)?;
            layer.down_proj.forward_batch(device, num_patches, &ffn_mid, &mut down)?;
            rmsnorm_weighted_batch(device, num_patches, h, &down, &layer.post_feedforward_layernorm, eps, &mut post_buf)?;
            add_residual_inplace(hidden, &post_buf)?;
        }
        Ok(())
    }
}

impl MultimodalEncoder for Gemma4VisionEncoder {
    fn supported_kinds(&self) -> &[MediaKind] {
        &SUPPORTED_IMAGE_KINDS
    }

    fn output_hidden_size(&self) -> usize {
        self.llm_hidden_size
    }

    fn vision_config(&self) -> Option<&VisionConfig> {
        Some(&self.config)
    }

    fn encode_media(&self, device: &HalDevice, attachment: &MediaAttachment) -> Result<EncodedMediaSpan, InferError> {
        if !self.supports_kind(attachment.kind) {
            return Err(InferError::InvalidRequest(format!(
                "Gemma4VisionEncoder does not support '{}' modality",
                attachment.kind.as_str()
            )));
        }
        let (orig_w, orig_h, rgb8) = attachment.decode_rgb8()?;
        let (patch_size, pool_k) = (self.config.patch_size, self.config.pooling_kernel_size);
        let (width, height, aligned_rgb) = resize_and_align_rgb8(
            orig_w,
            orig_h,
            &rgb8,
            patch_size * pool_k,
            self.config.max_image_side,
        )?;
        // HuggingFace `Gemma4ImageProcessor` sets `do_normalize = false` (rescaling pixels to
        // [0, 1]) and delegates the `[0, 1] -> [-1, 1]` affine scaling `2 * (x - 0.5)` to
        // `Gemma4VisionPatchEmbedder.forward`. When `do_normalize` is false (as in HF
        // `processor_config.json`), still apply `2 * (x - 0.5)` so patch inputs match training.
        let norm_pixels = if self.config.do_normalize {
            preprocess_rgb8_pixels(
                &aligned_rgb,
                true,
                self.config.image_mean,
                self.config.image_std,
            )
        } else {
            preprocess_rgb8_pixels(&aligned_rgb, true, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        };

        let (grid_h, grid_w) = (height / patch_size, width / patch_size);
        let (patches, coords) = extract_row_major_patches(width, grid_h, grid_w, patch_size, &norm_pixels);
        let (num_patches, h) = (grid_h * grid_w, self.config.hidden_size);

        let mut hidden = vec![0.0_f32; num_patches * h];
        self.input_proj.forward_batch(device, num_patches, &patches, &mut hidden)?;
        self.position_embedding_table.add_to_hidden(&coords, h, &mut hidden)?;
        self.forward_layers(device, num_patches, &coords, &mut hidden)?;

        let mut pooled = spatial_mean_pool(&hidden, grid_h, grid_w, h, pool_k);
        let num_pooled = (grid_h / pool_k) * (grid_w / pool_k);
        // Gemma-4 order: VisionPooler multiplies by sqrt(hidden_size), optional FP32 feature
        // standardization `(x - std_bias) * std_scale` (26B/31B checkpoints), then MultimodalEmbedder
        // applies weightless `soft_embedding_norm` (RMSNorm) immediately before `embedding_projection`.
        let hidden_scale = (h as f32).sqrt();
        for v in &mut pooled {
            *v *= hidden_scale;
        }
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            for tok in pooled.chunks_exact_mut(h) {
                for d in 0..h {
                    tok[d] = (tok[d] - bias[d]) * scale[d];
                }
            }
        }
        rmsnorm_weightless_inplace(num_pooled, h, &mut pooled, self.config.rms_norm_eps)?;

        let mut projected = vec![0.0_f32; num_pooled * self.llm_hidden_size];
        self.embedding_projection.forward_batch(device, num_pooled, &pooled, &mut projected)?;

        let span = EncodedMediaSpan {
            kind: MediaKind::Image,
            num_tokens: num_pooled,
            hidden_size: self.llm_hidden_size,
            embeddings: projected,
            sha256: attachment.sha256,
            grid_thw: Some([1, grid_h, grid_w]),
            spatial_merge_size: pool_k,
        };
        span.validate()?;
        Ok(span)
    }
}

fn load_gemma4_patch_input_proj(
    shards: &SafeTensorsStore,
    prefix: &str,
    h: usize,
    patch_size: usize,
) -> Result<ClippableLinear, InferError> {
    let expected_patch_dim = patch_size * patch_size * 3;
    let linear_w = format!("{prefix}.linear.weight");
    let w_name = if shards.contains(&linear_w) {
        linear_w
    } else {
        format!("{prefix}.weight")
    };
    let (shape, raw_w) = shards.read_f32(&w_name)?;
    match shape.as_slice() {
        [out_dim, in_dim] if *out_dim == h && *in_dim == expected_patch_dim => {
            ClippableLinear::load_required(shards, prefix)
        }
        [out_dim, 3, ph, pw]
            if *out_dim == h && *ph == patch_size && *pw == patch_size =>
        {
            // Permute GGUF Conv2d `[out, 3, ph, pw]` -> HWC `[out, ph, pw, 3]`.
            let mut permuted = vec![0.0_f32; h * expected_patch_dim];
            for o in 0..h {
                for dy in 0..patch_size {
                    for dx in 0..patch_size {
                        for c in 0..3 {
                            let src = ((o * 3 + c) * patch_size + dy) * patch_size + dx;
                            let dst = ((o * patch_size + dy) * patch_size + dx) * 3 + c;
                            permuted[dst] = raw_w[src];
                        }
                    }
                }
            }
            ClippableLinear::from_parts(h, expected_patch_dim, permuted, None, (None, None), (None, None))
        }
        _ => Err(InferError::InvalidArtifact(format!(
            "Gemma-4 input_proj '{w_name}' shape {shape:?} != expected [{h}, {expected_patch_dim}] or [{h}, 3, {patch_size}, {patch_size}]"
        ))),
    }
}

fn extract_row_major_patches(
    width: usize,
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
    pixels: &[f32],
) -> (Vec<f32>, Vec<(i32, i32)>) {
    let mut patches = Vec::with_capacity(grid_h * grid_w * patch_size * patch_size * 3);
    let mut coords = Vec::with_capacity(grid_h * grid_w);
    for py in 0..grid_h {
        for px in 0..grid_w {
            coords.push((px as i32, py as i32));
            let (y0, x0) = (py * patch_size, px * patch_size);
            for dy in 0..patch_size {
                let row_start = ((y0 + dy) * width + x0) * 3;
                patches.extend_from_slice(&pixels[row_start..row_start + patch_size * 3]);
            }
        }
    }
    (patches, coords)
}

fn spatial_mean_pool(hidden: &[f32], grid_h: usize, grid_w: usize, h: usize, k: usize) -> Vec<f32> {
    let (pool_h, pool_w) = (grid_h / k, grid_w / k);
    let inv_area = 1.0 / ((k * k) as f32);
    let mut out = vec![0.0_f32; pool_h * pool_w * h];
    for hb in 0..pool_h {
        for wb in 0..pool_w {
            let dst = &mut out[(hb * pool_w + wb) * h..(hb * pool_w + wb + 1) * h];
            for mh in 0..k {
                for mw in 0..k {
                    let p_idx = (hb * k + mh) * grid_w + (wb * k + mw);
                    for (d_slot, &src) in dst.iter_mut().zip(hidden[p_idx * h..(p_idx + 1) * h].iter()) {
                        *d_slot += src;
                    }
                }
            }
            for v in dst.iter_mut() {
                *v *= inv_area;
            }
        }
    }
    out
}

fn read_rms_vec(shards: &SafeTensorsStore, name: &str, expected_dim: usize) -> Result<Vec<f32>, InferError> {
    let (_, w) = shards.read_f32(name)?;
    if w.len() != expected_dim {
        return Err(InferError::InvalidArtifact(format!(
            "Gemma-4 norm '{name}' len {} != expected {expected_dim}",
            w.len()
        )));
    }
    Ok(w)
}

fn validate_layer_dims(layer_idx: usize, cfg: &VisionConfig, l: &Gemma4VisionLayer) -> Result<(), InferError> {
    let (h, q_dim, inter) = (cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, cfg.intermediate_size);
    let bad = l.q_proj.in_dim != h
        || l.q_proj.out_dim != q_dim
        || l.k_proj.in_dim != h
        || l.v_proj.in_dim != h
        || l.k_proj.out_dim != l.v_proj.out_dim
        || !l.k_proj.out_dim.is_multiple_of(cfg.head_dim)
        || l.o_proj.in_dim != q_dim
        || l.o_proj.out_dim != h
        || l.gate_proj.in_dim != h
        || l.gate_proj.out_dim != inter
        || l.up_proj.in_dim != h
        || l.up_proj.out_dim != inter
        || l.down_proj.in_dim != inter
        || l.down_proj.out_dim != h;
    if bad {
        return Err(InferError::InvalidArtifact(format!(
            "Gemma-4 vision layer {layer_idx} projection dimensions mismatch VisionConfig"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use base64::Engine as _;
    use image::{ImageFormat, Rgb, RgbImage};
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::Gemma4VisionEncoder;
    use crate::placement::config::VisionConfig;
    use crate::runtime::vision::{MediaAttachment, MediaKind, MultimodalEncoder};
    use crate::runtime::vision_encoder::MultimodalRegistry;

    #[test]
    fn synthetic_gemma4_vision_encoder_runs_end_to_end_via_registry() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut cfg = VisionConfig::gemma4_default();
        cfg.hidden_size = 16;
        cfg.intermediate_size = 32;
        cfg.num_hidden_layers = 1;
        cfg.num_attention_heads = 2;
        cfg.head_dim = 8;

        let encoder = std::sync::Arc::new(Gemma4VisionEncoder::from_synthetic(cfg, 24)?);
        let mut registry = MultimodalRegistry::empty();
        registry.register(encoder);
        assert!(registry.has_kind(MediaKind::Image));
        assert!(!registry.has_kind(MediaKind::Audio));

        let mut img = RgbImage::from_pixel(64, 48, Rgb([120, 45, 210]));
        img.put_pixel(10, 10, Rgb([250, 250, 250]));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
        let att = MediaAttachment::from_base64(MediaKind::Image, "image/png", base64::engine::general_purpose::STANDARD.encode(&png));

        let span = registry.encode_media(&dev, &att)?;
        assert_eq!((span.kind, span.hidden_size, span.spatial_merge_size, span.num_tokens), (MediaKind::Image, 24, 3, 1));
        assert_eq!(span.grid_thw, Some([1, 3, 3]));
        assert_eq!(span.embeddings.len(), 24);
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
        assert!(span.embeddings.iter().any(|&v| v.abs() > 1e-6));
        Ok(())
    }

    #[test]
    fn gemma4_vision_applies_std_bias_and_std_scale_before_pre_projection_norm()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut cfg = VisionConfig::gemma4_default();
        cfg.hidden_size = 16;
        cfg.intermediate_size = 32;
        cfg.num_hidden_layers = 1;
        cfg.num_attention_heads = 2;
        cfg.head_dim = 8;

        let base = Gemma4VisionEncoder::from_synthetic(cfg, 24)?;
        let mut standardized = base.clone();
        standardized.std_bias = Some(
            (0..16)
                .map(|i| if i % 2 == 0 { 50_000.0 } else { -35_000.0 })
                .collect(),
        );
        standardized.std_scale = Some((0..16).map(|i| 0.001 + (i as f32) * 0.0005).collect());

        let img = RgbImage::from_pixel(96, 96, Rgb([220, 20, 20]));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
        let att = MediaAttachment::from_base64(
            MediaKind::Image,
            "image/png",
            base64::engine::general_purpose::STANDARD.encode(&png),
        );

        let base_span = base.encode_media(&dev, &att)?;
        let std_span = standardized.encode_media(&dev, &att)?;
        assert_eq!(base_span.num_tokens, 4);
        assert_eq!(std_span.num_tokens, 4);
        assert!(std_span.embeddings.iter().all(|v| v.is_finite()));
        let max_diff = base_span
            .embeddings
            .iter()
            .zip(std_span.embeddings.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "expected std_bias/std_scale to alter projected vision embeddings, got max_diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn gemma4_vision_patch_embedder_maps_unnormalized_pixels_to_neg1_pos1()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut cfg_norm = VisionConfig::gemma4_default();
        cfg_norm.hidden_size = 16;
        cfg_norm.intermediate_size = 32;
        cfg_norm.num_hidden_layers = 1;
        cfg_norm.num_attention_heads = 2;
        cfg_norm.head_dim = 8;

        let mut cfg_hf_proc = cfg_norm.clone();
        cfg_hf_proc.do_normalize = false;
        cfg_hf_proc.image_mean = [0.0, 0.0, 0.0];
        cfg_hf_proc.image_std = [1.0, 1.0, 1.0];

        let enc_norm = Gemma4VisionEncoder::from_synthetic(cfg_norm, 24)?;
        let enc_hf_proc = Gemma4VisionEncoder::from_synthetic(cfg_hf_proc, 24)?;

        let img = RgbImage::from_pixel(96, 96, Rgb([220, 20, 20]));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
        let att = MediaAttachment::from_base64(
            MediaKind::Image,
            "image/png",
            base64::engine::general_purpose::STANDARD.encode(&png),
        );

        let a = enc_norm.encode_media(&dev, &att)?;
        let b = enc_hf_proc.encode_media(&dev, &att)?;
        let max_diff = a
            .embeddings
            .iter()
            .zip(b.embeddings.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "Gemma4VisionEncoder must map [0,1] -> [-1,1] when processor_config sets do_normalize=false (max_diff={max_diff})"
        );
        Ok(())
    }
}
