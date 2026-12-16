//! Qwen-VL Vision Encoder (`QwenVlVisionEncoder`) for Qwen2-VL / Qwen2.5-VL / Qwen3-VL
//! implementing [`MultimodalEncoder`].

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::placement::config::{ModelArchConfig, VisionConfig};
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::vision::{
    EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder, MultimodalPosSegment,
    PositionIds3D, VisionPatchConfig, VisionPatchGrid,
};

use super::{
    AttentionShape, ClippableLinear, Rope2dStyle, VisionNorm, add_residual_inplace,
    apply_rope_2d_f32, bidirectional_mha_f32, gelu_tanh_f32, pattern_weights,
    preprocess_rgb8_pixels, resize_and_align_rgb8,
};

const SUPPORTED_IMAGE_KINDS: [MediaKind; 1] = [MediaKind::Image];

#[derive(Debug, Clone)]
enum QwenMlp {
    SwiGlu { gate_proj: ClippableLinear, up_proj: ClippableLinear, down_proj: ClippableLinear },
    Gelu2Layer { fc1: ClippableLinear, fc2: ClippableLinear },
}

impl QwenMlp {
    fn load(shards: &SafeTensorsStore, bp: &str, h: usize) -> Result<Self, InferError> {
        let gate_key = format!("{bp}.mlp.gate_proj");
        if shards.contains(&format!("{gate_key}.weight")) || shards.contains(&format!("{gate_key}.linear.weight")) {
            let gate_proj = ClippableLinear::load_required(shards, &gate_key)?;
            let up_proj = ClippableLinear::load_required(shards, &format!("{bp}.mlp.up_proj"))?;
            let down_proj = ClippableLinear::load_required(shards, &format!("{bp}.mlp.down_proj"))?;
            if gate_proj.in_dim != h || up_proj.in_dim != h || gate_proj.out_dim != up_proj.out_dim
                || down_proj.in_dim != gate_proj.out_dim || down_proj.out_dim != h
            {
                return Err(InferError::InvalidArtifact(format!("Qwen-VL SwiGLU MLP mismatch at '{bp}'")));
            }
            return Ok(Self::SwiGlu { gate_proj, up_proj, down_proj });
        }

        let (fc1_p, fc2_p) = if shards.contains(&format!("{bp}.mlp.linear_fc1.weight")) {
            (format!("{bp}.mlp.linear_fc1"), format!("{bp}.mlp.linear_fc2"))
        } else {
            (format!("{bp}.mlp.fc1"), format!("{bp}.mlp.fc2"))
        };
        let fc1 = ClippableLinear::load_required(shards, &fc1_p)?;
        let fc2 = ClippableLinear::load_required(shards, &fc2_p)?;
        if fc1.in_dim != h || fc2.in_dim != fc1.out_dim || fc2.out_dim != h {
            return Err(InferError::InvalidArtifact(format!("Qwen-VL 2-layer MLP mismatch at '{bp}'")));
        }
        Ok(Self::Gelu2Layer { fc1, fc2 })
    }

    fn forward_batch(&self, device: &HalDevice, seq_len: usize, x: &[f32], out: &mut [f32]) -> Result<(), InferError> {
        match self {
            Self::SwiGlu { gate_proj, up_proj, down_proj } => {
                let inter = gate_proj.out_dim;
                let (mut gate, mut up, mut mid) = (vec![0.0_f32; seq_len * inter], vec![0.0_f32; seq_len * inter], vec![0.0_f32; seq_len * inter]);
                gate_proj.forward_batch(device, seq_len, x, &mut gate)?;
                up_proj.forward_batch(device, seq_len, x, &mut up)?;
                device.silu_mul_f32(&gate, &up, &mut mid)?;
                down_proj.forward_batch(device, seq_len, &mid, out)?;
            }
            Self::Gelu2Layer { fc1, fc2 } => {
                let inter = fc1.out_dim;
                let (mut raw, mut act) = (vec![0.0_f32; seq_len * inter], vec![0.0_f32; seq_len * inter]);
                fc1.forward_batch(device, seq_len, x, &mut raw)?;
                gelu_tanh_f32(&raw, &mut act)?;
                fc2.forward_batch(device, seq_len, &act, out)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct QwenVisionLayer {
    norm1: VisionNorm,
    qkv: ClippableLinear,
    proj: ClippableLinear,
    norm2: VisionNorm,
    mlp: QwenMlp,
}

/// Pure Rust Qwen2-VL / Qwen2.5-VL / Qwen3-VL Vision Encoder (`visual` + `merger`).
#[derive(Debug, Clone)]
pub struct QwenVlVisionEncoder {
    config: VisionConfig,
    patch_config: VisionPatchConfig,
    llm_hidden_size: usize,
    patch_proj_weight: Vec<f32>,
    patch_proj_bias: Option<Vec<f32>>,
    pos_embed: Option<(usize, Vec<f32>)>,
    layers: Vec<QwenVisionLayer>,
    merger_norm: VisionNorm,
    merger_post_shuffle: bool,
    merger_fc1: ClippableLinear,
    merger_fc2: ClippableLinear,
}

impl QwenVlVisionEncoder {
    /// Loads a Qwen-VL vision encoder from `visual.*` or `model.visual.*` safetensors tensors.
    pub fn from_safetensors(
        _arch: &ModelArchConfig,
        vision_cfg: &VisionConfig,
        shards: &SafeTensorsStore,
    ) -> Result<Self, InferError> {
        vision_cfg.validate()?;
        let patch_config = VisionPatchConfig::from_vision_config(vision_cfg)?;
        let (h, q_dim) = (vision_cfg.hidden_size, vision_cfg.num_attention_heads * vision_cfg.head_dim);
        let prefix = if shards.contains("model.visual.patch_embed.proj.weight") { "model.visual." } else { "visual." };
        let (patch_proj_weight, patch_proj_bias) = load_patch_embed_proj(shards, prefix, h, &patch_config)?;
        let pos_embed_key = format!("{prefix}pos_embed.weight");
        let pos_embed = if shards.contains(&pos_embed_key) {
            let (pe_shape, pe_w) = shards.read_f32(&pos_embed_key)?;
            if pe_shape.len() != 2 || pe_shape[1] != h || pe_shape[0] == 0 {
                return Err(InferError::InvalidArtifact(format!(
                    "Qwen-VL '{pos_embed_key}' shape {pe_shape:?} mismatch hidden_size={h}"
                )));
            }
            let base_side = (pe_shape[0] as f64).sqrt().round() as usize;
            if base_side * base_side != pe_shape[0] {
                return Err(InferError::InvalidArtifact(format!(
                    "Qwen-VL '{pos_embed_key}' num_positions {} is not a perfect square",
                    pe_shape[0]
                )));
            }
            Some((base_side, pe_w))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(vision_cfg.num_hidden_layers);
        for i in 0..vision_cfg.num_hidden_layers {
            let bp = format!("{prefix}blocks.{i}");
            let norm1 = VisionNorm::load_auto(shards, &format!("{bp}.norm1"))?;
            let qkv = ClippableLinear::load_required(shards, &format!("{bp}.attn.qkv"))?;
            let proj = ClippableLinear::load_required(shards, &format!("{bp}.attn.proj"))?;
            let norm2 = VisionNorm::load_auto(shards, &format!("{bp}.norm2"))?;
            let mlp = QwenMlp::load(shards, &bp, h)?;
            if norm1.dim() != Some(h) || norm2.dim() != Some(h) || qkv.in_dim != h || qkv.out_dim != 3 * q_dim || proj.in_dim != q_dim || proj.out_dim != h {
                return Err(InferError::InvalidArtifact(format!("Qwen-VL vision block {i} dimensions mismatch VisionConfig")));
            }
            layers.push(QwenVisionLayer { norm1, qkv, proj, norm2, mlp });
        }

        let merge = patch_config.spatial_merge_size;
        let merged_dim = h * merge * merge;
        let merger_norm_prefix = if shards.contains(&format!("{prefix}merger.ln_q.weight")) {
            format!("{prefix}merger.ln_q")
        } else {
            format!("{prefix}merger.norm")
        };
        let merger_norm = VisionNorm::load_auto(shards, &merger_norm_prefix)?;
        let merger_post_shuffle = match merger_norm.dim() {
            Some(d) if d == h => false,
            Some(d) if d == merged_dim => true,
            other => {
                return Err(InferError::InvalidArtifact(format!(
                    "Qwen-VL merger norm '{merger_norm_prefix}' dim {other:?} != {h} or {merged_dim}"
                )));
            }
        };

        let (m1_p, m2_p) = if shards.contains(&format!("{prefix}merger.mlp.0.weight")) {
            (format!("{prefix}merger.mlp.0"), format!("{prefix}merger.mlp.2"))
        } else {
            (format!("{prefix}merger.linear_fc1"), format!("{prefix}merger.linear_fc2"))
        };
        let merger_fc1 = ClippableLinear::load_required(shards, &m1_p)?;
        let merger_fc2 = ClippableLinear::load_required(shards, &m2_p)?;
        if merger_fc1.in_dim != merged_dim || merger_fc2.in_dim != merger_fc1.out_dim {
            return Err(InferError::InvalidArtifact(format!(
                "Qwen-VL merger MLP shape mismatch: fc1=[{}, {}], fc2=[{}, {}], merged_dim={merged_dim}",
                merger_fc1.out_dim, merger_fc1.in_dim, merger_fc2.out_dim, merger_fc2.in_dim
            )));
        }

        Ok(Self {
            config: vision_cfg.clone(),
            patch_config,
            llm_hidden_size: merger_fc2.out_dim,
            patch_proj_weight,
            patch_proj_bias,
            pos_embed,
            layers,
            merger_norm,
            merger_post_shuffle,
            merger_fc1,
            merger_fc2,
        })
    }

    /// Constructs a deterministic synthetic Qwen-VL vision encoder for unit and integration tests.
    pub fn from_synthetic(vision_cfg: VisionConfig, llm_hidden_size: usize) -> Result<Self, InferError> {
        vision_cfg.validate()?;
        if llm_hidden_size == 0 {
            return Err(InferError::InvalidRequest("llm_hidden_size must be non-zero".to_owned()));
        }
        let patch_config = VisionPatchConfig::from_vision_config(&vision_cfg)?;
        let (h, inter, q_dim) = (vision_cfg.hidden_size, vision_cfg.intermediate_size, vision_cfg.num_attention_heads * vision_cfg.head_dim);
        let merged_dim = h * patch_config.spatial_merge_size * patch_config.spatial_merge_size;
        let patch_proj_weight = pattern_weights(h, patch_config.patch_dim(), 0.03);

        let mut layers = Vec::with_capacity(vision_cfg.num_hidden_layers);
        for l in 0..vision_cfg.num_hidden_layers {
            let s = 0.02 + (l as f32) * 0.005;
            layers.push(QwenVisionLayer {
                norm1: VisionNorm::Rms { weight: vec![1.0; h] },
                qkv: ClippableLinear::synthetic(3 * q_dim, h, true, s, (None, None), (None, None))?,
                proj: ClippableLinear::synthetic(h, q_dim, true, s * 0.8, (None, None), (None, None))?,
                norm2: VisionNorm::Rms { weight: vec![1.0; h] },
                mlp: QwenMlp::SwiGlu {
                    gate_proj: ClippableLinear::synthetic(inter, h, false, s, (None, None), (None, None))?,
                    up_proj: ClippableLinear::synthetic(inter, h, false, s * 1.1, (None, None), (None, None))?,
                    down_proj: ClippableLinear::synthetic(h, inter, false, s * 0.7, (None, None), (None, None))?,
                },
            });
        }

        let merger_norm = VisionNorm::Rms { weight: vec![1.0; h] };
        let merger_fc1 = ClippableLinear::synthetic(merged_dim, merged_dim, true, 0.02, (None, None), (None, None))?;
        let merger_fc2 = ClippableLinear::synthetic(llm_hidden_size, merged_dim, true, 0.03, (None, None), (None, None))?;
        Ok(Self {
            config: vision_cfg,
            patch_config,
            llm_hidden_size,
            patch_proj_weight,
            patch_proj_bias: None,
            pos_embed: None,
            layers,
            merger_norm,
            merger_post_shuffle: false,
            merger_fc1,
            merger_fc2,
        })
    }
}

impl MultimodalEncoder for QwenVlVisionEncoder {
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
                "QwenVlVisionEncoder does not support '{}' modality",
                attachment.kind.as_str()
            )));
        }
        let (orig_w, orig_h, rgb8) = attachment.decode_rgb8()?;
        let align = self.patch_config.patch_size * self.patch_config.spatial_merge_size;
        let (width, height, aligned_rgb) = resize_and_align_rgb8(
            orig_w,
            orig_h,
            &rgb8,
            align,
            self.config.max_image_side,
        )?;
        let norm_pixels = preprocess_rgb8_pixels(
            &aligned_rgb,
            self.config.do_normalize,
            self.config.image_mean,
            self.config.image_std,
        );

        let grid = VisionPatchGrid::extract_from_frames(&self.patch_config, width, height, &[norm_pixels.as_slice()])?;
        let (h, num_patches) = (self.config.hidden_size, grid.num_patches);
        let mut hidden = grid.project_patches(device, &self.patch_proj_weight, self.patch_proj_bias.as_deref(), h)?;

        let patch_pos = build_spatial_merge_patch_positions(&grid)?;
        let coords: Vec<(i32, i32)> = patch_pos.axis_height().iter().copied().zip(patch_pos.axis_width().iter().copied()).collect();
        if let Some((base_side, pos_table)) = &self.pos_embed {
            add_bilinear_pos_embed(&mut hidden, &coords, grid.grid_h, grid.grid_w, *base_side, h, pos_table);
        }

        let (num_heads, head_dim) = (self.config.num_attention_heads, self.config.head_dim);
        let (q_dim, eps, scale) = (num_heads * head_dim, self.config.rms_norm_eps, 1.0 / (head_dim as f32).sqrt());
        let window_patches = self
            .config
            .window_size
            .filter(|&ws| ws > 0)
            .map(|ws| (ws / self.patch_config.patch_size.max(1)).max(1));

        let mut norm_buf = vec![0.0_f32; num_patches * h];
        let mut qkv_buf = vec![0.0_f32; num_patches * 3 * q_dim];
        let (mut q, mut k, mut v) = (vec![0.0_f32; num_patches * q_dim], vec![0.0_f32; num_patches * q_dim], vec![0.0_f32; num_patches * q_dim]);
        let mut attn_ctx = vec![0.0_f32; num_patches * q_dim];
        let mut proj_out = vec![0.0_f32; num_patches * h];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            layer.norm1.forward_batch(device, num_patches, h, &hidden, eps, &mut norm_buf)?;
            layer.qkv.forward_batch(device, num_patches, &norm_buf, &mut qkv_buf)?;
            split_qkv_rows(&qkv_buf, num_patches, q_dim, &mut q, &mut k, &mut v);

            apply_rope_2d_f32(num_heads, head_dim, &coords, self.config.rope_theta, Rope2dStyle::ConcatAxes, &mut q)?;
            apply_rope_2d_f32(num_heads, head_dim, &coords, self.config.rope_theta, Rope2dStyle::ConcatAxes, &mut k)?;

            let is_full_attn = self.config.fullatt_block_indexes.is_empty()
                || self.config.fullatt_block_indexes.contains(&layer_idx);
            if let Some(win_p) = window_patches
                && !is_full_attn
                && (grid.grid_h > win_p || grid.grid_w > win_p)
            {
                windowed_mha_f32(
                    device,
                    AttentionShape { seq_len: num_patches, q_heads: num_heads, kv_heads: num_heads, head_dim, scale },
                    &coords,
                    win_p,
                    WindowQkv { q: &q, k: &k, v: &v, out: &mut attn_ctx },
                )?;
            } else {
                bidirectional_mha_f32(
                    device,
                    AttentionShape { seq_len: num_patches, q_heads: num_heads, kv_heads: num_heads, head_dim, scale },
                    &q,
                    &k,
                    &v,
                    &mut attn_ctx,
                )?;
            }
            layer.proj.forward_batch(device, num_patches, &attn_ctx, &mut proj_out)?;
            add_residual_inplace(&mut hidden, &proj_out)?;

            layer.norm2.forward_batch(device, num_patches, h, &hidden, eps, &mut norm_buf)?;
            layer.mlp.forward_batch(device, num_patches, &norm_buf, &mut proj_out)?;
            add_residual_inplace(&mut hidden, &proj_out)?;
        }

        let num_merged = grid.merged_token_count();
        let merged_pos = PositionIds3D::from_multimodal_segments(&[MultimodalPosSegment::VisionGrid {
            grid_t: grid.grid_t,
            grid_h: grid.grid_h,
            grid_w: grid.grid_w,
            spatial_merge_size: grid.spatial_merge_size,
        }])?;
        if merged_pos.total_tokens() != num_merged {
            return Err(InferError::InvalidRequest("Qwen-VL merged token count mismatch against PositionIds3D".to_owned()));
        }

        let merged_dim = self.merger_fc1.in_dim;
        let mut merged_in = vec![0.0_f32; num_merged * merged_dim];
        if self.merger_post_shuffle {
            self.merger_norm.forward_batch(device, num_merged, merged_dim, &hidden, eps, &mut merged_in)?;
        } else {
            self.merger_norm.forward_batch(device, num_patches, h, &hidden, eps, &mut merged_in)?;
        }

        let fc1_dim = self.merger_fc1.out_dim;
        let (mut fc1_raw, mut fc1_act) = (vec![0.0_f32; num_merged * fc1_dim], vec![0.0_f32; num_merged * fc1_dim]);
        let mut out = vec![0.0_f32; num_merged * self.llm_hidden_size];
        self.merger_fc1.forward_batch(device, num_merged, &merged_in, &mut fc1_raw)?;
        gelu_tanh_f32(&fc1_raw, &mut fc1_act)?;
        self.merger_fc2.forward_batch(device, num_merged, &fc1_act, &mut out)?;

        let span = EncodedMediaSpan {
            kind: MediaKind::Image,
            num_tokens: num_merged,
            hidden_size: self.llm_hidden_size,
            embeddings: out,
            sha256: attachment.sha256,
            grid_thw: Some([grid.grid_t, grid.grid_h, grid.grid_w]),
            spatial_merge_size: grid.spatial_merge_size,
        };
        span.validate()?;
        Ok(span)
    }
}

fn build_spatial_merge_patch_positions(grid: &VisionPatchGrid) -> Result<PositionIds3D, InferError> {
    let merge = grid.spatial_merge_size;
    let (mut t_coords, mut h_coords, mut w_coords) = (
        Vec::with_capacity(grid.num_patches),
        Vec::with_capacity(grid.num_patches),
        Vec::with_capacity(grid.num_patches),
    );
    for t_blk in 0..grid.grid_t {
        for hb in 0..(grid.grid_h / merge) {
            for wb in 0..(grid.grid_w / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let to_i32 = |v: usize| {
                            i32::try_from(v).map_err(|_| InferError::InvalidRequest("vision patch coord exceeds i32".to_owned()))
                        };
                        t_coords.push(to_i32(t_blk)?);
                        h_coords.push(to_i32(hb * merge + mh)?);
                        w_coords.push(to_i32(wb * merge + mw)?);
                    }
                }
            }
        }
    }
    PositionIds3D::from_3d(&t_coords, &h_coords, &w_coords)
}

fn split_qkv_rows(qkv: &[f32], seq_len: usize, q_dim: usize, q: &mut [f32], k: &mut [f32], v: &mut [f32]) {
    let row_stride = 3 * q_dim;
    for t in 0..seq_len {
        let row = &qkv[t * row_stride..(t + 1) * row_stride];
        q[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[..q_dim]);
        k[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[q_dim..2 * q_dim]);
        v[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[2 * q_dim..]);
    }
}

fn add_bilinear_pos_embed(
    hidden: &mut [f32],
    coords: &[(i32, i32)],
    grid_h: usize,
    grid_w: usize,
    base_side: usize,
    dim: usize,
    pos_table: &[f32],
) {
    if base_side == 0 || grid_h == 0 || grid_w == 0 {
        return;
    }
    let scale_y = if grid_h > 1 {
        (base_side.saturating_sub(1) as f32) / ((grid_h - 1) as f32)
    } else {
        0.0
    };
    let scale_x = if grid_w > 1 {
        (base_side.saturating_sub(1) as f32) / ((grid_w - 1) as f32)
    } else {
        0.0
    };
    let max_idx = base_side - 1;
    for (tok_idx, &(cy, cx)) in coords.iter().enumerate() {
        let fy = (cy.max(0) as f32) * scale_y;
        let fx = (cx.max(0) as f32) * scale_x;
        let y0 = (fy.floor() as usize).min(max_idx);
        let x0 = (fx.floor() as usize).min(max_idx);
        let y1 = (y0 + 1).min(max_idx);
        let x1 = (x0 + 1).min(max_idx);
        let wy = (fy - (y0 as f32)).clamp(0.0, 1.0);
        let wx = (fx - (x0 as f32)).clamp(0.0, 1.0);
        let w00 = (1.0 - wy) * (1.0 - wx);
        let w01 = (1.0 - wy) * wx;
        let w10 = wy * (1.0 - wx);
        let w11 = wy * wx;
        let p00 = &pos_table[(y0 * base_side + x0) * dim..(y0 * base_side + x0 + 1) * dim];
        let p01 = &pos_table[(y0 * base_side + x1) * dim..(y0 * base_side + x1 + 1) * dim];
        let p10 = &pos_table[(y1 * base_side + x0) * dim..(y1 * base_side + x0 + 1) * dim];
        let p11 = &pos_table[(y1 * base_side + x1) * dim..(y1 * base_side + x1 + 1) * dim];
        let dst = &mut hidden[tok_idx * dim..(tok_idx + 1) * dim];
        for d in 0..dim {
            dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        }
    }
}

struct WindowQkv<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    out: &'a mut [f32],
}

fn windowed_mha_f32(
    device: &HalDevice,
    shape: AttentionShape,
    coords: &[(i32, i32)],
    win_patches: usize,
    bufs: WindowQkv<'_>,
) -> Result<(), InferError> {
    use std::collections::BTreeMap;

    let q_dim = shape.q_heads * shape.head_dim;
    let wp = win_patches.max(1) as i32;
    let mut groups: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (idx, &(cy, cx)) in coords.iter().enumerate() {
        groups.entry((cy.div_euclid(wp), cx.div_euclid(wp))).or_default().push(idx);
    }

    for indices in groups.values() {
        let w_len = indices.len();
        let mut wq = vec![0.0_f32; w_len * q_dim];
        let mut wk = vec![0.0_f32; w_len * q_dim];
        let mut wv = vec![0.0_f32; w_len * q_dim];
        let mut wout = vec![0.0_f32; w_len * q_dim];
        for (wi, &src_idx) in indices.iter().enumerate() {
            let s = src_idx * q_dim;
            let d = wi * q_dim;
            wq[d..d + q_dim].copy_from_slice(&bufs.q[s..s + q_dim]);
            wk[d..d + q_dim].copy_from_slice(&bufs.k[s..s + q_dim]);
            wv[d..d + q_dim].copy_from_slice(&bufs.v[s..s + q_dim]);
        }
        bidirectional_mha_f32(
            device,
            AttentionShape { seq_len: w_len, ..shape },
            &wq,
            &wk,
            &wv,
            &mut wout,
        )?;
        for (wi, &dst_idx) in indices.iter().enumerate() {
            let s = wi * q_dim;
            let d = dst_idx * q_dim;
            bufs.out[d..d + q_dim].copy_from_slice(&wout[s..s + q_dim]);
        }
    }
    Ok(())
}

fn load_patch_embed_proj(
    shards: &SafeTensorsStore,
    prefix: &str,
    hidden_size: usize,
    patch_cfg: &VisionPatchConfig,
) -> Result<(Vec<f32>, Option<Vec<f32>>), InferError> {
    let (w_name, b_name) = (format!("{prefix}patch_embed.proj.weight"), format!("{prefix}patch_embed.proj.bias"));
    let (shape, raw_w) = shards.read_f32(&w_name)?;
    let patch_dim = patch_cfg.patch_dim();
    let weight = match shape.as_slice() {
        [out_dim, ch, tp, ph, pw]
            if *out_dim == hidden_size
                && *ch == patch_cfg.channels
                && *tp == patch_cfg.temporal_patch_size
                && *ph == patch_cfg.patch_size
                && *pw == patch_cfg.patch_size =>
        {
            // Permute PyTorch Conv3d [out, ch, tp, ph, pw] -> VisionPatchGrid [out, tp, ph, pw, ch].
            let mut permuted = vec![0.0_f32; out_dim * patch_dim];
            for o in 0..*out_dim {
                for dt in 0..*tp {
                    for dy in 0..*ph {
                        for dx in 0..*pw {
                            for c in 0..*ch {
                                let src = ((((o * *ch + c) * *tp + dt) * *ph + dy) * *pw) + dx;
                                let dst = ((((o * *tp + dt) * *ph + dy) * *pw + dx) * *ch) + c;
                                permuted[dst] = raw_w[src];
                            }
                        }
                    }
                }
            }
            permuted
        }
        [out_dim, ch, ph, pw]
            if *out_dim == hidden_size
                && *ch == patch_cfg.channels
                && *ph == patch_cfg.patch_size
                && *pw == patch_cfg.patch_size =>
        {
            // GGUF mmproj splits Conv3d temporal=2 into `v.patch_embd.weight` + `v.patch_embd.weight.1`.
            let frame1 = if patch_cfg.temporal_patch_size == 2
                && shards.contains("v.patch_embd.weight.1")
            {
                let (s1, w1) = shards.read_f32("v.patch_embd.weight.1")?;
                if s1 != shape {
                    return Err(InferError::InvalidArtifact(format!(
                        "Qwen-VL v.patch_embd.weight.1 shape {s1:?} != {shape:?}"
                    )));
                }
                Some(w1)
            } else {
                None
            };
            let tp = patch_cfg.temporal_patch_size;
            let mut permuted = vec![0.0_f32; out_dim * patch_dim];
            for o in 0..*out_dim {
                for dt in 0..tp {
                    let src_frame: &[f32] = if dt == 1 {
                        frame1.as_deref().unwrap_or(raw_w.as_slice())
                    } else {
                        raw_w.as_slice()
                    };
                    for dy in 0..*ph {
                        for dx in 0..*pw {
                            for c in 0..*ch {
                                let src = (((o * *ch + c) * *ph + dy) * *pw) + dx;
                                let dst = ((((o * tp + dt) * *ph + dy) * *pw + dx) * *ch) + c;
                                permuted[dst] = src_frame[src];
                            }
                        }
                    }
                }
            }
            permuted
        }
        [out_dim, in_dim] if *out_dim == hidden_size && *in_dim == patch_dim => raw_w,
        _ => {
            return Err(InferError::InvalidArtifact(format!(
                "Qwen-VL '{w_name}' shape {shape:?} mismatch (expected [{hidden_size}, {}, {}, {}, {}])",
                patch_cfg.channels, patch_cfg.temporal_patch_size, patch_cfg.patch_size, patch_cfg.patch_size
            )));
        }
    };
    let bias = if shards.contains(&b_name) {
        let (_, b) = shards.read_f32(&b_name)?;
        if b.len() != hidden_size {
            return Err(InferError::InvalidArtifact(format!("Qwen-VL '{b_name}' len {} != {hidden_size}", b.len())));
        }
        Some(b)
    } else {
        None
    };
    Ok((weight, bias))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use base64::Engine as _;
    use image::{ImageFormat, Rgb, RgbImage};
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::QwenVlVisionEncoder;
    use crate::placement::config::VisionConfig;
    use crate::runtime::vision::{MediaAttachment, MediaKind, MultimodalEncoder};

    #[test]
    fn synthetic_qwen_vl_vision_encoder_encodes_and_merges_patches() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut cfg = VisionConfig::qwen_vl_default();
        cfg.hidden_size = 16;
        cfg.intermediate_size = 32;
        cfg.num_hidden_layers = 1;
        cfg.num_attention_heads = 2;
        cfg.head_dim = 8;
        let encoder = QwenVlVisionEncoder::from_synthetic(cfg, 24)?;
        assert_eq!(encoder.output_hidden_size(), 24);
        assert!(encoder.supports_kind(MediaKind::Image));

        let img = RgbImage::from_pixel(56, 28, Rgb([60, 180, 90]));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
        let att = MediaAttachment::from_base64(MediaKind::Image, "image/png", base64::engine::general_purpose::STANDARD.encode(&png));

        let span = encoder.encode_media(&dev, &att)?;
        assert_eq!((span.kind, span.hidden_size, span.spatial_merge_size, span.num_tokens), (MediaKind::Image, 24, 2, 2));
        assert_eq!(span.grid_thw, Some([1, 2, 4]));
        assert_eq!(span.embeddings.len(), 48);
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
