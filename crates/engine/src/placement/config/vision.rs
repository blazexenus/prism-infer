use serde::Deserialize;

use super::RawRopeParams;
use crate::error::InferError;

const GEMMA4_VISION_MODEL_TYPE: &str = "gemma4_vision";
const GEMMA4_VISION_HIDDEN_SIZE: usize = 768;
const GEMMA4_VISION_NUM_LAYERS: usize = 16;
const GEMMA4_VISION_NUM_HEADS: usize = 12;
const GEMMA4_VISION_PATCH_SIZE: usize = 16;
const GEMMA4_VISION_POOLING_KERNEL_SIZE: usize = 3;
const GEMMA4_VISION_SPATIAL_MERGE_SIZE: usize = 1;
const GEMMA4_VISION_ROPE_THETA: f32 = 100.0;
const GEMMA4_IMAGE_TOKEN_ID: u32 = 258_880;
const GEMMA4_BOI_TOKEN_ID: u32 = 255_999;
const GEMMA4_EOI_TOKEN_ID: u32 = 258_882;
const GEMMA4_AUDIO_TOKEN_ID: u32 = 258_881;

const QWEN_VL_VISION_HIDDEN_SIZE: usize = 1152;
const QWEN_VL_VISION_NUM_LAYERS: usize = 27;
const QWEN_VL_VISION_NUM_HEADS: usize = 16;
const QWEN_VL_VISION_PATCH_SIZE: usize = 14;
const QWEN_VL_SPATIAL_MERGE_SIZE: usize = 2;
const QWEN_VL_TEMPORAL_PATCH_SIZE: usize = 2;
const DEFAULT_VISION_PATCH_SIZE: usize = 16;
const DEFAULT_VISION_POOLING_KERNEL_SIZE: usize = 1;
const DEFAULT_VISION_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_VISION_RMS_NORM_EPS: f32 = 1e-6;
const DEFAULT_VISION_MAX_IMAGE_SIDE: usize = 288;
const CLIP_IMAGE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const UNIT_HALF_STATS: [f32; 3] = [0.5, 0.5, 0.5];
const ZERO_MEAN_STATS: [f32; 3] = [0.0, 0.0, 0.0];
const UNIT_STD_STATS: [f32; 3] = [1.0, 1.0, 1.0];
const MAX_PIXEL_BUDGET_EDGE_THRESHOLD: usize = 16_384;

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub spatial_merge_size: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub use_clipped_linears: bool,
    pub max_image_side: usize,
    pub do_normalize: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub temporal_patch_size: usize,
    pub mrope_section: Option<[usize; 3]>,
    pub window_size: Option<usize>,
    pub fullatt_block_indexes: Vec<usize>,
}

impl VisionConfig {
    /// Returns the canonical Gemma-4 Vision encoder configuration (`gemma4_vision`).
    #[must_use]
    pub fn gemma4_default() -> Self {
        Self {
            model_type: GEMMA4_VISION_MODEL_TYPE.to_owned(),
            hidden_size: GEMMA4_VISION_HIDDEN_SIZE,
            intermediate_size: GEMMA4_VISION_HIDDEN_SIZE * 4,
            num_hidden_layers: GEMMA4_VISION_NUM_LAYERS,
            num_attention_heads: GEMMA4_VISION_NUM_HEADS,
            head_dim: GEMMA4_VISION_HIDDEN_SIZE / GEMMA4_VISION_NUM_HEADS,
            patch_size: GEMMA4_VISION_PATCH_SIZE,
            pooling_kernel_size: GEMMA4_VISION_POOLING_KERNEL_SIZE,
            spatial_merge_size: GEMMA4_VISION_SPATIAL_MERGE_SIZE,
            rope_theta: GEMMA4_VISION_ROPE_THETA,
            rms_norm_eps: DEFAULT_VISION_RMS_NORM_EPS,
            use_clipped_linears: true,
            max_image_side: DEFAULT_VISION_MAX_IMAGE_SIDE,
            do_normalize: true,
            image_mean: UNIT_HALF_STATS,
            image_std: UNIT_HALF_STATS,
            temporal_patch_size: 1,
            mrope_section: None,
            window_size: None,
            fullatt_block_indexes: Vec::new(),
        }
    }

    /// Returns the canonical Qwen2.5-VL Vision encoder configuration (`qwen2_5_vl`).
    #[must_use]
    pub fn qwen_vl_default() -> Self {
        Self {
            model_type: "qwen2_5_vl".to_owned(),
            hidden_size: QWEN_VL_VISION_HIDDEN_SIZE,
            intermediate_size: QWEN_VL_VISION_HIDDEN_SIZE * 4,
            num_hidden_layers: QWEN_VL_VISION_NUM_LAYERS,
            num_attention_heads: QWEN_VL_VISION_NUM_HEADS,
            head_dim: QWEN_VL_VISION_HIDDEN_SIZE / QWEN_VL_VISION_NUM_HEADS,
            patch_size: QWEN_VL_VISION_PATCH_SIZE,
            pooling_kernel_size: DEFAULT_VISION_POOLING_KERNEL_SIZE,
            spatial_merge_size: QWEN_VL_SPATIAL_MERGE_SIZE,
            rope_theta: DEFAULT_VISION_ROPE_THETA,
            rms_norm_eps: DEFAULT_VISION_RMS_NORM_EPS,
            use_clipped_linears: false,
            max_image_side: DEFAULT_VISION_MAX_IMAGE_SIDE,
            do_normalize: true,
            image_mean: CLIP_IMAGE_MEAN,
            image_std: CLIP_IMAGE_STD,
            temporal_patch_size: QWEN_VL_TEMPORAL_PATCH_SIZE,
            mrope_section: None,
            window_size: None,
            fullatt_block_indexes: Vec::new(),
        }
    }

    /// Applies HuggingFace `preprocessor_config.json` (or nested `processor_config.json` `image_processor`) overrides.
    pub fn apply_preprocessor_json(&mut self, json: &str) -> Result<(), InferError> {
        let mut parsed: RawPreprocessorConfig = serde_json::from_str(json)?;
        let raw = parsed.image_processor.take().map_or(parsed, |b| *b);
        if let Some(side) = resolve_preprocessor_max_side(&raw) {
            self.max_image_side = side;
        }
        if let Some(do_norm) = raw.do_normalize {
            self.do_normalize = do_norm;
        }
        if let Some(mean) = raw.image_mean {
            self.image_mean = mean.into_triple("image_mean")?;
        }
        if let Some(std) = raw.image_std {
            self.image_std = std.into_triple("image_std")?;
        }
        if let Some(tp) = raw.temporal_patch_size {
            self.temporal_patch_size = tp;
        }
        self.validate()
    }

    pub fn validate(&self) -> Result<(), InferError> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.head_dim == 0
            || self.patch_size == 0
            || self.pooling_kernel_size == 0
            || self.spatial_merge_size == 0
            || self.max_image_side == 0
            || self.temporal_patch_size == 0
        {
            return Err(InferError::InvalidArtifact(
                "vision_config dimensions must all be non-zero".to_owned(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(InferError::InvalidArtifact(
                "vision_config rope_theta must be positive and finite".to_owned(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(InferError::InvalidArtifact(
                "vision_config rms_norm_eps must be positive and finite".to_owned(),
            ));
        }
        if self.image_mean.iter().any(|v| !v.is_finite()) {
            return Err(InferError::InvalidArtifact(
                "vision_config image_mean values must be finite".to_owned(),
            ));
        }
        if self.image_std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(InferError::InvalidArtifact(
                "vision_config image_std values must be positive and finite".to_owned(),
            ));
        }
        if let Some(sec) = self.mrope_section
            && sec.iter().sum::<usize>() == 0
        {
            return Err(InferError::InvalidArtifact(
                "vision_config mrope_section must have non-zero sum".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawVisionConfig {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    embed_dim: Option<usize>,
    #[serde(default)]
    mm_embed_dim: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    pooling_kernel_size: Option<usize>,
    #[serde(default)]
    spatial_merge_size: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    layer_norm_eps: Option<f32>,
    #[serde(default)]
    use_clipped_linears: Option<bool>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    mrope_section: Option<[usize; 3]>,
    #[serde(default)]
    window_size: Option<usize>,
    #[serde(default)]
    fullatt_block_indexes: Option<Vec<usize>>,
}

impl RawVisionConfig {
    pub(super) fn temporal_patch_size(&self) -> Option<usize> {
        self.temporal_patch_size
    }

    pub(super) fn mrope_section(&self) -> Option<[usize; 3]> {
        self.mrope_section
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ChannelStatsInput {
    Scalar(f32),
    List(Vec<f32>),
}

impl ChannelStatsInput {
    fn into_triple(self, field: &str) -> Result<[f32; 3], InferError> {
        match self {
            Self::Scalar(v) => Ok([v, v, v]),
            Self::List(vs) => match vs.as_slice() {
                [v] => Ok([*v, *v, *v]),
                [r, g, b] => Ok([*r, *g, *b]),
                _ => Err(InferError::InvalidArtifact(format!(
                    "preprocessor_config {field} expected 1 or 3 floats, got {}",
                    vs.len()
                ))),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawPreprocessorSize {
    Scalar(usize),
    Map(RawPreprocessorSizeMap),
}

#[derive(Debug, Default, Deserialize)]
struct RawPreprocessorSizeMap {
    #[serde(default)]
    height: Option<usize>,
    #[serde(default)]
    width: Option<usize>,
    #[serde(default)]
    max_height: Option<usize>,
    #[serde(default)]
    max_width: Option<usize>,
    #[serde(default)]
    longest_edge: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct RawPreprocessorConfig {
    #[serde(default)]
    do_normalize: Option<bool>,
    #[serde(default)]
    image_mean: Option<ChannelStatsInput>,
    #[serde(default)]
    image_std: Option<ChannelStatsInput>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    max_pixels: Option<usize>,
    #[serde(default)]
    size: Option<RawPreprocessorSize>,
    #[serde(default)]
    image_processor: Option<Box<RawPreprocessorConfig>>,
}

fn pixels_to_max_side(pixels: usize) -> usize {
    if pixels == 0 {
        0
    } else {
        ((pixels as f64).sqrt().floor() as usize).max(1)
    }
}

fn resolve_preprocessor_max_side(raw: &RawPreprocessorConfig) -> Option<usize> {
    let from_size = raw.size.as_ref().and_then(|s| match s {
        RawPreprocessorSize::Scalar(side) => Some(*side),
        RawPreprocessorSize::Map(m) => {
            if m.height.is_some() || m.width.is_some() {
                Some(m.height.unwrap_or(0).max(m.width.unwrap_or(0)))
            } else if m.max_height.is_some() || m.max_width.is_some() {
                Some(m.max_height.unwrap_or(0).max(m.max_width.unwrap_or(0)))
            } else {
                m.longest_edge.map(|le| {
                    if raw.max_pixels == Some(le) || le > MAX_PIXEL_BUDGET_EDGE_THRESHOLD {
                        pixels_to_max_side(le)
                    } else {
                        le
                    }
                })
            }
        }
    });
    let from_pixels = raw.max_pixels.map(pixels_to_max_side);
    from_size.or(from_pixels)
}

#[derive(Debug, Default)]
pub(super) struct RawVisionFields {
    pub(super) model_type: Option<String>,
    pub(super) hidden_size: Option<usize>,
    pub(super) intermediate_size: Option<usize>,
    pub(super) num_hidden_layers: Option<usize>,
    pub(super) num_attention_heads: Option<usize>,
    pub(super) head_dim: Option<usize>,
    pub(super) patch_size: Option<usize>,
    pub(super) pooling_kernel_size: Option<usize>,
    pub(super) spatial_merge_size: Option<usize>,
    pub(super) rope_theta: Option<f32>,
    pub(super) rms_norm_eps: Option<f32>,
    pub(super) use_clipped_linears: Option<bool>,
    pub(super) window_size: Option<usize>,
    pub(super) fullatt_block_indexes: Vec<usize>,
}

impl From<RawVisionConfig> for RawVisionFields {
    fn from(raw: RawVisionConfig) -> Self {
        let rope_theta = raw
            .rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or(raw.rope_theta);
        Self {
            model_type: raw.model_type,
            hidden_size: raw.hidden_size.or(raw.embed_dim).or(raw.mm_embed_dim),
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers.or(raw.depth),
            num_attention_heads: raw.num_attention_heads.or(raw.num_heads),
            head_dim: raw.head_dim,
            patch_size: raw.patch_size,
            pooling_kernel_size: raw.pooling_kernel_size,
            spatial_merge_size: raw.spatial_merge_size,
            rope_theta,
            rms_norm_eps: raw.rms_norm_eps.or(raw.layer_norm_eps),
            use_clipped_linears: raw.use_clipped_linears,
            window_size: raw.window_size.filter(|&w| w > 0),
            fullatt_block_indexes: raw.fullatt_block_indexes.unwrap_or_default(),
        }
    }
}

pub(super) fn resolve_vision_config(
    raw: RawVisionFields,
    arch_model_type: &str,
    is_gemma4: bool,
    is_qwen: bool,
) -> Result<VisionConfig, InferError> {
    let raw_vmt = raw.model_type.as_deref().unwrap_or("").trim();
    let vmt_lower = raw_vmt.to_ascii_lowercase();
    let is_gemma4_vision = vmt_lower.starts_with("gemma4")
        || vmt_lower.starts_with("gemma_4")
        || (vmt_lower.is_empty() && is_gemma4);
    let is_qwen_vision = vmt_lower.contains("qwen") || (vmt_lower.is_empty() && is_qwen);

    let model_type = if !raw_vmt.is_empty() {
        raw_vmt.to_owned()
    } else if is_gemma4_vision {
        GEMMA4_VISION_MODEL_TYPE.to_owned()
    } else if !arch_model_type.is_empty() {
        format!("{}_vision", arch_model_type.to_ascii_lowercase())
    } else {
        "vision".to_owned()
    };

    let hidden_size = match raw.hidden_size {
        Some(v) => v,
        None if is_gemma4_vision => GEMMA4_VISION_HIDDEN_SIZE,
        None if is_qwen_vision => QWEN_VL_VISION_HIDDEN_SIZE,
        None => {
            return Err(InferError::InvalidArtifact(format!(
                "vision_config for '{model_type}' missing required hidden_size"
            )));
        }
    };
    let is_gemma4_unified_vision = vmt_lower.contains("gemma4_unified");
    let num_hidden_layers = match raw.num_hidden_layers {
        Some(v) => v,
        None if is_gemma4_unified_vision => 1,
        None if is_gemma4_vision => GEMMA4_VISION_NUM_LAYERS,
        None if is_qwen_vision => QWEN_VL_VISION_NUM_LAYERS,
        None => {
            return Err(InferError::InvalidArtifact(format!(
                "vision_config for '{model_type}' missing required num_hidden_layers"
            )));
        }
    };
    let num_attention_heads = match raw.num_attention_heads {
        Some(v) => v,
        None if is_gemma4_unified_vision => 1,
        None if is_gemma4_vision => GEMMA4_VISION_NUM_HEADS,
        None if is_qwen_vision => QWEN_VL_VISION_NUM_HEADS,
        None => {
            return Err(InferError::InvalidArtifact(format!(
                "vision_config for '{model_type}' missing required num_attention_heads"
            )));
        }
    };
    if hidden_size == 0 || num_hidden_layers == 0 || num_attention_heads == 0 {
        return Err(InferError::InvalidArtifact(
            "vision_config missing required non-zero dimensions (hidden_size/num_hidden_layers/num_attention_heads)"
                .to_owned(),
        ));
    }

    let intermediate_size = raw
        .intermediate_size
        .unwrap_or_else(|| hidden_size.saturating_mul(4));
    let head_dim = raw
        .head_dim
        .unwrap_or_else(|| hidden_size / num_attention_heads);
    let patch_size = raw.patch_size.unwrap_or(if is_gemma4_vision {
        GEMMA4_VISION_PATCH_SIZE
    } else if is_qwen_vision {
        QWEN_VL_VISION_PATCH_SIZE
    } else {
        DEFAULT_VISION_PATCH_SIZE
    });
    let pooling_kernel_size = raw.pooling_kernel_size.unwrap_or(if is_gemma4_vision {
        GEMMA4_VISION_POOLING_KERNEL_SIZE
    } else {
        DEFAULT_VISION_POOLING_KERNEL_SIZE
    });
    let spatial_merge_size = raw.spatial_merge_size.unwrap_or(if is_qwen_vision {
        QWEN_VL_SPATIAL_MERGE_SIZE
    } else {
        GEMMA4_VISION_SPATIAL_MERGE_SIZE
    });
    let rope_theta = raw.rope_theta.unwrap_or(if is_gemma4_vision {
        GEMMA4_VISION_ROPE_THETA
    } else {
        DEFAULT_VISION_ROPE_THETA
    });
    let rms_norm_eps = raw.rms_norm_eps.unwrap_or(DEFAULT_VISION_RMS_NORM_EPS);
    let use_clipped_linears = raw.use_clipped_linears.unwrap_or(is_gemma4_vision);
    let is_qwen3_vl =
        vmt_lower.starts_with("qwen3") || arch_model_type.to_ascii_lowercase().starts_with("qwen3");
    // Gemma-4 Unified (`gemma4_unified_vision`) rescales pixels to [0, 1] and applies `patch_ln1`
    // directly (`do_normalize = false`); standard Gemma-4 ViT maps [0, 1] -> [-1, 1] via 2*(x - 0.5).
    let do_normalize = !is_gemma4_unified_vision;
    let (image_mean, image_std) = if is_gemma4_unified_vision {
        (ZERO_MEAN_STATS, UNIT_STD_STATS)
    } else if is_qwen_vision && !is_qwen3_vl {
        (CLIP_IMAGE_MEAN, CLIP_IMAGE_STD)
    } else {
        (UNIT_HALF_STATS, UNIT_HALF_STATS)
    };
    let temporal_patch_size = if is_qwen_vision {
        QWEN_VL_TEMPORAL_PATCH_SIZE
    } else {
        1
    };

    let cfg = VisionConfig {
        model_type,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        patch_size,
        pooling_kernel_size,
        spatial_merge_size,
        rope_theta,
        rms_norm_eps,
        use_clipped_linears,
        max_image_side: DEFAULT_VISION_MAX_IMAGE_SIDE,
        do_normalize,
        image_mean,
        image_std,
        temporal_patch_size,
        mrope_section: None,
        window_size: raw.window_size.filter(|&w| w > 0),
        fullatt_block_indexes: raw.fullatt_block_indexes,
    };
    cfg.validate()?;
    Ok(cfg)
}

pub(super) fn resolve_multimodal_tokens(
    is_gemma4: bool,
    has_vision: bool,
    image_token_id: Option<u32>,
    boi_token_id: Option<u32>,
    eoi_token_id: Option<u32>,
    audio_token_id: Option<u32>,
) -> (Option<u32>, Option<u32>, Option<u32>, Option<u32>) {
    if is_gemma4 && has_vision {
        (
            image_token_id.or(Some(GEMMA4_IMAGE_TOKEN_ID)),
            boi_token_id.or(Some(GEMMA4_BOI_TOKEN_ID)),
            eoi_token_id.or(Some(GEMMA4_EOI_TOKEN_ID)),
            audio_token_id.or(Some(GEMMA4_AUDIO_TOKEN_ID)),
        )
    } else {
        (image_token_id, boi_token_id, eoi_token_id, audio_token_id)
    }
}
