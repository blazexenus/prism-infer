use serde::Deserialize;

use crate::error::InferError;

const GEMMA4_AUDIO_MODEL_TYPE: &str = "gemma4_audio";
const GEMMA4_AUDIO_HIDDEN_SIZE: usize = 1024;
const GEMMA4_AUDIO_NUM_LAYERS: usize = 12;
const GEMMA4_AUDIO_NUM_HEADS: usize = 8;
const GEMMA4_AUDIO_OUTPUT_PROJ_DIMS: usize = 1536;
const GEMMA4_AUDIO_CONV_KERNEL_SIZE: usize = 5;
const GEMMA4_AUDIO_RESIDUAL_WEIGHT: f32 = 0.5;
const GEMMA4_AUDIO_ATTENTION_CHUNK_SIZE: usize = 12;
const GEMMA4_AUDIO_ATTENTION_CONTEXT_LEFT: usize = 13;
const GEMMA4_AUDIO_ATTENTION_CONTEXT_RIGHT: usize = 0;
const GEMMA4_AUDIO_ATTENTION_LOGIT_CAP: f32 = 50.0;
const GEMMA4_AUDIO_RMS_NORM_EPS: f32 = 1e-6;
const GEMMA4_AUDIO_SUBSAMPLING_CONV_CHANNELS: [usize; 2] = [128, 32];
const GEMMA4_AUDIO_SAMPLING_RATE: usize = 16_000;
const GEMMA4_AUDIO_FEATURE_SIZE: usize = 128;
const GEMMA4_AUDIO_FFT_LENGTH: usize = 512;
const GEMMA4_AUDIO_FRAME_LENGTH: usize = 320;
const GEMMA4_AUDIO_HOP_LENGTH: usize = 160;
const GEMMA4_AUDIO_MIN_FREQUENCY: f32 = 0.0;
const GEMMA4_AUDIO_MAX_FREQUENCY: f32 = 8_000.0;
const GEMMA4_AUDIO_MEL_FLOOR: f32 = 0.001;

pub(super) const GEMMA4_BOA_TOKEN_ID: u32 = 256_000;
pub(super) const GEMMA4_AUDIO_TOKEN_ID: u32 = 258_881;
pub(super) const GEMMA4_EOA_TOKEN_ID: u32 = 258_883;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub output_proj_dims: usize,
    pub conv_kernel_size: usize,
    pub residual_weight: f32,
    pub attention_chunk_size: usize,
    pub attention_context_left: usize,
    pub attention_context_right: usize,
    pub attention_logit_cap: f32,
    pub rms_norm_eps: f32,
    pub subsampling_conv_channels: [usize; 2],
    pub use_clipped_linears: bool,
    pub sampling_rate: usize,
    pub feature_size: usize,
    pub fft_length: usize,
    pub frame_length: usize,
    pub hop_length: usize,
    pub min_frequency: f32,
    pub max_frequency: f32,
    pub mel_floor: f32,
}

impl AudioConfig {
    /// Returns the canonical Gemma-4 Audio Conformer configuration (`gemma4_audio`).
    #[must_use]
    pub fn gemma4_default() -> Self {
        Self {
            model_type: GEMMA4_AUDIO_MODEL_TYPE.to_owned(),
            hidden_size: GEMMA4_AUDIO_HIDDEN_SIZE,
            num_hidden_layers: GEMMA4_AUDIO_NUM_LAYERS,
            num_attention_heads: GEMMA4_AUDIO_NUM_HEADS,
            output_proj_dims: GEMMA4_AUDIO_OUTPUT_PROJ_DIMS,
            conv_kernel_size: GEMMA4_AUDIO_CONV_KERNEL_SIZE,
            residual_weight: GEMMA4_AUDIO_RESIDUAL_WEIGHT,
            attention_chunk_size: GEMMA4_AUDIO_ATTENTION_CHUNK_SIZE,
            attention_context_left: GEMMA4_AUDIO_ATTENTION_CONTEXT_LEFT,
            attention_context_right: GEMMA4_AUDIO_ATTENTION_CONTEXT_RIGHT,
            attention_logit_cap: GEMMA4_AUDIO_ATTENTION_LOGIT_CAP,
            rms_norm_eps: GEMMA4_AUDIO_RMS_NORM_EPS,
            subsampling_conv_channels: GEMMA4_AUDIO_SUBSAMPLING_CONV_CHANNELS,
            use_clipped_linears: true,
            sampling_rate: GEMMA4_AUDIO_SAMPLING_RATE,
            feature_size: GEMMA4_AUDIO_FEATURE_SIZE,
            fft_length: GEMMA4_AUDIO_FFT_LENGTH,
            frame_length: GEMMA4_AUDIO_FRAME_LENGTH,
            hop_length: GEMMA4_AUDIO_HOP_LENGTH,
            min_frequency: GEMMA4_AUDIO_MIN_FREQUENCY,
            max_frequency: GEMMA4_AUDIO_MAX_FREQUENCY,
            mel_floor: GEMMA4_AUDIO_MEL_FLOOR,
        }
    }

    /// Returns per-head dimension (`hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.hidden_size.checked_div(self.num_attention_heads) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Applies HuggingFace `preprocessor_config.json` overrides for audio frontend extraction.
    pub fn apply_preprocessor_json(&mut self, json: &str) -> Result<(), InferError> {
        let raw: RawAudioPreprocessorConfig = serde_json::from_str(json)?;
        let merged = match raw.feature_extractor {
            Some(nested) => raw.frontend.or_fallback(*nested),
            None => raw.frontend,
        };
        if let Some(sr) = merged.sampling_rate {
            self.sampling_rate = sr;
        }
        if let Some(fs) = merged.feature_size.or(merged.num_mel_bins) {
            self.feature_size = fs;
        }
        if let Some(fft) = merged.fft_length.or(merged.n_fft) {
            self.fft_length = fft;
        }
        if let Some(frame) = merged.frame_length.or(merged.win_length) {
            self.frame_length = frame;
        }
        if let Some(hop) = merged.hop_length {
            self.hop_length = hop;
        }
        if let Some(fmin) = merged.min_frequency.or(merged.fmin) {
            self.min_frequency = fmin;
        }
        if let Some(fmax) = merged.max_frequency.or(merged.fmax) {
            self.max_frequency = fmax;
        }
        if let Some(floor) = merged.mel_floor {
            self.mel_floor = floor;
        }
        self.validate()
    }

    /// Validates structural and numerical invariants of the audio encoder and frontend parameters.
    pub fn validate(&self) -> Result<(), InferError> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.output_proj_dims == 0
            || self.conv_kernel_size == 0
            || self.attention_chunk_size == 0
            || self.subsampling_conv_channels[0] == 0
            || self.subsampling_conv_channels[1] == 0
            || self.sampling_rate == 0
            || self.feature_size == 0
            || self.fft_length == 0
            || self.frame_length == 0
            || self.hop_length == 0
        {
            return Err(InferError::InvalidArtifact(
                "audio_config dimensions and frontend parameters must all be non-zero".to_owned(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(InferError::InvalidArtifact(format!(
                "audio_config hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.frame_length > self.fft_length {
            return Err(InferError::InvalidArtifact(format!(
                "audio_config frame_length ({}) must not exceed fft_length ({})",
                self.frame_length, self.fft_length
            )));
        }
        if !self.residual_weight.is_finite() || self.residual_weight < 0.0 {
            return Err(InferError::InvalidArtifact(
                "audio_config residual_weight must be non-negative and finite".to_owned(),
            ));
        }
        if !self.attention_logit_cap.is_finite() || self.attention_logit_cap <= 0.0 {
            return Err(InferError::InvalidArtifact(
                "audio_config attention_logit_cap must be positive and finite".to_owned(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(InferError::InvalidArtifact(
                "audio_config rms_norm_eps must be positive and finite".to_owned(),
            ));
        }
        if !self.min_frequency.is_finite() || self.min_frequency < 0.0 {
            return Err(InferError::InvalidArtifact(
                "audio_config min_frequency must be non-negative and finite".to_owned(),
            ));
        }
        if !self.max_frequency.is_finite() || self.max_frequency <= self.min_frequency {
            return Err(InferError::InvalidArtifact(
                "audio_config max_frequency must be finite and greater than min_frequency"
                    .to_owned(),
            ));
        }
        if !self.mel_floor.is_finite() || self.mel_floor <= 0.0 {
            return Err(InferError::InvalidArtifact(
                "audio_config mel_floor must be positive and finite".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawAudioFrontend {
    #[serde(default)]
    pub(super) sampling_rate: Option<usize>,
    #[serde(default)]
    pub(super) feature_size: Option<usize>,
    #[serde(default)]
    pub(super) num_mel_bins: Option<usize>,
    #[serde(default)]
    pub(super) fft_length: Option<usize>,
    #[serde(default)]
    pub(super) n_fft: Option<usize>,
    #[serde(default)]
    pub(super) frame_length: Option<usize>,
    #[serde(default)]
    pub(super) win_length: Option<usize>,
    #[serde(default)]
    pub(super) hop_length: Option<usize>,
    #[serde(default)]
    pub(super) min_frequency: Option<f32>,
    #[serde(default)]
    pub(super) fmin: Option<f32>,
    #[serde(default)]
    pub(super) max_frequency: Option<f32>,
    #[serde(default)]
    pub(super) fmax: Option<f32>,
    #[serde(default)]
    pub(super) mel_floor: Option<f32>,
}

impl RawAudioFrontend {
    fn or_fallback(self, other: Self) -> Self {
        Self {
            sampling_rate: self.sampling_rate.or(other.sampling_rate),
            feature_size: self.feature_size.or(other.feature_size),
            num_mel_bins: self.num_mel_bins.or(other.num_mel_bins),
            fft_length: self.fft_length.or(other.fft_length),
            n_fft: self.n_fft.or(other.n_fft),
            frame_length: self.frame_length.or(other.frame_length),
            win_length: self.win_length.or(other.win_length),
            hop_length: self.hop_length.or(other.hop_length),
            min_frequency: self.min_frequency.or(other.min_frequency),
            fmin: self.fmin.or(other.fmin),
            max_frequency: self.max_frequency.or(other.max_frequency),
            fmax: self.fmax.or(other.fmax),
            mel_floor: self.mel_floor.or(other.mel_floor),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawAudioConfig {
    #[serde(default)]
    pub(super) model_type: Option<String>,
    #[serde(default)]
    pub(super) hidden_size: Option<usize>,
    #[serde(default)]
    pub(super) embed_dim: Option<usize>,
    #[serde(default)]
    pub(super) embedding_length: Option<usize>,
    #[serde(default)]
    pub(super) num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub(super) depth: Option<usize>,
    #[serde(default)]
    pub(super) num_attention_heads: Option<usize>,
    #[serde(default)]
    pub(super) num_heads: Option<usize>,
    #[serde(default)]
    pub(super) output_proj_dims: Option<usize>,
    #[serde(default)]
    pub(super) output_proj_dim: Option<usize>,
    #[serde(default)]
    pub(super) conv_kernel_size: Option<usize>,
    #[serde(default)]
    pub(super) residual_weight: Option<f32>,
    #[serde(default)]
    pub(super) attention_chunk_size: Option<usize>,
    #[serde(default)]
    pub(super) attention_context_left: Option<usize>,
    #[serde(default)]
    pub(super) attention_context_right: Option<usize>,
    #[serde(default)]
    pub(super) attention_logit_cap: Option<f32>,
    #[serde(default)]
    pub(super) rms_norm_eps: Option<f32>,
    #[serde(default)]
    pub(super) layer_norm_eps: Option<f32>,
    #[serde(default)]
    pub(super) subsampling_conv_channels: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) use_clipped_linears: Option<bool>,
    #[serde(flatten)]
    pub(super) frontend: RawAudioFrontend,
}

#[derive(Debug, Default, Deserialize)]
struct RawAudioPreprocessorConfig {
    #[serde(flatten)]
    frontend: RawAudioFrontend,
    #[serde(default)]
    feature_extractor: Option<Box<RawAudioFrontend>>,
}

pub(super) fn resolve_audio_config(
    raw: RawAudioConfig,
    arch_model_type: &str,
    is_gemma4: bool,
) -> Result<AudioConfig, InferError> {
    let raw_amt = raw.model_type.as_deref().unwrap_or("").trim();
    let amt_lower = raw_amt.to_ascii_lowercase();
    let is_gemma4_audio = amt_lower.starts_with("gemma4")
        || amt_lower.starts_with("gemma_4")
        || (amt_lower.is_empty() && is_gemma4);

    let model_type = if !raw_amt.is_empty() {
        raw_amt.to_owned()
    } else if is_gemma4_audio {
        GEMMA4_AUDIO_MODEL_TYPE.to_owned()
    } else if !arch_model_type.is_empty() {
        format!("{}_audio", arch_model_type.to_ascii_lowercase())
    } else {
        "audio".to_owned()
    };

    let hidden_size = match raw.hidden_size.or(raw.embed_dim).or(raw.embedding_length) {
        Some(v) => v,
        None if is_gemma4_audio => GEMMA4_AUDIO_HIDDEN_SIZE,
        None => {
            return Err(InferError::InvalidArtifact(format!(
                "audio_config for '{model_type}' missing required hidden_size"
            )));
        }
    };
    let num_hidden_layers = match raw.num_hidden_layers.or(raw.depth) {
        Some(v) => v,
        None if is_gemma4_audio => GEMMA4_AUDIO_NUM_LAYERS,
        None => {
            return Err(InferError::InvalidArtifact(format!(
                "audio_config for '{model_type}' missing required num_hidden_layers"
            )));
        }
    };
    let num_attention_heads = match raw.num_attention_heads.or(raw.num_heads) {
        Some(v) => v,
        None if is_gemma4_audio => GEMMA4_AUDIO_NUM_HEADS,
        None => {
            return Err(InferError::InvalidArtifact(format!(
                "audio_config for '{model_type}' missing required num_attention_heads"
            )));
        }
    };

    let subsampling_conv_channels = match raw.subsampling_conv_channels {
        Some(channels) => match channels.as_slice() {
            [c0, c1] => [*c0, *c1],
            _ => {
                return Err(InferError::InvalidArtifact(format!(
                    "audio_config subsampling_conv_channels expected 2 elements, got {}",
                    channels.len()
                )));
            }
        },
        None => GEMMA4_AUDIO_SUBSAMPLING_CONV_CHANNELS,
    };

    let output_proj_dims = raw
        .output_proj_dims
        .or(raw.output_proj_dim)
        .unwrap_or(if is_gemma4_audio {
            GEMMA4_AUDIO_OUTPUT_PROJ_DIMS
        } else {
            hidden_size
        });
    let fe = raw.frontend;

    let cfg = AudioConfig {
        model_type,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        output_proj_dims,
        conv_kernel_size: raw
            .conv_kernel_size
            .unwrap_or(GEMMA4_AUDIO_CONV_KERNEL_SIZE),
        residual_weight: raw.residual_weight.unwrap_or(GEMMA4_AUDIO_RESIDUAL_WEIGHT),
        attention_chunk_size: raw
            .attention_chunk_size
            .unwrap_or(GEMMA4_AUDIO_ATTENTION_CHUNK_SIZE),
        attention_context_left: raw
            .attention_context_left
            .unwrap_or(GEMMA4_AUDIO_ATTENTION_CONTEXT_LEFT),
        attention_context_right: raw
            .attention_context_right
            .unwrap_or(GEMMA4_AUDIO_ATTENTION_CONTEXT_RIGHT),
        attention_logit_cap: raw
            .attention_logit_cap
            .unwrap_or(GEMMA4_AUDIO_ATTENTION_LOGIT_CAP),
        rms_norm_eps: raw
            .rms_norm_eps
            .or(raw.layer_norm_eps)
            .unwrap_or(GEMMA4_AUDIO_RMS_NORM_EPS),
        subsampling_conv_channels,
        use_clipped_linears: raw.use_clipped_linears.unwrap_or(is_gemma4_audio),
        sampling_rate: fe.sampling_rate.unwrap_or(GEMMA4_AUDIO_SAMPLING_RATE),
        feature_size: fe
            .feature_size
            .or(fe.num_mel_bins)
            .unwrap_or(GEMMA4_AUDIO_FEATURE_SIZE),
        fft_length: fe.fft_length.or(fe.n_fft).unwrap_or(GEMMA4_AUDIO_FFT_LENGTH),
        frame_length: fe
            .frame_length
            .or(fe.win_length)
            .unwrap_or(GEMMA4_AUDIO_FRAME_LENGTH),
        hop_length: fe.hop_length.unwrap_or(GEMMA4_AUDIO_HOP_LENGTH),
        min_frequency: fe
            .min_frequency
            .or(fe.fmin)
            .unwrap_or(GEMMA4_AUDIO_MIN_FREQUENCY),
        max_frequency: fe
            .max_frequency
            .or(fe.fmax)
            .unwrap_or(GEMMA4_AUDIO_MAX_FREQUENCY),
        mel_floor: fe.mel_floor.unwrap_or(GEMMA4_AUDIO_MEL_FLOOR),
    };
    cfg.validate()?;
    Ok(cfg)
}

pub(super) fn resolve_audio_tokens(
    is_gemma4: bool,
    has_audio: bool,
    boa_token_id: Option<u32>,
    audio_token_id: Option<u32>,
    eoa_token_id: Option<u32>,
) -> (Option<u32>, Option<u32>, Option<u32>) {
    if is_gemma4 && has_audio {
        (
            boa_token_id.or(Some(GEMMA4_BOA_TOKEN_ID)),
            audio_token_id.or(Some(GEMMA4_AUDIO_TOKEN_ID)),
            eoa_token_id.or(Some(GEMMA4_EOA_TOKEN_ID)),
        )
    } else {
        (boa_token_id, audio_token_id, eoa_token_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_default_matches_canonical_values_and_validates() -> Result<(), InferError> {
        let cfg = AudioConfig::gemma4_default();
        assert_eq!(cfg.model_type, "gemma4_audio");
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.num_hidden_layers, 12);
        assert_eq!(cfg.num_attention_heads, 8);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.output_proj_dims, 1536);
        assert_eq!(cfg.conv_kernel_size, 5);
        assert!((cfg.residual_weight - 0.5).abs() < f32::EPSILON);
        assert_eq!(cfg.attention_chunk_size, 12);
        assert_eq!(cfg.attention_context_left, 13);
        assert_eq!(cfg.attention_context_right, 0);
        assert!((cfg.attention_logit_cap - 50.0).abs() < f32::EPSILON);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert_eq!(cfg.subsampling_conv_channels, [128, 32]);
        assert!(cfg.use_clipped_linears);
        assert_eq!(cfg.sampling_rate, 16_000);
        assert_eq!(cfg.feature_size, 128);
        assert_eq!(cfg.fft_length, 512);
        assert_eq!(cfg.frame_length, 320);
        assert_eq!(cfg.hop_length, 160);
        assert!((cfg.min_frequency - 0.0).abs() < f32::EPSILON);
        assert!((cfg.max_frequency - 8_000.0).abs() < f32::EPSILON);
        assert!((cfg.mel_floor - 0.001).abs() < 1e-7);
        cfg.validate()
    }

    #[test]
    fn raw_audio_config_deserializes_partial_and_rejects_invalid_fields() -> Result<(), InferError>
    {
        let empty: RawAudioConfig = serde_json::from_str("{}")?;
        assert_eq!(
            resolve_audio_config(empty, "gemma4", true)?,
            AudioConfig::gemma4_default()
        );

        let custom: RawAudioConfig = serde_json::from_str(
            r#"{
                "hidden_size": 512,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "output_proj_dims": 2560,
                "subsampling_conv_channels": [64, 16],
                "sampling_rate": 24000,
                "feature_size": 80,
                "fft_length": 1024,
                "frame_length": 400,
                "hop_length": 200,
                "max_frequency": 12000.0,
                "mel_floor": 1e-5
            }"#,
        )?;
        let mut cfg = resolve_audio_config(custom, "gemma4", true)?;
        assert_eq!(cfg.hidden_size, 512);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.output_proj_dims, 2560);
        assert_eq!(cfg.subsampling_conv_channels, [64, 16]);
        assert_eq!(cfg.sampling_rate, 24_000);
        assert_eq!(cfg.feature_size, 80);

        cfg.apply_preprocessor_json(
            r#"{"feature_extractor": {"sampling_rate": 16000, "num_mel_bins": 128, "n_fft": 512, "win_length": 320, "fmax": 8000.0}}"#,
        )?;
        assert_eq!(cfg.sampling_rate, 16_000);
        assert_eq!(cfg.feature_size, 128);
        assert_eq!(cfg.fft_length, 512);
        assert_eq!(cfg.frame_length, 320);

        let bad_channels: RawAudioConfig =
            serde_json::from_str(r#"{"subsampling_conv_channels": [128]}"#)?;
        assert!(matches!(
            resolve_audio_config(bad_channels, "gemma4", true),
            Err(InferError::InvalidArtifact(_))
        ));

        let non_gemma_missing: RawAudioConfig = serde_json::from_str("{}")?;
        assert!(matches!(
            resolve_audio_config(non_gemma_missing, "qwen4", false),
            Err(InferError::InvalidArtifact(_))
        ));

        let mut bad_cfg = AudioConfig::gemma4_default();
        bad_cfg.mel_floor = 0.0;
        assert!(matches!(
            bad_cfg.validate(),
            Err(InferError::InvalidArtifact(_))
        ));

        let mut bad_frame = AudioConfig::gemma4_default();
        bad_frame.frame_length = 1024;
        assert!(matches!(
            bad_frame.validate(),
            Err(InferError::InvalidArtifact(_))
        ));
        Ok(())
    }
}
