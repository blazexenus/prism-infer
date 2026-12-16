//! Gemma-4 Audio Conformer Encoder (`Gemma4AudioEncoder`) implementing [`MultimodalEncoder`].

mod conformer;
mod mel;
mod subsample;

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::placement::config::{AudioConfig, ModelArchConfig};
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

use self::conformer::ConformerLayer;
use self::mel::MelFrontend;
use self::subsample::SubsampleConvProjection;
use super::{ClippableLinear, rmsnorm_weightless_inplace};

const SUPPORTED_AUDIO_KINDS: [MediaKind; 1] = [MediaKind::Audio];

/// Pure Rust Gemma-4 Audio Conformer Encoder (`audio_tower` + `embed_audio`).
#[derive(Debug, Clone)]
pub struct Gemma4AudioEncoder {
    config: AudioConfig,
    llm_hidden_size: usize,
    mel: MelFrontend,
    subsample: SubsampleConvProjection,
    layers: Vec<ConformerLayer>,
    output_proj: ClippableLinear,
    embedding_projection: ClippableLinear,
}

impl Gemma4AudioEncoder {
    /// Loads a Gemma-4 audio encoder from `audio_tower.*` + `embed_audio.*` safetensors shards.
    pub fn from_safetensors(
        _arch: &ModelArchConfig,
        audio_cfg: &AudioConfig,
        shards: &SafeTensorsStore,
    ) -> Result<Self, InferError> {
        audio_cfg.validate()?;
        let mel = MelFrontend::from_config(audio_cfg)?;
        let prefix = if shards.contains("model.audio_tower.output_proj.weight")
            || shards.contains("model.audio_tower.output_proj.linear.weight")
            || shards.contains("model.audio_tower.subsample_conv_projection.input_proj_linear.weight")
        {
            "model."
        } else {
            ""
        };

        let subsample = SubsampleConvProjection::load(shards, prefix, audio_cfg)?;
        let conformer_key = if shards.contains(&format!(
            "{prefix}audio_tower.conformer.0.norm_pre_attn.weight"
        )) {
            "conformer"
        } else {
            "layers"
        };

        let mut layers = Vec::with_capacity(audio_cfg.num_hidden_layers);
        for i in 0..audio_cfg.num_hidden_layers {
            let lp = format!("{prefix}audio_tower.{conformer_key}.{i}");
            layers.push(ConformerLayer::load(shards, &lp, audio_cfg)?);
        }

        let output_proj =
            ClippableLinear::load_required(shards, &format!("{prefix}audio_tower.output_proj"))?;
        if output_proj.in_dim != audio_cfg.hidden_size
            || output_proj.out_dim != audio_cfg.output_proj_dims
        {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 audio output_proj shape [{}, {}] != expected [{}, {}]",
                output_proj.out_dim,
                output_proj.in_dim,
                audio_cfg.output_proj_dims,
                audio_cfg.hidden_size
            )));
        }

        let embedding_projection = ClippableLinear::load_required(
            shards,
            &format!("{prefix}embed_audio.embedding_projection"),
        )?;
        if embedding_projection.in_dim != audio_cfg.output_proj_dims {
            return Err(InferError::InvalidArtifact(format!(
                "Gemma-4 embed_audio.embedding_projection in_dim {} != output_proj_dims {}",
                embedding_projection.in_dim, audio_cfg.output_proj_dims
            )));
        }

        Ok(Self {
            config: audio_cfg.clone(),
            llm_hidden_size: embedding_projection.out_dim,
            mel,
            subsample,
            layers,
            output_proj,
            embedding_projection,
        })
    }

    /// Constructs a deterministic synthetic Gemma-4 audio encoder for unit and integration tests.
    pub fn from_synthetic(
        audio_cfg: AudioConfig,
        llm_hidden_size: usize,
    ) -> Result<Self, InferError> {
        audio_cfg.validate()?;
        if llm_hidden_size == 0 {
            return Err(InferError::InvalidRequest(
                "llm_hidden_size must be non-zero".to_owned(),
            ));
        }
        let mel = MelFrontend::from_config(&audio_cfg)?;
        let subsample = SubsampleConvProjection::synthetic(&audio_cfg)?;
        let mut layers = Vec::with_capacity(audio_cfg.num_hidden_layers);
        for l in 0..audio_cfg.num_hidden_layers {
            layers.push(ConformerLayer::synthetic(l, &audio_cfg)?);
        }
        let output_proj = ClippableLinear::synthetic(
            audio_cfg.output_proj_dims,
            audio_cfg.hidden_size,
            true,
            0.03,
            (None, None),
            (None, None),
        )?;
        let embedding_projection = ClippableLinear::synthetic(
            llm_hidden_size,
            audio_cfg.output_proj_dims,
            false,
            0.04,
            (None, None),
            (None, None),
        )?;
        Ok(Self {
            config: audio_cfg,
            llm_hidden_size,
            mel,
            subsample,
            layers,
            output_proj,
            embedding_projection,
        })
    }

    /// Returns the active [`AudioConfig`].
    #[must_use]
    pub fn audio_config(&self) -> &AudioConfig {
        &self.config
    }

    /// Encodes mono 16kHz `f32` PCM samples into an [`EncodedMediaSpan`] in LLM embedding space.
    pub fn encode_pcm(
        &self,
        device: &HalDevice,
        pcm: &[f32],
        sha256: [u8; 32],
    ) -> Result<EncodedMediaSpan, InferError> {
        let (num_frames, log_mel) = self.mel.extract(pcm)?;
        let (num_tokens, mut hidden) = self.subsample.forward(
            device,
            num_frames,
            self.config.feature_size,
            &log_mel,
            self.config.rms_norm_eps,
        )?;

        for layer in &self.layers {
            layer.forward(device, num_tokens, &self.config, &mut hidden)?;
        }

        let mut tower_out = vec![0.0_f32; num_tokens * self.config.output_proj_dims];
        self.output_proj
            .forward_batch(device, num_tokens, &hidden, &mut tower_out)?;
        rmsnorm_weightless_inplace(
            num_tokens,
            self.config.output_proj_dims,
            &mut tower_out,
            self.config.rms_norm_eps,
        )?;

        let mut projected = vec![0.0_f32; num_tokens * self.llm_hidden_size];
        self.embedding_projection
            .forward_batch(device, num_tokens, &tower_out, &mut projected)?;

        let span = EncodedMediaSpan {
            kind: MediaKind::Audio,
            num_tokens,
            hidden_size: self.llm_hidden_size,
            embeddings: projected,
            sha256,
            grid_thw: None,
            spatial_merge_size: 1,
        };
        span.validate()?;
        Ok(span)
    }
}

impl MultimodalEncoder for Gemma4AudioEncoder {
    fn supported_kinds(&self) -> &[MediaKind] {
        &SUPPORTED_AUDIO_KINDS
    }

    fn output_hidden_size(&self) -> usize {
        self.llm_hidden_size
    }

    fn encode_media(
        &self,
        device: &HalDevice,
        attachment: &MediaAttachment,
    ) -> Result<EncodedMediaSpan, InferError> {
        if !self.supports_kind(attachment.kind) {
            return Err(InferError::InvalidRequest(format!(
                "Gemma4AudioEncoder does not support '{}' modality",
                attachment.kind.as_str()
            )));
        }
        let pcm = attachment.decode_audio_pcm16k()?;
        self.encode_pcm(device, &pcm, attachment.sha256)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;
    use std::sync::Arc;

    use base64::Engine as _;
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::Gemma4AudioEncoder;
    use super::mel::MelFrontend;
    use crate::error::InferError;
    use crate::placement::config::{AudioConfig, ModelArchConfig};
    use crate::loader::safetensors::SafeTensorsStore;
    use crate::runtime::vision::{MediaAttachment, MediaKind, MultimodalEncoder};
    use crate::runtime::vision_encoder::MultimodalRegistry;

    fn encode_pcm16_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    fn small_audio_cfg() -> AudioConfig {
        let mut cfg = AudioConfig::gemma4_default();
        cfg.hidden_size = 16;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 2;
        cfg.output_proj_dims = 24;
        cfg.subsampling_conv_channels = [8, 4];
        cfg.feature_size = 16;
        cfg.attention_context_left = 4;
        cfg.attention_context_right = 0;
        cfg
    }

    #[test]
    fn mel_frontend_extracts_128_bins_and_respects_mel_floor() -> Result<(), InferError> {
        let cfg = AudioConfig::gemma4_default();
        let mel = MelFrontend::from_config(&cfg)?;

        // Silence produces exact log(mel_floor) across all 128 bins.
        let silence = vec![0.0_f32; 1600];
        let (frames_s, spec_s) = mel.extract(&silence)?;
        assert_eq!(frames_s, (1600 - 320) / 160 + 1);
        assert_eq!(spec_s.len(), frames_s * 128);
        let floor_ln = cfg.mel_floor.ln();
        assert!(spec_s.iter().all(|&v| (v - floor_ln).abs() < 1e-5));

        // 1 kHz pure tone should peak in lower-mid Mel bins and drop off near Nyquist.
        let tone: Vec<f32> = (0..1600)
            .map(|i| (TAU * 1000.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let (frames_t, spec_t) = mel.extract(&tone)?;
        assert_eq!(frames_t, frames_s);
        let first_frame = &spec_t[..128];
        let peak_bin = first_frame
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        assert!(peak_bin > 15 && peak_bin < 60, "unexpected 1kHz peak bin {peak_bin}");
        assert!(first_frame[peak_bin] > first_frame[127] + 3.0);
        Ok(())
    }

    #[test]
    fn synthetic_gemma4_audio_encoder_runs_wav_e2e_and_is_causal()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cfg = small_audio_cfg();
        let encoder = Arc::new(Gemma4AudioEncoder::from_synthetic(cfg.clone(), 32)?);

        let mut reg = MultimodalRegistry::empty();
        reg.register(encoder.clone());
        assert!(reg.has_kind(MediaKind::Audio));
        assert!(!reg.has_kind(MediaKind::Image));

        // 0.25s 440Hz WAV -> 4000 samples -> 24 mel frames -> 6 subsampled tokens
        let samples: Vec<i16> = (0..4000)
            .map(|i| ((TAU * 440.0 * (i as f32) / 16_000.0).sin() * 12_000.0) as i16)
            .collect();
        let wav_bytes = encode_pcm16_wav(16_000, &samples);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let att = MediaAttachment::from_audio_uri(&format!("data:audio/wav;base64,{b64}"));

        let span = reg.encode_media(&dev, &att)?;
        assert_eq!(span.kind, MediaKind::Audio);
        assert_eq!(span.hidden_size, 32);
        assert_eq!(span.grid_thw, None);
        assert_eq!(span.spatial_merge_size, 1);
        assert_eq!(span.num_tokens, 6);
        assert_eq!(span.embeddings.len(), 6 * 32);
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
        assert!(span.embeddings.iter().any(|&v| v.abs() > 1e-6));

        // Causality check: modifying tail samples (frames >= 20) must not alter token 0 when context_right=0.
        let mut pcm_a: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
        let mut pcm_b = pcm_a.clone();
        for s in &mut pcm_b[3000..] {
            *s = -*s + 0.4;
        }
        let span_a = encoder.encode_pcm(&dev, &pcm_a, [1; 32])?;
        let span_b = encoder.encode_pcm(&dev, &pcm_b, [2; 32])?;
        assert_eq!(&span_a.embeddings[..32], &span_b.embeddings[..32]);
        assert_ne!(
            &span_a.embeddings[5 * 32..6 * 32],
            &span_b.embeddings[5 * 32..6 * 32]
        );
        pcm_a.clear();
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
    fn from_safetensors_loads_gemma4_audio_weights() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg_json = r#"{
            "model_type": "gemma4",
            "text_config": { "model_type": "gemma4_text", "vocab_size": 16, "hidden_size": 12, "num_hidden_layers": 1, "num_attention_heads": 2 },
            "audio_config": {
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "output_proj_dims": 10,
                "subsampling_conv_channels": [4, 2],
                "feature_size": 16
            }
        }"#;
        let arch = ModelArchConfig::from_json_str(cfg_json)?;
        let audio_cfg = arch
            .audio
            .as_ref()
            .ok_or_else(|| InferError::InvalidArtifact("missing audio_config".to_owned()))?;
        let st_path = tmp.path().join("audio.safetensors");

        let ones8 = vec![1.0_f32; 8];
        let ones4 = vec![1.0_f32; 4];
        let ones2 = vec![1.0_f32; 2];
        let w8x8 = vec![0.02_f32; 64];
        let w16x8 = vec![0.02_f32; 128];
        let w8x16 = vec![0.02_f32; 128];
        write_test_safetensors(
            &st_path,
            &[
                ("model.audio_tower.subsample_conv_projection.layer0.conv.weight", vec![4, 1, 3, 3], vec![0.05; 36]),
                ("model.audio_tower.subsample_conv_projection.layer0.norm.weight", vec![4], ones4),
                ("model.audio_tower.subsample_conv_projection.layer1.conv.weight", vec![2, 4, 3, 3], vec![0.03; 72]),
                ("model.audio_tower.subsample_conv_projection.layer1.norm.weight", vec![2], ones2),
                ("model.audio_tower.subsample_conv_projection.input_proj_linear.weight", vec![8, 8], w8x8.clone()),
                ("model.audio_tower.conformer.0.feed_forward1.pre_layer_norm.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.feed_forward1.ffw_layer_1.linear.weight", vec![16, 8], w16x8.clone()),
                ("model.audio_tower.conformer.0.feed_forward1.ffw_layer_2.linear.weight", vec![8, 16], w8x16.clone()),
                ("model.audio_tower.conformer.0.feed_forward1.post_layer_norm.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.norm_pre_attn.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.self_attn.q_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.audio_tower.conformer.0.self_attn.q_proj.input_min", vec![], vec![-8.0]),
                ("model.audio_tower.conformer.0.self_attn.q_proj.output_max", vec![], vec![8.0]),
                ("model.audio_tower.conformer.0.self_attn.k_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.audio_tower.conformer.0.self_attn.v_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.audio_tower.conformer.0.self_attn.per_dim_scale.per_dim_scale", vec![4], vec![0.0; 4]),
                ("model.audio_tower.conformer.0.self_attn.relative_k_proj.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.audio_tower.conformer.0.self_attn.post.linear.weight", vec![8, 8], w8x8.clone()),
                ("model.audio_tower.conformer.0.norm_post_attn.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.lconv1d.pre_layer_norm.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.lconv1d.linear_start.linear.weight", vec![16, 8], w16x8.clone()),
                ("model.audio_tower.conformer.0.lconv1d.depthwise_conv1d.weight", vec![8, 1, 5], vec![0.04; 40]),
                ("model.audio_tower.conformer.0.lconv1d.conv_norm.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.lconv1d.linear_end.linear.weight", vec![8, 8], w8x8),
                ("model.audio_tower.conformer.0.feed_forward2.pre_layer_norm.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.feed_forward2.ffw_layer_1.linear.weight", vec![16, 8], w16x8),
                ("model.audio_tower.conformer.0.feed_forward2.ffw_layer_2.linear.weight", vec![8, 16], w8x16),
                ("model.audio_tower.conformer.0.feed_forward2.post_layer_norm.weight", vec![8], ones8.clone()),
                ("model.audio_tower.conformer.0.norm_out.weight", vec![8], ones8),
                ("model.audio_tower.output_proj.weight", vec![10, 8], vec![0.02; 80]),
                ("model.audio_tower.output_proj.bias", vec![10], vec![0.01; 10]),
                ("model.embed_audio.embedding_projection.weight", vec![12, 10], vec![0.03; 120]),
            ],
        )?;

        let store = SafeTensorsStore::open_file(&st_path)?;
        let enc = Gemma4AudioEncoder::from_safetensors(&arch, audio_cfg, &store)?;
        assert_eq!(enc.output_hidden_size(), 12);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pcm = vec![0.1_f32; 1600];
        let span = enc.encode_pcm(&dev, &pcm, [7; 32])?;
        assert_eq!((span.kind, span.hidden_size), (MediaKind::Audio, 12));
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
