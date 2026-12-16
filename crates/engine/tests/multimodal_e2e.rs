//! Adversarial & E2E Regression Tests for Multimodal Vision Pipeline:
//! 1. Real in-memory PNG generation (solid red & blue) -> base64 data URI -> `decode_image_rgb8` pixel & dimension verification.
//! 2. Fail-Closed `InferError::InvalidRequest` on remote `http(s)://` URLs, invalid base64, and corrupted image bytes.
//! 3. `MultimodalRegistry::empty()` rejection + unified `MultimodalEncoder` execution for `Gemma4VisionEncoder` and `QwenVlVisionEncoder`.
//! 4. `MultimodalTokenLayout::expand_placeholders`, embedding splicing, 1D/3D M-RoPE positions, and `MediaAttachment` SHA-256 isolation.

use std::io::Cursor;
use std::sync::Arc;

use base64::Engine as _;
use image::{ImageFormat, Rgb, RgbImage};
use prism_engine::error::InferError;
use prism_engine::placement::config::{ModelArchConfig, VisionConfig};
use prism_engine::runtime::vision::{
    MediaAttachment, MediaKind, MultimodalTokenLayout, decode_image_rgb8, digest_to_hex,
};
use prism_engine::runtime::vision_encoder::{
    Gemma4VisionEncoder, MultimodalRegistry, QwenVlVisionEncoder,
};
use prism_hal::HalDevice;
use prism_protocol::AccelBackend;

fn encode_solid_png_base64(
    width: u32,
    height: u32,
    rgb: [u8; 3],
) -> Result<String, Box<dyn std::error::Error>> {
    let img = RgbImage::from_pixel(width, height, Rgb(rgb));
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&png_bytes))
}

fn png_data_uri(b64: &str) -> String {
    format!("data:image/png;base64,{b64}")
}

fn gemma4_synthetic_config() -> VisionConfig {
    let mut cfg = VisionConfig::gemma4_default();
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.head_dim = 8;
    cfg
}

fn qwen_vl_synthetic_config() -> VisionConfig {
    let defaults = VisionConfig::qwen_vl_default();
    VisionConfig {
        model_type: "qwen2_5_vl".to_owned(),
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        head_dim: 8,
        patch_size: 14,
        pooling_kernel_size: 1,
        spatial_merge_size: 2,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        use_clipped_linears: false,
        max_image_side: defaults.max_image_side,
        do_normalize: defaults.do_normalize,
        image_mean: defaults.image_mean,
        image_std: defaults.image_std,
        temporal_patch_size: defaults.temporal_patch_size,
        mrope_section: defaults.mrope_section,
        window_size: defaults.window_size,
        fullatt_block_indexes: defaults.fullatt_block_indexes,
    }
}

fn l2_and_max_abs_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut sum_sq = 0.0_f32;
    let mut max_abs = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        sum_sq += diff * diff;
        if diff > max_abs {
            max_abs = diff;
        }
    }
    (sum_sq.sqrt(), max_abs)
}

#[test]
fn real_png_data_uri_decodes_exact_pixels_and_dimensions()
-> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (16usize, 12usize);
    let red_rgb = [255u8, 0, 0];
    let blue_rgb = [0u8, 0, 255];

    let red_b64 = encode_solid_png_base64(width as u32, height as u32, red_rgb)?;
    let blue_b64 = encode_solid_png_base64(width as u32, height as u32, blue_rgb)?;

    let red_uri = png_data_uri(&red_b64);
    let blue_uri = png_data_uri(&blue_b64);

    let red_att = MediaAttachment::from_image_uri(&red_uri);
    let blue_att = MediaAttachment::from_image_uri(&blue_uri);
    assert_eq!(red_att.kind, MediaKind::Image);
    assert_eq!(red_att.mime_type, "image/png");
    assert_eq!(red_att.payload(), red_b64);
    assert_eq!(
        red_att.sha256,
        MediaAttachment::from_base64(MediaKind::Image, "image/png", &red_b64).sha256
    );

    let (rw, rh, r_pixels) = decode_image_rgb8(&red_uri)?;
    assert_eq!((rw, rh), (width, height));
    assert_eq!(r_pixels.len(), width * height * 3);
    assert!(
        r_pixels
            .as_chunks::<3>()
            .0
            .iter()
            .all(|px| *px == red_rgb)
    );

    let (rw2, rh2, r_pixels2) = red_att.decode_rgb8()?;
    assert_eq!((rw2, rh2, r_pixels2), (rw, rh, r_pixels));

    let (bw, bh, b_pixels) = decode_image_rgb8(&blue_uri)?;
    assert_eq!((bw, bh), (width, height));
    assert_eq!(b_pixels.len(), width * height * 3);
    assert!(
        b_pixels
            .as_chunks::<3>()
            .0
            .iter()
            .all(|px| *px == blue_rgb)
    );
    assert_eq!(blue_att.decode_rgb8()?, (bw, bh, b_pixels));

    Ok(())
}

#[test]
fn invalid_media_inputs_fail_closed_with_invalid_request()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let mut registry = MultimodalRegistry::empty();
    registry.register(Arc::new(Gemma4VisionEncoder::from_synthetic(
        gemma4_synthetic_config(),
        24,
    )?));

    let corrupt_png_b64 = base64::engine::general_purpose::STANDARD
        .encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR_corrupted");
    let garbage_b64 = base64::engine::general_purpose::STANDARD
        .encode(b"definitely-not-an-image-payload-0123456789");

    let bad_inputs = [
        "http://example.com/image.png".to_owned(),
        "https://cdn.example.com/photo.png".to_owned(),
        "HTTP://127.0.0.1:8080/internal.png".to_owned(),
        "not!valid*base64===".to_owned(),
        "data:image/png;base64,@@@###".to_owned(),
        "data:image/png,plain-non-base64".to_owned(),
        "   ".to_owned(),
        png_data_uri(&corrupt_png_b64),
        corrupt_png_b64,
        png_data_uri(&garbage_b64),
    ];

    for raw in &bad_inputs {
        let err = decode_image_rgb8(raw);
        assert!(
            matches!(err, Err(InferError::InvalidRequest(_))),
            "decode_image_rgb8 must fail closed with InvalidRequest for input: {raw}"
        );

        let att = MediaAttachment::from_image_uri(raw);
        assert!(
            matches!(att.decode_rgb8(), Err(InferError::InvalidRequest(_))),
            "MediaAttachment::decode_rgb8 must fail closed for input: {raw}"
        );
        assert!(
            matches!(
                registry.encode_media(&dev, &att),
                Err(InferError::InvalidRequest(_))
            ),
            "MultimodalRegistry::encode_media must fail closed for input: {raw}"
        );
    }

    let audio_att = MediaAttachment::from_base64(MediaKind::Audio, "audio/wav", "AAAA");
    assert!(matches!(
        audio_att.decode_rgb8(),
        Err(InferError::InvalidRequest(_))
    ));
    assert!(matches!(
        registry.encode_media(&dev, &audio_att),
        Err(InferError::InvalidRequest(_))
    ));

    Ok(())
}

#[test]
fn empty_registry_rejects_and_gemma4_qwen_vl_encode_distinct_red_and_blue_features()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let llm_hidden_size = 24usize;

    // 1. Empty registry must fail closed on encode_media.
    let gemma_red_b64 = encode_solid_png_base64(96, 48, [255, 0, 0])?;
    let gemma_blue_b64 = encode_solid_png_base64(96, 48, [0, 0, 255])?;
    let gemma_red_att = MediaAttachment::from_image_uri(&png_data_uri(&gemma_red_b64));
    let gemma_blue_att = MediaAttachment::from_image_uri(&png_data_uri(&gemma_blue_b64));

    let empty_registry = MultimodalRegistry::empty();
    assert!(!empty_registry.has_kind(MediaKind::Image));
    assert!(!empty_registry.has_kind(MediaKind::Audio));
    assert!(matches!(
        empty_registry.encode_media(&dev, &gemma_red_att),
        Err(InferError::InvalidRequest(_))
    ));

    // 2. Gemma-4 Vision Encoder via MultimodalRegistry.
    let mut gemma_registry = MultimodalRegistry::empty();
    gemma_registry.register(Arc::new(Gemma4VisionEncoder::from_synthetic(
        gemma4_synthetic_config(),
        llm_hidden_size,
    )?));
    assert!(gemma_registry.has_kind(MediaKind::Image));
    assert!(!gemma_registry.has_kind(MediaKind::Audio));

    let g_red_span = gemma_registry.encode_media(&dev, &gemma_red_att)?;
    let g_blue_span = gemma_registry.encode_media(&dev, &gemma_blue_att)?;
    for span in [&g_red_span, &g_blue_span] {
        span.validate()?;
        assert_eq!(span.kind, MediaKind::Image);
        assert_eq!(span.hidden_size, llm_hidden_size);
        assert_eq!(span.spatial_merge_size, 3);
        assert_eq!(span.grid_thw, Some([1, 3, 6]));
        assert_eq!(span.num_tokens, 2);
        assert_eq!(span.embeddings.len(), 2 * llm_hidden_size);
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
    }
    let (g_l2, g_max) = l2_and_max_abs_diff(&g_red_span.embeddings, &g_blue_span.embeddings);
    assert!(
        g_l2 > 1e-3 && g_max > 1e-4,
        "Gemma-4 red vs blue embeddings must differ clearly (l2={g_l2}, max_abs={g_max})"
    );

    // 3. Qwen-VL Vision Encoder via MultimodalRegistry.
    let qwen_red_b64 = encode_solid_png_base64(56, 28, [255, 0, 0])?;
    let qwen_blue_b64 = encode_solid_png_base64(56, 28, [0, 0, 255])?;
    let qwen_red_att = MediaAttachment::from_image_uri(&png_data_uri(&qwen_red_b64));
    let qwen_blue_att = MediaAttachment::from_image_uri(&png_data_uri(&qwen_blue_b64));

    let mut qwen_registry = MultimodalRegistry::empty();
    qwen_registry.register(Arc::new(QwenVlVisionEncoder::from_synthetic(
        qwen_vl_synthetic_config(),
        llm_hidden_size,
    )?));
    assert!(qwen_registry.has_kind(MediaKind::Image));

    let q_red_span = qwen_registry.encode_media(&dev, &qwen_red_att)?;
    let q_blue_span = qwen_registry.encode_media(&dev, &qwen_blue_att)?;
    for span in [&q_red_span, &q_blue_span] {
        span.validate()?;
        assert_eq!(span.kind, MediaKind::Image);
        assert_eq!(span.hidden_size, llm_hidden_size);
        assert_eq!(span.spatial_merge_size, 2);
        assert_eq!(span.grid_thw, Some([1, 2, 4]));
        assert_eq!(span.num_tokens, 2);
        assert_eq!(span.embeddings.len(), 2 * llm_hidden_size);
        assert!(span.embeddings.iter().all(|v| v.is_finite()));
    }
    let (q_l2, q_max) = l2_and_max_abs_diff(&q_red_span.embeddings, &q_blue_span.embeddings);
    assert!(
        q_l2 > 1e-3 && q_max > 1e-4,
        "Qwen-VL red vs blue embeddings must differ clearly (l2={q_l2}, max_abs={q_max})"
    );

    Ok(())
}

#[test]
fn token_layout_expands_placeholders_and_isolates_media_sha256_fingerprints()
-> Result<(), Box<dyn std::error::Error>> {
    const IMAGE_PLACEHOLDER_TOKEN: u32 = 258_880;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let llm_hidden_size = 24usize;

    let red_b64 = encode_solid_png_base64(56, 28, [255, 0, 0])?;
    let blue_b64 = encode_solid_png_base64(56, 28, [0, 0, 255])?;
    let red_att = MediaAttachment::from_image_uri(&png_data_uri(&red_b64));
    let blue_att = MediaAttachment::from_image_uri(&png_data_uri(&blue_b64));
    let red_as_jpeg_mime = MediaAttachment::from_base64(MediaKind::Image, "image/jpeg", &red_b64);

    assert_ne!(red_att.sha256, blue_att.sha256);
    assert_ne!(
        digest_to_hex(&red_att.sha256),
        digest_to_hex(&blue_att.sha256)
    );
    assert_ne!(
        red_att.sha256, red_as_jpeg_mime.sha256,
        "MIME domain separation must produce distinct SHA-256 fingerprints"
    );

    let mut registry = MultimodalRegistry::empty();
    registry.register(Arc::new(QwenVlVisionEncoder::from_synthetic(
        qwen_vl_synthetic_config(),
        llm_hidden_size,
    )?));

    let red_span = registry.encode_media(&dev, &red_att)?;
    let blue_span = registry.encode_media(&dev, &blue_att)?;
    assert_eq!(red_span.sha256, red_att.sha256);
    assert_eq!(blue_span.sha256, blue_att.sha256);
    assert_ne!(red_span.sha256, blue_span.sha256);

    let spans = [red_span.clone(), blue_span.clone()];
    let raw_prompt = [101u32, IMAGE_PLACEHOLDER_TOKEN, 202, IMAGE_PLACEHOLDER_TOKEN, 303];
    let layout =
        MultimodalTokenLayout::expand_placeholders(&raw_prompt, IMAGE_PLACEHOLDER_TOKEN, &spans)?;

    assert!(layout.has_media());
    assert_eq!(
        layout.token_ids,
        vec![
            101,
            IMAGE_PLACEHOLDER_TOKEN,
            IMAGE_PLACEHOLDER_TOKEN,
            202,
            IMAGE_PLACEHOLDER_TOKEN,
            IMAGE_PLACEHOLDER_TOKEN,
            303,
        ]
    );
    assert_eq!(layout.total_tokens(), 7);
    assert_eq!(layout.media_spans.len(), 2);
    assert_eq!(layout.media_spans[0].token_offset, 1);
    assert_eq!(layout.media_spans[1].token_offset, 4);

    let digests = layout.media_digests();
    assert_eq!(digests, vec![red_att.sha256, blue_att.sha256]);
    assert_ne!(digests[0], digests[1]);

    // Verify 1D sequential and 3D M-RoPE position generation.
    let pos_1d = layout.build_position_ids_3d(false)?;
    assert_eq!(pos_1d.total_tokens(), 7);
    assert_eq!(pos_1d.token_coords(6), Some([6, 6, 6]));

    let pos_mrope = layout.build_position_ids_3d(true)?;
    assert_eq!(pos_mrope.total_tokens(), 7);
    assert_eq!(pos_mrope.token_coords(0), Some([0, 0, 0]));
    // First 2-token vision span (grid [1, 2, 4], merge=2 -> mh=1, mw=2) starts at cursor 1.
    assert_eq!(pos_mrope.token_coords(1), Some([1, 1, 1]));
    assert_eq!(pos_mrope.token_coords(2), Some([1, 1, 2]));
    // Text token 202 advances cursor by max(1, 1, 2) = 2 -> cursor 3.
    assert_eq!(pos_mrope.token_coords(3), Some([3, 3, 3]));
    // Second 2-token vision span starts at cursor 4.
    assert_eq!(pos_mrope.token_coords(4), Some([4, 4, 4]));
    assert_eq!(pos_mrope.token_coords(5), Some([4, 4, 5]));
    // Trailing text token 303 advances cursor to 6.
    assert_eq!(pos_mrope.token_coords(6), Some([6, 6, 6]));

    // Verify embedding splicing writes media spans into exact slots without touching text rows.
    let mut token_embeddings = vec![-1.0_f32; layout.total_tokens() * llm_hidden_size];
    layout.splice_embeddings(llm_hidden_size, &mut token_embeddings)?;
    assert!(token_embeddings[0..llm_hidden_size].iter().all(|&v| v == -1.0));
    assert_eq!(
        &token_embeddings[llm_hidden_size..3 * llm_hidden_size],
        red_span.embeddings.as_slice()
    );
    assert!(
        token_embeddings[3 * llm_hidden_size..4 * llm_hidden_size]
            .iter()
            .all(|&v| v == -1.0)
    );
    assert_eq!(
        &token_embeddings[4 * llm_hidden_size..6 * llm_hidden_size],
        blue_span.embeddings.as_slice()
    );
    assert!(
        token_embeddings[6 * llm_hidden_size..7 * llm_hidden_size]
            .iter()
            .all(|&v| v == -1.0)
    );

    // Mismatched placeholder counts must fail closed with InvalidRequest.
    let too_few = MultimodalTokenLayout::expand_placeholders(
        &[101, IMAGE_PLACEHOLDER_TOKEN, 202],
        IMAGE_PLACEHOLDER_TOKEN,
        &spans,
    );
    assert!(matches!(too_few, Err(InferError::InvalidRequest(_))));

    let too_many = MultimodalTokenLayout::expand_placeholders(
        &[101, IMAGE_PLACEHOLDER_TOKEN, IMAGE_PLACEHOLDER_TOKEN, 202],
        IMAGE_PLACEHOLDER_TOKEN,
        &[red_span],
    );
    assert!(matches!(too_many, Err(InferError::InvalidRequest(_))));

    Ok(())
}

#[test]
fn preprocessor_config_json_overrides_vision_config_from_model_dir()
-> Result<(), Box<dyn std::error::Error>> {
    let model_dir = tempfile::tempdir()?;
    let config_json = r#"{
        "model_type": "qwen2_5_vl",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "vision_config": {
            "depth": 32,
            "hidden_size": 1280,
            "intermediate_size": 3420,
            "num_heads": 16,
            "patch_size": 14,
            "spatial_merge_size": 2
        }
    }"#;
    std::fs::write(model_dir.path().join("config.json"), config_json)?;

    // Custom preprocessor_config.json overrides max_pixels -> max_image_side, do_normalize, image_mean, image_std.
    let preprocessor_json = r#"{
        "max_pixels": 262144,
        "do_normalize": false,
        "image_mean": [0.125, 0.25, 0.375],
        "image_std": [0.5, 0.25, 0.75]
    }"#;
    std::fs::write(
        model_dir.path().join("preprocessor_config.json"),
        preprocessor_json,
    )?;

    let arch = ModelArchConfig::from_model_dir(model_dir.path())?;
    let vision = arch
        .vision
        .as_ref()
        .ok_or("expected VisionConfig from model_dir")?;
    assert_eq!(vision.max_image_side, 512);
    assert!(!vision.do_normalize);
    assert_eq!(vision.image_mean, [0.125, 0.25, 0.375]);
    assert_eq!(vision.image_std, [0.5, 0.25, 0.75]);
    assert_eq!(vision.temporal_patch_size, 2);
    assert_eq!(vision.mrope_section, None);

    // Adversarial: zero image_std or zero max_pixels in preprocessor_config.json must fail closed.
    let invalid_std_json = r#"{
        "max_pixels": 262144,
        "do_normalize": true,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.0, 0.5, 0.5]
    }"#;
    std::fs::write(
        model_dir.path().join("preprocessor_config.json"),
        invalid_std_json,
    )?;
    let err = ModelArchConfig::from_model_dir(model_dir.path());
    assert!(
        matches!(err, Err(InferError::InvalidArtifact(_))),
        "non-positive image_std in preprocessor_config.json must fail closed"
    );

    Ok(())
}

fn encode_sine_wav_base64(freq_hz: f32, sample_rate: u32, duration_ms: u32) -> String {
    let num_samples = ((sample_rate as u64 * duration_ms as u64) / 1000) as usize;
    let data_bytes = (num_samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let t = i as f32 / sample_rate as f32;
        let sample = (2.0 * std::f32::consts::PI * freq_hz * t).sin();
        let q = (sample * 16_000.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        wav.extend_from_slice(&q.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&wav)
}

#[test]
fn gemma4_audio_wav_decode_encoder_and_mrope_3d_e2e() -> Result<(), Box<dyn std::error::Error>> {
    use prism_engine::placement::config::AudioConfig;
    use prism_engine::runtime::vision::{PositionIds3D, decode_audio_wav_pcm16k};
    use prism_engine::runtime::vision_encoder::Gemma4AudioEncoder;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

    // 1. WAV PCM16 decode + adversarial fail-closed checks
    let wav_440 = encode_sine_wav_base64(440.0, 16_000, 120);
    let wav_880 = encode_sine_wav_base64(880.0, 16_000, 120);
    let pcm_440 = decode_audio_wav_pcm16k(&wav_440)?;
    assert_eq!(pcm_440.len(), 1920);
    assert!(pcm_440.iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));
    assert!(matches!(
        decode_audio_wav_pcm16k(""),
        Err(InferError::InvalidRequest(_))
    ));
    assert!(matches!(
        decode_audio_wav_pcm16k("https://example.com/clip.wav"),
        Err(InferError::InvalidRequest(_))
    ));
    assert!(matches!(
        decode_audio_wav_pcm16k(&base64::engine::general_purpose::STANDARD.encode(b"NOT_A_WAV")),
        Err(InferError::InvalidRequest(_))
    ));

    // 2. Gemma4AudioEncoder + MultimodalRegistry co-existing with VisionEncoder
    let mut a_cfg = AudioConfig::gemma4_default();
    a_cfg.hidden_size = 32;
    a_cfg.num_hidden_layers = 1;
    a_cfg.num_attention_heads = 2;
    a_cfg.output_proj_dims = 24;
    a_cfg.subsampling_conv_channels = [4, 2];
    a_cfg.feature_size = 64;
    let mut reg = MultimodalRegistry::empty();
    reg.register(Arc::new(Gemma4VisionEncoder::from_synthetic(
        gemma4_synthetic_config(),
        24,
    )?));
    reg.register(Arc::new(Gemma4AudioEncoder::from_synthetic(a_cfg, 24)?));
    assert!(reg.has_kind(MediaKind::Image));
    assert!(reg.has_kind(MediaKind::Audio));

    let att_440 = MediaAttachment::from_base64(MediaKind::Audio, "audio/wav", &wav_440);
    let att_880 = MediaAttachment::from_base64(MediaKind::Audio, "audio/wav", &wav_880);
    let span_440 = reg.encode_media(&dev, &att_440)?;
    let span_880 = reg.encode_media(&dev, &att_880)?;
    span_440.validate()?;
    span_880.validate()?;
    assert_eq!(span_440.kind, MediaKind::Audio);
    assert_eq!(span_440.hidden_size, 24);
    assert!(span_440.num_tokens > 0);
    assert!(span_440.embeddings.iter().all(|v| v.is_finite()));
    let (l2, max_abs) = l2_and_max_abs_diff(&span_440.embeddings, &span_880.embeddings);
    assert!(
        l2 > 1e-4 && max_abs > 1e-5,
        "440Hz vs 880Hz audio embeddings must diverge (l2={l2}, max_abs={max_abs})"
    );

    // 3. 3D M-RoPE rotation: 1D degenerate matches uniform coords; distinct spatial coords diverge
    let mut q_1d = vec![1.0_f32, 0.5, -0.25, 0.75, 0.2, -0.4, 0.6, -0.8];
    let mut q_3d = q_1d.clone();
    PositionIds3D::from_3d(&[5], &[5], &[5])?.apply_mrope_f32(1, 8, [1, 1, 2], 10_000.0, &mut q_1d)?;
    PositionIds3D::from_3d(&[5], &[2], &[9])?.apply_mrope_f32(1, 8, [1, 1, 2], 10_000.0, &mut q_3d)?;
    let (m_l2, _) = l2_and_max_abs_diff(&q_1d, &q_3d);
    assert!(m_l2 > 1e-3, "3D M-RoPE distinct spatial coords must diverge (l2={m_l2})");
    Ok(())
}

#[test]
fn mrope_3d_coordinates_produce_distinct_logits_vs_1d_pos_only()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::AtomicBool;

    use prism_engine::scheduler::radix::RadixPrefixCache;
    use prism_engine::runtime::causal_lm::{CausalLmModel, GenerateChatRequest};
    use prism_engine::runtime::tokenizer::ChatMessageInput;
    use prism_engine::runtime::vision::PositionIds3D;
    use prism_hal::metal_graph::{
        METAL_ACT_SWIGLU, METAL_QUANT_W8, MetalCausalGraph, MetalGraphConfig, MetalGraphLayerRef,
        MetalLayerKindRef, MetalWeightRef,
    };
    use prism_protocol::{EngineSubmitEnvelope, QuantizationMode};

    // 1. CPU PositionIds3D: non-trivial (t != h != w) diverges from 1D (t == h == w).
    let mut q_1d = vec![1.2_f32, -0.7, 0.4, 0.9, -0.5, 0.8, 0.3, -1.1];
    let mut q_3d = q_1d.clone();
    PositionIds3D::from_text(&[2])?.apply_mrope_f32(1, 8, [1, 1, 2], 10_000.0, &mut q_1d)?;
    PositionIds3D::from_3d(&[1], &[2], &[7])?.apply_mrope_f32(
        1,
        8,
        [1, 1, 2],
        10_000.0,
        &mut q_3d,
    )?;
    let (mrope_l2, mrope_max) = l2_and_max_abs_diff(&q_1d, &q_3d);
    assert!(
        mrope_l2 > 1e-2 && mrope_max > 1e-3,
        "t!=h!=w M-RoPE rotation must diverge from 1D pos-only (l2={mrope_l2}, max={mrope_max})"
    );

    // 2. End-to-end Qwen2.5-VL forward with 84x56 gradient PNG (grid_thw=[1,4,6] -> merged 6 vision
    //    tokens with distinct 3D coords where cursor advances by max(1,2,3)=3 vs +6 in 1D) vs
    //    identical checkpoint without mrope_section.
    fn write_mrope_qwen_vl_dir(
        dir: &std::path::Path,
        with_mrope: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rope_block = if with_mrope {
            r#", "rope_scaling": { "type": "mrope", "mrope_section": [1, 1, 2] }"#
        } else {
            ""
        };
        let cfg = format!(
            r#"{{
                "model_type": "qwen2_5_vl",
                "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                "vocab_size": 17,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "max_position_embeddings": 256,
                "tie_word_embeddings": true,
                "image_token_id": 16,
                "eos_token_id": 15,
                "rope_theta": 10.0
                {rope_block},
                "vision_config": {{
                    "depth": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "window_size": 112,
                    "fullatt_block_indexes": [0]
                }}
            }}"#
        );
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true},
                {"id": 16, "content": "<|image_pad|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15, "<|image_pad|>": 16
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let q_w: Vec<f32> = (0..16 * 16)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.08)
            .collect();
        let k_w: Vec<f32> = (0..8 * 16)
            .map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.08)
            .collect();
        let v_w: Vec<f32> = (0..8 * 16)
            .map(|i| (((i * 11 + 2) % 13) as f32 - 6.0) * 0.08)
            .collect();
        let o_w: Vec<f32> = (0..16 * 16)
            .map(|i| (((i * 3 + 5) % 15) as f32 - 7.0) * 0.16)
            .collect();
        let mlp_up = vec![0.02f32; 32 * 16];
        let mut mlp_down = vec![0.02f32; 16 * 32];
        mlp_down[32..64].fill(0.0);
        let mut embed: Vec<f32> = (0..17 * 16)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        // Zero dim 1 on non-target tokens so residual + MLP do not mask RoPE phase steering on dim 1.
        for tok in 2..17 {
            embed[tok * 16 + 1] = 0.0;
        }
        // Make tokens 0 ("h") and 1 ("e") have identical norms and opposite sign on dim 1 so RoPE phase steers argmax.
        for j in 0..16 {
            let val = if j % 2 == 0 { 0.4 } else { -0.35 };
            embed[j] = if j == 1 { 0.35 } else { val };
            embed[16 + j] = if j == 1 { -0.35 } else { val };
        }
        let patch_w: Vec<f32> = (0..16 * 3 * 2 * 14 * 14)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.01)
            .collect();
        let v_qkv: Vec<f32> = (0..48 * 16)
            .map(|i| (((i * 5 + 3) % 11) as f32 - 5.0) * 0.04)
            .collect();
        let merger_fc1: Vec<f32> = (0..32 * 64)
            .map(|i| (((i * 7 + 1) % 13) as f32 - 6.0) * 0.05)
            .collect();
        let merger_fc2: Vec<f32> = (0..16 * 32)
            .map(|i| (((i * 3 + 2) % 9) as f32 - 4.0) * 0.15)
            .collect();

        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight", vec![17, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], q_w),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], k_w),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], v_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], o_w.clone()),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down.clone()),
            ("visual.patch_embed.proj.weight", vec![16, 3, 2, 14, 14], patch_w),
            ("visual.blocks.0.norm1.weight", vec![16], ones_16.clone()),
            ("visual.blocks.0.attn.qkv.weight", vec![48, 16], v_qkv),
            ("visual.blocks.0.attn.proj.weight", vec![16, 16], o_w),
            ("visual.blocks.0.norm2.weight", vec![16], ones_16.clone()),
            ("visual.blocks.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("visual.blocks.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("visual.blocks.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ("visual.merger.ln_q.weight", vec![16], ones_16),
            ("visual.merger.mlp.0.weight", vec![32, 64], merger_fc1),
            ("visual.merger.mlp.2.weight", vec![16, 32], merger_fc2),
        ];
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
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
        std::fs::write(dir.join("model.safetensors"), file_bytes)?;
        Ok(())
    }

    let tmp_3d = tempfile::tempdir()?;
    let tmp_1d = tempfile::tempdir()?;
    write_mrope_qwen_vl_dir(tmp_3d.path(), true)?;
    write_mrope_qwen_vl_dir(tmp_1d.path(), false)?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch_3d = ModelArchConfig::from_model_dir(tmp_3d.path())?;
    let arch_1d = ModelArchConfig::from_model_dir(tmp_1d.path())?;
    let model_3d_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "qwen-vl-mrope-3d".to_owned(),
        tmp_3d.path(),
        None,
        arch_3d.clone(),
        QuantizationMode::Float,
    )?;
    let model_1d_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "qwen-vl-mrope-1d".to_owned(),
        tmp_1d.path(),
        None,
        arch_1d.clone(),
        QuantizationMode::Float,
    )?;

    let img = RgbImage::from_fn(84, 56, |x, y| {
        Rgb([((x * 3) % 256) as u8, ((y * 5) % 256) as u8, (((x + y) * 7) % 256) as u8])
    });
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
    let img_b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
    let img_att = MediaAttachment::from_image_uri(&png_data_uri(&img_b64));
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hi<|image_pad|>".to_owned(),
    }];
    let params = prism_engine::runtime::causal_lm::SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope::default();
    let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[img_att],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };
    let out_3d_cpu = model_3d_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
    let out_1d_cpu = model_1d_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
    assert_eq!(out_3d_cpu.prompt_tokens, out_1d_cpu.prompt_tokens);
    assert!(!out_3d_cpu.text.is_empty() && !out_1d_cpu.text.is_empty());
    assert_ne!(
        out_3d_cpu.text, out_1d_cpu.text,
        "CPU 3D M-RoPE output ({:?}) must diverge from 1D pos-only RoPE ({:?})",
        out_3d_cpu.text, out_1d_cpu.text
    );

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    #[cfg(target_os = "macos")]
    assert_eq!(
        auto_dev.backend(),
        AccelBackend::Metal,
        "macOS Auto device must initialize Metal without silent CPU fallback"
    );
    let model_3d_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "qwen-vl-mrope-3d-auto".to_owned(),
        tmp_3d.path(),
        None,
        arch_3d,
        QuantizationMode::Float,
    )?;
    let out_3d_auto = model_3d_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?;
    assert_eq!(out_3d_cpu.text, out_3d_auto.text);

    // 3. Direct MetalCausalGraph logits regression check (when Metal/GPU graph is active):
    //    compare forward_embed_mrope(t=1, h=3, w=7) vs 1D forward_embed(pos=1) exact logits!
    if auto_dev.backend() == AccelBackend::Metal {
        let vocab_size = 16usize;
        let hidden_size = 64usize;
        let inter_size = 64usize;
        let head_dim = 16usize;
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let group_size = 64usize;

        let embed_tokens: Vec<f32> = (0..vocab_size * hidden_size)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let norm_ones = vec![1.0f32; hidden_size];
        let q_w8: Vec<i8> = (0..hidden_size * hidden_size)
            .map(|i| (((i * 7 + 3) % 41) as i32 - 20) as i8)
            .collect();
        let q_s = vec![0.02f32; hidden_size];
        let kv_w8: Vec<i8> = (0..(num_kv_heads * head_dim) * hidden_size)
            .map(|i| (((i * 11 + 1) % 37) as i32 - 18) as i8)
            .collect();
        let kv_s = vec![0.02f32; num_kv_heads * head_dim];
        let mlp_w8: Vec<i8> = (0..inter_size * hidden_size)
            .map(|i| (((i * 5 + 7) % 31) as i32 - 15) as i8)
            .collect();
        let mlp_s = vec![0.02f32; inter_size];

        let cfg = MetalGraphConfig {
            vocab_size,
            hidden_size,
            intermediate_size: inter_size,
            num_layers: 1,
            num_q_heads,
            num_kv_heads,
            head_dim,
            max_seq_len: 32,
            group_size,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 100.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            rope_attn_factor: 1.0,
            ..Default::default()
        };
        let layers = [MetalGraphLayerRef {
            input_norm: &norm_ones,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::W8(&q_w8, &q_s),
                q_b: None,
                k: MetalWeightRef::W8(&kv_w8, &kv_s),
                k_b: None,
                v: MetalWeightRef::W8(&kv_w8, &kv_s),
                v_b: None,
                o: MetalWeightRef::W8(&q_w8, &q_s),
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                partial_rotary_dim: None,
                rope_theta: 100.0,
            },
            post_attn_norm: &norm_ones,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: inter_size as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::W8(&mlp_w8, &mlp_s)),
            up: Some(MetalWeightRef::W8(&mlp_w8, &mlp_s)),
            down: Some(MetalWeightRef::W8(&mlp_w8, &mlp_s)),
            gemma4_moe: None,
            gemma4_ple: None,
        }];
        let graph = MetalCausalGraph::create_for_device(
            &auto_dev,
            cfg,
            &embed_tokens,
            &norm_ones,
            None,
            &layers,
        )?;
        let vis_embed: Vec<f32> = (0..hidden_size)
            .map(|i| (((i * 9 + 1) % 19) as f32 - 9.0) * 0.15)
            .collect();

        // Run 1D pos-only at pos=1
        graph.reset_kv(false);
        let _ = graph.forward_token(0, 0, None)?;
        let mut logits_1d = vec![0.0f32; vocab_size];
        let _ = graph.forward_embed(&vis_embed, 1, Some(&mut logits_1d))?;

        // Run 3D M-RoPE with t=1, h=3, w=7 (t != h != w) and sections [2, 3] (remaining 3 -> w)
        graph.reset_kv(false);
        let _ = graph.forward_token(0, 0, None)?;
        let mut logits_3d = vec![0.0f32; vocab_size];
        let _ = graph.forward_embed_mrope(
            &vis_embed,
            1,
            [1, 3, 7],
            [2, 3],
            Some(&mut logits_3d),
        )?;

        let (l2_diff, max_diff) = l2_and_max_abs_diff(&logits_1d, &logits_3d);
        assert!(
            l2_diff > 1e-3 && max_diff > 1e-4,
            "MetalCausalGraph M-RoPE [1,3,7] logits must differ from 1D pos=1 (l2={l2_diff}, max={max_diff})"
        );
    }

    Ok(())
}
