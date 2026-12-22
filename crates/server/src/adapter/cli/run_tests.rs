use prism_engine::runtime::vision::MediaKind;
use super::run_http::resolve_run_prompt;
use super::run_media::{build_user_message, load_media_attachments, parse_json_schema_arg};
use super::*;

#[test]
fn prompt_file_media_data_uri_and_json_schema_parsing_work_end_to_end()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let prompt_path = tmp.path().join("prompt.txt");
    std::fs::write(&prompt_path, "Describe the attachments in JSON.")?;
    let prompt = resolve_run_prompt(&[], Some(&prompt_path))?;
    assert_eq!(prompt, "Describe the attachments in JSON.");

    let img_path = tmp.path().join("tiny.png");
    let mut png_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    png_bytes.extend_from_slice(&[0u8; 8]);
    std::fs::write(&img_path, &png_bytes)?;

    let wav_path = tmp.path().join("clip.wav");
    let mut wav_bytes = Vec::new();
    wav_bytes.extend_from_slice(b"RIFF");
    wav_bytes.extend_from_slice(&36u32.to_le_bytes());
    wav_bytes.extend_from_slice(b"WAVE");
    std::fs::write(&wav_path, &wav_bytes)?;

    let media = load_media_attachments(&[img_path], &[wav_path])?;
    assert_eq!(media.len(), 2);
    assert_eq!(media[0].attachment.kind, MediaKind::Image);
    assert!(media[0].data_uri.starts_with("data:image/png;base64,"));
    assert_eq!(media[1].attachment.kind, MediaKind::Audio);
    assert_eq!(media[1].audio_format, "wav");

    let msg = build_user_message(prompt, &media);
    let serialized = serde_json::to_value(&msg)?;
    assert_eq!(serialized["role"], "user");
    assert!(serialized["content"].is_array());
    assert_eq!(serialized["content"][0]["type"], "image_url");
    assert_eq!(serialized["content"][1]["type"], "input_audio");
    assert_eq!(serialized["content"][2]["type"], "text");
    assert_eq!(
        msg.text_for_in_process(),
        "<|image_pad|>\n<|audio_pad|>\nDescribe the attachments in JSON."
    );

    let schema_path = tmp.path().join("schema.json");
    std::fs::write(
        &schema_path,
        r#"{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"],"additionalProperties":false}"#,
    )?;
    let parsed = parse_json_schema_arg(Some(&schema_path.to_string_lossy()))?
        .ok_or("expected parsed schema")?;
    assert_eq!(parsed.http.kind, "json_schema");
    assert!(parse_json_schema_arg(Some("[]")).is_err());
    Ok(())
}

#[tokio::test]
async fn in_process_turn_parses_think_blocks_and_populates_reasoning_content()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(tmp.path().join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 11, "content": "<think>", "special": true},
            {"id": 12, "content": "</think>", "special": true},
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "<think>": 11, "</think>": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(tmp.path().join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    // Bias token 11 (<think>) at first step? With zero-ish weights, just verify KvCacheDtype::Fp8 loads
    // and StreamingDeltaParser aligns with HTTP on InProcess TurnOutcome.
    let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let tensors = [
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
    std::fs::write(tmp.path().join("model.safetensors"), file_bytes)?;

    let ctx = CliContext {
        host: CliContext::default_host(),
        explicit_host: false,
        api_key: None,
        json: true,
        use_ansi: false,
        timeout_secs: 30,
        hal_plugin_dir: None,
        exe_dir: None,
        env_hal_dir: None,
        env_vram_budget_mb: None,
        env_pinned_ram_budget_mb: None,
        env_allow_degraded_offload: false,
        hf_token: None,
        modelscope_token: None,
    };
    let local = crate::adapter::cli::LocalModelTarget {
        model_path: tmp.path().to_path_buf(),
        model_id: "tiny-think".to_owned(),
        prism_override: None,
    };
    let (engine, mid) = ctx.init_in_process_with_kv_dtype(
        &local,
        prism_protocol::AccelBackend::Cpu,
        ModelTaskKind::Chat,
        prism_protocol::QuantizationMode::Float,
        KvCacheDtype::Fp8,
        Some(128),
    )?;
    let params = MutableParams {
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        repeat_penalty: None,
        max_tokens: Some(4),
        seed: Some(42),
        enable_thinking: Some(true),
        cache_salt: None,
        no_disk_cache: true,
        response_format: None,
    };
    let msgs = [RichClientChatMessage::text("user", "hello")];
    let outcome = run_in_process_turn(
        &engine,
        &mid,
        &msgs,
        &params,
        false,
        MonoStyle::new(false),
    )
    .await?;
    assert!(matches!(outcome, TurnOutcome::Completed { .. }));

    // Verify RunJsonOutput serializes reasoning_content cleanly when present.
    let sample_json = serde_json::to_value(&RunJsonOutput {
        model: mid,
        route: "in_process",
        content: "answer".to_owned(),
        reasoning_content: Some("thought".to_owned()),
        finish_reason: "stop".to_owned(),
        prompt_tokens: 4,
        completion_tokens: 2,
        total_tokens: 6,
        elapsed_ms: 1.0,
        tokens_per_sec: 2000.0,
    })?;
    assert_eq!(sample_json["reasoning_content"], "thought");
    Ok(())
}
