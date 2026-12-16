use std::io::Cursor;
use std::sync::Arc;

use base64::Engine as _;
use image::{ImageFormat, Rgb, RgbImage};
use prism_engine::runtime::pool::ModelPool;
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind,
    QuantizationMode, ResidencyMode,
};
use prism_server::adapter::http::{AppState, build_router};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::common::TestResult;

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

#[tokio::test]
async fn router_multimodal_qwen_vl_http_chat_and_anthropic_messages_e2e() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let cfg = r#"{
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
        "rope_scaling": {
            "type": "mrope",
            "mrope_section": [1, 1, 2]
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 112,
            "fullatt_block_indexes": [0]
        }
    }"#;
    std::fs::write(tmp.path().join("config.json"), cfg)?;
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
    std::fs::write(tmp.path().join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed: Vec<f32> = (0..17 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

    let patch_w: Vec<f32> = (0..16 * 3 * 2 * 14 * 14)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.005)
        .collect();
    let v_qkv = vec![0.02f32; 48 * 16];
    let merger_fc1 = vec![0.02f32; 32 * 64];
    let merger_fc2 = vec![0.02f32; 16 * 32];

    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight", vec![17, 16], embed),
        ("model.norm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
        ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
        ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
        ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16.clone()),
        ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
        ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
        ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
        ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up.clone()),
        ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down.clone()),
        ("visual.patch_embed.proj.weight", vec![16, 3, 2, 14, 14], patch_w),
        ("visual.blocks.0.norm1.weight", vec![16], ones_16.clone()),
        ("visual.blocks.0.attn.qkv.weight", vec![48, 16], v_qkv),
        ("visual.blocks.0.attn.proj.weight", vec![16, 16], eye_16),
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
    std::fs::write(tmp.path().join("model.safetensors"), file_bytes)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(
        dev,
        HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            prism_cache_dir: String::new(),
            prism_max_disk_gb: 0,
            ..HardwareConfig::default()
        },
    ));
    let spec = ModelSpec {
        id: "tiny-qwen-vl".to_owned(),
        aliases: Vec::new(),
        path: tmp.path().to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 256,
        sla_min_kv_tokens: 128,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: Some(2),
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let st = pool.load_model(spec, None);
    assert_eq!(st.runtime_status, EngineRuntimeStatus::Ready, "{}", st.message);

    let state = AppState::new(pool, 4, 16, 5_000);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    async fn post_raw(
        addr: std::net::SocketAddr,
        path: &str,
        salt: &str,
        body: &str,
    ) -> Result<String, std::io::Error> {
        let mut s = TcpStream::connect(addr).await?;
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Prism-Cache-Salt: {salt}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).await?;
        let mut out = Vec::new();
        s.read_to_end(&mut out).await?;
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    let red_b64 = encode_solid_png_base64(28, 28, [255, 0, 0])?;
    let blue_b64 = encode_solid_png_base64(28, 28, [0, 0, 255])?;
    let red_uri = png_data_uri(&red_b64);
    let blue_uri = png_data_uri(&blue_b64);

    let oai_red = format!(
        r#"{{"model":"tiny-qwen-vl","messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{{"type":"image_url","image_url":{{"url":"{red_uri}"}}}}]}}],"max_tokens":3,"temperature":0.0}}"#
    );
    let resp_red = post_raw(addr, "/v1/chat/completions", "tenant-mm", &oai_red).await?;
    assert!(resp_red.starts_with("HTTP/1.1 200"), "got: {resp_red}");

    let oai_blue = format!(
        r#"{{"model":"tiny-qwen-vl","messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{{"type":"image_url","image_url":{{"url":"{blue_uri}"}}}}]}}],"max_tokens":3,"temperature":0.0}}"#
    );
    let resp_blue = post_raw(addr, "/v1/chat/completions", "tenant-mm", &oai_blue).await?;
    assert!(resp_blue.starts_with("HTTP/1.1 200"), "got: {resp_blue}");
    assert!(
        resp_blue.contains("\"cached_tokens\":0"),
        "distinct RGB8 image must isolate Radix cache_salt: {resp_blue}"
    );

    let anth_body = format!(
        r#"{{"model":"tiny-qwen-vl","messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{red_b64}"}}}}]}}],"max_tokens":3,"temperature":0.0}}"#
    );
    let resp_anth = post_raw(addr, "/v1/messages", "tenant-mm", &anth_body).await?;
    assert!(resp_anth.starts_with("HTTP/1.1 200"), "got: {resp_anth}");

    let bad_file = r#"{"model":"tiny-qwen-vl","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///etc/passwd"}}]}],"max_tokens":2}"#;
    let resp_bad = post_raw(addr, "/v1/chat/completions", "tenant-mm", bad_file).await?;
    assert!(resp_bad.starts_with("HTTP/1.1 400"), "file:// must fail closed: {resp_bad}");

    server.abort();
    Ok(())
}
