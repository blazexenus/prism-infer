use std::path::Path;
use std::sync::Arc;

use prism_engine::runtime::pool::ModelPool;
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind,
    QuantizationMode, ResidencyMode,
};
use sha2::{Digest, Sha256};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub fn write_tiny_qwen3_dir(dir: &Path) -> TestResult {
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
    std::fs::write(dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0_f32; 16];
    let ones_8 = vec![1.0_f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02_f32; 8 * 16];
    let mlp_up = vec![0.02_f32; 32 * 16];
    let mlp_down = vec![0.02_f32; 16 * 32];
    let embed: Vec<f32> = (0..16 * 16)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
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
    std::fs::write(dir.join("model.safetensors"), file_bytes)?;
    Ok(())
}

pub fn load_tiny_pool(
    dir: &Path,
    model_id: &str,
) -> Result<Arc<ModelPool>, Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let st = pool.load_model(
        ModelSpec {
            id: model_id.to_owned(),
            aliases: Vec::new(),
            path: dir.to_string_lossy().into_owned(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::Float,
            kv_cache_dtype: KvCacheDtype::Fp16,
            residency: ResidencyMode::Always,
            max_context_len: 128,
            sla_min_kv_tokens: 128,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        },
        None,
    );
    if st.runtime_status != EngineRuntimeStatus::Ready {
        return Err(format!("model load failed: {}", st.message).into());
    }
    Ok(pool)
}
