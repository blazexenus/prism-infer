//! Synthetic model builders and helpers for Wave 4 paged KV, batching, async decode, and GDN tests.

use std::path::Path;

use prism_engine::placement::config::ModelArchConfig;
use prism_engine::runtime::causal_lm::CausalLmModel;
use prism_hal::HalDevice;
use prism_protocol::{KvCacheDtype, ModelSpec, QuantizationMode};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub const EOS_TOKEN_ID: u32 = 31;

pub fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * scale / 14.0)
        .collect()
}

pub fn make_vocab_embeddings(vocab: usize, hidden: usize, seed: usize) -> Vec<f32> {
    let mut embed = vec![0.0f32; vocab * hidden];
    for tok in 0..vocab {
        for dim in 0..hidden {
            let phase = ((tok * 7 + dim * 3 + seed) % 13) as f32 - 6.0;
            let base = if tok >= 27 {
                -0.08 + phase * 0.002
            } else {
                let cluster = if (dim % 4) == (tok % 4) { 0.06 } else { -0.01 };
                cluster + phase * 0.008 + ((tok as f32) * 0.0015)
            };
            embed[tok * hidden + dim] = base;
        }
    }
    embed
}

pub fn write_test_tokenizer(dir: &Path) -> TestResult {
    let tok = r#"{
        "added_tokens": [
            {"id": 27, "content": "<think>", "special": true},
            {"id": 28, "content": "</think>", "special": true},
            {"id": 29, "content": "<|im_start|>", "special": true},
            {"id": 31, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
                "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
                "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
                "y": 24, " ": 25, "\n": 26,
                "<think>": 27, "</think>": 28, "<|im_start|>": 29, "z": 30, "<|im_end|>": 31
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    Ok(())
}

pub fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> TestResult {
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
        header.insert(name.clone(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

pub fn write_tiny_qwen3_model(dir: &Path, max_pos: usize) -> TestResult {
    let (vocab, h, inter, heads, kv_heads, hd) = (32usize, 64usize, 128usize, 4usize, 2usize, 16usize);
    let kv_dim = kv_heads * hd;
    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": {vocab}, "hidden_size": {h}, "intermediate_size": {inter},
            "num_hidden_layers": 1, "num_attention_heads": {heads}, "num_key_value_heads": {kv_heads},
            "head_dim": {hd}, "max_position_embeddings": {max_pos},
            "tie_word_embeddings": true, "eos_token_id": {EOS_TOKEN_ID}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let ones_h = vec![1.0f32; h];
    let ones_hd = vec![1.0f32; hd];
    let tensors = vec![
        ("model.embed_tokens.weight".to_owned(), vec![vocab, h], make_vocab_embeddings(vocab, h, 3)),
        ("model.norm.weight".to_owned(), vec![h], ones_h.clone()),
        ("model.layers.0.input_layernorm.weight".to_owned(), vec![h], ones_h.clone()),
        ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 10, 0.04)),
        ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![kv_dim, h], make_f32(kv_dim * h, 12, 0.04)),
        ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![kv_dim, h], make_f32(kv_dim * h, 14, 0.04)),
        ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 16, 0.04)),
        ("model.layers.0.self_attn.q_norm.weight".to_owned(), vec![hd], ones_hd.clone()),
        ("model.layers.0.self_attn.k_norm.weight".to_owned(), vec![hd], ones_hd),
        ("model.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], ones_h),
        ("model.layers.0.mlp.gate_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 18, 0.04)),
        ("model.layers.0.mlp.up_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 20, 0.04)),
        ("model.layers.0.mlp.down_proj.weight".to_owned(), vec![h, inter], make_f32(h * inter, 22, 0.04)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

pub fn write_tiny_gdn_hybrid_model(dir: &Path) -> TestResult {
    let (vocab, h, inter, hd) = (32usize, 64usize, 128usize, 16usize);
    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5", "tie_word_embeddings": true, "eos_token_id": {EOS_TOKEN_ID},
            "text_config": {{
                "model_type": "qwen3_5_text", "vocab_size": {vocab}, "hidden_size": {h},
                "intermediate_size": {inter}, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": {hd}, "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6, "attn_output_gate": true, "hidden_act": "silu",
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
                "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 16,
                "rope_parameters": {{ "rope_theta": 100000.0, "partial_rotary_factor": 0.5 }}
            }}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let zeros_h = vec![0.0f32; h];
    let zeros_hd = vec![0.0f32; hd];
    let ones_hd = vec![1.0f32; hd];
    let tensors = vec![
        ("model.language_model.embed_tokens.weight".to_owned(), vec![vocab, h], make_vocab_embeddings(vocab, h, 9)),
        ("model.language_model.norm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.0.input_layernorm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight".to_owned(), vec![128, h], make_f32(128 * h, 2, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight".to_owned(), vec![h, h], make_f32(h * h, 3, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight".to_owned(), vec![4, h], make_f32(4 * h, 4, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight".to_owned(), vec![4, h], make_f32(4 * h, 5, 0.03)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 6, 0.03)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight".to_owned(), vec![128, 1, 4], make_f32(128 * 4, 7, 0.05)),
        ("model.language_model.layers.0.linear_attn.A_log".to_owned(), vec![4], make_f32(4, 8, 0.05)),
        ("model.language_model.layers.0.linear_attn.dt_bias".to_owned(), vec![4], make_f32(4, 9, 0.05)),
        ("model.language_model.layers.0.linear_attn.norm.weight".to_owned(), vec![hd], ones_hd),
        ("model.language_model.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.0.mlp.gate_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 10, 0.03)),
        ("model.language_model.layers.0.mlp.up_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 11, 0.03)),
        ("model.language_model.layers.0.mlp.down_proj.weight".to_owned(), vec![h, inter], make_f32(h * inter, 12, 0.03)),
        ("model.language_model.layers.1.input_layernorm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.1.self_attn.q_proj.weight".to_owned(), vec![128, h], make_f32(128 * h, 13, 0.03)),
        ("model.language_model.layers.1.self_attn.k_proj.weight".to_owned(), vec![32, h], make_f32(32 * h, 14, 0.03)),
        ("model.language_model.layers.1.self_attn.v_proj.weight".to_owned(), vec![32, h], make_f32(32 * h, 15, 0.03)),
        ("model.language_model.layers.1.self_attn.o_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 16, 0.03)),
        ("model.language_model.layers.1.self_attn.q_norm.weight".to_owned(), vec![hd], zeros_hd.clone()),
        ("model.language_model.layers.1.self_attn.k_norm.weight".to_owned(), vec![hd], zeros_hd),
        ("model.language_model.layers.1.post_attention_layernorm.weight".to_owned(), vec![h], zeros_h),
        ("model.language_model.layers.1.mlp.gate_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 17, 0.03)),
        ("model.language_model.layers.1.mlp.up_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 18, 0.03)),
        ("model.language_model.layers.1.mlp.down_proj.weight".to_owned(), vec![h, inter], make_f32(h * inter, 19, 0.03)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

pub fn load_model_for_test(
    dev: &HalDevice,
    dir: &Path,
    id: &str,
    quant: QuantizationMode,
    max_ctx: u32,
) -> Result<CausalLmModel, Box<dyn std::error::Error>> {
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let spec = ModelSpec {
        id: id.to_owned(),
        aliases: Vec::new(),
        path: dir.to_string_lossy().into_owned(),
        task: Default::default(),
        quantization: quant,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: Default::default(),
        max_context_len: max_ctx,
        sla_min_kv_tokens: max_ctx,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let mut placement = prism_engine::placement::solver::solve_placement(
        dev.info(),
        &Default::default(),
        &spec,
        &arch,
    );
    placement.resolved_quantization = quant;
    Ok(CausalLmModel::load_with_placement(
        dev,
        dir,
        None,
        arch,
        &spec,
        placement,
        Some(max_ctx as usize),
    )?)
}
