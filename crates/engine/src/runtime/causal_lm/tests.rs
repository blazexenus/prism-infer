//! Unit tests for L4 CausalLM (Qwen3.5 GDN Hybrid, Gemma 4 SWA/GeGLU/llguidance, Qwen3 embed/rerank).

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

use crate::error::InferError;
use crate::frontend::{JsonSchemaSpecDto, ResponseFormatDto, StructuredGrammarPlan};
use crate::placement::config::ModelArchConfig;
use crate::scheduler::radix::RadixPrefixCache;
use crate::runtime::tokenizer::ChatMessageInput;

use super::grammar::{GrammarController, ThinkGatePhase};
use super::types::LayerAttention;
use super::{CausalLmModel, GenerateChatRequest, SamplingParams};

pub(super) fn write_safetensors(
    path: &Path,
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
            serde_json::Value::Array(
                shape.iter().map(|&d| serde_json::Value::from(d)).collect(),
            ),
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

pub(super) fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31) % 23) as f32 - 11.0) * scale)
        .collect()
}

#[test]
fn qwen35_gdn_hybrid_w4_loads_prefix_norms_and_matches_cpu_and_metal()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();

    let cfg = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": true,
        "eos_token_id": 15,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "rope_parameters": {
                "rope_theta": 100000.0,
                "partial_rotary_factor": 0.5
            }
        }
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
                "h": 0, "e": 1, "l": 2, "o": 3, "{": 4, "}": 5, "\"": 6, ":": 7,
                "a": 8, "1": 9, " ": 10, ",": 11, "<think>": 12, "</think>": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let zeros_64 = vec![0.0f32; 64];
    let zeros_16 = vec![0.0f32; 16];
    let gdn_norm_ones = vec![1.0f32; 16];
    let tensors = vec![
        ("model.language_model.embed_tokens.weight", vec![16, 64], make_f32(16 * 64, 1, 0.03)),
        ("model.language_model.norm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.0.input_layernorm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", vec![128, 64], make_f32(128 * 64, 2, 0.02)),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight", vec![64, 64], make_f32(64 * 64, 3, 0.02)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", vec![4, 64], make_f32(4 * 64, 4, 0.02)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", vec![4, 64], make_f32(4 * 64, 5, 0.02)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", vec![64, 64], make_f32(64 * 64, 6, 0.02)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", vec![128, 1, 4], make_f32(128 * 4, 7, 0.05)),
        ("model.language_model.layers.0.linear_attn.A_log", vec![4], make_f32(4, 8, 0.05)),
        ("model.language_model.layers.0.linear_attn.dt_bias", vec![4], make_f32(4, 9, 0.05)),
        ("model.language_model.layers.0.linear_attn.norm.weight", vec![16], gdn_norm_ones),
        ("model.language_model.layers.0.post_attention_layernorm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.0.mlp.gate_proj.weight", vec![128, 64], make_f32(128 * 64, 10, 0.02)),
        ("model.language_model.layers.0.mlp.up_proj.weight", vec![128, 64], make_f32(128 * 64, 11, 0.02)),
        ("model.language_model.layers.0.mlp.down_proj.weight", vec![64, 128], make_f32(64 * 128, 12, 0.02)),
        ("model.language_model.layers.1.input_layernorm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.1.self_attn.q_proj.weight", vec![128, 64], make_f32(128 * 64, 13, 0.02)),
        ("model.language_model.layers.1.self_attn.k_proj.weight", vec![32, 64], make_f32(32 * 64, 14, 0.02)),
        ("model.language_model.layers.1.self_attn.v_proj.weight", vec![32, 64], make_f32(32 * 64, 15, 0.02)),
        ("model.language_model.layers.1.self_attn.o_proj.weight", vec![64, 64], make_f32(64 * 64, 16, 0.02)),
        ("model.language_model.layers.1.self_attn.q_norm.weight", vec![16], zeros_16.clone()),
        ("model.language_model.layers.1.self_attn.k_norm.weight", vec![16], zeros_16),
        ("model.language_model.layers.1.post_attention_layernorm.weight", vec![64], zeros_64),
        ("model.language_model.layers.1.mlp.gate_proj.weight", vec![128, 64], make_f32(128 * 64, 17, 0.02)),
        ("model.language_model.layers.1.mlp.up_proj.weight", vec![128, 64], make_f32(128 * 64, 18, 0.02)),
        ("model.language_model.layers.1.mlp.down_proj.weight", vec![64, 128], make_f32(64 * 128, 19, 0.02)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "qwen3.5-test".to_owned(),
        dir,
        None,
        arch.clone(),
        QuantizationMode::W4Hadamard,
    )?;
    assert!((cpu_model.final_norm[0] - 1.0).abs() < 1e-6);
    let LayerAttention::LinearGdn(ref gdn) = cpu_model.layers[0].attn else {
        return Err("expected LinearGdn on layer 0".into());
    };
    assert!((gdn.norm_weight[0] - 1.0).abs() < 1e-6);

    let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope::default();
    let params = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };
    let cpu_out = cpu_model.generate_chat(&cpu_dev, &radix, &req, |_| {})?;

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "qwen3.5-test".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::W4Hadamard,
    )?;
    let auto_out = auto_model.generate_chat(&auto_dev, &radix, &req, |_| {})?;
    assert_eq!(cpu_out.text, auto_out.text);
    Ok(())
}

#[test]
fn gemma4_swa_geglu_softcap_and_llguidance_think_delay()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();

    let cfg = r#"{
        "model_type": "gemma4",
        "vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": 4,
        "attn_logit_softcapping": 5.0,
        "final_logit_softcapping": 3.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "layer_types": ["sliding_attention", "full_attention"],
        "max_position_embeddings": 64,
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
                "{": 0, "}": 1, "\"": 2, ":": 3, "a": 4, "1": 5, " ": 6,
                "h": 7, "i": 8, "e": 9, "l": 10, "o": 11, "<think>": 12, "</think>": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let zeros_64 = vec![0.0f32; 64];
    let zeros_16 = vec![0.0f32; 16];
    let mut owned_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            vec![16, 64],
            make_f32(16 * 64, 21, 0.03),
        ),
        ("model.norm.weight".to_owned(), vec![64], zeros_64.clone()),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        owned_tensors.push((format!("{p}.input_layernorm.weight"), vec![64], zeros_64.clone()));
        owned_tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![64, 64], make_f32(64 * 64, 30 + l, 0.02)));
        owned_tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![32, 64], make_f32(32 * 64, 32 + l, 0.02)));
        owned_tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![32, 64], make_f32(32 * 64, 34 + l, 0.02)));
        owned_tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![64, 64], make_f32(64 * 64, 36 + l, 0.02)));
        owned_tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![16], zeros_16.clone()));
        owned_tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![16], zeros_16.clone()));
        owned_tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], zeros_64.clone()));
        owned_tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![128, 64], make_f32(128 * 64, 38 + l, 0.02)));
        owned_tensors.push((format!("{p}.mlp.up_proj.weight"), vec![128, 64], make_f32(128 * 64, 40 + l, 0.02)));
        owned_tensors.push((format!("{p}.mlp.down_proj.weight"), vec![64, 128], make_f32(64 * 128, 42 + l, 0.02)));
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = owned_tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "gemma4-test".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope::default();
    let params = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        ..Default::default()
    };
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hi".to_owned(),
    }];
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    let mut schema = serde_json::Map::new();
    schema.insert("type".to_owned(), serde_json::Value::String("object".to_owned()));
    let mut props = serde_json::Map::new();
    let mut a_prop = serde_json::Map::new();
    a_prop.insert("type".to_owned(), serde_json::Value::String("integer".to_owned()));
    props.insert("a".to_owned(), serde_json::Value::Object(a_prop));
    schema.insert("properties".to_owned(), serde_json::Value::Object(props));
    let rf = ResponseFormatDto {
        kind: "json_schema".to_owned(),
        json_schema: Some(JsonSchemaSpecDto {
            name: "obj".to_owned(),
            schema: serde_json::Value::Object(schema),
            strict: Some(true),
        }),
    };

    let plan = StructuredGrammarPlan::from_request(Some(&rf), Some(false))?
        .ok_or_else(|| InferError::InvalidRequest("expected grammar plan".to_owned()))?;
    let out = model.generate_chat_with_grammar(&req, Some(&plan), &radix, |_| {})?;
    assert!(
        out.text.trim_start().starts_with('{'),
        "expected llguidance JSON output starting with '{{', got {:?}",
        out.text
    );

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gemma4-test-cpu".to_owned(),
        dir,
        None,
        ModelArchConfig::from_model_dir(dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    let cpu_out = cpu_model.generate_chat_with_grammar(&req, Some(&plan), &radix, |_| {})?;
    assert_eq!(cpu_out.text, out.text);

    let think_plan = StructuredGrammarPlan::from_request(Some(&rf), Some(true))?
        .ok_or_else(|| InferError::InvalidRequest("expected think plan".to_owned()))?;
    assert!(think_plan.delay_until_think_close);
    let mut ctrl = GrammarController::new(&model, &think_plan, "<|im_start|>assistant\n<think>\n", 16)?;
    assert_eq!(ctrl.phase, ThinkGatePhase::InThink);
    let mut logits = vec![1.0f32; 16];
    ctrl.apply_mask(&mut logits, "")?;
    assert!(logits.iter().all(|v| v.is_finite()), "think phase must not mask logits");
    ctrl.on_sampled(7, "h", &model.tokenizer)?;
    assert_eq!(ctrl.phase, ThinkGatePhase::InThink);
    ctrl.on_sampled(13, "h</think>", &model.tokenizer)?;
    assert_eq!(ctrl.phase, ThinkGatePhase::GrammarActive);
    ctrl.apply_mask(&mut logits, "h</think>")?;
    assert!(logits[0].is_finite(), "'{{' must be allowed once </think> closes");
    assert_eq!(logits[7], f32::NEG_INFINITY, "'h' must be masked once </think> closes");

    Ok(())
}

#[test]
fn qwen3_embedding_and_reranker_produce_normalized_vec_and_prob()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();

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
        "max_position_embeddings": 512,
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

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

    write_safetensors(
        &dir.join("model.safetensors"),
        &[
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
        ],
    )?;

    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "qwen3-embed-rerank".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (vec, tok_cnt) = model.embed_last_token("hello world")?;
    assert_eq!(vec.len(), 16);
    assert!(tok_cnt >= 2);
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "expected L2 unit norm, got {norm}");

    let score = model.rerank_yes_no("hello", "world")?;
    assert!((0.0..=1.0).contains(&score) && score.is_finite());
    Ok(())
}


#[test]
fn generate_chat_with_options_marks_anon_and_unscoped_no_disk_cache_as_request_local()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();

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
        "max_position_embeddings": 512,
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

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

    write_safetensors(
        &dir.join("model.safetensors"),
        &[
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
        ],
    )?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "qwen3-req-local".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 2,
        temperature: 0.0,
        ..Default::default()
    };
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world hello world".to_owned(),
    }];

    // 1. Ephemeral `anon:` salt bypasses Radix insertion and never hits.
    let anon_env = EngineSubmitEnvelope {
        cache_salt: "anon:1:1:deadbeef".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let anon_req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &anon_env,
        cancel: &cancel,
    };
    let anon_1 = model.generate_chat(&dev, &radix, &anon_req, |_| {})?;
    let anon_2 = model.generate_chat(&dev, &radix, &anon_req, |_| {})?;
    assert_eq!(anon_1.radix_hit_tokens, 0);
    assert_eq!(anon_2.radix_hit_tokens, 0);
    assert_eq!(radix.usage_ratio(), 0.0);

    // 2. `no_disk_cache: true` without explicit business salt also stays request-local.
    let nodisk_env = EngineSubmitEnvelope {
        cache_salt: String::new(),
        no_disk_cache: true,
        ..Default::default()
    };
    let nodisk_req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &nodisk_env,
        cancel: &cancel,
    };
    let nd_out = model.generate_chat(&dev, &radix, &nodisk_req, |_| {})?;
    assert_eq!(nd_out.radix_hit_tokens, 0);
    assert_eq!(radix.usage_ratio(), 0.0);

    // 3. Explicit business salt populates and hits Radix normally.
    let biz_env = EngineSubmitEnvelope {
        cache_salt: "exp:team-a:sess".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let biz_req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &biz_env,
        cancel: &cancel,
    };
    let biz_1 = model.generate_chat(&dev, &radix, &biz_req, |_| {})?;
    let biz_2 = model.generate_chat(&dev, &radix, &biz_req, |_| {})?;
    assert_eq!(biz_1.radix_hit_tokens, 0);
    assert!(radix.usage_ratio() > 0.0);
    assert!(biz_2.radix_hit_tokens > 0);
    Ok(())
}
