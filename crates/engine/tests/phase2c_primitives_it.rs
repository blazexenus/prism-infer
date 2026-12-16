//! Phase 2C Adversarial Black-Box Integration Tests:
//! 1. DeepSeek MLA + DSA/CSA sparse indexer end-to-end (`CausalLmModel::load` + `generate_chat`).
//! 2. NoPE / iRoPE temperature tuning + Attention Sinks causal logit sensitivity end-to-end.
//! 3. Mamba-2 SSD hybrid (`"M*"`) prefill/decode, cross-request isolation, and `ShadowSlot` rollback.
//! 4. Qwen4 QSA sparse indexer (long context > budget) + HC + sidecar `mtp-*.gguf` discovery/load.
//! 5. ModernBERT `BertEncoderModel` (`embed` + `rerank_score`) and `mHC` + `Engram` + `DSpark` CausalLM.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use prism_engine::placement::config::ModelArchConfig;
use prism_engine::scheduler::radix::RadixPrefixCache;
use prism_engine::runtime::causal_lm::{
    CausalLmModel, GenerateChatRequest, GenerationOutput, SamplingParams, SpecDraftSource,
    SpecGenerationOutput, SpecOffloadConfig,
};
use prism_engine::runtime::encoder::BertEncoderModel;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

type TensorList = Vec<(String, Vec<usize>, Vec<f32>)>;

fn write_safetensors(path: &Path, tensors: &TensorList) -> Result<(), Box<dyn std::error::Error>> {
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
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    std::fs::write(path, out)?;
    Ok(())
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_f32_gguf(
    path: &Path,
    arch_name: &str,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    push_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(&mut buf, arch_name);

    let mut offset = 0u64;
    for (name, hf_shape, data) in tensors {
        push_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(hf_shape.len() as u32).to_le_bytes());
        for &dim in hf_shape.iter().rev() {
            buf.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
        offset += ((data.len() * 4).div_ceil(32) * 32) as u64;
    }
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    for (_, _, data) in tensors {
        for &v in *data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
    }
    std::fs::write(path, buf)?;
    Ok(())
}

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31) % 23) as f32 - 11.0) * scale)
        .collect()
}

fn make_embed(vocab: usize, h: usize, seed: usize) -> Vec<f32> {
    let mut w = make_f32(vocab * h, seed, 0.05);
    if vocab >= 16 {
        for v in &mut w[14 * h..16 * h] {
            *v *= 0.02;
        }
    }
    w
}

fn push_t(tensors: &mut TensorList, name: String, shape: Vec<usize>, data: Vec<f32>) {
    tensors.push((name, shape, data));
}

fn write_chat_tokenizer(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "n": 11, " ": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    Ok(())
}

fn push_dense_mlp(tensors: &mut TensorList, p: &str, h: usize, inter: usize, seed: usize) {
    push_t(tensors, format!("{p}.mlp.gate_proj.weight"), vec![inter, h], make_f32(inter * h, seed, 0.03));
    push_t(tensors, format!("{p}.mlp.up_proj.weight"), vec![inter, h], make_f32(inter * h, seed + 1, 0.03));
    push_t(tensors, format!("{p}.mlp.down_proj.weight"), vec![h, inter], make_f32(h * inter, seed + 2, 0.03));
}

struct FullAttnSpec {
    h: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    seed: usize,
}

fn push_full_attn(tensors: &mut TensorList, p: &str, spec: FullAttnSpec, sinks: Option<Vec<f32>>) {
    let (q_dim, kv_dim) = (spec.q_heads * spec.head_dim, spec.kv_heads * spec.head_dim);
    push_t(tensors, format!("{p}.self_attn.q_proj.weight"), vec![q_dim, spec.h], make_f32(q_dim * spec.h, spec.seed, 0.03));
    push_t(tensors, format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, spec.h], make_f32(kv_dim * spec.h, spec.seed + 1, 0.03));
    push_t(tensors, format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, spec.h], make_f32(kv_dim * spec.h, spec.seed + 2, 0.03));
    push_t(tensors, format!("{p}.self_attn.o_proj.weight"), vec![spec.h, q_dim], make_f32(spec.h * q_dim, spec.seed + 3, 0.03));
    if let Some(s) = sinks {
        push_t(tensors, format!("{p}.self_attn.sinks"), vec![s.len()], s);
    }
}

fn run_greedy_chat(
    dev: &HalDevice,
    model: &CausalLmModel,
    radix: &RadixPrefixCache,
    prompt: &str,
    max_tokens: usize,
) -> Result<GenerationOutput, Box<dyn std::error::Error>> {
    let msgs = vec![ChatMessageInput { role: "user".to_owned(), content: prompt.to_owned() }];
    let params = SamplingParams { max_tokens, temperature: 0.0, ..Default::default() };
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope { no_disk_cache: true, ..Default::default() };
    let req = GenerateChatRequest { messages: &msgs, media: &[], params: &params, envelope: &env, cancel: &cancel };
    Ok(model.generate_chat(dev, radix, &req, |_| {})?)
}

fn run_spec_chat(
    model: &CausalLmModel,
    radix: &RadixPrefixCache,
    prompt: &str,
    max_tokens: usize,
    spec_cfg: &SpecOffloadConfig,
) -> Result<SpecGenerationOutput, Box<dyn std::error::Error>> {
    let msgs = vec![ChatMessageInput { role: "user".to_owned(), content: prompt.to_owned() }];
    let params = SamplingParams { max_tokens, temperature: 0.0, ..Default::default() };
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope { no_disk_cache: true, ..Default::default() };
    let req = GenerateChatRequest { messages: &msgs, media: &[], params: &params, envelope: &env, cancel: &cancel };
    Ok(model.generate_chat_speculative(radix, &req, spec_cfg, |_| {})?)
}

#[test]
fn phase2c_deepseek_mla_dsa_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
        "vocab_size": 16, "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
        "kv_lora_rank": 4, "q_lora_rank": 4, "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4, "v_head_dim": 4, "o_lora_rank": 4,
        "index_n_heads": 2, "index_head_dim": 4, "index_topk": 4,
        "compress_ratios": [1, 2], "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": true, "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_chat_tokenizer(dir)?;

    let (h, inter, n_heads) = (16usize, 32usize, 2usize);
    let (kv_r, q_r, nope, rope, v_dim, o_r) = (4usize, 4usize, 4usize, 4usize, 4usize, 4usize);
    let (idx_h, idx_d) = (2usize, 4usize);
    let ones_h = vec![1.0f32; h];
    let mut tensors = TensorList::new();
    push_t(&mut tensors, "model.embed_tokens.weight".to_owned(), vec![16, h], make_embed(16, h, 1));
    push_t(&mut tensors, "model.norm.weight".to_owned(), vec![h], ones_h.clone());
    push_t(&mut tensors, "model.layers.0.input_layernorm.weight".to_owned(), vec![h], ones_h.clone());
    push_t(&mut tensors, "model.layers.0.self_attn.q_a_proj.weight".to_owned(), vec![q_r, h], make_f32(q_r * h, 2, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.q_a_layernorm.weight".to_owned(), vec![q_r], vec![1.0; q_r]);
    push_t(&mut tensors, "model.layers.0.self_attn.q_b_proj.weight".to_owned(), vec![n_heads * (nope + rope), q_r], make_f32(n_heads * (nope + rope) * q_r, 3, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.kv_a_proj_with_mqa.weight".to_owned(), vec![kv_r + rope, h], make_f32((kv_r + rope) * h, 4, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.kv_a_layernorm.weight".to_owned(), vec![kv_r], vec![1.0; kv_r]);
    push_t(&mut tensors, "model.layers.0.self_attn.kv_b_proj.weight".to_owned(), vec![n_heads * (nope + v_dim), kv_r], make_f32(n_heads * (nope + v_dim) * kv_r, 5, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.o_a_proj.weight".to_owned(), vec![o_r, n_heads * v_dim], make_f32(o_r * n_heads * v_dim, 6, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.o_b_proj.weight".to_owned(), vec![h, o_r], make_f32(h * o_r, 7, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.wq_b.weight".to_owned(), vec![idx_h * idx_d, q_r], make_f32(idx_h * idx_d * q_r, 8, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.wk.weight".to_owned(), vec![idx_d, h], make_f32(idx_d * h, 9, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.weights_proj.weight".to_owned(), vec![idx_h, h], make_f32(idx_h * h, 10, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.k_norm.weight".to_owned(), vec![idx_d], vec![1.0; idx_d]);
    push_t(&mut tensors, "model.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], ones_h);
    push_dense_mlp(&mut tensors, "model.layers.0", h, inter, 20);
    write_safetensors(&dir.join("model.safetensors"), &tensors)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    assert!(arch.is_mla() && arch.o_lora_rank == 4 && arch.index_topk == 4);
    assert_eq!(arch.compress_ratios, vec![1, 2]);

    let model = CausalLmModel::load(&dev, "p2c-mla-dsa".to_owned(), dir, None, arch, QuantizationMode::Float)?;
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);

    let out1 = run_greedy_chat(&dev, &model, &radix, "hello world a s i t n", 6)?;
    assert!(out1.completion_tokens > 0 && !out1.text.is_empty());
    let _other = run_greedy_chat(&dev, &model, &radix, "world hello t n", 4)?;
    let out2 = run_greedy_chat(&dev, &model, &radix, "hello world a s i t n", 6)?;
    assert_eq!(out1.text, out2.text);
    assert_eq!(out1.completion_tokens, out2.completion_tokens);
    Ok(())
}

#[test]
fn phase2c_nope_irope_and_attention_sink_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let build_model = |dir: &Path, sink_vals: Vec<f32>| -> Result<CausalLmModel, Box<dyn std::error::Error>> {
        let cfg = r#"{
            "model_type": "smollm3", "architectures": ["LlamaForCausalLM"],
            "vocab_size": 16, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
            "no_rope_layers": [false, true], "attn_temperature_tuning": true,
            "attn_scale_floor": 4.0, "attn_scale": 0.5, "has_attention_sinks": true,
            "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true, "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        write_chat_tokenizer(dir)?;
        let (h, inter) = (16usize, 32usize);
        let ones_h = vec![1.0f32; h];
        let mut tensors = TensorList::new();
        push_t(&mut tensors, "model.embed_tokens.weight".to_owned(), vec![16, h], make_embed(16, h, 3));
        push_t(&mut tensors, "model.norm.weight".to_owned(), vec![h], ones_h.clone());
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            push_t(&mut tensors, format!("{p}.input_layernorm.weight"), vec![h], ones_h.clone());
            push_full_attn(&mut tensors, &p, FullAttnSpec { h, q_heads: 2, kv_heads: 2, head_dim: 8, seed: 10 + l * 4 }, Some(sink_vals.clone()));
            push_t(&mut tensors, format!("{p}.post_attention_layernorm.weight"), vec![h], ones_h.clone());
            push_dense_mlp(&mut tensors, &p, h, inter, 30 + l * 4);
        }
        write_safetensors(&dir.join("model.safetensors"), &tensors)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        assert_eq!(arch.no_rope_layers, vec![false, true]);
        assert!(arch.attn_temperature_tuning && arch.has_attention_sinks);
        Ok(CausalLmModel::load(&dev, format!("p2c-nope-sink-{}", sink_vals[0]), dir, None, arch, QuantizationMode::Float)?)
    };

    let (tmp_a, tmp_b) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let model_zero = build_model(tmp_a.path(), vec![0.0, 0.0])?;
    let model_high = build_model(tmp_b.path(), vec![25.0, 25.0])?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);
    let g1 = run_greedy_chat(&dev, &model_zero, &radix, "hello world a s", 6)?;
    let g2 = run_greedy_chat(&dev, &model_zero, &radix, "hello world a s", 6)?;
    assert!(g1.completion_tokens > 0 && !g1.text.is_empty());
    assert_eq!(g1.text, g2.text);

    let mut s_zero = model_zero.open_spec_session(32, true);
    s_zero.prefill_state_only(&[0, 1, 2, 3, 4], 0, false)?;
    let logits_zero = s_zero.forward_token_logits(5, 5)?;

    let mut s_high = model_high.open_spec_session(32, true);
    s_high.prefill_state_only(&[0, 1, 2, 3, 4], 0, false)?;
    let logits_high = s_high.forward_token_logits(5, 5)?;

    assert!(logits_zero.iter().all(|v| v.is_finite()) && logits_high.iter().all(|v| v.is_finite()));
    let max_diff = logits_zero.iter().zip(logits_high.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff > 1e-3, "attention sinks must measurably alter logits, got max_diff={max_diff}");
    Ok(())
}

#[test]
fn phase2c_mamba2_hybrid_prefill_decode_and_rollback() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "nemotron_h", "architectures": ["NemotronHForCausalLM"],
        "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
        "hybrid_override_pattern": "M*", "ssm_state_size": 4, "ssm_num_heads": 4,
        "ssm_head_dim": 4, "ssm_ngroups": 2, "ssm_conv_kernel": 4, "ssm_expand": 2,
        "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true, "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_chat_tokenizer(dir)?;

    let (h, inter) = (8usize, 16usize);
    let (nheads, headdim, d_state, ngroups, d_conv) = (4usize, 4usize, 4usize, 2usize, 4usize);
    let (d_inner, conv_dim) = (nheads * headdim, nheads * headdim + 2 * ngroups * d_state);
    let in_proj_dim = 2 * d_inner + 2 * ngroups * d_state + nheads;
    let ones_h = vec![1.0f32; h];

    let mut tensors = TensorList::new();
    push_t(&mut tensors, "backbone.embed_tokens.weight".to_owned(), vec![16, h], make_embed(16, h, 5));
    push_t(&mut tensors, "backbone.norm_f.weight".to_owned(), vec![h], ones_h.clone());
    push_t(&mut tensors, "backbone.layers.0.input_layernorm.weight".to_owned(), vec![h], ones_h.clone());
    push_t(&mut tensors, "backbone.layers.0.mixer.in_proj.weight".to_owned(), vec![in_proj_dim, h], make_f32(in_proj_dim * h, 10, 0.04));
    push_t(&mut tensors, "backbone.layers.0.mixer.conv1d.weight".to_owned(), vec![conv_dim, 1, d_conv], make_f32(conv_dim * d_conv, 11, 0.05));
    push_t(&mut tensors, "backbone.layers.0.mixer.conv1d.bias".to_owned(), vec![conv_dim], make_f32(conv_dim, 12, 0.01));
    push_t(&mut tensors, "backbone.layers.0.mixer.A_log".to_owned(), vec![nheads], vec![-0.4, -0.1, 0.1, 0.3]);
    push_t(&mut tensors, "backbone.layers.0.mixer.D".to_owned(), vec![nheads], vec![1.0, 0.9, 1.1, 0.8]);
    push_t(&mut tensors, "backbone.layers.0.mixer.dt_bias".to_owned(), vec![nheads], vec![-0.3, 0.0, 0.3, 0.6]);
    push_t(&mut tensors, "backbone.layers.0.mixer.norm.weight".to_owned(), vec![d_inner], vec![1.0; d_inner]);
    push_t(&mut tensors, "backbone.layers.0.mixer.out_proj.weight".to_owned(), vec![h, d_inner], make_f32(h * d_inner, 13, 0.04));
    push_t(&mut tensors, "backbone.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], ones_h.clone());
    push_t(&mut tensors, "backbone.layers.1.input_layernorm.weight".to_owned(), vec![h], ones_h.clone());
    push_t(&mut tensors, "backbone.layers.1.post_attention_layernorm.weight".to_owned(), vec![h], ones_h);
    push_dense_mlp(&mut tensors, "backbone.layers.0", h, inter, 20);
    push_full_attn(&mut tensors, "backbone.layers.1", FullAttnSpec { h, q_heads: 2, kv_heads: 2, head_dim: 4, seed: 30 }, None);
    push_dense_mlp(&mut tensors, "backbone.layers.1", h, inter, 40);
    write_safetensors(&dir.join("model.safetensors"), &tensors)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    assert!(arch.is_mamba2_layer(0) && !arch.is_mamba2_layer(1));
    let model = CausalLmModel::load(&dev, "p2c-mamba2-hybrid".to_owned(), dir, None, arch, QuantizationMode::Float)?;
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);

    let prompt = "hello world \nh \ne \nl \no \nw \nr \nd \na \ns \ni \nt \nn \n ";
    let out1 = run_greedy_chat(&dev, &model, &radix, prompt, 8)?;
    assert!(out1.completion_tokens > 0 && !out1.text.is_empty());
    let _other = run_greedy_chat(&dev, &model, &radix, "a s i t n", 4)?;
    let out2 = run_greedy_chat(&dev, &model, &radix, prompt, 8)?;
    assert_eq!(out1.text, out2.text);

    let base = run_spec_chat(&model, &radix, prompt, 8, &SpecOffloadConfig::disabled())?;
    let spec = run_spec_chat(&model, &radix, prompt, 8, &SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 3))?;
    assert_eq!(base.generated_ids, spec.generated_ids);

    let mut sess_a = model.open_spec_session(32, true);
    sess_a.prefill_state_only(&[0, 1, 2, 3], 0, false)?;
    let shadow = sess_a.capture_shadow(4);
    let _spec_reject = sess_a.forward_verify_batch_logits(&[7, 8, 9], 4)?;
    sess_a.rollback_to_pos(&shadow, 4, &[])?;
    let logits_after_rollback = sess_a.forward_token_logits(5, 4)?;

    let mut sess_b = model.open_spec_session(32, true);
    sess_b.prefill_state_only(&[0, 1, 2, 3], 0, false)?;
    let logits_fresh = sess_b.forward_token_logits(5, 4)?;
    let rollback_diff = logits_after_rollback.iter().zip(logits_fresh.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(rollback_diff < 1e-6, "Mamba-2 rollback diff={rollback_diff}");
    Ok(())
}

#[test]
fn phase2c_qwen4_qsa_hc_and_sidecar_mtp_gguf() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"],
        "vocab_size": 16, "hidden_size": 16, "intermediate_size": 16,
        "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
        "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": true,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
        "hc_count": 2, "hc_lowrank": 4, "layer_types": ["full_attention"],
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
        "indexer_budget": 6, "indexer_compress_ratio": 2,
        "max_position_embeddings": 128, "tie_word_embeddings": true, "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_chat_tokenizer(dir)?;

    let (h, hc, low) = (16usize, 2usize, 4usize);
    let hc_h = hc * h;
    let zeros_hc_h = vec![0.0f32; hc_h];
    let eye_h = make_f32(h * h, 5, 0.04);
    let mut tensors = TensorList::new();
    push_t(&mut tensors, "model.embed_tokens.weight".to_owned(), vec![16, h], make_embed(16, h, 1));
    for sub in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let p = format!("model.layers.0.{sub}");
        push_t(&mut tensors, format!("{p}.hc_norm.weight"), vec![hc_h], zeros_hc_h.clone());
        push_t(&mut tensors, format!("{p}.input_mix_weight_down.weight"), vec![low, hc_h], make_f32(low * hc_h, 2, 0.03));
        push_t(&mut tensors, format!("{p}.input_mix_weight_up.weight"), vec![hc_h, low], make_f32(hc_h * low, 3, 0.03));
        push_t(&mut tensors, format!("{p}.block_inject_weight.weight"), vec![hc, hc_h], make_f32(hc * hc_h, 4, 0.03));
    }
    push_t(&mut tensors, "model.layers.0.self_attn.q_proj.weight".to_owned(), vec![2 * h, h], make_f32(2 * h * h, 5, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.k_proj.weight".to_owned(), vec![8, h], make_f32(8 * h, 9, 0.03));
    push_t(&mut tensors, "model.layers.0.self_attn.v_proj.weight".to_owned(), vec![8, h], make_f32(8 * h, 10, 0.03));
    push_t(&mut tensors, "model.layers.0.self_attn.o_proj.weight".to_owned(), vec![h, h], eye_h.clone());
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.q_proj.weight".to_owned(), vec![16, h], make_f32(16 * h, 21, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.k_proj.weight".to_owned(), vec![8, h], make_f32(8 * h, 22, 0.04));
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.k_norm.weight".to_owned(), vec![8], vec![0.0; 8]);
    push_t(&mut tensors, "model.layers.0.self_attn.indexer.weights_proj.weight".to_owned(), vec![2, h], make_f32(2 * h, 23, 0.04));
    push_t(&mut tensors, "model.layers.0.mlp.gate.weight".to_owned(), vec![4, h], make_f32(4 * h, 11, 0.05));
    push_t(&mut tensors, "model.layers.0.mlp.experts.gate_up_proj".to_owned(), vec![4, 32, h], make_f32(4 * 32 * h, 12, 0.02));
    push_t(&mut tensors, "model.layers.0.mlp.experts.down_proj".to_owned(), vec![4, h, 16], make_f32(4 * h * 16, 13, 0.02));
    push_t(&mut tensors, "model.layers.0.mlp.shared_expert.gate_proj.weight".to_owned(), vec![h, h], eye_h.clone());
    push_t(&mut tensors, "model.layers.0.mlp.shared_expert.up_proj.weight".to_owned(), vec![h, h], eye_h.clone());
    push_t(&mut tensors, "model.layers.0.mlp.shared_expert.down_proj.weight".to_owned(), vec![h, h], eye_h.clone());
    push_t(&mut tensors, "model.hyper_connection_mixer.hc_norm.weight".to_owned(), vec![hc_h], zeros_hc_h.clone());
    push_t(&mut tensors, "model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(), vec![low, hc_h], make_f32(low * hc_h, 14, 0.03));
    push_t(&mut tensors, "model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(), vec![hc_h, low], make_f32(hc_h * low, 15, 0.03));
    write_safetensors(&dir.join("model.safetensors"), &tensors)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch_no_mtp = ModelArchConfig::from_model_dir(dir)?;
    let model_no_mtp = CausalLmModel::load(&dev, "p2c-qwen4-no-mtp".to_owned(), dir, None, arch_no_mtp, QuantizationMode::Float)?;
    assert!(!model_no_mtp.has_native_mtp());

    let zeros_h = vec![0.0f32; h];
    let (mtp_down, mtp_up) = (make_f32(low * hc_h, 16, 0.03), make_f32(hc_h * low, 17, 0.03));
    write_f32_gguf(
        &dir.join("mtp-synthetic.gguf"),
        "qwen4_moe",
        &[
            ("mtp.pre_fc_norm_embedding.weight", &[h], &zeros_h),
            ("mtp.pre_fc_norm_hidden.weight", &[h], &zeros_h),
            ("mtp.fc_embedding.weight", &[h, h], &eye_h),
            ("mtp.fc_hidden.weight", &[h, h], &eye_h),
            ("mtp.hyper_connection_mixer.hc_norm.weight", &[hc_h], &zeros_hc_h),
            ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &[low, hc_h], &mtp_down),
            ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", &[hc_h, low], &mtp_up),
        ],
    )?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    assert_eq!((arch.hc_count, arch.indexer_budget, arch.indexer_compress_ratio), (2, 6, 2));
    let model = CausalLmModel::load(&dev, "p2c-qwen4-qsa-mtp".to_owned(), dir, None, arch, QuantizationMode::Float)?;
    assert!(model.has_native_mtp());
    assert_eq!(model.select_spec_draft_source(), SpecDraftSource::NativeMtp);

    let radix = RadixPrefixCache::new(dev.clone(), 16, None);
    let long_prompt = "hello world a s i t n o r d e l h w a s i t n";
    let chat_out = run_greedy_chat(&dev, &model, &radix, long_prompt, 8)?;
    assert!(chat_out.prompt_tokens > 10 && chat_out.completion_tokens > 0 && !chat_out.text.is_empty());

    let base = run_spec_chat(&model, &radix, long_prompt, 8, &SpecOffloadConfig::disabled())?;
    let spec = run_spec_chat(&model, &radix, long_prompt, 8, &SpecOffloadConfig::with_source(SpecDraftSource::NativeMtp, 2))?;
    assert_eq!(base.generated_ids, spec.generated_ids);
    assert!(spec.spec_drafted_tokens > 0);
    Ok(())
}

#[test]
fn phase2c_modernbert_embed_rerank_and_mhc_engram_dspark() -> Result<(), Box<dyn std::error::Error>> {
    let tmp_mb = tempfile::tempdir()?;
    let mb_dir = tmp_mb.path();
    let mb_cfg = r#"{
        "model_type": "modernbert", "architectures": ["ModernBertForSequenceClassification"],
        "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
        "num_hidden_layers": 4, "num_attention_heads": 2, "norm_eps": 1e-5,
        "max_position_embeddings": 128, "local_attention": 2,
        "global_attn_every_n_layers": 3, "local_rope_theta": 10000.0, "global_rope_theta": 160000.0
    }"#;
    std::fs::write(mb_dir.join("config.json"), mb_cfg)?;
    let wp_tok = r#"{
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true},
            {"id": 1, "content": "[CLS]", "special": true},
            {"id": 2, "content": "[SEP]", "special": true}
        ],
        "model": { "type": "WordPiece", "unk_token": "[UNK]", "vocab": {
            "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9
        }}
    }"#;
    std::fs::write(mb_dir.join("tokenizer.json"), wp_tok)?;

    let ones_8 = vec![1.0f32; 8];
    let mut mb_tensors = TensorList::new();
    push_t(&mut mb_tensors, "model.embeddings.tok_embeddings.weight".to_owned(), vec![16, 8], make_f32(16 * 8, 1, 0.05));
    push_t(&mut mb_tensors, "model.embeddings.norm.weight".to_owned(), vec![8], ones_8.clone());
    push_t(&mut mb_tensors, "model.final_norm.weight".to_owned(), vec![8], ones_8.clone());
    push_t(&mut mb_tensors, "head.dense.weight".to_owned(), vec![8, 8], make_f32(64, 90, 0.05));
    push_t(&mut mb_tensors, "head.norm.weight".to_owned(), vec![8], ones_8.clone());
    push_t(&mut mb_tensors, "classifier.weight".to_owned(), vec![2, 8], make_f32(16, 91, 0.05));
    for idx in 0..4 {
        let lp = format!("model.layers.{idx}");
        if idx > 0 {
            push_t(&mut mb_tensors, format!("{lp}.attn_norm.weight"), vec![8], ones_8.clone());
        }
        push_t(&mut mb_tensors, format!("{lp}.attn.Wqkv.weight"), vec![24, 8], make_f32(24 * 8, 10 + idx, 0.04));
        push_t(&mut mb_tensors, format!("{lp}.attn.Wo.weight"), vec![8, 8], make_f32(64, 20 + idx, 0.04));
        push_t(&mut mb_tensors, format!("{lp}.mlp_norm.weight"), vec![8], ones_8.clone());
        push_t(&mut mb_tensors, format!("{lp}.mlp.Wi.weight"), vec![32, 8], make_f32(32 * 8, 30 + idx, 0.04));
        push_t(&mut mb_tensors, format!("{lp}.mlp.Wo.weight"), vec![8, 16], make_f32(8 * 16, 40 + idx, 0.04));
    }
    write_safetensors(&mb_dir.join("model.safetensors"), &mb_tensors)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let mb_arch = ModelArchConfig::from_model_dir(mb_dir)?;
    assert!(mb_arch.is_modernbert);
    let encoder = BertEncoderModel::load(&dev, mb_dir, mb_arch, QuantizationMode::Float)?;
    let (emb, emb_toks) = encoder.embed(&dev, "a b c d e", None)?;
    assert!(emb_toks >= 5 && emb.len() == 8 && emb.iter().all(|v| v.is_finite()));
    let l2: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-5, "expected unit L2 norm, got {l2}");
    let (score, pair_len) = encoder.rerank_score(&dev, "a b", "c d e")?;
    assert!(pair_len >= 5 && score.is_finite() && score > 0.0 && score < 1.0);

    let tmp_f = tempfile::tempdir()?;
    let f_dir = tmp_f.path();
    let f_cfg = r#"{
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
        "mhc_streams": 2, "mhc_sinkhorn_iters": 10,
        "engram_layer_ids": [0], "engram_ngram_size": 4, "engram_table_dim": 12,
        "dspark_block_size": 2, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": true, "eos_token_id": 15
    }"#;
    std::fs::write(f_dir.join("config.json"), f_cfg)?;
    write_chat_tokenizer(f_dir)?;

    let (h, inter) = (8usize, 16usize);
    let mut f_tensors = TensorList::new();
    push_t(&mut f_tensors, "model.embed_tokens.weight".to_owned(), vec![16, h], make_embed(16, h, 7));
    push_t(&mut f_tensors, "model.norm.weight".to_owned(), vec![h], ones_8.clone());
    push_t(&mut f_tensors, "model.layers.0.input_layernorm.weight".to_owned(), vec![h], ones_8.clone());
    push_t(&mut f_tensors, "model.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], ones_8.clone());
    push_t(&mut f_tensors, "model.layers.0.mhc.b_pre".to_owned(), vec![2], vec![0.0, 0.0]);
    push_t(&mut f_tensors, "model.layers.0.mhc.b_post".to_owned(), vec![2], vec![0.0, 0.0]);
    push_t(&mut f_tensors, "model.layers.0.mhc.b_res".to_owned(), vec![4], vec![4.0, -4.0, -4.0, 4.0]);
    push_t(&mut f_tensors, "model.layers.0.engram.embedding.weight".to_owned(), vec![24, 2], make_f32(48, 50, 0.1));
    push_t(&mut f_tensors, "model.layers.0.engram.key_proj.weight".to_owned(), vec![h, 12], make_f32(h * 12, 51, 0.05));
    push_t(&mut f_tensors, "model.layers.0.engram.value_proj.weight".to_owned(), vec![h, 12], make_f32(h * 12, 52, 0.05));
    push_t(&mut f_tensors, "model.layers.0.engram.norm_key.weight".to_owned(), vec![h], ones_8.clone());
    push_t(&mut f_tensors, "model.layers.0.engram.norm_query.weight".to_owned(), vec![h], ones_8.clone());
    push_t(&mut f_tensors, "model.layers.0.engram.norm_conv.weight".to_owned(), vec![h], ones_8.clone());
    push_t(&mut f_tensors, "model.layers.0.engram.conv1d.weight".to_owned(), vec![h, 2], vec![0.25; h * 2]);
    push_t(&mut f_tensors, "model.dspark.slot_embeds.weight".to_owned(), vec![2, h], make_f32(2 * h, 60, 0.1));
    push_t(&mut f_tensors, "model.dspark.norm.weight".to_owned(), vec![h], ones_8);
    push_t(&mut f_tensors, "model.dspark.proj.weight".to_owned(), vec![h, h], make_f32(h * h, 61, 0.05));
    push_t(&mut f_tensors, "model.dspark.lm_head.weight".to_owned(), vec![16, h], make_f32(16 * h, 62, 0.08));
    push_full_attn(&mut f_tensors, "model.layers.0", FullAttnSpec { h, q_heads: 2, kv_heads: 2, head_dim: 4, seed: 70 }, None);
    push_dense_mlp(&mut f_tensors, "model.layers.0", h, inter, 80);
    write_safetensors(&f_dir.join("model.safetensors"), &f_tensors)?;

    let f_arch = ModelArchConfig::from_model_dir(f_dir)?;
    assert_eq!((f_arch.mhc_streams, f_arch.dspark_block_size), (2, 2));
    assert_eq!(f_arch.engram_layer_ids, vec![0]);

    let f_model = CausalLmModel::load(&dev, "p2c-mhc-engram-dspark".to_owned(), f_dir, None, f_arch, QuantizationMode::Float)?;
    assert_eq!(f_model.select_spec_draft_source(), SpecDraftSource::NativeMtp);
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);
    let out_a = run_greedy_chat(&dev, &f_model, &radix, "hello world a s", 6)?;
    let out_b = run_greedy_chat(&dev, &f_model, &radix, "hello world a s", 6)?;
    assert!(out_a.completion_tokens > 0 && !out_a.text.is_empty());
    assert_eq!(out_a.text, out_b.text);
    Ok(())
}
