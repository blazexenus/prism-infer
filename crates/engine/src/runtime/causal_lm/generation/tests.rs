use super::StopTokenSet;

#[test]
fn stop_token_set_matches_eos_and_gemma4_turn_tokens() {
    let eos = [1u32, 2];
    let set = StopTokenSet {
        eos_token_ids: &eos,
        im_end_id: Some(151_645),
        turn_end_id: Some(106),
        eot_id: Some(107),
    };
    assert!(set.is_stop(1));
    assert!(set.is_stop(151_645));
    assert!(set.is_stop(106));
    assert!(set.is_stop(107));
    assert!(!set.is_stop(42));
}

#[test]
fn full_sequence_prefix_registration_hits_entire_prior_turn_and_respects_no_disk_cache()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};
    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;

    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 12, "content": "<think>", "special": true},
            {"id": 13, "content": "</think>", "special": true},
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

    let ones_64 = vec![1.0f32; 64];
    let ones_16 = vec![1.0f32; 16];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            vec![16, 64],
            make_f32(16 * 64, 1, 0.03),
        ),
        ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![64], ones_64.clone()));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![64, 64], make_f32(64 * 64, 10 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![32, 64], make_f32(32 * 64, 12 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![32, 64], make_f32(32 * 64, 14 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![64, 64], make_f32(64 * 64, 16 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![16], ones_16.clone()));
        tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![16], ones_16.clone()));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], ones_64.clone()));
        tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![128, 64], make_f32(128 * 64, 18 + l, 0.02)));
        tensors.push((format!("{p}.mlp.up_proj.weight"), vec![128, 64], make_f32(128 * 64, 20 + l, 0.02)));
        tensors.push((format!("{p}.mlp.down_proj.weight"), vec![64, 128], make_f32(64 * 128, 22 + l, 0.02)));
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "same-model-id".to_owned(),
        dir,
        None,
        arch.clone(),
        QuantizationMode::Float,
    )?;
    let nvme_dir = tmp.path().join("radix_l3");
    std::fs::create_dir_all(&nvme_dir)?;
    // Tiny RAM cap forces eviction into L3 NVMe for non-confidential entries,
    // while `no_disk_cache = true` must stay at 0 disk bytes.
    let radix = RadixPrefixCache::with_nvme_limit(cpu_dev.clone(), 1, Some(nvme_dir.clone()), 1024 * 1024);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 3,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        cache_salt: "turn-salt".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let msgs_t1 = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let plain = model.prepare_chat(&msgs_t1, false, None, None, Some(false))?;
    assert!(plain.prompt.contains("</think>"));
    let thinking = model.prepare_chat(&msgs_t1, false, None, None, Some(true))?;
    assert!(!thinking.prompt.contains("</think>"));
    let out_t1 = model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs_t1,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert_eq!(out_t1.radix_hit_tokens, 0);
    assert!(out_t1.completion_tokens > 0);
    let replay = model.generate_chat(&cpu_dev, &radix, &GenerateChatRequest {
        messages: &msgs_t1, media: &[], params: &params, envelope: &env, cancel: &cancel,
    }, |_| {})?;
    assert_eq!(replay.radix_hit_tokens, out_t1.prompt_tokens - 1);
    assert_eq!(replay.text, out_t1.text);

    // Turn 2 appends assistant output + new user message: must hit full `prompt_ids + generated_ids`!
    let msgs_t2 = vec![
        ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        },
        ChatMessageInput {
            role: "assistant".to_owned(),
            content: out_t1.text.clone(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "hi".to_owned(),
        },
    ];
    let out_t2 = model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs_t2,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert_eq!(
        out_t2.radix_hit_tokens,
        out_t1.prompt_tokens + out_t1.completion_tokens,
        "Turn 2 must hit entire Turn 1 (prompt_ids + generated_ids)"
    );

    // Simulate hot-reloading same `model_id` with modified embed weights:
    // weight_fingerprint differs -> MUST NOT hit stale cache from previous weights!
    tensors[0].2[0] += 0.5;
    let reloaded_dir = tmp.path().join("reloaded");
    std::fs::create_dir_all(&reloaded_dir)?;
    std::fs::write(reloaded_dir.join("config.json"), cfg)?;
    std::fs::write(reloaded_dir.join("tokenizer.json"), tok)?;
    let borrowed_reloaded: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&reloaded_dir.join("model.safetensors"), &borrowed_reloaded)?;
    let reloaded_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "same-model-id".to_owned(),
        &reloaded_dir,
        None,
        ModelArchConfig::from_model_dir(&reloaded_dir)?,
        QuantizationMode::Float,
    )?;
    assert_ne!(model.weight_fingerprint(), reloaded_model.weight_fingerprint());
    let out_reloaded = reloaded_model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs_t2,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert_eq!(
        out_reloaded.radix_hit_tokens, 0,
        "hot-reloaded model with same model_id must never hit stale KV cache"
    );

    // Verify `no_disk_cache = true` never spills to L3 NVMe even under a dedicated salt.
    let private_radix =
        RadixPrefixCache::with_nvme_limit(cpu_dev.clone(), 1, Some(nvme_dir.clone()), 1024 * 1024);
    let private_env = EngineSubmitEnvelope {
        cache_salt: "secret-salt".to_owned(),
        no_disk_cache: true,
        ..Default::default()
    };
    let _ = model.generate_chat(
        &cpu_dev,
        &private_radix,
        &GenerateChatRequest {
            messages: &msgs_t1,
            media: &[],
            params: &params,
            envelope: &private_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert_eq!(private_radix.l3_disk_used_bytes(), 0);
    Ok(())
}

#[test]
fn active_decode_guard_switches_chunked_prefill_to_piggyback_and_adapts_to_tpot()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};
    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::PrefillMode;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;

    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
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
                "h": 0, "e": 1, "l": 2, "o": 3, " ": 4, "w": 5, "r": 6, "d": 7,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_64 = vec![1.0f32; 64];
    let ones_16 = vec![1.0f32; 16];
    let borrowed_owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_f32(16 * 64, 1, 0.03)),
        ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
        ("model.layers.0.input_layernorm.weight".to_owned(), vec![64], ones_64.clone()),
        ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 2, 0.02)),
        ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 3, 0.02)),
        ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 4, 0.02)),
        ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 5, 0.02)),
        ("model.layers.0.self_attn.q_norm.weight".to_owned(), vec![16], ones_16.clone()),
        ("model.layers.0.self_attn.k_norm.weight".to_owned(), vec![16], ones_16),
        ("model.layers.0.post_attention_layernorm.weight".to_owned(), vec![64], ones_64),
        ("model.layers.0.mlp.gate_proj.weight".to_owned(), vec![128, 64], make_f32(128 * 64, 6, 0.02)),
        ("model.layers.0.mlp.up_proj.weight".to_owned(), vec![128, 64], make_f32(128 * 64, 7, 0.02)),
        ("model.layers.0.mlp.down_proj.weight".to_owned(), vec![64, 128], make_f32(64 * 128, 8, 0.02)),
    ];
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = borrowed_owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "piggyback-test".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;
    assert_eq!(model.active_decode_seqs(), 0);
    assert_eq!(model.observed_decode_tpot_us(), 0);

    // Solo mode when active_decode_seqs == 0
    let mut ctrl_solo = model.build_adaptive_prefill_controller();
    let solo = ctrl_solo.plan_chunk(model.active_decode_seqs(), 1024);
    assert_eq!(solo.mode, PrefillMode::Solo);
    assert_eq!(solo.chunk_tokens, 512);

    // Entering ActiveDecodeGuard transitions concurrent prefills to Piggyback mode
    {
        let _guard = model.enter_decode_guard();
        assert_eq!(model.active_decode_seqs(), 1);
        let mut ctrl_piggy = model.build_adaptive_prefill_controller();
        let piggy = ctrl_piggy.plan_chunk(model.active_decode_seqs(), 1024);
        assert_eq!(piggy.mode, PrefillMode::Piggyback);
        assert_eq!(piggy.decode_reserved_tokens, 1);
        assert!(piggy.chunk_tokens <= ctrl_piggy.solo_chunk_size());
    }
    assert_eq!(model.active_decode_seqs(), 0);

    // Real generation updates `observed_decode_tpot_us` and releases guard cleanly on exit
    let radix = RadixPrefixCache::new(cpu_dev.clone(), 1, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 3,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope::default();
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let out = model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert!(out.completion_tokens > 0);
    assert_eq!(model.active_decode_seqs(), 0);
    assert!(model.observed_decode_tpot_us() > 0);

    // High observed TPOT dynamically adjusts Piggyback controller's base_tpot_ms
    model.record_observed_decode_tpot_us(120_000);
    let adapted = model.build_adaptive_prefill_controller();
    assert!(adapted.base_tpot_ms() > 20.0);
    Ok(())
}
