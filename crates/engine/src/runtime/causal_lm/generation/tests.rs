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


#[test]
fn sampling_extensions_thinking_budget_logit_bias_presence_penalty_and_logprobs()
-> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::AtomicBool;
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};
    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    use crate::runtime::causal_lm::{
        CausalLmModel, GenerateChatRequest, SamplingExtensions, SamplingParams, TokenLogprob,
    };
    use crate::runtime::tokenizer::{ChatMessageInput, StructuredChatMessage};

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
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n{% else %}<think>\n{% endif %}"}"#,
    )?;

    let ones_64 = vec![1.0f32; 64];
    let ones_16 = vec![1.0f32; 16];
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 64], make_f32(16 * 64, 1, 0.03)),
            ("model.norm.weight", vec![64], ones_64.clone()),
            ("model.layers.0.input_layernorm.weight", vec![64], ones_64.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![64, 64], make_f32(64 * 64, 2, 0.02)),
            ("model.layers.0.self_attn.k_proj.weight", vec![32, 64], make_f32(32 * 64, 3, 0.02)),
            ("model.layers.0.self_attn.v_proj.weight", vec![32, 64], make_f32(32 * 64, 4, 0.02)),
            ("model.layers.0.self_attn.o_proj.weight", vec![64, 64], make_f32(64 * 64, 5, 0.02)),
            ("model.layers.0.self_attn.q_norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![16], ones_16),
            ("model.layers.0.post_attention_layernorm.weight", vec![64], ones_64),
            ("model.layers.0.mlp.gate_proj.weight", vec![128, 64], make_f32(128 * 64, 6, 0.02)),
            ("model.layers.0.mlp.up_proj.weight", vec![128, 64], make_f32(128 * 64, 7, 0.02)),
            ("model.layers.0.mlp.down_proj.weight", vec![64, 128], make_f32(64 * 128, 8, 0.02)),
        ],
    )?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };

    for backend in [AccelBackend::Cpu, AccelBackend::Auto] {
        let dev = HalDevice::initialize(backend, None)?;
        let model = CausalLmModel::load_with_quant(
            &dev,
            "sampling-ext-test".to_owned(),
            dir,
            None,
            arch.clone(),
            QuantizationMode::Float,
        )?;
        let radix = RadixPrefixCache::new(dev.clone(), 16, None);

        // 0. prepare_chat_structured works cleanly
        let s_msgs = vec![StructuredChatMessage::from(&msgs[0])];
        let s_prep = model.prepare_chat_structured(&s_msgs, false, None, None, Some(true))?;
        assert!(s_prep.prompt.contains("<think>"));

        // 1. thinking_budget = Some(2) smoothly forces </think> after 2 thinking tokens and continues
        let think_params = SamplingParams {
            max_tokens: 7,
            temperature: 0.0,
            ..Default::default()
        };
        let think_prep = model
            .prepare_chat(&msgs, false, None, None, Some(true))?
            .with_sampling_extensions(SamplingExtensions {
                thinking_budget: Some(2),
                ..Default::default()
            });
        let think_req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &think_params,
            envelope: &env,
            cancel: &cancel,
        };
        let think_out = model.generate_prepared_chat(&think_req, None, think_prep, None, &radix, |_| {})?;
        assert!(
            think_out.text.contains("</think>"),
            "backend {backend:?} expected </think> in output: {:?}",
            think_out.text
        );
        let before_close = think_out.text.split("</think>").next().unwrap_or("");
        assert_eq!(
            model.tokenizer.encode(before_close, false).len(),
            2,
            "expected exactly 2 thinking tokens before forced </think>"
        );
        assert!(
            think_out.completion_tokens > 3,
            "expected prose tokens after forced </think>"
        );

        // 2. logit_bias + logprobs + top_logprobs (with host logits fallback on GPU too)
        let mut bias = HashMap::new();
        bias.insert(11u32, 50.0f32); // "o"
        let sink: Arc<Mutex<Vec<TokenLogprob>>> = Arc::new(Mutex::new(Vec::new()));
        let lp_params = SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };
        let lp_prep = model
            .prepare_chat(&msgs, false, None, None, Some(false))?
            .with_sampling_extensions(SamplingExtensions {
                logit_bias: bias,
                logprobs: true,
                top_logprobs: 3,
                ..Default::default()
            })
            .with_logprob_sink(Arc::clone(&sink));
        let lp_req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &lp_params,
            envelope: &env,
            cancel: &cancel,
        };
        let lp_out = model.generate_prepared_chat(&lp_req, None, lp_prep, None, &radix, |_| {})?;
        assert_eq!(lp_out.text, "oooo", "backend {backend:?} expected biased token 'o' * 4");
        let recorded = sink.lock().map_err(|_| "sink lock poisoned")?;
        assert_eq!(recorded.len(), lp_out.completion_tokens);
        for rec in recorded.iter() {
            assert_eq!(rec.token_id, 11);
            assert!(rec.logprob.is_finite() && rec.logprob <= 0.0);
            assert_eq!(rec.top_logprobs.len(), 3);
            assert_eq!(rec.top_logprobs[0].token_id, 11);
            assert!(rec.top_logprobs[0].logprob >= rec.top_logprobs[1].logprob);
        }

        // 3. presence_penalty alters subsequent token selection vs zero penalty
        let mut mild_bias = HashMap::new();
        mild_bias.insert(11u32, 50.0f32); // "o" wins step 0, then presence_penalty=80.0 drops it at step 1
        let pres_prep = model
            .prepare_chat(&msgs, false, None, None, Some(false))?
            .with_sampling_extensions(SamplingExtensions {
                presence_penalty: 80.0,
                logit_bias: mild_bias,
                ..Default::default()
            });
        let pres_out = model.generate_prepared_chat(&lp_req, None, pres_prep, None, &radix, |_| {})?;
        assert!(pres_out.text.starts_with('o'));
        assert_ne!(
            pres_out.text, "oooo",
            "backend {backend:?} expected presence_penalty to suppress repeated token 11"
        );

        // 4. thinking_budget + downstream StructuredGrammarPlan hands off smoothly after </think>
        let grammar_plan = crate::frontend::StructuredGrammarPlan {
            grammar: llguidance::api::TopLevelGrammar::from_regex("a+"),
            delay_until_think_close: true,
            auto_disable_thinking: false,
        };
        let g_prep = model
            .prepare_chat(&msgs, false, Some(&grammar_plan), None, Some(true))?
            .with_sampling_extensions(SamplingExtensions {
                thinking_budget: Some(1),
                ..Default::default()
            });
        let g_out = model.generate_prepared_chat(
            &think_req,
            Some(&grammar_plan),
            g_prep,
            None,
            &radix,
            |_| {},
        )?;
        assert!(
            g_out.text.contains("</think>"),
            "backend {backend:?} expected </think> in grammar+budget output: {:?}",
            g_out.text
        );
        let after_think = g_out.text.split("</think>").nth(1).unwrap_or("");
        assert!(
            !after_think.is_empty() && after_think.chars().all(|c| c == 'a'),
            "backend {backend:?} expected downstream 'a+' grammar after </think>, got {after_think:?}"
        );
    }
    Ok(())
}

#[test]
fn multimodal_prefix_cache_reuses_same_image_and_isolates_different_images()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};
    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::tests::write_safetensors;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::runtime::vision::{EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder};

    struct SaltAwareStubEncoder {
        hidden_size: usize,
        num_tokens: usize,
        calls: Arc<AtomicUsize>,
    }

    impl MultimodalEncoder for SaltAwareStubEncoder {
        fn supported_kinds(&self) -> &[MediaKind] {
            &[MediaKind::Image]
        }

        fn output_hidden_size(&self) -> usize {
            self.hidden_size
        }

        fn encode_media(
            &self,
            _device: &HalDevice,
            attachment: &MediaAttachment,
        ) -> Result<EncodedMediaSpan, InferError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut emb = vec![0.01f32; self.num_tokens * self.hidden_size];
            // Distinct dominant directions for different images so downstream logits diverge.
            let target_dim = usize::from(attachment.sha256[0]) % self.hidden_size;
            for tok in 0..self.num_tokens {
                emb[tok * self.hidden_size + target_dim] = 2.0;
            }
            Ok(EncodedMediaSpan {
                kind: MediaKind::Image,
                num_tokens: self.num_tokens,
                hidden_size: self.hidden_size,
                embeddings: emb,
                sha256: attachment.sha256,
                grid_thw: None,
                spatial_merge_size: 1,
            })
        }
    }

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
        "image_token_id": 12,
        "boi_token_id": 11,
        "eoi_token_id": 13,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 11, "content": "<|image>", "special": true},
            {"id": 12, "content": "<|image|>", "special": true},
            {"id": 13, "content": "<image|>", "special": true},
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, " ": 7,
                "u": 8, "s": 9, "\n": 10, "<|image>": 11, "<|image|>": 12, "<image|>": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.4 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], eye_16.clone()),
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

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let img_a = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
    let img_b = MediaAttachment::from_base64(MediaKind::Image, "image/png", "BBBB");
    assert_ne!(img_a.sha256, img_b.sha256);

    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 3,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        cache_salt: "tenant-mm".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let msgs_1 = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "<|image_pad|> hello".to_owned(),
    }];

    for backend in [AccelBackend::Cpu, AccelBackend::Auto] {
        let dev = HalDevice::initialize(backend, None)?;
        let mut model = CausalLmModel::load_with_quant(
            &dev,
            "mm-prefix-reuse".to_owned(),
            dir,
            None,
            arch.clone(),
            QuantizationMode::Float,
        )?;
        let calls = Arc::new(AtomicUsize::new(0));
        model.multimodal.register(Arc::new(SaltAwareStubEncoder {
            hidden_size: 16,
            num_tokens: 4,
            calls: Arc::clone(&calls),
        }));

        let nvme_dir = tmp.path().join(format!("mm_nvme_{backend:?}"));
        std::fs::create_dir_all(&nvme_dir)?;
        let radix = RadixPrefixCache::with_nvme_limit(dev.clone(), 64, Some(nvme_dir.clone()), 1024 * 1024);

        let out_a1 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_1,
                media: std::slice::from_ref(&img_a),
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(out_a1.radix_hit_tokens, 0);

        // Same image + same prompt + same salt -> hits cached multimodal prefix!
        let out_a_replay = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_1,
                media: std::slice::from_ref(&img_a),
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert!(
            out_a_replay.radix_hit_tokens > 0,
            "backend {backend:?} expected multimodal prefix hit on same image replay"
        );
        assert_eq!(out_a_replay.text, out_a1.text);

        // Turn 2 with same image -> hits full Turn 1 prefix.
        let msgs_2 = vec![
            ChatMessageInput {
                role: "user".to_owned(),
                content: "<|image_pad|> hello".to_owned(),
            },
            ChatMessageInput {
                role: "assistant".to_owned(),
                content: out_a1.text.clone(),
            },
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hi".to_owned(),
            },
        ];
        let out_a2 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_2,
                media: std::slice::from_ref(&img_a),
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert!(
            out_a2.radix_hit_tokens >= out_a1.prompt_tokens,
            "backend {backend:?} expected Turn 2 hit >= Turn 1 prompt ({} < {})",
            out_a2.radix_hit_tokens,
            out_a1.prompt_tokens
        );

        // Different image with identical base salt and identical prompt tokens MUST NOT hit!
        let out_b = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_1,
                media: std::slice::from_ref(&img_b),
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(
            out_b.radix_hit_tokens, 0,
            "backend {backend:?} different image must never cross-hit image A prefix"
        );

        // Confidential `no_disk_cache = true` must stay uncached and write 0 disk bytes.
        let priv_radix = RadixPrefixCache::with_nvme_limit(dev.clone(), 1, Some(nvme_dir), 1024 * 1024);
        let priv_env = EngineSubmitEnvelope {
            cache_salt: "tenant-mm".to_owned(),
            no_disk_cache: true,
            ..Default::default()
        };
        let out_priv = model.generate_chat(
            &dev,
            &priv_radix,
            &GenerateChatRequest {
                messages: &msgs_1,
                media: std::slice::from_ref(&img_a),
                params: &params,
                envelope: &priv_env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(out_priv.radix_hit_tokens, 0);
        assert_eq!(out_priv.disk_write_bytes, 0);
        assert_eq!(priv_radix.l3_disk_used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn multimodal_incremental_images_reuse_vision_features_across_mm_salts_and_purge_volatile()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};
    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::tests::write_safetensors;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::runtime::vision::{
        EncodedMediaSpan, MediaAttachment, MediaKind, MultimodalEncoder, mix_media_attachments_salt,
    };

    struct CountingStubEncoder {
        hidden_size: usize,
        num_tokens: usize,
        calls: Arc<AtomicUsize>,
    }

    impl MultimodalEncoder for CountingStubEncoder {
        fn supported_kinds(&self) -> &[MediaKind] {
            &[MediaKind::Image]
        }

        fn output_hidden_size(&self) -> usize {
            self.hidden_size
        }

        fn encode_media(
            &self,
            _device: &HalDevice,
            attachment: &MediaAttachment,
        ) -> Result<EncodedMediaSpan, InferError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut emb = vec![0.01f32; self.num_tokens * self.hidden_size];
            let target_dim = usize::from(attachment.sha256[0]) % self.hidden_size;
            for tok in 0..self.num_tokens {
                emb[tok * self.hidden_size + target_dim] = 2.0;
            }
            Ok(EncodedMediaSpan {
                kind: MediaKind::Image,
                num_tokens: self.num_tokens,
                hidden_size: self.hidden_size,
                embeddings: emb,
                sha256: attachment.sha256,
                grid_thw: None,
                spatial_merge_size: 1,
            })
        }
    }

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
        "image_token_id": 12,
        "boi_token_id": 11,
        "eoi_token_id": 13,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 11, "content": "<|image>", "special": true},
            {"id": 12, "content": "<|image|>", "special": true},
            {"id": 13, "content": "<image|>", "special": true},
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, " ": 7,
                "u": 8, "s": 9, "\n": 10, "<|image>": 11, "<|image|>": 12, "<image|>": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.4 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], eye_16.clone()),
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

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let img_a = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
    let img_b = MediaAttachment::from_base64(MediaKind::Image, "image/png", "BBBB");
    let img_c = MediaAttachment::from_base64(MediaKind::Image, "image/png", "CCCC");
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 2,
        temperature: 0.0,
        ..Default::default()
    };

    for backend in [AccelBackend::Cpu, AccelBackend::Auto] {
        let dev = HalDevice::initialize(backend, None)?;
        let mut model = CausalLmModel::load_with_quant(
            &dev,
            "mm-inc-reuse".to_owned(),
            dir,
            None,
            arch.clone(),
            QuantizationMode::Float,
        )?;
        let calls = Arc::new(AtomicUsize::new(0));
        model.multimodal.register(Arc::new(CountingStubEncoder {
            hidden_size: 16,
            num_tokens: 3,
            calls: Arc::clone(&calls),
        }));
        let radix = RadixPrefixCache::new(dev.clone(), 64, None);

        // Turn 1: [imgA] with gateway-style :mm:<64hex> cache_salt.
        let mut env_t1 = EngineSubmitEnvelope {
            cache_salt: "tenant-inc".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        mix_media_attachments_salt(&mut env_t1, std::slice::from_ref(&img_a));
        let msgs_t1 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "<|image_pad|> hello".to_owned(),
        }];
        let _ = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_t1,
                media: std::slice::from_ref(&img_a),
                params: &params,
                envelope: &env_t1,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Turn 2: [imgA, imgB] with a DIFFERENT :mm:<64hex> suffix.
        // imgA must hit the vision feature cache (0 re-encodes); only imgB encodes (+1).
        let mut env_t2 = EngineSubmitEnvelope {
            cache_salt: "tenant-inc".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        let media_t2 = [img_a.clone(), img_b.clone()];
        mix_media_attachments_salt(&mut env_t2, &media_t2);
        assert_ne!(env_t1.cache_salt, env_t2.cache_salt);
        let msgs_t2 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "<|image_pad|> <|image_pad|> compare".to_owned(),
        }];
        let out_t2 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_t2,
                media: &media_t2,
                params: &params,
                envelope: &env_t2,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "backend {backend:?}: imgA must not be re-encoded when appending imgB"
        );
        assert_eq!(out_t2.radix_hit_tokens, 0);
        let stats_t2 = model.multimodal.feature_cache_stats();
        assert_eq!(stats_t2.entries, 2);
        assert_eq!(stats_t2.hits, 1);

        // Confidential request (`no_disk_cache: true`) with explicit same base salt + :mm: suffix:
        // must volatile-zeroize & purge its own entry without deleting non-confidential tenant-inc cache.
        let mut env_priv = EngineSubmitEnvelope {
            cache_salt: "tenant-inc".to_owned(),
            no_disk_cache: true,
            ..Default::default()
        };
        mix_media_attachments_salt(&mut env_priv, std::slice::from_ref(&img_c));
        let out_priv = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_t1,
                media: std::slice::from_ref(&img_c),
                params: &params,
                envelope: &env_priv,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(out_priv.disk_write_bytes, 0);
        assert_eq!(out_priv.radix_hit_tokens, 0);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let stats_priv = model.multimodal.feature_cache_stats();
        assert_eq!(stats_priv.entries, 2);
        assert!(stats_priv.volatile_zeroized_entries >= 1);
        assert!(stats_priv.volatile_zeroized_floats > 0);

        // Non-confidential Turn 3 with [imgA, imgB] still hits both cached vision features.
        let _ = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_t2,
                media: &media_t2,
                params: &params,
                envelope: &env_t2,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "backend {backend:?}: non-confidential cached features must survive confidential purge"
        );
    }
    Ok(())
}

fn build_interleave_test_model_dir(
    dir: &std::path::Path,
    max_pos: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    let cfg = format!(
        r#"{{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": {max_pos},
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6,
                "h": 7, "i": 8, "l": 9, "o": 10, "w": 11, "r": 12, " ": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_64 = vec![1.0f32; 64];
    let ones_16 = vec![1.0f32; 16];
    let mut embed = make_f32(16 * 64, 1, 0.03);
    // Keep `<|im_end|>` (token 15) strongly negative so synthetic decode runs full length.
    for v in &mut embed[15 * 64..16 * 64] {
        *v = -1.5;
    }
    let mut owned_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, 64], embed),
        ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        owned_tensors.push((format!("{p}.input_layernorm.weight"), vec![64], ones_64.clone()));
        owned_tensors.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![64, 64],
            make_f32(64 * 64, 10 + l, 0.02),
        ));
        owned_tensors.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![32, 64],
            make_f32(32 * 64, 12 + l, 0.02),
        ));
        owned_tensors.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![32, 64],
            make_f32(32 * 64, 14 + l, 0.02),
        ));
        owned_tensors.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![64, 64],
            make_f32(64 * 64, 16 + l, 0.02),
        ));
        owned_tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![16], ones_16.clone()));
        owned_tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![16], ones_16.clone()));
        owned_tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], ones_64.clone()));
        owned_tensors.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![128, 64],
            make_f32(128 * 64, 18 + l, 0.02),
        ));
        owned_tensors.push((
            format!("{p}.mlp.up_proj.weight"),
            vec![128, 64],
            make_f32(128 * 64, 20 + l, 0.02),
        ));
        owned_tensors.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![64, 128],
            make_f32(64 * 128, 22 + l, 0.02),
        ));
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = owned_tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)?;
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn metal_multi_slot_priority_interleaving_and_greedy_token_parity()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::scheduler::radix::RadixPrefixCache;

    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if dev.backend() != AccelBackend::Metal {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    build_interleave_test_model_dir(tmp.path(), 512)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let model = Arc::new(CausalLmModel::load_with_quant(
        &dev,
        "metal-interleave".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?);
    let Some(graph) = model.metal_graph() else {
        return Err("expected MetalCausalGraph on Apple Silicon".into());
    };
    assert!(graph.kv_slot_count() > 1, "expected multi-slot MetalCausalGraph");

    let radix = Arc::new(RadixPrefixCache::new(dev.clone(), 16, None));
    let cancel = Arc::new(AtomicBool::new(false));
    let long_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world abcdef ".repeat(12),
    }];
    let short_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hi".to_owned(),
    }];
    let params_low = SamplingParams {
        max_tokens: 32,
        temperature: 0.0,
        ..Default::default()
    };
    let params_high = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let env_solo_low = EngineSubmitEnvelope {
        cache_salt: "solo-low".to_owned(),
        priority: -10,
        ..Default::default()
    };
    let env_solo_high = EngineSubmitEnvelope {
        cache_salt: "solo-high".to_owned(),
        priority: 10,
        ..Default::default()
    };

    // 1. Capture deterministic greedy solo baselines.
    let solo_low = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &long_msgs,
            media: &[],
            params: &params_low,
            envelope: &env_solo_low,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let solo_high = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &short_msgs,
            media: &[],
            params: &params_high,
            envelope: &env_solo_high,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert_eq!(solo_low.completion_tokens, 32);
    assert_eq!(solo_high.completion_tokens, 4);
    assert!(!solo_low.text.is_empty());
    assert!(!solo_high.text.is_empty());

    // 2. Priority interleaving: Low (long) + High (short) started right after Low emits token 1.
    #[derive(Default)]
    struct PrioRace {
        low_emitted: usize,
        high_finished_at_low_tokens: Option<usize>,
    }
    let race = Arc::new((Mutex::new(PrioRace::default()), Condvar::new()));
    let prep_low = model.prepare_chat(&long_msgs, false, None, None, None)?;
    let prep_high = model.prepare_chat(&short_msgs, false, None, None, None)?;

    let m_h = Arc::clone(&model);
    let r_h = Arc::clone(&radix);
    let c_h = Arc::clone(&cancel);
    let race_h = Arc::clone(&race);
    let msgs_h = short_msgs.clone();
    let t_high = std::thread::spawn(move || {
        {
            let mut st = match race_h.0.lock() {
                Ok(g) => g,
                Err(_) => return Err("race lock poisoned".to_owned()),
            };
            while st.low_emitted == 0 {
                st = match race_h.1.wait(st) {
                    Ok(g) => g,
                    Err(_) => return Err("race wait poisoned".to_owned()),
                };
            }
        }
        let env = EngineSubmitEnvelope {
            cache_salt: "conc-high".to_owned(),
            priority: 10,
            ..Default::default()
        };
        let req = GenerateChatRequest {
            messages: &msgs_h,
            media: &[],
            params: &params_high,
            envelope: &env,
            cancel: &c_h,
        };
        let out = m_h
            .generate_prepared_chat(&req, None, prep_high, None, &r_h, |_| {})
            .map_err(|e| e.to_string())?;
        if let Ok(mut st) = race_h.0.lock() {
            st.high_finished_at_low_tokens = Some(st.low_emitted);
        }
        Ok(out)
    });

    let m_l = Arc::clone(&model);
    let r_l = Arc::clone(&radix);
    let c_l = Arc::clone(&cancel);
    let race_l = Arc::clone(&race);
    let msgs_l = long_msgs.clone();
    let params_l = params_low.clone();
    let t_low = std::thread::spawn(move || {
        let env = EngineSubmitEnvelope {
            cache_salt: "conc-low".to_owned(),
            priority: -10,
            ..Default::default()
        };
        let req = GenerateChatRequest {
            messages: &msgs_l,
            media: &[],
            params: &params_l,
            envelope: &env,
            cancel: &c_l,
        };
        m_l.generate_prepared_chat(&req, None, prep_low, None, &r_l, |_| {
            if let Ok(mut st) = race_l.0.lock() {
                st.low_emitted = st.low_emitted.saturating_add(1);
                if st.low_emitted == 1 {
                    race_l.1.notify_all();
                }
            }
        })
        .map_err(|e| e.to_string())
    });

    let out_high = t_high.join().map_err(|_| "high thread panicked")??;
    let out_low = t_low.join().map_err(|_| "low thread panicked")??;
    assert_eq!(out_high.text, solo_high.text);
    assert_eq!(out_low.text, solo_low.text);

    let finished_at = race
        .0
        .lock()
        .map_err(|_| "race lock poisoned")?
        .high_finished_at_low_tokens
        .ok_or("high priority did not record completion")?;
    assert!(
        finished_at < solo_low.completion_tokens,
        "High priority must preempt and complete before Low finishes (finished at low_emitted={finished_at}/{})",
        solo_low.completion_tokens
    );

    let stats_after_prio = model.batch_runtime_stats();
    assert_eq!(stats_after_prio.active_leased_slots, 0);
    assert!(
        stats_after_prio.interleaved_slot_switches >= 2,
        "expected step-level multi-slot switches, got {stats_after_prio:?}"
    );
    assert!(stats_after_prio.planner_steps_committed > 0);
    {
        let guard = model
            .metal_kv_prefix
            .lock()
            .map_err(|_| "prefix lock poisoned")?;
        let low_slots = guard.slots_for_salt("conc-low");
        let high_slots = guard.slots_for_salt("conc-high");
        assert_eq!(low_slots.len(), 1);
        assert_eq!(high_slots.len(), 1);
        assert_ne!(low_slots[0], high_slots[0], "concurrent requests must use distinct GPU KV slots");
    }

    // 3. Equal-priority concurrent ping-pong step interleaving + greedy parity check.
    let eq_params = SamplingParams {
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };
    let solo_eq = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &short_msgs,
            media: &[],
            params: &eq_params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "eq-solo".to_owned(),
                ..Default::default()
            },
            cancel: &cancel,
        },
        |_| {},
    )?;
    let switches_before = model.batch_runtime_stats().interleaved_slot_switches;
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::with_capacity(2);
    for (idx, salt) in ["eq-a", "eq-b"].into_iter().enumerate() {
        let m = Arc::clone(&model);
        let r = Arc::clone(&radix);
        let b = Arc::clone(&barrier);
        let prep = m.prepare_chat(
            if idx == 0 { &long_msgs } else { &short_msgs },
            false,
            None,
            None,
            None,
        )?;
        let msgs_c = if idx == 0 {
            long_msgs.clone()
        } else {
            short_msgs.clone()
        };
        let p_c = if idx == 0 {
            params_low.clone()
        } else {
            eq_params.clone()
        };
        handles.push(std::thread::spawn(move || {
            let env = EngineSubmitEnvelope {
                cache_salt: salt.to_owned(),
                ..Default::default()
            };
            let req_cancel = Arc::new(AtomicBool::new(false));
            let req = GenerateChatRequest {
                messages: &msgs_c,
                media: &[],
                params: &p_c,
                envelope: &env,
                cancel: &req_cancel,
            };
            b.wait();
            m.generate_prepared_chat(&req, None, prep, None, &r, |_| {})
                .map_err(|e| e.to_string())
        }));
    }
    let out_a = handles
        .remove(0)
        .join()
        .map_err(|_| "eq-a thread panicked")??;
    let out_b = handles
        .remove(0)
        .join()
        .map_err(|_| "eq-b thread panicked")??;
    assert_eq!(out_a.text, solo_low.text);
    assert_eq!(out_b.text, solo_eq.text);
    let final_stats = model.batch_runtime_stats();
    assert_eq!(final_stats.active_leased_slots, 0);
    assert!(
        final_stats.interleaved_slot_switches >= switches_before + 4,
        "equal-priority concurrent runs must step-interleave across slots: before={switches_before}, after={final_stats:?}"
    );
    {
        let guard = model
            .metal_kv_prefix
            .lock()
            .map_err(|_| "prefix lock poisoned")?;
        let eq_a_slots = guard.slots_for_salt("eq-a");
        let eq_b_slots = guard.slots_for_salt("eq-b");
        assert_eq!(eq_a_slots.len(), 1);
        assert_eq!(eq_b_slots.len(), 1);
        assert_ne!(eq_a_slots[0], eq_b_slots[0]);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn metal_cascading_cancel_under_10ms_and_recovers_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::scheduler::radix::RadixPrefixCache;

    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if dev.backend() != AccelBackend::Metal {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    build_interleave_test_model_dir(tmp.path(), 256)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "metal-cancel".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    if model.metal_graph().is_none() {
        return Ok(());
    }
    let radix = RadixPrefixCache::new(dev.clone(), 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 24,
        temperature: 0.0,
        ..Default::default()
    };

    // Baseline solo completion before cancellation.
    let no_cancel = Arc::new(AtomicBool::new(false));
    let baseline = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "baseline".to_owned(),
                ..Default::default()
            },
            cancel: &no_cancel,
        },
        |_| {},
    )?;

    for (case_idx, no_disk) in [false, true].into_iter().enumerate() {
        let cancel = Arc::new(AtomicBool::new(false));
        let t_cancel: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
        let seen = AtomicUsize::new(0);
        let env = EngineSubmitEnvelope {
            cache_salt: format!("cancel-case-{case_idx}"),
            no_disk_cache: no_disk,
            ..Default::default()
        };
        let res = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs,
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {
                let n = seen.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 2 {
                    if let Ok(mut guard) = t_cancel.lock() {
                        *guard = Some(Instant::now());
                    }
                    cancel.store(true, Ordering::Release);
                }
            },
        );
        assert!(matches!(res, Err(InferError::Cancelled)), "case {case_idx}: expected Cancelled, got {res:?}");
        let triggered = t_cancel
            .lock()
            .map_err(|_| "t_cancel lock poisoned")?
            .ok_or("cancellation callback did not fire")?;
        let elapsed = triggered.elapsed();
        assert!(
            elapsed < Duration::from_millis(10),
            "case {case_idx} (no_disk={no_disk}) cancel latency {:?} exceeded 10ms budget",
            elapsed
        );
        assert_eq!(
            model.lookup_metal_prefix_nonblocking(&env.cache_salt, &[]),
            0
        );
        {
            let guard = model
                .metal_kv_prefix
                .lock()
                .map_err(|_| "prefix lock poisoned")?;
            assert!(
                guard.slots_for_salt(&env.cache_salt).is_empty(),
                "cancelled slot metadata must be scrubbed"
            );
        }
    }

    let stats = model.batch_runtime_stats();
    assert_eq!(stats.active_leased_slots, 0);
    assert_eq!(stats.cancelled_requests_total, 2);

    // Post-cancel healthy request must yield identical baseline output with zero slot leaks/deadlocks.
    let recovered = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "post-cancel".to_owned(),
                ..Default::default()
            },
            cancel: &no_cancel,
        },
        |_| {},
    )?;
    assert_eq!(recovered.text, baseline.text);

    // Concurrent cancel case: `no_disk_cache=true` cancels mid-stream while another slot stays active.
    let long_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world ".repeat(8),
    }];
    let long_params = SamplingParams {
        max_tokens: 28,
        temperature: 0.0,
        ..Default::default()
    };
    let solo_long = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &long_msgs,
            media: &[],
            params: &long_params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "solo-conc-cancel".to_owned(),
                ..Default::default()
            },
            cancel: &no_cancel,
        },
        |_| {},
    )?;

    let model_arc = Arc::new(model);
    let radix_arc = Arc::new(radix);
    let started = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let prep_long = model_arc.prepare_chat(&long_msgs, false, None, None, None)?;
    let prep_priv = model_arc.prepare_chat(&msgs, false, None, None, None)?;

    let m_long = Arc::clone(&model_arc);
    let r_long = Arc::clone(&radix_arc);
    let s_long = Arc::clone(&started);
    let c_long = Arc::clone(&no_cancel);
    let t_long = std::thread::spawn(move || {
        let env = EngineSubmitEnvelope {
            cache_salt: "conc-survivor".to_owned(),
            priority: -10,
            ..Default::default()
        };
        let req = GenerateChatRequest {
            messages: &long_msgs,
            media: &[],
            params: &long_params,
            envelope: &env,
            cancel: &c_long,
        };
        m_long
            .generate_prepared_chat(&req, None, prep_long, None, &r_long, |_| {
                if let Ok(mut g) = s_long.0.lock()
                    && !*g
                {
                    *g = true;
                    s_long.1.notify_all();
                }
            })
            .map_err(|e| e.to_string())
    });

    {
        let mut g = started.0.lock().map_err(|_| "started lock poisoned")?;
        while !*g {
            g = started.1.wait(g).map_err(|_| "started condvar poisoned")?;
        }
    }
    let cancel_priv = Arc::new(AtomicBool::new(false));
    let t_priv_cancel: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let seen_priv = AtomicUsize::new(0);
    let env_priv = EngineSubmitEnvelope {
        cache_salt: "conc-priv-cancel".to_owned(),
        no_disk_cache: true,
        priority: 0,
        ..Default::default()
    };
    let priv_res = model_arc.generate_prepared_chat(
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env_priv,
            cancel: &cancel_priv,
        },
        None,
        prep_priv,
        None,
        &radix_arc,
        |_| {
            let n = seen_priv.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 2 {
                if let Ok(mut guard) = t_priv_cancel.lock() {
                    *guard = Some(Instant::now());
                }
                cancel_priv.store(true, Ordering::Release);
            }
        },
    );
    assert!(matches!(priv_res, Err(InferError::Cancelled)));
    let priv_elapsed = t_priv_cancel
        .lock()
        .map_err(|_| "priv lock poisoned")?
        .ok_or("priv cancel trigger missing")?
        .elapsed();
    assert!(
        priv_elapsed < Duration::from_millis(10),
        "concurrent no_disk_cache cancel latency {:?} exceeded 10ms",
        priv_elapsed
    );

    let survivor_out = t_long.join().map_err(|_| "survivor thread panicked")??;
    assert_eq!(
        survivor_out.text, solo_long.text,
        "concurrent volatile cancel cleanup must never corrupt survivor slot KV"
    );
    assert_eq!(model_arc.batch_runtime_stats().active_leased_slots, 0);
    Ok(())
}

#[test]
fn cpu_cascading_cancel_under_10ms_and_concurrent_parity()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::scheduler::radix::RadixPrefixCache;

    let tmp = tempfile::tempdir()?;
    build_interleave_test_model_dir(tmp.path(), 256)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let model = Arc::new(CausalLmModel::load_with_quant(
        &cpu_dev,
        "cpu-cancel-conc".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::Float,
    )?);
    let radix = Arc::new(RadixPrefixCache::new(cpu_dev.clone(), 16, None));
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 16,
        temperature: 0.0,
        ..Default::default()
    };

    let ok_cancel = Arc::new(AtomicBool::new(false));
    let baseline = model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "cpu-base".to_owned(),
                ..Default::default()
            },
            cancel: &ok_cancel,
        },
        |_| {},
    )?;

    let cancel = Arc::new(AtomicBool::new(false));
    let t_cancel: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let seen = AtomicUsize::new(0);
    let cancel_res = model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "cpu-cancel".to_owned(),
                no_disk_cache: true,
                ..Default::default()
            },
            cancel: &cancel,
        },
        |_| {
            let n = seen.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 2 {
                if let Ok(mut guard) = t_cancel.lock() {
                    *guard = Some(Instant::now());
                }
                cancel.store(true, Ordering::Release);
            }
        },
    );
    assert!(matches!(cancel_res, Err(InferError::Cancelled)));
    let elapsed = t_cancel
        .lock()
        .map_err(|_| "t_cancel lock poisoned")?
        .ok_or("cancel callback missing")?
        .elapsed();
    assert!(
        elapsed < Duration::from_millis(10),
        "CPU cancel latency {:?} exceeded 10ms budget",
        elapsed
    );

    let mut joins = Vec::new();
    for salt in ["cpu-c1", "cpu-c2"] {
        let m = Arc::clone(&model);
        let d = cpu_dev.clone();
        let r = Arc::clone(&radix);
        let msgs_c = msgs.clone();
        let p_c = params.clone();
        let c = Arc::clone(&ok_cancel);
        joins.push(std::thread::spawn(move || {
            let env = EngineSubmitEnvelope {
                cache_salt: salt.to_owned(),
                ..Default::default()
            };
            m.generate_chat(
                &d,
                &r,
                &GenerateChatRequest {
                    messages: &msgs_c,
                    media: &[],
                    params: &p_c,
                    envelope: &env,
                    cancel: &c,
                },
                |_| {},
            )
            .map_err(|e| e.to_string())
        }));
    }
    for j in joins {
        let out = j.join().map_err(|_| "cpu worker panicked")??;
        assert_eq!(out.text, baseline.text);
    }
    Ok(())
}
