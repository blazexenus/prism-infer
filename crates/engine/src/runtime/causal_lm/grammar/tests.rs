use llguidance::api::TopLevelGrammar;
use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, QuantizationMode};

use super::*;
use crate::placement::config::ModelArchConfig;
use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};

#[test]
fn active_bitmask_returns_words_only_in_grammar_active_and_host_fallback_in_awaiting_think()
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
        "max_position_embeddings": 32,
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
                "h": 7, "i": 8, "e": 9, "l": 10, "o": 11,
                "<think>": 12, "</think>": 13, "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    let ones16 = vec![1.0f32; 16];
    let ones8 = vec![1.0f32; 8];
    let embed = make_f32(16 * 16, 1, 0.03);
    let qw = make_f32(16 * 16, 2, 0.02);
    let kw = make_f32(8 * 16, 3, 0.02);
    let vw = make_f32(8 * 16, 4, 0.02);
    let ow = make_f32(16 * 16, 5, 0.02);
    let gw = make_f32(32 * 16, 6, 0.02);
    let uw = make_f32(32 * 16, 7, 0.02);
    let dw = make_f32(16 * 32, 8, 0.02);
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], qw),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kw),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], vw),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], ow),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], gw),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], uw),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], dw),
        ],
    )?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "grammar-bitmask".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;
    let plan = StructuredGrammarPlan {
        grammar: TopLevelGrammar::from_regex("a+"),
        delay_until_think_close: true,
        auto_disable_thinking: false,
    };
    let mut awaiting = GrammarController::new(&model, &plan, "<|im_start|>assistant\n", 16)?;
    assert!(awaiting.requires_host_fallback());
    assert!(awaiting.active_bitmask()?.is_none());

    let mut in_think =
        GrammarController::new(&model, &plan, "<|im_start|>assistant\n<think>\n", 16)?;
    assert!(!in_think.requires_host_fallback());
    assert!(in_think.active_bitmask()?.is_none());
    in_think.on_sampled(13, "</think>", &model.tokenizer)?;
    assert_eq!(in_think.phase, ThinkGatePhase::GrammarActive);
    assert!(!in_think.requires_host_fallback());
    let mask = in_think
        .active_bitmask()?
        .ok_or("expected active bitmask in GrammarActive")?;
    assert!(!mask.is_empty());
    assert_ne!((mask[0] >> 4) & 1, 0, "token 'a' (id 4) must be allowed");
    assert_eq!((mask[0] >> 7) & 1, 0, "token 'h' (id 7) must be masked");

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_arch = ModelArchConfig::from_model_dir(dir)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "metal-device-sample".to_owned(),
        dir,
        None,
        auto_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let radix = crate::scheduler::radix::RadixPrefixCache::new(auto_dev.clone(), 8, None);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sto_params = crate::runtime::causal_lm::SamplingParams {
        max_tokens: 4,
        temperature: 0.7,
        top_p: 0.9,
        top_k: 8,
        repetition_penalty: 1.15,
        seed: 42,
        ..Default::default()
    };
    let env = prism_protocol::EngineSubmitEnvelope::default();
    let msgs = [crate::runtime::tokenizer::ChatMessageInput {
        role: "user".to_owned(),
        content: "hi".to_owned(),
    }];
    let req = crate::runtime::causal_lm::GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &sto_params,
        envelope: &env,
        cancel: &cancel,
    };
    let r1 = auto_model.generate_chat(&auto_dev, &radix, &req, |_| {})?;
    let r2 = auto_model.generate_chat(&auto_dev, &radix, &req, |_| {})?;
    assert_eq!(r1.text, r2.text, "seeded device-side sampling must be deterministic");
    let strict_plan = StructuredGrammarPlan {
        grammar: TopLevelGrammar::from_regex("a+"),
        delay_until_think_close: false,
        auto_disable_thinking: false,
    };
    let gr = auto_model.generate_chat_with_grammar(&req, Some(&strict_plan), &radix, |_| {})?;
    assert!(gr.text.chars().all(|c| c == 'a'), "got {:?}", gr.text);
    Ok(())
}
