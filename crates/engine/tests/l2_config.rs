use prism_engine::error::InferError;
use prism_engine::placement::config::{ModelArchConfig, ModelFamily, MoeRoutingKind};
use prism_protocol::{AccelBackend, CoprocBackend};

#[test]
fn parses_qwen3_5_0_8b_nested_text_config() -> Result<(), InferError> {
    let json = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": true,
        "eos_token_id": 248044,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_value_head_dim": 128,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "rope_type": "default"
            }
        }
    }"#;
    let cfg = ModelArchConfig::from_json_str(json)?;
    assert_eq!(cfg.family, ModelFamily::Qwen3);
    assert!(cfg.is_qwen35);
    assert!(cfg.is_qwen35());
    assert!(cfg.unit_offset_rmsnorm);
    assert!(cfg.attn_output_gate);
    assert_eq!(cfg.model_type, "qwen3_5_text");
    assert_eq!(cfg.vocab_size, 248320);
    assert_eq!(cfg.hidden_size, 1024);
    assert_eq!(cfg.head_dim, 256);
    assert!((cfg.rope_theta - 10_000_000.0).abs() < 1.0);
    assert!((cfg.partial_rotary_factor - 0.25).abs() < 1e-6);
    assert_eq!(cfg.rotary_dim(), 64);
    assert_eq!(cfg.rope_type.as_deref(), Some("default"));
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_num_key_heads, 16);
    assert_eq!(cfg.linear_num_value_heads, 16);
    assert_eq!(cfg.linear_value_head_dim, 128);
    assert_eq!(cfg.weight_prefix, "model.language_model.");
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.eos_token_ids, vec![248044]);
    assert!(cfg.is_linear_attention_layer(0));
    assert!(!cfg.is_linear_attention_layer(3));
    assert_eq!(cfg.layer_head_dim(3), 256);
    Ok(())
}

#[test]
fn parses_gemma4_12b_nested_text_config() -> Result<(), InferError> {
    let json = r#"{
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "model_type": "gemma4_unified",
        "bos_token_id": 2,
        "eos_token_id": [1, 106],
        "text_config": {
            "model_type": "gemma4_unified_text",
            "vocab_size": 262144,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "final_logit_softcapping": 30.0,
            "attn_logit_softcapping": 50.0,
            "hidden_activation": "gelu_pytorch_tanh",
            "sliding_window": 1024,
            "rope_local_base_freq": 10000.0,
            "rope_scaling": {
                "rope_type": "linear",
                "factor": 8.0
            },
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ]
        }
    }"#;
    let cfg = ModelArchConfig::from_json_str(json)?;
    assert_eq!(cfg.family, ModelFamily::Gemma);
    assert!(!cfg.is_qwen35);
    assert!(cfg.is_gemma4);
    assert!(!cfg.unit_offset_rmsnorm);
    assert!(cfg.attention_k_eq_v);
    assert_eq!(cfg.hidden_act, "gelu_pytorch_tanh");
    assert_eq!(cfg.sliding_window, Some(1024));
    assert_eq!(cfg.global_head_dim, Some(512));
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    assert_eq!(cfg.attn_logit_softcapping, Some(50.0));
    assert_eq!(cfg.rope_local_base_freq, Some(10000.0));
    assert_eq!(cfg.rope_type.as_deref(), Some("linear"));
    assert_eq!(cfg.rope_scaling_factor, Some(8.0));
    assert!(cfg.is_sliding_attention_layer(0));
    assert!(cfg.is_sliding_attention_layer(4));
    assert!(!cfg.is_sliding_attention_layer(5));
    assert_eq!(cfg.layer_head_dim(0), 256);
    assert_eq!(cfg.layer_head_dim(5), 512);
    assert_eq!(cfg.bos_token_id, Some(2));
    assert_eq!(cfg.eos_token_ids, vec![1, 106]);
    Ok(())
}

#[test]
fn builds_rope_cos_sin_cache_for_partial_and_linear_rope() -> Result<(), InferError> {
    let json = r#"{
        "model_type": "qwen3_5_text",
        "vocab_size": 1000,
        "hidden_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "head_dim": 256,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25
        }
    }"#;
    let cfg = ModelArchConfig::from_json_str(json)?;
    assert_eq!(cfg.rotary_dim(), 64);

    let (cos, sin) = cfg.build_rope_cos_sin_cache(4);
    let half = 32;
    assert_eq!(cos.len(), 4 * half);
    assert_eq!(sin.len(), 4 * half);

    // Position 0: cos == 1.0, sin == 0.0
    for i in 0..half {
        assert!((cos[i] - 1.0).abs() < 1e-6);
        assert!(sin[i].abs() < 1e-6);
    }
    // Position 1, dim pair 0: freq = 1.0 -> cos(1.0), sin(1.0)
    assert!((cos[half] - 1.0_f32.cos()).abs() < 1e-6);
    assert!((sin[half] - 1.0_f32.sin()).abs() < 1e-6);
    // Unit-circle identity cos^2 + sin^2 == 1
    for (&c, &s) in cos.iter().zip(sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }

    // Linear rope scaling divides frequency by factor
    let scaled_json = r#"{
        "model_type": "gemma4",
        "vocab_size": 1000,
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "head_dim": 64,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "linear",
            "factor": 4.0
        }
    }"#;
    let scaled_cfg = ModelArchConfig::from_json_str(scaled_json)?;
    let (scos, ssin) = scaled_cfg.build_rope_cos_sin_cache(5);
    let shalf = 32;
    assert_eq!(scos.len(), 5 * shalf);
    // At pos=4 with linear factor=4.0, pair 0 angle is 4 / 4 = 1.0 rad
    assert!((scos[4 * shalf] - 1.0_f32.cos()).abs() < 1e-6);
    assert!((ssin[4 * shalf] - 1.0_f32.sin()).abs() < 1e-6);
    Ok(())
}

#[test]
fn rejects_zero_kv_heads_and_zero_head_dim() {
    let zero_kv = r#"{
        "model_type": "qwen3",
        "vocab_size": 1000,
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 0,
        "head_dim": 64
    }"#;
    assert!(matches!(
        ModelArchConfig::from_json_str(zero_kv),
        Err(InferError::InvalidArtifact(_))
    ));

    let zero_explicit_hd = r#"{
        "model_type": "qwen3",
        "vocab_size": 1000,
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 0
    }"#;
    assert!(matches!(
        ModelArchConfig::from_json_str(zero_explicit_hd),
        Err(InferError::InvalidArtifact(_))
    ));

    let zero_derived_hd = r#"{
        "model_type": "qwen3",
        "vocab_size": 1000,
        "hidden_size": 2,
        "num_hidden_layers": 2,
        "num_attention_heads": 4
    }"#;
    assert!(matches!(
        ModelArchConfig::from_json_str(zero_derived_hd),
        Err(InferError::InvalidArtifact(_))
    ));
}

#[test]
fn open_architecture_classifier_supports_phi3_mistral3_glm4_and_rejects_mla()
-> Result<(), InferError> {
    // Phi-3 / Mistral-3 / GLM-4-MoE parse cleanly without closed-enum rejection,
    // and standard HF fallback rope_theta defaults to 10_000.0 when omitted.
    let phi3_json = r#"{
        "model_type": "phi3",
        "architectures": ["Phi3ForCausalLM"],
        "vocab_size": 32064,
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32
    }"#;
    let phi3 = ModelArchConfig::from_json_str(phi3_json)?;
    assert_eq!(phi3.family, ModelFamily::Llama);
    assert!((phi3.rope_theta - 10_000.0).abs() < 1e-3);

    let mistral3_json = r#"{
        "model_type": "mistral3",
        "architectures": ["Mistral3ForConditionalGeneration"],
        "vocab_size": 131072,
        "hidden_size": 5120,
        "num_hidden_layers": 40,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    }"#;
    let mistral3 = ModelArchConfig::from_json_str(mistral3_json)?;
    assert_eq!(mistral3.family, ModelFamily::Llama);
    assert_eq!(mistral3.rope_type.as_deref(), Some("yarn"));
    assert_eq!(mistral3.rope_orig_max_pos, Some(8192));
    let (ycos, ysin) = mistral3.build_rope_cos_sin_cache(4);
    assert_eq!(ycos.len(), 4 * 64);
    assert!(ycos[0] > 1.0, "YaRN mscale must amplify cos(0) > 1.0");
    assert!(ysin[0].abs() < 1e-6);

    // DeepSeek MLA (`kv_lora_rank`) is natively supported since Phase 2C.
    let mla_json = r#"{
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "vocab_size": 129280,
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "kv_lora_rank": 512
    }"#;
    let mla_cfg = ModelArchConfig::from_json_str(mla_json)?;
    assert_eq!(mla_cfg.kv_lora_rank, 512);
    assert!(mla_cfg.is_mla());
    Ok(())
}

#[test]
fn accepts_phase2c_frontier_models_and_rejects_legacy_non_transformers() -> Result<(), InferError> {
    let deepseek_v4 = ModelArchConfig::from_json_str(
        r#"{"model_type":"deepseek_v4","vocab_size":1000,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":4,"kv_lora_rank":64,"o_lora_rank":32,"index_n_heads":8,"compress_ratios":[1,4],"engram_layer_ids":[1]}"#,
    )?;
    assert_eq!(deepseek_v4.kv_lora_rank, 64);
    assert_eq!(deepseek_v4.o_lora_rank, 32);
    assert_eq!(deepseek_v4.index_n_heads, 8);
    assert_eq!(deepseek_v4.compress_ratios, vec![1, 4]);
    assert_eq!(deepseek_v4.engram_layer_ids, vec![1]);

    let deepseek_v41 = ModelArchConfig::from_json_str(
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41","vocab_size":1000,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":4,"kv_lora_rank":32}}"#,
    )?;
    assert_eq!(deepseek_v41.kv_lora_rank, 32);

    let glm_dsa = ModelArchConfig::from_json_str(
        r#"{"model_type":"glm_moe_dsa","vocab_size":1000,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":4,"index_n_heads":16}"#,
    )?;
    assert_eq!(glm_dsa.index_n_heads, 16);

    for legacy_mt in ["rwkv", "rnn", "lstm", "whisper"] {
        let json = format!(
            r#"{{"model_type":"{legacy_mt}","vocab_size":1000,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":4}}"#
        );
        assert!(matches!(
            ModelArchConfig::from_json_str(&json),
            Err(InferError::UnsupportedArchitecture(_))
        ));
    }
    Ok(())
}

#[test]
fn accel_backend_vulkan_and_coproc_backend_serde_roundtrip() -> Result<(), serde_json::Error> {
    assert_eq!(AccelBackend::Vulkan.as_str(), "vulkan");
    let vk_json = serde_json::to_string(&AccelBackend::Vulkan)?;
    assert_eq!(vk_json, "\"vulkan\"");
    let vk_decoded: AccelBackend = serde_json::from_str(&vk_json)?;
    assert_eq!(vk_decoded, AccelBackend::Vulkan);

    let coproc_cases = [
        (CoprocBackend::AppleAne, "apple_ane"),
        (CoprocBackend::IntelNpu, "intel_npu"),
        (CoprocBackend::AmdXdna, "amd_xdna"),
        (CoprocBackend::QualcommQnn, "qualcomm_qnn"),
        (CoprocBackend::ArmEdgeNpu, "arm_edge_npu"),
        (CoprocBackend::RiscvNpu, "riscv_npu"),
        (CoprocBackend::WindowsMl, "windows_ml"),
    ];
    for (variant, expected_str) in coproc_cases {
        assert_eq!(variant.as_str(), expected_str);
        let encoded = serde_json::to_string(&variant)?;
        assert_eq!(encoded, format!("\"{expected_str}\""));
        let decoded: CoprocBackend = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, variant);
    }
    Ok(())
}

#[test]
fn parses_moe_routing_kinds_swiglu_limit_and_layer_moe_schedule() -> Result<(), InferError> {
    let softmax_cfg = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 1000,
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 2,
            "mlp_only_layers": [3]
        }"#,
    )?;
    assert_eq!(softmax_cfg.moe_routing_kind, MoeRoutingKind::SoftmaxTopK);
    assert!(!softmax_cfg.router_score_func_sigmoid);
    assert_eq!(softmax_cfg.swiglu_limit, None);
    assert_eq!(softmax_cfg.decoder_sparse_step, Some(2));
    assert_eq!(softmax_cfg.mlp_only_layers, vec![3]);
    assert!(!softmax_cfg.is_layer_moe(0));
    assert!(softmax_cfg.is_layer_moe(1));
    assert!(!softmax_cfg.is_layer_moe(2));
    assert!(!softmax_cfg.is_layer_moe(3));
    assert!(!softmax_cfg.is_layer_moe(4));

    let noaux_cfg = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "glm4_moe",
            "vocab_size": 1000,
            "hidden_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 2.5
        }"#,
    )?;
    assert_eq!(noaux_cfg.moe_routing_kind, MoeRoutingKind::SigmoidBiasNoauxTc);
    assert!(noaux_cfg.router_score_func_sigmoid);
    assert!((noaux_cfg.routed_scaling_factor - 2.5).abs() < 1e-6);
    assert!(!noaux_cfg.is_layer_moe(0));
    assert!(noaux_cfg.is_layer_moe(1));
    assert!(noaux_cfg.is_layer_moe(2));

    let sqrt_cfg = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "gpt_oss",
            "vocab_size": 1000,
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_local_experts": 8,
            "experts_per_token": 2,
            "scoring_func": "sqrt_softplus",
            "swiglu_limit": 7.0,
            "mlp_only_layers": [0, 2]
        }"#,
    )?;
    assert_eq!(sqrt_cfg.moe_routing_kind, MoeRoutingKind::SqrtSoftplus);
    assert!(!sqrt_cfg.router_score_func_sigmoid);
    assert_eq!(sqrt_cfg.swiglu_limit, Some(7.0));
    assert!(!sqrt_cfg.is_layer_moe(0));
    assert!(sqrt_cfg.is_layer_moe(1));
    assert!(!sqrt_cfg.is_layer_moe(2));
    assert!(sqrt_cfg.is_layer_moe(3));
    Ok(())
}

#[test]
fn computes_yarn_llama3_and_dynamic_rope_attn_factor_and_inv_freqs() -> Result<(), InferError> {
    let yarn_cfg = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "llama",
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 32768,
            "rope_theta": 10000.0,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 8.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 0.0
            }
        }"#,
    )?;
    let expected_yarn_attn = (0.1 * 8.0_f64.ln() + 1.0) as f32;
    assert!((yarn_cfg.rope_attn_factor() - expected_yarn_attn).abs() < 1e-5);
    let (yarn_freqs, yarn_attn) = yarn_cfg.compute_rope_inv_freqs(64, 64, None, 16384);
    assert_eq!(yarn_freqs.len(), 32);
    assert!((yarn_attn - expected_yarn_attn).abs() < 1e-5);
    let base_freq_last = 1.0 / 10_000.0_f64.powf(62.0 / 64.0);
    assert!(
        (yarn_freqs[0] - 1.0).abs() < 1e-6,
        "YaRN highest-frequency pair must remain unscaled"
    );
    assert!(
        (yarn_freqs[31] - base_freq_last / 8.0).abs() < 1e-7,
        "YaRN lowest-frequency pair must be divided by factor=8.0"
    );

    let mut yarn_override = yarn_cfg.clone();
    yarn_override.rope_attention_factor = Some(1.42);
    assert!((yarn_override.rope_attn_factor() - 1.42).abs() < 1e-6);

    let llama3_cfg = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "llama",
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 65536,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            }
        }"#,
    )?;
    assert!((llama3_cfg.rope_attn_factor() - 1.0).abs() < 1e-6);
    let (l3_freqs, l3_attn) = llama3_cfg.compute_rope_inv_freqs(64, 64, None, 16384);
    assert_eq!(l3_freqs.len(), 32);
    assert!((l3_attn - 1.0).abs() < 1e-6);
    let unscaled_last = 1.0 / 500_000.0_f64.powf(62.0 / 64.0);
    assert!((l3_freqs[0] - 1.0).abs() < 1e-9);
    assert!(
        (l3_freqs[31] - unscaled_last / 8.0).abs() < 1e-10,
        "Llama3 lowest-frequency pair must be scaled by 1/factor"
    );

    let dyn_cfg = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "llama",
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 64,
            "max_position_embeddings": 8192,
            "rope_theta": 10000.0,
            "rope_scaling": {
                "rope_type": "dynamic",
                "factor": 2.0,
                "original_max_position_embeddings": 4096
            }
        }"#,
    )?;
    let (dyn_short, _) = dyn_cfg.compute_rope_inv_freqs(64, 64, None, 4096);
    let (dyn_long, _) = dyn_cfg.compute_rope_inv_freqs(64, 64, None, 8192);
    assert!(dyn_long[1] < dyn_short[1]);
    Ok(())
}
