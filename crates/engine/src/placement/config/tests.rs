use super::*;
use crate::error::InferError;

#[test]
fn gemma4_and_qwen_vl_vision_configs_parse_and_fill_defaults() -> Result<(), InferError> {
    let gemma4_json = r#"{
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "hidden_size": 2560,
            "num_hidden_layers": 32,
            "num_attention_heads": 8
        },
        "vision_config": {}
    }"#;
    let gemma_cfg = ModelArchConfig::from_json_str(gemma4_json)?;
    assert_eq!(gemma_cfg.vision, Some(VisionConfig::gemma4_default()));
    assert_eq!(gemma_cfg.audio, None);
    assert!(!gemma_cfg.unit_offset_rmsnorm);
    assert_eq!(gemma_cfg.image_token_id, Some(258_880));
    assert_eq!(gemma_cfg.boi_token_id, Some(255_999));
    assert_eq!(gemma_cfg.eoi_token_id, Some(258_882));
    assert_eq!(gemma_cfg.audio_token_id, Some(258_881));
    assert_eq!(gemma_cfg.boa_token_id, None);
    assert_eq!(gemma_cfg.eoa_token_id, None);

    let qwen_vl_json = r#"{
        "model_type": "qwen2_5_vl",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "image_token_id": 151655,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "vision_config": {
            "depth": 32,
            "hidden_size": 1280,
            "intermediate_size": 3420,
            "num_heads": 16,
            "patch_size": 14,
            "spatial_merge_size": 2
        }
    }"#;
    let qwen_cfg = ModelArchConfig::from_json_str(qwen_vl_json)?;
    let qv = qwen_cfg
        .vision
        .as_ref()
        .ok_or_else(|| InferError::InvalidArtifact("missing qwen vision".to_owned()))?;
    assert_eq!(qv.hidden_size, 1280);
    assert_eq!(qv.intermediate_size, 3420);
    assert_eq!(qv.num_hidden_layers, 32);
    assert_eq!(qv.num_attention_heads, 16);
    assert_eq!(qv.head_dim, 80);
    assert_eq!(qv.patch_size, 14);
    assert_eq!(qv.spatial_merge_size, 2);
    assert!(!qv.use_clipped_linears);
    assert_eq!(qwen_cfg.image_token_id, Some(151_655));
    assert_eq!(qwen_cfg.boi_token_id, Some(151_652));
    assert_eq!(qwen_cfg.eoi_token_id, Some(151_653));
    assert_eq!(qwen_cfg.audio_token_id, None);
    assert_eq!(qwen_cfg.boa_token_id, None);
    assert_eq!(qwen_cfg.eoa_token_id, None);
    Ok(())
}

#[test]
fn gemma4_audio_config_and_token_ids_parse_and_fill_defaults() -> Result<(), InferError> {
    let gemma4_audio_json = r#"{
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "hidden_size": 1536,
            "num_hidden_layers": 32,
            "num_attention_heads": 8
        },
        "audio_config": {}
    }"#;
    let cfg = ModelArchConfig::from_json_str(gemma4_audio_json)?;
    assert_eq!(cfg.vision, None);
    assert_eq!(cfg.audio, Some(AudioConfig::gemma4_default()));
    assert_eq!(cfg.boa_token_id, Some(256_000));
    assert_eq!(cfg.audio_token_id, Some(258_881));
    assert_eq!(cfg.eoa_token_id, Some(258_883));
    assert_eq!(cfg.image_token_id, None);

    let token_only_json = r#"{
        "model_type": "gemma4",
        "vocab_size": 262144,
        "hidden_size": 1536,
        "num_hidden_layers": 16,
        "num_attention_heads": 8,
        "audio_token_id": 259001
    }"#;
    let tok_cfg = ModelArchConfig::from_json_str(token_only_json)?;
    assert_eq!(tok_cfg.audio, None);
    assert_eq!(tok_cfg.boa_token_id, Some(256_000));
    assert_eq!(tok_cfg.audio_token_id, Some(259_001));
    assert_eq!(tok_cfg.eoa_token_id, Some(258_883));
    Ok(())
}

#[test]
fn phase2a_moe_routing_sparse_layers_rope_scaling_and_fail_fast() -> Result<(), InferError> {
    let base_default = ModelArchConfig::default();
    assert_eq!(base_default.moe_routing_kind, MoeRoutingKind::SoftmaxTopK);
    assert!(!base_default.is_layer_moe(0));
    assert!((base_default.rope_attn_factor() - 1.0).abs() < 1e-6);

    // Alternating Dense/MoE + SqrtSoftplus + swiglu_limit + YaRN mscale/mscale_all_dim
    let gpt_oss_json = r#"{
        "model_type": "gpt_oss",
        "vocab_size": 201088,
        "hidden_size": 2880,
        "intermediate_size": 2880,
        "moe_intermediate_size": 2880,
        "num_hidden_layers": 6,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "num_local_experts": 32,
        "experts_per_token": 4,
        "scoring_func": "sqrtsoftplus",
        "swiglu_limit": 7.0,
        "mlp_only_layers": [0],
        "decoder_sparse_step": 2,
        "max_position_embeddings": 131072,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096
        }
    }"#;
    let oss = ModelArchConfig::from_json_str(gpt_oss_json)?;
    assert_eq!(oss.moe_routing_kind, MoeRoutingKind::SqrtSoftplus);
    assert!(!oss.router_score_func_sigmoid);
    assert_eq!(oss.swiglu_limit, Some(7.0));
    assert_eq!(oss.num_experts, 32);
    assert_eq!(oss.num_experts_per_tok, 4);
    assert_eq!(oss.mlp_only_layers, vec![0]);
    assert_eq!(oss.decoder_sparse_step, Some(2));
    assert!(!oss.is_layer_moe(0));
    assert!(oss.is_layer_moe(1));
    assert!(!oss.is_layer_moe(2));
    assert!(oss.is_layer_moe(3));
    assert!(!oss.is_layer_moe(6));
    assert_eq!(oss.rope_beta_fast, Some(32.0));
    assert_eq!(oss.rope_beta_slow, Some(1.0));
    assert_eq!(oss.rope_mscale, Some(1.0));
    assert_eq!(oss.rope_mscale_all_dim, Some(1.0));
    assert_eq!(oss.rope_original_max_position_embeddings, Some(4096));
    assert_eq!(oss.rope_orig_max_pos, Some(4096));
    assert!((oss.rope_attn_factor() - 1.0).abs() < 1e-6);

    let mut yarn_mscale_only = oss.clone();
    yarn_mscale_only.rope_mscale = Some(2.0);
    yarn_mscale_only.rope_mscale_all_dim = None;
    let expected_mscale = (0.1 * 2.0 * 32.0_f64.ln() + 1.0) as f32;
    assert!((yarn_mscale_only.rope_attn_factor() - expected_mscale).abs() < 1e-5);
    yarn_mscale_only.rope_attention_factor = Some(1.25);
    assert!((yarn_mscale_only.rope_attn_factor() - 1.25).abs() < 1e-6);

    // SigmoidBiasNoauxTc via topk_method=noaux_tc + first_k_dense_replace
    let noaux_json = r#"{
        "model_type": "glm4_moe",
        "vocab_size": 151552,
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "first_k_dense_replace": 1
    }"#;
    let noaux = ModelArchConfig::from_json_str(noaux_json)?;
    assert_eq!(noaux.moe_routing_kind, MoeRoutingKind::SigmoidBiasNoauxTc);
    assert!(noaux.router_score_func_sigmoid);
    assert_eq!(noaux.mlp_only_layers, vec![0]);
    assert!(!noaux.is_layer_moe(0));
    assert!(noaux.is_layer_moe(1));

    // Llama3 and Dynamic RoPE scaling
    let llama3_json = r#"{
        "model_type": "llama",
        "vocab_size": 128256,
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "head_dim": 128,
        "max_position_embeddings": 131072,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    }"#;
    let llama3 = ModelArchConfig::from_json_str(llama3_json)?;
    assert_eq!(llama3.rope_low_freq_factor, Some(1.0));
    assert_eq!(llama3.rope_high_freq_factor, Some(4.0));
    assert_eq!(llama3.rope_original_max_position_embeddings, Some(8192));
    let (l3_freqs, l3_attn) = llama3.compute_rope_inv_freqs(128, 128, None, 16384);
    assert!((l3_attn - 1.0).abs() < 1e-6);
    assert!((l3_freqs[0] - 1.0).abs() < 1e-9);
    assert!(l3_freqs[63] < 1.0 / 500_000.0);

    let dyn_cfg = ModelArchConfig {
        head_dim: 64,
        max_position_embeddings: 4096,
        rope_type: Some("dynamic".to_owned()),
        rope_scaling_factor: Some(2.0),
        rope_original_max_position_embeddings: Some(4096),
        ..Default::default()
    };
    let (dyn_short, _) = dyn_cfg.compute_rope_inv_freqs(64, 64, None, 4096);
    let (dyn_long, _) = dyn_cfg.compute_rope_inv_freqs(64, 64, None, 8192);
    assert!(dyn_long[1] < dyn_short[1]);

    // Legacy non-Transformer architectures MUST remain Fail-Fast.
    for bad_json in [
        r#"{"model_type":"legacy_rnn","vocab_size":100,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2}"#,
        r#"{"model_type":"rnn","vocab_size":100,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2}"#,
        r#"{"model_type":"lstm","vocab_size":100,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2}"#,
        r#"{"model_type":"rwkv","vocab_size":100,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2}"#,
        r#"{"model_type":"t5","vocab_size":100,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2}"#,
        r#"{"model_type":"whisper","vocab_size":100,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2}"#,
    ] {
        assert!(matches!(
            ModelArchConfig::from_json_str(bad_json),
            Err(InferError::UnsupportedArchitecture(_))
        ));
    }
    Ok(())
}

#[test]
fn phase2c_mla_dsa_mhc_engram_dspark_and_qwen4_qsa_parse_cleanly() -> Result<(), InferError> {
    let deepseek_v4_json = r#"{
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
        "vocab_size": 129280,
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "o_lora_rank": 512,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 2048,
        "compress_ratios": [1, 4],
        "mhc_streams": 4,
        "mhc_sinkhorn_iters": 20,
        "engram_layer_ids": [2, 6],
        "engram_ngram_size": 3,
        "engram_table_dim": 1280,
        "dspark_block_size": 64
    }"#;
    let ds = ModelArchConfig::from_json_str(deepseek_v4_json)?;
    assert_eq!(ds.family, ModelFamily::Llama);
    assert!(ds.is_mla());
    assert_eq!(ds.kv_lora_rank, 512);
    assert_eq!(ds.q_lora_rank, 1536);
    assert_eq!(ds.qk_nope_head_dim, 128);
    assert_eq!(ds.qk_rope_head_dim, 64);
    assert_eq!(ds.v_head_dim, 128);
    assert_eq!(ds.o_lora_rank, 512);
    assert_eq!(ds.index_n_heads, 64);
    assert_eq!(ds.index_head_dim, 128);
    assert_eq!(ds.index_topk, 2048);
    assert_eq!(ds.compress_ratios, vec![1, 4]);
    assert_eq!(ds.mhc_streams, 4);
    assert_eq!(ds.mhc_sinkhorn_iters, 20);
    assert_eq!(ds.engram_layer_ids, vec![2, 6]);
    assert_eq!(ds.engram_ngram_size, 3);
    assert_eq!(ds.engram_table_dim, 1280);
    assert_eq!(ds.dspark_block_size, 64);
    assert!(ds.estimated_param_count() > 0);

    let glm_dsa_json = r#"{
        "model_type": "glm_moe_dsa",
        "vocab_size": 151552,
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "kv_lora_rank": 512,
        "q_lora_rank": null,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 1024
    }"#;
    let glm = ModelArchConfig::from_json_str(glm_dsa_json)?;
    assert!(glm.is_mla());
    assert_eq!(glm.q_lora_rank, 0);
    assert_eq!(glm.index_n_heads, 32);
    assert_eq!(glm.index_topk, 1024);

    let qwen4_qsa_json = r#"{
        "model_type": "qwen4_moe",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "head_dim": 128,
        "hc_count": 4,
        "hc_lowrank": 320,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2048,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4
    }"#;
    let q4 = ModelArchConfig::from_json_str(qwen4_qsa_json)?;
    assert!(q4.is_qwen4);
    assert_eq!(q4.hc_count, 4);
    assert_eq!(q4.hc_lowrank, 320);
    assert_eq!(q4.ple_layer_ids, vec![2]);
    assert_eq!(q4.indexer_n_heads, 4);
    assert_eq!(q4.indexer_kv_heads, 1);
    assert_eq!(q4.indexer_head_dim, 128);
    assert_eq!(q4.indexer_budget, 2048);
    assert_eq!(q4.indexer_compress_ratio, 4);
    Ok(())
}

#[test]
fn phase2c_mamba2_nope_sink_and_modernbert_parse_cleanly() -> Result<(), InferError> {
    let mamba2_json = r#"{
        "model_type": "mamba2",
        "architectures": ["Mamba2ForCausalLM"],
        "vocab_size": 50277,
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "state_size": 128,
        "num_heads": 64,
        "head_dim": 64,
        "n_groups": 8,
        "conv_kernel": 4,
        "expand": 2
    }"#;
    let m2 = ModelArchConfig::from_json_str(mamba2_json)?;
    assert_eq!(m2.ssm_state_size, 128);
    assert_eq!(m2.ssm_num_heads, 64);
    assert_eq!(m2.ssm_head_dim, 64);
    assert_eq!(m2.ssm_ngroups, 8);
    assert_eq!(m2.ssm_conv_kernel, 4);
    assert_eq!(m2.ssm_expand, 2);
    assert!(m2.is_mamba2_layer(0));
    assert!(m2.is_mamba2_layer(3));
    assert!(!m2.is_mamba2_layer(4));
    assert!(!m2.is_mla());

    let nemotron_json = r#"{
        "model_type": "nemotron_h",
        "vocab_size": 131072,
        "hidden_size": 4096,
        "num_hidden_layers": 6,
        "num_attention_heads": 32,
        "hybrid_override_pattern": "M-M*M-",
        "ssm_state_size": 128,
        "mamba_num_heads": 128,
        "mamba_head_dim": 64,
        "n_groups": 8,
        "conv_kernel": 4,
        "expand": 2
    }"#;
    let nemo = ModelArchConfig::from_json_str(nemotron_json)?;
    assert_eq!(nemo.hybrid_override_pattern.as_deref(), Some("M-M*M-"));
    assert_eq!(nemo.ssm_num_heads, 128);
    assert!(nemo.is_mamba2_layer(0));
    assert!(!nemo.is_mamba2_layer(1));
    assert!(nemo.is_mamba2_layer(2));
    assert!(!nemo.is_mamba2_layer(3));
    assert!(nemo.is_mamba2_layer(4));
    assert!(!nemo.is_mamba2_layer(5));

    let jamba_json = r#"{
        "model_type": "jamba",
        "vocab_size": 65536,
        "hidden_size": 4096,
        "num_hidden_layers": 3,
        "num_attention_heads": 32,
        "layers_block_type": ["mamba", "attention", "mamba"],
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_expand": 2
    }"#;
    let jamba = ModelArchConfig::from_json_str(jamba_json)?;
    assert!(jamba.is_mamba2_layer(0));
    assert!(!jamba.is_mamba2_layer(1));
    assert!(jamba.is_mamba2_layer(2));

    let smollm3_json = r#"{
        "model_type": "smollm3",
        "vocab_size": 128256,
        "hidden_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "no_rope_layers": [1, 1, 1, 0, 1, 1, 1, 0]
    }"#;
    let smol = ModelArchConfig::from_json_str(smollm3_json)?;
    assert!(!smol.is_nope_layer(0));
    assert!(!smol.is_nope_layer(2));
    assert!(smol.is_nope_layer(3));
    assert!(smol.is_nope_layer(7));

    let llama4_json = r#"{
        "model_type": "llama4",
        "text_config": {
            "model_type": "llama4_text",
            "vocab_size": 202048,
            "hidden_size": 5120,
            "num_hidden_layers": 8,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "no_rope_layer_interval": 4,
            "attn_temperature_tuning": true,
            "floor_scale": 8192,
            "attn_scale": 0.1,
            "has_attention_sinks": true
        }
    }"#;
    let l4 = ModelArchConfig::from_json_str(llama4_json)?;
    assert!(!l4.is_nope_layer(0));
    assert!(l4.is_nope_layer(3));
    assert!(l4.is_nope_layer(7));
    assert!(l4.attn_temperature_tuning);
    assert!((l4.attn_scale_floor - 8192.0).abs() < 1e-3);
    assert!((l4.attn_scale - 0.1).abs() < 1e-6);
    assert!(l4.has_attention_sinks);

    let modernbert_json = r#"{
        "model_type": "modernbert",
        "architectures": ["ModernBertModel"],
        "vocab_size": 50368,
        "hidden_size": 768,
        "intermediate_size": 1152,
        "num_hidden_layers": 22,
        "num_attention_heads": 12,
        "norm_eps": 1e-5,
        "local_attention": 128,
        "global_attn_every_n_layers": 3,
        "local_rope_theta": 10000.0,
        "global_rope_theta": 160000.0
    }"#;
    let mb = ModelArchConfig::from_json_str(modernbert_json)?;
    assert_eq!(mb.family, ModelFamily::BertEncoder);
    assert!(mb.is_modernbert);
    assert_eq!(mb.local_attention, Some(128));
    assert_eq!(mb.global_attn_every_n_layers, 3);
    assert_eq!(mb.local_rope_theta, Some(10_000.0));
    assert_eq!(mb.global_rope_theta, Some(160_000.0));
    assert!((mb.rms_norm_eps - 1e-5).abs() < 1e-7);
    Ok(())
}

#[test]
fn deepseek_v2_hf_config_defaults_rope_interleaved_to_true() -> Result<(), InferError> {
    let deepseek_v2_json = r#"{
        "model_type": "deepseek_v2",
        "architectures": ["DeepseekV2ForCausalLM"],
        "vocab_size": 102400,
        "hidden_size": 2048,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 64,
        "norm_topk_prob": false
    }"#;
    let cfg = ModelArchConfig::from_json_str(deepseek_v2_json)?;
    assert!(cfg.is_mla());
    assert!(cfg.rope_interleaved);
    assert!(!cfg.norm_topk_prob);
    assert_eq!(cfg.num_experts, 64);

    let explicit_false_json = r#"{
        "model_type": "deepseek_v2",
        "vocab_size": 102400,
        "hidden_size": 2048,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "rope_interleaved": false
    }"#;
    let explicit_cfg = ModelArchConfig::from_json_str(explicit_false_json)?;
    assert!(!explicit_cfg.rope_interleaved);
    Ok(())
}
