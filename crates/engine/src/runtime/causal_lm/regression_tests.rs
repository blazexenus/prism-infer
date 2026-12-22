//! Targeted regression tests for causal_lm round-1 fixes.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::TokTrie;
use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

use crate::error::InferError;
use crate::frontend::StructuredGrammarPlan;
use crate::placement::config::ModelArchConfig;
use crate::loader::prism_pack::{PrismWriteTensor, write_prism_v2};
use crate::scheduler::radix::RadixPrefixCache;
use crate::runtime::mla::TreeVerifyMask;
use crate::runtime::tokenizer::ChatMessageInput;

use super::grammar::{GrammarController, ThinkGatePhase, dedup_tok_env_words};
use super::spec_offload::{
    AttnBatchArgs, GdnBatchArgs, forward_full_attn_batch, forward_gdn_batch,
    forward_tree_masked_batch, forward_verify_batch_logits,
};
use super::tests::{make_f32, write_safetensors};
use super::types::{DecodeScratch, LayerAttention, MlpBlock};
use super::{CausalLmModel, GenerateChatRequest, SamplingParams};

fn write_minimal_qwen3_fixture(
    dir: &Path,
    extra_cfg_fields: &str,
) -> Result<(), Box<dyn std::error::Error>> {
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
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "rope_theta": 1000000.0
            {extra_cfg_fields}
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
    write_safetensors(&dir.join("model.safetensors"), &borrowed)
}

#[test]
fn metal_graph_falls_back_on_rope_theta_or_scale_mismatch()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    // Sliding layer with per-layer `rope_local_base_freq` != `rope_theta` is natively supported on Metal.
    let tmp_local = tempfile::tempdir()?;
    write_minimal_qwen3_fixture(
        tmp_local.path(),
        r#", "sliding_window": 4, "layer_types": ["sliding_attention", "full_attention"], "rope_local_base_freq": 10000.0"#,
    )?;
    let arch_local = ModelArchConfig::from_model_dir(tmp_local.path())?;
    let model_local = CausalLmModel::load_with_quant(
        &dev,
        "rope-local-supported".to_owned(),
        tmp_local.path(),
        None,
        arch_local,
        QuantizationMode::W8HadamardAuto,
    )?;
    if dev.backend() == AccelBackend::Metal {
        assert!(
            model_local.metal_graph.is_some(),
            "MetalCausalGraph supports per-layer rope_local_base_freq"
        );
    }

    // Linear rope scaling != 1.0 must also fall back.
    let tmp_scale = tempfile::tempdir()?;
    write_minimal_qwen3_fixture(
        tmp_scale.path(),
        r#", "rope_scaling": {"rope_type": "linear", "factor": 2.0}"#,
    )?;
    let arch_scale = ModelArchConfig::from_model_dir(tmp_scale.path())?;
    let model_scale = CausalLmModel::load_with_quant(
        &dev,
        "rope-scale-mismatch".to_owned(),
        tmp_scale.path(),
        None,
        arch_scale,
        QuantizationMode::W8HadamardAuto,
    )?;
    assert!(
        model_scale.metal_graph.is_none(),
        "MetalCausalGraph must not be built when linear rope_scale != 1.0"
    );

    Ok(())
}

#[test]
fn grammar_controller_fails_closed_and_propagates_errors()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_minimal_qwen3_fixture(tmp.path(), "")?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "grammar-strict".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::Float,
    )?;

    // 1) AwaitingThink must not allow leading whitespace when grammar forbids it.
    let strict_plan = StructuredGrammarPlan {
        grammar: TopLevelGrammar::from_regex("a+"),
        delay_until_think_close: true,
        auto_disable_thinking: false,
    };
    let mut ctrl = GrammarController::new(&model, &strict_plan, "<|im_start|>assistant\n", 16)?;
    assert_eq!(ctrl.phase, ThinkGatePhase::AwaitingThink);
    let mut logits = vec![1.0f32; 16];
    ctrl.apply_mask(&mut logits, "")?;
    assert_eq!(
        logits[6],
        f32::NEG_INFINITY,
        "whitespace token ' ' must be masked in AwaitingThink when grammar forbids leading whitespace"
    );
    assert!(logits[4].is_finite(), "'a' must be allowed by grammar");

    // 2) `on_sampled` returning from AwaitingThink with invalid pending token must fail, not swallow.
    let err = ctrl.on_sampled(7, "h", &model.tokenizer);
    assert!(
        matches!(err, Err(InferError::InvalidRequest(_))),
        "expected InvalidRequest when pending tokens violate grammar, got {err:?}"
    );

    // 3) `on_sampled` exiting InThink with invalid trailing token after </think> must fail, not swallow.
    let mut think_ctrl = GrammarController::new(
        &model,
        &strict_plan,
        "<|im_start|>assistant\n<think>\n",
        16,
    )?;
    assert_eq!(think_ctrl.phase, ThinkGatePhase::InThink);
    let err_trailing = think_ctrl.on_sampled(13, "</think>h", &model.tokenizer);
    assert!(
        matches!(err_trailing, Err(InferError::InvalidRequest(_))),
        "expected InvalidRequest when trailing tokens after </think> violate grammar, got {err_trailing:?}"
    );

    // 4) Empty mask (`mask.num_set() == 0`) must fail closed rather than leaving logits unmasked.
    let impossible_plan = StructuredGrammarPlan {
        grammar: TopLevelGrammar::from_regex("z+"),
        delay_until_think_close: false,
        auto_disable_thinking: false,
    };
    let mut impossible_ctrl =
        GrammarController::new(&model, &impossible_plan, "<|im_start|>assistant\n", 16)?;
    let mut logits2 = vec![1.0f32; 16];
    let mask_err = impossible_ctrl.apply_mask(&mut logits2, "");
    assert!(
        matches!(mask_err, Err(InferError::InvalidRequest(_))),
        "expected InvalidRequest on empty llguidance mask, got {mask_err:?}"
    );

    Ok(())
}

#[test]
fn metal_graph_no_disk_cache_disables_prefix_reuse_and_clears_state()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_minimal_qwen3_fixture(tmp.path(), "")?;
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "metal-privacy".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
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
        content: "hello".to_owned(),
    }];

    // First turn populates cache under salt "user-a" when Metal graph is active.
    let cached_env = EngineSubmitEnvelope {
        cache_salt: "user-a".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let _ = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &cached_env,
            cancel: &cancel,
        },
        |_| {},
    )?;

    // Private turn (`no_disk_cache: true`) with same salt must not reuse prefix and must clear state.
    let private_env = EngineSubmitEnvelope {
        cache_salt: "user-a".to_owned(),
        no_disk_cache: true,
        ..Default::default()
    };
    let out = model.generate_chat(
        &dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &private_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    if dev.backend() == AccelBackend::Metal {
        assert_eq!(out.radix_hit_tokens, 0);
    } else {
        // Non-Metal CPU path allows L2 RAM reuse within the same `cache_salt` while isolating other salts.
        let other_salt_env = EngineSubmitEnvelope {
            cache_salt: "user-b".to_owned(),
            no_disk_cache: true,
            ..Default::default()
        };
        let other_out = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs,
                media: &[],
                params: &params,
                envelope: &other_salt_env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(other_out.radix_hit_tokens, 0);
    }
    let guard = model
        .metal_kv_prefix
        .lock()
        .map_err(|_| "lock poisoned".to_owned())?;
    assert!(
        guard.is_empty(),
        "metal_kv_prefix must be cleared after no_disk_cache=true request"
    );
    Ok(())
}

#[test]
fn metal_graph_multi_slot_kv_and_kv_cache_dtypes_preserve_tenant_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_hal::metal_graph::{PRISM_KV_DTYPE_FP8, PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_INT8};
    use prism_protocol::{KvCacheDtype, ModelSpec};

    let tmp = tempfile::tempdir()?;
    write_minimal_qwen3_fixture(tmp.path(), "")?;
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if dev.backend() != AccelBackend::Metal {
        return Ok(());
    }
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 2,
        temperature: 0.0,
        ..Default::default()
    };

    for (kv_dtype, raw_dtype) in [
        (KvCacheDtype::Int8, PRISM_KV_DTYPE_INT8),
        (KvCacheDtype::Fp16, PRISM_KV_DTYPE_FP16),
        (KvCacheDtype::Fp8, PRISM_KV_DTYPE_FP8),
    ] {
        let mut spec = ModelSpec {
            id: format!("multi-slot-{raw_dtype}"),
            aliases: Vec::new(),
            path: tmp.path().to_string_lossy().into_owned(),
            task: Default::default(),
            quantization: QuantizationMode::W8HadamardAuto,
            kv_cache_dtype: kv_dtype,
            residency: Default::default(),
            max_context_len: 64,
            sla_min_kv_tokens: 64,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let mut placement =
            crate::placement::solver::solve_placement(dev.info(), &Default::default(), &spec, &arch);
        placement.resolved_quantization = QuantizationMode::W8HadamardAuto;
        spec.max_context_len = 64;
        let model = CausalLmModel::load_with_placement(
            &dev,
            tmp.path(),
            None,
            arch.clone(),
            &spec,
            placement,
            Some(64),
        )?;
        let graph = model
            .metal_graph
            .as_ref()
            .ok_or("expected MetalCausalGraph on Apple Silicon")?;
        assert_eq!(graph.kv_cache_dtype(), raw_dtype);
        assert_eq!(
            graph.kv_slot_count(),
            prism_hal::metal_graph::PRISM_MAX_KV_SLOTS
        );

        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let env_a = EngineSubmitEnvelope {
            cache_salt: "tenant-a".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        let env_b = EngineSubmitEnvelope {
            cache_salt: "tenant-b".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        let msgs_a1 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }];
        // Baseline uninterrupted Turn 1 -> Turn 2 for Tenant A.
        let base_env = EngineSubmitEnvelope {
            cache_salt: "baseline-a".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        let base_a1 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_a1,
                media: &[],
                params: &params,
                envelope: &base_env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        let msgs_a2 = vec![
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            },
            ChatMessageInput {
                role: "assistant".to_owned(),
                content: base_a1.text.clone(),
            },
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hi".to_owned(),
            },
        ];
        let base_a2 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_a2,
                media: &[],
                params: &params,
                envelope: &base_env,
                cancel: &cancel,
            },
            |_| {},
        )?;

        let out_a1 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_a1,
                media: &[],
                params: &params,
                envelope: &env_a,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(out_a1.text, base_a1.text);

        // Interleave Tenant B in a separate slot, verify both tenants stay resident simultaneously.
        let msgs_b1 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hi a".to_owned(),
        }];
        let _ = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_b1,
                media: &[],
                params: &params,
                envelope: &env_b,
                cancel: &cancel,
            },
            |_| {},
        )?;
        {
            let guard = model
                .metal_kv_prefix
                .lock()
                .map_err(|_| "lock poisoned".to_owned())?;
            let a_slots = guard.slots_for_salt("tenant-a");
            let b_slots = guard.slots_for_salt("tenant-b");
            assert_eq!(a_slots.len(), 1);
            assert_eq!(b_slots.len(), 1);
            assert_ne!(a_slots[0], b_slots[0], "Tenant A and B must occupy distinct KV slots");
            let a_len = guard.slots[a_slots[0]].as_ref().map_or(0, |s| s.tokens.len());
            assert_eq!(a_len, out_a1.prompt_tokens + out_a1.completion_tokens);
        }

        let out_a2 = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_a2,
                media: &[],
                params: &params,
                envelope: &env_a,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert!(
            out_a2.radix_hit_tokens >= out_a1.prompt_tokens,
            "Tenant A ({raw_dtype}) must reuse its resident GPU KV slot after Tenant B turn"
        );
        assert_eq!(out_a2.radix_hit_tokens, base_a2.radix_hit_tokens);
        assert_eq!(out_a2.text, base_a2.text);

        // Tenant B private turn (`no_disk_cache = true`) scrubs Tenant B's slot but preserves Tenant A's slot!
        let env_b_priv = EngineSubmitEnvelope {
            cache_salt: "tenant-b".to_owned(),
            no_disk_cache: true,
            ..Default::default()
        };
        let _ = model.generate_chat(
            &dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_b1,
                media: &[],
                params: &params,
                envelope: &env_b_priv,
                cancel: &cancel,
            },
            |_| {},
        )?;
        let guard = model
            .metal_kv_prefix
            .lock()
            .map_err(|_| "lock poisoned".to_owned())?;
        assert!(guard.slots_for_salt("tenant-b").is_empty());
        assert!(!guard.slots_for_salt("tenant-a").is_empty());
    }
    Ok(())
}

#[test]
fn load_prism_rejects_mismatched_attn_output_gate_q_proj()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_minimal_qwen3_fixture(tmp.path(), r#", "attn_output_gate": true"#)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let prism_path = tmp.path().join("bad_gate.prism");

    let zeros_64 = vec![0.0f32; 64];
    let embed = make_f32(16 * 64, 1, 0.02);
    // Deliberately write q_proj as [64, 64] instead of [128, 64] when attn_output_gate=true.
    let q_bad = make_f32(64 * 64, 2, 0.02);
    let kv_w = make_f32(32 * 64, 3, 0.02);
    let o_w = make_f32(64 * 64, 4, 0.02);
    let items = vec![
        PrismWriteTensor::F32 {
            name: "model.embed_tokens.weight".to_owned(),
            shape: vec![16, 64],
            data: &embed,
        },
        PrismWriteTensor::F32 {
            name: "model.norm.weight".to_owned(),
            shape: vec![64],
            data: &zeros_64,
        },
        PrismWriteTensor::F32 {
            name: "model.layers.0.input_layernorm.weight".to_owned(),
            shape: vec![64],
            data: &zeros_64,
        },
        PrismWriteTensor::F32 {
            name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
            shape: vec![64, 64],
            data: &q_bad,
        },
        PrismWriteTensor::F32 {
            name: "model.layers.0.self_attn.k_proj.weight".to_owned(),
            shape: vec![32, 64],
            data: &kv_w,
        },
        PrismWriteTensor::F32 {
            name: "model.layers.0.self_attn.v_proj.weight".to_owned(),
            shape: vec![32, 64],
            data: &kv_w,
        },
        PrismWriteTensor::F32 {
            name: "model.layers.0.self_attn.o_proj.weight".to_owned(),
            shape: vec![64, 64],
            data: &o_w,
        },
    ];
    write_prism_v2(&prism_path, &items)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let res = CausalLmModel::load_with_quant(
        &dev,
        "prism-bad-gate".to_owned(),
        tmp.path(),
        Some(&prism_path),
        arch,
        QuantizationMode::Auto,
    );
    assert!(
        matches!(res, Err(InferError::InvalidArtifact(_))),
        "expected InvalidArtifact for .prism q_proj out_dim mismatch, got {}",
        if res.is_ok() { "Ok" } else { "other Err" }
    );
    Ok(())
}

#[test]
fn dedup_tok_env_words_prioritizes_eos_tokens_before_non_eos() {
    let eos_bytes = [vec![TokTrie::SPECIAL_TOKEN_MARKER], b"<|eos|>".to_vec()].concat();
    let mut words = vec![
        b"a".to_vec(),
        eos_bytes.clone(), // lower-index non-EOS token with identical bytes
        b"b".to_vec(),
        eos_bytes.clone(), // primary EOS token
        eos_bytes,         // secondary EOS token sharing identical bytes
    ];
    dedup_tok_env_words(&mut words, &[3, 4]);

    assert!(
        words[1].is_empty(),
        "lower-index non-EOS duplicate must be cleared"
    );
    assert!(!words[3].is_empty(), "primary EOS token must remain intact");
    assert!(
        !words[4].is_empty(),
        "secondary EOS token must remain intact"
    );
    let non_empty: Vec<&Vec<u8>> = words.iter().filter(|w| !w.is_empty()).collect();
    let unique: HashSet<&Vec<u8>> = non_empty.iter().copied().collect();
    assert_eq!(
        non_empty.len(),
        unique.len(),
        "TokTrie word list must have no duplicate non-empty byte sequences"
    );
}

fn assert_logits_close(a: &[f32], b: &[f32], tol: f32, ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (va - vb).abs();
        assert!(
            diff < tol,
            "{ctx}[{idx}]: {va} vs {vb} (diff={diff} >= {tol})"
        );
    }
}

fn write_test_bpe_tokenizer(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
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
    Ok(())
}

#[test]
fn gpt_oss_fused_sparse_moe_and_dense_mlp_parity_across_decode_prefill_and_spec_offload()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let tokens = [0u32, 1, 2, 3, 4];

    // 1) Dense `gpt_oss` parity across decode.rs, prefill.rs, and spec_offload.rs.
    let tmp_dense = tempfile::tempdir()?;
    let dense_cfg = r#"{
        "model_type": "gpt_oss",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true,
        "swiglu_limit": 7.0,
        "eos_token_id": 15
    }"#;
    std::fs::write(tmp_dense.path().join("config.json"), dense_cfg)?;
    write_test_bpe_tokenizer(tmp_dense.path())?;
    let ones_16 = vec![1.0f32; 16];
    let dense_tensors = vec![
        ("model.embed_tokens.weight", vec![16, 16], make_f32(16 * 16, 1, 0.08)),
        ("model.norm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], make_f32(16 * 16, 2, 0.05)),
        ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], make_f32(8 * 16, 3, 0.05)),
        ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], make_f32(8 * 16, 4, 0.05)),
        ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], make_f32(16 * 16, 5, 0.05)),
        ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], make_f32(32 * 16, 6, 0.25)),
        ("model.layers.0.mlp.up_proj.weight", vec![32, 16], make_f32(32 * 16, 7, 0.25)),
        ("model.layers.0.mlp.down_proj.weight", vec![16, 32], make_f32(16 * 32, 8, 0.05)),
    ];
    write_safetensors(&tmp_dense.path().join("model.safetensors"), &dense_tensors)?;
    let dense_arch = ModelArchConfig::from_model_dir(tmp_dense.path())?;
    assert!(dense_arch.is_gpt_oss);
    let dense_model = CausalLmModel::load_with_quant(
        &dev,
        "gpt-oss-dense-parity".to_owned(),
        tmp_dense.path(),
        None,
        dense_arch,
        QuantizationMode::Float,
    )?;
    assert!(dense_model.can_use_batch_prefill(tokens.len(), false, tokens.len()));

    let mut kv_dec = dense_model.allocate_kv_state(16, true);
    let mut gdn_dec = dense_model.allocate_gdn_states(true);
    let mut sc_dec = DecodeScratch::allocate(&dense_model.arch, &dense_model.layers);
    let mut dec_logits = vec![vec![0.0f32; 16]; tokens.len()];
    for (pos, &tok) in tokens.iter().enumerate() {
        dense_model.forward_token(tok, pos, &mut kv_dec, &mut gdn_dec, &mut sc_dec, Some(&mut dec_logits[pos]))?;
    }

    let mut kv_pre = dense_model.allocate_kv_state(16, true);
    let mut pre_last_logits = vec![0.0f32; 16];
    dense_model.forward_prefill_batch(
        &dev,
        &tokens,
        0,
        &mut kv_pre,
        0,
        Some(&mut pre_last_logits),
    )?;
    assert_logits_close(
        &pre_last_logits,
        &dec_logits[tokens.len() - 1],
        1e-4,
        "gpt-oss dense prefill vs decode",
    );

    let mut kv_spec = dense_model.allocate_kv_state(16, true);
    let mut gdn_spec = dense_model.allocate_gdn_states(true);
    let mut sc_spec = DecodeScratch::allocate(&dense_model.arch, &dense_model.layers);
    let spec_logits = forward_verify_batch_logits(
        &dense_model,
        &tokens,
        0,
        &mut kv_spec,
        &mut gdn_spec,
        &mut sc_spec,
    )?;
    for (pos, row) in spec_logits.iter().enumerate() {
        assert_logits_close(row, &dec_logits[pos], 1e-4, "gpt-oss dense spec_offload vs decode");
    }

    // 2) `FusedSparseMoe` + `shared_expert` `gpt_oss` parity across decode.rs and spec_offload.rs.
    let tmp_moe = tempfile::tempdir()?;
    let moe_cfg = r#"{
        "model_type": "gpt_oss",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true,
        "swiglu_limit": 7.0,
        "eos_token_id": 15
    }"#;
    std::fs::write(tmp_moe.path().join("config.json"), moe_cfg)?;
    write_test_bpe_tokenizer(tmp_moe.path())?;
    let moe_tensors = vec![
        ("model.embed_tokens.weight", vec![16, 16], make_f32(16 * 16, 11, 0.08)),
        ("model.norm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], make_f32(16 * 16, 12, 0.05)),
        ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], make_f32(8 * 16, 13, 0.05)),
        ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], make_f32(8 * 16, 14, 0.05)),
        ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], make_f32(16 * 16, 15, 0.05)),
        ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
        ("model.layers.0.mlp.gate.weight", vec![4, 16], make_f32(4 * 16, 16, 0.06)),
        ("model.layers.0.mlp.experts.gate_up_proj", vec![4, 64, 16], make_f32(4 * 64 * 16, 17, 0.22)),
        ("model.layers.0.mlp.experts.down_proj", vec![4, 16, 32], make_f32(4 * 16 * 32, 18, 0.04)),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", vec![32, 16], make_f32(32 * 16, 19, 0.2)),
        ("model.layers.0.mlp.shared_expert.up_proj.weight", vec![32, 16], make_f32(32 * 16, 20, 0.2)),
        ("model.layers.0.mlp.shared_expert.down_proj.weight", vec![16, 32], make_f32(16 * 32, 21, 0.04)),
    ];
    write_safetensors(&tmp_moe.path().join("model.safetensors"), &moe_tensors)?;
    let moe_arch = ModelArchConfig::from_model_dir(tmp_moe.path())?;
    assert!(moe_arch.is_gpt_oss);
    let moe_model = CausalLmModel::load_with_quant(
        &dev,
        "gpt-oss-fused-moe-parity".to_owned(),
        tmp_moe.path(),
        None,
        moe_arch,
        QuantizationMode::Float,
    )?;
    assert!(matches!(moe_model.layers[0].mlp, MlpBlock::FusedSparseMoe(_)));

    let mut kv_moe_dec = moe_model.allocate_kv_state(16, true);
    let mut gdn_moe_dec = moe_model.allocate_gdn_states(true);
    let mut sc_moe_dec = DecodeScratch::allocate(&moe_model.arch, &moe_model.layers);
    let mut moe_dec_logits = vec![vec![0.0f32; 16]; tokens.len()];
    for (pos, &tok) in tokens.iter().enumerate() {
        moe_model.forward_token(
            tok,
            pos,
            &mut kv_moe_dec,
            &mut gdn_moe_dec,
            &mut sc_moe_dec,
            Some(&mut moe_dec_logits[pos]),
        )?;
    }

    let mut kv_moe_spec = moe_model.allocate_kv_state(16, true);
    let mut gdn_moe_spec = moe_model.allocate_gdn_states(true);
    let mut sc_moe_spec = DecodeScratch::allocate(&moe_model.arch, &moe_model.layers);
    let moe_spec_logits = forward_verify_batch_logits(
        &moe_model,
        &tokens,
        0,
        &mut kv_moe_spec,
        &mut gdn_moe_spec,
        &mut sc_moe_spec,
    )?;
    for (pos, row) in moe_spec_logits.iter().enumerate() {
        assert_logits_close(
            row,
            &moe_dec_logits[pos],
            1e-4,
            "gpt-oss FusedSparseMoe spec_offload vs decode",
        );
    }
    Ok(())
}

#[test]
fn qwen35_gdn_v_heads_tiled_parity_between_decode_and_spec_offload()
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
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 8,
            "rope_parameters": {
                "rope_theta": 100000.0,
                "partial_rotary_factor": 0.5
            }
        }
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_test_bpe_tokenizer(dir)?;

    let zeros_32 = vec![0.0f32; 32];
    let zeros_8 = vec![0.0f32; 8];
    let ones_8 = vec![1.0f32; 8];
    // key_dim = 2 * 8 = 16, val_dim = 4 * 8 = 32, conv_dim = 2*16 + 32 = 64.
    let tensors = vec![
        ("model.language_model.embed_tokens.weight", vec![16, 32], make_f32(16 * 32, 1, 0.04)),
        ("model.language_model.norm.weight", vec![32], zeros_32.clone()),
        ("model.language_model.layers.0.input_layernorm.weight", vec![32], zeros_32.clone()),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", vec![64, 32], make_f32(64 * 32, 2, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight", vec![32, 32], make_f32(32 * 32, 3, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", vec![4, 32], make_f32(4 * 32, 4, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", vec![4, 32], make_f32(4 * 32, 5, 0.03)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", vec![32, 32], make_f32(32 * 32, 6, 0.03)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", vec![64, 1, 4], make_f32(64 * 4, 7, 0.05)),
        ("model.language_model.layers.0.linear_attn.A_log", vec![4], make_f32(4, 8, 0.05)),
        ("model.language_model.layers.0.linear_attn.dt_bias", vec![4], make_f32(4, 9, 0.05)),
        ("model.language_model.layers.0.linear_attn.norm.weight", vec![8], ones_8),
        ("model.language_model.layers.0.post_attention_layernorm.weight", vec![32], zeros_32.clone()),
        ("model.language_model.layers.0.mlp.gate_proj.weight", vec![64, 32], make_f32(64 * 32, 10, 0.03)),
        ("model.language_model.layers.0.mlp.up_proj.weight", vec![64, 32], make_f32(64 * 32, 11, 0.03)),
        ("model.language_model.layers.0.mlp.down_proj.weight", vec![32, 64], make_f32(32 * 64, 12, 0.03)),
        ("model.language_model.layers.1.input_layernorm.weight", vec![32], zeros_32.clone()),
        ("model.language_model.layers.1.self_attn.q_proj.weight", vec![64, 32], make_f32(64 * 32, 13, 0.03)),
        ("model.language_model.layers.1.self_attn.k_proj.weight", vec![16, 32], make_f32(16 * 32, 14, 0.03)),
        ("model.language_model.layers.1.self_attn.v_proj.weight", vec![16, 32], make_f32(16 * 32, 15, 0.03)),
        ("model.language_model.layers.1.self_attn.o_proj.weight", vec![32, 32], make_f32(32 * 32, 16, 0.03)),
        ("model.language_model.layers.1.self_attn.q_norm.weight", vec![8], zeros_8.clone()),
        ("model.language_model.layers.1.self_attn.k_norm.weight", vec![8], zeros_8),
        ("model.language_model.layers.1.post_attention_layernorm.weight", vec![32], zeros_32),
        ("model.language_model.layers.1.mlp.gate_proj.weight", vec![64, 32], make_f32(64 * 32, 17, 0.03)),
        ("model.language_model.layers.1.mlp.up_proj.weight", vec![64, 32], make_f32(64 * 32, 18, 0.03)),
        ("model.language_model.layers.1.mlp.down_proj.weight", vec![32, 64], make_f32(32 * 64, 19, 0.03)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let mut arch = ModelArchConfig::from_model_dir(dir)?;
    arch.gdn_v_heads_tiled = true;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "qwen35-gdn-tiled-parity".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;

    let tokens = [0u32, 1, 2, 3];
    let mut kv_dec = model.allocate_kv_state(16, true);
    let mut gdn_dec = model.allocate_gdn_states(true);
    let mut sc_dec = DecodeScratch::allocate(&model.arch, &model.layers);
    let mut dec_logits = vec![vec![0.0f32; 16]; tokens.len()];
    for (pos, &tok) in tokens.iter().enumerate() {
        model.forward_token(tok, pos, &mut kv_dec, &mut gdn_dec, &mut sc_dec, Some(&mut dec_logits[pos]))?;
    }

    let mut kv_spec = model.allocate_kv_state(16, true);
    let mut gdn_spec = model.allocate_gdn_states(true);
    let mut sc_spec = DecodeScratch::allocate(&model.arch, &model.layers);
    let spec_logits = forward_verify_batch_logits(
        &model,
        &tokens,
        0,
        &mut kv_spec,
        &mut gdn_spec,
        &mut sc_spec,
    )?;
    for (pos, row) in spec_logits.iter().enumerate() {
        assert_logits_close(
            row,
            &dec_logits[pos],
            1e-4,
            "qwen3.5 gdn_v_heads_tiled spec_offload vs decode",
        );
    }

    // Direct `forward_gdn_batch` check against sequential GDN state update.
    let LayerAttention::LinearGdn(ref gdn_layer) = model.layers[0].attn else {
        return Err("expected LinearGdn on layer 0".into());
    };
    let seq = 3usize;
    let norm_seq = make_f32(seq * 32, 99, 0.05);
    let mut batch_out = vec![0.0f32; seq * 32];
    let mut direct_gdn_state = gdn_spec.remove(0);
    let mut scratch_direct = DecodeScratch::allocate(&model.arch, &model.layers);
    forward_gdn_batch(
        &dev,
        gdn_layer,
        GdnBatchArgs {
            seq,
            gemm_crossover: model.gemm_crossover,
            rms_norm_eps: model.arch.rms_norm_eps,
            output_gate_sigmoid: model.arch.gdn_output_gate_sigmoid,
            v_heads_tiled: true,
        },
        &norm_seq,
        &mut direct_gdn_state,
        &mut scratch_direct,
        &mut batch_out,
    )?;
    let mut seq_gdn_state = gdn_dec.remove(0);
    let mut scratch_seq = DecodeScratch::allocate(&model.arch, &model.layers);
    for s in 0..seq {
        let mut single_out = vec![0.0f32; 32];
        forward_gdn_batch(
            &dev,
            gdn_layer,
            GdnBatchArgs {
                seq: 1,
                gemm_crossover: model.gemm_crossover,
                rms_norm_eps: model.arch.rms_norm_eps,
                output_gate_sigmoid: model.arch.gdn_output_gate_sigmoid,
                v_heads_tiled: true,
            },
            &norm_seq[s * 32..(s + 1) * 32],
            &mut seq_gdn_state,
            &mut scratch_seq,
            &mut single_out,
        )?;
        assert_logits_close(
            &batch_out[s * 32..(s + 1) * 32],
            &single_out,
            1e-4,
            "forward_gdn_batch seq vs single tiled",
        );
    }
    Ok(())
}

#[test]
fn nope_irope_and_attn_sinks_parity_across_decode_prefill_and_spec_offload()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    // Layer 0: NoPE (`no_rope_layers[0] = 0`) + iRoPE temperature tuning + Attention Sinks.
    // Layer 1: RoPE (`no_rope_layers[1] = 1`) + Attention Sinks.
    let cfg = r#"{
        "model_type": "llama",
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true,
        "no_rope_layers": [0, 1],
        "attn_temperature_tuning": true,
        "attn_scale_floor": 2.0,
        "attn_scale": 0.35,
        "has_attention_sinks": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_test_bpe_tokenizer(dir)?;

    let ones_32 = vec![1.0f32; 32];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, 32], make_f32(16 * 32, 1, 0.05)),
        ("model.norm.weight".to_owned(), vec![32], ones_32.clone()),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![32], ones_32.clone()));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![32, 32], make_f32(32 * 32, 10 + l, 0.04)));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![16, 32], make_f32(16 * 32, 12 + l, 0.04)));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![16, 32], make_f32(16 * 32, 14 + l, 0.04)));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![32, 32], make_f32(32 * 32, 16 + l, 0.04)));
        tensors.push((format!("{p}.self_attn.attn_sinks"), vec![4], vec![1.4, -0.6, 0.9, 2.1]));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![32], ones_32.clone()));
        tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![64, 32], make_f32(64 * 32, 18 + l, 0.03)));
        tensors.push((format!("{p}.mlp.up_proj.weight"), vec![64, 32], make_f32(64 * 32, 20 + l, 0.03)));
        tensors.push((format!("{p}.mlp.down_proj.weight"), vec![32, 64], make_f32(32 * 64, 22 + l, 0.03)));
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "nope-irope-sinks-parity".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;

    let LayerAttention::FullAttn(ref attn0) = model.layers[0].attn else {
        return Err("expected FullAttn layer 0".into());
    };
    let LayerAttention::FullAttn(ref attn1) = model.layers[1].attn else {
        return Err("expected FullAttn layer 1".into());
    };
    assert!(attn0.is_nope && attn0.attn_sinks.is_some());
    assert!(!attn1.is_nope && attn1.attn_sinks.is_some());

    // 1) End-to-end decode.rs vs prefill.rs and spec_offload.rs::forward_tree_masked_batch.
    let tokens = [0u32, 1, 2, 3, 4];
    let mut kv_dec = model.allocate_kv_state(16, true);
    let mut gdn_dec = model.allocate_gdn_states(true);
    let mut sc_dec = DecodeScratch::allocate(&model.arch, &model.layers);
    let mut dec_logits = vec![vec![0.0f32; 16]; tokens.len()];
    for (pos, &tok) in tokens.iter().enumerate() {
        model.forward_token(tok, pos, &mut kv_dec, &mut gdn_dec, &mut sc_dec, Some(&mut dec_logits[pos]))?;
    }

    let mut kv_pre = model.allocate_kv_state(16, true);
    let mut pre_last_logits = vec![0.0f32; 16];
    assert!(model.can_use_batch_prefill(tokens.len(), false, tokens.len()));
    model.forward_prefill_batch(&dev, &tokens, 0, &mut kv_pre, 0, Some(&mut pre_last_logits))?;
    assert_logits_close(
        &pre_last_logits,
        &dec_logits[tokens.len() - 1],
        1e-4,
        "nope+irope+sinks prefill vs decode",
    );

    let mut kv_tree = model.allocate_kv_state(16, true);
    let mut gdn_tree = model.allocate_gdn_states(true);
    let mut sc_tree = DecodeScratch::allocate(&model.arch, &model.layers);
    for (pos, &tok) in tokens[..2].iter().enumerate() {
        model.forward_token(tok, pos, &mut kv_tree, &mut gdn_tree, &mut sc_tree, None)?;
    }
    let mask = TreeVerifyMask::from_parents(&[None, Some(0), Some(1)])?;
    let tree_logits = forward_tree_masked_batch(
        &model,
        &tokens[2..],
        2,
        &mask,
        &mut kv_tree,
        &mut sc_tree,
    )?;
    for (i, row) in tree_logits.iter().enumerate() {
        assert_logits_close(
            row,
            &dec_logits[2 + i],
            1e-4,
            "nope+irope+sinks forward_tree_masked_batch vs decode",
        );
    }

    // 2) Direct layer-level parity: decode.rs::forward_full_attn_step vs spec_offload.rs::forward_full_attn_batch.
    let seq = 4usize;
    let norm_inputs = make_f32(seq * 32, 77, 0.08);
    for (layer_idx, attn) in [(0usize, attn0), (1usize, attn1)] {
        let mut kv_step = model.allocate_kv_state(16, true);
        let mut sc_step = DecodeScratch::allocate(&model.arch, &model.layers);
        let mut step_o = vec![0.0f32; seq * 32];
        for pos in 0..seq {
            sc_step.norm_x.copy_from_slice(&norm_inputs[pos * 32..(pos + 1) * 32]);
            model.forward_full_attn_step(attn, layer_idx, pos, None, &mut kv_step, &mut sc_step)?;
            step_o[pos * 32..(pos + 1) * 32].copy_from_slice(&sc_step.o_buf);
        }

        let mut kv_batch = model.allocate_kv_state(16, true);
        let mut batch_o = vec![0.0f32; seq * 32];
        forward_full_attn_batch(
            &model,
            attn,
            AttnBatchArgs {
                layer_idx,
                start_pos: 0,
                seq,
                attn_softcap: None,
            },
            &norm_inputs,
            &mut kv_batch,
            &mut batch_o,
        )?;
        assert_logits_close(
            &batch_o,
            &step_o,
            1e-4,
            &format!("forward_full_attn_batch layer {layer_idx} vs decode step"),
        );
    }
    Ok(())
}
