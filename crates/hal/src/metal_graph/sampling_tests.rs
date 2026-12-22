use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::super::*;
#[cfg(target_os = "macos")]
use super::super::tests::{
    OwnedLayer, lock_m5_gpu_test, make_f32_vec, pack_layer_with_mode, pack_weight,
};

#[test]
fn metal_device_sampling_capability_and_bounds_fail_closed() {
    let native_stub = MetalCausalGraph {
        handle: 0,
        vocab_size: 64,
        hidden_size: 32,
        max_seq_len: 8,
        num_layers: 1,
        group_size: 32,
        ple_dim: 0,
        qwen4_hc_count: 0,
        qwen4_hc_lowrank: 0,
        has_gdn: false,
        has_sliding_window: false,
        kv_cache_dtype: PRISM_KV_DTYPE_INT8,
        kv_slot_count: 1,
        qwen4_attached: AtomicBool::new(false),
        has_gpu_ple_table: AtomicBool::new(false),
        has_gpu_embed_ggml: AtomicBool::new(false),
        qwen4_ple_embed_dim: AtomicUsize::new(0),
        qwen4_ple_total_embed_dim: AtomicUsize::new(0),
        plugin: None,
        external_moe_ctx: Mutex::new(None),
    };
    assert_eq!(native_stub.supports_device_sampling(), cfg!(target_os = "macos"));

    let plugin_stub = MetalCausalGraph {
        handle: 0,
        vocab_size: 64,
        hidden_size: 32,
        max_seq_len: 8,
        num_layers: 1,
        group_size: 32,
        ple_dim: 0,
        qwen4_hc_count: 0,
        qwen4_hc_lowrank: 0,
        has_gdn: false,
        has_sliding_window: false,
        kv_cache_dtype: PRISM_KV_DTYPE_INT8,
        kv_slot_count: 1,
        qwen4_attached: AtomicBool::new(false),
        has_gpu_ple_table: AtomicBool::new(false),
        has_gpu_embed_ggml: AtomicBool::new(false),
        qwen4_ple_embed_dim: AtomicUsize::new(0),
        qwen4_ple_total_embed_dim: AtomicUsize::new(0),
        plugin: Some((None, ptr::null())),
        external_moe_ctx: Mutex::new(None),
    };
    assert!(!plugin_stub.supports_device_sampling());

    let ok_params = MetalSampleParams::default();
    assert!(matches!(
        plugin_stub.forward_token_sampled(0, 0, &ok_params),
        Err(HalError::Unavailable(_))
    ));
    assert!(matches!(
        native_stub.forward_token_sampled(64, 0, &ok_params),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        native_stub.forward_token_sampled(0, 8, &ok_params),
        Err(HalError::InvalidArgument(_))
    ));
    for bad in [
        MetalSampleParams {
            temperature: -0.1,
            ..ok_params
        },
        MetalSampleParams {
            temperature: f32::NAN,
            ..ok_params
        },
        MetalSampleParams {
            top_p: f32::INFINITY,
            ..ok_params
        },
        MetalSampleParams {
            min_p: f32::NAN,
            ..ok_params
        },
        MetalSampleParams {
            repetition_penalty: f32::NAN,
            ..ok_params
        },
        MetalSampleParams {
            frequency_penalty: f32::NEG_INFINITY,
            ..ok_params
        },
        MetalSampleParams {
            vocab_bitmask: Some(&[]),
            ..ok_params
        },
    ] {
        assert!(matches!(
            native_stub.forward_token_sampled(0, 0, &bad),
            Err(HalError::InvalidArgument(_))
        ));
    }
}

#[cfg(target_os = "macos")]
fn build_sampling_test_graph(
    vocab_size: usize,
    seed: usize,
) -> Result<(MetalGraphConfig<'static>, MetalCausalGraph), Box<dyn std::error::Error>> {
    let cfg = MetalGraphConfig {
        vocab_size,
        hidden_size: 128,
        intermediate_size: 256,
        num_layers: 2,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 16,
        group_size: 64,
        wht_block_size: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        quant_mode: METAL_QUANT_W8,
        act_kind: METAL_ACT_SWIGLU,
        embed_scale: 1.0,
        ..Default::default()
    };
    let embed = make_f32_vec(vocab_size * cfg.hidden_size, seed, 0.2);
    let final_norm = vec![1.0f32; cfg.hidden_size];
    let layers = [
        pack_layer_with_mode(&cfg, seed + 100, METAL_QUANT_W8, true, 0.2),
        pack_layer_with_mode(&cfg, seed + 200, METAL_QUANT_W8, true, 0.2),
    ];
    let lm = pack_weight(
        vocab_size,
        cfg.hidden_size,
        cfg.group_size,
        cfg.wht_block_size,
        seed + 300,
        false,
    );
    let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
    let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, Some(lm.as_ref()), &layer_refs)?;
    Ok((cfg, graph))
}

#[cfg(target_os = "macos")]
#[test]
fn metal_device_sampling_greedy_matches_forward_token_argmax()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let (_cfg, graph) = build_sampling_test_graph(320, 41)?;
    assert!(graph.supports_device_sampling());

    let prompt = [3u32, 17, 129, 287];
    let mut expected_argmax = Vec::with_capacity(prompt.len());
    for (pos, &tok) in prompt.iter().enumerate() {
        let mut logits = vec![0.0f32; 320];
        let arg = graph.forward_token(tok, pos, Some(&mut logits))?;
        let cpu_arg = logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map_or(0, |(i, _)| i as u32);
        assert_eq!(arg, cpu_arg, "step {pos} GPU forward_token argmax mismatch");
        expected_argmax.push(arg);
    }

    graph.reset_kv(true);
    let greedy = MetalSampleParams {
        temperature: 0.0,
        ..Default::default()
    };
    for (pos, &tok) in prompt.iter().enumerate() {
        let sampled = graph.forward_token_sampled(tok, pos, &greedy)?;
        assert!(!sampled.nan_detected, "step {pos} unexpected nan_detected");
        assert_eq!(
            sampled.token_id, expected_argmax[pos],
            "step {pos} greedy forward_token_sampled != forward_token argmax"
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn metal_device_sampling_top_k_nucleus_bitmask_and_penalty_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let vocab = 300usize;
    let (_cfg, graph) = build_sampling_test_graph(vocab, 73)?;

    let allowed_tokens = [7u32, 42, 131, 255, 299];
    let mut bitmask = vec![0u32; vocab.div_ceil(32)];
    for &tok in &allowed_tokens {
        bitmask[(tok as usize) >> 5] |= 1u32 << (tok & 31);
    }

    let history = [7u32, 42, 7];
    for top_k in [8u32, 0u32] {
        let params = MetalSampleParams {
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.05,
            top_k,
            repetition_penalty: 1.15,
            frequency_penalty: 0.05,
            rng_seed: 0x1234_5678_9ABC_DEF0,
            history_tokens: &history,
            vocab_bitmask: Some(&bitmask),
        };
        graph.reset_kv(true);
        let first = graph.forward_token_sampled(5, 0, &params)?;
        graph.reset_kv(true);
        let second = graph.forward_token_sampled(5, 0, &params)?;
        assert!(!first.nan_detected, "top_k={top_k} unexpected nan_detected");
        assert_eq!(first, second, "top_k={top_k} fixed seed must be deterministic");
        assert!(
            allowed_tokens.contains(&first.token_id),
            "top_k={top_k} sampled token {} outside allowed bitmask",
            first.token_id
        );

        for seed_idx in 1u64..=12u64 {
            let varied = MetalSampleParams {
                rng_seed: seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                ..params
            };
            graph.reset_kv(true);
            let draw = graph.forward_token_sampled(5, 0, &varied)?;
            assert!(!draw.nan_detected);
            assert!(
                allowed_tokens.contains(&draw.token_id),
                "top_k={top_k} seed {seed_idx} drew disallowed token {}",
                draw.token_id
            );
        }
    }

    // Verify top_k == 0 with >64 allowed tokens (exercises LSE fast-path / binary-search fallback)
    let mut wide_mask = vec![0u32; vocab.div_ceil(32)];
    for tok in 100u32..220u32 {
        wide_mask[(tok as usize) >> 5] |= 1u32 << (tok & 31);
    }
    let wide_params = MetalSampleParams {
        temperature: 0.7,
        top_p: 0.9,
        min_p: 0.0,
        top_k: 0,
        repetition_penalty: 1.15,
        frequency_penalty: 0.0,
        rng_seed: 0xCAFE_BABE_1234_5678,
        history_tokens: &history,
        vocab_bitmask: Some(&wide_mask),
    };
    graph.reset_kv(true);
    let w1 = graph.forward_token_sampled(5, 0, &wide_params)?;
    graph.reset_kv(true);
    let w2 = graph.forward_token_sampled(5, 0, &wide_params)?;
    assert!(!w1.nan_detected);
    assert_eq!(w1, w2);
    assert!((100..220).contains(&w1.token_id));

    let ctrl_graph = build_explicit_logit_graph(16, &[(10, 100), (11, 80)])?;
    let no_pen = MetalSampleParams {
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let s_unpenalized = ctrl_graph.forward_token_sampled(0, 0, &no_pen)?;
    assert_eq!(s_unpenalized, SampledToken { token_id: 10, nan_detected: false });

    ctrl_graph.reset_kv(true);
    let with_pen = MetalSampleParams {
        temperature: 0.0,
        repetition_penalty: 2.0,
        history_tokens: &[10],
        ..Default::default()
    };
    let s_penalized = ctrl_graph.forward_token_sampled(0, 0, &with_pen)?;
    assert_eq!(s_penalized, SampledToken { token_id: 11, nan_detected: false });
    Ok(())
}

#[cfg(target_os = "macos")]
fn build_explicit_logit_graph(
    vocab_size: usize,
    row_weights: &[(usize, i8)],
) -> Result<MetalCausalGraph, Box<dyn std::error::Error>> {
    let h = 64usize;
    let cfg = MetalGraphConfig {
        vocab_size,
        hidden_size: h,
        intermediate_size: h,
        num_layers: 1,
        num_q_heads: 2,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 4,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        quant_mode: METAL_QUANT_W8,
        act_kind: METAL_ACT_SWIGLU,
        embed_scale: 1.0,
        ..Default::default()
    };
    let mut embed = vec![0.0f32; vocab_size * h];
    embed[..h].fill(1.0);
    let final_norm = vec![1.0f32; h];
    let zero_w = vec![0i8; h * h];
    let one_s = vec![1.0f32; h];
    let zero_layer_ref = MetalGraphLayerRef {
        input_norm: &final_norm,
        kind: MetalLayerKindRef::FullAttention {
            q: MetalWeightRef::W8(&zero_w, &one_s),
            q_b: None,
            k: MetalWeightRef::W8(&zero_w, &one_s),
            k_b: None,
            v: MetalWeightRef::W8(&zero_w, &one_s),
            v_b: None,
            o: MetalWeightRef::W8(&zero_w, &one_s),
            o_b: None,
            q_norm: None,
            k_norm: None,
            sliding_window: 0,
            num_kv_heads: 0,
            head_dim: 0,
            partial_rotary_dim: None,
            rope_theta: 0.0,
        },
        post_attn_norm: &final_norm,
        attn_post_norm: None,
        mlp_post_norm: None,
        layer_scalar: 1.0,
        inter_dim: 0,
        kv_source_layer: -1,
        moe_has_dense_mlp: true,
        gate: Some(MetalWeightRef::W8(&zero_w, &one_s)),
        up: Some(MetalWeightRef::W8(&zero_w, &one_s)),
        down: Some(MetalWeightRef::W8(&zero_w, &one_s)),
        gemma4_moe: None,
        gemma4_ple: None,
    };
    let mut lm_w = vec![0i8; vocab_size * h];
    let lm_s = vec![1.0f32; vocab_size];
    for &(row, val) in row_weights {
        lm_w[row * h..(row + 1) * h].fill(val);
    }
    let layer_refs = [zero_layer_ref];
    Ok(MetalCausalGraph::create(
        cfg,
        &embed,
        &final_norm,
        Some(MetalWeightRef::W8(&lm_w, &lm_s)),
        &layer_refs,
    )?)
}

#[cfg(target_os = "macos")]
#[test]
fn metal_device_sampling_large_vocab_multi_iter_and_history_growth()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let vocab = 17_000usize;
    let graph = build_explicit_logit_graph(vocab, &[(16_900, 100), (16_901, 80)])?;

    // History > initial 1024 cap tests bufSampleHistory growth + multi-iter Stage 1 merge (>16384 vocab)
    let long_history = vec![16_900u32; 1500];
    let params = MetalSampleParams {
        temperature: 0.0,
        repetition_penalty: 2.0,
        history_tokens: &long_history,
        ..Default::default()
    };
    let out = graph.forward_token_sampled(0, 0, &params)?;
    assert_eq!(out, SampledToken { token_id: 16_901, nan_detected: false });

    // top_k == 0 across 17k vocab with uniform tail bitmask exercises binary-search + prefix-sum
    let mut mask = vec![0u32; vocab.div_ceil(32)];
    for tok in 16_500u32..16_700u32 {
        mask[(tok as usize) >> 5] |= 1u32 << (tok & 31);
    }
    let sto = MetalSampleParams {
        temperature: 0.7,
        top_k: 0,
        top_p: 0.9,
        min_p: 0.0,
        repetition_penalty: 1.15,
        rng_seed: 777,
        history_tokens: &long_history,
        vocab_bitmask: Some(&mask),
        ..Default::default()
    };
    graph.reset_kv(true);
    let s1 = graph.forward_token_sampled(0, 0, &sto)?;
    graph.reset_kv(true);
    let s2 = graph.forward_token_sampled(0, 0, &sto)?;
    assert!(!s1.nan_detected);
    assert_eq!(s1, s2);
    assert!((16_500..16_700).contains(&s1.token_id));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn metal_device_sampling_all_masked_bitmask_sets_nan_flag()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let vocab = 128usize;
    let (_cfg, graph) = build_sampling_test_graph(vocab, 91)?;
    let all_zero_mask = vec![0u32; vocab.div_ceil(32)];

    for (label, params) in [
        (
            "greedy",
            MetalSampleParams {
                temperature: 0.0,
                vocab_bitmask: Some(&all_zero_mask),
                ..Default::default()
            },
        ),
        (
            "top_k",
            MetalSampleParams {
                temperature: 0.7,
                top_k: 8,
                top_p: 0.9,
                min_p: 0.05,
                repetition_penalty: 1.15,
                rng_seed: 42,
                vocab_bitmask: Some(&all_zero_mask),
                ..Default::default()
            },
        ),
        (
            "top_k_zero",
            MetalSampleParams {
                temperature: 0.8,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                rng_seed: 99,
                vocab_bitmask: Some(&all_zero_mask),
                ..Default::default()
            },
        ),
    ] {
        graph.reset_kv(true);
        let out = graph.forward_token_sampled(1, 0, &params)?;
        assert!(
            out.nan_detected,
            "{label}: all-masked vocab_bitmask must set nan_detected == true"
        );
        assert_eq!(out.token_id, 0);
    }
    Ok(())
}
