#[cfg(target_os = "macos")]
use super::tests::{lock_m5_gpu_test, make_gdn_layer, pack_weight};
use super::tests::{OwnedLayer, make_attn_layer, make_f32_vec};
use super::*;

#[test]
fn forward_batch_tokens_validation_rejects_bad_arguments() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "macos")]
    let _lock = lock_m5_gpu_test();

    let cfg = MetalGraphConfig {
        vocab_size: 32,
        hidden_size: 64,
        intermediate_size: 64,
        num_layers: 1,
        num_q_heads: 2,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 16,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: 4,
        ..Default::default()
    };
    let layers = [make_attn_layer(&cfg, 11, 0, false, false)];
    let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 17, 0.2);
    let final_norm = vec![1.0f32; cfg.hidden_size];
    let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
    let graph = match MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs) {
        Ok(g) => g,
        Err(HalError::Unavailable(_)) if cfg!(not(target_os = "macos")) => return Ok(()),
        Err(e) => return Err(Box::new(e)),
    };

    assert_eq!(graph.supports_batched_decode(), cfg!(target_os = "macos"));

    let mk = |t, p, s| super::BatchDecodeInput {
        token_ids: t,
        positions: p,
        kv_slots: s,
        ple_tok_batch: None,
        sample_params: None,
    };
    let mut out_tok = [0u32; 4];
    // Empty batch
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&[], &[], &[]), None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // Duplicate kv_slots
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&[1, 2], &[0, 0], &[1, 1]), None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // Slot >= kv_slot_count
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&[1, 2], &[0, 0], &[0, 4]), None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // Pos >= max_seq_len
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&[1, 2], &[0, 16], &[0, 1]), None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // Token >= vocab_size
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&[1, 32], &[0, 0], &[0, 1]), None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // Too-short out_tokens
    let mut short_out = [0u32; 1];
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&[1, 2], &[0, 0], &[0, 1]), None, &mut short_out),
        Err(HalError::InvalidArgument(_))
    ));
    // Too-short out_logits
    let mut short_logits = vec![0.0f32; cfg.vocab_size * 2 - 1];
    assert!(matches!(
        graph.forward_batch_tokens(
            &mk(&[1, 2], &[0, 0], &[0, 1]),
            Some(&mut short_logits),
            &mut out_tok
        ),
        Err(HalError::InvalidArgument(_))
    ));
    // PLE provided for non-PLE model
    let dummy_ple = vec![0.0f32; 16];
    let ple_inp = super::BatchDecodeInput {
        ple_tok_batch: Some(&dummy_ple),
        ..mk(&[1], &[0], &[0])
    };
    assert!(matches!(
        graph.forward_batch_tokens(&ple_inp, None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // Bad sample_params length
    let sp = [MetalSampleParams::default()];
    let sp_inp = super::BatchDecodeInput {
        sample_params: Some(&sp),
        ..mk(&[1, 2], &[0, 0], &[0, 1])
    };
    assert!(matches!(
        graph.forward_batch_tokens(&sp_inp, None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    // > PRISM_MAX_KV_SLOTS
    let big = vec![0u32; PRISM_MAX_KV_SLOTS as usize + 1];
    let mut big_out = vec![0u32; PRISM_MAX_KV_SLOTS as usize + 1];
    assert!(matches!(
        graph.forward_batch_tokens(&mk(&big, &big, &big), None, &mut big_out),
        Err(HalError::InvalidArgument(_))
    ));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn batched_decode_dense_full_attn_fp16_int8_and_swa_matches_sequential()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    for kv_dtype in [PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_INT8] {
        let cfg = MetalGraphConfig {
            vocab_size: 48,
            hidden_size: 128,
            intermediate_size: 128,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            attn_output_gate: 1,
            act_kind: METAL_ACT_SWIGLU,
            attn_logit_softcap: 30.0,
            final_logit_softcap: 30.0,
            embed_scale: 1.0,
            kv_cache_dtype: kv_dtype,
            kv_slot_count: 4,
            ..Default::default()
        };
        let layers = [
            make_attn_layer(&cfg, 101, 0, true, true),
            make_attn_layer(&cfg, 203, 3, true, true),
        ];
        let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 37, 0.18);
        let final_norm = vec![1.0f32; cfg.hidden_size];
        let lm_head = pack_weight(cfg.vocab_size, cfg.hidden_size, cfg.group_size, cfg.wht_block_size, 41, true);
        let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();

        let graph_seq =
            MetalCausalGraph::create(cfg, &embed, &final_norm, Some(lm_head.as_ref()), &layer_refs)?;
        let graph_bat =
            MetalCausalGraph::create(cfg, &embed, &final_norm, Some(lm_head.as_ref()), &layer_refs)?;

        // Staggered prefixes per slot so decode positions are [0, 1, 2, 3].
        let prefixes: [&[u32]; 4] = [&[], &[3], &[5, 9], &[7, 11, 13]];
        for (slot, pfx) in prefixes.iter().enumerate() {
            let slot_u32 = slot as u32;
            graph_seq.select_kv_slot(slot_u32)?;
            graph_bat.select_kv_slot(slot_u32)?;
            for (pos, &tok) in pfx.iter().enumerate() {
                let _ = graph_seq.forward_token(tok, pos, None)?;
                let _ = graph_bat.forward_token(tok, pos, None)?;
            }
        }

        // Permuted slot ordering to verify per-row kv_slots indexing.
        let order = [2u32, 0u32, 3u32, 1u32];
        let step_tokens: [[u32; 4]; 2] = [[19, 21, 23, 25], [27, 29, 31, 33]];

        for (step, toks) in step_tokens.iter().enumerate() {
            let positions: [u32; 4] =
                std::array::from_fn(|i| (prefixes[order[i] as usize].len() + step) as u32);

            let mut seq_tokens = [0u32; 4];
            let mut seq_logits = vec![0.0f32; 4 * cfg.vocab_size];
            for i in 0..4 {
                graph_seq.select_kv_slot(order[i])?;
                let row = &mut seq_logits[i * cfg.vocab_size..(i + 1) * cfg.vocab_size];
                seq_tokens[i] =
                    graph_seq.forward_token(toks[i], positions[i] as usize, Some(row))?;
            }

            let mut bat_tokens = [0u32; 4];
            let mut bat_logits = vec![0.0f32; 4 * cfg.vocab_size];
            let inp = super::BatchDecodeInput {
                token_ids: toks,
                positions: &positions,
                kv_slots: &order,
                ple_tok_batch: None,
                sample_params: None,
            };
            graph_bat.forward_batch_tokens(&inp, Some(&mut bat_logits), &mut bat_tokens)?;

            assert_eq!(
                bat_tokens, seq_tokens,
                "kv_dtype={kv_dtype} step={step} argmax mismatch: bat={bat_tokens:?} seq={seq_tokens:?}"
            );
            let max_diff = bat_logits
                .iter()
                .zip(&seq_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "kv_dtype={kv_dtype} step={step} max logits diff {max_diff} >= 1e-3"
            );
        }

        // Verify GPU-side sampling parity in forward_batch_tokens against forward_token_sampled.
        let sample_positions: [u32; 4] =
            std::array::from_fn(|i| (prefixes[order[i] as usize].len() + 2) as u32);
        let sample_toks = [10u32, 12, 14, 16];
        let h0 = [1u32, 3, 5];
        let h1 = [2u32, 4];
        let mask_odd = [0xAAAA_AAAAu32, 0x0000_AAAAu32];
        let params = [
            MetalSampleParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 8,
                repetition_penalty: 1.15,
                rng_seed: 101,
                history_tokens: &h0,
                vocab_bitmask: Some(&mask_odd),
                ..Default::default()
            },
            MetalSampleParams {
                temperature: 0.0,
                rng_seed: 202,
                history_tokens: &h1,
                ..Default::default()
            },
            MetalSampleParams {
                temperature: 0.9,
                top_p: 0.95,
                min_p: 0.05,
                top_k: 12,
                frequency_penalty: 0.2,
                rng_seed: 303,
                history_tokens: &h0,
                ..Default::default()
            },
            MetalSampleParams {
                temperature: 0.6,
                top_k: 4,
                rng_seed: 404,
                ..Default::default()
            },
        ];
        let mut seq_sampled = [0u32; 4];
        for i in 0..4 {
            graph_seq.select_kv_slot(order[i])?;
            let res = graph_seq.forward_token_sampled(
                sample_toks[i],
                sample_positions[i] as usize,
                &params[i],
            )?;
            assert!(!res.nan_detected);
            seq_sampled[i] = res.token_id;
        }
        let mut bat_sampled = [0u32; 4];
        let sample_inp = super::BatchDecodeInput {
            token_ids: &sample_toks,
            positions: &sample_positions,
            kv_slots: &order,
            ple_tok_batch: None,
            sample_params: Some(&params),
        };
        graph_bat.forward_batch_tokens(&sample_inp, None, &mut bat_sampled)?;
        assert_eq!(
            bat_sampled, seq_sampled,
            "kv_dtype={kv_dtype} batched GPU sampling mismatch"
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn batched_decode_gdn_hybrid_multi_slot_isolation_matches_sequential()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    let cfg = MetalGraphConfig {
        vocab_size: 48,
        hidden_size: 128,
        intermediate_size: 128,
        num_layers: 2,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 32,
        group_size: 64,
        wht_block_size: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W4_HADAMARD_128,
        act_kind: METAL_ACT_SWIGLU,
        gdn_conv_kernel: 4,
        gdn_num_k_heads: 2,
        gdn_k_head_dim: 32,
        gdn_num_v_heads: 4,
        gdn_v_head_dim: 32,
        embed_scale: 1.0,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: 4,
        ..Default::default()
    };
    let layers = [
        make_gdn_layer(&cfg, 31, true),
        make_attn_layer(&cfg, 67, 0, true, true),
    ];
    let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 53, 0.16);
    let final_norm = vec![1.0f32; cfg.hidden_size];
    let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();

    let graph_seq = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
    let graph_bat = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

    // Staggered prefixes across 4 distinct slots (positions 0, 1, 2, 3).
    let prefixes: [&[u32]; 4] = [&[], &[4], &[6, 10], &[8, 12, 14]];
    for (slot, pfx) in prefixes.iter().enumerate() {
        let s = slot as u32;
        graph_seq.select_kv_slot(s)?;
        graph_bat.select_kv_slot(s)?;
        for (pos, &tok) in pfx.iter().enumerate() {
            let _ = graph_seq.forward_token(tok, pos, None)?;
            let _ = graph_bat.forward_token(tok, pos, None)?;
        }
    }

    let order = [3u32, 1u32, 0u32, 2u32];
    let step_tokens: [[u32; 4]; 2] = [[15, 17, 19, 21], [23, 25, 27, 29]];
    for (step, toks) in step_tokens.iter().enumerate() {
        let positions: [u32; 4] =
            std::array::from_fn(|i| (prefixes[order[i] as usize].len() + step) as u32);

        let mut seq_tokens = [0u32; 4];
        let mut seq_logits = vec![0.0f32; 4 * cfg.vocab_size];
        for i in 0..4 {
            graph_seq.select_kv_slot(order[i])?;
            let row = &mut seq_logits[i * cfg.vocab_size..(i + 1) * cfg.vocab_size];
            seq_tokens[i] = graph_seq.forward_token(toks[i], positions[i] as usize, Some(row))?;
        }

        let mut bat_tokens = [0u32; 4];
        let mut bat_logits = vec![0.0f32; 4 * cfg.vocab_size];
        let gdn_inp = super::BatchDecodeInput {
            token_ids: toks,
            positions: &positions,
            kv_slots: &order,
            ple_tok_batch: None,
            sample_params: None,
        };
        graph_bat.forward_batch_tokens(&gdn_inp, Some(&mut bat_logits), &mut bat_tokens)?;

        assert_eq!(
            bat_tokens, seq_tokens,
            "GDN hybrid step={step} argmax mismatch: bat={bat_tokens:?} seq={seq_tokens:?}"
        );
        let max_diff = bat_logits
            .iter()
            .zip(&seq_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "GDN hybrid step={step} max logits diff {max_diff} >= 1e-3"
        );
    }

    // Verify reset_kv_slot(1, true) while activeKvSlot == 0 resets slot 1 without disturbing slot 0.
    graph_bat.select_kv_slot(0)?;
    graph_bat.reset_kv_slot(1, true)?;
    graph_seq.select_kv_slot(0)?;
    let mut seq_s0 = vec![0.0f32; cfg.vocab_size];
    let mut bat_s0 = vec![0.0f32; cfg.vocab_size];
    let a0 = graph_seq.forward_token(35, 2, Some(&mut seq_s0))?;
    let b0 = graph_bat.forward_token(35, 2, Some(&mut bat_s0))?;
    assert_eq!(a0, b0);
    let diff_s0 = seq_s0
        .iter()
        .zip(&bat_s0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_s0 < 1e-3,
        "resetting slot 1 disturbed slot 0 GDN state: diff={diff_s0}"
    );

    // Verify per-slot gdn_snapshot / gdn_restore on non-zero active slot 2.
    graph_bat.select_kv_slot(2)?;
    let gdn_bytes = graph_bat.gdn_state_bytes()?;
    let mut snap = vec![0u8; gdn_bytes];
    graph_bat.gdn_snapshot(&mut snap)?;
    let kv_bytes = graph_bat.kv_block_bytes(4)?;
    let mut kv_snap = vec![0u8; kv_bytes];
    graph_bat.export_kv_blocks(2, 4, &[0], &mut kv_snap)?;
    let mut base_s2 = vec![0.0f32; cfg.vocab_size];
    let arg_s2 = graph_bat.forward_token(37, 4, Some(&mut base_s2))?;
    graph_bat.reset_kv_slot(2, true)?;
    let _ = graph_bat.forward_token(1, 0, None)?;
    graph_bat.import_kv_blocks(2, 4, &[0], &kv_snap)?;
    graph_bat.gdn_restore(&snap)?;
    let mut rest_s2 = vec![0.0f32; cfg.vocab_size];
    let arg_s2_rest = graph_bat.forward_token(37, 4, Some(&mut rest_s2))?;
    assert_eq!(arg_s2_rest, arg_s2);
    let diff_s2 = base_s2
        .iter()
        .zip(&rest_s2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_s2 == 0.0, "slot 2 GDN restore diff={diff_s2}");
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn batched_decode_gemma4_ple_and_shared_kv_matches_sequential()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    let h = 128usize;
    let inter = 128usize;
    let ple_dim = 32usize;
    let num_layers = 2usize;
    let vocab = 48usize;
    let cfg = MetalGraphConfig {
        vocab_size: vocab,
        hidden_size: h,
        intermediate_size: inter,
        num_layers,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 32,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        act_kind: METAL_ACT_GEGLU,
        attn_logit_softcap: 30.0,
        final_logit_softcap: 30.0,
        embed_scale: (h as f32).sqrt(),
        ple_dim: ple_dim as u32,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: 4,
        ..Default::default()
    };

    let l0 = make_attn_layer(&cfg, 10, 0, false, true);
    let l1 = make_attn_layer(&cfg, 20, 0, false, true);
    let attn_post0 = vec![1.0f32; h];
    let mlp_post0 = vec![1.0f32; h];
    let attn_post1 = vec![1.0f32; h];
    let mlp_post1 = vec![1.0f32; h];
    let ple_gate0 = pack_weight(ple_dim, h, cfg.group_size, 1, 71, false);
    let ple_proj0 = pack_weight(h, ple_dim, cfg.group_size, 1, 72, false);
    let ple_post0 = vec![1.0f32; h];
    let ple_gate1 = pack_weight(ple_dim, h, cfg.group_size, 1, 73, false);
    let ple_proj1 = pack_weight(h, ple_dim, cfg.group_size, 1, 74, false);
    let ple_post1 = vec![1.0f32; h];
    let ple_model_proj = pack_weight(num_layers * ple_dim, h, cfg.group_size, 1, 75, false);
    let ple_proj_norm = vec![1.0f32; ple_dim];

    let mut r0 = l0.as_ref();
    r0.attn_post_norm = Some(&attn_post0);
    r0.mlp_post_norm = Some(&mlp_post0);
    r0.gemma4_ple = Some(MetalGemma4PleLayerRef {
        gate: ple_gate0.as_ref(),
        proj: ple_proj0.as_ref(),
        post_norm: &ple_post0,
    });
    let mut r1 = l1.as_ref();
    r1.attn_post_norm = Some(&attn_post1);
    r1.mlp_post_norm = Some(&mlp_post1);
    // Layer 1 shares KV cache with layer 0!
    r1.kv_source_layer = 0;
    r1.gemma4_ple = Some(MetalGemma4PleLayerRef {
        gate: ple_gate1.as_ref(),
        proj: ple_proj1.as_ref(),
        post_norm: &ple_post1,
    });

    let embed = make_f32_vec(vocab * h, 79, 0.12);
    let final_norm = vec![1.0f32; h];
    let layer_refs = [r0, r1];

    let graph_seq = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
    graph_seq.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;
    let graph_bat = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
    graph_bat.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;

    let row_ple = num_layers * ple_dim;
    let prefixes: [&[u32]; 4] = [&[], &[2], &[4, 8], &[6, 10, 12]];
    for (slot, pfx) in prefixes.iter().enumerate() {
        let s = slot as u32;
        graph_seq.select_kv_slot(s)?;
        graph_bat.select_kv_slot(s)?;
        for (pos, &tok) in pfx.iter().enumerate() {
            let ple_vec = make_f32_vec(row_ple, 100 + slot * 17 + pos * 7, 0.2);
            graph_seq.set_ple_tok(&ple_vec)?;
            graph_bat.set_ple_tok(&ple_vec)?;
            let _ = graph_seq.forward_token(tok, pos, None)?;
            let _ = graph_bat.forward_token(tok, pos, None)?;
        }
    }

    let order = [1u32, 3u32, 0u32, 2u32];
    let toks = [18u32, 22, 26, 30];
    let positions: [u32; 4] = std::array::from_fn(|i| prefixes[order[i] as usize].len() as u32);
    let mut ple_batch = Vec::with_capacity(4 * row_ple);
    let mut seq_tokens = [0u32; 4];
    let mut seq_logits = vec![0.0f32; 4 * vocab];
    for i in 0..4 {
        let ple_vec = make_f32_vec(row_ple, 500 + i * 29, 0.22);
        ple_batch.extend_from_slice(&ple_vec);
        graph_seq.select_kv_slot(order[i])?;
        graph_seq.set_ple_tok(&ple_vec)?;
        let row = &mut seq_logits[i * vocab..(i + 1) * vocab];
        seq_tokens[i] = graph_seq.forward_token(toks[i], positions[i] as usize, Some(row))?;
    }

    let mut bat_tokens = [0u32; 4];
    let mut bat_logits = vec![0.0f32; 4 * vocab];
    let ple_inp = super::BatchDecodeInput {
        token_ids: &toks,
        positions: &positions,
        kv_slots: &order,
        ple_tok_batch: Some(&ple_batch),
        sample_params: None,
    };
    graph_bat.forward_batch_tokens(&ple_inp, Some(&mut bat_logits), &mut bat_tokens)?;

    assert_eq!(
        bat_tokens, seq_tokens,
        "Gemma-4 PLE + Shared-KV argmax mismatch: bat={bat_tokens:?} seq={seq_tokens:?}"
    );
    let max_diff = bat_logits
        .iter()
        .zip(&seq_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "Gemma-4 PLE + Shared-KV max logits diff {max_diff} >= 1e-3"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn prefill_last_hidden_batch_matches_sequential_prefill_last_hidden()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    let h = 128usize;
    let cfg = MetalGraphConfig {
        vocab_size: 48,
        hidden_size: h,
        intermediate_size: 128,
        num_layers: 2,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        max_seq_len: 64,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        ..Default::default()
    };
    let layers = [
        make_attn_layer(&cfg, 81, 0, false, true),
        make_attn_layer(&cfg, 91, 0, false, true),
    ];
    let embed = make_f32_vec(cfg.vocab_size * h, 97, 0.2);
    let final_norm = vec![1.0f32; h];
    let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
    let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

    let seqs: [&[u32]; 4] = [
        &[1, 5, 9],
        &[2, 6, 10, 14, 18],
        &[3, 7],
        &[4, 8, 12, 16, 20, 24, 28],
    ];
    let mut seq_hiddens = vec![0.0f32; seqs.len() * h];
    let mut concat = Vec::new();
    let mut offsets = vec![0u32];
    for (i, seq) in seqs.iter().enumerate() {
        graph.reset_kv(true);
        graph.prefill_last_hidden(seq, 0, &mut seq_hiddens[i * h..(i + 1) * h])?;
        concat.extend_from_slice(seq);
        offsets.push(concat.len() as u32);
    }

    graph.reset_kv(true);
    let mut batch_hiddens = vec![0.0f32; seqs.len() * h];
    graph.prefill_last_hidden_batch(&concat, &offsets, &mut batch_hiddens)?;

    // Also confirm prefill_rerank_batch still rejects empty prefix_ids as before.
    assert!(matches!(
        graph.prefill_rerank_batch(&[], 0, &concat, &offsets, &mut batch_hiddens),
        Err(HalError::InvalidArgument(_))
    ));

    let max_diff = batch_hiddens
        .iter()
        .zip(&seq_hiddens)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-3,
        "prefill_last_hidden_batch max diff {max_diff} >= 5e-3"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn batched_decode_16_slots_sgmm_m4_matches_sequential()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    let cfg = MetalGraphConfig {
        vocab_size: 48,
        hidden_size: 128,
        intermediate_size: 128,
        num_layers: 1,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 16,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: PRISM_MAX_KV_SLOTS,
        ..Default::default()
    };
    let layers = [make_attn_layer(&cfg, 311, 0, false, false)];
    let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 313, 0.18);
    let final_norm = vec![1.0f32; cfg.hidden_size];
    let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();

    let graph_seq = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
    let graph_bat = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

    let slots: [u32; 16] = std::array::from_fn(|i| (15 - i) as u32);
    let positions: [u32; 16] = std::array::from_fn(|i| (i % 4) as u32);
    let toks: [u32; 16] = std::array::from_fn(|i| ((i * 3 + 1) % cfg.vocab_size) as u32);

    // Seed prefix tokens for each slot so positions[i] matches.
    for i in 0..16 {
        let s = slots[i];
        graph_seq.select_kv_slot(s)?;
        graph_bat.select_kv_slot(s)?;
        for p in 0..positions[i] {
            let ptok = ((s * 5 + p + 2) as usize % cfg.vocab_size) as u32;
            let _ = graph_seq.forward_token(ptok, p as usize, None)?;
            let _ = graph_bat.forward_token(ptok, p as usize, None)?;
        }
    }

    let mut seq_tokens = [0u32; 16];
    let mut seq_logits = vec![0.0f32; 16 * cfg.vocab_size];
    for i in 0..16 {
        graph_seq.select_kv_slot(slots[i])?;
        let row = &mut seq_logits[i * cfg.vocab_size..(i + 1) * cfg.vocab_size];
        seq_tokens[i] = graph_seq.forward_token(toks[i], positions[i] as usize, Some(row))?;
    }

    let mut bat_tokens = [0u32; 16];
    let mut bat_logits = vec![0.0f32; 16 * cfg.vocab_size];
    let inp16 = super::BatchDecodeInput {
        token_ids: &toks,
        positions: &positions,
        kv_slots: &slots,
        ple_tok_batch: None,
        sample_params: None,
    };
    graph_bat.forward_batch_tokens(&inp16, Some(&mut bat_logits), &mut bat_tokens)?;

    assert_eq!(bat_tokens, seq_tokens, "16-slot SGMM/M4 argmax mismatch");
    let max_diff = bat_logits
        .iter()
        .zip(&seq_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-3,
        "16-slot SGMM/M4 max logits diff {max_diff} >= 5e-3"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    let round = (mant + 0x0000_1000) >> 13;
    if round >= 0x0400 {
        sign | (((exp + 1) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | (round as u16)
    }
}

#[cfg(target_os = "macos")]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[cfg(target_os = "macos")]
fn round_f16(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

#[cfg(target_os = "macos")]
fn build_ple_table_bytes(
    kind: crate::ggml_quant::GgmlQuantKind,
    num_rows: usize,
    row_elems: usize,
    seed: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use crate::ggml_quant::GgmlQuantKind;
    let rb = kind.row_bytes(row_elems)?;
    let mut buf = vec![0u8; num_rows * rb];
    match kind {
        GgmlQuantKind::F16 => {
            let vals = make_f32_vec(num_rows * row_elems, seed, 0.25);
            for (i, &v) in vals.iter().enumerate() {
                let bits = f32_to_f16_bits(v).to_le_bytes();
                buf[i * 2] = bits[0];
                buf[i * 2 + 1] = bits[1];
            }
        }
        GgmlQuantKind::Q5K => {
            let bb = kind.block_bytes();
            let nb = row_elems / kind.block_elems();
            for (i, b) in buf.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(41).wrapping_add(seed * 19 + 5)) & 0xFF) as u8;
            }
            for r in 0..num_rows {
                for b in 0..nb {
                    let blk = &mut buf[r * rb + b * bb..r * rb + (b + 1) * bb];
                    let d = f32_to_f16_bits(0.015 + 0.002 * ((r + b) % 5) as f32).to_le_bytes();
                    let dmin = f32_to_f16_bits(0.01 + 0.001 * ((r + b) % 3) as f32).to_le_bytes();
                    blk[0] = d[0];
                    blk[1] = d[1];
                    blk[2] = dmin[0];
                    blk[3] = dmin[1];
                }
            }
        }
        _ => return Err("unsupported test kind".into()),
    }
    Ok(buf)
}

#[cfg(target_os = "macos")]
#[test]
fn gpu_ple_table_lookup_f16_and_q5k_matches_cpu_set_ple_tok()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::ggml_quant::{GgmlQuantKind, dequant_ggml_row};

    let _lock = lock_m5_gpu_test();

    let h = 128usize;
    let inter = 128usize;
    let ple_dim = 128usize;
    let num_layers = 2usize;
    let row_elems = num_layers * ple_dim; // 256 (multiple of Q5_K block 256)
    let vocab = 32usize;
    let ple_scale = (ple_dim as f32).sqrt();
    let cfg = MetalGraphConfig {
        vocab_size: vocab,
        hidden_size: h,
        intermediate_size: inter,
        num_layers,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 32,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        act_kind: METAL_ACT_GEGLU,
        attn_logit_softcap: 30.0,
        final_logit_softcap: 30.0,
        embed_scale: (h as f32).sqrt(),
        ple_dim: ple_dim as u32,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: 4,
        ..Default::default()
    };

    let l0 = make_attn_layer(&cfg, 410, 0, false, true);
    let l1 = make_attn_layer(&cfg, 420, 0, false, true);
    let attn_post0 = vec![1.0f32; h];
    let mlp_post0 = vec![1.0f32; h];
    let attn_post1 = vec![1.0f32; h];
    let mlp_post1 = vec![1.0f32; h];
    let ple_gate0 = pack_weight(ple_dim, h, cfg.group_size, 1, 471, false);
    let ple_proj0 = pack_weight(h, ple_dim, cfg.group_size, 1, 472, false);
    let ple_post0 = vec![1.0f32; h];
    let ple_gate1 = pack_weight(ple_dim, h, cfg.group_size, 1, 473, false);
    let ple_proj1 = pack_weight(h, ple_dim, cfg.group_size, 1, 474, false);
    let ple_post1 = vec![1.0f32; h];
    let ple_model_proj = pack_weight(row_elems, h, cfg.group_size, 1, 475, false);
    let ple_proj_norm = vec![1.0f32; ple_dim];

    let mut r0 = l0.as_ref();
    r0.attn_post_norm = Some(&attn_post0);
    r0.mlp_post_norm = Some(&mlp_post0);
    r0.gemma4_ple = Some(MetalGemma4PleLayerRef {
        gate: ple_gate0.as_ref(),
        proj: ple_proj0.as_ref(),
        post_norm: &ple_post0,
    });
    let mut r1 = l1.as_ref();
    r1.attn_post_norm = Some(&attn_post1);
    r1.mlp_post_norm = Some(&mlp_post1);
    r1.gemma4_ple = Some(MetalGemma4PleLayerRef {
        gate: ple_gate1.as_ref(),
        proj: ple_proj1.as_ref(),
        post_norm: &ple_post1,
    });
    let embed = make_f32_vec(vocab * h, 479, 0.12);
    let final_norm = vec![1.0f32; h];
    let layer_refs = [r0, r1];

    for (kind, seed) in [(GgmlQuantKind::F16, 501usize), (GgmlQuantKind::Q5K, 601usize)] {
        let table_bytes = build_ple_table_bytes(kind, vocab, row_elems, seed)?;
        let rb = kind.row_bytes(row_elems)?;
        let lookup_cpu = |tok: u32| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let row = (tok as usize).min(vocab - 1);
            let mut out = vec![0.0f32; row_elems];
            dequant_ggml_row(kind, row_elems, &table_bytes[row * rb..(row + 1) * rb], &mut out)?;
            for v in &mut out {
                *v *= ple_scale;
            }
            Ok(out)
        };

        let graph_cpu = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
        graph_cpu.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;
        let graph_gpu = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
        graph_gpu.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;

        // Unsupported ggml_type returns Ok(false) cleanly
        assert!(!graph_gpu.attach_ple_table(&table_bytes, vocab, 99, ple_scale)?);
        assert!(!graph_gpu.has_gpu_ple_table());

        assert!(graph_gpu.attach_ple_table(
            &table_bytes,
            vocab,
            kind.ggml_type_id(),
            ple_scale,
        )?);
        assert!(graph_gpu.has_gpu_ple_table());

        // 1) B=1 forward_token parity
        let mut cpu_logits = vec![0.0f32; vocab];
        let mut gpu_logits = vec![0.0f32; vocab];
        for (pos, &tok) in [3u32, 11, 25].iter().enumerate() {
            let ple_row = lookup_cpu(tok)?;
            graph_cpu.set_ple_tok(&ple_row)?;
            let cpu_tok = graph_cpu.forward_token(tok, pos, Some(&mut cpu_logits))?;
            let gpu_tok = graph_gpu.forward_token(tok, pos, Some(&mut gpu_logits))?;
            assert_eq!(gpu_tok, cpu_tok, "{kind:?} B=1 pos={pos} argmax mismatch");
            let diff = cpu_logits
                .iter()
                .zip(&gpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-3, "{kind:?} B=1 pos={pos} diff={diff}");
        }

        // 2) submit_token_sampled / await_token_sampled parity
        let greedy = MetalSampleParams {
            temperature: 0.0,
            ..Default::default()
        };
        let ple_row3 = lookup_cpu(7)?;
        graph_cpu.set_ple_tok(&ple_row3)?;
        let cpu_samp = graph_cpu.forward_token_sampled(7, 3, &greedy)?;
        graph_gpu.submit_token_sampled(7, 3, &greedy)?;
        let gpu_samp = graph_gpu.await_token_sampled()?;
        assert_eq!(
            gpu_samp.token_id, cpu_samp.token_id,
            "{kind:?} async sampled token mismatch"
        );
        assert!(!gpu_samp.nan_detected);

        // 3) prefill_tokens parity (GPU PLE table lookup vs CPU prefill_tokens_ple)
        graph_cpu.reset_kv(true);
        graph_gpu.reset_kv(true);
        let prompt = [2u32, 9, 14, 21, 30];
        let mut ple_prompt = Vec::with_capacity(prompt.len() * row_elems);
        for &tok in &prompt {
            ple_prompt.extend_from_slice(&lookup_cpu(tok)?);
        }
        let cpu_pf = graph_cpu.prefill_tokens_ple(&prompt, &ple_prompt, 0, Some(&mut cpu_logits))?;
        let gpu_pf = graph_gpu.prefill_tokens(&prompt, 0, Some(&mut gpu_logits))?;
        assert_eq!(gpu_pf, cpu_pf, "{kind:?} prefill_tokens argmax mismatch");
        let pf_diff = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pf_diff < 1e-3, "{kind:?} prefill_tokens diff={pf_diff}");

        // 4) B=4 forward_batch_tokens with ple_tok_batch: None
        graph_cpu.reset_kv(true);
        graph_gpu.reset_kv(true);
        let prefixes: [&[u32]; 4] = [&[1], &[4, 8], &[5, 10, 15], &[2, 6]];
        for (slot, pfx) in prefixes.iter().enumerate() {
            let s = slot as u32;
            graph_cpu.select_kv_slot(s)?;
            graph_gpu.select_kv_slot(s)?;
            for (p, &t) in pfx.iter().enumerate() {
                graph_cpu.set_ple_tok(&lookup_cpu(t)?)?;
                let _ = graph_cpu.forward_token(t, p, None)?;
                let _ = graph_gpu.forward_token(t, p, None)?;
            }
        }
        let slots = [2u32, 0, 3, 1];
        let toks = [17u32, 23, 5, 29];
        let positions: [u32; 4] = std::array::from_fn(|i| prefixes[slots[i] as usize].len() as u32);
        let mut seq_toks = [0u32; 4];
        let mut seq_logits = vec![0.0f32; 4 * vocab];
        for i in 0..4 {
            graph_cpu.select_kv_slot(slots[i])?;
            graph_cpu.set_ple_tok(&lookup_cpu(toks[i])?)?;
            let row = &mut seq_logits[i * vocab..(i + 1) * vocab];
            seq_toks[i] = graph_cpu.forward_token(toks[i], positions[i] as usize, Some(row))?;
        }
        let mut bat_toks = [0u32; 4];
        let mut bat_logits = vec![0.0f32; 4 * vocab];
        let inp = super::BatchDecodeInput {
            token_ids: &toks,
            positions: &positions,
            kv_slots: &slots,
            ple_tok_batch: None,
            sample_params: None,
        };
        graph_gpu.forward_batch_tokens(&inp, Some(&mut bat_logits), &mut bat_toks)?;
        assert_eq!(bat_toks, seq_toks, "{kind:?} B=4 GPU PLE argmax mismatch");
        let bat_diff = bat_logits
            .iter()
            .zip(&seq_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bat_diff < 1e-3, "{kind:?} B=4 GPU PLE diff={bat_diff}");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn batched_decode_resident_sparse_moe_and_gemma4_moe_matches_sequential()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    let h = 128usize;
    let inter = 128usize;
    let moe_inter = 64usize;
    let num_experts = 4usize;
    let top_k = 2usize;
    let vocab = 32usize;
    let group_size = 64usize;

    let pack_moe_w8 = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let pw = pack_weight(rows, cols, group_size, 1, seed, false);
        match pw {
            super::tests::OwnedWeight::W8(w8, scales, ..) => {
                (w8.iter().map(|&v| v as u8).collect(), scales)
            }
            _ => unreachable!("pack_weight(w4=false) returns W8"),
        }
    };

    for (label, moe_mode, batch_n) in [
        ("sparse_moe_b4", METAL_MOE_SPARSE_SOFTMAX, 4usize),
        ("sparse_moe_b8_grouped", METAL_MOE_SPARSE_SOFTMAX, 8usize),
        ("gemma4_parallel_moe_b4", METAL_MOE_GEMMA4_PARALLEL, 4usize),
    ] {
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: inter,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            moe_num_experts: num_experts as u32,
            moe_top_k: top_k as u32,
            moe_inter_dim: moe_inter as u32,
            moe_mode,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: batch_n as u32,
            ..Default::default()
        };
        let layer = make_attn_layer(&cfg, 701, 0, false, true);
        let router_proj = make_f32_vec(num_experts * h, 709, 0.2);
        let router_scale = vec![1.0f32; h];
        let per_expert_scale = vec![1.0f32; num_experts];
        let pre_norm_2 = vec![1.0f32; h];
        let post_norm_1 = vec![1.0f32; h];
        let post_norm_2 = vec![1.0f32; h];
        let mlp_post_norm = vec![1.0f32; h];
        let (moe_gu_w, moe_gu_s) = pack_moe_w8(num_experts * 2 * moe_inter, h, 711);
        let (moe_dn_w, moe_dn_s) = pack_moe_w8(num_experts * h, moe_inter, 713);

        let mut lref = layer.as_ref();
        if moe_mode == METAL_MOE_GEMMA4_PARALLEL {
            lref.mlp_post_norm = Some(&mlp_post_norm);
        }
        lref.gemma4_moe = Some(MetalGemma4MoeRef {
            router_proj_w: &router_proj,
            router_scale: &router_scale,
            per_expert_scale: &per_expert_scale,
            pre_norm_2: &pre_norm_2,
            post_norm_1: &post_norm_1,
            post_norm_2: &post_norm_2,
            gate_up_w: &moe_gu_w,
            gate_up_s: &moe_gu_s,
            down_w: &moe_dn_w,
            down_s: &moe_dn_s,
            is_w4: false,
            down_wht: 1,
            quant_mode: METAL_QUANT_W8,
            ..Default::default()
        });
        let embed = make_f32_vec(vocab * h, 719, 0.16);
        let final_norm = vec![1.0f32; h];
        let layer_refs = [lref];

        let graph_seq = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
        let graph_bat = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

        let slots: Vec<u32> = (0..batch_n).map(|i| (batch_n - 1 - i) as u32).collect();
        let positions: Vec<u32> = (0..batch_n).map(|i| (i % 3) as u32).collect();
        let toks: Vec<u32> = (0..batch_n).map(|i| ((i * 5 + 3) % vocab) as u32).collect();

        for i in 0..batch_n {
            let s = slots[i];
            graph_seq.select_kv_slot(s)?;
            graph_bat.select_kv_slot(s)?;
            for p in 0..positions[i] {
                let ptok = ((s * 3 + p + 1) as usize % vocab) as u32;
                let _ = graph_seq.forward_token(ptok, p as usize, None)?;
                let _ = graph_bat.forward_token(ptok, p as usize, None)?;
            }
        }

        let mut seq_tokens = vec![0u32; batch_n];
        let mut seq_logits = vec![0.0f32; batch_n * vocab];
        for i in 0..batch_n {
            graph_seq.select_kv_slot(slots[i])?;
            let row = &mut seq_logits[i * vocab..(i + 1) * vocab];
            seq_tokens[i] = graph_seq.forward_token(toks[i], positions[i] as usize, Some(row))?;
        }

        let mut bat_tokens = vec![0u32; batch_n];
        let mut bat_logits = vec![0.0f32; batch_n * vocab];
        let inp = super::BatchDecodeInput {
            token_ids: &toks,
            positions: &positions,
            kv_slots: &slots,
            ple_tok_batch: None,
            sample_params: None,
        };
        graph_bat.forward_batch_tokens(&inp, Some(&mut bat_logits), &mut bat_tokens)?;

        assert_eq!(bat_tokens, seq_tokens, "{label} argmax mismatch");
        let max_diff = bat_logits
            .iter()
            .zip(&seq_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = if batch_n >= 8 { 5e-3 } else { 1e-3 };
        assert!(
            max_diff < tol,
            "{label} max logits diff {max_diff} >= {tol}"
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn cpu_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect()
}

#[cfg(target_os = "macos")]
fn cpu_gemv_w8(
    x: &[f32],
    w: &super::tests::OwnedWeight,
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> Vec<f32> {
    let (w8, scales) = match w {
        super::tests::OwnedWeight::W8(w8, scales, ..) => (w8.as_slice(), scales.as_slice()),
        _ => unreachable!("expected W8 weight"),
    };
    let gpr = in_dim.div_ceil(group_size);
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let mut acc = 0.0f32;
        for c in 0..in_dim {
            let g = c / group_size;
            let sc = round_f16(scales[r * gpr + g]);
            acc += x[c] * f32::from(w8[r * in_dim + c]) * sc;
        }
        out[r] = acc;
    }
    out
}

#[cfg(target_os = "macos")]
fn cpu_f16_matvec(x: &[f32], embed: &[f32], vocab: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; vocab];
    for r in 0..vocab {
        let mut acc = 0.0f32;
        for c in 0..h {
            acc += x[c] * round_f16(embed[r * h + c]);
        }
        out[r] = acc;
    }
    out
}

#[cfg(target_os = "macos")]
#[test]
fn fused_qkv_qk_norm_gate_up_and_gdn_4way_parity_against_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();

    // Part A: Full-Attention with full-vector QK-Norm (q_norm_len=q_dim, k_norm_len=kv_dim)
    //         + fused QKV + fused GateUp, verified at B=1 and B=4 against exact CPU reference (< 1e-4).
    let h = 128usize;
    let inter = 128usize;
    let nq = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let vocab = 24usize;
    let gs = 64usize;
    let eps = 1e-6f32;
    let cfg_attn = MetalGraphConfig {
        vocab_size: vocab,
        hidden_size: h,
        intermediate_size: inter,
        num_layers: 1,
        num_q_heads: nq,
        num_kv_heads: nkv,
        head_dim: hd,
        max_seq_len: 16,
        group_size: gs,
        wht_block_size: 1,
        rms_norm_eps: eps,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: 4,
        ..Default::default()
    };
    let in_norm_a = vec![1.0f32; h];
    let post_norm_a = vec![1.0f32; h];
    let qw = pack_weight(q_dim, h, gs, 1, 811, false);
    let kw = pack_weight(kv_dim, h, gs, 1, 812, false);
    let vw = pack_weight(kv_dim, h, gs, 1, 813, false);
    let ow = pack_weight(h, q_dim, gs, 1, 814, false);
    let gate_a = pack_weight(inter, h, gs, 1, 815, false);
    let up_a = pack_weight(inter, h, gs, 1, 816, false);
    let down_a = pack_weight(h, inter, gs, 1, 817, false);
    let q_norm_vec: Vec<f32> = make_f32_vec(q_dim, 818, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let k_norm_vec: Vec<f32> = make_f32_vec(kv_dim, 819, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let embed_a = make_f32_vec(vocab * h, 820, 0.15);
    let final_norm = vec![1.0f32; h];
    let ext_a = [MetalLayerPhase2cExt {
        q_norm_len: q_dim,
        k_norm_len: kv_dim,
        ..Default::default()
    }];
    let lref_a = MetalGraphLayerRef {
        input_norm: &in_norm_a,
        kind: MetalLayerKindRef::FullAttention {
            q: qw.as_ref(),
            q_b: None,
            k: kw.as_ref(),
            k_b: None,
            v: vw.as_ref(),
            v_b: None,
            o: ow.as_ref(),
            o_b: None,
            q_norm: Some(&q_norm_vec),
            k_norm: Some(&k_norm_vec),
            sliding_window: 0,
            num_kv_heads: nkv as u32,
            head_dim: hd as u32,
            partial_rotary_dim: None,
            rope_theta: 10_000.0,
        },
        post_attn_norm: &post_norm_a,
        attn_post_norm: None,
        mlp_post_norm: None,
        layer_scalar: 1.0,
        inter_dim: inter as u32,
        kv_source_layer: -1,
        moe_has_dense_mlp: true,
        gate: Some(gate_a.as_ref()),
        up: Some(up_a.as_ref()),
        down: Some(down_a.as_ref()),
        gemma4_moe: None,
        gemma4_ple: None,
    };
    let dev = crate::HalDevice::initialize(crate::AccelBackend::Metal, None)?;
    let graph_a = MetalCausalGraph::create_for_device_with_ext(
        &dev,
        cfg_attn,
        &embed_a,
        &final_norm,
        None,
        &[lref_a],
        &ext_a,
    )?;

    // Exact CPU reference for pos=0 (single-token attention collapses to V since softmax([s]) = 1)
    let cpu_attn_pos0 = |tok: u32| -> Vec<f32> {
        let mut x: Vec<f32> = (0..h)
            .map(|c| round_f16(embed_a[tok as usize * h + c]))
            .collect();
        let xn = cpu_rmsnorm(&x, &in_norm_a, eps);
        let v = cpu_gemv_w8(&xn, &vw, kv_dim, h, gs);
        let heads_per_kv = nq / nkv;
        let mut attn_out = vec![0.0f32; q_dim];
        for qh in 0..nq {
            let kvh = qh / heads_per_kv;
            for d in 0..hd {
                attn_out[qh * hd + d] = round_f16(v[kvh * hd + d]);
            }
        }
        let o_out = cpu_gemv_w8(&attn_out, &ow, h, q_dim, gs);
        for i in 0..h {
            x[i] += o_out[i];
        }
        let pn = cpu_rmsnorm(&x, &post_norm_a, eps);
        let gate = cpu_gemv_w8(&pn, &gate_a, inter, h, gs);
        let up = cpu_gemv_w8(&pn, &up_a, inter, h, gs);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = cpu_gemv_w8(&act, &down_a, h, inter, gs);
        for i in 0..h {
            x[i] += down[i];
        }
        let fn_x = cpu_rmsnorm(&x, &final_norm, eps);
        cpu_f16_matvec(&fn_x, &embed_a, vocab, h)
    };

    let test_toks = [2u32, 7, 13, 19];
    let mut gpu_b1_logits = vec![0.0f32; vocab];
    graph_a.select_kv_slot(0)?;
    let _ = graph_a.forward_token(test_toks[0], 0, Some(&mut gpu_b1_logits))?;
    let cpu_b1_logits = cpu_attn_pos0(test_toks[0]);
    let diff_a_b1 = gpu_b1_logits
        .iter()
        .zip(&cpu_b1_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_a_b1 < 1e-4,
        "fused QKV(full-vec QK-norm)+GateUp B=1 vs CPU diff={diff_a_b1}"
    );

    graph_a.reset_kv(true);
    let slots = [0u32, 1, 2, 3];
    let pos0 = [0u32; 4];
    let mut bat_logits = vec![0.0f32; 4 * vocab];
    let mut bat_toks = [0u32; 4];
    let inp_a = super::BatchDecodeInput {
        token_ids: &test_toks,
        positions: &pos0,
        kv_slots: &slots,
        ple_tok_batch: None,
        sample_params: None,
    };
    graph_a.forward_batch_tokens(&inp_a, Some(&mut bat_logits), &mut bat_toks)?;
    for (i, &tok) in test_toks.iter().enumerate() {
        let cpu_l = cpu_attn_pos0(tok);
        let diff = bat_logits[i * vocab..(i + 1) * vocab]
            .iter()
            .zip(&cpu_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "fused QKV(full-vec QK-norm)+GateUp B=4 row={i} vs CPU diff={diff}"
        );
    }

    // Verify multi-token sequence (pos=0 -> pos=1) where full-vec QK-Norm values directly enter Q·K!
    graph_a.reset_kv(true);
    let mut seq_p1_logits = vec![0.0f32; 4 * vocab];
    for i in 0..4 {
        graph_a.select_kv_slot(slots[i])?;
        let _ = graph_a.forward_token(test_toks[i], 0, None)?;
        let _ = graph_a.forward_token(
            (test_toks[i] + 1) % vocab as u32,
            1,
            Some(&mut seq_p1_logits[i * vocab..(i + 1) * vocab]),
        )?;
    }
    graph_a.reset_kv(true);
    let next_toks: [u32; 4] = std::array::from_fn(|i| (test_toks[i] + 1) % vocab as u32);
    let pos1 = [1u32; 4];
    graph_a.forward_batch_tokens(&inp_a, None, &mut bat_toks)?;
    let inp_a1 = super::BatchDecodeInput {
        token_ids: &next_toks,
        positions: &pos1,
        kv_slots: &slots,
        ple_tok_batch: None,
        sample_params: None,
    };
    graph_a.forward_batch_tokens(&inp_a1, Some(&mut bat_logits), &mut bat_toks)?;
    let diff_p1 = bat_logits
        .iter()
        .zip(&seq_p1_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_p1 < 1e-4,
        "fused QKV full-vec QK-norm B=4 vs B=1 at pos=1 diff={diff_p1}"
    );

    // Part B: GDN 4-way fused input projection (qkv + z + a + b) + fused GateUp vs CPU reference (< 1e-4)
    let cfg_gdn = MetalGraphConfig {
        vocab_size: vocab,
        hidden_size: h,
        intermediate_size: inter,
        num_layers: 1,
        num_q_heads: 0,
        num_kv_heads: 0,
        head_dim: 0,
        max_seq_len: 16,
        group_size: gs,
        wht_block_size: 1,
        rms_norm_eps: eps,
        rope_theta: 10_000.0,
        quant_mode: METAL_QUANT_W8,
        gdn_conv_kernel: 4,
        gdn_num_k_heads: 2,
        gdn_k_head_dim: 32,
        gdn_num_v_heads: 4,
        gdn_v_head_dim: 32,
        kv_cache_dtype: PRISM_KV_DTYPE_FP16,
        kv_slot_count: 4,
        ..Default::default()
    };
    let key_dim = (cfg_gdn.gdn_num_k_heads * cfg_gdn.gdn_k_head_dim) as usize;
    let val_dim = (cfg_gdn.gdn_num_v_heads * cfg_gdn.gdn_v_head_dim) as usize;
    let conv_dim = 2 * key_dim + val_dim;
    let nv = cfg_gdn.gdn_num_v_heads as usize;
    let kd = cfg_gdn.gdn_k_head_dim as usize;
    let vd = cfg_gdn.gdn_v_head_dim as usize;
    let k_len = cfg_gdn.gdn_conv_kernel as usize;

    let in_norm_g = vec![1.0f32; h];
    let post_norm_g = vec![1.0f32; h];
    let gdn_qkv = pack_weight(conv_dim, h, gs, 1, 851, false);
    let gdn_z = pack_weight(val_dim, h, gs, 1, 852, false);
    let gdn_a = pack_weight(nv, h, gs, 1, 853, false);
    let gdn_b = pack_weight(nv, h, gs, 1, 854, false);
    let gdn_out = pack_weight(h, val_dim, gs, 1, 855, false);
    let gdn_conv1d = make_f32_vec(conv_dim * k_len, 856, 0.25);
    let gdn_a_log = make_f32_vec(nv, 857, 0.2);
    let gdn_dt_bias = make_f32_vec(nv, 858, 0.2);
    let gdn_norm = vec![1.0f32; vd];
    let gate_g = pack_weight(inter, h, gs, 1, 859, false);
    let up_g = pack_weight(inter, h, gs, 1, 860, false);
    let down_g = pack_weight(h, inter, gs, 1, 861, false);
    let embed_g = make_f32_vec(vocab * h, 862, 0.15);

    let lref_g = MetalGraphLayerRef {
        input_norm: &in_norm_g,
        kind: MetalLayerKindRef::LinearAttention(MetalGdnLayerRef {
            in_proj_qkv: gdn_qkv.as_ref(),
            in_proj_z: gdn_z.as_ref(),
            in_proj_a: gdn_a.as_ref(),
            in_proj_b: gdn_b.as_ref(),
            out_proj: gdn_out.as_ref(),
            conv1d_weight: &gdn_conv1d,
            a_log: &gdn_a_log,
            dt_bias: &gdn_dt_bias,
            gdn_norm_weight: &gdn_norm,
        }),
        post_attn_norm: &post_norm_g,
        attn_post_norm: None,
        mlp_post_norm: None,
        layer_scalar: 1.0,
        inter_dim: inter as u32,
        kv_source_layer: -1,
        moe_has_dense_mlp: true,
        gate: Some(gate_g.as_ref()),
        up: Some(up_g.as_ref()),
        down: Some(down_g.as_ref()),
        gemma4_moe: None,
        gemma4_ple: None,
    };
    let graph_g = MetalCausalGraph::create(cfg_gdn, &embed_g, &final_norm, None, &[lref_g])?;

    let cpu_gdn_pos0 = |tok: u32| -> Vec<f32> {
        let mut x: Vec<f32> = (0..h)
            .map(|c| round_f16(embed_g[tok as usize * h + c]))
            .collect();
        let xn = cpu_rmsnorm(&x, &in_norm_g, eps);
        let mut qkv = cpu_gemv_w8(&xn, &gdn_qkv, conv_dim, h, gs);
        let z = cpu_gemv_w8(&xn, &gdn_z, val_dim, h, gs);
        let a_v = cpu_gemv_w8(&xn, &gdn_a, nv, h, gs);
        let b_v = cpu_gemv_w8(&xn, &gdn_b, nv, h, gs);

        for ch in 0..conv_dim {
            let s = qkv[ch] * gdn_conv1d[ch * k_len + (k_len - 1)];
            qkv[ch] = s / (1.0 + (-s).exp());
        }
        let mut y = vec![0.0f32; val_dim];
        let v_per_k = nv / cfg_gdn.gdn_num_k_heads as usize;
        let inv_sqrt_kd = 1.0f32 / (kd as f32).sqrt();
        for vh in 0..nv {
            let kh = vh / v_per_k;
            let q_slice = &qkv[kh * kd..(kh + 1) * kd];
            let k_slice = &qkv[key_dim + kh * kd..key_dim + (kh + 1) * kd];
            let v_slice = &qkv[2 * key_dim + vh * vd..2 * key_dim + (vh + 1) * vd];
            let qn = 1.0f32 / (q_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            let kn = 1.0f32 / (k_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            let q_norm: Vec<f32> = q_slice.iter().map(|&v| v * qn * inv_sqrt_kd).collect();
            let k_norm: Vec<f32> = k_slice.iter().map(|&v| v * kn).collect();
            let beta = 1.0f32 / (1.0 + (-b_v[vh]).exp());
            let _a_gate =
                -(gdn_a_log[vh].exp()) * (1.0 + (a_v[vh] + gdn_dt_bias[vh]).exp()).ln();
            let qk: f32 = q_norm.iter().zip(&k_norm).map(|(a, b)| a * b).sum();
            for j in 0..vd {
                y[vh * vd + j] = beta * qk * v_slice[j];
            }
            let ss: f32 = y[vh * vd..(vh + 1) * vd].iter().map(|v| v * v).sum();
            let inv_rms = 1.0f32 / (ss / vd as f32 + eps).sqrt();
            for j in 0..vd {
                let zv = z[vh * vd + j];
                let z_silu = zv / (1.0 + (-zv).exp());
                y[vh * vd + j] = y[vh * vd + j] * inv_rms * gdn_norm[j] * z_silu;
            }
        }
        let gdn_y = cpu_gemv_w8(&y, &gdn_out, h, val_dim, gs);
        for i in 0..h {
            x[i] += gdn_y[i];
        }
        let pn = cpu_rmsnorm(&x, &post_norm_g, eps);
        let gate = cpu_gemv_w8(&pn, &gate_g, inter, h, gs);
        let up = cpu_gemv_w8(&pn, &up_g, inter, h, gs);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = cpu_gemv_w8(&act, &down_g, h, inter, gs);
        for i in 0..h {
            x[i] += down[i];
        }
        let fn_x = cpu_rmsnorm(&x, &final_norm, eps);
        cpu_f16_matvec(&fn_x, &embed_g, vocab, h)
    };

    let mut gdn_b1_logits = vec![0.0f32; vocab];
    graph_g.select_kv_slot(0)?;
    let _ = graph_g.forward_token(test_toks[0], 0, Some(&mut gdn_b1_logits))?;
    let cpu_g1 = cpu_gdn_pos0(test_toks[0]);
    let diff_g1 = gdn_b1_logits
        .iter()
        .zip(&cpu_g1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_g1 < 1e-4,
        "fused GDN 4-way + GateUp B=1 vs CPU diff={diff_g1}"
    );

    graph_g.reset_kv(true);
    let mut gdn_bat_logits = vec![0.0f32; 4 * vocab];
    let mut gdn_bat_toks = [0u32; 4];
    graph_g.forward_batch_tokens(&inp_a, Some(&mut gdn_bat_logits), &mut gdn_bat_toks)?;
    for (i, &tok) in test_toks.iter().enumerate() {
        let cpu_l = cpu_gdn_pos0(tok);
        let diff = gdn_bat_logits[i * vocab..(i + 1) * vocab]
            .iter()
            .zip(&cpu_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "fused GDN 4-way + GateUp B=4 row={i} vs CPU diff={diff}"
        );
    }
    Ok(())
}
