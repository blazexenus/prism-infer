use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::super::*;
#[cfg(target_os = "macos")]
use super::super::tests::{
    DisableM4Guard, OwnedLayer, lock_m5_gpu_test, make_attn_layer, make_f32_vec, make_gdn_layer,
    pack_layer_with_mode, pack_weight,
};
#[cfg(target_os = "macos")]
use crate::ggml_quant::GgmlQuantKind;

fn make_test_stub(plugin: bool, kv_slot_count: u32) -> MetalCausalGraph {
    MetalCausalGraph {
        handle: 0,
        vocab_size: 64,
        hidden_size: 32,
        max_seq_len: 16,
        num_layers: 1,
        group_size: 32,
        ple_dim: 0,
        qwen4_hc_count: 0,
        qwen4_hc_lowrank: 0,
        has_gdn: false,
        has_sliding_window: false,
        kv_cache_dtype: PRISM_KV_DTYPE_INT8,
        kv_slot_count,
        qwen4_attached: AtomicBool::new(false),
        has_gpu_ple_table: AtomicBool::new(false),
        has_gpu_embed_ggml: AtomicBool::new(false),
        qwen4_ple_embed_dim: AtomicUsize::new(0),
        qwen4_ple_total_embed_dim: AtomicUsize::new(0),
        plugin: plugin.then_some((None, ptr::null())),
        external_moe_ctx: Mutex::new(None),
    }
}

#[test]
fn async_kv_and_gdn_wrappers_fail_closed_on_stubs_and_bad_args() {
    let native = make_test_stub(false, 2);
    let plugin = make_test_stub(true, 2);
    let ok = MetalSampleParams::default();
    let mut scratch = [0u8; 64];

    for res in [
        plugin.submit_token_sampled(0, 0, &ok),
        plugin.await_token_sampled().map(|_| ()),
        plugin.cancel_pending_async(),
        plugin.kv_block_bytes(4).map(|_| ()),
        plugin.export_kv_blocks(0, 4, &[0], &mut scratch),
        plugin.import_kv_blocks(0, 4, &[0], &scratch),
        plugin.gdn_state_bytes().map(|_| ()),
        plugin.gdn_snapshot(&mut scratch),
        plugin.gdn_restore(&scratch),
    ] {
        assert!(matches!(res, Err(HalError::Unavailable(_))));
    }

    for res in [
        native.submit_token_sampled(64, 0, &ok),
        native.submit_token_sampled(0, 16, &ok),
        native.submit_token_sampled(0, 0, &MetalSampleParams { temperature: -1.0, ..ok }),
        native.submit_token_sampled(0, 0, &MetalSampleParams { vocab_bitmask: Some(&[]), ..ok }),
        native.kv_block_bytes(0).map(|_| ()),
        native.export_kv_blocks(2, 4, &[0], &mut scratch),
        native.export_kv_blocks(0, 0, &[0], &mut scratch),
        native.export_kv_blocks(0, 4, &[4], &mut scratch),
        native.import_kv_blocks(2, 4, &[0], &scratch),
        native.import_kv_blocks(0, 4, &[4], &scratch),
    ] {
        assert!(matches!(res, Err(HalError::InvalidArgument(_))));
    }
}

#[cfg(target_os = "macos")]
fn fill_ggml_matrix(
    kind: GgmlQuantKind,
    rows: usize,
    cols: usize,
    seed: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let rb = kind.row_bytes(cols)?;
    let bb = kind.block_bytes();
    let nb = cols / kind.block_elems();
    let mut buf = vec![0u8; rows * rb];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(seed * 13 + 7)) & 0xFF) as u8;
    }
    for r in 0..rows {
        for b in 0..nb {
            let blk = &mut buf[r * rb + b * bb..r * rb + (b + 1) * bb];
            match kind {
                GgmlQuantKind::Q4K => (blk[0], blk[1], blk[2], blk[3]) = (0x00, 0x0C, 0x00, 0x08),
                GgmlQuantKind::Q6K => (blk[208], blk[209]) = (0x00, 0x08),
                GgmlQuantKind::Q80 => (blk[0], blk[1]) = (0x00, 0x18),
                GgmlQuantKind::Q40 => (blk[0], blk[1]) = (0x00, 0x24),
                _ => {}
            }
        }
    }
    Ok(buf)
}

#[cfg(target_os = "macos")]
#[test]
fn ggml_m4_vs_sgmm_parity_across_q4k_q6k_q80_q40() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let (hidden, vocab, nq, nkv, hd) = (256usize, 37usize, 4usize, 2usize, 64usize);
    let kv_dim = nkv * hd;
    let cfg = MetalGraphConfig {
        vocab_size: vocab,
        hidden_size: hidden,
        intermediate_size: hidden,
        num_layers: 1,
        num_q_heads: nq,
        num_kv_heads: nkv,
        head_dim: hd,
        max_seq_len: 32,
        group_size: 64,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        quant_mode: METAL_QUANT_GGML,
        act_kind: METAL_ACT_SWIGLU,
        embed_scale: 1.0,
        ..Default::default()
    };
    let embed = make_f32_vec(vocab * hidden, 51, 0.25);
    let norm_one = vec![1.0f32; hidden];
    let prompt: Vec<u32> = (0u32..16u32).map(|i| (i * 5 + 3) % vocab as u32).collect();

    for (idx, kind) in [
        GgmlQuantKind::Q4K,
        GgmlQuantKind::Q6K,
        GgmlQuantKind::Q80,
        GgmlQuantKind::Q40,
    ]
    .into_iter()
    .enumerate()
    {
        let q_w = fill_ggml_matrix(kind, hidden, hidden, idx * 10 + 1)?;
        let k_w = fill_ggml_matrix(kind, kv_dim, hidden, idx * 10 + 2)?;
        let v_w = fill_ggml_matrix(kind, kv_dim, hidden, idx * 10 + 3)?;
        let o_w = fill_ggml_matrix(kind, hidden, hidden, idx * 10 + 4)?;
        let gate_w = fill_ggml_matrix(kind, hidden, hidden, idx * 10 + 5)?;
        let up_w = fill_ggml_matrix(kind, hidden, hidden, idx * 10 + 6)?;
        let down_w = fill_ggml_matrix(kind, hidden, hidden, idx * 10 + 7)?;
        let lm_w = fill_ggml_matrix(kind, vocab, hidden, idx * 10 + 8)?;
        let w = |weights| MetalWeightRef::Ggml { kind, weights };
        let layer = MetalGraphLayerRef {
            input_norm: &norm_one,
            kind: MetalLayerKindRef::FullAttention {
                q: w(&q_w),
                q_b: None,
                k: w(&k_w),
                k_b: None,
                v: w(&v_w),
                v_b: None,
                o: w(&o_w),
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: nkv as u32,
                head_dim: hd as u32,
                partial_rotary_dim: None,
                rope_theta: 10000.0,
            },
            post_attn_norm: &norm_one,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: hidden as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(w(&gate_w)),
            up: Some(w(&up_w)),
            down: Some(w(&down_w)),
            gemma4_moe: None,
            gemma4_ple: None,
        };
        let graph = MetalCausalGraph::create(cfg, &embed, &norm_one, Some(w(&lm_w)), &[layer])?;

        let mut m4_logits = vec![0.0f32; vocab];
        let m4_arg = graph.prefill_tokens(&prompt, 0, Some(&mut m4_logits))?;
        assert!(m4_logits.iter().all(|v| v.is_finite()));
        assert!(m4_logits.iter().any(|v| v.abs() > 1e-4));

        let (sgmm_arg, sgmm_logits) = {
            let _sgmm = DisableM4Guard::enter();
            graph.reset_kv(true);
            let mut buf = vec![0.0f32; vocab];
            let arg = graph.prefill_tokens(&prompt, 0, Some(&mut buf))?;
            (arg, buf)
        };
        let max_diff = m4_logits
            .iter()
            .zip(&sgmm_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(m4_arg, sgmm_arg, "{kind:?}: M4 vs SGMM argmax mismatch");
        assert!(max_diff < 5e-3, "{kind:?}: M4 vs SGMM max_diff={max_diff}");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn build_async_kv_test_graph(
    vocab_size: usize,
    kv_cache_dtype: u32,
    kv_slot_count: u32,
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
        max_seq_len: 32,
        group_size: 64,
        wht_block_size: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        quant_mode: METAL_QUANT_W8,
        act_kind: METAL_ACT_SWIGLU,
        embed_scale: 1.0,
        kv_cache_dtype,
        kv_slot_count,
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
fn step_sample_params<'a>(
    stochastic: bool,
    step: usize,
    history: &'a [u32],
    bitmask: &'a [u32],
) -> MetalSampleParams<'a> {
    if stochastic {
        MetalSampleParams {
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.05,
            top_k: 8,
            repetition_penalty: 1.15,
            frequency_penalty: 0.05,
            rng_seed: 0x1000_0000_0000_0001u64 + step as u64,
            history_tokens: history,
            vocab_bitmask: Some(bitmask),
        }
    } else {
        MetalSampleParams::default()
    }
}

#[cfg(target_os = "macos")]
#[test]
fn async_submit_await_sampled_matches_sync_and_cancels_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let vocab = 192usize;
    let (_cfg, graph) = build_async_kv_test_graph(vocab, PRISM_KV_DTYPE_INT8, 1, 61)?;
    let prompt = [3u32, 17, 45, 111];
    let mut bitmask = vec![0u32; vocab.div_ceil(32)];
    for &tok in &[5u32, 19, 63, 127, 180] {
        bitmask[(tok as usize) >> 5] |= 1u32 << (tok & 31);
    }

    for (label, stochastic) in [("greedy", false), ("stochastic", true)] {
        let mut sync_tokens = Vec::with_capacity(8);
        let mut history = prompt.to_vec();
        graph.reset_kv(true);
        let _ = graph.prefill_tokens(&prompt, 0, None)?;
        let mut cur = 19u32;
        for step in 0..8usize {
            let params = step_sample_params(stochastic, step, &history, &bitmask);
            let sampled = graph.forward_token_sampled(cur, prompt.len() + step, &params)?;
            assert!(!sampled.nan_detected, "{label} step {step} nan_detected");
            sync_tokens.push(sampled);
            history.push(sampled.token_id);
            cur = sampled.token_id;
        }

        history.truncate(prompt.len());
        graph.reset_kv(true);
        let _ = graph.prefill_tokens(&prompt, 0, None)?;
        let mut cur_async = 19u32;
        for (step, expected) in sync_tokens.iter().enumerate() {
            let params = step_sample_params(stochastic, step, &history, &bitmask);
            graph.submit_token_sampled(cur_async, prompt.len() + step, &params)?;
            let sampled = graph.await_token_sampled()?;
            assert_eq!(sampled, *expected, "{label} step {step} async != sync");
            history.push(sampled.token_id);
            cur_async = sampled.token_id;
        }
    }

    graph.cancel_pending_async()?;
    let greedy = MetalSampleParams::default();
    let cancel_pos = prompt.len();
    for kv_dtype in [
        PRISM_KV_DTYPE_INT8,
        PRISM_KV_DTYPE_FP16,
        PRISM_KV_DTYPE_FP8,
    ] {
        let (dtype_cfg, dtype_graph) = build_async_kv_test_graph(vocab, kv_dtype, 1, 61)?;
        let block_tokens = 8u32;
        let blk_bytes = dtype_graph.kv_block_bytes(block_tokens)?;
        let mut kv_after_prefill = vec![0u8; blk_bytes];
        let mut kv_after_cancel = vec![0u8; blk_bytes];

        // 1) Baseline without any cancelled step
        dtype_graph.reset_kv(true);
        let _ = dtype_graph.prefill_tokens(&prompt, 0, None)?;
        dtype_graph.export_kv_blocks(0, block_tokens, &[0], &mut kv_after_prefill)?;
        let baseline_sampled = dtype_graph.forward_token_sampled(19, cancel_pos, &greedy)?;
        let mut baseline_next_logits = vec![0.0f32; dtype_cfg.vocab_size];
        let baseline_next_arg =
            dtype_graph.forward_token(27, cancel_pos + 1, Some(&mut baseline_next_logits))?;

        dtype_graph.reset_kv(true);
        let _ = dtype_graph.prefill_tokens(&prompt, 0, None)?;
        let mut baseline_pos_logits = vec![0.0f32; dtype_cfg.vocab_size];
        let baseline_pos_arg =
            dtype_graph.forward_token(19, cancel_pos, Some(&mut baseline_pos_logits))?;

        // 2) Submit a different token at `cancel_pos`, cancel it, and verify WITHOUT reset_kv:
        //    (a) KV block covering 0..8 matches prefill-only snapshot bit-for-bit (0..cancel_pos untouched, cancel_pos zeroed)
        //    (b) Re-running `cancel_pos` via async sampled decode & subsequent step matches baseline bit-for-bit
        dtype_graph.reset_kv(true);
        let _ = dtype_graph.prefill_tokens(&prompt, 0, None)?;
        dtype_graph.submit_token_sampled(77, cancel_pos, &greedy)?;
        dtype_graph.cancel_pending_async()?;
        assert!(matches!(
            dtype_graph.await_token_sampled(),
            Err(HalError::KernelFailed(_))
        ));
        dtype_graph.export_kv_blocks(0, block_tokens, &[0], &mut kv_after_cancel)?;
        assert_eq!(
            kv_after_cancel, kv_after_prefill,
            "kv_dtype={kv_dtype}: cancelled step polluted KV cache at pos={cancel_pos} or prefix"
        );

        dtype_graph.submit_token_sampled(19, cancel_pos, &greedy)?;
        assert_eq!(
            dtype_graph.await_token_sampled()?,
            baseline_sampled,
            "kv_dtype={kv_dtype}: rerun after cancel mismatch"
        );
        let mut resumed_next_logits = vec![0.0f32; dtype_cfg.vocab_size];
        let resumed_next_arg =
            dtype_graph.forward_token(27, cancel_pos + 1, Some(&mut resumed_next_logits))?;
        assert_eq!(resumed_next_arg, baseline_next_arg);
        let next_diff = resumed_next_logits
            .iter()
            .zip(&baseline_next_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            next_diff == 0.0,
            "kv_dtype={kv_dtype}: post-cancel next-step logits diff={next_diff}"
        );

        // 3) Also verify synchronous forward_token rerun at `cancel_pos` without reset_kv matches logits bit-for-bit
        dtype_graph.reset_kv(true);
        let _ = dtype_graph.prefill_tokens(&prompt, 0, None)?;
        dtype_graph.submit_token_sampled(77, cancel_pos, &greedy)?;
        dtype_graph.cancel_pending_async()?;
        let mut rerun_pos_logits = vec![0.0f32; dtype_cfg.vocab_size];
        let rerun_pos_arg =
            dtype_graph.forward_token(19, cancel_pos, Some(&mut rerun_pos_logits))?;
        assert_eq!(rerun_pos_arg, baseline_pos_arg);
        let pos_diff = rerun_pos_logits
            .iter()
            .zip(&baseline_pos_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            pos_diff == 0.0,
            "kv_dtype={kv_dtype}: sync rerun at cancelled pos diff={pos_diff}"
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn kv_block_export_import_roundtrip_is_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let block_tokens = 4u32;
    for kv_dtype in [
        PRISM_KV_DTYPE_INT8,
        PRISM_KV_DTYPE_FP16,
        PRISM_KV_DTYPE_FP8,
    ] {
        let (cfg, graph) = build_async_kv_test_graph(64, kv_dtype, 2, 83)?;
        let prefix = [2u32, 9, 15, 27, 33, 41, 52, 60];
        graph.select_kv_slot(0)?;
        graph.reset_kv_slot(0, true)?;
        let _ = graph.prefill_tokens(&prefix, 0, None)?;
        let mut baseline_logits = vec![0.0f32; cfg.vocab_size];
        let baseline_arg = graph.forward_token(11, prefix.len(), Some(&mut baseline_logits))?;

        let blk_bytes = graph.kv_block_bytes(block_tokens)?;
        assert!(blk_bytes > 0);
        let mut exported = vec![0u8; blk_bytes * 2];
        assert!(matches!(
            graph.export_kv_blocks(0, block_tokens, &[0, 1], &mut exported[..blk_bytes * 2 - 1]),
            Err(HalError::InvalidArgument(_))
        ));
        graph.export_kv_blocks(0, block_tokens, &[0, 1], &mut exported)?;
        graph.export_kv_blocks(0, block_tokens, &[], &mut [])?;

        graph.reset_kv_slot(0, true)?;
        graph.reset_kv_slot(1, true)?;
        assert!(matches!(
            graph.import_kv_blocks(1, block_tokens, &[0, 1], &exported[..blk_bytes * 2 - 1]),
            Err(HalError::InvalidArgument(_))
        ));
        graph.import_kv_blocks(1, block_tokens, &[0, 1], &exported)?;
        graph.select_kv_slot(1)?;
        let mut slot1_logits = vec![0.0f32; cfg.vocab_size];
        let slot1_arg = graph.forward_token(11, prefix.len(), Some(&mut slot1_logits))?;
        let max_diff = baseline_logits
            .iter()
            .zip(&slot1_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(slot1_arg, baseline_arg);
        assert!(max_diff == 0.0, "kv_dtype={kv_dtype} diff={max_diff}");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gdn_snapshot_restore_roundtrip_is_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = lock_m5_gpu_test();
    let (_, non_gdn) = build_async_kv_test_graph(32, PRISM_KV_DTYPE_INT8, 1, 19)?;
    assert_eq!(non_gdn.gdn_state_bytes()?, 0);
    non_gdn.gdn_snapshot(&mut [])?;
    non_gdn.gdn_restore(&[])?;

    let cfg = MetalGraphConfig {
        vocab_size: 32,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 2,
        num_q_heads: 2,
        num_kv_heads: 2,
        head_dim: 32,
        max_seq_len: 16,
        group_size: 32,
        wht_block_size: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        quant_mode: METAL_QUANT_W4_HADAMARD_128,
        partial_rotary_dim: 16,
        attn_output_gate: 1,
        act_kind: METAL_ACT_SWIGLU,
        gdn_conv_kernel: 4,
        gdn_num_k_heads: 2,
        gdn_k_head_dim: 16,
        gdn_num_v_heads: 4,
        gdn_v_head_dim: 16,
        embed_scale: 1.0,
        ..Default::default()
    };
    let layers = [
        make_gdn_layer(&cfg, 31, true),
        make_attn_layer(&cfg, 61, 0, true, true),
    ];
    let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 47, 0.15);
    let final_norm = vec![1.0f32; cfg.hidden_size];
    let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
    let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

    let gdn_bytes = graph.gdn_state_bytes()?;
    assert!(gdn_bytes > 0);
    let prefix = [1u32, 5, 9, 13];
    let _ = graph.prefill_tokens(&prefix, 0, None)?;

    let mut gdn_snap = vec![0u8; gdn_bytes];
    assert!(matches!(
        graph.gdn_snapshot(&mut gdn_snap[..gdn_bytes - 1]),
        Err(HalError::InvalidArgument(_))
    ));
    graph.gdn_snapshot(&mut gdn_snap)?;
    let kv_bytes = graph.kv_block_bytes(4)?;
    let mut kv_snap = vec![0u8; kv_bytes];
    graph.export_kv_blocks(0, 4, &[0], &mut kv_snap)?;

    let mut baseline_logits = vec![0.0f32; cfg.vocab_size];
    let baseline_arg = graph.forward_token(17, prefix.len(), Some(&mut baseline_logits))?;

    graph.reset_kv(true);
    let _ = graph.prefill_tokens(&[2, 4, 6, 8, 10], 0, None)?;
    graph.capture_state_shadow()?;
    assert!(matches!(
        graph.gdn_restore(&gdn_snap[..gdn_bytes - 1]),
        Err(HalError::InvalidArgument(_))
    ));
    graph.import_kv_blocks(0, 4, &[0], &kv_snap)?;
    graph.gdn_restore(&gdn_snap)?;
    assert!(matches!(
        graph.rollback_state_shadow(),
        Err(HalError::KernelFailed(_))
    ));

    let mut restored_logits = vec![0.0f32; cfg.vocab_size];
    let restored_arg = graph.forward_token(17, prefix.len(), Some(&mut restored_logits))?;
    let max_diff = baseline_logits
        .iter()
        .zip(&restored_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(restored_arg, baseline_arg);
    assert!(max_diff == 0.0, "GDN restore diff={max_diff}");
    Ok(())
}
