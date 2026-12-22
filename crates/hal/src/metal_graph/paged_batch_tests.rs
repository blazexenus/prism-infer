use std::mem::{align_of, size_of};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize};

use crate::HalError;
use crate::ffi::{
    PrismPhase2ConfigRaw, PrismPhase2StatusRaw, PrismVarlenBatchDescRaw, PrismVarlenSeqDescRaw,
};
use crate::metal_graph::{
    MetalCausalGraph, MetalSampleParams, PRISM_KV_BLOCK_SIZE, PRISM_KV_DTYPE_INT8,
    PRISM_MAX_PAGED_SEQS, PRISM_MAX_VARLEN_TOKENS, PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
    PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF, Phase2Config, VarlenBatchInput, VarlenSeqDesc,
};

fn make_stub(plugin: bool, ple_dim: usize) -> MetalCausalGraph {
    MetalCausalGraph {
        handle: 1,
        vocab_size: 32,
        hidden_size: 16,
        max_seq_len: 64,
        num_layers: 2,
        group_size: 16,
        ple_dim,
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
        plugin: plugin.then_some((None, ptr::null())),
        external_moe_ctx: Mutex::new(None),
    }
}

#[test]
fn phase2_abi_structs_have_expected_sizes_and_alignment() {
    assert_eq!(size_of::<PrismPhase2ConfigRaw>(), 32);
    assert_eq!(align_of::<PrismPhase2ConfigRaw>(), 4);
    assert_eq!(size_of::<PrismPhase2StatusRaw>(), 40);
    assert_eq!(align_of::<PrismPhase2StatusRaw>(), 8);
    assert_eq!(size_of::<PrismVarlenSeqDescRaw>(), 32);
    assert_eq!(align_of::<PrismVarlenSeqDescRaw>(), 4);
    assert_eq!(
        size_of::<PrismVarlenBatchDescRaw>(),
        24 + 7 * size_of::<*const u8>()
    );
    assert_eq!(
        align_of::<PrismVarlenBatchDescRaw>(),
        align_of::<*const u8>()
    );
}

#[test]
fn phase2_config_and_paged_kv_validation_rejects_bad_inputs() -> Result<(), Box<dyn std::error::Error>> {
    let g = make_stub(false, 0);
    let p = make_stub(true, 0);

    for bad_ratio in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
        let cfg = Phase2Config {
            repack_vram_budget_ratio: bad_ratio,
            ..Default::default()
        };
        assert!(matches!(g.configure_phase2(cfg), Err(HalError::InvalidArgument(_))));
    }

    assert!(matches!(
        g.configure_phase2(Phase2Config { flags: 1 << 4, ..Default::default() }),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g.configure_phase2(Phase2Config { paged_kv_block_size: 12, ..Default::default() }),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g.configure_phase2(Phase2Config { max_varlen_tokens: PRISM_MAX_VARLEN_TOKENS + 1, ..Default::default() }),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g.configure_phase2(Phase2Config { max_paged_seqs: PRISM_MAX_PAGED_SEQS + 1, ..Default::default() }),
        Err(HalError::InvalidArgument(_))
    ));

    let valid_cfg = Phase2Config {
        flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO | PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
        paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
        paged_kv_num_blocks: 8,
        repack_vram_budget_ratio: 0.5,
        ..Default::default()
    };
    assert!(matches!(p.configure_phase2(valid_cfg), Err(HalError::Unavailable(_))));
    if cfg!(target_os = "macos") {
        assert!(matches!(g.configure_phase2(valid_cfg), Err(HalError::KernelFailed(_))));
    } else {
        assert!(matches!(g.configure_phase2(valid_cfg), Err(HalError::Unavailable(_))));
    }

    assert!(matches!(g.enable_paged_kv(0, 8), Err(HalError::InvalidArgument(_))));
    assert!(matches!(g.enable_paged_kv(12, 8), Err(HalError::InvalidArgument(_))));
    assert!(matches!(g.enable_paged_kv(512, 8), Err(HalError::InvalidArgument(_))));
    assert!(matches!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 0), Err(HalError::InvalidArgument(_))));
    assert!(!p.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);
    if cfg!(target_os = "macos") {
        assert!(matches!(
            g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8),
            Err(HalError::KernelFailed(_))
        ));
    } else {
        assert!(!g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);
    }
    Ok(())
}

#[test]
fn varlen_batch_validation_enforces_all_bounds() {
    let g = make_stub(false, 0);
    let p = make_stub(true, 0);
    let mut out_tok = [0u32; 4];
    let seqs = [VarlenSeqDesc {
        seq_id: 0,
        token_offset: 0,
        token_count: 2,
        start_pos: 0,
        block_table_offset: 0,
        num_blocks: 1,
    }];
    let blocks = [0u32, 1];
    let toks = [1u32, 2];
    let pos = [0u32, 1];
    let mask = [false, true];

    let base = VarlenBatchInput {
        seqs: &seqs,
        block_tables: &blocks,
        token_ids: &toks,
        positions: &pos,
        output_mask: &mask,
        ple_tok_batch: None,
        sample_params: None,
    };

    let empty = VarlenBatchInput { seqs: &[], token_ids: &[], positions: &[], output_mask: &[], ..base };
    assert!(matches!(g.forward_varlen_batch(&empty, None, &mut out_tok), Err(HalError::InvalidArgument(_))));

    let too_many_seqs = vec![seqs[0]; PRISM_MAX_PAGED_SEQS as usize + 1];
    let bad_seqs = VarlenBatchInput { seqs: &too_many_seqs, ..base };
    assert!(matches!(g.forward_varlen_batch(&bad_seqs, None, &mut out_tok), Err(HalError::InvalidArgument(_))));

    let too_many_toks = vec![1u32; PRISM_MAX_VARLEN_TOKENS as usize + 1];
    let too_many_pos = vec![0u32; PRISM_MAX_VARLEN_TOKENS as usize + 1];
    let too_many_mask = vec![false; PRISM_MAX_VARLEN_TOKENS as usize + 1];
    let bad_toks = VarlenBatchInput {
        token_ids: &too_many_toks,
        positions: &too_many_pos,
        output_mask: &too_many_mask,
        ..base
    };
    assert!(matches!(g.forward_varlen_batch(&bad_toks, None, &mut out_tok), Err(HalError::InvalidArgument(_))));

    let oob_blk = [VarlenSeqDesc { block_table_offset: 2, num_blocks: 1, ..seqs[0] }];
    assert!(matches!(
        g.forward_varlen_batch(&VarlenBatchInput { seqs: &oob_blk, ..base }, None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    let short_blk = [VarlenSeqDesc { start_pos: 16, num_blocks: 1, ..seqs[0] }];
    assert!(matches!(
        g.forward_varlen_batch(&VarlenBatchInput { seqs: &short_blk, ..base }, None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));

    let all_emit = [true, true];
    let mut one_out = [0u32; 1];
    assert!(matches!(
        g.forward_varlen_batch(&VarlenBatchInput { output_mask: &all_emit, ..base }, None, &mut one_out),
        Err(HalError::InvalidArgument(_))
    ));
    let mut short_logits = vec![0.0f32; 31];
    assert!(matches!(
        g.forward_varlen_batch(&base, Some(&mut short_logits), &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));
    let two_samples = [MetalSampleParams::default(), MetalSampleParams::default()];
    assert!(matches!(
        g.forward_varlen_batch(&VarlenBatchInput { sample_params: Some(&two_samples), ..base }, None, &mut out_tok),
        Err(HalError::InvalidArgument(_))
    ));

    assert!(matches!(
        p.forward_varlen_batch(&base, None, &mut out_tok),
        Err(HalError::Unavailable(_))
    ));
    if cfg!(target_os = "macos") {
        assert!(matches!(
            g.forward_varlen_batch(&base, None, &mut out_tok),
            Err(HalError::KernelFailed(_))
        ));
    } else {
        assert!(matches!(
            g.forward_varlen_batch(&base, None, &mut out_tok),
            Err(HalError::Unavailable(_))
        ));
    }
}

#[cfg(target_os = "macos")]
mod gpu_tests {
    use crate::ggml_quant::GgmlQuantKind;
    use crate::metal_graph::tests::{
        lock_m5_gpu_test, make_attn_layer, make_f32_vec, make_gdn_layer,
        pack_layer_with_mode, pack_weight,
    };
    use crate::metal_graph::{
        METAL_ACT_GEGLU, METAL_ACT_SWIGLU, METAL_MOE_SPARSE_SOFTMAX, METAL_QUANT_GGML,
        METAL_QUANT_W8, MetalGemma4MoeRef, MetalGemma4PleLayerRef, MetalGraphConfig,
        MetalGraphLayerRef, MetalLayerKindRef, MetalLayerPhase2cExt, MetalQwen4LayerRef,
        MetalQwen4PleRef, MetalWeightRef, PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_FP8,
        PRISM_KV_DTYPE_INT8,
    };
    use super::*;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let mant = b & 0x7FFFFF;
        if exp == 0 {
            return sign;
        }
        let h_exp = exp - 127 + 15;
        if h_exp <= 0 {
            return sign;
        }
        if h_exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((h_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut mx = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite(), "non-finite logit: x={x}, y={y}");
            mx = mx.max((x - y).abs());
        }
        mx
    }

    fn build_ggml_matrix(kind: GgmlQuantKind, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let block_elems = kind.block_elems();
        let block_bytes = kind.block_bytes();
        assert_eq!(cols % block_elems, 0);
        let blocks_per_row = cols / block_elems;
        let mut out = vec![0u8; rows * blocks_per_row * block_bytes];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * block_bytes;
                let s0 = f32_to_f16_bits(0.03 + (((r + b + seed) % 7) as f32) * 0.005);
                let s1 = f32_to_f16_bits(0.01 + (((r * 3 + b + seed) % 5) as f32) * 0.004);
                match kind {
                    GgmlQuantKind::Q4K => {
                        out[off..off + 2].copy_from_slice(&s0.to_le_bytes());
                        out[off + 2..off + 4].copy_from_slice(&s1.to_le_bytes());
                        for j in 0..12 {
                            out[off + 4 + j] = (((seed + r * 5 + b * 7 + j * 11) % 63) + 1) as u8;
                        }
                        for j in 0..128 {
                            let lo = ((seed + r + b + j) % 15) as u8;
                            let hi = ((seed + r * 3 + b + j * 5) % 15) as u8;
                            out[off + 16 + j] = lo | (hi << 4);
                        }
                    }
                    GgmlQuantKind::Q80 => {
                        out[off..off + 2].copy_from_slice(&s0.to_le_bytes());
                        for j in 0..32 {
                            let v = (((seed + r * 7 + b * 13 + j * 17) % 11) as i8) - 5;
                            out[off + 2 + j] = v as u8;
                        }
                    }
                    GgmlQuantKind::F16 => {
                        for j in 0..block_elems {
                            let v = f32_to_f16_bits((((seed + r + b + j) % 9) as f32 - 4.0) * 0.05);
                            out[off + j * 2..off + j * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => unreachable!("unsupported test ggml kind"),
                }
            }
        }
        out
    }

    #[test]
    fn paged_kv_varlen_parity_across_fp16_int8_fp8() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 64usize;
        let vocab = 32usize;
        for &kv_dtype in &[PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_INT8, PRISM_KV_DTYPE_FP8] {
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: 128,
                num_layers: 3,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 16,
                max_seq_len: 64,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_W8,
                partial_rotary_dim: 8,
                act_kind: METAL_ACT_SWIGLU,
                attn_logit_softcap: 25.0,
                final_logit_softcap: 25.0,
                kv_cache_dtype: kv_dtype,
                kv_slot_count: 2,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 11 + kv_dtype as usize, 0.12);
            let final_norm = vec![1.0f32; h];
            let l0 = make_attn_layer(&cfg, 100 + kv_dtype as usize * 30, 0, true, true);
            let l1 = make_attn_layer(&cfg, 200 + kv_dtype as usize * 30, 4, true, false);
            let l2 = make_attn_layer(&cfg, 300 + kv_dtype as usize * 30, 0, true, true);
            let mut r2 = l2.as_ref();
            r2.kv_source_layer = 0;
            let layer_refs = [l0.as_ref(), l1.as_ref(), r2];

            // Reference sequential forward_token execution
            let g_ref = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
            let prompt = [2u32, 5, 9, 14, 19, 23];
            let mut ref_logits_after_4 = vec![0.0f32; vocab];
            let mut ref_logits_final = vec![0.0f32; vocab];
            for (p, &t) in prompt[..4].iter().enumerate() {
                let dst = if p == 3 { Some(&mut ref_logits_after_4[..]) } else { None };
                let _ = g_ref.forward_token(t, p, dst)?;
            }
            let _ = g_ref.forward_token(prompt[4], 4, None)?;
            let ref_tok_final = g_ref.forward_token(prompt[5], 5, Some(&mut ref_logits_final))?;

            // Paged KV static-fallback first (paged_kv_enabled == 0), then paged KV enabled
            for &use_paged in &[false, true] {
                let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
                assert!(g.supports_phase2_varlen());
                if use_paged {
                    assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 16)?);
                }

                // Chunked prefill of first 4 tokens, emitting ONLY index 3 (output_mask = [F, F, F, T])
                let seqs = [VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 0,
                    token_count: 4,
                    start_pos: 0,
                    block_table_offset: 0,
                    num_blocks: 2,
                }];
                let blk_tbl = [3u32, 7u32];
                let pos4 = [0u32, 1, 2, 3];
                let mask4 = [false, false, false, true];
                let mut out_tok4 = [0u32; 1];
                let mut out_logits4 = vec![0.0f32; vocab];
                g.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &seqs,
                        block_tables: &blk_tbl,
                        token_ids: &prompt[..4],
                        positions: &pos4,
                        output_mask: &mask4,
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    Some(&mut out_logits4),
                    &mut out_tok4,
                )?;
                let d4 = max_abs_diff(&out_logits4, &ref_logits_after_4);
                assert!(
                    d4 < 3e-4,
                    "kv_dtype={kv_dtype} paged={use_paged} prefill chunk diff={d4}"
                );

                // Decode remaining 2 tokens across two varlen calls (testing GPU greedy sampler on last step)
                let dec1 = [VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 0,
                    token_count: 1,
                    start_pos: 4,
                    block_table_offset: 0,
                    num_blocks: 2,
                }];
                let mut empty_out: [u32; 0] = [];
                g.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &dec1,
                        block_tables: &blk_tbl,
                        token_ids: &prompt[4..5],
                        positions: &[4],
                        output_mask: &[false],
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    None,
                    &mut empty_out,
                )?;

                let dec2 = [VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 0,
                    token_count: 1,
                    start_pos: 5,
                    block_table_offset: 0,
                    num_blocks: 2,
                }];
                let mut out_tok_final = [0u32; 1];
                let mut out_logits_final = vec![0.0f32; vocab];
                let greedy = [MetalSampleParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    ..Default::default()
                }];
                g.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &dec2,
                        block_tables: &blk_tbl,
                        token_ids: &prompt[5..6],
                        positions: &[5],
                        output_mask: &[true],
                        ple_tok_batch: None,
                        sample_params: Some(&greedy),
                    },
                    Some(&mut out_logits_final),
                    &mut out_tok_final,
                )?;
                let df = max_abs_diff(&out_logits_final, &ref_logits_final);
                assert!(
                    df < 3e-4,
                    "kv_dtype={kv_dtype} paged={use_paged} decode diff={df}"
                );
                assert_eq!(out_tok_final[0], ref_tok_final);
            }
        }
        Ok(())
    }

    #[test]
    fn varlen_mixed_chunked_prefill_32seqs_cow_gdn_and_ple() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        // Part A: 32 concurrent sequences (mixed chunked prefill + decode + CoW shared prefix across block boundary 16)
        {
            let h = 64usize;
            let vocab = 32usize;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: 128,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 16,
                max_seq_len: 64,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 1,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 41, 0.12);
            let final_norm = vec![1.0f32; h];
            let l0 = make_attn_layer(&cfg, 51, 0, true, false);
            let l1 = make_attn_layer(&cfg, 61, 0, true, false);
            let refs = [l0.as_ref(), l1.as_ref()];

            // Clean reference for seq0 (16 prefix + 2 suffix A) and seq1 (16 prefix + 2 suffix B)
            let prefix_16: Vec<u32> = (0..16).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
            let suffix_a = [3u32, 17];
            let suffix_b = [9u32, 27];

            let g_ref_a = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let mut ref_logits_a = vec![0.0f32; vocab];
            for (p, &t) in prefix_16.iter().chain(suffix_a.iter()).enumerate() {
                let dst = if p == 17 { Some(&mut ref_logits_a[..]) } else { None };
                let _ = g_ref_a.forward_token(t, p, dst)?;
            }
            let g_ref_b = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let mut ref_logits_b = vec![0.0f32; vocab];
            for (p, &t) in prefix_16.iter().chain(suffix_b.iter()).enumerate() {
                let dst = if p == 17 { Some(&mut ref_logits_b[..]) } else { None };
                let _ = g_ref_b.forward_token(t, p, dst)?;
            }

            // Paged graph: prefill 16-token prefix once into shared CoW physical block #1,
            // then run 32 concurrent sequences in ONE varlen batch (seq 0 & seq 1 share block #1 via CoW!).
            let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 96)?);

            let shared_blk = [1u32];
            let prefill_seq = [VarlenSeqDesc {
                seq_id: 0,
                token_offset: 0,
                token_count: 16,
                start_pos: 0,
                block_table_offset: 0,
                num_blocks: 1,
            }];
            let pos16: Vec<u32> = (0..16).collect();
            let mask16 = [false; 16];
            let mut no_out: [u32; 0] = [];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &prefill_seq,
                    block_tables: &shared_blk,
                    token_ids: &prefix_16,
                    positions: &pos16,
                    output_mask: &mask16,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                None,
                &mut no_out,
            )?;

            // Construct mixed batch across 32 permuted sequences:
            // - seq_id=0 (suffix_a tok 0..2 at pos 16..18, blocks [1, 2], CoW prefix + 2-tok chunked prefill)
            // - seq_id=1 (suffix_b tok 0..2 at pos 16..18, blocks [1, 3], CoW prefix + 2-tok chunked prefill)
            // - seqs 2..31: 15 seqs doing 3-tok chunked prefill (start_pos=0) and 15 seqs sharing CoW block 1 at pos 16
            let mut seqs = Vec::with_capacity(32);
            let mut blk_tables = Vec::new();
            let mut token_ids = Vec::new();
            let mut positions = Vec::new();
            let mut output_mask = Vec::new();
            let mut out_logits_idx = Vec::new();
            let mut seq_a_out = usize::MAX;
            let mut seq_b_out = usize::MAX;

            for i in 0..32usize {
                let perm_id = ((i * 7 + 3) % 32) as u32;
                let tok_off = token_ids.len() as u32;
                let bt_off = blk_tables.len() as u32;
                if perm_id == 0 {
                    blk_tables.extend_from_slice(&[1u32, 2]);
                    token_ids.extend_from_slice(&suffix_a);
                    positions.extend_from_slice(&[16, 17]);
                    output_mask.extend_from_slice(&[false, true]);
                    seq_a_out = out_logits_idx.len();
                    out_logits_idx.push(perm_id);
                    seqs.push(VarlenSeqDesc {
                        seq_id: perm_id,
                        token_offset: tok_off,
                        token_count: 2,
                        start_pos: 16,
                        block_table_offset: bt_off,
                        num_blocks: 2,
                    });
                } else if perm_id == 1 {
                    blk_tables.extend_from_slice(&[1u32, 4]);
                    token_ids.extend_from_slice(&suffix_b);
                    positions.extend_from_slice(&[16, 17]);
                    output_mask.extend_from_slice(&[false, true]);
                    seq_b_out = out_logits_idx.len();
                    out_logits_idx.push(perm_id);
                    seqs.push(VarlenSeqDesc {
                        seq_id: perm_id,
                        token_offset: tok_off,
                        token_count: 2,
                        start_pos: 16,
                        block_table_offset: bt_off,
                        num_blocks: 2,
                    });
                } else if i % 2 == 0 {
                    // Chunked prefill 3 tokens on own physical block
                    let b = (10 + i) as u32;
                    blk_tables.push(b);
                    token_ids.extend_from_slice(&[(i % vocab) as u32, ((i + 1) % vocab) as u32, ((i + 2) % vocab) as u32]);
                    positions.extend_from_slice(&[0, 1, 2]);
                    output_mask.extend_from_slice(&[false, false, i % 4 == 0]);
                    if i % 4 == 0 {
                        out_logits_idx.push(perm_id);
                    }
                    seqs.push(VarlenSeqDesc {
                        seq_id: perm_id,
                        token_offset: tok_off,
                        token_count: 3,
                        start_pos: 0,
                        block_table_offset: bt_off,
                        num_blocks: 1,
                    });
                } else {
                    // Single-token decode sharing CoW prefix block #1 at pos 16 into unique tail block
                    let tail = (50 + i) as u32;
                    blk_tables.extend_from_slice(&[1u32, tail]);
                    token_ids.push(((i * 3) % vocab) as u32);
                    positions.push(16);
                    output_mask.push(true);
                    out_logits_idx.push(perm_id);
                    seqs.push(VarlenSeqDesc {
                        seq_id: perm_id,
                        token_offset: tok_off,
                        token_count: 1,
                        start_pos: 16,
                        block_table_offset: bt_off,
                        num_blocks: 2,
                    });
                }
            }

            let num_out = out_logits_idx.len();
            let mut out_tokens = vec![0u32; num_out];
            let mut out_logits = vec![0.0f32; num_out * vocab];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blk_tables,
                    token_ids: &token_ids,
                    positions: &positions,
                    output_mask: &output_mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_logits),
                &mut out_tokens,
            )?;

            let da = max_abs_diff(&out_logits[seq_a_out * vocab..(seq_a_out + 1) * vocab], &ref_logits_a);
            let db = max_abs_diff(&out_logits[seq_b_out * vocab..(seq_b_out + 1) * vocab], &ref_logits_b);
            assert!(da < 5e-3, "CoW seq A 32-seq mixed batch vs FP32 decode diff={da}");
            assert!(db < 5e-3, "CoW seq B 32-seq mixed batch vs FP32 decode diff={db}");

            // Same CoW outputs vs isolated chunked prefill reference (same SGMM/M4 precision path)
            let g_iso_a = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let mut iso_logits_a = vec![0.0f32; vocab];
            let all_a: Vec<u32> = prefix_16.iter().chain(suffix_a.iter()).copied().collect();
            let _ = g_iso_a.prefill_tokens(&all_a, 0, Some(&mut iso_logits_a))?;
            let da_iso = max_abs_diff(&out_logits[seq_a_out * vocab..(seq_a_out + 1) * vocab], &iso_logits_a);
            assert!(da_iso < 2e-3, "CoW seq A vs isolated prefill diff={da_iso}");
        }

        // Part B: Hybrid Full-Attn + GDN + Gemma-4 GPU PLE table across 2 slots in ONE varlen batch
        {
            let h = 128usize;
            let ple_dim = 128usize;
            let vocab = 32usize;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: 128,
                num_layers: 2,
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
                attn_logit_softcap: 20.0,
                final_logit_softcap: 20.0,
                embed_scale: (h as f32).sqrt(),
                ple_dim: ple_dim as u32,
                gdn_num_k_heads: 2,
                gdn_k_head_dim: 32,
                gdn_num_v_heads: 4,
                gdn_v_head_dim: 32,
                gdn_conv_kernel: 4,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 2,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 701, 0.10);
            let final_norm = vec![1.0f32; h];
            let l0_gdn = make_gdn_layer(&cfg, 710, false);
            let l1_attn = make_attn_layer(&cfg, 730, 0, false, true);

            let ple_gate0 = pack_weight(ple_dim, h, cfg.group_size, 1, 751, false);
            let ple_proj0 = pack_weight(h, ple_dim, cfg.group_size, 1, 752, false);
            let ple_post0 = vec![1.0f32; h];
            let ple_gate1 = pack_weight(ple_dim, h, cfg.group_size, 1, 753, false);
            let ple_proj1 = pack_weight(h, ple_dim, cfg.group_size, 1, 754, false);
            let ple_post1 = vec![1.0f32; h];
            let ple_model_proj = pack_weight(2 * ple_dim, h, cfg.group_size, 1, 755, false);
            let ple_proj_norm = vec![1.0f32; ple_dim];
            let attn_post0 = vec![1.0f32; h];
            let mlp_post0 = vec![1.0f32; h];
            let attn_post1 = vec![1.0f32; h];
            let mlp_post1 = vec![1.0f32; h];

            let mut r0 = l0_gdn.as_ref();
            r0.attn_post_norm = Some(&attn_post0);
            r0.mlp_post_norm = Some(&mlp_post0);
            r0.gemma4_ple = Some(MetalGemma4PleLayerRef {
                gate: ple_gate0.as_ref(),
                proj: ple_proj0.as_ref(),
                post_norm: &ple_post0,
            });
            let mut r1 = l1_attn.as_ref();
            r1.attn_post_norm = Some(&attn_post1);
            r1.mlp_post_norm = Some(&mlp_post1);
            r1.gemma4_ple = Some(MetalGemma4PleLayerRef {
                gate: ple_gate1.as_ref(),
                proj: ple_proj1.as_ref(),
                post_norm: &ple_post1,
            });
            let refs = [r0, r1];
            let ple_table = build_ggml_matrix(GgmlQuantKind::F16, vocab, 2 * ple_dim, 777);
            let ple_scale = (ple_dim as f32).sqrt();

            // Clean reference for slot 0 tokens and slot 1 tokens
            let seq0_toks = [1u32, 6, 12];
            let seq1_toks = [4u32, 15, 22];
            let g_ref0 = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            g_ref0.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;
            assert!(g_ref0.attach_ple_table(&ple_table, vocab, GgmlQuantKind::F16.ggml_type_id(), ple_scale)?);
            let mut ref0 = vec![0.0f32; vocab];
            for (p, &t) in seq0_toks.iter().enumerate() {
                let _ = g_ref0.forward_token(t, p, (p == 2).then_some(&mut ref0))?;
            }

            let g_ref1 = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            g_ref1.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;
            assert!(g_ref1.attach_ple_table(&ple_table, vocab, GgmlQuantKind::F16.ggml_type_id(), ple_scale)?);
            let mut ref1 = vec![0.0f32; vocab];
            for (p, &t) in seq1_toks.iter().enumerate() {
                let _ = g_ref1.forward_token(t, p, (p == 2).then_some(&mut ref1))?;
            }

            // Paged mixed varlen across slot 0 (prefill first 2 + decode 3rd) and slot 1 (prefill 3 in one shot)
            let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            g.attach_ple(ple_model_proj.as_ref(), &ple_proj_norm)?;
            assert!(g.attach_ple_table(&ple_table, vocab, GgmlQuantKind::F16.ggml_type_id(), ple_scale)?);
            assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 16)?);

            let blk = [1u32, 2];
            // Step 1: mixed batch: seq 0 gets [tok0, tok1], seq 1 gets [tok0]
            let s_step1 = [
                VarlenSeqDesc { seq_id: 0, token_offset: 0, token_count: 2, start_pos: 0, block_table_offset: 0, num_blocks: 1 },
                VarlenSeqDesc { seq_id: 1, token_offset: 2, token_count: 1, start_pos: 0, block_table_offset: 1, num_blocks: 1 },
            ];
            let mut none_tok: [u32; 0] = [];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &s_step1,
                    block_tables: &blk,
                    token_ids: &[seq0_toks[0], seq0_toks[1], seq1_toks[0]],
                    positions: &[0, 1, 0],
                    output_mask: &[false, false, false],
                    ple_tok_batch: None,
                    sample_params: None,
                },
                None,
                &mut none_tok,
            )?;

            // Step 2: seq 1 gets 2 tokens (chunked continuation), seq 0 gets 1 token (decode) -> both emit final logits!
            let s_step2 = [
                VarlenSeqDesc { seq_id: 1, token_offset: 0, token_count: 2, start_pos: 1, block_table_offset: 1, num_blocks: 1 },
                VarlenSeqDesc { seq_id: 0, token_offset: 2, token_count: 1, start_pos: 2, block_table_offset: 0, num_blocks: 1 },
            ];
            let mut out_t = [0u32; 2];
            let mut out_l = vec![0.0f32; 2 * vocab];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &s_step2,
                    block_tables: &blk,
                    token_ids: &[seq1_toks[1], seq1_toks[2], seq0_toks[2]],
                    positions: &[1, 2, 2],
                    output_mask: &[false, true, true],
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_l),
                &mut out_t,
            )?;
            let d1 = max_abs_diff(&out_l[..vocab], &ref1);
            let d0 = max_abs_diff(&out_l[vocab..], &ref0);
            assert!(d1 < 5e-4, "Hybrid GDN+PLE slot 1 varlen diff={d1}");
            assert!(d0 < 5e-4, "Hybrid GDN+PLE slot 0 varlen diff={d0}");
        }
        Ok(())
    }

    #[test]
    fn phase2_weight_repack_q4k_and_q80_parity() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 256usize;
        let inter = 256usize;
        let vocab = 32usize;
        for &kind in &[GgmlQuantKind::Q4K, GgmlQuantKind::Q80] {
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: inter,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                max_seq_len: 32,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_GGML,
                act_kind: METAL_ACT_SWIGLU,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 1,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 801, 0.08);
            let final_norm = vec![1.0f32; h];
            let norm = vec![1.0f32; h];

            let q_dim = 4 * 64usize;
            let kv_dim = 2 * 64usize;
            let make_l = |s: usize| {
                (
                    build_ggml_matrix(kind, q_dim, h, s + 1),
                    build_ggml_matrix(kind, kv_dim, h, s + 2),
                    build_ggml_matrix(kind, kv_dim, h, s + 3),
                    build_ggml_matrix(kind, h, q_dim, s + 4),
                    build_ggml_matrix(kind, inter, h, s + 5),
                    build_ggml_matrix(kind, inter, h, s + 6),
                    build_ggml_matrix(kind, h, inter, s + 7),
                )
            };
            let w0 = make_l(10);
            let w1 = make_l(20);
            let refs = [&w0, &w1].map(|w| MetalGraphLayerRef {
                input_norm: &norm,
                kind: MetalLayerKindRef::FullAttention {
                    q: MetalWeightRef::Ggml { kind, weights: &w.0 },
                    q_b: None,
                    k: MetalWeightRef::Ggml { kind, weights: &w.1 },
                    k_b: None,
                    v: MetalWeightRef::Ggml { kind, weights: &w.2 },
                    v_b: None,
                    o: MetalWeightRef::Ggml { kind, weights: &w.3 },
                    o_b: None,
                    q_norm: None,
                    k_norm: None,
                    sliding_window: 0,
                    num_kv_heads: 0,
                    head_dim: 0,
                    partial_rotary_dim: None,
                    rope_theta: 0.0,
                },
                post_attn_norm: &norm,
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                inter_dim: 0,
                kv_source_layer: -1,
                moe_has_dense_mlp: true,
                gate: Some(MetalWeightRef::Ggml { kind, weights: &w.4 }),
                up: Some(MetalWeightRef::Ggml { kind, weights: &w.5 }),
                down: Some(MetalWeightRef::Ggml { kind, weights: &w.6 }),
                gemma4_moe: None,
                gemma4_ple: None,
            });

            // Baseline graph with repack OFF
            let g_off = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let st_off = g_off.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
                paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
                paged_kv_num_blocks: 8,
                repack_vram_budget_ratio: 0.5,
                ..Default::default()
            })?;
            assert!(!st_off.weight_repack_active);
            assert_eq!(st_off.repacked_layer_count, 0);

            // Graph with repack AUTO
            let g_on = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let st_on = g_on.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
                paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
                paged_kv_num_blocks: 8,
                repack_vram_budget_ratio: 0.5,
                ..Default::default()
            })?;
            assert!(st_on.weight_repack_active);
            assert!(st_on.repacked_layer_count > 0);
            assert!(st_on.repacked_bytes > 0);

            // 1) B=1 GEMV path parity via forward_token + varlen B=1
            let mut l_off_b1 = vec![0.0f32; vocab];
            let mut l_on_b1 = vec![0.0f32; vocab];
            let tok_off_b1 = g_off.forward_token(3, 0, Some(&mut l_off_b1))?;
            let tok_on_b1 = g_on.forward_token(3, 0, Some(&mut l_on_b1))?;
            let d_b1 = max_abs_diff(&l_on_b1, &l_off_b1);
            assert!(d_b1 < 5e-4, "{kind:?} B=1 repack parity diff={d_b1}");
            assert_eq!(tok_on_b1, tok_off_b1);

            // 2) B>=2 GEMM batch path parity via 5-token chunked varlen batch
            let seqs = [VarlenSeqDesc {
                seq_id: 0,
                token_offset: 0,
                token_count: 5,
                start_pos: 1,
                block_table_offset: 0,
                num_blocks: 1,
            }];
            let blks = [1u32];
            let toks5 = [4u32, 9, 13, 18, 25];
            let pos5 = [1u32, 2, 3, 4, 5];
            let mask5 = [false, false, false, false, true];
            let batch_in = VarlenBatchInput {
                seqs: &seqs,
                block_tables: &blks,
                token_ids: &toks5,
                positions: &pos5,
                output_mask: &mask5,
                ple_tok_batch: None,
                sample_params: None,
            };
            let mut l_off_b5 = vec![0.0f32; vocab];
            let mut l_on_b5 = vec![0.0f32; vocab];
            let mut t_off_b5 = [0u32; 1];
            let mut t_on_b5 = [0u32; 1];
            g_off.forward_varlen_batch(&batch_in, Some(&mut l_off_b5), &mut t_off_b5)?;
            g_on.forward_varlen_batch(&batch_in, Some(&mut l_on_b5), &mut t_on_b5)?;
            let d_b5 = max_abs_diff(&l_on_b5, &l_off_b5);
            assert!(d_b5 < 5e-4, "{kind:?} B=5 repack parity diff={d_b5}");
            assert_eq!(t_on_b5, t_off_b5);

            // 3) Dynamic toggle OFF -> still matches baseline
            let st_reoff = g_on.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
                repack_vram_budget_ratio: 0.5,
                ..Default::default()
            })?;
            assert!(!st_reoff.weight_repack_active);
            let mut l_off_next = vec![0.0f32; vocab];
            let mut l_reoff_next = vec![0.0f32; vocab];
            let _ = g_off.forward_token(7, 6, Some(&mut l_off_next))?;
            let _ = g_on.forward_token(7, 6, Some(&mut l_reoff_next))?;
            let d_toggle = max_abs_diff(&l_reoff_next, &l_off_next);
            assert!(d_toggle < 5e-4, "{kind:?} repack toggle-off diff={d_toggle}");
        }
        Ok(())
    }

    #[test]
    fn qwen4_ple_multislot_varlen_isolation() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let hc = 2usize;
        let lr = 4usize;
        let ple_dim = 64usize;
        let vocab = 32usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            qwen4_hc_count: hc as u32,
            qwen4_hc_lowrank: lr as u32,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 2,
            ..Default::default()
        };
        let embed = make_f32_vec(vocab * h, 901, 0.12);
        let final_norm = vec![1.0f32; h];
        let layer = pack_layer_with_mode(&cfg, 910, METAL_QUANT_W8, false, 0.25);
        let layer_refs = [layer.as_ref()];

        let hc_h = hc * h;
        let hc_norm = vec![1.0f32; hc_h];
        let hc_down = make_f32_vec(lr * hc_h, 911, 0.05);
        let hc_up = make_f32_vec(hc_h * lr, 912, 0.05);
        let hc_inj = make_f32_vec(hc * hc_h, 913, 0.05);
        let q4_layer = MetalQwen4LayerRef {
            attn_hc_norm: &hc_norm,
            attn_hc_down: &hc_down,
            attn_hc_up: &hc_up,
            attn_hc_inject: &hc_inj,
            mlp_hc_norm: &hc_norm,
            mlp_hc_down: &hc_down,
            mlp_hc_up: &hc_up,
            mlp_hc_inject: &hc_inj,
            shared_expert_gate: None,
        };
        let key_proj = pack_weight(hc_h, ple_dim, cfg.group_size, cfg.wht_block_size, 914, false);
        let val_proj = pack_weight(h, ple_dim, cfg.group_size, cfg.wht_block_size, 915, false);
        let norm_key = vec![1.0f32; hc_h];
        let norm_query = vec![1.0f32; hc_h];
        let norm_conv = vec![1.0f32; hc_h];
        let conv_k = 4usize;
        let conv_w = make_f32_vec(hc_h * conv_k, 916, 0.2);
        let ple_ref = MetalQwen4PleRef {
            layer_idx: 0,
            embed_dim: ple_dim,
            conv_kernel: conv_k,
            conv_dilation: 1,
            key_proj: key_proj.as_ref(),
            value_proj: val_proj.as_ref(),
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv1d_weight: &conv_w,
        };

        let make_q4_graph = || -> Result<MetalCausalGraph, Box<dyn std::error::Error>> {
            let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
            g.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], Some(ple_ref))?;
            Ok(g)
        };

        let ple_shared = make_f32_vec(ple_dim, 920, 0.35);
        let g_ref0 = make_q4_graph()?;
        g_ref0.set_qwen4_ple_layer_embed(0, &ple_shared)?;
        let mut ref0 = vec![0.0f32; vocab];
        for (p, &t) in [1u32, 4, 7].iter().enumerate() {
            let _ = g_ref0.forward_token(t, p, (p == 2).then_some(&mut ref0))?;
        }

        let g_ref1 = make_q4_graph()?;
        g_ref1.set_qwen4_ple_layer_embed(0, &ple_shared)?;
        let mut ref1 = vec![0.0f32; vocab];
        for (p, &t) in [2u32, 8, 15].iter().enumerate() {
            let _ = g_ref1.forward_token(t, p, (p == 2).then_some(&mut ref1))?;
        }

        // Interleave slot 0 and slot 1 via forward_varlen_batch across 3 turns without cross-slot corruption
        let g = make_q4_graph()?;
        g.set_qwen4_ple_layer_embed(0, &ple_shared)?;
        assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);
        let blk = [1u32, 2];
        for turn in 0..3u32 {
            let s0_tok = [1u32, 4, 7][turn as usize];
            let s1_tok = [2u32, 8, 15][turn as usize];
            let seqs = [
                VarlenSeqDesc { seq_id: 0, token_offset: 0, token_count: 1, start_pos: turn, block_table_offset: 0, num_blocks: 1 },
                VarlenSeqDesc { seq_id: 1, token_offset: 1, token_count: 1, start_pos: turn, block_table_offset: 1, num_blocks: 1 },
            ];
            let emit = turn == 2;
            let mut out_t = vec![0u32; if emit { 2 } else { 0 }];
            let mut out_l = vec![0.0f32; if emit { 2 * vocab } else { 0 }];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blk,
                    token_ids: &[s0_tok, s1_tok],
                    positions: &[turn, turn],
                    output_mask: &[emit, emit],
                    ple_tok_batch: None,
                    sample_params: None,
                },
                emit.then_some(out_l.as_mut_slice()),
                &mut out_t,
            )?;
            if emit {
                let d0 = max_abs_diff(&out_l[..vocab], &ref0);
                let d1 = max_abs_diff(&out_l[vocab..], &ref1);
                assert!(d0 < 1e-4, "Qwen4 PLE slot 0 diff={d0}");
                assert!(d1 < 1e-4, "Qwen4 PLE slot 1 diff={d1}");
            }
        }

        // Verify resetting slot 1 alone does not disturb slot 0 when resuming at pos=3,
        // and slot 1 cleanly restarts from pos=0 matching ref_slot1_pos0.
        let mut ref0_pos3 = vec![0.0f32; vocab];
        let _ = g_ref0.forward_token(10, 3, Some(&mut ref0_pos3))?;
        let g_fresh1 = make_q4_graph()?;
        g_fresh1.set_qwen4_ple_layer_embed(0, &ple_shared)?;
        let mut ref1_pos0 = vec![0.0f32; vocab];
        let _ = g_fresh1.forward_token(5, 0, Some(&mut ref1_pos0))?;

        g.reset_kv_slot(1, true)?;
        let seqs_after = [
            VarlenSeqDesc { seq_id: 0, token_offset: 0, token_count: 1, start_pos: 3, block_table_offset: 0, num_blocks: 1 },
            VarlenSeqDesc { seq_id: 1, token_offset: 1, token_count: 1, start_pos: 0, block_table_offset: 1, num_blocks: 1 },
        ];
        let mut out_t = [0u32; 2];
        let mut out_l = vec![0.0f32; 2 * vocab];
        g.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs_after,
                block_tables: &blk,
                token_ids: &[10, 5],
                positions: &[3, 0],
                output_mask: &[true, true],
                ple_tok_batch: None,
                sample_params: None,
            },
            Some(&mut out_l),
            &mut out_t,
        )?;
        assert!(max_abs_diff(&out_l[..vocab], &ref0_pos3) < 1e-4);
        assert!(max_abs_diff(&out_l[vocab..], &ref1_pos0) < 1e-4);
        Ok(())
    }

    #[test]
    fn varlen_gdn_chunkwise_wy_mixed_prefill_decode_kd128_vd128_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let vocab = 64usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 128,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            gdn_num_k_heads: 2,
            gdn_k_head_dim: 128,
            gdn_num_v_heads: 4,
            gdn_v_head_dim: 128,
            gdn_conv_kernel: 4,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 3,
            ..Default::default()
        };
        let embed = make_f32_vec(vocab * h, 1101, 0.12);
        let final_norm = vec![1.0f32; h];
        let l0_gdn = make_gdn_layer(&cfg, 1110, false);
        let l1_attn = make_attn_layer(&cfg, 1150, 0, false, true);
        let refs = [l0_gdn.as_ref(), l1_attn.as_ref()];

        // 3 mixed sequences covering all varlen GDN paths:
        // - seq0 (slot 0): fresh prefill len=64, pos=0..63 (2 full C=32 WY chunks from reset)
        // - seq1 (slot 1): prefix 16 + continuation chunk len=40, pos=16..55 (non-reset WY: 32 + 8)
        // - seq2 (slot 2): prefix 20 + single-step decode len=1, pos=20 (co-batched serial fallback)
        // Plus one extra follow-up decode token on all 3 sequences to verify final conv/ssm states.
        let seq0_toks: Vec<u32> = (0..65).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        let seq1_toks: Vec<u32> = (0..57).map(|i| ((i * 11 + 5) % vocab) as u32).collect();
        let seq2_toks: Vec<u32> = (0..22).map(|i| ((i * 13 + 9) % vocab) as u32).collect();

        // Per-sequence token-by-token reference graphs
        struct RefStepPair {
            mid_logits: Vec<f32>,
            mid_tok: u32,
            end_logits: Vec<f32>,
            end_tok: u32,
        }
        let run_ref = |toks: &[u32], mid_pos: usize| -> Result<RefStepPair, Box<dyn std::error::Error>> {
            let g_ref = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let mut mid_logits = vec![0.0f32; vocab];
            let mut end_logits = vec![0.0f32; vocab];
            let mut mid_tok = 0u32;
            let mut end_tok = 0u32;
            let last_pos = toks.len() - 1;
            for (p, &t) in toks.iter().enumerate() {
                if p == mid_pos {
                    mid_tok = g_ref.forward_token(t, p, Some(&mut mid_logits))?;
                } else if p == last_pos {
                    end_tok = g_ref.forward_token(t, p, Some(&mut end_logits))?;
                } else {
                    let _ = g_ref.forward_token(t, p, None)?;
                }
            }
            Ok(RefStepPair { mid_logits, mid_tok, end_logits, end_tok })
        };
        let ref0 = run_ref(&seq0_toks, 63)?;
        let ref1 = run_ref(&seq1_toks, 55)?;
        let ref2 = run_ref(&seq2_toks, 20)?;

        // Also run isolated single-sequence prefill_tokens (which uses g_gdn_chunk_prefill)
        // for seq0 and seq1 to verify exact parity with the single-seq WY kernel.
        let run_iso_prefill = |chunks: &[&[u32]],
                               final_tok: u32|
         -> Result<(Vec<f32>, Vec<f32>), Box<dyn std::error::Error>> {
            let g_iso = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let mut pos = 0usize;
            let mut mid_logits = vec![0.0f32; vocab];
            for (ci, ch) in chunks.iter().enumerate() {
                let dst = if ci + 1 == chunks.len() { Some(&mut mid_logits[..]) } else { None };
                let _ = g_iso.prefill_tokens(ch, pos, dst)?;
                pos += ch.len();
            }
            let mut end_logits = vec![0.0f32; vocab];
            let _ = g_iso.forward_token(final_tok, pos, Some(&mut end_logits))?;
            Ok((mid_logits, end_logits))
        };
        let (iso0_mid, iso0_end) = run_iso_prefill(&[&seq0_toks[..64]], seq0_toks[64])?;
        let (iso1_mid, iso1_end) =
            run_iso_prefill(&[&seq1_toks[..16], &seq1_toks[16..56]], seq1_toks[56])?;

        // Target varlen graph with Paged KV enabled
        let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
        assert!(g.supports_phase2_varlen());
        assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 32)?);

        // Physical blocks: slot0 -> [1,2,3,4,5], slot1 -> [6,7,8,9], slot2 -> [10,11]
        let blk_slot0 = [1u32, 2, 3, 4, 5];
        let blk_slot1 = [6u32, 7, 8, 9];
        let blk_slot2 = [10u32, 11];

        // Warmup step: prefill seq1 prefix (pos 0..15, len=16) and seq2 prefix (pos 0..19, len=20)
        {
            let mut blk_tables = Vec::new();
            blk_tables.extend_from_slice(&blk_slot1);
            blk_tables.extend_from_slice(&blk_slot2);
            let mut token_ids = Vec::new();
            token_ids.extend_from_slice(&seq1_toks[..16]);
            token_ids.extend_from_slice(&seq2_toks[..20]);
            let mut positions = Vec::new();
            positions.extend(0u32..16u32);
            positions.extend(0u32..20u32);
            let output_mask = vec![false; token_ids.len()];
            let seqs = [
                VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 0,
                    token_count: 16,
                    start_pos: 0,
                    block_table_offset: 0,
                    num_blocks: blk_slot1.len() as u32,
                },
                VarlenSeqDesc {
                    seq_id: 2,
                    token_offset: 16,
                    token_count: 20,
                    start_pos: 0,
                    block_table_offset: blk_slot1.len() as u32,
                    num_blocks: blk_slot2.len() as u32,
                },
            ];
            let mut no_out: [u32; 0] = [];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blk_tables,
                    token_ids: &token_ids,
                    positions: &positions,
                    output_mask: &output_mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                None,
                &mut no_out,
            )?;
        }

        // Mixed varlen batch:
        // seq0: len=64 (pos 0..63), seq1: len=40 (pos 16..55), seq2: len=1 (pos 20)
        {
            let mut blk_tables = Vec::new();
            let bt0 = blk_tables.len() as u32;
            blk_tables.extend_from_slice(&blk_slot0);
            let bt1 = blk_tables.len() as u32;
            blk_tables.extend_from_slice(&blk_slot1);
            let bt2 = blk_tables.len() as u32;
            blk_tables.extend_from_slice(&blk_slot2);

            let mut token_ids = Vec::with_capacity(64 + 40 + 1);
            let mut positions = Vec::with_capacity(64 + 40 + 1);
            let mut output_mask = Vec::with_capacity(64 + 40 + 1);

            let off0 = token_ids.len() as u32;
            token_ids.extend_from_slice(&seq0_toks[..64]);
            positions.extend(0u32..64u32);
            output_mask.extend(std::iter::repeat_n(false, 63));
            output_mask.push(true);

            let off1 = token_ids.len() as u32;
            token_ids.extend_from_slice(&seq1_toks[16..56]);
            positions.extend(16u32..56u32);
            output_mask.extend(std::iter::repeat_n(false, 39));
            output_mask.push(true);

            let off2 = token_ids.len() as u32;
            token_ids.push(seq2_toks[20]);
            positions.push(20u32);
            output_mask.push(true);

            let seqs = [
                VarlenSeqDesc {
                    seq_id: 0,
                    token_offset: off0,
                    token_count: 64,
                    start_pos: 0,
                    block_table_offset: bt0,
                    num_blocks: blk_slot0.len() as u32,
                },
                VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: off1,
                    token_count: 40,
                    start_pos: 16,
                    block_table_offset: bt1,
                    num_blocks: blk_slot1.len() as u32,
                },
                VarlenSeqDesc {
                    seq_id: 2,
                    token_offset: off2,
                    token_count: 1,
                    start_pos: 20,
                    block_table_offset: bt2,
                    num_blocks: blk_slot2.len() as u32,
                },
            ];
            let mut out_tok = [0u32; 3];
            let mut out_logits = vec![0.0f32; 3 * vocab];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blk_tables,
                    token_ids: &token_ids,
                    positions: &positions,
                    output_mask: &output_mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_logits),
                &mut out_tok,
            )?;

            let d0 = max_abs_diff(&out_logits[0..vocab], &ref0.mid_logits);
            let d1 = max_abs_diff(&out_logits[vocab..2 * vocab], &ref1.mid_logits);
            let d2 = max_abs_diff(&out_logits[2 * vocab..3 * vocab], &ref2.mid_logits);
            let d0_iso = max_abs_diff(&out_logits[0..vocab], &iso0_mid);
            let d1_iso = max_abs_diff(&out_logits[vocab..2 * vocab], &iso1_mid);
            assert!(d0 < 5e-3, "GDN varlen WY seq0 (len=64, pos=0..63) diff={d0}");
            assert!(d1 < 5e-3, "GDN varlen WY seq1 (len=40, pos=16..55) diff={d1}");
            assert!(d2 < 5e-3, "GDN varlen WY seq2 (len=1, pos=20) diff={d2}");
            assert!(d0_iso < 5e-4, "GDN varlen WY seq0 vs single-seq WY diff={d0_iso}");
            assert!(d1_iso < 5e-4, "GDN varlen WY seq1 vs single-seq WY diff={d1_iso}");
            assert_eq!(out_tok[0], ref0.mid_tok, "seq0 argmax mismatch");
            assert_eq!(out_tok[1], ref1.mid_tok, "seq1 argmax mismatch");
            assert_eq!(out_tok[2], ref2.mid_tok, "seq2 argmax mismatch");
        }

        // Follow-up pure decode step (max_seq_toks == 1) across all 3 slots to verify persisted GDN states
        {
            let mut blk_tables = Vec::new();
            let bt0 = blk_tables.len() as u32;
            blk_tables.extend_from_slice(&blk_slot0);
            let bt1 = blk_tables.len() as u32;
            blk_tables.extend_from_slice(&blk_slot1);
            let bt2 = blk_tables.len() as u32;
            blk_tables.extend_from_slice(&blk_slot2);

            let seqs = [
                VarlenSeqDesc {
                    seq_id: 0,
                    token_offset: 0,
                    token_count: 1,
                    start_pos: 64,
                    block_table_offset: bt0,
                    num_blocks: blk_slot0.len() as u32,
                },
                VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 1,
                    token_count: 1,
                    start_pos: 56,
                    block_table_offset: bt1,
                    num_blocks: blk_slot1.len() as u32,
                },
                VarlenSeqDesc {
                    seq_id: 2,
                    token_offset: 2,
                    token_count: 1,
                    start_pos: 21,
                    block_table_offset: bt2,
                    num_blocks: blk_slot2.len() as u32,
                },
            ];
            let mut out_tok = [0u32; 3];
            let mut out_logits = vec![0.0f32; 3 * vocab];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blk_tables,
                    token_ids: &[seq0_toks[64], seq1_toks[56], seq2_toks[21]],
                    positions: &[64, 56, 21],
                    output_mask: &[true, true, true],
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_logits),
                &mut out_tok,
            )?;
            let d0 = max_abs_diff(&out_logits[0..vocab], &ref0.end_logits);
            let d1 = max_abs_diff(&out_logits[vocab..2 * vocab], &ref1.end_logits);
            let d2 = max_abs_diff(&out_logits[2 * vocab..3 * vocab], &ref2.end_logits);
            let d0_iso = max_abs_diff(&out_logits[0..vocab], &iso0_end);
            let d1_iso = max_abs_diff(&out_logits[vocab..2 * vocab], &iso1_end);
            assert!(d0 < 5e-3, "GDN post-WY decode seq0 diff={d0}");
            assert!(d1 < 5e-3, "GDN post-WY decode seq1 diff={d1}");
            assert!(d2 < 5e-3, "GDN post-WY decode seq2 diff={d2}");
            assert!(d0_iso < 5e-4, "GDN post-WY seq0 vs single-seq WY diff={d0_iso}");
            assert!(d1_iso < 5e-4, "GDN post-WY seq1 vs single-seq WY diff={d1_iso}");
            assert_eq!(out_tok[0], ref0.end_tok, "post-WY seq0 argmax mismatch");
            assert_eq!(out_tok[1], ref1.end_tok, "post-WY seq1 argmax mismatch");
            assert_eq!(out_tok[2], ref2.end_tok, "post-WY seq2 argmax mismatch");
        }
        Ok(())
    }

    #[test]
    fn varlen_gdn_chunkwise_wy_non128_kd64_vd128_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let vocab = 64usize;

        for (case_idx, &(kd, vd)) in [(64usize, 128usize), (64usize, 64usize), (96usize, 48usize)]
            .iter()
            .enumerate()
        {
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: 256,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 128,
                group_size: 64,
                wht_block_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                gdn_num_k_heads: 2,
                gdn_k_head_dim: kd as u32,
                gdn_num_v_heads: 4,
                gdn_v_head_dim: vd as u32,
                gdn_conv_kernel: 4,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 3,
                ..Default::default()
            };
            let seed_base = 1300 + case_idx * 97;
            let embed = make_f32_vec(vocab * h, seed_base + 1, 0.12);
            let final_norm = vec![1.0f32; h];
            let l0_gdn = make_gdn_layer(&cfg, seed_base + 10, false);
            let l1_attn = make_attn_layer(&cfg, seed_base + 50, 0, false, true);
            let refs = [l0_gdn.as_ref(), l1_attn.as_ref()];

            let seq0_toks: Vec<u32> = (0..65).map(|i| ((i * 7 + 3 + case_idx) % vocab) as u32).collect();
            let seq1_toks: Vec<u32> = (0..57).map(|i| ((i * 11 + 5 + case_idx) % vocab) as u32).collect();
            let seq2_toks: Vec<u32> = (0..22).map(|i| ((i * 13 + 9 + case_idx) % vocab) as u32).collect();

            struct RefStepPair {
                mid_logits: Vec<f32>,
                mid_tok: u32,
                end_logits: Vec<f32>,
                end_tok: u32,
            }
            let run_ref = |toks: &[u32], mid_pos: usize| -> Result<RefStepPair, Box<dyn std::error::Error>> {
                let g_ref = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
                let mut mid_logits = vec![0.0f32; vocab];
                let mut end_logits = vec![0.0f32; vocab];
                let mut mid_tok = 0u32;
                let mut end_tok = 0u32;
                let last_pos = toks.len() - 1;
                for (p, &t) in toks.iter().enumerate() {
                    if p == mid_pos {
                        mid_tok = g_ref.forward_token(t, p, Some(&mut mid_logits))?;
                    } else if p == last_pos {
                        end_tok = g_ref.forward_token(t, p, Some(&mut end_logits))?;
                    } else {
                        let _ = g_ref.forward_token(t, p, None)?;
                    }
                }
                Ok(RefStepPair { mid_logits, mid_tok, end_logits, end_tok })
            };
            let ref0 = run_ref(&seq0_toks, 63)?;
            let ref1 = run_ref(&seq1_toks, 55)?;
            let ref2 = run_ref(&seq2_toks, 20)?;

            let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            assert!(g.supports_phase2_varlen());
            assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 32)?);

            let blk_slot0 = [1u32, 2, 3, 4, 5];
            let blk_slot1 = [6u32, 7, 8, 9];
            let blk_slot2 = [10u32, 11];

            // Warmup: seq1 prefix (len=16) + seq2 prefix (len=20)
            {
                let mut blk_tables = Vec::new();
                blk_tables.extend_from_slice(&blk_slot1);
                blk_tables.extend_from_slice(&blk_slot2);
                let mut token_ids = Vec::new();
                token_ids.extend_from_slice(&seq1_toks[..16]);
                token_ids.extend_from_slice(&seq2_toks[..20]);
                let mut positions = Vec::new();
                positions.extend(0u32..16u32);
                positions.extend(0u32..20u32);
                let output_mask = vec![false; token_ids.len()];
                let seqs = [
                    VarlenSeqDesc {
                        seq_id: 1,
                        token_offset: 0,
                        token_count: 16,
                        start_pos: 0,
                        block_table_offset: 0,
                        num_blocks: blk_slot1.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 2,
                        token_offset: 16,
                        token_count: 20,
                        start_pos: 0,
                        block_table_offset: blk_slot1.len() as u32,
                        num_blocks: blk_slot2.len() as u32,
                    },
                ];
                let mut no_out: [u32; 0] = [];
                g.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &seqs,
                        block_tables: &blk_tables,
                        token_ids: &token_ids,
                        positions: &positions,
                        output_mask: &output_mask,
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    None,
                    &mut no_out,
                )?;
            }

            // Mixed batch: seq0 fresh prefill len=64 (2 WY chunks), seq1 continuation len=40 (non-reset WY 32+8), seq2 decode len=1
            {
                let mut blk_tables = Vec::new();
                let bt0 = blk_tables.len() as u32;
                blk_tables.extend_from_slice(&blk_slot0);
                let bt1 = blk_tables.len() as u32;
                blk_tables.extend_from_slice(&blk_slot1);
                let bt2 = blk_tables.len() as u32;
                blk_tables.extend_from_slice(&blk_slot2);

                let mut token_ids = Vec::with_capacity(64 + 40 + 1);
                let mut positions = Vec::with_capacity(64 + 40 + 1);
                let mut output_mask = Vec::with_capacity(64 + 40 + 1);

                let off0 = token_ids.len() as u32;
                token_ids.extend_from_slice(&seq0_toks[..64]);
                positions.extend(0u32..64u32);
                output_mask.extend(std::iter::repeat_n(false, 63));
                output_mask.push(true);

                let off1 = token_ids.len() as u32;
                token_ids.extend_from_slice(&seq1_toks[16..56]);
                positions.extend(16u32..56u32);
                output_mask.extend(std::iter::repeat_n(false, 39));
                output_mask.push(true);

                let off2 = token_ids.len() as u32;
                token_ids.push(seq2_toks[20]);
                positions.push(20u32);
                output_mask.push(true);

                let seqs = [
                    VarlenSeqDesc {
                        seq_id: 0,
                        token_offset: off0,
                        token_count: 64,
                        start_pos: 0,
                        block_table_offset: bt0,
                        num_blocks: blk_slot0.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 1,
                        token_offset: off1,
                        token_count: 40,
                        start_pos: 16,
                        block_table_offset: bt1,
                        num_blocks: blk_slot1.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 2,
                        token_offset: off2,
                        token_count: 1,
                        start_pos: 20,
                        block_table_offset: bt2,
                        num_blocks: blk_slot2.len() as u32,
                    },
                ];
                let mut out_tok = [0u32; 3];
                let mut out_logits = vec![0.0f32; 3 * vocab];
                g.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &seqs,
                        block_tables: &blk_tables,
                        token_ids: &token_ids,
                        positions: &positions,
                        output_mask: &output_mask,
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    Some(&mut out_logits),
                    &mut out_tok,
                )?;

                let d0 = max_abs_diff(&out_logits[0..vocab], &ref0.mid_logits);
                let d1 = max_abs_diff(&out_logits[vocab..2 * vocab], &ref1.mid_logits);
                let d2 = max_abs_diff(&out_logits[2 * vocab..3 * vocab], &ref2.mid_logits);
                assert!(d0 < 5e-3, "kd={kd} vd={vd} GDN varlen WY seq0 diff={d0}");
                assert!(d1 < 5e-3, "kd={kd} vd={vd} GDN varlen WY seq1 diff={d1}");
                assert!(d2 < 5e-3, "kd={kd} vd={vd} GDN varlen WY seq2 diff={d2}");
                assert_eq!(out_tok[0], ref0.mid_tok, "kd={kd} vd={vd} seq0 argmax mismatch");
                assert_eq!(out_tok[1], ref1.mid_tok, "kd={kd} vd={vd} seq1 argmax mismatch");
                assert_eq!(out_tok[2], ref2.mid_tok, "kd={kd} vd={vd} seq2 argmax mismatch");
            }

            // Follow-up pure decode step across all 3 slots to verify persisted GDN states
            {
                let mut blk_tables = Vec::new();
                let bt0 = blk_tables.len() as u32;
                blk_tables.extend_from_slice(&blk_slot0);
                let bt1 = blk_tables.len() as u32;
                blk_tables.extend_from_slice(&blk_slot1);
                let bt2 = blk_tables.len() as u32;
                blk_tables.extend_from_slice(&blk_slot2);

                let seqs = [
                    VarlenSeqDesc {
                        seq_id: 0,
                        token_offset: 0,
                        token_count: 1,
                        start_pos: 64,
                        block_table_offset: bt0,
                        num_blocks: blk_slot0.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 1,
                        token_offset: 1,
                        token_count: 1,
                        start_pos: 56,
                        block_table_offset: bt1,
                        num_blocks: blk_slot1.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 2,
                        token_offset: 2,
                        token_count: 1,
                        start_pos: 21,
                        block_table_offset: bt2,
                        num_blocks: blk_slot2.len() as u32,
                    },
                ];
                let mut out_tok = [0u32; 3];
                let mut out_logits = vec![0.0f32; 3 * vocab];
                g.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &seqs,
                        block_tables: &blk_tables,
                        token_ids: &[seq0_toks[64], seq1_toks[56], seq2_toks[21]],
                        positions: &[64, 56, 21],
                        output_mask: &[true, true, true],
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    Some(&mut out_logits),
                    &mut out_tok,
                )?;
                let d0 = max_abs_diff(&out_logits[0..vocab], &ref0.end_logits);
                let d1 = max_abs_diff(&out_logits[vocab..2 * vocab], &ref1.end_logits);
                let d2 = max_abs_diff(&out_logits[2 * vocab..3 * vocab], &ref2.end_logits);
                assert!(d0 < 5e-3, "kd={kd} vd={vd} post-WY decode seq0 diff={d0}");
                assert!(d1 < 5e-3, "kd={kd} vd={vd} post-WY decode seq1 diff={d1}");
                assert!(d2 < 5e-3, "kd={kd} vd={vd} post-WY decode seq2 diff={d2}");
                assert_eq!(out_tok[0], ref0.end_tok, "kd={kd} vd={vd} post-WY seq0 argmax mismatch");
                assert_eq!(out_tok[1], ref1.end_tok, "kd={kd} vd={vd} post-WY seq1 argmax mismatch");
                assert_eq!(out_tok[2], ref2.end_tok, "kd={kd} vd={vd} post-WY seq2 argmax mismatch");
            }
        }
        Ok(())
    }

    #[test]
    fn varlen_qwen4_grouped_moe_over256_and_interleaved_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();

        // Case A: num_experts = 280 (> 256) hitting g_moe_bucket_sort device-bucket path & 16-bit tile_info
        {
            let h = 64usize;
            let hc = 2usize;
            let lr = 8usize;
            let vocab = 32usize;
            let ne = 280usize;
            let tk = 2usize;
            let mi = 32usize;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: 64,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 16,
                max_seq_len: 32,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                qwen4_hc_count: hc as u32,
                qwen4_hc_lowrank: lr as u32,
                moe_num_experts: ne as u32,
                moe_top_k: tk as u32,
                moe_inter_dim: mi as u32,
                moe_mode: METAL_MOE_SPARSE_SOFTMAX,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 2,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 1701, 0.14);
            let final_norm = vec![1.0f32; h];
            let base_layer = make_attn_layer(&cfg, 1709, 0, false, false);
            // Bias router rows for experts 256..279 upward so top-k actively selects e > 255!
            let mut router_proj = make_f32_vec(ne * h, 1721, 0.05);
            for e in 256..ne {
                for d in 0..h {
                    router_proj[e * h + d] += 0.35 * if (e + d) % 2 == 0 { 1.0 } else { -0.5 };
                }
            }
            let gu_w = build_ggml_matrix(GgmlQuantKind::Q80, ne * 2 * mi, h, 1733);
            let dn_w = build_ggml_matrix(GgmlQuantKind::Q80, ne * h, mi, 1741);

            let mut lref = base_layer.as_ref();
            lref.moe_has_dense_mlp = false;
            lref.gate = None;
            lref.up = None;
            lref.down = None;
            lref.gemma4_moe = Some(MetalGemma4MoeRef {
                router_proj_w: &router_proj,
                gate_up_w: &gu_w,
                down_w: &dn_w,
                quant_mode: METAL_QUANT_GGML,
                ggml_type: Some(GgmlQuantKind::Q80),
                down_ggml_type: Some(GgmlQuantKind::Q80),
                ..Default::default()
            });
            let layer_refs = [lref];

            let hc_h = hc * h;
            let hc_norm = vec![1.0f32; hc_h];
            let hc_down = make_f32_vec(lr * hc_h, 1751, 0.04);
            let hc_up = make_f32_vec(hc_h * lr, 1753, 0.04);
            let hc_inj = make_f32_vec(hc * hc_h, 1759, 0.04);
            let q4_layer = MetalQwen4LayerRef {
                attn_hc_norm: &hc_norm,
                attn_hc_down: &hc_down,
                attn_hc_up: &hc_up,
                attn_hc_inject: &hc_inj,
                mlp_hc_norm: &hc_norm,
                mlp_hc_down: &hc_down,
                mlp_hc_up: &hc_up,
                mlp_hc_inject: &hc_inj,
                shared_expert_gate: None,
            };

            let prompt: Vec<u32> = (0..12).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
            let g_ref = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
            g_ref.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;
            let mut ref_logits = vec![0.0f32; vocab];
            let mut ref_tok = 0u32;
            for (p, &t) in prompt.iter().enumerate() {
                ref_tok = g_ref.forward_token(t, p, (p == 11).then_some(&mut ref_logits))?;
            }

            let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
            g.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;
            assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);
            let seqs = [VarlenSeqDesc {
                seq_id: 0,
                token_offset: 0,
                token_count: 12,
                start_pos: 0,
                block_table_offset: 0,
                num_blocks: 1,
            }];
            let pos: Vec<u32> = (0..12u32).collect();
            let mut mask = vec![false; 12];
            mask[11] = true;
            let mut out_tok = [0u32; 1];
            let mut out_logits = vec![0.0f32; vocab];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &[1u32],
                    token_ids: &prompt,
                    positions: &pos,
                    output_mask: &mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_logits),
                &mut out_tok,
            )?;
            let d = max_abs_diff(&out_logits, &ref_logits);
            assert!(d < 5e-3, "MoE >256 experts (ne={ne}) varlen grouped diff={d}");
            assert_eq!(out_tok[0], ref_tok, "MoE >256 experts argmax mismatch");
        }

        // Case B: Interleaved gate/up MoE (GPT-OSS layout) hitting g_moe_gather_gu layout_flags bit 0
        {
            let h = 128usize;
            let hc = 2usize;
            let lr = 8usize;
            let vocab = 32usize;
            let ne = 8usize;
            let tk = 2usize;
            let mi = 64usize;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: 128,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 32,
                group_size: 64,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                qwen4_hc_count: hc as u32,
                qwen4_hc_lowrank: lr as u32,
                moe_num_experts: ne as u32,
                moe_top_k: tk as u32,
                moe_inter_dim: mi as u32,
                moe_mode: METAL_MOE_SPARSE_SOFTMAX,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 2,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 1801, 0.12);
            let final_norm = vec![1.0f32; h];
            let base_layer = make_attn_layer(&cfg, 1809, 0, false, false);
            let router_proj = make_f32_vec(ne * h, 1821, 0.15);
            let gu_w = build_ggml_matrix(GgmlQuantKind::Q80, ne * 2 * mi, h, 1833);
            let dn_w = build_ggml_matrix(GgmlQuantKind::Q80, ne * h, mi, 1841);

            let mut lref = base_layer.as_ref();
            lref.moe_has_dense_mlp = false;
            lref.gate = None;
            lref.up = None;
            lref.down = None;
            lref.gemma4_moe = Some(MetalGemma4MoeRef {
                router_proj_w: &router_proj,
                gate_up_w: &gu_w,
                down_w: &dn_w,
                quant_mode: METAL_QUANT_GGML,
                ggml_type: Some(GgmlQuantKind::Q80),
                down_ggml_type: Some(GgmlQuantKind::Q80),
                ..Default::default()
            });
            let layer_refs = [lref];
            let exts = [MetalLayerPhase2cExt {
                moe_interleaved_gate_up: true,
                ..Default::default()
            }];

            let hc_h = hc * h;
            let hc_norm = vec![1.0f32; hc_h];
            let hc_down = make_f32_vec(lr * hc_h, 1851, 0.04);
            let hc_up = make_f32_vec(hc_h * lr, 1853, 0.04);
            let hc_inj = make_f32_vec(hc * hc_h, 1859, 0.04);
            let q4_layer = MetalQwen4LayerRef {
                attn_hc_norm: &hc_norm,
                attn_hc_down: &hc_down,
                attn_hc_up: &hc_up,
                attn_hc_inject: &hc_inj,
                mlp_hc_norm: &hc_norm,
                mlp_hc_down: &hc_down,
                mlp_hc_up: &hc_up,
                mlp_hc_inject: &hc_inj,
                shared_expert_gate: None,
            };

            let prompt: Vec<u32> = (0..10).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
            let g_ref = MetalCausalGraph::create_with_optional_ext(
                cfg,
                &embed,
                &final_norm,
                None,
                &layer_refs,
                Some(&exts),
            )?;
            g_ref.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;
            let mut ref_logits = vec![0.0f32; vocab];
            let mut ref_tok = 0u32;
            for (p, &t) in prompt.iter().enumerate() {
                ref_tok = g_ref.forward_token(t, p, (p == 9).then_some(&mut ref_logits))?;
            }

            let g = MetalCausalGraph::create_with_optional_ext(
                cfg,
                &embed,
                &final_norm,
                None,
                &layer_refs,
                Some(&exts),
            )?;
            g.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;
            assert!(g.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);
            let seqs = [VarlenSeqDesc {
                seq_id: 0,
                token_offset: 0,
                token_count: 10,
                start_pos: 0,
                block_table_offset: 0,
                num_blocks: 1,
            }];
            let pos: Vec<u32> = (0..10u32).collect();
            let mut mask = vec![false; 10];
            mask[9] = true;
            let mut out_tok = [0u32; 1];
            let mut out_logits = vec![0.0f32; vocab];
            g.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &[1u32],
                    token_ids: &prompt,
                    positions: &pos,
                    output_mask: &mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_logits),
                &mut out_tok,
            )?;
            let d = max_abs_diff(&out_logits, &ref_logits);
            assert!(d < 5e-3, "Interleaved gate/up MoE varlen grouped diff={d}");
            assert_eq!(out_tok[0], ref_tok, "Interleaved gate/up MoE argmax mismatch");
        }
        Ok(())
    }
}
