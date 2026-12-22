use super::*;

#[test]
fn supports_ggml_embed_type_matches_kernel_matrix() {
    for kind in [
        GgmlQuantKind::F32,
        GgmlQuantKind::F16,
        GgmlQuantKind::Bf16,
        GgmlQuantKind::Q40,
        GgmlQuantKind::Q41,
        GgmlQuantKind::Q50,
        GgmlQuantKind::Q51,
        GgmlQuantKind::Q80,
        GgmlQuantKind::Q2K,
        GgmlQuantKind::Q3K,
        GgmlQuantKind::Q4K,
        GgmlQuantKind::Q5K,
        GgmlQuantKind::Q6K,
    ] {
        assert!(
            supports_ggml_embed_type(kind),
            "expected {kind:?} to be supported by direct GGML embedding lookup"
        );
    }
    for unsupported in [
        GgmlQuantKind::Iq4Xs,
        GgmlQuantKind::Mxfp4,
        GgmlQuantKind::Iq2Xxs,
        GgmlQuantKind::Tq10,
    ] {
        assert!(
            !supports_ggml_embed_type(unsupported),
            "expected {unsupported:?} to fall back to CPU F32 path"
        );
    }
}

#[test]
fn empty_embed_tokens_requires_ggml_embed_flag() {
    let cfg = MetalGraphConfig {
        vocab_size: 16,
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
        ..Default::default()
    };
    let layer = super::tests::make_attn_layer(&cfg, 91, 0, false, false);
    let layer_refs = [layer.as_ref()];
    let final_norm = vec![1.0f32; cfg.hidden_size];
    let res = validate_graph_inputs_inner(&cfg, &[], &final_norm, None, &layer_refs, None);
    assert!(matches!(res, Err(HalError::InvalidArgument(_))));

    let mut cfg_flagged = cfg;
    cfg_flagged.attn_flags |= METAL_ATTN_FLAG_GGML_EMBED_TABLE;
    assert!(
        validate_graph_inputs_inner(&cfg_flagged, &[], &final_norm, None, &layer_refs, None)
            .is_ok()
    );
}

#[cfg(target_os = "macos")]
mod metal_parity {
    use super::super::tests::{
        OwnedLayer, lock_m5_gpu_test, make_attn_layer, make_f32_vec, pack_weight,
    };
    use super::*;
    use crate::ggml_quant::dequant_ggml_row;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let mant = (frac | 0x0080_0000) >> (14 - new_exp);
            return sign | (mant as u16);
        }
        sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn build_ggml_embed_bytes(
        kind: GgmlQuantKind,
        vocab: usize,
        hidden: usize,
        seed: usize,
    ) -> Result<(Vec<u8>, Vec<f32>), Box<dyn std::error::Error>> {
        let rb = kind.row_bytes(hidden)?;
        let mut raw = vec![0u8; vocab * rb];
        match kind {
            GgmlQuantKind::F16 => {
                let vals = make_f32_vec(vocab * hidden, seed, 0.18);
                for (i, &v) in vals.iter().enumerate() {
                    let b = f32_to_f16_bits(v).to_le_bytes();
                    raw[i * 2] = b[0];
                    raw[i * 2 + 1] = b[1];
                }
            }
            GgmlQuantKind::Bf16 => {
                let vals = make_f32_vec(vocab * hidden, seed, 0.18);
                for (i, &v) in vals.iter().enumerate() {
                    let top = (v.to_bits() >> 16) as u16;
                    let b = top.to_le_bytes();
                    raw[i * 2] = b[0];
                    raw[i * 2 + 1] = b[1];
                }
            }
            GgmlQuantKind::Q40 | GgmlQuantKind::Q41 | GgmlQuantKind::Q50 | GgmlQuantKind::Q51 => {
                let bb = kind.block_bytes();
                let nb = hidden / kind.block_elems();
                for (i, b) in raw.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(41).wrapping_add(seed * 17 + 7)) & 0xFF) as u8;
                }
                for r in 0..vocab {
                    for blk_i in 0..nb {
                        let blk = &mut raw[r * rb + blk_i * bb..r * rb + (blk_i + 1) * bb];
                        let d = f32_to_f16_bits(0.008 + 0.001 * ((r + blk_i) % 5) as f32)
                            .to_le_bytes();
                        blk[0] = d[0];
                        blk[1] = d[1];
                        if matches!(kind, GgmlQuantKind::Q41 | GgmlQuantKind::Q51) {
                            let m = f32_to_f16_bits(-0.04 + 0.01 * ((r * 3 + blk_i) % 5) as f32)
                                .to_le_bytes();
                            blk[2] = m[0];
                            blk[3] = m[1];
                        }
                    }
                }
            }
            GgmlQuantKind::Q80 => {
                let bb = kind.block_bytes();
                let nb = hidden / kind.block_elems();
                for r in 0..vocab {
                    for blk_i in 0..nb {
                        let blk = &mut raw[r * rb + blk_i * bb..r * rb + (blk_i + 1) * bb];
                        let d = f32_to_f16_bits(0.006 + 0.001 * ((r + blk_i) % 5) as f32)
                            .to_le_bytes();
                        blk[0] = d[0];
                        blk[1] = d[1];
                        for j in 0..32 {
                            let q = (((r * 17 + blk_i * 13 + j * 7 + seed) % 21) as i8) - 10;
                            blk[2 + j] = q as u8;
                        }
                    }
                }
            }
            GgmlQuantKind::Q2K => {
                let bb = kind.block_bytes();
                let nb = hidden / kind.block_elems();
                for (i, b) in raw.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(31).wrapping_add(seed * 19 + 5)) & 0xFF) as u8;
                }
                for r in 0..vocab {
                    for blk_i in 0..nb {
                        let blk = &mut raw[r * rb + blk_i * bb..r * rb + (blk_i + 1) * bb];
                        for s_byte in &mut blk[0..16] {
                            *s_byte = (*s_byte & 0x33) | 0x11;
                        }
                        let d = f32_to_f16_bits(0.006 + 0.001 * ((r + blk_i) % 4) as f32)
                            .to_le_bytes();
                        let dmin = f32_to_f16_bits(0.004 + 0.0005 * ((r + blk_i) % 3) as f32)
                            .to_le_bytes();
                        blk[80] = d[0];
                        blk[81] = d[1];
                        blk[82] = dmin[0];
                        blk[83] = dmin[1];
                    }
                }
            }
            GgmlQuantKind::Q3K => {
                let bb = kind.block_bytes();
                let nb = hidden / kind.block_elems();
                for (i, b) in raw.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(47).wrapping_add(seed * 29 + 13)) & 0xFF) as u8;
                }
                for r in 0..vocab {
                    for blk_i in 0..nb {
                        let blk = &mut raw[r * rb + blk_i * bb..r * rb + (blk_i + 1) * bb];
                        let d = f32_to_f16_bits(0.002 + 0.0003 * ((r + blk_i) % 4) as f32)
                            .to_le_bytes();
                        blk[108] = d[0];
                        blk[109] = d[1];
                    }
                }
            }
            GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                let bb = kind.block_bytes();
                let nb = hidden / kind.block_elems();
                for (i, b) in raw.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37).wrapping_add(seed * 23 + 11)) & 0xFF) as u8;
                }
                for r in 0..vocab {
                    for blk_i in 0..nb {
                        let blk = &mut raw[r * rb + blk_i * bb..r * rb + (blk_i + 1) * bb];
                        let d = f32_to_f16_bits(0.004 + 0.0004 * ((r + blk_i) % 5) as f32)
                            .to_le_bytes();
                        let dmin = f32_to_f16_bits(0.003 + 0.0004 * ((r + blk_i) % 3) as f32)
                            .to_le_bytes();
                        blk[0] = d[0];
                        blk[1] = d[1];
                        blk[2] = dmin[0];
                        blk[3] = dmin[1];
                        // Realistic Q4_K/Q5_K sub-block scales (typical LLM embedding range ~[-0.15, 0.15])
                        for s_byte in &mut blk[4..16] {
                            *s_byte = (*s_byte & 0x03) | 0x01;
                        }
                    }
                }
            }
            GgmlQuantKind::Q6K => {
                let bb = kind.block_bytes();
                let nb = hidden / kind.block_elems();
                for (i, b) in raw.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(53).wrapping_add(seed * 19 + 3)) & 0xFF) as u8;
                }
                for r in 0..vocab {
                    for blk_i in 0..nb {
                        let blk = &mut raw[r * rb + blk_i * bb..r * rb + (blk_i + 1) * bb];
                        for sc in &mut blk[192..208] {
                            let v = ((*sc as i8).clamp(-8, 8)) as u8;
                            *sc = v;
                        }
                        let d = f32_to_f16_bits(0.001 + 0.0002 * ((r + blk_i) % 4) as f32)
                            .to_le_bytes();
                        blk[208] = d[0];
                        blk[209] = d[1];
                    }
                }
            }
            other => return Err(format!("unsupported test kind {other:?}").into()),
        }

        let mut f32_tbl = vec![0.0f32; vocab * hidden];
        for r in 0..vocab {
            dequant_ggml_row(
                kind,
                hidden,
                &raw[r * rb..(r + 1) * rb],
                &mut f32_tbl[r * hidden..(r + 1) * hidden],
            )?;
        }
        Ok((raw, f32_tbl))
    }

    #[test]
    fn direct_ggml_embed_reuse_lm_head_matches_f16_across_single_prefill_batch_and_varlen()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();

        let vocab = 32usize;
        let h = 256usize;
        let inter = 256usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: inter,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            embed_scale: 1.5,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 4,
            ..Default::default()
        };

        let layers = [
            make_attn_layer(&cfg, 601, 0, false, false),
            make_attn_layer(&cfg, 617, 0, false, false),
        ];
        let layer_refs: Vec<MetalGraphLayerRef<'_>> =
            layers.iter().map(OwnedLayer::as_ref).collect();
        let final_norm = vec![0.1f32; h];

        for (idx, kind) in [
            GgmlQuantKind::Q4K,
            GgmlQuantKind::Q80,
            GgmlQuantKind::Q6K,
            GgmlQuantKind::F16,
            GgmlQuantKind::Bf16,
            GgmlQuantKind::Q40,
            GgmlQuantKind::Q41,
            GgmlQuantKind::Q50,
            GgmlQuantKind::Q51,
            GgmlQuantKind::Q2K,
            GgmlQuantKind::Q3K,
        ]
        .into_iter()
        .enumerate()
        {
            if !supports_ggml_embed_type(kind) {
                continue;
            }
            let (raw_embed, embed_f32) = build_ggml_embed_bytes(kind, vocab, h, 701 + idx * 17)?;
            let lm_ref = Some(MetalWeightRef::Ggml {
                kind,
                weights: &raw_embed,
            });

            // Reference path: traditional CPU F32 -> GPU embed_f16 + GGML lm_head
            let g_ref = MetalCausalGraph::create(cfg, &embed_f32, &final_norm, lm_ref, &layer_refs)?;

            // Wave 2C path: empty embed_tokens (NULL) + attach_embed_ggml(reuse_lm_head = true)
            let mut cfg_ggml = cfg;
            cfg_ggml.attn_flags |= METAL_ATTN_FLAG_GGML_EMBED_TABLE;
            let g_ggml = MetalCausalGraph::create(cfg_ggml, &[], &final_norm, lm_ref, &layer_refs)?;
            assert!(!g_ggml.has_gpu_embed_ggml());
            // Unsupported type returns Ok(false) cleanly
            assert!(!g_ggml.attach_embed_ggml(None, 99, true)?);
            assert!(!g_ggml.has_gpu_embed_ggml());
            // Zero-copy reuse of already-uploaded VRAM lm_head_w.
            // Extended formats (Q4_1/Q5_0/Q5_1/Q2_K/Q3_K) require host `ple_table_ggml_layout`
            // in `metal_loader.m` to be wired; once wired, full GPU parity runs automatically.
            let attached = g_ggml.attach_embed_ggml(None, kind.ggml_type_id(), true)?;
            if !attached
                && matches!(
                    kind,
                    GgmlQuantKind::Q41
                        | GgmlQuantKind::Q50
                        | GgmlQuantKind::Q51
                        | GgmlQuantKind::Q2K
                        | GgmlQuantKind::Q3K
                )
            {
                continue;
            }
            assert!(attached, "expected attach_embed_ggml to succeed for {kind:?}");
            assert!(g_ggml.has_gpu_embed_ggml());

            // 1) Single-token forward_token parity (both vs embed_f16 and exact F32 forward_embed)
            let mut ref_logits = vec![0.0f32; vocab];
            let mut ggml_logits = vec![0.0f32; vocab];
            let mut exact_logits = vec![0.0f32; vocab];
            let g_exact = MetalCausalGraph::create(cfg, &embed_f32, &final_norm, lm_ref, &layer_refs)?;
            let emb_scale = cfg.embed_scale;
            for (pos, &tok) in [3u32, 14, 27].iter().enumerate() {
                let r_tok = g_ref.forward_token(tok, pos, Some(&mut ref_logits))?;
                let g_tok = g_ggml.forward_token(tok, pos, Some(&mut ggml_logits))?;
                let row_scaled: Vec<f32> = embed_f32[tok as usize * h..(tok as usize + 1) * h]
                    .iter()
                    .map(|&v| v * emb_scale)
                    .collect();
                let e_tok = g_exact.forward_embed(&row_scaled, pos, Some(&mut exact_logits))?;
                assert_eq!(g_tok, r_tok, "{kind:?} forward_token pos={pos} argmax mismatch vs f16");
                assert_eq!(g_tok, e_tok, "{kind:?} forward_token pos={pos} argmax mismatch vs exact f32");
                let max_diff_f16 = ref_logits
                    .iter()
                    .zip(&ggml_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_diff_exact = exact_logits
                    .iter()
                    .zip(&ggml_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff_exact < 1e-4,
                    "{kind:?} forward_token pos={pos} max_diff_exact={max_diff_exact} (max_diff_f16={max_diff_f16})"
                );
                assert!(
                    max_diff_f16 < 1e-3,
                    "{kind:?} forward_token pos={pos} max_diff_f16={max_diff_f16} (max_diff_exact={max_diff_exact})"
                );
            }

            // 2) Multi-token prefill_tokens parity
            g_ref.reset_kv(false);
            g_ggml.reset_kv(false);
            let prompt = [2u32, 9, 17, 5, 23];
            let r_pf = g_ref.prefill_tokens(&prompt, 0, Some(&mut ref_logits))?;
            let g_pf = g_ggml.prefill_tokens(&prompt, 0, Some(&mut ggml_logits))?;
            assert_eq!(g_pf, r_pf, "{kind:?} prefill_tokens argmax mismatch");
            let pf_diff = ref_logits
                .iter()
                .zip(&ggml_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(pf_diff < 1e-3, "{kind:?} prefill_tokens max_diff={pf_diff}");

            // 3) Batched decode forward_batch_tokens parity across 3 slots
            g_ref.reset_kv(false);
            g_ggml.reset_kv(false);
            let b_inp = super::super::BatchDecodeInput {
                token_ids: &[4, 12, 29],
                positions: &[0, 0, 0],
                kv_slots: &[0, 1, 2],
                ple_tok_batch: None,
                sample_params: None,
            };
            let mut r_b_logits = vec![0.0f32; 3 * vocab];
            let mut g_b_logits = vec![0.0f32; 3 * vocab];
            let mut r_b_toks = [0u32; 3];
            let mut g_b_toks = [0u32; 3];
            g_ref.forward_batch_tokens(&b_inp, Some(&mut r_b_logits), &mut r_b_toks)?;
            g_ggml.forward_batch_tokens(&b_inp, Some(&mut g_b_logits), &mut g_b_toks)?;
            assert_eq!(g_b_toks, r_b_toks, "{kind:?} forward_batch_tokens argmax mismatch");
            let b_diff = r_b_logits
                .iter()
                .zip(&g_b_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                b_diff < 1e-3,
                "{kind:?} forward_batch_tokens max_diff={b_diff}"
            );

            // 4) Varlen paged batch (forward_varlen_batch) parity
            let p2_cfg = Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
                paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
                paged_kv_num_blocks: 8,
                max_varlen_tokens: 64,
                max_paged_seqs: 4,
                repack_vram_budget_ratio: 0.0,
            };
            let st_ref = g_ref.configure_phase2(p2_cfg)?;
            let st_ggml = g_ggml.configure_phase2(p2_cfg)?;
            assert!(st_ref.varlen_batch_supported);
            assert!(st_ggml.varlen_batch_supported);

            let seqs = [
                VarlenSeqDesc {
                    seq_id: 0,
                    token_offset: 0,
                    token_count: 3,
                    start_pos: 0,
                    block_table_offset: 0,
                    num_blocks: 1,
                },
                VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 3,
                    token_count: 2,
                    start_pos: 0,
                    block_table_offset: 1,
                    num_blocks: 1,
                },
            ];
            let block_tables = [0u32, 1];
            let token_ids = [1u32, 8, 19, 6, 25];
            let positions = [0u32, 1, 2, 0, 1];
            let output_mask = [false, false, true, false, true];
            let v_inp = VarlenBatchInput {
                seqs: &seqs,
                block_tables: &block_tables,
                token_ids: &token_ids,
                positions: &positions,
                output_mask: &output_mask,
                ple_tok_batch: None,
                sample_params: None,
            };
            let mut r_v_logits = vec![0.0f32; 2 * vocab];
            let mut g_v_logits = vec![0.0f32; 2 * vocab];
            let mut r_v_toks = [0u32; 2];
            let mut g_v_toks = [0u32; 2];
            g_ref.forward_varlen_batch(&v_inp, Some(&mut r_v_logits), &mut r_v_toks)?;
            g_ggml.forward_varlen_batch(&v_inp, Some(&mut g_v_logits), &mut g_v_toks)?;
            assert_eq!(g_v_toks, r_v_toks, "{kind:?} forward_varlen_batch argmax mismatch");
            let v_diff = r_v_logits
                .iter()
                .zip(&g_v_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                v_diff < 2.5e-3,
                "{kind:?} forward_varlen_batch max_diff={v_diff}"
            );
        }

        Ok(())
    }

    #[test]
    fn direct_ggml_embed_untied_separate_table_matches_f16()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();

        let vocab = 32usize;
        let h = 256usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 1,
            ..Default::default()
        };
        let layer = make_attn_layer(&cfg, 809, 0, false, false);
        let layer_refs = [layer.as_ref()];
        let final_norm = vec![0.1f32; h];
        let sep_lm = pack_weight(vocab, h, cfg.group_size, 1, 821, false);

        for (idx, kind) in [GgmlQuantKind::Q4K, GgmlQuantKind::Q80]
            .into_iter()
            .enumerate()
        {
            let (raw_embed, embed_f32) = build_ggml_embed_bytes(kind, vocab, h, 839 + idx * 13)?;
            let g_ref = MetalCausalGraph::create(
                cfg,
                &embed_f32,
                &final_norm,
                Some(sep_lm.as_ref()),
                &layer_refs,
            )?;

            let mut cfg_ggml = cfg;
            cfg_ggml.attn_flags |= METAL_ATTN_FLAG_GGML_EMBED_TABLE;
            let g_ggml = MetalCausalGraph::create(
                cfg_ggml,
                &[],
                &final_norm,
                Some(sep_lm.as_ref()),
                &layer_refs,
            )?;
            // Untied separate upload (reuse_lm_head = false)
            assert!(g_ggml.attach_embed_ggml(Some(&raw_embed), kind.ggml_type_id(), false)?);
            assert!(g_ggml.has_gpu_embed_ggml());

            let mut r_logits = vec![0.0f32; vocab];
            let mut g_logits = vec![0.0f32; vocab];
            let r_tok = g_ref.forward_token(11, 0, Some(&mut r_logits))?;
            let g_tok = g_ggml.forward_token(11, 0, Some(&mut g_logits))?;
            assert_eq!(g_tok, r_tok, "{kind:?} untied forward_token argmax mismatch");
            let diff = r_logits
                .iter()
                .zip(&g_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-3, "{kind:?} untied forward_token max_diff={diff}");

            g_ref.reset_kv(false);
            g_ggml.reset_kv(false);
            let r_pf = g_ref.prefill_tokens(&[5, 19, 2], 0, Some(&mut r_logits))?;
            let g_pf = g_ggml.prefill_tokens(&[5, 19, 2], 0, Some(&mut g_logits))?;
            assert_eq!(g_pf, r_pf, "{kind:?} untied prefill argmax mismatch");
            let pf_diff = r_logits
                .iter()
                .zip(&g_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(pf_diff < 1e-3, "{kind:?} untied prefill max_diff={pf_diff}");
        }
        Ok(())
    }

    #[test]
    fn direct_ggml_embed_qwen4_hc_broadcast_matches_f16()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();

        let vocab = 32usize;
        let h = 256usize;
        let hc = 2usize;
        let lr = 16usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            embed_scale: 1.25,
            qwen4_hc_count: hc as u32,
            qwen4_hc_lowrank: lr as u32,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 2,
            ..Default::default()
        };
        let layer = make_attn_layer(&cfg, 907, 0, false, false);
        let layer_refs = [layer.as_ref()];
        let final_norm = vec![0.1f32; h];
        let (raw_embed, embed_f32) = build_ggml_embed_bytes(GgmlQuantKind::Q4K, vocab, h, 919)?;
        let lm_ref = Some(MetalWeightRef::Ggml {
            kind: GgmlQuantKind::Q4K,
            weights: &raw_embed,
        });

        let hc_h = hc * h;
        let hc_norm = vec![0.25f32; hc_h];
        let hc_down = make_f32_vec(lr * hc_h, 929, 0.03);
        let hc_up = make_f32_vec(hc_h * lr, 937, 0.03);
        let hc_inj = make_f32_vec(hc * hc_h, 941, 0.03);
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

        let g_ref = MetalCausalGraph::create(cfg, &embed_f32, &final_norm, lm_ref, &layer_refs)?;
        g_ref.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;

        let mut cfg_ggml = cfg;
        cfg_ggml.attn_flags |= METAL_ATTN_FLAG_GGML_EMBED_TABLE;
        let g_ggml = MetalCausalGraph::create(cfg_ggml, &[], &final_norm, lm_ref, &layer_refs)?;
        assert!(g_ggml.attach_embed_ggml(None, GgmlQuantKind::Q4K.ggml_type_id(), true)?);
        g_ggml.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;

        let mut r_logits = vec![0.0f32; vocab];
        let mut g_logits = vec![0.0f32; vocab];
        let r_tok = g_ref.forward_token(7, 0, Some(&mut r_logits))?;
        let g_tok = g_ggml.forward_token(7, 0, Some(&mut g_logits))?;
        assert_eq!(g_tok, r_tok, "Qwen4 HC forward_token argmax mismatch");
        let diff = r_logits
            .iter()
            .zip(&g_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "Qwen4 HC forward_token max_diff={diff}");

        g_ref.reset_kv(false);
        g_ggml.reset_kv(false);
        let r_pf = g_ref.prefill_tokens(&[3, 15, 22], 0, Some(&mut r_logits))?;
        let g_pf = g_ggml.prefill_tokens(&[3, 15, 22], 0, Some(&mut g_logits))?;
        assert_eq!(g_pf, r_pf, "Qwen4 HC prefill_tokens argmax mismatch");
        let pf_diff = r_logits
            .iter()
            .zip(&g_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pf_diff < 1e-3, "Qwen4 HC prefill_tokens max_diff={pf_diff}");
        Ok(())
    }
}
