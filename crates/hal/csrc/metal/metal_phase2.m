#define PRISM_METAL_REPACK_IMPL 1
#import "metal_runtime_paged_varlen.h"
#import "metal_runtime_varlen_special.h"

static inline int prism_model_has_q4_ple_p2(PrismMetalGraphModel* m) {
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.hasQ4Ple) return 1;
    }
    return 0;
}

static int32_t prism_forward_varlen_batch_locked(
    PrismMetalGraphModel* m,
    const PrismVarlenBatchDesc* desc,
    float* out_logits_opt,
    uint32_t* out_tokens
) {
    if (desc->reserved != 0u) return -1;
    PrismMetalModelConfig c = m.cfg;
    int ext_moe_ok = (!m.hasExtTieredMoe || (g_p_moe_ext_gate_up_ggml && g_p_moe_ext_down_reduce_ggml));
    if (!ext_moe_ok || !g_p_rope_kv_paged_varlen || !g_p_attn_paged_varlen ||
        !g_p_gdn_conv_varlen_step || !g_p_gdn_recur_varlen_step || !g_p_varlen_gather_hc_f32) {
        return -2;
    }
    uint32_t max_seqs = m.phase2MaxPagedSeqs ? m.phase2MaxPagedSeqs : PRISM_MAX_PAGED_SEQS;
    uint32_t max_toks = m.phase2MaxVarlenTokens ? m.phase2MaxVarlenTokens : PRISM_MAX_VARLEN_TOKENS;
    if (desc->num_seqs == 0u || desc->num_seqs > max_seqs ||
        desc->total_tokens == 0u || desc->total_tokens > max_toks ||
        !desc->seqs || !desc->token_ids || !desc->positions || !desc->output_mask) {
        return -1;
    }
    if (desc->num_outputs > 0u && !out_tokens) return -1;
    if (m.pagedKvEnabled && desc->total_blocks > 0u && !desc->block_tables) return -1;

    uint32_t num_seqs = desc->num_seqs;
    uint32_t total_tokens = desc->total_tokens;
    int has_gdn = 0;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.layerKind == PRISM_METAL_LAYER_LINEAR_GDN) { has_gdn = 1; break; }
    }
    int use_qwen4_hc = (c.qwen4_hc_count > 0u && m.q4FinalHcNorm != nil);
    int has_q4_ple = use_qwen4_hc && prism_model_has_q4_ple_p2(m);

    uint8_t seen_tok[PRISM_MAX_VARLEN_TOKENS];
    memset(seen_tok, 0, total_tokens);
    uint64_t seen_seq_mask = 0ull;
    uint32_t token_seq_idx[PRISM_MAX_VARLEN_TOKENS];
    uint32_t token_slots[PRISM_MAX_VARLEN_TOKENS];
    uint32_t seq_slots[PRISM_MAX_PAGED_SEQS];
    uint32_t seq_lens[PRISM_MAX_PAGED_SEQS];
    uint32_t seq_bt_offs[PRISM_MAX_PAGED_SEQS];
    uint32_t seq_num_blks[PRISM_MAX_PAGED_SEQS];
    uint32_t seq_tok_offs[PRISM_MAX_PAGED_SEQS];
    uint32_t seq_tok_cnts[PRISM_MAX_PAGED_SEQS];
    uint32_t covered = 0u;
    uint32_t max_kv_end = 0u;
    uint32_t max_seq_toks = 0u;

    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const PrismVarlenSeqDesc* sd = &desc->seqs[s];
        if (sd->struct_size < (uint32_t)sizeof(PrismVarlenSeqDesc) || sd->reserved != 0u ||
            sd->seq_id >= max_seqs || sd->token_count == 0u) {
            return -1;
        }
        uint64_t sbit = 1ull << sd->seq_id;
        if ((seen_seq_mask & sbit) != 0ull) return -1;
        seen_seq_mask |= sbit;
        if ((!m.pagedKvEnabled || has_gdn || has_q4_ple || m.hasQsa) && sd->seq_id >= m.kvSlotCount) return -1;
        if (sd->token_offset > total_tokens || sd->token_count > total_tokens - sd->token_offset) return -1;
        if (sd->start_pos >= c.max_seq_len || sd->token_count > c.max_seq_len - sd->start_pos) return -1;
        uint32_t kv_end = sd->start_pos + sd->token_count;
        if (kv_end > max_kv_end) max_kv_end = kv_end;
        if (sd->token_count > max_seq_toks) max_seq_toks = sd->token_count;

        if (m.pagedKvEnabled) {
            if (!desc->block_tables || sd->block_table_offset > desc->total_blocks ||
                sd->num_blocks > desc->total_blocks - sd->block_table_offset) {
                return -1;
            }
            uint32_t req_blks = (kv_end + m.pagedKvBlockSize - 1u) / m.pagedKvBlockSize;
            if (sd->num_blocks < req_blks) return -1;
            for (uint32_t bi = 0u; bi < sd->num_blocks; ++bi) {
                if (desc->block_tables[sd->block_table_offset + bi] >= m.pagedKvNumBlocks) return -1;
            }
        }
        for (uint32_t k = 0u; k < sd->token_count; ++k) {
            uint32_t t = sd->token_offset + k;
            if (seen_tok[t]) return -1;
            seen_tok[t] = 1u;
            token_seq_idx[t] = s;
            token_slots[t] = sd->seq_id;
            if (m.pagedKvEnabled && desc->positions[t] / m.pagedKvBlockSize >= sd->num_blocks) return -1;
        }
        covered += sd->token_count;
        seq_slots[s] = sd->seq_id;
        seq_lens[s] = kv_end;
        seq_bt_offs[s] = sd->block_table_offset;
        seq_num_blks[s] = sd->num_blocks;
        seq_tok_offs[s] = sd->token_offset;
        seq_tok_cnts[s] = sd->token_count;
    }
    if (covered != total_tokens) return -1;
    if (m.hasQsa && (max_seq_toks > 1u || !g_p_qsa_k_append_varlen || !g_p_qsa_block_mean_varlen ||
                     !g_p_qsa_select_varlen || !g_p_qsa_sparse_attn_varlen)) {
        return -2;
    }

    uint32_t out_tok_idx[PRISM_MAX_VARLEN_TOKENS];
    uint32_t out_count = 0u;
    for (uint32_t t = 0u; t < total_tokens; ++t) {
        if (desc->token_ids[t] >= c.vocab_size || desc->positions[t] >= c.max_seq_len) return -1;
        if (desc->output_mask[t] != 0u) out_tok_idx[out_count++] = t;
    }
    if (out_count != desc->num_outputs) return -1;

    uint32_t hist_offs[PRISM_MAX_VARLEN_TOKENS];
    uint32_t mask_offs[PRISM_MAX_VARLEN_TOKENS];
    uint32_t eff_masks[PRISM_MAX_VARLEN_TOKENS];
    if (desc->sample_params_opt != NULL && out_count > 0u) {
        uint32_t max_mask_words = (c.vocab_size + 31u) / 32u;
        uint32_t total_hist = 0u, total_mask = 0u;
        for (uint32_t o = 0u; o < out_count; ++o) {
            const PrismMetalSampleParams* sp = &desc->sample_params_opt[o];
            if (!isfinite(sp->temperature) || sp->temperature < 0.0f ||
                !isfinite(sp->top_p) || !isfinite(sp->min_p) ||
                !isfinite(sp->repetition_penalty) || !isfinite(sp->frequency_penalty) ||
                (sp->history_len > 0u && !sp->history_tokens) ||
                (sp->vocab_bitmask_words > 0u && !sp->vocab_bitmask)) {
                return -1;
            }
            uint32_t mw = (sp->vocab_bitmask_words < max_mask_words) ? sp->vocab_bitmask_words : max_mask_words;
            if (sp->history_len > UINT32_MAX - total_hist || mw > UINT32_MAX - total_mask) return -1;
            hist_offs[o] = total_hist; mask_offs[o] = total_mask; eff_masks[o] = mw;
            total_hist += sp->history_len; total_mask += mw;
        }
        if (!ensure_sample_buffers_locked(m, total_hist > 0u ? total_hist : 1u, total_mask > 0u ? total_mask : 1u)) return -1;
        uint32_t* h_dst = (uint32_t*)[m.bufSampleHistory contents];
        uint32_t* m_dst = (uint32_t*)[m.bufSampleMask contents];
        for (uint32_t o = 0u; o < out_count; ++o) {
            const PrismMetalSampleParams* sp = &desc->sample_params_opt[o];
            if (sp->history_len > 0u) memcpy(h_dst + hist_offs[o], sp->history_tokens, (size_t)sp->history_len * sizeof(uint32_t));
            if (eff_masks[o] > 0u) memcpy(m_dst + mask_offs[o], sp->vocab_bitmask, (size_t)eff_masks[o] * sizeof(uint32_t));
        }
    }

    if (!m.pagedKvEnabled) {
        if (!prism_metal_ensure_kv_capacity(m, max_kv_end)) return -1;
        for (uint32_t s = 0u; s < num_seqs; ++s) [m recordKvHighWater:seq_lens[s] forSlot:seq_slots[s]];
    }
    if (m.hasQsa) {
        uint32_t qsa_req = max_kv_end;
        for (uint32_t t = 0u; t < total_tokens; ++t) {
            if (desc->positions[t] + 1u > qsa_req) qsa_req = desc->positions[t] + 1u;
        }
        if (!prism_qsa_ensure_cap_locked(m, qsa_req)) return -1;
    }

    uint32_t step_offsets[PRISM_MAX_VARLEN_TOKENS];
    uint32_t step_counts[PRISM_MAX_VARLEN_TOKENS];
    uint32_t step_tok_idx[PRISM_MAX_VARLEN_TOKENS];
    uint32_t step_cursor = 0u;
    for (uint32_t step = 0u; step < max_seq_toks; ++step) {
        step_offsets[step] = step_cursor;
        uint32_t cnt = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            if (step < desc->seqs[s].token_count) {
                step_tok_idx[step_cursor++] = desc->seqs[s].token_offset + step;
                cnt++;
            }
        }
        step_counts[step] = cnt;
    }

    if (!ensure_varlen_scratch_locked(m, total_tokens, num_seqs, desc->total_blocks, out_count, step_cursor)) return -1;
    if (out_count > 0u) {
        if (desc->sample_params_opt != NULL) {
            (void)ensure_sample_batch_scratch_locked(m, out_count);
        } else {
            (void)ensure_argmax_batch_scratch_locked(m, out_count);
        }
    }
    int use_gpu_ple_tbl = (c.ple_dim > 0u && m.pleModelProjW != nil && desc->ple_tok_batch_opt == NULL && m.pleTableBuf != nil);
    int use_gemma4_ple = (c.ple_dim > 0u && m.pleModelProjW != nil && (desc->ple_tok_batch_opt != NULL || use_gpu_ple_tbl));
    int use_q4_ple = (c.ple_dim == 0u && has_q4_ple);
    int has_q4_ple_batch = (use_q4_ple && desc->ple_tok_batch_opt != NULL);
    if (desc->ple_tok_batch_opt != NULL && c.ple_dim == 0u && !has_q4_ple) return -1;
    if (use_gemma4_ple && !ensure_ple_batch_buffers_locked(m, total_tokens)) return -1;
    if (use_qwen4_hc && !prism_metal_ensure_qwen4_batch_buffers_locked(m, total_tokens)) return -1;
    if (has_q4_ple_batch) {
        uint32_t q4_ple_row_elems = prism_q4_ple_total_embed_dim(m);
        if (q4_ple_row_elems == 0u) return -1;
        if (!prism_ensure_q4_ple_batch_buffers_locked(m, total_tokens, q4_ple_row_elems)) return -1;
        float* emb_base = (float*)[m.bufQ4PleBatchEmbed contents];
        uint32_t col_off = 0u;
        size_t buf_off_elems = 0u;
        for (uint32_t l = 0u; l < c.num_layers; ++l) {
            PrismMetalLayerBuffers* lb = m.layers[l];
            if (!lb.hasQ4Ple || !lb.q4PleKeyW || !lb.q4PleValW) continue;
            uint32_t pe = lb.q4PleEmbedDim;
            float* dst_emb = emb_base + buf_off_elems;
            if (col_off == 0u && q4_ple_row_elems == pe) {
                memcpy(dst_emb, desc->ple_tok_batch_opt, (size_t)total_tokens * (size_t)pe * sizeof(float));
            } else {
                for (uint32_t t = 0u; t < total_tokens; ++t) {
                    memcpy(
                        dst_emb + (size_t)t * (size_t)pe,
                        desc->ple_tok_batch_opt + (size_t)t * (size_t)q4_ple_row_elems + (size_t)col_off,
                        (size_t)pe * sizeof(float)
                    );
                }
            }
            col_off += pe;
            buf_off_elems += ((size_t)total_tokens * (size_t)pe + 3u) & ~(size_t)3u;
        }
    }

    memcpy([m.bufVarlenPos contents], desc->positions, (size_t)total_tokens * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqIdx contents], token_seq_idx, (size_t)total_tokens * sizeof(uint32_t));
    memcpy([m.bufBatchSlots contents], token_slots, (size_t)total_tokens * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqSlots contents], seq_slots, (size_t)num_seqs * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqLens contents], seq_lens, (size_t)num_seqs * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqBtOff contents], seq_bt_offs, (size_t)num_seqs * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqNumBlks contents], seq_num_blks, (size_t)num_seqs * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqTokOff contents], seq_tok_offs, (size_t)num_seqs * sizeof(uint32_t));
    memcpy([m.bufVarlenSeqTokCnt contents], seq_tok_cnts, (size_t)num_seqs * sizeof(uint32_t));
    if (desc->total_blocks > 0u && desc->block_tables) {
        memcpy([m.bufVarlenBlockTables contents], desc->block_tables, (size_t)desc->total_blocks * sizeof(uint32_t));
    }
    if (out_count > 0u) memcpy([m.bufVarlenOutTokIdx contents], out_tok_idx, (size_t)out_count * sizeof(uint32_t));
    if (step_cursor > 0u) memcpy([m.bufVarlenStepTokIdx contents], step_tok_idx, (size_t)step_cursor * sizeof(uint32_t));

    id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (use_qwen4_hc) {
        uint32_t hc = c.qwen4_hc_count;
        encode_embed_lookup_batch(enc, m, m.bufHcStreams, desc->token_ids, total_tokens, hc, emb_scale);
    } else {
        encode_embed_lookup_batch(enc, m, m.bufX, desc->token_ids, total_tokens, 1u, emb_scale);
    }

    if (use_gemma4_ple) {
        PrismMetalQuantSpec pm_q = prism_decode_ple_quant_spec(m.pleModelProjW4);
        uint32_t total_ple = c.num_layers * c.ple_dim;
        size_t ple_row_bytes = (size_t)total_ple * sizeof(float);
        if (desc->ple_tok_batch_opt != NULL) {
            memcpy([m.bufPleTokBatch contents], desc->ple_tok_batch_opt, (size_t)total_tokens * ple_row_bytes);
        } else {
            encode_ple_table_lookup(enc, m, desc->token_ids, total_tokens, m.bufPleTokBatch);
        }
        id<MTLBuffer> pm_in = m.bufX;
        if (prism_quant_spec_uses_wht(pm_q)) { encode_copy_wht_batch(enc, m.bufX, m.bufNorm, h, total_tokens, wht); pm_in = m.bufNorm; }
        encode_gemm_quant_batch_spec_off(enc, m, pm_in, 0u, m.pleModelProjW, m.pleModelProjS, nil, m.bufPleCtxBatch, 0u, total_ple, h, c.group_size, pm_q, 0u, total_tokens);
        C_PleCombP pcp = { c.ple_dim, 1.0f / sqrtf((float)h), c.rms_norm_eps, c.num_layers };
        [enc setComputePipelineState:g_p_ple_combine];
        [enc setBuffer:m.bufPleCtxBatch offset:0 atIndex:0];
        [enc setBuffer:m.bufPleTokBatch offset:0 atIndex:1];
        [enc setBuffer:m.pleProjNorm offset:0 atIndex:2];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_layers, total_tokens, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    int hc_pre_normed = 0;
    size_t q4_ple_buf_off_elems = 0u;
    int layer_pre_normed = 0;
    id<MTLBuffer> carried_raw = m.bufNorm;
    id<MTLBuffer> carried_wht = m.bufNorm;
    uint32_t lm_wht = (out_count > 0u && m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant))
        ? adaptive_wht_block(h, wht) : 1u;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        PrismMetalLayerBuffers* lb = m.layers[l];
        if (use_qwen4_hc) {
            if (encode_varlen_qwen4_layer(&cmd, &enc, m, lb, l, total_tokens, num_seqs, max_kv_end, out_count, max_seq_toks,
                    step_offsets, step_counts, step_tok_idx, desc->positions, token_slots, seq_slots, seq_lens,
                    has_q4_ple_batch, &q4_ple_buf_off_elems, &hc_pre_normed) != 0) {
                if (enc) [enc endEncoding];
                return -1;
            }
        } else {
            id<MTLBuffer> in_raw = carried_raw;
            id<MTLBuffer> in_wht = carried_wht;
            if (!layer_pre_normed) {
                int need_raw = 0, need_wht = 0;
                layer_in_norm_flags(lb, &need_raw, &need_wht);
                prism_qsa_adjust_in_norm_flags(lb, &need_raw, &need_wht);
                in_raw = m.bufNorm; in_wht = m.bufNorm;
                prepare_norm_dual(enc, m, m.bufX, lb.inputNorm, h, c.rms_norm_eps, wht, total_tokens, need_raw, need_wht, &in_raw, &in_wht);
            }
            int mlp_pre_normed = 0;
            id<MTLBuffer> mlp_raw = m.bufNorm, mlp_wht = m.bufNorm;
            if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
                int mlp_need_raw = 0, mlp_need_wht = 0;
                layer_mlp_norm_flags(m, lb, &mlp_need_raw, &mlp_need_wht);
                encode_varlen_full_attn_layer_ex(
                    enc, m, lb, in_raw, in_wht, total_tokens, num_seqs, max_kv_end, max_seq_toks,
                    seq_slots, seq_lens, 0,
                    lb.postAttnNorm, mlp_need_raw, mlp_need_wht, &mlp_raw, &mlp_wht, &mlp_pre_normed);
            } else {
                encode_varlen_gdn_layer(enc, m, lb, in_raw, in_wht, total_tokens, num_seqs, max_seq_toks, step_offsets, step_counts, 0);
            }
            id<MTLBuffer> next_norm_w = nil;
            int next_need_raw = 0, next_need_wht = 0;
            uint32_t next_max_wht = wht;
            if (l + 1u < c.num_layers) {
                PrismMetalLayerBuffers* next_lb = m.layers[l + 1u];
                layer_in_norm_flags(next_lb, &next_need_raw, &next_need_wht);
                prism_qsa_adjust_in_norm_flags(next_lb, &next_need_raw, &next_need_wht);
                next_norm_w = next_lb.inputNorm;
            } else if (out_count > 0u && out_count == total_tokens && m.finalNorm != nil) {
                next_norm_w = m.finalNorm;
                next_need_raw = (lm_wht <= 1u) ? 1 : 0;
                next_need_wht = (lm_wht > 1u) ? 1 : 0;
                next_max_wht = lm_wht;
            }
            layer_pre_normed = 0;
            if (encode_layer_mlp_and_moe_ex(
                    &cmd, &enc, m, lb, l, total_tokens, use_gemma4_ple, m.bufPleCtxBatch, m.bufPleGateBatch, m.bufPleActBatch,
                    mlp_pre_normed, mlp_raw, mlp_wht,
                    next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                    &carried_raw, &carried_wht, &layer_pre_normed) != 0) {
                if (enc) [enc endEncoding];
                return -1;
            }
        }
    }

    if (out_count > 0u) {
        if (use_qwen4_hc) {
            if (out_count < total_tokens) {
                uint32_t hc_h = c.qwen4_hc_count * h;
                [enc setComputePipelineState:g_p_varlen_gather_hc_f32];
                [enc setBuffer:m.bufHcStreams offset:0 atIndex:0];
                [enc setBuffer:m.bufHcNormed offset:0 atIndex:1];
                [enc setBuffer:m.bufVarlenOutTokIdx offset:0 atIndex:2];
                [enc setBytes:&hc_h length:sizeof(hc_h) atIndex:3];
                [enc setBytes:&out_count length:sizeof(out_count) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(hc_h, out_count, 1)
                    threadsPerThreadgroup:MTLSizeMake(hc_h < 64u ? hc_h : 64u, out_count < 4u ? out_count : 4u, 1)];
                uint32_t tot_copy = out_count * hc_h;
                uint32_t blk1 = 1u;
                [enc setComputePipelineState:g_p_copy_wht];
                [enc setBuffer:m.bufHcNormed offset:0 atIndex:0];
                [enc setBuffer:m.bufHcStreams offset:0 atIndex:1];
                [enc setBytes:&tot_copy length:sizeof(tot_copy) atIndex:2];
                [enc setBytes:&blk1 length:sizeof(blk1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((tot_copy + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                hc_pre_normed = 0;
            }
            prism_metal_encode_q4_hc_read_batch(enc, m, m.q4FinalHcNorm, m.q4FinalHcDownF16, m.q4FinalHcUpF16, nil, nil, m.bufNorm, lm_wht, 0u, hc_pre_normed, out_count);
        } else if (out_count == total_tokens) {
            if (!layer_pre_normed) {
                C_NormParams np_f = { h, c.rms_norm_eps, lm_wht, 0u };
                [enc setComputePipelineState:g_p_rmsnorm];
                [enc setBuffer:m.bufX offset:0 atIndex:0];
                [enc setBuffer:m.finalNorm offset:0 atIndex:1];
                [enc setBuffer:m.bufNorm offset:0 atIndex:2];
                [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(out_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            C_NormParams np_g = { h, c.rms_norm_eps, lm_wht, 0u };
            [enc setComputePipelineState:g_p_rmsnorm_gather];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.finalNorm offset:0 atIndex:1];
            [enc setBuffer:m.bufVarlenOutTokIdx offset:0 atIndex:2];
            [enc setBuffer:m.bufVarlenZeroToN offset:0 atIndex:3];
            [enc setBuffer:m.bufNorm offset:0 atIndex:4];
            [enc setBytes:&np_g length:sizeof(np_g) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(out_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (m.lmHeadW) {
            uint32_t lm_gs = (m.lmHeadGroupSize > 0u) ? m.lmHeadGroupSize : c.group_size;
            encode_gemm_quant_batch_spec_off(enc, m, m.bufNorm, 0u, m.lmHeadW, m.lmHeadS, nil, m.bufVerifyLogits, 0u, c.vocab_size, h, lm_gs, m.lmHeadQuant, 0u, out_count);
        } else if (m.embedF16) {
            for (uint32_t row_off = 0u; row_off < out_count; row_off += 16u) {
                uint32_t chunk = (out_count - row_off > 16u) ? 16u : (out_count - row_off);
                NSUInteger x_off = (NSUInteger)row_off * (NSUInteger)h * sizeof(float);
                NSUInteger y_off = (NSUInteger)row_off * (NSUInteger)c.vocab_size * sizeof(float);
                if (chunk == 1u) {
                    C_GemvF16Params pf = { c.vocab_size, h };
                    [enc setComputePipelineState:g_p_gemv_f16];
                    [enc setBuffer:m.bufNorm offset:x_off atIndex:0];
                    [enc setBuffer:m.embedF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufVerifyLogits offset:y_off atIndex:2];
                    [enc setBytes:&pf length:sizeof(pf) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    C_GemvQuantParams pf = { c.vocab_size, h, 0u, 0u, 0u, 0u, chunk, 0u, 0u };
                    [enc setComputePipelineState:g_p_gemm_f16_batch];
                    [enc setBuffer:m.bufNorm offset:x_off atIndex:0];
                    [enc setBuffer:m.embedF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufVerifyLogits offset:y_off atIndex:2];
                    [enc setBytes:&pf length:sizeof(pf) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        } else {
            m.encodeError = YES;
        }

        extern int g_test_disable_2stage_argmax;
        int can_2d_sampling = (desc->sample_params_opt != NULL) &&
            g_p_sample_stage1_batch && g_p_sample_stage2_batch &&
            m.bufBatchSamplePartVals && m.bufBatchSamplePartIdx && m.bufBatchSampleParams &&
            m.batchSampleRowsCap >= out_count;
        int can_2d_argmax = (desc->sample_params_opt == NULL) &&
            g_test_disable_2stage_argmax == 0 &&
            g_p_argmax_stage1_batch && g_p_argmax_stage2_batch &&
            m.bufArgmaxScratch && m.argmaxScratchRows >= out_count;
        int inline_cap_ok = (out_logits_opt == NULL) && (can_2d_sampling || can_2d_argmax);
        float inline_softcap = (c.final_logit_softcap > 0.0f && inline_cap_ok) ? c.final_logit_softcap : 0.0f;
        if (c.final_logit_softcap > 0.0f && !inline_cap_ok) {
            uint32_t total_v = out_count * c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:0];
            [enc setBytes:&total_v length:sizeof(total_v) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(total_v < 256u ? total_v : 256u, 1, 1)];
        }

        if (desc->sample_params_opt != NULL) {
            if (!can_2d_sampling ||
                !encode_sample_logits_batch_2d(
                    enc, m, m.bufVerifyLogits, out_count, desc->sample_params_opt,
                    hist_offs, mask_offs, eff_masks, inline_softcap)) {
                for (uint32_t o = 0u; o < out_count; ++o) {
                    encode_varlen_sample_row(enc, m, m.bufVerifyLogits,
                        (NSUInteger)o * (NSUInteger)c.vocab_size * sizeof(float),
                        (NSUInteger)hist_offs[o] * sizeof(uint32_t),
                        (NSUInteger)mask_offs[o] * sizeof(uint32_t),
                        (NSUInteger)o * PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t),
                        &desc->sample_params_opt[o], eff_masks[o]);
                }
            }
        } else {
            if (!can_2d_argmax ||
                !encode_argmax_f32_batch_2d(enc, m, m.bufVerifyLogits, c.vocab_size, out_count, inline_softcap)) {
                for (uint32_t o = 0u; o < out_count; ++o) {
                    encode_argmax_f32_off(enc, m, m.bufVerifyLogits, (NSUInteger)o * (NSUInteger)c.vocab_size * sizeof(float), o, c.vocab_size);
                }
            }
        }
    }

    if (m.encodeError) { [enc endEncoding]; return -1; }
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if ([cmd status] != MTLCommandBufferStatusCompleted) return -1;

    if (out_count > 0u) {
        if (out_logits_opt != NULL) {
            memcpy(out_logits_opt, [m.bufVerifyLogits contents], (size_t)out_count * (size_t)c.vocab_size * sizeof(float));
        }
        if (desc->sample_params_opt != NULL) {
            const uint32_t* sout = (const uint32_t*)[m.bufBatchSampleOut contents];
            for (uint32_t o = 0u; o < out_count; ++o) out_tokens[o] = sout[o * PRISM_METAL_SAMPLE_OUT_WORDS];
        } else {
            memcpy(out_tokens, [m.bufArgmax contents], (size_t)out_count * sizeof(uint32_t));
        }
    }
    return 0;
}

int32_t prism_metal_graph_configure_phase2(
    PrismMetalGraphHandle handle,
    const PrismPhase2Config* cfg,
    PrismPhase2Status* out_status_opt
) {
    if (handle == 0 || !g_models || !cfg || cfg->struct_size < (uint32_t)sizeof(PrismPhase2Config) || cfg->reserved != 0u) {
        return -1;
    }
    if ((cfg->flags & ~PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF) != 0u ||
        !isfinite(cfg->repack_vram_budget_ratio) ||
        cfg->repack_vram_budget_ratio < 0.0f || cfg->repack_vram_budget_ratio > 1.0f ||
        cfg->max_varlen_tokens > PRISM_MAX_VARLEN_TOKENS || cfg->max_paged_seqs > PRISM_MAX_PAGED_SEQS) {
        return -1;
    }
    if (cfg->paged_kv_block_size != 0u &&
        (cfg->paged_kv_block_size > 256u || (cfg->paged_kv_block_size & (cfg->paged_kv_block_size - 1u)) != 0u)) {
        return -1;
    }
    if (out_status_opt != NULL && out_status_opt->struct_size != 0u &&
        out_status_opt->struct_size < (uint32_t)sizeof(PrismPhase2Status)) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);

        m.phase2MaxVarlenTokens = cfg->max_varlen_tokens ? cfg->max_varlen_tokens : PRISM_MAX_VARLEN_TOKENS;
        m.phase2MaxPagedSeqs = cfg->max_paged_seqs ? cfg->max_paged_seqs : PRISM_MAX_PAGED_SEQS;
        if (cfg->paged_kv_num_blocks > 0u) {
            uint32_t bs = cfg->paged_kv_block_size ? cfg->paged_kv_block_size
                : (m.pagedKvBlockSize ? m.pagedKvBlockSize : PRISM_KV_BLOCK_SIZE);
            int32_t prc = prism_enable_paged_kv_locked(m, bs, cfg->paged_kv_num_blocks);
            if (prc != 0) { [m unlockModel]; return prc; }
        } else if (cfg->paged_kv_block_size != 0u && (!m.pagedKvEnabled || cfg->paged_kv_block_size != m.pagedKvBlockSize)) {
            [m unlockModel];
            return -1;
        }

        m.phase2ActiveFlags = cfg->flags;
        if ((cfg->flags & PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF) != 0u) {
            prism_repack_disable_locked(m);
        } else {
            prism_repack_enable_locked(m, cfg->repack_vram_budget_ratio);
        }

        if (out_status_opt != NULL) {
            memset(out_status_opt, 0, sizeof(*out_status_opt));
            out_status_opt->struct_size = (uint32_t)sizeof(PrismPhase2Status);
            out_status_opt->active_flags = m.phase2ActiveFlags;
            out_status_opt->paged_kv_enabled = m.pagedKvEnabled ? 1u : 0u;
            out_status_opt->paged_kv_block_size = m.pagedKvEnabled ? m.pagedKvBlockSize : 0u;
            out_status_opt->paged_kv_num_blocks = m.pagedKvEnabled ? m.pagedKvNumBlocks : 0u;
            out_status_opt->weight_repack_active = m.weightRepackActive ? 1u : 0u;
            PrismMetalRepackState* rst = (PrismMetalRepackState*)m.repackState;
            out_status_opt->repacked_layer_count = (m.weightRepackActive && rst) ? rst.repackedLayerCount : 0u;
            out_status_opt->repacked_bytes = (m.weightRepackActive && rst) ? rst.repackedBytes : 0ull;
            int qsa_varlen_ok = (!m.hasQsa || (g_p_qsa_k_append_varlen && g_p_qsa_block_mean_varlen &&
                                              g_p_qsa_select_varlen && g_p_qsa_sparse_attn_varlen));
            int ext_moe_varlen_ok = (!m.hasExtTieredMoe || (g_p_moe_ext_gate_up_ggml && g_p_moe_ext_down_reduce_ggml));
            out_status_opt->varlen_batch_supported =
                (qsa_varlen_ok && ext_moe_varlen_ok && g_p_rope_kv_paged_varlen && g_p_attn_paged_varlen) ? 1u : 0u;
        }
        [m unlockModel];
        return 0;
    }
}

int32_t prism_metal_graph_enable_paged_kv(
    PrismMetalGraphHandle handle,
    uint32_t block_size,
    uint32_t num_physical_blocks
) {
    if (handle == 0 || !g_models || block_size == 0u || num_physical_blocks == 0u) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        int32_t rc = prism_enable_paged_kv_locked(m, block_size, num_physical_blocks);
        [m unlockModel];
        return rc;
    }
}

int32_t prism_metal_graph_forward_varlen_batch(
    PrismMetalGraphHandle handle,
    const PrismVarlenBatchDesc* desc,
    float* out_logits_opt,
    uint32_t* out_tokens
) {
    if (handle == 0 || !g_models || !desc || desc->struct_size < (uint32_t)sizeof(PrismVarlenBatchDesc)) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        int32_t rc = prism_forward_varlen_batch_locked(m, desc, out_logits_opt, out_tokens);
        [m unlockModel];
        return rc;
    }
}
