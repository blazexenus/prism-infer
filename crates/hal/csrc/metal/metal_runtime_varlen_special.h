#ifndef PRISM_HAL_METAL_RUNTIME_VARLEN_SPECIAL_H
#define PRISM_HAL_METAL_RUNTIME_VARLEN_SPECIAL_H

#import "metal_runtime_paged_varlen.h"

static inline void encode_varlen_gdn_layer(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> in_raw,
    id<MTLBuffer> in_wht,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_seq_toks,
    const uint32_t* step_offsets,
    const uint32_t* step_counts,
    int use_qwen4_hc
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t key_dim = c.gdn_num_k_heads * c.gdn_k_head_dim;
    uint32_t value_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
    uint32_t conv_dim = 2u * key_dim + value_dim;
    id<MTLBuffer> qkv_buf = m.bufGdnQkv;
    id<MTLBuffer> z_buf = m.bufGdnZ;
    id<MTLBuffer> a_buf = m.bufGdnA;
    id<MTLBuffer> b_buf = m.bufGdnB;
    size_t z_off = 0u, a_off = 0u, b_off = 0u;
    uint32_t row_stride = 0u;

    if (lb.gdnFused && m.bufGdnAll) {
        uint32_t all_dim = conv_dim + value_dim + 2u * c.gdn_num_v_heads;
        id<MTLBuffer> gin = prism_quant_spec_uses_wht(lb.gdnFusedQuant) ? in_wht : in_raw;
        encode_gemm_quant_batch_spec_off(enc, m, gin, 0u, lb.gdnInAllW, lb.gdnInAllS, nil, m.bufGdnAll, 0u, all_dim, h, c.group_size, lb.gdnFusedQuant, 0u, total_tokens);
        qkv_buf = m.bufGdnAll; z_buf = m.bufGdnAll; z_off = (size_t)conv_dim * sizeof(float);
        a_buf = m.bufGdnAll; a_off = (size_t)(conv_dim + value_dim) * sizeof(float);
        b_buf = m.bufGdnAll; b_off = (size_t)(conv_dim + value_dim + c.gdn_num_v_heads) * sizeof(float);
        row_stride = all_dim;
    } else {
        PrismMetalQuantSpec sqkv = lb.slotQuants.slots[SLOT_GDN_QKV];
        PrismMetalQuantSpec sz = lb.slotQuants.slots[SLOT_GDN_Z];
        PrismMetalQuantSpec sa = lb.slotQuants.slots[SLOT_GDN_A];
        PrismMetalQuantSpec sb = lb.slotQuants.slots[SLOT_GDN_B];
        encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sqkv) ? in_wht : in_raw, 0u, lb.gdnInQkvW, lb.gdnInQkvS, nil, m.bufGdnQkv, 0u, conv_dim, h, c.group_size, sqkv, 0u, total_tokens);
        encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sz) ? in_wht : in_raw, 0u, lb.gdnInZW, lb.gdnInZS, nil, m.bufGdnZ, 0u, value_dim, h, c.group_size, sz, 0u, total_tokens);
        encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sa) ? in_wht : in_raw, 0u, lb.gdnInAW, lb.gdnInAS, nil, m.bufGdnA, 0u, c.gdn_num_v_heads, h, c.group_size, sa, 0u, total_tokens);
        encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sb) ? in_wht : in_raw, 0u, lb.gdnInBW, lb.gdnInBS, nil, m.bufGdnB, 0u, c.gdn_num_v_heads, h, c.group_size, sb, 0u, total_tokens);
    }

    uint32_t conv_slot_floats = (uint32_t)(lb.convSlotBytes / sizeof(float));
    uint32_t tiled_kh = (c.attn_flags & 64u) ? 1u : 0u;
    uint64_t ssm_slot_floats = (uint64_t)(lb.ssmSlotBytes / sizeof(float));
    C_BatchGdnConvParams bcp = { conv_dim, c.gdn_conv_kernel, row_stride, conv_slot_floats };
    C_BatchGdnRecurParams brp = {
        c.gdn_num_k_heads, c.gdn_k_head_dim, c.gdn_num_v_heads, c.gdn_v_head_dim,
        key_dim, tiled_kh, row_stride, row_stride, ssm_slot_floats
    };
    uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
    if (max_seq_toks >= 2u &&
        c.gdn_conv_kernel <= 9u &&
        c.gdn_k_head_dim <= 512u &&
        g_p_gdn_conv1d_silu_varlen_seq &&
        g_p_gdn_chunk_prefill_varlen) {
        [enc setComputePipelineState:g_p_gdn_conv1d_silu_varlen_seq];
        [enc setBuffer:qkv_buf offset:0 atIndex:0];
        [enc setBuffer:lb.gdnConv1dW offset:0 atIndex:1];
        [enc setBuffer:lb.convState offset:0 atIndex:2];
        [enc setBytes:&bcp length:sizeof(bcp) atIndex:3];
        [enc setBuffer:m.bufVarlenPos offset:0 atIndex:4];
        [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:5];
        [enc setBuffer:m.bufVarlenSeqTokOff offset:0 atIndex:6];
        [enc setBuffer:m.bufVarlenSeqTokCnt offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(conv_dim, num_seqs, 1)
            threadsPerThreadgroup:MTLSizeMake(conv_dim < 256u ? conv_dim : 256u, 1, 1)];

        [enc setComputePipelineState:g_p_gdn_chunk_prefill_varlen];
        [enc setBuffer:qkv_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBuffer:b_buf offset:b_off atIndex:2];
        [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
        [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
        [enc setBuffer:lb.ssmState offset:0 atIndex:5];
        [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
        [enc setBytes:&brp length:sizeof(brp) atIndex:7];
        [enc setBuffer:m.bufVarlenPos offset:0 atIndex:8];
        [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:9];
        [enc setBuffer:m.bufVarlenSeqTokOff offset:0 atIndex:10];
        [enc setBuffer:m.bufVarlenSeqTokCnt offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, num_seqs, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        for (uint32_t step = 0u; step < max_seq_toks; ++step) {
            uint32_t n_act = step_counts[step];
            if (n_act == 0u) continue;
            NSUInteger st_off = (NSUInteger)step_offsets[step] * sizeof(uint32_t);
            [enc setComputePipelineState:g_p_gdn_conv_varlen_step];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:lb.gdnConv1dW offset:0 atIndex:1];
            [enc setBuffer:lb.convState offset:0 atIndex:2];
            [enc setBytes:&bcp length:sizeof(bcp) atIndex:3];
            [enc setBuffer:m.bufVarlenPos offset:0 atIndex:4];
            [enc setBuffer:m.bufBatchSlots offset:0 atIndex:5];
            [enc setBuffer:m.bufVarlenStepTokIdx offset:st_off atIndex:6];
            [enc dispatchThreads:MTLSizeMake(conv_dim, n_act, 1)
                threadsPerThreadgroup:MTLSizeMake(conv_dim < 256u ? conv_dim : 256u, 1, 1)];

            [enc setComputePipelineState:g_p_gdn_recur_varlen_step];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:a_buf offset:a_off atIndex:1];
            [enc setBuffer:b_buf offset:b_off atIndex:2];
            [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
            [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
            [enc setBuffer:lb.ssmState offset:0 atIndex:5];
            [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
            [enc setBytes:&brp length:sizeof(brp) atIndex:7];
            [enc setBuffer:m.bufVarlenPos offset:0 atIndex:8];
            [enc setBuffer:m.bufBatchSlots offset:0 atIndex:9];
            [enc setBuffer:m.bufVarlenStepTokIdx offset:st_off atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, n_act, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    PrismMetalQuantSpec sout = lb.slotQuants.slots[SLOT_GDN_OUT];
    int out_wht_on = prism_quant_spec_uses_wht(sout);
    uint32_t out_blk = out_wht_on ? adaptive_wht_block(value_dim, c.wht_block_size) : 1u;
    uint32_t fused_wht = (c.gdn_v_head_dim == 128u && out_blk == 128u) ? 128u : 1u;
    uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;
    C_GdnNormParams gnp = { c.gdn_num_v_heads, c.gdn_v_head_dim, c.rms_norm_eps, fused_wht, row_stride, gate_sig };
    [enc setComputePipelineState:g_p_gdn_norm];
    [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
    [enc setBuffer:z_buf offset:z_off atIndex:1];
    [enc setBuffer:lb.gdnNormW offset:0 atIndex:2];
    [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads, total_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (out_wht_on && fused_wht != 128u && out_blk > 1u) {
        uint32_t total_n = total_tokens * value_dim;
        [enc setComputePipelineState:g_p_wht];
        [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
        [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
        [enc setBytes:&out_blk length:sizeof(out_blk) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(total_n / out_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(out_blk >= 64u ? 64u : 32u, 1, 1)];
    }
    encode_gemm_quant_batch_spec_off(
        enc, m, m.bufGdnOut, 0u, lb.gdnOutW, lb.gdnOutS, nil, m.bufX, 0u,
        h, value_dim, c.group_size, sout, use_qwen4_hc ? 0u : 1u, total_tokens);
}

static inline int encode_varlen_qwen4_layer(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t l,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_kv_end,
    uint32_t num_outputs,
    uint32_t max_seq_toks,
    const uint32_t* step_offsets,
    const uint32_t* step_counts,
    const uint32_t* step_tok_idx,
    const uint32_t* positions,
    const uint32_t* token_slots,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    int has_q4_ple_batch,
    size_t* io_q4_ple_buf_off_elems,
    int* io_hc_pre_normed
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t wht = c.wht_block_size;
    size_t h_bytes = (size_t)h * sizeof(float);

    id<MTLBuffer> q4_ple_src = lb.q4PleEmbed ? lb.q4PleEmbed : m.bufQ4PleEmbed;
    if (lb.hasQ4Ple && lb.q4PleKeyW && lb.q4PleValW && (has_q4_ple_batch || q4_ple_src)) {
        uint32_t pe = lb.q4PleEmbedDim;
        PrismMetalQuantSpec pqk = { lb.q4PleKeyW4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u };
        PrismMetalQuantSpec pqv = { lb.q4PleValW4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u };
        int need_ple_wht = prism_quant_spec_uses_wht(pqk) || prism_quant_spec_uses_wht(pqv);
        id<MTLBuffer> key_buf = m.bufQ4PleKey;
        id<MTLBuffer> val_buf = m.bufQ4PleVal;
        uint32_t key_tok_stride = 0u;
        uint32_t val_tok_stride = 0u;
        if (has_q4_ple_batch && io_q4_ple_buf_off_elems && m.bufQ4PleBatchEmbed &&
            m.bufQ4PleBatchWht && m.bufQ4PleBatchKey && m.bufQ4PleBatchVal) {
            size_t layer_emb_off_elems = *io_q4_ple_buf_off_elems;
            NSUInteger layer_emb_off_bytes = (NSUInteger)(layer_emb_off_elems * sizeof(float));
            *io_q4_ple_buf_off_elems += ((size_t)total_tokens * (size_t)pe + 3u) & ~(size_t)3u;
            if (need_ple_wht) {
                prism_encode_copy_wht_batch_off(
                    enc, m.bufQ4PleBatchEmbed, layer_emb_off_bytes,
                    m.bufQ4PleBatchWht, 0u, pe, total_tokens, wht);
            }
            id<MTLBuffer> ple_key_in = prism_quant_spec_uses_wht(pqk) ? m.bufQ4PleBatchWht : m.bufQ4PleBatchEmbed;
            id<MTLBuffer> ple_val_in = prism_quant_spec_uses_wht(pqv) ? m.bufQ4PleBatchWht : m.bufQ4PleBatchEmbed;
            NSUInteger ple_key_off = prism_quant_spec_uses_wht(pqk) ? 0u : layer_emb_off_bytes;
            NSUInteger ple_val_off = prism_quant_spec_uses_wht(pqv) ? 0u : layer_emb_off_bytes;
            encode_gemm_quant_batch_spec_off(enc, m, ple_key_in, ple_key_off, lb.q4PleKeyW, lb.q4PleKeyS, nil, m.bufQ4PleBatchKey, 0u, hc * h, pe, c.group_size, pqk, 0u, total_tokens);
            encode_gemm_quant_batch_spec_off(enc, m, ple_val_in, ple_val_off, lb.q4PleValW, lb.q4PleValS, nil, m.bufQ4PleBatchVal, 0u, h, pe, c.group_size, pqv, 0u, total_tokens);
            key_buf = m.bufQ4PleBatchKey;
            val_buf = m.bufQ4PleBatchVal;
            key_tok_stride = hc * h;
            val_tok_stride = h;
        } else {
            if (need_ple_wht) encode_copy_wht_batch(enc, q4_ple_src, m.bufNorm, pe, 1u, wht);
            id<MTLBuffer> ple_key_in = prism_quant_spec_uses_wht(pqk) ? m.bufNorm : q4_ple_src;
            id<MTLBuffer> ple_val_in = prism_quant_spec_uses_wht(pqv) ? m.bufNorm : q4_ple_src;
            encode_gemm_quant_batch_spec_off(enc, m, ple_key_in, 0u, lb.q4PleKeyW, lb.q4PleKeyS, nil, m.bufQ4PleKey, 0u, hc * h, pe, c.group_size, pqk, 0u, 1u);
            encode_gemm_quant_batch_spec_off(enc, m, ple_val_in, 0u, lb.q4PleValW, lb.q4PleValS, nil, m.bufQ4PleVal, 0u, h, pe, c.group_size, pqv, 0u, 1u);
        }

        uint32_t cur_flags[PRISM_MAX_VARLEN_TOKENS];
        for (uint32_t step = 0u; step < max_seq_toks; ++step) {
            uint32_t n_act = step_counts[step];
            uint32_t off = step_offsets[step];
            for (uint32_t k = 0u; k < n_act; ++k) {
                uint32_t tok = step_tok_idx[off + k];
                uint32_t pos = positions[tok];
                uint32_t q4_slot = token_slots[tok];
                uint32_t reset_state = (pos == 0u || [lb q4PleNeedsResetForSlot:q4_slot] || pos != [lb q4PleNextPosForSlot:q4_slot]) ? 1u : 0u;
                uint32_t cur = (lb.q4PleStateLen > 0u) ? (reset_state ? 0u : ([lb q4PleConvCursorForSlot:q4_slot] % lb.q4PleStateLen)) : 0u;
                cur_flags[tok] = (cur & 0x7FFFFFFFu) | (reset_state ? 0x80000000u : 0u);
                [lb setQ4PleConvCursor:(lb.q4PleStateLen > 0u ? ((cur + 1u) % lb.q4PleStateLen) : 0u) forSlot:q4_slot];
                [lb setQ4PleNeedsReset:NO forSlot:q4_slot];
                [lb setQ4PleNextPos:(pos + 1u) forSlot:q4_slot];
            }
        }

        if (g_p_q4_ple_varlen) {
            uint32_t slot_ring_floats = (uint32_t)(lb.q4PleSlotRingBytes / sizeof(float));
            uint32_t use_step = (max_seq_toks > 1u) ? 1u : 0u;
            C_Q4PleVarlenP pvp = {
                hc, h, lb.q4PleConvKernel, lb.q4PleConvDilation, lb.q4PleStateLen,
                slot_ring_floats, c.rms_norm_eps, key_tok_stride, val_tok_stride, use_step
            };
            [enc setComputePipelineState:g_p_q4_ple_varlen];
            [enc setBuffer:key_buf offset:0 atIndex:0];
            [enc setBuffer:val_buf offset:0 atIndex:1];
            [enc setBuffer:lb.q4PleNormKey offset:0 atIndex:2];
            [enc setBuffer:lb.q4PleNormQuery offset:0 atIndex:3];
            [enc setBuffer:lb.q4PleNormConv offset:0 atIndex:4];
            [enc setBuffer:lb.q4PleConvW offset:0 atIndex:5];
            [enc setBuffer:lb.q4PleConvRing offset:0 atIndex:6];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:7];
            [enc setBytes:&pvp length:sizeof(pvp) atIndex:8];
            [enc setBuffer:m.bufBatchSlots offset:0 atIndex:9];
            [enc setBytes:cur_flags length:(NSUInteger)total_tokens * sizeof(uint32_t) atIndex:10];
            if (use_step == 0u) {
                [enc setBuffer:(m.bufVarlenStepTokIdx ?: m.dummyBias) offset:0 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(hc, total_tokens, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                for (uint32_t step = 0u; step < max_seq_toks; ++step) {
                    uint32_t n_act = step_counts[step];
                    if (n_act == 0u) continue;
                    NSUInteger st_off = (NSUInteger)step_offsets[step] * sizeof(uint32_t);
                    [enc setBuffer:m.bufVarlenStepTokIdx offset:st_off atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(hc, n_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        } else {
            for (uint32_t step = 0u; step < max_seq_toks; ++step) {
                uint32_t n_act = step_counts[step];
                uint32_t off = step_offsets[step];
                for (uint32_t k = 0u; k < n_act; ++k) {
                    uint32_t t = step_tok_idx[off + k];
                    uint32_t q4_slot = token_slots[t];
                    uint32_t packed = cur_flags[t];
                    uint32_t reset_state = (packed >> 31) & 1u;
                    uint32_t cur = packed & 0x7FFFFFFFu;
                    NSUInteger ring_off = (NSUInteger)((size_t)q4_slot * lb.q4PleSlotRingBytes);
                    NSUInteger key_off = (NSUInteger)((size_t)t * (size_t)key_tok_stride * sizeof(float));
                    NSUInteger val_off = (NSUInteger)((size_t)t * (size_t)val_tok_stride * sizeof(float));
                    C_Q4PleP pp = { hc, h, lb.q4PleConvKernel, lb.q4PleConvDilation, lb.q4PleStateLen, cur, c.rms_norm_eps, reset_state };
                    [enc setComputePipelineState:g_p_q4_ple];
                    [enc setBuffer:key_buf offset:key_off atIndex:0];
                    [enc setBuffer:val_buf offset:val_off atIndex:1];
                    [enc setBuffer:lb.q4PleNormKey offset:0 atIndex:2];
                    [enc setBuffer:lb.q4PleNormQuery offset:0 atIndex:3];
                    [enc setBuffer:lb.q4PleNormConv offset:0 atIndex:4];
                    [enc setBuffer:lb.q4PleConvW offset:0 atIndex:5];
                    [enc setBuffer:lb.q4PleConvRing offset:ring_off atIndex:6];
                    [enc setBuffer:m.bufHcStreams offset:(NSUInteger)t * (NSUInteger)hc * h_bytes atIndex:7];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
        *io_hc_pre_normed = 0;
    }

    int need_raw = 0, need_wht = 0;
    layer_in_norm_flags(lb, &need_raw, &need_wht);
    prism_qsa_adjust_in_norm_flags(lb, &need_raw, &need_wht);
    id<MTLBuffer> attn_raw = m.bufNorm;
    id<MTLBuffer> attn_wht = m.bufNorm;
    if (need_raw && need_wht && adaptive_wht_block(h, wht) > 1u && m.bufNormWht) {
        prism_metal_encode_q4_hc_read_batch(enc, m, lb.q4AttnHcNorm, lb.q4AttnHcDownF16, lb.q4AttnHcUpF16, lb.q4AttnHcInjF16, m.bufNorm, m.bufNormWht, wht, 1u, *io_hc_pre_normed, total_tokens);
        attn_wht = m.bufNormWht;
    } else {
        prism_metal_encode_q4_hc_read_batch(enc, m, lb.q4AttnHcNorm, lb.q4AttnHcDownF16, lb.q4AttnHcUpF16, lb.q4AttnHcInjF16, nil, m.bufNorm, need_wht ? wht : 1u, 0u, *io_hc_pre_normed, total_tokens);
    }

    if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
        encode_varlen_full_attn_layer_ex(
            enc, m, lb, attn_raw, attn_wht, total_tokens, num_seqs, max_kv_end, max_seq_toks,
            seq_slots, seq_lens, 1, nil, 0, 0, NULL, NULL, NULL);
    } else {
        encode_varlen_gdn_layer(enc, m, lb, attn_raw, attn_wht, total_tokens, num_seqs, max_seq_toks, step_offsets, step_counts, 1);
    }

    C_Q4HcP inj_attn_p = { hc, h, c.qwen4_hc_lowrank, c.rms_norm_eps, 0u, 1u, 0u };
    id<MTLComputePipelineState> p_inj_n = (total_tokens <= 1u) ? g_p_q4_hc_inj_norm : g_p_q4_hc_inj_norm_batch;
    [enc setComputePipelineState:p_inj_n];
    [enc setBuffer:m.bufX offset:0 atIndex:0];
    [enc setBuffer:m.dummyBias offset:0 atIndex:1];
    [enc setBuffer:m.dummyBias offset:0 atIndex:2];
    [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
    [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
    [enc setBuffer:lb.q4MlpHcNorm offset:0 atIndex:5];
    [enc setBuffer:m.bufHcNormed offset:0 atIndex:6];
    [enc setBytes:&inj_attn_p length:sizeof(inj_attn_p) atIndex:7];
    [enc dispatchThreadgroups:(total_tokens <= 1u) ? MTLSizeMake(hc, 1, 1) : MTLSizeMake(hc, total_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    int has_dense = (lb.moeHasDenseMlp != 0u);
    int has_moe = (c.moe_num_experts > 0u && (lb.moeGateUpW != nil || lb.moeExternalTiered != 0u));
    int mlp_wht = (has_dense && (prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_GATE]) || prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_UP])))
        || (has_moe && prism_quant_spec_uses_wht(lb.moeGuQuant));
    prism_metal_encode_q4_hc_read_batch(enc, m, lb.q4MlpHcNorm, lb.q4MlpHcDownF16, lb.q4MlpHcUpF16, lb.q4MlpHcInjF16, m.bufX, m.bufNorm, mlp_wht ? wht : 1u, 1u, 1, total_tokens);

    if (has_dense && !(has_moe && lb.moeExternalTiered != 0u)) {
        encode_dense_mlp_stage(enc, m, lb, m.bufX, m.bufNorm, has_moe ? m.bufMoeH1 : m.bufMoeOut, 0u, total_tokens);
    }
    if (has_moe) {
        id<MTLBuffer> moe_in = prism_quant_spec_uses_wht(lb.moeGuQuant) ? m.bufNorm : m.bufX;
        uint32_t eff_act = effective_mlp_act_kind(c);
        int has_phase2c_bias = (lb.moeRouterLinearBias != nil || lb.moeGateBias != nil || lb.moeUpBias != nil || lb.moeDownBias != nil);
        int can_grouped = (lb.moeExternalTiered == 0u) && !has_phase2c_bias && can_encode_grouped_moe(m, lb, total_tokens, has_dense, 0);
        if (lb.moeExternalTiered != 0u) {
            if (!prism_ext_moe_ensure_batch_buffers_locked(m, total_tokens)) {
                if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                *io_cmd = nil;
                return -1;
            }
            if (total_tokens == 1u) {
                encode_sparse_moe_router_dispatch(enc, m, lb, m.bufX, 0u);
            } else {
                if (!g_p_moe_router_gemm_f16 || !g_p_sparse_moe_router_batch) {
                    if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                    *io_cmd = nil;
                    return -1;
                }
                C_MoeRouterGemmP rgp = { c.moe_num_experts, h, total_tokens, 0u };
                [enc setComputePipelineState:g_p_moe_router_gemm_f16];
                [enc setBuffer:m.bufX offset:0 atIndex:0];
                [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
                [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
                [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (total_tokens + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, total_tokens);
                uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX) ? c.moe_mode : PRISM_METAL_MOE_SPARSE_SOFTMAX;
                C_SparseRouterP rp = { c.moe_num_experts, c.moe_top_k, eff_mode, lb.moeRouterBias ? 1u : 0u, (c.attn_flags & 32u) ? 1u : 0u, lb.moePerExpertScale ? 1u : 0u };
                [enc setComputePipelineState:g_p_sparse_moe_router_batch];
                [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
                [enc setBuffer:(lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:1];
                [enc setBuffer:(lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:2];
                [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
                [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            int has_la = encode_ext_moe_lookahead_router_if_enabled(enc, m, lb, m.bufX, total_tokens);
            if (exec_external_tiered_moe_with_overlap(
                    io_cmd, io_enc, m, lb, l, moe_in, m.bufMoeOut, eff_act, total_tokens,
                    has_dense, m.bufX, m.bufNorm, m.bufMoeH1, has_la) != 0) {
                return -1;
            }
            enc = *io_enc;
        } else if (can_grouped) {
            C_MoeRouterGemmP rgp = { c.moe_num_experts, h, total_tokens, 0u };
            [enc setComputePipelineState:g_p_moe_router_gemm_f16];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
            [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (total_tokens + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, total_tokens);
            uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX) ? c.moe_mode : PRISM_METAL_MOE_SPARSE_SOFTMAX;
            C_SparseRouterP rp = { c.moe_num_experts, c.moe_top_k, eff_mode, lb.moeRouterBias ? 1u : 0u, (c.attn_flags & 32u) ? 1u : 0u, lb.moePerExpertScale ? 1u : 0u };
            [enc setComputePipelineState:g_p_sparse_moe_router_batch];
            [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
            [enc setBuffer:(lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:1];
            [enc setBuffer:(lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:2];
            [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
            [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            encode_moe_experts_batched(io_cmd, io_enc, m, lb, moe_in, m.bufMoeOut, eff_act, total_tokens);
            enc = *io_enc;
        } else {
            for (uint32_t b = 0u; b < total_tokens; ++b) {
                size_t tok_off = (size_t)b * h_bytes;
                encode_sparse_moe_router_dispatch(enc, m, lb, m.bufX, tok_off);
                encode_moe_experts_token_at_off(enc, m, lb, moe_in, tok_off, m.bufMoeOut, tok_off);
            }
        }
        if (has_dense) {
            if (lb.q4SharedGateF16) {
                if (!g_p_gated_shared_add_batch) return -1;
                [enc setComputePipelineState:g_p_gated_shared_add_batch];
                [enc setBuffer:m.bufX offset:0 atIndex:0];
                [enc setBuffer:lb.q4SharedGateF16 offset:0 atIndex:1];
                [enc setBuffer:m.bufMoeH1 offset:0 atIndex:2];
                [enc setBuffer:m.bufMoeOut offset:0 atIndex:3];
                [enc setBytes:&h length:sizeof(h) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_vec_add_f32(enc, m.bufMoeOut, 0u, m.bufMoeH1, 0u, total_tokens * h);
            }
        }
    } else if (!has_dense) {
        uint32_t z_n = total_tokens * h;
        [enc setComputePipelineState:g_p_moe_zero_f32];
        [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
        [enc setBytes:&z_n length:sizeof(z_n) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(z_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(z_n < 256u ? (z_n ? z_n : 1u) : 256u, 1, 1)];
    }

    id<MTLBuffer> next_norm = nil;
    if (l + 1u < c.num_layers) {
        if (!m.layers[l + 1u].hasQ4Ple) next_norm = m.layers[l + 1u].q4AttnHcNorm;
    } else if (num_outputs > 0u && num_outputs == total_tokens) {
        next_norm = m.q4FinalHcNorm;
    }
    if (next_norm) {
        C_Q4HcP inj_mlp_p = { hc, h, c.qwen4_hc_lowrank, c.rms_norm_eps, 0u, 1u, 0u };
        [enc setComputePipelineState:p_inj_n];
        [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
        [enc setBuffer:m.dummyBias offset:0 atIndex:1];
        [enc setBuffer:m.dummyBias offset:0 atIndex:2];
        [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
        [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
        [enc setBuffer:next_norm offset:0 atIndex:5];
        [enc setBuffer:m.bufHcNormed offset:0 atIndex:6];
        [enc setBytes:&inj_mlp_p length:sizeof(inj_mlp_p) atIndex:7];
        [enc dispatchThreadgroups:(total_tokens <= 1u) ? MTLSizeMake(hc, 1, 1) : MTLSizeMake(hc, total_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        *io_hc_pre_normed = 1;
    } else {
        uint32_t with_shared = 0u;
        if (total_tokens <= 1u) {
            [enc setComputePipelineState:g_p_q4_hc_inj];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.dummyBias offset:0 atIndex:2];
            [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
            [enc setBytes:&h length:sizeof(h) atIndex:5];
            [enc setBytes:&hc length:sizeof(hc) atIndex:6];
            [enc setBytes:&with_shared length:sizeof(with_shared) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(h, 1, 1) threadsPerThreadgroup:MTLSizeMake(h < 256u ? h : 256u, 1, 1)];
        } else {
            [enc setComputePipelineState:g_p_q4_hc_inj_batch];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.dummyBias offset:0 atIndex:2];
            [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
            [enc setBytes:&h length:sizeof(h) atIndex:5];
            [enc setBytes:&hc length:sizeof(hc) atIndex:6];
            [enc setBytes:&with_shared length:sizeof(with_shared) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(h, total_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(h < 64u ? h : 64u, total_tokens < 4u ? total_tokens : 4u, 1)];
        }
        *io_hc_pre_normed = 0;
    }
    return 0;
}

#endif /* PRISM_HAL_METAL_RUNTIME_VARLEN_SPECIAL_H */
