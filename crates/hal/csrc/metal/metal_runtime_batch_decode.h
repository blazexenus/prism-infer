#ifndef PRISM_HAL_METAL_RUNTIME_BATCH_DECODE_H
#define PRISM_HAL_METAL_RUNTIME_BATCH_DECODE_H

#import "metal_common.h"
#import "metal_runtime_ext.h"
#import "metal_runtime_moe.h"
#import "metal_runtime_sampling.h"

static inline void encode_rope_kv_multi_slot(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    PrismMetalLayerBuffers* kv_lb,
    id<MTLBuffer> q_buf_used,
    id<MTLBuffer> k_buf_used,
    NSUInteger k_off_used,
    id<MTLBuffer> v_buf_used,
    NSUInteger v_off_used,
    uint32_t q_stride,
    uint32_t kv_stride,
    uint32_t batch_size
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t l_kv_heads = kv_lb.numKvHeads;
    uint32_t l_head_dim = lb.headDim;
    uint32_t is_kv_shared = (lb.kvSourceLayer >= 0) ? 1u : 0u;
    uint32_t qk_flags = (lb.qNorm ? 1u : 0u) | (lb.kNorm ? 2u : 0u)
        | ((c.attn_flags & 1u) ? 4u : 0u)
        | ((c.attn_flags & 4u) ? 8u : 0u)
        | ((c.attn_flags & 16u) ? 16u : 0u)
        | ((lb.partialRotaryDim == PRISM_METAL_PARTIAL_ROTARY_NOPE) ? 32u : 0u);
    id<MTLBuffer> inv_freq_buf = (lb.slidingWindow > 0u) ? m.ropeInvFreqLocal : m.ropeInvFreqGlobal;
    uint32_t use_inv = (inv_freq_buf != nil && c.rope_inv_freq_len > 0u) ? 1u : 0u;
    uint32_t inv_len = use_inv ? c.rope_inv_freq_len : 0u;
    float attn_factor = (lb.slidingWindow == 0u && c.rope_attn_factor > 0.0f) ? c.rope_attn_factor : 1.0f;

    uint32_t q_dim = c.num_q_heads * l_head_dim;
    uint32_t kv_dim = l_kv_heads * l_head_dim;
    if (lb.qNorm && lb.qNormLen == q_dim && q_dim != l_head_dim) {
        C_NormParams qnp = { q_dim, c.rms_norm_eps, 1u, q_stride };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:lb.qNorm offset:0 atIndex:1];
        [enc setBuffer:q_buf_used offset:0 atIndex:2];
        [enc setBytes:&qnp length:sizeof(qnp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qk_flags &= ~1u;
    }
    if (!is_kv_shared && lb.kNorm && lb.kNormLen == kv_dim && kv_dim != l_head_dim) {
        C_NormParams knp = { kv_dim, c.rms_norm_eps, 1u, kv_stride };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:k_buf_used offset:k_off_used atIndex:0];
        [enc setBuffer:lb.kNorm offset:0 atIndex:1];
        [enc setBuffer:k_buf_used offset:k_off_used atIndex:2];
        [enc setBytes:&knp length:sizeof(knp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qk_flags &= ~2u;
    }

    C_BatchRopeKvParams rp = {
        c.num_q_heads, l_kv_heads, l_head_dim, lb.partialRotaryDim,
        lb.ropeTheta, c.rms_norm_eps, qk_flags, q_stride, kv_stride,
        kv_lb.kvCap, lb.slidingWindow, use_inv, inv_len, attn_factor,
        m.kvDtype, is_kv_shared
    };
    [enc setComputePipelineState:g_p_rope_kv_multi_slot];
    [enc setBuffer:q_buf_used offset:0 atIndex:0];
    [enc setBuffer:k_buf_used offset:k_off_used atIndex:1];
    [enc setBuffer:v_buf_used offset:v_off_used atIndex:2];
    [enc setBuffer:(lb.qNorm ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:(lb.kNorm ?: m.dummyBias) offset:0 atIndex:4];
    [enc setBuffer:kv_lb.kCache offset:0 atIndex:5];
    [enc setBuffer:kv_lb.vCache offset:0 atIndex:6];
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    [enc setBuffer:m.bufBatchPos offset:0 atIndex:8];
    [enc setBuffer:m.bufBatchSlots offset:0 atIndex:9];
    [enc setBuffer:kv_lb.kScale offset:0 atIndex:10];
    [enc setBuffer:kv_lb.vScale offset:0 atIndex:11];
    [enc setBuffer:(inv_freq_buf ?: m.dummyBias) offset:0 atIndex:12];
    uint32_t rope_heads = is_kv_shared ? c.num_q_heads : (c.num_q_heads + l_kv_heads);
    [enc dispatchThreadgroups:MTLSizeMake(rope_heads, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline void encode_sample_logits_batch_row(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> logits_buf,
    NSUInteger logits_off,
    NSUInteger hist_off_bytes,
    NSUInteger mask_off_bytes,
    NSUInteger out_off_bytes,
    const PrismMetalSampleParams* params,
    uint32_t eff_mask_words
) {
    C_SampleParams sp = {
        params->rng_seed,
        m.cfg.vocab_size,
        params->temperature,
        params->top_p,
        params->min_p,
        params->top_k,
        params->repetition_penalty,
        params->frequency_penalty,
        params->history_len,
        eff_mask_words,
        0u
    };
    id<MTLBuffer> hist_buf = (params->history_len > 0u && m.bufSampleHistory) ? m.bufSampleHistory : m.dummyBias;
    id<MTLBuffer> mask_buf = (eff_mask_words > 0u && m.bufSampleMask) ? m.bufSampleMask : m.dummyBias;
    NSUInteger eff_hist_off = (params->history_len > 0u && m.bufSampleHistory) ? hist_off_bytes : 0u;
    NSUInteger eff_mask_off = (eff_mask_words > 0u && m.bufSampleMask) ? mask_off_bytes : 0u;

    [enc setComputePipelineState:g_p_sample_stage1];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:hist_buf offset:eff_hist_off atIndex:1];
    [enc setBuffer:mask_buf offset:eff_mask_off atIndex:2];
    [enc setBuffer:m.bufSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufSamplePartIdx offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(PRISM_METAL_SAMPLE_NUM_TGS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:g_p_sample_stage2];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:hist_buf offset:eff_hist_off atIndex:1];
    [enc setBuffer:mask_buf offset:eff_mask_off atIndex:2];
    [enc setBuffer:m.bufSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufSamplePartIdx offset:0 atIndex:4];
    [enc setBuffer:m.bufBatchSampleOut offset:out_off_bytes atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];
}

int32_t prism_metal_graph_forward_batch_tokens(
    PrismMetalGraphHandle handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint32_t* kv_slots,
    uint32_t num_tokens,
    const float* ple_tok_batch_opt,
    const PrismMetalSampleParams* sample_params_opt,
    float* out_logits_opt,
    uint32_t* out_tokens
) {
    if (handle == 0 || !g_models || !token_ids || !positions || !kv_slots || !out_tokens ||
        num_tokens == 0u || num_tokens > PRISM_MAX_KV_SLOTS) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;

        PrismMetalModelConfig c = m.cfg;
        if (c.qwen4_hc_count > 0u || m.hasQsa || m.hasExtTieredMoe) {
            [m unlockModel];
            return -2;
        }
        if (!g_p_rope_kv_multi_slot || !g_p_attn_decode_multi_slot ||
            !g_p_gdn_conv_multi_slot || !g_p_gdn_recur_multi_slot) {
            [m unlockModel];
            return -2;
        }

        uint32_t seen_slots = 0u;
        uint32_t max_pos = 0u;
        for (uint32_t b = 0u; b < num_tokens; ++b) {
            uint32_t slot = kv_slots[b];
            uint32_t pos = positions[b];
            if (slot >= m.kvSlotCount || pos >= c.max_seq_len || token_ids[b] >= c.vocab_size) {
                [m unlockModel];
                return -1;
            }
            uint32_t bit = 1u << slot;
            if ((seen_slots & bit) != 0u) {
                [m unlockModel];
                return -1;
            }
            seen_slots |= bit;
            if (pos > max_pos) max_pos = pos;
        }

        uint32_t hist_offs[PRISM_MAX_KV_SLOTS];
        uint32_t mask_offs[PRISM_MAX_KV_SLOTS];
        uint32_t eff_masks[PRISM_MAX_KV_SLOTS];
        if (sample_params_opt != NULL) {
            uint32_t max_mask_words = (c.vocab_size + 31u) / 32u;
            uint32_t total_hist = 0u;
            uint32_t total_mask = 0u;
            for (uint32_t b = 0u; b < num_tokens; ++b) {
                const PrismMetalSampleParams* sp = &sample_params_opt[b];
                if (!isfinite(sp->temperature) || sp->temperature < 0.0f ||
                    !isfinite(sp->top_p) || !isfinite(sp->min_p) ||
                    !isfinite(sp->repetition_penalty) || !isfinite(sp->frequency_penalty) ||
                    (sp->history_len > 0u && !sp->history_tokens) ||
                    (sp->vocab_bitmask_words > 0u && !sp->vocab_bitmask)) {
                    [m unlockModel];
                    return -1;
                }
                uint32_t mw = (sp->vocab_bitmask_words < max_mask_words) ? sp->vocab_bitmask_words : max_mask_words;
                if (sp->history_len > UINT32_MAX - total_hist || mw > UINT32_MAX - total_mask) {
                    [m unlockModel];
                    return -1;
                }
                hist_offs[b] = total_hist;
                mask_offs[b] = total_mask;
                eff_masks[b] = mw;
                total_hist += sp->history_len;
                total_mask += mw;
            }
            if (!ensure_sample_buffers_locked(m, total_hist > 0u ? total_hist : 1u, total_mask > 0u ? total_mask : 1u)) {
                [m unlockModel];
                return -1;
            }
            uint32_t* h_dst = (uint32_t*)[m.bufSampleHistory contents];
            uint32_t* m_dst = (uint32_t*)[m.bufSampleMask contents];
            for (uint32_t b = 0u; b < num_tokens; ++b) {
                const PrismMetalSampleParams* sp = &sample_params_opt[b];
                if (sp->history_len > 0u) {
                    memcpy(h_dst + hist_offs[b], sp->history_tokens, (size_t)sp->history_len * sizeof(uint32_t));
                }
                if (eff_masks[b] > 0u) {
                    memcpy(m_dst + mask_offs[b], sp->vocab_bitmask, (size_t)eff_masks[b] * sizeof(uint32_t));
                }
            }
        }

        if (!prism_metal_ensure_kv_capacity(m, max_pos + 1u)) {
            [m unlockModel];
            return -1;
        }
        for (uint32_t b = 0u; b < num_tokens; ++b) {
            [m recordKvHighWater:(positions[b] + 1u) forSlot:kv_slots[b]];
        }

        if (!m.bufBatchPos) {
            m.bufBatchPos = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        if (!m.bufBatchSlots) {
            m.bufBatchSlots = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        if (!m.bufBatchSampleOut) {
            m.bufBatchSampleOut = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        if (!m.bufBatchPos || !m.bufBatchSlots || !m.bufBatchSampleOut) {
            [m unlockModel];
            return -1;
        }
        memcpy([m.bufBatchPos contents], positions, (size_t)num_tokens * sizeof(uint32_t));
        memcpy([m.bufBatchSlots contents], kv_slots, (size_t)num_tokens * sizeof(uint32_t));

        size_t need_logits = (size_t)num_tokens * (size_t)c.vocab_size;
        if (!m.bufVerifyLogits || m.verifyLogitsCap < need_logits) {
            m.bufVerifyLogits = [g_dev newBufferWithLength:need_logits * sizeof(float) options:MTLResourceStorageModeShared];
            if (!m.bufVerifyLogits) {
                [m unlockModel];
                return -1;
            }
            m.verifyLogitsCap = need_logits;
        }

        int use_gpu_ple_tbl = (c.ple_dim > 0u && m.pleModelProjW != nil && ple_tok_batch_opt == NULL && m.pleTableBuf != nil);
        int use_ple = (c.ple_dim > 0u && m.pleModelProjW != nil && (ple_tok_batch_opt != NULL || use_gpu_ple_tbl));
        if (use_ple && !ensure_ple_batch_buffers_locked(m, num_tokens)) {
            [m unlockModel];
            return -1;
        }

        if (sample_params_opt != NULL) {
            (void)ensure_sample_batch_scratch_locked(m, num_tokens);
        } else {
            (void)ensure_argmax_batch_scratch_locked(m, num_tokens);
        }

        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t h = c.hidden_size;
        uint32_t wht = c.wht_block_size;

        float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;
        encode_embed_lookup_batch(enc, m, m.bufX, token_ids, num_tokens, 1u, emb_scale);

        if (use_ple) {
            PrismMetalQuantSpec pm_q = prism_decode_ple_quant_spec(m.pleModelProjW4);
            uint32_t total_ple = c.num_layers * c.ple_dim;
            size_t ple_row_bytes = (size_t)total_ple * sizeof(float);
            if (ple_tok_batch_opt != NULL) {
                memcpy([m.bufPleTokBatch contents], ple_tok_batch_opt, (size_t)num_tokens * ple_row_bytes);
            } else {
                encode_ple_table_lookup(enc, m, token_ids, num_tokens, m.bufPleTokBatch);
            }
            id<MTLBuffer> pm_in = m.bufX;
            if (prism_quant_spec_uses_wht(pm_q)) {
                encode_copy_wht_batch(enc, m.bufX, m.bufNorm, h, num_tokens, wht);
                pm_in = m.bufNorm;
            }
            encode_gemm_quant_batch_spec_off(
                enc, m, pm_in, 0u, m.pleModelProjW, m.pleModelProjS, nil, m.bufPleCtxBatch, 0u,
                total_ple, h, c.group_size, pm_q, 0u, num_tokens);
            C_PleCombP pcp = { c.ple_dim, 1.0f / sqrtf((float)h), c.rms_norm_eps, c.num_layers };
            [enc setComputePipelineState:g_p_ple_combine];
            [enc setBuffer:m.bufPleCtxBatch offset:0 atIndex:0];
            [enc setBuffer:m.bufPleTokBatch offset:0 atIndex:1];
            [enc setBuffer:m.pleProjNorm offset:0 atIndex:2];
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_layers, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        int layer_pre_normed = 0;
        id<MTLBuffer> carried_raw = m.bufNorm;
        id<MTLBuffer> carried_wht = m.bufNorm;
        uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant))
            ? adaptive_wht_block(h, wht)
            : 1u;
        for (uint32_t l = 0u; l < c.num_layers; ++l) {
            PrismMetalLayerBuffers* lb = m.layers[l];
            id<MTLBuffer> in_raw = carried_raw;
            id<MTLBuffer> in_wht = carried_wht;
            if (!layer_pre_normed) {
                int need_raw = 0, need_wht = 0;
                layer_in_norm_flags(lb, &need_raw, &need_wht);
                in_raw = m.bufNorm;
                in_wht = m.bufNorm;
                prepare_norm_dual(enc, m, m.bufX, lb.inputNorm, h, c.rms_norm_eps, wht, num_tokens, need_raw, need_wht, &in_raw, &in_wht);
            }
            int mlp_pre_normed = 0;
            id<MTLBuffer> mlp_raw = m.bufNorm;
            id<MTLBuffer> mlp_wht = m.bufNorm;

            if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
                uint32_t l_kv_heads = lb.numKvHeads;
                uint32_t l_head_dim = lb.headDim;
                uint32_t q_dim = c.num_q_heads * l_head_dim;
                uint32_t kv_dim = l_kv_heads * l_head_dim;
                uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
                id<MTLBuffer> q_dst = c.attn_output_gate ? m.bufQRaw : m.bufQ;
                id<MTLBuffer> q_buf_used = m.bufQ;
                id<MTLBuffer> k_buf_used = m.bufK;
                id<MTLBuffer> v_buf_used = m.bufV;
                size_t k_off_used = 0u, v_off_used = 0u;
                uint32_t q_stride = 0u, kv_stride = 0u;
                int is_kv_shared = (lb.kvSourceLayer >= 0);

                if (!is_kv_shared && lb.qkvFused && m.bufQkvAll) {
                    uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                    id<MTLBuffer> qkv_in = prism_quant_spec_uses_wht(lb.qkvFusedQuant) ? in_wht : in_raw;
                    encode_gemm_quant_batch_spec_off(
                        enc, m, qkv_in, 0u, lb.qkvW, lb.qkvS, lb.qkvB, m.bufQkvAll, 0u,
                        total_qkv, h, c.group_size, lb.qkvFusedQuant, 0u, num_tokens);
                    if (c.attn_output_gate) {
                        C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, total_qkv };
                        [enc setComputePipelineState:g_p_split_q_gate];
                        [enc setBuffer:m.bufQkvAll offset:0 atIndex:0];
                        [enc setBuffer:m.bufQ offset:0 atIndex:1];
                        [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(q_dim, num_tokens, 1)
                            threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, num_tokens < 4u ? num_tokens : 4u, 1)];
                    } else {
                        q_buf_used = m.bufQkvAll;
                        q_stride = total_qkv;
                    }
                    k_buf_used = m.bufQkvAll;
                    k_off_used = (size_t)q_out_dim * sizeof(float);
                    v_buf_used = m.bufQkvAll;
                    v_off_used = (size_t)(q_out_dim + kv_dim) * sizeof(float);
                    kv_stride = total_qkv;
                } else {
                    PrismMetalQuantSpec sq = lb.slotQuants.slots[SLOT_Q];
                    encode_gemm_quant_batch_spec_off(
                        enc, m, prism_quant_spec_uses_wht(sq) ? in_wht : in_raw, 0u,
                        lb.qW, lb.qS, lb.qB, q_dst, 0u, q_out_dim, h, c.group_size, sq, 0u, num_tokens);
                    if (c.attn_output_gate) {
                        C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, 0u };
                        [enc setComputePipelineState:g_p_split_q_gate];
                        [enc setBuffer:m.bufQRaw offset:0 atIndex:0];
                        [enc setBuffer:m.bufQ offset:0 atIndex:1];
                        [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(q_dim, num_tokens, 1)
                            threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, num_tokens < 4u ? num_tokens : 4u, 1)];
                    }
                    if (!is_kv_shared) {
                        PrismMetalQuantSpec sk = lb.slotQuants.slots[SLOT_K];
                        PrismMetalQuantSpec sv = lb.slotQuants.slots[SLOT_V];
                        encode_gemm_quant_batch_spec_off(
                            enc, m, prism_quant_spec_uses_wht(sk) ? in_wht : in_raw, 0u,
                            lb.kW, lb.kS, lb.kB, m.bufK, 0u, kv_dim, h, c.group_size, sk, 0u, num_tokens);
                        encode_gemm_quant_batch_spec_off(
                            enc, m, prism_quant_spec_uses_wht(sv) ? in_wht : in_raw, 0u,
                            lb.vW, lb.vS, lb.vB, m.bufV, 0u, kv_dim, h, c.group_size, sv, 0u, num_tokens);
                    }
                }

                PrismMetalLayerBuffers* kv_lb = is_kv_shared ? m.layers[(uint32_t)lb.kvSourceLayer] : lb;
                encode_rope_kv_multi_slot(
                    enc, m, lb, kv_lb, q_buf_used, k_buf_used, k_off_used, v_buf_used, v_off_used,
                    q_stride, kv_stride, num_tokens);

                float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
                uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;
                C_BatchAttnParams ap = {
                    c.num_q_heads, kv_lb.numKvHeads, l_head_dim, lb.slidingWindow,
                    attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap, m.kvDtype, has_sinks
                };
                [enc setComputePipelineState:g_p_attn_decode_multi_slot];
                [enc setBuffer:q_buf_used offset:0 atIndex:0];
                [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
                [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
                [enc setBuffer:m.bufAttn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBuffer:kv_lb.kScale offset:0 atIndex:5];
                [enc setBuffer:kv_lb.vScale offset:0 atIndex:6];
                [enc setBuffer:m.bufBatchPos offset:0 atIndex:7];
                [enc setBuffer:m.bufBatchSlots offset:0 atIndex:8];
                [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, num_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                PrismMetalQuantSpec so = lb.slotQuants.slots[SLOT_O];
                int o_wht_on = prism_quant_spec_uses_wht(so);
                uint32_t o_blk = o_wht_on ? adaptive_wht_block(q_dim, wht) : 1u;
                if (c.attn_output_gate) {
                    uint32_t total_q = num_tokens * q_dim;
                    uint32_t fused_wht = (o_blk == 128u && (total_q & 127u) == 0u) ? 128u : 1u;
                    [enc setComputePipelineState:g_p_mul_sigmoid];
                    [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                    [enc setBuffer:m.bufAttnGate offset:0 atIndex:1];
                    [enc setBytes:&total_q length:sizeof(total_q) atIndex:2];
                    [enc setBytes:&fused_wht length:sizeof(fused_wht) atIndex:3];
                    if (fused_wht == 128u) {
                        [enc dispatchThreadgroups:MTLSizeMake(total_q / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        uint32_t tg = 128u;
                        [enc dispatchThreadgroups:MTLSizeMake((total_q + tg - 1u) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    }
                    if (o_wht_on && fused_wht != 128u && o_blk > 1u) {
                        uint32_t n_blks = total_q / o_blk;
                        uint32_t tg = o_blk >= 64u ? 64u : 32u;
                        [enc setComputePipelineState:g_p_wht];
                        [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                        [enc setBytes:&total_q length:sizeof(total_q) atIndex:1];
                        [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    }
                } else if (o_wht_on && o_blk > 1u) {
                    uint32_t total_n = num_tokens * q_dim;
                    uint32_t n_blks = total_n / o_blk;
                    uint32_t tg = o_blk >= 64u ? 64u : 32u;
                    [enc setComputePipelineState:g_p_wht];
                    [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                    [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
                    [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }

                if (lb.attnPostNorm) {
                    encode_gemm_quant_batch_spec_off(
                        enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufNorm, 0u,
                        h, q_dim, c.group_size, so, 0u, num_tokens);
                    int mlp_need_raw = 0, mlp_need_wht = 0;
                    layer_mlp_norm_flags(m, lb, &mlp_need_raw, &mlp_need_wht);
                    if (lb.postAttnNorm &&
                        encode_rmsnorm_add_and_next_norm_dual(
                            enc, m, m.bufNorm, lb.attnPostNorm, m.bufX, lb.postAttnNorm,
                            h, c.rms_norm_eps, 1.0f, 1u, wht, num_tokens,
                            mlp_need_raw, mlp_need_wht, &mlp_raw, &mlp_wht)) {
                        mlp_pre_normed = 1;
                    } else {
                        C_NormAddParams nap = { h, c.rms_norm_eps, 1.0f, 1u };
                        [enc setComputePipelineState:g_p_rmsnorm_add];
                        [enc setBuffer:m.bufNorm offset:0 atIndex:0];
                        [enc setBuffer:lb.attnPostNorm offset:0 atIndex:1];
                        [enc setBuffer:m.bufX offset:0 atIndex:2];
                        [enc setBytes:&nap length:sizeof(nap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    encode_gemm_quant_batch_spec_off(
                        enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufX, 0u,
                        h, q_dim, c.group_size, so, 1u, num_tokens);
                }
            } else {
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
                    encode_gemm_quant_batch_spec_off(
                        enc, m, gin, 0u, lb.gdnInAllW, lb.gdnInAllS, nil, m.bufGdnAll, 0u,
                        all_dim, h, c.group_size, lb.gdnFusedQuant, 0u, num_tokens);
                    qkv_buf = m.bufGdnAll;
                    z_buf = m.bufGdnAll;
                    z_off = (size_t)conv_dim * sizeof(float);
                    a_buf = m.bufGdnAll;
                    a_off = (size_t)(conv_dim + value_dim) * sizeof(float);
                    b_buf = m.bufGdnAll;
                    b_off = (size_t)(conv_dim + value_dim + c.gdn_num_v_heads) * sizeof(float);
                    row_stride = all_dim;
                } else {
                    PrismMetalQuantSpec sqkv = lb.slotQuants.slots[SLOT_GDN_QKV];
                    PrismMetalQuantSpec sz = lb.slotQuants.slots[SLOT_GDN_Z];
                    PrismMetalQuantSpec sa = lb.slotQuants.slots[SLOT_GDN_A];
                    PrismMetalQuantSpec sb = lb.slotQuants.slots[SLOT_GDN_B];
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sqkv) ? in_wht : in_raw, 0u, lb.gdnInQkvW, lb.gdnInQkvS, nil, m.bufGdnQkv, 0u, conv_dim, h, c.group_size, sqkv, 0u, num_tokens);
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sz) ? in_wht : in_raw, 0u, lb.gdnInZW, lb.gdnInZS, nil, m.bufGdnZ, 0u, value_dim, h, c.group_size, sz, 0u, num_tokens);
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sa) ? in_wht : in_raw, 0u, lb.gdnInAW, lb.gdnInAS, nil, m.bufGdnA, 0u, c.gdn_num_v_heads, h, c.group_size, sa, 0u, num_tokens);
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sb) ? in_wht : in_raw, 0u, lb.gdnInBW, lb.gdnInBS, nil, m.bufGdnB, 0u, c.gdn_num_v_heads, h, c.group_size, sb, 0u, num_tokens);
                }

                uint32_t conv_slot_floats = (uint32_t)(lb.convSlotBytes / sizeof(float));
                C_BatchGdnConvParams bcp = { conv_dim, c.gdn_conv_kernel, row_stride, conv_slot_floats };
                [enc setComputePipelineState:g_p_gdn_conv_multi_slot];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:lb.gdnConv1dW offset:0 atIndex:1];
                [enc setBuffer:lb.convState offset:0 atIndex:2];
                [enc setBytes:&bcp length:sizeof(bcp) atIndex:3];
                [enc setBuffer:m.bufBatchPos offset:0 atIndex:4];
                [enc setBuffer:m.bufBatchSlots offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(conv_dim, num_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(conv_dim < 256u ? conv_dim : 256u, 1, 1)];

                uint32_t tiled_kh = (c.attn_flags & 64u) ? 1u : 0u;
                uint64_t ssm_slot_floats = (uint64_t)(lb.ssmSlotBytes / sizeof(float));
                C_BatchGdnRecurParams brp = {
                    c.gdn_num_k_heads, c.gdn_k_head_dim, c.gdn_num_v_heads, c.gdn_v_head_dim,
                    key_dim, tiled_kh, row_stride, row_stride, ssm_slot_floats
                };
                uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
                [enc setComputePipelineState:g_p_gdn_recur_multi_slot];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:0 atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&brp length:sizeof(brp) atIndex:7];
                [enc setBuffer:m.bufBatchPos offset:0 atIndex:8];
                [enc setBuffer:m.bufBatchSlots offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, num_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                PrismMetalQuantSpec sout = lb.slotQuants.slots[SLOT_GDN_OUT];
                int out_wht_on = prism_quant_spec_uses_wht(sout);
                uint32_t out_blk = out_wht_on ? adaptive_wht_block(value_dim, wht) : 1u;
                uint32_t fused_wht = (c.gdn_v_head_dim == 128u && out_blk == 128u) ? 128u : 1u;
                uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;
                C_GdnNormParams gnp = { c.gdn_num_v_heads, c.gdn_v_head_dim, c.rms_norm_eps, fused_wht, row_stride, gate_sig };
                [enc setComputePipelineState:g_p_gdn_norm];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
                [enc setBuffer:z_buf offset:z_off atIndex:1];
                [enc setBuffer:lb.gdnNormW offset:0 atIndex:2];
                [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads, num_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (out_wht_on && fused_wht != 128u && out_blk > 1u) {
                    uint32_t total_n = num_tokens * value_dim;
                    uint32_t n_blks = total_n / out_blk;
                    uint32_t tg = out_blk >= 64u ? 64u : 32u;
                    [enc setComputePipelineState:g_p_wht];
                    [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
                    [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
                    [enc setBytes:&out_blk length:sizeof(out_blk) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                encode_gemm_quant_batch_spec_off(
                    enc, m, m.bufGdnOut, 0u, lb.gdnOutW, lb.gdnOutS, nil, m.bufX, 0u,
                    h, value_dim, c.group_size, sout, 1u, num_tokens);
            }

            id<MTLBuffer> next_norm_w = nil;
            int next_need_raw = 0, next_need_wht = 0;
            uint32_t next_max_wht = wht;
            if (l + 1u < c.num_layers) {
                PrismMetalLayerBuffers* next_lb = m.layers[l + 1u];
                layer_in_norm_flags(next_lb, &next_need_raw, &next_need_wht);
                next_norm_w = next_lb.inputNorm;
            } else if (m.finalNorm != nil) {
                next_norm_w = m.finalNorm;
                next_need_raw = (lm_wht <= 1u) ? 1 : 0;
                next_need_wht = (lm_wht > 1u) ? 1 : 0;
                next_max_wht = lm_wht;
            }
            layer_pre_normed = 0;
            if (encode_layer_mlp_and_moe_ex(
                    &cmd, &enc, m, lb, l, num_tokens, use_ple, m.bufPleCtxBatch, m.bufPleGateBatch, m.bufPleActBatch,
                    mlp_pre_normed, mlp_raw, mlp_wht,
                    next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                    &carried_raw, &carried_wht, &layer_pre_normed) != 0) {
                if (enc) [enc endEncoding];
                [m unlockModel];
                return -1;
            }
        }

        if (!layer_pre_normed) {
            C_NormParams np_f = { h, c.rms_norm_eps, lm_wht, 0u };
            [enc setComputePipelineState:g_p_rmsnorm];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.finalNorm offset:0 atIndex:1];
            [enc setBuffer:m.bufNorm offset:0 atIndex:2];
            [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (m.lmHeadW) {
            uint32_t lm_gs = (m.lmHeadGroupSize > 0u) ? m.lmHeadGroupSize : c.group_size;
            encode_gemm_quant_batch_spec_off(
                enc, m, m.bufNorm, 0u, m.lmHeadW, m.lmHeadS, nil, m.bufVerifyLogits, 0u,
                c.vocab_size, h, lm_gs, m.lmHeadQuant, 0u, num_tokens);
        } else if (m.embedF16 && num_tokens == 1u) {
            C_GemvF16Params pf = { c.vocab_size, h };
            [enc setComputePipelineState:g_p_gemv_f16];
            [enc setBuffer:m.bufNorm offset:0 atIndex:0];
            [enc setBuffer:m.embedF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:2];
            [enc setBytes:&pf length:sizeof(pf) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (m.embedF16) {
            C_GemvQuantParams pf = { c.vocab_size, h, 0u, 0u, 0u, 0u, num_tokens, 0u, 0u };
            [enc setComputePipelineState:g_p_gemm_f16_batch];
            [enc setBuffer:m.bufNorm offset:0 atIndex:0];
            [enc setBuffer:m.embedF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:2];
            [enc setBytes:&pf length:sizeof(pf) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            m.encodeError = YES;
        }

        extern int g_test_disable_2stage_argmax;
        int can_2d_sampling = (sample_params_opt != NULL) &&
            g_p_sample_stage1_batch && g_p_sample_stage2_batch &&
            m.bufBatchSamplePartVals && m.bufBatchSamplePartIdx && m.bufBatchSampleParams &&
            m.batchSampleRowsCap >= num_tokens;
        int can_2d_argmax = (sample_params_opt == NULL) &&
            g_test_disable_2stage_argmax == 0 &&
            g_p_argmax_stage1_batch && g_p_argmax_stage2_batch &&
            m.bufArgmaxScratch && m.argmaxScratchRows >= num_tokens;
        int inline_cap_ok = (out_logits_opt == NULL) && (can_2d_sampling || can_2d_argmax);
        float inline_softcap = (c.final_logit_softcap > 0.0f && inline_cap_ok) ? c.final_logit_softcap : 0.0f;
        if (c.final_logit_softcap > 0.0f && !inline_cap_ok) {
            uint32_t total_v = num_tokens * c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:0];
            [enc setBytes:&total_v length:sizeof(total_v) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total_v, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(total_v < 256u ? total_v : 256u, 1, 1)];
        }

        if (sample_params_opt != NULL) {
            if (!can_2d_sampling ||
                !encode_sample_logits_batch_2d(
                    enc, m, m.bufVerifyLogits, num_tokens, sample_params_opt,
                    hist_offs, mask_offs, eff_masks, inline_softcap)) {
                for (uint32_t b = 0u; b < num_tokens; ++b) {
                    encode_sample_logits_batch_row(
                        enc, m, m.bufVerifyLogits,
                        (NSUInteger)b * (NSUInteger)c.vocab_size * sizeof(float),
                        (NSUInteger)hist_offs[b] * sizeof(uint32_t),
                        (NSUInteger)mask_offs[b] * sizeof(uint32_t),
                        (NSUInteger)b * PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t),
                        &sample_params_opt[b],
                        eff_masks[b]);
                }
            }
        } else {
            if (!can_2d_argmax ||
                !encode_argmax_f32_batch_2d(enc, m, m.bufVerifyLogits, c.vocab_size, num_tokens, inline_softcap)) {
                for (uint32_t b = 0u; b < num_tokens; ++b) {
                    encode_argmax_f32_off(
                        enc, m, m.bufVerifyLogits,
                        (NSUInteger)b * (NSUInteger)c.vocab_size * sizeof(float),
                        b, c.vocab_size);
                }
            }
        }

        if (prism_metal_abort_if_encode_error(m, enc)) return -1;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            if (out_logits_opt != NULL) {
                memcpy(out_logits_opt, [m.bufVerifyLogits contents], need_logits * sizeof(float));
            }
            if (sample_params_opt != NULL) {
                const uint32_t* sout = (const uint32_t*)[m.bufBatchSampleOut contents];
                for (uint32_t b = 0u; b < num_tokens; ++b) {
                    out_tokens[b] = sout[b * PRISM_METAL_SAMPLE_OUT_WORDS];
                }
            } else {
                memcpy(out_tokens, [m.bufArgmax contents], (size_t)num_tokens * sizeof(uint32_t));
            }
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

#endif /* PRISM_HAL_METAL_RUNTIME_BATCH_DECODE_H */
