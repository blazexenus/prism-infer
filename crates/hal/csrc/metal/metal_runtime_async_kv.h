#ifndef PRISM_HAL_METAL_RUNTIME_ASYNC_KV_H
#define PRISM_HAL_METAL_RUNTIME_ASYNC_KV_H

#include "metal_common.h"

static inline size_t prism_async_kv_elem_bytes(uint32_t kv_dtype) {
    return (kv_dtype == PRISM_KV_DTYPE_FP16) ? 2u : 1u;
}

static int grow_u32_buffer_if_needed(
    id<MTLBuffer> __strong * buf_ptr,
    uint32_t* cap_ptr,
    uint32_t req_words,
    uint32_t min_init
) {
    if (*buf_ptr && req_words <= *cap_ptr) {
        return 1;
    }
    uint32_t new_cap = (*cap_ptr > 0u) ? *cap_ptr : min_init;
    while (new_cap < req_words) {
        if (new_cap > UINT32_MAX / 2u) {
            new_cap = req_words;
            break;
        }
        new_cap *= 2u;
    }
    id<MTLBuffer> nb = [g_dev newBufferWithLength:(size_t)new_cap * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
    if (!nb) {
        return 0;
    }
    *buf_ptr = nb;
    *cap_ptr = new_cap;
    return 1;
}

static int ensure_sample_buffers_slot_locked(
    PrismMetalGraphModel* m,
    uint32_t out_idx,
    uint32_t req_hist,
    uint32_t req_mask_words,
    id<MTLBuffer> __strong * out_hist,
    id<MTLBuffer> __strong * out_mask,
    id<MTLBuffer> __strong * out_sample
) {
    if (!m.bufSamplePartVals || !m.bufSamplePartIdx) {
        return 0;
    }
    id<MTLBuffer> hist_buf = (out_idx == 0u) ? m.bufSampleHistory : m.bufSampleHistoryB;
    uint32_t hist_cap = (out_idx == 0u) ? m.sampleHistoryCap : m.sampleHistoryCapB;
    id<MTLBuffer> mask_buf = (out_idx == 0u) ? m.bufSampleMask : m.bufSampleMaskB;
    uint32_t mask_cap = (out_idx == 0u) ? m.sampleMaskWords : m.sampleMaskCapB;
    id<MTLBuffer> sample_out = (out_idx == 0u) ? m.bufSampleOut : m.bufSampleOutB;
    if (!sample_out) {
        return 0;
    }
    if (!grow_u32_buffer_if_needed(&hist_buf, &hist_cap, req_hist, 256u)) {
        return 0;
    }
    if (!grow_u32_buffer_if_needed(&mask_buf, &mask_cap, req_mask_words, 64u)) {
        return 0;
    }
    if (out_idx == 0u) {
        m.bufSampleHistory = hist_buf;
        m.sampleHistoryCap = hist_cap;
        m.bufSampleMask = mask_buf;
        m.sampleMaskWords = mask_cap;
    } else {
        m.bufSampleHistoryB = hist_buf;
        m.sampleHistoryCapB = hist_cap;
        m.bufSampleMaskB = mask_buf;
        m.sampleMaskCapB = mask_cap;
    }
    *out_hist = hist_buf;
    *out_mask = mask_buf;
    *out_sample = sample_out;
    return 1;
}

static void encode_sample_logits_buffers(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> logits_buf,
    NSUInteger logits_off,
    id<MTLBuffer> hist_buf,
    id<MTLBuffer> mask_buf,
    id<MTLBuffer> out_buf,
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
    id<MTLBuffer> eff_hist = hist_buf ?: m.dummyBias;
    id<MTLBuffer> eff_mask = mask_buf ?: m.dummyBias;

    [enc setComputePipelineState:g_p_sample_stage1];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:eff_hist offset:0 atIndex:1];
    [enc setBuffer:eff_mask offset:0 atIndex:2];
    [enc setBuffer:m.bufSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufSamplePartIdx offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(PRISM_METAL_SAMPLE_NUM_TGS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:g_p_sample_stage2];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:eff_hist offset:0 atIndex:1];
    [enc setBuffer:eff_mask offset:0 atIndex:2];
    [enc setBuffer:m.bufSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufSamplePartIdx offset:0 atIndex:4];
    [enc setBuffer:out_buf offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];
}

int32_t prism_metal_graph_submit_token_sampled(
    PrismMetalGraphHandle handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params
) {
    if (handle == 0 || !g_models || !params) return -1;
    if (!g_p_sample_stage1 || !g_p_sample_stage2) return -1;
    if ((params->history_len > 0u && !params->history_tokens) ||
        (params->vocab_bitmask_words > 0u && !params->vocab_bitmask)) {
        return -1;
    }
    if (!isfinite(params->temperature) || params->temperature < 0.0f ||
        !isfinite(params->top_p) || !isfinite(params->min_p) ||
        !isfinite(params->repetition_penalty) || !isfinite(params->frequency_penalty)) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (pos >= m.cfg.max_seq_len || token_id >= m.cfg.vocab_size ||
            !prism_metal_ensure_kv_capacity(m, pos + 1u)) {
            [m unlockModel];
            return -1;
        }
        uint32_t out_idx = pos & 1u;
        uint32_t max_mask_words = (m.cfg.vocab_size + 31u) / 32u;
        uint32_t eff_mask_words = (params->vocab_bitmask_words > max_mask_words)
            ? max_mask_words
            : params->vocab_bitmask_words;
        id<MTLBuffer> hist_buf = nil;
        id<MTLBuffer> mask_buf = nil;
        id<MTLBuffer> out_buf = nil;
        if (!ensure_sample_buffers_slot_locked(
                m, out_idx, params->history_len, eff_mask_words,
                &hist_buf, &mask_buf, &out_buf)) {
            [m unlockModel];
            return -1;
        }
        if (params->history_len > 0u) {
            memcpy([hist_buf contents], params->history_tokens, (size_t)params->history_len * sizeof(uint32_t));
        }
        if (eff_mask_words > 0u) {
            memcpy([mask_buf contents], params->vocab_bitmask, (size_t)eff_mask_words * sizeof(uint32_t));
        }
        uint32_t* out_ptr = (uint32_t*)[out_buf contents];
        out_ptr[0] = 0u;
        out_ptr[1] = 1u;

        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) {
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }
        if (encode_single_token(&cmd, &enc, m, token_id, pos, 1, 0, NULL, 0u) != 0) {
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }
        encode_sample_logits_buffers(enc, m, m.bufLogits, 0u, hist_buf, mask_buf, out_buf, params, eff_mask_words);
        [enc endEncoding];
        [cmd commit];
        if (m.hasExtTieredMoe) {
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                [m unlockModel];
                return -1;
            }
        }

        m.pendingAsyncCmd = cmd;
        m.pendingAsyncOutIdx = out_idx;
        m.pendingAsyncTokenPos = pos;
        m.hasPendingAsync = YES;
        [m unlockModel];
        return 0;
    }
}

int32_t prism_metal_graph_await_token_sampled(
    PrismMetalGraphHandle handle,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    if (handle == 0 || !g_models || !out_token) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        if (!m.hasPendingAsync || !m.pendingAsyncCmd) {
            [m unlockModel];
            return -1;
        }
        id<MTLCommandBuffer> cmd = m.pendingAsyncCmd;
        uint32_t out_idx = m.pendingAsyncOutIdx;
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        id<MTLBuffer> out_buf = (out_idx == 0u) ? m.bufSampleOut : m.bufSampleOutB;
        if (ok && out_buf) {
            const uint32_t* out_ptr = (const uint32_t*)[out_buf contents];
            *out_token = out_ptr[0];
            if (out_nan_flag) {
                *out_nan_flag = (out_ptr[1] != 0u) ? 1u : 0u;
            }
        } else {
            ok = 0;
        }
        m.pendingAsyncCmd = nil;
        m.pendingAsyncOutIdx = 0u;
        m.pendingAsyncTokenPos = 0u;
        m.hasPendingAsync = NO;
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

static inline void prism_async_zero_range(
    id<MTLBuffer> buf,
    size_t byte_off,
    size_t len
) {
    if (!buf || len == 0u) return;
    size_t buf_len = (size_t)[buf length];
    if (byte_off >= buf_len) return;
    void* raw = [buf contents];
    if (!raw) return;
    size_t rem = buf_len - byte_off;
    size_t n = (len < rem) ? len : rem;
    uint8_t* p = (uint8_t*)raw + byte_off;
    (void)memset_s(p, (rsize_t)n, 0, (rsize_t)n);
}

static void zero_kv_token_pos_locked(
    PrismMetalGraphModel* m,
    uint32_t slot_idx,
    uint32_t pos
) {
    if (!m || slot_idx >= m.kvSlotCount) return;
    uint32_t kv_dtype = m.cfg.kv_cache_dtype;
    int is_int8 = (kv_dtype == PRISM_KV_DTYPE_INT8);
    size_t elem_bytes = prism_async_kv_elem_bytes(kv_dtype);
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0) {
            continue;
        }
        if (lb.kvCap == 0u || !lb.kCache || !lb.vCache) {
            continue;
        }
        uint32_t local_slot = (lb.slidingWindow > 0u) ? (pos % lb.kvCap) : pos;
        if (local_slot >= lb.kvCap) {
            continue;
        }
        size_t gslot = (size_t)slot_idx * (size_t)lb.kvCap + (size_t)local_slot;
        size_t kv_row_bytes = (size_t)lb.numKvHeads * (size_t)lb.headDim * elem_bytes;
        size_t kv_off = gslot * kv_row_bytes;
        prism_async_zero_range(lb.kCache, kv_off, kv_row_bytes);
        prism_async_zero_range(lb.vCache, kv_off, kv_row_bytes);
        if (is_int8) {
            size_t sc_row_bytes = (size_t)lb.numKvHeads * sizeof(__fp16);
            size_t sc_off = gslot * sc_row_bytes;
            if (lb.kScale) prism_async_zero_range(lb.kScale, sc_off, sc_row_bytes);
            if (lb.vScale) prism_async_zero_range(lb.vScale, sc_off, sc_row_bytes);
        }
    }
}

int32_t prism_metal_graph_cancel_pending_async(PrismMetalGraphHandle handle) {
    if (handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        BOOL had_pending = m.hasPendingAsync;
        uint32_t cancel_pos = m.pendingAsyncTokenPos;
        prism_metal_drain_pending_async_locked(m);
        if (had_pending) {
            zero_kv_token_pos_locked(m, m.activeKvSlot, cancel_pos);
        }
        [m unlockModel];
        return 0;
    }
}

static int kv_block_bytes_locked(
    PrismMetalGraphModel* m,
    uint32_t block_tokens,
    uint64_t* out_bytes
) {
    if (!m || block_tokens == 0u || !out_bytes) return 0;
    uint64_t elem_bytes = (uint64_t)prism_async_kv_elem_bytes(m.cfg.kv_cache_dtype);
    int is_int8 = (m.cfg.kv_cache_dtype == PRISM_KV_DTYPE_INT8);
    uint64_t total = 0u;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0) {
            continue;
        }
        uint64_t kv_dim = (uint64_t)lb.numKvHeads * (uint64_t)lb.headDim;
        uint64_t kv_bytes = (uint64_t)block_tokens * kv_dim * elem_bytes;
        uint64_t sc_bytes = is_int8
            ? ((uint64_t)block_tokens * (uint64_t)lb.numKvHeads * (uint64_t)sizeof(__fp16))
            : 0u;
        if (kv_bytes > (UINT64_MAX - total) / 2u) return 0;
        total += kv_bytes * 2u;
        if (sc_bytes > (UINT64_MAX - total) / 2u) return 0;
        total += sc_bytes * 2u;
    }
    *out_bytes = total;
    return 1;
}

static void kv_copy_plane_block(
    id<MTLBuffer> gpu_buf,
    uint32_t slot_idx,
    uint32_t kv_cap,
    uint32_t sliding_window,
    uint32_t tok_start,
    uint32_t block_tokens,
    size_t row_bytes,
    uint8_t* dst_host,
    const uint8_t* src_host,
    int is_export
) {
    uint8_t* gpu_base = (uint8_t*)[gpu_buf contents] + (size_t)slot_idx * (size_t)kv_cap * row_bytes;
    if (sliding_window == 0u) {
        size_t gpu_off = (size_t)tok_start * row_bytes;
        size_t bytes = (size_t)block_tokens * row_bytes;
        if (is_export) memcpy(dst_host, gpu_base + gpu_off, bytes);
        else memcpy(gpu_base + gpu_off, src_host, bytes);
        return;
    }
    size_t cap = (size_t)kv_cap;
    size_t pos0 = (size_t)tok_start % cap;
    if (pos0 + (size_t)block_tokens <= cap) {
        size_t gpu_off = pos0 * row_bytes;
        size_t bytes = (size_t)block_tokens * row_bytes;
        if (is_export) memcpy(dst_host, gpu_base + gpu_off, bytes);
        else memcpy(gpu_base + gpu_off, src_host, bytes);
        return;
    }
    if ((size_t)block_tokens <= cap) {
        size_t first_tokens = cap - pos0;
        size_t first_bytes = first_tokens * row_bytes;
        size_t second_bytes = ((size_t)block_tokens - first_tokens) * row_bytes;
        if (is_export) {
            memcpy(dst_host, gpu_base + pos0 * row_bytes, first_bytes);
            memcpy(dst_host + first_bytes, gpu_base, second_bytes);
        } else {
            memcpy(gpu_base + pos0 * row_bytes, src_host, first_bytes);
            memcpy(gpu_base, src_host + first_bytes, second_bytes);
        }
        return;
    }
    for (uint32_t t = 0u; t < block_tokens; ++t) {
        size_t ring_pos = ((size_t)tok_start + (size_t)t) % cap;
        size_t h_off = (size_t)t * row_bytes;
        size_t g_off = ring_pos * row_bytes;
        if (is_export) memcpy(dst_host + h_off, gpu_base + g_off, row_bytes);
        else memcpy(gpu_base + g_off, src_host + h_off, row_bytes);
    }
}

static int32_t kv_transfer_blocks(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    uint8_t* out_buf,
    const uint8_t* in_buf,
    size_t buf_bytes,
    int is_export
) {
    if (handle == 0 || !g_models || block_tokens == 0u) return -1;
    if (num_blocks > 0u && (!block_indices || (is_export ? !out_buf : !in_buf))) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (slot_idx >= m.kvSlotCount) {
            [m unlockModel];
            return -1;
        }
        uint64_t block_bytes = 0u;
        if (!kv_block_bytes_locked(m, block_tokens, &block_bytes)) {
            [m unlockModel];
            return -1;
        }
        if (num_blocks > 0u && block_bytes > (uint64_t)SIZE_MAX / (uint64_t)num_blocks) {
            [m unlockModel];
            return -1;
        }
        size_t total_bytes = (size_t)num_blocks * (size_t)block_bytes;
        if (buf_bytes < total_bytes) {
            [m unlockModel];
            return -1;
        }
        uint32_t max_tok_end = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            uint64_t ts = (uint64_t)block_indices[b] * (uint64_t)block_tokens;
            uint64_t te = ts + (uint64_t)block_tokens;
            if (te > (uint64_t)m.cfg.max_seq_len) {
                [m unlockModel];
                return -1;
            }
            if ((uint32_t)te > max_tok_end) {
                max_tok_end = (uint32_t)te;
            }
        }
        if (!is_export && max_tok_end > 0u) {
            if (!prism_metal_ensure_kv_capacity(m, max_tok_end)) {
                [m unlockModel];
                return -1;
            }
            [m recordKvHighWater:max_tok_end forSlot:slot_idx];
        }
        uint32_t kv_dtype = m.cfg.kv_cache_dtype;
        int is_int8 = (kv_dtype == PRISM_KV_DTYPE_INT8);
        size_t elem_bytes = prism_async_kv_elem_bytes(kv_dtype);
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0) {
                continue;
            }
            if (!lb.kCache || !lb.vCache || lb.kvCap == 0u ||
                (is_int8 && (!lb.kScale || !lb.vScale))) {
                [m unlockModel];
                return -1;
            }
            if (is_export && lb.slidingWindow == 0u && max_tok_end > lb.kvCap) {
                [m unlockModel];
                return -1;
            }
        }
        size_t cursor = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            uint32_t tok_start = block_indices[b] * block_tokens;
            for (PrismMetalLayerBuffers* lb in m.layers) {
                if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0) {
                    continue;
                }
                size_t kv_row_bytes = (size_t)lb.numKvHeads * (size_t)lb.headDim * elem_bytes;
                size_t kv_blk_bytes = (size_t)block_tokens * kv_row_bytes;
                kv_copy_plane_block(
                    lb.kCache, slot_idx, lb.kvCap, lb.slidingWindow, tok_start, block_tokens,
                    kv_row_bytes, is_export ? (out_buf + cursor) : NULL,
                    is_export ? NULL : (in_buf + cursor), is_export);
                cursor += kv_blk_bytes;
                kv_copy_plane_block(
                    lb.vCache, slot_idx, lb.kvCap, lb.slidingWindow, tok_start, block_tokens,
                    kv_row_bytes, is_export ? (out_buf + cursor) : NULL,
                    is_export ? NULL : (in_buf + cursor), is_export);
                cursor += kv_blk_bytes;
                if (is_int8) {
                    size_t sc_row_bytes = (size_t)lb.numKvHeads * sizeof(__fp16);
                    size_t sc_blk_bytes = (size_t)block_tokens * sc_row_bytes;
                    kv_copy_plane_block(
                        lb.kScale, slot_idx, lb.kvCap, lb.slidingWindow, tok_start, block_tokens,
                        sc_row_bytes, is_export ? (out_buf + cursor) : NULL,
                        is_export ? NULL : (in_buf + cursor), is_export);
                    cursor += sc_blk_bytes;
                    kv_copy_plane_block(
                        lb.vScale, slot_idx, lb.kvCap, lb.slidingWindow, tok_start, block_tokens,
                        sc_row_bytes, is_export ? (out_buf + cursor) : NULL,
                        is_export ? NULL : (in_buf + cursor), is_export);
                    cursor += sc_blk_bytes;
                }
            }
        }
        [m unlockModel];
        return 0;
    }
}

int32_t prism_metal_graph_kv_block_bytes(
    PrismMetalGraphHandle handle,
    uint32_t block_tokens,
    uint64_t* out_bytes
) {
    if (handle == 0 || !g_models || block_tokens == 0u || !out_bytes) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        uint64_t bytes = 0u;
        int ok = kv_block_bytes_locked(m, block_tokens, &bytes);
        if (ok) {
            *out_bytes = bytes;
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

int32_t prism_metal_graph_kv_export_blocks(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    uint8_t* out_buf,
    size_t out_buf_bytes
) {
    return kv_transfer_blocks(
        handle, slot_idx, block_tokens, block_indices, num_blocks,
        out_buf, NULL, out_buf_bytes, 1);
}

int32_t prism_metal_graph_kv_import_blocks(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    const uint8_t* in_buf,
    size_t in_buf_bytes
) {
    return kv_transfer_blocks(
        handle, slot_idx, block_tokens, block_indices, num_blocks,
        NULL, in_buf, in_buf_bytes, 0);
}

static uint64_t gdn_state_bytes_locked(PrismMetalGraphModel* m, int* out_valid) {
    uint64_t total = 0u;
    int valid = 1;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.layerKind != PRISM_METAL_LAYER_LINEAR_GDN) {
            continue;
        }
        if (!lb.convState || !lb.ssmState || lb.convSlotBytes == 0u || lb.ssmSlotBytes == 0u) {
            valid = 0;
            break;
        }
        total += (uint64_t)lb.convSlotBytes;
        total += (uint64_t)lb.ssmSlotBytes;
    }
    if (out_valid) {
        *out_valid = valid;
    }
    return total;
}

static int32_t gdn_transfer_state(
    PrismMetalGraphHandle handle,
    uint8_t* out_buf,
    const uint8_t* in_buf,
    size_t buf_bytes,
    int is_snapshot
) {
    if (handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        int valid = 0;
        uint64_t total = gdn_state_bytes_locked(m, &valid);
        if (!valid || total > (uint64_t)SIZE_MAX) {
            [m unlockModel];
            return -1;
        }
        if (total == 0u) {
            [m unlockModel];
            return 0;
        }
        if ((is_snapshot ? !out_buf : !in_buf) || buf_bytes < (size_t)total) {
            [m unlockModel];
            return -1;
        }
        size_t cursor = 0u;
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.layerKind != PRISM_METAL_LAYER_LINEAR_GDN) {
                continue;
            }
            size_t conv_len = lb.convSlotBytes;
            size_t ssm_len = lb.ssmSlotBytes;
            size_t conv_off = (size_t)m.activeKvSlot * conv_len;
            size_t ssm_off = (size_t)m.activeKvSlot * ssm_len;
            if (conv_off + conv_len > [lb.convState length] || ssm_off + ssm_len > [lb.ssmState length]) {
                [m unlockModel];
                return -1;
            }
            if (is_snapshot) {
                memcpy(out_buf + cursor, (const uint8_t*)[lb.convState contents] + conv_off, conv_len);
                cursor += conv_len;
                memcpy(out_buf + cursor, (const uint8_t*)[lb.ssmState contents] + ssm_off, ssm_len);
                cursor += ssm_len;
            } else {
                memcpy((uint8_t*)[lb.convState contents] + conv_off, in_buf + cursor, conv_len);
                cursor += conv_len;
                memcpy((uint8_t*)[lb.ssmState contents] + ssm_off, in_buf + cursor, ssm_len);
                cursor += ssm_len;
            }
        }
        if (!is_snapshot) {
            m.shadowCaptured = NO;
        }
        [m unlockModel];
        return 0;
    }
}

int32_t prism_metal_graph_gdn_state_bytes(
    PrismMetalGraphHandle handle,
    uint64_t* out_bytes
) {
    if (handle == 0 || !g_models || !out_bytes) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        int valid = 0;
        uint64_t total = gdn_state_bytes_locked(m, &valid);
        if (valid) {
            *out_bytes = total;
        }
        [m unlockModel];
        return valid ? 0 : -1;
    }
}

int32_t prism_metal_graph_gdn_snapshot(
    PrismMetalGraphHandle handle,
    uint8_t* out_buf,
    size_t out_buf_bytes
) {
    return gdn_transfer_state(handle, out_buf, NULL, out_buf_bytes, 1);
}

int32_t prism_metal_graph_gdn_restore(
    PrismMetalGraphHandle handle,
    const uint8_t* in_buf,
    size_t in_buf_bytes
) {
    return gdn_transfer_state(handle, NULL, in_buf, in_buf_bytes, 0);
}

#endif /* PRISM_HAL_METAL_RUNTIME_ASYNC_KV_H */
