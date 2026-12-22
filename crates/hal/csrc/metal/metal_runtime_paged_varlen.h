#ifndef PRISM_HAL_METAL_RUNTIME_PAGED_VARLEN_H
#define PRISM_HAL_METAL_RUNTIME_PAGED_VARLEN_H

#import "metal_common.h"
#import "metal_runtime_ext.h"
#import "metal_runtime_moe.h"
#import "metal_runtime_sampling.h"
#import "metal_qsa.h"

static inline uint32_t prism_ctz_u32(uint32_t v) {
    uint32_t c = 0u;
    while ((v & 1u) == 0u && c < 31u) { v >>= 1; c++; }
    return c;
}

static inline int32_t prism_enable_paged_kv_locked(
    PrismMetalGraphModel* m,
    uint32_t block_size,
    uint32_t num_physical_blocks
) {
    if (!m || !g_dev || block_size == 0u || block_size > 256u ||
        (block_size & (block_size - 1u)) != 0u || num_physical_blocks == 0u) {
        return -1;
    }
    if (!g_p_rope_kv_paged_varlen || !g_p_attn_paged_varlen) {
        return -2;
    }
    size_t elem_bytes = (m.kvDtype == PRISM_KV_DTYPE_FP16) ? 2u : 1u;
    uint64_t total_new_bytes = 0ull;
    uint64_t prev_bytes = 0ull;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0) continue;
        if (lb.pagedKCache) prev_bytes += (uint64_t)[lb.pagedKCache length];
        if (lb.pagedVCache) prev_bytes += (uint64_t)[lb.pagedVCache length];
        if (lb.pagedKScale && lb.pagedKScale != m.dummyBias) prev_bytes += (uint64_t)[lb.pagedKScale length];
        if (lb.pagedVScale && lb.pagedVScale != m.dummyBias) prev_bytes += (uint64_t)[lb.pagedVScale length];
        uint64_t kv_dim = (uint64_t)lb.numKvHeads * (uint64_t)lb.headDim;
        uint64_t kv_bytes = (uint64_t)num_physical_blocks * (uint64_t)block_size * kv_dim * (uint64_t)elem_bytes;
        uint64_t sc_bytes = (m.kvDtype == PRISM_KV_DTYPE_INT8)
            ? ((uint64_t)num_physical_blocks * (uint64_t)block_size * (uint64_t)lb.numKvHeads * sizeof(__fp16))
            : 0ull;
        if (kv_bytes == 0ull || kv_bytes > (uint64_t)NSUIntegerMax / 2ull) return -1;
        total_new_bytes += 2ull * (kv_bytes + sc_bytes);
    }
    uint64_t max_ws = (uint64_t)[g_dev recommendedMaxWorkingSetSize];
    uint64_t cur_alloc = (uint64_t)[g_dev currentAllocatedSize];
    if (max_ws > 0ull) {
        uint64_t eff_alloc = (cur_alloc > prev_bytes) ? (cur_alloc - prev_bytes) : 0ull;
        if (eff_alloc >= max_ws || total_new_bytes > (max_ws - eff_alloc)) {
            return -2;
        }
    }

    NSMutableArray* idx_arr = [NSMutableArray array];
    NSMutableArray* k_arr = [NSMutableArray array];
    NSMutableArray* v_arr = [NSMutableArray array];
    NSMutableArray* ks_arr = [NSMutableArray array];
    NSMutableArray* vs_arr = [NSMutableArray array];
    NSUInteger n_layers = [m.layers count];
    for (NSUInteger i = 0; i < n_layers; ++i) {
        PrismMetalLayerBuffers* lb = m.layers[i];
        if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0) continue;
        size_t kv_dim = (size_t)lb.numKvHeads * (size_t)lb.headDim;
        size_t blk_kv_bytes = (size_t)block_size * kv_dim * elem_bytes;
        size_t kv_bytes = (size_t)num_physical_blocks * blk_kv_bytes;
        size_t blk_sc_bytes = (m.kvDtype == PRISM_KV_DTYPE_INT8)
            ? ((size_t)block_size * (size_t)lb.numKvHeads * sizeof(__fp16))
            : 0u;
        size_t sc_bytes = (m.kvDtype == PRISM_KV_DTYPE_INT8)
            ? ((size_t)num_physical_blocks * blk_sc_bytes)
            : 16u;
        id<MTLBuffer> pk = [g_dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pv = [g_dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pks = (m.kvDtype == PRISM_KV_DTYPE_INT8)
            ? [g_dev newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared]
            : m.dummyBias;
        id<MTLBuffer> pvs = (m.kvDtype == PRISM_KV_DTYPE_INT8)
            ? [g_dev newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared]
            : m.dummyBias;
        if (!pk || !pv || !pks || !pvs) return -1;
        /* Block 0 is permanently zero-padded sentinel. */
        memset([pk contents], 0, blk_kv_bytes);
        memset([pv contents], 0, blk_kv_bytes);
        if (m.kvDtype == PRISM_KV_DTYPE_INT8) {
            memset([pks contents], 0, blk_sc_bytes);
            memset([pvs contents], 0, blk_sc_bytes);
        }
        [idx_arr addObject:@(i)];
        [k_arr addObject:pk];
        [v_arr addObject:pv];
        [ks_arr addObject:pks];
        [vs_arr addObject:pvs];
    }
    for (NSUInteger j = 0; j < [idx_arr count]; ++j) {
        PrismMetalLayerBuffers* lb = m.layers[[idx_arr[j] unsignedIntegerValue]];
        lb.pagedKCache = k_arr[j];
        lb.pagedVCache = v_arr[j];
        lb.pagedKScale = ks_arr[j];
        lb.pagedVScale = vs_arr[j];
        lb.pagedBlockSize = block_size;
        lb.pagedNumBlocks = num_physical_blocks;
    }
    m.pagedKvEnabled = YES;
    m.pagedKvBlockSize = block_size;
    m.pagedKvNumBlocks = num_physical_blocks;
    return 0;
}

static inline int ensure_varlen_scratch_locked(
    PrismMetalGraphModel* m,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t total_blocks,
    uint32_t num_outputs,
    uint32_t total_step_tokens
) {
    if (total_tokens > m.varlenTokCap || !m.bufVarlenPos || !m.bufVarlenSeqIdx) {
        uint32_t cap = (total_tokens > 64u) ? total_tokens : 64u;
        if (cap < m.varlenTokCap) cap = m.varlenTokCap;
        m.bufVarlenPos = [g_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenSeqIdx = [g_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!m.bufVarlenPos || !m.bufVarlenSeqIdx) return 0;
        m.varlenTokCap = cap;
    }
    if (!m.bufBatchSlots || [m.bufBatchSlots length] < (size_t)total_tokens * sizeof(uint32_t)) {
        uint32_t slcap = (total_tokens > PRISM_MAX_KV_SLOTS) ? total_tokens : PRISM_MAX_KV_SLOTS;
        m.bufBatchSlots = [g_dev newBufferWithLength:(size_t)slcap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!m.bufBatchSlots) return 0;
    }
    if (num_seqs > m.varlenSeqCap || !m.bufVarlenSeqSlots || !m.bufVarlenSeqLens ||
        !m.bufVarlenSeqBtOff || !m.bufVarlenSeqNumBlks ||
        !m.bufVarlenSeqTokOff || !m.bufVarlenSeqTokCnt) {
        uint32_t scap = (num_seqs > 16u) ? num_seqs : 16u;
        if (scap < m.varlenSeqCap) scap = m.varlenSeqCap;
        m.bufVarlenSeqSlots = [g_dev newBufferWithLength:(size_t)scap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenSeqLens = [g_dev newBufferWithLength:(size_t)scap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenSeqBtOff = [g_dev newBufferWithLength:(size_t)scap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenSeqNumBlks = [g_dev newBufferWithLength:(size_t)scap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenSeqTokOff = [g_dev newBufferWithLength:(size_t)scap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenSeqTokCnt = [g_dev newBufferWithLength:(size_t)scap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!m.bufVarlenSeqSlots || !m.bufVarlenSeqLens || !m.bufVarlenSeqBtOff || !m.bufVarlenSeqNumBlks ||
            !m.bufVarlenSeqTokOff || !m.bufVarlenSeqTokCnt) return 0;
        m.varlenSeqCap = scap;
    }
    uint32_t req_blks = (total_blocks > 0u) ? total_blocks : 1u;
    if (req_blks > m.varlenBtCap || !m.bufVarlenBlockTables) {
        uint32_t bcap = (req_blks > 64u) ? req_blks : 64u;
        if (bcap < m.varlenBtCap) bcap = m.varlenBtCap;
        m.bufVarlenBlockTables = [g_dev newBufferWithLength:(size_t)bcap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!m.bufVarlenBlockTables) return 0;
        m.varlenBtCap = bcap;
    }
    uint32_t req_step = (total_step_tokens > 0u) ? total_step_tokens : 1u;
    if (req_step > m.varlenStepCap || !m.bufVarlenStepTokIdx) {
        uint32_t stcap = (req_step > 64u) ? req_step : 64u;
        if (stcap < m.varlenStepCap) stcap = m.varlenStepCap;
        m.bufVarlenStepTokIdx = [g_dev newBufferWithLength:(size_t)stcap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!m.bufVarlenStepTokIdx) return 0;
        m.varlenStepCap = stcap;
    }
    uint32_t req_out = (num_outputs > 0u) ? num_outputs : 1u;
    if (req_out > m.varlenOutCap || !m.bufVarlenOutTokIdx || !m.bufVarlenZeroToN) {
        uint32_t ocap = (req_out > 64u) ? req_out : 64u;
        if (ocap < m.varlenOutCap) ocap = m.varlenOutCap;
        m.bufVarlenOutTokIdx = [g_dev newBufferWithLength:(size_t)ocap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufVarlenZeroToN = [g_dev newBufferWithLength:(size_t)ocap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!m.bufVarlenOutTokIdx || !m.bufVarlenZeroToN) return 0;
        uint32_t* z = (uint32_t*)[m.bufVarlenZeroToN contents];
        for (uint32_t i = 0u; i < ocap; ++i) z[i] = i;
        m.varlenOutCap = ocap;
    }
    if (num_outputs > 0u) {
        if (!m.bufArgmax || [m.bufArgmax length] < (size_t)num_outputs * sizeof(uint32_t)) {
            uint32_t acap = (num_outputs > PRISM_MAX_KV_SLOTS) ? num_outputs : PRISM_MAX_KV_SLOTS;
            m.bufArgmax = [g_dev newBufferWithLength:(size_t)acap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (!m.bufArgmax) return 0;
        }
        if (!m.bufBatchSampleOut || [m.bufBatchSampleOut length] < (size_t)num_outputs * PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t)) {
            uint32_t scap = (num_outputs > PRISM_MAX_KV_SLOTS) ? num_outputs : PRISM_MAX_KV_SLOTS;
            m.bufBatchSampleOut = [g_dev newBufferWithLength:(size_t)scap * PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (!m.bufBatchSampleOut) return 0;
        }
        size_t need_logits = (size_t)num_outputs * (size_t)m.cfg.vocab_size;
        if (!m.bufVerifyLogits || m.verifyLogitsCap < need_logits) {
            m.bufVerifyLogits = [g_dev newBufferWithLength:need_logits * sizeof(float) options:MTLResourceStorageModeShared];
            if (!m.bufVerifyLogits) return 0;
            m.verifyLogitsCap = need_logits;
        }
    }
    return 1;
}

static inline int ensure_varlen_splitk_scratch_locked(
    PrismMetalGraphModel* m,
    uint32_t total_tokens,
    uint32_t num_q_heads,
    uint32_t num_splits,
    uint32_t head_dim
) {
    size_t req_ml = (size_t)total_tokens * (size_t)num_q_heads * (size_t)num_splits;
    size_t req_o = req_ml * (size_t)head_dim;
    if (req_ml == 0u || req_o == 0u) return 0;
    if (m.bufVarlenFdPartO && m.varlenFdPartOCap >= req_o &&
        m.bufVarlenFdPartM && m.bufVarlenFdPartL && m.varlenFdPartMLCap >= req_ml) {
        return 1;
    }
    if (!m.bufVarlenFdPartO || m.varlenFdPartOCap < req_o) {
        size_t new_o = (req_o > m.varlenFdPartOCap) ? req_o : m.varlenFdPartOCap;
        id<MTLBuffer> bo = [g_dev newBufferWithLength:new_o * sizeof(float) options:MTLResourceStorageModeShared];
        if (!bo) return 0;
        m.bufVarlenFdPartO = bo;
        m.varlenFdPartOCap = new_o;
    }
    if (!m.bufVarlenFdPartM || !m.bufVarlenFdPartL || m.varlenFdPartMLCap < req_ml) {
        size_t new_ml = (req_ml > m.varlenFdPartMLCap) ? req_ml : m.varlenFdPartMLCap;
        id<MTLBuffer> bm = [g_dev newBufferWithLength:new_ml * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bl = [g_dev newBufferWithLength:new_ml * sizeof(float) options:MTLResourceStorageModeShared];
        if (!bm || !bl) return 0;
        m.bufVarlenFdPartM = bm;
        m.bufVarlenFdPartL = bl;
        m.varlenFdPartMLCap = new_ml;
    }
    return 1;
}

static inline void encode_varlen_full_attn_layer_ex(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> in_raw,
    id<MTLBuffer> in_wht,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_kv_end,
    uint32_t max_seq_toks,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    int use_qwen4_hc,
    id<MTLBuffer> next_mlp_norm_w,
    int mlp_need_raw,
    int mlp_need_wht,
    id<MTLBuffer> __strong * out_mlp_raw,
    id<MTLBuffer> __strong * out_mlp_wht,
    int* out_mlp_pre_normed
) {
    if (out_mlp_pre_normed) *out_mlp_pre_normed = 0;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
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
            total_qkv, h, c.group_size, lb.qkvFusedQuant, 0u, total_tokens);
        if (c.attn_output_gate) {
            C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, total_qkv };
            [enc setComputePipelineState:g_p_split_q_gate];
            [enc setBuffer:m.bufQkvAll offset:0 atIndex:0];
            [enc setBuffer:m.bufQ offset:0 atIndex:1];
            [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(q_dim, total_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, total_tokens < 4u ? total_tokens : 4u, 1)];
        } else {
            q_buf_used = m.bufQkvAll;
            q_stride = total_qkv;
        }
        k_buf_used = m.bufQkvAll; k_off_used = (size_t)q_out_dim * sizeof(float);
        v_buf_used = m.bufQkvAll; v_off_used = (size_t)(q_out_dim + kv_dim) * sizeof(float);
        kv_stride = total_qkv;
    } else {
        PrismMetalQuantSpec sq = lb.slotQuants.slots[SLOT_Q];
        encode_gemm_quant_batch_spec_off(
            enc, m, prism_quant_spec_uses_wht(sq) ? in_wht : in_raw, 0u,
            lb.qW, lb.qS, lb.qB, q_dst, 0u, q_out_dim, h, c.group_size, sq, 0u, total_tokens);
        if (c.attn_output_gate) {
            C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, 0u };
            [enc setComputePipelineState:g_p_split_q_gate];
            [enc setBuffer:m.bufQRaw offset:0 atIndex:0];
            [enc setBuffer:m.bufQ offset:0 atIndex:1];
            [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(q_dim, total_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, total_tokens < 4u ? total_tokens : 4u, 1)];
        }
        if (!is_kv_shared) {
            PrismMetalQuantSpec sk = lb.slotQuants.slots[SLOT_K];
            PrismMetalQuantSpec sv = lb.slotQuants.slots[SLOT_V];
            encode_gemm_quant_batch_spec_off(
                enc, m, prism_quant_spec_uses_wht(sk) ? in_wht : in_raw, 0u,
                lb.kW, lb.kS, lb.kB, m.bufK, 0u, kv_dim, h, c.group_size, sk, 0u, total_tokens);
            encode_gemm_quant_batch_spec_off(
                enc, m, prism_quant_spec_uses_wht(sv) ? in_wht : in_raw, 0u,
                lb.vW, lb.vS, lb.vB, m.bufV, 0u, kv_dim, h, c.group_size, sv, 0u, total_tokens);
        }
    }

    PrismMetalLayerBuffers* kv_lb = is_kv_shared ? m.layers[(uint32_t)lb.kvSourceLayer] : lb;
    uint32_t qk_flags = (lb.qNorm ? 1u : 0u) | (lb.kNorm ? 2u : 0u)
        | ((c.attn_flags & 1u) ? 4u : 0u)
        | ((c.attn_flags & 4u) ? 8u : 0u)
        | ((c.attn_flags & 16u) ? 16u : 0u)
        | ((lb.partialRotaryDim == PRISM_METAL_PARTIAL_ROTARY_NOPE) ? 32u : 0u);
    if (lb.qNorm && lb.qNormLen == q_dim && q_dim != l_head_dim) {
        C_NormParams qnp = { q_dim, c.rms_norm_eps, 1u, q_stride };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:lb.qNorm offset:0 atIndex:1];
        [enc setBuffer:q_buf_used offset:0 atIndex:2];
        [enc setBytes:&qnp length:sizeof(qnp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qk_flags &= ~1u;
    }
    if (!is_kv_shared && lb.kNorm && lb.kNormLen == kv_dim && kv_dim != l_head_dim) {
        C_NormParams knp = { kv_dim, c.rms_norm_eps, 1u, kv_stride };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:k_buf_used offset:k_off_used atIndex:0];
        [enc setBuffer:lb.kNorm offset:0 atIndex:1];
        [enc setBuffer:k_buf_used offset:k_off_used atIndex:2];
        [enc setBytes:&knp length:sizeof(knp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qk_flags &= ~2u;
    }

    uint32_t use_paged = m.pagedKvEnabled ? 1u : 0u;
    uint32_t bs = use_paged ? kv_lb.pagedBlockSize : 1u;
    uint32_t bshift = use_paged ? prism_ctz_u32(bs) : 0u;
    uint32_t bmask = use_paged ? (bs - 1u) : 0u;
    uint32_t nphys = use_paged ? kv_lb.pagedNumBlocks : 0u;
    id<MTLBuffer> k_cache = use_paged ? kv_lb.pagedKCache : kv_lb.kCache;
    id<MTLBuffer> v_cache = use_paged ? kv_lb.pagedVCache : kv_lb.vCache;
    id<MTLBuffer> k_scale = use_paged ? kv_lb.pagedKScale : kv_lb.kScale;
    id<MTLBuffer> v_scale = use_paged ? kv_lb.pagedVScale : kv_lb.vScale;
    id<MTLBuffer> inv_freq_buf = (lb.slidingWindow > 0u) ? m.ropeInvFreqLocal : m.ropeInvFreqGlobal;
    uint32_t use_inv = (inv_freq_buf != nil && c.rope_inv_freq_len > 0u) ? 1u : 0u;
    uint32_t inv_len = use_inv ? c.rope_inv_freq_len : 0u;
    float attn_factor = (lb.slidingWindow == 0u && c.rope_attn_factor > 0.0f) ? c.rope_attn_factor : 1.0f;

    C_PagedRopeKvParams rp = {
        c.num_q_heads, kv_lb.numKvHeads, l_head_dim, lb.partialRotaryDim,
        lb.ropeTheta, c.rms_norm_eps, qk_flags, q_stride, kv_stride,
        use_paged, bs, bshift, bmask, nphys, kv_lb.kvCap, lb.slidingWindow,
        use_inv, inv_len, attn_factor, m.kvDtype, is_kv_shared ? 1u : 0u, 0u
    };
    [enc setComputePipelineState:g_p_rope_kv_paged_varlen];
    [enc setBuffer:q_buf_used offset:0 atIndex:0];
    [enc setBuffer:k_buf_used offset:k_off_used atIndex:1];
    [enc setBuffer:v_buf_used offset:v_off_used atIndex:2];
    [enc setBuffer:(lb.qNorm ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:(lb.kNorm ?: m.dummyBias) offset:0 atIndex:4];
    [enc setBuffer:k_cache offset:0 atIndex:5];
    [enc setBuffer:v_cache offset:0 atIndex:6];
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    [enc setBuffer:m.bufVarlenPos offset:0 atIndex:8];
    [enc setBuffer:m.bufVarlenSeqIdx offset:0 atIndex:9];
    [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:10];
    [enc setBuffer:m.bufVarlenSeqBtOff offset:0 atIndex:11];
    [enc setBuffer:m.bufVarlenSeqNumBlks offset:0 atIndex:12];
    [enc setBuffer:m.bufVarlenBlockTables offset:0 atIndex:13];
    [enc setBuffer:k_scale offset:0 atIndex:14];
    [enc setBuffer:v_scale offset:0 atIndex:15];
    [enc setBuffer:(inv_freq_buf ?: m.dummyBias) offset:0 atIndex:16];
    uint32_t rope_heads = is_kv_shared ? c.num_q_heads : (c.num_q_heads + kv_lb.numKvHeads);
    [enc dispatchThreadgroups:MTLSizeMake(rope_heads, total_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    int qsa_handled = 0;
    if (lb.hasQsa) {
        qsa_handled = prism_qsa_encode_varlen_decode_attention(
            enc, m, lb, kv_lb, in_raw, in_wht, q_buf_used, q_stride,
            total_tokens, num_seqs, max_kv_end, seq_slots, seq_lens,
            use_paged, bs, bshift, bmask, nphys, k_cache, v_cache, k_scale, v_scale);
        if (qsa_handled < 0) return;
    }
    if (!qsa_handled) {
        float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
        uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;
        int use_fa2 = (max_seq_toks >= 16u && l_head_dim <= 128u && (l_head_dim & 15u) == 0u &&
                       (use_paged != 0u || lb.slidingWindow == 0u) &&
                       g_p_attn_paged_varlen_flash != nil);
        int use_splitk = (!use_fa2 && max_seq_toks < 16u && max_kv_end >= 256u &&
                          (uint64_t)c.num_q_heads * (uint64_t)total_tokens <= 256ull &&
                          g_p_attn_paged_varlen_split != nil &&
                          g_p_attn_paged_varlen_reduce != nil);
        uint32_t num_splits = 0u;
        if (use_splitk) {
            uint32_t base_tgs = c.num_q_heads * total_tokens;
            uint32_t ns = (base_tgs > 0u) ? ((1024u + base_tgs - 1u) / base_tgs) : 4u;
            uint32_t max_by_kv = max_kv_end / 64u;
            if (ns > max_by_kv) ns = max_by_kv;
            if (ns > 16u) ns = 16u;
            if (ns < 4u) ns = 4u;
            if (ensure_varlen_splitk_scratch_locked(m, total_tokens, c.num_q_heads, ns, l_head_dim)) {
                num_splits = ns;
            } else {
                use_splitk = 0;
            }
        }
        C_PagedAttnParams ap = {
            c.num_q_heads, kv_lb.numKvHeads, l_head_dim, use_paged, bs, bshift, bmask, nphys,
            lb.slidingWindow, attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap, m.kvDtype, has_sinks, num_splits
        };
        if (use_fa2) {
            [enc setComputePipelineState:g_p_attn_paged_varlen_flash];
            [enc setBuffer:q_buf_used offset:0 atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:v_cache offset:0 atIndex:2];
            [enc setBuffer:m.bufAttn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:k_scale offset:0 atIndex:5];
            [enc setBuffer:v_scale offset:0 atIndex:6];
            [enc setBuffer:m.bufVarlenPos offset:0 atIndex:7];
            [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:8];
            [enc setBuffer:m.bufVarlenSeqLens offset:0 atIndex:9];
            [enc setBuffer:m.bufVarlenSeqBtOff offset:0 atIndex:10];
            [enc setBuffer:m.bufVarlenSeqNumBlks offset:0 atIndex:11];
            [enc setBuffer:m.bufVarlenSeqTokOff offset:0 atIndex:12];
            [enc setBuffer:m.bufVarlenSeqTokCnt offset:0 atIndex:13];
            [enc setBuffer:m.bufVarlenBlockTables offset:0 atIndex:14];
            [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, (max_seq_toks + 31u) / 32u, num_seqs)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_splitk) {
            [enc setComputePipelineState:g_p_attn_paged_varlen_split];
            [enc setBuffer:q_buf_used offset:0 atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:v_cache offset:0 atIndex:2];
            [enc setBuffer:m.bufVarlenFdPartO offset:0 atIndex:3];
            [enc setBuffer:m.bufVarlenFdPartM offset:0 atIndex:4];
            [enc setBuffer:m.bufVarlenFdPartL offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc setBuffer:k_scale offset:0 atIndex:7];
            [enc setBuffer:v_scale offset:0 atIndex:8];
            [enc setBuffer:m.bufVarlenPos offset:0 atIndex:9];
            [enc setBuffer:m.bufVarlenSeqIdx offset:0 atIndex:10];
            [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:11];
            [enc setBuffer:m.bufVarlenSeqLens offset:0 atIndex:12];
            [enc setBuffer:m.bufVarlenSeqBtOff offset:0 atIndex:13];
            [enc setBuffer:m.bufVarlenSeqNumBlks offset:0 atIndex:14];
            [enc setBuffer:m.bufVarlenBlockTables offset:0 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, total_tokens, num_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:g_p_attn_paged_varlen_reduce];
            [enc setBuffer:m.bufVarlenFdPartO offset:0 atIndex:0];
            [enc setBuffer:m.bufVarlenFdPartM offset:0 atIndex:1];
            [enc setBuffer:m.bufVarlenFdPartL offset:0 atIndex:2];
            [enc setBuffer:m.bufAttn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, total_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:g_p_attn_paged_varlen];
            [enc setBuffer:q_buf_used offset:0 atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:v_cache offset:0 atIndex:2];
            [enc setBuffer:m.bufAttn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:k_scale offset:0 atIndex:5];
            [enc setBuffer:v_scale offset:0 atIndex:6];
            [enc setBuffer:m.bufVarlenPos offset:0 atIndex:7];
            [enc setBuffer:m.bufVarlenSeqIdx offset:0 atIndex:8];
            [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:9];
            [enc setBuffer:m.bufVarlenSeqLens offset:0 atIndex:10];
            [enc setBuffer:m.bufVarlenSeqBtOff offset:0 atIndex:11];
            [enc setBuffer:m.bufVarlenSeqNumBlks offset:0 atIndex:12];
            [enc setBuffer:m.bufVarlenBlockTables offset:0 atIndex:13];
            [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, total_tokens, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    PrismMetalQuantSpec so = lb.slotQuants.slots[SLOT_O];
    int o_wht_on = prism_quant_spec_uses_wht(so);
    uint32_t o_blk = o_wht_on ? adaptive_wht_block(q_dim, c.wht_block_size) : 1u;
    if (c.attn_output_gate) {
        uint32_t total_q = total_tokens * q_dim;
        uint32_t fused_wht = (o_blk == 128u && (total_q & 127u) == 0u) ? 128u : 1u;
        [enc setComputePipelineState:g_p_mul_sigmoid];
        [enc setBuffer:m.bufAttn offset:0 atIndex:0];
        [enc setBuffer:m.bufAttnGate offset:0 atIndex:1];
        [enc setBytes:&total_q length:sizeof(total_q) atIndex:2];
        [enc setBytes:&fused_wht length:sizeof(fused_wht) atIndex:3];
        if (fused_wht == 128u) {
            [enc dispatchThreadgroups:MTLSizeMake(total_q / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((total_q + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (o_wht_on && fused_wht != 128u && o_blk > 1u) {
            [enc setComputePipelineState:g_p_wht];
            [enc setBuffer:m.bufAttn offset:0 atIndex:0];
            [enc setBytes:&total_q length:sizeof(total_q) atIndex:1];
            [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(total_q / o_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(o_blk >= 64u ? 64u : 32u, 1, 1)];
        }
    } else if (o_wht_on && o_blk > 1u) {
        uint32_t total_n = total_tokens * q_dim;
        [enc setComputePipelineState:g_p_wht];
        [enc setBuffer:m.bufAttn offset:0 atIndex:0];
        [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
        [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(total_n / o_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(o_blk >= 64u ? 64u : 32u, 1, 1)];
    }

    if (lb.attnPostNorm) {
        encode_gemm_quant_batch_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufNorm, 0u, h, q_dim, c.group_size, so, 0u, total_tokens);
        if (use_qwen4_hc) {
            C_NormParams np_post = { h, c.rms_norm_eps, 1u, 0u };
            [enc setComputePipelineState:g_p_rmsnorm];
            [enc setBuffer:m.bufNorm offset:0 atIndex:0];
            [enc setBuffer:lb.attnPostNorm offset:0 atIndex:1];
            [enc setBuffer:m.bufX offset:0 atIndex:2];
            [enc setBytes:&np_post length:sizeof(np_post) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (next_mlp_norm_w && out_mlp_pre_normed &&
                   encode_rmsnorm_add_and_next_norm_dual(
                       enc, m, m.bufNorm, lb.attnPostNorm, m.bufX, next_mlp_norm_w,
                       h, c.rms_norm_eps, 1.0f, 1u, c.wht_block_size, total_tokens,
                       mlp_need_raw, mlp_need_wht, out_mlp_raw, out_mlp_wht)) {
            *out_mlp_pre_normed = 1;
        } else {
            C_NormAddParams nap = { h, c.rms_norm_eps, 1.0f, 1u };
            [enc setComputePipelineState:g_p_rmsnorm_add];
            [enc setBuffer:m.bufNorm offset:0 atIndex:0];
            [enc setBuffer:lb.attnPostNorm offset:0 atIndex:1];
            [enc setBuffer:m.bufX offset:0 atIndex:2];
            [enc setBytes:&nap length:sizeof(nap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        encode_gemm_quant_batch_spec_off(
            enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufX, 0u,
            h, q_dim, c.group_size, so, use_qwen4_hc ? 0u : 1u, total_tokens);
    }
}

static inline void encode_varlen_full_attn_layer(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> in_raw,
    id<MTLBuffer> in_wht,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_kv_end,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    int use_qwen4_hc
) {
    encode_varlen_full_attn_layer_ex(
        enc, m, lb, in_raw, in_wht, total_tokens, num_seqs, max_kv_end, 1u,
        seq_slots, seq_lens, use_qwen4_hc, nil, 0, 0, NULL, NULL, NULL);
}

static inline void encode_varlen_sample_row(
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
        params->rng_seed, m.cfg.vocab_size, params->temperature, params->top_p, params->min_p,
        params->top_k, params->repetition_penalty, params->frequency_penalty,
        params->history_len, eff_mask_words, 0u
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

#endif /* PRISM_HAL_METAL_RUNTIME_PAGED_VARLEN_H */
