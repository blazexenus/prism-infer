#ifndef PRISM_HAL_METAL_QSA_H
#define PRISM_HAL_METAL_QSA_H

#import "metal_runtime_ext.h"
#import "metal_runtime_ext_moe.h"

#define PRISM_QSA_SUB_CHUNK 32u

static inline uint32_t prism_qsa_next_pow2(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p2 = 1u;
    while (p2 < v) {
        if (p2 >= 0x40000000u) return v;
        p2 <<= 1;
    }
    return p2;
}

static inline void prism_qsa_adjust_in_norm_flags(
    PrismMetalLayerBuffers* lb,
    int* io_need_raw,
    int* io_need_wht
) {
    if (!lb.hasQsa) return;
    int qw = prism_quant_spec_uses_wht(lb.qsaQSpec);
    int kw = prism_quant_spec_uses_wht(lb.qsaKSpec);
    *io_need_wht |= (qw || kw);
    *io_need_raw |= (!qw || !kw);
    if (lb.qsaHasWeightsProj) {
        int ww = prism_quant_spec_uses_wht(lb.qsaWeightsSpec);
        *io_need_wht |= ww;
        *io_need_raw |= !ww;
    }
}

static inline PrismMetalQuantSpec prism_qsa_decode_quant_spec(uint32_t packed, uint32_t fallback_mode) {
    PrismMetalQuantSpec spec = { fallback_mode, 0u };
    if (PRISM_METAL_SLOT_IS_SET(packed) || packed != 0u) {
        spec.mode = PRISM_METAL_SLOT_MODE(packed);
        spec.ggml_type = PRISM_METAL_SLOT_GGML_TYPE(packed);
    }
    return spec;
}

static inline int prism_qsa_upload_slot_25(
    const uint8_t* w_ptr,
    const float* s_ptr,
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    PrismMetalQuantSpec spec,
    id<MTLBuffer> __strong * out_w,
    id<MTLBuffer> __strong * out_s
) {
    if (!w_ptr || !prism_quant_spec_valid_25(spec, in_dim)) return 0;
    size_t w_bytes = prism_quant_weight_bytes_spec_25(out_dim, in_dim, spec);
    if (w_bytes == 0u) return 0;
    id<MTLBuffer> wb = prism_mk_buf(w_ptr, w_bytes);
    if (!wb) return 0;
    id<MTLBuffer> sb = nil;
    if (spec.mode != PRISM_METAL_QUANT_GGML) {
        if (!s_ptr) return 0;
        size_t groups = (in_dim + group_size - 1u) / group_size;
        sb = prism_mk_scales_buf(s_ptr, out_dim * groups, spec);
        if (!sb) return 0;
    }
    *out_w = wb;
    *out_s = sb;
    return 1;
}

static inline int prism_qsa_ensure_cap_locked(PrismMetalGraphModel* m, uint32_t required_len) {
    if (!m.hasQsa || required_len > m.cfg.max_seq_len) return 1;
    uint32_t kv_slots = (m.kvSlotCount > 0u) ? m.kvSlotCount : 1u;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (!lb.hasQsa || required_len <= lb.qsaCap) continue;
        uint32_t new_cap = (lb.qsaCap > 0u) ? lb.qsaCap : 4096u;
        while (new_cap < required_len) {
            if (new_cap >= m.cfg.max_seq_len / 2u) { new_cap = m.cfg.max_seq_len; break; }
            new_cap *= 2u;
        }
        if (new_cap > m.cfg.max_seq_len) new_cap = m.cfg.max_seq_len;
        uint32_t ratio = (lb.qsaCompressRatio > 0u) ? lb.qsaCompressRatio : 1u;
        uint32_t new_blk_cap = (new_cap + ratio - 1u) / ratio;
        size_t stride = (size_t)lb.qsaKvHeads * (size_t)lb.qsaHeadDim;
        size_t new_tok_bytes = (size_t)kv_slots * (size_t)new_cap * stride * sizeof(float);
        size_t new_blk_bytes = (size_t)kv_slots * (size_t)new_blk_cap * stride * sizeof(float);
        id<MTLBuffer> ntok = [g_dev newBufferWithLength:new_tok_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> nblk = [g_dev newBufferWithLength:new_blk_bytes options:MTLResourceStorageModeShared];
        if (!ntok || !nblk) return 0;
        memset([ntok contents], 0, new_tok_bytes);
        memset([nblk contents], 0, new_blk_bytes);
        if (lb.qsaTokenKeys && lb.qsaCap > 0u) {
            size_t old_slot_tok = (size_t)lb.qsaCap * stride * sizeof(float);
            size_t new_slot_tok = (size_t)new_cap * stride * sizeof(float);
            size_t old_slot_blk = (size_t)lb.qsaBlockCap * stride * sizeof(float);
            size_t new_slot_blk = (size_t)new_blk_cap * stride * sizeof(float);
            for (uint32_t s = 0u; s < kv_slots; ++s) {
                memcpy((uint8_t*)[ntok contents] + (size_t)s * new_slot_tok,
                       (const uint8_t*)[lb.qsaTokenKeys contents] + (size_t)s * old_slot_tok,
                       old_slot_tok);
                memcpy((uint8_t*)[nblk contents] + (size_t)s * new_slot_blk,
                       (const uint8_t*)[lb.qsaBlockKeys contents] + (size_t)s * old_slot_blk,
                       old_slot_blk);
            }
        }
        lb.qsaTokenKeys = ntok;
        lb.qsaBlockKeys = nblk;
        lb.qsaCap = new_cap;
        lb.qsaBlockCap = new_blk_cap;
    }
    return 1;
}

static inline int prism_qsa_ensure_batch_scratch_locked(
    PrismMetalGraphModel* m,
    uint32_t proj_batch,
    uint32_t sub_batch,
    uint32_t num_blocks,
    uint32_t cand_need,
    uint32_t bit_words_need,
    uint32_t budget_need
) {
    if (proj_batch > m.qsaBatchCap) {
        uint32_t cap = (proj_batch <= 64u) ? 64u : ((proj_batch <= 512u) ? 512u : proj_batch);
        size_t qb = (size_t)cap * (size_t)m.qsaMaxQDim * sizeof(float);
        size_t kb = (size_t)cap * (size_t)m.qsaMaxKvDim * sizeof(float);
        size_t wb = (size_t)cap * (size_t)m.qsaMaxNHeads * sizeof(float);
        id<MTLBuffer> bq = [g_dev newBufferWithLength:(qb ? qb : 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk = [g_dev newBufferWithLength:(kb ? kb : 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [g_dev newBufferWithLength:(wb ? wb : 16u) options:MTLResourceStorageModeShared];
        if (!bq || !bk || !bw) return 0;
        m.bufQsaQ = bq;
        m.bufQsaK = bk;
        m.bufQsaW = bw;
        m.qsaBatchCap = cap;
    }
    uint32_t sub_cap = (sub_batch > m.qsaSelSubCap) ? ((sub_batch <= PRISM_QSA_SUB_CHUNK) ? PRISM_QSA_SUB_CHUNK : sub_batch) : m.qsaSelSubCap;
    uint32_t blk_cap = prism_qsa_next_pow2(num_blocks > 0u ? num_blocks : 1u);
    if (blk_cap < 64u) blk_cap = 64u;
    if (blk_cap < m.qsaSelBlockCap) blk_cap = m.qsaSelBlockCap;
    uint32_t cand_cap = prism_qsa_next_pow2(cand_need > 0u ? cand_need : 1u);
    if (cand_cap < 64u) cand_cap = 64u;
    if (cand_cap < m.qsaSelCandCap) cand_cap = m.qsaSelCandCap;
    uint32_t words_cap = (bit_words_need > m.qsaSelBitWordsCap) ? ((bit_words_need < 64u) ? 64u : bit_words_need) : m.qsaSelBitWordsCap;
    if (words_cap == 0u) words_cap = 64u;
    uint32_t active_cap = (budget_need > m.qsaSelActiveCap) ? budget_need : m.qsaSelActiveCap;
    if (active_cap == 0u) active_cap = 16u;

    if (sub_cap > m.qsaSelSubCap || blk_cap > m.qsaSelBlockCap || cand_cap > m.qsaSelCandCap ||
        words_cap > m.qsaSelBitWordsCap || active_cap > m.qsaSelActiveCap) {
        id<MTLBuffer> bs = [g_dev newBufferWithLength:(size_t)sub_cap * blk_cap * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_dev newBufferWithLength:(size_t)sub_cap * blk_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cp = [g_dev newBufferWithLength:(size_t)sub_cap * cand_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cs = [g_dev newBufferWithLength:(size_t)sub_cap * cand_cap * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [g_dev newBufferWithLength:(size_t)sub_cap * words_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ai = [g_dev newBufferWithLength:(size_t)sub_cap * active_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ac = [g_dev newBufferWithLength:(size_t)sub_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!bs || !bo || !cp || !cs || !sb || !ai || !ac) return 0;
        m.bufQsaBlockScores = bs;
        m.bufQsaBlockOrder = bo;
        m.bufQsaCandPos = cp;
        m.bufQsaCandScore = cs;
        m.bufQsaSelectedBits = sb;
        m.bufQsaActiveIdx = ai;
        m.bufQsaActiveCnt = ac;
        m.qsaSelSubCap = sub_cap;
        m.qsaSelBlockCap = blk_cap;
        m.qsaSelCandCap = cand_cap;
        m.qsaSelBitWordsCap = words_cap;
        m.qsaSelActiveCap = active_cap;
    }
    return 1;
}

static inline int prism_qsa_attach_layer_locked(PrismMetalGraphModel* m, const PrismQsaLayerDesc* d) {
    if (!m || !d || d->layer_idx >= m.cfg.num_layers || d->hidden_size != m.cfg.hidden_size ||
        d->n_heads == 0u || d->kv_heads == 0u || d->head_dim == 0u || !isfinite(d->eps) || d->eps <= 0.0f) {
        return -1;
    }
    PrismMetalLayerBuffers* lb = m.layers[d->layer_idx];
    if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN) return -1;

    uint32_t q_out = d->n_heads * d->head_dim;
    uint32_t k_out = d->kv_heads * d->head_dim;
    PrismMetalQuantSpec sq = prism_qsa_decode_quant_spec(d->q_quant_slot, m.cfg.quant_mode);
    PrismMetalQuantSpec sk = prism_qsa_decode_quant_spec(d->k_quant_slot, m.cfg.quant_mode);
    id<MTLBuffer> qw = nil, qs = nil, kw = nil, ks = nil;
    if (!prism_qsa_upload_slot_25(d->q_w, d->q_s, q_out, d->hidden_size, m.cfg.group_size, sq, &qw, &qs) ||
        !prism_qsa_upload_slot_25(d->k_w, d->k_s, k_out, d->hidden_size, m.cfg.group_size, sk, &kw, &ks)) {
        return -1;
    }
    id<MTLBuffer> ww = nil, ws = nil;
    PrismMetalQuantSpec sw = { m.cfg.quant_mode, 0u };
    if (d->has_weights_proj != 0u) {
        if (!d->weights_w) return -1;
        sw = prism_qsa_decode_quant_spec(d->weights_quant_slot, m.cfg.quant_mode);
        if (!prism_qsa_upload_slot_25(d->weights_w, d->weights_s, d->n_heads, d->hidden_size, m.cfg.group_size, sw, &ww, &ws)) {
            return -1;
        }
    }
    id<MTLBuffer> qn = nil, knw = nil, knb = nil;
    if (d->q_norm && d->q_norm_len > 0u) {
        if (d->q_norm_len != d->head_dim && d->q_norm_len != q_out) return -1;
        qn = prism_mk_buf(d->q_norm, (size_t)d->q_norm_len * sizeof(float));
        if (!qn) return -1;
    }
    if (d->k_norm_weight && d->k_norm_weight_len > 0u) {
        if (d->k_norm_weight_len != d->head_dim && d->k_norm_weight_len != k_out) return -1;
        knw = prism_mk_buf(d->k_norm_weight, (size_t)d->k_norm_weight_len * sizeof(float));
        if (!knw) return -1;
    }
    if (d->k_norm_bias && d->k_norm_bias_len > 0u) {
        if (d->k_norm_bias_len != d->head_dim && d->k_norm_bias_len != k_out) return -1;
        knb = prism_mk_buf(d->k_norm_bias, (size_t)d->k_norm_bias_len * sizeof(float));
        if (!knb) return -1;
    }

    uint32_t ratio = (d->compress_ratio > 0u) ? d->compress_ratio : 1u;
    uint32_t init_cap = (lb.kvCap > 0u) ? lb.kvCap : m.cfg.max_seq_len;
    if (init_cap > m.cfg.max_seq_len) init_cap = m.cfg.max_seq_len;
    if (init_cap == 0u) init_cap = 1u;
    uint32_t blk_cap = (init_cap + ratio - 1u) / ratio;
    uint32_t kv_slots = (m.kvSlotCount > 0u) ? m.kvSlotCount : 1u;
    size_t tok_bytes = (size_t)kv_slots * (size_t)init_cap * (size_t)k_out * sizeof(float);
    size_t blk_bytes = (size_t)kv_slots * (size_t)blk_cap * (size_t)k_out * sizeof(float);
    id<MTLBuffer> tkeys = [g_dev newBufferWithLength:tok_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bkeys = [g_dev newBufferWithLength:blk_bytes options:MTLResourceStorageModeShared];
    if (!tkeys || !bkeys) return -1;
    memset([tkeys contents], 0, tok_bytes);
    memset([bkeys contents], 0, blk_bytes);

    lb.hasQsa = YES;
    lb.qsaNHeads = d->n_heads;
    lb.qsaKvHeads = d->kv_heads;
    lb.qsaHeadDim = d->head_dim;
    lb.qsaBudget = d->budget;
    lb.qsaCompressRatio = ratio;
    lb.qsaEps = d->eps;
    lb.qsaQW = qw; lb.qsaQS = qs; lb.qsaQSpec = sq;
    lb.qsaKW = kw; lb.qsaKS = ks; lb.qsaKSpec = sk;
    lb.qsaWeightsW = ww; lb.qsaWeightsS = ws; lb.qsaWeightsSpec = sw;
    lb.qsaHasWeightsProj = ww ? 1u : 0u;
    lb.qsaQNorm = qn; lb.qsaQNormLen = (qn ? d->q_norm_len : 0u);
    lb.qsaKNormW = knw; lb.qsaKNormWLen = (knw ? d->k_norm_weight_len : 0u);
    lb.qsaKNormB = knb; lb.qsaKNormBLen = (knb ? d->k_norm_bias_len : 0u);
    lb.qsaCap = init_cap;
    lb.qsaBlockCap = blk_cap;
    lb.qsaTokenKeys = tkeys;
    lb.qsaBlockKeys = bkeys;
    for (uint32_t s = 0u; s < PRISM_MAX_KV_SLOTS; ++s) [lb setQsaSeqLen:0u forSlot:s];

    m.hasQsa = YES;
    if (q_out > m.qsaMaxQDim) m.qsaMaxQDim = q_out;
    if (k_out > m.qsaMaxKvDim) m.qsaMaxKvDim = k_out;
    if (d->n_heads > m.qsaMaxNHeads) m.qsaMaxNHeads = d->n_heads;
    if (d->budget > m.qsaMaxBudget) m.qsaMaxBudget = d->budget;
    if (ratio > m.qsaMaxCompressRatio) m.qsaMaxCompressRatio = ratio;
    return 0;
}

static inline void prism_qsa_reset_slot_locked(PrismMetalLayerBuffers* lb, uint32_t slot_idx, int secure_zero) {
    if (!lb.hasQsa) return;
    [lb setQsaSeqLen:0u forSlot:slot_idx];
    if (!secure_zero) return;
    size_t stride = (size_t)lb.qsaKvHeads * (size_t)lb.qsaHeadDim;
    size_t tok_slot_bytes = (size_t)lb.qsaCap * stride * sizeof(float);
    size_t blk_slot_bytes = (size_t)lb.qsaBlockCap * stride * sizeof(float);
    if (lb.qsaTokenKeys && ((size_t)slot_idx + 1u) * tok_slot_bytes <= [lb.qsaTokenKeys length]) {
        memset((uint8_t*)[lb.qsaTokenKeys contents] + (size_t)slot_idx * tok_slot_bytes, 0, tok_slot_bytes);
    }
    if (lb.qsaBlockKeys && ((size_t)slot_idx + 1u) * blk_slot_bytes <= [lb.qsaBlockKeys length]) {
        memset((uint8_t*)[lb.qsaBlockKeys contents] + (size_t)slot_idx * blk_slot_bytes, 0, blk_slot_bytes);
    }
}

static inline int prism_qsa_shadow_capture_locked(PrismMetalLayerBuffers* lb, uint32_t slot_idx) {
    if (!lb.hasQsa) return 0;
    size_t stride = (size_t)lb.qsaKvHeads * (size_t)lb.qsaHeadDim;
    size_t tok_bytes = (size_t)lb.qsaCap * stride * sizeof(float);
    size_t blk_bytes = (size_t)lb.qsaBlockCap * stride * sizeof(float);
    if (!lb.qsaTokenKeysShadow || [lb.qsaTokenKeysShadow length] != tok_bytes) {
        lb.qsaTokenKeysShadow = [g_dev newBufferWithLength:tok_bytes options:MTLResourceStorageModeShared];
        if (!lb.qsaTokenKeysShadow) return -1;
    }
    if (!lb.qsaBlockKeysShadow || [lb.qsaBlockKeysShadow length] != blk_bytes) {
        lb.qsaBlockKeysShadow = [g_dev newBufferWithLength:blk_bytes options:MTLResourceStorageModeShared];
        if (!lb.qsaBlockKeysShadow) return -1;
    }
    uint32_t sl = [lb qsaSeqLenForSlot:slot_idx];
    uint32_t copy_tok = (sl < lb.qsaCap) ? sl : lb.qsaCap;
    uint32_t ratio = (lb.qsaCompressRatio > 0u) ? lb.qsaCompressRatio : 1u;
    uint32_t copy_blk = (copy_tok > 0u) ? ((copy_tok + ratio - 1u) / ratio) : 0u;
    if (copy_blk > lb.qsaBlockCap) copy_blk = lb.qsaBlockCap;
    if (copy_tok > 0u) {
        memcpy([lb.qsaTokenKeysShadow contents],
               (const uint8_t*)[lb.qsaTokenKeys contents] + (size_t)slot_idx * tok_bytes,
               (size_t)copy_tok * stride * sizeof(float));
    }
    if (copy_blk > 0u) {
        memcpy([lb.qsaBlockKeysShadow contents],
               (const uint8_t*)[lb.qsaBlockKeys contents] + (size_t)slot_idx * blk_bytes,
               (size_t)copy_blk * stride * sizeof(float));
    }
    lb.qsaSeqLenShadow = sl;
    lb.qsaShadowSlot = slot_idx;
    return 0;
}

static inline int prism_qsa_shadow_rollback_locked(PrismMetalLayerBuffers* lb, uint32_t slot_idx) {
    if (!lb.hasQsa) return 0;
    if (lb.qsaShadowSlot != slot_idx || !lb.qsaTokenKeysShadow || !lb.qsaBlockKeysShadow) return -1;
    size_t stride = (size_t)lb.qsaKvHeads * (size_t)lb.qsaHeadDim;
    size_t tok_bytes = (size_t)lb.qsaCap * stride * sizeof(float);
    size_t blk_bytes = (size_t)lb.qsaBlockCap * stride * sizeof(float);
    uint32_t sl = lb.qsaSeqLenShadow;
    uint32_t copy_tok = (sl < lb.qsaCap) ? sl : lb.qsaCap;
    uint32_t ratio = (lb.qsaCompressRatio > 0u) ? lb.qsaCompressRatio : 1u;
    uint32_t copy_blk = (copy_tok > 0u) ? ((copy_tok + ratio - 1u) / ratio) : 0u;
    if (copy_blk > lb.qsaBlockCap) copy_blk = lb.qsaBlockCap;
    if (copy_tok > 0u && [lb.qsaTokenKeysShadow length] >= (size_t)copy_tok * stride * sizeof(float)) {
        memcpy((uint8_t*)[lb.qsaTokenKeys contents] + (size_t)slot_idx * tok_bytes,
               [lb.qsaTokenKeysShadow contents],
               (size_t)copy_tok * stride * sizeof(float));
    }
    if (copy_blk > 0u && [lb.qsaBlockKeysShadow length] >= (size_t)copy_blk * stride * sizeof(float)) {
        memcpy((uint8_t*)[lb.qsaBlockKeys contents] + (size_t)slot_idx * blk_bytes,
               [lb.qsaBlockKeysShadow contents],
               (size_t)copy_blk * stride * sizeof(float));
    }
    [lb setQsaSeqLen:sl forSlot:slot_idx];
    return 0;
}

static inline int prism_qsa_encode_attention(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    PrismMetalLayerBuffers* kv_lb,
    id<MTLBuffer> in_raw,
    id<MTLBuffer> in_wht,
    id<MTLBuffer> q_buf_used,
    uint32_t q_stride,
    uint32_t start_pos,
    uint32_t batch_size
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t end_pos = start_pos + batch_size;
    uint32_t ratio = (lb.qsaCompressRatio > 0u) ? lb.qsaCompressRatio : 1u;
    uint32_t max_blocks = (end_pos + ratio - 1u) / ratio;
    uint32_t budget = lb.qsaBudget;
    uint32_t need_sub = (batch_size < PRISM_QSA_SUB_CHUNK) ? batch_size : PRISM_QSA_SUB_CHUNK;
    uint32_t bit_words = (end_pos + 31u) / 32u;
    if (!prism_qsa_ensure_batch_scratch_locked(
            m, batch_size, need_sub, max_blocks, budget + ratio, bit_words, budget > 0u ? budget : 16u)) {
        m.encodeError = YES;
        return -1;
    }

    uint32_t qsa_k_dim = lb.qsaKvHeads * lb.qsaHeadDim;
    uint32_t qsa_q_dim = lb.qsaNHeads * lb.qsaHeadDim;
    id<MTLBuffer> k_in = prism_quant_spec_uses_wht(lb.qsaKSpec) ? in_wht : in_raw;
    encode_gemm_quant_batch_spec_off(
        enc, m, k_in, 0u, lb.qsaKW, lb.qsaKS, nil, m.bufQsaK, 0u,
        qsa_k_dim, h, c.group_size, lb.qsaKSpec, 0u, batch_size);

    uint32_t slot = m.activeKvSlot;
    uint32_t slot_tok_base = slot * lb.qsaCap;
    uint32_t slot_blk_base = slot * lb.qsaBlockCap;
    C_QsaKAppendP kap = {
        lb.qsaKvHeads, lb.qsaHeadDim, ratio, start_pos, batch_size,
        lb.qsaCap, lb.qsaBlockCap, lb.qsaKNormWLen, lb.qsaKNormBLen,
        lb.qsaEps, slot_tok_base, slot_blk_base,
        (lb.qsaKNormW != nil) ? 1u : 0u,
        (lb.qsaKNormW != nil && lb.qsaKNormB != nil) ? 1u : 0u
    };
    [enc setComputePipelineState:g_p_qsa_k_append];
    [enc setBuffer:m.bufQsaK offset:0 atIndex:0];
    [enc setBuffer:(lb.qsaKNormW ?: m.dummyBias) offset:0 atIndex:1];
    [enc setBuffer:(lb.qsaKNormB ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:lb.qsaTokenKeys offset:0 atIndex:3];
    [enc setBytes:&kap length:sizeof(kap) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(lb.qsaKvHeads, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    uint32_t first_blk = start_pos / ratio;
    uint32_t last_blk = (end_pos - 1u) / ratio;
    uint32_t touched_blks = last_blk - first_blk + 1u;
    C_QsaBlockMeanP bmp = {
        lb.qsaKvHeads, lb.qsaHeadDim, ratio, first_blk, end_pos, slot_tok_base, slot_blk_base
    };
    [enc setComputePipelineState:g_p_qsa_block_mean];
    [enc setBuffer:lb.qsaTokenKeys offset:0 atIndex:0];
    [enc setBuffer:lb.qsaBlockKeys offset:0 atIndex:1];
    [enc setBytes:&bmp length:sizeof(bmp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(touched_blks, lb.qsaKvHeads, 1)
        threadsPerThreadgroup:MTLSizeMake(lb.qsaHeadDim < 64u ? lb.qsaHeadDim : 64u, 1, 1)];

    [lb setQsaSeqLen:end_pos forSlot:slot];

    uint32_t l_head_dim = lb.headDim;
    uint32_t l_kv_heads = kv_lb.numKvHeads;
    float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
    uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;

    /* Fast exact dense path when entire chunk has effective_len <= budget or budget == 0. */
    if (budget == 0u || end_pos <= budget) {
        if (batch_size == 1u && lb.slidingWindow == 0u && end_pos > 256u && m.bufFdPartO) {
            uint32_t num_splits = (end_pos >= 16384u) ? 64u : ((end_pos >= 4096u) ? 32u : ((end_pos >= 1024u) ? 16u : 8u));
            C_AttnParams ap = {
                c.num_q_heads, l_kv_heads, l_head_dim, end_pos, c.max_seq_len,
                0u, attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap, num_splits,
                m.kvDtype, slot * kv_lb.kvCap, 0u, 0u, has_sinks
            };
            [enc setComputePipelineState:g_p_fd_split];
            [enc setBuffer:q_buf_used offset:0 atIndex:0];
            [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
            [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
            [enc setBuffer:kv_lb.kScale offset:0 atIndex:3];
            [enc setBuffer:kv_lb.vScale offset:0 atIndex:4];
            [enc setBuffer:m.bufFdPartO offset:0 atIndex:5];
            [enc setBuffer:m.bufFdPartM offset:0 atIndex:6];
            [enc setBuffer:m.bufFdPartL offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:g_p_fd_reduce];
            [enc setBuffer:m.bufFdPartO offset:0 atIndex:0];
            [enc setBuffer:m.bufFdPartM offset:0 atIndex:1];
            [enc setBuffer:m.bufFdPartL offset:0 atIndex:2];
            [enc setBuffer:m.bufAttn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            C_AttnParams ap = {
                c.num_q_heads, l_kv_heads, l_head_dim, start_pos + 1u, c.max_seq_len,
                lb.slidingWindow, attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap, 1u,
                m.kvDtype, slot * kv_lb.kvCap, 0u, 0u, has_sinks
            };
            [enc setComputePipelineState:g_p_attn];
            [enc setBuffer:q_buf_used offset:0 atIndex:0];
            [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
            [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
            [enc setBuffer:m.bufAttn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc setBuffer:kv_lb.kScale offset:0 atIndex:5];
            [enc setBuffer:kv_lb.vScale offset:0 atIndex:6];
            [enc setBuffer:m.dummyBias offset:0 atIndex:7];
            [enc setBuffer:m.dummyBias offset:0 atIndex:8];
            [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return 0;
    }

    id<MTLBuffer> q_in = prism_quant_spec_uses_wht(lb.qsaQSpec) ? in_wht : in_raw;
    encode_gemm_quant_batch_spec_off(
        enc, m, q_in, 0u, lb.qsaQW, lb.qsaQS, nil, m.bufQsaQ, 0u,
        qsa_q_dim, h, c.group_size, lb.qsaQSpec, 0u, batch_size);
    if (lb.qsaHasWeightsProj && lb.qsaWeightsW) {
        id<MTLBuffer> w_in = prism_quant_spec_uses_wht(lb.qsaWeightsSpec) ? in_wht : in_raw;
        encode_gemm_quant_batch_spec_off(
            enc, m, w_in, 0u, lb.qsaWeightsW, lb.qsaWeightsS, nil, m.bufQsaW, 0u,
            lb.qsaNHeads, h, c.group_size, lb.qsaWeightsSpec, 0u, batch_size);
    }

    for (uint32_t sub = 0u; sub < batch_size; sub += PRISM_QSA_SUB_CHUNK) {
        uint32_t sub_cnt = batch_size - sub;
        if (sub_cnt > PRISM_QSA_SUB_CHUNK) sub_cnt = PRISM_QSA_SUB_CHUNK;
        C_QsaSelectP sp = {
            lb.qsaNHeads, lb.qsaKvHeads, lb.qsaHeadDim, budget, ratio,
            start_pos, sub, sub_cnt, end_pos, lb.slidingWindow,
            lb.qsaEps, lb.qsaQNormLen, lb.qsaHasWeightsProj,
            slot_tok_base, slot_blk_base,
            m.qsaSelBlockCap, m.qsaSelCandCap, m.qsaSelBitWordsCap, m.qsaSelActiveCap
        };
        [enc setComputePipelineState:g_p_qsa_select];
        [enc setBuffer:m.bufQsaQ offset:0 atIndex:0];
        [enc setBuffer:m.bufQsaW offset:0 atIndex:1];
        [enc setBuffer:(lb.qsaQNorm ?: m.dummyBias) offset:0 atIndex:2];
        [enc setBuffer:lb.qsaTokenKeys offset:0 atIndex:3];
        [enc setBuffer:lb.qsaBlockKeys offset:0 atIndex:4];
        [enc setBuffer:m.bufQsaActiveIdx offset:0 atIndex:5];
        [enc setBuffer:m.bufQsaActiveCnt offset:0 atIndex:6];
        [enc setBuffer:m.bufQsaBlockScores offset:0 atIndex:7];
        [enc setBuffer:m.bufQsaBlockOrder offset:0 atIndex:8];
        [enc setBuffer:m.bufQsaCandPos offset:0 atIndex:9];
        [enc setBuffer:m.bufQsaCandScore offset:0 atIndex:10];
        [enc setBuffer:m.bufQsaSelectedBits offset:0 atIndex:11];
        [enc setBytes:&sp length:sizeof(sp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(sub_cnt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        C_QsaSparseAttnP sap = {
            c.num_q_heads, l_kv_heads, l_head_dim,
            start_pos, sub, end_pos, lb.slidingWindow,
            attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap,
            m.kvDtype, slot * kv_lb.kvCap, has_sinks, m.qsaSelActiveCap
        };
        [enc setComputePipelineState:g_p_qsa_sparse_attn];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
        [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
        [enc setBuffer:m.bufAttn offset:0 atIndex:3];
        [enc setBuffer:m.bufQsaActiveIdx offset:0 atIndex:4];
        [enc setBuffer:m.bufQsaActiveCnt offset:0 atIndex:5];
        [enc setBytes:&sap length:sizeof(sap) atIndex:6];
        [enc setBuffer:kv_lb.kScale offset:0 atIndex:7];
        [enc setBuffer:kv_lb.vScale offset:0 atIndex:8];
        [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, sub_cnt, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 0;
}


static inline int prism_qsa_encode_varlen_decode_attention(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    PrismMetalLayerBuffers* kv_lb,
    id<MTLBuffer> in_raw,
    id<MTLBuffer> in_wht,
    id<MTLBuffer> q_buf_used,
    uint32_t q_stride,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_kv_end,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    uint32_t use_paged,
    uint32_t bs,
    uint32_t bshift,
    uint32_t bmask,
    uint32_t nphys,
    id<MTLBuffer> k_cache,
    id<MTLBuffer> v_cache,
    id<MTLBuffer> k_scale,
    id<MTLBuffer> v_scale
) {
    if (!g_p_qsa_k_append_varlen || !g_p_qsa_block_mean_varlen ||
        !g_p_qsa_select_varlen || !g_p_qsa_sparse_attn_varlen) {
        m.encodeError = YES;
        return -1;
    }
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t ratio = (lb.qsaCompressRatio > 0u) ? lb.qsaCompressRatio : 1u;
    uint32_t max_blocks = (max_kv_end + ratio - 1u) / ratio;
    uint32_t budget = lb.qsaBudget;
    uint32_t need_sub = (total_tokens < PRISM_QSA_SUB_CHUNK) ? total_tokens : PRISM_QSA_SUB_CHUNK;
    uint32_t bit_words = (max_kv_end + 31u) / 32u;
    if (!prism_qsa_ensure_batch_scratch_locked(
            m, total_tokens, need_sub, max_blocks, budget + ratio, bit_words, budget > 0u ? budget : 16u)) {
        m.encodeError = YES;
        return -1;
    }

    uint32_t qsa_k_dim = lb.qsaKvHeads * lb.qsaHeadDim;
    uint32_t qsa_q_dim = lb.qsaNHeads * lb.qsaHeadDim;
    id<MTLBuffer> k_in = prism_quant_spec_uses_wht(lb.qsaKSpec) ? in_wht : in_raw;
    encode_gemm_quant_batch_spec_off(
        enc, m, k_in, 0u, lb.qsaKW, lb.qsaKS, nil, m.bufQsaK, 0u,
        qsa_k_dim, h, c.group_size, lb.qsaKSpec, 0u, total_tokens);

    C_QsaVarlenKAppendP kap = {
        lb.qsaKvHeads, lb.qsaHeadDim, lb.qsaCap, lb.qsaKNormWLen, lb.qsaKNormBLen,
        lb.qsaEps, (lb.qsaKNormW != nil) ? 1u : 0u,
        (lb.qsaKNormW != nil && lb.qsaKNormB != nil) ? 1u : 0u
    };
    [enc setComputePipelineState:g_p_qsa_k_append_varlen];
    [enc setBuffer:m.bufQsaK offset:0 atIndex:0];
    [enc setBuffer:(lb.qsaKNormW ?: m.dummyBias) offset:0 atIndex:1];
    [enc setBuffer:(lb.qsaKNormB ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:lb.qsaTokenKeys offset:0 atIndex:3];
    [enc setBytes:&kap length:sizeof(kap) atIndex:4];
    [enc setBuffer:m.bufVarlenPos offset:0 atIndex:5];
    [enc setBuffer:m.bufVarlenSeqIdx offset:0 atIndex:6];
    [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(lb.qsaKvHeads, total_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    C_QsaVarlenBlockMeanP bmp = {
        lb.qsaKvHeads, lb.qsaHeadDim, ratio, lb.qsaCap, lb.qsaBlockCap
    };
    [enc setComputePipelineState:g_p_qsa_block_mean_varlen];
    [enc setBuffer:lb.qsaTokenKeys offset:0 atIndex:0];
    [enc setBuffer:lb.qsaBlockKeys offset:0 atIndex:1];
    [enc setBytes:&bmp length:sizeof(bmp) atIndex:2];
    [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:3];
    [enc setBuffer:m.bufVarlenSeqLens offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_seqs, lb.qsaKvHeads, 1)
        threadsPerThreadgroup:MTLSizeMake(lb.qsaHeadDim < 64u ? lb.qsaHeadDim : 64u, 1, 1)];

    if (seq_slots && seq_lens) {
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            [lb setQsaSeqLen:seq_lens[s] forSlot:seq_slots[s]];
        }
    }

    if (budget == 0u || max_kv_end <= budget) {
        return 0;
    }

    id<MTLBuffer> q_in = prism_quant_spec_uses_wht(lb.qsaQSpec) ? in_wht : in_raw;
    encode_gemm_quant_batch_spec_off(
        enc, m, q_in, 0u, lb.qsaQW, lb.qsaQS, nil, m.bufQsaQ, 0u,
        qsa_q_dim, h, c.group_size, lb.qsaQSpec, 0u, total_tokens);
    if (lb.qsaHasWeightsProj && lb.qsaWeightsW) {
        id<MTLBuffer> w_in = prism_quant_spec_uses_wht(lb.qsaWeightsSpec) ? in_wht : in_raw;
        encode_gemm_quant_batch_spec_off(
            enc, m, w_in, 0u, lb.qsaWeightsW, lb.qsaWeightsS, nil, m.bufQsaW, 0u,
            lb.qsaNHeads, h, c.group_size, lb.qsaWeightsSpec, 0u, total_tokens);
    }

    uint32_t l_head_dim = lb.headDim;
    uint32_t l_kv_heads = kv_lb.numKvHeads;
    float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
    uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;

    for (uint32_t sub = 0u; sub < total_tokens; sub += PRISM_QSA_SUB_CHUNK) {
        uint32_t sub_cnt = total_tokens - sub;
        if (sub_cnt > PRISM_QSA_SUB_CHUNK) sub_cnt = PRISM_QSA_SUB_CHUNK;
        C_QsaVarlenSelectP sp = {
            lb.qsaNHeads, lb.qsaKvHeads, lb.qsaHeadDim, budget, ratio,
            sub, sub_cnt, lb.slidingWindow,
            lb.qsaEps, lb.qsaQNormLen, lb.qsaHasWeightsProj,
            lb.qsaCap, lb.qsaBlockCap,
            m.qsaSelBlockCap, m.qsaSelCandCap, m.qsaSelBitWordsCap, m.qsaSelActiveCap
        };
        [enc setComputePipelineState:g_p_qsa_select_varlen];
        [enc setBuffer:m.bufQsaQ offset:0 atIndex:0];
        [enc setBuffer:m.bufQsaW offset:0 atIndex:1];
        [enc setBuffer:(lb.qsaQNorm ?: m.dummyBias) offset:0 atIndex:2];
        [enc setBuffer:lb.qsaTokenKeys offset:0 atIndex:3];
        [enc setBuffer:lb.qsaBlockKeys offset:0 atIndex:4];
        [enc setBuffer:m.bufQsaActiveIdx offset:0 atIndex:5];
        [enc setBuffer:m.bufQsaActiveCnt offset:0 atIndex:6];
        [enc setBuffer:m.bufQsaBlockScores offset:0 atIndex:7];
        [enc setBuffer:m.bufQsaBlockOrder offset:0 atIndex:8];
        [enc setBuffer:m.bufQsaCandPos offset:0 atIndex:9];
        [enc setBuffer:m.bufQsaCandScore offset:0 atIndex:10];
        [enc setBuffer:m.bufQsaSelectedBits offset:0 atIndex:11];
        [enc setBytes:&sp length:sizeof(sp) atIndex:12];
        [enc setBuffer:m.bufVarlenPos offset:0 atIndex:13];
        [enc setBuffer:m.bufVarlenSeqIdx offset:0 atIndex:14];
        [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:15];
        [enc setBuffer:m.bufVarlenSeqLens offset:0 atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(sub_cnt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        C_QsaVarlenSparseAttnP sap = {
            c.num_q_heads, l_kv_heads, l_head_dim,
            sub, lb.slidingWindow,
            attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap,
            m.kvDtype, has_sinks, m.qsaSelActiveCap,
            use_paged, bs, bshift, bmask, nphys
        };
        [enc setComputePipelineState:g_p_qsa_sparse_attn_varlen];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:k_cache offset:0 atIndex:1];
        [enc setBuffer:v_cache offset:0 atIndex:2];
        [enc setBuffer:m.bufAttn offset:0 atIndex:3];
        [enc setBuffer:m.bufQsaActiveIdx offset:0 atIndex:4];
        [enc setBuffer:m.bufQsaActiveCnt offset:0 atIndex:5];
        [enc setBytes:&sap length:sizeof(sap) atIndex:6];
        [enc setBuffer:k_scale offset:0 atIndex:7];
        [enc setBuffer:v_scale offset:0 atIndex:8];
        [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
        [enc setBuffer:m.bufVarlenPos offset:0 atIndex:10];
        [enc setBuffer:m.bufVarlenSeqIdx offset:0 atIndex:11];
        [enc setBuffer:m.bufVarlenSeqSlots offset:0 atIndex:12];
        [enc setBuffer:m.bufVarlenSeqLens offset:0 atIndex:13];
        [enc setBuffer:m.bufVarlenSeqBtOff offset:0 atIndex:14];
        [enc setBuffer:m.bufVarlenSeqNumBlks offset:0 atIndex:15];
        [enc setBuffer:m.bufVarlenBlockTables offset:0 atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, sub_cnt, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return 1;
}

#endif /* PRISM_HAL_METAL_QSA_H */
