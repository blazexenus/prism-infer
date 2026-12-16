#ifndef PRISM_HAL_METAL_QUANT_DESC_H
#define PRISM_HAL_METAL_QUANT_DESC_H

#include "metal_common.h"

static inline uint32_t prism_ggml_block_elems(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0u:  /* F32 */
        case 1u:  /* F16 */
        case 30u: /* BF16 */
            return 1u;
        case 2u:  /* Q4_0 */
        case 6u:  /* Q5_0 */
        case 7u:  /* Q5_1 */
        case 8u:  /* Q8_0 */
        case 20u: /* IQ4_NL */
        case 39u: /* MXFP4 */
            return 32u;
        case 11u: /* Q3_K */
        case 12u: /* Q4_K */
        case 13u: /* Q5_K */
        case 14u: /* Q6_K */
        case 23u: /* IQ4_XS */
            return 256u;
        default:
            return 0u;
    }
}

static inline uint32_t prism_ggml_block_bytes(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0u: return 4u;
        case 1u:
        case 30u: return 2u;
        case 2u:
        case 20u: return 18u;
        case 6u: return 22u;
        case 7u: return 24u;
        case 8u: return 34u;
        case 11u: return 110u;
        case 12u: return 144u;
        case 13u: return 176u;
        case 14u: return 210u;
        case 23u: return 136u;
        case 39u: return 17u;
        default: return 0u;
    }
}

static inline int prism_quant_spec_valid(PrismMetalQuantSpec spec, size_t in_dim) {
    if (spec.mode > PRISM_METAL_QUANT_GGML || in_dim == 0u) return 0;
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        uint32_t be = prism_ggml_block_elems(spec.ggml_type);
        if (be == 0u || (in_dim % be) != 0u) return 0;
    }
    return 1;
}

static inline int prism_quant_spec_eq(PrismMetalQuantSpec a, PrismMetalQuantSpec b) {
    return a.mode == b.mode && a.ggml_type == b.ggml_type;
}

static inline int prism_quant_spec_uses_wht(PrismMetalQuantSpec spec) {
    return spec.mode == PRISM_METAL_QUANT_W8 || spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128;
}

static inline int prism_quant_spec_uses_f16_scales(PrismMetalQuantSpec spec) {
    return spec.mode == PRISM_METAL_QUANT_W8 || spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128;
}

static inline size_t prism_quant_row_bytes(size_t in_dim, PrismMetalQuantSpec spec) {
    switch (spec.mode) {
        case PRISM_METAL_QUANT_W4_HADAMARD_128:
        case PRISM_METAL_QUANT_NVFP4_E2M1:
            return (in_dim + 1u) / 2u;
        case PRISM_METAL_QUANT_W8:
        case PRISM_METAL_QUANT_FP8_E4M3:
        case PRISM_METAL_QUANT_FP8_UE8M0:
            return in_dim;
        case PRISM_METAL_QUANT_GGML: {
            uint32_t be = prism_ggml_block_elems(spec.ggml_type);
            uint32_t bb = prism_ggml_block_bytes(spec.ggml_type);
            if (be == 0u || bb == 0u || (in_dim % be) != 0u) return 0u;
            return (in_dim / be) * bb;
        }
        default:
            return 0u;
    }
}

static inline size_t prism_quant_weight_bytes_spec(size_t out_dim, size_t in_dim, PrismMetalQuantSpec spec) {
    size_t rb = prism_quant_row_bytes(in_dim, spec);
    if (rb == 0u || out_dim == 0u) return 0u;
    return out_dim * rb;
}

static inline PrismMetalQuantSpec prism_resolve_slot_quant(
    const PrismMetalLayerDesc* d,
    uint32_t slot,
    uint32_t default_quant_mode
) {
    PrismMetalQuantSpec spec = { default_quant_mode, 0u };
    uint32_t packed = d->slot_quant_types[slot];
    if (PRISM_METAL_SLOT_IS_SET(packed) || packed != 0u) {
        spec.mode = PRISM_METAL_SLOT_MODE(packed);
        spec.ggml_type = PRISM_METAL_SLOT_GGML_TYPE(packed);
        return spec;
    }
    uint32_t code = (d->weight_quant_mask >> (slot * 2u)) & 0x3u;
    if (code == 1u) spec.mode = PRISM_METAL_QUANT_W8;
    else if (code == 2u) spec.mode = PRISM_METAL_QUANT_W4_HADAMARD_128;
    return spec;
}

static inline PrismMetalQuantSpec prism_resolve_lm_head_quant(
    uint32_t lm_head_quant_mode,
    uint32_t lm_head_ggml_type
) {
    PrismMetalQuantSpec spec = { 0u, 0u };
    if (PRISM_METAL_SLOT_IS_SET(lm_head_quant_mode)) {
        spec.mode = PRISM_METAL_SLOT_MODE(lm_head_quant_mode);
        spec.ggml_type = PRISM_METAL_SLOT_GGML_TYPE(lm_head_quant_mode);
        if (spec.mode == PRISM_METAL_QUANT_GGML && spec.ggml_type == 0u) {
            spec.ggml_type = lm_head_ggml_type;
        }
        return spec;
    }
    spec.mode = lm_head_quant_mode & 0xFFu;
    spec.ggml_type = (spec.mode == PRISM_METAL_QUANT_GGML) ? lm_head_ggml_type : 0u;
    return spec;
}

static inline void prism_resolve_moe_quants(
    const PrismMetalLayerDesc* d,
    PrismMetalQuantSpec* out_gu,
    PrismMetalQuantSpec* out_dn
) {
    PrismMetalQuantSpec gu = { 0u, 0u };
    if (d->moe_quant_mode != 0u) {
        gu.mode = PRISM_METAL_SLOT_MODE(d->moe_quant_mode);
        gu.ggml_type = PRISM_METAL_SLOT_GGML_TYPE(d->moe_quant_mode);
        if (gu.mode == PRISM_METAL_QUANT_GGML && gu.ggml_type == 0u && d->moe_ggml_type != 0u) {
            gu.ggml_type = d->moe_ggml_type;
        }
    } else {
        gu.mode = d->moe_is_w4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8;
    }
    PrismMetalQuantSpec dn = gu;
    if (d->moe_down_quant_type != 0u) {
        dn.mode = PRISM_METAL_SLOT_MODE(d->moe_down_quant_type);
        dn.ggml_type = PRISM_METAL_SLOT_GGML_TYPE(d->moe_down_quant_type);
    }
    *out_gu = gu;
    *out_dn = dn;
}

static inline id<MTLBuffer> prism_mk_buf(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0u) return nil;
    return [g_dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
}

static inline id<MTLBuffer> prism_mk_f16_buf(const float* src, size_t count) {
    if (!src || count == 0u) return nil;
    id<MTLBuffer> buf = [g_dev newBufferWithLength:count * sizeof(__fp16) options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    __fp16* dst = (__fp16*)[buf contents];
    for (size_t i = 0u; i < count; ++i) dst[i] = (__fp16)src[i];
    return buf;
}

static inline id<MTLBuffer> prism_mk_scales_buf(
    const float* src,
    size_t count,
    PrismMetalQuantSpec spec
) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) return nil;
    if (prism_quant_spec_uses_f16_scales(spec)) return prism_mk_f16_buf(src, count);
    return prism_mk_buf(src, count * sizeof(float));
}

static inline id<MTLBuffer> prism_mk_concat_raw(const void* const* ptrs, const size_t* sizes, int count) {
    size_t total = 0u;
    for (int i = 0; i < count; ++i) total += sizes[i];
    if (total == 0u) return nil;
    id<MTLBuffer> buf = [g_dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    uint8_t* dst = (uint8_t*)[buf contents];
    size_t off = 0u;
    for (int i = 0; i < count; ++i) {
        if (ptrs[i] && sizes[i] > 0u) memcpy(dst + off, ptrs[i], sizes[i]);
        else if (sizes[i] > 0u) memset(dst + off, 0, sizes[i]);
        off += sizes[i];
    }
    return buf;
}

static inline id<MTLBuffer> prism_mk_concat_scales_buf(
    const float* const* ptrs,
    const size_t* counts,
    int count,
    PrismMetalQuantSpec spec
) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) return nil;
    size_t total = 0u;
    for (int i = 0; i < count; ++i) total += counts[i];
    if (total == 0u) return nil;
    if (!prism_quant_spec_uses_f16_scales(spec)) {
        size_t byte_sizes[4] = { 0u, 0u, 0u, 0u };
        const void* raw_ptrs[4] = { NULL, NULL, NULL, NULL };
        if (count > 4) return nil;
        for (int i = 0; i < count; ++i) {
            raw_ptrs[i] = ptrs[i];
            byte_sizes[i] = counts[i] * sizeof(float);
        }
        return prism_mk_concat_raw(raw_ptrs, byte_sizes, count);
    }
    id<MTLBuffer> buf = [g_dev newBufferWithLength:total * sizeof(__fp16) options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    __fp16* dst = (__fp16*)[buf contents];
    size_t off = 0u;
    for (int i = 0; i < count; ++i) {
        for (size_t j = 0u; j < counts[i]; ++j) dst[off + j] = (__fp16)ptrs[i][j];
        off += counts[i];
    }
    return buf;
}

static inline int prism_upload_quant_slot(
    const uint8_t* w_ptr,
    const float* s_ptr,
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    PrismMetalQuantSpec spec,
    id<MTLBuffer> __strong * out_w,
    id<MTLBuffer> __strong * out_s
) {
    if (!w_ptr || !prism_quant_spec_valid(spec, in_dim)) return 0;
    size_t w_bytes = prism_quant_weight_bytes_spec(out_dim, in_dim, spec);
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

#endif /* PRISM_HAL_METAL_QUANT_DESC_H */
