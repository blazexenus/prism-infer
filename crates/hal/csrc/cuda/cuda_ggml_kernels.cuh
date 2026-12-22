#ifndef PRISM_HAL_CUDA_GGML_KERNELS_CUH
#define PRISM_HAL_CUDA_GGML_KERNELS_CUH

#include "cuda_common.cuh"
#include "../prism_ggml_iq_tables.h"

/* Extended canonical internal GGML ABI indices (matches Rust GgmlQuantKind::as_abi_u32()) */
enum {
    CG_GGML_Q4_1     = 14u,
    CG_GGML_Q2_K     = 15u,
    CG_GGML_IQ2_XXS  = 16u,
    CG_GGML_IQ2_XS   = 17u,
    CG_GGML_IQ3_XXS  = 18u,
    CG_GGML_IQ1_S    = 19u,
    CG_GGML_IQ3_S    = 20u,
    CG_GGML_IQ2_S    = 21u,
    CG_GGML_IQ1_M    = 22u,
    CG_GGML_TQ1_0    = 23u,
    CG_GGML_TQ2_0    = 24u,
    CG_GGML_COUNT_25 = 25u
};

static __constant__ PrismGgmlIqTableBlob d_prism_iq_blob;

static inline int cg_ggml_kind_from_type_id_25(uint32_t ggml_type_id, uint32_t* out_abi_kind) {
    if (cg_ggml_kind_from_type_id(ggml_type_id, out_abi_kind)) return 1;
    uint32_t k = 0u;
    switch (ggml_type_id) {
        case 3u:  k = CG_GGML_Q4_1; break;
        case 10u: k = CG_GGML_Q2_K; break;
        case 16u: k = CG_GGML_IQ2_XXS; break;
        case 17u: k = CG_GGML_IQ2_XS; break;
        case 18u: k = CG_GGML_IQ3_XXS; break;
        case 19u: k = CG_GGML_IQ1_S; break;
        case 21u: k = CG_GGML_IQ3_S; break;
        case 22u: k = CG_GGML_IQ2_S; break;
        case 29u: k = CG_GGML_IQ1_M; break;
        case 34u: k = CG_GGML_TQ1_0; break;
        case 35u: k = CG_GGML_TQ2_0; break;
        default: return 0;
    }
    if (out_abi_kind) *out_abi_kind = k;
    return 1;
}

__host__ __device__ static inline uint32_t cg_ggml_block_elems_25(uint32_t abi_kind) {
    uint32_t be = cg_ggml_block_elems(abi_kind);
    if (be != 0u) return be;
    if (abi_kind == CG_GGML_Q4_1) return 32u;
    if (abi_kind >= CG_GGML_Q2_K && abi_kind <= CG_GGML_TQ2_0) return 256u;
    return 0u;
}

__host__ __device__ static inline size_t cg_ggml_block_bytes_25(uint32_t abi_kind) {
    size_t bb = cg_ggml_block_bytes(abi_kind);
    if (bb != 0u) return bb;
    switch (abi_kind) {
        case CG_GGML_Q4_1:    return 20u;
        case CG_GGML_Q2_K:    return 84u;
        case CG_GGML_IQ2_XXS: return 66u;
        case CG_GGML_IQ2_XS:  return 74u;
        case CG_GGML_IQ3_XXS: return 98u;
        case CG_GGML_IQ1_S:   return 50u;
        case CG_GGML_IQ3_S:   return 110u;
        case CG_GGML_IQ2_S:   return 82u;
        case CG_GGML_IQ1_M:   return 56u;
        case CG_GGML_TQ1_0:   return 54u;
        case CG_GGML_TQ2_0:   return 66u;
        default:              return 0u;
    }
}

static inline size_t cg_ggml_row_bytes_25(uint32_t abi_kind, uint32_t in_dim) {
    uint32_t be = cg_ggml_block_elems_25(abi_kind);
    size_t bb = cg_ggml_block_bytes_25(abi_kind);
    if (be == 0u || bb == 0u || in_dim == 0u || (in_dim % be) != 0u) return 0u;
    return (size_t)(in_dim / be) * bb;
}

static inline int cg_make_weight_spec_25(uint32_t mode, uint32_t ggml_type_id, CgWeightSpec* out_spec) {
    if (!out_spec || mode > PRISM_METAL_QUANT_GGML) return 0;
    out_spec->mode = mode;
    out_spec->ggml_kind = 0u;
    if (mode == PRISM_METAL_QUANT_GGML) {
        return cg_ggml_kind_from_type_id_25(ggml_type_id, &out_spec->ggml_kind);
    }
    return 1;
}

static inline size_t cg_spec_row_bytes_25(CgWeightSpec spec, uint32_t in_dim) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        return cg_ggml_row_bytes_25(spec.ggml_kind, in_dim);
    }
    return cg_spec_row_bytes(spec, in_dim);
}

static inline size_t cg_spec_weight_bytes_25(CgWeightSpec spec, uint32_t out_dim, uint32_t in_dim) {
    return (size_t)out_dim * cg_spec_row_bytes_25(spec, in_dim);
}

#undef CG_GGML_COUNT
#define CG_GGML_COUNT CG_GGML_COUNT_25
#define cg_ggml_kind_from_type_id cg_ggml_kind_from_type_id_25
#define cg_ggml_block_elems cg_ggml_block_elems_25
#define cg_ggml_block_bytes cg_ggml_block_bytes_25
#define cg_ggml_row_bytes cg_ggml_row_bytes_25
#define cg_make_weight_spec cg_make_weight_spec_25
#define cg_spec_row_bytes cg_spec_row_bytes_25
#define cg_spec_weight_bytes cg_spec_weight_bytes_25

/* ==================== Little-Endian & Scale Decoders ==================== */

__device__ __forceinline__ uint16_t cg_ggml_le16(const uint8_t* p) {
    if ((((uintptr_t)p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return (uint16_t)__ldg(&p[0]) | ((uint16_t)__ldg(&p[1]) << 8);
}

__device__ __forceinline__ uint32_t cg_ggml_le32(const uint8_t* p) {
    if ((((uintptr_t)p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    if ((((uintptr_t)p) & 1u) == 0u) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
        return (uint32_t)__ldg(&p16[0]) | ((uint32_t)__ldg(&p16[1]) << 16);
    }
    return (uint32_t)__ldg(&p[0]) | ((uint32_t)__ldg(&p[1]) << 8)
         | ((uint32_t)__ldg(&p[2]) << 16) | ((uint32_t)__ldg(&p[3]) << 24);
}

__device__ __forceinline__ float cg_ggml_f16_le(const uint8_t* p) {
    return __half2float(__ushort_as_half(cg_ggml_le16(p)));
}

__device__ __forceinline__ float cg_ggml_f16_bits(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float cg_ggml_tq1_trit(uint8_t b, uint8_t pow3) {
    uint8_t q = (uint8_t)(b * pow3);
    int xi = ((int)q * 3) >> 8;
    return (float)(xi - 1);
}

__device__ __forceinline__ float cg_ggml_iq2_signed(uint64_t grid_u64, uint8_t signs, uint32_t j) {
    float mag = (float)(uint8_t)((grid_u64 >> (8u * j)) & 0xFFull);
    return ((signs & d_prism_iq_blob.kmask_iq2xs[j]) != 0u) ? -mag : mag;
}

__device__ __forceinline__ float cg_ggml_iq3_signed(
    uint32_t grid_u32,
    uint8_t signs,
    uint32_t j_in_half,
    uint32_t sign_bit_idx
) {
    float mag = (float)(uint8_t)((grid_u32 >> (8u * j_in_half)) & 0xFFu);
    return ((signs & d_prism_iq_blob.kmask_iq2xs[sign_bit_idx]) != 0u) ? -mag : mag;
}

__device__ __forceinline__ float cg_ggml_iq1s_elem(uint32_t grid_u32, uint32_t j) {
    uint32_t g_shift = (j & 3u) * 8u + (j >> 2) * 4u;
    return (float)((int)((grid_u32 >> g_shift) & 0x0Fu) - 1);
}

__device__ __forceinline__ float cg_ggml_bf16_le(const uint8_t* p) {
    return __uint_as_float((uint32_t)cg_ggml_le16(p) << 16);
}

__device__ __forceinline__ float cg_ggml_f32_le(const uint8_t* p) {
    return __uint_as_float(cg_ggml_le32(p));
}

__device__ __forceinline__ void cg_ggml_decode_q4k_scale_min(
    int j, const uint8_t* sc, uint8_t* out_sc, uint8_t* out_m
) {
    if (j < 4) {
        *out_sc = __ldg(&sc[j]) & 63u;
        *out_m = __ldg(&sc[j + 4]) & 63u;
    } else {
        uint8_t s4 = __ldg(&sc[j + 4]);
        *out_sc = (uint8_t)((s4 & 0x0Fu) | ((__ldg(&sc[j - 4]) >> 6) << 4));
        *out_m = (uint8_t)((s4 >> 4) | ((__ldg(&sc[j]) >> 6) << 4));
    }
}

__device__ __forceinline__ void cg_ggml_decode_q3k_scales(const uint8_t* blk, int8_t out_sc[16]) {
    const uint32_t kMask1 = 0x03030303u;
    const uint32_t kMask2 = 0x0F0F0F0Fu;
    uint32_t a0 = cg_ggml_le32(blk + 96);
    uint32_t a1 = cg_ggml_le32(blk + 100);
    uint32_t tmp = cg_ggml_le32(blk + 104);
    uint32_t words[4];
    words[0] = (a0 & kMask2) | ((tmp & kMask1) << 4);
    words[1] = (a1 & kMask2) | (((tmp >> 2) & kMask1) << 4);
    words[2] = ((a0 >> 4) & kMask2) | (((tmp >> 4) & kMask1) << 4);
    words[3] = ((a1 >> 4) & kMask2) | (((tmp >> 6) & kMask1) << 4);
    for (int i = 0; i < 4; ++i) {
        uint32_t w = words[i];
        out_sc[i * 4 + 0] = (int8_t)(w & 0xFFu);
        out_sc[i * 4 + 1] = (int8_t)((w >> 8) & 0xFFu);
        out_sc[i * 4 + 2] = (int8_t)((w >> 16) & 0xFFu);
        out_sc[i * 4 + 3] = (int8_t)((w >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ float cg_iq4nl_lut(uint8_t nib) {
    static const int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return (float)kIq4Nl[nib & 0x0Fu];
}

__device__ __forceinline__ float cg_mxfp4_lut(uint8_t nib) {
    static const int8_t kMxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    return (float)kMxfp4[nib & 0x0Fu];
}

/* Decode one element `lane` (0..31) of any 32-element GGML block format. */
__device__ __forceinline__ float cg_ggml_32_elem(
    uint32_t abi_kind, const uint8_t* blk, uint32_t lane
) {
    uint32_t j = lane & 15u;
    uint32_t hi = lane >> 4;
    if (abi_kind == CG_GGML_Q4_0) {
        float d = cg_ggml_f16_le(blk);
        uint8_t bv = __ldg(&blk[2u + j]);
        return ((float)(hi ? (bv >> 4) : (bv & 0x0Fu)) - 8.0f) * d;
    }
    if (abi_kind == CG_GGML_Q4_1) {
        float d = cg_ggml_f16_le(blk);
        float m = cg_ggml_f16_le(blk + 2u);
        uint8_t bv = __ldg(&blk[4u + j]);
        return (float)(hi ? (bv >> 4) : (bv & 0x0Fu)) * d + m;
    }
    if (abi_kind == CG_GGML_Q5_0) {
        float d = cg_ggml_f16_le(blk);
        uint32_t qh = cg_ggml_le32(blk + 2u);
        uint8_t bv = __ldg(&blk[6u + j]);
        uint32_t xh = ((qh >> (j + (hi ? 16u : 0u))) & 1u) << 4;
        uint32_t q_u = (hi ? (uint32_t)(bv >> 4) : (uint32_t)(bv & 0x0Fu)) | xh;
        return (float)((int)q_u - 16) * d;
    }
    if (abi_kind == CG_GGML_Q5_1) {
        float d = cg_ggml_f16_le(blk);
        float m = cg_ggml_f16_le(blk + 2u);
        uint32_t qh = cg_ggml_le32(blk + 4u);
        uint8_t bv = __ldg(&blk[8u + j]);
        uint32_t xh = ((qh >> (j + (hi ? 16u : 0u))) & 1u) << 4;
        uint32_t q_u = (hi ? (uint32_t)(bv >> 4) : (uint32_t)(bv & 0x0Fu)) | xh;
        return (float)q_u * d + m;
    }
    if (abi_kind == CG_GGML_Q8_0) {
        return (float)(int8_t)__ldg(&blk[2u + lane]) * cg_ggml_f16_le(blk);
    }
    if (abi_kind == CG_GGML_IQ4_NL) {
        float d = cg_ggml_f16_le(blk);
        uint8_t bv = __ldg(&blk[2u + j]);
        return cg_iq4nl_lut(hi ? (uint8_t)(bv >> 4) : (uint8_t)(bv & 0x0Fu)) * d;
    }
    float d = cg_e8m0_to_fp32_half(__ldg(&blk[0]));
    uint8_t bv = __ldg(&blk[1u + j]);
    return cg_mxfp4_lut(hi ? (uint8_t)(bv >> 4) : (uint8_t)(bv & 0x0Fu)) * d;
}

__device__ __forceinline__ size_t cg_ggml_32_block_bytes(uint32_t abi_kind) {
    if (abi_kind == CG_GGML_Q8_0) return 34u;
    if (abi_kind == CG_GGML_Q5_1) return 24u;
    if (abi_kind == CG_GGML_Q5_0) return 22u;
    if (abi_kind == CG_GGML_Q4_1) return 20u;
    if (abi_kind == CG_GGML_MXFP4) return 17u;
    return 18u;
}

__device__ __forceinline__ size_t cg_ggml_elem_byte_off(uint32_t abi_kind, uint32_t k) {
    if (abi_kind == CG_GGML_F16 || abi_kind == CG_GGML_BF16) return (size_t)k * 2u;
    if (abi_kind == CG_GGML_F32) return (size_t)k * 4u;
    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 || abi_kind == CG_GGML_Q5_0 ||
        abi_kind == CG_GGML_Q5_1 || abi_kind == CG_GGML_Q8_0 || abi_kind == CG_GGML_IQ4_NL ||
        abi_kind == CG_GGML_MXFP4) {
        return (size_t)(k >> 5) * cg_ggml_32_block_bytes(abi_kind);
    }
    size_t bb = cg_ggml_block_bytes_25(abi_kind);
    return (size_t)(k >> 8) * bb;
}

template <int USE_LDG_X>
__device__ __forceinline__ float cg_ggml_load_x(const float* p);

template <>
__device__ __forceinline__ float cg_ggml_load_x<1>(const float* p) {
    return __ldg(p);
}

template <>
__device__ __forceinline__ float cg_ggml_load_x<0>(const float* p) {
    return *p;
}

/* 4-block-per-iteration (4 groups of 8 lanes = 128 elems/iter) warp-strided dot for 32-elem GGML blocks */
template <uint32_t ABI_KIND, int USE_LDG_X>
__device__ __forceinline__ float cg_ggml_dot_32_4blk(
    const float* __restrict__ x,
    const uint8_t* __restrict__ rb,
    uint32_t in_dim,
    uint32_t lane,
    float acc
) {
    uint32_t n_blocks = in_dim >> 5;
    size_t bb = cg_ggml_32_block_bytes(ABI_KIND);
    uint32_t g = lane >> 3;
    uint32_t l = lane & 7u;
    uint32_t l2 = l << 1;
    uint32_t b = 0u;
    for (; b + 3u < n_blocks; b += 4u) {
        const uint8_t* blk = rb + (size_t)(b + g) * bb;
        const float* xb = x + (size_t)(b + g) * 32u;
        float x0 = cg_ggml_load_x<USE_LDG_X>(&xb[l2]);
        float x1 = cg_ggml_load_x<USE_LDG_X>(&xb[l2 + 1u]);
        float x2 = cg_ggml_load_x<USE_LDG_X>(&xb[16u + l2]);
        float x3 = cg_ggml_load_x<USE_LDG_X>(&xb[16u + l2 + 1u]);
        if (ABI_KIND == CG_GGML_Q4_0) {
            float d = cg_ggml_f16_le(blk);
            uint32_t q16 = (uint32_t)cg_ggml_le16(blk + 2u + l2);
            float blk_acc = fmaf((float)((int)(q16 & 0x0Fu) - 8), x0, 0.0f);
            blk_acc = fmaf((float)((int)((q16 >> 8) & 0x0Fu) - 8), x1, blk_acc);
            blk_acc = fmaf((float)((int)((q16 >> 4) & 0x0Fu) - 8), x2, blk_acc);
            blk_acc = fmaf((float)((int)(q16 >> 12) - 8), x3, blk_acc);
            acc = fmaf(d, blk_acc, acc);
        } else if (ABI_KIND == CG_GGML_Q4_1) {
            uint32_t dm = cg_ggml_le32(blk);
            float d = cg_ggml_f16_bits((uint16_t)(dm & 0xFFFFu));
            float m = cg_ggml_f16_bits((uint16_t)(dm >> 16));
            uint32_t q16 = (uint32_t)cg_ggml_le16(blk + 4u + l2);
            acc = fmaf(fmaf((float)(q16 & 0x0Fu), d, m), x0, acc);
            acc = fmaf(fmaf((float)((q16 >> 8) & 0x0Fu), d, m), x1, acc);
            acc = fmaf(fmaf((float)((q16 >> 4) & 0x0Fu), d, m), x2, acc);
            acc = fmaf(fmaf((float)(q16 >> 12), d, m), x3, acc);
        } else if (ABI_KIND == CG_GGML_Q5_0) {
            float d = cg_ggml_f16_le(blk);
            uint32_t qh_s = cg_ggml_le32(blk + 2u) >> l2;
            uint32_t q16 = (uint32_t)cg_ggml_le16(blk + 6u + l2);
            uint32_t q0 = (q16 & 0x0Fu) | ((qh_s << 4) & 0x10u);
            uint32_t q1 = ((q16 >> 8) & 0x0Fu) | ((qh_s << 3) & 0x10u);
            uint32_t q2 = ((q16 >> 4) & 0x0Fu) | ((qh_s >> 12) & 0x10u);
            uint32_t q3 = (q16 >> 12) | ((qh_s >> 13) & 0x10u);
            float blk_acc = fmaf((float)((int)q0 - 16), x0, 0.0f);
            blk_acc = fmaf((float)((int)q1 - 16), x1, blk_acc);
            blk_acc = fmaf((float)((int)q2 - 16), x2, blk_acc);
            blk_acc = fmaf((float)((int)q3 - 16), x3, blk_acc);
            acc = fmaf(d, blk_acc, acc);
        } else if (ABI_KIND == CG_GGML_Q5_1) {
            uint32_t dm = cg_ggml_le32(blk);
            float d = cg_ggml_f16_bits((uint16_t)(dm & 0xFFFFu));
            float m = cg_ggml_f16_bits((uint16_t)(dm >> 16));
            uint32_t qh_s = cg_ggml_le32(blk + 4u) >> l2;
            uint32_t q16 = (uint32_t)cg_ggml_le16(blk + 8u + l2);
            uint32_t q0 = (q16 & 0x0Fu) | ((qh_s << 4) & 0x10u);
            uint32_t q1 = ((q16 >> 8) & 0x0Fu) | ((qh_s << 3) & 0x10u);
            uint32_t q2 = ((q16 >> 4) & 0x0Fu) | ((qh_s >> 12) & 0x10u);
            uint32_t q3 = (q16 >> 12) | ((qh_s >> 13) & 0x10u);
            acc = fmaf(fmaf((float)q0, d, m), x0, acc);
            acc = fmaf(fmaf((float)q1, d, m), x1, acc);
            acc = fmaf(fmaf((float)q2, d, m), x2, acc);
            acc = fmaf(fmaf((float)q3, d, m), x3, acc);
        } else if (ABI_KIND == CG_GGML_IQ4_NL) {
            float d = cg_ggml_f16_le(blk);
            uint32_t q16 = (uint32_t)cg_ggml_le16(blk + 2u + l2);
            float blk_acc = fmaf(cg_iq4nl_lut((uint8_t)(q16 & 0x0Fu)), x0, 0.0f);
            blk_acc = fmaf(cg_iq4nl_lut((uint8_t)((q16 >> 8) & 0x0Fu)), x1, blk_acc);
            blk_acc = fmaf(cg_iq4nl_lut((uint8_t)((q16 >> 4) & 0x0Fu)), x2, blk_acc);
            blk_acc = fmaf(cg_iq4nl_lut((uint8_t)(q16 >> 12)), x3, blk_acc);
            acc = fmaf(d, blk_acc, acc);
        } else {
            float d = cg_e8m0_to_fp32_half(__ldg(&blk[0]));
            uint32_t q16 = (uint32_t)cg_ggml_le16(blk + 1u + l2);
            float blk_acc = fmaf(cg_mxfp4_lut((uint8_t)(q16 & 0x0Fu)), x0, 0.0f);
            blk_acc = fmaf(cg_mxfp4_lut((uint8_t)((q16 >> 8) & 0x0Fu)), x1, blk_acc);
            blk_acc = fmaf(cg_mxfp4_lut((uint8_t)((q16 >> 4) & 0x0Fu)), x2, blk_acc);
            blk_acc = fmaf(cg_mxfp4_lut((uint8_t)(q16 >> 12)), x3, blk_acc);
            acc = fmaf(d, blk_acc, acc);
        }
    }
    for (; b < n_blocks; ++b) {
        float w = cg_ggml_32_elem(ABI_KIND, rb + (size_t)b * bb, lane);
        acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&x[(size_t)b * 32u + lane]), acc);
    }
    return acc;
}

/* ==================== Unified 25-Format GGML Warp Dot Product ==================== */
/* Accumulates partial warp-lane sum into `acc` (caller must reduce with cg_warp_sum). */
template <int USE_LDG_X>
__device__ __forceinline__ float cg_ggml_dot_row_lane_acc(
    uint32_t abi_kind,
    const float* __restrict__ x,
    const uint8_t* __restrict__ rb,
    uint32_t in_dim,
    uint32_t lane,
    float acc
) {
    if (abi_kind == CG_GGML_F16 || abi_kind == CG_GGML_BF16) {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const uint8_t* p = rb + (size_t)i * 2u;
            float w = (abi_kind == CG_GGML_F16) ? cg_ggml_f16_le(p) : cg_ggml_bf16_le(p);
            acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&x[i]), acc);
        }
        return acc;
    }
    if (abi_kind == CG_GGML_F32) {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            acc = fmaf(cg_ggml_f32_le(rb + (size_t)i * 4u), cg_ggml_load_x<USE_LDG_X>(&x[i]), acc);
        }
        return acc;
    }
    if (abi_kind == CG_GGML_Q8_0) {
        uint32_t n_blocks = in_dim >> 5;
        uint32_t b = 0u;
        for (; b + 3u < n_blocks; b += 4u) {
            const uint8_t* blk0 = rb + (size_t)b * 34u;
            if ((((uintptr_t)blk0) & 1u) != 0u) break;
            uint32_t w0 = 0u;
            uint32_t w1 = 0u;
            if ((((uintptr_t)blk0) & 3u) == 0u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk0);
                w0 = __ldg(&p32[lane]);
                if (lane < 2u) w1 = __ldg(&p32[32u + lane]);
            } else {
                uint16_t head16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk0)) : 0u;
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk0 + 2u);
                uint32_t r0 = __ldg(&p32[lane]);
                uint32_t r1 = (lane == 0u) ? __ldg(&p32[32u]) : 0u;
                uint16_t tail16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk0 + 134u)) : 0u;
                uint32_t r0_prev = __shfl_up_sync(0xffffffffu, r0, 1);
                w0 = ((lane == 0u) ? (uint32_t)head16 : (r0_prev >> 16)) | (r0 << 16);
                uint32_t r0_last = __shfl_sync(0xffffffffu, r0, 31);
                uint32_t r1_0 = __shfl_sync(0xffffffffu, r1, 0);
                uint32_t t16_0 = __shfl_sync(0xffffffffu, (uint32_t)tail16, 0);
                if (lane == 0u) w1 = (r0_last >> 16) | (r1_0 << 16);
                else if (lane == 1u) w1 = (r1_0 >> 16) | (t16_0 << 16);
            }
            uint32_t bi = lane >> 3;
            uint32_t d_src = (bi == 0u) ? 0u : ((bi == 1u) ? 8u : ((bi == 2u) ? 17u : 25u));
            uint32_t d_raw = __shfl_sync(0xffffffffu, w0, (int)d_src);
            uint16_t d_bits = (bi & 1u) ? (uint16_t)(d_raw >> 16) : (uint16_t)(d_raw & 0xFFFFu);
            float d = __half2float(__ushort_as_half(d_bits));

            uint32_t off = lane * 4u + 2u + bi * 2u;
            uint32_t wi = off >> 2;
            uint32_t s_a = (wi < 32u) ? wi : 0u;
            uint32_t s_b = ((wi + 1u) < 32u) ? (wi + 1u) : 0u;
            uint32_t w1_src = (wi >= 32u) ? (wi - 32u) : 0u;
            uint32_t wa0 = __shfl_sync(0xffffffffu, w0, (int)s_a);
            uint32_t wb0 = __shfl_sync(0xffffffffu, w0, (int)s_b);
            uint32_t wa1 = __shfl_sync(0xffffffffu, w1, (int)w1_src);
            uint32_t wa = (wi >= 32u) ? wa1 : wa0;
            uint32_t q_packed = ((bi & 1u) == 0u) ? ((wa >> 16) | (wb0 << 16)) : wa;

            float q0 = (float)(int8_t)(q_packed & 0xFFu);
            float q1 = (float)(int8_t)((q_packed >> 8) & 0xFFu);
            float q2 = (float)(int8_t)((q_packed >> 16) & 0xFFu);
            float q3 = (float)(int8_t)((q_packed >> 24) & 0xFFu);
            const float* x4p = x + (size_t)b * 32u + (size_t)lane * 4u;
            float blk_acc = fmaf(q0, cg_ggml_load_x<USE_LDG_X>(&x4p[0]), 0.0f);
            blk_acc = fmaf(q1, cg_ggml_load_x<USE_LDG_X>(&x4p[1]), blk_acc);
            blk_acc = fmaf(q2, cg_ggml_load_x<USE_LDG_X>(&x4p[2]), blk_acc);
            blk_acc = fmaf(q3, cg_ggml_load_x<USE_LDG_X>(&x4p[3]), blk_acc);
            acc = fmaf(d, blk_acc, acc);
        }
        for (; b < n_blocks; ++b) {
            float w = cg_ggml_32_elem(CG_GGML_Q8_0, rb + (size_t)b * 34u, lane);
            acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&x[(size_t)b * 32u + lane]), acc);
        }
        return acc;
    }
    if (abi_kind == CG_GGML_Q4_0)   return cg_ggml_dot_32_4blk<CG_GGML_Q4_0, USE_LDG_X>(x, rb, in_dim, lane, acc);
    if (abi_kind == CG_GGML_Q4_1)   return cg_ggml_dot_32_4blk<CG_GGML_Q4_1, USE_LDG_X>(x, rb, in_dim, lane, acc);
    if (abi_kind == CG_GGML_Q5_0)   return cg_ggml_dot_32_4blk<CG_GGML_Q5_0, USE_LDG_X>(x, rb, in_dim, lane, acc);
    if (abi_kind == CG_GGML_Q5_1)   return cg_ggml_dot_32_4blk<CG_GGML_Q5_1, USE_LDG_X>(x, rb, in_dim, lane, acc);
    if (abi_kind == CG_GGML_IQ4_NL) return cg_ggml_dot_32_4blk<CG_GGML_IQ4_NL, USE_LDG_X>(x, rb, in_dim, lane, acc);
    if (abi_kind == CG_GGML_MXFP4)  return cg_ggml_dot_32_4blk<CG_GGML_MXFP4, USE_LDG_X>(x, rb, in_dim, lane, acc);

    uint32_t n_blocks = in_dim >> 8;
    if (abi_kind == CG_GGML_Q2_K) {
        uint32_t half_idx = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 84u;
            float d = cg_ggml_f16_le(blk + 80u);
            float dmin = cg_ggml_f16_le(blk + 82u);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                uint8_t qb = __ldg(&blk[16u + chunk * 32u + lane]);
                for (uint32_t it = 0u; it < 4u; ++it) {
                    uint8_t sc = __ldg(&blk[chunk * 8u + it * 2u + half_idx]);
                    float dl = d * (float)(sc & 0x0Fu);
                    float ml = dmin * (float)(sc >> 4);
                    uint32_t qv = ((uint32_t)qb >> (it * 2u)) & 3u;
                    acc = fmaf(dl * (float)qv - ml, cg_ggml_load_x<USE_LDG_X>(&xb[chunk * 128u + it * 32u + lane]), acc);
                }
            }
        }
    } else if (abi_kind == CG_GGML_Q3_K) {
        uint32_t half_idx = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 110u;
            int8_t sc[16];
            cg_ggml_decode_q3k_scales(blk, sc);
            float d_all = cg_ggml_f16_le(blk + 108u);
            const float* xb = x + (size_t)b * 256u;
            float b_acc = 0.0f;
            for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                const uint8_t* q = blk + 32u + chunk * 32u;
                for (uint32_t it = 0u; it < 4u; ++it) {
                    uint8_t m = (uint8_t)(1u << (chunk * 4u + it));
                    float s = (float)sc[chunk * 8u + it * 2u + half_idx] - 32.0f;
                    int qv = (int)((__ldg(&q[lane]) >> (it * 2u)) & 3u)
                           - (((__ldg(&blk[lane]) & m) != 0u) ? 0 : 4);
                    b_acc = fmaf(s * (float)qv, cg_ggml_load_x<USE_LDG_X>(&xb[(chunk * 4u + it) * 32u + lane]), b_acc);
                }
            }
            acc = fmaf(d_all, b_acc, acc);
        }
    } else if (abi_kind == CG_GGML_Q4_K) {
        uint32_t c = lane >> 3;
        uint32_t m0 = (lane & 7u) * 4u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 144u;
            const float* xb = x + (size_t)b * 256u;
            if ((((uintptr_t)blk) & 3u) == 0u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
                uint32_t hdr = (lane < 4u) ? __ldg(&p32[lane]) : 0u;
                uint32_t d_dmin = __shfl_sync(0xffffffffu, hdr, 0);
                uint32_t s0 = __shfl_sync(0xffffffffu, hdr, 1);
                uint32_t s1 = __shfl_sync(0xffffffffu, hdr, 2);
                uint32_t s2 = __shfl_sync(0xffffffffu, hdr, 3);
                float d = __half2float(__ushort_as_half((uint16_t)(d_dmin & 0xFFFFu)));
                float dmin = __half2float(__ushort_as_half((uint16_t)(d_dmin >> 16)));
                uint32_t q4 = __ldg(&p32[4u + lane]);
                uint32_t sc1, mn1, sc2, mn2;
                if (c < 2u) {
                    uint32_t sh_lo = (c * 2u) * 8u;
                    uint32_t sh_hi = (c * 2u + 1u) * 8u;
                    sc1 = (s0 >> sh_lo) & 63u;
                    mn1 = (s1 >> sh_lo) & 63u;
                    sc2 = (s0 >> sh_hi) & 63u;
                    mn2 = (s1 >> sh_hi) & 63u;
                } else {
                    uint32_t k0 = (c - 2u) * 2u;
                    uint32_t sh0 = k0 * 8u;
                    uint32_t sh1 = (k0 + 1u) * 8u;
                    sc1 = ((s2 >> sh0) & 0x0Fu) | (((s0 >> (sh0 + 6u)) & 0x03u) << 4);
                    mn1 = ((s2 >> (sh0 + 4u)) & 0x0Fu) | (((s1 >> (sh0 + 6u)) & 0x03u) << 4);
                    sc2 = ((s2 >> sh1) & 0x0Fu) | (((s0 >> (sh1 + 6u)) & 0x03u) << 4);
                    mn2 = ((s2 >> (sh1 + 4u)) & 0x0Fu) | (((s1 >> (sh1 + 6u)) & 0x03u) << 4);
                }
                float dl1 = d * (float)sc1;
                float ml1 = dmin * (float)mn1;
                float dl2 = d * (float)sc2;
                float ml2 = dmin * (float)mn2;
                uint32_t xbase = c * 64u + m0;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t qb = (q4 >> (k * 8u)) & 0xFFu;
                    acc = fmaf(dl1 * (float)(qb & 0x0Fu) - ml1, cg_ggml_load_x<USE_LDG_X>(&xb[xbase + k]), acc);
                    acc = fmaf(dl2 * (float)(qb >> 4) - ml2, cg_ggml_load_x<USE_LDG_X>(&xb[xbase + 32u + k]), acc);
                }
            } else {
                float d = cg_ggml_f16_le(blk);
                float dmin = cg_ggml_f16_le(blk + 2u);
                const uint8_t* sc = blk + 4u;
                const uint8_t* qs = blk + 16u;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc1, m1, sc2, m2;
                    cg_ggml_decode_q4k_scale_min(chunk * 2, sc, &sc1, &m1);
                    cg_ggml_decode_q4k_scale_min(chunk * 2 + 1, sc, &sc2, &m2);
                    uint8_t qb = __ldg(&qs[(uint32_t)chunk * 32u + lane]);
                    float x1 = cg_ggml_load_x<USE_LDG_X>(&xb[(uint32_t)chunk * 64u + lane]);
                    float x2 = cg_ggml_load_x<USE_LDG_X>(&xb[(uint32_t)chunk * 64u + 32u + lane]);
                    acc = fmaf(d * (float)sc1 * (float)(qb & 0x0Fu) - dmin * (float)m1, x1, acc);
                    acc = fmaf(d * (float)sc2 * (float)(qb >> 4) - dmin * (float)m2, x2, acc);
                }
            }
        }
    } else if (abi_kind == CG_GGML_Q5_K) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 176u;
            float d = cg_ggml_f16_le(blk);
            float dmin = cg_ggml_f16_le(blk + 2u);
            const uint8_t* sc = blk + 4u;
            const uint8_t* qs = blk + 48u;
            const float* xb = x + (size_t)b * 256u;
            uint8_t qh_v = __ldg(&blk[16u + lane]);
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                cg_ggml_decode_q4k_scale_min(chunk * 2, sc, &sc1, &m1);
                cg_ggml_decode_q4k_scale_min(chunk * 2 + 1, sc, &sc2, &m2);
                uint8_t qb = __ldg(&qs[(uint32_t)chunk * 32u + lane]);
                uint32_t hi1 = (qh_v & (1u << (chunk * 2))) ? 16u : 0u;
                uint32_t hi2 = (qh_v & (1u << (chunk * 2 + 1))) ? 16u : 0u;
                float x1 = cg_ggml_load_x<USE_LDG_X>(&xb[(uint32_t)chunk * 64u + lane]);
                float x2 = cg_ggml_load_x<USE_LDG_X>(&xb[(uint32_t)chunk * 64u + 32u + lane]);
                acc = fmaf(d * (float)sc1 * (float)((qb & 0x0Fu) + hi1) - dmin * (float)m1, x1, acc);
                acc = fmaf(d * (float)sc2 * (float)((qb >> 4) + hi2) - dmin * (float)m2, x2, acc);
            }
        }
    } else if (abi_kind == CG_GGML_Q6_K) {
        uint32_t h_idx = lane >> 4;
        uint32_t l_blk = (lane >> 3) & 1u;
        uint32_t is_c = (lane >> 2) & 1u;
        uint32_t is_fb = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 210u;
            const float* xb = x + (size_t)b * 256u;
            if ((((uintptr_t)blk) & 1u) == 0u) {
                uint32_t ql_w = 0u;
                uint32_t qh_w = 0u;
                uint32_t sc_w0 = 0u;
                uint32_t sc_w1 = 0u;
                float d = 0.0f;
                if ((((uintptr_t)blk) & 3u) == 0u) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
                    ql_w = __ldg(&p32[lane]);
                    uint32_t qh_load = (lane < 16u) ? __ldg(&p32[32u + lane]) : 0u;
                    uint32_t sc_load = (lane < 4u) ? __ldg(&p32[48u + lane]) : 0u;
                    d = cg_ggml_f16_le(blk + 208u);
                    qh_w = __shfl_sync(0xffffffffu, qh_load, (int)((h_idx << 3) | (lane & 7u)));
                    sc_w0 = __shfl_sync(0xffffffffu, sc_load, (int)(h_idx * 2u));
                    sc_w1 = __shfl_sync(0xffffffffu, sc_load, (int)(h_idx * 2u + 1u));
                } else {
                    uint16_t head16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk)) : 0u;
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2u);
                    uint32_t w0 = __ldg(&p32[lane]);
                    uint32_t w1 = (lane < 20u) ? __ldg(&p32[32u + lane]) : 0u;
                    uint32_t w0_prev = __shfl_up_sync(0xffffffffu, w0, 1);
                    ql_w = ((lane == 0u) ? (uint32_t)head16 : (w0_prev >> 16)) | (w0 << 16);
                    uint32_t w0_last = __shfl_sync(0xffffffffu, w0, 31);
                    uint32_t w1_prev = __shfl_up_sync(0xffffffffu, w1, 1);
                    uint32_t tail_w = ((lane == 0u) ? (w0_last >> 16) : (w1_prev >> 16)) | (w1 << 16);
                    uint32_t d_raw = __shfl_sync(0xffffffffu, w1, 19);
                    d = __half2float(__ushort_as_half((uint16_t)(d_raw >> 16)));
                    qh_w = __shfl_sync(0xffffffffu, tail_w, (int)((h_idx << 3) | (lane & 7u)));
                    sc_w0 = __shfl_sync(0xffffffffu, tail_w, (int)(16u + h_idx * 2u));
                    sc_w1 = __shfl_sync(0xffffffffu, tail_w, (int)(16u + h_idx * 2u + 1u));
                }
                uint32_t sc_shift = (is_c + l_blk * 2u) * 8u;
                float s_lo = (float)(int8_t)((sc_w0 >> sc_shift) & 0xFFu);
                float s_hi = (float)(int8_t)((sc_w1 >> sc_shift) & 0xFFu);
                uint32_t qh_bit_base = l_blk * 2u;
                uint32_t x_base = h_idx * 128u + l_blk * 32u + (lane & 7u) * 4u;
                float b_acc = 0.0f;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t ql_b = (ql_w >> (k * 8u)) & 0xFFu;
                    uint32_t qh_b = (qh_w >> (k * 8u)) & 0xFFu;
                    int q_lo = (int)((ql_b & 0x0Fu) | (((qh_b >> qh_bit_base) & 3u) << 4)) - 32;
                    int q_hi = (int)((ql_b >> 4) | (((qh_b >> (qh_bit_base + 4u)) & 3u) << 4)) - 32;
                    b_acc = fmaf(s_lo * (float)q_lo, cg_ggml_load_x<USE_LDG_X>(&xb[x_base + k]), b_acc);
                    b_acc = fmaf(s_hi * (float)q_hi, cg_ggml_load_x<USE_LDG_X>(&xb[x_base + 64u + k]), b_acc);
                }
                acc = fmaf(d, b_acc, acc);
            } else {
                const int8_t* sc = (const int8_t*)(blk + 192u);
                float d = cg_ggml_f16_le(blk + 208u);
                float b_acc = 0.0f;
                for (uint32_t hi = 0u; hi < 2u; ++hi) {
                    const uint8_t* ql_h = blk + hi * 64u;
                    const uint8_t* qh_h = blk + 128u + hi * 32u;
                    const int8_t* sc_h = sc + hi * 8u;
                    uint32_t base = hi * 128u;
                    uint8_t qh_v = __ldg(&qh_h[lane]);
                    uint8_t ql0 = __ldg(&ql_h[lane]);
                    uint8_t ql1 = __ldg(&ql_h[lane + 32u]);
                    int q1 = (int)((ql0 & 0x0Fu) | ((qh_v & 3u) << 4)) - 32;
                    int q2 = (int)((ql1 & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql0 >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql1 >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
                    b_acc = fmaf((float)__ldg(&sc_h[is_fb]) * (float)q1, cg_ggml_load_x<USE_LDG_X>(&xb[base + lane]), b_acc);
                    b_acc = fmaf((float)__ldg(&sc_h[is_fb + 2u]) * (float)q2, cg_ggml_load_x<USE_LDG_X>(&xb[base + lane + 32u]), b_acc);
                    b_acc = fmaf((float)__ldg(&sc_h[is_fb + 4u]) * (float)q3, cg_ggml_load_x<USE_LDG_X>(&xb[base + lane + 64u]), b_acc);
                    b_acc = fmaf((float)__ldg(&sc_h[is_fb + 6u]) * (float)q4, cg_ggml_load_x<USE_LDG_X>(&xb[base + lane + 96u]), b_acc);
                }
                acc = fmaf(d, b_acc, acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ4_XS) {
        uint32_t j = lane & 15u;
        uint32_t hi = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 136u;
            float d = cg_ggml_f16_le(blk);
            uint16_t scales_h = cg_ggml_le16(blk + 2u);
            uint32_t sc_l32 = cg_ggml_le32(blk + 4u);
            const uint8_t* qs = blk + 8u;
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t ls = ((sc_l32 >> (4u * ib)) & 0x0Fu)
                            | ((((uint32_t)scales_h >> (2u * ib)) & 3u) << 4);
                float dl = d * (float)((int)ls - 32);
                uint8_t bv = __ldg(&qs[ib * 16u + j]);
                float q = cg_iq4nl_lut(hi ? (uint8_t)(bv >> 4) : (uint8_t)(bv & 0x0Fu));
                acc = fmaf(q * dl, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ2_XXS) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 66u;
            float d = cg_ggml_f16_le(blk);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                const uint8_t* c = blk + 2u + ib * 8u;
                uint32_t aux32 = cg_ggml_le32(c + 4u);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                uint64_t grid = d_prism_iq_blob.iq2xxs_grid[__ldg(&c[l])];
                uint8_t signs = d_prism_iq_blob.ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
                float w = db * cg_ggml_iq2_signed(grid, signs, j);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ2_XS) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 74u;
            float d = cg_ggml_f16_le(blk);
            uint32_t sc0 = cg_ggml_le32(blk + 66u);
            uint32_t sc1 = cg_ggml_le32(blk + 70u);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t sc = (((ib < 4u) ? sc0 : sc1) >> ((ib & 3u) * 8u)) & 0xFFu;
                float db = d * (0.5f + (float)((l < 2u) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
                uint32_t q = (uint32_t)cg_ggml_le16(blk + 2u + (ib * 4u + l) * 2u);
                uint64_t grid = d_prism_iq_blob.iq2xs_grid[q & 511u];
                uint8_t signs = d_prism_iq_blob.ksigns_iq2xs[q >> 9];
                float w = db * cg_ggml_iq2_signed(grid, signs, j);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ3_XXS) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 98u;
            float d = cg_ggml_f16_le(blk);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t aux32 = cg_ggml_le32(blk + 66u + 4u * ib);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                uint8_t s_byte = d_prism_iq_blob.ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
                uint32_t grid = d_prism_iq_blob.iq3xxs_grid[__ldg(&blk[2u + ib * 8u + 2u * l + (j >> 2)])];
                float w = db * cg_ggml_iq3_signed(grid, s_byte, j & 3u, j);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ1_S) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 50u;
            float d = cg_ggml_f16_le(blk);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t qh_ib = (uint32_t)cg_ggml_le16(blk + 34u + 2u * ib);
                float dl = d * (float)(2u * ((qh_ib >> 12) & 7u) + 1u);
                float delta = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
                uint32_t idx = (uint32_t)__ldg(&blk[2u + 4u * ib + l]) | (((qh_ib >> (3u * l)) & 7u) << 8);
                uint32_t grid = d_prism_iq_blob.iq1s_grid_gpu[idx];
                float w = dl * (cg_ggml_iq1s_elem(grid, j) + delta);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ3_S) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        uint32_t jh = j >> 2;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 110u;
            float d = cg_ggml_f16_le(blk);
            uint32_t qh0 = cg_ggml_le32(blk + 66u);
            uint32_t qh1 = cg_ggml_le32(blk + 70u);
            uint32_t sc32 = cg_ggml_le32(blk + 106u);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t sc_nib = (sc32 >> (4u * ib)) & 0x0Fu;
                float db = d * (float)(1u + 2u * sc_nib);
                uint32_t qh_b = (((ib < 4u) ? qh0 : qh1) >> ((ib & 3u) * 8u)) & 0xFFu;
                uint32_t idx = (uint32_t)__ldg(&blk[2u + ib * 8u + 2u * l + jh])
                             | ((qh_b << (8u - 2u * l - jh)) & 256u);
                uint32_t grid = d_prism_iq_blob.iq3s_grid[idx];
                uint8_t s_byte = __ldg(&blk[74u + ib * 4u + l]);
                float w = db * cg_ggml_iq3_signed(grid, s_byte, j & 3u, j);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ2_S) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 82u;
            float d = cg_ggml_f16_le(blk);
            uint32_t qh0 = cg_ggml_le32(blk + 66u);
            uint32_t qh1 = cg_ggml_le32(blk + 70u);
            uint32_t sc0 = cg_ggml_le32(blk + 74u);
            uint32_t sc1 = cg_ggml_le32(blk + 78u);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t sh = (ib & 3u) * 8u;
                uint32_t sc = (((ib < 4u) ? sc0 : sc1) >> sh) & 0xFFu;
                float db = d * (0.5f + (float)((l < 2u) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
                uint32_t qh_b = (((ib < 4u) ? qh0 : qh1) >> sh) & 0xFFu;
                uint32_t idx = (uint32_t)__ldg(&blk[2u + ib * 4u + l]) | ((qh_b << (8u - 2u * l)) & 0x300u);
                uint64_t grid = d_prism_iq_blob.iq2s_grid[idx];
                uint8_t s_byte = __ldg(&blk[34u + ib * 4u + l]);
                float w = db * cg_ggml_iq2_signed(grid, s_byte, j);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_IQ1_M) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        uint32_t qh_shift = ((l & 1u) == 0u) ? 8u : 4u;
        uint32_t delta_mask = ((l & 1u) == 0u) ? 0x08u : 0x80u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 56u;
            uint16_t sc_arr[4];
            sc_arr[0] = cg_ggml_le16(blk + 48u);
            sc_arr[1] = cg_ggml_le16(blk + 50u);
            sc_arr[2] = cg_ggml_le16(blk + 52u);
            sc_arr[3] = cg_ggml_le16(blk + 54u);
            uint16_t scale_u16 = (uint16_t)(
                (sc_arr[0] >> 12) | ((sc_arr[1] >> 8) & 0x00F0u) |
                ((sc_arr[2] >> 4) & 0x0F00u) | (sc_arr[3] & 0xF000u)
            );
            float d = cg_ggml_f16_bits(scale_u16);
            const float* xb = x + (size_t)b * 256u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t word = (uint32_t)sc_arr[ib >> 1];
                uint32_t sh = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
                float dl = d * (float)(2u * ((word >> sh) & 7u) + 1u);
                uint32_t qh_byte = (uint32_t)__ldg(&blk[32u + 2u * ib + (l >> 1)]);
                uint32_t idx = (uint32_t)__ldg(&blk[4u * ib + l]) | ((qh_byte << qh_shift) & 0x700u);
                float delta = ((qh_byte & delta_mask) != 0u) ? -0.125f : 0.125f;
                uint32_t grid = d_prism_iq_blob.iq1s_grid_gpu[idx];
                float w = dl * (cg_ggml_iq1s_elem(grid, j) + delta);
                acc = fmaf(w, cg_ggml_load_x<USE_LDG_X>(&xb[ib * 32u + lane]), acc);
            }
        }
    } else if (abi_kind == CG_GGML_TQ1_0) {
        static const uint8_t kPow3[5] = { 1u, 3u, 9u, 27u, 81u };
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 54u;
            float d = cg_ggml_f16_le(blk + 52u);
            const float* xb = x + (size_t)b * 256u;
            float b_acc = 0.0f;
            uint8_t b0 = __ldg(&blk[lane]);
            for (uint32_t n = 0u; n < 5u; ++n) {
                b_acc = fmaf(cg_ggml_tq1_trit(b0, kPow3[n]), cg_ggml_load_x<USE_LDG_X>(&xb[n * 32u + lane]), b_acc);
            }
            if (lane < 16u) {
                uint8_t b1 = __ldg(&blk[32u + lane]);
                for (uint32_t n = 0u; n < 5u; ++n) {
                    b_acc = fmaf(cg_ggml_tq1_trit(b1, kPow3[n]), cg_ggml_load_x<USE_LDG_X>(&xb[160u + n * 16u + lane]), b_acc);
                }
                uint8_t b2 = __ldg(&blk[48u + (lane & 3u)]);
                b_acc = fmaf(cg_ggml_tq1_trit(b2, kPow3[lane >> 2]), cg_ggml_load_x<USE_LDG_X>(&xb[240u + lane]), b_acc);
            }
            acc = fmaf(d, b_acc, acc);
        }
    } else if (abi_kind == CG_GGML_TQ2_0) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 66u;
            float d = cg_ggml_f16_le(blk + 64u);
            const float* xb = x + (size_t)b * 256u;
            float b_acc = 0.0f;
            for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                uint8_t qb = __ldg(&blk[chunk * 32u + lane]);
                for (uint32_t l = 0u; l < 4u; ++l) {
                    int qv = (int)((qb >> (l * 2u)) & 3u) - 1;
                    b_acc = fmaf((float)qv, cg_ggml_load_x<USE_LDG_X>(&xb[chunk * 128u + l * 32u + lane]), b_acc);
                }
            }
            acc = fmaf(d, b_acc, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float cg_ggml_dot_row_lane(
    uint32_t abi_kind,
    const float* __restrict__ x,
    const uint8_t* __restrict__ rb,
    uint32_t in_dim,
    uint32_t lane
) {
    return cg_ggml_dot_row_lane_acc<1>(abi_kind, x, rb, in_dim, lane, 0.0f);
}

/* ==================== Unified 25-Format GGML Row -> FP16 Dequant ==================== */
__device__ __forceinline__ void cg_ggml_dequant_row_f16_lane(
    uint32_t abi_kind,
    const uint8_t* __restrict__ rb,
    __half* __restrict__ dst,
    uint32_t in_dim,
    uint32_t lane
) {
    if (abi_kind == CG_GGML_F16) {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            dst[i] = __ushort_as_half(cg_ggml_le16(rb + (size_t)i * 2u));
        }
        return;
    }
    if (abi_kind == CG_GGML_BF16 || abi_kind == CG_GGML_F32) {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float w = (abi_kind == CG_GGML_BF16)
                ? cg_ggml_bf16_le(rb + (size_t)i * 2u)
                : cg_ggml_f32_le(rb + (size_t)i * 4u);
            dst[i] = __float2half(w);
        }
        return;
    }
    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 || abi_kind == CG_GGML_Q5_0 ||
        abi_kind == CG_GGML_Q5_1 || abi_kind == CG_GGML_Q8_0 || abi_kind == CG_GGML_IQ4_NL ||
        abi_kind == CG_GGML_MXFP4) {
        uint32_t n_blocks = in_dim >> 5;
        size_t bb = cg_ggml_32_block_bytes(abi_kind);
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            dst[(size_t)b * 32u + lane] = __float2half(cg_ggml_32_elem(abi_kind, rb + (size_t)b * bb, lane));
        }
        return;
    }

    uint32_t n_blocks = in_dim >> 8;
    if (abi_kind == CG_GGML_Q2_K) {
        uint32_t half_idx = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 84u;
            float d = cg_ggml_f16_le(blk + 80u);
            float dmin = cg_ggml_f16_le(blk + 82u);
            for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                uint8_t qb = __ldg(&blk[16u + chunk * 32u + lane]);
                for (uint32_t it = 0u; it < 4u; ++it) {
                    uint8_t sc = __ldg(&blk[chunk * 8u + it * 2u + half_idx]);
                    float dl = d * (float)(sc & 0x0Fu);
                    float ml = dmin * (float)(sc >> 4);
                    uint32_t qv = ((uint32_t)qb >> (it * 2u)) & 3u;
                    dst[(size_t)b * 256u + chunk * 128u + it * 32u + lane] = __float2half(dl * (float)qv - ml);
                }
            }
        }
    } else if (abi_kind == CG_GGML_Q3_K) {
        uint32_t half_idx = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 110u;
            int8_t sc[16];
            cg_ggml_decode_q3k_scales(blk, sc);
            float d_all = cg_ggml_f16_le(blk + 108u);
            for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                const uint8_t* q = blk + 32u + chunk * 32u;
                for (uint32_t it = 0u; it < 4u; ++it) {
                    uint8_t m = (uint8_t)(1u << (chunk * 4u + it));
                    float dl = d_all * ((float)sc[chunk * 8u + it * 2u + half_idx] - 32.0f);
                    int qv = (int)((__ldg(&q[lane]) >> (it * 2u)) & 3u)
                           - (((__ldg(&blk[lane]) & m) != 0u) ? 0 : 4);
                    dst[(size_t)b * 256u + (chunk * 4u + it) * 32u + lane] = __float2half(dl * (float)qv);
                }
            }
        }
    } else if (abi_kind == CG_GGML_Q4_K || abi_kind == CG_GGML_Q5_K) {
        size_t bb = (abi_kind == CG_GGML_Q5_K) ? 176u : 144u;
        size_t qs_off = (abi_kind == CG_GGML_Q5_K) ? 48u : 16u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * bb;
            float d = cg_ggml_f16_le(blk);
            float dmin = cg_ggml_f16_le(blk + 2u);
            const uint8_t* sc = blk + 4u;
            const uint8_t* qs = blk + qs_off;
            uint8_t qh_v = (abi_kind == CG_GGML_Q5_K) ? __ldg(&blk[16u + lane]) : 0u;
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                cg_ggml_decode_q4k_scale_min(chunk * 2, sc, &sc1, &m1);
                cg_ggml_decode_q4k_scale_min(chunk * 2 + 1, sc, &sc2, &m2);
                uint8_t qb = __ldg(&qs[(uint32_t)chunk * 32u + lane]);
                uint32_t hi1 = (abi_kind == CG_GGML_Q5_K && (qh_v & (1u << (chunk * 2)))) ? 16u : 0u;
                uint32_t hi2 = (abi_kind == CG_GGML_Q5_K && (qh_v & (1u << (chunk * 2 + 1)))) ? 16u : 0u;
                size_t base = (size_t)b * 256u + (size_t)chunk * 64u + lane;
                dst[base] = __float2half(d * (float)sc1 * (float)((qb & 0x0Fu) + hi1) - dmin * (float)m1);
                dst[base + 32u] = __float2half(d * (float)sc2 * (float)((qb >> 4) + hi2) - dmin * (float)m2);
            }
        }
    } else if (abi_kind == CG_GGML_Q6_K) {
        uint32_t is = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 210u;
            const int8_t* sc = (const int8_t*)(blk + 192u);
            float d = cg_ggml_f16_le(blk + 208u);
            for (uint32_t h_idx = 0u; h_idx < 2u; ++h_idx) {
                const uint8_t* ql_h = blk + h_idx * 64u;
                const uint8_t* qh_h = blk + 128u + h_idx * 32u;
                const int8_t* sc_h = sc + h_idx * 8u;
                size_t base = (size_t)b * 256u + (size_t)h_idx * 128u + lane;
                uint8_t qh_v = __ldg(&qh_h[lane]);
                uint8_t ql0 = __ldg(&ql_h[lane]);
                uint8_t ql1 = __ldg(&ql_h[lane + 32u]);
                int q1 = (int)((ql0 & 0x0Fu) | ((qh_v & 3u) << 4)) - 32;
                int q2 = (int)((ql1 & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql0 >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql1 >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
                dst[base]       = __float2half(d * (float)__ldg(&sc_h[is]) * (float)q1);
                dst[base + 32u] = __float2half(d * (float)__ldg(&sc_h[is + 2u]) * (float)q2);
                dst[base + 64u] = __float2half(d * (float)__ldg(&sc_h[is + 4u]) * (float)q3);
                dst[base + 96u] = __float2half(d * (float)__ldg(&sc_h[is + 6u]) * (float)q4);
            }
        }
    } else if (abi_kind == CG_GGML_IQ4_XS) {
        uint32_t j = lane & 15u;
        uint32_t hi = lane >> 4;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 136u;
            float d = cg_ggml_f16_le(blk);
            uint16_t scales_h = cg_ggml_le16(blk + 2u);
            const uint8_t* scales_l = blk + 4u;
            const uint8_t* qs = blk + 8u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t ls = ((uint32_t)(__ldg(&scales_l[ib >> 1]) >> (4u * (ib & 1u))) & 0x0Fu)
                            | ((((uint32_t)scales_h >> (2u * ib)) & 3u) << 4);
                float dl = d * (float)((int)ls - 32);
                uint8_t bv = __ldg(&qs[ib * 16u + j]);
                float q = cg_iq4nl_lut(hi ? (uint8_t)(bv >> 4) : (uint8_t)(bv & 0x0Fu));
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(q * dl);
            }
        }
    } else if (abi_kind == CG_GGML_IQ2_XXS) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 66u;
            float d = cg_ggml_f16_le(blk);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                const uint8_t* c = blk + 2u + ib * 8u;
                uint32_t aux32 = cg_ggml_le32(c + 4u);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                uint64_t grid = d_prism_iq_blob.iq2xxs_grid[__ldg(&c[l])];
                uint8_t signs = d_prism_iq_blob.ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(db * cg_ggml_iq2_signed(grid, signs, j));
            }
        }
    } else if (abi_kind == CG_GGML_IQ2_XS) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 74u;
            float d = cg_ggml_f16_le(blk);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint8_t sc = __ldg(&blk[66u + ib]);
                float db = d * (0.5f + (float)((l < 2u) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
                uint32_t q = (uint32_t)cg_ggml_le16(blk + 2u + (ib * 4u + l) * 2u);
                uint64_t grid = d_prism_iq_blob.iq2xs_grid[q & 511u];
                uint8_t signs = d_prism_iq_blob.ksigns_iq2xs[q >> 9];
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(db * cg_ggml_iq2_signed(grid, signs, j));
            }
        }
    } else if (abi_kind == CG_GGML_IQ3_XXS) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 98u;
            float d = cg_ggml_f16_le(blk);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t aux32 = cg_ggml_le32(blk + 66u + 4u * ib);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                uint8_t s_byte = d_prism_iq_blob.ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
                uint32_t grid = d_prism_iq_blob.iq3xxs_grid[__ldg(&blk[2u + ib * 8u + 2u * l + (j >> 2)])];
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(db * cg_ggml_iq3_signed(grid, s_byte, j & 3u, j));
            }
        }
    } else if (abi_kind == CG_GGML_IQ1_S) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 50u;
            float d = cg_ggml_f16_le(blk);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t qh_ib = (uint32_t)cg_ggml_le16(blk + 34u + 2u * ib);
                float dl = d * (float)(2u * ((qh_ib >> 12) & 7u) + 1u);
                float delta = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
                uint32_t idx = (uint32_t)__ldg(&blk[2u + 4u * ib + l]) | (((qh_ib >> (3u * l)) & 7u) << 8);
                uint32_t grid = d_prism_iq_blob.iq1s_grid_gpu[idx];
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(dl * (cg_ggml_iq1s_elem(grid, j) + delta));
            }
        }
    } else if (abi_kind == CG_GGML_IQ3_S) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        uint32_t jh = j >> 2;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 110u;
            float d = cg_ggml_f16_le(blk);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint8_t sc = __ldg(&blk[106u + (ib >> 1)]);
                uint32_t sc_nib = ((ib & 1u) != 0u) ? (uint32_t)(sc >> 4) : (uint32_t)(sc & 0x0Fu);
                float db = d * (float)(1u + 2u * sc_nib);
                uint32_t qh_b = (uint32_t)__ldg(&blk[66u + ib]);
                uint32_t idx = (uint32_t)__ldg(&blk[2u + ib * 8u + 2u * l + jh])
                             | ((qh_b << (8u - 2u * l - jh)) & 256u);
                uint32_t grid = d_prism_iq_blob.iq3s_grid[idx];
                uint8_t s_byte = __ldg(&blk[74u + ib * 4u + l]);
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(db * cg_ggml_iq3_signed(grid, s_byte, j & 3u, j));
            }
        }
    } else if (abi_kind == CG_GGML_IQ2_S) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 82u;
            float d = cg_ggml_f16_le(blk);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint8_t sc = __ldg(&blk[74u + ib]);
                float db = d * (0.5f + (float)((l < 2u) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
                uint32_t qh_b = (uint32_t)__ldg(&blk[66u + ib]);
                uint32_t idx = (uint32_t)__ldg(&blk[2u + ib * 4u + l]) | ((qh_b << (8u - 2u * l)) & 0x300u);
                uint64_t grid = d_prism_iq_blob.iq2s_grid[idx];
                uint8_t s_byte = __ldg(&blk[34u + ib * 4u + l]);
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(db * cg_ggml_iq2_signed(grid, s_byte, j));
            }
        }
    } else if (abi_kind == CG_GGML_IQ1_M) {
        uint32_t l = lane >> 3;
        uint32_t j = lane & 7u;
        uint32_t qh_shift = ((l & 1u) == 0u) ? 8u : 4u;
        uint32_t delta_mask = ((l & 1u) == 0u) ? 0x08u : 0x80u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 56u;
            uint16_t sc_arr[4];
            sc_arr[0] = cg_ggml_le16(blk + 48u);
            sc_arr[1] = cg_ggml_le16(blk + 50u);
            sc_arr[2] = cg_ggml_le16(blk + 52u);
            sc_arr[3] = cg_ggml_le16(blk + 54u);
            uint16_t scale_u16 = (uint16_t)(
                (sc_arr[0] >> 12) | ((sc_arr[1] >> 8) & 0x00F0u) |
                ((sc_arr[2] >> 4) & 0x0F00u) | (sc_arr[3] & 0xF000u)
            );
            float d = cg_ggml_f16_bits(scale_u16);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t word = (uint32_t)sc_arr[ib >> 1];
                uint32_t sh = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
                float dl = d * (float)(2u * ((word >> sh) & 7u) + 1u);
                uint32_t qh_byte = (uint32_t)__ldg(&blk[32u + 2u * ib + (l >> 1)]);
                uint32_t idx = (uint32_t)__ldg(&blk[4u * ib + l]) | ((qh_byte << qh_shift) & 0x700u);
                float delta = ((qh_byte & delta_mask) != 0u) ? -0.125f : 0.125f;
                uint32_t grid = d_prism_iq_blob.iq1s_grid_gpu[idx];
                dst[(size_t)b * 256u + ib * 32u + lane] = __float2half(dl * (cg_ggml_iq1s_elem(grid, j) + delta));
            }
        }
    } else if (abi_kind == CG_GGML_TQ1_0) {
        static const uint8_t kPow3[5] = { 1u, 3u, 9u, 27u, 81u };
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 54u;
            float d = cg_ggml_f16_le(blk + 52u);
            size_t base = (size_t)b * 256u;
            uint8_t b0 = __ldg(&blk[lane]);
            for (uint32_t n = 0u; n < 5u; ++n) {
                dst[base + n * 32u + lane] = __float2half(cg_ggml_tq1_trit(b0, kPow3[n]) * d);
            }
            if (lane < 16u) {
                uint8_t b1 = __ldg(&blk[32u + lane]);
                for (uint32_t n = 0u; n < 5u; ++n) {
                    dst[base + 160u + n * 16u + lane] = __float2half(cg_ggml_tq1_trit(b1, kPow3[n]) * d);
                }
                uint8_t b2 = __ldg(&blk[48u + (lane & 3u)]);
                dst[base + 240u + lane] = __float2half(cg_ggml_tq1_trit(b2, kPow3[lane >> 2]) * d);
            }
        }
    } else if (abi_kind == CG_GGML_TQ2_0) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 66u;
            float d = cg_ggml_f16_le(blk + 64u);
            size_t base = (size_t)b * 256u;
            for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                uint8_t qb = __ldg(&blk[chunk * 32u + lane]);
                for (uint32_t l = 0u; l < 4u; ++l) {
                    int qv = (int)((qb >> (l * 2u)) & 3u) - 1;
                    dst[base + chunk * 128u + l * 32u + lane] = __float2half((float)qv * d);
                }
            }
        }
    }
}

/* ==================== GGML Graph Kernels (GEMV / Dequant / Batch GEMM) ==================== */

typedef struct CgExtExpertExecDesc {
    const uint8_t* gate_w;
    const uint8_t* up_w;
    const uint8_t* down_w;
    const float* gate_bias;
    const float* up_bias;
    const float* down_bias;
    uint32_t gate_ggml_kind;
    uint32_t up_ggml_kind;
    uint32_t down_ggml_kind;
    uint32_t split_gate_up;
    uint32_t interleaved_gate_up;
    size_t gate_row_bytes;
    size_t up_row_bytes;
    size_t down_row_bytes;
} CgExtExpertExecDesc;

#include "cuda_ggml_dp4a_ext.cuh"

/* 4 warps (128 threads) per block, 4 output rows per block, 1 warp per row, barrier-free __ldg */
__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_4w(
    uint32_t abi_kind,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (cg_ggml_supports_dp4a(abi_kind, in_dim)) {
        float acc = cg_ggml_dot_4w_dp4a_smem(abi_kind, X, W, row, out_dim, in_dim, row_bytes, warp, lane);
        acc = cg_warp_sum(acc);
        if (row < out_dim && lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
        return;
    }
    if (row >= out_dim) return;
    const uint8_t* rb = W + (size_t)row * row_bytes;
    float acc = cg_ggml_dot_row_lane(abi_kind, X, rb, in_dim, lane);
    acc = cg_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias) acc += __ldg(&B[row]);
        if (add_residual) Y[row] += acc; else Y[row] = acc;
    }
}

/* ==================== Q8_1 Activation Quantizer & __dp4a GGML Decode GEMV ==================== */

/* Quantize F32 vector [n] -> block-32 Q8_1 (planar int8_t Xq[n] + float2 Xds[n/32] = {d, d*sum(q)}) */
__global__ __launch_bounds__(128, 8) void ck_quantize_x_q8_1(
    const float* __restrict__ X,
    int8_t* __restrict__ Xq,
    float2* __restrict__ Xds,
    uint32_t n
) {
    uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t base = blk << 5;

    cg_pdl_wait();
    if (base < n) {
        float xv = __ldg(&X[base + lane]);
        float amax = cg_warp_all_max(fabsf(xv));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(xv * inv)));
        Xq[base + lane] = (int8_t)q;

        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        }
        if (lane == 0u) {
            Xds[blk] = make_float2(d, d * (float)qsum);
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q4_0_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;

    cg_pdl_wait();

    if (row < out_dim) {
        const uint8_t* rb = W + (size_t)row * row_bytes;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 5;
        float acc = 0.0f;
        uint32_t b = 0u;

        if ((((uintptr_t)rb) & 3u) == 0u) {
            uint32_t bi = lane >> 2;
            uint32_t l = lane & 3u;
            uint32_t wi = (bi * 18u) >> 2;
            for (; b + 7u < n_blocks; b += 8u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(rb + (size_t)b * 18u);
                uint32_t w0 = __ldg(&p32[lane]);
                uint32_t w1 = (lane < 4u) ? __ldg(&p32[32u + lane]) : 0u;

                uint32_t d_raw = __shfl_sync(0xFFFFFFFFu, w0, (int)wi);
                uint16_t d_bits = (bi & 1u) ? (uint16_t)(d_raw >> 16) : (uint16_t)(d_raw & 0xFFFFu);
                float d_w = __half2float(__ushort_as_half(d_bits));

                uint32_t w_a = __shfl_sync(0xFFFFFFFFu, w0, (int)((wi + l) & 31u));
                uint32_t w_b = __shfl_sync(0xFFFFFFFFu, w0, (int)((wi + l + 1u) & 31u));
                uint32_t w_c = __shfl_sync(0xFFFFFFFFu, w1, (int)l);
                uint32_t q_word = ((bi & 1u) == 0u)
                    ? ((w_a >> 16) | (w_b << 16))
                    : ((bi == 7u) ? w_c : w_b);

                int x_lo = __ldg(&Xq_i32[(size_t)(b + bi) * 8u + l]);
                int x_hi = __ldg(&Xq_i32[(size_t)(b + bi) * 8u + 4u + l]);
                int d_sum = __dp4a((int)(q_word & 0x0F0F0F0Fu), x_lo, 0);
                d_sum = __dp4a((int)((q_word >> 4) & 0x0F0F0F0Fu), x_hi, d_sum);
                d_sum += __shfl_xor_sync(0xFFFFFFFFu, d_sum, 1);
                d_sum += __shfl_xor_sync(0xFFFFFFFFu, d_sum, 2);
                if (l == 0u) {
                    float2 xds = __ldg(&Xds[b + bi]);
                    acc = fmaf(d_w, fmaf(xds.x, (float)d_sum, -8.0f * xds.y), acc);
                }
            }
        }
        for (; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 18u;
            float d_w = cg_ggml_f16_le(blk);
            uint32_t q_word = (lane < 4u) ? cg_ggml_le32(blk + 2u + lane * 4u) : 0u;
            int x_lo = (lane < 4u) ? __ldg(&Xq_i32[(size_t)b * 8u + lane]) : 0;
            int x_hi = (lane < 4u) ? __ldg(&Xq_i32[(size_t)b * 8u + 4u + lane]) : 0;
            int d_sum = (lane < 4u) ? __dp4a((int)(q_word & 0x0F0F0F0Fu), x_lo, 0) : 0;
            if (lane < 4u) d_sum = __dp4a((int)((q_word >> 4) & 0x0F0F0F0Fu), x_hi, d_sum);
            d_sum += __shfl_xor_sync(0xFFFFFFFFu, d_sum, 1);
            d_sum += __shfl_xor_sync(0xFFFFFFFFu, d_sum, 2);
            if (lane == 0u) {
                float2 xds = __ldg(&Xds[b]);
                acc = fmaf(d_w, fmaf(xds.x, (float)d_sum, -8.0f * xds.y), acc);
            }
        }

        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q8_0_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;

    cg_pdl_wait();

    if (row < out_dim) {
        const uint8_t* rb = W + (size_t)row * row_bytes;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 5;
        float acc = 0.0f;
        uint32_t b = 0u;

        for (; b + 3u < n_blocks; b += 4u) {
            const uint8_t* blk0 = rb + (size_t)b * 34u;
            if ((((uintptr_t)blk0) & 1u) != 0u) break;
            uint32_t w0 = 0u;
            uint32_t w1 = 0u;
            if ((((uintptr_t)blk0) & 3u) == 0u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk0);
                w0 = __ldg(&p32[lane]);
                if (lane < 2u) w1 = __ldg(&p32[32u + lane]);
            } else {
                uint16_t head16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk0)) : 0u;
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk0 + 2u);
                uint32_t r0 = __ldg(&p32[lane]);
                uint32_t r1 = (lane == 0u) ? __ldg(&p32[32u]) : 0u;
                uint16_t tail16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk0 + 134u)) : 0u;
                uint32_t r0_prev = __shfl_up_sync(0xFFFFFFFFu, r0, 1);
                w0 = ((lane == 0u) ? (uint32_t)head16 : (r0_prev >> 16)) | (r0 << 16);
                uint32_t r0_last = __shfl_sync(0xFFFFFFFFu, r0, 31);
                uint32_t r1_0 = __shfl_sync(0xFFFFFFFFu, r1, 0);
                uint32_t t16_0 = __shfl_sync(0xFFFFFFFFu, (uint32_t)tail16, 0);
                if (lane == 0u) w1 = (r0_last >> 16) | (r1_0 << 16);
                else if (lane == 1u) w1 = (r1_0 >> 16) | (t16_0 << 16);
            }
            uint32_t bi = lane >> 3;
            uint32_t d_src = (bi == 0u) ? 0u : ((bi == 1u) ? 8u : ((bi == 2u) ? 17u : 25u));
            uint32_t d_raw = __shfl_sync(0xFFFFFFFFu, w0, (int)d_src);
            uint16_t d_bits = (bi & 1u) ? (uint16_t)(d_raw >> 16) : (uint16_t)(d_raw & 0xFFFFu);
            float d = __half2float(__ushort_as_half(d_bits));

            uint32_t off = lane * 4u + 2u + bi * 2u;
            uint32_t wi = off >> 2;
            uint32_t s_a = (wi < 32u) ? wi : 0u;
            uint32_t s_b = ((wi + 1u) < 32u) ? (wi + 1u) : 0u;
            uint32_t w1_src = (wi >= 32u) ? (wi - 32u) : 0u;
            uint32_t wa0 = __shfl_sync(0xFFFFFFFFu, w0, (int)s_a);
            uint32_t wb0 = __shfl_sync(0xFFFFFFFFu, w0, (int)s_b);
            uint32_t wa1 = __shfl_sync(0xFFFFFFFFu, w1, (int)w1_src);
            uint32_t wa = (wi >= 32u) ? wa1 : wa0;
            uint32_t q_packed = ((bi & 1u) == 0u) ? ((wa >> 16) | (wb0 << 16)) : wa;

            int x_q4 = __ldg(&Xq_i32[(size_t)b * 8u + lane]);
            int idot = __dp4a((int)q_packed, x_q4, 0);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
            if ((lane & 7u) == 0u) {
                float dx = __ldg(&Xds[b + bi]).x;
                acc = fmaf(d * dx, (float)idot, acc);
            }
        }
        for (; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 34u;
            float d = cg_ggml_f16_le(blk);
            int q_packed = (lane < 8u) ? (int)cg_ggml_le32(blk + 2u + lane * 4u) : 0;
            int x_q4 = (lane < 8u) ? __ldg(&Xq_i32[(size_t)b * 8u + lane]) : 0;
            int idot = (lane < 8u) ? __dp4a(q_packed, x_q4, 0) : 0;
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
            if (lane == 0u) {
                float dx = __ldg(&Xds[b]).x;
                acc = fmaf(d * dx, (float)idot, acc);
            }
        }

        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

__device__ __forceinline__ float cg_q8_0_block4_dot(
    const uint8_t* __restrict__ blk0,
    uint32_t lane,
    uint32_t bi,
    int x_q4,
    float dx
) {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    if ((((uintptr_t)blk0) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk0);
        w0 = __ldg(&p32[lane]);
        if (lane < 2u) w1 = __ldg(&p32[32u + lane]);
    } else {
        uint16_t head16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk0)) : 0u;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk0 + 2u);
        uint32_t r0 = __ldg(&p32[lane]);
        uint32_t r1 = (lane == 0u) ? __ldg(&p32[32u]) : 0u;
        uint16_t tail16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk0 + 134u)) : 0u;
        uint32_t r0_prev = __shfl_up_sync(0xFFFFFFFFu, r0, 1);
        w0 = ((lane == 0u) ? (uint32_t)head16 : (r0_prev >> 16)) | (r0 << 16);
        uint32_t r0_last = __shfl_sync(0xFFFFFFFFu, r0, 31);
        uint32_t r1_0 = __shfl_sync(0xFFFFFFFFu, r1, 0);
        uint32_t t16_0 = __shfl_sync(0xFFFFFFFFu, (uint32_t)tail16, 0);
        if (lane == 0u) w1 = (r0_last >> 16) | (r1_0 << 16);
        else if (lane == 1u) w1 = (r1_0 >> 16) | (t16_0 << 16);
    }
    uint32_t d_src = (bi == 0u) ? 0u : ((bi == 1u) ? 8u : ((bi == 2u) ? 17u : 25u));
    uint32_t d_raw = __shfl_sync(0xFFFFFFFFu, w0, (int)d_src);
    uint16_t d_bits = (bi & 1u) ? (uint16_t)(d_raw >> 16) : (uint16_t)(d_raw & 0xFFFFu);
    float d = __half2float(__ushort_as_half(d_bits));

    uint32_t off = lane * 4u + 2u + bi * 2u;
    uint32_t wi = off >> 2;
    uint32_t s_a = (wi < 32u) ? wi : 0u;
    uint32_t s_b = ((wi + 1u) < 32u) ? (wi + 1u) : 0u;
    uint32_t w1_src = (wi >= 32u) ? (wi - 32u) : 0u;
    uint32_t wa0 = __shfl_sync(0xFFFFFFFFu, w0, (int)s_a);
    uint32_t wb0 = __shfl_sync(0xFFFFFFFFu, w0, (int)s_b);
    uint32_t wa1 = __shfl_sync(0xFFFFFFFFu, w1, (int)w1_src);
    uint32_t wa = (wi >= 32u) ? wa1 : wa0;
    uint32_t q_packed = ((bi & 1u) == 0u) ? ((wa >> 16) | (wb0 << 16)) : wa;

    int idot = __dp4a((int)q_packed, x_q4, 0);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
    return ((lane & 7u) == 0u) ? (d * dx * (float)idot) : 0.0f;
}

/* 2 rows/warp (8 rows/block) Q8_0 x Q8_1 __dp4a GEMV: halves X_q8_1 / Xds traffic */
__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q8_0_dp4a_2r(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* rb0 = W + (size_t)row0 * row_bytes;
        const uint8_t* rb1 = has1 ? (W + (size_t)row1 * row_bytes) : rb0;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 5;
        uint32_t bi = lane >> 3;
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t b = 0u;

        if ((((uintptr_t)rb0) & 1u) == 0u && (((uintptr_t)rb1) & 1u) == 0u) {
            for (; b + 3u < n_blocks; b += 4u) {
                int x_q4 = __ldg(&Xq_i32[(size_t)b * 8u + lane]);
                float dx = ((lane & 7u) == 0u) ? __ldg(&Xds[b + bi]).x : 0.0f;
                acc0 += cg_q8_0_block4_dot(rb0 + (size_t)b * 34u, lane, bi, x_q4, dx);
                if (has1) {
                    acc1 += cg_q8_0_block4_dot(rb1 + (size_t)b * 34u, lane, bi, x_q4, dx);
                }
            }
        }
        for (; b < n_blocks; ++b) {
            int x_q4 = (lane < 8u) ? __ldg(&Xq_i32[(size_t)b * 8u + lane]) : 0;
            float dx = (lane == 0u) ? __ldg(&Xds[b]).x : 0.0f;
            {
                const uint8_t* blk = rb0 + (size_t)b * 34u;
                float d = cg_ggml_f16_le(blk);
                int q_packed = (lane < 8u) ? (int)cg_ggml_le32(blk + 2u + lane * 4u) : 0;
                int idot = (lane < 8u) ? __dp4a(q_packed, x_q4, 0) : 0;
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                if (lane == 0u) acc0 = fmaf(d * dx, (float)idot, acc0);
            }
            if (has1) {
                const uint8_t* blk = rb1 + (size_t)b * 34u;
                float d = cg_ggml_f16_le(blk);
                int q_packed = (lane < 8u) ? (int)cg_ggml_le32(blk + 2u + lane * 4u) : 0;
                int idot = (lane < 8u) ? __dp4a(q_packed, x_q4, 0) : 0;
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                if (lane == 0u) acc1 = fmaf(d * dx, (float)idot, acc1);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += __ldg(&B[row0]);
            if (add_residual) Y[row0] += acc0; else Y[row0] = acc0;
            if (has1) {
                if (has_bias) acc1 += __ldg(&B[row1]);
                if (add_residual) Y[row1] += acc1; else Y[row1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q4_k_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;

    cg_pdl_wait();

    if (row < out_dim) {
        const uint8_t* rb = W + (size_t)row * row_bytes;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 8;
        uint32_t c = lane >> 3;
        uint32_t l = lane & 7u;
        float acc = 0.0f;

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 144u;
            float d, dmin;
            uint32_t q4, sc1, mn1, sc2, mn2;
            if ((((uintptr_t)blk) & 3u) == 0u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
                uint32_t hdr = (lane < 4u) ? __ldg(&p32[lane]) : 0u;
                uint32_t d_dmin = __shfl_sync(0xFFFFFFFFu, hdr, 0);
                uint32_t s0 = __shfl_sync(0xFFFFFFFFu, hdr, 1);
                uint32_t s1 = __shfl_sync(0xFFFFFFFFu, hdr, 2);
                uint32_t s2 = __shfl_sync(0xFFFFFFFFu, hdr, 3);
                d = __half2float(__ushort_as_half((uint16_t)(d_dmin & 0xFFFFu)));
                dmin = __half2float(__ushort_as_half((uint16_t)(d_dmin >> 16)));
                q4 = __ldg(&p32[4u + lane]);
                if (c < 2u) {
                    uint32_t sh_lo = (c * 2u) * 8u;
                    uint32_t sh_hi = (c * 2u + 1u) * 8u;
                    sc1 = (s0 >> sh_lo) & 63u;
                    mn1 = (s1 >> sh_lo) & 63u;
                    sc2 = (s0 >> sh_hi) & 63u;
                    mn2 = (s1 >> sh_hi) & 63u;
                } else {
                    uint32_t k0 = (c - 2u) * 2u;
                    uint32_t sh0 = k0 * 8u;
                    uint32_t sh1 = (k0 + 1u) * 8u;
                    sc1 = ((s2 >> sh0) & 0x0Fu) | (((s0 >> (sh0 + 6u)) & 0x03u) << 4);
                    mn1 = ((s2 >> (sh0 + 4u)) & 0x0Fu) | (((s1 >> (sh0 + 6u)) & 0x03u) << 4);
                    sc2 = ((s2 >> sh1) & 0x0Fu) | (((s0 >> (sh1 + 6u)) & 0x03u) << 4);
                    mn2 = ((s2 >> (sh1 + 4u)) & 0x0Fu) | (((s1 >> (sh1 + 6u)) & 0x03u) << 4);
                }
            } else {
                d = cg_ggml_f16_le(blk);
                dmin = cg_ggml_f16_le(blk + 2u);
                uint8_t sc1_b, mn1_b, sc2_b, mn2_b;
                cg_ggml_decode_q4k_scale_min((int)(c * 2u), blk + 4u, &sc1_b, &mn1_b);
                cg_ggml_decode_q4k_scale_min((int)(c * 2u + 1u), blk + 4u, &sc2_b, &mn2_b);
                sc1 = sc1_b; mn1 = mn1_b; sc2 = sc2_b; mn2 = mn2_b;
                q4 = cg_ggml_le32(blk + 16u + lane * 4u);
            }

            uint32_t x32_base = b * 64u + c * 16u + l;
            int x_lo = __ldg(&Xq_i32[x32_base]);
            int x_hi = __ldg(&Xq_i32[x32_base + 8u]);
            int idot1 = __dp4a((int)(q4 & 0x0F0F0F0Fu), x_lo, 0);
            int idot2 = __dp4a((int)((q4 >> 4) & 0x0F0F0F0Fu), x_hi, 0);
            idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 1);
            idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 2);
            idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 4);
            idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 1);
            idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 2);
            idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 4);
            if (l == 0u) {
                float2 xds1 = __ldg(&Xds[b * 8u + c * 2u]);
                float2 xds2 = __ldg(&Xds[b * 8u + c * 2u + 1u]);
                acc += fmaf(d * (float)sc1 * xds1.x, (float)idot1, -dmin * (float)mn1 * xds1.y);
                acc += fmaf(d * (float)sc2 * xds2.x, (float)idot2, -dmin * (float)mn2 * xds2.y);
            }
        }

        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

/* Vectorized 16B-load 2-rows/warp GGML F16/BF16/F32 GEMV kernels (reuses X across 2 rows/warp) */
__device__ __forceinline__ float2 cg_bf16x2_to_float2(uint32_t pair) {
    uint32_t lo = (pair & 0xFFFFu) << 16;
    uint32_t hi = (pair & 0xFFFF0000u);
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_f16_2r(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* W0 = W + (size_t)row0 * row_bytes;
        const uint8_t* W1 = has1 ? (W + (size_t)row1 * row_bytes) : W0;
        float acc0 = 0.0f, acc1 = 0.0f;

        if ((in_dim & 7u) == 0u &&
            (((uintptr_t)X) & 15u) == 0u &&
            (((uintptr_t)W0) & 15u) == 0u &&
            (((uintptr_t)W1) & 15u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            const uint4* W0_8 = reinterpret_cast<const uint4*>(W0);
            const uint4* W1_8 = reinterpret_cast<const uint4*>(W1);
            uint32_t in8 = in_dim >> 3;
            for (uint32_t i = lane; i < in8; i += 32u) {
                float4 xa = __ldg(&X4[i * 2u]);
                float4 xb = __ldg(&X4[i * 2u + 1u]);
                uint4 q0 = __ldg(&W0_8[i]);
                __half2 h0[4];
                memcpy(h0, &q0, sizeof(h0));
                float2 a0 = __half22float2(h0[0]), b0 = __half22float2(h0[1]);
                float2 c0 = __half22float2(h0[2]), d0 = __half22float2(h0[3]);
                acc0 += a0.x * xa.x + a0.y * xa.y + b0.x * xa.z + b0.y * xa.w
                      + c0.x * xb.x + c0.y * xb.y + d0.x * xb.z + d0.y * xb.w;
                if (has1) {
                    uint4 q1 = __ldg(&W1_8[i]);
                    __half2 h1[4];
                    memcpy(h1, &q1, sizeof(h1));
                    float2 a1 = __half22float2(h1[0]), b1 = __half22float2(h1[1]);
                    float2 c1 = __half22float2(h1[2]), d1 = __half22float2(h1[3]);
                    acc1 += a1.x * xa.x + a1.y * xa.y + b1.x * xa.z + b1.y * xa.w
                          + c1.x * xb.x + c1.y * xb.y + d1.x * xb.z + d1.y * xb.w;
                }
            }
        } else {
            for (uint32_t i = lane; i < in_dim; i += 32u) {
                float xv = __ldg(&X[i]);
                acc0 = fmaf(cg_ggml_f16_le(W0 + (size_t)i * 2u), xv, acc0);
                if (has1) acc1 = fmaf(cg_ggml_f16_le(W1 + (size_t)i * 2u), xv, acc1);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += __ldg(&B[row0]);
            if (add_residual) Y[row0] += acc0; else Y[row0] = acc0;
            if (has1) {
                if (has_bias) acc1 += __ldg(&B[row1]);
                if (add_residual) Y[row1] += acc1; else Y[row1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_bf16_2r(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* W0 = W + (size_t)row0 * row_bytes;
        const uint8_t* W1 = has1 ? (W + (size_t)row1 * row_bytes) : W0;
        float acc0 = 0.0f, acc1 = 0.0f;

        if ((in_dim & 7u) == 0u &&
            (((uintptr_t)X) & 15u) == 0u &&
            (((uintptr_t)W0) & 15u) == 0u &&
            (((uintptr_t)W1) & 15u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            const uint4* W0_8 = reinterpret_cast<const uint4*>(W0);
            const uint4* W1_8 = reinterpret_cast<const uint4*>(W1);
            uint32_t in8 = in_dim >> 3;
            for (uint32_t i = lane; i < in8; i += 32u) {
                float4 xa = __ldg(&X4[i * 2u]);
                float4 xb = __ldg(&X4[i * 2u + 1u]);
                uint4 q0 = __ldg(&W0_8[i]);
                float2 a0 = cg_bf16x2_to_float2(q0.x), b0 = cg_bf16x2_to_float2(q0.y);
                float2 c0 = cg_bf16x2_to_float2(q0.z), d0 = cg_bf16x2_to_float2(q0.w);
                acc0 += a0.x * xa.x + a0.y * xa.y + b0.x * xa.z + b0.y * xa.w
                      + c0.x * xb.x + c0.y * xb.y + d0.x * xb.z + d0.y * xb.w;
                if (has1) {
                    uint4 q1 = __ldg(&W1_8[i]);
                    float2 a1 = cg_bf16x2_to_float2(q1.x), b1 = cg_bf16x2_to_float2(q1.y);
                    float2 c1 = cg_bf16x2_to_float2(q1.z), d1 = cg_bf16x2_to_float2(q1.w);
                    acc1 += a1.x * xa.x + a1.y * xa.y + b1.x * xa.z + b1.y * xa.w
                          + c1.x * xb.x + c1.y * xb.y + d1.x * xb.z + d1.y * xb.w;
                }
            }
        } else {
            for (uint32_t i = lane; i < in_dim; i += 32u) {
                float xv = __ldg(&X[i]);
                acc0 = fmaf(cg_ggml_bf16_le(W0 + (size_t)i * 2u), xv, acc0);
                if (has1) acc1 = fmaf(cg_ggml_bf16_le(W1 + (size_t)i * 2u), xv, acc1);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += __ldg(&B[row0]);
            if (add_residual) Y[row0] += acc0; else Y[row0] = acc0;
            if (has1) {
                if (has_bias) acc1 += __ldg(&B[row1]);
                if (add_residual) Y[row1] += acc1; else Y[row1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_f32_2r(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* W0 = W + (size_t)row0 * row_bytes;
        const uint8_t* W1 = has1 ? (W + (size_t)row1 * row_bytes) : W0;
        float acc0 = 0.0f, acc1 = 0.0f;

        if ((in_dim & 3u) == 0u &&
            (((uintptr_t)X) & 15u) == 0u &&
            (((uintptr_t)W0) & 15u) == 0u &&
            (((uintptr_t)W1) & 15u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            const float4* W0_4 = reinterpret_cast<const float4*>(W0);
            const float4* W1_4 = reinterpret_cast<const float4*>(W1);
            uint32_t in4 = in_dim >> 2;
            for (uint32_t i = lane; i < in4; i += 32u) {
                float4 xv = __ldg(&X4[i]);
                float4 w0 = __ldg(&W0_4[i]);
                acc0 += w0.x * xv.x + w0.y * xv.y + w0.z * xv.z + w0.w * xv.w;
                if (has1) {
                    float4 w1 = __ldg(&W1_4[i]);
                    acc1 += w1.x * xv.x + w1.y * xv.y + w1.z * xv.z + w1.w * xv.w;
                }
            }
        } else {
            for (uint32_t i = lane; i < in_dim; i += 32u) {
                float xv = __ldg(&X[i]);
                acc0 = fmaf(cg_ggml_f32_le(W0 + (size_t)i * 4u), xv, acc0);
                if (has1) acc1 = fmaf(cg_ggml_f32_le(W1 + (size_t)i * 4u), xv, acc1);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += __ldg(&B[row0]);
            if (add_residual) Y[row0] += acc0; else Y[row0] = acc0;
            if (has1) {
                if (has_bias) acc1 += __ldg(&B[row1]);
                if (add_residual) Y[row1] += acc1; else Y[row1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

/* 1 row/warp, 2 warps/block (64 threads) F32 GEMV for small out_dim (e.g. ple_gate 256x2560)
 * so 256 rows spawn 128 blocks and saturate all 84 SMs on RTX 5080. */
__global__ __launch_bounds__(64, 8) void ck_gemv_ggml_f32_1r(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 2u + warp;

    cg_pdl_wait();

    if (row < out_dim) {
        const uint8_t* W0 = W + (size_t)row * row_bytes;
        float acc = 0.0f;
        if ((in_dim & 3u) == 0u && (((uintptr_t)X) & 15u) == 0u && (((uintptr_t)W0) & 15u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            const float4* W4 = reinterpret_cast<const float4*>(W0);
            uint32_t in4 = in_dim >> 2;
            for (uint32_t i = lane; i < in4; i += 32u) {
                float4 xv = __ldg(&X4[i]);
                float4 wv = __ldg(&W4[i]);
                acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        } else {
            for (uint32_t i = lane; i < in_dim; i += 32u) {
                acc = fmaf(cg_ggml_f32_le(W0 + (size_t)i * 4u), __ldg(&X[i]), acc);
            }
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

__device__ __forceinline__ float cg_q4k_fast_block_dot(
    const uint8_t* __restrict__ blk,
    uint32_t c4,
    uint32_t h2,
    uint32_t q_byte_off,
    int4 xlo,
    int4 xhi,
    float2 xds1,
    float2 xds2
) {
    float d, dmin;
    uint32_t sc1, mn1, sc2, mn2;
    uint4 qv;
    if ((((uintptr_t)blk) & 15u) == 0u) {
        uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
        dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
        uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
        if (c4 < 2u) {
            uint32_t sh_lo = (c4 * 2u) * 8u;
            uint32_t sh_hi = (c4 * 2u + 1u) * 8u;
            sc1 = (s0 >> sh_lo) & 63u;
            mn1 = (s1 >> sh_lo) & 63u;
            sc2 = (s0 >> sh_hi) & 63u;
            mn2 = (s1 >> sh_hi) & 63u;
        } else {
            uint32_t k0 = (c4 - 2u) * 2u;
            uint32_t sh0 = k0 * 8u;
            uint32_t sh1 = (k0 + 1u) * 8u;
            sc1 = ((s2 >> sh0) & 0x0Fu) | (((s0 >> (sh0 + 6u)) & 0x03u) << 4);
            mn1 = ((s2 >> (sh0 + 4u)) & 0x0Fu) | (((s1 >> (sh0 + 6u)) & 0x03u) << 4);
            sc2 = ((s2 >> sh1) & 0x0Fu) | (((s0 >> (sh1 + 6u)) & 0x03u) << 4);
            mn2 = ((s2 >> (sh1 + 4u)) & 0x0Fu) | (((s1 >> (sh1 + 6u)) & 0x03u) << 4);
        }
        qv = __ldg(reinterpret_cast<const uint4*>(blk + q_byte_off));
    } else {
        d = cg_ggml_f16_le(blk);
        dmin = cg_ggml_f16_le(blk + 2u);
        uint8_t sc1_b, mn1_b, sc2_b, mn2_b;
        cg_ggml_decode_q4k_scale_min((int)(c4 * 2u), blk + 4u, &sc1_b, &mn1_b);
        cg_ggml_decode_q4k_scale_min((int)(c4 * 2u + 1u), blk + 4u, &sc2_b, &mn2_b);
        sc1 = sc1_b; mn1 = mn1_b; sc2 = sc2_b; mn2 = mn2_b;
        const uint8_t* qp = blk + q_byte_off;
        qv.x = cg_ggml_le32(qp);
        qv.y = cg_ggml_le32(qp + 4u);
        qv.z = cg_ggml_le32(qp + 8u);
        qv.w = cg_ggml_le32(qp + 12u);
    }
    int idot1 = __dp4a((int)(qv.x & 0x0F0F0F0Fu), xlo.x,
                __dp4a((int)(qv.y & 0x0F0F0F0Fu), xlo.y,
                __dp4a((int)(qv.z & 0x0F0F0F0Fu), xlo.z,
                __dp4a((int)(qv.w & 0x0F0F0F0Fu), xlo.w, 0))));
    int idot2 = __dp4a((int)((qv.x >> 4) & 0x0F0F0F0Fu), xhi.x,
                __dp4a((int)((qv.y >> 4) & 0x0F0F0F0Fu), xhi.y,
                __dp4a((int)((qv.z >> 4) & 0x0F0F0F0Fu), xhi.z,
                __dp4a((int)((qv.w >> 4) & 0x0F0F0F0Fu), xhi.w, 0))));
    idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 1);
    idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 1);
    if (h2 == 0u) {
        return fmaf(d * (float)sc1 * xds1.x, (float)idot1, -dmin * (float)mn1 * xds1.y)
             + fmaf(d * (float)sc2 * xds2.x, (float)idot2, -dmin * (float)mn2 * xds2.y);
    }
    return 0.0f;
}

__device__ __forceinline__ float cg_q4k_tail_block_dot(
    const uint8_t* __restrict__ blk,
    uint32_t lane,
    uint32_t c,
    uint32_t l,
    int x_lo,
    int x_hi,
    float2 xds1,
    float2 xds2
) {
    float d, dmin;
    uint32_t q4, sc1, mn1, sc2, mn2;
    if ((((uintptr_t)blk) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
        uint32_t hdr = (lane < 4u) ? __ldg(&p32[lane]) : 0u;
        uint32_t d_dmin = __shfl_sync(0xFFFFFFFFu, hdr, 0);
        uint32_t s0 = __shfl_sync(0xFFFFFFFFu, hdr, 1);
        uint32_t s1 = __shfl_sync(0xFFFFFFFFu, hdr, 2);
        uint32_t s2 = __shfl_sync(0xFFFFFFFFu, hdr, 3);
        d = __half2float(__ushort_as_half((uint16_t)(d_dmin & 0xFFFFu)));
        dmin = __half2float(__ushort_as_half((uint16_t)(d_dmin >> 16)));
        q4 = __ldg(&p32[4u + lane]);
        if (c < 2u) {
            uint32_t sh_lo = (c * 2u) * 8u;
            uint32_t sh_hi = (c * 2u + 1u) * 8u;
            sc1 = (s0 >> sh_lo) & 63u;
            mn1 = (s1 >> sh_lo) & 63u;
            sc2 = (s0 >> sh_hi) & 63u;
            mn2 = (s1 >> sh_hi) & 63u;
        } else {
            uint32_t k0 = (c - 2u) * 2u;
            uint32_t sh0 = k0 * 8u;
            uint32_t sh1 = (k0 + 1u) * 8u;
            sc1 = ((s2 >> sh0) & 0x0Fu) | (((s0 >> (sh0 + 6u)) & 0x03u) << 4);
            mn1 = ((s2 >> (sh0 + 4u)) & 0x0Fu) | (((s1 >> (sh0 + 6u)) & 0x03u) << 4);
            sc2 = ((s2 >> sh1) & 0x0Fu) | (((s0 >> (sh1 + 6u)) & 0x03u) << 4);
            mn2 = ((s2 >> (sh1 + 4u)) & 0x0Fu) | (((s1 >> (sh1 + 6u)) & 0x03u) << 4);
        }
    } else {
        d = cg_ggml_f16_le(blk);
        dmin = cg_ggml_f16_le(blk + 2u);
        uint8_t sc1_b, mn1_b, sc2_b, mn2_b;
        cg_ggml_decode_q4k_scale_min((int)(c * 2u), blk + 4u, &sc1_b, &mn1_b);
        cg_ggml_decode_q4k_scale_min((int)(c * 2u + 1u), blk + 4u, &sc2_b, &mn2_b);
        sc1 = sc1_b; mn1 = mn1_b; sc2 = sc2_b; mn2 = mn2_b;
        q4 = cg_ggml_le32(blk + 16u + lane * 4u);
    }
    int idot1 = __dp4a((int)(q4 & 0x0F0F0F0Fu), x_lo, 0);
    int idot2 = __dp4a((int)((q4 >> 4) & 0x0F0F0F0Fu), x_hi, 0);
    idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 1);
    idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 2);
    idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 4);
    idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 1);
    idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 2);
    idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 4);
    if (l == 0u) {
        return fmaf(d * (float)sc1 * xds1.x, (float)idot1, -dmin * (float)mn1 * xds1.y)
             + fmaf(d * (float)sc2 * xds2.x, (float)idot2, -dmin * (float)mn2 * xds2.y);
    }
    return 0.0f;
}

/* 2 rows/warp (8 rows/block) Q4_K x Q8_1 __dp4a GEMV: halves X_q8_1 / Xds traffic on large matrices */
__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q4_k_dp4a_2r(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* rb0 = W + (size_t)row0 * row_bytes;
        const uint8_t* rb1 = has1 ? (W + (size_t)row1 * row_bytes) : rb0;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 8;
        uint32_t n_blocks4 = n_blocks & ~3u;
        uint32_t b_local = lane >> 3;
        uint32_t t8 = lane & 7u;
        uint32_t c4 = t8 >> 1;
        uint32_t h2 = t8 & 1u;
        uint32_t q_byte_off = 16u + c4 * 32u + h2 * 16u;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (uint32_t bb = 0u; bb < n_blocks4; bb += 4u) {
            uint32_t b = bb + b_local;
            uint32_t x32_base = b * 64u + c4 * 16u + h2 * 4u;
            int4 xlo = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x32_base]));
            int4 xhi = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x32_base + 8u]));
            float2 xds1 = (h2 == 0u) ? __ldg(&Xds[b * 8u + c4 * 2u]) : make_float2(0.0f, 0.0f);
            float2 xds2 = (h2 == 0u) ? __ldg(&Xds[b * 8u + c4 * 2u + 1u]) : make_float2(0.0f, 0.0f);
            acc0 += cg_q4k_fast_block_dot(rb0 + (size_t)b * 144u, c4, h2, q_byte_off, xlo, xhi, xds1, xds2);
            if (has1) {
                acc1 += cg_q4k_fast_block_dot(rb1 + (size_t)b * 144u, c4, h2, q_byte_off, xlo, xhi, xds1, xds2);
            }
        }

        uint32_t c = lane >> 3;
        uint32_t l = lane & 7u;
        for (uint32_t b = n_blocks4; b < n_blocks; ++b) {
            uint32_t x32_base = b * 64u + c * 16u + l;
            int x_lo = __ldg(&Xq_i32[x32_base]);
            int x_hi = __ldg(&Xq_i32[x32_base + 8u]);
            float2 xds1 = (l == 0u) ? __ldg(&Xds[b * 8u + c * 2u]) : make_float2(0.0f, 0.0f);
            float2 xds2 = (l == 0u) ? __ldg(&Xds[b * 8u + c * 2u + 1u]) : make_float2(0.0f, 0.0f);
            acc0 += cg_q4k_tail_block_dot(rb0 + (size_t)b * 144u, lane, c, l, x_lo, x_hi, xds1, xds2);
            if (has1) {
                acc1 += cg_q4k_tail_block_dot(rb1 + (size_t)b * 144u, lane, c, l, x_lo, x_hi, xds1, xds2);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += __ldg(&B[row0]);
            if (add_residual) Y[row0] += acc0; else Y[row0] = acc0;
            if (has1) {
                if (has_bias) acc1 += __ldg(&B[row1]);
                if (add_residual) Y[row1] += acc1; else Y[row1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q6_k_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;

    cg_pdl_wait();

    if (row < out_dim) {
        const uint8_t* rb = W + (size_t)row * row_bytes;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 8;
        uint32_t h_idx = lane >> 4;
        uint32_t l_blk = (lane >> 3) & 1u;
        uint32_t is_c = (lane >> 2) & 1u;
        uint32_t sc_shift = (is_c + l_blk * 2u) * 8u;
        uint32_t qh_bit_base = l_blk * 2u;
        uint32_t x_base = h_idx * 128u + l_blk * 32u + (lane & 7u) * 4u;
        float acc = 0.0f;

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 210u;
            uint32_t ql_w = 0u, qh_w = 0u, sc_w0 = 0u, sc_w1 = 0u;
            float d = 0.0f;
            if ((((uintptr_t)blk) & 3u) == 0u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
                ql_w = __ldg(&p32[lane]);
                uint32_t qh_load = (lane < 16u) ? __ldg(&p32[32u + lane]) : 0u;
                uint32_t sc_load = (lane < 4u) ? __ldg(&p32[48u + lane]) : 0u;
                d = cg_ggml_f16_le(blk + 208u);
                qh_w = __shfl_sync(0xFFFFFFFFu, qh_load, (int)((h_idx << 3) | (lane & 7u)));
                sc_w0 = __shfl_sync(0xFFFFFFFFu, sc_load, (int)(h_idx * 2u));
                sc_w1 = __shfl_sync(0xFFFFFFFFu, sc_load, (int)(h_idx * 2u + 1u));
            } else if ((((uintptr_t)blk) & 1u) == 0u) {
                uint16_t head16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk)) : 0u;
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2u);
                uint32_t w0 = __ldg(&p32[lane]);
                uint32_t w1 = (lane < 20u) ? __ldg(&p32[32u + lane]) : 0u;
                uint32_t w0_prev = __shfl_up_sync(0xFFFFFFFFu, w0, 1);
                ql_w = ((lane == 0u) ? (uint32_t)head16 : (w0_prev >> 16)) | (w0 << 16);
                uint32_t w0_last = __shfl_sync(0xFFFFFFFFu, w0, 31);
                uint32_t w1_prev = __shfl_up_sync(0xFFFFFFFFu, w1, 1);
                uint32_t tail_w = ((lane == 0u) ? (w0_last >> 16) : (w1_prev >> 16)) | (w1 << 16);
                uint32_t d_raw = __shfl_sync(0xFFFFFFFFu, w1, 19);
                d = __half2float(__ushort_as_half((uint16_t)(d_raw >> 16)));
                qh_w = __shfl_sync(0xFFFFFFFFu, tail_w, (int)((h_idx << 3) | (lane & 7u)));
                sc_w0 = __shfl_sync(0xFFFFFFFFu, tail_w, (int)(16u + h_idx * 2u));
                sc_w1 = __shfl_sync(0xFFFFFFFFu, tail_w, (int)(16u + h_idx * 2u + 1u));
            } else {
                ql_w = cg_ggml_le32(blk + lane * 4u);
                qh_w = cg_ggml_le32(blk + 128u + ((h_idx << 3) | (lane & 7u)) * 4u);
                sc_w0 = cg_ggml_le32(blk + 192u + h_idx * 8u);
                sc_w1 = cg_ggml_le32(blk + 192u + (h_idx * 2u + 1u) * 4u);
                d = cg_ggml_f16_le(blk + 208u);
            }

            float s_lo = (float)(int8_t)((sc_w0 >> sc_shift) & 0xFFu);
            float s_hi = (float)(int8_t)((sc_w1 >> sc_shift) & 0xFFu);
            uint32_t u6_lo = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> qh_bit_base) & 0x03030303u) << 4);
            uint32_t u6_hi = ((ql_w >> 4) & 0x0F0F0F0Fu) | (((qh_w >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
            int q6_lo = (int)((u6_lo + 0x60606060u) ^ 0x80808080u);
            int q6_hi = (int)((u6_hi + 0x60606060u) ^ 0x80808080u);

            int x_lo = __ldg(&Xq_i32[b * 64u + (x_base >> 2)]);
            int x_hi = __ldg(&Xq_i32[b * 64u + ((x_base + 64u) >> 2)]);
            int d_lo = __dp4a(q6_lo, x_lo, 0);
            int d_hi = __dp4a(q6_hi, x_hi, 0);
            d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 1);
            d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 2);
            d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 1);
            d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 2);
            float b_acc = 0.0f;
            if ((lane & 3u) == 0u) {
                uint32_t q8_idx_lo = b * 8u + h_idx * 4u + l_blk;
                float dx_lo = __ldg(&Xds[q8_idx_lo]).x;
                float dx_hi = __ldg(&Xds[q8_idx_lo + 2u]).x;
                b_acc = fmaf(s_lo * dx_lo, (float)d_lo, s_hi * dx_hi * (float)d_hi);
            }
            acc = fmaf(d, b_acc, acc);
        }

        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

__device__ __forceinline__ float cg_q6_k_block_dot(
    const uint8_t* __restrict__ blk,
    uint32_t lane,
    uint32_t h_idx,
    uint32_t sc_shift,
    uint32_t qh_bit_base,
    int x_lo,
    int x_hi,
    float dx_lo,
    float dx_hi
) {
    uint32_t ql_w = 0u, qh_w = 0u, sc_w0 = 0u, sc_w1 = 0u;
    float d = 0.0f;
    if ((((uintptr_t)blk) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
        ql_w = __ldg(&p32[lane]);
        uint32_t qh_load = (lane < 16u) ? __ldg(&p32[32u + lane]) : 0u;
        uint32_t sc_load = (lane < 4u) ? __ldg(&p32[48u + lane]) : 0u;
        d = cg_ggml_f16_le(blk + 208u);
        qh_w = __shfl_sync(0xFFFFFFFFu, qh_load, (int)((h_idx << 3) | (lane & 7u)));
        sc_w0 = __shfl_sync(0xFFFFFFFFu, sc_load, (int)(h_idx * 2u));
        sc_w1 = __shfl_sync(0xFFFFFFFFu, sc_load, (int)(h_idx * 2u + 1u));
    } else if ((((uintptr_t)blk) & 1u) == 0u) {
        uint16_t head16 = (lane == 0u) ? __ldg(reinterpret_cast<const uint16_t*>(blk)) : 0u;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2u);
        uint32_t w0 = __ldg(&p32[lane]);
        uint32_t w1 = (lane < 20u) ? __ldg(&p32[32u + lane]) : 0u;
        uint32_t w0_prev = __shfl_up_sync(0xFFFFFFFFu, w0, 1);
        ql_w = ((lane == 0u) ? (uint32_t)head16 : (w0_prev >> 16)) | (w0 << 16);
        uint32_t w0_last = __shfl_sync(0xFFFFFFFFu, w0, 31);
        uint32_t w1_prev = __shfl_up_sync(0xFFFFFFFFu, w1, 1);
        uint32_t tail_w = ((lane == 0u) ? (w0_last >> 16) : (w1_prev >> 16)) | (w1 << 16);
        uint32_t d_raw = __shfl_sync(0xFFFFFFFFu, w1, 19);
        d = __half2float(__ushort_as_half((uint16_t)(d_raw >> 16)));
        qh_w = __shfl_sync(0xFFFFFFFFu, tail_w, (int)((h_idx << 3) | (lane & 7u)));
        sc_w0 = __shfl_sync(0xFFFFFFFFu, tail_w, (int)(16u + h_idx * 2u));
        sc_w1 = __shfl_sync(0xFFFFFFFFu, tail_w, (int)(16u + h_idx * 2u + 1u));
    } else {
        ql_w = cg_ggml_le32(blk + lane * 4u);
        qh_w = cg_ggml_le32(blk + 128u + ((h_idx << 3) | (lane & 7u)) * 4u);
        sc_w0 = cg_ggml_le32(blk + 192u + h_idx * 8u);
        sc_w1 = cg_ggml_le32(blk + 192u + (h_idx * 2u + 1u) * 4u);
        d = cg_ggml_f16_le(blk + 208u);
    }

    float s_lo = (float)(int8_t)((sc_w0 >> sc_shift) & 0xFFu);
    float s_hi = (float)(int8_t)((sc_w1 >> sc_shift) & 0xFFu);
    uint32_t u6_lo = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> qh_bit_base) & 0x03030303u) << 4);
    uint32_t u6_hi = ((ql_w >> 4) & 0x0F0F0F0Fu) | (((qh_w >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
    int q6_lo = (int)((u6_lo + 0x60606060u) ^ 0x80808080u);
    int q6_hi = (int)((u6_hi + 0x60606060u) ^ 0x80808080u);

    int d_lo = __dp4a(q6_lo, x_lo, 0);
    int d_hi = __dp4a(q6_hi, x_hi, 0);
    d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 1);
    d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 2);
    d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 1);
    d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 2);
    if ((lane & 3u) == 0u) {
        return d * fmaf(s_lo * dx_lo, (float)d_lo, s_hi * dx_hi * (float)d_hi);
    }
    return 0.0f;
}

/* 2 rows/warp (8 rows/block) Q6_K x Q8_1 __dp4a GEMV: halves X_q8_1 / Xds traffic */
__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q6_k_dp4a_2r(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* rb0 = W + (size_t)row0 * row_bytes;
        const uint8_t* rb1 = has1 ? (W + (size_t)row1 * row_bytes) : rb0;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 8;
        uint32_t h_idx = lane >> 4;
        uint32_t l_blk = (lane >> 3) & 1u;
        uint32_t is_c = (lane >> 2) & 1u;
        uint32_t sc_shift = (is_c + l_blk * 2u) * 8u;
        uint32_t qh_bit_base = l_blk * 2u;
        uint32_t x_base = h_idx * 128u + l_blk * 32u + (lane & 7u) * 4u;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            int x_lo = __ldg(&Xq_i32[b * 64u + (x_base >> 2)]);
            int x_hi = __ldg(&Xq_i32[b * 64u + ((x_base + 64u) >> 2)]);
            uint32_t q8_idx_lo = b * 8u + h_idx * 4u + l_blk;
            float dx_lo = ((lane & 3u) == 0u) ? __ldg(&Xds[q8_idx_lo]).x : 0.0f;
            float dx_hi = ((lane & 3u) == 0u) ? __ldg(&Xds[q8_idx_lo + 2u]).x : 0.0f;
            acc0 += cg_q6_k_block_dot(rb0 + (size_t)b * 210u, lane, h_idx, sc_shift, qh_bit_base, x_lo, x_hi, dx_lo, dx_hi);
            if (has1) {
                acc1 += cg_q6_k_block_dot(rb1 + (size_t)b * 210u, lane, h_idx, sc_shift, qh_bit_base, x_lo, x_hi, dx_lo, dx_hi);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += __ldg(&B[row0]);
            if (add_residual) Y[row0] += acc0; else Y[row0] = acc0;
            if (has1) {
                if (has_bias) acc1 += __ldg(&B[row1]);
                if (add_residual) Y[row1] += acc1; else Y[row1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void ck_dequant_ggml_to_f16(
    uint32_t abi_kind,
    const uint8_t* __restrict__ w,
    __half* __restrict__ dst_f16,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    cg_ggml_dequant_row_f16_lane(abi_kind, w + (size_t)row * row_bytes, dst_f16 + (size_t)row * in_dim, in_dim, lane);
}

__global__ __launch_bounds__(128, 4) void ck_gemm_ggml_batch(
    uint32_t abi_kind,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    cg_gemm_ggml_batch_tiled_device(
        abi_kind, X, W, B, Y, out_dim, in_dim, row_bytes, has_bias, add_residual, batch_size);
}

/* ==================== Phase 2C External Tiered / Biased GGML MoE Kernels ==================== */

__global__ __launch_bounds__(128, 4) void ck_moe_ggml_ext_gate_up(
    const float* __restrict__ X,
    const CgExtExpertExecDesc* __restrict__ descs,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t act_kind,
    float swiglu_limit
) {
    cg_moe_ggml_ext_gate_up_device(X, descs, Out, mi, in_dim, act_kind, swiglu_limit);
}

__global__ __launch_bounds__(128, 4) void ck_moe_ggml_ext_down_reduce(
    const float* __restrict__ Act_all,
    const CgExtExpertExecDesc* __restrict__ descs,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t top_k
) {
    cg_moe_ggml_ext_down_reduce_device(Act_all, descs, top_w, Out, out_dim, in_dim, top_k);
}

static inline int cg_dispatch_ggml_gemv_ext(
    cudaStream_t stream, uint32_t ggml_kind, const float* x, int8_t* xq, float2* xds,
    uint32_t xq_cap, const uint8_t* w, const float* b, float* y,
    uint32_t out_dim, uint32_t in_dim, uint32_t add_residual, const float* dummy_bias
) {
    const float* bias_ptr = b ? b : dummy_bias;
    uint32_t has_b = b ? 1u : 0u;
    size_t rb = cg_ggml_row_bytes_25(ggml_kind, in_dim);
    if (rb > 0u) {
        if (ggml_kind == CG_GGML_F16) {
            ck_gemv_ggml_f16_2r<<<(out_dim + 7u) / 8u, 128, 0, stream>>>(x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            return 1;
        }
        if (ggml_kind == CG_GGML_BF16) {
            ck_gemv_ggml_bf16_2r<<<(out_dim + 7u) / 8u, 128, 0, stream>>>(x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            return 1;
        }
        if (ggml_kind == CG_GGML_F32) {
            if (out_dim <= 512u) {
                ck_gemv_ggml_f32_1r<<<(out_dim + 1u) / 2u, 64, 0, stream>>>(x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            } else {
                ck_gemv_ggml_f32_2r<<<(out_dim + 7u) / 8u, 128, 0, stream>>>(x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            }
            return 1;
        }
    }
    uint32_t gblocks = (out_dim + 3u) / 4u;
    if (!xq || !xds || in_dim == 0u || in_dim > xq_cap || !rb) {
        ck_gemv_ggml_4w<<<gblocks, 128, 0, stream>>>(ggml_kind, x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
        return 0;
    }
    uint32_t qblocks = ((in_dim >> 5) + 3u) / 4u;
    switch (ggml_kind) {
        case CG_GGML_Q4_0:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q4_0_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q4_1:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q4_1_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q5_0:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q5_0_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q5_1:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q5_1_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q8_0:
            ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim);
            if (out_dim >= 1024u) {
                ck_gemv_ggml_q8_0_dp4a_2r<<<(out_dim + 7u) / 8u, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            } else {
                ck_gemv_ggml_q8_0_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            }
            return 1;
        case CG_GGML_Q2_K:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q2_k_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q3_K:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q3_k_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q4_K:
            ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim);
            if (out_dim >= 1024u) {
                ck_gemv_ggml_q4_k_dp4a_2r<<<(out_dim + 7u) / 8u, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            } else {
                ck_gemv_ggml_q4_k_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            }
            return 1;
        case CG_GGML_Q5_K:   ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_q5_k_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_Q6_K:
            ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim);
            if (out_dim >= 1024u) {
                ck_gemv_ggml_q6_k_dp4a_2r<<<(out_dim + 7u) / 8u, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            } else {
                ck_gemv_ggml_q6_k_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            }
            return 1;
        case CG_GGML_IQ4_NL: ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_iq4_nl_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_IQ4_XS: ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_iq4_xs_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        case CG_GGML_MXFP4:  ck_quantize_x_q8_1<<<qblocks, 128, 0, stream>>>(x, xq, xds, in_dim); ck_gemv_ggml_mxfp4_dp4a<<<gblocks, 128, 0, stream>>>(xq, xds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 1;
        default: ck_gemv_ggml_4w<<<gblocks, 128, 0, stream>>>(ggml_kind, x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual); return 0;
    }
}

__global__ __launch_bounds__(256, 2) void ck_moe_act_mul_rows_ext(
    const float* __restrict__ gu_buf,
    const float* __restrict__ gate_bias,
    const float* __restrict__ up_bias,
    float* __restrict__ act_out,
    uint32_t mi,
    uint32_t count_e,
    uint32_t split_gu_halves,
    uint32_t interleaved_rows,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (r >= mi || t >= count_e) return;
    float g = 0.0f;
    float u = 0.0f;
    if (split_gu_halves != 0u) {
        g = gu_buf[(size_t)t * mi + r];
        u = gu_buf[(size_t)(count_e + t) * mi + r];
    } else if (interleaved_rows != 0u) {
        size_t base = (size_t)t * (2u * mi) + (size_t)(2u * r);
        g = gu_buf[base];
        u = gu_buf[base + 1u];
    } else {
        size_t base = (size_t)t * (2u * mi);
        g = gu_buf[base + r];
        u = gu_buf[base + mi + r];
    }
    if (gate_bias) g += __ldg(&gate_bias[r]);
    if (up_bias) u += __ldg(&up_bias[r]);
    act_out[(size_t)t * mi + r] = cg_moe_act_mul(g, u, act_kind, swiglu_limit);
}

/* ==================== Universal GPU-Resident PLE TableLookup Kernel ==================== */

static inline int cg_ple_table_ggml_supported(uint32_t ggml_type, uint32_t* out_abi_kind) {
    uint32_t k = 0u;
    switch (ggml_type) {
        case 0u:  k = CG_GGML_F32; break;
        case 1u:  k = CG_GGML_F16; break;
        case 2u:  k = CG_GGML_Q4_0; break;
        case 3u:  k = CG_GGML_Q4_1; break;
        case 6u:  k = CG_GGML_Q5_0; break;
        case 7u:  k = CG_GGML_Q5_1; break;
        case 8u:  k = CG_GGML_Q8_0; break;
        case 10u: k = CG_GGML_Q2_K; break;
        case 11u: k = CG_GGML_Q3_K; break;
        case 12u: k = CG_GGML_Q4_K; break;
        case 13u: k = CG_GGML_Q5_K; break;
        case 14u: k = CG_GGML_Q6_K; break;
        case 30u: k = CG_GGML_BF16; break;
        default: return 0;
    }
    if (out_abi_kind) *out_abi_kind = k;
    return 1;
}

/* Grid = ((row_elems + 255) / 256, batch_size), Block = (32).
 * Dequantizes row `tok_id` from raw GGML/F16/BF16/F32 bytes and multiplies by `embed_scale`.
 * Reads dynamic `step_params[0]` when `tok_ids == NULL && step_params != NULL` (100% CUDA Graph safe). */
__global__ __launch_bounds__(32, 16) void ck_ple_table_lookup(
    const uint8_t* __restrict__ table_bytes,
    const uint32_t* __restrict__ tok_ids,
    uint32_t single_tok_id,
    const uint32_t* __restrict__ step_params,
    float* __restrict__ out_f32,
    uint32_t abi_kind,
    uint32_t num_rows,
    uint32_t row_elems,
    size_t row_bytes,
    float embed_scale,
    uint32_t batch_size
) {
    uint32_t b = blockIdx.y;
    if (b >= batch_size) return;
    uint32_t tile = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tid = tok_ids ? tok_ids[b] : (step_params ? step_params[0] : single_tok_id);
    float* dst_row = out_f32 + (size_t)b * row_elems;

    if (tid >= num_rows) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < row_elems) dst_row[col] = 0.0f;
        }
        return;
    }

    const uint8_t* rb = table_bytes + (size_t)tid * row_bytes;
    if (abi_kind == CG_GGML_F32) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < row_elems) {
                dst_row[col] = cg_ggml_f32_le(rb + (size_t)col * 4u) * embed_scale;
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_F16) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < row_elems) {
                dst_row[col] = cg_ggml_f16_le(rb + (size_t)col * 2u) * embed_scale;
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_BF16) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < row_elems) {
                dst_row[col] = cg_ggml_bf16_le(rb + (size_t)col * 2u) * embed_scale;
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 ||
        abi_kind == CG_GGML_Q5_0 || abi_kind == CG_GGML_Q5_1 ||
        abi_kind == CG_GGML_Q8_0) {
        uint32_t n_blk32 = row_elems >> 5;
        size_t bb = cg_ggml_32_block_bytes(abi_kind);
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            uint32_t blk_idx = tile * 8u + sub;
            if (blk_idx < n_blk32) {
                dst_row[(size_t)blk_idx * 32u + lane] =
                    cg_ggml_32_elem(abi_kind, rb + (size_t)blk_idx * bb, lane) * embed_scale;
            }
        }
        return;
    }

    uint32_t n_blk256 = row_elems >> 8;
    if (tile >= n_blk256) return;

    if (abi_kind == CG_GGML_Q2_K) {
        uint32_t half_idx = lane >> 4;
        const uint8_t* blk = rb + (size_t)tile * 84u;
        float d = cg_ggml_f16_le(blk + 80u) * embed_scale;
        float dmin = cg_ggml_f16_le(blk + 82u) * embed_scale;
        for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
            uint8_t qb = __ldg(&blk[16u + chunk * 32u + lane]);
            for (uint32_t it = 0u; it < 4u; ++it) {
                uint8_t sc = __ldg(&blk[chunk * 8u + it * 2u + half_idx]);
                float dl = d * (float)(sc & 0x0Fu);
                float ml = dmin * (float)(sc >> 4);
                uint32_t qv = ((uint32_t)qb >> (it * 2u)) & 3u;
                size_t col = (size_t)tile * 256u + (size_t)chunk * 128u + (size_t)it * 32u + lane;
                dst_row[col] = dl * (float)qv - ml;
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_Q3_K) {
        uint32_t half_idx = lane >> 4;
        const uint8_t* blk = rb + (size_t)tile * 110u;
        int8_t sc[16];
        cg_ggml_decode_q3k_scales(blk, sc);
        float d_all = cg_ggml_f16_le(blk + 108u) * embed_scale;
        uint8_t hm = __ldg(&blk[lane]);
        for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
            uint8_t qb = __ldg(&blk[32u + chunk * 32u + lane]);
            for (uint32_t it = 0u; it < 4u; ++it) {
                uint8_t m = (uint8_t)(1u << (chunk * 4u + it));
                float s = (float)sc[chunk * 8u + it * 2u + half_idx] - 32.0f;
                int qv = (int)((qb >> (it * 2u)) & 3u) - (((hm & m) != 0u) ? 0 : 4);
                size_t col = (size_t)tile * 256u + (size_t)(chunk * 4u + it) * 32u + lane;
                dst_row[col] = d_all * s * (float)qv;
            }
        }
        return;
    }

    if (abi_kind == CG_GGML_Q4_K || abi_kind == CG_GGML_Q5_K) {
        size_t bb = (abi_kind == CG_GGML_Q5_K) ? 176u : 144u;
        size_t qs_off = (abi_kind == CG_GGML_Q5_K) ? 48u : 16u;
        const uint8_t* blk = rb + (size_t)tile * bb;
        float d = cg_ggml_f16_le(blk) * embed_scale;
        float dmin = cg_ggml_f16_le(blk + 2u) * embed_scale;
        const uint8_t* sc = blk + 4u;
        const uint8_t* qs = blk + qs_off;
        uint8_t qh_v = (abi_kind == CG_GGML_Q5_K) ? __ldg(&blk[16u + lane]) : 0u;
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            cg_ggml_decode_q4k_scale_min(chunk * 2, sc, &sc1, &m1);
            cg_ggml_decode_q4k_scale_min(chunk * 2 + 1, sc, &sc2, &m2);
            uint8_t qb = __ldg(&qs[(uint32_t)chunk * 32u + lane]);
            uint32_t hi1 = (abi_kind == CG_GGML_Q5_K && (qh_v & (1u << (chunk * 2)))) ? 16u : 0u;
            uint32_t hi2 = (abi_kind == CG_GGML_Q5_K && (qh_v & (1u << (chunk * 2 + 1)))) ? 16u : 0u;
            size_t base = (size_t)tile * 256u + (size_t)chunk * 64u + lane;
            dst_row[base]       = d * (float)sc1 * (float)((qb & 0x0Fu) + hi1) - dmin * (float)m1;
            dst_row[base + 32u] = d * (float)sc2 * (float)((qb >> 4) + hi2) - dmin * (float)m2;
        }
        return;
    }
    if (abi_kind == CG_GGML_Q6_K) {
        uint32_t is = lane >> 4;
        const uint8_t* blk = rb + (size_t)tile * 210u;
        const int8_t* sc = (const int8_t*)(blk + 192u);
        float d = cg_ggml_f16_le(blk + 208u) * embed_scale;
        for (uint32_t h_idx = 0u; h_idx < 2u; ++h_idx) {
            const uint8_t* ql_h = blk + h_idx * 64u;
            const uint8_t* qh_h = blk + 128u + h_idx * 32u;
            const int8_t* sc_h = sc + h_idx * 8u;
            size_t base = (size_t)tile * 256u + (size_t)h_idx * 128u + lane;
            uint8_t qh_v = __ldg(&qh_h[lane]);
            uint8_t ql0 = __ldg(&ql_h[lane]);
            uint8_t ql1 = __ldg(&ql_h[lane + 32u]);
            int q1 = (int)((ql0 & 0x0Fu) | ((qh_v & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
            dst_row[base]       = d * (float)__ldg(&sc_h[is]) * (float)q1;
            dst_row[base + 32u] = d * (float)__ldg(&sc_h[is + 2u]) * (float)q2;
            dst_row[base + 64u] = d * (float)__ldg(&sc_h[is + 4u]) * (float)q3;
            dst_row[base + 96u] = d * (float)__ldg(&sc_h[is + 6u]) * (float)q4;
        }
    }
}

/* ==================== Direct GGML GPU Embedding Lookup Kernels (Wave 2C) ==================== */

static __device__ __forceinline__ void cg_store_embed_elem(
    float* __restrict__ dst_batch_base,
    uint32_t hidden_size,
    uint32_t hc_count,
    uint32_t col,
    float val
) {
    if (hc_count <= 1u) {
        dst_batch_base[col] = val;
    } else {
        for (uint32_t s = 0u; s < hc_count; ++s) {
            dst_batch_base[(size_t)s * hidden_size + col] = val;
        }
    }
}

static __device__ __forceinline__ void cg_embed_ggml_dequant_tile(
    const uint8_t* __restrict__ table_bytes,
    uint32_t tid,
    float* __restrict__ dst_batch_base,
    uint32_t abi_kind,
    uint32_t num_rows,
    uint32_t hidden_size,
    size_t row_bytes,
    uint32_t hc_count,
    float embed_scale,
    uint32_t tile,
    uint32_t lane
) {
    if (num_rows == 0u) return;
    if (tid >= num_rows) tid = num_rows - 1u;

    const uint8_t* rb = table_bytes + (size_t)tid * row_bytes;
    if (abi_kind == CG_GGML_F32) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < hidden_size) {
                float v = cg_ggml_f32_le(rb + (size_t)col * 4u) * embed_scale;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, v);
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_F16) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < hidden_size) {
                float v = cg_ggml_f16_le(rb + (size_t)col * 2u) * embed_scale;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, v);
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_BF16) {
        for (uint32_t j = lane; j < 256u; j += 32u) {
            uint32_t col = tile * 256u + j;
            if (col < hidden_size) {
                float v = cg_ggml_bf16_le(rb + (size_t)col * 2u) * embed_scale;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, v);
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 ||
        abi_kind == CG_GGML_Q5_0 || abi_kind == CG_GGML_Q5_1 ||
        abi_kind == CG_GGML_Q8_0) {
        uint32_t n_blk32 = hidden_size >> 5;
        size_t bb = cg_ggml_32_block_bytes(abi_kind);
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            uint32_t blk_idx = tile * 8u + sub;
            if (blk_idx < n_blk32) {
                uint32_t col = blk_idx * 32u + lane;
                float v = cg_ggml_32_elem(abi_kind, rb + (size_t)blk_idx * bb, lane) * embed_scale;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, v);
            }
        }
        return;
    }

    uint32_t n_blk256 = hidden_size >> 8;
    if (tile >= n_blk256) return;

    if (abi_kind == CG_GGML_Q2_K) {
        uint32_t half_idx = lane >> 4;
        const uint8_t* blk = rb + (size_t)tile * 84u;
        float d = cg_ggml_f16_le(blk + 80u) * embed_scale;
        float dmin = cg_ggml_f16_le(blk + 82u) * embed_scale;
        for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
            uint8_t qb = __ldg(&blk[16u + chunk * 32u + lane]);
            for (uint32_t it = 0u; it < 4u; ++it) {
                uint8_t sc = __ldg(&blk[chunk * 8u + it * 2u + half_idx]);
                float dl = d * (float)(sc & 0x0Fu);
                float ml = dmin * (float)(sc >> 4);
                uint32_t qv = ((uint32_t)qb >> (it * 2u)) & 3u;
                uint32_t col = tile * 256u + chunk * 128u + it * 32u + lane;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, dl * (float)qv - ml);
            }
        }
        return;
    }
    if (abi_kind == CG_GGML_Q3_K) {
        uint32_t half_idx = lane >> 4;
        const uint8_t* blk = rb + (size_t)tile * 110u;
        int8_t sc[16];
        cg_ggml_decode_q3k_scales(blk, sc);
        float d_all = cg_ggml_f16_le(blk + 108u) * embed_scale;
        uint8_t hm = __ldg(&blk[lane]);
        for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
            uint8_t qb = __ldg(&blk[32u + chunk * 32u + lane]);
            for (uint32_t it = 0u; it < 4u; ++it) {
                uint8_t m = (uint8_t)(1u << (chunk * 4u + it));
                float s = (float)sc[chunk * 8u + it * 2u + half_idx] - 32.0f;
                int qv = (int)((qb >> (it * 2u)) & 3u) - (((hm & m) != 0u) ? 0 : 4);
                uint32_t col = tile * 256u + (chunk * 4u + it) * 32u + lane;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, d_all * s * (float)qv);
            }
        }
        return;
    }

    if (abi_kind == CG_GGML_Q4_K || abi_kind == CG_GGML_Q5_K) {
        size_t bb = (abi_kind == CG_GGML_Q5_K) ? 176u : 144u;
        size_t qs_off = (abi_kind == CG_GGML_Q5_K) ? 48u : 16u;
        const uint8_t* blk = rb + (size_t)tile * bb;
        float d = cg_ggml_f16_le(blk) * embed_scale;
        float dmin = cg_ggml_f16_le(blk + 2u) * embed_scale;
        const uint8_t* sc = blk + 4u;
        const uint8_t* qs = blk + qs_off;
        uint8_t qh_v = (abi_kind == CG_GGML_Q5_K) ? __ldg(&blk[16u + lane]) : 0u;
        for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            cg_ggml_decode_q4k_scale_min((int)(chunk * 2u), sc, &sc1, &m1);
            cg_ggml_decode_q4k_scale_min((int)(chunk * 2u + 1u), sc, &sc2, &m2);
            uint8_t qb = __ldg(&qs[chunk * 32u + lane]);
            uint32_t hi1 = (abi_kind == CG_GGML_Q5_K && (qh_v & (1u << (chunk * 2u)))) ? 16u : 0u;
            uint32_t hi2 = (abi_kind == CG_GGML_Q5_K && (qh_v & (1u << (chunk * 2u + 1u)))) ? 16u : 0u;
            uint32_t base = tile * 256u + chunk * 64u + lane;
            float v0 = d * (float)sc1 * (float)((qb & 0x0Fu) + hi1) - dmin * (float)m1;
            float v1 = d * (float)sc2 * (float)((qb >> 4) + hi2) - dmin * (float)m2;
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base, v0);
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base + 32u, v1);
        }
        return;
    }
    if (abi_kind == CG_GGML_Q6_K) {
        uint32_t is = lane >> 4;
        const uint8_t* blk = rb + (size_t)tile * 210u;
        const int8_t* sc = (const int8_t*)(blk + 192u);
        float d = cg_ggml_f16_le(blk + 208u) * embed_scale;
        for (uint32_t h_idx = 0u; h_idx < 2u; ++h_idx) {
            const uint8_t* ql_h = blk + h_idx * 64u;
            const uint8_t* qh_h = blk + 128u + h_idx * 32u;
            const int8_t* sc_h = sc + h_idx * 8u;
            uint32_t base = tile * 256u + h_idx * 128u + lane;
            uint8_t qh_v = __ldg(&qh_h[lane]);
            uint8_t ql0 = __ldg(&ql_h[lane]);
            uint8_t ql1 = __ldg(&ql_h[lane + 32u]);
            int q1 = (int)((ql0 & 0x0Fu) | ((qh_v & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base,       d * (float)__ldg(&sc_h[is])      * (float)q1);
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base + 32u, d * (float)__ldg(&sc_h[is + 2u]) * (float)q2);
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base + 64u, d * (float)__ldg(&sc_h[is + 4u]) * (float)q3);
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base + 96u, d * (float)__ldg(&sc_h[is + 6u]) * (float)q4);
        }
    }
}

/* Single-token direct GGML embedding lookup (100% CUDA Graph safe via device step_params[0]).
 * Grid = ((hidden_size + 255) / 256), Block = (32). */
__global__ __launch_bounds__(32, 16) void ck_embed_ggml_single(
    const uint8_t* __restrict__ table_bytes,
    uint32_t single_tok_id,
    const uint32_t* __restrict__ step_params,
    float* __restrict__ out_f32,
    uint32_t abi_kind,
    uint32_t num_rows,
    uint32_t hidden_size,
    size_t row_bytes,
    uint32_t hc_count,
    float embed_scale
) {
    uint32_t tid = step_params ? step_params[0] : single_tok_id;
    cg_embed_ggml_dequant_tile(
        table_bytes, tid, out_f32, abi_kind, num_rows, hidden_size,
        row_bytes, hc_count, embed_scale, blockIdx.x, threadIdx.x & 31u);
}

/* Batched direct GGML embedding lookup (prefill, batch decode, varlen, and Qwen4 HC broadcast).
 * Grid = ((hidden_size + 255) / 256, batch_size), Block = (32). */
__global__ __launch_bounds__(32, 16) void ck_embed_ggml_batch(
    const uint8_t* __restrict__ table_bytes,
    const uint32_t* __restrict__ tok_ids,
    float* __restrict__ out_f32,
    uint32_t abi_kind,
    uint32_t num_rows,
    uint32_t hidden_size,
    size_t row_bytes,
    uint32_t hc_count,
    float embed_scale,
    uint32_t batch_size
) {
    uint32_t b = blockIdx.y;
    if (b >= batch_size) return;
    uint32_t tid = __ldg(&tok_ids[b]);
    size_t stride = (size_t)(hc_count > 1u ? hc_count : 1u) * hidden_size;
    cg_embed_ggml_dequant_tile(
        table_bytes, tid, out_f32 + (size_t)b * stride, abi_kind, num_rows, hidden_size,
        row_bytes, hc_count, embed_scale, blockIdx.x, threadIdx.x & 31u);
}

#endif /* PRISM_HAL_CUDA_GGML_KERNELS_CUH */
