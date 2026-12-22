/*
 * Full-GPU Resident Causal LM Graph for NVIDIA CUDA (sm_75..sm_120 Blackwell).
 * Included directly by prism_hal_cuda_plugin.cu; implements PrismGpuGraphVTable
 * (ABI 200) matching MetalCausalGraph semantics (KV8, SWA Ring-Buffer, Dynamic KV
 * Growth, Gemma-4 PLE & KV-Shared, FlashDecoding Split-K, Batched Prefill & Reranker).
 */

#ifndef PRISM_HAL_CUDA_GRAPH_CUH
#define PRISM_HAL_CUDA_GRAPH_CUH

#include "prism_hal_metal_graph.h"
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
#include <cuda_fp4.h>
#endif
#if defined(__has_include)
#if __has_include(<cuda_fp8.h>)
#define PRISM_HAS_CUDA_FP8_H 1
#include <cuda_fp8.h>
#endif
#endif
#include <cmath>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_GRAPH_MAX_MODELS 16
#define CUDA_GRAPH_PREFILL_CHUNK 256u
#define CUDA_GRAPH_FLASH_MAX_SPLITS 64u

#ifndef PRISM_METAL_PARTIAL_ROTARY_NOPE
#define PRISM_METAL_PARTIAL_ROTARY_NOPE 0xFFFFFFFEu
#endif

#ifndef PRISM_ATTN_FLAG_GPT_OSS_SWIGLU
#define PRISM_ATTN_FLAG_GPT_OSS_SWIGLU (1u << 7)
#endif

#define CG_ACT_GPT_OSS_SWIGLU 2u

#define CG_SLOT_Q 0u
#define CG_SLOT_K 1u
#define CG_SLOT_V 2u
#define CG_SLOT_O 3u
#define CG_SLOT_GATE 9u
#define CG_SLOT_UP 10u
#define CG_SLOT_DOWN 11u

static inline uint32_t cg_adaptive_wht_block(uint32_t in_dim, uint32_t max_wht) {
    uint32_t b = (max_wht >= 128u) ? 128u : ((max_wht >= 64u) ? 64u : ((max_wht >= 32u) ? 32u : 1u));
    while (b >= 32u) {
        if ((in_dim % b) == 0u) return b;
        b >>= 1;
    }
    return 1u;
}

static inline uint32_t cg_slot_is_w4(uint32_t mask, uint32_t slot, uint32_t default_w4) {
    uint32_t code = (mask >> (slot * 2u)) & 3u;
    if (code == 1u) return 0u;
    if (code == 2u) return 1u;
    return default_w4;
}

static inline size_t cg_weight_bytes(uint32_t out_dim, uint32_t in_dim, uint32_t is_w4) {
    size_t row = is_w4 ? ((size_t)(in_dim + 1u) >> 1) : (size_t)in_dim;
    return (size_t)out_dim * row;
}

/* Canonical internal GGML ABI indices (matches Rust GgmlQuantKind::as_abi_u32()) */
enum {
    CG_GGML_F16 = 0u,
    CG_GGML_BF16 = 1u,
    CG_GGML_Q4_0 = 2u,
    CG_GGML_Q8_0 = 3u,
    CG_GGML_Q4_K = 4u,
    CG_GGML_Q6_K = 5u,
    CG_GGML_F32 = 6u,
    CG_GGML_Q5_0 = 7u,
    CG_GGML_Q5_1 = 8u,
    CG_GGML_Q3_K = 9u,
    CG_GGML_Q5_K = 10u,
    CG_GGML_IQ4_NL = 11u,
    CG_GGML_IQ4_XS = 12u,
    CG_GGML_MXFP4 = 13u,
    CG_GGML_COUNT = 14u
};

typedef struct CgWeightSpec {
    uint32_t mode;      /* PRISM_METAL_QUANT_W8 .. PRISM_METAL_QUANT_GGML */
    uint32_t ggml_kind; /* CG_GGML_* (0..13) when mode == PRISM_METAL_QUANT_GGML */
} CgWeightSpec;

static inline int cg_ggml_kind_from_type_id(uint32_t ggml_type_id, uint32_t* out_abi_kind) {
    uint32_t k = 0u;
    switch (ggml_type_id) {
        case 0u:  k = CG_GGML_F32; break;
        case 1u:  k = CG_GGML_F16; break;
        case 2u:  k = CG_GGML_Q4_0; break;
        case 6u:  k = CG_GGML_Q5_0; break;
        case 7u:  k = CG_GGML_Q5_1; break;
        case 8u:  k = CG_GGML_Q8_0; break;
        case 11u: k = CG_GGML_Q3_K; break;
        case 12u: k = CG_GGML_Q4_K; break;
        case 13u: k = CG_GGML_Q5_K; break;
        case 14u: k = CG_GGML_Q6_K; break;
        case 20u: k = CG_GGML_IQ4_NL; break;
        case 23u: k = CG_GGML_IQ4_XS; break;
        case 30u: k = CG_GGML_BF16; break;
        case 39u: k = CG_GGML_MXFP4; break;
        default: return 0;
    }
    if (out_abi_kind) *out_abi_kind = k;
    return 1;
}

__host__ __device__ static inline uint32_t cg_ggml_block_elems(uint32_t abi_kind) {
    switch (abi_kind) {
        case CG_GGML_F16:
        case CG_GGML_BF16:
        case CG_GGML_F32:
            return 1u;
        case CG_GGML_Q4_0:
        case CG_GGML_Q5_0:
        case CG_GGML_Q5_1:
        case CG_GGML_Q8_0:
        case CG_GGML_IQ4_NL:
        case CG_GGML_MXFP4:
            return 32u;
        case CG_GGML_Q3_K:
        case CG_GGML_Q4_K:
        case CG_GGML_Q5_K:
        case CG_GGML_Q6_K:
        case CG_GGML_IQ4_XS:
            return 256u;
        default:
            return 0u;
    }
}

__host__ __device__ static inline size_t cg_ggml_block_bytes(uint32_t abi_kind) {
    switch (abi_kind) {
        case CG_GGML_F32:    return 4u;
        case CG_GGML_F16:
        case CG_GGML_BF16:   return 2u;
        case CG_GGML_Q4_0:
        case CG_GGML_IQ4_NL: return 18u;
        case CG_GGML_Q5_0:   return 22u;
        case CG_GGML_Q5_1:   return 24u;
        case CG_GGML_Q8_0:   return 34u;
        case CG_GGML_Q3_K:   return 110u;
        case CG_GGML_Q4_K:   return 144u;
        case CG_GGML_Q5_K:   return 176u;
        case CG_GGML_Q6_K:   return 210u;
        case CG_GGML_IQ4_XS: return 136u;
        case CG_GGML_MXFP4:  return 17u;
        default:             return 0u;
    }
}

static inline size_t cg_ggml_row_bytes(uint32_t abi_kind, uint32_t in_dim) {
    uint32_t be = cg_ggml_block_elems(abi_kind);
    size_t bb = cg_ggml_block_bytes(abi_kind);
    if (be == 0u || bb == 0u || in_dim == 0u || (in_dim % be) != 0u) return 0u;
    return (size_t)(in_dim / be) * bb;
}

static inline int cg_make_weight_spec(uint32_t mode, uint32_t ggml_type_id, CgWeightSpec* out_spec) {
    if (!out_spec || mode > PRISM_METAL_QUANT_GGML) return 0;
    out_spec->mode = mode;
    out_spec->ggml_kind = 0u;
    if (mode == PRISM_METAL_QUANT_GGML) {
        return cg_ggml_kind_from_type_id(ggml_type_id, &out_spec->ggml_kind);
    }
    return 1;
}

static inline int cg_spec_uses_wht(CgWeightSpec spec) {
    return (spec.mode == PRISM_METAL_QUANT_W8 || spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1 : 0;
}

static inline int cg_spec_has_scales(CgWeightSpec spec) {
    return (spec.mode != PRISM_METAL_QUANT_GGML) ? 1 : 0;
}

static inline int cg_spec_equal(CgWeightSpec a, CgWeightSpec b) {
    return (a.mode == b.mode && a.ggml_kind == b.ggml_kind) ? 1 : 0;
}

static inline size_t cg_spec_row_bytes(CgWeightSpec spec, uint32_t in_dim) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        return cg_ggml_row_bytes(spec.ggml_kind, in_dim);
    }
    if (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        return (size_t)(in_dim + 1u) >> 1;
    }
    return (size_t)in_dim;
}

static inline size_t cg_spec_weight_bytes(CgWeightSpec spec, uint32_t out_dim, uint32_t in_dim) {
    return (size_t)out_dim * cg_spec_row_bytes(spec, in_dim);
}

static inline size_t cg_spec_scale_elems(CgWeightSpec spec, uint32_t out_dim, uint32_t in_dim, uint32_t gs) {
    if (!cg_spec_has_scales(spec) || gs == 0u) return 0u;
    size_t gpr = (size_t)((in_dim + gs - 1u) / gs);
    return (size_t)out_dim * gpr;
}

static inline size_t cg_spec_scale_elem_size(CgWeightSpec spec) {
    if (!cg_spec_has_scales(spec)) return 0u;
    return (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) ? sizeof(uint8_t) : sizeof(__half);
}

static inline size_t cg_spec_scale_bytes(CgWeightSpec spec, uint32_t out_dim, uint32_t in_dim, uint32_t gs) {
    return cg_spec_scale_elems(spec, out_dim, in_dim, gs) * cg_spec_scale_elem_size(spec);
}

static inline uint8_t cg_f32_to_ue8m0_host(float v) {
    if (!(v > 0.0f)) return 0u;
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) return 254u;
    uint32_t exp = (bits + 0x007FFFFFu) >> 23;
    if (exp > 254u) exp = 254u;
    return (uint8_t)exp;
}

/* ==================== Device Math & Warp Helpers ==================== */

__device__ __forceinline__ float cg_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float cg_warp_all_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float cg_warp_all_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float cg_safe_silu(float x) {
    float c = fminf(fmaxf(x, -40.0f), 40.0f);
    return x / (1.0f + __expf(-c));
}

__device__ __forceinline__ float cg_safe_tanh(float x) {
    return tanhf(fminf(fmaxf(x, -20.0f), 20.0f));
}

__device__ __forceinline__ float cg_gelu_tanh(float x) {
    const float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + cg_safe_tanh(k * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float cg_safe_sigmoid(float x) {
    float c = fminf(fmaxf(x, -40.0f), 40.0f);
    return 1.0f / (1.0f + __expf(-c));
}

__device__ __forceinline__ float cg_moe_act_mul(
    float g, float u, uint32_t act_kind, float swiglu_limit
) {
    if (act_kind == CG_ACT_GPT_OSS_SWIGLU) {
        float limit = (swiglu_limit > 0.0f) ? swiglu_limit : 7.0f;
        float gc = fminf(g, limit);
        float uc = fmaxf(fminf(u, limit), -limit);
        float x = 1.702f * gc;
        float sig = (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
        return gc * sig * (uc + 1.0f);
    }
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    return ((act_kind == 1u) ? cg_gelu_tanh(g) : cg_safe_silu(g)) * u;
}

/* 0-barrier Warp-Shuffle WHT128 on float4 per lane (32 lanes * 4 = 128 floats) */
__device__ __forceinline__ float4 cg_wht128_reg(float4 v, uint32_t lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = make_float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, m);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, m);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, m);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, m);
        if ((lane & m) == 0u) {
            v = make_float4(v.x + ox, v.y + oy, v.z + oz, v.w + ow);
        } else {
            v = make_float4(ox - v.x, oy - v.y, oz - v.z, ow - v.w);
        }
    }
    const float inv_sqrt128 = 0.088388347648f;
    return make_float4(v.x * inv_sqrt128, v.y * inv_sqrt128, v.z * inv_sqrt128, v.w * inv_sqrt128);
}

/* 0-barrier half-warp (16-lane = 64 floats) Q8_1 quantize & char4 store right after cg_wht128_reg */
__device__ __forceinline__ void cg_store_wht128_q8(
    float4 r, uint32_t lane, int8_t* xq_base, float* xs_base, uint32_t blk
) {
    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if ((lane & 15u) == 0u) {
        xs_base[(blk << 1) + (lane >> 4)] = sc;
    }
    char4 q4;
    q4.x = (signed char)max(-127, min(127, __float2int_rn(r.x * inv)));
    q4.y = (signed char)max(-127, min(127, __float2int_rn(r.y * inv)));
    q4.z = (signed char)max(-127, min(127, __float2int_rn(r.z * inv)));
    q4.w = (signed char)max(-127, min(127, __float2int_rn(r.w * inv)));
    *reinterpret_cast<char4*>(xq_base + (blk << 7) + (lane << 2)) = q4;
}


__device__ __forceinline__ void cg_wht_smem(float* smem, uint32_t blk_sz, uint32_t tid, uint32_t nthreads) {
    for (uint32_t step = 1u; step < blk_sz; step <<= 1) {
        uint32_t half_blk = blk_sz >> 1;
        for (uint32_t i = tid; i < half_blk; i += nthreads) {
            uint32_t grp = i / step;
            uint32_t off = i % step;
            uint32_t a = grp * (step << 1) + off;
            uint32_t b = a + step;
            float x = smem[a];
            float y = smem[b];
            smem[a] = x + y;
            smem[b] = x - y;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)blk_sz);
    for (uint32_t i = tid; i < blk_sz; i += nthreads) {
        smem[i] *= inv;
    }
    __syncthreads();
}

/* Hopper (sm_90) / Blackwell (sm_120) Programmatic Dependent Launch (PDL) helpers */
__device__ __forceinline__ void cg_pdl_wait(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void cg_pdl_launch_dependents(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    /* CUDA PDL semantics: griddepcontrol.wait in the dependent kernel blocks until the
     * primary grid completes and flushes global memory writes, so no per-CTA __threadfence()
     * or __syncthreads() barrier is needed here. Matches cudaTriggerProgrammaticLaunchCompletion(). */
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ __half2 cg_hmul2_f32scale(__half2 h, float sc, __half2 sc2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    (void)sc;
    return __hmul2(h, sc2);
#else
    (void)sc2;
    float2 f = __half22float2(h);
    return __floats2half2_rn(f.x * sc, f.y * sc);
#endif
}

/* Blackwell sm_120a hardware E2M1x2 -> F16x2 unpack + branchless LUT fallback for sm_75..sm_120 */
__device__ __forceinline__ __half2 cg_nvfp4_pair_to_f16x2(uint8_t packed) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    // e2m1x2 consumes a .b8 operand. Let the toolkit unpack the byte register.
    return __half2(__nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1));
#else
    static const uint16_t kE2m1HalfBits[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    uint32_t out_u32 = (uint32_t)kE2m1HalfBits[packed & 0x0Fu]
                     | ((uint32_t)kE2m1HalfBits[(packed >> 4) & 0x0Fu] << 16);
    __half2 res;
    memcpy(&res, &out_u32, sizeof(res));
    return res;
#endif
}

__device__ __forceinline__ uint16_t cg_fp8_byte_to_f16_bits(uint8_t b) {
    static const uint16_t kSub[8] = {
        0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u
    };
    uint32_t mag = (uint32_t)(b & 0x7Fu);
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 8;
    uint32_t sub = (uint32_t)kSub[mag & 7u];
    uint32_t norm = (mag + 0x40u) << 7;
    uint32_t body = (mag < 8u) ? sub : norm;
    return (mag == 0x7Fu) ? 0x0000u : (uint16_t)(sign | body);
}

/* Ada/Hopper/Blackwell sm_89+ hardware E4M3x2 -> F16x2 unpack + bitwise fallback for sm_75..sm_86 */
__device__ __forceinline__ __half2 cg_fp8_pair_to_f16x2(uint16_t pair16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out_u32 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_u32) : "h"(pair16));
    __half2 res;
    memcpy(&res, &out_u32, sizeof(res));
    return res;
#else
    uint16_t h0 = cg_fp8_byte_to_f16_bits((uint8_t)(pair16 & 0xFFu));
    uint16_t h1 = cg_fp8_byte_to_f16_bits((uint8_t)(pair16 >> 8));
    uint32_t out_u32 = (uint32_t)h0 | ((uint32_t)h1 << 16);
    __half2 res;
    memcpy(&res, &out_u32, sizeof(res));
    return res;
#endif
}

__device__ __forceinline__ uint8_t cg_f32_to_fp8_e4m3_sw(float v) {
    if (!isfinite(v)) {
        return isnan(v) ? 0x00u : ((v > 0.0f) ? 0x7Eu : 0xFEu);
    }
    uint32_t bits = __float_as_uint(v);
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu);
    if (abs_bits <= 0x3A800000u) return (uint8_t)sign;
    if (abs_bits < 0x3C800000u) {
        uint32_t k = (uint32_t)__float2int_rn(fabsf(v) * 512.0f);
        return (uint8_t)(sign | k);
    }
    uint32_t exp_f32 = abs_bits >> 23;
    uint32_t rem = abs_bits & 0xFFFFFu;
    uint32_t lsb = (abs_bits >> 20) & 1u;
    uint32_t round_up = (rem > 0x80000u || (rem == 0x80000u && lsb != 0u)) ? 1u : 0u;
    uint32_t e4m3_mag = (((exp_f32 - 120u) << 3) | ((abs_bits >> 20) & 7u)) + round_up;
    if (e4m3_mag > 0x7Eu) e4m3_mag = 0x7Eu;
    return (uint8_t)(sign | e4m3_mag);
}

__device__ __forceinline__ uint16_t cg_f32_to_fp8x2_e4m3(float v0, float v1) {
#if defined(PRISM_HAS_CUDA_FP8_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
#else
    return (uint16_t)cg_f32_to_fp8_e4m3_sw(v0) | ((uint16_t)cg_f32_to_fp8_e4m3_sw(v1) << 8);
#endif
}

/* Fast NVFP4 E2M1 pair unpack to float2 (Blackwell sm_120 & portable LUT fallback) */
__device__ __forceinline__ float2 cg_nvfp4_pair_to_f32(uint8_t packed, float scale) {
    static const float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t lo = packed & 0x0Fu;
    uint8_t hi = (packed >> 4) & 0x0Fu;
    float v0 = ((lo & 0x8u) ? -kLut[lo & 0x7u] : kLut[lo & 0x7u]) * scale;
    float v1 = ((hi & 0x8u) ? -kLut[hi & 0x7u] : kLut[hi & 0x7u]) * scale;
    return make_float2(v0, v1);
}

__device__ __forceinline__ float cg_nvfp4_e2m1_to_f32(uint8_t nibble) {
    static const float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float mag = kLut[nibble & 0x7u];
    return (nibble & 0x8u) ? -mag : mag;
}

__device__ __forceinline__ float cg_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 0x1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val = (exp == 0u)
        ? ldexpf((float)mant, -9)
        : ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    return sign ? -val : val;
}

__device__ __forceinline__ float cg_ue8m0_to_f32(uint8_t x) {
    if (x == 255u) return 0.0f;
    uint32_t bits = (x == 0u) ? 0x00400000u : ((uint32_t)x << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float cg_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    return __uint_as_float(bits);
}

#endif /* PRISM_HAL_CUDA_GRAPH_CUH */
