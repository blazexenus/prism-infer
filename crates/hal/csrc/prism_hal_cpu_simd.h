#ifndef PRISM_HAL_CPU_SIMD_H
#define PRISM_HAL_CPU_SIMD_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "prism_ggml_iq_tables.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Standard upstream GGML type IDs supported by the C11 SIMD decode microkernel */
#define PRISM_GGML_TYPE_F32     0u
#define PRISM_GGML_TYPE_F16     1u
#define PRISM_GGML_TYPE_Q4_0    2u
#define PRISM_GGML_TYPE_Q4_1    3u
#define PRISM_GGML_TYPE_Q5_0    6u
#define PRISM_GGML_TYPE_Q5_1    7u
#define PRISM_GGML_TYPE_Q8_0    8u
#define PRISM_GGML_TYPE_Q2_K    10u
#define PRISM_GGML_TYPE_Q3_K    11u
#define PRISM_GGML_TYPE_Q4_K    12u
#define PRISM_GGML_TYPE_Q5_K    13u
#define PRISM_GGML_TYPE_Q6_K    14u
#define PRISM_GGML_TYPE_IQ2_XXS 16u
#define PRISM_GGML_TYPE_IQ2_XS  17u
#define PRISM_GGML_TYPE_IQ3_XXS 18u
#define PRISM_GGML_TYPE_IQ1_S   19u
#define PRISM_GGML_TYPE_IQ4_NL  20u
#define PRISM_GGML_TYPE_IQ3_S   21u
#define PRISM_GGML_TYPE_IQ2_S   22u
#define PRISM_GGML_TYPE_IQ4_XS  23u
#define PRISM_GGML_TYPE_IQ1_M   29u
#define PRISM_GGML_TYPE_BF16    30u
#define PRISM_GGML_TYPE_TQ1_0   34u
#define PRISM_GGML_TYPE_TQ2_0   35u
#define PRISM_GGML_TYPE_MXFP4   39u

/* Frozen internal ABI indices (`GgmlQuantKind::as_abi_u32()`, 0..=24) */
#define PRISM_GGML_ABI_F16     0u
#define PRISM_GGML_ABI_BF16    1u
#define PRISM_GGML_ABI_Q4_0    2u
#define PRISM_GGML_ABI_Q8_0    3u
#define PRISM_GGML_ABI_Q4_K    4u
#define PRISM_GGML_ABI_Q6_K    5u
#define PRISM_GGML_ABI_F32     6u
#define PRISM_GGML_ABI_Q5_0    7u
#define PRISM_GGML_ABI_Q5_1    8u
#define PRISM_GGML_ABI_Q3_K    9u
#define PRISM_GGML_ABI_Q5_K    10u
#define PRISM_GGML_ABI_IQ4_NL  11u
#define PRISM_GGML_ABI_IQ4_XS  12u
#define PRISM_GGML_ABI_MXFP4   13u
#define PRISM_GGML_ABI_Q4_1    14u
#define PRISM_GGML_ABI_Q2_K    15u
#define PRISM_GGML_ABI_IQ2_XXS 16u
#define PRISM_GGML_ABI_IQ2_XS  17u
#define PRISM_GGML_ABI_IQ3_XXS 18u
#define PRISM_GGML_ABI_IQ1_S   19u
#define PRISM_GGML_ABI_IQ3_S   20u
#define PRISM_GGML_ABI_IQ2_S   21u
#define PRISM_GGML_ABI_IQ1_M   22u
#define PRISM_GGML_ABI_TQ1_0   23u
#define PRISM_GGML_ABI_TQ2_0   24u
#define PRISM_GGML_ABI_COUNT   25u

static inline uint32_t prism_simd_abi_to_ggml_type(uint32_t abi_kind) {
    switch (abi_kind) {
        case PRISM_GGML_ABI_F16:     return PRISM_GGML_TYPE_F16;
        case PRISM_GGML_ABI_BF16:    return PRISM_GGML_TYPE_BF16;
        case PRISM_GGML_ABI_Q4_0:    return PRISM_GGML_TYPE_Q4_0;
        case PRISM_GGML_ABI_Q8_0:    return PRISM_GGML_TYPE_Q8_0;
        case PRISM_GGML_ABI_Q4_K:    return PRISM_GGML_TYPE_Q4_K;
        case PRISM_GGML_ABI_Q6_K:    return PRISM_GGML_TYPE_Q6_K;
        case PRISM_GGML_ABI_F32:     return PRISM_GGML_TYPE_F32;
        case PRISM_GGML_ABI_Q5_0:    return PRISM_GGML_TYPE_Q5_0;
        case PRISM_GGML_ABI_Q5_1:    return PRISM_GGML_TYPE_Q5_1;
        case PRISM_GGML_ABI_Q3_K:    return PRISM_GGML_TYPE_Q3_K;
        case PRISM_GGML_ABI_Q5_K:    return PRISM_GGML_TYPE_Q5_K;
        case PRISM_GGML_ABI_IQ4_NL:  return PRISM_GGML_TYPE_IQ4_NL;
        case PRISM_GGML_ABI_IQ4_XS:  return PRISM_GGML_TYPE_IQ4_XS;
        case PRISM_GGML_ABI_MXFP4:   return PRISM_GGML_TYPE_MXFP4;
        case PRISM_GGML_ABI_Q4_1:    return PRISM_GGML_TYPE_Q4_1;
        case PRISM_GGML_ABI_Q2_K:    return PRISM_GGML_TYPE_Q2_K;
        case PRISM_GGML_ABI_IQ2_XXS: return PRISM_GGML_TYPE_IQ2_XXS;
        case PRISM_GGML_ABI_IQ2_XS:  return PRISM_GGML_TYPE_IQ2_XS;
        case PRISM_GGML_ABI_IQ3_XXS: return PRISM_GGML_TYPE_IQ3_XXS;
        case PRISM_GGML_ABI_IQ1_S:   return PRISM_GGML_TYPE_IQ1_S;
        case PRISM_GGML_ABI_IQ3_S:   return PRISM_GGML_TYPE_IQ3_S;
        case PRISM_GGML_ABI_IQ2_S:   return PRISM_GGML_TYPE_IQ2_S;
        case PRISM_GGML_ABI_IQ1_M:   return PRISM_GGML_TYPE_IQ1_M;
        case PRISM_GGML_ABI_TQ1_0:   return PRISM_GGML_TYPE_TQ1_0;
        case PRISM_GGML_ABI_TQ2_0:   return PRISM_GGML_TYPE_TQ2_0;
        default:                     return 0xFFFFFFFFu;
    }
}

static inline const char* prism_simd_active_arch_tag(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    return "x86_64_avx512_vnni";
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    return "x86_64_avx2_fma";
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
    return "aarch64_neon_dotprod";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64_neon";
#elif defined(__riscv_vector)
    return "riscv64_rvv1";
#else
    return "scalar";
#endif
}

static inline uint16_t prism_simd_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8);
}

static inline uint32_t prism_simd_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static inline float prism_simd_f16_bits_to_f32(uint16_t bits) {
    uint32_t sign = ((uint32_t)(bits >> 15)) << 31;
    uint32_t exp = (uint32_t)((bits >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(bits & 0x03FFu);
    uint32_t f_bits;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            m &= ~0x0400u;
            f_bits = sign | (((uint32_t)(e + 127)) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &f_bits, sizeof(out));
    return out;
}

static inline float prism_simd_f16_le_to_f32(const uint8_t* p) {
    return prism_simd_f16_bits_to_f32(prism_simd_u16_le(p));
}

static inline float prism_simd_bf16_le_to_f32(const uint8_t* p) {
    uint32_t bits = ((uint32_t)prism_simd_u16_le(p)) << 16;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float prism_simd_f32_le_to_f32(const uint8_t* p) {
    uint32_t bits = prism_simd_u32_le(p);
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float prism_simd_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << (uint32_t)x) : ((uint32_t)(x - 1u) << 23);
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline void prism_simd_decode_q4k_scale_min(
    int j,
    const uint8_t* sc,
    uint8_t* out_sc,
    uint8_t* out_m
) {
    if (j < 4) {
        *out_sc = sc[j] & 63u;
        *out_m = sc[j + 4] & 63u;
    } else {
        *out_sc = (uint8_t)((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        *out_m = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

/* ==================== Architecture-Specific Low-Level Helpers ==================== */

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
static inline float prism_hsum_m256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sum2 = _mm_add_ps(sum4, shuf);
    shuf = _mm_movehl_ps(sum2, sum2);
    return _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
}

static inline __m256 prism_fma_m256(__m256 a, __m256 b, __m256 acc) {
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, acc);
#else
    return _mm256_add_ps(acc, _mm256_mul_ps(a, b));
#endif
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
static inline void prism_neon_fma_i8x16(
    int8x16_t w,
    const float* x,
    float32x4_t* acc0,
    float32x4_t* acc1,
    float32x4_t* acc2,
    float32x4_t* acc3
) {
    int16x8_t lo16 = vmovl_s8(vget_low_s8(w));
    int16x8_t hi16 = vmovl_s8(vget_high_s8(w));
    float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
    float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    float32x4_t wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
    *acc0 = vfmaq_f32(*acc0, wf0, vld1q_f32(x + 0));
    *acc1 = vfmaq_f32(*acc1, wf1, vld1q_f32(x + 4));
    *acc2 = vfmaq_f32(*acc2, wf2, vld1q_f32(x + 8));
    *acc3 = vfmaq_f32(*acc3, wf3, vld1q_f32(x + 12));
}

static inline void prism_neon_fma_u8x16(
    uint8x16_t w,
    const float* x,
    float32x4_t* acc0,
    float32x4_t* acc1,
    float32x4_t* acc2,
    float32x4_t* acc3
) {
    uint16x8_t lo16 = vmovl_u8(vget_low_u8(w));
    uint16x8_t hi16 = vmovl_u8(vget_high_u8(w));
    float32x4_t wf0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
    float32x4_t wf1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
    float32x4_t wf2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
    float32x4_t wf3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
    *acc0 = vfmaq_f32(*acc0, wf0, vld1q_f32(x + 0));
    *acc1 = vfmaq_f32(*acc1, wf1, vld1q_f32(x + 4));
    *acc2 = vfmaq_f32(*acc2, wf2, vld1q_f32(x + 8));
    *acc3 = vfmaq_f32(*acc3, wf3, vld1q_f32(x + 12));
}
#endif

/* Optional int8 x int8 integer dot-product kernel leveraging AVX-512 VNNI / ARM dotprod */
static inline int32_t prism_simd_dot_i8_i8(const int8_t* a, const int8_t* b, size_t n) {
    size_t i = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    __m512i acc = _mm512_setzero_si512();
    const __m512i sign_flip = _mm512_set1_epi8((char)0x80);
    __m512i sum_b = _mm512_setzero_si512();
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    const size_t n64 = n & ~(size_t)63u;
    for (; i < n64; i += 64) {
        __m512i va = _mm512_loadu_si512((const void*)(a + i));
        __m512i vb = _mm512_loadu_si512((const void*)(b + i));
        __m512i va_u = _mm512_xor_si512(va, sign_flip);
        acc = _mm512_dpbusd_epi32(acc, va_u, vb);
        sum_b = _mm512_dpbusd_epi32(sum_b, ones_u8, vb);
    }
    int32_t total = _mm512_reduce_add_epi32(acc) - 128 * _mm512_reduce_add_epi32(sum_b);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    const size_t n32 = n & ~(size_t)31u;
    for (; i < n32; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    const size_t n16 = n & ~(size_t)15u;
    for (; i < n16; i += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
    }
    int32_t total = vaddvq_s32(vaddq_s32(acc0, acc1));
#else
    int32_t total = 0;
#endif
    for (; i < n; ++i) {
        total += (int32_t)a[i] * (int32_t)b[i];
    }
    return total;
}

/* ==================== Core Register-Inline Dequant Dot Kernels ==================== */

static inline float prism_simd_dot_i8_f32(const int8_t* w, const float* x, size_t n) {
    size_t j = 0;
    float sum = 0.0f;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    const size_t n32 = n & ~(size_t)31u;
    for (; j < n32; j += 32) {
        __m128i w8_0 = _mm_loadu_si128((const __m128i*)(w + j));
        __m128i w8_1 = _mm_loadu_si128((const __m128i*)(w + j + 16));
        __m512 wf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8_0));
        __m512 wf1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8_1));
        acc0 = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(x + j), acc0);
        acc1 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x + j + 16), acc1);
    }
    const size_t n16 = n & ~(size_t)15u;
    for (; j < n16; j += 16) {
        __m128i w8_0 = _mm_loadu_si128((const __m128i*)(w + j));
        __m512 wf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w8_0));
        acc0 = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(x + j), acc0);
    }
    sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const size_t n16 = n & ~(size_t)15u;
    for (; j < n16; j += 16) {
        __m128i w8 = _mm_loadu_si128((const __m128i*)(w + j));
        __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
        __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w8, 8)));
        acc0 = prism_fma_m256(wf0, _mm256_loadu_ps(x + j), acc0);
        acc1 = prism_fma_m256(wf1, _mm256_loadu_ps(x + j + 8), acc1);
    }
    const size_t n8 = n & ~(size_t)7u;
    for (; j < n8; j += 8) {
        __m128i w8 = _mm_loadl_epi64((const __m128i*)(w + j));
        __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
        acc0 = prism_fma_m256(wf0, _mm256_loadu_ps(x + j), acc0);
    }
    sum = prism_hsum_m256(_mm256_add_ps(acc0, acc1));
#elif defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    const size_t n16 = n & ~(size_t)15u;
    for (; j < n16; j += 16) {
        prism_neon_fma_i8x16(vld1q_s8(w + j), x + j, &acc0, &acc1, &acc2, &acc3);
    }
    const size_t n8 = n & ~(size_t)7u;
    for (; j < n8; j += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w + j));
        float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
        float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
        acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x + j));
        acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x + j + 4));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(__riscv_vector)
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    for (size_t vl; j < n; j += vl) {
        vl = __riscv_vsetvl_e32m4(n - j);
        vint8m1_t w8 = __riscv_vle8_v_i8m1(w + j, vl);
        vfloat32m4_t wf = __riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(w8, vl), vl);
        vfloat32m4_t xv = __riscv_vle32_v_f32m4(x + j, vl);
        acc = __riscv_vfmacc_vv_f32m4(acc, wf, xv, vl);
    }
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax));
#else
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const size_t n4 = n & ~(size_t)3u;
    for (; j < n4; j += 4) {
        acc0 += (float)w[j + 0] * x[j + 0];
        acc1 += (float)w[j + 1] * x[j + 1];
        acc2 += (float)w[j + 2] * x[j + 2];
        acc3 += (float)w[j + 3] * x[j + 3];
    }
    sum = (acc0 + acc1) + (acc2 + acc3);
#endif
    for (; j < n; ++j) {
        sum += (float)w[j] * x[j];
    }
    return sum;
}

static inline float prism_simd_dot_w4_interleaved_f32(
    const uint8_t* w_packed,
    const float* x,
    size_t n
) {
    size_t j = 0;
    float sum = 0.0f;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);
    const size_t n32 = n & ~(size_t)31u;
    for (; j < n32; j += 32) {
        __m128i raw = _mm_loadu_si128((const __m128i*)(w_packed + (j >> 1)));
        __m128i lo = _mm_and_si128(raw, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m128i p0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
        __m128i p1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(p0)), _mm512_loadu_ps(x + j), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(p1)), _mm512_loadu_ps(x + j + 16), acc1);
    }
    sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);
    const size_t n32 = n & ~(size_t)31u;
    for (; j < n32; j += 32) {
        __m128i raw = _mm_loadu_si128((const __m128i*)(w_packed + (j >> 1)));
        __m128i lo = _mm_and_si128(raw, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m128i p0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
        __m128i p1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);
        acc0 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p0)), _mm256_loadu_ps(x + j), acc0);
        acc1 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p0, 8))), _mm256_loadu_ps(x + j + 8), acc1);
        acc0 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p1)), _mm256_loadu_ps(x + j + 16), acc0);
        acc1 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p1, 8))), _mm256_loadu_ps(x + j + 24), acc1);
    }
    sum = prism_hsum_m256(_mm256_add_ps(acc0, acc1));
#elif defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t bias8 = vdupq_n_s8(8);
    const size_t n32 = n & ~(size_t)31u;
    for (; j < n32; j += 32) {
        uint8x16_t raw = vld1q_u8(w_packed + (j >> 1));
        uint8x16_t lo = vandq_u8(raw, mask0f);
        uint8x16_t hi = vshrq_n_u8(raw, 4);
        uint8x16_t p0 = vzip1q_u8(lo, hi);
        uint8x16_t p1 = vzip2q_u8(lo, hi);
        int8x16_t s0 = vsubq_s8(vreinterpretq_s8_u8(p0), bias8);
        int8x16_t s1 = vsubq_s8(vreinterpretq_s8_u8(p1), bias8);
        prism_neon_fma_i8x16(s0, x + j, &acc0, &acc1, &acc2, &acc3);
        prism_neon_fma_i8x16(s1, x + j + 16, &acc0, &acc1, &acc2, &acc3);
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(__riscv_vector)
    size_t pairs = n >> 1;
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    size_t p = 0;
    for (size_t vl; p < pairs; p += vl) {
        vl = __riscv_vsetvl_e32m4(pairs - p);
        vuint8m1_t raw = __riscv_vle8_v_u8m1(w_packed + p, vl);
        vint32m4_t lo_i = __riscv_vsub_vx_i32m4(
            __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(raw, 0x0Fu, vl), vl)),
            8, vl);
        vint32m4_t hi_i = __riscv_vsub_vx_i32m4(
            __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(__riscv_vsrl_vx_u8m1(raw, 4, vl), vl)),
            8, vl);
        vfloat32m4_t xe = __riscv_vlse32_v_f32m4(x + p * 2u, (ptrdiff_t)8, vl);
        vfloat32m4_t xo = __riscv_vlse32_v_f32m4(x + p * 2u + 1u, (ptrdiff_t)8, vl);
        acc = __riscv_vfmacc_vv_f32m4(acc, __riscv_vfcvt_f_x_v_f32m4(lo_i, vl), xe, vl);
        acc = __riscv_vfmacc_vv_f32m4(acc, __riscv_vfcvt_f_x_v_f32m4(hi_i, vl), xo, vl);
    }
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax));
    j = pairs * 2u;
#endif
    const size_t n2 = n & ~(size_t)1u;
    for (; j < n2; j += 2) {
        uint8_t byte = w_packed[j >> 1];
        float w0 = (float)((int)(byte & 0x0Fu) - 8);
        float w1 = (float)((int)(byte >> 4) - 8);
        sum += w0 * x[j] + w1 * x[j + 1];
    }
    if (j < n) {
        uint8_t byte = w_packed[j >> 1];
        float w0 = (float)((int)(byte & 0x0Fu) - 8);
        sum += w0 * x[j];
    }
    return sum;
}

/* ==================== W8A32 & W4A32 Group-Quantized GEMV ==================== */

static inline int prism_simd_gemv_w8a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const int8_t* w_q8,
    const float* scales,
    float* y
) {
    if (!x || !w_q8 || !scales || !y || out_dim == 0 || in_dim == 0 || group_size == 0) {
        return -1;
    }
    const size_t groups_per_row = (in_dim + group_size - 1u) / group_size;
    for (size_t row = 0; row < out_dim; ++row) {
        const int8_t* w_row = w_q8 + row * in_dim;
        const float* s_row = scales + row * groups_per_row;
        float sum = 0.0f;
        for (size_t g = 0; g < groups_per_row; ++g) {
            const size_t start = g * group_size;
            size_t end = start + group_size;
            if (end > in_dim) {
                end = in_dim;
            }
            float partial = prism_simd_dot_i8_f32(w_row + start, x + start, end - start);
            sum += partial * s_row[g];
        }
        y[row] = sum;
    }
    return 0;
}

static inline int prism_simd_gemv_w4a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const uint8_t* w_q4_packed,
    const float* scales,
    float* y
) {
    if (!x || !w_q4_packed || !scales || !y || out_dim == 0 || in_dim == 0 || group_size == 0) {
        return -1;
    }
    const size_t packed_row_bytes = (in_dim + 1u) / 2u;
    const size_t groups_per_row = (in_dim + group_size - 1u) / group_size;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* w_row = w_q4_packed + row * packed_row_bytes;
        const float* s_row = scales + row * groups_per_row;
        float sum = 0.0f;
        for (size_t g = 0; g < groups_per_row; ++g) {
            const size_t start = g * group_size;
            size_t end = start + group_size;
            if (end > in_dim) {
                end = in_dim;
            }
            float partial = 0.0f;
            if ((start & 1u) == 0u) {
                partial = prism_simd_dot_w4_interleaved_f32(
                    w_row + (start >> 1),
                    x + start,
                    end - start
                );
            } else {
                size_t j = start;
                const size_t end_m1 = (end > 0u) ? (end - 1u) : 0u;
                for (; j < end_m1; j += 2) {
                    uint8_t byte = w_row[j >> 1];
                    float w0 = (float)((int)(byte & 0x0Fu) - 8);
                    float w1 = (float)((int)(byte >> 4) - 8);
                    partial += w0 * x[j] + w1 * x[j + 1];
                }
                if (j < end) {
                    uint8_t byte = w_row[j >> 1];
                    float w0 = (float)((int)(byte & 0x0Fu) - 8);
                    partial += w0 * x[j];
                }
            }
            sum += partial * s_row[g];
        }
        y[row] = sum;
    }
    return 0;
}

/* ==================== GGML Native Block GEMV Kernels ==================== */

static inline int prism_simd_gemv_q4_0(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 18u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 18u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const float* xb = x + b * 32u;
            float blk_sum = 0.0f;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            const __m128i bias8 = _mm_set1_epi8(8);
            __m128i raw = _mm_loadu_si128((const __m128i*)qs);
            __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
            __m512 acc0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), _mm512_loadu_ps(xb));
            __m512 acc1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_loadu_ps(xb + 16));
            blk_sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            const __m128i bias8 = _mm_set1_epi8(8);
            __m128i raw = _mm_loadu_si128((const __m128i*)qs);
            __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
            __m256 acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
            __m256 acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8));
            acc0 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), acc0);
            acc1 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), acc1);
            blk_sum = prism_hsum_m256(_mm256_add_ps(acc0, acc1));
#elif defined(__aarch64__) || defined(_M_ARM64)
            uint8x16_t raw = vld1q_u8(qs);
            int8x16_t bias8 = vdupq_n_s8(8);
            int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0Fu))), bias8);
            int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);
            prism_neon_fma_i8x16(w_lo, xb, &acc0, &acc1, &acc2, &acc3);
            prism_neon_fma_i8x16(w_hi, xb + 16, &acc0, &acc1, &acc2, &acc3);
            blk_sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(__riscv_vector)
            size_t vlmax = __riscv_vsetvlmax_e32m4();
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
            for (size_t j = 0, vl; j < 16u; j += vl) {
                vl = __riscv_vsetvl_e32m4(16u - j);
                vuint8m1_t qv = __riscv_vle8_v_u8m1(qs + j, vl);
                vint32m4_t w_lo = __riscv_vsub_vx_i32m4(
                    __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(qv, 0x0Fu, vl), vl)),
                    8, vl);
                vint32m4_t w_hi = __riscv_vsub_vx_i32m4(
                    __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(__riscv_vsrl_vx_u8m1(qv, 4, vl), vl)),
                    8, vl);
                acc = __riscv_vfmacc_vv_f32m4(acc, __riscv_vfcvt_f_x_v_f32m4(w_lo, vl), __riscv_vle32_v_f32m4(xb + j, vl), vl);
                acc = __riscv_vfmacc_vv_f32m4(acc, __riscv_vfcvt_f_x_v_f32m4(w_hi, vl), __riscv_vle32_v_f32m4(xb + 16u + j, vl), vl);
            }
            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            blk_sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax));
#else
            for (size_t j = 0; j < 16u; ++j) {
                uint8_t byte = qs[j];
                blk_sum += (float)((int)(byte & 0x0Fu) - 8) * xb[j]
                         + (float)((int)(byte >> 4) - 8) * xb[j + 16u];
            }
#endif
            row_sum += blk_sum * d;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q8_0(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 34u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 34u;
            const float d = prism_simd_f16_le_to_f32(blk);
            row_sum += d * prism_simd_dot_i8_f32((const int8_t*)(blk + 2u), x + b * 32u, 32u);
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q4_k(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 144u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 144u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const float dmin = prism_simd_f16_le_to_f32(blk + 2u);
            const uint8_t* sc = blk + 4u;
            const uint8_t* qs = blk + 16u;
            const float* xb_blk = x + b * 256u;
            float blk_acc = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                prism_simd_decode_q4k_scale_min(chunk * 2, sc, &sc1, &m1);
                prism_simd_decode_q4k_scale_min(chunk * 2 + 1, sc, &sc2, &m2);
                const float d1 = d * (float)sc1;
                const float min1 = dmin * (float)m1;
                const float d2 = d * (float)sc2;
                const float min2 = dmin * (float)m2;
                const uint8_t* q_slice = qs + (size_t)chunk * 32u;
                const float* xb = xb_blk + (size_t)chunk * 64u;
                float dot1 = 0.0f, sum_x1 = 0.0f, dot2 = 0.0f, sum_x2 = 0.0f;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                const __m128i mask0f = _mm_set1_epi8(0x0F);
                __m512 d1_acc = _mm512_setzero_ps();
                __m512 s1_acc = _mm512_setzero_ps();
                __m512 d2_acc = _mm512_setzero_ps();
                __m512 s2_acc = _mm512_setzero_ps();
                for (size_t l = 0; l < 32u; l += 16u) {
                    __m128i raw = _mm_loadu_si128((const __m128i*)(q_slice + l));
                    __m128i q_lo = _mm_and_si128(raw, mask0f);
                    __m128i q_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    __m512 xv1 = _mm512_loadu_ps(xb + l);
                    __m512 xv2 = _mm512_loadu_ps(xb + 32u + l);
                    d1_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q_lo)), xv1, d1_acc);
                    d2_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q_hi)), xv2, d2_acc);
                    s1_acc = _mm512_add_ps(s1_acc, xv1);
                    s2_acc = _mm512_add_ps(s2_acc, xv2);
                }
                dot1 = _mm512_reduce_add_ps(d1_acc);
                sum_x1 = _mm512_reduce_add_ps(s1_acc);
                dot2 = _mm512_reduce_add_ps(d2_acc);
                sum_x2 = _mm512_reduce_add_ps(s2_acc);
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
                const __m128i mask0f = _mm_set1_epi8(0x0F);
                __m256 d1_acc = _mm256_setzero_ps();
                __m256 s1_acc = _mm256_setzero_ps();
                __m256 d2_acc = _mm256_setzero_ps();
                __m256 s2_acc = _mm256_setzero_ps();
                for (size_t l = 0; l < 32u; l += 16u) {
                    __m128i raw = _mm_loadu_si128((const __m128i*)(q_slice + l));
                    __m128i q_lo = _mm_and_si128(raw, mask0f);
                    __m128i q_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                    __m256 x1a = _mm256_loadu_ps(xb + l);
                    __m256 x1b = _mm256_loadu_ps(xb + l + 8u);
                    __m256 x2a = _mm256_loadu_ps(xb + 32u + l);
                    __m256 x2b = _mm256_loadu_ps(xb + 40u + l);
                    d1_acc = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_lo)), x1a, d1_acc);
                    d1_acc = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_lo, 8))), x1b, d1_acc);
                    d2_acc = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_hi)), x2a, d2_acc);
                    d2_acc = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_hi, 8))), x2b, d2_acc);
                    s1_acc = _mm256_add_ps(s1_acc, _mm256_add_ps(x1a, x1b));
                    s2_acc = _mm256_add_ps(s2_acc, _mm256_add_ps(x2a, x2b));
                }
                dot1 = prism_hsum_m256(d1_acc);
                sum_x1 = prism_hsum_m256(s1_acc);
                dot2 = prism_hsum_m256(d2_acc);
                sum_x2 = prism_hsum_m256(s2_acc);
#elif defined(__aarch64__) || defined(_M_ARM64)
                const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
                float32x4_t d1a = vdupq_n_f32(0.0f), d1b = vdupq_n_f32(0.0f);
                float32x4_t d1c = vdupq_n_f32(0.0f), d1d = vdupq_n_f32(0.0f);
                float32x4_t d2a = vdupq_n_f32(0.0f), d2b = vdupq_n_f32(0.0f);
                float32x4_t d2c = vdupq_n_f32(0.0f), d2d = vdupq_n_f32(0.0f);
                float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
                float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
                for (size_t l = 0; l < 32u; l += 16u) {
                    uint8x16_t raw = vld1q_u8(q_slice + l);
                    uint8x16_t q_lo = vandq_u8(raw, mask0f);
                    uint8x16_t q_hi = vshrq_n_u8(raw, 4);
                    prism_neon_fma_u8x16(q_lo, xb + l, &d1a, &d1b, &d1c, &d1d);
                    prism_neon_fma_u8x16(q_hi, xb + 32u + l, &d2a, &d2b, &d2c, &d2d);
                    s1a = vaddq_f32(s1a, vaddq_f32(vld1q_f32(xb + l), vld1q_f32(xb + l + 4u)));
                    s1b = vaddq_f32(s1b, vaddq_f32(vld1q_f32(xb + l + 8u), vld1q_f32(xb + l + 12u)));
                    s2a = vaddq_f32(s2a, vaddq_f32(vld1q_f32(xb + 32u + l), vld1q_f32(xb + 36u + l)));
                    s2b = vaddq_f32(s2b, vaddq_f32(vld1q_f32(xb + 40u + l), vld1q_f32(xb + 44u + l)));
                }
                dot1 = vaddvq_f32(vaddq_f32(vaddq_f32(d1a, d1b), vaddq_f32(d1c, d1d)));
                dot2 = vaddvq_f32(vaddq_f32(vaddq_f32(d2a, d2b), vaddq_f32(d2c, d2d)));
                sum_x1 = vaddvq_f32(vaddq_f32(s1a, s1b));
                sum_x2 = vaddvq_f32(vaddq_f32(s2a, s2b));
#elif defined(__riscv_vector)
                size_t vlmax = __riscv_vsetvlmax_e32m4();
                vfloat32m4_t vd1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                vfloat32m4_t vd2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                vfloat32m4_t vs1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                vfloat32m4_t vs2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                for (size_t l = 0, vl; l < 32u; l += vl) {
                    vl = __riscv_vsetvl_e32m4(32u - l);
                    vuint8m1_t qv = __riscv_vle8_v_u8m1(q_slice + l, vl);
                    vfloat32m4_t wf1 = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(qv, 0x0Fu, vl), vl), vl);
                    vfloat32m4_t wf2 = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vzext_vf4_u32m4(__riscv_vsrl_vx_u8m1(qv, 4, vl), vl), vl);
                    vfloat32m4_t xv1 = __riscv_vle32_v_f32m4(xb + l, vl);
                    vfloat32m4_t xv2 = __riscv_vle32_v_f32m4(xb + 32u + l, vl);
                    vd1 = __riscv_vfmacc_vv_f32m4(vd1, wf1, xv1, vl);
                    vd2 = __riscv_vfmacc_vv_f32m4(vd2, wf2, xv2, vl);
                    vs1 = __riscv_vfadd_vv_f32m4(vs1, xv1, vl);
                    vs2 = __riscv_vfadd_vv_f32m4(vs2, xv2, vl);
                }
                vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                dot1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vd1, zero, vlmax));
                dot2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vd2, zero, vlmax));
                sum_x1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs1, zero, vlmax));
                sum_x2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs2, zero, vlmax));
#else
                for (size_t l = 0; l < 32u; ++l) {
                    float x1 = xb[l];
                    float x2 = xb[32u + l];
                    dot1 += (float)(q_slice[l] & 0x0Fu) * x1;
                    sum_x1 += x1;
                    dot2 += (float)(q_slice[l] >> 4) * x2;
                    sum_x2 += x2;
                }
#endif
                blk_acc += (d1 * dot1 - min1 * sum_x1) + (d2 * dot2 - min2 * sum_x2);
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q6_k(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 210u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 210u;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128u;
            const int8_t* sc = (const int8_t*)(blk + 192u);
            const float d = prism_simd_f16_le_to_f32(blk + 208u);
            const float* xb_blk = x + b * 256u;
            float blk_acc = 0.0f;

            for (size_t half = 0; half < 2u; ++half) {
                const uint8_t* ql_h = ql + half * 64u;
                const uint8_t* qh_h = qh + half * 32u;
                const int8_t* sc_h = sc + half * 8u;
                const float* xb = xb_blk + half * 128u;

                for (size_t is = 0; is < 2u; ++is) {
                    const size_t l_off = is * 16u;
                    const float s1 = (float)sc_h[is + 0u];
                    const float s2 = (float)sc_h[is + 2u];
                    const float s3 = (float)sc_h[is + 4u];
                    const float s4 = (float)sc_h[is + 6u];
                    float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f, p4 = 0.0f;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                    const __m128i mask0f = _mm_set1_epi8(0x0F);
                    const __m128i mask03 = _mm_set1_epi8(0x03);
                    const __m128i bias32 = _mm_set1_epi8(32);
                    __m128i v_ql0 = _mm_loadu_si128((const __m128i*)(ql_h + l_off));
                    __m128i v_ql1 = _mm_loadu_si128((const __m128i*)(ql_h + 32u + l_off));
                    __m128i v_qh = _mm_loadu_si128((const __m128i*)(qh_h + l_off));
                    __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(v_ql0, mask0f), _mm_slli_epi16(_mm_and_si128(v_qh, mask03), 4)), bias32);
                    __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(v_ql1, mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(v_qh, 2), mask03), 4)), bias32);
                    __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(v_ql0, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(v_qh, 4), mask03), 4)), bias32);
                    __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(v_ql1, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(v_qh, 6), mask03), 4)), bias32);
                    p1 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), _mm512_loadu_ps(xb + l_off + 0u)));
                    p2 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2)), _mm512_loadu_ps(xb + l_off + 32u)));
                    p3 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3)), _mm512_loadu_ps(xb + l_off + 64u)));
                    p4 = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q4)), _mm512_loadu_ps(xb + l_off + 96u)));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
                    const __m128i mask0f = _mm_set1_epi8(0x0F);
                    const __m128i mask03 = _mm_set1_epi8(0x03);
                    const __m128i bias32 = _mm_set1_epi8(32);
                    __m128i v_ql0 = _mm_loadu_si128((const __m128i*)(ql_h + l_off));
                    __m128i v_ql1 = _mm_loadu_si128((const __m128i*)(ql_h + 32u + l_off));
                    __m128i v_qh = _mm_loadu_si128((const __m128i*)(qh_h + l_off));
                    __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(v_ql0, mask0f), _mm_slli_epi16(_mm_and_si128(v_qh, mask03), 4)), bias32);
                    __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(v_ql1, mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(v_qh, 2), mask03), 4)), bias32);
                    __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(v_ql0, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(v_qh, 4), mask03), 4)), bias32);
                    __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(v_ql1, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(v_qh, 6), mask03), 4)), bias32);
                    p1 = prism_hsum_m256(prism_fma_m256(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + l_off + 8u),
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + l_off + 0u))));
                    p2 = prism_hsum_m256(prism_fma_m256(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))), _mm256_loadu_ps(xb + l_off + 40u),
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), _mm256_loadu_ps(xb + l_off + 32u))));
                    p3 = prism_hsum_m256(prism_fma_m256(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8))), _mm256_loadu_ps(xb + l_off + 72u),
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), _mm256_loadu_ps(xb + l_off + 64u))));
                    p4 = prism_hsum_m256(prism_fma_m256(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q4, 8))), _mm256_loadu_ps(xb + l_off + 104u),
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4)), _mm256_loadu_ps(xb + l_off + 96u))));
#elif defined(__aarch64__) || defined(_M_ARM64)
                    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
                    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
                    const int8x16_t bias32 = vdupq_n_s8(32);
                    uint8x16_t v_ql0 = vld1q_u8(ql_h + l_off);
                    uint8x16_t v_ql1 = vld1q_u8(ql_h + 32u + l_off);
                    uint8x16_t v_qh = vld1q_u8(qh_h + l_off);

                    int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v_ql0, mask0f), vshlq_n_u8(vandq_u8(v_qh, mask03), 4))), bias32);
                    int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v_ql1, mask0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(v_qh, 2), mask03), 4))), bias32);
                    int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v_ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(v_qh, 4), mask03), 4))), bias32);
                    int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v_ql1, 4), vshlq_n_u8(vshrq_n_u8(v_qh, 6), 4))), bias32);

                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    prism_neon_fma_i8x16(q1, xb + l_off + 0u, &a0, &a1, &a2, &a3);
                    p1 = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));

                    a0 = vdupq_n_f32(0.0f); a1 = vdupq_n_f32(0.0f); a2 = vdupq_n_f32(0.0f); a3 = vdupq_n_f32(0.0f);
                    prism_neon_fma_i8x16(q2, xb + l_off + 32u, &a0, &a1, &a2, &a3);
                    p2 = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));

                    a0 = vdupq_n_f32(0.0f); a1 = vdupq_n_f32(0.0f); a2 = vdupq_n_f32(0.0f); a3 = vdupq_n_f32(0.0f);
                    prism_neon_fma_i8x16(q3, xb + l_off + 64u, &a0, &a1, &a2, &a3);
                    p3 = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));

                    a0 = vdupq_n_f32(0.0f); a1 = vdupq_n_f32(0.0f); a2 = vdupq_n_f32(0.0f); a3 = vdupq_n_f32(0.0f);
                    prism_neon_fma_i8x16(q4, xb + l_off + 96u, &a0, &a1, &a2, &a3);
                    p4 = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__riscv_vector)
                    size_t vlmax = __riscv_vsetvlmax_e32m4();
                    vfloat32m4_t vp1 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                    vfloat32m4_t vp2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                    vfloat32m4_t vp3 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                    vfloat32m4_t vp4 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
                    for (size_t l = 0, vl; l < 16u; l += vl) {
                        vl = __riscv_vsetvl_e32m4(16u - l);
                        vuint32m4_t ql0 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(ql_h + l_off + l, vl), vl);
                        vuint32m4_t ql1 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(ql_h + 32u + l_off + l, vl), vl);
                        vuint32m4_t qhv = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(qh_h + l_off + l, vl), vl);
                        vint32m4_t iq1 = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_u32m4_i32m4(
                            __riscv_vor_vv_u32m4(__riscv_vand_vx_u32m4(ql0, 0x0Fu, vl), __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(qhv, 0x03u, vl), 4, vl), vl)), 32, vl);
                        vint32m4_t iq2 = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_u32m4_i32m4(
                            __riscv_vor_vv_u32m4(__riscv_vand_vx_u32m4(ql1, 0x0Fu, vl), __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(qhv, 2, vl), 0x03u, vl), 4, vl), vl)), 32, vl);
                        vint32m4_t iq3 = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_u32m4_i32m4(
                            __riscv_vor_vv_u32m4(__riscv_vsrl_vx_u32m4(ql0, 4, vl), __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(qhv, 4, vl), 0x03u, vl), 4, vl), vl)), 32, vl);
                        vint32m4_t iq4 = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_u32m4_i32m4(
                            __riscv_vor_vv_u32m4(__riscv_vsrl_vx_u32m4(ql1, 4, vl), __riscv_vsll_vx_u32m4(__riscv_vsrl_vx_u32m4(qhv, 6, vl), 4, vl), vl)), 32, vl);
                        vp1 = __riscv_vfmacc_vv_f32m4(vp1, __riscv_vfcvt_f_x_v_f32m4(iq1, vl), __riscv_vle32_v_f32m4(xb + l_off + l + 0u, vl), vl);
                        vp2 = __riscv_vfmacc_vv_f32m4(vp2, __riscv_vfcvt_f_x_v_f32m4(iq2, vl), __riscv_vle32_v_f32m4(xb + l_off + l + 32u, vl), vl);
                        vp3 = __riscv_vfmacc_vv_f32m4(vp3, __riscv_vfcvt_f_x_v_f32m4(iq3, vl), __riscv_vle32_v_f32m4(xb + l_off + l + 64u, vl), vl);
                        vp4 = __riscv_vfmacc_vv_f32m4(vp4, __riscv_vfcvt_f_x_v_f32m4(iq4, vl), __riscv_vle32_v_f32m4(xb + l_off + l + 96u, vl), vl);
                    }
                    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                    p1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vp1, zero, vlmax));
                    p2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vp2, zero, vlmax));
                    p3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vp3, zero, vlmax));
                    p4 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vp4, zero, vlmax));
#else
                    for (size_t l = 0; l < 16u; ++l) {
                        uint8_t q0 = ql_h[l_off + l];
                        uint8_t q1b = ql_h[l_off + 32u + l];
                        uint8_t qhb = qh_h[l_off + l];
                        int iq1 = (int)((q0 & 0x0Fu) | ((qhb & 3u) << 4)) - 32;
                        int iq2 = (int)((q1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
                        int iq3 = (int)((q0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
                        int iq4 = (int)((q1b >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;
                        p1 += (float)iq1 * xb[l_off + l + 0u];
                        p2 += (float)iq2 * xb[l_off + l + 32u];
                        p3 += (float)iq3 * xb[l_off + l + 64u];
                        p4 += (float)iq4 * xb[l_off + l + 96u];
                    }
#endif
                    blk_acc += s1 * p1 + s2 * p2 + s3 * p3 + s4 * p4;
                }
            }
            row_sum += blk_acc * d;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline float prism_simd_sum_f32(const float* x, size_t n) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    size_t i = 0u;
    const size_t n4 = n & ~(size_t)3u;
    for (; i < n4; i += 4u) {
        acc0 += x[i + 0u];
        acc1 += x[i + 1u];
        acc2 += x[i + 2u];
        acc3 += x[i + 3u];
    }
    float total = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; ++i) {
        total += x[i];
    }
    return total;
}

static inline float prism_simd_dot_lut4_32(
    const uint8_t* qs,
    const int8_t* lut16,
    const float* xb
) {
    float blk_sum = 0.0f;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const __m128i lut = _mm_loadu_si128((const __m128i*)lut16);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i raw = _mm_loadu_si128((const __m128i*)qs);
    __m128i w_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
    __m128i w_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
    __m512 acc0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_lo)), _mm512_loadu_ps(xb));
    __m512 acc1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_hi)), _mm512_loadu_ps(xb + 16));
    blk_sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m128i lut = _mm_loadu_si128((const __m128i*)lut16);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i raw = _mm_loadu_si128((const __m128i*)qs);
    __m128i w_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
    __m128i w_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
    __m256 acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), _mm256_loadu_ps(xb));
    __m256 acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), _mm256_loadu_ps(xb + 8));
    acc0 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), _mm256_loadu_ps(xb + 16), acc0);
    acc1 = prism_fma_m256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), _mm256_loadu_ps(xb + 24), acc1);
    blk_sum = prism_hsum_m256(_mm256_add_ps(acc0, acc1));
#elif defined(__aarch64__) || defined(_M_ARM64)
    const int8x16_t lut = vld1q_s8(lut16);
    uint8x16_t raw = vld1q_u8(qs);
    int8x16_t w_lo = vqtbl1q_s8(lut, vandq_u8(raw, vdupq_n_u8(0x0Fu)));
    int8x16_t w_hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    prism_neon_fma_i8x16(w_lo, xb, &acc0, &acc1, &acc2, &acc3);
    prism_neon_fma_i8x16(w_hi, xb + 16, &acc0, &acc1, &acc2, &acc3);
    blk_sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(__riscv_vector)
    if (__riscv_vsetvlmax_e8m1() >= 16u) {
        vint8m1_t lut = __riscv_vle8_v_i8m1(lut16, 16u);
        size_t vlmax = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        for (size_t j = 0, vl; j < 16u; j += vl) {
            vl = __riscv_vsetvl_e32m4(16u - j);
            vuint8m1_t qv = __riscv_vle8_v_u8m1(qs + j, vl);
            vuint8m1_t idx_lo = __riscv_vand_vx_u8m1(qv, 0x0Fu, vl);
            vuint8m1_t idx_hi = __riscv_vsrl_vx_u8m1(qv, 4, vl);
            vint8m1_t w_lo = __riscv_vrgather_vv_i8m1(lut, idx_lo, vl);
            vint8m1_t w_hi = __riscv_vrgather_vv_i8m1(lut, idx_hi, vl);
            acc = __riscv_vfmacc_vv_f32m4(
                acc,
                __riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(w_lo, vl), vl),
                __riscv_vle32_v_f32m4(xb + j, vl),
                vl);
            acc = __riscv_vfmacc_vv_f32m4(
                acc,
                __riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(w_hi, vl), vl),
                __riscv_vle32_v_f32m4(xb + 16u + j, vl),
                vl);
        }
        vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        blk_sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vlmax));
    } else {
        for (size_t j = 0; j < 16u; ++j) {
            uint8_t byte = qs[j];
            blk_sum += (float)lut16[byte & 0x0Fu] * xb[j]
                     + (float)lut16[byte >> 4] * xb[j + 16u];
        }
    }
#else
    for (size_t j = 0; j < 16u; ++j) {
        uint8_t byte = qs[j];
        blk_sum += (float)lut16[byte & 0x0Fu] * xb[j]
                 + (float)lut16[byte >> 4] * xb[j + 16u];
    }
#endif
    return blk_sum;
}

static inline int prism_simd_gemv_f32(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    const size_t row_bytes = in_dim * 4u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        size_t i = 0u;
        const size_t n4 = in_dim & ~(size_t)3u;
        for (; i < n4; i += 4u) {
            acc0 += prism_simd_f32_le_to_f32(rb + (i + 0u) * 4u) * x[i + 0u];
            acc1 += prism_simd_f32_le_to_f32(rb + (i + 1u) * 4u) * x[i + 1u];
            acc2 += prism_simd_f32_le_to_f32(rb + (i + 2u) * 4u) * x[i + 2u];
            acc3 += prism_simd_f32_le_to_f32(rb + (i + 3u) * 4u) * x[i + 3u];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; i < in_dim; ++i) {
            sum += prism_simd_f32_le_to_f32(rb + i * 4u) * x[i];
        }
        y[row] = sum;
    }
    return 0;
}

static inline int prism_simd_gemv_f16(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    const size_t row_bytes = in_dim * 2u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        size_t i = 0u;
        const size_t n4 = in_dim & ~(size_t)3u;
        for (; i < n4; i += 4u) {
            acc0 += prism_simd_f16_le_to_f32(rb + (i + 0u) * 2u) * x[i + 0u];
            acc1 += prism_simd_f16_le_to_f32(rb + (i + 1u) * 2u) * x[i + 1u];
            acc2 += prism_simd_f16_le_to_f32(rb + (i + 2u) * 2u) * x[i + 2u];
            acc3 += prism_simd_f16_le_to_f32(rb + (i + 3u) * 2u) * x[i + 3u];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; i < in_dim; ++i) {
            sum += prism_simd_f16_le_to_f32(rb + i * 2u) * x[i];
        }
        y[row] = sum;
    }
    return 0;
}

static inline int prism_simd_gemv_bf16(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    const size_t row_bytes = in_dim * 2u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        size_t i = 0u;
        const size_t n4 = in_dim & ~(size_t)3u;
        for (; i < n4; i += 4u) {
            acc0 += prism_simd_bf16_le_to_f32(rb + (i + 0u) * 2u) * x[i + 0u];
            acc1 += prism_simd_bf16_le_to_f32(rb + (i + 1u) * 2u) * x[i + 1u];
            acc2 += prism_simd_bf16_le_to_f32(rb + (i + 2u) * 2u) * x[i + 2u];
            acc3 += prism_simd_bf16_le_to_f32(rb + (i + 3u) * 2u) * x[i + 3u];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; i < in_dim; ++i) {
            sum += prism_simd_bf16_le_to_f32(rb + i * 2u) * x[i];
        }
        y[row] = sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q4_1(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 20u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 20u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const float m = prism_simd_f16_le_to_f32(blk + 2u);
            const uint8_t* qs = blk + 4u;
            const float* xb = x + b * 32u;
            int8_t w_buf[32];
            for (size_t j = 0; j < 16u; ++j) {
                uint8_t byte = qs[j];
                w_buf[j] = (int8_t)(byte & 0x0Fu);
                w_buf[j + 16u] = (int8_t)(byte >> 4);
            }
            const float dot_q = prism_simd_dot_i8_f32(w_buf, xb, 32u);
            const float sum_x = prism_simd_sum_f32(xb, 32u);
            row_sum += dot_q * d + sum_x * m;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q5_0(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 22u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 22u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint32_t qh = prism_simd_u32_le(blk + 2u);
            const uint8_t* qs = blk + 6u;
            int8_t w_buf[32];
            for (size_t j = 0; j < 16u; ++j) {
                uint8_t byte = qs[j];
                uint32_t xh0 = ((qh >> j) & 1u) << 4;
                uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                w_buf[j] = (int8_t)((int32_t)((uint32_t)(byte & 0x0Fu) | xh0) - 16);
                w_buf[j + 16u] = (int8_t)((int32_t)((uint32_t)(byte >> 4) | xh1) - 16);
            }
            row_sum += d * prism_simd_dot_i8_f32(w_buf, x + b * 32u, 32u);
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q5_1(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 24u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 24u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const float m = prism_simd_f16_le_to_f32(blk + 2u);
            const uint32_t qh = prism_simd_u32_le(blk + 4u);
            const uint8_t* qs = blk + 8u;
            const float* xb = x + b * 32u;
            int8_t w_buf[32];
            for (size_t j = 0; j < 16u; ++j) {
                uint8_t byte = qs[j];
                uint32_t xh0 = ((qh >> j) & 1u) << 4;
                uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                w_buf[j] = (int8_t)((uint32_t)(byte & 0x0Fu) | xh0);
                w_buf[j + 16u] = (int8_t)((uint32_t)(byte >> 4) | xh1);
            }
            const float dot_q = prism_simd_dot_i8_f32(w_buf, xb, 32u);
            const float sum_x = prism_simd_sum_f32(xb, 32u);
            row_sum += dot_q * d + sum_x * m;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q2_k(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 84u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 84u;
            const uint8_t* scales = blk;
            const uint8_t* qs = blk + 16u;
            const float d = prism_simd_f16_le_to_f32(blk + 80u);
            const float dmin = prism_simd_f16_le_to_f32(blk + 82u);
            const float* xb_blk = x + b * 256u;
            size_t x_off = 0u;
            size_t is = 0u;
            float blk_acc = 0.0f;
            for (size_t chunk = 0; chunk < 2u; ++chunk) {
                const uint8_t* q = qs + chunk * 32u;
                unsigned int shift = 0u;
                for (size_t iter = 0; iter < 4u; ++iter) {
                    for (size_t half = 0; half < 2u; ++half) {
                        const uint8_t sc = scales[is++];
                        const float dl = d * (float)(sc & 0x0Fu);
                        const float ml = dmin * (float)(sc >> 4);
                        const uint8_t* q_half = q + half * 16u;
                        const float* x_half = xb_blk + x_off;
                        int8_t w_buf[16];
                        for (size_t l = 0; l < 16u; ++l) {
                            w_buf[l] = (int8_t)((q_half[l] >> shift) & 3u);
                        }
                        const float dot_q = prism_simd_dot_i8_f32(w_buf, x_half, 16u);
                        const float sum_x = prism_simd_sum_f32(x_half, 16u);
                        blk_acc += dl * dot_q - ml * sum_x;
                        x_off += 16u;
                    }
                    shift += 2u;
                }
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q3_k(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0F0F0F0Fu;
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 110u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 110u;
            const uint8_t* hm = blk;
            const uint8_t* qs = blk + 32u;
            uint32_t aux[4];
            aux[0] = prism_simd_u32_le(blk + 96u);
            aux[1] = prism_simd_u32_le(blk + 100u);
            aux[2] = prism_simd_u32_le(blk + 104u);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            int8_t sc[16];
            for (size_t i = 0; i < 4u; ++i) {
                uint32_t word = aux[i];
                sc[i * 4u + 0u] = (int8_t)(uint8_t)(word & 0xFFu);
                sc[i * 4u + 1u] = (int8_t)(uint8_t)((word >> 8) & 0xFFu);
                sc[i * 4u + 2u] = (int8_t)(uint8_t)((word >> 16) & 0xFFu);
                sc[i * 4u + 3u] = (int8_t)(uint8_t)((word >> 24) & 0xFFu);
            }
            const float d_all = prism_simd_f16_le_to_f32(blk + 108u);
            const float* xb_blk = x + b * 256u;
            size_t x_off = 0u;
            size_t is = 0u;
            uint8_t m = 1u;
            float blk_acc = 0.0f;
            for (size_t chunk = 0; chunk < 2u; ++chunk) {
                const uint8_t* q = qs + chunk * 32u;
                unsigned int shift = 0u;
                for (size_t iter = 0; iter < 4u; ++iter) {
                    for (size_t half = 0; half < 2u; ++half) {
                        const size_t half_off = half * 16u;
                        const float s = (float)sc[is++] - 32.0f;
                        int8_t w_buf[16];
                        for (size_t l = 0; l < 16u; ++l) {
                            int qv = (int)((q[half_off + l] >> shift) & 3u)
                                - ((hm[half_off + l] & m) != 0u ? 0 : 4);
                            w_buf[l] = (int8_t)qv;
                        }
                        blk_acc += s * prism_simd_dot_i8_f32(w_buf, xb_blk + x_off, 16u);
                        x_off += 16u;
                    }
                    shift += 2u;
                    m = (uint8_t)(m << 1);
                }
            }
            row_sum += d_all * blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_q5_k(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 176u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 176u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const float dmin = prism_simd_f16_le_to_f32(blk + 2u);
            const uint8_t* sc = blk + 4u;
            const uint8_t* qh = blk + 16u;
            const uint8_t* qs = blk + 48u;
            const float* xb_blk = x + b * 256u;
            uint8_t u1 = 1u;
            uint8_t u2 = 2u;
            float blk_acc = 0.0f;
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                prism_simd_decode_q4k_scale_min(chunk * 2, sc, &sc1, &m1);
                prism_simd_decode_q4k_scale_min(chunk * 2 + 1, sc, &sc2, &m2);
                const float d1 = d * (float)sc1;
                const float min1 = dmin * (float)m1;
                const float d2 = d * (float)sc2;
                const float min2 = dmin * (float)m2;
                const uint8_t* ql = qs + (size_t)chunk * 32u;
                const float* xb = xb_blk + (size_t)chunk * 64u;
                int8_t w1[32], w2[32];
                for (size_t l = 0; l < 32u; ++l) {
                    w1[l] = (int8_t)((ql[l] & 0x0Fu) + ((qh[l] & u1) != 0u ? 16u : 0u));
                    w2[l] = (int8_t)((ql[l] >> 4) + ((qh[l] & u2) != 0u ? 16u : 0u));
                }
                const float dot1 = prism_simd_dot_i8_f32(w1, xb, 32u);
                const float sum_x1 = prism_simd_sum_f32(xb, 32u);
                const float dot2 = prism_simd_dot_i8_f32(w2, xb + 32u, 32u);
                const float sum_x2 = prism_simd_sum_f32(xb + 32u, 32u);
                blk_acc += (d1 * dot1 - min1 * sum_x1) + (d2 * dot2 - min2 * sum_x2);
                u1 = (uint8_t)(u1 << 2);
                u2 = (uint8_t)(u2 << 2);
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq4_nl(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const int8_t* lut = prism_ggml_iq_table_blob()->kvalues_iq4nl;
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 18u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 18u;
            const float d = prism_simd_f16_le_to_f32(blk);
            row_sum += d * prism_simd_dot_lut4_32(blk + 2u, lut, x + b * 32u);
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq4_xs(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const int8_t* lut = prism_ggml_iq_table_blob()->kvalues_iq4nl;
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 136u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 136u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint16_t scales_h = prism_simd_u16_le(blk + 2u);
            const uint8_t* scales_l = blk + 4u;
            const uint8_t* qs = blk + 8u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib = 0; ib < 8u; ++ib) {
                const int ls = (int)((scales_l[ib / 2u] >> (4u * (ib & 1u))) & 0x0Fu)
                    | (int)(((scales_h >> (2u * ib)) & 3u) << 4);
                const float dl = d * (float)(ls - 32);
                blk_acc += dl * prism_simd_dot_lut4_32(qs + ib * 16u, lut, xb + ib * 32u);
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline float prism_simd_dot_iq2_sub8(
    uint64_t grid_u64,
    uint8_t signs,
    const uint8_t* kmask,
    const float* xb
) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t j = 0; j < 8u; j += 4u) {
        float g0 = (float)(uint8_t)(grid_u64 >> ((j + 0u) * 8u));
        float g1 = (float)(uint8_t)(grid_u64 >> ((j + 1u) * 8u));
        float g2 = (float)(uint8_t)(grid_u64 >> ((j + 2u) * 8u));
        float g3 = (float)(uint8_t)(grid_u64 >> ((j + 3u) * 8u));
        acc0 += ((signs & kmask[j + 0u]) ? -g0 : g0) * xb[j + 0u];
        acc1 += ((signs & kmask[j + 1u]) ? -g1 : g1) * xb[j + 1u];
        acc2 += ((signs & kmask[j + 2u]) ? -g2 : g2) * xb[j + 2u];
        acc3 += ((signs & kmask[j + 3u]) ? -g3 : g3) * xb[j + 3u];
    }
    return (acc0 + acc1) + (acc2 + acc3);
}

static inline float prism_simd_dot_iq3_sub8(
    uint32_t grid1,
    uint32_t grid2,
    uint8_t signs,
    const uint8_t* kmask,
    const float* xb
) {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (size_t j = 0; j < 4u; ++j) {
        float g1 = (float)(uint8_t)(grid1 >> (j * 8u));
        float g2 = (float)(uint8_t)(grid2 >> (j * 8u));
        acc0 += ((signs & kmask[j + 0u]) ? -g1 : g1) * xb[j + 0u];
        acc1 += ((signs & kmask[j + 4u]) ? -g2 : g2) * xb[j + 4u];
    }
    return acc0 + acc1;
}

static inline float prism_simd_dot_iq1_sub8(
    uint32_t grid_gpu,
    float delta,
    const float* xb
) {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (size_t j = 0; j < 4u; ++j) {
        int v_lo = (int)((grid_gpu >> (j * 8u)) & 0x0Fu) - 1;
        int v_hi = (int)((grid_gpu >> (j * 8u + 4u)) & 0x0Fu) - 1;
        acc0 += ((float)v_lo + delta) * xb[j];
        acc1 += ((float)v_hi + delta) * xb[j + 4u];
    }
    return acc0 + acc1;
}

static inline int prism_simd_gemv_iq2_xxs(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 66u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 66u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib32 = 0; ib32 < 8u; ++ib32) {
                const uint8_t* c = qs + ib32 * 8u;
                const uint32_t aux32_1 = prism_simd_u32_le(c + 4u);
                const float db = d * (0.5f + (float)(aux32_1 >> 28)) * 0.25f;
                float sub_acc = 0.0f;
                for (size_t l = 0; l < 4u; ++l) {
                    const uint64_t grid = tbl->iq2xxs_grid[c[l]];
                    const uint8_t signs = tbl->ksigns_iq2xs[(aux32_1 >> (7u * l)) & 127u];
                    sub_acc += prism_simd_dot_iq2_sub8(grid, signs, tbl->kmask_iq2xs, xb + ib32 * 32u + l * 8u);
                }
                blk_acc += db * sub_acc;
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq2_xs(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 74u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 74u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const uint8_t* scales = blk + 66u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib32 = 0; ib32 < 8u; ++ib32) {
                const uint8_t sc = scales[ib32];
                const float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                float h0 = 0.0f, h1 = 0.0f;
                for (size_t l = 0; l < 4u; ++l) {
                    const uint16_t q = prism_simd_u16_le(qs + (ib32 * 4u + l) * 2u);
                    const uint64_t grid = tbl->iq2xs_grid[q & 511u];
                    const uint8_t signs = tbl->ksigns_iq2xs[q >> 9];
                    float sub = prism_simd_dot_iq2_sub8(grid, signs, tbl->kmask_iq2xs, xb + ib32 * 32u + l * 8u);
                    if (l < 2u) {
                        h0 += sub;
                    } else {
                        h1 += sub;
                    }
                }
                blk_acc += db0 * h0 + db1 * h1;
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq2_s(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 82u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 82u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const uint8_t* signs = blk + 34u;
            const uint8_t* qh = blk + 66u;
            const uint8_t* scales = blk + 74u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib32 = 0; ib32 < 8u; ++ib32) {
                const uint8_t sc = scales[ib32];
                const float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                const uint32_t qh_b = (uint32_t)qh[ib32];
                float h0 = 0.0f, h1 = 0.0f;
                for (size_t l = 0; l < 4u; ++l) {
                    const uint32_t idx = (uint32_t)qs[ib32 * 4u + l] | ((qh_b << (8u - 2u * l)) & 0x300u);
                    const uint64_t grid = tbl->iq2s_grid[idx];
                    float sub = prism_simd_dot_iq2_sub8(
                        grid,
                        signs[ib32 * 4u + l],
                        tbl->kmask_iq2xs,
                        xb + ib32 * 32u + l * 8u
                    );
                    if (l < 2u) {
                        h0 += sub;
                    } else {
                        h1 += sub;
                    }
                }
                blk_acc += db0 * h0 + db1 * h1;
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq3_xxs(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 98u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 98u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const uint8_t* scales_and_signs = blk + 66u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib32 = 0; ib32 < 8u; ++ib32) {
                const uint32_t aux32 = prism_simd_u32_le(scales_and_signs + 4u * ib32);
                const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                float sub_acc = 0.0f;
                for (size_t l = 0; l < 4u; ++l) {
                    const uint8_t s_byte = tbl->ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
                    const uint32_t g1 = tbl->iq3xxs_grid[qs[ib32 * 8u + 2u * l]];
                    const uint32_t g2 = tbl->iq3xxs_grid[qs[ib32 * 8u + 2u * l + 1u]];
                    sub_acc += prism_simd_dot_iq3_sub8(g1, g2, s_byte, tbl->kmask_iq2xs, xb + ib32 * 32u + l * 8u);
                }
                blk_acc += db * sub_acc;
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq3_s(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 110u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 110u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const uint8_t* qh = blk + 66u;
            const uint8_t* signs = blk + 74u;
            const uint8_t* scales = blk + 106u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib_pair = 0; ib_pair < 4u; ++ib_pair) {
                const uint8_t sc = scales[ib_pair];
                const float dbs[2] = {
                    d * (float)(1u + 2u * (uint32_t)(sc & 0x0Fu)),
                    d * (float)(1u + 2u * (uint32_t)(sc >> 4))
                };
                for (size_t half = 0; half < 2u; ++half) {
                    const size_t ib32 = ib_pair * 2u + half;
                    const uint32_t qh_b = (uint32_t)qh[ib32];
                    float sub_acc = 0.0f;
                    for (size_t l = 0; l < 4u; ++l) {
                        const uint32_t idx1 = (uint32_t)qs[ib32 * 8u + 2u * l] | ((qh_b << (8u - 2u * l)) & 256u);
                        const uint32_t idx2 = (uint32_t)qs[ib32 * 8u + 2u * l + 1u] | ((qh_b << (7u - 2u * l)) & 256u);
                        sub_acc += prism_simd_dot_iq3_sub8(
                            tbl->iq3s_grid[idx1],
                            tbl->iq3s_grid[idx2],
                            signs[ib32 * 4u + l],
                            tbl->kmask_iq2xs,
                            xb + ib32 * 32u + l * 8u
                        );
                    }
                    blk_acc += dbs[half] * sub_acc;
                }
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq1_s(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 50u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 50u;
            const float d = prism_simd_f16_le_to_f32(blk);
            const uint8_t* qs = blk + 2u;
            const uint8_t* qh = blk + 34u;
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib = 0; ib < 8u; ++ib) {
                const uint16_t qh_ib = prism_simd_u16_le(qh + 2u * ib);
                const float dl = d * (float)(2u * (uint32_t)((qh_ib >> 12) & 7u) + 1u);
                const float delta = (qh_ib & 0x8000u) ? -PRISM_GGML_IQ1S_DELTA : PRISM_GGML_IQ1S_DELTA;
                float sub_acc = 0.0f;
                for (size_t l = 0; l < 4u; ++l) {
                    const uint32_t idx = (uint32_t)qs[4u * ib + l]
                        | (((uint32_t)(qh_ib >> (3u * l)) & 7u) << 8);
                    sub_acc += prism_simd_dot_iq1_sub8(tbl->iq1s_grid_gpu[idx], delta, xb + ib * 32u + l * 8u);
                }
                blk_acc += dl * sub_acc;
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_iq1_m(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const PrismGgmlIqTableBlob* tbl = prism_ggml_iq_table_blob();
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 56u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 56u;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32u;
            const uint16_t sc[4] = {
                prism_simd_u16_le(blk + 48u),
                prism_simd_u16_le(blk + 50u),
                prism_simd_u16_le(blk + 52u),
                prism_simd_u16_le(blk + 54u)
            };
            const uint16_t scale_bits = (uint16_t)(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u)
            );
            const float d = prism_simd_f16_bits_to_f32(scale_bits);
            const float* xb = x + b * 256u;
            float blk_acc = 0.0f;
            for (size_t ib = 0; ib < 8u; ++ib) {
                const uint16_t word = sc[ib / 2u];
                const unsigned int sh = (unsigned int)(6u * (ib & 1u));
                const float dl1 = d * (float)(2u * (uint32_t)((word >> sh) & 0x7u) + 1u);
                const float dl2 = d * (float)(2u * (uint32_t)((word >> (sh + 3u)) & 0x7u) + 1u);
                const uint8_t* qs_ib = qs + 4u * ib;
                const uint8_t* qh_ib = qh + 2u * ib;
                const uint32_t idx[4] = {
                    (uint32_t)qs_ib[0] | (((uint32_t)qh_ib[0] << 8) & 0x700u),
                    (uint32_t)qs_ib[1] | (((uint32_t)qh_ib[0] << 4) & 0x700u),
                    (uint32_t)qs_ib[2] | (((uint32_t)qh_ib[1] << 8) & 0x700u),
                    (uint32_t)qs_ib[3] | (((uint32_t)qh_ib[1] << 4) & 0x700u)
                };
                const float delta[4] = {
                    (qh_ib[0] & 0x08u) ? -PRISM_GGML_IQ1S_DELTA : PRISM_GGML_IQ1S_DELTA,
                    (qh_ib[0] & 0x80u) ? -PRISM_GGML_IQ1S_DELTA : PRISM_GGML_IQ1S_DELTA,
                    (qh_ib[1] & 0x08u) ? -PRISM_GGML_IQ1S_DELTA : PRISM_GGML_IQ1S_DELTA,
                    (qh_ib[1] & 0x80u) ? -PRISM_GGML_IQ1S_DELTA : PRISM_GGML_IQ1S_DELTA
                };
                float h0 = 0.0f, h1 = 0.0f;
                for (size_t l = 0; l < 4u; ++l) {
                    float sub = prism_simd_dot_iq1_sub8(tbl->iq1s_grid_gpu[idx[l]], delta[l], xb + ib * 32u + l * 8u);
                    if (l < 2u) {
                        h0 += sub;
                    } else {
                        h1 += sub;
                    }
                }
                blk_acc += dl1 * h0 + dl2 * h1;
            }
            row_sum += blk_acc;
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_tq1_0(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    static const uint8_t kPow3[5] = { 1u, 3u, 9u, 27u, 81u };
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 54u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 54u;
            const float d = prism_simd_f16_le_to_f32(blk + 52u);
            const float* xb = x + b * 256u;
            int8_t w_buf[256];
            size_t out_idx = 0u;
            for (size_t n = 0; n < 5u; ++n) {
                for (size_t m = 0; m < 32u; ++m) {
                    uint8_t q = (uint8_t)(blk[m] * kPow3[n]);
                    int xi = (int)(((uint16_t)q * 3u) >> 8);
                    w_buf[out_idx++] = (int8_t)(xi - 1);
                }
            }
            for (size_t n = 0; n < 5u; ++n) {
                for (size_t m = 0; m < 16u; ++m) {
                    uint8_t q = (uint8_t)(blk[32u + m] * kPow3[n]);
                    int xi = (int)(((uint16_t)q * 3u) >> 8);
                    w_buf[out_idx++] = (int8_t)(xi - 1);
                }
            }
            for (size_t n = 0; n < 4u; ++n) {
                for (size_t m = 0; m < 4u; ++m) {
                    uint8_t q = (uint8_t)(blk[48u + m] * kPow3[n]);
                    int xi = (int)(((uint16_t)q * 3u) >> 8);
                    w_buf[out_idx++] = (int8_t)(xi - 1);
                }
            }
            row_sum += d * prism_simd_dot_i8_f32(w_buf, xb, 256u);
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_tq2_0(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 256u) != 0u) {
        return -1;
    }
    const size_t nb = in_dim / 256u;
    const size_t row_bytes = nb * 66u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 66u;
            const float d = prism_simd_f16_le_to_f32(blk + 64u);
            const float* xb = x + b * 256u;
            int8_t w_buf[256];
            size_t out_idx = 0u;
            for (size_t chunk = 0; chunk < 2u; ++chunk) {
                const uint8_t* q = blk + chunk * 32u;
                for (size_t l = 0; l < 4u; ++l) {
                    unsigned int shift = (unsigned int)(l * 2u);
                    for (size_t m = 0; m < 32u; ++m) {
                        int qv = (int)((q[m] >> shift) & 3u) - 1;
                        w_buf[out_idx++] = (int8_t)qv;
                    }
                }
            }
            row_sum += d * prism_simd_dot_i8_f32(w_buf, xb, 256u);
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_mxfp4(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if ((in_dim % 32u) != 0u) {
        return -1;
    }
    const int8_t* lut = prism_ggml_iq_table_blob()->kvalues_mxfp4;
    const size_t nb = in_dim / 32u;
    const size_t row_bytes = nb * 17u;
    for (size_t row = 0; row < out_dim; ++row) {
        const uint8_t* rb = raw_w + row * row_bytes;
        float row_sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rb + b * 17u;
            const float d = prism_simd_e8m0_to_fp32_half(blk[0]);
            row_sum += d * prism_simd_dot_lut4_32(blk + 1u, lut, x + b * 32u);
        }
        y[row] = row_sum;
    }
    return 0;
}

static inline int prism_simd_gemv_ggml(
    uint32_t ggml_type,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    if (!x || !raw_w || !y || out_dim == 0u || in_dim == 0u) {
        return -1;
    }
    switch (ggml_type) {
        case PRISM_GGML_TYPE_F32:     return prism_simd_gemv_f32(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_F16:     return prism_simd_gemv_f16(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_BF16:    return prism_simd_gemv_bf16(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q4_0:    return prism_simd_gemv_q4_0(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q4_1:    return prism_simd_gemv_q4_1(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q5_0:    return prism_simd_gemv_q5_0(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q5_1:    return prism_simd_gemv_q5_1(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q8_0:    return prism_simd_gemv_q8_0(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q2_K:    return prism_simd_gemv_q2_k(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q3_K:    return prism_simd_gemv_q3_k(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q4_K:    return prism_simd_gemv_q4_k(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q5_K:    return prism_simd_gemv_q5_k(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_Q6_K:    return prism_simd_gemv_q6_k(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ2_XXS: return prism_simd_gemv_iq2_xxs(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ2_XS:  return prism_simd_gemv_iq2_xs(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ3_XXS: return prism_simd_gemv_iq3_xxs(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ1_S:   return prism_simd_gemv_iq1_s(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ4_NL:  return prism_simd_gemv_iq4_nl(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ3_S:   return prism_simd_gemv_iq3_s(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ2_S:   return prism_simd_gemv_iq2_s(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ4_XS:  return prism_simd_gemv_iq4_xs(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_IQ1_M:   return prism_simd_gemv_iq1_m(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_TQ1_0:   return prism_simd_gemv_tq1_0(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_TQ2_0:   return prism_simd_gemv_tq2_0(out_dim, in_dim, x, raw_w, y);
        case PRISM_GGML_TYPE_MXFP4:   return prism_simd_gemv_mxfp4(out_dim, in_dim, x, raw_w, y);
        default:                      return -1;
    }
}

static inline int prism_simd_gemv_ggml_abi(
    uint32_t abi_kind,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    uint32_t ggml_type = prism_simd_abi_to_ggml_type(abi_kind);
    if (ggml_type == 0xFFFFFFFFu) {
        return -1;
    }
    return prism_simd_gemv_ggml(ggml_type, out_dim, in_dim, x, raw_w, y);
}

int prism_hal_cpu_gemv_ggml_simd(
    uint32_t ggml_type,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
);

int prism_hal_cpu_gemv_ggml_abi_simd(
    uint32_t abi_kind,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
);

const PrismGgmlIqTableBlob* prism_hal_cpu_iq_table_blob(void);

const char* prism_hal_cpu_simd_arch(void);

int prism_hal_cpu_dot_i8_simd(
    size_t n,
    const int8_t* a,
    const int8_t* b,
    int32_t* out_dot
);

/* 16 KiB / 64 B aligned allocation with NUMA memory policy and parallel first-touch page faulting. */
void* prism_hal_cpu_alloc_numa_first_touch(size_t bytes, uint32_t numa_node);

void prism_hal_cpu_free_numa(void* ptr, size_t bytes);

/* Best-effort thread affinity binding to cores belonging to `numa_node` (`worker_idx` rotates if single-core). */
int prism_hal_cpu_bind_thread_numa(uint32_t numa_node, uint32_t worker_idx);

#ifdef __cplusplus
}
#endif

#endif /* PRISM_HAL_CPU_SIMD_H */
