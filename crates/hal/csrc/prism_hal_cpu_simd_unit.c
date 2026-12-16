#include "prism_hal_cpu_simd.h"

#ifndef PRISM_SIMD_OPS_SYMBOL
#define PRISM_SIMD_OPS_SYMBOL prism_cpu_simd_ops_baseline
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define PRISM_SIMD_UNIT_ARCH_TAG "x86_64_avx512_vnni"
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#define PRISM_SIMD_UNIT_ARCH_TAG "x86_64_avx2_fma"
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
#define PRISM_SIMD_UNIT_ARCH_TAG "aarch64_neon_dotprod"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define PRISM_SIMD_UNIT_ARCH_TAG "aarch64_neon"
#elif defined(__riscv_vector)
#define PRISM_SIMD_UNIT_ARCH_TAG "riscv64_rvv1"
#else
#define PRISM_SIMD_UNIT_ARCH_TAG "scalar"
#endif

typedef struct PrismCpuSimdOps {
    const char* arch_tag;
    int (*gemv_w8a32)(
        size_t out_dim,
        size_t in_dim,
        size_t group_size,
        const float* x,
        const int8_t* w_q8,
        const float* scales,
        float* y
    );
    int (*gemv_w4a32)(
        size_t out_dim,
        size_t in_dim,
        size_t group_size,
        const float* x,
        const uint8_t* w_q4_packed,
        const float* scales,
        float* y
    );
    int (*gemv_ggml)(
        uint32_t ggml_type,
        size_t out_dim,
        size_t in_dim,
        const float* x,
        const uint8_t* raw_w,
        float* y
    );
    int (*gemv_ggml_abi)(
        uint32_t abi_kind,
        size_t out_dim,
        size_t in_dim,
        const float* x,
        const uint8_t* raw_w,
        float* y
    );
    int32_t (*dot_i8_i8)(
        const int8_t* a,
        const int8_t* b,
        size_t n
    );
} PrismCpuSimdOps;

const PrismCpuSimdOps* PRISM_SIMD_OPS_SYMBOL(void);

static int prism_simd_unit_gemv_w8a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const int8_t* w_q8,
    const float* scales,
    float* y
) {
    return prism_simd_gemv_w8a32(out_dim, in_dim, group_size, x, w_q8, scales, y);
}

static int prism_simd_unit_gemv_w4a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const uint8_t* w_q4_packed,
    const float* scales,
    float* y
) {
    return prism_simd_gemv_w4a32(out_dim, in_dim, group_size, x, w_q4_packed, scales, y);
}

static int prism_simd_unit_gemv_ggml(
    uint32_t ggml_type,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    return prism_simd_gemv_ggml(ggml_type, out_dim, in_dim, x, raw_w, y);
}

static int prism_simd_unit_gemv_ggml_abi(
    uint32_t abi_kind,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    return prism_simd_gemv_ggml_abi(abi_kind, out_dim, in_dim, x, raw_w, y);
}

static int32_t prism_simd_unit_dot_i8_i8(
    const int8_t* a,
    const int8_t* b,
    size_t n
) {
    return prism_simd_dot_i8_i8(a, b, n);
}

const PrismCpuSimdOps* PRISM_SIMD_OPS_SYMBOL(void) {
    static const PrismCpuSimdOps k_ops = {
        .arch_tag = PRISM_SIMD_UNIT_ARCH_TAG,
        .gemv_w8a32 = prism_simd_unit_gemv_w8a32,
        .gemv_w4a32 = prism_simd_unit_gemv_w4a32,
        .gemv_ggml = prism_simd_unit_gemv_ggml,
        .gemv_ggml_abi = prism_simd_unit_gemv_ggml_abi,
        .dot_i8_i8 = prism_simd_unit_dot_i8_i8,
    };
    return &k_ops;
}
