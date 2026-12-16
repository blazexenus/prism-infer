#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "prism_hal.h"
#include "prism_ggml_iq_tables.h"
#include "prism_hal_cpu_gemm.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define PRISM_HAL_HAS_NEON 1
#endif

#ifdef PRISM_HAL_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#ifdef __APPLE__
#include <libkern/OSThermalNotification.h>
#include <mach/mach.h>
#include <notify.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/auxv.h>
#include <sys/syscall.h>
#endif
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(PRISM_HAL_HAS_AVX2_UNIT) || defined(PRISM_HAL_HAS_AVX512_UNIT))
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

typedef struct PrismCpuSimdOps {
    const char* arch_tag;
    int (*gemv_w8a32)(size_t out_dim, size_t in_dim, size_t group_size, const float* x, const int8_t* w_q8, const float* scales, float* y);
    int (*gemv_w4a32)(size_t out_dim, size_t in_dim, size_t group_size, const float* x, const uint8_t* w_q4_packed, const float* scales, float* y);
    int (*gemv_ggml)(uint32_t ggml_type, size_t out_dim, size_t in_dim, const float* x, const uint8_t* raw_w, float* y);
    int (*gemv_ggml_abi)(uint32_t abi_kind, size_t out_dim, size_t in_dim, const float* x, const uint8_t* raw_w, float* y);
    int32_t (*dot_i8_i8)(const int8_t* a, const int8_t* b, size_t n);
} PrismCpuSimdOps;

extern const PrismCpuSimdOps* prism_cpu_simd_ops_baseline(void);
#ifdef PRISM_HAL_HAS_AVX2_UNIT
extern const PrismCpuSimdOps* prism_cpu_simd_ops_avx2(void);
#endif
#ifdef PRISM_HAL_HAS_AVX512_UNIT
extern const PrismCpuSimdOps* prism_cpu_simd_ops_avx512(void);
#endif
#ifdef PRISM_HAL_HAS_DOTPROD_UNIT
extern const PrismCpuSimdOps* prism_cpu_simd_ops_dotprod(void);
#endif

static const PrismCpuSimdOps* g_prism_simd_ops = NULL;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(PRISM_HAL_HAS_AVX2_UNIT) || defined(PRISM_HAL_HAS_AVX512_UNIT))
static void prism_cpuid_count(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
#ifdef _MSC_VER
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, (int)leaf, (int)subleaf);
    for (int i = 0; i < 4; ++i) out[i] = (uint32_t)regs[i];
#else
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#endif
}

static uint64_t prism_xgetbv0(void) {
#ifdef _MSC_VER
    return (uint64_t)_xgetbv(0u);
#else
    uint32_t eax = 0u, edx = 0u;
    __asm__ volatile ("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | (uint64_t)eax;
#endif
}
#endif

static const PrismCpuSimdOps* prism_cpu_simd_detect_ops(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(PRISM_HAL_HAS_AVX2_UNIT) || defined(PRISM_HAL_HAS_AVX512_UNIT))
    uint32_t leaf0[4] = {0u, 0u, 0u, 0u}, leaf1[4] = {0u, 0u, 0u, 0u}, leaf7[4] = {0u, 0u, 0u, 0u};
    prism_cpuid_count(0u, 0u, leaf0);
    if (leaf0[0] < 7u) return prism_cpu_simd_ops_baseline();
    prism_cpuid_count(1u, 0u, leaf1);
    if ((leaf1[2] & (1u << 27)) == 0u) return prism_cpu_simd_ops_baseline();
    const uint64_t xcr0 = prism_xgetbv0();
    const int has_fma = (leaf1[2] & (1u << 12)) != 0u;
    prism_cpuid_count(7u, 0u, leaf7);
#ifdef PRISM_HAL_HAS_AVX512_UNIT
    if ((xcr0 & 0xE6u) == 0xE6u &&
        (leaf7[1] & (1u << 16)) != 0u &&
        (leaf7[1] & (1u << 30)) != 0u &&
        (leaf7[2] & (1u << 11)) != 0u) {
        return prism_cpu_simd_ops_avx512();
    }
#endif
#ifdef PRISM_HAL_HAS_AVX2_UNIT
    if ((xcr0 & 0x6u) == 0x6u && has_fma && (leaf7[1] & (1u << 5)) != 0u) {
        return prism_cpu_simd_ops_avx2();
    }
#else
    (void)has_fma;
#endif
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(PRISM_HAL_HAS_DOTPROD_UNIT)
#ifdef __APPLE__
    int dotprod = 0;
    size_t dotprod_len = sizeof(dotprod);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &dotprod, &dotprod_len, NULL, 0) == 0 && dotprod == 1) {
        return prism_cpu_simd_ops_dotprod();
    }
    int sha3 = 0;
    size_t sha3_len = sizeof(sha3);
    if (sysctlbyname("hw.optional.armv8_2_sha3", &sha3, &sha3_len, NULL, 0) == 0 && sha3 == 1) {
        return prism_cpu_simd_ops_dotprod();
    }
#elif defined(__linux__)
    const unsigned long hwcap_asimddp = (1UL << 20);
    if ((getauxval(AT_HWCAP) & hwcap_asimddp) != 0UL) {
        return prism_cpu_simd_ops_dotprod();
    }
#endif
#endif
    return prism_cpu_simd_ops_baseline();
}

#ifdef _WIN32
static INIT_ONCE g_prism_simd_ops_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK prism_cpu_simd_init_win(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_prism_simd_ops = prism_cpu_simd_detect_ops();
    return TRUE;
}
#else
static pthread_once_t g_prism_simd_ops_once = PTHREAD_ONCE_INIT;

static void prism_cpu_simd_init_posix(void) {
    g_prism_simd_ops = prism_cpu_simd_detect_ops();
}
#endif

static const PrismCpuSimdOps* prism_cpu_simd_resolve_ops(void) {
#ifdef _WIN32
    (void)InitOnceExecuteOnce(&g_prism_simd_ops_once, prism_cpu_simd_init_win, NULL, NULL);
#else
    (void)pthread_once(&g_prism_simd_ops_once, prism_cpu_simd_init_posix);
#endif
    return g_prism_simd_ops ? g_prism_simd_ops : prism_cpu_simd_ops_baseline();
}

static void cpu_zero_memory(void* ptr, size_t len) {
    if (!ptr || len == 0) {
        return;
    }
    volatile unsigned char* p = (volatile unsigned char*)ptr;
    for (size_t i = 0; i < len; ++i) {
        p[i] = 0;
    }
}

static double measure_host_bandwidth_gbps(double fallback) {
    const size_t bytes = 16u * 1024u * 1024u;
    void* src = malloc(bytes);
    void* dst = malloc(bytes);
    if (!src || !dst) {
        free(src);
        free(dst);
        return fallback;
    }
    memset(src, 0x5A, bytes);
    memset(dst, 0x00, bytes);
#ifdef _WIN32
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    for (int i = 0; i < 4; ++i) {
        memcpy(dst, src, bytes);
    }
    QueryPerformanceCounter(&t1);
    free(src);
    free(dst);
    double secs = (freq.QuadPart > 0) ? ((double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart) : 0.0;
#else
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < 4; ++i) {
        memcpy(dst, src, bytes);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(src);
    free(dst);
    double secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
#endif
    if (secs <= 1e-6) {
        return fallback;
    }
    /* Read + write = 2 * bytes per memcpy */
    double gbps = ((double)bytes * 2.0 * 4.0) / (secs * 1e9);
    if (gbps < 5.0 || gbps > 2000.0) {
        return fallback;
    }
    return gbps;
}

static uint64_t cpu_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static void cpu_hash_feed(uint64_t* h0, uint64_t* h1, const void* data, size_t len) {
    const uint64_t p0 = 0x00000100000001B3ull;
    const uint64_t p1 = 0x9E3779B185EBCA87ull;
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        *h0 = (*h0 ^ (uint64_t)bytes[i]) * p0;
        uint64_t x = *h1 ^ (uint64_t)bytes[i];
        *h1 = ((x << 7) | (x >> 57)) * p1;
    }
    *h0 = (*h0 ^ 0xFFull) * p0;
    *h1 = (*h1 ^ 0xA5ull) * p1;
}

static void cpu_derive_device_uuid(
    const char* arch_tag,
    const char* device_name,
    uint64_t total_mem,
    uint8_t out_uuid[16]
) {
    static const char kDomainTag[] = "prism-infer-cpu-v1";
    uint64_t h0 = 0xCBF29CE484222325ull;
    uint64_t h1 = 0xAF63BD4C8601B7DFull;
    cpu_hash_feed(&h0, &h1, kDomainTag, sizeof(kDomainTag) - 1u);
    cpu_hash_feed(&h0, &h1, arch_tag, strlen(arch_tag));
    cpu_hash_feed(&h0, &h1, device_name, strlen(device_name));
    cpu_hash_feed(&h0, &h1, &total_mem, sizeof(total_mem));
    uint64_t w0 = cpu_splitmix64(h0);
    uint64_t w1 = cpu_splitmix64(h1);
    for (int i = 0; i < 8; ++i) {
        out_uuid[i] = (uint8_t)((w0 >> ((7 - i) * 8)) & 0xFFu);
        out_uuid[8 + i] = (uint8_t)((w1 >> ((7 - i) * 8)) & 0xFFu);
    }
    out_uuid[6] = (uint8_t)((out_uuid[6] & 0x0Fu) | 0x50u);
    out_uuid[8] = (uint8_t)((out_uuid[8] & 0x3Fu) | 0x80u);
}

static int cpu_probe_device(PrismHalDeviceInfo* out_info) {
    if (!out_info) {
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_HAL_ABI_VERSION;
    out_info->backend_kind = PRISM_HAL_BACKEND_CPU;
    out_info->weight_layout_ver = 2u;
    out_info->supports_w4_kernel = 1u;

#ifdef PRISM_HAL_USE_ACCELERATE
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) == 0) {
        out_info->total_memory_bytes = memsize;
        out_info->available_memory_bytes = (memsize * 3) / 4;
        out_info->safe_mem_budget_bytes = (memsize * 3) / 4;
    }
    char brand[128] = {0};
    size_t brand_len = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &brand_len, NULL, 0) == 0 && brand[0] != '\0') {
        snprintf(out_info->device_name, sizeof(out_info->device_name), "%s (CPU/Accelerate)", brand);
    } else {
        snprintf(out_info->device_name, sizeof(out_info->device_name), "Apple Silicon CPU (Accelerate)");
    }
    snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "apple_cpu_arm64");
    out_info->est_bandwidth_gbps = measure_host_bandwidth_gbps(180.0);
    out_info->is_unified_memory = 1;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out_info->total_memory_bytes = (uint64_t)ms.ullTotalPhys;
        out_info->available_memory_bytes = (uint64_t)ms.ullAvailPhys;
        out_info->safe_mem_budget_bytes = ((uint64_t)ms.ullTotalPhys * 3u) / 4u;
    }
    snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "cpu_x64_win");
    snprintf(out_info->device_name, sizeof(out_info->device_name), "Windows x64 C11 CPU");
    out_info->est_bandwidth_gbps = measure_host_bandwidth_gbps(50.0);
    out_info->is_unified_memory = 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        uint64_t total = (uint64_t)pages * (uint64_t)page_size;
        out_info->total_memory_bytes = total;
        out_info->available_memory_bytes = (total * 3) / 4;
        out_info->safe_mem_budget_bytes = (total * 3) / 4;
    }
    snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "cpu_generic");
    snprintf(out_info->device_name, sizeof(out_info->device_name), "Generic C11 CPU");
    out_info->est_bandwidth_gbps = measure_host_bandwidth_gbps(50.0);
    out_info->is_unified_memory = 0;
#endif
    out_info->memory_domain_kind = PRISM_HAL_MEMORY_DOMAIN_HOST_RAM;
    out_info->numa_node_id = 0u;
    cpu_derive_device_uuid(
        out_info->arch_tag,
        out_info->device_name,
        out_info->total_memory_bytes,
        out_info->device_uuid
    );
    return 0;
}

int prism_hal_cpu_gemm_f32_tiled(
    size_t m,
    size_t n,
    size_t k,
    const float* a,
    const float* b,
    float* c,
    int trans_b
) {
    return prism_hal_cpu_gemm_f32_tiled_impl(m, n, k, a, b, c, trans_b);
}

static int cpu_gemm_f32(
    size_t m,
    size_t n,
    size_t k,
    const float* a,
    const float* b,
    float* c,
    int trans_b
) {
    if (!a || !b || !c || m == 0 || n == 0 || k == 0) {
        return -1;
    }
#ifdef PRISM_HAL_USE_ACCELERATE
    if (m <= (size_t)INT_MAX && n <= (size_t)INT_MAX && k <= (size_t)INT_MAX) {
        if (__builtin_available(macOS 13.3, *)) {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans,
                (int)m,
                (int)n,
                (int)k,
                1.0f,
                a,
                (int)k,
                b,
                trans_b ? (int)k : (int)n,
                0.0f,
                c,
                (int)n
            );
            return 0;
        }
    }
#elif !defined(__APPLE__)
    if (prism_cpu_try_dlopen_cblas_sgemm(m, n, k, a, b, c, trans_b) == 0) {
        return 0;
    }
#endif
    return prism_hal_cpu_gemm_f32_tiled(m, n, k, a, b, c, trans_b);
}

static int cpu_gemv_w8a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const int8_t* w_q8,
    const float* scales,
    float* y
) {
    return prism_cpu_simd_resolve_ops()->gemv_w8a32(out_dim, in_dim, group_size, x, w_q8, scales, y);
}

static int cpu_rmsnorm_f32(
    size_t n,
    const float* x,
    const float* weight,
    float eps,
    float* out
) {
    if (!x || !weight || !out || n == 0) {
        return -1;
    }
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
    return 0;
}

static int cpu_layernorm_f32(
    size_t n,
    const float* x,
    const float* weight,
    const float* bias,
    float eps,
    float* out
) {
    if (!x || !weight || !out || n == 0) {
        return -1;
    }
    float mean = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mean += x[i];
    }
    mean /= (float)n;
    float var = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / sqrtf(var / (float)n + eps);
    for (size_t i = 0; i < n; ++i) {
        float val = (x[i] - mean) * inv_std * weight[i];
        out[i] = bias ? (val + bias[i]) : val;
    }
    return 0;
}

static int cpu_silu_mul_f32(size_t n, const float* gate, const float* up, float* out) {
    if (!gate || !up || !out || n == 0) {
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
    return 0;
}

static int cpu_gelu_f32(size_t n, const float* x, float* out) {
    if (!x || !out || n == 0) {
        return -1;
    }
    const float inv_sqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
    return 0;
}

static int cpu_softmax_f32(size_t n, const float* x, float* out) {
    if (!x || !out || n == 0) {
        return -1;
    }
    float max_v = x[0];
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > max_v) {
            max_v = x[i];
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float e = expf(x[i] - max_v);
        out[i] = e;
        sum += e;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < n; ++i) {
        out[i] *= inv;
    }
    return 0;
}

static int cpu_rope_f32(
    size_t num_heads,
    size_t head_dim,
    size_t pos,
    float theta,
    float* qk
) {
    if (!qk || num_heads == 0 || head_dim == 0 || (head_dim % 2) != 0) {
        return -1;
    }
    const size_t half = head_dim / 2;
    for (size_t h = 0; h < num_heads; ++h) {
        float* head = qk + h * head_dim;
        for (size_t i = 0; i < half; ++i) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            float angle = (float)pos * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float x0 = head[i];
            float x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
    return 0;
}

static int cpu_wht_block_f32(size_t n, size_t block_size, float* data) {
    if (!data || n == 0 || block_size == 0 || (block_size & (block_size - 1)) != 0) {
        return -1;
    }
    if ((n % block_size) != 0) {
        return -1;
    }
    const float inv_sqrt_b = 1.0f / sqrtf((float)block_size);
    for (size_t offset = 0; offset < n; offset += block_size) {
        float* blk = data + offset;
        for (size_t h = 1; h < block_size; h <<= 1) {
            for (size_t i = 0; i < block_size; i += (h << 1)) {
                for (size_t j = i; j < i + h; ++j) {
                    float u = blk[j];
                    float v = blk[j + h];
                    blk[j] = u + v;
                    blk[j + h] = u - v;
                }
            }
        }
        for (size_t i = 0; i < block_size; ++i) {
            blk[i] *= inv_sqrt_b;
        }
    }
    return 0;
}

static int cpu_gemv_w4a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const uint8_t* w_q4_packed,
    const float* scales,
    float* y
) {
    return prism_cpu_simd_resolve_ops()->gemv_w4a32(out_dim, in_dim, group_size, x, w_q4_packed, scales, y);
}

static int cpu_rope_cached_f32(
    size_t num_heads,
    size_t head_dim,
    const float* cos_row,
    const float* sin_row,
    const float* optional_norm_gamma,
    float norm_eps,
    int norm_unit_offset,
    float* qk
) {
    if (!qk || num_heads == 0 || head_dim == 0 || (head_dim % 2u) != 0) {
        return -1;
    }
    const size_t half = head_dim / 2u;
    for (size_t h = 0; h < num_heads; ++h) {
        float* head = qk + h * head_dim;
        if (optional_norm_gamma) {
            float ss = 0.0f;
            for (size_t i = 0; i < head_dim; ++i) {
                ss += head[i] * head[i];
            }
            float inv_rms = 1.0f / sqrtf(ss / (float)head_dim + norm_eps);
            for (size_t i = 0; i < head_dim; ++i) {
                float w = norm_unit_offset ? (1.0f + optional_norm_gamma[i]) : optional_norm_gamma[i];
                head[i] = head[i] * inv_rms * w;
            }
        }
        /* NULL cos_row / sin_row represents a NoPE (iRoPE) layer */
        if (cos_row && sin_row) {
            for (size_t i = 0; i < half; ++i) {
                float c = cos_row[i];
                float s = sin_row[i];
                float x0 = head[i];
                float x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }
    return 0;
}

static double monotonic_now_us(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (freq.QuadPart > 0) ? ((double)now.QuadPart * 1e6 / (double)freq.QuadPart) : 0.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

static int g_cpu_profile_cached = 0;
static int32_t g_cpu_m_cross = 16;
static double g_cpu_prefill_us = 45.0;

static int cpu_profile_gemm_crossover(int32_t* out_m_cross, double* out_prefill_us_per_tok) {
    if (!g_cpu_profile_cached) {
        const size_t n = 256u;
        const size_t k = 256u;
        const size_t max_m = 64u;
        float* a = (float*)malloc(max_m * k * sizeof(float));
        float* b = (float*)malloc(n * k * sizeof(float));
        float* c = (float*)malloc(max_m * n * sizeof(float));
        if (a && b && c) {
            for (size_t i = 0; i < max_m * k; ++i) a[i] = 0.01f * (float)(i & 15u);
            for (size_t i = 0; i < n * k; ++i) b[i] = 0.01f * (float)(i & 7u);
            /* Warmup */
            (void)cpu_gemm_f32(16u, n, k, a, b, c, 1);
            double t0_1 = monotonic_now_us();
            for (int r = 0; r < 4; ++r) (void)cpu_gemm_f32(1u, n, k, a, b, c, 1);
            double us_m1 = (monotonic_now_us() - t0_1) / 4.0;
            const size_t cands[4] = {8u, 16u, 32u, 64u};
            int32_t best_m = 16;
            double best_us_tok = 45.0;
            for (int ci = 0; ci < 4; ++ci) {
                size_t m_cand = cands[ci];
                double t0 = monotonic_now_us();
                (void)cpu_gemm_f32(m_cand, n, k, a, b, c, 1);
                double elapsed = monotonic_now_us() - t0;
                double per_tok = elapsed / (double)m_cand;
                if (ci == 2 && per_tok > 0.1) best_us_tok = per_tok;
                if (us_m1 > 0.0 && elapsed < us_m1 * (double)m_cand * 0.65 && best_m == 16) {
                    best_m = (int32_t)m_cand;
                }
            }
            if (best_us_tok < 0.5) best_us_tok = 0.5;
            g_cpu_m_cross = best_m;
            g_cpu_prefill_us = best_us_tok;
        }
        free(a);
        free(b);
        free(c);
        g_cpu_profile_cached = 1;
    }
    if (out_m_cross) {
        *out_m_cross = g_cpu_m_cross;
    }
    if (out_prefill_us_per_tok) {
        *out_prefill_us_per_tok = g_cpu_prefill_us;
    }
    return 0;
}

static int cpu_query_device_health(int32_t dev_id, HalDeviceHealth* out_health) {
    if (!out_health || dev_id != 0) {
        return -1;
    }
    memset(out_health, 0, sizeof(*out_health));
    out_health->healthy = 1u;

#ifdef __APPLE__
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) == 0) {
        out_health->vram_total_bytes = memsize;
    }
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm_stat, &count) == KERN_SUCCESS) {
        uint64_t used_pages = (uint64_t)vm_stat.active_count +
                              (uint64_t)vm_stat.wire_count +
                              (uint64_t)vm_stat.compressor_page_count;
        uint64_t used_bytes = used_pages * (uint64_t)page_size;
        if (out_health->vram_total_bytes > 0 && used_bytes > out_health->vram_total_bytes) {
            used_bytes = out_health->vram_total_bytes;
        }
        out_health->vram_used_bytes = used_bytes;
    }
    mach_port_deallocate(mach_task_self(), host);

    int notify_token = 0;
    if (notify_register_check(kOSThermalNotificationPressureLevelName, &notify_token) == NOTIFY_STATUS_OK) {
        uint64_t level = 0;
        if (notify_get_state(notify_token, &level) == NOTIFY_STATUS_OK) {
            out_health->throttled = (level >= (uint64_t)kOSThermalPressureLevelHeavy) ? 1u : 0u;
        }
        notify_cancel(notify_token);
    }
    out_health->temp_celsius = 0.0f;
#elif defined(__linux__)
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    int have_total = 0;
    int have_avail = 0;
    FILE* meminfo = fopen("/proc/meminfo", "r");
    if (meminfo) {
        char line[256];
        while (fgets(line, sizeof(line), meminfo) != NULL) {
            unsigned long long val = 0;
            if (!have_total && sscanf(line, "MemTotal: %llu kB", &val) == 1) {
                mem_total_kb = (uint64_t)val;
                have_total = 1;
            } else if (!have_avail && sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
                mem_avail_kb = (uint64_t)val;
                have_avail = 1;
            }
            if (have_total && have_avail) {
                break;
            }
        }
        fclose(meminfo);
    }
    if (have_total) {
        out_health->vram_total_bytes = mem_total_kb * 1024ull;
        if (have_avail && mem_avail_kb <= mem_total_kb) {
            out_health->vram_used_bytes = (mem_total_kb - mem_avail_kb) * 1024ull;
        }
    } else {
        long pages = sysconf(_SC_PHYS_PAGES);
        long page_size = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page_size > 0) {
            uint64_t total = (uint64_t)pages * (uint64_t)page_size;
            out_health->vram_total_bytes = total;
            long avail_pages = sysconf(_SC_AVPHYS_PAGES);
            if (avail_pages >= 0 && avail_pages <= pages) {
                out_health->vram_used_bytes = (uint64_t)(pages - avail_pages) * (uint64_t)page_size;
            }
        }
    }
    FILE* thermal_file = fopen("/sys/class/thermal/thermal_zone0/temp", "r");
    if (thermal_file) {
        long millideg = 0;
        if (fscanf(thermal_file, "%ld", &millideg) == 1 && millideg > -100000 && millideg < 250000) {
            out_health->temp_celsius = (float)millideg / 1000.0f;
        }
        fclose(thermal_file);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out_health->vram_total_bytes = (uint64_t)ms.ullTotalPhys;
        out_health->vram_used_bytes = (ms.ullTotalPhys >= ms.ullAvailPhys)
            ? (uint64_t)(ms.ullTotalPhys - ms.ullAvailPhys)
            : 0ull;
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        uint64_t total = (uint64_t)pages * (uint64_t)page_size;
        out_health->vram_total_bytes = total;
        long avail_pages = sysconf(_SC_AVPHYS_PAGES);
        if (avail_pages >= 0 && avail_pages <= pages) {
            out_health->vram_used_bytes = (uint64_t)(pages - avail_pages) * (uint64_t)page_size;
        }
    }
#endif

    return 0;
}

static int cpu_verify_tree_mask_support(HalVerifyMaskMode mode) {
    switch (mode) {
        case HAL_VERIFY_MASK_NONE:
        case HAL_VERIFY_MASK_CAUSAL:
            return 1;
        case HAL_VERIFY_MASK_TREE:
        default:
            return 0;
    }
}

static int cpu_exec_plan_compile(const PrismExecPlanDesc* desc, uint64_t* out_plan_handle) {
    return prism_exec_plan_compile_with_vtable(prism_hal_cpu_vtable(), desc, out_plan_handle);
}

static const PrismHalVTable g_cpu_vtable = {
    .abi_version = PRISM_HAL_ABI_VERSION,
    .backend_kind = PRISM_HAL_BACKEND_CPU,
    .probe_device = cpu_probe_device,
    .gemm_f32 = cpu_gemm_f32,
    .gemv_w8a32 = cpu_gemv_w8a32,
    .rmsnorm_f32 = cpu_rmsnorm_f32,
    .layernorm_f32 = cpu_layernorm_f32,
    .silu_mul_f32 = cpu_silu_mul_f32,
    .gelu_f32 = cpu_gelu_f32,
    .softmax_f32 = cpu_softmax_f32,
    .rope_f32 = cpu_rope_f32,
    .wht_block_f32 = cpu_wht_block_f32,
    .zero_memory = cpu_zero_memory,
    .register_buffer = NULL,
    .unregister_buffer = NULL,
    .gemv_f32_resident = NULL,
    .gemv_w8a32_resident = NULL,
    .swiglu_w8a32_fused = NULL,
    .gemv_w4a32 = cpu_gemv_w4a32,
    .gemv_w4a32_resident = NULL,
    .rope_cached_f32 = cpu_rope_cached_f32,
    .profile_gemm_crossover = cpu_profile_gemm_crossover,
    .query_device_health = cpu_query_device_health,
    .verify_tree_mask_support = cpu_verify_tree_mask_support,
    .comm_generate_uid = prism_hal_comm_generate_uid,
    .comm_init_rank = prism_hal_comm_init_rank,
    .comm_destroy = prism_hal_comm_destroy,
    .all_reduce_sum_f32 = prism_hal_comm_all_reduce_sum_f32,
    .all_gather_f32 = prism_hal_comm_all_gather_f32,
    .exec_plan_compile = cpu_exec_plan_compile,
    .exec_plan_run = prism_exec_plan_run_common,
    .exec_plan_destroy = prism_exec_plan_destroy_common,
};

const PrismHalVTable* prism_hal_cpu_vtable(void) {
    return &g_cpu_vtable;
}

int prism_hal_query_device_health(
    const PrismHalVTable* vtable,
    int32_t dev_id,
    HalDeviceHealth* out_health
) {
    const PrismHalVTable* target = vtable ? vtable : &g_cpu_vtable;
    if (!target->query_device_health) {
        return -1;
    }
    return target->query_device_health(dev_id, out_health);
}

int prism_hal_verify_tree_mask_support(
    const PrismHalVTable* vtable,
    HalVerifyMaskMode mode
) {
    const PrismHalVTable* target = vtable ? vtable : &g_cpu_vtable;
    if (target->verify_tree_mask_support) {
        return target->verify_tree_mask_support(mode);
    }
    return (mode == HAL_VERIFY_MASK_NONE || mode == HAL_VERIFY_MASK_CAUSAL) ? 1 : 0;
}

int prism_hal_cpu_gemv_ggml_simd(
    uint32_t ggml_type,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    return prism_cpu_simd_resolve_ops()->gemv_ggml(ggml_type, out_dim, in_dim, x, raw_w, y);
}

int prism_hal_cpu_gemv_ggml_abi_simd(
    uint32_t abi_kind,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    const uint8_t* raw_w,
    float* y
) {
    return prism_cpu_simd_resolve_ops()->gemv_ggml_abi(abi_kind, out_dim, in_dim, x, raw_w, y);
}

const PrismGgmlIqTableBlob* prism_hal_cpu_iq_table_blob(void) {
    return prism_ggml_iq_table_blob();
}

const char* prism_hal_cpu_simd_arch(void) {
    return prism_cpu_simd_resolve_ops()->arch_tag;
}

int prism_hal_cpu_dot_i8_simd(
    size_t n,
    const int8_t* a,
    const int8_t* b,
    int32_t* out_dot
) {
    if (!a || !b || !out_dot || n == 0u) {
        return -1;
    }
    *out_dot = prism_cpu_simd_resolve_ops()->dot_i8_i8(a, b, n);
    return 0;
}

/* ==================== Per-NUMA First-Touch Allocation & Affinity ==================== */

#define PRISM_NUMA_ALIGN_BYTES 16384u
#define PRISM_NUMA_PAGE_TOUCH_STRIDE 4096u
#define PRISM_NUMA_MAX_WORKERS 4u

static size_t cpu_numa_aligned_size(size_t bytes, size_t* out_align) {
    size_t align = PRISM_NUMA_ALIGN_BYTES;
#ifndef _WIN32
    long sys_pg = sysconf(_SC_PAGESIZE);
    if (sys_pg > 0 && (size_t)sys_pg > align) {
        align = (size_t)sys_pg;
    }
#endif
    if (out_align) {
        *out_align = align;
    }
    if (bytes == 0u || bytes > (SIZE_MAX - align)) {
        return 0u;
    }
    return ((bytes + align - 1u) / align) * align;
}

static void cpu_first_touch_slice(uint8_t* base, size_t start_off, size_t end_off) {
    if (!base || end_off <= start_off) {
        return;
    }
    volatile uint8_t* vp = (volatile uint8_t*)base;
    for (size_t off = start_off; off < end_off; off += PRISM_NUMA_PAGE_TOUCH_STRIDE) {
        vp[off] = 0u;
    }
    vp[end_off - 1u] = 0u;
}

#if defined(__linux__)
static int cpu_linux_parse_cpulist(uint32_t numa_node, cpu_set_t* out_set) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpulist", numa_node);
    FILE* f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    char buf[1024];
    if (!fgets(buf, sizeof(buf), f)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    CPU_ZERO(out_set);
    int any = 0;
    const char* p = buf;
    while (*p != '\0' && *p != '\n') {
        char* end_ptr = NULL;
        unsigned long lo = strtoul(p, &end_ptr, 10);
        if (end_ptr == p) {
            break;
        }
        unsigned long hi = lo;
        if (*end_ptr == '-') {
            char* hi_end = NULL;
            hi = strtoul(end_ptr + 1, &hi_end, 10);
            if (hi_end == end_ptr + 1) {
                break;
            }
            end_ptr = hi_end;
        }
        if (hi < lo) {
            hi = lo;
        }
        for (unsigned long cpu = lo; cpu <= hi && cpu < (unsigned long)CPU_SETSIZE; ++cpu) {
            CPU_SET((int)cpu, out_set);
            any = 1;
        }
        p = (*end_ptr == ',') ? (end_ptr + 1) : end_ptr;
    }
    return any ? 0 : -1;
}
#endif

int prism_hal_cpu_bind_thread_numa(uint32_t numa_node, uint32_t worker_idx) {
#ifdef __APPLE__
    (void)numa_node;
    (void)worker_idx;
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    return 0;
#elif defined(_WIN32)
    (void)worker_idx;
    GROUP_AFFINITY ga;
    memset(&ga, 0, sizeof(ga));
    if (!GetNumaNodeProcessorMaskEx((USHORT)numa_node, &ga) || ga.Mask == 0) {
        return -1;
    }
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, NULL) ? 0 : -1;
#elif defined(__linux__)
    (void)worker_idx;
    cpu_set_t set;
    if (cpu_linux_parse_cpulist(numa_node, &set) != 0) {
        return -1;
    }
    return sched_setaffinity(0, sizeof(set), &set);
#else
    (void)numa_node;
    (void)worker_idx;
    return -1;
#endif
}

typedef struct CpuFirstTouchWorkerArg {
    uint8_t* base;
    size_t start_off;
    size_t end_off;
    uint32_t numa_node;
    uint32_t worker_idx;
} CpuFirstTouchWorkerArg;

#ifdef _WIN32
static DWORD WINAPI cpu_first_touch_win_worker(LPVOID raw_arg) {
    CpuFirstTouchWorkerArg* arg = (CpuFirstTouchWorkerArg*)raw_arg;
    (void)prism_hal_cpu_bind_thread_numa(arg->numa_node, arg->worker_idx);
    cpu_first_touch_slice(arg->base, arg->start_off, arg->end_off);
    return 0;
}
#else
static void* cpu_first_touch_pthread_worker(void* raw_arg) {
    CpuFirstTouchWorkerArg* arg = (CpuFirstTouchWorkerArg*)raw_arg;
    (void)prism_hal_cpu_bind_thread_numa(arg->numa_node, arg->worker_idx);
    cpu_first_touch_slice(arg->base, arg->start_off, arg->end_off);
    return NULL;
}
#endif

static void cpu_run_parallel_first_touch(uint8_t* base, size_t alloc_bytes, uint32_t numa_node) {
    /* Spawn pinned worker(s) when multi-page/off-node so the caller thread's affinity is preserved. */
    const size_t multi_thread_threshold = 4u * 1024u * 1024u;
    uint32_t n_workers = (alloc_bytes >= multi_thread_threshold) ? PRISM_NUMA_MAX_WORKERS : 1u;
#ifdef __APPLE__
    if (alloc_bytes < multi_thread_threshold) {
        cpu_first_touch_slice(base, 0u, alloc_bytes);
        return;
    }
#else
    if (alloc_bytes < 64u * 1024u && numa_node == 0u) {
        cpu_first_touch_slice(base, 0u, alloc_bytes);
        return;
    }
#endif
    CpuFirstTouchWorkerArg args[PRISM_NUMA_MAX_WORKERS];
    size_t chunk = (alloc_bytes / n_workers) & ~(size_t)(PRISM_NUMA_PAGE_TOUCH_STRIDE - 1u);
    if (chunk == 0u) {
        n_workers = 1u;
        chunk = alloc_bytes;
    }
#ifdef _WIN32
    HANDLE threads[PRISM_NUMA_MAX_WORKERS];
    uint32_t started = 0u;
    for (uint32_t w = 0u; w < n_workers; ++w) {
        args[w].base = base;
        args[w].start_off = (size_t)w * chunk;
        args[w].end_off = (w + 1u == n_workers) ? alloc_bytes : ((size_t)(w + 1u) * chunk);
        args[w].numa_node = numa_node;
        args[w].worker_idx = w;
        threads[w] = CreateThread(NULL, 0, cpu_first_touch_win_worker, &args[w], 0, NULL);
        if (threads[w] != NULL) {
            started++;
        } else {
            cpu_first_touch_slice(args[w].base, args[w].start_off, args[w].end_off);
        }
    }
    for (uint32_t w = 0u; w < n_workers; ++w) {
        if (threads[w] != NULL) {
            WaitForSingleObject(threads[w], INFINITE);
            CloseHandle(threads[w]);
        }
    }
    (void)started;
#else
    pthread_t threads[PRISM_NUMA_MAX_WORKERS];
    int created[PRISM_NUMA_MAX_WORKERS];
    for (uint32_t w = 0u; w < n_workers; ++w) {
        args[w].base = base;
        args[w].start_off = (size_t)w * chunk;
        args[w].end_off = (w + 1u == n_workers) ? alloc_bytes : ((size_t)(w + 1u) * chunk);
        args[w].numa_node = numa_node;
        args[w].worker_idx = w;
        if (pthread_create(&threads[w], NULL, cpu_first_touch_pthread_worker, &args[w]) == 0) {
            created[w] = 1;
        } else {
            created[w] = 0;
            cpu_first_touch_slice(args[w].base, args[w].start_off, args[w].end_off);
        }
    }
    for (uint32_t w = 0u; w < n_workers; ++w) {
        if (created[w]) {
            (void)pthread_join(threads[w], NULL);
        }
    }
#endif
}

void* prism_hal_cpu_alloc_numa_first_touch(size_t bytes, uint32_t numa_node) {
    size_t align = PRISM_NUMA_ALIGN_BYTES;
    size_t alloc_bytes = cpu_numa_aligned_size(bytes, &align);
    if (alloc_bytes == 0u) {
        return NULL;
    }

#ifdef _WIN32
    (void)align;
    void* ptr = VirtualAllocExNuma(
        GetCurrentProcess(), NULL, alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, (DWORD)numa_node);
    if (!ptr) {
        ptr = VirtualAlloc(NULL, alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    if (!ptr) {
        return NULL;
    }
    cpu_run_parallel_first_touch((uint8_t*)ptr, alloc_bytes, numa_node);
    return ptr;
#else
#ifdef MAP_ANON
    const int map_flags = MAP_PRIVATE | MAP_ANON;
#else
    const int map_flags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
    long sys_pg = sysconf(_SC_PAGESIZE);
    size_t os_page = (sys_pg > 0) ? (size_t)sys_pg : 4096u;
    void* ptr = NULL;
    if (os_page >= align) {
        ptr = mmap(NULL, alloc_bytes, PROT_READ | PROT_WRITE, map_flags, -1, 0);
        if (ptr == MAP_FAILED) {
            return NULL;
        }
    } else {
        size_t over_bytes = alloc_bytes + align;
        void* raw = mmap(NULL, over_bytes, PROT_READ | PROT_WRITE, map_flags, -1, 0);
        if (raw == MAP_FAILED) {
            return NULL;
        }
        uintptr_t raw_addr = (uintptr_t)raw;
        uintptr_t aligned_addr = (raw_addr + (uintptr_t)(align - 1u)) & ~(uintptr_t)(align - 1u);
        size_t lead = (size_t)(aligned_addr - raw_addr);
        size_t trail = align - lead;
        if (lead > 0u) {
            (void)munmap(raw, lead);
        }
        if (trail > 0u) {
            (void)munmap((void*)(aligned_addr + alloc_bytes), trail);
        }
        ptr = (void*)aligned_addr;
    }

#if defined(__linux__)
#ifdef MADV_HUGEPAGE
    (void)madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
#endif
#ifdef SYS_mbind
    {
        /* MPOL_PREFERRED = 1 in Linux ABI; bind physical node preference before first-touch fault. */
        const unsigned long mpol_preferred = 1ul;
        const unsigned int maxnode = (unsigned int)(sizeof(unsigned long) * 8u);
        unsigned long nodemask = (numa_node < maxnode) ? (1ul << numa_node) : 1ul;
        (void)syscall(SYS_mbind, ptr, alloc_bytes, mpol_preferred, &nodemask, (unsigned long)maxnode, 0ul);
    }
#endif
#else
    (void)numa_node;
#endif
    cpu_run_parallel_first_touch((uint8_t*)ptr, alloc_bytes, numa_node);
    return ptr;
#endif
}

void prism_hal_cpu_free_numa(void* ptr, size_t bytes) {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    (void)bytes;
    (void)VirtualFree(ptr, 0, MEM_RELEASE);
#else
    size_t align = PRISM_NUMA_ALIGN_BYTES;
    size_t alloc_bytes = cpu_numa_aligned_size(bytes, &align);
    if (alloc_bytes == 0u) {
        return;
    }
    (void)munmap(ptr, alloc_bytes);
#endif
}
