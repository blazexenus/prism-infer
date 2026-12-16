#ifndef PRISM_HAL_CPU_GEMM_H
#define PRISM_HAL_CPU_GEMM_H

/*
 * Cache-blocked L1/L2 tiled 4x8 SIMD SGEMM microkernel + optional runtime
 * dynamic BLAS probe (Linux dlopen / Windows LoadLibrary). Zero static BLAS linkage.
 */

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if !defined(__APPLE__)
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_GEMM_MR 4u
#define PRISM_GEMM_NR 8u
#define PRISM_GEMM_MC 64u
#define PRISM_GEMM_NC 128u
#define PRISM_GEMM_KC 128u

int prism_hal_cpu_gemm_f32_tiled(
    size_t m,
    size_t n,
    size_t k,
    const float* a,
    const float* b,
    float* c,
    int trans_b
);

#if !defined(__APPLE__)
typedef void (*PrismCblasSgemmFn)(
    int order,
    int trans_a,
    int trans_b,
    int m,
    int n,
    int k,
    float alpha,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float beta,
    float* c,
    int ldc
);

static PrismCblasSgemmFn g_prism_cblas_sgemm = NULL;

#ifdef _WIN32
static INIT_ONCE g_prism_blas_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK prism_blas_probe_win(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    static const char* const kLibs[] = {
        "libopenblas.dll", "openblas.dll", "mkl_rt.2.dll", "mkl_rt.dll"
    };
    for (size_t i = 0; i < sizeof(kLibs) / sizeof(kLibs[0]); ++i) {
        HMODULE mod = LoadLibraryA(kLibs[i]);
        if (!mod) {
            continue;
        }
        FARPROC sym = GetProcAddress(mod, "cblas_sgemm");
        if (sym) {
            g_prism_cblas_sgemm = (PrismCblasSgemmFn)(void*)sym;
            return TRUE;
        }
        FreeLibrary(mod);
    }
    return TRUE;
}
#else
static pthread_once_t g_prism_blas_once = PTHREAD_ONCE_INIT;

static void prism_blas_probe_posix(void) {
    static const char* const kLibs[] = {
        "libopenblas.so.0", "libopenblas.so", "libmkl_rt.so.2", "libmkl_rt.so"
    };
    for (size_t i = 0; i < sizeof(kLibs) / sizeof(kLibs[0]); ++i) {
        void* handle = dlopen(kLibs[i], RTLD_LAZY | RTLD_LOCAL);
        if (!handle) {
            continue;
        }
        void* sym = dlsym(handle, "cblas_sgemm");
        if (sym) {
            union {
                void* obj;
                PrismCblasSgemmFn fn;
            } cast;
            cast.obj = sym;
            g_prism_cblas_sgemm = cast.fn;
            return;
        }
        (void)dlclose(handle);
    }
}
#endif

static inline int prism_cpu_try_dlopen_cblas_sgemm(
    size_t m,
    size_t n,
    size_t k,
    const float* a,
    const float* b,
    float* c,
    int trans_b
) {
    if (m > (size_t)INT_MAX || n > (size_t)INT_MAX || k > (size_t)INT_MAX) {
        return -1;
    }
#ifdef _WIN32
    (void)InitOnceExecuteOnce(&g_prism_blas_once, prism_blas_probe_win, NULL, NULL);
#else
    (void)pthread_once(&g_prism_blas_once, prism_blas_probe_posix);
#endif
    if (!g_prism_cblas_sgemm) {
        return -1;
    }
    /* CblasRowMajor=101, CblasNoTrans=111, CblasTrans=112 */
    g_prism_cblas_sgemm(
        101,
        111,
        trans_b ? 112 : 111,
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
#endif /* !defined(__APPLE__) */

static inline void prism_gemm_pack_a(
    size_t mc,
    size_t kc,
    const float* a,
    size_t lda,
    float* packed_a
) {
    for (size_t ir = 0; ir < mc; ir += PRISM_GEMM_MR) {
        size_t mr = (mc - ir < PRISM_GEMM_MR) ? (mc - ir) : PRISM_GEMM_MR;
        float* dst = packed_a + (ir / PRISM_GEMM_MR) * (PRISM_GEMM_MR * kc);
        if (mr == PRISM_GEMM_MR) {
            const float* r0 = a + ir * lda;
            const float* r1 = r0 + lda;
            const float* r2 = r1 + lda;
            const float* r3 = r2 + lda;
            for (size_t p = 0; p < kc; ++p) {
                dst[0] = r0[p];
                dst[1] = r1[p];
                dst[2] = r2[p];
                dst[3] = r3[p];
                dst += PRISM_GEMM_MR;
            }
        } else {
            for (size_t p = 0; p < kc; ++p) {
                for (size_t i = 0; i < PRISM_GEMM_MR; ++i) {
                    dst[i] = (i < mr) ? a[(ir + i) * lda + p] : 0.0f;
                }
                dst += PRISM_GEMM_MR;
            }
        }
    }
}

static inline void prism_gemm_pack_b(
    size_t kc,
    size_t nc,
    const float* b,
    size_t ldb,
    int trans_b,
    float* packed_b
) {
    for (size_t jr = 0; jr < nc; jr += PRISM_GEMM_NR) {
        size_t nr = (nc - jr < PRISM_GEMM_NR) ? (nc - jr) : PRISM_GEMM_NR;
        float* dst = packed_b + (jr / PRISM_GEMM_NR) * (PRISM_GEMM_NR * kc);
        if (!trans_b && nr == PRISM_GEMM_NR) {
            for (size_t p = 0; p < kc; ++p) {
                memcpy(dst, b + p * ldb + jr, PRISM_GEMM_NR * sizeof(float));
                dst += PRISM_GEMM_NR;
            }
        } else if (!trans_b) {
            for (size_t p = 0; p < kc; ++p) {
                const float* src = b + p * ldb + jr;
                for (size_t j = 0; j < PRISM_GEMM_NR; ++j) {
                    dst[j] = (j < nr) ? src[j] : 0.0f;
                }
                dst += PRISM_GEMM_NR;
            }
        } else if (nr == PRISM_GEMM_NR) {
            const float* b0 = b + jr * ldb;
            const float* b1 = b0 + ldb;
            const float* b2 = b1 + ldb;
            const float* b3 = b2 + ldb;
            const float* b4 = b3 + ldb;
            const float* b5 = b4 + ldb;
            const float* b6 = b5 + ldb;
            const float* b7 = b6 + ldb;
            for (size_t p = 0; p < kc; ++p) {
                dst[0] = b0[p];
                dst[1] = b1[p];
                dst[2] = b2[p];
                dst[3] = b3[p];
                dst[4] = b4[p];
                dst[5] = b5[p];
                dst[6] = b6[p];
                dst[7] = b7[p];
                dst += PRISM_GEMM_NR;
            }
        } else {
            for (size_t p = 0; p < kc; ++p) {
                for (size_t j = 0; j < PRISM_GEMM_NR; ++j) {
                    dst[j] = (j < nr) ? b[(jr + j) * ldb + p] : 0.0f;
                }
                dst += PRISM_GEMM_NR;
            }
        }
    }
}

static inline void prism_gemm_store_partial(
    const float tmp[32],
    float* c,
    size_t ldc,
    size_t mr,
    size_t nr,
    int first_k
) {
    for (size_t i = 0; i < mr; ++i) {
        float* c_row = c + i * ldc;
        const float* t_row = tmp + i * PRISM_GEMM_NR;
        if (first_k) {
            for (size_t j = 0; j < nr; ++j) {
                c_row[j] = t_row[j];
            }
        } else {
            for (size_t j = 0; j < nr; ++j) {
                c_row[j] += t_row[j];
            }
        }
    }
}

#if defined(__AVX2__)
static inline __m256 prism_gemm_avx2_fmadd(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#if defined(__aarch64__)
#define PRISM_GEMM_NEON_FMA_LANE(acc, b, av, lane) vfmaq_laneq_f32((acc), (b), (av), (lane))
#else
#define PRISM_GEMM_NEON_FMA_LANE(acc, b, av, lane) \
    vmlaq_n_f32((acc), (b), vgetq_lane_f32((av), (lane)))
#endif
#endif

static inline void prism_gemm_microkernel_4x8(
    size_t kc,
    const float* ap,
    const float* bp,
    float* c,
    size_t ldc,
    size_t mr,
    size_t nr,
    int first_k
) {
#if defined(__AVX2__)
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    for (size_t p = 0; p < kc; ++p) {
        __m256 bv = _mm256_loadu_ps(bp + p * PRISM_GEMM_NR);
        const float* a_p = ap + p * PRISM_GEMM_MR;
        c0 = prism_gemm_avx2_fmadd(_mm256_broadcast_ss(a_p + 0), bv, c0);
        c1 = prism_gemm_avx2_fmadd(_mm256_broadcast_ss(a_p + 1), bv, c1);
        c2 = prism_gemm_avx2_fmadd(_mm256_broadcast_ss(a_p + 2), bv, c2);
        c3 = prism_gemm_avx2_fmadd(_mm256_broadcast_ss(a_p + 3), bv, c3);
    }
    if (mr == PRISM_GEMM_MR && nr == PRISM_GEMM_NR) {
        if (!first_k) {
            c0 = _mm256_add_ps(c0, _mm256_loadu_ps(c + 0u * ldc));
            c1 = _mm256_add_ps(c1, _mm256_loadu_ps(c + 1u * ldc));
            c2 = _mm256_add_ps(c2, _mm256_loadu_ps(c + 2u * ldc));
            c3 = _mm256_add_ps(c3, _mm256_loadu_ps(c + 3u * ldc));
        }
        _mm256_storeu_ps(c + 0u * ldc, c0);
        _mm256_storeu_ps(c + 1u * ldc, c1);
        _mm256_storeu_ps(c + 2u * ldc, c2);
        _mm256_storeu_ps(c + 3u * ldc, c3);
    } else {
        float tmp[32];
        _mm256_storeu_ps(tmp + 0, c0);
        _mm256_storeu_ps(tmp + 8, c1);
        _mm256_storeu_ps(tmp + 16, c2);
        _mm256_storeu_ps(tmp + 24, c3);
        prism_gemm_store_partial(tmp, c, ldc, mr, nr, first_k);
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
    for (size_t p = 0; p < kc; ++p) {
        const float* b_p = bp + p * PRISM_GEMM_NR;
        float32x4_t b0 = vld1q_f32(b_p);
        float32x4_t b1 = vld1q_f32(b_p + 4u);
        float32x4_t av = vld1q_f32(ap + p * PRISM_GEMM_MR);
        c00 = PRISM_GEMM_NEON_FMA_LANE(c00, b0, av, 0);
        c01 = PRISM_GEMM_NEON_FMA_LANE(c01, b1, av, 0);
        c10 = PRISM_GEMM_NEON_FMA_LANE(c10, b0, av, 1);
        c11 = PRISM_GEMM_NEON_FMA_LANE(c11, b1, av, 1);
        c20 = PRISM_GEMM_NEON_FMA_LANE(c20, b0, av, 2);
        c21 = PRISM_GEMM_NEON_FMA_LANE(c21, b1, av, 2);
        c30 = PRISM_GEMM_NEON_FMA_LANE(c30, b0, av, 3);
        c31 = PRISM_GEMM_NEON_FMA_LANE(c31, b1, av, 3);
    }
    if (mr == PRISM_GEMM_MR && nr == PRISM_GEMM_NR) {
        if (!first_k) {
            c00 = vaddq_f32(c00, vld1q_f32(c + 0u * ldc));
            c01 = vaddq_f32(c01, vld1q_f32(c + 0u * ldc + 4u));
            c10 = vaddq_f32(c10, vld1q_f32(c + 1u * ldc));
            c11 = vaddq_f32(c11, vld1q_f32(c + 1u * ldc + 4u));
            c20 = vaddq_f32(c20, vld1q_f32(c + 2u * ldc));
            c21 = vaddq_f32(c21, vld1q_f32(c + 2u * ldc + 4u));
            c30 = vaddq_f32(c30, vld1q_f32(c + 3u * ldc));
            c31 = vaddq_f32(c31, vld1q_f32(c + 3u * ldc + 4u));
        }
        vst1q_f32(c + 0u * ldc, c00);
        vst1q_f32(c + 0u * ldc + 4u, c01);
        vst1q_f32(c + 1u * ldc, c10);
        vst1q_f32(c + 1u * ldc + 4u, c11);
        vst1q_f32(c + 2u * ldc, c20);
        vst1q_f32(c + 2u * ldc + 4u, c21);
        vst1q_f32(c + 3u * ldc, c30);
        vst1q_f32(c + 3u * ldc + 4u, c31);
    } else {
        float tmp[32];
        vst1q_f32(tmp + 0, c00);
        vst1q_f32(tmp + 4, c01);
        vst1q_f32(tmp + 8, c10);
        vst1q_f32(tmp + 12, c11);
        vst1q_f32(tmp + 16, c20);
        vst1q_f32(tmp + 20, c21);
        vst1q_f32(tmp + 24, c30);
        vst1q_f32(tmp + 28, c31);
        prism_gemm_store_partial(tmp, c, ldc, mr, nr, first_k);
    }
#else
    float tmp[32];
    memset(tmp, 0, sizeof(tmp));
    for (size_t p = 0; p < kc; ++p) {
        const float* a_p = ap + p * PRISM_GEMM_MR;
        const float* b_p = bp + p * PRISM_GEMM_NR;
        for (size_t i = 0; i < PRISM_GEMM_MR; ++i) {
            float ai = a_p[i];
            float* t_row = tmp + i * PRISM_GEMM_NR;
            for (size_t j = 0; j < PRISM_GEMM_NR; ++j) {
                t_row[j] += ai * b_p[j];
            }
        }
    }
    prism_gemm_store_partial(tmp, c, ldc, mr, nr, first_k);
#endif
}

static inline void prism_gemm_macro_4x8(
    size_t mc,
    size_t nc,
    size_t kc,
    const float* packed_a,
    const float* packed_b,
    float* c,
    size_t ldc,
    int first_k
) {
    for (size_t jr = 0; jr < nc; jr += PRISM_GEMM_NR) {
        size_t nr = (nc - jr < PRISM_GEMM_NR) ? (nc - jr) : PRISM_GEMM_NR;
        const float* bp = packed_b + (jr / PRISM_GEMM_NR) * (PRISM_GEMM_NR * kc);
        for (size_t ir = 0; ir < mc; ir += PRISM_GEMM_MR) {
            size_t mr = (mc - ir < PRISM_GEMM_MR) ? (mc - ir) : PRISM_GEMM_MR;
            const float* ap = packed_a + (ir / PRISM_GEMM_MR) * (PRISM_GEMM_MR * kc);
            prism_gemm_microkernel_4x8(kc, ap, bp, c + ir * ldc + jr, ldc, mr, nr, first_k);
        }
    }
}

static inline int prism_hal_cpu_gemm_f32_tiled_impl(
    size_t m,
    size_t n,
    size_t k,
    const float* a,
    const float* b,
    float* c,
    int trans_b
) {
    if (!a || !b || !c || m == 0u || n == 0u || k == 0u) {
        return -1;
    }
    size_t mc_cap = PRISM_GEMM_MC;
    size_t nc_cap = PRISM_GEMM_NC;
    size_t kc_cap = PRISM_GEMM_KC;
    float stack_buf[PRISM_GEMM_MR * 64u + 64u * PRISM_GEMM_NR];
    float* heap_buf = NULL;
    float* packed_a = NULL;
    float* packed_b = NULL;

    if (m <= PRISM_GEMM_MR && n <= PRISM_GEMM_NR && k <= 64u) {
        mc_cap = PRISM_GEMM_MR;
        nc_cap = PRISM_GEMM_NR;
        kc_cap = 64u;
        packed_a = stack_buf;
        packed_b = stack_buf + mc_cap * kc_cap;
    } else {
        size_t pa_elems = mc_cap * kc_cap;
        size_t pb_elems = kc_cap * nc_cap;
        heap_buf = (float*)malloc((pa_elems + pb_elems) * sizeof(float));
        if (heap_buf) {
            packed_a = heap_buf;
            packed_b = heap_buf + pa_elems;
        } else {
            mc_cap = PRISM_GEMM_MR;
            nc_cap = PRISM_GEMM_NR;
            kc_cap = 64u;
            packed_a = stack_buf;
            packed_b = stack_buf + mc_cap * kc_cap;
        }
    }

    const size_t ldb = trans_b ? k : n;
    for (size_t jc = 0; jc < n; jc += nc_cap) {
        size_t nc = (n - jc < nc_cap) ? (n - jc) : nc_cap;
        for (size_t pc = 0; pc < k; pc += kc_cap) {
            size_t kc = (k - pc < kc_cap) ? (k - pc) : kc_cap;
            const float* b_tile = trans_b ? (b + jc * ldb + pc) : (b + pc * ldb + jc);
            prism_gemm_pack_b(kc, nc, b_tile, ldb, trans_b, packed_b);
            for (size_t ic = 0; ic < m; ic += mc_cap) {
                size_t mc = (m - ic < mc_cap) ? (m - ic) : mc_cap;
                prism_gemm_pack_a(mc, kc, a + ic * k + pc, k, packed_a);
                prism_gemm_macro_4x8(
                    mc, nc, kc, packed_a, packed_b, c + ic * n + jc, n, pc == 0u
                );
            }
        }
    }

    free(heap_buf);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* PRISM_HAL_CPU_GEMM_H */
