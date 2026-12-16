/*
 * L-Vendor: Dynamic Loader for NVIDIA Vendor Libraries (NVML & cuBLASLt)
 * and Hardware L2 Persistence / Stream Helpers.
 *
 * Zero compile-time linkage against libnvidia-ml / libcublasLt; supports
 * CUDA 12.x & 13.x runtime DLL/SO discovery with graceful fallback to
 * hand-written L-Kernel paths when vendor libraries are absent.
 */

#ifndef PRISM_HAL_CUDA_LOADER_CUH
#define PRISM_HAL_CUDA_LOADER_CUH

#include "cuda_common.cuh"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------ Minimal NVML Dynamic ABI ------------------------ */

typedef int nvmlReturn_t;
typedef struct nvmlDevice_st* nvmlDevice_t;
typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef nvmlReturn_t (*NvmlInitFn)(void);
typedef nvmlReturn_t (*NvmlDeviceByPciFn)(const char*, nvmlDevice_t*);
typedef nvmlReturn_t (*NvmlDeviceByIdxFn)(unsigned int, nvmlDevice_t*);
typedef nvmlReturn_t (*NvmlGetTempFn)(nvmlDevice_t, unsigned int, unsigned int*);
typedef nvmlReturn_t (*NvmlGetThrottleFn)(nvmlDevice_t, unsigned long long*);
typedef nvmlReturn_t (*NvmlGetEccFn)(nvmlDevice_t, unsigned int, unsigned int, unsigned long long*);
typedef nvmlReturn_t (*NvmlGetMemFn)(nvmlDevice_t, nvmlMemory_t*);

static struct {
    int probed;
    int ready;
    NvmlDeviceByPciFn by_pci;
    NvmlDeviceByIdxFn by_idx;
    NvmlGetTempFn get_temp;
    NvmlGetThrottleFn get_throttle;
    NvmlGetEccFn get_ecc;
    NvmlGetMemFn get_mem;
} g_nvml = {};

static PrismMutex g_nvml_mutex = PRISM_MUTEX_INIT;

static void ensure_nvml_loaded(void) {
    PRISM_MUTEX_LOCK(&g_nvml_mutex);
    if (g_nvml.probed) {
        PRISM_MUTEX_UNLOCK(&g_nvml_mutex);
        return;
    }
    g_nvml.probed = 1;
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvml.dll");
    if (!lib) {
        PRISM_MUTEX_UNLOCK(&g_nvml_mutex);
        return;
    }
    #define PRISM_NVML_SYM(name) (void*)GetProcAddress(lib, name)
#else
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!lib) {
        PRISM_MUTEX_UNLOCK(&g_nvml_mutex);
        return;
    }
    #define PRISM_NVML_SYM(name) dlsym(lib, name)
#endif
    NvmlInitFn init_fn = (NvmlInitFn)PRISM_NVML_SYM("nvmlInit_v2");
    if (!init_fn) init_fn = (NvmlInitFn)PRISM_NVML_SYM("nvmlInit");
    g_nvml.by_pci = (NvmlDeviceByPciFn)PRISM_NVML_SYM("nvmlDeviceGetHandleByPciBusId_v2");
    g_nvml.by_idx = (NvmlDeviceByIdxFn)PRISM_NVML_SYM("nvmlDeviceGetHandleByIndex_v2");
    g_nvml.get_temp = (NvmlGetTempFn)PRISM_NVML_SYM("nvmlDeviceGetTemperature");
    g_nvml.get_throttle = (NvmlGetThrottleFn)PRISM_NVML_SYM("nvmlDeviceGetCurrentClocksThrottleReasons");
    if (!g_nvml.get_throttle) {
        g_nvml.get_throttle = (NvmlGetThrottleFn)PRISM_NVML_SYM("nvmlDeviceGetCurrentClocksEventReasons");
    }
    g_nvml.get_ecc = (NvmlGetEccFn)PRISM_NVML_SYM("nvmlDeviceGetTotalEccErrors");
    g_nvml.get_mem = (NvmlGetMemFn)PRISM_NVML_SYM("nvmlDeviceGetMemoryInfo");
    #undef PRISM_NVML_SYM
    if (init_fn && init_fn() == 0) {
        g_nvml.ready = 1;
    }
    PRISM_MUTEX_UNLOCK(&g_nvml_mutex);
}

/* ---------------------- Minimal cuBLASLt Dynamic ABI ---------------------- */

typedef int prismCublasStatus_t;
typedef struct cublasLtContext* prismCublasLtHandle_t;
typedef struct cublasLtMatmulDescOpaque_t* prismCublasLtMatmulDesc_t;
typedef struct cublasLtMatrixLayoutOpaque_t* prismCublasLtMatrixLayout_t;
typedef struct cublasLtMatmulPreferenceOpaque_t* prismCublasLtMatmulPreference_t;

typedef struct prismCublasLtMatmulAlgo_t {
    uint64_t data[8];
} prismCublasLtMatmulAlgo_t;

typedef struct prismCublasLtMatmulHeuristicResult_t {
    prismCublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    prismCublasStatus_t state;
    float wavesCount;
    int reserved[4];
} prismCublasLtMatmulHeuristicResult_t;

/* Stable NVIDIA CUDA/cuBLASLt enum constants (CUDA 11.x / 12.x / 13.x ABI) */
enum {
    PRISM_CUDA_R_16F = 2,
    PRISM_CUDA_R_32F = 0,
    PRISM_CUDA_R_16BF = 14,
    PRISM_CUDA_R_8F_E4M3 = 28,
    PRISM_CUBLAS_OP_N = 0,
    PRISM_CUBLAS_OP_T = 1,
    PRISM_CUBLAS_COMPUTE_32F = 68,
    PRISM_CUBLASLT_MATMUL_DESC_TRANSA = 3,
    PRISM_CUBLASLT_MATMUL_DESC_TRANSB = 4,
    PRISM_CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
    PRISM_CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
    PRISM_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
};

typedef prismCublasStatus_t (*CublasLtCreateFn)(prismCublasLtHandle_t*);
typedef prismCublasStatus_t (*CublasLtDestroyFn)(prismCublasLtHandle_t);
typedef prismCublasStatus_t (*CublasLtMatmulDescCreateFn)(prismCublasLtMatmulDesc_t*, int, int);
typedef prismCublasStatus_t (*CublasLtMatmulDescDestroyFn)(prismCublasLtMatmulDesc_t);
typedef prismCublasStatus_t (*CublasLtMatmulDescSetAttrFn)(prismCublasLtMatmulDesc_t, int, const void*, size_t);
typedef prismCublasStatus_t (*CublasLtMatrixLayoutCreateFn)(prismCublasLtMatrixLayout_t*, int, uint64_t, uint64_t, int64_t);
typedef prismCublasStatus_t (*CublasLtMatrixLayoutDestroyFn)(prismCublasLtMatrixLayout_t);
typedef prismCublasStatus_t (*CublasLtMatmulPrefCreateFn)(prismCublasLtMatmulPreference_t*);
typedef prismCublasStatus_t (*CublasLtMatmulPrefDestroyFn)(prismCublasLtMatmulPreference_t);
typedef prismCublasStatus_t (*CublasLtMatmulPrefSetAttrFn)(prismCublasLtMatmulPreference_t, int, const void*, size_t);
typedef prismCublasStatus_t (*CublasLtMatmulAlgoGetHeuristicFn)(
    prismCublasLtHandle_t, prismCublasLtMatmulDesc_t,
    prismCublasLtMatrixLayout_t, prismCublasLtMatrixLayout_t,
    prismCublasLtMatrixLayout_t, prismCublasLtMatrixLayout_t,
    prismCublasLtMatmulPreference_t, int,
    prismCublasLtMatmulHeuristicResult_t*, int*);
typedef prismCublasStatus_t (*CublasLtMatmulFn)(
    prismCublasLtHandle_t, prismCublasLtMatmulDesc_t,
    const void*, const void*, prismCublasLtMatrixLayout_t,
    const void*, prismCublasLtMatrixLayout_t,
    const void*, const void*, prismCublasLtMatrixLayout_t,
    void*, prismCublasLtMatrixLayout_t,
    const prismCublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

static struct {
    int probed;
    int ready;
    prismCublasLtHandle_t handle;
    void* workspace;
    size_t workspace_bytes;
    CublasLtCreateFn create;
    CublasLtDestroyFn destroy;
    CublasLtMatmulDescCreateFn desc_create;
    CublasLtMatmulDescDestroyFn desc_destroy;
    CublasLtMatmulDescSetAttrFn desc_set_attr;
    CublasLtMatrixLayoutCreateFn layout_create;
    CublasLtMatrixLayoutDestroyFn layout_destroy;
    CublasLtMatmulPrefCreateFn pref_create;
    CublasLtMatmulPrefDestroyFn pref_destroy;
    CublasLtMatmulPrefSetAttrFn pref_set_attr;
    CublasLtMatmulAlgoGetHeuristicFn get_heuristic;
    CublasLtMatmulFn matmul;
} g_cublaslt = {};

static PrismMutex g_cublaslt_mutex = PRISM_MUTEX_INIT;

static void ensure_cublaslt_loaded(void) {
    PRISM_MUTEX_LOCK(&g_cublaslt_mutex);
    if (g_cublaslt.probed) {
        PRISM_MUTEX_UNLOCK(&g_cublaslt_mutex);
        return;
    }
    g_cublaslt.probed = 1;
#ifdef _WIN32
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    static const char* kCandidates[] = {
        "cublasLt64_13.dll",
        "cublasLt64_12.dll",
        "cublasLt64_11.dll"
    };
#else
    static const char* kCandidates[] = {
        "cublasLt64_12.dll",
        "cublasLt64_13.dll",
        "cublasLt64_11.dll"
    };
#endif
    HMODULE lib = NULL;
    for (int i = 0; i < 3 && !lib; ++i) {
        lib = LoadLibraryA(kCandidates[i]);
    }
    if (!lib) {
        PRISM_MUTEX_UNLOCK(&g_cublaslt_mutex);
        return;
    }
    #define PRISM_LT_SYM(name) (void*)GetProcAddress(lib, name)
#else
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    static const char* kCandidates[] = {
        "libcublasLt.so.13",
        "libcublasLt.so.12",
        "libcublasLt.so"
    };
#else
    static const char* kCandidates[] = {
        "libcublasLt.so.12",
        "libcublasLt.so.13",
        "libcublasLt.so"
    };
#endif
    void* lib = NULL;
    for (int i = 0; i < 3 && !lib; ++i) {
        lib = dlopen(kCandidates[i], RTLD_LAZY);
    }
    if (!lib) {
        PRISM_MUTEX_UNLOCK(&g_cublaslt_mutex);
        return;
    }
    #define PRISM_LT_SYM(name) dlsym(lib, name)
#endif
    g_cublaslt.create = (CublasLtCreateFn)PRISM_LT_SYM("cublasLtCreate");
    g_cublaslt.destroy = (CublasLtDestroyFn)PRISM_LT_SYM("cublasLtDestroy");
    g_cublaslt.desc_create = (CublasLtMatmulDescCreateFn)PRISM_LT_SYM("cublasLtMatmulDescCreate");
    g_cublaslt.desc_destroy = (CublasLtMatmulDescDestroyFn)PRISM_LT_SYM("cublasLtMatmulDescDestroy");
    g_cublaslt.desc_set_attr = (CublasLtMatmulDescSetAttrFn)PRISM_LT_SYM("cublasLtMatmulDescSetAttribute");
    g_cublaslt.layout_create = (CublasLtMatrixLayoutCreateFn)PRISM_LT_SYM("cublasLtMatrixLayoutCreate");
    g_cublaslt.layout_destroy = (CublasLtMatrixLayoutDestroyFn)PRISM_LT_SYM("cublasLtMatrixLayoutDestroy");
    g_cublaslt.pref_create = (CublasLtMatmulPrefCreateFn)PRISM_LT_SYM("cublasLtMatmulPreferenceCreate");
    g_cublaslt.pref_destroy = (CublasLtMatmulPrefDestroyFn)PRISM_LT_SYM("cublasLtMatmulPreferenceDestroy");
    g_cublaslt.pref_set_attr = (CublasLtMatmulPrefSetAttrFn)PRISM_LT_SYM("cublasLtMatmulPreferenceSetAttribute");
    g_cublaslt.get_heuristic = (CublasLtMatmulAlgoGetHeuristicFn)PRISM_LT_SYM("cublasLtMatmulAlgoGetHeuristic");
    g_cublaslt.matmul = (CublasLtMatmulFn)PRISM_LT_SYM("cublasLtMatmul");
    #undef PRISM_LT_SYM

    if (g_cublaslt.create && g_cublaslt.desc_create && g_cublaslt.desc_destroy &&
        g_cublaslt.desc_set_attr && g_cublaslt.layout_create && g_cublaslt.layout_destroy &&
        g_cublaslt.pref_create && g_cublaslt.pref_destroy && g_cublaslt.pref_set_attr &&
        g_cublaslt.get_heuristic && g_cublaslt.matmul) {
        if (g_cublaslt.create(&g_cublaslt.handle) == 0 && g_cublaslt.handle != NULL) {
            size_t ws = 32ull * 1024ull * 1024ull;
            if (cudaMalloc(&g_cublaslt.workspace, ws) == cudaSuccess) {
                g_cublaslt.workspace_bytes = ws;
            } else {
                g_cublaslt.workspace = NULL;
                g_cublaslt.workspace_bytes = 0;
            }
            g_cublaslt.ready = 1;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cublaslt_mutex);
}

#define PRISM_CUBLASLT_CACHE_CAP 64u

typedef struct CgCublasLtCacheKey {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t batch_size;
    uint32_t ldc;
    int dtype_a;
    int dtype_b;
    int compute_type;
} CgCublasLtCacheKey;

typedef struct CgCublasLtCacheEntry {
    int used;
    int unsupported;
    CgCublasLtCacheKey key;
    prismCublasLtMatmulDesc_t op_desc;
    prismCublasLtMatrixLayout_t a_desc;
    prismCublasLtMatrixLayout_t b_desc;
    prismCublasLtMatrixLayout_t c_desc;
    prismCublasLtMatmulAlgo_t algo;
    uint64_t lru_tick;
} CgCublasLtCacheEntry;

typedef struct CgCublasLtCache {
    CgCublasLtCacheEntry entries[PRISM_CUBLASLT_CACHE_CAP];
    uint64_t tick;
} CgCublasLtCache;

static inline void cg_cublaslt_cache_entry_free(CgCublasLtCacheEntry* e) {
    if (!e) return;
    if (e->c_desc && g_cublaslt.layout_destroy) g_cublaslt.layout_destroy(e->c_desc);
    if (e->b_desc && g_cublaslt.layout_destroy) g_cublaslt.layout_destroy(e->b_desc);
    if (e->a_desc && g_cublaslt.layout_destroy) g_cublaslt.layout_destroy(e->a_desc);
    if (e->op_desc && g_cublaslt.desc_destroy) g_cublaslt.desc_destroy(e->op_desc);
    memset(e, 0, sizeof(*e));
}

static inline void cg_cublaslt_cache_destroy(CgCublasLtCache* cache) {
    if (!cache) return;
    for (uint32_t i = 0u; i < PRISM_CUBLASLT_CACHE_CAP; ++i) {
        cg_cublaslt_cache_entry_free(&cache->entries[i]);
    }
    cache->tick = 0ull;
}

static inline const CgCublasLtCacheEntry* cg_cublaslt_cache_get(
    CgCublasLtCache* cache,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t batch_size,
    uint32_t ldc,
    int dtype_a,
    int dtype_b,
    int compute_type,
    const void* d_scale_a,
    const void* d_scale_b
) {
    if (!cache || !g_cublaslt.ready) return NULL;
    for (uint32_t i = 0u; i < PRISM_CUBLASLT_CACHE_CAP; ++i) {
        CgCublasLtCacheEntry* e = &cache->entries[i];
        if (e->used &&
            e->key.out_dim == out_dim &&
            e->key.in_dim == in_dim &&
            e->key.batch_size == batch_size &&
            e->key.ldc == ldc &&
            e->key.dtype_a == dtype_a &&
            e->key.dtype_b == dtype_b &&
            e->key.compute_type == compute_type) {
            e->lru_tick = ++cache->tick;
            return e->unsupported ? NULL : e;
        }
    }

    uint32_t slot = 0u;
    int found_free = 0;
    uint64_t oldest_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < PRISM_CUBLASLT_CACHE_CAP; ++i) {
        if (!cache->entries[i].used) {
            slot = i;
            found_free = 1;
            break;
        }
        if (cache->entries[i].lru_tick < oldest_tick) {
            oldest_tick = cache->entries[i].lru_tick;
            slot = i;
        }
    }
    CgCublasLtCacheEntry* e = &cache->entries[slot];
    if (!found_free) {
        cg_cublaslt_cache_entry_free(e);
    }

    memset(e, 0, sizeof(*e));
    e->used = 1;
    e->key.out_dim = out_dim;
    e->key.in_dim = in_dim;
    e->key.batch_size = batch_size;
    e->key.ldc = ldc;
    e->key.dtype_a = dtype_a;
    e->key.dtype_b = dtype_b;
    e->key.compute_type = compute_type;
    e->lru_tick = ++cache->tick;

    int trans_a = PRISM_CUBLAS_OP_T;
    int trans_b = PRISM_CUBLAS_OP_N;
    prismCublasLtMatmulPreference_t pref = NULL;
    size_t ws_bytes = g_cublaslt.workspace_bytes;
    prismCublasLtMatmulHeuristicResult_t heur;
    memset(&heur, 0, sizeof(heur));
    int returned_results = 0;

    int ok = (g_cublaslt.desc_create(&e->op_desc, compute_type, PRISM_CUDA_R_32F) == 0 &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) == 0 &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) == 0);
    if (ok && dtype_a == PRISM_CUDA_R_8F_E4M3) {
        ok = (d_scale_a != NULL && d_scale_b != NULL &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)) == 0 &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)) == 0);
    }
    if (ok) {
        ok = (g_cublaslt.layout_create(&e->a_desc, dtype_a, (uint64_t)in_dim, (uint64_t)out_dim, (int64_t)in_dim) == 0 &&
              g_cublaslt.layout_create(&e->b_desc, dtype_b, (uint64_t)in_dim, (uint64_t)batch_size, (int64_t)in_dim) == 0 &&
              g_cublaslt.layout_create(&e->c_desc, PRISM_CUDA_R_32F, (uint64_t)out_dim, (uint64_t)batch_size, (int64_t)ldc) == 0 &&
              g_cublaslt.pref_create(&pref) == 0 &&
              g_cublaslt.pref_set_attr(pref, PRISM_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == 0 &&
              g_cublaslt.get_heuristic(g_cublaslt.handle, e->op_desc, e->a_desc, e->b_desc, e->c_desc, e->c_desc, pref, 1, &heur, &returned_results) == 0 &&
              returned_results > 0);
    }
    if (pref) g_cublaslt.pref_destroy(pref);

    if (!ok) {
        CgCublasLtCacheKey saved_key = e->key;
        uint64_t saved_tick = e->lru_tick;
        cg_cublaslt_cache_entry_free(e);
        e->used = 1;
        e->unsupported = 1;
        e->key = saved_key;
        e->lru_tick = saved_tick;
        return NULL;
    }
    e->algo = heur.algo;
    e->unsupported = 0;
    return e;
}

/* --------------------- L2 Cache Persistence (sm >= 80) -------------------- */

static inline void cuda_configure_l2_persist(cudaStream_t stream, void* base_ptr, size_t bytes, float hit_ratio) {
#if CUDART_VERSION >= 11000
    if (!stream || !base_ptr || bytes == 0) return;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return;
    if (prop.major < 8 || prop.persistingL2CacheMaxSize <= 0) return;

    size_t max_persist = (size_t)prop.persistingL2CacheMaxSize;
    size_t set_bytes = (bytes < max_persist) ? bytes : max_persist;
    (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_bytes);

    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = set_bytes;
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
#else
    (void)stream; (void)base_ptr; (void)bytes; (void)hit_ratio;
#endif
}

/* --------------- CudaGraphModel Weight & RoPE Table Upload ---------------- */

static inline void* cg_upload_raw(const void* src, size_t bytes) {
    if (!src || bytes == 0u) return NULL;
    void* dst = NULL;
    if (cudaMalloc(&dst, bytes) != cudaSuccess) return NULL;
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dst);
        return NULL;
    }
    return dst;
}

static inline __half* cg_upload_f16_from_f32(const float* src, size_t count) {
    if (!src || count == 0u) return NULL;
    __half* tmp = (__half*)malloc(count * sizeof(__half));
    if (!tmp) return NULL;
    for (size_t i = 0u; i < count; ++i) {
        tmp[i] = __float2half(src[i]);
    }
    __half* dst = (__half*)cg_upload_raw(tmp, count * sizeof(__half));
    free(tmp);
    return dst;
}

static inline uint8_t* cg_upload_ue8m0_from_f32(const float* src, size_t count) {
    if (!src || count == 0u) return NULL;
    uint8_t* tmp = (uint8_t*)malloc(count * sizeof(uint8_t));
    if (!tmp) return NULL;
    for (size_t i = 0u; i < count; ++i) {
        tmp[i] = cg_f32_to_ue8m0_host(src[i]);
    }
    uint8_t* dst = (uint8_t*)cg_upload_raw(tmp, count * sizeof(uint8_t));
    free(tmp);
    return dst;
}

static inline void* cg_alloc_zero(size_t bytes) {
    if (bytes == 0u) bytes = 16u;
    void* dst = NULL;
    if (cudaMalloc(&dst, bytes) != cudaSuccess) return NULL;
    if (cudaMemset(dst, 0, bytes) != cudaSuccess) {
        cudaFree(dst);
        return NULL;
    }
    return dst;
}

static inline void* cg_upload_scales_for_spec(CgWeightSpec spec, const float* src, size_t elems) {
    if (!cg_spec_has_scales(spec) || elems == 0u) return NULL;
    if (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) {
        return cg_upload_ue8m0_from_f32(src, elems);
    }
    return cg_upload_f16_from_f32(src, elems);
}

static inline int cg_upload_weight_and_scales(
    CgWeightSpec spec,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    const uint8_t* src_w,
    const float* src_s,
    uint8_t** out_w,
    void** out_s
) {
    if (!out_w || !out_s || !src_w) return 0;
    *out_w = NULL;
    *out_s = NULL;
    size_t w_bytes = cg_spec_weight_bytes(spec, out_dim, in_dim);
    if (w_bytes == 0u) return 0;
    if (cg_spec_has_scales(spec) && !src_s) return 0;
    uint8_t* dw = (uint8_t*)cg_upload_raw(src_w, w_bytes);
    if (!dw) return 0;
    void* ds = NULL;
    if (cg_spec_has_scales(spec)) {
        size_t s_elems = cg_spec_scale_elems(spec, out_dim, in_dim, gs);
        ds = cg_upload_scales_for_spec(spec, src_s, s_elems);
        if (!ds) {
            cudaFree(dw);
            return 0;
        }
    }
    *out_w = dw;
    *out_s = ds;
    return 1;
}

static inline int cg_upload_rope_tables(
    uint32_t len,
    const float* g_src,
    const float* l_src,
    float** out_g,
    float** out_l
) {
    if (!out_g || !out_l) return 0;
    *out_g = NULL;
    *out_l = NULL;
    if (len == 0u) return 1;
    size_t bytes = (size_t)len * sizeof(float);
    if (g_src) {
        *out_g = (float*)cg_upload_raw(g_src, bytes);
        if (!*out_g) return 0;
    }
    if (l_src) {
        *out_l = (float*)cg_upload_raw(l_src, bytes);
        if (!*out_l) {
            cudaFree(*out_g);
            *out_g = NULL;
            return 0;
        }
    }
    return 1;
}

#endif /* PRISM_HAL_CUDA_LOADER_CUH */
