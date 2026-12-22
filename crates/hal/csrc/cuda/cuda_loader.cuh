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
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#ifndef PRISM_CG_IS_WSL2_DEFINED
#define PRISM_CG_IS_WSL2_DEFINED 1
static inline int cg_is_wsl2_runtime(void) {
#ifdef _WIN32
    return 0;
#else
    static int s_wsl2 = -1;
#if defined(__GNUC__) || defined(__clang__)
    int cached = __atomic_load_n(&s_wsl2, __ATOMIC_RELAXED);
    if (cached < 0) {
        cached = (access("/dev/dxg", F_OK) == 0) ? 1 : 0;
        __atomic_store_n(&s_wsl2, cached, __ATOMIC_RELAXED);
    }
    return cached;
#else
    if (s_wsl2 < 0) {
        s_wsl2 = (access("/dev/dxg", F_OK) == 0) ? 1 : 0;
    }
    return s_wsl2;
#endif
#endif
}
#endif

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
    static const char* kNvmlLibs[] = {
        "libnvidia-ml.so.1",
        "/usr/lib/wsl/lib/libnvidia-ml.so.1",
        "libnvidia-ml.so"
    };
    void* lib = NULL;
    for (int i = 0; i < 3 && !lib; ++i) {
        lib = dlopen(kNvmlLibs[i], RTLD_LAZY);
    }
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
    int trans_a;
    int trans_b;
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

static inline const CgCublasLtCacheEntry* cg_cublaslt_cache_get_ex(
    CgCublasLtCache* cache,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t batch_size,
    uint32_t ldc,
    int dtype_a,
    int dtype_b,
    int compute_type,
    int trans_a,
    int trans_b,
    size_t max_ws_bytes,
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
            e->key.compute_type == compute_type &&
            e->key.trans_a == trans_a &&
            e->key.trans_b == trans_b) {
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
    e->key.trans_a = trans_a;
    e->key.trans_b = trans_b;
    e->lru_tick = ++cache->tick;

    prismCublasLtMatmulPreference_t pref = NULL;
    size_t ws_bytes = max_ws_bytes;
    prismCublasLtMatmulHeuristicResult_t heur;
    memset(&heur, 0, sizeof(heur));
    int returned_results = 0;

    uint64_t a_rows = (trans_a == PRISM_CUBLAS_OP_T) ? (uint64_t)in_dim : (uint64_t)out_dim;
    uint64_t a_cols = (trans_a == PRISM_CUBLAS_OP_T) ? (uint64_t)out_dim : (uint64_t)in_dim;
    uint64_t b_rows = (trans_b == PRISM_CUBLAS_OP_T) ? (uint64_t)batch_size : (uint64_t)in_dim;
    uint64_t b_cols = (trans_b == PRISM_CUBLAS_OP_T) ? (uint64_t)in_dim : (uint64_t)batch_size;

    int ok = (g_cublaslt.desc_create(&e->op_desc, compute_type, PRISM_CUDA_R_32F) == 0 &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) == 0 &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) == 0);
    if (ok && dtype_a == PRISM_CUDA_R_8F_E4M3) {
        ok = (d_scale_a != NULL && d_scale_b != NULL &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)) == 0 &&
              g_cublaslt.desc_set_attr(e->op_desc, PRISM_CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)) == 0);
    }
    if (ok) {
        ok = (g_cublaslt.layout_create(&e->a_desc, dtype_a, a_rows, a_cols, (int64_t)a_rows) == 0 &&
              g_cublaslt.layout_create(&e->b_desc, dtype_b, b_rows, b_cols, (int64_t)b_rows) == 0 &&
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
    return cg_cublaslt_cache_get_ex(
        cache, out_dim, in_dim, batch_size, ldc,
        dtype_a, dtype_b, compute_type,
        PRISM_CUBLAS_OP_T, PRISM_CUBLAS_OP_N,
        g_cublaslt.workspace_bytes,
        d_scale_a, d_scale_b);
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
    cudaError_t err = cudaMalloc(&dst, bytes);
    if (err != cudaSuccess) {
        size_t fv = 0u, tv = 0u;
        cudaMemGetInfo(&fv, &tv);
        fprintf(stderr, "[prism_hal_cuda] cg_upload_raw cudaMalloc failed (req=%.1f MB, free=%.1f MB): %s\n",
                (double)bytes / (1024.0 * 1024.0), (double)fv / (1024.0 * 1024.0), cudaGetErrorString(err));
        fflush(stderr);
        return NULL;
    }
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dst);
        return NULL;
    }
    return dst;
}

__global__ void ck_loader_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count
) {
    size_t idx4 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4ull;
    if (idx4 + 3ull < count &&
        (((uintptr_t)(src + idx4)) & 15u) == 0u &&
        (((uintptr_t)(dst + idx4)) & 3u) == 0u) {
        float4 v = *reinterpret_cast<const float4*>(src + idx4);
        *reinterpret_cast<__half2*>(dst + idx4) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(dst + idx4 + 2ull) = __floats2half2_rn(v.z, v.w);
    } else {
        for (size_t i = idx4; i < count && i < idx4 + 4ull; ++i) {
            dst[i] = __float2half(src[i]);
        }
    }
}

typedef struct CgF32ToF16RangeTask {
    const float* src;
    __half* dst;
    size_t start;
    size_t end;
} CgF32ToF16RangeTask;

#ifdef _WIN32
static DWORD WINAPI cg_f32_to_f16_win_worker(LPVOID arg) {
    const CgF32ToF16RangeTask* task = (const CgF32ToF16RangeTask*)arg;
    for (size_t i = task->start; i < task->end; ++i) {
        task->dst[i] = __float2half(task->src[i]);
    }
    return 0;
}
#else
static void* cg_f32_to_f16_posix_worker(void* arg) {
    const CgF32ToF16RangeTask* task = (const CgF32ToF16RangeTask*)arg;
    for (size_t i = task->start; i < task->end; ++i) {
        task->dst[i] = __float2half(task->src[i]);
    }
    return NULL;
}
#endif

static inline void cg_convert_f32_to_f16_host_parallel(const float* src, __half* dst, size_t count) {
    if (!src || !dst || count == 0u) return;
    if (count < (1ull << 20)) {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = __float2half(src[i]);
        }
        return;
    }
    uint32_t nthreads = 4u;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors > 0u) {
        nthreads = (uint32_t)si.dwNumberOfProcessors;
    }
#else
    long nproc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nproc > 0) {
        nthreads = (uint32_t)nproc;
    }
#endif
    if (nthreads > 8u) nthreads = 8u;
    if (nthreads <= 1u) {
        for (size_t i = 0u; i < count; ++i) {
            dst[i] = __float2half(src[i]);
        }
        return;
    }
    CgF32ToF16RangeTask tasks[8];
    size_t chunk = (count + (size_t)nthreads - 1u) / (size_t)nthreads;
#ifdef _WIN32
    uint32_t spawned = 0u;
    HANDLE handles[8];
    for (uint32_t t = 0u; t < nthreads; ++t) {
        size_t s = (size_t)t * chunk;
        size_t e = s + chunk;
        if (s >= count) break;
        if (e > count) e = count;
        tasks[t].src = src;
        tasks[t].dst = dst;
        tasks[t].start = s;
        tasks[t].end = e;
        handles[t] = CreateThread(NULL, 0, cg_f32_to_f16_win_worker, &tasks[t], 0, NULL);
        if (!handles[t]) {
            for (size_t i = s; i < e; ++i) dst[i] = __float2half(src[i]);
        } else {
            spawned++;
            if (spawned - 1u != t) handles[spawned - 1u] = handles[t];
        }
    }
    if (spawned > 0u) {
        WaitForMultipleObjects((DWORD)spawned, handles, TRUE, INFINITE);
        for (uint32_t i = 0u; i < spawned; ++i) CloseHandle(handles[i]);
    }
#else
    pthread_t tids[8];
    int ok[8];
    uint32_t total_tasks = 0u;
    for (uint32_t t = 0u; t < nthreads; ++t) {
        size_t s = (size_t)t * chunk;
        size_t e = s + chunk;
        if (s >= count) break;
        if (e > count) e = count;
        tasks[t].src = src;
        tasks[t].dst = dst;
        tasks[t].start = s;
        tasks[t].end = e;
        ok[t] = (pthread_create(&tids[t], NULL, cg_f32_to_f16_posix_worker, &tasks[t]) == 0) ? 1 : 0;
        if (!ok[t]) {
            for (size_t i = s; i < e; ++i) dst[i] = __float2half(src[i]);
        }
        total_tasks = t + 1u;
    }
    for (uint32_t t = 0u; t < total_tasks; ++t) {
        if (ok[t]) pthread_join(tids[t], NULL);
    }
#endif
}

static inline int cg_upload_f16_from_f32_host_mapped(
    const float* src,
    size_t count,
    void** out_host_ptr,
    __half** out_dev_ptr
) {
    if (!src || count == 0u || !out_host_ptr || !out_dev_ptr) return 0;
    *out_host_ptr = NULL;
    *out_dev_ptr = NULL;
    void* p_host = NULL;
    __half* d_ptr = NULL;
    cudaError_t err = cudaHostAlloc(&p_host, count * sizeof(__half), cudaHostAllocMapped);
    if (err != cudaSuccess || (err = cudaHostGetDevicePointer((void**)&d_ptr, p_host, 0)) != cudaSuccess) {
        fprintf(stderr, "[prism_hal_cuda] embed_f16 cudaHostAllocMapped failed (req=%.1f MB): %s\n",
                (double)(count * sizeof(__half)) / (1024.0 * 1024.0), cudaGetErrorString(err));
        fflush(stderr);
        if (p_host) cudaFreeHost(p_host);
        (void)cudaGetLastError();
        return 0;
    }
    cg_convert_f32_to_f16_host_parallel(src, (__half*)p_host, count);
    *out_host_ptr = p_host;
    *out_dev_ptr = d_ptr;
    return 1;
}

static inline __half* cg_upload_f16_from_f32(const float* src, size_t count) {
    if (!src || count == 0u) return NULL;
    if (count <= (1ull << 18)) {
        __half* tmp = (__half*)malloc(count * sizeof(__half));
        if (!tmp) {
            fprintf(stderr, "[prism_hal_cuda] cg_upload_f16_from_f32 host malloc failed (req=%.1f MB)\n",
                    (double)(count * sizeof(__half)) / (1024.0 * 1024.0));
            return NULL;
        }
        for (size_t i = 0u; i < count; ++i) {
            tmp[i] = __float2half(src[i]);
        }
        __half* dst = (__half*)cg_upload_raw(tmp, count * sizeof(__half));
        free(tmp);
        return dst;
    }

    __half* dst = NULL;
    cudaError_t dst_err = cudaMalloc((void**)&dst, count * sizeof(__half));
    if (dst_err != cudaSuccess) {
        size_t fv = 0u, tv = 0u;
        cudaMemGetInfo(&fv, &tv);
        fprintf(stderr, "[prism_hal_cuda] cg_upload_f16_from_f32 cudaMalloc failed (req=%.1f MB, free=%.1f MB): %s\n",
                (double)(count * sizeof(__half)) / (1024.0 * 1024.0), (double)fv / (1024.0 * 1024.0),
                cudaGetErrorString(dst_err));
        fflush(stderr);
        (void)cudaGetLastError();
        return NULL;
    }

    size_t chunk_elems = 8ull * 1024ull * 1024ull; /* 32 MiB F32 chunk */
    if (count < chunk_elems) chunk_elems = count;
    float* d_stage = NULL;
    if (cudaMalloc((void**)&d_stage, chunk_elems * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        chunk_elems = 2ull * 1024ull * 1024ull; /* 8 MiB F32 fallback chunk */
        if (count < chunk_elems) chunk_elems = count;
        if (cudaMalloc((void**)&d_stage, chunk_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            d_stage = NULL;
        }
    }

    float* h_stage[2] = { NULL, NULL };
    cudaStream_t st = NULL;
    cudaEvent_t ev[2] = { NULL, NULL };
    if (d_stage) {
        if (cudaMallocHost((void**)&h_stage[0], chunk_elems * sizeof(float)) != cudaSuccess) {
            h_stage[0] = NULL;
            (void)cudaGetLastError();
        }
        if (h_stage[0] && cudaMallocHost((void**)&h_stage[1], chunk_elems * sizeof(float)) != cudaSuccess) {
            h_stage[1] = NULL;
            (void)cudaGetLastError();
        }
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
            st = NULL;
            (void)cudaGetLastError();
        }
        if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess) {
            ev[0] = NULL;
            (void)cudaGetLastError();
        }
        if (ev[0] && cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
            ev[1] = NULL;
            (void)cudaGetLastError();
        }
    }

    if (d_stage && h_stage[0] && st && ev[0]) {
        size_t off = 0u;
        size_t c_idx = 0u;
        int copy_ok = 1;
        int use_double = (h_stage[1] != NULL && ev[1] != NULL) ? 1 : 0;
        while (off < count) {
            size_t n = count - off;
            if (n > chunk_elems) n = chunk_elems;
            int slot = use_double ? (int)(c_idx & 1u) : 0;
            if (c_idx >= (size_t)(use_double ? 2u : 1u)) {
                if (cudaEventSynchronize(ev[slot]) != cudaSuccess) { copy_ok = 0; break; }
            }
            memcpy(h_stage[slot], src + off, n * sizeof(float));
            if (cudaMemcpyAsync(d_stage, h_stage[slot], n * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaEventRecord(ev[slot], st) != cudaSuccess) {
                copy_ok = 0;
                break;
            }
            uint32_t blocks = (uint32_t)((n + 1023ull) / 1024ull);
            ck_loader_f32_to_f16<<<blocks, 256, 0, st>>>(d_stage, dst + off, n);
            if (cudaGetLastError() != cudaSuccess) { copy_ok = 0; break; }
            off += n;
            c_idx++;
        }
        if (copy_ok && cudaStreamSynchronize(st) != cudaSuccess) copy_ok = 0;
        if (ev[1]) cudaEventDestroy(ev[1]);
        if (ev[0]) cudaEventDestroy(ev[0]);
        if (st) cudaStreamDestroy(st);
        if (h_stage[1]) cudaFreeHost(h_stage[1]);
        if (h_stage[0]) cudaFreeHost(h_stage[0]);
        cudaFree(d_stage);
        if (!copy_ok) {
            cudaFree(dst);
            (void)cudaGetLastError();
            return NULL;
        }
        return dst;
    }

    if (ev[1]) cudaEventDestroy(ev[1]);
    if (ev[0]) cudaEventDestroy(ev[0]);
    if (st) cudaStreamDestroy(st);
    if (h_stage[1]) cudaFreeHost(h_stage[1]);
    if (h_stage[0]) cudaFreeHost(h_stage[0]);
    if (d_stage) cudaFree(d_stage);

    /* Low-VRAM chunked host fallback (8 MiB buffer, zero huge 2.8 GB malloc) */
    const size_t host_chunk = 4ull * 1024ull * 1024ull;
    size_t buf_elems = (count < host_chunk) ? count : host_chunk;
    __half* tmp_chunk = (__half*)malloc(buf_elems * sizeof(__half));
    if (!tmp_chunk) {
        cudaFree(dst);
        fprintf(stderr, "[prism_hal_cuda] cg_upload_f16_from_f32 chunk malloc failed (req=%.1f MB)\n",
                (double)(buf_elems * sizeof(__half)) / (1024.0 * 1024.0));
        return NULL;
    }
    size_t off = 0u;
    int ok = 1;
    while (off < count) {
        size_t n = count - off;
        if (n > buf_elems) n = buf_elems;
        cg_convert_f32_to_f16_host_parallel(src + off, tmp_chunk, n);
        if (cudaMemcpy(dst + off, tmp_chunk, n * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = 0;
            break;
        }
        off += n;
    }
    free(tmp_chunk);
    if (!ok) {
        cudaFree(dst);
        (void)cudaGetLastError();
        return NULL;
    }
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
    cudaError_t err = cudaMalloc(&dst, bytes);
    if (err != cudaSuccess) {
        size_t fv = 0u, tv = 0u;
        cudaMemGetInfo(&fv, &tv);
        fprintf(stderr, "[prism_hal_cuda] cg_alloc_zero cudaMalloc failed (req=%.1f MB, free=%.1f MB): %s\n",
                (double)bytes / (1024.0 * 1024.0), (double)fv / (1024.0 * 1024.0), cudaGetErrorString(err));
        fflush(stderr);
        return NULL;
    }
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
