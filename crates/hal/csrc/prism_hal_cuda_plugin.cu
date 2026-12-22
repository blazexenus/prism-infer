/*
 * Out-of-Tree NVIDIA CUDA HAL Plugin (`libprism_hal_cuda.so` / `prism_hal_cuda.dll`)
 * for `prism-hal` (`HAL_ABI_VERSION = 210`).
 *
 * Keeps the main `prism-infer` Rust workspace 100% decoupled from CUDA/NVML at compile time.
 * Build on Linux (CUDA 12.8 baseline, sm_75..sm_120 fatbin + static cudart):
 *   nvcc -O3 -shared --cudart static -Xcompiler -fPIC -I. -Icuda \
 *     -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
 *     -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
 *     -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
 *     -gencode arch=compute_120,code=compute_120 prism_hal_cuda_plugin.cu -ldl -o libprism_hal_cuda.so
 * Build on Windows (CUDA Toolkit >= 12.8, static cudart):
 *   nvcc -O3 -shared --cudart static -Xcompiler "/utf-8" -I. -Icuda prism_hal_cuda_plugin.cu -o prism_hal_cuda.dll
 */

#include "prism_hal.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef SRWLOCK PrismMutex;
#define PRISM_MUTEX_INIT SRWLOCK_INIT
#define PRISM_MUTEX_LOCK(m) AcquireSRWLockExclusive(m)
#define PRISM_MUTEX_UNLOCK(m) ReleaseSRWLockExclusive(m)
#else
#include <dlfcn.h>
#include <pthread.h>
typedef pthread_mutex_t PrismMutex;
#define PRISM_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#define PRISM_MUTEX_LOCK(m) pthread_mutex_lock(m)
#define PRISM_MUTEX_UNLOCK(m) pthread_mutex_unlock(m)
#endif

#ifdef _WIN32
#define PRISM_HAL_EXPORT __declspec(dllexport)
#else
#define PRISM_HAL_EXPORT __attribute__((visibility("default")))
#endif

#define MAX_CUDA_HANDLES 4096
#define MAX_CUDA_GRAPH_SLOTS 64
#define WDDM_MIN_RESERVE_BYTES (1536ull * 1024ull * 1024ull)
#define WDDM_SAFE_RATIO_NUM 88ull
#define WDDM_SAFE_RATIO_DEN 100ull
#define TCC_SAFE_RATIO_NUM 95ull
#define TCC_SAFE_RATIO_DEN 100ull
#define NVML_THROTTLE_THERMAL_MASK 0x00000000000000E8ull

typedef enum PrismCudaQuantPath {
    PRISM_CUDA_QUANT_W4_HADAMARD = 0,
    PRISM_CUDA_QUANT_W8_HADAMARD = 1,
    PRISM_CUDA_QUANT_FP8_E4M3 = 2,
    PRISM_CUDA_QUANT_NVFP4_E2M1 = 3,
    PRISM_CUDA_QUANT_FP8_UE8M0 = 4,
    PRISM_CUDA_QUANT_NVFP4_UE8M0 = 5
} PrismCudaQuantPath;

typedef enum PrismCudaGraphState {
    PRISM_CUDA_GRAPH_IDLE = 0,
    PRISM_CUDA_GRAPH_CAPTURING = 1,
    PRISM_CUDA_GRAPH_READY = 2,
    PRISM_CUDA_GRAPH_FAILED = 3
} PrismCudaGraphState;

typedef struct PrismCudaGraphSlot {
    uint64_t key;
    PrismCudaGraphState state;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    uint64_t replay_count;
    cudaError_t last_error;
} PrismCudaGraphSlot;

#include "cuda/cuda_loader.cuh"

static void* g_cuda_ptrs[MAX_CUDA_HANDLES] = {0};
static size_t g_cuda_sizes[MAX_CUDA_HANDLES] = {0};
static PrismMutex g_cuda_mutex = PRISM_MUTEX_INIT;
static PrismMutex g_exec_mutex = PRISM_MUTEX_INIT;

static cudaStream_t g_exec_stream = NULL;
static float* g_scratch_x = NULL;
static size_t g_scratch_x_cap = 0;
static float* g_scratch_y = NULL;
static size_t g_scratch_y_cap = 0;
static float* g_scratch_gate = NULL;
static float* g_scratch_up = NULL;
static float* g_scratch_act = NULL;
static size_t g_scratch_inter_cap = 0;
static void* g_scratch_w = NULL;
static size_t g_scratch_w_cap = 0;
static float* g_scratch_s = NULL;
static size_t g_scratch_s_cap = 0;
static CgCublasLtCache g_gemm_f32_lt_cache = {};
static void* g_gemm_lt_ws = NULL;
static size_t g_gemm_lt_ws_bytes = 0;
static int g_gemm_lt_ws_probed = 0;
static float* g_gemm_h_pinned = NULL;
static size_t g_gemm_h_pinned_cap = 0;

static int g_cached_sm = 0;

/* ----------------------------- Device Kernels ----------------------------- */

__device__ static __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 0x1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf((float)mant, -9);
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ static __forceinline__ float nvfp4_e2m1_to_f32(uint8_t nibble) {
    static const float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float mag = kLut[nibble & 0x7u];
    return (nibble & 0x8u) ? -mag : mag;
}

__device__ static __forceinline__ float warp_reduce_sum(float acc) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    return acc;
}

#include "prism_hal_cuda_kernels.cuh"
#include "cuda/cuda_ggml_kernels.cuh"
#include "cuda/cuda_fp8_nvfp4.cuh"

/* -------------------------- Device Probe & Health ------------------------- */

static int query_device_sm(int dev_id) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) return 0;
    return prop.major * 10 + prop.minor;
}

static int cuda_probe_device(PrismHalDeviceInfo* out_info) {
    if (!out_info) return -1;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -1;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        total_b = prop.totalGlobalMem;
        free_b = prop.totalGlobalMem;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_HAL_ABI_VERSION;
    out_info->backend_kind = PRISM_HAL_BACKEND_CUDA;
    out_info->total_memory_bytes = (uint64_t)total_b;
    out_info->available_memory_bytes = (uint64_t)free_b;

    int use_wddm_budget = 0;
#ifdef _WIN32
    int is_tcc = 0;
    (void)cudaDeviceGetAttribute(&is_tcc, cudaDevAttrTccDriver, 0);
    use_wddm_budget = (is_tcc == 0) ? 1 : 0;
#else
    use_wddm_budget = cg_is_wsl2_runtime();
#endif
    if (use_wddm_budget) {
        /* Windows WDDM / WSL2 dxg: reserve max(1536 MB, 8% total) and cap <= 88% total (~14.0GB on 16GB) */
        uint64_t wddm_reserve = ((uint64_t)total_b * 8ull) / 100ull;
        if (wddm_reserve < WDDM_MIN_RESERVE_BYTES) wddm_reserve = WDDM_MIN_RESERVE_BYTES;
        uint64_t after_reserve =
            ((uint64_t)free_b > wddm_reserve) ? ((uint64_t)free_b - wddm_reserve) : 0ull;
        uint64_t wddm_cap = ((uint64_t)total_b * WDDM_SAFE_RATIO_NUM) / WDDM_SAFE_RATIO_DEN;
        out_info->safe_mem_budget_bytes = (after_reserve < wddm_cap) ? after_reserve : wddm_cap;
    } else {
        out_info->safe_mem_budget_bytes = ((uint64_t)free_b * TCC_SAFE_RATIO_NUM) / TCC_SAFE_RATIO_DEN;
    }

    int sm = prop.major * 10 + prop.minor;
    g_cached_sm = sm;
    out_info->is_unified_memory = prop.integrated ? 1u : 0u;
    out_info->weight_layout_ver = 2u;
    out_info->supports_hw_fp8 = (sm >= 89) ? 1u : 0u;
    out_info->supports_hw_nvfp4 = (sm >= 120) ? 1u : 0u;
    out_info->supports_w4_kernel = 1u;
    out_info->supports_metal4_tensor_ops = 0u;
    out_info->supports_graph_capture = (sm >= 75) ? 1u : 0u;
    snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "sm_%d%d", prop.major, prop.minor);

    int mem_clk_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0) == cudaSuccess &&
        mem_clk_khz > 0 && bus_bits > 0) {
        out_info->est_bandwidth_gbps = 2.0 * (double)mem_clk_khz * ((double)bus_bits / 8.0) / 1e6;
    } else {
        out_info->est_bandwidth_gbps = (sm >= 120) ? 960.0 : ((sm >= 89) ? 504.0 : 300.0);
    }
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%.120s (CUDA)", prop.name);
    out_info->memory_domain_kind = prop.integrated
        ? PRISM_HAL_MEMORY_DOMAIN_UNIFIED_UMA
        : PRISM_HAL_MEMORY_DOMAIN_DEDICATED_VRAM;
    out_info->numa_node_id = 0u;
    memcpy(out_info->device_uuid, prop.uuid.bytes, 16);
    ensure_nvml_loaded();
    ensure_cublaslt_loaded();
    fprintf(stderr,
            "[prism_hal_cuda] device=%s arch=%s vram=%.1fGB safe_budget=%.1fGB nvml=%s cublasLt=%s\n",
            prop.name, out_info->arch_tag,
            (double)total_b / (1024.0 * 1024.0 * 1024.0),
            (double)out_info->safe_mem_budget_bytes / (1024.0 * 1024.0 * 1024.0),
            g_nvml.ready ? "ready" : "fallback",
            g_cublaslt.ready ? "ready(TensorCore)" : "fallback(dp4a)");
    return 0;
}

static int cuda_query_device_health(int32_t dev_id, HalDeviceHealth* out_health) {
    if (!out_health || dev_id < 0) return -1;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev_id >= count) return -1;

    memset(out_health, 0, sizeof(*out_health));
    out_health->healthy = 1u;

    int prev_dev = 0;
    int restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    cudaError_t set_err = cudaSetDevice(dev_id);
    if (set_err != cudaSuccess) {
        out_health->healthy = 0u;
        return 0;
    }

    size_t free_b = 0, total_b = 0;
    cudaError_t mem_err = cudaMemGetInfo(&free_b, &total_b);
    if (mem_err == cudaSuccess) {
        out_health->vram_total_bytes = (uint64_t)total_b;
        out_health->vram_used_bytes = (total_b >= free_b) ? (uint64_t)(total_b - free_b) : 0ull;
    } else if (mem_err == cudaErrorDevicesUnavailable || mem_err == cudaErrorIllegalAddress ||
               mem_err == cudaErrorLaunchFailure || mem_err == cudaErrorHardwareStackError) {
        out_health->healthy = 0u;
    }

    char pci_bus_id[32] = {0};
    int have_pci = (cudaDeviceGetPCIBusId(pci_bus_id, (int)sizeof(pci_bus_id), dev_id) == cudaSuccess);

    ensure_nvml_loaded();
    if (g_nvml.ready) {
        nvmlDevice_t nv_dev = NULL;
        nvmlReturn_t rc = -1;
        if (have_pci && g_nvml.by_pci) rc = g_nvml.by_pci(pci_bus_id, &nv_dev);
        if (rc != 0 && g_nvml.by_idx) rc = g_nvml.by_idx((unsigned int)dev_id, &nv_dev);
        if (rc == 0 && nv_dev) {
            unsigned int temp_c = 0;
            if (g_nvml.get_temp && g_nvml.get_temp(nv_dev, 0u, &temp_c) == 0) {
                out_health->temp_celsius = (float)temp_c;
                if (temp_c >= 87u) out_health->throttled = 1u;
            }
            unsigned long long reasons = 0;
            if (g_nvml.get_throttle && g_nvml.get_throttle(nv_dev, &reasons) == 0) {
                if ((reasons & NVML_THROTTLE_THERMAL_MASK) != 0ull) out_health->throttled = 1u;
            }
            unsigned long long ecc = 0;
            if (g_nvml.get_ecc && g_nvml.get_ecc(nv_dev, 1u, 0u, &ecc) == 0) {
                out_health->ecc_uncorrected_errors = (uint64_t)ecc;
                if (ecc > 0ull) out_health->healthy = 0u;
            }
            nvmlMemory_t nv_mem;
            if (out_health->vram_total_bytes == 0 && g_nvml.get_mem && g_nvml.get_mem(nv_dev, &nv_mem) == 0) {
                out_health->vram_total_bytes = (uint64_t)nv_mem.total;
                out_health->vram_used_bytes = (uint64_t)nv_mem.used;
            }
        }
    }

    if (restore_dev && prev_dev != dev_id) cudaSetDevice(prev_dev);
    return 0;
}

static int cuda_verify_tree_mask_support(HalVerifyMaskMode mode) {
    return (mode == HAL_VERIFY_MASK_NONE ||
            mode == HAL_VERIFY_MASK_CAUSAL ||
            mode == HAL_VERIFY_MASK_TREE) ? 1 : 0;
}

/* --------------------- Buffer Registry & Dispatch Entries ----------------- */

static uint64_t cuda_register_buffer(const void* data, size_t bytes) {
    if (!data || bytes == 0) return 0;
    void* d_ptr = NULL;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) return 0;
    if (cudaMemcpy(d_ptr, data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return 0;
    }
    PRISM_MUTEX_LOCK(&g_cuda_mutex);
    for (uint64_t i = 1; i < MAX_CUDA_HANDLES; ++i) {
        if (g_cuda_ptrs[i] == NULL) {
            g_cuda_ptrs[i] = d_ptr;
            g_cuda_sizes[i] = bytes;
            PRISM_MUTEX_UNLOCK(&g_cuda_mutex);
            return i;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_mutex);
    cudaFree(d_ptr);
    return 0;
}

static void cuda_unregister_buffer(uint64_t handle) {
    if (handle == 0 || handle >= MAX_CUDA_HANDLES) return;
    PRISM_MUTEX_LOCK(&g_cuda_mutex);
    void* d_ptr = g_cuda_ptrs[handle];
    g_cuda_ptrs[handle] = NULL;
    g_cuda_sizes[handle] = 0;
    PRISM_MUTEX_UNLOCK(&g_cuda_mutex);
    if (d_ptr) cudaFree(d_ptr);
}

static void* lookup_cuda_ptr_sized(uint64_t handle, size_t min_bytes) {
    if (handle == 0 || handle >= MAX_CUDA_HANDLES) return NULL;
    PRISM_MUTEX_LOCK(&g_cuda_mutex);
    void* ptr = (g_cuda_sizes[handle] >= min_bytes) ? g_cuda_ptrs[handle] : NULL;
    PRISM_MUTEX_UNLOCK(&g_cuda_mutex);
    return ptr;
}

static void* lookup_cuda_ptr_with_size(uint64_t handle, size_t* out_bytes) {
    if (handle == 0 || handle >= MAX_CUDA_HANDLES) return NULL;
    PRISM_MUTEX_LOCK(&g_cuda_mutex);
    void* ptr = g_cuda_ptrs[handle];
    if (out_bytes) *out_bytes = ptr ? g_cuda_sizes[handle] : 0u;
    PRISM_MUTEX_UNLOCK(&g_cuda_mutex);
    return ptr;
}

static void* lookup_cuda_ptr(uint64_t handle) {
    return lookup_cuda_ptr_sized(handle, 1u);
}

static int cuda_dispatch_resident_gemv(
    PrismCudaQuantPath path, size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, const void* d_w, const void* d_scales, float* y
) {
    if (!x || !d_w || !d_scales || !y || out_dim == 0 || in_dim == 0 || group_size == 0) {
        return -1;
    }
    int sm = g_cached_sm ? g_cached_sm : query_device_sm(0);
    g_cached_sm = sm;
    if ((path == PRISM_CUDA_QUANT_FP8_E4M3 || path == PRISM_CUDA_QUANT_FP8_UE8M0) && sm < 89) return -1;
    if ((path == PRISM_CUDA_QUANT_NVFP4_E2M1 || path == PRISM_CUDA_QUANT_NVFP4_UE8M0) && sm < 120) return -1;

    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    size_t x_bytes = in_dim * sizeof(float);
    size_t y_bytes = out_dim * sizeof(float);
    if (!stream || ensure_scratch_unlocked(x_bytes, y_bytes, 0) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return -1;
    }
    cudaError_t err = cudaMemcpyAsync(g_scratch_x, x, x_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        size_t groups = group_size > 0 ? (in_dim + group_size - 1u) / group_size : 1u;
        switch (path) {
            case PRISM_CUDA_QUANT_W4_HADAMARD:
                k_gemv_w4a32_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
                    out_dim, in_dim, group_size, groups, g_scratch_x,
                    (const uint8_t*)d_w, (const float*)d_scales, g_scratch_y);
                break;
            case PRISM_CUDA_QUANT_W8_HADAMARD:
                k_gemv_w8a32_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
                    out_dim, in_dim, group_size, groups, g_scratch_x,
                    (const int8_t*)d_w, (const float*)d_scales, g_scratch_y);
                break;
            case PRISM_CUDA_QUANT_FP8_E4M3:
                k_gemv_fp8_e4m3_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
                    out_dim, in_dim, group_size, groups, g_scratch_x,
                    (const uint8_t*)d_w, (const float*)d_scales, g_scratch_y);
                break;
            case PRISM_CUDA_QUANT_NVFP4_E2M1:
                k_gemv_nvfp4_e2m1_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
                    out_dim, in_dim, group_size, groups, g_scratch_x,
                    (const uint8_t*)d_w, (const float*)d_scales, g_scratch_y);
                break;
            case PRISM_CUDA_QUANT_FP8_UE8M0:
                k_gemv_fp8_ue8m0_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
                    out_dim, in_dim, group_size, groups, g_scratch_x,
                    (const uint8_t*)d_w, (const uint8_t*)d_scales, g_scratch_y);
                break;
            case PRISM_CUDA_QUANT_NVFP4_UE8M0:
                k_gemv_nvfp4_ue8m0_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
                    out_dim, in_dim, group_size, groups, g_scratch_x,
                    (const uint8_t*)d_w, (const uint8_t*)d_scales, g_scratch_y);
                break;
        }
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(y, g_scratch_y, y_bytes, cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream);
        }
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? 0 : -1;
}

static int cuda_dispatch_resident_fp8_or_nvfp4(
    int is_nvfp4, int force_ue8m0,
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_handle, uint64_t scales_handle, float* y
) {
    if (out_dim == 0 || in_dim == 0 || group_size == 0) return -1;
    size_t groups = (in_dim + group_size - 1u) / group_size;
    if (groups == 0 || out_dim > ((size_t)-1) / groups) return -1;
    size_t need_scales = out_dim * groups;
    size_t w_row = is_nvfp4 ? ((in_dim + 1u) >> 1) : in_dim;
    if (out_dim > ((size_t)-1) / w_row) return -1;
    const void* d_w = lookup_cuda_ptr_sized(w_handle, out_dim * w_row);
    size_t s_bytes = 0u;
    const void* d_s = lookup_cuda_ptr_with_size(scales_handle, &s_bytes);
    if (!d_w || !d_s || s_bytes < need_scales) return -1;
    int can_f32 = (need_scales <= ((size_t)-1) / sizeof(float)) && (s_bytes >= need_scales * sizeof(float));
    int use_ue8m0 = force_ue8m0 || !can_f32;
    PrismCudaQuantPath path = is_nvfp4
        ? (use_ue8m0 ? PRISM_CUDA_QUANT_NVFP4_UE8M0 : PRISM_CUDA_QUANT_NVFP4_E2M1)
        : (use_ue8m0 ? PRISM_CUDA_QUANT_FP8_UE8M0 : PRISM_CUDA_QUANT_FP8_E4M3);
    return cuda_dispatch_resident_gemv(path, out_dim, in_dim, group_size, x, d_w, d_s, y);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_dispatch_gemv_fp8(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_fp8_handle, uint64_t scales_handle, float* y
) {
    return cuda_dispatch_resident_fp8_or_nvfp4(0, 0, out_dim, in_dim, group_size, x, w_fp8_handle, scales_handle, y);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_dispatch_gemv_fp8_ue8m0(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_fp8_handle, uint64_t scales_handle, float* y
) {
    return cuda_dispatch_resident_fp8_or_nvfp4(0, 1, out_dim, in_dim, group_size, x, w_fp8_handle, scales_handle, y);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_dispatch_gemv_nvfp4(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_nvfp4_handle, uint64_t scales_handle, float* y
) {
    return cuda_dispatch_resident_fp8_or_nvfp4(1, 0, out_dim, in_dim, group_size, x, w_nvfp4_handle, scales_handle, y);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_dispatch_gemv_nvfp4_ue8m0(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_nvfp4_handle, uint64_t scales_handle, float* y
) {
    return cuda_dispatch_resident_fp8_or_nvfp4(1, 1, out_dim, in_dim, group_size, x, w_nvfp4_handle, scales_handle, y);
}

static int cuda_gemv_f32_resident(
    size_t out_dim, size_t in_dim, const float* x, uint64_t weight_handle, float* y
) {
    const float* d_w = (const float*)lookup_cuda_ptr(weight_handle);
    if (!d_w || !x || !y || out_dim == 0 || in_dim == 0) return -1;
    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    if (!stream || ensure_scratch_unlocked(in_dim * sizeof(float), out_dim * sizeof(float), 0) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return -1;
    }
    cudaError_t err = cudaMemcpyAsync(g_scratch_x, x, in_dim * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        k_gemv_f32_warp<<<(unsigned)out_dim, 32, 0, stream>>>(out_dim, in_dim, g_scratch_x, d_w, g_scratch_y);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(y, g_scratch_y, out_dim * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? 0 : -1;
}

static int cuda_gemv_w8a32_resident(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_handle, uint64_t scales_handle, float* y
) {
    const void* d_w = lookup_cuda_ptr(w_handle);
    const float* d_s = (const float*)lookup_cuda_ptr(scales_handle);
    if (!d_w || !d_s || group_size == 0) return -1;
    return cuda_dispatch_resident_gemv(
        PRISM_CUDA_QUANT_W8_HADAMARD, out_dim, in_dim, group_size, x, d_w, d_s, y);
}

static int cuda_gemv_w4a32_resident(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_q4_handle, uint64_t scales_handle, float* y
) {
    const void* d_w = lookup_cuda_ptr(w_q4_handle);
    const float* d_s = (const float*)lookup_cuda_ptr(scales_handle);
    if (!d_w || !d_s || group_size == 0) return -1;
    return cuda_dispatch_resident_gemv(
        PRISM_CUDA_QUANT_W4_HADAMARD, out_dim, in_dim, group_size, x, d_w, d_s, y);
}

static int cuda_gemv_w8a32(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, const int8_t* w_q8, const float* scales, float* y
) {
    if (!x || !w_q8 || !scales || !y || out_dim == 0 || in_dim == 0 || group_size == 0) return -1;
    size_t groups = (in_dim + group_size - 1u) / group_size;
    size_t w_bytes = out_dim * in_dim;
    size_t s_bytes = out_dim * groups * sizeof(float);
    size_t x_bytes = in_dim * sizeof(float);
    size_t y_bytes = out_dim * sizeof(float);
    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    if (!stream || ensure_scratch_unlocked(x_bytes, y_bytes, 0) != 0 ||
        ensure_host_call_scratch_unlocked(w_bytes, s_bytes) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return -1;
    }
    cudaError_t err = cudaMemcpyAsync(g_scratch_w, w_q8, w_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(g_scratch_s, scales, s_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(g_scratch_x, x, x_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        k_gemv_w8a32_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
            out_dim, in_dim, group_size, groups, g_scratch_x, (const int8_t*)g_scratch_w, g_scratch_s, g_scratch_y);
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaMemcpyAsync(y, g_scratch_y, y_bytes, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? 0 : -1;
}

static int cuda_gemv_w4a32(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, const uint8_t* w_q4_packed, const float* scales, float* y
) {
    if (!x || !w_q4_packed || !scales || !y || out_dim == 0 || in_dim == 0 || group_size == 0) return -1;
    size_t packed_bytes = out_dim * ((in_dim + 1u) >> 1);
    size_t groups = (in_dim + group_size - 1u) / group_size;
    size_t s_bytes = out_dim * groups * sizeof(float);
    size_t x_bytes = in_dim * sizeof(float);
    size_t y_bytes = out_dim * sizeof(float);
    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    if (!stream || ensure_scratch_unlocked(x_bytes, y_bytes, 0) != 0 ||
        ensure_host_call_scratch_unlocked(packed_bytes, s_bytes) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return -1;
    }
    cudaError_t err = cudaMemcpyAsync(g_scratch_w, w_q4_packed, packed_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(g_scratch_s, scales, s_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(g_scratch_x, x, x_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        k_gemv_w4a32_warp<<<(unsigned)out_dim, 32, 0, stream>>>(
            out_dim, in_dim, group_size, groups, g_scratch_x, (const uint8_t*)g_scratch_w, g_scratch_s, g_scratch_y);
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaMemcpyAsync(y, g_scratch_y, y_bytes, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? 0 : -1;
}

static int cuda_gemm_f32(
    size_t m, size_t n, size_t k, const float* a, const float* b, float* c, int trans_b
) {
    if (!a || !b || !c || m == 0 || n == 0 || k == 0) return -1;
    if (m > ((size_t)-1) / k || n > ((size_t)-1) / k || m > ((size_t)-1) / n) return -1;
    size_t mk = m * k;
    size_t nk = n * k;
    size_t mn = m * n;
    if (mk > ((size_t)-1) / sizeof(float) || nk > ((size_t)-1) / sizeof(float) ||
        mn > ((size_t)-1) / sizeof(float)) {
        return -1;
    }

    if (mk < 65536u && n <= 65535u / mk) {
        for (size_t r = 0; r < m; ++r) {
            const float* a_row = a + r * k;
            float* c_row = c + r * n;
            if (trans_b) {
                for (size_t col = 0; col < n; ++col) {
                    const float* b_row = b + col * k;
                    float acc = 0.0f;
                    size_t p = 0;
                    for (; p + 4u <= k; p += 4u) {
                        acc += a_row[p] * b_row[p] + a_row[p + 1u] * b_row[p + 1u]
                             + a_row[p + 2u] * b_row[p + 2u] + a_row[p + 3u] * b_row[p + 3u];
                    }
                    for (; p < k; ++p) acc += a_row[p] * b_row[p];
                    c_row[col] = acc;
                }
            } else {
                for (size_t col = 0; col < n; ++col) c_row[col] = 0.0f;
                for (size_t p = 0; p < k; ++p) {
                    float av = a_row[p];
                    const float* b_row = b + p * n;
                    for (size_t col = 0; col < n; ++col) {
                        c_row[col] += av * b_row[col];
                    }
                }
            }
        }
        return 0;
    }

    size_t a_bytes = mk * sizeof(float);
    size_t b_bytes = nk * sizeof(float);
    size_t c_bytes = mn * sizeof(float);
    ensure_cublaslt_loaded();
    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    if (!stream || ensure_scratch_unlocked(a_bytes, c_bytes, 0) != 0 ||
        ensure_host_call_scratch_unlocked(b_bytes, 0) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return -1;
    }

    const float* h_a_src = a;
    const float* h_b_src = b;
    float* h_c_dst = c;
    size_t total_stage = (a_bytes <= ((size_t)-1) - b_bytes && (a_bytes + b_bytes) <= ((size_t)-1) - c_bytes)
        ? (a_bytes + b_bytes + c_bytes) : ((size_t)-1);
    if (total_stage <= (32ull * 1024ull * 1024ull)) {
        if (!g_gemm_h_pinned || g_gemm_h_pinned_cap < total_stage) {
            size_t next_cap = (total_stage < 262144u) ? 262144u : total_stage;
            float* nb = NULL;
            if (cudaMallocHost((void**)&nb, next_cap) == cudaSuccess) {
                if (g_gemm_h_pinned) cudaFreeHost(g_gemm_h_pinned);
                g_gemm_h_pinned = nb;
                g_gemm_h_pinned_cap = next_cap;
            } else {
                (void)cudaGetLastError();
            }
        }
        if (g_gemm_h_pinned && g_gemm_h_pinned_cap >= total_stage) {
            float* p_a = g_gemm_h_pinned;
            float* p_b = p_a + mk;
            float* p_c = p_b + nk;
            memcpy(p_a, a, a_bytes);
            memcpy(p_b, b, b_bytes);
            h_a_src = p_a;
            h_b_src = p_b;
            h_c_dst = p_c;
        }
    }

    cudaError_t err = cudaMemcpyAsync(g_scratch_x, h_a_src, a_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(g_scratch_w, h_b_src, b_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        int lt_ok = 0;
        if (g_cublaslt.ready && m <= 0xFFFFFFFFu && n <= 0xFFFFFFFFu && k <= 0xFFFFFFFFu) {
            if (!g_gemm_lt_ws_probed) {
                g_gemm_lt_ws_probed = 1;
                size_t ws_req = 4ull * 1024ull * 1024ull;
                if (cudaMalloc(&g_gemm_lt_ws, ws_req) == cudaSuccess) {
                    g_gemm_lt_ws_bytes = ws_req;
                } else {
                    g_gemm_lt_ws = NULL;
                    g_gemm_lt_ws_bytes = 0;
                    (void)cudaGetLastError();
                }
            }
            const int lt_trans_a = trans_b ? PRISM_CUBLAS_OP_T : PRISM_CUBLAS_OP_N;
            const CgCublasLtCacheEntry* entry = cg_cublaslt_cache_get_ex(
                &g_gemm_f32_lt_cache,
                (uint32_t)n, (uint32_t)k, (uint32_t)m, (uint32_t)n,
                PRISM_CUDA_R_32F, PRISM_CUDA_R_32F, PRISM_CUBLAS_COMPUTE_32F,
                lt_trans_a, PRISM_CUBLAS_OP_N, g_gemm_lt_ws_bytes, NULL, NULL);
            if (entry) {
                float alpha = 1.0f;
                float beta = 0.0f;
                if (g_cublaslt.matmul(
                        g_cublaslt.handle, entry->op_desc,
                        &alpha,
                        g_scratch_w, entry->a_desc,
                        g_scratch_x, entry->b_desc,
                        &beta,
                        g_scratch_y, entry->c_desc,
                        g_scratch_y, entry->c_desc,
                        &entry->algo,
                        g_gemm_lt_ws, g_gemm_lt_ws_bytes,
                        stream) == 0) {
                    lt_ok = 1;
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        if (!lt_ok) {
            dim3 block(PRISM_GEMM_F32_TILE, PRISM_GEMM_F32_TILE);
            dim3 grid((unsigned)((n + PRISM_GEMM_F32_TILE - 1u) / PRISM_GEMM_F32_TILE),
                      (unsigned)((m + PRISM_GEMM_F32_TILE - 1u) / PRISM_GEMM_F32_TILE));
            k_gemm_f32<<<grid, block, 0, stream>>>(
                m, n, k, g_scratch_x, (const float*)g_scratch_w, g_scratch_y, trans_b);
            err = cudaGetLastError();
        }
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_c_dst, g_scratch_y, c_bytes, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err == cudaSuccess && h_c_dst != c) {
            memcpy(c, h_c_dst, c_bytes);
        }
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? 0 : -1;
}

static int cuda_swiglu_w8a32_fused(
    size_t hidden_dim, size_t inter_dim, size_t group_size, size_t wht_block_size,
    const float* x_rot, uint64_t gate_w, uint64_t gate_s,
    uint64_t up_w, uint64_t up_s, uint64_t down_w, uint64_t down_s, float* out
) {
    if (!x_rot || !out || hidden_dim == 0 || inter_dim == 0 || group_size == 0) return -1;
    const int8_t* d_gw = (const int8_t*)lookup_cuda_ptr(gate_w);
    const float* d_gs = (const float*)lookup_cuda_ptr(gate_s);
    const int8_t* d_uw = (const int8_t*)lookup_cuda_ptr(up_w);
    const float* d_us = (const float*)lookup_cuda_ptr(up_s);
    const int8_t* d_dw = (const int8_t*)lookup_cuda_ptr(down_w);
    const float* d_ds = (const float*)lookup_cuda_ptr(down_s);
    if (!d_gw || !d_gs || !d_uw || !d_us || !d_dw || !d_ds) return -1;

    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    size_t h_bytes = hidden_dim * sizeof(float);
    size_t i_bytes = inter_dim * sizeof(float);
    if (!stream || ensure_scratch_unlocked(h_bytes, h_bytes, i_bytes) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return -1;
    }
    cudaError_t err = cudaMemcpyAsync(g_scratch_x, x_rot, h_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        size_t g_in = (hidden_dim + group_size - 1u) / group_size;
        size_t g_inter = (inter_dim + group_size - 1u) / group_size;
        k_gemv_w8a32_warp<<<(unsigned)inter_dim, 32, 0, stream>>>(
            inter_dim, hidden_dim, group_size, g_in, g_scratch_x, d_gw, d_gs, g_scratch_gate);
        k_gemv_w8a32_warp<<<(unsigned)inter_dim, 32, 0, stream>>>(
            inter_dim, hidden_dim, group_size, g_in, g_scratch_x, d_uw, d_us, g_scratch_up);
        k_silu_mul_f32<<<(unsigned)((inter_dim + 255u) / 256u), 256, 0, stream>>>(
            inter_dim, g_scratch_gate, g_scratch_up, g_scratch_act);
        if (wht_block_size > 1 && (inter_dim % wht_block_size) == 0) {
            size_t n_blks = inter_dim / wht_block_size;
            k_wht_blk_f32<<<(unsigned)((n_blks + 63u) / 64u), 64, 0, stream>>>(
                inter_dim, wht_block_size, g_scratch_act);
        }
        k_gemv_w8a32_warp<<<(unsigned)hidden_dim, 32, 0, stream>>>(
            hidden_dim, inter_dim, group_size, g_inter, g_scratch_act, d_dw, d_ds, g_scratch_y);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(out, g_scratch_y, h_bytes, cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? 0 : -1;
}

static int cuda_profile_gemm_crossover(int32_t* out_m_cross, double* out_prefill_us_per_tok) {
    int sm = g_cached_sm ? g_cached_sm : query_device_sm(0);
    g_cached_sm = sm;
    if (out_m_cross) *out_m_cross = (sm >= 120) ? 16 : 32;
    if (out_prefill_us_per_tok) *out_prefill_us_per_tok = (sm >= 120) ? 6.5 : 14.0;
    return 0;
}

static void cuda_zero_memory(void* ptr, size_t len) {
    if (!ptr || len == 0) return;
    cudaPointerAttributes attr;
    memset(&attr, 0, sizeof(attr));
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err == cudaSuccess && (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
        if (cudaMemset(ptr, 0, len) == cudaSuccess) {
            (void)cudaDeviceSynchronize();
            return;
        }
    } else {
        (void)cudaGetLastError();
    }
    volatile unsigned char* p = (volatile unsigned char*)ptr;
    for (size_t i = 0; i < len; ++i) p[i] = 0;
}

/* --------------------- Dynamic NCCL & Self-Contained ExecPlan --------------------- */

typedef int prismNcclResult_t;
typedef struct ncclComm* prismNcclComm_t;
typedef struct PrismNcclUniqueId {
    char internal[128];
} PrismNcclUniqueId;

enum {
    PRISM_NCCL_SUM = 0,
    PRISM_NCCL_FLOAT32 = 7,
    PRISM_CUDA_MAX_UID_SLOTS = 64,
    PRISM_CUDA_MAX_COMM_SLOTS = 128,
    PRISM_CUDA_MAX_EXEC_PLANS = 256,
    PRISM_CUDA_EXEC_MAX_OPS = 65536u
};

typedef prismNcclResult_t (*NcclGetUniqueIdFn)(PrismNcclUniqueId*);
typedef prismNcclResult_t (*NcclCommInitRankFn)(prismNcclComm_t*, int, PrismNcclUniqueId, int);
typedef prismNcclResult_t (*NcclCommDestroyFn)(prismNcclComm_t);
typedef prismNcclResult_t (*NcclAllReduceFn)(const void*, void*, size_t, int, int, prismNcclComm_t, cudaStream_t);
typedef prismNcclResult_t (*NcclAllGatherFn)(const void*, void*, size_t, int, prismNcclComm_t, cudaStream_t);

static struct {
    int probed;
    int ready;
    NcclGetUniqueIdFn get_unique_id;
    NcclCommInitRankFn comm_init_rank;
    NcclCommDestroyFn comm_destroy;
    NcclAllReduceFn all_reduce;
    NcclAllGatherFn all_gather;
} g_nccl = {};

static PrismMutex g_nccl_mutex = PRISM_MUTEX_INIT;

typedef struct PrismCudaUidEntry {
    int used;
    uint8_t uid_16b[16];
    int has_nccl_uid;
    PrismNcclUniqueId nccl_uid;
} PrismCudaUidEntry;

typedef struct PrismCudaCommEntry {
    int used;
    uint64_t handle;
    int is_passthrough;
    int32_t nranks;
    int32_t rank;
    int32_t dev_id;
    prismNcclComm_t nccl_comm;
} PrismCudaCommEntry;

typedef struct PrismCudaExecPlanEntry {
    uint64_t handle;
    uint32_t num_ops;
    PrismExecOpDesc* ops;
} PrismCudaExecPlanEntry;

static PrismCudaUidEntry g_cuda_uids[PRISM_CUDA_MAX_UID_SLOTS];
static int g_cuda_uid_cursor = 0;
static PrismCudaCommEntry g_cuda_comms[PRISM_CUDA_MAX_COMM_SLOTS];
static PrismCudaExecPlanEntry* g_cuda_plans[PRISM_CUDA_MAX_EXEC_PLANS];
static uint64_t g_cuda_uid_seq = 1u;
static uint64_t g_cuda_next_comm_handle = 1u;
static uint64_t g_cuda_next_plan_handle = 1u;
static PrismMutex g_cuda_comm_mutex = PRISM_MUTEX_INIT;
static PrismMutex g_cuda_plan_mutex = PRISM_MUTEX_INIT;

static void ensure_nccl_loaded(void) {
    PRISM_MUTEX_LOCK(&g_nccl_mutex);
    if (g_nccl.probed) {
        PRISM_MUTEX_UNLOCK(&g_nccl_mutex);
        return;
    }
    g_nccl.probed = 1;
#ifdef _WIN32
    static const char* kNcclLibs[] = {"nccl64_2.dll", "nccl.dll"};
    HMODULE lib = NULL;
    for (int i = 0; i < 2 && !lib; ++i) {
        lib = LoadLibraryA(kNcclLibs[i]);
    }
    if (!lib) {
        PRISM_MUTEX_UNLOCK(&g_nccl_mutex);
        return;
    }
    #define PRISM_NCCL_SYM(name) (void*)GetProcAddress(lib, name)
#else
    static const char* kNcclLibs[] = {"libnccl.so.2", "libnccl.so"};
    void* lib = NULL;
    for (int i = 0; i < 2 && !lib; ++i) {
        lib = dlopen(kNcclLibs[i], RTLD_LAZY);
    }
    if (!lib) {
        PRISM_MUTEX_UNLOCK(&g_nccl_mutex);
        return;
    }
    #define PRISM_NCCL_SYM(name) dlsym(lib, name)
#endif
    g_nccl.get_unique_id = (NcclGetUniqueIdFn)PRISM_NCCL_SYM("ncclGetUniqueId");
    g_nccl.comm_init_rank = (NcclCommInitRankFn)PRISM_NCCL_SYM("ncclCommInitRank");
    g_nccl.comm_destroy = (NcclCommDestroyFn)PRISM_NCCL_SYM("ncclCommDestroy");
    g_nccl.all_reduce = (NcclAllReduceFn)PRISM_NCCL_SYM("ncclAllReduce");
    g_nccl.all_gather = (NcclAllGatherFn)PRISM_NCCL_SYM("ncclAllGather");
    #undef PRISM_NCCL_SYM
    if (g_nccl.get_unique_id && g_nccl.comm_init_rank && g_nccl.comm_destroy &&
        g_nccl.all_reduce && g_nccl.all_gather) {
        g_nccl.ready = 1;
    }
    PRISM_MUTEX_UNLOCK(&g_nccl_mutex);
}

static uint64_t cuda_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static int cuda_comm_generate_uid(uint8_t out_uid_16b[16]) {
    if (!out_uid_16b) return PRISM_HAL_ERR_INVALID;
    ensure_nccl_loaded();
    PrismNcclUniqueId nccl_uid;
    memset(&nccl_uid, 0, sizeof(nccl_uid));
    int has_nccl = 0;
    if (g_nccl.ready && g_nccl.get_unique_id(&nccl_uid) == 0) {
        has_nccl = 1;
    }
    PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
    uint64_t seq = g_cuda_uid_seq++;
    uint64_t w0 = cuda_splitmix64(seq ^ (uint64_t)(uintptr_t)out_uid_16b);
    uint64_t w1 = cuda_splitmix64(seq * 0xD6E8FEB86659FD93ull);
    for (int i = 0; i < 8; ++i) {
        out_uid_16b[i] = (uint8_t)((w0 >> ((7 - i) * 8)) & 0xFFu);
        out_uid_16b[8 + i] = (uint8_t)((w1 >> ((7 - i) * 8)) & 0xFFu);
    }
    out_uid_16b[6] = (uint8_t)((out_uid_16b[6] & 0x0Fu) | 0x40u);
    out_uid_16b[8] = (uint8_t)((out_uid_16b[8] & 0x3Fu) | 0x80u);
    int slot = g_cuda_uid_cursor;
    g_cuda_uid_cursor = (g_cuda_uid_cursor + 1) % PRISM_CUDA_MAX_UID_SLOTS;
    g_cuda_uids[slot].used = 1;
    memcpy(g_cuda_uids[slot].uid_16b, out_uid_16b, 16);
    g_cuda_uids[slot].has_nccl_uid = has_nccl;
    g_cuda_uids[slot].nccl_uid = nccl_uid;
    PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
    return PRISM_HAL_OK;
}

static int cuda_comm_init_rank(
    uint64_t* out_comm_handle,
    int32_t nranks,
    const uint8_t uid_16b[16],
    int32_t rank,
    int32_t dev_id
) {
    if (!out_comm_handle || !uid_16b || nranks < 1 || rank < 0 || rank >= nranks || dev_id < 0) {
        return PRISM_HAL_ERR_INVALID;
    }
    *out_comm_handle = 0u;
    if (nranks == 1) {
        PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
        int slot = -1;
        for (int i = 0; i < PRISM_CUDA_MAX_COMM_SLOTS; ++i) {
            if (!g_cuda_comms[i].used) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
            return PRISM_HAL_ERR_NOMEM;
        }
        uint64_t h = g_cuda_next_comm_handle++;
        if (h == 0u) h = g_cuda_next_comm_handle++;
        g_cuda_comms[slot].used = 1;
        g_cuda_comms[slot].handle = h;
        g_cuda_comms[slot].is_passthrough = 1;
        g_cuda_comms[slot].nranks = 1;
        g_cuda_comms[slot].rank = 0;
        g_cuda_comms[slot].dev_id = dev_id;
        g_cuda_comms[slot].nccl_comm = NULL;
        *out_comm_handle = h;
        PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
        return PRISM_HAL_OK;
    }

    ensure_nccl_loaded();
    if (!g_nccl.ready) {
        return PRISM_HAL_ERR_UNSUPPORTED;
    }

    PrismNcclUniqueId nccl_uid;
    memset(&nccl_uid, 0, sizeof(nccl_uid));
    int found_uid = 0;
    PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
    for (int i = 0; i < PRISM_CUDA_MAX_UID_SLOTS; ++i) {
        if (g_cuda_uids[i].used && g_cuda_uids[i].has_nccl_uid &&
            memcmp(g_cuda_uids[i].uid_16b, uid_16b, 16) == 0) {
            nccl_uid = g_cuda_uids[i].nccl_uid;
            found_uid = 1;
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
    if (!found_uid) return PRISM_HAL_ERR_INVALID;

    if (cudaSetDevice(dev_id) != cudaSuccess) return PRISM_HAL_ERR_COMM;
    prismNcclComm_t nccl_comm = NULL;
    if (g_nccl.comm_init_rank(&nccl_comm, nranks, nccl_uid, rank) != 0 || !nccl_comm) {
        return PRISM_HAL_ERR_COMM;
    }

    PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
    int slot = -1;
    for (int i = 0; i < PRISM_CUDA_MAX_COMM_SLOTS; ++i) {
        if (!g_cuda_comms[i].used) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
        (void)g_nccl.comm_destroy(nccl_comm);
        return PRISM_HAL_ERR_NOMEM;
    }
    uint64_t h = g_cuda_next_comm_handle++;
    if (h == 0u) h = g_cuda_next_comm_handle++;
    g_cuda_comms[slot].used = 1;
    g_cuda_comms[slot].handle = h;
    g_cuda_comms[slot].is_passthrough = 0;
    g_cuda_comms[slot].nranks = nranks;
    g_cuda_comms[slot].rank = rank;
    g_cuda_comms[slot].dev_id = dev_id;
    g_cuda_comms[slot].nccl_comm = nccl_comm;
    *out_comm_handle = h;
    PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
    return PRISM_HAL_OK;
}

static void cuda_comm_destroy(uint64_t comm_handle) {
    if (comm_handle == 0u) return;
    prismNcclComm_t to_destroy = NULL;
    PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
    for (int i = 0; i < PRISM_CUDA_MAX_COMM_SLOTS; ++i) {
        if (g_cuda_comms[i].used && g_cuda_comms[i].handle == comm_handle) {
            if (!g_cuda_comms[i].is_passthrough) {
                to_destroy = g_cuda_comms[i].nccl_comm;
            }
            memset(&g_cuda_comms[i], 0, sizeof(g_cuda_comms[i]));
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
    if (to_destroy && g_nccl.comm_destroy) {
        (void)g_nccl.comm_destroy(to_destroy);
    }
}

static int cuda_is_device_ptr(const void* ptr) {
    cudaPointerAttributes attr;
    memset(&attr, 0, sizeof(attr));
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) ? 1 : 0;
}

static int cuda_all_reduce_sum_f32(uint64_t comm_handle, float* inout, size_t len) {
    if (comm_handle == 0u || !inout || len == 0u) return PRISM_HAL_ERR_INVALID;
    PrismCudaCommEntry entry;
    memset(&entry, 0, sizeof(entry));
    int found = 0;
    PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
    for (int i = 0; i < PRISM_CUDA_MAX_COMM_SLOTS; ++i) {
        if (g_cuda_comms[i].used && g_cuda_comms[i].handle == comm_handle) {
            entry = g_cuda_comms[i];
            found = 1;
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
    if (!found) return PRISM_HAL_ERR_INVALID;
    if (entry.is_passthrough) return PRISM_HAL_OK;
    if (!g_nccl.ready || !entry.nccl_comm) return PRISM_HAL_ERR_UNSUPPORTED;

    if (cudaSetDevice(entry.dev_id) != cudaSuccess) return PRISM_HAL_ERR_COMM;
    size_t bytes = len * sizeof(float);
    if (cuda_is_device_ptr(inout)) {
        if (g_nccl.all_reduce(inout, inout, len, PRISM_NCCL_FLOAT32, PRISM_NCCL_SUM,
                entry.nccl_comm, NULL) != 0) {
            return PRISM_HAL_ERR_COMM;
        }
        return (cudaStreamSynchronize(NULL) == cudaSuccess) ? PRISM_HAL_OK : PRISM_HAL_ERR_COMM;
    }
    float* d_buf = NULL;
    if (cudaMalloc((void**)&d_buf, bytes) != cudaSuccess) return PRISM_HAL_ERR_NOMEM;
    int rc = PRISM_HAL_OK;
    if (cudaMemcpy(d_buf, inout, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        g_nccl.all_reduce(d_buf, d_buf, len, PRISM_NCCL_FLOAT32, PRISM_NCCL_SUM,
            entry.nccl_comm, NULL) != 0 ||
        cudaStreamSynchronize(NULL) != cudaSuccess ||
        cudaMemcpy(inout, d_buf, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = PRISM_HAL_ERR_COMM;
    }
    cudaFree(d_buf);
    return rc;
}

static int cuda_all_gather_f32(
    uint64_t comm_handle, const float* in_local, float* out_gathered, size_t local_len
) {
    if (comm_handle == 0u || !in_local || !out_gathered || local_len == 0u) {
        return PRISM_HAL_ERR_INVALID;
    }
    PrismCudaCommEntry entry;
    memset(&entry, 0, sizeof(entry));
    int found = 0;
    PRISM_MUTEX_LOCK(&g_cuda_comm_mutex);
    for (int i = 0; i < PRISM_CUDA_MAX_COMM_SLOTS; ++i) {
        if (g_cuda_comms[i].used && g_cuda_comms[i].handle == comm_handle) {
            entry = g_cuda_comms[i];
            found = 1;
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_comm_mutex);
    if (!found) return PRISM_HAL_ERR_INVALID;
    size_t in_bytes = local_len * sizeof(float);
    if (entry.is_passthrough) {
        if (out_gathered != in_local) {
            if (cuda_is_device_ptr(in_local) || cuda_is_device_ptr(out_gathered)) {
                return (cudaMemcpy(out_gathered, in_local, in_bytes, cudaMemcpyDefault) == cudaSuccess)
                    ? PRISM_HAL_OK : PRISM_HAL_ERR_COMM;
            }
            memcpy(out_gathered, in_local, in_bytes);
        }
        return PRISM_HAL_OK;
    }
    if (!g_nccl.ready || !entry.nccl_comm) return PRISM_HAL_ERR_UNSUPPORTED;
    if (cudaSetDevice(entry.dev_id) != cudaSuccess) return PRISM_HAL_ERR_COMM;
    size_t out_bytes = (size_t)entry.nranks * in_bytes;
    if (cuda_is_device_ptr(in_local) && cuda_is_device_ptr(out_gathered)) {
        if (g_nccl.all_gather(in_local, out_gathered, local_len, PRISM_NCCL_FLOAT32,
                entry.nccl_comm, NULL) != 0) {
            return PRISM_HAL_ERR_COMM;
        }
        return (cudaStreamSynchronize(NULL) == cudaSuccess) ? PRISM_HAL_OK : PRISM_HAL_ERR_COMM;
    }
    float* d_in = NULL;
    float* d_out = NULL;
    if (cudaMalloc((void**)&d_in, in_bytes) != cudaSuccess) return PRISM_HAL_ERR_NOMEM;
    if (cudaMalloc((void**)&d_out, out_bytes) != cudaSuccess) {
        cudaFree(d_in);
        return PRISM_HAL_ERR_NOMEM;
    }
    int rc = PRISM_HAL_OK;
    if (cudaMemcpy(d_in, in_local, in_bytes, cudaMemcpyDefault) != cudaSuccess ||
        g_nccl.all_gather(d_in, d_out, local_len, PRISM_NCCL_FLOAT32, entry.nccl_comm, NULL) != 0 ||
        cudaStreamSynchronize(NULL) != cudaSuccess ||
        cudaMemcpy(out_gathered, d_out, out_bytes, cudaMemcpyDefault) != cudaSuccess) {
        rc = PRISM_HAL_ERR_COMM;
    }
    cudaFree(d_in);
    cudaFree(d_out);
    return rc;
}

static int cuda_exec_plan_compile(const PrismExecPlanDesc* desc, uint64_t* out_plan_handle) {
    if (!desc || !out_plan_handle) return PRISM_HAL_ERR_INVALID;
    *out_plan_handle = 0u;
    if (desc->abi_version != PRISM_HAL_ABI_VERSION) return PRISM_HAL_ERR_ABI_MISMATCH;
    if (desc->num_ops == 0u || desc->num_ops > PRISM_CUDA_EXEC_MAX_OPS || !desc->ops) {
        return PRISM_HAL_ERR_INVALID;
    }
    for (uint32_t i = 0; i < desc->num_ops; ++i) {
        if (desc->ops[i].op_kind > (uint32_t)PRISM_EXEC_OP_MTP_DRAFT_STEP) {
            return PRISM_HAL_ERR_INVALID;
        }
    }
    PrismCudaExecPlanEntry* plan = (PrismCudaExecPlanEntry*)calloc(1u, sizeof(PrismCudaExecPlanEntry));
    if (!plan) return PRISM_HAL_ERR_NOMEM;
    plan->ops = (PrismExecOpDesc*)malloc((size_t)desc->num_ops * sizeof(PrismExecOpDesc));
    if (!plan->ops) {
        free(plan);
        return PRISM_HAL_ERR_NOMEM;
    }
    memcpy(plan->ops, desc->ops, (size_t)desc->num_ops * sizeof(PrismExecOpDesc));
    plan->num_ops = desc->num_ops;

    PRISM_MUTEX_LOCK(&g_cuda_plan_mutex);
    int slot = -1;
    for (int i = 0; i < PRISM_CUDA_MAX_EXEC_PLANS; ++i) {
        if (g_cuda_plans[i] == NULL) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        PRISM_MUTEX_UNLOCK(&g_cuda_plan_mutex);
        free(plan->ops);
        free(plan);
        return PRISM_HAL_ERR_NOMEM;
    }
    uint64_t h = g_cuda_next_plan_handle++;
    if (h == 0u) h = g_cuda_next_plan_handle++;
    plan->handle = h;
    g_cuda_plans[slot] = plan;
    *out_plan_handle = h;
    PRISM_MUTEX_UNLOCK(&g_cuda_plan_mutex);
    return PRISM_HAL_OK;
}

static int cuda_exec_seed_hidden_out(const PrismExecStepArgs* args, size_t total_elems, int* has_written_out) {
    if (!(*has_written_out) && args->hidden_in && args->hidden_in != args->hidden_out) {
        size_t bytes = total_elems * sizeof(float);
        if (cuda_is_device_ptr(args->hidden_in) || cuda_is_device_ptr(args->hidden_out)) {
            if (cudaMemcpy(args->hidden_out, args->hidden_in, bytes, cudaMemcpyDefault) != cudaSuccess) {
                return PRISM_HAL_ERR_RUNTIME;
            }
        } else {
            memcpy(args->hidden_out, args->hidden_in, bytes);
        }
        *has_written_out = 1;
    }
    return PRISM_HAL_OK;
}

static int cuda_exec_plan_run(uint64_t plan_handle, const PrismExecStepArgs* args) {
    if (plan_handle == 0u || !args || args->dim == 0u || args->token_count == 0u || !args->hidden_out) {
        return PRISM_HAL_ERR_INVALID;
    }
    if ((size_t)args->dim > ((size_t)-1) / (size_t)args->token_count) return PRISM_HAL_ERR_INVALID;
    size_t total_elems = (size_t)args->dim * (size_t)args->token_count;

    PrismExecOpDesc* ops_copy = NULL;
    uint32_t num_ops = 0u;
    PRISM_MUTEX_LOCK(&g_cuda_plan_mutex);
    for (int i = 0; i < PRISM_CUDA_MAX_EXEC_PLANS; ++i) {
        if (g_cuda_plans[i] && g_cuda_plans[i]->handle == plan_handle) {
            num_ops = g_cuda_plans[i]->num_ops;
            ops_copy = (PrismExecOpDesc*)malloc((size_t)num_ops * sizeof(PrismExecOpDesc));
            if (ops_copy) {
                memcpy(ops_copy, g_cuda_plans[i]->ops, (size_t)num_ops * sizeof(PrismExecOpDesc));
            }
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_plan_mutex);
    if (num_ops == 0u) return PRISM_HAL_ERR_INVALID;
    if (!ops_copy) return PRISM_HAL_ERR_NOMEM;

    if (args->out_ops_executed) *args->out_ops_executed = 0u;
    uint64_t executed = 0u;
    int has_written_out = 0;
    int rc = PRISM_HAL_OK;

    for (uint32_t i = 0; i < num_ops && rc == PRISM_HAL_OK; ++i) {
        const PrismExecOpDesc* op = &ops_copy[i];
        switch ((PrismExecOpKind)op->op_kind) {
            case PRISM_EXEC_OP_EMBED_LOOKUP:
                rc = cuda_exec_seed_hidden_out(args, total_elems, &has_written_out);
                if (rc == PRISM_HAL_OK) {
                    has_written_out = 1;
                    executed += 1u;
                }
                break;
            case PRISM_EXEC_OP_ALL_REDUCE_SUM:
                rc = cuda_exec_seed_hidden_out(args, total_elems, &has_written_out);
                if (rc == PRISM_HAL_OK) {
                    if (args->comm_handle != 0u) {
                        rc = cuda_all_reduce_sum_f32(args->comm_handle, args->hidden_out, total_elems);
                    } else if (op->param0 > 1u) {
                        rc = PRISM_HAL_ERR_COMM;
                    }
                }
                if (rc == PRISM_HAL_OK) executed += 1u;
                break;
            case PRISM_EXEC_OP_RMS_NORM:
            case PRISM_EXEC_OP_ACT_MUL_QUANT:
            case PRISM_EXEC_OP_HYPER_CONN_INJECT:
            case PRISM_EXEC_OP_LM_HEAD_LOGITS:
            case PRISM_EXEC_OP_HYPER_CONN_MIX:
            case PRISM_EXEC_OP_LINEAR_DISPATCH:
            case PRISM_EXEC_OP_ATTENTION_FULL:
            case PRISM_EXEC_OP_GDN_RECURRENT_STEP:
            case PRISM_EXEC_OP_MLA_ATTENTION_STEP:
            case PRISM_EXEC_OP_MAMBA2_SSM_STEP:
            case PRISM_EXEC_OP_PLE_LOOKUP_AND_GATE:
            case PRISM_EXEC_OP_MOE_EXPERT_CACHE_STEP:
            case PRISM_EXEC_OP_MTP_DRAFT_STEP:
                rc = PRISM_HAL_ERR_UNSUPPORTED;
                break;
            default:
                rc = PRISM_HAL_ERR_INVALID;
                break;
        }
    }
    if (args->out_ops_executed) *args->out_ops_executed = executed;
    free(ops_copy);
    return rc;
}

static void cuda_exec_plan_destroy(uint64_t plan_handle) {
    if (plan_handle == 0u) return;
    PRISM_MUTEX_LOCK(&g_cuda_plan_mutex);
    for (int i = 0; i < PRISM_CUDA_MAX_EXEC_PLANS; ++i) {
        if (g_cuda_plans[i] && g_cuda_plans[i]->handle == plan_handle) {
            free(g_cuda_plans[i]->ops);
            free(g_cuda_plans[i]);
            g_cuda_plans[i] = NULL;
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_plan_mutex);
}

static const PrismHalVTable g_cuda_vtable = {
    PRISM_HAL_ABI_VERSION,        /* abi_version */
    PRISM_HAL_BACKEND_CUDA,       /* backend_kind */
    cuda_probe_device,            /* probe_device */
    cuda_gemm_f32,                /* gemm_f32 */
    cuda_gemv_w8a32,              /* gemv_w8a32 */
    NULL,                         /* rmsnorm_f32 */
    NULL,                         /* layernorm_f32 */
    NULL,                         /* silu_mul_f32 */
    NULL,                         /* gelu_f32 */
    NULL,                         /* softmax_f32 */
    NULL,                         /* rope_f32 */
    NULL,                         /* wht_block_f32 */
    cuda_zero_memory,             /* zero_memory */
    cuda_register_buffer,         /* register_buffer */
    cuda_unregister_buffer,       /* unregister_buffer */
    cuda_gemv_f32_resident,       /* gemv_f32_resident */
    cuda_gemv_w8a32_resident,     /* gemv_w8a32_resident */
    cuda_swiglu_w8a32_fused,      /* swiglu_w8a32_fused */
    cuda_gemv_w4a32,              /* gemv_w4a32 */
    cuda_gemv_w4a32_resident,     /* gemv_w4a32_resident */
    NULL,                         /* rope_cached_f32 */
    cuda_profile_gemm_crossover,  /* profile_gemm_crossover */
    cuda_query_device_health,     /* query_device_health */
    cuda_verify_tree_mask_support,/* verify_tree_mask_support */
    cuda_comm_generate_uid,       /* comm_generate_uid */
    cuda_comm_init_rank,          /* comm_init_rank */
    cuda_comm_destroy,            /* comm_destroy */
    cuda_all_reduce_sum_f32,      /* all_reduce_sum_f32 */
    cuda_all_gather_f32,          /* all_gather_f32 */
    cuda_exec_plan_compile,       /* exec_plan_compile */
    cuda_exec_plan_run,           /* exec_plan_run */
    cuda_exec_plan_destroy        /* exec_plan_destroy */
};

#include "cuda/cuda_graph_runtime.cuh"
#include "cuda/cuda_encoder_graph.cuh"

extern "C" PRISM_HAL_EXPORT const PrismHalVTable* prism_hal_plugin_vtable(void) {
    return &g_cuda_vtable;
}

static PrismGpuGraphVTable g_cuda_graph_vtable_abi210;
static int g_cuda_graph_vtable_init = 0;

extern "C" PRISM_HAL_EXPORT const PrismGpuGraphVTable* prism_hal_graph_vtable(void) {
    PRISM_MUTEX_LOCK(&g_exec_mutex);
    if (!g_cuda_graph_vtable_init) {
        g_cuda_graph_vtable_abi210 = g_cuda_graph_vtable;
        g_cuda_graph_vtable_abi210.abi_version = PRISM_HAL_ABI_VERSION;
        g_cuda_graph_vtable_init = 1;
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return &g_cuda_graph_vtable_abi210;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_shadow_capture(uint64_t handle) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return m ? cg_state_shadow_op(m, 0) : -1;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_shadow_rollback(uint64_t handle) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return m ? cg_state_shadow_op(m, 1) : -1;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_cache_stats(
    uint64_t handle, uint64_t* out_hits, uint64_t* out_misses
) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || !m->h_moe_cache_stats) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (out_hits) *out_hits = m->h_moe_cache_stats[0];
    if (out_misses) *out_misses = m->h_moe_cache_stats[1];
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_verify_tokens(
    uint64_t handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    uint32_t* out_argmax
) {
    return cg_verify_tokens(handle, token_ids, num_tokens, start_pos, out_argmax);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_select_kv_slot(
    uint64_t model_handle,
    uint32_t slot_idx
) {
    return cg_select_kv_slot(model_handle, slot_idx);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_reset_kv_slot(
    uint64_t model_handle,
    uint32_t slot_idx,
    uint32_t secure_zero
) {
    return cg_reset_kv_slot(model_handle, slot_idx, secure_zero);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_verify_tree_tokens(
    uint64_t model_handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint64_t* tree_masks,
    uint32_t num_tokens,
    uint32_t base_pos,
    uint32_t* out_argmaxes,
    float* out_logits
) {
    return cg_verify_tree_tokens(
        model_handle, token_ids, positions, tree_masks,
        num_tokens, base_pos, out_argmaxes, out_logits);
}

extern "C" PRISM_HAL_EXPORT int prism_hal_gemv_ggml_resident(
    uint32_t kind,
    size_t out_dim,
    size_t in_dim,
    const float* x,
    uint64_t w_handle,
    float* y
) {
    if (!x || !y || out_dim == 0u || out_dim > 0xFFFFFFFFu || in_dim == 0u ||
        in_dim > 0xFFFFFFFFu || kind >= CG_GGML_COUNT) {
        return PRISM_HAL_ERR_INVALID;
    }
    size_t row_bytes = cg_ggml_row_bytes(kind, (uint32_t)in_dim);
    if (row_bytes == 0u || out_dim > ((size_t)-1) / row_bytes) return PRISM_HAL_ERR_INVALID;
    const void* d_w = lookup_cuda_ptr_sized(w_handle, out_dim * row_bytes);
    if (!d_w) return PRISM_HAL_ERR_INVALID;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    int iq_ok = cg_ensure_iq_tables_uploaded_unlocked();
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    if (!iq_ok) return PRISM_HAL_ERR_RUNTIME;
    size_t x_bytes = in_dim * sizeof(float);
    size_t y_bytes = out_dim * sizeof(float);
    PRISM_MUTEX_LOCK(&g_exec_mutex);
    cudaStream_t stream = active_stream_unlocked();
    if (!stream || ensure_scratch_unlocked(x_bytes, y_bytes, 0) != 0) {
        PRISM_MUTEX_UNLOCK(&g_exec_mutex);
        return PRISM_HAL_ERR_RUNTIME;
    }
    cudaError_t err = cudaMemcpyAsync(g_scratch_x, x, x_bytes, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        unsigned grid_x = (unsigned)(((uint64_t)out_dim + 3ull) / 4ull);
        ck_gemv_ggml_4w<<<grid_x, 128, 0, stream>>>(
            kind, g_scratch_x, (const uint8_t*)d_w, (const float*)NULL, g_scratch_y,
            (uint32_t)out_dim, (uint32_t)in_dim, row_bytes, 0u, 0u);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(y, g_scratch_y, y_bytes, cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream);
        }
    }
    PRISM_MUTEX_UNLOCK(&g_exec_mutex);
    return err == cudaSuccess ? PRISM_HAL_OK : PRISM_HAL_ERR_RUNTIME;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_forward_embed(
    uint64_t handle,
    const float* embed_f32,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    return cg_forward_embed(handle, embed_f32, pos, out_logits, out_argmax);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_forward_embed_mrope(
    uint64_t handle,
    const float* embed_f32,
    uint32_t pos,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1,
    float* out_logits,
    uint32_t* out_argmax
) {
    return cg_forward_embed_mrope(
        handle, embed_f32, pos, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1, out_logits, out_argmax);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_set_external_moe_provider(
    uint64_t model_handle,
    PrismExternalMoeFetchFn fetch_fn,
    PrismExternalMoeReleaseFn release_fn,
    void* user_ctx
) {
    return cg_set_external_moe_provider(model_handle, fetch_fn, release_fn, user_ctx);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_set_external_moe_provider_v2(
    uint64_t model_handle,
    const PrismExternalMoeProviderV2Desc* desc
) {
    return cg_set_external_moe_provider_v2(model_handle, desc);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_attach_qsa_layer(
    uint64_t model_handle,
    const PrismQsaLayerDesc* desc
) {
    return cg_attach_qsa_layer(model_handle, desc);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_forward_batch_tokens(
    PrismMetalGraphHandle handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint32_t* kv_slots,
    uint32_t num_tokens,
    const float* ple_tok_batch_opt,
    const PrismMetalSampleParams* sample_params_opt,
    float* out_logits_opt,
    uint32_t* out_tokens
) {
    return cg_forward_batch_tokens(
        handle, token_ids, positions, kv_slots, num_tokens,
        ple_tok_batch_opt, sample_params_opt, out_logits_opt, out_tokens);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_attach_ple_table(
    PrismMetalGraphHandle handle,
    const uint8_t* table_bytes,
    size_t table_byte_len,
    uint32_t num_rows,
    uint32_t ggml_type,
    float embed_scale
) {
    return cg_attach_ple_table(handle, table_bytes, table_byte_len, num_rows, ggml_type, embed_scale);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_attach_embed_ggml(
    PrismMetalGraphHandle handle,
    const uint8_t* raw_table,
    size_t raw_bytes,
    uint32_t ggml_type,
    uint32_t reuse_lm_head
) {
    return cg_attach_embed_ggml(handle, raw_table, raw_bytes, ggml_type, reuse_lm_head);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_submit_token_sampled(
    PrismMetalGraphHandle handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params
) {
    return cg_submit_token_sampled(handle, token_id, pos, params);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_await_token_sampled(
    PrismMetalGraphHandle handle,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    return cg_await_token_sampled(handle, out_token, out_nan_flag);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_cancel_pending_async(
    PrismMetalGraphHandle handle
) {
    return cg_cancel_pending_async(handle);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_configure_phase2(
    PrismMetalGraphHandle handle,
    const PrismPhase2Config* cfg,
    PrismPhase2Status* out_status_opt
) {
    return cg_configure_phase2(handle, cfg, out_status_opt);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_enable_paged_kv(
    PrismMetalGraphHandle handle,
    uint32_t block_size,
    uint32_t num_physical_blocks
) {
    return cg_enable_paged_kv(handle, block_size, num_physical_blocks);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_forward_varlen_batch(
    PrismMetalGraphHandle handle,
    const PrismVarlenBatchDesc* desc,
    float* out_logits_opt,
    uint32_t* out_tokens
) {
    return cg_forward_varlen_batch(handle, desc, out_logits_opt, out_tokens);
}

extern "C" PRISM_HAL_EXPORT const PrismEncoderGraphVTable* prism_hal_encoder_graph_vtable(void) {
    return &g_cuda_encoder_vtable;
}
