#ifndef PRISM_HAL_H
#define PRISM_HAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_HAL_ABI_VERSION 210u
#ifndef HAL_ABI_VERSION
#define HAL_ABI_VERSION PRISM_HAL_ABI_VERSION
#endif

#define PRISM_HAL_OK 0
#define PRISM_HAL_ERR_INVALID (-1)
#define PRISM_HAL_ERR_UNSUPPORTED (-2)
#define PRISM_HAL_ERR_NOMEM (-3)
#define PRISM_HAL_ERR_ABI_MISMATCH (-4)
#define PRISM_HAL_ERR_COMM (-5)
#define PRISM_HAL_ERR_RUNTIME (-6)

typedef enum PrismHalMemoryDomainKind {
    PRISM_HAL_MEMORY_DOMAIN_HOST_RAM = 0,
    PRISM_HAL_MEMORY_DOMAIN_DEDICATED_VRAM = 1,
    PRISM_HAL_MEMORY_DOMAIN_UNIFIED_UMA = 2
} PrismHalMemoryDomainKind;

typedef enum PrismExecOpKind {
    PRISM_EXEC_OP_EMBED_LOOKUP = 0,
    PRISM_EXEC_OP_RMS_NORM = 1,
    PRISM_EXEC_OP_LINEAR_DISPATCH = 2,
    PRISM_EXEC_OP_ATTENTION_FULL = 3,
    PRISM_EXEC_OP_GDN_RECURRENT_STEP = 4,
    PRISM_EXEC_OP_MLA_ATTENTION_STEP = 5,
    PRISM_EXEC_OP_MAMBA2_SSM_STEP = 6,
    PRISM_EXEC_OP_HYPER_CONN_MIX = 7,
    PRISM_EXEC_OP_HYPER_CONN_INJECT = 8,
    PRISM_EXEC_OP_PLE_LOOKUP_AND_GATE = 9,
    PRISM_EXEC_OP_ACT_MUL_QUANT = 10,
    PRISM_EXEC_OP_MOE_EXPERT_CACHE_STEP = 11,
    PRISM_EXEC_OP_ALL_REDUCE_SUM = 12,
    PRISM_EXEC_OP_LM_HEAD_LOGITS = 13,
    PRISM_EXEC_OP_MTP_DRAFT_STEP = 14
} PrismExecOpKind;

#define PRISM_EXEC_FLAG_UNIT_OFFSET (1u << 0)
#define PRISM_EXEC_FLAG_USE_GELU (1u << 1)
#define PRISM_EXEC_FLAG_VENDOR_GEMM (1u << 2)
#define PRISM_EXEC_FLAG_ZERO_COPY_MMAP (1u << 3)
#define PRISM_EXEC_FLAG_SHADOW_ROLLBACK (1u << 4)
#define PRISM_EXEC_FLAG_APPLY_SOFTMAX (1u << 5)

typedef enum PrismHalBackendKind {
    PRISM_HAL_BACKEND_CPU = 0,
    PRISM_HAL_BACKEND_METAL = 1,
    PRISM_HAL_BACKEND_CUDA = 2,
    PRISM_HAL_BACKEND_ROCM = 3,
    PRISM_HAL_BACKEND_CANN = 4,
    PRISM_HAL_BACKEND_VULKAN = 5
} PrismHalBackendKind;

typedef enum HalStateKind {
    HAL_STATE_GQA_PAGED = 0,
    HAL_STATE_SWA_RING = 1,
    HAL_STATE_LINEAR_RECUR = 2,
    HAL_STATE_MLA_LATENT = 3
} HalStateKind;

typedef enum HalVerifyMaskMode {
    HAL_VERIFY_MASK_NONE = 0,
    HAL_VERIFY_MASK_CAUSAL = 1,
    HAL_VERIFY_MASK_TREE = 2
} HalVerifyMaskMode;

#ifndef HAL_VERIFY_MASK_TREE_MASK
#define HAL_VERIFY_MASK_TREE_MASK HAL_VERIFY_MASK_TREE
#endif

/* Planar [3, total_tokens] M-RoPE coordinates (t, h, w); pure text has t == h == w. */
typedef struct HalPosition3D {
    const int32_t* position_ids_3d;
    int32_t total_tokens;
    uint32_t is_multimodal;
} HalPosition3D;

typedef struct HalDeviceHealth {
    float temp_celsius;
    uint32_t throttled;
    uint32_t healthy;
    uint32_t reserved;
    uint64_t ecc_uncorrected_errors;
    uint64_t vram_used_bytes;
    uint64_t vram_total_bytes;
} HalDeviceHealth;

typedef struct PrismHalDeviceInfo {
    uint32_t abi_version;
    uint32_t backend_kind;
    uint64_t total_memory_bytes;
    uint64_t available_memory_bytes;
    uint64_t safe_mem_budget_bytes;
    double est_bandwidth_gbps;
    uint32_t is_unified_memory;
    uint32_t weight_layout_ver;
    uint32_t supports_hw_fp8;
    uint32_t supports_hw_nvfp4;
    uint32_t supports_w4_kernel;
    uint32_t supports_metal4_tensor_ops;
    uint32_t supports_graph_capture;
    char arch_tag[32];
    char device_name[128];
    /* ABI 210: hardware memory controller domain, NUMA node, and 16-byte physical UUID */
    uint32_t memory_domain_kind;
    uint32_t numa_node_id;
    uint8_t device_uuid[16];
} PrismHalDeviceInfo;

typedef struct PrismExecOpDesc {
    uint32_t op_kind;
    uint32_t layer_idx;
    uint32_t flags;
    uint32_t reserved;
    uint64_t param0;
    uint64_t param1;
    uint64_t param2;
    uint64_t param3;
} PrismExecOpDesc;

typedef struct PrismExecPlanDesc {
    uint32_t abi_version;
    uint32_t num_layers;
    uint32_t gemm_crossover;
    uint32_t num_ops;
    const PrismExecOpDesc* ops;
} PrismExecPlanDesc;

typedef struct PrismExecStepArgs {
    const float* hidden_in;
    float* hidden_out;
    const float* norm_weight;
    const float* residual_buf;
    float* aux_buf;
    uint32_t dim;
    uint32_t token_count;
    float eps;
    uint32_t flags;
    uint64_t comm_handle;
    uint64_t* out_ops_executed;
} PrismExecStepArgs;

typedef struct PrismHalVTable {
    uint32_t abi_version;
    uint32_t backend_kind;
    int (*probe_device)(PrismHalDeviceInfo* out_info);
    /* C[m, n] = A[m, k] * (trans_b ? B[n, k]^T : B[k, n]) */
    int (*gemm_f32)(
        size_t m,
        size_t n,
        size_t k,
        const float* a,
        const float* b,
        float* c,
        int trans_b
    );
    /* y[out_dim] = dequant(w_q8[out_dim, in_dim], scales) * x[in_dim] */
    int (*gemv_w8a32)(
        size_t out_dim,
        size_t in_dim,
        size_t group_size,
        const float* x,
        const int8_t* w_q8,
        const float* scales,
        float* y
    );
    int (*rmsnorm_f32)(
        size_t n,
        const float* x,
        const float* weight,
        float eps,
        float* out
    );
    int (*layernorm_f32)(
        size_t n,
        const float* x,
        const float* weight,
        const float* bias,
        float eps,
        float* out
    );
    int (*silu_mul_f32)(
        size_t n,
        const float* gate,
        const float* up,
        float* out
    );
    int (*gelu_f32)(
        size_t n,
        const float* x,
        float* out
    );
    int (*softmax_f32)(
        size_t n,
        const float* x,
        float* out
    );
    int (*rope_f32)(
        size_t num_heads,
        size_t head_dim,
        size_t pos,
        float theta,
        float* qk
    );
    /* In-place orthogonal Walsh-Hadamard transform on power-of-two blocks */
    int (*wht_block_f32)(
        size_t n,
        size_t block_size,
        float* data
    );
    /* Volatile secure zeroing (cannot be optimized away) */
    void (*zero_memory)(void* ptr, size_t len);
    /* Optional persistent device buffer registration (0 = unsupported / host fallback) */
    uint64_t (*register_buffer)(const void* data, size_t bytes);
    void (*unregister_buffer)(uint64_t handle);
    /* Resident single-vector projections (m == 1 decode hot path) */
    int (*gemv_f32_resident)(
        size_t out_dim,
        size_t in_dim,
        const float* x,
        uint64_t weight_handle,
        float* y
    );
    int (*gemv_w8a32_resident)(
        size_t out_dim,
        size_t in_dim,
        size_t group_size,
        const float* x,
        uint64_t w_handle,
        uint64_t scales_handle,
        float* y
    );
    /* Single-CommandBuffer fused SwiGLU MLP block on GPU (gate + up -> silu_mul -> down) */
    int (*swiglu_w8a32_fused)(
        size_t hidden_dim,
        size_t inter_dim,
        size_t group_size,
        size_t wht_block_size,
        const float* x_rot,
        uint64_t gate_w,
        uint64_t gate_s,
        uint64_t up_w,
        uint64_t up_s,
        uint64_t down_w,
        uint64_t down_s,
        float* out
    );
    /* ABI 200: W4A32 grouped quantization GEMV (packed 2x signed int4 nibbles per byte, bias +8) */
    int (*gemv_w4a32)(
        size_t out_dim,
        size_t in_dim,
        size_t group_size,
        const float* x,
        const uint8_t* w_q4_packed,
        const float* scales,
        float* y
    );
    int (*gemv_w4a32_resident)(
        size_t out_dim,
        size_t in_dim,
        size_t group_size,
        const float* x,
        uint64_t w_q4_handle,
        uint64_t scales_handle,
        float* y
    );
    /* ABI 200: Precomputed cos/sin table RoPE with optional fused QK-Norm (unit_offset for Gemma 3/4) */
    int (*rope_cached_f32)(
        size_t num_heads,
        size_t head_dim,
        const float* cos_row,
        const float* sin_row,
        const float* optional_norm_gamma,
        float norm_eps,
        int norm_unit_offset,
        float* qk
    );
    /* ABI 200: Startup Auto-Profiler micro-benchmark for M_cross & prefill us/token */
    int (*profile_gemm_crossover)(
        int32_t* out_m_cross,
        double* out_prefill_us_per_tok
    );
    /* ABI 200 (Phase 2): Real-time device thermal, ECC, and memory health snapshot */
    int (*query_device_health)(
        int32_t dev_id,
        HalDeviceHealth* out_health
    );
    /* ABI 200 (Phase 2): Speculative verification mask mode support probe (1 = supported, 0 = no) */
    int (*verify_tree_mask_support)(
        HalVerifyMaskMode mode
    );
    /* ABI 210: Multi-GPU TP collective communication & flat ExecPlan interpreter */
    int (*comm_generate_uid)(uint8_t out_uid_16b[16]);
    int (*comm_init_rank)(
        uint64_t* out_comm_handle,
        int32_t nranks,
        const uint8_t uid_16b[16],
        int32_t rank,
        int32_t dev_id
    );
    void (*comm_destroy)(uint64_t comm_handle);
    int (*all_reduce_sum_f32)(uint64_t comm_handle, float* inout, size_t len);
    int (*all_gather_f32)(
        uint64_t comm_handle,
        const float* in_local,
        float* out_gathered,
        size_t local_len
    );
    int (*exec_plan_compile)(const PrismExecPlanDesc* desc, uint64_t* out_plan_handle);
    int (*exec_plan_run)(uint64_t plan_handle, const PrismExecStepArgs* args);
    void (*exec_plan_destroy)(uint64_t plan_handle);
} PrismHalVTable;

const PrismHalVTable* prism_hal_cpu_vtable(void);

#ifdef __APPLE__
const PrismHalVTable* prism_hal_metal_vtable(void);
uint64_t prism_hal_metal_register_nocopy(const void* page_aligned_ptr, size_t aligned_bytes);
#endif

int prism_hal_query_device_health(
    const PrismHalVTable* vtable,
    int32_t dev_id,
    HalDeviceHealth* out_health
);

int prism_hal_verify_tree_mask_support(
    const PrismHalVTable* vtable,
    HalVerifyMaskMode mode
);

/* Platform-agnostic ABI 210 ExecPlan runtime & host-shared TP collective helpers */
int prism_exec_plan_compile_with_vtable(
    const PrismHalVTable* vtable,
    const PrismExecPlanDesc* desc,
    uint64_t* out_plan_handle
);
int prism_exec_plan_run_common(uint64_t plan_handle, const PrismExecStepArgs* args);
void prism_exec_plan_destroy_common(uint64_t plan_handle);

int prism_hal_comm_generate_uid(uint8_t out_uid_16b[16]);
int prism_hal_comm_init_rank(
    uint64_t* out_comm_handle,
    int32_t nranks,
    const uint8_t uid_16b[16],
    int32_t rank,
    int32_t dev_id
);
void prism_hal_comm_destroy(uint64_t comm_handle);
int prism_hal_comm_all_reduce_sum_f32(uint64_t comm_handle, float* inout, size_t len);
int prism_hal_comm_all_gather_f32(
    uint64_t comm_handle,
    const float* in_local,
    float* out_gathered,
    size_t local_len
);

#ifdef __cplusplus
}
#endif

#include "prism_coproc.h"
#include "prism_async_storage.h"

#endif /* PRISM_HAL_H */
