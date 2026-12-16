#ifndef PRISM_COPROC_H
#define PRISM_COPROC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Phase 2D unified ABI 210 NPU/Coprocessor extension (accepts legacy ABI 200 plugins without optional shared-buf slots). */
#define PRISM_COPROC_ABI_VERSION 210u
#define PRISM_COPROC_ABI_VERSION_200 200u
#define PRISM_COPROC_MAX_BUCKETS 16u

typedef enum PrismCoprocBackendKind {
    PRISM_COPROC_BACKEND_APPLE_ANE = 0,
    PRISM_COPROC_BACKEND_INTEL_NPU = 1,
    PRISM_COPROC_BACKEND_AMD_XDNA = 2,
    PRISM_COPROC_BACKEND_QUALCOMM_QNN = 3,
    PRISM_COPROC_BACKEND_ARM_EDGE_NPU = 4,
    PRISM_COPROC_BACKEND_RISCV_NPU = 5,
    PRISM_COPROC_BACKEND_WINDOWS_ML = 6
} PrismCoprocBackendKind;

/*
 * Legal static-graph NPU workload kinds (D2):
 * NPUs operate strictly on fixed weights and enumerable static token buckets.
 * Dynamic MoE expert routing is explicitly forbidden on NPU coprocessors.
 */
typedef enum PrismCoprocWorkloadKind {
    PRISM_COPROC_WORKLOAD_EMBEDDING = 0,
    PRISM_COPROC_WORKLOAD_RERANKER = 1,
    PRISM_COPROC_WORKLOAD_VISION_ENCODER = 2,
    PRISM_COPROC_WORKLOAD_DRAFT_HEAD = 3,
    PRISM_COPROC_WORKLOAD_DENSE_PREFILL_BUCKET = 4,
    PRISM_COPROC_WORKLOAD_DYNAMIC_MOE_ROUTING = 0x7FFFFFFFu
} PrismCoprocWorkloadKind;

typedef enum PrismCoprocQuantMask {
    PRISM_COPROC_QUANT_FP16 = 1u << 0,
    PRISM_COPROC_QUANT_INT8 = 1u << 1,
    PRISM_COPROC_QUANT_INT4 = 1u << 2,
    PRISM_COPROC_QUANT_BLOCK_FP16 = 1u << 3,
    PRISM_COPROC_QUANT_BF16 = 1u << 4
} PrismCoprocQuantMask;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static inline int prism_coproc_workload_is_allowed(uint32_t workload_kind) {
    return (workload_kind <= (uint32_t)PRISM_COPROC_WORKLOAD_DENSE_PREFILL_BUCKET) ? 1 : 0;
}

typedef struct PrismCoprocCaps {
    uint32_t abi_version;
    uint32_t backend_kind;
    float peak_tops_int8;
    float peak_tflops_fp16;
    uint64_t shared_mem_budget_bytes;
    uint32_t supports_zero_copy_shared_buf;
    uint32_t supports_async_events;
    uint32_t supported_quant_mask;
    uint32_t num_buckets;
    uint32_t bucket_m_shapes[PRISM_COPROC_MAX_BUCKETS];
    uint32_t numa_node;
    uint32_t reserved;
    char device_name[128];
    char driver_version[64];
} PrismCoprocCaps;

typedef struct PrismCoprocCompileDesc {
    uint32_t workload_kind; /* PrismCoprocWorkloadKind (D2 forbids dynamic MoE) */
    uint32_t bucket_m;      /* Static batch/token bucket (e.g. 1, 4, 16, 64, 256, 512) */
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t quant_bits;    /* 4, 8, or 16 */
    uint32_t reserved;
    const void* weight_blob;
    size_t weight_bytes;
    const char* cache_dir;  /* nullable persistent compiled graph cache path */
} PrismCoprocCompileDesc;

typedef struct PrismCoprocSubmitDesc {
    uint64_t graph_handle;
    uint32_t workload_kind;
    uint32_t bucket_m;
    const void* input_ptr;
    size_t input_bytes;
    void* output_ptr;
    size_t output_bytes;
    uint64_t wait_event_handle; /* 0 = immediate */
    uint64_t* out_signal_event; /* nullable */
} PrismCoprocSubmitDesc;

typedef struct PrismCoprocVTable {
    uint32_t abi_version;
    uint32_t backend_kind;
    int (*probe)(PrismCoprocCaps* out_caps);
    int (*compile_static_bucket)(
        const PrismCoprocCompileDesc* desc,
        uint64_t* out_graph_handle
    );
    int (*submit_async)(const PrismCoprocSubmitDesc* desc);
    int (*await_event)(uint64_t event_handle, uint64_t timeout_ns);
    void (*destroy_graph)(uint64_t graph_handle);
    /* ABI 210 optional zero-copy shared buffer hooks (NULL if unsupported; absent in ABI 200 vtables) */
    int (*register_shared_buffer)(
        const void* host_ptr,
        size_t bytes,
        uint64_t* out_shared_handle
    );
    void (*unregister_shared_buffer)(uint64_t shared_handle);
} PrismCoprocVTable;

/* Symbol name exported by dynamic NPU plugins: "prism_coproc_plugin_vtable" */
typedef const PrismCoprocVTable* (*PrismCoprocPluginVTableFn)(void);

#ifdef __cplusplus
}
#endif

#endif /* PRISM_COPROC_H */
