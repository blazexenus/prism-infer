/*
 * Full-Platform Fallback GPU HAL Backend: `prism_hal_vulkan` (ABI 210).
 *
 * Zero compile-time Vulkan SDK dependency; dynamically loads `libvulkan.so.1` (Linux) or
 * `vulkan-1.dll` (Windows) at runtime, validates embedded SPIR-V 1.3 compute modules,
 * probes 64-bit BDA / VK_KHR_cooperative_matrix / VK_KHR_shader_integer_dot_product,
 * reads physical `deviceUUID[16]` for CUDA/Vulkan deduplication, chunks large submissions
 * to avoid Windows WDDM 2s TDR, and strictly blocks MoltenVK on macOS.
 *
 * Standalone plugin compile example (Linux):
 *   cc -O3 -std=c11 -shared -fPIC -DPRISM_VULKAN_BUILD_PLUGIN=1 -Icsrc \
 *     csrc/vulkan/prism_hal_vulkan.c csrc/prism_exec_runtime.c -ldl -lm -lpthread -o libprism_hal_vulkan.so
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "../prism_hal.h"
#include "../prism_ggml_iq_tables.h"
#include "vulkan_loader.h"
#include "vulkan_sync.h"
#include "vulkan_spirv_shaders.h"
#include "vulkan_graph_gemm_shaders.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__LP64__) || defined(_WIN64)
_Static_assert(sizeof(VkPhysicalDeviceLimits) == 504u, "VkPhysicalDeviceLimits ABI size");
_Static_assert(sizeof(VkPhysicalDeviceProperties) == 824u, "VkPhysicalDeviceProperties ABI size");
#endif

#define PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS 256u
#define PRISM_VULKAN_GEMV_MAX_DISPATCH_ROWS 16384u
#define PRISM_VULKAN_GEMV_MAX_SUBMIT_ROWS 262144u
#define PRISM_VK_MAX_BUFFERS 4096u
#define PRISM_VK_SCRATCH_COUNT 4u
#define PRISM_VK_WEIGHT_CACHE_SLOTS 512u
#define PRISM_VK_STAGING_MAX_BYTES (32u * 1024u * 1024u)
#define PRISM_VK_WEIGHT_KIND_W8 1u
#define PRISM_VK_WEIGHT_KIND_W4 2u
#define PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT 0x00001000u
#define PRISM_VK_ACCESS_TRANSFER_WRITE_BIT 0x00001000u
#define PRISM_VK_PIPELINE_RMSNORM 0u
#define PRISM_VK_PIPELINE_SILU 1u
#define PRISM_VK_PIPELINE_GEMV 2u
#define PRISM_VK_PIPELINE_WHT 3u
#define PRISM_VK_PIPELINE_COUNT 4u
#define PRISM_VK_QPIPE_GEMV_W8 0u
#define PRISM_VK_QPIPE_GEMV_W4 1u
#define PRISM_VK_QPIPE_COUNT 2u
#define PRISM_VK_GGML_PIPE_STD 0u
#define PRISM_VK_GGML_PIPE_K   1u
#define PRISM_VK_GGML_PIPE_IQ  2u
#define PRISM_VK_GGML_PIPE_COUNT 3u
#define PRISM_VK_GGML_KIND_COUNT 25u

_Static_assert(PRISM_VK_GGML_PIPE_COUNT == PRISM_SPIRV_GGML_MODULE_COUNT, "GGML SPIR-V count mismatch");

typedef struct PrismVkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} PrismVkBufferCopy;

typedef void (PRISM_VKAPI_PTR* PFN_prism_vkCmdCopyBuffer)(
    VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const PrismVkBufferCopy*);

typedef struct VkBufSlot {
    uint64_t handle;
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint64_t bda_addr;
    size_t byte_len;
    void* mapped;
} VkBufSlot;

typedef struct VkWeightCacheEntry {
    int valid;
    uint32_t kind;
    uintptr_t w_ptr;
    uintptr_t scales_ptr;
    size_t out_dim;
    size_t in_dim;
    size_t group_size;
    uint64_t w_hash;
    uint64_t s_hash;
    uint64_t w_handle;
    uint64_t scales_handle;
    size_t total_vram_bytes;
    uint64_t last_used_seq;
} VkWeightCacheEntry;

typedef struct VkState {
    int attempted;
    int ready;
    int last_err;
    PrismVkLoader api;
    PFN_prism_vkCmdCopyBuffer cmd_copy_buffer;
    VkInstance instance;
    VkPhysicalDevice phys_dev;
    VkDevice device;
    uint32_t queue_family_idx;
    uint32_t max_workgroup_count_x;
    VkQueue queue;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence fence;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipe_layout;
    VkDescriptorPool desc_pool;
    VkDescriptorSet desc_set;
    VkPipeline pipelines[PRISM_VK_PIPELINE_COUNT];
    VkDescriptorSetLayout dsl_q;
    VkPipelineLayout pipe_layout_q;
    VkDescriptorSet desc_set_q;
    VkPipeline q_pipelines[PRISM_VK_QPIPE_COUNT];
    VkPipeline ggml_pipelines[PRISM_VK_GGML_PIPE_COUNT];
    VkPipeline sgemm_tiled_pipe;
    VkPipeline sgemm_coopmat_pipe;
    PrismVkGemmRuntimeCaps gemm_caps;
    uint64_t iq_table_handle;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkBufSlot buffers[PRISM_VK_MAX_BUFFERS];
    uint64_t next_buf_handle;
    uint64_t scratch_handles[PRISM_VK_SCRATCH_COUNT];
    size_t scratch_caps[PRISM_VK_SCRATCH_COUNT];
    VkBuffer staging_buf;
    VkDeviceMemory staging_mem;
    void* staging_mapped;
    size_t staging_cap;
    VkWeightCacheEntry weight_cache[PRISM_VK_WEIGHT_CACHE_SLOTS];
    size_t weight_cache_count;
    size_t weight_cache_bytes;
    size_t weight_cache_budget;
    uint64_t weight_cache_seq;
    PrismVulkanProbeCaps caps;
} VkState;

static VkState g_vk;
const PrismHalVTable* prism_hal_vulkan_vtable(void);
static uint64_t vk_alloc_buf_ex_unlocked(size_t bytes, const void* init_data, int prefer_device_local);

static void vk_destroy_runtime_objects_unlocked(void) {
    if (g_vk.device == VK_NULL_HANDLE) return;
    if (g_vk.staging_buf != VK_NULL_HANDLE) {
        if (g_vk.staging_mapped && g_vk.api.unmap_memory) {
            g_vk.api.unmap_memory(g_vk.device, g_vk.staging_mem);
        }
        if (g_vk.api.destroy_buffer) g_vk.api.destroy_buffer(g_vk.device, g_vk.staging_buf, NULL);
        if (g_vk.staging_mem != VK_NULL_HANDLE && g_vk.api.free_memory) {
            g_vk.api.free_memory(g_vk.device, g_vk.staging_mem, NULL);
        }
        g_vk.staging_buf = VK_NULL_HANDLE;
        g_vk.staging_mem = VK_NULL_HANDLE;
        g_vk.staging_mapped = NULL;
        g_vk.staging_cap = 0u;
    }
    if (g_vk.fence != VK_NULL_HANDLE && g_vk.api.destroy_fence) {
        g_vk.api.destroy_fence(g_vk.device, g_vk.fence, NULL);
        g_vk.fence = VK_NULL_HANDLE;
    }
    if (g_vk.cmd_pool != VK_NULL_HANDLE && g_vk.api.destroy_command_pool) {
        g_vk.api.destroy_command_pool(g_vk.device, g_vk.cmd_pool, NULL);
        g_vk.cmd_pool = VK_NULL_HANDLE;
        g_vk.cmd_buf = NULL;
    }
    if (g_vk.desc_pool != VK_NULL_HANDLE && g_vk.api.destroy_descriptor_pool) {
        g_vk.api.destroy_descriptor_pool(g_vk.device, g_vk.desc_pool, NULL);
        g_vk.desc_pool = VK_NULL_HANDLE;
        g_vk.desc_set = VK_NULL_HANDLE;
        g_vk.desc_set_q = VK_NULL_HANDLE;
    }
    if (g_vk.api.destroy_pipeline) {
        for (size_t i = 0u; i < PRISM_VK_PIPELINE_COUNT; ++i) {
            if (g_vk.pipelines[i] != VK_NULL_HANDLE) {
                g_vk.api.destroy_pipeline(g_vk.device, g_vk.pipelines[i], NULL);
                g_vk.pipelines[i] = VK_NULL_HANDLE;
            }
        }
        for (size_t i = 0u; i < PRISM_VK_QPIPE_COUNT; ++i) {
            if (g_vk.q_pipelines[i] != VK_NULL_HANDLE) {
                g_vk.api.destroy_pipeline(g_vk.device, g_vk.q_pipelines[i], NULL);
                g_vk.q_pipelines[i] = VK_NULL_HANDLE;
            }
        }
        for (size_t i = 0u; i < PRISM_VK_GGML_PIPE_COUNT; ++i) {
            if (g_vk.ggml_pipelines[i] != VK_NULL_HANDLE) {
                g_vk.api.destroy_pipeline(g_vk.device, g_vk.ggml_pipelines[i], NULL);
                g_vk.ggml_pipelines[i] = VK_NULL_HANDLE;
            }
        }
        if (g_vk.sgemm_tiled_pipe != VK_NULL_HANDLE) {
            g_vk.api.destroy_pipeline(g_vk.device, g_vk.sgemm_tiled_pipe, NULL);
            g_vk.sgemm_tiled_pipe = VK_NULL_HANDLE;
        }
        if (g_vk.sgemm_coopmat_pipe != VK_NULL_HANDLE) {
            g_vk.api.destroy_pipeline(g_vk.device, g_vk.sgemm_coopmat_pipe, NULL);
            g_vk.sgemm_coopmat_pipe = VK_NULL_HANDLE;
        }
    }
    if (g_vk.pipe_layout != VK_NULL_HANDLE && g_vk.api.destroy_pipeline_layout) {
        g_vk.api.destroy_pipeline_layout(g_vk.device, g_vk.pipe_layout, NULL);
        g_vk.pipe_layout = VK_NULL_HANDLE;
    }
    if (g_vk.dsl != VK_NULL_HANDLE && g_vk.api.destroy_descriptor_set_layout) {
        g_vk.api.destroy_descriptor_set_layout(g_vk.device, g_vk.dsl, NULL);
        g_vk.dsl = VK_NULL_HANDLE;
    }
    if (g_vk.pipe_layout_q != VK_NULL_HANDLE && g_vk.api.destroy_pipeline_layout) {
        g_vk.api.destroy_pipeline_layout(g_vk.device, g_vk.pipe_layout_q, NULL);
        g_vk.pipe_layout_q = VK_NULL_HANDLE;
    }
    if (g_vk.dsl_q != VK_NULL_HANDLE && g_vk.api.destroy_descriptor_set_layout) {
        g_vk.api.destroy_descriptor_set_layout(g_vk.device, g_vk.dsl_q, NULL);
        g_vk.dsl_q = VK_NULL_HANDLE;
    }
}

static uint32_t vk_find_mem_type(uint32_t type_bits, VkFlags req_flags, VkFlags opt_flags) {
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        VkFlags target = (pass == 0u) ? (req_flags | opt_flags) : req_flags;
        for (uint32_t i = 0u; i < g_vk.mem_props.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
            if ((type_bits & (1u << i)) != 0u &&
                (g_vk.mem_props.memoryTypes[i].propertyFlags & target) == target) {
                return i;
            }
        }
    }
    return UINT32_MAX;
}

static int vk_create_compute_pipeline_unlocked(
    const PrismSpirvModuleDesc* mod, VkPipelineLayout layout, VkPipeline* out_pipe
) {
    if (!mod || prism_spirv_validate_module_desc(mod) != 0) return -1;
    VkShaderModuleCreateInfo sm_ci = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0u,
        mod->word_count * sizeof(uint32_t), mod->words
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    if (g_vk.api.create_shader_module(g_vk.device, &sm_ci, NULL, &sm) != VK_SUCCESS) return -1;
    VkComputePipelineCreateInfo cp_ci = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0u,
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0u,
          VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL },
        layout, VK_NULL_HANDLE, -1
    };
    int32_t rc = g_vk.api.create_compute_pipelines(
        g_vk.device, VK_NULL_HANDLE, 1u, &cp_ci, NULL, out_pipe);
    g_vk.api.destroy_shader_module(g_vk.device, sm, NULL);
    return (rc == VK_SUCCESS) ? 0 : -1;
}

static int vk_build_pipelines_unlocked(void) {
    VkDescriptorSetLayoutBinding bindings[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0u, 3u, bindings
    };
    VkPushConstantRange pc_range = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u };
    VkPipelineLayoutCreateInfo pl_ci = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0u, 1u, &g_vk.dsl, 1u, &pc_range
    };
    if (g_vk.api.create_descriptor_set_layout(g_vk.device, &dsl_ci, NULL, &g_vk.dsl) != VK_SUCCESS ||
        g_vk.api.create_pipeline_layout(g_vk.device, &pl_ci, NULL, &g_vk.pipe_layout) != VK_SUCCESS) {
        return -1;
    }

    VkDescriptorSetLayoutCreateInfo dsl_q_ci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0u, 4u, bindings
    };
    VkPushConstantRange pc_q_range = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u };
    VkPipelineLayoutCreateInfo pl_q_ci = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0u, 1u, &g_vk.dsl_q, 1u, &pc_q_range
    };
    if (g_vk.api.create_descriptor_set_layout(g_vk.device, &dsl_q_ci, NULL, &g_vk.dsl_q) != VK_SUCCESS ||
        g_vk.api.create_pipeline_layout(g_vk.device, &pl_q_ci, NULL, &g_vk.pipe_layout_q) != VK_SUCCESS) {
        return -1;
    }

    for (size_t i = 0u; i < PRISM_VK_PIPELINE_COUNT; ++i) {
        if (vk_create_compute_pipeline_unlocked(
                &kPrismSpirvModules[i], g_vk.pipe_layout, &g_vk.pipelines[i]) != 0) {
            return -1;
        }
    }
    for (size_t i = 0u; i < PRISM_VK_QPIPE_COUNT; ++i) {
        if (vk_create_compute_pipeline_unlocked(
                &kPrismSpirvQuantModules[i], g_vk.pipe_layout_q, &g_vk.q_pipelines[i]) != 0) {
            return -1;
        }
    }
    for (size_t i = 0u; i < PRISM_VK_GGML_PIPE_COUNT; ++i) {
        if (vk_create_compute_pipeline_unlocked(
                &kPrismSpirvGgmlModules[i], g_vk.pipe_layout_q, &g_vk.ggml_pipelines[i]) != 0) {
            return -1;
        }
    }
    g_vk.sgemm_tiled_pipe = VK_NULL_HANDLE;
    g_vk.sgemm_coopmat_pipe = VK_NULL_HANDLE;
    if (prism_vk_gemm_limits_supported(&g_vk.gemm_caps) &&
        prism_vk_validate_gemm_spirv_module(&kPrismSpirvGraphGemmModules[0]) == 0 &&
        vk_create_compute_pipeline_unlocked(
            &kPrismSpirvGraphGemmModules[0], g_vk.pipe_layout_q, &g_vk.sgemm_tiled_pipe) != 0) {
        /* Retain safe fallback to GEMV on older Vulkan 1.1 drivers if tiled creation fails. */
        g_vk.sgemm_tiled_pipe = VK_NULL_HANDLE;
    }

    VkDescriptorPoolSize pool_sz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64u };
    VkDescriptorPoolCreateInfo dp_ci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL,
        VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 16u, 1u, &pool_sz
    };
    VkDescriptorSetAllocateInfo ds_ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, VK_NULL_HANDLE, 1u, &g_vk.dsl
    };
    VkDescriptorSetAllocateInfo dsq_ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, VK_NULL_HANDLE, 1u, &g_vk.dsl_q
    };
    VkCommandPoolCreateInfo cp_ci = {
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, g_vk.queue_family_idx
    };
    VkCommandBufferAllocateInfo cb_ai = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, VK_NULL_HANDLE,
        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u
    };
    VkFenceCreateInfo f_ci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0u };
    if (g_vk.api.create_descriptor_pool(g_vk.device, &dp_ci, NULL, &g_vk.desc_pool) != VK_SUCCESS) return -1;
    ds_ai.descriptorPool = g_vk.desc_pool;
    dsq_ai.descriptorPool = g_vk.desc_pool;
    if (g_vk.api.allocate_descriptor_sets(g_vk.device, &ds_ai, &g_vk.desc_set) != VK_SUCCESS) return -1;
    if (g_vk.api.allocate_descriptor_sets(g_vk.device, &dsq_ai, &g_vk.desc_set_q) != VK_SUCCESS) return -1;
    if (g_vk.api.create_command_pool(g_vk.device, &cp_ci, NULL, &g_vk.cmd_pool) != VK_SUCCESS) return -1;
    cb_ai.commandPool = g_vk.cmd_pool;
    if (g_vk.api.allocate_command_buffers(g_vk.device, &cb_ai, &g_vk.cmd_buf) != VK_SUCCESS) return -1;
    return (g_vk.api.create_fence(g_vk.device, &f_ci, NULL, &g_vk.fence) == VK_SUCCESS) ? 0 : -1;
}

static int vk_ensure_ready_unlocked(void) {
    if (g_vk.attempted) return g_vk.ready ? PRISM_HAL_OK : g_vk.last_err;
    g_vk.attempted = 1;
    g_vk.last_err = PRISM_HAL_ERR_UNSUPPORTED;
    g_vk.caps.tdr_chunk_tokens = PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS;
    g_vk.caps.blocked_moltenvk_on_macos = (uint32_t)prism_vk_is_macos_blocked_platform();

    if (prism_vk_is_macos_blocked_platform() || prism_vk_load_driver(&g_vk.api) != 0) {
        return PRISM_HAL_ERR_UNSUPPORTED;
    }

    VkApplicationInfo app = {
        VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "prism-infer", 1u, "prism-hal-vulkan", 1u, VK_API_VERSION_1_2
    };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0u, &app, 0u, NULL, 0u, NULL };
    int32_t irc = g_vk.api.create_instance(&ici, NULL, &g_vk.instance);
    if (irc == VK_ERROR_INCOMPATIBLE_DRIVER) {
        app.apiVersion = VK_API_VERSION_1_1;
        irc = g_vk.api.create_instance(&ici, NULL, &g_vk.instance);
    }
    if (irc != VK_SUCCESS || prism_vk_resolve_instance_procs(&g_vk.api, g_vk.instance) != 0) {
        prism_vk_unload_driver(&g_vk.api);
        return PRISM_HAL_ERR_UNSUPPORTED;
    }

    VkPhysicalDeviceProperties best_props;
    if (prism_vk_select_physical_device(
            &g_vk.api, g_vk.instance, &g_vk.phys_dev, &g_vk.queue_family_idx, &best_props, &g_vk.mem_props) != 0) {
        g_vk.api.destroy_instance(g_vk.instance, NULL);
        prism_vk_unload_driver(&g_vk.api);
        return PRISM_HAL_ERR_UNSUPPORTED;
    }

    uint64_t dev_local_bytes = 0u;
    for (uint32_t hi = 0u; hi < g_vk.mem_props.memoryHeapCount && hi < VK_MAX_MEMORY_HEAPS; ++hi) {
        if ((g_vk.mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
            dev_local_bytes += g_vk.mem_props.memoryHeaps[hi].size;
        }
    }
    g_vk.caps.total_memory_bytes = dev_local_bytes;
    g_vk.caps.vendor_id = best_props.vendorID;
    g_vk.caps.device_id = best_props.deviceID;
    g_vk.caps.is_discrete_gpu = (best_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1u : 0u;
    g_vk.caps.max_workgroup_size_x = best_props.limits.maxComputeWorkGroupSize[0];
    g_vk.max_workgroup_count_x = best_props.limits.maxComputeWorkGroupCount[0];
    snprintf(g_vk.caps.device_name, sizeof(g_vk.caps.device_name), "%.118s (Vulkan)", best_props.deviceName);

    int has_bda_ext = 0;
    prism_vk_probe_device_features(
        &g_vk.api, g_vk.phys_dev, &best_props, dev_local_bytes, &g_vk.caps, &has_bda_ext);
    snprintf(g_vk.caps.arch_tag, sizeof(g_vk.caps.arch_tag), "%s",
        (g_vk.caps.supports_cooperative_matrix && g_vk.caps.supports_bda_64bit) ? "vulkan_coopmat_bda" :
        g_vk.caps.supports_bda_64bit ? "vulkan_subgroup_bda" : "vulkan_1_2");
    g_vk.gemm_caps.supports_cooperative_matrix = g_vk.caps.supports_cooperative_matrix;
    g_vk.gemm_caps.supports_bda_64bit = g_vk.caps.supports_bda_64bit;
    g_vk.gemm_caps.max_wg_invocations = best_props.limits.maxComputeWorkGroupInvocations;
    g_vk.gemm_caps.max_wg_size_x = best_props.limits.maxComputeWorkGroupSize[0];
    g_vk.gemm_caps.max_wg_size_y = best_props.limits.maxComputeWorkGroupSize[1];
    g_vk.gemm_caps.max_shared_mem_bytes = best_props.limits.maxComputeSharedMemorySize;

    const char* dev_exts[2];
    uint32_t dev_ext_cnt = 0u;
    if (has_bda_ext && best_props.apiVersion < VK_API_VERSION_1_2) {
        dev_exts[dev_ext_cnt++] = "VK_KHR_buffer_device_address";
    }
    if (g_vk.caps.supports_cooperative_matrix) dev_exts[dev_ext_cnt++] = "VK_KHR_cooperative_matrix";
    VkPhysicalDeviceBufferDeviceAddressFeatures enable_bda = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, NULL, VK_TRUE, VK_FALSE, VK_FALSE
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enable_coop = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, NULL, VK_TRUE, VK_FALSE
    };
    void* dev_pnext = NULL;
    if (g_vk.caps.supports_cooperative_matrix) { enable_coop.pNext = dev_pnext; dev_pnext = &enable_coop; }
    if (g_vk.caps.supports_bda_64bit) { enable_bda.pNext = dev_pnext; dev_pnext = &enable_bda; }
    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dq_ci = {
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0u, g_vk.queue_family_idx, 1u, &q_prio
    };
    VkDeviceCreateInfo dev_ci = {
        VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, dev_pnext,
        0u, 1u, &dq_ci, 0u, NULL, dev_ext_cnt, dev_ext_cnt ? dev_exts : NULL, NULL
    };
    if (g_vk.api.create_device(g_vk.phys_dev, &dev_ci, NULL, &g_vk.device) != VK_SUCCESS ||
        prism_vk_resolve_device_procs(&g_vk.api, g_vk.device) != 0 ||
        vk_build_pipelines_unlocked() != 0) {
        vk_destroy_runtime_objects_unlocked();
        if (g_vk.device && g_vk.api.destroy_device) g_vk.api.destroy_device(g_vk.device, NULL);
        g_vk.device = VK_NULL_HANDLE;
        g_vk.api.destroy_instance(g_vk.instance, NULL);
        g_vk.instance = VK_NULL_HANDLE;
        prism_vk_unload_driver(&g_vk.api);
        return PRISM_HAL_ERR_RUNTIME;
    }
    g_vk.api.get_device_queue(g_vk.device, g_vk.queue_family_idx, 0u, &g_vk.queue);
    g_vk.cmd_copy_buffer =
        (PFN_prism_vkCmdCopyBuffer)g_vk.api.get_device_proc_addr(g_vk.device, "vkCmdCopyBuffer");
    g_vk.next_buf_handle = 1u;
    vk_atomic_store_int(&g_vk.ready, 1);
    const PrismGgmlIqTableBlob* iq_blob = prism_ggml_iq_table_blob();
    g_vk.iq_table_handle = iq_blob
        ? vk_alloc_buf_ex_unlocked(sizeof(PrismGgmlIqTableBlob), iq_blob, 1)
        : 0u;
    if (g_vk.iq_table_handle == 0u) {
        vk_atomic_store_int(&g_vk.ready, 0);
        vk_destroy_runtime_objects_unlocked();
        if (g_vk.device && g_vk.api.destroy_device) g_vk.api.destroy_device(g_vk.device, NULL);
        g_vk.device = VK_NULL_HANDLE;
        g_vk.api.destroy_instance(g_vk.instance, NULL);
        g_vk.instance = VK_NULL_HANDLE;
        prism_vk_unload_driver(&g_vk.api);
        g_vk.last_err = PRISM_HAL_ERR_RUNTIME;
        return PRISM_HAL_ERR_RUNTIME;
    }
    size_t budget = (dev_local_bytes > 0u)
        ? (size_t)((dev_local_bytes * 70u) / 100u)
        : (size_t)(256u * 1024u * 1024u);
    if (budget < (size_t)(64u * 1024u * 1024u) && dev_local_bytes >= (uint64_t)(64u * 1024u * 1024u)) {
        budget = (size_t)(64u * 1024u * 1024u);
    }
    g_vk.weight_cache_budget = budget;
    g_vk.caps.driver_available = 1u;
    g_vk.last_err = PRISM_HAL_OK;
    return PRISM_HAL_OK;
}

static VkBufSlot* vk_find_slot_unlocked(uint64_t handle) {
    if (handle == 0u) return NULL;
    for (size_t i = 0u; i < PRISM_VK_MAX_BUFFERS; ++i) {
        if (g_vk.buffers[i].handle == handle) return &g_vk.buffers[i];
    }
    return NULL;
}

static void vk_free_slot_unlocked(VkBufSlot* s) {
    if (!s || s->handle == 0u) return;
    if (s->mapped) g_vk.api.unmap_memory(g_vk.device, s->memory);
    g_vk.api.destroy_buffer(g_vk.device, s->buffer, NULL);
    g_vk.api.free_memory(g_vk.device, s->memory, NULL);
    memset(s, 0, sizeof(*s));
}

static void vk_free_buf_unlocked(uint64_t handle) {
    VkBufSlot* s = vk_find_slot_unlocked(handle);
    if (s) vk_free_slot_unlocked(s);
}

static int vk_ensure_staging_unlocked(size_t need_bytes) {
    size_t target = (need_bytes < 4096u) ? 4096u : need_bytes;
    if (target > PRISM_VK_STAGING_MAX_BYTES) target = PRISM_VK_STAGING_MAX_BYTES;
    if (g_vk.staging_buf != VK_NULL_HANDLE && g_vk.staging_cap >= target && g_vk.staging_mapped != NULL) {
        return 0;
    }
    if (g_vk.staging_buf != VK_NULL_HANDLE) {
        if (g_vk.staging_mapped) g_vk.api.unmap_memory(g_vk.device, g_vk.staging_mem);
        g_vk.api.destroy_buffer(g_vk.device, g_vk.staging_buf, NULL);
        g_vk.api.free_memory(g_vk.device, g_vk.staging_mem, NULL);
        g_vk.staging_buf = VK_NULL_HANDLE;
        g_vk.staging_mem = VK_NULL_HANDLE;
        g_vk.staging_mapped = NULL;
        g_vk.staging_cap = 0u;
    }
    VkBufferCreateInfo bci = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0u, (VkDeviceSize)target,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, NULL
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (g_vk.api.create_buffer(g_vk.device, &bci, NULL, &buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    g_vk.api.get_buffer_memory_requirements(g_vk.device, buf, &req);
    uint32_t mtype = vk_find_mem_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0u);
    if (mtype == UINT32_MAX) {
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        return -1;
    }
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, mtype };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = NULL;
    if (g_vk.api.allocate_memory(g_vk.device, &mai, NULL, &mem) != VK_SUCCESS) {
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        return -1;
    }
    if (g_vk.api.bind_buffer_memory(g_vk.device, buf, mem, 0u) != VK_SUCCESS ||
        g_vk.api.map_memory(g_vk.device, mem, 0u, req.size, 0u, &mapped) != VK_SUCCESS || !mapped) {
        g_vk.api.free_memory(g_vk.device, mem, NULL);
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        return -1;
    }
    g_vk.staging_buf = buf;
    g_vk.staging_mem = mem;
    g_vk.staging_mapped = mapped;
    g_vk.staging_cap = target;
    return 0;
}

static void vk_recover_wait_failure_unlocked(int32_t wr) {
    if (wr == VK_ERROR_DEVICE_LOST) {
        vk_atomic_store_int(&g_vk.ready, 0);
        g_vk.last_err = PRISM_HAL_ERR_RUNTIME;
        return;
    }
    int32_t drain_rc = VK_TIMEOUT;
    vk_queue_lock();
    if (g_vk.queue && g_vk.api.queue_wait_idle) {
        drain_rc = g_vk.api.queue_wait_idle(g_vk.queue);
    }
    if (drain_rc != VK_SUCCESS && g_vk.device && g_vk.api.device_wait_idle) {
        drain_rc = g_vk.api.device_wait_idle(g_vk.device);
    }
    vk_queue_unlock();
    if (drain_rc != VK_SUCCESS) {
        vk_atomic_store_int(&g_vk.ready, 0);
        g_vk.last_err = PRISM_HAL_ERR_RUNTIME;
    }
}

static int vk_upload_via_staging_unlocked(
    VkBuffer dst_buf, const void* src_data, size_t data_bytes, size_t padded_bytes
) {
    if (!g_vk.cmd_copy_buffer || dst_buf == VK_NULL_HANDLE || padded_bytes == 0u) return -1;
    if (vk_ensure_staging_unlocked(padded_bytes) != 0) return -1;
    for (size_t off = 0u; off < padded_bytes; off += g_vk.staging_cap) {
        size_t chunk = padded_bytes - off;
        if (chunk > g_vk.staging_cap) chunk = g_vk.staging_cap;
        size_t copy_len = 0u;
        if (src_data && off < data_bytes) {
            copy_len = data_bytes - off;
            if (copy_len > chunk) copy_len = chunk;
            memcpy(g_vk.staging_mapped, (const uint8_t*)src_data + off, copy_len);
        }
        if (copy_len < chunk) {
            memset((uint8_t*)g_vk.staging_mapped + copy_len, 0, chunk - copy_len);
        }
        if (g_vk.api.reset_command_buffer(g_vk.cmd_buf, 0u) != VK_SUCCESS) return -1;
        VkCommandBufferBeginInfo bi = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL
        };
        if (g_vk.api.begin_command_buffer(g_vk.cmd_buf, &bi) != VK_SUCCESS) return -1;
        PrismVkBufferCopy region = { 0u, (VkDeviceSize)off, (VkDeviceSize)chunk };
        g_vk.cmd_copy_buffer(g_vk.cmd_buf, g_vk.staging_buf, dst_buf, 1u, &region);
        VkMemoryBarrier mb = {
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            PRISM_VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
        };
        g_vk.api.cmd_pipeline_barrier(
            g_vk.cmd_buf, PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0u, 1u, &mb, 0u, NULL, 0u, NULL);
        if (g_vk.api.end_command_buffer(g_vk.cmd_buf) != VK_SUCCESS) return -1;
        if (g_vk.api.reset_fences(g_vk.device, 1u, &g_vk.fence) != VK_SUCCESS) return -1;
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0u, NULL, NULL, 1u, &g_vk.cmd_buf, 0u, NULL };
        vk_queue_lock();
        int32_t qrc = g_vk.api.queue_submit(g_vk.queue, 1u, &si, g_vk.fence);
        vk_queue_unlock();
        if (qrc != VK_SUCCESS) return -1;
        int32_t wr = g_vk.api.wait_for_fences(g_vk.device, 1u, &g_vk.fence, VK_TRUE, 5000000000ull);
        if (wr != VK_SUCCESS) {
            vk_recover_wait_failure_unlocked(wr);
            return -1;
        }
    }
    return 0;
}

static int vk_try_create_bound_buf_unlocked(
    size_t alloc_bytes,
    VkFlags usage,
    VkFlags req_props,
    VkFlags opt_props,
    int want_map,
    const void* init_data,
    size_t copy_bytes,
    int use_staging,
    VkBuffer* out_buf,
    VkDeviceMemory* out_mem,
    void** out_mapped
) {
    VkBufferCreateInfo bci = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0u, (VkDeviceSize)alloc_bytes,
        usage, VK_SHARING_MODE_EXCLUSIVE, 0u, NULL
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (g_vk.api.create_buffer(g_vk.device, &bci, NULL, &buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    g_vk.api.get_buffer_memory_requirements(g_vk.device, buf, &req);
    uint32_t mtype = vk_find_mem_type(req.memoryTypeBits, req_props, opt_props);
    if (mtype == UINT32_MAX) {
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        return -1;
    }

    VkMemoryAllocateFlagsInfo mafi = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0u
    };
    VkMemoryAllocateInfo mai = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        g_vk.caps.supports_bda_64bit ? &mafi : NULL, req.size, mtype
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (g_vk.api.allocate_memory(g_vk.device, &mai, NULL, &mem) != VK_SUCCESS) {
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        return -1;
    }
    if (g_vk.api.bind_buffer_memory(g_vk.device, buf, mem, 0u) != VK_SUCCESS) {
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        g_vk.api.free_memory(g_vk.device, mem, NULL);
        return -1;
    }

    void* mapped = NULL;
    if (want_map) {
        if (g_vk.api.map_memory(g_vk.device, mem, 0u, req.size, 0u, &mapped) != VK_SUCCESS || !mapped) {
            g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
            g_vk.api.free_memory(g_vk.device, mem, NULL);
            return -1;
        }
        if (init_data && copy_bytes > 0u) memcpy(mapped, init_data, copy_bytes);
        if (alloc_bytes > copy_bytes) memset((uint8_t*)mapped + copy_bytes, 0, alloc_bytes - copy_bytes);
    } else if (use_staging && init_data && copy_bytes > 0u) {
        if (vk_upload_via_staging_unlocked(buf, init_data, copy_bytes, alloc_bytes) != 0) {
            g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
            g_vk.api.free_memory(g_vk.device, mem, NULL);
            return -1;
        }
    }

    *out_buf = buf;
    *out_mem = mem;
    *out_mapped = mapped;
    return 0;
}

static uint64_t vk_alloc_buf_ex_unlocked(size_t bytes, const void* init_data, int prefer_device_local) {
    if (!g_vk.ready || bytes == 0u || bytes > ((size_t)-1) - 3u) return 0u;
    size_t free_idx = PRISM_VK_MAX_BUFFERS;
    for (size_t i = 0u; i < PRISM_VK_MAX_BUFFERS; ++i) {
        if (g_vk.buffers[i].handle == 0u) { free_idx = i; break; }
    }
    if (free_idx == PRISM_VK_MAX_BUFFERS) return 0u;

    size_t alloc_bytes = (bytes + 3u) & ~((size_t)3u);
    if (alloc_bytes == 0u) alloc_bytes = 4u;

    VkFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (g_vk.caps.supports_bda_64bit) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = NULL;
    int bound_ok = 0;

    if (prefer_device_local) {
        /* 1. Try ReBAR / UMA (DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT) for zero-staging upload. */
        if (vk_try_create_bound_buf_unlocked(
                alloc_bytes, usage,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0u, 1, init_data, bytes, 0, &buf, &mem, &mapped) == 0) {
            bound_ok = 1;
        }
        /* 2. Try dedicated DEVICE_LOCAL VRAM + staging transfer copy. */
        if (!bound_ok && g_vk.cmd_copy_buffer != NULL &&
            vk_try_create_bound_buf_unlocked(
                alloc_bytes, usage,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, 0, init_data, bytes, 1, &buf, &mem, &mapped) == 0) {
            bound_ok = 1;
        }
    }

    /* 3. Host-visible coherent buffer (scratch buffers or VRAM-full fallback). */
    if (!bound_ok &&
        vk_try_create_bound_buf_unlocked(
            alloc_bytes, usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, init_data, bytes, 0, &buf, &mem, &mapped) == 0) {
        bound_ok = 1;
    }

    if (!bound_ok) return 0u;

    uint64_t bda = 0u;
    if (g_vk.caps.supports_bda_64bit && g_vk.api.get_buffer_device_address) {
        VkBufferDeviceAddressInfo bda_ai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, buf };
        bda = g_vk.api.get_buffer_device_address(g_vk.device, &bda_ai);
    }
    uint64_t h = g_vk.next_buf_handle++;
    if (h == 0u) h = g_vk.next_buf_handle++;
    g_vk.buffers[free_idx].handle = h;
    g_vk.buffers[free_idx].buffer = buf;
    g_vk.buffers[free_idx].memory = mem;
    g_vk.buffers[free_idx].bda_addr = bda;
    g_vk.buffers[free_idx].byte_len = alloc_bytes;
    g_vk.buffers[free_idx].mapped = mapped;
    return h;
}

static VkBufSlot* vk_ensure_scratch_unlocked(size_t idx, size_t bytes) {
    if (idx >= PRISM_VK_SCRATCH_COUNT) return NULL;
    size_t need = (bytes + 3u) & ~((size_t)3u);
    if (need == 0u) need = 4u;
    if (g_vk.scratch_handles[idx] != 0u && g_vk.scratch_caps[idx] >= need) {
        return vk_find_slot_unlocked(g_vk.scratch_handles[idx]);
    }
    if (g_vk.scratch_handles[idx] != 0u) {
        vk_free_buf_unlocked(g_vk.scratch_handles[idx]);
        g_vk.scratch_handles[idx] = 0u;
        g_vk.scratch_caps[idx] = 0u;
    }
    size_t alloc_b = (need < 4096u) ? 4096u : need;
    uint64_t nh = vk_alloc_buf_ex_unlocked(alloc_b, NULL, 0);
    if (nh == 0u) return NULL;
    g_vk.scratch_handles[idx] = nh;
    g_vk.scratch_caps[idx] = alloc_b;
    return vk_find_slot_unlocked(nh);
}

static uint64_t vk_fingerprint_bytes(const void* ptr, size_t len) {
    const uint8_t* p = (const uint8_t*)ptr;
    uint64_t h = 0xCBF29CE484222325ull ^ (uint64_t)len;
    if (len <= 4096u) {
        for (size_t i = 0u; i < len; ++i) {
            h = (h ^ (uint64_t)p[i]) * 0x00000100000001B3ull;
        }
        return h;
    }
    for (size_t i = 0u; i < 64u; ++i) {
        h = (h ^ (uint64_t)p[i]) * 0x00000100000001B3ull;
    }
    size_t mid_span = len - 128u;
    for (size_t s = 0u; s < 8u; ++s) {
        size_t off = 64u + (mid_span * s) / 8u;
        for (size_t j = 0u; j < 16u && (off + j) < len; ++j) {
            h = (h ^ (uint64_t)p[off + j]) * 0x00000100000001B3ull;
        }
    }
    for (size_t i = len - 64u; i < len; ++i) {
        h = (h ^ (uint64_t)p[i]) * 0x00000100000001B3ull;
    }
    return h;
}

static int vk_weight_cache_evict_lru_unlocked(void) {
    size_t lru_idx = PRISM_VK_WEIGHT_CACHE_SLOTS;
    uint64_t best_seq = UINT64_MAX;
    for (size_t i = 0u; i < PRISM_VK_WEIGHT_CACHE_SLOTS; ++i) {
        if (g_vk.weight_cache[i].valid && g_vk.weight_cache[i].last_used_seq < best_seq) {
            best_seq = g_vk.weight_cache[i].last_used_seq;
            lru_idx = i;
        }
    }
    if (lru_idx == PRISM_VK_WEIGHT_CACHE_SLOTS) return 0;
    VkWeightCacheEntry* e = &g_vk.weight_cache[lru_idx];
    vk_free_buf_unlocked(e->w_handle);
    vk_free_buf_unlocked(e->scales_handle);
    if (g_vk.weight_cache_bytes >= e->total_vram_bytes) {
        g_vk.weight_cache_bytes -= e->total_vram_bytes;
    } else {
        g_vk.weight_cache_bytes = 0u;
    }
    if (g_vk.weight_cache_count > 0u) g_vk.weight_cache_count -= 1u;
    memset(e, 0, sizeof(*e));
    return 1;
}

static int vk_weight_cache_get_or_upload_unlocked(
    uint32_t kind, size_t out_dim, size_t in_dim, size_t group_size,
    const void* w_ptr, size_t w_bytes, const float* scales_ptr, size_t s_bytes,
    VkBufSlot** out_w_slot, VkBufSlot** out_s_slot
) {
    uintptr_t w_addr = (uintptr_t)w_ptr;
    uintptr_t s_addr = (uintptr_t)scales_ptr;
    uint64_t w_hash = vk_fingerprint_bytes(w_ptr, w_bytes);
    uint64_t s_hash = vk_fingerprint_bytes(scales_ptr, s_bytes);

    size_t free_idx = PRISM_VK_WEIGHT_CACHE_SLOTS;
    for (size_t i = 0u; i < PRISM_VK_WEIGHT_CACHE_SLOTS; ++i) {
        VkWeightCacheEntry* e = &g_vk.weight_cache[i];
        if (!e->valid) {
            if (free_idx == PRISM_VK_WEIGHT_CACHE_SLOTS) free_idx = i;
            continue;
        }
        if (e->kind == kind && e->w_ptr == w_addr && e->scales_ptr == s_addr &&
            e->out_dim == out_dim && e->in_dim == in_dim && e->group_size == group_size) {
            if (e->w_hash == w_hash && e->s_hash == s_hash) {
                VkBufSlot* sw = vk_find_slot_unlocked(e->w_handle);
                VkBufSlot* ss = vk_find_slot_unlocked(e->scales_handle);
                if (sw && ss) {
                    e->last_used_seq = ++g_vk.weight_cache_seq;
                    *out_w_slot = sw;
                    *out_s_slot = ss;
                    return PRISM_HAL_OK;
                }
            }
            /* Backing host buffer mutated or handle vanished: invalidate before re-upload. */
            vk_free_buf_unlocked(e->w_handle);
            vk_free_buf_unlocked(e->scales_handle);
            if (g_vk.weight_cache_bytes >= e->total_vram_bytes) {
                g_vk.weight_cache_bytes -= e->total_vram_bytes;
            } else {
                g_vk.weight_cache_bytes = 0u;
            }
            if (g_vk.weight_cache_count > 0u) g_vk.weight_cache_count -= 1u;
            memset(e, 0, sizeof(*e));
            free_idx = i;
            break;
        }
    }

    size_t need_bytes = w_bytes + s_bytes;
    while (g_vk.weight_cache_count >= PRISM_VK_WEIGHT_CACHE_SLOTS ||
           (g_vk.weight_cache_bytes + need_bytes > g_vk.weight_cache_budget && g_vk.weight_cache_count > 0u)) {
        if (!vk_weight_cache_evict_lru_unlocked()) break;
    }
    if (free_idx == PRISM_VK_WEIGHT_CACHE_SLOTS) {
        for (size_t i = 0u; i < PRISM_VK_WEIGHT_CACHE_SLOTS; ++i) {
            if (!g_vk.weight_cache[i].valid) { free_idx = i; break; }
        }
    }

    uint64_t wh = vk_alloc_buf_ex_unlocked(w_bytes, w_ptr, 1);
    uint64_t sh = wh ? vk_alloc_buf_ex_unlocked(s_bytes, scales_ptr, 1) : 0u;
    if ((!wh || !sh) && g_vk.weight_cache_count > 0u) {
        if (wh) vk_free_buf_unlocked(wh);
        if (sh) vk_free_buf_unlocked(sh);
        while (vk_weight_cache_evict_lru_unlocked()) {}
        for (size_t i = 0u; i < PRISM_VK_WEIGHT_CACHE_SLOTS; ++i) {
            if (!g_vk.weight_cache[i].valid) { free_idx = i; break; }
        }
        wh = vk_alloc_buf_ex_unlocked(w_bytes, w_ptr, 1);
        sh = wh ? vk_alloc_buf_ex_unlocked(s_bytes, scales_ptr, 1) : 0u;
    }

    if (wh && sh && free_idx < PRISM_VK_WEIGHT_CACHE_SLOTS) {
        VkBufSlot* sw = vk_find_slot_unlocked(wh);
        VkBufSlot* ss = vk_find_slot_unlocked(sh);
        if (sw && ss) {
            VkWeightCacheEntry* e = &g_vk.weight_cache[free_idx];
            e->valid = 1;
            e->kind = kind;
            e->w_ptr = w_addr;
            e->scales_ptr = s_addr;
            e->out_dim = out_dim;
            e->in_dim = in_dim;
            e->group_size = group_size;
            e->w_hash = w_hash;
            e->s_hash = s_hash;
            e->w_handle = wh;
            e->scales_handle = sh;
            e->total_vram_bytes = sw->byte_len + ss->byte_len;
            e->last_used_seq = ++g_vk.weight_cache_seq;
            g_vk.weight_cache_count += 1u;
            g_vk.weight_cache_bytes += e->total_vram_bytes;
            *out_w_slot = sw;
            *out_s_slot = ss;
            return PRISM_HAL_OK;
        }
    }
    if (wh) vk_free_buf_unlocked(wh);
    if (sh) vk_free_buf_unlocked(sh);

    /* Last-resort scratch upload if slot table / VRAM cache was exhausted. */
    VkBufSlot* sw = vk_ensure_scratch_unlocked(1u, w_bytes);
    VkBufSlot* ss = vk_ensure_scratch_unlocked(3u, s_bytes);
    if (!sw || !ss || !sw->mapped || !ss->mapped) return PRISM_HAL_ERR_NOMEM;
    memcpy(sw->mapped, w_ptr, w_bytes);
    if (sw->byte_len > w_bytes) memset((uint8_t*)sw->mapped + w_bytes, 0, sw->byte_len - w_bytes);
    memcpy(ss->mapped, scales_ptr, s_bytes);
    if (ss->byte_len > s_bytes) memset((uint8_t*)ss->mapped + s_bytes, 0, ss->byte_len - s_bytes);
    *out_w_slot = sw;
    *out_s_slot = ss;
    return PRISM_HAL_OK;
}

static void vk_write_desc_slots_unlocked(
    VkDescriptorSet dset, uint32_t binding_count, VkBufSlot* const* slots
) {
    VkDescriptorBufferInfo dbis[4];
    VkWriteDescriptorSet writes[4];
    for (uint32_t i = 0u; i < binding_count; ++i) {
        dbis[i].buffer = slots[i]->buffer;
        dbis[i].offset = 0u;
        dbis[i].range = (VkDeviceSize)slots[i]->byte_len;
        memset(&writes[i], 0, sizeof(writes[i]));
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    g_vk.api.update_descriptor_sets(g_vk.device, binding_count, writes, 0u, NULL);
}

static int vk_begin_oneshot_cmd_unlocked(void) {
    VkCommandBufferBeginInfo bi = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL
    };
    if (g_vk.api.reset_command_buffer(g_vk.cmd_buf, 0u) != VK_SUCCESS) return PRISM_HAL_ERR_RUNTIME;
    return (g_vk.api.begin_command_buffer(g_vk.cmd_buf, &bi) == VK_SUCCESS) ? PRISM_HAL_OK : PRISM_HAL_ERR_RUNTIME;
}

static int vk_end_submit_wait_unlocked(void) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };
    g_vk.api.cmd_pipeline_barrier(
        g_vk.cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &mb, 0u, NULL, 0u, NULL);
    if (g_vk.api.end_command_buffer(g_vk.cmd_buf) != VK_SUCCESS) return PRISM_HAL_ERR_RUNTIME;
    if (g_vk.api.reset_fences(g_vk.device, 1u, &g_vk.fence) != VK_SUCCESS) return PRISM_HAL_ERR_RUNTIME;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0u, NULL, NULL, 1u, &g_vk.cmd_buf, 0u, NULL };
    vk_queue_lock();
    int32_t qrc = g_vk.api.queue_submit(g_vk.queue, 1u, &si, g_vk.fence);
    vk_queue_unlock();
    if (qrc != VK_SUCCESS) return PRISM_HAL_ERR_RUNTIME;
    int32_t wr = g_vk.api.wait_for_fences(g_vk.device, 1u, &g_vk.fence, VK_TRUE, 5000000000ull);
    if (wr != VK_SUCCESS) {
        vk_recover_wait_failure_unlocked(wr);
        return PRISM_HAL_ERR_RUNTIME;
    }
    return PRISM_HAL_OK;
}

static int vk_dispatch_unlocked(
    uint32_t pipe_idx, VkBufSlot* b0, VkBufSlot* b1, VkBufSlot* b2,
    const uint32_t pc_words[4], uint32_t gx, uint32_t gy, uint32_t gz
) {
    if (!g_vk.ready || pipe_idx >= PRISM_VK_PIPELINE_COUNT || !b0) return PRISM_HAL_ERR_UNSUPPORTED;
    VkBufSlot* slots[3] = { b0, b1 ? b1 : b0, b2 ? b2 : b0 };
    vk_write_desc_slots_unlocked(g_vk.desc_set, 3u, slots);
    if (vk_begin_oneshot_cmd_unlocked() != PRISM_HAL_OK) return PRISM_HAL_ERR_RUNTIME;
    g_vk.api.cmd_bind_pipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipelines[pipe_idx]);
    g_vk.api.cmd_bind_descriptor_sets(
        g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout, 0u, 1u, &g_vk.desc_set, 0u, NULL);
    g_vk.api.cmd_push_constants(
        g_vk.cmd_buf, g_vk.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, pc_words);
    g_vk.api.cmd_dispatch(g_vk.cmd_buf, gx, gy, gz);
    return vk_end_submit_wait_unlocked();
}

static uint32_t vk_effective_max_dispatch_rows_unlocked(void) {
    uint32_t max_wg = PRISM_VULKAN_GEMV_MAX_DISPATCH_ROWS;
    if (g_vk.max_workgroup_count_x > 0u && g_vk.max_workgroup_count_x < max_wg) {
        max_wg = g_vk.max_workgroup_count_x;
    }
    return max_wg;
}

static int vk_submit_chunked_batch_unlocked(
    VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet dset,
    uint32_t binding_count, VkBufSlot* const* slots, size_t total,
    uint32_t pc_bytes, uint32_t pc_words[6]
) {
    if (!g_vk.ready || !pipe || !layout || !dset || binding_count == 0u || binding_count > 4u || total == 0u) {
        return PRISM_HAL_ERR_UNSUPPORTED;
    }
    vk_write_desc_slots_unlocked(dset, binding_count, slots);
    uint32_t max_wg = vk_effective_max_dispatch_rows_unlocked();
    for (size_t batch_off = 0u; batch_off < total; batch_off += PRISM_VULKAN_GEMV_MAX_SUBMIT_ROWS) {
        size_t batch_end = batch_off + PRISM_VULKAN_GEMV_MAX_SUBMIT_ROWS;
        if (batch_end > total) batch_end = total;
        if (vk_begin_oneshot_cmd_unlocked() != PRISM_HAL_OK) return PRISM_HAL_ERR_RUNTIME;
        g_vk.api.cmd_bind_pipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        g_vk.api.cmd_bind_descriptor_sets(
            g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &dset, 0u, NULL);
        for (size_t off = batch_off; off < batch_end; off += max_wg) {
            size_t rem = batch_end - off;
            uint32_t chunk = (rem > max_wg) ? max_wg : (uint32_t)rem;
            pc_words[2] = (uint32_t)off;
            g_vk.api.cmd_push_constants(
                g_vk.cmd_buf, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, pc_bytes, pc_words);
            g_vk.api.cmd_dispatch(g_vk.cmd_buf, chunk, 1u, 1u);
        }
        int rc = vk_end_submit_wait_unlocked();
        if (rc != PRISM_HAL_OK) return rc;
    }
    return PRISM_HAL_OK;
}

static int vk_dispatch_chunked_unlocked(
    uint32_t pipe_idx, size_t total, VkBufSlot* b0, VkBufSlot* b1, VkBufSlot* b2,
    uint32_t p0, uint32_t p1, uint32_t p3_bits
) {
    if (!g_vk.ready || pipe_idx >= PRISM_VK_PIPELINE_COUNT || !b0 || total == 0u) {
        return PRISM_HAL_ERR_UNSUPPORTED;
    }
    VkBufSlot* slots[3] = { b0, b1 ? b1 : b0, b2 ? b2 : b0 };
    uint32_t pc[6] = { p0, p1, 0u, p3_bits, 0u, 0u };
    return vk_submit_chunked_batch_unlocked(
        g_vk.pipelines[pipe_idx], g_vk.pipe_layout, g_vk.desc_set, 3u, slots, total, 16u, pc);
}

static int vk_dispatch_quant_chunked_unlocked(
    uint32_t qpipe_idx, size_t total, VkBufSlot* bx, VkBufSlot* bw, VkBufSlot* by, VkBufSlot* bs,
    uint32_t out_dim, uint32_t in_dim, uint32_t group_size, uint32_t gpr, uint32_t extra
) {
    if (!g_vk.ready || qpipe_idx >= PRISM_VK_QPIPE_COUNT || !bx || !bw || !by || !bs || total == 0u) {
        return PRISM_HAL_ERR_UNSUPPORTED;
    }
    VkBufSlot* slots[4] = { bx, bw, by, bs };
    uint32_t pc[6] = { out_dim, in_dim, 0u, group_size, gpr, extra };
    return vk_submit_chunked_batch_unlocked(
        g_vk.q_pipelines[qpipe_idx], g_vk.pipe_layout_q, g_vk.desc_set_q, 4u, slots, total, 24u, pc);
}

static uint64_t vk_register_buffer(const void* data, size_t bytes) {
    if (!data || bytes == 0u) return 0u;
    vk_dev_lock();
    uint64_t h = (vk_ensure_ready_unlocked() == PRISM_HAL_OK)
        ? vk_alloc_buf_ex_unlocked(bytes, data, 1) : 0u;
    vk_dev_unlock();
    return h;
}

static void vk_unregister_buffer(uint64_t handle) {
    if (handle == 0u) return;
    vk_dev_lock();
    if (handle != g_vk.iq_table_handle) {
        vk_free_buf_unlocked(handle);
    }
    vk_dev_unlock();
}

static int vk_probe_device(PrismHalDeviceInfo* out_info) {
    if (!out_info) return PRISM_HAL_ERR_INVALID;
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    PrismVulkanProbeCaps c = g_vk.caps;
    vk_dev_unlock();
    if (rc != PRISM_HAL_OK) return rc;

    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_HAL_ABI_VERSION;
    out_info->backend_kind = PRISM_HAL_BACKEND_VULKAN;
    out_info->total_memory_bytes = c.total_memory_bytes;
    out_info->available_memory_bytes = (c.total_memory_bytes * 9u) / 10u;
    out_info->safe_mem_budget_bytes = (c.total_memory_bytes * 85u) / 100u;
    out_info->est_bandwidth_gbps = c.is_discrete_gpu ? 256.0 : 64.0;
    out_info->is_unified_memory = c.is_discrete_gpu ? 0u : 1u;
    out_info->weight_layout_ver = 2u;
    out_info->supports_w4_kernel = 1u;
    out_info->supports_graph_capture = 1u;
    out_info->memory_domain_kind = c.is_discrete_gpu
        ? PRISM_HAL_MEMORY_DOMAIN_DEDICATED_VRAM : PRISM_HAL_MEMORY_DOMAIN_UNIFIED_UMA;
    snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "%s", c.arch_tag);
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", c.device_name);
    memcpy(out_info->device_uuid, c.device_uuid, 16u);
    return PRISM_HAL_OK;
}

static int vk_rmsnorm_f32(size_t n, const float* x, const float* weight, float eps, float* out) {
    if (!x || !weight || !out || n == 0u || n > 0xFFFFFFFFu) return PRISM_HAL_ERR_INVALID;
    size_t bytes = n * sizeof(float);
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, bytes);
        VkBufSlot* sw = vk_ensure_scratch_unlocked(1u, bytes);
        VkBufSlot* so = vk_ensure_scratch_unlocked(2u, bytes);
        if (!sx || !sw || !so) { rc = PRISM_HAL_ERR_NOMEM; }
        else {
            memcpy(sx->mapped, x, bytes);
            memcpy(sw->mapped, weight, bytes);
            uint32_t pc[4] = { (uint32_t)n, 0u, 0u, 0u };
            memcpy(&pc[3], &eps, sizeof(float));
            rc = vk_dispatch_unlocked(PRISM_VK_PIPELINE_RMSNORM, sx, sw, so, pc, 1u, 1u, 1u);
            if (rc == PRISM_HAL_OK) memcpy(out, so->mapped, bytes);
        }
    }
    vk_dev_unlock();
    return rc;
}

static int vk_silu_mul_f32(size_t n, const float* gate, const float* up, float* out) {
    if (!gate || !up || !out || n == 0u || n > 0xFFFFFFFFu) return PRISM_HAL_ERR_INVALID;
    size_t gx_sz = (n - 1u) / 64u + 1u;
    size_t bytes = n * sizeof(float);
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        uint32_t max_gx = (g_vk.max_workgroup_count_x > 0u)
            ? g_vk.max_workgroup_count_x
            : vk_effective_max_dispatch_rows_unlocked();
        if (gx_sz > (size_t)max_gx) {
            rc = PRISM_HAL_ERR_INVALID;
        } else {
            VkBufSlot* sg = vk_ensure_scratch_unlocked(0u, bytes);
            VkBufSlot* su = vk_ensure_scratch_unlocked(1u, bytes);
            VkBufSlot* so = vk_ensure_scratch_unlocked(2u, bytes);
            if (!sg || !su || !so) { rc = PRISM_HAL_ERR_NOMEM; }
            else {
                memcpy(sg->mapped, gate, bytes);
                memcpy(su->mapped, up, bytes);
                uint32_t pc[4] = { (uint32_t)n, 0u, 0u, 0u };
                rc = vk_dispatch_unlocked(PRISM_VK_PIPELINE_SILU, sg, su, so, pc, (uint32_t)gx_sz, 1u, 1u);
                if (rc == PRISM_HAL_OK) memcpy(out, so->mapped, bytes);
            }
        }
    }
    vk_dev_unlock();
    return rc;
}

static int vk_wht_block_f32(size_t n, size_t block_size, float* data) {
    if (!data || n == 0u || block_size == 0u || (block_size & (block_size - 1u)) != 0u || (n % block_size) != 0u) {
        return PRISM_HAL_ERR_INVALID;
    }
    size_t num_blocks = n / block_size;
    if (num_blocks > 0xFFFFFFFFu || block_size > 0xFFFFFFFFu) return PRISM_HAL_ERR_INVALID;
    size_t bytes = n * sizeof(float);
    uint32_t inv_bits = 0u;
    float inv_sqrt_b = 1.0f / sqrtf((float)block_size);
    memcpy(&inv_bits, &inv_sqrt_b, sizeof(float));
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        VkBufSlot* sd = vk_ensure_scratch_unlocked(0u, bytes);
        if (!sd) { rc = PRISM_HAL_ERR_NOMEM; }
        else {
            memcpy(sd->mapped, data, bytes);
            rc = vk_dispatch_chunked_unlocked(
                PRISM_VK_PIPELINE_WHT, num_blocks, sd, NULL, NULL, (uint32_t)num_blocks, (uint32_t)block_size, inv_bits);
            if (rc == PRISM_HAL_OK) memcpy(data, sd->mapped, bytes);
        }
    }
    vk_dev_unlock();
    return rc;
}

static int vk_gemv_f32_resident(size_t out_dim, size_t in_dim, const float* x, uint64_t w_handle, float* y) {
    if (!x || !y || out_dim == 0u || in_dim == 0u || out_dim > 0xFFFFFFFFu || in_dim > 0xFFFFFFFFu) {
        return PRISM_HAL_ERR_INVALID;
    }
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        VkBufSlot* sw = vk_find_slot_unlocked(w_handle);
        if (!sw || sw->byte_len < out_dim * in_dim * sizeof(float)) { rc = PRISM_HAL_ERR_INVALID; }
        else {
            VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, in_dim * sizeof(float));
            VkBufSlot* sy = vk_ensure_scratch_unlocked(2u, out_dim * sizeof(float));
            if (!sx || !sy) { rc = PRISM_HAL_ERR_NOMEM; }
            else {
                memcpy(sx->mapped, x, in_dim * sizeof(float));
                rc = vk_dispatch_chunked_unlocked(
                    PRISM_VK_PIPELINE_GEMV, out_dim, sx, sw, sy, (uint32_t)out_dim, (uint32_t)in_dim, 0u);
                if (rc == PRISM_HAL_OK) memcpy(y, sy->mapped, out_dim * sizeof(float));
            }
        }
    }
    vk_dev_unlock();
    return rc;
}

static VkPipeline vk_select_gemm_pipeline_unlocked(uint32_t m, uint32_t n, uint32_t k) {
    VkPipeline p = VK_NULL_HANDLE;
    (void)prism_vk_select_gemm_pipeline(
        &g_vk.gemm_caps, g_vk.sgemm_tiled_pipe, g_vk.sgemm_coopmat_pipe, m, n, k, &p);
    return p;
}

static int vk_dispatch_sgemm_nt_unlocked(
    VkPipeline pipe, VkBufSlot* sx, VkBufSlot* sw, VkBufSlot* sy,
    uint32_t m, uint32_t n, uint32_t k
) {
    VkBufSlot* slots[4] = { sx, sw, sy, sy };
    vk_write_desc_slots_unlocked(g_vk.desc_set_q, 4u, slots);
    uint32_t max_wg_x = (g_vk.max_workgroup_count_x > 0u) ? g_vk.max_workgroup_count_x : 65535u;
    uint32_t gy = (m + PRISM_VK_SPV_GRAPH_GEMM_TILE_M - 1u) / PRISM_VK_SPV_GRAPH_GEMM_TILE_M;
    for (uint32_t n_off = 0u; n_off < n; ) {
        uint32_t tiles_x = (n - n_off + PRISM_VK_SPV_GRAPH_GEMM_TILE_N - 1u) / PRISM_VK_SPV_GRAPH_GEMM_TILE_N;
        if (tiles_x > max_wg_x) tiles_x = max_wg_x;
        if (vk_begin_oneshot_cmd_unlocked() != PRISM_HAL_OK) return PRISM_HAL_ERR_RUNTIME;
        g_vk.api.cmd_bind_pipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        g_vk.api.cmd_bind_descriptor_sets(
            g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout_q, 0u, 1u, &g_vk.desc_set_q, 0u, NULL);
        uint32_t pc[6] = { m, n, k, n_off, 0u, 0u };
        g_vk.api.cmd_push_constants(g_vk.cmd_buf, g_vk.pipe_layout_q, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u, pc);
        g_vk.api.cmd_dispatch(g_vk.cmd_buf, tiles_x, gy, 1u);
        int rc = vk_end_submit_wait_unlocked();
        if (rc != PRISM_HAL_OK) return rc;
        uint32_t adv = tiles_x * PRISM_VK_SPV_GRAPH_GEMM_TILE_N;
        if (adv >= n - n_off) break;
        n_off += adv;
    }
    return PRISM_HAL_OK;
}

static int vk_gemm_f32(
    size_t m, size_t n, size_t k, const float* a, const float* b, float* c, int trans_b
) {
    if (!a || !b || !c || m == 0u || n == 0u || k == 0u ||
        m > 0xFFFFFFFFu || n > 0xFFFFFFFFu || k > 0xFFFFFFFFu) {
        return PRISM_HAL_ERR_INVALID;
    }
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc != PRISM_HAL_OK) { vk_dev_unlock(); return rc; }

    if (n > ((size_t)-1) / k || (n * k) > ((size_t)-1) / sizeof(float)) {
        vk_dev_unlock();
        return PRISM_HAL_ERR_NOMEM;
    }
    size_t b_bytes = n * k * sizeof(float);
    VkBufSlot* sw = vk_ensure_scratch_unlocked(1u, b_bytes);
    if (!sw) { vk_dev_unlock(); return PRISM_HAL_ERR_NOMEM; }

    float* b_dst = (float*)sw->mapped;
    if (trans_b) { memcpy(b_dst, b, b_bytes); }
    else {
        for (size_t row = 0u; row < n; ++row) {
            for (size_t p = 0u; p < k; ++p) b_dst[row * k + p] = b[p * n + row];
        }
    }
    VkPipeline gemm_pipe = vk_select_gemm_pipeline_unlocked((uint32_t)m, (uint32_t)n, (uint32_t)k);
    uint64_t gy64 = ((uint64_t)m + PRISM_VK_SPV_GRAPH_GEMM_TILE_M - 1ull) / PRISM_VK_SPV_GRAPH_GEMM_TILE_M;
    if (gemm_pipe != VK_NULL_HANDLE && gy64 <= 65535ull) {
        if (m > ((size_t)-1) / k || (m * k) > ((size_t)-1) / sizeof(float) ||
            m > ((size_t)-1) / n || (m * n) > ((size_t)-1) / sizeof(float)) {
            vk_dev_unlock();
            return PRISM_HAL_ERR_NOMEM;
        }
        size_t a_bytes = m * k * sizeof(float);
        size_t c_bytes = m * n * sizeof(float);
        VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, a_bytes);
        VkBufSlot* sy = vk_ensure_scratch_unlocked(2u, c_bytes);
        if (!sx || !sy) { vk_dev_unlock(); return PRISM_HAL_ERR_NOMEM; }
        memcpy(sx->mapped, a, a_bytes);
        rc = vk_dispatch_sgemm_nt_unlocked(gemm_pipe, sx, sw, sy, (uint32_t)m, (uint32_t)n, (uint32_t)k);
        if (rc == PRISM_HAL_OK) memcpy(c, sy->mapped, c_bytes);
    } else {
        VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, k * sizeof(float));
        VkBufSlot* sy = vk_ensure_scratch_unlocked(2u, n * sizeof(float));
        if (!sx || !sy) { vk_dev_unlock(); return PRISM_HAL_ERR_NOMEM; }
        for (size_t i = 0u; i < m && rc == PRISM_HAL_OK; ++i) {
            memcpy(sx->mapped, a + i * k, k * sizeof(float));
            rc = vk_dispatch_chunked_unlocked(
                PRISM_VK_PIPELINE_GEMV, n, sx, sw, sy, (uint32_t)n, (uint32_t)k, 0u);
            if (rc == PRISM_HAL_OK) memcpy(c + i * n, sy->mapped, n * sizeof(float));
        }
    }
    vk_dev_unlock();
    return rc;
}

static int vk_gemv_quant_cached(
    uint32_t kind, size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, const void* w_ptr, const float* scales, float* y
) {
    if (!x || !w_ptr || !scales || !y || out_dim == 0u || in_dim == 0u || group_size == 0u ||
        out_dim > 0xFFFFFFFFu || in_dim > 0xFFFFFFFFu || group_size > 0xFFFFFFFFu) {
        return PRISM_HAL_ERR_INVALID;
    }
    size_t gpr = (in_dim + group_size - 1u) / group_size;
    size_t packed_row = (kind == PRISM_VK_WEIGHT_KIND_W8) ? in_dim : ((in_dim + 1u) / 2u);
    if (out_dim > ((size_t)-1) / packed_row || out_dim > ((size_t)-1) / gpr ||
        (out_dim * gpr) > ((size_t)-1) / sizeof(float)) {
        return PRISM_HAL_ERR_NOMEM;
    }
    size_t w_bytes = out_dim * packed_row;
    size_t s_bytes = out_dim * gpr * sizeof(float);
    uint32_t qpipe = (kind == PRISM_VK_WEIGHT_KIND_W8) ? PRISM_VK_QPIPE_GEMV_W8 : PRISM_VK_QPIPE_GEMV_W4;
    uint32_t extra = (kind == PRISM_VK_WEIGHT_KIND_W8) ? 0u : (uint32_t)packed_row;

    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, in_dim * sizeof(float));
        VkBufSlot* sy = vk_ensure_scratch_unlocked(2u, out_dim * sizeof(float));
        VkBufSlot* sw = NULL;
        VkBufSlot* ss = NULL;
        if (!sx || !sy) {
            rc = PRISM_HAL_ERR_NOMEM;
        } else {
            rc = vk_weight_cache_get_or_upload_unlocked(
                kind, out_dim, in_dim, group_size, w_ptr, w_bytes, scales, s_bytes, &sw, &ss);
            if (rc == PRISM_HAL_OK) {
                memcpy(sx->mapped, x, in_dim * sizeof(float));
                rc = vk_dispatch_quant_chunked_unlocked(
                    qpipe, out_dim, sx, sw, sy, ss,
                    (uint32_t)out_dim, (uint32_t)in_dim, (uint32_t)group_size, (uint32_t)gpr, extra);
                if (rc == PRISM_HAL_OK) memcpy(y, sy->mapped, out_dim * sizeof(float));
            }
        }
    }
    vk_dev_unlock();
    return rc;
}

static int vk_gemv_quant_resident(
    uint32_t kind, size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_handle, uint64_t scales_handle, float* y
) {
    if (!x || !y || out_dim == 0u || in_dim == 0u || group_size == 0u ||
        out_dim > 0xFFFFFFFFu || in_dim > 0xFFFFFFFFu || group_size > 0xFFFFFFFFu) {
        return PRISM_HAL_ERR_INVALID;
    }
    size_t gpr = (in_dim + group_size - 1u) / group_size;
    size_t packed_row = (kind == PRISM_VK_WEIGHT_KIND_W8) ? in_dim : ((in_dim + 1u) / 2u);
    if (out_dim > ((size_t)-1) / packed_row || out_dim > ((size_t)-1) / gpr ||
        (out_dim * gpr) > ((size_t)-1) / sizeof(float)) {
        return PRISM_HAL_ERR_NOMEM;
    }
    size_t req_w = out_dim * packed_row;
    size_t req_s = out_dim * gpr * sizeof(float);
    uint32_t qpipe = (kind == PRISM_VK_WEIGHT_KIND_W8) ? PRISM_VK_QPIPE_GEMV_W8 : PRISM_VK_QPIPE_GEMV_W4;
    uint32_t extra = (kind == PRISM_VK_WEIGHT_KIND_W8) ? 0u : (uint32_t)packed_row;

    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        VkBufSlot* sw = vk_find_slot_unlocked(w_handle);
        VkBufSlot* ss = vk_find_slot_unlocked(scales_handle);
        if (!sw || !ss || sw->byte_len < req_w || ss->byte_len < req_s) {
            rc = PRISM_HAL_ERR_INVALID;
        } else {
            VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, in_dim * sizeof(float));
            VkBufSlot* sy = vk_ensure_scratch_unlocked(2u, out_dim * sizeof(float));
            if (!sx || !sy) {
                rc = PRISM_HAL_ERR_NOMEM;
            } else {
                memcpy(sx->mapped, x, in_dim * sizeof(float));
                rc = vk_dispatch_quant_chunked_unlocked(
                    qpipe, out_dim, sx, sw, sy, ss,
                    (uint32_t)out_dim, (uint32_t)in_dim, (uint32_t)group_size, (uint32_t)gpr, extra);
                if (rc == PRISM_HAL_OK) memcpy(y, sy->mapped, out_dim * sizeof(float));
            }
        }
    }
    vk_dev_unlock();
    return rc;
}

static int vk_gemv_w8a32(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, const int8_t* w_q8, const float* scales, float* y
) {
    return vk_gemv_quant_cached(
        PRISM_VK_WEIGHT_KIND_W8, out_dim, in_dim, group_size, x, w_q8, scales, y);
}

static int vk_gemv_w8a32_resident(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_handle, uint64_t scales_handle, float* y
) {
    return vk_gemv_quant_resident(
        PRISM_VK_WEIGHT_KIND_W8, out_dim, in_dim, group_size, x, w_handle, scales_handle, y);
}

static int vk_gemv_w4a32(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, const uint8_t* w_q4_packed, const float* scales, float* y
) {
    return vk_gemv_quant_cached(
        PRISM_VK_WEIGHT_KIND_W4, out_dim, in_dim, group_size, x, w_q4_packed, scales, y);
}

static int vk_gemv_w4a32_resident(
    size_t out_dim, size_t in_dim, size_t group_size,
    const float* x, uint64_t w_q4_handle, uint64_t scales_handle, float* y
) {
    return vk_gemv_quant_resident(
        PRISM_VK_WEIGHT_KIND_W4, out_dim, in_dim, group_size, x, w_q4_handle, scales_handle, y);
}

typedef struct VkGgmlFormatMeta {
    uint16_t block_elems;
    uint16_t block_bytes;
    uint8_t  pipe_idx;
} VkGgmlFormatMeta;

static const VkGgmlFormatMeta k_vk_ggml_meta[PRISM_VK_GGML_KIND_COUNT] = {
    /*  0 F16     */ {   1u,   2u, PRISM_VK_GGML_PIPE_STD },
    /*  1 BF16    */ {   1u,   2u, PRISM_VK_GGML_PIPE_STD },
    /*  2 Q4_0    */ {  32u,  18u, PRISM_VK_GGML_PIPE_STD },
    /*  3 Q8_0    */ {  32u,  34u, PRISM_VK_GGML_PIPE_STD },
    /*  4 Q4_K    */ { 256u, 144u, PRISM_VK_GGML_PIPE_K   },
    /*  5 Q6_K    */ { 256u, 210u, PRISM_VK_GGML_PIPE_K   },
    /*  6 F32     */ {   1u,   4u, PRISM_VK_GGML_PIPE_STD },
    /*  7 Q5_0    */ {  32u,  22u, PRISM_VK_GGML_PIPE_STD },
    /*  8 Q5_1    */ {  32u,  24u, PRISM_VK_GGML_PIPE_STD },
    /*  9 Q3_K    */ { 256u, 110u, PRISM_VK_GGML_PIPE_K   },
    /* 10 Q5_K    */ { 256u, 176u, PRISM_VK_GGML_PIPE_K   },
    /* 11 IQ4_NL  */ {  32u,  18u, PRISM_VK_GGML_PIPE_STD },
    /* 12 IQ4_XS  */ { 256u, 136u, PRISM_VK_GGML_PIPE_K   },
    /* 13 MXFP4   */ {  32u,  17u, PRISM_VK_GGML_PIPE_STD },
    /* 14 Q4_1    */ {  32u,  20u, PRISM_VK_GGML_PIPE_STD },
    /* 15 Q2_K    */ { 256u,  84u, PRISM_VK_GGML_PIPE_K   },
    /* 16 IQ2_XXS */ { 256u,  66u, PRISM_VK_GGML_PIPE_IQ  },
    /* 17 IQ2_XS  */ { 256u,  74u, PRISM_VK_GGML_PIPE_IQ  },
    /* 18 IQ3_XXS */ { 256u,  98u, PRISM_VK_GGML_PIPE_IQ  },
    /* 19 IQ1_S   */ { 256u,  50u, PRISM_VK_GGML_PIPE_IQ  },
    /* 20 IQ3_S   */ { 256u, 110u, PRISM_VK_GGML_PIPE_IQ  },
    /* 21 IQ2_S   */ { 256u,  82u, PRISM_VK_GGML_PIPE_IQ  },
    /* 22 IQ1_M   */ { 256u,  56u, PRISM_VK_GGML_PIPE_IQ  },
    /* 23 TQ1_0   */ { 256u,  54u, PRISM_VK_GGML_PIPE_IQ  },
    /* 24 TQ2_0   */ { 256u,  66u, PRISM_VK_GGML_PIPE_IQ  },
};

PRISM_VK_EXPORT int prism_hal_gemv_ggml_resident(
    uint32_t kind, size_t out_dim, size_t in_dim,
    const float* x, uint64_t w_handle, float* y
) {
    if (!x || !y || out_dim == 0u || in_dim == 0u ||
        out_dim > 0xFFFFFFFFu || in_dim > 0xFFFFFFFFu || kind >= PRISM_VK_GGML_KIND_COUNT) {
        return PRISM_HAL_ERR_INVALID;
    }
    const VkGgmlFormatMeta meta = k_vk_ggml_meta[kind];
    if (meta.block_elems == 0u || meta.block_bytes == 0u ||
        (in_dim % (size_t)meta.block_elems) != 0u || meta.pipe_idx >= PRISM_VK_GGML_PIPE_COUNT) {
        return PRISM_HAL_ERR_INVALID;
    }
    size_t nb = in_dim / (size_t)meta.block_elems;
    if (nb > ((size_t)-1) / (size_t)meta.block_bytes) return PRISM_HAL_ERR_INVALID;
    size_t row_bytes = nb * (size_t)meta.block_bytes;
    if (row_bytes == 0u || row_bytes > 0xFFFFFFFFu || out_dim > ((size_t)-1) / row_bytes) {
        return PRISM_HAL_ERR_INVALID;
    }
    size_t req_w = out_dim * row_bytes;
    if (req_w > 0xFFFFFFFFu) {
        return PRISM_HAL_ERR_INVALID;
    }
    if (in_dim > ((size_t)-1) / sizeof(float) || out_dim > ((size_t)-1) / sizeof(float)) {
        return PRISM_HAL_ERR_NOMEM;
    }

    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) {
        VkBufSlot* sw = vk_find_slot_unlocked(w_handle);
        VkBufSlot* siq = vk_find_slot_unlocked(g_vk.iq_table_handle);
        if (!sw || sw->byte_len < req_w) {
            rc = PRISM_HAL_ERR_INVALID;
        } else if (!siq || siq->byte_len < sizeof(PrismGgmlIqTableBlob)) {
            rc = PRISM_HAL_ERR_RUNTIME;
        } else {
            VkBufSlot* sx = vk_ensure_scratch_unlocked(0u, in_dim * sizeof(float));
            VkBufSlot* sy = vk_ensure_scratch_unlocked(2u, out_dim * sizeof(float));
            if (!sx || !sy || !sx->mapped || !sy->mapped) {
                rc = PRISM_HAL_ERR_NOMEM;
            } else {
                memcpy(sx->mapped, x, in_dim * sizeof(float));
                VkBufSlot* slots[4] = { sx, sw, sy, siq };
                uint32_t pc[6] = {
                    (uint32_t)out_dim, (uint32_t)in_dim, 0u, (uint32_t)row_bytes, kind, 0u
                };
                rc = vk_submit_chunked_batch_unlocked(
                    g_vk.ggml_pipelines[meta.pipe_idx], g_vk.pipe_layout_q, g_vk.desc_set_q,
                    4u, slots, out_dim, 24u, pc);
                if (rc == PRISM_HAL_OK) memcpy(y, sy->mapped, out_dim * sizeof(float));
            }
        }
    }
    vk_dev_unlock();
    return rc;
}

static void vk_zero_memory(void* ptr, size_t len) {
    if (!ptr || len == 0u) return;
    prism_vk_zero_bytes(ptr, len);
}

static int vk_query_device_health(int32_t dev_id, HalDeviceHealth* out_health) {
    if (!out_health || dev_id != 0) return PRISM_HAL_ERR_INVALID;
    vk_dev_lock(); int rc = vk_ensure_ready_unlocked(); uint64_t total_b = g_vk.caps.total_memory_bytes; vk_dev_unlock();
    if (rc != PRISM_HAL_OK) return rc;
    memset(out_health, 0, sizeof(*out_health));
    out_health->vram_total_bytes = total_b;
    out_health->healthy = 1u;
    return PRISM_HAL_OK;
}

static int vk_verify_tree_mask_support(HalVerifyMaskMode mode) {
    return (mode == HAL_VERIFY_MASK_NONE || mode == HAL_VERIFY_MASK_CAUSAL) ? 1 : 0;
}

static int vk_exec_plan_compile(const PrismExecPlanDesc* desc, uint64_t* out_plan_handle) {
    vk_dev_lock(); int rc = vk_ensure_ready_unlocked(); vk_dev_unlock();
    if (rc != PRISM_HAL_OK) return rc;
    return prism_exec_plan_compile_with_vtable(prism_hal_vulkan_vtable(), desc, out_plan_handle);
}

static const PrismHalVTable g_vulkan_vtable = {
    .abi_version = PRISM_HAL_ABI_VERSION, .backend_kind = PRISM_HAL_BACKEND_VULKAN,
    .probe_device = vk_probe_device, .gemm_f32 = vk_gemm_f32, .gemv_w8a32 = vk_gemv_w8a32,
    .rmsnorm_f32 = vk_rmsnorm_f32, .layernorm_f32 = NULL, .silu_mul_f32 = vk_silu_mul_f32,
    .gelu_f32 = NULL, .softmax_f32 = NULL, .rope_f32 = NULL, .wht_block_f32 = vk_wht_block_f32,
    .zero_memory = vk_zero_memory, .register_buffer = vk_register_buffer,
    .unregister_buffer = vk_unregister_buffer, .gemv_f32_resident = vk_gemv_f32_resident,
    .gemv_w8a32_resident = vk_gemv_w8a32_resident, .swiglu_w8a32_fused = NULL, .gemv_w4a32 = vk_gemv_w4a32,
    .gemv_w4a32_resident = vk_gemv_w4a32_resident, .rope_cached_f32 = NULL, .profile_gemm_crossover = NULL,
    .query_device_health = vk_query_device_health, .verify_tree_mask_support = vk_verify_tree_mask_support,
    .comm_generate_uid = prism_hal_comm_generate_uid, .comm_init_rank = prism_hal_comm_init_rank,
    .comm_destroy = prism_hal_comm_destroy, .all_reduce_sum_f32 = prism_hal_comm_all_reduce_sum_f32,
    .all_gather_f32 = prism_hal_comm_all_gather_f32, .exec_plan_compile = vk_exec_plan_compile,
    .exec_plan_run = prism_exec_plan_run_common, .exec_plan_destroy = prism_exec_plan_destroy_common
};

#include "vulkan_graph_runtime.h"

const PrismHalVTable* prism_hal_vulkan_vtable(void) { return &g_vulkan_vtable; }
const PrismGpuGraphVTable* prism_hal_vulkan_graph_vtable(void) { return &g_vk_graph_vtable; }

#ifdef PRISM_VULKAN_BUILD_PLUGIN
PRISM_VK_EXPORT const PrismHalVTable* prism_hal_plugin_vtable(void) { return &g_vulkan_vtable; }
PRISM_VK_EXPORT const PrismGpuGraphVTable* prism_hal_graph_vtable(void) { return &g_vk_graph_vtable; }
#endif

int prism_vulkan_is_macos_blocked(void) { return prism_vk_is_macos_blocked_platform(); }
uint32_t prism_vulkan_tdr_chunk_tokens(void) { return PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS; }

int prism_vulkan_validate_embedded_spirv(void) {
    for (size_t i = 0u; i < PRISM_SPIRV_EMBEDDED_MODULE_COUNT; ++i) {
        if (prism_spirv_validate_module_desc(&kPrismSpirvModules[i]) != 0) return -1;
    }
    for (size_t i = 0u; i < PRISM_SPIRV_QUANT_MODULE_COUNT; ++i) {
        if (prism_spirv_validate_module_desc(&kPrismSpirvQuantModules[i]) != 0) return -1;
    }
    for (size_t i = 0u; i < PRISM_SPIRV_GGML_MODULE_COUNT; ++i) {
        if (prism_spirv_validate_module_desc(&kPrismSpirvGgmlModules[i]) != 0) return -1;
    }
    for (size_t i = 0u; i < PRISM_VK_SPV_GRAPH_MODULE_COUNT; ++i) {
        if (prism_spirv_validate_module_desc(&kPrismSpirvGraphModules[i]) != 0) return -1;
    }
    for (size_t i = 0u; i < PRISM_VK_SPV_GRAPH_FP16_KV_MODULE_COUNT; ++i) {
        if (prism_spirv_validate_module_desc(&kPrismSpirvGraphFp16KvModules[i]) != 0) return -1;
    }
    for (size_t i = 0u; i < PRISM_VK_SPV_GRAPH_GEMM_MODULE_COUNT; ++i) {
        if (prism_vk_validate_gemm_spirv_module(&kPrismSpirvGraphGemmModules[i]) != 0) return -1;
    }
    return 0;
}

size_t prism_vulkan_spirv_module_count(void) { return PRISM_SPIRV_EMBEDDED_MODULE_COUNT; }
size_t prism_vulkan_quant_spirv_module_count(void) { return PRISM_SPIRV_QUANT_MODULE_COUNT; }
size_t prism_vulkan_ggml_spirv_module_count(void) { return PRISM_SPIRV_GGML_MODULE_COUNT; }
size_t prism_vulkan_graph_spirv_module_count(void) { return PRISM_VK_SPV_GRAPH_MODULE_COUNT; }
size_t prism_vulkan_fp16_kv_spirv_module_count(void) { return PRISM_VK_SPV_GRAPH_FP16_KV_MODULE_COUNT; }

static int vk_copy_spirv_module_info(
    const PrismSpirvModuleDesc* m, const char** out_name, size_t* out_words,
    uint32_t* out_magic, uint32_t* out_version, uint32_t* out_checksum
) {
    if (!m) return PRISM_HAL_ERR_INVALID;
    if (out_name) *out_name = m->name;
    if (out_words) *out_words = m->word_count;
    if (out_magic) *out_magic = (m->word_count > 0u) ? m->words[0] : 0u;
    if (out_version) *out_version = (m->word_count > 1u) ? m->words[1] : 0u;
    if (out_checksum) *out_checksum = m->fnv1a_checksum;
    return PRISM_HAL_OK;
}

int prism_vulkan_get_spirv_module_info(
    size_t idx, const char** out_name, size_t* out_words,
    uint32_t* out_magic, uint32_t* out_version, uint32_t* out_checksum
) {
    if (idx >= PRISM_SPIRV_EMBEDDED_MODULE_COUNT) return PRISM_HAL_ERR_INVALID;
    return vk_copy_spirv_module_info(
        &kPrismSpirvModules[idx], out_name, out_words, out_magic, out_version, out_checksum);
}

int prism_vulkan_get_quant_spirv_module_info(
    size_t idx, const char** out_name, size_t* out_words,
    uint32_t* out_magic, uint32_t* out_version, uint32_t* out_checksum
) {
    if (idx >= PRISM_SPIRV_QUANT_MODULE_COUNT) return PRISM_HAL_ERR_INVALID;
    return vk_copy_spirv_module_info(
        &kPrismSpirvQuantModules[idx], out_name, out_words, out_magic, out_version, out_checksum);
}

int prism_vulkan_get_ggml_spirv_module_info(
    size_t idx, const char** out_name, size_t* out_words,
    uint32_t* out_magic, uint32_t* out_version, uint32_t* out_checksum
) {
    if (idx >= PRISM_SPIRV_GGML_MODULE_COUNT) return PRISM_HAL_ERR_INVALID;
    return vk_copy_spirv_module_info(
        &kPrismSpirvGgmlModules[idx], out_name, out_words, out_magic, out_version, out_checksum);
}

int prism_vulkan_get_graph_spirv_module_info(
    size_t idx, const char** out_name, size_t* out_words,
    uint32_t* out_magic, uint32_t* out_version, uint32_t* out_checksum
) {
    if (idx >= PRISM_VK_SPV_GRAPH_MODULE_COUNT) return PRISM_HAL_ERR_INVALID;
    return vk_copy_spirv_module_info(
        &kPrismSpirvGraphModules[idx], out_name, out_words, out_magic, out_version, out_checksum);
}

int prism_vulkan_get_fp16_kv_spirv_module_info(
    size_t idx, const char** out_name, size_t* out_words,
    uint32_t* out_magic, uint32_t* out_version, uint32_t* out_checksum
) {
    if (idx >= PRISM_VK_SPV_GRAPH_FP16_KV_MODULE_COUNT) return PRISM_HAL_ERR_INVALID;
    return vk_copy_spirv_module_info(
        &kPrismSpirvGraphFp16KvModules[idx], out_name, out_words, out_magic, out_version, out_checksum);
}

int prism_vulkan_get_fp16_kv_spirv_words(
    size_t idx, const uint32_t** out_words, size_t* out_word_count
) {
    if (idx >= PRISM_VK_SPV_GRAPH_FP16_KV_MODULE_COUNT) return PRISM_HAL_ERR_INVALID;
    if (out_words) *out_words = kPrismSpirvGraphFp16KvModules[idx].words;
    if (out_word_count) *out_word_count = kPrismSpirvGraphFp16KvModules[idx].word_count;
    return PRISM_HAL_OK;
}

int prism_vulkan_probe_caps(PrismVulkanProbeCaps* out_caps) {
    if (!out_caps) return PRISM_HAL_ERR_INVALID;
    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->tdr_chunk_tokens = PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS;
    out_caps->blocked_moltenvk_on_macos = (uint32_t)prism_vk_is_macos_blocked_platform();
    vk_dev_lock();
    int rc = vk_ensure_ready_unlocked();
    if (rc == PRISM_HAL_OK) *out_caps = g_vk.caps;
    vk_dev_unlock();
    return rc;
}
