#ifndef PRISM_VULKAN_GRAPH_RUNTIME_H
#define PRISM_VULKAN_GRAPH_RUNTIME_H

/*
 * Zero-SDK Vulkan 1.2 Full-Graph Resident Causal Decoder (`prism_hal_graph_vtable`, ABI 210).
 *
 * Self-contained C11 compute-graph runtime (MSVC / GCC / Clang warning-clean) included by
 * `prism_hal_vulkan.c`. Supports Dense Full-Attention GGML models across all 25 GGML types:
 * - Pre-allocated per-model VkBuffer/VkDeviceMemory list (bypasses g_vk.buffers[4096])
 * - Pre-allocated VkDescriptorPool + pre-bound VkDescriptorSets (zero runtime descriptor churn)
 * - Pre-recorded Decode VkCommandBuffer(s) chunked at >20 layers for WDDM 2s TDR safety
 * - Batched 2D Prefill chunks (<= 32 tokens) + greedy 4-byte argmax readback
 * - Strict Fail-Fast admission check returning 0 for unsupported features (MoE/GDN/PLE/Qwen4)
 */

#include "../prism_hal_metal_graph.h"
#include "vulkan_graph_spirv_shaders.h"

#define PRISM_VK_GRAPH_MAX_MODELS              32u
#define PRISM_VK_GRAPH_MAX_PREFILL_CHUNK       32u
#define PRISM_VK_GRAPH_MAX_PREFILL_CHUNK_TILED 128u
#define PRISM_VK_GRAPH_TDR_LAYER_SPLIT   20u
#define PRISM_VK_GRAPH_FENCE_TIMEOUT_NS  5000000000ull

#define PRISM_VK_GRAPH_SLOT_Q    0u
#define PRISM_VK_GRAPH_SLOT_K    1u
#define PRISM_VK_GRAPH_SLOT_V    2u
#define PRISM_VK_GRAPH_SLOT_O    3u
#define PRISM_VK_GRAPH_SLOT_GATE 9u
#define PRISM_VK_GRAPH_SLOT_UP   10u
#define PRISM_VK_GRAPH_SLOT_DOWN 11u

#define PRISM_VK_GRAPH_PIPE_EMBED_F16    0u
#define PRISM_VK_GRAPH_PIPE_RMSNORM      1u
#define PRISM_VK_GRAPH_PIPE_ROPE_KV8     2u
#define PRISM_VK_GRAPH_PIPE_GQA_ATTN_KV8 3u
#define PRISM_VK_GRAPH_PIPE_ACT_MUL      4u
#define PRISM_VK_GRAPH_PIPE_ELEM_OPS     5u
#define PRISM_VK_GRAPH_PIPE_ARGMAX       6u

#define PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT_EX 0x00001000u
#define PRISM_VK_PIPELINE_STAGE_HOST_BIT_EX     0x00004000u
#define PRISM_VK_ACCESS_TRANSFER_WRITE_BIT_EX   0x00001000u
#define PRISM_VK_ACCESS_HOST_READ_BIT_EX        0x00002000u

typedef struct VkGraphBuf {
    VkBuffer buf;
    VkDeviceMemory mem;
    size_t size;
    void* mapped;
} VkGraphBuf;

typedef struct VkGraphWeightOp {
    VkGraphBuf w;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t row_bytes;
    uint32_t abi_kind;
    uint8_t pipe_idx;
} VkGraphWeightOp;

typedef struct VkGraphLayer {
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rot_dim;
    uint32_t inter_dim;
    uint32_t sliding_window;
    float layer_scalar;
    float attn_scale;
    uint32_t rope_flags;

    VkGraphBuf input_norm;
    VkGraphBuf post_attn_norm;
    VkGraphBuf attn_post_norm;
    VkGraphBuf mlp_post_norm;
    VkGraphBuf q_norm;
    VkGraphBuf k_norm;
    VkGraphBuf q_b;
    VkGraphBuf k_b;
    VkGraphBuf v_b;
    VkGraphBuf o_b;
    VkGraphBuf inv_freq;

    VkGraphWeightOp q;
    VkGraphWeightOp k;
    VkGraphWeightOp v;
    VkGraphWeightOp o;
    VkGraphWeightOp gate;
    VkGraphWeightOp up;
    VkGraphWeightOp down;

    VkGraphBuf kv_k_i8;
    VkGraphBuf kv_k_scale;
    VkGraphBuf kv_v_i8;
    VkGraphBuf kv_v_scale;

    VkDescriptorSet ds_input_norm;
    VkDescriptorSet ds_q;
    VkDescriptorSet ds_k;
    VkDescriptorSet ds_v;
    VkDescriptorSet ds_q_b;
    VkDescriptorSet ds_k_b;
    VkDescriptorSet ds_v_b;
    VkDescriptorSet ds_q_norm;
    VkDescriptorSet ds_k_norm;
    VkDescriptorSet ds_rope;
    VkDescriptorSet ds_attn;
    VkDescriptorSet ds_o;
    VkDescriptorSet ds_o_b;
    VkDescriptorSet ds_attn_post_norm;
    VkDescriptorSet ds_post_attn_norm;
    VkDescriptorSet ds_gate;
    VkDescriptorSet ds_up;
    VkDescriptorSet ds_down;
    VkDescriptorSet ds_mlp_post_norm;
} VkGraphLayer;

typedef struct VkGraphModel {
    uint32_t slot_idx;
    PrismMetalModelConfig cfg;
    float eff_embed_scale;
    uint32_t eff_act_kind;
    uint32_t max_prefill_chunk;
    uint32_t max_q_dim;
    uint32_t max_kv_dim;
    uint32_t max_inter_dim;

    VkGraphBuf* all_bufs;
    uint32_t num_bufs;
    uint32_t cap_bufs;

    VkGraphBuf embed_f16;
    VkGraphBuf final_norm;
    VkGraphWeightOp lm_head;
    int lm_head_tied;

    VkGraphBuf act_x;
    VkGraphBuf act_xb;
    VkGraphBuf act_q;
    VkGraphBuf act_k;
    VkGraphBuf act_v;
    VkGraphBuf act_attn;
    VkGraphBuf act_g;
    VkGraphBuf act_u;
    VkGraphBuf act_mlp;
    VkGraphBuf act_last_hidden;
    VkGraphBuf act_logits;

    VkGraphBuf step_params;
    VkGraphBuf token_ids_stage;
    VkGraphBuf argmax_stage;
    VkGraphBuf logits_stage;
    VkGraphBuf hidden_stage;

    VkGraphLayer* layers;

    VkDescriptorPool desc_pool;
    VkDescriptorSet ds_embed;
    VkDescriptorSet ds_res_add;
    VkDescriptorSet ds_act_mul;
    VkDescriptorSet ds_extract_last;
    VkDescriptorSet ds_final_norm_decode;
    VkDescriptorSet ds_final_norm_prefill;
    VkDescriptorSet ds_lm_head;
    VkDescriptorSet ds_softcap;
    VkDescriptorSet ds_argmax;

    VkCommandPool cmd_pool;
    VkCommandBuffer decode_cmds[2];
    uint32_t num_decode_cmds;
    VkCommandBuffer prefill_cmds[2];
    VkCommandBuffer copy_logits_cmd;
    VkCommandBuffer copy_hidden_cmd;
    VkCommandBuffer reset_kv_cmd;
    VkCommandBuffer secure_zero_cmd;
    VkFence fence;
} VkGraphModel;

typedef struct VkGraphPipelineCache {
    int initialized;
    VkDevice cached_device;
    VkDescriptorSetLayout dsl_2;
    VkDescriptorSetLayout dsl_3;
    VkDescriptorSetLayout dsl_7;
    VkDescriptorSetLayout dsl_9;
    VkPipelineLayout pl_embed;
    VkPipelineLayout pl_rmsnorm;
    VkPipelineLayout pl_rope;
    VkPipelineLayout pl_attn;
    VkPipelineLayout pl_act;
    VkPipelineLayout pl_elem;
    VkPipelineLayout pl_argmax;
    VkPipeline pipes[PRISM_VK_SPV_GRAPH_MODULE_COUNT];
} VkGraphPipelineCache;

static VkGraphPipelineCache g_vk_graph;
static VkGraphModel* g_vk_graph_models[PRISM_VK_GRAPH_MAX_MODELS];

static const PrismSpirvModuleDesc kPrismSpirvGraphModules[PRISM_VK_SPV_GRAPH_MODULE_COUNT] = {
    {
        "embed_f16",
        prism_vk_spv_graph_embed_f16,
        PRISM_VK_SPV_GRAPH_EMBED_F16_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_EMBED_F16_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
    {
        "rmsnorm",
        prism_vk_spv_graph_rmsnorm,
        PRISM_VK_SPV_GRAPH_RMSNORM_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_RMSNORM_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
    {
        "rope_kv8",
        prism_vk_spv_graph_rope_kv8,
        PRISM_VK_SPV_GRAPH_ROPE_KV8_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_ROPE_KV8_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
    {
        "gqa_attn_kv8",
        prism_vk_spv_graph_gqa_attn_kv8,
        PRISM_VK_SPV_GRAPH_GQA_ATTN_KV8_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_GQA_ATTN_KV8_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
    {
        "act_mul",
        prism_vk_spv_graph_act_mul,
        PRISM_VK_SPV_GRAPH_ACT_MUL_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_ACT_MUL_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
    {
        "elem_ops",
        prism_vk_spv_graph_elem_ops,
        PRISM_VK_SPV_GRAPH_ELEM_OPS_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_ELEM_OPS_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
    {
        "argmax",
        prism_vk_spv_graph_argmax,
        PRISM_VK_SPV_GRAPH_ARGMAX_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_ARGMAX_FNV1A,
        PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X, 1u, 1u
    },
};

static uint32_t vk_graph_f32_bits(float v) {
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static uint16_t vk_graph_f32_to_f16(float f) {
    uint32_t x = vk_graph_f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu);
    if (exp == 255) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_mant & 1u) != 0u)) half_mant += 1u;
        return (uint16_t)(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        half_mant += 1u;
        if (half_mant >= 0x0400u) {
            half_mant = 0u;
            new_exp += 1;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_mant);
}

static int vk_ggml_std_type_to_abi(uint32_t ggml_type, uint32_t* out_abi) {
    uint32_t abi = 0xFFFFFFFFu;
    switch (ggml_type) {
        case 0u:  abi = 6u;  break; /* F32 */
        case 1u:  abi = 0u;  break; /* F16 */
        case 2u:  abi = 2u;  break; /* Q4_0 */
        case 3u:  abi = 14u; break; /* Q4_1 */
        case 6u:  abi = 7u;  break; /* Q5_0 */
        case 7u:  abi = 8u;  break; /* Q5_1 */
        case 8u:  abi = 3u;  break; /* Q8_0 */
        case 10u: abi = 15u; break; /* Q2_K */
        case 11u: abi = 9u;  break; /* Q3_K */
        case 12u: abi = 4u;  break; /* Q4_K */
        case 13u: abi = 10u; break; /* Q5_K */
        case 14u: abi = 5u;  break; /* Q6_K */
        case 16u: abi = 16u; break; /* IQ2_XXS */
        case 17u: abi = 17u; break; /* IQ2_XS */
        case 18u: abi = 18u; break; /* IQ3_XXS */
        case 19u: abi = 19u; break; /* IQ1_S */
        case 20u: abi = 11u; break; /* IQ4_NL */
        case 21u: abi = 20u; break; /* IQ3_S */
        case 22u: abi = 21u; break; /* IQ2_S */
        case 23u: abi = 12u; break; /* IQ4_XS */
        case 29u: abi = 22u; break; /* IQ1_M */
        case 30u: abi = 1u;  break; /* BF16 */
        case 34u: abi = 23u; break; /* TQ1_0 */
        case 35u: abi = 24u; break; /* TQ2_0 */
        case 39u: abi = 13u; break; /* MXFP4 */
        default: return 0;
    }
    if (abi >= PRISM_VK_GGML_KIND_COUNT) return 0;
    *out_abi = abi;
    return 1;
}

static int vk_graph_resolve_ggml_geom(
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t std_ggml_type,
    uint32_t* out_abi,
    uint8_t* out_pipe_idx,
    uint32_t* out_row_bytes,
    size_t* out_total_bytes
) {
    if (out_dim == 0u || in_dim == 0u) return 0;
    uint32_t abi = 0u;
    if (!vk_ggml_std_type_to_abi(std_ggml_type, &abi)) return 0;
    const VkGgmlFormatMeta meta = k_vk_ggml_meta[abi];
    if (meta.block_elems == 0u || meta.block_bytes == 0u || meta.pipe_idx >= PRISM_VK_GGML_PIPE_COUNT) {
        return 0;
    }
    if ((in_dim % (uint32_t)meta.block_elems) != 0u) return 0;
    uint64_t nb = (uint64_t)in_dim / (uint64_t)meta.block_elems;
    uint64_t row_bytes64 = nb * (uint64_t)meta.block_bytes;
    if (row_bytes64 == 0u || row_bytes64 > 0xFFFFFFFFull) return 0;
    uint64_t total_bytes64 = (uint64_t)out_dim * row_bytes64;
    if (total_bytes64 == 0u || total_bytes64 > 0xFFFFFFFFull) return 0;
    *out_abi = abi;
    *out_pipe_idx = meta.pipe_idx;
    *out_row_bytes = (uint32_t)row_bytes64;
    *out_total_bytes = (size_t)total_bytes64;
    return 1;
}

static void vk_graph_destroy_pipelines_unlocked(void) {
    if (g_vk_graph.cached_device != VK_NULL_HANDLE &&
        g_vk_graph.cached_device == g_vk.device &&
        g_vk.device != VK_NULL_HANDLE) {
        if (g_vk.api.destroy_pipeline) {
            for (size_t i = 0u; i < PRISM_VK_SPV_GRAPH_MODULE_COUNT; ++i) {
                if (g_vk_graph.pipes[i] != VK_NULL_HANDLE) {
                    g_vk.api.destroy_pipeline(g_vk.device, g_vk_graph.pipes[i], NULL);
                }
            }
        }
        if (g_vk.api.destroy_pipeline_layout) {
            VkPipelineLayout pls[7] = {
                g_vk_graph.pl_embed, g_vk_graph.pl_rmsnorm, g_vk_graph.pl_rope,
                g_vk_graph.pl_attn, g_vk_graph.pl_act, g_vk_graph.pl_elem, g_vk_graph.pl_argmax
            };
            for (size_t i = 0u; i < 7u; ++i) {
                if (pls[i] != VK_NULL_HANDLE) {
                    g_vk.api.destroy_pipeline_layout(g_vk.device, pls[i], NULL);
                }
            }
        }
        if (g_vk.api.destroy_descriptor_set_layout) {
            VkDescriptorSetLayout dsls[4] = {
                g_vk_graph.dsl_2, g_vk_graph.dsl_3, g_vk_graph.dsl_7, g_vk_graph.dsl_9
            };
            for (size_t i = 0u; i < 4u; ++i) {
                if (dsls[i] != VK_NULL_HANDLE) {
                    g_vk.api.destroy_descriptor_set_layout(g_vk.device, dsls[i], NULL);
                }
            }
        }
    }
    memset(&g_vk_graph, 0, sizeof(g_vk_graph));
}

static int vk_graph_create_dsl_and_pl(
    uint32_t binding_count,
    VkDescriptorSetLayout* out_dsl
) {
    VkDescriptorSetLayoutBinding bindings[9];
    if (binding_count == 0u || binding_count > 9u) return -1;
    for (uint32_t i = 0u; i < binding_count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0u, binding_count, bindings
    };
    return (g_vk.api.create_descriptor_set_layout(g_vk.device, &dsl_ci, NULL, out_dsl) == VK_SUCCESS)
        ? 0 : -1;
}

static int vk_graph_create_pl(
    VkDescriptorSetLayout dsl,
    uint32_t pc_bytes,
    VkPipelineLayout* out_pl
) {
    VkPushConstantRange pc_range = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, pc_bytes };
    VkPipelineLayoutCreateInfo pl_ci = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0u,
        1u, &dsl, pc_bytes > 0u ? 1u : 0u, pc_bytes > 0u ? &pc_range : NULL
    };
    return (g_vk.api.create_pipeline_layout(g_vk.device, &pl_ci, NULL, out_pl) == VK_SUCCESS)
        ? 0 : -1;
}

static int vk_graph_ensure_pipelines_unlocked(void) {
    if (!g_vk.ready || g_vk.device == VK_NULL_HANDLE || g_vk.queue == VK_NULL_HANDLE) return -1;
    if (!g_vk.cmd_copy_buffer || !g_vk.api.cmd_fill_buffer ||
        !g_vk.api.create_descriptor_pool || !g_vk.api.destroy_descriptor_pool ||
        !g_vk.api.allocate_descriptor_sets || !g_vk.api.update_descriptor_sets ||
        !g_vk.api.create_command_pool || !g_vk.api.destroy_command_pool ||
        !g_vk.api.allocate_command_buffers || !g_vk.api.begin_command_buffer ||
        !g_vk.api.end_command_buffer || !g_vk.api.reset_command_buffer ||
        !g_vk.api.cmd_bind_pipeline || !g_vk.api.cmd_bind_descriptor_sets ||
        !g_vk.api.cmd_push_constants || !g_vk.api.cmd_dispatch ||
        !g_vk.api.cmd_pipeline_barrier || !g_vk.api.create_fence ||
        !g_vk.api.destroy_fence || !g_vk.api.reset_fences ||
        !g_vk.api.wait_for_fences || !g_vk.api.queue_submit ||
        !g_vk.api.device_wait_idle || !g_vk.api.queue_wait_idle ||
        g_vk.iq_table_handle == 0u || !vk_find_slot_unlocked(g_vk.iq_table_handle)) {
        return -1;
    }
    if (g_vk_graph.initialized && g_vk_graph.cached_device == g_vk.device) {
        return 0;
    }
    if (g_vk_graph.initialized) {
        vk_graph_destroy_pipelines_unlocked();
    }

    if (vk_graph_create_dsl_and_pl(2u, &g_vk_graph.dsl_2) != 0 ||
        vk_graph_create_dsl_and_pl(3u, &g_vk_graph.dsl_3) != 0 ||
        vk_graph_create_dsl_and_pl(7u, &g_vk_graph.dsl_7) != 0 ||
        vk_graph_create_dsl_and_pl(9u, &g_vk_graph.dsl_9) != 0 ||
        vk_graph_create_pl(g_vk.dsl_q, 20u, &g_vk_graph.pl_embed) != 0 ||
        vk_graph_create_pl(g_vk_graph.dsl_3, 24u, &g_vk_graph.pl_rmsnorm) != 0 ||
        vk_graph_create_pl(g_vk_graph.dsl_9, 32u, &g_vk_graph.pl_rope) != 0 ||
        vk_graph_create_pl(g_vk_graph.dsl_7, 32u, &g_vk_graph.pl_attn) != 0 ||
        vk_graph_create_pl(g_vk_graph.dsl_3, 16u, &g_vk_graph.pl_act) != 0 ||
        vk_graph_create_pl(g_vk_graph.dsl_2, 24u, &g_vk_graph.pl_elem) != 0 ||
        vk_graph_create_pl(g_vk_graph.dsl_2, 8u, &g_vk_graph.pl_argmax) != 0) {
        g_vk_graph.cached_device = g_vk.device;
        vk_graph_destroy_pipelines_unlocked();
        return -1;
    }

    VkPipelineLayout layouts[PRISM_VK_SPV_GRAPH_MODULE_COUNT] = {
        g_vk_graph.pl_embed,
        g_vk_graph.pl_rmsnorm,
        g_vk_graph.pl_rope,
        g_vk_graph.pl_attn,
        g_vk_graph.pl_act,
        g_vk_graph.pl_elem,
        g_vk_graph.pl_argmax
    };
    g_vk_graph.cached_device = g_vk.device;
    for (size_t i = 0u; i < PRISM_VK_SPV_GRAPH_MODULE_COUNT; ++i) {
        if (vk_create_compute_pipeline_unlocked(
                &kPrismSpirvGraphModules[i], layouts[i], &g_vk_graph.pipes[i]) != 0) {
            vk_graph_destroy_pipelines_unlocked();
            return -1;
        }
    }
    g_vk_graph.initialized = 1;
    return 0;
}

static int vk_graph_track_buf(VkGraphModel* m, const VkGraphBuf* b) {
    if (m->num_bufs == m->cap_bufs) {
        uint32_t next_cap = m->cap_bufs ? (m->cap_bufs * 2u) : 128u;
        VkGraphBuf* next = (VkGraphBuf*)realloc(m->all_bufs, (size_t)next_cap * sizeof(VkGraphBuf));
        if (!next) return -1;
        m->all_bufs = next;
        m->cap_bufs = next_cap;
    }
    m->all_bufs[m->num_bufs++] = *b;
    return 0;
}

static int vk_graph_alloc_buf_unlocked(
    VkGraphModel* m,
    size_t raw_bytes,
    int host_visible_only,
    const void* init_data,
    size_t data_bytes,
    VkGraphBuf* out_buf
) {
    memset(out_buf, 0, sizeof(*out_buf));
    size_t alloc_bytes = (raw_bytes + 3u) & ~((size_t)3u);
    if (alloc_bytes == 0u) alloc_bytes = 4u;

    VkFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (g_vk.caps.supports_bda_64bit) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = NULL;
    int ok = 0;

    if (!host_visible_only) {
        if (vk_try_create_bound_buf_unlocked(
                alloc_bytes, usage,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0u, 1, init_data, data_bytes, 0, &buf, &mem, &mapped) == 0) {
            ok = 1;
        }
        if (!ok &&
            vk_try_create_bound_buf_unlocked(
                alloc_bytes, usage,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, 0,
                init_data, data_bytes, init_data != NULL ? 1 : 0,
                &buf, &mem, &mapped) == 0) {
            ok = 1;
        }
    }

    if (!ok &&
        vk_try_create_bound_buf_unlocked(
            alloc_bytes, usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            host_visible_only ? 0u : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            1, init_data, data_bytes, 0, &buf, &mem, &mapped) == 0) {
        ok = 1;
    }

    if (!ok) return -1;

    out_buf->buf = buf;
    out_buf->mem = mem;
    out_buf->size = alloc_bytes;
    out_buf->mapped = mapped;
    if (vk_graph_track_buf(m, out_buf) != 0) {
        if (mapped && g_vk.api.unmap_memory) g_vk.api.unmap_memory(g_vk.device, mem);
        g_vk.api.destroy_buffer(g_vk.device, buf, NULL);
        g_vk.api.free_memory(g_vk.device, mem, NULL);
        memset(out_buf, 0, sizeof(*out_buf));
        return -1;
    }
    return 0;
}

static int vk_graph_upload_embed_f16_unlocked(
    VkGraphModel* m,
    const float* embed_tokens,
    uint32_t vocab_size,
    uint32_t hidden_size
) {
    size_t total_elems = (size_t)vocab_size * (size_t)hidden_size;
    size_t total_bytes = total_elems * sizeof(uint16_t);
    if (vk_graph_alloc_buf_unlocked(m, total_bytes, 0, NULL, 0u, &m->embed_f16) != 0) {
        return -1;
    }

    if (m->embed_f16.mapped != NULL) {
        uint32_t* dst = (uint32_t*)m->embed_f16.mapped;
        size_t total_pairs = total_elems / 2u;
        for (size_t p = 0u; p < total_pairs; ++p) {
            uint16_t lo = vk_graph_f32_to_f16(embed_tokens[p * 2u]);
            uint16_t hi = vk_graph_f32_to_f16(embed_tokens[p * 2u + 1u]);
            dst[p] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        if (m->embed_f16.size > total_bytes) {
            memset((uint8_t*)m->embed_f16.mapped + total_bytes, 0, m->embed_f16.size - total_bytes);
        }
        return 0;
    }

    size_t stage_bytes = (m->embed_f16.size < PRISM_VK_STAGING_MAX_BYTES)
        ? m->embed_f16.size : PRISM_VK_STAGING_MAX_BYTES;
    if (vk_ensure_staging_unlocked(stage_bytes) != 0) return -1;

    size_t cap_bytes = g_vk.staging_cap & ~((size_t)3u);
    if (cap_bytes < 4u) return -1;
    for (size_t byte_off = 0u; byte_off < m->embed_f16.size; byte_off += cap_bytes) {
        size_t chunk_bytes = m->embed_f16.size - byte_off;
        if (chunk_bytes > cap_bytes) chunk_bytes = cap_bytes;

        size_t data_rem = (byte_off < total_bytes) ? (total_bytes - byte_off) : 0u;
        size_t conv_bytes = (data_rem < chunk_bytes) ? data_rem : chunk_bytes;
        size_t conv_pairs = conv_bytes / 4u;
        size_t base_pair = byte_off / 4u;
        uint32_t* stg = (uint32_t*)g_vk.staging_mapped;
        for (size_t p = 0u; p < conv_pairs; ++p) {
            size_t idx = (base_pair + p) * 2u;
            uint16_t lo = vk_graph_f32_to_f16(embed_tokens[idx]);
            uint16_t hi = vk_graph_f32_to_f16(embed_tokens[idx + 1u]);
            stg[p] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        if (conv_bytes < chunk_bytes) {
            memset((uint8_t*)g_vk.staging_mapped + conv_bytes, 0, chunk_bytes - conv_bytes);
        }

        if (g_vk.api.reset_command_buffer(g_vk.cmd_buf, 0u) != VK_SUCCESS) return -1;
        VkCommandBufferBeginInfo bi = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL
        };
        if (g_vk.api.begin_command_buffer(g_vk.cmd_buf, &bi) != VK_SUCCESS) return -1;
        PrismVkBufferCopy region = { 0u, (VkDeviceSize)byte_off, (VkDeviceSize)chunk_bytes };
        g_vk.cmd_copy_buffer(g_vk.cmd_buf, g_vk.staging_buf, m->embed_f16.buf, 1u, &region);
        VkMemoryBarrier mb = {
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            PRISM_VK_ACCESS_TRANSFER_WRITE_BIT_EX,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
        };
        g_vk.api.cmd_pipeline_barrier(
            g_vk.cmd_buf, PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT_EX, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0u, 1u, &mb, 0u, NULL, 0u, NULL);
        if (g_vk.api.end_command_buffer(g_vk.cmd_buf) != VK_SUCCESS) return -1;
        if (g_vk.api.reset_fences(g_vk.device, 1u, &g_vk.fence) != VK_SUCCESS) return -1;
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0u, NULL, NULL, 1u, &g_vk.cmd_buf, 0u, NULL };
        if (g_vk.api.queue_submit(g_vk.queue, 1u, &si, g_vk.fence) != VK_SUCCESS) return -1;
        int32_t wr = g_vk.api.wait_for_fences(g_vk.device, 1u, &g_vk.fence, VK_TRUE, PRISM_VK_GRAPH_FENCE_TIMEOUT_NS);
        if (wr != VK_SUCCESS) {
            vk_recover_wait_failure_unlocked(wr);
            return -1;
        }
    }
    return 0;
}

static int vk_graph_upload_weight_op(
    VkGraphModel* m,
    const void* src_data,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t std_ggml_type,
    VkGraphWeightOp* out_op
) {
    memset(out_op, 0, sizeof(*out_op));
    size_t total_bytes = 0u;
    if (!vk_graph_resolve_ggml_geom(
            out_dim, in_dim, std_ggml_type,
            &out_op->abi_kind, &out_op->pipe_idx, &out_op->row_bytes, &total_bytes)) {
        return -1;
    }
    out_op->out_dim = out_dim;
    out_op->in_dim = in_dim;
    return vk_graph_alloc_buf_unlocked(m, total_bytes, 0, src_data, total_bytes, &out_op->w);
}

static void vk_graph_bind_set_bufs(
    VkDescriptorSet ds,
    const VkGraphBuf* const* bufs,
    uint32_t count
) {
    VkDescriptorBufferInfo dbis[9];
    VkWriteDescriptorSet writes[9];
    for (uint32_t i = 0u; i < count; ++i) {
        dbis[i].buffer = bufs[i]->buf;
        dbis[i].offset = 0u;
        dbis[i].range = (VkDeviceSize)bufs[i]->size;
        memset(&writes[i], 0, sizeof(writes[i]));
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    g_vk.api.update_descriptor_sets(g_vk.device, count, writes, 0u, NULL);
}

static int vk_graph_alloc_ds(VkDescriptorPool pool, VkDescriptorSetLayout dsl, VkDescriptorSet* out_ds) {
    VkDescriptorSetAllocateInfo ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1u, &dsl
    };
    return (g_vk.api.allocate_descriptor_sets(g_vk.device, &ai, out_ds) == VK_SUCCESS) ? 0 : -1;
}

static int vk_graph_alloc_and_bind_gemv_ds(
    VkDescriptorPool pool,
    const VkGraphBuf* x_buf,
    const VkGraphBuf* w_buf,
    const VkGraphBuf* y_buf,
    const VkGraphBuf* iq_buf,
    VkDescriptorSet* out_ds
) {
    if (vk_graph_alloc_ds(pool, g_vk.dsl_q, out_ds) != 0) return -1;
    const VkGraphBuf* bufs[4] = { x_buf, w_buf, y_buf, iq_buf };
    vk_graph_bind_set_bufs(*out_ds, bufs, 4u);
    return 0;
}

static void vk_graph_cmd_barrier_compute(VkCommandBuffer cb) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };
    g_vk.api.cmd_pipeline_barrier(
        cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &mb, 0u, NULL, 0u, NULL);
}

static void vk_graph_cmd_embed_f16(
    const VkGraphModel* m,
    VkCommandBuffer cb,
    uint32_t batch_size,
    uint32_t use_token_ids
) {
    uint32_t pc[5] = {
        m->cfg.hidden_size,
        m->cfg.vocab_size,
        use_token_ids,
        vk_graph_f32_bits(m->eff_embed_scale),
        0u
    };
    uint32_t gx = ((m->cfg.hidden_size >> 1) + 31u) / 32u;
    g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_EMBED_F16]);
    g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_embed, 0u, 1u, &m->ds_embed, 0u, NULL);
    g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_embed, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 20u, pc);
    g_vk.api.cmd_dispatch(cb, gx, batch_size, 1u);
    vk_graph_cmd_barrier_compute(cb);
}

static void vk_graph_cmd_rmsnorm(
    VkCommandBuffer cb,
    VkDescriptorSet ds,
    uint32_t num_rows,
    uint32_t dim,
    float eps,
    uint32_t row_stride
) {
    uint32_t pc[6] = {
        num_rows, dim, vk_graph_f32_bits(eps), 0u, row_stride, 0u
    };
    g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_RMSNORM]);
    g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_rmsnorm, 0u, 1u, &ds, 0u, NULL);
    g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_rmsnorm, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u, pc);
    g_vk.api.cmd_dispatch(cb, num_rows, 1u, 1u);
    vk_graph_cmd_barrier_compute(cb);
}

static void vk_graph_cmd_gemv(
    VkCommandBuffer cb,
    const VkGraphWeightOp* op,
    VkDescriptorSet ds,
    uint32_t batch_size
) {
    if (batch_size >= 4u && op->abi_kind == 6u) {
        VkPipeline gemm_pipe = vk_select_gemm_pipeline_unlocked(batch_size, op->out_dim, op->in_dim);
        if (gemm_pipe != VK_NULL_HANDLE) {
            uint32_t gy = (batch_size + PRISM_VK_SPV_GRAPH_GEMM_TILE_M - 1u) / PRISM_VK_SPV_GRAPH_GEMM_TILE_M;
            uint32_t max_wg_x = (g_vk.max_workgroup_count_x > 0u) ? g_vk.max_workgroup_count_x : 65535u;
            g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe);
            g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout_q, 0u, 1u, &ds, 0u, NULL);
            for (uint32_t n_off = 0u; n_off < op->out_dim; ) {
                uint32_t tiles_x = (op->out_dim - n_off + PRISM_VK_SPV_GRAPH_GEMM_TILE_N - 1u) / PRISM_VK_SPV_GRAPH_GEMM_TILE_N;
                if (tiles_x > max_wg_x) tiles_x = max_wg_x;
                uint32_t pc[6] = { batch_size, op->out_dim, op->in_dim, n_off, 0u, 0u };
                g_vk.api.cmd_push_constants(cb, g_vk.pipe_layout_q, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u, pc);
                g_vk.api.cmd_dispatch(cb, tiles_x, gy, 1u);
                uint32_t adv = tiles_x * PRISM_VK_SPV_GRAPH_GEMM_TILE_N;
                if (adv >= op->out_dim - n_off) break;
                n_off += adv;
            }
            vk_graph_cmd_barrier_compute(cb);
            return;
        }
    }
    uint32_t max_rows = vk_effective_max_dispatch_rows_unlocked();
    g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.ggml_pipelines[op->pipe_idx]);
    g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipe_layout_q, 0u, 1u, &ds, 0u, NULL);
    for (uint32_t off = 0u; off < op->out_dim; ) {
        uint32_t rem = op->out_dim - off;
        uint32_t rows = (rem > max_rows) ? max_rows : rem;
        uint32_t pc[6] = { op->out_dim, op->in_dim, off, op->row_bytes, op->abi_kind, 0u };
        g_vk.api.cmd_push_constants(cb, g_vk.pipe_layout_q, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u, pc);
        g_vk.api.cmd_dispatch(cb, rows, batch_size, 1u);
        if (rows == rem) break;
        off += rows;
    }
    vk_graph_cmd_barrier_compute(cb);
}

static void vk_graph_cmd_elem_ops(
    VkCommandBuffer cb,
    VkDescriptorSet ds,
    uint32_t num_rows,
    uint32_t dim,
    uint32_t mode,
    float scale0,
    float scale1,
    uint32_t src_row_offset
) {
    uint32_t total = num_rows * dim;
    uint32_t gx = (total + 31u) / 32u;
    uint32_t pc[6] = {
        num_rows, dim, mode, vk_graph_f32_bits(scale0), vk_graph_f32_bits(scale1), src_row_offset
    };
    g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_ELEM_OPS]);
    g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_elem, 0u, 1u, &ds, 0u, NULL);
    g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_elem, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u, pc);
    g_vk.api.cmd_dispatch(cb, gx, 1u, 1u);
    vk_graph_cmd_barrier_compute(cb);
}

static void vk_graph_cmd_act_mul(
    const VkGraphModel* m,
    VkCommandBuffer cb,
    uint32_t n_elems
) {
    uint32_t gx = (n_elems + 31u) / 32u;
    float eff_lim = (m->cfg.swiglu_limit > 0.0f) ? m->cfg.swiglu_limit : 0.0f;
    uint32_t pc[4] = { n_elems, m->eff_act_kind, vk_graph_f32_bits(eff_lim), 0u };
    g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_ACT_MUL]);
    g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_act, 0u, 1u, &m->ds_act_mul, 0u, NULL);
    g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_act, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, pc);
    g_vk.api.cmd_dispatch(cb, gx, 1u, 1u);
    vk_graph_cmd_barrier_compute(cb);
}

static void vk_graph_cmd_layer(
    const VkGraphModel* m,
    VkCommandBuffer cb,
    uint32_t layer_idx,
    uint32_t batch_size
) {
    const VkGraphLayer* lb = &m->layers[layer_idx];
    uint32_t h = m->cfg.hidden_size;
    uint32_t nq = m->cfg.num_q_heads;
    uint32_t nkv = lb->num_kv_heads;
    uint32_t hd = lb->head_dim;
    uint32_t q_dim = nq * hd;
    uint32_t kv_dim = nkv * hd;
    float eps = m->cfg.rms_norm_eps;

    vk_graph_cmd_rmsnorm(cb, lb->ds_input_norm, batch_size, h, eps, h);

    vk_graph_cmd_gemv(cb, &lb->q, lb->ds_q, batch_size);
    vk_graph_cmd_gemv(cb, &lb->k, lb->ds_k, batch_size);
    vk_graph_cmd_gemv(cb, &lb->v, lb->ds_v, batch_size);

    if (lb->ds_q_b != VK_NULL_HANDLE) vk_graph_cmd_elem_ops(cb, lb->ds_q_b, batch_size, q_dim, 1u, 0.0f, 0.0f, 0u);
    if (lb->ds_k_b != VK_NULL_HANDLE) vk_graph_cmd_elem_ops(cb, lb->ds_k_b, batch_size, kv_dim, 1u, 0.0f, 0.0f, 0u);
    if (lb->ds_v_b != VK_NULL_HANDLE) vk_graph_cmd_elem_ops(cb, lb->ds_v_b, batch_size, kv_dim, 1u, 0.0f, 0.0f, 0u);

    if (lb->ds_q_norm != VK_NULL_HANDLE) vk_graph_cmd_rmsnorm(cb, lb->ds_q_norm, batch_size * nq, hd, eps, 0u);
    if (lb->ds_k_norm != VK_NULL_HANDLE) vk_graph_cmd_rmsnorm(cb, lb->ds_k_norm, batch_size * nkv, hd, eps, 0u);

    {
        uint32_t rope_pc[8] = {
            nq, nkv, hd, lb->rot_dim, lb->rope_flags,
            vk_graph_f32_bits(eps), m->cfg.max_seq_len, 0u
        };
        g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_ROPE_KV8]);
        g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_rope, 0u, 1u, &lb->ds_rope, 0u, NULL);
        g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_rope, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 32u, rope_pc);
        g_vk.api.cmd_dispatch(cb, nq + nkv, batch_size, 1u);
        vk_graph_cmd_barrier_compute(cb);
    }

    {
        float softcap = (m->cfg.attn_logit_softcap > 0.0f) ? m->cfg.attn_logit_softcap : 0.0f;
        uint32_t attn_pc[8] = {
            nq, nkv, hd, lb->sliding_window,
            vk_graph_f32_bits(lb->attn_scale), vk_graph_f32_bits(softcap),
            m->cfg.max_seq_len, 0u
        };
        g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_GQA_ATTN_KV8]);
        g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_attn, 0u, 1u, &lb->ds_attn, 0u, NULL);
        g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_attn, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 32u, attn_pc);
        g_vk.api.cmd_dispatch(cb, nq, batch_size, 1u);
        vk_graph_cmd_barrier_compute(cb);
    }

    vk_graph_cmd_gemv(cb, &lb->o, lb->ds_o, batch_size);
    if (lb->ds_o_b != VK_NULL_HANDLE) vk_graph_cmd_elem_ops(cb, lb->ds_o_b, batch_size, h, 1u, 0.0f, 0.0f, 0u);
    if (lb->ds_attn_post_norm != VK_NULL_HANDLE) vk_graph_cmd_rmsnorm(cb, lb->ds_attn_post_norm, batch_size, h, eps, h);
    vk_graph_cmd_elem_ops(cb, m->ds_res_add, batch_size, h, 0u, 1.0f, 1.0f, 0u);

    vk_graph_cmd_rmsnorm(cb, lb->ds_post_attn_norm, batch_size, h, eps, h);
    vk_graph_cmd_gemv(cb, &lb->gate, lb->ds_gate, batch_size);
    vk_graph_cmd_gemv(cb, &lb->up, lb->ds_up, batch_size);
    vk_graph_cmd_act_mul(m, cb, batch_size * lb->inter_dim);
    vk_graph_cmd_gemv(cb, &lb->down, lb->ds_down, batch_size);
    if (lb->ds_mlp_post_norm != VK_NULL_HANDLE) vk_graph_cmd_rmsnorm(cb, lb->ds_mlp_post_norm, batch_size, h, eps, h);
    vk_graph_cmd_elem_ops(cb, m->ds_res_add, batch_size, h, 0u, lb->layer_scalar, lb->layer_scalar, 0u);
}

static void vk_graph_cmd_head(
    const VkGraphModel* m,
    VkCommandBuffer cb,
    uint32_t prefill_last_row,
    int is_prefill,
    int hidden_only
) {
    uint32_t h = m->cfg.hidden_size;
    uint32_t v = m->cfg.vocab_size;
    float eps = m->cfg.rms_norm_eps;

    if (is_prefill) {
        vk_graph_cmd_elem_ops(cb, m->ds_extract_last, 1u, h, 3u, 0.0f, 0.0f, prefill_last_row);
        vk_graph_cmd_rmsnorm(cb, m->ds_final_norm_prefill, 1u, h, eps, h);
    } else {
        vk_graph_cmd_rmsnorm(cb, m->ds_final_norm_decode, 1u, h, eps, h);
    }

    if (hidden_only) {
        PrismVkBufferCopy reg = { 0u, 0u, (VkDeviceSize)h * sizeof(float) };
        g_vk.cmd_copy_buffer(cb, m->act_last_hidden.buf, m->hidden_stage.buf, 1u, &reg);
        VkMemoryBarrier mb = {
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            PRISM_VK_ACCESS_TRANSFER_WRITE_BIT_EX, PRISM_VK_ACCESS_HOST_READ_BIT_EX
        };
        g_vk.api.cmd_pipeline_barrier(
            cb, PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT_EX, PRISM_VK_PIPELINE_STAGE_HOST_BIT_EX,
            0u, 1u, &mb, 0u, NULL, 0u, NULL);
        return;
    }

    vk_graph_cmd_gemv(cb, &m->lm_head, m->ds_lm_head, 1u);
    if (m->cfg.final_logit_softcap > 0.0f) {
        vk_graph_cmd_elem_ops(cb, m->ds_softcap, 1u, v, 2u, m->cfg.final_logit_softcap, 0.0f, 0u);
    }

    {
        uint32_t am_pc[2] = { v, 0u };
        g_vk.api.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pipes[PRISM_VK_GRAPH_PIPE_ARGMAX]);
        g_vk.api.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk_graph.pl_argmax, 0u, 1u, &m->ds_argmax, 0u, NULL);
        g_vk.api.cmd_push_constants(cb, g_vk_graph.pl_argmax, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 8u, am_pc);
        g_vk.api.cmd_dispatch(cb, 1u, 1u, 1u);
        vk_graph_cmd_barrier_compute(cb);
    }
}

static int vk_graph_submit_and_wait_unlocked(const VkGraphModel* m, VkCommandBuffer cb) {
    if (g_vk.api.reset_fences(g_vk.device, 1u, &m->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0u, NULL, NULL, 1u, &cb, 0u, NULL };
    if (g_vk.api.queue_submit(g_vk.queue, 1u, &si, m->fence) != VK_SUCCESS) return -1;
    int32_t wr = g_vk.api.wait_for_fences(g_vk.device, 1u, &m->fence, VK_TRUE, PRISM_VK_GRAPH_FENCE_TIMEOUT_NS);
    if (wr != VK_SUCCESS) {
        vk_recover_wait_failure_unlocked(wr);
        return -1;
    }
    return 0;
}

static void vk_graph_volatile_zero(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0u) return;
    volatile uint8_t* p = (volatile uint8_t*)ptr;
    for (size_t i = 0u; i < bytes; ++i) {
        p[i] = 0u;
    }
}

static size_t vk_graph_scratch_buf_list(const VkGraphModel* m, const VkGraphBuf** out_bufs) {
    const VkGraphBuf* list[16] = {
        &m->act_x, &m->act_xb, &m->act_q, &m->act_k, &m->act_v,
        &m->act_attn, &m->act_g, &m->act_u, &m->act_mlp,
        &m->act_last_hidden, &m->act_logits,
        &m->step_params, &m->token_ids_stage, &m->argmax_stage,
        &m->logits_stage, &m->hidden_stage
    };
    for (size_t i = 0u; i < 16u; ++i) out_bufs[i] = list[i];
    return 16u;
}

static int vk_graph_record_zero_cmd_unlocked(
    const VkGraphModel* m,
    VkCommandBuffer cb,
    int include_scratch
) {
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0u, NULL };
    if (g_vk.api.begin_command_buffer(cb, &bi) != VK_SUCCESS) return -1;
    uint32_t nl = m->cfg.num_layers;
    for (uint32_t l = 0u; l < nl; ++l) {
        const VkGraphLayer* lb = &m->layers[l];
        const VkGraphBuf* kv_bufs[4] = {
            &lb->kv_k_i8, &lb->kv_k_scale, &lb->kv_v_i8, &lb->kv_v_scale
        };
        for (size_t k = 0u; k < 4u; ++k) {
            if (kv_bufs[k]->buf != VK_NULL_HANDLE && kv_bufs[k]->size > 0u) {
                g_vk.api.cmd_fill_buffer(cb, kv_bufs[k]->buf, 0u, VK_WHOLE_SIZE, 0u);
            }
        }
    }
    if (include_scratch) {
        const VkGraphBuf* scratch_bufs[16];
        size_t n_scratch = vk_graph_scratch_buf_list(m, scratch_bufs);
        for (size_t i = 0u; i < n_scratch; ++i) {
            if (scratch_bufs[i]->buf != VK_NULL_HANDLE && scratch_bufs[i]->size > 0u) {
                g_vk.api.cmd_fill_buffer(cb, scratch_bufs[i]->buf, 0u, VK_WHOLE_SIZE, 0u);
            }
        }
    }
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        PRISM_VK_ACCESS_TRANSFER_WRITE_BIT_EX,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
        (include_scratch ? PRISM_VK_ACCESS_HOST_READ_BIT_EX : 0u)
    };
    g_vk.api.cmd_pipeline_barrier(
        cb,
        PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT_EX,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        (include_scratch ? PRISM_VK_PIPELINE_STAGE_HOST_BIT_EX : 0u),
        0u, 1u, &mb, 0u, NULL, 0u, NULL);
    return (g_vk.api.end_command_buffer(cb) == VK_SUCCESS) ? 0 : -1;
}

static void vk_graph_volatile_zero_host_unlocked(const VkGraphModel* m) {
    uint32_t nl = m->cfg.num_layers;
    for (uint32_t l = 0u; l < nl; ++l) {
        const VkGraphLayer* lb = &m->layers[l];
        const VkGraphBuf* kv_bufs[4] = {
            &lb->kv_k_i8, &lb->kv_k_scale, &lb->kv_v_i8, &lb->kv_v_scale
        };
        for (size_t k = 0u; k < 4u; ++k) {
            vk_graph_volatile_zero(kv_bufs[k]->mapped, kv_bufs[k]->size);
        }
    }
    const VkGraphBuf* scratch_bufs[16];
    size_t n_scratch = vk_graph_scratch_buf_list(m, scratch_bufs);
    for (size_t i = 0u; i < n_scratch; ++i) {
        vk_graph_volatile_zero(scratch_bufs[i]->mapped, scratch_bufs[i]->size);
    }
}

static int vk_graph_record_static_cmds_unlocked(VkGraphModel* m) {
    uint32_t nl = m->cfg.num_layers;
    m->num_decode_cmds = (nl > PRISM_VK_GRAPH_TDR_LAYER_SPLIT) ? 2u : 1u;
    uint32_t split = (m->num_decode_cmds == 2u) ? (nl / 2u) : nl;

    for (uint32_t c = 0u; c < m->num_decode_cmds; ++c) {
        VkCommandBuffer cb = m->decode_cmds[c];
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0u, NULL };
        if (g_vk.api.begin_command_buffer(cb, &bi) != VK_SUCCESS) return -1;
        uint32_t l_begin = (c == 0u) ? 0u : split;
        uint32_t l_end = (c == 0u) ? split : nl;
        if (c == 0u) {
            vk_graph_cmd_embed_f16(m, cb, 1u, 0u);
        }
        for (uint32_t l = l_begin; l < l_end; ++l) {
            vk_graph_cmd_layer(m, cb, l, 1u);
        }
        if (c + 1u == m->num_decode_cmds) {
            vk_graph_cmd_head(m, cb, 0u, 0, 0);
        }
        if (g_vk.api.end_command_buffer(cb) != VK_SUCCESS) return -1;
    }

    {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0u, NULL };
        if (g_vk.api.begin_command_buffer(m->copy_logits_cmd, &bi) != VK_SUCCESS) return -1;
        PrismVkBufferCopy reg = { 0u, 0u, (VkDeviceSize)m->cfg.vocab_size * sizeof(float) };
        g_vk.cmd_copy_buffer(m->copy_logits_cmd, m->act_logits.buf, m->logits_stage.buf, 1u, &reg);
        VkMemoryBarrier mb = {
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
            PRISM_VK_ACCESS_TRANSFER_WRITE_BIT_EX, PRISM_VK_ACCESS_HOST_READ_BIT_EX
        };
        g_vk.api.cmd_pipeline_barrier(
            m->copy_logits_cmd, PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT_EX, PRISM_VK_PIPELINE_STAGE_HOST_BIT_EX,
            0u, 1u, &mb, 0u, NULL, 0u, NULL);
        if (g_vk.api.end_command_buffer(m->copy_logits_cmd) != VK_SUCCESS) return -1;
    }

    if (vk_graph_record_zero_cmd_unlocked(m, m->reset_kv_cmd, 0) != 0 ||
        vk_graph_record_zero_cmd_unlocked(m, m->secure_zero_cmd, 1) != 0) {
        return -1;
    }
    return 0;
}

static void vk_graph_free_model_unlocked(VkGraphModel* m) {
    if (!m) return;
    if (g_vk.device != VK_NULL_HANDLE) {
        if (g_vk.queue != VK_NULL_HANDLE && g_vk.api.queue_wait_idle) {
            (void)g_vk.api.queue_wait_idle(g_vk.queue);
        }
        if (g_vk.api.device_wait_idle) {
            (void)g_vk.api.device_wait_idle(g_vk.device);
        }
        if (m->fence != VK_NULL_HANDLE && g_vk.api.destroy_fence) {
            g_vk.api.destroy_fence(g_vk.device, m->fence, NULL);
        }
        if (m->cmd_pool != VK_NULL_HANDLE && g_vk.api.free_command_buffers) {
            VkCommandBuffer cbs[7] = {
                m->decode_cmds[0], m->decode_cmds[1],
                m->prefill_cmds[0], m->prefill_cmds[1],
                m->copy_logits_cmd, m->reset_kv_cmd, m->secure_zero_cmd
            };
            for (size_t i = 0u; i < 7u; ++i) {
                if (cbs[i] != NULL) {
                    g_vk.api.free_command_buffers(g_vk.device, m->cmd_pool, 1u, &cbs[i]);
                }
            }
        }
        if (m->cmd_pool != VK_NULL_HANDLE && g_vk.api.destroy_command_pool) {
            g_vk.api.destroy_command_pool(g_vk.device, m->cmd_pool, NULL);
        }
        if (m->desc_pool != VK_NULL_HANDLE && g_vk.api.destroy_descriptor_pool) {
            g_vk.api.destroy_descriptor_pool(g_vk.device, m->desc_pool, NULL);
        }
        for (uint32_t i = 0u; i < m->num_bufs; ++i) {
            VkGraphBuf* b = &m->all_bufs[i];
            if (b->mapped && b->mem != VK_NULL_HANDLE && g_vk.api.unmap_memory) {
                g_vk.api.unmap_memory(g_vk.device, b->mem);
            }
            if (b->buf != VK_NULL_HANDLE && g_vk.api.destroy_buffer) {
                g_vk.api.destroy_buffer(g_vk.device, b->buf, NULL);
            }
            if (b->mem != VK_NULL_HANDLE && g_vk.api.free_memory) {
                g_vk.api.free_memory(g_vk.device, b->mem, NULL);
            }
        }
    }
    free(m->all_bufs);
    free(m->layers);
    free(m);
}

static VkGraphModel* vk_graph_lookup_unlocked(uint64_t model_handle) {
    if (model_handle == 0u || model_handle > PRISM_VK_GRAPH_MAX_MODELS) return NULL;
    return g_vk_graph_models[model_handle - 1u];
}

static int vk_graph_validate_and_precompute(
    const PrismMetalModelConfig* cfg,
    const float* embed_tokens,
    const float* final_norm,
    const uint8_t* lm_head_w,
    uint32_t lm_head_quant_mode,
    const PrismMetalLayerDesc* layers,
    uint32_t max_wg_x,
    uint32_t* out_max_q_dim,
    uint32_t* out_max_kv_dim,
    uint32_t* out_max_inter,
    uint32_t* out_max_prefill_chunk
) {
    if (!cfg || !layers || !embed_tokens || !final_norm) return 0;
    if (cfg->num_layers == 0u || cfg->vocab_size == 0u || cfg->hidden_size == 0u ||
        cfg->intermediate_size == 0u || cfg->max_seq_len == 0u || cfg->num_q_heads == 0u) {
        return 0;
    }
    if ((cfg->hidden_size & 1u) != 0u) return 0;
    if (cfg->head_dim == 0u || cfg->head_dim > 256u || (cfg->head_dim & 3u) != 0u) return 0;
    if (cfg->moe_num_experts > 0u || cfg->ple_dim > 0u ||
        cfg->qwen4_hc_count > 0u || cfg->attn_output_gate != 0u) {
        return 0;
    }
    if (cfg->act_kind > PRISM_METAL_ACT_GEGLU) return 0;
    if (!isfinite(cfg->rms_norm_eps) || cfg->rms_norm_eps < 0.0f ||
        !isfinite(cfg->swiglu_limit) || !isfinite(cfg->rope_attn_factor) ||
        !isfinite(cfg->embed_scale) || !isfinite(cfg->attn_logit_softcap) ||
        !isfinite(cfg->final_logit_softcap)) {
        return 0;
    }
    if (cfg->rope_attn_factor > 0.0f && fabsf(cfg->rope_attn_factor - 1.0f) > 1e-5f) {
        return 0;
    }
    if (cfg->rope_inv_freq_len > 0u && !cfg->rope_inv_freq_global && !cfg->rope_inv_freq_local) {
        return 0;
    }

    uint32_t eff_wg_x = (max_wg_x > 0u) ? max_wg_x : 65535u;
    if ((((cfg->hidden_size >> 1) + 31u) / 32u) > eff_wg_x) return 0;
    if (cfg->final_logit_softcap > 0.0f && ((cfg->vocab_size + 31u) / 32u) > eff_wg_x) return 0;
    if ((uint64_t)cfg->vocab_size * (uint64_t)(cfg->hidden_size >> 1) > 0xFFFFFFFFull) return 0;

    {
        uint32_t lm_abi = 0u, lm_rb = 0u;
        uint8_t lm_pipe = 0u;
        size_t lm_bytes = 0u;
        if (lm_head_w != NULL) {
            if (lm_head_quant_mode != PRISM_METAL_QUANT_GGML) return 0;
            if (!vk_graph_resolve_ggml_geom(
                    cfg->vocab_size, cfg->hidden_size, cfg->lm_head_ggml_type,
                    &lm_abi, &lm_pipe, &lm_rb, &lm_bytes)) {
                return 0;
            }
        } else {
            if (!vk_graph_resolve_ggml_geom(
                    cfg->vocab_size, cfg->hidden_size, 1u /* F16 tied */,
                    &lm_abi, &lm_pipe, &lm_rb, &lm_bytes)) {
                return 0;
            }
        }
    }

    uint32_t max_q_dim = 0u, max_kv_dim = 0u, max_inter = cfg->intermediate_size;
    for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
        const PrismMetalLayerDesc* ld = &layers[l];
        if (ld->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || ld->kv_source_layer >= 0) return 0;
        if (!ld->input_norm || !ld->post_attn_norm) return 0;
        if (!isfinite(ld->rope_theta) || !isfinite(ld->layer_scalar)) return 0;

        uint32_t l_kv_heads = ld->num_kv_heads ? ld->num_kv_heads : cfg->num_kv_heads;
        uint32_t l_head_dim = ld->head_dim ? ld->head_dim : cfg->head_dim;
        uint32_t l_inter = ld->inter_dim ? ld->inter_dim : cfg->intermediate_size;
        if (l_kv_heads == 0u || (cfg->num_q_heads % l_kv_heads) != 0u || l_inter == 0u) return 0;
        if (l_head_dim == 0u || l_head_dim > 256u || (l_head_dim & 3u) != 0u) return 0;
        if ((uint64_t)cfg->max_seq_len * (uint64_t)l_kv_heads * (uint64_t)l_head_dim > 0xFFFFFFFFull) {
            return 0;
        }

        uint32_t raw_rot = (ld->partial_rotary_dim == PRISM_METAL_PARTIAL_ROTARY_INHERIT)
            ? cfg->partial_rotary_dim : ld->partial_rotary_dim;
        if (raw_rot != PRISM_METAL_PARTIAL_ROTARY_NOPE) {
            uint32_t eff_rot = (raw_rot > 0u) ? raw_rot : l_head_dim;
            if (eff_rot > l_head_dim || (eff_rot & 1u) != 0u) return 0;
            if (cfg->rope_inv_freq_len > 0u) {
                const float* tbl = (ld->sliding_window > 0u) ? cfg->rope_inv_freq_local : cfg->rope_inv_freq_global;
                if (tbl != NULL && cfg->rope_inv_freq_len < (eff_rot >> 1)) return 0;
            }
        }

        uint32_t q_dim = cfg->num_q_heads * l_head_dim;
        uint32_t kv_dim = l_kv_heads * l_head_dim;
        if (q_dim > max_q_dim) max_q_dim = q_dim;
        if (kv_dim > max_kv_dim) max_kv_dim = kv_dim;
        if (l_inter > max_inter) max_inter = l_inter;

        const uint32_t slots[7] = {
            PRISM_VK_GRAPH_SLOT_Q, PRISM_VK_GRAPH_SLOT_K, PRISM_VK_GRAPH_SLOT_V,
            PRISM_VK_GRAPH_SLOT_O, PRISM_VK_GRAPH_SLOT_GATE, PRISM_VK_GRAPH_SLOT_UP,
            PRISM_VK_GRAPH_SLOT_DOWN
        };
        const void* ptrs[7] = {
            ld->q_w, ld->k_w, ld->v_w, ld->o_w, ld->gate_w, ld->up_w, ld->down_w
        };
        const uint32_t odims[7] = { q_dim, kv_dim, kv_dim, cfg->hidden_size, l_inter, l_inter, cfg->hidden_size };
        const uint32_t idims[7] = { cfg->hidden_size, cfg->hidden_size, cfg->hidden_size, q_dim, cfg->hidden_size, cfg->hidden_size, l_inter };
        for (size_t s = 0u; s < 7u; ++s) {
            uint32_t sq = ld->slot_quant_types[slots[s]];
            uint32_t abi = 0u, rb = 0u;
            uint8_t pipe = 0u;
            size_t tot = 0u;
            if (!ptrs[s] || !PRISM_METAL_SLOT_IS_SET(sq) ||
                PRISM_METAL_SLOT_MODE(sq) != PRISM_METAL_QUANT_GGML) {
                return 0;
            }
            if (!vk_graph_resolve_ggml_geom(
                    odims[s], idims[s], PRISM_METAL_SLOT_GGML_TYPE(sq),
                    &abi, &pipe, &rb, &tot)) {
                return 0;
            }
        }
    }

    uint32_t max_elem_dim = cfg->hidden_size;
    if (max_q_dim > max_elem_dim) max_elem_dim = max_q_dim;
    if (max_inter > max_elem_dim) max_elem_dim = max_inter;
    if (((max_elem_dim + 31u) / 32u) > eff_wg_x) return 0;

    uint32_t chunk = (vk_select_gemm_pipeline_unlocked(4u, 16u, 16u) != VK_NULL_HANDLE)
        ? PRISM_VK_GRAPH_MAX_PREFILL_CHUNK_TILED
        : PRISM_VK_GRAPH_MAX_PREFILL_CHUNK;
    while (chunk > 1u) {
        uint64_t elem_wg = ((uint64_t)chunk * (uint64_t)max_elem_dim + 31ull) / 32ull;
        uint64_t norm_wg = (uint64_t)chunk * (uint64_t)cfg->num_q_heads;
        if (elem_wg <= (uint64_t)eff_wg_x && norm_wg <= (uint64_t)eff_wg_x) break;
        chunk >>= 1;
    }

    *out_max_q_dim = max_q_dim;
    *out_max_kv_dim = max_kv_dim;
    *out_max_inter = max_inter;
    *out_max_prefill_chunk = chunk;
    return 1;
}

static uint64_t vk_graph_create(
    const PrismMetalModelConfig* cfg,
    const float* embed_tokens,
    const float* final_norm,
    const uint8_t* lm_head_w,
    const float* lm_head_s,
    uint32_t lm_head_quant_mode,
    const PrismMetalLayerDesc* layers
) {
    (void)lm_head_s;
    vk_lock();
    if (vk_ensure_ready_unlocked() != PRISM_HAL_OK || vk_graph_ensure_pipelines_unlocked() != 0) {
        vk_unlock();
        return 0u;
    }

    uint32_t max_q_dim = 0u, max_kv_dim = 0u, max_inter = 0u, max_prefill_chunk = 0u;
    if (!vk_graph_validate_and_precompute(
            cfg, embed_tokens, final_norm, lm_head_w, lm_head_quant_mode, layers,
            g_vk.max_workgroup_count_x, &max_q_dim, &max_kv_dim, &max_inter, &max_prefill_chunk)) {
        vk_unlock();
        return 0u;
    }

    uint32_t slot = PRISM_VK_GRAPH_MAX_MODELS;
    for (uint32_t i = 0u; i < PRISM_VK_GRAPH_MAX_MODELS; ++i) {
        if (!g_vk_graph_models[i]) { slot = i; break; }
    }
    if (slot == PRISM_VK_GRAPH_MAX_MODELS) {
        vk_unlock();
        return 0u;
    }

    VkGraphModel* m = (VkGraphModel*)calloc(1u, sizeof(VkGraphModel));
    if (!m) {
        vk_unlock();
        return 0u;
    }
    m->slot_idx = slot;
    m->cfg = *cfg;
    m->eff_embed_scale = (cfg->embed_scale > 0.0f) ? cfg->embed_scale : 1.0f;
    m->eff_act_kind = ((cfg->attn_flags & PRISM_ATTN_FLAG_GPT_OSS_SWIGLU) != 0u &&
                       cfg->act_kind == PRISM_METAL_ACT_SWIGLU) ? 2u : cfg->act_kind;
    m->max_prefill_chunk = max_prefill_chunk;
    m->max_q_dim = max_q_dim;
    m->max_kv_dim = max_kv_dim;
    m->max_inter_dim = max_inter;
    m->layers = (VkGraphLayer*)calloc(cfg->num_layers, sizeof(VkGraphLayer));
    if (!m->layers) {
        vk_graph_free_model_unlocked(m);
        vk_unlock();
        return 0u;
    }

    uint32_t h = cfg->hidden_size;
    uint32_t v = cfg->vocab_size;
    uint32_t chunk = m->max_prefill_chunk;
    if (vk_graph_upload_embed_f16_unlocked(m, embed_tokens, v, h) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)h * sizeof(float), 0, final_norm, (size_t)h * sizeof(float), &m->final_norm) != 0) {
        vk_graph_free_model_unlocked(m);
        vk_unlock();
        return 0u;
    }

    if (lm_head_w != NULL) {
        m->lm_head_tied = 0;
        if (vk_graph_upload_weight_op(m, lm_head_w, v, h, cfg->lm_head_ggml_type, &m->lm_head) != 0) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }
    } else {
        size_t tied_bytes = 0u;
        m->lm_head_tied = 1;
        m->lm_head.w = m->embed_f16;
        m->lm_head.out_dim = v;
        m->lm_head.in_dim = h;
        if (!vk_graph_resolve_ggml_geom(
                v, h, 1u, &m->lm_head.abi_kind, &m->lm_head.pipe_idx,
                &m->lm_head.row_bytes, &tied_bytes)) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }
    }

    if (vk_graph_alloc_buf_unlocked(m, (size_t)chunk * h * sizeof(float), 0, NULL, 0u, &m->act_x) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * h * sizeof(float), 0, NULL, 0u, &m->act_xb) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_q_dim * sizeof(float), 0, NULL, 0u, &m->act_q) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_kv_dim * sizeof(float), 0, NULL, 0u, &m->act_k) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_kv_dim * sizeof(float), 0, NULL, 0u, &m->act_v) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_q_dim * sizeof(float), 0, NULL, 0u, &m->act_attn) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_inter * sizeof(float), 0, NULL, 0u, &m->act_g) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_inter * sizeof(float), 0, NULL, 0u, &m->act_u) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * max_inter * sizeof(float), 0, NULL, 0u, &m->act_mlp) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)h * sizeof(float), 0, NULL, 0u, &m->act_last_hidden) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)v * sizeof(float), 0, NULL, 0u, &m->act_logits) != 0 ||
        vk_graph_alloc_buf_unlocked(m, 64u, 1, NULL, 0u, &m->step_params) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)chunk * sizeof(uint32_t), 1, NULL, 0u, &m->token_ids_stage) != 0 ||
        vk_graph_alloc_buf_unlocked(m, 16u, 1, NULL, 0u, &m->argmax_stage) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)v * sizeof(float), 1, NULL, 0u, &m->logits_stage) != 0 ||
        vk_graph_alloc_buf_unlocked(m, (size_t)h * sizeof(float), 1, NULL, 0u, &m->hidden_stage) != 0) {
        vk_graph_free_model_unlocked(m);
        vk_unlock();
        return 0u;
    }

    uint32_t nl = cfg->num_layers;
    for (uint32_t l = 0u; l < nl; ++l) {
        const PrismMetalLayerDesc* ld = &layers[l];
        VkGraphLayer* lb = &m->layers[l];
        lb->num_kv_heads = ld->num_kv_heads ? ld->num_kv_heads : cfg->num_kv_heads;
        lb->head_dim = ld->head_dim ? ld->head_dim : cfg->head_dim;
        lb->inter_dim = ld->inter_dim ? ld->inter_dim : cfg->intermediate_size;
        lb->sliding_window = ld->sliding_window;
        lb->layer_scalar = (ld->layer_scalar > 0.0f) ? ld->layer_scalar : 1.0f;
        lb->attn_scale = ((cfg->attn_flags & PRISM_ATTN_FLAG_ATTN_SCALE_ONE) != 0u)
            ? 1.0f : (1.0f / sqrtf((float)lb->head_dim));
        lb->rope_flags =
            (((cfg->attn_flags & PRISM_ATTN_FLAG_INTERLEAVED_ROPE) != 0u) ? 1u : 0u) |
            (((cfg->attn_flags & PRISM_ATTN_FLAG_V_NORM) != 0u) ? 2u : 0u) |
            (((cfg->attn_flags & PRISM_ATTN_FLAG_PROPORTIONAL_ROPE) != 0u) ? 4u : 0u);

        uint32_t raw_rot = (ld->partial_rotary_dim == PRISM_METAL_PARTIAL_ROTARY_INHERIT)
            ? cfg->partial_rotary_dim : ld->partial_rotary_dim;
        lb->rot_dim = (raw_rot == PRISM_METAL_PARTIAL_ROTARY_NOPE)
            ? 0u : ((raw_rot > 0u) ? raw_rot : lb->head_dim);

        uint32_t q_dim = cfg->num_q_heads * lb->head_dim;
        uint32_t kv_dim = lb->num_kv_heads * lb->head_dim;
        size_t hd_bytes = (size_t)lb->head_dim * sizeof(float);
        size_t h_bytes = (size_t)h * sizeof(float);
        size_t q_bytes = (size_t)q_dim * sizeof(float);
        size_t kv_bytes = (size_t)kv_dim * sizeof(float);

        if (vk_graph_alloc_buf_unlocked(m, h_bytes, 0, ld->input_norm, h_bytes, &lb->input_norm) != 0 ||
            vk_graph_alloc_buf_unlocked(m, h_bytes, 0, ld->post_attn_norm, h_bytes, &lb->post_attn_norm) != 0 ||
            (ld->attn_post_norm && vk_graph_alloc_buf_unlocked(m, h_bytes, 0, ld->attn_post_norm, h_bytes, &lb->attn_post_norm) != 0) ||
            (ld->mlp_post_norm && vk_graph_alloc_buf_unlocked(m, h_bytes, 0, ld->mlp_post_norm, h_bytes, &lb->mlp_post_norm) != 0) ||
            (ld->q_norm && vk_graph_alloc_buf_unlocked(m, hd_bytes, 0, ld->q_norm, hd_bytes, &lb->q_norm) != 0) ||
            (ld->k_norm && vk_graph_alloc_buf_unlocked(m, hd_bytes, 0, ld->k_norm, hd_bytes, &lb->k_norm) != 0) ||
            (ld->q_b && vk_graph_alloc_buf_unlocked(m, q_bytes, 0, ld->q_b, q_bytes, &lb->q_b) != 0) ||
            (ld->k_b && vk_graph_alloc_buf_unlocked(m, kv_bytes, 0, ld->k_b, kv_bytes, &lb->k_b) != 0) ||
            (ld->v_b && vk_graph_alloc_buf_unlocked(m, kv_bytes, 0, ld->v_b, kv_bytes, &lb->v_b) != 0) ||
            (ld->o_b && vk_graph_alloc_buf_unlocked(m, h_bytes, 0, ld->o_b, h_bytes, &lb->o_b) != 0)) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }

        if (lb->rot_dim == 0u) {
            float dummy_freq = 1.0f;
            if (vk_graph_alloc_buf_unlocked(m, sizeof(float), 0, &dummy_freq, sizeof(float), &lb->inv_freq) != 0) {
                vk_graph_free_model_unlocked(m);
                vk_unlock();
                return 0u;
            }
        } else {
            uint32_t half_r = lb->rot_dim >> 1;
            const float* ext_tbl = (cfg->rope_inv_freq_len > 0u)
                ? ((ld->sliding_window > 0u) ? cfg->rope_inv_freq_local : cfg->rope_inv_freq_global)
                : NULL;
            float local_freqs[128];
            const float* src_freqs = ext_tbl;
            if (!src_freqs) {
                uint32_t is_prop = (cfg->attn_flags & PRISM_ATTN_FLAG_PROPORTIONAL_ROPE) != 0u;
                double denom = (double)(is_prop ? lb->head_dim : lb->rot_dim);
                double theta = (double)((ld->rope_theta > 0.0f) ? ld->rope_theta : cfg->rope_theta);
                if (!(theta > 0.0) || !isfinite(theta)) theta = 10000.0;
                for (uint32_t i = 0u; i < half_r; ++i) {
                    local_freqs[i] = (float)(1.0 / pow(theta, (double)(2u * i) / denom));
                }
                src_freqs = local_freqs;
            }
            if (vk_graph_alloc_buf_unlocked(
                    m, (size_t)half_r * sizeof(float), 0, src_freqs, (size_t)half_r * sizeof(float), &lb->inv_freq) != 0) {
                vk_graph_free_model_unlocked(m);
                vk_unlock();
                return 0u;
            }
        }

        if (vk_graph_upload_weight_op(m, ld->q_w, q_dim, h, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_Q]), &lb->q) != 0 ||
            vk_graph_upload_weight_op(m, ld->k_w, kv_dim, h, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_K]), &lb->k) != 0 ||
            vk_graph_upload_weight_op(m, ld->v_w, kv_dim, h, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_V]), &lb->v) != 0 ||
            vk_graph_upload_weight_op(m, ld->o_w, h, q_dim, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_O]), &lb->o) != 0 ||
            vk_graph_upload_weight_op(m, ld->gate_w, lb->inter_dim, h, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_GATE]), &lb->gate) != 0 ||
            vk_graph_upload_weight_op(m, ld->up_w, lb->inter_dim, h, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_UP]), &lb->up) != 0 ||
            vk_graph_upload_weight_op(m, ld->down_w, h, lb->inter_dim, PRISM_METAL_SLOT_GGML_TYPE(ld->slot_quant_types[PRISM_VK_GRAPH_SLOT_DOWN]), &lb->down) != 0) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }

        size_t kv_i8_bytes = (size_t)cfg->max_seq_len * (size_t)kv_dim;
        size_t kv_sc_bytes = (size_t)cfg->max_seq_len * (size_t)lb->num_kv_heads * sizeof(float);
        if (vk_graph_alloc_buf_unlocked(m, kv_i8_bytes, 0, NULL, 0u, &lb->kv_k_i8) != 0 ||
            vk_graph_alloc_buf_unlocked(m, kv_sc_bytes, 0, NULL, 0u, &lb->kv_k_scale) != 0 ||
            vk_graph_alloc_buf_unlocked(m, kv_i8_bytes, 0, NULL, 0u, &lb->kv_v_i8) != 0 ||
            vk_graph_alloc_buf_unlocked(m, kv_sc_bytes, 0, NULL, 0u, &lb->kv_v_scale) != 0) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }
    }

    VkBufSlot* iq_slot = vk_find_slot_unlocked(g_vk.iq_table_handle);
    VkGraphBuf iq_wrap = { iq_slot->buffer, iq_slot->memory, iq_slot->byte_len, NULL };

    {
        uint32_t max_sets = nl * 20u + 16u;
        uint32_t max_descs = nl * 80u + 64u;
        VkDescriptorPoolSize psz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_descs };
        VkDescriptorPoolCreateInfo dp_ci = {
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0u, max_sets, 1u, &psz
        };
        VkCommandPoolCreateInfo cp_ci = {
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, g_vk.queue_family_idx
        };
        VkCommandBuffer cbs[7] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL };
        VkCommandBufferAllocateInfo cb_ai = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, VK_NULL_HANDLE,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 7u
        };
        VkFenceCreateInfo f_ci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0u };
        if (g_vk.api.create_descriptor_pool(g_vk.device, &dp_ci, NULL, &m->desc_pool) != VK_SUCCESS ||
            g_vk.api.create_command_pool(g_vk.device, &cp_ci, NULL, &m->cmd_pool) != VK_SUCCESS ||
            g_vk.api.create_fence(g_vk.device, &f_ci, NULL, &m->fence) != VK_SUCCESS) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }
        cb_ai.commandPool = m->cmd_pool;
        if (g_vk.api.allocate_command_buffers(g_vk.device, &cb_ai, cbs) != VK_SUCCESS) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }
        m->decode_cmds[0] = cbs[0];
        m->decode_cmds[1] = cbs[1];
        m->prefill_cmds[0] = cbs[2];
        m->prefill_cmds[1] = cbs[3];
        m->copy_logits_cmd = cbs[4];
        m->reset_kv_cmd = cbs[5];
        m->secure_zero_cmd = cbs[6];
    }

    if (vk_graph_alloc_ds(m->desc_pool, g_vk.dsl_q, &m->ds_embed) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &m->ds_res_add) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &m->ds_act_mul) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &m->ds_extract_last) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &m->ds_final_norm_decode) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &m->ds_final_norm_prefill) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk.dsl_q, &m->ds_lm_head) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &m->ds_softcap) != 0 ||
        vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &m->ds_argmax) != 0) {
        vk_graph_free_model_unlocked(m);
        vk_unlock();
        return 0u;
    }

    {
        const VkGraphBuf* b_emb[4] = { &m->embed_f16, &m->token_ids_stage, &m->act_x, &m->step_params };
        const VkGraphBuf* b_res[2] = { &m->act_x, &m->act_xb };
        const VkGraphBuf* b_act[3] = { &m->act_g, &m->act_u, &m->act_mlp };
        const VkGraphBuf* b_ext[2] = { &m->act_last_hidden, &m->act_x };
        const VkGraphBuf* b_fnd[3] = { &m->act_x, &m->final_norm, &m->act_last_hidden };
        const VkGraphBuf* b_fnp[3] = { &m->act_last_hidden, &m->final_norm, &m->act_last_hidden };
        const VkGraphBuf* b_lm[4] = { &m->act_last_hidden, &m->lm_head.w, &m->act_logits, &iq_wrap };
        const VkGraphBuf* b_sc[2] = { &m->act_logits, &m->act_logits };
        const VkGraphBuf* b_am[2] = { &m->act_logits, &m->argmax_stage };
        vk_graph_bind_set_bufs(m->ds_embed, b_emb, 4u);
        vk_graph_bind_set_bufs(m->ds_res_add, b_res, 2u);
        vk_graph_bind_set_bufs(m->ds_act_mul, b_act, 3u);
        vk_graph_bind_set_bufs(m->ds_extract_last, b_ext, 2u);
        vk_graph_bind_set_bufs(m->ds_final_norm_decode, b_fnd, 3u);
        vk_graph_bind_set_bufs(m->ds_final_norm_prefill, b_fnp, 3u);
        vk_graph_bind_set_bufs(m->ds_lm_head, b_lm, 4u);
        vk_graph_bind_set_bufs(m->ds_softcap, b_sc, 2u);
        vk_graph_bind_set_bufs(m->ds_argmax, b_am, 2u);
    }

    for (uint32_t l = 0u; l < nl; ++l) {
        VkGraphLayer* lb = &m->layers[l];
        if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &lb->ds_input_norm) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_xb, &lb->q.w, &m->act_q, &iq_wrap, &lb->ds_q) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_xb, &lb->k.w, &m->act_k, &iq_wrap, &lb->ds_k) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_xb, &lb->v.w, &m->act_v, &iq_wrap, &lb->ds_v) != 0 ||
            vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_9, &lb->ds_rope) != 0 ||
            vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_7, &lb->ds_attn) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_attn, &lb->o.w, &m->act_xb, &iq_wrap, &lb->ds_o) != 0 ||
            vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &lb->ds_post_attn_norm) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_xb, &lb->gate.w, &m->act_g, &iq_wrap, &lb->ds_gate) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_xb, &lb->up.w, &m->act_u, &iq_wrap, &lb->ds_up) != 0 ||
            vk_graph_alloc_and_bind_gemv_ds(m->desc_pool, &m->act_mlp, &lb->down.w, &m->act_xb, &iq_wrap, &lb->ds_down) != 0) {
            vk_graph_free_model_unlocked(m);
            vk_unlock();
            return 0u;
        }
        const VkGraphBuf* b_in[3] = { &m->act_x, &lb->input_norm, &m->act_xb };
        const VkGraphBuf* b_pn[3] = { &m->act_x, &lb->post_attn_norm, &m->act_xb };
        const VkGraphBuf* b_rp[9] = {
            &m->act_q, &m->act_k, &m->act_v, &lb->inv_freq,
            &lb->kv_k_i8, &lb->kv_k_scale, &lb->kv_v_i8, &lb->kv_v_scale, &m->step_params
        };
        const VkGraphBuf* b_at[7] = {
            &m->act_q, &lb->kv_k_i8, &lb->kv_k_scale, &lb->kv_v_i8, &lb->kv_v_scale,
            &m->act_attn, &m->step_params
        };
        vk_graph_bind_set_bufs(lb->ds_input_norm, b_in, 3u);
        vk_graph_bind_set_bufs(lb->ds_post_attn_norm, b_pn, 3u);
        vk_graph_bind_set_bufs(lb->ds_rope, b_rp, 9u);
        vk_graph_bind_set_bufs(lb->ds_attn, b_at, 7u);

        if (lb->q_b.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &lb->ds_q_b) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[2] = { &m->act_q, &lb->q_b }; vk_graph_bind_set_bufs(lb->ds_q_b, bs, 2u);
        }
        if (lb->k_b.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &lb->ds_k_b) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[2] = { &m->act_k, &lb->k_b }; vk_graph_bind_set_bufs(lb->ds_k_b, bs, 2u);
        }
        if (lb->v_b.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &lb->ds_v_b) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[2] = { &m->act_v, &lb->v_b }; vk_graph_bind_set_bufs(lb->ds_v_b, bs, 2u);
        }
        if (lb->o_b.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_2, &lb->ds_o_b) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[2] = { &m->act_xb, &lb->o_b }; vk_graph_bind_set_bufs(lb->ds_o_b, bs, 2u);
        }
        if (lb->q_norm.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &lb->ds_q_norm) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[3] = { &m->act_q, &lb->q_norm, &m->act_q }; vk_graph_bind_set_bufs(lb->ds_q_norm, bs, 3u);
        }
        if (lb->k_norm.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &lb->ds_k_norm) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[3] = { &m->act_k, &lb->k_norm, &m->act_k }; vk_graph_bind_set_bufs(lb->ds_k_norm, bs, 3u);
        }
        if (lb->attn_post_norm.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &lb->ds_attn_post_norm) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[3] = { &m->act_xb, &lb->attn_post_norm, &m->act_xb }; vk_graph_bind_set_bufs(lb->ds_attn_post_norm, bs, 3u);
        }
        if (lb->mlp_post_norm.buf != VK_NULL_HANDLE) {
            if (vk_graph_alloc_ds(m->desc_pool, g_vk_graph.dsl_3, &lb->ds_mlp_post_norm) != 0) { vk_graph_free_model_unlocked(m); vk_unlock(); return 0u; }
            const VkGraphBuf* bs[3] = { &m->act_xb, &lb->mlp_post_norm, &m->act_xb }; vk_graph_bind_set_bufs(lb->ds_mlp_post_norm, bs, 3u);
        }
    }

    if (vk_graph_record_static_cmds_unlocked(m) != 0 ||
        vk_graph_submit_and_wait_unlocked(m, m->reset_kv_cmd) != 0) {
        vk_graph_free_model_unlocked(m);
        vk_unlock();
        return 0u;
    }

    g_vk_graph_models[slot] = m;
    vk_unlock();
    return (uint64_t)(slot + 1u);
}

static void vk_graph_destroy(uint64_t model_handle) {
    vk_lock();
    VkGraphModel* m = vk_graph_lookup_unlocked(model_handle);
    if (m) {
        g_vk_graph_models[model_handle - 1u] = NULL;
        vk_graph_free_model_unlocked(m);
    }
    vk_unlock();
}

static void vk_graph_reset_kv(uint64_t model_handle, int secure_zero) {
    vk_lock();
    VkGraphModel* m = vk_graph_lookup_unlocked(model_handle);
    if (m && g_vk.ready) {
        VkCommandBuffer cb = (secure_zero != 0) ? m->secure_zero_cmd : m->reset_kv_cmd;
        (void)vk_graph_submit_and_wait_unlocked(m, cb);
        if (secure_zero != 0) {
            vk_graph_volatile_zero_host_unlocked(m);
        }
    }
    vk_unlock();
}

static int vk_graph_forward_token_locked(
    VkGraphModel* m,
    uint32_t token_id,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    if (!g_vk.ready || token_id >= m->cfg.vocab_size || pos >= m->cfg.max_seq_len) return -1;
    uint32_t* sp = (uint32_t*)m->step_params.mapped;
    if (!sp) return -1;
    sp[0] = token_id;
    sp[1] = pos;
    sp[2] = pos + 1u;
    sp[3] = 1u;

    for (uint32_t c = 0u; c < m->num_decode_cmds; ++c) {
        if (vk_graph_submit_and_wait_unlocked(m, m->decode_cmds[c]) != 0) return -1;
    }
    if (out_argmax != NULL) {
        if (!m->argmax_stage.mapped) return -1;
        *out_argmax = *(const uint32_t*)m->argmax_stage.mapped;
    }
    if (out_logits != NULL) {
        if (!m->logits_stage.mapped) return -1;
        if (vk_graph_submit_and_wait_unlocked(m, m->copy_logits_cmd) != 0) return -1;
        memcpy(out_logits, m->logits_stage.mapped, (size_t)m->cfg.vocab_size * sizeof(float));
    }
    return 0;
}

static int vk_graph_forward_token(
    uint64_t model_handle,
    uint32_t token_id,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    vk_lock();
    VkGraphModel* m = vk_graph_lookup_unlocked(model_handle);
    int rc = m ? vk_graph_forward_token_locked(m, token_id, pos, out_logits, out_argmax) : -1;
    vk_unlock();
    return rc;
}

static int vk_graph_prefill_impl_locked(
    VkGraphModel* m,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax,
    float* out_last_hidden
) {
    if (!g_vk.ready || !token_ids || num_tokens == 0u ||
        start_pos > m->cfg.max_seq_len || num_tokens > (m->cfg.max_seq_len - start_pos)) {
        return -1;
    }
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] >= m->cfg.vocab_size) return -1;
    }
    if (num_tokens == 1u && out_last_hidden == NULL) {
        return vk_graph_forward_token_locked(m, token_ids[0], start_pos, out_last_logits, out_last_argmax);
    }

    uint32_t nl = m->cfg.num_layers;
    uint32_t n_cmds = (nl > PRISM_VK_GRAPH_TDR_LAYER_SPLIT) ? 2u : 1u;
    uint32_t split = (n_cmds == 2u) ? (nl / 2u) : nl;
    int hidden_only = (out_last_hidden != NULL) ? 1 : 0;

    for (uint32_t pos_off = 0u; pos_off < num_tokens; ) {
        uint32_t rem = num_tokens - pos_off;
        uint32_t chunk = (rem > m->max_prefill_chunk) ? m->max_prefill_chunk : rem;
        uint32_t cur_pos = start_pos + pos_off;
        int is_last = (pos_off + chunk == num_tokens) ? 1 : 0;

        memcpy(m->token_ids_stage.mapped, token_ids + pos_off, (size_t)chunk * sizeof(uint32_t));
        {
            uint32_t* sp = (uint32_t*)m->step_params.mapped;
            sp[0] = token_ids[pos_off];
            sp[1] = cur_pos;
            sp[2] = cur_pos + chunk;
            sp[3] = chunk;
        }

        for (uint32_t c = 0u; c < n_cmds; ++c) {
            VkCommandBuffer cb = m->prefill_cmds[c];
            VkCommandBufferBeginInfo bi = {
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL
            };
            if (g_vk.api.reset_command_buffer(cb, 0u) != VK_SUCCESS ||
                g_vk.api.begin_command_buffer(cb, &bi) != VK_SUCCESS) {
                return -1;
            }
            uint32_t l_begin = (c == 0u) ? 0u : split;
            uint32_t l_end = (c == 0u) ? split : nl;
            if (c == 0u) {
                vk_graph_cmd_embed_f16(m, cb, chunk, 1u);
            }
            for (uint32_t l = l_begin; l < l_end; ++l) {
                vk_graph_cmd_layer(m, cb, l, chunk);
            }
            if (is_last && c + 1u == n_cmds) {
                vk_graph_cmd_head(m, cb, chunk - 1u, 1, hidden_only);
                if (!hidden_only && out_last_logits != NULL) {
                    PrismVkBufferCopy reg = { 0u, 0u, (VkDeviceSize)m->cfg.vocab_size * sizeof(float) };
                    g_vk.cmd_copy_buffer(cb, m->act_logits.buf, m->logits_stage.buf, 1u, &reg);
                    VkMemoryBarrier mb = {
                        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                        PRISM_VK_ACCESS_TRANSFER_WRITE_BIT_EX, PRISM_VK_ACCESS_HOST_READ_BIT_EX
                    };
                    g_vk.api.cmd_pipeline_barrier(
                        cb, PRISM_VK_PIPELINE_STAGE_TRANSFER_BIT_EX, PRISM_VK_PIPELINE_STAGE_HOST_BIT_EX,
                        0u, 1u, &mb, 0u, NULL, 0u, NULL);
                }
            }
            if (g_vk.api.end_command_buffer(cb) != VK_SUCCESS ||
                vk_graph_submit_and_wait_unlocked(m, cb) != 0) {
                return -1;
            }
        }
        pos_off += chunk;
    }

    if (out_last_hidden != NULL) {
        if (!m->hidden_stage.mapped) return -1;
        memcpy(out_last_hidden, m->hidden_stage.mapped, (size_t)m->cfg.hidden_size * sizeof(float));
    } else {
        if (out_last_argmax != NULL) {
            if (!m->argmax_stage.mapped) return -1;
            *out_last_argmax = *(const uint32_t*)m->argmax_stage.mapped;
        }
        if (out_last_logits != NULL) {
            if (!m->logits_stage.mapped) return -1;
            memcpy(out_last_logits, m->logits_stage.mapped, (size_t)m->cfg.vocab_size * sizeof(float));
        }
    }
    return 0;
}

static int vk_graph_prefill_tokens(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax
) {
    vk_lock();
    VkGraphModel* m = vk_graph_lookup_unlocked(model_handle);
    int rc = m ? vk_graph_prefill_impl_locked(
        m, token_ids, num_tokens, start_pos, out_last_logits, out_last_argmax, NULL) : -1;
    vk_unlock();
    return rc;
}

static int vk_graph_prefill_last_hidden(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_hidden
) {
    if (!out_last_hidden) return -1;
    vk_lock();
    VkGraphModel* m = vk_graph_lookup_unlocked(model_handle);
    int rc = m ? vk_graph_prefill_impl_locked(
        m, token_ids, num_tokens, start_pos, NULL, NULL, out_last_hidden) : -1;
    vk_unlock();
    return rc;
}

static int vk_graph_attach_ple(
    uint64_t model_handle,
    const uint8_t* model_proj_w,
    const float* model_proj_s,
    uint32_t model_proj_w4,
    const float* proj_norm
) {
    (void)model_handle; (void)model_proj_w; (void)model_proj_s; (void)model_proj_w4; (void)proj_norm;
    return -1;
}

static int vk_graph_set_ple_tok(uint64_t model_handle, const float* ple_tok_scaled) {
    (void)model_handle; (void)ple_tok_scaled;
    return -1;
}

static int vk_graph_attach_qwen4(
    uint64_t model_handle,
    const float* final_hc_norm,
    const float* final_hc_down,
    const float* final_hc_up,
    const PrismMetalQwen4LayerDesc* q4_layers,
    int32_t ple_layer_idx,
    uint32_t ple_embed_dim,
    uint32_t ple_conv_kernel,
    uint32_t ple_conv_dilation,
    const uint8_t* ple_key_w,
    const float* ple_key_s,
    uint32_t ple_key_w4,
    const uint8_t* ple_val_w,
    const float* ple_val_s,
    uint32_t ple_val_w4,
    const float* ple_norm_key,
    const float* ple_norm_query,
    const float* ple_norm_conv,
    const float* ple_conv_w
) {
    (void)model_handle; (void)final_hc_norm; (void)final_hc_down; (void)final_hc_up;
    (void)q4_layers; (void)ple_layer_idx; (void)ple_embed_dim; (void)ple_conv_kernel;
    (void)ple_conv_dilation; (void)ple_key_w; (void)ple_key_s; (void)ple_key_w4;
    (void)ple_val_w; (void)ple_val_s; (void)ple_val_w4; (void)ple_norm_key;
    (void)ple_norm_query; (void)ple_norm_conv; (void)ple_conv_w;
    return -1;
}

static int vk_graph_set_qwen4_ple_embed(uint64_t model_handle, const float* ple_embed) {
    (void)model_handle; (void)ple_embed;
    return -1;
}

static int vk_graph_prefill_rerank_batch(
    uint64_t model_handle,
    const uint32_t* prefix_ids,
    uint32_t prefix_len,
    uint32_t prefix_cached_len,
    const uint32_t* doc_token_ids,
    const uint32_t* doc_offsets,
    uint32_t num_docs,
    float* out_last_hiddens
) {
    (void)model_handle; (void)prefix_ids; (void)prefix_len; (void)prefix_cached_len;
    (void)doc_token_ids; (void)doc_offsets; (void)num_docs; (void)out_last_hiddens;
    return -1;
}

static const PrismGpuGraphVTable g_vk_graph_vtable = {
    .abi_version = PRISM_HAL_ABI_VERSION,
    .reserved = 0u,
    .create = vk_graph_create,
    .destroy = vk_graph_destroy,
    .attach_ple = vk_graph_attach_ple,
    .set_ple_tok = vk_graph_set_ple_tok,
    .attach_qwen4 = vk_graph_attach_qwen4,
    .set_qwen4_ple_embed = vk_graph_set_qwen4_ple_embed,
    .reset_kv = vk_graph_reset_kv,
    .forward_token = vk_graph_forward_token,
    .prefill_tokens = vk_graph_prefill_tokens,
    .prefill_last_hidden = vk_graph_prefill_last_hidden,
    .prefill_rerank_batch = vk_graph_prefill_rerank_batch
};

#endif /* PRISM_VULKAN_GRAPH_RUNTIME_H */
