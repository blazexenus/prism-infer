#ifndef PRISM_VULKAN_GRAPH_VALIDATE_H
#define PRISM_VULKAN_GRAPH_VALIDATE_H

#include "../prism_hal_metal_graph.h"

/*
 * Dense full-attention admission check, GGML geometry resolution, and graph capability export
 * for `prism_hal_vulkan`. Expects `vulkan_graph_runtime.h` slot/chunk macros, `k_vk_ggml_meta`,
 * and `vk_select_gemm_pipeline_unlocked` to be defined prior to inclusion.
 */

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

static const char* vk_ggml_abi_name(uint32_t abi_kind) {
    static const char* const k_names[PRISM_VK_GGML_KIND_COUNT] = {
        "F16", "BF16", "Q4_0", "Q8_0", "Q4_K", "Q6_K", "F32", "Q5_0", "Q5_1",
        "Q3_K", "Q5_K", "IQ4_NL", "IQ4_XS", "MXFP4", "Q4_1", "Q2_K", "IQ2_XXS",
        "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ3_S", "IQ2_S", "IQ1_M", "TQ1_0", "TQ2_0"
    };
    return (abi_kind < PRISM_VK_GGML_KIND_COUNT) ? k_names[abi_kind] : "UNKNOWN";
}

static int vk_graph_resolve_lm_head_ggml_type(
    const PrismMetalModelConfig* cfg,
    uint32_t lm_head_quant_mode,
    uint32_t* out_ggml_type
) {
    if (lm_head_quant_mode == PRISM_METAL_QUANT_GGML) {
        *out_ggml_type = cfg->lm_head_ggml_type;
        return 1;
    }
    if (PRISM_METAL_SLOT_IS_SET(lm_head_quant_mode) &&
        PRISM_METAL_SLOT_MODE(lm_head_quant_mode) == PRISM_METAL_QUANT_GGML) {
        *out_ggml_type = PRISM_METAL_SLOT_GGML_TYPE(lm_head_quant_mode);
        return 1;
    }
    return 0;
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
    if (cfg->kv_cache_dtype > PRISM_KV_DTYPE_FP16 || cfg->kv_slot_count > 1u) return 0;
    int kv_is_fp16 = (cfg->kv_cache_dtype == PRISM_KV_DTYPE_FP16) ? 1 : 0;
    uint32_t hd_align_mask = kv_is_fp16 ? 1u : 3u;

    if ((cfg->hidden_size & 1u) != 0u) return 0;
    if (cfg->head_dim == 0u || cfg->head_dim > 256u || (cfg->head_dim & hd_align_mask) != 0u) return 0;
    if (cfg->moe_num_experts > 0u || cfg->ple_dim > 0u ||
        cfg->qwen4_hc_count > 0u || cfg->attn_output_gate != 0u) {
        return 0;
    }
    if (cfg->act_kind > PRISM_METAL_ACT_GEGLU) return 0;
    if (!isfinite(cfg->rms_norm_eps) || cfg->rms_norm_eps < 0.0f ||
        !isfinite(cfg->rope_theta) ||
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
            uint32_t lm_ggml_type = 0u;
            if (!vk_graph_resolve_lm_head_ggml_type(cfg, lm_head_quant_mode, &lm_ggml_type)) return 0;
            if (!vk_graph_resolve_ggml_geom(
                    cfg->vocab_size, cfg->hidden_size, lm_ggml_type,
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
    uint64_t kv_elem_bytes = kv_is_fp16 ? 2ull : 1ull;
    for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
        const PrismMetalLayerDesc* ld = &layers[l];
        if (ld->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || ld->kv_source_layer >= 0) return 0;
        if (ld->attn_sinks != NULL) return 0;
        if (!ld->input_norm || !ld->post_attn_norm) return 0;
        if (!isfinite(ld->rope_theta) || !isfinite(ld->layer_scalar)) return 0;

        uint32_t l_kv_heads = ld->num_kv_heads ? ld->num_kv_heads : cfg->num_kv_heads;
        uint32_t l_head_dim = ld->head_dim ? ld->head_dim : cfg->head_dim;
        uint32_t l_inter = ld->inter_dim ? ld->inter_dim : cfg->intermediate_size;
        if (l_kv_heads == 0u || (cfg->num_q_heads % l_kv_heads) != 0u || l_inter == 0u) return 0;
        if (l_head_dim == 0u || l_head_dim > 256u || (l_head_dim & hd_align_mask) != 0u) return 0;
        if ((uint64_t)cfg->max_seq_len * (uint64_t)l_kv_heads * (uint64_t)l_head_dim * kv_elem_bytes > 0xFFFFFFFFull) {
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
        if (ld->q_norm_len != 0u && ld->q_norm_len != l_head_dim && ld->q_norm_len != q_dim) return 0;
        if (ld->k_norm_len != 0u && ld->k_norm_len != l_head_dim && ld->k_norm_len != kv_dim) return 0;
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
    if (max_kv_dim > max_elem_dim) max_elem_dim = max_kv_dim;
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

typedef struct PrismVulkanGraphCaps {
    uint32_t supports_fine_grained_locking;
    uint32_t supports_fp16_kv;
    uint32_t supports_int8_kv;
    uint32_t supports_dense_bias;
    uint32_t supports_prefill_quant_fallback_diag;
    uint32_t max_head_dim;
    uint32_t fp16_kv_head_dim_align;
    uint32_t int8_kv_head_dim_align;
} PrismVulkanGraphCaps;

int prism_vulkan_graph_caps(PrismVulkanGraphCaps* out_caps) {
    if (!out_caps) return PRISM_HAL_ERR_INVALID;
    out_caps->supports_fine_grained_locking = 1u;
    out_caps->supports_fp16_kv = 1u;
    out_caps->supports_int8_kv = 1u;
    out_caps->supports_dense_bias = 1u;
    out_caps->supports_prefill_quant_fallback_diag = 1u;
    out_caps->max_head_dim = 256u;
    out_caps->fp16_kv_head_dim_align = 2u;
    out_caps->int8_kv_head_dim_align = 4u;
    return PRISM_HAL_OK;
}

int prism_vulkan_graph_validate_config(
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
    uint32_t mq = 0u, mkv = 0u, mi = 0u, mc = 0u;
    int ok = vk_graph_validate_and_precompute(
        cfg, embed_tokens, final_norm, lm_head_w, lm_head_quant_mode, layers,
        max_wg_x, &mq, &mkv, &mi, &mc);
    if (out_max_q_dim) *out_max_q_dim = mq;
    if (out_max_kv_dim) *out_max_kv_dim = mkv;
    if (out_max_inter) *out_max_inter = mi;
    if (out_max_prefill_chunk) *out_max_prefill_chunk = mc;
    return ok ? PRISM_HAL_OK : PRISM_HAL_ERR_INVALID;
}

#endif /* PRISM_VULKAN_GRAPH_VALIDATE_H */
