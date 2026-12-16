#ifndef PRISM_HAL_CUDA_GRAPH_UPLOAD_CUH
#define PRISM_HAL_CUDA_GRAPH_UPLOAD_CUH

#ifndef _WIN32
#include <unistd.h>
#endif

#ifndef PRISM_HAL_EXPORT
#ifdef _WIN32
#define PRISM_HAL_EXPORT __declspec(dllexport)
#else
#define PRISM_HAL_EXPORT __attribute__((visibility("default")))
#endif
#endif

/* ==================== Dynamic VRAM Reserve & Bounded Host-Pinned Budget (D4) ==================== */

static inline void cg_query_host_ram_bytes(uint64_t* out_total, uint64_t* out_free) {
    uint64_t total_b = 0ull;
    uint64_t free_b = 0ull;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = (DWORD)sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total_b = (uint64_t)ms.ullTotalPhys;
        free_b = (uint64_t)ms.ullAvailPhys;
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        total_b = (uint64_t)pages * (uint64_t)page_size;
    }
#ifdef _SC_AVPHYS_PAGES
    long avail_pages = sysconf(_SC_AVPHYS_PAGES);
    if (avail_pages > 0 && page_size > 0) {
        free_b = (uint64_t)avail_pages * (uint64_t)page_size;
    }
#endif
    if (free_b == 0ull && total_b > 0ull) {
        free_b = total_b / 2ull;
    }
#endif
    if (out_total) *out_total = total_b;
    if (out_free) *out_free = free_b;
}

static inline uint64_t cg_compute_default_pinned_budget_bytes(void) {
    uint64_t total_ram = 0ull;
    uint64_t free_ram = 0ull;
    cg_query_host_ram_bytes(&total_ram, &free_ram);
    if (total_ram == 0ull) {
        return 0ull;
    }
    const uint64_t eight_gib = 8ull * 1024ull * 1024ull * 1024ull;
    uint64_t half_free = free_ram / 2ull;
    uint64_t minus_8g = (total_ram > eight_gib) ? (total_ram - eight_gib) : 0ull;
    return (half_free < minus_8g) ? half_free : minus_8g;
}

static inline uint64_t cg_effective_moe_pinned_budget_unlocked(void) {
    if (g_moe_pinned_budget_has_override) {
        uint64_t total_ram = 0ull;
        cg_query_host_ram_bytes(&total_ram, NULL);
        const uint64_t two_gib = 2ull * 1024ull * 1024ull * 1024ull;
        if (total_ram > two_gib) {
            uint64_t hard_ceil = total_ram - two_gib;
            return (g_moe_pinned_budget_override_bytes < hard_ceil)
                ? g_moe_pinned_budget_override_bytes
                : hard_ceil;
        }
        return g_moe_pinned_budget_override_bytes;
    }
    return cg_compute_default_pinned_budget_bytes();
}

extern "C" PRISM_HAL_EXPORT void prism_cuda_set_moe_pinned_budget_bytes(uint64_t budget_bytes) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    g_moe_pinned_budget_has_override = 1;
    g_moe_pinned_budget_override_bytes = budget_bytes;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
}

extern "C" PRISM_HAL_EXPORT uint64_t prism_cuda_get_moe_pinned_budget_bytes(void) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    uint64_t b = cg_effective_moe_pinned_budget_unlocked();
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return b;
}

extern "C" PRISM_HAL_EXPORT uint64_t prism_cuda_get_moe_pinned_allocated_bytes(void) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    uint64_t a = g_moe_pinned_allocated_bytes;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return a;
}

extern "C" PRISM_HAL_EXPORT void prism_cuda_set_vram_reserve_bytes(uint64_t reserve_bytes) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    g_vram_reserve_override_bytes = reserve_bytes;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
}

static inline size_t cg_compute_dynamic_vram_reserve(
    const PrismMetalModelConfig* cfg,
    const PrismMetalLayerDesc* all_layers,
    uint32_t layer_idx,
    size_t total_vram
) {
    size_t base_reserve = total_vram / 8ull;
    const size_t max_base_reserve = 1536ull * 1024ull * 1024ull;
    if (base_reserve > max_base_reserve) {
        base_reserve = max_base_reserve;
    }
    if (g_vram_reserve_override_bytes > 0ull) {
        base_reserve = (size_t)g_vram_reserve_override_bytes;
    }
    size_t kv_budget = 0u;
    if (cfg && all_layers) {
        uint32_t kv_slots = cg_resolve_kv_slots(cfg->kv_slot_count);
        size_t elem_bytes = cg_kv_elem_bytes(cfg->kv_cache_dtype);
        size_t sc_elem_bytes = (cfg->kv_cache_dtype == PRISM_KV_DTYPE_INT8) ? sizeof(__half) : 0u;
        for (uint32_t k = layer_idx; k < cfg->num_layers; ++k) {
            const PrismMetalLayerDesc* lk = &all_layers[k];
            if (lk->layer_kind == PRISM_METAL_LAYER_FULL_ATTN && lk->kv_source_layer < 0) {
                uint32_t kv_h = lk->num_kv_heads ? lk->num_kv_heads : cfg->num_kv_heads;
                uint32_t hd = lk->head_dim ? lk->head_dim : cfg->head_dim;
                uint32_t init_cap = (lk->sliding_window > 0u)
                    ? (lk->sliding_window + 512u)
                    : ((cfg->max_seq_len < 4096u) ? cfg->max_seq_len : 4096u);
                if (lk->sliding_window > 0u && init_cap > cfg->max_seq_len) {
                    init_cap = cfg->max_seq_len;
                }
                if (init_cap == 0u) {
                    init_cap = 1u;
                }
                size_t kv_dim = (size_t)kv_h * (size_t)hd;
                size_t per_tok_bytes = 2u * kv_dim * elem_bytes + 2u * (size_t)kv_h * sc_elem_bytes;
                kv_budget += (size_t)kv_slots * (size_t)init_cap * per_tok_bytes;
            }
        }
    }
    size_t runtime_scratch = 256ull * 1024ull * 1024ull;
    if (total_vram > 0u && runtime_scratch > total_vram / 16ull) {
        runtime_scratch = total_vram / 16ull;
    }
    return base_reserve + kv_budget + runtime_scratch;
}

/* ==================== 25-Type GGML Upload & IQ Table Constant Init ==================== */

static uint64_t g_cg_iq_tables_uploaded_mask = 0u;

static inline int cg_ensure_iq_tables_uploaded_unlocked(void) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev >= 0 && dev < 64 && ((g_cg_iq_tables_uploaded_mask & (1ull << (uint32_t)dev)) != 0u)) {
        return 1;
    }
    cudaError_t err = cudaMemcpyToSymbol(
        d_prism_iq_blob,
        prism_ggml_iq_table_blob(),
        sizeof(PrismGgmlIqTableBlob)
    );
    if (err != cudaSuccess) return 0;
    if (dev >= 0 && dev < 64) {
        g_cg_iq_tables_uploaded_mask |= (1ull << (uint32_t)dev);
    }
    return 1;
}

static inline int cg_upload_weight_and_scales_25(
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
    size_t w_bytes = cg_spec_weight_bytes_25(spec, out_dim, in_dim);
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

#define cg_upload_weight_and_scales cg_upload_weight_and_scales_25

/* ==================== Slot & Layer Role Resolution ==================== */

static inline int cg_resolve_slot_spec(
    const PrismMetalModelConfig* cfg,
    const PrismMetalLayerDesc* ld,
    uint32_t slot,
    CgWeightSpec* out_spec
) {
    uint32_t packed = ld->slot_quant_types[slot];
    if (PRISM_METAL_SLOT_IS_SET(packed)) {
        return cg_make_weight_spec(PRISM_METAL_SLOT_MODE(packed), PRISM_METAL_SLOT_GGML_TYPE(packed), out_spec);
    }
    uint32_t default_w4 = (cfg->quant_mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
    uint32_t code = (ld->weight_quant_mask >> (slot * 2u)) & 3u;
    uint32_t mode = (code == 1u) ? PRISM_METAL_QUANT_W8
                  : ((code == 2u) ? PRISM_METAL_QUANT_W4_HADAMARD_128
                                  : (default_w4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : cfg->quant_mode));
    if (mode == PRISM_METAL_QUANT_GGML) return 0;
    return cg_make_weight_spec(mode, 0u, out_spec);
}

static inline int cg_resolve_moe_specs_ext(
    const PrismMetalLayerDesc* ld,
    CgWeightSpec* out_gu,
    CgWeightSpec* out_up,
    CgWeightSpec* out_dn
) {
    uint32_t gu_gid = ld->moe_ggml_type;
    if (PRISM_METAL_SLOT_IS_SET(ld->moe_quant_mode)) {
        uint32_t m_mode = PRISM_METAL_SLOT_MODE(ld->moe_quant_mode);
        uint32_t m_gid = ld->moe_ggml_type ? ld->moe_ggml_type : PRISM_METAL_SLOT_GGML_TYPE(ld->moe_quant_mode);
        gu_gid = m_gid;
        if (!cg_make_weight_spec(m_mode, m_gid, out_gu)) return 0;
    } else if (ld->moe_external_tiered != 0u) {
        if (!cg_make_weight_spec(PRISM_METAL_QUANT_GGML, ld->moe_ggml_type, out_gu)) return 0;
    } else {
        uint32_t mode = ld->moe_is_w4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8;
        if (!cg_make_weight_spec(mode, 0u, out_gu)) return 0;
    }
    if (out_up) {
        if (ld->moe_split_gate_up != 0u && out_gu->mode == PRISM_METAL_QUANT_GGML) {
            uint32_t up_gid = ld->moe_up_ggml_type ? ld->moe_up_ggml_type : gu_gid;
            if (!cg_make_weight_spec(PRISM_METAL_QUANT_GGML, up_gid, out_up)) return 0;
        } else {
            *out_up = *out_gu;
        }
    }
    if (PRISM_METAL_SLOT_IS_SET(ld->moe_down_quant_type)) {
        return cg_make_weight_spec(
            PRISM_METAL_SLOT_MODE(ld->moe_down_quant_type),
            PRISM_METAL_SLOT_GGML_TYPE(ld->moe_down_quant_type),
            out_dn);
    }
    *out_dn = *out_gu;
    return 1;
}

static inline int cg_resolve_moe_specs(
    const PrismMetalLayerDesc* ld,
    CgWeightSpec* out_gu,
    CgWeightSpec* out_dn
) {
    return cg_resolve_moe_specs_ext(ld, out_gu, NULL, out_dn);
}

static inline void cg_resolve_layer_roles(
    const PrismMetalModelConfig* cfg,
    const PrismMetalLayerDesc* ld,
    uint32_t* out_moe_mode,
    uint32_t* out_has_dense
) {
    int has_exp = (cfg->moe_num_experts > 0u &&
                   (ld->moe_external_tiered != 0u ||
                    (ld->moe_gate_up_w != NULL && ld->moe_down_w != NULL)));
    int is_gemma4 = has_exp && (cfg->moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL ||
                                (cfg->moe_mode == PRISM_METAL_MOE_NONE && cfg->qwen4_hc_count == 0u &&
                                 ld->moe_external_tiered == 0u));
    uint32_t eff_moe = PRISM_METAL_MOE_NONE;
    if (has_exp) {
        eff_moe = is_gemma4 ? PRISM_METAL_MOE_GEMMA4_PARALLEL
                            : ((cfg->moe_mode == PRISM_METAL_MOE_NONE) ? PRISM_METAL_MOE_SPARSE_SOFTMAX : cfg->moe_mode);
    }
    uint32_t has_dense = (ld->moe_has_dense_mlp != 0u || eff_moe == PRISM_METAL_MOE_NONE || is_gemma4 ||
                          (cfg->moe_mode == PRISM_METAL_MOE_NONE && ld->gate_w && ld->up_w && ld->down_w))
                       ? 1u : 0u;
    *out_moe_mode = eff_moe;
    *out_has_dense = has_dense;
}

static inline void cg_layer_rope_params(
    const CudaGraphModel* m,
    const CudaLayerState* lb,
    const float** out_tbl,
    float* out_factor
) {
    if (lb->sliding_window > 0u) {
        *out_tbl = m->rope_inv_freq_local;
        *out_factor = ((m->rope_inv_freq_local || !m->rope_inv_freq_global) && m->rope_attn_factor > 0.0f) ? m->rope_attn_factor : 1.0f;
    } else {
        *out_tbl = m->rope_inv_freq_global;
        *out_factor = (m->rope_attn_factor > 0.0f) ? m->rope_attn_factor : 1.0f;
    }
}

static inline void cg_attn_norm_needs(
    const CudaLayerState* lb,
    int is_kv_shared,
    int* need_raw,
    int* need_wht
) {
    int r = 0, w = 0;
    if (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
        for (uint32_t s = CG_SLOT_GDN_QKV; s <= CG_SLOT_GDN_B; ++s) {
            if (cg_spec_uses_wht(lb->slot_specs[s])) w = 1; else r = 1;
        }
    } else {
        if (cg_spec_uses_wht(lb->slot_specs[CG_SLOT_Q])) w = 1; else r = 1;
        if (!is_kv_shared) {
            if (cg_spec_uses_wht(lb->slot_specs[CG_SLOT_K])) w = 1; else r = 1;
            if (cg_spec_uses_wht(lb->slot_specs[CG_SLOT_V])) w = 1; else r = 1;
        }
    }
    *need_raw = r;
    *need_wht = w;
}

static inline void cg_mlp_norm_needs(
    const CudaLayerState* lb,
    int* need_raw,
    int* need_wht
) {
    int r = 0, w = 0;
    if (lb->has_dense_mlp) {
        if (cg_spec_uses_wht(lb->slot_specs[CG_SLOT_GATE])) w = 1; else r = 1;
        if (cg_spec_uses_wht(lb->slot_specs[CG_SLOT_UP])) w = 1; else r = 1;
    }
    if (lb->eff_moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX) {
        r = 1; /* Router F16 weights always consume unrotated post_attn_norm */
        if (cg_spec_uses_wht(lb->moe_gu_spec)) w = 1;
    }
    *need_raw = r;
    *need_wht = w;
}

/* ==================== Layer Weight & MoE Upload Helpers ==================== */

static int cg_upload_fused_qkv(
    CudaLayerState* lb,
    const PrismMetalLayerDesc* ld,
    CgWeightSpec spec,
    uint32_t q_out_dim,
    uint32_t kv_dim,
    uint32_t h,
    uint32_t gs
) {
    size_t qb = cg_spec_weight_bytes(spec, q_out_dim, h);
    size_t kb = cg_spec_weight_bytes(spec, kv_dim, h);
    size_t vb = kb;
    if (qb == 0u || kb == 0u) return 0;
    uint32_t total_qkv = q_out_dim + 2u * kv_dim;
    if (cudaMalloc((void**)&lb->qkv_w, qb + kb + vb) != cudaSuccess) return 0;
    if (cudaMemcpy(lb->qkv_w, ld->q_w, qb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(lb->qkv_w + qb, ld->k_w, kb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(lb->qkv_w + qb + kb, ld->v_w, vb, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(lb->qkv_w); lb->qkv_w = NULL;
        return 0;
    }
    if (cg_spec_has_scales(spec)) {
        size_t g_h = (size_t)((h + gs - 1u) / gs);
        float* tmp_s = (float*)malloc((size_t)total_qkv * g_h * sizeof(float));
        if (!tmp_s) {
            cudaFree(lb->qkv_w); lb->qkv_w = NULL;
            return 0;
        }
        memcpy(tmp_s, ld->q_s, (size_t)q_out_dim * g_h * sizeof(float));
        memcpy(tmp_s + (size_t)q_out_dim * g_h, ld->k_s, (size_t)kv_dim * g_h * sizeof(float));
        memcpy(tmp_s + (size_t)(q_out_dim + kv_dim) * g_h, ld->v_s, (size_t)kv_dim * g_h * sizeof(float));
        lb->qkv_s = cg_upload_scales_for_spec(spec, tmp_s, (size_t)total_qkv * g_h);
        free(tmp_s);
        if (!lb->qkv_s) {
            cudaFree(lb->qkv_w); lb->qkv_w = NULL;
            return 0;
        }
    }
    if (ld->q_b || ld->k_b || ld->v_b) {
        float* tmp_b = (float*)calloc(total_qkv, sizeof(float));
        if (!tmp_b) {
            cudaFree(lb->qkv_w); cudaFree(lb->qkv_s);
            lb->qkv_w = NULL; lb->qkv_s = NULL;
            return 0;
        }
        if (ld->q_b) memcpy(tmp_b, ld->q_b, (size_t)q_out_dim * sizeof(float));
        if (ld->k_b) memcpy(tmp_b + q_out_dim, ld->k_b, (size_t)kv_dim * sizeof(float));
        if (ld->v_b) memcpy(tmp_b + q_out_dim + kv_dim, ld->v_b, (size_t)kv_dim * sizeof(float));
        lb->qkv_b = (float*)cg_upload_raw(tmp_b, (size_t)total_qkv * sizeof(float));
        free(tmp_b);
        if (!lb->qkv_b) {
            cudaFree(lb->qkv_w); cudaFree(lb->qkv_s);
            lb->qkv_w = NULL; lb->qkv_s = NULL;
            return 0;
        }
    }
    lb->qkv_fused = 1u;
    lb->qkv_fused_spec = spec;
    lb->qkv_fused_w4 = (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
    return 1;
}

static int cg_upload_fused_gate_up(
    CudaLayerState* lb,
    const PrismMetalLayerDesc* ld,
    CgWeightSpec spec,
    uint32_t inter_dim,
    uint32_t h,
    uint32_t gs
) {
    size_t gb = cg_spec_weight_bytes(spec, inter_dim, h);
    if (gb == 0u) return 0;
    if (cudaMalloc((void**)&lb->gate_up_w, gb * 2u) != cudaSuccess) return 0;
    if (cudaMemcpy(lb->gate_up_w, ld->gate_w, gb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(lb->gate_up_w + gb, ld->up_w, gb, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(lb->gate_up_w); lb->gate_up_w = NULL;
        return 0;
    }
    if (cg_spec_has_scales(spec)) {
        size_t g_h = (size_t)((h + gs - 1u) / gs);
        float* tmp_s = (float*)malloc((size_t)(2u * inter_dim) * g_h * sizeof(float));
        if (!tmp_s) {
            cudaFree(lb->gate_up_w); lb->gate_up_w = NULL;
            return 0;
        }
        memcpy(tmp_s, ld->gate_s, (size_t)inter_dim * g_h * sizeof(float));
        memcpy(tmp_s + (size_t)inter_dim * g_h, ld->up_s, (size_t)inter_dim * g_h * sizeof(float));
        lb->gate_up_s = cg_upload_scales_for_spec(spec, tmp_s, (size_t)(2u * inter_dim) * g_h);
        free(tmp_s);
        if (!lb->gate_up_s) {
            cudaFree(lb->gate_up_w); lb->gate_up_w = NULL;
            return 0;
        }
    }
    lb->gate_up_fused = 1u;
    lb->gate_up_fused_spec = spec;
    lb->gate_up_fused_w4 = (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
    return 1;
}

static void cg_fill_host_mapped_scales(CgWeightSpec spec, void* dst_mapped, const float* src, size_t elems) {
    if (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) {
        uint8_t* dst = (uint8_t*)dst_mapped;
        for (size_t i = 0u; i < elems; ++i) dst[i] = cg_f32_to_ue8m0_host(src[i]);
    } else {
        __half* dst = (__half*)dst_mapped;
        for (size_t i = 0u; i < elems; ++i) dst[i] = __float2half(src[i]);
    }
}

static int cg_upload_moe_layer(
    CudaGraphModel* m,
    const PrismMetalModelConfig* cfg,
    const PrismMetalLayerDesc* all_layers,
    uint32_t layer_idx,
    const PrismMetalLayerDesc* ld,
    CudaLayerState* lb,
    uint32_t* moe_vram_layers,
    uint32_t* moe_host_layers,
    uint32_t* moe_pageable_layers,
    uint32_t* moe_ext_layers
) {
    uint32_t ne = cfg->moe_num_experts;
    uint32_t h = cfg->hidden_size;
    uint32_t mi = cfg->moe_inter_dim;
    uint32_t gs = cfg->group_size;
    if (!cg_resolve_moe_specs_ext(ld, &lb->moe_gu_spec, &lb->moe_up_spec, &lb->moe_dn_spec)) return 0;
    lb->moe_is_w4 = (lb->moe_gu_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 &&
                     lb->moe_dn_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
    lb->moe_down_wht = ld->moe_down_wht;
    lb->moe_split_gate_up = ld->moe_split_gate_up;
    lb->moe_interleaved_gate_up = ld->moe_interleaved_gate_up;

    if (!ld->moe_router_proj_w) return 0;
    lb->moe_router_proj_f16 = cg_upload_f16_from_f32(ld->moe_router_proj_w, (size_t)ne * h);
    if (!lb->moe_router_proj_f16) return 0;
    if (ld->moe_router_bias) {
        lb->moe_router_bias = (float*)cg_upload_raw(ld->moe_router_bias, (size_t)ne * sizeof(float));
        if (!lb->moe_router_bias) return 0;
    }
    if (ld->moe_router_linear_bias) {
        lb->moe_router_linear_bias = (float*)cg_upload_raw(ld->moe_router_linear_bias, (size_t)ne * sizeof(float));
        if (!lb->moe_router_linear_bias) return 0;
    }
    if (ld->moe_gate_bias) {
        lb->moe_gate_bias = (float*)cg_upload_raw(ld->moe_gate_bias, (size_t)ne * mi * sizeof(float));
        if (!lb->moe_gate_bias) return 0;
    }
    if (ld->moe_up_bias) {
        lb->moe_up_bias = (float*)cg_upload_raw(ld->moe_up_bias, (size_t)ne * mi * sizeof(float));
        if (!lb->moe_up_bias) return 0;
    }
    if (ld->moe_down_bias) {
        lb->moe_down_bias = (float*)cg_upload_raw(ld->moe_down_bias, (size_t)ne * h * sizeof(float));
        if (!lb->moe_down_bias) return 0;
    }
    if (ld->moe_shared_expert_gate) {
        lb->q4_shared_expert_gate = cg_upload_f16_from_f32(ld->moe_shared_expert_gate, (size_t)h);
        if (!lb->q4_shared_expert_gate) return 0;
    }
    if (ld->moe_router_scale) {
        lb->moe_router_scale = (float*)cg_upload_raw(ld->moe_router_scale, (size_t)h * sizeof(float));
        if (!lb->moe_router_scale) return 0;
    }
    if (ld->moe_per_expert_scale) {
        lb->moe_per_expert_scale = (float*)cg_upload_raw(ld->moe_per_expert_scale, (size_t)ne * sizeof(float));
        if (!lb->moe_per_expert_scale) return 0;
    }
    if (ld->moe_pre_norm_2) {
        lb->moe_pre_norm_2 = (float*)cg_upload_raw(ld->moe_pre_norm_2, (size_t)h * sizeof(float));
        if (!lb->moe_pre_norm_2) return 0;
    }
    if (ld->moe_post_norm_1) {
        lb->moe_post_norm_1 = (float*)cg_upload_raw(ld->moe_post_norm_1, (size_t)h * sizeof(float));
        if (!lb->moe_post_norm_1) return 0;
    }
    if (ld->moe_post_norm_2) {
        lb->moe_post_norm_2 = (float*)cg_upload_raw(ld->moe_post_norm_2, (size_t)h * sizeof(float));
        if (!lb->moe_post_norm_2) return 0;
    }
    if (lb->eff_moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL &&
        (!lb->moe_router_scale || !lb->moe_per_expert_scale || !lb->moe_pre_norm_2 ||
         !lb->moe_post_norm_1 || !lb->moe_post_norm_2)) {
        return 0;
    }

    if (ld->moe_external_tiered != 0u) {
        if (lb->moe_gu_spec.mode != PRISM_METAL_QUANT_GGML ||
            lb->moe_dn_spec.mode != PRISM_METAL_QUANT_GGML ||
            (ld->moe_split_gate_up != 0u && lb->moe_up_spec.mode != PRISM_METAL_QUANT_GGML)) {
            return 0;
        }
        uint32_t g_rows = (ld->moe_split_gate_up != 0u) ? mi : (2u * mi);
        if (cg_spec_weight_bytes(lb->moe_gu_spec, g_rows, h) == 0u ||
            cg_spec_weight_bytes(lb->moe_dn_spec, h, mi) == 0u ||
            (ld->moe_split_gate_up != 0u && cg_spec_weight_bytes(lb->moe_up_spec, mi, h) == 0u)) {
            return 0;
        }
        lb->moe_external_tiered = 1u;
        lb->moe_on_host = 1u;
        lb->moe_host_is_pinned = 0u;
        lb->moe_host_pinned_bytes = 0u;
        if (moe_ext_layers) (*moe_ext_layers)++;
        return 1;
    }

    size_t gu_w_b = (size_t)ne * cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
    size_t dn_w_b = (size_t)ne * cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
    size_t gu_s_n = (size_t)ne * cg_spec_scale_elems(lb->moe_gu_spec, 2u * mi, h, gs);
    size_t dn_s_n = (size_t)ne * cg_spec_scale_elems(lb->moe_dn_spec, h, mi, gs);
    size_t gu_s_b = gu_s_n * cg_spec_scale_elem_size(lb->moe_gu_spec);
    size_t dn_s_b = dn_s_n * cg_spec_scale_elem_size(lb->moe_dn_spec);
    if (gu_w_b == 0u || dn_w_b == 0u) return 0;
    if ((gu_s_b > 0u && !ld->moe_gate_up_s) || (dn_s_b > 0u && !ld->moe_down_s)) return 0;

    size_t free_vram = 0u, total_vram = 0u;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
        free_vram = 0u;
        total_vram = 0u;
    }
    const size_t vram_reserve = cg_compute_dynamic_vram_reserve(cfg, all_layers, layer_idx, total_vram);
    const size_t total_layer_vram = gu_w_b + gu_s_b + dn_w_b + dn_s_b;
    if (free_vram > total_layer_vram + vram_reserve) {
        lb->moe_on_host = 0u;
        lb->moe_host_is_pinned = 0u;
        lb->moe_host_pinned_bytes = 0u;
        if (!cg_upload_weight_and_scales(lb->moe_gu_spec, ne * 2u * mi, h, gs, ld->moe_gate_up_w, ld->moe_gate_up_s, &lb->moe_gate_up_w, &lb->moe_gate_up_s) ||
            !cg_upload_weight_and_scales(lb->moe_dn_spec, ne * h, mi, gs, ld->moe_down_w, ld->moe_down_s, &lb->moe_down_w, &lb->moe_down_s)) {
            return 0;
        }
        (*moe_vram_layers)++;
        return 1;
    }

    lb->moe_on_host = 1u;
    lb->moe_gu_w_bytes = gu_w_b;
    lb->moe_gu_s_bytes = gu_s_b;
    lb->moe_dn_w_bytes = dn_w_b;
    lb->moe_dn_s_bytes = dn_s_b;

    uint32_t init_tk = (cfg->moe_top_k <= 16u) ? cfg->moe_top_k : 16u;
    if (init_tk > ne) init_tk = ne;
    for (uint32_t k = 0u; k < init_tk; ++k) {
        lb->moe_last_top_idx[k] = k;
    }
    lb->moe_last_top_count = init_tk;

    /* Bounded host-pinned memory tracker (D4): re-read effective budget so explicit caller override
     * is honored even when post-mmap GlobalMemoryStatusEx free_ram temporarily dips on 32GB hosts. */
    uint64_t effective_budget = cg_effective_moe_pinned_budget_unlocked();
    m->moe_pinned_budget_bytes = effective_budget;
    uint64_t layer_host_bytes = (uint64_t)total_layer_vram;
    int can_try_pinned = (effective_budget >= g_moe_pinned_allocated_bytes &&
                          layer_host_bytes <= (effective_budget - g_moe_pinned_allocated_bytes)) ? 1 : 0;

    if (can_try_pinned) {
        void* p_gu_w = NULL;
        void* p_dn_w = NULL;
        void* p_gu_s = NULL;
        void* p_dn_s = NULL;
        if (cudaHostAlloc(&p_gu_w, gu_w_b, cudaHostAllocMapped) == cudaSuccess &&
            cudaHostAlloc(&p_dn_w, dn_w_b, cudaHostAllocMapped) == cudaSuccess &&
            (gu_s_b == 0u || cudaHostAlloc(&p_gu_s, gu_s_b, cudaHostAllocMapped) == cudaSuccess) &&
            (dn_s_b == 0u || cudaHostAlloc(&p_dn_s, dn_s_b, cudaHostAllocMapped) == cudaSuccess)) {
            uint8_t* d_gu_w = NULL;
            uint8_t* d_dn_w = NULL;
            void* d_gu_s = NULL;
            void* d_dn_s = NULL;
            if (cudaHostGetDevicePointer((void**)&d_gu_w, p_gu_w, 0) == cudaSuccess &&
                cudaHostGetDevicePointer((void**)&d_dn_w, p_dn_w, 0) == cudaSuccess &&
                (gu_s_b == 0u || cudaHostGetDevicePointer(&d_gu_s, p_gu_s, 0) == cudaSuccess) &&
                (dn_s_b == 0u || cudaHostGetDevicePointer(&d_dn_s, p_dn_s, 0) == cudaSuccess)) {
                memcpy(p_gu_w, ld->moe_gate_up_w, gu_w_b);
                memcpy(p_dn_w, ld->moe_down_w, dn_w_b);
                if (gu_s_b > 0u) cg_fill_host_mapped_scales(lb->moe_gu_spec, p_gu_s, ld->moe_gate_up_s, gu_s_n);
                if (dn_s_b > 0u) cg_fill_host_mapped_scales(lb->moe_dn_spec, p_dn_s, ld->moe_down_s, dn_s_n);
                lb->moe_host_gu_w = p_gu_w;
                lb->moe_host_dn_w = p_dn_w;
                lb->moe_host_gu_s = p_gu_s;
                lb->moe_host_dn_s = p_dn_s;
                lb->moe_gate_up_w = d_gu_w;
                lb->moe_down_w = d_dn_w;
                lb->moe_gate_up_s = d_gu_s;
                lb->moe_down_s = d_dn_s;
                lb->moe_host_is_pinned = 1u;
                lb->moe_host_pinned_bytes = total_layer_vram;
                g_moe_pinned_allocated_bytes += layer_host_bytes;
                m->moe_pinned_allocated_bytes += layer_host_bytes;
                (*moe_host_layers)++;
                return 1;
            }
        }
        /* Pinned allocation/mapping failed under driver limits -> release partials and fall back cleanly. */
        if (p_gu_w) cudaFreeHost(p_gu_w);
        if (p_dn_w) cudaFreeHost(p_dn_w);
        if (p_gu_s) cudaFreeHost(p_gu_s);
        if (p_dn_s) cudaFreeHost(p_dn_s);
        (void)cudaGetLastError();
    }

    /* Clean fallback to pageable host memory + bounded VRAM staging arena (prevents Windows WDDM OOM). */
    lb->moe_host_is_pinned = 0u;
    lb->moe_host_pinned_bytes = 0u;
    lb->moe_host_gu_w = malloc(gu_w_b);
    lb->moe_host_dn_w = malloc(dn_w_b);
    lb->moe_host_gu_s = (gu_s_b > 0u) ? malloc(gu_s_b) : NULL;
    lb->moe_host_dn_s = (dn_s_b > 0u) ? malloc(dn_s_b) : NULL;
    if (!lb->moe_host_gu_w || !lb->moe_host_dn_w ||
        (gu_s_b > 0u && !lb->moe_host_gu_s) || (dn_s_b > 0u && !lb->moe_host_dn_s)) {
        free(lb->moe_host_gu_w); lb->moe_host_gu_w = NULL;
        free(lb->moe_host_dn_w); lb->moe_host_dn_w = NULL;
        free(lb->moe_host_gu_s); lb->moe_host_gu_s = NULL;
        free(lb->moe_host_dn_s); lb->moe_host_dn_s = NULL;
        return 0;
    }
    memcpy(lb->moe_host_gu_w, ld->moe_gate_up_w, gu_w_b);
    memcpy(lb->moe_host_dn_w, ld->moe_down_w, dn_w_b);
    if (gu_s_b > 0u) cg_fill_host_mapped_scales(lb->moe_gu_spec, lb->moe_host_gu_s, ld->moe_gate_up_s, gu_s_n);
    if (dn_s_b > 0u) cg_fill_host_mapped_scales(lb->moe_dn_spec, lb->moe_host_dn_s, ld->moe_down_s, dn_s_n);
    lb->moe_gate_up_w = NULL;
    lb->moe_down_w = NULL;
    lb->moe_gate_up_s = NULL;
    lb->moe_down_s = NULL;
    (*moe_host_layers)++;
    if (moe_pageable_layers) (*moe_pageable_layers)++;
    return 1;
}

#endif /* PRISM_HAL_CUDA_GRAPH_UPLOAD_CUH */
