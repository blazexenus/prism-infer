/* ==================== CUDA GDN Recurrent State Snapshot / Restore (Multi-Turn Prefix Reuse) ==================== */
#ifndef PRISM_HAL_CUDA_GDN_SNAPSHOT_CUH
#define PRISM_HAL_CUDA_GDN_SNAPSHOT_CUH

#include <stddef.h>
#include <stdint.h>

static uint64_t cg_gdn_state_bytes_locked(
    const CudaGraphModel* m,
    int* out_valid,
    size_t* out_conv_bytes,
    size_t* out_ssm_bytes
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t conv_dim = 2u * c.gdn_num_k_heads * c.gdn_k_head_dim + c.gdn_num_v_heads * c.gdn_v_head_dim;
    uint32_t conv_sl = (c.gdn_conv_kernel > 1u) ? (c.gdn_conv_kernel - 1u) : 1u;
    size_t conv_bytes = (size_t)conv_dim * conv_sl * sizeof(float);
    size_t ssm_bytes = (size_t)c.gdn_num_v_heads * c.gdn_k_head_dim * c.gdn_v_head_dim * sizeof(float);
    uint64_t total = 0ull;
    int valid = 1;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        const CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_LINEAR_GDN) {
            continue;
        }
        if (!lb->gdn_conv_state || !lb->gdn_ssm_state || conv_bytes == 0u || ssm_bytes == 0u) {
            valid = 0;
            break;
        }
        total += (uint64_t)conv_bytes + (uint64_t)ssm_bytes;
    }
    if (out_valid) *out_valid = valid;
    if (out_conv_bytes) *out_conv_bytes = conv_bytes;
    if (out_ssm_bytes) *out_ssm_bytes = ssm_bytes;
    return total;
}

static int32_t cg_gdn_transfer_state(
    uint64_t handle,
    uint8_t* out_buf,
    const uint8_t* in_buf,
    size_t buf_bytes,
    int is_snapshot
) {
    if (handle == 0u) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream && cudaStreamSynchronize(m->stream) != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    int valid = 0;
    size_t conv_bytes = 0u, ssm_bytes = 0u;
    uint64_t total = cg_gdn_state_bytes_locked(m, &valid, &conv_bytes, &ssm_bytes);
    if (!valid || total > (uint64_t)SIZE_MAX) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (total == 0ull) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return 0;
    }
    if ((is_snapshot ? (out_buf == NULL) : (in_buf == NULL)) || buf_bytes < (size_t)total) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint32_t slot = m->active_kv_slot;
    if (slot >= m->kv_slot_count) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    size_t cursor = 0u;
    cudaError_t err = cudaSuccess;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_LINEAR_GDN) {
            continue;
        }
        float* conv_slot = lb->gdn_conv_state + (size_t)slot * lb->gdn_conv_slot_elems;
        float* ssm_slot = lb->gdn_ssm_state + (size_t)slot * lb->gdn_ssm_slot_elems;
        if (is_snapshot) {
            err = cudaMemcpy(out_buf + cursor, conv_slot, conv_bytes, cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) break;
            cursor += conv_bytes;
            err = cudaMemcpy(out_buf + cursor, ssm_slot, ssm_bytes, cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) break;
            cursor += ssm_bytes;
        } else {
            err = cudaMemcpy(conv_slot, in_buf + cursor, conv_bytes, cudaMemcpyHostToDevice);
            if (err != cudaSuccess) break;
            cursor += conv_bytes;
            err = cudaMemcpy(ssm_slot, in_buf + cursor, ssm_bytes, cudaMemcpyHostToDevice);
            if (err != cudaSuccess) break;
            cursor += ssm_bytes;
        }
    }
    if (err == cudaSuccess && !is_snapshot) {
        m->shadow_captured = 0;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_gdn_state_bytes(
    uint64_t handle,
    uint64_t* out_bytes
) {
    if (handle == 0u || !out_bytes) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    int valid = 0;
    uint64_t total = cg_gdn_state_bytes_locked(m, &valid, NULL, NULL);
    if (valid) {
        *out_bytes = total;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return valid ? 0 : -1;
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_gdn_snapshot(
    uint64_t handle,
    uint8_t* out_buf,
    size_t out_buf_bytes
) {
    return cg_gdn_transfer_state(handle, out_buf, NULL, out_buf_bytes, 1);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_gdn_restore(
    uint64_t handle,
    const uint8_t* in_buf,
    size_t in_buf_bytes
) {
    return cg_gdn_transfer_state(handle, NULL, in_buf, in_buf_bytes, 0);
}

/* ==================== CUDA Block-Level KV Export / Import (GPU <-> L2 Pinned RAM / L3 NVMe) ==================== */

static int cg_kv_block_bytes_locked(
    const CudaGraphModel* m,
    uint32_t block_tokens,
    uint64_t* out_bytes
) {
    if (!m || block_tokens == 0u || !out_bytes) return 0;
    uint32_t kv_dtype = m->kv_cache_dtype;
    int is_int8 = (kv_dtype == PRISM_KV_DTYPE_INT8);
    uint64_t elem_bytes = (uint64_t)cg_kv_elem_bytes(kv_dtype);
    uint64_t total = 0ull;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        const CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || lb->kv_source_layer >= 0) {
            continue;
        }
        uint64_t kv_dim = (uint64_t)lb->num_kv_heads * (uint64_t)lb->head_dim;
        uint64_t kv_bytes = (uint64_t)block_tokens * kv_dim * elem_bytes;
        uint64_t sc_bytes = is_int8
            ? ((uint64_t)block_tokens * (uint64_t)lb->num_kv_heads * (uint64_t)sizeof(__half))
            : 0ull;
        if (kv_bytes > (UINT64_MAX - total) / 2ull) return 0;
        total += kv_bytes * 2ull;
        if (sc_bytes > (UINT64_MAX - total) / 2ull) return 0;
        total += sc_bytes * 2ull;
    }
    *out_bytes = total;
    return 1;
}

static cudaError_t cg_kv_copy_plane_block(
    void* gpu_ptr,
    uint32_t slot_idx,
    uint32_t kv_cap,
    uint32_t sliding_window,
    uint32_t tok_start,
    uint32_t block_tokens,
    size_t row_bytes,
    uint8_t* dst_host,
    const uint8_t* src_host,
    int is_export
) {
    uint8_t* gpu_base = (uint8_t*)gpu_ptr + (size_t)slot_idx * (size_t)kv_cap * row_bytes;
    if (sliding_window == 0u) {
        size_t gpu_off = (size_t)tok_start * row_bytes;
        size_t bytes = (size_t)block_tokens * row_bytes;
        return is_export
            ? cudaMemcpy(dst_host, gpu_base + gpu_off, bytes, cudaMemcpyDeviceToHost)
            : cudaMemcpy(gpu_base + gpu_off, src_host, bytes, cudaMemcpyHostToDevice);
    }
    size_t cap = (size_t)kv_cap;
    size_t pos0 = (size_t)tok_start % cap;
    if (pos0 + (size_t)block_tokens <= cap) {
        size_t gpu_off = pos0 * row_bytes;
        size_t bytes = (size_t)block_tokens * row_bytes;
        return is_export
            ? cudaMemcpy(dst_host, gpu_base + gpu_off, bytes, cudaMemcpyDeviceToHost)
            : cudaMemcpy(gpu_base + gpu_off, src_host, bytes, cudaMemcpyHostToDevice);
    }
    if ((size_t)block_tokens <= cap) {
        size_t first_tokens = cap - pos0;
        size_t first_bytes = first_tokens * row_bytes;
        size_t second_bytes = ((size_t)block_tokens - first_tokens) * row_bytes;
        cudaError_t err = is_export
            ? cudaMemcpy(dst_host, gpu_base + pos0 * row_bytes, first_bytes, cudaMemcpyDeviceToHost)
            : cudaMemcpy(gpu_base + pos0 * row_bytes, src_host, first_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        return is_export
            ? cudaMemcpy(dst_host + first_bytes, gpu_base, second_bytes, cudaMemcpyDeviceToHost)
            : cudaMemcpy(gpu_base, src_host + first_bytes, second_bytes, cudaMemcpyHostToDevice);
    }
    for (uint32_t t = 0u; t < block_tokens; ++t) {
        size_t ring_pos = ((size_t)tok_start + (size_t)t) % cap;
        size_t h_off = (size_t)t * row_bytes;
        size_t g_off = ring_pos * row_bytes;
        cudaError_t err = is_export
            ? cudaMemcpy(dst_host + h_off, gpu_base + g_off, row_bytes, cudaMemcpyDeviceToHost)
            : cudaMemcpy(gpu_base + g_off, src_host + h_off, row_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

static int32_t cg_kv_transfer_blocks(
    uint64_t handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    uint8_t* out_buf,
    const uint8_t* in_buf,
    size_t buf_bytes,
    int is_export
) {
    if (handle == 0u || block_tokens == 0u) return -1;
    if (num_blocks > 0u && (!block_indices || (is_export ? !out_buf : !in_buf))) {
        return -1;
    }
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream && cudaStreamSynchronize(m->stream) != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint32_t kv_slots = (m->kv_slot_count > 0u) ? m->kv_slot_count : 1u;
    if (slot_idx >= kv_slots) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint64_t block_bytes = 0ull;
    if (!cg_kv_block_bytes_locked(m, block_tokens, &block_bytes)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (num_blocks > 0u && block_bytes > (uint64_t)SIZE_MAX / (uint64_t)num_blocks) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    size_t total_bytes = (size_t)num_blocks * (size_t)block_bytes;
    if (buf_bytes < total_bytes) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint32_t max_tok_end = 0u;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        uint64_t ts = (uint64_t)block_indices[b] * (uint64_t)block_tokens;
        uint64_t te = ts + (uint64_t)block_tokens;
        if (te > (uint64_t)m->cfg.max_seq_len) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        if ((uint32_t)te > max_tok_end) {
            max_tok_end = (uint32_t)te;
        }
    }
    if (!is_export && max_tok_end > 0u && !cg_ensure_kv_capacity(m, max_tok_end, 0)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint32_t kv_dtype = m->kv_cache_dtype;
    int is_int8 = (kv_dtype == PRISM_KV_DTYPE_INT8);
    size_t elem_bytes = cg_kv_elem_bytes(kv_dtype);
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        const CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || lb->kv_source_layer >= 0) {
            continue;
        }
        if (!lb->k_cache || !lb->v_cache || lb->kv_cap == 0u ||
            (is_int8 && (!lb->k_scale || !lb->v_scale))) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        if (is_export && lb->sliding_window == 0u && max_tok_end > lb->kv_cap) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    size_t cursor = 0u;
    cudaError_t err = cudaSuccess;
    for (uint32_t b = 0u; b < num_blocks && err == cudaSuccess; ++b) {
        uint32_t tok_start = block_indices[b] * block_tokens;
        for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || lb->kv_source_layer >= 0) {
                continue;
            }
            size_t kv_row_bytes = (size_t)lb->num_kv_heads * (size_t)lb->head_dim * elem_bytes;
            size_t kv_blk_bytes = (size_t)block_tokens * kv_row_bytes;
            err = cg_kv_copy_plane_block(
                lb->k_cache, slot_idx, lb->kv_cap, lb->sliding_window, tok_start, block_tokens,
                kv_row_bytes, is_export ? (out_buf + cursor) : NULL,
                is_export ? NULL : (in_buf + cursor), is_export);
            if (err != cudaSuccess) break;
            cursor += kv_blk_bytes;
            err = cg_kv_copy_plane_block(
                lb->v_cache, slot_idx, lb->kv_cap, lb->sliding_window, tok_start, block_tokens,
                kv_row_bytes, is_export ? (out_buf + cursor) : NULL,
                is_export ? NULL : (in_buf + cursor), is_export);
            if (err != cudaSuccess) break;
            cursor += kv_blk_bytes;
            if (is_int8) {
                size_t sc_row_bytes = (size_t)lb->num_kv_heads * sizeof(__half);
                size_t sc_blk_bytes = (size_t)block_tokens * sc_row_bytes;
                err = cg_kv_copy_plane_block(
                    lb->k_scale, slot_idx, lb->kv_cap, lb->sliding_window, tok_start, block_tokens,
                    sc_row_bytes, is_export ? (out_buf + cursor) : NULL,
                    is_export ? NULL : (in_buf + cursor), is_export);
                if (err != cudaSuccess) break;
                cursor += sc_blk_bytes;
                err = cg_kv_copy_plane_block(
                    lb->v_scale, slot_idx, lb->kv_cap, lb->sliding_window, tok_start, block_tokens,
                    sc_row_bytes, is_export ? (out_buf + cursor) : NULL,
                    is_export ? NULL : (in_buf + cursor), is_export);
                if (err != cudaSuccess) break;
                cursor += sc_blk_bytes;
            }
        }
    }
    if (err == cudaSuccess && !is_export) {
        m->shadow_captured = 0;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_kv_block_bytes(
    uint64_t handle,
    uint32_t block_tokens,
    uint64_t* out_bytes
) {
    if (handle == 0u || block_tokens == 0u || !out_bytes) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint64_t bytes = 0ull;
    int ok = cg_kv_block_bytes_locked(m, block_tokens, &bytes);
    if (ok) {
        *out_bytes = bytes;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return ok ? 0 : -1;
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_kv_export_blocks(
    uint64_t handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    uint8_t* out_buf,
    size_t out_buf_bytes
) {
    return cg_kv_transfer_blocks(
        handle, slot_idx, block_tokens, block_indices, num_blocks,
        out_buf, NULL, out_buf_bytes, 1);
}

extern "C" PRISM_HAL_EXPORT int32_t prism_cuda_graph_kv_import_blocks(
    uint64_t handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    const uint8_t* in_buf,
    size_t in_buf_bytes
) {
    return cg_kv_transfer_blocks(
        handle, slot_idx, block_tokens, block_indices, num_blocks,
        NULL, in_buf, in_buf_bytes, 0);
}

#endif /* PRISM_HAL_CUDA_GDN_SNAPSHOT_CUH */
