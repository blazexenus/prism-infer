#pragma once
#ifndef PRISM_HAL_CUDA_FA2_ATTN_CUH
#define PRISM_HAL_CUDA_FA2_ATTN_CUH

#define CG_FA2_BM 16u
#define CG_FA2_BN 32u
#define CG_FA2_MAX_HD 256u
#define CG_FA2_STRIDE 264u /* +8 halves = +16B for bank-conflict-free 16B WMMA alignment */

__device__ __forceinline__ float cg_fa2_load_kv_elem(
    const int8_t* __restrict__ cache,
    size_t elem_off,
    uint32_t d,
    uint32_t kv_dtype
) {
    if (kv_dtype == PRISM_KV_DTYPE_FP16) {
        const __half* p = reinterpret_cast<const __half*>(cache) + elem_off;
        return __half2float(__ldg(&p[d]));
    }
    if (kv_dtype == PRISM_KV_DTYPE_FP8) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache) + elem_off;
        return cg_fp8_e4m3_to_f32(__ldg(&p[d]));
    }
    return (float)__ldg(&cache[elem_off + d]);
}

template <bool HAS_SINKS, bool RERANK_MODE>
__device__ __forceinline__ void cg_gqa_prefill_attn_tiled_fa2_impl(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ doc_starts,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t batch_size,
    uint32_t prefix_len,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t kv_slot,
    uint32_t q_tile_b_base,
    __half* s_q_f16,
    __half* s_kv_f16,
    float* s_s_f32,
    float* s_ks,
    float* s_vs,
    uint32_t* s_doc_starts
) {
    uint32_t head = blockIdx.x;
    if (head >= q_heads || q_tile_b_base >= batch_size || head_dim == 0u || head_dim > CG_FA2_MAX_HD) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / (heads_per_kv > 0u ? heads_per_kv : 1u);
    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    size_t kv_slot_base = (size_t)kv_slot * (size_t)kv_cap;
    uint32_t padded_hd = (head_dim + 15u) & ~15u;
    uint32_t b_end = q_tile_b_base + CG_FA2_BM;
    if (b_end > batch_size) b_end = batch_size;
    uint32_t q_rows = b_end - q_tile_b_base;
    bool is_ring = (sliding_window > 0u && kv_cap > 0u);

    uint32_t q_elems = CG_FA2_BM * padded_hd;
    for (uint32_t i = tid; i < q_elems; i += blockDim.x) {
        uint32_t r = i / padded_hd;
        uint32_t d = i % padded_hd;
        float qv = 0.0f;
        if (r < q_rows && d < head_dim) {
            const float* q_ptr = Q + (size_t)(q_tile_b_base + r) * q_row + (size_t)head * head_dim;
            qv = __ldg(&q_ptr[d]);
        }
        s_q_f16[r * CG_FA2_STRIDE + d] = __float2half(qv);
    }

    float o_reg[4][8];
    float m_reg[4];
    float l_reg[4];
    uint32_t n_el = (head_dim + 31u) >> 5;
    for (uint32_t r_loc = 0u; r_loc < 4u; ++r_loc) {
        m_reg[r_loc] = -1e38f;
        l_reg[r_loc] = 0.0f;
        for (uint32_t e = 0u; e < 8u; ++e) o_reg[r_loc][e] = 0.0f;
    }

    if (RERANK_MODE) {
        if (tid < q_rows) {
            s_doc_starts[tid] = __ldg(&doc_starts[q_tile_b_base + tid]);
        }
    }
    __syncthreads();

    uint32_t tile_kv_end = start_pos + b_end;
    uint32_t first_q_end = start_pos + q_tile_b_base + 1u;
    uint32_t min_doc_start = tile_kv_end;
    uint32_t tile_kv_start = 0u;
    if (RERANK_MODE) {
        for (uint32_t r = 0u; r < q_rows; ++r) {
            uint32_t ds = s_doc_starts[r];
            if (ds < min_doc_start) min_doc_start = ds;
        }
        if (prefix_len == 0u) {
            tile_kv_start = min_doc_start;
            if (sliding_window > 0u && first_q_end > sliding_window) {
                uint32_t win_start = first_q_end - sliding_window;
                if (win_start > tile_kv_start) tile_kv_start = win_start;
            }
        }
    } else {
        tile_kv_start = (sliding_window > 0u && first_q_end > sliding_window)
            ? (first_q_end - sliding_window) : 0u;
    }

    for (uint32_t k0 = tile_kv_start; k0 < tile_kv_end; k0 += CG_FA2_BN) {
        if (RERANK_MODE && k0 >= prefix_len && (k0 + CG_FA2_BN) <= min_doc_start) {
            continue;
        }
        uint32_t k_len = tile_kv_end - k0;
        if (k_len > CG_FA2_BN) k_len = CG_FA2_BN;

        if (tid < CG_FA2_BN) {
            float ks = 1.0f, vs = 1.0f;
            if (tid < k_len && kv_dtype == PRISM_KV_DTYPE_INT8) {
                uint32_t t = k0 + tid;
                uint32_t local_slot = is_ring ? (t % kv_cap) : t;
                size_t sc_i = (kv_slot_base + (size_t)local_slot) * kv_heads + kv_h;
                ks = __half2float(__ldg(&K_scale[sc_i]));
                vs = __half2float(__ldg(&V_scale[sc_i]));
            }
            s_ks[tid] = ks;
            s_vs[tid] = vs;
        }
        uint32_t kv_elems = CG_FA2_BN * padded_hd;
        for (uint32_t i = tid; i < kv_elems; i += blockDim.x) {
            uint32_t n = i / padded_hd;
            uint32_t d = i % padded_hd;
            float kv = 0.0f;
            if (n < k_len && d < head_dim) {
                uint32_t t = k0 + n;
                uint32_t local_slot = is_ring ? (t % kv_cap) : t;
                size_t elem_off = (kv_slot_base + (size_t)local_slot) * kv_dim + k_off;
                kv = cg_fa2_load_kv_elem(K_cache, elem_off, d, kv_dtype);
            }
            s_kv_f16[n * CG_FA2_STRIDE + d] = __float2half(kv);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        if (warp < 2u) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            uint32_t col_off = warp * 16u;
            for (uint32_t k = 0u; k < padded_hd; k += 16u) {
                nvcuda::wmma::load_matrix_sync(
                    a_frag, reinterpret_cast<const half*>(&s_q_f16[k]), CG_FA2_STRIDE);
                nvcuda::wmma::load_matrix_sync(
                    b_frag, reinterpret_cast<const half*>(&s_kv_f16[col_off * CG_FA2_STRIDE + k]), CG_FA2_STRIDE);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(
                &s_s_f32[col_off], c_frag, CG_FA2_BN, nvcuda::wmma::mem_row_major);
        }
#else
        for (uint32_t r_loc = 0u; r_loc < 4u; ++r_loc) {
            uint32_t row = warp * 4u + r_loc;
            float dot = 0.0f;
            if (row < q_rows && lane < k_len) {
                const __half* qp = &s_q_f16[row * CG_FA2_STRIDE];
                const __half* kp = &s_kv_f16[lane * CG_FA2_STRIDE];
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot = fmaf(__half2float(qp[d]), __half2float(kp[d]), dot);
                }
            }
            s_s_f32[row * CG_FA2_BN + lane] = dot;
        }
#endif
        __syncthreads();

        for (uint32_t r_loc = 0u; r_loc < 4u; ++r_loc) {
            uint32_t row = warp * 4u + r_loc;
            if (row >= q_rows) continue;
            uint32_t q_slot = start_pos + q_tile_b_base + row;
            uint32_t t = k0 + lane;
            bool valid_col = false;
            if (lane < k_len && t <= q_slot) {
                if (!RERANK_MODE) {
                    valid_col = (sliding_window == 0u || q_slot < sliding_window || t >= q_slot + 1u - sliding_window);
                } else {
                    uint32_t my_ds = s_doc_starts[row];
                    bool in_doc = (t < prefix_len) || (t >= my_ds);
                    if (in_doc && sliding_window > 0u) {
                        uint32_t log_q = prefix_len + (q_slot - my_ds);
                        uint32_t log_k = (t < prefix_len) ? t : (prefix_len + (t - my_ds));
                        in_doc = (log_q < log_k + sliding_window);
                    }
                    valid_col = in_doc;
                }
            }
            float score = -1e38f;
            if (valid_col) {
                score = s_s_f32[row * CG_FA2_BN + lane] * s_ks[lane] * scale;
                if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
            }
            float tile_max = cg_warp_all_max(score);
            bool any_col = (__ballot_sync(0xFFFFFFFFu, valid_col) != 0u);
            if (!any_col) {
                s_s_f32[row * CG_FA2_BN + lane] = 0.0f;
                continue;
            }
            float m_new = (l_reg[r_loc] > 0.0f) ? fmaxf(m_reg[r_loc], tile_max) : tile_max;
            float alpha = (l_reg[r_loc] > 0.0f) ? __expf(m_reg[r_loc] - m_new) : 0.0f;
            float p = valid_col ? __expf(score - m_new) : 0.0f;
            float p_sum = cg_warp_all_sum(p);
            s_s_f32[row * CG_FA2_BN + lane] = p * s_vs[lane];
            for (uint32_t e = 0u; e < n_el; ++e) o_reg[r_loc][e] *= alpha;
            l_reg[r_loc] = l_reg[r_loc] * alpha + p_sum;
            m_reg[r_loc] = m_new;
        }
        __syncthreads();

        uint32_t v_elems = k_len * head_dim;
        for (uint32_t i = tid; i < v_elems; i += blockDim.x) {
            uint32_t n = i / head_dim;
            uint32_t d = i % head_dim;
            uint32_t t = k0 + n;
            uint32_t local_slot = is_ring ? (t % kv_cap) : t;
            size_t elem_off = (kv_slot_base + (size_t)local_slot) * kv_dim + k_off;
            s_kv_f16[n * CG_FA2_STRIDE + d] = __float2half(cg_fa2_load_kv_elem(V_cache, elem_off, d, kv_dtype));
        }
        __syncthreads();

        for (uint32_t r_loc = 0u; r_loc < 4u; ++r_loc) {
            uint32_t row = warp * 4u + r_loc;
            if (row >= q_rows) continue;
            for (uint32_t col = 0u; col < k_len; ++col) {
                float pv = s_s_f32[row * CG_FA2_BN + col];
                if (pv == 0.0f) continue;
                const __half* vp = &s_kv_f16[col * CG_FA2_STRIDE];
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[r_loc][e] = fmaf(pv, __half2float(vp[d]), o_reg[r_loc][e]);
                }
            }
        }
        __syncthreads();
    }

    float sink = 0.0f;
    bool sink_pos_inf = false;
    if (HAS_SINKS) {
        sink = __ldg(&attn_sinks[head]);
        if (isnan(sink)) {
            sink = -1e38f;
        } else if (isinf(sink) && sink > 0.0f) {
            sink_pos_inf = true;
        }
    }
    for (uint32_t r_loc = 0u; r_loc < 4u; ++r_loc) {
        uint32_t row = warp * 4u + r_loc;
        if (row >= q_rows) continue;
        bool any_valid = (l_reg[r_loc] > 0.0f);
        float mg = any_valid ? m_reg[r_loc] : -1e38f;
        if (HAS_SINKS && !isnan(sink) && !isinf(sink)) {
            mg = any_valid ? fmaxf(mg, sink) : sink;
        }
        float w = any_valid ? __expf(m_reg[r_loc] - mg) : 0.0f;
        float lg = l_reg[r_loc] * w;
        if (HAS_SINKS && any_valid && !sink_pos_inf && isfinite(sink)) {
            lg += expf(sink - mg);
        }
        float inv_lg = (HAS_SINKS && sink_pos_inf)
            ? 0.0f
            : ((lg > 0.0f && isfinite(lg)) ? (1.0f / lg) : 0.0f);
        float scale_out = w * inv_lg;
        float* out_vec = Out + (size_t)(q_tile_b_base + row) * q_dim + (size_t)head * head_dim;
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) out_vec[d] = o_reg[r_loc][e] * scale_out;
        }
    }
}

__global__ void ck_gqa_prefill_attn_tiled_fa2(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t batch_size,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    __shared__ __half s_q_f16[CG_FA2_BM * CG_FA2_STRIDE];
    __shared__ __half s_kv_f16[CG_FA2_BN * CG_FA2_STRIDE];
    __shared__ float s_s_f32[CG_FA2_BM * CG_FA2_BN];
    __shared__ float s_ks[CG_FA2_BN];
    __shared__ float s_vs[CG_FA2_BN];
    uint32_t b_base = blockIdx.y * CG_FA2_BM;
    if (attn_sinks != NULL) {
        cg_gqa_prefill_attn_tiled_fa2_impl<true, false>(
            Q, K_cache, V_cache, K_scale, V_scale, NULL, attn_sinks, Out,
            q_heads, kv_heads, head_dim, start_pos, batch_size, 0u, sliding_window,
            q_stride, scale, softcap, kv_cap, kv_dtype, kv_slot, b_base,
            s_q_f16, s_kv_f16, s_s_f32, s_ks, s_vs, NULL);
    } else {
        cg_gqa_prefill_attn_tiled_fa2_impl<false, false>(
            Q, K_cache, V_cache, K_scale, V_scale, NULL, NULL, Out,
            q_heads, kv_heads, head_dim, start_pos, batch_size, 0u, sliding_window,
            q_stride, scale, softcap, kv_cap, kv_dtype, kv_slot, b_base,
            s_q_f16, s_kv_f16, s_s_f32, s_ks, s_vs, NULL);
    }
}

#endif /* PRISM_HAL_CUDA_FA2_ATTN_CUH */
