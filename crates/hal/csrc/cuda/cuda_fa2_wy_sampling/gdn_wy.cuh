#pragma once
#ifndef PRISM_HAL_CUDA_GDN_WY_CUH
#define PRISM_HAL_CUDA_GDN_WY_CUH

#define CG_GDN_CHUNK 32u
#define CG_GDN_WY_MAX_KD 256u
/* 8256 floats (33,024 B): padded FP32 Q+K (stride kd+1) for kd<=128, padded FP16 Q+K (stride kd+2) for 128<kd<=256. */
#define CG_GDN_WY_QK_FLOATS (2u * CG_GDN_CHUNK * 129u)

typedef struct CgGdnWySmem {
    float qk_buf[CG_GDN_WY_QK_FLOATS];
    float m0[CG_GDN_CHUNK * 33u];                  /* s_L -> s_QK */
    float m1[CG_GDN_CHUNK * 33u];                  /* s_T = (I + L)^(-1) */
    float g[CG_GDN_CHUNK];
    float G[CG_GDN_CHUNK];
    float beta[CG_GDN_CHUNK];
} CgGdnWySmem;

__device__ __forceinline__ float cg_wy_safe_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __expf(x);
    return log1pf(__expf(x));
}

__device__ __forceinline__ void cg_wy_write_qk(
    CgGdnWySmem* sm, uint32_t is_k, uint32_t tok, uint32_t k, uint32_t kd, float val
) {
    if (kd <= 128u) {
        uint32_t stride = kd + 1u;
        sm->qk_buf[(is_k * CG_GDN_CHUNK + tok) * stride + k] = val;
    } else {
        uint32_t stride = kd + 2u;
        __half* hbuf = reinterpret_cast<__half*>(sm->qk_buf);
        hbuf[(is_k * CG_GDN_CHUNK + tok) * stride + k] = __float2half(val);
    }
}

__device__ __forceinline__ float cg_wy_read_qk(
    const CgGdnWySmem* sm, uint32_t is_k, uint32_t tok, uint32_t k, uint32_t kd
) {
    if (kd <= 128u) {
        uint32_t stride = kd + 1u;
        return sm->qk_buf[(is_k * CG_GDN_CHUNK + tok) * stride + k];
    }
    uint32_t stride = kd + 2u;
    const __half* hbuf = reinterpret_cast<const __half*>(sm->qk_buf);
    return __half2float(hbuf[(is_k * CG_GDN_CHUNK + tok) * stride + k]);
}

/* Unified 1-warp or multi-warp (e.g. 4-warp = 128-thread) C=32 WY Chunkwise GDN prefill core.
 * Each warp handles 32 v-columns starting at v_base + warp * 32; all warps share Q/K/L/T/QK in SMEM
 * (~40.9 KB total) and execute Q/K norm, KK^T, QK^T, K@S, Q@S, U=T@RHS (in-place in registers),
 * O=exp(G)*Q@S+QK@U, and S_h update in parallel. */
__device__ __forceinline__ void cg_gdn_prefill_chunk_wy_core(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    uint32_t rst,
    uint32_t h,
    uint32_t v_base,
    uint32_t num_k_heads,
    uint32_t k_head_dim,
    uint32_t num_v_heads,
    uint32_t v_head_dim,
    uint32_t batch_size,
    uint32_t qkv_stride,
    uint32_t ab_stride,
    uint32_t tiled_kh,
    CgGdnWySmem* sm
) {
    if (h >= num_v_heads || k_head_dim == 0u || k_head_dim > CG_GDN_WY_MAX_KD) return;

    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = v_base + warp * 32u + lane;
    bool valid_v = (v < v_head_dim);

    uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
    size_t key_dim = (size_t)num_k_heads * k_head_dim;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : conv_dim;
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;
    float a_log_exp = -__expf(a_log[h]);
    float dt_b = dt_bias[h];
    float inv_sqrt_kd = rsqrtf((float)k_head_dim);
    float* S_h = ssm_state + (size_t)h * k_head_dim * v_head_dim;

    for (uint32_t c0 = 0u; c0 < batch_size; c0 += CG_GDN_CHUNK) {
        uint32_t C = batch_size - c0;
        if (C > CG_GDN_CHUNK) C = CG_GDN_CHUNK;
        bool is_reset_chunk = (c0 == 0u && rst != 0u);

        /* Step 1: Load & L2-normalize Q, K across all warps; warp 0 computes g, beta, and prefix sum G. */
        for (uint32_t i = warp; i < C; i += warps_per_blk) {
            const float* qkv_b = qkv + (size_t)(c0 + i) * qkv_row;
            const float* q_src = qkv_b + (size_t)kh * k_head_dim;
            const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                float qv = q_src[k], kv = k_src[k];
                sq += qv * qv;
                sk += kv * kv;
            }
            float q_sc = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * inv_sqrt_kd;
            float k_sc = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                cg_wy_write_qk(sm, 0u, i, k, k_head_dim, q_src[k] * q_sc);
                cg_wy_write_qk(sm, 1u, i, k, k_head_dim, k_src[k] * k_sc);
            }
        }
        if (warp == 0u) {
            if (lane < C) {
                size_t ab_idx = (size_t)(c0 + lane) * ab_row + h;
                sm->g[lane] = a_log_exp * cg_wy_safe_softplus(a_buf[ab_idx] + dt_b);
                sm->beta[lane] = 1.0f / (1.0f + __expf(-fminf(fmaxf(b_buf[ab_idx], -40.0f), 40.0f)));
            }
            __syncwarp();
            if (lane == 0u) {
                float acc_g = 0.0f;
                for (uint32_t i = 0u; i < C; ++i) {
                    acc_g += sm->g[i];
                    sm->G[i] = acc_g;
                }
            }
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();

        /* Step 2: Parallel K@K^T -> L in m0, identity init in m1. */
        for (uint32_t i = warp; i < C; i += warps_per_blk) {
            float val = (lane == i) ? 1.0f : 0.0f;
            if (lane < i) {
                float dot = 0.0f;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    dot = fmaf(cg_wy_read_qk(sm, 1u, i, k, k_head_dim),
                               cg_wy_read_qk(sm, 1u, lane, k, k_head_dim), dot);
                }
                val = sm->beta[i] * __expf(sm->G[i] - sm->G[lane]) * dot;
            }
            sm->m0[i * 33u + lane] = val;
            sm->m1[i * 33u + lane] = (lane == i) ? 1.0f : 0.0f;
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();

        /* Step 3: Lower-triangular inversion T = (I + L)^(-1) in m1. */
        if (warp == 0u) {
            for (uint32_t i = 1u; i < C; ++i) {
                if (lane < i) {
                    float acc = 0.0f;
                    for (uint32_t m_idx = lane; m_idx < i; ++m_idx) {
                        acc = fmaf(sm->m0[i * 33u + m_idx], sm->m1[m_idx * 33u + lane], acc);
                    }
                    sm->m1[i * 33u + lane] = -acc;
                }
                __syncwarp();
            }
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();

        /* Step 4: K@S and Q@S in parallel across all warps (128 v-cols when 4 warps). */
        float ks_acc[CG_GDN_CHUNK], qs_acc[CG_GDN_CHUNK];
        for (uint32_t i = 0u; i < C; ++i) {
            ks_acc[i] = 0.0f;
            qs_acc[i] = 0.0f;
        }
        if (!is_reset_chunk) {
            for (uint32_t k = 0u; k < k_head_dim; ++k) {
                float s_kv = valid_v ? S_h[(size_t)k * v_head_dim + v] : 0.0f;
                for (uint32_t i = 0u; i < C; ++i) {
                    ks_acc[i] = fmaf(cg_wy_read_qk(sm, 1u, i, k, k_head_dim), s_kv, ks_acc[i]);
                    qs_acc[i] = fmaf(cg_wy_read_qk(sm, 0u, i, k, k_head_dim), s_kv, qs_acc[i]);
                }
            }
        }

        /* Step 5: Compute RHS and U = T @ RHS in-place in registers (reverse order exploits lower-triangular T). */
        for (uint32_t i = 0u; i < C; ++i) {
            const float* v_src = qkv + (size_t)(c0 + i) * qkv_row + 2u * key_dim + (size_t)h * v_head_dim;
            float viv = valid_v ? v_src[v] : 0.0f;
            ks_acc[i] = sm->beta[i] * (viv - __expf(sm->G[i]) * ks_acc[i]);
        }
        for (uint32_t rev = 0u; rev < C; ++rev) {
            uint32_t i = C - 1u - rev;
            float u_iv = 0.0f;
            for (uint32_t j = 0u; j <= i; ++j) {
                u_iv = fmaf(sm->m1[i * 33u + j], ks_acc[j], u_iv);
            }
            ks_acc[i] = u_iv;
        }

        /* Step 6: Parallel causal Q@K^T * exp(G_i - G_j) into m0 (free after Step 3 barrier). */
        for (uint32_t i = warp; i < C; i += warps_per_blk) {
            float qk = 0.0f;
            if (lane <= i) {
                float dot = 0.0f;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    dot = fmaf(cg_wy_read_qk(sm, 0u, i, k, k_head_dim),
                               cg_wy_read_qk(sm, 1u, lane, k, k_head_dim), dot);
                }
                qk = dot * __expf(sm->G[i] - sm->G[lane]);
            }
            sm->m0[i * 33u + lane] = qk;
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();

        /* Step 7: Output O = exp(G) * Q@S + QK @ U across all warps. */
        for (uint32_t i = 0u; i < C; ++i) {
            float out_iv = __expf(sm->G[i]) * qs_acc[i];
            for (uint32_t j = 0u; j <= i; ++j) {
                out_iv = fmaf(sm->m0[i * 33u + j], ks_acc[j], out_iv);
            }
            if (valid_v) {
                out_buf[(size_t)(c0 + i) * value_dim + (size_t)h * v_head_dim + v] = out_iv;
            }
        }

        /* Step 8: Scale U by exp(g_end - G[j]) and update S_h across all warps. */
        float g_end = sm->G[C - 1u];
        float end_decay = __expf(g_end);
        for (uint32_t j = 0u; j < C; ++j) {
            ks_acc[j] *= __expf(g_end - sm->G[j]);
        }
        for (uint32_t k = 0u; k < k_head_dim; ++k) {
            float s_new = (!is_reset_chunk && valid_v) ? (end_decay * S_h[(size_t)k * v_head_dim + v]) : 0.0f;
            for (uint32_t j = 0u; j < C; ++j) {
                s_new = fmaf(cg_wy_read_qk(sm, 1u, j, k, k_head_dim), ks_acc[j], s_new);
            }
            if (valid_v) S_h[(size_t)k * v_head_dim + v] = s_new;
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();
    }
}

__device__ __forceinline__ void cg_gdn_prefill_chunk_wy_device(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    uint32_t rst,
    uint32_t num_k_heads,
    uint32_t k_head_dim,
    uint32_t num_v_heads,
    uint32_t v_head_dim,
    uint32_t batch_size,
    uint32_t qkv_stride,
    uint32_t ab_stride,
    uint32_t tiled_kh,
    CgGdnWySmem* sm
) {
    uint32_t v_tiles = (v_head_dim + 31u) >> 5;
    uint32_t h = blockIdx.x / v_tiles;
    uint32_t tile = blockIdx.x % v_tiles;
    cg_gdn_prefill_chunk_wy_core(
        qkv, a_buf, b_buf, a_log, dt_bias, ssm_state, out_buf, rst,
        h, tile * 32u,
        num_k_heads, k_head_dim, num_v_heads, v_head_dim, batch_size,
        qkv_stride, ab_stride, tiled_kh, sm);
}

__global__ void ck_gdn_prefill_chunk_wy(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ step_params,
    uint32_t num_k_heads,
    uint32_t k_head_dim,
    uint32_t num_v_heads,
    uint32_t v_head_dim,
    uint32_t batch_size,
    uint32_t qkv_stride,
    uint32_t ab_stride,
    uint32_t reset_state,
    uint32_t tiled_kh
) {
    __shared__ CgGdnWySmem wy_sm;
    uint32_t rst = step_params ? step_params[3] : reset_state;
    cg_gdn_prefill_chunk_wy_device(
        qkv, a_buf, b_buf, a_log, dt_bias, ssm_state, out_buf, rst,
        num_k_heads, k_head_dim, num_v_heads, v_head_dim, batch_size,
        qkv_stride, ab_stride, tiled_kh, &wy_sm);
}

#endif /* PRISM_HAL_CUDA_GDN_WY_CUH */
