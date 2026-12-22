#pragma once
#ifndef PRISM_HAL_CUDA_VARLEN_GDN_CUH
#define PRISM_HAL_CUDA_VARLEN_GDN_CUH

/*
 * Phase 2 Varlen GDN Kernels & Layer Encoder (sequential per-sequence recurrence).
 */

/* Varlen GDN Conv1D + SiLU: 1 Y-block per sequence iterating sequential tokens in-order. */
__global__ void ck_gdn_conv1d_silu_varlen(
    float* __restrict__ qkv,
    const float* __restrict__ weight,
    float* __restrict__ conv_state,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_tok_cnt,
    uint32_t conv_dim,
    uint32_t conv_kernel,
    uint32_t num_seqs,
    uint32_t row_stride
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y;
    if (c >= conv_dim || s >= num_seqs) return;
    size_t stride = (row_stride > 0u) ? (size_t)row_stride : (size_t)conv_dim;
    const float* w = weight + (size_t)c * conv_kernel;
    uint32_t t0 = seq_tok_off[s];
    uint32_t cnt = seq_tok_cnt[s];
    if (conv_kernel <= 1u) {
        float w0 = (conv_kernel == 1u) ? w[0] : 1.0f;
        for (uint32_t i = 0u; i < cnt; ++i) {
            size_t idx = (size_t)(t0 + i) * stride + c;
            qkv[idx] = cg_safe_silu(qkv[idx] * w0);
        }
        return;
    }
    if (conv_kernel > 9u || cnt == 0u) return;
    uint32_t sl = conv_kernel - 1u;
    uint32_t slot = seq_ids[s];
    float* st = conv_state + ((size_t)slot * (size_t)conv_dim + (size_t)c) * (size_t)sl;
    float s_reg[8];
    for (uint32_t k = 0u; k < sl; ++k) s_reg[k] = st[k];
    for (uint32_t i = 0u; i < cnt; ++i) {
        uint32_t t = t0 + i;
        if (positions[t] == 0u) {
            for (uint32_t k = 0u; k < sl; ++k) s_reg[k] = 0.0f;
        }
        size_t idx = (size_t)t * stride + c;
        float x_new = qkv[idx];
        float sum = x_new * w[sl];
        for (uint32_t k = 0u; k < sl; ++k) sum += s_reg[k] * w[k];
        for (uint32_t k = 0u; k + 1u < sl; ++k) s_reg[k] = s_reg[k + 1u];
        s_reg[sl - 1u] = x_new;
        qkv[idx] = cg_safe_silu(sum);
    }
    for (uint32_t k = 0u; k < sl; ++k) st[k] = s_reg[k];
}

/* Pure-decode (max_seq_toks == 1) Varlen GDN Conv1D + SiLU: hoisted sequence metadata,
 * float4 vectorized weight load for conv_kernel == 4, unrolled register state shift. */
__global__ __launch_bounds__(256, 4) void ck_gdn_conv1d_silu_varlen_decode(
    float* __restrict__ qkv,
    const float* __restrict__ weight,
    float* __restrict__ conv_state,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_tok_cnt,
    uint32_t conv_dim,
    uint32_t conv_kernel,
    uint32_t num_seqs,
    uint32_t row_stride
) {
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || conv_kernel < 2u || conv_kernel > 9u) return;
    __shared__ uint32_t s_t;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_reset;
    if (threadIdx.x == 0u) {
        uint32_t t0 = __ldg(&seq_tok_off[s]);
        uint32_t cnt = __ldg(&seq_tok_cnt[s]);
        s_t = t0;
        s_cnt = cnt;
        s_slot = __ldg(&seq_ids[s]);
        s_reset = (cnt > 0u && __ldg(&positions[t0]) == 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_cnt == 0u) return;

    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    size_t stride = (row_stride > 0u) ? (size_t)row_stride : (size_t)conv_dim;
    size_t idx = (size_t)s_t * stride + c;
    float x_new = qkv[idx];
    uint32_t sl = conv_kernel - 1u;
    float* st = conv_state + ((size_t)s_slot * (size_t)conv_dim + (size_t)c) * (size_t)sl;

    if (conv_kernel == 4u) {
        float4 w4 = *reinterpret_cast<const float4*>(weight + (size_t)c * 4u);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (s_reset == 0u) {
            s0 = st[0];
            s1 = st[1];
            s2 = st[2];
        }
        float sum = fmaf(x_new, w4.w, fmaf(s2, w4.z, fmaf(s1, w4.y, s0 * w4.x)));
        st[0] = s1;
        st[1] = s2;
        st[2] = x_new;
        qkv[idx] = cg_safe_silu(sum);
        return;
    }

    const float* w = weight + (size_t)c * conv_kernel;
    float sum = x_new * __ldg(&w[sl]);
    if (s_reset != 0u) {
        for (uint32_t k = 0u; k + 1u < sl; ++k) st[k] = 0.0f;
        st[sl - 1u] = x_new;
    } else {
        float s_reg[8];
        for (uint32_t k = 0u; k < sl; ++k) {
            float sv = st[k];
            s_reg[k] = sv;
            sum = fmaf(sv, __ldg(&w[k]), sum);
        }
        for (uint32_t k = 0u; k + 1u < sl; ++k) st[k] = s_reg[k + 1u];
        st[sl - 1u] = x_new;
    }
    qkv[idx] = cg_safe_silu(sum);
}

/*
 * High-Occupancy Pure-Decode Varlen GDN Recurrence (max_seq_toks == 1, kd <= 256, vd % 4 == 0):
 * Removes the 33 KiB s_w shared-memory buffer completely (only 4 KiB SMEM total!), uses 4 warps
 * (128 threads/CTA) K-splitting with 100% coalesced 128-bit float4 loads/stores on S_h and out_buf.
 * Grid = (num_v_heads * ceil((v_head_dim/4) / 32), num_seqs), Block = 128. 100% CUDA Graph safe.
 */
__global__ __launch_bounds__(128, 8) void ck_gdn_recurrence_varlen_decode_f4(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_tok_cnt,
    uint32_t num_k_heads, uint32_t k_head_dim, uint32_t num_v_heads, uint32_t v_head_dim,
    uint32_t num_seqs, uint32_t qkv_stride, uint32_t ab_stride, uint32_t tiled_kh
) {
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || k_head_dim == 0u || k_head_dim > 256u || (v_head_dim & 3u) != 0u) return;
    uint32_t vd4 = v_head_dim >> 2;
    uint32_t v4_tiles = (vd4 + 31u) >> 5;
    uint32_t h = blockIdx.x / v4_tiles;
    uint32_t vt = blockIdx.x % v4_tiles;
    if (h >= num_v_heads) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v4 = vt * 32u + lane;
    bool valid_v4 = (v4 < vd4);

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float4 s_red[4][32];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ uint32_t s_t;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_is_reset;

    size_t key_dim = (size_t)num_k_heads * k_head_dim;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : conv_dim;
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;

    if (warp == 0u) {
        uint32_t t = __ldg(&seq_tok_off[s]);
        uint32_t cnt = __ldg(&seq_tok_cnt[s]);
        if (lane == 0u) {
            s_t = t;
            s_cnt = cnt;
            s_slot = __ldg(&seq_ids[s]);
        }
        if (cnt > 0u) {
            uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
            uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
            const float* qkv_b = qkv + (size_t)t * qkv_row;
            const float* q_src = qkv_b + (size_t)kh * k_head_dim;
            const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                float qv = __ldg(&q_src[k]);
                float kv = __ldg(&k_src[k]);
                s_q[k] = qv;
                s_k[k] = kv;
                sq = fmaf(qv, qv, sq);
                sk = fmaf(kv, kv, sk);
            }
            float q_sc = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * rsqrtf((float)k_head_dim);
            float k_sc = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                s_q[k] *= q_sc;
                s_k[k] *= k_sc;
            }
            if (lane == 0u) {
                size_t ab_idx = (size_t)t * ab_row + h;
                float a_log_exp = -__expf(__ldg(&a_log[h]));
                s_decay = __expf(a_log_exp * cg_safe_softplus(__ldg(&a_buf[ab_idx]) + __ldg(&dt_bias[h])));
                s_beta = cg_safe_sigmoid(__ldg(&b_buf[ab_idx]));
                s_is_reset = (__ldg(&positions[t]) == 0u) ? 1u : 0u;
            }
        }
    }
    __syncthreads();
    if (s_cnt == 0u) return;

    uint32_t t = s_t;
    uint32_t slot = s_slot;
    float decay = s_decay;
    float beta = s_beta;
    uint32_t is_reset = s_is_reset;

    float4* S_h4 = reinterpret_cast<float4*>(
        ssm_state + ((size_t)slot * (size_t)num_v_heads + (size_t)h) * (size_t)k_head_dim * (size_t)v_head_dim);
    const float* v_src = qkv + (size_t)t * qkv_row + 2u * key_dim + (size_t)h * v_head_dim;
    float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid_v4) {
        uint32_t v0 = v4 << 2;
        if ((((uintptr_t)v_src) & 15u) == 0u) {
            vv = __ldg(reinterpret_cast<const float4*>(v_src + v0));
        } else {
            vv = make_float4(__ldg(&v_src[v0]), __ldg(&v_src[v0 + 1u]),
                             __ldg(&v_src[v0 + 2u]), __ldg(&v_src[v0 + 3u]));
        }
    }

    if (is_reset != 0u) {
        float4 out_p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid_v4) {
            float4 dv = make_float4(vv.x * beta, vv.y * beta, vv.z * beta, vv.w * beta);
            for (uint32_t k = warp; k < k_head_dim; k += 4u) {
                float kk = s_k[k];
                float qq = s_q[k];
                float4 sn = make_float4(kk * dv.x, kk * dv.y, kk * dv.z, kk * dv.w);
                S_h4[(size_t)k * vd4 + v4] = sn;
                out_p.x = fmaf(sn.x, qq, out_p.x);
                out_p.y = fmaf(sn.y, qq, out_p.y);
                out_p.z = fmaf(sn.z, qq, out_p.z);
                out_p.w = fmaf(sn.w, qq, out_p.w);
            }
            s_red[warp][lane] = out_p;
        }
        __syncthreads();
        if (warp == 0u && valid_v4) {
            float4 o0 = s_red[0][lane], o1 = s_red[1][lane], o2 = s_red[2][lane], o3 = s_red[3][lane];
            float4* out4 = reinterpret_cast<float4*>(out_buf + (size_t)t * value_dim + (size_t)h * v_head_dim);
            out4[v4] = make_float4(o0.x + o1.x + o2.x + o3.x, o0.y + o1.y + o2.y + o3.y,
                                   o0.z + o1.z + o2.z + o3.z, o0.w + o1.w + o2.w + o3.w);
        }
        return;
    }

    /* Pass 1: 4-warp coalesced float4 read of S_h to compute kv_mem[4] = sum_k k[k] * S_h[k, v..v+3] */
    if (valid_v4) {
        float4 kv_p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t k = warp; k < k_head_dim; k += 4u) {
            float4 sv = S_h4[(size_t)k * vd4 + v4];
            float kk = s_k[k];
            kv_p.x = fmaf(sv.x, kk, kv_p.x);
            kv_p.y = fmaf(sv.y, kk, kv_p.y);
            kv_p.z = fmaf(sv.z, kk, kv_p.z);
            kv_p.w = fmaf(sv.w, kk, kv_p.w);
        }
        s_red[warp][lane] = kv_p;
    }
    __syncthreads();

    /* Pass 2: update S_h in-place (L1/L2 hit) with coalesced float4 stores and accumulate out[4] */
    float4 out_p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid_v4) {
        float4 r0 = s_red[0][lane], r1 = s_red[1][lane], r2 = s_red[2][lane], r3 = s_red[3][lane];
        float4 kvm = make_float4(r0.x + r1.x + r2.x + r3.x, r0.y + r1.y + r2.y + r3.y,
                                 r0.z + r1.z + r2.z + r3.z, r0.w + r1.w + r2.w + r3.w);
        float4 dv = make_float4((vv.x - kvm.x * decay) * beta,
                                (vv.y - kvm.y * decay) * beta,
                                (vv.z - kvm.z * decay) * beta,
                                (vv.w - kvm.w * decay) * beta);
        for (uint32_t k = warp; k < k_head_dim; k += 4u) {
            size_t idx = (size_t)k * vd4 + v4;
            float4 sv = S_h4[idx];
            float kk = s_k[k];
            float qq = s_q[k];
            float4 sn = make_float4(fmaf(sv.x, decay, kk * dv.x),
                                    fmaf(sv.y, decay, kk * dv.y),
                                    fmaf(sv.z, decay, kk * dv.z),
                                    fmaf(sv.w, decay, kk * dv.w));
            S_h4[idx] = sn;
            out_p.x = fmaf(sn.x, qq, out_p.x);
            out_p.y = fmaf(sn.y, qq, out_p.y);
            out_p.z = fmaf(sn.z, qq, out_p.z);
            out_p.w = fmaf(sn.w, qq, out_p.w);
        }
    }
    __syncthreads();
    if (valid_v4) s_red[warp][lane] = out_p;
    __syncthreads();
    if (warp == 0u && valid_v4) {
        float4 o0 = s_red[0][lane], o1 = s_red[1][lane], o2 = s_red[2][lane], o3 = s_red[3][lane];
        float4* out4 = reinterpret_cast<float4*>(out_buf + (size_t)t * value_dim + (size_t)h * v_head_dim);
        out4[v4] = make_float4(o0.x + o1.x + o2.x + o3.x, o0.y + o1.y + o2.y + o3.y,
                               o0.z + o1.z + o2.z + o3.z, o0.w + o1.w + o2.w + o3.w);
    }
}

/* Varlen GDN Recurrence (k_head_dim <= 256): iterates sequence tokens sequentially per Y-block. */
__global__ void ck_gdn_recurrence_varlen(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_tok_cnt,
    uint32_t num_k_heads, uint32_t k_head_dim, uint32_t num_v_heads, uint32_t v_head_dim,
    uint32_t num_seqs, uint32_t qkv_stride, uint32_t ab_stride, uint32_t tiled_kh
) {
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || k_head_dim == 0u || k_head_dim > 256u) return;
    uint32_t warps_per_blk = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t v_tiles = (v_head_dim + 31u) >> 5;
    uint32_t tile_groups = (v_tiles + warps_per_blk - 1u) / warps_per_blk;
    uint32_t h = blockIdx.x / tile_groups;
    uint32_t tile = (blockIdx.x % tile_groups) * warps_per_blk + warp;
    if (h >= num_v_heads) return;

    uint32_t slot = seq_ids[s], t0 = seq_tok_off[s], cnt = seq_tok_cnt[s];
    uint32_t v = tile * 32u + lane;
    bool valid_v = (v < v_head_dim);
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + k_head_dim;
    float* s_w = s_k + k_head_dim + (size_t)warp * (size_t)k_head_dim * 32u;

    uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
    size_t key_dim = (size_t)num_k_heads * k_head_dim;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : conv_dim;
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;
    float* S_h = ssm_state + ((size_t)slot * (size_t)num_v_heads + (size_t)h) * (size_t)k_head_dim * (size_t)v_head_dim;
    float a_log_exp = -__expf(a_log[h]);

    for (uint32_t i = 0u; i < cnt; ++i) {
        uint32_t t = t0 + i;
        const float* qkv_b = qkv + (size_t)t * qkv_row;
        if (warp == 0u) {
            const float* q_src = qkv_b + (size_t)kh * k_head_dim;
            const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                float qv = q_src[k], kv = k_src[k];
                s_q[k] = qv; s_k[k] = kv;
                sq += qv * qv; sk += kv * kv;
            }
            float q_sc = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * rsqrtf((float)k_head_dim);
            float k_sc = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
            for (uint32_t k = lane; k < k_head_dim; k += 32u) { s_q[k] *= q_sc; s_k[k] *= k_sc; }
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();
        if (valid_v) {
            const float* v_src = qkv_b + 2u * key_dim + (size_t)h * v_head_dim;
            size_t ab_idx = (size_t)t * ab_row + h;
            float decay = __expf(a_log_exp * cg_safe_softplus(a_buf[ab_idx] + dt_bias[h]));
            float beta = cg_safe_sigmoid(b_buf[ab_idx]);
            float out_v = 0.0f;
            if (positions[t] == 0u) {
                float delta_v = v_src[v] * beta;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_k[k] * delta_v;
                    S_h[(size_t)k * v_head_dim + v] = s_new;
                    out_v += s_new * s_q[k];
                }
            } else {
                float kv_mem = 0.0f;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float sv = S_h[(size_t)k * v_head_dim + v];
                    s_w[k * 32u + lane] = sv;
                    kv_mem += sv * s_k[k];
                }
                float delta_v = (v_src[v] - kv_mem * decay) * beta;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_w[k * 32u + lane] * decay + s_k[k] * delta_v;
                    S_h[(size_t)k * v_head_dim + v] = s_new;
                    out_v += s_new * s_q[k];
                }
            }
            out_buf[(size_t)t * value_dim + (size_t)h * v_head_dim + v] = out_v;
        }
        if (i + 1u < cnt) {
            if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();
        }
    }
}

/* Fallback Varlen GDN Recurrence for 256 < k_head_dim <= 512. */
__global__ void ck_gdn_recurrence_varlen_large(
    const float* __restrict__ qkv, const float* __restrict__ a_buf, const float* __restrict__ b_buf,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, float* __restrict__ out_buf,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off, const uint32_t* __restrict__ seq_tok_cnt,
    uint32_t num_k_heads, uint32_t k_head_dim, uint32_t num_v_heads, uint32_t v_head_dim,
    uint32_t num_seqs, uint32_t qkv_stride, uint32_t ab_stride, uint32_t tiled_kh
) {
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || k_head_dim == 0u || k_head_dim > 512u) return;
    uint32_t v_tiles = (v_head_dim + 31u) >> 5, h = blockIdx.x / v_tiles, tile = blockIdx.x % v_tiles, lane = threadIdx.x;
    if (h >= num_v_heads) return;
    uint32_t slot = seq_ids[s], t0 = seq_tok_off[s], cnt = seq_tok_cnt[s];
    uint32_t v = tile * 32u + lane;
    bool valid_v = (v < v_head_dim);
    __shared__ float s_q[512];
    __shared__ float s_k[512];
    uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
    size_t key_dim = (size_t)num_k_heads * k_head_dim, value_dim = (size_t)num_v_heads * v_head_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : (2u * key_dim + value_dim);
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;
    float* S_h = ssm_state + ((size_t)slot * (size_t)num_v_heads + (size_t)h) * (size_t)k_head_dim * (size_t)v_head_dim;
    float a_log_exp = -__expf(a_log[h]);

    for (uint32_t i = 0u; i < cnt; ++i) {
        uint32_t t = t0 + i;
        const float* qkv_b = qkv + (size_t)t * qkv_row;
        const float* q_src = qkv_b + (size_t)kh * k_head_dim;
        const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
        float sq = 0.0f, sk = 0.0f;
        for (uint32_t k = lane; k < k_head_dim; k += 32u) {
            float qv = q_src[k], kv = k_src[k];
            s_q[k] = qv; s_k[k] = kv; sq += qv * qv; sk += kv * kv;
        }
        float q_sc = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * rsqrtf((float)k_head_dim);
        float k_sc = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
        for (uint32_t k = lane; k < k_head_dim; k += 32u) { s_q[k] *= q_sc; s_k[k] *= k_sc; }
        __syncwarp();
        if (valid_v) {
            const float* v_src = qkv_b + 2u * key_dim + (size_t)h * v_head_dim;
            size_t ab_idx = (size_t)t * ab_row + h;
            float decay = __expf(a_log_exp * cg_safe_softplus(a_buf[ab_idx] + dt_bias[h]));
            float beta = cg_safe_sigmoid(b_buf[ab_idx]);
            uint32_t rst = (positions[t] == 0u) ? 1u : 0u;
            float kv_mem = 0.0f;
            if (!rst) {
                for (uint32_t k = 0u; k < k_head_dim; ++k) kv_mem += S_h[(size_t)k * v_head_dim + v] * s_k[k];
                kv_mem *= decay;
            }
            float delta_v = (v_src[v] - kv_mem) * beta, out_v = 0.0f;
            for (uint32_t k = 0u; k < k_head_dim; ++k) {
                size_t idx = (size_t)k * v_head_dim + v;
                float s_new = (rst ? 0.0f : (S_h[idx] * decay)) + s_k[k] * delta_v;
                S_h[idx] = s_new;
                out_v += s_new * s_q[k];
            }
            out_buf[(size_t)t * value_dim + (size_t)h * v_head_dim + v] = out_v;
        }
        __syncwarp();
    }
}



/* Varlen Chunkwise Parallel GDN Prefill (4 warps / 128 threads per block, C=32 WY for cnt>=8,
 * seamless in-kernel serial fallback for co-batched short decode sequences cnt<8 or mid-seq reset).
 * Grid=(num_v_heads * ceil(v_head_dim / 128), num_seqs), Block=128. */
__global__ void ck_gdn_chunk_prefill_varlen(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_tok_cnt,
    uint32_t num_k_heads, uint32_t k_head_dim, uint32_t num_v_heads, uint32_t v_head_dim,
    uint32_t num_seqs, uint32_t qkv_stride, uint32_t ab_stride, uint32_t tiled_kh
) {
    uint32_t s = blockIdx.y;
    if (s >= num_seqs || k_head_dim == 0u || k_head_dim > CG_GDN_WY_MAX_KD) return;
    uint32_t v_groups = (v_head_dim + 127u) >> 7;
    uint32_t h = blockIdx.x / v_groups;
    uint32_t vg = blockIdx.x % v_groups;
    if (h >= num_v_heads) return;

    uint32_t t0 = seq_tok_off[s];
    uint32_t cnt = seq_tok_cnt[s];
    if (cnt == 0u) return;
    uint32_t slot = seq_ids[s];

    size_t key_dim = (size_t)num_k_heads * k_head_dim;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : conv_dim;
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;
    float* ssm_slot = ssm_state + (size_t)slot * (size_t)num_v_heads * (size_t)k_head_dim * (size_t)v_head_dim;

    __shared__ union {
        CgGdnWySmem wy;
        struct {
            float q[CG_GDN_WY_MAX_KD];
            float k[CG_GDN_WY_MAX_KD];
        } serial;
    } smem;
    __shared__ uint32_t s_mid_rst[4];

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    bool use_wy = (cnt >= 8u);
    if (use_wy) {
        uint32_t local_rst = 0u;
        for (uint32_t i = 1u + threadIdx.x; i < cnt; i += blockDim.x) {
            if (positions[t0 + i] == 0u) local_rst = 1u;
        }
        uint32_t warp_rst = __any_sync(0xFFFFFFFFu, local_rst != 0u) ? 1u : 0u;
        if (lane == 0u) s_mid_rst[warp] = warp_rst;
        __syncthreads();
        if ((s_mid_rst[0] | s_mid_rst[1] | s_mid_rst[2] | s_mid_rst[3]) != 0u) use_wy = false;
    }

    if (use_wy) {
        uint32_t rst = (positions[t0] == 0u) ? 1u : 0u;
        cg_gdn_prefill_chunk_wy_core(
            qkv + (size_t)t0 * qkv_row,
            a_buf + (size_t)t0 * ab_row,
            b_buf + (size_t)t0 * ab_row,
            a_log, dt_bias, ssm_slot,
            out_buf + (size_t)t0 * value_dim,
            rst, h, vg * 128u,
            num_k_heads, k_head_dim, num_v_heads, v_head_dim, cnt,
            qkv_stride, ab_stride, tiled_kh, &smem.wy);
        return;
    }

    /* Short decode (cnt < 8) or mid-sequence reset fallback: 4 warps share q/k and update 128 v-cols. */
    uint32_t v = vg * 128u + warp * 32u + lane;
    bool valid_v = (v < v_head_dim);
    float* s_q = smem.serial.q;
    float* s_k = smem.serial.k;
    uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
    float* S_h = ssm_slot + (size_t)h * (size_t)k_head_dim * (size_t)v_head_dim;
    float a_log_exp = -__expf(a_log[h]);
    float dt_b = dt_bias[h];
    float inv_sqrt_kd = rsqrtf((float)k_head_dim);

    for (uint32_t i = 0u; i < cnt; ++i) {
        uint32_t t = t0 + i;
        const float* qkv_b = qkv + (size_t)t * qkv_row;
        if (warp == 0u) {
            const float* q_src = qkv_b + (size_t)kh * k_head_dim;
            const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                float qv = q_src[k], kv = k_src[k];
                s_q[k] = qv; s_k[k] = kv;
                sq += qv * qv; sk += kv * kv;
            }
            float q_sc = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * inv_sqrt_kd;
            float k_sc = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                s_q[k] *= q_sc;
                s_k[k] *= k_sc;
            }
        }
        __syncthreads();
        if (valid_v) {
            const float* v_src = qkv_b + 2u * key_dim + (size_t)h * v_head_dim;
            size_t ab_idx = (size_t)t * ab_row + h;
            float decay = __expf(a_log_exp * cg_safe_softplus(a_buf[ab_idx] + dt_b));
            float beta = cg_safe_sigmoid(b_buf[ab_idx]);
            float out_v = 0.0f;
            if (positions[t] == 0u) {
                float delta_v = v_src[v] * beta;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_k[k] * delta_v;
                    S_h[(size_t)k * v_head_dim + v] = s_new;
                    out_v = fmaf(s_new, s_q[k], out_v);
                }
            } else {
                float kv_mem = 0.0f;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    kv_mem = fmaf(S_h[(size_t)k * v_head_dim + v], s_k[k], kv_mem);
                }
                float delta_v = (v_src[v] - kv_mem * decay) * beta;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    size_t idx = (size_t)k * v_head_dim + v;
                    float s_new = fmaf(S_h[idx], decay, s_k[k] * delta_v);
                    S_h[idx] = s_new;
                    out_v = fmaf(s_new, s_q[k], out_v);
                }
            }
            out_buf[(size_t)t * value_dim + (size_t)h * v_head_dim + v] = out_v;
        }
        if (i + 1u < cnt) __syncthreads();
    }
}

static void cg_encode_varlen_gdn_layer(
    CudaGraphModel* m, CudaLayerState* lb, const float* norm_raw, const float* norm_wht,
    float* out_dst, uint32_t total_tokens, uint32_t num_seqs, uint32_t max_seq_toks, uint32_t add_residual,
    const uint32_t* d_rope_pos, const uint32_t* d_seq_tok_off, const uint32_t* d_seq_tok_cnt
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size, nk = c.gdn_num_k_heads, kd = c.gdn_k_head_dim, nv = c.gdn_num_v_heads, vd = c.gdn_v_head_dim;
    uint32_t key_dim = nk * kd, val_dim = nv * vd, conv_dim = 2u * key_dim + val_dim;
    uint32_t total_gdn_in = conv_dim + val_dim + 2u * nv;
    float* qkv_ptr = m->buf_gdn_qkv;
    const float *z_ptr = m->buf_gdn_z, *a_ptr = m->buf_gdn_a, *b_ptr = m->buf_gdn_b;
    uint32_t qkv_stride = 0u, z_stride = 0u, ab_stride = 0u;

    if (lb->gdn_in_fused && m->buf_gdn_in) {
        cg_launch_gemm_batch_slot(m, lb->gdn_in_fused_spec, norm_raw, norm_wht,
                                  lb->gdn_in_w, lb->gdn_in_s, NULL, m->buf_gdn_in, total_gdn_in, h, 0u, total_tokens);
        qkv_ptr = m->buf_gdn_in;
        z_ptr = m->buf_gdn_in + conv_dim;
        a_ptr = m->buf_gdn_in + conv_dim + val_dim;
        b_ptr = m->buf_gdn_in + conv_dim + val_dim + nv;
        qkv_stride = total_gdn_in; z_stride = total_gdn_in; ab_stride = total_gdn_in;
    } else {
        int ggml_q8_batch_ready = 0;
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_QKV], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_qkv_w, lb->gdn_qkv_s, NULL, m->buf_gdn_qkv, conv_dim, h, 0u, total_tokens);
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_Z], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_z_w, lb->gdn_z_s, NULL, m->buf_gdn_z, val_dim, h, 0u, total_tokens);
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_A], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_a_w, lb->gdn_a_s, NULL, m->buf_gdn_a, nv, h, 0u, total_tokens);
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_B], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_b_w, lb->gdn_b_s, NULL, m->buf_gdn_b, nv, h, 0u, total_tokens);
    }

    if (max_seq_toks == 1u && c.gdn_conv_kernel >= 2u && c.gdn_conv_kernel <= 9u) {
        ck_gdn_conv1d_silu_varlen_decode<<<dim3((conv_dim + 255u) / 256u, num_seqs), 256, 0, m->stream>>>(
            qkv_ptr, lb->gdn_conv1d_w, lb->gdn_conv_state, d_rope_pos,
            m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
            conv_dim, c.gdn_conv_kernel, num_seqs, qkv_stride);
    } else {
        ck_gdn_conv1d_silu_varlen<<<dim3((conv_dim + 255u) / 256u, num_seqs), 256, 0, m->stream>>>(
            qkv_ptr, lb->gdn_conv1d_w, lb->gdn_conv_state, d_rope_pos,
            m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
            conv_dim, c.gdn_conv_kernel, num_seqs, qkv_stride);
    }

    uint32_t v_tiles = (vd + 31u) >> 5, tiled_kh = (c.attn_flags & 64u) ? 1u : 0u;
    if (max_seq_toks == 1u && kd > 0u && kd <= 256u && vd > 0u && (vd & 3u) == 0u) {
        uint32_t vd4 = vd >> 2;
        uint32_t v4_tiles = (vd4 + 31u) >> 5;
        ck_gdn_recurrence_varlen_decode_f4<<<dim3(nv * v4_tiles, num_seqs), 128, 0, m->stream>>>(
            qkv_ptr, a_ptr, b_ptr, lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out,
            d_rope_pos, m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
            nk, kd, nv, vd, num_seqs, qkv_stride, ab_stride, tiled_kh);
    } else if (kd > 0u && kd <= CG_GDN_WY_MAX_KD) {
        /* Launch the 41 KiB SMEM WY chunk prefill kernel only when at least one sequence has >= 8 tokens
         * (and kd <= 256), preventing multi-sequence short decode batches from incurring high-SMEM overhead. */
        if (max_seq_toks >= 8u && kd <= 256u) {
            uint32_t v_groups = (vd + 127u) >> 7;
            ck_gdn_chunk_prefill_varlen<<<dim3(nv * v_groups, num_seqs), 128, 0, m->stream>>>(
                qkv_ptr, a_ptr, b_ptr, lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out,
                d_rope_pos, m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
                nk, kd, nv, vd, num_seqs, qkv_stride, ab_stride, tiled_kh);
        } else {
            uint32_t warps_per_blk = (kd <= 128u && v_tiles >= 2u) ? 2u : 1u;
            uint32_t tile_groups = (v_tiles + warps_per_blk - 1u) / warps_per_blk;
            size_t smem_bytes = ((size_t)2u * kd + (size_t)warps_per_blk * kd * 32u) * sizeof(float);
            ck_gdn_recurrence_varlen<<<dim3(nv * tile_groups, num_seqs), warps_per_blk * 32u, smem_bytes, m->stream>>>(
                qkv_ptr, a_ptr, b_ptr, lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out,
                d_rope_pos, m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
                nk, kd, nv, vd, num_seqs, qkv_stride, ab_stride, tiled_kh);
        }
    } else {
        ck_gdn_recurrence_varlen_large<<<dim3(nv * v_tiles, num_seqs), 32, 0, m->stream>>>(
            qkv_ptr, a_ptr, b_ptr, lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out,
            d_rope_pos, m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
            nk, kd, nv, vd, num_seqs, qkv_stride, ab_stride, tiled_kh);
    }

    uint32_t out_wht = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_GDN_OUT]) ? cg_adaptive_wht_block(val_dim, c.wht_block_size) : 1u;
    uint32_t fused_wht = (vd == 128u && out_wht == 128u) ? 128u : 1u;
    ck_gdn_gated_rmsnorm<<<dim3(nv, total_tokens), 32, 0, m->stream>>>(
        m->buf_gdn_out, z_ptr, lb->gdn_norm_w, nv, vd, c.rms_norm_eps, z_stride, (c.attn_flags & 8u) ? 1u : 0u, fused_wht);
    if (fused_wht == 1u && out_wht > 1u) cg_launch_wht_inplace(m, m->buf_gdn_out, total_tokens * val_dim, out_wht);
    cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_GDN_OUT], m->buf_gdn_out,
                              lb->gdn_out_w, lb->gdn_out_s, NULL, out_dst, h, val_dim, add_residual, total_tokens);
}

#endif /* PRISM_HAL_CUDA_VARLEN_GDN_CUH */
