/*
 * QSA Sparse Attention, Large-MoE (up to 1024E) Routers & Batched Qwen4 HC CUDA Kernels
 * for cuda_graph_runtime.cuh / cuda_graph_dispatch.cuh (sm_75..sm_120 Blackwell).
 */

#ifndef PRISM_HAL_CUDA_QSA_CUH
#define PRISM_HAL_CUDA_QSA_CUH

#include "cuda_common.cuh"

/* ==================== Large-MoE (>256..1024 experts) Warp-Parallel Routers ==================== */

__global__ __launch_bounds__(32, 4) void ck_gemma4_router_topk_large(
    const float* __restrict__ logits,
    const float* __restrict__ per_expert_scale,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t num_experts,
    uint32_t top_k
) {
    uint32_t ne = (num_experts < 1024u) ? num_experts : 1024u;
    uint32_t tk = (top_k < ne) ? top_k : ne;
    uint32_t lane = threadIdx.x;
    if (ne == 0u || tk == 0u || tk > 16u || lane >= 32u) return;

    uint32_t b = blockIdx.x;
    const float* lb = logits + (size_t)b * num_experts;
    uint32_t* tidx = top_idx + (size_t)b * top_k;
    float* tw = top_w + (size_t)b * top_k;

    float my_scores[32];
    uint32_t my_used = 0u;
    float local_mx = -INFINITY;
    for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
        float v = __ldg(&lb[e]);
        my_scores[r] = v;
        local_mx = fmaxf(local_mx, v);
    }
    float mx = cg_warp_all_max(local_mx);
    float local_sum = 0.0f;
    for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
        float ex = __expf(my_scores[r] - mx);
        my_scores[r] = ex;
        local_sum += ex;
    }
    float sum_e = cg_warp_all_sum(local_sum);
    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
        my_scores[r] *= inv_s;
    }

    float top_sum = 0.0f;
    for (uint32_t k = 0u; k < tk; ++k) {
        float lv = -INFINITY;
        uint32_t li = 0xFFFFFFFFu;
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            if ((my_used & (1u << r)) == 0u) {
                float sc = my_scores[r];
                if (li == 0xFFFFFFFFu || sc > lv) {
                    lv = sc;
                    li = e;
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, lv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, li, off);
            if (oi != 0xFFFFFFFFu && (li == 0xFFFFFFFFu || ov > lv || (ov == lv && oi < li))) {
                lv = ov;
                li = oi;
            }
        }
        uint32_t win_i = __shfl_sync(0xFFFFFFFFu, li, 0);
        float win_w = __shfl_sync(0xFFFFFFFFu, lv, 0);
        if (win_i != 0xFFFFFFFFu && (win_i & 31u) == lane) {
            my_used |= (1u << (win_i >> 5));
        }
        if (lane == 0u) {
            tidx[k] = win_i;
            tw[k] = win_w;
            top_sum += win_w;
        }
    }
    if (lane == 0u) {
        float inv_top = (top_sum > 1e-8f) ? (1.0f / top_sum) : 1.0f;
        for (uint32_t k = 0u; k < tk; ++k) {
            uint32_t e = tidx[k];
            float w = tw[k] * inv_top;
            if (per_expert_scale) w *= __ldg(&per_expert_scale[e]);
            tw[k] = w;
        }
    }
}

__global__ __launch_bounds__(32, 4) void ck_sparse_router_topk_large(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    const float* __restrict__ per_expert_scale,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t moe_mode,
    uint32_t no_norm_topk
) {
    uint32_t ne = (num_experts < 1024u) ? num_experts : 1024u;
    uint32_t tk = (top_k < ne) ? top_k : ne;
    uint32_t lane = threadIdx.x;
    if (ne == 0u || tk == 0u || tk > 16u || lane >= 32u) return;

    uint32_t b = blockIdx.x;
    const float* lb = logits + (size_t)b * num_experts;
    uint32_t* tidx = top_idx + (size_t)b * top_k;
    float* tw = top_w + (size_t)b * top_k;

    float my_scores[32];
    float my_sel[32];
    uint32_t my_used = 0u;

    if (moe_mode == PRISM_METAL_MOE_SIGMOID_BIAS_NOAUX_TC) {
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            float s = cg_safe_sigmoid(__ldg(&lb[e]));
            my_scores[r] = s;
            my_sel[r] = s + (router_bias ? __ldg(&router_bias[e]) : 0.0f);
        }
    } else if (moe_mode == PRISM_METAL_MOE_SQRTSOFTPLUS) {
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            float lv = __ldg(&lb[e]);
            float sp = (lv > 20.0f) ? lv : ((lv < -20.0f) ? __expf(lv) : log1pf(__expf(lv)));
            float s = sqrtf(fmaxf(sp, 0.0f));
            my_scores[r] = s;
            my_sel[r] = s + (router_bias ? __ldg(&router_bias[e]) : 0.0f);
        }
    } else {
        float local_mx = -INFINITY;
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            float z = __ldg(&lb[e]) + (router_bias ? __ldg(&router_bias[e]) : 0.0f);
            my_sel[r] = z;
            local_mx = fmaxf(local_mx, z);
        }
        float mx = cg_warp_all_max(local_mx);
        float local_sum = 0.0f;
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            float p = __expf(my_sel[r] - mx);
            my_scores[r] = p;
            local_sum += p;
        }
        float sum_e = cg_warp_all_sum(local_sum);
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            float p = my_scores[r] * inv_s;
            my_scores[r] = p;
            my_sel[r] = p;
        }
    }

    float sum_tk = 0.0f;
    for (uint32_t k = 0u; k < tk; ++k) {
        float lv = -INFINITY;
        uint32_t li = 0xFFFFFFFFu;
        float ls = 0.0f;
        for (uint32_t r = 0u, e = lane; e < ne; ++r, e += 32u) {
            if ((my_used & (1u << r)) == 0u) {
                float sv = my_sel[r];
                if (li == 0xFFFFFFFFu || sv > lv) {
                    lv = sv;
                    ls = my_scores[r];
                    li = e;
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, lv, off);
            float os = __shfl_down_sync(0xFFFFFFFFu, ls, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, li, off);
            if (oi != 0xFFFFFFFFu && (li == 0xFFFFFFFFu || ov > lv || (ov == lv && oi < li))) {
                lv = ov;
                ls = os;
                li = oi;
            }
        }
        uint32_t win_i = __shfl_sync(0xFFFFFFFFu, li, 0);
        float win_s = __shfl_sync(0xFFFFFFFFu, ls, 0);
        if (win_i != 0xFFFFFFFFu && (win_i & 31u) == lane) {
            my_used |= (1u << (win_i >> 5));
        }
        if (lane == 0u) {
            tidx[k] = win_i;
            tw[k] = win_s;
            sum_tk += win_s;
        }
    }
    if (lane == 0u) {
        float inv_tk = (no_norm_topk == 0u && sum_tk > 1e-8f) ? (1.0f / sum_tk) : 1.0f;
        for (uint32_t k = 0u; k < tk; ++k) {
            uint32_t e = tidx[k];
            float w = tw[k] * inv_tk;
            if (per_expert_scale) w *= __ldg(&per_expert_scale[e]);
            tw[k] = w;
        }
    }
}

/* ==================== Batched Qwen4 Hyper-Connections Kernels ==================== */

__global__ void ck_qwen4_embed_broadcast_batch(
    const __half* __restrict__ embed_f16,
    const uint32_t* __restrict__ tok_ids,
    float* __restrict__ hc_streams,
    uint32_t hidden_size,
    uint32_t hc_count,
    uint32_t batch_size,
    float embed_scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= hidden_size || b >= batch_size) return;
    uint32_t tid_val = __ldg(&tok_ids[b]);
    float v = __half2float(__ldg(&embed_f16[(size_t)tid_val * hidden_size + i])) * embed_scale;
    size_t b_off = (size_t)b * hc_count * hidden_size;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        hc_streams[b_off + (size_t)s * hidden_size + i] = v;
    }
}

__global__ void ck_qwen4_hc_group_norm_batch(
    const float* __restrict__ hc_streams,
    const float* __restrict__ hc_norm,
    float* __restrict__ hc_normed,
    uint32_t hc_count,
    uint32_t hidden_size,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (s >= hc_count) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    size_t s_off = (size_t)s * hidden_size;
    size_t b_off = ((size_t)b * hc_count + s) * hidden_size;
    __shared__ float s_ss[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        float v = hc_streams[b_off + i];
        ss += v * v;
    }
    ss = cg_warp_sum(ss);
    if (lane == 0u) s_ss[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float tot = cg_warp_sum((lane < (blockDim.x >> 5)) ? s_ss[lane] : 0.0f);
        if (lane == 0u) s_ss[0] = rsqrtf(tot / (float)hidden_size + eps);
    }
    __syncthreads();
    float inv = s_ss[0];
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        hc_normed[b_off + i] = hc_streams[b_off + i] * inv * hc_norm[s_off + i];
    }
}

__global__ void ck_qwen4_hc_down_inj_batch(
    const float* __restrict__ hc_normed,
    const __half* __restrict__ down_f16,
    const __half* __restrict__ inj_f16,
    float* __restrict__ hc_low,
    float* __restrict__ hc_inject,
    uint32_t hc_count,
    uint32_t hidden_size,
    uint32_t lowrank,
    uint32_t has_inject
) {
    uint32_t bid = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t hc_h = hc_count * hidden_size;
    const float* n_row = hc_normed + (size_t)b * hc_h;
    __shared__ float s_acc[4];
    float inv_hc = 1.0f / (float)hc_count;

    if (bid < lowrank) {
        const __half* wr = down_f16 + (size_t)bid * hc_h;
        float acc = 0.0f;
        if ((hc_h & 3u) == 0u) {
            const float4* n4 = reinterpret_cast<const float4*>(n_row);
            const __half2* w2 = reinterpret_cast<const __half2*>(wr);
            uint32_t hc_h4 = hc_h >> 2;
            for (uint32_t i = tid; i < hc_h4; i += blockDim.x) {
                float4 nv = __ldg(&n4[i]);
                float2 a_p = __half22float2(__ldg(&w2[i * 2u]));
                float2 b_p = __half22float2(__ldg(&w2[i * 2u + 1u]));
                acc += nv.x * a_p.x + nv.y * a_p.y + nv.z * b_p.x + nv.w * b_p.y;
            }
        } else {
            for (uint32_t i = tid; i < hc_h; i += blockDim.x) {
                acc = fmaf(n_row[i], __half2float(__ldg(&wr[i])), acc);
            }
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) s_acc[warp] = acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
            hc_low[(size_t)b * lowrank + bid] = cg_safe_silu(tot * inv_hc);
        }
    } else if (has_inject) {
        uint32_t s_idx = bid - lowrank;
        if (s_idx >= hc_count) return;
        const __half* wr = inj_f16 + (size_t)s_idx * hc_h;
        float acc = 0.0f;
        if ((hc_h & 3u) == 0u) {
            const float4* n4 = reinterpret_cast<const float4*>(n_row);
            const __half2* w2 = reinterpret_cast<const __half2*>(wr);
            uint32_t hc_h4 = hc_h >> 2;
            for (uint32_t i = tid; i < hc_h4; i += blockDim.x) {
                float4 nv = __ldg(&n4[i]);
                float2 a_p = __half22float2(__ldg(&w2[i * 2u]));
                float2 b_p = __half22float2(__ldg(&w2[i * 2u + 1u]));
                acc += nv.x * a_p.x + nv.y * a_p.y + nv.z * b_p.x + nv.w * b_p.y;
            }
        } else {
            for (uint32_t i = tid; i < hc_h; i += blockDim.x) {
                acc = fmaf(n_row[i], __half2float(__ldg(&wr[i])), acc);
            }
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) s_acc[warp] = acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
            hc_inject[(size_t)b * hc_count + s_idx] = 2.0f * cg_safe_sigmoid(tot * inv_hc);
        }
    }
}

__global__ void ck_qwen4_hc_up_mix_batch(
    const float* __restrict__ hc_normed,
    const float* __restrict__ hc_low,
    const __half* __restrict__ up_f16,
    float* __restrict__ out_raw,
    float* __restrict__ out_wht,
    uint32_t hc_count,
    uint32_t hidden_size,
    uint32_t lowrank,
    uint32_t wht_block,
    uint32_t write_raw
) {
    if (lowrank == 0u || lowrank > 512u || hc_count == 0u) return;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    __shared__ float low_s[512];
    const float* low_row = hc_low + (size_t)b * lowrank;
    for (uint32_t i = tid; i < lowrank; i += blockDim.x) low_s[i] = low_row[i];
    __syncthreads();
    float inv_hc = 1.0f / (float)hc_count;
    const float* n_row = hc_normed + (size_t)b * hc_count * hidden_size;
    float* r_out = write_raw ? (out_raw + (size_t)b * hidden_size) : NULL;
    float* w_out = out_wht + (size_t)b * hidden_size;

    if (wht_block == 128u && (hidden_size & 127u) == 0u && hc_count == 4u && blockDim.x == 128u) {
        __shared__ float4 sg_mv[4][32];
        uint32_t s = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t d0 = blockIdx.x * 128u + lane * 4u;
        size_t w_base = (size_t)s * hidden_size + d0;
        float4 nv = *reinterpret_cast<const float4*>(n_row + w_base);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        const __half* u0 = up_f16 + w_base * lowrank;
        const __half* u1 = u0 + lowrank;
        const __half* u2 = u1 + lowrank;
        const __half* u3 = u2 + lowrank;
        for (uint32_t r = 0u; r < lowrank; ++r) {
            float lv = low_s[r];
            g0 += __half2float(__ldg(&u0[r])) * lv;
            g1 += __half2float(__ldg(&u1[r])) * lv;
            g2 += __half2float(__ldg(&u2[r])) * lv;
            g3 += __half2float(__ldg(&u3[r])) * lv;
        }
        sg_mv[s][lane] = make_float4(cg_safe_sigmoid(g0) * nv.x, cg_safe_sigmoid(g1) * nv.y,
                                     cg_safe_sigmoid(g2) * nv.z, cg_safe_sigmoid(g3) * nv.w);
        __syncthreads();
        if (s == 0u) {
            float4 m0 = sg_mv[0][lane], m1 = sg_mv[1][lane], m2 = sg_mv[2][lane], m3 = sg_mv[3][lane];
            float4 mv = make_float4((m0.x + m1.x + m2.x + m3.x) * inv_hc,
                                    (m0.y + m1.y + m2.y + m3.y) * inv_hc,
                                    (m0.z + m1.z + m2.z + m3.z) * inv_hc,
                                    (m0.w + m1.w + m2.w + m3.w) * inv_hc);
            if (write_raw) *reinterpret_cast<float4*>(r_out + d0) = mv;
            *reinterpret_cast<float4*>(w_out + d0) = cg_wht128_reg(mv, lane);
        }
        return;
    }
    uint32_t d = blockIdx.x * blockDim.x + tid;
    if (d >= hidden_size) return;
    float mv = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        size_t w_idx = (size_t)s * hidden_size + d;
        const __half* ur = up_f16 + w_idx * lowrank;
        float g = 0.0f;
        for (uint32_t r = 0u; r < lowrank; ++r) g += __half2float(__ldg(&ur[r])) * low_s[r];
        mv += cg_safe_sigmoid(g) * n_row[w_idx];
    }
    mv *= inv_hc;
    if (write_raw) r_out[d] = mv;
    w_out[d] = mv;
}

__global__ void ck_qwen4_hc_inject_batch(
    const float* __restrict__ block_out,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    const float* __restrict__ hc_inject,
    float* __restrict__ hc_streams,
    uint32_t hidden_size,
    uint32_t hc_count,
    uint32_t has_shared
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= hidden_size) return;
    size_t tok_h = (size_t)b * hidden_size;
    float v = block_out[tok_h + i] + (has_shared ? (shared_gate[b] * shared_out[tok_h + i]) : 0.0f);
    size_t b_off = (size_t)b * hc_count * hidden_size;
    size_t inj_off = (size_t)b * hc_count;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        hc_streams[b_off + (size_t)s * hidden_size + i] += v * hc_inject[inj_off + s];
    }
}

__global__ void ck_qwen4_hc_inject_and_norm_batch(
    const float* __restrict__ block_out,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    const float* __restrict__ hc_inject,
    float* __restrict__ hc_streams,
    const float* __restrict__ next_hc_norm,
    float* __restrict__ hc_normed,
    uint32_t hc_count,
    uint32_t hidden_size,
    float eps,
    uint32_t has_shared
) {
    uint32_t s = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (s >= hc_count) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    size_t tok_h = (size_t)b * hidden_size;
    size_t s_off = (size_t)s * hidden_size;
    size_t b_off = ((size_t)b * hc_count + s) * hidden_size;
    float inj_w = hc_inject[(size_t)b * hc_count + s];
    float sg_w = has_shared ? shared_gate[b] : 0.0f;
    __shared__ float s_ss[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        float bv = block_out[tok_h + i] + (has_shared ? (sg_w * shared_out[tok_h + i]) : 0.0f);
        float nv = hc_streams[b_off + i] + bv * inj_w;
        hc_streams[b_off + i] = nv;
        ss += nv * nv;
    }
    ss = cg_warp_sum(ss);
    if (lane == 0u) s_ss[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float tot = cg_warp_sum((lane < (blockDim.x >> 5)) ? s_ss[lane] : 0.0f);
        if (lane == 0u) s_ss[0] = rsqrtf(tot / (float)hidden_size + eps);
    }
    __syncthreads();
    float inv = s_ss[0];
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        hc_normed[b_off + i] = hc_streams[b_off + i] * inv * next_hc_norm[s_off + i];
    }
}

/* ==================== QSA Sparse Attention CUDA Kernels ==================== */

__device__ __forceinline__ void cg_qsa_k_norm_copy_lane(
    const float* src,
    float* dst,
    const float* k_norm_w,
    const float* k_norm_b,
    uint32_t kh,
    uint32_t head_dim,
    uint32_t k_norm_w_len,
    uint32_t k_norm_b_len,
    float eps,
    uint32_t do_k_norm,
    uint32_t has_k_bias,
    uint32_t lane
) {
    if (do_k_norm == 0u) {
        for (uint32_t d = lane; d < head_dim; d += 32u) dst[d] = src[d];
        return;
    }
    uint32_t w_off = (k_norm_w_len == head_dim) ? 0u : (kh * head_dim);
    const float* nw = k_norm_w + w_off;
    if (has_k_bias != 0u) {
        uint32_t b_off = (k_norm_b_len == head_dim) ? 0u : (kh * head_dim);
        const float* nb = k_norm_b + b_off;
        float sum = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) sum += src[d];
        float mean = cg_warp_all_sum(sum) / (float)head_dim;
        float var = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float df = src[d] - mean;
            var += df * df;
        }
        float inv_std = rsqrtf(cg_warp_all_sum(var) / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            dst[d] = (src[d] - mean) * inv_std * __ldg(&nw[d]) + __ldg(&nb[d]);
        }
    } else {
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float v = src[d];
            ss += v * v;
        }
        float inv = rsqrtf(cg_warp_all_sum(ss) / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d] * inv * __ldg(&nw[d]);
        }
    }
}

__global__ void ck_qsa_k_append(
    const float* __restrict__ k_in,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    float* __restrict__ token_keys,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t batch_size,
    uint32_t slot_tok_base,
    uint32_t k_norm_w_len,
    uint32_t k_norm_b_len,
    float eps,
    uint32_t do_k_norm,
    uint32_t has_k_bias
) {
    uint32_t kh = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (kh >= kv_heads || b >= batch_size || lane >= 32u) return;
    size_t stride = (size_t)kv_heads * head_dim;
    const float* src = k_in + (size_t)b * stride + (size_t)kh * head_dim;
    float* dst = token_keys + (size_t)(slot_tok_base + start_pos + b) * stride + (size_t)kh * head_dim;
    cg_qsa_k_norm_copy_lane(
        src, dst, k_norm_w, k_norm_b, kh, head_dim,
        k_norm_w_len, k_norm_b_len, eps, do_k_norm, has_k_bias, lane);
}

__global__ void ck_qsa_k_append_varlen(
    const float* __restrict__ k_in,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    float* __restrict__ token_keys,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t total_tokens,
    uint32_t qsa_cap,
    uint32_t k_norm_w_len,
    uint32_t k_norm_b_len,
    float eps,
    uint32_t do_k_norm,
    uint32_t has_k_bias
) {
    uint32_t kh = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (kh >= kv_heads || b >= total_tokens || lane >= 32u) return;
    uint32_t pos = positions[b];
    if (pos >= qsa_cap) return;
    uint32_t slot = seq_ids[tok_seq[b]];
    size_t slot_tok_base = (size_t)slot * (size_t)qsa_cap;
    size_t stride = (size_t)kv_heads * (size_t)head_dim;
    const float* src = k_in + (size_t)b * stride + (size_t)kh * head_dim;
    float* dst = token_keys + (slot_tok_base + (size_t)pos) * stride + (size_t)kh * head_dim;
    cg_qsa_k_norm_copy_lane(
        src, dst, k_norm_w, k_norm_b, kh, head_dim,
        k_norm_w_len, k_norm_b_len, eps, do_k_norm, has_k_bias, lane);
}

__global__ void ck_qsa_block_mean_update(
    const float* __restrict__ token_keys,
    float* __restrict__ block_keys,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t compress_ratio,
    uint32_t first_blk,
    uint32_t total_seq,
    uint32_t slot_tok_base,
    uint32_t slot_blk_base
) {
    uint32_t blk = first_blk + blockIdx.x;
    uint32_t kh = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (kh >= kv_heads) return;
    uint32_t ratio = (compress_ratio > 0u) ? compress_ratio : 1u;
    uint32_t b_start = blk * ratio;
    if (b_start >= total_seq) return;
    uint32_t b_end = b_start + ratio;
    if (b_end > total_seq) b_end = total_seq;
    float inv = 1.0f / (float)(b_end - b_start);
    size_t stride = (size_t)kv_heads * head_dim;
    size_t h_off = (size_t)kh * head_dim;
    float* blk_dst = block_keys + (size_t)(slot_blk_base + blk) * stride + h_off;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t t = b_start; t < b_end; ++t) {
            acc += token_keys[(size_t)(slot_tok_base + t) * stride + h_off + d];
        }
        blk_dst[d] = acc * inv;
    }
}

/* Varlen pure-decode QSA block mean update (max_seq_toks == 1): Grid=(num_seqs, kv_heads, 1) */
__global__ void ck_qsa_block_mean_update_varlen(
    const float* __restrict__ token_keys,
    float* __restrict__ block_keys,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_ids,
    uint32_t num_seqs,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t compress_ratio,
    uint32_t qsa_cap,
    uint32_t qsa_blk_cap
) {
    uint32_t s = blockIdx.x;
    uint32_t kh = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (s >= num_seqs || kh >= kv_heads) return;
    uint32_t pos = positions[seq_tok_off[s]];
    if (pos >= qsa_cap) return;
    uint32_t seq_len = pos + 1u;
    uint32_t ratio = (compress_ratio > 0u) ? compress_ratio : 1u;
    uint32_t blk = (seq_len - 1u) / ratio;
    if (blk >= qsa_blk_cap) return;
    uint32_t slot = seq_ids[s];
    size_t slot_tok_base = (size_t)slot * (size_t)qsa_cap;
    size_t slot_blk_base = (size_t)slot * (size_t)qsa_blk_cap;
    uint32_t b_start = blk * ratio;
    uint32_t b_end = b_start + ratio;
    if (b_end > seq_len) b_end = seq_len;
    if (b_end > qsa_cap) b_end = qsa_cap;
    if (b_start >= b_end) return;
    float inv = 1.0f / (float)(b_end - b_start);
    size_t stride = (size_t)kv_heads * (size_t)head_dim;
    size_t h_off = (size_t)kh * (size_t)head_dim;
    float* blk_dst = block_keys + (slot_blk_base + (size_t)blk) * stride + h_off;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t t = b_start; t < b_end; ++t) {
            acc += token_keys[(slot_tok_base + (size_t)t) * stride + h_off + d];
        }
        blk_dst[d] = acc * inv;
    }
}

__host__ __device__ __forceinline__ uint32_t cg_qsa_next_pow2(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p2 = 1u;
    while (p2 < v) {
        if (p2 >= 0x40000000u) return v;
        p2 <<= 1;
    }
    return p2;
}

__device__ __forceinline__ bool cg_qsa_pair_better(float sa, uint32_t ia, float sb, uint32_t ib) {
    if (ia == 0xFFFFFFFFu) return false;
    if (ib == 0xFFFFFFFFu) return true;
    if (sa != sb) return sa > sb;
    return ia > ib;
}

__device__ __forceinline__ void cg_qsa_bitonic_sort_desc(
    float* scores,
    uint32_t* indices,
    uint32_t n_real,
    uint32_t p2,
    uint32_t tid,
    uint32_t tg_size
) {
    for (uint32_t i = tid + n_real; i < p2; i += tg_size) {
        scores[i] = -INFINITY;
        indices[i] = 0xFFFFFFFFu;
    }
    __syncthreads();
    for (uint32_t k = 2u; k <= p2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = tid; i < p2; i += tg_size) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    bool dir = ((i & k) == 0u);
                    float si = scores[i], sj = scores[ixj];
                    uint32_t ii = indices[i], ij = indices[ixj];
                    bool j_better = cg_qsa_pair_better(sj, ij, si, ii);
                    bool swap_em = dir ? j_better : !j_better;
                    if (swap_em) {
                        scores[i] = sj; scores[ixj] = si;
                        indices[i] = ij; indices[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float cg_qsa_score_key(
    const float* q_row,
    const float* w_row,
    const float* k_vec,
    uint32_t n_heads,
    uint32_t kv_heads,
    uint32_t head_dim
) {
    float inv_sqrt_d = rsqrtf((float)head_dim);
    float total = 0.0f;
    for (uint32_t h = 0u; h < n_heads; ++h) {
        uint32_t kh = (h * kv_heads) / n_heads;
        const float* qh = q_row + (size_t)h * head_dim;
        const float* khp = k_vec + (size_t)kh * head_dim;
        float dot_v = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) dot_v += qh[d] * khp[d];
        total += w_row[h] * fmaxf(dot_v * inv_sqrt_d, 0.0f);
    }
    return total;
}

__device__ __forceinline__ float cg_qsa_score_mean_slice(
    const float* q_row,
    const float* w_row,
    const float* token_keys_slot,
    uint32_t start_t,
    uint32_t end_t,
    uint32_t n_heads,
    uint32_t kv_heads,
    uint32_t head_dim
) {
    uint32_t cnt = end_t - start_t;
    if (cnt == 0u) return 0.0f;
    float inv_cnt = 1.0f / (float)cnt;
    float inv_sqrt_d = rsqrtf((float)head_dim);
    size_t kv_stride = (size_t)kv_heads * head_dim;
    float total = 0.0f;
    for (uint32_t h = 0u; h < n_heads; ++h) {
        uint32_t kh = (h * kv_heads) / n_heads;
        const float* qh = q_row + (size_t)h * head_dim;
        size_t h_off = (size_t)kh * head_dim;
        float dot_v = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            float sum_k = 0.0f;
            for (uint32_t t = start_t; t < end_t; ++t) {
                sum_k += token_keys_slot[(size_t)t * kv_stride + h_off + d];
            }
            dot_v += qh[d] * (sum_k * inv_cnt);
        }
        total += w_row[h] * fmaxf(dot_v * inv_sqrt_d, 0.0f);
    }
    return total;
}

__device__ __forceinline__ void cg_qsa_select_tokens_impl(
    float* q_all,
    float* w_all,
    const float* q_norm,
    const float* token_keys,
    const float* block_keys,
    uint32_t* active_idx_all,
    uint32_t* active_cnt_all,
    float* blk_scores_all,
    uint32_t* blk_order_all,
    uint32_t* cand_pos_all,
    float* cand_score_all,
    uint32_t* bits_all,
    uint32_t b,
    uint32_t row,
    uint32_t eff_len,
    uint32_t total_seq_for_blk,
    size_t slot_tok_base,
    size_t slot_blk_base,
    uint32_t n_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t budget,
    uint32_t compress_ratio,
    uint32_t sliding_window,
    float eps,
    uint32_t q_norm_len,
    uint32_t has_weights_proj,
    uint32_t block_stride,
    uint32_t cand_stride,
    uint32_t bit_words,
    uint32_t active_stride,
    uint32_t tid,
    uint32_t tg_size,
    float* tg_ss,
    uint32_t* tg_meta
) {
    if (eff_len == 0u) {
        if (tid == 0u) active_cnt_all[b] = 0u;
        return;
    }
    uint32_t start_t = (sliding_window > 0u && eff_len > sliding_window) ? (eff_len - sliding_window) : 0u;
    uint32_t win_len = eff_len - start_t;
    if (budget == 0u || win_len <= budget) {
        if (tid == 0u) active_cnt_all[b] = 0xFFFFFFFFu;
        return;
    }

    uint32_t q_dim = n_heads * head_dim;
    float* q_row = q_all + (size_t)row * q_dim;
    float* w_row = w_all + (size_t)row * n_heads;

    if (q_norm_len > 0u && q_norm != NULL) {
        uint32_t warp = tid >> 5;
        uint32_t lane = tid & 31u;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float* qh = q_row + (size_t)h * head_dim;
            const float* qw = q_norm + ((q_norm_len == head_dim) ? 0u : (h * head_dim));
            float ss = 0.0f;
            for (uint32_t d = tid; d < head_dim; d += tg_size) {
                float v = qh[d];
                ss += v * v;
            }
            ss = cg_warp_sum(ss);
            if (lane == 0u) tg_ss[warp] = ss;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint32_t k = 0u; k < (tg_size >> 5); ++k) tot += tg_ss[k];
                tg_ss[0] = rsqrtf(tot / (float)head_dim + eps);
            }
            __syncthreads();
            float inv = tg_ss[0];
            for (uint32_t d = tid; d < head_dim; d += tg_size) qh[d] = qh[d] * inv * __ldg(&qw[d]);
            __syncthreads();
        }
    }
    if (has_weights_proj == 0u) {
        float iw = 1.0f / (float)n_heads;
        for (uint32_t h = tid; h < n_heads; h += tg_size) w_row[h] = iw;
    }

    uint32_t* bits = bits_all + (size_t)b * bit_words;
    uint32_t words = (eff_len + 31u) >> 5;
    if (words > bit_words) words = bit_words;
    for (uint32_t w = tid; w < words; w += tg_size) bits[w] = 0u;
    __syncthreads();

    if (tid == 0u) {
        uint32_t sink_keep = (budget >= 64u) ? 4u : ((budget >= 8u) ? 1u : 0u);
        uint32_t lk_div = budget / 8u;
        uint32_t local_keep = (budget >= 16u) ? ((lk_div < 1u) ? 1u : ((lk_div > 128u) ? 128u : lk_div)) : 1u;
        uint32_t cnt = 0u;
        uint32_t s_end = start_t + sink_keep;
        if (s_end > eff_len) s_end = eff_len;
        for (uint32_t t = start_t; t < s_end; ++t) {
            uint32_t w = t >> 5, mask = 1u << (t & 31u);
            if (w < words && (bits[w] & mask) == 0u) { bits[w] |= mask; cnt++; }
        }
        uint32_t l_start = (eff_len > local_keep) ? (eff_len - local_keep) : start_t;
        if (l_start < start_t) l_start = start_t;
        for (uint32_t t = l_start; t < eff_len; ++t) {
            uint32_t w = t >> 5, mask = 1u << (t & 31u);
            if (w < words && (bits[w] & mask) == 0u) { bits[w] |= mask; cnt++; }
        }
        tg_meta[0] = (budget > cnt) ? (budget - cnt) : 0u;
    }
    __syncthreads();

    uint32_t remaining = tg_meta[0];
    size_t kv_stride = (size_t)kv_heads * head_dim;
    const float* tok_slot = token_keys + slot_tok_base * kv_stride;
    const float* blk_slot = block_keys + slot_blk_base * kv_stride;

    if (remaining > 0u) {
        uint32_t ratio = (compress_ratio > 0u) ? compress_ratio : 1u;
        uint32_t first_blk = start_t / ratio;
        uint32_t end_blk = (eff_len + ratio - 1u) / ratio;
        uint32_t num_blocks = (end_blk > first_blk) ? (end_blk - first_blk) : 0u;
        float* b_scores = blk_scores_all + (size_t)b * block_stride;
        uint32_t* b_order = blk_order_all + (size_t)b * block_stride;
        for (uint32_t lb_idx = tid; lb_idx < num_blocks; lb_idx += tg_size) {
            uint32_t blk = first_blk + lb_idx;
            uint32_t raw_bs = blk * ratio;
            uint32_t bs = (raw_bs < start_t) ? start_t : raw_bs;
            uint32_t be = raw_bs + ratio;
            if (be > eff_len) be = eff_len;
            uint32_t full_be = raw_bs + ratio;
            if (full_be > total_seq_for_blk) full_be = total_seq_for_blk;
            float sc = (bs == raw_bs && be == full_be)
                ? cg_qsa_score_key(q_row, w_row, blk_slot + (size_t)blk * kv_stride, n_heads, kv_heads, head_dim)
                : cg_qsa_score_mean_slice(q_row, w_row, tok_slot, bs, be, n_heads, kv_heads, head_dim);
            b_scores[lb_idx] = sc;
            b_order[lb_idx] = blk;
        }
        uint32_t p2_blk = cg_qsa_next_pow2(num_blocks);
        if (p2_blk > block_stride) p2_blk = block_stride;
        cg_qsa_bitonic_sort_desc(b_scores, b_order, num_blocks, p2_blk, tid, tg_size);

        uint32_t* c_pos = cand_pos_all + (size_t)b * cand_stride;
        float* c_score = cand_score_all + (size_t)b * cand_stride;
        if (tid == 0u) {
            uint32_t c_cnt = 0u;
            for (uint32_t r = 0u; r < num_blocks; ++r) {
                uint32_t blk = b_order[r];
                uint32_t bs = blk * ratio;
                if (bs < start_t) bs = start_t;
                uint32_t be = blk * ratio + ratio;
                if (be > eff_len) be = eff_len;
                for (uint32_t pos = bs; pos < be; ++pos) {
                    uint32_t pw = pos >> 5;
                    if (pw < words && (bits[pw] & (1u << (pos & 31u))) == 0u) {
                        if (c_cnt < cand_stride) c_pos[c_cnt++] = pos;
                    }
                }
                if (c_cnt >= remaining || c_cnt >= cand_stride) break;
            }
            tg_meta[1] = c_cnt;
        }
        __syncthreads();

        uint32_t cand_cnt = tg_meta[1];
        if (cand_cnt > 0u) {
            for (uint32_t c = tid; c < cand_cnt; c += tg_size) {
                uint32_t pos = c_pos[c];
                c_score[c] = cg_qsa_score_key(q_row, w_row, tok_slot + (size_t)pos * kv_stride, n_heads, kv_heads, head_dim);
            }
            uint32_t p2_cand = cg_qsa_next_pow2(cand_cnt);
            if (p2_cand > cand_stride) p2_cand = cand_stride;
            cg_qsa_bitonic_sort_desc(c_score, c_pos, cand_cnt, p2_cand, tid, tg_size);
            if (tid == 0u) {
                uint32_t take = (remaining < cand_cnt) ? remaining : cand_cnt;
                for (uint32_t c = 0u; c < take; ++c) {
                    uint32_t pos = c_pos[c];
                    uint32_t pw = pos >> 5;
                    if (pw < words) bits[pw] |= (1u << (pos & 31u));
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t* out_idx = active_idx_all + (size_t)b * active_stride;
        uint32_t out_cnt = 0u;
        for (uint32_t w = (start_t >> 5); w < words; ++w) {
            uint32_t mask = bits[w];
            while (mask != 0u) {
                uint32_t bit = (uint32_t)(__ffs((int)mask) - 1);
                mask &= (mask - 1u);
                uint32_t pos = (w << 5) + bit;
                if (pos >= start_t && pos < eff_len && out_cnt < active_stride) {
                    out_idx[out_cnt++] = pos;
                }
            }
        }
        if (out_cnt == 0u && eff_len > start_t && active_stride > 0u) {
            out_idx[out_cnt++] = eff_len - 1u;
        }
        active_cnt_all[b] = out_cnt;
    }
}

__global__ void ck_qsa_select_tokens(
    float* __restrict__ q_all,
    float* __restrict__ w_all,
    const float* __restrict__ q_norm,
    const float* __restrict__ token_keys,
    const float* __restrict__ block_keys,
    uint32_t* __restrict__ active_idx_all,
    uint32_t* __restrict__ active_cnt_all,
    float* __restrict__ blk_scores_all,
    uint32_t* __restrict__ blk_order_all,
    uint32_t* __restrict__ cand_pos_all,
    float* __restrict__ cand_score_all,
    uint32_t* __restrict__ bits_all,
    uint32_t n_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t budget,
    uint32_t compress_ratio,
    uint32_t start_pos,
    uint32_t sub_off,
    uint32_t sub_batch,
    uint32_t total_qsa_seq,
    uint32_t sliding_window,
    float eps,
    uint32_t q_norm_len,
    uint32_t has_weights_proj,
    uint32_t slot_tok_base,
    uint32_t slot_blk_base,
    uint32_t block_stride,
    uint32_t cand_stride,
    uint32_t bit_words,
    uint32_t active_stride
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    if (b >= sub_batch) return;
    uint32_t row = sub_off + b;
    uint32_t eff_len = start_pos + row + 1u;
    if (eff_len > total_qsa_seq) eff_len = total_qsa_seq;
    __shared__ float tg_ss[8];
    __shared__ uint32_t tg_meta[2];
    cg_qsa_select_tokens_impl(
        q_all, w_all, q_norm, token_keys, block_keys,
        active_idx_all, active_cnt_all, blk_scores_all, blk_order_all,
        cand_pos_all, cand_score_all, bits_all,
        b, row, eff_len, total_qsa_seq,
        (size_t)slot_tok_base, (size_t)slot_blk_base,
        n_heads, kv_heads, head_dim, budget, compress_ratio, sliding_window,
        eps, q_norm_len, has_weights_proj,
        block_stride, cand_stride, bit_words, active_stride,
        tid, tg_size, tg_ss, tg_meta);
}

__global__ void ck_qsa_select_tokens_varlen(
    float* __restrict__ q_all,
    float* __restrict__ w_all,
    const float* __restrict__ q_norm,
    const float* __restrict__ token_keys,
    const float* __restrict__ block_keys,
    uint32_t* __restrict__ active_idx_all,
    uint32_t* __restrict__ active_cnt_all,
    float* __restrict__ blk_scores_all,
    uint32_t* __restrict__ blk_order_all,
    uint32_t* __restrict__ cand_pos_all,
    float* __restrict__ cand_score_all,
    uint32_t* __restrict__ bits_all,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids,
    uint32_t n_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t budget,
    uint32_t compress_ratio,
    uint32_t sub_off,
    uint32_t sub_batch,
    uint32_t sliding_window,
    float eps,
    uint32_t q_norm_len,
    uint32_t has_weights_proj,
    uint32_t qsa_cap,
    uint32_t qsa_blk_cap,
    uint32_t block_stride,
    uint32_t cand_stride,
    uint32_t bit_words,
    uint32_t active_stride
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    if (b >= sub_batch) return;
    uint32_t row = sub_off + b;
    uint32_t q_pos = positions[row];
    uint32_t eff_len = (q_pos < qsa_cap) ? (q_pos + 1u) : qsa_cap;
    uint32_t slot = seq_ids[tok_seq[row]];
    __shared__ float tg_ss[8];
    __shared__ uint32_t tg_meta[2];
    cg_qsa_select_tokens_impl(
        q_all, w_all, q_norm, token_keys, block_keys,
        active_idx_all, active_cnt_all, blk_scores_all, blk_order_all,
        cand_pos_all, cand_score_all, bits_all,
        b, row, eff_len, eff_len,
        (size_t)slot * (size_t)qsa_cap, (size_t)slot * (size_t)qsa_blk_cap,
        n_heads, kv_heads, head_dim, budget, compress_ratio, sliding_window,
        eps, q_norm_len, has_weights_proj,
        block_stride, cand_stride, bit_words, active_stride,
        tid, tg_size, tg_ss, tg_meta);
}

__device__ __forceinline__ void cg_qsa_sparse_attn_step_kv(
    const int8_t* K_cache,
    const int8_t* V_cache,
    const __half* K_scale,
    const __half* V_scale,
    size_t gslot,
    size_t kv_dim,
    size_t k_off,
    uint32_t kv_heads,
    uint32_t kv_h,
    uint32_t head_dim,
    uint32_t elems_per_lane,
    uint32_t kv_dtype,
    float scale,
    float softcap,
    const float* q_reg,
    float* acc,
    float& m_max,
    float& l_sum,
    uint32_t lane
) {
    size_t elem_off = gslot * kv_dim + k_off;
    size_t sc_i = gslot * kv_heads + kv_h;
    float dot_val = 0.0f;
    float k_sc = 1.0f;
    if (kv_dtype == PRISM_KV_DTYPE_FP16) {
        const __half* k_vec = reinterpret_cast<const __half*>(K_cache) + elem_off;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) dot_val = fmaf(q_reg[e], __half2float(__ldg(&k_vec[d])), dot_val);
        }
    } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
        const uint8_t* k_vec = reinterpret_cast<const uint8_t*>(K_cache) + elem_off;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) dot_val = fmaf(q_reg[e], cg_fp8_e4m3_to_f32(__ldg(&k_vec[d])), dot_val);
        }
    } else {
        const int8_t* k_vec = K_cache + elem_off;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) dot_val = fmaf(q_reg[e], (float)__ldg(&k_vec[d]), dot_val);
        }
        k_sc = __half2float(__ldg(&K_scale[sc_i]));
    }
    float score = cg_warp_all_sum(dot_val) * k_sc * scale;
    if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
    float m_new = fmaxf(m_max, score);
    float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
    float beta = __expf(score - m_new);
    l_sum = l_sum * alpha + beta;
    if (kv_dtype == PRISM_KV_DTYPE_FP16) {
        const __half* v_vec = reinterpret_cast<const __half*>(V_cache) + elem_off;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) acc[e] = fmaf(beta, __half2float(__ldg(&v_vec[d])), acc[e] * alpha);
        }
    } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
        const uint8_t* v_vec = reinterpret_cast<const uint8_t*>(V_cache) + elem_off;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) acc[e] = fmaf(beta, cg_fp8_e4m3_to_f32(__ldg(&v_vec[d])), acc[e] * alpha);
        }
    } else {
        float bv = beta * __half2float(__ldg(&V_scale[sc_i]));
        const int8_t* v_vec = V_cache + elem_off;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) acc[e] = fmaf(bv, (float)__ldg(&v_vec[d]), acc[e] * alpha);
        }
    }
    m_max = m_new;
}

__device__ __forceinline__ void cg_qsa_sparse_attn_reduce_tg(
    float* tg_m,
    float* tg_l,
    float* tg_o,
    float* out_vec,
    const float* attn_sinks,
    uint32_t head,
    uint32_t has_sinks,
    uint32_t head_dim,
    uint32_t elems_per_lane,
    uint32_t warp,
    uint32_t lane,
    float m_max,
    float l_sum,
    const float* acc
) {
    if (lane == 0u) {
        tg_m[warp] = (l_sum > 0.0f) ? m_max : -1e38f;
        tg_l[warp] = l_sum;
    }
    for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        uint32_t d = lane + e * 32u;
        if (d < head_dim) tg_o[warp * 512u + d] = acc[e];
    }
    __syncthreads();

    if (warp == 0u) {
        bool v0 = (tg_l[0] > 0.0f), v1 = (tg_l[1] > 0.0f), v2 = (tg_l[2] > 0.0f), v3 = (tg_l[3] > 0.0f);
        bool any_valid = v0 || v1 || v2 || v3;
        float gm = v0 ? tg_m[0] : -1e38f;
        if (v1) gm = v0 ? fmaxf(gm, tg_m[1]) : tg_m[1];
        if (v2) gm = (v0 || v1) ? fmaxf(gm, tg_m[2]) : tg_m[2];
        if (v3) gm = (v0 || v1 || v2) ? fmaxf(gm, tg_m[3]) : tg_m[3];
        float sink = 0.0f;
        bool sink_pos_inf = false;
        if (has_sinks != 0u && attn_sinks != NULL) {
            sink = __ldg(&attn_sinks[head]);
            if (isnan(sink)) {
                sink = -1e38f;
            } else if (isinf(sink)) {
                if (sink > 0.0f) sink_pos_inf = true;
            } else if (any_valid) {
                gm = fmaxf(gm, sink);
            } else {
                gm = sink;
            }
        }
        float w0 = v0 ? __expf(tg_m[0] - gm) : 0.0f;
        float w1 = v1 ? __expf(tg_m[1] - gm) : 0.0f;
        float w2 = v2 ? __expf(tg_m[2] - gm) : 0.0f;
        float w3 = v3 ? __expf(tg_m[3] - gm) : 0.0f;
        float gl = tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3;
        if (has_sinks != 0u && attn_sinks != NULL && any_valid && !sink_pos_inf && isfinite(sink)) {
            gl += expf(sink - gm);
        }
        float inv_l = (has_sinks != 0u && sink_pos_inf)
            ? 0.0f
            : ((gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f);
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) {
                float v = tg_o[d] * w0 + tg_o[512u + d] * w1 + tg_o[1024u + d] * w2 + tg_o[1536u + d] * w3;
                out_vec[d] = v * inv_l;
            }
        }
    }
}

__global__ void ck_qsa_sparse_attn(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    float* __restrict__ Out,
    const uint32_t* __restrict__ active_idx_all,
    const uint32_t* __restrict__ active_cnt_all,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const float* __restrict__ attn_sinks,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t sub_off,
    uint32_t total_qsa_seq,
    uint32_t sliding_window,
    float scale,
    float softcap,
    uint32_t q_stride,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t kv_slot_base,
    uint32_t has_sinks,
    uint32_t active_stride
) {
    uint32_t head = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (head >= q_heads || head_dim == 0u || head_dim > 512u) return;

    uint32_t row = sub_off + b;
    uint32_t eff_len = start_pos + row + 1u;
    if (eff_len > total_qsa_seq) eff_len = total_qsa_seq;
    uint32_t start_t = (sliding_window > 0u && eff_len > sliding_window) ? (eff_len - sliding_window) : 0u;
    uint32_t cnt = active_cnt_all[b];
    bool is_dense = (cnt == 0xFFFFFFFFu);
    uint32_t iter_end = is_dense ? eff_len : cnt;
    uint32_t iter_beg = is_dense ? start_t : 0u;
    const uint32_t* row_idx = active_idx_all + (size_t)b * active_stride;

    uint32_t heads_per_kv = (kv_heads > 0u && q_heads >= kv_heads) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / heads_per_kv;
    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    const float* q_vec = Q + (size_t)row * q_row + (size_t)head * head_dim;
    float* out_vec = Out + (size_t)row * q_dim + (size_t)head * head_dim;

    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    float q_reg[16];
    uint32_t elems_per_lane = (head_dim + 31u) >> 5;
    for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        uint32_t d = lane + e * 32u;
        q_reg[e] = (d < head_dim) ? __ldg(&q_vec[d]) : 0.0f;
    }

    bool is_ring = (sliding_window > 0u && kv_cap > 0u);
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint32_t it = iter_beg + warp; it < iter_end; it += 4u) {
        uint32_t t = is_dense ? it : row_idx[it];
        uint32_t local_slot = is_ring ? (t % kv_cap) : t;
        size_t gslot = (size_t)kv_slot_base + local_slot;
        cg_qsa_sparse_attn_step_kv(
            K_cache, V_cache, K_scale, V_scale, gslot, kv_dim, k_off,
            kv_heads, kv_h, head_dim, elems_per_lane, kv_dtype,
            scale, softcap, q_reg, acc, m_max, l_sum, lane);
    }

    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 512];
    cg_qsa_sparse_attn_reduce_tg(
        tg_m, tg_l, tg_o, out_vec, attn_sinks, head, has_sinks,
        head_dim, elems_per_lane, warp, lane, m_max, l_sum, acc);
}

__global__ void ck_qsa_sparse_attn_varlen(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    float* __restrict__ Out,
    const uint32_t* __restrict__ active_idx_all,
    const uint32_t* __restrict__ active_cnt_all,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const float* __restrict__ attn_sinks,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks,
    const uint32_t* __restrict__ block_tables,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t sub_off,
    uint32_t sliding_window,
    float scale,
    float softcap,
    uint32_t q_stride,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t has_sinks,
    uint32_t active_stride,
    uint32_t paged_kv,
    uint32_t num_physical_blocks
) {
    uint32_t head = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (head >= q_heads || head_dim == 0u || head_dim > 512u) return;

    uint32_t row = sub_off + b;
    uint32_t q_pos = positions[row];
    uint32_t eff_len = q_pos + 1u;
    uint32_t start_t = (sliding_window > 0u && eff_len > sliding_window) ? (eff_len - sliding_window) : 0u;
    uint32_t cnt = active_cnt_all[b];
    bool is_dense = (cnt == 0xFFFFFFFFu);
    uint32_t iter_end = is_dense ? eff_len : cnt;
    uint32_t iter_beg = is_dense ? start_t : 0u;
    const uint32_t* row_idx = active_idx_all + (size_t)b * active_stride;

    uint32_t seq_idx = tok_seq[row];
    uint32_t slot = seq_ids[seq_idx];
    uint32_t blk_off = paged_kv ? seq_blk_off[seq_idx] : 0u;
    uint32_t n_blks = paged_kv ? seq_num_blks[seq_idx] : 0u;
    size_t kv_slot_base = (size_t)slot * (size_t)kv_cap;

    uint32_t heads_per_kv = (kv_heads > 0u && q_heads >= kv_heads) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / heads_per_kv;
    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    const float* q_vec = Q + (size_t)row * q_row + (size_t)head * head_dim;
    float* out_vec = Out + (size_t)row * q_dim + (size_t)head * head_dim;

    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    float q_reg[16];
    uint32_t elems_per_lane = (head_dim + 31u) >> 5;
    for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        uint32_t d = lane + e * 32u;
        q_reg[e] = (d < head_dim) ? __ldg(&q_vec[d]) : 0.0f;
    }

    bool is_ring = (sliding_window > 0u && kv_cap > 0u);
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint32_t it = iter_beg + warp; it < iter_end; it += 4u) {
        uint32_t t = is_dense ? it : row_idx[it];
        size_t gslot = 0u;
        if (paged_kv != 0u) {
            uint32_t lb_idx = t >> 4;
            if (lb_idx >= n_blks) continue;
            uint32_t phys_blk = __ldg(&block_tables[blk_off + lb_idx]);
            if (phys_blk == 0u || phys_blk >= num_physical_blocks) continue;
            gslot = (size_t)phys_blk * PRISM_KV_BLOCK_SIZE + (size_t)(t & 15u);
        } else {
            if (kv_cap == 0u || (!is_ring && t >= kv_cap)) continue;
            uint32_t local_slot = is_ring ? (t % kv_cap) : t;
            gslot = kv_slot_base + (size_t)local_slot;
        }
        cg_qsa_sparse_attn_step_kv(
            K_cache, V_cache, K_scale, V_scale, gslot, kv_dim, k_off,
            kv_heads, kv_h, head_dim, elems_per_lane, kv_dtype,
            scale, softcap, q_reg, acc, m_max, l_sum, lane);
    }

    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 512];
    cg_qsa_sparse_attn_reduce_tg(
        tg_m, tg_l, tg_o, out_vec, attn_sinks, head, has_sinks,
        head_dim, elems_per_lane, warp, lane, m_max, l_sum, acc);
}

#endif /* PRISM_HAL_CUDA_QSA_CUH */
