/*
 * Gated DeltaNet (GDN) & Qwen4 Hyper-Connections / PLE / Sparse MoE CUDA Kernels
 * for prism_hal_cuda_graph.cuh (sm_75..sm_120 Blackwell).
 */

#ifndef PRISM_HAL_CUDA_QWEN4_CUH
#define PRISM_HAL_CUDA_QWEN4_CUH

#include "cuda_fa2_wy_sampling.cuh"

#define CG_SLOT_GDN_QKV 4u
#define CG_SLOT_GDN_Z   5u
#define CG_SLOT_GDN_A   6u
#define CG_SLOT_GDN_B   7u
#define CG_SLOT_GDN_OUT 8u

__device__ __forceinline__ float cg_safe_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __expf(x);
    return log1pf(__expf(x));
}

/* ==================== Gated DeltaNet (GDN) Kernels ==================== */

__global__ void ck_gdn_conv1d_silu(
    float* __restrict__ qkv,
    const float* __restrict__ weight,
    float* __restrict__ conv_state,
    const uint32_t* __restrict__ step_params,
    uint32_t conv_dim,
    uint32_t conv_kernel,
    uint32_t batch_size,
    uint32_t row_stride,
    uint32_t reset_state,
    uint32_t kv_slot
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    uint32_t rst = step_params ? step_params[3] : reset_state;
    uint32_t active_slot = step_params ? step_params[4] : kv_slot;
    size_t stride = (row_stride > 0u) ? (size_t)row_stride : (size_t)conv_dim;
    const float* w = weight + (size_t)c * conv_kernel;
    if (conv_kernel <= 1u) {
        float w0 = (conv_kernel == 1u) ? w[0] : 1.0f;
        for (uint32_t b = 0u; b < batch_size; ++b) {
            size_t idx = (size_t)b * stride + c;
            qkv[idx] = cg_safe_silu(qkv[idx] * w0);
        }
        return;
    }
    if (conv_kernel > 9u) return;
    uint32_t state_len = conv_kernel - 1u;
    uint32_t sl = state_len;
    float* st = conv_state + ((size_t)active_slot * (size_t)conv_dim + (size_t)c) * (size_t)state_len;
    float s_reg[8], w_reg[9];
    for (uint32_t t = 0u; t <= sl; ++t) w_reg[t] = w[t];
    for (uint32_t t = 0u; t < sl; ++t) s_reg[t] = rst ? 0.0f : st[t];
    for (uint32_t b = 0u; b < batch_size; ++b) {
        size_t idx = (size_t)b * stride + c;
        float x_new = qkv[idx];
        float sum = x_new * w_reg[sl];
        for (uint32_t t = 0u; t < sl; ++t) sum += s_reg[t] * w_reg[t];
        for (uint32_t t = 0u; t + 1u < sl; ++t) s_reg[t] = s_reg[t + 1u];
        s_reg[sl - 1u] = x_new;
        qkv[idx] = cg_safe_silu(sum);
    }
    for (uint32_t t = 0u; t < sl; ++t) st[t] = s_reg[t];
}

__global__ void ck_gdn_recurrence(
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
    uint32_t tiled_kh,
    uint32_t kv_slot
) {
    uint32_t v_tiles = (v_head_dim + 31u) >> 5;
    uint32_t h = blockIdx.x / v_tiles;
    uint32_t tile = blockIdx.x % v_tiles;
    uint32_t lane = threadIdx.x;
    if (h >= num_v_heads || k_head_dim == 0u || k_head_dim > 512u) return;
    uint32_t rst = step_params ? step_params[3] : reset_state;
    uint32_t active_slot = step_params ? step_params[4] : kv_slot;
    float* ssm_slot = ssm_state + (size_t)active_slot * (size_t)num_v_heads * (size_t)k_head_dim * (size_t)v_head_dim;
    uint32_t v = tile * 32u + lane;
    bool valid_v = (v < v_head_dim);

    __shared__ union {
        struct {
            float q[512];
            float k[512];
        } serial;
        CgGdnWySmem wy;
    } smem;

    if (batch_size >= 8u && k_head_dim <= CG_GDN_WY_MAX_KD) {
        cg_gdn_prefill_chunk_wy_device(
            qkv, a_buf, b_buf, a_log, dt_bias, ssm_slot, out_buf, rst,
            num_k_heads, k_head_dim, num_v_heads, v_head_dim, batch_size,
            qkv_stride, ab_stride, tiled_kh, &smem.wy);
        return;
    }
    float* s_q = smem.serial.q;
    float* s_k = smem.serial.k;

    uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
    size_t key_dim = (size_t)num_k_heads * k_head_dim;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : conv_dim;
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;
    float a_log_exp = -__expf(a_log[h]);
    float dt_b = dt_bias[h];
    float* S_h = ssm_slot + (size_t)h * k_head_dim * v_head_dim;

    for (uint32_t b = 0u; b < batch_size; ++b) {
        const float* qkv_b = qkv + (size_t)b * qkv_row;
        const float* q_src = qkv_b + (size_t)kh * k_head_dim;
        const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
        const float* v_src = qkv_b + 2u * key_dim + (size_t)h * v_head_dim;
        float sq = 0.0f, sk = 0.0f;
        for (uint32_t k = lane; k < k_head_dim; k += 32u) {
            float qv = q_src[k];
            float kv = k_src[k];
            s_q[k] = qv;
            s_k[k] = kv;
            sq += qv * qv;
            sk += kv * kv;
        }
        float q_scale = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * rsqrtf((float)k_head_dim);
        float k_scale = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
        for (uint32_t k = lane; k < k_head_dim; k += 32u) {
            s_q[k] *= q_scale;
            s_k[k] *= k_scale;
        }
        __syncwarp();
        if (valid_v) {
            size_t ab_idx = (size_t)b * ab_row + h;
            float g = a_log_exp * cg_safe_softplus(a_buf[ab_idx] + dt_b);
            float decay = __expf(g);
            float beta = cg_safe_sigmoid(b_buf[ab_idx]);
            bool is_reset = (b == 0u && rst != 0u);
            float kv_mem = 0.0f;
            if (!is_reset) {
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    kv_mem += S_h[(size_t)k * v_head_dim + v] * s_k[k];
                }
                kv_mem *= decay;
            }
            float delta_v = (v_src[v] - kv_mem) * beta;
            float out_v = 0.0f;
            if (is_reset) {
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_k[k] * delta_v;
                    S_h[(size_t)k * v_head_dim + v] = s_new;
                    out_v += s_new * s_q[k];
                }
            } else {
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    size_t idx = (size_t)k * v_head_dim + v;
                    float s_new = S_h[idx] * decay + s_k[k] * delta_v;
                    S_h[idx] = s_new;
                    out_v += s_new * s_q[k];
                }
            }
            out_buf[(size_t)b * value_dim + (size_t)h * v_head_dim + v] = out_v;
        }
        __syncwarp();
    }
}

/* Single-pass Shared-Memory GDN recurrence for decode (batch_size == 1) and tiny batch (2..7)
 * when k_head_dim <= 256. Avoids the 45 KB static CgGdnWySmem union (3x higher SM occupancy)
 * and eliminates the redundant second global memory read of S_h (144 MB -> 96 MB / tok on 24L). */
__global__ void ck_gdn_recurrence_smem(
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
    uint32_t tiled_kh,
    uint32_t kv_slot
) {
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v_tiles = (v_head_dim + 31u) >> 5;
    uint32_t tile_groups = (v_tiles + warps_per_blk - 1u) / warps_per_blk;
    uint32_t h = blockIdx.x / tile_groups;
    uint32_t tile = (blockIdx.x % tile_groups) * warps_per_blk + warp;
    if (h >= num_v_heads || k_head_dim == 0u || k_head_dim > 256u) return;

    uint32_t rst = step_params ? step_params[3] : reset_state;
    uint32_t active_slot = step_params ? step_params[4] : kv_slot;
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
    float a_log_exp = -__expf(a_log[h]);
    float dt_b = dt_bias[h];
    float* S_h = ssm_state + ((size_t)active_slot * (size_t)num_v_heads + (size_t)h) * (size_t)k_head_dim * (size_t)v_head_dim;

    if (batch_size == 1u) {
        if (warp == 0u) {
            const float* q_src = qkv + (size_t)kh * k_head_dim;
            const float* k_src = qkv + key_dim + (size_t)kh * k_head_dim;
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                float qv = q_src[k];
                float kv = k_src[k];
                s_q[k] = qv;
                s_k[k] = kv;
                sq += qv * qv;
                sk += kv * kv;
            }
            float q_scale = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * rsqrtf((float)k_head_dim);
            float k_scale = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                s_q[k] *= q_scale;
                s_k[k] *= k_scale;
            }
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();

        if (valid_v) {
            const float* v_src = qkv + 2u * key_dim + (size_t)h * v_head_dim;
            float g = a_log_exp * cg_safe_softplus(a_buf[h] + dt_b);
            float decay = __expf(g);
            float beta = cg_safe_sigmoid(b_buf[h]);
            float out_v = 0.0f;
            if (rst != 0u) {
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
                kv_mem *= decay;
                float delta_v = (v_src[v] - kv_mem) * beta;
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_w[k * 32u + lane] * decay + s_k[k] * delta_v;
                    S_h[(size_t)k * v_head_dim + v] = s_new;
                    out_v += s_new * s_q[k];
                }
            }
            out_buf[(size_t)h * v_head_dim + v] = out_v;
        }
        return;
    }

    /* Small-batch path (2..7): load S_h into SMEM once, iterate tokens in SMEM, write back once */
    if (valid_v && rst == 0u) {
        for (uint32_t k = 0u; k < k_head_dim; ++k) {
            s_w[k * 32u + lane] = S_h[(size_t)k * v_head_dim + v];
        }
    }
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const float* qkv_b = qkv + (size_t)b * qkv_row;
        if (warp == 0u) {
            const float* q_src = qkv_b + (size_t)kh * k_head_dim;
            const float* k_src = qkv_b + key_dim + (size_t)kh * k_head_dim;
            float sq = 0.0f, sk = 0.0f;
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                float qv = q_src[k];
                float kv = k_src[k];
                s_q[k] = qv;
                s_k[k] = kv;
                sq += qv * qv;
                sk += kv * kv;
            }
            float q_scale = rsqrtf(cg_warp_all_sum(sq) + 1e-6f) * rsqrtf((float)k_head_dim);
            float k_scale = rsqrtf(cg_warp_all_sum(sk) + 1e-6f);
            for (uint32_t k = lane; k < k_head_dim; k += 32u) {
                s_q[k] *= q_scale;
                s_k[k] *= k_scale;
            }
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();

        if (valid_v) {
            const float* v_src = qkv_b + 2u * key_dim + (size_t)h * v_head_dim;
            size_t ab_idx = (size_t)b * ab_row + h;
            float g = a_log_exp * cg_safe_softplus(a_buf[ab_idx] + dt_b);
            float decay = __expf(g);
            float beta = cg_safe_sigmoid(b_buf[ab_idx]);
            bool is_reset = (b == 0u && rst != 0u);
            float kv_mem = 0.0f;
            if (!is_reset) {
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    kv_mem += s_w[k * 32u + lane] * s_k[k];
                }
                kv_mem *= decay;
            }
            float delta_v = (v_src[v] - kv_mem) * beta;
            float out_v = 0.0f;
            if (is_reset) {
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_k[k] * delta_v;
                    s_w[k * 32u + lane] = s_new;
                    out_v += s_new * s_q[k];
                }
            } else {
                for (uint32_t k = 0u; k < k_head_dim; ++k) {
                    float s_new = s_w[k * 32u + lane] * decay + s_k[k] * delta_v;
                    s_w[k * 32u + lane] = s_new;
                    out_v += s_new * s_q[k];
                }
            }
            out_buf[(size_t)b * value_dim + (size_t)h * v_head_dim + v] = out_v;
        }
        if (warps_per_blk > 1u) __syncthreads(); else __syncwarp();
    }
    if (valid_v) {
        for (uint32_t k = 0u; k < k_head_dim; ++k) {
            S_h[(size_t)k * v_head_dim + v] = s_w[k * 32u + lane];
        }
    }
}

__global__ void ck_gdn_gated_rmsnorm(
    float* __restrict__ out_buf,
    const float* __restrict__ z_buf,
    const float* __restrict__ norm_w,
    uint32_t num_v_heads,
    uint32_t v_head_dim,
    float eps,
    uint32_t z_stride,
    uint32_t gate_sigmoid,
    uint32_t wht_block
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (h >= num_v_heads) return;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t z_row = (z_stride > 0u) ? (size_t)z_stride : value_dim;
    float* out_h = out_buf + (size_t)b * value_dim + (size_t)h * v_head_dim;
    const float* z_h = z_buf + (size_t)b * z_row + (size_t)h * v_head_dim;
    if (v_head_dim == 128u) {
        float4* o4 = reinterpret_cast<float4*>(out_h);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        float4 ov = o4[lane];
        float ss = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
        float inv = rsqrtf(cg_warp_all_sum(ss) * (1.0f / 128.0f) + eps);
        float4 zv = ((((uintptr_t)z_h) & 15u) == 0u)
            ? reinterpret_cast<const float4*>(z_h)[lane]
            : make_float4(z_h[lane * 4u], z_h[lane * 4u + 1u], z_h[lane * 4u + 2u], z_h[lane * 4u + 3u]);
        float4 wv = w4[lane];
        float4 gv = gate_sigmoid
            ? make_float4(cg_safe_sigmoid(zv.x), cg_safe_sigmoid(zv.y), cg_safe_sigmoid(zv.z), cg_safe_sigmoid(zv.w))
            : make_float4(cg_safe_silu(zv.x), cg_safe_silu(zv.y), cg_safe_silu(zv.z), cg_safe_silu(zv.w));
        float4 v = make_float4(ov.x * inv * wv.x * gv.x, ov.y * inv * wv.y * gv.y,
                               ov.z * inv * wv.z * gv.z, ov.w * inv * wv.w * gv.w);
        if (wht_block == 128u) v = cg_wht128_reg(v, lane);
        o4[lane] = v;
        return;
    }
    float ss = 0.0f;
    for (uint32_t d = lane; d < v_head_dim; d += 32u) ss += out_h[d] * out_h[d];
    float inv = rsqrtf(cg_warp_all_sum(ss) / (float)v_head_dim + eps);
    for (uint32_t d = lane; d < v_head_dim; d += 32u) {
        float g = gate_sigmoid ? cg_safe_sigmoid(z_h[d]) : cg_safe_silu(z_h[d]);
        out_h[d] = (out_h[d] * inv * norm_w[d]) * g;
    }
}

/* ==================== Qwen4 Hyper-Connections, Router & PLE Kernels ==================== */

__global__ void ck_qwen4_embed_broadcast(
    const __half* __restrict__ embed_f16,
    float* __restrict__ hc_streams,
    uint32_t token_id,
    const uint32_t* __restrict__ step_params,
    uint32_t hidden_size,
    uint32_t hc_count,
    float embed_scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_size) return;
    uint32_t tid_val = step_params ? step_params[0] : token_id;
    float v = __half2float(__ldg(&embed_f16[(size_t)tid_val * hidden_size + i])) * embed_scale;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        hc_streams[(size_t)s * hidden_size + i] = v;
    }
}

__global__ void ck_qwen4_hc_group_norm(
    const float* __restrict__ hc_streams,
    const float* __restrict__ hc_norm,
    float* __restrict__ hc_normed,
    uint32_t hc_count,
    uint32_t hidden_size,
    float eps
) {
    uint32_t s = blockIdx.x;
    if (s >= hc_count) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    size_t base = (size_t)s * hidden_size;
    __shared__ float s_ss[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        float v = hc_streams[base + i];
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
        hc_normed[base + i] = hc_streams[base + i] * inv * hc_norm[base + i];
    }
}

__global__ void ck_qwen4_hc_down_inj(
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
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t hc_h = hc_count * hidden_size;
    uint32_t hc_h4 = hc_h >> 2;
    const float4* n4 = reinterpret_cast<const float4*>(hc_normed);
    __shared__ float s_acc[4];
    float inv_hc = 1.0f / (float)hc_count;

    if (bid < lowrank) {
        const __half2* w2 = reinterpret_cast<const __half2*>(down_f16 + (size_t)bid * hc_h);
        float acc = 0.0f;
        for (uint32_t i = tid; i < hc_h4; i += blockDim.x) {
            float4 nv = __ldg(&n4[i]);
            float2 a = __half22float2(__ldg(&w2[i * 2u]));
            float2 b = __half22float2(__ldg(&w2[i * 2u + 1u]));
            acc += nv.x * a.x + nv.y * a.y + nv.z * b.x + nv.w * b.y;
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) s_acc[warp] = acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
            hc_low[bid] = cg_safe_silu(tot * inv_hc);
        }
    } else if (has_inject) {
        uint32_t s_idx = bid - lowrank;
        if (s_idx >= hc_count) return;
        const __half2* w2 = reinterpret_cast<const __half2*>(inj_f16 + (size_t)s_idx * hc_h);
        float acc = 0.0f;
        for (uint32_t i = tid; i < hc_h4; i += blockDim.x) {
            float4 nv = __ldg(&n4[i]);
            float2 a = __half22float2(__ldg(&w2[i * 2u]));
            float2 b = __half22float2(__ldg(&w2[i * 2u + 1u]));
            acc += nv.x * a.x + nv.y * a.y + nv.z * b.x + nv.w * b.y;
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) s_acc[warp] = acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
            hc_inject[s_idx] = 2.0f * cg_safe_sigmoid(tot * inv_hc);
        }
    }
}

__global__ void ck_qwen4_hc_up_mix(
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
    __shared__ float low_s[512];
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < lowrank; i += blockDim.x) low_s[i] = hc_low[i];
    __syncthreads();
    float inv_hc = 1.0f / (float)hc_count;

    if (wht_block == 128u && (hidden_size & 127u) == 0u && hc_count == 4u && blockDim.x == 128u) {
        __shared__ float4 sg_mv[4][32];
        uint32_t s = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t d0 = blockIdx.x * 128u + lane * 4u;
        size_t base_d = (size_t)s * hidden_size + d0;
        float4 nv = *reinterpret_cast<const float4*>(hc_normed + base_d);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        const __half* u0 = up_f16 + base_d * lowrank;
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
            if (write_raw) *reinterpret_cast<float4*>(out_raw + d0) = mv;
            *reinterpret_cast<float4*>(out_wht + d0) = cg_wht128_reg(mv, lane);
        }
        return;
    }
    uint32_t d = blockIdx.x * blockDim.x + tid;
    if (d >= hidden_size) return;
    float mv = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        size_t idx = (size_t)s * hidden_size + d;
        const __half* ur = up_f16 + idx * lowrank;
        float g = 0.0f;
        for (uint32_t r = 0u; r < lowrank; ++r) g += __half2float(__ldg(&ur[r])) * low_s[r];
        mv += cg_safe_sigmoid(g) * hc_normed[idx];
    }
    mv *= inv_hc;
    if (write_raw) out_raw[d] = mv;
    out_wht[d] = mv;
}

__global__ void ck_qwen4_hc_inject(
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
    if (i >= hidden_size) return;
    float v = block_out[i] + (has_shared ? (shared_gate[0] * shared_out[i]) : 0.0f);
    for (uint32_t s = 0u; s < hc_count; ++s) {
        hc_streams[(size_t)s * hidden_size + i] += v * hc_inject[s];
    }
}

__global__ void ck_qwen4_hc_inject_and_norm(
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
    if (s >= hc_count) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    size_t base = (size_t)s * hidden_size;
    float inj_w = hc_inject[s];
    float sg_w = has_shared ? shared_gate[0] : 0.0f;
    __shared__ float s_ss[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        float bv = block_out[i] + (has_shared ? (sg_w * shared_out[i]) : 0.0f);
        float nv = hc_streams[base + i] + bv * inj_w;
        hc_streams[base + i] = nv;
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
        hc_normed[base + i] = hc_streams[base + i] * inv * next_hc_norm[base + i];
    }
}

__global__ void ck_qwen4_router_topk(
    const float* __restrict__ X,
    float* __restrict__ logits,
    const __half* __restrict__ shared_gate_w,
    uint32_t* __restrict__ out_idx,
    float* __restrict__ out_w,
    float* __restrict__ out_shared_gate,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t has_shared_gate,
    uint32_t no_norm_topk
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_dot[8];
    if (has_shared_gate) {
        float acc = 0.0f;
        for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
            acc += X[i] * __half2float(__ldg(&shared_gate_w[i]));
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) s_dot[warp] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        if (has_shared_gate) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) tot += s_dot[w];
            out_shared_gate[0] = cg_safe_sigmoid(tot);
        } else {
            out_shared_gate[0] = 1.0f;
        }
        float mx = -1e38f;
        for (uint32_t e = 0u; e < num_experts; ++e) mx = fmaxf(mx, logits[e]);
        float sum_e = 0.0f;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            logits[e] = __expf(logits[e] - mx);
            sum_e += logits[e];
        }
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0u; e < num_experts; ++e) logits[e] *= inv_s;
        float top_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = -1.0f;
            uint32_t bi = 0u;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (logits[e] > bv) { bv = logits[e]; bi = e; }
            }
            out_idx[k] = bi;
            out_w[k] = bv;
            top_sum += bv;
            logits[bi] = -2.0f;
        }
        if (no_norm_topk == 0u) {
            float inv_top = (top_sum > 1e-8f) ? (1.0f / top_sum) : 1.0f;
            for (uint32_t k = 0u; k < top_k; ++k) out_w[k] *= inv_top;
        }
    }
}

__global__ void ck_qwen4_ple_apply(
    const float* __restrict__ key_raw,
    const float* __restrict__ val_vec,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_ring,
    float* __restrict__ hc_streams,
    const uint32_t* __restrict__ step_params,
    uint32_t hc_count,
    uint32_t H,
    uint32_t K,
    uint32_t dil,
    uint32_t slen,
    uint32_t cur,
    uint32_t reset_ring_host,
    uint32_t kv_slot,
    float eps
) {
    uint32_t s = blockIdx.x;
    if (s >= hc_count || K == 0u || (K > 1u && slen == 0u)) return;
    uint32_t cur_val = step_params ? step_params[2] : cur;
    uint32_t active_slot = step_params ? step_params[4] : kv_slot;
    bool reset_ring = step_params ? (step_params[5] != 0u) : (reset_ring_host != 0u);
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t hc_h = hc_count * H;
    float* slot_ring = conv_ring + (size_t)active_slot * (size_t)slen * (size_t)hc_h;
    size_t base = (size_t)s * H;
    __shared__ float sg_a[8], sg_b[8];

    float ssk = 0.0f, ssq = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        float kv = key_raw[base + d];
        float qv = hc_streams[base + d];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = cg_warp_sum(ssk); ssq = cg_warp_sum(ssq);
    if (lane == 0u) { sg_a[warp] = ssk; sg_b[warp] = ssq; }
    __syncthreads();
    if (tid == 0u) {
        float tk = 0.0f, tq = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) { tk += sg_a[w]; tq += sg_b[w]; }
        sg_a[0] = rsqrtf(tk / (float)H + eps);
        sg_b[0] = rsqrtf(tq / (float)H + eps);
    }
    __syncthreads();
    float inv_k = sg_a[0], inv_q = sg_b[0];

    float dot_acc = 0.0f, ssv = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        float kn = key_raw[base + d] * inv_k * norm_key[base + d];
        float qn = hc_streams[base + d] * inv_q * norm_query[base + d];
        dot_acc += kn * qn;
        float vv = val_vec[d];
        ssv += vv * vv;
    }
    dot_acc = cg_warp_sum(dot_acc); ssv = cg_warp_sum(ssv);
    if (lane == 0u) { sg_a[warp] = dot_acc; sg_b[warp] = ssv; }
    __syncthreads();
    if (tid == 0u) {
        float td = 0.0f, tv = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) { td += sg_a[w]; tv += sg_b[w]; }
        float g = td * rsqrtf((float)H);
        g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
        float sig = cg_safe_sigmoid(g);
        sg_a[0] = sig;
        sg_b[0] = rsqrtf((sig * sig * tv) / (float)H + eps);
    }
    __syncthreads();
    float sig = sg_a[0], inv_g = sg_b[0];
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        size_t c = base + d;
        float gd = sig * val_vec[d];
        float gn = gd * inv_g * norm_conv[c];
        size_t w_base = c * K;
        float acc = conv_w[w_base + (K - 1u)] * gn;
        if (!reset_ring) {
            for (uint32_t tap = 0u; tap + 1u < K; ++tap) {
                uint32_t lag = (K - 1u - tap) * dil;
                uint32_t rpos = (cur_val + slen - lag) % slen;
                acc += conv_w[w_base + tap] * slot_ring[(size_t)rpos * hc_h + c];
            }
        }
        hc_streams[c] += gd + cg_safe_silu(acc);
        if (slen > 0u) {
            if (reset_ring) {
                for (uint32_t r = 0u; r < slen; ++r) {
                    slot_ring[(size_t)r * hc_h + c] = (r == cur_val) ? gn : 0.0f;
                }
            } else {
                slot_ring[(size_t)cur_val * hc_h + c] = gn;
            }
        }
    }
}

/* Multi-slot Varlen Qwen4 PLE Apply:
 * Grid = (hc_count, num_items), Block = 256.
 * When tok_indices == NULL, item is the token index directly (pure-decode fast path).
 * When tok_indices != NULL, each step slice processes at most 1 token per sequence slot
 * concurrently so conv_ring[slot] updates remain race-free and strictly causal.
 * key_tok_stride == 0 / val_tok_stride == 0 broadcasts single-token key/val;
 * otherwise reads per-token key_raw[t * key_tok_stride] and val_vec[t * val_tok_stride]. */
__global__ void ck_qwen4_ple_apply_varlen(
    const float* __restrict__ key_raw,
    const float* __restrict__ val_vec,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_ring,
    float* __restrict__ hc_streams,
    const uint32_t* __restrict__ tok_indices,
    const uint32_t* __restrict__ token_slots,
    const uint32_t* __restrict__ cur_flags,
    uint32_t key_tok_stride,
    uint32_t val_tok_stride,
    uint32_t hc_count,
    uint32_t H,
    uint32_t K,
    uint32_t dil,
    uint32_t slen,
    float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t item = blockIdx.y;
    if (s >= hc_count || K == 0u || (K > 1u && slen == 0u)) return;
    uint32_t t = tok_indices ? tok_indices[item] : item;
    uint32_t active_slot = token_slots[t];
    uint32_t packed = cur_flags[t];
    bool reset_ring = ((packed >> 31) != 0u);
    uint32_t cur_val = packed & 0x7FFFFFFFu;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t hc_h = hc_count * H;
    const float* key_t = key_raw + (size_t)t * (size_t)key_tok_stride;
    const float* val_t = val_vec + (size_t)t * (size_t)val_tok_stride;
    float* hc_t = hc_streams + (size_t)t * (size_t)hc_h;
    float* slot_ring = (slen > 0u && conv_ring != NULL)
        ? (conv_ring + (size_t)active_slot * (size_t)slen * (size_t)hc_h)
        : NULL;
    size_t base = (size_t)s * (size_t)H;
    __shared__ float sg_a[8], sg_b[8];

    float ssk = 0.0f, ssq = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        float kv = key_t[base + d];
        float qv = hc_t[base + d];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = cg_warp_sum(ssk);
    ssq = cg_warp_sum(ssq);
    if (lane == 0u) {
        sg_a[warp] = ssk;
        sg_b[warp] = ssq;
    }
    __syncthreads();
    if (tid == 0u) {
        float tk = 0.0f, tq = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) {
            tk += sg_a[w];
            tq += sg_b[w];
        }
        sg_a[0] = rsqrtf(tk / (float)H + eps);
        sg_b[0] = rsqrtf(tq / (float)H + eps);
    }
    __syncthreads();
    float inv_k = sg_a[0], inv_q = sg_b[0];

    float dot_acc = 0.0f, ssv = 0.0f;
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        float kn = key_t[base + d] * inv_k * norm_key[base + d];
        float qn = hc_t[base + d] * inv_q * norm_query[base + d];
        dot_acc += kn * qn;
        float vv = val_t[d];
        ssv += vv * vv;
    }
    dot_acc = cg_warp_sum(dot_acc);
    ssv = cg_warp_sum(ssv);
    if (lane == 0u) {
        sg_a[warp] = dot_acc;
        sg_b[warp] = ssv;
    }
    __syncthreads();
    if (tid == 0u) {
        float td = 0.0f, tv = 0.0f;
        for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) {
            td += sg_a[w];
            tv += sg_b[w];
        }
        float g = td * rsqrtf((float)H);
        g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
        float sig = cg_safe_sigmoid(g);
        sg_a[0] = sig;
        sg_b[0] = rsqrtf((sig * sig * tv) / (float)H + eps);
    }
    __syncthreads();
    float sig = sg_a[0], inv_g = sg_b[0];
    for (uint32_t d = tid; d < H; d += blockDim.x) {
        size_t c = base + d;
        float gd = sig * val_t[d];
        float gn = gd * inv_g * norm_conv[c];
        size_t w_base = c * (size_t)K;
        float acc = conv_w[w_base + (K - 1u)] * gn;
        if (!reset_ring && slot_ring != NULL) {
            for (uint32_t tap = 0u; tap + 1u < K; ++tap) {
                uint32_t lag = (K - 1u - tap) * dil;
                uint32_t rpos = (cur_val + slen - lag) % slen;
                acc += conv_w[w_base + tap] * slot_ring[(size_t)rpos * (size_t)hc_h + c];
            }
        }
        hc_t[c] += gd + cg_safe_silu(acc);
        if (slen > 0u && slot_ring != NULL) {
            if (reset_ring) {
                for (uint32_t r = 0u; r < slen; ++r) {
                    slot_ring[(size_t)r * (size_t)hc_h + c] = (r == cur_val) ? gn : 0.0f;
                }
            } else {
                slot_ring[(size_t)cur_val * (size_t)hc_h + c] = gn;
            }
        }
    }
}

/* Gather output HC stream rows [num_outputs, row_elems] from [total_tokens, row_elems]. */
__global__ void ck_qwen4_gather_hc_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint32_t* __restrict__ out_tok_idx,
    uint32_t row_elems,
    uint32_t num_outputs
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t o = blockIdx.y;
    if (d < row_elems && o < num_outputs) {
        uint32_t src_tok = out_tok_idx[o];
        dst[(size_t)o * (size_t)row_elems + (size_t)d] =
            src[(size_t)src_tok * (size_t)row_elems + (size_t)d];
    }
}

#endif /* PRISM_HAL_CUDA_QWEN4_CUH */
