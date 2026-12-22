#ifndef PRISM_HAL_CUDA_ATTN_CUH
#define PRISM_HAL_CUDA_ATTN_CUH

#include "cuda_fa2_wy_sampling.cuh"

#ifndef PRISM_METAL_PARTIAL_ROTARY_NOPE
#define PRISM_METAL_PARTIAL_ROTARY_NOPE 0xFFFFFFFEu
#endif

__device__ __forceinline__ float4 cg_fp8_u32_to_f4(uint32_t w4) {
    float2 p0 = __half22float2(cg_fp8_pair_to_f16x2((uint16_t)(w4 & 0xFFFFu)));
    float2 p1 = __half22float2(cg_fp8_pair_to_f16x2((uint16_t)(w4 >> 16)));
    return make_float4(p0.x, p0.y, p1.x, p1.y);
}

__device__ __forceinline__ float4 cg_fp16_u2_to_f4(uint2 v) {
    __half2 h2[2];
    memcpy(h2, &v, sizeof(h2));
    float2 p0 = __half22float2(h2[0]);
    float2 p1 = __half22float2(h2[1]);
    return make_float4(p0.x, p0.y, p1.x, p1.y);
}

__global__ void ck_split_q_gate(
    const float* __restrict__ q_raw,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t raw_row_stride,
    uint32_t batch_size
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t q_dim = num_q_heads * head_dim;
    if (gid >= q_dim || b >= batch_size) return;
    uint32_t h = gid / head_dim;
    uint32_t d = gid % head_dim;
    size_t raw_stride = (raw_row_stride > 0u) ? (size_t)raw_row_stride : (size_t)(q_dim * 2u);
    size_t src = (size_t)b * raw_stride + (size_t)h * (size_t)(head_dim * 2u) + d;
    size_t dst = (size_t)b * q_dim + gid;
    q_out[dst] = q_raw[src];
    gate_out[dst] = q_raw[src + head_dim];
}

__global__ void ck_rmsnorm_strided_inplace(
    float* __restrict__ x_all,
    const float* __restrict__ w,
    uint32_t n,
    uint32_t stride,
    float eps
) {
    uint32_t b = blockIdx.x;
    size_t row_stride = (stride > 0u) ? (size_t)stride : (size_t)n;
    float* x = x_all + (size_t)b * row_stride;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_partial[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = cg_warp_sum(ss);
    if (lane == 0u) s_partial[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_partial[lane] : 0.0f;
        float tot = cg_warp_sum(v);
        if (lane == 0u) s_partial[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv_rms = s_partial[0];
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        x[i] = x[i] * inv_rms * __ldg(&w[i]);
    }
}

__global__ void ck_rope_kv_append(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ K_cache,
    int8_t* __restrict__ V_cache,
    __half* __restrict__ K_scale,
    __half* __restrict__ V_scale,
    const uint32_t* __restrict__ pos_buf,
    const uint32_t* __restrict__ step_params,
    const float* __restrict__ inv_freq_tbl,
    uint32_t inv_freq_len,
    float rope_attn_factor,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t partial_rotary_dim,
    uint32_t base_pos,
    float theta,
    float eps,
    uint32_t qk_flags,
    uint32_t q_stride,
    uint32_t kv_stride,
    uint32_t use_pos_buf,
    uint32_t kv_cap,
    uint32_t sliding_window,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    uint32_t head = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t actual_base = step_params ? step_params[1] : base_pos;
    uint32_t kv_pos = actual_base + b;
    uint32_t rope_pos = (use_pos_buf && pos_buf != NULL) ? pos_buf[b] : kv_pos;
    bool is_q = (head < q_heads);
    uint32_t idx = is_q ? head : (head - q_heads);
    if (!is_q && idx >= kv_heads) return;

    size_t q_dim = (size_t)q_heads * head_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_row = (kv_stride > 0u) ? (size_t)kv_stride : kv_dim;
    float* vec = is_q ? (Q + (size_t)b * q_row + (size_t)idx * head_dim)
                      : (K + (size_t)b * kv_row + (size_t)idx * head_dim);

    bool do_norm = is_q ? ((qk_flags & 1u) != 0u) : ((qk_flags & 2u) != 0u);
    if (do_norm) {
        const float* nw = is_q ? q_norm : k_norm;
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float v = vec[d];
            ss += v * v;
        }
        float inv = rsqrtf(cg_warp_all_sum(ss) / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vec[d] = vec[d] * inv * nw[d];
        }
    }

    bool is_nope = (partial_rotary_dim == PRISM_METAL_PARTIAL_ROTARY_NOPE) || ((qk_flags & 32u) != 0u);
    if (!is_nope) {
        uint32_t rotary_dim = (partial_rotary_dim > 0u && partial_rotary_dim < head_dim) ? partial_rotary_dim : head_dim;
        uint32_t half_r = rotary_dim >> 1;
        bool is_prop = (qk_flags & 8u) != 0u;
        bool is_interleaved = (qk_flags & 16u) != 0u;
        bool use_mrope = (mrope_s0 > 0u || mrope_s1 > 0u);
        uint32_t pair_stride = is_prop ? (head_dim >> 1) : half_r;
        float freq_denom = (float)(is_prop ? head_dim : rotary_dim);
        float mscale = (rope_attn_factor > 0.0f) ? rope_attn_factor : 1.0f;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            uint32_t eff_pos = use_mrope
                ? ((i < mrope_s0) ? mrope_t : ((i < mrope_s0 + mrope_s1) ? mrope_h : mrope_w))
                : rope_pos;
            float freq = (inv_freq_tbl && i < inv_freq_len)
                ? __ldg(&inv_freq_tbl[i])
                : (1.0f / powf(theta, (float)(2u * i) / freq_denom));
            float angle = (float)eff_pos * freq;
            float s, c;
            __sincosf(angle, &s, &c);
            c *= mscale;
            s *= mscale;
            uint32_t idx0 = is_interleaved ? (2u * i) : i;
            uint32_t idx1 = is_interleaved ? (2u * i + 1u) : (i + pair_stride);
            float x0 = vec[idx0];
            float x1 = vec[idx1];
            vec[idx0] = x0 * c - x1 * s;
            vec[idx1] = x0 * s + x1 * c;
        }
    }
    __syncwarp();

    if (!is_q) {
        if (kv_cap == 0u || (sliding_window == 0u && kv_pos >= kv_cap)) return;
        uint32_t active_slot = step_params ? step_params[4] : kv_slot;
        uint32_t local_slot = (sliding_window > 0u) ? (kv_pos % kv_cap) : kv_pos;
        size_t gslot = (size_t)active_slot * (size_t)kv_cap + (size_t)local_slot;
        size_t dst_off = gslot * kv_dim + (size_t)idx * head_dim;
        size_t sc_off = gslot * kv_heads + idx;
        const float* v_vec = V + (size_t)b * kv_row + (size_t)idx * head_dim;
        float v_inv = 1.0f;
        if ((qk_flags & 4u) != 0u) {
            float vss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                float vv = v_vec[d];
                vss += vv * vv;
            }
            v_inv = rsqrtf(cg_warp_all_sum(vss) / (float)head_dim + eps);
        }
        if (kv_dtype == PRISM_KV_DTYPE_FP16) {
            __half* k_h = reinterpret_cast<__half*>(K_cache) + dst_off;
            __half* v_h = reinterpret_cast<__half*>(V_cache) + dst_off;
            if ((head_dim & 1u) == 0u && (((uintptr_t)k_h) & 3u) == 0u && (((uintptr_t)v_h) & 3u) == 0u) {
                __half2* k_h2 = reinterpret_cast<__half2*>(k_h);
                __half2* v_h2 = reinterpret_cast<__half2*>(v_h);
                uint32_t hd2 = head_dim >> 1;
                for (uint32_t d2 = lane; d2 < hd2; d2 += 32u) {
                    uint32_t d = d2 << 1;
                    k_h2[d2] = __floats2half2_rn(vec[d], vec[d + 1u]);
                    v_h2[d2] = __floats2half2_rn(v_vec[d] * v_inv, v_vec[d + 1u] * v_inv);
                }
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    k_h[d] = __float2half(vec[d]);
                    v_h[d] = __float2half(v_vec[d] * v_inv);
                }
            }
        } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
            uint8_t* k_u = reinterpret_cast<uint8_t*>(K_cache) + dst_off;
            uint8_t* v_u = reinterpret_cast<uint8_t*>(V_cache) + dst_off;
            if ((head_dim & 1u) == 0u && (((uintptr_t)k_u) & 1u) == 0u && (((uintptr_t)v_u) & 1u) == 0u) {
                uint16_t* k_u16 = reinterpret_cast<uint16_t*>(k_u);
                uint16_t* v_u16 = reinterpret_cast<uint16_t*>(v_u);
                uint32_t hd2 = head_dim >> 1;
                for (uint32_t d2 = lane; d2 < hd2; d2 += 32u) {
                    uint32_t d = d2 << 1;
                    k_u16[d2] = cg_f32_to_fp8x2_e4m3(vec[d], vec[d + 1u]);
                    v_u16[d2] = cg_f32_to_fp8x2_e4m3(v_vec[d] * v_inv, v_vec[d + 1u] * v_inv);
                }
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    k_u[d] = cg_f32_to_fp8_e4m3_sw(vec[d]);
                    v_u[d] = cg_f32_to_fp8_e4m3_sw(v_vec[d] * v_inv);
                }
            }
        } else {
            float amax_k = 0.0f, amax_v = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                amax_k = fmaxf(amax_k, fabsf(vec[d]));
                amax_v = fmaxf(amax_v, fabsf(v_vec[d] * v_inv));
            }
            float sk = fmaxf(cg_warp_all_max(amax_k) / 127.0f, 1e-8f);
            float sv = fmaxf(cg_warp_all_max(amax_v) / 127.0f, 1e-8f);
            float inv_sk = 1.0f / sk;
            float inv_sv = 1.0f / sv;
            if (lane == 0u) {
                K_scale[sc_off] = __float2half(sk);
                V_scale[sc_off] = __float2half(sv);
            }
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                K_cache[dst_off + d] = (int8_t)rintf(fminf(fmaxf(vec[d] * inv_sk, -127.0f), 127.0f));
                V_cache[dst_off + d] = (int8_t)rintf(fminf(fmaxf(v_vec[d] * v_inv * inv_sv, -127.0f), 127.0f));
            }
        }
    }
}

/* Split-K FlashDecoding Stage 1 (INT8/FP16/FP8 + multi-slot + step_params for CUDA Graph): Grid=(q_heads, num_splits), Block=(32) */
__global__ void ck_flash_decode_split(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const uint32_t* __restrict__ step_params,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t seq_len_in,
    uint32_t sliding_window,
    float scale,
    float softcap,
    uint32_t q_stride,
    uint32_t kv_cap,
    uint32_t num_splits,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    (void)q_stride;
    uint32_t head = blockIdx.x;
    uint32_t sp = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (head >= q_heads || sp >= num_splits || head_dim == 0u || head_dim > 512u) return;

    uint32_t seq_len = step_params ? (step_params[1] + 1u) : seq_len_in;
    uint32_t active_slot = step_params ? step_params[4] : kv_slot;
    size_t kv_slot_base = (size_t)active_slot * (size_t)kv_cap;
    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / (heads_per_kv > 0u ? heads_per_kv : 1u);
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    const float* q_vec = Q + (size_t)head * head_dim;

    uint32_t start_t = (sliding_window > 0u && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
    uint32_t span = seq_len - start_t;
    uint32_t chunk = (span + num_splits - 1u) / num_splits;
    uint32_t t0 = start_t + sp * chunk;
    uint32_t t1 = min(seq_len, t0 + chunk);

    if (t0 >= t1) {
        if (lane == 0u) {
            size_t ml_idx = (size_t)head * num_splits + sp;
            partial_m[ml_idx] = -1e38f;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    bool is_ring = (sliding_window > 0u && kv_cap > 0u);
    float m_max = -1e38f;
    float l_sum = 0.0f;
    size_t po_base = ((size_t)head * num_splits + sp) * head_dim;

    if ((head_dim & 127u) == 0u && head_dim <= 512u) {
        uint32_t q4_n = head_dim >> 7;
        float4 q4[4];
        float4 o4[4];
        const float4* q_vec4 = reinterpret_cast<const float4*>(q_vec);
        for (uint32_t e = 0u; e < q4_n; ++e) {
            q4[e] = __ldg(&q_vec4[lane + e * 32u]);
            o4[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (uint32_t t = t0; t < t1; ++t) {
            uint32_t local_slot = is_ring ? (t % kv_cap) : t;
            size_t gslot = kv_slot_base + (size_t)local_slot;
            size_t elem_off = gslot * kv_dim + k_off;
            size_t sc_i = gslot * kv_heads + kv_h;
            float ks = 1.0f;
            float vs = 1.0f;
            float dot = 0.0f;
            if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                const uint2* k2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(K_cache) + elem_off);
                for (uint32_t e = 0u; e < q4_n; ++e) {
                    float4 kf = cg_fp16_u2_to_f4(__ldg(&k2[lane + e * 32u]));
                    dot = fmaf(q4[e].x, kf.x, dot);
                    dot = fmaf(q4[e].y, kf.y, dot);
                    dot = fmaf(q4[e].z, kf.z, dot);
                    dot = fmaf(q4[e].w, kf.w, dot);
                }
            } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                const uint32_t* k32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_cache) + elem_off);
                for (uint32_t e = 0u; e < q4_n; ++e) {
                    dot += cg_fp8_u32_dot_f4(__ldg(&k32[lane + e * 32u]), q4[e]);
                }
            } else {
                const char4* k4 = reinterpret_cast<const char4*>(K_cache + elem_off);
                ks = __half2float(__ldg(&K_scale[sc_i]));
                vs = __half2float(__ldg(&V_scale[sc_i]));
                for (uint32_t e = 0u; e < q4_n; ++e) {
                    char4 kv = __ldg(&k4[lane + e * 32u]);
                    dot += q4[e].x * (float)kv.x + q4[e].y * (float)kv.y + q4[e].z * (float)kv.z + q4[e].w * (float)kv.w;
                }
            }
            float score = cg_warp_all_sum(dot) * ks * scale;
            if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
            float m_new = fmaxf(m_max, score);
            float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
            float p_val = __expf(score - m_new);
            if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                const uint2* v2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(V_cache) + elem_off);
                for (uint32_t e = 0u; e < q4_n; ++e) {
                    float4 vf = cg_fp16_u2_to_f4(__ldg(&v2[lane + e * 32u]));
                    o4[e].x = fmaf(p_val, vf.x, o4[e].x * alpha);
                    o4[e].y = fmaf(p_val, vf.y, o4[e].y * alpha);
                    o4[e].z = fmaf(p_val, vf.z, o4[e].z * alpha);
                    o4[e].w = fmaf(p_val, vf.w, o4[e].w * alpha);
                }
            } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                const uint32_t* v32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache) + elem_off);
                for (uint32_t e = 0u; e < q4_n; ++e) {
                    float4 vf = cg_fp8_u32_to_f4(__ldg(&v32[lane + e * 32u]));
                    o4[e].x = fmaf(p_val, vf.x, o4[e].x * alpha);
                    o4[e].y = fmaf(p_val, vf.y, o4[e].y * alpha);
                    o4[e].z = fmaf(p_val, vf.z, o4[e].z * alpha);
                    o4[e].w = fmaf(p_val, vf.w, o4[e].w * alpha);
                }
            } else {
                const char4* v4 = reinterpret_cast<const char4*>(V_cache + elem_off);
                float pvs = p_val * vs;
                for (uint32_t e = 0u; e < q4_n; ++e) {
                    char4 vv = __ldg(&v4[lane + e * 32u]);
                    o4[e].x = o4[e].x * alpha + pvs * (float)vv.x;
                    o4[e].y = o4[e].y * alpha + pvs * (float)vv.y;
                    o4[e].z = o4[e].z * alpha + pvs * (float)vv.z;
                    o4[e].w = o4[e].w * alpha + pvs * (float)vv.w;
                }
            }
            l_sum = l_sum * alpha + p_val;
            m_max = m_new;
        }
        float4* po4 = reinterpret_cast<float4*>(partial_o + po_base);
        for (uint32_t e = 0u; e < q4_n; ++e) po4[lane + e * 32u] = o4[e];
    } else {
        float q_reg[16];
        float o_reg[16];
        uint32_t n_el = (head_dim + 31u) >> 5;
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            q_reg[e] = (d < head_dim) ? q_vec[d] : 0.0f;
            o_reg[e] = 0.0f;
        }
        for (uint32_t t = t0; t < t1; ++t) {
            uint32_t local_slot = is_ring ? (t % kv_cap) : t;
            size_t gslot = kv_slot_base + (size_t)local_slot;
            size_t elem_off = gslot * kv_dim + k_off;
            size_t sc_i = gslot * kv_heads + kv_h;
            float ks = 1.0f;
            float vs = 1.0f;
            float dot = 0.0f;
            if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                const __half* k_ptr = reinterpret_cast<const __half*>(K_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * __half2float(__ldg(&k_ptr[d]));
                }
            } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(K_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * cg_fp8_e4m3_to_f32(__ldg(&k_ptr[d]));
                }
            } else {
                const int8_t* k_ptr = K_cache + elem_off;
                ks = __half2float(__ldg(&K_scale[sc_i]));
                vs = __half2float(__ldg(&V_scale[sc_i]));
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * (float)k_ptr[d];
                }
            }
            float score = cg_warp_all_sum(dot) * ks * scale;
            if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
            float m_new = fmaxf(m_max, score);
            float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
            float p_val = __expf(score - m_new);
            if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                const __half* v_ptr = reinterpret_cast<const __half*>(V_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + p_val * __half2float(__ldg(&v_ptr[d]));
                }
            } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                const uint8_t* v_ptr = reinterpret_cast<const uint8_t*>(V_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + p_val * cg_fp8_e4m3_to_f32(__ldg(&v_ptr[d]));
                }
            } else {
                const int8_t* v_ptr = V_cache + elem_off;
                float pv_scale = p_val * vs;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + pv_scale * (float)v_ptr[d];
                }
            }
            l_sum = l_sum * alpha + p_val;
            m_max = m_new;
        }
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) partial_o[po_base + d] = o_reg[e];
        }
    }
    if (lane == 0u) {
        size_t ml_idx = (size_t)head * num_splits + sp;
        partial_m[ml_idx] = (l_sum > 0.0f) ? m_max : -1e38f;
        partial_l[ml_idx] = l_sum;
    }
}

/* GQA-Grouped Split-K FlashDecoding Stage 1 (INT8/FP16/FP8 + multi-slot): Grid=(kv_heads, num_splits), Block=(32, heads_per_kv), <= 16.2 KB smem */
__global__ __launch_bounds__(512) void ck_flash_decode_split_gqa(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const uint32_t* __restrict__ step_params,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t seq_len_in,
    uint32_t sliding_window,
    float scale,
    float softcap,
    uint32_t q_stride,
    uint32_t kv_cap,
    uint32_t num_splits,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    (void)q_stride;
    uint32_t kv_h = blockIdx.x;
    uint32_t sp = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t gqa_w = threadIdx.y;
    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    if (kv_h >= kv_heads || gqa_w >= heads_per_kv || sp >= num_splits || head_dim == 0u || head_dim > 512u) return;
    uint32_t head = kv_h * heads_per_kv + gqa_w;
    if (head >= q_heads) return;

    uint32_t seq_len = step_params ? (step_params[1] + 1u) : seq_len_in;
    uint32_t active_slot = step_params ? step_params[4] : kv_slot;
    size_t kv_slot_base = (size_t)active_slot * (size_t)kv_cap;
    uint32_t start_t = (sliding_window > 0u && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
    uint32_t span = seq_len - start_t;
    uint32_t chunk = (span + num_splits - 1u) / num_splits;
    uint32_t t0 = start_t + sp * chunk;
    uint32_t t1 = min(seq_len, t0 + chunk);

    if (t0 >= t1) {
        if (lane == 0u) {
            size_t ml_idx = (size_t)head * num_splits + sp;
            partial_m[ml_idx] = -1e38f;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) int8_t s_K[16u * 512u];
    __shared__ __align__(16) int8_t s_V[16u * 512u];
    __shared__ float s_Ks[16];
    __shared__ float s_Vs[16];

    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    const float* q_vec = Q + (size_t)head * head_dim;
    bool is_ring = (sliding_window > 0u && kv_cap > 0u);
    float m_max = -1e38f;
    float l_sum = 0.0f;
    size_t po_base = ((size_t)head * num_splits + sp) * head_dim;

    bool vec4_ok = ((head_dim & 127u) == 0u);
    uint32_t q4_n = head_dim >> 7;
    uint32_t n_el = (head_dim + 31u) >> 5;
    float4 q4[4];
    float4 o4[4];
    float q_reg[16];
    float o_reg[16];

    if (vec4_ok) {
        const float4* q_vec4 = reinterpret_cast<const float4*>(q_vec);
        for (uint32_t e = 0u; e < q4_n; ++e) {
            q4[e] = __ldg(&q_vec4[lane + e * 32u]);
            o4[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            q_reg[e] = (d < head_dim) ? __ldg(&q_vec[d]) : 0.0f;
            o_reg[e] = 0.0f;
        }
    }

    uint32_t tid = gqa_w * 32u + lane;
    uint32_t tile_cap = (kv_dtype == PRISM_KV_DTYPE_FP16 && head_dim > 256u) ? 8u : 16u;
    uint32_t row_bytes_smem = (tile_cap == 8u) ? 1024u : 512u;
    size_t elem_bytes = (kv_dtype == PRISM_KV_DTYPE_FP16) ? 2u : 1u;
    size_t row_elem_bytes = (size_t)head_dim * elem_bytes;
    bool copy_c4 = ((row_elem_bytes & 3u) == 0u);
    uint32_t copy_w4 = (uint32_t)(row_elem_bytes >> 2);

    for (uint32_t t_base = t0; t_base < t1; t_base += tile_cap) {
        uint32_t tile_n = min(tile_cap, t1 - t_base);
        if (kv_dtype == PRISM_KV_DTYPE_INT8 && tid < tile_n) {
            uint32_t t = t_base + tid;
            uint32_t local_slot = is_ring ? (t % kv_cap) : t;
            size_t sc_i = (kv_slot_base + (size_t)local_slot) * kv_heads + kv_h;
            s_Ks[tid] = __half2float(__ldg(&K_scale[sc_i]));
            s_Vs[tid] = __half2float(__ldg(&V_scale[sc_i]));
        }
        if (copy_c4) {
            for (uint32_t ti = gqa_w; ti < tile_n; ti += heads_per_kv) {
                uint32_t t = t_base + ti;
                uint32_t local_slot = is_ring ? (t % kv_cap) : t;
                size_t base_byte_off = ((kv_slot_base + (size_t)local_slot) * kv_dim + k_off) * elem_bytes;
                const char4* gk4 = reinterpret_cast<const char4*>(K_cache + base_byte_off);
                const char4* gv4 = reinterpret_cast<const char4*>(V_cache + base_byte_off);
                char4* sk4 = reinterpret_cast<char4*>(s_K + ti * row_bytes_smem);
                char4* sv4 = reinterpret_cast<char4*>(s_V + ti * row_bytes_smem);
                for (uint32_t d4 = lane; d4 < copy_w4; d4 += 32u) {
                    sk4[d4] = __ldg(&gk4[d4]);
                    sv4[d4] = __ldg(&gv4[d4]);
                }
            }
        } else {
            for (uint32_t ti = gqa_w; ti < tile_n; ti += heads_per_kv) {
                uint32_t t = t_base + ti;
                uint32_t local_slot = is_ring ? (t % kv_cap) : t;
                size_t base_byte_off = ((kv_slot_base + (size_t)local_slot) * kv_dim + k_off) * elem_bytes;
                const int8_t* gk = K_cache + base_byte_off;
                const int8_t* gv = V_cache + base_byte_off;
                int8_t* sk = s_K + ti * row_bytes_smem;
                int8_t* sv = s_V + ti * row_bytes_smem;
                for (size_t d = lane; d < row_elem_bytes; d += 32u) {
                    sk[d] = __ldg(&gk[d]);
                    sv[d] = __ldg(&gv[d]);
                }
            }
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_n; ++ti) {
            float ks = (kv_dtype == PRISM_KV_DTYPE_INT8) ? s_Ks[ti] : 1.0f;
            float vs = (kv_dtype == PRISM_KV_DTYPE_INT8) ? s_Vs[ti] : 1.0f;
            const int8_t* sk_row = s_K + ti * row_bytes_smem;
            const int8_t* sv_row = s_V + ti * row_bytes_smem;
            if (vec4_ok) {
                float dot = 0.0f;
                if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                    const uint2* k2 = reinterpret_cast<const uint2*>(sk_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        float4 kf = cg_fp16_u2_to_f4(k2[lane + e * 32u]);
                        dot = fmaf(q4[e].x, kf.x, dot);
                        dot = fmaf(q4[e].y, kf.y, dot);
                        dot = fmaf(q4[e].z, kf.z, dot);
                        dot = fmaf(q4[e].w, kf.w, dot);
                    }
                } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(sk_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        dot += cg_fp8_u32_dot_f4(k32[lane + e * 32u], q4[e]);
                    }
                } else {
                    const char4* k4 = reinterpret_cast<const char4*>(sk_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        char4 kv = k4[lane + e * 32u];
                        dot = fmaf(q4[e].x, (float)kv.x, dot);
                        dot = fmaf(q4[e].y, (float)kv.y, dot);
                        dot = fmaf(q4[e].z, (float)kv.z, dot);
                        dot = fmaf(q4[e].w, (float)kv.w, dot);
                    }
                }
                float score = cg_warp_all_sum(dot) * ks * scale;
                if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
                float m_new = fmaxf(m_max, score);
                float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
                float p_val = __expf(score - m_new);
                if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                    const uint2* v2 = reinterpret_cast<const uint2*>(sv_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        float4 vf = cg_fp16_u2_to_f4(v2[lane + e * 32u]);
                        o4[e].x = fmaf(p_val, vf.x, o4[e].x * alpha);
                        o4[e].y = fmaf(p_val, vf.y, o4[e].y * alpha);
                        o4[e].z = fmaf(p_val, vf.z, o4[e].z * alpha);
                        o4[e].w = fmaf(p_val, vf.w, o4[e].w * alpha);
                    }
                } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(sv_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        float4 vf = cg_fp8_u32_to_f4(v32[lane + e * 32u]);
                        o4[e].x = fmaf(p_val, vf.x, o4[e].x * alpha);
                        o4[e].y = fmaf(p_val, vf.y, o4[e].y * alpha);
                        o4[e].z = fmaf(p_val, vf.z, o4[e].z * alpha);
                        o4[e].w = fmaf(p_val, vf.w, o4[e].w * alpha);
                    }
                } else {
                    const char4* v4 = reinterpret_cast<const char4*>(sv_row);
                    float pvs = p_val * vs;
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        char4 vv = v4[lane + e * 32u];
                        o4[e].x = fmaf(pvs, (float)vv.x, o4[e].x * alpha);
                        o4[e].y = fmaf(pvs, (float)vv.y, o4[e].y * alpha);
                        o4[e].z = fmaf(pvs, (float)vv.z, o4[e].z * alpha);
                        o4[e].w = fmaf(pvs, (float)vv.w, o4[e].w * alpha);
                    }
                }
                l_sum = l_sum * alpha + p_val;
                m_max = m_new;
            } else {
                float dot = 0.0f;
                if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                    const __half* kp = reinterpret_cast<const __half*>(sk_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + e * 32u;
                        if (d < head_dim) dot = fmaf(q_reg[e], __half2float(kp[d]), dot);
                    }
                } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(sk_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + e * 32u;
                        if (d < head_dim) dot = fmaf(q_reg[e], cg_fp8_e4m3_to_f32(kp[d]), dot);
                    }
                } else {
                    const int8_t* kp = sk_row;
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + e * 32u;
                        if (d < head_dim) dot = fmaf(q_reg[e], (float)kp[d], dot);
                    }
                }
                float score = cg_warp_all_sum(dot) * ks * scale;
                if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
                float m_new = fmaxf(m_max, score);
                float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
                float p_val = __expf(score - m_new);
                if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                    const __half* vp = reinterpret_cast<const __half*>(sv_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + e * 32u;
                        if (d < head_dim) o_reg[e] = fmaf(p_val, __half2float(vp[d]), o_reg[e] * alpha);
                    }
                } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                    const uint8_t* vp = reinterpret_cast<const uint8_t*>(sv_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + e * 32u;
                        if (d < head_dim) o_reg[e] = fmaf(p_val, cg_fp8_e4m3_to_f32(vp[d]), o_reg[e] * alpha);
                    }
                } else {
                    const int8_t* vp = sv_row;
                    float pv_scale = p_val * vs;
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + e * 32u;
                        if (d < head_dim) o_reg[e] = fmaf(pv_scale, (float)vp[d], o_reg[e] * alpha);
                    }
                }
                l_sum = l_sum * alpha + p_val;
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (vec4_ok) {
        float4* po4 = reinterpret_cast<float4*>(partial_o + po_base);
        for (uint32_t e = 0u; e < q4_n; ++e) po4[lane + e * 32u] = o4[e];
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) partial_o[po_base + d] = o_reg[e];
        }
    }
    if (lane == 0u) {
        size_t ml_idx = (size_t)head * num_splits + sp;
        partial_m[ml_idx] = (l_sum > 0.0f) ? m_max : -1e38f;
        partial_l[ml_idx] = l_sum;
    }
}

/* Split-K FlashDecoding Stage 2 Reduce: Grid=(q_heads), Block=(32) */
template <bool HAS_SINKS>
__device__ __forceinline__ void cg_flash_decode_reduce_impl(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t num_splits
) {
    uint32_t head = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (head >= q_heads) return;

    float m_global = -1e38f;
    bool any_valid = false;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        float l = partial_l[(size_t)head * num_splits + sp];
        if (l > 0.0f) {
            float pm = partial_m[(size_t)head * num_splits + sp];
            m_global = any_valid ? fmaxf(m_global, pm) : pm;
            any_valid = true;
        }
    }
    float sink = 0.0f;
    bool sink_pos_inf = false;
    if (HAS_SINKS) {
        sink = __ldg(&attn_sinks[head]);
        if (isnan(sink)) {
            sink = -1e38f;
        } else if (isinf(sink)) {
            if (sink > 0.0f) sink_pos_inf = true;
        } else if (any_valid) {
            m_global = fmaxf(m_global, sink);
        } else {
            m_global = sink;
        }
    }
    float l_global = (HAS_SINKS && any_valid && !sink_pos_inf && isfinite(sink))
        ? expf(sink - m_global)
        : 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        float l = partial_l[(size_t)head * num_splits + sp];
        if (l > 0.0f) {
            float m = partial_m[(size_t)head * num_splits + sp];
            l_global += l * __expf(m - m_global);
        }
    }
    float inv_l = (HAS_SINKS && sink_pos_inf)
        ? 0.0f
        : ((l_global > 0.0f && isfinite(l_global)) ? (1.0f / l_global) : 0.0f);
    float* dst = out + (size_t)head * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            float l = partial_l[(size_t)head * num_splits + sp];
            if (l > 0.0f) {
                float w = __expf(partial_m[(size_t)head * num_splits + sp] - m_global);
                acc += partial_o[((size_t)head * num_splits + sp) * head_dim + d] * w;
            }
        }
        dst[d] = acc * inv_l;
    }
}

__global__ void ck_flash_decode_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t num_splits
) {
    cg_flash_decode_reduce_impl<false>(
        partial_o, partial_m, partial_l, NULL, out, q_heads, head_dim, num_splits);
}

__global__ void ck_flash_decode_reduce_sinks(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t num_splits
) {
    cg_flash_decode_reduce_impl<true>(
        partial_o, partial_m, partial_l, attn_sinks, out, q_heads, head_dim, num_splits);
}

/* Batched Causal + Block-Diagonal Reranker + Tree-Mask GQA Attention (INT8/FP16/FP8 + multi-slot): Grid=(q_heads, batch_size), Block=(128) */
template <bool HAS_SINKS>
__device__ __forceinline__ void cg_gqa_prefill_attn_impl(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ doc_starts,
    const uint64_t* __restrict__ tree_masks,
    const uint32_t* __restrict__ tree_positions,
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
    uint32_t rerank_mode,
    uint32_t tree_base_pos,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    uint32_t head = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (head >= q_heads || b >= batch_size || head_dim == 0u || head_dim > 512u) return;
    if (batch_size >= 16u && head_dim <= 256u && tree_masks == NULL && (rerank_mode == 0u || doc_starts != NULL)) {
        __shared__ __half s_fa2_q_f16[CG_FA2_BM * CG_FA2_STRIDE];
        __shared__ __half s_fa2_kv_f16[CG_FA2_BN * CG_FA2_STRIDE];
        __shared__ float s_fa2_s_f32[CG_FA2_BM * CG_FA2_BN];
        __shared__ float s_fa2_ks[CG_FA2_BN];
        __shared__ float s_fa2_vs[CG_FA2_BN];
        __shared__ uint32_t s_fa2_doc_starts[CG_FA2_BM];
        if ((b & 15u) != 0u) return;
        if (rerank_mode != 0u) {
            cg_gqa_prefill_attn_tiled_fa2_impl<HAS_SINKS, true>(
                Q, K_cache, V_cache, K_scale, V_scale, doc_starts, attn_sinks, Out,
                q_heads, kv_heads, head_dim, start_pos, batch_size, prefix_len, sliding_window,
                q_stride, scale, softcap, kv_cap, kv_dtype, kv_slot, b,
                s_fa2_q_f16, s_fa2_kv_f16, s_fa2_s_f32, s_fa2_ks, s_fa2_vs, s_fa2_doc_starts);
        } else {
            cg_gqa_prefill_attn_tiled_fa2_impl<HAS_SINKS, false>(
                Q, K_cache, V_cache, K_scale, V_scale, NULL, attn_sinks, Out,
                q_heads, kv_heads, head_dim, start_pos, batch_size, 0u, sliding_window,
                q_stride, scale, softcap, kv_cap, kv_dtype, kv_slot, b,
                s_fa2_q_f16, s_fa2_kv_f16, s_fa2_s_f32, s_fa2_ks, s_fa2_vs, NULL);
        }
        return;
    }
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / (heads_per_kv > 0u ? heads_per_kv : 1u);
    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    size_t kv_slot_base = (size_t)kv_slot * (size_t)kv_cap;
    const float* q_vec = Q + (size_t)b * q_row + (size_t)head * head_dim;
    float* out_vec = Out + (size_t)b * q_dim + (size_t)head * head_dim;

    bool is_tree = (tree_masks != NULL);
    uint64_t tmask = is_tree ? tree_masks[b] : 0ULL;
    uint32_t q_pos = is_tree ? (tree_positions ? tree_positions[b] : (tree_base_pos + b)) : 0u;
    uint32_t q_slot = start_pos + b;
    uint32_t kv_end = is_tree ? (tree_base_pos + batch_size) : (q_slot + 1u);
    uint32_t kv_start = 0u;
    if (is_tree) {
        if (sliding_window > 0u && q_pos >= sliding_window) {
            uint32_t win_start = q_pos + 1u - sliding_window;
            kv_start = (win_start < tree_base_pos) ? win_start : tree_base_pos;
        }
    } else if (!rerank_mode && sliding_window > 0u && kv_end > sliding_window) {
        kv_start = kv_end - sliding_window;
    }
    uint32_t my_doc_start = (!is_tree && rerank_mode) ? doc_starts[b] : 0u;
    if (!is_tree && rerank_mode && prefix_len == 0u) {
        kv_start = my_doc_start;
        if (sliding_window > 0u && kv_end > my_doc_start + sliding_window) {
            kv_start = kv_end - sliding_window;
        }
    }

    float q_reg[16];
    float o_reg[16];
    const bool vec4_ok = ((head_dim & 127u) == 0u && head_dim <= 512u);
    uint32_t n_el = (head_dim + 31u) >> 5;
    if (vec4_ok) {
        uint32_t n_v4 = head_dim >> 7; /* head_dim / (32 * 4) */
        for (uint32_t v = 0u; v < n_v4; ++v) {
            uint32_t d4 = (v * 32u + lane) << 2;
            float4 qv = *reinterpret_cast<const float4*>(q_vec + d4);
            q_reg[v * 4u + 0u] = qv.x;
            q_reg[v * 4u + 1u] = qv.y;
            q_reg[v * 4u + 2u] = qv.z;
            q_reg[v * 4u + 3u] = qv.w;
            o_reg[v * 4u + 0u] = 0.0f;
            o_reg[v * 4u + 1u] = 0.0f;
            o_reg[v * 4u + 2u] = 0.0f;
            o_reg[v * 4u + 3u] = 0.0f;
        }
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            q_reg[e] = (d < head_dim) ? q_vec[d] : 0.0f;
            o_reg[e] = 0.0f;
        }
    }
    bool is_ring = (sliding_window > 0u && kv_cap > 0u);
    float m_max = -1e38f;
    float l_sum = 0.0f;

    for (uint32_t t = kv_start + warp; t < kv_end; t += 4u) {
        if (is_tree) {
            if (t >= tree_base_pos) {
                uint32_t j = t - tree_base_pos;
                if (j >= 64u || ((tmask >> j) & 1ULL) == 0ULL) continue;
                if (sliding_window > 0u && tree_positions && q_pos >= sliding_window && tree_positions[j] <= q_pos - sliding_window) continue;
            }
        } else if (rerank_mode) {
            if (t >= prefix_len && t < my_doc_start) continue;
            if (sliding_window > 0u) {
                uint32_t log_q = prefix_len + (q_slot - my_doc_start);
                uint32_t log_k = (t < prefix_len) ? t : (prefix_len + (t - my_doc_start));
                if (log_q >= log_k + sliding_window) continue;
            }
        }
        uint32_t local_slot = is_ring ? (t % kv_cap) : t;
        size_t gslot = kv_slot_base + (size_t)local_slot;
        size_t elem_off = gslot * kv_dim + k_off;
        size_t sc_i = gslot * kv_heads + kv_h;
        float ks = 1.0f;
        float vs = 1.0f;
        float dot = 0.0f;

        if (kv_dtype == PRISM_KV_DTYPE_FP16) {
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const uint2* k2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(K_cache) + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    float4 kf = cg_fp16_u2_to_f4(__ldg(&k2[v * 32u + lane]));
                    dot = fmaf(q_reg[v * 4u + 0u], kf.x, dot);
                    dot = fmaf(q_reg[v * 4u + 1u], kf.y, dot);
                    dot = fmaf(q_reg[v * 4u + 2u], kf.z, dot);
                    dot = fmaf(q_reg[v * 4u + 3u], kf.w, dot);
                }
            } else {
                const __half* k_ptr = reinterpret_cast<const __half*>(K_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * __half2float(__ldg(&k_ptr[d]));
                }
            }
        } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const uint32_t* k32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_cache) + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    float4 qv = make_float4(
                        q_reg[v * 4u + 0u], q_reg[v * 4u + 1u], q_reg[v * 4u + 2u], q_reg[v * 4u + 3u]);
                    dot += cg_fp8_u32_dot_f4(__ldg(&k32[v * 32u + lane]), qv);
                }
            } else {
                const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(K_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * cg_fp8_e4m3_to_f32(__ldg(&k_ptr[d]));
                }
            }
        } else {
            const int8_t* k_ptr = K_cache + elem_off;
            ks = __half2float(__ldg(&K_scale[sc_i]));
            vs = __half2float(__ldg(&V_scale[sc_i]));
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const char4* k4 = reinterpret_cast<const char4*>(k_ptr);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    char4 kv = __ldg(&k4[v * 32u + lane]);
                    dot = fmaf(q_reg[v * 4u + 0u], (float)kv.x, dot);
                    dot = fmaf(q_reg[v * 4u + 1u], (float)kv.y, dot);
                    dot = fmaf(q_reg[v * 4u + 2u], (float)kv.z, dot);
                    dot = fmaf(q_reg[v * 4u + 3u], (float)kv.w, dot);
                }
            } else {
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * (float)k_ptr[d];
                }
            }
        }

        float score = cg_warp_all_sum(dot) * ks * scale;
        if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
        float m_new = fmaxf(m_max, score);
        float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
        float p_val = __expf(score - m_new);

        if (kv_dtype == PRISM_KV_DTYPE_FP16) {
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const uint2* v2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(V_cache) + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    float4 vf = cg_fp16_u2_to_f4(__ldg(&v2[v * 32u + lane]));
                    o_reg[v * 4u + 0u] = fmaf(p_val, vf.x, o_reg[v * 4u + 0u] * alpha);
                    o_reg[v * 4u + 1u] = fmaf(p_val, vf.y, o_reg[v * 4u + 1u] * alpha);
                    o_reg[v * 4u + 2u] = fmaf(p_val, vf.z, o_reg[v * 4u + 2u] * alpha);
                    o_reg[v * 4u + 3u] = fmaf(p_val, vf.w, o_reg[v * 4u + 3u] * alpha);
                }
            } else {
                const __half* v_ptr = reinterpret_cast<const __half*>(V_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + p_val * __half2float(__ldg(&v_ptr[d]));
                }
            }
        } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const uint32_t* v32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache) + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    float4 vf = cg_fp8_u32_to_f4(__ldg(&v32[v * 32u + lane]));
                    o_reg[v * 4u + 0u] = fmaf(p_val, vf.x, o_reg[v * 4u + 0u] * alpha);
                    o_reg[v * 4u + 1u] = fmaf(p_val, vf.y, o_reg[v * 4u + 1u] * alpha);
                    o_reg[v * 4u + 2u] = fmaf(p_val, vf.z, o_reg[v * 4u + 2u] * alpha);
                    o_reg[v * 4u + 3u] = fmaf(p_val, vf.w, o_reg[v * 4u + 3u] * alpha);
                }
            } else {
                const uint8_t* v_ptr = reinterpret_cast<const uint8_t*>(V_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + p_val * cg_fp8_e4m3_to_f32(__ldg(&v_ptr[d]));
                }
            }
        } else {
            const int8_t* v_ptr = V_cache + elem_off;
            float pv_scale = p_val * vs;
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const char4* v4 = reinterpret_cast<const char4*>(v_ptr);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    char4 vv = __ldg(&v4[v * 32u + lane]);
                    o_reg[v * 4u + 0u] = fmaf(pv_scale, (float)vv.x, o_reg[v * 4u + 0u] * alpha);
                    o_reg[v * 4u + 1u] = fmaf(pv_scale, (float)vv.y, o_reg[v * 4u + 1u] * alpha);
                    o_reg[v * 4u + 2u] = fmaf(pv_scale, (float)vv.z, o_reg[v * 4u + 2u] * alpha);
                    o_reg[v * 4u + 3u] = fmaf(pv_scale, (float)vv.w, o_reg[v * 4u + 3u] * alpha);
                }
            } else {
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + pv_scale * (float)v_ptr[d];
                }
            }
        }
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 512];
    if (lane == 0u) {
        s_m[warp] = (l_sum > 0.0f) ? m_max : -1e38f;
        s_l[warp] = l_sum;
    }
    if (vec4_ok) {
        uint32_t n_v4 = head_dim >> 7;
        for (uint32_t v = 0u; v < n_v4; ++v) {
            uint32_t d4 = (v * 32u + lane) << 2;
            s_o[warp * 512u + d4 + 0u] = o_reg[v * 4u + 0u];
            s_o[warp * 512u + d4 + 1u] = o_reg[v * 4u + 1u];
            s_o[warp * 512u + d4 + 2u] = o_reg[v * 4u + 2u];
            s_o[warp * 512u + d4 + 3u] = o_reg[v * 4u + 3u];
        }
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            if (d < head_dim) s_o[warp * 512u + d] = o_reg[e];
        }
    }
    __syncthreads();

    if (warp == 0u) {
        bool v0 = (s_l[0] > 0.0f);
        bool v1 = (s_l[1] > 0.0f);
        bool v2 = (s_l[2] > 0.0f);
        bool v3 = (s_l[3] > 0.0f);
        bool any_valid = (v0 || v1 || v2 || v3);
        float mg = v0 ? s_m[0] : -1e38f;
        if (v1) mg = v0 ? fmaxf(mg, s_m[1]) : s_m[1];
        if (v2) mg = (v0 || v1) ? fmaxf(mg, s_m[2]) : s_m[2];
        if (v3) mg = (v0 || v1 || v2) ? fmaxf(mg, s_m[3]) : s_m[3];
        float sink = 0.0f;
        bool sink_pos_inf = false;
        if (HAS_SINKS) {
            sink = __ldg(&attn_sinks[head]);
            if (isnan(sink)) {
                sink = -1e38f;
            } else if (isinf(sink)) {
                if (sink > 0.0f) sink_pos_inf = true;
            } else if (any_valid) {
                mg = fmaxf(mg, sink);
            } else {
                mg = sink;
            }
        }
        float w0 = v0 ? __expf(s_m[0] - mg) : 0.0f;
        float w1 = v1 ? __expf(s_m[1] - mg) : 0.0f;
        float w2 = v2 ? __expf(s_m[2] - mg) : 0.0f;
        float w3 = v3 ? __expf(s_m[3] - mg) : 0.0f;
        float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        if (HAS_SINKS && any_valid && !sink_pos_inf && isfinite(sink)) {
            lg += expf(sink - mg);
        }
        float inv_lg = (HAS_SINKS && sink_pos_inf)
            ? 0.0f
            : ((lg > 0.0f && isfinite(lg)) ? (1.0f / lg) : 0.0f);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float v = s_o[d] * w0 + s_o[512u + d] * w1 + s_o[1024u + d] * w2 + s_o[1536u + d] * w3;
            out_vec[d] = v * inv_lg;
        }
    }
}

__global__ void ck_gqa_prefill_attn(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ doc_starts,
    const uint64_t* __restrict__ tree_masks,
    const uint32_t* __restrict__ tree_positions,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t batch_size,
    uint32_t prefix_len,
    uint32_t sliding_window,
    uint32_t q_stride,
    uint32_t rerank_mode,
    uint32_t tree_base_pos,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    cg_gqa_prefill_attn_impl<false>(
        Q, K_cache, V_cache, K_scale, V_scale, doc_starts, tree_masks, tree_positions, NULL, Out,
        q_heads, kv_heads, head_dim, start_pos, batch_size, prefix_len,
        sliding_window, q_stride, rerank_mode, tree_base_pos, scale, softcap, kv_cap, kv_dtype, kv_slot);
}

__global__ void ck_gqa_prefill_attn_sinks(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ doc_starts,
    const uint64_t* __restrict__ tree_masks,
    const uint32_t* __restrict__ tree_positions,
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
    uint32_t rerank_mode,
    uint32_t tree_base_pos,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t kv_slot
) {
    cg_gqa_prefill_attn_impl<true>(
        Q, K_cache, V_cache, K_scale, V_scale, doc_starts, tree_masks, tree_positions, attn_sinks, Out,
        q_heads, kv_heads, head_dim, start_pos, batch_size, prefix_len,
        sliding_window, q_stride, rerank_mode, tree_base_pos, scale, softcap, kv_cap, kv_dtype, kv_slot);
}


#endif /* PRISM_HAL_CUDA_ATTN_CUH */
