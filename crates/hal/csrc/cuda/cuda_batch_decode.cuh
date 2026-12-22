#pragma once
#ifndef PRISM_HAL_CUDA_BATCH_DECODE_CUH
#define PRISM_HAL_CUDA_BATCH_DECODE_CUH

/* ==================== Multi-Slot Batched Decode Kernels (B = 1..=PRISM_MAX_KV_SLOTS) ==================== */

/* Multi-slot Q/K norm + RoPE + KV cache write.
 * Grid = (is_kv_shared ? q_heads : q_heads + kv_heads, num_tokens), Block = (32).
 * Each batch item b uses its own (positions[b], kv_slots[b]). */
__global__ void ck_rope_kv_multi_slot(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ K_cache,
    int8_t* __restrict__ V_cache,
    __half* __restrict__ K_scale,
    __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    const float* __restrict__ inv_freq_tbl,
    uint32_t inv_freq_len,
    float rope_attn_factor,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t partial_rotary_dim,
    float theta,
    float eps,
    uint32_t qk_flags,
    uint32_t q_stride,
    uint32_t kv_stride,
    uint32_t kv_cap,
    uint32_t sliding_window,
    uint32_t kv_dtype,
    uint32_t num_tokens
) {
    uint32_t head = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (b >= num_tokens) return;

    uint32_t pos = positions[b];
    uint32_t slot = kv_slots[b];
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
        uint32_t pair_stride = is_prop ? (head_dim >> 1) : half_r;
        float freq_denom = (float)(is_prop ? head_dim : rotary_dim);
        float mscale = (rope_attn_factor > 0.0f) ? rope_attn_factor : 1.0f;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            float freq = (inv_freq_tbl && i < inv_freq_len)
                ? __ldg(&inv_freq_tbl[i])
                : (1.0f / powf(theta, (float)(2u * i) / freq_denom));
            float angle = (float)pos * freq;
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
        if (kv_cap == 0u || (sliding_window == 0u && pos >= kv_cap)) return;
        uint32_t local_slot = (sliding_window > 0u) ? (pos % kv_cap) : pos;
        size_t gslot = (size_t)slot * (size_t)kv_cap + (size_t)local_slot;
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

/* Multi-slot GQA Decode Attention (INT8/FP16/FP8 + SWA + Shared-KV + Softcap + Sinks).
 * Grid = (num_q_heads, num_tokens), Block = (128) (4 warps striding KV positions 0..=positions[b]). */
template <bool HAS_SINKS>
__device__ __forceinline__ void cg_attn_decode_multi_slot_impl(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t num_tokens,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype
) {
    uint32_t head = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (head >= q_heads || b >= num_tokens || head_dim == 0u || head_dim > 512u) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t pos = positions[b];
    uint32_t seq_len = pos + 1u;
    uint32_t slot = kv_slots[b];
    uint32_t kv_start = (sliding_window > 0u && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;

    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / (heads_per_kv > 0u ? heads_per_kv : 1u);
    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    size_t kv_slot_base = (size_t)slot * (size_t)kv_cap;
    const float* q_vec = Q + (size_t)b * q_row + (size_t)head * head_dim;
    float* out_vec = Out + (size_t)b * q_dim + (size_t)head * head_dim;

    float q_reg[16];
    float o_reg[16];
    const bool vec4_ok = ((head_dim & 127u) == 0u && head_dim <= 512u);
    uint32_t n_el = (head_dim + 31u) >> 5;
    if (vec4_ok) {
        uint32_t n_v4 = head_dim >> 7;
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

    for (uint32_t t = kv_start + warp; t < seq_len; t += 4u) {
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

__global__ void ck_attn_decode_multi_slot(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t num_tokens,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype
) {
    cg_attn_decode_multi_slot_impl<false>(
        Q, K_cache, V_cache, K_scale, V_scale, positions, kv_slots, NULL, Out,
        q_heads, kv_heads, head_dim, num_tokens, sliding_window, q_stride,
        scale, softcap, kv_cap, kv_dtype);
}

__global__ void ck_attn_decode_multi_slot_sinks(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t num_tokens,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype
) {
    cg_attn_decode_multi_slot_impl<true>(
        Q, K_cache, V_cache, K_scale, V_scale, positions, kv_slots, attn_sinks, Out,
        q_heads, kv_heads, head_dim, num_tokens, sliding_window, q_stride,
        scale, softcap, kv_cap, kv_dtype);
}

/* Multi-slot GDN Conv1D + SiLU.
 * Grid = ((conv_dim + 255) / 256, num_tokens), Block = (256).
 * Each batch item b updates its own kv_slots[b] slice (resetting when positions[b] == 0). */
__global__ void ck_gdn_conv1d_silu_multi_slot(
    float* __restrict__ qkv,
    const float* __restrict__ weight,
    float* __restrict__ conv_state,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    uint32_t conv_dim,
    uint32_t conv_kernel,
    uint32_t num_tokens,
    uint32_t row_stride
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (c >= conv_dim || b >= num_tokens) return;
    size_t stride = (row_stride > 0u) ? (size_t)row_stride : (size_t)conv_dim;
    const float* w = weight + (size_t)c * conv_kernel;
    size_t idx = (size_t)b * stride + c;
    if (conv_kernel <= 1u) {
        float w0 = (conv_kernel == 1u) ? w[0] : 1.0f;
        qkv[idx] = cg_safe_silu(qkv[idx] * w0);
        return;
    }
    if (conv_kernel > 9u) return;
    uint32_t sl = conv_kernel - 1u;
    uint32_t slot = kv_slots[b];
    uint32_t rst = (positions[b] == 0u) ? 1u : 0u;
    float* st = conv_state + ((size_t)slot * (size_t)conv_dim + (size_t)c) * (size_t)sl;
    float s_reg[8];
    for (uint32_t t = 0u; t < sl; ++t) s_reg[t] = rst ? 0.0f : st[t];
    float x_new = qkv[idx];
    float sum = x_new * w[sl];
    for (uint32_t t = 0u; t < sl; ++t) sum += s_reg[t] * w[t];
    for (uint32_t t = 0u; t + 1u < sl; ++t) st[t] = s_reg[t + 1u];
    st[sl - 1u] = x_new;
    qkv[idx] = cg_safe_silu(sum);
}

/* Multi-slot GDN Recurrence (Single-pass SMEM for k_head_dim <= 256).
 * Grid = (num_v_heads * tile_groups, num_tokens), Block = (warps_per_blk * 32). */
__global__ void ck_gdn_recurrence_multi_slot(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    uint32_t num_k_heads,
    uint32_t k_head_dim,
    uint32_t num_v_heads,
    uint32_t v_head_dim,
    uint32_t num_tokens,
    uint32_t qkv_stride,
    uint32_t ab_stride,
    uint32_t tiled_kh
) {
    uint32_t b = blockIdx.y;
    if (b >= num_tokens || k_head_dim == 0u || k_head_dim > 256u) return;
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v_tiles = (v_head_dim + 31u) >> 5;
    uint32_t tile_groups = (v_tiles + warps_per_blk - 1u) / warps_per_blk;
    uint32_t h = blockIdx.x / tile_groups;
    uint32_t tile = (blockIdx.x % tile_groups) * warps_per_blk + warp;
    if (h >= num_v_heads) return;

    uint32_t slot = kv_slots[b];
    uint32_t rst = (positions[b] == 0u) ? 1u : 0u;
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
    const float* qkv_b = qkv + (size_t)b * qkv_row;
    float* S_h = ssm_state + ((size_t)slot * (size_t)num_v_heads + (size_t)h) * (size_t)k_head_dim * (size_t)v_head_dim;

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
        float a_log_exp = -__expf(a_log[h]);
        float g = a_log_exp * cg_safe_softplus(a_buf[ab_idx] + dt_bias[h]);
        float decay = __expf(g);
        float beta = cg_safe_sigmoid(b_buf[ab_idx]);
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
        out_buf[(size_t)b * value_dim + (size_t)h * v_head_dim + v] = out_v;
    }
}

/* Fallback Multi-slot GDN Recurrence for 256 < k_head_dim <= 512.
 * Grid = (num_v_heads * v_tiles, num_tokens), Block = (32). */
__global__ void ck_gdn_recurrence_multi_slot_large(
    const float* __restrict__ qkv,
    const float* __restrict__ a_buf,
    const float* __restrict__ b_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_buf,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ kv_slots,
    uint32_t num_k_heads,
    uint32_t k_head_dim,
    uint32_t num_v_heads,
    uint32_t v_head_dim,
    uint32_t num_tokens,
    uint32_t qkv_stride,
    uint32_t ab_stride,
    uint32_t tiled_kh
) {
    uint32_t b = blockIdx.y;
    if (b >= num_tokens || k_head_dim == 0u || k_head_dim > 512u) return;
    uint32_t v_tiles = (v_head_dim + 31u) >> 5;
    uint32_t h = blockIdx.x / v_tiles;
    uint32_t tile = blockIdx.x % v_tiles;
    uint32_t lane = threadIdx.x;
    if (h >= num_v_heads) return;

    uint32_t slot = kv_slots[b];
    uint32_t rst = (positions[b] == 0u) ? 1u : 0u;
    uint32_t v = tile * 32u + lane;
    bool valid_v = (v < v_head_dim);

    __shared__ float s_q[512];
    __shared__ float s_k[512];

    uint32_t heads_per_k = (num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = (tiled_kh && num_k_heads > 0u) ? (h % num_k_heads) : (h / (heads_per_k > 0u ? heads_per_k : 1u));
    size_t key_dim = (size_t)num_k_heads * k_head_dim;
    size_t value_dim = (size_t)num_v_heads * v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t qkv_row = (qkv_stride > 0u) ? (size_t)qkv_stride : conv_dim;
    size_t ab_row = (ab_stride > 0u) ? (size_t)ab_stride : (size_t)num_v_heads;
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
        float* S_h = ssm_state + ((size_t)slot * (size_t)num_v_heads + (size_t)h) * (size_t)k_head_dim * (size_t)v_head_dim;
        size_t ab_idx = (size_t)b * ab_row + h;
        float g = -__expf(a_log[h]) * cg_safe_softplus(a_buf[ab_idx] + dt_bias[h]);
        float decay = __expf(g);
        float beta = cg_safe_sigmoid(b_buf[ab_idx]);
        float kv_mem = 0.0f;
        if (rst == 0u) {
            for (uint32_t k = 0u; k < k_head_dim; ++k) {
                kv_mem += S_h[(size_t)k * v_head_dim + v] * s_k[k];
            }
            kv_mem *= decay;
        }
        float delta_v = (v_src[v] - kv_mem) * beta;
        float out_v = 0.0f;
        if (rst != 0u) {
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
}

/* ==================== Multi-Slot Batched Decode Host Orchestration ==================== */

static int cg_ensure_batch_decode_buffers(CudaGraphModel* m, uint32_t num_tokens) {
    if (!m || num_tokens == 0u || num_tokens > PRISM_MAX_KV_SLOTS) return 0;
    if (!m->d_batch_tok_ids) {
        m->d_batch_tok_ids = (uint32_t*)cg_alloc_zero((size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t));
    }
    if (!m->d_batch_positions) {
        m->d_batch_positions = (uint32_t*)cg_alloc_zero((size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t));
    }
    if (!m->d_batch_kv_slots) {
        m->d_batch_kv_slots = (uint32_t*)cg_alloc_zero((size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t));
    }
    if (!m->d_batch_tok_ids || !m->d_batch_positions || !m->d_batch_kv_slots) {
        return 0;
    }
    if (num_tokens > 1u && (!m->buf_verify_logits || m->buf_verify_logits_cap < num_tokens)) {
        size_t need_elems = (size_t)num_tokens * (size_t)m->cfg.vocab_size;
        float* n_buf = (float*)cg_alloc_zero(need_elems * sizeof(float));
        if (!n_buf) {
            (void)cudaGetLastError();
            return 0;
        }
        cudaFree(m->buf_verify_logits);
        m->buf_verify_logits = n_buf;
        m->buf_verify_logits_cap = num_tokens;
        cg_invalidate_batch_graphs(m);
        cg_invalidate_varlen_graphs(m);
    }
    if (m->cfg.ple_dim > 0u) {
        uint32_t prev_cap = m->ple_batch.cap;
        if (!cg_ple_batch_ensure(&m->ple_batch, m->stream, num_tokens, m->cfg.num_layers, m->cfg.ple_dim)) {
            return 0;
        }
        if (m->ple_batch.cap != prev_cap) {
            cg_invalidate_batch_graphs(m);
            cg_invalidate_varlen_graphs(m);
        }
    }
    return 1;
}

static void cg_encode_gdn_layer_multi_slot(
    CudaGraphModel* m,
    CudaLayerState* lb,
    const float* norm_raw,
    const float* norm_wht,
    float* out_dst,
    uint32_t num_tokens,
    uint32_t add_residual
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t nk = c.gdn_num_k_heads;
    uint32_t kd = c.gdn_k_head_dim;
    uint32_t nv = c.gdn_num_v_heads;
    uint32_t vd = c.gdn_v_head_dim;
    uint32_t key_dim = nk * kd;
    uint32_t val_dim = nv * vd;
    uint32_t conv_dim = 2u * key_dim + val_dim;
    uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;
    uint32_t tiled_kh = (c.attn_flags & 64u) ? 1u : 0u;

    uint32_t total_gdn_in = conv_dim + val_dim + 2u * nv;
    float* qkv_ptr = m->buf_gdn_qkv;
    const float* z_ptr = m->buf_gdn_z;
    const float* a_ptr = m->buf_gdn_a;
    const float* b_ptr = m->buf_gdn_b;
    uint32_t qkv_stride = 0u, z_stride = 0u, ab_stride = 0u;

    if (lb->gdn_in_fused && m->buf_gdn_in) {
        cg_launch_gemm_batch_slot(m, lb->gdn_in_fused_spec, norm_raw, norm_wht,
                                  lb->gdn_in_w, lb->gdn_in_s, NULL, m->buf_gdn_in, total_gdn_in, h, 0u, num_tokens);
        qkv_ptr = m->buf_gdn_in;
        z_ptr = m->buf_gdn_in + conv_dim;
        a_ptr = m->buf_gdn_in + conv_dim + val_dim;
        b_ptr = m->buf_gdn_in + conv_dim + val_dim + nv;
        qkv_stride = total_gdn_in;
        z_stride = total_gdn_in;
        ab_stride = total_gdn_in;
    } else {
        int ggml_q8_batch_ready = 0;
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_QKV], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_qkv_w, lb->gdn_qkv_s, NULL, m->buf_gdn_qkv, conv_dim, h, 0u, num_tokens);
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_Z], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_z_w, lb->gdn_z_s, NULL, m->buf_gdn_z, val_dim, h, 0u, num_tokens);
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_A], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_a_w, lb->gdn_a_s, NULL, m->buf_gdn_a, nv, h, 0u, num_tokens);
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_B], &ggml_q8_batch_ready, norm_raw, norm_wht,
                                     lb->gdn_b_w, lb->gdn_b_s, NULL, m->buf_gdn_b, nv, h, 0u, num_tokens);
    }

    ck_gdn_conv1d_silu_multi_slot<<<dim3((conv_dim + 255u) / 256u, num_tokens), 256, 0, m->stream>>>(
        qkv_ptr, lb->gdn_conv1d_w, lb->gdn_conv_state,
        m->d_batch_positions, m->d_batch_kv_slots,
        conv_dim, c.gdn_conv_kernel, num_tokens, qkv_stride);

    uint32_t v_tiles = (vd + 31u) >> 5;
    if (kd > 0u && kd <= 256u) {
        uint32_t warps_per_blk = (kd <= 128u && v_tiles >= 2u) ? 2u : 1u;
        uint32_t tile_groups = (v_tiles + warps_per_blk - 1u) / warps_per_blk;
        size_t smem_bytes = ((size_t)2u * kd + (size_t)warps_per_blk * kd * 32u) * sizeof(float);
        ck_gdn_recurrence_multi_slot<<<dim3(nv * tile_groups, num_tokens), warps_per_blk * 32u, smem_bytes, m->stream>>>(
            qkv_ptr, a_ptr, b_ptr,
            lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out,
            m->d_batch_positions, m->d_batch_kv_slots,
            nk, kd, nv, vd, num_tokens, qkv_stride, ab_stride, tiled_kh);
    } else {
        ck_gdn_recurrence_multi_slot_large<<<dim3(nv * v_tiles, num_tokens), 32, 0, m->stream>>>(
            qkv_ptr, a_ptr, b_ptr,
            lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out,
            m->d_batch_positions, m->d_batch_kv_slots,
            nk, kd, nv, vd, num_tokens, qkv_stride, ab_stride, tiled_kh);
    }

    uint32_t out_wht = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_GDN_OUT])
        ? cg_adaptive_wht_block(val_dim, c.wht_block_size) : 1u;
    uint32_t fused_wht = (vd == 128u && out_wht == 128u) ? 128u : 1u;
    ck_gdn_gated_rmsnorm<<<dim3(nv, num_tokens), 32, 0, m->stream>>>(
        m->buf_gdn_out, z_ptr, lb->gdn_norm_w, nv, vd, c.rms_norm_eps, z_stride, gate_sig, fused_wht);
    if (fused_wht == 1u && out_wht > 1u) {
        cg_launch_wht_inplace(m, m->buf_gdn_out, num_tokens * val_dim, out_wht);
    }
    cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_GDN_OUT], m->buf_gdn_out,
                              lb->gdn_out_w, lb->gdn_out_s, NULL, out_dst, h, val_dim, add_residual, num_tokens);
}

static int cg_encode_batch_decode_body(
    CudaGraphModel* m,
    uint32_t num_tokens,
    int use_ple,
    int use_ple_table,
    float* d_logits
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t h_wht = cg_adaptive_wht_block(h, wht);
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (cg_launch_embed_batch(m, m->d_batch_tok_ids, m->buf_x, num_tokens, 1u, emb_scale) != 0) {
        return -1;
    }

    if (use_ple && cg_encode_ple_prefill_embed(
            m, NULL, num_tokens, h_wht, m->d_batch_tok_ids, use_ple_table ? 0 : 1) != 0) {
        return -1;
    }

    CgDensePrefetchState dense_pf = { -1, 0, 0 };
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        cg_dense_prefetch_before_attn(m, l, &dense_pf);
        int is_gdn = (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN);
        int is_kv_shared = (!is_gdn && lb->kv_source_layer >= 0);
        int attn_raw = 0, attn_wht = 0, q8_ready = 0;
        const float* a_raw = NULL;
        const float* a_wht = NULL;
        cg_layer_attn_norm_needs(lb, is_kv_shared, &attn_raw, &attn_wht);
        cg_prep_norm_inputs(m, m->buf_x, lb->input_norm, h, h_wht, num_tokens, attn_raw, attn_wht, 0, &a_raw, &a_wht, &q8_ready);

        if (is_gdn) {
            if (!lb->gdn_conv_state || !lb->gdn_ssm_state || !m->buf_gdn_out ||
                (lb->gdn_in_fused ? !m->buf_gdn_in
                                  : (!m->buf_gdn_qkv || !m->buf_gdn_z || !m->buf_gdn_a || !m->buf_gdn_b))) {
                return -1;
            }
            cg_encode_gdn_layer_multi_slot(m, lb, a_raw, a_wht, m->buf_x, num_tokens, 1u);
        } else {
            uint32_t l_kv_heads = lb->num_kv_heads;
            uint32_t l_head_dim = lb->head_dim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            float* q_buf = m->buf_q;
            float* k_buf = m->buf_k;
            const float* v_buf = m->buf_v;
            uint32_t q_stride = 0u, kv_stride = 0u;

            if (!is_kv_shared && lb->qkv_fused && m->buf_qkv_all) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                cg_launch_gemm_batch_slot(m, lb->qkv_fused_spec, a_raw, a_wht,
                                          lb->qkv_w, lb->qkv_s, lb->qkv_b, m->buf_qkv_all, total_qkv, h, 0u, num_tokens);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, num_tokens), 256, 0, m->stream>>>(
                        m->buf_qkv_all, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, total_qkv, num_tokens);
                } else {
                    q_buf = m->buf_qkv_all;
                    q_stride = total_qkv;
                }
                k_buf = m->buf_qkv_all + q_out_dim;
                v_buf = m->buf_qkv_all + q_out_dim + kv_dim;
                kv_stride = total_qkv;
            } else {
                int ggml_q8_batch_ready = 0;
                float* q_dst = c.attn_output_gate ? m->buf_q_raw : m->buf_q;
                cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_Q], &ggml_q8_batch_ready, a_raw, a_wht,
                                             lb->q_w, lb->q_s, lb->q_b, q_dst, q_out_dim, h, 0u, num_tokens);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, num_tokens), 256, 0, m->stream>>>(
                        m->buf_q_raw, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, 0u, num_tokens);
                }
                if (!is_kv_shared) {
                    cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_K], &ggml_q8_batch_ready, a_raw, a_wht,
                                                 lb->k_w, lb->k_s, lb->k_b, m->buf_k, kv_dim, h, 0u, num_tokens);
                    cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_V], &ggml_q8_batch_ready, a_raw, a_wht,
                                                 lb->v_w, lb->v_s, lb->v_b, m->buf_v, kv_dim, h, 0u, num_tokens);
                }
            }

            CudaLayerState* kv_lb = is_kv_shared ? &m->layers[lb->kv_source_layer] : lb;
            uint32_t qk_flags = cg_prep_qk_norm_flags(
                m, lb, is_kv_shared, q_buf, k_buf, q_dim, kv_dim, q_stride, kv_stride, num_tokens);
            uint32_t rope_heads = is_kv_shared ? c.num_q_heads : (c.num_q_heads + l_kv_heads);
            const float* rope_tbl = NULL;
            float rope_factor = 1.0f;
            cg_layer_rope_params(m, lb, &rope_tbl, &rope_factor);
            ck_rope_kv_multi_slot<<<dim3(rope_heads, num_tokens), 32, 0, m->stream>>>(
                q_buf, k_buf, v_buf, lb->q_norm, lb->k_norm,
                kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                m->d_batch_positions, m->d_batch_kv_slots,
                rope_tbl, c.rope_inv_freq_len, rope_factor,
                c.num_q_heads, l_kv_heads, l_head_dim, lb->partial_rotary_dim, lb->rope_theta,
                c.rms_norm_eps, qk_flags, q_stride, kv_stride, kv_lb->kv_cap, lb->sliding_window,
                m->kv_cache_dtype, num_tokens);

            float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
            if (lb->attn_sinks) {
                ck_attn_decode_multi_slot_sinks<<<dim3(c.num_q_heads, num_tokens), 128, 0, m->stream>>>(
                    q_buf, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                    m->d_batch_positions, m->d_batch_kv_slots, lb->attn_sinks, m->buf_attn,
                    c.num_q_heads, l_kv_heads, l_head_dim, num_tokens, lb->sliding_window,
                    q_stride, attn_scale, c.attn_logit_softcap, kv_lb->kv_cap, m->kv_cache_dtype);
            } else {
                ck_attn_decode_multi_slot<<<dim3(c.num_q_heads, num_tokens), 128, 0, m->stream>>>(
                    q_buf, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                    m->d_batch_positions, m->d_batch_kv_slots, m->buf_attn,
                    c.num_q_heads, l_kv_heads, l_head_dim, num_tokens, lb->sliding_window,
                    q_stride, attn_scale, c.attn_logit_softcap, kv_lb->kv_cap, m->kv_cache_dtype);
            }

            uint32_t o_blk = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_O]) ? cg_adaptive_wht_block(q_dim, wht) : 1u;
            uint32_t total_q = num_tokens * q_dim;
            if (c.attn_output_gate) {
                uint32_t fused_wht = (o_blk == 128u && (total_q & 127u) == 0u) ? 128u : 1u;
                if (fused_wht == 128u) {
                    ck_mul_sigmoid_wht<<<total_q / 128u, 32, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, total_q, 128u);
                } else {
                    ck_mul_sigmoid_wht<<<(total_q + 255u) / 256u, 256, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, total_q, 1u);
                    cg_launch_wht_inplace(m, m->buf_attn, total_q, o_blk);
                }
            } else {
                cg_launch_wht_inplace(m, m->buf_attn, total_q, o_blk);
            }

            if (lb->attn_post_norm) {
                cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_norm, h, q_dim, 0u, num_tokens);
                ck_rmsnorm_add_residual<<<num_tokens, 256, 0, m->stream>>>(m->buf_norm, lb->attn_post_norm, m->buf_x, h, c.rms_norm_eps, 1.0f, 1u);
            } else {
                cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_x, h, q_dim, 1u, num_tokens);
            }
        }

        int has_layer_ple = (use_ple && lb->has_ple_weights && c.ple_dim > 0u);
        if (cg_encode_mlp_and_moe(m, l, num_tokens, h_wht, has_layer_ple ? 1.0f : lb->layer_scalar, 0, &dense_pf) != 0) {
            return -1;
        }
        if (has_layer_ple && cg_encode_ple_layer_batch(m, lb, l, num_tokens, h_wht) != 0) {
            return -1;
        }
    }

    int has_sep_lm = cg_has_separate_lm_head(m);
    uint32_t lm_wht = (has_sep_lm && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, wht) : 1u;
    ck_rmsnorm_wht<<<num_tokens, 256, 0, m->stream>>>(m->buf_x, m->final_norm, m->buf_norm, h, c.rms_norm_eps, lm_wht);
    cg_launch_lm_head_batch(m, m->buf_norm, d_logits, num_tokens);

    if (c.final_logit_softcap > 0.0f) {
        uint32_t total_v = num_tokens * c.vocab_size;
        ck_softcap_f32<<<(total_v + 255u) / 256u, 256, 0, m->stream>>>(d_logits, total_v, c.final_logit_softcap);
    }

    for (uint32_t b = 0u; b < num_tokens; ++b) {
        const float* row_logits = d_logits + (size_t)b * (size_t)c.vocab_size;
        if (m->buf_argmax_pv && m->buf_argmax_pi && c.vocab_size >= 16384u) {
            ck_argmax_stage1<<<64, 256, 0, m->stream>>>(row_logits, m->buf_argmax_pv, m->buf_argmax_pi, c.vocab_size);
            ck_argmax_stage2<<<1, 32, 0, m->stream>>>(m->buf_argmax_pv, m->buf_argmax_pi, m->buf_argmax + b, 64u);
        } else {
            ck_argmax_f32<<<1, 256, 0, m->stream>>>(row_logits, m->buf_argmax + b, c.vocab_size);
        }
    }
    return 0;
}

static int32_t cg_forward_batch_tokens(
    PrismMetalGraphHandle handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint32_t* kv_slots,
    uint32_t num_tokens,
    const float* ple_tok_batch_opt,
    const PrismMetalSampleParams* sample_params_opt,
    float* out_logits_opt,
    uint32_t* out_tokens
) {
    if (handle == 0u || !token_ids || !positions || !kv_slots || !out_tokens ||
        num_tokens == 0u || num_tokens > PRISM_MAX_KV_SLOTS) {
        return -1;
    }
    if (sample_params_opt != NULL) {
        for (uint32_t b = 0u; b < num_tokens; ++b) {
            const PrismMetalSampleParams* sp = &sample_params_opt[b];
            if ((sp->history_len > 0u && !sp->history_tokens) ||
                (sp->vocab_bitmask_words > 0u && !sp->vocab_bitmask) ||
                !isfinite(sp->temperature) || sp->temperature < 0.0f ||
                !isfinite(sp->top_p) || !isfinite(sp->min_p) ||
                !isfinite(sp->repetition_penalty) || !isfinite(sp->frequency_penalty)) {
                return -1;
            }
        }
    }

    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);

    /* Unsupported architecture/feature gate: return -2 so caller falls back cleanly to B=1 decode. */
    if (m->q4_attached || m->cfg.qwen4_hc_count > 0u || m->has_qsa ||
        m->has_ext_tiered_moe || m->has_dense_on_host_pageable) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }

    PrismMetalModelConfig c = m->cfg;
    int use_ple = (c.ple_dim > 0u);
    int use_ple_table = (use_ple && ple_tok_batch_opt == NULL && m->d_ple_table != NULL);
    if (use_ple && ((!ple_tok_batch_opt && !use_ple_table) || !m->ple_model_proj_w || !m->ple_proj_norm)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    uint32_t slot_mask = 0u;
    uint32_t max_pos = 0u;
    for (uint32_t b = 0u; b < num_tokens; ++b) {
        uint32_t sl = kv_slots[b];
        if (sl >= m->kv_slot_count || sl >= PRISM_MAX_KV_SLOTS) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        uint32_t bit = 1u << sl;
        if ((slot_mask & bit) != 0u) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        slot_mask |= bit;
        if (positions[b] >= c.max_seq_len || token_ids[b] >= c.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        if (positions[b] > max_pos) {
            max_pos = positions[b];
        }
    }

    if (!cg_ensure_kv_capacity(m, max_pos + 1u, 0) ||
        !cg_ensure_batch_decode_buffers(m, num_tokens)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    m->shadow_captured = 0;

    size_t meta_bytes = (size_t)num_tokens * sizeof(uint32_t);
    const uint32_t* src_tok = token_ids;
    const uint32_t* src_pos = positions;
    const uint32_t* src_sl = kv_slots;
    if (m->h_batch_meta_pinned) {
        uint32_t* hp_tok = m->h_batch_meta_pinned;
        uint32_t* hp_pos = hp_tok + PRISM_MAX_KV_SLOTS;
        uint32_t* hp_sl = hp_pos + PRISM_MAX_KV_SLOTS;
        memcpy(hp_tok, token_ids, meta_bytes);
        memcpy(hp_pos, positions, meta_bytes);
        memcpy(hp_sl, kv_slots, meta_bytes);
        src_tok = hp_tok;
        src_pos = hp_pos;
        src_sl = hp_sl;
    }
    if (cudaMemcpyAsync(m->d_batch_tok_ids, src_tok, meta_bytes, cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
        cudaMemcpyAsync(m->d_batch_positions, src_pos, meta_bytes, cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
        cudaMemcpyAsync(m->d_batch_kv_slots, src_sl, meta_bytes, cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    if (use_ple && !use_ple_table) {
        if (!cg_ple_batch_upload(&m->ple_batch, m->stream, ple_tok_batch_opt, num_tokens, c.num_layers, c.ple_dim)) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }

    float* d_logits = (num_tokens == 1u) ? m->buf_logits : m->buf_verify_logits;
    uint32_t cur_kv_cap = 0u;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        if (m->layers[l].kv_cap > cur_kv_cap) cur_kv_cap = m->layers[l].kv_cap;
    }
    int can_capture_graph = (
        num_tokens >= 2u && num_tokens <= PRISM_MAX_KV_SLOTS &&
        !m->has_ext_tiered_moe && !m->has_qsa && !m->has_dense_on_host && !m->has_dense_on_host_pageable &&
        !m->has_host_moe_layers &&
        (c.moe_num_experts == 0u || num_tokens < 8u)
    );

    int exec_rc = 0;
    if (can_capture_graph) {
        if (m->batch_graph_exec[num_tokens] &&
            (m->batch_graph_kv_cap[num_tokens] != cur_kv_cap ||
             m->batch_graph_use_ple_table[num_tokens] != (uint8_t)use_ple_table)) {
            cudaGraphExecDestroy(m->batch_graph_exec[num_tokens]);
            m->batch_graph_exec[num_tokens] = NULL;
            m->batch_graph_kv_cap[num_tokens] = 0u;
            m->batch_graph_capture_disabled[num_tokens] = 0;
        }
        if (!m->batch_graph_exec[num_tokens] && !m->batch_graph_capture_disabled[num_tokens]) {
            ensure_cublaslt_loaded();
            cudaGraph_t graph = NULL;
            m->capturing_graph = 1;
            cudaError_t cap_err = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                int body_rc = cg_encode_batch_decode_body(m, num_tokens, use_ple, use_ple_table, d_logits);
                cap_err = cudaStreamEndCapture(m->stream, &graph);
                m->capturing_graph = 0;
                if (body_rc != 0) {
                    if (graph) cudaGraphDestroy(graph);
                    m->batch_graph_capture_disabled[num_tokens] = 1;
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                if (cap_err == cudaSuccess && graph) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                    cap_err = cudaGraphInstantiate(&m->batch_graph_exec[num_tokens], graph, 0);
#else
                    cap_err = cudaGraphInstantiate(&m->batch_graph_exec[num_tokens], graph, NULL, NULL, 0);
#endif
                    cudaGraphDestroy(graph);
                }
            } else {
                m->capturing_graph = 0;
            }
            if (cap_err == cudaSuccess && m->batch_graph_exec[num_tokens]) {
                m->batch_graph_kv_cap[num_tokens] = cur_kv_cap;
                m->batch_graph_use_ple_table[num_tokens] = (uint8_t)use_ple_table;
            } else {
                m->batch_graph_capture_disabled[num_tokens] = 1;
                (void)cudaGetLastError();
            }
        }
        if (m->batch_graph_exec[num_tokens]) {
            exec_rc = (cudaGraphLaunch(m->batch_graph_exec[num_tokens], m->stream) == cudaSuccess) ? 0 : -1;
        } else {
            exec_rc = cg_encode_batch_decode_body(m, num_tokens, use_ple, use_ple_table, d_logits);
        }
    } else {
        exec_rc = cg_encode_batch_decode_body(m, num_tokens, use_ple, use_ple_table, d_logits);
    }

    if (exec_rc != 0) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && out_logits_opt != NULL) {
        err = cudaMemcpyAsync(
            out_logits_opt, d_logits, (size_t)num_tokens * (size_t)c.vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, m->stream);
    }
    if (err != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    if (sample_params_opt != NULL) {
        for (uint32_t b = 0u; b < num_tokens; ++b) {
            const float* row_logits = d_logits + (size_t)b * (size_t)c.vocab_size;
            if (cg_sample_logits_fused_exec(
                    m->stream, row_logits, reinterpret_cast<const uint32_t*>(m->dummy_bias),
                    c.vocab_size, &sample_params_opt[b], &out_tokens[b], NULL) != 0) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
        }
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return 0;
    }

    uint32_t* argmax_dst = m->h_batch_argmax_pinned ? m->h_batch_argmax_pinned : out_tokens;
    err = cudaMemcpyAsync(argmax_dst, m->buf_argmax, (size_t)num_tokens * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, m->stream);
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(m->stream);
    }
    if (err == cudaSuccess && argmax_dst != out_tokens) {
        memcpy(out_tokens, argmax_dst, (size_t)num_tokens * sizeof(uint32_t));
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

#endif /* PRISM_HAL_CUDA_BATCH_DECODE_CUH */
