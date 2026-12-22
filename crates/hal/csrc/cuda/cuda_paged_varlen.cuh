#pragma once
#ifndef PRISM_HAL_CUDA_PAGED_VARLEN_CUH
#define PRISM_HAL_CUDA_PAGED_VARLEN_CUH

/*
 * Phase 2 PagedAttention Physical Block Pool & Varlen Kernels (block_size = 16).
 * Block 0 is permanently zero-padded. Supports INT8+scale / FP16 / FP8, SWA,
 * kv_source_layer, CoW shared prefix blocks, causal masking, softcap, and sinks.
 */

__global__ void ck_rope_kv_paged_varlen(
    float* __restrict__ Q, float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ K_cache, int8_t* __restrict__ V_cache,
    __half* __restrict__ K_scale, __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids, const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks, const uint32_t* __restrict__ block_tables,
    const float* __restrict__ inv_freq_tbl, uint32_t inv_freq_len, float rope_attn_factor,
    uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t partial_rotary_dim,
    float theta, float eps, uint32_t qk_flags, uint32_t q_stride, uint32_t kv_stride,
    uint32_t kv_cap, uint32_t sliding_window, uint32_t kv_dtype,
    uint32_t paged_kv, uint32_t num_physical_blocks, uint32_t total_tokens
) {
    uint32_t head = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (t >= total_tokens) return;
    bool is_q = (head < q_heads);
    uint32_t idx = is_q ? head : (head - q_heads);
    if (!is_q && idx >= kv_heads) return;

    uint32_t pos = positions[t], seq_idx = tok_seq[t];
    size_t q_dim = (size_t)q_heads * head_dim, kv_dim = (size_t)kv_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_row = (kv_stride > 0u) ? (size_t)kv_stride : kv_dim;
    float* vec = is_q ? (Q + (size_t)t * q_row + (size_t)idx * head_dim)
                      : (K + (size_t)t * kv_row + (size_t)idx * head_dim);

    if (is_q ? ((qk_flags & 1u) != 0u) : ((qk_flags & 2u) != 0u)) {
        const float* nw = is_q ? q_norm : k_norm;
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) { float v = vec[d]; ss += v * v; }
        float inv = rsqrtf(cg_warp_all_sum(ss) / (float)head_dim + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) vec[d] = vec[d] * inv * nw[d];
    }

    bool is_nope = (partial_rotary_dim == PRISM_METAL_PARTIAL_ROTARY_NOPE) || ((qk_flags & 32u) != 0u);
    if (!is_nope) {
        uint32_t rotary_dim = (partial_rotary_dim > 0u && partial_rotary_dim < head_dim) ? partial_rotary_dim : head_dim;
        uint32_t half_r = rotary_dim >> 1;
        bool is_prop = (qk_flags & 8u) != 0u, is_interleaved = (qk_flags & 16u) != 0u;
        uint32_t pair_stride = is_prop ? (head_dim >> 1) : half_r;
        float freq_denom = (float)(is_prop ? head_dim : rotary_dim);
        float mscale = (rope_attn_factor > 0.0f) ? rope_attn_factor : 1.0f;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            float freq = (inv_freq_tbl && i < inv_freq_len)
                ? __ldg(&inv_freq_tbl[i]) : (1.0f / powf(theta, (float)(2u * i) / freq_denom));
            float s, c;
            __sincosf((float)pos * freq, &s, &c);
            c *= mscale; s *= mscale;
            uint32_t i0 = is_interleaved ? (2u * i) : i;
            uint32_t i1 = is_interleaved ? (2u * i + 1u) : (i + pair_stride);
            float x0 = vec[i0], x1 = vec[i1];
            vec[i0] = x0 * c - x1 * s;
            vec[i1] = x0 * s + x1 * c;
        }
    }
    __syncwarp();
    if (is_q) return;

    size_t gslot = 0u;
    if (paged_kv != 0u) {
        uint32_t log_blk = pos >> 4;
        if (log_blk >= seq_num_blks[seq_idx]) return;
        uint32_t phys_blk = block_tables[seq_blk_off[seq_idx] + log_blk];
        if (phys_blk == 0u || phys_blk >= num_physical_blocks) return;
        gslot = (size_t)phys_blk * PRISM_KV_BLOCK_SIZE + (size_t)(pos & 15u);
    } else {
        if (kv_cap == 0u || (sliding_window == 0u && pos >= kv_cap)) return;
        uint32_t local_slot = (sliding_window > 0u) ? (pos % kv_cap) : pos;
        gslot = (size_t)seq_ids[seq_idx] * (size_t)kv_cap + (size_t)local_slot;
    }
    size_t dst_off = gslot * kv_dim + (size_t)idx * head_dim;
    size_t sc_off = gslot * kv_heads + idx;
    const float* v_vec = V + (size_t)t * kv_row + (size_t)idx * head_dim;
    float v_inv = 1.0f;
    if ((qk_flags & 4u) != 0u) {
        float vss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) { float vv = v_vec[d]; vss += vv * vv; }
        v_inv = rsqrtf(cg_warp_all_sum(vss) / (float)head_dim + eps);
    }
    if (kv_dtype == PRISM_KV_DTYPE_FP16) {
        __half* k_h = reinterpret_cast<__half*>(K_cache) + dst_off;
        __half* v_h = reinterpret_cast<__half*>(V_cache) + dst_off;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            k_h[d] = __float2half(vec[d]);
            v_h[d] = __float2half(v_vec[d] * v_inv);
        }
    } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
        uint8_t* k_u = reinterpret_cast<uint8_t*>(K_cache) + dst_off;
        uint8_t* v_u = reinterpret_cast<uint8_t*>(V_cache) + dst_off;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            k_u[d] = cg_f32_to_fp8_e4m3_sw(vec[d]);
            v_u[d] = cg_f32_to_fp8_e4m3_sw(v_vec[d] * v_inv);
        }
    } else {
        float amax_k = 0.0f, amax_v = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            amax_k = fmaxf(amax_k, fabsf(vec[d]));
            amax_v = fmaxf(amax_v, fabsf(v_vec[d] * v_inv));
        }
        float sk = fmaxf(cg_warp_all_max(amax_k) / 127.0f, 1e-8f);
        float sv = fmaxf(cg_warp_all_max(amax_v) / 127.0f, 1e-8f);
        float inv_sk = 1.0f / sk, inv_sv = 1.0f / sv;
        if (lane == 0u) { K_scale[sc_off] = __float2half(sk); V_scale[sc_off] = __float2half(sv); }
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            K_cache[dst_off + d] = (int8_t)rintf(fminf(fmaxf(vec[d] * inv_sk, -127.0f), 127.0f));
            V_cache[dst_off + d] = (int8_t)rintf(fminf(fmaxf(v_vec[d] * v_inv * inv_sv, -127.0f), 127.0f));
        }
    }
}

template <bool HAS_SINKS>
__device__ __forceinline__ void cg_attn_paged_varlen_impl(
    const float* __restrict__ Q, const int8_t* __restrict__ K_cache, const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale, const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids, const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks, const uint32_t* __restrict__ block_tables,
    const float* __restrict__ attn_sinks, float* __restrict__ Out,
    uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t total_tokens,
    uint32_t sliding_window, uint32_t q_stride, float scale, float softcap,
    uint32_t kv_cap, uint32_t kv_dtype, uint32_t paged_kv, uint32_t num_physical_blocks
) {
    uint32_t head = blockIdx.x, t = blockIdx.y;
    if (head >= q_heads || t >= total_tokens || head_dim == 0u || head_dim > 512u) return;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;

    uint32_t q_pos = positions[t], seq_len = q_pos + 1u;
    uint32_t kv_start = (sliding_window > 0u && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
    uint32_t seq_idx = tok_seq[t];
    uint32_t blk_off = seq_blk_off[seq_idx], n_blks = seq_num_blks[seq_idx], slot = seq_ids[seq_idx];

    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / (heads_per_kv > 0u ? heads_per_kv : 1u);
    size_t q_dim = (size_t)q_heads * head_dim, kv_dim = (size_t)kv_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t k_off = (size_t)kv_h * head_dim, kv_slot_base = (size_t)slot * (size_t)kv_cap;
    const float* q_vec = Q + (size_t)t * q_row + (size_t)head * head_dim;
    float* out_vec = Out + (size_t)t * q_dim + (size_t)head * head_dim;

    float q_reg[16], o_reg[16];
    const bool vec4_ok = ((head_dim & 127u) == 0u && head_dim <= 512u);
    uint32_t n_el = (head_dim + 31u) >> 5;
    if (vec4_ok) {
        uint32_t n_v4 = head_dim >> 7;
        for (uint32_t v = 0u; v < n_v4; ++v) {
            float4 qv = *reinterpret_cast<const float4*>(q_vec + ((v * 32u + lane) << 2));
            q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
            q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            o_reg[v * 4u + 0u] = 0.0f; o_reg[v * 4u + 1u] = 0.0f;
            o_reg[v * 4u + 2u] = 0.0f; o_reg[v * 4u + 3u] = 0.0f;
        }
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = lane + e * 32u;
            q_reg[e] = (d < head_dim) ? q_vec[d] : 0.0f;
            o_reg[e] = 0.0f;
        }
    }

    bool is_ring = (sliding_window > 0u && kv_cap > 0u);
    float m_max = -1e38f, l_sum = 0.0f;

    for (uint32_t k_pos = kv_start + warp; k_pos < seq_len; k_pos += 4u) {
        size_t gslot = 0u;
        if (paged_kv != 0u) {
            uint32_t lb = k_pos >> 4;
            uint32_t phys_blk = (lb < n_blks) ? __ldg(&block_tables[blk_off + lb]) : 0u;
            if (phys_blk >= num_physical_blocks) phys_blk = 0u;
            gslot = (size_t)phys_blk * PRISM_KV_BLOCK_SIZE + (size_t)(k_pos & 15u);
        } else {
            uint32_t local_slot = is_ring ? (k_pos % kv_cap) : k_pos;
            gslot = kv_slot_base + (size_t)local_slot;
        }
        size_t elem_off = gslot * kv_dim + k_off, sc_i = gslot * kv_heads + kv_h;
        float ks = 1.0f, vs = 1.0f, dot = 0.0f;

        if (kv_dtype == PRISM_KV_DTYPE_FP16) {
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const uint2* k2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(K_cache) + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    float4 kf = cg_fp16_u2_to_f4(__ldg(&k2[v * 32u + lane]));
                    dot = fmaf(q_reg[v * 4u + 0u], kf.x, fmaf(q_reg[v * 4u + 1u], kf.y,
                          fmaf(q_reg[v * 4u + 2u], kf.z, fmaf(q_reg[v * 4u + 3u], kf.w, dot))));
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
                    dot += cg_fp8_u32_dot_f4(__ldg(&k32[v * 32u + lane]),
                        make_float4(q_reg[v * 4u + 0u], q_reg[v * 4u + 1u], q_reg[v * 4u + 2u], q_reg[v * 4u + 3u]));
                }
            } else {
                const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(K_cache) + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * cg_fp8_e4m3_to_f32(__ldg(&k_ptr[d]));
                }
            }
        } else {
            ks = __half2float(__ldg(&K_scale[sc_i]));
            vs = __half2float(__ldg(&V_scale[sc_i]));
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const char4* k4 = reinterpret_cast<const char4*>(K_cache + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    char4 kv = __ldg(&k4[v * 32u + lane]);
                    dot = fmaf(q_reg[v * 4u + 0u], (float)kv.x, fmaf(q_reg[v * 4u + 1u], (float)kv.y,
                          fmaf(q_reg[v * 4u + 2u], (float)kv.z, fmaf(q_reg[v * 4u + 3u], (float)kv.w, dot))));
                }
            } else {
                const int8_t* k_ptr = K_cache + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) dot += q_reg[e] * (float)__ldg(&k_ptr[d]);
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
            float pv_scale = p_val * vs;
            if (vec4_ok) {
                uint32_t n_v4 = head_dim >> 7;
                const char4* v4 = reinterpret_cast<const char4*>(V_cache + elem_off);
                for (uint32_t v = 0u; v < n_v4; ++v) {
                    char4 vv = __ldg(&v4[v * 32u + lane]);
                    o_reg[v * 4u + 0u] = fmaf(pv_scale, (float)vv.x, o_reg[v * 4u + 0u] * alpha);
                    o_reg[v * 4u + 1u] = fmaf(pv_scale, (float)vv.y, o_reg[v * 4u + 1u] * alpha);
                    o_reg[v * 4u + 2u] = fmaf(pv_scale, (float)vv.z, o_reg[v * 4u + 2u] * alpha);
                    o_reg[v * 4u + 3u] = fmaf(pv_scale, (float)vv.w, o_reg[v * 4u + 3u] * alpha);
                }
            } else {
                const int8_t* v_ptr = V_cache + elem_off;
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = lane + e * 32u;
                    if (d < head_dim) o_reg[e] = o_reg[e] * alpha + pv_scale * (float)__ldg(&v_ptr[d]);
                }
            }
        }
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;
    }

    __shared__ float s_m[4], s_l[4], s_o[4 * 512];
    if (lane == 0u) { s_m[warp] = (l_sum > 0.0f) ? m_max : -1e38f; s_l[warp] = l_sum; }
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
        bool v0 = (s_l[0] > 0.0f), v1 = (s_l[1] > 0.0f), v2 = (s_l[2] > 0.0f), v3 = (s_l[3] > 0.0f);
        bool any_valid = (v0 || v1 || v2 || v3);
        float mg = v0 ? s_m[0] : -1e38f;
        if (v1) mg = v0 ? fmaxf(mg, s_m[1]) : s_m[1];
        if (v2) mg = (v0 || v1) ? fmaxf(mg, s_m[2]) : s_m[2];
        if (v3) mg = (v0 || v1 || v2) ? fmaxf(mg, s_m[3]) : s_m[3];
        float sink = 0.0f;
        bool sink_pos_inf = false;
        if (HAS_SINKS) {
            sink = __ldg(&attn_sinks[head]);
            if (isnan(sink)) sink = -1e38f;
            else if (isinf(sink)) { if (sink > 0.0f) sink_pos_inf = true; }
            else if (any_valid) mg = fmaxf(mg, sink);
            else mg = sink;
        }
        float w0 = v0 ? __expf(s_m[0] - mg) : 0.0f, w1 = v1 ? __expf(s_m[1] - mg) : 0.0f;
        float w2 = v2 ? __expf(s_m[2] - mg) : 0.0f, w3 = v3 ? __expf(s_m[3] - mg) : 0.0f;
        float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        if (HAS_SINKS && any_valid && !sink_pos_inf && isfinite(sink)) lg += expf(sink - mg);
        float inv_lg = (HAS_SINKS && sink_pos_inf) ? 0.0f : ((lg > 0.0f && isfinite(lg)) ? (1.0f / lg) : 0.0f);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            out_vec[d] = (s_o[d] * w0 + s_o[512u + d] * w1 + s_o[1024u + d] * w2 + s_o[1536u + d] * w3) * inv_lg;
        }
    }
}

__global__ void ck_attn_paged_varlen(
    const float* __restrict__ Q, const int8_t* __restrict__ K_cache, const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale, const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids, const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks, const uint32_t* __restrict__ block_tables,
    float* __restrict__ Out, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t total_tokens, uint32_t sliding_window, uint32_t q_stride, float scale, float softcap,
    uint32_t kv_cap, uint32_t kv_dtype, uint32_t paged_kv, uint32_t num_physical_blocks
) {
    cg_attn_paged_varlen_impl<false>(
        Q, K_cache, V_cache, K_scale, V_scale, positions, tok_seq, seq_ids,
        seq_blk_off, seq_num_blks, block_tables, NULL, Out, q_heads, kv_heads, head_dim,
        total_tokens, sliding_window, q_stride, scale, softcap, kv_cap, kv_dtype, paged_kv, num_physical_blocks);
}

__global__ void ck_attn_paged_varlen_sinks(
    const float* __restrict__ Q, const int8_t* __restrict__ K_cache, const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale, const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids, const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks, const uint32_t* __restrict__ block_tables,
    const float* __restrict__ attn_sinks, float* __restrict__ Out, uint32_t q_heads, uint32_t kv_heads,
    uint32_t head_dim, uint32_t total_tokens, uint32_t sliding_window, uint32_t q_stride, float scale,
    float softcap, uint32_t kv_cap, uint32_t kv_dtype, uint32_t paged_kv, uint32_t num_physical_blocks
) {
    cg_attn_paged_varlen_impl<true>(
        Q, K_cache, V_cache, K_scale, V_scale, positions, tok_seq, seq_ids,
        seq_blk_off, seq_num_blks, block_tables, attn_sinks, Out, q_heads, kv_heads, head_dim,
        total_tokens, sliding_window, q_stride, scale, softcap, kv_cap, kv_dtype, paged_kv, num_physical_blocks);
}

/* ==================== Paged Varlen Tiled FA2 Prefill (BQ=32, BKV=32, Block=128, WMMA) ==================== */

#define CG_PV_FA2_BQ 32u
#define CG_PV_FA2_BKV 32u
#define CG_PV_FA2_MAX_HD 128u
#define CG_PV_FA2_QKV_STRIDE 136u /* 128 + 8 halves = 272B (16B aligned, bank-conflict-free) */
#define CG_PV_FA2_P_STRIDE 40u    /* 32 + 8 halves = 80B (16B aligned, bank-conflict-free) */

template <bool HAS_SINKS>
__device__ __forceinline__ void cg_attn_paged_varlen_fa2_impl(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off,
    const uint32_t* __restrict__ seq_tok_cnt,
    const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks,
    const uint32_t* __restrict__ block_tables,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t num_seqs,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t paged_kv,
    uint32_t num_physical_blocks
) {
    uint32_t head = blockIdx.x;
    uint32_t q_tile = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (head >= q_heads || s >= num_seqs || head_dim == 0u || head_dim > CG_PV_FA2_MAX_HD || (head_dim & 15u) != 0u) {
        return;
    }
    uint32_t t0 = __ldg(&seq_tok_off[s]);
    uint32_t cnt = __ldg(&seq_tok_cnt[s]);
    uint32_t q_base = q_tile * CG_PV_FA2_BQ;
    if (q_base >= cnt) return;
    uint32_t q_rows = cnt - q_base;
    if (q_rows > CG_PV_FA2_BQ) q_rows = CG_PV_FA2_BQ;

    /* Static SMEM total = 24,448 B (< 25 KiB) */
    __shared__ __align__(16) __half s_q_f16[CG_PV_FA2_BQ * CG_PV_FA2_QKV_STRIDE];
    __shared__ __align__(16) __half s_kv_f16[CG_PV_FA2_BKV * CG_PV_FA2_QKV_STRIDE];
    __shared__ __align__(16) __half s_p_f16[CG_PV_FA2_BQ * CG_PV_FA2_P_STRIDE];
    __shared__ __align__(16) float s_s_f32[CG_PV_FA2_BQ * CG_PV_FA2_BKV];
    __shared__ float s_ks[CG_PV_FA2_BKV];
    __shared__ float s_vs[CG_PV_FA2_BKV];
    __shared__ uint32_t s_q_pos[CG_PV_FA2_BQ];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t blk_off = __ldg(&seq_blk_off[s]);
    uint32_t n_blks = __ldg(&seq_num_blks[s]);
    uint32_t slot = __ldg(&seq_ids[s]);
    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    uint32_t kv_h = head / (heads_per_kv > 0u ? heads_per_kv : 1u);
    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    size_t kv_slot_base = (size_t)slot * (size_t)kv_cap;
    bool is_ring = (paged_kv == 0u && sliding_window > 0u && kv_cap > 0u);
    uint32_t padded_hd32 = (head_dim + 31u) & ~31u;
    uint32_t n_el = padded_hd32 >> 5;

    if (tid < CG_PV_FA2_BQ) {
        s_q_pos[tid] = (tid < q_rows) ? __ldg(&positions[t0 + q_base + tid]) : 0u;
    }
    uint32_t q_elems = CG_PV_FA2_BQ * head_dim;
    for (uint32_t i = tid; i < q_elems; i += blockDim.x) {
        uint32_t r = i / head_dim;
        uint32_t d = i % head_dim;
        float qv = 0.0f;
        if (r < q_rows) {
            const float* qp = Q + (size_t)(t0 + q_base + r) * q_row + (size_t)head * head_dim;
            qv = __ldg(&qp[d]);
        }
        s_q_f16[r * CG_PV_FA2_QKV_STRIDE + d] = __float2half(qv);
    }

    float o_reg[8][4];
    float m_reg[8];
    float l_reg[8];
    #pragma unroll
    for (uint32_t r_loc = 0u; r_loc < 8u; ++r_loc) {
        m_reg[r_loc] = -1e38f;
        l_reg[r_loc] = 0.0f;
        o_reg[r_loc][0] = 0.0f;
        o_reg[r_loc][1] = 0.0f;
        o_reg[r_loc][2] = 0.0f;
        o_reg[r_loc][3] = 0.0f;
    }
    __syncthreads();

    uint32_t tile_min_pos = s_q_pos[0];
    uint32_t tile_max_pos = s_q_pos[0];
    for (uint32_t r = 1u; r < q_rows; ++r) {
        uint32_t p = s_q_pos[r];
        if (p < tile_min_pos) tile_min_pos = p;
        if (p > tile_max_pos) tile_max_pos = p;
    }
    uint32_t tile_kv_end = tile_max_pos + 1u;
    uint32_t tile_kv_start = (sliding_window > 0u && (tile_min_pos + 1u) > sliding_window)
        ? (tile_min_pos + 1u - sliding_window) : 0u;
    uint32_t k0_start = (paged_kv != 0u) ? (tile_kv_start & ~15u) : tile_kv_start;

    for (uint32_t k0 = k0_start; k0 < tile_kv_end; k0 += CG_PV_FA2_BKV) {
        uint32_t k_len = tile_kv_end - k0;
        if (k_len > CG_PV_FA2_BKV) k_len = CG_PV_FA2_BKV;

        uint32_t pb0 = 0u, pb1 = 0u;
        if (paged_kv != 0u) {
            uint32_t lb0 = k0 >> 4;
            pb0 = (lb0 < n_blks) ? __ldg(&block_tables[blk_off + lb0]) : 0u;
            if (pb0 >= num_physical_blocks) pb0 = 0u;
            uint32_t lb1 = lb0 + 1u;
            pb1 = (lb1 < n_blks) ? __ldg(&block_tables[blk_off + lb1]) : 0u;
            if (pb1 >= num_physical_blocks) pb1 = 0u;
        }

        if (tid < CG_PV_FA2_BKV) {
            float ks = 1.0f, vs = 1.0f;
            if (tid < k_len && kv_dtype == PRISM_KV_DTYPE_INT8) {
                size_t gslot = 0u;
                if (paged_kv != 0u) {
                    gslot = (size_t)((tid < 16u) ? pb0 : pb1) * PRISM_KV_BLOCK_SIZE + (size_t)(tid & 15u);
                } else {
                    uint32_t t = k0 + tid;
                    uint32_t ls = is_ring ? (t % kv_cap) : t;
                    gslot = kv_slot_base + (size_t)ls;
                }
                size_t sc_i = gslot * kv_heads + kv_h;
                ks = __half2float(__ldg(&K_scale[sc_i]));
                vs = __half2float(__ldg(&V_scale[sc_i]));
            }
            s_ks[tid] = ks;
            s_vs[tid] = vs;
        }

        uint32_t k_elems = CG_PV_FA2_BKV * head_dim;
        for (uint32_t i = tid; i < k_elems; i += blockDim.x) {
            uint32_t n = i / head_dim;
            uint32_t d = i % head_dim;
            float kv = 0.0f;
            if (n < k_len) {
                size_t gslot = 0u;
                if (paged_kv != 0u) {
                    gslot = (size_t)((n < 16u) ? pb0 : pb1) * PRISM_KV_BLOCK_SIZE + (size_t)(n & 15u);
                } else {
                    uint32_t t = k0 + n;
                    uint32_t ls = is_ring ? (t % kv_cap) : t;
                    gslot = kv_slot_base + (size_t)ls;
                }
                kv = cg_fa2_load_kv_elem(K_cache, gslot * kv_dim + k_off, d, kv_dtype);
            }
            s_kv_f16[n * CG_PV_FA2_QKV_STRIDE + d] = __float2half(kv);
        }
        __syncthreads();

        /* Q[32, HD] * K[32, HD]^T -> s_s_f32[32, 32] (all 4 warps active on 2x2 16x16 tiles) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        {
            uint32_t wm_row = (warp >> 1) * 16u;
            uint32_t wm_col = (warp & 1u) * 16u;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (uint32_t k = 0u; k < head_dim; k += 16u) {
                nvcuda::wmma::load_matrix_sync(
                    a_frag, reinterpret_cast<const half*>(&s_q_f16[wm_row * CG_PV_FA2_QKV_STRIDE + k]),
                    CG_PV_FA2_QKV_STRIDE);
                nvcuda::wmma::load_matrix_sync(
                    b_frag, reinterpret_cast<const half*>(&s_kv_f16[wm_col * CG_PV_FA2_QKV_STRIDE + k]),
                    CG_PV_FA2_QKV_STRIDE);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(
                &s_s_f32[wm_row * CG_PV_FA2_BKV + wm_col], c_frag, CG_PV_FA2_BKV, nvcuda::wmma::mem_row_major);
        }
#else
        for (uint32_t r_loc = 0u; r_loc < 8u; ++r_loc) {
            uint32_t row = warp * 8u + r_loc;
            float dot = 0.0f;
            if (row < q_rows && lane < k_len) {
                const __half* qp = &s_q_f16[row * CG_PV_FA2_QKV_STRIDE];
                const __half* kp = &s_kv_f16[lane * CG_PV_FA2_QKV_STRIDE];
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot = fmaf(__half2float(qp[d]), __half2float(kp[d]), dot);
                }
            }
            s_s_f32[row * CG_PV_FA2_BKV + lane] = dot;
        }
#endif
        __syncthreads();

        /* Online softmax per row (each warp handles 8 rows, 32 lanes = 32 KV columns) */
        for (uint32_t r_loc = 0u; r_loc < 8u; ++r_loc) {
            uint32_t row = warp * 8u + r_loc;
            if (row >= q_rows) {
                s_p_f16[row * CG_PV_FA2_P_STRIDE + lane] = __float2half(0.0f);
                continue;
            }
            uint32_t q_pos = s_q_pos[row];
            uint32_t t = k0 + lane;
            bool valid_col = (lane < k_len && t <= q_pos &&
                              (sliding_window == 0u || q_pos < sliding_window || t >= q_pos + 1u - sliding_window));
            float score = -1e38f;
            if (valid_col) {
                score = s_s_f32[row * CG_PV_FA2_BKV + lane] * s_ks[lane] * scale;
                if (softcap > 0.0f) score = softcap * cg_safe_tanh(score / softcap);
            }
            float tile_max = cg_warp_all_max(score);
            bool any_col = (__ballot_sync(0xFFFFFFFFu, valid_col) != 0u);
            if (!any_col) {
                s_p_f16[row * CG_PV_FA2_P_STRIDE + lane] = __float2half(0.0f);
                continue;
            }
            float m_new = (l_reg[r_loc] > 0.0f) ? fmaxf(m_reg[r_loc], tile_max) : tile_max;
            float alpha = (l_reg[r_loc] > 0.0f) ? __expf(m_reg[r_loc] - m_new) : 0.0f;
            float p = valid_col ? __expf(score - m_new) : 0.0f;
            float p_sum = cg_warp_all_sum(p);
            s_p_f16[row * CG_PV_FA2_P_STRIDE + lane] = __float2half(p);
            for (uint32_t e = 0u; e < n_el; ++e) o_reg[r_loc][e] *= alpha;
            l_reg[r_loc] = l_reg[r_loc] * alpha + p_sum;
            m_reg[r_loc] = m_new;
        }
        __syncthreads();

        /* Load dequantized V (with V_scale baked in) into s_kv_f16[32, padded_hd32] */
        uint32_t v_elems = CG_PV_FA2_BKV * padded_hd32;
        for (uint32_t i = tid; i < v_elems; i += blockDim.x) {
            uint32_t n = i / padded_hd32;
            uint32_t d = i % padded_hd32;
            float vv = 0.0f;
            if (n < k_len && d < head_dim) {
                size_t gslot = 0u;
                if (paged_kv != 0u) {
                    gslot = (size_t)((n < 16u) ? pb0 : pb1) * PRISM_KV_BLOCK_SIZE + (size_t)(n & 15u);
                } else {
                    uint32_t t = k0 + n;
                    uint32_t ls = is_ring ? (t % kv_cap) : t;
                    gslot = kv_slot_base + (size_t)ls;
                }
                vv = cg_fa2_load_kv_elem(V_cache, gslot * kv_dim + k_off, d, kv_dtype) * s_vs[n];
            }
            s_kv_f16[n * CG_PV_FA2_QKV_STRIDE + d] = __float2half(vv);
        }
        __syncthreads();

        /* O += P[32, 32] * V[32, padded_hd32] via TensorCore WMMA (32-col slices) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        {
            uint32_t wm_row = (warp >> 1) * 16u;
            uint32_t wm_col = (warp & 1u) * 16u;
            for (uint32_t e = 0u; e < n_el; ++e) {
                uint32_t d_tile = e * 32u;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
                nvcuda::wmma::fill_fragment(c_frag, 0.0f);
                #pragma unroll
                for (uint32_t kk = 0u; kk < CG_PV_FA2_BKV; kk += 16u) {
                    nvcuda::wmma::load_matrix_sync(
                        a_frag, reinterpret_cast<const half*>(&s_p_f16[wm_row * CG_PV_FA2_P_STRIDE + kk]),
                        CG_PV_FA2_P_STRIDE);
                    nvcuda::wmma::load_matrix_sync(
                        b_frag, reinterpret_cast<const half*>(&s_kv_f16[kk * CG_PV_FA2_QKV_STRIDE + d_tile + wm_col]),
                        CG_PV_FA2_QKV_STRIDE);
                    nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                nvcuda::wmma::store_matrix_sync(
                    &s_s_f32[wm_row * 32u + wm_col], c_frag, 32u, nvcuda::wmma::mem_row_major);
                __syncthreads();
                for (uint32_t r_loc = 0u; r_loc < 8u; ++r_loc) {
                    uint32_t row = warp * 8u + r_loc;
                    if (row < q_rows) {
                        o_reg[r_loc][e] += s_s_f32[row * 32u + lane];
                    }
                }
                __syncthreads();
            }
        }
#else
        for (uint32_t r_loc = 0u; r_loc < 8u; ++r_loc) {
            uint32_t row = warp * 8u + r_loc;
            if (row >= q_rows) continue;
            for (uint32_t col = 0u; col < k_len; ++col) {
                float pv = __half2float(s_p_f16[row * CG_PV_FA2_P_STRIDE + col]);
                if (pv == 0.0f) continue;
                const __half* vp = &s_kv_f16[col * CG_PV_FA2_QKV_STRIDE];
                for (uint32_t e = 0u; e < n_el; ++e) {
                    uint32_t d = e * 32u + lane;
                    if (d < head_dim) o_reg[r_loc][e] = fmaf(pv, __half2float(vp[d]), o_reg[r_loc][e]);
                }
            }
        }
        __syncthreads();
#endif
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
    for (uint32_t r_loc = 0u; r_loc < 8u; ++r_loc) {
        uint32_t row = warp * 8u + r_loc;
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
        float* out_vec = Out + (size_t)(t0 + q_base + row) * q_dim + (size_t)head * head_dim;
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = e * 32u + lane;
            if (d < head_dim) out_vec[d] = o_reg[r_loc][e] * scale_out;
        }
    }
}

__global__ __launch_bounds__(128, 2) void ck_attn_paged_varlen_fa2(
    const float* __restrict__ Q, const int8_t* __restrict__ K_cache, const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale, const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off, const uint32_t* __restrict__ seq_tok_cnt,
    const uint32_t* __restrict__ seq_blk_off, const uint32_t* __restrict__ seq_num_blks,
    const uint32_t* __restrict__ block_tables, float* __restrict__ Out,
    uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t num_seqs,
    uint32_t sliding_window, uint32_t q_stride, float scale, float softcap,
    uint32_t kv_cap, uint32_t kv_dtype, uint32_t paged_kv, uint32_t num_physical_blocks
) {
    cg_attn_paged_varlen_fa2_impl<false>(
        Q, K_cache, V_cache, K_scale, V_scale, positions, seq_ids, seq_tok_off, seq_tok_cnt,
        seq_blk_off, seq_num_blks, block_tables, NULL, Out, q_heads, kv_heads, head_dim, num_seqs,
        sliding_window, q_stride, scale, softcap, kv_cap, kv_dtype, paged_kv, num_physical_blocks);
}

__global__ __launch_bounds__(128, 2) void ck_attn_paged_varlen_fa2_sinks(
    const float* __restrict__ Q, const int8_t* __restrict__ K_cache, const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale, const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions, const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_tok_off, const uint32_t* __restrict__ seq_tok_cnt,
    const uint32_t* __restrict__ seq_blk_off, const uint32_t* __restrict__ seq_num_blks,
    const uint32_t* __restrict__ block_tables, const float* __restrict__ attn_sinks, float* __restrict__ Out,
    uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t num_seqs,
    uint32_t sliding_window, uint32_t q_stride, float scale, float softcap,
    uint32_t kv_cap, uint32_t kv_dtype, uint32_t paged_kv, uint32_t num_physical_blocks
) {
    cg_attn_paged_varlen_fa2_impl<true>(
        Q, K_cache, V_cache, K_scale, V_scale, positions, seq_ids, seq_tok_off, seq_tok_cnt,
        seq_blk_off, seq_num_blks, block_tables, attn_sinks, Out, q_heads, kv_heads, head_dim, num_seqs,
        sliding_window, q_stride, scale, softcap, kv_cap, kv_dtype, paged_kv, num_physical_blocks);
}

/* ==================== GQA-Grouped Split-K Paged Pure Decode (CUDA Graph Safe) ==================== */

#define CG_VARLEN_DECODE_MAX_SPLITS 8u
#define CG_VARLEN_DECODE_MAX_TS 128u /* max(total_tokens * num_splits): 8*8=64, 32*4=128, 64*2=128 */

static inline uint32_t cg_varlen_decode_num_splits(uint32_t total_tokens) {
    if (total_tokens <= 8u) return 8u;
    if (total_tokens <= 32u) return 4u;
    return 2u;
}

/* Stage 1: Grid=(kv_heads, num_splits, total_tokens), Block=(32, heads_per_kv), <= 16.2 KB smem.
 * Shares a single VRAM read of K/V across all heads_per_kv query heads in the GQA group. */
__global__ __launch_bounds__(512) void ck_attn_paged_varlen_decode_split(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const __half* __restrict__ K_scale,
    const __half* __restrict__ V_scale,
    const uint32_t* __restrict__ positions,
    const uint32_t* __restrict__ tok_seq,
    const uint32_t* __restrict__ seq_ids,
    const uint32_t* __restrict__ seq_blk_off,
    const uint32_t* __restrict__ seq_num_blks,
    const uint32_t* __restrict__ block_tables,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t total_tokens,
    uint32_t sliding_window,
    uint32_t q_stride,
    float scale,
    float softcap,
    uint32_t kv_cap,
    uint32_t kv_dtype,
    uint32_t paged_kv,
    uint32_t num_physical_blocks,
    uint32_t num_splits
) {
    uint32_t kv_h = blockIdx.x;
    uint32_t sp = blockIdx.y;
    uint32_t t = blockIdx.z;
    uint32_t lane = threadIdx.x;
    uint32_t gqa_w = threadIdx.y;
    uint32_t heads_per_kv = (kv_heads > 0u) ? (q_heads / kv_heads) : 1u;
    if (kv_h >= kv_heads || sp >= num_splits || t >= total_tokens || gqa_w >= heads_per_kv ||
        head_dim == 0u || head_dim > 256u) {
        return;
    }
    uint32_t head = kv_h * heads_per_kv + gqa_w;
    if (head >= q_heads) return;

    uint32_t q_pos = __ldg(&positions[t]);
    uint32_t seq_len = q_pos + 1u;
    uint32_t kv_start = (sliding_window > 0u && seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
    uint32_t span = seq_len - kv_start;
    uint32_t chunk = (span + num_splits - 1u) / num_splits;
    uint32_t t0 = kv_start + sp * chunk;
    uint32_t t1 = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;
    size_t ml_idx = ((size_t)t * num_splits + sp) * q_heads + head;

    if (t0 >= t1) {
        if (lane == 0u) {
            partial_m[ml_idx] = -1e38f;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) int8_t s_K[16u * 512u];
    __shared__ __align__(16) int8_t s_V[16u * 512u];
    __shared__ float s_Ks[16];
    __shared__ float s_Vs[16];

    uint32_t seq_idx = __ldg(&tok_seq[t]);
    uint32_t blk_off = __ldg(&seq_blk_off[seq_idx]);
    uint32_t n_blks = __ldg(&seq_num_blks[seq_idx]);
    uint32_t slot = __ldg(&seq_ids[seq_idx]);

    size_t q_dim = (size_t)q_heads * head_dim;
    size_t q_row = (q_stride > 0u) ? (size_t)q_stride : q_dim;
    size_t kv_dim = (size_t)kv_heads * head_dim;
    size_t k_off = (size_t)kv_h * head_dim;
    size_t kv_slot_base = (size_t)slot * (size_t)kv_cap;
    const float* q_vec = Q + (size_t)t * q_row + (size_t)head * head_dim;
    bool is_ring = (paged_kv == 0u && sliding_window > 0u && kv_cap > 0u);

    bool vec4_ok = ((head_dim & 127u) == 0u && (((uintptr_t)q_vec) & 15u) == 0u);
    uint32_t q4_n = head_dim >> 7;
    uint32_t n_el = (head_dim + 31u) >> 5;
    float4 q4[2];
    float4 o4[2];
    float q_reg[8];
    float o_reg[8];

    if (vec4_ok) {
        const float4* q_vec4 = reinterpret_cast<const float4*>(q_vec);
        for (uint32_t e = 0u; e < q4_n; ++e) {
            q4[e] = __ldg(&q_vec4[e * 32u + lane]);
            o4[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = e * 32u + lane;
            q_reg[e] = (d < head_dim) ? __ldg(&q_vec[d]) : 0.0f;
            o_reg[e] = 0.0f;
        }
    }

    float m_max = -1e38f;
    float l_sum = 0.0f;
    uint32_t tid = gqa_w * 32u + lane;
    size_t elem_bytes = (kv_dtype == PRISM_KV_DTYPE_FP16) ? 2u : 1u;
    size_t row_elem_bytes = (size_t)head_dim * elem_bytes;
    bool copy_u32 = ((row_elem_bytes & 3u) == 0u && (((kv_dim * elem_bytes) & 3u) == 0u));
    uint32_t copy_w4 = (uint32_t)(row_elem_bytes >> 2);

    for (uint32_t t_base = t0; t_base < t1; t_base += 16u) {
        uint32_t tile_n = t1 - t_base;
        if (tile_n > 16u) tile_n = 16u;

        if (kv_dtype == PRISM_KV_DTYPE_INT8 && tid < tile_n) {
            uint32_t kp = t_base + tid;
            size_t gslot = 0u;
            if (paged_kv != 0u) {
                uint32_t lb = kp >> 4;
                uint32_t pb = (lb < n_blks) ? __ldg(&block_tables[blk_off + lb]) : 0u;
                if (pb >= num_physical_blocks) pb = 0u;
                gslot = (size_t)pb * PRISM_KV_BLOCK_SIZE + (size_t)(kp & 15u);
            } else {
                uint32_t ls = is_ring ? (kp % kv_cap) : kp;
                gslot = kv_slot_base + (size_t)ls;
            }
            size_t sc_i = gslot * kv_heads + kv_h;
            s_Ks[tid] = __half2float(__ldg(&K_scale[sc_i]));
            s_Vs[tid] = __half2float(__ldg(&V_scale[sc_i]));
        }

        for (uint32_t ti = gqa_w; ti < tile_n; ti += heads_per_kv) {
            uint32_t kp = t_base + ti;
            size_t gslot = 0u;
            if (paged_kv != 0u) {
                uint32_t lb = kp >> 4;
                uint32_t pb = (lb < n_blks) ? __ldg(&block_tables[blk_off + lb]) : 0u;
                if (pb >= num_physical_blocks) pb = 0u;
                gslot = (size_t)pb * PRISM_KV_BLOCK_SIZE + (size_t)(kp & 15u);
            } else {
                uint32_t ls = is_ring ? (kp % kv_cap) : kp;
                gslot = kv_slot_base + (size_t)ls;
            }
            size_t base_byte_off = (gslot * kv_dim + k_off) * elem_bytes;
            if (copy_u32) {
                const uint32_t* gk = reinterpret_cast<const uint32_t*>(K_cache + base_byte_off);
                const uint32_t* gv = reinterpret_cast<const uint32_t*>(V_cache + base_byte_off);
                uint32_t* sk = reinterpret_cast<uint32_t*>(s_K + ti * 512u);
                uint32_t* sv = reinterpret_cast<uint32_t*>(s_V + ti * 512u);
                for (uint32_t w = lane; w < copy_w4; w += 32u) {
                    sk[w] = __ldg(&gk[w]);
                    sv[w] = __ldg(&gv[w]);
                }
            } else {
                const int8_t* gk = K_cache + base_byte_off;
                const int8_t* gv = V_cache + base_byte_off;
                int8_t* sk = s_K + ti * 512u;
                int8_t* sv = s_V + ti * 512u;
                for (uint32_t b = lane; b < (uint32_t)row_elem_bytes; b += 32u) {
                    sk[b] = __ldg(&gk[b]);
                    sv[b] = __ldg(&gv[b]);
                }
            }
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_n; ++ti) {
            float ks = (kv_dtype == PRISM_KV_DTYPE_INT8) ? s_Ks[ti] : 1.0f;
            float vs = (kv_dtype == PRISM_KV_DTYPE_INT8) ? s_Vs[ti] : 1.0f;
            float dot = 0.0f;
            const int8_t* sk_row = s_K + ti * 512u;
            const int8_t* sv_row = s_V + ti * 512u;

            if (kv_dtype == PRISM_KV_DTYPE_FP16) {
                if (vec4_ok) {
                    const uint2* k2 = reinterpret_cast<const uint2*>(sk_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        float4 kf = cg_fp16_u2_to_f4(k2[e * 32u + lane]);
                        dot = fmaf(q4[e].x, kf.x, fmaf(q4[e].y, kf.y, fmaf(q4[e].z, kf.z, fmaf(q4[e].w, kf.w, dot))));
                    }
                } else {
                    const __half* kp = reinterpret_cast<const __half*>(sk_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = e * 32u + lane;
                        if (d < head_dim) dot = fmaf(q_reg[e], __half2float(kp[d]), dot);
                    }
                }
            } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                if (vec4_ok) {
                    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(sk_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        dot += cg_fp8_u32_dot_f4(k32[e * 32u + lane], q4[e]);
                    }
                } else {
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(sk_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = e * 32u + lane;
                        if (d < head_dim) dot = fmaf(q_reg[e], cg_fp8_e4m3_to_f32(kp[d]), dot);
                    }
                }
            } else {
                if (vec4_ok) {
                    const char4* k4 = reinterpret_cast<const char4*>(sk_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        char4 kv = k4[e * 32u + lane];
                        dot = fmaf(q4[e].x, (float)kv.x, fmaf(q4[e].y, (float)kv.y,
                              fmaf(q4[e].z, (float)kv.z, fmaf(q4[e].w, (float)kv.w, dot))));
                    }
                } else {
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = e * 32u + lane;
                        if (d < head_dim) dot = fmaf(q_reg[e], (float)sk_row[d], dot);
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
                    const uint2* v2 = reinterpret_cast<const uint2*>(sv_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        float4 vf = cg_fp16_u2_to_f4(v2[e * 32u + lane]);
                        o4[e].x = fmaf(p_val, vf.x, o4[e].x * alpha);
                        o4[e].y = fmaf(p_val, vf.y, o4[e].y * alpha);
                        o4[e].z = fmaf(p_val, vf.z, o4[e].z * alpha);
                        o4[e].w = fmaf(p_val, vf.w, o4[e].w * alpha);
                    }
                } else {
                    const __half* vp = reinterpret_cast<const __half*>(sv_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = e * 32u + lane;
                        if (d < head_dim) o_reg[e] = fmaf(p_val, __half2float(vp[d]), o_reg[e] * alpha);
                    }
                }
            } else if (kv_dtype == PRISM_KV_DTYPE_FP8) {
                if (vec4_ok) {
                    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(sv_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        float4 vf = cg_fp8_u32_to_f4(v32[e * 32u + lane]);
                        o4[e].x = fmaf(p_val, vf.x, o4[e].x * alpha);
                        o4[e].y = fmaf(p_val, vf.y, o4[e].y * alpha);
                        o4[e].z = fmaf(p_val, vf.z, o4[e].z * alpha);
                        o4[e].w = fmaf(p_val, vf.w, o4[e].w * alpha);
                    }
                } else {
                    const uint8_t* vp = reinterpret_cast<const uint8_t*>(sv_row);
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = e * 32u + lane;
                        if (d < head_dim) o_reg[e] = fmaf(p_val, cg_fp8_e4m3_to_f32(vp[d]), o_reg[e] * alpha);
                    }
                }
            } else {
                float pv_scale = p_val * vs;
                if (vec4_ok) {
                    const char4* v4 = reinterpret_cast<const char4*>(sv_row);
                    for (uint32_t e = 0u; e < q4_n; ++e) {
                        char4 vv = v4[e * 32u + lane];
                        o4[e].x = fmaf(pv_scale, (float)vv.x, o4[e].x * alpha);
                        o4[e].y = fmaf(pv_scale, (float)vv.y, o4[e].y * alpha);
                        o4[e].z = fmaf(pv_scale, (float)vv.z, o4[e].z * alpha);
                        o4[e].w = fmaf(pv_scale, (float)vv.w, o4[e].w * alpha);
                    }
                } else {
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = e * 32u + lane;
                        if (d < head_dim) o_reg[e] = fmaf(pv_scale, (float)sv_row[d], o_reg[e] * alpha);
                    }
                }
            }
            l_sum = l_sum * alpha + p_val;
            m_max = m_new;
        }
        __syncthreads();
    }

    float* po_dst = partial_o + ml_idx * head_dim;
    if (vec4_ok) {
        float4* po4 = reinterpret_cast<float4*>(po_dst);
        for (uint32_t e = 0u; e < q4_n; ++e) {
            po4[e * 32u + lane] = o4[e];
        }
    } else {
        for (uint32_t e = 0u; e < n_el; ++e) {
            uint32_t d = e * 32u + lane;
            if (d < head_dim) po_dst[d] = o_reg[e];
        }
    }
    if (lane == 0u) {
        partial_m[ml_idx] = (l_sum > 0.0f) ? m_max : -1e38f;
        partial_l[ml_idx] = l_sum;
    }
}

/* Stage 2 Reduce: Grid=(q_heads, total_tokens), Block=(32) */
template <bool HAS_SINKS>
__device__ __forceinline__ void cg_attn_paged_varlen_decode_reduce_impl(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t total_tokens,
    uint32_t num_splits
) {
    uint32_t head = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (head >= q_heads || t >= total_tokens) return;

    float m_global = -1e38f;
    bool any_valid = false;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        size_t idx = ((size_t)t * num_splits + sp) * q_heads + head;
        float l = partial_l[idx];
        if (l > 0.0f) {
            float pm = partial_m[idx];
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
        ? expf(sink - m_global) : 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        size_t idx = ((size_t)t * num_splits + sp) * q_heads + head;
        float l = partial_l[idx];
        if (l > 0.0f) {
            l_global += l * __expf(partial_m[idx] - m_global);
        }
    }
    float inv_l = (HAS_SINKS && sink_pos_inf)
        ? 0.0f
        : ((l_global > 0.0f && isfinite(l_global)) ? (1.0f / l_global) : 0.0f);

    size_t q_dim = (size_t)q_heads * head_dim;
    float* dst = Out + (size_t)t * q_dim + (size_t)head * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            size_t idx = ((size_t)t * num_splits + sp) * q_heads + head;
            float l = partial_l[idx];
            if (l > 0.0f) {
                float w = __expf(partial_m[idx] - m_global);
                acc = fmaf(partial_o[idx * head_dim + d], w, acc);
            }
        }
        dst[d] = acc * inv_l;
    }
}

__global__ __launch_bounds__(32, 8) void ck_attn_paged_varlen_decode_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t total_tokens,
    uint32_t num_splits
) {
    cg_attn_paged_varlen_decode_reduce_impl<false>(
        partial_o, partial_m, partial_l, NULL, Out, q_heads, head_dim, total_tokens, num_splits);
}

__global__ __launch_bounds__(32, 8) void ck_attn_paged_varlen_decode_reduce_sinks(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_sinks,
    float* __restrict__ Out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t total_tokens,
    uint32_t num_splits
) {
    cg_attn_paged_varlen_decode_reduce_impl<true>(
        partial_o, partial_m, partial_l, attn_sinks, Out, q_heads, head_dim, total_tokens, num_splits);
}

/* ==================== Physical Block Pool Allocation & Management ==================== */

static void cg_free_paged_kv_locked(CudaGraphModel* m) {
    if (!m) return;
    if (m->layers) {
        for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            cudaFree(lb->paged_k_cache); lb->paged_k_cache = NULL;
            cudaFree(lb->paged_v_cache); lb->paged_v_cache = NULL;
            cudaFree(lb->paged_k_scale); lb->paged_k_scale = NULL;
            cudaFree(lb->paged_v_scale); lb->paged_v_scale = NULL;
            lb->paged_kv_num_blocks = 0u;
            lb->paged_kv_block_size = 0u;
        }
    }
    m->paged_kv_enabled = 0u;
    m->paged_kv_block_size = 0u;
    m->paged_kv_num_blocks = 0u;
}

static void cg_reset_paged_kv_locked(CudaGraphModel* m) {
    if (!m || !m->paged_kv_enabled || !m->layers) return;
    size_t elem_bytes = cg_kv_elem_bytes(m->kv_cache_dtype);
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (!lb->paged_k_cache || !lb->paged_v_cache || lb->paged_kv_num_blocks == 0u) continue;
        size_t kv_dim = (size_t)lb->num_kv_heads * lb->head_dim;
        size_t kv_bytes = (size_t)lb->paged_kv_num_blocks * lb->paged_kv_block_size * kv_dim * elem_bytes;
        cudaMemsetAsync(lb->paged_k_cache, 0, kv_bytes, m->stream);
        cudaMemsetAsync(lb->paged_v_cache, 0, kv_bytes, m->stream);
        if (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8 && lb->paged_k_scale && lb->paged_v_scale) {
            size_t sc_bytes = (size_t)lb->paged_kv_num_blocks * lb->paged_kv_block_size * lb->num_kv_heads * sizeof(__half);
            cudaMemsetAsync(lb->paged_k_scale, 0, sc_bytes, m->stream);
            cudaMemsetAsync(lb->paged_v_scale, 0, sc_bytes, m->stream);
        }
    }
    if (m->stream) (void)cudaStreamSynchronize(m->stream);
}

static int32_t cg_enable_paged_kv_locked(
    CudaGraphModel* m, uint32_t block_size, uint32_t num_physical_blocks
) {
    if (!m || block_size == 0u || (block_size & (block_size - 1u)) != 0u ||
        block_size > 256u || num_physical_blocks == 0u) {
        return -1;
    }
    if (block_size != PRISM_KV_BLOCK_SIZE) return -2;
    size_t elem_bytes = cg_kv_elem_bytes(m->kv_cache_dtype);
    size_t bytes_per_block = 0u;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        const CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || lb->kv_source_layer >= 0) continue;
        size_t kv_dim = (size_t)lb->num_kv_heads * lb->head_dim;
        size_t kv_bytes = (size_t)block_size * kv_dim * elem_bytes;
        size_t sc_bytes = (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8)
            ? ((size_t)block_size * lb->num_kv_heads * sizeof(__half)) : 0u;
        bytes_per_block += 2u * (kv_bytes + sc_bytes);
    }
    if (bytes_per_block == 0u) return -2;

    // Keep >= 1280 MiB of physical VRAM free after allocating Paged KV so subsequent weight
    // repacking, CUDA Graph capture pools, and cuBLASLt workspaces never trigger WDDM paging.
    const size_t min_free_reserve = 1280ull * 1024ull * 1024ull;
    uint32_t eff_blocks = num_physical_blocks;
    size_t free_v = 0u, total_v = 0u;
    if (cudaMemGetInfo(&free_v, &total_v) == cudaSuccess) {
        size_t cur_paged_bytes = (m->paged_kv_enabled && m->paged_kv_block_size == block_size)
            ? ((size_t)m->paged_kv_num_blocks * bytes_per_block) : 0u;
        size_t avail_with_cur = free_v + cur_paged_bytes;
        if (avail_with_cur <= min_free_reserve) return -2;
        size_t max_blocks = (avail_with_cur - min_free_reserve) / bytes_per_block;
        if (max_blocks == 0u) return -2;
        if ((size_t)eff_blocks > max_blocks) {
            fprintf(stderr,
                    "[prism_hal_cuda] cg_enable_paged_kv: clamping blocks %u -> %zu (free=%.1f MB, reserve=%.1f MB, blk_bytes=%zu)\n",
                    eff_blocks, max_blocks, (double)avail_with_cur / (1024.0 * 1024.0),
                    (double)min_free_reserve / (1024.0 * 1024.0), bytes_per_block);
            eff_blocks = (uint32_t)max_blocks;
        }
    } else {
        (void)cudaGetLastError();
    }

    if (m->paged_kv_enabled && m->paged_kv_block_size == block_size &&
        (m->paged_kv_num_blocks == eff_blocks ||
         (m->paged_kv_num_blocks > 0u && num_physical_blocks > m->paged_kv_num_blocks &&
          eff_blocks <= m->paged_kv_num_blocks))) {
        return 0;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);
    cg_free_paged_kv_locked(m);

    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || lb->kv_source_layer >= 0) continue;
        size_t kv_dim = (size_t)lb->num_kv_heads * lb->head_dim;
        size_t kv_bytes = (size_t)eff_blocks * block_size * kv_dim * elem_bytes;
        lb->paged_k_cache = (int8_t*)cg_alloc_zero(kv_bytes);
        lb->paged_v_cache = (int8_t*)cg_alloc_zero(kv_bytes);
        if (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8) {
            size_t sc_bytes = (size_t)eff_blocks * block_size * lb->num_kv_heads * sizeof(__half);
            lb->paged_k_scale = (__half*)cg_alloc_zero(sc_bytes);
            lb->paged_v_scale = (__half*)cg_alloc_zero(sc_bytes);
        }
        if (!lb->paged_k_cache || !lb->paged_v_cache ||
            (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8 && (!lb->paged_k_scale || !lb->paged_v_scale))) {
            cg_free_paged_kv_locked(m);
            (void)cudaGetLastError();
            return -2;
        }
        lb->paged_kv_num_blocks = eff_blocks;
        lb->paged_kv_block_size = block_size;
    }

    m->paged_kv_enabled = 1u;
    m->paged_kv_block_size = block_size;
    m->paged_kv_num_blocks = eff_blocks;
    cg_invalidate_graphs(m);
    return 0;
}

static int32_t cg_enable_paged_kv(
    PrismMetalGraphHandle handle, uint32_t block_size, uint32_t num_physical_blocks
) {
    if (handle == 0u) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
    int32_t rc = cg_enable_paged_kv_locked(m, block_size, num_physical_blocks);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return rc;
}

#endif /* PRISM_HAL_CUDA_PAGED_VARLEN_CUH */
