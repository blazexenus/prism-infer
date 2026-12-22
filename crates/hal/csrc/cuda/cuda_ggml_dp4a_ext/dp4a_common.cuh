#pragma once
#ifndef PRISM_HAL_CUDA_GGML_DP4A_COMMON_CUH
#define PRISM_HAL_CUDA_GGML_DP4A_COMMON_CUH

__device__ __forceinline__ int cg_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int8_t a0 = (int8_t)(a & 0xFF);
    int8_t a1 = (int8_t)((a >> 8) & 0xFF);
    int8_t a2 = (int8_t)((a >> 16) & 0xFF);
    int8_t a3 = (int8_t)((a >> 24) & 0xFF);
    int8_t b0 = (int8_t)(b & 0xFF);
    int8_t b1 = (int8_t)((b >> 8) & 0xFF);
    int8_t b2 = (int8_t)((b >> 16) & 0xFF);
    int8_t b3 = (int8_t)((b >> 24) & 0xFF);
    return c + (int)a0 * (int)b0 + (int)a1 * (int)b1 + (int)a2 * (int)b2 + (int)a3 * (int)b3;
#endif
}

template <int IS_SMEM, typename T>
__device__ __forceinline__ T cg_load_act(const T* p);

template <>
__device__ __forceinline__ int cg_load_act<0, int>(const int* p) { return __ldg(p); }

template <>
__device__ __forceinline__ int cg_load_act<1, int>(const int* p) { return *p; }

template <>
__device__ __forceinline__ float2 cg_load_act<0, float2>(const float2* p) { return __ldg(p); }

template <>
__device__ __forceinline__ float2 cg_load_act<1, float2>(const float2* p) { return *p; }

__device__ __forceinline__ int cg_ggml_supports_dp4a(uint32_t abi_kind, uint32_t in_dim) {
    if (in_dim == 0u) return 0;
    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 ||
        abi_kind == CG_GGML_Q5_0 || abi_kind == CG_GGML_Q5_1 ||
        abi_kind == CG_GGML_Q8_0 || abi_kind == CG_GGML_IQ4_NL ||
        abi_kind == CG_GGML_MXFP4) {
        return ((in_dim & 31u) == 0u) ? 1 : 0;
    }
    if (abi_kind == CG_GGML_Q2_K || abi_kind == CG_GGML_Q3_K ||
        abi_kind == CG_GGML_Q4_K || abi_kind == CG_GGML_Q5_K ||
        abi_kind == CG_GGML_Q6_K || abi_kind == CG_GGML_IQ4_XS) {
        return ((in_dim & 255u) == 0u) ? 1 : 0;
    }
    return 0;
}

__device__ __forceinline__ uint32_t cg_warp_pick_u32(
    uint32_t w0, uint32_t w1, uint32_t idx
) {
    uint32_t a = __shfl_sync(0xFFFFFFFFu, w0, (int)(idx & 31u));
    uint32_t b = __shfl_sync(0xFFFFFFFFu, w1, (int)(idx & 31u));
    return (idx < 32u) ? a : b;
}

__device__ __forceinline__ uint32_t cg_warp_pick_unaligned_u32(
    uint32_t w0, uint32_t w1, uint32_t byte_off
) {
    uint32_t wi = byte_off >> 2;
    uint32_t sh = (byte_off & 3u) * 8u;
    uint32_t wa = cg_warp_pick_u32(w0, w1, wi);
    uint32_t wb = cg_warp_pick_u32(w0, w1, (sh == 0u) ? wi : (wi + 1u));
    return (sh == 0u) ? wa : ((wa >> sh) | (wb << (32u - sh)));
}

/* Expand 4 high bits (b3..b0) into bit 4 of each byte (0x10101010) with zero cross-lane carry */
__device__ __forceinline__ uint32_t cg_q5_hi_bytes(uint32_t nib_bits) {
    return ((nib_bits & 0x0Fu) * 0x02040810u) & 0x10101010u;
}

__device__ __forceinline__ int cg_iq4nl_pack4(uint32_t nibs4) {
    static const int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    uint32_t b0 = (uint8_t)kIq4Nl[nibs4 & 0x0Fu];
    uint32_t b1 = (uint8_t)kIq4Nl[(nibs4 >> 8) & 0x0Fu];
    uint32_t b2 = (uint8_t)kIq4Nl[(nibs4 >> 16) & 0x0Fu];
    uint32_t b3 = (uint8_t)kIq4Nl[(nibs4 >> 24) & 0x0Fu];
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int cg_mxfp4_pack4(uint32_t nibs4) {
    static const int8_t kMxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    uint32_t b0 = (uint8_t)kMxfp4[nibs4 & 0x0Fu];
    uint32_t b1 = (uint8_t)kMxfp4[(nibs4 >> 8) & 0x0Fu];
    uint32_t b2 = (uint8_t)kMxfp4[(nibs4 >> 16) & 0x0Fu];
    uint32_t b3 = (uint8_t)kMxfp4[(nibs4 >> 24) & 0x0Fu];
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int cg_q3k_pack4(uint32_t q32, uint32_t hm32, uint32_t it, uint32_t bit_idx) {
    uint32_t q2 = (q32 >> (it * 2u)) & 0x03030303u;
    uint32_t z = 0x01010101u ^ ((hm32 >> bit_idx) & 0x01010101u);
    return (int)(q2 | (z * 0xFCu));
}

__device__ __forceinline__ void cg_q4k_scales_from_words(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t c,
    uint32_t* sc1, uint32_t* mn1, uint32_t* sc2, uint32_t* mn2
) {
    if (c < 2u) {
        uint32_t sh_lo = (c * 2u) * 8u;
        uint32_t sh_hi = (c * 2u + 1u) * 8u;
        *sc1 = (s0 >> sh_lo) & 63u;
        *mn1 = (s1 >> sh_lo) & 63u;
        *sc2 = (s0 >> sh_hi) & 63u;
        *mn2 = (s1 >> sh_hi) & 63u;
    } else {
        uint32_t k0 = (c - 2u) * 2u;
        uint32_t sh0 = k0 * 8u;
        uint32_t sh1 = (k0 + 1u) * 8u;
        *sc1 = ((s2 >> sh0) & 0x0Fu) | (((s0 >> (sh0 + 6u)) & 0x03u) << 4);
        *mn1 = ((s2 >> (sh0 + 4u)) & 0x0Fu) | (((s1 >> (sh0 + 6u)) & 0x03u) << 4);
        *sc2 = ((s2 >> sh1) & 0x0Fu) | (((s0 >> (sh1 + 6u)) & 0x03u) << 4);
        *mn2 = ((s2 >> (sh1 + 4u)) & 0x0Fu) | (((s1 >> (sh1 + 6u)) & 0x03u) << 4);
    }
}

/* Decode 32-element block pair (w_lo, w_hi) + linear coeff (d_w, m_w) for 4-bit/5-bit 32-elem GGML kinds */
__device__ __forceinline__ void cg_ggml_decode_32_packed(
    uint32_t abi_kind, const uint8_t* blk, uint32_t l,
    int* out_w_lo, int* out_w_hi, float* out_d, float* out_m
) {
    float d = 0.0f, m = 0.0f;
    uint32_t q_word = 0u;
    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_IQ4_NL) {
        d = cg_ggml_f16_le(blk);
        q_word = cg_ggml_le32(blk + 2u + l * 4u);
        if (abi_kind == CG_GGML_Q4_0) {
            *out_w_lo = (int)(q_word & 0x0F0F0F0Fu);
            *out_w_hi = (int)((q_word >> 4) & 0x0F0F0F0Fu);
            m = -8.0f * d;
        } else {
            *out_w_lo = cg_iq4nl_pack4(q_word & 0x0F0F0F0Fu);
            *out_w_hi = cg_iq4nl_pack4((q_word >> 4) & 0x0F0F0F0Fu);
        }
    } else if (abi_kind == CG_GGML_Q4_1) {
        d = cg_ggml_f16_le(blk);
        m = cg_ggml_f16_le(blk + 2u);
        q_word = cg_ggml_le32(blk + 4u + l * 4u);
        *out_w_lo = (int)(q_word & 0x0F0F0F0Fu);
        *out_w_hi = (int)((q_word >> 4) & 0x0F0F0F0Fu);
    } else if (abi_kind == CG_GGML_Q5_0) {
        d = cg_ggml_f16_le(blk);
        uint32_t qh = cg_ggml_le32(blk + 2u);
        q_word = cg_ggml_le32(blk + 6u + l * 4u);
        *out_w_lo = (int)((q_word & 0x0F0F0F0Fu) | cg_q5_hi_bytes(qh >> (4u * l)));
        *out_w_hi = (int)(((q_word >> 4) & 0x0F0F0F0Fu) | cg_q5_hi_bytes(qh >> (16u + 4u * l)));
        m = -16.0f * d;
    } else if (abi_kind == CG_GGML_Q5_1) {
        d = cg_ggml_f16_le(blk);
        m = cg_ggml_f16_le(blk + 2u);
        uint32_t qh = cg_ggml_le32(blk + 4u);
        q_word = cg_ggml_le32(blk + 8u + l * 4u);
        *out_w_lo = (int)((q_word & 0x0F0F0F0Fu) | cg_q5_hi_bytes(qh >> (4u * l)));
        *out_w_hi = (int)(((q_word >> 4) & 0x0F0F0F0Fu) | cg_q5_hi_bytes(qh >> (16u + 4u * l)));
    } else {
        d = cg_e8m0_to_fp32_half(__ldg(&blk[0]));
        q_word = cg_ggml_le32(blk + 1u + l * 4u);
        *out_w_lo = cg_mxfp4_pack4(q_word & 0x0F0F0F0Fu);
        *out_w_hi = cg_mxfp4_pack4((q_word >> 4) & 0x0F0F0F0Fu);
    }
    *out_d = d;
    *out_m = m;
}

template <int IS_SMEM>
__device__ __forceinline__ float cg_ggml_dot_tile_dp4a(
    uint32_t abi_kind,
    const int* __restrict__ Xq_i32,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ blk_base,
    uint32_t n_blks32,
    uint32_t lane
) {
    float acc = 0.0f;
    if (abi_kind == CG_GGML_Q8_0) {
        uint32_t g = lane >> 3;
        uint32_t l = lane & 7u;
        for (uint32_t sb = 0u; sb < n_blks32; sb += 4u) {
            if (sb + 3u < n_blks32) {
                const uint8_t* blk = blk_base + (size_t)(sb + g) * 34u;
                float d = cg_ggml_f16_le(blk);
                int q_w = (int)cg_ggml_le32(blk + 2u + l * 4u);
                int x_q = cg_load_act<IS_SMEM, int>(&Xq_i32[(sb + g) * 8u + l]);
                int idot = cg_dp4a(q_w, x_q, 0);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                if (l == 0u) {
                    acc = fmaf(d * cg_load_act<IS_SMEM, float2>(&Xds[sb + g]).x, (float)idot, acc);
                }
            } else {
                for (uint32_t b = sb; b < n_blks32; ++b) {
                    const uint8_t* blk = blk_base + (size_t)b * 34u;
                    float d = cg_ggml_f16_le(blk);
                    int q_w = (lane < 8u) ? (int)cg_ggml_le32(blk + 2u + lane * 4u) : 0;
                    int x_q = (lane < 8u) ? cg_load_act<IS_SMEM, int>(&Xq_i32[b * 8u + lane]) : 0;
                    int idot = (lane < 8u) ? cg_dp4a(q_w, x_q, 0) : 0;
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                    if (lane == 0u) {
                        acc = fmaf(d * cg_load_act<IS_SMEM, float2>(&Xds[b]).x, (float)idot, acc);
                    }
                }
                break;
            }
        }
        return acc;
    }

    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 || abi_kind == CG_GGML_Q5_0 ||
        abi_kind == CG_GGML_Q5_1 || abi_kind == CG_GGML_IQ4_NL || abi_kind == CG_GGML_MXFP4) {
        size_t bb = cg_ggml_32_block_bytes(abi_kind);
        uint32_t bi = lane >> 2;
        uint32_t l = lane & 3u;
        if (n_blks32 == 8u) {
            int w_lo = 0, w_hi = 0;
            float d_w = 0.0f, m_w = 0.0f;
            cg_ggml_decode_32_packed(abi_kind, blk_base + (size_t)bi * bb, l, &w_lo, &w_hi, &d_w, &m_w);
            int x_lo = cg_load_act<IS_SMEM, int>(&Xq_i32[bi * 8u + l]);
            int x_hi = cg_load_act<IS_SMEM, int>(&Xq_i32[bi * 8u + 4u + l]);
            int idot = cg_dp4a(w_lo, x_lo, 0);
            idot = cg_dp4a(w_hi, x_hi, idot);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            if (l == 0u) {
                float2 xds = cg_load_act<IS_SMEM, float2>(&Xds[bi]);
                acc += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
            }
        } else {
            for (uint32_t b = 0u; b < n_blks32; ++b) {
                int w_lo = 0, w_hi = 0;
                float d_w = 0.0f, m_w = 0.0f;
                if (lane < 4u) {
                    cg_ggml_decode_32_packed(abi_kind, blk_base + (size_t)b * bb, lane, &w_lo, &w_hi, &d_w, &m_w);
                }
                int x_lo = (lane < 4u) ? cg_load_act<IS_SMEM, int>(&Xq_i32[b * 8u + lane]) : 0;
                int x_hi = (lane < 4u) ? cg_load_act<IS_SMEM, int>(&Xq_i32[b * 8u + 4u + lane]) : 0;
                int idot = (lane < 4u) ? cg_dp4a(w_lo, x_lo, 0) : 0;
                if (lane < 4u) idot = cg_dp4a(w_hi, x_hi, idot);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                if (lane == 0u) {
                    float2 xds = cg_load_act<IS_SMEM, float2>(&Xds[b]);
                    acc += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
                }
            }
        }
        return acc;
    }

    if (abi_kind == CG_GGML_Q2_K) {
        float d = cg_ggml_f16_le(blk_base + 80u);
        float dmin = cg_ggml_f16_le(blk_base + 82u);
        uint32_t it = lane >> 3;
        uint32_t w = lane & 7u;
        uint32_t half_idx = (w >> 2) & 1u;
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            uint32_t q32 = cg_ggml_le32(blk_base + 16u + ch * 32u + w * 4u);
            uint32_t q2 = (q32 >> (it * 2u)) & 0x03030303u;
            int x_q = cg_load_act<IS_SMEM, int>(&Xq_i32[ch * 32u + it * 8u + w]);
            int idot = cg_dp4a((int)q2, x_q, 0);
            int xsum = cg_dp4a(0x01010101, x_q, 0);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 1);
            xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 2);
            if ((w & 3u) == 0u) {
                uint8_t sc = __ldg(&blk_base[ch * 8u + it * 2u + half_idx]);
                float dl = d * (float)(sc & 0x0Fu);
                float ml = dmin * (float)(sc >> 4);
                float dx = cg_load_act<IS_SMEM, float2>(&Xds[ch * 4u + it]).x;
                acc += dx * fmaf(dl, (float)idot, -ml * (float)xsum);
            }
        }
        return acc;
    }

    if (abi_kind == CG_GGML_Q3_K) {
        int8_t sc[16];
        cg_ggml_decode_q3k_scales(blk_base, sc);
        float d_all = cg_ggml_f16_le(blk_base + 108u);
        uint32_t it = lane >> 3;
        uint32_t w = lane & 7u;
        uint32_t half_idx = (w >> 2) & 1u;
        uint32_t hm32 = cg_ggml_le32(blk_base + w * 4u);
        float b_acc = 0.0f;
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            uint32_t q32 = cg_ggml_le32(blk_base + 32u + ch * 32u + w * 4u);
            int q3 = cg_q3k_pack4(q32, hm32, it, ch * 4u + it);
            int x_q = cg_load_act<IS_SMEM, int>(&Xq_i32[ch * 32u + it * 8u + w]);
            int idot = cg_dp4a(q3, x_q, 0);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            if ((w & 3u) == 0u) {
                float s = (float)sc[ch * 8u + it * 2u + half_idx] - 32.0f;
                float dx = cg_load_act<IS_SMEM, float2>(&Xds[ch * 4u + it]).x;
                b_acc = fmaf(s * dx, (float)idot, b_acc);
            }
        }
        return fmaf(d_all, b_acc, acc);
    }

    if (abi_kind == CG_GGML_Q4_K || abi_kind == CG_GGML_Q5_K) {
        uint32_t c = lane >> 3;
        uint32_t l = lane & 7u;
        float d = cg_ggml_f16_le(blk_base);
        float dmin = cg_ggml_f16_le(blk_base + 2u);
        uint8_t sc1_b, mn1_b, sc2_b, mn2_b;
        cg_ggml_decode_q4k_scale_min((int)(c * 2u), blk_base + 4u, &sc1_b, &mn1_b);
        cg_ggml_decode_q4k_scale_min((int)(c * 2u + 1u), blk_base + 4u, &sc2_b, &mn2_b);
        size_t qs_off = (abi_kind == CG_GGML_Q5_K) ? 48u : 16u;
        uint32_t q4 = cg_ggml_le32(blk_base + qs_off + lane * 4u);
        uint32_t hi_lo = 0u, hi_hi = 0u;
        if (abi_kind == CG_GGML_Q5_K) {
            uint32_t qh4 = cg_ggml_le32(blk_base + 16u + l * 4u);
            hi_lo = ((qh4 >> (2u * c)) & 0x01010101u) << 4;
            hi_hi = ((qh4 >> (2u * c + 1u)) & 0x01010101u) << 4;
        }
        int x_lo = cg_load_act<IS_SMEM, int>(&Xq_i32[c * 16u + l]);
        int x_hi = cg_load_act<IS_SMEM, int>(&Xq_i32[c * 16u + 8u + l]);
        int idot1 = cg_dp4a((int)((q4 & 0x0F0F0F0Fu) | hi_lo), x_lo, 0);
        int idot2 = cg_dp4a((int)(((q4 >> 4) & 0x0F0F0F0Fu) | hi_hi), x_hi, 0);
        idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 1);
        idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 2);
        idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 4);
        idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 1);
        idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 2);
        idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 4);
        if (l == 0u) {
            float2 xds1 = cg_load_act<IS_SMEM, float2>(&Xds[c * 2u]);
            float2 xds2 = cg_load_act<IS_SMEM, float2>(&Xds[c * 2u + 1u]);
            acc += fmaf(d * (float)sc1_b * xds1.x, (float)idot1, -dmin * (float)mn1_b * xds1.y);
            acc += fmaf(d * (float)sc2_b * xds2.x, (float)idot2, -dmin * (float)mn2_b * xds2.y);
        }
        return acc;
    }

    if (abi_kind == CG_GGML_Q6_K) {
        uint32_t h_idx = lane >> 4;
        uint32_t l_blk = (lane >> 3) & 1u;
        uint32_t is_c = (lane >> 2) & 1u;
        uint32_t sc_shift = (is_c + l_blk * 2u) * 8u;
        uint32_t qh_bit_base = l_blk * 2u;
        uint32_t x_base = h_idx * 128u + l_blk * 32u + (lane & 7u) * 4u;
        uint32_t ql_w = cg_ggml_le32(blk_base + lane * 4u);
        uint32_t qh_w = cg_ggml_le32(blk_base + 128u + ((h_idx << 3) | (lane & 7u)) * 4u);
        uint32_t sc_w0 = cg_ggml_le32(blk_base + 192u + h_idx * 8u);
        uint32_t sc_w1 = cg_ggml_le32(blk_base + 192u + (h_idx * 2u + 1u) * 4u);
        float d = cg_ggml_f16_le(blk_base + 208u);
        float s_lo = (float)(int8_t)((sc_w0 >> sc_shift) & 0xFFu);
        float s_hi = (float)(int8_t)((sc_w1 >> sc_shift) & 0xFFu);
        uint32_t u6_lo = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> qh_bit_base) & 0x03030303u) << 4);
        uint32_t u6_hi = ((ql_w >> 4) & 0x0F0F0F0Fu) | (((qh_w >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
        int q6_lo = (int)((u6_lo + 0x60606060u) ^ 0x80808080u);
        int q6_hi = (int)((u6_hi + 0x60606060u) ^ 0x80808080u);
        int x_lo = cg_load_act<IS_SMEM, int>(&Xq_i32[x_base >> 2]);
        int x_hi = cg_load_act<IS_SMEM, int>(&Xq_i32[(x_base + 64u) >> 2]);
        int d_lo = cg_dp4a(q6_lo, x_lo, 0);
        int d_hi = cg_dp4a(q6_hi, x_hi, 0);
        d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 1);
        d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 2);
        d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 1);
        d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 2);
        if ((lane & 3u) == 0u) {
            uint32_t q8_idx_lo = h_idx * 4u + l_blk;
            float dx_lo = cg_load_act<IS_SMEM, float2>(&Xds[q8_idx_lo]).x;
            float dx_hi = cg_load_act<IS_SMEM, float2>(&Xds[q8_idx_lo + 2u]).x;
            acc = fmaf(d, fmaf(s_lo * dx_lo, (float)d_lo, s_hi * dx_hi * (float)d_hi), acc);
        }
        return acc;
    }

    /* CG_GGML_IQ4_XS */
    uint32_t ib = lane >> 2;
    uint32_t l = lane & 3u;
    float d = cg_ggml_f16_le(blk_base);
    uint16_t scales_h = cg_ggml_le16(blk_base + 2u);
    uint32_t scales_l = cg_ggml_le32(blk_base + 4u);
    uint32_t ls = ((scales_l >> (4u * ib)) & 0x0Fu) | ((((uint32_t)scales_h >> (2u * ib)) & 3u) << 4);
    float dl = d * (float)((int)ls - 32);
    uint32_t q_w = cg_ggml_le32(blk_base + 8u + lane * 4u);
    int w_lo = cg_iq4nl_pack4(q_w & 0x0F0F0F0Fu);
    int w_hi = cg_iq4nl_pack4((q_w >> 4) & 0x0F0F0F0Fu);
    int x_lo = cg_load_act<IS_SMEM, int>(&Xq_i32[ib * 8u + l]);
    int x_hi = cg_load_act<IS_SMEM, int>(&Xq_i32[ib * 8u + 4u + l]);
    int idot = cg_dp4a(w_lo, x_lo, 0);
    idot = cg_dp4a(w_hi, x_hi, idot);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
    if (l == 0u) {
        acc = fmaf(dl * cg_load_act<IS_SMEM, float2>(&Xds[ib]).x, (float)idot, acc);
    }
    return acc;
}

#endif /* PRISM_HAL_CUDA_GGML_DP4A_COMMON_CUH */
