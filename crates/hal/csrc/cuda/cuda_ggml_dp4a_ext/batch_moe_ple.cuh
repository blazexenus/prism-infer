#pragma once
#ifndef PRISM_HAL_CUDA_GGML_DP4A_BATCH_MOE_PLE_CUH
#define PRISM_HAL_CUDA_GGML_DP4A_BATCH_MOE_PLE_CUH

#include "gemv_kernels.cuh"

/* ==================== Shared-Memory Tiled M=2..8 Batch GEMM ==================== */

__device__ __forceinline__ void cg_gemm_ggml_batch_tiled_device(
    uint32_t abi_kind,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t b0 = blockIdx.y * 8u;
    if (b0 >= batch_size) return;

    uint32_t nb = ((batch_size - b0) < 8u) ? (batch_size - b0) : 8u;
    bool row_active = (row < out_dim);
    const uint8_t* rb = row_active ? (W + (size_t)row * row_bytes) : NULL;

    __shared__ union {
        struct {
            int xq[8][64];
            float2 xds[8][8];
        } q8;
        float xf[8][256];
    } smem;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (cg_ggml_supports_dp4a(abi_kind, in_dim)) {
        for (uint32_t k_base = 0u; k_base < in_dim; k_base += 256u) {
            uint32_t rem = in_dim - k_base;
            uint32_t tile_blks32 = (rem >= 256u) ? 8u : (rem >> 5);
            for (uint32_t t = 0u; t < nb; ++t) {
                cg_smem_quantize_x_256(
                    X + (size_t)(b0 + t) * in_dim, k_base, tile_blks32,
                    warp, lane, smem.q8.xq[t], smem.q8.xds[t]);
            }
            __syncthreads();

            if (row_active) {
                const uint8_t* blk_base = rb + cg_ggml_elem_byte_off(abi_kind, k_base);
                if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 ||
                    abi_kind == CG_GGML_Q5_0 || abi_kind == CG_GGML_Q5_1 ||
                    abi_kind == CG_GGML_IQ4_NL || abi_kind == CG_GGML_MXFP4) {
                    size_t bb = cg_ggml_32_block_bytes(abi_kind);
                    if (tile_blks32 == 8u) {
                        uint32_t bi = lane >> 2;
                        uint32_t l = lane & 3u;
                        int w_lo = 0, w_hi = 0;
                        float d_w = 0.0f, m_w = 0.0f;
                        cg_ggml_decode_32_packed(abi_kind, blk_base + (size_t)bi * bb, l, &w_lo, &w_hi, &d_w, &m_w);
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (t < nb) {
                                int x_lo = smem.q8.xq[t][bi * 8u + l];
                                int x_hi = smem.q8.xq[t][bi * 8u + 4u + l];
                                int idot = cg_dp4a(w_lo, x_lo, 0);
                                idot = cg_dp4a(w_hi, x_hi, idot);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                                if (l == 0u) {
                                    float2 xds = smem.q8.xds[t][bi];
                                    acc[t] += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
                                }
                            }
                        }
                    } else {
                        for (uint32_t sb = 0u; sb < tile_blks32; ++sb) {
                            int w_lo = 0, w_hi = 0;
                            float d_w = 0.0f, m_w = 0.0f;
                            if (lane < 4u) {
                                cg_ggml_decode_32_packed(abi_kind, blk_base + (size_t)sb * bb, lane, &w_lo, &w_hi, &d_w, &m_w);
                            }
                            for (uint32_t t = 0u; t < nb; ++t) {
                                int x_lo = (lane < 4u) ? smem.q8.xq[t][sb * 8u + lane] : 0;
                                int x_hi = (lane < 4u) ? smem.q8.xq[t][sb * 8u + 4u + lane] : 0;
                                int idot = (lane < 4u) ? cg_dp4a(w_lo, x_lo, 0) : 0;
                                if (lane < 4u) idot = cg_dp4a(w_hi, x_hi, idot);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                                if (lane == 0u) {
                                    float2 xds = smem.q8.xds[t][sb];
                                    acc[t] += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
                                }
                            }
                        }
                    }
                } else if (abi_kind == CG_GGML_Q8_0) {
                    uint32_t g = lane >> 3;
                    uint32_t l = lane & 7u;
                    for (uint32_t sb = 0u; sb < tile_blks32; sb += 4u) {
                        if (sb + 3u < tile_blks32) {
                            const uint8_t* blk = blk_base + (size_t)(sb + g) * 34u;
                            float d = cg_ggml_f16_le(blk);
                            int q_w = (int)cg_ggml_le32(blk + 2u + l * 4u);
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                if (t < nb) {
                                    int idot = cg_dp4a(q_w, smem.q8.xq[t][(sb + g) * 8u + l], 0);
                                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                                    if (l == 0u) acc[t] = fmaf(d * smem.q8.xds[t][sb + g].x, (float)idot, acc[t]);
                                }
                            }
                        } else {
                            for (uint32_t b = sb; b < tile_blks32; ++b) {
                                const uint8_t* blk = blk_base + (size_t)b * 34u;
                                float d = cg_ggml_f16_le(blk);
                                int q_w = (lane < 8u) ? (int)cg_ggml_le32(blk + 2u + lane * 4u) : 0;
                                for (uint32_t t = 0u; t < nb; ++t) {
                                    int idot = (lane < 8u) ? cg_dp4a(q_w, smem.q8.xq[t][b * 8u + lane], 0) : 0;
                                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                                    if (lane == 0u) acc[t] = fmaf(d * smem.q8.xds[t][b].x, (float)idot, acc[t]);
                                }
                            }
                            break;
                        }
                    }
                } else if (abi_kind == CG_GGML_Q4_K || abi_kind == CG_GGML_Q5_K) {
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
                    int w_lo = (int)((q4 & 0x0F0F0F0Fu) | hi_lo);
                    int w_hi = (int)(((q4 >> 4) & 0x0F0F0F0Fu) | hi_hi);
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        if (t < nb) {
                            int idot1 = cg_dp4a(w_lo, smem.q8.xq[t][c * 16u + l], 0);
                            int idot2 = cg_dp4a(w_hi, smem.q8.xq[t][c * 16u + 8u + l], 0);
                            idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 1);
                            idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 2);
                            idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 4);
                            idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 1);
                            idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 2);
                            idot2 += __shfl_xor_sync(0xFFFFFFFFu, idot2, 4);
                            if (l == 0u) {
                                float2 xds1 = smem.q8.xds[t][c * 2u];
                                float2 xds2 = smem.q8.xds[t][c * 2u + 1u];
                                acc[t] += fmaf(d * (float)sc1_b * xds1.x, (float)idot1, -dmin * (float)mn1_b * xds1.y);
                                acc[t] += fmaf(d * (float)sc2_b * xds2.x, (float)idot2, -dmin * (float)mn2_b * xds2.y);
                            }
                        }
                    }
                } else if (abi_kind == CG_GGML_Q2_K) {
                    float d = cg_ggml_f16_le(blk_base + 80u);
                    float dmin = cg_ggml_f16_le(blk_base + 82u);
                    uint32_t it = lane >> 3;
                    uint32_t w = lane & 7u;
                    uint32_t half_idx = (w >> 2) & 1u;
                    for (uint32_t ch = 0u; ch < 2u; ++ch) {
                        uint32_t q32 = cg_ggml_le32(blk_base + 16u + ch * 32u + w * 4u);
                        int q2 = (int)((q32 >> (it * 2u)) & 0x03030303u);
                        uint8_t sc = __ldg(&blk_base[ch * 8u + it * 2u + half_idx]);
                        float dl = d * (float)(sc & 0x0Fu);
                        float ml = dmin * (float)(sc >> 4);
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (t < nb) {
                                int x_q = smem.q8.xq[t][ch * 32u + it * 8u + w];
                                int idot = cg_dp4a(q2, x_q, 0);
                                int xsum = cg_dp4a(0x01010101, x_q, 0);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                                xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 1);
                                xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 2);
                                if ((w & 3u) == 0u) {
                                    acc[t] += smem.q8.xds[t][ch * 4u + it].x * fmaf(dl, (float)idot, -ml * (float)xsum);
                                }
                            }
                        }
                    }
                } else if (abi_kind == CG_GGML_Q3_K) {
                    int8_t sc[16];
                    cg_ggml_decode_q3k_scales(blk_base, sc);
                    float d_all = cg_ggml_f16_le(blk_base + 108u);
                    uint32_t it = lane >> 3;
                    uint32_t w = lane & 7u;
                    uint32_t half_idx = (w >> 2) & 1u;
                    uint32_t hm32 = cg_ggml_le32(blk_base + w * 4u);
                    for (uint32_t ch = 0u; ch < 2u; ++ch) {
                        uint32_t q32 = cg_ggml_le32(blk_base + 32u + ch * 32u + w * 4u);
                        int q3 = cg_q3k_pack4(q32, hm32, it, ch * 4u + it);
                        float ds = d_all * ((float)sc[ch * 8u + it * 2u + half_idx] - 32.0f);
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (t < nb) {
                                int idot = cg_dp4a(q3, smem.q8.xq[t][ch * 32u + it * 8u + w], 0);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                                if ((w & 3u) == 0u) {
                                    acc[t] = fmaf(ds * smem.q8.xds[t][ch * 4u + it].x, (float)idot, acc[t]);
                                }
                            }
                        }
                    }
                } else if (abi_kind == CG_GGML_Q6_K) {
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
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        if (t < nb) {
                            int d_lo = cg_dp4a(q6_lo, smem.q8.xq[t][x_base >> 2], 0);
                            int d_hi = cg_dp4a(q6_hi, smem.q8.xq[t][(x_base + 64u) >> 2], 0);
                            d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 1);
                            d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, 2);
                            d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 1);
                            d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, 2);
                            if ((lane & 3u) == 0u) {
                                uint32_t q8_idx_lo = h_idx * 4u + l_blk;
                                float dx_lo = smem.q8.xds[t][q8_idx_lo].x;
                                float dx_hi = smem.q8.xds[t][q8_idx_lo + 2u].x;
                                acc[t] = fmaf(d, fmaf(s_lo * dx_lo, (float)d_lo, s_hi * dx_hi * (float)d_hi), acc[t]);
                            }
                        }
                    }
                } else {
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
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        if (t < nb) {
                            int idot = cg_dp4a(w_lo, smem.q8.xq[t][ib * 8u + l], 0);
                            idot = cg_dp4a(w_hi, smem.q8.xq[t][ib * 8u + 4u + l], idot);
                            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                            if (l == 0u) {
                                acc[t] = fmaf(dl * smem.q8.xds[t][ib].x, (float)idot, acc[t]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (uint32_t k_base = 0u; k_base < in_dim; k_base += 256u) {
            uint32_t rem = in_dim - k_base;
            uint32_t tile_len = (rem >= 256u) ? 256u : rem;
            for (uint32_t t = warp; t < nb; t += 4u) {
                const float* xt = X + (size_t)(b0 + t) * in_dim + k_base;
                for (uint32_t i = lane; i < tile_len; i += 32u) {
                    smem.xf[t][i] = __ldg(&xt[i]);
                }
            }
            __syncthreads();

            if (row_active) {
                if (abi_kind == CG_GGML_F16 || abi_kind == CG_GGML_BF16 || abi_kind == CG_GGML_F32) {
                    if (abi_kind == CG_GGML_F16 && (tile_len & 3u) == 0u && (((uintptr_t)(rb + (size_t)k_base * 2u)) & 7u) == 0u) {
                        const uint2* w4 = reinterpret_cast<const uint2*>(rb + (size_t)k_base * 2u);
                        uint32_t n4 = tile_len >> 2;
                        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                            uint2 q = __ldg(&w4[i4]);
                            __half2 h2[2];
                            memcpy(h2, &q, sizeof(h2));
                            float2 a = __half22float2(h2[0]);
                            float2 b2 = __half22float2(h2[1]);
                            uint32_t idx0 = i4 << 2;
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                if (t < nb) {
                                    float4 xv = *reinterpret_cast<const float4*>(&smem.xf[t][idx0]);
                                    acc[t] += a.x * xv.x + a.y * xv.y + b2.x * xv.z + b2.y * xv.w;
                                }
                            }
                        }
                    } else if (abi_kind == CG_GGML_F32 && (tile_len & 3u) == 0u && (((uintptr_t)(rb + (size_t)k_base * 4u)) & 15u) == 0u) {
                        const float4* w4 = reinterpret_cast<const float4*>(rb + (size_t)k_base * 4u);
                        uint32_t n4 = tile_len >> 2;
                        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                            float4 wv = __ldg(&w4[i4]);
                            uint32_t idx0 = i4 << 2;
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                if (t < nb) {
                                    float4 xv = *reinterpret_cast<const float4*>(&smem.xf[t][idx0]);
                                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                                }
                            }
                        }
                    } else {
                        for (uint32_t i = lane; i < tile_len; i += 32u) {
                            size_t k = (size_t)k_base + i;
                            float w;
                            if (abi_kind == CG_GGML_F16) w = cg_ggml_f16_le(rb + k * 2u);
                            else if (abi_kind == CG_GGML_BF16) w = cg_ggml_bf16_le(rb + k * 2u);
                            else w = cg_ggml_f32_le(rb + k * 4u);
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                if (t < nb) acc[t] = fmaf(w, smem.xf[t][i], acc[t]);
                            }
                        }
                    }
                } else {
                    const uint8_t* blk_base = rb + cg_ggml_elem_byte_off(abi_kind, k_base);
                    for (uint32_t t = 0u; t < nb; ++t) {
                        acc[t] = cg_ggml_dot_row_lane_acc<0>(abi_kind, smem.xf[t], blk_base, tile_len, lane, acc[t]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (row_active) {
        float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
        for (uint32_t t = 0u; t < nb; ++t) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)(b0 + t) * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void ck_gemm_ggml_batch_tiled(
    uint32_t abi_kind,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    cg_gemm_ggml_batch_tiled_device(
        abi_kind, X, W, B, Y, out_dim, in_dim, row_bytes, has_bias, add_residual, batch_size);
}

/* ==================== __dp4a External Tiered MoE Kernels ==================== */

__device__ __forceinline__ void cg_moe_ggml_ext_gate_up_device(
    const float* __restrict__ X,
    const CgExtExpertExecDesc* __restrict__ descs,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    uint32_t k_slot = blockIdx.y;
    CgExtExpertExecDesc d = descs[k_slot];
    if (d.gate_row_bytes == 0u || d.up_row_bytes == 0u) return;

    bool active = (r < mi);
    const uint8_t* wg = NULL;
    const uint8_t* wu = NULL;
    if (active) {
        if (d.split_gate_up != 0u) {
            wg = d.gate_w + (size_t)r * d.gate_row_bytes;
            wu = d.up_w + (size_t)r * d.up_row_bytes;
        } else if (d.interleaved_gate_up != 0u) {
            wg = d.gate_w + (size_t)(2u * r) * d.gate_row_bytes;
            wu = d.gate_w + (size_t)(2u * r + 1u) * d.gate_row_bytes;
        } else {
            wg = d.gate_w + (size_t)r * d.gate_row_bytes;
            wu = d.gate_w + (size_t)(mi + r) * d.gate_row_bytes;
        }
    }

    float g = 0.0f, u = 0.0f;
    if (cg_ggml_supports_dp4a(d.gate_ggml_kind, in_dim) &&
        cg_ggml_supports_dp4a(d.up_ggml_kind, in_dim)) {
        __shared__ int s_xq[64];
        __shared__ float2 s_xds[8];
        for (uint32_t k_base = 0u; k_base < in_dim; k_base += 256u) {
            uint32_t rem = in_dim - k_base;
            uint32_t tile_blks32 = (rem >= 256u) ? 8u : (rem >> 5);
            cg_smem_quantize_x_256(X, k_base, tile_blks32, warp, lane, s_xq, s_xds);
            __syncthreads();
            if (active) {
                g += cg_ggml_dot_tile_dp4a<1>(
                    d.gate_ggml_kind, s_xq, s_xds, wg + cg_ggml_elem_byte_off(d.gate_ggml_kind, k_base), tile_blks32, lane);
                u += cg_ggml_dot_tile_dp4a<1>(
                    d.up_ggml_kind, s_xq, s_xds, wu + cg_ggml_elem_byte_off(d.up_ggml_kind, k_base), tile_blks32, lane);
            }
            __syncthreads();
        }
    } else if (active) {
        g = cg_ggml_dot_row_lane(d.gate_ggml_kind, X, wg, in_dim, lane);
        u = cg_ggml_dot_row_lane(d.up_ggml_kind, X, wu, in_dim, lane);
    }

    if (active) {
        g = cg_warp_sum(g);
        u = cg_warp_sum(u);
        if (lane == 0u) {
            if (d.gate_bias) g += __ldg(&d.gate_bias[r]);
            if (d.up_bias) u += __ldg(&d.up_bias[r]);
            Out[(size_t)k_slot * mi + r] = cg_moe_act_mul(g, u, act_kind, swiglu_limit);
        }
    }
}

__device__ __forceinline__ void cg_moe_ggml_ext_down_reduce_device(
    const float* __restrict__ Act_all,
    const CgExtExpertExecDesc* __restrict__ descs,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    bool active = (r < out_dim);

    __shared__ int s_xq[64];
    __shared__ float2 s_xds[8];
    float sum = 0.0f;
    float bias_sum = 0.0f;

    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        CgExtExpertExecDesc d = descs[ks];
        if (d.down_row_bytes == 0u) continue;
        float ew = __ldg(&top_w[ks]);
        const float* x_k = Act_all + (size_t)ks * in_dim;
        const uint8_t* wr = active ? (d.down_w + (size_t)r * d.down_row_bytes) : NULL;

        float partial = 0.0f;
        if (cg_ggml_supports_dp4a(d.down_ggml_kind, in_dim)) {
            for (uint32_t k_base = 0u; k_base < in_dim; k_base += 256u) {
                uint32_t rem = in_dim - k_base;
                uint32_t tile_blks32 = (rem >= 256u) ? 8u : (rem >> 5);
                cg_smem_quantize_x_256(x_k, k_base, tile_blks32, warp, lane, s_xq, s_xds);
                __syncthreads();
                if (active) {
                    partial += cg_ggml_dot_tile_dp4a<1>(
                        d.down_ggml_kind, s_xq, s_xds, wr + cg_ggml_elem_byte_off(d.down_ggml_kind, k_base), tile_blks32, lane);
                }
                __syncthreads();
            }
        } else if (active) {
            partial = cg_ggml_dot_row_lane(d.down_ggml_kind, x_k, wr, in_dim, lane);
        }

        if (active) {
            sum = fmaf(partial, ew, sum);
            if (lane == 0u && d.down_bias) {
                bias_sum = fmaf(__ldg(&d.down_bias[r]), ew, bias_sum);
            }
        }
    }

    if (active) {
        sum = cg_warp_sum(sum);
        if (lane == 0u) {
            Out[r] = sum + bias_sum;
        }
    }
}

__global__ __launch_bounds__(128, 4) void ck_moe_ggml_ext_gate_up_dp4a(
    const float* __restrict__ X,
    const CgExtExpertExecDesc* __restrict__ descs,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t act_kind,
    float swiglu_limit
) {
    cg_moe_ggml_ext_gate_up_device(X, descs, Out, mi, in_dim, act_kind, swiglu_limit);
}

__global__ __launch_bounds__(128, 4) void ck_moe_ggml_ext_down_reduce_dp4a(
    const float* __restrict__ Act_all,
    const CgExtExpertExecDesc* __restrict__ descs,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t top_k
) {
    cg_moe_ggml_ext_down_reduce_device(Act_all, descs, top_w, Out, out_dim, in_dim, top_k);
}

#endif /* PRISM_HAL_CUDA_GGML_DP4A_BATCH_MOE_PLE_CUH */
