#pragma once
#ifndef PRISM_HAL_CUDA_GGML_BATCH_DP4A_CUH
#define PRISM_HAL_CUDA_GGML_BATCH_DP4A_CUH

/*
 * Direct Fused Q8_1 + __dp4a & Vectorized Multi-Batch GGML GEMM (2 <= B <= 16).
 *
 * Zero-shuffle intra-lane block-dot design:
 *  - Q4_K / Q5_K: 1 lane owns 1 full 64-elem chunk (2x uint4 qs), 4 lanes/block, 8 blocks/warp, 0 shuffles/token.
 *  - Q8_0:        1 lane owns 1 full 32-elem block via coalesced warp-private SMEM, 32 blocks/warp, 0 shuffles/token.
 *  - Q6_K:        1 lane owns 2x 16-elem scale groups via coalesced warp-private SMEM, 8 lanes/block, 4 blocks/warp, 0 shuffles/token.
 *  - F32/F16/BF16: vectorized float4/uint4 weight loads read ONCE across B tokens.
 *
 * Preserves 100% M=1..8 batch invariance (exact same Q8_1 + __dp4a block math as M=1)
 * with ZERO global FP16 dequant traffic and ZERO per-block activation re-quantization.
 */

#ifndef CG_BATCH_DP4A_MAX_B
#define CG_BATCH_DP4A_MAX_B 32u
#endif

__device__ __forceinline__ uint32_t cg_smem_u32_even(const uint32_t* sw32, uint32_t byte_off) {
    uint32_t wi = byte_off >> 2;
    if ((byte_off & 2u) == 0u) return sw32[wi];
    return (sw32[wi] >> 16) | (sw32[wi + 1u] << 16);
}

/* ==================== Q4_K x Q8_1 Zero-Shuffle Multi-Batch __dp4a GEMM ==================== */

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_q4_k_batch_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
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
    if (row >= out_dim) return;

    const uint8_t* rb = W + (size_t)row * row_bytes;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    uint32_t n_blocks = in_dim >> 8;
    size_t in_i32 = (size_t)(in_dim >> 2);
    size_t n_ds = (size_t)(in_dim >> 5);

    /* 4 lanes per Q4_K block (1 lane = 64 weights = 2x uint4 qs), 8 blocks in parallel per warp */
    uint32_t b_local = lane >> 2;
    uint32_t c = lane & 3u;
    uint32_t q_byte_off = 16u + c * 32u;

    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t bb = 0u; bb < n_blocks; bb += 8u) {
        uint32_t b = bb + b_local;
        if (b < n_blocks) {
            const uint8_t* blk = rb + (size_t)b * 144u;
            float d, dmin;
            uint32_t sc1, mn1, sc2, mn2;
            uint4 qa, qb;
            if ((((uintptr_t)blk) & 15u) == 0u) {
                uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                cg_q4k_scales_from_words(hdr.y, hdr.z, hdr.w, c, &sc1, &mn1, &sc2, &mn2);
                qa = __ldg(reinterpret_cast<const uint4*>(blk + q_byte_off));
                qb = __ldg(reinterpret_cast<const uint4*>(blk + q_byte_off + 16u));
            } else {
                d = cg_ggml_f16_le(blk);
                dmin = cg_ggml_f16_le(blk + 2u);
                uint8_t sc1_b, mn1_b, sc2_b, mn2_b;
                cg_ggml_decode_q4k_scale_min((int)(c * 2u), blk + 4u, &sc1_b, &mn1_b);
                cg_ggml_decode_q4k_scale_min((int)(c * 2u + 1u), blk + 4u, &sc2_b, &mn2_b);
                sc1 = sc1_b; mn1 = mn1_b; sc2 = sc2_b; mn2 = mn2_b;
                const uint8_t* qp = blk + q_byte_off;
                qa.x = cg_ggml_le32(qp);      qa.y = cg_ggml_le32(qp + 4u);
                qa.z = cg_ggml_le32(qp + 8u); qa.w = cg_ggml_le32(qp + 12u);
                qb.x = cg_ggml_le32(qp + 16u); qb.y = cg_ggml_le32(qp + 20u);
                qb.z = cg_ggml_le32(qp + 24u); qb.w = cg_ggml_le32(qp + 28u);
            }

            float d_sc1 = d * (float)sc1;
            float dm_mn1 = -dmin * (float)mn1;
            float d_sc2 = d * (float)sc2;
            float dm_mn2 = -dmin * (float)mn2;

            size_t x_off = (size_t)b * 64u + (size_t)c * 16u;
            size_t ds_off = (size_t)b * 8u + (size_t)c * 2u;

            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t x_base = (size_t)t * in_i32 + x_off;
                    int4 xlo0 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base]));
                    int4 xlo1 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 4u]));
                    int idot1 = cg_dp4a((int)(qa.x & 0x0F0F0F0Fu), xlo0.x,
                                cg_dp4a((int)(qa.y & 0x0F0F0F0Fu), xlo0.y,
                                cg_dp4a((int)(qa.z & 0x0F0F0F0Fu), xlo0.z,
                                cg_dp4a((int)(qa.w & 0x0F0F0F0Fu), xlo0.w,
                                cg_dp4a((int)(qb.x & 0x0F0F0F0Fu), xlo1.x,
                                cg_dp4a((int)(qb.y & 0x0F0F0F0Fu), xlo1.y,
                                cg_dp4a((int)(qb.z & 0x0F0F0F0Fu), xlo1.z,
                                cg_dp4a((int)(qb.w & 0x0F0F0F0Fu), xlo1.w, 0))))))));

                    int4 xhi0 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 8u]));
                    int4 xhi1 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 12u]));
                    int idot2 = cg_dp4a((int)((qa.x >> 4) & 0x0F0F0F0Fu), xhi0.x,
                                cg_dp4a((int)((qa.y >> 4) & 0x0F0F0F0Fu), xhi0.y,
                                cg_dp4a((int)((qa.z >> 4) & 0x0F0F0F0Fu), xhi0.z,
                                cg_dp4a((int)((qa.w >> 4) & 0x0F0F0F0Fu), xhi0.w,
                                cg_dp4a((int)((qb.x >> 4) & 0x0F0F0F0Fu), xhi1.x,
                                cg_dp4a((int)((qb.y >> 4) & 0x0F0F0F0Fu), xhi1.y,
                                cg_dp4a((int)((qb.z >> 4) & 0x0F0F0F0Fu), xhi1.z,
                                cg_dp4a((int)((qb.w >> 4) & 0x0F0F0F0Fu), xhi1.w, 0))))))));

                    size_t ds_idx = (size_t)t * n_ds + ds_off;
                    float2 xds1 = __ldg(&Xds[ds_idx]);
                    float2 xds2 = __ldg(&Xds[ds_idx + 1u]);
                    acc[t] += fmaf(d_sc1 * xds1.x, (float)idot1, dm_mn1 * xds1.y)
                            + fmaf(d_sc2 * xds2.x, (float)idot2, dm_mn2 * xds2.y);
                }
            }
        }
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

/* ==================== Q8_0 x Q8_1 Zero-Shuffle Multi-Batch __dp4a GEMM ==================== */

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_q8_0_batch_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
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
    if (row >= out_dim) return;

    /* Warp-private coalesced staging for 32 Q8_0 blocks (32 * 34 = 1088 bytes = 272 uint32s) */
    __shared__ uint32_t s_w[4][272];
    uint32_t* sw32 = s_w[warp];

    const uint8_t* rb = W + (size_t)row * row_bytes;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    uint32_t n_blocks = in_dim >> 5;
    size_t in_i32 = (size_t)(in_dim >> 2);

    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 32u) {
        uint32_t n_cur = ((n_blocks - b0) < 32u) ? (n_blocks - b0) : 32u;
        uint32_t cur_bytes = n_cur * 34u;
        const uint8_t* blk_start = rb + (size_t)b0 * 34u;

        if ((((uintptr_t)blk_start) & 3u) == 0u && (cur_bytes & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk_start);
            uint32_t n32 = cur_bytes >> 2;
            for (uint32_t i = lane; i < n32; i += 32u) {
                sw32[i] = __ldg(&p32[i]);
            }
        } else if ((((uintptr_t)blk_start) & 1u) == 0u) {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_start);
            uint16_t* sw16 = reinterpret_cast<uint16_t*>(sw32);
            uint32_t n16 = cur_bytes >> 1;
            for (uint32_t i = lane; i < n16; i += 32u) {
                sw16[i] = __ldg(&p16[i]);
            }
        } else {
            uint8_t* sw8 = reinterpret_cast<uint8_t*>(sw32);
            for (uint32_t i = lane; i < cur_bytes; i += 32u) {
                sw8[i] = __ldg(&blk_start[i]);
            }
        }
        __syncwarp();

        if (lane < n_cur) {
            uint32_t b = b0 + lane;
            uint32_t wi = (lane * 34u) >> 2;
            float d;
            int q0, q1, q2, q3, q4, q5, q6, q7;
            if ((lane & 1u) == 0u) {
                uint32_t v0 = sw32[wi];
                uint32_t v1 = sw32[wi + 1u];
                uint32_t v2 = sw32[wi + 2u];
                uint32_t v3 = sw32[wi + 3u];
                uint32_t v4 = sw32[wi + 4u];
                uint32_t v5 = sw32[wi + 5u];
                uint32_t v6 = sw32[wi + 6u];
                uint32_t v7 = sw32[wi + 7u];
                uint32_t v8 = sw32[wi + 8u];
                d = __half2float(__ushort_as_half((uint16_t)(v0 & 0xFFFFu)));
                q0 = (int)((v0 >> 16) | (v1 << 16));
                q1 = (int)((v1 >> 16) | (v2 << 16));
                q2 = (int)((v2 >> 16) | (v3 << 16));
                q3 = (int)((v3 >> 16) | (v4 << 16));
                q4 = (int)((v4 >> 16) | (v5 << 16));
                q5 = (int)((v5 >> 16) | (v6 << 16));
                q6 = (int)((v6 >> 16) | (v7 << 16));
                q7 = (int)((v7 >> 16) | (v8 << 16));
            } else {
                uint32_t v0 = sw32[wi];
                d = __half2float(__ushort_as_half((uint16_t)(v0 >> 16)));
                q0 = (int)sw32[wi + 1u];
                q1 = (int)sw32[wi + 2u];
                q2 = (int)sw32[wi + 3u];
                q3 = (int)sw32[wi + 4u];
                q4 = (int)sw32[wi + 5u];
                q5 = (int)sw32[wi + 6u];
                q6 = (int)sw32[wi + 7u];
                q7 = (int)sw32[wi + 8u];
            }

            size_t x_off = (size_t)b * 8u;
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t x_base = (size_t)t * in_i32 + x_off;
                    int4 x0 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base]));
                    int4 x1 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 4u]));
                    int idot = cg_dp4a(q0, x0.x, cg_dp4a(q1, x0.y, cg_dp4a(q2, x0.z, cg_dp4a(q3, x0.w,
                               cg_dp4a(q4, x1.x, cg_dp4a(q5, x1.y, cg_dp4a(q6, x1.z, cg_dp4a(q7, x1.w, 0))))))));
                    float dx = __ldg(&Xds[(size_t)t * n_blocks + b]).x;
                    acc[t] = fmaf(d * dx, (float)idot, acc[t]);
                }
            }
        }
        __syncwarp();
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

/* ==================== Q6_K x Q8_1 Zero-Shuffle Multi-Batch __dp4a GEMM ==================== */

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_q6_k_batch_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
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
    if (row >= out_dim) return;

    /* Warp-private coalesced staging for 4 Q6_K blocks (4 * 210 = 840 bytes = 210 uint32s) */
    __shared__ uint32_t s_w[4][210];
    uint32_t* sw32 = s_w[warp];

    const uint8_t* rb = W + (size_t)row * row_bytes;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    uint32_t n_blocks = in_dim >> 8;
    size_t in_i32 = (size_t)(in_dim >> 2);
    size_t n_ds = (size_t)(in_dim >> 5);

    /* 8 lanes per Q6_K block (1 lane = 16 lo + 16 hi weights = 2 scale groups), 4 blocks/warp */
    uint32_t b_local = lane >> 3;
    uint32_t g8 = lane & 7u;
    uint32_t h_idx = g8 >> 2;
    uint32_t l_blk = (g8 >> 1) & 1u;
    uint32_t is_c = g8 & 1u;
    uint32_t sc_shift = (is_c + l_blk * 2u) * 8u;
    uint32_t qh_bit_base = l_blk * 2u;
    uint32_t x_base = h_idx * 128u + l_blk * 32u + is_c * 16u;
    uint32_t ql_rel = h_idx * 64u + l_blk * 32u + is_c * 16u;
    uint32_t qh_rel = 128u + h_idx * 32u + is_c * 16u;

    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 4u) {
        uint32_t n_cur = ((n_blocks - b0) < 4u) ? (n_blocks - b0) : 4u;
        uint32_t cur_bytes = n_cur * 210u;
        const uint8_t* blk_start = rb + (size_t)b0 * 210u;

        if ((((uintptr_t)blk_start) & 3u) == 0u && (cur_bytes & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk_start);
            uint32_t n32 = cur_bytes >> 2;
            for (uint32_t i = lane; i < n32; i += 32u) {
                sw32[i] = __ldg(&p32[i]);
            }
        } else if ((((uintptr_t)blk_start) & 1u) == 0u) {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_start);
            uint16_t* sw16 = reinterpret_cast<uint16_t*>(sw32);
            uint32_t n16 = cur_bytes >> 1;
            for (uint32_t i = lane; i < n16; i += 32u) {
                sw16[i] = __ldg(&p16[i]);
            }
        } else {
            uint8_t* sw8 = reinterpret_cast<uint8_t*>(sw32);
            for (uint32_t i = lane; i < cur_bytes; i += 32u) {
                sw8[i] = __ldg(&blk_start[i]);
            }
        }
        __syncwarp();

        if (b_local < n_cur) {
            uint32_t b = b0 + b_local;
            uint32_t blk_off = b_local * 210u;

            uint32_t ql0 = cg_smem_u32_even(sw32, blk_off + ql_rel);
            uint32_t ql1 = cg_smem_u32_even(sw32, blk_off + ql_rel + 4u);
            uint32_t ql2 = cg_smem_u32_even(sw32, blk_off + ql_rel + 8u);
            uint32_t ql3 = cg_smem_u32_even(sw32, blk_off + ql_rel + 12u);

            uint32_t qh0 = cg_smem_u32_even(sw32, blk_off + qh_rel);
            uint32_t qh1 = cg_smem_u32_even(sw32, blk_off + qh_rel + 4u);
            uint32_t qh2 = cg_smem_u32_even(sw32, blk_off + qh_rel + 8u);
            uint32_t qh3 = cg_smem_u32_even(sw32, blk_off + qh_rel + 12u);

            uint32_t sc_w0 = cg_smem_u32_even(sw32, blk_off + 192u + h_idx * 8u);
            uint32_t sc_w1 = cg_smem_u32_even(sw32, blk_off + 196u + h_idx * 8u);
            uint32_t d_word = sw32[(blk_off + 208u) >> 2];
            uint16_t d_bits = ((blk_off + 208u) & 2u) ? (uint16_t)(d_word >> 16) : (uint16_t)(d_word & 0xFFFFu);
            float d = __half2float(__ushort_as_half(d_bits));
            float ds_lo = d * (float)(int8_t)((sc_w0 >> sc_shift) & 0xFFu);
            float ds_hi = d * (float)(int8_t)((sc_w1 >> sc_shift) & 0xFFu);

            uint32_t u6_lo0 = (ql0 & 0x0F0F0F0Fu) | (((qh0 >> qh_bit_base) & 0x03030303u) << 4);
            uint32_t u6_lo1 = (ql1 & 0x0F0F0F0Fu) | (((qh1 >> qh_bit_base) & 0x03030303u) << 4);
            uint32_t u6_lo2 = (ql2 & 0x0F0F0F0Fu) | (((qh2 >> qh_bit_base) & 0x03030303u) << 4);
            uint32_t u6_lo3 = (ql3 & 0x0F0F0F0Fu) | (((qh3 >> qh_bit_base) & 0x03030303u) << 4);
            int q6_lo0 = (int)((u6_lo0 + 0x60606060u) ^ 0x80808080u);
            int q6_lo1 = (int)((u6_lo1 + 0x60606060u) ^ 0x80808080u);
            int q6_lo2 = (int)((u6_lo2 + 0x60606060u) ^ 0x80808080u);
            int q6_lo3 = (int)((u6_lo3 + 0x60606060u) ^ 0x80808080u);

            uint32_t u6_hi0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
            uint32_t u6_hi1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
            uint32_t u6_hi2 = ((ql2 >> 4) & 0x0F0F0F0Fu) | (((qh2 >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
            uint32_t u6_hi3 = ((ql3 >> 4) & 0x0F0F0F0Fu) | (((qh3 >> (qh_bit_base + 4u)) & 0x03030303u) << 4);
            int q6_hi0 = (int)((u6_hi0 + 0x60606060u) ^ 0x80808080u);
            int q6_hi1 = (int)((u6_hi1 + 0x60606060u) ^ 0x80808080u);
            int q6_hi2 = (int)((u6_hi2 + 0x60606060u) ^ 0x80808080u);
            int q6_hi3 = (int)((u6_hi3 + 0x60606060u) ^ 0x80808080u);

            size_t x_lo_off = (size_t)b * 64u + (x_base >> 2);
            size_t x_hi_off = (size_t)b * 64u + ((x_base + 64u) >> 2);
            size_t ds_off = (size_t)b * 8u + h_idx * 4u + l_blk;

            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t xt_base = (size_t)t * in_i32;
                    int4 xlo = __ldg(reinterpret_cast<const int4*>(&Xq_i32[xt_base + x_lo_off]));
                    int4 xhi = __ldg(reinterpret_cast<const int4*>(&Xq_i32[xt_base + x_hi_off]));
                    int d_lo = cg_dp4a(q6_lo0, xlo.x, cg_dp4a(q6_lo1, xlo.y, cg_dp4a(q6_lo2, xlo.z, cg_dp4a(q6_lo3, xlo.w, 0))));
                    int d_hi = cg_dp4a(q6_hi0, xhi.x, cg_dp4a(q6_hi1, xhi.y, cg_dp4a(q6_hi2, xhi.z, cg_dp4a(q6_hi3, xhi.w, 0))));
                    size_t q8_idx_lo = (size_t)t * n_ds + ds_off;
                    float dx_lo = __ldg(&Xds[q8_idx_lo]).x;
                    float dx_hi = __ldg(&Xds[q8_idx_lo + 2u]).x;
                    acc[t] += fmaf(ds_lo * dx_lo, (float)d_lo, ds_hi * dx_hi * (float)d_hi);
                }
            }
        }
        __syncwarp();
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

/* ==================== Q5_K x Q8_1 Zero-Shuffle Multi-Batch __dp4a GEMM ==================== */

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_q5_k_batch_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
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
    if (row >= out_dim) return;

    const uint8_t* rb = W + (size_t)row * row_bytes;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    uint32_t n_blocks = in_dim >> 8;
    size_t in_i32 = (size_t)(in_dim >> 2);
    size_t n_ds = (size_t)(in_dim >> 5);

    uint32_t b_local = lane >> 2;
    uint32_t c = lane & 3u;
    uint32_t qs_off = 48u + c * 32u;

    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t bb = 0u; bb < n_blocks; bb += 8u) {
        uint32_t b = bb + b_local;
        if (b < n_blocks) {
            const uint8_t* blk = rb + (size_t)b * 176u;
            float d, dmin;
            uint32_t sc1, mn1, sc2, mn2;
            uint4 qha, qhb, qa, qb;
            if ((((uintptr_t)blk) & 15u) == 0u) {
                uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                cg_q4k_scales_from_words(hdr.y, hdr.z, hdr.w, c, &sc1, &mn1, &sc2, &mn2);
                qha = __ldg(reinterpret_cast<const uint4*>(blk + 16u));
                qhb = __ldg(reinterpret_cast<const uint4*>(blk + 32u));
                qa = __ldg(reinterpret_cast<const uint4*>(blk + qs_off));
                qb = __ldg(reinterpret_cast<const uint4*>(blk + qs_off + 16u));
            } else {
                d = cg_ggml_f16_le(blk);
                dmin = cg_ggml_f16_le(blk + 2u);
                uint8_t sc1_b, mn1_b, sc2_b, mn2_b;
                cg_ggml_decode_q4k_scale_min((int)(c * 2u), blk + 4u, &sc1_b, &mn1_b);
                cg_ggml_decode_q4k_scale_min((int)(c * 2u + 1u), blk + 4u, &sc2_b, &mn2_b);
                sc1 = sc1_b; mn1 = mn1_b; sc2 = sc2_b; mn2 = mn2_b;
                qha.x = cg_ggml_le32(blk + 16u); qha.y = cg_ggml_le32(blk + 20u);
                qha.z = cg_ggml_le32(blk + 24u); qha.w = cg_ggml_le32(blk + 28u);
                qhb.x = cg_ggml_le32(blk + 32u); qhb.y = cg_ggml_le32(blk + 36u);
                qhb.z = cg_ggml_le32(blk + 40u); qhb.w = cg_ggml_le32(blk + 44u);
                const uint8_t* qp = blk + qs_off;
                qa.x = cg_ggml_le32(qp);      qa.y = cg_ggml_le32(qp + 4u);
                qa.z = cg_ggml_le32(qp + 8u); qa.w = cg_ggml_le32(qp + 12u);
                qb.x = cg_ggml_le32(qp + 16u); qb.y = cg_ggml_le32(qp + 20u);
                qb.z = cg_ggml_le32(qp + 24u); qb.w = cg_ggml_le32(qp + 28u);
            }

            uint32_t sh_lo = 2u * c;
            uint32_t sh_hi = 2u * c + 1u;
            float d_sc1 = d * (float)sc1;
            float dm_mn1 = -dmin * (float)mn1;
            float d_sc2 = d * (float)sc2;
            float dm_mn2 = -dmin * (float)mn2;

            size_t x_off = (size_t)b * 64u + (size_t)c * 16u;
            size_t ds_off = (size_t)b * 8u + (size_t)c * 2u;

            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t x_base = (size_t)t * in_i32 + x_off;
                    int4 xlo0 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base]));
                    int4 xlo1 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 4u]));
                    int idot1 = cg_dp4a((int)((qa.x & 0x0F0F0F0Fu) | (((qha.x >> sh_lo) & 0x01010101u) << 4)), xlo0.x,
                                cg_dp4a((int)((qa.y & 0x0F0F0F0Fu) | (((qha.y >> sh_lo) & 0x01010101u) << 4)), xlo0.y,
                                cg_dp4a((int)((qa.z & 0x0F0F0F0Fu) | (((qha.z >> sh_lo) & 0x01010101u) << 4)), xlo0.z,
                                cg_dp4a((int)((qa.w & 0x0F0F0F0Fu) | (((qha.w >> sh_lo) & 0x01010101u) << 4)), xlo0.w,
                                cg_dp4a((int)((qb.x & 0x0F0F0F0Fu) | (((qhb.x >> sh_lo) & 0x01010101u) << 4)), xlo1.x,
                                cg_dp4a((int)((qb.y & 0x0F0F0F0Fu) | (((qhb.y >> sh_lo) & 0x01010101u) << 4)), xlo1.y,
                                cg_dp4a((int)((qb.z & 0x0F0F0F0Fu) | (((qhb.z >> sh_lo) & 0x01010101u) << 4)), xlo1.z,
                                cg_dp4a((int)((qb.w & 0x0F0F0F0Fu) | (((qhb.w >> sh_lo) & 0x01010101u) << 4)), xlo1.w, 0))))))));

                    int4 xhi0 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 8u]));
                    int4 xhi1 = __ldg(reinterpret_cast<const int4*>(&Xq_i32[x_base + 12u]));
                    int idot2 = cg_dp4a((int)(((qa.x >> 4) & 0x0F0F0F0Fu) | (((qha.x >> sh_hi) & 0x01010101u) << 4)), xhi0.x,
                                cg_dp4a((int)(((qa.y >> 4) & 0x0F0F0F0Fu) | (((qha.y >> sh_hi) & 0x01010101u) << 4)), xhi0.y,
                                cg_dp4a((int)(((qa.z >> 4) & 0x0F0F0F0Fu) | (((qha.z >> sh_hi) & 0x01010101u) << 4)), xhi0.z,
                                cg_dp4a((int)(((qa.w >> 4) & 0x0F0F0F0Fu) | (((qha.w >> sh_hi) & 0x01010101u) << 4)), xhi0.w,
                                cg_dp4a((int)(((qb.x >> 4) & 0x0F0F0F0Fu) | (((qhb.x >> sh_hi) & 0x01010101u) << 4)), xhi1.x,
                                cg_dp4a((int)(((qb.y >> 4) & 0x0F0F0F0Fu) | (((qhb.y >> sh_hi) & 0x01010101u) << 4)), xhi1.y,
                                cg_dp4a((int)(((qb.z >> 4) & 0x0F0F0F0Fu) | (((qhb.z >> sh_hi) & 0x01010101u) << 4)), xhi1.z,
                                cg_dp4a((int)(((qb.w >> 4) & 0x0F0F0F0Fu) | (((qhb.w >> sh_hi) & 0x01010101u) << 4)), xhi1.w, 0))))))));

                    size_t ds_idx = (size_t)t * n_ds + ds_off;
                    float2 xds1 = __ldg(&Xds[ds_idx]);
                    float2 xds2 = __ldg(&Xds[ds_idx + 1u]);
                    acc[t] += fmaf(d_sc1 * xds1.x, (float)idot1, dm_mn1 * xds1.y)
                            + fmaf(d_sc2 * xds2.x, (float)idot2, dm_mn2 * xds2.y);
                }
            }
        }
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

/* ==================== Generic Pre-Quantized GGML Q8_1 __dp4a Batch GEMM ==================== */

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 4) void ck_gemm_ggml_generic_batch_dp4a(
    uint32_t abi_kind,
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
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
    if (row >= out_dim) return;

    const uint8_t* rb = W + (size_t)row * row_bytes;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    size_t in_i32 = (size_t)(in_dim >> 2);
    size_t n_ds = (size_t)(in_dim >> 5);

    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    if (abi_kind == CG_GGML_Q4_0 || abi_kind == CG_GGML_Q4_1 ||
        abi_kind == CG_GGML_Q5_0 || abi_kind == CG_GGML_Q5_1 ||
        abi_kind == CG_GGML_IQ4_NL || abi_kind == CG_GGML_MXFP4) {
        size_t bb = cg_ggml_32_block_bytes(abi_kind);
        uint32_t n_blocks = in_dim >> 5;
        uint32_t bi = lane >> 2;
        uint32_t l = lane & 3u;
        uint32_t b = 0u;
        for (; b + 7u < n_blocks; b += 8u) {
            int w_lo = 0, w_hi = 0;
            float d_w = 0.0f, m_w = 0.0f;
            cg_ggml_decode_32_packed(abi_kind, rb + (size_t)(b + bi) * bb, l, &w_lo, &w_hi, &d_w, &m_w);
            size_t x_off = (size_t)(b + bi) * 8u + l;
            size_t ds_off = (size_t)(b + bi);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t xt_base = (size_t)t * in_i32 + x_off;
                    int x_lo = __ldg(&Xq_i32[xt_base]);
                    int x_hi = __ldg(&Xq_i32[xt_base + 4u]);
                    int idot = cg_dp4a(w_lo, x_lo, 0);
                    idot = cg_dp4a(w_hi, x_hi, idot);
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                    if (l == 0u) {
                        float2 xds = __ldg(&Xds[(size_t)t * n_ds + ds_off]);
                        acc[t] += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
                    }
                }
            }
        }
        for (; b < n_blocks; ++b) {
            int w_lo = 0, w_hi = 0;
            float d_w = 0.0f, m_w = 0.0f;
            if (lane < 4u) {
                cg_ggml_decode_32_packed(abi_kind, rb + (size_t)b * bb, lane, &w_lo, &w_hi, &d_w, &m_w);
            }
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t xt_base = (size_t)t * in_i32 + (size_t)b * 8u;
                    int x_lo = (lane < 4u) ? __ldg(&Xq_i32[xt_base + lane]) : 0;
                    int x_hi = (lane < 4u) ? __ldg(&Xq_i32[xt_base + 4u + lane]) : 0;
                    int idot = (lane < 4u) ? cg_dp4a(w_lo, x_lo, 0) : 0;
                    if (lane < 4u) idot = cg_dp4a(w_hi, x_hi, idot);
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                    if (lane == 0u) {
                        float2 xds = __ldg(&Xds[(size_t)t * n_ds + b]);
                        acc[t] += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
                    }
                }
            }
        }
    } else {
        size_t bb = cg_ggml_block_bytes_25(abi_kind);
        uint32_t n_blocks = in_dim >> 8;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * bb;
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    acc[t] += cg_ggml_dot_tile_dp4a<0>(
                        abi_kind,
                        Xq_i32 + (size_t)t * in_i32 + (size_t)b * 64u,
                        Xds + (size_t)t * n_ds + (size_t)b * 8u,
                        blk, 8u, lane);
                }
            }
        }
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

/* ==================== Vectorized F32 / F16 / BF16 Multi-Batch GEMM ==================== */

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_f32_batch_vec(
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
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * warps_per_blk + warp;
    if (row >= out_dim) return;

    const uint8_t* Wrow = W + (size_t)row * row_bytes;
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    if ((in_dim & 3u) == 0u && (((uintptr_t)X) & 15u) == 0u && (((uintptr_t)Wrow) & 15u) == 0u) {
        const float4* W4 = reinterpret_cast<const float4*>(Wrow);
        const float4* X4 = reinterpret_cast<const float4*>(X);
        uint32_t in4 = in_dim >> 2;
        for (uint32_t i = lane; i < in4; i += 32u) {
            float4 wv = __ldg(&W4[i]);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    float4 xv = __ldg(&X4[(size_t)t * in4 + i]);
                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float wv = cg_ggml_f32_le(Wrow + (size_t)i * 4u);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    acc[t] = fmaf(wv, __ldg(&X[(size_t)t * in_dim + i]), acc[t]);
                }
            }
        }
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_f16_batch_vec(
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
    if (row >= out_dim) return;

    const uint8_t* Wrow = W + (size_t)row * row_bytes;
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    if ((in_dim & 7u) == 0u && (((uintptr_t)X) & 15u) == 0u && (((uintptr_t)Wrow) & 15u) == 0u) {
        const uint4* W8 = reinterpret_cast<const uint4*>(Wrow);
        const float4* X4 = reinterpret_cast<const float4*>(X);
        uint32_t in8 = in_dim >> 3;
        size_t in4 = (size_t)(in_dim >> 2);
        for (uint32_t i = lane; i < in8; i += 32u) {
            uint4 q = __ldg(&W8[i]);
            __half2 h2[4];
            memcpy(h2, &q, sizeof(h2));
            float2 a = __half22float2(h2[0]);
            float2 b2 = __half22float2(h2[1]);
            float2 c = __half22float2(h2[2]);
            float2 d = __half22float2(h2[3]);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t xb_off = (size_t)t * in4 + (size_t)i * 2u;
                    float4 xa = __ldg(&X4[xb_off]);
                    float4 xb = __ldg(&X4[xb_off + 1u]);
                    acc[t] += a.x * xa.x + a.y * xa.y + b2.x * xa.z + b2.y * xa.w
                            + c.x * xb.x + c.y * xb.y + d.x * xb.z + d.y * xb.w;
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float wv = cg_ggml_f16_le(Wrow + (size_t)i * 2u);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    acc[t] = fmaf(wv, __ldg(&X[(size_t)t * in_dim + i]), acc[t]);
                }
            }
        }
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_ggml_bf16_batch_vec(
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
    if (row >= out_dim) return;

    const uint8_t* Wrow = W + (size_t)row * row_bytes;
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    if ((in_dim & 7u) == 0u && (((uintptr_t)X) & 15u) == 0u && (((uintptr_t)Wrow) & 15u) == 0u) {
        const uint4* W8 = reinterpret_cast<const uint4*>(Wrow);
        const float4* X4 = reinterpret_cast<const float4*>(X);
        uint32_t in8 = in_dim >> 3;
        size_t in4 = (size_t)(in_dim >> 2);
        for (uint32_t i = lane; i < in8; i += 32u) {
            uint4 q = __ldg(&W8[i]);
            float2 a = cg_bf16x2_to_float2(q.x);
            float2 b2 = cg_bf16x2_to_float2(q.y);
            float2 c = cg_bf16x2_to_float2(q.z);
            float2 d = cg_bf16x2_to_float2(q.w);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    size_t xb_off = (size_t)t * in4 + (size_t)i * 2u;
                    float4 xa = __ldg(&X4[xb_off]);
                    float4 xb = __ldg(&X4[xb_off + 1u]);
                    acc[t] += a.x * xa.x + a.y * xa.y + b2.x * xa.z + b2.y * xa.w
                            + c.x * xb.x + c.y * xb.y + d.x * xb.z + d.y * xb.w;
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float wv = cg_ggml_bf16_le(Wrow + (size_t)i * 2u);
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    acc[t] = fmaf(wv, __ldg(&X[(size_t)t * in_dim + i]), acc[t]);
                }
            }
        }
    }

    float bias_v = has_bias ? __ldg(&B[row]) : 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) {
        if (t < batch_size) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                size_t yidx = (size_t)t * out_dim + row;
                float val = s + bias_v;
                if (add_residual) Y[yidx] += val; else Y[yidx] = val;
            }
        }
    }
}

/* ==================== Unified GGML Multi-Batch Dispatch (2 <= B <= 32) ==================== */

#define PRISM_LAUNCH_GGML_BATCH_T(KERNEL, GRID, BLOCK, STREAM, BATCH, ...) \
    do { \
        if ((BATCH) <= 4u) { \
            KERNEL<4u><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); \
        } else if ((BATCH) <= 8u) { \
            KERNEL<8u><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); \
        } else { \
            KERNEL<16u><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); \
        } \
    } while (0)

static inline int cg_dispatch_ggml_batch_dp4a_ex(
    CudaGraphModel* m,
    uint32_t ggml_kind,
    const float* x,
    const uint8_t* w,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    uint32_t batch_size,
    int* io_ggml_q8_batch_ready
) {
    if (!m || batch_size < 2u || batch_size > CG_BATCH_DP4A_MAX_B) return 0;
    if (out_dim == 0u || in_dim == 0u) return 1;
    size_t rb = cg_ggml_row_bytes(ggml_kind, in_dim);
    if (rb == 0u) return 0;

    const float* bias_ptr = b ? b : m->dummy_bias;
    uint32_t has_b = b ? 1u : 0u;

    /* Unquantized dense GGML formats (F32 / F16 / BF16): vectorized load reading W once per <=16 tile */
    if (ggml_kind == CG_GGML_F32) {
        dim3 grid = (out_dim <= 512u) ? dim3((out_dim + 1u) / 2u) : dim3((out_dim + 3u) / 4u);
        dim3 blk  = (out_dim <= 512u) ? dim3(64u) : dim3(128u);
        for (uint32_t t0 = 0u; t0 < batch_size; t0 += 16u) {
            uint32_t cur_b = ((batch_size - t0) < 16u) ? (batch_size - t0) : 16u;
            PRISM_LAUNCH_GGML_BATCH_T(
                ck_gemm_ggml_f32_batch_vec, grid, blk, m->stream, cur_b,
                x + (size_t)t0 * in_dim, w, bias_ptr, y + (size_t)t0 * out_dim,
                out_dim, in_dim, rb, has_b, add_residual, cur_b);
        }
        return 1;
    }
    if (ggml_kind == CG_GGML_F16) {
        dim3 grid((out_dim + 3u) / 4u);
        for (uint32_t t0 = 0u; t0 < batch_size; t0 += 16u) {
            uint32_t cur_b = ((batch_size - t0) < 16u) ? (batch_size - t0) : 16u;
            PRISM_LAUNCH_GGML_BATCH_T(
                ck_gemm_ggml_f16_batch_vec, grid, dim3(128u), m->stream, cur_b,
                x + (size_t)t0 * in_dim, w, bias_ptr, y + (size_t)t0 * out_dim,
                out_dim, in_dim, rb, has_b, add_residual, cur_b);
        }
        return 1;
    }
    if (ggml_kind == CG_GGML_BF16) {
        dim3 grid((out_dim + 3u) / 4u);
        for (uint32_t t0 = 0u; t0 < batch_size; t0 += 16u) {
            uint32_t cur_b = ((batch_size - t0) < 16u) ? (batch_size - t0) : 16u;
            PRISM_LAUNCH_GGML_BATCH_T(
                ck_gemm_ggml_bf16_batch_vec, grid, dim3(128u), m->stream, cur_b,
                x + (size_t)t0 * in_dim, w, bias_ptr, y + (size_t)t0 * out_dim,
                out_dim, in_dim, rb, has_b, add_residual, cur_b);
        }
        return 1;
    }

    /* Quantized GGML formats: pre-quantize X[0..B] to Q8_1 ONCE, then zero-shuffle __dp4a GEMM (tiled <=16 to avoid reg spill) */
    if (!m->buf_xq_batch || !m->buf_q8_1_ds_batch || in_dim > m->buf_xq_cap) return 0;
    if (!cg_ggml_supports_prequant_q8_1(ggml_kind, in_dim)) return 0;

    uint32_t n_blk32 = in_dim >> 5;
    if (!io_ggml_q8_batch_ready || *io_ggml_q8_batch_ready == 0) {
        uint32_t q_blocks = (n_blk32 + 3u) / 4u;
        ck_quantize_x_q8_1_batch<<<dim3(q_blocks, batch_size), 128, 0, m->stream>>>(
            x, m->buf_xq_batch, m->buf_q8_1_ds_batch, in_dim, batch_size);
        if (io_ggml_q8_batch_ready) *io_ggml_q8_batch_ready = 1;
    }

    dim3 grid((out_dim + 3u) / 4u);
    for (uint32_t t0 = 0u; t0 < batch_size; t0 += 16u) {
        uint32_t cur_b = ((batch_size - t0) < 16u) ? (batch_size - t0) : 16u;
        const int8_t* xq_tile = m->buf_xq_batch + (size_t)t0 * in_dim;
        const float2* xds_tile = m->buf_q8_1_ds_batch + (size_t)t0 * n_blk32;
        float* y_tile = y + (size_t)t0 * out_dim;
        switch (ggml_kind) {
            case CG_GGML_Q4_K:
                PRISM_LAUNCH_GGML_BATCH_T(
                    ck_gemm_ggml_q4_k_batch_dp4a, grid, dim3(128u), m->stream, cur_b,
                    xq_tile, xds_tile, w, bias_ptr, y_tile,
                    out_dim, in_dim, rb, has_b, add_residual, cur_b);
                break;
            case CG_GGML_Q8_0:
                PRISM_LAUNCH_GGML_BATCH_T(
                    ck_gemm_ggml_q8_0_batch_dp4a, grid, dim3(128u), m->stream, cur_b,
                    xq_tile, xds_tile, w, bias_ptr, y_tile,
                    out_dim, in_dim, rb, has_b, add_residual, cur_b);
                break;
            case CG_GGML_Q6_K:
                PRISM_LAUNCH_GGML_BATCH_T(
                    ck_gemm_ggml_q6_k_batch_dp4a, grid, dim3(128u), m->stream, cur_b,
                    xq_tile, xds_tile, w, bias_ptr, y_tile,
                    out_dim, in_dim, rb, has_b, add_residual, cur_b);
                break;
            case CG_GGML_Q5_K:
                PRISM_LAUNCH_GGML_BATCH_T(
                    ck_gemm_ggml_q5_k_batch_dp4a, grid, dim3(128u), m->stream, cur_b,
                    xq_tile, xds_tile, w, bias_ptr, y_tile,
                    out_dim, in_dim, rb, has_b, add_residual, cur_b);
                break;
            default:
                PRISM_LAUNCH_GGML_BATCH_T(
                    ck_gemm_ggml_generic_batch_dp4a, grid, dim3(128u), m->stream, cur_b,
                    ggml_kind, xq_tile, xds_tile, w, bias_ptr, y_tile,
                    out_dim, in_dim, rb, has_b, add_residual, cur_b);
                break;
        }
    }
    return 1;
}

#undef PRISM_LAUNCH_GGML_BATCH_T

#endif /* PRISM_HAL_CUDA_GGML_BATCH_DP4A_CUH */
