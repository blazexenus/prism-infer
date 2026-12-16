#pragma once
#ifndef PRISM_HAL_CUDA_GGML_DP4A_GEMV_CUH
#define PRISM_HAL_CUDA_GGML_DP4A_GEMV_CUH

#include "dp4a_common.cuh"

/* Cooperative 128-thread (4-warp) Q8_1 quantization of up to 8x32 = 256 elements into __shared__ */
__device__ __forceinline__ void cg_smem_quantize_x_256(
    const float* __restrict__ X,
    uint32_t k_base,
    uint32_t tile_blks32,
    uint32_t warp,
    uint32_t lane,
    int* s_xq,
    float2* s_xds
) {
    for (uint32_t sb = warp; sb < tile_blks32; sb += 4u) {
        float xv = __ldg(&X[(size_t)k_base + (size_t)sb * 32u + lane]);
        float amax = cg_warp_all_max(fabsf(xv));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(xv * inv)));
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        }
        uint32_t qb = (uint32_t)(uint8_t)(int8_t)q;
        uint32_t qp = qb << ((lane & 3u) * 8u);
        qp |= __shfl_xor_sync(0xFFFFFFFFu, qp, 1);
        qp |= __shfl_xor_sync(0xFFFFFFFFu, qp, 2);
        if ((lane & 3u) == 0u) {
            s_xq[sb * 8u + (lane >> 2)] = (int)qp;
        }
        if (lane == 0u) {
            s_xds[sb] = make_float2(d, d * (float)qsum);
        }
    }
}

/* Shared-memory Q8_1 __dp4a GEMV dot helper for 4-warp ck_gemv_ggml_4w (all 4 warps must enter) */
__device__ __forceinline__ float cg_ggml_dot_4w_dp4a_smem(
    uint32_t abi_kind,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    uint32_t row,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t warp,
    uint32_t lane
) {
    __shared__ int s_xq[64];
    __shared__ float2 s_xds[8];
    const uint8_t* rb = (row < out_dim) ? (W + (size_t)row * row_bytes) : NULL;
    float acc = 0.0f;
    for (uint32_t k_base = 0u; k_base < in_dim; k_base += 256u) {
        uint32_t rem = in_dim - k_base;
        uint32_t tile_blks32 = (rem >= 256u) ? 8u : (rem >> 5);
        cg_smem_quantize_x_256(X, k_base, tile_blks32, warp, lane, s_xq, s_xds);
        __syncthreads();
        if (row < out_dim) {
            const uint8_t* blk = rb + cg_ggml_elem_byte_off(abi_kind, k_base);
            acc += cg_ggml_dot_tile_dp4a<1>(abi_kind, s_xq, s_xds, blk, tile_blks32, lane);
        }
        __syncthreads();
    }
    return acc;
}

/* Batched Q8_1 activation quantizer for M >= 2: grid=(ceil(in_dim/128), batch_size), block=128 */
__global__ __launch_bounds__(128, 8) void ck_quantize_x_q8_1_batch(
    const float* __restrict__ X,
    int8_t* __restrict__ Xq,
    float2* __restrict__ Xds,
    uint32_t n,
    uint32_t batch_size
) {
    uint32_t tok = blockIdx.y;
    if (tok >= batch_size) return;
    uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t base = blk << 5;
    if (base >= n) return;
    uint32_t n_blks = n >> 5;
    const float* xt = X + (size_t)tok * n;
    int8_t* xqt = Xq + (size_t)tok * n;
    float2* xdst = Xds + (size_t)tok * n_blks;
    float xv = __ldg(&xt[base + lane]);
    float amax = cg_warp_all_max(fabsf(xv));
    float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(xv * inv)));
    xqt[base + lane] = (int8_t)q;
    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    }
    if (lane == 0u) {
        xdst[blk] = make_float2(d, d * (float)qsum);
    }
}

template <uint32_t ABI_KIND>
__device__ __forceinline__ float cg_gemv_32_dp4a_row(
    const int* __restrict__ Xq_i32,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ rb,
    uint32_t in_dim,
    uint32_t lane
) {
    const uint32_t bb = (uint32_t)cg_ggml_32_block_bytes(ABI_KIND);
    uint32_t n_blocks = in_dim >> 5;
    float acc = 0.0f;
    uint32_t b = 0u;
    if ((((uintptr_t)rb) & 3u) == 0u) {
        uint32_t bi = lane >> 2;
        uint32_t l = lane & 3u;
        uint32_t total_words = (8u * bb) >> 2;
        for (; b + 7u < n_blocks; b += 8u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(rb + (size_t)b * bb);
            uint32_t w0 = __ldg(&p32[lane]);
            uint32_t w1 = ((32u + lane) < total_words) ? __ldg(&p32[32u + lane]) : 0u;
            uint32_t blk_off = bi * bb;
            float d_w = 0.0f, m_w = 0.0f;
            uint32_t q_word = 0u, qh = 0u;
            if (ABI_KIND == CG_GGML_Q4_1) {
                uint32_t dm = cg_warp_pick_u32(w0, w1, blk_off >> 2);
                d_w = cg_ggml_f16_bits((uint16_t)(dm & 0xFFFFu));
                m_w = cg_ggml_f16_bits((uint16_t)(dm >> 16));
                q_word = cg_warp_pick_u32(w0, w1, (blk_off >> 2) + 1u + l);
            } else if (ABI_KIND == CG_GGML_Q5_1) {
                uint32_t dm = cg_warp_pick_u32(w0, w1, blk_off >> 2);
                d_w = cg_ggml_f16_bits((uint16_t)(dm & 0xFFFFu));
                m_w = cg_ggml_f16_bits((uint16_t)(dm >> 16));
                qh = cg_warp_pick_u32(w0, w1, (blk_off >> 2) + 1u);
                q_word = cg_warp_pick_u32(w0, w1, (blk_off >> 2) + 2u + l);
            } else if (ABI_KIND == CG_GGML_Q5_0 || ABI_KIND == CG_GGML_IQ4_NL) {
                uint32_t d_raw = cg_warp_pick_u32(w0, w1, blk_off >> 2);
                d_w = cg_ggml_f16_bits((bi & 1u) ? (uint16_t)(d_raw >> 16) : (uint16_t)(d_raw & 0xFFFFu));
                if (ABI_KIND == CG_GGML_Q5_0) {
                    qh = cg_warp_pick_unaligned_u32(w0, w1, blk_off + 2u);
                    q_word = cg_warp_pick_unaligned_u32(w0, w1, blk_off + 6u + l * 4u);
                    m_w = -16.0f * d_w;
                } else {
                    q_word = cg_warp_pick_unaligned_u32(w0, w1, blk_off + 2u + l * 4u);
                }
            } else {
                uint32_t e_word = cg_warp_pick_u32(w0, w1, blk_off >> 2);
                uint8_t e = (uint8_t)((e_word >> ((blk_off & 3u) * 8u)) & 0xFFu);
                d_w = cg_e8m0_to_fp32_half(e);
                q_word = cg_warp_pick_unaligned_u32(w0, w1, blk_off + 1u + l * 4u);
            }

            int w_lo = 0, w_hi = 0;
            if (ABI_KIND == CG_GGML_Q4_1) {
                w_lo = (int)(q_word & 0x0F0F0F0Fu);
                w_hi = (int)((q_word >> 4) & 0x0F0F0F0Fu);
            } else if (ABI_KIND == CG_GGML_Q5_0 || ABI_KIND == CG_GGML_Q5_1) {
                w_lo = (int)((q_word & 0x0F0F0F0Fu) | cg_q5_hi_bytes(qh >> (4u * l)));
                w_hi = (int)(((q_word >> 4) & 0x0F0F0F0Fu) | cg_q5_hi_bytes(qh >> (16u + 4u * l)));
            } else if (ABI_KIND == CG_GGML_IQ4_NL) {
                w_lo = cg_iq4nl_pack4(q_word & 0x0F0F0F0Fu);
                w_hi = cg_iq4nl_pack4((q_word >> 4) & 0x0F0F0F0Fu);
            } else {
                w_lo = cg_mxfp4_pack4(q_word & 0x0F0F0F0Fu);
                w_hi = cg_mxfp4_pack4((q_word >> 4) & 0x0F0F0F0Fu);
            }

            int x_lo = __ldg(&Xq_i32[(size_t)(b + bi) * 8u + l]);
            int x_hi = __ldg(&Xq_i32[(size_t)(b + bi) * 8u + 4u + l]);
            int idot = cg_dp4a(w_lo, x_lo, 0);
            idot = cg_dp4a(w_hi, x_hi, idot);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            if (l == 0u) {
                float2 xds = __ldg(&Xds[b + bi]);
                acc += fmaf(d_w * xds.x, (float)idot, m_w * xds.y);
            }
        }
    }
    for (; b < n_blocks; ++b) {
        acc += cg_ggml_dot_tile_dp4a<0>(ABI_KIND, Xq_i32 + (size_t)b * 8u, Xds + b, rb + (size_t)b * bb, 1u, lane);
    }
    return acc;
}

template <uint32_t ABI_KIND>
__device__ __forceinline__ float cg_gemv_256_dp4a_row(
    const int* __restrict__ Xq_i32,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ rb,
    uint32_t in_dim,
    uint32_t lane
) {
    const size_t bb = cg_ggml_block_bytes_25(ABI_KIND);
    uint32_t n_blocks = in_dim >> 8;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        acc += cg_ggml_dot_tile_dp4a<0>(ABI_KIND, Xq_i32 + (size_t)b * 64u, Xds + (size_t)b * 8u, rb + (size_t)b * bb, 8u, lane);
    }
    return acc;
}

__device__ __forceinline__ void cg_gemv_dp4a_store_row(
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t row,
    uint32_t lane,
    uint32_t has_bias,
    uint32_t add_residual,
    float acc
) {
    acc = cg_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias) acc += __ldg(&B[row]);
        if (add_residual) Y[row] += acc; else Y[row] = acc;
    }
}

#define PRISM_DEFINE_GGML_32_DP4A_KERNEL(NAME, ABI_KIND) \
__global__ __launch_bounds__(128, 6) void NAME( \
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds, const uint8_t* __restrict__ W, \
    const float* __restrict__ B, float* __restrict__ Y, uint32_t out_dim, uint32_t in_dim, \
    size_t row_bytes, uint32_t has_bias, uint32_t add_residual \
) { \
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp; \
    cg_pdl_wait(); \
    if (row < out_dim) { \
        float acc = cg_gemv_32_dp4a_row<ABI_KIND>(reinterpret_cast<const int*>(Xq), Xds, W + (size_t)row * row_bytes, in_dim, lane); \
        cg_gemv_dp4a_store_row(B, Y, row, lane, has_bias, add_residual, acc); \
    } \
    cg_pdl_launch_dependents(); \
}

#define PRISM_DEFINE_GGML_256_DP4A_KERNEL(NAME, ABI_KIND) \
__global__ __launch_bounds__(128, 6) void NAME( \
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds, const uint8_t* __restrict__ W, \
    const float* __restrict__ B, float* __restrict__ Y, uint32_t out_dim, uint32_t in_dim, \
    size_t row_bytes, uint32_t has_bias, uint32_t add_residual \
) { \
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp; \
    cg_pdl_wait(); \
    if (row < out_dim) { \
        float acc = cg_gemv_256_dp4a_row<ABI_KIND>(reinterpret_cast<const int*>(Xq), Xds, W + (size_t)row * row_bytes, in_dim, lane); \
        cg_gemv_dp4a_store_row(B, Y, row, lane, has_bias, add_residual, acc); \
    } \
    cg_pdl_launch_dependents(); \
}

PRISM_DEFINE_GGML_32_DP4A_KERNEL(ck_gemv_ggml_q4_1_dp4a, CG_GGML_Q4_1)
PRISM_DEFINE_GGML_32_DP4A_KERNEL(ck_gemv_ggml_q5_0_dp4a, CG_GGML_Q5_0)
PRISM_DEFINE_GGML_32_DP4A_KERNEL(ck_gemv_ggml_q5_1_dp4a, CG_GGML_Q5_1)
PRISM_DEFINE_GGML_32_DP4A_KERNEL(ck_gemv_ggml_iq4_nl_dp4a, CG_GGML_IQ4_NL)
PRISM_DEFINE_GGML_32_DP4A_KERNEL(ck_gemv_ggml_mxfp4_dp4a, CG_GGML_MXFP4)

PRISM_DEFINE_GGML_256_DP4A_KERNEL(ck_gemv_ggml_q2_k_dp4a, CG_GGML_Q2_K)
PRISM_DEFINE_GGML_256_DP4A_KERNEL(ck_gemv_ggml_q3_k_dp4a, CG_GGML_Q3_K)
PRISM_DEFINE_GGML_256_DP4A_KERNEL(ck_gemv_ggml_q5_k_dp4a, CG_GGML_Q5_K)
PRISM_DEFINE_GGML_256_DP4A_KERNEL(ck_gemv_ggml_iq4_xs_dp4a, CG_GGML_IQ4_XS)

/* GGML block_q8_1 weight GEMV (36 bytes/block: half d, half s, int8_t qs[32]) x Q8_1 activations */
__global__ __launch_bounds__(128, 6) void ck_gemv_ggml_q8_1_dp4a(
    const int8_t* __restrict__ Xq,
    const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    cg_pdl_wait();
    if (row < out_dim) {
        const uint8_t* rb = W + (size_t)row * row_bytes;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        uint32_t n_blocks = in_dim >> 5;
        float acc = 0.0f;
        uint32_t b = 0u;
        if ((((uintptr_t)rb) & 3u) == 0u) {
            uint32_t bi = lane >> 3;
            uint32_t l = lane & 7u;
            for (; b + 3u < n_blocks; b += 4u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(rb + (size_t)b * 36u);
                uint32_t w0 = __ldg(&p32[lane]);
                uint32_t w1 = (lane < 4u) ? __ldg(&p32[32u + lane]) : 0u;
                uint32_t wi = bi * 9u;
                uint32_t ds_w = cg_warp_pick_u32(w0, w1, wi);
                float d = cg_ggml_f16_bits((uint16_t)(ds_w & 0xFFFFu));
                int q_w = (int)cg_warp_pick_u32(w0, w1, wi + 1u + l);
                int x_q = __ldg(&Xq_i32[(size_t)(b + bi) * 8u + l]);
                int idot = cg_dp4a(q_w, x_q, 0);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
                if (l == 0u) {
                    acc = fmaf(d * __ldg(&Xds[b + bi]).x, (float)idot, acc);
                }
            }
        }
        for (; b < n_blocks; ++b) {
            const uint8_t* blk = rb + (size_t)b * 36u;
            float d = cg_ggml_f16_le(blk);
            int q_w = (lane < 8u) ? (int)cg_ggml_le32(blk + 4u + lane * 4u) : 0;
            int x_q = (lane < 8u) ? __ldg(&Xq_i32[(size_t)b * 8u + lane]) : 0;
            int idot = (lane < 8u) ? cg_dp4a(q_w, x_q, 0) : 0;
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
            if (lane == 0u) {
                acc = fmaf(d * __ldg(&Xds[b]).x, (float)idot, acc);
            }
        }
        cg_gemv_dp4a_store_row(B, Y, row, lane, has_bias, add_residual, acc);
    }
    cg_pdl_launch_dependents();
}

#endif /* PRISM_HAL_CUDA_GGML_DP4A_GEMV_CUH */
