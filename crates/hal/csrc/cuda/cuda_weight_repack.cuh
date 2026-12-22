#pragma once
#ifndef PRISM_HAL_CUDA_WEIGHT_REPACK_CUH
#define PRISM_HAL_CUDA_WEIGHT_REPACK_CUH

/*
 * Load-Time In-Place Universal Weight Repacking for Q4_K, Q8_0, and Q6_K into
 * 16B-aligned SOA layout + Shared-Memory Tiled INT8 TensorCore (mma.sync.m16n8k32)
 * high-throughput GEMM for B = 8..32.
 *
 *  - Q4_K SOA:
 *      qs: [out_dim, n_blk256 * 128] uint8_t (128B aligned per block, warp-coalesced uint4 loads)
 *      sm: [out_dim, n_blk256 * 8]   __half2 (pre-unpacked (d*sc, -dmin*mn), 16B aligned)
 *  - Q8_0 SOA:
 *      qs: [out_dim, n_blk32 * 32]   int8_t  (32B aligned per block, int4 coalesced loads)
 *      sm: [out_dim, sm_stride]      __half  (sm_stride = align8(n_blk32) for 16B row alignment)
 *  - Q6_K SOA:
 *      qs: [out_dim, n_blk256 * 256] int8_t  (pre-unpacked centered q6-32 in [-32..31], linear order)
 *      sm: [out_dim, n_blk256 * 16]  __half  (pre-scaled d*sc[0..15] per 16-elem sub-block, 32B/block)
 */

#ifndef CG_BATCH_DP4A_MAX_B
#define CG_BATCH_DP4A_MAX_B 32u
#endif

#define CG_REPACK_KIND_NONE 0u
#define CG_REPACK_KIND_Q4_K 1u
#define CG_REPACK_KIND_Q8_0 2u
#define CG_REPACK_KIND_Q6_K 3u
#define CG_REPACK_KIND_Q5_K 4u
#define CG_REPACK_KIND_Q4_0 5u

/* ==================== Inline Block-Dot & INT8 TensorCore MMA Helpers ==================== */

__device__ __forceinline__ float cg_q4k_repacked_chunk_dot(
    uint4 qa, uint4 qb, float2 sm0, float2 sm1, const int* x_base, const float2* xds_base
) {
    int4 xlo0 = __ldg(reinterpret_cast<const int4*>(x_base));
    int4 xlo1 = __ldg(reinterpret_cast<const int4*>(x_base + 4));
    int idot1 = cg_dp4a((int)(qa.x & 0x0F0F0F0Fu), xlo0.x,
                cg_dp4a((int)(qa.y & 0x0F0F0F0Fu), xlo0.y,
                cg_dp4a((int)(qa.z & 0x0F0F0F0Fu), xlo0.z,
                cg_dp4a((int)(qa.w & 0x0F0F0F0Fu), xlo0.w,
                cg_dp4a((int)(qb.x & 0x0F0F0F0Fu), xlo1.x,
                cg_dp4a((int)(qb.y & 0x0F0F0F0Fu), xlo1.y,
                cg_dp4a((int)(qb.z & 0x0F0F0F0Fu), xlo1.z,
                cg_dp4a((int)(qb.w & 0x0F0F0F0Fu), xlo1.w, 0))))))));

    int4 xhi0 = __ldg(reinterpret_cast<const int4*>(x_base + 8));
    int4 xhi1 = __ldg(reinterpret_cast<const int4*>(x_base + 12));
    int idot2 = cg_dp4a((int)((qa.x >> 4) & 0x0F0F0F0Fu), xhi0.x,
                cg_dp4a((int)((qa.y >> 4) & 0x0F0F0F0Fu), xhi0.y,
                cg_dp4a((int)((qa.z >> 4) & 0x0F0F0F0Fu), xhi0.z,
                cg_dp4a((int)((qa.w >> 4) & 0x0F0F0F0Fu), xhi0.w,
                cg_dp4a((int)((qb.x >> 4) & 0x0F0F0F0Fu), xhi1.x,
                cg_dp4a((int)((qb.y >> 4) & 0x0F0F0F0Fu), xhi1.y,
                cg_dp4a((int)((qb.z >> 4) & 0x0F0F0F0Fu), xhi1.z,
                cg_dp4a((int)((qb.w >> 4) & 0x0F0F0F0Fu), xhi1.w, 0))))))));

    float2 xds1 = __ldg(xds_base);
    float2 xds2 = __ldg(xds_base + 1);
    return fmaf(sm0.x * xds1.x, (float)idot1, sm0.y * xds1.y)
         + fmaf(sm1.x * xds2.x, (float)idot2, sm1.y * xds2.y);
}

__device__ __forceinline__ float cg_q8_0_repacked_blk_dot(
    int4 q0, int4 q1, float d, const int4* x_q4, float dx
) {
    int4 x0 = __ldg(&x_q4[0]);
    int4 x1 = __ldg(&x_q4[1]);
    int idot = cg_dp4a(q0.x, x0.x, cg_dp4a(q0.y, x0.y, cg_dp4a(q0.z, x0.z, cg_dp4a(q0.w, x0.w,
               cg_dp4a(q1.x, x1.x, cg_dp4a(q1.y, x1.y, cg_dp4a(q1.z, x1.z, cg_dp4a(q1.w, x1.w, 0))))))));
    return (d * dx) * (float)idot;
}

__device__ __forceinline__ float cg_q6_k_repacked_blk_dot(
    int4 q0, int4 q1, float2 ds, const int4* x_q4, float dx
) {
    int4 x0 = __ldg(&x_q4[0]);
    int4 x1 = __ldg(&x_q4[1]);
    int idot0 = cg_dp4a(q0.x, x0.x, cg_dp4a(q0.y, x0.y, cg_dp4a(q0.z, x0.z, cg_dp4a(q0.w, x0.w, 0))));
    int idot1 = cg_dp4a(q1.x, x1.x, cg_dp4a(q1.y, x1.y, cg_dp4a(q1.z, x1.z, cg_dp4a(q1.w, x1.w, 0))));
    return dx * fmaf(ds.x, (float)idot0, ds.y * (float)idot1);
}

__device__ __forceinline__ float cg_q5k_repacked_chunk_dot(
    uint4 qa, uint4 qb, uint4 qha, uint4 qhb, uint32_t c,
    float2 sm0, float2 sm1, const int* x_base, const float2* xds_base
) {
    uint32_t sh_lo = c * 2u;
    uint32_t sh_hi = sh_lo + 1u;
    int4 xlo0 = __ldg(reinterpret_cast<const int4*>(x_base));
    int4 xlo1 = __ldg(reinterpret_cast<const int4*>(x_base + 4));
    int idot1 = cg_dp4a((int)((qa.x & 0x0F0F0F0Fu) | (((qha.x >> sh_lo) & 0x01010101u) << 4)), xlo0.x,
                cg_dp4a((int)((qa.y & 0x0F0F0F0Fu) | (((qha.y >> sh_lo) & 0x01010101u) << 4)), xlo0.y,
                cg_dp4a((int)((qa.z & 0x0F0F0F0Fu) | (((qha.z >> sh_lo) & 0x01010101u) << 4)), xlo0.z,
                cg_dp4a((int)((qa.w & 0x0F0F0F0Fu) | (((qha.w >> sh_lo) & 0x01010101u) << 4)), xlo0.w,
                cg_dp4a((int)((qb.x & 0x0F0F0F0Fu) | (((qhb.x >> sh_lo) & 0x01010101u) << 4)), xlo1.x,
                cg_dp4a((int)((qb.y & 0x0F0F0F0Fu) | (((qhb.y >> sh_lo) & 0x01010101u) << 4)), xlo1.y,
                cg_dp4a((int)((qb.z & 0x0F0F0F0Fu) | (((qhb.z >> sh_lo) & 0x01010101u) << 4)), xlo1.z,
                cg_dp4a((int)((qb.w & 0x0F0F0F0Fu) | (((qhb.w >> sh_lo) & 0x01010101u) << 4)), xlo1.w, 0))))))));

    int4 xhi0 = __ldg(reinterpret_cast<const int4*>(x_base + 8));
    int4 xhi1 = __ldg(reinterpret_cast<const int4*>(x_base + 12));
    int idot2 = cg_dp4a((int)(((qa.x >> 4) & 0x0F0F0F0Fu) | (((qha.x >> sh_hi) & 0x01010101u) << 4)), xhi0.x,
                cg_dp4a((int)(((qa.y >> 4) & 0x0F0F0F0Fu) | (((qha.y >> sh_hi) & 0x01010101u) << 4)), xhi0.y,
                cg_dp4a((int)(((qa.z >> 4) & 0x0F0F0F0Fu) | (((qha.z >> sh_hi) & 0x01010101u) << 4)), xhi0.z,
                cg_dp4a((int)(((qa.w >> 4) & 0x0F0F0F0Fu) | (((qha.w >> sh_hi) & 0x01010101u) << 4)), xhi0.w,
                cg_dp4a((int)(((qb.x >> 4) & 0x0F0F0F0Fu) | (((qhb.x >> sh_hi) & 0x01010101u) << 4)), xhi1.x,
                cg_dp4a((int)(((qb.y >> 4) & 0x0F0F0F0Fu) | (((qhb.y >> sh_hi) & 0x01010101u) << 4)), xhi1.y,
                cg_dp4a((int)(((qb.z >> 4) & 0x0F0F0F0Fu) | (((qhb.z >> sh_hi) & 0x01010101u) << 4)), xhi1.z,
                cg_dp4a((int)(((qb.w >> 4) & 0x0F0F0F0Fu) | (((qhb.w >> sh_hi) & 0x01010101u) << 4)), xhi1.w, 0))))))));

    float2 xds1 = __ldg(xds_base);
    float2 xds2 = __ldg(xds_base + 1);
    return fmaf(sm0.x * xds1.x, (float)idot1, sm0.y * xds1.y)
         + fmaf(sm1.x * xds2.x, (float)idot2, sm1.y * xds2.y);
}

__device__ __forceinline__ float cg_q4_0_repacked_blk_dot(
    uint4 q, float d, const int4* x_q4, float2 xds
) {
    int4 x0 = __ldg(&x_q4[0]);
    int4 x1 = __ldg(&x_q4[1]);
    int idot = cg_dp4a((int)(q.x & 0x0F0F0F0Fu), x0.x,
               cg_dp4a((int)(q.y & 0x0F0F0F0Fu), x0.y,
               cg_dp4a((int)(q.z & 0x0F0F0F0Fu), x0.z,
               cg_dp4a((int)(q.w & 0x0F0F0F0Fu), x0.w,
               cg_dp4a((int)((q.x >> 4) & 0x0F0F0F0Fu), x1.x,
               cg_dp4a((int)((q.y >> 4) & 0x0F0F0F0Fu), x1.y,
               cg_dp4a((int)((q.z >> 4) & 0x0F0F0F0Fu), x1.z,
               cg_dp4a((int)((q.w >> 4) & 0x0F0F0F0Fu), x1.w, 0))))))));
    return d * fmaf(xds.x, (float)idot, -8.0f * xds.y);
}

/*
 * INT8 TensorCore mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
 *  - A (16x32 row-major, 16 weight rows):
 *      a0: (row=groupID,     k=tid*4..+3)
 *      a1: (row=groupID+8,   k=tid*4..+3)
 *      a2: (row=groupID,     k=16+tid*4..+3)
 *      a3: (row=groupID+8,   k=16+tid*4..+3)
 *  - B (32x8 col-major == 8x32 row-major, 8 activation tokens):
 *      b0: (col=groupID,     k=tid*4..+3)
 *      b1: (col=groupID,     k=16+tid*4..+3)
 *  - C/D (16x8 s32):
 *      d0: (row=groupID,     col=tid*2)
 *      d1: (row=groupID,     col=tid*2+1)
 *      d2: (row=groupID+8,   col=tid*2)
 *      d3: (row=groupID+8,   col=tid*2+1)
 * Pre-sm_80 fallback computes the bit-exact equivalent via warp-shuffle __dp4a.
 */
__device__ __forceinline__ void cg_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
#else
    uint32_t tid = threadIdx.x & 3u;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int src_lane = j * 4 + (int)tid;
        uint32_t bj0 = __shfl_sync(0xFFFFFFFFu, b0, src_lane);
        uint32_t bj1 = __shfl_sync(0xFFFFFFFFu, b1, src_lane);
        int s0 = cg_dp4a((int)a0, (int)bj0, cg_dp4a((int)a2, (int)bj1, 0));
        int s1 = cg_dp4a((int)a1, (int)bj0, cg_dp4a((int)a3, (int)bj1, 0));
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        if (j == (int)(tid * 2u)) {
            d0 = c0 + s0;
            d2 = c2 + s1;
        } else if (j == (int)(tid * 2u + 1u)) {
            d1 = c1 + s0;
            d3 = c3 + s1;
        }
    }
#endif
}

/*
 * INT8 TensorCore mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 (Ampere+ sm_80..sm_120).
 * Exact 16-element K dot-product with zero wasted operands (ideal for Q6_K 16-elem sub-blocks).
 * Pre-sm_80 fallback computes the bit-exact equivalent via warp-shuffle __dp4a.
 */
__device__ __forceinline__ void cg_mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0,
    int c0, int c1, int c2, int c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1),
          "r"(b0),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
#else
    uint32_t tid = threadIdx.x & 3u;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int src_lane = j * 4 + (int)tid;
        uint32_t bj0 = __shfl_sync(0xFFFFFFFFu, b0, src_lane);
        int s0 = cg_dp4a((int)a0, (int)bj0, 0);
        int s1 = cg_dp4a((int)a1, (int)bj0, 0);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        if (j == (int)(tid * 2u)) {
            d0 = c0 + s0;
            d2 = c2 + s1;
        } else if (j == (int)(tid * 2u + 1u)) {
            d1 = c1 + s0;
            d3 = c3 + s1;
        }
    }
#endif
}

/* ==================== SOA Repack Kernels (Q4_K / Q8_0 / Q6_K) ==================== */

__global__ void ck_repack_q4_k_soa(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_qs, __half2* __restrict__ dst_sm,
    uint32_t out_dim, uint32_t n_blk256, size_t src_row_bytes
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_dim || b >= n_blk256) return;
    const uint8_t* blk = src + (size_t)row * src_row_bytes + (size_t)b * 144u;
    size_t dst_blk_idx = (size_t)row * n_blk256 + b;
    uint32_t* out_q32 = reinterpret_cast<uint32_t*>(dst_qs + dst_blk_idx * 128u);
    out_q32[lane] = cg_ggml_le32(blk + 16u + lane * 4u);
    if (lane < 8u) {
        float d = cg_ggml_f16_le(blk);
        float dmin = cg_ggml_f16_le(blk + 2u);
        uint8_t sc_b = 0u, mn_b = 0u;
        cg_ggml_decode_q4k_scale_min((int)lane, blk + 4u, &sc_b, &mn_b);
        float d_sc = fminf(fmaxf(d * (float)sc_b, -65504.0f), 65504.0f);
        float dm_mn = fminf(fmaxf(-dmin * (float)mn_b, -65504.0f), 65504.0f);
        dst_sm[dst_blk_idx * 8u + lane] = __floats2half2_rn(d_sc, dm_mn);
    }
}

__global__ void ck_repack_q8_0_soa(
    const uint8_t* __restrict__ src, int8_t* __restrict__ dst_qs, __half* __restrict__ dst_sm,
    uint32_t out_dim, uint32_t n_blk32, uint32_t sm_stride, size_t src_row_bytes
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_dim || b >= n_blk32) return;
    const uint8_t* blk = src + (size_t)row * src_row_bytes + (size_t)b * 34u;
    dst_qs[((size_t)row * n_blk32 + b) * 32u + lane] = (int8_t)__ldg(&blk[2u + lane]);
    if (lane == 0u) {
        dst_sm[(size_t)row * sm_stride + b] = __ushort_as_half(cg_ggml_le16(blk));
    }
}

__global__ void ck_repack_q6_k_soa(
    const uint8_t* __restrict__ src, int8_t* __restrict__ dst_qs, __half* __restrict__ dst_sm,
    uint32_t out_dim, uint32_t n_blk256, size_t src_row_bytes
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_dim || b >= n_blk256) return;
    const uint8_t* blk = src + (size_t)row * src_row_bytes + (size_t)b * 210u;
    size_t dst_blk_idx = (size_t)row * n_blk256 + b;
    int8_t* out_q = dst_qs + dst_blk_idx * 256u;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 2u; ++hi) {
        const uint8_t* ql_h = blk + hi * 64u;
        const uint8_t* qh_h = blk + 128u + hi * 32u;
        uint8_t qh_v = __ldg(&qh_h[lane]);
        uint8_t ql0 = __ldg(&ql_h[lane]);
        uint8_t ql1 = __ldg(&ql_h[lane + 32u]);
        int8_t q1 = (int8_t)((int)((ql0 & 0x0Fu) | ((qh_v & 3u) << 4)) - 32);
        int8_t q2 = (int8_t)((int)((ql1 & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32);
        int8_t q3 = (int8_t)((int)((ql0 >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32);
        int8_t q4 = (int8_t)((int)((ql1 >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32);
        uint32_t base = hi * 128u;
        out_q[base + lane]       = q1;
        out_q[base + 32u + lane] = q2;
        out_q[base + 64u + lane] = q3;
        out_q[base + 96u + lane] = q4;
    }
    if (lane < 16u) {
        float d = cg_ggml_f16_le(blk + 208u);
        int8_t sc = (int8_t)__ldg(&blk[192u + lane]);
        float d_sc = fminf(fmaxf(d * (float)sc, -65504.0f), 65504.0f);
        dst_sm[dst_blk_idx * 16u + lane] = __float2half(d_sc);
    }
}

/* Q5_K SOA: 160B/block in dst_qs ([0..128) qs nibbles + [128..160) qh bits, 32B aligned), 8 __half2 in dst_sm */
__global__ void ck_repack_q5_k_soa(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_qs, __half2* __restrict__ dst_sm,
    uint32_t out_dim, uint32_t n_blk256, size_t src_row_bytes
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_dim || b >= n_blk256) return;
    const uint8_t* blk = src + (size_t)row * src_row_bytes + (size_t)b * 176u;
    size_t dst_blk_idx = (size_t)row * n_blk256 + b;
    uint32_t* out_q32 = reinterpret_cast<uint32_t*>(dst_qs + dst_blk_idx * 160u);
    out_q32[lane] = cg_ggml_le32(blk + 48u + lane * 4u);
    if (lane < 8u) {
        out_q32[32u + lane] = cg_ggml_le32(blk + 16u + lane * 4u);
        float d = cg_ggml_f16_le(blk);
        float dmin = cg_ggml_f16_le(blk + 2u);
        uint8_t sc_b = 0u, mn_b = 0u;
        cg_ggml_decode_q4k_scale_min((int)lane, blk + 4u, &sc_b, &mn_b);
        float d_sc = fminf(fmaxf(d * (float)sc_b, -65504.0f), 65504.0f);
        float dm_mn = fminf(fmaxf(-dmin * (float)mn_b, -65504.0f), 65504.0f);
        dst_sm[dst_blk_idx * 8u + lane] = __floats2half2_rn(d_sc, dm_mn);
    }
}

/* Q4_0 SOA: 16B/block in dst_qs (16B aligned), aligned __half scale d in dst_sm */
__global__ void ck_repack_q4_0_soa(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_qs, __half* __restrict__ dst_sm,
    uint32_t out_dim, uint32_t n_blk32, uint32_t sm_stride, size_t src_row_bytes
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_dim || b >= n_blk32) return;
    const uint8_t* blk = src + (size_t)row * src_row_bytes + (size_t)b * 18u;
    if (lane < 16u) {
        dst_qs[((size_t)row * n_blk32 + b) * 16u + lane] = __ldg(&blk[2u + lane]);
    }
    if (lane == 0u) {
        dst_sm[(size_t)row * sm_stride + b] = __ushort_as_half(cg_ggml_le16(blk));
    }
}

/* ==================== Repacked SOA -> FP16 Dequant Kernels (for cuBLASLt Prefill) ==================== */

__global__ __launch_bounds__(128, 6) void ck_dequant_repacked_q4_k_to_f16(
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    __half* __restrict__ dst_f16, uint32_t row_off, uint32_t rows, uint32_t in_dim
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, local_row = blockIdx.x * 4u + warp;
    if (local_row >= rows) return;
    uint32_t row = row_off + local_row;
    uint32_t n_blocks = in_dim >> 8;
    const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 128u;
    const __half2* sm_row = W_sm + (size_t)row * n_blocks * 8u;
    __half* dst_row = dst_f16 + (size_t)local_row * in_dim;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint8_t* qs_b = qs_row + (size_t)b * 128u;
        const __half2* sm_b = sm_row + (size_t)b * 8u;
        __half* dst_b = dst_row + (size_t)b * 256u;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t q = __ldg(&qs_b[c * 32u + lane]);
            float2 sm0 = __half22float2(__ldg(&sm_b[c * 2u]));
            float2 sm1 = __half22float2(__ldg(&sm_b[c * 2u + 1u]));
            dst_b[c * 64u + lane]       = __float2half(fmaf(sm0.x, (float)(q & 0x0Fu), sm0.y));
            dst_b[c * 64u + 32u + lane] = __float2half(fmaf(sm1.x, (float)(q >> 4),    sm1.y));
        }
    }
}

__global__ __launch_bounds__(128, 6) void ck_dequant_repacked_q8_0_to_f16(
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    __half* __restrict__ dst_f16, uint32_t row_off, uint32_t rows, uint32_t in_dim, uint32_t sm_stride
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, local_row = blockIdx.x * 4u + warp;
    if (local_row >= rows) return;
    uint32_t row = row_off + local_row;
    uint32_t n_blocks = in_dim >> 5;
    const int8_t* qs_row = W_qs + (size_t)row * n_blocks * 32u;
    const __half* sm_row = W_sm + (size_t)row * sm_stride;
    __half* dst_row = dst_f16 + (size_t)local_row * in_dim;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float d = __half2float(__ldg(&sm_row[b]));
        int8_t q = __ldg(&qs_row[(size_t)b * 32u + lane]);
        dst_row[(size_t)b * 32u + lane] = __float2half(d * (float)q);
    }
}

__global__ __launch_bounds__(128, 6) void ck_dequant_repacked_q6_k_to_f16(
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    __half* __restrict__ dst_f16, uint32_t row_off, uint32_t rows, uint32_t in_dim
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, local_row = blockIdx.x * 4u + warp;
    if (local_row >= rows) return;
    uint32_t row = row_off + local_row;
    uint32_t n_blk32 = in_dim >> 5;
    const int8_t* qs_row = W_qs + (size_t)row * in_dim;
    const __half* sm_row = W_sm + (size_t)row * (in_dim >> 4);
    __half* dst_row = dst_f16 + (size_t)local_row * in_dim;
    uint32_t hi16 = lane >> 4;
    for (uint32_t c32 = 0u; c32 < n_blk32; ++c32) {
        float ds = __half2float(__ldg(&sm_row[(size_t)c32 * 2u + hi16]));
        int8_t q = __ldg(&qs_row[(size_t)c32 * 32u + lane]);
        dst_row[(size_t)c32 * 32u + lane] = __float2half(ds * (float)q);
    }
}

__global__ __launch_bounds__(128, 6) void ck_dequant_repacked_q5_k_to_f16(
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    __half* __restrict__ dst_f16, uint32_t row_off, uint32_t rows, uint32_t in_dim
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, local_row = blockIdx.x * 4u + warp;
    if (local_row >= rows) return;
    uint32_t row = row_off + local_row;
    uint32_t n_blocks = in_dim >> 8;
    const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 160u;
    const __half2* sm_row = W_sm + (size_t)row * n_blocks * 8u;
    __half* dst_row = dst_f16 + (size_t)local_row * in_dim;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint8_t* qs_b = qs_row + (size_t)b * 160u;
        const __half2* sm_b = sm_row + (size_t)b * 8u;
        __half* dst_b = dst_row + (size_t)b * 256u;
        uint8_t qh_v = __ldg(&qs_b[128u + lane]);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t q = __ldg(&qs_b[c * 32u + lane]);
            uint32_t hi1 = ((qh_v >> (c * 2u)) & 1u) << 4;
            uint32_t hi2 = ((qh_v >> (c * 2u + 1u)) & 1u) << 4;
            float2 sm0 = __half22float2(__ldg(&sm_b[c * 2u]));
            float2 sm1 = __half22float2(__ldg(&sm_b[c * 2u + 1u]));
            dst_b[c * 64u + lane]       = __float2half(fmaf(sm0.x, (float)((q & 0x0Fu) | hi1), sm0.y));
            dst_b[c * 64u + 32u + lane] = __float2half(fmaf(sm1.x, (float)((q >> 4)    | hi2), sm1.y));
        }
    }
}

__global__ __launch_bounds__(128, 6) void ck_dequant_repacked_q4_0_to_f16(
    const uint8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    __half* __restrict__ dst_f16, uint32_t row_off, uint32_t rows, uint32_t in_dim, uint32_t sm_stride
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, local_row = blockIdx.x * 4u + warp;
    if (local_row >= rows) return;
    uint32_t row = row_off + local_row;
    uint32_t n_blocks = in_dim >> 5;
    const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 16u;
    const __half* sm_row = W_sm + (size_t)row * sm_stride;
    __half* dst_row = dst_f16 + (size_t)local_row * in_dim;
    if (lane < 16u) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            float d = __half2float(__ldg(&sm_row[b]));
            uint8_t q = __ldg(&qs_row[(size_t)b * 16u + lane]);
            dst_row[(size_t)b * 32u + lane]       = __float2half(d * ((float)(int)(q & 0x0Fu) - 8.0f));
            dst_row[(size_t)b * 32u + 16u + lane] = __float2half(d * ((float)(int)(q >> 4)    - 8.0f));
        }
    }
}

/* ==================== Repacked SOA Single-Row & Batched Embedding Lookup ==================== */

static __device__ __forceinline__ void cg_embed_repacked_dequant_tile(
    uint32_t repack_kind,
    const uint8_t* __restrict__ W_qs,
    const void* __restrict__ W_sm,
    uint32_t sm_stride,
    uint32_t tid,
    float* __restrict__ dst_batch_base,
    uint32_t num_rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float embed_scale,
    uint32_t tile,
    uint32_t lane
) {
    if (num_rows == 0u) return;
    if (tid >= num_rows) tid = num_rows - 1u;

    if (repack_kind == CG_REPACK_KIND_Q4_K) {
        uint32_t n_blk256 = hidden_size >> 8;
        if (tile >= n_blk256) return;
        size_t blk_idx = (size_t)tid * n_blk256 + tile;
        const uint8_t* qs_b = W_qs + blk_idx * 128u;
        const __half2* sm_b = reinterpret_cast<const __half2*>(W_sm) + blk_idx * 8u;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t q = __ldg(&qs_b[c * 32u + lane]);
            float2 sm0 = __half22float2(__ldg(&sm_b[c * 2u]));
            float2 sm1 = __half22float2(__ldg(&sm_b[c * 2u + 1u]));
            uint32_t base = tile * 256u + c * 64u + lane;
            float v0 = fmaf(sm0.x, (float)(q & 0x0Fu), sm0.y) * embed_scale;
            float v1 = fmaf(sm1.x, (float)(q >> 4),    sm1.y) * embed_scale;
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base, v0);
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base + 32u, v1);
        }
        return;
    }
    if (repack_kind == CG_REPACK_KIND_Q8_0) {
        uint32_t n_blk32 = hidden_size >> 5;
        const int8_t* qs_row = reinterpret_cast<const int8_t*>(W_qs) + (size_t)tid * n_blk32 * 32u;
        const __half* sm_row = reinterpret_cast<const __half*>(W_sm) + (size_t)tid * sm_stride;
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            uint32_t blk_idx = tile * 8u + sub;
            if (blk_idx < n_blk32) {
                float d = __half2float(__ldg(&sm_row[blk_idx]));
                int8_t q = __ldg(&qs_row[(size_t)blk_idx * 32u + lane]);
                uint32_t col = blk_idx * 32u + lane;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, d * (float)q * embed_scale);
            }
        }
        return;
    }
    if (repack_kind == CG_REPACK_KIND_Q6_K) {
        uint32_t n_blk32 = hidden_size >> 5;
        const int8_t* qs_row = reinterpret_cast<const int8_t*>(W_qs) + (size_t)tid * hidden_size;
        const __half* sm_row = reinterpret_cast<const __half*>(W_sm) + (size_t)tid * (hidden_size >> 4);
        uint32_t hi16 = lane >> 4;
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            uint32_t c32 = tile * 8u + sub;
            if (c32 < n_blk32) {
                float ds = __half2float(__ldg(&sm_row[(size_t)c32 * 2u + hi16]));
                int8_t q = __ldg(&qs_row[(size_t)c32 * 32u + lane]);
                uint32_t col = c32 * 32u + lane;
                cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col, ds * (float)q * embed_scale);
            }
        }
        return;
    }
    if (repack_kind == CG_REPACK_KIND_Q5_K) {
        uint32_t n_blk256 = hidden_size >> 8;
        if (tile >= n_blk256) return;
        size_t blk_idx = (size_t)tid * n_blk256 + tile;
        const uint8_t* qs_b = W_qs + blk_idx * 160u;
        const __half2* sm_b = reinterpret_cast<const __half2*>(W_sm) + blk_idx * 8u;
        uint8_t qh_v = __ldg(&qs_b[128u + lane]);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t q = __ldg(&qs_b[c * 32u + lane]);
            uint32_t hi1 = ((qh_v >> (c * 2u)) & 1u) << 4;
            uint32_t hi2 = ((qh_v >> (c * 2u + 1u)) & 1u) << 4;
            float2 sm0 = __half22float2(__ldg(&sm_b[c * 2u]));
            float2 sm1 = __half22float2(__ldg(&sm_b[c * 2u + 1u]));
            uint32_t base = tile * 256u + c * 64u + lane;
            float v0 = fmaf(sm0.x, (float)((q & 0x0Fu) | hi1), sm0.y) * embed_scale;
            float v1 = fmaf(sm1.x, (float)((q >> 4)    | hi2), sm1.y) * embed_scale;
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base, v0);
            cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, base + 32u, v1);
        }
        return;
    }
    if (repack_kind == CG_REPACK_KIND_Q4_0) {
        uint32_t n_blk32 = hidden_size >> 5;
        const uint8_t* qs_row = W_qs + (size_t)tid * n_blk32 * 16u;
        const __half* sm_row = reinterpret_cast<const __half*>(W_sm) + (size_t)tid * sm_stride;
        if (lane < 16u) {
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                uint32_t blk_idx = tile * 8u + sub;
                if (blk_idx < n_blk32) {
                    float d = __half2float(__ldg(&sm_row[blk_idx]));
                    uint8_t q = __ldg(&qs_row[(size_t)blk_idx * 16u + lane]);
                    uint32_t col0 = blk_idx * 32u + lane;
                    cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col0,
                                        d * ((float)(int)(q & 0x0Fu) - 8.0f) * embed_scale);
                    cg_store_embed_elem(dst_batch_base, hidden_size, hc_count, col0 + 16u,
                                        d * ((float)(int)(q >> 4) - 8.0f) * embed_scale);
                }
            }
        }
    }
}

/* Single-token repacked SOA embedding lookup (100% CUDA Graph safe via device step_params[0]).
 * Grid = ((hidden_size + 255) / 256), Block = (32). */
__global__ __launch_bounds__(32, 16) void ck_embed_repacked_single(
    uint32_t repack_kind,
    const uint8_t* __restrict__ W_qs,
    const void* __restrict__ W_sm,
    uint32_t sm_stride,
    uint32_t single_tok_id,
    const uint32_t* __restrict__ step_params,
    float* __restrict__ out_f32,
    uint32_t num_rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float embed_scale
) {
    uint32_t tid = step_params ? step_params[0] : single_tok_id;
    cg_embed_repacked_dequant_tile(
        repack_kind, W_qs, W_sm, sm_stride, tid, out_f32,
        num_rows, hidden_size, hc_count, embed_scale, blockIdx.x, threadIdx.x & 31u);
}

/* Batched repacked SOA embedding lookup (prefill, batch decode, varlen, and Qwen4 HC broadcast).
 * Grid = ((hidden_size + 255) / 256, batch_size), Block = (32). */
__global__ __launch_bounds__(32, 16) void ck_embed_repacked_batch(
    uint32_t repack_kind,
    const uint8_t* __restrict__ W_qs,
    const void* __restrict__ W_sm,
    uint32_t sm_stride,
    const uint32_t* __restrict__ tok_ids,
    float* __restrict__ out_f32,
    uint32_t num_rows,
    uint32_t hidden_size,
    uint32_t hc_count,
    float embed_scale,
    uint32_t batch_size
) {
    uint32_t b = blockIdx.y;
    if (b >= batch_size) return;
    uint32_t tid = __ldg(&tok_ids[b]);
    size_t stride = (size_t)(hc_count > 1u ? hc_count : 1u) * hidden_size;
    cg_embed_repacked_dequant_tile(
        repack_kind, W_qs, W_sm, sm_stride, tid, out_f32 + (size_t)b * stride,
        num_rows, hidden_size, hc_count, embed_scale, blockIdx.x, threadIdx.x & 31u);
}

/* ==================== Repacked M=1 GEMV & Small-Batch (B=2..7 / Small N) Kernels ==================== */

__global__ __launch_bounds__(128, 6) void ck_gemv_q4_k_repacked(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    cg_pdl_wait();
    if (row < out_dim) {
        uint32_t n_blocks = in_dim >> 8, b_local = lane >> 2, c = lane & 3u;
        const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 128u;
        const __half2* sm_row = W_sm + (size_t)row * n_blocks * 8u;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        float acc = 0.0f;
        for (uint32_t bb = 0u; bb < n_blocks; bb += 8u) {
            uint32_t b = bb + b_local;
            if (b < n_blocks) {
                const uint4* q4p = reinterpret_cast<const uint4*>(qs_row + (size_t)b * 128u + (size_t)c * 32u);
                uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm_row + (size_t)b * 8u + (size_t)c * 2u));
                __half2 h0, h1;
                memcpy(&h0, &sm2.x, sizeof(h0));
                memcpy(&h1, &sm2.y, sizeof(h1));
                acc += cg_q4k_repacked_chunk_dot(
                    __ldg(&q4p[0]), __ldg(&q4p[1]), __half22float2(h0), __half22float2(h1),
                    &Xq_i32[(size_t)b * 64u + (size_t)c * 16u], &Xds[(size_t)b * 8u + (size_t)c * 2u]);
            }
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_q4_k_repacked_batch(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    uint32_t n_blocks = in_dim >> 8, b_local = lane >> 2, c = lane & 3u;
    const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 128u;
    const __half2* sm_row = W_sm + (size_t)row * n_blocks * 8u;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    size_t in_i32 = (size_t)(in_dim >> 2), n_ds = (size_t)(in_dim >> 5);
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t bb = 0u; bb < n_blocks; bb += 8u) {
        uint32_t b = bb + b_local;
        if (b < n_blocks) {
            const uint4* q4p = reinterpret_cast<const uint4*>(qs_row + (size_t)b * 128u + (size_t)c * 32u);
            uint4 qa = __ldg(&q4p[0]), qb = __ldg(&q4p[1]);
            uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm_row + (size_t)b * 8u + (size_t)c * 2u));
            __half2 h0, h1;
            memcpy(&h0, &sm2.x, sizeof(h0));
            memcpy(&h1, &sm2.y, sizeof(h1));
            float2 sm0 = __half22float2(h0), sm1 = __half22float2(h1);
            size_t x_off = (size_t)b * 64u + (size_t)c * 16u, ds_off = (size_t)b * 8u + (size_t)c * 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    acc[t] += cg_q4k_repacked_chunk_dot(
                        qa, qb, sm0, sm1, &Xq_i32[(size_t)t * in_i32 + x_off], &Xds[(size_t)t * n_ds + ds_off]);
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

__global__ __launch_bounds__(128, 6) void ck_gemv_q8_0_repacked(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t sm_stride, uint32_t has_bias, uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    cg_pdl_wait();
    if (row < out_dim) {
        uint32_t n_blocks = in_dim >> 5;
        const int4* w_q4 = reinterpret_cast<const int4*>(W_qs + (size_t)row * n_blocks * 32u);
        const __half* sm_row = W_sm + (size_t)row * sm_stride;
        const int4* x_q4 = reinterpret_cast<const int4*>(Xq);
        float acc = 0.0f;
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            acc += cg_q8_0_repacked_blk_dot(
                __ldg(&w_q4[b * 2u]), __ldg(&w_q4[b * 2u + 1u]),
                __half2float(__ldg(&sm_row[b])), &x_q4[b * 2u], __ldg(&Xds[b]).x);
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_q8_0_repacked_batch(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t sm_stride,
    uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    uint32_t n_blocks = in_dim >> 5;
    const int4* w_q4 = reinterpret_cast<const int4*>(W_qs + (size_t)row * n_blocks * 32u);
    const __half* sm_row = W_sm + (size_t)row * sm_stride;
    const int4* x_q4 = reinterpret_cast<const int4*>(Xq);
    size_t in_v4 = (size_t)(in_dim >> 4);
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        int4 q0 = __ldg(&w_q4[b * 2u]), q1 = __ldg(&w_q4[b * 2u + 1u]);
        float d = __half2float(__ldg(&sm_row[b]));
        #pragma unroll
        for (uint32_t t = 0u; t < MAX_B; ++t) {
            if (t < batch_size) {
                acc[t] += cg_q8_0_repacked_blk_dot(
                    q0, q1, d, &x_q4[(size_t)t * in_v4 + (size_t)b * 2u], __ldg(&Xds[(size_t)t * n_blocks + b]).x);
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

__global__ __launch_bounds__(128, 6) void ck_gemv_q6_k_repacked(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    cg_pdl_wait();
    if (row < out_dim) {
        uint32_t n_blk32 = in_dim >> 5;
        const int4* w_q4 = reinterpret_cast<const int4*>(W_qs + (size_t)row * in_dim);
        const __half2* sm_h2 = reinterpret_cast<const __half2*>(W_sm + (size_t)row * (in_dim >> 4));
        const int4* x_q4 = reinterpret_cast<const int4*>(Xq);
        float acc = 0.0f;
        for (uint32_t c32 = lane; c32 < n_blk32; c32 += 32u) {
            acc += cg_q6_k_repacked_blk_dot(
                __ldg(&w_q4[c32 * 2u]), __ldg(&w_q4[c32 * 2u + 1u]),
                __half22float2(__ldg(&sm_h2[c32])), &x_q4[c32 * 2u], __ldg(&Xds[c32]).x);
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_q6_k_repacked_batch(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    uint32_t n_blk32 = in_dim >> 5;
    const int4* w_q4 = reinterpret_cast<const int4*>(W_qs + (size_t)row * in_dim);
    const __half2* sm_h2 = reinterpret_cast<const __half2*>(W_sm + (size_t)row * (in_dim >> 4));
    const int4* x_q4 = reinterpret_cast<const int4*>(Xq);
    size_t in_v4 = (size_t)(in_dim >> 4);
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t c32 = lane; c32 < n_blk32; c32 += 32u) {
        int4 q0 = __ldg(&w_q4[c32 * 2u]), q1 = __ldg(&w_q4[c32 * 2u + 1u]);
        float2 ds = __half22float2(__ldg(&sm_h2[c32]));
        #pragma unroll
        for (uint32_t t = 0u; t < MAX_B; ++t) {
            if (t < batch_size) {
                acc[t] += cg_q6_k_repacked_blk_dot(
                    q0, q1, ds, &x_q4[(size_t)t * in_v4 + (size_t)c32 * 2u], __ldg(&Xds[(size_t)t * n_blk32 + c32]).x);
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

__global__ __launch_bounds__(128, 6) void ck_gemv_q5_k_repacked(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    cg_pdl_wait();
    if (row < out_dim) {
        uint32_t n_blocks = in_dim >> 8, b_local = lane >> 2, c = lane & 3u;
        const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 160u;
        const __half2* sm_row = W_sm + (size_t)row * n_blocks * 8u;
        const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
        float acc = 0.0f;
        for (uint32_t bb = 0u; bb < n_blocks; bb += 8u) {
            uint32_t b = bb + b_local;
            if (b < n_blocks) {
                const uint8_t* blk_qs = qs_row + (size_t)b * 160u;
                const uint4* q4p = reinterpret_cast<const uint4*>(blk_qs + (size_t)c * 32u);
                const uint4* qhp = reinterpret_cast<const uint4*>(blk_qs + 128u);
                uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm_row + (size_t)b * 8u + (size_t)c * 2u));
                __half2 h0, h1;
                memcpy(&h0, &sm2.x, sizeof(h0));
                memcpy(&h1, &sm2.y, sizeof(h1));
                acc += cg_q5k_repacked_chunk_dot(
                    __ldg(&q4p[0]), __ldg(&q4p[1]), __ldg(&qhp[0]), __ldg(&qhp[1]), c,
                    __half22float2(h0), __half22float2(h1),
                    &Xq_i32[(size_t)b * 64u + (size_t)c * 16u], &Xds[(size_t)b * 8u + (size_t)c * 2u]);
            }
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_q5_k_repacked_batch(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    uint32_t n_blocks = in_dim >> 8, b_local = lane >> 2, c = lane & 3u;
    const uint8_t* qs_row = W_qs + (size_t)row * n_blocks * 160u;
    const __half2* sm_row = W_sm + (size_t)row * n_blocks * 8u;
    const int* Xq_i32 = reinterpret_cast<const int*>(Xq);
    size_t in_i32 = (size_t)(in_dim >> 2), n_ds = (size_t)(in_dim >> 5);
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t bb = 0u; bb < n_blocks; bb += 8u) {
        uint32_t b = bb + b_local;
        if (b < n_blocks) {
            const uint8_t* blk_qs = qs_row + (size_t)b * 160u;
            const uint4* q4p = reinterpret_cast<const uint4*>(blk_qs + (size_t)c * 32u);
            const uint4* qhp = reinterpret_cast<const uint4*>(blk_qs + 128u);
            uint4 qa = __ldg(&q4p[0]), qb = __ldg(&q4p[1]);
            uint4 qha = __ldg(&qhp[0]), qhb = __ldg(&qhp[1]);
            uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm_row + (size_t)b * 8u + (size_t)c * 2u));
            __half2 h0, h1;
            memcpy(&h0, &sm2.x, sizeof(h0));
            memcpy(&h1, &sm2.y, sizeof(h1));
            float2 sm0 = __half22float2(h0), sm1 = __half22float2(h1);
            size_t x_off = (size_t)b * 64u + (size_t)c * 16u, ds_off = (size_t)b * 8u + (size_t)c * 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < MAX_B; ++t) {
                if (t < batch_size) {
                    acc[t] += cg_q5k_repacked_chunk_dot(
                        qa, qb, qha, qhb, c, sm0, sm1,
                        &Xq_i32[(size_t)t * in_i32 + x_off], &Xds[(size_t)t * n_ds + ds_off]);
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

__global__ __launch_bounds__(128, 6) void ck_gemv_q4_0_repacked(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t sm_stride, uint32_t has_bias, uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    cg_pdl_wait();
    if (row < out_dim) {
        uint32_t n_blocks = in_dim >> 5;
        const uint4* w_q4 = reinterpret_cast<const uint4*>(W_qs + (size_t)row * n_blocks * 16u);
        const __half* sm_row = W_sm + (size_t)row * sm_stride;
        const int4* x_q4 = reinterpret_cast<const int4*>(Xq);
        float acc = 0.0f;
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            acc += cg_q4_0_repacked_blk_dot(
                __ldg(&w_q4[b]), __half2float(__ldg(&sm_row[b])),
                &x_q4[b * 2u], __ldg(&Xds[b]));
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

template <uint32_t MAX_B>
__global__ __launch_bounds__(128, 6) void ck_gemm_q4_0_repacked_batch(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t sm_stride,
    uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;
    uint32_t n_blocks = in_dim >> 5;
    const uint4* w_q4 = reinterpret_cast<const uint4*>(W_qs + (size_t)row * n_blocks * 16u);
    const __half* sm_row = W_sm + (size_t)row * sm_stride;
    const int4* x_q4 = reinterpret_cast<const int4*>(Xq);
    size_t in_v4 = (size_t)(in_dim >> 4);
    float acc[MAX_B];
    #pragma unroll
    for (uint32_t t = 0u; t < MAX_B; ++t) acc[t] = 0.0f;

    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        uint4 q = __ldg(&w_q4[b]);
        float d = __half2float(__ldg(&sm_row[b]));
        #pragma unroll
        for (uint32_t t = 0u; t < MAX_B; ++t) {
            if (t < batch_size) {
                acc[t] += cg_q4_0_repacked_blk_dot(
                    q, d, &x_q4[(size_t)t * in_v4 + (size_t)b * 2u], __ldg(&Xds[(size_t)t * n_blocks + b]));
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

/* ==================== B=8..32 Shared-Memory Tiled INT8 TensorCore MMA Kernels ==================== */

union CgRepackMmaSmem {
    struct {
        uint32_t xq[32][33]; /* 32 tokens x 128 int8 (32 u32 + 1 pad for bank-conflict-free reads) */
        float xds_d[32][4];  /* 32 tokens x 4 Q8_1 block scales */
        float xds_s[32][4];  /* 32 tokens x 4 Q8_1 block sums (used by Q4_K min term) */
    } stage;
    float red[4][16][32];    /* 4 K-warps x 16 output rows x 32 tokens */
};

__device__ __forceinline__ void cg_mma_stage_k128_tile(
    CgRepackMmaSmem& smem,
    const uint32_t* __restrict__ Xq_u32,
    const float2* __restrict__ Xds,
    size_t in_u32,
    uint32_t n_blk32,
    uint32_t k0,
    uint32_t in_dim,
    uint32_t batch_size
) {
    uint32_t k_u32 = k0 >> 2;
    uint32_t rem_k = in_dim - k0;
    uint32_t cur_v = (rem_k < 128u) ? (rem_k >> 4) : 8u; /* number of 16B uint4 chunks */
    uint32_t n_vec = batch_size * 8u;
    if (cur_v == 8u) {
        for (uint32_t idx = threadIdx.x; idx < n_vec; idx += 128u) {
            uint32_t tok = idx >> 3;
            uint32_t col = (idx & 7u) << 2;
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(&Xq_u32[(size_t)tok * in_u32 + k_u32 + col]));
            smem.stage.xq[tok][col + 0u] = xv.x;
            smem.stage.xq[tok][col + 1u] = xv.y;
            smem.stage.xq[tok][col + 2u] = xv.z;
            smem.stage.xq[tok][col + 3u] = xv.w;
        }
    } else {
        for (uint32_t idx = threadIdx.x; idx < n_vec; idx += 128u) {
            uint32_t tok = idx >> 3;
            uint32_t v = idx & 7u;
            uint32_t col = v << 2;
            if (v < cur_v) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(&Xq_u32[(size_t)tok * in_u32 + k_u32 + col]));
                smem.stage.xq[tok][col + 0u] = xv.x;
                smem.stage.xq[tok][col + 1u] = xv.y;
                smem.stage.xq[tok][col + 2u] = xv.z;
                smem.stage.xq[tok][col + 3u] = xv.w;
            } else {
                smem.stage.xq[tok][col + 0u] = 0u;
                smem.stage.xq[tok][col + 1u] = 0u;
                smem.stage.xq[tok][col + 2u] = 0u;
                smem.stage.xq[tok][col + 3u] = 0u;
            }
        }
    }
    uint32_t n_ds = batch_size * 4u;
    uint32_t k32_base = k0 >> 5;
    for (uint32_t idx = threadIdx.x; idx < n_ds; idx += 128u) {
        uint32_t tok = idx >> 2;
        uint32_t sub = idx & 3u;
        uint32_t blk32 = k32_base + sub;
        if (blk32 < n_blk32) {
            float2 ds = __ldg(&Xds[(size_t)tok * n_blk32 + blk32]);
            smem.stage.xds_d[tok][sub] = ds.x;
            smem.stage.xds_s[tok][sub] = ds.y;
        } else {
            smem.stage.xds_d[tok][sub] = 0.0f;
            smem.stage.xds_s[tok][sub] = 0.0f;
        }
    }
}

template <uint32_t MAX_B_TILES>
__device__ __forceinline__ void cg_mma_epilogue_reduce_store(
    CgRepackMmaSmem& smem,
    const float (*acc)[4],
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t row_base,
    uint32_t out_dim,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t kw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tid = lane & 3u;
    #pragma unroll
    for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
        uint32_t t0 = bt * 8u + tid * 2u;
        smem.red[kw][group_id][t0]          = acc[bt][0];
        smem.red[kw][group_id][t0 + 1u]     = acc[bt][1];
        smem.red[kw][group_id + 8u][t0]     = acc[bt][2];
        smem.red[kw][group_id + 8u][t0 + 1u]= acc[bt][3];
    }
    __syncthreads();
    uint32_t total_out = 16u * batch_size;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
        uint32_t r_loc = idx & 15u;
        uint32_t tok = idx >> 4;
        uint32_t row = row_base + r_loc;
        if (row < out_dim) {
            float val = smem.red[0][r_loc][tok]
                      + smem.red[1][r_loc][tok]
                      + smem.red[2][r_loc][tok]
                      + smem.red[3][r_loc][tok];
            if (has_bias) val += __ldg(&B[row]);
            size_t yidx = (size_t)tok * out_dim + row;
            if (add_residual) Y[yidx] += val; else Y[yidx] = val;
        }
    }
}

template <uint32_t MAX_B_TILES>
__global__ __launch_bounds__(128, 4) void ck_gemm_q4_k_repacked_mma(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    __shared__ CgRepackMmaSmem smem;
    uint32_t kw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 16u;
    uint32_t r0 = row_base + group_id;
    uint32_t r1 = row_base + group_id + 8u;
    uint32_t n_blk256 = in_dim >> 8;
    uint32_t n_blk32 = in_dim >> 5;
    size_t in_u32 = (size_t)(in_dim >> 2);
    size_t qs_row_stride = (size_t)n_blk256 * 128u;
    size_t sm_row_stride = (size_t)n_blk256 * 8u;
    const uint32_t* Xq_u32 = reinterpret_cast<const uint32_t*>(Xq);

    float acc[MAX_B_TILES][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
        acc[bt][0] = 0.0f; acc[bt][1] = 0.0f; acc[bt][2] = 0.0f; acc[bt][3] = 0.0f;
    }

    uint32_t is_hi = kw & 1u;
    for (uint32_t k0 = 0u; k0 < in_dim; k0 += 128u) {
        cg_mma_stage_k128_tile(smem, Xq_u32, Xds, in_u32, n_blk32, k0, in_dim, batch_size);
        __syncthreads();

        uint32_t b256 = k0 >> 8;
        uint32_t half_idx = (k0 >> 7) & 1u;
        uint32_t c = half_idx * 2u + (kw >> 1);
        uint32_t sm_idx = b256 * 8u + c * 2u + is_hi;
        size_t qs_off = (size_t)b256 * 128u + (size_t)c * 32u;

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float2 sm0 = make_float2(0.0f, 0.0f), sm1 = make_float2(0.0f, 0.0f);
        if (r0 < out_dim) {
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r0 * qs_row_stride + qs_off);
            uint32_t raw_lo = __ldg(&qp0[tid]);
            uint32_t raw_hi = __ldg(&qp0[4u + tid]);
            a0 = is_hi ? ((raw_lo >> 4) & 0x0F0F0F0Fu) : (raw_lo & 0x0F0F0F0Fu);
            a2 = is_hi ? ((raw_hi >> 4) & 0x0F0F0F0Fu) : (raw_hi & 0x0F0F0F0Fu);
            sm0 = __half22float2(__ldg(&W_sm[(size_t)r0 * sm_row_stride + sm_idx]));
        }
        if (r1 < out_dim) {
            const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r1 * qs_row_stride + qs_off);
            uint32_t raw_lo = __ldg(&qp1[tid]);
            uint32_t raw_hi = __ldg(&qp1[4u + tid]);
            a1 = is_hi ? ((raw_lo >> 4) & 0x0F0F0F0Fu) : (raw_lo & 0x0F0F0F0Fu);
            a3 = is_hi ? ((raw_hi >> 4) & 0x0F0F0F0Fu) : (raw_hi & 0x0F0F0F0Fu);
            sm1 = __half22float2(__ldg(&W_sm[(size_t)r1 * sm_row_stride + sm_idx]));
        }

        uint32_t x_col0 = kw * 8u + tid;
        uint32_t x_col1 = x_col0 + 4u;
        #pragma unroll
        for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
            uint32_t tok_b = bt * 8u + group_id;
            uint32_t b0 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col0] : 0u;
            uint32_t b1 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col1] : 0u;
            int d0, d1, d2, d3;
            cg_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            uint32_t t0 = bt * 8u + tid * 2u;
            uint32_t t1 = t0 + 1u;
            float dx0 = (t0 < batch_size) ? smem.stage.xds_d[t0][kw] : 0.0f;
            float sx0 = (t0 < batch_size) ? smem.stage.xds_s[t0][kw] : 0.0f;
            float dx1 = (t1 < batch_size) ? smem.stage.xds_d[t1][kw] : 0.0f;
            float sx1 = (t1 < batch_size) ? smem.stage.xds_s[t1][kw] : 0.0f;
            acc[bt][0] += fmaf(sm0.x * dx0, (float)d0, sm0.y * sx0);
            acc[bt][1] += fmaf(sm0.x * dx1, (float)d1, sm0.y * sx1);
            acc[bt][2] += fmaf(sm1.x * dx0, (float)d2, sm1.y * sx0);
            acc[bt][3] += fmaf(sm1.x * dx1, (float)d3, sm1.y * sx1);
        }
        __syncthreads();
    }

    cg_mma_epilogue_reduce_store<MAX_B_TILES>(smem, acc, B, Y, row_base, out_dim, has_bias, add_residual, batch_size);
}

template <uint32_t MAX_B_TILES>
__global__ __launch_bounds__(128, 4) void ck_gemm_q8_0_repacked_mma(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t sm_stride,
    uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    __shared__ CgRepackMmaSmem smem;
    uint32_t kw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 16u;
    uint32_t r0 = row_base + group_id;
    uint32_t r1 = row_base + group_id + 8u;
    uint32_t n_blk32 = in_dim >> 5;
    size_t in_u32 = (size_t)(in_dim >> 2);
    const uint32_t* Xq_u32 = reinterpret_cast<const uint32_t*>(Xq);

    float acc[MAX_B_TILES][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
        acc[bt][0] = 0.0f; acc[bt][1] = 0.0f; acc[bt][2] = 0.0f; acc[bt][3] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < in_dim; k0 += 128u) {
        cg_mma_stage_k128_tile(smem, Xq_u32, Xds, in_u32, n_blk32, k0, in_dim, batch_size);
        __syncthreads();

        uint32_t k32 = (k0 >> 5) + kw;
        if (k32 < n_blk32) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (r0 < out_dim) {
                const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r0 * in_dim + (size_t)k32 * 32u);
                a0 = __ldg(&qp0[tid]);
                a2 = __ldg(&qp0[4u + tid]);
                dw0 = __half2float(__ldg(&W_sm[(size_t)r0 * sm_stride + k32]));
            }
            if (r1 < out_dim) {
                const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r1 * in_dim + (size_t)k32 * 32u);
                a1 = __ldg(&qp1[tid]);
                a3 = __ldg(&qp1[4u + tid]);
                dw1 = __half2float(__ldg(&W_sm[(size_t)r1 * sm_stride + k32]));
            }

            uint32_t x_col0 = kw * 8u + tid;
            uint32_t x_col1 = x_col0 + 4u;
            #pragma unroll
            for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
                uint32_t tok_b = bt * 8u + group_id;
                uint32_t b0 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col0] : 0u;
                uint32_t b1 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col1] : 0u;
                int d0, d1, d2, d3;
                cg_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                uint32_t t0 = bt * 8u + tid * 2u;
                uint32_t t1 = t0 + 1u;
                float dx0 = (t0 < batch_size) ? smem.stage.xds_d[t0][kw] : 0.0f;
                float dx1 = (t1 < batch_size) ? smem.stage.xds_d[t1][kw] : 0.0f;
                acc[bt][0] = fmaf(dw0 * dx0, (float)d0, acc[bt][0]);
                acc[bt][1] = fmaf(dw0 * dx1, (float)d1, acc[bt][1]);
                acc[bt][2] = fmaf(dw1 * dx0, (float)d2, acc[bt][2]);
                acc[bt][3] = fmaf(dw1 * dx1, (float)d3, acc[bt][3]);
            }
        }
        __syncthreads();
    }

    cg_mma_epilogue_reduce_store<MAX_B_TILES>(smem, acc, B, Y, row_base, out_dim, has_bias, add_residual, batch_size);
}

/*
 * Q6_K 32-row/CTA (2x M-tile) TensorCore MMA using exact m16n8k16 (zero wasted half-empty operands):
 * amortizes SMEM Xq/Xds staging over 32 output rows, reuses activation registers b0/b1 across both
 * 16-row tiles, and preserves 100% lossless per-16-element sub-block scaling (ds.x, ds.y).
 */
template <uint32_t MAX_B_TILES>
__global__ __launch_bounds__(128, 4) void ck_gemm_q6_k_repacked_mma(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const int8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    __shared__ CgRepackMmaSmem smem;
    uint32_t kw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 32u;
    uint32_t r0 = row_base + group_id;
    uint32_t r1 = row_base + group_id + 8u;
    uint32_t r2 = row_base + 16u + group_id;
    uint32_t r3 = row_base + 24u + group_id;
    uint32_t n_blk32 = in_dim >> 5;
    size_t in_u32 = (size_t)(in_dim >> 2);
    const uint32_t* Xq_u32 = reinterpret_cast<const uint32_t*>(Xq);
    const __half2* W_sm_h2 = reinterpret_cast<const __half2*>(W_sm);

    float acc0[MAX_B_TILES][4];
    float acc1[MAX_B_TILES][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
        acc0[bt][0] = 0.0f; acc0[bt][1] = 0.0f; acc0[bt][2] = 0.0f; acc0[bt][3] = 0.0f;
        acc1[bt][0] = 0.0f; acc1[bt][1] = 0.0f; acc1[bt][2] = 0.0f; acc1[bt][3] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < in_dim; k0 += 128u) {
        cg_mma_stage_k128_tile(smem, Xq_u32, Xds, in_u32, n_blk32, k0, in_dim, batch_size);
        __syncthreads();

        uint32_t k32 = (k0 >> 5) + kw;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        float2 ds0 = make_float2(0.0f, 0.0f), ds1 = make_float2(0.0f, 0.0f);
        float2 ds2 = make_float2(0.0f, 0.0f), ds3 = make_float2(0.0f, 0.0f);
        if (r0 < out_dim) {
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r0 * in_dim + (size_t)k32 * 32u);
            a0 = __ldg(&qp0[tid]);
            a2 = __ldg(&qp0[4u + tid]);
            ds0 = __half22float2(__ldg(&W_sm_h2[(size_t)r0 * n_blk32 + k32]));
        }
        if (r1 < out_dim) {
            const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r1 * in_dim + (size_t)k32 * 32u);
            a1 = __ldg(&qp1[tid]);
            a3 = __ldg(&qp1[4u + tid]);
            ds1 = __half22float2(__ldg(&W_sm_h2[(size_t)r1 * n_blk32 + k32]));
        }
        if (r2 < out_dim) {
            const uint32_t* qp2 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r2 * in_dim + (size_t)k32 * 32u);
            c0 = __ldg(&qp2[tid]);
            c2 = __ldg(&qp2[4u + tid]);
            ds2 = __half22float2(__ldg(&W_sm_h2[(size_t)r2 * n_blk32 + k32]));
        }
        if (r3 < out_dim) {
            const uint32_t* qp3 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r3 * in_dim + (size_t)k32 * 32u);
            c1 = __ldg(&qp3[tid]);
            c3 = __ldg(&qp3[4u + tid]);
            ds3 = __half22float2(__ldg(&W_sm_h2[(size_t)r3 * n_blk32 + k32]));
        }

        uint32_t x_col0 = kw * 8u + tid;
        uint32_t x_col1 = x_col0 + 4u;
        #pragma unroll
        for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
            uint32_t tok_b = bt * 8u + group_id;
            uint32_t b0 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col0] : 0u;
            uint32_t b1 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col1] : 0u;
            int lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
            int mlo0, mlo1, mlo2, mlo3, mhi0, mhi1, mhi2, mhi3;
            cg_mma_m16n8k16_s8(lo0, lo1, lo2, lo3, a0, a1, b0, 0, 0, 0, 0);
            cg_mma_m16n8k16_s8(mlo0, mlo1, mlo2, mlo3, c0, c1, b0, 0, 0, 0, 0);
            cg_mma_m16n8k16_s8(hi0, hi1, hi2, hi3, a2, a3, b1, 0, 0, 0, 0);
            cg_mma_m16n8k16_s8(mhi0, mhi1, mhi2, mhi3, c2, c3, b1, 0, 0, 0, 0);
            uint32_t t0 = bt * 8u + tid * 2u;
            uint32_t t1 = t0 + 1u;
            float dx0 = (t0 < batch_size) ? smem.stage.xds_d[t0][kw] : 0.0f;
            float dx1 = (t1 < batch_size) ? smem.stage.xds_d[t1][kw] : 0.0f;
            acc0[bt][0] += dx0 * fmaf(ds0.x, (float)lo0, ds0.y * (float)hi0);
            acc0[bt][1] += dx1 * fmaf(ds0.x, (float)lo1, ds0.y * (float)hi1);
            acc0[bt][2] += dx0 * fmaf(ds1.x, (float)lo2, ds1.y * (float)hi2);
            acc0[bt][3] += dx1 * fmaf(ds1.x, (float)lo3, ds1.y * (float)hi3);
            acc1[bt][0] += dx0 * fmaf(ds2.x, (float)mlo0, ds2.y * (float)mhi0);
            acc1[bt][1] += dx1 * fmaf(ds2.x, (float)mlo1, ds2.y * (float)mhi1);
            acc1[bt][2] += dx0 * fmaf(ds3.x, (float)mlo2, ds3.y * (float)mhi2);
            acc1[bt][3] += dx1 * fmaf(ds3.x, (float)mlo3, ds3.y * (float)mhi3);
        }
        __syncthreads();
    }

    cg_mma_epilogue_reduce_store<MAX_B_TILES>(smem, acc0, B, Y, row_base, out_dim, has_bias, add_residual, batch_size);
    __syncthreads();
    cg_mma_epilogue_reduce_store<MAX_B_TILES>(smem, acc1, B, Y, row_base + 16u, out_dim, has_bias, add_residual, batch_size);
}

template <uint32_t MAX_B_TILES>
__global__ __launch_bounds__(128, 4) void ck_gemm_q5_k_repacked_mma(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half2* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    __shared__ CgRepackMmaSmem smem;
    uint32_t kw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 16u;
    uint32_t r0 = row_base + group_id;
    uint32_t r1 = row_base + group_id + 8u;
    uint32_t n_blk256 = in_dim >> 8;
    uint32_t n_blk32 = in_dim >> 5;
    size_t in_u32 = (size_t)(in_dim >> 2);
    size_t qs_row_stride = (size_t)n_blk256 * 160u;
    size_t sm_row_stride = (size_t)n_blk256 * 8u;
    const uint32_t* Xq_u32 = reinterpret_cast<const uint32_t*>(Xq);

    float acc[MAX_B_TILES][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
        acc[bt][0] = 0.0f; acc[bt][1] = 0.0f; acc[bt][2] = 0.0f; acc[bt][3] = 0.0f;
    }

    uint32_t is_hi = kw & 1u;
    for (uint32_t k0 = 0u; k0 < in_dim; k0 += 128u) {
        cg_mma_stage_k128_tile(smem, Xq_u32, Xds, in_u32, n_blk32, k0, in_dim, batch_size);
        __syncthreads();

        uint32_t b256 = k0 >> 8;
        uint32_t half_idx = (k0 >> 7) & 1u;
        uint32_t c = half_idx * 2u + (kw >> 1);
        uint32_t sm_idx = b256 * 8u + c * 2u + is_hi;
        uint32_t sh_bit = c * 2u + is_hi;
        size_t blk_off = (size_t)b256 * 160u;
        size_t qs_off = blk_off + (size_t)c * 32u;
        size_t qh_off = blk_off + 128u;

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float2 sm0 = make_float2(0.0f, 0.0f), sm1 = make_float2(0.0f, 0.0f);
        if (r0 < out_dim) {
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r0 * qs_row_stride + qs_off);
            const uint32_t* qh0 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r0 * qs_row_stride + qh_off);
            uint32_t raw_lo = __ldg(&qp0[tid]);
            uint32_t raw_hi = __ldg(&qp0[4u + tid]);
            uint32_t h_lo = (__ldg(&qh0[tid]) >> sh_bit) & 0x01010101u;
            uint32_t h_hi = (__ldg(&qh0[4u + tid]) >> sh_bit) & 0x01010101u;
            a0 = (is_hi ? ((raw_lo >> 4) & 0x0F0F0F0Fu) : (raw_lo & 0x0F0F0F0Fu)) | (h_lo << 4);
            a2 = (is_hi ? ((raw_hi >> 4) & 0x0F0F0F0Fu) : (raw_hi & 0x0F0F0F0Fu)) | (h_hi << 4);
            sm0 = __half22float2(__ldg(&W_sm[(size_t)r0 * sm_row_stride + sm_idx]));
        }
        if (r1 < out_dim) {
            const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r1 * qs_row_stride + qs_off);
            const uint32_t* qh1 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r1 * qs_row_stride + qh_off);
            uint32_t raw_lo = __ldg(&qp1[tid]);
            uint32_t raw_hi = __ldg(&qp1[4u + tid]);
            uint32_t h_lo = (__ldg(&qh1[tid]) >> sh_bit) & 0x01010101u;
            uint32_t h_hi = (__ldg(&qh1[4u + tid]) >> sh_bit) & 0x01010101u;
            a1 = (is_hi ? ((raw_lo >> 4) & 0x0F0F0F0Fu) : (raw_lo & 0x0F0F0F0Fu)) | (h_lo << 4);
            a3 = (is_hi ? ((raw_hi >> 4) & 0x0F0F0F0Fu) : (raw_hi & 0x0F0F0F0Fu)) | (h_hi << 4);
            sm1 = __half22float2(__ldg(&W_sm[(size_t)r1 * sm_row_stride + sm_idx]));
        }

        uint32_t x_col0 = kw * 8u + tid;
        uint32_t x_col1 = x_col0 + 4u;
        #pragma unroll
        for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
            uint32_t tok_b = bt * 8u + group_id;
            uint32_t b0 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col0] : 0u;
            uint32_t b1 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col1] : 0u;
            int d0, d1, d2, d3;
            cg_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            uint32_t t0 = bt * 8u + tid * 2u;
            uint32_t t1 = t0 + 1u;
            float dx0 = (t0 < batch_size) ? smem.stage.xds_d[t0][kw] : 0.0f;
            float sx0 = (t0 < batch_size) ? smem.stage.xds_s[t0][kw] : 0.0f;
            float dx1 = (t1 < batch_size) ? smem.stage.xds_d[t1][kw] : 0.0f;
            float sx1 = (t1 < batch_size) ? smem.stage.xds_s[t1][kw] : 0.0f;
            acc[bt][0] += fmaf(sm0.x * dx0, (float)d0, sm0.y * sx0);
            acc[bt][1] += fmaf(sm0.x * dx1, (float)d1, sm0.y * sx1);
            acc[bt][2] += fmaf(sm1.x * dx0, (float)d2, sm1.y * sx0);
            acc[bt][3] += fmaf(sm1.x * dx1, (float)d3, sm1.y * sx1);
        }
        __syncthreads();
    }

    cg_mma_epilogue_reduce_store<MAX_B_TILES>(smem, acc, B, Y, row_base, out_dim, has_bias, add_residual, batch_size);
}

template <uint32_t MAX_B_TILES>
__global__ __launch_bounds__(128, 4) void ck_gemm_q4_0_repacked_mma(
    const int8_t* __restrict__ Xq, const float2* __restrict__ Xds,
    const uint8_t* __restrict__ W_qs, const __half* __restrict__ W_sm,
    const float* __restrict__ B, float* __restrict__ Y,
    uint32_t out_dim, uint32_t in_dim, uint32_t sm_stride,
    uint32_t has_bias, uint32_t add_residual, uint32_t batch_size
) {
    __shared__ CgRepackMmaSmem smem;
    uint32_t kw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 16u;
    uint32_t r0 = row_base + group_id;
    uint32_t r1 = row_base + group_id + 8u;
    uint32_t n_blk32 = in_dim >> 5;
    size_t in_u32 = (size_t)(in_dim >> 2);
    size_t qs_row_stride = (size_t)n_blk32 * 16u;
    const uint32_t* Xq_u32 = reinterpret_cast<const uint32_t*>(Xq);

    float acc[MAX_B_TILES][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
        acc[bt][0] = 0.0f; acc[bt][1] = 0.0f; acc[bt][2] = 0.0f; acc[bt][3] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < in_dim; k0 += 128u) {
        cg_mma_stage_k128_tile(smem, Xq_u32, Xds, in_u32, n_blk32, k0, in_dim, batch_size);
        __syncthreads();

        uint32_t k32 = (k0 >> 5) + kw;
        if (k32 < n_blk32) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (r0 < out_dim) {
                const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r0 * qs_row_stride + (size_t)k32 * 16u);
                uint32_t raw0 = __ldg(&qp0[tid]);
                a0 = raw0 & 0x0F0F0F0Fu;
                a2 = (raw0 >> 4) & 0x0F0F0F0Fu;
                dw0 = __half2float(__ldg(&W_sm[(size_t)r0 * sm_stride + k32]));
            }
            if (r1 < out_dim) {
                const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(W_qs + (size_t)r1 * qs_row_stride + (size_t)k32 * 16u);
                uint32_t raw1 = __ldg(&qp1[tid]);
                a1 = raw1 & 0x0F0F0F0Fu;
                a3 = (raw1 >> 4) & 0x0F0F0F0Fu;
                dw1 = __half2float(__ldg(&W_sm[(size_t)r1 * sm_stride + k32]));
            }

            uint32_t x_col0 = kw * 8u + tid;
            uint32_t x_col1 = x_col0 + 4u;
            #pragma unroll
            for (uint32_t bt = 0u; bt < MAX_B_TILES; ++bt) {
                uint32_t tok_b = bt * 8u + group_id;
                uint32_t b0 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col0] : 0u;
                uint32_t b1 = (tok_b < batch_size) ? smem.stage.xq[tok_b][x_col1] : 0u;
                int d0, d1, d2, d3;
                cg_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                uint32_t t0 = bt * 8u + tid * 2u;
                uint32_t t1 = t0 + 1u;
                float dx0 = (t0 < batch_size) ? smem.stage.xds_d[t0][kw] : 0.0f;
                float sx0 = (t0 < batch_size) ? smem.stage.xds_s[t0][kw] : 0.0f;
                float dx1 = (t1 < batch_size) ? smem.stage.xds_d[t1][kw] : 0.0f;
                float sx1 = (t1 < batch_size) ? smem.stage.xds_s[t1][kw] : 0.0f;
                acc[bt][0] += dw0 * fmaf(dx0, (float)d0, -8.0f * sx0);
                acc[bt][1] += dw0 * fmaf(dx1, (float)d1, -8.0f * sx1);
                acc[bt][2] += dw1 * fmaf(dx0, (float)d2, -8.0f * sx0);
                acc[bt][3] += dw1 * fmaf(dx1, (float)d3, -8.0f * sx1);
            }
        }
        __syncthreads();
    }

    cg_mma_epilogue_reduce_store<MAX_B_TILES>(smem, acc, B, Y, row_base, out_dim, has_bias, add_residual, batch_size);
}

/* ==================== Repack Host State & In-Place Streaming Repacker ==================== */

static inline uint32_t cg_repack_ptr_hash(const void* ptr) {
    uintptr_t v = (uintptr_t)ptr;
    v ^= v >> 33;
    v *= (uintptr_t)0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return (uint32_t)v & (CG_REPACK_HASH_CAP - 1u);
}

static inline void cg_repack_hash_insert(
    CudaGraphModel* m, const void* key, const CgRepackedTensor* val
) {
    if (!m || !key || !val) return;
    uint32_t idx = cg_repack_ptr_hash(key);
    for (uint32_t s = 0u; s < CG_REPACK_HASH_CAP; ++s) {
        if (m->repack_hash_keys[idx] == NULL || m->repack_hash_keys[idx] == key) {
            m->repack_hash_keys[idx] = key;
            m->repack_hash_vals[idx] = val;
            return;
        }
        idx = (idx + 1u) & (CG_REPACK_HASH_CAP - 1u);
    }
}

static inline const CgRepackedTensor* cg_repack_lookup(const CudaGraphModel* m, const void* orig_w) {
    if (!m || !m->weight_repack_active || !orig_w) return NULL;
    if (orig_w == (const void*)&m->lm_head_repacked) {
        return (m->lm_head_repacked.magic == CG_REPACK_SENTINEL_MAGIC &&
                m->lm_head_repacked.active != CG_REPACK_KIND_NONE)
            ? &m->lm_head_repacked : NULL;
    }
    if (m->layers && m->cfg.num_layers > 0u) {
        uintptr_t p = (uintptr_t)orig_w;
        uintptr_t lo = (uintptr_t)m->layers;
        uintptr_t hi = (uintptr_t)(m->layers + m->cfg.num_layers);
        if (p >= lo && p < hi) {
            const CgRepackedTensor* rt = (const CgRepackedTensor*)orig_w;
            return (rt->magic == CG_REPACK_SENTINEL_MAGIC &&
                    rt->active != CG_REPACK_KIND_NONE) ? rt : NULL;
        }
    }
    uint32_t idx = cg_repack_ptr_hash(orig_w);
    for (uint32_t s = 0u; s < CG_REPACK_HASH_CAP; ++s) {
        const void* k = m->repack_hash_keys[idx];
        if (k == NULL) return NULL;
        if (k == orig_w) return m->repack_hash_vals[idx];
        idx = (idx + 1u) & (CG_REPACK_HASH_CAP - 1u);
    }
    return NULL;
}

static void cg_free_repacked_tensor(CgRepackedTensor* rt) {
    if (!rt) return;
    cudaFree(rt->d_qs);
    cudaFree(rt->d_sm);
    memset(rt, 0, sizeof(*rt));
}

static void cg_free_model_repacked(CudaGraphModel* m) {
    if (!m) return;
    uint32_t surviving_layers = 0u;
    uint64_t surviving_bytes = 0ull;
    int any_inplace = 0;
    if (m->layers) {
        for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
            int layer_has_surviving = 0;
            for (uint32_t s = 0u; s < CG_REPACK_MAX_SLOTS; ++s) {
                CgRepackedTensor* rt = &m->layers[l].repacked_slots[s];
                if (rt->inplace_freed == 0u) {
                    if (rt->d_qs != NULL || rt->d_sm != NULL || rt->active != CG_REPACK_KIND_NONE) {
                        cg_free_repacked_tensor(rt);
                    }
                } else if (rt->active != CG_REPACK_KIND_NONE) {
                    surviving_bytes += (uint64_t)rt->total_bytes;
                    layer_has_surviving = 1;
                    any_inplace = 1;
                }
            }
            if (layer_has_surviving) surviving_layers++;
        }
    }
    if (m->lm_head_repacked.inplace_freed == 0u) {
        if (m->lm_head_repacked.d_qs != NULL || m->lm_head_repacked.d_sm != NULL ||
            m->lm_head_repacked.active != CG_REPACK_KIND_NONE) {
            cg_free_repacked_tensor(&m->lm_head_repacked);
        }
    } else if (m->lm_head_repacked.active != CG_REPACK_KIND_NONE) {
        surviving_bytes += (uint64_t)m->lm_head_repacked.total_bytes;
        any_inplace = 1;
    }
    memset(m->repack_hash_keys, 0, sizeof(m->repack_hash_keys));
    memset(m->repack_hash_vals, 0, sizeof(m->repack_hash_vals));
    m->repack_inplace_active = any_inplace ? 1u : 0u;
    m->weight_repack_active = (surviving_bytes > 0ull) ? 1u : 0u;
    m->repacked_layer_count = surviving_layers;
    m->repacked_bytes = surviving_bytes;
}

/*
 * Repacks one GGML tensor into 16B-aligned SOA layout.
 * When `inplace != 0`: synchronizes `stream`, immediately frees `*io_w_ptr`,
 * replaces `*io_w_ptr = (uint8_t*)out_rt` (sentinel), and credits `orig_bytes` back to `*io_budget_rem`.
 * Returns: 1 = repacked, 0 = skipped (unsupported/already repacked), -1 = budget insufficient / OOM.
 */
static int cg_repack_tensor_gpu(
    const CudaGraphModel* m, cudaStream_t stream, CgWeightSpec spec, uint8_t** io_w_ptr,
    uint32_t out_dim, uint32_t in_dim, int inplace,
    size_t* io_budget_rem, uint64_t* io_freed_bytes, CgRepackedTensor* out_rt
) {
    if (!m || !io_w_ptr || !*io_w_ptr || !out_rt || !io_budget_rem || out_dim == 0u || in_dim == 0u) return 0;
    if (cg_is_repack_sentinel(m, *io_w_ptr) || out_rt->d_qs != NULL || out_rt->d_sm != NULL) return 0;
    if (spec.mode != PRISM_METAL_QUANT_GGML) return 0;
    if (in_dim > m->buf_xq_cap) return 0;

    int is_q4k = (spec.ggml_kind == CG_GGML_Q4_K && (in_dim & 255u) == 0u);
    int is_q80 = (spec.ggml_kind == CG_GGML_Q8_0 && (in_dim & 31u) == 0u);
    int is_q6k = (spec.ggml_kind == CG_GGML_Q6_K && (in_dim & 255u) == 0u);
    int is_q5k = (spec.ggml_kind == CG_GGML_Q5_K && (in_dim & 255u) == 0u);
    int is_q40 = (spec.ggml_kind == CG_GGML_Q4_0 && (in_dim & 31u) == 0u);
    if (!is_q4k && !is_q80 && !is_q6k && !is_q5k && !is_q40) return 0;

    uint32_t n_blk = (is_q80 || is_q40) ? (in_dim >> 5) : (in_dim >> 8);
    uint32_t sm_stride = (is_q4k || is_q5k) ? (n_blk * 8u)
                       : (is_q6k ? (n_blk * 16u) : ((n_blk + 7u) & ~7u));
    size_t qs_bytes = is_q4k ? ((size_t)out_dim * n_blk * 128u)
                    : (is_q5k ? ((size_t)out_dim * n_blk * 160u)
                    : (is_q6k ? ((size_t)out_dim * n_blk * 256u)
                    : (is_q80 ? ((size_t)out_dim * n_blk * 32u)
                              : ((size_t)out_dim * n_blk * 16u))));
    size_t sm_bytes = (size_t)out_dim * sm_stride * ((is_q4k || is_q5k) ? sizeof(__half2) : sizeof(__half));
    size_t need = qs_bytes + sm_bytes;
    if (need > *io_budget_rem) return -1;

    uint8_t* orig_w = *io_w_ptr;
    size_t src_rb = cg_ggml_row_bytes(spec.ggml_kind, in_dim);
    size_t orig_bytes = (size_t)out_dim * src_rb;

    uint8_t* d_qs = NULL;
    void* d_sm = NULL;
    if (cudaMalloc((void**)&d_qs, qs_bytes) != cudaSuccess ||
        cudaMalloc(&d_sm, sm_bytes) != cudaSuccess) {
        cudaFree(d_qs); cudaFree(d_sm);
        (void)cudaGetLastError();
        return -1;
    }
    if (is_q4k) {
        ck_repack_q4_k_soa<<<dim3(out_dim, n_blk), 32, 0, stream>>>(
            orig_w, d_qs, (__half2*)d_sm, out_dim, n_blk, src_rb);
    } else if (is_q5k) {
        ck_repack_q5_k_soa<<<dim3(out_dim, n_blk), 32, 0, stream>>>(
            orig_w, d_qs, (__half2*)d_sm, out_dim, n_blk, src_rb);
    } else if (is_q80) {
        ck_repack_q8_0_soa<<<dim3(out_dim, n_blk), 32, 0, stream>>>(
            orig_w, (int8_t*)d_qs, (__half*)d_sm, out_dim, n_blk, sm_stride, src_rb);
    } else if (is_q40) {
        ck_repack_q4_0_soa<<<dim3(out_dim, n_blk), 32, 0, stream>>>(
            orig_w, d_qs, (__half*)d_sm, out_dim, n_blk, sm_stride, src_rb);
    } else {
        ck_repack_q6_k_soa<<<dim3(out_dim, n_blk), 32, 0, stream>>>(
            orig_w, (int8_t*)d_qs, (__half*)d_sm, out_dim, n_blk, src_rb);
    }
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(d_qs); cudaFree(d_sm);
        return -1;
    }

    out_rt->magic = CG_REPACK_SENTINEL_MAGIC;
    out_rt->active = is_q4k ? CG_REPACK_KIND_Q4_K
                   : (is_q5k ? CG_REPACK_KIND_Q5_K
                   : (is_q80 ? CG_REPACK_KIND_Q8_0
                   : (is_q40 ? CG_REPACK_KIND_Q4_0 : CG_REPACK_KIND_Q6_K)));
    out_rt->out_dim = out_dim;
    out_rt->in_dim = in_dim;
    out_rt->sm_stride = sm_stride;
    out_rt->inplace_freed = 0u;
    out_rt->d_qs = d_qs;
    out_rt->d_sm = d_sm;
    out_rt->total_bytes = need;

    if (inplace) {
        cudaError_t sync_err = stream ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
        if (sync_err == cudaSuccess) {
            cudaFree(orig_w);
            *io_w_ptr = (uint8_t*)out_rt;
            out_rt->inplace_freed = 1u;
            *io_budget_rem = (*io_budget_rem - need) + orig_bytes;
            if (io_freed_bytes) *io_freed_bytes += (uint64_t)orig_bytes;
        } else {
            (void)cudaGetLastError();
            *io_budget_rem -= need;
        }
    } else {
        *io_budget_rem -= need;
    }
    return 1;
}

static void cg_run_weight_repack_locked(CudaGraphModel* m, float budget_ratio) {
    if (!m) return;
    /* Free any previously non-inplace repacked tensors while preserving inplace-freed slots. */
    cg_free_model_repacked(m);
    if (m->has_dense_on_host || m->has_dense_on_host_pageable) return;
    if (budget_ratio <= 0.0f) return;
    /* In-place freeing requires Q8_1 scratch buffers so repacked GEMV/GEMM can always run. */
    int allow_inplace = (m->buf_xq != NULL && m->buf_q8_1_ds != NULL &&
                         m->buf_xq_batch != NULL && m->buf_q8_1_ds_batch != NULL) ? 1 : 0;

    size_t free_v = 0u, total_v = 0u;
    if (cudaMemGetInfo(&free_v, &total_v) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    // Reserve >= 640 MiB of physical VRAM after weight repacking for CUDA Graph exec pools,
    // cuBLASLt workspaces, and runtime scratch buffers to prevent WDDM host-RAM oversubscription.
    const size_t safety_res = 640ull * 1024ull * 1024ull;
    if (free_v <= safety_res) return;
    size_t safe_avail = free_v - safety_res;
    size_t budget_rem = safe_avail;
    if (budget_ratio > 0.0f && budget_ratio < 1.0f) {
        budget_rem = (size_t)((double)safe_avail * (double)budget_ratio);
        if (budget_rem > safe_avail) budget_rem = safe_avail;
    }
    if (budget_rem == 0u) return;

    size_t initial_budget = budget_rem;
    uint32_t repacked_tensors = 0u;
    uint32_t skipped_tensors = 0u;
    uint64_t new_repacked_bytes = 0ull;
    uint64_t freed_bytes = 0ull;
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;

    struct CgRepackItem { uint32_t slot; CgWeightSpec spec; uint8_t** ptr_slot; uint32_t od; uint32_t id; };
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        CgRepackItem items[12];
        uint32_t n_items = 0u;
#define CG_PUSH_REPACK(sl, sp, pt_addr, o, d) \
    do { \
        if (*(pt_addr) && n_items < 12u) { \
            items[n_items].slot = (sl); \
            items[n_items].spec = (sp); \
            items[n_items].ptr_slot = (pt_addr); \
            items[n_items].od = (o); \
            items[n_items].id = (d); \
            n_items++; \
        } \
    } while (0)

        if (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
            uint32_t conv_dim = 2u * c.gdn_num_k_heads * c.gdn_k_head_dim + c.gdn_num_v_heads * c.gdn_v_head_dim;
            uint32_t val_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
            if (lb->gdn_in_fused && lb->gdn_in_w) {
                CG_PUSH_REPACK(14u, lb->gdn_in_fused_spec, &lb->gdn_in_w, conv_dim + val_dim + 2u * c.gdn_num_v_heads, h);
            } else {
                CG_PUSH_REPACK(4u, lb->slot_specs[4], &lb->gdn_qkv_w, conv_dim, h);
                CG_PUSH_REPACK(5u, lb->slot_specs[5], &lb->gdn_z_w, val_dim, h);
                CG_PUSH_REPACK(6u, lb->slot_specs[6], &lb->gdn_a_w, c.gdn_num_v_heads, h);
                CG_PUSH_REPACK(7u, lb->slot_specs[7], &lb->gdn_b_w, c.gdn_num_v_heads, h);
            }
            CG_PUSH_REPACK(8u, lb->slot_specs[8], &lb->gdn_out_w, h, val_dim);
        } else {
            uint32_t q_dim = c.num_q_heads * lb->head_dim, kv_dim = lb->num_kv_heads * lb->head_dim;
            uint32_t q_out = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            if (lb->kv_source_layer < 0 && lb->qkv_fused && lb->qkv_w) {
                CG_PUSH_REPACK(12u, lb->qkv_fused_spec, &lb->qkv_w, q_out + 2u * kv_dim, h);
            } else {
                CG_PUSH_REPACK(0u, lb->slot_specs[0], &lb->q_w, q_out, h);
                if (lb->kv_source_layer < 0) {
                    CG_PUSH_REPACK(1u, lb->slot_specs[1], &lb->k_w, kv_dim, h);
                    CG_PUSH_REPACK(2u, lb->slot_specs[2], &lb->v_w, kv_dim, h);
                }
            }
            CG_PUSH_REPACK(3u, lb->slot_specs[3], &lb->o_w, h, q_dim);
        }
        if (lb->has_dense_mlp && lb->dense_on_host == 0u && lb->inter_dim > 0u) {
            if (lb->gate_up_fused && lb->gate_up_w) {
                CG_PUSH_REPACK(13u, lb->gate_up_fused_spec, &lb->gate_up_w, 2u * lb->inter_dim, h);
            } else {
                CG_PUSH_REPACK(9u, lb->slot_specs[9], &lb->gate_w, lb->inter_dim, h);
                CG_PUSH_REPACK(10u, lb->slot_specs[10], &lb->up_w, lb->inter_dim, h);
            }
            CG_PUSH_REPACK(11u, lb->slot_specs[11], &lb->down_w, h, lb->inter_dim);
        }
        if (c.ple_dim > 0u && lb->has_ple_weights) {
            CG_PUSH_REPACK(15u, lb->ple_gate_spec, &lb->ple_gate_w, c.ple_dim, h);
            CG_PUSH_REPACK(16u, lb->ple_proj_spec, &lb->ple_proj_w, h, c.ple_dim);
        }

#undef CG_PUSH_REPACK
        for (uint32_t i = 0u; i < n_items; ++i) {
            uint8_t* orig_ptr = *items[i].ptr_slot;
            CgRepackedTensor* rt = &lb->repacked_slots[items[i].slot];
            if (rt->d_qs != NULL) continue;
            int r = cg_repack_tensor_gpu(
                m, m->stream, items[i].spec, items[i].ptr_slot, items[i].od, items[i].id,
                allow_inplace, &budget_rem, &freed_bytes, rt);
            if (r < 0) {
                /* Skip oversized tensor without aborting remaining layers/tensors that still fit. */
                skipped_tensors++;
                continue;
            }
            if (r > 0) {
                if (rt->inplace_freed) {
                    m->repack_inplace_active = 1u;
                } else if (rt->active != CG_REPACK_KIND_NONE) {
                    cg_repack_hash_insert(m, orig_ptr, rt);
                }
                new_repacked_bytes += (uint64_t)rt->total_bytes;
                repacked_tensors++;
            }
        }
    }

    if (m->has_separate_lm_head && m->lm_head_w &&
        m->lm_head_spec.mode == PRISM_METAL_QUANT_GGML && m->lm_head_repacked.d_qs == NULL) {
        uint8_t* orig_lm = m->lm_head_w;
        /* Repack lm_head in-place even when embed_ggml reuses lm_head_w:
         * ck_embed_repacked_{single,batch} reads directly from CgRepackedTensor SOA,
         * eliminating ~400 MB duplicate VRAM residency. */
        int r = cg_repack_tensor_gpu(
            m, m->stream, m->lm_head_spec, &m->lm_head_w, c.vocab_size, h,
            allow_inplace, &budget_rem, &freed_bytes, &m->lm_head_repacked);
        if (r < 0) {
            skipped_tensors++;
        } else if (r > 0) {
            if (m->lm_head_repacked.inplace_freed) {
                m->repack_inplace_active = 1u;
                if (m->embed_ggml_reuses_lm_head != 0u) {
                    m->embed_ggml_w = m->lm_head_w;
                }
            } else {
                cg_repack_hash_insert(m, orig_lm, &m->lm_head_repacked);
            }
            new_repacked_bytes += (uint64_t)m->lm_head_repacked.total_bytes;
            repacked_tensors++;
        }
    }
    if (m->stream) (void)cudaStreamSynchronize(m->stream);

    /* Recompute accurate active layer/byte totals (handles idempotent re-calls cleanly). */
    uint32_t repacked_layers = 0u;
    uint64_t total_bytes = 0ull;
    if (m->layers) {
        for (uint32_t l = 0u; l < c.num_layers; ++l) {
            int any = 0;
            for (uint32_t s = 0u; s < CG_REPACK_MAX_SLOTS; ++s) {
                if (m->layers[l].repacked_slots[s].active != CG_REPACK_KIND_NONE) {
                    total_bytes += (uint64_t)m->layers[l].repacked_slots[s].total_bytes;
                    any = 1;
                }
            }
            if (any) repacked_layers++;
        }
    }
    if (m->lm_head_repacked.active != CG_REPACK_KIND_NONE) {
        total_bytes += (uint64_t)m->lm_head_repacked.total_bytes;
    }

    m->weight_repack_active = (total_bytes > 0ull) ? 1u : 0u;
    m->repacked_layer_count = repacked_layers;
    m->repacked_bytes = total_bytes;
    double net_mb = ((double)new_repacked_bytes - (double)freed_bytes) / (1024.0 * 1024.0);
    fprintf(stderr,
            "[prism_hal_cuda] weight_repack: active=%u inplace=%u layers=%u/%u tensors=%u skipped=%u repacked=%.1f MB freed=%.1f MB net=%.1f MB free_before=%.1f MB budget=%.1f MB ratio=%.2f\n",
            m->weight_repack_active, (uint32_t)m->repack_inplace_active, repacked_layers, c.num_layers, repacked_tensors, skipped_tensors,
            (double)total_bytes / (1024.0 * 1024.0),
            (double)freed_bytes / (1024.0 * 1024.0),
            net_mb,
            (double)free_v / (1024.0 * 1024.0),
            (double)initial_budget / (1024.0 * 1024.0),
            (double)budget_ratio);
}

/* ==================== Repacked Dispatchers (GEMV / Small-B / Tiled TensorCore MMA) ==================== */

static inline int cg_try_launch_repacked_gemv(
    CudaGraphModel* m, uint32_t ggml_kind, const float* x, const uint8_t* w, const float* b,
    float* y, uint32_t out_dim, uint32_t in_dim, uint32_t add_residual, int* io_ggml_q8_ready
) {
    if (!m || !m->weight_repack_active) return 0;
    const CgRepackedTensor* rt = cg_repack_lookup(m, w);
    if (!rt || rt->out_dim != out_dim || rt->in_dim != in_dim) return 0;
    if ((rt->active == CG_REPACK_KIND_Q4_K && ggml_kind != CG_GGML_Q4_K) ||
        (rt->active == CG_REPACK_KIND_Q8_0 && ggml_kind != CG_GGML_Q8_0) ||
        (rt->active == CG_REPACK_KIND_Q6_K && ggml_kind != CG_GGML_Q6_K) ||
        (rt->active == CG_REPACK_KIND_Q5_K && ggml_kind != CG_GGML_Q5_K) ||
        (rt->active == CG_REPACK_KIND_Q4_0 && ggml_kind != CG_GGML_Q4_0)) return 0;
    if (!m->buf_xq || !m->buf_q8_1_ds || in_dim > m->buf_xq_cap) return 0;

    if (!io_ggml_q8_ready || *io_ggml_q8_ready == 0) {
        cg_launch_pdl_ex(m, dim3(((in_dim >> 5) + 3u) / 4u), dim3(128u), ck_quantize_x_q8_1,
                         x, m->buf_xq, m->buf_q8_1_ds, in_dim);
        if (io_ggml_q8_ready) *io_ggml_q8_ready = 1;
    }
    const float* bias_ptr = b ? b : m->dummy_bias;
    uint32_t has_b = b ? 1u : 0u;
    dim3 grid((out_dim + 3u) / 4u);
    if (rt->active == CG_REPACK_KIND_Q4_K) {
        cg_launch_pdl_ex(m, grid, dim3(128u), ck_gemv_q4_k_repacked,
                         m->buf_xq, m->buf_q8_1_ds, rt->d_qs, (const __half2*)rt->d_sm,
                         bias_ptr, y, out_dim, in_dim, has_b, add_residual);
        return 1;
    }
    if (rt->active == CG_REPACK_KIND_Q5_K) {
        cg_launch_pdl_ex(m, grid, dim3(128u), ck_gemv_q5_k_repacked,
                         m->buf_xq, m->buf_q8_1_ds, rt->d_qs, (const __half2*)rt->d_sm,
                         bias_ptr, y, out_dim, in_dim, has_b, add_residual);
        return 1;
    }
    if (rt->active == CG_REPACK_KIND_Q6_K) {
        cg_launch_pdl_ex(m, grid, dim3(128u), ck_gemv_q6_k_repacked,
                         m->buf_xq, m->buf_q8_1_ds, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                         bias_ptr, y, out_dim, in_dim, has_b, add_residual);
        return 1;
    }
    if (rt->active == CG_REPACK_KIND_Q4_0) {
        cg_launch_pdl_ex(m, grid, dim3(128u), ck_gemv_q4_0_repacked,
                         m->buf_xq, m->buf_q8_1_ds, rt->d_qs, (const __half*)rt->d_sm,
                         bias_ptr, y, out_dim, in_dim, rt->sm_stride, has_b, add_residual);
        return 1;
    }
    cg_launch_pdl_ex(m, grid, dim3(128u), ck_gemv_q8_0_repacked,
                     m->buf_xq, m->buf_q8_1_ds, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                     bias_ptr, y, out_dim, in_dim, rt->sm_stride, has_b, add_residual);
    return 1;
}

#define PRISM_LAUNCH_REPACK_BATCH_K(KERNEL, GRID, STREAM, B, ...) \
    do { \
        if ((B) <= 4u) KERNEL<4u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
        else if ((B) <= 8u) KERNEL<8u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
        else KERNEL<16u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
    } while (0)

#define PRISM_LAUNCH_REPACK_MMA_K(KERNEL, GRID, STREAM, B, ...) \
    do { \
        if ((B) <= 8u) KERNEL<1u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
        else if ((B) <= 16u) KERNEL<2u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
        else if ((B) <= 24u) KERNEL<3u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
        else KERNEL<4u><<<(GRID), 128, 0, (STREAM)>>>(__VA_ARGS__); \
    } while (0)

static inline int cg_try_launch_repacked_gemm_batch(
    CudaGraphModel* m, uint32_t ggml_kind, const float* x, const uint8_t* w, const float* b,
    float* y, uint32_t out_dim, uint32_t in_dim, uint32_t add_residual, uint32_t batch_size,
    int* io_ggml_q8_batch_ready
) {
    if (!m || !m->weight_repack_active || batch_size < 2u) return 0;
    const CgRepackedTensor* rt = cg_repack_lookup(m, w);
    if (!rt || rt->out_dim != out_dim || rt->in_dim != in_dim) return 0;
    if ((rt->active == CG_REPACK_KIND_Q4_K && ggml_kind != CG_GGML_Q4_K) ||
        (rt->active == CG_REPACK_KIND_Q8_0 && ggml_kind != CG_GGML_Q8_0) ||
        (rt->active == CG_REPACK_KIND_Q6_K && ggml_kind != CG_GGML_Q6_K) ||
        (rt->active == CG_REPACK_KIND_Q5_K && ggml_kind != CG_GGML_Q5_K) ||
        (rt->active == CG_REPACK_KIND_Q4_0 && ggml_kind != CG_GGML_Q4_0)) return 0;
    if (!m->buf_xq_batch || !m->buf_q8_1_ds_batch || in_dim > m->buf_xq_cap) return 0;

    const float* bias_ptr = b ? b : m->dummy_bias;
    uint32_t has_b = b ? 1u : 0u;
    uint32_t n_blk32 = in_dim >> 5;
    uint32_t q_blocks = (n_blk32 + 3u) / 4u;
    dim3 grid_warp((out_dim + 3u) / 4u);
    dim3 grid_mma((out_dim + 15u) / 16u);
    dim3 grid_mma_32((out_dim + 31u) / 32u);

    for (uint32_t t0 = 0u; t0 < batch_size; t0 += CG_BATCH_DP4A_MAX_B) {
        uint32_t cur_b = batch_size - t0;
        if (cur_b > CG_BATCH_DP4A_MAX_B) cur_b = CG_BATCH_DP4A_MAX_B;
        if (t0 > 0u || !io_ggml_q8_batch_ready || *io_ggml_q8_batch_ready == 0) {
            ck_quantize_x_q8_1_batch<<<dim3(q_blocks, cur_b), 128, 0, m->stream>>>(
                x + (size_t)t0 * in_dim, m->buf_xq_batch, m->buf_q8_1_ds_batch, in_dim, cur_b);
            if (batch_size <= CG_BATCH_DP4A_MAX_B && io_ggml_q8_batch_ready) *io_ggml_q8_batch_ready = 1;
        }
        float* y_tile = y + (size_t)t0 * out_dim;
        if (cur_b == 1u) {
            if (rt->active == CG_REPACK_KIND_Q4_K) {
                ck_gemv_q4_k_repacked<<<grid_warp, 128, 0, m->stream>>>(
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, rt->d_qs, (const __half2*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, has_b, add_residual);
            } else if (rt->active == CG_REPACK_KIND_Q5_K) {
                ck_gemv_q5_k_repacked<<<grid_warp, 128, 0, m->stream>>>(
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, rt->d_qs, (const __half2*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, has_b, add_residual);
            } else if (rt->active == CG_REPACK_KIND_Q6_K) {
                ck_gemv_q6_k_repacked<<<grid_warp, 128, 0, m->stream>>>(
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, has_b, add_residual);
            } else if (rt->active == CG_REPACK_KIND_Q4_0) {
                ck_gemv_q4_0_repacked<<<grid_warp, 128, 0, m->stream>>>(
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, rt->d_qs, (const __half*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, rt->sm_stride, has_b, add_residual);
            } else {
                ck_gemv_q8_0_repacked<<<grid_warp, 128, 0, m->stream>>>(
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, rt->sm_stride, has_b, add_residual);
            }
        } else if (cur_b >= 8u && out_dim >= 64u) {
            /* Single-pass weight read across all B=8..32 tokens via Shared-Memory Tiled INT8 TensorCore MMA */
            if (rt->active == CG_REPACK_KIND_Q4_K) {
                PRISM_LAUNCH_REPACK_MMA_K(
                    ck_gemm_q4_k_repacked_mma, grid_mma, m->stream, cur_b,
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, rt->d_qs, (const __half2*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, has_b, add_residual, cur_b);
            } else if (rt->active == CG_REPACK_KIND_Q5_K) {
                PRISM_LAUNCH_REPACK_MMA_K(
                    ck_gemm_q5_k_repacked_mma, grid_mma, m->stream, cur_b,
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, rt->d_qs, (const __half2*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, has_b, add_residual, cur_b);
            } else if (rt->active == CG_REPACK_KIND_Q6_K) {
                PRISM_LAUNCH_REPACK_MMA_K(
                    ck_gemm_q6_k_repacked_mma, grid_mma_32, m->stream, cur_b,
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, has_b, add_residual, cur_b);
            } else if (rt->active == CG_REPACK_KIND_Q4_0) {
                PRISM_LAUNCH_REPACK_MMA_K(
                    ck_gemm_q4_0_repacked_mma, grid_mma, m->stream, cur_b,
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, rt->d_qs, (const __half*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, rt->sm_stride, has_b, add_residual, cur_b);
            } else {
                PRISM_LAUNCH_REPACK_MMA_K(
                    ck_gemm_q8_0_repacked_mma, grid_mma, m->stream, cur_b,
                    m->buf_xq_batch, m->buf_q8_1_ds_batch, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                    bias_ptr, y_tile, out_dim, in_dim, rt->sm_stride, has_b, add_residual, cur_b);
            }
        } else {
            /* B=2..7 or small out_dim (<64, e.g. gdn_a_w/gdn_b_w): warp-GEMV batch (sub-tiled <=16) */
            for (uint32_t s0 = 0u; s0 < cur_b; s0 += 16u) {
                uint32_t sub_b = ((cur_b - s0) < 16u) ? (cur_b - s0) : 16u;
                const int8_t* xq_sub = m->buf_xq_batch + (size_t)s0 * in_dim;
                const float2* xds_sub = m->buf_q8_1_ds_batch + (size_t)s0 * n_blk32;
                float* y_sub = y_tile + (size_t)s0 * out_dim;
                if (rt->active == CG_REPACK_KIND_Q4_K) {
                    PRISM_LAUNCH_REPACK_BATCH_K(
                        ck_gemm_q4_k_repacked_batch, grid_warp, m->stream, sub_b,
                        xq_sub, xds_sub, rt->d_qs, (const __half2*)rt->d_sm,
                        bias_ptr, y_sub, out_dim, in_dim, has_b, add_residual, sub_b);
                } else if (rt->active == CG_REPACK_KIND_Q5_K) {
                    PRISM_LAUNCH_REPACK_BATCH_K(
                        ck_gemm_q5_k_repacked_batch, grid_warp, m->stream, sub_b,
                        xq_sub, xds_sub, rt->d_qs, (const __half2*)rt->d_sm,
                        bias_ptr, y_sub, out_dim, in_dim, has_b, add_residual, sub_b);
                } else if (rt->active == CG_REPACK_KIND_Q6_K) {
                    PRISM_LAUNCH_REPACK_BATCH_K(
                        ck_gemm_q6_k_repacked_batch, grid_warp, m->stream, sub_b,
                        xq_sub, xds_sub, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                        bias_ptr, y_sub, out_dim, in_dim, has_b, add_residual, sub_b);
                } else if (rt->active == CG_REPACK_KIND_Q4_0) {
                    PRISM_LAUNCH_REPACK_BATCH_K(
                        ck_gemm_q4_0_repacked_batch, grid_warp, m->stream, sub_b,
                        xq_sub, xds_sub, rt->d_qs, (const __half*)rt->d_sm,
                        bias_ptr, y_sub, out_dim, in_dim, rt->sm_stride, has_b, add_residual, sub_b);
                } else {
                    PRISM_LAUNCH_REPACK_BATCH_K(
                        ck_gemm_q8_0_repacked_batch, grid_warp, m->stream, sub_b,
                        xq_sub, xds_sub, (const int8_t*)rt->d_qs, (const __half*)rt->d_sm,
                        bias_ptr, y_sub, out_dim, in_dim, rt->sm_stride, has_b, add_residual, sub_b);
                }
            }
        }
    }
    if (batch_size > CG_BATCH_DP4A_MAX_B && io_ggml_q8_batch_ready) *io_ggml_q8_batch_ready = 0;
    return 1;
}

#undef PRISM_LAUNCH_REPACK_BATCH_K
#undef PRISM_LAUNCH_REPACK_MMA_K

#endif /* PRISM_HAL_CUDA_WEIGHT_REPACK_CUH */
