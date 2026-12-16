#ifndef PRISM_HAL_CUDA_FP8_NVFP4_CUH
#define PRISM_HAL_CUDA_FP8_NVFP4_CUH

#include "cuda_common.cuh"

__device__ __forceinline__ float cg_fp8_u32_dot_f4(uint32_t w4, float4 x) {
    float2 p0 = __half22float2(cg_fp8_pair_to_f16x2((uint16_t)(w4 & 0xFFFFu)));
    float2 p1 = __half22float2(cg_fp8_pair_to_f16x2((uint16_t)(w4 >> 16)));
    float s = p0.x * x.x;
    s = fmaf(p0.y, x.y, s);
    s = fmaf(p1.x, x.z, s);
    s = fmaf(p1.y, x.w, s);
    return s;
}

__device__ __forceinline__ float cg_nvfp4_u32_dot_f4(uint32_t q, float4 xa, float4 xb) {
    float2 p0 = __half22float2(cg_nvfp4_pair_to_f16x2((uint8_t)(q & 0xFFu)));
    float2 p1 = __half22float2(cg_nvfp4_pair_to_f16x2((uint8_t)((q >> 8) & 0xFFu)));
    float2 p2 = __half22float2(cg_nvfp4_pair_to_f16x2((uint8_t)((q >> 16) & 0xFFu)));
    float2 p3 = __half22float2(cg_nvfp4_pair_to_f16x2((uint8_t)(q >> 24)));
    float s = p0.x * xa.x;
    s = fmaf(p0.y, xa.y, s);
    s = fmaf(p1.x, xa.z, s);
    s = fmaf(p1.y, xa.w, s);
    s = fmaf(p2.x, xb.x, s);
    s = fmaf(p2.y, xb.y, s);
    s = fmaf(p3.x, xb.z, s);
    s = fmaf(p3.y, xb.w, s);
    return s;
}

/* ==================== FP8 / NVFP4 Decode GEMV Kernels ==================== */

__global__ __launch_bounds__(128, 6) void ck_gemv_fp8_4w(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t groups_per_row,
    uint32_t scale_is_ue8m0,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    bool valid_row = (row < out_dim);
    uint32_t rr = valid_row ? row : 0u;
    uint32_t safe_gs = (group_size > 0u) ? group_size : in_dim;
    uint32_t safe_gpr = (groups_per_row > 0u) ? groups_per_row : 1u;
    const uint8_t* w_row = W + (size_t)rr * in_dim;
    const __half* s_f16 = scale_is_ue8m0 ? NULL : ((const __half*)S + (size_t)rr * safe_gpr);
    const uint8_t* s_u8 = scale_is_ue8m0 ? ((const uint8_t*)S + (size_t)rr * safe_gpr) : NULL;

    float acc = 0.0f;
    bool can_vec16 = ((in_dim & 15u) == 0u) &&
                     (((uintptr_t)W & 15u) == 0u) &&
                     (((uintptr_t)X & 15u) == 0u) &&
                     (safe_gpr == 1u || (safe_gs >= 16u && (safe_gs & (safe_gs - 1u)) == 0u));

    cg_pdl_wait();

    if (can_vec16) {
        __shared__ float s_X[512];
        float4* sX4 = reinterpret_cast<float4*>(s_X);
        const uint4* W4 = reinterpret_cast<const uint4*>(w_row);
        uint32_t gs_shift = (safe_gpr == 1u) ? 0u : (uint32_t)(__ffs((int)safe_gs) - 1);
        uint32_t k_main = in_dim & ~511u;

        for (uint32_t k = 0u; k < k_main; k += 512u) {
            const float4* gX4 = reinterpret_cast<const float4*>(X + k);
            sX4[threadIdx.x] = __ldg(&gX4[threadIdx.x]);
            __syncthreads();
            if (valid_row) {
                uint32_t c = k + (lane << 4);
                uint32_t g = (safe_gpr == 1u) ? 0u : (c >> gs_shift);
                float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(__ldg(&s_f16[g]));
                uint4 w16 = __ldg(&W4[(k >> 4) + lane]);
                const float4* lx4 = sX4 + (lane << 2);
                float d = cg_fp8_u32_dot_f4(w16.x, lx4[0])
                        + cg_fp8_u32_dot_f4(w16.y, lx4[1])
                        + cg_fp8_u32_dot_f4(w16.z, lx4[2])
                        + cg_fp8_u32_dot_f4(w16.w, lx4[3]);
                acc = fmaf(d, sc, acc);
            }
            __syncthreads();
        }
        if (valid_row && k_main < in_dim) {
            uint32_t c = k_main + (lane << 4);
            if (c < in_dim) {
                uint32_t g = (safe_gpr == 1u) ? 0u : (c >> gs_shift);
                float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(__ldg(&s_f16[g]));
                uint4 w16 = __ldg(&W4[c >> 4]);
                const float4* X4 = reinterpret_cast<const float4*>(X + c);
                float d = cg_fp8_u32_dot_f4(w16.x, __ldg(&X4[0]))
                        + cg_fp8_u32_dot_f4(w16.y, __ldg(&X4[1]))
                        + cg_fp8_u32_dot_f4(w16.z, __ldg(&X4[2]))
                        + cg_fp8_u32_dot_f4(w16.w, __ldg(&X4[3]));
                acc = fmaf(d, sc, acc);
            }
        }
    } else if (valid_row) {
        if (safe_gpr == 1u) {
            float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[0])) : __half2float(__ldg(&s_f16[0]));
            float partial = 0.0f;
            for (uint32_t c = lane; c < in_dim; c += 32u) {
                partial = fmaf(cg_fp8_e4m3_to_f32(__ldg(&w_row[c])), __ldg(&X[c]), partial);
            }
            acc = partial * sc;
        } else {
            for (uint32_t c = lane; c < in_dim; c += 32u) {
                uint32_t g = c / safe_gs;
                float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(__ldg(&s_f16[g]));
                acc = fmaf(cg_fp8_e4m3_to_f32(__ldg(&w_row[c])) * sc, __ldg(&X[c]), acc);
            }
        }
    }

    if (valid_row) {
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 4) void ck_gemv_nvfp4_4w(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t groups_per_row,
    uint32_t scale_is_ue8m0,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    bool valid_row = (row < out_dim);
    uint32_t rr = valid_row ? row : 0u;
    uint32_t safe_gs = (group_size > 0u) ? group_size : in_dim;
    uint32_t safe_gpr = (groups_per_row > 0u) ? groups_per_row : 1u;
    size_t packed_row = (size_t)(in_dim + 1u) >> 1;
    const uint8_t* w_row = W + (size_t)rr * packed_row;
    const __half* s_f16 = scale_is_ue8m0 ? NULL : ((const __half*)S + (size_t)rr * safe_gpr);
    const uint8_t* s_u8 = scale_is_ue8m0 ? ((const uint8_t*)S + (size_t)rr * safe_gpr) : NULL;

    float acc = 0.0f;
    bool can_vec32 = ((in_dim & 31u) == 0u) &&
                     (((uintptr_t)W & 15u) == 0u) &&
                     (((uintptr_t)X & 15u) == 0u) &&
                     (safe_gpr == 1u || safe_gs == 16u ||
                      (safe_gs >= 32u && (safe_gs & (safe_gs - 1u)) == 0u));

    cg_pdl_wait();

    if (can_vec32) {
        __shared__ float s_X[1024];
        float4* sX4 = reinterpret_cast<float4*>(s_X);
        const uint4* W4 = reinterpret_cast<const uint4*>(w_row);
        uint32_t gs_shift = (safe_gpr == 1u || safe_gs == 16u) ? 0u : (uint32_t)(__ffs((int)safe_gs) - 1);
        uint32_t k_main = in_dim & ~1023u;

        for (uint32_t k = 0u; k < k_main; k += 1024u) {
            const float4* gX4 = reinterpret_cast<const float4*>(X + k);
            sX4[threadIdx.x] = __ldg(&gX4[threadIdx.x]);
            sX4[threadIdx.x + 128u] = __ldg(&gX4[threadIdx.x + 128u]);
            __syncthreads();
            if (valid_row) {
                uint4 qv = __ldg(&W4[(k >> 5) + lane]);
                const float4* lx4 = sX4 + (lane << 3);
                float d0 = cg_nvfp4_u32_dot_f4(qv.x, lx4[0], lx4[1])
                         + cg_nvfp4_u32_dot_f4(qv.y, lx4[2], lx4[3]);
                float d1 = cg_nvfp4_u32_dot_f4(qv.z, lx4[4], lx4[5])
                         + cg_nvfp4_u32_dot_f4(qv.w, lx4[6], lx4[7]);
                if (safe_gs == 16u && safe_gpr > 1u) {
                    uint32_t g0 = (k >> 4) + (lane << 1);
                    float sc0 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g0])) : __half2float(__ldg(&s_f16[g0]));
                    float sc1 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g0 + 1u])) : __half2float(__ldg(&s_f16[g0 + 1u]));
                    acc = fmaf(d0, sc0, fmaf(d1, sc1, acc));
                } else {
                    uint32_t c = k + (lane << 5);
                    uint32_t g = (safe_gpr == 1u) ? 0u : (c >> gs_shift);
                    float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(__ldg(&s_f16[g]));
                    acc = fmaf(d0 + d1, sc, acc);
                }
            }
            __syncthreads();
        }
        if (valid_row && k_main < in_dim) {
            uint32_t c = k_main + (lane << 5);
            if (c < in_dim) {
                uint4 qv = __ldg(&W4[c >> 5]);
                const float4* X4 = reinterpret_cast<const float4*>(X + c);
                float d0 = cg_nvfp4_u32_dot_f4(qv.x, __ldg(&X4[0]), __ldg(&X4[1]))
                         + cg_nvfp4_u32_dot_f4(qv.y, __ldg(&X4[2]), __ldg(&X4[3]));
                float d1 = cg_nvfp4_u32_dot_f4(qv.z, __ldg(&X4[4]), __ldg(&X4[5]))
                         + cg_nvfp4_u32_dot_f4(qv.w, __ldg(&X4[6]), __ldg(&X4[7]));
                if (safe_gs == 16u && safe_gpr > 1u) {
                    uint32_t g0 = c >> 4;
                    float sc0 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g0])) : __half2float(__ldg(&s_f16[g0]));
                    float sc1 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g0 + 1u])) : __half2float(__ldg(&s_f16[g0 + 1u]));
                    acc = fmaf(d0, sc0, fmaf(d1, sc1, acc));
                } else {
                    uint32_t g = (safe_gpr == 1u) ? 0u : (c >> gs_shift);
                    float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(__ldg(&s_f16[g]));
                    acc = fmaf(d0 + d1, sc, acc);
                }
            }
        }
    } else if (valid_row) {
        if (safe_gpr == 1u) {
            float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[0])) : __half2float(__ldg(&s_f16[0]));
            float partial = 0.0f;
            for (uint32_t c = lane * 2u; c < in_dim; c += 64u) {
                uint8_t bv = __ldg(&w_row[c >> 1]);
                float2 wf = __half22float2(cg_nvfp4_pair_to_f16x2(bv));
                partial = fmaf(wf.x, __ldg(&X[c]), partial);
                if (c + 1u < in_dim) {
                    partial = fmaf(wf.y, __ldg(&X[c + 1u]), partial);
                }
            }
            acc = partial * sc;
        } else {
            for (uint32_t c = lane * 2u; c < in_dim; c += 64u) {
                uint8_t bv = __ldg(&w_row[c >> 1]);
                float2 wf = __half22float2(cg_nvfp4_pair_to_f16x2(bv));
                uint32_t g0 = c / safe_gs;
                float sc0 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g0])) : __half2float(__ldg(&s_f16[g0]));
                acc = fmaf(wf.x * sc0, __ldg(&X[c]), acc);
                if (c + 1u < in_dim) {
                    uint32_t g1 = (c + 1u) / safe_gs;
                    float sc1 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g1])) : __half2float(__ldg(&s_f16[g1]));
                    acc = fmaf(wf.y * sc1, __ldg(&X[c + 1u]), acc);
                }
            }
        }
    }

    if (valid_row) {
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += __ldg(&B[row]);
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

/* ==================== Chunked FP16 Dequant Kernels (cuBLASLt Prefill) ==================== */

__device__ __forceinline__ __half2 cg_scale_f16x2_dispatch(
    __half2 hw, uint32_t scale_is_ue8m0, float sc_f32, __half2 sc_h2
) {
    if (!scale_is_ue8m0) {
        return cg_hmul2_f32scale(hw, sc_f32, sc_h2);
    }
    float2 f = __half22float2(hw);
    return __floats2half2_rn(f.x * sc_f32, f.y * sc_f32);
}

/* 4 warps/block, 1 warp/row, group-strided coalesced uint4 -> 2x uint4 half2 stores */
__global__ __launch_bounds__(128, 6) void ck_dequant_fp8_to_f16(
    const uint8_t* __restrict__ w,
    const void* __restrict__ scales,
    __half* __restrict__ dst_f16,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t gpr,
    uint32_t scale_is_ue8m0
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;

    uint32_t safe_gs = (gs > 0u) ? gs : in_dim;
    uint32_t safe_gpr = (gpr > 0u) ? gpr : 1u;
    const uint8_t* w_row = w + (size_t)row * in_dim;
    __half* dst_row = dst_f16 + (size_t)row * in_dim;
    const __half* s_f16 = scale_is_ue8m0 ? NULL : ((const __half*)scales + (size_t)row * safe_gpr);
    const uint8_t* s_u8 = scale_is_ue8m0 ? ((const uint8_t*)scales + (size_t)row * safe_gpr) : NULL;
    bool ptr_aligned = ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)dst_row) & 15u) == 0u);

    for (uint32_t g = 0u; g < safe_gpr; ++g) {
        uint32_t c0 = g * safe_gs;
        if (c0 >= in_dim) break;
        uint32_t c1 = c0 + safe_gs;
        if (c1 > in_dim) c1 = in_dim;

        __half sc_h = scale_is_ue8m0 ? __float2half(0.0f) : __ldg(&s_f16[g]);
        float sc_f32 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(sc_h);
        __half2 sc_h2 = __half2half2(sc_h);

        uint32_t c_start = c0;
        if (ptr_aligned && ((c0 & 15u) == 0u)) {
            uint32_t c16_end = c0 + ((c1 - c0) & ~15u);
            for (uint32_t c = c0 + (lane << 4); c < c16_end; c += 512u) {
                uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_row + c));
                __half2 out_h[8];
                out_h[0] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.x & 0xFFFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[1] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.x >> 16)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[2] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.y & 0xFFFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[3] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.y >> 16)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[4] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.z & 0xFFFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[5] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.z >> 16)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[6] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.w & 0xFFFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                out_h[7] = cg_scale_f16x2_dispatch(cg_fp8_pair_to_f16x2((uint16_t)(w16.w >> 16)), scale_is_ue8m0, sc_f32, sc_h2);
                const uint4* src_u4 = reinterpret_cast<const uint4*>(out_h);
                uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row + c);
                dst_u4[0] = src_u4[0];
                dst_u4[1] = src_u4[1];
            }
            c_start = c16_end;
        }
        for (uint32_t c = c_start + lane; c < c1; c += 32u) {
            dst_row[c] = __float2half(cg_fp8_e4m3_to_f32(__ldg(&w_row[c])) * sc_f32);
        }
    }
}

/* 4 warps/block, 1 warp/row, group-strided coalesced uint4 (32 nibbles) -> 4x uint4 half2 stores */
__global__ __launch_bounds__(128, 6) void ck_dequant_nvfp4_to_f16(
    const uint8_t* __restrict__ w_packed,
    const void* __restrict__ scales,
    __half* __restrict__ dst_f16,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t gpr,
    uint32_t scale_is_ue8m0
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;

    uint32_t safe_gs = (gs > 0u) ? gs : in_dim;
    uint32_t safe_gpr = (gpr > 0u) ? gpr : 1u;
    size_t half_in = (size_t)(in_dim + 1u) >> 1;
    const uint8_t* w_row = w_packed + (size_t)row * half_in;
    __half* dst_row = dst_f16 + (size_t)row * in_dim;
    const __half* s_f16 = scale_is_ue8m0 ? NULL : ((const __half*)scales + (size_t)row * safe_gpr);
    const uint8_t* s_u8 = scale_is_ue8m0 ? ((const uint8_t*)scales + (size_t)row * safe_gpr) : NULL;
    bool ptr_aligned = ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)dst_row) & 15u) == 0u);

    for (uint32_t g = 0u; g < safe_gpr; ++g) {
        uint32_t c0 = g * safe_gs;
        if (c0 >= in_dim) break;
        uint32_t c1 = c0 + safe_gs;
        if (c1 > in_dim) c1 = in_dim;

        __half sc_h = scale_is_ue8m0 ? __float2half(0.0f) : __ldg(&s_f16[g]);
        float sc_f32 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(sc_h);
        __half2 sc_h2 = __half2half2(sc_h);

        uint32_t c_start = c0;
        if (ptr_aligned && ((c0 & 31u) == 0u)) {
            uint32_t c32_end = c0 + ((c1 - c0) & ~31u);
            for (uint32_t c = c0 + (lane << 5); c < c32_end; c += 1024u) {
                uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_row + (c >> 1)));
                __half2 out_h[16];
                uint32_t words[4] = { w16.x, w16.y, w16.z, w16.w };
                #pragma unroll
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    uint32_t qw = words[wi];
                    out_h[wi * 4u + 0u] = cg_scale_f16x2_dispatch(cg_nvfp4_pair_to_f16x2((uint8_t)(qw & 0xFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                    out_h[wi * 4u + 1u] = cg_scale_f16x2_dispatch(cg_nvfp4_pair_to_f16x2((uint8_t)((qw >> 8) & 0xFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                    out_h[wi * 4u + 2u] = cg_scale_f16x2_dispatch(cg_nvfp4_pair_to_f16x2((uint8_t)((qw >> 16) & 0xFFu)), scale_is_ue8m0, sc_f32, sc_h2);
                    out_h[wi * 4u + 3u] = cg_scale_f16x2_dispatch(cg_nvfp4_pair_to_f16x2((uint8_t)(qw >> 24)), scale_is_ue8m0, sc_f32, sc_h2);
                }
                const uint4* src_u4 = reinterpret_cast<const uint4*>(out_h);
                uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row + c);
                dst_u4[0] = src_u4[0];
                dst_u4[1] = src_u4[1];
                dst_u4[2] = src_u4[2];
                dst_u4[3] = src_u4[3];
            }
            c_start = c32_end;
        }
        if ((c_start & 1u) == 0u) {
            for (uint32_t c = c_start + (lane << 1); c < c1; c += 64u) {
                uint8_t bv = __ldg(&w_row[c >> 1]);
                __half2 hs = cg_scale_f16x2_dispatch(cg_nvfp4_pair_to_f16x2(bv), scale_is_ue8m0, sc_f32, sc_h2);
                dst_row[c] = __low2half(hs);
                if (c + 1u < c1) {
                    dst_row[c + 1u] = __high2half(hs);
                }
            }
        } else {
            for (uint32_t c = c_start + lane; c < c1; c += 32u) {
                uint8_t bv = __ldg(&w_row[c >> 1]);
                uint8_t nib = (c & 1u) ? (uint8_t)(bv >> 4) : (uint8_t)(bv & 0x0Fu);
                dst_row[c] = __float2half(cg_nvfp4_e2m1_to_f32(nib) * sc_f32);
            }
        }
    }
}

/* ==================== Batched CUDA GEMM Fallbacks (FP8 / NVFP4) ==================== */

__global__ void ck_gemm_fp8_batch(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t gpr,
    uint32_t scale_is_ue8m0,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= out_dim || b0 >= batch_size) return;
    uint32_t nb = ((batch_size - b0) < 8u) ? (batch_size - b0) : 8u;
    uint32_t safe_gs = (gs > 0u) ? gs : in_dim;
    uint32_t safe_gpr = (gpr > 0u) ? gpr : 1u;
    bool gs_pow2 = (safe_gs & (safe_gs - 1u)) == 0u;
    uint32_t gs_shift = gs_pow2 ? (uint32_t)(__ffs((int)safe_gs) - 1) : 0u;
    const uint8_t* w_row = W + (size_t)row * in_dim;
    const __half* s_f16 = scale_is_ue8m0 ? NULL : ((const __half*)S + (size_t)row * safe_gpr);
    const uint8_t* s_u8 = scale_is_ue8m0 ? ((const uint8_t*)S + (size_t)row * safe_gpr) : NULL;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        uint32_t g = (safe_gpr == 1u) ? 0u : (gs_pow2 ? (c >> gs_shift) : (c / safe_gs));
        float sc = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g])) : __half2float(__ldg(&s_f16[g]));
        float wv = cg_fp8_e4m3_to_f32(__ldg(&w_row[c])) * sc;
        for (uint32_t t = 0u; t < nb; ++t) {
            acc[t] = fmaf(wv, __ldg(&X[(size_t)(b0 + t) * in_dim + c]), acc[t]);
        }
    }
    float bias_v = has_bias ? B[row] : 0.0f;
    for (uint32_t t = 0u; t < nb; ++t) {
        float s = cg_warp_sum(acc[t]);
        if (lane == 0u) {
            size_t yidx = (size_t)(b0 + t) * out_dim + row;
            float val = s + bias_v;
            if (add_residual) Y[yidx] += val; else Y[yidx] = val;
        }
    }
}

__global__ void ck_gemm_nvfp4_batch(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t gpr,
    uint32_t scale_is_ue8m0,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= out_dim || b0 >= batch_size) return;
    uint32_t nb = ((batch_size - b0) < 8u) ? (batch_size - b0) : 8u;
    uint32_t safe_gs = (gs > 0u) ? gs : in_dim;
    uint32_t safe_gpr = (gpr > 0u) ? gpr : 1u;
    bool gs_pow2 = (safe_gs & (safe_gs - 1u)) == 0u;
    uint32_t gs_shift = gs_pow2 ? (uint32_t)(__ffs((int)safe_gs) - 1) : 0u;
    size_t packed_row = (size_t)(in_dim + 1u) >> 1;
    const uint8_t* w_row = W + (size_t)row * packed_row;
    const __half* s_f16 = scale_is_ue8m0 ? NULL : ((const __half*)S + (size_t)row * safe_gpr);
    const uint8_t* s_u8 = scale_is_ue8m0 ? ((const uint8_t*)S + (size_t)row * safe_gpr) : NULL;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t c = lane * 2u; c < in_dim; c += 64u) {
        uint8_t bv = __ldg(&w_row[c >> 1]);
        float2 wf = __half22float2(cg_nvfp4_pair_to_f16x2(bv));
        uint32_t g0 = (safe_gpr == 1u) ? 0u : (gs_pow2 ? (c >> gs_shift) : (c / safe_gs));
        float sc0 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g0])) : __half2float(__ldg(&s_f16[g0]));
        float w0 = wf.x * sc0;
        float w1 = 0.0f;
        if (c + 1u < in_dim) {
            uint32_t g1 = (safe_gpr == 1u) ? 0u : (gs_pow2 ? ((c + 1u) >> gs_shift) : ((c + 1u) / safe_gs));
            float sc1 = scale_is_ue8m0 ? cg_ue8m0_to_f32(__ldg(&s_u8[g1])) : __half2float(__ldg(&s_f16[g1]));
            w1 = wf.y * sc1;
        }
        for (uint32_t t = 0u; t < nb; ++t) {
            const float* xt = X + (size_t)(b0 + t) * in_dim;
            acc[t] = fmaf(w0, __ldg(&xt[c]), acc[t]);
            if (c + 1u < in_dim) acc[t] = fmaf(w1, __ldg(&xt[c + 1u]), acc[t]);
        }
    }
    float bias_v = has_bias ? B[row] : 0.0f;
    for (uint32_t t = 0u; t < nb; ++t) {
        float s = cg_warp_sum(acc[t]);
        if (lane == 0u) {
            size_t yidx = (size_t)(b0 + t) * out_dim + row;
            float val = s + bias_v;
            if (add_residual) Y[yidx] += val; else Y[yidx] = val;
        }
    }
}

/* ==================== Standalone Plugin Dispatch Warp Kernels ==================== */

__global__ void k_gemv_fp8_ue8m0_warp(
    size_t out_dim, size_t in_dim, size_t group_size, size_t groups_per_row,
    const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scales_ue8m0, float* __restrict__ y
) {
    size_t row = (size_t)blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const uint8_t* w_row = w_fp8 + row * in_dim;
    const uint8_t* s_row = scales_ue8m0 + row * groups_per_row;
    bool aligned16 = ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)x) & 15u) == 0u);
    float acc = 0.0f;
    for (size_t g = 0u; g < groups_per_row; ++g) {
        size_t start = g * group_size;
        size_t end = start + group_size;
        if (end > in_dim) end = in_dim;
        float partial = 0.0f;
        size_t j_start = start;
        if (aligned16 && ((start & 15u) == 0u)) {
            size_t end16 = start + ((end - start) & ~15ull);
            for (size_t j = start + (size_t)lane * 16u; j < end16; j += 512u) {
                uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_row + j));
                const float4* x4 = reinterpret_cast<const float4*>(x + j);
                partial += cg_fp8_u32_dot_f4(w16.x, __ldg(&x4[0]))
                         + cg_fp8_u32_dot_f4(w16.y, __ldg(&x4[1]))
                         + cg_fp8_u32_dot_f4(w16.z, __ldg(&x4[2]))
                         + cg_fp8_u32_dot_f4(w16.w, __ldg(&x4[3]));
            }
            j_start = end16;
        }
        for (size_t j = j_start + lane; j < end; j += 32u) {
            partial = fmaf(cg_fp8_e4m3_to_f32(__ldg(&w_row[j])), __ldg(&x[j]), partial);
        }
        acc = fmaf(partial, cg_ue8m0_to_f32(__ldg(&s_row[g])), acc);
    }
    acc = cg_warp_sum(acc);
    if (lane == 0u) y[row] = acc;
}

__global__ void k_gemv_nvfp4_ue8m0_warp(
    size_t out_dim, size_t in_dim, size_t group_size, size_t groups_per_row,
    const float* __restrict__ x, const uint8_t* __restrict__ w_nvfp4,
    const uint8_t* __restrict__ scales_ue8m0, float* __restrict__ y
) {
    size_t row = (size_t)blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    size_t packed_row_bytes = (in_dim + 1u) >> 1;
    const uint8_t* w_row = w_nvfp4 + row * packed_row_bytes;
    const uint8_t* s_row = scales_ue8m0 + row * groups_per_row;
    bool aligned16 = ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)x) & 15u) == 0u);
    float acc = 0.0f;
    for (size_t g = 0u; g < groups_per_row; ++g) {
        size_t start = g * group_size;
        size_t end = start + group_size;
        if (end > in_dim) end = in_dim;
        float partial = 0.0f;
        size_t j_start = start;
        if (aligned16 && ((start & 31u) == 0u)) {
            size_t end32 = start + ((end - start) & ~31ull);
            for (size_t j = start + (size_t)lane * 32u; j < end32; j += 1024u) {
                uint4 qv = __ldg(reinterpret_cast<const uint4*>(w_row + (j >> 1)));
                const float4* x4 = reinterpret_cast<const float4*>(x + j);
                partial += cg_nvfp4_u32_dot_f4(qv.x, __ldg(&x4[0]), __ldg(&x4[1]))
                         + cg_nvfp4_u32_dot_f4(qv.y, __ldg(&x4[2]), __ldg(&x4[3]))
                         + cg_nvfp4_u32_dot_f4(qv.z, __ldg(&x4[4]), __ldg(&x4[5]))
                         + cg_nvfp4_u32_dot_f4(qv.w, __ldg(&x4[6]), __ldg(&x4[7]));
            }
            j_start = end32;
        }
        if ((j_start & 1u) == 0u) {
            for (size_t j = j_start + (size_t)lane * 2u; j < end; j += 64u) {
                uint8_t byte_v = __ldg(&w_row[j >> 1]);
                float2 wf = __half22float2(cg_nvfp4_pair_to_f16x2(byte_v));
                partial = fmaf(wf.x, __ldg(&x[j]), partial);
                if (j + 1u < end) {
                    partial = fmaf(wf.y, __ldg(&x[j + 1u]), partial);
                }
            }
        } else {
            for (size_t j = j_start + lane; j < end; j += 32u) {
                uint8_t byte_v = __ldg(&w_row[j >> 1]);
                uint8_t nib = (j & 1u) ? (uint8_t)(byte_v >> 4) : (uint8_t)(byte_v & 0x0Fu);
                partial = fmaf(cg_nvfp4_e2m1_to_f32(nib), __ldg(&x[j]), partial);
            }
        }
        acc = fmaf(partial, cg_ue8m0_to_f32(__ldg(&s_row[g])), acc);
    }
    acc = cg_warp_sum(acc);
    if (lane == 0u) y[row] = acc;
}

#endif /* PRISM_HAL_CUDA_FP8_NVFP4_CUH */
