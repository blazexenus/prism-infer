#ifndef PRISM_HAL_CUDA_GEMV_QUANT_CUH
#define PRISM_HAL_CUDA_GEMV_QUANT_CUH

#include "cuda_ggml_kernels.cuh"
#include "cuda_fp8_nvfp4.cuh"

/* ==================== Core CUDA Graph Kernels ==================== */

__global__ void ck_embed_f16_single(
    const __half* __restrict__ embed_f16,
    float* __restrict__ out,
    uint32_t token_id,
    const uint32_t* __restrict__ step_params,
    uint32_t hidden_size,
    float scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden_size) {
        uint32_t tid_val = step_params ? step_params[0] : token_id;
        out[i] = __half2float(__ldg(&embed_f16[(size_t)tid_val * hidden_size + i])) * scale;
    }
}

__global__ void ck_embed_f16_batch(
    const __half* __restrict__ embed_f16,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ out,
    uint32_t hidden_size,
    uint32_t batch_size,
    float scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i < hidden_size && b < batch_size) {
        uint32_t tid = token_ids[b];
        out[(size_t)b * hidden_size + i] = __half2float(embed_f16[(size_t)tid * hidden_size + i]) * scale;
    }
}

__global__ void ck_rmsnorm_wht(
    const float* __restrict__ x_all,
    const float* __restrict__ w,
    float* __restrict__ out_all,
    uint32_t n,
    float eps,
    uint32_t wht_block
) {
    uint32_t b = blockIdx.x;
    const float* x = x_all + (size_t)b * n;
    float* out = out_all + (size_t)b * n;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_partial[8];

    cg_pdl_wait();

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

    if (wht_block == 128u && (n & 127u) == 0u) {
        uint32_t num_blks = n >> 7;
        uint32_t num_warps = blockDim.x >> 5;
        for (uint32_t blk = warp; blk < num_blks; blk += num_warps) {
            uint32_t off = blk << 7;
            const float4* x4 = reinterpret_cast<const float4*>(x + off);
            const float4* w4 = reinterpret_cast<const float4*>(w + off);
            float4* o4 = reinterpret_cast<float4*>(out + off);
            float4 xv = x4[lane];
            float4 wv = w4[lane];
            float4 v = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                                   xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
            o4[lane] = cg_wht128_reg(v, lane);
        }
    } else if (wht_block > 1u && wht_block <= 256u && (n % wht_block) == 0u) {
        __shared__ float smem[256];
        uint32_t num_blks = n / wht_block;
        for (uint32_t blk = 0u; blk < num_blks; ++blk) {
            uint32_t off = blk * wht_block;
            for (uint32_t i = tid; i < wht_block; i += blockDim.x) {
                smem[i] = x[off + i] * inv_rms * w[off + i];
            }
            __syncthreads();
            cg_wht_smem(smem, wht_block, tid, blockDim.x);
            for (uint32_t i = tid; i < wht_block; i += blockDim.x) {
                out[off + i] = smem[i];
            }
            __syncthreads();
        }
    } else {
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            out[i] = x[i] * inv_rms * w[i];
        }
    }
    cg_pdl_launch_dependents();
}

/* Fused RMSNorm + WHT128 + Q8_1 quantization in registers (single launch, optional out_all) */
__global__ void ck_rmsnorm_wht128_q8(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_opt,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    uint32_t n,
    float eps
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_partial[8];

    cg_pdl_wait();

    float ss = 0.0f;
    const float4* x4_all = reinterpret_cast<const float4*>(x);
    uint32_t n4 = n >> 2;
    for (uint32_t i = tid; i < n4; i += blockDim.x) {
        float4 xv = x4_all[i];
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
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

    uint32_t num_blks = n >> 7;
    uint32_t num_warps = blockDim.x >> 5;
    for (uint32_t blk = warp; blk < num_blks; blk += num_warps) {
        uint32_t off = blk << 7;
        const float4* x4 = reinterpret_cast<const float4*>(x + off);
        const float4* w4 = reinterpret_cast<const float4*>(w + off);
        float4 xv = x4[lane];
        float4 wv = w4[lane];
        float4 v = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                               xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
        float4 r = cg_wht128_reg(v, lane);
        if (out_opt) {
            reinterpret_cast<float4*>(out_opt + off)[lane] = r;
        }
        cg_store_wht128_q8(r, lane, xq, xs, blk);
    }
    cg_pdl_launch_dependents();
}

/* Fused RMSNorm + block-32 Q8_1 quantization (writes FP32 out_opt + planar Xq + float2 Xds in 1 launch) */
__global__ void ck_rmsnorm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_opt,
    int8_t* __restrict__ xq,
    float2* __restrict__ xds,
    uint32_t n,
    float eps
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_partial[8];

    cg_pdl_wait();

    float ss = 0.0f;
    const float4* x4_all = reinterpret_cast<const float4*>(x);
    uint32_t n4 = n >> 2;
    for (uint32_t i = tid; i < n4; i += blockDim.x) {
        float4 xv = x4_all[i];
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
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

    uint32_t num_blks = n >> 5;
    uint32_t num_warps = blockDim.x >> 5;
    for (uint32_t blk = warp; blk < num_blks; blk += num_warps) {
        uint32_t base = blk << 5;
        float xv = x[base + lane] * inv_rms * w[base + lane];
        if (out_opt) {
            out_opt[base + lane] = xv;
        }
        float amax = cg_warp_all_max(fabsf(xv));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(xv * inv)));
        xq[base + lane] = (int8_t)q;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        }
        if (lane == 0u) {
            xds[blk] = make_float2(d, d * (float)qsum);
        }
    }
    cg_pdl_launch_dependents();
}

__global__ void ck_rmsnorm_gather(
    const float* __restrict__ x_all,
    const float* __restrict__ w,
    const uint32_t* __restrict__ src_indices,
    const uint32_t* __restrict__ dst_indices,
    float* __restrict__ out_all,
    uint32_t n,
    float eps
) {
    uint32_t idx = blockIdx.x;
    const float* x = x_all + (size_t)src_indices[idx] * n;
    float* out = out_all + (size_t)dst_indices[idx] * n;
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
        out[i] = x[i] * inv_rms * w[i];
    }
}

__global__ void ck_rmsnorm_add_residual(
    const float* __restrict__ h_all,
    const float* __restrict__ w,
    float* __restrict__ x_all,
    uint32_t n,
    float eps,
    float layer_scalar,
    uint32_t do_norm
) {
    uint32_t b = blockIdx.x;
    const float* h = h_all + (size_t)b * n;
    float* x = x_all + (size_t)b * n;
    uint32_t tid = threadIdx.x;
    cg_pdl_wait();
    if (!do_norm) {
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            x[i] *= layer_scalar;
        }
        cg_pdl_launch_dependents();
        return;
    }
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_partial[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = h[i];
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
        x[i] = (x[i] + h[i] * inv_rms * w[i]) * layer_scalar;
    }
    cg_pdl_launch_dependents();
}

/* Fast even/odd __byte_perm W4 x Q8_1 __dp4a helper: replaces 14-op bit-scatter with 2 masks + 2 __dp4a. */
__device__ __forceinline__ int cg_dot8_w4_dp4a_raw(uint32_t q, int x_even, int x_odd) {
    int q_even = (int)(q & 0x0F0F0F0Fu);
    int q_odd  = (int)((q >> 4) & 0x0F0F0F0Fu);
    return __dp4a(q_even, x_even, __dp4a(q_odd, x_odd, 0));
}

__device__ __forceinline__ int cg_dot8_w4_dp4a(uint32_t q, int x0123, int x4567) {
    int x_even = (int)__byte_perm((uint32_t)x0123, (uint32_t)x4567, 0x6420u);
    int x_odd  = (int)__byte_perm((uint32_t)x0123, (uint32_t)x4567, 0x7531u);
    int raw = cg_dot8_w4_dp4a_raw(q, x_even, x_odd);
    int xsum = __dp4a(0x01010101, x_even, __dp4a(0x01010101, x_odd, 0));
    return raw - (xsum << 3);
}

/* Fast 1-warp-per-64-group batched Q8_1 activation quantizer (grid.x = in_dim/64, grid.y = batch_size) */
__global__ void ck_quantize_q8_64(
    const float* __restrict__ X,
    int8_t* __restrict__ Xq,
    float* __restrict__ Xs,
    uint32_t n
) {
    uint32_t g = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t base = g << 6;
    if (base >= n) return;
    size_t x_off = (size_t)b * n + base;
    size_t s_off = (size_t)b * (n >> 6) + g;
    cg_pdl_wait();
    float v0 = __ldg(&X[x_off + lane * 2u]);
    float v1 = __ldg(&X[x_off + lane * 2u + 1u]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = cg_warp_all_max(amax);
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) Xs[s_off] = sc;
    int q0 = __float2int_rn(v0 * inv);
    int q1 = __float2int_rn(v1 * inv);
    Xq[x_off + lane * 2u] = (int8_t)max(-127, min(127, q0));
    Xq[x_off + lane * 2u + 1u] = (int8_t)max(-127, min(127, q1));
    cg_pdl_launch_dependents();
}

/* Blackwell-tuned W4 x Q8_1 __dp4a GEMV (2 rows/warp = 16 rows/block for large out_dim) */
__global__ __launch_bounds__(256, 4) void ck_gemv_w4_dp4a_2r(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 16u + warp * 2u;
    bool valid0 = (r0 < out_dim);
    uint32_t rr0 = valid0 ? r0 : 0u;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < out_dim);
    size_t packed_row = (size_t)in_dim >> 1;
    const uint4* W0_4 = reinterpret_cast<const uint4*>(W + (size_t)rr0 * packed_row);
    const uint4* W1_4 = reinterpret_cast<const uint4*>(W + (size_t)(has1 ? r1 : rr0) * packed_row);
    const uint32_t* W0_32 = reinterpret_cast<const uint32_t*>(W0_4);
    const uint32_t* W1_32 = reinterpret_cast<const uint32_t*>(W1_4);
    const __half* S0 = S + (size_t)rr0 * groups_per_row;
    const __half* S1 = S + (size_t)(has1 ? r1 : rr0) * groups_per_row;
    const int4* Xq4 = reinterpret_cast<const int4*>(Xq);
    const int2* Xq2 = reinterpret_cast<const int2*>(Xq);

    cg_pdl_wait();

    if (valid0) {
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t k_main = in_dim & ~1023u;
        for (uint32_t k = 0u; k < k_main; k += 1024u) {
            uint32_t gidx = (k >> 6) + (lane >> 1);
            uint32_t xq_idx = (k >> 4) + (lane << 1);
            int4 xa = __ldg(&Xq4[xq_idx]);
            int4 xb = __ldg(&Xq4[xq_idx + 1u]);
            float xs = __ldg(&Xs[gidx]);
            int xe0 = (int)__byte_perm((uint32_t)xa.x, (uint32_t)xa.y, 0x6420u);
            int xo0 = (int)__byte_perm((uint32_t)xa.x, (uint32_t)xa.y, 0x7531u);
            int xe1 = (int)__byte_perm((uint32_t)xa.z, (uint32_t)xa.w, 0x6420u);
            int xo1 = (int)__byte_perm((uint32_t)xa.z, (uint32_t)xa.w, 0x7531u);
            int xe2 = (int)__byte_perm((uint32_t)xb.x, (uint32_t)xb.y, 0x6420u);
            int xo2 = (int)__byte_perm((uint32_t)xb.x, (uint32_t)xb.y, 0x7531u);
            int xe3 = (int)__byte_perm((uint32_t)xb.z, (uint32_t)xb.w, 0x6420u);
            int xo3 = (int)__byte_perm((uint32_t)xb.z, (uint32_t)xb.w, 0x7531u);
            int xsum = __dp4a(0x01010101, xe0, __dp4a(0x01010101, xo0,
                       __dp4a(0x01010101, xe1, __dp4a(0x01010101, xo1,
                       __dp4a(0x01010101, xe2, __dp4a(0x01010101, xo2,
                       __dp4a(0x01010101, xe3, __dp4a(0x01010101, xo3, 0))))))));
            int zp_bias = xsum << 3;
            uint32_t wi = (k >> 5) + lane;
            uint4 q0 = __ldg(&W0_4[wi]);
            int d0 = cg_dot8_w4_dp4a_raw(q0.x, xe0, xo0) + cg_dot8_w4_dp4a_raw(q0.y, xe1, xo1)
                   + cg_dot8_w4_dp4a_raw(q0.z, xe2, xo2) + cg_dot8_w4_dp4a_raw(q0.w, xe3, xo3) - zp_bias;
            acc0 += (float)d0 * __half2float(__ldg(&S0[gidx])) * xs;
            if (has1) {
                uint4 q1 = __ldg(&W1_4[wi]);
                int d1 = cg_dot8_w4_dp4a_raw(q1.x, xe0, xo0) + cg_dot8_w4_dp4a_raw(q1.y, xe1, xo1)
                       + cg_dot8_w4_dp4a_raw(q1.z, xe2, xo2) + cg_dot8_w4_dp4a_raw(q1.w, xe3, xo3) - zp_bias;
                acc1 += (float)d1 * __half2float(__ldg(&S1[gidx])) * xs;
            }
        }
        uint32_t g_sub = lane >> 3;
        uint32_t l_in_g = lane & 7u;
        for (uint32_t k = k_main; k < in_dim; k += 256u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t wi = (k >> 3) + (g_sub << 3) + l_in_g;
            int2 xv = __ldg(&Xq2[wi]);
            float xs = __ldg(&Xs[gidx]);
            acc0 += (float)cg_dot8_w4_dp4a(__ldg(&W0_32[wi]), xv.x, xv.y) * __half2float(__ldg(&S0[gidx])) * xs;
            if (has1) {
                acc1 += (float)cg_dot8_w4_dp4a(__ldg(&W1_32[wi]), xv.x, xv.y) * __half2float(__ldg(&S1[gidx])) * xs;
            }
        }
        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += B[r0];
            if (add_residual) Y[r0] += acc0; else Y[r0] = acc0;
            if (has1) {
                if (has_bias) acc1 += B[r1];
                if (add_residual) Y[r1] += acc1; else Y[r1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

/* Blackwell-tuned W8 x Q8_1 __dp4a GEMV (2 rows/warp = 16 rows/block for large out_dim) */
__global__ __launch_bounds__(256, 4) void ck_gemv_w8_dp4a_2r(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 16u + warp * 2u;
    bool valid0 = (r0 < out_dim);
    uint32_t rr0 = valid0 ? r0 : 0u;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < out_dim);
    const int4* W0_4 = reinterpret_cast<const int4*>(W + (size_t)rr0 * in_dim);
    const int4* W1_4 = reinterpret_cast<const int4*>(W + (size_t)(has1 ? r1 : rr0) * in_dim);
    const int* W0_1 = reinterpret_cast<const int*>(W0_4);
    const int* W1_1 = reinterpret_cast<const int*>(W1_4);
    const __half* S0 = S + (size_t)rr0 * groups_per_row;
    const __half* S1 = S + (size_t)(has1 ? r1 : rr0) * groups_per_row;
    const int4* Xq4 = reinterpret_cast<const int4*>(Xq);
    const int* Xq1 = reinterpret_cast<const int*>(Xq);

    cg_pdl_wait();

    if (valid0) {
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t k_main = in_dim & ~511u;
        for (uint32_t k = 0u; k < k_main; k += 512u) {
            uint32_t gidx = (k >> 6) + (lane >> 2);
            uint32_t idx16 = (k >> 4) + lane;
            int4 xv = __ldg(&Xq4[idx16]);
            float xs = __ldg(&Xs[gidx]);
            int4 w0 = __ldg(&W0_4[idx16]);
            int d0 = __dp4a(w0.x, xv.x, 0); d0 = __dp4a(w0.y, xv.y, d0);
            d0 = __dp4a(w0.z, xv.z, d0); d0 = __dp4a(w0.w, xv.w, d0);
            acc0 += (float)d0 * __half2float(__ldg(&S0[gidx])) * xs;
            if (has1) {
                int4 w1 = __ldg(&W1_4[idx16]);
                int d1 = __dp4a(w1.x, xv.x, 0); d1 = __dp4a(w1.y, xv.y, d1);
                d1 = __dp4a(w1.z, xv.z, d1); d1 = __dp4a(w1.w, xv.w, d1);
                acc1 += (float)d1 * __half2float(__ldg(&S1[gidx])) * xs;
            }
        }
        uint32_t g_sub = lane >> 4;
        for (uint32_t k = k_main; k < in_dim; k += 128u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t idx4 = (k >> 2) + lane;
            int xv = __ldg(&Xq1[idx4]);
            float xs = __ldg(&Xs[gidx]);
            acc0 += (float)__dp4a(__ldg(&W0_1[idx4]), xv, 0) * __half2float(__ldg(&S0[gidx])) * xs;
            if (has1) {
                acc1 += (float)__dp4a(__ldg(&W1_1[idx4]), xv, 0) * __half2float(__ldg(&S1[gidx])) * xs;
            }
        }
        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            if (has_bias) acc0 += B[r0];
            if (add_residual) Y[r0] += acc0; else Y[r0] = acc0;
            if (has1) {
                if (has_bias) acc1 += B[r1];
                if (add_residual) Y[r1] += acc1; else Y[r1] = acc1;
            }
        }
    }
    cg_pdl_launch_dependents();
}

/* Batched W8 x Q8_1 __dp4a Prefill GEMM: 4 warps/block, 2 rows/warp * 8 tokens/warp = 8x8 tile with Shared int4 Xq */
__global__ __launch_bounds__(128, 6) void ck_gemm_w8_dp4a_batch(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;
    uint32_t row1 = row0 + 1u;
    uint32_t b0 = blockIdx.y * 8u;
    bool has0 = (row0 < out_dim && b0 < batch_size);
    bool has1 = (row1 < out_dim && b0 < batch_size);
    uint32_t nb = (b0 < batch_size) ? min(8u, batch_size - b0) : 0u;

    const int4* W0_4 = reinterpret_cast<const int4*>(W + (size_t)(has0 ? row0 : 0u) * in_dim);
    const int4* W1_4 = reinterpret_cast<const int4*>(W + (size_t)(has1 ? row1 : 0u) * in_dim);
    const int* W0_1 = reinterpret_cast<const int*>(W0_4);
    const int* W1_1 = reinterpret_cast<const int*>(W1_4);
    const __half* S0 = S + (size_t)(has0 ? row0 : 0u) * groups_per_row;
    const __half* S1 = S + (size_t)(has1 ? row1 : 0u) * groups_per_row;

    __shared__ int4 s_Xq4[8][32];
    __shared__ float s_Xs[8][8];
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    uint32_t k_main = in_dim & ~511u;
    for (uint32_t k = 0u; k < k_main; k += 512u) {
        uint32_t idx16 = (k >> 4) + lane;
        #pragma unroll
        for (uint32_t t = warp; t < 8u; t += 4u) {
            if (t < nb) {
                const int4* gXq4 = reinterpret_cast<const int4*>(Xq + (size_t)(b0 + t) * in_dim);
                s_Xq4[t][lane] = __ldg(&gXq4[idx16]);
                if (lane < 8u) s_Xs[t][lane] = __ldg(&Xs[(size_t)(b0 + t) * groups_per_row + (k >> 6) + lane]);
            }
        }
        __syncthreads();
        if (has0) {
            uint32_t g_local = lane >> 2;
            uint32_t gidx = (k >> 6) + g_local;
            float sv0 = __half2float(__ldg(&S0[gidx]));
            int4 w0 = __ldg(&W0_4[idx16]);
            float sv1 = 0.0f;
            int4 w1 = make_int4(0, 0, 0, 0);
            if (has1) {
                sv1 = __half2float(__ldg(&S1[gidx]));
                w1 = __ldg(&W1_4[idx16]);
            }
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t < nb) {
                    int4 xv = s_Xq4[t][lane];
                    float xs = s_Xs[t][g_local];
                    int d0 = __dp4a(w0.x, xv.x, 0); d0 = __dp4a(w0.y, xv.y, d0);
                    d0 = __dp4a(w0.z, xv.z, d0); d0 = __dp4a(w0.w, xv.w, d0);
                    acc0[t] += (float)d0 * sv0 * xs;
                    if (has1) {
                        int d1 = __dp4a(w1.x, xv.x, 0); d1 = __dp4a(w1.y, xv.y, d1);
                        d1 = __dp4a(w1.z, xv.z, d1); d1 = __dp4a(w1.w, xv.w, d1);
                        acc1[t] += (float)d1 * sv1 * xs;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (has0 && k_main < in_dim) {
        uint32_t g_sub = lane >> 4;
        for (uint32_t k = k_main; k < in_dim; k += 128u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t idx4 = (k >> 2) + lane;
            float sv0 = __half2float(__ldg(&S0[gidx]));
            int w0 = __ldg(&W0_1[idx4]);
            float sv1 = has1 ? __half2float(__ldg(&S1[gidx])) : 0.0f;
            int w1 = has1 ? __ldg(&W1_1[idx4]) : 0;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t < nb) {
                    const int* gXq1 = reinterpret_cast<const int*>(Xq + (size_t)(b0 + t) * in_dim);
                    int xv = __ldg(&gXq1[idx4]);
                    float xs = __ldg(&Xs[(size_t)(b0 + t) * groups_per_row + gidx]);
                    acc0[t] += (float)__dp4a(w0, xv, 0) * sv0 * xs;
                    if (has1) acc1[t] += (float)__dp4a(w1, xv, 0) * sv1 * xs;
                }
            }
        }
    }
    if (has0) {
        float b_v0 = has_bias ? B[row0] : 0.0f;
        float b_v1 = (has_bias && has1) ? B[row1] : 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t < nb) {
                float s0 = cg_warp_sum(acc0[t]);
                float s1 = has1 ? cg_warp_sum(acc1[t]) : 0.0f;
                if (lane == 0u) {
                    size_t y0 = (size_t)(b0 + t) * out_dim + row0;
                    if (add_residual) Y[y0] += s0 + b_v0; else Y[y0] = s0 + b_v0;
                    if (has1) {
                        size_t y1 = y0 + 1u;
                        if (add_residual) Y[y1] += s1 + b_v1; else Y[y1] = s1 + b_v1;
                    }
                }
            }
        }
    }
}

/* Single-pass Batched W8 x Q8_1 __dp4a GEMM for 9 <= B <= 16: 4 warps/block, 1 row/warp, reads W ONCE */
__global__ __launch_bounds__(128, 6) void ck_gemm_w8_dp4a_batch16(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    bool has_row = (row < out_dim);
    uint32_t nb = (batch_size < 16u) ? batch_size : 16u;

    const int4* W_4 = reinterpret_cast<const int4*>(W + (size_t)(has_row ? row : 0u) * in_dim);
    const int* W_1 = reinterpret_cast<const int*>(W_4);
    const __half* S_row = S + (size_t)(has_row ? row : 0u) * groups_per_row;

    __shared__ int4 s_Xq4[16][32];
    __shared__ float s_Xs[16][8];
    float acc[16];
    #pragma unroll
    for (uint32_t t = 0u; t < 16u; ++t) acc[t] = 0.0f;

    uint32_t k_main = in_dim & ~511u;
    for (uint32_t k = 0u; k < k_main; k += 512u) {
        uint32_t idx16 = (k >> 4) + lane;
        #pragma unroll
        for (uint32_t t = warp; t < 16u; t += 4u) {
            if (t < nb) {
                const int4* gXq4 = reinterpret_cast<const int4*>(Xq + (size_t)t * in_dim);
                s_Xq4[t][lane] = __ldg(&gXq4[idx16]);
                if (lane < 8u) s_Xs[t][lane] = __ldg(&Xs[(size_t)t * groups_per_row + (k >> 6) + lane]);
            }
        }
        __syncthreads();
        if (has_row) {
            uint32_t g_local = lane >> 2;
            uint32_t gidx = (k >> 6) + g_local;
            float sv = __half2float(__ldg(&S_row[gidx]));
            int4 w0 = __ldg(&W_4[idx16]);
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                if (t < nb) {
                    int4 xv = s_Xq4[t][lane];
                    float xs = s_Xs[t][g_local];
                    int d0 = __dp4a(w0.x, xv.x, 0);
                    d0 = __dp4a(w0.y, xv.y, d0);
                    d0 = __dp4a(w0.z, xv.z, d0);
                    d0 = __dp4a(w0.w, xv.w, d0);
                    acc[t] += (float)d0 * sv * xs;
                }
            }
        }
        __syncthreads();
    }
    if (has_row && k_main < in_dim) {
        uint32_t g_sub = lane >> 4;
        for (uint32_t k = k_main; k < in_dim; k += 128u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t idx4 = (k >> 2) + lane;
            float sv = __half2float(__ldg(&S_row[gidx]));
            int w0 = __ldg(&W_1[idx4]);
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                if (t < nb) {
                    const int* gXq1 = reinterpret_cast<const int*>(Xq + (size_t)t * in_dim);
                    int xv = __ldg(&gXq1[idx4]);
                    float xs = __ldg(&Xs[(size_t)t * groups_per_row + gidx]);
                    acc[t] += (float)__dp4a(w0, xv, 0) * sv * xs;
                }
            }
        }
    }
    if (has_row) {
        float b_v = has_bias ? B[row] : 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < 16u; ++t) {
            if (t < nb) {
                float s0 = cg_warp_sum(acc[t]);
                if (lane == 0u) {
                    size_t y0 = (size_t)t * out_dim + row;
                    if (add_residual) Y[y0] += s0 + b_v; else Y[y0] = s0 + b_v;
                }
            }
        }
    }
}

/* Blackwell-tuned W4 x Q8_1 __dp4a GEMV: 8 warps/block, 1 row/warp = 8 rows/block */
__global__ __launch_bounds__(256, 4) void ck_gemv_w4_dp4a(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp;
    bool valid_row = (row < out_dim);
    uint32_t rr = valid_row ? row : 0u;
    size_t packed_row = (size_t)in_dim >> 1;
    const uint4* W4 = reinterpret_cast<const uint4*>(W + (size_t)rr * packed_row);
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W + (size_t)rr * packed_row);
    const __half* Sp = S + (size_t)rr * groups_per_row;
    const int4* Xq4 = reinterpret_cast<const int4*>(Xq);
    const int2* Xq2 = reinterpret_cast<const int2*>(Xq);

    cg_pdl_wait();

    if (valid_row) {
        float acc = 0.0f;
        uint32_t k_main = in_dim & ~1023u;
        for (uint32_t k = 0u; k < k_main; k += 1024u) {
            uint32_t gidx = (k >> 6) + (lane >> 1);
            uint32_t xq_idx = (k >> 4) + (lane << 1);
            int4 xa = __ldg(&Xq4[xq_idx]);
            int4 xb = __ldg(&Xq4[xq_idx + 1u]);
            uint4 qv = __ldg(&W4[(k >> 5) + lane]);
            int idot = cg_dot8_w4_dp4a(qv.x, xa.x, xa.y) + cg_dot8_w4_dp4a(qv.y, xa.z, xa.w)
                     + cg_dot8_w4_dp4a(qv.z, xb.x, xb.y) + cg_dot8_w4_dp4a(qv.w, xb.z, xb.w);
            acc += (float)idot * __half2float(__ldg(&Sp[gidx])) * __ldg(&Xs[gidx]);
        }
        uint32_t g_sub = lane >> 3;
        uint32_t l_in_g = lane & 7u;
        for (uint32_t k = k_main; k < in_dim; k += 256u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t w_idx = (k >> 3) + (g_sub << 3) + l_in_g;
            int2 xv = __ldg(&Xq2[w_idx]);
            uint32_t q = __ldg(&W32[w_idx]);
            int idot = cg_dot8_w4_dp4a(q, xv.x, xv.y);
            acc += (float)idot * __half2float(__ldg(&Sp[gidx])) * __ldg(&Xs[gidx]);
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += B[row];
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

/* Blackwell-tuned W8 x Q8_1 __dp4a GEMV: 8 warps/block, 1 row/warp = 8 rows/block */
__global__ __launch_bounds__(256, 4) void ck_gemv_w8_dp4a(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp;
    bool valid_row = (row < out_dim);
    uint32_t rr = valid_row ? row : 0u;
    const int4* W4 = reinterpret_cast<const int4*>(W + (size_t)rr * in_dim);
    const int* W1 = reinterpret_cast<const int*>(W + (size_t)rr * in_dim);
    const __half* Sp = S + (size_t)rr * groups_per_row;
    const int4* Xq4 = reinterpret_cast<const int4*>(Xq);
    const int* Xq1 = reinterpret_cast<const int*>(Xq);

    cg_pdl_wait();

    if (valid_row) {
        float acc = 0.0f;
        uint32_t k_main = in_dim & ~511u;
        for (uint32_t k = 0u; k < k_main; k += 512u) {
            uint32_t gidx = (k >> 6) + (lane >> 2);
            uint32_t idx16 = (k >> 4) + lane;
            int4 xv = __ldg(&Xq4[idx16]);
            int4 wv = __ldg(&W4[idx16]);
            int idot = __dp4a(wv.x, xv.x, 0);
            idot = __dp4a(wv.y, xv.y, idot);
            idot = __dp4a(wv.z, xv.z, idot);
            idot = __dp4a(wv.w, xv.w, idot);
            acc += (float)idot * __half2float(__ldg(&Sp[gidx])) * __ldg(&Xs[gidx]);
        }
        uint32_t g_sub = lane >> 4;
        for (uint32_t k = k_main; k < in_dim; k += 128u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t idx4 = (k >> 2) + lane;
            int idot = __dp4a(__ldg(&W1[idx4]), __ldg(&Xq1[idx4]), 0);
            acc += (float)idot * __half2float(__ldg(&Sp[gidx])) * __ldg(&Xs[gidx]);
        }
        acc = cg_warp_sum(acc);
        if (lane == 0u) {
            if (has_bias) acc += B[row];
            if (add_residual) Y[row] += acc; else Y[row] = acc;
        }
    }
    cg_pdl_launch_dependents();
}

__device__ __forceinline__ float cg_dot8_w4(uint32_t q, float4 xa, float4 xb) {
    return ((float)(int)((q) & 0xFu) - 8.0f) * xa.x
         + ((float)(int)((q >> 4) & 0xFu) - 8.0f) * xa.y
         + ((float)(int)((q >> 8) & 0xFu) - 8.0f) * xa.z
         + ((float)(int)((q >> 12) & 0xFu) - 8.0f) * xa.w
         + ((float)(int)((q >> 16) & 0xFu) - 8.0f) * xb.x
         + ((float)(int)((q >> 20) & 0xFu) - 8.0f) * xb.y
         + ((float)(int)((q >> 24) & 0xFu) - 8.0f) * xb.z
         + ((float)(int)((q >> 28) & 0xFu) - 8.0f) * xb.w;
}

__device__ __forceinline__ float cg_dot4_w8(uint32_t q, float4 x) {
    int8_t b0 = (int8_t)(q & 0xFFu);
    int8_t b1 = (int8_t)((q >> 8) & 0xFFu);
    int8_t b2 = (int8_t)((q >> 16) & 0xFFu);
    int8_t b3 = (int8_t)((q >> 24) & 0xFFu);
    return (float)b0 * x.x + (float)b1 * x.y + (float)b2 * x.z + (float)b3 * x.w;
}

/* High-bandwidth W4A32 Decode GEMV: 4 warps/block, 4 rows/warp = 16 rows/block, 128-bit uint4 + Shared-X */
__global__ void ck_gemv_w4_4w(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 16u + warp * 4u;
    uint32_t nr = (r0 < out_dim) ? min(4u, out_dim - r0) : 0u;
    size_t packed_row = ((size_t)in_dim + 1u) >> 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    cg_pdl_wait();

    if (group_size == 64u && (in_dim & 255u) == 0u) {
        __shared__ float s_X[1024];
        float4* sX4 = reinterpret_cast<float4*>(s_X);
        const uint4* Wp4[4];
        const uint32_t* Wp[4];
        const __half* Sp[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t rr = (r < nr) ? (r0 + r) : 0u;
            Wp4[r] = reinterpret_cast<const uint4*>(W + (size_t)rr * packed_row);
            Wp[r] = reinterpret_cast<const uint32_t*>(W + (size_t)rr * packed_row);
            Sp[r] = S + (size_t)rr * groups_per_row;
        }
        uint32_t k_main = in_dim & ~1023u;
        for (uint32_t k = 0u; k < k_main; k += 1024u) {
            const float4* gX4 = reinterpret_cast<const float4*>(X + k);
            sX4[threadIdx.x] = __ldg(&gX4[threadIdx.x]);
            sX4[threadIdx.x + 128u] = __ldg(&gX4[threadIdx.x + 128u]);
            __syncthreads();
            if (nr > 0u) {
                const float4* lx4 = sX4 + (lane << 3);
                float4 x0 = lx4[0], x1 = lx4[1], x2 = lx4[2], x3 = lx4[3];
                float4 x4 = lx4[4], x5 = lx4[5], x6 = lx4[6], x7 = lx4[7];
                uint32_t gidx = (k >> 6) + (lane >> 1);
                uint32_t w4_idx = (k >> 5) + lane;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < nr) {
                        uint4 qv = __ldg(&Wp4[r][w4_idx]);
                        float sv = __half2float(__ldg(&Sp[r][gidx]));
                        float d = cg_dot8_w4(qv.x, x0, x1) + cg_dot8_w4(qv.y, x2, x3)
                                + cg_dot8_w4(qv.z, x4, x5) + cg_dot8_w4(qv.w, x6, x7);
                        acc[r] += d * sv;
                    }
                }
            }
            __syncthreads();
        }
        if (nr > 0u && k_main < in_dim) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            uint32_t g_sub = lane >> 3;
            uint32_t l_in_g = lane & 7u;
            for (uint32_t k = k_main; k < in_dim; k += 256u) {
                uint32_t gidx = (k >> 6) + g_sub;
                uint32_t x4_idx = (k >> 2) + (lane << 1);
                float4 xa = __ldg(&X4[x4_idx]);
                float4 xb = __ldg(&X4[x4_idx + 1u]);
                uint32_t w_idx = (k >> 3) + (g_sub << 3) + l_in_g;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < nr) {
                        uint32_t q = __ldg(&Wp[r][w_idx]);
                        float sv = __half2float(__ldg(&Sp[r][gidx]));
                        acc[r] += cg_dot8_w4(q, xa, xb) * sv;
                    }
                }
            }
        }
    } else if (nr > 0u) {
        for (uint32_t k = lane * 2u; k < in_dim; k += 64u) {
            uint32_t g0 = k / group_size;
            uint32_t g1 = (k + 1u < in_dim) ? ((k + 1u) / group_size) : g0;
            float x0 = X[k];
            float x1 = (k + 1u < in_dim) ? X[k + 1u] : 0.0f;
            for (uint32_t r = 0u; r < nr; ++r) {
                const uint8_t* Wr = W + (size_t)(r0 + r) * packed_row;
                const __half* Sr = S + (size_t)(r0 + r) * groups_per_row;
                uint8_t bv = Wr[k >> 1];
                acc[r] += ((float)(int)(bv & 0xFu) - 8.0f) * __half2float(Sr[g0]) * x0;
                if (k + 1u < in_dim) acc[r] += ((float)(int)(bv >> 4) - 8.0f) * __half2float(Sr[g1]) * x1;
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (r < nr) {
            float s = cg_warp_sum(acc[r]);
            if (lane == 0u) {
                uint32_t row = r0 + r;
                if (has_bias) s += B[row];
                if (add_residual) Y[row] += s; else Y[row] = s;
            }
        }
    }
    cg_pdl_launch_dependents();
}

/* High-bandwidth W8A32 Decode GEMV: 4 warps/block, 4 rows/warp = 16 rows/block, 128-bit uint4 + Shared-X */
__global__ void ck_gemv_w8_4w(
    const float* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 16u + warp * 4u;
    uint32_t nr = (r0 < out_dim) ? min(4u, out_dim - r0) : 0u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    cg_pdl_wait();

    if (group_size == 64u && (in_dim & 127u) == 0u) {
        __shared__ float s_X[512];
        float4* sX4 = reinterpret_cast<float4*>(s_X);
        const uint4* Wp4[4];
        const char4* Wp[4];
        const __half* Sp[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t rr = (r < nr) ? (r0 + r) : 0u;
            Wp4[r] = reinterpret_cast<const uint4*>(W + (size_t)rr * in_dim);
            Wp[r] = reinterpret_cast<const char4*>(W + (size_t)rr * in_dim);
            Sp[r] = S + (size_t)rr * groups_per_row;
        }
        uint32_t k_main = in_dim & ~511u;
        for (uint32_t k = 0u; k < k_main; k += 512u) {
            const float4* gX4 = reinterpret_cast<const float4*>(X + k);
            sX4[threadIdx.x] = __ldg(&gX4[threadIdx.x]);
            __syncthreads();
            if (nr > 0u) {
                const float4* lx4 = sX4 + (lane << 2);
                float4 x0 = lx4[0], x1 = lx4[1], x2 = lx4[2], x3 = lx4[3];
                uint32_t gidx = (k >> 6) + (lane >> 2);
                uint32_t w4_idx = (k >> 4) + lane;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < nr) {
                        uint4 qv = __ldg(&Wp4[r][w4_idx]);
                        float sv = __half2float(__ldg(&Sp[r][gidx]));
                        float d = cg_dot4_w8(qv.x, x0) + cg_dot4_w8(qv.y, x1)
                                + cg_dot4_w8(qv.z, x2) + cg_dot4_w8(qv.w, x3);
                        acc[r] += d * sv;
                    }
                }
            }
            __syncthreads();
        }
        if (nr > 0u && k_main < in_dim) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            uint32_t g_sub = lane >> 4;
            for (uint32_t k = k_main; k < in_dim; k += 128u) {
                uint32_t gidx = (k >> 6) + g_sub;
                uint32_t idx4 = (k >> 2) + lane;
                float4 xv = __ldg(&X4[idx4]);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < nr) {
                        char4 q = __ldg(&Wp[r][idx4]);
                        float sv = __half2float(__ldg(&Sp[r][gidx]));
                        acc[r] += ((float)q.x * xv.x + (float)q.y * xv.y + (float)q.z * xv.z + (float)q.w * xv.w) * sv;
                    }
                }
            }
        }
    } else if (nr > 0u) {
        for (uint32_t k = lane; k < in_dim; k += 32u) {
            uint32_t g = k / group_size;
            float xv = X[k];
            for (uint32_t r = 0u; r < nr; ++r) {
                acc[r] += (float)W[(size_t)(r0 + r) * in_dim + k] * __half2float(S[(size_t)(r0 + r) * groups_per_row + g]) * xv;
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (r < nr) {
            float s = cg_warp_sum(acc[r]);
            if (lane == 0u) {
                uint32_t row = r0 + r;
                if (has_bias) s += B[row];
                if (add_residual) Y[row] += s; else Y[row] = s;
            }
        }
    }
    cg_pdl_launch_dependents();
}

/* F16 Tied lm_head & Router GEMV: 4 warps/block, 2 rows/warp = 8 rows/block, 128-bit uint4 coalesced */
__global__ void ck_gemv_f16_4w(
    const float* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;
    if (row0 >= out_dim) return;
    uint32_t row1 = row0 + 1u;
    bool has1 = (row1 < out_dim);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const __half* W0 = W + (size_t)row0 * in_dim;
    const __half* W1 = has1 ? (W + (size_t)row1 * in_dim) : W0;

    if ((in_dim & 7u) == 0u) {
        const float4* X4 = reinterpret_cast<const float4*>(X);
        const uint4* W0_8 = reinterpret_cast<const uint4*>(W0);
        const uint4* W1_8 = reinterpret_cast<const uint4*>(W1);
        uint32_t in8 = in_dim >> 3;
        for (uint32_t i = lane; i < in8; i += 32u) {
            float4 xa = __ldg(&X4[i * 2u]);
            float4 xb = __ldg(&X4[i * 2u + 1u]);
            uint4 q0 = __ldg(&W0_8[i]);
            const __half2* h0 = reinterpret_cast<const __half2*>(&q0);
            float2 a0 = __half22float2(h0[0]), b0 = __half22float2(h0[1]);
            float2 c0 = __half22float2(h0[2]), d0 = __half22float2(h0[3]);
            acc0 += a0.x * xa.x + a0.y * xa.y + b0.x * xa.z + b0.y * xa.w
                  + c0.x * xb.x + c0.y * xb.y + d0.x * xb.z + d0.y * xb.w;
            if (has1) {
                uint4 q1 = __ldg(&W1_8[i]);
                const __half2* h1 = reinterpret_cast<const __half2*>(&q1);
                float2 a1 = __half22float2(h1[0]), b1 = __half22float2(h1[1]);
                float2 c1 = __half22float2(h1[2]), d1 = __half22float2(h1[3]);
                acc1 += a1.x * xa.x + a1.y * xa.y + b1.x * xa.z + b1.y * xa.w
                      + c1.x * xb.x + c1.y * xb.y + d1.x * xb.z + d1.y * xb.w;
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float xv = __ldg(&X[i]);
            acc0 += __half2float(__ldg(&W0[i])) * xv;
            if (has1) acc1 += __half2float(__ldg(&W1[i])) * xv;
        }
    }

    acc0 = cg_warp_sum(acc0);
    if (has1) acc1 = cg_warp_sum(acc1);
    if (lane == 0u) {
        Y[row0] = acc0;
        if (has1) Y[row1] = acc1;
    }
}

/* Batched W4 Prefill GEMM: 4 warps/block, 1 row/warp * 8 tokens/warp = 8x weight reuse */
__global__ void ck_gemm_w4_batch(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= out_dim || b0 >= batch_size) return;
    uint32_t nb = min(8u, batch_size - b0);
    size_t packed_row = ((size_t)in_dim + 1u) >> 1;
    const uint8_t* Wrow = W + (size_t)row * packed_row;
    const __half* Srow = S + (size_t)row * groups_per_row;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (group_size == 64u && (in_dim & 255u) == 0u) {
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(Wrow);
        uint32_t g_sub = lane >> 3;
        uint32_t l_in_g = lane & 7u;
        for (uint32_t k = 0u; k < in_dim; k += 256u) {
            uint32_t gidx = (k >> 6) + g_sub;
            float sv = __half2float(__ldg(&Srow[gidx]));
            uint32_t q = __ldg(&W32[(k >> 3) + (g_sub << 3) + l_in_g]);
            float w0 = ((float)(int)((q) & 0xFu) - 8.0f) * sv;
            float w1 = ((float)(int)((q >> 4) & 0xFu) - 8.0f) * sv;
            float w2 = ((float)(int)((q >> 8) & 0xFu) - 8.0f) * sv;
            float w3 = ((float)(int)((q >> 12) & 0xFu) - 8.0f) * sv;
            float w4 = ((float)(int)((q >> 16) & 0xFu) - 8.0f) * sv;
            float w5 = ((float)(int)((q >> 20) & 0xFu) - 8.0f) * sv;
            float w6 = ((float)(int)((q >> 24) & 0xFu) - 8.0f) * sv;
            float w7 = ((float)(int)((q >> 28) & 0xFu) - 8.0f) * sv;
            uint32_t x4_off = (k >> 2) + (lane << 1);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t < nb) {
                    const float4* X4 = reinterpret_cast<const float4*>(X + (size_t)(b0 + t) * in_dim);
                    float4 xa = __ldg(&X4[x4_off]);
                    float4 xb = __ldg(&X4[x4_off + 1u]);
                    acc[t] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w
                            + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
                }
            }
        }
    } else {
        for (uint32_t k = lane * 2u; k < in_dim; k += 64u) {
            uint8_t byte_v = Wrow[k >> 1];
            float w0 = ((float)(int)(byte_v & 0xFu) - 8.0f) * __half2float(Srow[k / group_size]);
            float w1 = (k + 1u < in_dim)
                ? (((float)(int)(byte_v >> 4) - 8.0f) * __half2float(Srow[(k + 1u) / group_size]))
                : 0.0f;
            for (uint32_t t = 0u; t < nb; ++t) {
                const float* Xt = X + (size_t)(b0 + t) * in_dim;
                acc[t] += w0 * Xt[k];
                if (k + 1u < in_dim) acc[t] += w1 * Xt[k + 1u];
            }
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

/* Batched W8 Prefill GEMM: 4 warps/block, 2 rows/warp * 8 tokens/warp = 8x8 tile with Shared-X */
__global__ void ck_gemm_w8_batch(
    const float* __restrict__ X,
    const int8_t* __restrict__ W,
    const __half* __restrict__ S,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t groups_per_row,
    uint32_t has_bias,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;
    uint32_t row1 = row0 + 1u;
    uint32_t b0 = blockIdx.y * 8u;
    bool has0 = (row0 < out_dim && b0 < batch_size);
    bool has1 = (row1 < out_dim && b0 < batch_size);
    uint32_t nb = (b0 < batch_size) ? min(8u, batch_size - b0) : 0u;
    const int8_t* W0 = W + (size_t)(has0 ? row0 : 0u) * in_dim;
    const int8_t* W1 = W + (size_t)(has1 ? row1 : 0u) * in_dim;
    const __half* S0 = S + (size_t)(has0 ? row0 : 0u) * groups_per_row;
    const __half* S1 = S + (size_t)(has1 ? row1 : 0u) * groups_per_row;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    if (group_size == 64u && (in_dim & 127u) == 0u) {
        __shared__ float4 s_X4[8][32];
        const char4* W0_4 = reinterpret_cast<const char4*>(W0);
        const char4* W1_4 = reinterpret_cast<const char4*>(W1);
        uint32_t g_sub = lane >> 4;
        for (uint32_t k = 0u; k < in_dim; k += 128u) {
            uint32_t idx4 = (k >> 2) + lane;
            #pragma unroll
            for (uint32_t t = warp; t < 8u; t += 4u) {
                if (t < nb) {
                    const float4* gX4 = reinterpret_cast<const float4*>(X + (size_t)(b0 + t) * in_dim);
                    s_X4[t][lane] = __ldg(&gX4[idx4]);
                }
            }
            __syncthreads();
            if (has0) {
                uint32_t gidx = (k >> 6) + g_sub;
                float sv0 = __half2float(__ldg(&S0[gidx]));
                char4 q0 = __ldg(&W0_4[idx4]);
                float w00 = (float)q0.x * sv0, w01 = (float)q0.y * sv0, w02 = (float)q0.z * sv0, w03 = (float)q0.w * sv0;
                float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f;
                if (has1) {
                    float sv1 = __half2float(__ldg(&S1[gidx]));
                    char4 q1 = __ldg(&W1_4[idx4]);
                    w10 = (float)q1.x * sv1; w11 = (float)q1.y * sv1; w12 = (float)q1.z * sv1; w13 = (float)q1.w * sv1;
                }
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    if (t < nb) {
                        float4 xv = s_X4[t][lane];
                        acc0[t] += w00 * xv.x + w01 * xv.y + w02 * xv.z + w03 * xv.w;
                        if (has1) acc1[t] += w10 * xv.x + w11 * xv.y + w12 * xv.z + w13 * xv.w;
                    }
                }
            }
            __syncthreads();
        }
    } else if (has0) {
        for (uint32_t k = lane; k < in_dim; k += 32u) {
            uint32_t g = k / group_size;
            float wv0 = (float)W0[k] * __half2float(S0[g]);
            float wv1 = has1 ? ((float)W1[k] * __half2float(S1[g])) : 0.0f;
            for (uint32_t t = 0u; t < nb; ++t) {
                float xv = X[(size_t)(b0 + t) * in_dim + k];
                acc0[t] += wv0 * xv;
                if (has1) acc1[t] += wv1 * xv;
            }
        }
    }
    if (has0) {
        float b_v0 = has_bias ? B[row0] : 0.0f;
        float b_v1 = (has_bias && has1) ? B[row1] : 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t < nb) {
                float s0 = cg_warp_sum(acc0[t]);
                float s1 = has1 ? cg_warp_sum(acc1[t]) : 0.0f;
                if (lane == 0u) {
                    size_t y0 = (size_t)(b0 + t) * out_dim + row0;
                    if (add_residual) Y[y0] += s0 + b_v0; else Y[y0] = s0 + b_v0;
                    if (has1) {
                        size_t y1 = y0 + 1u;
                        if (add_residual) Y[y1] += s1 + b_v1; else Y[y1] = s1 + b_v1;
                    }
                }
            }
        }
    }
}


#endif /* PRISM_HAL_CUDA_GEMV_QUANT_CUH */
