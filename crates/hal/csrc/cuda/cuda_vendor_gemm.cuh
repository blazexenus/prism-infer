/*
 * L-Vendor: Tensor Core Prefill GEMM Bridge via Dynamic cuBLASLt.
 *
 * For prefill batches (batch_size >= 8), dequantizes W4/W8 weights into a
 * preallocated FP16 workspace and executes mixed-precision FP16->FP32 Tensor
 * Core GEMM via cuBLASLt (`CUBLAS_COMPUTE_32F`), fusing residual accumulation
 * (`beta = 1.0f`) with zero per-call allocation.
 */

#ifndef PRISM_HAL_CUDA_VENDOR_GEMM_CUH
#define PRISM_HAL_CUDA_VENDOR_GEMM_CUH

#include <cuda_fp16.h>
#include <stdint.h>
#include "cuda_loader.cuh"

/* Vectorized FP32 -> FP16 conversion (4 floats -> 2x half2 per thread) */
__global__ void ck_f32_to_f16_vec(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count
) {
    size_t idx4 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4ull;
    if (idx4 + 3ull < count && (((uintptr_t)(src + idx4)) & 15u) == 0u && (((uintptr_t)(dst + idx4)) & 3u) == 0u) {
        float4 v = *reinterpret_cast<const float4*>(src + idx4);
        __half2 h01 = __floats2half2_rn(v.x, v.y);
        __half2 h23 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<__half2*>(dst + idx4) = h01;
        *reinterpret_cast<__half2*>(dst + idx4 + 2ull) = h23;
    } else {
        for (size_t i = idx4; i < count && i < idx4 + 4ull; ++i) {
            dst[i] = __float2half(src[i]);
        }
    }
}

/* Dequantize packed W4 (uint8 = 2x int4 + bias 8) -> row-major FP16 [out_dim, in_dim] */
__global__ void ck_dequant_w4_to_f16(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    __half* __restrict__ dst_f16,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t gpr
) {
    size_t half_in = (size_t)(in_dim >> 1);
    size_t total_pairs = (size_t)out_dim * half_in;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    uint32_t row = (uint32_t)(idx / half_in);
    uint32_t pair_col = (uint32_t)(idx - (size_t)row * half_in);
    uint32_t col = pair_col << 1;
    uint32_t g = col / gs;
    float sc = __half2float(__ldg(&scales[(size_t)row * gpr + g]));
    uint8_t byte = __ldg(&w_packed[idx]);
    float q0 = (float)((int)(byte & 0x0Fu) - 8) * sc;
    float q1 = (float)((int)((byte >> 4) & 0x0Fu) - 8) * sc;
    *reinterpret_cast<__half2*>(dst_f16 + (size_t)row * in_dim + col) = __floats2half2_rn(q0, q1);
}

/* Dequantize W8 (int8) -> row-major FP16 [out_dim, in_dim] */
__global__ void ck_dequant_w8_to_f16(
    const int8_t* __restrict__ w_q8,
    const __half* __restrict__ scales,
    __half* __restrict__ dst_f16,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t gpr
) {
    size_t total_pairs = (size_t)out_dim * (size_t)(in_dim >> 1);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    uint32_t half_in = in_dim >> 1;
    uint32_t row = (uint32_t)(idx / half_in);
    uint32_t col = (uint32_t)(idx - (size_t)row * half_in) << 1;
    uint32_t g = col / gs;
    float sc = __half2float(__ldg(&scales[(size_t)row * gpr + g]));
    const int8_t* p = w_q8 + (size_t)row * in_dim + col;
    float q0 = (float)__ldg(&p[0]) * sc;
    float q1 = (float)__ldg(&p[1]) * sc;
    *reinterpret_cast<__half2*>(dst_f16 + (size_t)row * in_dim + col) = __floats2half2_rn(q0, q1);
}

/* Broadcast bias add: Y[b, o] += bias[o] */
__global__ void ck_add_bias_batch(
    float* __restrict__ y,
    const float* __restrict__ bias,
    uint32_t out_dim,
    uint32_t batch_size
) {
    size_t total = (size_t)batch_size * out_dim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t o = (uint32_t)(idx % out_dim);
    y[idx] += __ldg(&bias[o]);
}

/* Native FP8 Prefill Activation Quantizer Stage 1: 64-block float4 absmax reduction */
__global__ void ck_fp8_amax_stage1(
    const float* __restrict__ x,
    float* __restrict__ partial_amax,
    size_t count
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_max[8];

    float amax = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((count & 3ull) == 0ull && (((uintptr_t)x) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        size_t n4 = count >> 2;
        for (size_t i = idx; i < n4; i += stride) {
            float4 v = __ldg(&x4[i]);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (size_t i = idx; i < count; i += stride) {
            amax = fmaxf(amax, fabsf(__ldg(&x[i])));
        }
    }
    amax = cg_warp_all_max(amax);
    if (lane == 0u) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_max[lane] : 0.0f;
        v = cg_warp_all_max(v);
        if (lane == 0u) partial_amax[blockIdx.x] = v;
    }
}

/* Native FP8 Prefill Activation Quantizer Stage 2: dynamic per-tensor scale + FP8 E4M3 write */
__global__ void ck_fp8_quantize_f32_to_e4m3(
    const float* __restrict__ x,
    const float* __restrict__ partial_amax,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ d_scale_x,
    float* __restrict__ d_scale_w,
    size_t count
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    __shared__ float s_inv;
    if (tid < 32u) {
        float a0 = __ldg(&partial_amax[lane]);
        float a1 = __ldg(&partial_amax[lane + 32u]);
        float amax = cg_warp_all_max(fmaxf(a0, a1));
        if (lane == 0u) {
            float sc = (amax > 1e-30f) ? (amax / 448.0f) : 1.0f;
            float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            s_inv = inv;
            if (blockIdx.x == 0u) {
                *d_scale_x = sc;
                if (d_scale_w) *d_scale_w = 1.0f;
            }
        }
    }
    __syncthreads();
    float inv = s_inv;

    size_t idx4 = ((size_t)blockIdx.x * blockDim.x + tid) * 4ull;
    if (idx4 + 3ull < count && (((uintptr_t)(x + idx4)) & 15u) == 0u && (((uintptr_t)(dst_fp8 + idx4)) & 3u) == 0u) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + idx4));
        uint16_t p0 = cg_f32_to_fp8x2_e4m3(v.x * inv, v.y * inv);
        uint16_t p1 = cg_f32_to_fp8x2_e4m3(v.z * inv, v.w * inv);
        uint32_t packed = (uint32_t)p0 | ((uint32_t)p1 << 16);
        *reinterpret_cast<uint32_t*>(dst_fp8 + idx4) = packed;
    } else {
        for (size_t i = idx4; i < count && i < idx4 + 4ull; ++i) {
            uint16_t p = cg_f32_to_fp8x2_e4m3(__ldg(&x[i]) * inv, 0.0f);
            dst_fp8[i] = (uint8_t)(p & 0xFFu);
        }
    }
}

/* Native FP8 Prefill Epilogue: per-row W scale (when s != NULL) + optional bias + residual */
__global__ void ck_fp8_apply_row_scale_bias(
    float* __restrict__ y,
    const float* __restrict__ src_tmp,
    const void* __restrict__ w_scales,
    const float* __restrict__ bias,
    uint32_t out_dim,
    uint32_t batch_size,
    uint32_t scale_is_ue8m0,
    uint32_t add_residual
) {
    size_t total = (size_t)batch_size * out_dim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t o = (uint32_t)(idx % out_dim);
    float sc = 1.0f;
    if (w_scales) {
        sc = scale_is_ue8m0
            ? cg_ue8m0_to_f32(__ldg(&((const uint8_t*)w_scales)[o]))
            : __half2float(__ldg(&((const __half*)w_scales)[o]));
    }
    float val = src_tmp[idx] * sc + (bias ? __ldg(&bias[o]) : 0.0f);
    if (add_residual) y[idx] += val; else y[idx] = val;
}

/*
 * Execute Y[batch_size, out_dim] = X[batch_size, in_dim] * dequant(W[out_dim, in_dim])^T (+ bias)
 * using cuBLASLt FP16 Tensor Cores with FP32 accumulation & FP32 output.
 * Returns 1 if dispatched via cuBLASLt, 0 to fall back to hand-written L-Kernel.
 */
static int cuda_vendor_gemm_prefill_cached(
    cudaStream_t stream,
    CgCublasLtCache* cache,
    __half* buf_w_f16,
    size_t buf_w_cap_elems,
    __half* buf_x_f16,
    size_t buf_x_cap_elems,
    const float* x,
    const uint8_t* w,
    const __half* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t is_w4,
    uint32_t add_residual,
    uint32_t batch_size
) {
    if (batch_size < 32u || out_dim == 0u || in_dim == 0u || gs == 0u || (in_dim & 1u) != 0u || !buf_w_f16 || !buf_x_f16) return 0;
    size_t w_elems = (size_t)out_dim * (size_t)in_dim;
    size_t x_elems = (size_t)batch_size * (size_t)in_dim;
    if (w_elems > buf_w_cap_elems || x_elems > buf_x_cap_elems) return 0;

    ensure_cublaslt_loaded();
    if (!g_cublaslt.ready) return 0;

    /* 1. Dequantize W -> FP16 workspace & convert X -> FP16 workspace */
    uint32_t gpr = (in_dim + gs - 1u) / gs;
    size_t w_pairs = w_elems >> 1;
    uint32_t w_blocks = (uint32_t)((w_pairs + 255ull) / 256ull);
    if (is_w4) {
        ck_dequant_w4_to_f16<<<w_blocks, 256, 0, stream>>>(w, s, buf_w_f16, out_dim, in_dim, gs, gpr);
    } else {
        ck_dequant_w8_to_f16<<<w_blocks, 256, 0, stream>>>((const int8_t*)w, s, buf_w_f16, out_dim, in_dim, gs, gpr);
    }
    uint32_t x_blocks = (uint32_t)(((x_elems + 3ull) / 4ull + 255ull) / 256ull);
    ck_f32_to_f16_vec<<<x_blocks, 256, 0, stream>>>(x, buf_x_f16, x_elems);

    /*
     * 2. Column-major cuBLASLt GEMM equivalent to Row-major Y[M,N] = X[M,K] * W[N,K]^T:
     *    D_col[N, M] = A_col^T[N, K] * B_col[K, M]
     *    where A_col = W_row (K x N, ld=K, OP_T), B_col = X_row (K x M, ld=K, OP_N),
     *    C_col = D_col = Y_row (N x M, ld=N).
     */
    size_t ws_bytes = g_cublaslt.workspace_bytes;
    float alpha = 1.0f;
    float beta = add_residual ? 1.0f : 0.0f;
    int ok = 0;

    if (cache) {
        const CgCublasLtCacheEntry* entry = cg_cublaslt_cache_get(
            cache, out_dim, in_dim, batch_size, out_dim,
            PRISM_CUDA_R_16F, PRISM_CUDA_R_16F, PRISM_CUBLAS_COMPUTE_32F, NULL, NULL);
        if (entry && g_cublaslt.matmul(
                g_cublaslt.handle, entry->op_desc,
                &alpha,
                buf_w_f16, entry->a_desc,
                buf_x_f16, entry->b_desc,
                &beta,
                y, entry->c_desc,
                y, entry->c_desc,
                &entry->algo,
                g_cublaslt.workspace, ws_bytes,
                stream) == 0) {
            ok = 1;
        }
    } else {
        prismCublasLtMatmulDesc_t op_desc = NULL;
        prismCublasLtMatrixLayout_t a_desc = NULL, b_desc = NULL, c_desc = NULL;
        prismCublasLtMatmulPreference_t pref = NULL;

        int trans_a = PRISM_CUBLAS_OP_T;
        int trans_b = PRISM_CUBLAS_OP_N;

        if (g_cublaslt.desc_create(&op_desc, PRISM_CUBLAS_COMPUTE_32F, PRISM_CUDA_R_32F) == 0 &&
            g_cublaslt.desc_set_attr(op_desc, PRISM_CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) == 0 &&
            g_cublaslt.desc_set_attr(op_desc, PRISM_CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) == 0 &&
            g_cublaslt.layout_create(&a_desc, PRISM_CUDA_R_16F, (uint64_t)in_dim, (uint64_t)out_dim, (int64_t)in_dim) == 0 &&
            g_cublaslt.layout_create(&b_desc, PRISM_CUDA_R_16F, (uint64_t)in_dim, (uint64_t)batch_size, (int64_t)in_dim) == 0 &&
            g_cublaslt.layout_create(&c_desc, PRISM_CUDA_R_32F, (uint64_t)out_dim, (uint64_t)batch_size, (int64_t)out_dim) == 0 &&
            g_cublaslt.pref_create(&pref) == 0) {
            (void)g_cublaslt.pref_set_attr(pref, PRISM_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

            prismCublasLtMatmulHeuristicResult_t heur;
            int returned_results = 0;
            if (g_cublaslt.get_heuristic(
                    g_cublaslt.handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                    pref, 1, &heur, &returned_results) == 0 &&
                returned_results > 0) {
                if (g_cublaslt.matmul(
                        g_cublaslt.handle, op_desc,
                        &alpha,
                        buf_w_f16, a_desc,
                        buf_x_f16, b_desc,
                        &beta,
                        y, c_desc,
                        y, c_desc,
                        &heur.algo,
                        g_cublaslt.workspace, ws_bytes,
                        stream) == 0) {
                    ok = 1;
                }
            }
        }

        if (pref) g_cublaslt.pref_destroy(pref);
        if (c_desc) g_cublaslt.layout_destroy(c_desc);
        if (b_desc) g_cublaslt.layout_destroy(b_desc);
        if (a_desc) g_cublaslt.layout_destroy(a_desc);
        if (op_desc) g_cublaslt.desc_destroy(op_desc);
    }

    if (ok && b) {
        size_t total = (size_t)batch_size * out_dim;
        uint32_t b_blocks = (uint32_t)((total + 255ull) / 256ull);
        ck_add_bias_batch<<<b_blocks, 256, 0, stream>>>(y, b, out_dim, batch_size);
    }
    return ok;
}

static int cuda_vendor_gemm_prefill(
    cudaStream_t stream,
    __half* buf_w_f16,
    size_t buf_w_cap_elems,
    __half* buf_x_f16,
    size_t buf_x_cap_elems,
    const float* x,
    const uint8_t* w,
    const __half* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t is_w4,
    uint32_t add_residual,
    uint32_t batch_size
) {
    return cuda_vendor_gemm_prefill_cached(
        stream, NULL, buf_w_f16, buf_w_cap_elems, buf_x_f16, buf_x_cap_elems,
        x, w, s, b, y, out_dim, in_dim, gs, is_w4, add_residual, batch_size);
}

#endif /* PRISM_HAL_CUDA_VENDOR_GEMM_CUH */
