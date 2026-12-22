#ifndef PRISM_HAL_CUDA_MOE_GENERAL_CUH
#define PRISM_HAL_CUDA_MOE_GENERAL_CUH

#include "cuda_common.cuh"
#include "cuda_ggml_kernels.cuh"

__device__ __forceinline__ float cg_moe_safe_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __expf(x);
    return log1pf(__expf(x));
}

/* ==================== General Sparse Router Top-K ==================== */
/* Supports moe_mode = 2 (SPARSE_SOFTMAX), 3 (SIGMOID_BIAS_NOAUX_TC), 4 (SQRTSOFTPLUS). */
__global__ __launch_bounds__(256, 2) void ck_sparse_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    const float* __restrict__ per_expert_scale,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t moe_mode,
    uint32_t no_norm_topk
) {
    if (threadIdx.x != 0u || num_experts == 0u || num_experts > 256u ||
        top_k == 0u || top_k > num_experts || top_k > 16u) {
        return;
    }
    uint32_t b = blockIdx.x;
    const float* lb = logits + (size_t)b * num_experts;
    uint32_t* tidx = top_idx + (size_t)b * top_k;
    float* tw = top_w + (size_t)b * top_k;
    __shared__ float s_score[256];
    __shared__ float s_sel[256];
    __shared__ uint8_t s_used[256];

    if (moe_mode == PRISM_METAL_MOE_SIGMOID_BIAS_NOAUX_TC) {
        for (uint32_t e = 0u; e < num_experts; ++e) {
            float s = cg_safe_sigmoid(lb[e]);
            s_score[e] = s;
            s_sel[e] = s + (router_bias ? router_bias[e] : 0.0f);
            s_used[e] = 0u;
        }
    } else if (moe_mode == PRISM_METAL_MOE_SQRTSOFTPLUS) {
        for (uint32_t e = 0u; e < num_experts; ++e) {
            float s = sqrtf(fmaxf(cg_moe_safe_softplus(lb[e]), 0.0f));
            s_score[e] = s;
            s_sel[e] = s + (router_bias ? router_bias[e] : 0.0f);
            s_used[e] = 0u;
        }
    } else {
        float mx = -1e38f;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            float z = lb[e] + (router_bias ? router_bias[e] : 0.0f);
            s_sel[e] = z;
            mx = fmaxf(mx, z);
            s_used[e] = 0u;
        }
        float sum_e = 0.0f;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            float p = __expf(s_sel[e] - mx);
            s_score[e] = p;
            sum_e += p;
        }
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            s_score[e] *= inv_s;
            s_sel[e] = s_score[e];
        }
    }

    float sum_tk = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t best_e = 0u;
        float best_v = -1e38f;
        int found = 0;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            if (!s_used[e] && (!found || s_sel[e] > best_v)) {
                best_v = s_sel[e];
                best_e = e;
                found = 1;
            }
        }
        s_used[best_e] = 1u;
        tidx[k] = best_e;
        tw[k] = s_score[best_e];
        sum_tk += s_score[best_e];
    }

    float inv_tk = (no_norm_topk == 0u && sum_tk > 1e-8f) ? (1.0f / sum_tk) : 1.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t e = tidx[k];
        float w = tw[k] * inv_tk;
        if (per_expert_scale) w *= per_expert_scale[e];
        tw[k] = w;
    }
}

__global__ __launch_bounds__(256, 2) void ck_qwen4_shared_gate_eval(
    const float* __restrict__ X,
    const __half* __restrict__ shared_gate_w,
    float* __restrict__ out_shared_gate,
    uint32_t hidden_size
) {
    if (!shared_gate_w) {
        if (threadIdx.x == 0u) out_shared_gate[0] = 1.0f;
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_dot[8];
    float acc = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        acc += X[i] * __half2float(__ldg(&shared_gate_w[i]));
    }
    acc = cg_warp_sum(acc);
    if (lane == 0u) s_dot[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_dot[w];
        out_shared_gate[0] = cg_safe_sigmoid(tot);
    }
}

/* ==================== Unified MoE Active-Expert Dot & Kernels ==================== */

__device__ __forceinline__ float cg_quant_dot_row_lane(
    uint32_t mode,
    uint32_t ggml_kind,
    const float* __restrict__ x,
    const uint8_t* __restrict__ row_w,
    const void* __restrict__ row_s,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t lane
) {
    if (mode == PRISM_METAL_QUANT_GGML) {
        return cg_ggml_dot_row_lane(ggml_kind, x, row_w, in_dim, lane);
    }
    float acc = 0.0f;
    if (mode == PRISM_METAL_QUANT_W8) {
        const int8_t* qw = (const int8_t*)row_w;
        const __half* sc = (const __half*)row_s;
        for (uint32_t c = lane; c < in_dim; c += 32u) {
            acc = fmaf((float)__ldg(&qw[c]) * __half2float(__ldg(&sc[c / gs])), __ldg(&x[c]), acc);
        }
        return acc;
    }
    if (mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        const __half* sc = (const __half*)row_s;
        int is_nvfp4 = (mode == PRISM_METAL_QUANT_NVFP4_E2M1);
        for (uint32_t c = lane * 2u; c < in_dim; c += 64u) {
            uint8_t bv = __ldg(&row_w[c >> 1]);
            float w0 = is_nvfp4 ? cg_nvfp4_e2m1_to_f32(bv & 0x0Fu) : ((float)(int)(bv & 0x0Fu) - 8.0f);
            acc = fmaf(w0 * __half2float(__ldg(&sc[c / gs])), __ldg(&x[c]), acc);
            if (c + 1u < in_dim) {
                float w1 = is_nvfp4 ? cg_nvfp4_e2m1_to_f32(bv >> 4) : ((float)(int)(bv >> 4) - 8.0f);
                acc = fmaf(w1 * __half2float(__ldg(&sc[(c + 1u) / gs])), __ldg(&x[c + 1u]), acc);
            }
        }
        return acc;
    }
    int is_u8 = (mode == PRISM_METAL_QUANT_FP8_UE8M0);
    const __half* sf = is_u8 ? NULL : (const __half*)row_s;
    const uint8_t* su = is_u8 ? (const uint8_t*)row_s : NULL;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        uint32_t g = c / gs;
        float sc = is_u8 ? cg_ue8m0_to_f32(__ldg(&su[g])) : __half2float(__ldg(&sf[g]));
        acc = fmaf(cg_fp8_e4m3_to_f32(__ldg(&row_w[c])) * sc, __ldg(&x[c]), acc);
    }
    return acc;
}

__global__ __launch_bounds__(128, 4) void ck_moe_gate_up_quant(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_all,
    const void* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t gs,
    size_t w_row_bytes,
    size_t s_row_bytes,
    uint32_t mode,
    uint32_t ggml_kind,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= mi) return;
    if (mode == PRISM_METAL_QUANT_GGML && w_row_bytes == 0u) return;
    uint32_t k_slot = blockIdx.y;
    uint32_t eid = __ldg(&top_idx[k_slot]);
    size_t exp_w = (size_t)eid * (size_t)(2u * mi) * w_row_bytes;
    size_t exp_s = (size_t)eid * (size_t)(2u * mi) * s_row_bytes;
    const uint8_t* wg = W_all + exp_w + (size_t)r * w_row_bytes;
    const uint8_t* wu = W_all + exp_w + (size_t)(mi + r) * w_row_bytes;
    const void* sg = s_row_bytes ? (const void*)((const uint8_t*)S_all + exp_s + (size_t)r * s_row_bytes) : NULL;
    const void* su = s_row_bytes ? (const void*)((const uint8_t*)S_all + exp_s + (size_t)(mi + r) * s_row_bytes) : NULL;

    float g = cg_warp_sum(cg_quant_dot_row_lane(mode, ggml_kind, X, wg, sg, in_dim, gs, lane));
    float u = cg_warp_sum(cg_quant_dot_row_lane(mode, ggml_kind, X, wu, su, in_dim, gs, lane));
    if (lane == 0u) {
        Out[(size_t)k_slot * mi + r] = cg_moe_act_mul(g, u, act_kind, swiglu_limit);
    }
}

__global__ __launch_bounds__(128, 4) void ck_moe_down_reduce_quant(
    const float* __restrict__ Act_all,
    const uint8_t* __restrict__ W_all,
    const void* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    size_t w_row_bytes,
    size_t s_row_bytes,
    uint32_t mode,
    uint32_t ggml_kind,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= out_dim) return;
    if (mode == PRISM_METAL_QUANT_GGML && w_row_bytes == 0u) return;

    float sum = 0.0f;
    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        uint32_t eid = __ldg(&top_idx[ks]);
        float ew = __ldg(&top_w[ks]);
        const float* x_k = Act_all + (size_t)ks * in_dim;
        const uint8_t* wr = W_all + ((size_t)eid * out_dim + r) * w_row_bytes;
        const void* sr = s_row_bytes ? (const void*)((const uint8_t*)S_all + ((size_t)eid * out_dim + r) * s_row_bytes) : NULL;
        sum = fmaf(cg_quant_dot_row_lane(mode, ggml_kind, x_k, wr, sr, in_dim, gs, lane), ew, sum);
    }
    sum = cg_warp_sum(sum);
    if (lane == 0u) Out[r] = sum;
}

/* Generic Cached MoE Gate+Up (GGML / W8 / FP8 / NVFP4 / W4):
 * slot_map[k] >= 0  -> read VRAM ExpertCachePool slot
 * slot_map[k] == -1 -> read Pinned-RAM Host_W[eid]
 * slot_map[k] <= -2 -> read staged/HOST_STAGE Host_W[-slot - 2] */
__global__ __launch_bounds__(128, 4) void ck_moe_gate_up_quant_cached(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Vram_W,
    const void* __restrict__ Vram_S,
    const uint8_t* __restrict__ Host_W,
    const void* __restrict__ Host_S,
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t gs,
    size_t w_row_bytes,
    size_t s_row_bytes,
    uint32_t mode,
    uint32_t ggml_kind,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= mi) return;
    if (mode == PRISM_METAL_QUANT_GGML && w_row_bytes == 0u) return;
    uint32_t k_slot = blockIdx.y;
    int32_t slot = __ldg(&slot_map[k_slot]);
    const uint8_t* base_w = (slot >= 0) ? Vram_W : Host_W;
    const void* base_s = (slot >= 0) ? Vram_S : Host_S;
    uint32_t idx = (slot >= 0)
        ? (uint32_t)slot
        : ((slot <= -2) ? (uint32_t)(-slot - 2) : __ldg(&top_idx[k_slot]));
    size_t exp_w = (size_t)idx * (size_t)(2u * mi) * w_row_bytes;
    size_t exp_s = (size_t)idx * (size_t)(2u * mi) * s_row_bytes;
    const uint8_t* wg = base_w + exp_w + (size_t)r * w_row_bytes;
    const uint8_t* wu = base_w + exp_w + (size_t)(mi + r) * w_row_bytes;
    const void* sg = (s_row_bytes && base_s) ? (const void*)((const uint8_t*)base_s + exp_s + (size_t)r * s_row_bytes) : NULL;
    const void* su = (s_row_bytes && base_s) ? (const void*)((const uint8_t*)base_s + exp_s + (size_t)(mi + r) * s_row_bytes) : NULL;

    float g = cg_warp_sum(cg_quant_dot_row_lane(mode, ggml_kind, X, wg, sg, in_dim, gs, lane));
    float u = cg_warp_sum(cg_quant_dot_row_lane(mode, ggml_kind, X, wu, su, in_dim, gs, lane));
    if (lane == 0u) {
        Out[(size_t)k_slot * mi + r] = cg_moe_act_mul(g, u, act_kind, swiglu_limit);
    }
}

/* Generic Cached MoE Down + Weighted Reduce (GGML / W8 / FP8 / NVFP4 / W4) */
__global__ __launch_bounds__(128, 4) void ck_moe_down_reduce_quant_cached(
    const float* __restrict__ Act_all,
    const uint8_t* __restrict__ Vram_W,
    const void* __restrict__ Vram_S,
    const uint8_t* __restrict__ Host_W,
    const void* __restrict__ Host_S,
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    size_t w_row_bytes,
    size_t s_row_bytes,
    uint32_t mode,
    uint32_t ggml_kind,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= out_dim) return;
    if (mode == PRISM_METAL_QUANT_GGML && w_row_bytes == 0u) return;

    float sum = 0.0f;
    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        int32_t slot = __ldg(&slot_map[ks]);
        const uint8_t* base_w = (slot >= 0) ? Vram_W : Host_W;
        const void* base_s = (slot >= 0) ? Vram_S : Host_S;
        uint32_t idx = (slot >= 0)
            ? (uint32_t)slot
            : ((slot <= -2) ? (uint32_t)(-slot - 2) : __ldg(&top_idx[ks]));
        float ew = __ldg(&top_w[ks]);
        const float* x_k = Act_all + (size_t)ks * in_dim;
        const uint8_t* wr = base_w + ((size_t)idx * out_dim + r) * w_row_bytes;
        const void* sr = (s_row_bytes && base_s)
            ? (const void*)((const uint8_t*)base_s + ((size_t)idx * out_dim + r) * s_row_bytes)
            : NULL;
        sum = fmaf(cg_quant_dot_row_lane(mode, ggml_kind, x_k, wr, sr, in_dim, gs, lane), ew, sum);
    }
    sum = cg_warp_sum(sum);
    if (lane == 0u) Out[r] = sum;
}

__global__ __launch_bounds__(256, 2) void ck_vec_add_f32(
    const float* a,
    const float* b,
    float* dst,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

__global__ __launch_bounds__(256, 2) void ck_gated_shared_expert_add_f32(
    const float* __restrict__ norm_in,
    const __half* __restrict__ gate_w,
    const float* __restrict__ shared_out,
    float* __restrict__ moe_out,
    uint32_t h
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float* x = norm_in + (size_t)b * h;
    float acc = 0.0f;
    for (uint32_t i = tid; i < h; i += blockDim.x) {
        acc += x[i] * __half2float(gate_w[i]);
    }
    __shared__ float smem[8];
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0u) smem[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0u) smem[0] = cg_safe_sigmoid(v);
    }
    __syncthreads();
    float g = smem[0];
    const float* sh = shared_out + (size_t)b * h;
    float* dst = moe_out + (size_t)b * h;
    for (uint32_t i = tid; i < h; i += blockDim.x) {
        dst[i] += g * sh[i];
    }
}

__global__ __launch_bounds__(256, 2) void ck_add_scaled_residual(
    const float* __restrict__ src,
    float* __restrict__ x,
    uint32_t n,
    float scalar
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (x[i] + src[i]) * scalar;
}

/* ==================== Layer-Major Batched MoE Helpers (High-M Prefill) ==================== */

__global__ __launch_bounds__(128, 4) void ck_gemm_f16_batch(
    const float* __restrict__ X,
    const __half* __restrict__ W_f16,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t batch_size
) {
    uint32_t b = blockIdx.y;
    if (b >= batch_size) return;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + warp;
    if (r >= out_dim) return;
    const float* xb = X + (size_t)b * in_dim;
    const __half* wr = W_f16 + (size_t)r * in_dim;
    float acc = 0.0f;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        acc = fmaf(xb[c], __half2float(__ldg(&wr[c])), acc);
    }
    acc = cg_warp_sum(acc);
    if (lane == 0u) Y[(size_t)b * out_dim + r] = acc;
}

__global__ __launch_bounds__(256, 2) void ck_moe_batch_gather(
    const float* __restrict__ X_all,
    const uint32_t* __restrict__ tok_ids,
    float* __restrict__ X_out,
    uint32_t count,
    uint32_t hidden_size
) {
    uint32_t i = blockIdx.x;
    if (i >= count) return;
    uint32_t tok = tok_ids[i];
    const float* src = X_all + (size_t)tok * hidden_size;
    float* dst = X_out + (size_t)i * hidden_size;
    if ((hidden_size & 3u) == 0u) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        uint32_t n4 = hidden_size >> 2;
        for (uint32_t c = threadIdx.x; c < n4; c += blockDim.x) {
            d4[c] = s4[c];
        }
    } else {
        for (uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
            dst[c] = src[c];
        }
    }
}

__global__ __launch_bounds__(256, 2) void ck_moe_batch_scatter_add(
    const float* __restrict__ Y_expert,
    const uint32_t* __restrict__ tok_ids,
    const float* __restrict__ weights,
    float* __restrict__ Y_accum,
    uint32_t count,
    uint32_t hidden_size
) {
    uint32_t i = blockIdx.x;
    if (i >= count) return;
    uint32_t tok = tok_ids[i];
    float w = weights[i];
    const float* src = Y_expert + (size_t)i * hidden_size;
    float* dst = Y_accum + (size_t)tok * hidden_size;
    if ((hidden_size & 3u) == 0u) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        uint32_t n4 = hidden_size >> 2;
        for (uint32_t c = threadIdx.x; c < n4; c += blockDim.x) {
            float4 sv = s4[c];
            float4 dv = d4[c];
            d4[c] = make_float4(
                fmaf(sv.x, w, dv.x),
                fmaf(sv.y, w, dv.y),
                fmaf(sv.z, w, dv.z),
                fmaf(sv.w, w, dv.w));
        }
    } else {
        for (uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
            dst[c] = fmaf(src[c], w, dst[c]);
        }
    }
}

/* Single-block GPU-side MoE routing bucket sort (eliminates top_idx/top_w D2H, host sort, and bucket H2D).
 * Output layout of `packed`: packed[0] = n_active; for a in [0..n_active):
 *   packed[1 + 3*a + 0] = eid, packed[1 + 3*a + 1] = off, packed[1 + 3*a + 2] = count. */
__global__ __launch_bounds__(256, 1) void ck_moe_gpu_bucket_sort(
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    uint32_t* __restrict__ bucket_tok,
    float* __restrict__ bucket_w,
    uint32_t* __restrict__ packed,
    uint32_t batch_size,
    uint32_t tk,
    uint32_t ne
) {
    if (blockIdx.x != 0u || ne == 0u || ne > 1024u || tk == 0u) return;
    __shared__ uint32_t s_counts[1024];
    __shared__ uint32_t s_cursor[1024];

    uint32_t tid = threadIdx.x;
    uint32_t bt_count = batch_size * tk;

    for (uint32_t e = tid; e < ne; e += blockDim.x) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t i = tid; i < bt_count; i += blockDim.x) {
        uint32_t eid = top_idx[i];
        if (eid >= ne) eid = 0u;
        atomicAdd(&s_counts[eid], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_active = 0u;
        uint32_t running_off = 0u;
        for (uint32_t e = 0u; e < ne; ++e) {
            uint32_t cnt = s_counts[e];
            s_cursor[e] = running_off;
            if (cnt > 0u) {
                uint32_t base = 1u + 3u * n_active;
                packed[base + 0u] = e;
                packed[base + 1u] = running_off;
                packed[base + 2u] = cnt;
                n_active++;
                running_off += cnt;
            }
        }
        packed[0] = n_active;
    }
    __syncthreads();

    for (uint32_t i = tid; i < bt_count; i += blockDim.x) {
        uint32_t eid = top_idx[i];
        if (eid >= ne) eid = 0u;
        uint32_t pos = atomicAdd(&s_cursor[eid], 1u);
        bucket_tok[pos] = i / tk;
        bucket_w[pos] = top_w[i];
    }
}

#endif /* PRISM_HAL_CUDA_MOE_GENERAL_CUH */
