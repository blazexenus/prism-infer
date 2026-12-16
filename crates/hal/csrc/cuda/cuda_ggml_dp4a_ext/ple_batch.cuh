#pragma once
#ifndef PRISM_HAL_CUDA_GGML_DP4A_PLE_BATCH_CUH
#define PRISM_HAL_CUDA_GGML_DP4A_PLE_BATCH_CUH

#include "dp4a_common.cuh"

/* ==================== Gemma-4 Batched PLE Activation & Scratch ==================== */

__global__ __launch_bounds__(256, 2) void ck_ple_gate_act(
    const float* __restrict__ G,
    const float* __restrict__ Ctx,
    float* __restrict__ O,
    uint32_t ple_dim,
    uint32_t num_layers,
    uint32_t layer_idx,
    uint32_t wht_block,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t t = blockIdx.y;
    const float* g_tok = G + (size_t)t * ple_dim;
    const float* u_tok = Ctx + ((size_t)t * num_layers + layer_idx) * ple_dim;
    float* o_tok = O + (size_t)t * ple_dim;
    uint32_t tid = threadIdx.x;
    if (wht_block == 128u && (ple_dim & 127u) == 0u) {
        uint32_t off = blockIdx.x << 7;
        if (off + 128u > ple_dim || tid >= 32u) return;
        float4 gv = reinterpret_cast<const float4*>(g_tok + off)[tid];
        float4 uv = reinterpret_cast<const float4*>(u_tok + off)[tid];
        float4 v = make_float4(
            cg_moe_act_mul(gv.x, uv.x, act_kind, swiglu_limit),
            cg_moe_act_mul(gv.y, uv.y, act_kind, swiglu_limit),
            cg_moe_act_mul(gv.z, uv.z, act_kind, swiglu_limit),
            cg_moe_act_mul(gv.w, uv.w, act_kind, swiglu_limit));
        reinterpret_cast<float4*>(o_tok + off)[tid] = cg_wht128_reg(v, tid);
    } else if (wht_block > 1u && wht_block <= 256u && (ple_dim % wht_block) == 0u) {
        uint32_t off = blockIdx.x * wht_block;
        if (off + wht_block > ple_dim) return;
        __shared__ float smem[256];
        for (uint32_t i = tid; i < wht_block; i += blockDim.x) {
            smem[i] = cg_moe_act_mul(g_tok[off + i], u_tok[off + i], act_kind, swiglu_limit);
        }
        __syncthreads();
        cg_wht_smem(smem, wht_block, tid, blockDim.x);
        for (uint32_t i = tid; i < wht_block; i += blockDim.x) {
            o_tok[off + i] = smem[i];
        }
    } else {
        uint32_t idx = blockIdx.x * blockDim.x + tid;
        if (idx >= ple_dim) return;
        o_tok[idx] = cg_moe_act_mul(g_tok[idx], u_tok[idx], act_kind, swiglu_limit);
    }
}

typedef struct CgPleBatchState {
    uint32_t cap;
    float* d_tok;
    float* d_proj;
    float* d_ctx;
    float* d_gate;
    float* d_act;
    float* h_tok_pinned;
} CgPleBatchState;

static inline void cg_ple_batch_free(CgPleBatchState* s) {
    if (!s) return;
    cudaFree(s->d_tok);
    cudaFree(s->d_proj);
    cudaFree(s->d_ctx);
    cudaFree(s->d_gate);
    cudaFree(s->d_act);
    if (s->h_tok_pinned) cudaFreeHost(s->h_tok_pinned);
    memset(s, 0, sizeof(*s));
}

static inline int cg_ple_batch_ensure(
    CgPleBatchState* s,
    cudaStream_t stream,
    uint32_t batch_size,
    uint32_t num_layers,
    uint32_t ple_dim
) {
    if (!s || batch_size == 0u || num_layers == 0u || ple_dim == 0u) return 0;
    if (s->cap >= batch_size && s->d_tok && s->d_proj && s->d_ctx && s->d_gate && s->d_act) {
        return 1;
    }
    if (s->cap > 0u && stream) (void)cudaStreamSynchronize(stream);
    cg_ple_batch_free(s);
    uint32_t ncap = (batch_size < 64u) ? 64u : batch_size;
    size_t tot_ple = (size_t)ncap * num_layers * ple_dim;
    size_t tok_pd = (size_t)ncap * ple_dim;
    if (cudaMalloc((void**)&s->d_tok, tot_ple * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&s->d_proj, tot_ple * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&s->d_ctx, tot_ple * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&s->d_gate, tok_pd * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&s->d_act, tok_pd * sizeof(float)) != cudaSuccess) {
        cg_ple_batch_free(s);
        (void)cudaGetLastError();
        return 0;
    }
    if (cudaMallocHost((void**)&s->h_tok_pinned, tot_ple * sizeof(float)) != cudaSuccess) {
        s->h_tok_pinned = NULL;
        (void)cudaGetLastError();
    }
    s->cap = ncap;
    return 1;
}

static inline int cg_ple_batch_upload(
    CgPleBatchState* s,
    cudaStream_t stream,
    const float* ple_tok_batch,
    uint32_t batch_size,
    uint32_t num_layers,
    uint32_t ple_dim
) {
    if (!ple_tok_batch || !cg_ple_batch_ensure(s, stream, batch_size, num_layers, ple_dim)) return 0;
    size_t bytes = (size_t)batch_size * num_layers * ple_dim * sizeof(float);
    const float* src = ple_tok_batch;
    if (s->h_tok_pinned) {
        memcpy(s->h_tok_pinned, ple_tok_batch, bytes);
        src = s->h_tok_pinned;
    }
    return (cudaMemcpyAsync(s->d_tok, src, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess) ? 1 : 0;
}

static inline int cg_ple_embed_upload(
    CgPleBatchState* s,
    cudaStream_t stream,
    const void* proj_w,
    CgWeightSpec proj_spec,
    const void* proj_s,
    const float* proj_norm,
    const float* ple_tok_batch,
    uint32_t batch_size,
    uint32_t num_layers,
    uint32_t ple_dim
) {
    if (!proj_w || (cg_spec_has_scales(proj_spec) && !proj_s) || !proj_norm) return 0;
    return cg_ple_batch_upload(s, stream, ple_tok_batch, batch_size, num_layers, ple_dim);
}

static inline int cg_ple_layer_ready(
    const CgPleBatchState* s,
    const void* proj_w,
    CgWeightSpec proj_spec,
    const void* proj_s,
    const float* post_norm
) {
    return (s && s->d_ctx && s->d_gate && s->d_act &&
            proj_w && (!cg_spec_has_scales(proj_spec) || proj_s) && post_norm) ? 1 : 0;
}

static inline void cg_launch_ple_gate_act(
    cudaStream_t stream,
    const float* d_gate,
    const float* d_ctx,
    float* d_act,
    uint32_t ple_dim,
    uint32_t num_layers,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t p_wht,
    uint32_t act_kind
) {
    if (p_wht == 128u && (ple_dim & 127u) == 0u) {
        ck_ple_gate_act<<<dim3(ple_dim / 128u, batch_size), 32, 0, stream>>>(
            d_gate, d_ctx, d_act, ple_dim, num_layers, layer_idx, 128u, act_kind, 0.0f);
    } else if (p_wht > 1u && p_wht <= 256u && (ple_dim % p_wht) == 0u) {
        ck_ple_gate_act<<<dim3(ple_dim / p_wht, batch_size), p_wht >= 64u ? 64u : 32u, 0, stream>>>(
            d_gate, d_ctx, d_act, ple_dim, num_layers, layer_idx, p_wht, act_kind, 0.0f);
    } else {
        ck_ple_gate_act<<<dim3((ple_dim + 255u) / 256u, batch_size), 256, 0, stream>>>(
            d_gate, d_ctx, d_act, ple_dim, num_layers, layer_idx, 1u, act_kind, 0.0f);
    }
}

#endif /* PRISM_HAL_CUDA_GGML_DP4A_PLE_BATCH_CUH */
