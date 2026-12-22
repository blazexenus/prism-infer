#ifndef PRISM_HAL_CUDA_MOE_CUH
#define PRISM_HAL_CUDA_MOE_CUH

__global__ __launch_bounds__(256, 2) void ck_act_mul_wht(
    const float* __restrict__ G,
    const float* __restrict__ U,
    float* __restrict__ O,
    uint32_t n,
    uint32_t wht_block,
    uint32_t act_kind,
    uint32_t interleaved_inter,
    float swiglu_limit
) {
    size_t g_base = 0, u_base = 0, o_base = 0;
    if (interleaved_inter > 0u) {
        size_t b = blockIdx.y;
        size_t inter = interleaved_inter;
        g_base = b * (2u * inter);
        u_base = g_base + inter;
        o_base = b * inter;
    }
    uint32_t tid = threadIdx.x;
    if (wht_block == 128u && (n & 127u) == 0u) {
        uint32_t off = blockIdx.x << 7;
        if (off + 128u > n || tid >= 32u) return;
        const float4* g4 = reinterpret_cast<const float4*>(G + g_base + off);
        const float4* u4 = reinterpret_cast<const float4*>(U + u_base + off);
        float4* o4 = reinterpret_cast<float4*>(O + o_base + off);
        float4 gv = g4[tid];
        float4 uv = u4[tid];
        float4 v = make_float4(
            cg_moe_act_mul(gv.x, uv.x, act_kind, swiglu_limit),
            cg_moe_act_mul(gv.y, uv.y, act_kind, swiglu_limit),
            cg_moe_act_mul(gv.z, uv.z, act_kind, swiglu_limit),
            cg_moe_act_mul(gv.w, uv.w, act_kind, swiglu_limit));
        o4[tid] = cg_wht128_reg(v, tid);
    } else if (wht_block > 1u && wht_block <= 256u && (n % wht_block) == 0u) {
        uint32_t off = blockIdx.x * wht_block;
        if (off + wht_block > n) return;
        __shared__ float smem[256];
        for (uint32_t i = tid; i < wht_block; i += blockDim.x) {
            smem[i] = cg_moe_act_mul(G[g_base + off + i], U[u_base + off + i], act_kind, swiglu_limit);
        }
        __syncthreads();
        cg_wht_smem(smem, wht_block, tid, blockDim.x);
        for (uint32_t i = tid; i < wht_block; i += blockDim.x) {
            O[o_base + off + i] = smem[i];
        }
    } else {
        uint32_t idx = blockIdx.x * blockDim.x + tid;
        if (idx >= n) return;
        O[o_base + idx] = cg_moe_act_mul(G[g_base + idx], U[u_base + idx], act_kind, swiglu_limit);
    }
}

/* Fused GeGLU/SwiGLU + WHT128 + Q8_1 quantization directly into buf_xq/buf_xs (zero buf_act traffic) */
__global__ __launch_bounds__(256, 2) void ck_act_mul_wht128_q8(
    const float* __restrict__ G,
    const float* __restrict__ U,
    int8_t* __restrict__ Xq,
    float* __restrict__ Xs,
    uint32_t n,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t blk = blockIdx.x;
    uint32_t lane = threadIdx.x;
    uint32_t off = blk << 7;
    if (off + 128u > n || lane >= 32u) return;
    float4 gv = reinterpret_cast<const float4*>(G + off)[lane];
    float4 uv = reinterpret_cast<const float4*>(U + off)[lane];
    float4 v = make_float4(
        cg_moe_act_mul(gv.x, uv.x, act_kind, swiglu_limit),
        cg_moe_act_mul(gv.y, uv.y, act_kind, swiglu_limit),
        cg_moe_act_mul(gv.z, uv.z, act_kind, swiglu_limit),
        cg_moe_act_mul(gv.w, uv.w, act_kind, swiglu_limit));
    float4 r = cg_wht128_reg(v, lane);
    cg_store_wht128_q8(r, lane, Xq, Xs, blk);
}

/* Fused GeGLU/SwiGLU + block-32 Q8_1 quantization directly into buf_xq/buf_q8_1_ds (zero buf_act traffic) */
__global__ __launch_bounds__(128, 8) void ck_act_mul_q8_1(
    const float* __restrict__ G,
    const float* __restrict__ U,
    int8_t* __restrict__ Xq,
    float2* __restrict__ Xds,
    uint32_t n,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t base = blk << 5;
    cg_pdl_wait();
    if (base < n) {
        float gv = __ldg(&G[base + lane]);
        float uv = __ldg(&U[base + lane]);
        float xv = cg_moe_act_mul(gv, uv, act_kind, swiglu_limit);
        float amax = cg_warp_all_max(fabsf(xv));
        float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(xv * inv)));
        Xq[base + lane] = (int8_t)q;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        }
        if (lane == 0u) {
            Xds[blk] = make_float2(d, d * (float)qsum);
        }
    }
    cg_pdl_launch_dependents();
}

/* Fused PLE act(G) * U + F32 2-rows/warp GEMV for small ple_dim (<= 256, e.g. Gemma-4-E4B ple_proj 2560x256):
 * eliminates 42 ck_act_mul_wht launches + buf_ple_act round-trips per token. */
__global__ __launch_bounds__(128, 6) void ck_ple_act_mul_gemv_f32_2r(
    const float* __restrict__ G,
    const float* __restrict__ U,
    const uint8_t* __restrict__ W,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    size_t row_bytes,
    uint32_t act_kind
) {
    __shared__ float s_act[256];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t row0 = blockIdx.x * 8u + warp * 2u;

    cg_pdl_wait();

    for (uint32_t i = tid; i < in_dim; i += 128u) {
        s_act[i] = cg_moe_act_mul(__ldg(&G[i]), __ldg(&U[i]), act_kind, 0.0f);
    }
    __syncthreads();

    if (row0 < out_dim) {
        uint32_t row1 = row0 + 1u;
        bool has1 = (row1 < out_dim);
        const uint8_t* W0 = W + (size_t)row0 * row_bytes;
        const uint8_t* W1 = has1 ? (W + (size_t)row1 * row_bytes) : W0;
        float acc0 = 0.0f, acc1 = 0.0f;

        if ((in_dim & 3u) == 0u && (((uintptr_t)W0) & 15u) == 0u && (((uintptr_t)W1) & 15u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(s_act);
            const float4* W0_4 = reinterpret_cast<const float4*>(W0);
            const float4* W1_4 = reinterpret_cast<const float4*>(W1);
            uint32_t in4 = in_dim >> 2;
            for (uint32_t i = lane; i < in4; i += 32u) {
                float4 xv = X4[i];
                float4 w0 = __ldg(&W0_4[i]);
                acc0 += w0.x * xv.x + w0.y * xv.y + w0.z * xv.z + w0.w * xv.w;
                if (has1) {
                    float4 w1 = __ldg(&W1_4[i]);
                    acc1 += w1.x * xv.x + w1.y * xv.y + w1.z * xv.z + w1.w * xv.w;
                }
            }
        } else {
            for (uint32_t i = lane; i < in_dim; i += 32u) {
                float xv = s_act[i];
                acc0 = fmaf(cg_ggml_f32_le(W0 + (size_t)i * 4u), xv, acc0);
                if (has1) acc1 = fmaf(cg_ggml_f32_le(W1 + (size_t)i * 4u), xv, acc1);
            }
        }

        acc0 = cg_warp_sum(acc0);
        if (has1) acc1 = cg_warp_sum(acc1);
        if (lane == 0u) {
            Y[row0] = acc0;
            if (has1) Y[row1] = acc1;
        }
    }
    cg_pdl_launch_dependents();
}

__global__ __launch_bounds__(256, 2) void ck_wht_inplace(float* __restrict__ D, uint32_t n, uint32_t blk_sz) {
    uint32_t off = blockIdx.x * blk_sz;
    if (off + blk_sz > n || blk_sz > 256u) return;
    uint32_t tid = threadIdx.x;
    if (blk_sz == 128u) {
        if (tid < 32u) {
            float4* d4 = reinterpret_cast<float4*>(D + off);
            d4[tid] = cg_wht128_reg(d4[tid], tid);
        }
        return;
    }
    __shared__ float smem[256];
    for (uint32_t i = tid; i < blk_sz; i += blockDim.x) smem[i] = D[off + i];
    __syncthreads();
    cg_wht_smem(smem, blk_sz, tid, blockDim.x);
    for (uint32_t i = tid; i < blk_sz; i += blockDim.x) D[off + i] = smem[i];
}

__global__ __launch_bounds__(256, 2) void ck_copy_wht(const float* __restrict__ src, float* __restrict__ dst, uint32_t n, uint32_t blk_sz) {
    if (blk_sz <= 1u) {
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) dst[i] = src[i];
        return;
    }
    uint32_t off = blockIdx.x * blk_sz;
    if (off + blk_sz > n || blk_sz > 256u) return;
    uint32_t tid = threadIdx.x;
    if (blk_sz == 128u) {
        if (tid < 32u) {
            const float4* s4 = reinterpret_cast<const float4*>(src + off);
            float4* d4 = reinterpret_cast<float4*>(dst + off);
            d4[tid] = cg_wht128_reg(s4[tid], tid);
        }
        return;
    }
    __shared__ float smem[256];
    for (uint32_t i = tid; i < blk_sz; i += blockDim.x) smem[i] = src[off + i];
    __syncthreads();
    cg_wht_smem(smem, blk_sz, tid, blockDim.x);
    for (uint32_t i = tid; i < blk_sz; i += blockDim.x) dst[off + i] = smem[i];
}

__global__ __launch_bounds__(256, 2) void ck_mul_sigmoid_wht(
    float* __restrict__ attn,
    const float* __restrict__ gate,
    uint32_t n,
    uint32_t wht_block
) {
    uint32_t tid = threadIdx.x;
    if (wht_block == 128u && (n & 127u) == 0u) {
        uint32_t off = blockIdx.x << 7;
        if (off + 128u > n || tid >= 32u) return;
        float4* a4 = reinterpret_cast<float4*>(attn + off);
        const float4* g4 = reinterpret_cast<const float4*>(gate + off);
        float4 av = a4[tid];
        float4 gv = g4[tid];
        float4 v = make_float4(av.x * cg_safe_sigmoid(gv.x), av.y * cg_safe_sigmoid(gv.y),
                               av.z * cg_safe_sigmoid(gv.z), av.w * cg_safe_sigmoid(gv.w));
        a4[tid] = cg_wht128_reg(v, tid);
    } else {
        uint32_t idx = blockIdx.x * blockDim.x + tid;
        if (idx < n) attn[idx] *= cg_safe_sigmoid(gate[idx]);
    }
}

__global__ __launch_bounds__(256, 2) void ck_ple_combine_norm(
    const float* __restrict__ proj_all,
    const float* __restrict__ tok_all,
    const float* __restrict__ proj_norm,
    float* __restrict__ out_all,
    uint32_t ple_dim,
    float eps
) {
    uint32_t l = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* pr = proj_all + (size_t)l * ple_dim;
    const float* tk = tok_all + (size_t)l * ple_dim;
    float* out = out_all + (size_t)l * ple_dim;
    __shared__ float s_partial[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < ple_dim; i += blockDim.x) {
        float v = pr[i];
        ss += v * v;
    }
    ss = cg_warp_sum(ss);
    if (lane == 0u) s_partial[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_partial[lane] : 0.0f;
        float tot = cg_warp_sum(v);
        if (lane == 0u) s_partial[0] = rsqrtf(tot / (float)ple_dim + eps);
    }
    __syncthreads();
    float inv_rms = s_partial[0];
    const float inv_sqrt2 = 0.7071067811865476f;
    for (uint32_t i = tid; i < ple_dim; i += blockDim.x) {
        out[i] = (pr[i] * inv_rms * proj_norm[i] + tk[i]) * inv_sqrt2;
    }
}

__global__ __launch_bounds__(256, 2) void ck_gemma4_router_prep(
    const float* __restrict__ X,
    const float* __restrict__ router_scale,
    float* __restrict__ out,
    uint32_t hidden_size,
    float eps
) {
    uint32_t b = blockIdx.x;
    const float* Xb = X + (size_t)b * hidden_size;
    float* outb = out + (size_t)b * hidden_size;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s_partial[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        float v = Xb[i];
        ss += v * v;
    }
    ss = cg_warp_sum(ss);
    if (lane == 0u) s_partial[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_partial[lane] : 0.0f;
        float tot = cg_warp_sum(v);
        if (lane == 0u) s_partial[0] = rsqrtf(tot / (float)hidden_size + eps) * rsqrtf((float)hidden_size);
    }
    __syncthreads();
    float inv = s_partial[0];
    for (uint32_t i = tid; i < hidden_size; i += blockDim.x) {
        outb[i] = Xb[i] * inv * router_scale[i];
    }
}

__global__ __launch_bounds__(256, 2) void ck_gemma4_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ per_expert_scale,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t num_experts,
    uint32_t top_k
) {
    if (threadIdx.x != 0u || num_experts == 0u || num_experts > 256u || top_k == 0u || top_k > num_experts || top_k > 16u) return;
    __shared__ float probs[256];
    uint32_t b = blockIdx.x;
    const float* lb = logits + (size_t)b * num_experts;
    uint32_t* tidx = top_idx + (size_t)b * top_k;
    float* tw = top_w + (size_t)b * top_k;
    float mx = -1e38f;
    for (uint32_t e = 0u; e < num_experts; ++e) mx = fmaxf(mx, lb[e]);
    float sum_p = 0.0f;
    uint32_t ne = (num_experts <= 256u) ? num_experts : 256u;
    for (uint32_t e = 0u; e < ne; ++e) {
        float p = __expf(lb[e] - mx);
        probs[e] = p;
        sum_p += p;
    }
    float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (uint32_t e = 0u; e < ne; ++e) probs[e] *= inv_s;

    float sum_tk = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t best_e = 0u;
        float best_p = -1.0f;
        for (uint32_t e = 0u; e < ne; ++e) {
            if (probs[e] > best_p) {
                best_p = probs[e];
                best_e = e;
            }
        }
        tidx[k] = best_e;
        tw[k] = best_p;
        sum_tk += best_p;
        probs[best_e] = -2.0f;
    }
    float inv_tk = (sum_tk > 0.0f) ? (1.0f / sum_tk) : 1.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t e = tidx[k];
        tw[k] = (tw[k] * inv_tk) * per_expert_scale[e];
    }
}

/* ==================== GPU-Resident 4-Way Set-Associative MoE ExpertCachePool ==================== */

/* 1-thread microsecond 4-way LRU resolver: maps top_idx[0..top_k) to VRAM cache slots (or -1 on conflict).
 * Uses monotonic 32-bit LRU timestamps (`lru_state[0]` = global clock, `lru_state[1 + slot]` = last_used_tick). */
__global__ __launch_bounds__(256, 2) void ck_moe_cache_resolve(
    const uint32_t* __restrict__ top_idx,
    uint32_t* __restrict__ cache_tags,
    uint32_t* __restrict__ lru_state,
    int32_t* __restrict__ slot_map,
    uint32_t* __restrict__ need_fill,
    uint64_t* __restrict__ cache_stats,
    uint32_t top_k,
    uint32_t num_slots
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || top_k > 16u) return;
    uint32_t num_sets = num_slots >> 2;
    if (num_sets == 0u) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            slot_map[k] = -1;
            need_fill[k] = 0u;
        }
        if (cache_stats) cache_stats[1] += (uint64_t)top_k;
        return;
    }
    int32_t claimed[16];
    uint32_t n_claimed = 0u;
    uint64_t local_hits = 0ull, local_misses = 0ull;
    uint32_t tick = lru_state[0] + 1u;
    /* Pass 1: resolve all hits first and refresh their LRU timestamps */
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t eid = top_idx[k];
        uint32_t base = (eid % num_sets) << 2;
        int32_t hit = -1;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (cache_tags[base + w] == eid) {
                hit = (int32_t)(base + w);
                break;
            }
        }
        slot_map[k] = hit;
        need_fill[k] = 0u;
        if (hit >= 0) {
            local_hits++;
            lru_state[1u + (uint32_t)hit] = tick++;
            if (n_claimed < 16u) claimed[n_claimed++] = hit;
        } else {
            local_misses++;
        }
    }
    if (cache_stats) {
        cache_stats[0] += local_hits;
        cache_stats[1] += local_misses;
    }
    /* Pass 2: evict true Least-Recently-Used unclaimed way in each 4-way set */
    for (uint32_t k = 0u; k < top_k; ++k) {
        if (slot_map[k] >= 0) continue;
        uint32_t eid = top_idx[k];
        uint32_t base = (eid % num_sets) << 2;
        int32_t victim = -1;
        uint32_t oldest_tick = 0xFFFFFFFFu;
        for (uint32_t w = 0u; w < 4u; ++w) {
            uint32_t cand = base + w;
            bool busy = false;
            for (uint32_t c = 0u; c < n_claimed; ++c) {
                if (claimed[c] == (int32_t)cand) { busy = true; break; }
            }
            if (busy) continue;
            uint32_t cand_tick = (cache_tags[cand] == 0xFFFFFFFFu) ? 0u : lru_state[1u + cand];
            if (victim < 0 || cand_tick < oldest_tick) {
                victim = (int32_t)cand;
                oldest_tick = cand_tick;
            }
        }
        if (victim >= 0) {
            cache_tags[victim] = eid;
            lru_state[1u + (uint32_t)victim] = tick++;
            slot_map[k] = victim;
            need_fill[k] = 1u;
            if (n_claimed < 16u) claimed[n_claimed++] = victim;
        }
    }
    lru_state[0] = tick;
}

/* SM-parallel alignment-safe generic byte-level fill from Pinned-RAM host expert into VRAM cache slot (no-op on hit).
 * Works uniformly for W4, W8, FP8, NVFP4, and scale-less GGML (Q4_K/Q6_K/Q8_0/IQ4_XS/MXFP4/etc.). */
__global__ __launch_bounds__(256, 2) void ck_moe_cache_fill_bytes(
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    const uint32_t* __restrict__ need_fill,
    const uint8_t* __restrict__ host_gu_w,
    const uint8_t* __restrict__ host_gu_s,
    const uint8_t* __restrict__ host_dn_w,
    const uint8_t* __restrict__ host_dn_s,
    uint8_t* __restrict__ vram_gu_w,
    uint8_t* __restrict__ vram_gu_s,
    uint8_t* __restrict__ vram_dn_w,
    uint8_t* __restrict__ vram_dn_s,
    size_t gu_w_bytes,
    size_t gu_s_bytes,
    size_t dn_w_bytes,
    size_t dn_s_bytes
) {
    uint32_t k = blockIdx.y;
    if (!need_fill[k]) return;
    int32_t slot = slot_map[k];
    if (slot < 0) return;
    uint32_t eid = top_idx[k];

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    const uint8_t* s_gu_b = host_gu_w + (size_t)eid * gu_w_bytes;
    uint8_t* d_gu_b = vram_gu_w + (size_t)slot * gu_w_bytes;
    if ((((uintptr_t)s_gu_b | (uintptr_t)d_gu_b) & 15u) == 0u) {
        const uint4* src_gu = reinterpret_cast<const uint4*>(s_gu_b);
        uint4* dst_gu = reinterpret_cast<uint4*>(d_gu_b);
        size_t gu_n4 = gu_w_bytes >> 4;
        for (size_t i = tid; i < gu_n4; i += stride) dst_gu[i] = __ldg(&src_gu[i]);
        for (size_t i = (gu_n4 << 4) + tid; i < gu_w_bytes; i += stride) d_gu_b[i] = __ldg(&s_gu_b[i]);
    } else {
        for (size_t i = tid; i < gu_w_bytes; i += stride) d_gu_b[i] = __ldg(&s_gu_b[i]);
    }

    const uint8_t* s_dn_b = host_dn_w + (size_t)eid * dn_w_bytes;
    uint8_t* d_dn_b = vram_dn_w + (size_t)slot * dn_w_bytes;
    if ((((uintptr_t)s_dn_b | (uintptr_t)d_dn_b) & 15u) == 0u) {
        const uint4* src_dn = reinterpret_cast<const uint4*>(s_dn_b);
        uint4* dst_dn = reinterpret_cast<uint4*>(d_dn_b);
        size_t dn_n4 = dn_w_bytes >> 4;
        for (size_t i = tid; i < dn_n4; i += stride) dst_dn[i] = __ldg(&src_dn[i]);
        for (size_t i = (dn_n4 << 4) + tid; i < dn_w_bytes; i += stride) d_dn_b[i] = __ldg(&s_dn_b[i]);
    } else {
        for (size_t i = tid; i < dn_w_bytes; i += stride) d_dn_b[i] = __ldg(&s_dn_b[i]);
    }

    if (gu_s_bytes > 0u && host_gu_s && vram_gu_s) {
        const uint8_t* s_gs = host_gu_s + (size_t)eid * gu_s_bytes;
        uint8_t* d_gs = vram_gu_s + (size_t)slot * gu_s_bytes;
        if ((((uintptr_t)s_gs | (uintptr_t)d_gs) & 15u) == 0u) {
            const uint4* src_gs4 = reinterpret_cast<const uint4*>(s_gs);
            uint4* dst_gs4 = reinterpret_cast<uint4*>(d_gs);
            size_t gs_n4 = gu_s_bytes >> 4;
            for (size_t i = tid; i < gs_n4; i += stride) dst_gs4[i] = __ldg(&src_gs4[i]);
            for (size_t i = (gs_n4 << 4) + tid; i < gu_s_bytes; i += stride) d_gs[i] = __ldg(&s_gs[i]);
        } else {
            for (size_t i = tid; i < gu_s_bytes; i += stride) d_gs[i] = __ldg(&s_gs[i]);
        }
    }

    if (dn_s_bytes > 0u && host_dn_s && vram_dn_s) {
        const uint8_t* s_ds = host_dn_s + (size_t)eid * dn_s_bytes;
        uint8_t* d_ds = vram_dn_s + (size_t)slot * dn_s_bytes;
        if ((((uintptr_t)s_ds | (uintptr_t)d_ds) & 15u) == 0u) {
            const uint4* src_ds4 = reinterpret_cast<const uint4*>(s_ds);
            uint4* dst_ds4 = reinterpret_cast<uint4*>(d_ds);
            size_t ds_n4 = dn_s_bytes >> 4;
            for (size_t i = tid; i < ds_n4; i += stride) dst_ds4[i] = __ldg(&src_ds4[i]);
            for (size_t i = (ds_n4 << 4) + tid; i < dn_s_bytes; i += stride) d_ds[i] = __ldg(&s_ds[i]);
        } else {
            for (size_t i = tid; i < dn_s_bytes; i += stride) d_ds[i] = __ldg(&s_ds[i]);
        }
    }
}

/* SM-parallel alignment-safe fill from Pinned-RAM host expert into VRAM cache slot (no-op on hit) */
__global__ __launch_bounds__(256, 2) void ck_moe_cache_fill_w4(
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    const uint32_t* __restrict__ need_fill,
    const uint8_t* __restrict__ host_gu_w,
    const __half* __restrict__ host_gu_s,
    const uint8_t* __restrict__ host_dn_w,
    const __half* __restrict__ host_dn_s,
    uint8_t* __restrict__ vram_gu_w,
    __half* __restrict__ vram_gu_s,
    uint8_t* __restrict__ vram_dn_w,
    __half* __restrict__ vram_dn_s,
    size_t gu_w_per_exp,
    size_t gu_s_per_exp,
    size_t dn_w_per_exp,
    size_t dn_s_per_exp
) {
    uint32_t k = blockIdx.y;
    if (!need_fill[k]) return;
    int32_t slot = slot_map[k];
    if (slot < 0) return;
    uint32_t eid = top_idx[k];

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    const uint8_t* s_gu_b = host_gu_w + (size_t)eid * gu_w_per_exp;
    uint8_t* d_gu_b = vram_gu_w + (size_t)slot * gu_w_per_exp;
    if ((((uintptr_t)s_gu_b | (uintptr_t)d_gu_b) & 15u) == 0u) {
        const uint4* src_gu = reinterpret_cast<const uint4*>(s_gu_b);
        uint4* dst_gu = reinterpret_cast<uint4*>(d_gu_b);
        size_t gu_n4 = gu_w_per_exp >> 4;
        for (size_t i = tid; i < gu_n4; i += stride) dst_gu[i] = __ldg(&src_gu[i]);
        for (size_t i = (gu_n4 << 4) + tid; i < gu_w_per_exp; i += stride) d_gu_b[i] = __ldg(&s_gu_b[i]);
    } else {
        for (size_t i = tid; i < gu_w_per_exp; i += stride) d_gu_b[i] = __ldg(&s_gu_b[i]);
    }

    const uint8_t* s_dn_b = host_dn_w + (size_t)eid * dn_w_per_exp;
    uint8_t* d_dn_b = vram_dn_w + (size_t)slot * dn_w_per_exp;
    if ((((uintptr_t)s_dn_b | (uintptr_t)d_dn_b) & 15u) == 0u) {
        const uint4* src_dn = reinterpret_cast<const uint4*>(s_dn_b);
        uint4* dst_dn = reinterpret_cast<uint4*>(d_dn_b);
        size_t dn_n4 = dn_w_per_exp >> 4;
        for (size_t i = tid; i < dn_n4; i += stride) dst_dn[i] = __ldg(&src_dn[i]);
        for (size_t i = (dn_n4 << 4) + tid; i < dn_w_per_exp; i += stride) d_dn_b[i] = __ldg(&s_dn_b[i]);
    } else {
        for (size_t i = tid; i < dn_w_per_exp; i += stride) d_dn_b[i] = __ldg(&s_dn_b[i]);
    }

    const __half* src_gs = host_gu_s + (size_t)eid * gu_s_per_exp;
    __half* dst_gs = vram_gu_s + (size_t)slot * gu_s_per_exp;
    for (size_t i = tid; i < gu_s_per_exp; i += stride) dst_gs[i] = __ldg(&src_gs[i]);

    const __half* src_ds = host_dn_s + (size_t)eid * dn_s_per_exp;
    __half* dst_ds = vram_dn_s + (size_t)slot * dn_s_per_exp;
    for (size_t i = tid; i < dn_s_per_exp; i += stride) dst_ds[i] = __ldg(&src_ds[i]);
}

/* Cached MoE Gate+Up W4 __dp4a: reads from VRAM cache slot if >= 0, else Host Pinned-RAM fallback */
__global__ __launch_bounds__(64, 8) void ck_moe_gate_up_w4_cached_dp4a(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint8_t* __restrict__ Vram_W,
    const __half* __restrict__ Vram_S,
    const uint8_t* __restrict__ Host_W,
    const __half* __restrict__ Host_S,
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t gpr,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t k_slot = blockIdx.y;
    int32_t slot = slot_map[k_slot];
    uint32_t idx_sel = (slot >= 0) ? (uint32_t)slot : ((slot <= -2) ? (uint32_t)(-(slot + 2)) : top_idx[k_slot]);
    const uint8_t* W_base = (slot >= 0) ? Vram_W : Host_W;
    const __half* S_base = (slot >= 0) ? Vram_S : Host_S;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 4u + warp * 2u;
    if (r0 >= mi) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < mi);

    size_t packed_row = (size_t)(in_dim >> 1);
    size_t exp_w_off = (size_t)idx_sel * (size_t)(2u * mi) * packed_row;
    size_t exp_s_off = (size_t)idx_sel * (size_t)(2u * mi) * gpr;
    const uint32_t* Wg0 = reinterpret_cast<const uint32_t*>(W_base + exp_w_off + (size_t)r0 * packed_row);
    const uint32_t* Wu0 = reinterpret_cast<const uint32_t*>(W_base + exp_w_off + (size_t)(mi + r0) * packed_row);
    const __half* Sg0 = S_base + exp_s_off + (size_t)r0 * gpr;
    const __half* Su0 = S_base + exp_s_off + (size_t)(mi + r0) * gpr;
    const uint32_t* Wg1 = has1 ? (Wg0 + (in_dim >> 3)) : Wg0;
    const uint32_t* Wu1 = has1 ? (Wu0 + (in_dim >> 3)) : Wu0;
    const __half* Sg1 = has1 ? (Sg0 + gpr) : Sg0;
    const __half* Su1 = has1 ? (Su0 + gpr) : Su0;
    const int2* Xq2 = reinterpret_cast<const int2*>(Xq);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint32_t k = 0u; k < in_dim; k += 256u) {
        uint32_t elem = k + (lane << 3);
        uint32_t gidx = elem >> 6;
        uint32_t widx = elem >> 3;
        int2 xv = __ldg(&Xq2[widx]);
        float xs = __ldg(&Xs[gidx]);
        g0 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wg0[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Sg0[gidx])), g0);
        u0 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wu0[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Su0[gidx])), u0);
        if (has1) {
            g1 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wg1[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Sg1[gidx])), g1);
            u1 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wu1[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Su1[gidx])), u1);
        }
    }
    g0 = cg_warp_sum(g0);
    u0 = cg_warp_sum(u0);
    if (has1) { g1 = cg_warp_sum(g1); u1 = cg_warp_sum(u1); }
    if (lane == 0u) {
        Out[(size_t)k_slot * mi + r0] = cg_moe_act_mul(g0, u0, act_kind, swiglu_limit);
        if (has1) Out[(size_t)k_slot * mi + r1] = cg_moe_act_mul(g1, u1, act_kind, swiglu_limit);
    }
}

/* Cached MoE Down + Weighted Reduce W4 __dp4a */
__global__ __launch_bounds__(128, 6) void ck_moe_down_reduce_w4_cached_dp4a(
    const int8_t* __restrict__ Xq_all,
    const float* __restrict__ Xs_all,
    const uint8_t* __restrict__ Vram_W,
    const __half* __restrict__ Vram_S,
    const uint8_t* __restrict__ Host_W,
    const __half* __restrict__ Host_S,
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gpr,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp * 2u;
    if (r0 >= out_dim) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < out_dim);
    size_t packed_row = (size_t)(in_dim >> 1);
    uint32_t n_grp = in_dim >> 6;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        int32_t slot = slot_map[ks];
        uint32_t idx_sel = (slot >= 0) ? (uint32_t)slot : ((slot <= -2) ? (uint32_t)(-(slot + 2)) : top_idx[ks]);
        const uint8_t* W_base = (slot >= 0) ? Vram_W : Host_W;
        const __half* S_base = (slot >= 0) ? Vram_S : Host_S;
        float ew = top_w[ks];
        const int2* Xq2 = reinterpret_cast<const int2*>(Xq_all + (size_t)ks * in_dim);
        const float* Xs = Xs_all + (size_t)ks * n_grp;
        size_t exp_w = (size_t)idx_sel * out_dim * packed_row;
        size_t exp_s = (size_t)idx_sel * out_dim * gpr;
        const uint32_t* W0 = reinterpret_cast<const uint32_t*>(W_base + exp_w + (size_t)r0 * packed_row);
        const uint32_t* W1 = has1 ? (W0 + (in_dim >> 3)) : W0;
        const __half* S0 = S_base + exp_s + (size_t)r0 * gpr;
        const __half* S1 = has1 ? (S0 + gpr) : S0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t k = 0u; k < in_dim; k += 256u) {
            uint32_t elem = k + (lane << 3);
            if (elem < in_dim) {
                uint32_t gidx = elem >> 6;
                uint32_t widx = elem >> 3;
                int2 xv = __ldg(&Xq2[widx]);
                float xs = __ldg(&Xs[gidx]);
                acc0 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&W0[widx]), xv.x, xv.y), xs * __half2float(__ldg(&S0[gidx])), acc0);
                if (has1) {
                    acc1 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&W1[widx]), xv.x, xv.y), xs * __half2float(__ldg(&S1[gidx])), acc1);
                }
            }
        }
        sum0 = fmaf(acc0, ew, sum0);
        if (has1) sum1 = fmaf(acc1, ew, sum1);
    }
    sum0 = cg_warp_sum(sum0);
    if (has1) sum1 = cg_warp_sum(sum1);
    if (lane == 0u) {
        Out[r0] = sum0;
        if (has1) Out[r1] = sum1;
    }
}

/* Blackwell-tuned MoE Gate+Up W4 x Q8_1 __dp4a fused activation (in_dim % 256 == 0, gs == 64) */
__global__ __launch_bounds__(64, 8) void ck_moe_gate_up_w4_dp4a(
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint8_t* __restrict__ W_all,
    const __half* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t gpr,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t k_slot = blockIdx.y;
    uint32_t eid = top_idx[k_slot];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 4u + warp * 2u;
    if (r0 >= mi) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < mi);

    size_t packed_row = (size_t)(in_dim >> 1);
    size_t exp_w_off = (size_t)eid * (size_t)(2u * mi) * packed_row;
    size_t exp_s_off = (size_t)eid * (size_t)(2u * mi) * gpr;
    const uint32_t* Wg0 = reinterpret_cast<const uint32_t*>(W_all + exp_w_off + (size_t)r0 * packed_row);
    const uint32_t* Wu0 = reinterpret_cast<const uint32_t*>(W_all + exp_w_off + (size_t)(mi + r0) * packed_row);
    const __half* Sg0 = S_all + exp_s_off + (size_t)r0 * gpr;
    const __half* Su0 = S_all + exp_s_off + (size_t)(mi + r0) * gpr;
    const uint32_t* Wg1 = has1 ? (Wg0 + (in_dim >> 3)) : Wg0;
    const uint32_t* Wu1 = has1 ? (Wu0 + (in_dim >> 3)) : Wu0;
    const __half* Sg1 = has1 ? (Sg0 + gpr) : Sg0;
    const __half* Su1 = has1 ? (Su0 + gpr) : Su0;
    const int2* Xq2 = reinterpret_cast<const int2*>(Xq);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint32_t k = 0u; k < in_dim; k += 256u) {
        uint32_t elem = k + (lane << 3);
        uint32_t gidx = elem >> 6;
        uint32_t widx = elem >> 3;
        int2 xv = __ldg(&Xq2[widx]);
        float xs = __ldg(&Xs[gidx]);
        g0 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wg0[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Sg0[gidx])), g0);
        u0 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wu0[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Su0[gidx])), u0);
        if (has1) {
            g1 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wg1[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Sg1[gidx])), g1);
            u1 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&Wu1[widx]), xv.x, xv.y), xs * __half2float(__ldg(&Su1[gidx])), u1);
        }
    }
    g0 = cg_warp_sum(g0);
    u0 = cg_warp_sum(u0);
    if (has1) { g1 = cg_warp_sum(g1); u1 = cg_warp_sum(u1); }
    if (lane == 0u) {
        Out[(size_t)k_slot * mi + r0] = cg_moe_act_mul(g0, u0, act_kind, swiglu_limit);
        if (has1) Out[(size_t)k_slot * mi + r1] = cg_moe_act_mul(g1, u1, act_kind, swiglu_limit);
    }
}

/* Blackwell-tuned MoE Down + Weighted Reduce W4 x Q8_1 __dp4a (in_dim % 256 == 0, gs == 64) */
__global__ __launch_bounds__(128, 6) void ck_moe_down_reduce_w4_dp4a(
    const int8_t* __restrict__ Xq_all,
    const float* __restrict__ Xs_all,
    const uint8_t* __restrict__ W_all,
    const __half* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gpr,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp * 2u;
    if (r0 >= out_dim) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < out_dim);
    size_t packed_row = (size_t)(in_dim >> 1);
    uint32_t n_grp = in_dim >> 6;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        uint32_t eid = top_idx[ks];
        float ew = top_w[ks];
        const int2* Xq2 = reinterpret_cast<const int2*>(Xq_all + (size_t)ks * in_dim);
        const float* Xs = Xs_all + (size_t)ks * n_grp;
        size_t exp_w = (size_t)eid * out_dim * packed_row;
        size_t exp_s = (size_t)eid * out_dim * gpr;
        const uint32_t* W0 = reinterpret_cast<const uint32_t*>(W_all + exp_w + (size_t)r0 * packed_row);
        const uint32_t* W1 = has1 ? (W0 + (in_dim >> 3)) : W0;
        const __half* S0 = S_all + exp_s + (size_t)r0 * gpr;
        const __half* S1 = has1 ? (S0 + gpr) : S0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t k = 0u; k < in_dim; k += 256u) {
            uint32_t elem = k + (lane << 3);
            if (elem < in_dim) {
                uint32_t gidx = elem >> 6;
                uint32_t widx = elem >> 3;
                int2 xv = __ldg(&Xq2[widx]);
                float xs = __ldg(&Xs[gidx]);
                acc0 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&W0[widx]), xv.x, xv.y), xs * __half2float(__ldg(&S0[gidx])), acc0);
                if (has1) {
                    acc1 = fmaf((float)cg_dot8_w4_dp4a(__ldg(&W1[widx]), xv.x, xv.y), xs * __half2float(__ldg(&S1[gidx])), acc1);
                }
            }
        }
        sum0 = fmaf(acc0, ew, sum0);
        if (has1) sum1 = fmaf(acc1, ew, sum1);
    }
    sum0 = cg_warp_sum(sum0);
    if (has1) sum1 = cg_warp_sum(sum1);
    if (lane == 0u) {
        Out[r0] = sum0;
        if (has1) Out[r1] = sum1;
    }
}

/* MoE Gate+Up W4 fused activation: Grid=(ceil(mi/4), top_k), Block=(64) -> 2 warps, 2 rows/warp = 4 rows/block.
 * Seamlessly reads from VRAM OR cudaHostAllocMapped Pinned RAM (active-only zero-copy PCIe offload!). */
__global__ __launch_bounds__(64, 8) void ck_moe_gate_up_w4(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_all,
    const __half* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t gpr,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t k_slot = blockIdx.y;
    uint32_t eid = top_idx[k_slot];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 4u + warp * 2u;
    if (r0 >= mi) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < mi);

    size_t packed_row = ((size_t)in_dim + 1u) >> 1;
    size_t exp_w_off = (size_t)eid * (size_t)(2u * mi) * packed_row;
    size_t exp_s_off = (size_t)eid * (size_t)(2u * mi) * gpr;
    const uint8_t* Wg0 = W_all + exp_w_off + (size_t)r0 * packed_row;
    const uint8_t* Wu0 = W_all + exp_w_off + (size_t)(mi + r0) * packed_row;
    const __half* Sg0 = S_all + exp_s_off + (size_t)r0 * gpr;
    const __half* Su0 = S_all + exp_s_off + (size_t)(mi + r0) * gpr;
    const uint8_t* Wg1 = has1 ? (Wg0 + packed_row) : Wg0;
    const uint8_t* Wu1 = has1 ? (Wu0 + packed_row) : Wu0;
    const __half* Sg1 = has1 ? (Sg0 + gpr) : Sg0;
    const __half* Su1 = has1 ? (Su0 + gpr) : Su0;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    if (group_size == 64u && (in_dim & 1023u) == 0u) {
        const float4* X4 = reinterpret_cast<const float4*>(X);
        const uint4* Wg0_4 = reinterpret_cast<const uint4*>(Wg0);
        const uint4* Wu0_4 = reinterpret_cast<const uint4*>(Wu0);
        const uint4* Wg1_4 = reinterpret_cast<const uint4*>(Wg1);
        const uint4* Wu1_4 = reinterpret_cast<const uint4*>(Wu1);
        for (uint32_t k = 0u; k < in_dim; k += 1024u) {
            uint32_t gidx = (k >> 6) + (lane >> 1);
            uint32_t x4_base = (k >> 2) + (lane << 3);
            float4 x0 = __ldg(&X4[x4_base]), x1 = __ldg(&X4[x4_base + 1u]);
            float4 x2 = __ldg(&X4[x4_base + 2u]), x3 = __ldg(&X4[x4_base + 3u]);
            float4 x4 = __ldg(&X4[x4_base + 4u]), x5 = __ldg(&X4[x4_base + 5u]);
            float4 x6 = __ldg(&X4[x4_base + 6u]), x7 = __ldg(&X4[x4_base + 7u]);
            uint32_t wi = (k >> 5) + lane;
            uint4 qg0 = __ldg(&Wg0_4[wi]);
            g0 += (cg_dot8_w4(qg0.x, x0, x1) + cg_dot8_w4(qg0.y, x2, x3)
                 + cg_dot8_w4(qg0.z, x4, x5) + cg_dot8_w4(qg0.w, x6, x7)) * __half2float(__ldg(&Sg0[gidx]));
            uint4 qu0 = __ldg(&Wu0_4[wi]);
            u0 += (cg_dot8_w4(qu0.x, x0, x1) + cg_dot8_w4(qu0.y, x2, x3)
                 + cg_dot8_w4(qu0.z, x4, x5) + cg_dot8_w4(qu0.w, x6, x7)) * __half2float(__ldg(&Su0[gidx]));
            if (has1) {
                uint4 qg1 = __ldg(&Wg1_4[wi]);
                g1 += (cg_dot8_w4(qg1.x, x0, x1) + cg_dot8_w4(qg1.y, x2, x3)
                     + cg_dot8_w4(qg1.z, x4, x5) + cg_dot8_w4(qg1.w, x6, x7)) * __half2float(__ldg(&Sg1[gidx]));
                uint4 qu1 = __ldg(&Wu1_4[wi]);
                u1 += (cg_dot8_w4(qu1.x, x0, x1) + cg_dot8_w4(qu1.y, x2, x3)
                     + cg_dot8_w4(qu1.z, x4, x5) + cg_dot8_w4(qu1.w, x6, x7)) * __half2float(__ldg(&Su1[gidx]));
            }
        }
    } else if (group_size == 64u && (in_dim & 255u) == 0u) {
        const float4* X4 = reinterpret_cast<const float4*>(X);
        const uint32_t* Wg0_32 = reinterpret_cast<const uint32_t*>(Wg0);
        const uint32_t* Wu0_32 = reinterpret_cast<const uint32_t*>(Wu0);
        const uint32_t* Wg1_32 = reinterpret_cast<const uint32_t*>(Wg1);
        const uint32_t* Wu1_32 = reinterpret_cast<const uint32_t*>(Wu1);
        uint32_t g_sub = lane >> 3;
        uint32_t l_in_g = lane & 7u;
        for (uint32_t k = 0u; k < in_dim; k += 256u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t x4_idx = (k >> 2) + (lane << 1);
            float4 xa = __ldg(&X4[x4_idx]);
            float4 xb = __ldg(&X4[x4_idx + 1u]);
            uint32_t wi = (k >> 3) + (g_sub << 3) + l_in_g;
            g0 += cg_dot8_w4(__ldg(&Wg0_32[wi]), xa, xb) * __half2float(__ldg(&Sg0[gidx]));
            u0 += cg_dot8_w4(__ldg(&Wu0_32[wi]), xa, xb) * __half2float(__ldg(&Su0[gidx]));
            if (has1) {
                g1 += cg_dot8_w4(__ldg(&Wg1_32[wi]), xa, xb) * __half2float(__ldg(&Sg1[gidx]));
                u1 += cg_dot8_w4(__ldg(&Wu1_32[wi]), xa, xb) * __half2float(__ldg(&Su1[gidx]));
            }
        }
    } else {
        for (uint32_t k = lane * 2u; k < in_dim; k += 64u) {
            uint32_t grp0 = k / group_size;
            uint32_t grp1 = (k + 1u < in_dim) ? ((k + 1u) / group_size) : grp0;
            float x0 = X[k];
            float x1 = (k + 1u < in_dim) ? X[k + 1u] : 0.0f;
            uint8_t bg0 = Wg0[k >> 1], bu0 = Wu0[k >> 1];
            g0 += ((float)(int)(bg0 & 0xFu) - 8.0f) * __half2float(Sg0[grp0]) * x0;
            u0 += ((float)(int)(bu0 & 0xFu) - 8.0f) * __half2float(Su0[grp0]) * x0;
            if (k + 1u < in_dim) {
                g0 += ((float)(int)(bg0 >> 4) - 8.0f) * __half2float(Sg0[grp1]) * x1;
                u0 += ((float)(int)(bu0 >> 4) - 8.0f) * __half2float(Su0[grp1]) * x1;
            }
            if (has1) {
                uint8_t bg1 = Wg1[k >> 1], bu1 = Wu1[k >> 1];
                g1 += ((float)(int)(bg1 & 0xFu) - 8.0f) * __half2float(Sg1[grp0]) * x0;
                u1 += ((float)(int)(bu1 & 0xFu) - 8.0f) * __half2float(Su1[grp0]) * x0;
                if (k + 1u < in_dim) {
                    g1 += ((float)(int)(bg1 >> 4) - 8.0f) * __half2float(Sg1[grp1]) * x1;
                    u1 += ((float)(int)(bu1 >> 4) - 8.0f) * __half2float(Su1[grp1]) * x1;
                }
            }
        }
    }
    g0 = cg_warp_sum(g0); u0 = cg_warp_sum(u0);
    if (has1) { g1 = cg_warp_sum(g1); u1 = cg_warp_sum(u1); }
    if (lane == 0u) {
        Out[(size_t)k_slot * mi + r0] = cg_moe_act_mul(g0, u0, act_kind, swiglu_limit);
        if (has1) Out[(size_t)k_slot * mi + r1] = cg_moe_act_mul(g1, u1, act_kind, swiglu_limit);
    }
}

__global__ __launch_bounds__(64, 8) void ck_moe_gate_up_w8(
    const float* __restrict__ X,
    const int8_t* __restrict__ W_all,
    const __half* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    float* __restrict__ Out,
    uint32_t mi,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t gpr,
    uint32_t act_kind,
    float swiglu_limit
) {
    uint32_t k_slot = blockIdx.y;
    uint32_t eid = top_idx[k_slot];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 4u + warp * 2u;
    if (r0 >= mi) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < mi);

    size_t exp_w_off = (size_t)eid * (size_t)(2u * mi) * in_dim;
    size_t exp_s_off = (size_t)eid * (size_t)(2u * mi) * gpr;
    const int8_t* Wg0 = W_all + exp_w_off + (size_t)r0 * in_dim;
    const int8_t* Wu0 = W_all + exp_w_off + (size_t)(mi + r0) * in_dim;
    const __half* Sg0 = S_all + exp_s_off + (size_t)r0 * gpr;
    const __half* Su0 = S_all + exp_s_off + (size_t)(mi + r0) * gpr;
    const int8_t* Wg1 = has1 ? (Wg0 + in_dim) : Wg0;
    const int8_t* Wu1 = has1 ? (Wu0 + in_dim) : Wu0;
    const __half* Sg1 = has1 ? (Sg0 + gpr) : Sg0;
    const __half* Su1 = has1 ? (Su0 + gpr) : Su0;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    if (group_size == 64u && (in_dim & 127u) == 0u) {
        const float4* X4 = reinterpret_cast<const float4*>(X);
        const char4* Wg0_4 = reinterpret_cast<const char4*>(Wg0);
        const char4* Wu0_4 = reinterpret_cast<const char4*>(Wu0);
        const char4* Wg1_4 = reinterpret_cast<const char4*>(Wg1);
        const char4* Wu1_4 = reinterpret_cast<const char4*>(Wu1);
        uint32_t g_sub = lane >> 4;
        for (uint32_t k = 0u; k < in_dim; k += 128u) {
            uint32_t gidx = (k >> 6) + g_sub;
            uint32_t idx4 = (k >> 2) + lane;
            float4 xv = __ldg(&X4[idx4]);
            char4 qg0 = __ldg(&Wg0_4[idx4]), qu0 = __ldg(&Wu0_4[idx4]);
            g0 += ((float)qg0.x * xv.x + (float)qg0.y * xv.y + (float)qg0.z * xv.z + (float)qg0.w * xv.w) * __half2float(__ldg(&Sg0[gidx]));
            u0 += ((float)qu0.x * xv.x + (float)qu0.y * xv.y + (float)qu0.z * xv.z + (float)qu0.w * xv.w) * __half2float(__ldg(&Su0[gidx]));
            if (has1) {
                char4 qg1 = __ldg(&Wg1_4[idx4]), qu1 = __ldg(&Wu1_4[idx4]);
                g1 += ((float)qg1.x * xv.x + (float)qg1.y * xv.y + (float)qg1.z * xv.z + (float)qg1.w * xv.w) * __half2float(__ldg(&Sg1[gidx]));
                u1 += ((float)qu1.x * xv.x + (float)qu1.y * xv.y + (float)qu1.z * xv.z + (float)qu1.w * xv.w) * __half2float(__ldg(&Su1[gidx]));
            }
        }
    } else {
        for (uint32_t k = lane; k < in_dim; k += 32u) {
            uint32_t grp = k / group_size;
            float xv = X[k];
            g0 += (float)Wg0[k] * __half2float(Sg0[grp]) * xv;
            u0 += (float)Wu0[k] * __half2float(Su0[grp]) * xv;
            if (has1) {
                g1 += (float)Wg1[k] * __half2float(Sg1[grp]) * xv;
                u1 += (float)Wu1[k] * __half2float(Su1[grp]) * xv;
            }
        }
    }
    g0 = cg_warp_sum(g0); u0 = cg_warp_sum(u0);
    if (has1) { g1 = cg_warp_sum(g1); u1 = cg_warp_sum(u1); }
    if (lane == 0u) {
        Out[(size_t)k_slot * mi + r0] = cg_moe_act_mul(g0, u0, act_kind, swiglu_limit);
        if (has1) Out[(size_t)k_slot * mi + r1] = cg_moe_act_mul(g1, u1, act_kind, swiglu_limit);
    }
}

/* MoE Down + Weighted Reduce W4: Grid=(ceil(H/8)), Block=(128) -> 4 warps, 2 rows/warp */
__global__ __launch_bounds__(128, 6) void ck_moe_down_reduce_w4(
    const float* __restrict__ Act_all,
    const uint8_t* __restrict__ W_all,
    const __half* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t gpr,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp * 2u;
    if (r0 >= out_dim) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < out_dim);
    size_t packed_row = ((size_t)in_dim + 1u) >> 1;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        uint32_t eid = top_idx[ks];
        float ew = top_w[ks];
        const float* X = Act_all + (size_t)ks * in_dim;
        size_t exp_w = (size_t)eid * out_dim * packed_row;
        size_t exp_s = (size_t)eid * out_dim * gpr;
        const uint8_t* W0 = W_all + exp_w + (size_t)r0 * packed_row;
        const uint8_t* W1 = has1 ? (W0 + packed_row) : W0;
        const __half* S0 = S_all + exp_s + (size_t)r0 * gpr;
        const __half* S1 = has1 ? (S0 + gpr) : S0;

        float acc0 = 0.0f, acc1 = 0.0f;
        if (group_size == 64u && (in_dim & 63u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            const uint32_t* W0_32 = reinterpret_cast<const uint32_t*>(W0);
            const uint32_t* W1_32 = reinterpret_cast<const uint32_t*>(W1);
            for (uint32_t k = 0u; k < in_dim; k += 256u) {
                uint32_t elem = k + (lane << 3);
                if (elem < in_dim) {
                    uint32_t gidx = elem >> 6;
                    uint32_t x4_idx = elem >> 2;
                    uint32_t w_idx = elem >> 3;
                    float4 xa = __ldg(&X4[x4_idx]);
                    float4 xb = __ldg(&X4[x4_idx + 1u]);
                    acc0 += cg_dot8_w4(__ldg(&W0_32[w_idx]), xa, xb) * __half2float(__ldg(&S0[gidx]));
                    if (has1) {
                        acc1 += cg_dot8_w4(__ldg(&W1_32[w_idx]), xa, xb) * __half2float(__ldg(&S1[gidx]));
                    }
                }
            }
        } else {
            for (uint32_t k = lane * 2u; k < in_dim; k += 64u) {
                uint32_t g0 = k / group_size;
                uint32_t g1 = (k + 1u < in_dim) ? ((k + 1u) / group_size) : g0;
                float x0 = X[k];
                float x1 = (k + 1u < in_dim) ? X[k + 1u] : 0.0f;
                uint8_t b0 = __ldg(&W0[k >> 1]);
                acc0 += ((float)(int)(b0 & 0xFu) - 8.0f) * __half2float(__ldg(&S0[g0])) * x0;
                if (k + 1u < in_dim) acc0 += ((float)(int)(b0 >> 4) - 8.0f) * __half2float(__ldg(&S0[g1])) * x1;
                if (has1) {
                    uint8_t b1 = __ldg(&W1[k >> 1]);
                    acc1 += ((float)(int)(b1 & 0xFu) - 8.0f) * __half2float(__ldg(&S1[g0])) * x0;
                    if (k + 1u < in_dim) acc1 += ((float)(int)(b1 >> 4) - 8.0f) * __half2float(__ldg(&S1[g1])) * x1;
                }
            }
        }
        sum0 += acc0 * ew;
        if (has1) sum1 += acc1 * ew;
    }
    sum0 = cg_warp_sum(sum0);
    if (has1) sum1 = cg_warp_sum(sum1);
    if (lane == 0u) {
        Out[r0] = sum0;
        if (has1) Out[r1] = sum1;
    }
}

__global__ __launch_bounds__(128, 6) void ck_moe_down_reduce_w8(
    const float* __restrict__ Act_all,
    const int8_t* __restrict__ W_all,
    const __half* __restrict__ S_all,
    const uint32_t* __restrict__ top_idx,
    const float* __restrict__ top_w,
    float* __restrict__ Out,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    uint32_t gpr,
    uint32_t top_k
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp * 2u;
    if (r0 >= out_dim) return;
    uint32_t r1 = r0 + 1u;
    bool has1 = (r1 < out_dim);

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ks = 0u; ks < top_k; ++ks) {
        uint32_t eid = top_idx[ks];
        float ew = top_w[ks];
        const float* X = Act_all + (size_t)ks * in_dim;
        size_t exp_w = (size_t)eid * out_dim * in_dim;
        size_t exp_s = (size_t)eid * out_dim * gpr;
        const int8_t* W0 = W_all + exp_w + (size_t)r0 * in_dim;
        const int8_t* W1 = has1 ? (W0 + in_dim) : W0;
        const __half* S0 = S_all + exp_s + (size_t)r0 * gpr;
        const __half* S1 = has1 ? (S0 + gpr) : S0;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (group_size == 64u && (in_dim & 63u) == 0u) {
            const float4* X4 = reinterpret_cast<const float4*>(X);
            const char4* W0_4 = reinterpret_cast<const char4*>(W0);
            const char4* W1_4 = reinterpret_cast<const char4*>(W1);
            for (uint32_t k = 0u; k < in_dim; k += 128u) {
                uint32_t elem = k + (lane << 2);
                if (elem < in_dim) {
                    uint32_t gidx = elem >> 6;
                    uint32_t idx4 = elem >> 2;
                    float4 xv = __ldg(&X4[idx4]);
                    char4 q0 = __ldg(&W0_4[idx4]);
                    acc0 += ((float)q0.x * xv.x + (float)q0.y * xv.y + (float)q0.z * xv.z + (float)q0.w * xv.w) * __half2float(__ldg(&S0[gidx]));
                    if (has1) {
                        char4 q1 = __ldg(&W1_4[idx4]);
                        acc1 += ((float)q1.x * xv.x + (float)q1.y * xv.y + (float)q1.z * xv.z + (float)q1.w * xv.w) * __half2float(__ldg(&S1[gidx]));
                    }
                }
            }
        } else {
            for (uint32_t k = lane; k < in_dim; k += 32u) {
                uint32_t grp = k / group_size;
                float xv = X[k];
                acc0 += (float)__ldg(&W0[k]) * __half2float(__ldg(&S0[grp])) * xv;
                if (has1) acc1 += (float)__ldg(&W1[k]) * __half2float(__ldg(&S1[grp])) * xv;
            }
        }
        sum0 += acc0 * ew;
        if (has1) sum1 += acc1 * ew;
    }
    sum0 = cg_warp_sum(sum0);
    if (has1) sum1 = cg_warp_sum(sum1);
    if (lane == 0u) {
        Out[r0] = sum0;
        if (has1) Out[r1] = sum1;
    }
}

__global__ __launch_bounds__(256, 2) void ck_gemma4_moe_combine_residual(
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ post_norm_1,
    const float* __restrict__ post_norm_2,
    const float* __restrict__ mlp_post_norm,
    float* __restrict__ x,
    uint32_t n,
    float eps,
    float layer_scalar
) {
    size_t off = (size_t)blockIdx.x * n;
    const float* h1b = h1 + off;
    const float* h2b = h2 + off;
    float* xb = x + off;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float s1[8], s2[8], s3[8];
    float ss1 = 0.0f, ss2 = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float a = h1b[i], b = h2b[i];
        ss1 += a * a;
        ss2 += b * b;
    }
    ss1 = cg_warp_sum(ss1); ss2 = cg_warp_sum(ss2);
    if (lane == 0u) { s1[warp] = ss1; s2[warp] = ss2; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t nw = blockDim.x >> 5;
        float t1 = cg_warp_sum((lane < nw) ? s1[lane] : 0.0f);
        float t2 = cg_warp_sum((lane < nw) ? s2[lane] : 0.0f);
        if (lane == 0u) {
            s1[0] = rsqrtf(t1 / (float)n + eps);
            s2[0] = rsqrtf(t2 / (float)n + eps);
        }
    }
    __syncthreads();
    float inv1 = s1[0], inv2 = s2[0];
    float ss3 = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float c = h1b[i] * inv1 * post_norm_1[i] + h2b[i] * inv2 * post_norm_2[i];
        ss3 += c * c;
    }
    ss3 = cg_warp_sum(ss3);
    if (lane == 0u) s3[warp] = ss3;
    __syncthreads();
    if (warp == 0u) {
        uint32_t nw = blockDim.x >> 5;
        float t3 = cg_warp_sum((lane < nw) ? s3[lane] : 0.0f);
        if (lane == 0u) s3[0] = rsqrtf(t3 / (float)n + eps);
    }
    __syncthreads();
    float inv3 = s3[0];
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float c = h1b[i] * inv1 * post_norm_1[i] + h2b[i] * inv2 * post_norm_2[i];
        xb[i] = (xb[i] + c * inv3 * mlp_post_norm[i]) * layer_scalar;
    }
}

__global__ __launch_bounds__(256, 2) void ck_softcap_f32(float* __restrict__ X, uint32_t n, float cap) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = cap * cg_safe_tanh(X[i] / cap);
}

__global__ __launch_bounds__(256, 2) void ck_argmax_stage1(
    const float* __restrict__ logits,
    float* __restrict__ part_v,
    uint32_t* __restrict__ part_i,
    uint32_t n
) {
    __shared__ float best_v[8];
    __shared__ uint32_t best_i[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t stride = gridDim.x * blockDim.x;
    float my_v = -1e38f;
    uint32_t my_i = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = __ldg(&logits[i]);
        if (v > my_v) { my_v = v; my_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, my_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, my_i, off);
        if (ov > my_v) { my_v = ov; my_i = oi; }
    }
    if (lane == 0u) { best_v[warp] = my_v; best_i[warp] = my_i; }
    __syncthreads();
    if (tid == 0u) {
        float fv = best_v[0];
        uint32_t fi = best_i[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (best_v[w] > fv) { fv = best_v[w]; fi = best_i[w]; }
        }
        part_v[blockIdx.x] = fv;
        part_i[blockIdx.x] = fi;
    }
}

__global__ __launch_bounds__(256, 2) void ck_argmax_stage2(
    const float* __restrict__ part_v,
    const uint32_t* __restrict__ part_i,
    uint32_t* __restrict__ out_idx,
    uint32_t num_parts
) {
    uint32_t lane = threadIdx.x;
    float my_v = -1e38f;
    uint32_t my_i = 0u;
    for (uint32_t p = lane; p < num_parts; p += 32u) {
        float v = part_v[p];
        if (v > my_v) { my_v = v; my_i = part_i[p]; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, my_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, my_i, off);
        if (ov > my_v) { my_v = ov; my_i = oi; }
    }
    if (lane == 0u) out_idx[0] = my_i;
}

__global__ __launch_bounds__(256, 2) void ck_argmax_f32(const float* __restrict__ logits, uint32_t* __restrict__ out_idx, uint32_t n) {
    __shared__ float best_v[8];
    __shared__ uint32_t best_i[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    float my_v = -1e38f;
    uint32_t my_i = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > my_v) { my_v = v; my_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, my_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, my_i, off);
        if (ov > my_v) { my_v = ov; my_i = oi; }
    }
    if (lane == 0u) { best_v[warp] = my_v; best_i[warp] = my_i; }
    __syncthreads();
    if (tid == 0u) {
        float fv = best_v[0];
        uint32_t fi = best_i[0];
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 1u; w < nw; ++w) {
            if (best_v[w] > fv) { fv = best_v[w]; fi = best_i[w]; }
        }
        out_idx[0] = fi;
    }
}


#include "cuda_moe_general.cuh"

#endif /* PRISM_HAL_CUDA_MOE_CUH */
