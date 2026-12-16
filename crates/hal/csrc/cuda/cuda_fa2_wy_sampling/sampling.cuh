#pragma once
#ifndef PRISM_HAL_CUDA_SAMPLING_CUH
#define PRISM_HAL_CUDA_SAMPLING_CUH

#define CG_SAMPLE_NUM_TGS 64u
#define CG_SAMPLE_TG_SIZE 256u

typedef struct CgSampleParams {
    uint64_t rng_seed;
    uint32_t vocab_size;
    float temperature;
    float top_p;
    float min_p;
    uint32_t top_k;
    float repetition_penalty;
    float frequency_penalty;
    uint32_t history_len;
    uint32_t vocab_bitmask_words;
    uint32_t _pad;
} CgSampleParams;

__device__ __forceinline__ bool cg_sample_is_better(
    float v1, uint32_t i1, bool ok1, float v2, uint32_t i2, bool ok2
) {
    if (!ok1) return false;
    if (!ok2) return true;
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

__device__ __forceinline__ float cg_xorshift64_star_unit(uint64_t seed) {
    uint64_t s = (seed == 0ULL) ? 1ULL : seed;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (float)((s * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

__device__ __forceinline__ void cg_sample_build_bloom(
    const uint32_t* __restrict__ hist, uint32_t hlen, uint32_t vocab,
    uint32_t* s_bloom, uint32_t tid, uint32_t tgs
) {
    s_bloom[tid] = 0u;
    __syncthreads();
    for (uint32_t h = tid; h < hlen; h += tgs) {
        uint32_t tok = hist[h];
        if (tok < vocab) {
            uint32_t h1 = (tok * 2654435761u) >> 19;
            uint32_t h2 = ((tok ^ (tok >> 11)) * 2246822519u) >> 19;
            atomicOr(&s_bloom[h1 >> 5], 1u << (h1 & 31u));
            atomicOr(&s_bloom[h2 >> 5], 1u << (h2 & 31u));
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool cg_sample_init_penalties(
    CgSampleParams p, const uint32_t* __restrict__ hist, uint32_t* s_bloom,
    uint32_t tid, uint32_t tgs, bool* out_rep, bool* out_freq
) {
    bool apply_rep = (p.history_len > 0u) && isfinite(p.repetition_penalty) &&
        (p.repetition_penalty > 0.0f) && (fabsf(p.repetition_penalty - 1.0f) > 1e-4f);
    bool apply_freq = (p.history_len > 0u) && isfinite(p.frequency_penalty) &&
        (fabsf(p.frequency_penalty) > 1e-4f);
    *out_rep = apply_rep;
    *out_freq = apply_freq;
    bool apply_pen = apply_rep || apply_freq;
    if (apply_pen) cg_sample_build_bloom(hist, p.history_len, p.vocab_size, s_bloom, tid, tgs);
    return apply_pen;
}

__device__ __forceinline__ bool cg_sample_eval_logit(
    uint32_t idx, const float* __restrict__ logits, const uint32_t* __restrict__ hist,
    const uint32_t* __restrict__ mask, const uint32_t* s_bloom,
    bool apply_pen, bool apply_rep, bool apply_freq,
    float inv_t, bool scale_temp, CgSampleParams p, float* out_val
) {
    if (p.vocab_bitmask_words > 0u) {
        uint32_t widx = idx >> 5;
        if (widx >= p.vocab_bitmask_words || ((mask[widx] >> (idx & 31u)) & 1u) == 0u) return false;
    }
    float val = __ldg(&logits[idx]);
    if (!isfinite(val)) return false;
    if (apply_pen) {
        uint32_t h1 = (idx * 2654435761u) >> 19;
        uint32_t h2 = ((idx ^ (idx >> 11)) * 2246822519u) >> 19;
        if (((s_bloom[h1 >> 5] >> (h1 & 31u)) & 1u) != 0u &&
            ((s_bloom[h2 >> 5] >> (h2 & 31u)) & 1u) != 0u) {
            uint32_t cnt = 0u;
            for (uint32_t h = 0u; h < p.history_len; ++h) {
                if (hist[h] == idx) ++cnt;
            }
            if (cnt > 0u) {
                if (apply_rep) val = (val > 0.0f) ? (val / p.repetition_penalty) : (val * p.repetition_penalty);
                if (apply_freq) val -= p.frequency_penalty * (float)cnt;
            }
        }
        if (!isfinite(val)) return false;
    }
    if (scale_temp) {
        val *= inv_t;
        if (!isfinite(val)) return false;
    }
    *out_val = val;
    return true;
}

__device__ __forceinline__ void cg_sample_bitonic_256(
    float* sv, uint32_t* si, uint8_t* sok, uint32_t tid
) {
    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            uint32_t ixj = tid ^ j;
            if (ixj > tid) {
                float vt = sv[tid], vx = sv[ixj];
                uint32_t it = si[tid], ix = si[ixj];
                uint8_t ot = sok[tid], ox = sok[ixj];
                bool sw = ((tid & k) == 0u)
                    ? cg_sample_is_better(vx, ix, ox != 0u, vt, it, ot != 0u)
                    : cg_sample_is_better(vt, it, ot != 0u, vx, ix, ox != 0u);
                if (sw) {
                    sv[tid] = vx; si[tid] = ix; sok[tid] = ox;
                    sv[ixj] = vt; si[ixj] = it; sok[ixj] = ot;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void cg_sample_merge_top64(
    float* top_v, uint32_t* top_i, uint32_t* top_cnt,
    float* sv, uint32_t* si, const uint8_t* sok, uint32_t k_cap
) {
    uint32_t a = 0u, b = 0u, out_c = 0u, tc = *top_cnt;
    while (out_c < k_cap) {
        bool ha = (a < tc), hb = (b < 256u && sok[b] != 0u);
        if (!ha && !hb) break;
        if (ha && (!hb || cg_sample_is_better(top_v[a], top_i[a], true, sv[b], si[b], true))) {
            sv[64u + out_c] = top_v[a]; si[64u + out_c] = top_i[a]; ++a;
        } else {
            sv[64u + out_c] = sv[b]; si[64u + out_c] = si[b]; ++b;
        }
        ++out_c;
    }
    for (uint32_t q = 0u; q < out_c; ++q) {
        top_v[q] = sv[64u + q]; top_i[q] = si[64u + q];
    }
    *top_cnt = out_c;
}

__device__ __forceinline__ float cg_sample_tg_sum_256(float v, uint32_t tid, float* sg_buf) {
    float s = cg_warp_all_sum(v);
    uint32_t sg = tid >> 5, lane = tid & 31u;
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        float tot = cg_warp_all_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = tot;
    }
    __syncthreads();
    return sg_buf[0];
}

__device__ __forceinline__ float cg_sample_tg_prefix_256(
    float v, uint32_t tid, float* sg_buf, float* total_out
) {
    uint32_t sg = tid >> 5, lane = tid & 31u;
    float p = v;
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        float up = __shfl_up_sync(0xFFFFFFFFu, p, d);
        if (lane >= d) p += up;
    }
    if (lane == 31u) sg_buf[sg] = p;
    __syncthreads();
    if (sg == 0u) {
        float sp = (lane < 8u) ? sg_buf[lane] : 0.0f;
        for (uint32_t d = 1u; d < 8u; d <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, sp, d);
            if (lane >= d) sp += up;
        }
        if (lane < 8u) sg_buf[lane] = sp;
    }
    __syncthreads();
    *total_out = sg_buf[7];
    return ((sg > 0u) ? sg_buf[sg - 1u] : 0.0f) + p;
}

__device__ __forceinline__ float cg_sample_sum_above_thr(
    const float* __restrict__ logits, const uint32_t* __restrict__ hist,
    const uint32_t* __restrict__ mask, const uint32_t* s_bloom,
    bool apply_pen, bool apply_rep, bool apply_freq, float inv_t,
    float gmax, float thr, CgSampleParams p, uint32_t tid, uint32_t tg_size, float* s_v
) {
    float ls = 0.0f;
    for (uint32_t idx = tid; idx < p.vocab_size; idx += tg_size) {
        float cv = 0.0f;
        if (cg_sample_eval_logit(idx, logits, hist, mask, s_bloom,
                                 apply_pen, apply_rep, apply_freq, inv_t, true, p, &cv)) {
            float ev = expf(cv - gmax);
            if (ev >= thr) ls += ev;
        }
    }
    return cg_sample_tg_sum_256(ls, tid, s_v);
}

__device__ __forceinline__ void cg_sample_top64_step(
    float cv, uint32_t idx, bool cok, uint32_t k_cap, uint32_t tid,
    float* top_v, uint32_t* top_i, uint32_t* top_cnt, uint32_t* tg_any,
    float* s_v, uint32_t* s_i, uint8_t* s_ok
) {
    bool qual = cok && (*top_cnt < k_cap || cg_sample_is_better(cv, idx, true, top_v[k_cap - 1u], top_i[k_cap - 1u], true));
    if (tid == 0u) *tg_any = 0u;
    __syncthreads();
    if (qual) atomicOr(tg_any, 1u);
    __syncthreads();
    if (*tg_any != 0u) {
        s_v[tid] = qual ? cv : -INFINITY; s_i[tid] = qual ? idx : 0xFFFFFFFFu; s_ok[tid] = qual ? 1u : 0u;
        __syncthreads();
        cg_sample_bitonic_256(s_v, s_i, s_ok, tid);
        if (tid == 0u) cg_sample_merge_top64(top_v, top_i, top_cnt, s_v, s_i, s_ok, k_cap);
        __syncthreads();
    }
}

__device__ __forceinline__ void cg_sample_greedy_reduce(
    float mv, uint32_t mi, bool mok, uint32_t tid,
    float* sg_v, uint32_t* sg_i, uint8_t* sg_ok, uint32_t n_warps,
    float* out_v, uint32_t* out_i, bool* out_ok
) {
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, mi, off);
        uint32_t ook = __shfl_down_sync(0xFFFFFFFFu, mok ? 1u : 0u, off);
        if (cg_sample_is_better(ov, oi, ook != 0u, mv, mi, mok)) { mv = ov; mi = oi; mok = true; }
    }
    uint32_t sg = tid >> 5;
    if ((tid & 31u) == 0u) { sg_v[sg] = mv; sg_i[sg] = mi; sg_ok[sg] = mok ? 1u : 0u; }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY; uint32_t fi = 0u; bool fok = false;
        for (uint32_t s = 0u; s < n_warps; ++s) {
            if (cg_sample_is_better(sg_v[s], sg_i[s], sg_ok[s] != 0u, fv, fi, fok)) {
                fv = sg_v[s]; fi = sg_i[s]; fok = true;
            }
        }
        *out_v = fv; *out_i = fi; *out_ok = fok;
    }
}

__device__ __forceinline__ uint32_t cg_sample_draw_top_k(
    const float* top_v, const uint32_t* top_i, float* probs,
    uint32_t top_cnt, float min_p_param, float top_p_param, uint64_t rng_seed
) {
    float max_l = top_v[0], sum = 0.0f;
    for (uint32_t j = 0u; j < top_cnt; ++j) {
        float e = expf(top_v[j] - max_l);
        probs[j] = e;
        sum += e;
    }
    if (!isfinite(sum) || sum <= 0.0f) return top_i[0];
    for (uint32_t j = 0u; j < top_cnt; ++j) probs[j] /= sum;
    uint32_t keep = top_cnt;
    if (isfinite(min_p_param) && min_p_param > 0.0f) {
        float thr = probs[0] * fminf(fmaxf(min_p_param, 0.0f), 1.0f);
        keep = 1u;
        for (uint32_t j = 1u; j < top_cnt; ++j) {
            if (probs[j] >= thr) keep = j + 1u; else break;
        }
        float ks = 0.0f;
        for (uint32_t j = 0u; j < keep; ++j) ks += probs[j];
        if (isfinite(ks) && ks > 0.0f) {
            for (uint32_t j = 0u; j < keep; ++j) probs[j] /= ks;
        }
    }
    if (keep == 1u) return top_i[0];
    float top_p_c = isfinite(top_p_param) ? fminf(fmaxf(top_p_param, 0.01f), 1.0f) : 1.0f;
    float cum = 0.0f, renorm = 0.0f;
    uint32_t nuc = 0u;
    for (uint32_t j = 0u; j < keep; ++j) {
        cum += probs[j]; nuc = j + 1u; renorm += probs[j];
        if (cum >= top_p_c) break;
    }
    if (!isfinite(renorm) || renorm <= 0.0f) return top_i[0];
    float target = cg_xorshift64_star_unit(rng_seed) * renorm, acc = 0.0f;
    for (uint32_t j = 0u; j < nuc; ++j) {
        acc += probs[j];
        if (acc >= target) return top_i[j];
    }
    return top_i[nuc - 1u];
}

__global__ void ck_sample_logits_fused_stage1(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ history_tokens,
    const uint32_t* __restrict__ vocab_bitmask,
    float* __restrict__ part_vals,
    uint32_t* __restrict__ part_idx,
    CgSampleParams p
) {
    uint32_t tgid = blockIdx.x, tid = threadIdx.x;
    uint32_t tg_size = blockDim.x, num_tgs = gridDim.x;
    __shared__ uint32_t s_bloom[256];
    bool apply_rep = false, apply_freq = false;
    bool apply_pen = cg_sample_init_penalties(p, history_tokens, s_bloom, tid, tg_size, &apply_rep, &apply_freq);
    bool greedy = (!isfinite(p.temperature) || p.temperature <= 1e-5f);
    float inv_t = greedy ? 1.0f : (1.0f / p.temperature);
    uint32_t stride = num_tgs * tg_size, base0 = tgid * tg_size;

    if (greedy) {
        __shared__ float sg_v[8];
        __shared__ uint32_t sg_i[8];
        __shared__ uint8_t sg_ok[8];
        float mv = -INFINITY; uint32_t mi = 0u; bool mok = false;
        for (uint32_t idx = base0 + tid; idx < p.vocab_size; idx += stride) {
            float val = 0.0f;
            if (cg_sample_eval_logit(idx, logits, history_tokens, vocab_bitmask, s_bloom,
                                     apply_pen, apply_rep, apply_freq, 1.0f, false, p, &val)) {
                if (cg_sample_is_better(val, idx, true, mv, mi, mok)) { mv = val; mi = idx; mok = true; }
            }
        }
        float fv = -INFINITY; uint32_t fi = 0u; bool fok = false;
        cg_sample_greedy_reduce(mv, mi, mok, tid, sg_v, sg_i, sg_ok, 8u, &fv, &fi, &fok);
        if (tid == 0u) {
            part_vals[tgid * 64u] = fok ? fv : -INFINITY;
            part_idx[tgid * 64u] = fok ? fi : 0xFFFFFFFFu;
        }
        return;
    }

    __shared__ float s_v[256], top_v[64];
    __shared__ uint32_t s_i[256], top_i[64], top_cnt, tg_any;
    __shared__ uint8_t s_ok[256];
    if (tid == 0u) top_cnt = 0u;
    if (tid < 64u) { top_v[tid] = -INFINITY; top_i[tid] = 0xFFFFFFFFu; }
    __syncthreads();

    uint32_t k_cap = (p.top_k > 0u && p.top_k < 64u) ? p.top_k : 64u;
    uint32_t n_iters = (p.vocab_size > base0) ? ((p.vocab_size - base0 + stride - 1u) / stride) : 0u;
    for (uint32_t it = 0u; it < n_iters; ++it) {
        uint32_t idx = base0 + it * stride + tid;
        float cv = -INFINITY;
        bool cok = (idx < p.vocab_size) && cg_sample_eval_logit(
            idx, logits, history_tokens, vocab_bitmask, s_bloom,
            apply_pen, apply_rep, apply_freq, inv_t, true, p, &cv);
        cg_sample_top64_step(cv, idx, cok, k_cap, tid, top_v, top_i, &top_cnt, &tg_any, s_v, s_i, s_ok);
    }
    if (tid < 64u) {
        part_vals[tgid * 64u + tid] = (tid < top_cnt) ? top_v[tid] : -INFINITY;
        part_idx[tgid * 64u + tid] = (tid < top_cnt) ? top_i[tid] : 0xFFFFFFFFu;
    }
    if (p.top_k == 0u) {
        float lsum = 0.0f;
        if (top_cnt > 0u) {
            float tg_max = top_v[0];
            for (uint32_t idx = base0 + tid; idx < p.vocab_size; idx += stride) {
                float cv = 0.0f;
                if (cg_sample_eval_logit(idx, logits, history_tokens, vocab_bitmask, s_bloom,
                                         apply_pen, apply_rep, apply_freq, inv_t, true, p, &cv)) {
                    lsum += expf(cv - tg_max);
                }
            }
        }
        float tot_sum = cg_sample_tg_sum_256(lsum, tid, s_v);
        if (tid == 0u) part_vals[4096u + tgid] = tot_sum;
    }
}

__global__ void ck_sample_logits_fused_stage2(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ history_tokens,
    const uint32_t* __restrict__ vocab_bitmask,
    const float* __restrict__ part_vals,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_buf,
    CgSampleParams p
) {
    uint32_t tid = threadIdx.x, tg_size = blockDim.x;
    if (p.vocab_size == 0u) {
        if (tid == 0u) { out_buf[0] = 0u; out_buf[1] = 1u; }
        return;
    }
    __shared__ float s_v[256];
    __shared__ uint32_t s_i[256];
    __shared__ uint8_t s_ok[256];

    if (!isfinite(p.temperature) || p.temperature <= 1e-5f) {
        float mv = -INFINITY; uint32_t mi = 0u; bool mok = false;
        if (tid < 64u) {
            uint32_t idx = part_idx[tid * 64u];
            float v = part_vals[tid * 64u];
            if (idx != 0xFFFFFFFFu && isfinite(v)) { mv = v; mi = idx; mok = true; }
        }
        float fv = -INFINITY; uint32_t fi = 0u; bool fok = false;
        cg_sample_greedy_reduce(mv, mi, mok, tid, s_v, s_i, s_ok, 2u, &fv, &fi, &fok);
        if (tid == 0u) { out_buf[0] = fok ? fi : 0u; out_buf[1] = fok ? 0u : 1u; }
        return;
    }

    __shared__ float top_v[64];
    __shared__ uint32_t top_i[64], top_cnt, tg_any, fast_done;
    if (tid == 0u) top_cnt = 0u;
    if (tid < 64u) { top_v[tid] = -INFINITY; top_i[tid] = 0xFFFFFFFFu; }
    __syncthreads();
    uint32_t k_cap = (p.top_k > 0u && p.top_k < 64u) ? p.top_k : 64u;
    for (uint32_t tg_base = 0u; tg_base < 64u; tg_base += 4u) {
        uint32_t tg = tg_base + (tid >> 6), col = tid & 63u;
        uint32_t idx = part_idx[tg * 64u + col];
        float cv = part_vals[tg * 64u + col];
        bool cok = (col < k_cap) && (idx != 0xFFFFFFFFu) && isfinite(cv);
        cg_sample_top64_step(cv, idx, cok, k_cap, tid, top_v, top_i, &top_cnt, &tg_any, s_v, s_i, s_ok);
    }
    if (top_cnt == 0u) {
        if (tid == 0u) { out_buf[0] = 0u; out_buf[1] = 1u; }
        return;
    }
    if (p.top_k > 0u) {
        if (tid == 0u) {
            out_buf[0] = cg_sample_draw_top_k(top_v, top_i, s_v, top_cnt, p.min_p, p.top_p, p.rng_seed);
            out_buf[1] = 0u;
        }
        return;
    }

    float gmax = top_v[0], contrib = 0.0f;
    if (tid < 64u) {
        float tmax = part_vals[tid * 64u], tsum = part_vals[4096u + tid];
        if (part_idx[tid * 64u] != 0xFFFFFFFFu && isfinite(tmax) && isfinite(tsum) && tsum > 0.0f) {
            contrib = tsum * expf(tmax - gmax);
        }
    }
    float sum_all = cg_sample_tg_sum_256(contrib, tid, s_v);
    if (!isfinite(sum_all) || sum_all <= 0.0f) {
        if (tid == 0u) { out_buf[0] = top_i[0]; out_buf[1] = 0u; }
        return;
    }
    if (tid == 0u) {
        float min_pc = isfinite(p.min_p) ? fminf(fmaxf(p.min_p, 0.0f), 1.0f) : 0.0f;
        float top_pc = isfinite(p.top_p) ? fminf(fmaxf(p.top_p, 0.01f), 1.0f) : 1.0f;
        float cmass = 0.0f;
        for (uint32_t j = 0u; j < top_cnt; ++j) cmass += expf(top_v[j] - gmax) / sum_all;
        float last_p = expf(top_v[top_cnt - 1u] - gmax) / sum_all, max_p = 1.0f / sum_all;
        bool cov = (top_cnt < 64u) || (min_pc > 0.0f && last_p < max_p * min_pc) ||
            (min_pc <= 0.0f && top_pc < 1.0f && cmass >= top_pc);
        fast_done = cov ? 1u : 0u;
        if (cov) {
            out_buf[0] = cg_sample_draw_top_k(top_v, top_i, s_v, top_cnt, p.min_p, p.top_p, p.rng_seed);
            out_buf[1] = 0u;
        }
    }
    __syncthreads();
    if (fast_done != 0u) return;

    __shared__ uint32_t s_bloom[256];
    bool apply_rep = false, apply_freq = false;
    bool apply_pen = cg_sample_init_penalties(p, history_tokens, s_bloom, tid, tg_size, &apply_rep, &apply_freq);
    float inv_t = 1.0f / p.temperature;
    float min_exp_thr = isfinite(p.min_p) ? fminf(fmaxf(p.min_p, 0.0f), 1.0f) : 0.0f;
    float top_pc = isfinite(p.top_p) ? fminf(fmaxf(p.top_p, 0.01f), 1.0f) : 1.0f;
    float tau_exp = min_exp_thr, kept_sum = sum_all;
    if (min_exp_thr > 0.0f) {
        kept_sum = cg_sample_sum_above_thr(logits, history_tokens, vocab_bitmask, s_bloom,
                                           apply_pen, apply_rep, apply_freq, inv_t, gmax, min_exp_thr, p, tid, tg_size, s_v);
    }
    if (top_pc < 1.0f && isfinite(kept_sum) && kept_sum > 0.0f) {
        float lo = min_exp_thr, hi = 1.0f;
        for (uint32_t bi = 0u; bi < 18u; ++bi) {
            float mid = 0.5f * (lo + hi);
            float ms = cg_sample_sum_above_thr(logits, history_tokens, vocab_bitmask, s_bloom,
                                               apply_pen, apply_rep, apply_freq, inv_t, gmax, mid, p, tid, tg_size, s_v);
            if (ms >= top_pc * kept_sum) lo = mid; else hi = mid;
        }
        tau_exp = lo;
        kept_sum = cg_sample_sum_above_thr(logits, history_tokens, vocab_bitmask, s_bloom,
                                           apply_pen, apply_rep, apply_freq, inv_t, gmax, tau_exp, p, tid, tg_size, s_v);
    }
    if (!isfinite(kept_sum) || kept_sum <= 0.0f) {
        if (tid == 0u) { out_buf[0] = top_i[0]; out_buf[1] = 0u; }
        return;
    }
    float target = cg_xorshift64_star_unit(p.rng_seed) * kept_sum, run_acc = 0.0f;
    uint32_t n_chunks = (p.vocab_size + tg_size - 1u) / tg_size;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        uint32_t idx = ch * tg_size + tid;
        float w = 0.0f;
        if (idx < p.vocab_size) {
            float cv = 0.0f;
            if (cg_sample_eval_logit(idx, logits, history_tokens, vocab_bitmask, s_bloom,
                                     apply_pen, apply_rep, apply_freq, inv_t, true, p, &cv)) {
                float ev = expf(cv - gmax);
                if (ev >= tau_exp) w = ev;
            }
        }
        float ctot = 0.0f, pref = cg_sample_tg_prefix_256(w, tid, s_v, &ctot);
        if (tid == 0u) tg_any = 0xFFFFFFFFu;
        __syncthreads();
        if (w > 0.0f && (run_acc + pref >= target)) atomicMin(&tg_any, tid);
        __syncthreads();
        uint32_t win = tg_any;
        if (win != 0xFFFFFFFFu) {
            if (tid == 0u) { out_buf[0] = ch * tg_size + win; out_buf[1] = 0u; }
            return;
        }
        run_acc += ctot;
    }
    if (tid == 0u) { out_buf[0] = top_i[0]; out_buf[1] = 0u; }
}

typedef struct CgSampleWorkspace {
    float* d_part_vals;
    uint32_t* d_part_idx;
    uint32_t* d_out;
    uint32_t* h_out_pinned;
    uint32_t* d_hist;
    uint32_t hist_cap;
    uint32_t* d_mask;
    uint32_t mask_cap;
} CgSampleWorkspace;

static PrismMutex g_cg_sample_mutex = PRISM_MUTEX_INIT;
static CgSampleWorkspace g_cg_sample_ws[16];

static inline int cg_sample_grow_u32_dev(uint32_t** ptr, uint32_t* cap, uint32_t req, uint32_t min_cap) {
    if (*ptr && req <= *cap) return 1;
    uint32_t ncap = (*cap > 0u) ? *cap : min_cap;
    while (ncap < req) ncap = (ncap > UINT32_MAX / 2u) ? req : (ncap * 2u);
    uint32_t* nb = NULL;
    if (cudaMalloc((void**)&nb, (size_t)ncap * sizeof(uint32_t)) != cudaSuccess) return 0;
    cudaFree(*ptr);
    *ptr = nb;
    *cap = ncap;
    return 1;
}

static inline int cg_sample_ensure_ws(CgSampleWorkspace* ws, uint32_t hlen, uint32_t mwords,
                                       const PrismMetalSampleParams* p, cudaStream_t stream) {
    if ((!ws->d_part_vals && cudaMalloc((void**)&ws->d_part_vals, (size_t)CG_SAMPLE_NUM_TGS * 65u * sizeof(float)) != cudaSuccess) ||
        (!ws->d_part_idx && cudaMalloc((void**)&ws->d_part_idx, (size_t)CG_SAMPLE_NUM_TGS * 64u * sizeof(uint32_t)) != cudaSuccess) ||
        (!ws->d_out && cudaMalloc((void**)&ws->d_out, 2u * sizeof(uint32_t)) != cudaSuccess) ||
        (!ws->h_out_pinned && cudaMallocHost((void**)&ws->h_out_pinned, 2u * sizeof(uint32_t)) != cudaSuccess)) return 0;
    if (hlen > 0u && (!cg_sample_grow_u32_dev(&ws->d_hist, &ws->hist_cap, hlen, 256u) ||
        cudaMemcpyAsync(ws->d_hist, p->history_tokens, (size_t)hlen * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)) return 0;
    if (mwords > 0u && (!cg_sample_grow_u32_dev(&ws->d_mask, &ws->mask_cap, mwords, 64u) ||
        cudaMemcpyAsync(ws->d_mask, p->vocab_bitmask, (size_t)mwords * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)) return 0;
    return 1;
}

static inline int cg_sample_logits_fused_exec(
    cudaStream_t stream,
    const float* d_logits,
    const uint32_t* d_fallback,
    uint32_t vocab_size,
    const PrismMetalSampleParams* params,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    if (!d_logits || !params || !out_token) return -1;
    if ((params->history_len > 0u && !params->history_tokens) ||
        (params->vocab_bitmask_words > 0u && !params->vocab_bitmask)) return -1;
    if (!isfinite(params->temperature) || params->temperature < 0.0f ||
        !isfinite(params->top_p) || !isfinite(params->min_p) ||
        !isfinite(params->repetition_penalty) || !isfinite(params->frequency_penalty)) return -1;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    PRISM_MUTEX_LOCK(&g_cg_sample_mutex);
    CgSampleWorkspace* ws = &g_cg_sample_ws[dev];
    uint32_t max_mask_words = (vocab_size + 31u) / 32u;
    uint32_t eff_mask_words = (params->vocab_bitmask_words > max_mask_words) ? max_mask_words : params->vocab_bitmask_words;
    if (!cg_sample_ensure_ws(ws, params->history_len, eff_mask_words, params, stream)) {
        PRISM_MUTEX_UNLOCK(&g_cg_sample_mutex);
        return -1;
    }

    CgSampleParams sp = {
        params->rng_seed, vocab_size, params->temperature, params->top_p, params->min_p,
        params->top_k, params->repetition_penalty, params->frequency_penalty,
        params->history_len, eff_mask_words, 0u
    };
    const uint32_t* eff_hist = (params->history_len > 0u) ? ws->d_hist : d_fallback;
    const uint32_t* eff_mask = (eff_mask_words > 0u) ? ws->d_mask : d_fallback;

    ck_sample_logits_fused_stage1<<<CG_SAMPLE_NUM_TGS, CG_SAMPLE_TG_SIZE, 0, stream>>>(
        d_logits, eff_hist, eff_mask, ws->d_part_vals, ws->d_part_idx, sp);
    ck_sample_logits_fused_stage2<<<1, CG_SAMPLE_TG_SIZE, 0, stream>>>(
        d_logits, eff_hist, eff_mask, ws->d_part_vals, ws->d_part_idx, ws->d_out, sp);

    int ok = (cudaMemcpyAsync(ws->h_out_pinned, ws->d_out, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess);
    if (ok) {
        *out_token = ws->h_out_pinned[0];
        if (out_nan_flag) *out_nan_flag = (ws->h_out_pinned[1] != 0u) ? 1u : 0u;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_sample_mutex);
    return ok ? 0 : -1;
}

#endif /* PRISM_HAL_CUDA_SAMPLING_CUH */
