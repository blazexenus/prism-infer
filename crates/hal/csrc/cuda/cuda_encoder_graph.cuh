/*
 * Full-GPU Bidirectional Encoder Graph Runtime for CUDA (`bge-m3` / XLM-R / BERT / ModernBERT).
 *
 * - Resident FP16 weights + FP32 LayerNorm/bias in dedicated VRAM (zero inference weight H2D).
 * - Single cudaStream_t execution with dynamic cuBLASLt Tensor Core GEMM + custom CUDA kernels.
 * - Dynamic power-of-two scratch buffer growth with mutex protection for concurrent HTTP requests.
 */

#ifndef PRISM_HAL_CUDA_ENCODER_GRAPH_CUH
#define PRISM_HAL_CUDA_ENCODER_GRAPH_CUH

#include "../prism_hal_encoder_graph.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#include <mma.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t enc_host_f32_to_f16_bits(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_m & 1u) != 0u)) half_m += 1u;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t half_m = mant >> 13;
    uint32_t round_bits = mant & 0x1FFFu;
    if (round_bits > 0x1000u || (round_bits == 0x1000u && (half_m & 1u) != 0u)) {
        half_m += 1u;
        if (half_m == 0x0400u) {
            half_m = 0u;
            exp += 1;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
}

__device__ __forceinline__ float enc_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float enc_warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float enc_block_sum_256(float v) {
    __shared__ float s_warps[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    v = enc_warp_sum(v);
    if (lane == 0u) s_warps[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_warps[lane] : 0.0f;
        wv = enc_warp_sum(wv);
        if (lane == 0u) s_warps[0] = wv;
    }
    __syncthreads();
    total = s_warps[0];
    __syncthreads();
    return total;
}

__global__ void ck_enc_embed_ln(
    const uint32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ token_type_ids,
    const uint32_t* __restrict__ token_local_pos,
    const __half* __restrict__ word_emb,
    const __half* __restrict__ pos_emb,
    const __half* __restrict__ type_emb,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ hidden_f32,
    __half* __restrict__ act_f16,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t vocab_size,
    uint32_t max_pos,
    uint32_t pos_offset,
    uint32_t type_vocab_size,
    uint32_t arch_kind,
    uint32_t has_type_ids,
    uint32_t write_act_f16,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (g >= num_tokens) return;

    uint32_t wid = token_ids[g];
    if (wid >= vocab_size) wid = vocab_size - 1u;
    uint32_t pid = 0u;
    uint32_t ty = 0u;
    if (arch_kind == 0u) {
        uint32_t local_pos = token_local_pos[g];
        pid = (pos_offset < max_pos && local_pos < (max_pos - pos_offset))
            ? (local_pos + pos_offset)
            : (max_pos - 1u);
        if (type_emb != NULL && type_vocab_size > 0u) {
            ty = has_type_ids ? token_type_ids[g] : 0u;
            if (ty >= type_vocab_size) ty = type_vocab_size - 1u;
        }
    }

    float* row = hidden_f32 + (size_t)g * hidden_size;
    float local_sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float v = __half2float(__ldg(&word_emb[(size_t)wid * hidden_size + d]));
        if (arch_kind == 0u) {
            v += __half2float(__ldg(&pos_emb[(size_t)pid * hidden_size + d]));
            if (type_emb != NULL) {
                v += __half2float(__ldg(&type_emb[(size_t)ty * hidden_size + d]));
            }
        }
        row[d] = v;
        local_sum += v;
    }
    float mean = enc_block_sum_256(local_sum) / (float)hidden_size;

    float local_var = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float diff = row[d] - mean;
        local_var += diff * diff;
    }
    float inv_std = rsqrtf(enc_block_sum_256(local_var) / (float)hidden_size + eps);

    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float val = (row[d] - mean) * inv_std * __ldg(&ln_w[d]);
        if (ln_b != NULL) val += __ldg(&ln_b[d]);
        row[d] = val;
        if (write_act_f16) act_f16[(size_t)g * hidden_size + d] = __float2half(val);
    }
}

__global__ void ck_enc_ln(
    float* __restrict__ hidden_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ act_f16,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t write_hidden_f32,
    uint32_t write_act_f16,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (g >= num_tokens) return;

    float* row = hidden_f32 + (size_t)g * hidden_size;
    float local_sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) local_sum += row[d];
    float mean = enc_block_sum_256(local_sum) / (float)hidden_size;

    float local_var = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float diff = row[d] - mean;
        local_var += diff * diff;
    }
    float inv_std = rsqrtf(enc_block_sum_256(local_var) / (float)hidden_size + eps);

    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float val = (row[d] - mean) * inv_std * __ldg(&ln_w[d]);
        if (ln_b != NULL) val += __ldg(&ln_b[d]);
        if (write_hidden_f32) row[d] = val;
        if (write_act_f16) act_f16[(size_t)g * hidden_size + d] = __float2half(val);
    }
}

__global__ void ck_enc_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = __float2half(src[idx]);
}

__global__ void ck_enc_bias_rope_qkv(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ qkv_b,
    const uint32_t* __restrict__ token_local_pos,
    __half* __restrict__ q_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    uint32_t num_tokens,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t qkv_dim,
    uint32_t apply_rope,
    float rope_theta
) {
    uint32_t g = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (g >= num_tokens) return;

    uint32_t q_dim = q_heads * head_dim;
    uint32_t kv_dim = kv_heads * head_dim;
    const float* src = qkv_f32 + (size_t)g * qkv_dim;

    if (apply_rope) {
        uint32_t half_hd = head_dim >> 1;
        float pos = (float)token_local_pos[g];
        uint32_t total_q_pairs = q_heads * half_hd;
        for (uint32_t idx = tid; idx < total_q_pairs; idx += 256u) {
            uint32_t h = idx / half_hd;
            uint32_t i = idx - h * half_hd;
            uint32_t off0 = h * head_dim + i;
            uint32_t off1 = off0 + half_hd;
            float x0 = src[off0] + (qkv_b ? __ldg(&qkv_b[off0]) : 0.0f);
            float x1 = src[off1] + (qkv_b ? __ldg(&qkv_b[off1]) : 0.0f);
            float freq = 1.0f / powf(rope_theta, (float)(2u * i) / (float)head_dim);
            float s = 0.0f, c = 1.0f;
            sincosf(pos * freq, &s, &c);
            q_f16[(size_t)g * q_dim + off0] = __float2half(x0 * c - x1 * s);
            q_f16[(size_t)g * q_dim + off1] = __float2half(x0 * s + x1 * c);
        }
        uint32_t total_k_pairs = kv_heads * half_hd;
        for (uint32_t idx = tid; idx < total_k_pairs; idx += 256u) {
            uint32_t h = idx / half_hd;
            uint32_t i = idx - h * half_hd;
            uint32_t off0 = h * head_dim + i;
            uint32_t off1 = off0 + half_hd;
            float x0 = src[q_dim + off0] + (qkv_b ? __ldg(&qkv_b[q_dim + off0]) : 0.0f);
            float x1 = src[q_dim + off1] + (qkv_b ? __ldg(&qkv_b[q_dim + off1]) : 0.0f);
            float freq = 1.0f / powf(rope_theta, (float)(2u * i) / (float)head_dim);
            float s = 0.0f, c = 1.0f;
            sincosf(pos * freq, &s, &c);
            k_f16[(size_t)g * kv_dim + off0] = __float2half(x0 * c - x1 * s);
            k_f16[(size_t)g * kv_dim + off1] = __float2half(x0 * s + x1 * c);
        }
    } else {
        for (uint32_t d = tid; d < q_dim; d += 256u) {
            float val = src[d] + (qkv_b ? __ldg(&qkv_b[d]) : 0.0f);
            q_f16[(size_t)g * q_dim + d] = __float2half(val);
        }
        for (uint32_t d = tid; d < kv_dim; d += 256u) {
            float val = src[q_dim + d] + (qkv_b ? __ldg(&qkv_b[q_dim + d]) : 0.0f);
            k_f16[(size_t)g * kv_dim + d] = __float2half(val);
        }
    }
    for (uint32_t d = tid; d < kv_dim; d += 256u) {
        float val = src[q_dim + kv_dim + d] + (qkv_b ? __ldg(&qkv_b[q_dim + kv_dim + d]) : 0.0f);
        v_f16[(size_t)g * kv_dim + d] = __float2half(val);
    }
}

__global__ void ck_enc_bidir_varlen_attn(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const uint32_t* __restrict__ token_seq_idx,
    const uint32_t* __restrict__ token_local_pos,
    const uint32_t* __restrict__ seq_offsets,
    __half* __restrict__ act_f16,
    uint32_t num_tokens,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t is_global,
    uint32_t half_win,
    float scale
) {
    uint32_t g = blockIdx.x;
    uint32_t q_head = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (g >= num_tokens || q_head >= q_heads) return;

    uint32_t heads_per_kv = q_heads / kv_heads;
    uint32_t kv_head = q_head / heads_per_kv;
    uint32_t q_dim = q_heads * head_dim;
    uint32_t kv_dim = kv_heads * head_dim;
    uint32_t q_off = q_head * head_dim;
    uint32_t kv_off = kv_head * head_dim;

    uint32_t seq_idx = token_seq_idx[g];
    uint32_t seq_start = seq_offsets[seq_idx];
    uint32_t seq_end = seq_offsets[seq_idx + 1u];
    uint32_t seq_len = seq_end - seq_start;
    uint32_t local_pos = token_local_pos[g];
    uint32_t j_start = is_global ? 0u : ((local_pos > half_win) ? (local_pos - half_win) : 0u);
    uint32_t j_end = is_global ? seq_len : ((local_pos + half_win + 1u < seq_len) ? (local_pos + half_win + 1u) : seq_len);

    uint32_t num_reps = (head_dim + 31u) >> 5;
    float q_reg[16];
    float acc_reg[16];
    const __half* q_ptr = q_f16 + (size_t)g * q_dim + q_off;
    for (uint32_t r = 0u; r < num_reps; ++r) {
        uint32_t d = lane + (r << 5);
        q_reg[r] = (d < head_dim) ? __half2float(__ldg(&q_ptr[d])) : 0.0f;
        acc_reg[r] = 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (uint32_t j = j_start; j < j_end; ++j) {
        uint32_t kj_tok = seq_start + j;
        const __half* k_ptr = k_f16 + (size_t)kj_tok * kv_dim + kv_off;
        const __half* v_ptr = v_f16 + (size_t)kj_tok * kv_dim + kv_off;
        float dot = 0.0f;
        for (uint32_t r = 0u; r < num_reps; ++r) {
            uint32_t d = lane + (r << 5);
            if (d < head_dim) dot += q_reg[r] * __half2float(__ldg(&k_ptr[d]));
        }
        float score = enc_warp_sum(dot) * scale;
        float m_new = (j == j_start) ? score : fmaxf(m_i, score);
        float alpha = (j == j_start) ? 0.0f : expf(m_i - m_new);
        float prob = expf(score - m_new);
        l_i = l_i * alpha + prob;
        for (uint32_t r = 0u; r < num_reps; ++r) {
            uint32_t d = lane + (r << 5);
            if (d < head_dim) {
                acc_reg[r] = acc_reg[r] * alpha + prob * __half2float(__ldg(&v_ptr[d]));
            }
        }
        m_i = m_new;
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __half* dst = act_f16 + (size_t)g * q_dim + q_off;
    for (uint32_t r = 0u; r < num_reps; ++r) {
        uint32_t d = lane + (r << 5);
        if (d < head_dim) dst[d] = __float2half(acc_reg[r] * inv_l);
    }
}

#define ENC_FA2_BQ        32u
#define ENC_FA2_BKV       32u
#define ENC_FA2_HD_STRIDE 136u /* 128 + 8 halves: 16B aligned & bank-conflict-free */
#define ENC_FA2_P_STRIDE  40u  /* 32 + 8 halves: 16B aligned for WMMA load */

__global__ void ck_enc_bidir_varlen_fa2(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const uint32_t* __restrict__ tile_seq_idx,
    const uint32_t* __restrict__ tile_q_start,
    const uint32_t* __restrict__ seq_offsets,
    __half* __restrict__ act_f16,
    uint32_t num_tiles,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t is_global,
    uint32_t half_win,
    float scale
) {
    uint32_t tile_idx = blockIdx.x;
    uint32_t q_head = blockIdx.y;
    if (tile_idx >= num_tiles || q_head >= q_heads) return;

    uint32_t s = tile_seq_idx[tile_idx];
    uint32_t q_local_start = tile_q_start[tile_idx];
    uint32_t seq_start = seq_offsets[s];
    uint32_t seq_end = seq_offsets[s + 1u];
    uint32_t seq_len = seq_end - seq_start;
    if (q_local_start >= seq_len) return;
    uint32_t q_tile_len = seq_len - q_local_start;
    if (q_tile_len > ENC_FA2_BQ) q_tile_len = ENC_FA2_BQ;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t heads_per_kv = q_heads / kv_heads;
    uint32_t kv_head = q_head / heads_per_kv;
    uint32_t d4 = head_dim >> 2;
    size_t q_dim = (size_t)q_heads * (size_t)head_dim;
    size_t kv_dim = (size_t)kv_heads * (size_t)head_dim;
    size_t q_off = (size_t)q_head * (size_t)head_dim;
    size_t kv_off = (size_t)kv_head * (size_t)head_dim;

    uint32_t kv_start = 0u;
    uint32_t kv_end = seq_len;
    if (is_global == 0u) {
        uint32_t q_local_last = q_local_start + q_tile_len - 1u;
        kv_start = (q_local_start > half_win) ? (q_local_start - half_win) : 0u;
        kv_end = (half_win >= seq_len || q_local_last + 1u >= seq_len - half_win)
            ? seq_len
            : (q_local_last + half_win + 1u);
    }

    /* ~23.6 KB static shared memory (strictly <= 48 KB CUDA static smem limit) */
    __shared__ __align__(16) __half s_q[ENC_FA2_BQ * ENC_FA2_HD_STRIDE];
    __shared__ __align__(16) __half s_kv[ENC_FA2_BKV * ENC_FA2_HD_STRIDE];
    __shared__ __align__(16) float s_s[ENC_FA2_BQ * ENC_FA2_BKV];
    __shared__ __align__(16) __half s_p[ENC_FA2_BQ * ENC_FA2_P_STRIDE];
    __shared__ float s_alpha[ENC_FA2_BQ];

    uint2* s_q4 = reinterpret_cast<uint2*>(s_q);
    uint2* s_kv4 = reinterpret_cast<uint2*>(s_kv);
    const uint2 zero2 = make_uint2(0u, 0u);
    uint32_t lr = tid >> 2;
    uint32_t c_lane = tid & 3u;

    if (lr < q_tile_len) {
        size_t q_base = (size_t)(seq_start + q_local_start + lr) * q_dim + q_off;
        const uint2* q_src4 = reinterpret_cast<const uint2*>(q_f16 + q_base);
        for (uint32_t ld4 = c_lane; ld4 < d4; ld4 += 4u) {
            s_q4[lr * 34u + ld4] = __ldg(&q_src4[ld4]);
        }
    } else {
        for (uint32_t ld4 = c_lane; ld4 < d4; ld4 += 4u) {
            s_q4[lr * 34u + ld4] = zero2;
        }
    }

    float m_row[8];
    float l_row[8];
    for (uint32_t r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t wm = warp >> 1;
    uint32_t wn = warp & 1u;
    float* my_o_tmp = s_s + (size_t)warp * 256u;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> o_frag[4];
    for (uint32_t c = 0u; c < 4u; ++c) {
        nvcuda::wmma::fill_fragment(o_frag[c], 0.0f);
    }
#else
    float o_reg[8][4];
    for (uint32_t r = 0u; r < 8u; ++r) {
        for (uint32_t e = 0u; e < 4u; ++e) {
            o_reg[r][e] = 0.0f;
        }
    }
#endif
    __syncthreads();

    for (uint32_t k0 = kv_start; k0 < kv_end; k0 += ENC_FA2_BKV) {
        uint32_t k_local_load = k0 + lr;
        if (k_local_load < kv_end) {
            size_t k_base = (size_t)(seq_start + k_local_load) * kv_dim + kv_off;
            const uint2* k_src4 = reinterpret_cast<const uint2*>(k_f16 + k_base);
            for (uint32_t ld4 = c_lane; ld4 < d4; ld4 += 4u) {
                s_kv4[lr * 34u + ld4] = __ldg(&k_src4[ld4]);
            }
        } else {
            for (uint32_t ld4 = c_lane; ld4 < d4; ld4 += 4u) {
                s_kv4[lr * 34u + ld4] = zero2;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        /* 2x2 warp grid full-load WMMA m16n16k16: 32x32 QK^T */
        {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (uint32_t kk = 0u; kk < head_dim; kk += 16u) {
                nvcuda::wmma::load_matrix_sync(
                    a_frag,
                    reinterpret_cast<const half*>(&s_q[(wm * 16u) * ENC_FA2_HD_STRIDE + kk]),
                    ENC_FA2_HD_STRIDE);
                nvcuda::wmma::load_matrix_sync(
                    b_frag,
                    reinterpret_cast<const half*>(&s_kv[(wn * 16u) * ENC_FA2_HD_STRIDE + kk]),
                    ENC_FA2_HD_STRIDE);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(
                &s_s[(wm * 16u) * ENC_FA2_BKV + wn * 16u],
                c_frag,
                ENC_FA2_BKV,
                nvcuda::wmma::mem_row_major);
        }
#else
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t row = warp * 8u + r;
            float dot = 0.0f;
            if (row < q_tile_len && (k0 + lane) < kv_end) {
                const __half* qp = &s_q[row * ENC_FA2_HD_STRIDE];
                const __half* kp = &s_kv[lane * ENC_FA2_HD_STRIDE];
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot = fmaf(__half2float(qp[d]), __half2float(kp[d]), dot);
                }
            }
            s_s[row * ENC_FA2_BKV + lane] = dot;
        }
#endif
        __syncthreads();

        /* Online Softmax: 4 warps x 8 rows = 32 Q rows, 32 lanes = 32 KV cols */
        uint32_t k_local = k0 + lane;
        bool valid_k = (k_local < kv_end);
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t row = warp * 8u + r;
            bool valid = (row < q_tile_len) && valid_k;
            if (valid && is_global == 0u) {
                uint32_t q_local = q_local_start + row;
                uint32_t dist = (q_local >= k_local) ? (q_local - k_local) : (k_local - q_local);
                valid = (dist <= half_win);
            }
            bool any_valid = (__ballot_sync(0xFFFFFFFFu, valid) != 0u);
            float alpha_o = 1.0f;
            float p_val = 0.0f;
            if (any_valid) {
                float s_val = valid ? (s_s[row * ENC_FA2_BKV + lane] * scale) : -INFINITY;
                float row_max = enc_warp_max(s_val);
                bool had_prev = (l_row[r] > 0.0f);
                float m_new = had_prev ? fmaxf(m_row[r], row_max) : row_max;
                if (had_prev) {
                    alpha_o = expf(m_row[r] - m_new);
                }
                p_val = valid ? expf(s_val - m_new) : 0.0f;
                float row_sum = enc_warp_sum(p_val);
                l_row[r] = had_prev ? (l_row[r] * alpha_o + row_sum) : row_sum;
                m_row[r] = m_new;
            }
            s_p[row * ENC_FA2_P_STRIDE + lane] = __float2half(p_val);
            if (lane == 0u) s_alpha[row] = alpha_o;
        }
        __syncthreads();

        if (k_local_load < kv_end) {
            size_t v_base = (size_t)(seq_start + k_local_load) * kv_dim + kv_off;
            const uint2* v_src4 = reinterpret_cast<const uint2*>(v_f16 + v_base);
            for (uint32_t ld4 = c_lane; ld4 < d4; ld4 += 4u) {
                s_kv4[lr * 34u + ld4] = __ldg(&v_src4[ld4]);
            }
        } else {
            for (uint32_t ld4 = c_lane; ld4 < d4; ld4 += 4u) {
                s_kv4[lr * 34u + ld4] = zero2;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        /* 2x2 warp grid full-load WMMA m16n16k16: 32xD P*V (reuses dead s_s as 4x16x16 staging) */
        {
            bool half_need_rescale =
                (__ballot_sync(0xFFFFFFFFu, (lane < 16u) && (s_alpha[wm * 16u + lane] != 1.0f)) != 0u);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> p_frag0;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> p_frag1;
            nvcuda::wmma::load_matrix_sync(
                p_frag0,
                reinterpret_cast<const half*>(&s_p[(wm * 16u) * ENC_FA2_P_STRIDE + 0u]),
                ENC_FA2_P_STRIDE);
            nvcuda::wmma::load_matrix_sync(
                p_frag1,
                reinterpret_cast<const half*>(&s_p[(wm * 16u) * ENC_FA2_P_STRIDE + 16u]),
                ENC_FA2_P_STRIDE);
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint32_t d_col = (c * 2u + wn) * 16u;
                if (d_col >= head_dim) break;
                if (half_need_rescale) {
                    nvcuda::wmma::store_matrix_sync(
                        my_o_tmp, o_frag[c], 16u, nvcuda::wmma::mem_row_major);
                    __syncwarp();
                    for (uint32_t e = lane; e < 256u; e += 32u) {
                        my_o_tmp[e] *= s_alpha[wm * 16u + (e >> 4)];
                    }
                    __syncwarp();
                    nvcuda::wmma::load_matrix_sync(
                        o_frag[c], my_o_tmp, 16u, nvcuda::wmma::mem_row_major);
                    __syncwarp();
                }
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> v_frag0;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> v_frag1;
                nvcuda::wmma::load_matrix_sync(
                    v_frag0,
                    reinterpret_cast<const half*>(&s_kv[0u * ENC_FA2_HD_STRIDE + d_col]),
                    ENC_FA2_HD_STRIDE);
                nvcuda::wmma::load_matrix_sync(
                    v_frag1,
                    reinterpret_cast<const half*>(&s_kv[16u * ENC_FA2_HD_STRIDE + d_col]),
                    ENC_FA2_HD_STRIDE);
                nvcuda::wmma::mma_sync(o_frag[c], p_frag0, v_frag0, o_frag[c]);
                nvcuda::wmma::mma_sync(o_frag[c], p_frag1, v_frag1, o_frag[c]);
            }
        }
#else
        {
            uint32_t k_tile_len = kv_end - k0;
            if (k_tile_len > ENC_FA2_BKV) k_tile_len = ENC_FA2_BKV;
            uint32_t n_el = (head_dim + 31u) >> 5;
            for (uint32_t r = 0u; r < 8u; ++r) {
                uint32_t row = warp * 8u + r;
                if (row >= q_tile_len) continue;
                float alpha_r = s_alpha[row];
                if (alpha_r != 1.0f) {
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        o_reg[r][e] *= alpha_r;
                    }
                }
                for (uint32_t col = 0u; col < k_tile_len; ++col) {
                    float pv = __half2float(s_p[row * ENC_FA2_P_STRIDE + col]);
                    if (pv == 0.0f) continue;
                    const __half* vp = &s_kv[col * ENC_FA2_HD_STRIDE];
                    for (uint32_t e = 0u; e < n_el; ++e) {
                        uint32_t d = lane + (e << 5);
                        if (d < head_dim) {
                            o_reg[r][e] = fmaf(pv, __half2float(vp[d]), o_reg[r][e]);
                        }
                    }
                }
            }
        }
#endif
        __syncthreads();
    }

    if (lane == 0u) {
        for (uint32_t r = 0u; r < 8u; ++r) {
            float lv = l_row[r];
            s_alpha[warp * 8u + r] = (lv > 0.0f && isfinite(lv)) ? (1.0f / lv) : 0.0f;
        }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t d_col = (c * 2u + wn) * 16u;
        if (d_col >= head_dim) break;
        nvcuda::wmma::store_matrix_sync(
            my_o_tmp, o_frag[c], 16u, nvcuda::wmma::mem_row_major);
        __syncwarp();
        for (uint32_t e = lane; e < 256u; e += 32u) {
            uint32_t lm = e >> 4;
            uint32_t ln = e & 15u;
            uint32_t row = wm * 16u + lm;
            if (row < q_tile_len) {
                float val = my_o_tmp[e] * s_alpha[row];
                size_t out_off = (size_t)(seq_start + q_local_start + row) * q_dim + q_off + (size_t)(d_col + ln);
                act_f16[out_off] = __float2half(val);
            }
        }
        __syncwarp();
    }
#else
    {
        uint32_t n_el = (head_dim + 31u) >> 5;
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t row = warp * 8u + r;
            if (row >= q_tile_len) continue;
            float inv_l = s_alpha[row];
            __half* dst = act_f16 + (size_t)(seq_start + q_local_start + row) * q_dim + q_off;
            for (uint32_t e = 0u; e < n_el; ++e) {
                uint32_t d = lane + (e << 5);
                if (d < head_dim) {
                    dst[d] = __float2half(o_reg[r][e] * inv_l);
                }
            }
        }
    }
#endif
}

__global__ void ck_enc_bias_residual_ln(
    float* __restrict__ hidden_f32,
    const float* __restrict__ gemm_f32,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ act_f16,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t write_act_f16,
    uint32_t pre_ln_mode,
    float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (g >= num_tokens) return;

    float* h_row = hidden_f32 + (size_t)g * hidden_size;
    const float* g_row = gemm_f32 + (size_t)g * hidden_size;
    float local_sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float v = h_row[d] + g_row[d] + (bias ? __ldg(&bias[d]) : 0.0f);
        h_row[d] = v;
        local_sum += v;
    }
    float mean = enc_block_sum_256(local_sum) / (float)hidden_size;

    float local_var = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float diff = h_row[d] - mean;
        local_var += diff * diff;
    }
    float inv_std = rsqrtf(enc_block_sum_256(local_var) / (float)hidden_size + eps);

    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        float normed = (h_row[d] - mean) * inv_std * __ldg(&ln_w[d]);
        if (ln_b != NULL) normed += __ldg(&ln_b[d]);
        if (!pre_ln_mode) h_row[d] = normed;
        if (write_act_f16) act_f16[(size_t)g * hidden_size + d] = __float2half(normed);
    }
}

__global__ void ck_enc_bias_residual(
    float* __restrict__ hidden_f32,
    const float* __restrict__ gemm_f32,
    const float* __restrict__ bias,
    uint32_t num_tokens,
    uint32_t hidden_size
) {
    size_t total = (size_t)num_tokens * hidden_size;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t d = (uint32_t)(idx % hidden_size);
    hidden_f32[idx] += gemm_f32[idx] + (bias ? __ldg(&bias[d]) : 0.0f);
}

__global__ void ck_enc_bias_gelu_or_geglu(
    const float* __restrict__ gemm_f32,
    const float* __restrict__ bias,
    __half* __restrict__ act_f16,
    uint32_t num_tokens,
    uint32_t inter_dim,
    uint32_t is_geglu
) {
    size_t total = (size_t)num_tokens * inter_dim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t g = (uint32_t)(idx / inter_dim);
    uint32_t d = (uint32_t)(idx - (size_t)g * inter_dim);
    const float inv_sqrt2 = 0.7071067811865475f;
    if (!is_geglu) {
        float x = gemm_f32[idx] + (bias ? __ldg(&bias[d]) : 0.0f);
        act_f16[idx] = __float2half(0.5f * x * (1.0f + erff(x * inv_sqrt2)));
    } else {
        size_t row_off = (size_t)g * (inter_dim * 2u);
        float gate = gemm_f32[row_off + d] + (bias ? __ldg(&bias[d]) : 0.0f);
        float up = gemm_f32[row_off + inter_dim + d] + (bias ? __ldg(&bias[inter_dim + d]) : 0.0f);
        float g_act = 0.5f * gate * (1.0f + erff(gate * inv_sqrt2));
        act_f16[idx] = __float2half(g_act * up);
    }
}

__global__ void ck_enc_pool_output(
    const float* __restrict__ hidden_f32,
    const uint32_t* __restrict__ seq_offsets,
    float* __restrict__ pool_out,
    uint32_t num_seqs,
    uint32_t hidden_size,
    uint32_t out_dim,
    uint32_t pool_mode
) {
    uint32_t s = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (s >= num_seqs) return;

    uint32_t s_start = seq_offsets[s];
    uint32_t s_end = seq_offsets[s + 1u];
    uint32_t seq_len = s_end - s_start;
    float* dst = pool_out + (size_t)s * out_dim;

    if (pool_mode == 1u) {
        const float* cls_src = hidden_f32 + (size_t)s_start * hidden_size;
        for (uint32_t d = tid; d < out_dim; d += 256u) dst[d] = cls_src[d];
        return;
    }

    float inv_seq = (seq_len > 0u) ? (1.0f / (float)seq_len) : 0.0f;
    float local_sq = 0.0f;
    for (uint32_t d = tid; d < out_dim; d += 256u) {
        float acc = 0.0f;
        for (uint32_t t = s_start; t < s_end; ++t) {
            acc += hidden_f32[(size_t)t * hidden_size + d];
        }
        float mean = acc * inv_seq;
        dst[d] = mean;
        local_sq += mean * mean;
    }
    float total_sq = enc_block_sum_256(local_sq);
    float norm = sqrtf(total_sq);
    if (norm > 1e-12f) {
        float inv_norm = 1.0f / norm;
        for (uint32_t d = tid; d < out_dim; d += 256u) dst[d] *= inv_norm;
    }
}

__global__ void ck_enc_gemm_f16_f16_f32_fallback(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    const __half* a_row = a + (size_t)m * K;
    const __half* b_row = b + (size_t)n * K;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        acc += __half2float(__ldg(&a_row[k])) * __half2float(__ldg(&b_row[k]));
    }
    c[(size_t)m * N + n] = acc;
}

typedef struct CudaEncoderLayer {
    uint32_t is_global;
    uint32_t sliding_window;
    uint32_t inter_dim;
    float rope_theta;
    float* d_attn_norm_w;
    float* d_attn_norm_b;
    __half* d_qkv_w;
    float* d_qkv_b;
    __half* d_o_w;
    float* d_o_b;
    float* d_attn_out_ln_w;
    float* d_attn_out_ln_b;
    float* d_mlp_norm_w;
    float* d_mlp_norm_b;
    __half* d_ffn1_w;
    float* d_ffn1_b;
    __half* d_ffn2_w;
    float* d_ffn2_b;
    float* d_ffn_out_ln_w;
    float* d_ffn_out_ln_b;
} CudaEncoderLayer;

typedef struct CudaEncoderModel {
    uint64_t handle;
    uint32_t arch_kind;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_pos;
    uint32_t pos_offset;
    uint32_t type_vocab_size;
    uint32_t max_inter_dim;
    float eps;

    __half* d_word_emb;
    __half* d_pos_emb;
    __half* d_type_emb;
    float* d_emb_ln_w;
    float* d_emb_ln_b;
    float* d_final_ln_w;
    float* d_final_ln_b;
    CudaEncoderLayer* layers;

    cudaStream_t stream;
    PrismMutex mutex;
    CgCublasLtCache lt_cache;
    void* d_cublaslt_workspace;
    size_t cublaslt_workspace_bytes;

    /* Scratch buffers */
    uint32_t token_cap;
    uint32_t seq_cap;
    uint32_t* h_meta;
    size_t meta_cap_u32;
    uint32_t* d_meta;
    float* d_hidden_f32;
    __half* d_act_f16;
    float* d_qkv_f32;
    __half* d_q_f16;
    __half* d_k_f16;
    __half* d_v_f16;
    float* d_gemm_out_f32;
    float* d_pool_out_f32;
} CudaEncoderModel;

#define PRISM_CUDA_ENC_MAX_MODELS 64
static CudaEncoderModel* g_cuda_enc_models[PRISM_CUDA_ENC_MAX_MODELS] = {0};
static uint64_t g_cuda_enc_next_id = 1ull;
static PrismMutex g_cuda_enc_table_mutex = PRISM_MUTEX_INIT;

static int enc_cuda_upload_f16(const float* src, size_t count, __half** out_dev, uint16_t** scratch_h, size_t* scratch_cap) {
    if (!src || count == 0u) return 1;
    if (count > *scratch_cap) {
        uint16_t* nb = (uint16_t*)realloc(*scratch_h, count * sizeof(uint16_t));
        if (!nb) return 0;
        *scratch_h = nb;
        *scratch_cap = count;
    }
    uint16_t* dst = *scratch_h;
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = enc_host_f32_to_f16_bits(src[i]);
    }
    __half* d_ptr = NULL;
    if (cudaMalloc((void**)&d_ptr, count * sizeof(__half)) != cudaSuccess) return 0;
    if (cudaMemcpy(d_ptr, dst, count * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return 0;
    }
    *out_dev = d_ptr;
    return 1;
}

static int enc_cuda_upload_f32(const float* src, size_t count, float** out_dev) {
    if (!src || count == 0u) return 1;
    float* d_ptr = NULL;
    if (cudaMalloc((void**)&d_ptr, count * sizeof(float)) != cudaSuccess) return 0;
    if (cudaMemcpy(d_ptr, src, count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return 0;
    }
    *out_dev = d_ptr;
    return 1;
}

static void enc_cuda_free_model(CudaEncoderModel* m) {
    if (!m) return;
    if (m->stream) cudaStreamSynchronize(m->stream);
    cg_cublaslt_cache_destroy(&m->lt_cache);
    if (m->d_cublaslt_workspace) cudaFree(m->d_cublaslt_workspace);
    if (m->d_meta) cudaFree(m->d_meta);
    if (m->h_meta) free(m->h_meta);
    if (m->d_hidden_f32) cudaFree(m->d_hidden_f32);
    if (m->d_act_f16) cudaFree(m->d_act_f16);
    if (m->d_qkv_f32) cudaFree(m->d_qkv_f32);
    if (m->d_q_f16) cudaFree(m->d_q_f16);
    if (m->d_k_f16) cudaFree(m->d_k_f16);
    if (m->d_v_f16) cudaFree(m->d_v_f16);
    if (m->d_gemm_out_f32) cudaFree(m->d_gemm_out_f32);
    if (m->d_pool_out_f32) cudaFree(m->d_pool_out_f32);

    if (m->layers) {
        for (uint32_t l = 0u; l < m->num_layers; ++l) {
            CudaEncoderLayer* lb = &m->layers[l];
            if (lb->d_attn_norm_w) cudaFree(lb->d_attn_norm_w);
            if (lb->d_attn_norm_b) cudaFree(lb->d_attn_norm_b);
            if (lb->d_qkv_w) cudaFree(lb->d_qkv_w);
            if (lb->d_qkv_b) cudaFree(lb->d_qkv_b);
            if (lb->d_o_w) cudaFree(lb->d_o_w);
            if (lb->d_o_b) cudaFree(lb->d_o_b);
            if (lb->d_attn_out_ln_w) cudaFree(lb->d_attn_out_ln_w);
            if (lb->d_attn_out_ln_b) cudaFree(lb->d_attn_out_ln_b);
            if (lb->d_mlp_norm_w) cudaFree(lb->d_mlp_norm_w);
            if (lb->d_mlp_norm_b) cudaFree(lb->d_mlp_norm_b);
            if (lb->d_ffn1_w) cudaFree(lb->d_ffn1_w);
            if (lb->d_ffn1_b) cudaFree(lb->d_ffn1_b);
            if (lb->d_ffn2_w) cudaFree(lb->d_ffn2_w);
            if (lb->d_ffn2_b) cudaFree(lb->d_ffn2_b);
            if (lb->d_ffn_out_ln_w) cudaFree(lb->d_ffn_out_ln_w);
            if (lb->d_ffn_out_ln_b) cudaFree(lb->d_ffn_out_ln_b);
        }
        free(m->layers);
    }
    if (m->d_word_emb) cudaFree(m->d_word_emb);
    if (m->d_pos_emb) cudaFree(m->d_pos_emb);
    if (m->d_type_emb) cudaFree(m->d_type_emb);
    if (m->d_emb_ln_w) cudaFree(m->d_emb_ln_w);
    if (m->d_emb_ln_b) cudaFree(m->d_emb_ln_b);
    if (m->d_final_ln_w) cudaFree(m->d_final_ln_w);
    if (m->d_final_ln_b) cudaFree(m->d_final_ln_b);
    if (m->stream) cudaStreamDestroy(m->stream);
#ifndef _WIN32
    pthread_mutex_destroy(&m->mutex);
#endif
    free(m);
}

static uint32_t enc_cuda_next_pow2(uint32_t v) {
    if (v <= 64u) return 64u;
    uint32_t p = 64u;
    while (p < v && p < PRISM_ENCODER_MAX_TOKENS) p <<= 1;
    return (p < v) ? v : p;
}

static int enc_cuda_ensure_scratch(CudaEncoderModel* m, uint32_t total_tokens, uint32_t num_seqs) {
    if (total_tokens > PRISM_ENCODER_MAX_TOKENS || num_seqs > PRISM_ENCODER_MAX_SEQS) {
        return 0;
    }
    uint32_t H = m->hidden_size;
    uint32_t q_dim = m->num_q_heads * m->head_dim;
    uint32_t kv_dim = m->num_kv_heads * m->head_dim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t max_act_cols = H;
    if (q_dim > max_act_cols) max_act_cols = q_dim;
    if (m->max_inter_dim > max_act_cols) max_act_cols = m->max_inter_dim;
    uint32_t max_ffn1_out = (m->arch_kind == PRISM_ENCODER_ARCH_MODERNBERT)
        ? (m->max_inter_dim * 2u) : m->max_inter_dim;
    uint32_t max_gemm_out_cols = (H > max_ffn1_out) ? H : max_ffn1_out;

    const int grow_tokens = (total_tokens > m->token_cap) ? 1 : 0;
    const int grow_seqs = (num_seqs > m->seq_cap) ? 1 : 0;
    uint32_t new_token_cap = grow_tokens ? enc_cuda_next_pow2(total_tokens) : m->token_cap;
    uint32_t new_seq_cap = grow_seqs ? enc_cuda_next_pow2(num_seqs) : m->seq_cap;
    size_t need_u32 = (size_t)new_token_cap * 6ull + (size_t)(new_seq_cap + 1u);
    const int grow_meta = (need_u32 > m->meta_cap_u32) ? 1 : 0;

    if (!grow_tokens && !grow_seqs && !grow_meta) {
        return 1;
    }

    float* new_hidden_f32 = NULL;
    __half* new_act_f16 = NULL;
    float* new_qkv_f32 = NULL;
    __half* new_q_f16 = NULL;
    __half* new_k_f16 = NULL;
    __half* new_v_f16 = NULL;
    float* new_gemm_out_f32 = NULL;
    float* new_pool_out_f32 = NULL;
    uint32_t* new_h_meta = NULL;
    uint32_t* new_d_meta = NULL;
    int ok = 1;

    if (grow_tokens) {
        if (cudaMalloc((void**)&new_hidden_f32, (size_t)new_token_cap * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&new_act_f16, (size_t)new_token_cap * max_act_cols * sizeof(__half)) != cudaSuccess ||
            cudaMalloc((void**)&new_qkv_f32, (size_t)new_token_cap * qkv_dim * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&new_q_f16, (size_t)new_token_cap * q_dim * sizeof(__half)) != cudaSuccess ||
            cudaMalloc((void**)&new_k_f16, (size_t)new_token_cap * kv_dim * sizeof(__half)) != cudaSuccess ||
            cudaMalloc((void**)&new_v_f16, (size_t)new_token_cap * kv_dim * sizeof(__half)) != cudaSuccess ||
            cudaMalloc((void**)&new_gemm_out_f32, (size_t)new_token_cap * max_gemm_out_cols * sizeof(float)) != cudaSuccess) {
            ok = 0;
        }
    }
    if (ok && grow_seqs) {
        if (cudaMalloc((void**)&new_pool_out_f32, (size_t)new_seq_cap * H * sizeof(float)) != cudaSuccess) {
            ok = 0;
        }
    }
    if (ok && grow_meta) {
        new_h_meta = (uint32_t*)malloc(need_u32 * sizeof(uint32_t));
        if (!new_h_meta ||
            cudaMalloc((void**)&new_d_meta, need_u32 * sizeof(uint32_t)) != cudaSuccess) {
            ok = 0;
        }
    }

    if (!ok) {
        if (new_hidden_f32) cudaFree(new_hidden_f32);
        if (new_act_f16) cudaFree(new_act_f16);
        if (new_qkv_f32) cudaFree(new_qkv_f32);
        if (new_q_f16) cudaFree(new_q_f16);
        if (new_k_f16) cudaFree(new_k_f16);
        if (new_v_f16) cudaFree(new_v_f16);
        if (new_gemm_out_f32) cudaFree(new_gemm_out_f32);
        if (new_pool_out_f32) cudaFree(new_pool_out_f32);
        if (new_d_meta) cudaFree(new_d_meta);
        if (new_h_meta) free(new_h_meta);
        return 0;
    }

    if (grow_tokens) {
        if (m->d_hidden_f32) cudaFree(m->d_hidden_f32);
        if (m->d_act_f16) cudaFree(m->d_act_f16);
        if (m->d_qkv_f32) cudaFree(m->d_qkv_f32);
        if (m->d_q_f16) cudaFree(m->d_q_f16);
        if (m->d_k_f16) cudaFree(m->d_k_f16);
        if (m->d_v_f16) cudaFree(m->d_v_f16);
        if (m->d_gemm_out_f32) cudaFree(m->d_gemm_out_f32);
        m->d_hidden_f32 = new_hidden_f32;
        m->d_act_f16 = new_act_f16;
        m->d_qkv_f32 = new_qkv_f32;
        m->d_q_f16 = new_q_f16;
        m->d_k_f16 = new_k_f16;
        m->d_v_f16 = new_v_f16;
        m->d_gemm_out_f32 = new_gemm_out_f32;
        m->token_cap = new_token_cap;
    }
    if (grow_seqs) {
        if (m->d_pool_out_f32) cudaFree(m->d_pool_out_f32);
        m->d_pool_out_f32 = new_pool_out_f32;
        m->seq_cap = new_seq_cap;
    }
    if (grow_meta) {
        if (m->d_meta) cudaFree(m->d_meta);
        if (m->h_meta) free(m->h_meta);
        m->d_meta = new_d_meta;
        m->h_meta = new_h_meta;
        m->meta_cap_u32 = need_u32;
    }
    return 1;
}

static void enc_cuda_gemm_f16_f16_f32(
    CudaEncoderModel* m,
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    if (g_cublaslt.ready) {
        const CgCublasLtCacheEntry* entry = cg_cublaslt_cache_get_ex(
            &m->lt_cache, N, K, M, N,
            PRISM_CUDA_R_16F, PRISM_CUDA_R_16F, PRISM_CUBLAS_COMPUTE_32F,
            PRISM_CUBLAS_OP_T, PRISM_CUBLAS_OP_N,
            m->cublaslt_workspace_bytes,
            NULL, NULL);
        if (entry) {
            float alpha = 1.0f;
            float beta = 0.0f;
            if (g_cublaslt.matmul(
                    g_cublaslt.handle, entry->op_desc,
                    &alpha,
                    d_b, entry->a_desc,
                    d_a, entry->b_desc,
                    &beta,
                    d_c, entry->c_desc,
                    d_c, entry->c_desc,
                    &entry->algo,
                    m->d_cublaslt_workspace, m->cublaslt_workspace_bytes,
                    m->stream) == 0) {
                return;
            }
        }
    }
    dim3 block(16u, 16u, 1u);
    dim3 grid((N + 15u) / 16u, (M + 15u) / 16u, 1u);
    ck_enc_gemm_f16_f16_f32_fallback<<<grid, block, 0, m->stream>>>(d_a, d_b, d_c, M, N, K);
}

static uint64_t cuda_enc_create(const PrismEncoderModelDesc* desc) {
    const size_t min_desc_size = offsetof(PrismEncoderModelDesc, pos_offset);
    if (!desc || desc->struct_size < min_desc_size ||
        desc->abi_version != PRISM_ENCODER_ABI_VERSION) {
        return 0ull;
    }
    const uint32_t pos_offset =
        (desc->struct_size >= offsetof(PrismEncoderModelDesc, pos_offset) + sizeof(desc->pos_offset))
            ? desc->pos_offset
            : 0u;
    if (desc->arch_kind > PRISM_ENCODER_ARCH_MODERNBERT ||
        desc->vocab_size == 0u || desc->hidden_size == 0u || desc->num_layers == 0u ||
        desc->num_q_heads == 0u || desc->num_kv_heads == 0u || desc->head_dim == 0u ||
        desc->head_dim > PRISM_ENCODER_MAX_HEAD_DIM ||
        (desc->num_q_heads % desc->num_kv_heads) != 0u ||
        !desc->word_emb || !desc->emb_ln_w || !desc->layers) {
        return 0ull;
    }
    if (desc->arch_kind == PRISM_ENCODER_ARCH_BERT) {
        if (desc->max_pos == 0u || !desc->pos_emb) return 0ull;
    } else {
        if ((desc->head_dim % 2u) != 0u || !desc->final_ln_w) return 0ull;
    }

    ensure_cublaslt_loaded();

    CudaEncoderModel* m = (CudaEncoderModel*)calloc(1u, sizeof(CudaEncoderModel));
    if (!m) return 0ull;
#ifdef _WIN32
    InitializeSRWLock(&m->mutex);
#else
    pthread_mutex_init(&m->mutex, NULL);
#endif
    if (cudaStreamCreate(&m->stream) != cudaSuccess) {
        enc_cuda_free_model(m);
        return 0ull;
    }
    if (g_cublaslt.ready) {
        const size_t enc_ws_bytes = 4ull * 1024ull * 1024ull;
        if (cudaMalloc(&m->d_cublaslt_workspace, enc_ws_bytes) == cudaSuccess) {
            m->cublaslt_workspace_bytes = enc_ws_bytes;
        } else {
            m->d_cublaslt_workspace = NULL;
            m->cublaslt_workspace_bytes = 0u;
        }
    }

    uint32_t H = desc->hidden_size;
    uint32_t q_dim = desc->num_q_heads * desc->head_dim;
    uint32_t kv_dim = desc->num_kv_heads * desc->head_dim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;

    m->arch_kind = desc->arch_kind;
    m->vocab_size = desc->vocab_size;
    m->hidden_size = H;
    m->num_layers = desc->num_layers;
    m->num_q_heads = desc->num_q_heads;
    m->num_kv_heads = desc->num_kv_heads;
    m->head_dim = desc->head_dim;
    m->max_pos = desc->max_pos;
    m->pos_offset = pos_offset;
    m->type_vocab_size = desc->type_vocab_size;
    m->eps = desc->eps;

    uint16_t* scratch_h = NULL;
    size_t scratch_cap = 0u;
    int ok = 1;

    ok = ok && enc_cuda_upload_f16(desc->word_emb, (size_t)desc->vocab_size * H, &m->d_word_emb, &scratch_h, &scratch_cap);
    if (desc->pos_emb && desc->max_pos > 0u) {
        ok = ok && enc_cuda_upload_f16(desc->pos_emb, (size_t)desc->max_pos * H, &m->d_pos_emb, &scratch_h, &scratch_cap);
    }
    if (desc->type_emb && desc->type_vocab_size > 0u) {
        ok = ok && enc_cuda_upload_f16(desc->type_emb, (size_t)desc->type_vocab_size * H, &m->d_type_emb, &scratch_h, &scratch_cap);
    }
    ok = ok && enc_cuda_upload_f32(desc->emb_ln_w, H, &m->d_emb_ln_w);
    ok = ok && enc_cuda_upload_f32(desc->emb_ln_b, H, &m->d_emb_ln_b);
    ok = ok && enc_cuda_upload_f32(desc->final_ln_w, H, &m->d_final_ln_w);
    ok = ok && enc_cuda_upload_f32(desc->final_ln_b, H, &m->d_final_ln_b);

    m->layers = (CudaEncoderLayer*)calloc(desc->num_layers, sizeof(CudaEncoderLayer));
    if (!m->layers) ok = 0;

    uint32_t max_inter = 0u;
    for (uint32_t l = 0u; ok && l < desc->num_layers; ++l) {
        const PrismEncoderLayerDesc* ld = &desc->layers[l];
        if (ld->struct_size < sizeof(PrismEncoderLayerDesc) ||
            ld->inter_dim == 0u || !ld->qkv_w || !ld->o_w || !ld->ffn1_w || !ld->ffn2_w) {
            ok = 0;
            break;
        }
        if (desc->arch_kind == PRISM_ENCODER_ARCH_BERT) {
            if (!ld->attn_out_ln_w || !ld->ffn_out_ln_w) { ok = 0; break; }
        } else {
            if (!ld->mlp_norm_w || (l > 0u && !ld->attn_norm_w)) { ok = 0; break; }
        }
        if (ld->inter_dim > max_inter) max_inter = ld->inter_dim;

        CudaEncoderLayer* dst = &m->layers[l];
        dst->is_global = ld->is_global;
        dst->sliding_window = ld->sliding_window;
        dst->inter_dim = ld->inter_dim;
        dst->rope_theta = ld->rope_theta;

        uint32_t ffn1_out = (desc->arch_kind == PRISM_ENCODER_ARCH_MODERNBERT)
            ? (ld->inter_dim * 2u) : ld->inter_dim;

        ok = ok && enc_cuda_upload_f32(ld->attn_norm_w, H, &dst->d_attn_norm_w);
        ok = ok && enc_cuda_upload_f32(ld->attn_norm_b, H, &dst->d_attn_norm_b);
        ok = ok && enc_cuda_upload_f16(ld->qkv_w, (size_t)qkv_dim * H, &dst->d_qkv_w, &scratch_h, &scratch_cap);
        ok = ok && enc_cuda_upload_f32(ld->qkv_b, qkv_dim, &dst->d_qkv_b);
        ok = ok && enc_cuda_upload_f16(ld->o_w, (size_t)H * q_dim, &dst->d_o_w, &scratch_h, &scratch_cap);
        ok = ok && enc_cuda_upload_f32(ld->o_b, H, &dst->d_o_b);
        ok = ok && enc_cuda_upload_f32(ld->attn_out_ln_w, H, &dst->d_attn_out_ln_w);
        ok = ok && enc_cuda_upload_f32(ld->attn_out_ln_b, H, &dst->d_attn_out_ln_b);
        ok = ok && enc_cuda_upload_f32(ld->mlp_norm_w, H, &dst->d_mlp_norm_w);
        ok = ok && enc_cuda_upload_f32(ld->mlp_norm_b, H, &dst->d_mlp_norm_b);
        ok = ok && enc_cuda_upload_f16(ld->ffn1_w, (size_t)ffn1_out * H, &dst->d_ffn1_w, &scratch_h, &scratch_cap);
        ok = ok && enc_cuda_upload_f32(ld->ffn1_b, ffn1_out, &dst->d_ffn1_b);
        ok = ok && enc_cuda_upload_f16(ld->ffn2_w, (size_t)H * ld->inter_dim, &dst->d_ffn2_w, &scratch_h, &scratch_cap);
        ok = ok && enc_cuda_upload_f32(ld->ffn2_b, H, &dst->d_ffn2_b);
        ok = ok && enc_cuda_upload_f32(ld->ffn_out_ln_w, H, &dst->d_ffn_out_ln_w);
        ok = ok && enc_cuda_upload_f32(ld->ffn_out_ln_b, H, &dst->d_ffn_out_ln_b);
    }
    free(scratch_h);
    m->max_inter_dim = max_inter;

    if (!ok) {
        enc_cuda_free_model(m);
        return 0ull;
    }

    PRISM_MUTEX_LOCK(&g_cuda_enc_table_mutex);
    int slot = -1;
    for (int i = 0; i < PRISM_CUDA_ENC_MAX_MODELS; ++i) {
        if (!g_cuda_enc_models[i]) { slot = i; break; }
    }
    if (slot < 0) {
        PRISM_MUTEX_UNLOCK(&g_cuda_enc_table_mutex);
        enc_cuda_free_model(m);
        return 0ull;
    }
    uint64_t hid = g_cuda_enc_next_id++;
    m->handle = hid;
    g_cuda_enc_models[slot] = m;
    PRISM_MUTEX_UNLOCK(&g_cuda_enc_table_mutex);
    return hid;
}

static void cuda_enc_destroy(uint64_t handle) {
    if (handle == 0ull) return;
    CudaEncoderModel* found = NULL;
    PRISM_MUTEX_LOCK(&g_cuda_enc_table_mutex);
    for (int i = 0; i < PRISM_CUDA_ENC_MAX_MODELS; ++i) {
        if (g_cuda_enc_models[i] && g_cuda_enc_models[i]->handle == handle) {
            found = g_cuda_enc_models[i];
            g_cuda_enc_models[i] = NULL;
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_enc_table_mutex);
    if (found) enc_cuda_free_model(found);
}

static CudaEncoderModel* cuda_enc_lookup(uint64_t handle) {
    if (handle == 0ull) return NULL;
    CudaEncoderModel* found = NULL;
    PRISM_MUTEX_LOCK(&g_cuda_enc_table_mutex);
    for (int i = 0; i < PRISM_CUDA_ENC_MAX_MODELS; ++i) {
        if (g_cuda_enc_models[i] && g_cuda_enc_models[i]->handle == handle) {
            found = g_cuda_enc_models[i];
            break;
        }
    }
    PRISM_MUTEX_UNLOCK(&g_cuda_enc_table_mutex);
    return found;
}

static int32_t cuda_enc_forward_batch(
    uint64_t handle,
    const uint32_t* token_ids,
    const uint32_t* token_type_ids,
    const uint32_t* seq_offsets,
    uint32_t num_seqs,
    uint32_t pool_mode,
    uint32_t target_dims,
    float* out_buf
) {
    CudaEncoderModel* m = cuda_enc_lookup(handle);
    if (!m || !token_ids || !seq_offsets || !out_buf || num_seqs == 0u ||
        pool_mode > PRISM_ENCODER_POOL_RAW_ALL) {
        return PRISM_HAL_ERR_INVALID;
    }
    if (seq_offsets[0] != 0u) return PRISM_HAL_ERR_INVALID;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        if (seq_offsets[s + 1u] <= seq_offsets[s]) return PRISM_HAL_ERR_INVALID;
    }
    uint32_t total_tokens = seq_offsets[num_seqs];
    if (total_tokens == 0u) return PRISM_HAL_ERR_INVALID;

    PRISM_MUTEX_LOCK(&m->mutex);
    if (!enc_cuda_ensure_scratch(m, total_tokens, num_seqs)) {
        PRISM_MUTEX_UNLOCK(&m->mutex);
        return PRISM_HAL_ERR_NOMEM;
    }

    uint32_t max_seq_len = 0u;
    uint32_t num_tiles = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        uint32_t slen = seq_offsets[s + 1u] - seq_offsets[s];
        if (slen > max_seq_len) max_seq_len = slen;
        num_tiles += (slen + 31u) / 32u;
    }

    size_t off_tok = 0ull;
    size_t off_ty = (size_t)total_tokens;
    size_t off_seq = off_ty + (size_t)total_tokens;
    size_t off_pos = off_seq + (size_t)total_tokens;
    size_t off_so = off_pos + (size_t)total_tokens;
    size_t off_tile_seq = off_so + (size_t)(num_seqs + 1u);
    size_t off_tile_q_start = off_tile_seq + (size_t)num_tiles;
    size_t total_u32 = off_tile_q_start + (size_t)num_tiles;

    uint32_t* hm = m->h_meta;
    memcpy(hm + off_tok, token_ids, (size_t)total_tokens * sizeof(uint32_t));
    if (token_type_ids) {
        memcpy(hm + off_ty, token_type_ids, (size_t)total_tokens * sizeof(uint32_t));
    }
    memcpy(hm + off_so, seq_offsets, (size_t)(num_seqs + 1u) * sizeof(uint32_t));
    uint32_t tile_cursor = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        uint32_t beg = seq_offsets[s];
        uint32_t end = seq_offsets[s + 1u];
        uint32_t slen = end - beg;
        for (uint32_t q0 = 0u; q0 < slen; q0 += 32u) {
            hm[off_tile_seq + tile_cursor] = s;
            hm[off_tile_q_start + tile_cursor] = q0;
            ++tile_cursor;
        }
        for (uint32_t g = beg; g < end; ++g) {
            hm[off_seq + g] = s;
            hm[off_pos + g] = g - beg;
        }
    }

    if (cudaMemcpyAsync(m->d_meta, hm, total_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&m->mutex);
        return PRISM_HAL_ERR_RUNTIME;
    }

    const uint32_t* d_tok = m->d_meta + off_tok;
    const uint32_t* d_ty = m->d_meta + off_ty;
    const uint32_t* d_seq_idx = m->d_meta + off_seq;
    const uint32_t* d_local_pos = m->d_meta + off_pos;
    const uint32_t* d_seq_offsets = m->d_meta + off_so;
    const uint32_t* d_tile_seq_idx = m->d_meta + off_tile_seq;
    const uint32_t* d_tile_q_start = m->d_meta + off_tile_q_start;
    const int use_fa2 = (m->head_dim > 0u && m->head_dim <= 128u &&
                         (m->head_dim & 15u) == 0u &&
                         max_seq_len >= 16u && num_tiles > 0u) ? 1 : 0;

    uint32_t H = m->hidden_size;
    uint32_t q_dim = m->num_q_heads * m->head_dim;
    uint32_t kv_dim = m->num_kv_heads * m->head_dim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);
    int is_mb = (m->arch_kind == PRISM_ENCODER_ARCH_MODERNBERT) ? 1 : 0;
    uint32_t first_write_act = (!is_mb || m->layers[0].d_attn_norm_w == NULL) ? 1u : 0u;

    cudaError_t err = cudaSuccess;
    ck_enc_embed_ln<<<total_tokens, 256, 0, m->stream>>>(
        d_tok, d_ty, d_local_pos,
        m->d_word_emb, m->d_pos_emb, m->d_type_emb,
        m->d_emb_ln_w, m->d_emb_ln_b,
        m->d_hidden_f32, m->d_act_f16,
        total_tokens, H, m->vocab_size, m->max_pos, m->pos_offset, m->type_vocab_size,
        m->arch_kind, (token_type_ids != NULL) ? 1u : 0u, first_write_act, m->eps);
    err = cudaGetLastError();

    for (uint32_t l = 0u; err == cudaSuccess && l < m->num_layers; ++l) {
        const CudaEncoderLayer* lb = &m->layers[l];
        if (is_mb && lb->d_attn_norm_w != NULL) {
            ck_enc_ln<<<total_tokens, 256, 0, m->stream>>>(
                m->d_hidden_f32, lb->d_attn_norm_w, lb->d_attn_norm_b, m->d_act_f16,
                total_tokens, H, 0u, 1u, m->eps);
        } else if (is_mb && l > 0u) {
            size_t cnt = (size_t)total_tokens * H;
            uint32_t blk = (uint32_t)((cnt + 255ull) / 256ull);
            ck_enc_f32_to_f16<<<blk, 256, 0, m->stream>>>(m->d_hidden_f32, m->d_act_f16, cnt);
        }

        enc_cuda_gemm_f16_f16_f32(m, m->d_act_f16, lb->d_qkv_w, m->d_qkv_f32, total_tokens, qkv_dim, H);

        ck_enc_bias_rope_qkv<<<total_tokens, 256, 0, m->stream>>>(
            m->d_qkv_f32, lb->d_qkv_b, d_local_pos,
            m->d_q_f16, m->d_k_f16, m->d_v_f16,
            total_tokens, m->num_q_heads, m->num_kv_heads, m->head_dim, qkv_dim,
            is_mb ? 1u : 0u, lb->rope_theta);

        if (use_fa2) {
            dim3 fa2_grid(num_tiles, m->num_q_heads, 1u);
            ck_enc_bidir_varlen_fa2<<<fa2_grid, 128, 0, m->stream>>>(
                m->d_q_f16, m->d_k_f16, m->d_v_f16,
                d_tile_seq_idx, d_tile_q_start, d_seq_offsets,
                m->d_act_f16,
                num_tiles, m->num_q_heads, m->num_kv_heads, m->head_dim,
                is_mb ? lb->is_global : 1u, lb->sliding_window / 2u, attn_scale);
        } else {
            dim3 attn_grid(total_tokens, m->num_q_heads, 1u);
            ck_enc_bidir_varlen_attn<<<attn_grid, 32, 0, m->stream>>>(
                m->d_q_f16, m->d_k_f16, m->d_v_f16,
                d_seq_idx, d_local_pos, d_seq_offsets,
                m->d_act_f16,
                total_tokens, m->num_q_heads, m->num_kv_heads, m->head_dim,
                is_mb ? lb->is_global : 1u, lb->sliding_window / 2u, attn_scale);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) break;

        enc_cuda_gemm_f16_f16_f32(m, m->d_act_f16, lb->d_o_w, m->d_gemm_out_f32, total_tokens, H, q_dim);

        ck_enc_bias_residual_ln<<<total_tokens, 256, 0, m->stream>>>(
            m->d_hidden_f32, m->d_gemm_out_f32, lb->d_o_b,
            is_mb ? lb->d_mlp_norm_w : lb->d_attn_out_ln_w,
            is_mb ? lb->d_mlp_norm_b : lb->d_attn_out_ln_b,
            m->d_act_f16,
            total_tokens, H, 1u, is_mb ? 1u : 0u, m->eps);

        uint32_t ffn1_out = is_mb ? (lb->inter_dim * 2u) : lb->inter_dim;
        enc_cuda_gemm_f16_f16_f32(m, m->d_act_f16, lb->d_ffn1_w, m->d_gemm_out_f32, total_tokens, ffn1_out, H);

        size_t act_elems = (size_t)total_tokens * lb->inter_dim;
        uint32_t act_blocks = (uint32_t)((act_elems + 255ull) / 256ull);
        ck_enc_bias_gelu_or_geglu<<<act_blocks, 256, 0, m->stream>>>(
            m->d_gemm_out_f32, lb->d_ffn1_b, m->d_act_f16,
            total_tokens, lb->inter_dim, is_mb ? 1u : 0u);

        enc_cuda_gemm_f16_f16_f32(m, m->d_act_f16, lb->d_ffn2_w, m->d_gemm_out_f32, total_tokens, H, lb->inter_dim);

        if (!is_mb) {
            ck_enc_bias_residual_ln<<<total_tokens, 256, 0, m->stream>>>(
                m->d_hidden_f32, m->d_gemm_out_f32, lb->d_ffn2_b,
                lb->d_ffn_out_ln_w, lb->d_ffn_out_ln_b,
                m->d_act_f16,
                total_tokens, H, (l + 1u < m->num_layers) ? 1u : 0u, 0u, m->eps);
        } else {
            size_t h_elems = (size_t)total_tokens * H;
            uint32_t res_blocks = (uint32_t)((h_elems + 255ull) / 256ull);
            ck_enc_bias_residual<<<res_blocks, 256, 0, m->stream>>>(
                m->d_hidden_f32, m->d_gemm_out_f32, lb->d_ffn2_b, total_tokens, H);
        }
        err = cudaGetLastError();
    }

    if (err == cudaSuccess && is_mb) {
        ck_enc_ln<<<total_tokens, 256, 0, m->stream>>>(
            m->d_hidden_f32, m->d_final_ln_w, m->d_final_ln_b, m->d_act_f16,
            total_tokens, H, 1u, 0u, m->eps);
        err = cudaGetLastError();
    }

    uint32_t out_dim = H;
    if (pool_mode == PRISM_ENCODER_POOL_MEAN_L2 && target_dims > 0u && target_dims < H) {
        out_dim = target_dims;
    }

    if (err == cudaSuccess) {
        if (pool_mode == PRISM_ENCODER_POOL_RAW_ALL) {
            err = cudaGetLastError();
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(out_buf, m->d_hidden_f32, (size_t)total_tokens * H * sizeof(float),
                                      cudaMemcpyDeviceToHost, m->stream);
            }
        } else {
            ck_enc_pool_output<<<num_seqs, 256, 0, m->stream>>>(
                m->d_hidden_f32, d_seq_offsets, m->d_pool_out_f32,
                num_seqs, H, out_dim, pool_mode);
            err = cudaGetLastError();
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(out_buf, m->d_pool_out_f32, (size_t)num_seqs * out_dim * sizeof(float),
                                      cudaMemcpyDeviceToHost, m->stream);
            }
        }
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(m->stream);
    }
    PRISM_MUTEX_UNLOCK(&m->mutex);
    return (err == cudaSuccess) ? PRISM_HAL_OK : PRISM_HAL_ERR_RUNTIME;
}

static const PrismEncoderGraphVTable g_cuda_encoder_vtable = {
    (uint32_t)sizeof(PrismEncoderGraphVTable),
    PRISM_ENCODER_ABI_VERSION,
    cuda_enc_create,
    cuda_enc_destroy,
    cuda_enc_forward_batch
};

#endif /* PRISM_HAL_CUDA_ENCODER_GRAPH_CUH */
