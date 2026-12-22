#ifndef __STDC_WANT_LIB_EXT1__
#define __STDC_WANT_LIB_EXT1__ 1
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "../prism_hal.h"
#include "../prism_hal_encoder_graph.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t num_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t max_pos;
    uint32_t type_vocab_size;
    uint32_t arch_kind;
    uint32_t has_type_emb;
    uint32_t has_type_ids;
    uint32_t has_ln_b;
    uint32_t write_act_f16;
    float eps;
    uint32_t pos_offset;
} EncEmbedLnParams;

typedef struct {
    uint32_t num_tokens;
    uint32_t hidden_size;
    uint32_t has_ln_b;
    uint32_t write_hidden_f32;
    uint32_t write_act_f16;
    float eps;
} EncLnParams;

typedef struct {
    uint32_t num_tokens;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t qkv_dim;
    uint32_t has_bias;
    uint32_t apply_rope;
    float rope_theta;
} EncQkvParams;

typedef struct {
    uint32_t num_tokens;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t is_global;
    uint32_t half_win;
    float scale;
    uint32_t num_tiles;
} EncAttnParams;

typedef struct {
    uint32_t num_tokens;
    uint32_t hidden_size;
    uint32_t has_bias;
    uint32_t has_ln_b;
    uint32_t write_act_f16;
    uint32_t pre_ln_mode;
    float eps;
    uint32_t _pad0;
} EncResLnParams;

typedef struct {
    uint32_t num_tokens;
    uint32_t hidden_size;
    uint32_t has_bias;
    uint32_t _pad0;
} EncResParams;

typedef struct {
    uint32_t num_tokens;
    uint32_t inter_dim;
    uint32_t has_bias;
    uint32_t is_geglu;
} EncActParams;

typedef struct {
    uint32_t num_seqs;
    uint32_t hidden_size;
    uint32_t out_dim;
    uint32_t pool_mode;
} EncPoolParams;

static NSString* const kPrismEncoderMslSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct EncEmbedLnParams {\n"
"    uint num_tokens;\n"
"    uint hidden_size;\n"
"    uint vocab_size;\n"
"    uint max_pos;\n"
"    uint type_vocab_size;\n"
"    uint arch_kind;\n"
"    uint has_type_emb;\n"
"    uint has_type_ids;\n"
"    uint has_ln_b;\n"
"    uint write_act_f16;\n"
"    float eps;\n"
"    uint pos_offset;\n"
"};\n"
"struct EncLnParams {\n"
"    uint num_tokens;\n"
"    uint hidden_size;\n"
"    uint has_ln_b;\n"
"    uint write_hidden_f32;\n"
"    uint write_act_f16;\n"
"    float eps;\n"
"};\n"
"struct EncQkvParams {\n"
"    uint num_tokens;\n"
"    uint q_heads;\n"
"    uint kv_heads;\n"
"    uint head_dim;\n"
"    uint qkv_dim;\n"
"    uint has_bias;\n"
"    uint apply_rope;\n"
"    float rope_theta;\n"
"};\n"
"struct EncAttnParams {\n"
"    uint num_tokens;\n"
"    uint q_heads;\n"
"    uint kv_heads;\n"
"    uint head_dim;\n"
"    uint is_global;\n"
"    uint half_win;\n"
"    float scale;\n"
"    uint num_tiles;\n"
"};\n"
"struct EncResLnParams {\n"
"    uint num_tokens;\n"
"    uint hidden_size;\n"
"    uint has_bias;\n"
"    uint has_ln_b;\n"
"    uint write_act_f16;\n"
"    uint pre_ln_mode;\n"
"    float eps;\n"
"    uint pos_offset;\n"
"};\n"
"struct EncResParams {\n"
"    uint num_tokens;\n"
"    uint hidden_size;\n"
"    uint has_bias;\n"
"    uint _pad0;\n"
"};\n"
"struct EncActParams {\n"
"    uint num_tokens;\n"
"    uint inter_dim;\n"
"    uint has_bias;\n"
"    uint is_geglu;\n"
"};\n"
"struct EncPoolParams {\n"
"    uint num_seqs;\n"
"    uint hidden_size;\n"
"    uint out_dim;\n"
"    uint pool_mode;\n"
"};\n"
"\n"
"inline float enc_tg_sum(threadgroup float* smem, uint tid, float val) {\n"
"    smem[tid] = val;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = 128u; s > 0u; s >>= 1) {\n"
"        if (tid < s) smem[tid] += smem[tid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    float total = smem[0];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    return total;\n"
"}\n"
"\n"
"inline float enc_erf(float x) {\n"
"    float ax = fabs(x);\n"
"    if (ax >= 6.0f) return (x >= 0.0f) ? 1.0f : -1.0f;\n"
"    float t = 1.0f / (1.0f + 0.3275911f * ax);\n"
"    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;\n"
"    float res = 1.0f - poly * exp(-ax * ax);\n"
"    return (x >= 0.0f) ? res : -res;\n"
"}\n"
"\n"
"kernel void enc_embed_ln(\n"
"    device const uint* token_ids [[buffer(0)]],\n"
"    device const uint* token_type_ids [[buffer(1)]],\n"
"    device const uint* token_local_pos [[buffer(2)]],\n"
"    device const half* word_emb [[buffer(3)]],\n"
"    device const half* pos_emb [[buffer(4)]],\n"
"    device const half* type_emb [[buffer(5)]],\n"
"    device const float* ln_w [[buffer(6)]],\n"
"    device const float* ln_b [[buffer(7)]],\n"
"    device float* hidden_f32 [[buffer(8)]],\n"
"    device half* act_f16 [[buffer(9)]],\n"
"    constant EncEmbedLnParams& p [[buffer(10)]],\n"
"    uint tg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    if (tg >= p.num_tokens) return;\n"
"    uint H = p.hidden_size;\n"
"    uint wid = min(token_ids[tg], p.vocab_size - 1u);\n"
"    uint pid = 0u;\n"
"    if (p.arch_kind == 0u) {\n"
"        uint local_pos = token_local_pos[tg];\n"
"        pid = (p.pos_offset < p.max_pos && local_pos < (p.max_pos - p.pos_offset))\n"
"            ? (local_pos + p.pos_offset)\n"
"            : (p.max_pos - 1u);\n"
"    }\n"
"    uint ty = (p.arch_kind == 0u && p.has_type_emb != 0u)\n"
"        ? min((p.has_type_ids != 0u) ? token_type_ids[tg] : 0u, p.type_vocab_size - 1u)\n"
"        : 0u;\n"
"    device float* row = hidden_f32 + tg * H;\n"
"    float local_sum = 0.0f;\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float v = float(word_emb[wid * H + d]);\n"
"        if (p.arch_kind == 0u) {\n"
"            v += float(pos_emb[pid * H + d]);\n"
"            if (p.has_type_emb != 0u) v += float(type_emb[ty * H + d]);\n"
"        }\n"
"        row[d] = v;\n"
"        local_sum += v;\n"
"    }\n"
"    threadgroup float smem[256];\n"
"    float mean = enc_tg_sum(smem, tid, local_sum) / float(H);\n"
"    float local_var = 0.0f;\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float diff = row[d] - mean;\n"
"        local_var += diff * diff;\n"
"    }\n"
"    float inv_std = rsqrt(enc_tg_sum(smem, tid, local_var) / float(H) + p.eps);\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float val = (row[d] - mean) * inv_std * ln_w[d];\n"
"        if (p.has_ln_b != 0u) val += ln_b[d];\n"
"        row[d] = val;\n"
"        if (p.write_act_f16 != 0u) act_f16[tg * H + d] = half(val);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_ln(\n"
"    device float* hidden_f32 [[buffer(0)]],\n"
"    device const float* ln_w [[buffer(1)]],\n"
"    device const float* ln_b [[buffer(2)]],\n"
"    device half* act_f16 [[buffer(3)]],\n"
"    constant EncLnParams& p [[buffer(4)]],\n"
"    uint tg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    if (tg >= p.num_tokens) return;\n"
"    uint H = p.hidden_size;\n"
"    device float* row = hidden_f32 + tg * H;\n"
"    float local_sum = 0.0f;\n"
"    for (uint d = tid; d < H; d += 256u) local_sum += row[d];\n"
"    threadgroup float smem[256];\n"
"    float mean = enc_tg_sum(smem, tid, local_sum) / float(H);\n"
"    float local_var = 0.0f;\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float diff = row[d] - mean;\n"
"        local_var += diff * diff;\n"
"    }\n"
"    float inv_std = rsqrt(enc_tg_sum(smem, tid, local_var) / float(H) + p.eps);\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float val = (row[d] - mean) * inv_std * ln_w[d];\n"
"        if (p.has_ln_b != 0u) val += ln_b[d];\n"
"        if (p.write_hidden_f32 != 0u) row[d] = val;\n"
"        if (p.write_act_f16 != 0u) act_f16[tg * H + d] = half(val);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_f32_to_f16(\n"
"    device const float* src [[buffer(0)]],\n"
"    device half* dst [[buffer(1)]],\n"
"    constant uint& count [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid < count) dst[gid] = half(src[gid]);\n"
"}\n"
"\n"
"kernel void enc_bias_rope_qkv(\n"
"    device const float* qkv_f32 [[buffer(0)]],\n"
"    device const float* qkv_b [[buffer(1)]],\n"
"    device const uint* token_local_pos [[buffer(2)]],\n"
"    device half* q_f16 [[buffer(3)]],\n"
"    device half* k_f16 [[buffer(4)]],\n"
"    device half* v_f16 [[buffer(5)]],\n"
"    constant EncQkvParams& p [[buffer(6)]],\n"
"    uint tg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    if (tg >= p.num_tokens) return;\n"
"    uint q_dim = p.q_heads * p.head_dim;\n"
"    uint kv_dim = p.kv_heads * p.head_dim;\n"
"    device const float* src = qkv_f32 + tg * p.qkv_dim;\n"
"    if (p.apply_rope != 0u) {\n"
"        uint half_hd = p.head_dim >> 1;\n"
"        float pos = float(token_local_pos[tg]);\n"
"        uint total_q_pairs = p.q_heads * half_hd;\n"
"        for (uint idx = tid; idx < total_q_pairs; idx += 256u) {\n"
"            uint h = idx / half_hd;\n"
"            uint i = idx - h * half_hd;\n"
"            uint off0 = h * p.head_dim + i;\n"
"            uint off1 = off0 + half_hd;\n"
"            float x0 = src[off0] + (p.has_bias != 0u ? qkv_b[off0] : 0.0f);\n"
"            float x1 = src[off1] + (p.has_bias != 0u ? qkv_b[off1] : 0.0f);\n"
"            float freq = 1.0f / pow(p.rope_theta, float(2u * i) / float(p.head_dim));\n"
"            float c = 0.0f;\n"
"            float s = sincos(pos * freq, c);\n"
"            q_f16[tg * q_dim + off0] = half(x0 * c - x1 * s);\n"
"            q_f16[tg * q_dim + off1] = half(x0 * s + x1 * c);\n"
"        }\n"
"        uint total_k_pairs = p.kv_heads * half_hd;\n"
"        for (uint idx = tid; idx < total_k_pairs; idx += 256u) {\n"
"            uint h = idx / half_hd;\n"
"            uint i = idx - h * half_hd;\n"
"            uint off0 = h * p.head_dim + i;\n"
"            uint off1 = off0 + half_hd;\n"
"            float x0 = src[q_dim + off0] + (p.has_bias != 0u ? qkv_b[q_dim + off0] : 0.0f);\n"
"            float x1 = src[q_dim + off1] + (p.has_bias != 0u ? qkv_b[q_dim + off1] : 0.0f);\n"
"            float freq = 1.0f / pow(p.rope_theta, float(2u * i) / float(p.head_dim));\n"
"            float c = 0.0f;\n"
"            float s = sincos(pos * freq, c);\n"
"            k_f16[tg * kv_dim + off0] = half(x0 * c - x1 * s);\n"
"            k_f16[tg * kv_dim + off1] = half(x0 * s + x1 * c);\n"
"        }\n"
"    } else {\n"
"        for (uint d = tid; d < q_dim; d += 256u) {\n"
"            float val = src[d] + (p.has_bias != 0u ? qkv_b[d] : 0.0f);\n"
"            q_f16[tg * q_dim + d] = half(val);\n"
"        }\n"
"        for (uint d = tid; d < kv_dim; d += 256u) {\n"
"            float val = src[q_dim + d] + (p.has_bias != 0u ? qkv_b[q_dim + d] : 0.0f);\n"
"            k_f16[tg * kv_dim + d] = half(val);\n"
"        }\n"
"    }\n"
"    for (uint d = tid; d < kv_dim; d += 256u) {\n"
"        float val = src[q_dim + kv_dim + d] + (p.has_bias != 0u ? qkv_b[q_dim + kv_dim + d] : 0.0f);\n"
"        v_f16[tg * kv_dim + d] = half(val);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_bidir_varlen_attn(\n"
"    device const half* q_f16 [[buffer(0)]],\n"
"    device const half* k_f16 [[buffer(1)]],\n"
"    device const half* v_f16 [[buffer(2)]],\n"
"    device const uint* token_seq_idx [[buffer(3)]],\n"
"    device const uint* token_local_pos [[buffer(4)]],\n"
"    device const uint* seq_offsets [[buffer(5)]],\n"
"    device half* act_f16 [[buffer(6)]],\n"
"    constant EncAttnParams& p [[buffer(7)]],\n"
"    uint2 tg [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"    uint q_head = tg.x;\n"
"    uint g = tg.y;\n"
"    if (q_head >= p.q_heads || g >= p.num_tokens) return;\n"
"    uint heads_per_kv = p.q_heads / p.kv_heads;\n"
"    uint kv_head = q_head / heads_per_kv;\n"
"    uint q_dim = p.q_heads * p.head_dim;\n"
"    uint kv_dim = p.kv_heads * p.head_dim;\n"
"    uint q_off = q_head * p.head_dim;\n"
"    uint kv_off = kv_head * p.head_dim;\n"
"\n"
"    uint seq_idx = token_seq_idx[g];\n"
"    uint seq_start = seq_offsets[seq_idx];\n"
"    uint seq_end = seq_offsets[seq_idx + 1u];\n"
"    uint seq_len = seq_end - seq_start;\n"
"    uint local_pos = token_local_pos[g];\n"
"    uint j_start = (p.is_global != 0u) ? 0u : ((local_pos > p.half_win) ? (local_pos - p.half_win) : 0u);\n"
"    uint j_end = (p.is_global != 0u) ? seq_len : min(seq_len, local_pos + p.half_win + 1u);\n"
"\n"
"    uint num_reps = (p.head_dim + 31u) >> 5;\n"
"    float q_reg[16];\n"
"    float acc_reg[16];\n"
"    device const half* q_ptr = q_f16 + g * q_dim + q_off;\n"
"    for (uint r = 0u; r < num_reps; ++r) {\n"
"        uint d = lane + (r << 5);\n"
"        q_reg[r] = (d < p.head_dim) ? float(q_ptr[d]) : 0.0f;\n"
"        acc_reg[r] = 0.0f;\n"
"    }\n"
"\n"
"    float m_i = -INFINITY;\n"
"    float l_i = 0.0f;\n"
"    for (uint j = j_start; j < j_end; ++j) {\n"
"        uint kj_tok = seq_start + j;\n"
"        device const half* k_ptr = k_f16 + kj_tok * kv_dim + kv_off;\n"
"        device const half* v_ptr = v_f16 + kj_tok * kv_dim + kv_off;\n"
"        float dot = 0.0f;\n"
"        for (uint r = 0u; r < num_reps; ++r) {\n"
"            uint d = lane + (r << 5);\n"
"            if (d < p.head_dim) dot += q_reg[r] * float(k_ptr[d]);\n"
"        }\n"
"        float score = simd_sum(dot) * p.scale;\n"
"        float m_new = fmax(m_i, score);\n"
"        float alpha = (j == j_start) ? 0.0f : exp(m_i - m_new);\n"
"        float prob = exp(score - m_new);\n"
"        l_i = l_i * alpha + prob;\n"
"        for (uint r = 0u; r < num_reps; ++r) {\n"
"            uint d = lane + (r << 5);\n"
"            if (d < p.head_dim) acc_reg[r] = acc_reg[r] * alpha + prob * float(v_ptr[d]);\n"
"        }\n"
"        m_i = m_new;\n"
"    }\n"
"    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;\n"
"    device half* dst = act_f16 + g * q_dim + q_off;\n"
"    for (uint r = 0u; r < num_reps; ++r) {\n"
"        uint d = lane + (r << 5);\n"
"        if (d < p.head_dim) dst[d] = half(acc_reg[r] * inv_l);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_bidir_varlen_attn_fa2(\n"
"    device const half* q_f16 [[buffer(0)]],\n"
"    device const half* k_f16 [[buffer(1)]],\n"
"    device const half* v_f16 [[buffer(2)]],\n"
"    device const uint* tile_seq_idx [[buffer(3)]],\n"
"    device const uint* tile_q_start [[buffer(4)]],\n"
"    device const uint* seq_offsets [[buffer(5)]],\n"
"    device half* act_f16 [[buffer(6)]],\n"
"    constant EncAttnParams& p [[buffer(7)]],\n"
"    uint2 tg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sg [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"    uint q_head = tg.x;\n"
"    uint tile_idx = tg.y;\n"
"    if (q_head >= p.q_heads || tile_idx >= p.num_tiles) return;\n"
"    uint s = tile_seq_idx[tile_idx];\n"
"    uint q_local_start = tile_q_start[tile_idx];\n"
"    uint seq_start = seq_offsets[s];\n"
"    uint seq_end = seq_offsets[s + 1u];\n"
"    uint seq_len = seq_end - seq_start;\n"
"    if (q_local_start >= seq_len) return;\n"
"    uint q_tile_len = min(32u, seq_len - q_local_start);\n"
"\n"
"    uint heads_per_kv = p.q_heads / p.kv_heads;\n"
"    uint kv_head = q_head / heads_per_kv;\n"
"    uint hd = p.head_dim;\n"
"    uint d4 = hd >> 2;\n"
"    uint d_blocks = hd >> 3;\n"
"    ulong q_dim = ulong(p.q_heads) * ulong(hd);\n"
"    ulong kv_dim = ulong(p.kv_heads) * ulong(hd);\n"
"    ulong q_off = ulong(q_head) * ulong(hd);\n"
"    ulong kv_off = ulong(kv_head) * ulong(hd);\n"
"\n"
"    uint kv_start = 0u;\n"
"    uint kv_end = seq_len;\n"
"    if (p.is_global == 0u) {\n"
"        uint q_local_last = q_local_start + q_tile_len - 1u;\n"
"        kv_start = (q_local_start > p.half_win) ? (q_local_start - p.half_win) : 0u;\n"
"        kv_end = (p.half_win >= seq_len || q_local_last + 1u >= seq_len - p.half_win)\n"
"            ? seq_len\n"
"            : (q_local_last + p.half_win + 1u);\n"
"    }\n"
"\n"
"    /* ~24.1 KB SRAM (strictly <= 32 KB Metal TG limit): BQ=32, BKV=32, HD<=128 */\n"
"    threadgroup half Q_sm[32 * 136];\n"
"    threadgroup half KV_sm[32 * 136];\n"
"    threadgroup float S_mat[32 * 32];\n"
"    threadgroup half P_sm[32 * 32];\n"
"    threadgroup float S_tmp_f[4 * 64];\n"
"    threadgroup float alpha_sm[32];\n"
"\n"
"    threadgroup float* my_f = S_tmp_f + sg * 64u;\n"
"    threadgroup half4* Q_sm4 = reinterpret_cast<threadgroup half4*>(Q_sm);\n"
"    threadgroup half4* KV_sm4 = reinterpret_cast<threadgroup half4*>(KV_sm);\n"
"\n"
"    uint lr = tid >> 2;\n"
"    uint c_lane = tid & 3u;\n"
"    if (lr < q_tile_len) {\n"
"        ulong q_base = ulong(seq_start + q_local_start + lr) * q_dim + q_off;\n"
"        device const half4* q_src4 = reinterpret_cast<device const half4*>(q_f16 + q_base);\n"
"        for (uint ld4 = c_lane; ld4 < d4; ld4 += 4u) {\n"
"            Q_sm4[lr * 34u + ld4] = q_src4[ld4];\n"
"        }\n"
"    } else {\n"
"        for (uint ld4 = c_lane; ld4 < d4; ld4 += 4u) {\n"
"            Q_sm4[lr * 34u + ld4] = half4(0.0h);\n"
"        }\n"
"    }\n"
"\n"
"    simdgroup_float8x8 O_acc[16];\n"
"    for (uint db = 0u; db < d_blocks; ++db) {\n"
"        O_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    }\n"
"    float m_row[8];\n"
"    float l_row[8];\n"
"    for (uint r = 0u; r < 8u; ++r) {\n"
"        m_row[r] = -INFINITY;\n"
"        l_row[r] = 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    for (uint k0 = kv_start; k0 < kv_end; k0 += 32u) {\n"
"        uint k_local_load = k0 + lr;\n"
"        if (k_local_load < kv_end) {\n"
"            ulong k_base = ulong(seq_start + k_local_load) * kv_dim + kv_off;\n"
"            device const half4* k_src4 = reinterpret_cast<device const half4*>(k_f16 + k_base);\n"
"            for (uint ld4 = c_lane; ld4 < d4; ld4 += 4u) {\n"
"                KV_sm4[lr * 34u + ld4] = k_src4[ld4];\n"
"            }\n"
"        } else {\n"
"            for (uint ld4 = c_lane; ld4 < d4; ld4 += 4u) {\n"
"                KV_sm4[lr * 34u + ld4] = half4(0.0h);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        simdgroup_float8x8 S_acc[4];\n"
"        for (uint j = 0u; j < 4u; ++j) {\n"
"            S_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"        }\n"
"        for (uint kk = 0u; kk < hd; kk += 8u) {\n"
"            simdgroup_half8x8 qf;\n"
"            simdgroup_load(qf, Q_sm + (sg * 8u) * 136u + kk, 136u);\n"
"            for (uint j = 0u; j < 4u; ++j) {\n"
"                simdgroup_half8x8 kf;\n"
"                simdgroup_load(kf, KV_sm + (j * 8u) * 136u + kk, 136u, ulong2(0, 0), true);\n"
"                simdgroup_multiply_accumulate(S_acc[j], qf, kf, S_acc[j]);\n"
"            }\n"
"        }\n"
"        for (uint j = 0u; j < 4u; ++j) {\n"
"            simdgroup_store(S_acc[j], S_mat + (sg * 8u) * 32u + j * 8u, 32u);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        bool sg_need_rescale = false;\n"
"        uint k_local = k0 + lane;\n"
"        bool valid_k = (k_local < kv_end);\n"
"        for (uint r = 0u; r < 8u; ++r) {\n"
"            uint row = sg * 8u + r;\n"
"            bool valid = (row < q_tile_len) && valid_k;\n"
"            if (valid && p.is_global == 0u) {\n"
"                uint q_local = q_local_start + row;\n"
"                uint dist = (q_local >= k_local) ? (q_local - k_local) : (k_local - q_local);\n"
"                valid = (dist <= p.half_win);\n"
"            }\n"
"            bool any_valid = simd_any(valid);\n"
"            float alpha_o = 1.0f;\n"
"            float p_val = 0.0f;\n"
"            if (any_valid) {\n"
"                float s_val = valid ? (S_mat[row * 32u + lane] * p.scale) : -INFINITY;\n"
"                float row_max = simd_max(s_val);\n"
"                bool had_prev = (l_row[r] > 0.0f);\n"
"                float m_new = had_prev ? max(m_row[r], row_max) : row_max;\n"
"                if (had_prev) {\n"
"                    alpha_o = exp(m_row[r] - m_new);\n"
"                    if (alpha_o != 1.0f) sg_need_rescale = true;\n"
"                }\n"
"                p_val = valid ? exp(s_val - m_new) : 0.0f;\n"
"                float row_sum = simd_sum(p_val);\n"
"                l_row[r] = had_prev ? (l_row[r] * alpha_o + row_sum) : row_sum;\n"
"                m_row[r] = m_new;\n"
"            }\n"
"            P_sm[row * 32u + lane] = half(p_val);\n"
"            if (lane == 0u) alpha_sm[row] = alpha_o;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        if (k_local_load < kv_end) {\n"
"            ulong v_base = ulong(seq_start + k_local_load) * kv_dim + kv_off;\n"
"            device const half4* v_src4 = reinterpret_cast<device const half4*>(v_f16 + v_base);\n"
"            for (uint ld4 = c_lane; ld4 < d4; ld4 += 4u) {\n"
"                KV_sm4[lr * 34u + ld4] = v_src4[ld4];\n"
"            }\n"
"        } else {\n"
"            for (uint ld4 = c_lane; ld4 < d4; ld4 += 4u) {\n"
"                KV_sm4[lr * 34u + ld4] = half4(0.0h);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        simdgroup_half8x8 pf[4];\n"
"        for (uint kk = 0u; kk < 4u; ++kk) {\n"
"            simdgroup_load(pf[kk], P_sm + (sg * 8u) * 32u + kk * 8u, 32u);\n"
"        }\n"
"        for (uint db = 0u; db < d_blocks; ++db) {\n"
"            if (sg_need_rescale) {\n"
"                simdgroup_store(O_acc[db], my_f, 8u);\n"
"                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"                for (uint e = lane; e < 64u; e += 32u) {\n"
"                    my_f[e] *= alpha_sm[sg * 8u + (e >> 3)];\n"
"                }\n"
"                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"                simdgroup_load(O_acc[db], my_f, 8u);\n"
"                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"            }\n"
"            for (uint kk = 0u; kk < 4u; ++kk) {\n"
"                simdgroup_half8x8 vf;\n"
"                simdgroup_load(vf, KV_sm + (kk * 8u) * 136u + db * 8u, 136u);\n"
"                simdgroup_multiply_accumulate(O_acc[db], pf[kk], vf, O_acc[db]);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    for (uint r = 0u; r < 8u; ++r) {\n"
"        if (lane == 0u) {\n"
"            float lr_val = l_row[r];\n"
"            alpha_sm[sg * 8u + r] = (lr_val > 0.0f && isfinite(lr_val)) ? (1.0f / lr_val) : 0.0f;\n"
"        }\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint db = 0u; db < d_blocks; ++db) {\n"
"        simdgroup_store(O_acc[db], my_f, 8u);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint e = lane; e < 64u; e += 32u) {\n"
"            uint lm = e >> 3;\n"
"            uint ln = e & 7u;\n"
"            uint row = sg * 8u + lm;\n"
"            if (row < q_tile_len) {\n"
"                float val = my_f[e] * alpha_sm[row];\n"
"                ulong out_off = ulong(seq_start + q_local_start + row) * q_dim + q_off + ulong(db * 8u + ln);\n"
"                act_f16[out_off] = half(val);\n"
"            }\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_bias_residual_ln(\n"
"    device float* hidden_f32 [[buffer(0)]],\n"
"    device const float* gemm_f32 [[buffer(1)]],\n"
"    device const float* bias [[buffer(2)]],\n"
"    device const float* ln_w [[buffer(3)]],\n"
"    device const float* ln_b [[buffer(4)]],\n"
"    device half* act_f16 [[buffer(5)]],\n"
"    constant EncResLnParams& p [[buffer(6)]],\n"
"    uint tg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    if (tg >= p.num_tokens) return;\n"
"    uint H = p.hidden_size;\n"
"    device float* h_row = hidden_f32 + tg * H;\n"
"    device const float* g_row = gemm_f32 + tg * H;\n"
"    float local_sum = 0.0f;\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float v = h_row[d] + g_row[d] + (p.has_bias != 0u ? bias[d] : 0.0f);\n"
"        h_row[d] = v;\n"
"        local_sum += v;\n"
"    }\n"
"    threadgroup float smem[256];\n"
"    float mean = enc_tg_sum(smem, tid, local_sum) / float(H);\n"
"    float local_var = 0.0f;\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float diff = h_row[d] - mean;\n"
"        local_var += diff * diff;\n"
"    }\n"
"    float inv_std = rsqrt(enc_tg_sum(smem, tid, local_var) / float(H) + p.eps);\n"
"    for (uint d = tid; d < H; d += 256u) {\n"
"        float normed = (h_row[d] - mean) * inv_std * ln_w[d];\n"
"        if (p.has_ln_b != 0u) normed += ln_b[d];\n"
"        if (p.pre_ln_mode == 0u) h_row[d] = normed;\n"
"        if (p.write_act_f16 != 0u) act_f16[tg * H + d] = half(normed);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_bias_residual(\n"
"    device float* hidden_f32 [[buffer(0)]],\n"
"    device const float* gemm_f32 [[buffer(1)]],\n"
"    device const float* bias [[buffer(2)]],\n"
"    constant EncResParams& p [[buffer(3)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint d = gid.x;\n"
"    uint g = gid.y;\n"
"    if (d >= p.hidden_size || g >= p.num_tokens) return;\n"
"    uint idx = g * p.hidden_size + d;\n"
"    hidden_f32[idx] += gemm_f32[idx] + (p.has_bias != 0u ? bias[d] : 0.0f);\n"
"}\n"
"\n"
"kernel void enc_bias_gelu_or_geglu(\n"
"    device const float* gemm_f32 [[buffer(0)]],\n"
"    device const float* bias [[buffer(1)]],\n"
"    device half* act_f16 [[buffer(2)]],\n"
"    constant EncActParams& p [[buffer(3)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint d = gid.x;\n"
"    uint g = gid.y;\n"
"    if (d >= p.inter_dim || g >= p.num_tokens) return;\n"
"    const float inv_sqrt2 = 0.7071067811865475f;\n"
"    if (p.is_geglu == 0u) {\n"
"        uint idx = g * p.inter_dim + d;\n"
"        float x = gemm_f32[idx] + (p.has_bias != 0u ? bias[d] : 0.0f);\n"
"        act_f16[idx] = half(0.5f * x * (1.0f + enc_erf(x * inv_sqrt2)));\n"
"    } else {\n"
"        uint row_off = g * (p.inter_dim * 2u);\n"
"        float gate = gemm_f32[row_off + d] + (p.has_bias != 0u ? bias[d] : 0.0f);\n"
"        float up = gemm_f32[row_off + p.inter_dim + d] + (p.has_bias != 0u ? bias[p.inter_dim + d] : 0.0f);\n"
"        float g_act = 0.5f * gate * (1.0f + enc_erf(gate * inv_sqrt2));\n"
"        act_f16[g * p.inter_dim + d] = half(g_act * up);\n"
"    }\n"
"}\n"
"\n"
"kernel void enc_pool_output(\n"
"    device const float* hidden_f32 [[buffer(0)]],\n"
"    device const uint* seq_offsets [[buffer(1)]],\n"
"    device float* pool_out [[buffer(2)]],\n"
"    constant EncPoolParams& p [[buffer(3)]],\n"
"    uint tg [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    if (tg >= p.num_seqs) return;\n"
"    uint s_start = seq_offsets[tg];\n"
"    uint s_end = seq_offsets[tg + 1u];\n"
"    uint seq_len = s_end - s_start;\n"
"    device float* dst = pool_out + tg * p.out_dim;\n"
"    if (p.pool_mode == 1u) {\n"
"        device const float* cls_src = hidden_f32 + s_start * p.hidden_size;\n"
"        for (uint d = tid; d < p.out_dim; d += 256u) dst[d] = cls_src[d];\n"
"        return;\n"
"    }\n"
"    float inv_seq = (seq_len > 0u) ? (1.0f / float(seq_len)) : 0.0f;\n"
"    float local_sq = 0.0f;\n"
"    for (uint d = tid; d < p.out_dim; d += 256u) {\n"
"        float acc = 0.0f;\n"
"        for (uint t = s_start; t < s_end; ++t) acc += hidden_f32[t * p.hidden_size + d];\n"
"        float mean = acc * inv_seq;\n"
"        dst[d] = mean;\n"
"        local_sq += mean * mean;\n"
"    }\n"
"    threadgroup float smem[256];\n"
"    float total_sq = enc_tg_sum(smem, tid, local_sq);\n"
"    float norm = sqrt(total_sq);\n"
"    if (norm > 1e-12f) {\n"
"        float inv_norm = 1.0f / norm;\n"
"        for (uint d = tid; d < p.out_dim; d += 256u) dst[d] *= inv_norm;\n"
"    }\n"
"}\n";

@interface PrismMetalEncoderLayer : NSObject
@property (nonatomic, assign) uint32_t isGlobal;
@property (nonatomic, assign) uint32_t slidingWindow;
@property (nonatomic, assign) uint32_t interDim;
@property (nonatomic, assign) float ropeTheta;
@property (nonatomic, strong) id<MTLBuffer> attnNormW;
@property (nonatomic, strong) id<MTLBuffer> attnNormB;
@property (nonatomic, strong) id<MTLBuffer> qkvW;
@property (nonatomic, strong) id<MTLBuffer> qkvB;
@property (nonatomic, strong) id<MTLBuffer> oW;
@property (nonatomic, strong) id<MTLBuffer> oB;
@property (nonatomic, strong) id<MTLBuffer> attnOutLnW;
@property (nonatomic, strong) id<MTLBuffer> attnOutLnB;
@property (nonatomic, strong) id<MTLBuffer> mlpNormW;
@property (nonatomic, strong) id<MTLBuffer> mlpNormB;
@property (nonatomic, strong) id<MTLBuffer> ffn1W;
@property (nonatomic, strong) id<MTLBuffer> ffn1B;
@property (nonatomic, strong) id<MTLBuffer> ffn2W;
@property (nonatomic, strong) id<MTLBuffer> ffn2B;
@property (nonatomic, strong) id<MTLBuffer> ffnOutLnW;
@property (nonatomic, strong) id<MTLBuffer> ffnOutLnB;
@end

@implementation PrismMetalEncoderLayer
@end

@interface PrismMetalEncoderModel : NSObject {
    pthread_mutex_t _mutex;
}
@property (nonatomic, assign) uint32_t archKind;
@property (nonatomic, assign) uint32_t vocabSize;
@property (nonatomic, assign) uint32_t hiddenSize;
@property (nonatomic, assign) uint32_t numLayers;
@property (nonatomic, assign) uint32_t numQHeads;
@property (nonatomic, assign) uint32_t numKvHeads;
@property (nonatomic, assign) uint32_t headDim;
@property (nonatomic, assign) uint32_t maxPos;
@property (nonatomic, assign) uint32_t posOffset;
@property (nonatomic, assign) uint32_t typeVocabSize;
@property (nonatomic, assign) uint32_t maxInterDim;
@property (nonatomic, assign) float eps;
@property (nonatomic, strong) id<MTLBuffer> wordEmb;
@property (nonatomic, strong) id<MTLBuffer> posEmb;
@property (nonatomic, strong) id<MTLBuffer> typeEmb;
@property (nonatomic, strong) id<MTLBuffer> embLnW;
@property (nonatomic, strong) id<MTLBuffer> embLnB;
@property (nonatomic, strong) id<MTLBuffer> finalLnW;
@property (nonatomic, strong) id<MTLBuffer> finalLnB;
@property (nonatomic, strong) NSArray<PrismMetalEncoderLayer*>* layers;
/* Dynamic scratch buffers */
@property (nonatomic, assign) uint32_t tokenCap;
@property (nonatomic, assign) uint32_t seqCap;
@property (nonatomic, strong) id<MTLBuffer> bufTokenIds;
@property (nonatomic, strong) id<MTLBuffer> bufTypeIds;
@property (nonatomic, strong) id<MTLBuffer> bufSeqIdx;
@property (nonatomic, strong) id<MTLBuffer> bufLocalPos;
@property (nonatomic, strong) id<MTLBuffer> bufTileSeqIdx;
@property (nonatomic, strong) id<MTLBuffer> bufTileQStart;
@property (nonatomic, strong) id<MTLBuffer> bufSeqOffsets;
@property (nonatomic, strong) id<MTLBuffer> bufHiddenF32;
@property (nonatomic, strong) id<MTLBuffer> bufActF16;
@property (nonatomic, strong) id<MTLBuffer> bufQkvF32;
@property (nonatomic, strong) id<MTLBuffer> bufQF16;
@property (nonatomic, strong) id<MTLBuffer> bufKF16;
@property (nonatomic, strong) id<MTLBuffer> bufVF16;
@property (nonatomic, strong) id<MTLBuffer> bufGemmOutF32;
@property (nonatomic, strong) id<MTLBuffer> bufPoolOutF32;
@property (nonatomic, strong) NSMutableDictionary<NSString*, MPSMatrixMultiplication*>* gemmCache;
@property (nonatomic, strong) NSMutableArray<NSString*>* gemmCacheLru;
- (void)lock;
- (void)unlock;
@end

@implementation PrismMetalEncoderModel
- (instancetype)init {
    self = [super init];
    if (self) {
        pthread_mutex_init(&_mutex, NULL);
        _gemmCache = [[NSMutableDictionary alloc] init];
        _gemmCacheLru = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc {
    _bufTileSeqIdx = nil;
    _bufTileQStart = nil;
    pthread_mutex_destroy(&_mutex);
}
- (void)lock { pthread_mutex_lock(&_mutex); }
- (void)unlock { pthread_mutex_unlock(&_mutex); }
@end

static id<MTLDevice> g_enc_dev = nil;
static id<MTLCommandQueue> g_enc_queue = nil;
static id<MTLBuffer> g_enc_dummy = nil;
static id<MTLComputePipelineState> g_pso_embed_ln = nil;
static id<MTLComputePipelineState> g_pso_ln = nil;
static id<MTLComputePipelineState> g_pso_f32_to_f16 = nil;
static id<MTLComputePipelineState> g_pso_bias_rope_qkv = nil;
static id<MTLComputePipelineState> g_pso_bidir_attn = nil;
static id<MTLComputePipelineState> g_pso_bidir_attn_fa2 = nil;
static id<MTLComputePipelineState> g_pso_bias_res_ln = nil;
static id<MTLComputePipelineState> g_pso_bias_res = nil;
static id<MTLComputePipelineState> g_pso_bias_act = nil;
static id<MTLComputePipelineState> g_pso_pool_out = nil;
static int g_enc_init_done = 0;
static int g_enc_init_ok = 0;
static pthread_mutex_t g_enc_init_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_enc_models_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_enc_exec_mutex = PTHREAD_MUTEX_INITIALIZER;
static NSMutableDictionary<NSNumber*, PrismMetalEncoderModel*>* g_enc_models = nil;
static uint64_t g_enc_next_id = 1u;

static int ensure_encoder_metal(void) {
    pthread_mutex_lock(&g_enc_init_mutex);
    if (g_enc_init_done) {
        int ok = g_enc_init_ok;
        pthread_mutex_unlock(&g_enc_init_mutex);
        return ok;
    }
    g_enc_init_done = 1;
    @autoreleasepool {
        g_enc_dev = MTLCreateSystemDefaultDevice();
        if (!g_enc_dev) { pthread_mutex_unlock(&g_enc_init_mutex); return 0; }
        g_enc_queue = [g_enc_dev newCommandQueue];
        if (!g_enc_queue) { pthread_mutex_unlock(&g_enc_init_mutex); return 0; }
        g_enc_dummy = [g_enc_dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        if (!g_enc_dummy) { pthread_mutex_unlock(&g_enc_init_mutex); return 0; }
        memset([g_enc_dummy contents], 0, 16u);

        NSError* err = nil;
        id<MTLLibrary> lib = [g_enc_dev newLibraryWithSource:kPrismEncoderMslSource options:nil error:&err];
        if (!lib || err) {
            NSLog(@"prism_metal_encoder_graph: MSL compile failed: %@", err);
            pthread_mutex_unlock(&g_enc_init_mutex);
            return 0;
        }
        #define ENC_LOAD_PSO(var, name) do { \
            id<MTLFunction> fn = [lib newFunctionWithName:@name]; \
            if (!fn) { NSLog(@"prism_metal_encoder_graph: missing kernel %@", @name); pthread_mutex_unlock(&g_enc_init_mutex); return 0; } \
            var = [g_enc_dev newComputePipelineStateWithFunction:fn error:&err]; \
            if (!var || err) { NSLog(@"prism_metal_encoder_graph: PSO failed %@: %@", @name, err); pthread_mutex_unlock(&g_enc_init_mutex); return 0; } \
        } while (0)
        ENC_LOAD_PSO(g_pso_embed_ln, "enc_embed_ln");
        ENC_LOAD_PSO(g_pso_ln, "enc_ln");
        ENC_LOAD_PSO(g_pso_f32_to_f16, "enc_f32_to_f16");
        ENC_LOAD_PSO(g_pso_bias_rope_qkv, "enc_bias_rope_qkv");
        ENC_LOAD_PSO(g_pso_bidir_attn, "enc_bidir_varlen_attn");
        ENC_LOAD_PSO(g_pso_bias_res_ln, "enc_bias_residual_ln");
        ENC_LOAD_PSO(g_pso_bias_res, "enc_bias_residual");
        ENC_LOAD_PSO(g_pso_bias_act, "enc_bias_gelu_or_geglu");
        ENC_LOAD_PSO(g_pso_pool_out, "enc_pool_output");
        #undef ENC_LOAD_PSO

        if (g_pso_bidir_attn.threadExecutionWidth != 32u) {
            NSLog(@"prism_metal_encoder_graph: attention threadExecutionWidth=%lu != 32",
                  (unsigned long)g_pso_bidir_attn.threadExecutionWidth);
            pthread_mutex_unlock(&g_enc_init_mutex);
            return 0;
        }
        {
            id<MTLFunction> fn_fa2 = [lib newFunctionWithName:@"enc_bidir_varlen_attn_fa2"];
            if (fn_fa2) {
                NSError* fa2_err = nil;
                id<MTLComputePipelineState> pso_fa2 =
                    [g_enc_dev newComputePipelineStateWithFunction:fn_fa2 error:&fa2_err];
                if (pso_fa2 && !fa2_err &&
                    pso_fa2.threadExecutionWidth == 32u &&
                    pso_fa2.maxTotalThreadsPerThreadgroup >= 128u) {
                    g_pso_bidir_attn_fa2 = pso_fa2;
                } else {
                    NSLog(@"prism_metal_encoder_graph: FA2 PSO disabled (scalar fallback): %@", fa2_err);
                    g_pso_bidir_attn_fa2 = nil;
                }
            }
        }
        g_enc_models = [[NSMutableDictionary alloc] init];
        g_enc_init_ok = 1;
    }
    pthread_mutex_unlock(&g_enc_init_mutex);
    return 1;
}

static id<MTLBuffer> enc_mk_f16_buf(const float* src, size_t count) {
    if (!src || count == 0u) return nil;
    id<MTLBuffer> buf = [g_enc_dev newBufferWithLength:count * sizeof(__fp16) options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    __fp16* dst = (__fp16*)[buf contents];
    for (size_t i = 0u; i < count; ++i) dst[i] = (__fp16)src[i];
    return buf;
}

static id<MTLBuffer> enc_mk_f32_buf(const float* src, size_t count) {
    if (!src || count == 0u) return nil;
    return [g_enc_dev newBufferWithBytes:src length:count * sizeof(float) options:MTLResourceStorageModeShared];
}

static uint32_t enc_next_pow2_u32(uint32_t v) {
    if (v <= 64u) return 64u;
    uint32_t p = 64u;
    while (p < v && p < PRISM_ENCODER_MAX_TOKENS) p <<= 1;
    return (p < v) ? v : p;
}

static int enc_ensure_scratch(PrismMetalEncoderModel* m, uint32_t total_tokens, uint32_t num_seqs) {
    if (total_tokens > PRISM_ENCODER_MAX_TOKENS || num_seqs > PRISM_ENCODER_MAX_SEQS) {
        return 0;
    }
    uint32_t H = m.hiddenSize;
    uint32_t q_dim = m.numQHeads * m.headDim;
    uint32_t kv_dim = m.numKvHeads * m.headDim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t max_act_cols = H;
    if (q_dim > max_act_cols) max_act_cols = q_dim;
    if (m.maxInterDim > max_act_cols) max_act_cols = m.maxInterDim;
    uint32_t max_ffn1_out = (m.archKind == PRISM_ENCODER_ARCH_MODERNBERT) ? (m.maxInterDim * 2u) : m.maxInterDim;
    uint32_t max_gemm_out_cols = (H > max_ffn1_out) ? H : max_ffn1_out;

    if (total_tokens > m.tokenCap) {
        uint32_t cap = enc_next_pow2_u32(total_tokens);
        id<MTLBuffer> newTokenIds = [g_enc_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newTypeIds = [g_enc_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newSeqIdx = [g_enc_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newLocalPos = [g_enc_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newTileSeqIdx = [g_enc_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newTileQStart = [g_enc_dev newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newHiddenF32 = [g_enc_dev newBufferWithLength:(size_t)cap * H * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newActF16 = [g_enc_dev newBufferWithLength:(size_t)cap * max_act_cols * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newQkvF32 = [g_enc_dev newBufferWithLength:(size_t)cap * qkv_dim * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newQF16 = [g_enc_dev newBufferWithLength:(size_t)cap * q_dim * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newKF16 = [g_enc_dev newBufferWithLength:(size_t)cap * kv_dim * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newVF16 = [g_enc_dev newBufferWithLength:(size_t)cap * kv_dim * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newGemmOutF32 = [g_enc_dev newBufferWithLength:(size_t)cap * max_gemm_out_cols * sizeof(float) options:MTLResourceStorageModeShared];
        if (!newTokenIds || !newTypeIds || !newSeqIdx || !newLocalPos ||
            !newTileSeqIdx || !newTileQStart ||
            !newHiddenF32 || !newActF16 || !newQkvF32 || !newQF16 ||
            !newKF16 || !newVF16 || !newGemmOutF32) {
            return 0;
        }
        m.bufTokenIds = newTokenIds;
        m.bufTypeIds = newTypeIds;
        m.bufSeqIdx = newSeqIdx;
        m.bufLocalPos = newLocalPos;
        m.bufTileSeqIdx = newTileSeqIdx;
        m.bufTileQStart = newTileQStart;
        m.bufHiddenF32 = newHiddenF32;
        m.bufActF16 = newActF16;
        m.bufQkvF32 = newQkvF32;
        m.bufQF16 = newQF16;
        m.bufKF16 = newKF16;
        m.bufVF16 = newVF16;
        m.bufGemmOutF32 = newGemmOutF32;
        m.tokenCap = cap;
    }
    if (num_seqs > m.seqCap) {
        uint32_t scap = enc_next_pow2_u32(num_seqs);
        id<MTLBuffer> newSeqOffsets = [g_enc_dev newBufferWithLength:(size_t)(scap + 1u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> newPoolOutF32 = [g_enc_dev newBufferWithLength:(size_t)scap * H * sizeof(float) options:MTLResourceStorageModeShared];
        if (!newSeqOffsets || !newPoolOutF32) {
            return 0;
        }
        m.bufSeqOffsets = newSeqOffsets;
        m.bufPoolOutF32 = newPoolOutF32;
        m.seqCap = scap;
    }
    return 1;
}

static void enc_encode_mps_gemm(
    PrismMetalEncoderModel* m,
    id<MTLCommandBuffer> cmd,
    id<MTLBuffer> bufA,
    id<MTLBuffer> bufB,
    id<MTLBuffer> bufC,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    NSString* key = [NSString stringWithFormat:@"%u_%u_%u", M, N, K];
    MPSMatrixMultiplication* gemm = m.gemmCache[key];
    if (gemm) {
        NSUInteger idx = [m.gemmCacheLru indexOfObject:key];
        if (idx != NSNotFound && idx + 1u < m.gemmCacheLru.count) {
            [m.gemmCacheLru removeObjectAtIndex:idx];
            [m.gemmCacheLru addObject:key];
        }
    } else {
        gemm = [[MPSMatrixMultiplication alloc]
            initWithDevice:g_enc_dev
             transposeLeft:NO
            transposeRight:YES
                resultRows:M
             resultColumns:N
           interiorColumns:K
                     alpha:1.0
                      beta:0.0];
        if (m.gemmCache.count >= 256u && m.gemmCacheLru.count > 0u) {
            NSString* victim = m.gemmCacheLru[0];
            [m.gemmCacheLru removeObjectAtIndex:0];
            [m.gemmCache removeObjectForKey:victim];
        }
        m.gemmCache[key] = gemm;
        [m.gemmCacheLru addObject:key];
    }
    MPSMatrixDescriptor* dA = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M columns:K rowBytes:(size_t)K * sizeof(__fp16) dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* dB = [MPSMatrixDescriptor
        matrixDescriptorWithRows:N columns:K rowBytes:(size_t)K * sizeof(__fp16) dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* dC = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M columns:N rowBytes:(size_t)N * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:dA];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:dB];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dC];
    [gemm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
}

static PrismMetalEncoderModel* enc_lookup_model(uint64_t handle) {
    if (handle == 0u || !g_enc_models) return nil;
    pthread_mutex_lock(&g_enc_models_mutex);
    PrismMetalEncoderModel* m = g_enc_models[@(handle)];
    pthread_mutex_unlock(&g_enc_models_mutex);
    return m;
}

static uint64_t metal_enc_create(const PrismEncoderModelDesc* desc) {
    const size_t min_desc_size = offsetof(PrismEncoderModelDesc, pos_offset);
    if (!desc || desc->struct_size < min_desc_size ||
        desc->abi_version != PRISM_ENCODER_ABI_VERSION) {
        return 0u;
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
        return 0u;
    }
    if (desc->arch_kind == PRISM_ENCODER_ARCH_BERT) {
        if (desc->max_pos == 0u || !desc->pos_emb) return 0u;
    } else {
        if ((desc->head_dim % 2u) != 0u || !desc->final_ln_w) return 0u;
    }
    if (!ensure_encoder_metal()) return 0u;

    @autoreleasepool {
        uint32_t H = desc->hidden_size;
        uint32_t q_dim = desc->num_q_heads * desc->head_dim;
        uint32_t kv_dim = desc->num_kv_heads * desc->head_dim;
        uint32_t qkv_dim = q_dim + 2u * kv_dim;

        PrismMetalEncoderModel* m = [[PrismMetalEncoderModel alloc] init];
        m.archKind = desc->arch_kind;
        m.vocabSize = desc->vocab_size;
        m.hiddenSize = H;
        m.numLayers = desc->num_layers;
        m.numQHeads = desc->num_q_heads;
        m.numKvHeads = desc->num_kv_heads;
        m.headDim = desc->head_dim;
        m.maxPos = desc->max_pos;
        m.posOffset = pos_offset;
        m.typeVocabSize = desc->type_vocab_size;
        m.eps = desc->eps;

        m.wordEmb = enc_mk_f16_buf(desc->word_emb, (size_t)desc->vocab_size * H);
        if (!m.wordEmb) return 0u;
        if (desc->pos_emb && desc->max_pos > 0u) {
            m.posEmb = enc_mk_f16_buf(desc->pos_emb, (size_t)desc->max_pos * H);
            if (!m.posEmb) return 0u;
        }
        if (desc->type_emb && desc->type_vocab_size > 0u) {
            m.typeEmb = enc_mk_f16_buf(desc->type_emb, (size_t)desc->type_vocab_size * H);
            if (!m.typeEmb) return 0u;
        }
        m.embLnW = enc_mk_f32_buf(desc->emb_ln_w, H);
        if (!m.embLnW) return 0u;
        if (desc->emb_ln_b) {
            m.embLnB = enc_mk_f32_buf(desc->emb_ln_b, H);
            if (!m.embLnB) return 0u;
        }
        if (desc->final_ln_w) {
            m.finalLnW = enc_mk_f32_buf(desc->final_ln_w, H);
            if (!m.finalLnW) return 0u;
        }
        if (desc->final_ln_b) {
            m.finalLnB = enc_mk_f32_buf(desc->final_ln_b, H);
            if (!m.finalLnB) return 0u;
        }

        NSMutableArray<PrismMetalEncoderLayer*>* layerArr =
            [NSMutableArray arrayWithCapacity:desc->num_layers];
        uint32_t max_inter = 0u;
        for (uint32_t l = 0u; l < desc->num_layers; ++l) {
            const PrismEncoderLayerDesc* ld = &desc->layers[l];
            if (ld->struct_size < sizeof(PrismEncoderLayerDesc) ||
                ld->inter_dim == 0u || !ld->qkv_w || !ld->o_w || !ld->ffn1_w || !ld->ffn2_w) {
                return 0u;
            }
            if (desc->arch_kind == PRISM_ENCODER_ARCH_BERT) {
                if (!ld->attn_out_ln_w || !ld->ffn_out_ln_w) return 0u;
            } else {
                if (!ld->mlp_norm_w) return 0u;
                if (l > 0u && !ld->attn_norm_w) return 0u;
            }
            if (ld->inter_dim > max_inter) max_inter = ld->inter_dim;

            PrismMetalEncoderLayer* lb = [[PrismMetalEncoderLayer alloc] init];
            lb.isGlobal = ld->is_global;
            lb.slidingWindow = ld->sliding_window;
            lb.interDim = ld->inter_dim;
            lb.ropeTheta = ld->rope_theta;

            if (ld->attn_norm_w) {
                lb.attnNormW = enc_mk_f32_buf(ld->attn_norm_w, H);
                if (!lb.attnNormW) return 0u;
            }
            if (ld->attn_norm_b) {
                lb.attnNormB = enc_mk_f32_buf(ld->attn_norm_b, H);
                if (!lb.attnNormB) return 0u;
            }
            lb.qkvW = enc_mk_f16_buf(ld->qkv_w, (size_t)qkv_dim * H);
            if (!lb.qkvW) return 0u;
            if (ld->qkv_b) {
                lb.qkvB = enc_mk_f32_buf(ld->qkv_b, qkv_dim);
                if (!lb.qkvB) return 0u;
            }
            lb.oW = enc_mk_f16_buf(ld->o_w, (size_t)H * q_dim);
            if (!lb.oW) return 0u;
            if (ld->o_b) {
                lb.oB = enc_mk_f32_buf(ld->o_b, H);
                if (!lb.oB) return 0u;
            }
            if (ld->attn_out_ln_w) {
                lb.attnOutLnW = enc_mk_f32_buf(ld->attn_out_ln_w, H);
                if (!lb.attnOutLnW) return 0u;
            }
            if (ld->attn_out_ln_b) {
                lb.attnOutLnB = enc_mk_f32_buf(ld->attn_out_ln_b, H);
                if (!lb.attnOutLnB) return 0u;
            }
            if (ld->mlp_norm_w) {
                lb.mlpNormW = enc_mk_f32_buf(ld->mlp_norm_w, H);
                if (!lb.mlpNormW) return 0u;
            }
            if (ld->mlp_norm_b) {
                lb.mlpNormB = enc_mk_f32_buf(ld->mlp_norm_b, H);
                if (!lb.mlpNormB) return 0u;
            }
            uint32_t ffn1_out = (desc->arch_kind == PRISM_ENCODER_ARCH_MODERNBERT)
                ? (ld->inter_dim * 2u) : ld->inter_dim;
            lb.ffn1W = enc_mk_f16_buf(ld->ffn1_w, (size_t)ffn1_out * H);
            if (!lb.ffn1W) return 0u;
            if (ld->ffn1_b) {
                lb.ffn1B = enc_mk_f32_buf(ld->ffn1_b, ffn1_out);
                if (!lb.ffn1B) return 0u;
            }
            lb.ffn2W = enc_mk_f16_buf(ld->ffn2_w, (size_t)H * ld->inter_dim);
            if (!lb.ffn2W) return 0u;
            if (ld->ffn2_b) {
                lb.ffn2B = enc_mk_f32_buf(ld->ffn2_b, H);
                if (!lb.ffn2B) return 0u;
            }
            if (ld->ffn_out_ln_w) {
                lb.ffnOutLnW = enc_mk_f32_buf(ld->ffn_out_ln_w, H);
                if (!lb.ffnOutLnW) return 0u;
            }
            if (ld->ffn_out_ln_b) {
                lb.ffnOutLnB = enc_mk_f32_buf(ld->ffn_out_ln_b, H);
                if (!lb.ffnOutLnB) return 0u;
            }
            [layerArr addObject:lb];
        }
        m.layers = layerArr;
        m.maxInterDim = max_inter;

        pthread_mutex_lock(&g_enc_models_mutex);
        uint64_t hid = g_enc_next_id++;
        g_enc_models[@(hid)] = m;
        pthread_mutex_unlock(&g_enc_models_mutex);
        return hid;
    }
}

static void metal_enc_destroy(uint64_t handle) {
    if (handle == 0u || !g_enc_models) return;
    pthread_mutex_lock(&g_enc_models_mutex);
    [g_enc_models removeObjectForKey:@(handle)];
    pthread_mutex_unlock(&g_enc_models_mutex);
}

static int32_t metal_enc_forward_batch(
    uint64_t handle,
    const uint32_t* token_ids,
    const uint32_t* token_type_ids,
    const uint32_t* seq_offsets,
    uint32_t num_seqs,
    uint32_t pool_mode,
    uint32_t target_dims,
    float* out_buf
) {
    PrismMetalEncoderModel* m = enc_lookup_model(handle);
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

    [m lock];
    pthread_mutex_lock(&g_enc_exec_mutex);
    @autoreleasepool {
        if (!enc_ensure_scratch(m, total_tokens, num_seqs)) {
            pthread_mutex_unlock(&g_enc_exec_mutex);
            [m unlock];
            return PRISM_HAL_ERR_NOMEM;
        }

        uint32_t* dst_tok = (uint32_t*)[m.bufTokenIds contents];
        uint32_t* dst_ty = (uint32_t*)[m.bufTypeIds contents];
        uint32_t* dst_seq_idx = (uint32_t*)[m.bufSeqIdx contents];
        uint32_t* dst_local_pos = (uint32_t*)[m.bufLocalPos contents];
        uint32_t* dst_tile_seq = (uint32_t*)[m.bufTileSeqIdx contents];
        uint32_t* dst_tile_q_start = (uint32_t*)[m.bufTileQStart contents];
        uint32_t* dst_offsets = (uint32_t*)[m.bufSeqOffsets contents];

        memcpy(dst_tok, token_ids, (size_t)total_tokens * sizeof(uint32_t));
        if (token_type_ids) {
            memcpy(dst_ty, token_type_ids, (size_t)total_tokens * sizeof(uint32_t));
        }
        memcpy(dst_offsets, seq_offsets, (size_t)(num_seqs + 1u) * sizeof(uint32_t));
        uint32_t max_seq_len = 0u;
        uint32_t num_tiles = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            uint32_t beg = seq_offsets[s];
            uint32_t end = seq_offsets[s + 1u];
            uint32_t slen = end - beg;
            if (slen > max_seq_len) max_seq_len = slen;
            for (uint32_t q0 = 0u; q0 < slen; q0 += 32u) {
                dst_tile_seq[num_tiles] = s;
                dst_tile_q_start[num_tiles] = q0;
                ++num_tiles;
            }
            for (uint32_t g = beg; g < end; ++g) {
                dst_seq_idx[g] = s;
                dst_local_pos[g] = g - beg;
            }
        }
        BOOL use_fa2 = (g_pso_bidir_attn_fa2 != nil) &&
                       (m.headDim > 0u) && (m.headDim <= 128u) &&
                       ((m.headDim & 15u) == 0u) &&
                       (max_seq_len >= 16u) &&
                       (num_tiles > 0u);

        id<MTLCommandBuffer> cmd = [g_enc_queue commandBuffer];
        if (!cmd) {
            pthread_mutex_unlock(&g_enc_exec_mutex);
            [m unlock];
            return PRISM_HAL_ERR_RUNTIME;
        }

        uint32_t H = m.hiddenSize;
        uint32_t q_dim = m.numQHeads * m.headDim;
        uint32_t kv_dim = m.numKvHeads * m.headDim;
        uint32_t qkv_dim = q_dim + 2u * kv_dim;
        float attn_scale = 1.0f / sqrtf((float)m.headDim);
        BOOL is_modernbert = (m.archKind == PRISM_ENCODER_ARCH_MODERNBERT);
        BOOL first_layer_needs_act = !is_modernbert || (m.layers[0].attnNormW == nil);

        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EncEmbedLnParams ep;
            memset(&ep, 0, sizeof(ep));
            ep.num_tokens = total_tokens;
            ep.hidden_size = H;
            ep.vocab_size = m.vocabSize;
            ep.max_pos = m.maxPos;
            ep.type_vocab_size = m.typeVocabSize;
            ep.arch_kind = m.archKind;
            ep.has_type_emb = (m.typeEmb != nil) ? 1u : 0u;
            ep.has_type_ids = (token_type_ids != NULL) ? 1u : 0u;
            ep.has_ln_b = (m.embLnB != nil) ? 1u : 0u;
            ep.write_act_f16 = first_layer_needs_act ? 1u : 0u;
            ep.eps = m.eps;
            ep.pos_offset = m.posOffset;

            [enc setComputePipelineState:g_pso_embed_ln];
            [enc setBuffer:m.bufTokenIds offset:0 atIndex:0];
            [enc setBuffer:m.bufTypeIds offset:0 atIndex:1];
            [enc setBuffer:m.bufLocalPos offset:0 atIndex:2];
            [enc setBuffer:m.wordEmb offset:0 atIndex:3];
            [enc setBuffer:(m.posEmb ?: g_enc_dummy) offset:0 atIndex:4];
            [enc setBuffer:(m.typeEmb ?: g_enc_dummy) offset:0 atIndex:5];
            [enc setBuffer:m.embLnW offset:0 atIndex:6];
            [enc setBuffer:(m.embLnB ?: g_enc_dummy) offset:0 atIndex:7];
            [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:8];
            [enc setBuffer:m.bufActF16 offset:0 atIndex:9];
            [enc setBytes:&ep length:sizeof(ep) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc endEncoding];
        }

        for (uint32_t l = 0u; l < m.numLayers; ++l) {
            PrismMetalEncoderLayer* lb = m.layers[l];

            if (is_modernbert && lb.attnNormW != nil) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                EncLnParams lp;
                lp.num_tokens = total_tokens;
                lp.hidden_size = H;
                lp.has_ln_b = (lb.attnNormB != nil) ? 1u : 0u;
                lp.write_hidden_f32 = 0u;
                lp.write_act_f16 = 1u;
                lp.eps = m.eps;
                [enc setComputePipelineState:g_pso_ln];
                [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                [enc setBuffer:lb.attnNormW offset:0 atIndex:1];
                [enc setBuffer:(lb.attnNormB ?: g_enc_dummy) offset:0 atIndex:2];
                [enc setBuffer:m.bufActF16 offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc endEncoding];
            } else if (is_modernbert && l > 0u) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                uint32_t count = total_tokens * H;
                [enc setComputePipelineState:g_pso_f32_to_f16];
                [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                [enc setBuffer:m.bufActF16 offset:0 atIndex:1];
                [enc setBytes:&count length:sizeof(count) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc endEncoding];
            }

            /* 1. QKV GEMM: [M, qkv_dim] = [M, H] * [qkv_dim, H]^T */
            enc_encode_mps_gemm(m, cmd, m.bufActF16, lb.qkvW, m.bufQkvF32, total_tokens, qkv_dim, H);

            /* 2. Bias + optional RoPE + Bidirectional Varlen Attention */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                EncQkvParams qp;
                qp.num_tokens = total_tokens;
                qp.q_heads = m.numQHeads;
                qp.kv_heads = m.numKvHeads;
                qp.head_dim = m.headDim;
                qp.qkv_dim = qkv_dim;
                qp.has_bias = (lb.qkvB != nil) ? 1u : 0u;
                qp.apply_rope = is_modernbert ? 1u : 0u;
                qp.rope_theta = lb.ropeTheta;
                [enc setComputePipelineState:g_pso_bias_rope_qkv];
                [enc setBuffer:m.bufQkvF32 offset:0 atIndex:0];
                [enc setBuffer:(lb.qkvB ?: g_enc_dummy) offset:0 atIndex:1];
                [enc setBuffer:m.bufLocalPos offset:0 atIndex:2];
                [enc setBuffer:m.bufQF16 offset:0 atIndex:3];
                [enc setBuffer:m.bufKF16 offset:0 atIndex:4];
                [enc setBuffer:m.bufVF16 offset:0 atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                EncAttnParams ap;
                memset(&ap, 0, sizeof(ap));
                ap.num_tokens = total_tokens;
                ap.q_heads = m.numQHeads;
                ap.kv_heads = m.numKvHeads;
                ap.head_dim = m.headDim;
                ap.is_global = is_modernbert ? lb.isGlobal : 1u;
                ap.half_win = lb.slidingWindow / 2u;
                ap.scale = attn_scale;
                ap.num_tiles = num_tiles;
                if (use_fa2) {
                    [enc setComputePipelineState:g_pso_bidir_attn_fa2];
                    [enc setBuffer:m.bufQF16 offset:0 atIndex:0];
                    [enc setBuffer:m.bufKF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufVF16 offset:0 atIndex:2];
                    [enc setBuffer:m.bufTileSeqIdx offset:0 atIndex:3];
                    [enc setBuffer:m.bufTileQStart offset:0 atIndex:4];
                    [enc setBuffer:m.bufSeqOffsets offset:0 atIndex:5];
                    [enc setBuffer:m.bufActF16 offset:0 atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(m.numQHeads, num_tiles, 1u)
                      threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else {
                    [enc setComputePipelineState:g_pso_bidir_attn];
                    [enc setBuffer:m.bufQF16 offset:0 atIndex:0];
                    [enc setBuffer:m.bufKF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufVF16 offset:0 atIndex:2];
                    [enc setBuffer:m.bufSeqIdx offset:0 atIndex:3];
                    [enc setBuffer:m.bufLocalPos offset:0 atIndex:4];
                    [enc setBuffer:m.bufSeqOffsets offset:0 atIndex:5];
                    [enc setBuffer:m.bufActF16 offset:0 atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(m.numQHeads, total_tokens, 1u)
                      threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                }
                [enc endEncoding];
            }

            /* 3. O GEMM: [M, H] = [M, q_dim] * [H, q_dim]^T */
            enc_encode_mps_gemm(m, cmd, m.bufActF16, lb.oW, m.bufGemmOutF32, total_tokens, H, q_dim);

            /* 4. Post-attn residual + LayerNorm (Post-LN for BERT, Pre-MLP LN for ModernBERT) */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                EncResLnParams rlp;
                memset(&rlp, 0, sizeof(rlp));
                rlp.num_tokens = total_tokens;
                rlp.hidden_size = H;
                rlp.has_bias = (lb.oB != nil) ? 1u : 0u;
                rlp.write_act_f16 = 1u;
                rlp.pre_ln_mode = is_modernbert ? 1u : 0u;
                rlp.eps = m.eps;

                id<MTLBuffer> lnW = is_modernbert ? lb.mlpNormW : lb.attnOutLnW;
                id<MTLBuffer> lnB = is_modernbert ? lb.mlpNormB : lb.attnOutLnB;
                rlp.has_ln_b = (lnB != nil) ? 1u : 0u;

                [enc setComputePipelineState:g_pso_bias_res_ln];
                [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                [enc setBuffer:m.bufGemmOutF32 offset:0 atIndex:1];
                [enc setBuffer:(lb.oB ?: g_enc_dummy) offset:0 atIndex:2];
                [enc setBuffer:lnW offset:0 atIndex:3];
                [enc setBuffer:(lnB ?: g_enc_dummy) offset:0 atIndex:4];
                [enc setBuffer:m.bufActF16 offset:0 atIndex:5];
                [enc setBytes:&rlp length:sizeof(rlp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc endEncoding];
            }

            /* 5. FFN1 GEMM */
            uint32_t ffn1_out = is_modernbert ? (lb.interDim * 2u) : lb.interDim;
            enc_encode_mps_gemm(m, cmd, m.bufActF16, lb.ffn1W, m.bufGemmOutF32, total_tokens, ffn1_out, H);

            /* 6. Activation (GELU / GeGLU) */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                EncActParams actp;
                actp.num_tokens = total_tokens;
                actp.inter_dim = lb.interDim;
                actp.has_bias = (lb.ffn1B != nil) ? 1u : 0u;
                actp.is_geglu = is_modernbert ? 1u : 0u;
                [enc setComputePipelineState:g_pso_bias_act];
                [enc setBuffer:m.bufGemmOutF32 offset:0 atIndex:0];
                [enc setBuffer:(lb.ffn1B ?: g_enc_dummy) offset:0 atIndex:1];
                [enc setBuffer:m.bufActF16 offset:0 atIndex:2];
                [enc setBytes:&actp length:sizeof(actp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((lb.interDim + 15u) / 16u, (total_tokens + 15u) / 16u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                [enc endEncoding];
            }

            /* 7. FFN2 GEMM */
            enc_encode_mps_gemm(m, cmd, m.bufActF16, lb.ffn2W, m.bufGemmOutF32, total_tokens, H, lb.interDim);

            /* 8. Post-FFN residual (+ Post-LN for BERT) */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!is_modernbert) {
                    EncResLnParams rlp;
                    memset(&rlp, 0, sizeof(rlp));
                    rlp.num_tokens = total_tokens;
                    rlp.hidden_size = H;
                    rlp.has_bias = (lb.ffn2B != nil) ? 1u : 0u;
                    rlp.has_ln_b = (lb.ffnOutLnB != nil) ? 1u : 0u;
                    rlp.write_act_f16 = (l + 1u < m.numLayers) ? 1u : 0u;
                    rlp.pre_ln_mode = 0u;
                    rlp.eps = m.eps;
                    [enc setComputePipelineState:g_pso_bias_res_ln];
                    [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                    [enc setBuffer:m.bufGemmOutF32 offset:0 atIndex:1];
                    [enc setBuffer:(lb.ffn2B ?: g_enc_dummy) offset:0 atIndex:2];
                    [enc setBuffer:lb.ffnOutLnW offset:0 atIndex:3];
                    [enc setBuffer:(lb.ffnOutLnB ?: g_enc_dummy) offset:0 atIndex:4];
                    [enc setBuffer:m.bufActF16 offset:0 atIndex:5];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                } else {
                    EncResParams rp;
                    memset(&rp, 0, sizeof(rp));
                    rp.num_tokens = total_tokens;
                    rp.hidden_size = H;
                    rp.has_bias = (lb.ffn2B != nil) ? 1u : 0u;
                    [enc setComputePipelineState:g_pso_bias_res];
                    [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                    [enc setBuffer:m.bufGemmOutF32 offset:0 atIndex:1];
                    [enc setBuffer:(lb.ffn2B ?: g_enc_dummy) offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, (total_tokens + 15u) / 16u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                }
                [enc endEncoding];
            }
        }

        uint32_t out_dim = H;
        if (pool_mode == PRISM_ENCODER_POOL_MEAN_L2 && target_dims > 0u && target_dims < H) {
            out_dim = target_dims;
        }
        if (is_modernbert || pool_mode != PRISM_ENCODER_POOL_RAW_ALL) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (is_modernbert) {
                EncLnParams lp;
                lp.num_tokens = total_tokens;
                lp.hidden_size = H;
                lp.has_ln_b = (m.finalLnB != nil) ? 1u : 0u;
                lp.write_hidden_f32 = 1u;
                lp.write_act_f16 = 0u;
                lp.eps = m.eps;
                [enc setComputePipelineState:g_pso_ln];
                [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                [enc setBuffer:m.finalLnW offset:0 atIndex:1];
                [enc setBuffer:(m.finalLnB ?: g_enc_dummy) offset:0 atIndex:2];
                [enc setBuffer:m.bufActF16 offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(total_tokens, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (pool_mode != PRISM_ENCODER_POOL_RAW_ALL) {
                EncPoolParams pp;
                pp.num_seqs = num_seqs;
                pp.hidden_size = H;
                pp.out_dim = out_dim;
                pp.pool_mode = pool_mode;
                [enc setComputePipelineState:g_pso_pool_out];
                [enc setBuffer:m.bufHiddenF32 offset:0 atIndex:0];
                [enc setBuffer:m.bufSeqOffsets offset:0 atIndex:1];
                [enc setBuffer:m.bufPoolOutF32 offset:0 atIndex:2];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_seqs, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            [enc endEncoding];
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
            NSLog(@"prism_metal_encoder_graph: command buffer failed: %@", cmd.error);
            pthread_mutex_unlock(&g_enc_exec_mutex);
            [m unlock];
            return PRISM_HAL_ERR_RUNTIME;
        }

        if (pool_mode == PRISM_ENCODER_POOL_RAW_ALL) {
            memcpy(out_buf, [m.bufHiddenF32 contents], (size_t)total_tokens * H * sizeof(float));
        } else {
            memcpy(out_buf, [m.bufPoolOutF32 contents], (size_t)num_seqs * out_dim * sizeof(float));
        }
    }
    pthread_mutex_unlock(&g_enc_exec_mutex);
    [m unlock];
    return PRISM_HAL_OK;
}

static const PrismEncoderGraphVTable g_metal_encoder_vtable = {
    (uint32_t)sizeof(PrismEncoderGraphVTable),
    PRISM_ENCODER_ABI_VERSION,
    metal_enc_create,
    metal_enc_destroy,
    metal_enc_forward_batch
};

const PrismEncoderGraphVTable* prism_metal_encoder_graph_vtable(void) {
    return &g_metal_encoder_vtable;
}
