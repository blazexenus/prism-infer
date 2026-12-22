#pragma once
#ifndef PRISM_HAL_CUDA_VARLEN_RUNTIME_CUH
#define PRISM_HAL_CUDA_VARLEN_RUNTIME_CUH

/*
 * Phase 2 Unified Token-Budget Mixed Batch Runtime (Chunked Prefill + Decode).
 * Drives Dense, Resident MoE, GDN, and GPU-PLE across 1..=PRISM_MAX_VARLEN_TOKENS,
 * computing lm_head + sampling ONLY on output_mask[t] != 0.
 */

#include "cuda_varlen_gdn.cuh"

/* Contiguous varlen metadata slab layout (fixed device offsets for CUDA Graph capture + 1-shot H2D). */
#define CG_VMETA_OFF_SEQ_IDS      0u
#define CG_VMETA_OFF_SEQ_BLK_OFF  (PRISM_MAX_PAGED_SEQS)
#define CG_VMETA_OFF_SEQ_NUM_BLKS (2u * PRISM_MAX_PAGED_SEQS)
#define CG_VMETA_OFF_TOK_IDS      (3u * PRISM_MAX_PAGED_SEQS)
#define CG_VMETA_OFF_ROPE_POS     (3u * PRISM_MAX_PAGED_SEQS + PRISM_MAX_VARLEN_TOKENS)
#define CG_VMETA_OFF_SEQ_TOK_OFF  (3u * PRISM_MAX_PAGED_SEQS + 2u * PRISM_MAX_VARLEN_TOKENS)
#define CG_VMETA_OFF_SEQ_TOK_CNT  (4u * PRISM_MAX_PAGED_SEQS + 2u * PRISM_MAX_VARLEN_TOKENS)
#define CG_VMETA_OFF_TOK_SEQ      (5u * PRISM_MAX_PAGED_SEQS + 2u * PRISM_MAX_VARLEN_TOKENS)
#define CG_VMETA_OFF_OUT_TOK_IDX  (5u * PRISM_MAX_PAGED_SEQS + 3u * PRISM_MAX_VARLEN_TOKENS)
#define CG_VMETA_TOTAL_U32        (5u * PRISM_MAX_PAGED_SEQS + 4u * PRISM_MAX_VARLEN_TOKENS)

/* Non-external host-offload MoE layers remain on the legacy decode path; external-tiered MoE is fully supported in varlen. */
static inline int cg_varlen_has_unsupported_host_moe(const CudaGraphModel* m) {
    if (!m || !m->layers) return 0;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        if (m->layers[l].moe_on_host != 0u && m->layers[l].moe_external_tiered == 0u) {
            return 1;
        }
    }
    return 0;
}

static int cg_realloc_zero_buf(void** ptr, size_t bytes) {
    if (!ptr) return 0;
    if (bytes == 0u) return 1;
    void* nb = cg_alloc_zero(bytes);
    if (!nb) { (void)cudaGetLastError(); return 0; }
    cudaFree(*ptr);
    *ptr = nb;
    return 1;
}

static int cg_ensure_varlen_buffers(
    CudaGraphModel* m, uint32_t total_tokens, uint32_t total_blocks, uint32_t num_outputs
) {
    if (!m || total_tokens == 0u || total_tokens > PRISM_MAX_VARLEN_TOKENS) return 0;
    if (!m->d_varlen_meta_slab) {
        m->d_varlen_meta_slab = (uint32_t*)cg_alloc_zero((size_t)CG_VMETA_TOTAL_U32 * sizeof(uint32_t));
        if (m->d_varlen_meta_slab) {
            m->d_varlen_seq_ids      = m->d_varlen_meta_slab + CG_VMETA_OFF_SEQ_IDS;
            m->d_varlen_seq_blk_off  = m->d_varlen_meta_slab + CG_VMETA_OFF_SEQ_BLK_OFF;
            m->d_varlen_seq_num_blks = m->d_varlen_meta_slab + CG_VMETA_OFF_SEQ_NUM_BLKS;
            m->d_varlen_tok_ids      = m->d_varlen_meta_slab + CG_VMETA_OFF_TOK_IDS;
            m->d_varlen_rope_pos     = m->d_varlen_meta_slab + CG_VMETA_OFF_ROPE_POS;
            m->d_varlen_seq_tok_off  = m->d_varlen_meta_slab + CG_VMETA_OFF_SEQ_TOK_OFF;
            m->d_varlen_seq_tok_cnt  = m->d_varlen_meta_slab + CG_VMETA_OFF_SEQ_TOK_CNT;
            m->d_varlen_tok_seq      = m->d_varlen_meta_slab + CG_VMETA_OFF_TOK_SEQ;
            m->d_varlen_out_tok_idx  = m->d_varlen_meta_slab + CG_VMETA_OFF_OUT_TOK_IDX;
        }
    }
    if (!m->d_varlen_out_dst_idx) {
        uint32_t seq_idx[PRISM_MAX_VARLEN_TOKENS];
        for (uint32_t i = 0u; i < PRISM_MAX_VARLEN_TOKENS; ++i) seq_idx[i] = i;
        m->d_varlen_out_dst_idx = (uint32_t*)cg_upload_raw(seq_idx, sizeof(seq_idx));
    }
    if (!m->d_varlen_iota) {
        uint32_t iota[PRISM_MAX_PAGED_SEQS];
        for (uint32_t i = 0u; i < PRISM_MAX_PAGED_SEQS; ++i) iota[i] = i;
        m->d_varlen_iota = (uint32_t*)cg_upload_raw(iota, sizeof(iota));
    }
    if (!m->d_varlen_ones) {
        uint32_t ones[PRISM_MAX_PAGED_SEQS];
        for (uint32_t i = 0u; i < PRISM_MAX_PAGED_SEQS; ++i) ones[i] = 1u;
        m->d_varlen_ones = (uint32_t*)cg_upload_raw(ones, sizeof(ones));
    }
    if (!m->h_varlen_meta_pinned) {
        if (cudaMallocHost((void**)&m->h_varlen_meta_pinned,
                           (size_t)CG_VMETA_TOTAL_U32 * sizeof(uint32_t)) != cudaSuccess) {
            m->h_varlen_meta_pinned = NULL;
            (void)cudaGetLastError();
        }
    }
    if (!m->d_varlen_argmax_pv || !m->d_varlen_argmax_pi) {
        size_t n_slots = (size_t)PRISM_MAX_VARLEN_TOKENS * (size_t)CG_ARGMAX_BATCH_STAGE1_BLOCKS;
        if (!m->d_varlen_argmax_pv) m->d_varlen_argmax_pv = (float*)cg_alloc_zero(n_slots * sizeof(float));
        if (!m->d_varlen_argmax_pi) m->d_varlen_argmax_pi = (uint32_t*)cg_alloc_zero(n_slots * sizeof(uint32_t));
        if (!m->d_varlen_argmax_pv || !m->d_varlen_argmax_pi) {
            cudaFree(m->d_varlen_argmax_pv); m->d_varlen_argmax_pv = NULL;
            cudaFree(m->d_varlen_argmax_pi); m->d_varlen_argmax_pi = NULL;
            (void)cudaGetLastError();
        }
    }
    if (!m->varlen_split_ready && m->cfg.num_q_heads > 0u && m->max_q_dim > 0u) {
        size_t o_bytes = (size_t)CG_VARLEN_DECODE_MAX_TS * (size_t)m->max_q_dim * sizeof(float);
        size_t ml_bytes = (size_t)CG_VARLEN_DECODE_MAX_TS * (size_t)m->cfg.num_q_heads * sizeof(float);
        m->d_varlen_split_o = (float*)cg_alloc_zero(o_bytes);
        m->d_varlen_split_m = (float*)cg_alloc_zero(ml_bytes);
        m->d_varlen_split_l = (float*)cg_alloc_zero(ml_bytes);
        if (m->d_varlen_split_o && m->d_varlen_split_m && m->d_varlen_split_l) {
            m->varlen_split_ready = 1u;
        } else {
            cudaFree(m->d_varlen_split_o); m->d_varlen_split_o = NULL;
            cudaFree(m->d_varlen_split_m); m->d_varlen_split_m = NULL;
            cudaFree(m->d_varlen_split_l); m->d_varlen_split_l = NULL;
            (void)cudaGetLastError();
        }
    }
    if (!m->d_varlen_meta_slab || !m->d_varlen_out_dst_idx || !m->d_varlen_iota || !m->d_varlen_ones) {
        return 0;
    }

    uint32_t need_blks = (total_blocks > 256u) ? total_blocks : 256u;
    if (!m->d_varlen_block_tables || m->varlen_block_cap < need_blks) {
        if (!cg_realloc_zero_buf((void**)&m->d_varlen_block_tables, (size_t)need_blks * sizeof(uint32_t))) return 0;
        m->varlen_block_cap = need_blks;
        cg_invalidate_varlen_graphs(m);
    }
    if (!m->h_varlen_bt_pinned || m->h_varlen_bt_cap < need_blks) {
        uint32_t* nb = NULL;
        if (cudaMallocHost((void**)&nb, (size_t)need_blks * sizeof(uint32_t)) == cudaSuccess) {
            if (m->h_varlen_bt_pinned) cudaFreeHost(m->h_varlen_bt_pinned);
            m->h_varlen_bt_pinned = nb;
            m->h_varlen_bt_cap = need_blks;
        } else {
            (void)cudaGetLastError();
        }
    }

    PrismMetalModelConfig c = m->cfg;
    if (total_tokens > m->varlen_act_cap) {
        size_t B = PRISM_MAX_VARLEN_TOKENS;
        size_t h = c.hidden_size, max_q = m->max_q_dim, max_kv = m->max_kv_dim, max_i = m->max_inter_dim;
        size_t max_q_out = c.attn_output_gate ? (max_q * 2u) : max_q;
        int ok = cg_realloc_zero_buf((void**)&m->buf_tok_ids, B * sizeof(uint32_t))
              && cg_realloc_zero_buf((void**)&m->buf_rope_pos, B * sizeof(uint32_t))
              && cg_realloc_zero_buf((void**)&m->buf_doc_starts, B * sizeof(uint32_t))
              && cg_realloc_zero_buf((void**)&m->buf_x, B * h * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_norm, B * h * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_norm_raw, B * h * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_qkv_all, B * (max_q_out + 2u * max_kv) * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_q, B * max_q * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_k, B * max_kv * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_v, B * max_kv * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_attn, B * max_q * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_gate_up, B * (2u * max_i) * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_gate, B * max_i * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_up, B * max_i * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_act, B * max_i * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_xq, B * (size_t)m->buf_xq_cap)
              && cg_realloc_zero_buf((void**)&m->buf_xs, B * (size_t)(m->buf_xq_cap / 64u + 4u) * sizeof(float));
        if (ok && c.attn_output_gate) {
            ok = cg_realloc_zero_buf((void**)&m->buf_q_raw, B * max_q_out * sizeof(float))
              && cg_realloc_zero_buf((void**)&m->buf_attn_gate, B * max_q * sizeof(float));
        }
        if (ok && m->buf_tc_x_f16) {
            if (cg_realloc_zero_buf((void**)&m->buf_tc_x_f16, B * (size_t)m->buf_xq_cap * sizeof(__half))) {
                m->buf_tc_x_cap = B * (size_t)m->buf_xq_cap;
            }
        }
        if (ok && m->has_gdn) {
            size_t conv_d = 2u * c.gdn_num_k_heads * c.gdn_k_head_dim + c.gdn_num_v_heads * c.gdn_v_head_dim;
            size_t val_d = c.gdn_num_v_heads * c.gdn_v_head_dim;
            size_t gdn_in_d = conv_d + val_d + 2u * c.gdn_num_v_heads;
            if (m->buf_gdn_in)  ok = ok && cg_realloc_zero_buf((void**)&m->buf_gdn_in, B * gdn_in_d * sizeof(float));
            if (m->buf_gdn_qkv) ok = ok && cg_realloc_zero_buf((void**)&m->buf_gdn_qkv, B * conv_d * sizeof(float));
            if (m->buf_gdn_z)   ok = ok && cg_realloc_zero_buf((void**)&m->buf_gdn_z, B * val_d * sizeof(float));
            if (m->buf_gdn_a)   ok = ok && cg_realloc_zero_buf((void**)&m->buf_gdn_a, B * c.gdn_num_v_heads * sizeof(float));
            if (m->buf_gdn_b)   ok = ok && cg_realloc_zero_buf((void**)&m->buf_gdn_b, B * c.gdn_num_v_heads * sizeof(float));
            ok = ok && cg_realloc_zero_buf((void**)&m->buf_gdn_out, B * val_d * sizeof(float));
        }
        if (ok && c.moe_num_experts > 0u) {
            ok = cg_realloc_zero_buf((void**)&m->buf_moe_accum, B * h * sizeof(float));
            if (ok && m->buf_moe_batch_router) {
                size_t mi = c.moe_inter_dim, bt_cap = B * (size_t)c.moe_top_k;
                int mb_ok = cg_realloc_zero_buf((void**)&m->buf_moe_batch_router, B * c.moe_num_experts * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_top_idx, bt_cap * sizeof(uint32_t))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_top_w, bt_cap * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_bucket_tok, bt_cap * sizeof(uint32_t))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_bucket_w, bt_cap * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_in, B * h * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_x, B * h * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_gu, B * (2u * mi) * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_act, B * mi * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_dn, B * h * sizeof(float))
                         && cg_realloc_zero_buf((void**)&m->buf_moe_batch_out, B * h * sizeof(float));
                uint32_t* h_ti = NULL; uint32_t* h_bt = NULL; float *h_tw = NULL, *h_bw = NULL;
                if (mb_ok && cudaMallocHost((void**)&h_ti, bt_cap * sizeof(uint32_t)) == cudaSuccess &&
                    cudaMallocHost((void**)&h_tw, bt_cap * sizeof(float)) == cudaSuccess &&
                    cudaMallocHost((void**)&h_bt, bt_cap * sizeof(uint32_t)) == cudaSuccess &&
                    cudaMallocHost((void**)&h_bw, bt_cap * sizeof(float)) == cudaSuccess) {
                    cudaFreeHost(m->h_moe_batch_top_idx); cudaFreeHost(m->h_moe_batch_top_w);
                    cudaFreeHost(m->h_moe_bucket_tok);    cudaFreeHost(m->h_moe_bucket_w);
                    m->h_moe_batch_top_idx = h_ti; m->h_moe_batch_top_w = h_tw;
                    m->h_moe_bucket_tok = h_bt;    m->h_moe_bucket_w = h_bw;
                } else {
                    cudaFreeHost(h_ti); cudaFreeHost(h_tw); cudaFreeHost(h_bt); cudaFreeHost(h_bw);
                    cudaFree(m->buf_moe_batch_router); m->buf_moe_batch_router = NULL;
                    (void)cudaGetLastError();
                }
            }
        }
        if (!ok) return 0;
        m->varlen_act_cap = PRISM_MAX_VARLEN_TOKENS;
        cg_invalidate_graphs(m);
    }

    if (num_outputs > 0u) {
        if (num_outputs > m->buf_argmax_cap) {
            if (!cg_realloc_zero_buf((void**)&m->buf_argmax, (size_t)PRISM_MAX_VARLEN_TOKENS * sizeof(uint32_t))) return 0;
            m->buf_argmax_cap = PRISM_MAX_VARLEN_TOKENS;
            cg_invalidate_graphs(m);
        }
        if (num_outputs > 1u && (!m->buf_verify_logits || m->buf_verify_logits_cap < num_outputs)) {
            if (!cg_realloc_zero_buf((void**)&m->buf_verify_logits, (size_t)num_outputs * c.vocab_size * sizeof(float))) return 0;
            m->buf_verify_logits_cap = num_outputs;
            cg_invalidate_batch_graphs(m);
            cg_invalidate_varlen_graphs(m);
        }
    }
    if (c.ple_dim > 0u) {
        uint32_t prev_cap = m->ple_batch.cap;
        if (!cg_ple_batch_ensure(&m->ple_batch, m->stream, total_tokens, c.num_layers, c.ple_dim)) return 0;
        if (m->ple_batch.cap != prev_cap) {
            cg_invalidate_batch_graphs(m);
            cg_invalidate_varlen_graphs(m);
        }
    }
    return 1;
}

static int cg_qsa_encode_varlen_decode_attention(
    CudaGraphModel* m,
    CudaLayerState* lb,
    CudaLayerState* kv_lb,
    const float* a_raw,
    const float* a_wht,
    const float* q_buf,
    uint32_t q_stride,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_pos,
    const uint32_t* d_rope_pos,
    const uint32_t* d_tok_seq,
    const uint32_t* d_seq_tok_off,
    const uint32_t* h_seq_ids,
    const uint32_t* h_seq_lens,
    const int8_t* kc,
    const int8_t* vc,
    const __half* ks,
    const __half* vs,
    uint32_t kv_cap,
    uint32_t paged,
    uint32_t num_phys
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t max_kv_end = max_pos + 1u;
    uint32_t ratio = (lb->qsa_compress_ratio > 0u) ? lb->qsa_compress_ratio : 1u;
    uint32_t max_blocks = (max_kv_end + ratio - 1u) / ratio;
    uint32_t budget = lb->qsa_budget;
    uint32_t need_sub = (total_tokens < 32u) ? total_tokens : 32u;
    uint32_t bit_words = (max_kv_end + 31u) / 32u;
    if (!cg_qsa_ensure_batch_scratch(
            m, total_tokens, need_sub, max_blocks, budget + ratio, bit_words, budget > 0u ? budget : 16u)) {
        return -1;
    }

    uint32_t qsa_k_dim = lb->qsa_kv_heads * lb->qsa_head_dim;
    uint32_t qsa_q_dim = lb->qsa_n_heads * lb->qsa_head_dim;
    const float* k_in = cg_spec_uses_wht(lb->qsa_k_spec) ? a_wht : a_raw;
    cg_launch_gemm_batch_spec(
        m, lb->qsa_k_spec, k_in, lb->qsa_k_w, lb->qsa_k_s, NULL,
        m->buf_qsa_k, qsa_k_dim, h, 0u, total_tokens);

    ck_qsa_k_append_varlen<<<dim3(lb->qsa_kv_heads, total_tokens), 32, 0, m->stream>>>(
        m->buf_qsa_k,
        lb->qsa_k_norm_w ? lb->qsa_k_norm_w : m->dummy_bias,
        lb->qsa_k_norm_b ? lb->qsa_k_norm_b : m->dummy_bias,
        lb->qsa_token_keys,
        d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
        lb->qsa_kv_heads, lb->qsa_head_dim, total_tokens, lb->qsa_cap,
        lb->qsa_k_norm_w_len, lb->qsa_k_norm_b_len, lb->qsa_eps,
        (lb->qsa_k_norm_w != NULL) ? 1u : 0u,
        (lb->qsa_k_norm_w != NULL && lb->qsa_k_norm_b != NULL) ? 1u : 0u);

    uint32_t mean_tg = (lb->qsa_head_dim < 64u) ? lb->qsa_head_dim : 64u;
    ck_qsa_block_mean_update_varlen<<<dim3(num_seqs, lb->qsa_kv_heads), mean_tg ? mean_tg : 1u, 0, m->stream>>>(
        lb->qsa_token_keys, lb->qsa_block_keys,
        d_rope_pos, d_seq_tok_off, m->d_varlen_seq_ids,
        num_seqs, lb->qsa_kv_heads, lb->qsa_head_dim, ratio,
        lb->qsa_cap, lb->qsa_block_cap);

    if (!m->capturing_graph && h_seq_ids && h_seq_lens) {
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            uint32_t slot = h_seq_ids[s];
            if (slot < PRISM_MAX_KV_SLOTS) {
                lb->qsa_seq_len[slot] = h_seq_lens[s];
            }
        }
    }

    if (budget == 0u || max_kv_end <= budget) {
        return 0;
    }

    const float* q_in = cg_spec_uses_wht(lb->qsa_q_spec) ? a_wht : a_raw;
    cg_launch_gemm_batch_spec(
        m, lb->qsa_q_spec, q_in, lb->qsa_q_w, lb->qsa_q_s, NULL,
        m->buf_qsa_q, qsa_q_dim, h, 0u, total_tokens);
    if (lb->qsa_has_weights_proj && lb->qsa_weights_w) {
        const float* w_in = cg_spec_uses_wht(lb->qsa_weights_spec) ? a_wht : a_raw;
        cg_launch_gemm_batch_spec(
            m, lb->qsa_weights_spec, w_in, lb->qsa_weights_w, lb->qsa_weights_s, NULL,
            m->buf_qsa_w, lb->qsa_n_heads, h, 0u, total_tokens);
    }

    uint32_t l_kv_heads = kv_lb->num_kv_heads;
    uint32_t l_head_dim = lb->head_dim;
    float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
    uint32_t has_sinks = (lb->attn_sinks != NULL) ? 1u : 0u;
    for (uint32_t sub = 0u; sub < total_tokens; sub += 32u) {
        uint32_t sub_cnt = total_tokens - sub;
        if (sub_cnt > 32u) sub_cnt = 32u;
        ck_qsa_select_tokens_varlen<<<sub_cnt, 256, 0, m->stream>>>(
            m->buf_qsa_q, m->buf_qsa_w,
            lb->qsa_q_norm ? lb->qsa_q_norm : m->dummy_bias,
            lb->qsa_token_keys, lb->qsa_block_keys,
            m->buf_qsa_active_idx, m->buf_qsa_active_cnt,
            m->buf_qsa_blk_scores, m->buf_qsa_blk_order,
            m->buf_qsa_cand_pos, m->buf_qsa_cand_score, m->buf_qsa_bits,
            d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
            lb->qsa_n_heads, lb->qsa_kv_heads, lb->qsa_head_dim, budget, ratio,
            sub, sub_cnt, lb->sliding_window,
            lb->qsa_eps, lb->qsa_q_norm_len, lb->qsa_has_weights_proj,
            lb->qsa_cap, lb->qsa_block_cap,
            m->qsa_sel_blk_cap, m->qsa_sel_cand_cap, m->qsa_sel_words_cap, m->qsa_sel_active_cap);

        ck_qsa_sparse_attn_varlen<<<dim3(c.num_q_heads, sub_cnt), 128, 0, m->stream>>>(
            q_buf, kc, vc, m->buf_attn,
            m->buf_qsa_active_idx, m->buf_qsa_active_cnt,
            ks, vs,
            lb->attn_sinks ? lb->attn_sinks : m->dummy_bias,
            d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
            m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables,
            c.num_q_heads, l_kv_heads, l_head_dim,
            sub, lb->sliding_window,
            attn_scale, c.attn_logit_softcap, q_stride, kv_cap,
            m->kv_cache_dtype, has_sinks, m->qsa_sel_active_cap,
            paged, num_phys);
    }
    return 1;
}

static int cg_encode_varlen_attn_layer(
    CudaGraphModel* m, CudaLayerState* lb, const float* a_raw, const float* a_wht,
    float* out_dst, uint32_t add_residual,
    uint32_t total_tokens, uint32_t num_seqs, uint32_t max_seq_toks, uint32_t max_pos,
    const uint32_t* d_rope_pos, const uint32_t* d_tok_seq,
    const uint32_t* d_seq_tok_off, const uint32_t* d_seq_tok_cnt,
    const uint32_t* h_seq_ids, const uint32_t* h_seq_lens
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size, wht = c.wht_block_size;
    int is_kv_shared = (lb->kv_source_layer >= 0);
    uint32_t l_kv_heads = lb->num_kv_heads, l_head_dim = lb->head_dim;
    uint32_t q_dim = c.num_q_heads * l_head_dim, kv_dim = l_kv_heads * l_head_dim;
    uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
    float *q_buf = m->buf_q, *k_buf = m->buf_k;
    const float* v_buf = m->buf_v;
    uint32_t q_stride = 0u, kv_stride = 0u;

    if (!is_kv_shared && lb->qkv_fused && m->buf_qkv_all) {
        uint32_t total_qkv = q_out_dim + 2u * kv_dim;
        cg_launch_gemm_batch_slot(m, lb->qkv_fused_spec, a_raw, a_wht,
                                  lb->qkv_w, lb->qkv_s, lb->qkv_b, m->buf_qkv_all, total_qkv, h, 0u, total_tokens);
        if (c.attn_output_gate) {
            ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, total_tokens), 256, 0, m->stream>>>(
                m->buf_qkv_all, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, total_qkv, total_tokens);
        } else {
            q_buf = m->buf_qkv_all;
            q_stride = total_qkv;
        }
        k_buf = m->buf_qkv_all + q_out_dim;
        v_buf = m->buf_qkv_all + q_out_dim + kv_dim;
        kv_stride = total_qkv;
    } else {
        int ggml_q8_batch_ready = 0;
        float* q_dst = c.attn_output_gate ? m->buf_q_raw : m->buf_q;
        cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_Q], &ggml_q8_batch_ready, a_raw, a_wht,
                                     lb->q_w, lb->q_s, lb->q_b, q_dst, q_out_dim, h, 0u, total_tokens);
        if (c.attn_output_gate) {
            ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, total_tokens), 256, 0, m->stream>>>(
                m->buf_q_raw, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, 0u, total_tokens);
        }
        if (!is_kv_shared) {
            cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_K], &ggml_q8_batch_ready, a_raw, a_wht,
                                         lb->k_w, lb->k_s, lb->k_b, m->buf_k, kv_dim, h, 0u, total_tokens);
            cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_V], &ggml_q8_batch_ready, a_raw, a_wht,
                                         lb->v_w, lb->v_s, lb->v_b, m->buf_v, kv_dim, h, 0u, total_tokens);
        }
    }

    CudaLayerState* kv_lb = is_kv_shared ? &m->layers[lb->kv_source_layer] : lb;
    uint32_t paged = m->paged_kv_enabled;
    int8_t* kc = paged ? kv_lb->paged_k_cache : kv_lb->k_cache;
    int8_t* vc = paged ? kv_lb->paged_v_cache : kv_lb->v_cache;
    __half* ks = paged ? kv_lb->paged_k_scale : kv_lb->k_scale;
    __half* vs = paged ? kv_lb->paged_v_scale : kv_lb->v_scale;
    uint32_t kv_cap = paged ? 0u : kv_lb->kv_cap;
    uint32_t num_phys = paged ? kv_lb->paged_kv_num_blocks : 0u;

    uint32_t qk_flags = cg_prep_qk_norm_flags(m, lb, is_kv_shared, q_buf, k_buf, q_dim, kv_dim, q_stride, kv_stride, total_tokens);
    uint32_t rope_heads = is_kv_shared ? c.num_q_heads : (c.num_q_heads + l_kv_heads);
    const float* rope_tbl = NULL; float rope_factor = 1.0f;
    cg_layer_rope_params(m, lb, &rope_tbl, &rope_factor);
    ck_rope_kv_paged_varlen<<<dim3(rope_heads, total_tokens), 32, 0, m->stream>>>(
        q_buf, k_buf, v_buf, lb->q_norm, lb->k_norm, kc, vc, ks, vs,
        d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
        m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables,
        rope_tbl, c.rope_inv_freq_len, rope_factor,
        c.num_q_heads, l_kv_heads, l_head_dim, lb->partial_rotary_dim, lb->rope_theta,
        c.rms_norm_eps, qk_flags, q_stride, kv_stride, kv_cap, lb->sliding_window,
        m->kv_cache_dtype, paged, num_phys, total_tokens);

    int qsa_handled = 0;
    if (lb->has_qsa) {
        qsa_handled = cg_qsa_encode_varlen_decode_attention(
            m, lb, kv_lb, a_raw, a_wht, q_buf, q_stride,
            total_tokens, num_seqs, max_pos,
            d_rope_pos, d_tok_seq, d_seq_tok_off, h_seq_ids, h_seq_lens,
            kc, vc, ks, vs, kv_cap, paged, num_phys);
        if (qsa_handled < 0) return -1;
    }

    if (!qsa_handled) {
        float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
        int use_fa2 = (
            max_seq_toks >= 16u &&
            l_head_dim > 0u && l_head_dim <= CG_PV_FA2_MAX_HD &&
            (l_head_dim & 15u) == 0u &&
            m->sm_arch >= 75 &&
            (paged != 0u || lb->sliding_window == 0u)
        );
        uint32_t heads_per_kv = (l_kv_heads > 0u) ? (c.num_q_heads / l_kv_heads) : 0u;
        int use_split_decode = (
            !use_fa2 &&
            max_seq_toks == 1u &&
            total_tokens <= PRISM_MAX_PAGED_SEQS &&
            m->varlen_split_ready != 0u &&
            l_head_dim > 0u && l_head_dim <= 256u &&
            l_kv_heads > 0u &&
            (c.num_q_heads % l_kv_heads) == 0u &&
            heads_per_kv >= 1u && heads_per_kv <= 16u
        );

        if (use_fa2) {
            uint32_t q_tiles = (max_seq_toks + CG_PV_FA2_BQ - 1u) / CG_PV_FA2_BQ;
            if (lb->attn_sinks) {
                ck_attn_paged_varlen_fa2_sinks<<<dim3(c.num_q_heads, q_tiles, num_seqs), 128, 0, m->stream>>>(
                    q_buf, kc, vc, ks, vs, d_rope_pos, m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
                    m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables, lb->attn_sinks, m->buf_attn,
                    c.num_q_heads, l_kv_heads, l_head_dim, num_seqs, lb->sliding_window,
                    q_stride, attn_scale, c.attn_logit_softcap, kv_cap, m->kv_cache_dtype, paged, num_phys);
            } else {
                ck_attn_paged_varlen_fa2<<<dim3(c.num_q_heads, q_tiles, num_seqs), 128, 0, m->stream>>>(
                    q_buf, kc, vc, ks, vs, d_rope_pos, m->d_varlen_seq_ids, d_seq_tok_off, d_seq_tok_cnt,
                    m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables, m->buf_attn,
                    c.num_q_heads, l_kv_heads, l_head_dim, num_seqs, lb->sliding_window,
                    q_stride, attn_scale, c.attn_logit_softcap, kv_cap, m->kv_cache_dtype, paged, num_phys);
            }
        } else if (use_split_decode) {
            uint32_t num_splits = cg_varlen_decode_num_splits(total_tokens);
            ck_attn_paged_varlen_decode_split<<<dim3(l_kv_heads, num_splits, total_tokens), dim3(32u, heads_per_kv), 0, m->stream>>>(
                q_buf, kc, vc, ks, vs, d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
                m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables,
                m->d_varlen_split_o, m->d_varlen_split_m, m->d_varlen_split_l,
                c.num_q_heads, l_kv_heads, l_head_dim, total_tokens, lb->sliding_window,
                q_stride, attn_scale, c.attn_logit_softcap, kv_cap, m->kv_cache_dtype, paged, num_phys, num_splits);
            if (lb->attn_sinks) {
                ck_attn_paged_varlen_decode_reduce_sinks<<<dim3(c.num_q_heads, total_tokens), 32, 0, m->stream>>>(
                    m->d_varlen_split_o, m->d_varlen_split_m, m->d_varlen_split_l, lb->attn_sinks, m->buf_attn,
                    c.num_q_heads, l_head_dim, total_tokens, num_splits);
            } else {
                ck_attn_paged_varlen_decode_reduce<<<dim3(c.num_q_heads, total_tokens), 32, 0, m->stream>>>(
                    m->d_varlen_split_o, m->d_varlen_split_m, m->d_varlen_split_l, m->buf_attn,
                    c.num_q_heads, l_head_dim, total_tokens, num_splits);
            }
        } else if (lb->attn_sinks) {
            ck_attn_paged_varlen_sinks<<<dim3(c.num_q_heads, total_tokens), 128, 0, m->stream>>>(
                q_buf, kc, vc, ks, vs, d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
                m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables, lb->attn_sinks, m->buf_attn,
                c.num_q_heads, l_kv_heads, l_head_dim, total_tokens, lb->sliding_window,
                q_stride, attn_scale, c.attn_logit_softcap, kv_cap, m->kv_cache_dtype, paged, num_phys);
        } else {
            ck_attn_paged_varlen<<<dim3(c.num_q_heads, total_tokens), 128, 0, m->stream>>>(
                q_buf, kc, vc, ks, vs, d_rope_pos, d_tok_seq, m->d_varlen_seq_ids,
                m->d_varlen_seq_blk_off, m->d_varlen_seq_num_blks, m->d_varlen_block_tables, m->buf_attn,
                c.num_q_heads, l_kv_heads, l_head_dim, total_tokens, lb->sliding_window,
                q_stride, attn_scale, c.attn_logit_softcap, kv_cap, m->kv_cache_dtype, paged, num_phys);
        }
    }

    uint32_t o_blk = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_O]) ? cg_adaptive_wht_block(q_dim, wht) : 1u;
    uint32_t total_q = total_tokens * q_dim;
    if (c.attn_output_gate) {
        uint32_t fused_wht = (o_blk == 128u && (total_q & 127u) == 0u) ? 128u : 1u;
        if (fused_wht == 128u) {
            ck_mul_sigmoid_wht<<<total_q / 128u, 32, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, total_q, 128u);
        } else {
            ck_mul_sigmoid_wht<<<(total_q + 255u) / 256u, 256, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, total_q, 1u);
            cg_launch_wht_inplace(m, m->buf_attn, total_q, o_blk);
        }
    } else {
        cg_launch_wht_inplace(m, m->buf_attn, total_q, o_blk);
    }
    if (lb->attn_post_norm) {
        cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_norm, h, q_dim, 0u, total_tokens);
        if (add_residual != 0u) {
            ck_rmsnorm_add_residual<<<total_tokens, 256, 0, m->stream>>>(m->buf_norm, lb->attn_post_norm, out_dst, h, c.rms_norm_eps, 1.0f, 1u);
        } else {
            ck_rmsnorm_wht<<<total_tokens, 256, 0, m->stream>>>(m->buf_norm, lb->attn_post_norm, out_dst, h, c.rms_norm_eps, 1u);
        }
    } else {
        cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, out_dst, h, q_dim, add_residual, total_tokens);
    }
    return 0;
}

static int cg_encode_varlen_qwen4_layer(
    CudaGraphModel* m,
    uint32_t l,
    uint32_t total_tokens,
    uint32_t num_seqs,
    uint32_t max_seq_toks,
    uint32_t max_pos,
    uint32_t num_outputs,
    uint32_t h_wht,
    int use_q4_ple,
    const uint32_t* d_tok_seq,
    const uint32_t* d_seq_tok_off,
    const uint32_t* d_seq_tok_cnt,
    const uint32_t* h_seq_ids,
    const uint32_t* h_seq_lens,
    const uint32_t* d_q4_tok_slots,
    const uint32_t* d_q4_cur_flags,
    const uint32_t* d_q4_step_tok_idx,
    const uint32_t* h_step_offsets,
    const uint32_t* h_step_counts,
    int* io_hc_pre_normed
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t wht = c.wht_block_size;
    CudaLayerState* lb = &m->layers[l];

    /* 0. Optional Qwen4 Per-Layer Embedding (q4_ple) with multi-slot per-token support. */
    if (m->q4_ple_layer_idx == (int32_t)l && m->q4_ple_key_w && m->q4_ple_val_w) {
        if (!d_q4_tok_slots || !d_q4_cur_flags) return -1;
        uint32_t ed = m->q4_ple_embed_dim;
        uint32_t e_wht = cg_adaptive_wht_block(ed, wht);
        const float* key_base = m->buf_q4_ple_key;
        const float* val_base = m->buf_q4_ple_val;
        uint32_t key_tok_stride = 0u;
        uint32_t val_tok_stride = 0u;

        if (use_q4_ple) {
            if (!m->buf_q4_ple_embed_batch || !m->buf_q4_ple_key_batch || !m->buf_q4_ple_val_batch) {
                return -1;
            }
            const float* ple_proj_in = m->buf_q4_ple_embed_batch;
            if (e_wht > 1u) {
                if (!m->buf_q4_ple_wht_batch) return -1;
                uint32_t tot_ed = total_tokens * ed;
                uint32_t tg = (e_wht == 128u) ? 32u : ((e_wht >= 64u) ? 64u : 32u);
                ck_copy_wht<<<tot_ed / e_wht, tg, 0, m->stream>>>(
                    m->buf_q4_ple_embed_batch, m->buf_q4_ple_wht_batch, tot_ed, e_wht);
                ple_proj_in = m->buf_q4_ple_wht_batch;
            }
            cg_launch_gemm_batch(m, ple_proj_in, m->q4_ple_key_w, m->q4_ple_key_s, NULL,
                                 m->buf_q4_ple_key_batch, hc * h, ed, m->q4_ple_key_w4, 0u, total_tokens);
            cg_launch_gemm_batch(m, ple_proj_in, m->q4_ple_val_w, m->q4_ple_val_s, NULL,
                                 m->buf_q4_ple_val_batch, h, ed, m->q4_ple_val_w4, 0u, total_tokens);
            key_base = m->buf_q4_ple_key_batch;
            val_base = m->buf_q4_ple_val_batch;
            key_tok_stride = hc * h;
            val_tok_stride = h;
        } else {
            if (e_wht > 1u) {
                uint32_t tg = (e_wht == 128u) ? 32u : ((e_wht >= 64u) ? 64u : 32u);
                ck_copy_wht<<<ed / e_wht, tg, 0, m->stream>>>(m->buf_q4_ple_embed, m->buf_moe_router_in, ed, e_wht);
            } else {
                ck_copy_wht<<<(ed + 255u) / 256u, 256, 0, m->stream>>>(m->buf_q4_ple_embed, m->buf_moe_router_in, ed, 1u);
            }
            cg_launch_gemv(m, m->buf_moe_router_in, m->q4_ple_key_w, m->q4_ple_key_s, NULL,
                           m->buf_q4_ple_key, hc * h, ed, m->q4_ple_key_w4, 0u);
            cg_launch_gemv(m, m->buf_moe_router_in, m->q4_ple_val_w, m->q4_ple_val_s, NULL,
                           m->buf_q4_ple_val, h, ed, m->q4_ple_val_w4, 0u);
        }

        if (max_seq_toks == 1u) {
            ck_qwen4_ple_apply_varlen<<<dim3(hc, total_tokens), 256, 0, m->stream>>>(
                key_base, val_base,
                m->q4_ple_norm_key, m->q4_ple_norm_query, m->q4_ple_norm_conv, m->q4_ple_conv_w,
                m->q4_ple_conv_ring, m->buf_q4_hc_streams,
                NULL, d_q4_tok_slots, d_q4_cur_flags,
                key_tok_stride, val_tok_stride,
                hc, h, m->q4_ple_conv_kernel, m->q4_ple_conv_dilation, m->q4_ple_conv_slen,
                c.rms_norm_eps);
        } else {
            if (!d_q4_step_tok_idx || !h_step_offsets || !h_step_counts) return -1;
            for (uint32_t step = 0u; step < max_seq_toks; ++step) {
                uint32_t scnt = h_step_counts[step];
                if (scnt == 0u) continue;
                ck_qwen4_ple_apply_varlen<<<dim3(hc, scnt), 256, 0, m->stream>>>(
                    key_base, val_base,
                    m->q4_ple_norm_key, m->q4_ple_norm_query, m->q4_ple_norm_conv, m->q4_ple_conv_w,
                    m->q4_ple_conv_ring, m->buf_q4_hc_streams,
                    d_q4_step_tok_idx + h_step_offsets[step], d_q4_tok_slots, d_q4_cur_flags,
                    key_tok_stride, val_tok_stride,
                    hc, h, m->q4_ple_conv_kernel, m->q4_ple_conv_dilation, m->q4_ple_conv_slen,
                    c.rms_norm_eps);
            }
        }
        *io_hc_pre_normed = 0;
    }

    /* 1. Attention / GDN HC Read */
    int attn_raw = 0, attn_wht = 0;
    cg_layer_attn_norm_needs(lb, 0, &attn_raw, &attn_wht);
    int split_raw_wht = (attn_raw && attn_wht && h_wht > 1u);
    cg_encode_q4_hc_read_batch(
        m, lb->q4_attn_hc_norm, lb->q4_attn_hc_down, lb->q4_attn_hc_up, lb->q4_attn_hc_inject,
        split_raw_wht ? m->buf_norm_raw : NULL, m->buf_norm,
        attn_wht ? h_wht : 1u, split_raw_wht ? 1u : 0u, *io_hc_pre_normed, total_tokens);
    const float* q4_raw = split_raw_wht ? m->buf_norm_raw : m->buf_norm;
    const float* q4_wht = m->buf_norm;

    /* 2. GDN or Full Attention -> m->buf_q4_block_out (add_residual = 0u) */
    if (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
        if (!lb->gdn_conv_state || !lb->gdn_ssm_state || !m->buf_gdn_out ||
            (lb->gdn_in_fused ? !m->buf_gdn_in : (!m->buf_gdn_qkv || !m->buf_gdn_z || !m->buf_gdn_a || !m->buf_gdn_b))) {
            return -1;
        }
        cg_encode_varlen_gdn_layer(m, lb, q4_raw, q4_wht, m->buf_q4_block_out,
                                   total_tokens, num_seqs, max_seq_toks, 0u,
                                   m->d_varlen_rope_pos, d_seq_tok_off, d_seq_tok_cnt);
    } else {
        if (cg_encode_varlen_attn_layer(m, lb, q4_raw, q4_wht, m->buf_q4_block_out, 0u,
                                        total_tokens, num_seqs, max_seq_toks, max_pos,
                                        m->d_varlen_rope_pos, d_tok_seq, d_seq_tok_off, d_seq_tok_cnt,
                                        h_seq_ids, h_seq_lens) != 0) {
            return -1;
        }
    }

    /* 3. Inject Attention/GDN into HC streams & fused pre-norm for MLP */
    if (total_tokens <= 1u) {
        ck_qwen4_hc_inject_and_norm<<<hc, 256, 0, m->stream>>>(
            m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject, m->buf_q4_hc_streams,
            lb->q4_mlp_hc_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);
    } else {
        ck_qwen4_hc_inject_and_norm_batch<<<dim3(hc, total_tokens), 256, 0, m->stream>>>(
            m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject, m->buf_q4_hc_streams,
            lb->q4_mlp_hc_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);
    }

    /* 4. MLP / MoE HC Read (raw m->buf_x & WHT m->buf_norm) */
    int mlp_raw = 0, mlp_wht = 0;
    cg_mlp_norm_needs(lb, &mlp_raw, &mlp_wht);
    cg_encode_q4_hc_read_batch(
        m, lb->q4_mlp_hc_norm, lb->q4_mlp_hc_down, lb->q4_mlp_hc_up, lb->q4_mlp_hc_inject,
        m->buf_x, m->buf_norm, mlp_wht ? h_wht : 1u, 1u, 1, total_tokens);

    /* 5. MLP / MoE -> m->buf_q4_block_out (with Dual-Stream SharedExpert overlap for External Tiered MoE) */
    int has_moe = (lb->eff_moe_mode != PRISM_METAL_MOE_NONE && cg_layer_has_moe_weights(lb));
    int has_dense = (lb->has_dense_mlp && (lb->has_down_w || lb->dense_on_host != 0u) && lb->inter_dim > 0u);
    int ext_overlap_done = 0;
    if (has_moe && lb->moe_external_tiered != 0u && lb->dense_on_host == 0u) {
        if (total_tokens >= 2u) {
            CgExtBatchAsyncState batch_st;
            int brc = cg_ext_moe_batch_begin_d2h(m, lb, m->buf_x, total_tokens, &batch_st);
            if (brc < 0) return -1;
            if (brc > 0) {
                if (has_dense) {
                    cg_launch_resident_dense_mlp_to_buf(
                        m, lb, m->buf_x, m->buf_norm, m->buf_moe_accum, total_tokens, 0, 0, NULL);
                }
                int frc = cg_ext_moe_batch_finish_and_launch(
                    m, l, lb, m->buf_x, m->buf_norm, total_tokens, 1.0f, has_dense, &batch_st, m->buf_q4_block_out);
                if (frc <= 0) return -1;
                ext_overlap_done = 1;
            }
        } else {
            uint32_t ne = c.moe_num_experts;
            uint32_t tk = c.moe_top_k;
            uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
            int moe_wht = cg_spec_uses_wht(lb->moe_gu_spec);
            ck_gemv_f16_4w<<<(ne + 7u) / 8u, 128, 0, m->stream>>>(
                m->buf_x, lb->moe_router_proj_f16, m->buf_moe_router_logits, ne, h);
            if (lb->moe_router_linear_bias) {
                ck_add_bias_batch<<<(ne + 255u) / 256u, 256, 0, m->stream>>>(
                    m->buf_moe_router_logits, lb->moe_router_linear_bias, ne, 1u);
            }
            if (ne > 256u) {
                ck_sparse_router_topk_large<<<1, 32, 0, m->stream>>>(
                    m->buf_moe_router_logits, lb->moe_router_bias, lb->moe_per_expert_scale,
                    m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
            } else {
                ck_sparse_router_topk<<<1, 32, 0, m->stream>>>(
                    m->buf_moe_router_logits, lb->moe_router_bias, lb->moe_per_expert_scale,
                    m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
            }
            CgExtTokenAsyncState ext_st;
            if (cg_ext_moe_token_begin_d2h(m, lb, m->buf_x, &ext_st) != 0) return -1;
            if (has_dense) {
                cg_launch_resident_dense_mlp_to_buf(
                    m, lb, m->buf_x, m->buf_norm, m->buf_moe_accum, 1u, 0, 0, NULL);
            }
            if (cg_ext_moe_token_finish_and_launch(
                    m, l, lb, &ext_st, moe_wht ? m->buf_norm : m->buf_x, m->buf_q4_block_out) != 0) {
                return -1;
            }
            if (has_dense) {
                if (lb->q4_shared_expert_gate) {
                    ck_gated_shared_expert_add_f32<<<1, 256, 0, m->stream>>>(
                        m->buf_x, lb->q4_shared_expert_gate, m->buf_moe_accum, m->buf_q4_block_out, h);
                } else {
                    ck_vec_add_f32<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                        m->buf_q4_block_out, m->buf_moe_accum, m->buf_q4_block_out, h);
                }
            }
            ext_overlap_done = 1;
        }
    }

    if (!ext_overlap_done && has_dense) {
        uint32_t l_inter = lb->inter_dim;
        CgWeightSpec down_spec = lb->slot_specs[CG_SLOT_DOWN];
        uint32_t d_wht = cg_spec_uses_wht(down_spec) ? cg_adaptive_wht_block(l_inter, wht) : 1u;
        const float* g_ptr = m->buf_gate;
        const float* u_ptr = m->buf_up;
        uint32_t interleaved = 0u;
        if (lb->dense_on_host == 0u && lb->gate_up_fused && m->buf_gate_up) {
            if (total_tokens == 1u) {
                cg_launch_gemv_slot(m, lb->gate_up_fused_spec, 0, m->buf_x, m->buf_norm,
                                    lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u);
                g_ptr = m->buf_gate_up;
                u_ptr = m->buf_gate_up + l_inter;
            } else {
                cg_launch_gemm_batch_slot(m, lb->gate_up_fused_spec, m->buf_x, m->buf_norm,
                                          lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u, total_tokens);
                g_ptr = m->buf_gate_up;
                u_ptr = m->buf_gate_up;
                interleaved = l_inter;
            }
        } else {
            const uint8_t* gw = NULL; const void* gs_p = NULL;
            const uint8_t* uw = NULL; const void* us_p = NULL;
            cg_stage_dense_slot(m, lb, 0, &gw, &gs_p);
            cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_GATE], m->buf_x, m->buf_norm,
                                      gw, gs_p, NULL, m->buf_gate, l_inter, h, 0u, total_tokens);
            cg_stage_dense_slot(m, lb, 1, &uw, &us_p);
            cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_UP], m->buf_x, m->buf_norm,
                                      uw, us_p, NULL, m->buf_up, l_inter, h, 0u, total_tokens);
        }
        cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, interleaved, total_tokens, c.swiglu_limit);
        float* dense_dst = has_moe ? m->buf_moe_accum : m->buf_q4_block_out;
        const uint8_t* dw = NULL; const void* ds_p = NULL;
        cg_stage_dense_slot(m, lb, 2, &dw, &ds_p);
        cg_launch_gemm_batch_spec(m, down_spec, m->buf_act, dw, ds_p, NULL, dense_dst, h, l_inter, 0u, total_tokens);
    }

    if (!ext_overlap_done && has_moe) {
        int moe_handled = 0;
        if (lb->moe_external_tiered != 0u && total_tokens >= 2u) {
            int brc = cg_exec_external_tiered_moe_batch(
                m, l, lb, m->buf_x, m->buf_norm, total_tokens, 1.0f, has_dense, m->buf_q4_block_out);
            if (brc < 0) return -1;
            if (brc > 0) moe_handled = 1;
        }
        if (!moe_handled && lb->moe_external_tiered == 0u && total_tokens >= 8u &&
            cg_encode_moe_batch_layer_major(
                m, lb, m->buf_x, m->buf_norm, total_tokens, h_wht, 1.0f, 0, has_dense, m->buf_q4_block_out)) {
            moe_handled = 1;
        }
        if (!moe_handled) {
            uint32_t ne = c.moe_num_experts;
            uint32_t tk = c.moe_top_k;
            uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
            int moe_wht = cg_spec_uses_wht(lb->moe_gu_spec);
            for (uint32_t b = 0u; b < total_tokens; ++b) {
                const float* r_in = m->buf_x + (size_t)b * h;
                const float* exp_in = (moe_wht ? m->buf_norm : m->buf_x) + (size_t)b * h;
                float* dst_b = m->buf_q4_block_out + (size_t)b * h;
                ck_gemv_f16_4w<<<(ne + 7u) / 8u, 128, 0, m->stream>>>(r_in, lb->moe_router_proj_f16, m->buf_moe_router_logits, ne, h);
                if (lb->moe_router_linear_bias) {
                    ck_add_bias_batch<<<(ne + 255u) / 256u, 256, 0, m->stream>>>(
                        m->buf_moe_router_logits, lb->moe_router_linear_bias, ne, 1u);
                }
                if (ne > 256u) {
                    ck_sparse_router_topk_large<<<1, 32, 0, m->stream>>>(
                        m->buf_moe_router_logits, lb->moe_router_bias, lb->moe_per_expert_scale,
                        m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
                } else {
                    ck_sparse_router_topk<<<1, 32, 0, m->stream>>>(
                        m->buf_moe_router_logits, lb->moe_router_bias, lb->moe_per_expert_scale,
                        m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
                }
                if (lb->moe_external_tiered != 0u) {
                    if (cg_exec_external_tiered_moe_token(
                            m, l, lb, exp_in, dst_b, (total_tokens == 1u) ? r_in : NULL) != 0) {
                        return -1;
                    }
                } else {
                    cg_launch_moe_experts(m, lb, exp_in, dst_b, 0, 0, 0);
                }
            }
            if (has_dense) {
                if (lb->q4_shared_expert_gate) {
                    ck_gated_shared_expert_add_f32<<<total_tokens, 256, 0, m->stream>>>(
                        m->buf_x, lb->q4_shared_expert_gate, m->buf_moe_accum, m->buf_q4_block_out, h);
                } else {
                    uint32_t total_m = total_tokens * h;
                    ck_vec_add_f32<<<(total_m + 255u) / 256u, 256, 0, m->stream>>>(
                        m->buf_q4_block_out, m->buf_moe_accum, m->buf_q4_block_out, total_m);
                }
            }
        }
    } else if (!ext_overlap_done && !has_dense) {
        if (cudaMemsetAsync(m->buf_q4_block_out, 0, (size_t)total_tokens * h * sizeof(float), m->stream) != cudaSuccess) {
            return -1;
        }
    }

    /* 6. Inject MLP/MoE into HC streams & fused pre-norm for next layer (or final HC if all tokens emit) */
    const float* next_norm = NULL;
    if (l + 1u < c.num_layers) {
        if (m->q4_ple_layer_idx != (int32_t)(l + 1u) || !m->q4_ple_key_w || !m->q4_ple_val_w) {
            next_norm = m->layers[l + 1u].q4_attn_hc_norm;
        }
    } else if (num_outputs > 0u && num_outputs == total_tokens) {
        next_norm = m->q4_final_hc_norm;
    }
    if (next_norm) {
        if (total_tokens <= 1u) {
            ck_qwen4_hc_inject_and_norm<<<hc, 256, 0, m->stream>>>(
                m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, next_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);
        } else {
            ck_qwen4_hc_inject_and_norm_batch<<<dim3(hc, total_tokens), 256, 0, m->stream>>>(
                m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, next_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);
        }
        *io_hc_pre_normed = 1;
    } else {
        if (total_tokens <= 1u) {
            ck_qwen4_hc_inject<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, h, hc, 0u);
        } else {
            ck_qwen4_hc_inject_batch<<<dim3((h + 255u) / 256u, total_tokens), 256, 0, m->stream>>>(
                m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, h, hc, 0u);
        }
        *io_hc_pre_normed = 0;
    }
    return 0;
}

static int cg_encode_varlen_body(
    CudaGraphModel* m, uint32_t total_tokens, uint32_t num_seqs, uint32_t max_seq_toks, uint32_t max_pos, uint32_t num_outputs,
    int use_ple, int use_ple_table, int use_qwen4_hc, int use_q4_ple,
    const uint32_t* h_seq_ids, const uint32_t* h_seq_lens,
    const uint32_t* d_q4_tok_slots, const uint32_t* d_q4_cur_flags, const uint32_t* d_q4_step_tok_idx,
    const uint32_t* h_step_offsets, const uint32_t* h_step_counts,
    float* d_logits, int is_pure_decode, int run_argmax, int need_logits_out
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size, wht = c.wht_block_size, h_wht = cg_adaptive_wht_block(h, wht);
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;
    const uint32_t* tok_seq_ptr = (is_pure_decode && m->d_varlen_iota) ? m->d_varlen_iota : m->d_varlen_tok_seq;
    const uint32_t* seq_tok_off_ptr = (is_pure_decode && m->d_varlen_iota) ? m->d_varlen_iota : m->d_varlen_seq_tok_off;
    const uint32_t* seq_tok_cnt_ptr = (is_pure_decode && m->d_varlen_ones) ? m->d_varlen_ones : m->d_varlen_seq_tok_cnt;
    const uint32_t* out_tok_idx_ptr = (is_pure_decode && m->d_varlen_iota) ? m->d_varlen_iota : m->d_varlen_out_tok_idx;

    if (use_qwen4_hc) {
        if (cg_launch_embed_batch(m, m->d_varlen_tok_ids, m->buf_q4_hc_streams, total_tokens, c.qwen4_hc_count, emb_scale) != 0) {
            return -1;
        }
    } else {
        if (cg_launch_embed_batch(m, m->d_varlen_tok_ids, m->buf_x, total_tokens, 1u, emb_scale) != 0) {
            return -1;
        }
        if (use_ple && cg_encode_ple_prefill_embed(m, NULL, total_tokens, h_wht, m->d_varlen_tok_ids, use_ple_table ? 0 : 1) != 0) {
            return -1;
        }
    }

    int hc_pre_normed = 0;
    CgDensePrefetchState dense_pf = { -1, 0, 0 };
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        if (use_qwen4_hc) {
            if (cg_encode_varlen_qwen4_layer(
                    m, l, total_tokens, num_seqs, max_seq_toks, max_pos, num_outputs, h_wht, use_q4_ple,
                    tok_seq_ptr, seq_tok_off_ptr, seq_tok_cnt_ptr, h_seq_ids, h_seq_lens,
                    d_q4_tok_slots, d_q4_cur_flags, d_q4_step_tok_idx, h_step_offsets, h_step_counts,
                    &hc_pre_normed) != 0) {
                return -1;
            }
            continue;
        }
        CudaLayerState* lb = &m->layers[l];
        cg_dense_prefetch_before_attn(m, l, &dense_pf);
        int is_gdn = (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN);
        int is_kv_shared = (!is_gdn && lb->kv_source_layer >= 0);
        int attn_raw = 0, attn_wht = 0, q8_ready = 0;
        const float *a_raw = NULL, *a_wht = NULL;
        cg_layer_attn_norm_needs(lb, is_kv_shared, &attn_raw, &attn_wht);
        cg_prep_norm_inputs(m, m->buf_x, lb->input_norm, h, h_wht, total_tokens, attn_raw, attn_wht, 0, &a_raw, &a_wht, &q8_ready);

        if (is_gdn) {
            if (!lb->gdn_conv_state || !lb->gdn_ssm_state || !m->buf_gdn_out ||
                (lb->gdn_in_fused ? !m->buf_gdn_in : (!m->buf_gdn_qkv || !m->buf_gdn_z || !m->buf_gdn_a || !m->buf_gdn_b))) {
                return -1;
            }
            cg_encode_varlen_gdn_layer(m, lb, a_raw, a_wht, m->buf_x, total_tokens, num_seqs, max_seq_toks, 1u,
                                       m->d_varlen_rope_pos, seq_tok_off_ptr, seq_tok_cnt_ptr);
        } else {
            if (cg_encode_varlen_attn_layer(m, lb, a_raw, a_wht, m->buf_x, 1u, total_tokens, num_seqs, max_seq_toks, max_pos,
                                            m->d_varlen_rope_pos, tok_seq_ptr, seq_tok_off_ptr, seq_tok_cnt_ptr,
                                            h_seq_ids, h_seq_lens) != 0) {
                return -1;
            }
        }

        int has_layer_ple = (use_ple && lb->has_ple_weights && c.ple_dim > 0u);
        if (cg_encode_mlp_and_moe(m, l, total_tokens, h_wht, has_layer_ple ? 1.0f : lb->layer_scalar, 0, &dense_pf) != 0) return -1;
        if (has_layer_ple && cg_encode_ple_layer_batch(m, lb, l, total_tokens, h_wht) != 0) return -1;
    }

    if (num_outputs > 0u) {
        int has_sep_lm = cg_has_separate_lm_head(m);
        uint32_t lm_wht = (has_sep_lm && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, wht) : 1u;
        if (use_qwen4_hc) {
            if (num_outputs < total_tokens) {
                uint32_t hc_h = c.qwen4_hc_count * h;
                ck_qwen4_gather_hc_rows<<<dim3((hc_h + 255u) / 256u, num_outputs), 256, 0, m->stream>>>(
                    m->buf_q4_hc_streams, m->buf_q4_hc_normed, out_tok_idx_ptr, hc_h, num_outputs);
                if (cudaMemcpyAsync(m->buf_q4_hc_streams, m->buf_q4_hc_normed,
                                    (size_t)num_outputs * (size_t)hc_h * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                    return -1;
                }
                hc_pre_normed = 0;
            }
            cg_encode_q4_hc_read_batch(
                m, m->q4_final_hc_norm, m->q4_final_hc_down, m->q4_final_hc_up, NULL,
                NULL, m->buf_norm, lm_wht, 0u, hc_pre_normed, num_outputs);
        } else {
            ck_rmsnorm_gather<<<num_outputs, 256, 0, m->stream>>>(
                m->buf_x, m->final_norm, out_tok_idx_ptr, m->d_varlen_out_dst_idx,
                m->buf_norm, h, c.rms_norm_eps);
            if (lm_wht > 1u) cg_launch_wht_inplace(m, m->buf_norm, num_outputs * h, lm_wht);
        }
        cg_launch_lm_head_batch(m, m->buf_norm, d_logits, num_outputs);

        int use_batched_argmax = (run_argmax && m->d_varlen_argmax_pv != NULL && m->d_varlen_argmax_pi != NULL) ? 1 : 0;
        int inline_softcap = (use_batched_argmax && !need_logits_out && c.final_logit_softcap > 0.0f) ? 1 : 0;
        if (c.final_logit_softcap > 0.0f && !inline_softcap) {
            uint32_t total_v = num_outputs * c.vocab_size;
            ck_softcap_f32<<<(total_v + 255u) / 256u, 256, 0, m->stream>>>(d_logits, total_v, c.final_logit_softcap);
        }
        if (run_argmax) {
            if (use_batched_argmax) {
                uint32_t num_parts = (c.vocab_size >= 16384u) ? CG_ARGMAX_BATCH_STAGE1_BLOCKS : 8u;
                float sc_arg = inline_softcap ? c.final_logit_softcap : 0.0f;
                ck_argmax_batch_stage1<<<dim3(num_parts, num_outputs), 256, 0, m->stream>>>(
                    d_logits, m->d_varlen_argmax_pv, m->d_varlen_argmax_pi, c.vocab_size, num_outputs, sc_arg);
                ck_argmax_batch_stage2<<<num_outputs, 32, 0, m->stream>>>(
                    m->d_varlen_argmax_pv, m->d_varlen_argmax_pi, m->buf_argmax, num_parts, num_outputs);
            } else {
                for (uint32_t i = 0u; i < num_outputs; ++i) {
                    const float* row_logits = d_logits + (size_t)i * c.vocab_size;
                    if (m->buf_argmax_pv && m->buf_argmax_pi && c.vocab_size >= 16384u) {
                        ck_argmax_stage1<<<64, 256, 0, m->stream>>>(row_logits, m->buf_argmax_pv, m->buf_argmax_pi, c.vocab_size);
                        ck_argmax_stage2<<<1, 32, 0, m->stream>>>(m->buf_argmax_pv, m->buf_argmax_pi, m->buf_argmax + i, 64u);
                    } else {
                        ck_argmax_f32<<<1, 256, 0, m->stream>>>(row_logits, m->buf_argmax + i, c.vocab_size);
                    }
                }
            }
        }
    }
    return 0;
}

/* ==================== Phase 2 Host Entrypoints ==================== */

static int32_t cg_configure_phase2(
    PrismMetalGraphHandle handle, const PrismPhase2Config* cfg, PrismPhase2Status* out_status_opt
) {
    if (handle == 0u || !cfg || cfg->struct_size < sizeof(PrismPhase2Config)) return -1;
    if (!isfinite(cfg->repack_vram_budget_ratio) ||
        cfg->repack_vram_budget_ratio < 0.0f || cfg->repack_vram_budget_ratio > 1.0f) {
        return -1;
    }
    if (out_status_opt && out_status_opt->struct_size != 0u &&
        out_status_opt->struct_size < sizeof(PrismPhase2Status)) {
        return -1;
    }
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
    cg_drain_pending_async_locked(m);

    m->phase2_flags = cfg->flags;
    if ((cfg->flags & PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF) != 0u) {
        cg_free_model_repacked(m);
    } else {
        /* Run In-Place Weight Repack BEFORE allocating the Paged KV block pool so 100% of
         * resident layers are always repacked first (only ~+11% net VRAM delta), and Paged KV
         * then consumes the remaining safe VRAM budget without starving repack. */
        cg_run_weight_repack_locked(m, cfg->repack_vram_budget_ratio);
    }
    if (cfg->paged_kv_num_blocks > 0u) {
        uint32_t bs = (cfg->paged_kv_block_size > 0u) ? cfg->paged_kv_block_size : PRISM_KV_BLOCK_SIZE;
        int32_t p_rc = cg_enable_paged_kv_locked(m, bs, cfg->paged_kv_num_blocks);
        if (p_rc != 0) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return p_rc; }
    }
    cg_invalidate_graphs(m);

    uint32_t varlen_ok = (m->has_dense_on_host_pageable ||
                          cg_varlen_has_unsupported_host_moe(m)) ? 0u : 1u;
    if (out_status_opt) {
        out_status_opt->struct_size = (uint32_t)sizeof(PrismPhase2Status);
        out_status_opt->active_flags = m->phase2_flags;
        out_status_opt->paged_kv_enabled = m->paged_kv_enabled;
        out_status_opt->paged_kv_block_size = m->paged_kv_block_size;
        out_status_opt->paged_kv_num_blocks = m->paged_kv_num_blocks;
        out_status_opt->weight_repack_active = m->weight_repack_active;
        out_status_opt->repacked_layer_count = m->repacked_layer_count;
        out_status_opt->varlen_batch_supported = varlen_ok;
        out_status_opt->repacked_bytes = m->repacked_bytes;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int32_t cg_forward_varlen_batch(
    PrismMetalGraphHandle handle, const PrismVarlenBatchDesc* desc, float* out_logits_opt, uint32_t* out_tokens
) {
    if (handle == 0u || !desc || desc->struct_size < sizeof(PrismVarlenBatchDesc)) return -1;
    uint32_t num_seqs = desc->num_seqs, total_tokens = desc->total_tokens;
    uint32_t total_blocks = desc->total_blocks, num_outputs = desc->num_outputs;
    if (num_seqs == 0u || num_seqs > PRISM_MAX_PAGED_SEQS ||
        total_tokens == 0u || total_tokens > PRISM_MAX_VARLEN_TOKENS || num_outputs > total_tokens ||
        !desc->seqs || !desc->token_ids || !desc->positions || !desc->output_mask ||
        (num_outputs > 0u && !out_tokens) || (total_blocks > 0u && !desc->block_tables)) {
        return -1;
    }
    if (desc->sample_params_opt) {
        for (uint32_t i = 0u; i < num_outputs; ++i) {
            const PrismMetalSampleParams* sp = &desc->sample_params_opt[i];
            if ((sp->history_len > 0u && !sp->history_tokens) ||
                (sp->vocab_bitmask_words > 0u && !sp->vocab_bitmask) ||
                !isfinite(sp->temperature) || sp->temperature < 0.0f ||
                !isfinite(sp->top_p) || !isfinite(sp->min_p) ||
                !isfinite(sp->repetition_penalty) || !isfinite(sp->frequency_penalty)) {
                return -1;
            }
        }
    }

    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
    cg_drain_pending_async_locked(m);

    if (m->has_dense_on_host_pageable || cg_varlen_has_unsupported_host_moe(m)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }

    PrismMetalModelConfig c = m->cfg;
    if ((m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) ||
        (c.qwen4_hc_count > 0u && !m->q4_attached)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    int use_qwen4_hc = (c.qwen4_hc_count > 0u && m->q4_attached) ? 1 : 0;
    int has_q4_ple_layer = (use_qwen4_hc && m->q4_ple_layer_idx >= 0 && m->q4_ple_embed_dim > 0u &&
                            m->q4_ple_key_w != NULL && m->q4_ple_val_w != NULL) ? 1 : 0;
    int use_ple = (c.ple_dim > 0u) ? 1 : 0;
    int use_ple_table = (use_ple && desc->ple_tok_batch_opt == NULL && m->d_ple_table != NULL) ? 1 : 0;
    int use_q4_ple = (!use_ple && has_q4_ple_layer && desc->ple_tok_batch_opt != NULL) ? 1 : 0;
    if (desc->ple_tok_batch_opt != NULL && !use_ple && !has_q4_ple_layer) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (use_ple && ((!desc->ple_tok_batch_opt && !use_ple_table) || !m->ple_model_proj_w || !m->ple_proj_norm)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    uint32_t stk_meta[CG_VMETA_TOTAL_U32];
    uint32_t* h_meta_base = m->h_varlen_meta_pinned ? m->h_varlen_meta_pinned : stk_meta;
    uint32_t* h_seq_ids      = h_meta_base + CG_VMETA_OFF_SEQ_IDS;
    uint32_t* h_seq_blk_off  = h_meta_base + CG_VMETA_OFF_SEQ_BLK_OFF;
    uint32_t* h_seq_num_blks = h_meta_base + CG_VMETA_OFF_SEQ_NUM_BLKS;
    uint32_t* h_tok_ids      = h_meta_base + CG_VMETA_OFF_TOK_IDS;
    uint32_t* h_rope_pos     = h_meta_base + CG_VMETA_OFF_ROPE_POS;
    uint32_t* h_seq_tok_off  = h_meta_base + CG_VMETA_OFF_SEQ_TOK_OFF;
    uint32_t* h_seq_tok_cnt  = h_meta_base + CG_VMETA_OFF_SEQ_TOK_CNT;
    uint32_t* h_tok_seq      = h_meta_base + CG_VMETA_OFF_TOK_SEQ;
    uint32_t* h_out_tok_idx  = h_meta_base + CG_VMETA_OFF_OUT_TOK_IDX;
    for (uint32_t t = 0u; t < total_tokens; ++t) h_tok_seq[t] = 0xFFFFFFFFu;

    int seq_order_is_identity = (total_tokens == num_seqs && num_outputs == total_tokens) ? 1 : 0;
    uint32_t need_slot_check = (!m->paged_kv_enabled || m->has_gdn || has_q4_ple_layer || m->has_qsa) ? 1u : 0u;
    uint64_t seen_slots = 0ull;
    uint32_t h_qsa_seq_lens[PRISM_MAX_PAGED_SEQS];
    uint32_t covered = 0u, max_pos = 0u, max_seq_toks = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const PrismVarlenSeqDesc* sd = &desc->seqs[s];
        if (sd->struct_size < sizeof(PrismVarlenSeqDesc) || sd->token_count == 0u ||
            sd->token_offset > total_tokens || sd->token_count > total_tokens - sd->token_offset ||
            sd->block_table_offset > total_blocks || sd->num_blocks > total_blocks - sd->block_table_offset) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
        }
        if (sd->token_count > max_seq_toks) max_seq_toks = sd->token_count;
        if (need_slot_check) {
            if (sd->seq_id >= m->kv_slot_count || sd->seq_id >= 64u || (seen_slots & (1ull << sd->seq_id)) != 0ull) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
            }
            seen_slots |= (1ull << sd->seq_id);
        }
        if (sd->token_offset != s || sd->token_count != 1u) {
            seq_order_is_identity = 0;
        }
        h_seq_ids[s] = sd->seq_id;
        h_seq_tok_off[s] = sd->token_offset;
        h_seq_tok_cnt[s] = sd->token_count;
        h_seq_blk_off[s] = sd->block_table_offset;
        h_seq_num_blks[s] = sd->num_blocks;
        uint32_t seq_max_pos = 0u;
        for (uint32_t i = 0u; i < sd->token_count; ++i) {
            uint32_t t = sd->token_offset + i;
            if (h_tok_seq[t] != 0xFFFFFFFFu || desc->positions[t] >= c.max_seq_len || desc->token_ids[t] >= c.vocab_size) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
            }
            h_tok_seq[t] = s;
            if (desc->positions[t] > max_pos) max_pos = desc->positions[t];
            if (desc->positions[t] > seq_max_pos) seq_max_pos = desc->positions[t];
            covered++;
        }
        if (m->paged_kv_enabled && sd->num_blocks < (seq_max_pos / PRISM_KV_BLOCK_SIZE + 1u)) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
        }
        h_qsa_seq_lens[s] = seq_max_pos + 1u;
    }
    if (covered != total_tokens) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
    if (m->has_qsa && max_seq_toks > 1u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }
    if (m->paged_kv_enabled) {
        for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
            if (desc->block_tables[bi] >= m->paged_kv_num_blocks) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
            }
        }
    }

    uint32_t found_outputs = 0u;
    for (uint32_t t = 0u; t < total_tokens; ++t) {
        if (desc->output_mask[t] != 0u) {
            if (found_outputs >= num_outputs) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
            h_out_tok_idx[found_outputs++] = t;
        }
    }
    if (found_outputs != num_outputs) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }

    if ((!m->paged_kv_enabled && !cg_ensure_kv_capacity(m, max_pos + 1u, 0)) ||
        (m->has_qsa && !cg_qsa_ensure_capacity(m, max_pos + 1u)) ||
        !cg_ensure_varlen_buffers(m, total_tokens, total_blocks, num_outputs) ||
        (use_qwen4_hc && !cg_ensure_q4_batch_buffers(m, total_tokens)) ||
        (use_q4_ple && !cg_ensure_q4_ple_batch_buffers(m, total_tokens))) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
    }
    if (has_q4_ple_layer) {
        if (!m->d_varlen_q4_ple_meta) {
            m->d_varlen_q4_ple_meta = (uint32_t*)cg_alloc_zero(3u * (size_t)PRISM_MAX_VARLEN_TOKENS * sizeof(uint32_t));
            if (!m->d_varlen_q4_ple_meta) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
            }
        }
        if (!m->h_varlen_q4_ple_meta_pinned) {
            if (cudaMallocHost((void**)&m->h_varlen_q4_ple_meta_pinned,
                               3u * (size_t)PRISM_MAX_VARLEN_TOKENS * sizeof(uint32_t)) != cudaSuccess) {
                m->h_varlen_q4_ple_meta_pinned = NULL;
                (void)cudaGetLastError();
            }
        }
    }
    m->shadow_captured = 0;

    uint32_t stk_q4_meta[3u * PRISM_MAX_VARLEN_TOKENS];
    uint32_t* h_q4_meta_base = m->h_varlen_q4_ple_meta_pinned ? m->h_varlen_q4_ple_meta_pinned : stk_q4_meta;
    uint32_t q4_step_offsets[PRISM_MAX_VARLEN_TOKENS];
    uint32_t q4_step_counts[PRISM_MAX_VARLEN_TOKENS];
    uint32_t q4_tmp_cursor[PRISM_MAX_KV_SLOTS];
    uint32_t q4_tmp_next_pos[PRISM_MAX_KV_SLOTS];
    uint32_t q4_tmp_needs_reset[PRISM_MAX_KV_SLOTS];
    const uint32_t* d_q4_tok_slots = NULL;
    const uint32_t* d_q4_cur_flags = NULL;
    const uint32_t* d_q4_step_tok_idx = NULL;
    int need_sync_on_err = 0;

    if (has_q4_ple_layer) {
        memcpy(q4_tmp_cursor, m->q4_ple_conv_cursor, sizeof(q4_tmp_cursor));
        memcpy(q4_tmp_next_pos, m->q4_ple_next_pos, sizeof(q4_tmp_next_pos));
        memcpy(q4_tmp_needs_reset, m->q4_ple_needs_reset, sizeof(q4_tmp_needs_reset));
        uint32_t* h_q4_tok_slots = h_q4_meta_base;
        uint32_t* h_q4_cur_flags = h_q4_meta_base + PRISM_MAX_VARLEN_TOKENS;
        uint32_t* h_q4_step_tok = h_q4_meta_base + 2u * PRISM_MAX_VARLEN_TOKENS;
        uint32_t slen = m->q4_ple_conv_slen;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const PrismVarlenSeqDesc* sd = &desc->seqs[s];
            uint32_t q4_slot = sd->seq_id;
            for (uint32_t i = 0u; i < sd->token_count; ++i) {
                uint32_t t = sd->token_offset + i;
                uint32_t pos = desc->positions[t];
                uint32_t reset_ring = (pos == 0u || q4_tmp_needs_reset[q4_slot] || pos != q4_tmp_next_pos[q4_slot]) ? 1u : 0u;
                uint32_t cur = (slen > 0u) ? (reset_ring ? 0u : (q4_tmp_cursor[q4_slot] % slen)) : 0u;
                h_q4_tok_slots[t] = q4_slot;
                h_q4_cur_flags[t] = (cur & 0x7FFFFFFFu) | (reset_ring ? 0x80000000u : 0u);
                if (slen > 0u) q4_tmp_cursor[q4_slot] = (cur + 1u) % slen;
                q4_tmp_needs_reset[q4_slot] = 0u;
                q4_tmp_next_pos[q4_slot] = pos + 1u;
            }
        }
        if (max_seq_toks > 1u) {
            uint32_t step_cursor = 0u;
            for (uint32_t step = 0u; step < max_seq_toks; ++step) {
                q4_step_offsets[step] = step_cursor;
                uint32_t cnt = 0u;
                for (uint32_t s = 0u; s < num_seqs; ++s) {
                    if (step < desc->seqs[s].token_count) {
                        h_q4_step_tok[step_cursor++] = desc->seqs[s].token_offset + step;
                        cnt++;
                    }
                }
                q4_step_counts[step] = cnt;
            }
        }
        d_q4_tok_slots = m->d_varlen_q4_ple_meta;
        d_q4_cur_flags = m->d_varlen_q4_ple_meta + PRISM_MAX_VARLEN_TOKENS;
        d_q4_step_tok_idx = m->d_varlen_q4_ple_meta + 2u * PRISM_MAX_VARLEN_TOKENS;
    }

    int is_pure_decode = (seq_order_is_identity && m->d_varlen_iota != NULL && m->d_varlen_ones != NULL) ? 1 : 0;
    size_t tok_bytes = (size_t)total_tokens * sizeof(uint32_t);
    if (h_meta_base == stk_meta && m->h_varlen_meta_pinned != NULL) {
        /* h_varlen_meta_pinned was allocated inside cg_ensure_varlen_buffers; copy prepared fields into pinned slab. */
        size_t seq_bytes = (size_t)num_seqs * sizeof(uint32_t);
        h_meta_base = m->h_varlen_meta_pinned;
        h_seq_ids  = h_meta_base + CG_VMETA_OFF_SEQ_IDS;
        h_tok_ids  = h_meta_base + CG_VMETA_OFF_TOK_IDS;
        h_rope_pos = h_meta_base + CG_VMETA_OFF_ROPE_POS;
        memcpy(h_meta_base + CG_VMETA_OFF_SEQ_IDS,      stk_meta + CG_VMETA_OFF_SEQ_IDS,      seq_bytes);
        memcpy(h_meta_base + CG_VMETA_OFF_SEQ_BLK_OFF,  stk_meta + CG_VMETA_OFF_SEQ_BLK_OFF,  seq_bytes);
        memcpy(h_meta_base + CG_VMETA_OFF_SEQ_NUM_BLKS, stk_meta + CG_VMETA_OFF_SEQ_NUM_BLKS, seq_bytes);
        if (!is_pure_decode) {
            memcpy(h_meta_base + CG_VMETA_OFF_SEQ_TOK_OFF, stk_meta + CG_VMETA_OFF_SEQ_TOK_OFF, seq_bytes);
            memcpy(h_meta_base + CG_VMETA_OFF_SEQ_TOK_CNT, stk_meta + CG_VMETA_OFF_SEQ_TOK_CNT, seq_bytes);
            memcpy(h_meta_base + CG_VMETA_OFF_TOK_SEQ,     stk_meta + CG_VMETA_OFF_TOK_SEQ,     tok_bytes);
            if (num_outputs > 0u) {
                memcpy(h_meta_base + CG_VMETA_OFF_OUT_TOK_IDX, stk_meta + CG_VMETA_OFF_OUT_TOK_IDX,
                       (size_t)num_outputs * sizeof(uint32_t));
            }
        }
    }
    memcpy(h_tok_ids, desc->token_ids, tok_bytes);
    memcpy(h_rope_pos, desc->positions, tok_bytes);
    const uint32_t* src_bt = desc->block_tables;
    if (total_blocks > 0u && m->h_varlen_bt_pinned && m->h_varlen_bt_cap >= total_blocks) {
        memcpy(m->h_varlen_bt_pinned, desc->block_tables, (size_t)total_blocks * sizeof(uint32_t));
        src_bt = m->h_varlen_bt_pinned;
    }

    /* Single packed H2D transfer for all fixed-cap varlen metadata arrays (5 in pure decode, 9 in mixed/prefill). */
    uint32_t meta_copy_u32 = is_pure_decode
        ? (CG_VMETA_OFF_ROPE_POS + total_tokens)
        : (CG_VMETA_OFF_OUT_TOK_IDX + num_outputs);
    cudaError_t err = cudaMemcpyAsync(
        m->d_varlen_meta_slab, h_meta_base, (size_t)meta_copy_u32 * sizeof(uint32_t),
        cudaMemcpyHostToDevice, m->stream);
    if (err == cudaSuccess && total_blocks > 0u) {
        err = cudaMemcpyAsync(m->d_varlen_block_tables, src_bt, (size_t)total_blocks * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream);
    }
    if (h_meta_base == stk_meta) need_sync_on_err = 1;
    if (err == cudaSuccess && has_q4_ple_layer) {
        if (h_q4_meta_base == stk_q4_meta) need_sync_on_err = 1;
        uint32_t q4_copy_u32 = (max_seq_toks > 1u)
            ? (2u * PRISM_MAX_VARLEN_TOKENS + total_tokens)
            : (PRISM_MAX_VARLEN_TOKENS + total_tokens);
        err = cudaMemcpyAsync(m->d_varlen_q4_ple_meta, h_q4_meta_base,
                              (size_t)q4_copy_u32 * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream);
    }
    if (err == cudaSuccess && use_q4_ple) {
        need_sync_on_err = 1;
        err = cudaMemcpyAsync(m->buf_q4_ple_embed_batch, desc->ple_tok_batch_opt,
                              (size_t)total_tokens * (size_t)m->q4_ple_embed_dim * sizeof(float),
                              cudaMemcpyHostToDevice, m->stream);
    }
    if (err != cudaSuccess) {
        if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    if (use_ple && !use_ple_table &&
        !cg_ple_batch_upload(&m->ple_batch, m->stream, desc->ple_tok_batch_opt, total_tokens, c.num_layers, c.ple_dim)) {
        if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    float* d_logits = (num_outputs <= 1u) ? m->buf_logits : m->buf_verify_logits;
    int want_argmax = (desc->sample_params_opt == NULL) ? 1 : 0;
    int need_logits_out = (out_logits_opt != NULL || !want_argmax) ? 1 : 0;
    int can_capture_graph = (
        is_pure_decode &&
        total_tokens >= 1u && total_tokens <= PRISM_MAX_PAGED_SEQS &&
        out_logits_opt == NULL &&
        !use_qwen4_hc &&
        !m->has_ext_tiered_moe && !m->has_qsa && !m->has_dense_on_host && !m->has_dense_on_host_pageable &&
        !m->has_host_moe_layers &&
        (c.moe_num_experts == 0u || total_tokens < 8u)
    );

    int exec_rc = 0;
    if (can_capture_graph) {
        uint32_t cur_kv_cap = 0u;
        for (uint32_t l = 0u; l < c.num_layers; ++l) {
            if (m->layers[l].kv_cap > cur_kv_cap) cur_kv_cap = m->layers[l].kv_cap;
        }
        CgVarlenGraphKey cur_key;
        memset(&cur_key, 0, sizeof(cur_key));
        cur_key.kv_cap = cur_kv_cap;
        cur_key.paged_kv_enabled = m->paged_kv_enabled;
        cur_key.paged_kv_num_blocks = m->paged_kv_num_blocks;
        cur_key.varlen_block_cap = m->varlen_block_cap;
        cur_key.ple_batch_cap = m->ple_batch.cap;
        cur_key.logits_cap = (num_outputs <= 1u) ? 0u : m->buf_verify_logits_cap;
        cur_key.use_ple_table = (uint8_t)use_ple_table;
        cur_key.varlen_split_ready = (uint8_t)(m->varlen_split_ready ? 1u : 0u);
        cur_key.argmax_batch_ready = (uint8_t)((m->d_varlen_argmax_pv && m->d_varlen_argmax_pi) ? 1u : 0u);

        cudaGraphExec_t* g_exec = want_argmax
            ? &m->varlen_graph_exec[total_tokens]
            : &m->varlen_graph_logits_exec[total_tokens];
        CgVarlenGraphKey* g_key = want_argmax
            ? &m->varlen_graph_key[total_tokens]
            : &m->varlen_graph_logits_key[total_tokens];
        int* g_disabled = want_argmax
            ? &m->varlen_graph_capture_disabled[total_tokens]
            : &m->varlen_graph_logits_capture_disabled[total_tokens];

        if (*g_exec && memcmp(g_key, &cur_key, sizeof(cur_key)) != 0) {
            cudaGraphExecDestroy(*g_exec);
            *g_exec = NULL;
            memset(g_key, 0, sizeof(*g_key));
            *g_disabled = 0;
        }
        if (!*g_exec && !*g_disabled) {
            ensure_cublaslt_loaded();
            cudaGraph_t graph = NULL;
            m->capturing_graph = 1;
            cudaError_t cap_err = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                int body_rc = cg_encode_varlen_body(
                    m, total_tokens, num_seqs, max_seq_toks, max_pos, num_outputs,
                    use_ple, use_ple_table, use_qwen4_hc, use_q4_ple,
                    h_seq_ids, h_qsa_seq_lens,
                    d_q4_tok_slots, d_q4_cur_flags, d_q4_step_tok_idx, q4_step_offsets, q4_step_counts,
                    d_logits, is_pure_decode, want_argmax, need_logits_out);
                cap_err = cudaStreamEndCapture(m->stream, &graph);
                m->capturing_graph = 0;
                if (body_rc != 0) {
                    if (graph) cudaGraphDestroy(graph);
                    *g_disabled = 1;
                    if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                if (cap_err == cudaSuccess && graph) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                    cap_err = cudaGraphInstantiate(g_exec, graph, 0);
#else
                    cap_err = cudaGraphInstantiate(g_exec, graph, NULL, NULL, 0);
#endif
                }
                if (graph) cudaGraphDestroy(graph);
            } else {
                m->capturing_graph = 0;
            }
            if (cap_err == cudaSuccess && *g_exec) {
                *g_key = cur_key;
            } else {
                if (*g_exec) {
                    cudaGraphExecDestroy(*g_exec);
                    *g_exec = NULL;
                }
                *g_disabled = 1;
                (void)cudaGetLastError();
            }
        }
        if (*g_exec) {
            exec_rc = (cudaGraphLaunch(*g_exec, m->stream) == cudaSuccess) ? 0 : -1;
        } else {
            exec_rc = cg_encode_varlen_body(
                m, total_tokens, num_seqs, max_seq_toks, max_pos, num_outputs,
                use_ple, use_ple_table, use_qwen4_hc, use_q4_ple,
                h_seq_ids, h_qsa_seq_lens,
                d_q4_tok_slots, d_q4_cur_flags, d_q4_step_tok_idx, q4_step_offsets, q4_step_counts,
                d_logits, is_pure_decode, want_argmax, need_logits_out);
        }
    } else {
        exec_rc = cg_encode_varlen_body(
            m, total_tokens, num_seqs, max_seq_toks, max_pos, num_outputs,
            use_ple, use_ple_table, use_qwen4_hc, use_q4_ple,
            h_seq_ids, h_qsa_seq_lens,
            d_q4_tok_slots, d_q4_cur_flags, d_q4_step_tok_idx, q4_step_offsets, q4_step_counts,
            d_logits, is_pure_decode, want_argmax, need_logits_out);
    }

    if (exec_rc != 0) {
        if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
    }
    if (has_q4_ple_layer) {
        memcpy(m->q4_ple_conv_cursor, q4_tmp_cursor, sizeof(q4_tmp_cursor));
        memcpy(m->q4_ple_next_pos, q4_tmp_next_pos, sizeof(q4_tmp_next_pos));
        memcpy(m->q4_ple_needs_reset, q4_tmp_needs_reset, sizeof(q4_tmp_needs_reset));
    }

    err = cudaGetLastError();
    if (err == cudaSuccess && num_outputs > 0u && out_logits_opt != NULL) {
        err = cudaMemcpyAsync(out_logits_opt, d_logits, (size_t)num_outputs * c.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err != cudaSuccess) {
        if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
    }

    if (num_outputs > 0u && desc->sample_params_opt != NULL) {
        int brc = cg_sample_logits_fused_batch_exec(
            m->stream, &m->varlen_sample_ws, d_logits, reinterpret_cast<const uint32_t*>(m->dummy_bias),
            c.vocab_size, num_outputs, desc->sample_params_opt, out_tokens);
        if (brc == 0) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return 0;
        }
        if (brc == -2) {
            /* Graceful OOM fallback to per-token sampler if batch scratch allocation failed. */
            for (uint32_t i = 0u; i < num_outputs; ++i) {
                if (cg_sample_logits_fused_exec(
                        m->stream, d_logits + (size_t)i * c.vocab_size, reinterpret_cast<const uint32_t*>(m->dummy_bias),
                        c.vocab_size, &desc->sample_params_opt[i], &out_tokens[i], NULL) != 0) {
                    if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1;
                }
            }
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return 0;
        }
        if (need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    if (num_outputs > 0u) {
        uint32_t* argmax_dst = m->h_batch_argmax_pinned ? m->h_batch_argmax_pinned : out_tokens;
        err = cudaMemcpyAsync(argmax_dst, m->buf_argmax, (size_t)num_outputs * sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
        if (err == cudaSuccess && argmax_dst != out_tokens) {
            memcpy(out_tokens, argmax_dst, (size_t)num_outputs * sizeof(uint32_t));
        }
    } else {
        err = cudaStreamSynchronize(m->stream);
    }
    if (err != cudaSuccess && need_sync_on_err) (void)cudaStreamSynchronize(m->stream);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

#endif /* PRISM_HAL_CUDA_VARLEN_RUNTIME_CUH */
