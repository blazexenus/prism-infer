#pragma once
#ifndef PRISM_HAL_CUDA_GRAPH_RUNTIME_SECURE_ZERO_CUH
#define PRISM_HAL_CUDA_GRAPH_RUNTIME_SECURE_ZERO_CUH

typedef struct CgZeroRange {
    void* ptr;
    size_t bytes;
} CgZeroRange;

static inline void cg_volatile_zero(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0u) return;
    volatile unsigned char* p = (volatile unsigned char*)ptr;
    for (size_t i = 0u; i < bytes; ++i) p[i] = 0u;
}

static inline void cg_zero_ranges_device(
    const CgZeroRange* ranges,
    size_t count,
    cudaStream_t stream
) {
    for (size_t i = 0u; i < count; ++i) {
        if (ranges[i].ptr && ranges[i].bytes > 0u) {
            cudaMemsetAsync(ranges[i].ptr, 0, ranges[i].bytes, stream);
        }
    }
}

static inline int cg_current_sample_dev(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return dev;
}

/** Zeroes all request-scoped device activation, logits, and sampling buffers on `m->stream`. */
static inline void cg_zero_request_scratch_device_locked(CudaGraphModel* m, uint32_t max_hd) {
    const size_t B = m->varlen_act_cap ? (size_t)m->varlen_act_cap : (size_t)CUDA_GRAPH_PREFILL_CHUNK;
    const size_t h = m->cfg.hidden_size;
    const size_t max_q = m->max_q_dim;
    const size_t max_kv = m->max_kv_dim;
    const size_t max_inter = m->max_inter_dim;
    const size_t max_q_out = m->cfg.attn_output_gate ? (max_q * 2u) : max_q;
    const size_t xq_cap = (size_t)m->buf_xq_cap;
    const size_t nl = m->cfg.num_layers;
    const size_t pd = m->cfg.ple_dim;
    const size_t hc = m->cfg.qwen4_hc_count;
    const size_t lr = m->cfg.qwen4_hc_lowrank;
    const size_t ne = m->cfg.moe_num_experts;
    const size_t tk = m->cfg.moe_top_k;
    const size_t mi = m->cfg.moe_inter_dim;
    const size_t gdn_conv_dim = 2u * (size_t)m->cfg.gdn_num_k_heads * m->cfg.gdn_k_head_dim
        + (size_t)m->cfg.gdn_num_v_heads * m->cfg.gdn_v_head_dim;
    const size_t gdn_val_dim = (size_t)m->cfg.gdn_num_v_heads * m->cfg.gdn_v_head_dim;
    const size_t router_in_elems = (m->q4_ple_embed_dim > h) ? (size_t)m->q4_ple_embed_dim : h;
    const size_t ple_b_cap = (size_t)m->ple_batch.cap;
    const size_t qsa_b_cap = (size_t)m->qsa_batch_cap;
    const size_t qsa_q_bytes = qsa_b_cap ? ((qsa_b_cap * (size_t)m->qsa_max_q_dim * sizeof(float)) ? (qsa_b_cap * (size_t)m->qsa_max_q_dim * sizeof(float)) : 16u) : 0u;
    const size_t qsa_k_bytes = qsa_b_cap ? ((qsa_b_cap * (size_t)m->qsa_max_kv_dim * sizeof(float)) ? (qsa_b_cap * (size_t)m->qsa_max_kv_dim * sizeof(float)) : 16u) : 0u;
    const size_t qsa_w_bytes = qsa_b_cap ? ((qsa_b_cap * (size_t)m->qsa_max_n_heads * sizeof(float)) ? (qsa_b_cap * (size_t)m->qsa_max_n_heads * sizeof(float)) : 16u) : 0u;
    const size_t qsa_sub_cap = (size_t)m->qsa_sel_sub_cap;
    const size_t qsa_blk_cap = (size_t)m->qsa_sel_blk_cap;
    const size_t qsa_cand_cap = (size_t)m->qsa_sel_cand_cap;
    const size_t qsa_words_cap = (size_t)m->qsa_sel_words_cap;
    const size_t qsa_act_cap = (size_t)m->qsa_sel_active_cap;
    const CgZeroRange dev_ranges[] = {
        { m->buf_x, B * h * sizeof(float) },
        { m->buf_norm, B * h * sizeof(float) },
        { m->buf_norm_raw, B * h * sizeof(float) },
        { m->buf_qkv_all, B * (max_q_out + 2u * max_kv) * sizeof(float) },
        { m->buf_q, B * max_q * sizeof(float) },
        { m->buf_q_raw, B * max_q_out * sizeof(float) },
        { m->buf_attn_gate, B * max_q * sizeof(float) },
        { m->buf_k, B * max_kv * sizeof(float) },
        { m->buf_v, B * max_kv * sizeof(float) },
        { m->buf_attn, B * max_q * sizeof(float) },
        { m->buf_gate_up, B * (2u * max_inter) * sizeof(float) },
        { m->buf_gate, B * max_inter * sizeof(float) },
        { m->buf_up, B * max_inter * sizeof(float) },
        { m->buf_act, B * max_inter * sizeof(float) },
        { m->buf_logits, (size_t)m->cfg.vocab_size * sizeof(float) },
        { m->buf_verify_logits, (size_t)m->buf_verify_logits_cap * m->cfg.vocab_size * sizeof(float) },
        { m->buf_argmax, (size_t)m->buf_argmax_cap * sizeof(uint32_t) },
        { m->buf_argmax_pv, 64u * sizeof(float) },
        { m->buf_argmax_pi, 64u * sizeof(uint32_t) },
        { m->buf_flash_o, (size_t)m->cfg.num_q_heads * CUDA_GRAPH_FLASH_MAX_SPLITS * max_hd * sizeof(float) },
        { m->buf_flash_m, (size_t)m->cfg.num_q_heads * CUDA_GRAPH_FLASH_MAX_SPLITS * sizeof(float) },
        { m->buf_flash_l, (size_t)m->cfg.num_q_heads * CUDA_GRAPH_FLASH_MAX_SPLITS * sizeof(float) },
        { m->buf_tok_ids, B * sizeof(uint32_t) },
        { m->buf_rope_pos, B * sizeof(uint32_t) },
        { m->buf_doc_starts, B * sizeof(uint32_t) },
        { m->buf_tree_positions, (size_t)PRISM_MAX_TREE_VERIFY_TOKENS * sizeof(uint32_t) },
        { m->buf_tree_masks, (size_t)PRISM_MAX_TREE_VERIFY_TOKENS * sizeof(uint64_t) },
        { m->d_batch_tok_ids, (size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t) },
        { m->d_batch_positions, (size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t) },
        { m->d_batch_kv_slots, (size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t) },
        { m->buf_gather_src, 256u * sizeof(uint32_t) },
        { m->buf_gather_dst, 256u * sizeof(uint32_t) },
        { m->buf_rerank_out, (size_t)m->rerank_out_cap * h * sizeof(float) },
        { m->buf_xq, B * xq_cap },
        { m->buf_xs, B * (xq_cap / 64u + 4u) * sizeof(float) },
        { m->buf_q8_1_ds, ((xq_cap >> 5) + 4u) * sizeof(float2) },
        { m->buf_xq_batch, (size_t)CG_BATCH_DP4A_MAX_B * xq_cap },
        { m->buf_q8_1_ds_batch, (size_t)CG_BATCH_DP4A_MAX_B * ((xq_cap >> 5) + 4u) * sizeof(float2) },
        { m->buf_tc_w_f16, m->buf_tc_w_cap * sizeof(__half) },
        { m->buf_tc_x_f16, m->buf_tc_x_cap * sizeof(__half) },
        { m->buf_tc_amax, 64u * sizeof(float) },
        { m->buf_tc_scale_w, sizeof(float) },
        { m->buf_tc_scale_x, sizeof(float) },
        { m->d_step_params, 8u * sizeof(uint32_t) },
        { m->d_async_out, 2u * sizeof(uint32_t) },
        { m->async_sample_ws.d_part_vals, (size_t)CG_SAMPLE_NUM_TGS * 65u * sizeof(float) },
        { m->async_sample_ws.d_part_idx, (size_t)CG_SAMPLE_NUM_TGS * 64u * sizeof(uint32_t) },
        { m->async_sample_ws.d_hist, (size_t)m->async_sample_ws.hist_cap * sizeof(uint32_t) },
        { m->async_sample_ws.d_mask, (size_t)m->async_sample_ws.mask_cap * sizeof(uint32_t) },
        { m->buf_gdn_in, B * (gdn_conv_dim + gdn_val_dim + 2u * (size_t)m->cfg.gdn_num_v_heads) * sizeof(float) },
        { m->buf_gdn_qkv, B * gdn_conv_dim * sizeof(float) },
        { m->buf_gdn_z, B * gdn_val_dim * sizeof(float) },
        { m->buf_gdn_a, B * (size_t)m->cfg.gdn_num_v_heads * sizeof(float) },
        { m->buf_gdn_b, B * (size_t)m->cfg.gdn_num_v_heads * sizeof(float) },
        { m->buf_gdn_out, B * gdn_val_dim * sizeof(float) },
        { m->buf_ple_tok, nl * pd * sizeof(float) },
        { m->buf_ple_proj, nl * pd * sizeof(float) },
        { m->buf_ple_ctx, nl * pd * sizeof(float) },
        { m->buf_ple_gate, pd * sizeof(float) },
        { m->buf_ple_act, pd * sizeof(float) },
        { m->ple_batch.d_tok, ple_b_cap * nl * pd * sizeof(float) },
        { m->ple_batch.d_proj, ple_b_cap * nl * pd * sizeof(float) },
        { m->ple_batch.d_ctx, ple_b_cap * nl * pd * sizeof(float) },
        { m->ple_batch.d_gate, ple_b_cap * pd * sizeof(float) },
        { m->ple_batch.d_act, ple_b_cap * pd * sizeof(float) },
        { m->buf_q4_hc_streams, hc * h * sizeof(float) },
        { m->buf_q4_hc_normed, hc * h * sizeof(float) },
        { m->buf_q4_hc_low, lr * sizeof(float) },
        { m->buf_q4_hc_inject, hc * sizeof(float) },
        { m->buf_q4_block_out, h * sizeof(float) },
        { m->buf_q4_shared_out, h * sizeof(float) },
        { m->buf_q4_shared_gate, sizeof(float) },
        { m->buf_q4_ple_embed, (size_t)m->q4_ple_embed_dim * sizeof(float) },
        { m->buf_q4_ple_key, hc * h * sizeof(float) },
        { m->buf_q4_ple_val, h * sizeof(float) },
        { m->buf_moe_router_in, router_in_elems * sizeof(float) },
        { m->buf_moe_router_logits, ne * sizeof(float) },
        { m->buf_moe_top_idx, tk * sizeof(uint32_t) },
        { m->buf_moe_top_w, tk * sizeof(float) },
        { m->buf_moe_h1, h * sizeof(float) },
        { m->buf_moe_act, tk * mi * sizeof(float) },
        { m->buf_moe_out, h * sizeof(float) },
        { m->buf_moe_accum, B * h * sizeof(float) },
        { m->buf_moe_slot_map, tk * sizeof(int32_t) },
        { m->buf_moe_need_fill, tk * sizeof(uint32_t) },
        { m->buf_moe_lookahead_idx, tk * sizeof(uint32_t) },
        { m->buf_moe_lookahead_slot_map, tk * sizeof(int32_t) },
        { m->buf_moe_lookahead_need_fill, tk * sizeof(uint32_t) },
        { m->buf_moe_batch_router, B * ne * sizeof(float) },
        { m->buf_moe_batch_top_idx, B * tk * sizeof(uint32_t) },
        { m->buf_moe_batch_top_w, B * tk * sizeof(float) },
        { m->buf_moe_bucket_tok, B * tk * sizeof(uint32_t) },
        { m->buf_moe_bucket_w, B * tk * sizeof(float) },
        { m->buf_moe_batch_in, B * h * sizeof(float) },
        { m->buf_moe_batch_x, B * h * sizeof(float) },
        { m->buf_moe_batch_gu, B * (2u * mi) * sizeof(float) },
        { m->buf_moe_batch_act, B * mi * sizeof(float) },
        { m->buf_moe_batch_dn, B * h * sizeof(float) },
        { m->buf_moe_batch_out, B * h * sizeof(float) },
        { m->buf_qsa_q, qsa_q_bytes },
        { m->buf_qsa_k, qsa_k_bytes },
        { m->buf_qsa_w, qsa_w_bytes },
        { m->buf_qsa_blk_scores, qsa_sub_cap * qsa_blk_cap * sizeof(float) },
        { m->buf_qsa_blk_order, qsa_sub_cap * qsa_blk_cap * sizeof(uint32_t) },
        { m->buf_qsa_cand_pos, qsa_sub_cap * qsa_cand_cap * sizeof(uint32_t) },
        { m->buf_qsa_cand_score, qsa_sub_cap * qsa_cand_cap * sizeof(float) },
        { m->buf_qsa_bits, qsa_sub_cap * qsa_words_cap * sizeof(uint32_t) },
        { m->buf_qsa_active_idx, qsa_sub_cap * qsa_act_cap * sizeof(uint32_t) },
        { m->buf_qsa_active_cnt, qsa_sub_cap * sizeof(uint32_t) }
    };
    cg_zero_ranges_device(dev_ranges, sizeof(dev_ranges) / sizeof(dev_ranges[0]), m->stream);

    int dev = cg_current_sample_dev();
    PRISM_MUTEX_LOCK(&g_cg_sample_mutex);
    CgSampleWorkspace* ws = &g_cg_sample_ws[dev];
    const CgZeroRange sample_dev[] = {
        { ws->d_part_vals, (size_t)CG_SAMPLE_NUM_TGS * 65u * sizeof(float) },
        { ws->d_part_idx, (size_t)CG_SAMPLE_NUM_TGS * 64u * sizeof(uint32_t) },
        { ws->d_out, 2u * sizeof(uint32_t) },
        { ws->d_hist, (size_t)ws->hist_cap * sizeof(uint32_t) },
        { ws->d_mask, (size_t)ws->mask_cap * sizeof(uint32_t) }
    };
    cg_zero_ranges_device(sample_dev, sizeof(sample_dev) / sizeof(sample_dev[0]), m->stream);
    PRISM_MUTEX_UNLOCK(&g_cg_sample_mutex);
}

/** Zeroes host-pinned request scratch and sampling buffers after stream sync. */
static inline void cg_zero_request_scratch_host_locked(CudaGraphModel* m) {
    const size_t B = CUDA_GRAPH_PREFILL_CHUNK;
    const size_t nl = m->cfg.num_layers;
    const size_t pd = m->cfg.ple_dim;
    const size_t tk = m->cfg.moe_top_k;
    const CgZeroRange host_ranges[] = {
        { m->h_argmax_pinned, sizeof(uint32_t) },
        { m->h_step_params, 8u * sizeof(uint32_t) },
        { m->h_async_out, 2u * sizeof(uint32_t) },
        { m->h_async_hist_pinned, (size_t)m->h_async_hist_cap * sizeof(uint32_t) },
        { m->h_async_mask_pinned, (size_t)m->h_async_mask_cap * sizeof(uint32_t) },
        { m->h_batch_meta_pinned, (size_t)(3u * PRISM_MAX_KV_SLOTS) * sizeof(uint32_t) },
        { m->h_batch_argmax_pinned, (size_t)PRISM_MAX_KV_SLOTS * sizeof(uint32_t) },
        { m->h_ple_tok_pinned, nl * pd * sizeof(float) },
        { m->ple_batch.h_tok_pinned, (size_t)m->ple_batch.cap * nl * pd * sizeof(float) },
        { m->h_q4_ple_pinned, (size_t)m->q4_ple_embed_dim * sizeof(float) },
        { m->h_moe_top_idx, tk * sizeof(uint32_t) },
        { m->h_moe_slot_map, tk * sizeof(int32_t) },
        { m->h_moe_need_fill, tk * sizeof(uint32_t) },
        { m->h_moe_exec_slot_map, tk * sizeof(int32_t) },
        { m->h_moe_batch_top_idx, B * tk * sizeof(uint32_t) },
        { m->h_moe_batch_top_w, B * tk * sizeof(float) },
        { m->h_moe_bucket_tok, B * tk * sizeof(uint32_t) },
        { m->h_moe_bucket_w, B * tk * sizeof(float) }
    };
    for (size_t i = 0u; i < sizeof(host_ranges) / sizeof(host_ranges[0]); ++i) {
        cg_volatile_zero(host_ranges[i].ptr, host_ranges[i].bytes);
    }
    int dev = cg_current_sample_dev();
    PRISM_MUTEX_LOCK(&g_cg_sample_mutex);
    cg_volatile_zero(g_cg_sample_ws[dev].h_out_pinned, 2u * sizeof(uint32_t));
    PRISM_MUTEX_UNLOCK(&g_cg_sample_mutex);
}

#endif /* PRISM_HAL_CUDA_GRAPH_RUNTIME_SECURE_ZERO_CUH */
