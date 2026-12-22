#ifndef PRISM_HAL_CUDA_GRAPH_RUNTIME_CUH
#define PRISM_HAL_CUDA_GRAPH_RUNTIME_CUH

#include "cuda_common.cuh"
#include "cuda_loader.cuh"
#include "cuda_vendor_gemm.cuh"
#include "cuda_qwen4_gdn.cuh"
#include "cuda_gemv_quant.cuh"
#include "cuda_attn.cuh"
#include "cuda_moe.cuh"
#include "cuda_qsa.cuh"

static inline uint32_t cg_resolve_kv_slots(uint32_t raw_slots) {
    if (raw_slots == 0u) return 1u;
    return (raw_slots > PRISM_MAX_KV_SLOTS) ? PRISM_MAX_KV_SLOTS : raw_slots;
}

static inline size_t cg_kv_elem_bytes(uint32_t kv_dtype) {
    return (kv_dtype == PRISM_KV_DTYPE_FP16) ? 2u : 1u;
}

#define CG_REPACK_MAX_SLOTS      17u
#define CG_REPACK_HASH_CAP       4096u
#define CG_REPACK_SENTINEL_MAGIC 0x52504B31u /* "RPK1" */

typedef struct CgRepackedTensor {
    uint32_t magic;
    uint32_t active;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t sm_stride;
    uint8_t inplace_freed;
    uint8_t* d_qs;
    void* d_sm;
    size_t total_bytes;
} CgRepackedTensor;

/* ==================== Model State & Host Management ==================== */

typedef struct CudaLayerState {
    uint32_t layer_kind;
    uint32_t sliding_window;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t partial_rotary_dim;
    uint32_t is_nope;
    uint32_t inter_dim;
    int32_t kv_source_layer;
    float rope_theta;
    float layer_scalar;
    uint32_t w4_mask;
    uint32_t qkv_fused;
    uint32_t qkv_fused_w4;
    uint32_t gate_up_fused;
    uint32_t gate_up_fused_w4;
    CgWeightSpec slot_specs[12];
    CgWeightSpec qkv_fused_spec;
    CgWeightSpec gate_up_fused_spec;
    CgWeightSpec moe_gu_spec;
    CgWeightSpec moe_up_spec;
    CgWeightSpec moe_dn_spec;
    uint32_t eff_moe_mode;
    uint32_t has_dense_mlp;
    uint8_t has_down_w;
    uint8_t has_ple_weights;

    float* input_norm;
    float* post_attn_norm;
    float* attn_post_norm;
    float* mlp_post_norm;
    float* q_norm;
    float* k_norm;
    uint32_t q_norm_len;
    uint32_t k_norm_len;
    float* attn_sinks;

    uint8_t* qkv_w;
    void* qkv_s;
    float* qkv_b;
    uint8_t* q_w;
    void* q_s;
    float* q_b;
    uint8_t* k_w;
    void* k_s;
    float* k_b;
    uint8_t* v_w;
    void* v_s;
    float* v_b;
    uint8_t* o_w;
    void* o_s;
    float* o_b;

    uint8_t* gate_up_w;
    void* gate_up_s;
    uint8_t* gate_w;
    void* gate_s;
    uint8_t* up_w;
    void* up_s;
    uint8_t* down_w;
    void* down_s;

    /* Gemma-4 PLE per-layer */
    uint8_t* ple_gate_w;
    void* ple_gate_s;
    uint32_t ple_gate_w4;
    CgWeightSpec ple_gate_spec;
    uint8_t* ple_proj_w;
    void* ple_proj_s;
    uint32_t ple_proj_w4;
    CgWeightSpec ple_proj_spec;
    float* ple_post_norm;

    /* Dense Partial Layer Offload (1 = Zero-Copy Pinned-RAM, 2 = Pageable RAM + VRAM staging) */
    uint32_t dense_on_host;
    void* dense_host_ptrs[6];
    size_t dense_host_bytes[6];
    size_t dense_host_pinned_bytes;

    /* Gemma-4 Parallel & General Sparse MoE per-layer (VRAM or zero-copy Pinned-RAM Offload) */
    __half* moe_router_proj_f16;
    float* moe_router_bias;
    float* moe_router_scale;
    float* moe_per_expert_scale;
    float* moe_pre_norm_2;
    float* moe_post_norm_1;
    float* moe_post_norm_2;
    uint8_t* moe_gate_up_w;
    void* moe_gate_up_s;
    uint8_t* moe_down_w;
    void* moe_down_s;
    void* moe_host_gu_w;
    void* moe_host_gu_s;
    void* moe_host_dn_w;
    void* moe_host_dn_s;
    uint32_t moe_is_w4;
    uint32_t moe_down_wht;
    uint32_t moe_on_host;
    uint32_t moe_external_tiered;
    uint32_t next_ext_moe_layer_idx;
    uint32_t moe_split_gate_up;
    uint32_t moe_interleaved_gate_up;
    float* moe_router_linear_bias;
    float* moe_gate_bias;
    float* moe_up_bias;
    float* moe_down_bias;
    uint32_t moe_host_is_pinned;     /* 1 = cudaHostAllocMapped, 0 = pageable malloc + VRAM stage */
    size_t moe_host_pinned_bytes;
    size_t moe_gu_w_bytes;
    size_t moe_gu_s_bytes;
    size_t moe_dn_w_bytes;
    size_t moe_dn_s_bytes;
    uint32_t moe_last_top_idx[16];
    uint32_t moe_last_top_count;
    /* GPU-Resident 4-Way Set-Associative VRAM ExpertCachePool for Host-Offloaded MoE layers (W4/GGML/W8/FP8/NVFP4) */
    uint32_t moe_cache_slots;
    uint8_t* moe_cache_gu_w;
    void* moe_cache_gu_s;
    uint8_t* moe_cache_dn_w;
    void* moe_cache_dn_s;
    uint32_t* moe_cache_tags;
    uint32_t* moe_cache_rr;

    /* KV8 cache */
    uint32_t kv_cap;
    int8_t* k_cache;
    int8_t* v_cache;
    __half* k_scale;
    __half* v_scale;

    /* Gated DeltaNet (GDN) weights & recurrent state */
    uint32_t gdn_in_fused;
    CgWeightSpec gdn_in_fused_spec;
    uint8_t* gdn_in_w;
    void* gdn_in_s;
    uint8_t* gdn_qkv_w;
    void* gdn_qkv_s;
    uint8_t* gdn_z_w;
    void* gdn_z_s;
    uint8_t* gdn_a_w;
    void* gdn_a_s;
    uint8_t* gdn_b_w;
    void* gdn_b_s;
    uint8_t* gdn_out_w;
    void* gdn_out_s;
    float* gdn_conv1d_w;
    float* gdn_a_log;
    float* gdn_dt_bias;
    float* gdn_norm_w;
    float* gdn_conv_state;
    float* gdn_ssm_state;
    float* gdn_conv_shadow;
    float* gdn_ssm_shadow;
    size_t gdn_conv_slot_elems;
    size_t gdn_ssm_slot_elems;

    /* Qwen4 Hyper-Connections & Shared Expert Gate */
    float* q4_attn_hc_norm;
    __half* q4_attn_hc_down;
    __half* q4_attn_hc_up;
    __half* q4_attn_hc_inject;
    float* q4_mlp_hc_norm;
    __half* q4_mlp_hc_down;
    __half* q4_mlp_hc_up;
    __half* q4_mlp_hc_inject;
    __half* q4_shared_expert_gate;

    /* QSA Sparse Attention weights & per-slot key state */
    uint32_t has_qsa;
    uint32_t qsa_n_heads;
    uint32_t qsa_kv_heads;
    uint32_t qsa_head_dim;
    uint32_t qsa_budget;
    uint32_t qsa_compress_ratio;
    float qsa_eps;
    uint8_t* qsa_q_w;
    void* qsa_q_s;
    CgWeightSpec qsa_q_spec;
    uint8_t* qsa_k_w;
    void* qsa_k_s;
    CgWeightSpec qsa_k_spec;
    uint8_t* qsa_weights_w;
    void* qsa_weights_s;
    CgWeightSpec qsa_weights_spec;
    uint32_t qsa_has_weights_proj;
    float* qsa_q_norm;
    uint32_t qsa_q_norm_len;
    float* qsa_k_norm_w;
    uint32_t qsa_k_norm_w_len;
    float* qsa_k_norm_b;
    uint32_t qsa_k_norm_b_len;
    uint32_t qsa_cap;
    uint32_t qsa_block_cap;
    float* qsa_token_keys;
    float* qsa_block_keys;
    float* qsa_token_keys_shadow;
    float* qsa_block_keys_shadow;
    uint32_t qsa_seq_len[PRISM_MAX_KV_SLOTS];
    uint32_t qsa_seq_len_shadow;
    uint32_t qsa_shadow_slot;

    /* Phase 2 Paged KV physical block pool + load-time repacked SOA sidecars */
    int8_t* paged_k_cache;
    int8_t* paged_v_cache;
    __half* paged_k_scale;
    __half* paged_v_scale;
    uint32_t paged_kv_num_blocks;
    uint32_t paged_kv_block_size;
    CgRepackedTensor repacked_slots[CG_REPACK_MAX_SLOTS];
} CudaLayerState;

typedef struct CgExtVramSlot {
    uint64_t key;
    uint8_t* dev_base;
    uint8_t* dev_gate;
    uint8_t* dev_up;
    uint8_t* dev_down;
    uint32_t gate_ggml_kind;
    uint32_t up_ggml_kind;
    uint32_t down_ggml_kind;
    int32_t lru_prev;
    int32_t lru_next;
    uint64_t pin_step;
} CgExtVramSlot;

#define CG_GRAPH_SPLIT_BUCKETS 4
#define CG_GRAPH_MODES 2
#define CG_GRAPH_SLOTS (CG_GRAPH_SPLIT_BUCKETS * CG_GRAPH_MODES)

typedef struct CgGraphSegment {
    uint32_t start_layer; /* inclusive */
    uint32_t end_layer;   /* exclusive */
    int includes_embed;
    int includes_head;
    cudaGraphExec_t exec[CG_GRAPH_SLOTS];
    int capture_disabled[CG_GRAPH_SLOTS];
} CgGraphSegment;

typedef struct CgVarlenGraphKey {
    uint32_t kv_cap;
    uint32_t paged_kv_enabled;
    uint32_t paged_kv_num_blocks;
    uint32_t varlen_block_cap;
    uint32_t ple_batch_cap;
    uint32_t logits_cap;
    uint8_t use_ple_table;
    uint8_t varlen_split_ready;
    uint8_t argmax_batch_ready;
} CgVarlenGraphKey;

typedef struct CudaGraphModel {
    PrismMetalModelConfig cfg;
    PrismMutex model_mutex;
    cudaStream_t stream;
    cudaStream_t copy_stream;
    cudaStream_t prefetch_stream;
    cudaEvent_t copy_done_event;
    cudaEvent_t router_ready_event;
    cudaEvent_t prefetch_done_event;
    cudaEvent_t lookahead_ready_event;
    int capturing_graph;
    uint32_t max_q_dim;
    uint32_t max_kv_dim;
    uint32_t max_inter_dim;

    __half* embed_f16;
    void* embed_f16_host;
    uint32_t embed_f16_is_host_mapped;
    /* Direct GGML GPU embedding lookup (ABI 210 Wave 2C) */
    uint8_t* embed_ggml_w;
    size_t embed_ggml_bytes;
    size_t embed_ggml_row_bytes;
    uint32_t embed_ggml_abi_kind;
    uint32_t embed_ggml_type;
    uint32_t embed_ggml_reuses_lm_head;
    float* final_norm;
    float* rope_inv_freq_global;
    float* rope_inv_freq_local;
    float rope_attn_factor;
    uint8_t* lm_head_w;
    void* lm_head_s;
    CgWeightSpec lm_head_spec;
    uint32_t lm_head_is_w4;
    uint32_t lm_head_no_wht;
    uint8_t has_separate_lm_head;
    uint8_t repack_inplace_active;

    /* Gemma-4 PLE global */
    uint8_t* ple_model_proj_w;
    void* ple_model_proj_s;
    uint32_t ple_model_proj_w4;
    CgWeightSpec ple_model_proj_spec;
    float* ple_proj_norm;
    float* buf_ple_tok;
    float* buf_ple_proj;
    float* buf_ple_ctx;
    float* buf_ple_gate;
    float* buf_ple_act;
    float* h_ple_tok_pinned;
    CgPleBatchState ple_batch;
    /* GPU-resident PLE TableLookup (ABI 210 Phase 1) */
    uint8_t* d_ple_table;
    size_t ple_table_bytes;
    size_t ple_table_row_bytes;
    uint32_t ple_table_num_rows;
    uint32_t ple_table_abi_kind;
    float ple_table_embed_scale;

    /* Gemma-4 Parallel MoE scratch */
    float* buf_moe_router_in;
    float* buf_moe_router_logits;
    uint32_t* buf_moe_top_idx;
    float* buf_moe_top_w;
    float* buf_moe_h1;
    float* buf_moe_act;
    float* buf_moe_out;
    float* buf_moe_accum;
    int32_t* buf_moe_slot_map;
    uint32_t* buf_moe_need_fill;
    uint32_t* buf_moe_lookahead_idx;
    int32_t* buf_moe_lookahead_slot_map;
    uint32_t* buf_moe_lookahead_need_fill;
    uint32_t* h_moe_top_idx;
    int32_t* h_moe_slot_map;
    uint32_t* h_moe_need_fill;
    int32_t* h_moe_exec_slot_map;
    uint32_t* buf_moe_stage_idx;
    uint8_t* moe_stage_gu_w;
    void* moe_stage_gu_s;
    uint8_t* moe_stage_dn_w;
    void* moe_stage_dn_s;
    size_t moe_stage_gu_w_cap;
    size_t moe_stage_gu_s_cap;
    size_t moe_stage_dn_w_cap;
    size_t moe_stage_dn_s_cap;
    /* Pre-allocated pinned HOST_STAGE zero-copy staging ring (1-2 cold experts per layer) */
    uint32_t host_stage_ring_cap;
    uint32_t host_stage_cursor;
    size_t host_stage_gu_w_stride;
    size_t host_stage_gu_s_stride;
    size_t host_stage_dn_w_stride;
    size_t host_stage_dn_s_stride;
    uint8_t* h_host_stage_gu_w;
    uint8_t* d_host_stage_gu_w;
    void* h_host_stage_gu_s;
    void* d_host_stage_gu_s;
    uint8_t* h_host_stage_dn_w;
    uint8_t* d_host_stage_dn_w;
    void* h_host_stage_dn_s;
    void* d_host_stage_dn_s;
    cudaEvent_t host_stage_events[4];
    cudaEvent_t host_stage_copy_events[4];
    /* Layer-major high-M batched MoE prefill scratch + 2-slot CE DMA ping-pong */
    float* buf_moe_batch_router;
    uint32_t* buf_moe_batch_top_idx;
    float* buf_moe_batch_top_w;
    uint32_t* h_moe_batch_top_idx;
    float* h_moe_batch_top_w;
    uint32_t* buf_moe_bucket_tok;
    float* buf_moe_bucket_w;
    uint32_t* h_moe_bucket_tok;
    float* h_moe_bucket_w;
    float* buf_moe_batch_in;
    float* buf_moe_batch_x;
    float* buf_moe_batch_gu;
    float* buf_moe_batch_act;
    float* buf_moe_batch_dn;
    float* buf_moe_batch_out;
    uint8_t* moe_batch_stage_gu_w[2];
    void* moe_batch_stage_gu_s[2];
    uint8_t* moe_batch_stage_dn_w[2];
    void* moe_batch_stage_dn_s[2];
    size_t moe_batch_stage_gu_w_cap;
    size_t moe_batch_stage_gu_s_cap;
    size_t moe_batch_stage_dn_w_cap;
    size_t moe_batch_stage_dn_s_cap;
    cudaEvent_t moe_batch_dma_done[2];
    cudaEvent_t moe_batch_comp_done[2];
    uint64_t moe_pinned_budget_bytes;
    uint64_t moe_pinned_allocated_bytes;
    uint8_t* dense_stage_w[2];
    void* dense_stage_s[2];
    size_t dense_stage_w_cap;
    size_t dense_stage_s_cap;
    cudaEvent_t dense_stage_ready[2];
    cudaEvent_t dense_stage_consumed[2];
    int has_host_moe_layers;
    uint64_t* h_moe_cache_stats;
    uint64_t* d_moe_cache_stats;
    uint32_t* h_moe_dispatch_counts;
    uint32_t* h_moe_dispatch_offsets;
    uint32_t* h_moe_dispatch_cursor;
    uint32_t* h_moe_dispatch_active_experts;
    uint32_t* d_moe_dispatch_packed;
    uint32_t* h_moe_dispatch_packed;
    uint32_t moe_dispatch_cap;

    /* Global VRAM GGML Hot Expert LRU Pool (External Tiered MoE) */
    uint32_t has_ext_tiered_moe;
    PrismExternalMoeFetchFn ext_moe_fetch_fn;
    PrismExternalMoeReleaseFn ext_moe_release_fn;
    PrismExternalMoePrefetchAsyncFn ext_moe_prefetch_async_fn;
    uint32_t ext_moe_v2_flags;
    void* ext_moe_user_ctx;
    uint32_t* d_lookahead_top_idx;
    float* d_lookahead_top_w;
    float* d_lookahead_logits;
    uint32_t* h_lookahead_top_idx_pinned;
    size_t ext_slot_gate_bytes;
    size_t ext_slot_up_bytes;
    size_t ext_slot_down_bytes;
    size_t ext_slot_total_bytes;
    uint32_t ext_pool_num_slots;
    uint32_t ext_pool_num_slabs;
    uint8_t* ext_pool_slabs[64];
    CgExtVramSlot* ext_pool_slots;
    uint32_t ext_hash_cap;
    uint64_t* ext_hash_keys;
    int32_t* ext_hash_slots;
    int32_t ext_lru_head;
    int32_t ext_lru_tail;
    uint64_t ext_step_seq;
    CgExtExpertExecDesc* h_ext_descs;
    CgExtExpertExecDesc* d_ext_descs;
    PrismExternalExpertSlice* h_ext_miss_slices;
    uint32_t* h_ext_miss_ids;
    uint8_t* h_ext_stage_buf;
    size_t ext_stage_cap;

    /* GDN scratch */
    float* buf_gdn_in;
    float* buf_gdn_qkv;
    float* buf_gdn_z;
    float* buf_gdn_a;
    float* buf_gdn_b;
    float* buf_gdn_out;

    /* Qwen4 Hyper-Connections & PLE state */
    int has_gdn;
    int shadow_captured;
    int q4_attached;
    uint32_t q4_batch_cap;
    float* q4_final_hc_norm;
    __half* q4_final_hc_down;
    __half* q4_final_hc_up;
    float* buf_q4_hc_streams;
    float* buf_q4_hc_normed;
    float* buf_q4_hc_low;
    float* buf_q4_hc_inject;
    float* buf_q4_block_out;
    float* buf_q4_shared_out;
    float* buf_q4_shared_gate;
    int32_t q4_ple_layer_idx;
    uint32_t q4_ple_embed_dim;
    uint32_t q4_ple_conv_kernel;
    uint32_t q4_ple_conv_dilation;
    uint32_t q4_ple_conv_slen;
    uint32_t q4_ple_conv_cursor[PRISM_MAX_KV_SLOTS];
    uint32_t q4_ple_next_pos[PRISM_MAX_KV_SLOTS];
    uint32_t q4_ple_needs_reset[PRISM_MAX_KV_SLOTS];
    uint32_t q4_ple_next_pos_shadow;
    uint32_t q4_ple_needs_reset_shadow;
    uint32_t q4_ple_shadow_slot;
    uint8_t* q4_ple_key_w;
    __half* q4_ple_key_s;
    uint32_t q4_ple_key_w4;
    uint8_t* q4_ple_val_w;
    __half* q4_ple_val_s;
    uint32_t q4_ple_val_w4;
    float* q4_ple_norm_key;
    float* q4_ple_norm_query;
    float* q4_ple_norm_conv;
    float* q4_ple_conv_w;
    float* q4_ple_conv_ring;
    float* q4_ple_conv_ring_shadow;
    uint32_t q4_ple_conv_cursor_shadow;
    float* buf_q4_ple_embed;
    float* buf_q4_ple_key;
    float* buf_q4_ple_val;
    float* h_q4_ple_pinned;
    uint32_t q4_ple_batch_cap;
    float* buf_q4_ple_embed_batch;
    float* buf_q4_ple_wht_batch;
    float* buf_q4_ple_key_batch;
    float* buf_q4_ple_val_batch;

    /* Scratch activations (sized for CUDA_GRAPH_PREFILL_CHUNK) */
    float* buf_x;
    float* buf_norm;
    float* buf_norm_raw;
    float* buf_qkv_all;
    float* buf_q;
    float* buf_q_raw;
    float* buf_attn_gate;
    float* buf_k;
    float* buf_v;
    float* buf_attn;
    float* buf_gate_up;
    float* buf_gate;
    float* buf_up;
    float* buf_act;
    float* buf_logits;
    float* buf_verify_logits;
    uint32_t buf_verify_logits_cap;
    uint32_t* buf_argmax;
    float* buf_argmax_pv;
    uint32_t* buf_argmax_pi;
    float* buf_flash_o;
    float* buf_flash_m;
    float* buf_flash_l;
    uint32_t* buf_tok_ids;
    uint32_t* buf_rope_pos;
    uint32_t* buf_doc_starts;
    uint32_t* buf_tree_positions;
    uint64_t* buf_tree_masks;
    uint32_t* d_batch_tok_ids;
    uint32_t* d_batch_positions;
    uint32_t* d_batch_kv_slots;
    uint32_t* buf_gather_src;
    uint32_t* buf_gather_dst;
    float* buf_rerank_out;
    uint32_t rerank_out_cap;
    float* dummy_bias;
    int8_t* buf_xq;
    float* buf_xs;
    float2* buf_q8_1_ds;
    int8_t* buf_xq_batch;
    float2* buf_q8_1_ds_batch;
    uint32_t buf_xq_cap;
    __half* buf_tc_w_f16;
    size_t buf_tc_w_cap;
    __half* buf_tc_x_f16;
    size_t buf_tc_x_cap;
    float* buf_tc_amax;
    float* buf_tc_scale_w;
    float* buf_tc_scale_x;
    int sm_arch;
    uint32_t kv_cache_dtype;
    uint32_t kv_slot_count;
    uint32_t active_kv_slot;
    uint32_t gdn_shadow_slot;
    uint32_t has_dense_on_host;
    uint32_t has_dense_on_host_pageable;
    CgCublasLtCache cublas_cache;

    /* Zero-recapture Piecewise Segmented CUDA Graph capture/replay (4 split-K buckets x 2 modes: greedy / logits) */
    uint32_t* d_step_params;
    uint32_t* h_step_params;
    uint32_t* h_argmax_pinned;
    cudaGraphExec_t graph_exec[CG_GRAPH_SLOTS];
    int graph_capture_disabled[CG_GRAPH_SLOTS];
    CgGraphSegment* segments;
    uint32_t num_segments;

    /* Zero-overhead async decode pipeline (ABI 210 Phase 1) */
    cudaEvent_t async_done_ev;
    uint32_t* d_async_out;
    uint32_t* h_async_out;
    int async_pending;
    CgSampleWorkspace async_sample_ws;
    uint32_t* h_async_hist_pinned;
    uint32_t h_async_hist_cap;
    uint32_t* h_async_mask_pinned;
    uint32_t h_async_mask_cap;

    /* Bucketed CUDA Graph capture for B in 2..=PRISM_MAX_KV_SLOTS batched decode */
    cudaGraphExec_t batch_graph_exec[PRISM_MAX_KV_SLOTS + 1];
    uint32_t batch_graph_kv_cap[PRISM_MAX_KV_SLOTS + 1];
    int batch_graph_capture_disabled[PRISM_MAX_KV_SLOTS + 1];
    uint8_t batch_graph_use_ple_table[PRISM_MAX_KV_SLOTS + 1];
    uint32_t* h_batch_meta_pinned;
    uint32_t* h_batch_argmax_pinned;

    /* QSA Sparse Attention shared scratch buffers */
    uint32_t has_qsa;
    uint32_t qsa_max_q_dim;
    uint32_t qsa_max_kv_dim;
    uint32_t qsa_max_n_heads;
    uint32_t qsa_max_budget;
    uint32_t qsa_max_ratio;
    uint32_t qsa_batch_cap;
    uint32_t qsa_sel_sub_cap;
    uint32_t qsa_sel_blk_cap;
    uint32_t qsa_sel_cand_cap;
    uint32_t qsa_sel_words_cap;
    uint32_t qsa_sel_active_cap;
    float* buf_qsa_q;
    float* buf_qsa_k;
    float* buf_qsa_w;
    float* buf_qsa_blk_scores;
    uint32_t* buf_qsa_blk_order;
    uint32_t* buf_qsa_cand_pos;
    float* buf_qsa_cand_score;
    uint32_t* buf_qsa_bits;
    uint32_t* buf_qsa_active_idx;
    uint32_t* buf_qsa_active_cnt;

    /* Phase 2 Paged KV, Varlen Mixed Batch & Weight Repacking state */
    uint32_t phase2_flags;
    uint32_t paged_kv_enabled;
    uint32_t paged_kv_block_size;
    uint32_t paged_kv_num_blocks;
    uint32_t weight_repack_active;
    uint32_t repacked_layer_count;
    uint64_t repacked_bytes;
    CgRepackedTensor lm_head_repacked;
    const void* repack_hash_keys[CG_REPACK_HASH_CAP];
    const CgRepackedTensor* repack_hash_vals[CG_REPACK_HASH_CAP];

    uint32_t* d_varlen_meta_slab;
    uint32_t* d_varlen_tok_ids;
    uint32_t* d_varlen_rope_pos;
    uint32_t* d_varlen_seq_ids;
    uint32_t* d_varlen_tok_seq;
    uint32_t* d_varlen_seq_tok_off;
    uint32_t* d_varlen_seq_tok_cnt;
    uint32_t* d_varlen_seq_blk_off;
    uint32_t* d_varlen_seq_num_blks;
    uint32_t* d_varlen_block_tables;
    uint32_t* d_varlen_out_tok_idx;
    uint32_t* d_varlen_out_dst_idx;
    uint32_t varlen_block_cap;
    uint32_t varlen_act_cap;
    uint32_t buf_argmax_cap;
    uint32_t* d_varlen_iota;
    uint32_t* d_varlen_ones;
    float* d_varlen_argmax_pv;
    uint32_t* d_varlen_argmax_pi;
    float* d_varlen_split_o;
    float* d_varlen_split_m;
    float* d_varlen_split_l;
    uint32_t varlen_split_ready;
    CgSampleBatchWorkspace varlen_sample_ws;
    uint32_t* h_varlen_meta_pinned;
    uint32_t* h_varlen_bt_pinned;
    uint32_t h_varlen_bt_cap;
    uint32_t* d_varlen_q4_ple_meta;
    uint32_t* h_varlen_q4_ple_meta_pinned;
    cudaGraphExec_t varlen_graph_exec[PRISM_MAX_PAGED_SEQS + 1];
    CgVarlenGraphKey varlen_graph_key[PRISM_MAX_PAGED_SEQS + 1];
    int varlen_graph_capture_disabled[PRISM_MAX_PAGED_SEQS + 1];
    cudaGraphExec_t varlen_graph_logits_exec[PRISM_MAX_PAGED_SEQS + 1];
    CgVarlenGraphKey varlen_graph_logits_key[PRISM_MAX_PAGED_SEQS + 1];
    int varlen_graph_logits_capture_disabled[PRISM_MAX_PAGED_SEQS + 1];

    CudaLayerState* layers;
} CudaGraphModel;

static void cg_reset_paged_kv_locked(CudaGraphModel* m);

static PrismMutex g_cg_mutex = PRISM_MUTEX_INIT;
static CudaGraphModel* g_cg_models[CUDA_GRAPH_MAX_MODELS];
static int g_moe_pinned_budget_has_override = 0;
static uint64_t g_moe_pinned_budget_override_bytes = 0ull;
static uint64_t g_moe_pinned_allocated_bytes = 0ull;
static uint64_t g_vram_reserve_override_bytes = 0ull;

static void cg_invalidate_batch_graphs(CudaGraphModel* m) {
    if (!m) return;
    for (uint32_t b = 0u; b <= PRISM_MAX_KV_SLOTS; ++b) {
        if (m->batch_graph_exec[b]) {
            cudaGraphExecDestroy(m->batch_graph_exec[b]);
            m->batch_graph_exec[b] = NULL;
        }
        m->batch_graph_kv_cap[b] = 0u;
        m->batch_graph_capture_disabled[b] = 0;
        m->batch_graph_use_ple_table[b] = 0u;
    }
}

static void cg_invalidate_varlen_graphs(CudaGraphModel* m) {
    if (!m) return;
    for (uint32_t b = 0u; b <= PRISM_MAX_PAGED_SEQS; ++b) {
        if (m->varlen_graph_exec[b]) {
            cudaGraphExecDestroy(m->varlen_graph_exec[b]);
            m->varlen_graph_exec[b] = NULL;
        }
        memset(&m->varlen_graph_key[b], 0, sizeof(m->varlen_graph_key[b]));
        m->varlen_graph_capture_disabled[b] = 0;
        if (m->varlen_graph_logits_exec[b]) {
            cudaGraphExecDestroy(m->varlen_graph_logits_exec[b]);
            m->varlen_graph_logits_exec[b] = NULL;
        }
        memset(&m->varlen_graph_logits_key[b], 0, sizeof(m->varlen_graph_logits_key[b]));
        m->varlen_graph_logits_capture_disabled[b] = 0;
    }
}

static void cg_invalidate_graphs(CudaGraphModel* m) {
    if (!m) return;
    for (int i = 0; i < CG_GRAPH_SLOTS; ++i) {
        if (m->graph_exec[i]) {
            cudaGraphExecDestroy(m->graph_exec[i]);
            m->graph_exec[i] = NULL;
        }
        m->graph_capture_disabled[i] = 0;
    }
    if (m->segments) {
        for (uint32_t s = 0u; s < m->num_segments; ++s) {
            for (int i = 0; i < CG_GRAPH_SLOTS; ++i) {
                if (m->segments[s].exec[i]) {
                    cudaGraphExecDestroy(m->segments[s].exec[i]);
                    m->segments[s].exec[i] = NULL;
                }
                m->segments[s].capture_disabled[i] = 0;
            }
        }
    }
    cg_invalidate_batch_graphs(m);
    cg_invalidate_varlen_graphs(m);
}

static inline void cg_drain_pending_async_locked(CudaGraphModel* m) {
    if (!m || !m->async_pending) return;
    if (m->async_done_ev) {
        (void)cudaEventSynchronize(m->async_done_ev);
    } else if (m->stream) {
        (void)cudaStreamSynchronize(m->stream);
    }
    m->async_pending = 0;
}

static inline int cg_layer_has_moe_weights(const CudaLayerState* lb) {
    return (lb && (lb->moe_external_tiered != 0u ||
                   lb->moe_gate_up_w != NULL ||
                   (lb->moe_on_host && lb->moe_host_gu_w != NULL))) ? 1 : 0;
}

/* Device-side atomic Shadow-State capture/rollback for GDN & Qwen4 PLE (MTP speculative safety) */
static int cg_state_shadow_op(CudaGraphModel* m, int is_rollback) {
    if (!m) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    cg_drain_pending_async_locked(m);
    if (is_rollback && !m->shadow_captured) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (!is_rollback) {
        m->shadow_captured = 0;
    }
    PrismMetalModelConfig c = m->cfg;
    uint32_t conv_dim = 2u * c.gdn_num_k_heads * c.gdn_k_head_dim + c.gdn_num_v_heads * c.gdn_v_head_dim;
    uint32_t conv_sl = (c.gdn_conv_kernel > 1u) ? (c.gdn_conv_kernel - 1u) : 1u;
    size_t conv_bytes = (size_t)conv_dim * conv_sl * sizeof(float);
    size_t ssm_bytes = (size_t)c.gdn_num_v_heads * c.gdn_k_head_dim * c.gdn_v_head_dim * sizeof(float);

    uint32_t gdn_slot = m->active_kv_slot;
    if (gdn_slot >= m->kv_slot_count) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    int has_gdn_layers = 0;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_LINEAR_GDN || !lb->gdn_conv_state || !lb->gdn_ssm_state) {
            continue;
        }
        has_gdn_layers = 1;
        float* conv_slot = lb->gdn_conv_state + (size_t)gdn_slot * lb->gdn_conv_slot_elems;
        float* ssm_slot = lb->gdn_ssm_state + (size_t)gdn_slot * lb->gdn_ssm_slot_elems;
        if (is_rollback) {
            if (m->gdn_shadow_slot != gdn_slot || !lb->gdn_conv_shadow || !lb->gdn_ssm_shadow) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            if (cudaMemcpyAsync(conv_slot, lb->gdn_conv_shadow, conv_bytes, cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess ||
                cudaMemcpyAsync(ssm_slot, lb->gdn_ssm_shadow, ssm_bytes, cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
        } else {
            if (!lb->gdn_conv_shadow) lb->gdn_conv_shadow = (float*)cg_alloc_zero(conv_bytes);
            if (!lb->gdn_ssm_shadow) lb->gdn_ssm_shadow = (float*)cg_alloc_zero(ssm_bytes);
            if (!lb->gdn_conv_shadow || !lb->gdn_ssm_shadow) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            if (cudaMemcpyAsync(lb->gdn_conv_shadow, conv_slot, conv_bytes, cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess ||
                cudaMemcpyAsync(lb->gdn_ssm_shadow, ssm_slot, ssm_bytes, cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
        }
    }
    if (!is_rollback && has_gdn_layers) {
        m->gdn_shadow_slot = gdn_slot;
    }
    if (m->q4_ple_conv_ring && m->q4_ple_conv_slen > 0u) {
        size_t ring_elems = (size_t)m->q4_ple_conv_slen * c.qwen4_hc_count * c.hidden_size;
        size_t ring_bytes = ring_elems * sizeof(float);
        float* ring_slot = m->q4_ple_conv_ring + (size_t)gdn_slot * ring_elems;
        if (is_rollback) {
            if (m->q4_ple_shadow_slot != gdn_slot || !m->q4_ple_conv_ring_shadow) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            if (cudaMemcpyAsync(ring_slot, m->q4_ple_conv_ring_shadow, ring_bytes, cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            m->q4_ple_conv_cursor[gdn_slot] = m->q4_ple_conv_cursor_shadow;
            m->q4_ple_next_pos[gdn_slot] = m->q4_ple_next_pos_shadow;
            m->q4_ple_needs_reset[gdn_slot] = m->q4_ple_needs_reset_shadow;
        } else {
            if (!m->q4_ple_conv_ring_shadow) {
                m->q4_ple_conv_ring_shadow = (float*)cg_alloc_zero(ring_bytes);
                if (!m->q4_ple_conv_ring_shadow) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
            }
            if (cudaMemcpyAsync(m->q4_ple_conv_ring_shadow, ring_slot, ring_bytes, cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            m->q4_ple_shadow_slot = gdn_slot;
            m->q4_ple_conv_cursor_shadow = m->q4_ple_conv_cursor[gdn_slot];
            m->q4_ple_next_pos_shadow = m->q4_ple_next_pos[gdn_slot];
            m->q4_ple_needs_reset_shadow = m->q4_ple_needs_reset[gdn_slot];
        }
    }
    if (m->has_qsa) {
        uint32_t slot = m->active_kv_slot;
        if (slot >= m->kv_slot_count) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        for (uint32_t l = 0u; l < c.num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            if (!lb->has_qsa) continue;
            size_t stride = (size_t)lb->qsa_kv_heads * (size_t)lb->qsa_head_dim;
            size_t slot_tok_bytes = (size_t)lb->qsa_cap * stride * sizeof(float);
            size_t slot_blk_bytes = (size_t)lb->qsa_block_cap * stride * sizeof(float);
            uint32_t ratio = (lb->qsa_compress_ratio > 0u) ? lb->qsa_compress_ratio : 1u;
            if (is_rollback) {
                if (lb->qsa_shadow_slot != slot || !lb->qsa_token_keys_shadow || !lb->qsa_block_keys_shadow) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                uint32_t sl = lb->qsa_seq_len_shadow;
                uint32_t copy_tok = (sl < lb->qsa_cap) ? sl : lb->qsa_cap;
                uint32_t copy_blk = (copy_tok > 0u) ? ((copy_tok + ratio - 1u) / ratio) : 0u;
                if (copy_blk > lb->qsa_block_cap) copy_blk = lb->qsa_block_cap;
                if (copy_tok > 0u && cudaMemcpyAsync(
                        lb->qsa_token_keys + (size_t)slot * lb->qsa_cap * stride,
                        lb->qsa_token_keys_shadow,
                        (size_t)copy_tok * stride * sizeof(float),
                        cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                if (copy_blk > 0u && cudaMemcpyAsync(
                        lb->qsa_block_keys + (size_t)slot * lb->qsa_block_cap * stride,
                        lb->qsa_block_keys_shadow,
                        (size_t)copy_blk * stride * sizeof(float),
                        cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                lb->qsa_seq_len[slot] = sl;
            } else {
                if (!lb->qsa_token_keys_shadow) lb->qsa_token_keys_shadow = (float*)cg_alloc_zero(slot_tok_bytes);
                if (!lb->qsa_block_keys_shadow) lb->qsa_block_keys_shadow = (float*)cg_alloc_zero(slot_blk_bytes);
                if (!lb->qsa_token_keys_shadow || !lb->qsa_block_keys_shadow) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                uint32_t sl = lb->qsa_seq_len[slot];
                uint32_t copy_tok = (sl < lb->qsa_cap) ? sl : lb->qsa_cap;
                uint32_t copy_blk = (copy_tok > 0u) ? ((copy_tok + ratio - 1u) / ratio) : 0u;
                if (copy_blk > lb->qsa_block_cap) copy_blk = lb->qsa_block_cap;
                if (copy_tok > 0u && cudaMemcpyAsync(
                        lb->qsa_token_keys_shadow,
                        lb->qsa_token_keys + (size_t)slot * lb->qsa_cap * stride,
                        (size_t)copy_tok * stride * sizeof(float),
                        cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                if (copy_blk > 0u && cudaMemcpyAsync(
                        lb->qsa_block_keys_shadow,
                        lb->qsa_block_keys + (size_t)slot * lb->qsa_block_cap * stride,
                        (size_t)copy_blk * stride * sizeof(float),
                        cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                    return -1;
                }
                lb->qsa_seq_len_shadow = sl;
                lb->qsa_shadow_slot = slot;
            }
        }
    }
    if (!is_rollback) {
        m->shadow_captured = 1;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int cg_qsa_ensure_capacity(CudaGraphModel* m, uint32_t min_len) {
    if (!m || !m->has_qsa) return 1;
    if (min_len > m->cfg.max_seq_len) return 0;
    int reallocated = 0;
    uint32_t kv_slots = (m->kv_slot_count > 0u) ? m->kv_slot_count : 1u;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (!lb->has_qsa || lb->qsa_cap >= min_len) continue;
        uint32_t new_cap = lb->qsa_cap ? lb->qsa_cap : 4096u;
        while (new_cap < min_len && new_cap < m->cfg.max_seq_len) {
            new_cap = (new_cap <= m->cfg.max_seq_len / 2u) ? (new_cap * 2u) : m->cfg.max_seq_len;
        }
        if (new_cap > m->cfg.max_seq_len) new_cap = m->cfg.max_seq_len;
        uint32_t ratio = (lb->qsa_compress_ratio > 0u) ? lb->qsa_compress_ratio : 1u;
        uint32_t new_blk_cap = (new_cap + ratio - 1u) / ratio;
        size_t stride = (size_t)lb->qsa_kv_heads * (size_t)lb->qsa_head_dim;
        size_t new_slot_tok = (size_t)new_cap * stride;
        size_t old_slot_tok = (size_t)lb->qsa_cap * stride;
        size_t new_slot_blk = (size_t)new_blk_cap * stride;
        size_t old_slot_blk = (size_t)lb->qsa_block_cap * stride;
        float* ntok = (float*)cg_alloc_zero((size_t)kv_slots * new_slot_tok * sizeof(float));
        float* nblk = (float*)cg_alloc_zero((size_t)kv_slots * new_slot_blk * sizeof(float));
        if (!ntok || !nblk) {
            cudaFree(ntok); cudaFree(nblk);
            if (reallocated) cg_invalidate_graphs(m);
            return 0;
        }
        if (lb->qsa_cap > 0u && lb->qsa_token_keys && lb->qsa_block_keys) {
            for (uint32_t s = 0u; s < kv_slots; ++s) {
                cudaMemcpy(ntok + (size_t)s * new_slot_tok,
                           lb->qsa_token_keys + (size_t)s * old_slot_tok,
                           old_slot_tok * sizeof(float), cudaMemcpyDeviceToDevice);
                cudaMemcpy(nblk + (size_t)s * new_slot_blk,
                           lb->qsa_block_keys + (size_t)s * old_slot_blk,
                           old_slot_blk * sizeof(float), cudaMemcpyDeviceToDevice);
            }
        }
        cudaFree(lb->qsa_token_keys); cudaFree(lb->qsa_block_keys);
        cudaFree(lb->qsa_token_keys_shadow); cudaFree(lb->qsa_block_keys_shadow);
        lb->qsa_token_keys = ntok;
        lb->qsa_block_keys = nblk;
        lb->qsa_token_keys_shadow = NULL;
        lb->qsa_block_keys_shadow = NULL;
        lb->qsa_seq_len_shadow = 0u;
        m->shadow_captured = 0;
        lb->qsa_cap = new_cap;
        lb->qsa_block_cap = new_blk_cap;
        reallocated = 1;
    }
    if (reallocated) cg_invalidate_graphs(m);
    return 1;
}

static int cg_ensure_kv_capacity(CudaGraphModel* m, uint32_t needed, int include_swa) {
    if (needed > m->cfg.max_seq_len) return 0;
    int reallocated = 0;
    size_t elem_bytes = cg_kv_elem_bytes(m->kv_cache_dtype);
    uint32_t kv_slots = (m->kv_slot_count > 0u) ? m->kv_slot_count : 1u;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || lb->kv_source_layer >= 0) continue;
        if (!include_swa && lb->sliding_window > 0u) continue; /* SWA ring is fixed-size unless linear rerank */
        if (lb->kv_cap >= needed) continue;
        uint32_t new_cap = lb->kv_cap ? lb->kv_cap : 4096u;
        while (new_cap < needed && new_cap < m->cfg.max_seq_len) {
            new_cap = (new_cap <= m->cfg.max_seq_len / 2u) ? (new_cap * 2u) : m->cfg.max_seq_len;
        }
        if (new_cap > m->cfg.max_seq_len) new_cap = m->cfg.max_seq_len;
        size_t kv_dim = (size_t)lb->num_kv_heads * lb->head_dim;
        size_t new_slot_kv = (size_t)new_cap * kv_dim * elem_bytes;
        size_t old_slot_kv = (size_t)lb->kv_cap * kv_dim * elem_bytes;
        int8_t* nk = (int8_t*)cg_alloc_zero((size_t)kv_slots * new_slot_kv);
        int8_t* nv = (int8_t*)cg_alloc_zero((size_t)kv_slots * new_slot_kv);
        __half* nks = NULL;
        __half* nvs = NULL;
        if (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8) {
            size_t new_slot_sc = (size_t)new_cap * lb->num_kv_heads * sizeof(__half);
            nks = (__half*)cg_alloc_zero((size_t)kv_slots * new_slot_sc);
            nvs = (__half*)cg_alloc_zero((size_t)kv_slots * new_slot_sc);
        }
        if (!nk || !nv || (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8 && (!nks || !nvs))) {
            cudaFree(nk); cudaFree(nv); cudaFree(nks); cudaFree(nvs);
            if (reallocated) cg_invalidate_graphs(m);
            return 0;
        }
        if (lb->kv_cap > 0u && lb->k_cache) {
            for (uint32_t s = 0u; s < kv_slots; ++s) {
                cudaMemcpy(nk + (size_t)s * new_slot_kv,
                           lb->k_cache + (size_t)s * old_slot_kv,
                           old_slot_kv, cudaMemcpyDeviceToDevice);
                cudaMemcpy(nv + (size_t)s * new_slot_kv,
                           lb->v_cache + (size_t)s * old_slot_kv,
                           old_slot_kv, cudaMemcpyDeviceToDevice);
                if (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8 && lb->k_scale && lb->v_scale) {
                    size_t old_slot_sc = (size_t)lb->kv_cap * lb->num_kv_heads;
                    size_t new_slot_sc = (size_t)new_cap * lb->num_kv_heads;
                    cudaMemcpy(nks + (size_t)s * new_slot_sc,
                               lb->k_scale + (size_t)s * old_slot_sc,
                               old_slot_sc * sizeof(__half), cudaMemcpyDeviceToDevice);
                    cudaMemcpy(nvs + (size_t)s * new_slot_sc,
                               lb->v_scale + (size_t)s * old_slot_sc,
                               old_slot_sc * sizeof(__half), cudaMemcpyDeviceToDevice);
                }
            }
        }
        cudaFree(lb->k_cache); cudaFree(lb->v_cache);
        cudaFree(lb->k_scale); cudaFree(lb->v_scale);
        lb->k_cache = nk; lb->v_cache = nv;
        lb->k_scale = nks; lb->v_scale = nvs;
        lb->kv_cap = new_cap;
        reallocated = 1;
    }
    if (reallocated) cg_invalidate_graphs(m);
    if (m->has_qsa && !cg_qsa_ensure_capacity(m, needed)) {
        return 0;
    }
    return 1;
}

static inline int cg_is_repack_sentinel(const CudaGraphModel* m, const void* ptr) {
    if (!m || !ptr) return 0;
    if (ptr == (const void*)&m->lm_head_repacked) {
        return (m->lm_head_repacked.magic == CG_REPACK_SENTINEL_MAGIC) ? 1 : 0;
    }
    if (m->layers && m->cfg.num_layers > 0u) {
        uintptr_t p = (uintptr_t)ptr;
        uintptr_t lo = (uintptr_t)m->layers;
        uintptr_t hi = (uintptr_t)(m->layers + m->cfg.num_layers);
        if (p >= lo && p < hi) {
            const CgRepackedTensor* rt = (const CgRepackedTensor*)ptr;
            return (rt->magic == CG_REPACK_SENTINEL_MAGIC) ? 1 : 0;
        }
    }
    return 0;
}

static inline void cg_cuda_free_orig_w(const CudaGraphModel* m, void* ptr) {
    if (!ptr) return;
    if (cg_is_repack_sentinel(m, ptr)) return;
    cudaFree(ptr);
}

static void cg_free_model(CudaGraphModel* m) {
    if (!m) return;
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);
    if (m->copy_stream) (void)cudaStreamSynchronize(m->copy_stream);
    if (m->prefetch_stream) (void)cudaStreamSynchronize(m->prefetch_stream);
    cg_invalidate_graphs(m);
    cg_cublaslt_cache_destroy(&m->cublas_cache);
    free(m->segments);
    m->segments = NULL;
    m->num_segments = 0u;
    if (m->async_done_ev) cudaEventDestroy(m->async_done_ev);
    cudaFree(m->d_async_out);
    if (m->h_async_out) cudaFreeHost(m->h_async_out);
    cg_sample_ws_free(&m->async_sample_ws);
    if (m->h_async_hist_pinned) cudaFreeHost(m->h_async_hist_pinned);
    if (m->h_async_mask_pinned) cudaFreeHost(m->h_async_mask_pinned);
    if (m->h_batch_meta_pinned) cudaFreeHost(m->h_batch_meta_pinned);
    if (m->h_batch_argmax_pinned) cudaFreeHost(m->h_batch_argmax_pinned);
    for (int i = 0; i < 2; ++i) {
        if (m->dense_stage_ready[i]) cudaEventDestroy(m->dense_stage_ready[i]);
        if (m->dense_stage_consumed[i]) cudaEventDestroy(m->dense_stage_consumed[i]);
    }
    if (m->copy_done_event) cudaEventDestroy(m->copy_done_event);
    if (m->router_ready_event) cudaEventDestroy(m->router_ready_event);
    if (m->prefetch_done_event) cudaEventDestroy(m->prefetch_done_event);
    if (m->lookahead_ready_event) cudaEventDestroy(m->lookahead_ready_event);
    if (m->copy_stream) cudaStreamDestroy(m->copy_stream);
    if (m->prefetch_stream) cudaStreamDestroy(m->prefetch_stream);
    if (m->stream) cudaStreamDestroy(m->stream);
    cudaFree(m->d_step_params);
    if (m->h_step_params) cudaFreeHost(m->h_step_params);
    if (m->h_argmax_pinned) cudaFreeHost(m->h_argmax_pinned);
    if (m->embed_f16_is_host_mapped) {
        if (m->embed_f16_host) cudaFreeHost(m->embed_f16_host);
    } else {
        cudaFree(m->embed_f16);
    }
    m->embed_f16 = NULL;
    m->embed_f16_host = NULL;
    m->embed_f16_is_host_mapped = 0u;
    if (m->embed_ggml_w && m->embed_ggml_reuses_lm_head == 0u) {
        cg_cuda_free_orig_w(m, m->embed_ggml_w);
    }
    m->embed_ggml_w = NULL;
    m->embed_ggml_bytes = 0u;
    m->embed_ggml_row_bytes = 0u;
    m->embed_ggml_abi_kind = 0u;
    m->embed_ggml_type = 0u;
    m->embed_ggml_reuses_lm_head = 0u;
    cudaFree(m->final_norm);
    cudaFree(m->rope_inv_freq_global);
    cudaFree(m->rope_inv_freq_local);
    cg_cuda_free_orig_w(m, m->lm_head_w);
    cudaFree(m->lm_head_s);
    cudaFree(m->ple_model_proj_w);
    cudaFree(m->ple_model_proj_s);
    cudaFree(m->ple_proj_norm);
    cudaFree(m->buf_ple_tok);
    cudaFree(m->buf_ple_proj);
    cudaFree(m->buf_ple_ctx);
    cudaFree(m->buf_ple_gate);
    cudaFree(m->buf_ple_act);
    if (m->h_ple_tok_pinned) cudaFreeHost(m->h_ple_tok_pinned);
    cg_ple_batch_free(&m->ple_batch);
    cudaFree(m->d_ple_table);
    cudaFree(m->buf_moe_router_in);
    cudaFree(m->buf_moe_router_logits);
    cudaFree(m->buf_moe_top_idx);
    cudaFree(m->buf_moe_top_w);
    cudaFree(m->buf_moe_h1);
    cudaFree(m->buf_moe_act);
    cudaFree(m->buf_moe_out);
    cudaFree(m->buf_moe_accum);
    for (int i = 0; i < 2; ++i) {
        cudaFree(m->dense_stage_w[i]);
        cudaFree(m->dense_stage_s[i]);
        m->dense_stage_w[i] = NULL;
        m->dense_stage_s[i] = NULL;
    }
    cudaFree(m->buf_moe_slot_map);
    cudaFree(m->buf_moe_need_fill);
    cudaFree(m->buf_moe_lookahead_idx);
    cudaFree(m->buf_moe_lookahead_slot_map);
    cudaFree(m->buf_moe_lookahead_need_fill);
    if (m->h_moe_top_idx) cudaFreeHost(m->h_moe_top_idx);
    if (m->h_moe_slot_map) cudaFreeHost(m->h_moe_slot_map);
    if (m->h_moe_need_fill) cudaFreeHost(m->h_moe_need_fill);
    if (m->h_moe_exec_slot_map) cudaFreeHost(m->h_moe_exec_slot_map);
    cudaFree(m->buf_moe_stage_idx);
    cudaFree(m->moe_stage_gu_w);
    cudaFree(m->moe_stage_gu_s);
    cudaFree(m->moe_stage_dn_w);
    cudaFree(m->moe_stage_dn_s);
    for (int i = 0; i < 4; ++i) {
        if (m->host_stage_events[i]) cudaEventDestroy(m->host_stage_events[i]);
        if (m->host_stage_copy_events[i]) cudaEventDestroy(m->host_stage_copy_events[i]);
    }
    if (m->h_host_stage_gu_w) cudaFreeHost(m->h_host_stage_gu_w);
    if (m->h_host_stage_gu_s) cudaFreeHost(m->h_host_stage_gu_s);
    if (m->h_host_stage_dn_w) cudaFreeHost(m->h_host_stage_dn_w);
    if (m->h_host_stage_dn_s) cudaFreeHost(m->h_host_stage_dn_s);
    cudaFree(m->buf_moe_batch_router);
    cudaFree(m->buf_moe_batch_top_idx);
    cudaFree(m->buf_moe_batch_top_w);
    if (m->h_moe_batch_top_idx) cudaFreeHost(m->h_moe_batch_top_idx);
    if (m->h_moe_batch_top_w) cudaFreeHost(m->h_moe_batch_top_w);
    cudaFree(m->buf_moe_bucket_tok);
    cudaFree(m->buf_moe_bucket_w);
    if (m->h_moe_bucket_tok) cudaFreeHost(m->h_moe_bucket_tok);
    if (m->h_moe_bucket_w) cudaFreeHost(m->h_moe_bucket_w);
    cudaFree(m->buf_moe_batch_in);
    cudaFree(m->buf_moe_batch_x);
    cudaFree(m->buf_moe_batch_gu);
    cudaFree(m->buf_moe_batch_act);
    cudaFree(m->buf_moe_batch_dn);
    cudaFree(m->buf_moe_batch_out);
    for (int i = 0; i < 2; ++i) {
        cudaFree(m->moe_batch_stage_gu_w[i]);
        cudaFree(m->moe_batch_stage_gu_s[i]);
        cudaFree(m->moe_batch_stage_dn_w[i]);
        cudaFree(m->moe_batch_stage_dn_s[i]);
        if (m->moe_batch_dma_done[i]) cudaEventDestroy(m->moe_batch_dma_done[i]);
        if (m->moe_batch_comp_done[i]) cudaEventDestroy(m->moe_batch_comp_done[i]);
    }
    if (m->h_moe_cache_stats) cudaFreeHost(m->h_moe_cache_stats);
    free(m->h_moe_dispatch_counts);
    free(m->h_moe_dispatch_offsets);
    free(m->h_moe_dispatch_cursor);
    free(m->h_moe_dispatch_active_experts);
    cudaFree(m->d_moe_dispatch_packed);
    if (m->h_moe_dispatch_packed) cudaFreeHost(m->h_moe_dispatch_packed);
    cudaFree(m->buf_qsa_q);
    cudaFree(m->buf_qsa_k);
    cudaFree(m->buf_qsa_w);
    cudaFree(m->buf_qsa_blk_scores);
    cudaFree(m->buf_qsa_blk_order);
    cudaFree(m->buf_qsa_cand_pos);
    cudaFree(m->buf_qsa_cand_score);
    cudaFree(m->buf_qsa_bits);
    cudaFree(m->buf_qsa_active_idx);
    cudaFree(m->buf_qsa_active_cnt);
    m->ext_moe_fetch_fn = NULL;
    m->ext_moe_release_fn = NULL;
    m->ext_moe_prefetch_async_fn = NULL;
    m->ext_moe_v2_flags = 0u;
    m->ext_moe_user_ctx = NULL;
    cudaFree(m->d_lookahead_top_idx); m->d_lookahead_top_idx = NULL;
    cudaFree(m->d_lookahead_top_w); m->d_lookahead_top_w = NULL;
    cudaFree(m->d_lookahead_logits); m->d_lookahead_logits = NULL;
    if (m->h_lookahead_top_idx_pinned) { cudaFreeHost(m->h_lookahead_top_idx_pinned); m->h_lookahead_top_idx_pinned = NULL; }
    for (uint32_t s = 0u; s < m->ext_pool_num_slabs && s < 64u; ++s) {
        cudaFree(m->ext_pool_slabs[s]);
        m->ext_pool_slabs[s] = NULL;
    }
    free(m->ext_pool_slots);
    free(m->ext_hash_keys);
    free(m->ext_hash_slots);
    if (m->h_ext_descs) cudaFreeHost(m->h_ext_descs);
    cudaFree(m->d_ext_descs);
    free(m->h_ext_miss_slices);
    free(m->h_ext_miss_ids);
    if (m->h_ext_stage_buf) cudaFreeHost(m->h_ext_stage_buf);
    cudaFree(m->buf_gdn_in);
    cudaFree(m->buf_gdn_qkv);
    cudaFree(m->buf_gdn_z);
    cudaFree(m->buf_gdn_a);
    cudaFree(m->buf_gdn_b);
    cudaFree(m->buf_gdn_out);
    cudaFree(m->q4_final_hc_norm);
    cudaFree(m->q4_final_hc_down);
    cudaFree(m->q4_final_hc_up);
    cudaFree(m->buf_q4_hc_streams);
    cudaFree(m->buf_q4_hc_normed);
    cudaFree(m->buf_q4_hc_low);
    cudaFree(m->buf_q4_hc_inject);
    cudaFree(m->buf_q4_block_out);
    cudaFree(m->buf_q4_shared_out);
    cudaFree(m->buf_q4_shared_gate);
    cudaFree(m->q4_ple_key_w);
    cudaFree(m->q4_ple_key_s);
    cudaFree(m->q4_ple_val_w);
    cudaFree(m->q4_ple_val_s);
    cudaFree(m->q4_ple_norm_key);
    cudaFree(m->q4_ple_norm_query);
    cudaFree(m->q4_ple_norm_conv);
    cudaFree(m->q4_ple_conv_w);
    cudaFree(m->q4_ple_conv_ring);
    cudaFree(m->q4_ple_conv_ring_shadow);
    cudaFree(m->buf_q4_ple_embed);
    cudaFree(m->buf_q4_ple_key);
    cudaFree(m->buf_q4_ple_val);
    if (m->h_q4_ple_pinned) cudaFreeHost(m->h_q4_ple_pinned);
    cudaFree(m->buf_q4_ple_embed_batch);
    cudaFree(m->buf_q4_ple_wht_batch);
    cudaFree(m->buf_q4_ple_key_batch);
    cudaFree(m->buf_q4_ple_val_batch);
    cudaFree(m->buf_x);
    cudaFree(m->buf_norm);
    cudaFree(m->buf_norm_raw);
    cudaFree(m->buf_qkv_all);
    cudaFree(m->buf_q);
    cudaFree(m->buf_q_raw);
    cudaFree(m->buf_attn_gate);
    cudaFree(m->buf_k);
    cudaFree(m->buf_v);
    cudaFree(m->buf_attn);
    cudaFree(m->buf_gate_up);
    cudaFree(m->buf_gate);
    cudaFree(m->buf_up);
    cudaFree(m->buf_act);
    cudaFree(m->buf_logits);
    cudaFree(m->buf_verify_logits);
    cudaFree(m->d_varlen_meta_slab);
    m->d_varlen_meta_slab = NULL;
    m->d_varlen_tok_ids = NULL;
    m->d_varlen_rope_pos = NULL;
    m->d_varlen_seq_ids = NULL;
    m->d_varlen_tok_seq = NULL;
    m->d_varlen_seq_tok_off = NULL;
    m->d_varlen_seq_tok_cnt = NULL;
    m->d_varlen_seq_blk_off = NULL;
    m->d_varlen_seq_num_blks = NULL;
    m->d_varlen_out_tok_idx = NULL;
    cudaFree(m->d_varlen_block_tables);
    cudaFree(m->d_varlen_out_dst_idx);
    cudaFree(m->d_varlen_iota);
    cudaFree(m->d_varlen_ones);
    cudaFree(m->d_varlen_argmax_pv);
    cudaFree(m->d_varlen_argmax_pi);
    cudaFree(m->d_varlen_split_o);
    cudaFree(m->d_varlen_split_m);
    cudaFree(m->d_varlen_split_l);
    cg_sample_batch_ws_free(&m->varlen_sample_ws);
    if (m->h_varlen_meta_pinned) cudaFreeHost(m->h_varlen_meta_pinned);
    if (m->h_varlen_bt_pinned) cudaFreeHost(m->h_varlen_bt_pinned);
    cudaFree(m->d_varlen_q4_ple_meta); m->d_varlen_q4_ple_meta = NULL;
    if (m->h_varlen_q4_ple_meta_pinned) { cudaFreeHost(m->h_varlen_q4_ple_meta_pinned); m->h_varlen_q4_ple_meta_pinned = NULL; }
    cudaFree(m->lm_head_repacked.d_qs);
    cudaFree(m->lm_head_repacked.d_sm);
    cudaFree(m->buf_argmax);
    cudaFree(m->buf_argmax_pv);
    cudaFree(m->buf_argmax_pi);
    cudaFree(m->buf_flash_o);
    cudaFree(m->buf_flash_m);
    cudaFree(m->buf_flash_l);
    cudaFree(m->buf_tok_ids);
    cudaFree(m->buf_rope_pos);
    cudaFree(m->buf_doc_starts);
    cudaFree(m->buf_tree_positions);
    cudaFree(m->buf_tree_masks);
    cudaFree(m->d_batch_tok_ids);
    cudaFree(m->d_batch_positions);
    cudaFree(m->d_batch_kv_slots);
    cudaFree(m->buf_gather_src);
    cudaFree(m->buf_gather_dst);
    cudaFree(m->buf_rerank_out);
    cudaFree(m->dummy_bias);
    cudaFree(m->buf_xq);
    cudaFree(m->buf_xs);
    cudaFree(m->buf_q8_1_ds);
    cudaFree(m->buf_xq_batch);
    cudaFree(m->buf_q8_1_ds_batch);
    cudaFree(m->buf_tc_w_f16);
    cudaFree(m->buf_tc_x_f16);
    cudaFree(m->buf_tc_amax);
    cudaFree(m->buf_tc_scale_w);
    cudaFree(m->buf_tc_scale_x);
    if (m->layers) {
        for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            cudaFree(lb->input_norm);
            cudaFree(lb->post_attn_norm);
            cudaFree(lb->attn_post_norm);
            cudaFree(lb->mlp_post_norm);
            cudaFree(lb->q_norm);
            cudaFree(lb->k_norm);
            cudaFree(lb->attn_sinks);
            cg_cuda_free_orig_w(m, lb->qkv_w); cudaFree(lb->qkv_s); cudaFree(lb->qkv_b);
            cg_cuda_free_orig_w(m, lb->q_w); cudaFree(lb->q_s); cudaFree(lb->q_b);
            cg_cuda_free_orig_w(m, lb->k_w); cudaFree(lb->k_s); cudaFree(lb->k_b);
            cg_cuda_free_orig_w(m, lb->v_w); cudaFree(lb->v_s); cudaFree(lb->v_b);
            cg_cuda_free_orig_w(m, lb->o_w); cudaFree(lb->o_s); cudaFree(lb->o_b);
            cg_cuda_free_orig_w(m, lb->gate_up_w); cudaFree(lb->gate_up_s);
            if (lb->dense_on_host == 1u) {
                for (int dp = 0; dp < 6; ++dp) {
                    if (lb->dense_host_ptrs[dp]) cudaFreeHost(lb->dense_host_ptrs[dp]);
                }
                uint64_t dp_b = (uint64_t)lb->dense_host_pinned_bytes;
                g_moe_pinned_allocated_bytes = (g_moe_pinned_allocated_bytes >= dp_b)
                    ? (g_moe_pinned_allocated_bytes - dp_b) : 0ull;
                m->moe_pinned_allocated_bytes = (m->moe_pinned_allocated_bytes >= dp_b)
                    ? (m->moe_pinned_allocated_bytes - dp_b) : 0ull;
            } else if (lb->dense_on_host == 2u) {
                for (int dp = 0; dp < 6; ++dp) {
                    free(lb->dense_host_ptrs[dp]);
                }
            } else {
                cg_cuda_free_orig_w(m, lb->gate_w); cudaFree(lb->gate_s);
                cg_cuda_free_orig_w(m, lb->up_w); cudaFree(lb->up_s);
                cg_cuda_free_orig_w(m, lb->down_w); cudaFree(lb->down_s);
            }
            cg_cuda_free_orig_w(m, lb->ple_gate_w); cudaFree(lb->ple_gate_s);
            cg_cuda_free_orig_w(m, lb->ple_proj_w); cudaFree(lb->ple_proj_s);
            cudaFree(lb->ple_post_norm);
            cudaFree(lb->moe_router_proj_f16);
            cudaFree(lb->moe_router_bias);
            cudaFree(lb->moe_router_linear_bias);
            cudaFree(lb->moe_gate_bias);
            cudaFree(lb->moe_up_bias);
            cudaFree(lb->moe_down_bias);
            cudaFree(lb->moe_router_scale);
            cudaFree(lb->moe_per_expert_scale);
            cudaFree(lb->moe_pre_norm_2);
            cudaFree(lb->moe_post_norm_1);
            cudaFree(lb->moe_post_norm_2);
            if (lb->moe_on_host) {
                if (!lb->moe_external_tiered) {
                    if (lb->moe_host_is_pinned) {
                        if (lb->moe_host_gu_w) cudaFreeHost(lb->moe_host_gu_w);
                        if (lb->moe_host_gu_s) cudaFreeHost(lb->moe_host_gu_s);
                        if (lb->moe_host_dn_w) cudaFreeHost(lb->moe_host_dn_w);
                        if (lb->moe_host_dn_s) cudaFreeHost(lb->moe_host_dn_s);
                        uint64_t pinned_b = (uint64_t)lb->moe_host_pinned_bytes;
                        g_moe_pinned_allocated_bytes = (g_moe_pinned_allocated_bytes >= pinned_b)
                            ? (g_moe_pinned_allocated_bytes - pinned_b) : 0ull;
                        m->moe_pinned_allocated_bytes = (m->moe_pinned_allocated_bytes >= pinned_b)
                            ? (m->moe_pinned_allocated_bytes - pinned_b) : 0ull;
                    } else {
                        free(lb->moe_host_gu_w);
                        free(lb->moe_host_gu_s);
                        free(lb->moe_host_dn_w);
                        free(lb->moe_host_dn_s);
                    }
                }
            } else {
                cudaFree(lb->moe_gate_up_w);
                cudaFree(lb->moe_gate_up_s);
                cudaFree(lb->moe_down_w);
                cudaFree(lb->moe_down_s);
            }
            cudaFree(lb->moe_cache_gu_w);
            cudaFree(lb->moe_cache_gu_s);
            cudaFree(lb->moe_cache_dn_w);
            cudaFree(lb->moe_cache_dn_s);
            cudaFree(lb->moe_cache_tags);
            cudaFree(lb->moe_cache_rr);
            cudaFree(lb->k_cache); cudaFree(lb->v_cache);
            cudaFree(lb->k_scale); cudaFree(lb->v_scale);
            cudaFree(lb->paged_k_cache); cudaFree(lb->paged_v_cache);
            cudaFree(lb->paged_k_scale); cudaFree(lb->paged_v_scale);
            for (uint32_t rs = 0u; rs < CG_REPACK_MAX_SLOTS; ++rs) {
                cudaFree(lb->repacked_slots[rs].d_qs);
                cudaFree(lb->repacked_slots[rs].d_sm);
            }
            cg_cuda_free_orig_w(m, lb->gdn_in_w); cudaFree(lb->gdn_in_s);
            cg_cuda_free_orig_w(m, lb->gdn_qkv_w); cudaFree(lb->gdn_qkv_s);
            cg_cuda_free_orig_w(m, lb->gdn_z_w); cudaFree(lb->gdn_z_s);
            cg_cuda_free_orig_w(m, lb->gdn_a_w); cudaFree(lb->gdn_a_s);
            cg_cuda_free_orig_w(m, lb->gdn_b_w); cudaFree(lb->gdn_b_s);
            cg_cuda_free_orig_w(m, lb->gdn_out_w); cudaFree(lb->gdn_out_s);
            cudaFree(lb->gdn_conv1d_w); cudaFree(lb->gdn_a_log);
            cudaFree(lb->gdn_dt_bias); cudaFree(lb->gdn_norm_w);
            cudaFree(lb->gdn_conv_state); cudaFree(lb->gdn_ssm_state);
            cudaFree(lb->gdn_conv_shadow); cudaFree(lb->gdn_ssm_shadow);
            cudaFree(lb->q4_attn_hc_norm); cudaFree(lb->q4_attn_hc_down);
            cudaFree(lb->q4_attn_hc_up); cudaFree(lb->q4_attn_hc_inject);
            cudaFree(lb->q4_mlp_hc_norm); cudaFree(lb->q4_mlp_hc_down);
            cudaFree(lb->q4_mlp_hc_up); cudaFree(lb->q4_mlp_hc_inject);
            cudaFree(lb->q4_shared_expert_gate);
            cudaFree(lb->qsa_q_w); cudaFree(lb->qsa_q_s);
            cudaFree(lb->qsa_k_w); cudaFree(lb->qsa_k_s);
            cudaFree(lb->qsa_weights_w); cudaFree(lb->qsa_weights_s);
            cudaFree(lb->qsa_q_norm);
            cudaFree(lb->qsa_k_norm_w); cudaFree(lb->qsa_k_norm_b);
            cudaFree(lb->qsa_token_keys); cudaFree(lb->qsa_block_keys);
            cudaFree(lb->qsa_token_keys_shadow); cudaFree(lb->qsa_block_keys_shadow);
        }
        free(m->layers);
    }
    free(m);
}

static inline int cg_can_dp4a(const CudaGraphModel* m, uint32_t out_dim, uint32_t in_dim, uint32_t is_w4) {
    return (m->cfg.group_size == 64u && m->buf_xq && in_dim <= m->buf_xq_cap && out_dim >= 512u &&
            ((is_w4 && (in_dim & 255u) == 0u) || (!is_w4 && (in_dim & 127u) == 0u)));
}

template <typename T>
struct CgNoDeduce {
    typedef T type;
};

template <typename... ExpTypes>
static inline void cg_launch_pdl_ex(
    const CudaGraphModel* m,
    dim3 grid_dim,
    dim3 block_dim,
    void (*kernel_fn)(ExpTypes...),
    typename CgNoDeduce<ExpTypes>::type... args
) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    if (m && m->sm_arch >= 90) {
        cudaLaunchAttribute attr[1] = {};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid_dim;
        cfg.blockDim = block_dim;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = m->stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1u;
        if (cudaLaunchKernelEx(&cfg, kernel_fn, args...) == cudaSuccess) {
            return;
        }
        (void)cudaGetLastError();
    }
#endif
    kernel_fn<<<grid_dim, block_dim, 0, m->stream>>>(args...);
}

static inline void cg_launch_gemv_prequant(
    CudaGraphModel* m,
    const uint8_t* w,
    const __half* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t is_w4,
    uint32_t add_residual
) {
    uint32_t gpr = (in_dim + m->cfg.group_size - 1u) / m->cfg.group_size;
    if (out_dim >= 65536u) {
        uint32_t blocks = (out_dim + 15u) / 16u;
        if (is_w4) {
            cg_launch_pdl_ex(m, dim3(blocks), dim3(256u), ck_gemv_w4_dp4a_2r,
                             m->buf_xq, m->buf_xs, w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gpr, b ? 1u : 0u, add_residual);
        } else {
            cg_launch_pdl_ex(m, dim3(blocks), dim3(256u), ck_gemv_w8_dp4a_2r,
                             m->buf_xq, m->buf_xs, (const int8_t*)w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gpr, b ? 1u : 0u, add_residual);
        }
    } else {
        uint32_t blocks = (out_dim + 7u) / 8u;
        if (is_w4) {
            cg_launch_pdl_ex(m, dim3(blocks), dim3(256u), ck_gemv_w4_dp4a,
                             m->buf_xq, m->buf_xs, w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gpr, b ? 1u : 0u, add_residual);
        } else {
            cg_launch_pdl_ex(m, dim3(blocks), dim3(256u), ck_gemv_w8_dp4a,
                             m->buf_xq, m->buf_xs, (const int8_t*)w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gpr, b ? 1u : 0u, add_residual);
        }
    }
}

static inline void cg_launch_gemv(
    CudaGraphModel* m,
    const float* x,
    const uint8_t* w,
    const __half* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t is_w4,
    uint32_t add_residual
) {
    uint32_t gs = m->cfg.group_size;
    uint32_t gpr = (in_dim + gs - 1u) / gs;
    if (cg_can_dp4a(m, out_dim, in_dim, is_w4)) {
        cg_launch_pdl_ex(m, dim3(in_dim >> 6, 1u), dim3(32u), ck_quantize_q8_64, x, m->buf_xq, m->buf_xs, in_dim);
        cg_launch_gemv_prequant(m, w, s, b, y, out_dim, in_dim, is_w4, add_residual);
        return;
    }
    uint32_t blocks = (out_dim + 15u) / 16u;
    if (is_w4) {
        cg_launch_pdl_ex(m, dim3(blocks), dim3(128u), ck_gemv_w4_4w,
                         x, w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gs, gpr, b ? 1u : 0u, add_residual);
    } else {
        cg_launch_pdl_ex(m, dim3(blocks), dim3(128u), ck_gemv_w8_4w,
                         x, (const int8_t*)w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gs, gpr, b ? 1u : 0u, add_residual);
    }
}

static inline void cg_launch_gemm_batch(
    CudaGraphModel* m,
    const float* x,
    const uint8_t* w,
    const __half* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t is_w4,
    uint32_t add_residual,
    uint32_t batch_size
) {
    if (batch_size <= 1u) {
        cg_launch_gemv(m, x, w, s, b, y, out_dim, in_dim, is_w4, add_residual);
        return;
    }
    uint32_t gs = m->cfg.group_size;
    /* Preserve M=1..=8 row-level batch invariance for speculative verification;
     * engage FP16 cuBLASLt and Q8 dp4a prefill acceleration strictly for M > 8. */
    if (batch_size > 8u && cuda_vendor_gemm_prefill_cached(
            m->stream, &m->cublas_cache, m->buf_tc_w_f16, m->buf_tc_w_cap, m->buf_tc_x_f16, m->buf_tc_x_cap,
            x, w, s, b, y, out_dim, in_dim, gs, is_w4, add_residual, batch_size)) {
        return;
    }
    uint32_t gpr = (in_dim + gs - 1u) / gs;
    if (is_w4) {
        dim3 grid((out_dim + 3u) / 4u, (batch_size + 7u) / 8u);
        ck_gemm_w4_batch<<<grid, 128, 0, m->stream>>>(
            x, w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gs, gpr, b ? 1u : 0u, add_residual, batch_size);
    } else if (batch_size > 8u && gs == 64u && (in_dim & 127u) == 0u && m->buf_xq && in_dim <= m->buf_xq_cap && batch_size <= CUDA_GRAPH_PREFILL_CHUNK) {
        ck_quantize_q8_64<<<dim3(in_dim >> 6, batch_size), 32, 0, m->stream>>>(x, m->buf_xq, m->buf_xs, in_dim);
        dim3 grid((out_dim + 7u) / 8u, (batch_size + 7u) / 8u);
        ck_gemm_w8_dp4a_batch<<<grid, 128, 0, m->stream>>>(
            m->buf_xq, m->buf_xs, (const int8_t*)w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gpr, b ? 1u : 0u, add_residual, batch_size);
    } else {
        dim3 grid((out_dim + 7u) / 8u, (batch_size + 7u) / 8u);
        ck_gemm_w8_batch<<<grid, 128, 0, m->stream>>>(
            x, (const int8_t*)w, s, b ? b : m->dummy_bias, y, out_dim, in_dim, gs, gpr, b ? 1u : 0u, add_residual, batch_size);
    }
}

static inline void cg_launch_argmax(CudaGraphModel* m, uint32_t vocab_size) {
    if (m->buf_argmax_pv && m->buf_argmax_pi && vocab_size >= 16384u) {
        ck_argmax_stage1<<<64, 256, 0, m->stream>>>(m->buf_logits, m->buf_argmax_pv, m->buf_argmax_pi, vocab_size);
        ck_argmax_stage2<<<1, 32, 0, m->stream>>>(m->buf_argmax_pv, m->buf_argmax_pi, m->buf_argmax, 64u);
    } else {
        ck_argmax_f32<<<1, 256, 0, m->stream>>>(m->buf_logits, m->buf_argmax, vocab_size);
    }
}

static void cg_launch_wht_inplace(CudaGraphModel* m, float* buf, uint32_t n, uint32_t blk) {
    if (blk <= 1u) return;
    uint32_t n_blks = n / blk;
    uint32_t tg = (blk == 128u) ? 32u : ((blk >= 64u) ? 64u : 32u);
    ck_wht_inplace<<<n_blks, tg, 0, m->stream>>>(buf, n, blk);
}

#include "cuda_weight_repack.cuh"
#include "cuda_graph_dispatch.cuh"

static inline int cg_launch_embed_single(
    CudaGraphModel* m,
    float* dst,
    uint32_t token_id,
    const uint32_t* step_params,
    uint32_t hc_count,
    float emb_scale
) {
    uint32_t h = m->cfg.hidden_size;
    if (m->embed_ggml_w != NULL) {
        const CgRepackedTensor* rt = cg_repack_lookup(m, m->embed_ggml_w);
        if (rt != NULL && rt->out_dim == m->cfg.vocab_size && rt->in_dim == h) {
            ck_embed_repacked_single<<<(h + 255u) / 256u, 32, 0, m->stream>>>(
                rt->active, rt->d_qs, rt->d_sm, rt->sm_stride,
                token_id, step_params, dst, m->cfg.vocab_size, h, hc_count, emb_scale);
            return 0;
        }
        if (cg_is_repack_sentinel(m, m->embed_ggml_w)) {
            fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel (embed_single)\n");
            return -1;
        }
        ck_embed_ggml_single<<<(h + 255u) / 256u, 32, 0, m->stream>>>(
            m->embed_ggml_w, token_id, step_params, dst,
            m->embed_ggml_abi_kind, m->cfg.vocab_size, h,
            m->embed_ggml_row_bytes, hc_count, emb_scale);
        return 0;
    }
    if (m->embed_f16 == NULL) return -1;
    if (hc_count > 1u) {
        ck_qwen4_embed_broadcast<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
            m->embed_f16, dst, token_id, step_params, h, hc_count, emb_scale);
    } else {
        ck_embed_f16_single<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
            m->embed_f16, dst, token_id, step_params, h, emb_scale);
    }
    return 0;
}

static inline int cg_launch_embed_batch(
    CudaGraphModel* m,
    const uint32_t* d_tok_ids,
    float* dst,
    uint32_t batch_size,
    uint32_t hc_count,
    float emb_scale
) {
    uint32_t h = m->cfg.hidden_size;
    if (m->embed_ggml_w != NULL) {
        const CgRepackedTensor* rt = cg_repack_lookup(m, m->embed_ggml_w);
        if (rt != NULL && rt->out_dim == m->cfg.vocab_size && rt->in_dim == h) {
            ck_embed_repacked_batch<<<dim3((h + 255u) / 256u, batch_size), 32, 0, m->stream>>>(
                rt->active, rt->d_qs, rt->d_sm, rt->sm_stride,
                d_tok_ids, dst, m->cfg.vocab_size, h, hc_count, emb_scale, batch_size);
            return 0;
        }
        if (cg_is_repack_sentinel(m, m->embed_ggml_w)) {
            fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel (embed_batch)\n");
            return -1;
        }
        ck_embed_ggml_batch<<<dim3((h + 255u) / 256u, batch_size), 32, 0, m->stream>>>(
            m->embed_ggml_w, d_tok_ids, dst,
            m->embed_ggml_abi_kind, m->cfg.vocab_size, h,
            m->embed_ggml_row_bytes, hc_count, emb_scale, batch_size);
        return 0;
    }
    if (m->embed_f16 == NULL) return -1;
    if (hc_count > 1u) {
        ck_qwen4_embed_broadcast_batch<<<dim3((h + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
            m->embed_f16, d_tok_ids, dst, h, hc_count, batch_size, emb_scale);
    } else {
        ck_embed_f16_batch<<<dim3((h + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
            m->embed_f16, d_tok_ids, dst, h, batch_size, emb_scale);
    }
    return 0;
}

/* ==================== QSA Runtime Dispatch & Upload Helpers ==================== */

static inline void cg_qsa_adjust_attn_norm_needs(
    const CudaLayerState* lb,
    int* io_need_raw,
    int* io_need_wht
) {
    if (!lb || !lb->has_qsa) return;
    int qw = cg_spec_uses_wht(lb->qsa_q_spec);
    int kw = cg_spec_uses_wht(lb->qsa_k_spec);
    *io_need_wht |= (qw || kw);
    *io_need_raw |= (!qw || !kw);
    if (lb->qsa_has_weights_proj) {
        int ww = cg_spec_uses_wht(lb->qsa_weights_spec);
        *io_need_wht |= ww;
        *io_need_raw |= !ww;
    }
}

static inline void cg_layer_attn_norm_needs(
    const CudaLayerState* lb,
    int is_kv_shared,
    int* io_need_raw,
    int* io_need_wht
) {
    cg_attn_norm_needs(lb, is_kv_shared, io_need_raw, io_need_wht);
    cg_qsa_adjust_attn_norm_needs(lb, io_need_raw, io_need_wht);
}

static inline CgWeightSpec cg_qsa_decode_slot_spec(uint32_t packed, uint32_t fallback_mode) {
    CgWeightSpec sp = { fallback_mode, 0u };
    if (PRISM_METAL_SLOT_IS_SET(packed) || packed != 0u) {
        uint32_t mode = PRISM_METAL_SLOT_MODE(packed);
        uint32_t gid = PRISM_METAL_SLOT_GGML_TYPE(packed);
        CgWeightSpec tmp;
        if (cg_make_weight_spec(mode, gid, &tmp)) return tmp;
    }
    return sp;
}

static int cg_qsa_ensure_batch_scratch(
    CudaGraphModel* m,
    uint32_t proj_batch,
    uint32_t sub_batch,
    uint32_t num_blocks,
    uint32_t cand_need,
    uint32_t bit_words_need,
    uint32_t budget_need
) {
    if (proj_batch > m->qsa_batch_cap) {
        uint32_t cap = (proj_batch <= 64u) ? 64u : ((proj_batch <= 512u) ? 512u : proj_batch);
        size_t qb = (size_t)cap * (size_t)m->qsa_max_q_dim * sizeof(float);
        size_t kb = (size_t)cap * (size_t)m->qsa_max_kv_dim * sizeof(float);
        size_t wb = (size_t)cap * (size_t)m->qsa_max_n_heads * sizeof(float);
        float* nq = (float*)cg_alloc_zero(qb ? qb : 16u);
        float* nk = (float*)cg_alloc_zero(kb ? kb : 16u);
        float* nw = (float*)cg_alloc_zero(wb ? wb : 16u);
        if (!nq || !nk || !nw) {
            cudaFree(nq); cudaFree(nk); cudaFree(nw);
            return 0;
        }
        cudaFree(m->buf_qsa_q); cudaFree(m->buf_qsa_k); cudaFree(m->buf_qsa_w);
        m->buf_qsa_q = nq;
        m->buf_qsa_k = nk;
        m->buf_qsa_w = nw;
        m->qsa_batch_cap = cap;
    }
    uint32_t sub_cap = (sub_batch > m->qsa_sel_sub_cap)
        ? ((sub_batch <= 32u) ? 32u : sub_batch) : m->qsa_sel_sub_cap;
    uint32_t blk_cap = cg_qsa_next_pow2(num_blocks > 0u ? num_blocks : 1u);
    if (blk_cap < 64u) blk_cap = 64u;
    if (blk_cap < m->qsa_sel_blk_cap) blk_cap = m->qsa_sel_blk_cap;
    uint32_t cand_cap = cg_qsa_next_pow2(cand_need > 0u ? cand_need : 1u);
    if (cand_cap < 64u) cand_cap = 64u;
    if (cand_cap < m->qsa_sel_cand_cap) cand_cap = m->qsa_sel_cand_cap;
    uint32_t words_cap = (bit_words_need > m->qsa_sel_words_cap)
        ? ((bit_words_need < 64u) ? 64u : bit_words_need) : m->qsa_sel_words_cap;
    if (words_cap == 0u) words_cap = 64u;
    uint32_t active_cap = (budget_need > m->qsa_sel_active_cap) ? budget_need : m->qsa_sel_active_cap;
    if (active_cap == 0u) active_cap = 16u;

    if (sub_cap > m->qsa_sel_sub_cap || blk_cap > m->qsa_sel_blk_cap ||
        cand_cap > m->qsa_sel_cand_cap || words_cap > m->qsa_sel_words_cap ||
        active_cap > m->qsa_sel_active_cap) {
        float* nbs = (float*)cg_alloc_zero((size_t)sub_cap * blk_cap * sizeof(float));
        uint32_t* nbo = (uint32_t*)cg_alloc_zero((size_t)sub_cap * blk_cap * sizeof(uint32_t));
        uint32_t* ncp = (uint32_t*)cg_alloc_zero((size_t)sub_cap * cand_cap * sizeof(uint32_t));
        float* ncs = (float*)cg_alloc_zero((size_t)sub_cap * cand_cap * sizeof(float));
        uint32_t* nbt = (uint32_t*)cg_alloc_zero((size_t)sub_cap * words_cap * sizeof(uint32_t));
        uint32_t* nai = (uint32_t*)cg_alloc_zero((size_t)sub_cap * active_cap * sizeof(uint32_t));
        uint32_t* nac = (uint32_t*)cg_alloc_zero((size_t)sub_cap * sizeof(uint32_t));
        if (!nbs || !nbo || !ncp || !ncs || !nbt || !nai || !nac) {
            cudaFree(nbs); cudaFree(nbo); cudaFree(ncp); cudaFree(ncs);
            cudaFree(nbt); cudaFree(nai); cudaFree(nac);
            return 0;
        }
        cudaFree(m->buf_qsa_blk_scores); cudaFree(m->buf_qsa_blk_order);
        cudaFree(m->buf_qsa_cand_pos); cudaFree(m->buf_qsa_cand_score);
        cudaFree(m->buf_qsa_bits); cudaFree(m->buf_qsa_active_idx); cudaFree(m->buf_qsa_active_cnt);
        m->buf_qsa_blk_scores = nbs;
        m->buf_qsa_blk_order = nbo;
        m->buf_qsa_cand_pos = ncp;
        m->buf_qsa_cand_score = ncs;
        m->buf_qsa_bits = nbt;
        m->buf_qsa_active_idx = nai;
        m->buf_qsa_active_cnt = nac;
        m->qsa_sel_sub_cap = sub_cap;
        m->qsa_sel_blk_cap = blk_cap;
        m->qsa_sel_cand_cap = cand_cap;
        m->qsa_sel_words_cap = words_cap;
        m->qsa_sel_active_cap = active_cap;
    }
    return 1;
}

static int cg_qsa_encode_attention(
    CudaGraphModel* m,
    CudaLayerState* lb,
    CudaLayerState* kv_lb,
    const float* in_raw,
    const float* in_wht,
    const float* q_buf_used,
    uint32_t q_stride,
    uint32_t start_pos,
    uint32_t batch_size,
    const uint32_t* step_params,
    uint32_t fixed_splits
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t end_pos = start_pos + batch_size;
    uint32_t ratio = (lb->qsa_compress_ratio > 0u) ? lb->qsa_compress_ratio : 1u;
    uint32_t max_blocks = (end_pos + ratio - 1u) / ratio;
    uint32_t budget = lb->qsa_budget;
    uint32_t need_sub = (batch_size < 32u) ? batch_size : 32u;
    uint32_t bit_words = (end_pos + 31u) / 32u;
    if (!cg_qsa_ensure_batch_scratch(
            m, batch_size, need_sub, max_blocks, budget + ratio, bit_words, budget > 0u ? budget : 16u)) {
        return -1;
    }

    uint32_t slot = m->active_kv_slot;
    uint32_t slot_tok_base = slot * lb->qsa_cap;
    uint32_t slot_blk_base = slot * lb->qsa_block_cap;
    uint32_t qsa_k_dim = lb->qsa_kv_heads * lb->qsa_head_dim;
    uint32_t qsa_q_dim = lb->qsa_n_heads * lb->qsa_head_dim;

    const float* k_in = cg_spec_uses_wht(lb->qsa_k_spec) ? in_wht : in_raw;
    cg_launch_gemm_batch_spec(
        m, lb->qsa_k_spec, k_in, lb->qsa_k_w, lb->qsa_k_s, NULL,
        m->buf_qsa_k, qsa_k_dim, h, 0u, batch_size);

    ck_qsa_k_append<<<dim3(lb->qsa_kv_heads, batch_size), 32, 0, m->stream>>>(
        m->buf_qsa_k,
        lb->qsa_k_norm_w ? lb->qsa_k_norm_w : m->dummy_bias,
        lb->qsa_k_norm_b ? lb->qsa_k_norm_b : m->dummy_bias,
        lb->qsa_token_keys,
        lb->qsa_kv_heads, lb->qsa_head_dim, start_pos, batch_size, slot_tok_base,
        lb->qsa_k_norm_w_len, lb->qsa_k_norm_b_len, lb->qsa_eps,
        (lb->qsa_k_norm_w != NULL) ? 1u : 0u,
        (lb->qsa_k_norm_w != NULL && lb->qsa_k_norm_b != NULL) ? 1u : 0u);

    uint32_t first_blk = start_pos / ratio;
    uint32_t last_blk = (end_pos - 1u) / ratio;
    uint32_t touched_blks = last_blk - first_blk + 1u;
    uint32_t mean_tg = (lb->qsa_head_dim < 64u) ? lb->qsa_head_dim : 64u;
    ck_qsa_block_mean_update<<<dim3(touched_blks, lb->qsa_kv_heads), mean_tg ? mean_tg : 1u, 0, m->stream>>>(
        lb->qsa_token_keys, lb->qsa_block_keys,
        lb->qsa_kv_heads, lb->qsa_head_dim, ratio, first_blk, end_pos,
        slot_tok_base, slot_blk_base);

    lb->qsa_seq_len[slot] = end_pos;

    uint32_t l_kv_heads = kv_lb->num_kv_heads;
    uint32_t l_head_dim = lb->head_dim;
    float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));

    if (budget == 0u || end_pos <= budget) {
        if (batch_size == 1u) {
            uint32_t seq_len = end_pos;
            uint32_t eff_len = (lb->sliding_window > 0u && seq_len > lb->sliding_window) ? lb->sliding_window : seq_len;
            uint32_t splits = fixed_splits ? fixed_splits
                : ((eff_len >= 16384u) ? 64u : ((eff_len >= 4096u) ? 32u : ((eff_len >= 1024u) ? 16u : ((eff_len >= 256u) ? 8u : 1u))));
            uint32_t heads_per_kv = (l_kv_heads > 0u) ? (c.num_q_heads / l_kv_heads) : 1u;
            if (heads_per_kv > 1u && heads_per_kv <= 16u && (c.num_q_heads % l_kv_heads) == 0u) {
                ck_flash_decode_split_gqa<<<dim3(l_kv_heads, splits), dim3(32u, heads_per_kv), 0, m->stream>>>(
                    q_buf_used, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                    m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, step_params,
                    c.num_q_heads, l_kv_heads, l_head_dim, seq_len, lb->sliding_window,
                    attn_scale, c.attn_logit_softcap, q_stride, kv_lb->kv_cap, splits,
                    m->kv_cache_dtype, m->active_kv_slot);
            } else {
                ck_flash_decode_split<<<dim3(c.num_q_heads, splits), 32, 0, m->stream>>>(
                    q_buf_used, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                    m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, step_params,
                    c.num_q_heads, l_kv_heads, l_head_dim, seq_len, lb->sliding_window,
                    attn_scale, c.attn_logit_softcap, q_stride, kv_lb->kv_cap, splits,
                    m->kv_cache_dtype, m->active_kv_slot);
            }
            if (lb->attn_sinks) {
                ck_flash_decode_reduce_sinks<<<c.num_q_heads, 32, 0, m->stream>>>(
                    m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, lb->attn_sinks, m->buf_attn,
                    c.num_q_heads, l_head_dim, splits);
            } else {
                ck_flash_decode_reduce<<<c.num_q_heads, 32, 0, m->stream>>>(
                    m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, m->buf_attn,
                    c.num_q_heads, l_head_dim, splits);
            }
        } else {
            if (lb->attn_sinks) {
                ck_gqa_prefill_attn_sinks<<<dim3(c.num_q_heads, batch_size), 128, 0, m->stream>>>(
                    q_buf_used, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                    NULL, NULL, NULL, lb->attn_sinks, m->buf_attn,
                    c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size, 0u,
                    lb->sliding_window, q_stride, 0u, start_pos, attn_scale, c.attn_logit_softcap,
                    kv_lb->kv_cap, m->kv_cache_dtype, m->active_kv_slot);
            } else {
                ck_gqa_prefill_attn<<<dim3(c.num_q_heads, batch_size), 128, 0, m->stream>>>(
                    q_buf_used, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                    NULL, NULL, NULL, m->buf_attn,
                    c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size, 0u,
                    lb->sliding_window, q_stride, 0u, start_pos, attn_scale, c.attn_logit_softcap,
                    kv_lb->kv_cap, m->kv_cache_dtype, m->active_kv_slot);
            }
        }
        return 0;
    }

    const float* q_in = cg_spec_uses_wht(lb->qsa_q_spec) ? in_wht : in_raw;
    cg_launch_gemm_batch_spec(
        m, lb->qsa_q_spec, q_in, lb->qsa_q_w, lb->qsa_q_s, NULL,
        m->buf_qsa_q, qsa_q_dim, h, 0u, batch_size);
    if (lb->qsa_has_weights_proj && lb->qsa_weights_w) {
        const float* w_in = cg_spec_uses_wht(lb->qsa_weights_spec) ? in_wht : in_raw;
        cg_launch_gemm_batch_spec(
            m, lb->qsa_weights_spec, w_in, lb->qsa_weights_w, lb->qsa_weights_s, NULL,
            m->buf_qsa_w, lb->qsa_n_heads, h, 0u, batch_size);
    }

    uint32_t has_sinks = (lb->attn_sinks != NULL) ? 1u : 0u;
    uint32_t kv_slot_base = slot * kv_lb->kv_cap;
    for (uint32_t sub = 0u; sub < batch_size; sub += 32u) {
        uint32_t sub_cnt = batch_size - sub;
        if (sub_cnt > 32u) sub_cnt = 32u;
        ck_qsa_select_tokens<<<sub_cnt, 256, 0, m->stream>>>(
            m->buf_qsa_q, m->buf_qsa_w,
            lb->qsa_q_norm ? lb->qsa_q_norm : m->dummy_bias,
            lb->qsa_token_keys, lb->qsa_block_keys,
            m->buf_qsa_active_idx, m->buf_qsa_active_cnt,
            m->buf_qsa_blk_scores, m->buf_qsa_blk_order,
            m->buf_qsa_cand_pos, m->buf_qsa_cand_score, m->buf_qsa_bits,
            lb->qsa_n_heads, lb->qsa_kv_heads, lb->qsa_head_dim, budget, ratio,
            start_pos, sub, sub_cnt, end_pos, lb->sliding_window,
            lb->qsa_eps, lb->qsa_q_norm_len, lb->qsa_has_weights_proj,
            slot_tok_base, slot_blk_base,
            m->qsa_sel_blk_cap, m->qsa_sel_cand_cap, m->qsa_sel_words_cap, m->qsa_sel_active_cap);

        ck_qsa_sparse_attn<<<dim3(c.num_q_heads, sub_cnt), 128, 0, m->stream>>>(
            q_buf_used, kv_lb->k_cache, kv_lb->v_cache, m->buf_attn,
            m->buf_qsa_active_idx, m->buf_qsa_active_cnt,
            kv_lb->k_scale, kv_lb->v_scale,
            lb->attn_sinks ? lb->attn_sinks : m->dummy_bias,
            c.num_q_heads, l_kv_heads, l_head_dim,
            start_pos, sub, end_pos, lb->sliding_window,
            attn_scale, c.attn_logit_softcap, q_stride, kv_lb->kv_cap,
            m->kv_cache_dtype, kv_slot_base, has_sinks, m->qsa_sel_active_cap);
    }
    return 0;
}

static int cg_ensure_q4_batch_buffers(CudaGraphModel* m, uint32_t batch_size) {
    if (!m) return 0;
    if (batch_size <= 1u) return 1;
    uint32_t hc = m->cfg.qwen4_hc_count;
    uint32_t h = m->cfg.hidden_size;
    uint32_t lr = m->cfg.qwen4_hc_lowrank;
    if (hc == 0u || h == 0u || lr == 0u) return 0;
    if (m->q4_batch_cap >= batch_size && m->buf_q4_hc_streams && m->buf_q4_hc_normed &&
        m->buf_q4_hc_low && m->buf_q4_hc_inject && m->buf_q4_block_out &&
        m->buf_q4_shared_out && m->buf_q4_shared_gate) {
        return 1;
    }
    uint32_t new_cap = (batch_size <= 64u) ? 64u : ((batch_size <= 512u) ? 512u : batch_size);
    if (m->q4_batch_cap > new_cap) new_cap = m->q4_batch_cap;
    size_t hc_h = (size_t)hc * h;
    float* b_str = (float*)cg_alloc_zero((size_t)new_cap * hc_h * sizeof(float));
    float* b_nrm = (float*)cg_alloc_zero((size_t)new_cap * hc_h * sizeof(float));
    float* b_low = (float*)cg_alloc_zero((size_t)new_cap * lr * sizeof(float));
    float* b_inj = (float*)cg_alloc_zero((size_t)new_cap * hc * sizeof(float));
    float* b_blk = (float*)cg_alloc_zero((size_t)new_cap * h * sizeof(float));
    float* b_sho = (float*)cg_alloc_zero((size_t)new_cap * h * sizeof(float));
    float* b_shg = (float*)cg_alloc_zero((size_t)new_cap * sizeof(float));
    if (!b_str || !b_nrm || !b_low || !b_inj || !b_blk || !b_sho || !b_shg) {
        cudaFree(b_str); cudaFree(b_nrm); cudaFree(b_low); cudaFree(b_inj);
        cudaFree(b_blk); cudaFree(b_sho); cudaFree(b_shg);
        return 0;
    }
    cudaFree(m->buf_q4_hc_streams);
    cudaFree(m->buf_q4_hc_normed);
    cudaFree(m->buf_q4_hc_low);
    cudaFree(m->buf_q4_hc_inject);
    cudaFree(m->buf_q4_block_out);
    cudaFree(m->buf_q4_shared_out);
    cudaFree(m->buf_q4_shared_gate);
    m->buf_q4_hc_streams = b_str;
    m->buf_q4_hc_normed = b_nrm;
    m->buf_q4_hc_low = b_low;
    m->buf_q4_hc_inject = b_inj;
    m->buf_q4_block_out = b_blk;
    m->buf_q4_shared_out = b_sho;
    m->buf_q4_shared_gate = b_shg;
    m->q4_batch_cap = new_cap;
    cg_invalidate_graphs(m);
    return 1;
}

static void cg_encode_gdn_layer(
    CudaGraphModel* m,
    CudaLayerState* lb,
    const float* norm_raw,
    const float* norm_wht,
    float* out_dst,
    uint32_t start_pos,
    uint32_t batch_size,
    uint32_t add_residual,
    const uint32_t* step_params,
    int ggml_q8_ready = 0
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t nk = c.gdn_num_k_heads;
    uint32_t kd = c.gdn_k_head_dim;
    uint32_t nv = c.gdn_num_v_heads;
    uint32_t vd = c.gdn_v_head_dim;
    uint32_t key_dim = nk * kd;
    uint32_t val_dim = nv * vd;
    uint32_t conv_dim = 2u * key_dim + val_dim;
    uint32_t reset_state = (start_pos == 0u) ? 1u : 0u;
    uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;

    uint32_t total_gdn_in = conv_dim + val_dim + 2u * nv;
    float* qkv_ptr = m->buf_gdn_qkv;
    const float* z_ptr = m->buf_gdn_z;
    const float* a_ptr = m->buf_gdn_a;
    const float* b_ptr = m->buf_gdn_b;
    uint32_t qkv_stride = 0u, z_stride = 0u, ab_stride = 0u;

    if (lb->gdn_in_fused && m->buf_gdn_in) {
        if (batch_size <= 1u) {
            int gq8 = ggml_q8_ready;
            cg_launch_gemv_slot_ex(m, lb->gdn_in_fused_spec, 0, &gq8, norm_raw, norm_wht,
                                   lb->gdn_in_w, lb->gdn_in_s, NULL, m->buf_gdn_in, total_gdn_in, h, 0u);
        } else {
            cg_launch_gemm_batch_slot(m, lb->gdn_in_fused_spec, norm_raw, norm_wht,
                                      lb->gdn_in_w, lb->gdn_in_s, NULL, m->buf_gdn_in, total_gdn_in, h, 0u, batch_size);
        }
        qkv_ptr = m->buf_gdn_in;
        z_ptr = m->buf_gdn_in + conv_dim;
        a_ptr = m->buf_gdn_in + conv_dim + val_dim;
        b_ptr = m->buf_gdn_in + conv_dim + val_dim + nv;
        qkv_stride = total_gdn_in;
        z_stride = total_gdn_in;
        ab_stride = total_gdn_in;
    } else if (batch_size <= 1u) {
        int gq8 = ggml_q8_ready;
        cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_QKV], 0, &gq8, norm_raw, norm_wht, lb->gdn_qkv_w, lb->gdn_qkv_s, NULL, m->buf_gdn_qkv, conv_dim, h, 0u);
        cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_Z], 0, &gq8, norm_raw, norm_wht, lb->gdn_z_w, lb->gdn_z_s, NULL, m->buf_gdn_z, val_dim, h, 0u);
        cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_A], 0, &gq8, norm_raw, norm_wht, lb->gdn_a_w, lb->gdn_a_s, NULL, m->buf_gdn_a, nv, h, 0u);
        cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GDN_B], 0, &gq8, norm_raw, norm_wht, lb->gdn_b_w, lb->gdn_b_s, NULL, m->buf_gdn_b, nv, h, 0u);
    } else {
        cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_GDN_QKV], norm_raw, norm_wht, lb->gdn_qkv_w, lb->gdn_qkv_s, NULL, m->buf_gdn_qkv, conv_dim, h, 0u, batch_size);
        cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_GDN_Z], norm_raw, norm_wht, lb->gdn_z_w, lb->gdn_z_s, NULL, m->buf_gdn_z, val_dim, h, 0u, batch_size);
        cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_GDN_A], norm_raw, norm_wht, lb->gdn_a_w, lb->gdn_a_s, NULL, m->buf_gdn_a, nv, h, 0u, batch_size);
        cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_GDN_B], norm_raw, norm_wht, lb->gdn_b_w, lb->gdn_b_s, NULL, m->buf_gdn_b, nv, h, 0u, batch_size);
    }

    ck_gdn_conv1d_silu<<<(conv_dim + 255u) / 256u, 256, 0, m->stream>>>(
        qkv_ptr, lb->gdn_conv1d_w, lb->gdn_conv_state, step_params,
        conv_dim, c.gdn_conv_kernel, batch_size, qkv_stride, reset_state, m->active_kv_slot);

    uint32_t v_tiles = (vd + 31u) >> 5;
    uint32_t tiled_kh = (c.attn_flags & 64u) ? 1u : 0u;
    if (batch_size < 8u && kd > 0u && kd <= 256u) {
        uint32_t warps_per_blk = (kd <= 128u && v_tiles >= 2u) ? 2u : 1u;
        uint32_t tile_groups = (v_tiles + warps_per_blk - 1u) / warps_per_blk;
        size_t smem_bytes = ((size_t)2u * kd + (size_t)warps_per_blk * kd * 32u) * sizeof(float);
        ck_gdn_recurrence_smem<<<nv * tile_groups, warps_per_blk * 32u, smem_bytes, m->stream>>>(
            qkv_ptr, a_ptr, b_ptr,
            lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out, step_params,
            nk, kd, nv, vd, batch_size, qkv_stride, ab_stride, reset_state, tiled_kh, m->active_kv_slot);
    } else {
        ck_gdn_recurrence<<<nv * v_tiles, 32, 0, m->stream>>>(
            qkv_ptr, a_ptr, b_ptr,
            lb->gdn_a_log, lb->gdn_dt_bias, lb->gdn_ssm_state, m->buf_gdn_out, step_params,
            nk, kd, nv, vd, batch_size, qkv_stride, ab_stride, reset_state, tiled_kh, m->active_kv_slot);
    }

    uint32_t out_wht = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_GDN_OUT])
        ? cg_adaptive_wht_block(val_dim, c.wht_block_size) : 1u;
    uint32_t fused_wht = (vd == 128u && out_wht == 128u) ? 128u : 1u;
    ck_gdn_gated_rmsnorm<<<dim3(nv, batch_size), 32, 0, m->stream>>>(
        m->buf_gdn_out, z_ptr, lb->gdn_norm_w, nv, vd, c.rms_norm_eps, z_stride, gate_sig, fused_wht);
    if (fused_wht == 1u && out_wht > 1u) {
        cg_launch_wht_inplace(m, m->buf_gdn_out, batch_size * val_dim, out_wht);
    }
    cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_GDN_OUT], m->buf_gdn_out, lb->gdn_out_w, lb->gdn_out_s, NULL, out_dst, h, val_dim, add_residual, batch_size);
}

static void cg_encode_q4_hc_read(
    CudaGraphModel* m,
    const __half* down_f16,
    const __half* up_f16,
    const __half* inj_f16,
    float* out_raw,
    float* out_wht,
    uint32_t wht_blk,
    uint32_t write_raw
) {
    uint32_t hc = m->cfg.qwen4_hc_count;
    uint32_t h = m->cfg.hidden_size;
    uint32_t lr = m->cfg.qwen4_hc_lowrank;
    uint32_t has_inj = (inj_f16 != NULL) ? 1u : 0u;
    ck_qwen4_hc_down_inj<<<lr + (has_inj ? hc : 0u), 128, 0, m->stream>>>(
        m->buf_q4_hc_normed, down_f16, inj_f16, m->buf_q4_hc_low, m->buf_q4_hc_inject,
        hc, h, lr, has_inj);
    if (wht_blk == 128u && (h & 127u) == 0u && hc == 4u) {
        ck_qwen4_hc_up_mix<<<h / 128u, 128, 0, m->stream>>>(
            m->buf_q4_hc_normed, m->buf_q4_hc_low, up_f16, out_raw, out_wht,
            hc, h, lr, 128u, write_raw);
    } else {
        ck_qwen4_hc_up_mix<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
            m->buf_q4_hc_normed, m->buf_q4_hc_low, up_f16, out_raw, out_wht,
            hc, h, lr, 1u, write_raw);
        if (wht_blk > 1u) cg_launch_wht_inplace(m, out_wht, h, wht_blk);
    }
}

static void cg_encode_q4_hc_read_batch(
    CudaGraphModel* m,
    const float* hc_norm,
    const __half* down_f16,
    const __half* up_f16,
    const __half* inj_f16,
    float* out_raw,
    float* out_wht,
    uint32_t wht_blk,
    uint32_t write_raw,
    int pre_normed,
    uint32_t batch_size
) {
    if (batch_size <= 1u) {
        if (!pre_normed && hc_norm) {
            ck_qwen4_hc_group_norm<<<m->cfg.qwen4_hc_count, 256, 0, m->stream>>>(
                m->buf_q4_hc_streams, hc_norm, m->buf_q4_hc_normed,
                m->cfg.qwen4_hc_count, m->cfg.hidden_size, m->cfg.rms_norm_eps);
        }
        cg_encode_q4_hc_read(m, down_f16, up_f16, inj_f16, out_raw, out_wht, wht_blk, write_raw);
        return;
    }
    uint32_t hc = m->cfg.qwen4_hc_count;
    uint32_t h = m->cfg.hidden_size;
    uint32_t lr = m->cfg.qwen4_hc_lowrank;
    uint32_t has_inj = (inj_f16 != NULL) ? 1u : 0u;
    if (!pre_normed && hc_norm) {
        ck_qwen4_hc_group_norm_batch<<<dim3(hc, batch_size), 256, 0, m->stream>>>(
            m->buf_q4_hc_streams, hc_norm, m->buf_q4_hc_normed, hc, h, m->cfg.rms_norm_eps);
    }
    ck_qwen4_hc_down_inj_batch<<<dim3(lr + (has_inj ? hc : 0u), batch_size), 128, 0, m->stream>>>(
        m->buf_q4_hc_normed, down_f16, inj_f16, m->buf_q4_hc_low, m->buf_q4_hc_inject,
        hc, h, lr, has_inj);
    if (wht_blk == 128u && (h & 127u) == 0u && hc == 4u) {
        ck_qwen4_hc_up_mix_batch<<<dim3(h / 128u, batch_size), 128, 0, m->stream>>>(
            m->buf_q4_hc_normed, m->buf_q4_hc_low, up_f16, out_raw, out_wht,
            hc, h, lr, 128u, write_raw);
    } else {
        ck_qwen4_hc_up_mix_batch<<<dim3((h + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
            m->buf_q4_hc_normed, m->buf_q4_hc_low, up_f16, out_raw, out_wht,
            hc, h, lr, 1u, write_raw);
        if (wht_blk > 1u) cg_launch_wht_inplace(m, out_wht, batch_size * h, wht_blk);
    }
}

typedef struct CgDensePrefetchState {
    int32_t prefetched_layer;
    int prefetched_slot;
    int next_free_slot;
} CgDensePrefetchState;

static inline void cg_dense_async_copy_slot(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    int mat_idx,
    int stage_slot
) {
    int idx = mat_idx * 2;
    size_t wb = lb->dense_host_bytes[idx];
    size_t sb = lb->dense_host_bytes[idx + 1];
    cudaStream_t cstream = m->copy_stream ? m->copy_stream : m->stream;
    if (m->copy_stream && m->dense_stage_consumed[stage_slot]) {
        (void)cudaStreamWaitEvent(cstream, m->dense_stage_consumed[stage_slot], 0);
    }
    if (wb > 0u && m->dense_stage_w[stage_slot] && lb->dense_host_ptrs[idx]) {
        (void)cudaMemcpyAsync(
            m->dense_stage_w[stage_slot], lb->dense_host_ptrs[idx],
            wb, cudaMemcpyHostToDevice, cstream);
    }
    if (sb > 0u && m->dense_stage_s[stage_slot] && lb->dense_host_ptrs[idx + 1]) {
        (void)cudaMemcpyAsync(
            m->dense_stage_s[stage_slot], lb->dense_host_ptrs[idx + 1],
            sb, cudaMemcpyHostToDevice, cstream);
    }
    if (m->copy_stream && m->dense_stage_ready[stage_slot]) {
        (void)cudaEventRecord(m->dense_stage_ready[stage_slot], cstream);
    }
}

static inline void cg_dense_prefetch_before_attn(
    CudaGraphModel* m,
    uint32_t layer_idx,
    CgDensePrefetchState* pf
) {
    if (!m || !pf || layer_idx >= m->cfg.num_layers) return;
    const CudaLayerState* lb = &m->layers[layer_idx];
    if (!lb->has_dense_mlp || lb->dense_on_host == 0u || lb->inter_dim == 0u) {
        return;
    }
    if (pf->prefetched_layer == (int32_t)layer_idx) {
        return;
    }
    int slot = pf->next_free_slot & 1;
    cg_dense_async_copy_slot(m, lb, 0 /*gate*/, slot);
    pf->prefetched_layer = (int32_t)layer_idx;
    pf->prefetched_slot = slot;
    pf->next_free_slot = 1 - slot;
}

static inline void cg_stage_dense_slot(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    int slot,
    const uint8_t** out_w,
    const void** out_s
) {
    if (lb->dense_on_host == 0u) {
        if (slot == 0) { *out_w = lb->gate_w; *out_s = lb->gate_s; }
        else if (slot == 1) { *out_w = lb->up_w; *out_s = lb->up_s; }
        else { *out_w = lb->down_w; *out_s = lb->down_s; }
        return;
    }
    int idx = slot * 2;
    size_t wb = lb->dense_host_bytes[idx];
    size_t sb = lb->dense_host_bytes[idx + 1];
    if (wb > 0u && m->dense_stage_w[0] && lb->dense_host_ptrs[idx]) {
        (void)cudaMemcpyAsync(m->dense_stage_w[0], lb->dense_host_ptrs[idx], wb, cudaMemcpyHostToDevice, m->stream);
    }
    if (sb > 0u && m->dense_stage_s[0] && lb->dense_host_ptrs[idx + 1]) {
        (void)cudaMemcpyAsync(m->dense_stage_s[0], lb->dense_host_ptrs[idx + 1], sb, cudaMemcpyHostToDevice, m->stream);
    }
    *out_w = m->dense_stage_w[0];
    *out_s = (sb > 0u) ? m->dense_stage_s[0] : NULL;
}

static int cg_encode_qwen4_embed_step(
    CudaGraphModel* m,
    uint32_t token_id,
    const float* custom_embed_host,
    const uint32_t* step_params
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (custom_embed_host) {
        if (cudaMemcpyAsync(m->buf_q4_hc_streams, custom_embed_host, (size_t)h * sizeof(float),
                            cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
            return -1;
        }
        for (uint32_t s = 1u; s < hc; ++s) {
            if (cudaMemcpyAsync(m->buf_q4_hc_streams + (size_t)s * h, m->buf_q4_hc_streams,
                                (size_t)h * sizeof(float), cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                return -1;
            }
        }
    } else {
        if (cg_launch_embed_single(m, m->buf_q4_hc_streams, token_id, step_params, hc, emb_scale) != 0) {
            return -1;
        }
    }
    if (m->q4_ple_layer_idx != 0 || !m->q4_ple_key_w || !m->q4_ple_val_w) {
        ck_qwen4_hc_group_norm<<<hc, 256, 0, m->stream>>>(
            m->buf_q4_hc_streams, m->layers[0].q4_attn_hc_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps);
    }
    return 0;
}

static inline uint32_t cg_prep_qk_norm_flags(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    int is_kv_shared,
    float* q_buf,
    float* k_buf,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t q_stride,
    uint32_t kv_stride,
    uint32_t batch_size
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t qk_flags = (lb->q_norm ? 1u : 0u) | (lb->k_norm ? 2u : 0u)
        | ((c.attn_flags & 1u) ? 4u : 0u) | ((c.attn_flags & 4u) ? 8u : 0u)
        | ((c.attn_flags & 16u) ? 16u : 0u) | (lb->is_nope ? 32u : 0u);
    if (lb->q_norm && lb->head_dim > 0u && lb->q_norm_len == q_dim && q_dim != lb->head_dim) {
        ck_rmsnorm_strided_inplace<<<batch_size, 256, 0, m->stream>>>(
            q_buf, lb->q_norm, q_dim, q_stride, c.rms_norm_eps);
        qk_flags &= ~1u;
    }
    if (!is_kv_shared && lb->k_norm && lb->head_dim > 0u && lb->k_norm_len == kv_dim && kv_dim != lb->head_dim) {
        ck_rmsnorm_strided_inplace<<<batch_size, 256, 0, m->stream>>>(
            k_buf, lb->k_norm, kv_dim, kv_stride, c.rms_norm_eps);
        qk_flags &= ~2u;
    }
    return qk_flags;
}

static int cg_encode_qwen4_layer(
    CudaGraphModel* m,
    uint32_t l,
    uint32_t pos,
    const uint32_t* step_params,
    uint32_t fixed_splits,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t wht = c.wht_block_size;
    uint32_t h_wht = cg_adaptive_wht_block(h, wht);
    CudaLayerState* lb = &m->layers[l];
    {
        /* 0. Optional Qwen4 Per-Layer Embedding (PLE) BEFORE Attention/GDN (matches Metal & CPU topology) */
        if (m->q4_ple_layer_idx == (int32_t)l && m->q4_ple_key_w && m->q4_ple_val_w) {
            uint32_t ed = m->q4_ple_embed_dim;
            uint32_t e_wht = cg_adaptive_wht_block(ed, wht);
            if (e_wht > 1u) {
                uint32_t tg = (e_wht == 128u) ? 32u : ((e_wht >= 64u) ? 64u : 32u);
                ck_copy_wht<<<ed / e_wht, tg, 0, m->stream>>>(m->buf_q4_ple_embed, m->buf_moe_router_in, ed, e_wht);
            } else {
                ck_copy_wht<<<(ed + 255u) / 256u, 256, 0, m->stream>>>(m->buf_q4_ple_embed, m->buf_moe_router_in, ed, 1u);
            }
            cg_launch_gemv(m, m->buf_moe_router_in, m->q4_ple_key_w, m->q4_ple_key_s, NULL, m->buf_q4_ple_key, hc * h, ed, m->q4_ple_key_w4, 0u);
            cg_launch_gemv(m, m->buf_moe_router_in, m->q4_ple_val_w, m->q4_ple_val_s, NULL, m->buf_q4_ple_val, h, ed, m->q4_ple_val_w4, 0u);
            uint32_t q4_slot = m->active_kv_slot;
            uint32_t reset_ring = (pos == 0u || m->q4_ple_needs_reset[q4_slot] || pos != m->q4_ple_next_pos[q4_slot]) ? 1u : 0u;
            if (!step_params && reset_ring) {
                m->q4_ple_conv_cursor[q4_slot] = 0u;
            }
            ck_qwen4_ple_apply<<<hc, 256, 0, m->stream>>>(
                m->buf_q4_ple_key, m->buf_q4_ple_val,
                m->q4_ple_norm_key, m->q4_ple_norm_query, m->q4_ple_norm_conv, m->q4_ple_conv_w,
                m->q4_ple_conv_ring, m->buf_q4_hc_streams, step_params,
                hc, h, m->q4_ple_conv_kernel, m->q4_ple_conv_dilation, m->q4_ple_conv_slen,
                m->q4_ple_conv_cursor[q4_slot], reset_ring, q4_slot, c.rms_norm_eps);
            if (!step_params) {
                if (m->q4_ple_conv_slen > 0u) {
                    m->q4_ple_conv_cursor[q4_slot] = (m->q4_ple_conv_cursor[q4_slot] + 1u) % m->q4_ple_conv_slen;
                }
                m->q4_ple_needs_reset[q4_slot] = 0u;
                m->q4_ple_next_pos[q4_slot] = pos + 1u;
            }
            ck_qwen4_hc_group_norm<<<hc, 256, 0, m->stream>>>(
                m->buf_q4_hc_streams, lb->q4_attn_hc_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps);
        }

        /* 1. Attention / GDN HC Read */
        int attn_raw = 0, attn_wht = 0;
        cg_layer_attn_norm_needs(lb, 0, &attn_raw, &attn_wht);
        cg_encode_q4_hc_read(m, lb->q4_attn_hc_down, lb->q4_attn_hc_up, lb->q4_attn_hc_inject,
                             m->buf_x, m->buf_norm, attn_wht ? h_wht : 1u, (attn_raw && attn_wht) ? 1u : 0u);
        const float* q4_raw = (attn_raw && attn_wht) ? m->buf_x : m->buf_norm;
        const float* q4_wht = m->buf_norm;

        if (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
            cg_encode_gdn_layer(m, lb, q4_raw, q4_wht, m->buf_q4_block_out, pos, 1u, 0u, step_params);
        } else {
            uint32_t l_kv_heads = lb->num_kv_heads;
            uint32_t l_head_dim = lb->head_dim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            float* q_buf = m->buf_q;
            float* k_buf = m->buf_k;
            const float* v_buf = m->buf_v;
            uint32_t q_stride = 0u, kv_stride = 0u;
            if (lb->qkv_fused && m->buf_qkv_all) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                cg_launch_gemv_slot(m, lb->qkv_fused_spec, 0, q4_raw, q4_wht, lb->qkv_w, lb->qkv_s, lb->qkv_b, m->buf_qkv_all, total_qkv, h, 0u);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, 1), 256, 0, m->stream>>>(
                        m->buf_qkv_all, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, total_qkv, 1u);
                } else {
                    q_buf = m->buf_qkv_all;
                    q_stride = total_qkv;
                }
                k_buf = m->buf_qkv_all + q_out_dim;
                v_buf = m->buf_qkv_all + q_out_dim + kv_dim;
                kv_stride = total_qkv;
            } else {
                int q4_gq8 = 0;
                float* q_dst = c.attn_output_gate ? m->buf_q_raw : m->buf_q;
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_Q], 0, &q4_gq8, q4_raw, q4_wht, lb->q_w, lb->q_s, lb->q_b, q_dst, q_out_dim, h, 0u);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, 1), 256, 0, m->stream>>>(
                        m->buf_q_raw, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, 0u, 1u);
                }
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_K], 0, &q4_gq8, q4_raw, q4_wht, lb->k_w, lb->k_s, lb->k_b, m->buf_k, kv_dim, h, 0u);
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_V], 0, &q4_gq8, q4_raw, q4_wht, lb->v_w, lb->v_s, lb->v_b, m->buf_v, kv_dim, h, 0u);
            }
            uint32_t qk_flags = cg_prep_qk_norm_flags(
                m, lb, 0, q_buf, k_buf, q_dim, kv_dim, q_stride, kv_stride, 1u);
            const float* rope_tbl = NULL;
            float rope_factor = 1.0f;
            cg_layer_rope_params(m, lb, &rope_tbl, &rope_factor);
            ck_rope_kv_append<<<dim3(c.num_q_heads + l_kv_heads, 1), 32, 0, m->stream>>>(
                q_buf, k_buf, v_buf, lb->q_norm, lb->k_norm,
                lb->k_cache, lb->v_cache, lb->k_scale, lb->v_scale, NULL, step_params,
                rope_tbl, c.rope_inv_freq_len, rope_factor, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1,
                c.num_q_heads, l_kv_heads, l_head_dim, lb->partial_rotary_dim, pos, lb->rope_theta,
                c.rms_norm_eps, qk_flags, q_stride, kv_stride, 0u, lb->kv_cap, lb->sliding_window,
                m->kv_cache_dtype, m->active_kv_slot);
            if (lb->has_qsa) {
                if (cg_qsa_encode_attention(m, lb, lb, q4_raw, q4_wht, q_buf, q_stride, pos, 1u, step_params, fixed_splits) != 0) {
                    return -1;
                }
            } else {
                uint32_t seq_len = pos + 1u;
                uint32_t eff_len = (lb->sliding_window > 0u && seq_len > lb->sliding_window) ? lb->sliding_window : seq_len;
                uint32_t splits = fixed_splits ? fixed_splits
                    : ((eff_len >= 16384u) ? 64u : ((eff_len >= 4096u) ? 32u : ((eff_len >= 1024u) ? 16u : ((eff_len >= 256u) ? 8u : 1u))));
                float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
                uint32_t heads_per_kv = (l_kv_heads > 0u) ? (c.num_q_heads / l_kv_heads) : 1u;
                if (heads_per_kv > 1u && heads_per_kv <= 16u && (c.num_q_heads % l_kv_heads) == 0u) {
                    ck_flash_decode_split_gqa<<<dim3(l_kv_heads, splits), dim3(32u, heads_per_kv), 0, m->stream>>>(
                        q_buf, lb->k_cache, lb->v_cache, lb->k_scale, lb->v_scale,
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, step_params,
                        c.num_q_heads, l_kv_heads, l_head_dim, seq_len, lb->sliding_window,
                        attn_scale, c.attn_logit_softcap, q_stride, lb->kv_cap, splits,
                        m->kv_cache_dtype, m->active_kv_slot);
                } else {
                    ck_flash_decode_split<<<dim3(c.num_q_heads, splits), 32, 0, m->stream>>>(
                        q_buf, lb->k_cache, lb->v_cache, lb->k_scale, lb->v_scale,
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, step_params,
                        c.num_q_heads, l_kv_heads, l_head_dim, seq_len, lb->sliding_window,
                        attn_scale, c.attn_logit_softcap, q_stride, lb->kv_cap, splits,
                        m->kv_cache_dtype, m->active_kv_slot);
                }
                if (lb->attn_sinks) {
                    ck_flash_decode_reduce_sinks<<<c.num_q_heads, 32, 0, m->stream>>>(
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, lb->attn_sinks, m->buf_attn,
                        c.num_q_heads, l_head_dim, splits);
                } else {
                    ck_flash_decode_reduce<<<c.num_q_heads, 32, 0, m->stream>>>(
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, m->buf_attn,
                        c.num_q_heads, l_head_dim, splits);
                }
            }
            uint32_t o_blk = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_O]) ? cg_adaptive_wht_block(q_dim, wht) : 1u;
            if (c.attn_output_gate) {
                uint32_t fused_wht = (o_blk == 128u && (q_dim & 127u) == 0u) ? 128u : 1u;
                if (fused_wht == 128u) {
                    ck_mul_sigmoid_wht<<<q_dim / 128u, 32, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, q_dim, 128u);
                } else {
                    ck_mul_sigmoid_wht<<<(q_dim + 255u) / 256u, 256, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, q_dim, 1u);
                    cg_launch_wht_inplace(m, m->buf_attn, q_dim, o_blk);
                }
            } else {
                cg_launch_wht_inplace(m, m->buf_attn, q_dim, o_blk);
            }
            cg_launch_gemv_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_q4_block_out, h, q_dim, 0u);
        }

        /* 2. Inject Attention/GDN into HC streams & fused pre-norm for MLP */
        ck_qwen4_hc_inject_and_norm<<<hc, 256, 0, m->stream>>>(
            m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject, m->buf_q4_hc_streams,
            lb->q4_mlp_hc_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);

        /* 3. MLP / MoE HC Read (raw m->buf_x for router/non-WHT & WHT m->buf_norm when needed) */
        int mlp_raw = 0, mlp_wht = 0;
        cg_mlp_norm_needs(lb, &mlp_raw, &mlp_wht);
        cg_encode_q4_hc_read(m, lb->q4_mlp_hc_down, lb->q4_mlp_hc_up, lb->q4_mlp_hc_inject,
                             m->buf_x, m->buf_norm, mlp_wht ? h_wht : 1u, 1u);

        uint32_t has_shared = 0u;
        if (lb->eff_moe_mode != PRISM_METAL_MOE_NONE && cg_layer_has_moe_weights(lb)) {
            uint32_t ne = c.moe_num_experts;
            uint32_t tk = c.moe_top_k;
            uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
            ck_gemv_f16_4w<<<(ne + 7u) / 8u, 128, 0, m->stream>>>(m->buf_x, lb->moe_router_proj_f16, m->buf_moe_router_logits, ne, h);
            if (lb->moe_router_linear_bias) {
                ck_add_bias_batch<<<(ne + 255u) / 256u, 256, 0, m->stream>>>(
                    m->buf_moe_router_logits, lb->moe_router_linear_bias, ne, 1u);
            }
            if (lb->eff_moe_mode == PRISM_METAL_MOE_SPARSE_SOFTMAX && !lb->moe_router_bias && !lb->moe_per_expert_scale) {
                ck_qwen4_router_topk<<<1, 256, 0, m->stream>>>(
                    m->buf_x, m->buf_moe_router_logits, lb->q4_shared_expert_gate,
                    m->buf_moe_top_idx, m->buf_moe_top_w, m->buf_q4_shared_gate,
                    h, ne, tk, lb->q4_shared_expert_gate ? 1u : 0u, no_norm_tk);
            } else {
                ck_qwen4_shared_gate_eval<<<1, lb->q4_shared_expert_gate ? 256 : 32, 0, m->stream>>>(
                    m->buf_x, lb->q4_shared_expert_gate, m->buf_q4_shared_gate, h);
                if (ne > 256u) {
                    ck_sparse_router_topk_large<<<1, 32, 0, m->stream>>>(
                        m->buf_moe_router_logits, lb->moe_router_bias, lb->moe_per_expert_scale,
                        m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
                } else {
                    ck_sparse_router_topk<<<1, 32, 0, m->stream>>>(
                        m->buf_moe_router_logits, lb->moe_router_bias, lb->moe_per_expert_scale,
                        m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
                }
            }
            const float* exp_in = cg_spec_uses_wht(lb->moe_gu_spec) ? m->buf_norm : m->buf_x;
            int has_dense_shared = (lb->has_dense_mlp && (lb->has_down_w || lb->dense_on_host != 0u) && lb->inter_dim > 0u) ? 1 : 0;
            if (lb->moe_external_tiered != 0u) {
                CgExtTokenAsyncState ext_st;
                if (cg_ext_moe_token_begin_d2h(m, lb, m->buf_x, &ext_st) != 0) {
                    return -1;
                }
                if (has_dense_shared && lb->dense_on_host == 0u) {
                    /* Dual-stream overlap: run VRAM-resident shared_expert on m->stream while
                     * m->copy_stream + CPU perform Router D2H, L+1 lookahead prefetch, miss fetch & H2D. */
                    uint32_t l_inter = lb->inter_dim;
                    uint32_t d_wht = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_DOWN]) ? cg_adaptive_wht_block(l_inter, wht) : 1u;
                    const float* g_ptr = m->buf_gate;
                    const float* u_ptr = m->buf_up;
                    if (lb->gate_up_fused && m->buf_gate_up) {
                        cg_launch_gemv_slot(m, lb->gate_up_fused_spec, 0, m->buf_x, m->buf_norm, lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u);
                        g_ptr = m->buf_gate_up;
                        u_ptr = m->buf_gate_up + l_inter;
                    } else {
                        int gu_gq8 = 0;
                        cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], 0, &gu_gq8, m->buf_x, m->buf_norm, lb->gate_w, lb->gate_s, NULL, m->buf_gate, l_inter, h, 0u);
                        cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_UP], 0, &gu_gq8, m->buf_x, m->buf_norm, lb->up_w, lb->up_s, NULL, m->buf_up, l_inter, h, 0u);
                    }
                    cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, 0u, 1u, c.swiglu_limit);
                    cg_launch_gemv_spec(m, lb->slot_specs[CG_SLOT_DOWN], m->buf_act, lb->down_w, lb->down_s, NULL, m->buf_q4_shared_out, h, l_inter, 0u);
                    has_shared = 1u;
                }
                if (cg_ext_moe_token_finish_and_launch(m, l, lb, &ext_st, exp_in, m->buf_q4_block_out) != 0) {
                    return -1;
                }
            } else {
                cg_launch_moe_experts(m, lb, exp_in, m->buf_q4_block_out, 0, 1, 1);
            }
            if (!has_shared && has_dense_shared) {
                uint32_t l_inter = lb->inter_dim;
                uint32_t d_wht = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_DOWN]) ? cg_adaptive_wht_block(l_inter, wht) : 1u;
                const float* g_ptr = m->buf_gate;
                const float* u_ptr = m->buf_up;
                if (lb->dense_on_host == 0u && lb->gate_up_fused && m->buf_gate_up) {
                    cg_launch_gemv_slot(m, lb->gate_up_fused_spec, 0, m->buf_x, m->buf_norm, lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u);
                    g_ptr = m->buf_gate_up;
                    u_ptr = m->buf_gate_up + l_inter;
                } else {
                    int gu_gq8 = 0;
                    const uint8_t* gw = NULL; const void* gs_p = NULL;
                    const uint8_t* uw = NULL; const void* us_p = NULL;
                    cg_stage_dense_slot(m, lb, 0, &gw, &gs_p);
                    cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], 0, &gu_gq8, m->buf_x, m->buf_norm, gw, gs_p, NULL, m->buf_gate, l_inter, h, 0u);
                    cg_stage_dense_slot(m, lb, 1, &uw, &us_p);
                    cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_UP], 0, &gu_gq8, m->buf_x, m->buf_norm, uw, us_p, NULL, m->buf_up, l_inter, h, 0u);
                }
                cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, 0u, 1u, c.swiglu_limit);
                const uint8_t* dw = NULL; const void* ds_p = NULL;
                cg_stage_dense_slot(m, lb, 2, &dw, &ds_p);
                cg_launch_gemv_spec(m, lb->slot_specs[CG_SLOT_DOWN], m->buf_act, dw, ds_p, NULL, m->buf_q4_shared_out, h, l_inter, 0u);
                has_shared = 1u;
            }
        } else {
            uint32_t l_inter = lb->inter_dim;
            uint32_t d_wht = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_DOWN]) ? cg_adaptive_wht_block(l_inter, wht) : 1u;
            const float* g_ptr = m->buf_gate;
            const float* u_ptr = m->buf_up;
            if (lb->dense_on_host == 0u && lb->gate_up_fused && m->buf_gate_up) {
                cg_launch_gemv_slot(m, lb->gate_up_fused_spec, 0, m->buf_x, m->buf_norm, lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u);
                g_ptr = m->buf_gate_up;
                u_ptr = m->buf_gate_up + l_inter;
            } else {
                int gu_gq8 = 0;
                const uint8_t* gw = NULL; const void* gs_p = NULL;
                const uint8_t* uw = NULL; const void* us_p = NULL;
                cg_stage_dense_slot(m, lb, 0, &gw, &gs_p);
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], 0, &gu_gq8, m->buf_x, m->buf_norm, gw, gs_p, NULL, m->buf_gate, l_inter, h, 0u);
                cg_stage_dense_slot(m, lb, 1, &uw, &us_p);
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_UP], 0, &gu_gq8, m->buf_x, m->buf_norm, uw, us_p, NULL, m->buf_up, l_inter, h, 0u);
            }
            cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, 0u, 1u, c.swiglu_limit);
            const uint8_t* dw = NULL; const void* ds_p = NULL;
            cg_stage_dense_slot(m, lb, 2, &dw, &ds_p);
            cg_launch_gemv_spec(m, lb->slot_specs[CG_SLOT_DOWN], m->buf_act, dw, ds_p, NULL, m->buf_q4_block_out, h, l_inter, 0u);
        }

        /* 4. Inject MLP/MoE into HC streams & fused pre-norm for next layer (or final HC) */
        const float* next_norm = NULL;
        if (l + 1u < c.num_layers) {
            if (m->q4_ple_layer_idx != (int32_t)(l + 1u) || !m->q4_ple_key_w || !m->q4_ple_val_w) {
                next_norm = m->layers[l + 1u].q4_attn_hc_norm;
            }
        } else {
            next_norm = m->q4_final_hc_norm;
        }
        if (next_norm) {
            ck_qwen4_hc_inject_and_norm<<<hc, 256, 0, m->stream>>>(
                m->buf_q4_block_out, m->buf_q4_shared_out, m->buf_q4_shared_gate, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, next_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, has_shared);
        } else {
            ck_qwen4_hc_inject<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                m->buf_q4_block_out, m->buf_q4_shared_out, m->buf_q4_shared_gate, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, h, hc, has_shared);
        }
    }
    return 0;
}

static void cg_encode_qwen4_head_step(CudaGraphModel* m, int compute_logits, int compute_argmax) {
    if (!compute_logits && !compute_argmax) return;
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t lm_wht = (cg_has_separate_lm_head(m) && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, wht) : 1u;
    cg_encode_q4_hc_read(m, m->q4_final_hc_down, m->q4_final_hc_up, NULL, m->buf_x, m->buf_norm, lm_wht, 0u);
    cg_launch_lm_head_single(m);
    if (c.final_logit_softcap > 0.0f) {
        ck_softcap_f32<<<(c.vocab_size + 255u) / 256u, 256, 0, m->stream>>>(m->buf_logits, c.vocab_size, c.final_logit_softcap);
    }
    if (compute_argmax) {
        cg_launch_argmax(m, c.vocab_size);
    }
}

static int cg_encode_qwen4_single_token(
    CudaGraphModel* m,
    uint32_t token_id,
    const float* custom_embed_host,
    uint32_t pos,
    int compute_logits,
    int compute_argmax,
    const uint32_t* step_params,
    uint32_t fixed_splits,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    if (cg_encode_qwen4_embed_step(m, token_id, custom_embed_host, step_params) != 0) {
        return -1;
    }
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        cg_lookahead_handoff_to_layer(m, l);
        if (cg_encode_qwen4_layer(m, l, pos, step_params, fixed_splits,
                                  mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1) != 0) {
            return -1;
        }
    }
    cg_encode_qwen4_head_step(m, compute_logits, compute_argmax);
    return 0;
}

static int cg_encode_moe_batch_layer_major(
    CudaGraphModel* m,
    CudaLayerState* lb,
    const float* n_raw,
    const float* n_wht,
    uint32_t batch_size,
    uint32_t h_wht,
    float post_mlp_scalar,
    int is_gemma4_moe,
    int dense_ran,
    float* custom_out_dst = NULL
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t ne = c.moe_num_experts;
    uint32_t tk = c.moe_top_k;
    uint32_t mi = c.moe_inter_dim;
    uint32_t gs = c.group_size;
    float eps = c.rms_norm_eps;
    uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
    int moe_wht = cg_spec_uses_wht(lb->moe_gu_spec);

    if (batch_size < 8u || m->capturing_graph || (custom_out_dst != NULL && is_gemma4_moe) ||
        ne == 0u || ne > 1024u || tk == 0u || tk > 16u ||
        !m->h_moe_dispatch_counts || !m->h_moe_dispatch_offsets ||
        !m->h_moe_dispatch_cursor || !m->h_moe_dispatch_active_experts ||
        m->moe_dispatch_cap < ne) {
        return 0;
    }
    if (!m->buf_moe_batch_router || !m->buf_moe_batch_top_idx || !m->buf_moe_batch_top_w ||
        !m->h_moe_batch_top_idx || !m->h_moe_batch_top_w || !m->buf_moe_bucket_tok || !m->buf_moe_bucket_w ||
        !m->h_moe_bucket_tok || !m->h_moe_bucket_w || !m->buf_moe_batch_x ||
        !m->buf_moe_batch_gu || !m->buf_moe_batch_act || !m->buf_moe_batch_dn || !m->buf_moe_batch_out) {
        return 0;
    }

    size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
    size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
    size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
    size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
    if (lb->moe_on_host) {
        if (!lb->moe_host_gu_w || !lb->moe_host_dn_w ||
            !m->moe_batch_stage_gu_w[0] || !m->moe_batch_stage_gu_w[1] ||
            !m->moe_batch_stage_dn_w[0] || !m->moe_batch_stage_dn_w[1] ||
            gu_w_e > m->moe_batch_stage_gu_w_cap || dn_w_e > m->moe_batch_stage_dn_w_cap ||
            (gu_s_e > 0u && (!lb->moe_host_gu_s || !m->moe_batch_stage_gu_s[0] || !m->moe_batch_stage_gu_s[1] || gu_s_e > m->moe_batch_stage_gu_s_cap)) ||
            (dn_s_e > 0u && (!lb->moe_host_dn_s || !m->moe_batch_stage_dn_s[0] || !m->moe_batch_stage_dn_s[1] || dn_s_e > m->moe_batch_stage_dn_s_cap))) {
            return 0;
        }
    }

    const float* X_exp_all = NULL;
    if (is_gemma4_moe) {
        if (!m->buf_moe_batch_in) return 0;
        ck_gemma4_router_prep<<<batch_size, 256, 0, m->stream>>>(m->buf_x, lb->moe_router_scale, m->buf_moe_batch_in, h, eps);
        ck_gemm_f16_batch<<<dim3((ne + 3u) / 4u, batch_size), 128, 0, m->stream>>>(
            m->buf_moe_batch_in, lb->moe_router_proj_f16, m->buf_moe_batch_router, ne, h, batch_size);
        if (ne > 256u) {
            ck_gemma4_router_topk_large<<<batch_size, 32, 0, m->stream>>>(
                m->buf_moe_batch_router, lb->moe_per_expert_scale, m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w, ne, tk);
        } else {
            ck_gemma4_router_topk<<<batch_size, 32, 0, m->stream>>>(
                m->buf_moe_batch_router, lb->moe_per_expert_scale, m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w, ne, tk);
        }
        ck_rmsnorm_wht<<<batch_size, 256, 0, m->stream>>>(
            m->buf_x, lb->moe_pre_norm_2, m->buf_moe_batch_in, h, eps, moe_wht ? h_wht : 1u);
        X_exp_all = m->buf_moe_batch_in;
    } else {
        ck_gemm_f16_batch<<<dim3((ne + 3u) / 4u, batch_size), 128, 0, m->stream>>>(
            n_raw, lb->moe_router_proj_f16, m->buf_moe_batch_router, ne, h, batch_size);
        if (lb->moe_router_linear_bias) {
            uint32_t total_r = batch_size * ne;
            ck_add_bias_batch<<<(total_r + 255u) / 256u, 256, 0, m->stream>>>(
                m->buf_moe_batch_router, lb->moe_router_linear_bias, ne, batch_size);
        }
        if (ne > 256u) {
            ck_sparse_router_topk_large<<<batch_size, 32, 0, m->stream>>>(
                m->buf_moe_batch_router, lb->moe_router_bias, lb->moe_per_expert_scale,
                m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
        } else {
            ck_sparse_router_topk<<<batch_size, 32, 0, m->stream>>>(
                m->buf_moe_batch_router, lb->moe_router_bias, lb->moe_per_expert_scale,
                m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
        }
        X_exp_all = moe_wht ? n_wht : n_raw;
    }

    uint32_t* counts = m->h_moe_dispatch_counts;
    uint32_t* offsets = m->h_moe_dispatch_offsets;
    uint32_t* active_experts = m->h_moe_dispatch_active_experts;
    uint32_t n_active = 0u;

    (void)cudaMemsetAsync(m->buf_moe_batch_out, 0, (size_t)batch_size * h * sizeof(float), m->stream);

    if (m->d_moe_dispatch_packed && m->h_moe_dispatch_packed) {
        /* GPU-side bucket sort: builds buf_moe_bucket_tok / buf_moe_bucket_w directly on device,
         * transferring only compact [n_active, (eid, off, cnt)...] metadata back to host. */
        ck_moe_gpu_bucket_sort<<<1, 256, 0, m->stream>>>(
            m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w,
            m->buf_moe_bucket_tok, m->buf_moe_bucket_w,
            m->d_moe_dispatch_packed, batch_size, tk, ne);
        size_t packed_bytes = (1u + 3u * (size_t)ne) * sizeof(uint32_t);
        if (cudaMemcpyAsync(m->h_moe_dispatch_packed, m->d_moe_dispatch_packed, packed_bytes,
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaStreamSynchronize(m->stream) != cudaSuccess) {
            return 0;
        }
        n_active = m->h_moe_dispatch_packed[0];
        if (n_active > ne) n_active = ne;
        for (uint32_t a = 0u; a < n_active; ++a) {
            uint32_t base = 1u + 3u * a;
            uint32_t eid = m->h_moe_dispatch_packed[base + 0u];
            if (eid >= ne) eid = 0u;
            active_experts[a] = eid;
            offsets[eid] = m->h_moe_dispatch_packed[base + 1u];
            counts[eid] = m->h_moe_dispatch_packed[base + 2u];
        }
    } else {
        size_t bt_count = (size_t)batch_size * tk;
        if (cudaMemcpyAsync(m->h_moe_batch_top_idx, m->buf_moe_batch_top_idx, bt_count * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaMemcpyAsync(m->h_moe_batch_top_w, m->buf_moe_batch_top_w, bt_count * sizeof(float),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaStreamSynchronize(m->stream) != cudaSuccess) {
            return 0;
        }
        uint32_t* cursor = m->h_moe_dispatch_cursor;
        memset(counts, 0, (size_t)ne * sizeof(uint32_t));
        for (size_t i = 0u; i < bt_count; ++i) {
            uint32_t eid = m->h_moe_batch_top_idx[i];
            if (eid >= ne) {
                eid = 0u;
                m->h_moe_batch_top_idx[i] = 0u;
            }
            counts[eid]++;
        }
        uint32_t running_off = 0u;
        for (uint32_t e = 0u; e < ne; ++e) {
            offsets[e] = running_off;
            cursor[e] = running_off;
            if (counts[e] > 0u) {
                active_experts[n_active++] = e;
                running_off += counts[e];
            }
        }
        for (uint32_t b = 0u; b < batch_size; ++b) {
            for (uint32_t k = 0u; k < tk; ++k) {
                size_t idx = (size_t)b * tk + k;
                uint32_t eid = m->h_moe_batch_top_idx[idx];
                uint32_t pos_out = cursor[eid]++;
                m->h_moe_bucket_tok[pos_out] = b;
                m->h_moe_bucket_w[pos_out] = m->h_moe_batch_top_w[idx];
            }
        }
        if (running_off > 0u) {
            (void)cudaMemcpyAsync(m->buf_moe_bucket_tok, m->h_moe_bucket_tok, (size_t)running_off * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, m->stream);
            (void)cudaMemcpyAsync(m->buf_moe_bucket_w, m->h_moe_bucket_w, (size_t)running_off * sizeof(float),
                                  cudaMemcpyHostToDevice, m->stream);
        }
    }

    cudaStream_t dma_stream = m->prefetch_stream ? m->prefetch_stream : m->stream;
    if (lb->moe_on_host && m->prefetch_done_event) {
        cudaStreamWaitEvent(dma_stream, m->prefetch_done_event, 0);
    }
    if (lb->moe_on_host && n_active > 0u) {
        uint32_t eid0 = active_experts[0];
        (void)cudaMemcpyAsync(m->moe_batch_stage_gu_w[0], (const uint8_t*)lb->moe_host_gu_w + (size_t)eid0 * gu_w_e,
                              gu_w_e, cudaMemcpyHostToDevice, dma_stream);
        (void)cudaMemcpyAsync(m->moe_batch_stage_dn_w[0], (const uint8_t*)lb->moe_host_dn_w + (size_t)eid0 * dn_w_e,
                              dn_w_e, cudaMemcpyHostToDevice, dma_stream);
        if (gu_s_e > 0u) {
            (void)cudaMemcpyAsync(m->moe_batch_stage_gu_s[0], (const uint8_t*)lb->moe_host_gu_s + (size_t)eid0 * gu_s_e,
                                  gu_s_e, cudaMemcpyHostToDevice, dma_stream);
        }
        if (dn_s_e > 0u) {
            (void)cudaMemcpyAsync(m->moe_batch_stage_dn_s[0], (const uint8_t*)lb->moe_host_dn_s + (size_t)eid0 * dn_s_e,
                                  dn_s_e, cudaMemcpyHostToDevice, dma_stream);
        }
        if (dma_stream != m->stream && m->moe_batch_dma_done[0]) {
            cudaEventRecord(m->moe_batch_dma_done[0], dma_stream);
        }
    }

    uint32_t d_wht = (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u)
        ? lb->moe_down_wht : 1u;

    for (uint32_t a = 0u; a < n_active; ++a) {
        uint32_t eid = active_experts[a];
        uint32_t count_e = counts[eid];
        uint32_t off_e = offsets[eid];
        uint32_t ping = a & 1u;
        uint32_t next_ping = 1u - ping;

        if (lb->moe_on_host && a + 1u < n_active) {
            uint32_t next_eid = active_experts[a + 1u];
            if (a >= 1u && dma_stream != m->stream && m->moe_batch_comp_done[next_ping]) {
                cudaStreamWaitEvent(dma_stream, m->moe_batch_comp_done[next_ping], 0);
            }
            (void)cudaMemcpyAsync(m->moe_batch_stage_gu_w[next_ping], (const uint8_t*)lb->moe_host_gu_w + (size_t)next_eid * gu_w_e,
                                  gu_w_e, cudaMemcpyHostToDevice, dma_stream);
            (void)cudaMemcpyAsync(m->moe_batch_stage_dn_w[next_ping], (const uint8_t*)lb->moe_host_dn_w + (size_t)next_eid * dn_w_e,
                                  dn_w_e, cudaMemcpyHostToDevice, dma_stream);
            if (gu_s_e > 0u) {
                (void)cudaMemcpyAsync(m->moe_batch_stage_gu_s[next_ping], (const uint8_t*)lb->moe_host_gu_s + (size_t)next_eid * gu_s_e,
                                      gu_s_e, cudaMemcpyHostToDevice, dma_stream);
            }
            if (dn_s_e > 0u) {
                (void)cudaMemcpyAsync(m->moe_batch_stage_dn_s[next_ping], (const uint8_t*)lb->moe_host_dn_s + (size_t)next_eid * dn_s_e,
                                      dn_s_e, cudaMemcpyHostToDevice, dma_stream);
            }
            if (dma_stream != m->stream && m->moe_batch_dma_done[next_ping]) {
                cudaEventRecord(m->moe_batch_dma_done[next_ping], dma_stream);
            }
        }

        const void* w_gu_dev = NULL;
        const void* s_gu_dev = NULL;
        const void* w_dn_dev = NULL;
        const void* s_dn_dev = NULL;
        if (lb->moe_on_host) {
            if (dma_stream != m->stream && m->moe_batch_dma_done[ping]) {
                cudaStreamWaitEvent(m->stream, m->moe_batch_dma_done[ping], 0);
            }
            w_gu_dev = m->moe_batch_stage_gu_w[ping];
            s_gu_dev = m->moe_batch_stage_gu_s[ping];
            w_dn_dev = m->moe_batch_stage_dn_w[ping];
            s_dn_dev = m->moe_batch_stage_dn_s[ping];
        } else {
            w_gu_dev = lb->moe_gate_up_w + (size_t)eid * gu_w_e;
            s_gu_dev = (gu_s_e > 0u && lb->moe_gate_up_s) ? (const void*)((const uint8_t*)lb->moe_gate_up_s + (size_t)eid * gu_s_e) : NULL;
            w_dn_dev = lb->moe_down_w + (size_t)eid * dn_w_e;
            s_dn_dev = (dn_s_e > 0u && lb->moe_down_s) ? (const void*)((const uint8_t*)lb->moe_down_s + (size_t)eid * dn_s_e) : NULL;
        }

        ck_moe_batch_gather<<<count_e, 256, 0, m->stream>>>(
            X_exp_all, m->buf_moe_bucket_tok + off_e, m->buf_moe_batch_x, count_e, h);
        /* Note: cg_launch_gemm_batch_spec enters cuBLASLt TensorCore automatically when count_e >= 8. */
        const float* g_bias = lb->moe_gate_bias ? (lb->moe_gate_bias + (size_t)eid * mi) : NULL;
        const float* u_bias = lb->moe_up_bias ? (lb->moe_up_bias + (size_t)eid * mi) : NULL;
        const float* d_bias = lb->moe_down_bias ? (lb->moe_down_bias + (size_t)eid * h) : NULL;
        cg_launch_gemm_batch_spec(
            m, lb->moe_gu_spec, m->buf_moe_batch_x, w_gu_dev, s_gu_dev, NULL, m->buf_moe_batch_gu, 2u * mi, h, 0u, count_e);
        if (g_bias || u_bias || lb->moe_interleaved_gate_up) {
            ck_moe_act_mul_rows_ext<<<dim3((mi + 255u) / 256u, count_e), 256, 0, m->stream>>>(
                m->buf_moe_batch_gu, g_bias, u_bias, m->buf_moe_batch_act,
                mi, count_e, 0u, lb->moe_interleaved_gate_up, c.act_kind, c.swiglu_limit);
            if (d_wht > 1u) {
                cg_launch_wht_inplace(m, m->buf_moe_batch_act, count_e * mi, d_wht);
            }
        } else {
            cg_launch_act_mul(
                m, m->buf_moe_batch_gu, m->buf_moe_batch_gu, m->buf_moe_batch_act, mi, d_wht, mi, count_e, c.swiglu_limit);
        }
        cg_launch_gemm_batch_spec(
            m, lb->moe_dn_spec, m->buf_moe_batch_act, w_dn_dev, s_dn_dev, d_bias, m->buf_moe_batch_dn, h, mi, 0u, count_e);
        ck_moe_batch_scatter_add<<<count_e, 256, 0, m->stream>>>(
            m->buf_moe_batch_dn, m->buf_moe_bucket_tok + off_e, m->buf_moe_bucket_w + off_e, m->buf_moe_batch_out, count_e, h);

        if (lb->moe_on_host && dma_stream != m->stream && m->moe_batch_comp_done[ping]) {
            cudaEventRecord(m->moe_batch_comp_done[ping], m->stream);
        }
    }

    if (lb->moe_on_host && m->prefetch_done_event) {
        cudaEventRecord(m->prefetch_done_event, dma_stream);
    }

    if (is_gemma4_moe) {
        ck_gemma4_moe_combine_residual<<<batch_size, 256, 0, m->stream>>>(
            m->buf_norm, m->buf_moe_batch_out, lb->moe_post_norm_1, lb->moe_post_norm_2, lb->mlp_post_norm,
            m->buf_x, h, eps, post_mlp_scalar);
    } else {
        if (dense_ran) {
            if (lb->q4_shared_expert_gate) {
                ck_gated_shared_expert_add_f32<<<batch_size, 256, 0, m->stream>>>(
                    n_raw, lb->q4_shared_expert_gate, m->buf_moe_accum, m->buf_moe_batch_out, h);
            } else {
                uint32_t total = batch_size * h;
                ck_vec_add_f32<<<(total + 255u) / 256u, 256, 0, m->stream>>>(
                    m->buf_moe_batch_out, m->buf_moe_accum, m->buf_moe_batch_out, total);
            }
        }
        if (custom_out_dst != NULL) {
            uint32_t total = batch_size * h;
            if (cudaMemcpyAsync(custom_out_dst, m->buf_moe_batch_out, (size_t)total * sizeof(float),
                                cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
                return 0;
            }
        } else if (lb->mlp_post_norm) {
            ck_rmsnorm_add_residual<<<batch_size, 256, 0, m->stream>>>(
                m->buf_moe_batch_out, lb->mlp_post_norm, m->buf_x, h, eps, post_mlp_scalar, 1u);
        } else {
            uint32_t total = batch_size * h;
            ck_add_scaled_residual<<<(total + 255u) / 256u, 256, 0, m->stream>>>(
                m->buf_moe_batch_out, m->buf_x, total, post_mlp_scalar);
        }
    }
    return 1;
}

static inline void cg_launch_resident_dense_mlp_to_buf(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    const float* n_raw,
    const float* n_wht,
    float* down_dst,
    uint32_t batch_size,
    int allow_w4_dp4a,
    int q8_ready,
    int* io_ggml_q8_ready
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t l_inter = lb->inter_dim;
    CgWeightSpec down_spec = lb->slot_specs[CG_SLOT_DOWN];
    uint32_t d_wht = cg_spec_uses_wht(down_spec) ? cg_adaptive_wht_block(l_inter, wht) : 1u;
    const float* g_ptr = m->buf_gate;
    const float* u_ptr = m->buf_up;
    uint32_t interleaved = 0u;
    if (lb->gate_up_fused && m->buf_gate_up) {
        if (batch_size == 1u) {
            cg_launch_gemv_slot_ex(m, lb->gate_up_fused_spec, q8_ready, io_ggml_q8_ready, n_raw, n_wht,
                                   lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u);
            g_ptr = m->buf_gate_up;
            u_ptr = m->buf_gate_up + l_inter;
        } else {
            cg_launch_gemm_batch_slot(m, lb->gate_up_fused_spec, n_raw, n_wht,
                                      lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u, batch_size);
            g_ptr = m->buf_gate_up;
            u_ptr = m->buf_gate_up;
            interleaved = l_inter;
        }
    } else {
        int ggml_q8_batch_ready = 0;
        if (batch_size == 1u) {
            cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], q8_ready, io_ggml_q8_ready, n_raw, n_wht,
                                   lb->gate_w, lb->gate_s, NULL, m->buf_gate, l_inter, h, 0u);
            cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_UP], q8_ready, io_ggml_q8_ready, n_raw, n_wht,
                                   lb->up_w, lb->up_s, NULL, m->buf_up, l_inter, h, 0u);
        } else {
            cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], &ggml_q8_batch_ready, n_raw, n_wht,
                                         lb->gate_w, lb->gate_s, NULL, m->buf_gate, l_inter, h, 0u, batch_size);
            cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_UP], &ggml_q8_batch_ready, n_raw, n_wht,
                                         lb->up_w, lb->up_s, NULL, m->buf_up, l_inter, h, 0u, batch_size);
        }
    }
    uint32_t down_is_w4 = (down_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
    int down_wht_q = (down_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || down_spec.mode == PRISM_METAL_QUANT_W8);
    int fused_act_q8 = (batch_size == 1u && allow_w4_dp4a && !interleaved && d_wht == 128u &&
                        down_wht_q && cg_can_dp4a(m, h, l_inter, down_is_w4));
    int fused_act_ggml_q8 = (!fused_act_q8 && batch_size == 1u && !interleaved && d_wht == 1u &&
                             m->buf_xq && m->buf_q8_1_ds && l_inter <= m->buf_xq_cap &&
                             cg_spec_uses_ggml_q8_1(down_spec, l_inter));
    if (fused_act_q8) {
        ck_act_mul_wht128_q8<<<l_inter / 128u, 32, 0, m->stream>>>(
            g_ptr, u_ptr, m->buf_xq, m->buf_xs, l_inter, c.act_kind, c.swiglu_limit);
        cg_launch_gemv_prequant(m, lb->down_w, (const __half*)lb->down_s, NULL, down_dst, h, l_inter, down_is_w4, 0u);
    } else if (fused_act_ggml_q8) {
        uint32_t q_blocks = ((l_inter >> 5) + 3u) / 4u;
        cg_launch_pdl_ex(m, dim3(q_blocks), dim3(128u), ck_act_mul_q8_1,
                         g_ptr, u_ptr, m->buf_xq, m->buf_q8_1_ds, l_inter, c.act_kind, c.swiglu_limit);
        int dq8 = 1;
        cg_launch_gemv_spec_ex(m, down_spec, m->buf_act, lb->down_w, lb->down_s, NULL, down_dst, h, l_inter, 0u, &dq8);
    } else {
        cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, interleaved, batch_size, c.swiglu_limit);
        cg_launch_gemm_batch_spec(m, down_spec, m->buf_act, lb->down_w, lb->down_s, NULL, down_dst, h, l_inter, 0u, batch_size);
    }
}

static int cg_encode_mlp_and_moe(
    CudaGraphModel* m,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t h_wht,
    float post_mlp_scalar,
    int allow_w4_dp4a,
    CgDensePrefetchState* dense_pf = NULL
) {
    CudaLayerState* lb = &m->layers[layer_idx];
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    float eps = c.rms_norm_eps;
    int mlp_raw = 0, mlp_wht = 0, q8_ready = 0, ggml_q8_ready = 0;
    cg_mlp_norm_needs(lb, &mlp_raw, &mlp_wht);
    int can_q8 = (batch_size == 1u && allow_w4_dp4a && h_wht == 128u && c.group_size == 64u &&
                  m->buf_xq && h <= m->buf_xq_cap && (h & 255u) == 0u);
    int can_ggml_q8 = (batch_size == 1u && lb->has_dense_mlp &&
                       (cg_spec_uses_ggml_q8_1(lb->gate_up_fused ? lb->gate_up_fused_spec : lb->slot_specs[CG_SLOT_GATE], h) ||
                        (!lb->gate_up_fused && cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_UP], h))));
    const float* n_raw = NULL;
    const float* n_wht = NULL;
    cg_prep_norm_inputs_ex(m, m->buf_x, lb->post_attn_norm, h, h_wht, batch_size,
                           mlp_raw, mlp_wht, can_q8, can_ggml_q8, &n_raw, &n_wht, &q8_ready, &ggml_q8_ready);

    int has_sparse = (lb->eff_moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX && cg_layer_has_moe_weights(lb));
    int is_gemma4_moe = (lb->eff_moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL && cg_layer_has_moe_weights(lb));
    int dense_ran = 0;
    uint32_t l_inter = lb->inter_dim;

    /* Dual-Stream Same-Layer Overlap + Cross-Layer Lookahead Prefetch for External Tiered MoE:
     * Enqueue Router (+ optional L+1 lookahead) FIRST on m->stream -> async D2H on m->copy_stream ->
     * run VRAM-resident shared_expert on m->stream concurrently with CPU + NVMe/RAM + PCIe H2D! */
    if (has_sparse && lb->moe_external_tiered != 0u && !m->capturing_graph && lb->dense_on_host == 0u) {
        uint32_t ne = c.moe_num_experts;
        uint32_t tk = c.moe_top_k;
        uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
        int moe_wht = cg_spec_uses_wht(lb->moe_gu_spec);
        int has_res_shared = (lb->has_dense_mlp && lb->has_down_w && l_inter > 0u) ? 1 : 0;

        if (batch_size == 1u) {
            ck_gemv_f16_4w<<<(ne + 7u) / 8u, 128, 0, m->stream>>>(
                n_raw, lb->moe_router_proj_f16, m->buf_moe_router_logits, ne, h);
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
            if (cg_ext_moe_token_begin_d2h(m, lb, n_raw, &ext_st) != 0) {
                return -1;
            }
            if (has_res_shared) {
                cg_launch_resident_dense_mlp_to_buf(
                    m, lb, n_raw, n_wht, m->buf_moe_accum, 1u, allow_w4_dp4a, q8_ready, &ggml_q8_ready);
                dense_ran = 1;
            }
            if (cg_ext_moe_token_finish_and_launch(
                    m, layer_idx, lb, &ext_st, moe_wht ? n_wht : n_raw, m->buf_moe_out) != 0) {
                return -1;
            }
            if (dense_ran) {
                if (lb->q4_shared_expert_gate) {
                    ck_gated_shared_expert_add_f32<<<1, 256, 0, m->stream>>>(
                        n_raw, lb->q4_shared_expert_gate, m->buf_moe_accum, m->buf_moe_out, h);
                } else {
                    ck_vec_add_f32<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                        m->buf_moe_out, m->buf_moe_accum, m->buf_moe_out, h);
                }
            }
            if (lb->mlp_post_norm) {
                cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_add_residual,
                                 m->buf_moe_out, lb->mlp_post_norm, m->buf_x, h, eps, post_mlp_scalar, 1u);
            } else {
                ck_add_scaled_residual<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                    m->buf_moe_out, m->buf_x, h, post_mlp_scalar);
            }
            return 0;
        } else {
            CgExtBatchAsyncState batch_st;
            int brc = cg_ext_moe_batch_begin_d2h(m, lb, n_raw, batch_size, &batch_st);
            if (brc < 0) return -1;
            if (brc > 0) {
                if (has_res_shared) {
                    cg_launch_resident_dense_mlp_to_buf(
                        m, lb, n_raw, n_wht, m->buf_moe_accum, batch_size, allow_w4_dp4a, 0, NULL);
                    dense_ran = 1;
                }
                int frc = cg_ext_moe_batch_finish_and_launch(
                    m, layer_idx, lb, n_raw, n_wht, batch_size, post_mlp_scalar, dense_ran, &batch_st, NULL);
                return (frc > 0) ? 0 : -1;
            }
        }
    }

    if (lb->has_dense_mlp && (lb->has_down_w || lb->dense_on_host != 0u) && l_inter > 0u) {
        dense_ran = 1;
        CgWeightSpec down_spec = lb->slot_specs[CG_SLOT_DOWN];
        uint32_t d_wht = cg_spec_uses_wht(down_spec) ? cg_adaptive_wht_block(l_inter, wht) : 1u;
        const float* g_ptr = m->buf_gate;
        const float* u_ptr = m->buf_up;
        uint32_t interleaved = 0u;
        int is_dense_staged = (lb->dense_on_host != 0u) ? 1 : 0;
        int s_gate = 0;
        int s_up = 1;
        int s_down = 0;
        if (!is_dense_staged && lb->gate_up_fused && m->buf_gate_up) {
            if (batch_size == 1u) {
                cg_launch_gemv_slot_ex(m, lb->gate_up_fused_spec, q8_ready, &ggml_q8_ready, n_raw, n_wht,
                                       lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u);
                g_ptr = m->buf_gate_up;
                u_ptr = m->buf_gate_up + l_inter;
            } else {
                cg_launch_gemm_batch_slot(m, lb->gate_up_fused_spec, n_raw, n_wht,
                                          lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u, batch_size);
                g_ptr = m->buf_gate_up;
                u_ptr = m->buf_gate_up;
                interleaved = l_inter;
            }
        } else {
            const uint8_t* gw = NULL; const void* gs_p = NULL;
            const uint8_t* uw = NULL; const void* us_p = NULL;
            if (is_dense_staged) {
                if (dense_pf && dense_pf->prefetched_layer == (int32_t)layer_idx) {
                    s_gate = dense_pf->prefetched_slot & 1;
                    dense_pf->prefetched_layer = -1;
                } else {
                    s_gate = dense_pf ? (dense_pf->next_free_slot & 1) : 0;
                    cg_dense_async_copy_slot(m, lb, 0 /*gate*/, s_gate);
                }
                s_up = 1 - s_gate;
                s_down = s_gate;
                if (m->copy_stream && m->dense_stage_ready[s_gate]) {
                    (void)cudaStreamWaitEvent(m->stream, m->dense_stage_ready[s_gate], 0);
                }
                cg_dense_async_copy_slot(m, lb, 1 /*up*/, s_up);
                gw = m->dense_stage_w[s_gate];
                gs_p = (lb->dense_host_bytes[1] > 0u) ? m->dense_stage_s[s_gate] : NULL;
            } else {
                gw = lb->gate_w;
                gs_p = lb->gate_s;
            }
            int ggml_q8_batch_ready = 0;
            if (batch_size == 1u) {
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], q8_ready, &ggml_q8_ready, n_raw, n_wht,
                                       gw, gs_p, NULL, m->buf_gate, l_inter, h, 0u);
            } else {
                cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_GATE], &ggml_q8_batch_ready, n_raw, n_wht,
                                             gw, gs_p, NULL, m->buf_gate, l_inter, h, 0u, batch_size);
            }
            if (is_dense_staged) {
                if (m->copy_stream && m->dense_stage_consumed[s_gate]) {
                    (void)cudaEventRecord(m->dense_stage_consumed[s_gate], m->stream);
                }
                if (m->copy_stream && m->dense_stage_ready[s_up]) {
                    (void)cudaStreamWaitEvent(m->stream, m->dense_stage_ready[s_up], 0);
                }
                cg_dense_async_copy_slot(m, lb, 2 /*down*/, s_down);
                uw = m->dense_stage_w[s_up];
                us_p = (lb->dense_host_bytes[3] > 0u) ? m->dense_stage_s[s_up] : NULL;
            } else {
                uw = lb->up_w;
                us_p = lb->up_s;
            }
            if (batch_size == 1u) {
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_UP], q8_ready, &ggml_q8_ready, n_raw, n_wht,
                                       uw, us_p, NULL, m->buf_up, l_inter, h, 0u);
            } else {
                cg_launch_gemm_batch_slot_ex(m, lb->slot_specs[CG_SLOT_UP], &ggml_q8_batch_ready, n_raw, n_wht,
                                             uw, us_p, NULL, m->buf_up, l_inter, h, 0u, batch_size);
            }
        }
        uint32_t down_is_w4 = (down_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
        int down_wht_q = (down_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || down_spec.mode == PRISM_METAL_QUANT_W8);
        int fused_act_q8 = (batch_size == 1u && allow_w4_dp4a && !interleaved && d_wht == 128u &&
                            down_wht_q && cg_can_dp4a(m, h, l_inter, down_is_w4));
        int fused_act_ggml_q8 = (!fused_act_q8 && batch_size == 1u && !interleaved && d_wht == 1u &&
                                 m->buf_xq && m->buf_q8_1_ds && l_inter <= m->buf_xq_cap &&
                                 cg_spec_uses_ggml_q8_1(down_spec, l_inter));
        if (fused_act_q8) {
            ck_act_mul_wht128_q8<<<l_inter / 128u, 32, 0, m->stream>>>(
                g_ptr, u_ptr, m->buf_xq, m->buf_xs, l_inter, c.act_kind, c.swiglu_limit);
        } else if (fused_act_ggml_q8) {
            uint32_t q_blocks = ((l_inter >> 5) + 3u) / 4u;
            cg_launch_pdl_ex(m, dim3(q_blocks), dim3(128u), ck_act_mul_q8_1,
                             g_ptr, u_ptr, m->buf_xq, m->buf_q8_1_ds, l_inter, c.act_kind, c.swiglu_limit);
        } else {
            cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, interleaved, batch_size, c.swiglu_limit);
        }
        if (is_dense_staged && m->copy_stream && m->dense_stage_consumed[s_up]) {
            (void)cudaEventRecord(m->dense_stage_consumed[s_up], m->stream);
        }
        const uint8_t* dw = NULL; const void* ds_p = NULL;
        if (is_dense_staged) {
            if (m->copy_stream && m->dense_stage_ready[s_down]) {
                (void)cudaStreamWaitEvent(m->stream, m->dense_stage_ready[s_down], 0);
            }
            uint32_t next_l = layer_idx + 1u;
            if (dense_pf && next_l < m->cfg.num_layers) {
                const CudaLayerState* nlb = &m->layers[next_l];
                if (nlb->has_dense_mlp && nlb->dense_on_host != 0u && nlb->inter_dim > 0u && !nlb->gate_up_fused) {
                    int s_next = s_up;
                    cg_dense_async_copy_slot(m, nlb, 0 /*gate*/, s_next);
                    dense_pf->prefetched_layer = (int32_t)next_l;
                    dense_pf->prefetched_slot = s_next;
                    dense_pf->next_free_slot = 1 - s_next;
                } else {
                    dense_pf->prefetched_layer = -1;
                    dense_pf->next_free_slot = s_up;
                }
            } else if (dense_pf) {
                dense_pf->prefetched_layer = -1;
                dense_pf->next_free_slot = s_up;
            }
            dw = m->dense_stage_w[s_down];
            ds_p = (lb->dense_host_bytes[5] > 0u) ? m->dense_stage_s[s_down] : NULL;
        } else {
            dw = lb->down_w;
            ds_p = lb->down_s;
        }
        if (!is_gemma4_moe && !has_sparse) {
            if (lb->mlp_post_norm) {
                if (fused_act_q8) {
                    cg_launch_gemv_prequant(m, dw, (const __half*)ds_p, NULL, m->buf_norm, h, l_inter, down_is_w4, 0u);
                } else if (fused_act_ggml_q8) {
                    int dq8 = 1;
                    cg_launch_gemv_spec_ex(m, down_spec, m->buf_act, dw, ds_p, NULL, m->buf_norm, h, l_inter, 0u, &dq8);
                } else {
                    cg_launch_gemm_batch_spec(m, down_spec, m->buf_act, dw, ds_p, NULL, m->buf_norm, h, l_inter, 0u, batch_size);
                }
                cg_launch_pdl_ex(m, dim3(batch_size), dim3(256u), ck_rmsnorm_add_residual,
                                 m->buf_norm, lb->mlp_post_norm, m->buf_x, h, eps, post_mlp_scalar, 1u);
            } else {
                if (fused_act_q8) {
                    cg_launch_gemv_prequant(m, dw, (const __half*)ds_p, NULL, m->buf_x, h, l_inter, down_is_w4, 1u);
                } else if (fused_act_ggml_q8) {
                    int dq8 = 1;
                    cg_launch_gemv_spec_ex(m, down_spec, m->buf_act, dw, ds_p, NULL, m->buf_x, h, l_inter, 1u, &dq8);
                } else {
                    cg_launch_gemm_batch_spec(m, down_spec, m->buf_act, dw, ds_p, NULL, m->buf_x, h, l_inter, 1u, batch_size);
                }
                if (post_mlp_scalar != 1.0f) {
                    cg_launch_pdl_ex(m, dim3(batch_size), dim3(256u), ck_rmsnorm_add_residual,
                                     m->buf_x, m->dummy_bias, m->buf_x, h, eps, post_mlp_scalar, 0u);
                }
            }
            if (is_dense_staged && m->copy_stream && m->dense_stage_consumed[s_down]) {
                (void)cudaEventRecord(m->dense_stage_consumed[s_down], m->stream);
            }
            return 0;
        }
        float* down_dst = has_sparse ? m->buf_moe_accum : m->buf_norm;
        if (fused_act_q8) {
            cg_launch_gemv_prequant(m, dw, (const __half*)ds_p, NULL, down_dst, h, l_inter, down_is_w4, 0u);
        } else if (fused_act_ggml_q8) {
            int dq8 = 1;
            cg_launch_gemv_spec_ex(m, down_spec, m->buf_act, dw, ds_p, NULL, down_dst, h, l_inter, 0u, &dq8);
        } else {
            cg_launch_gemm_batch_spec(m, down_spec, m->buf_act, dw, ds_p, NULL, down_dst, h, l_inter, 0u, batch_size);
        }
        if (is_dense_staged && m->copy_stream && m->dense_stage_consumed[s_down]) {
            (void)cudaEventRecord(m->dense_stage_consumed[s_down], m->stream);
        }
    }

    if (!is_gemma4_moe && !has_sparse) return 0;
    uint32_t ne = c.moe_num_experts;
    uint32_t tk = c.moe_top_k;
    uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
    int moe_wht = cg_spec_uses_wht(lb->moe_gu_spec);
    int async_fill = (batch_size == 1u) ? 1 : 0;

    if (lb->moe_external_tiered != 0u && batch_size >= 2u) {
        int brc = cg_exec_external_tiered_moe_batch(
            m, layer_idx, lb, n_raw, n_wht, batch_size, post_mlp_scalar, dense_ran);
        if (brc < 0) return -1;
        if (brc > 0) return 0;
    }

    if (lb->moe_external_tiered == 0u && batch_size >= 8u &&
        cg_encode_moe_batch_layer_major(m, lb, n_raw, n_wht, batch_size, h_wht, post_mlp_scalar, is_gemma4_moe, dense_ran)) {
        return 0;
    }

    for (uint32_t b = 0u; b < batch_size; ++b) {
        float* xb = m->buf_x + (size_t)b * h;
        if (is_gemma4_moe) {
            const float* db = m->buf_norm + (size_t)b * h;
            ck_gemma4_router_prep<<<1, 256, 0, m->stream>>>(xb, lb->moe_router_scale, m->buf_moe_router_in, h, eps);
            ck_gemv_f16_4w<<<(ne + 7u) / 8u, 128, 0, m->stream>>>(m->buf_moe_router_in, lb->moe_router_proj_f16, m->buf_moe_router_logits, ne, h);
            if (ne > 256u) {
                ck_gemma4_router_topk_large<<<1, 32, 0, m->stream>>>(m->buf_moe_router_logits, lb->moe_per_expert_scale, m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk);
            } else {
                ck_gemma4_router_topk<<<1, 32, 0, m->stream>>>(m->buf_moe_router_logits, lb->moe_per_expert_scale, m->buf_moe_top_idx, m->buf_moe_top_w, ne, tk);
            }
            int q8_exp = 0;
            if (allow_w4_dp4a && moe_wht && can_q8 && lb->moe_is_w4) {
                cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_wht128_q8,
                                 xb, lb->moe_pre_norm_2, m->buf_moe_h1, m->buf_xq, m->buf_xs, h, eps);
                q8_exp = 1;
            } else {
                cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_wht,
                                 xb, lb->moe_pre_norm_2, m->buf_moe_h1, h, eps, moe_wht ? h_wht : 1u);
            }
            cg_launch_moe_experts(m, lb, m->buf_moe_h1, m->buf_moe_out, q8_exp, async_fill, allow_w4_dp4a);
            ck_gemma4_moe_combine_residual<<<1, 256, 0, m->stream>>>(
                db, m->buf_moe_out, lb->moe_post_norm_1, lb->moe_post_norm_2, lb->mlp_post_norm,
                xb, h, eps, post_mlp_scalar);
        } else {
            const float* r_in = n_raw + (size_t)b * h;
            const float* exp_in = (moe_wht ? n_wht : n_raw) + (size_t)b * h;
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
                        m, layer_idx, lb, exp_in, m->buf_moe_out, (batch_size == 1u) ? r_in : NULL) != 0) {
                    return -1;
                }
            } else {
                int use_exp_q8 = (batch_size == 1u && allow_w4_dp4a && !dense_ran && q8_ready && moe_wht) ? 1 : 0;
                cg_launch_moe_experts(m, lb, exp_in, m->buf_moe_out, use_exp_q8, async_fill, allow_w4_dp4a);
            }
            if (dense_ran) {
                if (lb->q4_shared_expert_gate) {
                    ck_gated_shared_expert_add_f32<<<1, 256, 0, m->stream>>>(
                        r_in, lb->q4_shared_expert_gate, m->buf_moe_accum + (size_t)b * h, m->buf_moe_out, h);
                } else {
                    ck_vec_add_f32<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                        m->buf_moe_out, m->buf_moe_accum + (size_t)b * h, m->buf_moe_out, h);
                }
            }
            if (lb->mlp_post_norm) {
                cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_add_residual,
                                 m->buf_moe_out, lb->mlp_post_norm, xb, h, eps, post_mlp_scalar, 1u);
            } else {
                ck_add_scaled_residual<<<(h + 255u) / 256u, 256, 0, m->stream>>>(
                    m->buf_moe_out, xb, h, post_mlp_scalar);
            }
        }
    }
    return 0;
}

static inline const float* cg_ple_wht_in(
    CudaGraphModel* m, CgWeightSpec spec, uint32_t n_el, uint32_t h_wht
) {
    if (!cg_spec_uses_wht(spec)) return m->buf_x;
    if (h_wht > 1u) {
        uint32_t tg = (h_wht == 64u) ? 64u : 32u;
        ck_copy_wht<<<n_el / h_wht, tg, 0, m->stream>>>(m->buf_x, m->buf_norm, n_el, h_wht);
    } else {
        ck_copy_wht<<<(n_el + 255u) / 256u, 256, 0, m->stream>>>(m->buf_x, m->buf_norm, n_el, 1u);
    }
    return m->buf_norm;
}

static int cg_encode_std_embed_step(
    CudaGraphModel* m,
    uint32_t token_id,
    const float* custom_embed_host,
    const uint32_t* step_params
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (custom_embed_host) {
        if (cudaMemcpyAsync(m->buf_x, custom_embed_host, (size_t)h * sizeof(float),
                            cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
            return -1;
        }
    } else {
        if (cg_launch_embed_single(m, m->buf_x, token_id, step_params, 1u, emb_scale) != 0) {
            return -1;
        }
    }

    if (c.ple_dim > 0u) {
        if (!m->ple_model_proj_w || (cg_spec_has_scales(m->ple_model_proj_spec) && !m->ple_model_proj_s) || !m->ple_proj_norm ||
            !m->buf_ple_tok || !m->buf_ple_proj || !m->buf_ple_ctx || !m->buf_ple_gate || !m->buf_ple_act) {
            return -1;
        }
        uint32_t pd = c.ple_dim;
        if (m->d_ple_table != NULL && custom_embed_host == NULL) {
            uint32_t row_elems = c.num_layers * pd;
            ck_ple_table_lookup<<<dim3((row_elems + 255u) / 256u, 1u), 32, 0, m->stream>>>(
                m->d_ple_table, NULL, token_id, step_params, m->buf_ple_tok,
                m->ple_table_abi_kind, m->ple_table_num_rows, row_elems,
                m->ple_table_row_bytes, m->ple_table_embed_scale, 1u);
        }
        const float* pm_in = cg_ple_wht_in(m, m->ple_model_proj_spec, h, cg_adaptive_wht_block(h, wht));
        cg_launch_gemv_spec(m, m->ple_model_proj_spec, pm_in, m->ple_model_proj_w, m->ple_model_proj_s, NULL,
                            m->buf_ple_proj, c.num_layers * pd, h, 0u);
        ck_ple_combine_norm<<<c.num_layers, 256, 0, m->stream>>>(
            m->buf_ple_proj, m->buf_ple_tok, m->ple_proj_norm, m->buf_ple_ctx, pd, c.rms_norm_eps);
    }
    return 0;
}

static int cg_encode_std_layer(
    CudaGraphModel* m,
    uint32_t l,
    uint32_t pos,
    const uint32_t* step_params,
    uint32_t fixed_splits,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1,
    CgDensePrefetchState* dense_pf = NULL
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t h_wht = cg_adaptive_wht_block(h, wht);
    CudaLayerState* lb = &m->layers[l];
    {
        int is_gdn = (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN);
        int is_kv_shared = (!is_gdn && lb->kv_source_layer >= 0);
        int attn_raw = 0, attn_wht = 0, q8_ready = 0, ggml_q8_ready = 0;
        const float* a_raw = NULL;
        const float* a_wht = NULL;
        cg_layer_attn_norm_needs(lb, is_kv_shared, &attn_raw, &attn_wht);
        int can_q8 = (!is_gdn && h_wht == 128u && c.group_size == 64u && m->buf_xq && h <= m->buf_xq_cap && (h & 255u) == 0u);
        int can_ggml_q8 = is_gdn
            ? ((lb->gdn_in_fused && m->buf_gdn_in)
               ? cg_spec_uses_ggml_q8_1(lb->gdn_in_fused_spec, h)
               : (cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_GDN_QKV], h) ||
                  cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_GDN_Z], h) ||
                  cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_GDN_A], h) ||
                  cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_GDN_B], h)))
            : ((!is_kv_shared && lb->qkv_fused && m->buf_qkv_all)
               ? cg_spec_uses_ggml_q8_1(lb->qkv_fused_spec, h)
               : (cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_Q], h) ||
                  (!is_kv_shared && (cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_K], h) ||
                                     cg_spec_uses_ggml_q8_1(lb->slot_specs[CG_SLOT_V], h)))));
        cg_prep_norm_inputs_ex(m, m->buf_x, lb->input_norm, h, h_wht, 1u, attn_raw, attn_wht, can_q8, can_ggml_q8, &a_raw, &a_wht, &q8_ready, &ggml_q8_ready);

        if (is_gdn) {
            cg_encode_gdn_layer(m, lb, a_raw, a_wht, m->buf_x, pos, 1u, 1u, step_params, ggml_q8_ready);
        } else {
            uint32_t l_kv_heads = lb->num_kv_heads;
            uint32_t l_head_dim = lb->head_dim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            float* q_buf = m->buf_q;
            float* k_buf = m->buf_k;
            const float* v_buf = m->buf_v;
            uint32_t q_stride = 0u, kv_stride = 0u;

            if (!is_kv_shared && lb->qkv_fused && m->buf_qkv_all) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                cg_launch_gemv_slot_ex(m, lb->qkv_fused_spec, q8_ready, &ggml_q8_ready, a_raw, a_wht,
                                       lb->qkv_w, lb->qkv_s, lb->qkv_b, m->buf_qkv_all, total_qkv, h, 0u);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, 1), 256, 0, m->stream>>>(
                        m->buf_qkv_all, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, total_qkv, 1u);
                } else {
                    q_buf = m->buf_qkv_all;
                    q_stride = total_qkv;
                }
                k_buf = m->buf_qkv_all + q_out_dim;
                v_buf = m->buf_qkv_all + q_out_dim + kv_dim;
                kv_stride = total_qkv;
            } else {
                float* q_dst = c.attn_output_gate ? m->buf_q_raw : m->buf_q;
                cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_Q], q8_ready, &ggml_q8_ready, a_raw, a_wht,
                                       lb->q_w, lb->q_s, lb->q_b, q_dst, q_out_dim, h, 0u);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, 1), 256, 0, m->stream>>>(
                        m->buf_q_raw, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, 0u, 1u);
                }
                if (!is_kv_shared) {
                    cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_K], q8_ready, &ggml_q8_ready, a_raw, a_wht,
                                           lb->k_w, lb->k_s, lb->k_b, m->buf_k, kv_dim, h, 0u);
                    cg_launch_gemv_slot_ex(m, lb->slot_specs[CG_SLOT_V], q8_ready, &ggml_q8_ready, a_raw, a_wht,
                                           lb->v_w, lb->v_s, lb->v_b, m->buf_v, kv_dim, h, 0u);
                }
            }

            CudaLayerState* kv_lb = is_kv_shared ? &m->layers[lb->kv_source_layer] : lb;
            uint32_t qk_flags = cg_prep_qk_norm_flags(
                m, lb, is_kv_shared, q_buf, k_buf, q_dim, kv_dim, q_stride, kv_stride, 1u);
            uint32_t rope_heads = is_kv_shared ? c.num_q_heads : (c.num_q_heads + l_kv_heads);
            const float* rope_tbl = NULL;
            float rope_factor = 1.0f;
            cg_layer_rope_params(m, lb, &rope_tbl, &rope_factor);
            ck_rope_kv_append<<<dim3(rope_heads, 1), 32, 0, m->stream>>>(
                q_buf, k_buf, v_buf, lb->q_norm, lb->k_norm,
                kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale, NULL, step_params,
                rope_tbl, c.rope_inv_freq_len, rope_factor, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1,
                c.num_q_heads, l_kv_heads, l_head_dim, lb->partial_rotary_dim, pos, lb->rope_theta,
                c.rms_norm_eps, qk_flags, q_stride, kv_stride, 0u, kv_lb->kv_cap, lb->sliding_window,
                m->kv_cache_dtype, m->active_kv_slot);

            if (lb->has_qsa) {
                if (cg_qsa_encode_attention(m, lb, kv_lb, a_raw, a_wht, q_buf, q_stride, pos, 1u, step_params, fixed_splits) != 0) {
                    return -1;
                }
            } else {
                uint32_t seq_len = pos + 1u;
                uint32_t eff_len = (lb->sliding_window > 0u && seq_len > lb->sliding_window) ? lb->sliding_window : seq_len;
                uint32_t splits = fixed_splits ? fixed_splits
                    : ((eff_len >= 16384u) ? 64u : ((eff_len >= 4096u) ? 32u : ((eff_len >= 1024u) ? 16u : ((eff_len >= 256u) ? 8u : 1u))));
                float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
                uint32_t heads_per_kv = (l_kv_heads > 0u) ? (c.num_q_heads / l_kv_heads) : 1u;
                if (heads_per_kv > 1u && heads_per_kv <= 16u && (c.num_q_heads % l_kv_heads) == 0u) {
                    ck_flash_decode_split_gqa<<<dim3(l_kv_heads, splits), dim3(32u, heads_per_kv), 0, m->stream>>>(
                        q_buf, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, step_params,
                        c.num_q_heads, l_kv_heads, l_head_dim, seq_len, lb->sliding_window,
                        attn_scale, c.attn_logit_softcap, q_stride, kv_lb->kv_cap, splits,
                        m->kv_cache_dtype, m->active_kv_slot);
                } else {
                    ck_flash_decode_split<<<dim3(c.num_q_heads, splits), 32, 0, m->stream>>>(
                        q_buf, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, step_params,
                        c.num_q_heads, l_kv_heads, l_head_dim, seq_len, lb->sliding_window,
                        attn_scale, c.attn_logit_softcap, q_stride, kv_lb->kv_cap, splits,
                        m->kv_cache_dtype, m->active_kv_slot);
                }
                if (lb->attn_sinks) {
                    ck_flash_decode_reduce_sinks<<<c.num_q_heads, 32, 0, m->stream>>>(
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, lb->attn_sinks, m->buf_attn,
                        c.num_q_heads, l_head_dim, splits);
                } else {
                    ck_flash_decode_reduce<<<c.num_q_heads, 32, 0, m->stream>>>(
                        m->buf_flash_o, m->buf_flash_m, m->buf_flash_l, m->buf_attn,
                        c.num_q_heads, l_head_dim, splits);
                }
            }

            uint32_t o_blk = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_O]) ? cg_adaptive_wht_block(q_dim, wht) : 1u;
            if (c.attn_output_gate) {
                uint32_t fused_wht = (o_blk == 128u && (q_dim & 127u) == 0u) ? 128u : 1u;
                if (fused_wht == 128u) {
                    ck_mul_sigmoid_wht<<<q_dim / 128u, 32, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, q_dim, 128u);
                } else {
                    ck_mul_sigmoid_wht<<<(q_dim + 255u) / 256u, 256, 0, m->stream>>>(m->buf_attn, m->buf_attn_gate, q_dim, 1u);
                    cg_launch_wht_inplace(m, m->buf_attn, q_dim, o_blk);
                }
            } else {
                cg_launch_wht_inplace(m, m->buf_attn, q_dim, o_blk);
            }

            if (lb->attn_post_norm) {
                cg_launch_gemv_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_norm, h, q_dim, 0u);
                cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_add_residual,
                                 m->buf_norm, lb->attn_post_norm, m->buf_x, h, c.rms_norm_eps, 1.0f, 1u);
            } else {
                cg_launch_gemv_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_x, h, q_dim, 1u);
            }
        }

        int has_layer_ple = (lb->has_ple_weights && c.ple_dim > 0u);
        float pre_ple_scalar = has_layer_ple ? 1.0f : lb->layer_scalar;
        if (cg_encode_mlp_and_moe(m, l, 1u, h_wht, pre_ple_scalar, 1, dense_pf) != 0) {
            return -1;
        }

        if (has_layer_ple) {
            if (!lb->has_ple_weights || (cg_spec_has_scales(lb->ple_proj_spec) && !lb->ple_proj_s) || !lb->ple_post_norm ||
                !m->buf_ple_ctx || !m->buf_ple_gate || !m->buf_ple_act) {
                return -1;
            }
            uint32_t pd = c.ple_dim;
            const float* pg_in = cg_ple_wht_in(m, lb->ple_gate_spec, h, h_wht);
            cg_launch_gemv_spec(m, lb->ple_gate_spec, pg_in, lb->ple_gate_w, lb->ple_gate_s, NULL, m->buf_ple_gate, pd, h, 0u);
            int proj_uses_wht = cg_spec_uses_wht(lb->ple_proj_spec);
            uint32_t p_wht = proj_uses_wht ? cg_adaptive_wht_block(pd, wht) : 1u;
            int fused_ple_q8 = (proj_uses_wht && p_wht == 128u && cg_can_dp4a(m, h, pd, lb->ple_proj_w4));
            int fused_ple_ggml_q8 = (!fused_ple_q8 && !proj_uses_wht && p_wht == 1u &&
                                     m->buf_xq && m->buf_q8_1_ds && pd <= m->buf_xq_cap &&
                                     cg_spec_uses_ggml_q8_1(lb->ple_proj_spec, pd));
            int fused_ple_f32 = (!fused_ple_q8 && !fused_ple_ggml_q8 && !proj_uses_wht && p_wht == 1u &&
                                 pd > 0u && pd <= 256u &&
                                 lb->ple_proj_spec.mode == PRISM_METAL_QUANT_GGML &&
                                 lb->ple_proj_spec.ggml_kind == CG_GGML_F32);
            uint32_t ple_act_kind = (c.act_kind == CG_ACT_GPT_OSS_SWIGLU) ? PRISM_METAL_ACT_SWIGLU : c.act_kind;
            if (fused_ple_q8) {
                ck_act_mul_wht128_q8<<<pd / 128u, 32, 0, m->stream>>>(m->buf_ple_gate, m->buf_ple_ctx + (size_t)l * pd, m->buf_xq, m->buf_xs, pd, ple_act_kind, 0.0f);
                cg_launch_gemv_prequant(m, lb->ple_proj_w, (const __half*)lb->ple_proj_s, NULL, m->buf_norm, h, pd, lb->ple_proj_w4, 0u);
            } else if (fused_ple_f32) {
                size_t rb_ple = cg_ggml_row_bytes(CG_GGML_F32, pd);
                cg_launch_pdl_ex(m, dim3((h + 7u) / 8u), dim3(128u), ck_ple_act_mul_gemv_f32_2r,
                                 m->buf_ple_gate, m->buf_ple_ctx + (size_t)l * pd,
                                 lb->ple_proj_w, m->buf_norm, h, pd, rb_ple, ple_act_kind);
            } else if (fused_ple_ggml_q8) {
                uint32_t q_blocks = ((pd >> 5) + 3u) / 4u;
                cg_launch_pdl_ex(m, dim3(q_blocks), dim3(128u), ck_act_mul_q8_1,
                                 m->buf_ple_gate, m->buf_ple_ctx + (size_t)l * pd, m->buf_xq, m->buf_q8_1_ds, pd, ple_act_kind, 0.0f);
                int pq8 = 1;
                cg_launch_gemv_spec_ex(m, lb->ple_proj_spec, m->buf_ple_act, lb->ple_proj_w, lb->ple_proj_s, NULL, m->buf_norm, h, pd, 0u, &pq8);
            } else {
                if (p_wht == 128u && (pd & 127u) == 0u) {
                    ck_act_mul_wht<<<pd / 128u, 32, 0, m->stream>>>(m->buf_ple_gate, m->buf_ple_ctx + (size_t)l * pd, m->buf_ple_act, pd, 128u, ple_act_kind, 0u, 0.0f);
                } else if (p_wht > 1u && (pd % p_wht) == 0u) {
                    ck_act_mul_wht<<<pd / p_wht, p_wht >= 64u ? 64u : 32u, 0, m->stream>>>(m->buf_ple_gate, m->buf_ple_ctx + (size_t)l * pd, m->buf_ple_act, pd, p_wht, ple_act_kind, 0u, 0.0f);
                } else {
                    ck_act_mul_wht<<<(pd + 255u) / 256u, 256, 0, m->stream>>>(m->buf_ple_gate, m->buf_ple_ctx + (size_t)l * pd, m->buf_ple_act, pd, 1u, ple_act_kind, 0u, 0.0f);
                }
                cg_launch_gemv_spec(m, lb->ple_proj_spec, m->buf_ple_act, lb->ple_proj_w, lb->ple_proj_s, NULL, m->buf_norm, h, pd, 0u);
            }
            cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_add_residual,
                             m->buf_norm, lb->ple_post_norm, m->buf_x, h, c.rms_norm_eps, lb->layer_scalar, 1u);
        }
    }
    return 0;
}

static void cg_encode_std_head_step(CudaGraphModel* m, int compute_logits, int compute_argmax) {
    if (!compute_logits && !compute_argmax) return;
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t lm_wht = (cg_has_separate_lm_head(m) && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, wht) : 1u;
    int lm_ggml_q8 = (lm_wht == 1u && cg_has_separate_lm_head(m) &&
                      m->buf_xq && m->buf_q8_1_ds && h <= m->buf_xq_cap && (h & 31u) == 0u &&
                      cg_spec_uses_ggml_q8_1(m->lm_head_spec, h));
    if (lm_ggml_q8) {
        cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_q8_1,
                         m->buf_x, m->final_norm, m->buf_norm, m->buf_xq, m->buf_q8_1_ds, h, c.rms_norm_eps);
        cg_launch_lm_head_single_ex(m, 1);
    } else {
        cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_wht, m->buf_x, m->final_norm, m->buf_norm, h, c.rms_norm_eps, lm_wht);
        cg_launch_lm_head_single(m);
    }
    if (c.final_logit_softcap > 0.0f) {
        ck_softcap_f32<<<(c.vocab_size + 255u) / 256u, 256, 0, m->stream>>>(m->buf_logits, c.vocab_size, c.final_logit_softcap);
    }
    if (compute_argmax) {
        cg_launch_argmax(m, c.vocab_size);
    }
}

static int cg_encode_single_token_ex(
    CudaGraphModel* m,
    uint32_t token_id,
    const float* custom_embed_host,
    uint32_t pos,
    int compute_logits,
    int compute_argmax,
    const uint32_t* step_params,
    uint32_t fixed_splits,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    if (m->cfg.qwen4_hc_count > 0u) {
        if (!m->q4_attached) return -1;
        return cg_encode_qwen4_single_token(
            m, token_id, custom_embed_host, pos, compute_logits, compute_argmax, step_params, fixed_splits,
            mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1);
    }
    if (cg_encode_std_embed_step(m, token_id, custom_embed_host, step_params) != 0) {
        return -1;
    }
    CgDensePrefetchState dense_pf = { -1, 0, 0 };
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        cg_lookahead_handoff_to_layer(m, l);
        cg_dense_prefetch_before_attn(m, l, &dense_pf);
        if (cg_encode_std_layer(m, l, pos, step_params, fixed_splits,
                                mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1, &dense_pf) != 0) {
            return -1;
        }
    }
    cg_encode_std_head_step(m, compute_logits, compute_argmax);
    return 0;
}

static int cg_encode_single_layer_dispatch(
    CudaGraphModel* m,
    uint32_t l,
    uint32_t pos,
    const uint32_t* step_params,
    uint32_t fixed_splits,
    CgDensePrefetchState* dense_pf = NULL
) {
    if (m->cfg.qwen4_hc_count > 0u) {
        return cg_encode_qwen4_layer(m, l, pos, step_params, fixed_splits, pos, pos, pos, 0u, 0u);
    }
    return cg_encode_std_layer(m, l, pos, step_params, fixed_splits, pos, pos, pos, 0u, 0u, dense_pf);
}

static int cg_encode_segment(
    CudaGraphModel* m,
    const CgGraphSegment* seg,
    const uint32_t* step_params,
    uint32_t fixed_splits,
    int compute_logits,
    int compute_argmax
) {
    int is_q4 = (m->cfg.qwen4_hc_count > 0u) ? 1 : 0;
    if (seg->includes_embed) {
        int rc = is_q4
            ? cg_encode_qwen4_embed_step(m, 0u, NULL, step_params)
            : cg_encode_std_embed_step(m, 0u, NULL, step_params);
        if (rc != 0) return rc;
    }
    for (uint32_t l = seg->start_layer; l < seg->end_layer; ++l) {
        if (m->layers[l].moe_on_host != 0u || m->layers[l].has_qsa != 0u || m->layers[l].dense_on_host != 0u) {
            return -1;
        }
        int rc = is_q4
            ? cg_encode_qwen4_layer(m, l, 0u, step_params, fixed_splits, 0u, 0u, 0u, 0u, 0u)
            : cg_encode_std_layer(m, l, 0u, step_params, fixed_splits, 0u, 0u, 0u, 0u, 0u);
        if (rc != 0) return rc;
    }
    if (seg->includes_head) {
        if (is_q4) {
            cg_encode_qwen4_head_step(m, compute_logits, compute_argmax);
        } else {
            cg_encode_std_head_step(m, compute_logits, compute_argmax);
        }
    }
    return 0;
}

static int cg_build_graph_segments(CudaGraphModel* m) {
    uint32_t nl = m->cfg.num_layers;
    free(m->segments);
    m->segments = (CgGraphSegment*)calloc((size_t)(nl + 2u), sizeof(CgGraphSegment));
    if (!m->segments) return 0;
    m->num_segments = 0u;
    m->has_host_moe_layers = 0;

    uint32_t cur_start = 0u;
    int first_seg = 1;
    int has_eager_layers = 0;
    for (uint32_t l = 0u; l < nl; ++l) {
        if (m->layers[l].moe_on_host != 0u) {
            m->has_host_moe_layers = 1;
        }
        if (m->layers[l].moe_on_host != 0u || m->layers[l].has_qsa != 0u || m->layers[l].dense_on_host != 0u) {
            has_eager_layers = 1;
            if (l > cur_start || first_seg) {
                CgGraphSegment* seg = &m->segments[m->num_segments++];
                seg->start_layer = cur_start;
                seg->end_layer = l;
                seg->includes_embed = first_seg ? 1 : 0;
                seg->includes_head = 0;
                first_seg = 0;
            }
            cur_start = l + 1u;
        }
    }
    if (cur_start < nl || first_seg || has_eager_layers) {
        CgGraphSegment* seg = &m->segments[m->num_segments++];
        seg->start_layer = cur_start;
        seg->end_layer = nl;
        seg->includes_embed = first_seg ? 1 : 0;
        seg->includes_head = 1;
    }
    return 1;
}

static int cg_exec_or_capture_segment(
    CudaGraphModel* m,
    CgGraphSegment* seg,
    int gslot,
    uint32_t gsplits,
    int compute_logits,
    int compute_argmax
) {
    cudaError_t err = cudaSuccess;
    if (!seg->exec[gslot] && !seg->capture_disabled[gslot]) {
        cudaGraph_t graph = NULL;
        int enc_rc = 0;
        m->capturing_graph = 1;
        err = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
        if (err == cudaSuccess) {
            enc_rc = cg_encode_segment(m, seg, m->d_step_params, gsplits, compute_logits, compute_argmax);
            err = cudaStreamEndCapture(m->stream, &graph);
            m->capturing_graph = 0;
            if (enc_rc != 0) {
                if (graph) cudaGraphDestroy(graph);
                seg->capture_disabled[gslot] = 1;
                return -1;
            }
            if (err == cudaSuccess && graph) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                err = cudaGraphInstantiate(&seg->exec[gslot], graph, 0);
#else
                err = cudaGraphInstantiate(&seg->exec[gslot], graph, NULL, NULL, 0);
#endif
                cudaGraphDestroy(graph);
            }
        } else {
            m->capturing_graph = 0;
        }
        if (err != cudaSuccess) {
            seg->capture_disabled[gslot] = 1;
            (void)cudaGetLastError();
        }
    }
    if (seg->exec[gslot]) {
        return (cudaGraphLaunch(seg->exec[gslot], m->stream) == cudaSuccess) ? 0 : -1;
    }
    return cg_encode_segment(m, seg, m->d_step_params, gsplits, compute_logits, compute_argmax);
}

static int cg_encode_single_token(
    CudaGraphModel* m,
    uint32_t token_id,
    uint32_t pos,
    int compute_logits,
    int compute_argmax,
    const uint32_t* step_params,
    uint32_t fixed_splits
) {
    return cg_encode_single_token_ex(m, token_id, NULL, pos, compute_logits, compute_argmax, step_params, fixed_splits, pos, pos, pos, 0u, 0u);
}

static int cg_encode_ple_prefill_embed(
    CudaGraphModel* m,
    const float* ple_tok_batch,
    uint32_t batch_size,
    uint32_t h_wht,
    const uint32_t* d_tok_ids = NULL,
    int skip_tok_load = 0
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size, pd = c.ple_dim;
    if (!m->ple_model_proj_w || (cg_spec_has_scales(m->ple_model_proj_spec) && !m->ple_model_proj_s) || !m->ple_proj_norm) {
        return -1;
    }
    if (!skip_tok_load) {
        if (ple_tok_batch != NULL) {
            if (!cg_ple_embed_upload(&m->ple_batch, m->stream, m->ple_model_proj_w, m->ple_model_proj_spec,
                                     m->ple_model_proj_s, m->ple_proj_norm, ple_tok_batch, batch_size, c.num_layers, pd)) {
                return -1;
            }
        } else if (m->d_ple_table != NULL && d_tok_ids != NULL) {
            if (!m->capturing_graph) {
                uint32_t prev_cap = m->ple_batch.cap;
                if (!cg_ple_batch_ensure(&m->ple_batch, m->stream, batch_size, c.num_layers, pd)) {
                    return -1;
                }
                if (m->ple_batch.cap != prev_cap) {
                    cg_invalidate_batch_graphs(m);
                    cg_invalidate_varlen_graphs(m);
                }
            } else if (m->ple_batch.cap < batch_size || !m->ple_batch.d_tok || !m->ple_batch.d_proj || !m->ple_batch.d_ctx) {
                return -1;
            }
            uint32_t row_elems = c.num_layers * pd;
            ck_ple_table_lookup<<<dim3((row_elems + 255u) / 256u, batch_size), 32, 0, m->stream>>>(
                m->d_ple_table, d_tok_ids, 0u, NULL, m->ple_batch.d_tok,
                m->ple_table_abi_kind, m->ple_table_num_rows, row_elems,
                m->ple_table_row_bytes, m->ple_table_embed_scale, batch_size);
        } else {
            return -1;
        }
    } else if (m->ple_batch.cap < batch_size || !m->ple_batch.d_tok || !m->ple_batch.d_proj || !m->ple_batch.d_ctx) {
        return -1;
    }
    const float* pm_in = cg_ple_wht_in(m, m->ple_model_proj_spec, batch_size * h, h_wht);
    cg_launch_gemm_batch_spec(m, m->ple_model_proj_spec, pm_in, m->ple_model_proj_w, m->ple_model_proj_s,
                              NULL, m->ple_batch.d_proj, c.num_layers * pd, h, 0u, batch_size);
    ck_ple_combine_norm<<<batch_size * c.num_layers, 256, 0, m->stream>>>(
        m->ple_batch.d_proj, m->ple_batch.d_tok, m->ple_proj_norm, m->ple_batch.d_ctx, pd, c.rms_norm_eps);
    return 0;
}

static int cg_encode_ple_layer_batch(
    CudaGraphModel* m, const CudaLayerState* lb, uint32_t l, uint32_t batch_size, uint32_t h_wht
) {
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size, pd = c.ple_dim;
    if (!lb->has_ple_weights || !cg_ple_layer_ready(&m->ple_batch, lb->ple_proj_w, lb->ple_proj_spec, lb->ple_proj_s, lb->ple_post_norm)) {
        return -1;
    }
    const float* pg_in = cg_ple_wht_in(m, lb->ple_gate_spec, batch_size * h, h_wht);
    cg_launch_gemm_batch_spec(m, lb->ple_gate_spec, pg_in, lb->ple_gate_w, lb->ple_gate_s, NULL, m->ple_batch.d_gate, pd, h, 0u, batch_size);
    uint32_t p_wht = cg_spec_uses_wht(lb->ple_proj_spec) ? cg_adaptive_wht_block(pd, c.wht_block_size) : 1u;
    uint32_t ple_act_kind = (c.act_kind == CG_ACT_GPT_OSS_SWIGLU) ? PRISM_METAL_ACT_SWIGLU : c.act_kind;
    cg_launch_ple_gate_act(m->stream, m->ple_batch.d_gate, m->ple_batch.d_ctx, m->ple_batch.d_act, pd, c.num_layers, l, batch_size, p_wht, ple_act_kind);
    cg_launch_gemm_batch_spec(m, lb->ple_proj_spec, m->ple_batch.d_act, lb->ple_proj_w, lb->ple_proj_s, NULL, m->buf_norm, h, pd, 0u, batch_size);
    ck_rmsnorm_add_residual<<<batch_size, 256, 0, m->stream>>>(m->buf_norm, lb->ple_post_norm, m->buf_x, h, c.rms_norm_eps, lb->layer_scalar, 1u);
    return 0;
}

static int cg_ensure_q4_ple_batch_buffers(CudaGraphModel* m, uint32_t batch_size) {
    if (!m || batch_size == 0u || m->q4_ple_embed_dim == 0u) return 0;
    if (m->q4_ple_batch_cap >= batch_size &&
        m->buf_q4_ple_embed_batch && m->buf_q4_ple_wht_batch &&
        m->buf_q4_ple_key_batch && m->buf_q4_ple_val_batch) {
        return 1;
    }
    uint32_t cap = (batch_size > m->q4_ple_batch_cap) ? batch_size : m->q4_ple_batch_cap;
    if (cap < CUDA_GRAPH_PREFILL_CHUNK) cap = CUDA_GRAPH_PREFILL_CHUNK;
    uint32_t ed = m->q4_ple_embed_dim;
    uint32_t h = m->cfg.hidden_size;
    uint32_t hc = m->cfg.qwen4_hc_count;
    float* n_emb = (float*)cg_alloc_zero((size_t)cap * ed * sizeof(float));
    float* n_wht = (float*)cg_alloc_zero((size_t)cap * ed * sizeof(float));
    float* n_key = (float*)cg_alloc_zero((size_t)cap * hc * h * sizeof(float));
    float* n_val = (float*)cg_alloc_zero((size_t)cap * h * sizeof(float));
    if (!n_emb || !n_wht || !n_key || !n_val) {
        cudaFree(n_emb); cudaFree(n_wht); cudaFree(n_key); cudaFree(n_val);
        return 0;
    }
    cudaFree(m->buf_q4_ple_embed_batch);
    cudaFree(m->buf_q4_ple_wht_batch);
    cudaFree(m->buf_q4_ple_key_batch);
    cudaFree(m->buf_q4_ple_val_batch);
    m->buf_q4_ple_embed_batch = n_emb;
    m->buf_q4_ple_wht_batch = n_wht;
    m->buf_q4_ple_key_batch = n_key;
    m->buf_q4_ple_val_batch = n_val;
    m->q4_ple_batch_cap = cap;
    return 1;
}

static int cg_encode_qwen4_prefill_chunk(
    CudaGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t start_pos,
    int compute_last_logits,
    int compute_last_argmax,
    const float* q4_ple_batch
) {
    if (!m || !token_ids || batch_size == 0u || batch_size > CUDA_GRAPH_PREFILL_CHUNK || !m->q4_attached) {
        return -1;
    }
    int has_q4_ple = (m->q4_ple_layer_idx >= 0 && m->q4_ple_key_w != NULL && m->q4_ple_val_w != NULL);
    if (batch_size > 1u && has_q4_ple && q4_ple_batch == NULL) {
        return -1;
    }
    if (!cg_ensure_q4_batch_buffers(m, batch_size)) {
        return -1;
    }
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t wht = c.wht_block_size;
    uint32_t h_wht = cg_adaptive_wht_block(h, wht);
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (cudaMemcpyAsync(m->buf_tok_ids, token_ids, (size_t)batch_size * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
        return -1;
    }
    if (cg_launch_embed_batch(m, m->buf_tok_ids, m->buf_q4_hc_streams, batch_size, hc, emb_scale) != 0) {
        return -1;
    }

    int hc_pre_normed = 0;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (m->q4_ple_layer_idx == (int32_t)l && m->q4_ple_key_w && m->q4_ple_val_w) {
            uint32_t ed = m->q4_ple_embed_dim;
            uint32_t e_wht = cg_adaptive_wht_block(ed, wht);
            const float* key_base = m->buf_q4_ple_key;
            const float* val_base = m->buf_q4_ple_val;
            size_t key_stride = 0u;
            size_t val_stride = 0u;
            if (q4_ple_batch != NULL) {
                if (!cg_ensure_q4_ple_batch_buffers(m, batch_size)) {
                    return -1;
                }
                if (cudaMemcpyAsync(m->buf_q4_ple_embed_batch, q4_ple_batch,
                                    (size_t)batch_size * ed * sizeof(float),
                                    cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
                    return -1;
                }
                const float* ple_proj_in = m->buf_q4_ple_embed_batch;
                if (e_wht > 1u) {
                    uint32_t tg = (e_wht == 128u) ? 32u : ((e_wht >= 64u) ? 64u : 32u);
                    for (uint32_t t = 0u; t < batch_size; ++t) {
                        ck_copy_wht<<<ed / e_wht, tg, 0, m->stream>>>(
                            m->buf_q4_ple_embed_batch + (size_t)t * ed,
                            m->buf_q4_ple_wht_batch + (size_t)t * ed,
                            ed, e_wht);
                    }
                    ple_proj_in = m->buf_q4_ple_wht_batch;
                }
                cg_launch_gemm_batch(m, ple_proj_in, m->q4_ple_key_w, m->q4_ple_key_s, NULL,
                                     m->buf_q4_ple_key_batch, hc * h, ed, m->q4_ple_key_w4, 0u, batch_size);
                cg_launch_gemm_batch(m, ple_proj_in, m->q4_ple_val_w, m->q4_ple_val_s, NULL,
                                     m->buf_q4_ple_val_batch, h, ed, m->q4_ple_val_w4, 0u, batch_size);
                key_base = m->buf_q4_ple_key_batch;
                val_base = m->buf_q4_ple_val_batch;
                key_stride = (size_t)hc * h;
                val_stride = (size_t)h;
            } else {
                if (e_wht > 1u) {
                    uint32_t tg = (e_wht == 128u) ? 32u : ((e_wht >= 64u) ? 64u : 32u);
                    ck_copy_wht<<<ed / e_wht, tg, 0, m->stream>>>(m->buf_q4_ple_embed, m->buf_moe_router_in, ed, e_wht);
                } else {
                    ck_copy_wht<<<(ed + 255u) / 256u, 256, 0, m->stream>>>(m->buf_q4_ple_embed, m->buf_moe_router_in, ed, 1u);
                }
                cg_launch_gemv(m, m->buf_moe_router_in, m->q4_ple_key_w, m->q4_ple_key_s, NULL, m->buf_q4_ple_key, hc * h, ed, m->q4_ple_key_w4, 0u);
                cg_launch_gemv(m, m->buf_moe_router_in, m->q4_ple_val_w, m->q4_ple_val_s, NULL, m->buf_q4_ple_val, h, ed, m->q4_ple_val_w4, 0u);
            }
            uint32_t q4_slot = m->active_kv_slot;
            for (uint32_t t = 0u; t < batch_size; ++t) {
                uint32_t pos = start_pos + t;
                uint32_t reset_ring = (pos == 0u || m->q4_ple_needs_reset[q4_slot] || pos != m->q4_ple_next_pos[q4_slot]) ? 1u : 0u;
                if (reset_ring) {
                    m->q4_ple_conv_cursor[q4_slot] = 0u;
                }
                ck_qwen4_ple_apply<<<hc, 256, 0, m->stream>>>(
                    key_base + (size_t)t * key_stride, val_base + (size_t)t * val_stride,
                    m->q4_ple_norm_key, m->q4_ple_norm_query, m->q4_ple_norm_conv, m->q4_ple_conv_w,
                    m->q4_ple_conv_ring, m->buf_q4_hc_streams + (size_t)t * hc * h, NULL,
                    hc, h, m->q4_ple_conv_kernel, m->q4_ple_conv_dilation, m->q4_ple_conv_slen,
                    m->q4_ple_conv_cursor[q4_slot], reset_ring, q4_slot, c.rms_norm_eps);
                if (m->q4_ple_conv_slen > 0u) {
                    m->q4_ple_conv_cursor[q4_slot] = (m->q4_ple_conv_cursor[q4_slot] + 1u) % m->q4_ple_conv_slen;
                }
                m->q4_ple_needs_reset[q4_slot] = 0u;
                m->q4_ple_next_pos[q4_slot] = pos + 1u;
            }
            hc_pre_normed = 0;
        }

        int attn_raw = 0, attn_wht = 0;
        cg_layer_attn_norm_needs(lb, 0, &attn_raw, &attn_wht);
        int split_raw_wht = (attn_raw && attn_wht && h_wht > 1u);
        cg_encode_q4_hc_read_batch(
            m, lb->q4_attn_hc_norm, lb->q4_attn_hc_down, lb->q4_attn_hc_up, lb->q4_attn_hc_inject,
            split_raw_wht ? m->buf_norm_raw : NULL, m->buf_norm,
            attn_wht ? h_wht : 1u, split_raw_wht ? 1u : 0u, hc_pre_normed, batch_size);
        const float* q4_raw = split_raw_wht ? m->buf_norm_raw : m->buf_norm;
        const float* q4_wht = m->buf_norm;

        if (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
            cg_encode_gdn_layer(m, lb, q4_raw, q4_wht, m->buf_q4_block_out, start_pos, batch_size, 0u, NULL);
        } else {
            uint32_t l_kv_heads = lb->num_kv_heads;
            uint32_t l_head_dim = lb->head_dim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            float* q_buf = m->buf_q;
            float* k_buf = m->buf_k;
            const float* v_buf = m->buf_v;
            uint32_t q_stride = 0u, kv_stride = 0u;

            if (lb->qkv_fused && m->buf_qkv_all) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                cg_launch_gemm_batch_slot(m, lb->qkv_fused_spec, q4_raw, q4_wht,
                                          lb->qkv_w, lb->qkv_s, lb->qkv_b, m->buf_qkv_all, total_qkv, h, 0u, batch_size);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
                        m->buf_qkv_all, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, total_qkv, batch_size);
                } else {
                    q_buf = m->buf_qkv_all;
                    q_stride = total_qkv;
                }
                k_buf = m->buf_qkv_all + q_out_dim;
                v_buf = m->buf_qkv_all + q_out_dim + kv_dim;
                kv_stride = total_qkv;
            } else {
                float* q_dst = c.attn_output_gate ? m->buf_q_raw : m->buf_q;
                cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_Q], q4_raw, q4_wht,
                                          lb->q_w, lb->q_s, lb->q_b, q_dst, q_out_dim, h, 0u, batch_size);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
                        m->buf_q_raw, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, 0u, batch_size);
                }
                cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_K], q4_raw, q4_wht,
                                          lb->k_w, lb->k_s, lb->k_b, m->buf_k, kv_dim, h, 0u, batch_size);
                cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_V], q4_raw, q4_wht,
                                          lb->v_w, lb->v_s, lb->v_b, m->buf_v, kv_dim, h, 0u, batch_size);
            }

            uint32_t qk_flags = cg_prep_qk_norm_flags(
                m, lb, 0, q_buf, k_buf, q_dim, kv_dim, q_stride, kv_stride, batch_size);
            const float* rope_tbl = NULL;
            float rope_factor = 1.0f;
            cg_layer_rope_params(m, lb, &rope_tbl, &rope_factor);
            ck_rope_kv_append<<<dim3(c.num_q_heads + l_kv_heads, batch_size), 32, 0, m->stream>>>(
                q_buf, k_buf, v_buf, lb->q_norm, lb->k_norm,
                lb->k_cache, lb->v_cache, lb->k_scale, lb->v_scale, NULL, NULL,
                rope_tbl, c.rope_inv_freq_len, rope_factor, 0u, 0u, 0u, 0u, 0u,
                c.num_q_heads, l_kv_heads, l_head_dim, lb->partial_rotary_dim, start_pos, lb->rope_theta,
                c.rms_norm_eps, qk_flags, q_stride, kv_stride, 0u, lb->kv_cap, lb->sliding_window,
                m->kv_cache_dtype, m->active_kv_slot);

            if (lb->has_qsa) {
                if (cg_qsa_encode_attention(m, lb, lb, q4_raw, q4_wht, q_buf, q_stride, start_pos, batch_size, NULL, 0u) != 0) {
                    return -1;
                }
            } else {
                float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
                if (lb->attn_sinks) {
                    ck_gqa_prefill_attn_sinks<<<dim3(c.num_q_heads, batch_size), 128, 0, m->stream>>>(
                        q_buf, lb->k_cache, lb->v_cache, lb->k_scale, lb->v_scale,
                        NULL, NULL, NULL, lb->attn_sinks, m->buf_attn,
                        c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size, 0u,
                        lb->sliding_window, q_stride, 0u, start_pos, attn_scale, c.attn_logit_softcap,
                        lb->kv_cap, m->kv_cache_dtype, m->active_kv_slot);
                } else {
                    ck_gqa_prefill_attn<<<dim3(c.num_q_heads, batch_size), 128, 0, m->stream>>>(
                        q_buf, lb->k_cache, lb->v_cache, lb->k_scale, lb->v_scale,
                        NULL, NULL, NULL, m->buf_attn,
                        c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size, 0u,
                        lb->sliding_window, q_stride, 0u, start_pos, attn_scale, c.attn_logit_softcap,
                        lb->kv_cap, m->kv_cache_dtype, m->active_kv_slot);
                }
            }

            uint32_t o_blk = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_O]) ? cg_adaptive_wht_block(q_dim, wht) : 1u;
            uint32_t total_q = batch_size * q_dim;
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
            cg_launch_gemm_batch_spec(
                m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b,
                m->buf_q4_block_out, h, q_dim, 0u, batch_size);
        }

        ck_qwen4_hc_inject_and_norm_batch<<<dim3(hc, batch_size), 256, 0, m->stream>>>(
            m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject, m->buf_q4_hc_streams,
            lb->q4_mlp_hc_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);

        int mlp_raw = 0, mlp_wht = 0;
        cg_mlp_norm_needs(lb, &mlp_raw, &mlp_wht);
        cg_encode_q4_hc_read_batch(
            m, lb->q4_mlp_hc_norm, lb->q4_mlp_hc_down, lb->q4_mlp_hc_up, lb->q4_mlp_hc_inject,
            m->buf_x, m->buf_norm, mlp_wht ? h_wht : 1u, 1u, 1, batch_size);

        int has_moe = (lb->eff_moe_mode != PRISM_METAL_MOE_NONE && cg_layer_has_moe_weights(lb));
        int has_dense = (lb->has_dense_mlp && (lb->has_down_w || lb->dense_on_host != 0u) && lb->inter_dim > 0u);
        int ext_overlap_done = 0;
        if (has_moe && lb->moe_external_tiered != 0u && lb->dense_on_host == 0u) {
            if (batch_size >= 2u) {
                CgExtBatchAsyncState batch_st;
                int brc = cg_ext_moe_batch_begin_d2h(m, lb, m->buf_x, batch_size, &batch_st);
                if (brc < 0) return -1;
                if (brc > 0) {
                    if (has_dense) {
                        cg_launch_resident_dense_mlp_to_buf(
                            m, lb, m->buf_x, m->buf_norm, m->buf_moe_accum, batch_size, 0, 0, NULL);
                    }
                    int frc = cg_ext_moe_batch_finish_and_launch(
                        m, l, lb, m->buf_x, m->buf_norm, batch_size, 1.0f, has_dense, &batch_st, m->buf_q4_block_out);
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
                cg_launch_gemm_batch_slot(m, lb->gate_up_fused_spec, m->buf_x, m->buf_norm,
                                          lb->gate_up_w, lb->gate_up_s, NULL, m->buf_gate_up, 2u * l_inter, h, 0u, batch_size);
                g_ptr = m->buf_gate_up;
                u_ptr = m->buf_gate_up;
                interleaved = l_inter;
            } else {
                const uint8_t* gw = NULL; const void* gs_p = NULL;
                const uint8_t* uw = NULL; const void* us_p = NULL;
                cg_stage_dense_slot(m, lb, 0, &gw, &gs_p);
                cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_GATE], m->buf_x, m->buf_norm,
                                          gw, gs_p, NULL, m->buf_gate, l_inter, h, 0u, batch_size);
                cg_stage_dense_slot(m, lb, 1, &uw, &us_p);
                cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_UP], m->buf_x, m->buf_norm,
                                          uw, us_p, NULL, m->buf_up, l_inter, h, 0u, batch_size);
            }
            cg_launch_act_mul(m, g_ptr, u_ptr, m->buf_act, l_inter, d_wht, interleaved, batch_size, c.swiglu_limit);
            float* dense_dst = has_moe ? m->buf_moe_accum : m->buf_q4_block_out;
            const uint8_t* dw = NULL; const void* ds_p = NULL;
            cg_stage_dense_slot(m, lb, 2, &dw, &ds_p);
            cg_launch_gemm_batch_spec(m, down_spec, m->buf_act, dw, ds_p, NULL, dense_dst, h, l_inter, 0u, batch_size);
        }

        if (!ext_overlap_done && has_moe) {
            int moe_handled = 0;
            if (lb->moe_external_tiered != 0u && batch_size >= 2u) {
                int brc = cg_exec_external_tiered_moe_batch(
                    m, l, lb, m->buf_x, m->buf_norm, batch_size, 1.0f, has_dense, m->buf_q4_block_out);
                if (brc < 0) return -1;
                if (brc > 0) moe_handled = 1;
            }
            if (!moe_handled && lb->moe_external_tiered == 0u && batch_size >= 8u &&
                cg_encode_moe_batch_layer_major(
                    m, lb, m->buf_x, m->buf_norm, batch_size, h_wht, 1.0f, 0, has_dense, m->buf_q4_block_out)) {
                moe_handled = 1;
            }
            if (!moe_handled) {
                uint32_t ne = c.moe_num_experts;
                uint32_t tk = c.moe_top_k;
                uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
                int moe_wht = cg_spec_uses_wht(lb->moe_gu_spec);
                for (uint32_t b = 0u; b < batch_size; ++b) {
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
                                m, l, lb, exp_in, dst_b, (batch_size == 1u) ? r_in : NULL) != 0) {
                            return -1;
                        }
                    } else {
                        cg_launch_moe_experts(m, lb, exp_in, dst_b, 0, 0, 0);
                    }
                }
                if (has_dense) {
                    if (lb->q4_shared_expert_gate) {
                        ck_gated_shared_expert_add_f32<<<batch_size, 256, 0, m->stream>>>(
                            m->buf_x, lb->q4_shared_expert_gate, m->buf_moe_accum, m->buf_q4_block_out, h);
                    } else {
                        uint32_t total_m = batch_size * h;
                        ck_vec_add_f32<<<(total_m + 255u) / 256u, 256, 0, m->stream>>>(
                            m->buf_q4_block_out, m->buf_moe_accum, m->buf_q4_block_out, total_m);
                    }
                }
            }
        } else if (!ext_overlap_done && !has_dense) {
            if (cudaMemsetAsync(m->buf_q4_block_out, 0, (size_t)batch_size * h * sizeof(float), m->stream) != cudaSuccess) {
                return -1;
            }
        }

        const float* next_norm = NULL;
        if (l + 1u < c.num_layers) {
            if (m->q4_ple_layer_idx != (int32_t)(l + 1u) || !m->q4_ple_key_w || !m->q4_ple_val_w) {
                next_norm = m->layers[l + 1u].q4_attn_hc_norm;
            }
        } else if (compute_last_logits || compute_last_argmax) {
            next_norm = m->q4_final_hc_norm;
        }
        if (next_norm) {
            ck_qwen4_hc_inject_and_norm_batch<<<dim3(hc, batch_size), 256, 0, m->stream>>>(
                m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, next_norm, m->buf_q4_hc_normed, hc, h, c.rms_norm_eps, 0u);
            hc_pre_normed = 1;
        } else {
            ck_qwen4_hc_inject_batch<<<dim3((h + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
                m->buf_q4_block_out, NULL, NULL, m->buf_q4_hc_inject,
                m->buf_q4_hc_streams, h, hc, 0u);
            hc_pre_normed = 0;
        }
    }

    if (compute_last_logits || compute_last_argmax) {
        uint32_t lm_wht = (cg_has_separate_lm_head(m) && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, wht) : 1u;
        cg_encode_q4_hc_read_batch(
            m, m->q4_final_hc_norm, m->q4_final_hc_down, m->q4_final_hc_up, NULL,
            NULL, m->buf_norm, lm_wht, 0u, hc_pre_normed, batch_size);
        const float* last_norm = m->buf_norm + (size_t)(batch_size - 1u) * h;
        if (cg_has_separate_lm_head(m)) {
            cg_launch_gemv_spec(m, m->lm_head_spec, last_norm, m->lm_head_w, m->lm_head_s, NULL, m->buf_logits, c.vocab_size, h, 0u);
        } else if (m->embed_f16) {
            ck_gemv_f16_4w<<<(c.vocab_size + 7u) / 8u, 128, 0, m->stream>>>(last_norm, m->embed_f16, m->buf_logits, c.vocab_size, h);
        } else {
            return -1;
        }
        if (c.final_logit_softcap > 0.0f) {
            ck_softcap_f32<<<(c.vocab_size + 255u) / 256u, 256, 0, m->stream>>>(m->buf_logits, c.vocab_size, c.final_logit_softcap);
        }
        if (compute_last_argmax) {
            cg_launch_argmax(m, c.vocab_size);
        }
    }
    return 0;
}

static int cg_encode_prefill_chunk(
    CudaGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t start_pos,
    int compute_last_logits,
    int compute_last_argmax,
    int compute_last_hidden,
    const uint32_t* rerank_rope_pos,
    const uint32_t* rerank_doc_starts,
    uint32_t rerank_prefix_len,
    const uint64_t* tree_masks,
    const float* ple_tok_batch = NULL
) {
    if (batch_size == 0u) return -1;
    int is_tree = (tree_masks != NULL && rerank_rope_pos != NULL);
    int is_rerank = (!is_tree && rerank_rope_pos != NULL && rerank_doc_starts != NULL);
    int use_ple_table = (m->cfg.ple_dim > 0u && ple_tok_batch == NULL && m->d_ple_table != NULL);
    int use_ple = (m->cfg.ple_dim > 0u && (ple_tok_batch != NULL || use_ple_table));
    int use_q4_ple = (m->cfg.ple_dim == 0u && m->q4_attached && m->q4_ple_layer_idx >= 0 &&
                      m->q4_ple_key_w != NULL && m->q4_ple_val_w != NULL && ple_tok_batch != NULL);
    if (batch_size == 1u && !compute_last_hidden && !is_rerank && !is_tree && (!use_ple || use_ple_table) && !use_q4_ple) {
        return cg_encode_single_token(m, token_ids[0], start_pos, compute_last_logits, compute_last_argmax, NULL, 0u);
    }
    if (m->cfg.ple_dim > 0u && !use_ple) {
        return -1;
    }
    if (m->cfg.qwen4_hc_count > 0u) {
        if (!m->q4_attached || compute_last_hidden || is_rerank || is_tree || use_ple) {
            return -1;
        }
        return cg_encode_qwen4_prefill_chunk(
            m, token_ids, batch_size, start_pos, compute_last_logits, compute_last_argmax,
            use_q4_ple ? ple_tok_batch : NULL);
    }
    if (is_tree && (batch_size > PRISM_MAX_TREE_VERIFY_TOKENS || !m->buf_tree_positions || !m->buf_tree_masks)) {
        return -1;
    }
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (cudaMemcpyAsync(m->buf_tok_ids, token_ids, (size_t)batch_size * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
        return -1;
    }
    if (is_tree) {
        if (cudaMemcpyAsync(m->buf_tree_positions, rerank_rope_pos, (size_t)batch_size * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
            cudaMemcpyAsync(m->buf_tree_masks, tree_masks, (size_t)batch_size * sizeof(uint64_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
            return -1;
        }
    } else if (is_rerank) {
        if (cudaMemcpyAsync(m->buf_rope_pos, rerank_rope_pos, (size_t)batch_size * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
            cudaMemcpyAsync(m->buf_doc_starts, rerank_doc_starts, (size_t)batch_size * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
            return -1;
        }
    }
    if (cg_launch_embed_batch(m, m->buf_tok_ids, m->buf_x, batch_size, 1u, emb_scale) != 0) {
        return -1;
    }

    uint32_t h_wht = cg_adaptive_wht_block(h, wht);
    if (use_ple && cg_encode_ple_prefill_embed(m, ple_tok_batch, batch_size, h_wht, m->buf_tok_ids, 0) != 0) {
        return -1;
    }
    CgDensePrefetchState dense_pf = { -1, 0, 0 };
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        cg_dense_prefetch_before_attn(m, l, &dense_pf);
        int is_gdn = (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN);
        int is_kv_shared = (!is_gdn && lb->kv_source_layer >= 0);
        int attn_raw = 0, attn_wht = 0, q8_ready = 0;
        const float* a_raw = NULL;
        const float* a_wht = NULL;
        cg_layer_attn_norm_needs(lb, is_kv_shared, &attn_raw, &attn_wht);
        cg_prep_norm_inputs(m, m->buf_x, lb->input_norm, h, h_wht, batch_size, attn_raw, attn_wht, 0, &a_raw, &a_wht, &q8_ready);

        if (is_gdn) {
            cg_encode_gdn_layer(m, lb, a_raw, a_wht, m->buf_x, start_pos, batch_size, 1u, NULL);
        } else {
            uint32_t l_kv_heads = lb->num_kv_heads;
            uint32_t l_head_dim = lb->head_dim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            float* q_buf = m->buf_q;
            float* k_buf = m->buf_k;
            const float* v_buf = m->buf_v;
            uint32_t q_stride = 0u, kv_stride = 0u;

            if (!is_kv_shared && lb->qkv_fused && m->buf_qkv_all) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                cg_launch_gemm_batch_slot(m, lb->qkv_fused_spec, a_raw, a_wht,
                                          lb->qkv_w, lb->qkv_s, lb->qkv_b, m->buf_qkv_all, total_qkv, h, 0u, batch_size);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
                        m->buf_qkv_all, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, total_qkv, batch_size);
                } else {
                    q_buf = m->buf_qkv_all;
                    q_stride = total_qkv;
                }
                k_buf = m->buf_qkv_all + q_out_dim;
                v_buf = m->buf_qkv_all + q_out_dim + kv_dim;
                kv_stride = total_qkv;
            } else {
                float* q_dst = c.attn_output_gate ? m->buf_q_raw : m->buf_q;
                cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_Q], a_raw, a_wht,
                                          lb->q_w, lb->q_s, lb->q_b, q_dst, q_out_dim, h, 0u, batch_size);
                if (c.attn_output_gate) {
                    ck_split_q_gate<<<dim3((q_dim + 255u) / 256u, batch_size), 256, 0, m->stream>>>(
                        m->buf_q_raw, m->buf_q, m->buf_attn_gate, c.num_q_heads, l_head_dim, 0u, batch_size);
                }
                if (!is_kv_shared) {
                    cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_K], a_raw, a_wht,
                                              lb->k_w, lb->k_s, lb->k_b, m->buf_k, kv_dim, h, 0u, batch_size);
                    cg_launch_gemm_batch_slot(m, lb->slot_specs[CG_SLOT_V], a_raw, a_wht,
                                              lb->v_w, lb->v_s, lb->v_b, m->buf_v, kv_dim, h, 0u, batch_size);
                }
            }

            CudaLayerState* kv_lb = is_kv_shared ? &m->layers[lb->kv_source_layer] : lb;
            uint32_t qk_flags = cg_prep_qk_norm_flags(
                m, lb, is_kv_shared, q_buf, k_buf, q_dim, kv_dim, q_stride, kv_stride, batch_size);
            uint32_t rope_heads = is_kv_shared ? c.num_q_heads : (c.num_q_heads + l_kv_heads);
            const float* rope_tbl = NULL;
            float rope_factor = 1.0f;
            cg_layer_rope_params(m, lb, &rope_tbl, &rope_factor);
            ck_rope_kv_append<<<dim3(rope_heads, batch_size), 32, 0, m->stream>>>(
                q_buf, k_buf, v_buf, lb->q_norm, lb->k_norm,
                kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                is_rerank ? m->buf_rope_pos : (is_tree ? m->buf_tree_positions : NULL), NULL,
                rope_tbl, c.rope_inv_freq_len, rope_factor, 0u, 0u, 0u, 0u, 0u,
                c.num_q_heads, l_kv_heads, l_head_dim, lb->partial_rotary_dim, start_pos, lb->rope_theta,
                c.rms_norm_eps, qk_flags, q_stride, kv_stride, (is_rerank || is_tree) ? 1u : 0u, kv_lb->kv_cap, lb->sliding_window,
                m->kv_cache_dtype, m->active_kv_slot);

            if (lb->has_qsa) {
                if (is_rerank || is_tree) {
                    return -1;
                }
                if (cg_qsa_encode_attention(m, lb, kv_lb, a_raw, a_wht, q_buf, q_stride, start_pos, batch_size, NULL, 0u) != 0) {
                    return -1;
                }
            } else {
                float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
                if (lb->attn_sinks) {
                    ck_gqa_prefill_attn_sinks<<<dim3(c.num_q_heads, batch_size), 128, 0, m->stream>>>(
                        q_buf, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                        is_rerank ? m->buf_doc_starts : NULL,
                        is_tree ? m->buf_tree_masks : NULL,
                        is_tree ? m->buf_tree_positions : NULL,
                        lb->attn_sinks, m->buf_attn,
                        c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size, rerank_prefix_len,
                        lb->sliding_window, q_stride, is_rerank ? 1u : 0u, start_pos, attn_scale, c.attn_logit_softcap, kv_lb->kv_cap,
                        m->kv_cache_dtype, m->active_kv_slot);
                } else {
                    ck_gqa_prefill_attn<<<dim3(c.num_q_heads, batch_size), 128, 0, m->stream>>>(
                        q_buf, kv_lb->k_cache, kv_lb->v_cache, kv_lb->k_scale, kv_lb->v_scale,
                        is_rerank ? m->buf_doc_starts : NULL,
                        is_tree ? m->buf_tree_masks : NULL,
                        is_tree ? m->buf_tree_positions : NULL,
                        m->buf_attn,
                        c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size, rerank_prefix_len,
                        lb->sliding_window, q_stride, is_rerank ? 1u : 0u, start_pos, attn_scale, c.attn_logit_softcap, kv_lb->kv_cap,
                        m->kv_cache_dtype, m->active_kv_slot);
                }
            }

            uint32_t o_blk = cg_spec_uses_wht(lb->slot_specs[CG_SLOT_O]) ? cg_adaptive_wht_block(q_dim, wht) : 1u;
            uint32_t total_q = batch_size * q_dim;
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
                cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_norm, h, q_dim, 0u, batch_size);
                ck_rmsnorm_add_residual<<<batch_size, 256, 0, m->stream>>>(m->buf_norm, lb->attn_post_norm, m->buf_x, h, c.rms_norm_eps, 1.0f, 1u);
            } else {
                cg_launch_gemm_batch_spec(m, lb->slot_specs[CG_SLOT_O], m->buf_attn, lb->o_w, lb->o_s, lb->o_b, m->buf_x, h, q_dim, 1u, batch_size);
            }
        }

        int has_layer_ple = (use_ple && lb->has_ple_weights && c.ple_dim > 0u);
        if (cg_encode_mlp_and_moe(m, l, batch_size, h_wht, has_layer_ple ? 1.0f : lb->layer_scalar, 0, &dense_pf) != 0) {
            return -1;
        }
        if (has_layer_ple && cg_encode_ple_layer_batch(m, lb, l, batch_size, h_wht) != 0) {
            return -1;
        }
    }

    if (compute_last_hidden) {
        const float* last_x = m->buf_x + (size_t)(batch_size - 1u) * h;
        ck_rmsnorm_wht<<<1, 256, 0, m->stream>>>(last_x, m->final_norm, m->buf_norm, h, c.rms_norm_eps, 1u);
    } else if (compute_last_logits || compute_last_argmax) {
        const float* last_x = m->buf_x + (size_t)(batch_size - 1u) * h;
        uint32_t lm_wht = (cg_has_separate_lm_head(m) && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, wht) : 1u;
        ck_rmsnorm_wht<<<1, 256, 0, m->stream>>>(last_x, m->final_norm, m->buf_norm, h, c.rms_norm_eps, lm_wht);
        cg_launch_lm_head_single(m);
        if (c.final_logit_softcap > 0.0f) {
            ck_softcap_f32<<<(c.vocab_size + 255u) / 256u, 256, 0, m->stream>>>(m->buf_logits, c.vocab_size, c.final_logit_softcap);
        }
        if (compute_last_argmax) {
            cg_launch_argmax(m, c.vocab_size);
        }
    }
    return 0;
}

/* ==================== External Tiered MoE Global VRAM LRU Pool Init & API ==================== */

static int cg_alloc_external_moe_pool(
    CudaGraphModel* m,
    const PrismMetalModelConfig* cfg,
    uint32_t moe_ext_layers
) {
    if (!m || !cfg || moe_ext_layers == 0u || cfg->moe_num_experts == 0u || cfg->moe_inter_dim == 0u) {
        return 1;
    }
    uint32_t h = cfg->hidden_size;
    uint32_t mi = cfg->moe_inter_dim;
    uint32_t tk = cfg->moe_top_k ? cfg->moe_top_k : 1u;
    size_t max_gate = 0u, max_up = 0u, max_down = 0u;

    for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
        const CudaLayerState* lb = &m->layers[l];
        if (lb->moe_external_tiered == 0u) continue;
        uint32_t split = (lb->moe_split_gate_up != 0u) ? 1u : 0u;
        size_t gb = cg_spec_weight_bytes_25(lb->moe_gu_spec, split ? mi : (2u * mi), h);
        size_t ub = split ? cg_spec_weight_bytes_25(lb->moe_up_spec, mi, h) : 0u;
        size_t db = cg_spec_weight_bytes_25(lb->moe_dn_spec, h, mi);
        if (gb == 0u || db == 0u || (split && ub == 0u)) return 0;
        gb = cg_ext_align256(gb);
        ub = cg_ext_align256(ub);
        db = cg_ext_align256(db);
        if (gb > max_gate) max_gate = gb;
        if (ub > max_up) max_up = ub;
        if (db > max_down) max_down = db;
    }
    size_t slot_bytes = max_gate + max_up + max_down;
    if (slot_bytes == 0u) return 0;
    m->ext_slot_gate_bytes = max_gate;
    m->ext_slot_up_bytes = max_up;
    m->ext_slot_down_bytes = max_down;
    m->ext_slot_total_bytes = slot_bytes;

    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        free_b = 0u;
        total_b = 0u;
        (void)cudaGetLastError();
    }
    {
        const char* env_vram_mb = getenv("PRISM_VRAM_BUDGET_MB");
        if (env_vram_mb && env_vram_mb[0] != '\0' && total_b >= free_b) {
            unsigned long long cap_mb = strtoull(env_vram_mb, NULL, 10);
            if (cap_mb > 0ull) {
                size_t cap_bytes = (size_t)cap_mb * 1024ull * 1024ull;
                size_t used_vram = total_b - free_b;
                size_t budget_rem = (cap_bytes > used_vram) ? (cap_bytes - used_vram) : 0u;
                if (budget_rem < free_b) free_b = budget_rem;
            }
        }
    }
    int is_wddm_or_wsl2 = 0;
#ifdef _WIN32
    {
        int is_tcc = 0;
        (void)cudaDeviceGetAttribute(&is_tcc, cudaDevAttrTccDriver, 0);
        is_wddm_or_wsl2 = (is_tcc == 0) ? 1 : 0;
    }
#else
    is_wddm_or_wsl2 = cg_is_wsl2_runtime();
#endif
    size_t reserve = is_wddm_or_wsl2
        ? (1536ull * 1024ull * 1024ull)
        : (1280ull * 1024ull * 1024ull);
    size_t pct_reserve = is_wddm_or_wsl2
        ? ((total_b * 12ull) / 100ull)
        : ((total_b * 10ull) / 100ull);
    if (pct_reserve > reserve) reserve = pct_reserve;
    const size_t hard_reserve_floor = is_wddm_or_wsl2
        ? (1024ull * 1024ull * 1024ull)
        : (768ull * 1024ull * 1024ull);

    /* Dynamically sum pending post-create structure allocations (hyper-connection streams & PLE buffers)
     * instead of adding a hardcoded model-family constant. */
    size_t deferred_reserve = 0u;
    if (m->cfg.qwen4_hc_count > 0u) {
        size_t hc = (size_t)m->cfg.qwen4_hc_count;
        size_t lr = (size_t)(m->cfg.qwen4_hc_lowrank ? m->cfg.qwen4_hc_lowrank : 64u);
        size_t hc_h = hc * (size_t)h;
        size_t final_hc_b = hc_h * sizeof(float) + 2u * lr * hc_h * sizeof(__half);
        size_t per_layer_hc_b = 2u * hc_h * sizeof(float)
            + 2u * (2u * lr * hc_h + hc * hc_h) * sizeof(__half);
        size_t hc_scratch_b = (size_t)CUDA_GRAPH_PREFILL_CHUNK
            * (2u * hc_h + lr + hc + 2u * (size_t)h) * sizeof(float);
        deferred_reserve += final_hc_b + (size_t)m->cfg.num_layers * per_layer_hc_b + hc_scratch_b;
    }
    if (m->cfg.ple_dim > 0u) {
        size_t pd = (size_t)m->cfg.ple_dim;
        size_t nl = (size_t)m->cfg.num_layers;
        size_t ple_model_proj_b = nl * pd * (size_t)h * sizeof(__half) + pd * sizeof(float);
        size_t ple_runtime_b = (3u * nl * pd + 2u * pd) * sizeof(float)
            + (size_t)CUDA_GRAPH_PREFILL_CHUNK * (nl * pd + 2u * pd) * sizeof(float);
        size_t ple_pending_layers_b = 0u;
        for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
            if (!m->layers[l].has_ple_weights) {
                ple_pending_layers_b += 2u * pd * (size_t)h + (size_t)h * sizeof(float);
            }
        }
        deferred_reserve += ple_model_proj_b + ple_runtime_b + ple_pending_layers_b;
    }
    reserve += deferred_reserve;
    if (g_vram_reserve_override_bytes > 0ull) {
        reserve = (size_t)g_vram_reserve_override_bytes;
    }

    size_t eff_reserve = reserve;
    if (free_b <= reserve + slot_bytes * 4u) {
        if (eff_reserve > hard_reserve_floor) {
            eff_reserve = hard_reserve_floor;
        }
    }
    size_t avail = (free_b > eff_reserve) ? (free_b - eff_reserve) : 0u;
    size_t calc = avail / slot_bytes;
    uint32_t target_slots = (calc > 4096u) ? 4096u : (uint32_t)calc;
    size_t max_experts = (size_t)moe_ext_layers * (size_t)cfg->moe_num_experts;
    uint32_t min_floor = (tk > 16u) ? tk : 16u;
    if (max_experts > 0u && max_experts < min_floor) {
        min_floor = (uint32_t)((max_experts < tk) ? tk : max_experts);
    }
    if (target_slots < min_floor) {
        size_t floor_reserve = (reserve < hard_reserve_floor) ? reserve : hard_reserve_floor;
        size_t hard_avail = (free_b > floor_reserve) ? (free_b - floor_reserve) : 0u;
        size_t hard_calc = hard_avail / slot_bytes;
        uint32_t max_safe = (hard_calc > 4096u) ? 4096u : (uint32_t)hard_calc;
        if (max_safe >= min_floor) {
            target_slots = min_floor;
        } else if (max_safe >= tk) {
            target_slots = max_safe;
        } else {
            target_slots = tk;
        }
        eff_reserve = floor_reserve;
    }
    if (max_experts > 0u && (size_t)target_slots > max_experts) {
        target_slots = (uint32_t)((max_experts < tk) ? tk : max_experts);
    }
    if (target_slots < tk) target_slots = tk;
    if (target_slots > 4096u) target_slots = 4096u;

    m->ext_pool_slots = (CgExtVramSlot*)calloc(target_slots, sizeof(CgExtVramSlot));
    m->h_ext_miss_slices = (PrismExternalExpertSlice*)calloc(256u, sizeof(PrismExternalExpertSlice));
    m->h_ext_miss_ids = (uint32_t*)calloc(256u, sizeof(uint32_t));
    m->ext_lru_head = -1;
    m->ext_lru_tail = -1;
    if (!m->ext_pool_slots || !m->h_ext_miss_slices || !m->h_ext_miss_ids) {
        return 0;
    }

    uint32_t alloc_slots = 0u;
    uint8_t* whole_slab = NULL;
    m->ext_pool_num_slabs = 0u;
    if (cudaMalloc((void**)&whole_slab, (size_t)target_slots * slot_bytes) == cudaSuccess) {
        m->ext_pool_slabs[m->ext_pool_num_slabs++] = whole_slab;
        for (uint32_t i = 0u; i < target_slots; ++i) {
            m->ext_pool_slots[i].dev_base = whole_slab + (size_t)i * slot_bytes;
        }
        alloc_slots = target_slots;
    } else {
        (void)cudaGetLastError();
        uint32_t max_chunk = (uint32_t)((512ull * 1024ull * 1024ull) / slot_bytes);
        if (max_chunk < tk) max_chunk = tk;
        if (max_chunk > target_slots) max_chunk = target_slots;
        uint32_t chunk = max_chunk;
        while (alloc_slots < target_slots && m->ext_pool_num_slabs < 64u) {
            uint32_t rem = target_slots - alloc_slots;
            if (chunk > rem) chunk = rem;
            if (chunk == 0u) break;
            uint8_t* slab = NULL;
            if (cudaMalloc((void**)&slab, (size_t)chunk * slot_bytes) == cudaSuccess) {
                m->ext_pool_slabs[m->ext_pool_num_slabs++] = slab;
                for (uint32_t i = 0u; i < chunk; ++i) {
                    m->ext_pool_slots[alloc_slots + i].dev_base = slab + (size_t)i * slot_bytes;
                }
                alloc_slots += chunk;
            } else {
                (void)cudaGetLastError();
                if (chunk <= 1u || alloc_slots >= tk) break;
                chunk >>= 1;
            }
        }
        if (alloc_slots < tk) {
            uint8_t* min_slab = NULL;
            if (m->ext_pool_num_slabs < 64u &&
                cudaMalloc((void**)&min_slab, (size_t)tk * slot_bytes) == cudaSuccess) {
                m->ext_pool_slabs[m->ext_pool_num_slabs++] = min_slab;
                for (uint32_t i = 0u; i < tk; ++i) {
                    m->ext_pool_slots[alloc_slots + i].dev_base = min_slab + (size_t)i * slot_bytes;
                }
                alloc_slots += tk;
            } else {
                if (min_slab) cudaFree(min_slab);
                (void)cudaGetLastError();
                return 0;
            }
        }
    }
    uint32_t slab_idx = m->ext_pool_num_slabs;
    m->ext_pool_num_slots = alloc_slots;

    for (uint32_t i = 0u; i < alloc_slots; ++i) {
        CgExtVramSlot* sl = &m->ext_pool_slots[i];
        sl->key = UINT64_MAX;
        sl->pin_step = 0ull;
        sl->lru_prev = (i > 0u) ? (int32_t)(i - 1u) : -1;
        sl->lru_next = (i + 1u < alloc_slots) ? (int32_t)(i + 1u) : -1;
    }
    m->ext_lru_head = 0;
    m->ext_lru_tail = (int32_t)(alloc_slots - 1u);

    uint32_t hcap = 32u;
    while (hcap < alloc_slots * 2u) hcap <<= 1;
    m->ext_hash_cap = hcap;
    m->ext_hash_keys = (uint64_t*)malloc((size_t)hcap * sizeof(uint64_t));
    m->ext_hash_slots = (int32_t*)malloc((size_t)hcap * sizeof(int32_t));
    if (!m->ext_hash_keys || !m->ext_hash_slots) return 0;
    for (uint32_t i = 0u; i < hcap; ++i) {
        m->ext_hash_keys[i] = UINT64_MAX;
        m->ext_hash_slots[i] = -1;
    }

    uint32_t stage_slots = (tk > 8u) ? tk : 8u;
    if (stage_slots > alloc_slots) stage_slots = alloc_slots;
    size_t stage_bytes = (size_t)stage_slots * slot_bytes;
    const size_t max_stage_cap = 256ull * 1024ull * 1024ull;
    if (stage_bytes > max_stage_cap) {
        stage_slots = (uint32_t)(max_stage_cap / slot_bytes);
        if (stage_slots < 1u) stage_slots = 1u;
        stage_bytes = (size_t)stage_slots * slot_bytes;
    }
    if (cudaMallocHost((void**)&m->h_ext_stage_buf, stage_bytes) == cudaSuccess) {
        m->ext_stage_cap = stage_bytes;
    } else {
        (void)cudaGetLastError();
        if (cudaMallocHost((void**)&m->h_ext_stage_buf, slot_bytes) == cudaSuccess) {
            m->ext_stage_cap = slot_bytes;
        } else {
            (void)cudaGetLastError();
            m->h_ext_stage_buf = NULL;
            m->ext_stage_cap = 0u;
        }
    }

    /* Isolated tiny lookahead router buffers so L+1 lookahead never pollutes current layer router state. */
    m->d_lookahead_logits = (float*)cg_alloc_zero((size_t)cfg->moe_num_experts * sizeof(float));
    m->d_lookahead_top_idx = (uint32_t*)cg_alloc_zero((size_t)tk * sizeof(uint32_t));
    m->d_lookahead_top_w = (float*)cg_alloc_zero((size_t)tk * sizeof(float));
    if (cudaMallocHost((void**)&m->h_lookahead_top_idx_pinned, (size_t)tk * sizeof(uint32_t)) != cudaSuccess) {
        m->h_lookahead_top_idx_pinned = NULL;
    }
    (void)cudaGetLastError();

    double pool_mb = (double)((size_t)alloc_slots * slot_bytes) / (1024.0 * 1024.0);
    fprintf(stderr,
            "[prism_hal_cuda] external_moe_pool: slots=%u slot_mb=%.2f total_mb=%.1f free_before_mb=%.1f reserve_mb=%.1f (slabs=%u target=%u)\n",
            alloc_slots,
            (double)slot_bytes / (1024.0 * 1024.0),
            pool_mb,
            (double)free_b / (1024.0 * 1024.0),
            (double)eff_reserve / (1024.0 * 1024.0),
            slab_idx,
            target_slots);
    return 1;
}

/* ==================== C-ABI VTable Entrypoints ==================== */

static uint64_t cg_create(
    const PrismMetalModelConfig* cfg,
    const float* embed_tokens,
    const float* final_norm,
    const uint8_t* lm_head_w,
    const float* lm_head_s,
    uint32_t lm_head_quant_mode,
    const PrismMetalLayerDesc* layers
) {
    int allow_deferred_ggml_embed =
        (embed_tokens == NULL && cfg != NULL && (cfg->attn_flags & PRISM_ATTN_FLAG_GGML_EMBED_TABLE) != 0u) ? 1 : 0;
    if (!cfg || (!embed_tokens && !allow_deferred_ggml_embed) || !final_norm || !layers ||
        cfg->vocab_size == 0u || cfg->hidden_size == 0u || cfg->intermediate_size == 0u ||
        cfg->num_layers == 0u || cfg->max_seq_len == 0u || cfg->group_size == 0u ||
        cfg->quant_mode > PRISM_METAL_QUANT_GGML || lm_head_quant_mode > PRISM_METAL_QUANT_GGML ||
        cfg->act_kind > PRISM_METAL_ACT_GEGLU || cfg->moe_mode > PRISM_METAL_MOE_SQRTSOFTPLUS ||
        cfg->kv_cache_dtype > PRISM_KV_DTYPE_FP8 ||
        !std::isfinite(cfg->swiglu_limit) || !std::isfinite(cfg->rope_attn_factor) ||
        cfg->head_dim > 512u || cfg->gdn_k_head_dim > 512u || cfg->gdn_conv_kernel > 9u ||
        cfg->qwen4_hc_lowrank > 512u || cfg->moe_num_experts > 1024u || cfg->moe_top_k > 16u) {
        return 0;
    }
    if (cfg->moe_num_experts > 0u &&
        (cfg->moe_top_k == 0u || cfg->moe_top_k > cfg->moe_num_experts || cfg->moe_inter_dim == 0u)) {
        return 0;
    }
    if (cfg->qwen4_hc_count > 0u && cfg->qwen4_hc_lowrank == 0u) {
        return 0;
    }
    uint32_t has_gdn = 0u;
    for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
        const PrismMetalLayerDesc* ld = &layers[l];
        if (cfg->qwen4_hc_count == 0u && (!ld->input_norm || !ld->post_attn_norm)) return 0;
        if (ld->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
            has_gdn = 1u;
            if (cfg->gdn_conv_kernel == 0u || cfg->gdn_conv_kernel > 9u ||
                cfg->gdn_num_k_heads == 0u || cfg->gdn_k_head_dim == 0u || cfg->gdn_k_head_dim > 512u ||
                cfg->gdn_num_v_heads == 0u || cfg->gdn_v_head_dim == 0u ||
                (cfg->gdn_num_v_heads % cfg->gdn_num_k_heads) != 0u ||
                !ld->gdn_in_proj_qkv_w || !ld->gdn_in_proj_z_w || !ld->gdn_in_proj_a_w ||
                !ld->gdn_in_proj_b_w || !ld->gdn_out_proj_w ||
                !ld->gdn_conv1d_weight || !ld->gdn_a_log || !ld->gdn_dt_bias || !ld->gdn_norm_weight) {
                return 0;
            }
            for (uint32_t s = CG_SLOT_GDN_QKV; s <= CG_SLOT_GDN_OUT; ++s) {
                CgWeightSpec sp;
                if (!cg_resolve_slot_spec(cfg, ld, s, &sp)) return 0;
            }
        } else if (ld->layer_kind == PRISM_METAL_LAYER_FULL_ATTN) {
            uint32_t l_kv_heads = ld->num_kv_heads ? ld->num_kv_heads : cfg->num_kv_heads;
            uint32_t l_head_dim = ld->head_dim ? ld->head_dim : cfg->head_dim;
            if (cfg->num_q_heads == 0u || l_kv_heads == 0u || l_head_dim == 0u || l_head_dim > 512u ||
                (l_head_dim & 1u) != 0u || (cfg->num_q_heads % l_kv_heads) != 0u) {
                return 0;
            }
            uint32_t q_dim = cfg->num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            if (ld->q_norm_len != 0u && ld->q_norm_len != l_head_dim && ld->q_norm_len != q_dim) {
                return 0;
            }
            if (ld->k_norm_len != 0u && ld->k_norm_len != l_head_dim && ld->k_norm_len != kv_dim) {
                return 0;
            }
            uint32_t rot = (ld->partial_rotary_dim == 0xFFFFFFFFu) ? cfg->partial_rotary_dim : ld->partial_rotary_dim;
            int is_nope = (rot == PRISM_METAL_PARTIAL_ROTARY_NOPE);
            if (!is_nope && rot > 0u && (rot > l_head_dim || (rot & 1u) != 0u)) {
                return 0;
            }
            if (!is_nope && cfg->rope_inv_freq_len > 0u) {
                uint32_t eff_rot = (rot > 0u) ? rot : l_head_dim;
                int has_tbl = (ld->sliding_window > 0u) ? (cfg->rope_inv_freq_local != NULL) : (cfg->rope_inv_freq_global != NULL);
                if (has_tbl && cfg->rope_inv_freq_len < (eff_rot >> 1)) return 0;
            }
            CgWeightSpec q_sp, o_sp, k_sp, v_sp;
            if (!ld->q_w || !ld->o_w ||
                !cg_resolve_slot_spec(cfg, ld, CG_SLOT_Q, &q_sp) ||
                !cg_resolve_slot_spec(cfg, ld, CG_SLOT_O, &o_sp) ||
                (cg_spec_has_scales(q_sp) && !ld->q_s) ||
                (cg_spec_has_scales(o_sp) && !ld->o_s)) {
                return 0;
            }
            if (ld->kv_source_layer >= 0) {
                if ((uint32_t)ld->kv_source_layer >= l) return 0;
                const PrismMetalLayerDesc* src = &layers[ld->kv_source_layer];
                if (src->layer_kind != PRISM_METAL_LAYER_FULL_ATTN || src->kv_source_layer >= 0) return 0;
                uint32_t src_kv_heads = src->num_kv_heads ? src->num_kv_heads : cfg->num_kv_heads;
                uint32_t src_head_dim = src->head_dim ? src->head_dim : cfg->head_dim;
                if (src_kv_heads != l_kv_heads || src_head_dim != l_head_dim) return 0;
                if (ld->sliding_window == 0u && src->sliding_window > 0u) return 0;
                if (src->sliding_window > 0u && ld->sliding_window > src->sliding_window) return 0;
            } else {
                if (!ld->k_w || !ld->v_w ||
                    !cg_resolve_slot_spec(cfg, ld, CG_SLOT_K, &k_sp) ||
                    !cg_resolve_slot_spec(cfg, ld, CG_SLOT_V, &v_sp) ||
                    (cg_spec_has_scales(k_sp) && !ld->k_s) ||
                    (cg_spec_has_scales(v_sp) && !ld->v_s)) {
                    return 0;
                }
            }
        } else {
            return 0;
        }
        uint32_t eff_moe = 0u, has_dense = 0u;
        cg_resolve_layer_roles(cfg, ld, &eff_moe, &has_dense);
        if (has_dense) {
            CgWeightSpec g_sp, u_sp, d_sp;
            if (!ld->gate_w || !ld->up_w || !ld->down_w ||
                !cg_resolve_slot_spec(cfg, ld, CG_SLOT_GATE, &g_sp) ||
                !cg_resolve_slot_spec(cfg, ld, CG_SLOT_UP, &u_sp) ||
                !cg_resolve_slot_spec(cfg, ld, CG_SLOT_DOWN, &d_sp) ||
                (cg_spec_has_scales(g_sp) && !ld->gate_s) ||
                (cg_spec_has_scales(u_sp) && !ld->up_s) ||
                (cg_spec_has_scales(d_sp) && !ld->down_s)) {
                return 0;
            }
        } else if (eff_moe == PRISM_METAL_MOE_NONE && cfg->qwen4_hc_count == 0u) {
            return 0;
        }
        if (ld->moe_external_tiered != 0u) {
            if (cfg->moe_num_experts == 0u || !ld->moe_router_proj_w) return 0;
            CgWeightSpec gu_sp, up_sp, dn_sp;
            if (!cg_resolve_moe_specs_ext(ld, &gu_sp, &up_sp, &dn_sp) ||
                gu_sp.mode != PRISM_METAL_QUANT_GGML || dn_sp.mode != PRISM_METAL_QUANT_GGML ||
                (ld->moe_split_gate_up != 0u && up_sp.mode != PRISM_METAL_QUANT_GGML)) {
                return 0;
            }
        }
    }

    PRISM_MUTEX_LOCK(&g_cg_mutex);
    if (!cg_ensure_iq_tables_uploaded_unlocked()) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return 0;
    }
    int slot = -1;
    for (int i = 0; i < CUDA_GRAPH_MAX_MODELS; ++i) {
        if (!g_cg_models[i]) { slot = i; break; }
    }
    if (slot < 0) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return 0;
    }

    CudaGraphModel* m = (CudaGraphModel*)calloc(1, sizeof(CudaGraphModel));
    if (!m) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0; }
    m->q4_ple_layer_idx = -1;
    m->cfg = *cfg;
    if ((m->cfg.attn_flags & PRISM_ATTN_FLAG_GPT_OSS_SWIGLU) != 0u &&
        m->cfg.act_kind == PRISM_METAL_ACT_SWIGLU) {
        m->cfg.act_kind = CG_ACT_GPT_OSS_SWIGLU;
    }
    m->has_gdn = (int)has_gdn;
    m->kv_cache_dtype = cfg->kv_cache_dtype;
    m->kv_slot_count = cg_resolve_kv_slots(cfg->kv_slot_count);
    m->active_kv_slot = 0u;
    m->rope_attn_factor = (cfg->rope_attn_factor > 0.0f) ? cfg->rope_attn_factor : 1.0f;
    m->moe_pinned_budget_bytes = cg_effective_moe_pinned_budget_unlocked();
    if (cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking) != cudaSuccess) {
        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
    }
    {
        int dev_id = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev_id) != cudaSuccess) dev_id = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev_id) == cudaSuccess) {
            m->sm_arch = maj * 10 + min;
        }
    }

    uint32_t h = cfg->hidden_size;
    uint32_t gs = cfg->group_size;
    uint32_t g_h = (h + gs - 1u) / gs;
    const char* env_vram_mb = getenv("PRISM_VRAM_BUDGET_MB");

    size_t est_dense_bytes = 0u;
    for (uint32_t dl = 0u; dl < cfg->num_layers; ++dl) {
        uint32_t dl_moe = 0u, dl_has_dense = 0u;
        cg_resolve_layer_roles(cfg, &layers[dl], &dl_moe, &dl_has_dense);
        if (!dl_has_dense) continue;
        uint32_t d_inter = layers[dl].inter_dim ? layers[dl].inter_dim : cfg->intermediate_size;
        CgWeightSpec g_sp, u_sp, d_sp;
        if (cg_resolve_slot_spec(cfg, &layers[dl], CG_SLOT_GATE, &g_sp) &&
            cg_resolve_slot_spec(cfg, &layers[dl], CG_SLOT_UP, &u_sp) &&
            cg_resolve_slot_spec(cfg, &layers[dl], CG_SLOT_DOWN, &d_sp)) {
            est_dense_bytes += cg_spec_weight_bytes_25(g_sp, d_inter, h)
                + cg_spec_scale_bytes(g_sp, d_inter, h, gs)
                + cg_spec_weight_bytes_25(u_sp, d_inter, h)
                + cg_spec_scale_bytes(u_sp, d_inter, h, gs)
                + cg_spec_weight_bytes_25(d_sp, h, d_inter)
                + cg_spec_scale_bytes(d_sp, h, d_inter, gs);
        }
    }

    if (lm_head_w) {
        if (!cg_make_weight_spec(lm_head_quant_mode, cfg->lm_head_ggml_type, &m->lm_head_spec) ||
            !cg_upload_weight_and_scales(m->lm_head_spec, cfg->vocab_size, h, gs, lm_head_w, lm_head_s, &m->lm_head_w, &m->lm_head_s)) {
            cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
        }
        m->lm_head_is_w4 = (m->lm_head_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
        m->lm_head_no_wht = cg_spec_uses_wht(m->lm_head_spec) ? 0u : 1u;
        m->has_separate_lm_head = 1u;
    }

    if (embed_tokens != NULL) {
        size_t embed_count = (size_t)cfg->vocab_size * h;
        size_t embed_f16_bytes = embed_count * sizeof(__half);
        size_t pre_free_v = 0u, pre_total_v = 0u;
        if (cudaMemGetInfo(&pre_free_v, &pre_total_v) != cudaSuccess) {
            pre_free_v = 0u;
            pre_total_v = 0u;
            (void)cudaGetLastError();
        }
        if (env_vram_mb && env_vram_mb[0] != '\0' && pre_total_v > pre_free_v) {
            unsigned long long cap_mb = strtoull(env_vram_mb, NULL, 10);
            if (cap_mb > 0ull) {
                size_t cap_bytes = (size_t)cap_mb * 1024ull * 1024ull;
                size_t used_vram = pre_total_v - pre_free_v;
                size_t budget_rem = (cap_bytes > used_vram) ? (cap_bytes - used_vram) : 0u;
                if (budget_rem < pre_free_v) pre_free_v = budget_rem;
            }
        }
        int want_host_mapped_embed = (m->lm_head_w != NULL && pre_free_v > 0u &&
                                      ((uint64_t)est_dense_bytes + (uint64_t)embed_f16_bytes >
                                       ((uint64_t)pre_free_v * 80ull) / 100ull)) ? 1 : 0;
        if (want_host_mapped_embed &&
            cg_upload_f16_from_f32_host_mapped(embed_tokens, embed_count, &m->embed_f16_host, &m->embed_f16)) {
            m->embed_f16_is_host_mapped = 1u;
        } else {
            m->embed_f16 = cg_upload_f16_from_f32(embed_tokens, embed_count);
            m->embed_f16_is_host_mapped = 0u;
        }
    } else {
        m->embed_f16 = NULL;
        m->embed_f16_host = NULL;
        m->embed_f16_is_host_mapped = 0u;
    }
    m->final_norm = (float*)cg_upload_raw(final_norm, (size_t)h * sizeof(float));
    if ((!m->embed_f16 && !allow_deferred_ggml_embed) || !m->final_norm ||
        !cg_upload_rope_tables(cfg->rope_inv_freq_len, cfg->rope_inv_freq_global, cfg->rope_inv_freq_local,
                               &m->rope_inv_freq_global, &m->rope_inv_freq_local)) {
        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
    }
    if (!lm_head_w && embed_tokens != NULL && cfg->vocab_size >= 65536u && (h % gs) == 0u && cfg->moe_num_experts == 0u) {
        /* Quantize tied large-vocab lm_head to W8 (group_size=64, no WHT) to halve GDDR7 decode traffic */
        size_t w8_bytes = (size_t)cfg->vocab_size * h;
        size_t s_elems = (size_t)cfg->vocab_size * g_h;
        size_t free_v = 0, total_v = 0;
        cudaMemGetInfo(&free_v, &total_v);
        size_t lm_vram_reserve = cg_compute_dynamic_vram_reserve(cfg, layers, 0u, total_v);
        /* Skip duplicate W8 lm_head copy if Dense MLP layers will need partial host offload:
         * keeping embed_f16 tied saves ~1.4 GB VRAM for ~7 extra resident Dense layers. */
        if (free_v > w8_bytes + s_elems * sizeof(__half) + lm_vram_reserve + est_dense_bytes) {
            int8_t* tmp_w = (int8_t*)malloc(w8_bytes);
            __half* tmp_s = (__half*)malloc(s_elems * sizeof(__half));
            if (tmp_w && tmp_s) {
                for (uint32_t v = 0u; v < cfg->vocab_size; ++v) {
                    const float* row = embed_tokens + (size_t)v * h;
                    int8_t* wrow = tmp_w + (size_t)v * h;
                    __half* srow = tmp_s + (size_t)v * g_h;
                    for (uint32_t g = 0u; g < g_h; ++g) {
                        uint32_t base = g * gs;
                        float amax = 0.0f;
                        for (uint32_t j = 0u; j < gs; ++j) {
                            float av = fabsf(row[base + j]);
                            if (av > amax) amax = av;
                        }
                        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
                        float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                        srow[g] = __float2half(sc);
                        for (uint32_t j = 0u; j < gs; ++j) {
                            int q = (int)lrintf(row[base + j] * inv);
                            if (q > 127) q = 127;
                            if (q < -127) q = -127;
                            wrow[base + j] = (int8_t)q;
                        }
                    }
                }
                m->lm_head_w = (uint8_t*)cg_upload_raw(tmp_w, w8_bytes);
                m->lm_head_s = cg_upload_raw(tmp_s, s_elems * sizeof(__half));
                if (m->lm_head_w && m->lm_head_s) {
                    m->lm_head_spec.mode = PRISM_METAL_QUANT_W8;
                    m->lm_head_spec.ggml_kind = 0u;
                    m->lm_head_is_w4 = 0u;
                    m->lm_head_no_wht = 1u;
                    m->has_separate_lm_head = 1u;
                } else {
                    cudaFree(m->lm_head_w); cudaFree(m->lm_head_s);
                    m->lm_head_w = NULL; m->lm_head_s = NULL;
                }
            }
            free(tmp_w);
            free(tmp_s);
        }
    }

    m->layers = (CudaLayerState*)calloc(cfg->num_layers, sizeof(CudaLayerState));
    if (!m->layers) { cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0; }

    uint32_t max_q_dim = 0u, max_kv_dim = 0u, max_inter = cfg->intermediate_size, max_hd = cfg->head_dim;
    uint32_t moe_vram_layers = 0u, moe_host_layers = 0u, cacheable_host_layers = 0u, moe_pageable_layers = 0u, moe_ext_layers = 0u;
    uint32_t dense_vram_layers = 0u, dense_host_layers = 0u, dense_pageable_layers = 0u;
    uint32_t gdn_fused_layers = 0u, gdn_unfused_layers = 0u;
    const char* env_force_dense_host = getenv("PRISM_DENSE_FORCE_HOST_OFFLOAD");
    int force_dense_host = (env_force_dense_host && env_force_dense_host[0] == '1') ? 1 : 0;
    int dense_offload_confirmed = 0;
    if (m->kv_slot_count == 1u && est_dense_bytes > 0u) {
        size_t init_free_v = 0u, init_total_v = 0u;
        if (cudaMemGetInfo(&init_free_v, &init_total_v) == cudaSuccess) {
            if (env_vram_mb && env_vram_mb[0] != '\0' && init_total_v > init_free_v) {
                unsigned long long cap_mb = strtoull(env_vram_mb, NULL, 10);
                if (cap_mb > 0ull) {
                    size_t cap_bytes = (size_t)cap_mb * 1024ull * 1024ull;
                    size_t used_vram = init_total_v - init_free_v;
                    size_t budget_rem = (cap_bytes > used_vram) ? (cap_bytes - used_vram) : 0u;
                    if (budget_rem < init_free_v) init_free_v = budget_rem;
                }
            }
            size_t kv_b0 = 0u, attn_b0 = 0u;
            cg_estimate_kv_and_attn_vram(cfg, layers, 0u, &kv_b0, &attn_b0);
            const size_t tight_non_kv = 448ull * 1024ull * 1024ull;
            if (force_dense_host ||
                est_dense_bytes > init_free_v ||
                (est_dense_bytes + kv_b0 + attn_b0 + tight_non_kv > init_free_v)) {
                dense_offload_confirmed = 1;
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    size_t max_dense_stage_w = 0u, max_dense_stage_s = 0u;
    for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
        const PrismMetalLayerDesc* ld = &layers[l];
        CudaLayerState* lb = &m->layers[l];
        lb->layer_kind = ld->layer_kind;
        lb->sliding_window = ld->sliding_window;
        lb->num_kv_heads = ld->num_kv_heads ? ld->num_kv_heads : cfg->num_kv_heads;
        lb->head_dim = ld->head_dim ? ld->head_dim : cfg->head_dim;
        lb->partial_rotary_dim = (ld->partial_rotary_dim == 0xFFFFFFFFu) ? cfg->partial_rotary_dim : ld->partial_rotary_dim;
        lb->is_nope = (lb->partial_rotary_dim == PRISM_METAL_PARTIAL_ROTARY_NOPE) ? 1u : 0u;
        lb->inter_dim = ld->inter_dim ? ld->inter_dim : cfg->intermediate_size;
        lb->kv_source_layer = ld->kv_source_layer;
        lb->rope_theta = (ld->rope_theta > 0.0f) ? ld->rope_theta : cfg->rope_theta;
        lb->layer_scalar = (ld->layer_scalar > 0.0f) ? ld->layer_scalar : 1.0f;

        uint32_t q_dim = cfg->num_q_heads * lb->head_dim;
        uint32_t kv_dim = lb->num_kv_heads * lb->head_dim;
        uint32_t q_out_dim = cfg->attn_output_gate ? (q_dim * 2u) : q_dim;
        if (q_dim > max_q_dim) max_q_dim = q_dim;
        if (kv_dim > max_kv_dim) max_kv_dim = kv_dim;
        if (lb->inter_dim > max_inter) max_inter = lb->inter_dim;
        if (lb->head_dim > max_hd) max_hd = lb->head_dim;

        lb->w4_mask = 0u;
        for (uint32_t s = 0u; s < 12u; ++s) {
            if (cg_resolve_slot_spec(cfg, ld, s, &lb->slot_specs[s])) {
                if (lb->slot_specs[s].mode == PRISM_METAL_QUANT_W4_HADAMARD_128) lb->w4_mask |= (1u << s);
            }
        }
        cg_resolve_layer_roles(cfg, ld, &lb->eff_moe_mode, &lb->has_dense_mlp);

        if (ld->input_norm) lb->input_norm = (float*)cg_upload_raw(ld->input_norm, (size_t)h * sizeof(float));
        if (ld->post_attn_norm) lb->post_attn_norm = (float*)cg_upload_raw(ld->post_attn_norm, (size_t)h * sizeof(float));
        if (ld->attn_post_norm) lb->attn_post_norm = (float*)cg_upload_raw(ld->attn_post_norm, (size_t)h * sizeof(float));
        if (ld->mlp_post_norm) lb->mlp_post_norm = (float*)cg_upload_raw(ld->mlp_post_norm, (size_t)h * sizeof(float));
        {
            uint32_t qn_len = ld->q_norm_len ? ld->q_norm_len : lb->head_dim;
            uint32_t kn_len = ld->k_norm_len ? ld->k_norm_len : lb->head_dim;
            lb->q_norm_len = ld->q_norm ? qn_len : 0u;
            lb->k_norm_len = ld->k_norm ? kn_len : 0u;
            if (ld->q_norm) lb->q_norm = (float*)cg_upload_raw(ld->q_norm, (size_t)qn_len * sizeof(float));
            if (ld->k_norm) lb->k_norm = (float*)cg_upload_raw(ld->k_norm, (size_t)kn_len * sizeof(float));
            if ((ld->q_norm && !lb->q_norm) || (ld->k_norm && !lb->k_norm)) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
        }
        if (ld->attn_sinks) {
            lb->attn_sinks = (float*)cg_upload_raw(ld->attn_sinks, (size_t)cfg->num_q_heads * sizeof(float));
            if (!lb->attn_sinks) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
        }

        int is_kv_shared = (lb->kv_source_layer >= 0);
        if (lb->layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) {
            uint32_t nk = cfg->gdn_num_k_heads, kd = cfg->gdn_k_head_dim;
            uint32_t nv = cfg->gdn_num_v_heads, vd = cfg->gdn_v_head_dim;
            uint32_t conv_dim = 2u * nk * kd + nv * vd, val_dim = nv * vd;
            if (cg_spec_equal(lb->slot_specs[CG_SLOT_GDN_QKV], lb->slot_specs[CG_SLOT_GDN_Z]) &&
                cg_spec_equal(lb->slot_specs[CG_SLOT_GDN_Z], lb->slot_specs[CG_SLOT_GDN_A]) &&
                cg_spec_equal(lb->slot_specs[CG_SLOT_GDN_A], lb->slot_specs[CG_SLOT_GDN_B]) &&
                ld->gdn_in_proj_qkv_w && ld->gdn_in_proj_z_w && ld->gdn_in_proj_a_w && ld->gdn_in_proj_b_w) {
                (void)cg_upload_fused_gdn_in(lb, ld, lb->slot_specs[CG_SLOT_GDN_QKV], conv_dim, val_dim, nv, h, gs);
            }
            if (lb->gdn_in_fused) {
                gdn_fused_layers++;
            } else {
                gdn_unfused_layers++;
                if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_GDN_QKV], conv_dim, h, gs, ld->gdn_in_proj_qkv_w, ld->gdn_in_proj_qkv_s, &lb->gdn_qkv_w, &lb->gdn_qkv_s) ||
                    !cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_GDN_Z], val_dim, h, gs, ld->gdn_in_proj_z_w, ld->gdn_in_proj_z_s, &lb->gdn_z_w, &lb->gdn_z_s) ||
                    !cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_GDN_A], nv, h, gs, ld->gdn_in_proj_a_w, ld->gdn_in_proj_a_s, &lb->gdn_a_w, &lb->gdn_a_s) ||
                    !cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_GDN_B], nv, h, gs, ld->gdn_in_proj_b_w, ld->gdn_in_proj_b_s, &lb->gdn_b_w, &lb->gdn_b_s)) {
                    cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                }
            }
            if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_GDN_OUT], h, val_dim, gs, ld->gdn_out_proj_w, ld->gdn_out_proj_s, &lb->gdn_out_w, &lb->gdn_out_s)) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
            lb->gdn_conv1d_w = (float*)cg_upload_raw(ld->gdn_conv1d_weight, (size_t)conv_dim * cfg->gdn_conv_kernel * sizeof(float));
            lb->gdn_a_log = (float*)cg_upload_raw(ld->gdn_a_log, (size_t)nv * sizeof(float));
            lb->gdn_dt_bias = (float*)cg_upload_raw(ld->gdn_dt_bias, (size_t)nv * sizeof(float));
            lb->gdn_norm_w = (float*)cg_upload_raw(ld->gdn_norm_weight, (size_t)vd * sizeof(float));
            uint32_t sl = (cfg->gdn_conv_kernel > 1u) ? (cfg->gdn_conv_kernel - 1u) : 1u;
            size_t conv_slot_elems = (size_t)conv_dim * (size_t)sl;
            size_t ssm_slot_elems = (size_t)nv * (size_t)kd * (size_t)vd;
            uint32_t kv_slots = (m->kv_slot_count > 0u) ? m->kv_slot_count : 1u;
            lb->gdn_conv_slot_elems = conv_slot_elems;
            lb->gdn_ssm_slot_elems = ssm_slot_elems;
            lb->gdn_conv_state = (float*)cg_alloc_zero((size_t)kv_slots * conv_slot_elems * sizeof(float));
            lb->gdn_ssm_state = (float*)cg_alloc_zero((size_t)kv_slots * ssm_slot_elems * sizeof(float));
            if (!lb->gdn_conv1d_w || !lb->gdn_a_log || !lb->gdn_dt_bias || !lb->gdn_norm_w ||
                !lb->gdn_conv_state || !lb->gdn_ssm_state) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
        } else {
            if (!is_kv_shared &&
                cg_spec_equal(lb->slot_specs[CG_SLOT_Q], lb->slot_specs[CG_SLOT_K]) &&
                cg_spec_equal(lb->slot_specs[CG_SLOT_K], lb->slot_specs[CG_SLOT_V]) &&
                ld->q_w && ld->k_w && ld->v_w) {
                (void)cg_upload_fused_qkv(lb, ld, lb->slot_specs[CG_SLOT_Q], q_out_dim, kv_dim, h, gs);
            }
            if (!lb->qkv_fused) {
                if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_Q], q_out_dim, h, gs, ld->q_w, ld->q_s, &lb->q_w, &lb->q_s)) {
                    fprintf(stderr, "[prism_hal_cuda] attn q_w alloc failed at layer %u\n", l);
                    cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                }
                if (ld->q_b) {
                    lb->q_b = (float*)cg_upload_raw(ld->q_b, (size_t)q_out_dim * sizeof(float));
                    if (!lb->q_b) { cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0; }
                }
                if (!is_kv_shared) {
                    if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_K], kv_dim, h, gs, ld->k_w, ld->k_s, &lb->k_w, &lb->k_s) ||
                        !cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_V], kv_dim, h, gs, ld->v_w, ld->v_s, &lb->v_w, &lb->v_s)) {
                        fprintf(stderr, "[prism_hal_cuda] attn k/v_w alloc failed at layer %u\n", l);
                        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                    }
                    if (ld->k_b) lb->k_b = (float*)cg_upload_raw(ld->k_b, (size_t)kv_dim * sizeof(float));
                    if (ld->v_b) lb->v_b = (float*)cg_upload_raw(ld->v_b, (size_t)kv_dim * sizeof(float));
                    if ((ld->k_b && !lb->k_b) || (ld->v_b && !lb->v_b)) {
                        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                    }
                }
            }
            if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_O], h, q_dim, gs, ld->o_w, ld->o_s, &lb->o_w, &lb->o_s)) {
                fprintf(stderr, "[prism_hal_cuda] attn o_w alloc failed at layer %u\n", l);
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
            if (ld->o_b) lb->o_b = (float*)cg_upload_raw(ld->o_b, (size_t)h * sizeof(float));
        }

        if (lb->has_dense_mlp) {
            size_t dense_bytes =
                cg_spec_weight_bytes_25(lb->slot_specs[CG_SLOT_GATE], lb->inter_dim, h) +
                cg_spec_scale_bytes(lb->slot_specs[CG_SLOT_GATE], lb->inter_dim, h, gs) +
                cg_spec_weight_bytes_25(lb->slot_specs[CG_SLOT_UP], lb->inter_dim, h) +
                cg_spec_scale_bytes(lb->slot_specs[CG_SLOT_UP], lb->inter_dim, h, gs) +
                cg_spec_weight_bytes_25(lb->slot_specs[CG_SLOT_DOWN], h, lb->inter_dim) +
                cg_spec_scale_bytes(lb->slot_specs[CG_SLOT_DOWN], h, lb->inter_dim, gs);
            size_t d_free = 0u, d_total = 0u;
            if (cudaMemGetInfo(&d_free, &d_total) != cudaSuccess) {
                d_free = 0u;
                d_total = 0u;
            }
            if (env_vram_mb && env_vram_mb[0] != '\0' && d_total > d_free) {
                unsigned long long cap_mb = strtoull(env_vram_mb, NULL, 10);
                if (cap_mb > 0ull) {
                    size_t cap_bytes = (size_t)cap_mb * 1024ull * 1024ull;
                    size_t used_vram = d_total - d_free;
                    size_t budget_rem = (cap_bytes > used_vram) ? (cap_bytes - used_vram) : 0u;
                    if (budget_rem < d_free) d_free = budget_rem;
                }
            }
            size_t d_reserve = cg_compute_dynamic_vram_reserve(cfg, layers, l, d_total, dense_offload_confirmed);
            int dense_fits_vram = (!force_dense_host && d_free > dense_bytes + d_reserve) ? 1 : 0;

            if (dense_fits_vram) {
                if (cg_spec_equal(lb->slot_specs[CG_SLOT_GATE], lb->slot_specs[CG_SLOT_UP]) && ld->gate_w && ld->up_w) {
                    (void)cg_upload_fused_gate_up(lb, ld, lb->slot_specs[CG_SLOT_GATE], lb->inter_dim, h, gs);
                }
                if (!lb->gate_up_fused) {
                    if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_GATE], lb->inter_dim, h, gs, ld->gate_w, ld->gate_s, &lb->gate_w, &lb->gate_s) ||
                        !cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_UP], lb->inter_dim, h, gs, ld->up_w, ld->up_s, &lb->up_w, &lb->up_s)) {
                        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                    }
                }
                if (!cg_upload_weight_and_scales(lb->slot_specs[CG_SLOT_DOWN], h, lb->inter_dim, gs, ld->down_w, ld->down_s, &lb->down_w, &lb->down_s)) {
                    cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                }
                lb->has_down_w = 1u;
                dense_vram_layers++;
            } else {
                /* Dense Partial Layer Offload: allocate Portable Pinned-RAM (for high-speed 2-slot async DMA
                 * staging over copy_stream) up to safe RAM budget; fall back to Pageable RAM + staging
                 * if OS pinned memory is exhausted so 30B+ Dense models never OOM. */
                uint64_t pinned_cap = m->moe_pinned_budget_bytes;
                int has_pinned_override = cg_has_pinned_budget_override_unlocked();
#ifdef _WIN32
                const int is_wddm_dense_cap = 1;
#else
                const int is_wddm_dense_cap = cg_is_wsl2_runtime();
#endif
                if (is_wddm_dense_cap && !has_pinned_override) {
                    uint64_t total_ram = 0ull, free_ram = 0ull;
                    cg_query_host_ram_bytes(&total_ram, &free_ram);
                    const uint64_t eight_gib = 8192ull * 1024ull * 1024ull;
                    const uint64_t ten_gib = 10ull * 1024ull * 1024ull * 1024ull;
                    const uint64_t two_gib = 2048ull * 1024ull * 1024ull;
                    uint64_t headroom_cap = (total_ram > ten_gib) ? (total_ram - ten_gib) : two_gib;
                    uint64_t half_free = (free_ram > 0ull) ? (free_ram / 2ull) : two_gib;
                    uint64_t wddm_dense_pin_cap = eight_gib;
                    if (half_free < wddm_dense_pin_cap) wddm_dense_pin_cap = half_free;
                    if (headroom_cap < wddm_dense_pin_cap) wddm_dense_pin_cap = headroom_cap;
                    pinned_cap = wddm_dense_pin_cap;
                }
                int try_pinned = has_pinned_override
                    ? ((pinned_cap >= g_moe_pinned_allocated_bytes &&
                        (uint64_t)dense_bytes <= (pinned_cap - g_moe_pinned_allocated_bytes)) ? 1 : 0)
                    : ((pinned_cap == 0ull ||
                        (pinned_cap >= g_moe_pinned_allocated_bytes &&
                         (uint64_t)dense_bytes <= (pinned_cap - g_moe_pinned_allocated_bytes))) ? 1 : 0);
                int pinned_ok = 0;
                if (try_pinned) {
                    if (cg_upload_weight_and_scales_host_pinned(lb->slot_specs[CG_SLOT_GATE], lb->inter_dim, h, gs, ld->gate_w, ld->gate_s, &lb->dense_host_ptrs[0], &lb->dense_host_ptrs[1], &lb->dense_host_bytes[0], &lb->dense_host_bytes[1]) &&
                        cg_upload_weight_and_scales_host_pinned(lb->slot_specs[CG_SLOT_UP], lb->inter_dim, h, gs, ld->up_w, ld->up_s, &lb->dense_host_ptrs[2], &lb->dense_host_ptrs[3], &lb->dense_host_bytes[2], &lb->dense_host_bytes[3]) &&
                        cg_upload_weight_and_scales_host_pinned(lb->slot_specs[CG_SLOT_DOWN], h, lb->inter_dim, gs, ld->down_w, ld->down_s, &lb->dense_host_ptrs[4], &lb->dense_host_ptrs[5], &lb->dense_host_bytes[4], &lb->dense_host_bytes[5])) {
                        pinned_ok = 1;
                    } else {
                        for (int dp = 0; dp < 6; ++dp) {
                            if (lb->dense_host_ptrs[dp]) {
                                cudaFreeHost(lb->dense_host_ptrs[dp]);
                                lb->dense_host_ptrs[dp] = NULL;
                            }
                            lb->dense_host_bytes[dp] = 0u;
                        }
                    }
                }
                if (pinned_ok) {
                    lb->dense_on_host = 1u;
                    size_t sum_pinned = 0u;
                    for (int dp = 0; dp < 6; ++dp) sum_pinned += lb->dense_host_bytes[dp];
                    lb->dense_host_pinned_bytes = sum_pinned;
                    g_moe_pinned_allocated_bytes += (uint64_t)sum_pinned;
                    m->moe_pinned_allocated_bytes += (uint64_t)sum_pinned;
                    for (int s = 0; s < 3; ++s) {
                        if (lb->dense_host_bytes[s * 2] > max_dense_stage_w) max_dense_stage_w = lb->dense_host_bytes[s * 2];
                        if (lb->dense_host_bytes[s * 2 + 1] > max_dense_stage_s) max_dense_stage_s = lb->dense_host_bytes[s * 2 + 1];
                    }
                    dense_host_layers++;
                } else {
                    if (!cg_upload_weight_and_scales_host_pageable(lb->slot_specs[CG_SLOT_GATE], lb->inter_dim, h, gs, ld->gate_w, ld->gate_s, &lb->dense_host_ptrs[0], &lb->dense_host_ptrs[1], &lb->dense_host_bytes[0], &lb->dense_host_bytes[1]) ||
                        !cg_upload_weight_and_scales_host_pageable(lb->slot_specs[CG_SLOT_UP], lb->inter_dim, h, gs, ld->up_w, ld->up_s, &lb->dense_host_ptrs[2], &lb->dense_host_ptrs[3], &lb->dense_host_bytes[2], &lb->dense_host_bytes[3]) ||
                        !cg_upload_weight_and_scales_host_pageable(lb->slot_specs[CG_SLOT_DOWN], h, lb->inter_dim, gs, ld->down_w, ld->down_s, &lb->dense_host_ptrs[4], &lb->dense_host_ptrs[5], &lb->dense_host_bytes[4], &lb->dense_host_bytes[5])) {
                        fprintf(stderr, "[prism_hal_cuda] dense pageable host alloc failed at layer %u (dense_bytes=%.1f MB)\n",
                                l, (double)dense_bytes / (1024.0 * 1024.0));
                        fflush(stderr);
                        for (int dp = 0; dp < 6; ++dp) {
                            free(lb->dense_host_ptrs[dp]);
                            lb->dense_host_ptrs[dp] = NULL;
                        }
                        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                    }
                    lb->dense_on_host = 2u;
                    for (int s = 0; s < 3; ++s) {
                        if (lb->dense_host_bytes[s * 2] > max_dense_stage_w) max_dense_stage_w = lb->dense_host_bytes[s * 2];
                        if (lb->dense_host_bytes[s * 2 + 1] > max_dense_stage_s) max_dense_stage_s = lb->dense_host_bytes[s * 2 + 1];
                    }
                    dense_pageable_layers++;
                }
            }
        }

        if (cfg->ple_dim > 0u && ld->ple_gate_w && ld->ple_proj_w && ld->ple_post_norm) {
            uint32_t pd = cfg->ple_dim;
            int pg_ok = PRISM_METAL_SLOT_IS_SET(ld->ple_gate_w4)
                ? cg_make_weight_spec(PRISM_METAL_SLOT_MODE(ld->ple_gate_w4), PRISM_METAL_SLOT_GGML_TYPE(ld->ple_gate_w4), &lb->ple_gate_spec)
                : cg_make_weight_spec(ld->ple_gate_w4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u, &lb->ple_gate_spec);
            int pp_ok = PRISM_METAL_SLOT_IS_SET(ld->ple_proj_w4)
                ? cg_make_weight_spec(PRISM_METAL_SLOT_MODE(ld->ple_proj_w4), PRISM_METAL_SLOT_GGML_TYPE(ld->ple_proj_w4), &lb->ple_proj_spec)
                : cg_make_weight_spec(ld->ple_proj_w4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u, &lb->ple_proj_spec);
            lb->ple_gate_w4 = (lb->ple_gate_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
            lb->ple_proj_w4 = (lb->ple_proj_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
            lb->ple_post_norm = (float*)cg_upload_raw(ld->ple_post_norm, (size_t)h * sizeof(float));
            if (!pg_ok || !pp_ok || !lb->ple_post_norm ||
                !cg_upload_weight_and_scales(lb->ple_gate_spec, pd, h, gs, ld->ple_gate_w, ld->ple_gate_s, &lb->ple_gate_w, &lb->ple_gate_s) ||
                !cg_upload_weight_and_scales(lb->ple_proj_spec, h, pd, gs, ld->ple_proj_w, ld->ple_proj_s, &lb->ple_proj_w, &lb->ple_proj_s)) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
            lb->has_ple_weights = 1u;
        }

        if (lb->eff_moe_mode != PRISM_METAL_MOE_NONE) {
            if (!cg_upload_moe_layer(m, cfg, layers, l, ld, lb,
                                     &moe_vram_layers, &moe_host_layers, &moe_pageable_layers, &moe_ext_layers)) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
            if (lb->moe_on_host && !lb->moe_external_tiered) cacheable_host_layers++;
        }

        if (!is_kv_shared && lb->layer_kind == PRISM_METAL_LAYER_FULL_ATTN) {
            uint32_t max_init_cap = (m->kv_slot_count >= 8u) ? 512u : ((m->kv_slot_count >= 2u) ? 1024u : 4096u);
            uint32_t init_cap = 0u;
            if (lb->sliding_window > 0u) {
                /* SWA ring buffers never dynamically grow; never clamp below min(sliding_window, max_seq_len). */
                uint32_t sw_cap = lb->sliding_window + 512u;
                init_cap = (sw_cap > cfg->max_seq_len) ? cfg->max_seq_len : sw_cap;
            } else {
                init_cap = (cfg->max_seq_len < max_init_cap) ? cfg->max_seq_len : max_init_cap;
            }
            if (init_cap == 0u) init_cap = 1u;
            size_t elem_bytes = cg_kv_elem_bytes(m->kv_cache_dtype);
            size_t kv_bytes = (size_t)m->kv_slot_count * (size_t)init_cap * kv_dim * elem_bytes;
            lb->kv_cap = init_cap;
            lb->k_cache = (int8_t*)cg_alloc_zero(kv_bytes);
            lb->v_cache = (int8_t*)cg_alloc_zero(kv_bytes);
            if (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8) {
                size_t sc_bytes = (size_t)m->kv_slot_count * (size_t)init_cap * lb->num_kv_heads * sizeof(__half);
                lb->k_scale = (__half*)cg_alloc_zero(sc_bytes);
                lb->v_scale = (__half*)cg_alloc_zero(sc_bytes);
            } else {
                lb->k_scale = NULL;
                lb->v_scale = NULL;
            }
            if (!lb->k_cache || !lb->v_cache ||
                (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8 && (!lb->k_scale || !lb->v_scale))) {
                fprintf(stderr, "[prism_hal_cuda] kv cache alloc failed at layer %u (kv_bytes=%.1f MB)\n",
                        l, (double)kv_bytes / (1024.0 * 1024.0));
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
        }
        if (cfg->qwen4_hc_count == 0u && (!lb->input_norm || !lb->post_attn_norm)) {
            cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
        }
    }
    cg_populate_next_ext_moe_layer_indices(m);

    if (has_gdn) {
        size_t B_gdn = CUDA_GRAPH_PREFILL_CHUNK;
        uint32_t conv_dim = 2u * cfg->gdn_num_k_heads * cfg->gdn_k_head_dim + cfg->gdn_num_v_heads * cfg->gdn_v_head_dim;
        uint32_t val_dim = cfg->gdn_num_v_heads * cfg->gdn_v_head_dim;
        uint32_t gdn_in_dim = conv_dim + val_dim + 2u * cfg->gdn_num_v_heads;
        if (gdn_fused_layers > 0u) {
            m->buf_gdn_in = (float*)cg_alloc_zero(B_gdn * gdn_in_dim * sizeof(float));
        }
        if (gdn_unfused_layers > 0u) {
            m->buf_gdn_qkv = (float*)cg_alloc_zero(B_gdn * conv_dim * sizeof(float));
            m->buf_gdn_z = (float*)cg_alloc_zero(B_gdn * val_dim * sizeof(float));
            m->buf_gdn_a = (float*)cg_alloc_zero(B_gdn * cfg->gdn_num_v_heads * sizeof(float));
            m->buf_gdn_b = (float*)cg_alloc_zero(B_gdn * cfg->gdn_num_v_heads * sizeof(float));
        }
        m->buf_gdn_out = (float*)cg_alloc_zero(B_gdn * val_dim * sizeof(float));
        if ((gdn_fused_layers > 0u && !m->buf_gdn_in) ||
            (gdn_unfused_layers > 0u && (!m->buf_gdn_qkv || !m->buf_gdn_z || !m->buf_gdn_a || !m->buf_gdn_b)) ||
            !m->buf_gdn_out) {
            cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
        }
    }

    size_t B = CUDA_GRAPH_PREFILL_CHUNK;
    m->has_ext_tiered_moe = (moe_ext_layers > 0u) ? 1u : 0u;
    m->has_dense_on_host = (dense_host_layers > 0u) ? 1u : 0u;
    m->has_dense_on_host_pageable = (dense_pageable_layers > 0u) ? 1u : 0u;
    if (m->has_dense_on_host || m->has_dense_on_host_pageable) {
        if (!m->copy_stream &&
            cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            fprintf(stderr, "[prism_hal_cuda] dense copy_stream create failed\n");
            cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
        }
        for (int s = 0; s < 2; ++s) {
            if (cudaEventCreateWithFlags(&m->dense_stage_ready[s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m->dense_stage_consumed[s], cudaEventDisableTiming) != cudaSuccess) {
                fprintf(stderr, "[prism_hal_cuda] dense staging event create failed (slot=%d)\n", s);
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
            if (max_dense_stage_w > 0u) {
                m->dense_stage_w[s] = (uint8_t*)cg_alloc_zero(max_dense_stage_w);
                if (!m->dense_stage_w[s]) {
                    fprintf(stderr, "[prism_hal_cuda] dense_stage_w[%d] alloc failed (%.1f MB)\n",
                            s, (double)max_dense_stage_w / (1024.0 * 1024.0));
                    cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                }
            }
            if (max_dense_stage_s > 0u) {
                m->dense_stage_s[s] = cg_alloc_zero(max_dense_stage_s);
                if (!m->dense_stage_s[s]) {
                    cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
                }
            }
        }
        m->dense_stage_w_cap = max_dense_stage_w;
        m->dense_stage_s_cap = max_dense_stage_s;
    }
    if (dense_host_layers > 0u || dense_pageable_layers > 0u || m->embed_f16_is_host_mapped != 0u) {
        uint32_t total_d = dense_vram_layers + dense_host_layers + dense_pageable_layers;
        fprintf(stderr,
                "[prism_hal_cuda] Dense MLP placement: %u/%u VRAM, %u pinned-dma, %u pageable-staged (2x stage=%.1f MB, embed_host_mapped=%u)\n",
                dense_vram_layers, total_d, dense_host_layers, dense_pageable_layers,
                (double)(2u * (max_dense_stage_w + max_dense_stage_s)) / (1024.0 * 1024.0),
                m->embed_f16_is_host_mapped);
        fflush(stderr);
    }
    if (cfg->moe_num_experts > 0u) {
        m->h_moe_dispatch_counts = (uint32_t*)calloc((size_t)cfg->moe_num_experts, sizeof(uint32_t));
        m->h_moe_dispatch_offsets = (uint32_t*)calloc((size_t)cfg->moe_num_experts, sizeof(uint32_t));
        m->h_moe_dispatch_cursor = (uint32_t*)calloc((size_t)cfg->moe_num_experts, sizeof(uint32_t));
        m->h_moe_dispatch_active_experts = (uint32_t*)calloc((size_t)cfg->moe_num_experts, sizeof(uint32_t));
        size_t packed_bytes = (1u + 3u * (size_t)cfg->moe_num_experts) * sizeof(uint32_t);
        m->d_moe_dispatch_packed = (uint32_t*)cg_alloc_zero(packed_bytes);
        if (cudaMallocHost(&m->h_moe_dispatch_packed, packed_bytes) != cudaSuccess) {
            m->h_moe_dispatch_packed = NULL;
        }
        if (!m->h_moe_dispatch_counts || !m->h_moe_dispatch_offsets ||
            !m->h_moe_dispatch_cursor || !m->h_moe_dispatch_active_experts) {
            cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
        }
        m->moe_dispatch_cap = cfg->moe_num_experts;
        fprintf(stderr,
                "[prism_hal_cuda] MoE placement: %u/%u VRAM, %u/%u host (%u pageable-staged, %u ext-tiered, pinned=%.1f/%.1f MB [%s])\n",
                moe_vram_layers, cfg->num_layers, moe_host_layers, cfg->num_layers, moe_pageable_layers,
                moe_ext_layers,
                (double)m->moe_pinned_allocated_bytes / (1024.0 * 1024.0),
                (double)m->moe_pinned_budget_bytes / (1024.0 * 1024.0),
                g_moe_pinned_budget_has_override ? "override" : "auto");
        m->buf_moe_router_in = (float*)cg_alloc_zero((size_t)h * sizeof(float));
        m->buf_moe_router_logits = (float*)cg_alloc_zero((size_t)cfg->moe_num_experts * sizeof(float));
        m->buf_moe_top_idx = (uint32_t*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(uint32_t));
        m->buf_moe_top_w = (float*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(float));
        m->buf_moe_h1 = (float*)cg_alloc_zero((size_t)h * sizeof(float));
        m->buf_moe_act = (float*)cg_alloc_zero((size_t)cfg->moe_top_k * cfg->moe_inter_dim * sizeof(float));
        m->buf_moe_out = (float*)cg_alloc_zero((size_t)h * sizeof(float));
        m->buf_moe_accum = (float*)cg_alloc_zero(B * (size_t)h * sizeof(float));
        m->buf_moe_slot_map = (int32_t*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(int32_t));
        m->buf_moe_need_fill = (uint32_t*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(uint32_t));
        (void)cudaMallocHost(&m->h_ext_descs, (size_t)cfg->moe_top_k * sizeof(CgExtExpertExecDesc));
        m->d_ext_descs = (CgExtExpertExecDesc*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(CgExtExpertExecDesc));
        if (!m->buf_moe_router_in || !m->buf_moe_router_logits || !m->buf_moe_top_idx ||
            !m->buf_moe_top_w || !m->buf_moe_h1 || !m->buf_moe_act || !m->buf_moe_out || !m->buf_moe_accum ||
            !m->buf_moe_slot_map || !m->buf_moe_need_fill || !m->h_ext_descs || !m->d_ext_descs) {
            cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
        }
        size_t max_gu_w_e = 0u, max_gu_s_e = 0u, max_dn_w_e = 0u, max_dn_s_e = 0u;
        size_t max_pg_gu_w_e = 0u, max_pg_gu_s_e = 0u, max_pg_dn_w_e = 0u, max_pg_dn_s_e = 0u;
        for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            if (!lb->moe_on_host || lb->moe_external_tiered) continue;
            uint32_t mi = cfg->moe_inter_dim;
            size_t gwe = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
            size_t gse = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
            size_t dwe = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
            size_t dse = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
            if (gwe > max_gu_w_e) max_gu_w_e = gwe;
            if (gse > max_gu_s_e) max_gu_s_e = gse;
            if (dwe > max_dn_w_e) max_dn_w_e = dwe;
            if (dse > max_dn_s_e) max_dn_s_e = dse;
            if (!lb->moe_host_is_pinned) {
                if (gwe > max_pg_gu_w_e) max_pg_gu_w_e = gwe;
                if (gse > max_pg_gu_s_e) max_pg_gu_s_e = gse;
                if (dwe > max_pg_dn_w_e) max_pg_dn_w_e = dwe;
                if (dse > max_pg_dn_s_e) max_pg_dn_s_e = dse;
            }
        }
        if (moe_host_layers > 0u) {
            if (cudaStreamCreateWithFlags(&m->prefetch_stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&m->prefetch_done_event, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m->lookahead_ready_event, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m->router_ready_event, cudaEventDisableTiming) != cudaSuccess) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
            m->buf_moe_lookahead_idx = (uint32_t*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(uint32_t));
            m->buf_moe_lookahead_slot_map = (int32_t*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(int32_t));
            m->buf_moe_lookahead_need_fill = (uint32_t*)cg_alloc_zero((size_t)cfg->moe_top_k * sizeof(uint32_t));

            /* Allocate tiny pinned HOST_STAGE zero-copy staging ring (2..4 chunks x 2 experts) */
            if (max_gu_w_e > 0u && max_dn_w_e > 0u) {
                const uint32_t try_caps[2] = { 4u, 2u };
                for (int tc = 0; tc < 2; ++tc) {
                    uint32_t cap = try_caps[tc];
                    size_t tot_experts = (size_t)cap * 2u;
                    void *p_gu_w = NULL, *p_gu_s = NULL, *p_dn_w = NULL, *p_dn_s = NULL;
                    void *d_gu_w = NULL, *d_gu_s = NULL, *d_dn_w = NULL, *d_dn_s = NULL;
                    if (cudaHostAlloc(&p_gu_w, tot_experts * max_gu_w_e, cudaHostAllocMapped) == cudaSuccess &&
                        cudaHostAlloc(&p_dn_w, tot_experts * max_dn_w_e, cudaHostAllocMapped) == cudaSuccess &&
                        (max_gu_s_e == 0u || cudaHostAlloc(&p_gu_s, tot_experts * max_gu_s_e, cudaHostAllocMapped) == cudaSuccess) &&
                        (max_dn_s_e == 0u || cudaHostAlloc(&p_dn_s, tot_experts * max_dn_s_e, cudaHostAllocMapped) == cudaSuccess) &&
                        cudaHostGetDevicePointer(&d_gu_w, p_gu_w, 0) == cudaSuccess &&
                        cudaHostGetDevicePointer(&d_dn_w, p_dn_w, 0) == cudaSuccess &&
                        (max_gu_s_e == 0u || cudaHostGetDevicePointer(&d_gu_s, p_gu_s, 0) == cudaSuccess) &&
                        (max_dn_s_e == 0u || cudaHostGetDevicePointer(&d_dn_s, p_dn_s, 0) == cudaSuccess)) {
                        int ev_ok = 1;
                        for (uint32_t ci = 0u; ci < cap; ++ci) {
                            if (cudaEventCreateWithFlags(&m->host_stage_events[ci], cudaEventDisableTiming) != cudaSuccess ||
                                cudaEventCreateWithFlags(&m->host_stage_copy_events[ci], cudaEventDisableTiming) != cudaSuccess) {
                                ev_ok = 0;
                                break;
                            }
                        }
                        if (ev_ok) {
                            m->host_stage_ring_cap = cap;
                            m->host_stage_gu_w_stride = max_gu_w_e;
                            m->host_stage_gu_s_stride = max_gu_s_e;
                            m->host_stage_dn_w_stride = max_dn_w_e;
                            m->host_stage_dn_s_stride = max_dn_s_e;
                            m->h_host_stage_gu_w = (uint8_t*)p_gu_w;
                            m->d_host_stage_gu_w = (uint8_t*)d_gu_w;
                            m->h_host_stage_gu_s = p_gu_s;
                            m->d_host_stage_gu_s = d_gu_s;
                            m->h_host_stage_dn_w = (uint8_t*)p_dn_w;
                            m->d_host_stage_dn_w = (uint8_t*)d_dn_w;
                            m->h_host_stage_dn_s = p_dn_s;
                            m->d_host_stage_dn_s = d_dn_s;
                            break;
                        }
                    }
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        if (m->host_stage_events[ci]) { cudaEventDestroy(m->host_stage_events[ci]); m->host_stage_events[ci] = NULL; }
                        if (m->host_stage_copy_events[ci]) { cudaEventDestroy(m->host_stage_copy_events[ci]); m->host_stage_copy_events[ci] = NULL; }
                    }
                    if (p_gu_w) cudaFreeHost(p_gu_w);
                    if (p_gu_s) cudaFreeHost(p_gu_s);
                    if (p_dn_w) cudaFreeHost(p_dn_w);
                    if (p_dn_s) cudaFreeHost(p_dn_s);
                    (void)cudaGetLastError();
                }
            }
        }
        if (moe_pageable_layers > 0u) {
            uint32_t tk = cfg->moe_top_k;
            uint32_t stage_ids[16];
            for (uint32_t k = 0u; k < tk && k < 16u; ++k) stage_ids[k] = k;
            m->buf_moe_stage_idx = (uint32_t*)cg_upload_raw(stage_ids, (size_t)tk * sizeof(uint32_t));
            (void)cudaMallocHost(&m->h_moe_top_idx, (size_t)tk * sizeof(uint32_t));
            (void)cudaMallocHost(&m->h_moe_slot_map, (size_t)tk * sizeof(int32_t));
            (void)cudaMallocHost(&m->h_moe_need_fill, (size_t)tk * sizeof(uint32_t));
            (void)cudaMallocHost(&m->h_moe_exec_slot_map, (size_t)tk * sizeof(int32_t));
            m->moe_stage_gu_w_cap = (size_t)tk * max_pg_gu_w_e;
            m->moe_stage_gu_s_cap = (size_t)tk * max_pg_gu_s_e;
            m->moe_stage_dn_w_cap = (size_t)tk * max_pg_dn_w_e;
            m->moe_stage_dn_s_cap = (size_t)tk * max_pg_dn_s_e;
            if (m->moe_stage_gu_w_cap > 0u) m->moe_stage_gu_w = (uint8_t*)cg_alloc_zero(m->moe_stage_gu_w_cap);
            if (m->moe_stage_gu_s_cap > 0u) m->moe_stage_gu_s = cg_alloc_zero(m->moe_stage_gu_s_cap);
            if (m->moe_stage_dn_w_cap > 0u) m->moe_stage_dn_w = (uint8_t*)cg_alloc_zero(m->moe_stage_dn_w_cap);
            if (m->moe_stage_dn_s_cap > 0u) m->moe_stage_dn_s = cg_alloc_zero(m->moe_stage_dn_s_cap);
            if (!m->buf_moe_stage_idx || !m->h_moe_top_idx || !m->h_moe_slot_map || !m->h_moe_need_fill ||
                !m->h_moe_exec_slot_map || !m->moe_stage_gu_w || !m->moe_stage_dn_w ||
                (m->moe_stage_gu_s_cap > 0u && !m->moe_stage_gu_s) ||
                (m->moe_stage_dn_s_cap > 0u && !m->moe_stage_dn_s)) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
        }
        if (!m->h_moe_top_idx) {
            (void)cudaMallocHost(&m->h_moe_top_idx, (size_t)cfg->moe_top_k * sizeof(uint32_t));
            if (!m->h_moe_top_idx) {
                cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
            }
        }
        /* Best-effort batched MoE prefill buffers + 2-slot CE DMA ping-pong (graceful fallback if tight VRAM). */
        {
            size_t free_v = 0u, total_v = 0u;
            size_t mi = cfg->moe_inter_dim;
            size_t need_batch = B * ((size_t)cfg->moe_num_experts + (size_t)cfg->moe_top_k * 4u + 4u * h + 3u * mi) * sizeof(float)
                              + 2u * (max_gu_w_e + max_gu_s_e + max_dn_w_e + max_dn_s_e);
            if (cudaMemGetInfo(&free_v, &total_v) == cudaSuccess && free_v > need_batch + 384ull * 1024ull * 1024ull) {
                size_t bt_cap = B * (size_t)cfg->moe_top_k;
                m->buf_moe_batch_router = (float*)cg_alloc_zero(B * (size_t)cfg->moe_num_experts * sizeof(float));
                m->buf_moe_batch_top_idx = (uint32_t*)cg_alloc_zero(bt_cap * sizeof(uint32_t));
                m->buf_moe_batch_top_w = (float*)cg_alloc_zero(bt_cap * sizeof(float));
                (void)cudaMallocHost(&m->h_moe_batch_top_idx, bt_cap * sizeof(uint32_t));
                (void)cudaMallocHost(&m->h_moe_batch_top_w, bt_cap * sizeof(float));
                m->buf_moe_bucket_tok = (uint32_t*)cg_alloc_zero(bt_cap * sizeof(uint32_t));
                m->buf_moe_bucket_w = (float*)cg_alloc_zero(bt_cap * sizeof(float));
                (void)cudaMallocHost(&m->h_moe_bucket_tok, bt_cap * sizeof(uint32_t));
                (void)cudaMallocHost(&m->h_moe_bucket_w, bt_cap * sizeof(float));
                m->buf_moe_batch_in = (float*)cg_alloc_zero(B * (size_t)h * sizeof(float));
                m->buf_moe_batch_x = (float*)cg_alloc_zero(B * (size_t)h * sizeof(float));
                m->buf_moe_batch_gu = (float*)cg_alloc_zero(B * (size_t)(2u * mi) * sizeof(float));
                m->buf_moe_batch_act = (float*)cg_alloc_zero(B * (size_t)mi * sizeof(float));
                m->buf_moe_batch_dn = (float*)cg_alloc_zero(B * (size_t)h * sizeof(float));
                m->buf_moe_batch_out = (float*)cg_alloc_zero(B * (size_t)h * sizeof(float));
                if (moe_host_layers > 0u && max_gu_w_e > 0u && max_dn_w_e > 0u) {
                    m->moe_batch_stage_gu_w_cap = max_gu_w_e;
                    m->moe_batch_stage_gu_s_cap = max_gu_s_e;
                    m->moe_batch_stage_dn_w_cap = max_dn_w_e;
                    m->moe_batch_stage_dn_s_cap = max_dn_s_e;
                    for (int p = 0; p < 2; ++p) {
                        m->moe_batch_stage_gu_w[p] = (uint8_t*)cg_alloc_zero(max_gu_w_e);
                        m->moe_batch_stage_dn_w[p] = (uint8_t*)cg_alloc_zero(max_dn_w_e);
                        if (max_gu_s_e > 0u) m->moe_batch_stage_gu_s[p] = cg_alloc_zero(max_gu_s_e);
                        if (max_dn_s_e > 0u) m->moe_batch_stage_dn_s[p] = cg_alloc_zero(max_dn_s_e);
                        (void)cudaEventCreateWithFlags(&m->moe_batch_dma_done[p], cudaEventDisableTiming);
                        (void)cudaEventCreateWithFlags(&m->moe_batch_comp_done[p], cudaEventDisableTiming);
                    }
                }
                (void)cudaGetLastError();
            }
        }
        if (cudaHostAlloc((void**)&m->h_moe_cache_stats, 2u * sizeof(uint64_t), cudaHostAllocMapped) == cudaSuccess) {
            m->h_moe_cache_stats[0] = 0ull;
            m->h_moe_cache_stats[1] = 0ull;
            cudaHostGetDevicePointer((void**)&m->d_moe_cache_stats, m->h_moe_cache_stats, 0);
        }
    }

    m->max_q_dim = max_q_dim;
    m->max_kv_dim = max_kv_dim;
    m->max_inter_dim = max_inter;
    uint32_t max_q_out = cfg->attn_output_gate ? (max_q_dim * 2u) : max_q_dim;
    m->buf_x = (float*)cg_alloc_zero(B * h * sizeof(float));
    m->buf_norm = (float*)cg_alloc_zero(B * h * sizeof(float));
    m->buf_norm_raw = (float*)cg_alloc_zero(B * h * sizeof(float));
    m->buf_qkv_all = (float*)cg_alloc_zero(B * (max_q_out + 2u * max_kv_dim) * sizeof(float));
    m->buf_q = (float*)cg_alloc_zero(B * max_q_dim * sizeof(float));
    if (cfg->attn_output_gate) {
        m->buf_q_raw = (float*)cg_alloc_zero(B * max_q_out * sizeof(float));
        m->buf_attn_gate = (float*)cg_alloc_zero(B * max_q_dim * sizeof(float));
    }
    m->buf_k = (float*)cg_alloc_zero(B * max_kv_dim * sizeof(float));
    m->buf_v = (float*)cg_alloc_zero(B * max_kv_dim * sizeof(float));
    m->buf_attn = (float*)cg_alloc_zero(B * max_q_dim * sizeof(float));
    m->buf_gate_up = (float*)cg_alloc_zero(B * (2u * max_inter) * sizeof(float));
    m->buf_gate = (float*)cg_alloc_zero(B * max_inter * sizeof(float));
    m->buf_up = (float*)cg_alloc_zero(B * max_inter * sizeof(float));
    m->buf_act = (float*)cg_alloc_zero(B * max_inter * sizeof(float));
    m->buf_logits = (float*)cg_alloc_zero((size_t)cfg->vocab_size * sizeof(float));
    m->varlen_act_cap = CUDA_GRAPH_PREFILL_CHUNK;
    m->buf_argmax_cap = (PRISM_MAX_KV_SLOTS > PRISM_MAX_TREE_VERIFY_TOKENS) ? PRISM_MAX_KV_SLOTS : PRISM_MAX_TREE_VERIFY_TOKENS;
    m->buf_argmax = (uint32_t*)cg_alloc_zero((size_t)m->buf_argmax_cap * sizeof(uint32_t));
    m->buf_argmax_pv = (float*)cg_alloc_zero(64u * sizeof(float));
    m->buf_argmax_pi = (uint32_t*)cg_alloc_zero(64u * sizeof(uint32_t));
    m->buf_flash_o = (float*)cg_alloc_zero((size_t)cfg->num_q_heads * CUDA_GRAPH_FLASH_MAX_SPLITS * max_hd * sizeof(float));
    m->buf_flash_m = (float*)cg_alloc_zero((size_t)cfg->num_q_heads * CUDA_GRAPH_FLASH_MAX_SPLITS * sizeof(float));
    m->buf_flash_l = (float*)cg_alloc_zero((size_t)cfg->num_q_heads * CUDA_GRAPH_FLASH_MAX_SPLITS * sizeof(float));
    m->buf_tok_ids = (uint32_t*)cg_alloc_zero(B * sizeof(uint32_t));
    m->buf_rope_pos = (uint32_t*)cg_alloc_zero(B * sizeof(uint32_t));
    m->buf_doc_starts = (uint32_t*)cg_alloc_zero(B * sizeof(uint32_t));
    m->buf_tree_positions = (uint32_t*)cg_alloc_zero((size_t)PRISM_MAX_TREE_VERIFY_TOKENS * sizeof(uint32_t));
    m->buf_tree_masks = (uint64_t*)cg_alloc_zero((size_t)PRISM_MAX_TREE_VERIFY_TOKENS * sizeof(uint64_t));
    m->buf_gather_src = (uint32_t*)cg_alloc_zero(256u * sizeof(uint32_t));
    m->buf_gather_dst = (uint32_t*)cg_alloc_zero(256u * sizeof(uint32_t));
    m->dummy_bias = (float*)cg_alloc_zero(16u * sizeof(float));
    uint32_t max_in = h;
    if (max_q_dim > max_in) max_in = max_q_dim;
    if (max_inter > max_in) max_in = max_inter;
    if (cfg->moe_inter_dim > max_in) max_in = cfg->moe_inter_dim;
    if (has_gdn) {
        uint32_t vd = cfg->gdn_num_v_heads * cfg->gdn_v_head_dim;
        if (vd > max_in) max_in = vd;
    }
    m->buf_xq_cap = (max_in + 255u) & ~255u;
    m->buf_xq = (int8_t*)cg_alloc_zero(B * (size_t)m->buf_xq_cap);
    m->buf_xs = (float*)cg_alloc_zero(B * (size_t)(m->buf_xq_cap / 64u + 4u) * sizeof(float));
    m->buf_q8_1_ds = (float2*)cg_alloc_zero(((size_t)(m->buf_xq_cap >> 5) + 4u) * sizeof(float2));
    if (!m->buf_q8_1_ds) (void)cudaGetLastError();
    m->buf_xq_batch = (int8_t*)cg_alloc_zero((size_t)CG_BATCH_DP4A_MAX_B * (size_t)m->buf_xq_cap);
    m->buf_q8_1_ds_batch = (float2*)cg_alloc_zero(
        (size_t)CG_BATCH_DP4A_MAX_B * ((size_t)(m->buf_xq_cap >> 5) + 4u) * sizeof(float2));
    if (!m->buf_xq_batch || !m->buf_q8_1_ds_batch) {
        cudaFree(m->buf_xq_batch);
        cudaFree(m->buf_q8_1_ds_batch);
        m->buf_xq_batch = NULL;
        m->buf_q8_1_ds_batch = NULL;
        (void)cudaGetLastError();
    }

    /* Preallocate cuBLASLt FP16 Tensor Core prefill workspace if VRAM headroom allows */
    {
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 512ull * 1024ull * 1024ull) {
            size_t tc_w_need = (size_t)(2u * max_inter) * (size_t)h;
            if (cfg->moe_num_experts > 0u) {
                size_t tc_moe_need = (size_t)(2u * cfg->moe_inter_dim) * (size_t)h;
                if (tc_moe_need > tc_w_need) tc_w_need = tc_moe_need;
            }
            size_t tc_qkv_need = (size_t)(max_q_out + 2u * max_kv_dim) * (size_t)h;
            if (tc_qkv_need > tc_w_need) tc_w_need = tc_qkv_need;
            size_t tc_w_cap_max = 64ull * 1024ull * 1024ull; /* 128 MB FP16 cap */
            if (tc_w_need > tc_w_cap_max) tc_w_need = tc_w_cap_max;
            size_t tc_x_need = B * (size_t)m->buf_xq_cap;
            size_t total_tc_bytes = (tc_w_need + tc_x_need) * sizeof(__half);
            if (total_tc_bytes + 384ull * 1024ull * 1024ull < free_vram) {
                m->buf_tc_w_f16 = (__half*)cg_alloc_zero(tc_w_need * sizeof(__half));
                m->buf_tc_x_f16 = (__half*)cg_alloc_zero(tc_x_need * sizeof(__half));
                if (m->buf_tc_w_f16 && m->buf_tc_x_f16) {
                    m->buf_tc_w_cap = tc_w_need;
                    m->buf_tc_x_cap = tc_x_need;
                    m->buf_tc_amax = (float*)cg_alloc_zero(64u * sizeof(float));
                    m->buf_tc_scale_w = (float*)cg_alloc_zero(sizeof(float));
                    m->buf_tc_scale_x = (float*)cg_alloc_zero(sizeof(float));
                    if (!m->buf_tc_amax || !m->buf_tc_scale_w || !m->buf_tc_scale_x) {
                        cudaFree(m->buf_tc_amax); cudaFree(m->buf_tc_scale_w); cudaFree(m->buf_tc_scale_x);
                        m->buf_tc_amax = NULL; m->buf_tc_scale_w = NULL; m->buf_tc_scale_x = NULL;
                        (void)cudaGetLastError();
                    }
                } else {
                    cudaFree(m->buf_tc_w_f16); cudaFree(m->buf_tc_x_f16);
                    m->buf_tc_w_f16 = NULL; m->buf_tc_x_f16 = NULL;
                }
            }
        }
    }
    cuda_configure_l2_persist(m->stream, m->buf_x, B * (size_t)h * sizeof(float), 1.0f);

    /* Allocate GPU-Resident 4-Way Set-Associative VRAM ExpertCachePool for ALL host-offloaded MoE layers
     * (W4_HADAMARD, GGML Q4_K/Q6_K/Q8_0/IQ4_XS/MXFP4, W8, FP8, NVFP4; pinned + pageable). */
    if (cacheable_host_layers > 0u && cfg->moe_num_experts > 0u && cfg->moe_inter_dim > 0u) {
        size_t free_vram = 0, total_vram = 0;
        size_t kv_growth_bytes = 0u;
        size_t kv_elem_bytes = cg_kv_elem_bytes(m->kv_cache_dtype);
        for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            if (lb->layer_kind == PRISM_METAL_LAYER_FULL_ATTN && lb->kv_source_layer < 0 && lb->sliding_window == 0u && cfg->max_seq_len > lb->kv_cap) {
                size_t delta_tok = (size_t)(cfg->max_seq_len - lb->kv_cap);
                size_t kv_dim = (size_t)lb->num_kv_heads * lb->head_dim;
                size_t sc_per_tok = (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8)
                    ? (2u * (size_t)lb->num_kv_heads * sizeof(__half)) : 0u;
                kv_growth_bytes += (size_t)m->kv_slot_count * delta_tok * (2u * kv_dim * kv_elem_bytes + sc_per_tok);
            }
        }
        size_t base_reserve = 900ull * 1024ull * 1024ull;
        size_t kv_reserve = kv_growth_bytes + 512ull * 1024ull * 1024ull;
        const size_t cache_safety_reserve = kv_reserve > base_reserve ? kv_reserve : base_reserve;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            const char* env_vram_mb = getenv("PRISM_VRAM_BUDGET_MB");
            if (env_vram_mb && env_vram_mb[0] != '\0' && total_vram > free_vram) {
                unsigned long long cap_mb = strtoull(env_vram_mb, NULL, 10);
                if (cap_mb > 0ull) {
                    size_t cap_bytes = (size_t)cap_mb * 1024ull * 1024ull;
                    size_t used_vram = total_vram - free_vram;
                    size_t budget_rem = (cap_bytes > used_vram) ? (cap_bytes - used_vram) : 0u;
                    if (budget_rem < free_vram) free_vram = budget_rem;
                }
            }
        }
        if (free_vram > cache_safety_reserve) {
            size_t avail = free_vram - cache_safety_reserve;
            uint32_t mi = cfg->moe_inter_dim;
            size_t sum_bytes_per_slot_all_layers = 0u;
            uint32_t valid_layers = 0u;
            for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
                CudaLayerState* lb = &m->layers[l];
                if (!lb->moe_on_host || lb->moe_external_tiered) continue;
                size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
                size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
                size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
                size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
                if (gu_w_e == 0u || dn_w_e == 0u) continue;
                sum_bytes_per_slot_all_layers += (gu_w_e + gu_s_e + dn_w_e + dn_s_e);
                valid_layers++;
            }
            if (valid_layers > 0u && sum_bytes_per_slot_all_layers > 0u) {
                uint32_t per_layer = (uint32_t)(avail / sum_bytes_per_slot_all_layers);
                per_layer &= ~3u; /* 4-way set-associative */
                if (per_layer > cfg->moe_num_experts) per_layer = cfg->moe_num_experts & ~3u;
                if (per_layer >= 4u) {
                    if (!m->copy_stream) {
                        (void)cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking);
                        (void)cudaEventCreateWithFlags(&m->copy_done_event, cudaEventDisableTiming);
                        if (!m->router_ready_event) {
                            (void)cudaEventCreateWithFlags(&m->router_ready_event, cudaEventDisableTiming);
                        }
                    }
                    uint32_t cached_layers = 0u;
                    size_t total_cache_bytes = 0u;
                    for (uint32_t l = 0u; l < cfg->num_layers; ++l) {
                        CudaLayerState* lb = &m->layers[l];
                        if (!lb->moe_on_host || lb->moe_external_tiered) continue;
                        size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
                        size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
                        size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
                        size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
                        if (gu_w_e == 0u || dn_w_e == 0u) continue;
                        lb->moe_cache_gu_w = (uint8_t*)cg_alloc_zero((size_t)per_layer * gu_w_e);
                        lb->moe_cache_gu_s = (gu_s_e > 0u) ? cg_alloc_zero((size_t)per_layer * gu_s_e) : NULL;
                        lb->moe_cache_dn_w = (uint8_t*)cg_alloc_zero((size_t)per_layer * dn_w_e);
                        lb->moe_cache_dn_s = (dn_s_e > 0u) ? cg_alloc_zero((size_t)per_layer * dn_s_e) : NULL;
                        lb->moe_cache_tags = (uint32_t*)cg_alloc_zero((size_t)per_layer * sizeof(uint32_t));
                        lb->moe_cache_rr = (uint32_t*)cg_alloc_zero(((size_t)per_layer + 1u) * sizeof(uint32_t));
                        int scales_ok = ((gu_s_e == 0u || lb->moe_cache_gu_s != NULL) &&
                                         (dn_s_e == 0u || lb->moe_cache_dn_s != NULL));
                        if (lb->moe_cache_gu_w && lb->moe_cache_dn_w && scales_ok &&
                            lb->moe_cache_tags && lb->moe_cache_rr) {
                            cudaMemset(lb->moe_cache_tags, 0xFF, (size_t)per_layer * sizeof(uint32_t));
                            lb->moe_cache_slots = per_layer;
                            total_cache_bytes += (size_t)per_layer * (gu_w_e + gu_s_e + dn_w_e + dn_s_e);
                            cached_layers++;
                        } else {
                            cudaFree(lb->moe_cache_gu_w); lb->moe_cache_gu_w = NULL;
                            cudaFree(lb->moe_cache_gu_s); lb->moe_cache_gu_s = NULL;
                            cudaFree(lb->moe_cache_dn_w); lb->moe_cache_dn_w = NULL;
                            cudaFree(lb->moe_cache_dn_s); lb->moe_cache_dn_s = NULL;
                            cudaFree(lb->moe_cache_tags); lb->moe_cache_tags = NULL;
                            cudaFree(lb->moe_cache_rr); lb->moe_cache_rr = NULL;
                            break;
                        }
                    }
                    if (cached_layers > 0u) {
                        double cache_mb = (double)total_cache_bytes / (1024.0 * 1024.0);
                        fprintf(stderr,
                                "[prism_hal_cuda] ExpertCachePool: %u/%u offload layers cached (%u slots/layer, %.1f MB VRAM, 4-way, generic+W4)\n",
                                cached_layers, valid_layers, per_layer, cache_mb);
                    }
                }
            }
        }
    }
    m->d_step_params = (uint32_t*)cg_alloc_zero(8u * sizeof(uint32_t));
    cudaMallocHost(&m->h_step_params, 8u * sizeof(uint32_t));
    cudaMallocHost(&m->h_argmax_pinned, sizeof(uint32_t));
    (void)cudaEventCreateWithFlags(&m->async_done_ev, cudaEventDisableTiming);
    m->d_async_out = (uint32_t*)cg_alloc_zero(2u * sizeof(uint32_t));
    (void)cudaMallocHost(&m->h_async_out, 2u * sizeof(uint32_t));
    (void)cudaMallocHost(&m->h_batch_meta_pinned, (size_t)(3u * PRISM_MAX_KV_SLOTS) * sizeof(uint32_t));
    (void)cudaMallocHost(&m->h_batch_argmax_pinned, (size_t)PRISM_MAX_VARLEN_TOKENS * sizeof(uint32_t));
    (void)cudaMallocHost(&m->h_varlen_meta_pinned, (size_t)(4u * PRISM_MAX_VARLEN_TOKENS + 5u * PRISM_MAX_PAGED_SEQS) * sizeof(uint32_t));
    (void)cudaGetLastError();

    if (moe_ext_layers > 0u && !cg_alloc_external_moe_pool(m, cfg, moe_ext_layers)) {
        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
    }

    if (!m->buf_x || !m->buf_norm || !m->buf_norm_raw || !m->buf_q || !m->buf_k || !m->buf_v || !m->buf_attn ||
        !m->buf_gate || !m->buf_up || !m->buf_act || !m->buf_logits || !m->buf_argmax ||
        !m->buf_tree_positions || !m->buf_tree_masks ||
        !m->buf_flash_o || !m->buf_xq || !m->buf_xs || !m->d_step_params || !m->h_step_params || !m->h_argmax_pinned ||
        !cg_build_graph_segments(m)) {
        fprintf(stderr, "[prism_hal_cuda] final buffer/segment check failed (x=%p q=%p g=%p logits=%p hp=%p ha=%p)\n",
                (void*)m->buf_x, (void*)m->buf_q, (void*)m->buf_gate, (void*)m->buf_logits,
                (void*)m->h_step_params, (void*)m->h_argmax_pinned);
        cg_free_model(m); PRISM_MUTEX_UNLOCK(&g_cg_mutex); return 0;
    }

    g_cg_models[slot] = m;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (uint64_t)(slot + 1);
}

static CudaGraphModel* cg_lookup(uint64_t handle) {
    if (handle == 0 || handle > CUDA_GRAPH_MAX_MODELS) return NULL;
    return g_cg_models[handle - 1];
}

static void cg_destroy(uint64_t handle) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) {
        g_cg_models[handle - 1] = NULL;
        cg_free_model(m);
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
}

static int cg_attach_ple(
    uint64_t handle,
    const uint8_t* model_proj_w,
    const float* model_proj_s,
    uint32_t model_proj_w4,
    const float* proj_norm
) {
    if (!model_proj_w || !proj_norm) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || m->cfg.ple_dim == 0u) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
    cg_drain_pending_async_locked(m);
    uint32_t h = m->cfg.hidden_size;
    uint32_t pd = m->cfg.ple_dim;
    uint32_t nl = m->cfg.num_layers;
    int pm_ok = PRISM_METAL_SLOT_IS_SET(model_proj_w4)
        ? cg_make_weight_spec(PRISM_METAL_SLOT_MODE(model_proj_w4), PRISM_METAL_SLOT_GGML_TYPE(model_proj_w4), &m->ple_model_proj_spec)
        : cg_make_weight_spec(model_proj_w4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u, &m->ple_model_proj_spec);
    m->ple_model_proj_w4 = (m->ple_model_proj_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
    if (!pm_ok || !cg_upload_weight_and_scales(
            m->ple_model_proj_spec, nl * pd, h, m->cfg.group_size,
            model_proj_w, model_proj_s, &m->ple_model_proj_w, &m->ple_model_proj_s)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    m->ple_proj_norm = (float*)cg_upload_raw(proj_norm, (size_t)pd * sizeof(float));
    m->buf_ple_tok = (float*)cg_alloc_zero((size_t)nl * pd * sizeof(float));
    m->buf_ple_proj = (float*)cg_alloc_zero((size_t)nl * pd * sizeof(float));
    m->buf_ple_ctx = (float*)cg_alloc_zero((size_t)nl * pd * sizeof(float));
    m->buf_ple_gate = (float*)cg_alloc_zero((size_t)pd * sizeof(float));
    m->buf_ple_act = (float*)cg_alloc_zero((size_t)pd * sizeof(float));
    cudaMallocHost(&m->h_ple_tok_pinned, (size_t)nl * pd * sizeof(float));
    cg_invalidate_graphs(m);
    int ok = (m->ple_model_proj_w && (!cg_spec_has_scales(m->ple_model_proj_spec) || m->ple_model_proj_s) && m->ple_proj_norm &&
              m->buf_ple_tok && m->buf_ple_proj && m->buf_ple_ctx && m->buf_ple_gate && m->buf_ple_act);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return ok ? 0 : -1;
}

static int32_t cg_attach_ple_table(
    uint64_t handle,
    const uint8_t* table_bytes,
    size_t table_byte_len,
    uint32_t num_rows,
    uint32_t ggml_type,
    float embed_scale
) {
    if (!table_bytes || table_byte_len == 0u || num_rows == 0u || !isfinite(embed_scale)) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || m->cfg.ple_dim == 0u || m->cfg.num_layers == 0u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);

    uint32_t abi_kind = 0u;
    if (!cg_ple_table_ggml_supported(ggml_type, &abi_kind)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }
    uint32_t row_elems = m->cfg.num_layers * m->cfg.ple_dim;
    size_t row_bytes = cg_ggml_row_bytes(abi_kind, row_elems);
    if (row_bytes == 0u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }
    if ((size_t)num_rows > ((size_t)-1) / row_bytes || table_byte_len < (size_t)num_rows * row_bytes) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    size_t free_v = 0u, total_v = 0u;
    if (cudaMemGetInfo(&free_v, &total_v) != cudaSuccess ||
        free_v < table_byte_len + (512ull << 20)) {
        (void)cudaGetLastError();
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }

    uint8_t* d_tbl = NULL;
    if (cudaMalloc((void**)&d_tbl, table_byte_len) != cudaSuccess) {
        (void)cudaGetLastError();
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }
    if (cudaMemcpy(d_tbl, table_bytes, table_byte_len, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_tbl);
        (void)cudaGetLastError();
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }

    cudaFree(m->d_ple_table);
    m->d_ple_table = d_tbl;
    m->ple_table_bytes = table_byte_len;
    m->ple_table_row_bytes = row_bytes;
    m->ple_table_num_rows = num_rows;
    m->ple_table_abi_kind = abi_kind;
    m->ple_table_embed_scale = embed_scale;
    cg_invalidate_graphs(m);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int32_t cg_attach_embed_ggml(
    uint64_t handle,
    const uint8_t* raw_table,
    size_t raw_bytes,
    uint32_t ggml_type,
    uint32_t reuse_lm_head
) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || m->cfg.vocab_size == 0u || m->cfg.hidden_size == 0u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);

    uint32_t abi_kind = 0u;
    if (!cg_ple_table_ggml_supported(ggml_type, &abi_kind)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }
    size_t row_bytes = cg_ggml_row_bytes(abi_kind, m->cfg.hidden_size);
    if (row_bytes == 0u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -2;
    }
    if ((size_t)m->cfg.vocab_size > ((size_t)-1) / row_bytes) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    size_t required_bytes = (size_t)m->cfg.vocab_size * row_bytes;

    if (reuse_lm_head != 0u) {
        if (!m->lm_head_w ||
            m->lm_head_spec.mode != PRISM_METAL_QUANT_GGML ||
            m->lm_head_spec.ggml_kind != abi_kind) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        if (m->embed_ggml_w && m->embed_ggml_reuses_lm_head == 0u) {
            cg_cuda_free_orig_w(m, m->embed_ggml_w);
        }
        m->embed_ggml_w = m->lm_head_w;
        m->embed_ggml_bytes = required_bytes;
        m->embed_ggml_row_bytes = row_bytes;
        m->embed_ggml_abi_kind = abi_kind;
        m->embed_ggml_type = ggml_type;
        m->embed_ggml_reuses_lm_head = 1u;
        cg_invalidate_graphs(m);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return 0;
    }

    if (!raw_table || raw_bytes < required_bytes) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    uint8_t* d_emb = NULL;
    if (cudaMalloc((void**)&d_emb, required_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (cudaMemcpy(d_emb, raw_table, required_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_emb);
        (void)cudaGetLastError();
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    if (m->embed_ggml_w && m->embed_ggml_reuses_lm_head == 0u) {
        cg_cuda_free_orig_w(m, m->embed_ggml_w);
    }
    m->embed_ggml_w = d_emb;
    m->embed_ggml_bytes = required_bytes;
    m->embed_ggml_row_bytes = row_bytes;
    m->embed_ggml_abi_kind = abi_kind;
    m->embed_ggml_type = ggml_type;
    m->embed_ggml_reuses_lm_head = 0u;

    if (!m->has_separate_lm_head && !m->lm_head_w && !m->embed_f16) {
        m->lm_head_w = d_emb;
        m->lm_head_s = NULL;
        m->lm_head_spec.mode = PRISM_METAL_QUANT_GGML;
        m->lm_head_spec.ggml_kind = abi_kind;
        m->lm_head_is_w4 = 0u;
        m->lm_head_no_wht = 1u;
        m->has_separate_lm_head = 1u;
        m->embed_ggml_reuses_lm_head = 1u;
    }

    cg_invalidate_graphs(m);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int cg_set_ple_tok(uint64_t handle, const float* ple_tok_scaled) {
    if (!ple_tok_scaled) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || !m->buf_ple_tok || m->cfg.ple_dim == 0u) { PRISM_MUTEX_UNLOCK(&g_cg_mutex); return -1; }
    cg_drain_pending_async_locked(m);
    size_t bytes = (size_t)m->cfg.num_layers * m->cfg.ple_dim * sizeof(float);
    cudaError_t err;
    if (m->h_ple_tok_pinned) {
        memcpy(m->h_ple_tok_pinned, ple_tok_scaled, bytes);
        err = cudaMemcpyAsync(m->buf_ple_tok, m->h_ple_tok_pinned, bytes, cudaMemcpyHostToDevice, m->stream);
    } else {
        err = cudaMemcpy(m->buf_ple_tok, ple_tok_scaled, bytes, cudaMemcpyHostToDevice);
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static void cg_rollback_qwen4_attach(CudaGraphModel* m) {
    if (!m) return;
    cudaFree(m->q4_final_hc_norm); m->q4_final_hc_norm = NULL;
    cudaFree(m->q4_final_hc_down); m->q4_final_hc_down = NULL;
    cudaFree(m->q4_final_hc_up); m->q4_final_hc_up = NULL;
    cudaFree(m->buf_q4_hc_streams); m->buf_q4_hc_streams = NULL;
    cudaFree(m->buf_q4_hc_normed); m->buf_q4_hc_normed = NULL;
    cudaFree(m->buf_q4_hc_low); m->buf_q4_hc_low = NULL;
    cudaFree(m->buf_q4_hc_inject); m->buf_q4_hc_inject = NULL;
    cudaFree(m->buf_q4_block_out); m->buf_q4_block_out = NULL;
    cudaFree(m->buf_q4_shared_out); m->buf_q4_shared_out = NULL;
    cudaFree(m->buf_q4_shared_gate); m->buf_q4_shared_gate = NULL;
    cudaFree(m->q4_ple_key_w); m->q4_ple_key_w = NULL;
    cudaFree(m->q4_ple_key_s); m->q4_ple_key_s = NULL;
    cudaFree(m->q4_ple_val_w); m->q4_ple_val_w = NULL;
    cudaFree(m->q4_ple_val_s); m->q4_ple_val_s = NULL;
    cudaFree(m->q4_ple_norm_key); m->q4_ple_norm_key = NULL;
    cudaFree(m->q4_ple_norm_query); m->q4_ple_norm_query = NULL;
    cudaFree(m->q4_ple_norm_conv); m->q4_ple_norm_conv = NULL;
    cudaFree(m->q4_ple_conv_w); m->q4_ple_conv_w = NULL;
    cudaFree(m->q4_ple_conv_ring); m->q4_ple_conv_ring = NULL;
    cudaFree(m->q4_ple_conv_ring_shadow); m->q4_ple_conv_ring_shadow = NULL;
    cudaFree(m->buf_q4_ple_embed); m->buf_q4_ple_embed = NULL;
    cudaFree(m->buf_q4_ple_key); m->buf_q4_ple_key = NULL;
    cudaFree(m->buf_q4_ple_val); m->buf_q4_ple_val = NULL;
    if (m->h_q4_ple_pinned) {
        cudaFreeHost(m->h_q4_ple_pinned);
        m->h_q4_ple_pinned = NULL;
    }
    m->q4_attached = 0;
    m->q4_ple_layer_idx = -1;
    m->q4_ple_embed_dim = 0u;
    m->q4_ple_conv_kernel = 0u;
    m->q4_ple_conv_dilation = 0u;
    m->q4_ple_conv_slen = 0u;
    memset(m->q4_ple_conv_cursor, 0, sizeof(m->q4_ple_conv_cursor));
    memset(m->q4_ple_next_pos, 0, sizeof(m->q4_ple_next_pos));
    memset(m->q4_ple_needs_reset, 0, sizeof(m->q4_ple_needs_reset));
    m->q4_ple_conv_cursor_shadow = 0u;
    m->q4_ple_next_pos_shadow = 0u;
    m->q4_ple_needs_reset_shadow = 0u;
    m->q4_ple_shadow_slot = 0u;
    m->q4_ple_key_w4 = 0u;
    m->q4_ple_val_w4 = 0u;
    if (m->layers) {
        for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
            CudaLayerState* lb = &m->layers[l];
            cudaFree(lb->q4_attn_hc_norm); lb->q4_attn_hc_norm = NULL;
            cudaFree(lb->q4_attn_hc_down); lb->q4_attn_hc_down = NULL;
            cudaFree(lb->q4_attn_hc_up); lb->q4_attn_hc_up = NULL;
            cudaFree(lb->q4_attn_hc_inject); lb->q4_attn_hc_inject = NULL;
            cudaFree(lb->q4_mlp_hc_norm); lb->q4_mlp_hc_norm = NULL;
            cudaFree(lb->q4_mlp_hc_down); lb->q4_mlp_hc_down = NULL;
            cudaFree(lb->q4_mlp_hc_up); lb->q4_mlp_hc_up = NULL;
            cudaFree(lb->q4_mlp_hc_inject); lb->q4_mlp_hc_inject = NULL;
            cudaFree(lb->q4_shared_expert_gate); lb->q4_shared_expert_gate = NULL;
        }
    }
}

static int cg_attach_qwen4(
    uint64_t handle,
    const float* final_hc_norm,
    const float* final_hc_down,
    const float* final_hc_up,
    const PrismMetalQwen4LayerDesc* q4_layers,
    int32_t ple_layer_idx,
    uint32_t ple_embed_dim,
    uint32_t ple_conv_kernel,
    uint32_t ple_conv_dilation,
    const uint8_t* ple_key_w,
    const float* ple_key_s,
    uint32_t ple_key_w4,
    const uint8_t* ple_val_w,
    const float* ple_val_s,
    uint32_t ple_val_w4,
    const float* ple_norm_key,
    const float* ple_norm_query,
    const float* ple_norm_conv,
    const float* ple_conv_w
) {
    if (!final_hc_norm || !final_hc_down || !final_hc_up || !q4_layers) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || m->q4_attached || m->cfg.qwen4_hc_count == 0u ||
        m->cfg.qwen4_hc_lowrank == 0u || m->cfg.qwen4_hc_lowrank > 512u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        const PrismMetalQwen4LayerDesc* qd = &q4_layers[l];
        if (!qd->attn_hc_norm || !qd->attn_hc_down || !qd->attn_hc_up || !qd->attn_hc_inject ||
            !qd->mlp_hc_norm || !qd->mlp_hc_down || !qd->mlp_hc_up || !qd->mlp_hc_inject) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    if (ple_layer_idx >= 0) {
        if (ple_layer_idx >= (int32_t)m->cfg.num_layers || ple_embed_dim == 0u || ple_conv_kernel == 0u ||
            (ple_conv_kernel > 1u && ple_conv_dilation == 0u) ||
            !ple_key_w || !ple_key_s || !ple_val_w || !ple_val_s ||
            !ple_norm_key || !ple_norm_query || !ple_norm_conv || !ple_conv_w) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    uint32_t h = m->cfg.hidden_size;
    uint32_t hc = m->cfg.qwen4_hc_count;
    uint32_t lr = m->cfg.qwen4_hc_lowrank;
    size_t hc_h = (size_t)hc * h;

    m->q4_final_hc_norm = (float*)cg_upload_raw(final_hc_norm, hc_h * sizeof(float));
    m->q4_final_hc_down = cg_upload_f16_from_f32(final_hc_down, (size_t)lr * hc_h);
    m->q4_final_hc_up = cg_upload_f16_from_f32(final_hc_up, hc_h * lr);
    m->buf_q4_hc_streams = (float*)cg_alloc_zero(hc_h * sizeof(float));
    m->buf_q4_hc_normed = (float*)cg_alloc_zero(hc_h * sizeof(float));
    m->buf_q4_hc_low = (float*)cg_alloc_zero((size_t)lr * sizeof(float));
    m->buf_q4_hc_inject = (float*)cg_alloc_zero((size_t)hc * sizeof(float));
    m->buf_q4_block_out = (float*)cg_alloc_zero((size_t)h * sizeof(float));
    m->buf_q4_shared_out = (float*)cg_alloc_zero((size_t)h * sizeof(float));
    m->buf_q4_shared_gate = (float*)cg_alloc_zero(sizeof(float));

    if (!m->q4_final_hc_norm || !m->q4_final_hc_down || !m->q4_final_hc_up ||
        !m->buf_q4_hc_streams || !m->buf_q4_hc_normed || !m->buf_q4_hc_low ||
        !m->buf_q4_hc_inject || !m->buf_q4_block_out || !m->buf_q4_shared_out || !m->buf_q4_shared_gate) {
        cg_rollback_qwen4_attach(m);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        const PrismMetalQwen4LayerDesc* qd = &q4_layers[l];
        lb->q4_attn_hc_norm = (float*)cg_upload_raw(qd->attn_hc_norm, hc_h * sizeof(float));
        lb->q4_attn_hc_down = cg_upload_f16_from_f32(qd->attn_hc_down, (size_t)lr * hc_h);
        lb->q4_attn_hc_up = cg_upload_f16_from_f32(qd->attn_hc_up, hc_h * lr);
        lb->q4_attn_hc_inject = cg_upload_f16_from_f32(qd->attn_hc_inject, (size_t)hc * hc_h);
        lb->q4_mlp_hc_norm = (float*)cg_upload_raw(qd->mlp_hc_norm, hc_h * sizeof(float));
        lb->q4_mlp_hc_down = cg_upload_f16_from_f32(qd->mlp_hc_down, (size_t)lr * hc_h);
        lb->q4_mlp_hc_up = cg_upload_f16_from_f32(qd->mlp_hc_up, hc_h * lr);
        lb->q4_mlp_hc_inject = cg_upload_f16_from_f32(qd->mlp_hc_inject, (size_t)hc * hc_h);
        if (qd->shared_expert_gate) {
            if (lb->q4_shared_expert_gate) cudaFree(lb->q4_shared_expert_gate);
            lb->q4_shared_expert_gate = cg_upload_f16_from_f32(qd->shared_expert_gate, (size_t)h);
        }
        if (!lb->q4_attn_hc_norm || !lb->q4_attn_hc_down || !lb->q4_attn_hc_up || !lb->q4_attn_hc_inject ||
            !lb->q4_mlp_hc_norm || !lb->q4_mlp_hc_down || !lb->q4_mlp_hc_up || !lb->q4_mlp_hc_inject ||
            (qd->shared_expert_gate && !lb->q4_shared_expert_gate)) {
            cg_rollback_qwen4_attach(m);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }

    m->q4_ple_layer_idx = ple_layer_idx;
    if (ple_layer_idx >= 0) {
        uint32_t gs = m->cfg.group_size;
        uint32_t g_ed = (ple_embed_dim + gs - 1u) / gs;
        uint32_t slen = (ple_conv_kernel > 1u) ? ((ple_conv_kernel - 1u) * (ple_conv_dilation ? ple_conv_dilation : 1u)) : 0u;
        m->q4_ple_embed_dim = ple_embed_dim;
        m->q4_ple_conv_kernel = ple_conv_kernel;
        m->q4_ple_conv_dilation = ple_conv_dilation ? ple_conv_dilation : 1u;
        m->q4_ple_conv_slen = slen;
        memset(m->q4_ple_conv_cursor, 0, sizeof(m->q4_ple_conv_cursor));
        memset(m->q4_ple_next_pos, 0, sizeof(m->q4_ple_next_pos));
        memset(m->q4_ple_needs_reset, 0, sizeof(m->q4_ple_needs_reset));
        m->q4_ple_key_w4 = ple_key_w4 ? 1u : 0u;
        m->q4_ple_val_w4 = ple_val_w4 ? 1u : 0u;
        m->q4_ple_key_w = (uint8_t*)cg_upload_raw(ple_key_w, cg_weight_bytes((uint32_t)hc_h, ple_embed_dim, m->q4_ple_key_w4));
        m->q4_ple_key_s = cg_upload_f16_from_f32(ple_key_s, hc_h * g_ed);
        m->q4_ple_val_w = (uint8_t*)cg_upload_raw(ple_val_w, cg_weight_bytes(h, ple_embed_dim, m->q4_ple_val_w4));
        m->q4_ple_val_s = cg_upload_f16_from_f32(ple_val_s, (size_t)h * g_ed);
        m->q4_ple_norm_key = (float*)cg_upload_raw(ple_norm_key, hc_h * sizeof(float));
        m->q4_ple_norm_query = (float*)cg_upload_raw(ple_norm_query, hc_h * sizeof(float));
        m->q4_ple_norm_conv = (float*)cg_upload_raw(ple_norm_conv, hc_h * sizeof(float));
        m->q4_ple_conv_w = (float*)cg_upload_raw(ple_conv_w, hc_h * ple_conv_kernel * sizeof(float));
        if (slen > 0u) {
            uint32_t kv_slots = cg_resolve_kv_slots(m->kv_slot_count);
            m->q4_ple_conv_ring = (float*)cg_alloc_zero((size_t)kv_slots * (size_t)slen * hc_h * sizeof(float));
        }
        m->buf_q4_ple_embed = (float*)cg_alloc_zero((size_t)ple_embed_dim * sizeof(float));
        cudaMallocHost(&m->h_q4_ple_pinned, (size_t)ple_embed_dim * sizeof(float));
        m->buf_q4_ple_key = (float*)cg_alloc_zero(hc_h * sizeof(float));
        m->buf_q4_ple_val = (float*)cg_alloc_zero((size_t)h * sizeof(float));
        if (!m->buf_moe_router_in || ple_embed_dim > h) {
            float* nb = (float*)cg_alloc_zero((size_t)((ple_embed_dim > h) ? ple_embed_dim : h) * sizeof(float));
            if (!nb) {
                cg_rollback_qwen4_attach(m);
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            cudaFree(m->buf_moe_router_in);
            m->buf_moe_router_in = nb;
        }
        if (!m->q4_ple_key_w || !m->q4_ple_key_s || !m->q4_ple_val_w || !m->q4_ple_val_s ||
            !m->q4_ple_norm_key || !m->q4_ple_norm_query || !m->q4_ple_norm_conv || !m->q4_ple_conv_w ||
            (slen > 0u && !m->q4_ple_conv_ring) || !m->buf_q4_ple_embed || !m->buf_q4_ple_key || !m->buf_q4_ple_val) {
            cg_rollback_qwen4_attach(m);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    m->q4_attached = 1;
    m->q4_batch_cap = 1u;
    cg_invalidate_graphs(m);
    (void)cg_build_graph_segments(m);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int cg_write_qwen4_ple_embed_locked(CudaGraphModel* m, const float* ple_embed) {
    if (!m || !ple_embed || !m->buf_q4_ple_embed || m->q4_ple_embed_dim == 0u) {
        return -1;
    }
    cg_drain_pending_async_locked(m);
    size_t bytes = (size_t)m->q4_ple_embed_dim * sizeof(float);
    cudaError_t err;
    if (m->h_q4_ple_pinned) {
        memcpy(m->h_q4_ple_pinned, ple_embed, bytes);
        err = cudaMemcpyAsync(m->buf_q4_ple_embed, m->h_q4_ple_pinned, bytes, cudaMemcpyHostToDevice, m->stream);
    } else {
        err = cudaMemcpy(m->buf_q4_ple_embed, ple_embed, bytes, cudaMemcpyHostToDevice);
    }
    return (err == cudaSuccess) ? 0 : -1;
}

static int cg_set_qwen4_ple_embed(uint64_t handle, const float* ple_embed) {
    if (!ple_embed) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    int rc = cg_write_qwen4_ple_embed_locked(m, ple_embed);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return rc;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_set_qwen4_ple_embed_for_layer(
    uint64_t handle,
    uint32_t layer_idx,
    const float* ple_embed
) {
    if (!ple_embed) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || !m->q4_attached || layer_idx >= m->cfg.num_layers ||
        m->q4_ple_layer_idx < 0 || (uint32_t)m->q4_ple_layer_idx != layer_idx) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    int rc = cg_write_qwen4_ple_embed_locked(m, ple_embed);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return rc;
}

static int cg_attach_qsa_layer(uint64_t handle, const PrismQsaLayerDesc* d) {
    if (!d) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || d->layer_idx >= m->cfg.num_layers || d->hidden_size != m->cfg.hidden_size ||
        d->n_heads == 0u || d->kv_heads == 0u || d->head_dim == 0u ||
        !std::isfinite(d->eps) || d->eps <= 0.0f) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    CudaLayerState* lb = &m->layers[d->layer_idx];
    if (lb->layer_kind != PRISM_METAL_LAYER_FULL_ATTN) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);

    uint32_t q_out = d->n_heads * d->head_dim;
    uint32_t k_out = d->kv_heads * d->head_dim;
    CgWeightSpec sq = cg_qsa_decode_slot_spec(d->q_quant_slot, m->cfg.quant_mode);
    CgWeightSpec sk = cg_qsa_decode_slot_spec(d->k_quant_slot, m->cfg.quant_mode);
    uint8_t *qw = NULL, *kw = NULL, *ww = NULL;
    void *qs = NULL, *ks = NULL, *ws = NULL;
    float *qn = NULL, *knw = NULL, *knb = NULL, *tkeys = NULL, *bkeys = NULL;
    CgWeightSpec sw = { m->cfg.quant_mode, 0u };

    if (!cg_upload_weight_and_scales_25(sq, q_out, d->hidden_size, m->cfg.group_size, d->q_w, d->q_s, &qw, &qs) ||
        !cg_upload_weight_and_scales_25(sk, k_out, d->hidden_size, m->cfg.group_size, d->k_w, d->k_s, &kw, &ks)) {
        cudaFree(qw); cudaFree(qs); cudaFree(kw); cudaFree(ks);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (d->has_weights_proj != 0u) {
        if (!d->weights_w) {
            cudaFree(qw); cudaFree(qs); cudaFree(kw); cudaFree(ks);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        sw = cg_qsa_decode_slot_spec(d->weights_quant_slot, m->cfg.quant_mode);
        if (!cg_upload_weight_and_scales_25(sw, d->n_heads, d->hidden_size, m->cfg.group_size, d->weights_w, d->weights_s, &ww, &ws)) {
            cudaFree(qw); cudaFree(qs); cudaFree(kw); cudaFree(ks);
            cudaFree(ww); cudaFree(ws);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    int norm_ok = 1;
    if (d->q_norm && d->q_norm_len > 0u) {
        if (d->q_norm_len != d->head_dim && d->q_norm_len != q_out) norm_ok = 0;
        else { qn = (float*)cg_upload_raw(d->q_norm, (size_t)d->q_norm_len * sizeof(float)); if (!qn) norm_ok = 0; }
    }
    if (norm_ok && d->k_norm_weight && d->k_norm_weight_len > 0u) {
        if (d->k_norm_weight_len != d->head_dim && d->k_norm_weight_len != k_out) norm_ok = 0;
        else { knw = (float*)cg_upload_raw(d->k_norm_weight, (size_t)d->k_norm_weight_len * sizeof(float)); if (!knw) norm_ok = 0; }
    }
    if (norm_ok && d->k_norm_bias && d->k_norm_bias_len > 0u) {
        if (d->k_norm_bias_len != d->head_dim && d->k_norm_bias_len != k_out) norm_ok = 0;
        else { knb = (float*)cg_upload_raw(d->k_norm_bias, (size_t)d->k_norm_bias_len * sizeof(float)); if (!knb) norm_ok = 0; }
    }
    uint32_t ratio = (d->compress_ratio > 0u) ? d->compress_ratio : 1u;
    uint32_t init_cap = (lb->kv_cap > 0u) ? lb->kv_cap : m->cfg.max_seq_len;
    if (init_cap > m->cfg.max_seq_len) init_cap = m->cfg.max_seq_len;
    if (init_cap == 0u) init_cap = 1u;
    uint32_t blk_cap = (init_cap + ratio - 1u) / ratio;
    uint32_t kv_slots = (m->kv_slot_count > 0u) ? m->kv_slot_count : 1u;
    size_t tok_bytes = (size_t)kv_slots * (size_t)init_cap * (size_t)k_out * sizeof(float);
    size_t blk_bytes = (size_t)kv_slots * (size_t)blk_cap * (size_t)k_out * sizeof(float);
    if (norm_ok) {
        tkeys = (float*)cg_alloc_zero(tok_bytes);
        bkeys = (float*)cg_alloc_zero(blk_bytes);
        if (!tkeys || !bkeys) norm_ok = 0;
    }
    if (!norm_ok) {
        cudaFree(qw); cudaFree(qs); cudaFree(kw); cudaFree(ks); cudaFree(ww); cudaFree(ws);
        cudaFree(qn); cudaFree(knw); cudaFree(knb); cudaFree(tkeys); cudaFree(bkeys);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    cudaFree(lb->qsa_q_w); cudaFree(lb->qsa_q_s);
    cudaFree(lb->qsa_k_w); cudaFree(lb->qsa_k_s);
    cudaFree(lb->qsa_weights_w); cudaFree(lb->qsa_weights_s);
    cudaFree(lb->qsa_q_norm); cudaFree(lb->qsa_k_norm_w); cudaFree(lb->qsa_k_norm_b);
    cudaFree(lb->qsa_token_keys); cudaFree(lb->qsa_block_keys);
    cudaFree(lb->qsa_token_keys_shadow); cudaFree(lb->qsa_block_keys_shadow);

    lb->has_qsa = 1u;
    lb->qsa_n_heads = d->n_heads;
    lb->qsa_kv_heads = d->kv_heads;
    lb->qsa_head_dim = d->head_dim;
    lb->qsa_budget = d->budget;
    lb->qsa_compress_ratio = ratio;
    lb->qsa_eps = d->eps;
    lb->qsa_q_w = qw; lb->qsa_q_s = qs; lb->qsa_q_spec = sq;
    lb->qsa_k_w = kw; lb->qsa_k_s = ks; lb->qsa_k_spec = sk;
    lb->qsa_weights_w = ww; lb->qsa_weights_s = ws; lb->qsa_weights_spec = sw;
    lb->qsa_has_weights_proj = ww ? 1u : 0u;
    lb->qsa_q_norm = qn; lb->qsa_q_norm_len = qn ? d->q_norm_len : 0u;
    lb->qsa_k_norm_w = knw; lb->qsa_k_norm_w_len = knw ? d->k_norm_weight_len : 0u;
    lb->qsa_k_norm_b = knb; lb->qsa_k_norm_b_len = knb ? d->k_norm_bias_len : 0u;
    lb->qsa_cap = init_cap;
    lb->qsa_block_cap = blk_cap;
    lb->qsa_token_keys = tkeys;
    lb->qsa_block_keys = bkeys;
    lb->qsa_token_keys_shadow = NULL;
    lb->qsa_block_keys_shadow = NULL;
    for (uint32_t s = 0u; s < PRISM_MAX_KV_SLOTS; ++s) lb->qsa_seq_len[s] = 0u;
    lb->qsa_seq_len_shadow = 0u;
    lb->qsa_shadow_slot = 0u;

    m->has_qsa = 1u;
    if (q_out > m->qsa_max_q_dim) m->qsa_max_q_dim = q_out;
    if (k_out > m->qsa_max_kv_dim) m->qsa_max_kv_dim = k_out;
    if (d->n_heads > m->qsa_max_n_heads) m->qsa_max_n_heads = d->n_heads;
    if (d->budget > m->qsa_max_budget) m->qsa_max_budget = d->budget;
    if (ratio > m->qsa_max_ratio) m->qsa_max_ratio = ratio;

    cg_invalidate_graphs(m);
    (void)cg_build_graph_segments(m);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

#include "cuda_graph_runtime/secure_zero.cuh"

static void cg_reset_kv_slot_locked(CudaGraphModel* m, uint32_t slot_idx, int secure_zero) {
    if (!m || slot_idx >= m->kv_slot_count) return;
    cg_drain_pending_async_locked(m);
    int reset_active_recurrent = (slot_idx == m->active_kv_slot);
    if (reset_active_recurrent) {
        m->shadow_captured = 0;
    }
    size_t elem_bytes = cg_kv_elem_bytes(m->kv_cache_dtype);
    uint32_t max_hd = m->cfg.head_dim;
    int need_sync = 0;
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        CudaLayerState* lb = &m->layers[l];
        if (lb->head_dim > max_hd) max_hd = lb->head_dim;
        if (secure_zero && lb->k_cache && lb->v_cache && lb->kv_cap > 0u) {
            size_t kv_dim = (size_t)lb->num_kv_heads * lb->head_dim;
            size_t slot_kv_bytes = (size_t)lb->kv_cap * kv_dim * elem_bytes;
            size_t kv_off = (size_t)slot_idx * slot_kv_bytes;
            cudaMemsetAsync(lb->k_cache + kv_off, 0, slot_kv_bytes, m->stream);
            cudaMemsetAsync(lb->v_cache + kv_off, 0, slot_kv_bytes, m->stream);
            if (m->kv_cache_dtype == PRISM_KV_DTYPE_INT8 && lb->k_scale && lb->v_scale) {
                size_t slot_sc_elems = (size_t)lb->kv_cap * lb->num_kv_heads;
                size_t sc_off = (size_t)slot_idx * slot_sc_elems;
                size_t sc_bytes = slot_sc_elems * sizeof(__half);
                cudaMemsetAsync(lb->k_scale + sc_off, 0, sc_bytes, m->stream);
                cudaMemsetAsync(lb->v_scale + sc_off, 0, sc_bytes, m->stream);
            }
            need_sync = 1;
        }
        if (lb->gdn_conv_state && lb->gdn_conv_slot_elems > 0u) {
            size_t cb = lb->gdn_conv_slot_elems * sizeof(float);
            cudaMemsetAsync(lb->gdn_conv_state + (size_t)slot_idx * lb->gdn_conv_slot_elems, 0, cb, m->stream);
            if (secure_zero && lb->gdn_conv_shadow && (reset_active_recurrent || m->gdn_shadow_slot == slot_idx)) {
                cudaMemsetAsync(lb->gdn_conv_shadow, 0, cb, m->stream);
            }
            need_sync = 1;
        }
        if (lb->gdn_ssm_state && lb->gdn_ssm_slot_elems > 0u) {
            size_t ssm_bytes = lb->gdn_ssm_slot_elems * sizeof(float);
            cudaMemsetAsync(lb->gdn_ssm_state + (size_t)slot_idx * lb->gdn_ssm_slot_elems, 0, ssm_bytes, m->stream);
            if (secure_zero && lb->gdn_ssm_shadow && (reset_active_recurrent || m->gdn_shadow_slot == slot_idx)) {
                cudaMemsetAsync(lb->gdn_ssm_shadow, 0, ssm_bytes, m->stream);
            }
            need_sync = 1;
        }
        if (reset_active_recurrent && secure_zero) {
            cg_volatile_zero(lb->moe_last_top_idx, sizeof(lb->moe_last_top_idx));
        }
        if (lb->has_qsa) {
            lb->qsa_seq_len[slot_idx] = 0u;
            if (reset_active_recurrent && lb->qsa_shadow_slot == slot_idx) {
                lb->qsa_seq_len_shadow = 0u;
            }
            if (secure_zero) {
                size_t qsa_stride = (size_t)lb->qsa_kv_heads * (size_t)lb->qsa_head_dim;
                if (lb->qsa_token_keys && lb->qsa_cap > 0u) {
                    cudaMemsetAsync(
                        lb->qsa_token_keys + (size_t)slot_idx * lb->qsa_cap * qsa_stride,
                        0, (size_t)lb->qsa_cap * qsa_stride * sizeof(float), m->stream);
                }
                if (lb->qsa_block_keys && lb->qsa_block_cap > 0u) {
                    cudaMemsetAsync(
                        lb->qsa_block_keys + (size_t)slot_idx * lb->qsa_block_cap * qsa_stride,
                        0, (size_t)lb->qsa_block_cap * qsa_stride * sizeof(float), m->stream);
                }
                if (reset_active_recurrent) {
                    if (lb->qsa_token_keys_shadow && lb->qsa_cap > 0u) {
                        cudaMemsetAsync(lb->qsa_token_keys_shadow, 0,
                                        (size_t)lb->qsa_cap * qsa_stride * sizeof(float), m->stream);
                    }
                    if (lb->qsa_block_keys_shadow && lb->qsa_block_cap > 0u) {
                        cudaMemsetAsync(lb->qsa_block_keys_shadow, 0,
                                        (size_t)lb->qsa_block_cap * qsa_stride * sizeof(float), m->stream);
                    }
                }
                need_sync = 1;
            }
        }
    }
    if (m->q4_ple_conv_ring && m->q4_ple_conv_slen > 0u) {
        size_t ring_elems = (size_t)m->q4_ple_conv_slen * m->cfg.qwen4_hc_count * m->cfg.hidden_size;
        size_t ring_bytes = ring_elems * sizeof(float);
        float* ring_slot = m->q4_ple_conv_ring + (size_t)slot_idx * ring_elems;
        cudaMemsetAsync(ring_slot, 0, ring_bytes, m->stream);
        if (secure_zero && m->q4_ple_conv_ring_shadow && m->q4_ple_shadow_slot == slot_idx) {
            cudaMemsetAsync(m->q4_ple_conv_ring_shadow, 0, ring_bytes, m->stream);
        }
        m->q4_ple_conv_cursor[slot_idx] = 0u;
        m->q4_ple_next_pos[slot_idx] = 0u;
        m->q4_ple_needs_reset[slot_idx] = 1u;
        if (m->q4_ple_shadow_slot == slot_idx) {
            m->q4_ple_conv_cursor_shadow = 0u;
            m->q4_ple_next_pos_shadow = 0u;
            m->q4_ple_needs_reset_shadow = 1u;
        }
        need_sync = 1;
    }
    if (reset_active_recurrent) {
        if (secure_zero) {
            if (m->prefetch_stream) (void)cudaStreamSynchronize(m->prefetch_stream);
            cg_zero_request_scratch_device_locked(m, max_hd);
            need_sync = 1;
        }
    }
    if (need_sync) cudaStreamSynchronize(m->stream);
    if (reset_active_recurrent && secure_zero) {
        cg_zero_request_scratch_host_locked(m);
    }
}

static void cg_reset_kv(uint64_t handle, int secure_zero) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) {
        cg_reset_kv_slot_locked(m, m->active_kv_slot, secure_zero);
        if (secure_zero && m->paged_kv_enabled) cg_reset_paged_kv_locked(m);
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
}

static int32_t cg_select_kv_slot(uint64_t handle, uint32_t slot_idx) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || slot_idx >= m->kv_slot_count) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->active_kv_slot != slot_idx) {
        m->active_kv_slot = slot_idx;
        m->shadow_captured = 0;
    }
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int32_t cg_reset_kv_slot(uint64_t handle, uint32_t slot_idx, uint32_t secure_zero) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || slot_idx >= m->kv_slot_count) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_reset_kv_slot_locked(m, slot_idx, secure_zero != 0u);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int cg_exec_forward_token_graph(
    CudaGraphModel* m,
    uint32_t token_id,
    uint32_t pos,
    int want_logits
) {
    if (m->num_segments == 0u) {
        return cg_encode_single_token(m, token_id, pos, want_logits, 1, NULL, 0u);
    }
    int split_bucket = 0;
    if (pos >= 8192u) split_bucket = 3;
    else if (pos >= 2048u) split_bucket = 2;
    else if (pos >= 512u) split_bucket = 1;
    static const uint32_t kSplitBuckets[4] = { 1u, 8u, 16u, 64u };
    uint32_t gsplits = kSplitBuckets[split_bucket];
    int gslot = split_bucket * CG_GRAPH_MODES + (want_logits ? 1 : 0);
    uint32_t q4_slot = m->active_kv_slot;
    uint32_t ple_reset = (pos == 0u || m->q4_ple_needs_reset[q4_slot] || pos != m->q4_ple_next_pos[q4_slot]) ? 1u : 0u;
    if (ple_reset) {
        m->q4_ple_conv_cursor[q4_slot] = 0u;
    }
    m->h_step_params[0] = token_id;
    m->h_step_params[1] = pos;
    m->h_step_params[2] = m->q4_ple_conv_cursor[q4_slot];
    m->h_step_params[3] = (pos == 0u) ? 1u : 0u;
    m->h_step_params[4] = m->active_kv_slot;
    m->h_step_params[5] = ple_reset;
    if (cudaMemcpyAsync(m->d_step_params, m->h_step_params, 6u * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
        return -1;
    }
    uint32_t seg_idx = 0u, host_moe_step_count = 0u;
    while (seg_idx < m->num_segments) {
        CgGraphSegment* seg = &m->segments[seg_idx];
        if (cg_exec_or_capture_segment(m, seg, gslot, gsplits, want_logits ? 1 : 0, 1) != 0) return -1;
        if (!seg->includes_head && seg->end_layer < m->cfg.num_layers) {
            uint32_t next_stop = (seg_idx + 1u < m->num_segments) ? m->segments[seg_idx + 1u].start_layer : m->cfg.num_layers;
            CgDensePrefetchState dense_pf = { -1, 0, 0 };
            for (uint32_t hl = seg->end_layer; hl < next_stop; ++hl) {
                cg_lookahead_handoff_to_layer(m, hl);
                cg_dense_prefetch_before_attn(m, hl, &dense_pf);
                if (cg_encode_single_layer_dispatch(m, hl, pos, m->d_step_params, gsplits, &dense_pf) != 0) return -1;
                if (((++host_moe_step_count) & 7u) == 0u && m->prefetch_done_event) (void)cudaEventQuery(m->prefetch_done_event);
            }
        }
        seg_idx++;
    }
    if (m->q4_ple_layer_idx >= 0) {
        if (m->q4_ple_conv_slen > 0u) {
            m->q4_ple_conv_cursor[q4_slot] = (m->q4_ple_conv_cursor[q4_slot] + 1u) % m->q4_ple_conv_slen;
        }
        m->q4_ple_needs_reset[q4_slot] = 0u;
        m->q4_ple_next_pos[q4_slot] = pos + 1u;
    }
    return 0;
}

static CudaGraphModel* cg_lookup_token_locked(uint64_t handle, uint32_t token_id, uint32_t pos) {
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) return NULL;
    cg_drain_pending_async_locked(m);
    if (pos >= m->cfg.max_seq_len || token_id >= m->cfg.vocab_size ||
        (m->cfg.qwen4_hc_count > 0u && !m->q4_attached) ||
        (m->cfg.ple_dim > 0u && (!m->ple_model_proj_w || !m->buf_ple_ctx)) ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) ||
        !cg_ensure_kv_capacity(m, pos + 1u, 0)) return NULL;
    return m;
}

static int cg_forward_token(
    uint64_t handle,
    uint32_t token_id,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup_token_locked(handle, token_id, pos);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    int rc = (out_logits != NULL || out_argmax != NULL)
        ? cg_exec_forward_token_graph(m, token_id, pos, out_logits != NULL)
        : cg_encode_single_token(m, token_id, pos, 0, 0, NULL, 0u);
    if (rc != 0) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && out_logits) {
        err = cudaMemcpyAsync(out_logits, m->buf_logits, (size_t)m->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess && out_argmax) {
        err = cudaMemcpyAsync(m->h_argmax_pinned, m->buf_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    if (err == cudaSuccess && out_argmax) *out_argmax = m->h_argmax_pinned[0];
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static int cg_forward_token_sampled(
    uint64_t handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    if (!params || !out_token) return -1;
    if ((params->history_len > 0u && !params->history_tokens) ||
        (params->vocab_bitmask_words > 0u && !params->vocab_bitmask) ||
        !isfinite(params->temperature) || params->temperature < 0.0f ||
        !isfinite(params->top_p) || !isfinite(params->min_p) ||
        !isfinite(params->repetition_penalty) || !isfinite(params->frequency_penalty)) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup_token_locked(handle, token_id, pos);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    int rc = (cg_exec_forward_token_graph(m, token_id, pos, 1) == 0 && cudaGetLastError() == cudaSuccess)
        ? cg_sample_logits_fused(m, params, out_token, out_nan_flag)
        : -1;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return rc;
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_forward_token_sampled(
    uint64_t handle, uint32_t token_id, uint32_t pos,
    const PrismMetalSampleParams* params, uint32_t* out_token, uint8_t* out_nan_flag
) {
    return cg_forward_token_sampled(handle, token_id, pos, params, out_token, out_nan_flag);
}

static int32_t cg_submit_token_sampled(
    uint64_t handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params
) {
    if (!params) return -1;
    if ((params->history_len > 0u && !params->history_tokens) ||
        (params->vocab_bitmask_words > 0u && !params->vocab_bitmask) ||
        !isfinite(params->temperature) || params->temperature < 0.0f ||
        !isfinite(params->top_p) || !isfinite(params->min_p) ||
        !isfinite(params->repetition_penalty) || !isfinite(params->frequency_penalty)) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup_token_locked(handle, token_id, pos);
    if (!m || !m->buf_logits || !m->dummy_bias) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (!m->async_done_ev && cudaEventCreateWithFlags(&m->async_done_ev, cudaEventDisableTiming) != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (!m->d_async_out) {
        m->d_async_out = (uint32_t*)cg_alloc_zero(2u * sizeof(uint32_t));
    }
    if (!m->h_async_out) {
        (void)cudaMallocHost(&m->h_async_out, 2u * sizeof(uint32_t));
    }
    if (!m->async_done_ev || !m->d_async_out || !m->h_async_out) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (cg_exec_forward_token_graph(m, token_id, pos, 1) != 0 ||
        cg_sample_logits_fused_launch_async(
            m->stream, &m->async_sample_ws,
            &m->h_async_hist_pinned, &m->h_async_hist_cap,
            &m->h_async_mask_pinned, &m->h_async_mask_cap,
            m->buf_logits, reinterpret_cast<const uint32_t*>(m->dummy_bias),
            m->cfg.vocab_size, params, m->d_async_out, m->h_async_out) != 0 ||
        cudaEventRecord(m->async_done_ev, m->stream) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess) {
        (void)cudaStreamSynchronize(m->stream);
        m->async_pending = 0;
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    m->async_pending = 1;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int32_t cg_await_token_sampled(
    uint64_t handle,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    if (!out_token) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m || !m->async_pending || !m->async_done_ev || !m->h_async_out) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cudaError_t err = cudaEventSynchronize(m->async_done_ev);
    m->async_pending = 0;
    if (err != cudaSuccess) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    *out_token = m->h_async_out[0];
    if (out_nan_flag) *out_nan_flag = (m->h_async_out[1] != 0u) ? 1u : 0u;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int32_t cg_cancel_pending_async(uint64_t handle) {
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int cg_prefill_tokens_impl(
    uint64_t handle,
    const uint32_t* token_ids,
    const float* ple_tok_batch,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax
) {
    if (!token_ids || num_tokens == 0u) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) cg_drain_pending_async_locked(m);
    int has_q4_ple = (m && m->q4_attached && m->q4_ple_layer_idx >= 0 &&
                      m->q4_ple_key_w != NULL && m->q4_ple_val_w != NULL);
    int use_q4_ple_batch = (ple_tok_batch != NULL && has_q4_ple && m->cfg.ple_dim == 0u);
    if (!m || start_pos > m->cfg.max_seq_len || num_tokens > m->cfg.max_seq_len - start_pos ||
        (m->cfg.qwen4_hc_count > 0u && !m->q4_attached) ||
        (has_q4_ple && ple_tok_batch == NULL && num_tokens > 1u) ||
        (ple_tok_batch != NULL && !use_q4_ple_batch && (m->cfg.ple_dim == 0u || m->q4_attached || m->cfg.qwen4_hc_count > 0u)) ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) ||
        !cg_ensure_kv_capacity(m, start_pos + num_tokens, 0)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] >= m->cfg.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    size_t total_ple = use_q4_ple_batch
        ? (size_t)m->q4_ple_embed_dim
        : (size_t)m->cfg.num_layers * m->cfg.ple_dim;
    uint32_t idx = 0u, chunks_since_sync = 0u;
    while (idx < num_tokens) {
        uint32_t chunk = num_tokens - idx;
        if (chunk > CUDA_GRAPH_PREFILL_CHUNK) chunk = CUDA_GRAPH_PREFILL_CHUNK;
        int is_last = (idx + chunk == num_tokens);
        const float* ple_ptr = ple_tok_batch ? (ple_tok_batch + (size_t)idx * total_ple) : NULL;
        if (cg_encode_prefill_chunk(
                m, token_ids + idx, chunk, start_pos + idx,
                is_last && (out_last_logits != NULL),
                is_last && (out_last_argmax != NULL),
                0, NULL, NULL, 0u, NULL, ple_ptr) != 0) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        idx += chunk;
        chunks_since_sync++;
        if (!is_last && (ple_tok_batch != NULL || chunks_since_sync >= 8u)) {
            if (cudaStreamSynchronize(m->stream) != cudaSuccess) {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            chunks_since_sync = 0u;
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && out_last_logits) {
        err = cudaMemcpyAsync(out_last_logits, m->buf_logits, (size_t)m->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess && out_last_argmax) {
        err = cudaMemcpyAsync(out_last_argmax, m->buf_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static int cg_prefill_tokens(
    uint64_t handle, const uint32_t* token_ids, uint32_t num_tokens, uint32_t start_pos,
    float* out_last_logits, uint32_t* out_last_argmax
) {
    return cg_prefill_tokens_impl(handle, token_ids, NULL, num_tokens, start_pos, out_last_logits, out_last_argmax);
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_graph_prefill_tokens_ple(
    uint64_t handle, const uint32_t* token_ids, const float* ple_tok_batch,
    uint32_t num_tokens, uint32_t start_pos, float* out_last_logits, uint32_t* out_last_argmax
) {
    if (!ple_tok_batch) return -1;
    return cg_prefill_tokens_impl(handle, token_ids, ple_tok_batch, num_tokens, start_pos, out_last_logits, out_last_argmax);
}

static int cg_forward_embed_mrope(
    uint64_t handle,
    const float* embed_f32,
    uint32_t pos,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1,
    float* out_logits,
    uint32_t* out_argmax
) {
    if (!embed_f32) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) cg_drain_pending_async_locked(m);
    if (!m || pos >= m->cfg.max_seq_len ||
        (m->cfg.qwen4_hc_count > 0u && !m->q4_attached) ||
        (m->cfg.ple_dim > 0u && (!m->ple_model_proj_w || !m->buf_ple_ctx)) ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) ||
        !cg_ensure_kv_capacity(m, pos + 1u, 0)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    if (cg_encode_single_token_ex(
            m, 0u, embed_f32, pos, out_logits != NULL, out_argmax != NULL,
            NULL, 0u, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1) != 0) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && out_logits) {
        err = cudaMemcpyAsync(out_logits, m->buf_logits, (size_t)m->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess && out_argmax) {
        err = cudaMemcpyAsync(m->h_argmax_pinned, m->buf_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    if (err == cudaSuccess && out_argmax) *out_argmax = m->h_argmax_pinned[0];
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static int cg_forward_embed(
    uint64_t handle,
    const float* embed_f32,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    return cg_forward_embed_mrope(handle, embed_f32, pos, pos, pos, pos, 0u, 0u, out_logits, out_argmax);
}

static int cg_verify_tokens(
    uint64_t handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    uint32_t* out_argmax
) {
    if (!token_ids || !out_argmax || num_tokens == 0u || num_tokens > 8u) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) cg_drain_pending_async_locked(m);
    if (!m || m->cfg.ple_dim > 0u || m->q4_ple_layer_idx >= 0 ||
        (m->cfg.qwen4_hc_count > 0u && !m->q4_attached) ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        if (m->layers[l].kv_source_layer >= 0 || m->layers[l].sliding_window > 0u) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        if (m->layers[l].layer_kind != PRISM_METAL_LAYER_FULL_ATTN && m->cfg.qwen4_hc_count == 0u) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    if (start_pos > m->cfg.max_seq_len || num_tokens > m->cfg.max_seq_len - start_pos ||
        !cg_ensure_kv_capacity(m, start_pos + num_tokens, 0)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] >= m->cfg.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    if (cg_encode_prefill_chunk(m, token_ids, num_tokens, start_pos, 0, 0, 0, NULL, NULL, 0u, NULL) != 0) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    int is_q4 = (c.qwen4_hc_count > 0u && m->q4_attached) ? 1 : 0;
    int has_sep_lm = cg_has_separate_lm_head(m);
    uint32_t lm_wht = (has_sep_lm && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, c.wht_block_size) : 1u;
    cudaError_t err = cudaGetLastError();

    if (err == cudaSuccess && is_q4) {
        cg_encode_q4_hc_read_batch(
            m, m->q4_final_hc_norm, m->q4_final_hc_down, m->q4_final_hc_up,
            NULL, NULL, m->buf_norm, lm_wht, 0u, 0, num_tokens);
        err = cudaGetLastError();
    }

    /* Batched lm_head path: read lm_head weights ONCE for all num_tokens positions */
    if (err == cudaSuccess && (has_sep_lm || is_q4) && num_tokens > 1u) {
        if (m->buf_verify_logits_cap < num_tokens) {
            cudaFree(m->buf_verify_logits);
            m->buf_verify_logits = (float*)cg_alloc_zero((size_t)num_tokens * c.vocab_size * sizeof(float));
            if (!m->buf_verify_logits) {
                m->buf_verify_logits_cap = 0u;
                (void)cudaGetLastError();
            } else {
                m->buf_verify_logits_cap = num_tokens;
            }
            cg_invalidate_batch_graphs(m);
            cg_invalidate_varlen_graphs(m);
        }
        if (m->buf_verify_logits) {
            if (!is_q4) {
                ck_rmsnorm_wht<<<num_tokens, 256, 0, m->stream>>>(m->buf_x, m->final_norm, m->buf_norm, h, c.rms_norm_eps, lm_wht);
            }
            cg_launch_lm_head_batch(m, m->buf_norm, m->buf_verify_logits, num_tokens);
            for (uint32_t i = 0u; i < num_tokens && err == cudaSuccess; ++i) {
                float* row_logits = m->buf_verify_logits + (size_t)i * c.vocab_size;
                if (c.final_logit_softcap > 0.0f) {
                    ck_softcap_f32<<<(c.vocab_size + 255u) / 256u, 256, 0, m->stream>>>(row_logits, c.vocab_size, c.final_logit_softcap);
                }
                if (m->buf_argmax_pv && m->buf_argmax_pi && c.vocab_size >= 16384u) {
                    ck_argmax_stage1<<<64, 256, 0, m->stream>>>(row_logits, m->buf_argmax_pv, m->buf_argmax_pi, c.vocab_size);
                    ck_argmax_stage2<<<1, 32, 0, m->stream>>>(m->buf_argmax_pv, m->buf_argmax_pi, m->buf_argmax, 64u);
                } else {
                    ck_argmax_f32<<<1, 256, 0, m->stream>>>(row_logits, m->buf_argmax, c.vocab_size);
                }
                err = cudaMemcpyAsync(&out_argmax[i], m->buf_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
            }
            if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return (err == cudaSuccess) ? 0 : -1;
        }
    }

    for (uint32_t i = 0u; i < num_tokens && err == cudaSuccess; ++i) {
        if (is_q4) {
            const float* src_norm = m->buf_norm + (size_t)i * h;
            if (has_sep_lm) {
                cg_launch_gemv_spec(m, m->lm_head_spec, src_norm, m->lm_head_w, m->lm_head_s, NULL, m->buf_logits, c.vocab_size, h, 0u);
            } else if (m->embed_f16) {
                ck_gemv_f16_4w<<<(c.vocab_size + 7u) / 8u, 128, 0, m->stream>>>(src_norm, m->embed_f16, m->buf_logits, c.vocab_size, h);
            } else {
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
        } else {
            ck_rmsnorm_wht<<<1, 256, 0, m->stream>>>(m->buf_x + (size_t)i * h, m->final_norm, m->buf_norm, h, c.rms_norm_eps, lm_wht);
            cg_launch_lm_head_single(m);
        }
        if (c.final_logit_softcap > 0.0f) {
            ck_softcap_f32<<<(c.vocab_size + 255u) / 256u, 256, 0, m->stream>>>(m->buf_logits, c.vocab_size, c.final_logit_softcap);
        }
        cg_launch_argmax(m, c.vocab_size);
        err = cudaMemcpyAsync(&out_argmax[i], m->buf_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static int32_t cg_verify_tree_tokens(
    uint64_t handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint64_t* tree_masks,
    uint32_t num_tokens,
    uint32_t base_pos,
    uint32_t* out_argmaxes,
    float* out_logits
) {
    if (!token_ids || !positions || !tree_masks ||
        (!out_argmaxes && !out_logits) ||
        num_tokens == 0u || num_tokens > PRISM_MAX_TREE_VERIFY_TOKENS) {
        return -1;
    }
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) cg_drain_pending_async_locked(m);
    if (!m || m->q4_attached || m->cfg.qwen4_hc_count > 0u || m->cfg.ple_dim > 0u || m->has_gdn ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) ||
        base_pos > m->cfg.max_seq_len || num_tokens > m->cfg.max_seq_len - base_pos ||
        !cg_ensure_kv_capacity(m, base_pos + num_tokens, 0)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t l = 0u; l < m->cfg.num_layers; ++l) {
        if (m->layers[l].layer_kind != PRISM_METAL_LAYER_FULL_ATTN ||
            m->layers[l].sliding_window > 0u) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] >= m->cfg.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    size_t need_elems = (size_t)num_tokens * (size_t)c.vocab_size;
    if (!m->buf_verify_logits || m->buf_verify_logits_cap < num_tokens) {
        cudaFree(m->buf_verify_logits);
        m->buf_verify_logits = (float*)cg_alloc_zero(need_elems * sizeof(float));
        if (!m->buf_verify_logits) {
            m->buf_verify_logits_cap = 0u;
            (void)cudaGetLastError();
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        m->buf_verify_logits_cap = num_tokens;
    }
    if (cg_encode_prefill_chunk(
            m, token_ids, num_tokens, base_pos, 0, 0, 0,
            positions, NULL, 0u, tree_masks) != 0) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }

    int has_sep_lm = cg_has_separate_lm_head(m);
    uint32_t lm_wht = (has_sep_lm && !m->lm_head_no_wht) ? cg_adaptive_wht_block(h, c.wht_block_size) : 1u;
    ck_rmsnorm_wht<<<num_tokens, 256, 0, m->stream>>>(m->buf_x, m->final_norm, m->buf_norm, h, c.rms_norm_eps, lm_wht);
    cg_launch_lm_head_batch(m, m->buf_norm, m->buf_verify_logits, num_tokens);

    if (c.final_logit_softcap > 0.0f) {
        uint32_t total_v = num_tokens * c.vocab_size;
        ck_softcap_f32<<<(total_v + 255u) / 256u, 256, 0, m->stream>>>(
            m->buf_verify_logits, total_v, c.final_logit_softcap);
    }
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && out_argmaxes != NULL) {
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            float* row_logits = m->buf_verify_logits + (size_t)i * c.vocab_size;
            if (m->buf_argmax_pv && m->buf_argmax_pi && c.vocab_size >= 16384u) {
                ck_argmax_stage1<<<64, 256, 0, m->stream>>>(row_logits, m->buf_argmax_pv, m->buf_argmax_pi, c.vocab_size);
                ck_argmax_stage2<<<1, 32, 0, m->stream>>>(m->buf_argmax_pv, m->buf_argmax_pi, m->buf_argmax + i, 64u);
            } else {
                ck_argmax_f32<<<1, 256, 0, m->stream>>>(row_logits, m->buf_argmax + i, c.vocab_size);
            }
        }
        err = cudaMemcpyAsync(out_argmaxes, m->buf_argmax, (size_t)num_tokens * sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess && out_logits != NULL) {
        err = cudaMemcpyAsync(out_logits, m->buf_verify_logits, need_elems * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static int cg_prefill_last_hidden(
    uint64_t handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_hidden
) {
    if (!token_ids || num_tokens == 0u || !out_last_hidden) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) cg_drain_pending_async_locked(m);
    if (!m || m->q4_attached || m->cfg.qwen4_hc_count > 0u || m->cfg.ple_dim > 0u ||
        (m->q4_ple_layer_idx >= 0 && num_tokens > 1u) ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) ||
        start_pos > m->cfg.max_seq_len || num_tokens > m->cfg.max_seq_len - start_pos ||
        !cg_ensure_kv_capacity(m, start_pos + num_tokens, 0)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        if (token_ids[i] >= m->cfg.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    uint32_t idx = 0u;
    while (idx < num_tokens) {
        uint32_t chunk = num_tokens - idx;
        if (chunk > CUDA_GRAPH_PREFILL_CHUNK) chunk = CUDA_GRAPH_PREFILL_CHUNK;
        int is_last = (idx + chunk == num_tokens);
        if (cg_encode_prefill_chunk(m, token_ids + idx, chunk, start_pos + idx, 0, 0, is_last, NULL, NULL, 0u, NULL) != 0) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        idx += chunk;
    }
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(out_last_hidden, m->buf_norm, (size_t)m->cfg.hidden_size * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

static int cg_prefill_rerank_batch(
    uint64_t handle,
    const uint32_t* prefix_ids,
    uint32_t prefix_len,
    uint32_t prefix_cached_len,
    const uint32_t* doc_token_ids,
    const uint32_t* doc_offsets,
    uint32_t num_docs,
    float* out_last_hiddens
) {
    if ((prefix_len > 0u && !prefix_ids) || prefix_cached_len > prefix_len || !doc_token_ids || !doc_offsets || num_docs == 0u || !out_last_hiddens) {
        return -1;
    }
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (m) cg_drain_pending_async_locked(m);
    if (!m || m->q4_attached || m->cfg.qwen4_hc_count > 0u || m->cfg.ple_dim > 0u || m->has_gdn ||
        (m->has_ext_tiered_moe && !m->ext_moe_fetch_fn) || doc_offsets[0] != 0u) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t d = 0u; d < num_docs; ++d) {
        if (doc_offsets[d + 1u] <= doc_offsets[d]) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    uint32_t total_doc_tokens = doc_offsets[num_docs];
    if (total_doc_tokens == 0u || prefix_len > m->cfg.max_seq_len ||
        total_doc_tokens > m->cfg.max_seq_len - prefix_len ||
        !cg_ensure_kv_capacity(m, prefix_len + total_doc_tokens, 1)) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t i = 0u; i < prefix_len; ++i) {
        if (prefix_ids[i] >= m->cfg.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    for (uint32_t i = 0u; i < total_doc_tokens; ++i) {
        if (doc_token_ids[i] >= m->cfg.vocab_size) {
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
    }
    uint32_t* rope_pos = (uint32_t*)malloc((size_t)total_doc_tokens * sizeof(uint32_t));
    uint32_t* doc_starts = (uint32_t*)malloc((size_t)total_doc_tokens * sizeof(uint32_t));
    if (!rope_pos || !doc_starts) {
        free(rope_pos); free(doc_starts);
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    for (uint32_t d = 0u; d < num_docs; ++d) {
        uint32_t s = doc_offsets[d];
        uint32_t e = doc_offsets[d + 1u];
        for (uint32_t k = s; k < e; ++k) {
            rope_pos[k] = prefix_len + (k - s);
            doc_starts[k] = prefix_len + s;
        }
    }
    size_t h = m->cfg.hidden_size;
    if (!m->buf_rerank_out || m->rerank_out_cap < num_docs) {
        cudaFree(m->buf_rerank_out);
        uint32_t ncap = (num_docs < 64u) ? 64u : num_docs;
        m->buf_rerank_out = (float*)cg_alloc_zero((size_t)ncap * h * sizeof(float));
        if (!m->buf_rerank_out) {
            free(rope_pos); free(doc_starts);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        m->rerank_out_cap = ncap;
    }

    uint32_t p_idx = prefix_cached_len;
    while (p_idx < prefix_len) {
        uint32_t chunk = prefix_len - p_idx;
        if (chunk > CUDA_GRAPH_PREFILL_CHUNK) chunk = CUDA_GRAPH_PREFILL_CHUNK;
        if (cg_encode_prefill_chunk(m, prefix_ids + p_idx, chunk, p_idx, 0, 0, 0, NULL, NULL, 0u, NULL) != 0) {
            free(rope_pos); free(doc_starts);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        p_idx += chunk;
    }

    uint32_t d_idx = 0u;
    while (d_idx < total_doc_tokens) {
        uint32_t chunk = total_doc_tokens - d_idx;
        if (chunk > CUDA_GRAPH_PREFILL_CHUNK) chunk = CUDA_GRAPH_PREFILL_CHUNK;
        if (cg_encode_prefill_chunk(
                m, doc_token_ids + d_idx, chunk, prefix_len + d_idx,
                0, 0, 0, rope_pos + d_idx, doc_starts + d_idx, prefix_len, NULL) != 0) {
            free(rope_pos); free(doc_starts);
            PRISM_MUTEX_UNLOCK(&g_cg_mutex);
            return -1;
        }
        uint32_t g_src[256], g_dst[256], g_cnt = 0u;
        for (uint32_t d = 0u; d < num_docs; ++d) {
            uint32_t last_tok = doc_offsets[d + 1u] - 1u;
            if (last_tok >= d_idx && last_tok < d_idx + chunk) {
                g_src[g_cnt] = last_tok - d_idx;
                g_dst[g_cnt] = d;
                g_cnt++;
                if (g_cnt == 256u) {
                    if (cudaMemcpyAsync(m->buf_gather_src, g_src, (size_t)g_cnt * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
                        cudaMemcpyAsync(m->buf_gather_dst, g_dst, (size_t)g_cnt * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
                        free(rope_pos); free(doc_starts);
                        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                        return -1;
                    }
                    ck_rmsnorm_gather<<<g_cnt, 256, 0, m->stream>>>(
                        m->buf_x, m->final_norm, m->buf_gather_src, m->buf_gather_dst,
                        m->buf_rerank_out, m->cfg.hidden_size, m->cfg.rms_norm_eps);
                    g_cnt = 0u;
                }
            }
        }
        if (g_cnt > 0u) {
            if (cudaMemcpyAsync(m->buf_gather_src, g_src, (size_t)g_cnt * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
                cudaMemcpyAsync(m->buf_gather_dst, g_dst, (size_t)g_cnt * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream) != cudaSuccess) {
                free(rope_pos); free(doc_starts);
                PRISM_MUTEX_UNLOCK(&g_cg_mutex);
                return -1;
            }
            ck_rmsnorm_gather<<<g_cnt, 256, 0, m->stream>>>(
                m->buf_x, m->final_norm, m->buf_gather_src, m->buf_gather_dst,
                m->buf_rerank_out, m->cfg.hidden_size, m->cfg.rms_norm_eps);
        }
        d_idx += chunk;
    }

    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(out_last_hiddens, m->buf_rerank_out, (size_t)num_docs * h * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(m->stream);
    free(rope_pos);
    free(doc_starts);
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return (err == cudaSuccess) ? 0 : -1;
}

#include "cuda_batch_decode.cuh"
#include "cuda_paged_varlen.cuh"
#include "cuda_varlen_runtime.cuh"

static int cg_set_external_moe_provider(
    uint64_t handle,
    PrismExternalMoeFetchFn fetch_fn,
    PrismExternalMoeReleaseFn release_fn,
    void* user_ctx
) {
    if (fetch_fn != NULL && release_fn == NULL) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);
    if (m->copy_stream) (void)cudaStreamSynchronize(m->copy_stream);
    m->ext_moe_fetch_fn = fetch_fn;
    m->ext_moe_release_fn = release_fn;
    m->ext_moe_prefetch_async_fn = NULL;
    m->ext_moe_v2_flags = 0u;
    m->ext_moe_user_ctx = user_ctx;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static int cg_set_external_moe_provider_v2(
    uint64_t handle,
    const PrismExternalMoeProviderV2Desc* desc
) {
    if (!desc || desc->struct_size < sizeof(PrismExternalMoeProviderV2Desc)) return -1;
    if (desc->fetch_fn != NULL && desc->release_fn == NULL) return -1;
    PRISM_MUTEX_LOCK(&g_cg_mutex);
    CudaGraphModel* m = cg_lookup(handle);
    if (!m) {
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        return -1;
    }
    cg_drain_pending_async_locked(m);
    if (m->stream) (void)cudaStreamSynchronize(m->stream);
    if (m->copy_stream) (void)cudaStreamSynchronize(m->copy_stream);
    m->ext_moe_fetch_fn = desc->fetch_fn;
    m->ext_moe_release_fn = desc->release_fn;
    m->ext_moe_prefetch_async_fn = (desc->fetch_fn != NULL) ? desc->prefetch_async_fn : NULL;
    m->ext_moe_v2_flags = (desc->fetch_fn != NULL) ? desc->flags : 0u;
    m->ext_moe_user_ctx = desc->user_ctx;
    PRISM_MUTEX_UNLOCK(&g_cg_mutex);
    return 0;
}

static const PrismGpuGraphVTable g_cuda_graph_vtable = {
    PRISM_GRAPH_ABI_VERSION,
    0u,
    cg_create,
    cg_destroy,
    cg_attach_ple,
    cg_set_ple_tok,
    cg_attach_qwen4,
    cg_set_qwen4_ple_embed,
    cg_reset_kv,
    cg_forward_token,
    cg_prefill_tokens,
    cg_prefill_last_hidden,
    cg_prefill_rerank_batch
};

/* ==================== 4x L2 Rotating Eviction VRAM Decode Floor Probe ==================== */

__global__ __launch_bounds__(256, 2) void ck_decode_floor_stream_read(
    const uint4* __restrict__ src,
    uint4* __restrict__ sink,
    size_t n_vec4
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = tid; i < n_vec4; i += stride) {
        uint4 v = __ldg(&src[i]);
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    uint32_t lane = threadIdx.x & 31u;
    for (int off = 16; off > 0; off >>= 1) {
        acc.x ^= __shfl_down_sync(0xFFFFFFFFu, acc.x, off);
        acc.y ^= __shfl_down_sync(0xFFFFFFFFu, acc.y, off);
        acc.z ^= __shfl_down_sync(0xFFFFFFFFu, acc.z, off);
        acc.w ^= __shfl_down_sync(0xFFFFFFFFu, acc.w, off);
    }
    if (lane == 0u) {
        size_t slot = (size_t)blockIdx.x * 8u + (threadIdx.x >> 5);
        sink[slot] = acc;
    }
}

extern "C" PRISM_HAL_EXPORT int prism_cuda_measure_decode_floor_gbps(double* out_gbps) {
    if (!out_gbps) return -1;
    *out_gbps = 0.0;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return -1;
    }

    const size_t min_bytes = 256ull * 1024ull * 1024ull;
    const size_t l2_bytes = (prop.l2CacheSize > 0) ? (size_t)prop.l2CacheSize : (64ull * 1024ull * 1024ull);
    size_t buf_bytes = (l2_bytes * 4ull > min_bytes) ? (l2_bytes * 4ull) : min_bytes;
    const size_t chunk_count = 4ull;
    const size_t align_bytes = chunk_count * 4096ull;
    buf_bytes = ((buf_bytes + align_bytes - 1ull) / align_bytes) * align_bytes;

    size_t free_vram = 0u, total_vram = 0u;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 64ull * 1024ull * 1024ull) {
        size_t max_safe = free_vram - 32ull * 1024ull * 1024ull;
        if (buf_bytes > max_safe) {
            buf_bytes = (max_safe / align_bytes) * align_bytes;
        }
    }
    if (buf_bytes < 64ull * 1024ull * 1024ull) {
        return -1;
    }
    size_t chunk_bytes = buf_bytes / chunk_count;
    size_t chunk_vec4 = chunk_bytes / sizeof(uint4);
    if (chunk_vec4 == 0u) return -1;

    uint32_t sm_count = (prop.multiProcessorCount > 0) ? (uint32_t)prop.multiProcessorCount : 32u;
    uint32_t grid_blocks = sm_count * 16u;
    if (grid_blocks < 64u) grid_blocks = 64u;
    if (grid_blocks > 1024u) grid_blocks = 1024u;

    uint4* d_buf = NULL;
    uint4* d_sink = NULL;
    cudaStream_t probe_stream = NULL;
    cudaEvent_t ev_start = NULL;
    cudaEvent_t ev_end = NULL;
    int rc = -1;

    if (cudaMalloc((void**)&d_buf, buf_bytes) != cudaSuccess ||
        cudaMalloc((void**)&d_sink, (size_t)grid_blocks * 8u * sizeof(uint4)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&probe_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev_start) != cudaSuccess ||
        cudaEventCreate(&ev_end) != cudaSuccess) {
        goto cleanup;
    }

    if (cudaMemsetAsync(d_buf, 0x5A, buf_bytes, probe_stream) != cudaSuccess ||
        cudaMemsetAsync(d_sink, 0, (size_t)grid_blocks * 8u * sizeof(uint4), probe_stream) != cudaSuccess) {
        goto cleanup;
    }

    /* Warmup sweep over all chunks so DRAM pages are resident and L2 state is primed. */
    for (size_t c = 0u; c < chunk_count; ++c) {
        ck_decode_floor_stream_read<<<grid_blocks, 256, 0, probe_stream>>>(
            d_buf + c * chunk_vec4, d_sink, chunk_vec4);
    }
    if (cudaStreamSynchronize(probe_stream) != cudaSuccess) {
        goto cleanup;
    }

    {
        const size_t num_passes = 8ull;
        if (cudaEventRecord(ev_start, probe_stream) != cudaSuccess) goto cleanup;
        for (size_t pass = 0u; pass < num_passes; ++pass) {
            for (size_t step = 0u; step < chunk_count; ++step) {
                size_t c = (step + pass) % chunk_count;
                ck_decode_floor_stream_read<<<grid_blocks, 256, 0, probe_stream>>>(
                    d_buf + c * chunk_vec4, d_sink, chunk_vec4);
            }
        }
        if (cudaEventRecord(ev_end, probe_stream) != cudaSuccess ||
            cudaEventSynchronize(ev_end) != cudaSuccess) {
            goto cleanup;
        }
        float elapsed_ms = 0.0f;
        if (cudaEventElapsedTime(&elapsed_ms, ev_start, ev_end) == cudaSuccess &&
            elapsed_ms > 0.0f && std::isfinite(elapsed_ms)) {
            double total_bytes = (double)num_passes * (double)buf_bytes;
            double secs = (double)elapsed_ms * 1e-3;
            double gbps = (total_bytes / secs) / 1e9;
            if (std::isfinite(gbps) && gbps > 0.0) {
                *out_gbps = gbps;
                rc = 0;
            }
        }
    }

cleanup:
    if (ev_end) cudaEventDestroy(ev_end);
    if (ev_start) cudaEventDestroy(ev_start);
    if (probe_stream) cudaStreamDestroy(probe_stream);
    if (d_sink) cudaFree(d_sink);
    if (d_buf) cudaFree(d_buf);
    (void)cudaGetLastError();
    return rc;
}

#include "cuda_decode_floor.cuh"
#include "cuda_gdn_snapshot.cuh"

#endif /* PRISM_HAL_CUDA_GRAPH_RUNTIME_CUH */
