#ifndef PRISM_HAL_METAL_GRAPH_H
#define PRISM_HAL_METAL_GRAPH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_METAL_QUANT_W8 0u
#define PRISM_METAL_QUANT_W4_HADAMARD_128 1u
#define PRISM_METAL_QUANT_FP8_E4M3 2u
#define PRISM_METAL_QUANT_FP8_UE8M0 3u
#define PRISM_METAL_QUANT_NVFP4_E2M1 4u
#define PRISM_METAL_QUANT_GGML 5u

#define PRISM_METAL_MOE_NONE 0u
#define PRISM_METAL_MOE_GEMMA4_PARALLEL 1u
#define PRISM_METAL_MOE_SPARSE_SOFTMAX 2u
#define PRISM_METAL_MOE_SIGMOID_BIAS_NOAUX_TC 3u
#define PRISM_METAL_MOE_SQRTSOFTPLUS 4u

/* Bit-packed slot quantization descriptor (0 = legacy weight_quant_mask / cfg->quant_mode fallback). */
#define PRISM_METAL_SLOT_QUANT_VALID 0x80000000u
#define PRISM_METAL_SLOT_PACK(qmode, ggml_type) \
    (PRISM_METAL_SLOT_QUANT_VALID | ((uint32_t)(qmode) & 0xFFu) | (((uint32_t)(ggml_type) & 0xFFu) << 8))
#define PRISM_METAL_SLOT_IS_SET(v) (((uint32_t)(v) & PRISM_METAL_SLOT_QUANT_VALID) != 0u)
#define PRISM_METAL_SLOT_MODE(v) ((uint32_t)(v) & 0xFFu)
#define PRISM_METAL_SLOT_GGML_TYPE(v) (((uint32_t)(v) >> 8) & 0xFFu)

#define PRISM_METAL_ACT_SWIGLU 0u
#define PRISM_METAL_ACT_GEGLU 1u

#define PRISM_METAL_LAYER_FULL_ATTN 0u
#define PRISM_METAL_LAYER_LINEAR_GDN 1u

#define PRISM_METAL_PARTIAL_ROTARY_INHERIT 0xFFFFFFFFu
#define PRISM_METAL_PARTIAL_ROTARY_NOPE 0xFFFFFFFEu

#define PRISM_ATTN_FLAG_V_NORM (1u << 0)
#define PRISM_ATTN_FLAG_ATTN_SCALE_ONE (1u << 1)
#define PRISM_ATTN_FLAG_PROPORTIONAL_ROPE (1u << 2)
#define PRISM_ATTN_FLAG_GDN_OUTPUT_GATE_SIGMOID (1u << 3)
#define PRISM_ATTN_FLAG_INTERLEAVED_ROPE (1u << 4)
#define PRISM_ATTN_FLAG_MOE_NO_NORM_TOPK (1u << 5)
#define PRISM_ATTN_FLAG_GDN_TILED_KH (1u << 6)
#define PRISM_ATTN_FLAG_GPT_OSS_SWIGLU (1u << 7)
#define PRISM_ATTN_FLAG_GGML_EMBED_TABLE (1u << 8)

#define PRISM_KV_DTYPE_INT8 0u
#define PRISM_KV_DTYPE_FP16 1u
#define PRISM_KV_DTYPE_FP8  2u
#define PRISM_MAX_KV_SLOTS  16u
#define PRISM_MAX_TREE_VERIFY_TOKENS 16u

typedef uint64_t PrismMetalGraphHandle;

typedef struct PrismMetalModelConfig {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t group_size;
    uint32_t wht_block_size;
    float rms_norm_eps;
    float rope_theta;
    uint32_t quant_mode;         /* 0 = W8, 1 = W4_HADAMARD_128 */
    uint32_t partial_rotary_dim; /* 0 = full head_dim; PRISM_METAL_PARTIAL_ROTARY_NOPE = NoPE */
    uint32_t attn_output_gate;   /* 0/1 */
    uint32_t act_kind;           /* 0 = SwiGLU, 1 = GeGLU */
    float attn_logit_softcap;    /* <= 0 disables */
    float final_logit_softcap;   /* <= 0 disables */
    uint32_t gdn_conv_kernel;
    uint32_t gdn_num_k_heads;
    uint32_t gdn_k_head_dim;
    uint32_t gdn_num_v_heads;
    uint32_t gdn_v_head_dim;
    float embed_scale; /* <= 0 means 1.0 */
    /* bit 0: v_norm, bit 1: attn_scale_one, bit 2: proportional_rope, bit 3: gdn_output_gate_sigmoid,
     * bit 4 (16): interleaved_rope (GGUF normal RoPE), bit 5 (32): moe_no_norm_topk,
     * bit 6 (64): gdn_tiled_kh, bit 7 (128): gpt_oss_swiglu,
     * bit 8 (256): ggml_embed_table (allows embed_tokens == NULL in create; attach via attach_embed_ggml) */
    uint32_t attn_flags;
    /* MoE (Gemma-4 Parallel MoE or Qwen4 FusedSparseMoe; 0 = disabled) */
    uint32_t moe_num_experts;
    uint32_t moe_top_k;
    uint32_t moe_inter_dim;
    /* Gemma-4 E2B/E4B Per-Layer Input (0 = disabled) */
    uint32_t ple_dim;
    /* Qwen4 Hyper-Connections (0 = disabled) */
    uint32_t qwen4_hc_count;
    uint32_t qwen4_hc_lowrank;
    /* Phase 2A extensions (appended for ABI 200 compatibility; zero-init = legacy behavior) */
    uint32_t lm_head_ggml_type;        /* standard GGML type ID when lm_head_quant_mode == PRISM_METAL_QUANT_GGML */
    uint32_t moe_mode;                 /* 0=none, 1=gemma4_parallel, 2=sparse_softmax, 3=sigmoid_bias_noaux_tc, 4=sqrtsoftplus */
    float swiglu_limit;                /* <= 0 disables */
    uint32_t rope_inv_freq_len;        /* 0 disables custom GPU RoPE tables */
    float rope_attn_factor;            /* <= 0 means 1.0 */
    const float* rope_inv_freq_global; /* nullable [rope_inv_freq_len] */
    const float* rope_inv_freq_local;  /* nullable [rope_inv_freq_len] */
    /* Phase 3 (HW-3A) extensions (appended for ABI 200 compatibility; zero-init = INT8 + single slot) */
    uint32_t kv_cache_dtype;           /* 0 = INT8, 1 = FP16, 2 = FP8 E4M3 */
    uint32_t kv_slot_count;            /* 0 or 1 = single slot; 2..=PRISM_MAX_KV_SLOTS = multi-slot KV pool */
} PrismMetalModelConfig;

typedef struct PrismMetalLayerDesc {
    uint32_t layer_kind;         /* 0 = full_attention, 1 = linear_attention (GDN) */
    uint32_t sliding_window;     /* 0 = global, >0 = local window */
    uint32_t weight_quant_mask;  /* 2 bits/slot: 0 = inherit cfg->quant_mode, 1 = W8, 2 = W4 */
    uint32_t num_kv_heads;       /* 0 = inherit cfg->num_kv_heads */
    uint32_t head_dim;           /* 0 = inherit cfg->head_dim */
    uint32_t partial_rotary_dim; /* 0xFFFFFFFF = inherit cfg->partial_rotary_dim; 0xFFFFFFFE = NoPE; 0 = full head_dim */
    float rope_theta;            /* <= 0 = inherit cfg->rope_theta */
    float layer_scalar;          /* <= 0 means 1.0 */
    const float* input_norm;
    /* Full-Attention weights (W8 int8_t or W4 packed uint8_t nibbles) */
    const uint8_t* q_w;
    const float* q_s;
    const float* q_b; /* nullable */
    const uint8_t* k_w;
    const float* k_s;
    const float* k_b; /* nullable */
    const uint8_t* v_w;
    const float* v_s;
    const float* v_b; /* nullable */
    const uint8_t* o_w;
    const float* o_s;
    const float* o_b; /* nullable */
    const float* q_norm; /* nullable */
    const float* k_norm; /* nullable */
    /* Gated DeltaNet weights (nullable when layer_kind == 0) */
    const uint8_t* gdn_in_proj_qkv_w;
    const float* gdn_in_proj_qkv_s;
    const uint8_t* gdn_in_proj_z_w;
    const float* gdn_in_proj_z_s;
    const uint8_t* gdn_in_proj_a_w;
    const float* gdn_in_proj_a_s;
    const uint8_t* gdn_in_proj_b_w;
    const float* gdn_in_proj_b_s;
    const uint8_t* gdn_out_proj_w;
    const float* gdn_out_proj_s;
    const float* gdn_conv1d_weight;
    const float* gdn_a_log;
    const float* gdn_dt_bias;
    const float* gdn_norm_weight;
    /* Post-attention norm & Dense MLP */
    const float* post_attn_norm;
    const float* attn_post_norm; /* nullable (Gemma 4 post_attention_layernorm applied to o_proj before residual) */
    const float* mlp_post_norm;  /* nullable (Gemma 4 post_feedforward_layernorm applied to down_proj before residual) */
    const uint8_t* gate_w;
    const float* gate_s;
    const uint8_t* up_w;
    const float* up_s;
    const uint8_t* down_w;
    const float* down_s;
    /* Gemma-4 Parallel MoE per-layer weights (nullable when cfg->moe_num_experts == 0) */
    const float* moe_router_proj_w;    /* [E, H] f32 */
    const float* moe_router_scale;     /* [H] f32 */
    const float* moe_per_expert_scale; /* [E] f32 */
    const float* moe_pre_norm_2;       /* [H] f32 */
    const float* moe_post_norm_1;      /* [H] f32 */
    const float* moe_post_norm_2;      /* [H] f32 */
    const uint8_t* moe_gate_up_w;      /* contiguous [E, 2*moe_inter, stride_h] */
    const float* moe_gate_up_s;        /* contiguous [E, 2*moe_inter, g_h] */
    const uint8_t* moe_down_w;         /* contiguous [E, H, stride_m] */
    const float* moe_down_s;           /* contiguous [E, H, g_m] */
    uint32_t moe_is_w4;                /* 0 = W8, 1 = W4 */
    uint32_t moe_down_wht;             /* adaptive WHT block for moe_inter */
    /* Gemma-4 E2B/E4B per-layer overrides (inter_dim=0 inherits cfg; kv_source_layer<0 means own KV) */
    uint32_t inter_dim;
    int32_t kv_source_layer;
    const uint8_t* ple_gate_w;
    const float* ple_gate_s;
    uint32_t ple_gate_w4;
    const uint8_t* ple_proj_w;
    const float* ple_proj_s;
    uint32_t ple_proj_w4;
    const float* ple_post_norm;
    /* Phase 2A extensions (appended for ABI 200 compatibility; zero-init = legacy behavior) */
    uint32_t slot_quant_types[12];     /* 0 = legacy weight_quant_mask; else PRISM_METAL_SLOT_PACK(mode, ggml_type) */
    uint32_t moe_quant_mode;           /* 0 = legacy moe_is_w4 (0=W8, 1=W4); else PRISM_METAL_SLOT_PACK(mode, ggml_type) */
    uint32_t moe_ggml_type;            /* standard GGML type ID for MoE gate_up when using PRISM_METAL_QUANT_GGML */
    uint32_t moe_down_quant_type;      /* 0 = inherit moe_quant_mode/moe_ggml_type; else PRISM_METAL_SLOT_PACK(mode, ggml_type) */
    uint32_t moe_has_dense_mlp;        /* 0/1 for alternating Dense/MoE layers */
    const float* moe_router_bias;      /* nullable [moe_num_experts] router bias */
    const float* moe_shared_expert_gate; /* nullable [H] sigmoid gate for shared expert */
    /* Phase 2C: attn_sinks, full-vec QK-Norm, and External Tiered/NVMe MoE */
    const float* attn_sinks;           /* nullable [num_q_heads] */
    uint32_t q_norm_len;               /* 0 = head_dim (per-head); num_q_heads*head_dim = full-vec */
    uint32_t k_norm_len;               /* 0 = head_dim (per-head); num_kv_heads*head_dim = full-vec */
    uint32_t moe_external_tiered;      /* 0 = standard; 1 = external tiered/NVMe experts + GPU VRAM GGML hot cache */
    uint32_t moe_split_gate_up;        /* 0 = fused gate_up; 1 = separate gate + up tensors (GGUF split experts) */
    uint32_t moe_up_ggml_type;         /* standard GGML type for up when split (0 = same as moe_ggml_type) */
    uint32_t moe_interleaved_gate_up;  /* 1 = fused gate_up has interleaved rows [g0,u0,g1,u1,...] if applicable */
    const float* moe_gate_bias;        /* nullable [E * moe_inter] f32 */
    const float* moe_up_bias;          /* nullable [E * moe_inter] f32 */
    const float* moe_down_bias;        /* nullable [E * H] f32 */
    const float* moe_router_linear_bias; /* nullable [E] f32 bias added to router logits BEFORE softmax/sigmoid (e.g., gpt-oss ffn_gate_inp.bias; distinct from DeepSeek/MiniMax e_score_correction_bias in moe_router_bias) */
} PrismMetalLayerDesc;

typedef struct PrismExternalExpertSlice {
    const uint8_t* gate_ptr;
    size_t gate_bytes;
    uint32_t gate_ggml_type;
    const uint8_t* up_ptr;
    size_t up_bytes;
    uint32_t up_ggml_type;
    const uint8_t* down_ptr;
    size_t down_bytes;
    uint32_t down_ggml_type;
} PrismExternalExpertSlice;

typedef int (*PrismExternalMoeFetchFn)(
    void* user_ctx,
    uint32_t layer_idx,
    const uint32_t* expert_ids,
    uint32_t num_experts,
    PrismExternalExpertSlice* out_slices
);
typedef void (*PrismExternalMoeReleaseFn)(void* user_ctx);

#define PRISM_EXT_MOE_V2_FLAG_ASYNC_PREFETCH (1u << 0)

typedef int (*PrismExternalMoePrefetchAsyncFn)(
    void* user_ctx,
    uint32_t layer_idx,
    const uint32_t* expert_ids,
    uint32_t num_experts,
    uint32_t is_speculative /* 0 = same-layer exact miss, 1 = next-layer lookahead */
);

typedef struct PrismExternalMoeProviderV2Desc {
    uint32_t struct_size; /* sizeof(PrismExternalMoeProviderV2Desc) */
    uint32_t flags;
    PrismExternalMoeFetchFn fetch_fn;
    PrismExternalMoeReleaseFn release_fn;
    PrismExternalMoePrefetchAsyncFn prefetch_async_fn; /* nullable */
    void* user_ctx;
} PrismExternalMoeProviderV2Desc;

typedef struct PrismMetalQwen4LayerDesc {
    const float* attn_hc_norm;       /* [hc * H] */
    const float* attn_hc_down;       /* [lowrank * hc * H] */
    const float* attn_hc_up;         /* [hc * H * lowrank] */
    const float* attn_hc_inject;     /* [hc * hc * H] */
    const float* mlp_hc_norm;        /* [hc * H] */
    const float* mlp_hc_down;        /* [lowrank * hc * H] */
    const float* mlp_hc_up;          /* [hc * H * lowrank] */
    const float* mlp_hc_inject;      /* [hc * hc * H] */
    const float* shared_expert_gate; /* [H], nullable */
} PrismMetalQwen4LayerDesc;

typedef struct PrismQsaLayerDesc {
    uint32_t layer_idx;
    uint32_t hidden_size;
    uint32_t n_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t budget;
    uint32_t compress_ratio;
    float eps;
    const uint8_t* q_w;
    const float* q_s;
    uint32_t q_quant_slot;
    uint32_t _pad_q;
    const uint8_t* k_w;
    const float* k_s;
    uint32_t k_quant_slot;
    uint32_t _pad_k;
    const uint8_t* weights_w; /* nullable */
    const float* weights_s;   /* nullable */
    uint32_t weights_quant_slot;
    uint32_t has_weights_proj;
    const float* q_norm;        /* nullable */
    uint32_t q_norm_len;
    uint32_t k_norm_weight_len;
    const float* k_norm_weight; /* nullable */
    const float* k_norm_bias;   /* nullable */
    uint32_t k_norm_bias_len;
    uint32_t _pad_tail;
} PrismQsaLayerDesc;

#define PRISM_GRAPH_ABI_VERSION 200u

typedef struct PrismGpuGraphVTable {
    uint32_t abi_version;
    uint32_t reserved;
    uint64_t (*create)(
        const PrismMetalModelConfig* cfg,
        const float* embed_tokens,
        const float* final_norm,
        const uint8_t* lm_head_w,
        const float* lm_head_s,
        uint32_t lm_head_quant_mode,
        const PrismMetalLayerDesc* layers
    );
    void (*destroy)(uint64_t model_handle);
    int (*attach_ple)(
        uint64_t model_handle,
        const uint8_t* model_proj_w,
        const float* model_proj_s,
        uint32_t model_proj_w4,
        const float* proj_norm
    );
    int (*set_ple_tok)(uint64_t model_handle, const float* ple_tok_scaled);
    int (*attach_qwen4)(
        uint64_t model_handle,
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
    );
    int (*set_qwen4_ple_embed)(uint64_t model_handle, const float* ple_embed);
    void (*reset_kv)(uint64_t model_handle, int secure_zero);
    int (*forward_token)(
        uint64_t model_handle,
        uint32_t token_id,
        uint32_t pos,
        float* out_logits,
        uint32_t* out_argmax
    );
    int (*prefill_tokens)(
        uint64_t model_handle,
        const uint32_t* token_ids,
        uint32_t num_tokens,
        uint32_t start_pos,
        float* out_last_logits,
        uint32_t* out_last_argmax
    );
    int (*prefill_last_hidden)(
        uint64_t model_handle,
        const uint32_t* token_ids,
        uint32_t num_tokens,
        uint32_t start_pos,
        float* out_last_hidden
    );
    int (*prefill_rerank_batch)(
        uint64_t model_handle,
        const uint32_t* prefix_ids,
        uint32_t prefix_len,
        uint32_t prefix_cached_len,
        const uint32_t* doc_token_ids,
        const uint32_t* doc_offsets,
        uint32_t num_docs,
        float* out_last_hiddens
    );
} PrismGpuGraphVTable;

typedef struct PrismMetalSampleParams {
    float temperature;
    float top_p;
    float min_p;
    uint32_t top_k;
    float repetition_penalty;
    float frequency_penalty;
    uint64_t rng_seed;
    const uint32_t* history_tokens;
    uint32_t history_len;
    const uint32_t* vocab_bitmask;
    uint32_t vocab_bitmask_words;
} PrismMetalSampleParams;

/* Phase 2 (ABI 210 optional extension): Paged KV, Varlen Batch, and Weight Repack flags. */
#define PRISM_KV_BLOCK_SIZE 16u
#define PRISM_MAX_PAGED_SEQS 64u
#define PRISM_MAX_VARLEN_TOKENS 512u
#define PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO 0u
#define PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF  (1u << 0)

typedef struct PrismPhase2Config {
    uint32_t struct_size;              /* sizeof(PrismPhase2Config) */
    uint32_t flags;                    /* PRISM_PHASE2_FLAG_WEIGHT_REPACK_* */
    uint32_t paged_kv_block_size;      /* 0 = unchanged, else block size (e.g. PRISM_KV_BLOCK_SIZE) */
    uint32_t paged_kv_num_blocks;      /* 0 = unchanged, else physical block pool count */
    uint32_t max_varlen_tokens;        /* 0 = default PRISM_MAX_VARLEN_TOKENS */
    uint32_t max_paged_seqs;           /* 0 = default PRISM_MAX_PAGED_SEQS */
    float repack_vram_budget_ratio;    /* 0.0 = default heuristic, else (0.0, 1.0] */
    uint32_t reserved;                 /* must be 0 */
} PrismPhase2Config;

typedef struct PrismPhase2Status {
    uint32_t struct_size;              /* sizeof(PrismPhase2Status) */
    uint32_t active_flags;             /* effective PRISM_PHASE2_FLAG_* */
    uint32_t paged_kv_enabled;         /* 0/1 */
    uint32_t paged_kv_block_size;      /* active block size (0 if disabled) */
    uint32_t paged_kv_num_blocks;      /* allocated physical blocks */
    uint32_t weight_repack_active;     /* 0/1 */
    uint32_t repacked_layer_count;     /* number of layers repacked */
    uint32_t varlen_batch_supported;   /* 0/1 */
    uint64_t repacked_bytes;           /* GPU bytes used by repacked weights */
} PrismPhase2Status;

typedef struct PrismVarlenSeqDesc {
    uint32_t struct_size;              /* sizeof(PrismVarlenSeqDesc) */
    uint32_t seq_id;                   /* logical sequence / slot id [0..PRISM_MAX_PAGED_SEQS) */
    uint32_t token_offset;             /* start index in PrismVarlenBatchDesc::token_ids */
    uint32_t token_count;              /* tokens for this sequence (> 0) */
    uint32_t start_pos;                /* KV cache start position (prior cached tokens) */
    uint32_t block_table_offset;       /* start index in PrismVarlenBatchDesc::block_tables */
    uint32_t num_blocks;               /* physical block count for this sequence */
    uint32_t reserved;                 /* must be 0 */
} PrismVarlenSeqDesc;

typedef struct PrismVarlenBatchDesc {
    uint32_t struct_size;                        /* sizeof(PrismVarlenBatchDesc) */
    uint32_t num_seqs;                           /* 1..=PRISM_MAX_PAGED_SEQS */
    uint32_t total_tokens;                       /* 1..=PRISM_MAX_VARLEN_TOKENS */
    uint32_t total_blocks;                       /* length of block_tables */
    uint32_t num_outputs;                        /* count of non-zero entries in output_mask */
    uint32_t reserved;                           /* must be 0 */
    const PrismVarlenSeqDesc* seqs;              /* [num_seqs] */
    const uint32_t* block_tables;                /* [total_blocks] */
    const uint32_t* token_ids;                   /* [total_tokens] */
    const uint32_t* positions;                   /* [total_tokens] */
    const uint8_t* output_mask;                  /* [total_tokens], 1 = emit output */
    const float* ple_tok_batch_opt;              /* nullable [total_tokens, num_layers * ple_dim] */
    const PrismMetalSampleParams* sample_params_opt; /* nullable [num_outputs] */
} PrismVarlenBatchDesc;

#ifdef __APPLE__
uint64_t prism_metal_graph_create(
    const PrismMetalModelConfig* cfg,
    const float* embed_tokens,
    const float* final_norm,
    const uint8_t* lm_head_w,    /* nullable if tied to embed_tokens */
    const float* lm_head_s,      /* nullable */
    uint32_t lm_head_quant_mode, /* 0 = W8, 1 = W4_HADAMARD_128 */
    const PrismMetalLayerDesc* layers
);

void prism_metal_graph_destroy(uint64_t model_handle);

int prism_metal_graph_attach_ple(
    uint64_t model_handle,
    const uint8_t* model_proj_w,
    const float* model_proj_s,
    uint32_t model_proj_w4,
    const float* proj_norm
);

int prism_metal_graph_set_ple_tok(
    uint64_t model_handle,
    const float* ple_tok_scaled
);

int prism_metal_graph_attach_qwen4(
    uint64_t model_handle,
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
);

int prism_metal_graph_set_qwen4_ple_embed(
    uint64_t model_handle,
    const float* ple_embed
);

int prism_metal_graph_set_qwen4_ple_layer_embed(
    uint64_t model_handle,
    int32_t ple_layer_idx,
    const float* ple_embed
);

int prism_metal_graph_add_qwen4_ple_layer(
    uint64_t model_handle,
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
);

int prism_metal_graph_forward_embed_mrope(
    uint64_t model_handle,
    const float* embed,
    uint32_t pos,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1,
    float* out_logits,
    uint32_t* out_argmax
);

/* Registers or clears host external-tiered MoE fetch/release callbacks for Metal GPU execution. */
int prism_metal_graph_set_external_moe_provider(
    uint64_t model_handle,
    PrismExternalMoeFetchFn fetch_fn,
    PrismExternalMoeReleaseFn release_fn,
    void* user_ctx
);

/* ABI 210 backward-compatible V2 external MoE provider with optional async prefetch hook. */
int prism_metal_graph_set_external_moe_provider_v2(
    uint64_t model_handle,
    const PrismExternalMoeProviderV2Desc* desc
);
int prism_cuda_graph_set_external_moe_provider_v2(
    uint64_t model_handle,
    const PrismExternalMoeProviderV2Desc* desc
);

/* Caps the active hot LRU slot count (clamped to [top_k, allocated_slots]) and resets cache state. */
int prism_metal_graph_set_external_moe_pool_limit(
    uint64_t model_handle,
    uint32_t max_slots
);

/* Resets KV cache and GDN recurrent state; when secure_zero != 0 zeroes GPU KV buffers. */
void prism_metal_graph_reset_kv(uint64_t model_handle, int secure_zero);

/* Single-CommandBuffer full 1-token forward across ALL layers on Metal GPU.
 * If out_logits == NULL, skips copying logits (fast prefill).
 * If out_argmax != NULL and out_logits == NULL (greedy decode), runs GPU argmax. */
int prism_metal_graph_forward_token(
    uint64_t model_handle,
    uint32_t token_id,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
);

/* Single-CommandBuffer 1-token forward + GPU-side fused sampling (zero full-vocab D2H logits copy). */
int prism_metal_graph_forward_token_sampled(
    uint64_t model_handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params,
    uint32_t* out_token,
    uint8_t* out_nan_flag
);

/* Single-CommandBuffer batched prefill for chunk of tokens (all layers on GPU, zero CPU round-trips). */
int prism_metal_graph_prefill_tokens(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax
);

/* Single-CommandBuffer prefill returning the final_norm hidden state of the last token
 * (skips LM head vocab projection; ideal for Qwen3-Embedding Last-Token Pooling). */
int prism_metal_graph_prefill_last_hidden(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_hidden
);

/* Single-CommandBuffer batched Reranker: prefills shared Query prefix ONCE, then processes
 * all concatenated document suffixes in one batched SGMM pass with block-diagonal causal attention,
 * writing each document's final_norm last-token hidden state into out_last_hiddens [num_docs * hidden_size]. */
int prism_metal_graph_prefill_rerank_batch(
    uint64_t model_handle,
    const uint32_t* prefix_ids,
    uint32_t prefix_len,
    uint32_t prefix_cached_len,
    const uint32_t* doc_token_ids,
    const uint32_t* doc_offsets,
    uint32_t num_docs,
    float* out_last_hiddens
);

/* Injects a continuous multimodal embedding [hidden_size] directly at pos, bypassing discrete token lookup. */
int prism_metal_graph_forward_embed(
    uint64_t model_handle,
    const float* embed,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
);

/* Single-CommandBuffer speculative verification of 1..=8 candidate tokens starting at start_pos. */
int prism_metal_graph_verify_tokens(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    uint32_t* out_argmaxes
);

/* Captures/rolls back recurrent GDN & Qwen4 PLE state for speculative MTP verification. */
int prism_metal_graph_shadow_capture(uint64_t model_handle);
int prism_metal_graph_shadow_rollback(uint64_t model_handle);

/* Batched SGMM prefill for Gemma-4 E2B/E4B models with Per-Layer Embeddings (PLE).
 * ple_tok_batch has shape [num_tokens, num_layers * ple_dim]. */
int prism_metal_graph_prefill_tokens_ple(
    uint64_t model_handle,
    const uint32_t* token_ids,
    const float* ple_tok_batch,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax
);

/* Selects active KV cache slot [0..kv_slot_count) in O(1) without copying or clearing other slots. */
int32_t prism_metal_graph_select_kv_slot(PrismMetalGraphHandle handle, uint32_t slot_idx);

/* Resets only the specified KV cache slot [0..kv_slot_count); zeroes GPU buffers when secure_zero != 0. */
int32_t prism_metal_graph_reset_kv_slot(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t secure_zero
);

/* Single-CommandBuffer speculative tree verification for 1..=PRISM_MAX_TREE_VERIFY_TOKENS nodes.
 * Writes each node b in 0..num_tokens at KV slot base_pos + b with RoPE position positions[b],
 * attending to committed prefix t < base_pos and draft nodes j where ((tree_masks[b] >> j) & 1ULL) != 0. */
int32_t prism_metal_graph_verify_tree_tokens(
    PrismMetalGraphHandle handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint64_t* tree_masks,
    uint32_t num_tokens,
    uint32_t base_pos,
    uint32_t* out_argmaxes,
    float* out_logits
);

/* Wave 4 (ABI 210): 1-step double-buffered async sampled decode. */
int32_t prism_metal_graph_submit_token_sampled(
    PrismMetalGraphHandle handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params
);

int32_t prism_metal_graph_await_token_sampled(
    PrismMetalGraphHandle handle,
    uint32_t* out_token,
    uint8_t* out_nan_flag
);

int32_t prism_metal_graph_cancel_pending_async(PrismMetalGraphHandle handle);

/* Wave 4 (ABI 210): Block-level KV cache paging across owning full-attention layers. */
int32_t prism_metal_graph_kv_block_bytes(
    PrismMetalGraphHandle handle,
    uint32_t block_tokens,
    uint64_t* out_bytes
);

int32_t prism_metal_graph_kv_export_blocks(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    uint8_t* out_buf,
    size_t out_buf_bytes
);

int32_t prism_metal_graph_kv_import_blocks(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t block_tokens,
    const uint32_t* block_indices,
    uint32_t num_blocks,
    const uint8_t* in_buf,
    size_t in_buf_bytes
);

/* Wave 4 (ABI 210): GDN & recurrent state snapshot / restore. */
int32_t prism_metal_graph_gdn_state_bytes(
    PrismMetalGraphHandle handle,
    uint64_t* out_bytes
);

int32_t prism_metal_graph_gdn_snapshot(
    PrismMetalGraphHandle handle,
    uint8_t* out_buf,
    size_t out_buf_bytes
);

int32_t prism_metal_graph_gdn_restore(
    PrismMetalGraphHandle handle,
    const uint8_t* in_buf,
    size_t in_buf_bytes
);

/* Attaches a GPU QSA sparse-attention indexer onto Full-Attention layer `desc->layer_idx`. */
int32_t prism_metal_graph_attach_qsa_layer(
    PrismMetalGraphHandle handle,
    const PrismQsaLayerDesc* desc
);

/* Wave Opt-2 (ABI 210 optional extension): Multi-slot batched decode (B = 1..=PRISM_MAX_KV_SLOTS)
 * in a single GPU pass, reading weights once across all active sequences.
 * Returns 0 on success, -2 if model/features are unsupported for batched decode (caller falls back to B=1). */
int32_t prism_metal_graph_forward_batch_tokens(
    PrismMetalGraphHandle handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint32_t* kv_slots,
    uint32_t num_tokens,
    const float* ple_tok_batch_opt,
    const PrismMetalSampleParams* sample_params_opt,
    float* out_logits_opt,
    uint32_t* out_tokens
);

/* Phase 1 (ABI 210 optional extension): Attaches a GPU-resident side lookup table
 * (`[num_rows, num_layers * ple_dim]` in raw GGML / F16 / BF16 / F32 bytes) with `embed_scale`,
 * eliminating per-token CPU dequantization & PCIe H2D copies across B=1, async, prefill, and B>1 batch decode.
 * Returns 0 on success, -2 if unsupported or VRAM headroom is insufficient (caller keeps host fallback). */
int32_t prism_metal_graph_attach_ple_table(
    PrismMetalGraphHandle handle,
    const uint8_t* table_bytes,
    size_t table_byte_len,
    uint32_t num_rows,
    uint32_t ggml_type,
    float embed_scale
);

/* Wave 2C (ABI 210 optional extension): Attaches a GPU-resident raw GGML embedding table
 * (`[vocab_size, hidden_size]` in F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K), or reuses the
 * already-uploaded VRAM `lm_head_w` GGML buffer when `reuse_lm_head != 0` (zero extra VRAM).
 * Returns 0 on success, -2 if unsupported, -1 on invalid arguments or allocation failure. */
int32_t prism_metal_graph_attach_embed_ggml(
    PrismMetalGraphHandle handle,
    const uint8_t* raw_table,
    size_t raw_bytes,
    uint32_t ggml_type,
    uint32_t reuse_lm_head
);

/* Phase 2 (ABI 210 optional extension): Paged KV, Varlen Batch, and Weight Repack configuration.
 * Returns 0 on success, -2 if unsupported on this device/model (caller keeps fallback), -1 on error. */
int32_t prism_metal_graph_configure_phase2(
    PrismMetalGraphHandle handle,
    const PrismPhase2Config* cfg,
    PrismPhase2Status* out_status_opt
);

int32_t prism_metal_graph_enable_paged_kv(
    PrismMetalGraphHandle handle,
    uint32_t block_size,
    uint32_t num_physical_blocks
);

int32_t prism_metal_graph_forward_varlen_batch(
    PrismMetalGraphHandle handle,
    const PrismVarlenBatchDesc* desc,
    float* out_logits_opt,
    uint32_t* out_tokens
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* PRISM_HAL_METAL_GRAPH_H */
