#ifndef PRISM_HAL_ENCODER_GRAPH_H
#define PRISM_HAL_ENCODER_GRAPH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_ENCODER_ABI_VERSION 210u

#define PRISM_ENCODER_ARCH_BERT 0u
#define PRISM_ENCODER_ARCH_MODERNBERT 1u

#define PRISM_ENCODER_POOL_MEAN_L2 0u
#define PRISM_ENCODER_POOL_CLS 1u
#define PRISM_ENCODER_POOL_RAW_ALL 2u

#define PRISM_ENCODER_MAX_HEAD_DIM 512u
#define PRISM_ENCODER_MAX_TOKENS 131072u
#define PRISM_ENCODER_MAX_SEQS 16384u

typedef struct PrismEncoderLayerDesc {
    uint32_t struct_size;       /* sizeof(PrismEncoderLayerDesc) */
    uint32_t is_global;         /* ModernBERT: 1 = global, 0 = local SWA; BERT: 1 */
    uint32_t sliding_window;    /* ModernBERT: local_attention window size (half_win = sliding_window / 2) */
    uint32_t inter_dim;         /* BERT: intermediate_size; ModernBERT: GeGLU inner dim */
    float rope_theta;           /* ModernBERT: local or global rope_theta; BERT: unused */
    uint32_t _pad0;

    /* Pre-attention norm: BERT NULL (Post-LN); ModernBERT optional on layer 0 */
    const float* attn_norm_w;   /* [H] nullable */
    const float* attn_norm_b;   /* [H] nullable */

    /* Fused QKV projection: [q_dim + 2 * kv_dim, H], optional bias [q_dim + 2 * kv_dim] */
    const float* qkv_w;         /* required */
    const float* qkv_b;         /* nullable */

    /* Attention output projection: [H, q_dim], optional bias [H] */
    const float* o_w;           /* required */
    const float* o_b;           /* nullable */

    /* BERT Post-attention LayerNorm OR ModernBERT Pre-MLP LayerNorm */
    const float* attn_out_ln_w; /* BERT: attn_ln_w [H]; ModernBERT: NULL */
    const float* attn_out_ln_b; /* BERT: attn_ln_b [H] nullable; ModernBERT: NULL */
    const float* mlp_norm_w;    /* ModernBERT: mlp_norm.weight [H]; BERT: NULL */
    const float* mlp_norm_b;    /* ModernBERT: mlp_norm.bias [H] nullable; BERT: NULL */

    /* FFN1: BERT [inter_dim, H]; ModernBERT [2 * inter_dim, H] (gate, up) */
    const float* ffn1_w;        /* required */
    const float* ffn1_b;        /* nullable */

    /* FFN2: [H, inter_dim] */
    const float* ffn2_w;        /* required */
    const float* ffn2_b;        /* nullable */

    /* BERT Post-FFN LayerNorm */
    const float* ffn_out_ln_w;  /* BERT: ffn_ln_w [H]; ModernBERT: NULL */
    const float* ffn_out_ln_b;  /* BERT: ffn_ln_b [H] nullable; ModernBERT: NULL */
} PrismEncoderLayerDesc;

typedef struct PrismEncoderModelDesc {
    uint32_t struct_size;       /* sizeof(PrismEncoderModelDesc) */
    uint32_t abi_version;       /* PRISM_ENCODER_ABI_VERSION (210) */
    uint32_t arch_kind;         /* 0 = BERT/XLM-R, 1 = ModernBERT */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_pos;           /* BERT: max_position_embeddings; ModernBERT: unused */
    uint32_t type_vocab_size;   /* BERT: type_vocab_size (0 if no token_type_embeddings) */
    float eps;                  /* LayerNorm epsilon */

    const float* word_emb;      /* [vocab_size, H] required */
    const float* pos_emb;       /* [max_pos, H] BERT required, ModernBERT NULL */
    const float* type_emb;      /* [type_vocab_size, H] nullable */

    const float* emb_ln_w;      /* [H] required */
    const float* emb_ln_b;      /* [H] nullable */

    const float* final_ln_w;    /* [H] ModernBERT required, BERT NULL */
    const float* final_ln_b;    /* [H] nullable */

    const PrismEncoderLayerDesc* layers; /* [num_layers] required */
    uint32_t pos_offset;                 /* BERT: 0; RoBERTa/XLM-R: pad_token_id + 1 (typically 2) */
} PrismEncoderModelDesc;

typedef struct PrismEncoderGraphVTable {
    uint32_t struct_size;       /* sizeof(PrismEncoderGraphVTable) */
    uint32_t abi_version;       /* PRISM_ENCODER_ABI_VERSION (210) */
    uint64_t (*create)(const PrismEncoderModelDesc* desc);
    void (*destroy)(uint64_t handle);
    int32_t (*forward_batch)(
        uint64_t handle,
        const uint32_t* token_ids,
        const uint32_t* token_type_ids,
        const uint32_t* seq_offsets,
        uint32_t num_seqs,
        uint32_t pool_mode,
        uint32_t target_dims,
        float* out_buf
    );
} PrismEncoderGraphVTable;

#ifdef __APPLE__
const PrismEncoderGraphVTable* prism_metal_encoder_graph_vtable(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* PRISM_HAL_ENCODER_GRAPH_H */
