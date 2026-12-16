use serde::Deserialize;

use super::super::RawRopeParams;
use super::super::audio::RawAudioConfig;
use super::super::vision::RawVisionConfig;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum EosTokenField {
    Single(u32),
    Multiple(Vec<u32>),
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged)]
pub(super) enum BoolOrInt {
    Bool(bool),
    Int(i64),
}

impl BoolOrInt {
    pub(super) fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Int(n) => n != 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged)]
pub(super) enum NoRopeEntry {
    Bool(bool),
    Int(i64),
}

impl NoRopeEntry {
    pub(super) fn is_nope(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Int(n) => n == 0,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawHfConfig {
    #[serde(default)]
    pub(super) model_type: Option<String>,
    #[serde(default)]
    pub(super) architectures: Option<Vec<String>>,
    #[serde(default)]
    pub(super) vocab_size: Option<usize>,
    #[serde(default)]
    pub(super) hidden_size: Option<usize>,
    #[serde(default)]
    pub(super) intermediate_size: Option<usize>,
    #[serde(default)]
    pub(super) num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub(super) num_attention_heads: Option<usize>,
    #[serde(default)]
    pub(super) num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub(super) num_global_key_value_heads: Option<usize>,
    #[serde(default)]
    pub(super) head_dim: Option<usize>,
    #[serde(default)]
    pub(super) global_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub(super) rms_norm_eps: Option<f32>,
    #[serde(default)]
    pub(super) layer_norm_eps: Option<f32>,
    #[serde(default)]
    pub(super) norm_eps: Option<f32>,
    #[serde(default)]
    pub(super) rope_theta: Option<f32>,
    #[serde(default)]
    pub(super) rope_local_base_freq: Option<f32>,
    #[serde(default)]
    pub(super) partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub(super) rope_parameters: Option<RawRopeParams>,
    #[serde(default)]
    pub(super) rope_scaling: Option<RawRopeParams>,
    #[serde(default)]
    pub(super) tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub(super) bos_token_id: Option<u32>,
    #[serde(default)]
    pub(super) eos_token_id: Option<EosTokenField>,
    #[serde(default)]
    pub(super) num_labels: Option<usize>,
    #[serde(default)]
    pub(super) type_vocab_size: Option<usize>,
    #[serde(default, alias = "n_routed_experts", alias = "num_local_experts")]
    pub(super) num_experts: Option<usize>,
    #[serde(default, alias = "top_k_experts", alias = "experts_per_token")]
    pub(super) num_experts_per_tok: Option<usize>,
    #[serde(default, alias = "expert_intermediate_size")]
    pub(super) moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub(super) shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub(super) n_shared_experts: Option<usize>,
    #[serde(default)]
    pub(super) norm_topk_prob: Option<bool>,
    #[serde(default, alias = "router_scoring_func", alias = "expert_gating_func")]
    pub(super) scoring_func: Option<String>,
    #[serde(default)]
    pub(super) topk_method: Option<String>,
    #[serde(default)]
    pub(super) routed_scaling_factor: Option<f32>,
    #[serde(default)]
    pub(super) swiglu_limit: Option<f32>,
    #[serde(default)]
    pub(super) mlp_only_layers: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) moe_layers: Option<Vec<usize>>,
    #[serde(default, alias = "interleave_moe_layer_step")]
    pub(super) decoder_sparse_step: Option<usize>,
    #[serde(default)]
    pub(super) first_k_dense_replace: Option<usize>,
    #[serde(default)]
    pub(super) kv_lora_rank: Option<usize>,
    #[serde(default)]
    pub(super) q_lora_rank: Option<usize>,
    #[serde(default)]
    pub(super) qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) v_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) o_lora_rank: Option<usize>,
    #[serde(default)]
    pub(super) index_n_heads: Option<usize>,
    #[serde(default)]
    pub(super) index_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) index_topk: Option<usize>,
    #[serde(default)]
    pub(super) compress_ratios: Option<serde_json::Value>,
    #[serde(default, alias = "hc_streams")]
    pub(super) mhc_streams: Option<usize>,
    #[serde(default)]
    pub(super) mhc_sinkhorn_iters: Option<usize>,
    #[serde(default)]
    pub(super) engram_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) engram_ngram_size: Option<usize>,
    #[serde(default)]
    pub(super) engram_table_dim: Option<usize>,
    #[serde(default)]
    pub(super) dspark_block_size: Option<usize>,
    #[serde(default)]
    pub(super) rope_interleaved: Option<bool>,
    #[serde(default)]
    pub(super) layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub(super) layers_block_type: Option<Vec<String>>,
    #[serde(default)]
    pub(super) hybrid_override_pattern: Option<String>,
    #[serde(default)]
    pub(super) ssm_state_size: Option<usize>,
    #[serde(default)]
    pub(super) ssm_num_heads: Option<usize>,
    #[serde(default)]
    pub(super) ssm_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) ssm_ngroups: Option<usize>,
    #[serde(default)]
    pub(super) ssm_conv_kernel: Option<usize>,
    #[serde(default)]
    pub(super) ssm_expand: Option<usize>,
    #[serde(default)]
    pub(super) num_heads: Option<usize>,
    #[serde(default)]
    pub(super) headdim: Option<usize>,
    #[serde(default, alias = "d_state")]
    pub(super) state_size: Option<usize>,
    #[serde(default, alias = "ngroups")]
    pub(super) n_groups: Option<usize>,
    #[serde(default, alias = "d_conv")]
    pub(super) conv_kernel: Option<usize>,
    #[serde(default)]
    pub(super) expand: Option<usize>,
    #[serde(default, alias = "mamba_n_heads")]
    pub(super) mamba_num_heads: Option<usize>,
    #[serde(default, alias = "mamba_d_head")]
    pub(super) mamba_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) mamba_n_groups: Option<usize>,
    #[serde(default)]
    pub(super) mamba_d_state: Option<usize>,
    #[serde(default)]
    pub(super) mamba_d_conv: Option<usize>,
    #[serde(default)]
    pub(super) mamba_expand: Option<usize>,
    #[serde(default)]
    pub(super) no_rope_layers: Option<Vec<NoRopeEntry>>,
    #[serde(default)]
    pub(super) no_rope_layer_interval: Option<usize>,
    #[serde(default)]
    pub(super) attn_temperature_tuning: Option<BoolOrInt>,
    #[serde(default)]
    pub(super) attn_scale_floor: Option<f32>,
    #[serde(default)]
    pub(super) floor_scale: Option<f32>,
    #[serde(default)]
    pub(super) attn_scale: Option<f32>,
    #[serde(default, alias = "attention_sinks")]
    pub(super) has_attention_sinks: Option<bool>,
    #[serde(default)]
    pub(super) num_attention_sinks: Option<usize>,
    #[serde(default)]
    pub(super) attention_sink_size: Option<usize>,
    #[serde(default)]
    pub(super) local_attention: Option<usize>,
    #[serde(default)]
    pub(super) global_attn_every_n_layers: Option<usize>,
    #[serde(default)]
    pub(super) local_rope_theta: Option<f32>,
    #[serde(default)]
    pub(super) global_rope_theta: Option<f32>,
    #[serde(default)]
    pub(super) sliding_window: Option<usize>,
    #[serde(default)]
    pub(super) attn_output_gate: Option<bool>,
    #[serde(default)]
    pub(super) output_gate_type: Option<String>,
    #[serde(default)]
    pub(super) attention_k_eq_v: Option<bool>,
    #[serde(default)]
    pub(super) attn_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub(super) final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub(super) hidden_act: Option<String>,
    #[serde(default)]
    pub(super) hidden_activation: Option<String>,
    #[serde(default)]
    pub(super) linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub(super) linear_key_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) linear_num_key_heads: Option<usize>,
    #[serde(default)]
    pub(super) linear_num_value_heads: Option<usize>,
    #[serde(default)]
    pub(super) linear_value_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) hidden_size_per_layer_input: Option<usize>,
    #[serde(default)]
    pub(super) vocab_size_per_layer_input: Option<usize>,
    #[serde(default)]
    pub(super) num_kv_shared_layers: Option<usize>,
    #[serde(default)]
    pub(super) use_double_wide_mlp: Option<bool>,
    #[serde(default)]
    pub(super) enable_moe_block: Option<bool>,
    #[serde(default)]
    pub(super) hc_count: Option<usize>,
    #[serde(default)]
    pub(super) hc_lowrank: Option<usize>,
    #[serde(default)]
    pub(super) ple_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) ple_embed_dim: Option<usize>,
    #[serde(default)]
    pub(super) ple_conv_kernel_size: Option<usize>,
    #[serde(default)]
    pub(super) ngram_size: Option<usize>,
    #[serde(default)]
    pub(super) heads_per_ngram: Option<usize>,
    #[serde(default)]
    pub(super) ngram_vocab_size_base: Option<usize>,
    #[serde(default)]
    pub(super) make_ngram_vocab_size_divisible_by: Option<usize>,
    #[serde(default)]
    pub(super) split_ngram_parts: Option<usize>,
    #[serde(default)]
    pub(super) indexer_budget: Option<usize>,
    #[serde(default)]
    pub(super) indexer_compress_ratio: Option<usize>,
    #[serde(default)]
    pub(super) indexer_n_heads: Option<usize>,
    #[serde(default)]
    pub(super) indexer_kv_heads: Option<usize>,
    #[serde(default)]
    pub(super) indexer_head_dim: Option<usize>,
    #[serde(default)]
    pub(super) vision_config: Option<RawVisionConfig>,
    #[serde(default)]
    pub(super) audio_config: Option<RawAudioConfig>,
    #[serde(default)]
    pub(super) image_token_id: Option<u32>,
    #[serde(default)]
    pub(super) boi_token_id: Option<u32>,
    #[serde(default)]
    pub(super) eoi_token_id: Option<u32>,
    #[serde(default)]
    pub(super) audio_token_id: Option<u32>,
    #[serde(default)]
    pub(super) boa_token_id: Option<u32>,
    #[serde(default)]
    pub(super) eoa_token_id: Option<u32>,
    #[serde(default)]
    pub(super) vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub(super) vision_end_token_id: Option<u32>,
    #[serde(default)]
    pub(super) audio_start_token_id: Option<u32>,
    #[serde(default)]
    pub(super) audio_end_token_id: Option<u32>,
    #[serde(default)]
    pub(super) text_config: Option<Box<RawHfConfig>>,
}

pub(super) struct ResolvedRopeConfig {
    pub(super) rope_theta: f32,
    pub(super) partial_rotary_factor: f32,
    pub(super) rope_local_base_freq: Option<f32>,
    pub(super) rope_type: Option<String>,
    pub(super) rope_scaling_factor: Option<f32>,
    pub(super) rope_orig_max_pos: Option<usize>,
    pub(super) rope_beta_fast: Option<f32>,
    pub(super) rope_beta_slow: Option<f32>,
    pub(super) rope_mscale: Option<f32>,
    pub(super) rope_mscale_all_dim: Option<f32>,
    pub(super) rope_attention_factor: Option<f32>,
    pub(super) rope_low_freq_factor: Option<f32>,
    pub(super) rope_high_freq_factor: Option<f32>,
}

pub(super) fn resolve_rope_config(raw: &RawHfConfig, default_theta: f32) -> ResolvedRopeConfig {
    let rp = raw.rope_parameters.as_ref();
    let rp_full = rp.and_then(|p| p.full_attention.as_deref());
    let rp_sliding = rp.and_then(|p| p.sliding_attention.as_deref());
    let rs = raw.rope_scaling.as_ref();

    let rope_theta = rp_full
        .and_then(|p| p.rope_theta)
        .or_else(|| rp.and_then(|p| p.rope_theta))
        .or_else(|| rs.and_then(|s| s.rope_theta))
        .or(raw.rope_theta)
        .unwrap_or(default_theta);

    let partial_rotary_factor = rp_full
        .and_then(|p| p.partial_rotary_factor)
        .or_else(|| rp.and_then(|p| p.partial_rotary_factor))
        .or_else(|| rs.and_then(|s| s.partial_rotary_factor))
        .or(raw.partial_rotary_factor)
        .unwrap_or(1.0);

    let rope_type = rp_full
        .and_then(RawRopeParams::resolved_rope_type)
        .or_else(|| rp.and_then(RawRopeParams::resolved_rope_type))
        .or_else(|| rs.and_then(RawRopeParams::resolved_rope_type));

    let rope_scaling_factor = rp_full
        .and_then(|p| p.factor)
        .or_else(|| rp.and_then(|p| p.factor))
        .or_else(|| rs.and_then(|s| s.factor));

    let pick_usize = |f: fn(&RawRopeParams) -> Option<usize>| {
        rp_full
            .and_then(f)
            .or_else(|| rp.and_then(f))
            .or_else(|| rs.and_then(f))
    };
    let pick_f32 = |f: fn(&RawRopeParams) -> Option<f32>| {
        rp_full
            .and_then(f)
            .or_else(|| rp.and_then(f))
            .or_else(|| rs.and_then(f))
    };

    let rope_local_base_freq = raw
        .rope_local_base_freq
        .or_else(|| rp_sliding.and_then(|s| s.rope_theta));

    ResolvedRopeConfig {
        rope_theta,
        partial_rotary_factor,
        rope_local_base_freq,
        rope_type,
        rope_scaling_factor,
        rope_orig_max_pos: pick_usize(|p| p.original_max_position_embeddings),
        rope_beta_fast: pick_f32(|p| p.beta_fast),
        rope_beta_slow: pick_f32(|p| p.beta_slow),
        rope_mscale: pick_f32(|p| p.mscale),
        rope_mscale_all_dim: pick_f32(|p| p.mscale_all_dim),
        rope_attention_factor: pick_f32(|p| p.attention_factor),
        rope_low_freq_factor: pick_f32(|p| p.low_freq_factor),
        rope_high_freq_factor: pick_f32(|p| p.high_freq_factor),
    }
}

pub(super) fn merge_text_config(mut top: RawHfConfig) -> (RawHfConfig, bool) {
    let Some(text) = top.text_config.take() else {
        return (top, false);
    };
    let text = *text;
    let merged = RawHfConfig {
        model_type: text.model_type.filter(|s| !s.is_empty()).or(top.model_type),
        architectures: top
            .architectures
            .filter(|v| !v.is_empty())
            .or(text.architectures),
        vocab_size: text.vocab_size.or(top.vocab_size),
        hidden_size: text.hidden_size.or(top.hidden_size),
        intermediate_size: text.intermediate_size.or(top.intermediate_size),
        num_hidden_layers: text.num_hidden_layers.or(top.num_hidden_layers),
        num_attention_heads: text.num_attention_heads.or(top.num_attention_heads),
        num_key_value_heads: text.num_key_value_heads.or(top.num_key_value_heads),
        num_global_key_value_heads: text
            .num_global_key_value_heads
            .or(top.num_global_key_value_heads),
        head_dim: text.head_dim.or(top.head_dim),
        global_head_dim: text.global_head_dim.or(top.global_head_dim),
        max_position_embeddings: text.max_position_embeddings.or(top.max_position_embeddings),
        rms_norm_eps: text.rms_norm_eps.or(top.rms_norm_eps),
        layer_norm_eps: text.layer_norm_eps.or(top.layer_norm_eps),
        norm_eps: text.norm_eps.or(top.norm_eps),
        rope_theta: text.rope_theta.or(top.rope_theta),
        rope_local_base_freq: text.rope_local_base_freq.or(top.rope_local_base_freq),
        partial_rotary_factor: text.partial_rotary_factor.or(top.partial_rotary_factor),
        rope_parameters: text.rope_parameters.or(top.rope_parameters),
        rope_scaling: text.rope_scaling.or(top.rope_scaling),
        tie_word_embeddings: text.tie_word_embeddings.or(top.tie_word_embeddings),
        bos_token_id: text.bos_token_id.or(top.bos_token_id),
        eos_token_id: text.eos_token_id.or(top.eos_token_id),
        num_labels: text.num_labels.or(top.num_labels),
        type_vocab_size: text.type_vocab_size.or(top.type_vocab_size),
        num_experts: text.num_experts.or(top.num_experts),
        num_experts_per_tok: text.num_experts_per_tok.or(top.num_experts_per_tok),
        moe_intermediate_size: text.moe_intermediate_size.or(top.moe_intermediate_size),
        shared_expert_intermediate_size: text
            .shared_expert_intermediate_size
            .or(top.shared_expert_intermediate_size),
        n_shared_experts: text.n_shared_experts.or(top.n_shared_experts),
        norm_topk_prob: text.norm_topk_prob.or(top.norm_topk_prob),
        scoring_func: text.scoring_func.or(top.scoring_func),
        topk_method: text.topk_method.or(top.topk_method),
        routed_scaling_factor: text.routed_scaling_factor.or(top.routed_scaling_factor),
        swiglu_limit: text.swiglu_limit.or(top.swiglu_limit),
        mlp_only_layers: text
            .mlp_only_layers
            .filter(|v| !v.is_empty())
            .or(top.mlp_only_layers),
        moe_layers: text
            .moe_layers
            .filter(|v| !v.is_empty())
            .or(top.moe_layers),
        decoder_sparse_step: text.decoder_sparse_step.or(top.decoder_sparse_step),
        first_k_dense_replace: text.first_k_dense_replace.or(top.first_k_dense_replace),
        kv_lora_rank: text.kv_lora_rank.or(top.kv_lora_rank),
        q_lora_rank: text.q_lora_rank.or(top.q_lora_rank),
        qk_nope_head_dim: text.qk_nope_head_dim.or(top.qk_nope_head_dim),
        qk_rope_head_dim: text.qk_rope_head_dim.or(top.qk_rope_head_dim),
        v_head_dim: text.v_head_dim.or(top.v_head_dim),
        o_lora_rank: text.o_lora_rank.or(top.o_lora_rank),
        index_n_heads: text.index_n_heads.or(top.index_n_heads),
        index_head_dim: text.index_head_dim.or(top.index_head_dim),
        index_topk: text.index_topk.or(top.index_topk),
        compress_ratios: text
            .compress_ratios
            .filter(|v| !v.is_null())
            .or(top.compress_ratios),
        mhc_streams: text.mhc_streams.or(top.mhc_streams),
        mhc_sinkhorn_iters: text.mhc_sinkhorn_iters.or(top.mhc_sinkhorn_iters),
        engram_layer_ids: text
            .engram_layer_ids
            .filter(|v| !v.is_empty())
            .or(top.engram_layer_ids),
        engram_ngram_size: text.engram_ngram_size.or(top.engram_ngram_size),
        engram_table_dim: text.engram_table_dim.or(top.engram_table_dim),
        dspark_block_size: text.dspark_block_size.or(top.dspark_block_size),
        rope_interleaved: text.rope_interleaved.or(top.rope_interleaved),
        layer_types: text
            .layer_types
            .filter(|v| !v.is_empty())
            .or(top.layer_types),
        layers_block_type: text
            .layers_block_type
            .filter(|v| !v.is_empty())
            .or(top.layers_block_type),
        hybrid_override_pattern: text
            .hybrid_override_pattern
            .or(top.hybrid_override_pattern),
        ssm_state_size: text.ssm_state_size.or(top.ssm_state_size),
        ssm_num_heads: text.ssm_num_heads.or(top.ssm_num_heads),
        ssm_head_dim: text.ssm_head_dim.or(top.ssm_head_dim),
        ssm_ngroups: text.ssm_ngroups.or(top.ssm_ngroups),
        ssm_conv_kernel: text.ssm_conv_kernel.or(top.ssm_conv_kernel),
        ssm_expand: text.ssm_expand.or(top.ssm_expand),
        num_heads: text.num_heads.or(top.num_heads),
        headdim: text.headdim.or(top.headdim),
        state_size: text.state_size.or(top.state_size),
        n_groups: text.n_groups.or(top.n_groups),
        conv_kernel: text.conv_kernel.or(top.conv_kernel),
        expand: text.expand.or(top.expand),
        mamba_num_heads: text.mamba_num_heads.or(top.mamba_num_heads),
        mamba_head_dim: text.mamba_head_dim.or(top.mamba_head_dim),
        mamba_n_groups: text.mamba_n_groups.or(top.mamba_n_groups),
        mamba_d_state: text.mamba_d_state.or(top.mamba_d_state),
        mamba_d_conv: text.mamba_d_conv.or(top.mamba_d_conv),
        mamba_expand: text.mamba_expand.or(top.mamba_expand),
        no_rope_layers: text
            .no_rope_layers
            .filter(|v| !v.is_empty())
            .or(top.no_rope_layers),
        no_rope_layer_interval: text.no_rope_layer_interval.or(top.no_rope_layer_interval),
        attn_temperature_tuning: text.attn_temperature_tuning.or(top.attn_temperature_tuning),
        attn_scale_floor: text.attn_scale_floor.or(top.attn_scale_floor),
        floor_scale: text.floor_scale.or(top.floor_scale),
        attn_scale: text.attn_scale.or(top.attn_scale),
        has_attention_sinks: text.has_attention_sinks.or(top.has_attention_sinks),
        num_attention_sinks: text.num_attention_sinks.or(top.num_attention_sinks),
        attention_sink_size: text.attention_sink_size.or(top.attention_sink_size),
        local_attention: text.local_attention.or(top.local_attention),
        global_attn_every_n_layers: text
            .global_attn_every_n_layers
            .or(top.global_attn_every_n_layers),
        local_rope_theta: text.local_rope_theta.or(top.local_rope_theta),
        global_rope_theta: text.global_rope_theta.or(top.global_rope_theta),
        sliding_window: text.sliding_window.or(top.sliding_window),
        attn_output_gate: text.attn_output_gate.or(top.attn_output_gate),
        output_gate_type: text.output_gate_type.or(top.output_gate_type),
        attention_k_eq_v: text.attention_k_eq_v.or(top.attention_k_eq_v),
        attn_logit_softcapping: text.attn_logit_softcapping.or(top.attn_logit_softcapping),
        final_logit_softcapping: text.final_logit_softcapping.or(top.final_logit_softcapping),
        hidden_act: text.hidden_act.or(top.hidden_act),
        hidden_activation: text.hidden_activation.or(top.hidden_activation),
        linear_conv_kernel_dim: text.linear_conv_kernel_dim.or(top.linear_conv_kernel_dim),
        linear_key_head_dim: text.linear_key_head_dim.or(top.linear_key_head_dim),
        linear_num_key_heads: text.linear_num_key_heads.or(top.linear_num_key_heads),
        linear_num_value_heads: text.linear_num_value_heads.or(top.linear_num_value_heads),
        linear_value_head_dim: text.linear_value_head_dim.or(top.linear_value_head_dim),
        hidden_size_per_layer_input: text
            .hidden_size_per_layer_input
            .or(top.hidden_size_per_layer_input),
        vocab_size_per_layer_input: text
            .vocab_size_per_layer_input
            .or(top.vocab_size_per_layer_input),
        num_kv_shared_layers: text.num_kv_shared_layers.or(top.num_kv_shared_layers),
        use_double_wide_mlp: text.use_double_wide_mlp.or(top.use_double_wide_mlp),
        enable_moe_block: text.enable_moe_block.or(top.enable_moe_block),
        hc_count: text.hc_count.or(top.hc_count),
        hc_lowrank: text.hc_lowrank.or(top.hc_lowrank),
        ple_layer_ids: text.ple_layer_ids.or(top.ple_layer_ids),
        ple_embed_dim: text.ple_embed_dim.or(top.ple_embed_dim),
        ple_conv_kernel_size: text.ple_conv_kernel_size.or(top.ple_conv_kernel_size),
        ngram_size: text.ngram_size.or(top.ngram_size),
        heads_per_ngram: text.heads_per_ngram.or(top.heads_per_ngram),
        ngram_vocab_size_base: text.ngram_vocab_size_base.or(top.ngram_vocab_size_base),
        make_ngram_vocab_size_divisible_by: text
            .make_ngram_vocab_size_divisible_by
            .or(top.make_ngram_vocab_size_divisible_by),
        split_ngram_parts: text.split_ngram_parts.or(top.split_ngram_parts),
        indexer_budget: text.indexer_budget.or(top.indexer_budget),
        indexer_compress_ratio: text.indexer_compress_ratio.or(top.indexer_compress_ratio),
        indexer_n_heads: text.indexer_n_heads.or(top.indexer_n_heads),
        indexer_kv_heads: text.indexer_kv_heads.or(top.indexer_kv_heads),
        indexer_head_dim: text.indexer_head_dim.or(top.indexer_head_dim),
        vision_config: top.vision_config.or(text.vision_config),
        audio_config: top.audio_config.or(text.audio_config),
        image_token_id: top.image_token_id.or(text.image_token_id),
        boi_token_id: top.boi_token_id.or(text.boi_token_id),
        eoi_token_id: top.eoi_token_id.or(text.eoi_token_id),
        audio_token_id: top.audio_token_id.or(text.audio_token_id),
        boa_token_id: top.boa_token_id.or(text.boa_token_id),
        eoa_token_id: top.eoa_token_id.or(text.eoa_token_id),
        vision_start_token_id: top.vision_start_token_id.or(text.vision_start_token_id),
        vision_end_token_id: top.vision_end_token_id.or(text.vision_end_token_id),
        audio_start_token_id: top.audio_start_token_id.or(text.audio_start_token_id),
        audio_end_token_id: top.audio_end_token_id.or(text.audio_end_token_id),
        text_config: None,
    };
    (merged, true)
}

#[derive(Debug, Default, Deserialize)]
struct RawRopeMropeOnly {
    #[serde(default)]
    mrope_section: Option<[usize; 3]>,
    #[serde(default)]
    full_attention: Option<Box<RawRopeMropeOnly>>,
}

#[derive(Debug, Default, Deserialize)]
struct RawTopMropeExtract {
    #[serde(default)]
    rope_parameters: Option<RawRopeMropeOnly>,
    #[serde(default)]
    rope_scaling: Option<RawRopeMropeOnly>,
    #[serde(default)]
    text_config: Option<Box<RawTopMropeExtract>>,
}

fn extract_mrope_from_rope(r: &RawRopeMropeOnly) -> Option<[usize; 3]> {
    r.full_attention
        .as_deref()
        .and_then(|f| f.mrope_section)
        .or(r.mrope_section)
}

pub(super) fn extract_mrope_section(json: &str) -> Option<[usize; 3]> {
    let parsed: RawTopMropeExtract = serde_json::from_str(json).ok()?;
    let from_cfg = |c: &RawTopMropeExtract| {
        c.rope_parameters
            .as_ref()
            .and_then(extract_mrope_from_rope)
            .or_else(|| c.rope_scaling.as_ref().and_then(extract_mrope_from_rope))
    };
    parsed
        .text_config
        .as_deref()
        .and_then(from_cfg)
        .or_else(|| from_cfg(&parsed))
}
