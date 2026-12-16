mod raw;

use std::path::Path;

use raw::{
    EosTokenField, NoRopeEntry, RawHfConfig, extract_mrope_section, merge_text_config,
    resolve_rope_config,
};
use super::audio::{resolve_audio_config, resolve_audio_tokens};
use super::vision::{RawVisionFields, resolve_multimodal_tokens, resolve_vision_config};
use super::{ModelArchConfig, ModelFamily, MoeRoutingKind, uses_unit_offset_rmsnorm};
use crate::error::InferError;

impl ModelArchConfig {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, InferError> {
        if model_dir.is_file()
            && model_dir
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let store = crate::loader::gguf::GgufStore::open(model_dir)?;
            return Self::from_gguf(&store);
        }
        let cfg_path = model_dir.join("config.json");
        if !cfg_path.is_file() && crate::loader::gguf::is_gguf_checkpoint_path(model_dir) {
            let store = crate::loader::gguf::GgufStore::open_dir_or_file(model_dir)?;
            return Self::from_gguf(&store);
        }
        let raw_text = std::fs::read_to_string(&cfg_path).map_err(|e| {
            InferError::InvalidArtifact(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let mut arch = Self::from_json_str(&raw_text)?;
        if arch.vision.is_some() || arch.audio.is_some() {
            let pp_path = model_dir.join("preprocessor_config.json");
            let pp_fallback = model_dir.join("processor_config.json");
            let chosen_pp = if pp_path.is_file() {
                Some(pp_path)
            } else if pp_fallback.is_file() {
                Some(pp_fallback)
            } else {
                None
            };
            if let Some(active_pp) = chosen_pp {
                let pp_text = std::fs::read_to_string(&active_pp).map_err(|e| {
                    InferError::InvalidArtifact(format!(
                        "failed to read {}: {e}",
                        active_pp.display()
                    ))
                })?;
                if let Some(vision) = arch.vision.as_mut() {
                    vision.apply_preprocessor_json(&pp_text)?;
                }
                if let Some(audio) = arch.audio.as_mut() {
                    audio.apply_preprocessor_json(&pp_text)?;
                }
            }
        }
        Ok(arch)
    }

    pub fn from_json_str(json: &str) -> Result<Self, InferError> {
        let parsed: RawHfConfig = serde_json::from_str(json)?;
        let (raw, has_text_config) = merge_text_config(parsed);
        let model_type = raw.model_type.clone().unwrap_or_default();
        let mt = model_type.to_ascii_lowercase();
        let is_qwen35 = mt.starts_with("qwen3_5");
        let is_qwen4 = mt.starts_with("qwen4");
        let is_gemma4 = mt.starts_with("gemma4");
        let is_qwen = mt.starts_with("qwen");
        let archs = raw.architectures.clone().unwrap_or_default();
        let is_modernbert = mt == "modernbert"
            || mt.starts_with("modernbert_")
            || mt.starts_with("modernbert-")
            || archs
                .iter()
                .any(|a| a.to_ascii_lowercase().contains("modernbert"));
        let is_mamba2_model = mt.starts_with("mamba2")
            || mt.starts_with("mamba_2")
            || mt.starts_with("mamba-2")
            || mt == "falcon_mamba"
            || mt == "falcon-mamba"
            || mt.starts_with("nemotron_h")
            || mt.starts_with("jamba")
            || mt.starts_with("bamba")
            || raw.hybrid_override_pattern.is_some()
            || raw.ssm_state_size.is_some()
            || raw.state_size.is_some();

        let family = classify_open_model_family(&mt, &archs, is_qwen35, is_qwen4)?;

        let vocab_size = raw.vocab_size.unwrap_or(0);
        let hidden_size = raw.hidden_size.unwrap_or(0);
        let num_hidden_layers = raw.num_hidden_layers.unwrap_or(0);
        let num_attention_heads = raw.num_attention_heads.unwrap_or_else(|| {
            if is_mamba2_model {
                raw.num_heads
                    .or(raw.mamba_num_heads)
                    .or(raw.ssm_num_heads)
                    .unwrap_or(1)
            } else {
                0
            }
        });
        if vocab_size == 0 || hidden_size == 0 || num_hidden_layers == 0 || num_attention_heads == 0
        {
            return Err(InferError::InvalidArtifact(
                "config.json missing required dimensions (vocab_size/hidden_size/num_hidden_layers/num_attention_heads)"
                    .to_owned(),
            ));
        }

        let intermediate_size = raw
            .intermediate_size
            .filter(|&v| v > 0)
            .unwrap_or(hidden_size * 4);
        let num_kv_heads = raw.num_key_value_heads.unwrap_or(num_attention_heads);
        let head_dim = raw.head_dim.unwrap_or_else(|| {
            let mla_qk = raw.qk_nope_head_dim.unwrap_or(0) + raw.qk_rope_head_dim.unwrap_or(0);
            if mla_qk > 0 {
                mla_qk
            } else if is_mamba2_model {
                raw.headdim
                    .or(raw.mamba_head_dim)
                    .or(raw.ssm_head_dim)
                    .unwrap_or_else(|| (hidden_size / num_attention_heads.max(1)).max(1))
            } else {
                hidden_size / num_attention_heads
            }
        });
        if num_kv_heads == 0 || head_dim == 0 {
            return Err(InferError::InvalidArtifact(
                "config.json has invalid zero dimension (num_key_value_heads/head_dim)".to_owned(),
            ));
        }
        let default_theta = if family == ModelFamily::Qwen3
            || mt.starts_with("gemma3")
            || mt.starts_with("gemma4")
        {
            1_000_000.0
        } else {
            10_000.0
        };
        let rope = resolve_rope_config(&raw, default_theta);
        let eos_token_ids = match raw.eos_token_id {
            Some(EosTokenField::Single(id)) => vec![id],
            Some(EosTokenField::Multiple(ids)) => ids,
            None => Vec::new(),
        };
        let unit_offset_rmsnorm = uses_unit_offset_rmsnorm(family, is_qwen35, is_qwen4, is_gemma4);
        let hidden_act = raw
            .hidden_activation
            .or(raw.hidden_act)
            .unwrap_or_else(|| "silu".to_owned());
        let weight_prefix = if has_text_config || is_qwen35 || is_qwen4 {
            "model.language_model.".to_owned()
        } else {
            "model.".to_owned()
        };
        let raw_temporal_patch = raw
            .vision_config
            .as_ref()
            .and_then(|v| v.temporal_patch_size());
        let raw_mrope_section = raw
            .vision_config
            .as_ref()
            .and_then(|v| v.mrope_section())
            .or_else(|| extract_mrope_section(json));
        let mut vision = raw
            .vision_config
            .map(RawVisionFields::from)
            .map(|vf| resolve_vision_config(vf, &model_type, is_gemma4, is_qwen))
            .transpose()?;
        if let Some(ref mut v) = vision {
            if let Some(tp) = raw_temporal_patch {
                v.temporal_patch_size = tp;
            }
            if let Some(sec) = raw_mrope_section {
                v.mrope_section = Some(sec);
            }
            v.validate()?;
        }
        let audio = raw
            .audio_config
            .map(|ac| resolve_audio_config(ac, &model_type, is_gemma4))
            .transpose()?;
        let has_audio_input = audio.is_some() || raw.audio_token_id.is_some();
        let (image_token_id, boi_token_id, eoi_token_id, vision_audio_token_id) =
            resolve_multimodal_tokens(
                is_gemma4,
                vision.is_some(),
                raw.image_token_id,
                raw.boi_token_id.or(raw.vision_start_token_id),
                raw.eoi_token_id.or(raw.vision_end_token_id),
                raw.audio_token_id,
            );
        let (boa_token_id, audio_token_id, eoa_token_id) = resolve_audio_tokens(
            is_gemma4,
            has_audio_input,
            raw.boa_token_id.or(raw.audio_start_token_id),
            vision_audio_token_id,
            raw.eoa_token_id.or(raw.audio_end_token_id),
        );

        let moe_routing_kind = resolve_moe_routing_kind(
            raw.scoring_func.as_deref(),
            raw.topk_method.as_deref(),
        );
        let router_score_func_sigmoid =
            matches!(moe_routing_kind, MoeRoutingKind::SigmoidBiasNoauxTc);
        let swiglu_limit = raw.swiglu_limit.filter(|v| v.is_finite() && *v > 0.0);
        let mut mlp_only_layers = raw.mlp_only_layers.unwrap_or_default();
        if mlp_only_layers.is_empty()
            && let Some(moe_layers) = raw.moe_layers.as_ref().filter(|v| !v.is_empty())
        {
            for idx in 0..num_hidden_layers {
                if !moe_layers.contains(&idx) {
                    mlp_only_layers.push(idx);
                }
            }
        }
        if let Some(first_k) = raw.first_k_dense_replace {
            for idx in 0..first_k {
                if !mlp_only_layers.contains(&idx) {
                    mlp_only_layers.push(idx);
                }
            }
        }
        mlp_only_layers.sort_unstable();
        mlp_only_layers.dedup();
        let decoder_sparse_step = raw.decoder_sparse_step.filter(|&v| v > 0);
        let compress_ratios = parse_compress_ratios(raw.compress_ratios.as_ref());
        let no_rope_layers = resolve_no_rope_layers(
            raw.no_rope_layers.as_deref(),
            raw.no_rope_layer_interval,
            num_hidden_layers,
        );
        let attn_temperature_tuning = raw
            .attn_temperature_tuning
            .is_some_and(raw::BoolOrInt::as_bool);
        let attn_scale_floor = raw
            .attn_scale_floor
            .or(raw.floor_scale)
            .unwrap_or(if attn_temperature_tuning { 8192.0 } else { 0.0 });
        let attn_scale = raw
            .attn_scale
            .unwrap_or(if attn_temperature_tuning { 0.1 } else { 0.0 });
        let has_attention_sinks = raw.has_attention_sinks.unwrap_or_else(|| {
            raw.num_attention_sinks.unwrap_or(0) > 0
                || raw.attention_sink_size.unwrap_or(0) > 0
                || mt.starts_with("gpt_oss")
                || mt.starts_with("gpt-oss")
        });
        let ssm_state_size = raw
            .ssm_state_size
            .or(raw.state_size)
            .or(raw.mamba_d_state)
            .unwrap_or(0);
        let ssm_num_heads = raw
            .ssm_num_heads
            .or(raw.mamba_num_heads)
            .or_else(|| is_mamba2_model.then_some(raw.num_heads).flatten())
            .unwrap_or(0);
        let ssm_head_dim = raw
            .ssm_head_dim
            .or(raw.mamba_head_dim)
            .or(raw.headdim)
            .or_else(|| is_mamba2_model.then_some(raw.head_dim).flatten())
            .unwrap_or(0);
        let ssm_ngroups = raw
            .ssm_ngroups
            .or(raw.n_groups)
            .or(raw.mamba_n_groups)
            .unwrap_or(0);
        let ssm_conv_kernel = raw
            .ssm_conv_kernel
            .or(raw.conv_kernel)
            .or(raw.mamba_d_conv)
            .unwrap_or(0);
        let ssm_expand = raw
            .ssm_expand
            .or(raw.expand)
            .or(raw.mamba_expand)
            .unwrap_or(0);
        let local_attention = raw
            .local_attention
            .filter(|&v| v > 0)
            .or_else(|| is_modernbert.then_some(128));
        let global_attn_every_n_layers = raw
            .global_attn_every_n_layers
            .filter(|&v| v > 0)
            .unwrap_or(if is_modernbert { 3 } else { 0 });
        let local_rope_theta = raw
            .local_rope_theta
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| is_modernbert.then_some(10_000.0));
        let global_rope_theta = raw
            .global_rope_theta
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| is_modernbert.then_some(160_000.0));
        let layer_types = raw
            .layer_types
            .or(raw.layers_block_type)
            .unwrap_or_default();

        Ok(Self {
            family,
            model_type,
            architectures: archs,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: num_kv_heads,
            num_global_key_value_heads: raw.num_global_key_value_heads.filter(|&v| v > 0),
            head_dim,
            max_position_embeddings: raw.max_position_embeddings.unwrap_or(4096),
            rms_norm_eps: raw
                .rms_norm_eps
                .or(raw.layer_norm_eps)
                .or(raw.norm_eps)
                .unwrap_or(if is_modernbert { 1e-5 } else { 1e-6 }),
            rope_theta: rope.rope_theta,
            tie_word_embeddings: raw.tie_word_embeddings.unwrap_or(false),
            bos_token_id: raw.bos_token_id,
            eos_token_ids,
            num_labels: raw.num_labels.unwrap_or(1),
            type_vocab_size: raw.type_vocab_size.unwrap_or(2),
            num_experts: raw.num_experts.unwrap_or(0),
            num_experts_per_tok: raw.num_experts_per_tok.unwrap_or(2),
            moe_intermediate_size: raw.moe_intermediate_size.unwrap_or(intermediate_size),
            shared_expert_intermediate_size: raw.shared_expert_intermediate_size.unwrap_or_else(
                || {
                    raw.n_shared_experts
                        .unwrap_or(0)
                        .saturating_mul(raw.moe_intermediate_size.unwrap_or(intermediate_size))
                },
            ),
            norm_topk_prob: raw.norm_topk_prob.unwrap_or(true),
            layer_types,
            is_qwen35,
            is_qwen4,
            is_gemma4,
            unit_offset_rmsnorm,
            attn_output_gate: raw.attn_output_gate.unwrap_or(is_qwen4),
            gdn_output_gate_sigmoid: raw
                .output_gate_type
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid")),
            gdn_v_heads_tiled: false,
            is_gpt_oss: raw.model_type.as_deref().is_some_and(|s| {
                let l = s.to_ascii_lowercase();
                l.contains("gpt-oss") || l.contains("gpt_oss")
            }),
            partial_rotary_factor: rope.partial_rotary_factor,
            rope_interleaved: raw.rope_interleaved.unwrap_or(
                mt.starts_with("deepseek_v2")
                    || mt.starts_with("deepseek_v3")
                    || mt.starts_with("deepseek_v4")
                    || mt == "deepseek2",
            ),
            rope_local_base_freq: rope.rope_local_base_freq,
            rope_type: rope.rope_type,
            rope_scaling_factor: rope.rope_scaling_factor,
            rope_orig_max_pos: rope.rope_orig_max_pos,
            rope_original_max_position_embeddings: rope.rope_orig_max_pos,
            rope_beta_fast: rope.rope_beta_fast,
            rope_beta_slow: rope.rope_beta_slow,
            rope_mscale: rope.rope_mscale,
            rope_mscale_all_dim: rope.rope_mscale_all_dim,
            rope_attention_factor: rope.rope_attention_factor,
            rope_low_freq_factor: rope.rope_low_freq_factor,
            rope_high_freq_factor: rope.rope_high_freq_factor,
            moe_routing_kind,
            router_score_func_sigmoid,
            routed_scaling_factor: raw.routed_scaling_factor.unwrap_or(1.0),
            swiglu_limit,
            mlp_only_layers,
            decoder_sparse_step,
            sliding_window: raw.sliding_window,
            global_head_dim: raw.global_head_dim,
            attention_k_eq_v: raw.attention_k_eq_v.unwrap_or(false),
            attn_logit_softcapping: raw.attn_logit_softcapping,
            final_logit_softcapping: raw.final_logit_softcapping,
            hidden_act,
            linear_conv_kernel_dim: raw.linear_conv_kernel_dim.unwrap_or(0),
            linear_key_head_dim: raw.linear_key_head_dim.unwrap_or(0),
            linear_num_key_heads: raw.linear_num_key_heads.unwrap_or(0),
            linear_num_value_heads: raw.linear_num_value_heads.unwrap_or(0),
            linear_value_head_dim: raw.linear_value_head_dim.unwrap_or(0),
            hidden_size_per_layer_input: raw.hidden_size_per_layer_input.unwrap_or(0),
            vocab_size_per_layer_input: raw.vocab_size_per_layer_input.unwrap_or(0),
            num_kv_shared_layers: raw.num_kv_shared_layers.unwrap_or(0),
            use_double_wide_mlp: raw.use_double_wide_mlp.unwrap_or(false),
            enable_moe_block: raw.enable_moe_block.unwrap_or(false),
            hc_count: raw.hc_count.unwrap_or(0),
            hc_lowrank: raw.hc_lowrank.unwrap_or(0),
            ple_layer_ids: raw.ple_layer_ids.unwrap_or_default(),
            ple_embed_dim: raw.ple_embed_dim.unwrap_or(0),
            ple_conv_kernel_size: raw.ple_conv_kernel_size.unwrap_or(4),
            ngram_size: raw.ngram_size.unwrap_or(3),
            heads_per_ngram: raw.heads_per_ngram.unwrap_or(8),
            ngram_vocab_size_base: raw.ngram_vocab_size_base.unwrap_or(10_000_000),
            make_ngram_vocab_size_divisible_by: raw
                .make_ngram_vocab_size_divisible_by
                .unwrap_or(512),
            split_ngram_parts: raw.split_ngram_parts.unwrap_or(0),
            indexer_budget: raw.indexer_budget.unwrap_or(0),
            indexer_compress_ratio: raw.indexer_compress_ratio.unwrap_or(4),
            indexer_n_heads: raw.indexer_n_heads.unwrap_or(0),
            indexer_kv_heads: raw.indexer_kv_heads.unwrap_or(0),
            indexer_head_dim: raw.indexer_head_dim.unwrap_or(0),
            kv_lora_rank: raw.kv_lora_rank.unwrap_or(0),
            q_lora_rank: raw.q_lora_rank.unwrap_or(0),
            qk_nope_head_dim: raw.qk_nope_head_dim.unwrap_or(0),
            qk_rope_head_dim: raw.qk_rope_head_dim.unwrap_or(0),
            v_head_dim: raw.v_head_dim.unwrap_or(0),
            o_lora_rank: raw.o_lora_rank.unwrap_or(0),
            index_n_heads: raw.index_n_heads.unwrap_or(0),
            index_head_dim: raw.index_head_dim.unwrap_or(0),
            index_topk: raw.index_topk.unwrap_or(0),
            compress_ratios,
            mhc_streams: raw.mhc_streams.unwrap_or(0),
            mhc_sinkhorn_iters: raw.mhc_sinkhorn_iters.unwrap_or(0),
            engram_layer_ids: raw.engram_layer_ids.unwrap_or_default(),
            engram_ngram_size: raw.engram_ngram_size.unwrap_or(0),
            engram_table_dim: raw.engram_table_dim.unwrap_or(0),
            dspark_block_size: raw.dspark_block_size.unwrap_or(0),
            hybrid_override_pattern: raw.hybrid_override_pattern,
            ssm_state_size,
            ssm_num_heads,
            ssm_head_dim,
            ssm_ngroups,
            ssm_conv_kernel,
            ssm_expand,
            no_rope_layers,
            attn_temperature_tuning,
            attn_scale_floor,
            attn_scale,
            has_attention_sinks,
            is_modernbert,
            local_attention,
            global_attn_every_n_layers,
            local_rope_theta,
            global_rope_theta,
            weight_prefix,
            vision,
            audio,
            image_token_id,
            boi_token_id,
            eoi_token_id,
            audio_token_id,
            boa_token_id,
            eoa_token_id,
        })
    }
}

/// Capability-driven open architecture classifier: maps any standard Transformer / MoE / GDN / Encoder
/// `model_type` to its operator family while failing fast on non-Transformer RNN/RWKV/Mamba checkpoints.
fn classify_open_model_family(
    mt: &str,
    archs: &[String],
    is_qwen35: bool,
    is_qwen4: bool,
) -> Result<ModelFamily, InferError> {
    const NON_TRANSFORMER_PREFIXES: &[&str] = &[
        "legacy_rnn",
        "rnn",
        "lstm",
        "xlstm",
        "rwkv",
        "recurrent_gemma",
        "griffin",
        "hawk",
        "retnet",
        "hyena",
        "t5",
        "mt5",
        "bart",
        "mbart",
        "whisper",
    ];
    if mt.is_empty() && archs.is_empty() {
        return Err(InferError::UnsupportedArchitecture(
            "config.json missing both model_type and architectures".to_owned(),
        ));
    }
    if NON_TRANSFORMER_PREFIXES
        .iter()
        .any(|p| mt == *p || mt.starts_with(&format!("{p}_")) || mt.starts_with(&format!("{p}-")))
    {
        return Err(InferError::UnsupportedArchitecture(format!(
            "non-Transformer model_type '{mt}' is not supported by prism-infer"
        )));
    }
    if is_qwen35 || is_qwen4 || mt.starts_with("qwen3") {
        return Ok(ModelFamily::Qwen3);
    }
    if mt.starts_with("qwen2") || mt == "qwen" {
        return Ok(ModelFamily::Qwen2);
    }
    if mt.starts_with("gemma") {
        return Ok(ModelFamily::Gemma);
    }
    if matches!(
        mt,
        "bert" | "roberta" | "xlm-roberta" | "xlm_roberta" | "mpnet" | "modernbert" | "deberta"
            | "electra" | "camembert" | "distilbert" | "jina-bert-v2" | "jina-bert-v3" | "bge"
    ) {
        return Ok(ModelFamily::BertEncoder);
    }
    let has_causal_arch = archs.iter().any(|a| {
        a.contains("CausalLM") || a.contains("ConditionalGeneration") || a.contains("LMHead")
    });
    let has_encoder_only_arch = !has_causal_arch
        && archs.iter().any(|a| {
            a.contains("ForSequenceClassification")
                || a.ends_with("BertModel")
                || a.ends_with("RobertaModel")
                || a.ends_with("EmbeddingModel")
        });
    if has_encoder_only_arch {
        return Ok(ModelFamily::BertEncoder);
    }
    const KNOWN_DECODER_FAMILIES: &[&str] = &[
        "llama",
        "mistral",
        "mixtral",
        "pixtral",
        "ministral",
        "deepseek",
        "phi",
        "glm",
        "chatglm",
        "gpt_oss",
        "gpt-oss",
        "minimax",
        "internlm",
        "baichuan",
        "yi",
        "olmo",
        "starcoder",
        "granite",
        "cohere",
        "command",
        "smollm",
        "exaone",
        "minicpm",
        "arctic",
        "nemotron",
        "mamba2",
        "mamba_2",
        "mamba-2",
        "falcon_mamba",
        "falcon-mamba",
        "falcon_h1",
        "jamba",
        "bamba",
        "zamba",
        "falcon",
        "codellama",
        "stablelm",
        "solar",
        "orion",
    ];
    if has_causal_arch
        || KNOWN_DECODER_FAMILIES
            .iter()
            .any(|p| mt.starts_with(p))
    {
        return Ok(ModelFamily::Llama);
    }
    Err(InferError::UnsupportedArchitecture(format!(
        "unrecognized model_type '{mt}' (architectures={archs:?}) is not supported by prism-infer"
    )))
}

fn parse_compress_ratios(val: Option<&serde_json::Value>) -> Vec<usize> {
    match val {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
            .collect(),
        Some(serde_json::Value::Number(num)) => num
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .into_iter()
            .collect(),
        _ => Vec::new(),
    }
}

fn resolve_no_rope_layers(
    raw_list: Option<&[NoRopeEntry]>,
    interval: Option<usize>,
    num_layers: usize,
) -> Vec<bool> {
    if let Some(entries) = raw_list
        && !entries.is_empty()
    {
        return entries.iter().copied().map(NoRopeEntry::is_nope).collect();
    }
    if let Some(iv) = interval.filter(|&v| v > 0) {
        return (0..num_layers)
            .map(|idx| (idx + 1).is_multiple_of(iv))
            .collect();
    }
    Vec::new()
}

fn resolve_moe_routing_kind(
    scoring_func: Option<&str>,
    topk_method: Option<&str>,
) -> MoeRoutingKind {
    if let Some(sf) = scoring_func {
        if sf.eq_ignore_ascii_case("sqrtsoftplus") || sf.eq_ignore_ascii_case("sqrt_softplus") {
            return MoeRoutingKind::SqrtSoftplus;
        }
        if sf.eq_ignore_ascii_case("sigmoid")
            || sf.eq_ignore_ascii_case("sigmoid_bias")
            || sf.eq_ignore_ascii_case("noaux_tc")
        {
            return MoeRoutingKind::SigmoidBiasNoauxTc;
        }
    }
    if topk_method.is_some_and(|m| m.eq_ignore_ascii_case("noaux_tc")) {
        return MoeRoutingKind::SigmoidBiasNoauxTc;
    }
    MoeRoutingKind::SoftmaxTopK
}
