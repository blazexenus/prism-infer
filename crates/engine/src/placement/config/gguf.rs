use std::collections::HashMap;

mod frontier;
mod moe;
mod rope;

use super::audio::{
    AudioConfig, RawAudioConfig, RawAudioFrontend, resolve_audio_config, resolve_audio_tokens,
};
use super::vision::{
    RawVisionFields, VisionConfig, resolve_multimodal_tokens, resolve_vision_config,
};
use super::{ModelArchConfig, ModelFamily, uses_unit_offset_rmsnorm};
use crate::error::InferError;
use crate::loader::gguf::{GgufStore, GgufValue};

impl ModelArchConfig {
    /// Builds a `ModelArchConfig` directly from a read-only `GgufStore` KV metadata table.
    pub fn from_gguf(store: &GgufStore) -> Result<Self, InferError> {
        let summary = store.arch_summary().ok_or_else(|| {
            InferError::InvalidArtifact(
                "GGUF file missing required architecture metadata".to_owned(),
            )
        })?;
        let lower = summary.architecture.to_ascii_lowercase();
        let family = if lower.contains("qwen3") || lower.contains("qwen4") {
            ModelFamily::Qwen3
        } else if lower.contains("qwen2") {
            ModelFamily::Qwen2
        } else if lower.contains("gemma") {
            ModelFamily::Gemma
        } else if lower.contains("modernbert")
            || lower == "bert"
            || lower.contains("roberta")
            || lower.contains("nomic-bert")
            || lower.contains("bge")
            || lower.contains("xlmr")
            || lower.contains("xlm-roberta")
        {
            ModelFamily::BertEncoder
        } else {
            ModelFamily::Llama
        };
        let vocab_size = store
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                GgufValue::ArrayLen(n) => Some(*n),
                _ => None,
            })
            .or_else(|| {
                store
                    .tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.last().copied())
            })
            .unwrap_or(32_000);
        let is_qwen35 = lower.contains("qwen35") || lower.contains("qwen3_5");
        let is_qwen4 = lower.contains("qwen4");
        let is_gemma4 = lower.contains("gemma4") || lower.contains("gemma_4");
        let is_qwen = lower.contains("qwen");
        let vision =
            parse_gguf_vision_config(&store.metadata, &summary.architecture, is_gemma4, is_qwen)?;
        let audio = parse_gguf_audio_config(&store.metadata, &summary.architecture, is_gemma4)?;
        let get_tok_u32 = |keys: &[&str]| -> Option<u32> {
            keys.iter().find_map(|k| {
                store
                    .metadata
                    .get(*k)
                    .and_then(GgufValue::as_usize)
                    .and_then(|v| u32::try_from(v).ok())
            })
        };
        let arch = summary.architecture.as_str();
        let arch_img = format!("{arch}.image_token_id");
        let arch_boi = format!("{arch}.boi_token_id");
        let arch_vstart = format!("{arch}.vision_start_token_id");
        let arch_eoi = format!("{arch}.eoi_token_id");
        let arch_vend = format!("{arch}.vision_end_token_id");
        let arch_aud = format!("{arch}.audio_token_id");
        let arch_boa = format!("{arch}.boa_token_id");
        let arch_astart = format!("{arch}.audio_start_token_id");
        let arch_eoa = format!("{arch}.eoa_token_id");
        let arch_aend = format!("{arch}.audio_end_token_id");
        let find_vocab_tok = |names: &[&str]| -> Option<u32> {
            names.iter().find_map(|target| {
                store
                    .tokenizer_tokens
                    .iter()
                    .position(|tok| tok == target)
                    .and_then(|idx| u32::try_from(idx).ok())
            })
        };
        let raw_audio_tok = get_tok_u32(&["tokenizer.ggml.audio_token_id", &arch_aud])
            .or_else(|| find_vocab_tok(&["<|audio_pad|>", "<|audio|>"]));
        let has_audio_input = audio.is_some() || raw_audio_tok.is_some();
        let (image_token_id, boi_token_id, eoi_token_id, vision_audio_token_id) =
            resolve_multimodal_tokens(
                is_gemma4,
                vision.is_some(),
                get_tok_u32(&["tokenizer.ggml.image_token_id", &arch_img])
                    .or_else(|| find_vocab_tok(&["<|image_pad|>", "<|image|>"])),
                get_tok_u32(&[
                    "tokenizer.ggml.boi_token_id",
                    &arch_boi,
                    "tokenizer.ggml.vision_start_token_id",
                    &arch_vstart,
                ])
                .or_else(|| find_vocab_tok(&["<|vision_start|>", "<|image>"])),
                get_tok_u32(&[
                    "tokenizer.ggml.eoi_token_id",
                    &arch_eoi,
                    "tokenizer.ggml.vision_end_token_id",
                    &arch_vend,
                ])
                .or_else(|| find_vocab_tok(&["<|vision_end|>", "<image|>"])),
                raw_audio_tok,
            );
        let (boa_token_id, audio_token_id, eoa_token_id) = resolve_audio_tokens(
            is_gemma4,
            has_audio_input,
            get_tok_u32(&[
                "tokenizer.ggml.boa_token_id",
                &arch_boa,
                "tokenizer.ggml.audio_start_token_id",
                &arch_astart,
            ]),
            vision_audio_token_id,
            get_tok_u32(&[
                "tokenizer.ggml.eoa_token_id",
                &arch_eoa,
                "tokenizer.ggml.audio_end_token_id",
                &arch_aend,
            ]),
        );
        let key_len = store
            .metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(GgufValue::as_usize)
            .filter(|&v| v > 0);
        let key_len_swa = store
            .metadata
            .get(&format!("{arch}.attention.key_length_swa"))
            .and_then(GgufValue::as_usize)
            .filter(|&v| v > 0);
        let (head_dim, global_head_dim) = match (key_len_swa, key_len) {
            (Some(swa_hd), Some(glob_hd)) => (swa_hd, Some(glob_hd)),
            (None, Some(hd)) => (hd, None),
            (Some(swa_hd), None) => (swa_hd, None),
            (None, None) => (summary.hidden_size / summary.num_heads.max(1), None),
        };
        let is_gpt_oss = lower.contains("gpt-oss") || lower.contains("gpt_oss");
        let swa_pattern = store
            .metadata
            .get(&format!("{arch}.attention.sliding_window_pattern"))
            .and_then(GgufValue::as_bool_slice);
        let has_swa_meta = store
            .metadata
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(GgufValue::as_usize)
            .is_some_and(|v| v > 0);
        let nextn_layers = store
            .metadata
            .get(&format!("{arch}.nextn_predict_layers"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        // llama.cpp appends trailing MTP (`blk.{i}.nextn.*`) layers into `block_count` for `qwen4exp`.
        // Exclude trailing MTP layers from the main transformer block count so forward passes do not
        // execute MTP blocks as extra main layers.
        let mut num_layers = summary.num_layers;
        if nextn_layers > 0 && nextn_layers < num_layers {
            let candidate_main = num_layers - nextn_layers;
            let all_trailing_nextn = (candidate_main..num_layers).all(|idx| {
                store.tensors.contains_key(&format!("blk.{idx}.nextn.eh_proj.weight"))
                    || store.tensors.contains_key(&format!("blk.{idx}.nextn.enorm.weight"))
                    || store.tensors.contains_key(&format!("blk.{idx}.nextn.hnorm.weight"))
            });
            if all_trailing_nextn {
                num_layers = candidate_main;
            }
        }
        let mut layer_types: Vec<String> = if let Some(pat) = swa_pattern
            && pat.len() == num_layers
        {
            pat.iter()
                .map(|&is_swa| {
                    if is_swa {
                        "sliding_attention".to_owned()
                    } else {
                        "full_attention".to_owned()
                    }
                })
                .collect()
        } else if is_gpt_oss && has_swa_meta {
            // OpenAI gpt-oss interleaves sliding-window (even layers) and full attention (odd layers).
            (0..num_layers)
                .map(|idx| {
                    if idx.is_multiple_of(2) {
                        "sliding_attention".to_owned()
                    } else {
                        "full_attention".to_owned()
                    }
                })
                .collect()
        } else {
            vec!["full_attention".to_owned(); num_layers]
        };
        let is_mamba2_arch = !is_qwen35
            && !is_qwen4
            && (lower.contains("mamba")
                || lower.contains("nemotron")
                || lower.contains("jamba")
                || lower.contains("bamba")
                || lower.contains("zamba")
                || lower.contains("falcon_h1"));
        for (idx, slot) in layer_types.iter_mut().enumerate() {
            if store.tensors.contains_key(&format!("blk.{idx}.ssm_in.weight")) {
                *slot = "mamba2".to_owned();
            } else if store.tensors.contains_key(&format!("blk.{idx}.ssm_out.weight"))
                || store.tensors.contains_key(&format!("blk.{idx}.ssm_a"))
            {
                if is_mamba2_arch {
                    *slot = "mamba2".to_owned();
                } else {
                    *slot = "linear_attention".to_owned();
                }
            }
        }
        let (num_key_value_heads, num_global_key_value_heads) = match store
            .metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(GgufValue::as_u32_slice)
        {
            Some(arr) if !arr.is_empty() => {
                let swa_kv = arr.iter().copied().max().unwrap_or(1) as usize;
                let glob_kv = swa_pattern
                    .and_then(|pat| {
                        pat.iter()
                            .zip(arr.iter())
                            .find(|&(&is_swa, _)| !is_swa)
                            .map(|(_, &kv)| kv as usize)
                    })
                    .filter(|&g| g > 0 && g != swa_kv);
                (swa_kv, glob_kv)
            }
            _ => (summary.num_kv_heads, None),
        };
        let (intermediate_size, use_double_wide_mlp) = match store
            .metadata
            .get(&format!("{arch}.feed_forward_length"))
            .and_then(GgufValue::as_u32_slice)
        {
            Some(arr) if !arr.is_empty() => {
                let min_v = arr.iter().copied().min().unwrap_or(0) as usize;
                let max_v = arr.iter().copied().max().unwrap_or(0) as usize;
                (min_v, max_v > min_v)
            }
            _ => (summary.intermediate_size, false),
        };
        let moe = moe::parse_gguf_moe_config(
            store,
            arch,
            num_layers,
            summary.num_experts,
            intermediate_size,
        );
        let rope = rope::parse_gguf_rope_config(store, arch, &lower, head_dim);
        let ssm_conv_kernel = store
            .metadata
            .get(&format!("{arch}.ssm.conv_kernel"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(4);
        let ssm_inner = store
            .metadata
            .get(&format!("{arch}.ssm.inner_size"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        let ssm_state = store
            .metadata
            .get(&format!("{arch}.ssm.state_size"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        let ssm_v_heads = store
            .metadata
            .get(&format!("{arch}.ssm.time_step_rank"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        let ssm_k_heads = store
            .metadata
            .get(&format!("{arch}.ssm.group_count"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(ssm_v_heads);
        let ssm_v_hd = ssm_inner.checked_div(ssm_v_heads).unwrap_or(0);
        let num_kv_shared_layers = store
            .metadata
            .get(&format!("{arch}.attention.shared_kv_layers"))
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        let hidden_size_per_layer_input = if is_gemma4 {
            store
                .metadata
                .get(&format!("{arch}.embedding_length_per_layer_input"))
                .and_then(GgufValue::as_usize)
                .unwrap_or(0)
        } else {
            0
        };
        let vocab_size_per_layer_input = if is_gemma4 && hidden_size_per_layer_input > 0 {
            vocab_size
        } else {
            0
        };
        let type_vocab_size = store
            .metadata
            .get(&format!("{arch}.type_vocab_size"))
            .and_then(GgufValue::as_usize)
            .or_else(|| {
                store
                    .tensors
                    .get("token_types.weight")
                    .filter(|t| t.dims.len() >= 2)
                    .and_then(|t| t.dims.last().copied())
            })
            .unwrap_or(0);
        let sliding_window = store
            .metadata
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(GgufValue::as_usize)
            .filter(|&v| v > 0);
        let attn_logit_softcapping = store
            .metadata
            .get(&format!("{arch}.attn_logit_softcapping"))
            .and_then(GgufValue::as_f32)
            .filter(|&v| v > 0.0);
        let final_logit_softcapping = store
            .metadata
            .get(&format!("{arch}.final_logit_softcapping"))
            .and_then(GgufValue::as_f32)
            .filter(|&v| v > 0.0);
        let frontier = frontier::parse_gguf_frontier_config(
            store,
            frontier::FrontierParseContext {
                arch,
                lower: &lower,
                num_layers,
                hidden_size: summary.hidden_size,
                key_len,
                is_qwen35,
                is_qwen4,
            },
        );
        let rms_norm_eps = meta_f32(
            store,
            arch,
            &[
                "attention.layer_norm_rms_epsilon",
                "attention.layer_norm_epsilon",
            ],
        )
        .unwrap_or(if frontier.is_modernbert {
            1e-5
        } else {
            summary.rms_norm_eps
        });
        // llama.cpp `convert_hf_to_gguf.py` pre-folds `+ 1.0` into all Qwen3.5 (`qwen35`/`qwen35moe`)
        // and Qwen4 (`qwen4*`) RMSNorm weights (`attn_norm`, `post_attention_norm`, `output_norm`,
        // `attn_q/k_norm`, `hc_*_norm`, `ple_norm_*`), whereas HF Safetensors stores zero-centered weights.
        let unit_offset_rmsnorm = uses_unit_offset_rmsnorm(family, false, false, is_gemma4);
        let bos_token_id = get_tok_u32(&["tokenizer.ggml.bos_token_id"]);
        let eos_token_ids = get_tok_u32(&["tokenizer.ggml.eos_token_id"])
            .into_iter()
            .collect();
        let hidden_act = resolve_gguf_hidden_act(store, arch, &lower)?;

        Ok(Self {
            family,
            model_type: summary.architecture.clone(),
            architectures: vec![if family == ModelFamily::BertEncoder {
                format!("{}Model", summary.architecture)
            } else {
                format!("{}ForCausalLM", summary.architecture)
            }],
            vocab_size,
            hidden_size: summary.hidden_size,
            intermediate_size,
            num_hidden_layers: num_layers,
            num_attention_heads: summary.num_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            max_position_embeddings: summary.context_length,
            rms_norm_eps,
            rope_theta: summary.rope_theta,
            tie_word_embeddings: !store.tensors.contains_key("output.weight"),
            bos_token_id,
            eos_token_ids,
            num_labels: 0,
            type_vocab_size,
            num_experts: summary.num_experts,
            num_experts_per_tok: summary.num_experts_per_tok,
            moe_intermediate_size: moe.moe_intermediate_size,
            shared_expert_intermediate_size: moe.shared_expert_intermediate_size,
            norm_topk_prob: moe.norm_topk_prob,
            layer_types,
            is_qwen35,
            is_qwen4,
            is_gemma4,
            unit_offset_rmsnorm,
            attn_output_gate: is_qwen4 || is_qwen35,
            gdn_output_gate_sigmoid: resolve_gguf_gdn_output_gate_sigmoid(store, arch),
            gdn_v_heads_tiled: is_qwen35 || is_qwen4,
            is_gpt_oss,
            partial_rotary_factor: rope.partial_rotary_factor,
            rope_interleaved: rope.rope_interleaved,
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
            moe_routing_kind: moe.moe_routing_kind,
            router_score_func_sigmoid: moe.router_score_func_sigmoid,
            routed_scaling_factor: moe.routed_scaling_factor,
            swiglu_limit: moe.swiglu_limit,
            mlp_only_layers: moe.mlp_only_layers,
            decoder_sparse_step: moe.decoder_sparse_step,
            sliding_window,
            global_head_dim,
            attention_k_eq_v: is_gemma4 && num_global_key_value_heads.is_some(),
            attn_logit_softcapping,
            final_logit_softcapping,
            hidden_act,
            linear_conv_kernel_dim: ssm_conv_kernel,
            linear_key_head_dim: ssm_state,
            linear_num_key_heads: ssm_k_heads,
            linear_num_value_heads: ssm_v_heads,
            linear_value_head_dim: ssm_v_hd,
            hidden_size_per_layer_input,
            vocab_size_per_layer_input,
            num_kv_shared_layers,
            use_double_wide_mlp,
            enable_moe_block: is_gemma4 && summary.num_experts > 1,
            hc_count: frontier.hc_count,
            hc_lowrank: frontier.hc_lowrank,
            ple_layer_ids: frontier.ple_layer_ids,
            ple_embed_dim: frontier.ple_embed_dim,
            ple_conv_kernel_size: frontier.ple_conv_kernel_size,
            ngram_size: frontier.ngram_size,
            heads_per_ngram: frontier.heads_per_ngram,
            ngram_vocab_size_base: frontier.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: frontier.make_ngram_vocab_size_divisible_by,
            split_ngram_parts: frontier.split_ngram_parts,
            indexer_budget: frontier.indexer_budget,
            indexer_compress_ratio: frontier.indexer_compress_ratio,
            indexer_n_heads: frontier.indexer_n_heads,
            indexer_kv_heads: frontier.indexer_kv_heads,
            indexer_head_dim: frontier.indexer_head_dim,
            kv_lora_rank: frontier.kv_lora_rank,
            q_lora_rank: frontier.q_lora_rank,
            qk_nope_head_dim: frontier.qk_nope_head_dim,
            qk_rope_head_dim: frontier.qk_rope_head_dim,
            v_head_dim: frontier.v_head_dim,
            o_lora_rank: frontier.o_lora_rank,
            index_n_heads: frontier.index_n_heads,
            index_head_dim: frontier.index_head_dim,
            index_topk: frontier.index_topk,
            compress_ratios: frontier.compress_ratios,
            mhc_streams: frontier.mhc_streams,
            mhc_sinkhorn_iters: frontier.mhc_sinkhorn_iters,
            engram_layer_ids: frontier.engram_layer_ids,
            engram_ngram_size: frontier.engram_ngram_size,
            engram_table_dim: frontier.engram_table_dim,
            dspark_block_size: frontier.dspark_block_size,
            hybrid_override_pattern: frontier.hybrid_override_pattern,
            ssm_state_size: frontier.ssm_state_size,
            ssm_num_heads: frontier.ssm_num_heads,
            ssm_head_dim: frontier.ssm_head_dim,
            ssm_ngroups: frontier.ssm_ngroups,
            ssm_conv_kernel: frontier.ssm_conv_kernel,
            ssm_expand: frontier.ssm_expand,
            no_rope_layers: frontier.no_rope_layers,
            attn_temperature_tuning: frontier.attn_temperature_tuning,
            attn_scale_floor: frontier.attn_scale_floor,
            attn_scale: frontier.attn_scale,
            has_attention_sinks: frontier.has_attention_sinks,
            is_modernbert: frontier.is_modernbert,
            local_attention: frontier.local_attention,
            global_attn_every_n_layers: frontier.global_attn_every_n_layers,
            local_rope_theta: frontier.local_rope_theta,
            global_rope_theta: frontier.global_rope_theta,
            weight_prefix: String::new(),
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

fn normalize_gguf_activation(raw: &str) -> Option<&'static str> {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "gelu_pytorch_tanh"
        | "gelu_tanh"
        | "gelu_new"
        | "gelu_fast"
        | "gelu_approx"
        | "gelu_approximate"
        | "geglu"
        | "geglu_tanh" => Some("gelu_pytorch_tanh"),
        "gelu" | "gelu_erf" | "quick_gelu" => Some("gelu"),
        "silu" | "swish" | "swiglu" => Some("silu"),
        "relu" => Some("relu"),
        "relu2" | "relu_squared" | "relu_2" | "squared_relu" => Some("relu2"),
        _ => None,
    }
}

fn is_ffn_gate_tensor_name(name: &str) -> bool {
    // Exclude vision-only blocks (`v.*`) and MoE router weights (`ffn_gate_inp*`).
    if name.starts_with("v.") || name.contains("ffn_gate_inp") {
        return false;
    }
    name.contains("ffn_gate")
}

fn is_non_gated_ffn_tensor_name(name: &str) -> bool {
    if name.starts_with("v.") {
        return false;
    }
    name.contains("ffn_up") || name.contains("ffn_down")
}

fn resolve_gguf_hidden_act(
    store: &GgufStore,
    arch: &str,
    lower: &str,
) -> Result<String, InferError> {
    let lower = lower.trim();
    for suffix in [
        "feed_forward_activation",
        "activation",
        "hidden_act",
        "hidden_activation",
    ] {
        let key = format!("{arch}.{suffix}");
        if let Some(val) = store.metadata.get(&key) {
            let raw = val.as_str().ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "GGUF metadata '{key}' must be a string activation name"
                ))
            })?;
            return normalize_gguf_activation(raw)
                .map(str::to_owned)
                .ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "unsupported GGUF activation '{raw}' in '{key}' for architecture '{arch}'"
                    ))
                });
        }
    }

    let has_ffn_gate = store.tensors.keys().any(|k| is_ffn_gate_tensor_name(k));
    let has_ffn_tensor = has_ffn_gate
        || store
            .tensors
            .keys()
            .any(|k| is_non_gated_ffn_tensor_name(k));

    if lower.contains("gemma") {
        return Ok("gelu_pytorch_tanh".to_owned());
    }

    if matches!(
        lower,
        "modernbert"
            | "bert"
            | "roberta"
            | "xlm-roberta"
            | "xlm_roberta"
            | "xlmr"
            | "bge"
            | "camembert"
            | "deberta"
            | "distilbert"
            | "electra"
            | "mpnet"
            | "jina-bert"
            | "jina_bert"
            | "jina-bert-v2"
            | "jina-bert-v3"
            | "gpt2"
            | "gpt-2"
            | "gpt_2"
            | "gptj"
            | "gpt-j"
            | "gpt_j"
            | "gptneox"
            | "gpt-neox"
            | "gpt_neox"
            | "starcoder"
            | "starcoder2"
            | "phi2"
            | "phi-2"
            | "phi_2"
            | "phi1"
            | "phi-1"
            | "phi_1"
            | "phi1_5"
            | "bloom"
            | "mpt"
            | "refact"
            | "persimmon"
    ) || lower.contains("modernbert")
        || lower.contains("roberta")
        || lower.contains("xlmr")
        || lower.contains("starcoder")
    {
        return Ok("gelu".to_owned());
    }

    // Check Falcon gated variants (`falcon_h1`, `falcon3`, `falcon_mamba`) before plain `falcon`.
    if lower.starts_with("falcon_h1")
        || lower.starts_with("falcon-h1")
        || lower.starts_with("falcon3")
        || lower.starts_with("falcon_3")
        || lower.starts_with("falcon-3")
        || lower.starts_with("falcon_mamba")
        || lower.starts_with("falcon-mamba")
    {
        return Ok("silu".to_owned());
    }

    if lower.contains("nomic-bert")
        || lower.contains("nomic_bert")
        || lower == "falcon"
        || lower == "falcon2"
        || lower == "phi"
    {
        return Ok(if has_ffn_gate { "silu" } else { "gelu" }.to_owned());
    }

    let is_known_swiglu = lower.contains("llama")
        || lower.contains("qwen")
        || lower.contains("mistral")
        || lower.contains("mixtral")
        || lower.contains("ministral")
        || lower.contains("pixtral")
        || lower.contains("devstral")
        || lower.contains("magistral")
        || lower.contains("deepseek")
        || lower.contains("command-r")
        || lower.contains("command_r")
        || lower.starts_with("cohere")
        || lower.starts_with("phi3")
        || lower.starts_with("phi-3")
        || lower.starts_with("phi_3")
        || lower.starts_with("phi4")
        || lower.starts_with("phi-4")
        || lower.starts_with("phi_4")
        || lower.contains("phimoe")
        || lower == "yi"
        || lower.starts_with("yi-")
        || lower.starts_with("yi_")
        || lower.contains("internlm")
        || lower.contains("olmo")
        || lower.contains("granite")
        || lower.contains("gpt-oss")
        || lower.contains("gpt_oss")
        || lower.contains("glm")
        || lower.contains("nemotron")
        || lower.starts_with("mamba2")
        || lower.starts_with("mamba_2")
        || lower.starts_with("mamba-2")
        || lower.contains("jamba")
        || lower.contains("bamba")
        || lower.contains("zamba")
        || lower.contains("baichuan")
        || lower.contains("minicpm")
        || lower.contains("minimax")
        || lower.contains("exaone")
        || lower.contains("arctic")
        || lower.contains("stablelm")
        || lower.contains("solar")
        || lower.contains("orion")
        || lower.contains("smollm")
        || lower.contains("hunyuan")
        || lower.contains("seed_oss")
        || lower.contains("seed-oss");

    if is_known_swiglu {
        if has_ffn_tensor && !has_ffn_gate {
            return Ok("gelu".to_owned());
        }
        return Ok("silu".to_owned());
    }

    if has_ffn_gate {
        return Ok("silu".to_owned());
    }

    Err(InferError::UnsupportedArchitecture(format!(
        "cannot determine hidden_act for unrecognized GGUF architecture '{arch}' without explicit activation metadata or ffn_gate tensors"
    )))
}

fn resolve_gguf_gdn_output_gate_sigmoid(store: &GgufStore, arch: &str) -> bool {
    if let Some(GgufValue::Bool(flag)) = store
        .metadata
        .get(&format!("{arch}.gdn_output_gate_sigmoid"))
    {
        return *flag;
    }
    for suffix in ["output_gate_type", "linear_attn.output_gate_type"] {
        if let Some(gate_type) = store
            .metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufValue::as_str)
        {
            return gate_type.eq_ignore_ascii_case("sigmoid");
        }
    }
    if arch.eq_ignore_ascii_case("qwen4exp") {
        return true;
    }
    false
}

pub(super) fn meta_f32(store: &GgufStore, arch: &str, suffixes: &[&str]) -> Option<f32> {
    suffixes.iter().find_map(|suffix| {
        store
            .metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
    })
}

pub(super) fn meta_usize(store: &GgufStore, arch: &str, suffixes: &[&str]) -> Option<usize> {
    suffixes.iter().find_map(|suffix| {
        store
            .metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufValue::as_usize)
            .filter(|&v| v > 0)
    })
}

struct GgufPrefixReader<'a> {
    metadata: &'a HashMap<String, GgufValue>,
    arch_prefix: String,
    clip_prefix: &'static str,
}

impl<'a> GgufPrefixReader<'a> {
    fn new(
        metadata: &'a HashMap<String, GgufValue>,
        arch_prefix: String,
        clip_prefix: &'static str,
    ) -> Self {
        Self {
            metadata,
            arch_prefix,
            clip_prefix,
        }
    }

    fn lookup(&self, suffixes: &[&str]) -> Option<&'a GgufValue> {
        for suffix in suffixes {
            if let Some(v) = self.metadata.get(&format!("{}{suffix}", self.arch_prefix)) {
                return Some(v);
            }
            if let Some(v) = self.metadata.get(&format!("{}{suffix}", self.clip_prefix)) {
                return Some(v);
            }
        }
        None
    }

    fn get_u(&self, suffixes: &[&str]) -> Option<usize> {
        self.lookup(suffixes).and_then(GgufValue::as_usize)
    }

    fn get_f(&self, suffixes: &[&str]) -> Option<f32> {
        self.lookup(suffixes).and_then(GgufValue::as_f32)
    }

    fn get_b(&self, suffixes: &[&str]) -> Option<bool> {
        match self.lookup(suffixes) {
            Some(GgufValue::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    fn get_s(&self, suffixes: &[&str]) -> Option<String> {
        self.lookup(suffixes)
            .and_then(GgufValue::as_str)
            .map(str::to_owned)
    }
}

fn parse_gguf_vision_config(
    metadata: &HashMap<String, GgufValue>,
    arch: &str,
    is_gemma4: bool,
    is_qwen: bool,
) -> Result<Option<VisionConfig>, InferError> {
    let arch_prefix = format!("{arch}.vision.");
    let has_clip_vision = matches!(
        metadata.get("clip.has_vision_encoder"),
        Some(GgufValue::Bool(true))
    );
    let has_vision_keys = has_clip_vision
        || metadata.contains_key("clip.projector_type")
        || metadata
            .keys()
            .any(|k| k.starts_with(&arch_prefix) || k.starts_with("clip.vision."));
    if !has_vision_keys {
        return Ok(None);
    }

    // Do not fall back to `clip.projector_type` (e.g. `"mlp"`): it describes projector topology,
    // not vision encoder `model_type`.
    let r = GgufPrefixReader::new(metadata, arch_prefix, "clip.vision.");
    let fields = RawVisionFields {
        model_type: r.get_s(&["model_type"]),
        hidden_size: r.get_u(&["embedding_length", "hidden_size"]),
        intermediate_size: r.get_u(&["feed_forward_length", "intermediate_size"]),
        num_hidden_layers: r.get_u(&["block_count", "num_hidden_layers"]),
        num_attention_heads: r.get_u(&["attention.head_count", "num_attention_heads"]),
        head_dim: r.get_u(&["attention.head_dim", "head_dim"]),
        patch_size: r.get_u(&["patch_size"]),
        pooling_kernel_size: r.get_u(&["pooling_kernel_size"]),
        spatial_merge_size: r.get_u(&["spatial_merge_size"]),
        rope_theta: r.get_f(&["rope.freq_base", "rope_theta"]),
        rms_norm_eps: r.get_f(&[
            "attention.layer_norm_rms_epsilon",
            "attention.layer_norm_epsilon",
            "rms_norm_eps",
        ]),
        use_clipped_linears: r.get_b(&["use_clipped_linears"]),
        window_size: r.get_u(&["window_size"]),
        fullatt_block_indexes: Vec::new(),
    };
    resolve_vision_config(fields, arch, is_gemma4, is_qwen).map(Some)
}

fn parse_gguf_audio_config(
    metadata: &HashMap<String, GgufValue>,
    arch: &str,
    is_gemma4: bool,
) -> Result<Option<AudioConfig>, InferError> {
    let arch_prefix = format!("{arch}.audio.");
    let has_clip_audio = matches!(
        metadata.get("clip.has_audio_encoder"),
        Some(GgufValue::Bool(true))
    );
    let has_audio_keys = has_clip_audio
        || metadata
            .keys()
            .any(|k| k.starts_with(&arch_prefix) || k.starts_with("clip.audio."));
    if !has_audio_keys {
        return Ok(None);
    }

    let r = GgufPrefixReader::new(metadata, arch_prefix, "clip.audio.");
    let raw = RawAudioConfig {
        model_type: r.get_s(&["model_type"]),
        hidden_size: r.get_u(&["embedding_length", "hidden_size"]),
        num_hidden_layers: r.get_u(&["block_count", "num_hidden_layers"]),
        num_attention_heads: r.get_u(&["attention.head_count", "num_attention_heads"]),
        output_proj_dims: r.get_u(&["output_proj_dims"]),
        conv_kernel_size: r.get_u(&["conv_kernel_size"]),
        residual_weight: r.get_f(&["residual_weight"]),
        attention_chunk_size: r.get_u(&["attention_chunk_size"]),
        attention_context_left: r.get_u(&["attention_context_left"]),
        attention_context_right: r.get_u(&["attention_context_right"]),
        attention_logit_cap: r.get_f(&["attention_logit_cap"]),
        rms_norm_eps: r.get_f(&[
            "attention.layer_norm_rms_epsilon",
            "attention.layer_norm_epsilon",
            "rms_norm_eps",
        ]),
        use_clipped_linears: r.get_b(&["use_clipped_linears"]),
        frontend: RawAudioFrontend {
            sampling_rate: r.get_u(&["sampling_rate"]),
            feature_size: r.get_u(&["feature_size", "num_mel_bins"]),
            fft_length: r.get_u(&["fft_length", "n_fft"]),
            frame_length: r.get_u(&["frame_length", "win_length"]),
            hop_length: r.get_u(&["hop_length"]),
            min_frequency: r.get_f(&["min_frequency", "fmin"]),
            max_frequency: r.get_f(&["max_frequency", "fmax"]),
            mel_floor: r.get_f(&["mel_floor"]),
            ..RawAudioFrontend::default()
        },
        ..RawAudioConfig::default()
    };
    resolve_audio_config(raw, arch, is_gemma4).map(Some)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bge_and_ple_tests {
    use super::*;

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v.as_bytes());
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, rel: u64) {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&rel.to_le_bytes());
    }

    #[test]
    fn bge_xlmr_type_vocab_and_qwen4_ple_gating() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let bge_path = tmp.path().join("bge_m3.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&4u64.to_le_bytes()); // 4 KV
        push_kv_str(&mut buf, "general.architecture", "xlm-roberta");
        push_kv_u32(&mut buf, "xlm-roberta.block_count", 24);
        push_kv_u32(&mut buf, "xlm-roberta.embedding_length", 1024);
        push_kv_u32(&mut buf, "xlm-roberta.attention.head_count", 16);
        push_tensor(&mut buf, "token_types.weight", &[1024, 2], 0, 0);
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend(std::iter::repeat_n(0u8, 1024 * 2 * 4));
        std::fs::write(&bge_path, &buf)?;

        let cfg = ModelArchConfig::from_gguf(&GgufStore::open(&bge_path)?)?;
        assert_eq!(cfg.family, ModelFamily::BertEncoder);
        assert_eq!(cfg.type_vocab_size, 2);

        let q4_path = tmp.path().join("qwen4_ple.gguf");
        let mut q4 = Vec::new();
        q4.extend_from_slice(b"GGUF");
        q4.extend_from_slice(&3u32.to_le_bytes());
        q4.extend_from_slice(&0u64.to_le_bytes());
        q4.extend_from_slice(&5u64.to_le_bytes());
        push_kv_str(&mut q4, "general.architecture", "qwen4moe");
        push_kv_u32(&mut q4, "qwen4moe.block_count", 4);
        push_kv_u32(&mut q4, "qwen4moe.embedding_length", 256);
        push_kv_u32(&mut q4, "qwen4moe.attention.head_count", 4);
        push_kv_u32(&mut q4, "qwen4moe.embedding_length_per_layer_input", 64);
        std::fs::write(&q4_path, &q4)?;
        let q4_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&q4_path)?)?;
        assert!(q4_cfg.is_qwen4);
        assert!(!q4_cfg.is_gemma4);
        assert_eq!(q4_cfg.hidden_size_per_layer_input, 0);
        assert_eq!(q4_cfg.vocab_size_per_layer_input, 0);
        assert!(!q4_cfg.gdn_output_gate_sigmoid);
        Ok(())
    }

    fn push_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    }

    fn write_qwen4_gguf_with_kv(
        path: &std::path::Path,
        extra_kv_count: u64,
        append_extra: impl FnOnce(&mut Vec<u8>),
    ) -> Result<ModelArchConfig, Box<dyn std::error::Error>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(4u64 + extra_kv_count).to_le_bytes());
        push_kv_str(&mut buf, "general.architecture", "qwen4moe");
        push_kv_u32(&mut buf, "qwen4moe.block_count", 2);
        push_kv_u32(&mut buf, "qwen4moe.embedding_length", 128);
        push_kv_u32(&mut buf, "qwen4moe.attention.head_count", 4);
        append_extra(&mut buf);
        std::fs::write(path, &buf)?;
        Ok(ModelArchConfig::from_gguf(&GgufStore::open(path)?)?)
    }

    #[test]
    fn gguf_gdn_output_gate_sigmoid_metadata_parsing() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let default_cfg = write_qwen4_gguf_with_kv(&tmp.path().join("default.gguf"), 0, |_| {})?;
        assert!(!default_cfg.gdn_output_gate_sigmoid);

        let bool_true = write_qwen4_gguf_with_kv(&tmp.path().join("bool_true.gguf"), 1, |b| {
            push_kv_bool(b, "qwen4moe.gdn_output_gate_sigmoid", true);
        })?;
        assert!(bool_true.gdn_output_gate_sigmoid);

        // Explicit bool takes precedence over string output_gate_type.
        let bool_false = write_qwen4_gguf_with_kv(&tmp.path().join("bool_false.gguf"), 2, |b| {
            push_kv_bool(b, "qwen4moe.gdn_output_gate_sigmoid", false);
            push_kv_str(b, "qwen4moe.output_gate_type", "sigmoid");
        })?;
        assert!(!bool_false.gdn_output_gate_sigmoid);

        let str_top = write_qwen4_gguf_with_kv(&tmp.path().join("str_top.gguf"), 1, |b| {
            push_kv_str(b, "qwen4moe.output_gate_type", "Sigmoid");
        })?;
        assert!(str_top.gdn_output_gate_sigmoid);

        let str_lin = write_qwen4_gguf_with_kv(&tmp.path().join("str_lin.gguf"), 1, |b| {
            push_kv_str(b, "qwen4moe.linear_attn.output_gate_type", "sigmoid");
        })?;
        assert!(str_lin.gdn_output_gate_sigmoid);

        let str_silu = write_qwen4_gguf_with_kv(&tmp.path().join("str_silu.gguf"), 1, |b| {
            push_kv_str(b, "qwen4moe.linear_attn.output_gate_type", "silu");
        })?;
        assert!(!str_silu.gdn_output_gate_sigmoid);
        Ok(())
    }
}
