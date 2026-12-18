//! Bidirectional HuggingFace <-> llama.cpp GGUF tensor name mapper.
//!
//! Enables `SafeTensorsStore` backed by `GgufStore` to serve existing L4 loaders
//! (`CausalLmModel`, Gemma-4, Qwen2/3/4, Llama, Mistral, Embedding, Reranker) with zero duplicate glue.

/// Translates a HuggingFace tensor name (e.g. `model.layers.0.self_attn.q_proj.weight`)
/// into candidate llama.cpp GGUF tensor names in priority order.
pub(crate) fn hf_to_gguf_candidates(hf_name: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(4);
    out.push(hf_name.to_owned());

    let stripped = hf_name
        .strip_prefix("model.language_model.")
        .or_else(|| hf_name.strip_prefix("model."))
        .or_else(|| hf_name.strip_prefix("backbone."))
        .or_else(|| hf_name.strip_prefix("bert."))
        .or_else(|| hf_name.strip_prefix("roberta."))
        .unwrap_or(hf_name);

    match stripped {
        "embed_tokens.weight" | "embeddings.weight" | "embeddings.word_embeddings.weight" => {
            out.push("token_embd.weight".to_owned());
            return out;
        }
        "embeddings.position_embeddings.weight" => {
            out.push("position_embd.weight".to_owned());
            return out;
        }
        "embeddings.token_type_embeddings.weight" => {
            out.push("token_types.weight".to_owned());
            return out;
        }
        "embeddings.LayerNorm.weight" | "embeddings.LayerNorm.gamma" => {
            out.push("token_embd_norm.weight".to_owned());
            return out;
        }
        "embeddings.LayerNorm.bias" | "embeddings.LayerNorm.beta" => {
            out.push("token_embd_norm.bias".to_owned());
            return out;
        }
        "pooler.dense.weight" => {
            out.push("pooler.dense.weight".to_owned());
            return out;
        }
        "pooler.dense.bias" => {
            out.push("pooler.dense.bias".to_owned());
            return out;
        }
        "norm.weight" | "norm_f.weight" => {
            out.push("output_norm.weight".to_owned());
            return out;
        }
        "lm_head.weight" => {
            out.push("output.weight".to_owned());
            return out;
        }
        "hyper_connection_mixer.hc_norm.weight" | "output_hc_norm.weight" => {
            out.push("output_hc_norm.weight".to_owned());
            out.push("output_hc_norm".to_owned());
            return out;
        }
        "hyper_connection_mixer.input_mix_weight_down.weight" | "output_hc_down.weight" => {
            out.push("output_hc_down.weight".to_owned());
            out.push("output_hc_down".to_owned());
            return out;
        }
        "hyper_connection_mixer.input_mix_weight_up.weight" | "output_hc_up.weight" => {
            out.push("output_hc_up.weight".to_owned());
            out.push("output_hc_up".to_owned());
            return out;
        }
        "embed_tokens_per_layer.weight" => {
            out.push("per_layer_token_embd.weight".to_owned());
            return out;
        }
        "per_layer_model_projection.weight" => {
            out.push("per_layer_model_proj.weight".to_owned());
            return out;
        }
        "per_layer_projection_norm.weight" => {
            out.push("per_layer_proj_norm.weight".to_owned());
            return out;
        }
        // Gemma-4 mmproj vision projector & embedder
        "embed_vision.embedding_projection.weight" => {
            out.push("mm.input_projection.weight".to_owned());
            return out;
        }
        "vision_tower.patch_embedder.input_proj.weight" => {
            out.push("v.patch_embd.weight".to_owned());
            return out;
        }
        "vision_tower.patch_embedder.position_embedding_table" => {
            out.push("v.position_embd.weight".to_owned());
            return out;
        }
        "vision_tower.std_bias" => {
            out.push("v.std_bias".to_owned());
            return out;
        }
        "vision_tower.std_scale" => {
            out.push("v.std_scale".to_owned());
            return out;
        }
        // Qwen-VL mmproj vision patch embed, pos embed & merger
        "visual.patch_embed.proj.weight" => {
            out.push("v.patch_embd.weight".to_owned());
            return out;
        }
        "visual.patch_embed.proj.bias" => {
            out.push("v.patch_embd.bias".to_owned());
            return out;
        }
        "visual.pos_embed.weight" => {
            out.push("v.position_embd.weight".to_owned());
            return out;
        }
        "visual.merger.norm.weight" => {
            out.push("v.post_ln.weight".to_owned());
            return out;
        }
        "visual.merger.norm.bias" => {
            out.push("v.post_ln.bias".to_owned());
            return out;
        }
        "visual.merger.linear_fc1.weight" => {
            out.push("mm.0.weight".to_owned());
            return out;
        }
        "visual.merger.linear_fc1.bias" => {
            out.push("mm.0.bias".to_owned());
            return out;
        }
        "visual.merger.linear_fc2.weight" => {
            out.push("mm.2.weight".to_owned());
            return out;
        }
        "visual.merger.linear_fc2.bias" => {
            out.push("mm.2.bias".to_owned());
            return out;
        }
        _ => {}
    }

    // Gemma-4 mmproj vision encoder blocks (`v.blk.{i}.*`)
    if let Some(rest) = stripped.strip_prefix("vision_tower.encoder.layers.")
        && let Some((idx_str, suffix)) = rest.split_once('.')
    {
        let mapped: &[&str] = match suffix {
            "input_layernorm.weight" => &["ln1.weight"],
            "post_attention_layernorm.weight" => &["attn_post_norm.weight"],
            "pre_feedforward_layernorm.weight" => &["ln2.weight"],
            "post_feedforward_layernorm.weight" => &["ffn_post_norm.weight"],
            "self_attn.q_proj.weight" => &["attn_q.weight"],
            "self_attn.k_proj.weight" => &["attn_k.weight"],
            "self_attn.v_proj.weight" => &["attn_v.weight"],
            "self_attn.o_proj.weight" => &["attn_out.weight"],
            "self_attn.q_norm.weight" => &["attn_q_norm.weight"],
            "self_attn.k_norm.weight" => &["attn_k_norm.weight"],
            "mlp.gate_proj.weight" => &["ffn_gate.weight"],
            "mlp.up_proj.weight" => &["ffn_up.weight"],
            "mlp.down_proj.weight" => &["ffn_down.weight"],
            _ => &[],
        };
        for cand in mapped {
            out.push(format!("v.blk.{idx_str}.{cand}"));
        }
        return out;
    }

    // Qwen-VL mmproj vision encoder blocks (`v.blk.{i}.*`)
    if let Some(rest) = stripped.strip_prefix("visual.blocks.")
        && let Some((idx_str, suffix)) = rest.split_once('.')
    {
        let mapped: &[&str] = match suffix {
            "norm1.weight" => &["ln1.weight"],
            "norm1.bias" => &["ln1.bias"],
            "norm2.weight" => &["ln2.weight"],
            "norm2.bias" => &["ln2.bias"],
            "attn.qkv.weight" => &["attn_qkv.weight"],
            "attn.qkv.bias" => &["attn_qkv.bias"],
            "attn.proj.weight" => &["attn_out.weight"],
            "attn.proj.bias" => &["attn_out.bias"],
            "mlp.linear_fc1.weight" => &["ffn_up.weight"],
            "mlp.linear_fc1.bias" => &["ffn_up.bias"],
            "mlp.linear_fc2.weight" => &["ffn_down.weight"],
            "mlp.linear_fc2.bias" => &["ffn_down.bias"],
            _ => &[],
        };
        for cand in mapped {
            out.push(format!("v.blk.{idx_str}.{cand}"));
        }
        return out;
    }

    // BERT / RoBERTa / XLM-R / BGE encoder blocks (`blk.{i}.*`)
    if let Some(rest) = stripped.strip_prefix("encoder.layer.")
        && let Some((idx_str, suffix)) = rest.split_once('.')
    {
        let mapped: &[&str] = match suffix {
            "attention.self.query.weight" => &["attn_q.weight"],
            "attention.self.query.bias" => &["attn_q.bias"],
            "attention.self.key.weight" => &["attn_k.weight"],
            "attention.self.key.bias" => &["attn_k.bias"],
            "attention.self.value.weight" => &["attn_v.weight"],
            "attention.self.value.bias" => &["attn_v.bias"],
            "attention.self.qkv.weight" | "attention.self.Wqkv.weight" => &["attn_qkv.weight"],
            "attention.self.qkv.bias" | "attention.self.Wqkv.bias" => &["attn_qkv.bias"],
            "attention.output.dense.weight" => &["attn_output.weight"],
            "attention.output.dense.bias" => &["attn_output.bias"],
            "attention.output.LayerNorm.weight" | "attention.output.LayerNorm.gamma" => {
                &["attn_output_norm.weight"]
            }
            "attention.output.LayerNorm.bias" | "attention.output.LayerNorm.beta" => {
                &["attn_output_norm.bias"]
            }
            "intermediate.dense.weight" => &["ffn_up.weight"],
            "intermediate.dense.bias" => &["ffn_up.bias"],
            "output.dense.weight" => &["ffn_down.weight"],
            "output.dense.bias" => &["ffn_down.bias"],
            "output.LayerNorm.weight" | "output.LayerNorm.gamma" => &["layer_output_norm.weight"],
            "output.LayerNorm.bias" | "output.LayerNorm.beta" => &["layer_output_norm.bias"],
            _ => &[],
        };
        for cand in mapped {
            out.push(format!("blk.{idx_str}.{cand}"));
        }
        return out;
    }

    if let Some(rest) = stripped.strip_prefix("layers.")
        && let Some((idx_str, suffix)) = rest.split_once('.')
    {
        let mapped: &[&str] = match suffix {
            "input_layernorm.weight" | "norm.weight" => &["attn_norm.weight"],
            "self_attn.qkv_proj.weight" => &["attn_qkv.weight"],
            "self_attn.qkv_proj.bias" => &["attn_qkv.bias"],
            "self_attn.q_proj.weight" => &["attn_q.weight"],
            "self_attn.q_proj.bias" => &["attn_q.bias"],
            "self_attn.k_proj.weight" => &["attn_k.weight"],
            "self_attn.k_proj.bias" => &["attn_k.bias"],
            "self_attn.v_proj.weight" => &["attn_v.weight"],
            "self_attn.v_proj.bias" => &["attn_v.bias"],
            "self_attn.o_proj.weight" => &["attn_output.weight"],
            "self_attn.o_proj.bias" => &["attn_output.bias"],
            "self_attn.q_norm.weight" => &["attn_q_norm.weight"],
            "self_attn.k_norm.weight" => &["attn_k_norm.weight"],
            // DeepSeek MLA
            "self_attn.kv_a_proj_with_mqa.weight" => &["attn_kv_a_mqa.weight"],
            "self_attn.kv_a_proj_with_mqa.bias" => &["attn_kv_a_mqa.bias"],
            "self_attn.kv_b_proj.weight" => &["attn_kv_b.weight"],
            "self_attn.kv_b_proj.bias" => &["attn_kv_b.bias"],
            "self_attn.q_a_proj.weight" => &["attn_q_a.weight"],
            "self_attn.q_a_proj.bias" => &["attn_q_a.bias"],
            "self_attn.q_b_proj.weight" => &["attn_q_b.weight"],
            "self_attn.q_b_proj.bias" => &["attn_q_b.bias"],
            "self_attn.q_a_layernorm.weight" | "self_attn.q_a_norm.weight" => {
                &["attn_q_a_norm.weight"]
            }
            "self_attn.kv_a_layernorm.weight" | "self_attn.kv_a_norm.weight" => {
                &["attn_kv_a_norm.weight"]
            }
            // Attention Sink (gpt-oss / streaming sink biases)
            "self_attn.sinks"
            | "self_attn.sinks.weight"
            | "self_attn.attn_sinks"
            | "self_attn.attn_sinks.weight"
            | "self_attn.softmax_offset" => &["attn_sinks.weight", "attn_sinks"],
            "post_attention_layernorm.weight" => &["post_attention_norm.weight", "ffn_norm.weight"],
            "pre_feedforward_layernorm.weight" => &[],
            "post_feedforward_layernorm.weight" => &["post_ffw_norm.weight"],
            "mlp.gate_proj.weight" => &["ffn_gate.weight"],
            "mlp.up_proj.weight" => &["ffn_up.weight"],
            "mlp.down_proj.weight" => &["ffn_down.weight"],
            "mlp.gate_up_proj.weight" => &["ffn_gate_up.weight"],
            "layer_scalar" => &["layer_output_scale.weight"],
            // Gemma-4 Parallel MoE / Sparse MoE (Qwen3-MoE, Mixtral, DeepSeek)
            "router.proj.weight" | "mlp.gate.weight" | "block_sparse_moe.gate.weight" => {
                &["ffn_gate_inp.weight"]
            }
            "router.proj.bias" | "mlp.gate.bias" | "block_sparse_moe.gate.bias" => {
                &["ffn_gate_inp.bias"]
            }
            "mlp.gate.e_score_correction_bias" => &[
                "ffn_exp_probs_b.bias",
                "exp_probs_b.bias",
                "exp_probs_b",
                "ffn_exp_probs_b",
            ],
            "router.scale" => &["ffn_gate_inp.scale"],
            "router.per_expert_scale" => &["ffn_down_exps.scale"],
            "pre_feedforward_layernorm_2.weight" => {
                &["pre_ffw_norm_2.weight", "ffn_norm_exps.weight"]
            }
            "post_feedforward_layernorm_1.weight" => &["post_ffw_norm_1.weight"],
            "post_feedforward_layernorm_2.weight" => &["post_ffw_norm_2.weight"],
            "experts.gate_up_proj" | "mlp.experts.gate_up_proj" => &["ffn_gate_up_exps.weight"],
            "experts.gate_proj" | "mlp.experts.gate_proj" => &["ffn_gate_exps.weight"],
            "experts.gate_proj.bias" | "mlp.experts.gate_proj.bias" => &["ffn_gate_exps.bias"],
            "experts.up_proj" | "mlp.experts.up_proj" => &["ffn_up_exps.weight"],
            "experts.up_proj.bias" | "mlp.experts.up_proj.bias" => &["ffn_up_exps.bias"],
            "experts.down_proj" | "mlp.experts.down_proj" => &["ffn_down_exps.weight"],
            "experts.down_proj.bias" | "mlp.experts.down_proj.bias" => &["ffn_down_exps.bias"],
            "mlp.shared_expert.gate_proj.weight" | "mlp.shared_experts.gate_proj.weight" => {
                &["ffn_gate_shexp.weight"]
            }
            "mlp.shared_expert.up_proj.weight" | "mlp.shared_experts.up_proj.weight" => {
                &["ffn_up_shexp.weight"]
            }
            "mlp.shared_expert.down_proj.weight" | "mlp.shared_experts.down_proj.weight" => {
                &["ffn_down_shexp.weight"]
            }
            "mlp.shared_expert_gate.weight" | "mlp.shared_experts_gate.weight" => {
                &["ffn_gate_inp_shexp.weight"]
            }
            "mlp.shared_expert_gate.bias" | "mlp.shared_experts_gate.bias" => {
                &["ffn_gate_inp_shexp.bias"]
            }
            // Gemma-4 PLE per-layer
            "per_layer_input_gate.weight" => &["inp_gate.weight"],
            "per_layer_projection.weight" => &["proj.weight"],
            "post_per_layer_input_norm.weight" => &["post_norm.weight"],
            // Qwen3.5 / Qwen4 GDN Linear Attention
            "linear_attn.in_proj_qkv.weight" => &["attn_qkv.weight"],
            "linear_attn.in_proj_z.weight" => &["attn_gate.weight"],
            "linear_attn.in_proj_a.weight" => &["ssm_alpha.weight"],
            "linear_attn.in_proj_b.weight" => &["ssm_beta.weight"],
            "linear_attn.out_proj.weight" => &["ssm_out.weight"],
            "linear_attn.conv1d.weight" => &["ssm_conv1d.weight"],
            "linear_attn.A_log" => &["ssm_a"],
            "linear_attn.dt_bias" => &["ssm_dt.bias"],
            "linear_attn.norm.weight" => &["ssm_norm.weight"],
            // Qwen4 qwen4exp Hyper-Connections, QSA Indexer, and PLE
            "attn_hyper_connection.hc_norm.weight" => &["attn_hc_norm.weight", "attn_hc_norm"],
            "attn_hyper_connection.input_mix_weight_down.weight" => {
                &["attn_hc_down.weight", "attn_hc_down"]
            }
            "attn_hyper_connection.input_mix_weight_up.weight" => {
                &["attn_hc_up.weight", "attn_hc_up"]
            }
            "attn_hyper_connection.block_inject_weight.weight" => {
                &["attn_hc_inject.weight", "attn_hc_inject"]
            }
            "mlp_hyper_connection.hc_norm.weight" => {
                &["mlp_hc_norm.weight", "mlp_hc_norm", "ffn_hc_norm.weight", "ffn_hc_norm"]
            }
            "mlp_hyper_connection.input_mix_weight_down.weight" => &[
                "mlp_hc_down.weight",
                "mlp_hc_down",
                "ffn_hc_down.weight",
                "ffn_hc_down",
            ],
            "mlp_hyper_connection.input_mix_weight_up.weight" => &[
                "mlp_hc_up.weight",
                "mlp_hc_up",
                "ffn_hc_up.weight",
                "ffn_hc_up",
            ],
            "mlp_hyper_connection.block_inject_weight.weight" => &[
                "mlp_hc_inject.weight",
                "mlp_hc_inject",
                "ffn_hc_inject.weight",
                "ffn_hc_inject",
            ],
            "self_attn.indexer.q_proj.weight"
            | "indexer.q_proj.weight"
            | "linear_attn.indexer.q_proj.weight"
            | "self_attn.indexer.q_proj"
            | "indexer.q_proj"
            | "linear_attn.indexer.q_proj" => &["indexer.q_proj.weight", "indexer.q_proj"],
            "self_attn.indexer.k_proj.weight"
            | "indexer.k_proj.weight"
            | "linear_attn.indexer.k_proj.weight"
            | "self_attn.indexer.k_proj"
            | "indexer.k_proj"
            | "linear_attn.indexer.k_proj" => &["indexer.k_proj.weight", "indexer.k_proj"],
            "self_attn.indexer.q_norm.weight"
            | "indexer.q_norm.weight"
            | "linear_attn.indexer.q_norm.weight"
            | "self_attn.indexer.q_norm"
            | "indexer.q_norm"
            | "linear_attn.indexer.q_norm" => &["indexer.q_norm.weight", "indexer.q_norm"],
            "self_attn.indexer.k_norm.weight"
            | "indexer.k_norm.weight"
            | "linear_attn.indexer.k_norm.weight"
            | "self_attn.indexer.k_norm"
            | "indexer.k_norm"
            | "linear_attn.indexer.k_norm" => &["indexer.k_norm.weight", "indexer.k_norm"],
            "self_attn.indexer.k_norm.bias"
            | "indexer.k_norm.bias"
            | "linear_attn.indexer.k_norm.bias" => &["indexer.k_norm.bias"],
            "self_attn.indexer.weights_proj.weight"
            | "indexer.weights_proj.weight"
            | "linear_attn.indexer.weights_proj.weight"
            | "self_attn.indexer.weights_proj"
            | "indexer.weights_proj"
            | "linear_attn.indexer.weights_proj" => {
                &["indexer.weights_proj.weight", "indexer.weights_proj"]
            }
            "self_attn.indexer.wq_b.weight"
            | "indexer.wq_b.weight"
            | "self_attn.indexer.wq_b"
            | "indexer.wq_b" => &["indexer.wq_b.weight", "indexer.wq_b"],
            "self_attn.indexer.wk.weight"
            | "indexer.wk.weight"
            | "self_attn.indexer.wk"
            | "indexer.wk" => &["indexer.wk.weight", "indexer.wk"],
            "ple.key_proj.weight" | "ple.key_proj" => {
                &["ple.key_proj.weight", "ple.key_proj", "ple_key.weight", "ple_key"]
            }
            "ple.value_proj.weight" | "ple.value_proj" => {
                &["ple.value_proj.weight", "ple.value_proj", "ple_value.weight", "ple_value"]
            }
            "ple.norm_key.weight" | "ple.norm_key" => &[
                "ple.norm_key.weight",
                "ple.norm_key",
                "ple_key_norm.weight",
                "ple_key_norm",
            ],
            "ple.norm_query.weight" | "ple.norm_query" => &[
                "ple.norm_query.weight",
                "ple.norm_query",
                "ple_query_norm.weight",
                "ple_query_norm",
            ],
            "ple.norm_conv.weight" | "ple.norm_conv" => &[
                "ple.norm_conv.weight",
                "ple.norm_conv",
                "ple_conv_norm.weight",
                "ple_conv_norm",
            ],
            "ple.conv1d.weight" | "ple.conv1d" => &[
                "ple.conv1d.weight",
                "ple.conv1d",
                "ple_conv1d.weight",
                "ple_conv1d",
            ],
            // Mamba-2 SSM (`mixer.*` / `mamba.*`)
            "mixer.in_proj.weight" | "mamba.in_proj.weight" => &["ssm_in.weight"],
            "mixer.in_proj.bias" | "mamba.in_proj.bias" => &["ssm_in.bias"],
            "mixer.conv1d.weight" | "mamba.conv1d.weight" => &["ssm_conv1d.weight"],
            "mixer.conv1d.bias" | "mamba.conv1d.bias" => &["ssm_conv1d.bias"],
            "mixer.dt_bias" | "mamba.dt_bias" => &["ssm_dt.bias", "ssm_dt"],
            "mixer.dt_proj.weight" | "mamba.dt_proj.weight" => &["ssm_dt.weight"],
            "mixer.A_log" | "mamba.A_log" => &["ssm_a", "ssm_a.weight"],
            "mixer.D" | "mamba.D" => &["ssm_d", "ssm_d.weight"],
            "mixer.out_proj.weight" | "mamba.out_proj.weight" => &["ssm_out.weight"],
            "mixer.out_proj.bias" | "mamba.out_proj.bias" => &["ssm_out.bias"],
            "mixer.norm.weight" | "mamba.norm.weight" => &["ssm_norm.weight"],
            _ => &[],
        };
        for cand in mapped {
            out.push(format!("blk.{idx_str}.{cand}"));
        }
        if let Some(sub) = suffix
            .strip_prefix("ple.ple_embedding.")
            .or_else(|| suffix.strip_prefix("ple_embedding."))
        {
            out.push(format!("blk.{idx_str}.ple.ple_embedding.{sub}"));
            out.push(format!("blk.{idx_str}.ple_embedding.{sub}"));
        }
    }

    out
}

/// Translates a GGUF tensor name back into canonical HuggingFace style when known.
pub(crate) fn gguf_to_hf_canonical(gguf_name: &str) -> String {
    match gguf_name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_owned(),
        "position_embd.weight" => return "embeddings.position_embeddings.weight".to_owned(),
        "token_types.weight" => return "embeddings.token_type_embeddings.weight".to_owned(),
        "token_embd_norm.weight" => return "embeddings.LayerNorm.weight".to_owned(),
        "token_embd_norm.bias" => return "embeddings.LayerNorm.bias".to_owned(),
        "pooler.dense.weight" => return "pooler.dense.weight".to_owned(),
        "pooler.dense.bias" => return "pooler.dense.bias".to_owned(),
        "output_norm.weight" => return "model.norm.weight".to_owned(),
        "output.weight" => return "lm_head.weight".to_owned(),
        "output_hc_norm.weight" | "output_hc_norm" => {
            return "model.hyper_connection_mixer.hc_norm.weight".to_owned();
        }
        "output_hc_down.weight" | "output_hc_down" => {
            return "model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned();
        }
        "output_hc_up.weight" | "output_hc_up" => {
            return "model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned();
        }
        _ => {}
    }
    if let Some(rest) = gguf_name.strip_prefix("blk.")
        && let Some((idx_str, suffix)) = rest.split_once('.')
    {
        match suffix {
            "attn_output_norm.weight" => {
                return format!("encoder.layer.{idx_str}.attention.output.LayerNorm.weight");
            }
            "attn_output_norm.bias" => {
                return format!("encoder.layer.{idx_str}.attention.output.LayerNorm.bias");
            }
            "layer_output_norm.weight" => {
                return format!("encoder.layer.{idx_str}.output.LayerNorm.weight");
            }
            "layer_output_norm.bias" => {
                return format!("encoder.layer.{idx_str}.output.LayerNorm.bias");
            }
            _ => {}
        }
        if let Some(sub) = suffix
            .strip_prefix("ple.ple_embedding.")
            .or_else(|| suffix.strip_prefix("ple_embedding."))
        {
            return format!("model.layers.{idx_str}.ple.ple_embedding.{sub}");
        }
        let hf_suffix = match suffix {
            "attn_norm.weight" => Some("input_layernorm.weight"),
            "attn_qkv.weight" => Some("self_attn.qkv_proj.weight"),
            "attn_qkv.bias" => Some("self_attn.qkv_proj.bias"),
            "attn_q.weight" => Some("self_attn.q_proj.weight"),
            "attn_q.bias" => Some("self_attn.q_proj.bias"),
            "attn_k.weight" => Some("self_attn.k_proj.weight"),
            "attn_k.bias" => Some("self_attn.k_proj.bias"),
            "attn_v.weight" => Some("self_attn.v_proj.weight"),
            "attn_v.bias" => Some("self_attn.v_proj.bias"),
            "attn_output.weight" => Some("self_attn.o_proj.weight"),
            "attn_output.bias" => Some("self_attn.o_proj.bias"),
            "attn_q_norm.weight" => Some("self_attn.q_norm.weight"),
            "attn_k_norm.weight" => Some("self_attn.k_norm.weight"),
            "attn_kv_a_mqa.weight" => Some("self_attn.kv_a_proj_with_mqa.weight"),
            "attn_kv_a_mqa.bias" => Some("self_attn.kv_a_proj_with_mqa.bias"),
            "attn_kv_b.weight" => Some("self_attn.kv_b_proj.weight"),
            "attn_kv_b.bias" => Some("self_attn.kv_b_proj.bias"),
            "attn_q_a.weight" => Some("self_attn.q_a_proj.weight"),
            "attn_q_a.bias" => Some("self_attn.q_a_proj.bias"),
            "attn_q_b.weight" => Some("self_attn.q_b_proj.weight"),
            "attn_q_b.bias" => Some("self_attn.q_b_proj.bias"),
            "attn_q_a_norm.weight" => Some("self_attn.q_a_layernorm.weight"),
            "attn_kv_a_norm.weight" => Some("self_attn.kv_a_layernorm.weight"),
            "attn_sinks.weight" | "attn_sinks" => Some("self_attn.sinks"),
            "attn_hc_norm.weight" | "attn_hc_norm" => Some("attn_hyper_connection.hc_norm.weight"),
            "attn_hc_down.weight" | "attn_hc_down" => {
                Some("attn_hyper_connection.input_mix_weight_down.weight")
            }
            "attn_hc_up.weight" | "attn_hc_up" => {
                Some("attn_hyper_connection.input_mix_weight_up.weight")
            }
            "attn_hc_inject.weight" | "attn_hc_inject" => {
                Some("attn_hyper_connection.block_inject_weight.weight")
            }
            "mlp_hc_norm.weight" | "mlp_hc_norm" | "ffn_hc_norm.weight" | "ffn_hc_norm" => {
                Some("mlp_hyper_connection.hc_norm.weight")
            }
            "mlp_hc_down.weight" | "mlp_hc_down" | "ffn_hc_down.weight" | "ffn_hc_down" => {
                Some("mlp_hyper_connection.input_mix_weight_down.weight")
            }
            "mlp_hc_up.weight" | "mlp_hc_up" | "ffn_hc_up.weight" | "ffn_hc_up" => {
                Some("mlp_hyper_connection.input_mix_weight_up.weight")
            }
            "mlp_hc_inject.weight"
            | "mlp_hc_inject"
            | "ffn_hc_inject.weight"
            | "ffn_hc_inject" => Some("mlp_hyper_connection.block_inject_weight.weight"),
            "indexer.q_proj.weight" | "indexer.q_proj" => Some("self_attn.indexer.q_proj.weight"),
            "indexer.k_proj.weight" | "indexer.k_proj" => Some("self_attn.indexer.k_proj.weight"),
            "indexer.q_norm.weight" | "indexer.q_norm" => Some("self_attn.indexer.q_norm.weight"),
            "indexer.k_norm.weight" | "indexer.k_norm" => Some("self_attn.indexer.k_norm.weight"),
            "indexer.k_norm.bias" => Some("self_attn.indexer.k_norm.bias"),
            "indexer.weights_proj.weight" | "indexer.weights_proj" => {
                Some("self_attn.indexer.weights_proj.weight")
            }
            "indexer.wq_b.weight" | "indexer.wq_b" => Some("self_attn.indexer.wq_b.weight"),
            "indexer.wk.weight" | "indexer.wk" => Some("self_attn.indexer.wk.weight"),
            "ple.key_proj.weight" | "ple.key_proj" | "ple_key.weight" | "ple_key" => {
                Some("ple.key_proj.weight")
            }
            "ple.value_proj.weight" | "ple.value_proj" | "ple_value.weight" | "ple_value" => {
                Some("ple.value_proj.weight")
            }
            "ple.norm_key.weight" | "ple.norm_key" | "ple_key_norm.weight" | "ple_key_norm" => {
                Some("ple.norm_key.weight")
            }
            "ple.norm_query.weight"
            | "ple.norm_query"
            | "ple_query_norm.weight"
            | "ple_query_norm" => Some("ple.norm_query.weight"),
            "ple.norm_conv.weight" | "ple.norm_conv" | "ple_conv_norm.weight" | "ple_conv_norm" => {
                Some("ple.norm_conv.weight")
            }
            "ple.conv1d.weight" | "ple.conv1d" | "ple_conv1d.weight" | "ple_conv1d" => {
                Some("ple.conv1d.weight")
            }
            "ssm_in.weight" => Some("mixer.in_proj.weight"),
            "ssm_in.bias" => Some("mixer.in_proj.bias"),
            "ssm_conv1d.weight" => Some("mixer.conv1d.weight"),
            "ssm_conv1d.bias" => Some("mixer.conv1d.bias"),
            "ssm_dt.bias" | "ssm_dt" => Some("mixer.dt_bias"),
            "ssm_dt.weight" => Some("mixer.dt_proj.weight"),
            "ssm_a" | "ssm_a.weight" => Some("mixer.A_log"),
            "ssm_d" | "ssm_d.weight" => Some("mixer.D"),
            "ssm_out.weight" => Some("mixer.out_proj.weight"),
            "ssm_out.bias" => Some("mixer.out_proj.bias"),
            "ssm_norm.weight" => Some("mixer.norm.weight"),
            "ssm_alpha.weight" => Some("linear_attn.in_proj_a.weight"),
            "ssm_beta.weight" => Some("linear_attn.in_proj_b.weight"),
            "ffn_norm.weight" => Some("post_attention_layernorm.weight"),
            "ffn_gate.weight" => Some("mlp.gate_proj.weight"),
            "ffn_up.weight" => Some("mlp.up_proj.weight"),
            "ffn_down.weight" => Some("mlp.down_proj.weight"),
            "ffn_gate_up.weight" => Some("mlp.gate_up_proj.weight"),
            "ffn_gate_inp.weight" => Some("mlp.gate.weight"),
            "ffn_gate_inp.bias" => Some("mlp.gate.bias"),
            "ffn_exp_probs_b.bias"
            | "exp_probs_b.bias"
            | "exp_probs_b"
            | "ffn_exp_probs_b" => Some("mlp.gate.e_score_correction_bias"),
            "ffn_gate_up_exps.weight" => Some("mlp.experts.gate_up_proj"),
            "ffn_gate_exps.weight" => Some("mlp.experts.gate_proj"),
            "ffn_gate_exps.bias" => Some("mlp.experts.gate_proj.bias"),
            "ffn_up_exps.weight" => Some("mlp.experts.up_proj"),
            "ffn_up_exps.bias" => Some("mlp.experts.up_proj.bias"),
            "ffn_down_exps.weight" => Some("mlp.experts.down_proj"),
            "ffn_down_exps.bias" => Some("mlp.experts.down_proj.bias"),
            "ffn_gate_shexp.weight" => Some("mlp.shared_expert.gate_proj.weight"),
            "ffn_up_shexp.weight" => Some("mlp.shared_expert.up_proj.weight"),
            "ffn_down_shexp.weight" => Some("mlp.shared_expert.down_proj.weight"),
            "ffn_gate_inp_shexp.weight" => Some("mlp.shared_expert_gate.weight"),
            "ffn_gate_inp_shexp.bias" => Some("mlp.shared_expert_gate.bias"),
            _ => None,
        };
        if let Some(s) = hf_suffix {
            return format!("model.layers.{idx_str}.{s}");
        }
    }
    gguf_name.to_owned()
}

#[cfg(test)]
mod tests {
    use super::{gguf_to_hf_canonical, hf_to_gguf_candidates};

    #[test]
    fn moe_router_bias_and_shared_expert_gate_map_bidirectionally() {
        assert_eq!(
            gguf_to_hf_canonical("blk.3.ffn_gate_inp.bias"),
            "model.layers.3.mlp.gate.bias"
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.3.exp_probs_b.bias"),
            "model.layers.3.mlp.gate.e_score_correction_bias"
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.3.exp_probs_b"),
            "model.layers.3.mlp.gate.e_score_correction_bias"
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.3.ffn_exp_probs_b.bias"),
            "model.layers.3.mlp.gate.e_score_correction_bias"
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.3.ffn_gate_inp_shexp.weight"),
            "model.layers.3.mlp.shared_expert_gate.weight"
        );

        let bias_cands = hf_to_gguf_candidates("model.layers.3.mlp.gate.bias");
        assert!(bias_cands.contains(&"blk.3.ffn_gate_inp.bias".to_owned()));
        let e_cands = hf_to_gguf_candidates("model.layers.3.mlp.gate.e_score_correction_bias");
        assert!(e_cands.contains(&"blk.3.exp_probs_b.bias".to_owned()));
        assert!(e_cands.contains(&"blk.3.exp_probs_b".to_owned()));
        assert!(e_cands.contains(&"blk.3.ffn_exp_probs_b.bias".to_owned()));
        let sh_cands = hf_to_gguf_candidates("model.layers.3.mlp.shared_expert_gate.weight");
        assert!(sh_cands.contains(&"blk.3.ffn_gate_inp_shexp.weight".to_owned()));
    }

    #[test]
    fn phase2c_qwen4_mla_sink_and_mamba2_tensors_map_bidirectionally() {
        // qwen4exp HC + indexer + output_hc
        assert_eq!(
            gguf_to_hf_canonical("output_hc_norm.weight"),
            "model.hyper_connection_mixer.hc_norm.weight"
        );
        assert_eq!(
            gguf_to_hf_canonical("output_hc_down.weight"),
            "model.hyper_connection_mixer.input_mix_weight_down.weight"
        );
        assert_eq!(
            gguf_to_hf_canonical("output_hc_up.weight"),
            "model.hyper_connection_mixer.input_mix_weight_up.weight"
        );
        assert!(
            hf_to_gguf_candidates("model.language_model.hyper_connection_mixer.hc_norm.weight")
                .contains(&"output_hc_norm.weight".to_owned())
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.2.attn_hc_norm.weight"),
            "model.layers.2.attn_hyper_connection.hc_norm.weight"
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.2.mlp_hc_inject.weight"),
            "model.layers.2.mlp_hyper_connection.block_inject_weight.weight"
        );
        assert_eq!(
            gguf_to_hf_canonical("blk.7.indexer.q_proj.weight"),
            "model.layers.7.self_attn.indexer.q_proj.weight"
        );
        assert!(
            hf_to_gguf_candidates("model.language_model.layers.7.self_attn.indexer.k_norm.weight")
                .contains(&"blk.7.indexer.k_norm.weight".to_owned())
        );

        // DeepSeek MLA
        for (gguf, hf) in [
            ("blk.1.attn_kv_a_mqa.weight", "model.layers.1.self_attn.kv_a_proj_with_mqa.weight"),
            ("blk.1.attn_kv_b.weight", "model.layers.1.self_attn.kv_b_proj.weight"),
            ("blk.1.attn_q_a.weight", "model.layers.1.self_attn.q_a_proj.weight"),
            ("blk.1.attn_q_b.weight", "model.layers.1.self_attn.q_b_proj.weight"),
            ("blk.1.attn_q_a_norm.weight", "model.layers.1.self_attn.q_a_layernorm.weight"),
            ("blk.1.attn_kv_a_norm.weight", "model.layers.1.self_attn.kv_a_layernorm.weight"),
        ] {
            assert_eq!(gguf_to_hf_canonical(gguf), hf);
            assert!(hf_to_gguf_candidates(hf).contains(&gguf.to_owned()));
        }

        // Attention Sink
        assert_eq!(
            gguf_to_hf_canonical("blk.0.attn_sinks.weight"),
            "model.layers.0.self_attn.sinks"
        );
        assert!(
            hf_to_gguf_candidates("model.layers.0.self_attn.sinks")
                .contains(&"blk.0.attn_sinks.weight".to_owned())
        );

        // Mamba-2 SSM (`backbone.layers.*` and `model.layers.*.mamba.*`)
        for (gguf, hf, alt_hf) in [
            ("blk.4.ssm_in.weight", "model.layers.4.mixer.in_proj.weight", "backbone.layers.4.mixer.in_proj.weight"),
            ("blk.4.ssm_conv1d.weight", "model.layers.4.mixer.conv1d.weight", "model.layers.4.mamba.conv1d.weight"),
            ("blk.4.ssm_dt.bias", "model.layers.4.mixer.dt_bias", "backbone.layers.4.mixer.dt_bias"),
            ("blk.4.ssm_a", "model.layers.4.mixer.A_log", "backbone.layers.4.mixer.A_log"),
            ("blk.4.ssm_d", "model.layers.4.mixer.D", "model.layers.4.mamba.D"),
            ("blk.4.ssm_out.weight", "model.layers.4.mixer.out_proj.weight", "backbone.layers.4.mixer.out_proj.weight"),
            ("blk.4.ssm_norm.weight", "model.layers.4.mixer.norm.weight", "model.layers.4.mamba.norm.weight"),
        ] {
            assert_eq!(gguf_to_hf_canonical(gguf), hf);
            assert!(hf_to_gguf_candidates(hf).contains(&gguf.to_owned()));
            assert!(hf_to_gguf_candidates(alt_hf).contains(&gguf.to_owned()));
        }
    }

    #[test]
    fn bert_roberta_xlmr_bge_tensors_map_bidirectionally() {
        for hf in [
            "bert.embeddings.word_embeddings.weight",
            "roberta.embeddings.word_embeddings.weight",
            "embeddings.word_embeddings.weight",
        ] {
            assert!(hf_to_gguf_candidates(hf).contains(&"token_embd.weight".to_owned()));
        }
        for (gguf, hf) in [
            ("position_embd.weight", "embeddings.position_embeddings.weight"),
            ("token_types.weight", "embeddings.token_type_embeddings.weight"),
            ("token_embd_norm.weight", "embeddings.LayerNorm.weight"),
            ("token_embd_norm.bias", "embeddings.LayerNorm.bias"),
            ("pooler.dense.weight", "pooler.dense.weight"),
            ("pooler.dense.bias", "pooler.dense.bias"),
            ("blk.2.attn_output_norm.weight", "encoder.layer.2.attention.output.LayerNorm.weight"),
            ("blk.2.attn_output_norm.bias", "encoder.layer.2.attention.output.LayerNorm.bias"),
            ("blk.2.layer_output_norm.weight", "encoder.layer.2.output.LayerNorm.weight"),
            ("blk.2.layer_output_norm.bias", "encoder.layer.2.output.LayerNorm.bias"),
        ] {
            assert_eq!(gguf_to_hf_canonical(gguf), hf);
            assert!(hf_to_gguf_candidates(hf).contains(&gguf.to_owned()));
            assert!(hf_to_gguf_candidates(&format!("bert.{hf}")).contains(&gguf.to_owned()));
            assert!(hf_to_gguf_candidates(&format!("roberta.{hf}")).contains(&gguf.to_owned()));
        }
        for (hf_suf, gguf_suf) in [
            ("attention.self.query.weight", "attn_q.weight"),
            ("attention.self.query.bias", "attn_q.bias"),
            ("attention.self.key.weight", "attn_k.weight"),
            ("attention.self.key.bias", "attn_k.bias"),
            ("attention.self.value.weight", "attn_v.weight"),
            ("attention.self.value.bias", "attn_v.bias"),
            ("attention.self.qkv.weight", "attn_qkv.weight"),
            ("attention.output.dense.weight", "attn_output.weight"),
            ("attention.output.dense.bias", "attn_output.bias"),
            ("intermediate.dense.weight", "ffn_up.weight"),
            ("intermediate.dense.bias", "ffn_up.bias"),
            ("output.dense.weight", "ffn_down.weight"),
            ("output.dense.bias", "ffn_down.bias"),
        ] {
            let full = format!("roberta.encoder.layer.5.{hf_suf}");
            assert!(hf_to_gguf_candidates(&full).contains(&format!("blk.5.{gguf_suf}")));
        }
    }

    #[test]
    fn gemma4_vision_std_bias_and_scale_map_from_hf_to_gguf() {
        for (hf, gguf) in [
            ("model.vision_tower.std_bias", "v.std_bias"),
            ("vision_tower.std_bias", "v.std_bias"),
            ("model.vision_tower.std_scale", "v.std_scale"),
            ("vision_tower.std_scale", "v.std_scale"),
        ] {
            assert!(
                hf_to_gguf_candidates(hf).contains(&gguf.to_owned()),
                "expected '{hf}' to map to '{gguf}'"
            );
        }
    }

    #[test]
    fn qwen4_ple_and_suffixless_hc_indexer_map_bidirectionally() {
        for (gguf, hf) in [
            ("blk.1.ple.key_proj.weight", "model.layers.1.ple.key_proj.weight"),
            ("blk.1.ple_key.weight", "model.layers.1.ple.key_proj.weight"),
            ("blk.1.ple_key", "model.layers.1.ple.key_proj.weight"),
            ("blk.1.ple_value.weight", "model.layers.1.ple.value_proj.weight"),
            ("blk.1.ple_key_norm", "model.layers.1.ple.norm_key.weight"),
            ("blk.1.ple_query_norm.weight", "model.layers.1.ple.norm_query.weight"),
            ("blk.1.ple_conv_norm", "model.layers.1.ple.norm_conv.weight"),
            ("blk.1.ple_conv1d.weight", "model.layers.1.ple.conv1d.weight"),
            (
                "blk.1.ple.ple_embedding.ngram_embedding.weight",
                "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
            ),
            (
                "blk.1.ple_embedding.layer_multipliers",
                "model.layers.1.ple.ple_embedding.layer_multipliers",
            ),
            ("blk.2.attn_hc_norm", "model.layers.2.attn_hyper_connection.hc_norm.weight"),
            ("blk.2.ffn_hc_norm", "model.layers.2.mlp_hyper_connection.hc_norm.weight"),
            ("blk.4.indexer.q_proj", "model.layers.4.self_attn.indexer.q_proj.weight"),
        ] {
            assert_eq!(gguf_to_hf_canonical(gguf), hf);
            assert!(
                hf_to_gguf_candidates(hf).contains(&gguf.to_owned()),
                "expected '{hf}' candidates to contain '{gguf}'"
            );
        }
    }
}
