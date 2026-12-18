//! Phase 2B Wave 4 E2E Verification Gates (`Prism-SpecOffload`):
//! - Gate 1 (`spec_offload_gate1_greedy_token_for_token_identical`):
//!   End-to-end Greedy (`temperature = 0`) speculative decode produces 100% token-for-token
//!   identical sequences vs baseline 1-token decoding across CPU, Auto (Metal/CUDA), MoE
//!   (`HotSubsetSelfDraft`), and native Qwen4 MTP (`NativeMtp`).
//! - Gate 2 (`spec_offload_gate2_stochastic_distribution_mathematically_equivalent`):
//!   Seeded Monte Carlo (`>= 4000` trials) across skewed & flat target vs biased draft
//!   distributions (plus `llguidance` mask) proving Total Variation distance `TV < 0.03`.
//! - Gate 3 (`spec_offload_gate3_gdn_swa_recurrent_state_rollback_exact`):
//!   Forced mid-sequence draft rejection on hybrid GDN + SWA models proving bit-identical
//!   `ShadowSlot` rollback of KV, SWA ring buffers, and GDN recurrent states with zero drift.
//! - Gate 4 (`spec_offload_batch_invariance_m1_to_8_and_expert_union_savings`):
//!   `M = 1..=8` row-level batch invariance (`max_abs_diff < 1e-3`) on CPU & Auto/Metal,
//!   Eagle-3 `TreeVerifyMask` sibling isolation, `deduplicate_expert_union` + `TieredExpertPool`
//!   cold-read reduction (`>= 2.0x` on Zipf/skewed routing), `TelemetrySnapshot`,
//!   `DecodeFloorReport`, and scheduler budget auto-tuning.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use prism_engine::placement::config::ModelArchConfig;
use prism_engine::placement::{PlacementTier, solve_placement};
use prism_engine::loader::prism_pack::{PrismV3ExpertBlobInput, write_prism_v3_with_experts};
use prism_engine::scheduler::expert_cache::{NvmeExpertBacking, TieredExpertPool};
use prism_engine::scheduler::radix::RadixPrefixCache;
use prism_engine::scheduler::{
    PromptLookupSpeculator, SpeculativeBudgetConfig, SpeculativeStepBudgetController,
};
use prism_engine::scheduler::telemetry::{TelemetryCollector, global_telemetry};
use prism_engine::runtime::causal_lm::{
    CausalLmModel, DeviceSamplingPlan, DraftDistribution, Eagle3TreeProposal, GenerateChatRequest,
    HotSubsetDraftParams, SamplingParams, SpecDraftSource, SpecOffloadConfig,
    compute_sampling_distribution, deduplicate_expert_union, resolve_expert_union_tiered,
    speculative_verify_and_sample, verify_eagle3_tree_on_model,
    verify_row_level_batch_invariance,
};
use prism_engine::runtime::mla::TreeVerifyMask;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_hal::{AsyncStorageEngine, DecodeFloorReport, HalDevice};
use prism_protocol::{
    AccelBackend, EngineSubmitEnvelope, HardwareConfig, ModelSpec, QuantizationMode,
};

fn write_safetensors(
    path: &Path,
    tensors: &[(&str, Vec<usize>, Vec<f32>)],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in tensors {
        let start = payload.len() as u64;
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len() as u64;
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
        entry.insert(
            "shape".to_owned(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![start.into(), end.into()]),
        );
        header.insert((*name).to_owned(), serde_json::Value::Object(entry));
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31) % 23) as f32 - 11.0) * scale)
        .collect()
}

fn write_test_tokenizer(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "n": 11, " ": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    Ok(())
}

fn build_dense_qwen3_fixture(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    build_qwen3_fixture_with_swa(dir, None)
}

fn build_qwen3_fixture_with_swa(
    dir: &Path,
    sliding_window: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let swa_json = match sliding_window {
        Some(w) => format!(
            r#",
        "sliding_window": {w},
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_local_base_freq": 10000.0"#
        ),
        None => String::new(),
    };
    let cfg = format!(
        r#"{{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15{swa_json}
    }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    write_test_tokenizer(dir)?;

    let mut embed = make_f32(16 * 64, 1, 0.03);
    // Keep special-token LM-head projections weak so synthetic tests decode full sequences cleanly.
    embed[14 * 64..16 * 64].iter_mut().for_each(|v| *v *= 0.02);
    let ones_64 = vec![1.0f32; 64];
    let ones_16 = vec![1.0f32; 16];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, 64], embed),
        ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![64], ones_64.clone()));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![64, 64], make_f32(64 * 64, 10 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![32, 64], make_f32(32 * 64, 12 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![32, 64], make_f32(32 * 64, 14 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![64, 64], make_f32(64 * 64, 16 + l, 0.02)));
        tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![16], ones_16.clone()));
        tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![16], ones_16.clone()));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], ones_64.clone()));
        tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![128, 64], make_f32(128 * 64, 18 + l, 0.02)));
        tensors.push((format!("{p}.mlp.up_proj.weight"), vec![128, 64], make_f32(128 * 64, 20 + l, 0.02)));
        tensors.push((format!("{p}.mlp.down_proj.weight"), vec![64, 128], make_f32(64 * 128, 22 + l, 0.02)));
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> =
        tensors.iter().map(|(n, s, d)| (n.as_str(), s.clone(), d.clone())).collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)
}

fn build_moe_fixture(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = r#"{
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 32,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_test_tokenizer(dir)?;

    let mut embed = make_f32(16 * 32, 3, 0.04);
    embed[14 * 32..16 * 32].iter_mut().for_each(|v| *v *= 0.02);
    let ones_32 = vec![1.0f32; 32];
    let ones_8 = vec![1.0f32; 8];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, 32], embed),
        ("model.norm.weight".to_owned(), vec![32], ones_32.clone()),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![32], ones_32.clone()));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![32, 32], make_f32(32 * 32, 10 + l, 0.03)));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![16, 32], make_f32(16 * 32, 12 + l, 0.03)));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![16, 32], make_f32(16 * 32, 14 + l, 0.03)));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![32, 32], make_f32(32 * 32, 16 + l, 0.03)));
        tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![8], ones_8.clone()));
        tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![8], ones_8.clone()));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![32], ones_32.clone()));
        tensors.push((format!("{p}.mlp.gate.weight"), vec![8, 32], make_f32(8 * 32, 20 + l, 0.05)));
        for e in 0..8 {
            tensors.push((format!("{p}.mlp.experts.{e}.gate_proj.weight"), vec![32, 32], make_f32(32 * 32, 30 + l * 16 + e, 0.02)));
            tensors.push((format!("{p}.mlp.experts.{e}.up_proj.weight"), vec![32, 32], make_f32(32 * 32, 60 + l * 16 + e, 0.02)));
            tensors.push((format!("{p}.mlp.experts.{e}.down_proj.weight"), vec![32, 32], make_f32(32 * 32, 90 + l * 16 + e, 0.02)));
        }
        tensors.push((format!("{p}.mlp.shared_expert.gate_proj.weight"), vec![32, 32], make_f32(32 * 32, 120 + l, 0.02)));
        tensors.push((format!("{p}.mlp.shared_expert.up_proj.weight"), vec![32, 32], make_f32(32 * 32, 130 + l, 0.02)));
        tensors.push((format!("{p}.mlp.shared_expert.down_proj.weight"), vec![32, 32], make_f32(32 * 32, 140 + l, 0.02)));
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> =
        tensors.iter().map(|(n, s, d)| (n.as_str(), s.clone(), d.clone())).collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)
}

fn build_qwen4_mtp_fixture(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = r#"{
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 16,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "hc_count": 2,
        "hc_lowrank": 4,
        "layer_types": ["full_attention"],
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    write_test_tokenizer(dir)?;

    let h = 16usize;
    let hc = 2usize;
    let hc_h = hc * h;
    let low = 4usize;
    let zeros_hc_h = vec![0.0f32; hc_h];
    let zeros_h = vec![0.0f32; h];
    let eye_h = make_f32(h * h, 5, 0.04);

    let mut embed = make_f32(16 * h, 1, 0.05);
    embed[14 * h..16 * h].iter_mut().for_each(|v| *v *= 0.02);
    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, h], embed),
        ("model.layers.0.attn_hyper_connection.hc_norm.weight".to_owned(), vec![hc_h], zeros_hc_h.clone()),
        ("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight".to_owned(), vec![low, hc_h], make_f32(low * hc_h, 2, 0.03)),
        ("model.layers.0.attn_hyper_connection.input_mix_weight_up.weight".to_owned(), vec![hc_h, low], make_f32(hc_h * low, 3, 0.03)),
        ("model.layers.0.attn_hyper_connection.block_inject_weight.weight".to_owned(), vec![hc, hc_h], make_f32(hc * hc_h, 4, 0.03)),
        ("model.layers.0.mlp_hyper_connection.hc_norm.weight".to_owned(), vec![hc_h], zeros_hc_h.clone()),
        ("model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight".to_owned(), vec![low, hc_h], make_f32(low * hc_h, 6, 0.03)),
        ("model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight".to_owned(), vec![hc_h, low], make_f32(hc_h * low, 7, 0.03)),
        ("model.layers.0.mlp_hyper_connection.block_inject_weight.weight".to_owned(), vec![hc, hc_h], make_f32(hc * hc_h, 8, 0.03)),
        ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![2 * h, h], make_f32(2 * h * h, 5, 0.04)),
        ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![8, h], make_f32(8 * h, 9, 0.03)),
        ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![8, h], make_f32(8 * h, 10, 0.03)),
        ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![h, h], eye_h.clone()),
        ("model.layers.0.mlp.gate.weight".to_owned(), vec![4, h], make_f32(4 * h, 11, 0.05)),
        ("model.layers.0.mlp.experts.gate_up_proj".to_owned(), vec![4, 32, h], make_f32(4 * 32 * h, 12, 0.02)),
        ("model.layers.0.mlp.experts.down_proj".to_owned(), vec![4, h, 16], make_f32(4 * h * 16, 13, 0.02)),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight".to_owned(), vec![h, h], eye_h.clone()),
        ("model.layers.0.mlp.shared_expert.up_proj.weight".to_owned(), vec![h, h], eye_h.clone()),
        ("model.layers.0.mlp.shared_expert.down_proj.weight".to_owned(), vec![h, h], eye_h.clone()),
        ("model.hyper_connection_mixer.hc_norm.weight".to_owned(), vec![hc_h], zeros_hc_h.clone()),
        ("model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(), vec![low, hc_h], make_f32(low * hc_h, 14, 0.03)),
        ("model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(), vec![hc_h, low], make_f32(hc_h * low, 15, 0.03)),
        // Native MTP head tensors
        ("mtp.pre_fc_norm_embedding.weight".to_owned(), vec![h], zeros_h.clone()),
        ("mtp.pre_fc_norm_hidden.weight".to_owned(), vec![h], zeros_h),
        ("mtp.fc_embedding.weight".to_owned(), vec![h, h], eye_h.clone()),
        ("mtp.fc_hidden.weight".to_owned(), vec![h, h], eye_h),
        ("mtp.hyper_connection_mixer.hc_norm.weight".to_owned(), vec![hc_h], zeros_hc_h),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(), vec![low, hc_h], make_f32(low * hc_h, 16, 0.03)),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(), vec![hc_h, low], make_f32(hc_h * low, 17, 0.03)),
    ];
    let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> =
        tensors.iter().map(|(n, s, d)| (n.as_str(), s.clone(), d.clone())).collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed)
}

fn build_gdn_swa_hybrid_fixture(
    dir: &Path,
    sliding_window: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = format!(
        r#"{{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "text_config": {{
                "model_type": "qwen3_5_text",
                "vocab_size": 16,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "sliding_window": {sliding_window},
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "attn_output_gate": true,
                "hidden_act": "silu",
                "layer_types": ["linear_attention", "sliding_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 16,
                "rope_parameters": {{
                    "rope_theta": 100000.0,
                    "partial_rotary_factor": 0.5
                }}
            }}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    write_test_tokenizer(dir)?;

    let zeros_64 = vec![0.0f32; 64];
    let zeros_16 = vec![0.0f32; 16];
    let gdn_norm_ones = vec![1.0f32; 16];
    let tensors = vec![
        ("model.language_model.embed_tokens.weight", vec![16, 64], make_f32(16 * 64, 1, 0.03)),
        ("model.language_model.norm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.0.input_layernorm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", vec![128, 64], make_f32(128 * 64, 2, 0.02)),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight", vec![64, 64], make_f32(64 * 64, 3, 0.02)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", vec![4, 64], make_f32(4 * 64, 4, 0.02)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", vec![4, 64], make_f32(4 * 64, 5, 0.02)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", vec![64, 64], make_f32(64 * 64, 6, 0.02)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", vec![128, 1, 4], make_f32(128 * 4, 7, 0.05)),
        ("model.language_model.layers.0.linear_attn.A_log", vec![4], make_f32(4, 8, 0.05)),
        ("model.language_model.layers.0.linear_attn.dt_bias", vec![4], make_f32(4, 9, 0.05)),
        ("model.language_model.layers.0.linear_attn.norm.weight", vec![16], gdn_norm_ones),
        ("model.language_model.layers.0.post_attention_layernorm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.0.mlp.gate_proj.weight", vec![128, 64], make_f32(128 * 64, 10, 0.02)),
        ("model.language_model.layers.0.mlp.up_proj.weight", vec![128, 64], make_f32(128 * 64, 11, 0.02)),
        ("model.language_model.layers.0.mlp.down_proj.weight", vec![64, 128], make_f32(64 * 128, 12, 0.02)),
        ("model.language_model.layers.1.input_layernorm.weight", vec![64], zeros_64.clone()),
        ("model.language_model.layers.1.self_attn.q_proj.weight", vec![128, 64], make_f32(128 * 64, 13, 0.02)),
        ("model.language_model.layers.1.self_attn.k_proj.weight", vec![32, 64], make_f32(32 * 64, 14, 0.02)),
        ("model.language_model.layers.1.self_attn.v_proj.weight", vec![32, 64], make_f32(32 * 64, 15, 0.02)),
        ("model.language_model.layers.1.self_attn.o_proj.weight", vec![64, 64], make_f32(64 * 64, 16, 0.02)),
        ("model.language_model.layers.1.self_attn.q_norm.weight", vec![16], zeros_16.clone()),
        ("model.language_model.layers.1.self_attn.k_norm.weight", vec![16], zeros_16),
        ("model.language_model.layers.1.post_attention_layernorm.weight", vec![64], zeros_64),
        ("model.language_model.layers.1.mlp.gate_proj.weight", vec![128, 64], make_f32(128 * 64, 17, 0.02)),
        ("model.language_model.layers.1.mlp.up_proj.weight", vec![128, 64], make_f32(128 * 64, 18, 0.02)),
        ("model.language_model.layers.1.mlp.down_proj.weight", vec![64, 128], make_f32(64 * 128, 19, 0.02)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

#[test]
fn spec_offload_gate1_greedy_token_for_token_identical()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dense_dir = tmp.path().join("dense");
    std::fs::create_dir_all(&dense_dir)?;
    build_dense_qwen3_fixture(&dense_dir)?;

    // Include `\n` + every non-special vocab char so the first post-`\n` generated token always
    // triggers a genuine 2-gram PromptLookup draft, exercising speculative verify & rollback cleanly.
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world \nh \ne \nl \no \nw \nr \nd \na \ns \ni \nt \nn \n  \n\n ".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    // 1. CPU Dense (`PromptLookup` vs baseline 1-token)
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate1-cpu-dense".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let base_cpu =
        cpu_model.generate_chat_speculative(&radix, &req, &SpecOffloadConfig::disabled(), |_| {})?;
    let spec_cpu = cpu_model.generate_chat_speculative(
        &radix,
        &req,
        &SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 3),
        |_| {},
    )?;
    assert_eq!(base_cpu.generated_ids, spec_cpu.generated_ids);
    assert_eq!(base_cpu.output.text, spec_cpu.output.text);
    assert!(
        spec_cpu.spec_drafted_tokens > 0,
        "expected drafted tokens > 0, base_ids={:?}, finish={}",
        base_cpu.generated_ids,
        base_cpu.output.finish_reason
    );

    // 2. Auto (Metal/CUDA if available) Dense (`PromptLookup` vs baseline 1-token)
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "gate1-auto-dense".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    let auto_radix = RadixPrefixCache::new(auto_dev, 16, None);
    let base_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let spec_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 3),
        |_| {},
    )?;
    assert_eq!(base_auto.generated_ids, spec_auto.generated_ids);
    assert_eq!(base_auto.output.text, spec_auto.output.text);
    assert!(spec_auto.spec_drafted_tokens > 0);

    // 3. MoE `HotSubsetSelfDraft` (0-IO VRAM hot-subset drafting vs baseline 1-token)
    let moe_dir = tmp.path().join("moe");
    std::fs::create_dir_all(&moe_dir)?;
    build_moe_fixture(&moe_dir)?;
    let moe_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate1-moe".to_owned(),
        &moe_dir,
        None,
        ModelArchConfig::from_model_dir(&moe_dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    assert_eq!(
        moe_model.select_spec_draft_source(),
        SpecDraftSource::HotSubsetSelfDraft
    );
    let base_moe =
        moe_model.generate_chat_speculative(&radix, &req, &SpecOffloadConfig::disabled(), |_| {})?;
    let mut hot_cfg = SpecOffloadConfig::with_source(SpecDraftSource::HotSubsetSelfDraft, 3);
    hot_cfg.vram_hot_experts_per_layer = Some(4);
    let spec_moe = moe_model.generate_chat_speculative(&radix, &req, &hot_cfg, |_| {})?;
    assert_eq!(base_moe.generated_ids, spec_moe.generated_ids);
    assert_eq!(base_moe.output.text, spec_moe.output.text);
    assert!(spec_moe.spec_drafted_tokens > 0);

    // 4. Native Qwen4 MTP (`SpecDraftSource::NativeMtp` vs baseline 1-token)
    let mtp_dir = tmp.path().join("qwen4_mtp");
    std::fs::create_dir_all(&mtp_dir)?;
    build_qwen4_mtp_fixture(&mtp_dir)?;
    let mtp_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate1-qwen4-mtp".to_owned(),
        &mtp_dir,
        None,
        ModelArchConfig::from_model_dir(&mtp_dir)?,
        QuantizationMode::Float,
    )?;
    assert!(mtp_model.has_native_mtp());
    assert_eq!(
        mtp_model.select_spec_draft_source(),
        SpecDraftSource::NativeMtp
    );
    let base_mtp =
        mtp_model.generate_chat_speculative(&radix, &req, &SpecOffloadConfig::disabled(), |_| {})?;
    let spec_mtp = mtp_model.generate_chat_speculative(
        &radix,
        &req,
        &SpecOffloadConfig::with_source(SpecDraftSource::NativeMtp, 3),
        |_| {},
    )?;
    assert_eq!(base_mtp.generated_ids, spec_mtp.generated_ids);
    assert_eq!(base_mtp.output.text, spec_mtp.output.text);
    assert!(spec_mtp.spec_drafted_tokens > 0);

    Ok(())
}

fn draw_from_probs_seeded(probs: &[f32], rng_state: &mut u64) -> usize {
    if *rng_state == 0 {
        *rng_state = 1;
    }
    *rng_state ^= *rng_state >> 12;
    *rng_state ^= *rng_state << 25;
    *rng_state ^= *rng_state >> 27;
    let u = (((*rng_state).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
        / ((1u64 << 53) as f64);
    let mut acc = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += f64::from(p);
        if acc >= u {
            return idx;
        }
    }
    probs.len().saturating_sub(1)
}

fn assert_monte_carlo_tv_equivalent(
    label: &str,
    target_logits: &[f32],
    draft_probs: &[f32],
    mask: Option<&[u32]>,
    plan: &DeviceSamplingPlan,
    trials: usize,
    seed_base: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let vocab = target_logits.len();
    let expected_probs = compute_sampling_distribution(target_logits, &[], mask, plan)?;

    let mut counts = vec![0usize; vocab];
    let mut draft_rng = seed_base;
    let mut ver_rng = seed_base ^ 0xA5A5_5A5A_1234_5678;
    let mut bonus_logits = vec![0.0f32; vocab];
    bonus_logits[0] = 5.0;

    let masks_slice = [mask, None];
    let masks_opt = mask.map(|_| masks_slice.as_slice());

    for _ in 0..trials {
        let draft_tok = draw_from_probs_seeded(draft_probs, &mut draft_rng) as u32;
        let res = speculative_verify_and_sample(
            &[draft_tok],
            &[target_logits, &bonus_logits],
            DraftDistribution::Probabilities(&[draft_probs]),
            &[],
            masks_opt,
            plan,
            &mut ver_rng,
        )?;
        let emitted = res.committed_tokens[0] as usize;
        counts[emitted] += 1;
    }

    let mut tv = 0.0_f64;
    for v in 0..vocab {
        let emp = counts[v] as f64 / trials as f64;
        let exp_p = f64::from(expected_probs[v]);
        tv += (emp - exp_p).abs();
        if exp_p == 0.0 {
            assert_eq!(
                counts[v], 0,
                "{label}: masked/filtered token {v} must have 0 empirical draws"
            );
        }
        assert!(
            (emp - exp_p).abs() < 0.025,
            "{label}: token {v} empirical={emp:.4} vs expected={exp_p:.4}"
        );
    }
    tv *= 0.5;
    assert!(
        tv < 0.03,
        "{label}: Total Variation distance {tv:.5} exceeded 0.03 threshold"
    );
    Ok(())
}

#[test]
fn spec_offload_gate2_stochastic_distribution_mathematically_equivalent()
-> Result<(), Box<dyn std::error::Error>> {
    const TRIALS: usize = 8000;

    // 1. Skewed target distribution vs adversarially reversed biased draft distribution.
    let skewed_target = vec![3.4, 2.5, 1.8, 1.1, 0.4, -0.5, -1.2, -2.0];
    let biased_draft = vec![0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.22, 0.23];
    let skewed_plan = DeviceSamplingPlan {
        temperature: 0.9,
        top_k: 6,
        min_p: 0.02,
        top_p: 0.96,
        ..Default::default()
    };
    assert_monte_carlo_tv_equivalent(
        "skewed_vs_reversed_biased",
        &skewed_target,
        &biased_draft,
        None,
        &skewed_plan,
        TRIALS,
        101,
    )?;

    // 2. Flat target distribution vs spiky heavily biased draft distribution.
    let flat_target = vec![0.2, 0.15, 0.1, 0.05, 0.0, -0.05, -0.1, -0.15];
    let spiky_draft = vec![0.60, 0.02, 0.02, 0.02, 0.30, 0.02, 0.01, 0.01];
    let flat_plan = DeviceSamplingPlan {
        temperature: 1.0,
        top_k: 0,
        min_p: 0.0,
        top_p: 1.0,
        ..Default::default()
    };
    assert_monte_carlo_tv_equivalent(
        "flat_vs_spiky_biased",
        &flat_target,
        &spiky_draft,
        None,
        &flat_plan,
        TRIALS,
        202,
    )?;

    // 3. Real CausalLmModel logits + llguidance bitmask masking out token 0 (`0b1111_1110`).
    let tmp = tempfile::tempdir()?;
    build_dense_qwen3_fixture(tmp.path())?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate2-model".to_owned(),
        tmp.path(),
        None,
        ModelArchConfig::from_model_dir(tmp.path())?,
        QuantizationMode::Float,
    )?;
    let mut sess = model.open_spec_session(32, true);
    let model_logits = sess.prefill_state_only(&[0, 1, 2], 0, true)?.ok_or("missing logits")?;
    let v_len = model_logits.len();
    let unif_draft = vec![1.0f32 / (v_len as f32); v_len];
    let mask_allow_odd = [0xAAAAu32]; // allows only odd token IDs
    let masked_plan = DeviceSamplingPlan {
        temperature: 0.85,
        top_k: 0,
        min_p: 0.0,
        top_p: 0.95,
        ..Default::default()
    };
    assert_monte_carlo_tv_equivalent(
        "causal_lm_llguidance_masked",
        &model_logits,
        &unif_draft,
        Some(&mask_allow_odd),
        &masked_plan,
        6000,
        303,
    )?;

    Ok(())
}

#[test]
fn spec_offload_gate3_gdn_swa_recurrent_state_rollback_exact()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let hybrid_dir = tmp.path().join("gdn_swa");
    std::fs::create_dir_all(&hybrid_dir)?;
    // Use tiny SWA window = 4 so ring buffer wraps around multiple times during prefill + verify!
    build_gdn_swa_hybrid_fixture(&hybrid_dir, 4)?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(&hybrid_dir)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate3-cpu".to_owned(),
        &hybrid_dir,
        None,
        arch.clone(),
        QuantizationMode::W4Hadamard,
    )?;

    // Part A: Direct bit-exact ShadowSlot rollback check across wrapped SWA ring + GDN conv/ssm state.
    let prefix = [14u32, 0, 1, 2, 3, 4]; // 6 tokens > sliding_window=4 (ring wrapped!)
    let mut base_sess = cpu_model.open_spec_session(32, false);
    let _ = base_sess.prefill_state_only(&prefix, 0, false)?;
    let logits_t0 = base_sess.forward_token_logits(5, 6)?;
    let next_t1 = logits_t0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .ok_or("missing argmax")?;
    let expected_logits_after_t1 = base_sess.forward_token_logits(next_t1, 7)?;

    let mut spec_sess = cpu_model.open_spec_session(32, false);
    let _ = spec_sess.prefill_state_only(&prefix, 0, false)?;
    let shadow_at_6 = spec_sess.capture_shadow(6);
    // Run a batch of 5 tokens [5, 9, 10, 11, 12] starting at pos=6 -> overwrites ALL 4 SWA ring slots
    // AND mutates GDN conv_state + ssm_state across 5 steps!
    let _ = spec_sess.forward_verify_batch_logits(&[5, 9, 10, 11, 12], 6)?;
    assert_eq!(spec_sess.seq_len(), 11);

    // Reject all bogus drafts [9, 10, 11, 12], rolling back to pos=7 with replay=[5], then forward next_t1.
    spec_sess.rollback_to_pos(&shadow_at_6, 7, &[5])?;
    let got_logits_after_t1 = spec_sess.forward_token_logits(next_t1, 7)?;

    // Verify BIT-IDENTICAL KV (including SWA ring!), GDN conv_state, and GDN ssm_state!
    assert_eq!(base_sess.kv_state().layers.len(), spec_sess.kv_state().layers.len());
    for (l_idx, (bl, sl)) in base_sess
        .kv_state()
        .layers
        .iter()
        .zip(spec_sess.kv_state().layers.iter())
        .enumerate()
    {
        assert_eq!(bl.seq_len, sl.seq_len, "layer {l_idx} seq_len mismatch");
        assert_eq!(
            bl.k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sl.k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "layer {l_idx} K buffer (including SWA ring) not bit-identical after rollback"
        );
        assert_eq!(
            bl.v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sl.v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "layer {l_idx} V buffer (including SWA ring) not bit-identical after rollback"
        );
    }
    assert_eq!(base_sess.gdn_states().len(), spec_sess.gdn_states().len());
    for (g_idx, (bg, sg)) in base_sess
        .gdn_states()
        .iter()
        .zip(spec_sess.gdn_states().iter())
        .enumerate()
    {
        assert_eq!(
            bg.conv_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sg.conv_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "GDN layer {g_idx} conv_state not bit-identical after rollback"
        );
        assert_eq!(
            bg.ssm_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sg.ssm_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "GDN layer {g_idx} ssm_state not bit-identical after rollback"
        );
    }
    assert_eq!(
        expected_logits_after_t1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        got_logits_after_t1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "post-rollback logits drifted from clean 1-token execution"
    );

    // Part B: End-to-end forced rejection mid-sequence on CPU & Auto (Metal/CUDA).
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world hello".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 14,
        temperature: 0.0,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };
    let radix = RadixPrefixCache::new(cpu_dev, 16, None);
    let base_cpu =
        cpu_model.generate_chat_speculative(&radix, &req, &SpecOffloadConfig::disabled(), |_| {})?;
    let mut forced_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 4);
    // Inject guaranteed adversarial wrong tokens to force rejection mid-sequence!
    forced_cfg.forced_draft_tokens = Some(vec![11, 12, 13, 10]);
    let spec_cpu = cpu_model.generate_chat_speculative(&radix, &req, &forced_cfg, |_| {})?;
    assert!(
        spec_cpu.spec_rollbacks >= 1,
        "expected forced draft rejection rollback"
    );
    assert_eq!(base_cpu.generated_ids, spec_cpu.generated_ids);
    assert_eq!(base_cpu.output.text, spec_cpu.output.text);

    // Also test on Auto (Metal/CUDA) GDN + SWA hybrid model
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "gate3-auto".to_owned(),
        &hybrid_dir,
        None,
        arch,
        QuantizationMode::W4Hadamard,
    )?;
    let auto_radix = RadixPrefixCache::new(auto_dev, 16, None);
    let base_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let spec_auto = auto_model.generate_chat_speculative(&auto_radix, &req, &forced_cfg, |_| {})?;
    if let Some(graph) = auto_model.metal_graph() {
        assert!(
            graph.verify_tokens(&[1, 2], 0).is_err(),
            "HAL must reject verify_tokens on GDN+SWA models without ring KV shadow rollback"
        );
        assert_eq!(spec_auto.spec_verify_steps, 0);
        assert_eq!(spec_auto.spec_rollbacks, 0);
    } else {
        assert!(spec_auto.spec_rollbacks >= 1);
    }
    assert_eq!(base_auto.generated_ids, spec_auto.generated_ids);
    assert_eq!(base_auto.output.text, spec_auto.output.text);

    Ok(())
}

#[test]
fn spec_offload_batch_invariance_m1_to_8_and_expert_union_savings()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dense_dir = tmp.path().join("dense");
    let moe_dir = tmp.path().join("moe");
    let hybrid_dir = tmp.path().join("hybrid");
    std::fs::create_dir_all(&dense_dir)?;
    std::fs::create_dir_all(&moe_dir)?;
    std::fs::create_dir_all(&hybrid_dir)?;

    build_dense_qwen3_fixture(&dense_dir)?;
    build_moe_fixture(&moe_dir)?;
    build_gdn_swa_hybrid_fixture(&hybrid_dir, 4)?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    let prefix = [14u32, 0, 1, 2];
    let candidates_m8 = [3u32, 4, 5, 6, 7, 8, 9, 10];

    // 1. M = 1..=8 Batch Invariance on CPU Dense, CPU MoE, CPU Hybrid GDN+SWA, and Auto (Metal/CUDA) Dense
    let cpu_dense = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate4-cpu-dense".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    let rep_cpu_dense = verify_row_level_batch_invariance(&cpu_dense, &prefix, &candidates_m8, 1e-3)?;
    assert_eq!(rep_cpu_dense.max_batch_m, 8);
    assert!(rep_cpu_dense.overall_max_abs_diff <= 1e-3);
    assert!(rep_cpu_dense.all_argmax_match);

    let cpu_moe = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate4-cpu-moe".to_owned(),
        &moe_dir,
        None,
        ModelArchConfig::from_model_dir(&moe_dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    let rep_cpu_moe = verify_row_level_batch_invariance(&cpu_moe, &prefix, &candidates_m8, 1e-3)?;
    assert!(rep_cpu_moe.overall_max_abs_diff <= 1e-3);
    assert!(rep_cpu_moe.all_argmax_match);

    let cpu_hybrid = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gate4-cpu-hybrid".to_owned(),
        &hybrid_dir,
        None,
        ModelArchConfig::from_model_dir(&hybrid_dir)?,
        QuantizationMode::W4Hadamard,
    )?;
    let rep_cpu_hybrid =
        verify_row_level_batch_invariance(&cpu_hybrid, &prefix, &candidates_m8, 1e-3)?;
    assert!(rep_cpu_hybrid.overall_max_abs_diff <= 1e-3);
    assert!(rep_cpu_hybrid.all_argmax_match);

    let auto_dense = CausalLmModel::load_with_quant(
        &auto_dev,
        "gate4-auto-dense".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::W8HadamardAuto,
    )?;
    let rep_auto_dense =
        verify_row_level_batch_invariance(&auto_dense, &prefix, &candidates_m8, 1e-3)?;
    assert_eq!(rep_auto_dense.max_batch_m, 8);
    assert!(rep_auto_dense.overall_max_abs_diff <= 1e-3);
    assert!(rep_auto_dense.all_argmax_match);
    if let Some(sgmm_diff) = rep_auto_dense.metal_prefill_sgmm_m8_diff {
        assert!(sgmm_diff <= 5e-3);
    }

    // Also verify full M = 1..=8 row-wise `[M][vocab]` logits (`36` rows) on HalDevice::Auto (`Float`).
    let auto_float = CausalLmModel::load_with_quant(
        &auto_dev,
        "gate4-auto-float".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::Float,
    )?;
    let rep_auto_float =
        verify_row_level_batch_invariance(&auto_float, &prefix, &candidates_m8, 1e-3)?;
    assert_eq!(rep_auto_float.max_batch_m, 8);
    assert_eq!(rep_auto_float.per_m_max_abs_diff.len(), 8);
    assert_eq!(rep_auto_float.rows_checked, 36);
    assert!(rep_auto_float.overall_max_abs_diff <= 1e-3);
    assert!(rep_auto_float.all_argmax_match);

    // 2. Eagle-3 TreeMask sibling isolation & winning path commitment
    let tree_mask = TreeVerifyMask::from_parents(&[None, Some(0), Some(0), Some(1), Some(2)])?;
    let mut tree_sess = cpu_dense.open_spec_session(32, false);
    let _ = tree_sess.prefill_state_only(&prefix, 0, false)?;
    let mut rng_tree = 555u64;
    let plan_greedy = DeviceSamplingPlan {
        temperature: 0.0,
        ..Default::default()
    };
    let tree_res = verify_eagle3_tree_on_model(
        &mut tree_sess,
        prefix.len(),
        &Eagle3TreeProposal {
            mask: tree_mask,
            tokens: vec![3, 4, 5, 6, 7],
            draft_probs: None,
        },
        &plan_greedy,
        &[],
        &mut rng_tree,
    )?;
    assert!(!tree_res.accepted_nodes.is_empty());
    assert!(tree_res.rolled_back);

    // 3. Expert Union Deduplication + TieredExpertPool (NVMe Direct-IO .prism v3) >= 2.0x reduction
    let prism_path = tmp.path().join("zipf_experts.prism");
    let mut blobs = Vec::new();
    for eid in 0..16u16 {
        let g = vec![(eid as u8).wrapping_add(1); 256];
        let u = vec![(eid as u8).wrapping_add(17); 256];
        let d = vec![(eid as u8).wrapping_add(33); 256];
        blobs.push((eid, g, u, d));
    }
    let inputs: Vec<PrismV3ExpertBlobInput<'_>> = blobs
        .iter()
        .map(|(eid, g, u, d)| PrismV3ExpertBlobInput {
            layer_idx: 0,
            expert_id: *eid,
            ggml_type: 12,
            gate_bytes: g,
            up_bytes: u,
            down_bytes: d,
            heat_rank: u32::from(*eid),
        })
        .collect();
    write_prism_v3_with_experts(&prism_path, &[], &inputs, &[])?;

    let engine = Arc::new(AsyncStorageEngine::new()?);
    let backing = NvmeExpertBacking::open_prism_v3(&prism_path, engine)?;
    // 2 VRAM slots hold hot experts (0, 1); cold experts (2..16) live on Tier-3 NVMe.
    let mut pool = TieredExpertPool::with_nvme(2, 8, 16_384, backing);
    let warmup = pool.resolve_experts_step(0, &[0, 1], 1, false)?;
    pool.release_step_pins(warmup.pin_handle);

    // Realistic Zipf/skewed routing across K+1 = 5 candidate positions (Top-4 per token):
    // Cold experts 2, 3, 4 dominate across adjacent speculative tokens; expert 0 is VRAM hot.
    let zipf_routes = vec![
        vec![0, 2, 3, 4],
        vec![0, 2, 3, 5],
        vec![0, 2, 3, 4],
        vec![0, 2, 4, 6],
        vec![0, 2, 3, 4],
    ];
    let batch_preview = deduplicate_expert_union(0, &zipf_routes);
    assert_eq!(batch_preview.union_expert_ids, vec![0, 2, 3, 4, 5, 6]);
    assert_eq!(batch_preview.naive_requests, 20);
    assert_eq!(batch_preview.unique_requests, 6);

    let (step, union_rep) = resolve_expert_union_tiered(&mut pool, 0, &zipf_routes, 5, 16_384)?;
    pool.release_step_pins(step.pin_handle);
    assert!(
        union_rep.cold_read_reduction_ratio >= 2.0,
        "expected >= 2.0x cold read reduction on skewed routing, got {:.2}x",
        union_rep.cold_read_reduction_ratio
    );
    assert!(union_rep.cold_read_bytes_saved > 0);
    assert_eq!(union_rep.tier1_hits, 1); // expert 0 in VRAM
    assert_eq!(union_rep.tier3_nvme_reads, 5); // cold experts {2, 3, 4, 5, 6} fetched ONCE each!

    // 4. HotSubsetSelfDraft with TieredExpertPool performs ZERO cold reads during drafting!
    let pre_draft_stats = pool.snapshot_stats();
    let mut moe_sess = cpu_moe.open_spec_session(32, false);
    let _ = moe_sess.prefill_state_only(&prefix, 0, false)?;
    let mut rng_hot = 99u64;
    let hot_draft = cpu_moe.draft_hot_subset_with_pool(
        &mut moe_sess,
        HotSubsetDraftParams {
            pool: &pool,
            anchor_tok: 3,
            pos: prefix.len(),
            k_steps: 3,
            plan: &plan_greedy,
        },
        &mut rng_hot,
    )?;
    let post_draft_stats = pool.snapshot_stats();
    assert_eq!(hot_draft.tokens.len(), 3);
    assert_eq!(hot_draft.logits.len(), 3);
    assert!(!hot_draft.unions.is_empty());
    assert_eq!(
        pre_draft_stats.tier3_nvme_reads, post_draft_stats.tier3_nvme_reads,
        "HotSubsetSelfDraft must perform ZERO NVMe cold reads during drafting"
    );
    assert_eq!(
        pre_draft_stats.nvme_bytes_read, post_draft_stats.nvme_bytes_read,
        "HotSubsetSelfDraft must read ZERO cold bytes during drafting"
    );

    // 5. DecodeFloorReport + TelemetryCollector + Scheduler budget auto-tuning
    let floor_report = cpu_dense.record_decode_floor_ledger(256 * 1024 * 1024, 40.0)?;
    assert!(floor_report.hardware_floor_gbps > 0.0);
    assert!(floor_report.efficiency_ratio > 0.0);

    let local_tc = TelemetryCollector::new();
    local_tc.record_spec_step(4, 3, 150);
    local_tc.record_spec_step(4, 1, 100);
    local_tc.record_spec_cold_read_savings(
        union_rep.cold_read_bytes_saved,
        union_rep.naive_cold_read_bytes,
    );
    local_tc.record_decode_floor(DecodeFloorReport::new(
        floor_report.measured_gbps,
        floor_report.hardware_floor_gbps,
    ));
    let snap = local_tc.snapshot();
    assert_eq!(snap.spec_drafted_tokens, 8);
    assert_eq!(snap.spec_accepted_tokens, 4);
    assert!((snap.spec_avg_accept_len() - 2.0).abs() < 1e-6);
    assert_eq!(snap.spec_verify_time_us, 250);
    assert_eq!(snap.spec_cold_read_bytes_saved, union_rep.cold_read_bytes_saved);
    assert!(snap.spec_cold_read_reduction_ratio() >= 2.0);
    assert!(snap.decode_floor_efficiency_ratio() > 0.0);
    let prom = local_tc.render_prometheus();
    assert!(prom.contains("prism_infer_spec_cold_read_reduction_ratio"));
    assert!(prom.contains("prism_infer_decode_floor_efficiency_ratio"));

    // Global telemetry was also populated by `record_decode_floor_ledger` + `resolve_expert_union_tiered`.
    let global_snap = global_telemetry().snapshot();
    assert!(global_snap.decode_floor_hardware_bps > 0);
    assert!(global_snap.spec_cold_read_bytes_saved >= union_rep.cold_read_bytes_saved);

    let mut budget = SpeculativeStepBudgetController::new(SpeculativeBudgetConfig::default())?;
    let initial_hint = budget.recommend_budget(1, 8, 0.4, false, 32, 64);
    assert_eq!(initial_hint.draft_tokens, 3);
    budget.observe_step(3, 0);
    budget.observe_step(3, 0);
    let tuned_down = budget.recommend_budget(1, 8, 0.90, false, 32, 64);
    assert!(tuned_down.draft_tokens < initial_hint.draft_tokens);
    assert!(tuned_down.throttled_by_vram);

    // Ensure HashMap import isn't unused (used below to sanity-check distribution support)
    let mut seen_m: HashMap<usize, f32> = HashMap::new();
    for (idx, &d) in rep_cpu_dense.per_m_max_abs_diff.iter().enumerate() {
        seen_m.insert(idx + 1, d);
    }
    assert_eq!(seen_m.len(), 8);

    Ok(())
}

#[test]
fn suffix_decoding_propose_suffix_tree_ranks_frequency_and_builds_valid_tree()
-> Result<(), Box<dyn std::error::Error>> {
    let spec = PromptLookupSpeculator::new(2, 4)?;
    // Longest matching suffix `[10, 20, 30]` has 3 continuation families:
    // - `[40, 50, 51]` (freq 1)
    // - `[40, 60, 61]` (freq 2, older)
    // - `[40, 70, 71]` (freq 2, more recent)
    // - `[99, 88, 77]` (freq 1, most recent)
    // Frequency ranks `40` above `99`, and recency breaks the `70` vs `60` tie.
    let ctx = vec![
        10, 20, 30, 40, 50, 51,
        10, 20, 30, 40, 60, 61,
        10, 20, 30, 40, 60, 61,
        10, 20, 30, 40, 70, 71,
        10, 20, 30, 40, 70, 71,
        10, 20, 30, 99, 88, 77,
        10, 20, 30,
    ];
    let linear = spec.propose_suffix_draft(&ctx, 4);
    assert_eq!(linear, vec![40, 70, 71, 10]);

    let tree = spec.propose_suffix_tree(&ctx, 6);
    assert!(tree.is_multi_branch());
    assert!(tree.len() <= 8);
    assert_eq!(tree.tokens.len(), tree.parent_indices.len());
    assert_eq!(tree.parent_indices[0], -1);
    for (idx, &parent) in tree.parent_indices.iter().enumerate().skip(1) {
        assert!(
            parent >= 0 && (parent as usize) < idx,
            "invalid parent_indices[{idx}] = {parent}"
        );
    }
    assert_eq!(tree.tokens[0], 40);
    let root_children: Vec<u32> = tree
        .parent_indices
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p == 0)
        .map(|(i, _)| tree.tokens[i])
        .collect();
    assert!(root_children.contains(&70));
    assert!(root_children.contains(&60));

    // Single-chain fallback when only one continuation exists
    let single_ctx = vec![5, 6, 7, 8, 9, 11, 5, 6, 7];
    let single_tree = spec.propose_suffix_tree(&single_ctx, 4);
    assert!(!single_tree.is_multi_branch());
    assert_eq!(single_tree.tokens, vec![8, 9, 11, 5]);
    assert_eq!(single_tree.parent_indices, vec![-1, 0, 1, 2]);
    Ok(())
}

#[test]
fn metal_graph_verify_tree_tokens_generate_chat_greedy_bit_exact_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dense_dir = tmp.path().join("dense_tree");
    std::fs::create_dir_all(&dense_dir)?;
    build_dense_qwen3_fixture(&dense_dir)?;

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "tree-verify-auto".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::Float,
    )?;
    let auto_radix = RadixPrefixCache::new(auto_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };

    // Probe the first generated token so we can embed two frequent branching continuations
    // after `\n<t0>` inside the user prompt, guaranteeing multi-branch `propose_suffix_tree`.
    let probe_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let probe_params = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let probe_out = auto_model.generate_chat_speculative(
        &auto_radix,
        &GenerateChatRequest {
            messages: &probe_msgs,
            media: &[],
            params: &probe_params,
            envelope: &env,
            cancel: &cancel,
        },
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let first_ch = if probe_out.output.text.is_empty() {
        "h".to_owned()
    } else {
        probe_out.output.text.chars().take(1).collect()
    };
    let branching_prompt = format!(
        "\n{first_ch}el \n{first_ch}el \n{first_ch}wo \n{first_ch}wo \nh el \nh wo \nh el \nh wo "
    );
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: branching_prompt,
    }];
    let params = SamplingParams {
        max_tokens: 10,
        temperature: 0.0,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    let base_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let spec_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 6),
        |_| {},
    )?;
    assert_eq!(base_auto.generated_ids, spec_auto.generated_ids);
    assert_eq!(base_auto.output.text, spec_auto.output.text);
    assert!(spec_auto.spec_verify_steps > 0);
    assert!(spec_auto.spec_drafted_tokens > 0);

    let chat_out = auto_model.generate_chat(&auto_dev, &auto_radix, &req, |_| {})?;
    assert_eq!(chat_out.text, base_auto.output.text);
    Ok(())
}

#[test]
fn swa_model_rejects_in_place_tree_verify_and_wraps_ring_accurately()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let swa_dir = tmp.path().join("swa_tree_fallback");
    std::fs::create_dir_all(&swa_dir)?;
    build_qwen3_fixture_with_swa(&swa_dir, Some(4))?;

    let arch = ModelArchConfig::from_model_dir(&swa_dir)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "swa-tree-cpu".to_owned(),
        &swa_dir,
        None,
        arch.clone(),
        QuantizationMode::Float,
    )?;
    let cpu_radix = RadixPrefixCache::new(cpu_dev, 16, None);

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "swa-tree-auto".to_owned(),
        &swa_dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;
    let auto_radix = RadixPrefixCache::new(auto_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };

    let probe_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let probe_params = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let probe_out = auto_model.generate_chat_speculative(
        &auto_radix,
        &GenerateChatRequest {
            messages: &probe_msgs,
            media: &[],
            params: &probe_params,
            envelope: &env,
            cancel: &cancel,
        },
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let first_ch = if probe_out.output.text.is_empty() {
        "h".to_owned()
    } else {
        probe_out.output.text.chars().take(1).collect()
    };
    // Prompt > sliding_window=4 tokens with repeated multi-branch continuations.
    let branching_prompt = format!(
        "
{first_ch}el 
{first_ch}el 
{first_ch}wo 
{first_ch}wo 
h el 
h wo 
h el 
h wo "
    );
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: branching_prompt,
    }];
    let params = SamplingParams {
        max_tokens: 14,
        temperature: 0.0,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    let base_cpu = cpu_model.generate_chat_speculative(
        &cpu_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let spec_cpu = cpu_model.generate_chat_speculative(
        &cpu_radix,
        &req,
        &SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 6),
        |_| {},
    )?;
    assert_eq!(base_cpu.generated_ids, spec_cpu.generated_ids);
    assert_eq!(base_cpu.output.text, spec_cpu.output.text);
    assert!(spec_cpu.spec_verify_steps > 0);
    assert!(spec_cpu.spec_drafted_tokens > 0);

    let mut forced_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 4);
    forced_cfg.forced_draft_tokens = Some(vec![11, 12, 13, 10]);
    let forced_cpu = cpu_model.generate_chat_speculative(&cpu_radix, &req, &forced_cfg, |_| {})?;
    assert_eq!(base_cpu.generated_ids, forced_cpu.generated_ids);
    assert_eq!(base_cpu.output.text, forced_cpu.output.text);
    assert!(forced_cpu.spec_rollbacks >= 1);

    let base_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let spec_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 6),
        |_| {},
    )?;
    assert_eq!(base_auto.generated_ids, spec_auto.generated_ids);
    assert_eq!(base_auto.output.text, spec_auto.output.text);

    let forced_auto = auto_model.generate_chat_speculative(&auto_radix, &req, &forced_cfg, |_| {})?;
    assert_eq!(base_auto.generated_ids, forced_auto.generated_ids);
    assert_eq!(base_auto.output.text, forced_auto.output.text);

    if let Some(graph) = auto_model.metal_graph() {
        assert!(
            graph.verify_tokens(&[1, 2], 0).is_err(),
            "HAL must reject verify_tokens on SWA models without ring KV shadow rollback"
        );
        assert_eq!(spec_auto.spec_verify_steps, 0);
        assert_eq!(spec_auto.spec_drafted_tokens, 0);
        assert_eq!(forced_auto.spec_rollbacks, 0);
    } else {
        assert!(spec_auto.spec_verify_steps > 0);
        assert!(spec_auto.spec_drafted_tokens > 0);
        assert!(forced_auto.spec_rollbacks >= 1);
    }

    let chat_out = auto_model.generate_chat(&auto_dev, &auto_radix, &req, |_| {})?;
    assert_eq!(chat_out.text, base_auto.output.text);
    Ok(())
}

fn push_test_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

enum SyntheticGgufKv {
    Str(&'static str, String),
    U32(&'static str, u32),
    F32(&'static str, f32),
    Bool(&'static str, bool),
    StrArray(&'static str, Vec<String>),
}

struct SyntheticGgufTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    bytes: Vec<u8>,
}

fn write_synthetic_gguf_moe_dir(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let vocab = 16usize;
    let h = 32usize;
    let inter = 32usize;
    let num_experts = 4usize;
    let top_k = 2usize;

    let tokens: Vec<String> = [
        "h", "e", "l", "o", "a", "b", "c", "d", " ", "x", "y", "z", "<think>", "</think>",
        "<|im_start|>", "<|im_end|>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let kvs = vec![
        SyntheticGgufKv::Str("general.architecture", "qwen3moe".to_owned()),
        SyntheticGgufKv::U32("qwen3moe.block_count", 2),
        SyntheticGgufKv::U32("qwen3moe.embedding_length", h as u32),
        SyntheticGgufKv::U32("qwen3moe.feed_forward_length", inter as u32),
        SyntheticGgufKv::U32("qwen3moe.expert_feed_forward_length", inter as u32),
        SyntheticGgufKv::U32("qwen3moe.attention.head_count", 2),
        SyntheticGgufKv::U32("qwen3moe.attention.head_count_kv", 1),
        SyntheticGgufKv::U32("qwen3moe.attention.key_length", 16),
        SyntheticGgufKv::U32("qwen3moe.context_length", 64),
        SyntheticGgufKv::F32("qwen3moe.rope.freq_base", 10_000.0),
        SyntheticGgufKv::F32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
        SyntheticGgufKv::U32("qwen3moe.expert_count", num_experts as u32),
        SyntheticGgufKv::U32("qwen3moe.expert_used_count", top_k as u32),
        SyntheticGgufKv::Bool("qwen3moe.expert_weights_norm", true),
        SyntheticGgufKv::U32("qwen3moe.expert_shared_count", 1),
        SyntheticGgufKv::U32("qwen3moe.expert_shared_feed_forward_length", inter as u32),
        SyntheticGgufKv::StrArray("tokenizer.ggml.tokens", tokens),
        SyntheticGgufKv::U32("tokenizer.ggml.eos_token_id", 15),
    ];

    let f32_t = |name: String, dims: Vec<u64>, vals: &[f32]| -> SyntheticGgufTensor {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        SyntheticGgufTensor {
            name,
            dims,
            ggml_type: 0,
            bytes,
        }
    };
    let mxfp4_t = |name: String, seed: usize| -> SyntheticGgufTensor {
        let nibbles = [0x11u8, 0x23, 0x45, 0x92, 0xa3, 0x1c, 0x2a, 0x54];
        let mut bytes = Vec::with_capacity(num_experts * inter * 17);
        for e in 0..num_experts {
            for r in 0..inter {
                bytes.push(123u8 + (((e * 5 + r * 3 + seed) % 5) as u8));
                for i in 0..16 {
                    bytes.push(nibbles[(e * 11 + r * 7 + i + seed) % nibbles.len()]);
                }
            }
        }
        SyntheticGgufTensor {
            name,
            dims: vec![h as u64, inter as u64, num_experts as u64],
            ggml_type: 39,
            bytes,
        }
    };

    let mut embed = make_f32(vocab * h, 2, 0.03);
    embed[14 * h..16 * h].iter_mut().for_each(|v| *v *= 0.02);
    let ones_h = vec![1.0f32; h];
    let mut tensors = vec![
        f32_t("token_embd.weight".to_owned(), vec![h as u64, vocab as u64], &embed),
        f32_t("output_norm.weight".to_owned(), vec![h as u64], &ones_h),
    ];
    for layer in 0..2 {
        tensors.push(f32_t(format!("blk.{layer}.attn_norm.weight"), vec![h as u64], &ones_h));
        tensors.push(f32_t(format!("blk.{layer}.ffn_norm.weight"), vec![h as u64], &ones_h));
        tensors.push(f32_t(
            format!("blk.{layer}.attn_q.weight"),
            vec![h as u64, h as u64],
            &make_f32(h * h, 10 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.attn_k.weight"),
            vec![h as u64, 16],
            &make_f32(16 * h, 12 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.attn_v.weight"),
            vec![h as u64, 16],
            &make_f32(16 * h, 14 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.attn_output.weight"),
            vec![h as u64, h as u64],
            &make_f32(h * h, 16 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.ffn_gate_inp.weight"),
            vec![h as u64, num_experts as u64],
            &make_f32(num_experts * h, 20 + layer, 0.04),
        ));
        tensors.push(mxfp4_t(format!("blk.{layer}.ffn_gate_exps.weight"), layer * 20 + 1));
        tensors.push(mxfp4_t(format!("blk.{layer}.ffn_up_exps.weight"), layer * 20 + 2));
        tensors.push(mxfp4_t(format!("blk.{layer}.ffn_down_exps.weight"), layer * 20 + 3));
        tensors.push(f32_t(
            format!("blk.{layer}.ffn_gate_shexp.weight"),
            vec![h as u64, inter as u64],
            &make_f32(inter * h, 30 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.ffn_up_shexp.weight"),
            vec![h as u64, inter as u64],
            &make_f32(inter * h, 32 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.ffn_down_shexp.weight"),
            vec![inter as u64, h as u64],
            &make_f32(h * inter, 34 + layer, 0.02),
        ));
        tensors.push(f32_t(
            format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
            vec![h as u64, 1],
            &make_f32(h, 36 + layer, 0.02),
        ));
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in &kvs {
        match kv {
            SyntheticGgufKv::Str(k, v) => {
                push_test_gguf_str(&mut buf, k);
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_test_gguf_str(&mut buf, v);
            }
            SyntheticGgufKv::U32(k, v) => {
                push_test_gguf_str(&mut buf, k);
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            SyntheticGgufKv::F32(k, v) => {
                push_test_gguf_str(&mut buf, k);
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            SyntheticGgufKv::Bool(k, v) => {
                push_test_gguf_str(&mut buf, k);
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*v));
            }
            SyntheticGgufKv::StrArray(k, vals) => {
                push_test_gguf_str(&mut buf, k);
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                for s in vals {
                    push_test_gguf_str(&mut buf, s);
                }
            }
        }
    }
    let mut payload = Vec::new();
    for t in &tensors {
        while !payload.len().is_multiple_of(32) {
            payload.push(0);
        }
        let off = payload.len() as u64;
        payload.extend_from_slice(&t.bytes);
        push_test_gguf_str(&mut buf, &t.name);
        buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&t.ggml_type.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    buf.extend_from_slice(&payload);
    std::fs::write(dir.join("model.gguf"), buf)?;
    Ok(())
}

#[test]
fn nvme_paged_moe_auto_for_model_enabled_and_expert_union_saves_cold_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let gguf_dir = tmp.path().join("nvme_moe");
    std::fs::create_dir_all(&gguf_dir)?;
    write_synthetic_gguf_moe_dir(&gguf_dir)?;

    let arch = ModelArchConfig::from_model_dir(&gguf_dir)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let spec = ModelSpec {
        id: "nvme-moe-spec".to_owned(),
        aliases: Vec::new(),
        path: gguf_dir.to_string_lossy().into_owned(),
        task: Default::default(),
        quantization: QuantizationMode::GgufNative,
        kv_cache_dtype: Default::default(),
        residency: Default::default(),
        max_context_len: 64,
        sla_min_kv_tokens: 64,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let ram_budget = 4 * 1632 + 64;
    let mut placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
    placement.tier = PlacementTier::DegradedNvme;
    placement.resolved_quantization = QuantizationMode::GgufNative;
    placement.pinned_moe_budget_bytes = ram_budget as u64;
    placement.residency.pinned_ram_bytes = ram_budget as u64;
    if let Some(plan) = placement.expert_prefetch_plan.as_mut() {
        plan.lru_cache_budget_bytes = ram_budget as u64;
    }

    let nvme_model = CausalLmModel::load_with_placement(
        &dev,
        &gguf_dir,
        None,
        arch,
        &spec,
        placement,
        Some(64),
    )?;
    assert!(nvme_model.has_nvme_paged_experts());

    let auto_cfg = SpecOffloadConfig::auto_for_model(&nvme_model);
    assert!(
        auto_cfg.enabled,
        "SpecOffloadConfig::auto_for_model must enable speculation for tiered/NVMe MoE"
    );
    assert!(auto_cfg.max_draft_tokens > 0 && auto_cfg.max_draft_tokens <= 3);
    assert_eq!(auto_cfg.draft_source, SpecDraftSource::HotSubsetSelfDraft);

    let radix = RadixPrefixCache::new(dev, 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world \nh \ne \nl \no ".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 10,
        temperature: 0.0,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    let base = nvme_model.generate_chat_speculative(
        &radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let spec_out = nvme_model.generate_chat_speculative(&radix, &req, &auto_cfg, |_| {})?;
    assert_eq!(base.generated_ids, spec_out.generated_ids);
    assert_eq!(base.output.text, spec_out.output.text);
    assert!(spec_out.spec_drafted_tokens > 0);
    assert!(
        spec_out.spec_cold_read_bytes_saved > 0,
        "expected non-zero Expert Union cold_read_bytes_saved on tiered/NVMe MoE"
    );

    let snap = global_telemetry().snapshot();
    assert!(snap.spec_cold_read_bytes_saved >= spec_out.spec_cold_read_bytes_saved);
    Ok(())
}


#[test]
fn metal_graph_predicted_outputs_greedy_bit_exact_parity_and_rewrite_convergence()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dense_dir = tmp.path().join("dense_pred");
    std::fs::create_dir_all(&dense_dir)?;
    build_dense_qwen3_fixture(&dense_dir)?;

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "pred-out-auto".to_owned(),
        &dense_dir,
        None,
        ModelArchConfig::from_model_dir(&dense_dir)?,
        QuantizationMode::Float,
    )?;
    let auto_radix = RadixPrefixCache::new(auto_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 14,
        temperature: 0.0,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    let base_auto = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    assert!(base_auto.generated_ids.len() >= 8);

    // 1. Edit / partial rewrite prediction: matching prefix + edited middle + matching tail.
    let mut edited_pred = base_auto.generated_ids.clone();
    let mid = edited_pred.len() / 2;
    let bogus = (edited_pred[mid] + 1) % 14;
    edited_pred[mid] = bogus;
    let edit_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 6)
        .with_predicted_tokens(edited_pred);
    let pred_auto = auto_model.generate_chat_speculative(&auto_radix, &req, &edit_cfg, |_| {})?;
    assert_eq!(pred_auto.generated_ids, base_auto.generated_ids);
    assert_eq!(pred_auto.output.text, base_auto.output.text);
    assert!(pred_auto.spec_verify_steps > 0);
    assert!(pred_auto.spec_drafted_tokens > 0);
    assert!(pred_auto.spec_accepted_tokens > 0);

    // 2. PreparedChat::with_predicted_tokens + generate_prepared_chat E2E path.
    let prepared = auto_model
        .prepare_chat(&msgs, false, None, None, None)?
        .with_predicted_tokens(base_auto.generated_ids.clone());
    let prep_out =
        auto_model.generate_prepared_chat(&req, None, prepared, None, &auto_radix, |_| {})?;
    assert_eq!(prep_out.text, base_auto.output.text);
    assert_eq!(prep_out.completion_tokens, base_auto.output.completion_tokens);

    // 3. Full rewrite scenario: zero-accept streak converges rapidly without repeated wasted verifies.
    let first_tok = base_auto.generated_ids[0];
    let wrong_tok = (0u32..14).find(|t| !base_auto.generated_ids.contains(t)).unwrap_or(0);
    let mut rewrite_pred = vec![first_tok];
    rewrite_pred.extend(std::iter::repeat_n(wrong_tok, 13));
    let rewrite_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 4)
        .with_predicted_tokens(rewrite_pred);
    let rewrite_auto =
        auto_model.generate_chat_speculative(&auto_radix, &req, &rewrite_cfg, |_| {})?;
    assert_eq!(rewrite_auto.generated_ids, base_auto.generated_ids);
    assert_eq!(rewrite_auto.output.text, base_auto.output.text);
    assert!(
        rewrite_auto.spec_verify_steps <= 3,
        "full rewrite must converge rapidly, got {} verify steps",
        rewrite_auto.spec_verify_steps
    );

    // 4. SWA model safety: real SWA window wrap-around (prompt + decode > sliding_window=4)
    // with mismatched Predicted Outputs triggering rejection/rollback must match Greedy 100%.
    let swa_dir = tmp.path().join("swa_pred");
    std::fs::create_dir_all(&swa_dir)?;
    build_qwen3_fixture_with_swa(&swa_dir, Some(4))?;
    let swa_arch = ModelArchConfig::from_model_dir(&swa_dir)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cpu_swa_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "pred-out-swa-cpu".to_owned(),
        &swa_dir,
        None,
        swa_arch.clone(),
        QuantizationMode::Float,
    )?;
    let cpu_radix = RadixPrefixCache::new(cpu_dev, 16, None);
    let base_cpu_swa = cpu_swa_model.generate_chat_speculative(
        &cpu_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    assert!(
        base_cpu_swa.output.prompt_tokens + base_cpu_swa.generated_ids.len() > 4
            && base_cpu_swa.generated_ids.len() > 4,
        "expected SWA wrap-around beyond sliding_window=4"
    );
    let mut cpu_swa_mismatched = base_cpu_swa.generated_ids.clone();
    let cpu_mid = cpu_swa_mismatched.len() / 2;
    cpu_swa_mismatched[cpu_mid] = (cpu_swa_mismatched[cpu_mid] + 1) % 14;
    if cpu_mid + 1 < cpu_swa_mismatched.len() {
        cpu_swa_mismatched[cpu_mid + 1] = (cpu_swa_mismatched[cpu_mid + 1] + 2) % 14;
    }
    let cpu_swa_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 5)
        .with_predicted_tokens(cpu_swa_mismatched);
    let pred_cpu_swa =
        cpu_swa_model.generate_chat_speculative(&cpu_radix, &req, &cpu_swa_cfg, |_| {})?;
    assert_eq!(pred_cpu_swa.generated_ids, base_cpu_swa.generated_ids);
    assert_eq!(pred_cpu_swa.output.text, base_cpu_swa.output.text);
    assert!(pred_cpu_swa.spec_verify_steps > 0);
    assert!(
        pred_cpu_swa.spec_rollbacks >= 1,
        "CPU SWA Predicted Outputs mismatch must trigger rejection rollback across ring wrap"
    );

    let swa_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "pred-out-swa".to_owned(),
        &swa_dir,
        None,
        swa_arch,
        QuantizationMode::Float,
    )?;
    let base_swa = swa_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    assert!(
        base_swa.output.prompt_tokens + base_swa.generated_ids.len() > 4
            && base_swa.generated_ids.len() > 4,
        "expected SWA wrap-around beyond sliding_window=4"
    );
    let mut swa_mismatched = base_swa.generated_ids.clone();
    let swa_mid = swa_mismatched.len() / 2;
    swa_mismatched[swa_mid] = (swa_mismatched[swa_mid] + 1) % 14;
    if swa_mid + 1 < swa_mismatched.len() {
        swa_mismatched[swa_mid + 1] = (swa_mismatched[swa_mid + 1] + 2) % 14;
    }
    let swa_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 5)
        .with_predicted_tokens(swa_mismatched);
    let pred_swa = swa_model.generate_chat_speculative(&auto_radix, &req, &swa_cfg, |_| {})?;
    assert_eq!(pred_swa.generated_ids, base_swa.generated_ids);
    assert_eq!(pred_swa.output.text, base_swa.output.text);
    if let Some(graph) = swa_model.metal_graph() {
        assert!(
            graph.verify_tokens(&[1, 2], 0).is_err(),
            "HAL must reject verify_tokens on SWA models"
        );
        assert_eq!(pred_swa.spec_verify_steps, 0);
        assert_eq!(pred_swa.spec_accepted_tokens, 0);
    } else {
        assert!(pred_swa.spec_rollbacks >= 1);
    }
    Ok(())
}
