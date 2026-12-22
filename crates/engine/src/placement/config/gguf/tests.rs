use super::*;
use crate::placement::config::MoeRoutingKind;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, v);
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
    push_str(buf, k);
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(v));
}

fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    push_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_u32_array(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_kv_bool_array(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.push(u8::from(v));
    }
}

fn build_gguf_header(kv_count: u64) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());
    buf
}

#[test]
fn from_gguf_parses_vision_and_token_ids_with_defaults()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("gemma4_mm.gguf");
    let mut buf = build_gguf_header(9);
    push_kv_str(&mut buf, "general.architecture", "gemma4");
    push_kv_u32(&mut buf, "gemma4.block_count", 4);
    push_kv_u32(&mut buf, "gemma4.embedding_length", 256);
    push_kv_u32(&mut buf, "gemma4.attention.head_count", 4);
    push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 2);
    push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 1);
    push_kv_bool(&mut buf, "clip.has_vision_encoder", true);
    push_kv_str(&mut buf, "clip.projector_type", "mlp");
    push_kv_u32(&mut buf, "gemma4.vision.patch_size", 16);
    std::fs::write(&path, &buf)?;

    let store = GgufStore::open(&path)?;
    let cfg = ModelArchConfig::from_gguf(&store)?;
    assert_eq!(cfg.vision, Some(VisionConfig::gemma4_default()));
    assert_eq!(cfg.audio, None);
    assert!(!cfg.unit_offset_rmsnorm);
    assert!(!cfg.attn_output_gate);
    assert_eq!(cfg.bos_token_id, Some(2));
    assert_eq!(cfg.eos_token_ids, vec![1]);
    assert_eq!(cfg.image_token_id, Some(258_880));
    assert_eq!(cfg.boi_token_id, Some(255_999));
    assert_eq!(cfg.eoi_token_id, Some(258_882));
    assert_eq!(cfg.audio_token_id, Some(258_881));
    assert_eq!(cfg.boa_token_id, None);
    assert_eq!(cfg.eoa_token_id, None);

    let audio_path = tmp.path().join("gemma4_audio.gguf");
    let mut abuf = build_gguf_header(5);
    push_kv_str(&mut abuf, "general.architecture", "gemma4");
    push_kv_u32(&mut abuf, "gemma4.block_count", 4);
    push_kv_u32(&mut abuf, "gemma4.embedding_length", 256);
    push_kv_u32(&mut abuf, "gemma4.attention.head_count", 4);
    push_kv_bool(&mut abuf, "clip.has_audio_encoder", true);
    std::fs::write(&audio_path, &abuf)?;
    let acfg = ModelArchConfig::from_gguf(&GgufStore::open(&audio_path)?)?;
    assert_eq!(acfg.audio, Some(AudioConfig::gemma4_default()));
    assert_eq!(acfg.boa_token_id, Some(256_000));
    assert_eq!(acfg.audio_token_id, Some(258_881));
    assert_eq!(acfg.eoa_token_id, Some(258_883));
    Ok(())
}

#[test]
fn from_gguf_sets_rmsnorm_and_output_gate_flags_consistently_with_json()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    let gemma3_path = tmp.path().join("gemma3.gguf");
    let mut gemma3_buf = build_gguf_header(4);
    push_kv_str(&mut gemma3_buf, "general.architecture", "gemma3");
    push_kv_u32(&mut gemma3_buf, "gemma3.block_count", 4);
    push_kv_u32(&mut gemma3_buf, "gemma3.embedding_length", 256);
    push_kv_u32(&mut gemma3_buf, "gemma3.attention.head_count", 4);
    std::fs::write(&gemma3_path, &gemma3_buf)?;
    let gemma3_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&gemma3_path)?)?;
    assert!(gemma3_cfg.unit_offset_rmsnorm);
    assert!(!gemma3_cfg.attn_output_gate);

    let qwen4_path = tmp.path().join("qwen4.gguf");
    let mut qwen4_buf = build_gguf_header(4);
    push_kv_str(&mut qwen4_buf, "general.architecture", "qwen4");
    push_kv_u32(&mut qwen4_buf, "qwen4.block_count", 4);
    push_kv_u32(&mut qwen4_buf, "qwen4.embedding_length", 256);
    push_kv_u32(&mut qwen4_buf, "qwen4.attention.head_count", 4);
    std::fs::write(&qwen4_path, &qwen4_buf)?;
    let qwen4_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&qwen4_path)?)?;
    // llama.cpp pre-folds `+ 1.0` into Qwen4 GGUF norm weights (same as Qwen3.5 GGUF).
    assert!(!qwen4_cfg.unit_offset_rmsnorm);
    assert!(qwen4_cfg.attn_output_gate);
    Ok(())
}

#[test]
fn from_gguf_parses_phase2a_moe_routing_swiglu_and_full_rope_scaling()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let oss_path = tmp.path().join("gpt_oss.gguf");
    let mut buf = build_gguf_header(18);
    push_kv_str(&mut buf, "general.architecture", "gpt-oss");
    push_kv_u32(&mut buf, "gpt-oss.block_count", 6);
    push_kv_u32(&mut buf, "gpt-oss.embedding_length", 2880);
    push_kv_u32(&mut buf, "gpt-oss.attention.head_count", 64);
    push_kv_u32(&mut buf, "gpt-oss.expert_count", 32);
    push_kv_u32(&mut buf, "gpt-oss.expert_used_count", 4);
    push_kv_u32(&mut buf, "gpt-oss.expert_gating_func", 4);
    push_kv_f32(&mut buf, "gpt-oss.swiglu_limit", 7.0);
    push_kv_u32(&mut buf, "gpt-oss.leading_dense_block_count", 1);
    push_kv_u32(&mut buf, "gpt-oss.decoder_sparse_step", 2);
    push_kv_str(&mut buf, "gpt-oss.rope.scaling.type", "yarn");
    push_kv_f32(&mut buf, "gpt-oss.rope.scaling.factor", 32.0);
    push_kv_u32(&mut buf, "gpt-oss.rope.scaling.original_context_length", 4096);
    push_kv_f32(&mut buf, "gpt-oss.rope.scaling.yarn_beta_fast", 32.0);
    push_kv_f32(&mut buf, "gpt-oss.rope.scaling.yarn_beta_slow", 1.0);
    push_kv_f32(&mut buf, "gpt-oss.rope.scaling.yarn_log_multiplier", 1.0);
    push_kv_f32(&mut buf, "gpt-oss.rope.scaling.mscale_all_dim", 1.0);
    push_kv_f32(&mut buf, "gpt-oss.rope.scaling.attn_factor", 1.125);
    std::fs::write(&oss_path, &buf)?;

    let cfg = ModelArchConfig::from_gguf(&GgufStore::open(&oss_path)?)?;
    assert_eq!(cfg.moe_routing_kind, MoeRoutingKind::SqrtSoftplus);
    assert!(!cfg.router_score_func_sigmoid);
    assert_eq!(cfg.swiglu_limit, Some(7.0));
    assert_eq!(cfg.mlp_only_layers, vec![0]);
    assert_eq!(cfg.decoder_sparse_step, Some(2));
    assert!(!cfg.is_layer_moe(0));
    assert!(cfg.is_layer_moe(1));
    assert!(!cfg.is_layer_moe(2));
    assert!(cfg.is_layer_moe(3));
    assert_eq!(cfg.rope_original_max_position_embeddings, Some(4096));
    assert_eq!(cfg.rope_orig_max_pos, Some(4096));
    assert_eq!(cfg.rope_beta_fast, Some(32.0));
    assert_eq!(cfg.rope_beta_slow, Some(1.0));
    assert_eq!(cfg.rope_mscale, Some(1.0));
    assert_eq!(cfg.rope_mscale_all_dim, Some(1.0));
    assert_eq!(cfg.rope_attention_factor, Some(1.125));
    assert!((cfg.rope_attn_factor() - 1.125).abs() < 1e-6);

    let glm_path = tmp.path().join("glm_noaux.gguf");
    let mut gbuf = build_gguf_header(9);
    push_kv_str(&mut gbuf, "general.architecture", "glm4moe");
    push_kv_u32(&mut gbuf, "glm4moe.block_count", 4);
    push_kv_u32(&mut gbuf, "glm4moe.embedding_length", 256);
    push_kv_u32(&mut gbuf, "glm4moe.attention.head_count", 4);
    push_kv_u32(&mut gbuf, "glm4moe.expert_count", 64);
    push_kv_u32(&mut gbuf, "glm4moe.expert_gating_func", 2);
    push_kv_str(&mut gbuf, "glm4moe.rope.scaling.type", "llama3");
    push_kv_f32(&mut gbuf, "glm4moe.rope.scaling.low_freq_factor", 1.0);
    push_kv_f32(&mut gbuf, "glm4moe.rope.scaling.high_freq_factor", 4.0);
    std::fs::write(&glm_path, &gbuf)?;
    let glm_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&glm_path)?)?;
    assert_eq!(glm_cfg.moe_routing_kind, MoeRoutingKind::SigmoidBiasNoauxTc);
    assert!(glm_cfg.router_score_func_sigmoid);
    assert_eq!(glm_cfg.rope_low_freq_factor, Some(1.0));
    assert_eq!(glm_cfg.rope_high_freq_factor, Some(4.0));
    Ok(())
}

#[test]
fn from_gguf_parses_qwen4exp_mla_mamba2_nope_sink_and_modernbert()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    // 1. qwen4exp HC / PLE / Indexer metadata
    let q4_path = tmp.path().join("qwen4exp.gguf");
    let mut q4_buf = build_gguf_header(16);
    push_kv_str(&mut q4_buf, "general.architecture", "qwen4exp");
    push_kv_u32(&mut q4_buf, "qwen4exp.block_count", 40);
    push_kv_u32(&mut q4_buf, "qwen4exp.embedding_length", 2048);
    push_kv_u32(&mut q4_buf, "qwen4exp.attention.head_count", 16);
    push_kv_u32(&mut q4_buf, "qwen4exp.hc_count", 4);
    push_kv_u32(&mut q4_buf, "qwen4exp.hc_lowrank", 320);
    push_kv_u32_array(&mut q4_buf, "qwen4exp.ple_layer_ids", &[2]);
    push_kv_u32(&mut q4_buf, "qwen4exp.ple_embed_dim", 2048);
    push_kv_u32(&mut q4_buf, "qwen4exp.ple_conv_kernel_size", 4);
    push_kv_u32(&mut q4_buf, "qwen4exp.ngram_size", 3);
    push_kv_u32(&mut q4_buf, "qwen4exp.heads_per_ngram", 8);
    push_kv_u32(&mut q4_buf, "qwen4exp.indexer_budget", 2048);
    push_kv_u32(&mut q4_buf, "qwen4exp.indexer_compress_ratio", 4);
    push_kv_u32(&mut q4_buf, "qwen4exp.attention.indexer_head_count", 4);
    push_kv_u32(&mut q4_buf, "qwen4exp.attention.indexer_head_count_kv", 1);
    push_kv_u32(&mut q4_buf, "qwen4exp.attention.indexer_head_size", 128);
    std::fs::write(&q4_path, &q4_buf)?;
    let q4_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&q4_path)?)?;
    assert!(q4_cfg.is_qwen4);
    assert_eq!(q4_cfg.hc_count, 4);
    assert_eq!(q4_cfg.hc_lowrank, 320);
    assert_eq!(q4_cfg.ple_layer_ids, vec![2]);
    assert_eq!(q4_cfg.ple_embed_dim, 2048);
    assert_eq!(q4_cfg.ple_conv_kernel_size, 4);
    assert_eq!(q4_cfg.ngram_size, 3);
    assert_eq!(q4_cfg.heads_per_ngram, 8);
    assert_eq!(q4_cfg.indexer_budget, 2048);
    assert_eq!(q4_cfg.indexer_compress_ratio, 4);
    assert_eq!(q4_cfg.indexer_n_heads, 4);
    assert_eq!(q4_cfg.indexer_kv_heads, 1);
    assert_eq!(q4_cfg.indexer_head_dim, 128);

    // 2. DeepSeek-V4 MLA + DSA/CSA + mHC + Engram + DSpark
    let ds_path = tmp.path().join("deepseek_v4.gguf");
    let mut ds_buf = build_gguf_header(20);
    push_kv_str(&mut ds_buf, "general.architecture", "deepseek_v4");
    push_kv_u32(&mut ds_buf, "deepseek_v4.block_count", 61);
    push_kv_u32(&mut ds_buf, "deepseek_v4.embedding_length", 7168);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.head_count", 128);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.key_length", 192);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.value_length", 128);
    push_kv_u32(&mut ds_buf, "deepseek_v4.rope.dimension_count", 64);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.kv_lora_rank", 512);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.q_lora_rank", 1536);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.o_lora_rank", 512);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.index_n_heads", 64);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.index_head_dim", 128);
    push_kv_u32(&mut ds_buf, "deepseek_v4.attention.index_topk", 2048);
    push_kv_u32_array(&mut ds_buf, "deepseek_v4.attention.compress_ratios", &[1, 4]);
    push_kv_u32(&mut ds_buf, "deepseek_v4.mhc_streams", 4);
    push_kv_u32(&mut ds_buf, "deepseek_v4.mhc_sinkhorn_iters", 20);
    push_kv_u32_array(&mut ds_buf, "deepseek_v4.engram_layer_ids", &[2, 6]);
    push_kv_u32(&mut ds_buf, "deepseek_v4.engram_ngram_size", 3);
    push_kv_u32(&mut ds_buf, "deepseek_v4.engram_table_dim", 1280);
    push_kv_u32(&mut ds_buf, "deepseek_v4.dspark_block_size", 64);
    std::fs::write(&ds_path, &ds_buf)?;
    let ds_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&ds_path)?)?;
    assert!(ds_cfg.is_mla());
    assert_eq!(ds_cfg.kv_lora_rank, 512);
    assert_eq!(ds_cfg.q_lora_rank, 1536);
    assert_eq!(ds_cfg.qk_rope_head_dim, 64);
    assert_eq!(ds_cfg.qk_nope_head_dim, 128);
    assert_eq!(ds_cfg.v_head_dim, 128);
    assert_eq!(ds_cfg.o_lora_rank, 512);
    assert_eq!(ds_cfg.index_n_heads, 64);
    assert_eq!(ds_cfg.index_head_dim, 128);
    assert_eq!(ds_cfg.index_topk, 2048);
    assert_eq!(ds_cfg.compress_ratios, vec![1, 4]);
    assert_eq!(ds_cfg.mhc_streams, 4);
    assert_eq!(ds_cfg.mhc_sinkhorn_iters, 20);
    assert_eq!(ds_cfg.engram_layer_ids, vec![2, 6]);
    assert_eq!(ds_cfg.engram_ngram_size, 3);
    assert_eq!(ds_cfg.engram_table_dim, 1280);
    assert_eq!(ds_cfg.dspark_block_size, 64);

    // 3. Mamba-2 / Nemotron-H + NoPE + Sink + ModernBERT
    let m2_path = tmp.path().join("nemotron_h.gguf");
    let mut m2_buf = build_gguf_header(10);
    push_kv_str(&mut m2_buf, "general.architecture", "nemotron_h");
    push_kv_u32(&mut m2_buf, "nemotron_h.block_count", 4);
    push_kv_u32(&mut m2_buf, "nemotron_h.embedding_length", 2048);
    push_kv_u32(&mut m2_buf, "nemotron_h.attention.head_count", 16);
    push_kv_str(&mut m2_buf, "nemotron_h.hybrid_override_pattern", "M-M*");
    push_kv_u32(&mut m2_buf, "nemotron_h.ssm.state_size", 128);
    push_kv_u32(&mut m2_buf, "nemotron_h.ssm.time_step_rank", 64);
    push_kv_u32(&mut m2_buf, "nemotron_h.ssm.inner_size", 4096);
    push_kv_u32(&mut m2_buf, "nemotron_h.ssm.group_count", 8);
    push_kv_u32(&mut m2_buf, "nemotron_h.ssm.conv_kernel", 4);
    std::fs::write(&m2_path, &m2_buf)?;
    let m2_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&m2_path)?)?;
    assert_eq!(m2_cfg.ssm_state_size, 128);
    assert_eq!(m2_cfg.ssm_num_heads, 64);
    assert_eq!(m2_cfg.ssm_head_dim, 64);
    assert_eq!(m2_cfg.ssm_ngroups, 8);
    assert_eq!(m2_cfg.ssm_conv_kernel, 4);
    assert_eq!(m2_cfg.ssm_expand, 2);
    assert!(m2_cfg.is_mamba2_layer(0));
    assert!(!m2_cfg.is_mamba2_layer(1));
    assert!(m2_cfg.is_mamba2_layer(2));
    assert!(!m2_cfg.is_mamba2_layer(3));

    let nope_path = tmp.path().join("smollm3_nope.gguf");
    let mut n_buf = build_gguf_header(9);
    push_kv_str(&mut n_buf, "general.architecture", "llama");
    push_kv_u32(&mut n_buf, "llama.block_count", 4);
    push_kv_u32(&mut n_buf, "llama.embedding_length", 512);
    push_kv_u32(&mut n_buf, "llama.attention.head_count", 8);
    push_kv_bool_array(&mut n_buf, "llama.rope.no_rope_layers", &[false, false, false, true]);
    push_kv_bool(&mut n_buf, "llama.attention.temperature_tuning", true);
    push_kv_f32(&mut n_buf, "llama.attention.scale_floor", 8192.0);
    push_kv_f32(&mut n_buf, "llama.attention.scale", 0.1);
    push_kv_bool(&mut n_buf, "llama.attention.sinks", true);
    std::fs::write(&nope_path, &n_buf)?;
    let n_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&nope_path)?)?;
    assert!(!n_cfg.is_nope_layer(0));
    assert!(n_cfg.is_nope_layer(3));
    assert!(n_cfg.attn_temperature_tuning);
    assert!((n_cfg.attn_scale_floor - 8192.0).abs() < 1e-3);
    assert!((n_cfg.attn_scale - 0.1).abs() < 1e-6);
    assert!(n_cfg.has_attention_sinks);

    let mb_path = tmp.path().join("modernbert.gguf");
    let mut mb_buf = build_gguf_header(8);
    push_kv_str(&mut mb_buf, "general.architecture", "modernbert");
    push_kv_u32(&mut mb_buf, "modernbert.block_count", 22);
    push_kv_u32(&mut mb_buf, "modernbert.embedding_length", 768);
    push_kv_u32(&mut mb_buf, "modernbert.attention.head_count", 12);
    push_kv_u32(&mut mb_buf, "modernbert.attention.local_attention", 128);
    push_kv_u32(&mut mb_buf, "modernbert.attention.global_attn_every_n_layers", 3);
    push_kv_f32(&mut mb_buf, "modernbert.rope.freq_base_local", 10_000.0);
    push_kv_f32(&mut mb_buf, "modernbert.rope.freq_base_global", 160_000.0);
    std::fs::write(&mb_path, &mb_buf)?;
    let mb_cfg = ModelArchConfig::from_gguf(&GgufStore::open(&mb_path)?)?;
    assert_eq!(mb_cfg.family, ModelFamily::BertEncoder);
    assert!(mb_cfg.is_modernbert);
    assert_eq!(mb_cfg.local_attention, Some(128));
    assert_eq!(mb_cfg.global_attn_every_n_layers, 3);
    assert_eq!(mb_cfg.local_rope_theta, Some(10_000.0));
    assert_eq!(mb_cfg.global_rope_theta, Some(160_000.0));
    Ok(())
}

#[test]
fn gemma4_gguf_rope_freqs_weight_enables_proportional_partial_rope()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("gemma4_prop_rope.gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor: rope_freqs.weight
    buf.extend_from_slice(&10u64.to_le_bytes()); // 10 KV entries
    push_kv_str(&mut buf, "general.architecture", "gemma4");
    push_kv_u32(&mut buf, "gemma4.block_count", 5);
    push_kv_u32(&mut buf, "gemma4.embedding_length", 1536);
    push_kv_u32(&mut buf, "gemma4.attention.head_count", 8);
    push_kv_u32(&mut buf, "gemma4.attention.head_count_kv", 1);
    push_kv_u32(&mut buf, "gemma4.attention.key_length", 512);
    push_kv_u32(&mut buf, "gemma4.attention.key_length_swa", 256);
    push_kv_u32(&mut buf, "gemma4.rope.dimension_count", 512);
    push_kv_u32(&mut buf, "gemma4.attention.sliding_window", 512);
    push_kv_f32(&mut buf, "gemma4.rope.freq_base", 1_000_000.0);

    // Tensor header: rope_freqs.weight [256] F32 at offset 0
    let name = b"rope_freqs.weight";
    buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

    // Align tensor data to 32 bytes
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    for i in 0..256 {
        let val: f32 = if i < 64 { 1.0 } else { 1.0e30 };
        buf.extend_from_slice(&val.to_le_bytes());
    }
    std::fs::write(&path, &buf)?;

    let cfg = ModelArchConfig::from_gguf(&GgufStore::open(&path)?)?;
    assert!(cfg.is_gemma4);
    assert!((cfg.partial_rotary_factor - 0.25).abs() < 1e-6);
    assert_eq!(cfg.rope_type.as_deref(), Some("proportional"));
    Ok(())
}


fn write_and_parse_gguf_arch(
    dir: &std::path::Path,
    filename: &str,
    arch: &str,
    extra_str_kvs: &[(&str, &str)],
    extra_u32_kvs: &[(&str, u32)],
    tensor_names: &[&str],
) -> Result<ModelArchConfig, Box<dyn std::error::Error>> {
    let path = dir.join(filename);
    let kv_count = 4 + extra_str_kvs.len() + extra_u32_kvs.len();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kv_count as u64).to_le_bytes());
    push_kv_str(&mut buf, "general.architecture", arch);
    push_kv_u32(&mut buf, &format!("{arch}.block_count"), 2);
    push_kv_u32(&mut buf, &format!("{arch}.embedding_length"), 64);
    push_kv_u32(&mut buf, &format!("{arch}.attention.head_count"), 4);
    for &(k, v) in extra_str_kvs {
        push_kv_str(&mut buf, k, v);
    }
    for &(k, v) in extra_u32_kvs {
        push_kv_u32(&mut buf, k, v);
    }
    for (idx, &tname) in tensor_names.iter().enumerate() {
        push_str(&mut buf, tname);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&((idx as u64) * 32).to_le_bytes());
    }
    if !tensor_names.is_empty() {
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        for _ in tensor_names {
            buf.extend(std::iter::repeat_n(0u8, 32));
        }
    }
    std::fs::write(&path, &buf)?;
    let store = GgufStore::open(&path)?;
    Ok(ModelArchConfig::from_gguf(&store)?)
}

#[test]
fn from_gguf_explicit_activation_metadata_takes_precedence_and_normalizes_aliases()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let cases = [
        ("llama", "llama.feed_forward_activation", "gelu_tanh", "gelu_pytorch_tanh"),
        ("llama", "llama.feed_forward_activation", "gelu_new", "gelu_pytorch_tanh"),
        ("llama", "llama.feed_forward_activation", "gelu_fast", "gelu_pytorch_tanh"),
        ("gemma3", "gemma3.activation", "swish", "silu"),
        ("gemma3", "gemma3.activation", "swiglu", "silu"),
        ("modernbert", "modernbert.hidden_act", "relu_squared", "relu2"),
        ("qwen2", "qwen2.hidden_act", "relu2", "relu2"),
        ("qwen3", "qwen3.activation", "RELU", "relu"),
        ("mistral", "mistral.hidden_activation", "gelu", "gelu"),
    ];
    for (idx, (arch, key, raw_val, expected)) in cases.iter().enumerate() {
        let cfg = write_and_parse_gguf_arch(
            tmp.path(),
            &format!("explicit_{idx}.gguf"),
            arch,
            &[(key, raw_val)],
            &[],
            &[],
        )?;
        assert_eq!(cfg.hidden_act, *expected, "case {idx} ({key}={raw_val})");
    }

    // Priority order: `{arch}.feed_forward_activation` wins over `{arch}.hidden_act`.
    let prio_cfg = write_and_parse_gguf_arch(
        tmp.path(),
        "explicit_priority.gguf",
        "llama",
        &[
            ("llama.feed_forward_activation", "relu_squared"),
            ("llama.hidden_act", "gelu"),
        ],
        &[],
        &[],
    )?;
    assert_eq!(prio_cfg.hidden_act, "relu2");
    Ok(())
}

#[test]
fn from_gguf_infers_hidden_act_across_standard_architectures()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let expected_cases = [
        ("gemma", "gelu_pytorch_tanh"),
        ("gemma2", "gelu_pytorch_tanh"),
        ("gemma3", "gelu_pytorch_tanh"),
        ("gemma4", "gelu_pytorch_tanh"),
        ("modernbert", "gelu"),
        ("xlm-roberta", "gelu"),
        ("bert", "gelu"),
        ("roberta", "gelu"),
        ("nomic-bert", "gelu"),
        ("bge", "gelu"),
        ("gpt2", "gelu"),
        ("falcon", "gelu"),
        ("starcoder", "gelu"),
        ("starcoder2", "gelu"),
        ("phi2", "gelu"),
        ("bloom", "gelu"),
        ("mpt", "gelu"),
        ("llama", "silu"),
        ("qwen2", "silu"),
        ("qwen3", "silu"),
        ("qwen4", "silu"),
        ("mistral", "silu"),
        ("mixtral", "silu"),
        ("deepseek2", "silu"),
        ("command-r", "silu"),
        ("phi3", "silu"),
        ("yi", "silu"),
        ("internlm2", "silu"),
        ("olmo", "silu"),
        ("granite", "silu"),
    ];
    for (idx, (arch, expected)) in expected_cases.iter().enumerate() {
        let cfg = write_and_parse_gguf_arch(
            tmp.path(),
            &format!("arch_{idx}.gguf"),
            arch,
            &[],
            &[],
            &[],
        )?;
        assert_eq!(cfg.hidden_act, *expected, "arch={arch}");
    }
    Ok(())
}

#[test]
fn from_gguf_infers_hidden_act_from_ffn_gate_tensor_structure()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    // Non-gated FFN tensors (ffn_up + ffn_down, no ffn_gate) -> "gelu"
    for (idx, arch) in ["gpt2", "bert", "falcon", "phi", "llama"].iter().enumerate() {
        let cfg = write_and_parse_gguf_arch(
            tmp.path(),
            &format!("nongated_{idx}.gguf"),
            arch,
            &[],
            &[],
            &["blk.0.ffn_up.weight", "blk.0.ffn_down.weight"],
        )?;
        assert_eq!(cfg.hidden_act, "gelu", "non-gated {arch}");
    }

    // Gated FFN tensors (ffn_gate present) -> "silu" for ambiguous & unknown archs,
    // while ModernBERT remains "gelu" (GeGLU).
    for (idx, (arch, expected)) in [
        ("phi", "silu"),
        ("falcon", "silu"),
        ("nomic-bert", "silu"),
        ("custom_gated_arch", "silu"),
        ("modernbert", "gelu"),
    ]
    .iter()
    .enumerate()
    {
        let cfg = write_and_parse_gguf_arch(
            tmp.path(),
            &format!("gated_{idx}.gguf"),
            arch,
            &[],
            &[],
            &[
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight",
            ],
        )?;
        assert_eq!(cfg.hidden_act, *expected, "gated {arch}");
    }
    Ok(())
}

#[test]
fn from_gguf_fails_fast_on_unknown_activation_or_unrecognized_arch_without_gate()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    // 1. Unknown explicit string activation metadata -> Fail-Fast InvalidArtifact
    let bad_str = write_and_parse_gguf_arch(
        tmp.path(),
        "bad_act_str.gguf",
        "llama",
        &[("llama.feed_forward_activation", "mystery_act")],
        &[],
        &[],
    );
    assert!(
        matches!(bad_str, Err(ref e) if e.to_string().contains("mystery_act")),
        "expected Fail-Fast error for unknown activation, got {bad_str:?}"
    );

    // 2. Empty explicit string activation metadata -> Fail-Fast InvalidArtifact
    let empty_str = write_and_parse_gguf_arch(
        tmp.path(),
        "bad_act_empty.gguf",
        "qwen3",
        &[("qwen3.hidden_act", "   ")],
        &[],
        &[],
    );
    assert!(empty_str.is_err());

    // 3. Non-string activation metadata -> Fail-Fast InvalidArtifact
    let non_str = write_and_parse_gguf_arch(
        tmp.path(),
        "bad_act_u32.gguf",
        "llama",
        &[],
        &[("llama.activation", 7)],
        &[],
    );
    assert!(non_str.is_err());

    // 4. Completely unknown architecture with no ffn_gate clue -> Fail-Fast UnsupportedArchitecture
    let unknown_no_tensors = write_and_parse_gguf_arch(
        tmp.path(),
        "unknown_no_tensors.gguf",
        "totally_unknown_arch",
        &[],
        &[],
        &[],
    );
    assert!(unknown_no_tensors.is_err());

    // 5. Unknown architecture with only MoE router gate (`ffn_gate_inp`) or `ffn_up` (no MLP `ffn_gate`) -> Fail-Fast
    let unknown_router_only = write_and_parse_gguf_arch(
        tmp.path(),
        "unknown_router_only.gguf",
        "totally_unknown_arch",
        &[],
        &[],
        &["blk.0.ffn_gate_inp.weight", "blk.0.ffn_up.weight"],
    );
    assert!(unknown_router_only.is_err());
    Ok(())
}
