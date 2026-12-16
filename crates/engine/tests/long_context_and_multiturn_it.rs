//! Deterministic Engine Integration Tests for Long Context & Multi-Turn Execution:
//! 1. Multi-chunk prefill (>512 tokens, >=3 chunks) parity vs CPU/Auto/unchunked & mid-prefill cancel.
//! 2. Dynamic NTK RoPE parity between CPU and Auto beyond `original_max_position_embeddings`.
//! 3. 12-turn growing conversation monotonic Radix hits + 6-tenant LRU eviction & zero-disk privacy.
//! 4. Hybrid GDN multi-turn anchor reuse + SWA 5x ring-wrap stability & parity.
//! 5. `ContextLengthExceeded`, real L3 NVMe KV swap-out/in parity, and 600+ tok Fp16/Fp8/Int8 KV.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use prism_engine::error::InferError;
use prism_engine::placement::config::ModelArchConfig;
use prism_engine::placement::solver::solve_placement;
use prism_engine::runtime::causal_lm::{
    CausalLmModel, GenerateChatRequest, GenerationOutput, SamplingParams,
};
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::scheduler::kv_pool::{
    GdnAnchorBoundary, GdnAnchorSnapshot, GdnLayerState, KV_BLOCK_SIZE,
};
use prism_engine::scheduler::radix::{RadixPrefixCache, gdn_anchor_physical_bytes};
use prism_engine::scheduler::{
    ChunkedPrefillConfig, ChunkedPrefillController, PrefixLookup, QueuedRequest, RequestPriority,
};
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, EngineSubmitEnvelope, HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind,
    QuantizationMode, ResidencyMode,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const EOS_TOKEN_ID: u32 = 31;

struct TinyQwen3Spec<'a> {
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pos: usize,
    extra_cfg: &'a str,
}

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * scale / 14.0)
        .collect()
}

/// Builds well-conditioned embeddings where content tokens `0..28` have clear separation
/// and special tokens `<think>`, `</think>`, `<|im_start|>`, `<|im_end|>` (`28..32`)
/// are suppressed so greedy generation reliably emits non-empty content without premature EOS.
fn make_vocab_embeddings(vocab: usize, hidden: usize, seed: usize) -> Vec<f32> {
    let mut embed = vec![0.0f32; vocab * hidden];
    for tok in 0..vocab {
        for dim in 0..hidden {
            let phase = ((tok * 7 + dim * 3 + seed) % 13) as f32 - 6.0;
            let base = if tok >= 28 {
                -0.08 + phase * 0.002
            } else {
                let cluster = if (dim % 4) == (tok % 4) { 0.06 } else { -0.01 };
                cluster + phase * 0.008 + ((tok as f32) * 0.0015)
            };
            embed[tok * hidden + dim] = base;
        }
    }
    embed
}

fn write_test_tokenizer(dir: &Path) -> TestResult {
    let tok = r#"{
        "added_tokens": [
            {"id": 28, "content": "<think>", "special": true},
            {"id": 29, "content": "</think>", "special": true},
            {"id": 30, "content": "<|im_start|>", "special": true},
            {"id": 31, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
                "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
                "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
                "y": 24, "z": 25, " ": 26, "\n": 27,
                "<think>": 28, "</think>": 29, "<|im_start|>": 30, "<|im_end|>": 31
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    Ok(())
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> TestResult {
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
        header.insert(name.clone(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn write_tiny_qwen3_model(dir: &Path, spec: &TinyQwen3Spec<'_>) -> TestResult {
    let vocab = 32usize;
    let h = spec.hidden;
    let inter = spec.inter;
    let kv_dim = spec.kv_heads * spec.head_dim;
    let q_dim = spec.heads * spec.head_dim;

    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "max_position_embeddings": {max_pos},
            "tie_word_embeddings": true,
            "eos_token_id": {EOS_TOKEN_ID}
            {extra}
        }}"#,
        layers = spec.layers,
        heads = spec.heads,
        kv_heads = spec.kv_heads,
        head_dim = spec.head_dim,
        max_pos = spec.max_pos,
        extra = spec.extra_cfg,
    );
    std::fs::write(dir.join("config.json"), cfg)?;

    let ones_h = vec![1.0f32; h];
    let ones_hd = vec![1.0f32; spec.head_dim];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            vec![vocab, h],
            make_vocab_embeddings(vocab, h, 3),
        ),
        ("model.norm.weight".to_owned(), vec![h], ones_h.clone()),
    ];
    for l in 0..spec.layers {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![h], ones_h.clone()));
        tensors.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, h],
            make_f32(q_dim * h, 10 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
            make_f32(kv_dim * h, 12 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
            make_f32(kv_dim * h, 14 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, q_dim],
            make_f32(h * q_dim, 16 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.q_norm.weight"),
            vec![spec.head_dim],
            ones_hd.clone(),
        ));
        tensors.push((
            format!("{p}.self_attn.k_norm.weight"),
            vec![spec.head_dim],
            ones_hd.clone(),
        ));
        tensors.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            ones_h.clone(),
        ));
        tensors.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, h],
            make_f32(inter * h, 18 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, h],
            make_f32(inter * h, 20 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![h, inter],
            make_f32(h * inter, 22 + l * 7, 0.04),
        ));
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

fn write_tiny_gdn_hybrid_model(dir: &Path) -> TestResult {
    let vocab = 32usize;
    let h = 64usize;
    let inter = 128usize;
    let head_dim = 16usize;

    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "eos_token_id": {EOS_TOKEN_ID},
            "text_config": {{
                "model_type": "qwen3_5_text",
                "vocab_size": {vocab},
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": {head_dim},
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "attn_output_gate": true,
                "hidden_act": "silu",
                "layer_types": ["linear_attention", "full_attention"],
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

    let zeros_64 = vec![0.0f32; h];
    let zeros_16 = vec![0.0f32; head_dim];
    let gdn_norm_ones = vec![1.0f32; head_dim];
    let tensors = vec![
        (
            "model.language_model.embed_tokens.weight".to_owned(),
            vec![vocab, h],
            make_vocab_embeddings(vocab, h, 9),
        ),
        (
            "model.language_model.norm.weight".to_owned(),
            vec![h],
            zeros_64.clone(),
        ),
        (
            "model.language_model.layers.0.input_layernorm.weight".to_owned(),
            vec![h],
            zeros_64.clone(),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight".to_owned(),
            vec![128, h],
            make_f32(128 * h, 2, 0.03),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_z.weight".to_owned(),
            vec![h, h],
            make_f32(h * h, 3, 0.03),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_a.weight".to_owned(),
            vec![4, h],
            make_f32(4 * h, 4, 0.03),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_b.weight".to_owned(),
            vec![4, h],
            make_f32(4 * h, 5, 0.03),
        ),
        (
            "model.language_model.layers.0.linear_attn.out_proj.weight".to_owned(),
            vec![h, h],
            make_f32(h * h, 6, 0.03),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight".to_owned(),
            vec![128, 1, 4],
            make_f32(128 * 4, 7, 0.05),
        ),
        (
            "model.language_model.layers.0.linear_attn.A_log".to_owned(),
            vec![4],
            make_f32(4, 8, 0.05),
        ),
        (
            "model.language_model.layers.0.linear_attn.dt_bias".to_owned(),
            vec![4],
            make_f32(4, 9, 0.05),
        ),
        (
            "model.language_model.layers.0.linear_attn.norm.weight".to_owned(),
            vec![head_dim],
            gdn_norm_ones,
        ),
        (
            "model.language_model.layers.0.post_attention_layernorm.weight".to_owned(),
            vec![h],
            zeros_64.clone(),
        ),
        (
            "model.language_model.layers.0.mlp.gate_proj.weight".to_owned(),
            vec![inter, h],
            make_f32(inter * h, 10, 0.03),
        ),
        (
            "model.language_model.layers.0.mlp.up_proj.weight".to_owned(),
            vec![inter, h],
            make_f32(inter * h, 11, 0.03),
        ),
        (
            "model.language_model.layers.0.mlp.down_proj.weight".to_owned(),
            vec![h, inter],
            make_f32(h * inter, 12, 0.03),
        ),
        (
            "model.language_model.layers.1.input_layernorm.weight".to_owned(),
            vec![h],
            zeros_64.clone(),
        ),
        (
            "model.language_model.layers.1.self_attn.q_proj.weight".to_owned(),
            vec![128, h],
            make_f32(128 * h, 13, 0.03),
        ),
        (
            "model.language_model.layers.1.self_attn.k_proj.weight".to_owned(),
            vec![32, h],
            make_f32(32 * h, 14, 0.03),
        ),
        (
            "model.language_model.layers.1.self_attn.v_proj.weight".to_owned(),
            vec![32, h],
            make_f32(32 * h, 15, 0.03),
        ),
        (
            "model.language_model.layers.1.self_attn.o_proj.weight".to_owned(),
            vec![h, h],
            make_f32(h * h, 16, 0.03),
        ),
        (
            "model.language_model.layers.1.self_attn.q_norm.weight".to_owned(),
            vec![head_dim],
            zeros_16.clone(),
        ),
        (
            "model.language_model.layers.1.self_attn.k_norm.weight".to_owned(),
            vec![head_dim],
            zeros_16,
        ),
        (
            "model.language_model.layers.1.post_attention_layernorm.weight".to_owned(),
            vec![h],
            zeros_64,
        ),
        (
            "model.language_model.layers.1.mlp.gate_proj.weight".to_owned(),
            vec![inter, h],
            make_f32(inter * h, 17, 0.03),
        ),
        (
            "model.language_model.layers.1.mlp.up_proj.weight".to_owned(),
            vec![inter, h],
            make_f32(inter * h, 18, 0.03),
        ),
        (
            "model.language_model.layers.1.mlp.down_proj.weight".to_owned(),
            vec![h, inter],
            make_f32(h * inter, 19, 0.03),
        ),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

fn greedy_params(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        min_p: 0.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        seed: 7,
    }
}

fn make_model_spec(
    model_id: &str,
    dir: &Path,
    quant: QuantizationMode,
    kv_cache_dtype: KvCacheDtype,
    max_context_len: u32,
) -> ModelSpec {
    ModelSpec {
        id: model_id.to_owned(),
        aliases: Vec::new(),
        path: dir.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: quant,
        kv_cache_dtype,
        residency: ResidencyMode::Always,
        max_context_len,
        sla_min_kv_tokens: max_context_len,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    }
}

fn load_model_with_kv_dtype(
    dev: &HalDevice,
    model_id: &str,
    dir: &Path,
    arch: ModelArchConfig,
    quant: QuantizationMode,
    kv_cache_dtype: KvCacheDtype,
    max_ctx: usize,
) -> Result<CausalLmModel, InferError> {
    let spec = make_model_spec(model_id, dir, quant, kv_cache_dtype, max_ctx as u32);
    let mut placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
    placement.resolved_quantization = quant;
    CausalLmModel::load_with_placement(dev, dir, None, arch, &spec, placement, Some(max_ctx))
}

fn cold_uncached_chat(
    model: &CausalLmModel,
    dev: &HalDevice,
    msgs: &[ChatMessageInput],
    max_tokens: usize,
    salt_tag: &str,
) -> Result<GenerationOutput, InferError> {
    let cold_radix = RadixPrefixCache::new(dev.clone(), 1, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = greedy_params(max_tokens);
    let env = EngineSubmitEnvelope {
        cache_salt: salt_tag.to_owned(),
        no_disk_cache: true,
        ..Default::default()
    };
    let prepared = model
        .prepare_chat(msgs, false, None, None, None)?
        .request_local();
    let req = GenerateChatRequest {
        messages: msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };
    let out = model.generate_prepared_chat(&req, None, prepared, None, &cold_radix, |_| {})?;
    assert_eq!(out.radix_hit_tokens, 0);
    Ok(out)
}

#[test]
fn multi_chunk_prefill_parity_and_mid_prefill_cancel() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 4096,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(tmp.path(), &spec)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    #[cfg(target_os = "macos")]
    assert_eq!(
        auto_dev.backend(),
        AccelBackend::Metal,
        "macOS Auto device must initialize Metal backend without silent CPU fallback"
    );

    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "chunk-qwen3-cpu".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "chunk-qwen3-auto".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let float_cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "chunk-qwen3-float".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::Float,
    )?;
    assert_eq!(auto_model.active_execution_backend(), auto_dev.backend());
    #[cfg(target_os = "macos")]
    {
        assert_eq!(
            auto_model.active_execution_backend(),
            AccelBackend::Metal,
            "macOS auto_model must execute on Metal without silent CPU fallback"
        );
        assert!(
            auto_model.metal_graph().is_some(),
            "macOS auto_model must build MetalCausalGraph without silent CPU fallback"
        );
    }

    // 160 * 8 = 1280 content tokens + chat template -> ~1290+ tokens (crosses >= 3 chunks of 512).
    let unit = "a b c d ";
    let long_prompt = unit.repeat(162);
    let long_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: long_prompt.clone(),
    }];

    let cpu_out = cold_uncached_chat(&cpu_model, &cpu_dev, &long_msgs, 5, "cold-cpu")?;
    let auto_out = cold_uncached_chat(&auto_model, &auto_dev, &long_msgs, 5, "cold-auto")?;
    let float_out = cold_uncached_chat(&float_cpu_model, &cpu_dev, &long_msgs, 5, "cold-float")?;

    assert!(
        cpu_out.prompt_tokens >= 1024,
        "expected >= 1024 prompt tokens, got {}",
        cpu_out.prompt_tokens
    );
    assert!(
        cpu_out.prompt_tokens >= 1280,
        "expected >= 1280 prompt tokens crossing 3 chunks of 512, got {}",
        cpu_out.prompt_tokens
    );
    assert_eq!(auto_out.prompt_tokens, cpu_out.prompt_tokens);
    assert!(cpu_out.completion_tokens > 0);
    assert!(!cpu_out.text.is_empty());
    assert_eq!(
        cpu_out.text, auto_out.text,
        "multi-chunk prefill (>512*2) CPU vs Auto greedy mismatch"
    );
    assert!(!float_out.text.is_empty());

    // Unchunked incremental reference: build a 3-turn history (~1320+ tokens total) where each turn
    // adds < 450 new tokens (unchunked, never crossing 512), then compare Turn 3 against a cold
    // 3-chunk single-shot prefill of that exact same 3-turn history on both CPU and Auto.
    let unchunked_radix_cpu = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let unchunked_radix_auto = RadixPrefixCache::new(auto_dev.clone(), 16, None);
    let params = greedy_params(5);
    let cancel = Arc::new(AtomicBool::new(false));
    let env_inc = EngineSubmitEnvelope {
        cache_salt: "unchunked-ref".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let mut history: Vec<ChatMessageInput> = Vec::new();
    let mut inc_cpu_out = None;
    let mut inc_auto_out = None;
    for turn in 0..3usize {
        history.push(ChatMessageInput {
            role: "user".to_owned(),
            content: unit.repeat(56),
        });
        let c_out = cpu_model.generate_chat(
            &cpu_dev,
            &unchunked_radix_cpu,
            &GenerateChatRequest {
                messages: &history,
                media: &[],
                params: &params,
                envelope: &env_inc,
                cancel: &cancel,
            },
            |_| {},
        )?;
        let newly_prefilled = c_out.prompt_tokens.saturating_sub(c_out.radix_hit_tokens);
        assert!(
            newly_prefilled < 512,
            "unchunked reference turn {turn} must stay < 512 tokens, got {newly_prefilled}"
        );
        let a_out = auto_model.generate_chat(
            &auto_dev,
            &unchunked_radix_auto,
            &GenerateChatRequest {
                messages: &history,
                media: &[],
                params: &params,
                envelope: &env_inc,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(c_out.text, a_out.text);
        if turn < 2 {
            history.push(ChatMessageInput {
                role: "assistant".to_owned(),
                content: c_out.text,
            });
        } else {
            inc_cpu_out = Some(c_out);
            inc_auto_out = Some(a_out);
        }
    }
    let inc_cpu_final = inc_cpu_out.ok_or("missing final incremental CPU output")?;
    let inc_auto_final = inc_auto_out.ok_or("missing final incremental Auto output")?;
    assert!(
        inc_cpu_final.prompt_tokens >= 1280,
        "expected >= 1280 prompt tokens in 3-turn history, got {}",
        inc_cpu_final.prompt_tokens
    );
    let cold_hist_cpu = cold_uncached_chat(&cpu_model, &cpu_dev, &history, 5, "cold-hist-cpu")?;
    let cold_hist_auto = cold_uncached_chat(&auto_model, &auto_dev, &history, 5, "cold-hist-auto")?;
    assert_eq!(cold_hist_cpu.text, inc_cpu_final.text);
    assert_eq!(cold_hist_auto.text, inc_auto_final.text);
    assert_eq!(cold_hist_cpu.text, cold_hist_auto.text);

    // Mid-prefill cancellation:
    // 1) Deterministic chunk-boundary callback cancel right after chunk 0 (before chunk 1) across
    //    CPU (`SpecSession`) and Metal (`MetalCausalGraph`), proving mid-chunk abort & zero leakage.
    // 2) Concurrent mid-prefill cancel & `stop_abort` of `generate_prepared_chat` starting from
    //    un-armed `false`, verifying `Err(Cancelled)` arrives before decode (`decoded_pieces == 0`)
    //    with zero active decode sequences and zero leaked Radix/Metal prefix entries.
    let mid_tmp = tempfile::tempdir()?;
    let mid_spec = TinyQwen3Spec {
        hidden: 128,
        inter: 256,
        layers: 4,
        heads: 4,
        kv_heads: 2,
        head_dim: 32,
        max_pos: 4096,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(mid_tmp.path(), &mid_spec)?;
    let mid_arch = ModelArchConfig::from_model_dir(mid_tmp.path())?;
    let mid_cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "mid-cancel-cpu".to_owned(),
        mid_tmp.path(),
        None,
        mid_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let mid_auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "mid-cancel-auto".to_owned(),
        mid_tmp.path(),
        None,
        mid_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    #[cfg(target_os = "macos")]
    {
        assert_eq!(mid_auto_model.active_execution_backend(), AccelBackend::Metal);
        assert!(mid_auto_model.metal_graph().is_some());
    }
    let heavy_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: unit.repeat(430),
    }];

    for (label, model, dev) in [
        ("cpu", &mid_cpu_model, &cpu_dev),
        ("auto", &mid_auto_model, &auto_dev),
    ] {
        let cancel_radix = RadixPrefixCache::new(dev.clone(), 4, None);
        let env_c = EngineSubmitEnvelope {
            cache_salt: format!("cancel-prefill-{label}"),
            no_disk_cache: false,
            ..Default::default()
        };
        let prepared = model.prepare_chat(&heavy_msgs, false, None, None, None)?;
        let prompt_tokens = prepared.tokens().to_vec();
        assert!(
            prompt_tokens.len() >= 3072,
            "{label} mid-prefill prompt must cross >= 3 chunks, got {}",
            prompt_tokens.len()
        );

        // (A) Deterministic chunk-boundary callback cancel right after chunk 0
        let cb_cancel = Arc::new(AtomicBool::new(false));
        let cb_hook = Arc::clone(&cb_cancel);
        let mut ctrl = ChunkedPrefillController::new(ChunkedPrefillConfig::new(512, 20.0, 0.25))?;
        let mut offset = 0usize;
        let mut executed_chunks = 0usize;
        let mut chunk_loop = |on_chunk_done: &mut dyn FnMut(usize)| -> Result<(), InferError> {
            if let Some(graph) = model.metal_graph() {
                graph.select_kv_slot(0)?;
                graph.reset_kv_slot(0, true)?;
                while offset < prompt_tokens.len() {
                    if cb_cancel.load(Ordering::Acquire) {
                        return Err(InferError::Cancelled);
                    }
                    let pending = prompt_tokens.len() - offset;
                    let step = ctrl.plan_chunk(0, pending).chunk_tokens.max(1).min(pending);
                    let _ = graph.prefill_tokens(&prompt_tokens[offset..offset + step], offset, None)?;
                    offset += step;
                    executed_chunks += 1;
                    on_chunk_done(executed_chunks);
                }
            } else {
                let mut session = model.open_spec_session(prompt_tokens.len() + 4, false);
                while offset < prompt_tokens.len() {
                    if cb_cancel.load(Ordering::Acquire) {
                        return Err(InferError::Cancelled);
                    }
                    let pending = prompt_tokens.len() - offset;
                    let step = ctrl.plan_chunk(0, pending).chunk_tokens.max(1).min(pending);
                    let _ = session.prefill_state_only(&prompt_tokens[offset..offset + step], offset, false)?;
                    offset += step;
                    executed_chunks += 1;
                    assert_eq!(session.seq_len(), offset);
                    on_chunk_done(executed_chunks);
                }
            }
            Ok(())
        };
        let cb_res = chunk_loop(&mut |done_chunks| {
            if done_chunks == 1 {
                cb_hook.store(true, Ordering::Release);
            }
        });
        assert!(
            matches!(cb_res, Err(InferError::Cancelled)),
            "{label} chunk-boundary callback cancel must return Cancelled, got {cb_res:?}"
        );
        assert_eq!(executed_chunks, 1, "{label} must abort strictly between chunk 0 and chunk 1");
        assert!(offset > 0 && offset < prompt_tokens.len());
        if let Some(graph) = model.metal_graph() {
            graph.reset_kv_slot(0, true)?;
        }
        assert_eq!(model.active_decode_seqs(), 0);

        // (B) Warm up uncancelled prefill baseline, then cancel concurrently mid-prefill
        let bench_params = greedy_params(1);
        let _ = cold_uncached_chat(model, dev, &heavy_msgs, 1, &format!("bench-{label}"))?;

        let run_concurrent_cancel = |use_stop_abort: bool| -> Result<(), Box<dyn std::error::Error>> {
            let mut cancelled_before_decode = false;
            for attempt in 0..6u32 {
                let req_cancel = Arc::new(AtomicBool::new(false));
                let stop_abort = Arc::new(AtomicBool::new(false));
                let flag_thread = if use_stop_abort {
                    Arc::clone(&stop_abort)
                } else {
                    Arc::clone(&req_cancel)
                };
                let start_barrier = Arc::new(Barrier::new(2));
                let barrier_thread = Arc::clone(&start_barrier);
                let decoded_pieces = Arc::new(AtomicUsize::new(0));
                let decoded_hook = Arc::clone(&decoded_pieces);
                let prep = model.prepare_chat(&heavy_msgs, false, None, None, None)?;
                let yield_steps = 4usize.saturating_sub(attempt as usize);

                let run_res = std::thread::scope(|s| {
                    let canceller = s.spawn(move || {
                        barrier_thread.wait();
                        for _ in 0..yield_steps {
                            std::thread::yield_now();
                        }
                        flag_thread.store(true, Ordering::Release);
                    });
                    start_barrier.wait();
                    let res = model.generate_prepared_chat(
                        &GenerateChatRequest {
                            messages: &heavy_msgs,
                            media: &[],
                            params: &bench_params,
                            envelope: &env_c,
                            cancel: &req_cancel,
                        },
                        None,
                        prep,
                        use_stop_abort.then_some(stop_abort.as_ref()),
                        &cancel_radix,
                        move |_| {
                            decoded_hook.fetch_add(1, Ordering::Release);
                        },
                    );
                    let _ = canceller.join();
                    res
                });
                assert_eq!(model.active_decode_seqs(), 0);
                if matches!(run_res, Err(InferError::Cancelled))
                    && decoded_pieces.load(Ordering::Acquire) == 0
                {
                    cancelled_before_decode = true;
                    break;
                }
            }
            assert!(
                cancelled_before_decode,
                "{label} concurrent mid-prefill cancel (stop_abort={use_stop_abort}) did not abort before decode"
            );
            assert_eq!(
                cancel_radix.cached_prefix_len(
                    &env_c.cache_salt,
                    &model.model_id,
                    model.weight_fingerprint(),
                    &prompt_tokens,
                    false,
                ),
                0,
                "{label} cancelled prefill must not leak Radix prefix"
            );
            assert_eq!(
                model.lookup_metal_prefix_nonblocking(&env_c.cache_salt, &prompt_tokens),
                0
            );
            Ok(())
        };

        // (B) Concurrent mid-prefill `cancel` during `generate_prepared_chat`
        run_concurrent_cancel(false)?;

        // (C) Concurrent `stop_abort` during Metal chunked prefill (starts false, flipped mid-prefill)
        if dev.backend() == AccelBackend::Metal {
            run_concurrent_cancel(true)?;
        }

        // Cancel triggered right after first decode piece via callback
        let mid_cancel = Arc::new(AtomicBool::new(false));
        let mid_cancel_hook = Arc::clone(&mid_cancel);
        let mid_err = model.generate_chat(
            dev,
            &cancel_radix,
            &GenerateChatRequest {
                messages: &long_msgs,
                media: &[],
                params: &params,
                envelope: &env_c,
                cancel: &mid_cancel,
            },
            move |_| {
                mid_cancel_hook.store(true, Ordering::Release);
            },
        );
        assert!(
            matches!(mid_err, Err(InferError::Cancelled)),
            "{label} mid-stream cancel must return Cancelled, got {mid_err:?}"
        );
        assert_eq!(model.active_decode_seqs(), 0);
    }

    Ok(())
}

#[test]
fn dynamic_rope_parity_cpu_and_auto_beyond_original_context() -> TestResult {
    let tmp_dyn = tempfile::tempdir()?;
    let dyn_spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 256,
        extra_cfg: r#", "rope_theta": 10000.0, "rope_scaling": { "rope_type": "dynamic", "factor": 2.0, "original_max_position_embeddings": 16 }"#,
    };
    write_tiny_qwen3_model(tmp_dyn.path(), &dyn_spec)?;

    let tmp_base = tempfile::tempdir()?;
    let base_spec = TinyQwen3Spec {
        extra_cfg: r#", "rope_theta": 10000.0"#,
        ..dyn_spec
    };
    write_tiny_qwen3_model(tmp_base.path(), &base_spec)?;

    let dyn_arch = ModelArchConfig::from_model_dir(tmp_dyn.path())?;
    let base_arch = ModelArchConfig::from_model_dir(tmp_base.path())?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    let dyn_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "dyn-rope-cpu".to_owned(),
        tmp_dyn.path(),
        None,
        dyn_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let dyn_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "dyn-rope-auto".to_owned(),
        tmp_dyn.path(),
        None,
        dyn_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let base_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "base-rope-cpu".to_owned(),
        tmp_base.path(),
        None,
        base_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    assert_eq!(dyn_auto.active_execution_backend(), auto_dev.backend());

    // Prompt exceeds `original_max_position_embeddings = 16` (here ~96 tokens <= 256)
    let prompt_text = "a b c d e f g h ".repeat(6);
    let (emb_base, tok_cnt) = base_cpu.embed_last_token_with_policy(&prompt_text, true)?;
    let (emb_cpu, _) = dyn_cpu.embed_last_token_with_policy(&prompt_text, true)?;
    let (emb_auto, _) = dyn_auto.embed_last_token_with_policy(&prompt_text, true)?;
    assert!(tok_cnt > 16);

    let cpu_vs_auto_diff: f32 = emb_cpu
        .iter()
        .zip(&emb_auto)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        cpu_vs_auto_diff < 1e-2,
        "dynamic RoPE CPU vs Auto embedding diff too large: {cpu_vs_auto_diff}"
    );
    let dyn_vs_base_l2: f32 = emb_cpu
        .iter()
        .zip(&emb_base)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(
        dyn_vs_base_l2 > 1e-3,
        "dynamic RoPE must diverge from unscaled baseline past original_max_position_embeddings (l2={dyn_vs_base_l2})"
    );

    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: prompt_text,
    }];
    let cpu_out = cold_uncached_chat(&dyn_cpu, &cpu_dev, &msgs, 5, "dyn-cpu")?;
    let auto_out = cold_uncached_chat(&dyn_auto, &auto_dev, &msgs, 5, "dyn-auto")?;
    assert!(cpu_out.prompt_tokens > 16);
    assert!(cpu_out.completion_tokens > 0);
    assert_eq!(cpu_out.text, auto_out.text);
    Ok(())
}

#[test]
fn twelve_turn_growing_conversation_and_six_tenant_lru_eviction() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 1024,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(tmp.path(), &spec)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "mt-cpu".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "mt-auto".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;

    // Part A: 12-turn growing conversation with stable `cache_salt` on CPU and Auto.
    for (label, model, dev) in [("cpu", &cpu_model, &cpu_dev), ("auto", &auto_model, &auto_dev)] {
        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let params = greedy_params(3);
        let env = EngineSubmitEnvelope {
            cache_salt: format!("stable-12turn-{label}"),
            no_disk_cache: false,
            ..Default::default()
        };
        let mut history: Vec<ChatMessageInput> = Vec::new();
        let mut prev_hit = 0usize;

        for turn in 0..12usize {
            let user_text = format!(
                "{} {}",
                (b'a' + (turn % 26) as u8) as char,
                "c d e f ".repeat(2)
            );
            history.push(ChatMessageInput {
                role: "user".to_owned(),
                content: user_text,
            });
            let out = model.generate_chat(
                dev,
                &radix,
                &GenerateChatRequest {
                    messages: &history,
                    media: &[],
                    params: &params,
                    envelope: &env,
                    cancel: &cancel,
                },
                |_| {},
            )?;
            assert!(
                out.completion_tokens > 0,
                "{label} turn {turn} produced 0 completion tokens"
            );
            if turn == 0 {
                assert_eq!(out.radix_hit_tokens, 0);
            } else {
                assert!(
                    out.radix_hit_tokens > prev_hit,
                    "{label} turn {turn}: expected monotonic radix_hit_tokens > {prev_hit}, got {}",
                    out.radix_hit_tokens
                );
                prev_hit = out.radix_hit_tokens;
            }
            if turn == 5 || turn == 11 {
                let cold = cold_uncached_chat(
                    model,
                    dev,
                    &history,
                    3,
                    &format!("cold-baseline-{label}-t{turn}"),
                )?;
                assert_eq!(
                    out.text, cold.text,
                    "{label} turn {} must match cold uncached baseline bit-exact",
                    turn + 1
                );
            }
            history.push(ChatMessageInput {
                role: "assistant".to_owned(),
                content: out.text,
            });
        }
    }

    // Part B: 6-tenant (`salt-0`..`salt-5`) interleaved across 2 turns (exceeding 4 GPU KV slots on Metal).
    let nvme_dir = tempfile::tempdir()?;
    let lru_model = load_model_with_kv_dtype(
        &auto_dev,
        "lru-auto",
        tmp.path(),
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
        KvCacheDtype::Fp16,
        256,
    )?;
    let lru_radix = RadixPrefixCache::with_nvme_limit(
        cpu_dev.clone(),
        8,
        Some(nvme_dir.path().to_path_buf()),
        16 * 1024 * 1024,
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let params = greedy_params(3);

    let mut tenant_t1_msgs: Vec<Vec<ChatMessageInput>> = Vec::with_capacity(6);
    let mut tenant_t2_msgs: Vec<Vec<ChatMessageInput>> = Vec::with_capacity(6);
    let mut cold_t1_texts: Vec<String> = Vec::with_capacity(6);
    let mut cold_t2_texts: Vec<String> = Vec::with_capacity(6);

    for t in 0..6usize {
        let ch = (b'a' + (t * 3) as u8) as char;
        let m1 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: format!("{ch} {ch} d e f g"),
        }];
        let c1 = cold_uncached_chat(&lru_model, &auto_dev, &m1, 3, &format!("cold-t{t}-1"))?;
        let mut m2 = m1.clone();
        m2.push(ChatMessageInput {
            role: "assistant".to_owned(),
            content: c1.text.clone(),
        });
        m2.push(ChatMessageInput {
            role: "user".to_owned(),
            content: format!("next {ch} h i"),
        });
        let c2 = cold_uncached_chat(&lru_model, &auto_dev, &m2, 3, &format!("cold-t{t}-2"))?;
        tenant_t1_msgs.push(m1);
        tenant_t2_msgs.push(m2);
        cold_t1_texts.push(c1.text);
        cold_t2_texts.push(c2.text);
    }

    // Turn 1 across all 6 tenants (evicts `salt-0` and `salt-1` from 4 Metal KV slots)
    for t in 0..6usize {
        let env = EngineSubmitEnvelope {
            cache_salt: format!("salt-{t}"),
            no_disk_cache: false,
            ..Default::default()
        };
        let out = lru_model.generate_chat(
            &auto_dev,
            &lru_radix,
            &GenerateChatRequest {
                messages: &tenant_t1_msgs[t],
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(out.radix_hit_tokens, 0);
        assert_eq!(out.text, cold_t1_texts[t]);
    }

    // Turn 2 in reverse order `salt-5..=salt-0`: the 4 MRU tenants (`salt-2..=salt-5`)
    // hit their resident GPU slots while the 2 LRU-evicted tenants (`salt-0, salt-1`)
    // seamlessly swap back in from Wave 4's GPU<->L2 Pinned RAM block tier,
    // and ALL 6 match cold baselines Bit-Exact with zero cross-tenant contamination.
    for t in (0..6usize).rev() {
        let env = EngineSubmitEnvelope {
            cache_salt: format!("salt-{t}"),
            no_disk_cache: false,
            ..Default::default()
        };
        let out = lru_model.generate_chat(
            &auto_dev,
            &lru_radix,
            &GenerateChatRequest {
                messages: &tenant_t2_msgs[t],
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(
            out.text, cold_t2_texts[t],
            "tenant salt-{t} Turn 2 diverged from cold baseline (cross-tenant contamination)"
        );
        if auto_dev.backend() == AccelBackend::Metal {
            if t >= 2 {
                assert!(
                    out.radix_hit_tokens > 0,
                    "MRU tenant salt-{t} should hit resident GPU KV slot"
                );
            } else {
                // Wave 4 GPU<->L2 Pinned RAM swap preserves LRU-evicted slots on block boundaries
                // instead of dropping them, while staying Bit-Exact against cold baselines.
                assert!(
                    out.radix_hit_tokens > 0,
                    "LRU-evicted tenant salt-{t} should reload prefix blocks from L2 swap tier"
                );
            }
        } else {
            assert!(out.radix_hit_tokens > 0);
        }
    }

    // Also verify `no_disk_cache = true` writes 0 bytes to L3 NVMe even under 1 MiB RAM limit.
    let priv_nvme_dir = tempfile::tempdir()?;
    let priv_radix = RadixPrefixCache::with_nvme_limit(
        cpu_dev.clone(),
        1,
        Some(priv_nvme_dir.path().to_path_buf()),
        16 * 1024 * 1024,
    );
    for (t, msgs) in tenant_t1_msgs.iter().enumerate() {
        let priv_env = EngineSubmitEnvelope {
            cache_salt: format!("priv-salt-{t}"),
            no_disk_cache: true,
            ..Default::default()
        };
        let out = cpu_model.generate_chat(
            &cpu_dev,
            &priv_radix,
            &GenerateChatRequest {
                messages: msgs,
                media: &[],
                params: &params,
                envelope: &priv_env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert!(out.completion_tokens > 0);
    }
    assert_eq!(priv_radix.nvme_bytes_written(), 0);
    assert_eq!(priv_radix.l3_disk_used_bytes(), 0);
    Ok(())
}

#[test]
fn hybrid_gdn_multiturn_anchor_reuse_and_swa_five_x_ring_wrap() -> TestResult {
    // Part A: Hybrid GDN + FullAttn 3-turn anchor reuse & bit-exact parity.
    let gdn_dir = tempfile::tempdir()?;
    write_tiny_gdn_hybrid_model(gdn_dir.path())?;
    let gdn_arch = ModelArchConfig::from_model_dir(gdn_dir.path())?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    let gdn_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gdn-hybrid-cpu".to_owned(),
        gdn_dir.path(),
        None,
        gdn_arch.clone(),
        QuantizationMode::W4Hadamard,
    )?;
    let gdn_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "gdn-hybrid-auto".to_owned(),
        gdn_dir.path(),
        None,
        gdn_arch,
        QuantizationMode::W4Hadamard,
    )?;

    let gdn_radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = greedy_params(3);
    let gdn_env = EngineSubmitEnvelope {
        cache_salt: "gdn-tenant-1".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };

    let mut msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "a b c d e f".to_owned(),
    }];
    let t1_cpu = gdn_cpu.generate_chat(
        &cpu_dev,
        &gdn_radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &gdn_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let cold_t1 = cold_uncached_chat(&gdn_cpu, &cpu_dev, &msgs, 3, "gdn-cold-1")?;
    let auto_t1 = cold_uncached_chat(&gdn_auto, &auto_dev, &msgs, 3, "gdn-auto-1")?;
    assert_eq!(t1_cpu.radix_hit_tokens, 0);
    assert_eq!(t1_cpu.text, cold_t1.text);
    assert_eq!(t1_cpu.text, auto_t1.text);
    assert!(gdn_radix.gdn_anchor_count() >= 1);

    msgs.push(ChatMessageInput {
        role: "assistant".to_owned(),
        content: t1_cpu.text.clone(),
    });
    msgs.push(ChatMessageInput {
        role: "user".to_owned(),
        content: "g h i j".to_owned(),
    });
    let t2_cpu = gdn_cpu.generate_chat(
        &cpu_dev,
        &gdn_radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &gdn_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let cold_t2 = cold_uncached_chat(&gdn_cpu, &cpu_dev, &msgs, 3, "gdn-cold-2")?;
    let auto_t2 = cold_uncached_chat(&gdn_auto, &auto_dev, &msgs, 3, "gdn-auto-2")?;
    assert!(
        t2_cpu.radix_hit_tokens > 0,
        "Turn 2 must hit Turn 1 GDN anchor"
    );
    assert_eq!(t2_cpu.text, cold_t2.text);
    assert_eq!(t2_cpu.text, auto_t2.text);

    msgs.push(ChatMessageInput {
        role: "assistant".to_owned(),
        content: t2_cpu.text.clone(),
    });
    msgs.push(ChatMessageInput {
        role: "user".to_owned(),
        content: "k l m n".to_owned(),
    });
    let t3_cpu = gdn_cpu.generate_chat(
        &cpu_dev,
        &gdn_radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &gdn_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let cold_t3 = cold_uncached_chat(&gdn_cpu, &cpu_dev, &msgs, 3, "gdn-cold-3")?;
    let auto_t3 = cold_uncached_chat(&gdn_auto, &auto_dev, &msgs, 3, "gdn-auto-3")?;
    assert!(
        t3_cpu.radix_hit_tokens > t2_cpu.radix_hit_tokens,
        "Turn 3 must hit Turn 2 GDN anchor (t3={} > t2={})",
        t3_cpu.radix_hit_tokens,
        t2_cpu.radix_hit_tokens
    );
    assert_eq!(t3_cpu.text, cold_t3.text);
    assert_eq!(t3_cpu.text, auto_t3.text);

    // Part B: SWA Ring-Wrap (`sliding_window=32, max_position_embeddings=256`, 160+ tokens = 5x wrap).
    let swa_dir = tempfile::tempdir()?;
    let swa_spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 256,
        extra_cfg: r#", "sliding_window": 32, "layer_types": ["sliding_attention", "full_attention"]"#,
    };
    write_tiny_qwen3_model(swa_dir.path(), &swa_spec)?;
    let swa_arch = ModelArchConfig::from_model_dir(swa_dir.path())?;
    let swa_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "swa-cpu".to_owned(),
        swa_dir.path(),
        None,
        swa_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let swa_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "swa-auto".to_owned(),
        swa_dir.path(),
        None,
        swa_arch,
        QuantizationMode::W8HadamardAuto,
    )?;

    // 20 * 8 = 160 content tokens + template (~170 tokens >= 5 * 32 ring wraps).
    let swa_prompt = "a b c d ".repeat(20);
    let (swa_emb_cpu, swa_tok_cnt) = swa_cpu.embed_last_token_with_policy(&swa_prompt, true)?;
    let (swa_emb_auto, _) = swa_auto.embed_last_token_with_policy(&swa_prompt, true)?;
    assert!(swa_tok_cnt >= 160);
    assert!(swa_emb_cpu.iter().all(|v| v.is_finite()));
    assert!(swa_emb_auto.iter().all(|v| v.is_finite()));

    let swa_radix_cpu = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let swa_radix_auto = RadixPrefixCache::new(auto_dev.clone(), 16, None);
    let swa_env = EngineSubmitEnvelope {
        cache_salt: "swa-wrap".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let swa_msgs_1 = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: swa_prompt,
    }];
    let swa_cpu_1 = swa_cpu.generate_chat(
        &cpu_dev,
        &swa_radix_cpu,
        &GenerateChatRequest {
            messages: &swa_msgs_1,
            media: &[],
            params: &params,
            envelope: &swa_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let swa_auto_1 = swa_auto.generate_chat(
        &auto_dev,
        &swa_radix_auto,
        &GenerateChatRequest {
            messages: &swa_msgs_1,
            media: &[],
            params: &params,
            envelope: &swa_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert!(swa_cpu_1.prompt_tokens >= 160);
    assert!(swa_cpu_1.completion_tokens > 0);
    assert!(!swa_cpu_1.text.contains('\u{FFFD}'));
    assert_eq!(swa_cpu_1.text, swa_auto_1.text);

    // Follow-up turn after 5x ring wrap restores SWA ring slots cleanly and matches cold baseline.
    let swa_msgs_2 = vec![
        swa_msgs_1[0].clone(),
        ChatMessageInput {
            role: "assistant".to_owned(),
            content: swa_cpu_1.text.clone(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "e f g h".to_owned(),
        },
    ];
    let swa_cpu_2 = swa_cpu.generate_chat(
        &cpu_dev,
        &swa_radix_cpu,
        &GenerateChatRequest {
            messages: &swa_msgs_2,
            media: &[],
            params: &params,
            envelope: &swa_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let swa_auto_2 = swa_auto.generate_chat(
        &auto_dev,
        &swa_radix_auto,
        &GenerateChatRequest {
            messages: &swa_msgs_2,
            media: &[],
            params: &params,
            envelope: &swa_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    let swa_cold_2 = cold_uncached_chat(&swa_cpu, &cpu_dev, &swa_msgs_2, 3, "swa-cold-2")?;
    assert!(swa_cpu_2.radix_hit_tokens >= swa_cpu_1.prompt_tokens);
    assert_eq!(swa_cpu_2.text, swa_cold_2.text);
    assert_eq!(swa_auto_2.text, swa_cold_2.text);
    Ok(())
}

#[test]
fn context_length_exceeded_l3_nvme_kv_swap_and_kv_cache_dtypes() -> TestResult {
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    // Part A: ContextLengthExceeded when prompt_tokens >= max_context_len.
    let ctx_dir = tempfile::tempdir()?;
    let ctx_spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 64,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(ctx_dir.path(), &ctx_spec)?;
    let ctx_arch = ModelArchConfig::from_model_dir(ctx_dir.path())?;
    let ctx_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "ctx-limit-cpu".to_owned(),
        ctx_dir.path(),
        None,
        ctx_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let ctx_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "ctx-limit-auto".to_owned(),
        ctx_dir.path(),
        None,
        ctx_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let max_ctx = ctx_cpu.effective_max_context_len();
    assert_eq!(max_ctx, 64);

    let over_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "a b c d ".repeat(10),
    }];
    let radix_ctx = RadixPrefixCache::new(cpu_dev.clone(), 1, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = greedy_params(4);
    let env_ctx = EngineSubmitEnvelope::default();
    for model in [&ctx_cpu, &ctx_auto] {
        let err = model.generate_chat(
            &cpu_dev,
            &radix_ctx,
            &GenerateChatRequest {
                messages: &over_msgs,
                media: &[],
                params: &params,
                envelope: &env_ctx,
                cancel: &cancel,
            },
            |_| {},
        );
        assert!(
            matches!(
                err,
                Err(InferError::ContextLengthExceeded {
                    prompt_tokens,
                    max_model_len
                }) if prompt_tokens >= max_ctx && max_model_len == max_ctx
            ),
            "expected ContextLengthExceeded(prompt >= {max_ctx}, max == {max_ctx}), got {err:?}"
        );
    }

    // Part B: Real L3 NVMe KV swap-out on Turn 1 -> RAM evicted -> swap-in on Turn 2 with Bit-Exact parity.
    // 8 layers * 4 kv_heads * 16 head_dim * 2 (K+V) = 1024 floats/token = 4 KiB/token.
    // A ~275-token Turn 1 yields > 262,144 floats (1 MiB tiny RAM cap), spilling Turn 1 KV to L3 NVMe
    // and leaving RAM empty (`usage_ratio() == 0.0`) so Turn 2 MUST swap back in from NVMe.
    let nvme_model_dir = tempfile::tempdir()?;
    let nvme_spec = TinyQwen3Spec {
        hidden: 64,
        inter: 64,
        layers: 8,
        heads: 4,
        kv_heads: 4,
        head_dim: 16,
        max_pos: 1024,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(nvme_model_dir.path(), &nvme_spec)?;
    let nvme_arch = ModelArchConfig::from_model_dir(nvme_model_dir.path())?;
    let nvme_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "nvme-swap-cpu".to_owned(),
        nvme_model_dir.path(),
        None,
        nvme_arch,
        QuantizationMode::W8HadamardAuto,
    )?;

    let nvme_dir = tempfile::tempdir()?;
    let tiny_ram_limit_mb = 1usize;
    let nvme_radix = RadixPrefixCache::with_nvme_limit(
        cpu_dev.clone(),
        tiny_ram_limit_mb,
        Some(nvme_dir.path().to_path_buf()),
        16 * 1024 * 1024,
    );
    let nvme_env = EngineSubmitEnvelope {
        cache_salt: "nvme-swap-tenant".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };

    let t1_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "a b c d ".repeat(34),
    }];
    let out_t1 = nvme_model.generate_chat(
        &cpu_dev,
        &nvme_radix,
        &GenerateChatRequest {
            messages: &t1_msgs,
            media: &[],
            params: &params,
            envelope: &nvme_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert!(out_t1.prompt_tokens >= 270);
    assert!(out_t1.completion_tokens > 0);
    assert!(
        nvme_radix.l3_disk_used_bytes() > 0,
        "Turn 1 KV must spill to L3 NVMe disk"
    );
    assert!(nvme_radix.nvme_bytes_written() > 0);
    assert!(
        (nvme_radix.usage_ratio() - 0.0).abs() < f64::EPSILON,
        "Turn 1 oversized snapshot must evict RAM completely before Turn 2 (usage_ratio={})",
        nvme_radix.usage_ratio()
    );
    assert_eq!(nvme_radix.nvme_bytes_read(), 0);

    let mut t2_msgs = t1_msgs;
    t2_msgs.push(ChatMessageInput {
        role: "assistant".to_owned(),
        content: out_t1.text.clone(),
    });
    t2_msgs.push(ChatMessageInput {
        role: "user".to_owned(),
        content: "e f g h".to_owned(),
    });
    let cold_t2 = cold_uncached_chat(&nvme_model, &cpu_dev, &t2_msgs, 4, "nvme-cold-t2")?;
    let out_t2 = nvme_model.generate_chat(
        &cpu_dev,
        &nvme_radix,
        &GenerateChatRequest {
            messages: &t2_msgs,
            media: &[],
            params: &params,
            envelope: &nvme_env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert!(
        nvme_radix.nvme_bytes_read() > 0,
        "Turn 2 must swap KV back in from L3 NVMe"
    );
    assert_eq!(
        out_t2.radix_hit_tokens,
        out_t1.prompt_tokens + out_t1.completion_tokens
    );
    assert_eq!(
        out_t2.text, cold_t2.text,
        "L3 NVMe swap-in Turn 2 must match cold baseline bit-exact"
    );

    // Part C: KvCacheDtype::{Fp16, Fp8, Int8} on 600+ token prompt (crossing 256 FlashDecoding + 512 chunked prefill).
    let kv_dir = tempfile::tempdir()?;
    let kv_spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 1024,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(kv_dir.path(), &kv_spec)?;
    let kv_arch = ModelArchConfig::from_model_dir(kv_dir.path())?;
    let kv_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "kv-dtypes-cpu".to_owned(),
        kv_dir.path(),
        None,
        kv_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;

    let msgs_600 = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "a b c d e f g h ".repeat(39),
    }];
    let cpu_600 = cold_uncached_chat(&kv_cpu, &cpu_dev, &msgs_600, 5, "kv-cpu-600")?;
    assert!(
        cpu_600.prompt_tokens >= 600,
        "expected >= 600 prompt tokens, got {}",
        cpu_600.prompt_tokens
    );
    assert!(!cpu_600.text.is_empty());

    for kv_dtype in [KvCacheDtype::Fp16, KvCacheDtype::Fp8, KvCacheDtype::Int8] {
        let model = load_model_with_kv_dtype(
            &auto_dev,
            &format!("kv-{kv_dtype:?}"),
            kv_dir.path(),
            kv_arch.clone(),
            QuantizationMode::W8HadamardAuto,
            kv_dtype,
            1024,
        )?;
        assert_eq!(model.active_execution_backend(), auto_dev.backend());
        let out = cold_uncached_chat(
            &model,
            &auto_dev,
            &msgs_600,
            5,
            &format!("kv-cold-{kv_dtype:?}"),
        )?;
        assert_eq!(out.prompt_tokens, cpu_600.prompt_tokens);
        assert!(out.completion_tokens > 0);
        assert!(!out.text.is_empty());
        assert!(!out.text.contains('\u{FFFD}'));
        assert_eq!(
            out.text, cpu_600.text,
            "600+ token {kv_dtype:?} output diverged from CPU baseline"
        );
    }

    Ok(())
}

#[test]
fn radix_block_common_prefix_split_shared_prompt_diverging_questions_parity() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let spec = TinyQwen3Spec {
        hidden: 32,
        inter: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        max_pos: 512,
        extra_cfg: "",
    };
    write_tiny_qwen3_model(tmp.path(), &spec)?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "split-qwen3-cpu".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "split-qwen3-auto".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;

    let shared_doc = "a b c d e f g h ".repeat(10); // > 80 tokens
    let msgs_q_a = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: format!("{shared_doc} question alpha x y z"),
    }];
    let msgs_q_b = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: format!("{shared_doc} question beta m n o p"),
    }];
    let params = greedy_params(4);
    let cancel = Arc::new(AtomicBool::new(false));

    for (label, model, dev) in [("cpu", &cpu_model, &cpu_dev), ("auto", &auto_model, &auto_dev)] {
        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let env = EngineSubmitEnvelope {
            cache_salt: format!("shared-doc-{label}"),
            no_disk_cache: false,
            ..Default::default()
        };

        let out_a = model.generate_chat(
            dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs_q_a,
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(out_a.radix_hit_tokens, 0);
        assert!(out_a.prompt_tokens >= 80);

        let prep_b = model.prepare_chat(&msgs_q_b, false, None, None, None)?;
        let queued_b = QueuedRequest {
            request_id: 2,
            priority: RequestPriority::Normal,
            cache_salt: env.cache_salt.clone(),
            model_id: model.model_id.clone(),
            prompt_tokens: prep_b.tokens().to_vec(),
            matched_prefix_len: 0,
            enqueue_step: 1,
            no_disk_cache: false,
        };
        let estimated_hit = model.matched_tokens(&radix, &queued_b);
        assert!(
            estimated_hit >= 64,
            "{label} PrefixLookup::matched_tokens should report >= 64 shared tokens, got {estimated_hit}"
        );

        let out_b = model.generate_prepared_chat(
            &GenerateChatRequest {
                messages: &msgs_q_b,
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            None,
            prep_b,
            None,
            &radix,
            |_| {},
        )?;
        let cold_b = cold_uncached_chat(
            model,
            dev,
            &msgs_q_b,
            4,
            &format!("cold-shared-doc-{label}"),
        )?;

        assert!(
            out_b.radix_hit_tokens >= 64,
            "{label} diverging Question B must reuse >= 64 shared prefix tokens, got {}",
            out_b.radix_hit_tokens
        );
        if model.active_execution_backend() == AccelBackend::Cpu {
            assert_eq!(
                out_b.radix_hit_tokens % KV_BLOCK_SIZE,
                0,
                "RadixPrefixCache split hit must align to KV_BLOCK_SIZE={KV_BLOCK_SIZE}"
            );
        }
        assert_eq!(
            out_b.text, cold_b.text,
            "{label} block-split Question B must match cold run bit-exact"
        );
    }
    Ok(())
}

#[test]
fn gdn_gpu_multiturn_exact_extension_reuse_and_diverge_reset_parity() -> TestResult {
    let gdn_dir = tempfile::tempdir()?;
    write_tiny_gdn_hybrid_model(gdn_dir.path())?;
    let gdn_arch = ModelArchConfig::from_model_dir(gdn_dir.path())?;

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let gdn_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "gdn-gpu-reuse".to_owned(),
        gdn_dir.path(),
        None,
        gdn_arch,
        QuantizationMode::W4Hadamard,
    )?;

    let radix = RadixPrefixCache::new(auto_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = greedy_params(3);
    let env = EngineSubmitEnvelope {
        cache_salt: "gdn-gpu-salt".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };

    // Turn 1: cold start
    let mut history = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "a b c d e f".to_owned(),
    }];
    let hist_t1 = history.clone();
    let t1 = gdn_auto.generate_chat(
        &auto_dev,
        &radix,
        &GenerateChatRequest {
            messages: &history,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert_eq!(t1.radix_hit_tokens, 0);

    // Turn 2: exact extension of Turn 1 -> must hit GDN GPU/Auto slot prefix (`radix_hit_tokens > 0`)
    history.push(ChatMessageInput {
        role: "assistant".to_owned(),
        content: t1.text.clone(),
    });
    history.push(ChatMessageInput {
        role: "user".to_owned(),
        content: "g h i j".to_owned(),
    });
    let hist_t2 = history.clone();
    let prep_t2 = gdn_auto.prepare_chat(&history, false, None, None, None)?;
    let queued_t2 = QueuedRequest {
        request_id: 2,
        priority: RequestPriority::Normal,
        cache_salt: env.cache_salt.clone(),
        model_id: gdn_auto.model_id.clone(),
        prompt_tokens: prep_t2.tokens().to_vec(),
        matched_prefix_len: 0,
        enqueue_step: 1,
        no_disk_cache: false,
    };
    let lookup_t2 = gdn_auto.matched_tokens(&radix, &queued_t2);
    assert!(lookup_t2 > 0, "GDN PrefixLookup must report exact-extension hit > 0");
    let t2 = gdn_auto.generate_prepared_chat(
        &GenerateChatRequest {
            messages: &history,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        None,
        prep_t2,
        None,
        &radix,
        |_| {},
    )?;
    assert!(
        t2.radix_hit_tokens > 0,
        "Turn 2 GDN must hit prior slot/anchor prefix, got 0"
    );
    assert_eq!(t2.radix_hit_tokens, lookup_t2);

    // Turn 3: exact extension of Turn 2 -> monotonic prefix hit increase
    history.push(ChatMessageInput {
        role: "assistant".to_owned(),
        content: t2.text.clone(),
    });
    history.push(ChatMessageInput {
        role: "user".to_owned(),
        content: "k l m n".to_owned(),
    });
    let hist_t3 = history.clone();
    let t3 = gdn_auto.generate_chat(
        &auto_dev,
        &radix,
        &GenerateChatRequest {
            messages: &history,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        |_| {},
    )?;
    assert!(
        t3.radix_hit_tokens > t2.radix_hit_tokens,
        "Turn 3 GDN hit ({}) must exceed Turn 2 hit ({})",
        t3.radix_hit_tokens,
        t2.radix_hit_tokens
    );

    // Diverging prompt on the SAME `cache_salt`: MUST reset cleanly to 0
    let diverge_msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "z y x w v u".to_owned(),
    }];
    let prep_div = gdn_auto.prepare_chat(&diverge_msgs, false, None, None, None)?;
    let queued_div = QueuedRequest {
        request_id: 4,
        priority: RequestPriority::Normal,
        cache_salt: env.cache_salt.clone(),
        model_id: gdn_auto.model_id.clone(),
        prompt_tokens: prep_div.tokens().to_vec(),
        matched_prefix_len: 0,
        enqueue_step: 3,
        no_disk_cache: false,
    };
    assert_eq!(
        gdn_auto.matched_tokens(&radix, &queued_div),
        0,
        "diverging GDN prompt must report 0 matched tokens"
    );
    let div_out = gdn_auto.generate_prepared_chat(
        &GenerateChatRequest {
            messages: &diverge_msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        },
        None,
        prep_div,
        None,
        &radix,
        |_| {},
    )?;
    assert_eq!(
        div_out.radix_hit_tokens, 0,
        "diverging GDN prompt must reset slot cleanly (hit=0)"
    );

    // Verify cold Bit-Exact parity after multi-turn slot reuse completes (avoiding single-slot eviction mid-session)
    let cold_t1 = cold_uncached_chat(&gdn_auto, &auto_dev, &hist_t1, 3, "gdn-gpu-cold-1")?;
    let cold_t2 = cold_uncached_chat(&gdn_auto, &auto_dev, &hist_t2, 3, "gdn-gpu-cold-2")?;
    let cold_t3 = cold_uncached_chat(&gdn_auto, &auto_dev, &hist_t3, 3, "gdn-gpu-cold-3")?;
    let cold_div = cold_uncached_chat(&gdn_auto, &auto_dev, &diverge_msgs, 3, "gdn-gpu-cold-div")?;
    assert_eq!(t1.text, cold_t1.text);
    assert_eq!(t2.text, cold_t2.text);
    assert_eq!(t3.text, cold_t3.text);
    assert_eq!(div_out.text, cold_div.text);
    Ok(())
}

#[test]
fn histate_gdn_anchor_eviction_drops_superseded_before_active_tips() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let make_anchor = |val: f32, pos: usize| {
        let mut layer = GdnLayerState::new(16, 4, 4, 8, 8);
        layer.conv_state.fill(val);
        layer.ssm_state.fill(val);
        GdnAnchorSnapshot {
            token_pos: pos,
            boundary: GdnAnchorBoundary::TurnEnd,
            layers: vec![layer],
            no_disk_cache: false,
            last_used_seq: 0,
        }
    };

    let sess_a_t1: Vec<u32> = (1..=16).collect();
    let sess_a_t2: Vec<u32> = (1..=32).collect();
    let sess_b_tip: Vec<u32> = (101..=116).collect();
    let sess_c_tip: Vec<u32> = (201..=216).collect();

    let anchor_bytes = gdn_anchor_physical_bytes(&sess_a_t2, &make_anchor(1.0, 32));
    let radix = RadixPrefixCache::new(dev, 1, None).with_gdn_anchor_budget_bytes(anchor_bytes * 3);

    radix.insert_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", sess_a_t1.clone(), make_anchor(1.0, 16));
    radix.insert_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", sess_b_tip.clone(), make_anchor(2.0, 16));
    radix.insert_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", sess_a_t2.clone(), make_anchor(3.0, 32));

    // Bump `sess_a_t1` recency via lookup so pure LRU would evict `sess_b_tip` instead of `sess_a_t1`.
    let mut touch_query = sess_a_t1;
    touch_query.push(999);
    let _ = radix.match_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", &touch_query);

    // Budget fits 3 anchors; inserting `sess_c_tip` must evict `sess_a_t1` (superseded intermediate)
    // while retaining `sess_b_tip` and `sess_a_t2` (active tips).
    radix.insert_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", sess_c_tip.clone(), make_anchor(4.0, 16));

    assert_eq!(radix.gdn_anchor_count(), 3);
    assert!(
        radix
            .match_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", &touch_query)
            .is_none(),
        "superseded intermediate anchor must be evicted before active tip anchors"
    );
    let mut q_b = sess_b_tip;
    q_b.push(999);
    let hit_b = radix
        .match_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", &q_b)
        .ok_or("active tip B must survive superseded eviction")?;
    assert!((hit_b.layers[0].ssm_state[0] - 2.0).abs() < 1e-6);

    let mut q_a2 = sess_a_t2;
    q_a2.push(999);
    let hit_a2 = radix
        .match_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", &q_a2)
        .ok_or("active tip A2 must survive superseded eviction")?;
    assert!((hit_a2.layers[0].ssm_state[0] - 3.0).abs() < 1e-6);

    let mut q_c = sess_c_tip;
    q_c.push(999);
    assert!(
        radix
            .match_gdn_anchor_versioned("tenant", "qwen3.5", "fp1", &q_c)
            .is_some()
    );
    Ok(())
}
