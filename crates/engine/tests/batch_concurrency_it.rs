//! Integration tests proving multi-slot continuous batched decode (Dense Full-Attn & GDN Hybrid),
//! mid-batch cancellation safety, and concurrent embedding micro-batching parity on Metal.

#![cfg(target_os = "macos")]

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use prism_engine::error::InferError;
use prism_engine::placement::config::ModelArchConfig;
use prism_engine::placement::solver::solve_placement;
use prism_engine::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::scheduler::radix::RadixPrefixCache;
use prism_hal::HalDevice;
use prism_hal::metal_graph::PRISM_MAX_KV_SLOTS;
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, KvCacheDtype, ModelSpec, QuantizationMode};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const EOS_TOKEN_ID: u32 = 31;

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * scale / 14.0)
        .collect()
}

fn make_vocab_embeddings(vocab: usize, hidden: usize, seed: usize) -> Vec<f32> {
    let mut embed = vec![0.0f32; vocab * hidden];
    for tok in 0..vocab {
        for dim in 0..hidden {
            let phase = ((tok * 7 + dim * 3 + seed) % 13) as f32 - 6.0;
            let base = if tok >= 27 {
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
            {"id": 27, "content": "<think>", "special": true},
            {"id": 28, "content": "</think>", "special": true},
            {"id": 29, "content": "<|im_start|>", "special": true},
            {"id": 31, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
                "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
                "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
                "y": 24, " ": 25, "\n": 26,
                "<think>": 27, "</think>": 28, "<|im_start|>": 29, "z": 30, "<|im_end|>": 31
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

/// Dense Qwen3 model with `head_dim = 64` so both `forward_batch_tokens` and
/// `prefill_last_hidden_batch` execute native Metal kernels.
fn write_dense_qwen3_hd64_model(dir: &Path, max_pos: usize) -> TestResult {
    let (vocab, h, inter, heads, kv_heads, hd) = (32usize, 128usize, 256usize, 2usize, 1usize, 64usize);
    let kv_dim = kv_heads * hd;
    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": {vocab}, "hidden_size": {h}, "intermediate_size": {inter},
            "num_hidden_layers": 2, "num_attention_heads": {heads}, "num_key_value_heads": {kv_heads},
            "head_dim": {hd}, "max_position_embeddings": {max_pos},
            "tie_word_embeddings": true, "eos_token_id": {EOS_TOKEN_ID}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let ones_h = vec![1.0f32; h];
    let ones_hd = vec![1.0f32; hd];
    let mut tensors = vec![
        ("model.embed_tokens.weight".to_owned(), vec![vocab, h], make_vocab_embeddings(vocab, h, 3)),
        ("model.norm.weight".to_owned(), vec![h], ones_h.clone()),
    ];
    for l in 0..2usize {
        let base = 10 + l * 20;
        tensors.extend([
            (format!("model.layers.{l}.input_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.self_attn.q_proj.weight"), vec![h, h], make_f32(h * h, base, 0.04)),
            (format!("model.layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, base + 2, 0.04)),
            (format!("model.layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, base + 4, 0.04)),
            (format!("model.layers.{l}.self_attn.o_proj.weight"), vec![h, h], make_f32(h * h, base + 6, 0.04)),
            (format!("model.layers.{l}.self_attn.q_norm.weight"), vec![hd], ones_hd.clone()),
            (format!("model.layers.{l}.self_attn.k_norm.weight"), vec![hd], ones_hd.clone()),
            (format!("model.layers.{l}.post_attention_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.mlp.gate_proj.weight"), vec![inter, h], make_f32(inter * h, base + 8, 0.04)),
            (format!("model.layers.{l}.mlp.up_proj.weight"), vec![inter, h], make_f32(inter * h, base + 10, 0.04)),
            (format!("model.layers.{l}.mlp.down_proj.weight"), vec![h, inter], make_f32(h * inter, base + 12, 0.04)),
        ]);
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

fn write_gdn_hybrid_model(dir: &Path) -> TestResult {
    let (vocab, h, inter, hd) = (32usize, 64usize, 128usize, 16usize);
    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5", "tie_word_embeddings": true, "eos_token_id": {EOS_TOKEN_ID},
            "text_config": {{
                "model_type": "qwen3_5_text", "vocab_size": {vocab}, "hidden_size": {h},
                "intermediate_size": {inter}, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": {hd}, "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6, "attn_output_gate": true, "hidden_act": "silu",
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
                "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 16,
                "rope_parameters": {{ "rope_theta": 100000.0, "partial_rotary_factor": 0.5 }}
            }}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let zeros_h = vec![0.0f32; h];
    let zeros_hd = vec![0.0f32; hd];
    let ones_hd = vec![1.0f32; hd];
    let tensors = vec![
        ("model.language_model.embed_tokens.weight".to_owned(), vec![vocab, h], make_vocab_embeddings(vocab, h, 9)),
        ("model.language_model.norm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.0.input_layernorm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight".to_owned(), vec![128, h], make_f32(128 * h, 2, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight".to_owned(), vec![h, h], make_f32(h * h, 3, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight".to_owned(), vec![4, h], make_f32(4 * h, 4, 0.03)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight".to_owned(), vec![4, h], make_f32(4 * h, 5, 0.03)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 6, 0.03)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight".to_owned(), vec![128, 1, 4], make_f32(128 * 4, 7, 0.05)),
        ("model.language_model.layers.0.linear_attn.A_log".to_owned(), vec![4], make_f32(4, 8, 0.05)),
        ("model.language_model.layers.0.linear_attn.dt_bias".to_owned(), vec![4], make_f32(4, 9, 0.05)),
        ("model.language_model.layers.0.linear_attn.norm.weight".to_owned(), vec![hd], ones_hd),
        ("model.language_model.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.0.mlp.gate_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 10, 0.03)),
        ("model.language_model.layers.0.mlp.up_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 11, 0.03)),
        ("model.language_model.layers.0.mlp.down_proj.weight".to_owned(), vec![h, inter], make_f32(h * inter, 12, 0.03)),
        ("model.language_model.layers.1.input_layernorm.weight".to_owned(), vec![h], zeros_h.clone()),
        ("model.language_model.layers.1.self_attn.q_proj.weight".to_owned(), vec![128, h], make_f32(128 * h, 13, 0.03)),
        ("model.language_model.layers.1.self_attn.k_proj.weight".to_owned(), vec![32, h], make_f32(32 * h, 14, 0.03)),
        ("model.language_model.layers.1.self_attn.v_proj.weight".to_owned(), vec![32, h], make_f32(32 * h, 15, 0.03)),
        ("model.language_model.layers.1.self_attn.o_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 16, 0.03)),
        ("model.language_model.layers.1.self_attn.q_norm.weight".to_owned(), vec![hd], zeros_hd.clone()),
        ("model.language_model.layers.1.self_attn.k_norm.weight".to_owned(), vec![hd], zeros_hd),
        ("model.language_model.layers.1.post_attention_layernorm.weight".to_owned(), vec![h], zeros_h),
        ("model.language_model.layers.1.mlp.gate_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 17, 0.03)),
        ("model.language_model.layers.1.mlp.up_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 18, 0.03)),
        ("model.language_model.layers.1.mlp.down_proj.weight".to_owned(), vec![h, inter], make_f32(h * inter, 19, 0.03)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

fn load_metal_model(
    dev: &HalDevice,
    dir: &Path,
    model_id: &str,
    max_ctx: u32,
) -> Result<Arc<CausalLmModel>, Box<dyn std::error::Error>> {
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let spec = ModelSpec {
        id: model_id.to_owned(),
        aliases: Vec::new(),
        path: dir.display().to_string(),
        task: Default::default(),
        quantization: QuantizationMode::W8HadamardAuto,
        kv_cache_dtype: KvCacheDtype::Int8,
        residency: Default::default(),
        max_context_len: max_ctx,
        sla_min_kv_tokens: max_ctx,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let mut placement = solve_placement(dev.info(), &Default::default(), &spec, &arch);
    placement.resolved_quantization = QuantizationMode::W8HadamardAuto;
    let model = CausalLmModel::load_with_placement(
        dev,
        dir,
        None,
        arch,
        &spec,
        placement,
        Some(max_ctx as usize),
    )?;
    Ok(Arc::new(model))
}

fn run_single_chat(
    model: &CausalLmModel,
    radix: &RadixPrefixCache,
    prompt: &str,
    salt: &str,
    params: &SamplingParams,
    cancel: &Arc<AtomicBool>,
    mut on_delta: impl FnMut(&str),
) -> Result<(String, usize), InferError> {
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: prompt.to_owned(),
    }];
    let prepared = model.prepare_chat(&msgs, false, None, None, None)?;
    let env = EngineSubmitEnvelope {
        cache_salt: salt.to_owned(),
        no_disk_cache: true,
        ..Default::default()
    };
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params,
        envelope: &env,
        cancel,
    };
    let out = model.generate_prepared_chat(&req, None, prepared, None, radix, &mut on_delta)?;
    Ok((out.text, out.completion_tokens))
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[test]
fn dense_4_way_concurrent_batched_decode_matches_sequential_and_handles_cancel() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    assert_eq!(dev.backend(), AccelBackend::Metal);
    let tmp = tempfile::tempdir()?;
    write_dense_qwen3_hd64_model(tmp.path(), 256)?;
    let model = load_metal_model(&dev, tmp.path(), "dense-batch-it", 256)?;
    let graph = model.metal_graph().ok_or("expected MetalCausalGraph")?;
    assert_eq!(graph.kv_slot_count(), PRISM_MAX_KV_SLOTS);
    let expected_max_in_flight = if model.phase2_status().paged_kv_enabled {
        model.phase2_status().max_paged_seqs as usize
    } else {
        PRISM_MAX_KV_SLOTS as usize
    };
    assert_eq!(model.max_in_flight_requests(), expected_max_in_flight);

    let radix = Arc::new(RadixPrefixCache::new(dev.clone(), 16, None));
    let prompts = [
        "a b c d e f",
        "g h i j k l m",
        "n o p q r s t u",
        "v w x y a c e g",
    ];

    for (label, params) in [
        (
            "greedy",
            SamplingParams {
                max_tokens: 24,
                temperature: 0.0,
                seed: 7,
                ..Default::default()
            },
        ),
        (
            "sampled",
            SamplingParams {
                max_tokens: 20,
                temperature: 0.7,
                top_p: 0.9,
                top_k: 16,
                seed: 42,
                ..Default::default()
            },
        ),
    ] {
        // Sequential baseline
        let mut seq_outputs = Vec::with_capacity(prompts.len());
        let no_cancel = Arc::new(AtomicBool::new(false));
        for (i, prompt) in prompts.iter().enumerate() {
            let res = run_single_chat(
                &model,
                &radix,
                prompt,
                &format!("seq-{label}-{i}"),
                &params,
                &no_cancel,
                |_| {},
            )?;
            seq_outputs.push(res);
        }

        // 4-way concurrent batched decode
        let before_stats = model.batched_decode_stats();
        let barrier = Arc::new(Barrier::new(prompts.len()));
        let mut handles = Vec::with_capacity(prompts.len());
        for (i, prompt) in prompts.iter().enumerate() {
            let model_c = Arc::clone(&model);
            let radix_c = Arc::clone(&radix);
            let barrier_c = Arc::clone(&barrier);
            let prompt_s = (*prompt).to_owned();
            let salt = format!("conc-{label}-{i}");
            let params_c = params.clone();
            handles.push(thread::spawn(move || {
                let cancel = Arc::new(AtomicBool::new(false));
                let mut streamed = String::new();
                barrier_c.wait();
                let res = run_single_chat(
                    &model_c,
                    &radix_c,
                    &prompt_s,
                    &salt,
                    &params_c,
                    &cancel,
                    |d| streamed.push_str(d),
                );
                res.map(|(text, toks)| {
                    assert_eq!(text, streamed, "streamed delta text must match final text");
                    (text, toks)
                })
            }));
        }
        let mut conc_outputs = Vec::with_capacity(prompts.len());
        for h in handles {
            conc_outputs.push(h.join().map_err(|_| "worker thread panicked")??);
        }
        for i in 0..prompts.len() {
            assert_eq!(
                conc_outputs[i], seq_outputs[i],
                "dense {label} prompt {i} concurrent output diverged from sequential baseline"
            );
        }
        let after_stats = model.batched_decode_stats();
        assert!(
            after_stats.batched_steps_total > before_stats.batched_steps_total,
            "expected dense {label} concurrent run to execute forward_batch_tokens (before={before_stats:?}, after={after_stats:?})"
        );
    }

    // Mid-batch cancellation safety: cancel thread 0 after 2 deltas, ensure threads 1..3 finish cleanly with exact output.
    let cancel_params = SamplingParams {
        max_tokens: 32,
        temperature: 0.0,
        seed: 11,
        ..Default::default()
    };
    let no_cancel = Arc::new(AtomicBool::new(false));
    let mut expected_survivors = Vec::new();
    for (i, prompt) in prompts.iter().enumerate().skip(1) {
        expected_survivors.push(run_single_chat(
            &model,
            &radix,
            prompt,
            &format!("surv-seq-{i}"),
            &cancel_params,
            &no_cancel,
            |_| {},
        )?);
    }
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let mut handles = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let model_c = Arc::clone(&model);
        let radix_c = Arc::clone(&radix);
        let barrier_c = Arc::clone(&barrier);
        let prompt_s = (*prompt).to_owned();
        let params_c = cancel_params.clone();
        handles.push(thread::spawn(move || {
            let cancel = Arc::new(AtomicBool::new(false));
            let cancel_cb = Arc::clone(&cancel);
            let deltas = AtomicUsize::new(0);
            barrier_c.wait();
            run_single_chat(
                &model_c,
                &radix_c,
                &prompt_s,
                &format!("surv-conc-{i}"),
                &params_c,
                &cancel,
                |_| {
                    if i == 0 && deltas.fetch_add(1, Ordering::AcqRel) >= 1 {
                        cancel_cb.store(true, Ordering::Release);
                    }
                },
            )
        }));
    }
    let mut results = Vec::with_capacity(prompts.len());
    for h in handles {
        results.push(h.join().map_err(|_| "cancel worker panicked")?);
    }
    assert!(
        matches!(results[0], Err(InferError::Cancelled)),
        "expected cancelled thread 0 to return Cancelled, got {:?}",
        results[0]
    );
    for (idx, exp) in expected_survivors.into_iter().enumerate() {
        let got = results[idx + 1]
            .as_ref()
            .map_err(|e| format!("survivor thread {} failed: {e}", idx + 1))?;
        assert_eq!(*got, exp, "survivor thread {} output diverged after peer cancel", idx + 1);
    }
    Ok(())
}

#[test]
fn gdn_hybrid_4_way_concurrent_batched_decode_matches_sequential_and_handles_cancel() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    assert_eq!(dev.backend(), AccelBackend::Metal);
    let tmp = tempfile::tempdir()?;
    write_gdn_hybrid_model(tmp.path())?;
    let model = load_metal_model(&dev, tmp.path(), "gdn-batch-it", 256)?;
    let graph = model.metal_graph().ok_or("expected MetalCausalGraph")?;
    assert!(
        graph.kv_slot_count() >= 4,
        "expected multi-slot GDN MetalCausalGraph (>= 4 slots), got {}",
        graph.kv_slot_count()
    );

    let radix = Arc::new(RadixPrefixCache::new(dev.clone(), 16, None));
    let prompts = [
        "a b c d e f",
        "g h i j k l",
        "m n o p q r",
        "s t u v w x y",
    ];
    let params = SamplingParams {
        max_tokens: 24,
        temperature: 0.0,
        seed: 5,
        ..Default::default()
    };

    let no_cancel = Arc::new(AtomicBool::new(false));
    let mut seq_outputs = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        seq_outputs.push(run_single_chat(
            &model,
            &radix,
            prompt,
            &format!("gdn-seq-{i}"),
            &params,
            &no_cancel,
            |_| {},
        )?);
    }

    let before_stats = model.batched_decode_stats();
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let mut handles = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let model_c = Arc::clone(&model);
        let radix_c = Arc::clone(&radix);
        let barrier_c = Arc::clone(&barrier);
        let prompt_s = (*prompt).to_owned();
        let params_c = params.clone();
        handles.push(thread::spawn(move || {
            let cancel = Arc::new(AtomicBool::new(false));
            barrier_c.wait();
            run_single_chat(
                &model_c,
                &radix_c,
                &prompt_s,
                &format!("gdn-conc-{i}"),
                &params_c,
                &cancel,
                |_| {},
            )
        }));
    }
    for (i, h) in handles.into_iter().enumerate() {
        let got = h.join().map_err(|_| "gdn worker panicked")??;
        assert_eq!(
            got, seq_outputs[i],
            "GDN hybrid prompt {i} concurrent batched output diverged from sequential baseline"
        );
    }
    let after_stats = model.batched_decode_stats();
    assert!(
        after_stats.batched_steps_total > before_stats.batched_steps_total,
        "expected GDN hybrid concurrent run to execute forward_batch_tokens (before={before_stats:?}, after={after_stats:?})"
    );

    // Mid-batch cancellation on GDN hybrid
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let mut handles = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let model_c = Arc::clone(&model);
        let radix_c = Arc::clone(&radix);
        let barrier_c = Arc::clone(&barrier);
        let prompt_s = (*prompt).to_owned();
        let params_c = params.clone();
        handles.push(thread::spawn(move || {
            let cancel = Arc::new(AtomicBool::new(false));
            let cancel_cb = Arc::clone(&cancel);
            let deltas = AtomicUsize::new(0);
            barrier_c.wait();
            run_single_chat(
                &model_c,
                &radix_c,
                &prompt_s,
                &format!("gdn-cancel-{i}"),
                &params_c,
                &cancel,
                |_| {
                    if i == 0 && deltas.fetch_add(1, Ordering::AcqRel) >= 1 {
                        cancel_cb.store(true, Ordering::Release);
                    }
                },
            )
        }));
    }
    let mut cancel_res = Vec::with_capacity(prompts.len());
    for h in handles {
        cancel_res.push(h.join().map_err(|_| "gdn cancel worker panicked")?);
    }
    assert!(
        matches!(cancel_res[0], Err(InferError::Cancelled)),
        "expected cancelled GDN thread 0 to return Cancelled, got {:?}",
        cancel_res[0]
    );
    for (i, expected) in seq_outputs.iter().enumerate().skip(1) {
        let got = cancel_res[i]
            .as_ref()
            .map_err(|e| format!("GDN survivor thread {i} failed: {e}"))?;
        assert_eq!(got, expected, "GDN survivor thread {i} diverged after peer cancel");
    }
    Ok(())
}

#[test]
fn concurrent_4_way_embedding_microbatch_matches_sequential_cosine_parity() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    assert_eq!(dev.backend(), AccelBackend::Metal);
    let tmp = tempfile::tempdir()?;
    write_dense_qwen3_hd64_model(tmp.path(), 256)?;
    let model = load_metal_model(&dev, tmp.path(), "embed-batch-it", 256)?;

    let inputs = [
        ("a b c d e f g", false),
        ("h i j k l m n o p", true),
        ("q r s t u v", false),
        ("w x y z a c e g i k m", true),
    ];

    let mut seq_embs = Vec::with_capacity(inputs.len());
    for &(text, no_disk) in &inputs {
        let (vec, tok_cnt) = model.embed_last_token_with_policy(text, no_disk)?;
        assert!(tok_cnt > 0);
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit L2 norm, got {norm}");
        seq_embs.push((vec, tok_cnt));
    }

    let before_stats = model.embed_batch_stats();
    for _round in 0..4 {
        let barrier = Arc::new(Barrier::new(inputs.len()));
        let mut handles = Vec::with_capacity(inputs.len());
        for &(text, no_disk) in &inputs {
            let model_c = Arc::clone(&model);
            let barrier_c = Arc::clone(&barrier);
            let text_s = text.to_owned();
            handles.push(thread::spawn(move || {
                barrier_c.wait();
                model_c.embed_last_token_with_policy(&text_s, no_disk)
            }));
        }
        for (i, h) in handles.into_iter().enumerate() {
            let (vec, tok_cnt) = h.join().map_err(|_| "embed worker panicked")??;
            assert_eq!(tok_cnt, seq_embs[i].1);
            let sim = cosine_sim(&vec, &seq_embs[i].0);
            assert!(
                sim > 0.9999,
                "concurrent embedding {i} cosine similarity too low: {sim}"
            );
        }
    }
    let after_stats = model.embed_batch_stats();
    assert!(
        after_stats.batched_calls_total > before_stats.batched_calls_total,
        "expected concurrent embeddings to execute prefill_last_hidden_batch (before={before_stats:?}, after={after_stats:?})"
    );
    Ok(())
}

fn write_resident_sparse_moe_model(dir: &Path) -> TestResult {
    let (vocab, h, moe_inter, heads, kv_heads, hd) = (32usize, 128usize, 64usize, 2usize, 1usize, 64usize);
    let kv_dim = kv_heads * hd;
    let num_experts = 4usize;
    let top_k = 2usize;
    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {h},
            "intermediate_size": {moe_inter},
            "moe_intermediate_size": {moe_inter},
            "shared_expert_intermediate_size": {moe_inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {hd},
            "max_position_embeddings": 256,
            "tie_word_embeddings": true,
            "eos_token_id": {EOS_TOKEN_ID},
            "num_experts": {num_experts},
            "num_experts_per_tok": {top_k}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let ones_h = vec![1.0f32; h];
    let mut tensors = vec![
        ("model.embed_tokens.weight".to_owned(), vec![vocab, h], make_vocab_embeddings(vocab, h, 17)),
        ("model.norm.weight".to_owned(), vec![h], ones_h.clone()),
    ];
    for l in 0..2usize {
        let base = 40 + l * 30;
        tensors.extend([
            (format!("model.layers.{l}.input_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.self_attn.q_proj.weight"), vec![h, h], make_f32(h * h, base, 0.03)),
            (format!("model.layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, base + 2, 0.03)),
            (format!("model.layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, base + 4, 0.03)),
            (format!("model.layers.{l}.self_attn.o_proj.weight"), vec![h, h], make_f32(h * h, base + 6, 0.03)),
            (format!("model.layers.{l}.post_attention_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.mlp.gate.weight"), vec![num_experts, h], make_f32(num_experts * h, base + 8, 0.06)),
            (
                format!("model.layers.{l}.mlp.experts.gate_up_proj"),
                vec![num_experts, moe_inter * 2, h],
                make_f32(num_experts * moe_inter * 2 * h, base + 10, 0.03),
            ),
            (
                format!("model.layers.{l}.mlp.experts.down_proj"),
                vec![num_experts, h, moe_inter],
                make_f32(num_experts * h * moe_inter, base + 12, 0.03),
            ),
            (format!("model.layers.{l}.mlp.shared_expert.gate_proj.weight"), vec![moe_inter, h], make_f32(moe_inter * h, base + 14, 0.03)),
            (format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"), vec![moe_inter, h], make_f32(moe_inter * h, base + 16, 0.03)),
            (format!("model.layers.{l}.mlp.shared_expert.down_proj.weight"), vec![h, moe_inter], make_f32(h * moe_inter, base + 18, 0.03)),
            (format!("model.layers.{l}.mlp.shared_expert_gate.weight"), vec![1, h], make_f32(h, base + 20, 0.2)),
        ]);
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

fn write_gemma4_ple_model(dir: &Path) -> TestResult {
    let (vocab, h, inter, ple_dim, heads, kv_heads, hd) =
        (32usize, 128usize, 128usize, 64usize, 2usize, 1usize, 64usize);
    let num_layers = 2usize;
    let kv_dim = kv_heads * hd;
    let total_ple = num_layers * ple_dim;
    write_test_tokenizer(dir)?;
    let cfg = format!(
        r#"{{
            "model_type": "gemma4_text",
            "architectures": ["Gemma4ForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {num_layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {hd},
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size_per_layer_input": {ple_dim},
            "layer_types": ["full_attention", "full_attention"],
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": true,
            "eos_token_id": {EOS_TOKEN_ID}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;
    let ones_h = vec![1.0f32; h];
    let ones_hd = vec![1.0f32; hd];
    let ones_ple = vec![1.0f32; ple_dim];
    let mut tensors = vec![
        ("model.embed_tokens.weight".to_owned(), vec![vocab, h], make_vocab_embeddings(vocab, h, 23)),
        ("model.embed_tokens_per_layer.weight".to_owned(), vec![vocab, total_ple], make_f32(vocab * total_ple, 25, 0.08)),
        ("model.per_layer_model_projection.weight".to_owned(), vec![total_ple, h], make_f32(total_ple * h, 27, 0.03)),
        ("model.per_layer_projection_norm.weight".to_owned(), vec![ple_dim], ones_ple),
        ("model.norm.weight".to_owned(), vec![h], ones_h.clone()),
    ];
    for l in 0..num_layers {
        let base = 70 + l * 30;
        tensors.extend([
            (format!("model.layers.{l}.input_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.self_attn.q_proj.weight"), vec![h, h], make_f32(h * h, base, 0.03)),
            (format!("model.layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, base + 2, 0.03)),
            (format!("model.layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, base + 4, 0.03)),
            (format!("model.layers.{l}.self_attn.o_proj.weight"), vec![h, h], make_f32(h * h, base + 6, 0.03)),
            (format!("model.layers.{l}.self_attn.q_norm.weight"), vec![hd], ones_hd.clone()),
            (format!("model.layers.{l}.self_attn.k_norm.weight"), vec![hd], ones_hd.clone()),
            (format!("model.layers.{l}.post_attention_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.pre_feedforward_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.post_feedforward_layernorm.weight"), vec![h], ones_h.clone()),
            (format!("model.layers.{l}.mlp.gate_proj.weight"), vec![inter, h], make_f32(inter * h, base + 8, 0.03)),
            (format!("model.layers.{l}.mlp.up_proj.weight"), vec![inter, h], make_f32(inter * h, base + 10, 0.03)),
            (format!("model.layers.{l}.mlp.down_proj.weight"), vec![h, inter], make_f32(h * inter, base + 12, 0.03)),
            (format!("model.layers.{l}.per_layer_input_gate.weight"), vec![ple_dim, h], make_f32(ple_dim * h, base + 14, 0.03)),
            (format!("model.layers.{l}.per_layer_projection.weight"), vec![h, ple_dim], make_f32(h * ple_dim, base + 16, 0.03)),
            (format!("model.layers.{l}.post_per_layer_input_norm.weight"), vec![h], ones_h.clone()),
        ]);
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

#[test]
fn resident_sparse_moe_4_way_concurrent_batched_decode_matches_sequential() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    assert_eq!(dev.backend(), AccelBackend::Metal);
    let tmp = tempfile::tempdir()?;
    write_resident_sparse_moe_model(tmp.path())?;
    let model = load_metal_model(&dev, tmp.path(), "moe-batch-it", 256)?;
    let graph = model.metal_graph().ok_or("expected MetalCausalGraph")?;
    assert!(
        graph.kv_slot_count() >= 4,
        "expected multi-slot resident MoE MetalCausalGraph (>= 4 slots), got {}",
        graph.kv_slot_count()
    );

    let radix = Arc::new(RadixPrefixCache::new(dev.clone(), 16, None));
    let prompts = [
        "a b c d e f",
        "g h i j k l m",
        "n o p q r s t u",
        "v w x y a c e g",
    ];
    let params = SamplingParams {
        max_tokens: 20,
        temperature: 0.0,
        seed: 13,
        ..Default::default()
    };

    let no_cancel = Arc::new(AtomicBool::new(false));
    let mut seq_outputs = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        seq_outputs.push(run_single_chat(
            &model,
            &radix,
            prompt,
            &format!("moe-seq-{i}"),
            &params,
            &no_cancel,
            |_| {},
        )?);
    }

    let before_stats = model.batched_decode_stats();
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let mut handles = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let model_c = Arc::clone(&model);
        let radix_c = Arc::clone(&radix);
        let barrier_c = Arc::clone(&barrier);
        let prompt_s = (*prompt).to_owned();
        let params_c = params.clone();
        handles.push(thread::spawn(move || {
            let cancel = Arc::new(AtomicBool::new(false));
            let mut streamed = String::new();
            barrier_c.wait();
            let res = run_single_chat(
                &model_c,
                &radix_c,
                &prompt_s,
                &format!("moe-conc-{i}"),
                &params_c,
                &cancel,
                |d| streamed.push_str(d),
            );
            res.map(|(text, toks)| {
                assert_eq!(text, streamed, "streamed delta text must match final text");
                (text, toks)
            })
        }));
    }
    for (i, h) in handles.into_iter().enumerate() {
        let got = h.join().map_err(|_| "moe worker panicked")??;
        assert_eq!(
            got, seq_outputs[i],
            "resident MoE prompt {i} concurrent batched output diverged from sequential baseline"
        );
    }
    let after_stats = model.batched_decode_stats();
    assert!(
        after_stats.batched_steps_total > before_stats.batched_steps_total,
        "expected resident MoE concurrent run to execute forward_batch_tokens (before={before_stats:?}, after={after_stats:?})"
    );
    Ok(())
}

#[test]
fn gemma4_ple_gpu_table_matches_cpu_for_async_and_batched_decode() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    assert_eq!(dev.backend(), AccelBackend::Metal);
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let tmp = tempfile::tempdir()?;
    write_gemma4_ple_model(tmp.path())?;

    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "gemma4-ple-cpu".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let model = load_metal_model(&dev, tmp.path(), "gemma4-ple-gpu", 256)?;
    let graph = model.metal_graph().ok_or("expected MetalCausalGraph for Gemma4 PLE")?;
    assert!(
        graph.has_gpu_ple_table(),
        "expected Gemma4 PLE table to attach on GPU"
    );
    assert!(
        graph.supports_async_device_sampling(),
        "expected async device sampling enabled on Metal"
    );
    assert!(
        graph.kv_slot_count() >= 4,
        "expected multi-slot Gemma4 PLE MetalCausalGraph (>= 4 slots), got {}",
        graph.kv_slot_count()
    );

    let radix = Arc::new(RadixPrefixCache::new(dev.clone(), 16, None));
    let cpu_radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let prompts = [
        "a b c d e f",
        "g h i j k l m",
        "n o p q r s t u",
        "v w x y a c e g",
    ];
    let params = SamplingParams {
        max_tokens: 16,
        temperature: 0.0,
        seed: 19,
        ..Default::default()
    };

    // 1) CPU reference vs c=1 Metal GPU-resident PLE (uses prefill_tokens + async decode!)
    let no_cancel = Arc::new(AtomicBool::new(false));
    let mut seq_outputs = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: (*prompt).to_owned(),
        }];
        let env = EngineSubmitEnvelope {
            cache_salt: format!("ple-cpu-{i}"),
            no_disk_cache: true,
            ..Default::default()
        };
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &no_cancel,
        };
        let cpu_out = cpu_model.generate_chat(&cpu_dev, &cpu_radix, &req, |_| {})?;
        let gpu_out = run_single_chat(
            &model,
            &radix,
            prompt,
            &format!("ple-seq-{i}"),
            &params,
            &no_cancel,
            |_| {},
        )?;
        assert_eq!(
            gpu_out.0, cpu_out.text,
            "Gemma4 PLE c=1 GPU-resident output diverged from CPU reference on prompt {i}"
        );
        seq_outputs.push(gpu_out);
    }

    // 2) c=4 concurrent batched decode with GPU-resident PLE (ple_tok: None)
    let before_stats = model.batched_decode_stats();
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let mut handles = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let model_c = Arc::clone(&model);
        let radix_c = Arc::clone(&radix);
        let barrier_c = Arc::clone(&barrier);
        let prompt_s = (*prompt).to_owned();
        let params_c = params.clone();
        handles.push(thread::spawn(move || {
            let cancel = Arc::new(AtomicBool::new(false));
            let mut streamed = String::new();
            barrier_c.wait();
            let res = run_single_chat(
                &model_c,
                &radix_c,
                &prompt_s,
                &format!("ple-conc-{i}"),
                &params_c,
                &cancel,
                |d| streamed.push_str(d),
            );
            res.map(|(text, toks)| {
                assert_eq!(text, streamed, "streamed delta text must match final text");
                (text, toks)
            })
        }));
    }
    for (i, h) in handles.into_iter().enumerate() {
        let got = h.join().map_err(|_| "gemma4 ple worker panicked")??;
        assert_eq!(
            got, seq_outputs[i],
            "Gemma4 PLE c=4 concurrent batched output diverged from c=1 baseline on prompt {i}"
        );
    }
    let after_stats = model.batched_decode_stats();
    assert!(
        after_stats.batched_steps_total > before_stats.batched_steps_total,
        "expected Gemma4 PLE c=4 run to execute forward_batch_tokens (before={before_stats:?}, after={after_stats:?})"
    );
    Ok(())
}
