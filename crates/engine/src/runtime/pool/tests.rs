use prism_protocol::{AccelBackend, KvCacheDtype, ModelTaskKind, QuantizationMode};

use super::*;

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
            serde_json::Value::Array(
                shape.iter().map(|&d| serde_json::Value::from(d)).collect(),
            ),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![start.into(), end.into()]),
        );
        header.insert((*name).to_owned(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

#[test]
fn pool_embed_text_and_rerank_document_support_causal_models_and_residency()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 512,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ],
    )?;

    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let pool = ModelPool::new(dev, HardwareConfig::default());
    let spec = ModelSpec {
        id: "qwen3-causal-pool".to_owned(),
        aliases: vec!["embed-alias".to_owned()],
        path: dir.to_string_lossy().into_owned(),
        task: ModelTaskKind::Embedding,
        quantization: QuantizationMode::W4Hadamard,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 512,
        sla_min_kv_tokens: 512,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let mut cold = spec.clone();
    cold.id = "on-demand".to_owned();
    cold.aliases.clear();
    cold.residency = ResidencyMode::OnDemand;
    cold.idle_unload_secs = Some(2);
    let initial = pool.load_model(cold, None);
    assert_eq!(initial.runtime_status, EngineRuntimeStatus::Sleeping);
    assert!(pool.weight_fingerprint("on-demand").is_none());
    let first = pool.get_causal("on-demand")?;
    let other = pool.get_causal("on-demand")?;
    assert!(Arc::ptr_eq(&first, &other));
    let now = std::time::Instant::now();
    pool.unload_idle_at(now + std::time::Duration::from_secs(10));
    assert_eq!(pool.list_states()[0].runtime_status, EngineRuntimeStatus::Ready);
    drop((first, other));
    pool.unload_idle_at(now + std::time::Duration::from_secs(11));
    pool.unload_idle_at(now + std::time::Duration::from_secs(12));
    assert_eq!(pool.list_states()[0].runtime_status, EngineRuntimeStatus::Ready);
    pool.unload_idle_at(now + std::time::Duration::from_secs(13));
    assert_eq!(pool.list_states()[0].runtime_status, EngineRuntimeStatus::Sleeping);
    let _awake = pool.get_causal("on-demand")?;
    pool.unload_model("on-demand")?;

    let state = pool.load_model(spec, None);
    assert_eq!(state.runtime_status, EngineRuntimeStatus::Ready);

    let (vec, tok_cnt) = pool.embed_text("embed-alias", "hello world")?;
    assert_eq!(vec.len(), 16);
    assert!(tok_cnt >= 2);
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);

    let score = pool.rerank_document("qwen3-causal-pool", "hello", "world")?;
    assert!((0.0..=1.0).contains(&score) && score.is_finite());

    // Unknown model IDs must return 404 ModelNotFound even when pool has 1 model (no silent wildcard routing)
    assert!(matches!(
        pool.embed_text("wrong-model-id", "hello"),
        Err(InferError::ModelNotFound(_))
    ));

    // Sleep and verify wake-on-demand via embed_text
    pool.set_residency("qwen3-causal-pool", ResidencyMode::OnDemand)?;
    let (vec2, _) = pool.embed_text("qwen3-causal-pool", "hello")?;
    assert_eq!(vec2.len(), 16);
    Ok(())
}

#[test]
fn reconcile_preserves_ready_model_on_failed_hot_reload_and_tracks_real_placement()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir_v1 = tmp.path().join("v1");
    std::fs::create_dir_all(&dir_v1)?;
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 512,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir_v1.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir_v1.join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    write_safetensors(
        &dir_v1.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ],
    )?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = ModelPool::new(
        dev,
        HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            l2_kv_pinned_gb: Some(1),
            moe_pinned_gb: Some(2),
            prism_cache_dir: String::new(),
            prism_max_disk_gb: 0,
            ..HardwareConfig::default()
        },
    );
    assert!(pool.arbitrator().pinned_leased_bytes() <= 1024 * 1024 * 1024);

    let spec_v1 = ModelSpec {
        id: "hot-model".to_owned(),
        aliases: Vec::new(),
        path: dir_v1.to_string_lossy().into_owned(),
        task: ModelTaskKind::Embedding,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp8,
        residency: ResidencyMode::Always,
        max_context_len: 256,
        sla_min_kv_tokens: 256,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let initial = pool.reconcile(vec![ReconcileModelTarget {
        model_id: "hot-model".to_owned(),
        spec: spec_v1.clone(),
    }]);
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].runtime_status, EngineRuntimeStatus::Ready);
    let fp_v1 = pool
        .weight_fingerprint("hot-model")
        .ok_or("missing weight_fingerprint for v1")?;
    let live_dec = pool
        .placement_decision("hot-model")
        .ok_or("missing placement_decision for v1")?;
    // On CPU SequenceKvState, actual_kv_bytes_per_elem is 4 and scale_bytes_per_head is 0 even when Fp8 was configured.
    assert_eq!(live_dec.actual_kv_bytes_per_elem, 4);
    assert_eq!(live_dec.kv_scale_bytes_per_head, 0);

    // Attempt broken hot-reload pointing to non-existent directory
    let mut spec_broken = spec_v1;
    spec_broken.path = tmp.path().join("missing-v2").to_string_lossy().into_owned();
    let reload_res = pool.reconcile(vec![ReconcileModelTarget {
        model_id: "hot-model".to_owned(),
        spec: spec_broken,
    }]);
    assert_eq!(reload_res.len(), 1);
    assert_eq!(reload_res[0].runtime_status, EngineRuntimeStatus::Ready);
    assert!(reload_res[0].message.contains("hot-reload failed"));
    assert!(pool.last_reload_error("hot-model").is_some());

    // Pool MUST keep serving traffic with the original Ready v1 model!
    let states = pool.list_states();
    assert_eq!(states.len(), 1);
    assert_eq!(states[0].runtime_status, EngineRuntimeStatus::Ready);
    assert_eq!(pool.weight_fingerprint("hot-model"), Some(fp_v1));
    let (vec, _) = pool.embed_text("hot-model", "hello world")?;
    assert_eq!(vec.len(), 16);
    Ok(())
}

#[test]
fn offline_batch_mode_allows_sequential_layer_major_scan_over_hdd_and_network_share()
-> Result<(), Box<dyn std::error::Error>> {
    let moe_110b_json = r#"{
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 8192,
        "moe_intermediate_size": 1536,
        "num_experts": 128,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 32768
    }"#;
    let arch = ModelArchConfig::from_json_str(moe_110b_json)?;
    let spec = ModelSpec {
        id: "moe-110b".to_owned(),
        aliases: Vec::new(),
        path: "smb://nas.local/models/moe-110b".to_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::W4Hadamard,
        kv_cache_dtype: KvCacheDtype::Fp8,
        residency: ResidencyMode::Always,
        max_context_len: 8192,
        sla_min_kv_tokens: 8192,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 250,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let hw = HardwareConfig {
        accel_backend: AccelBackend::Cpu,
        l2_kv_pinned_gb: Some(1),
        moe_pinned_gb: Some(2),
        radix_l3_max_gb: 256,
        nvme_expert_staging_slots: 4,
        prism_cache_dir: String::new(),
        prism_max_disk_gb: 0,
        ..HardwareConfig::default()
    };

    let dev_online = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let online_pool = ModelPool::with_run_mode(dev_online, hw.clone(), RunMode::OnlineServe);
    assert_eq!(online_pool.run_mode(), RunMode::OnlineServe);
    let err_hdd = online_pool
        .resolve_placement_decision(&spec, &arch, Some(StorageTierKind::HddRotational))
        .err()
        .ok_or("OnlineServe must reject HddRotational DegradedNvme")?;
    assert!(matches!(err_hdd, InferError::PlacementFused(_)));

    let dev_batch = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let batch_pool = ModelPool::with_run_mode(dev_batch, hw, RunMode::OfflineBatch);
    assert_eq!(batch_pool.run_mode(), RunMode::OfflineBatch);
    for tier in [StorageTierKind::HddRotational, StorageTierKind::NetworkShare] {
        let dec = batch_pool.resolve_placement_decision(&spec, &arch, Some(tier))?;
        assert_eq!(dec.tier, PlacementTier::DegradedNvme);
        assert_eq!(dec.prefetch_depth, 0);
        assert_eq!(dec.cold_expert_prefill_policy, ColdExpertExecutionMode::GpuBatchDma);
        assert_eq!(dec.cold_expert_decode_policy, ColdExpertExecutionMode::GpuBatchDma);
        assert!(dec.reason.contains("offline-batch sequential layer-major scan"));
    }
    Ok(())
}

#[test]
fn model_pool_pressure_yield_sheds_radix_and_expert_cache_and_recovers()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_hal::{OsMemoryPressureLevel, OsMemoryPressureSnapshot};

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let hw = HardwareConfig {
        accel_backend: AccelBackend::Cpu,
        l2_kv_pinned_gb: Some(1),
        moe_pinned_gb: Some(1),
        prism_cache_dir: String::new(),
        prism_max_disk_gb: 0,
        ..HardwareConfig::default()
    };
    let pool = ModelPool::new(dev, hw);
    pool.radix().insert_prefix("s", "m", vec![1, 2, 3], vec![1.0; 1024], true);
    assert!(pool.radix().usage_ratio() > 0.0);

    let expert_cache = Arc::new(Mutex::new(ExpertCachePool::with_expert_bytes(10, 4096)));
    if let Ok(mut ec) = expert_cache.lock() {
        for e in 0..10u16 {
            let (_, handle) = ec.resolve_topk_pinned(0, &[e]);
            ec.release_step_pins(handle);
        }
        assert_eq!(ec.resident_count(), 10);
    }
    if let Ok(mut guard) = pool.models.write() {
        guard.insert(
            "dummy".to_owned(),
            ManagedModelEntry {
                wake: Arc::new(Mutex::new(())),
                prism_override: None,
                idle_since: Mutex::new(None),
                spec: ModelSpec {
                    id: "dummy".to_owned(),
                    aliases: Vec::new(),
                    path: String::new(),
                    task: ModelTaskKind::Chat,
                    quantization: QuantizationMode::Auto,
                    kv_cache_dtype: KvCacheDtype::Fp8,
                    residency: ResidencyMode::Always,
                    max_context_len: 4096,
                    sla_min_kv_tokens: 0,
                    sla_target_tpot_ms: 35,
                    hard_fuse_tpot_ms: 250,
                    mtp_steps: "auto".to_owned(),
                    default_dimensions: None,
                    idle_unload_secs: None,
                    mm_max_images_per_req: None,
                    mm_max_pixels: None,
                    defaults: Default::default(),
                },
                runtime_status: EngineRuntimeStatus::Ready,
                placement_tier: PlacementTier::Optimal,
                est_tpot_ms: 1.0,
                message: String::new(),
                artifact_meta: None,
                placement_decision: None,
                weight_fingerprint: None,
                last_reload_error: None,
                engine: None,
                expert_cache: Some(Arc::clone(&expert_cache)),
                tiered_expert_pool: None,
                _vram_lease: None,
                _ram_lease: None,
            },
        );
    }

    let crit = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Critical,
        available_bytes: 0,
        total_bytes: 1024 * 1024 * 1024,
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: true,
        source_tag: "test_crit".to_owned(),
    };
    let dec = pool.evaluate_memory_pressure_snapshot(&crit, 1_000);
    assert!(matches!(dec, YieldDecision::Shrink { .. }));
    if let Ok(ec) = expert_cache.lock() {
        assert!(ec.resident_count() <= 4);
    }
    if let Ok(gp) = pool.granule_pool().lock() {
        assert!(gp.effective_ceiling_granules() < gp.max_total_granules());
    }
    Ok(())
}

#[test]
fn model_pool_rejects_explicit_requantization_on_gguf_checkpoint()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let gguf_dir = tmp.path().join("gguf_model");
    std::fs::create_dir_all(&gguf_dir)?;
    std::fs::write(gguf_dir.join("model-Q4_K_M.gguf"), b"GGUF")?;
    std::fs::write(
        gguf_dir.join("config.json"),
        r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936,"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":32768}"#,
    )?;

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = ModelPool::new(device, HardwareConfig::default());
    let spec = ModelSpec {
        id: "gguf-requant-forbidden".to_owned(),
        aliases: Vec::new(),
        path: gguf_dir.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::W4Hadamard,
        kv_cache_dtype: KvCacheDtype::Fp8,
        residency: ResidencyMode::Always,
        max_context_len: 4096,
        sla_min_kv_tokens: 0,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 250,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let state = pool.load_model(spec, None);
    assert_eq!(state.runtime_status, EngineRuntimeStatus::Failed);
    assert!(
        state.message.contains("native GGML quantization"),
        "unexpected failure message: {}",
        state.message
    );
    Ok(())
}

#[test]
fn pool_upsert_list_specs_and_unload_are_incremental_and_sorted()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir_a = tmp.path().join("alpha");
    let dir_z = tmp.path().join("zeta");
    for dir in [&dir_a, &dir_z] {
        std::fs::create_dir_all(dir)?;
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 512,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], embed),
                ("model.norm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ],
        )?;
    }

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = ModelPool::new(dev, HardwareConfig::default());
    let make_spec = |id: &str, dir: &Path, residency: ResidencyMode| ModelSpec {
        id: id.to_owned(),
        aliases: Vec::new(),
        path: dir.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency,
        max_context_len: 128,
        sla_min_kv_tokens: 128,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };

    let st_z = pool.upsert_model(ReconcileModelTarget {
        model_id: "zeta".to_owned(),
        spec: make_spec("zeta", &dir_z, ResidencyMode::Always),
    });
    assert_eq!(st_z.runtime_status, EngineRuntimeStatus::Ready);
    assert_eq!(pool.total_active_decode_seqs(), 0);

    let st_a = pool.upsert_model(ReconcileModelTarget {
        model_id: "alpha".to_owned(),
        spec: make_spec("alpha", &dir_a, ResidencyMode::OnDemand),
    });
    assert_eq!(st_a.runtime_status, EngineRuntimeStatus::Sleeping);

    let specs = pool.list_specs();
    let spec_ids: Vec<&str> = specs.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(spec_ids, vec!["alpha", "zeta"]);

    let unloaded = pool.unload_model("zeta")?;
    assert_eq!(unloaded.model_id, "zeta");
    assert!(matches!(
        pool.unload_model("zeta"),
        Err(InferError::ModelNotFound(_))
    ));

    let remaining_ids: Vec<String> = pool.list_specs().into_iter().map(|s| s.id).collect();
    assert_eq!(remaining_ids, vec!["alpha".to_owned()]);
    assert_eq!(pool.total_active_decode_seqs(), 0);
    Ok(())
}

#[test]
fn pool_syncs_expert_cache_telemetry_and_reports_cpu_for_frontier_models()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_hal::{OsMemoryPressureLevel, OsMemoryPressureSnapshot};

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = ModelPool::new(dev, HardwareConfig::default());

    // 1. Sync ManagedModelEntry.expert_cache metrics into ModelExpertCacheMetrics & Prometheus.
    let expert_cache = Arc::new(Mutex::new(ExpertCachePool::with_expert_bytes(4, 4096)));
    if let Ok(mut ec) = expert_cache.lock() {
        let (_, h1) = ec.resolve_topk_pinned(0, &[0, 1]);
        ec.release_step_pins(h1);
        let (_, h2) = ec.resolve_topk_pinned(0, &[0, 1]);
        ec.release_step_pins(h2);
    }
    if let Ok(mut guard) = pool.models.write() {
        guard.insert(
            "pool-moe-telemetry".to_owned(),
            ManagedModelEntry {
                wake: Arc::new(Mutex::new(())),
                prism_override: None,
                idle_since: Mutex::new(None),
                spec: ModelSpec {
                    id: "pool-moe-telemetry".to_owned(),
                    aliases: Vec::new(),
                    path: String::new(),
                    task: ModelTaskKind::Chat,
                    quantization: QuantizationMode::Auto,
                    kv_cache_dtype: KvCacheDtype::Fp8,
                    residency: ResidencyMode::Always,
                    max_context_len: 4096,
                    sla_min_kv_tokens: 0,
                    sla_target_tpot_ms: 35,
                    hard_fuse_tpot_ms: 250,
                    mtp_steps: "auto".to_owned(),
                    default_dimensions: None,
                    idle_unload_secs: None,
                    mm_max_images_per_req: None,
                    mm_max_pixels: None,
                    defaults: Default::default(),
                },
                runtime_status: EngineRuntimeStatus::Ready,
                placement_tier: PlacementTier::Optimal,
                est_tpot_ms: 1.0,
                message: String::new(),
                artifact_meta: None,
                placement_decision: None,
                weight_fingerprint: None,
                last_reload_error: None,
                engine: None,
                expert_cache: Some(Arc::clone(&expert_cache)),
                tiered_expert_pool: None,
                _vram_lease: None,
                _ram_lease: None,
            },
        );
    }
    pool.radix().insert_prefix("s", "m", vec![1, 2, 3, 4], vec![1.0; 256], false);
    let crit = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Critical,
        available_bytes: 0,
        total_bytes: 1024 * 1024 * 1024,
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: true,
        source_tag: "test_crit_outcome".to_owned(),
    };
    let outcome = pool.evaluate_memory_pressure_snapshot_with_outcome(&crit, 2_000);
    assert!(matches!(outcome.decision, YieldDecision::Shrink { .. }));
    assert!(outcome.expert_cache_freed_bytes > 0);
    let ec_metrics = pool
        .model_expert_cache_metrics("pool-moe-telemetry")
        .ok_or("missing model_expert_cache_metrics")?;
    assert!(ec_metrics.hit_ratio > 0.0);
    let prom = global_telemetry().render_prometheus();
    assert!(prom.contains("prism_infer_expert_cache_hit_ratio{model=\"pool-moe-telemetry\"}"));
    assert!(prom.contains("prism_infer_state_pool_blocks_total"));
    let _ = pool.unload_model("pool-moe-telemetry");

    // 2. Frontier arch (e.g. MLA / Mamba-2 / iRoPE) resolves honestly to Cpu backend.
    let mla_arch = ModelArchConfig::from_json_str(
        r#"{"model_type":"deepseek_v2","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"kv_lora_rank":32,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":32}"#,
    )?;
    let mla_spec = ModelSpec {
        id: "mla-cpu-honest".to_owned(),
        aliases: Vec::new(),
        path: String::new(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Auto,
        kv_cache_dtype: KvCacheDtype::Fp8,
        residency: ResidencyMode::Always,
        max_context_len: 1024,
        sla_min_kv_tokens: 1024,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 250,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let dec = pool.resolve_placement_decision(&mla_spec, &mla_arch, None)?;
    assert_eq!(dec.active_execution_backend, AccelBackend::Cpu);
    Ok(())
}

#[test]
fn anti_fake_green_three_tier_yield_reclaims_physical_kv_and_ram_experts_with_hysteresis()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let hw = HardwareConfig {
        accel_backend: AccelBackend::Cpu,
        l2_kv_pinned_gb: Some(1),
        moe_pinned_gb: Some(1),
        prism_cache_dir: String::new(),
        prism_max_disk_gb: 0,
        ..HardwareConfig::default()
    };
    let pool = ModelPool::new(dev, hw);

    let dummy_spec = ModelSpec {
        id: "yield-physical-test".to_owned(),
        aliases: Vec::new(),
        path: String::new(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Auto,
        kv_cache_dtype: KvCacheDtype::Fp8,
        residency: ResidencyMode::Always,
        max_context_len: 4096,
        sla_min_kv_tokens: 0,
        sla_target_tpot_ms: 35,
        hard_fuse_tpot_ms: 250,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    if let Ok(mut guard) = pool.models.write() {
        guard.insert(
            "yield-physical-test".to_owned(),
            ManagedModelEntry {
                wake: Arc::new(Mutex::new(())),
                prism_override: None,
                idle_since: Mutex::new(None),
                spec: dummy_spec,
                runtime_status: EngineRuntimeStatus::Ready,
                placement_tier: PlacementTier::Optimal,
                est_tpot_ms: 1.0,
                message: String::new(),
                artifact_meta: None,
                placement_decision: None,
                weight_fingerprint: None,
                last_reload_error: None,
                engine: None,
                expert_cache: None,
                tiered_expert_pool: None,
                _vram_lease: None,
                _ram_lease: None,
            },
        );
    }

    // Sub-check A: metadata-only ExpertCachePool never inflates `physical_reclaimed_bytes`.
    let meta_only_ec = Arc::new(Mutex::new(ExpertCachePool::with_expert_bytes(10, 64 * 1024)));
    if let Ok(mut ec) = meta_only_ec.lock() {
        for e in 0..10u16 {
            let (_, pin) = ec.resolve_topk_pinned(0, &[e]);
            ec.release_step_pins(pin);
        }
    }
    pool.register_expert_cache("yield-physical-test", Arc::clone(&meta_only_ec));

    let total_ram = 16 * 1024 * 1024 * 1024u64;
    let warn_snap = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Warning,
        available_bytes: total_ram / 5,
        total_bytes: total_ram,
        psi_some_avg10: 15.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: false,
        source_tag: "test_warn".to_owned(),
    };
    let warn_out = pool.evaluate_memory_pressure_snapshot_with_outcome(&warn_snap, 1_000);
    assert!(matches!(warn_out.decision, YieldDecision::Shrink { .. }));
    assert!(warn_out.background_work_paused);
    assert!(warn_out.read_ahead_paused);
    assert!(pool.is_background_work_paused());
    assert!(pool.is_read_ahead_paused());
    assert!(warn_out.expert_cache_freed_bytes > 0);
    assert_eq!(warn_out.logical_evicted_bytes, warn_out.expert_cache_freed_bytes);
    assert_eq!(
        warn_out.physical_reclaimed_bytes, 0,
        "metadata-only ExpertCachePool must never count as physical reclaimed RAM"
    );

    let healthy_normal = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Normal,
        available_bytes: total_ram / 2,
        total_bytes: total_ram,
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: false,
        source_tag: "test_normal".to_owned(),
    };
    let _ = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, 2_000);
    let mut t = 7_500u64;
    while pool.is_background_work_paused() && t < 40_000 {
        let _ = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, t);
        t += 5_500;
    }
    assert!(!pool.is_background_work_paused());
    assert!(!pool.is_read_ahead_paused());

    // Sub-check B: Real Radix KV Vec<f32> + real TieredExpertPool RAM AlignedIoBuffers shrink synchronously.
    for idx in 0..8u32 {
        pool.radix().insert_prefix_versioned(
            &format!("tenant:{idx}"),
            "yield-physical-test",
            "fp:1",
            vec![idx + 1, idx + 10],
            vec![1.5_f32; 131_072],
            false,
        );
    }
    let mut tp = TieredExpertPool::new_with_ram_byte_budget(0, 64 * 1024 * 1024, 0);
    let chunk = vec![0x77_u8; 80 * 1024];
    for eid in 0..16u16 {
        tp.insert_ram_expert(
            crate::scheduler::expert_cache::ExpertKey {
                layer_idx: 0,
                expert_id: eid,
            },
            12,
            &chunk,
            &chunk,
            &chunk,
        )?;
    }
    let tp_arc = Arc::new(Mutex::new(tp));
    pool.register_tiered_expert_pool("yield-physical-test", Arc::clone(&tp_arc));

    let radix_before = pool.radix().resident_bytes();
    let ram_experts_before = tp_arc.lock().map_or(0, |g| g.ram_resident_bytes());
    assert!(radix_before >= 4 * 1024 * 1024);
    assert!(ram_experts_before >= 3 * 1024 * 1024);

    let gib = 1024 * 1024 * 1024u64;
    let gpu_warn_budget = OsMemoryBudgetSnapshot {
        pressure: OsMemoryPressureSnapshot {
            level: OsMemoryPressureLevel::Normal,
            available_bytes: total_ram / 2,
            total_bytes: total_ram,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            low_memory_signaled: false,
            source_tag: "test_gpu_warn".to_owned(),
        },
        gpu_budget_bytes: 10 * gib,
        gpu_current_usage_bytes: 85 * gib / 10,
        budget_changed: true,
    };
    let gpu_warn_out = pool.evaluate_memory_budget_snapshot_with_outcome(&gpu_warn_budget, t);
    assert!(matches!(gpu_warn_out.decision, YieldDecision::Shrink { .. }));
    assert!(gpu_warn_out.background_work_paused);
    assert!(gpu_warn_out.read_ahead_paused);

    let crit_budget = OsMemoryBudgetSnapshot {
        pressure: OsMemoryPressureSnapshot {
            level: OsMemoryPressureLevel::Critical,
            available_bytes: total_ram / 10,
            total_bytes: total_ram,
            psi_some_avg10: 50.0,
            psi_full_avg10: 25.0,
            low_memory_signaled: true,
            source_tag: "test_crit".to_owned(),
        },
        gpu_budget_bytes: 10 * gib,
        gpu_current_usage_bytes: 92 * gib / 10,
        budget_changed: true,
    };
    let crit_out = pool.evaluate_memory_budget_snapshot_with_outcome(&crit_budget, t + 500);
    assert!(matches!(crit_out.decision, YieldDecision::Shrink { .. }));

    let radix_after = pool.radix().resident_bytes();
    let ram_experts_after = tp_arc.lock().map_or(0, |g| g.ram_resident_bytes());
    assert!(radix_after < radix_before);
    assert!(ram_experts_after < ram_experts_before);
    assert!(crit_out.physical_reclaimed_bytes > 0);
    assert_eq!(
        radix_before.saturating_sub(radix_after),
        gpu_warn_out.radix_freed_bytes + crit_out.radix_freed_bytes
    );
    assert_eq!(
        ram_experts_before.saturating_sub(ram_experts_after),
        gpu_warn_out.ram_experts_freed_bytes + crit_out.ram_experts_freed_bytes
    );

    // Sub-check C: Hysteresis & watermark guard.
    let one_normal = pool.evaluate_memory_budget_snapshot_with_outcome(
        &OsMemoryBudgetSnapshot {
            pressure: healthy_normal.clone(),
            gpu_budget_bytes: 10 * 1024 * 1024 * 1024,
            gpu_current_usage_bytes: 4 * 1024 * 1024 * 1024,
            budget_changed: false,
        },
        t + 1_000,
    );
    assert_eq!(one_normal.decision, YieldDecision::Hold);
    assert!(pool.is_background_work_paused());
    assert!(pool.is_read_ahead_paused());

    let low_free_normal = OsMemoryBudgetSnapshot {
        pressure: OsMemoryPressureSnapshot {
            level: OsMemoryPressureLevel::Normal,
            available_bytes: total_ram / 10,
            total_bytes: total_ram,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            low_memory_signaled: false,
            source_tag: "test_low_watermark".to_owned(),
        },
        gpu_budget_bytes: 10 * 1024 * 1024 * 1024,
        gpu_current_usage_bytes: 4 * 1024 * 1024 * 1024,
        budget_changed: false,
    };
    let blocked_rec = pool.evaluate_memory_budget_snapshot_with_outcome(&low_free_normal, t + 15_000);
    assert_eq!(blocked_rec.decision, YieldDecision::Hold);
    assert!(pool.is_background_work_paused());

    let ok_rec_snap = OsMemoryBudgetSnapshot {
        pressure: healthy_normal,
        gpu_budget_bytes: 10 * 1024 * 1024 * 1024,
        gpu_current_usage_bytes: 4 * 1024 * 1024 * 1024,
        budget_changed: false,
    };
    let mut rec_t = t + 16_000;
    let _ = pool.evaluate_memory_budget_snapshot_with_outcome(&ok_rec_snap, rec_t);
    let mut saw_staged_read_ahead_unlock = false;
    for _ in 0..8 {
        rec_t += 5_500;
        let st = pool.evaluate_memory_budget_snapshot_with_outcome(&ok_rec_snap, rec_t);
        if !st.read_ahead_paused && st.background_work_paused {
            saw_staged_read_ahead_unlock = true;
        }
        if !pool.is_background_work_paused() && !pool.is_read_ahead_paused() {
            break;
        }
    }
    assert!(saw_staged_read_ahead_unlock);
    assert!(!pool.is_background_work_paused());
    assert!(!pool.is_read_ahead_paused());
    if let Ok(tp_guard) = tp_arc.lock() {
        assert!(!tp_guard.is_read_ahead_paused());
        assert_eq!(tp_guard.ram_byte_budget(), Some(64 * 1024 * 1024));
    }

    // Sub-check D: `poll_step_boundary_yield` skips non-interval steps immediately.
    assert_eq!(pool.poll_step_boundary_yield(1), YieldDecision::Hold);
    let _ = pool.poll_step_boundary_yield(0);

    // Sub-check E: CausalLmModel loaded via ModelPool receives step-boundary hook without Weak cycle.
    let model_tmp = tempfile::tempdir()?;
    let m_dir = model_tmp.path();
    std::fs::write(
        m_dir.join("config.json"),
        r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":16,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"max_position_embeddings":64,"tie_word_embeddings":true,"eos_token_id":15}"#,
    )?;
    std::fs::write(
        m_dir.join("tokenizer.json"),
        r#"{"added_tokens":[{"id":15,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"h":0,"<|im_end|>":15},"merges":[]}}"#,
    )?;
    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let mat16 = vec![0.02f32; 16 * 16];
    let kv = vec![0.02f32; 8 * 16];
    let up = vec![0.02f32; 32 * 16];
    let dn = vec![0.02f32; 16 * 32];
    write_safetensors(
        &m_dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], mat16.clone()),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], mat16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], mat16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], dn),
        ],
    )?;
    let hook_state = pool.load_model(
        ModelSpec {
            id: "hook-wire-model".to_owned(),
            aliases: Vec::new(),
            path: m_dir.to_string_lossy().into_owned(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::Float,
            kv_cache_dtype: KvCacheDtype::Fp16,
            residency: ResidencyMode::Always,
            max_context_len: 64,
            sla_min_kv_tokens: 64,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        },
        None,
    );
    assert_eq!(hook_state.runtime_status, EngineRuntimeStatus::Ready);
    let loaded = pool.get_causal("hook-wire-model")?;
    assert!(
        !loaded.set_step_boundary_yield_hook(Arc::new(|_| {})),
        "ModelPool must pre-register the step-boundary yield hook on loaded CausalLmModel"
    );
    drop(loaded);
    let _ = pool.unload_model("hook-wire-model")?;
    Ok(())
}

#[test]
fn recovery_never_livelocks_when_ctrl_cooldown_already_met_on_first_normal_poll()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_hal::{OsMemoryPressureLevel, OsMemoryPressureSnapshot};

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let hw = HardwareConfig {
        accel_backend: AccelBackend::Cpu,
        l2_kv_pinned_gb: Some(1),
        moe_pinned_gb: Some(1),
        prism_cache_dir: String::new(),
        prism_max_disk_gb: 0,
        ..HardwareConfig::default()
    };
    let pool = ModelPool::new(dev, hw);

    // Sub-case A: `ctrl` cooldown already elapsed (`cooldown_ms = 0`, single-step `recovery_step = 1.0`).
    // Critical pauses background work; 1st Normal poll meets watermarks and `ctrl` cooldown,
    // but `stable < RECOVERY_MIN_STABLE_NORMAL_POLLS` must return Hold WITHOUT advancing `ctrl.current_ratio`;
    // 2nd Normal poll must return Recover and clear `background_work_paused` + restore granule ceiling.
    {
        let mut ctrl = pool
            .pressure_controller()
            .lock()
            .map_err(|_| "pressure_controller lock poisoned")?;
        let budget_bytes = ctrl.total_budget_bytes();
        *ctrl = MemoryPressureYieldController::new(
            budget_bytes,
            MemoryPressureYieldConfig {
                normal_ratio: 1.0,
                warning_ratio: 0.70,
                critical_ratio: 0.35,
                cooldown_ms: 0,
                recovery_step: 1.0,
            },
        );
    }

    let total_ram = 16 * 1024 * 1024 * 1024u64;
    let crit_snap = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Critical,
        available_bytes: total_ram / 20,
        total_bytes: total_ram,
        psi_some_avg10: 50.0,
        psi_full_avg10: 30.0,
        low_memory_signaled: true,
        source_tag: "test_livelock_crit".to_owned(),
    };
    let healthy_normal = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Normal,
        available_bytes: total_ram / 2,
        total_bytes: total_ram,
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: false,
        source_tag: "test_livelock_normal".to_owned(),
    };

    let crit_out = pool.evaluate_memory_pressure_snapshot_with_outcome(&crit_snap, 1_000);
    assert!(matches!(crit_out.decision, YieldDecision::Shrink { .. }));
    assert!(pool.is_background_work_paused());
    assert!(pool.is_read_ahead_paused());
    if let Ok(gp) = pool.granule_pool().lock() {
        assert!(gp.effective_ceiling_granules() < gp.max_total_granules());
    }

    // 1st Normal: watermark and ctrl cooldown (0ms) pass, but stable=1 < 2 -> Hold without mutating ctrl ratio.
    let first_normal = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, 2_000);
    assert_eq!(first_normal.decision, YieldDecision::Hold);
    assert!(pool.is_background_work_paused());
    let stats_after_first = pool
        .memory_pressure_yield_stats()
        .ok_or("missing yield stats")?;
    assert!(
        (stats_after_first.current_ratio - 0.35).abs() < 1e-6,
        "ctrl.current_ratio must not advance while suppressed (got {})",
        stats_after_first.current_ratio
    );

    // 2nd Normal: stable=2 >= 2 -> must emit Recover and clear background_work_paused.
    let second_normal = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, 3_000);
    assert!(
        matches!(
            second_normal.decision,
            YieldDecision::Recover { target_ratio } if (target_ratio - 1.0).abs() < 1e-6
        ),
        "expected full Recover after 2nd stable Normal poll, got {:?}",
        second_normal.decision
    );
    assert!(!second_normal.background_work_paused);
    assert!(!second_normal.read_ahead_paused);
    assert!(!pool.is_background_work_paused());
    assert!(!pool.is_read_ahead_paused());
    if let Ok(gp) = pool.granule_pool().lock() {
        assert_eq!(gp.effective_ceiling_granules(), gp.max_total_granules());
    }

    // Sub-case B: default cooldown (`5_000ms`) where low-watermark Normal interrupts near `normal_ratio`
    // (`0.95`), resetting `normal_stable_polls` while `ctrl.normal_stable_since_ms` is already primed.
    {
        let mut ctrl = pool
            .pressure_controller()
            .lock()
            .map_err(|_| "pressure_controller lock poisoned")?;
        let budget_bytes = ctrl.total_budget_bytes();
        *ctrl = MemoryPressureYieldController::new(budget_bytes, MemoryPressureYieldConfig::default());
    }
    let _ = pool.evaluate_memory_pressure_snapshot_with_outcome(&crit_snap, 10_000);
    assert!(pool.is_background_work_paused());
    // Step through 0.35 -> 0.55 -> 0.75 -> 0.95
    for ts in [11_000u64, 16_500, 22_000, 27_500, 33_000] {
        let _ = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, ts);
    }
    assert!(pool.is_background_work_paused());
    let pre_interrupt = pool
        .memory_pressure_yield_stats()
        .ok_or("missing pre_interrupt stats")?;
    assert!((pre_interrupt.current_ratio - 0.95).abs() < 1e-6);

    // One low-free Normal poll resets `normal_stable_polls` while `ctrl` cooldown stays primed from 33_000.
    let low_free_normal = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Normal,
        available_bytes: total_ram / 10,
        total_bytes: total_ram,
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: false,
        source_tag: "test_livelock_low_free".to_owned(),
    };
    let interrupted = pool.evaluate_memory_pressure_snapshot_with_outcome(&low_free_normal, 35_000);
    assert_eq!(interrupted.decision, YieldDecision::Hold);

    // At 38_500: ctrl cooldown (38_500 - 33_000 >= 5_000) IS met, but stable=1 < 2 -> Hold without advancing 0.95 -> 1.00.
    let norm1 = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, 38_500);
    assert_eq!(norm1.decision, YieldDecision::Hold);
    assert!(pool.is_background_work_paused());
    let after_norm1 = pool
        .memory_pressure_yield_stats()
        .ok_or("missing after_norm1 stats")?;
    assert!((after_norm1.current_ratio - 0.95).abs() < 1e-6);

    // At 44_000: stable=2 >= 2 and watermark cooldown (44_000 - 38_500 >= 5_000) met -> Recover 1.00!
    let norm2 = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy_normal, 44_000);
    assert!(matches!(
        norm2.decision,
        YieldDecision::Recover { target_ratio } if (target_ratio - 1.0).abs() < 1e-6
    ));
    assert!(!pool.is_background_work_paused());
    assert!(!pool.is_read_ahead_paused());
    Ok(())
}
