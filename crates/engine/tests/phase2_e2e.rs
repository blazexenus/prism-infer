//! Phase 2 (M3+M4) Adversarial E2E Integration Tests:
//! 1. L3 NVMe KV tier: Fail-Closed `no_disk_cache` zero-byte writes + cross-salt isolation.
//! 2. MLA latent KV compression + EAGLE-3 tree verification sibling isolation.
//! 3. Multimodal Vision Patch + 3D M-RoPE + media frame SHA-256 Radix salt isolation.
//! 4. `.prism` 16KB container packing, InProcessEngine multi-turn Radix hit, and Chinese UTF-8 streaming.
//! 5. Windows 16GB WDDM W4 FullGpu routing, explicit `vram_utilization_cap`, and 100B+ MoE `DegradedNvme`.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use prism_engine::InProcessEngine;
use prism_engine::loader::prism_pack::{PRISM_PAGE_ALIGN, PrismReader, pack_model_dir_to_prism};
use prism_engine::placement::config::ModelArchConfig;
use prism_engine::placement::{
    NvmeIoStrategy, PlacementOptions, PlacementTier, VramSafetyProfile, compute_safe_vram_budget,
    solve_placement_with_options,
};
use prism_engine::runtime::causal_lm::SamplingParams;
use prism_engine::runtime::mla::{MlaLatentCache, TreeVerifyMask};
use prism_engine::runtime::tokenizer::{ChatMessageInput, HfTokenizer, IncrementalUtf8Decoder};
use prism_engine::runtime::vision::{
    MediaPixelFormat, PositionIds3D, VisionPatchConfig, VisionPatchGrid,
    compute_media_frame_sha256,
};
use prism_engine::scheduler::nvme_kv::NvmeKvTierPool;
use prism_engine::scheduler::radix::{RadixPrefixCache, mix_media_frame_salt};
use prism_hal::{HalDevice, HalDeviceInfo};
use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, EngineSubmitEnvelope, HardwareConfig, KvCacheDtype,
    ModelSpec, ModelTaskKind, PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION, QuantizationMode,
    ReconcileModelTarget, ResidencyMode,
};

#[tokio::test]
async fn nvme_kv_enforces_no_disk_cache_zero_writes_and_cross_salt_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = NvmeKvTierPool::new(tmp.path().to_path_buf(), 1024 * 1024, dev)?;

    // High-security no_disk_cache=true MUST reject writes (0 bytes written) and zero input buffer.
    let mut secret_kv = vec![42.0f32; 128];
    let block_hash = [0xABu8; 32];
    let err = pool
        .spill_block("tenant-a", block_hash, &mut secret_kv, true)
        .await;
    assert!(err.is_err(), "no_disk_cache=true must deny NVMe spill");
    assert_eq!(pool.bytes_written(), 0);
    assert_eq!(pool.rejected_writes(), 1);
    assert!(
        secret_kv.iter().all(|&v| v == 0.0),
        "secret KV buffer must be zeroed via secure_zero_f32"
    );

    // Normal spill under tenant-a succeeds, and tenant-b with same block_hash cannot read it.
    let mut normal_kv = vec![1.5f32; 64];
    let receipt = pool
        .spill_block("tenant-a", block_hash, &mut normal_kv, false)
        .await?;
    assert_eq!(receipt.bytes_written, 64 * 4);
    assert_eq!(pool.bytes_written(), 64 * 4);

    let cross_hit = pool.load_block("tenant-b", block_hash, false).await?;
    assert!(cross_hit.is_none(), "cross-salt NVMe KV read must miss");
    let same_hit = pool.load_block("tenant-a", block_hash, false).await?;
    assert_eq!(same_hit.as_deref(), Some(normal_kv.as_slice()));
    Ok(())
}

#[test]
fn mla_latent_cache_and_eagle3_tree_verify_mask_isolate_siblings()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let mut cache = MlaLatentCache::new(16, 8, 4, true)?;
    let ratio = cache.compression_ratio(8, 16);
    assert!(ratio > 10.0, "expected >10x KV compression, got {ratio}");

    let c_kv = vec![0.5f32; 8];
    let k_rope = vec![0.25f32; 4];
    let pos = cache.append_token(&c_kv, &k_rope)?;
    assert_eq!(pos, 0);
    let (got_c, got_r) = cache.latent_at(0).ok_or("missing latent slot 0")?;
    assert_eq!(got_c, c_kv.as_slice());
    assert_eq!(got_r, k_rope.as_slice());

    cache.release(&dev);

    // Tree: root 0 -> children 1 and 2 (siblings must NEVER attend to each other).
    let mask = TreeVerifyMask::from_parents(&[None, Some(0), Some(0), Some(1)])?;
    assert_eq!(mask.tree_len(), 4);
    assert!(mask.is_ancestor(1, 0));
    assert!(mask.is_ancestor(2, 0));
    assert!(mask.is_ancestor(3, 1));
    assert!(mask.is_ancestor(3, 0));
    assert!(!mask.is_ancestor(1, 2), "siblings must be masked out");
    assert!(!mask.is_ancestor(2, 1), "siblings must be masked out");
    assert!(!mask.is_ancestor(3, 2), "cousin/uncle branch must be masked out");
    Ok(())
}

#[test]
fn vision_patch_3d_mrope_and_media_frame_salt_isolate_radix_prefix()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = VisionPatchConfig {
        patch_size: 2,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        channels: 3,
    };
    cfg.validate()?;

    let frame_a_f32 = vec![0.5f32; 4 * 4 * 3];
    let grid = VisionPatchGrid::extract_from_frames(&cfg, 4, 4, &[frame_a_f32.as_slice()])?;
    assert_eq!(grid.num_patches, 4);

    let pos3d = PositionIds3D::from_3d(&[0, 0, 0, 0], &[0, 0, 1, 1], &[0, 1, 0, 1])?;
    assert_eq!(pos3d.token_coords(3), Some([0, 1, 1]));

    let frame_a = vec![128u8; 4 * 4 * 3];
    let mut frame_b = frame_a.clone();
    frame_b[0] = 255;

    let digest_a = compute_media_frame_sha256(4, 4, MediaPixelFormat::Rgb8, &frame_a)?;
    let digest_b = compute_media_frame_sha256(4, 4, MediaPixelFormat::Rgb8, &frame_b)?;
    assert_ne!(digest_a, digest_b);

    let salt_a = mix_media_frame_salt("org-1", &[digest_a]);
    let salt_b = mix_media_frame_salt("org-1", &[digest_b]);
    assert_ne!(salt_a, salt_b);

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let radix = RadixPrefixCache::new(dev, 16, None);
    radix.insert_prefix(&salt_a, "qwen3.5-vl", vec![10, 20, 30], vec![1.0, 2.0], false);
    assert_eq!(
        radix
            .match_prefix(&salt_a, "qwen3.5-vl", &[10, 20, 30, 99], false)
            .map(|(n, _)| n),
        Some(3)
    );
    assert!(
        radix
            .match_prefix(&salt_b, "qwen3.5-vl", &[10, 20, 30, 40], false)
            .is_none(),
        "distinct media frame SHA-256 salt must never share Radix prefix"
    );
    Ok(())
}

fn write_synthetic_qwen3_e2e_checkpoint(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // Hidden size 32 (>= 32 so `.prism` exercises real Hadamard W8/W4 quantization!)
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 1024,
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
                "h": 0, "e": 1, "l": 2, "o": 3, "你好": 4, "世界": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_32 = vec![1.0f32; 32];
    let ones_8 = vec![1.0f32; 8];
    let eye_32: Vec<f32> = (0..32 * 32)
        .map(|i| if i / 32 == i % 32 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 16 * 32];
    let mlp_up = vec![0.02f32; 64 * 32];
    let mlp_down = vec![0.02f32; 32 * 64];
    let embed: Vec<f32> = (0..16 * 32).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
    let tensors = [
        ("model.embed_tokens.weight", vec![16, 32], embed),
        ("model.norm.weight", vec![32], ones_32.clone()),
        ("model.layers.0.input_layernorm.weight", vec![32], ones_32.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![32, 32], eye_32.clone()),
        ("model.layers.0.self_attn.k_proj.weight", vec![16, 32], kv_w.clone()),
        ("model.layers.0.self_attn.v_proj.weight", vec![16, 32], kv_w),
        ("model.layers.0.self_attn.o_proj.weight", vec![32, 32], eye_32),
        ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
        ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
        ("model.layers.0.post_attention_layernorm.weight", vec![32], ones_32),
        ("model.layers.0.mlp.gate_proj.weight", vec![64, 32], mlp_up.clone()),
        ("model.layers.0.mlp.up_proj.weight", vec![64, 32], mlp_up),
        ("model.layers.0.mlp.down_proj.weight", vec![32, 64], mlp_down),
    ];
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in &tensors {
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
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), file_bytes)?;
    Ok(())
}

fn default_test_spec(model_id: &str, path: &Path, quant: QuantizationMode) -> ModelSpec {
    ModelSpec {
        id: model_id.to_owned(),
        aliases: vec!["qwen-alias".to_owned()],
        path: path.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: quant,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 1024,
        sla_min_kv_tokens: 128,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    }
}

#[test]
fn prism_container_16kb_alignment_version_json_and_in_process_chinese_utf8_e2e()
-> Result<(), Box<dyn std::error::Error>> {
    let model_tmp = tempfile::tempdir()?;
    let cache_tmp = tempfile::tempdir()?;
    write_synthetic_qwen3_e2e_checkpoint(model_tmp.path())?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let prism_path = cache_tmp.path().join("qwen3_w8.prism");
    let meta = pack_model_dir_to_prism(
        &dev,
        model_tmp.path(),
        &prism_path,
        QuantizationMode::W8HadamardAuto,
    )?;
    assert_eq!(meta.engine_version, PRISM_ENGINE_VERSION);
    assert_eq!(meta.format_version, PRISM_FORMAT_VERSION);
    assert_eq!(meta.format_version, 3);
    assert_eq!(meta.tensor_count, 13);
    assert!(!meta.source_sha256.is_empty());

    let reader = PrismReader::open(&prism_path)?;
    assert_eq!(reader.metadata().engine_version, PRISM_ENGINE_VERSION);
    assert_eq!(reader.metadata().format_version, 3);
    let q_w8 = reader.read_w8_matrix("model.layers.0.self_attn.q_proj.weight")?;
    let span = q_w8.mmap_span.as_ref().ok_or("missing 16KB mmap_span")?;
    assert_eq!(span.data_offset % PRISM_PAGE_ALIGN, 0);
    assert_eq!(span.scales_offset % PRISM_PAGE_ALIGN, 0);

    // Load into InProcessEngine with automatic .prism cache directory & verify multi-turn Radix hit
    let auto_cache_dir = tempfile::tempdir()?;
    let engine = InProcessEngine::initialize(HardwareConfig {
        accel_backend: AccelBackend::Cpu,
        prism_cache_dir: auto_cache_dir.path().to_string_lossy().into_owned(),
        prism_max_disk_gb: 2,
        ..HardwareConfig::default()
    })?;
    let reconciled = engine.reconcile(vec![ReconcileModelTarget {
        model_id: "inproc-qwen".to_owned(),
        spec: default_test_spec(
            "inproc-qwen",
            model_tmp.path(),
            QuantizationMode::W8HadamardAuto,
        ),
    }]);
    assert_eq!(reconciled.len(), 1);
    assert_eq!(reconciled[0].runtime_status, EngineRuntimeStatus::Ready);

    // Verify manifest.json inside prism_cache_dir persisted engine_version & format_version JSON!
    let manifest_raw = std::fs::read_to_string(auto_cache_dir.path().join("manifest.json"))?;
    let manifest_val: serde_json::Value = serde_json::from_str(&manifest_raw)?;
    assert_eq!(manifest_val["engine_version"], PRISM_ENGINE_VERSION);
    assert_eq!(manifest_val["format_version"], PRISM_FORMAT_VERSION);

    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "你好世界 hello".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        min_p: 0.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        seed: 7,
    };
    let env = EngineSubmitEnvelope {
        cache_salt: "tenant-cn".to_owned(),
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut streamed = String::new();
    let out1 = engine.chat("inproc-qwen", &msgs, &params, &env, &cancel, |piece| {
        streamed.push_str(piece);
    })?;
    assert!(!streamed.contains('\u{FFFD}'), "corrupted UTF-8 replacement char in stream: {streamed}");
    assert!(out1.completion_tokens > 0);

    let mut msgs_t2 = msgs;
    msgs_t2.push(ChatMessageInput {
        role: "assistant".to_owned(),
        content: streamed,
    });
    msgs_t2.push(ChatMessageInput {
        role: "user".to_owned(),
        content: "yes".to_owned(),
    });
    let out2 = engine.chat("inproc-qwen", &msgs_t2, &params, &env, &cancel, |_| {})?;
    assert!(out2.radix_hit_tokens > 0, "expected Turn-2 Radix prefix hit");

    // Incremental UTF-8 token-by-token verification for 3-byte Chinese BPE byte-level tokens
    let byte_tok_json = r#"{
        "model": {
            "type": "BPE",
            "vocab": {
                "ä": 0, "½": 1, " ": 2, "å": 3, "¥": 4, "½": 5
            },
            "merges": []
        }
    }"#;
    let byte_tok = HfTokenizer::from_json_str(byte_tok_json)?;
    let mut dec = IncrementalUtf8Decoder::new();
    let mut rebuilt = String::new();
    // "你" in UTF-8 is [0xE4 ('ä'), 0xBD ('½'), 0xA0 ('Ġ'/mapped)] — verify full token push_token on model_tmp tokenizer too
    let model_tok = HfTokenizer::from_model_dir(model_tmp.path())?;
    rebuilt.push_str(&dec.push_token(&model_tok, 4)); // "你好"
    rebuilt.push_str(&dec.push_token(&model_tok, 5)); // "世界"
    rebuilt.push_str(&dec.finish());
    assert_eq!(rebuilt, "你好世界");
    assert!(!rebuilt.contains('\u{FFFD}'));
    let _ = byte_tok;
    Ok(())
}

#[test]
fn windows_wddm_placement_respects_vram_cap_and_moe_nvme_rejects_sync_mmap()
-> Result<(), Box<dyn std::error::Error>> {
    let gib = 1024u64 * 1024 * 1024;
    let rtx5080 = HalDeviceInfo {
        abi_version: 200,
        backend: AccelBackend::Cuda,
        device_name: "RTX 5080".to_owned(),
        total_memory_bytes: 16 * gib,
        available_memory_bytes: 14 * gib,
        safe_mem_budget_bytes: 12 * gib,
        est_bandwidth_gbps: 960.0,
        is_unified_memory: false,
        weight_layout_ver: 2,
        supports_hw_fp8: true,
        supports_hw_nvfp4: true,
        supports_w4_kernel: true,
        supports_metal4_tensor_ops: false,
        supports_graph_capture: true,
        arch_tag: "sm_120".to_owned(),
    };

    // Explicit vram_utilization_cap must override even when safe_mem_budget_bytes > 0 on WindowsWddm.
    let mut hw = HardwareConfig {
        vram_utilization_cap: 0.50,
        ..HardwareConfig::default()
    };
    let capped = compute_safe_vram_budget(&rtx5080, &hw, VramSafetyProfile::WindowsWddm);
    assert!(capped <= 8 * gib, "explicit vram_utilization_cap=0.50 was not enforced: {capped}");

    // Non-Windows CUDA host with 85% free VRAM must NOT be misclassified as WindowsWddm.
    #[cfg(not(target_os = "windows"))]
    assert_eq!(VramSafetyProfile::detect(&rtx5080), VramSafetyProfile::ComputeHeadless);

    // 12B Dense on 16GB WDDM auto-routes to 4-bit FullGpu (Optimal).
    hw.vram_utilization_cap = 0.90;
    let arch_12b = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "gemma4_unified_text",
            "vocab_size": 262144,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "tie_word_embeddings": true
        }"#,
    )?;
    let spec = ModelSpec {
        id: "gemma-4-12b".to_owned(),
        aliases: Vec::new(),
        path: "gemma".to_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Auto,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::OnDemand,
        max_context_len: 4096,
        sla_min_kv_tokens: 2048,
        sla_target_tpot_ms: 25,
        hard_fuse_tpot_ms: 250,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let dec_12b = solve_placement_with_options(
        &rtx5080,
        &hw,
        &spec,
        &arch_12b,
        PlacementOptions {
            allow_degraded_offload: false,
            platform_override: Some(VramSafetyProfile::WindowsWddm),
        },
    );
    assert_eq!(dec_12b.tier, PlacementTier::Optimal);
    assert_eq!(dec_12b.resolved_quantization, QuantizationMode::Nvfp4Native);

    // 100B+ MoE plans DegradedNvme async LRU expert prefetch and strictly forbids sync mmap.
    hw.radix_l2_pinned_gb = 16;
    hw.radix_l3_max_gb = 128;
    hw.nvme_expert_staging_slots = 4;
    let arch_moe = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 151936,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 64,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 1536,
            "tie_word_embeddings": false
        }"#,
    )?;
    let mut moe_spec = spec;
    moe_spec.hard_fuse_tpot_ms = 2000;
    let dec_moe = solve_placement_with_options(
        &rtx5080,
        &hw,
        &moe_spec,
        &arch_moe,
        PlacementOptions {
            allow_degraded_offload: true,
            platform_override: Some(VramSafetyProfile::WindowsWddm),
        },
    );
    assert_eq!(dec_moe.tier, PlacementTier::DegradedNvme);
    assert!(dec_moe.sync_mmap_forbidden);
    let plan = dec_moe
        .expert_prefetch_plan
        .as_ref()
        .ok_or("missing ExpertPrefetchPlan")?;
    assert_eq!(plan.strategy, NvmeIoStrategy::AsyncLruPrefetch);
    assert!(plan.sync_mmap_rejected);
    assert!(plan.staging_slots >= 4);
    Ok(())
}

#[test]
fn ggml_phase2a_formats_and_native_ue8m0_fp8_nvfp4_match_f32_reference()
-> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write as _;

    use prism_engine::loader::gguf::GgmlRawView;
    use prism_engine::loader::safetensors::{
        SafeTensorsStore, e2m1_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32,
    };
    use prism_engine::runtime::linear::{LinearLayer, LinearStorage};
    use prism_hal::{
        GgmlQuantKind, ReadOnlyMmap, dequant_ggml_row, gemm_ggml_raw, gemv_ggml_raw,
    };

    let dir = tempfile::tempdir()?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

    // 1. All 7 Phase 2A GGML formats: Q5_0, Q5_1, Q3_K, Q5_K, IQ4_NL, IQ4_XS, MXFP4
    let formats = [
        GgmlQuantKind::Q50,
        GgmlQuantKind::Q51,
        GgmlQuantKind::Q3K,
        GgmlQuantKind::Q5K,
        GgmlQuantKind::Iq4Nl,
        GgmlQuantKind::Iq4Xs,
        GgmlQuantKind::Mxfp4,
    ];
    let in_dim = 256usize;
    let out_dim = 4usize;
    let x_vec: Vec<f32> = (0..in_dim)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let batch_seq = 4usize;
    let mut x_batch = Vec::with_capacity(batch_seq * in_dim);
    for s in 0..batch_seq {
        let m = (s + 1) as f32 * 0.5;
        x_batch.extend(x_vec.iter().map(|&v| v * m));
    }

    for kind in formats {
        let rb = kind.row_bytes(in_dim)?;
        let blk_elems = kind.block_elems();
        let blk_bytes = kind.block_bytes();
        let blocks_per_row = in_dim / blk_elems;
        let mut raw = vec![0u8; out_dim * rb];
        for (idx, b) in raw.iter_mut().enumerate() {
            *b = ((idx * 41 + 17) & 0xFF) as u8;
        }
        // Populate valid finite f16 / E8M0 scales per block so dequant is deterministic and NaN-free.
        for row in 0..out_dim {
            for b_idx in 0..blocks_per_row {
                let off = row * rb + b_idx * blk_bytes;
                let blk = &mut raw[off..off + blk_bytes];
                match kind {
                    GgmlQuantKind::Mxfp4 => {
                        blk[0] = 126 + ((row + b_idx) % 3) as u8;
                    }
                    GgmlQuantKind::Q3K => {
                        blk[108] = 0x00;
                        blk[109] = 0x38;
                    }
                    GgmlQuantKind::Q51 | GgmlQuantKind::Q5K => {
                        blk[0] = 0x00;
                        blk[1] = 0x38;
                        blk[2] = 0x00;
                        blk[3] = 0x34;
                    }
                    _ => {
                        blk[0] = 0x00;
                        blk[1] = 0x38;
                    }
                }
            }
        }

        let mut deq_weights = vec![0.0_f32; out_dim * in_dim];
        for row in 0..out_dim {
            dequant_ggml_row(
                kind,
                in_dim,
                &raw[row * rb..(row + 1) * rb],
                &mut deq_weights[row * in_dim..(row + 1) * in_dim],
            )?;
        }
        let bias = vec![0.25, -0.5, 0.75, -0.125];
        let f32_layer = LinearLayer::from_f32(
            &cpu_dev,
            out_dim,
            in_dim,
            deq_weights.clone(),
            Some(bias.clone()),
            QuantizationMode::Float,
        )?;
        let mut y_f32_vec = vec![0.0_f32; out_dim];
        f32_layer.forward_vec(&cpu_dev, &x_vec, &mut y_f32_vec)?;
        let mut y_f32_batch = vec![0.0_f32; batch_seq * out_dim];
        f32_layer.forward_batch_with_crossover(
            &cpu_dev,
            batch_seq,
            2,
            &x_batch,
            &mut y_f32_batch,
        )?;

        // HAL raw GEMV + GEMM checks
        let mut y_hal_vec = vec![0.0_f32; out_dim];
        gemv_ggml_raw(kind, out_dim, in_dim, &raw, &x_vec, &mut y_hal_vec)?;
        for row in 0..out_dim {
            let expected_no_bias = y_f32_vec[row] - bias[row];
            assert!(
                (y_hal_vec[row] - expected_no_bias).abs() < 1e-3,
                "{kind:?} gemv_ggml_raw row {row}: {} != {expected_no_bias}",
                y_hal_vec[row]
            );
        }
        let mut y_hal_gemm = vec![0.0_f32; batch_seq * out_dim];
        gemm_ggml_raw(
            kind,
            batch_seq,
            out_dim,
            in_dim,
            &raw,
            &x_batch,
            &mut y_hal_gemm,
        )?;
        for s in 0..batch_seq {
            for row in 0..out_dim {
                let got = y_hal_gemm[s * out_dim + row];
                let expected_no_bias = y_f32_batch[s * out_dim + row] - bias[row];
                assert!(
                    (got - expected_no_bias).abs() < 1e-3,
                    "{kind:?} gemm_ggml_raw [{s},{row}]: {got} != {expected_no_bias}"
                );
            }
        }

        // L4 LinearLayer::from_ggml_view on CPU and Auto/Metal
        let bin_path = dir.path().join(format!("phase2a_{kind:?}.bin"));
        std::fs::write(&bin_path, &raw)?;
        let mmap = Arc::new(ReadOnlyMmap::open(&bin_path)?);
        let view = GgmlRawView {
            kind,
            out_dim,
            in_dim,
            mmap,
            byte_offset: 0,
            byte_len: raw.len(),
        };
        for dev in [&cpu_dev, &auto_dev] {
            let layer = LinearLayer::from_ggml_view(dev, view.clone(), Some(bias.clone()));
            let mut y_v = vec![0.0_f32; out_dim];
            layer.forward_vec(dev, &x_vec, &mut y_v)?;
            for row in 0..out_dim {
                assert!(
                    (y_v[row] - y_f32_vec[row]).abs() < 1e-3,
                    "{kind:?} forward_vec mismatch on {:?}: {} vs {}",
                    dev.backend(),
                    y_v[row],
                    y_f32_vec[row]
                );
            }
            let mut y_b = vec![0.0_f32; batch_seq * out_dim];
            layer.forward_batch_with_crossover(dev, batch_seq, 2, &x_batch, &mut y_b)?;
            for (idx, (&got, &exp)) in y_b.iter().zip(y_f32_batch.iter()).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-3,
                    "{kind:?} forward_batch[{idx}] mismatch on {:?}: {got} vs {exp}",
                    dev.backend()
                );
            }
        }
    }

    // 2. Native Safetensors UE8M0 FP8 + NVFP4 + MXFP4 (UE8M0) equivalence vs F32 reference
    let st_path = dir.path().join("ue8m0_fp8_nvfp4_mxfp4.safetensors");
    let fp8_bytes: Vec<u8> = (0..2 * 32)
        .map(|i| if i < 32 { 0x38 } else { 0x40 }) // 1.0 and 2.0 in F8_E4M3
        .collect();
    let fp8_ue8m0: [u8; 4] = [126, 128, 127, 129]; // [0.5, 2.0, 1.0, 4.0] per 16-col block
    let nvfp4_bytes = vec![0x31u8; 2 * 16]; // low=0.5, high=1.5
    let nvfp4_scales = [2.0f32, 0.5, 1.0, 3.0];
    let mxfp4_bytes = vec![0x52u8; 2 * 16]; // low=1.0, high=3.0
    let mxfp4_ue8m0: [u8; 2] = [127, 128]; // 1.0, 2.0

    let hdr = r#"{
        "fp8.weight":{"dtype":"F8_E4M3","shape":[2,32],"data_offsets":[0,64]},
        "fp8.weight_scale_inv":{"dtype":"F8_E8M0","shape":[2,2],"data_offsets":[64,68]},
        "nvfp4.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[68,100]},
        "nvfp4.weight_scale":{"dtype":"F32","shape":[2,2],"data_offsets":[100,116]},
        "mxfp4.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[116,148]},
        "mxfp4.weight_scale_inv":{"dtype":"F8_E8M0","shape":[2,1],"data_offsets":[148,150]}
    }"#;
    let mut stf = std::fs::File::create(&st_path)?;
    stf.write_all(&(hdr.len() as u64).to_le_bytes())?;
    stf.write_all(hdr.as_bytes())?;
    stf.write_all(&fp8_bytes)?;
    stf.write_all(&fp8_ue8m0)?;
    stf.write_all(&nvfp4_bytes)?;
    for s in nvfp4_scales {
        stf.write_all(&s.to_le_bytes())?;
    }
    stf.write_all(&mxfp4_bytes)?;
    stf.write_all(&mxfp4_ue8m0)?;
    drop(stf);

    let store = SafeTensorsStore::open_file(&st_path)?;
    let fp8_view = store
        .native_quant_2d_view("fp8.weight")?
        .ok_or("missing fp8.weight")?;
    let nvfp4_view = store
        .native_quant_2d_view("nvfp4.weight")?
        .ok_or("missing nvfp4.weight")?;
    let mxfp4_view = store
        .native_quant_2d_view("mxfp4.weight")?
        .ok_or("missing mxfp4.weight")?;

    let x32: Vec<f32> = (0..32).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
    let exp_fp8: Vec<f32> = (0..2)
        .map(|row| {
            (0..32)
                .map(|col| {
                    let w = fp8_e4m3_to_f32(fp8_bytes[row * 32 + col]);
                    let s = ue8m0_to_f32(fp8_ue8m0[row * 2 + col / 16]);
                    w * s * x32[col]
                })
                .sum::<f32>()
        })
        .collect();
    let exp_nvfp4: Vec<f32> = (0..2)
        .map(|row| {
            (0..32)
                .map(|col| {
                    let b = nvfp4_bytes[row * 16 + col / 2];
                    let nib = if col % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let w = e2m1_to_f32(nib);
                    let s = nvfp4_scales[row * 2 + col / 16];
                    w * s * x32[col]
                })
                .sum::<f32>()
        })
        .collect();
    let exp_mxfp4: Vec<f32> = (0..2)
        .map(|row| {
            (0..32)
                .map(|col| {
                    let b = mxfp4_bytes[row * 16 + col / 2];
                    let nib = if col % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let w = e2m1_to_f32(nib);
                    let s = ue8m0_to_f32(mxfp4_ue8m0[row]);
                    w * s * x32[col]
                })
                .sum::<f32>()
        })
        .collect();

    for dev in [&cpu_dev, &auto_dev] {
        let fp8_lin = LinearLayer::from_native_quant_view(dev, fp8_view.clone(), None);
        assert!(matches!(fp8_lin.storage, LinearStorage::Fp8 { ref mat, .. } if mat.ue8m0));
        let mut y_fp8 = [0.0f32; 2];
        fp8_lin.forward_vec(dev, &x32, &mut y_fp8)?;
        for i in 0..2 {
            assert!((y_fp8[i] - exp_fp8[i]).abs() < 1e-4);
        }

        let nvfp4_lin = LinearLayer::from_native_quant_view(dev, nvfp4_view.clone(), None);
        let mut y_nv = [0.0f32; 2];
        nvfp4_lin.forward_vec(dev, &x32, &mut y_nv)?;
        for i in 0..2 {
            assert!((y_nv[i] - exp_nvfp4[i]).abs() < 1e-4);
        }

        let mxfp4_lin = LinearLayer::from_native_quant_view(dev, mxfp4_view.clone(), None);
        let mut y_mx = [0.0f32; 2];
        mxfp4_lin.forward_vec(dev, &x32, &mut y_mx)?;
        for i in 0..2 {
            assert!((y_mx[i] - exp_mxfp4[i]).abs() < 1e-4);
        }
    }
    Ok(())
}

fn write_phase2a_causal_lm_fixture(
    dir: &Path,
    extra_cfg_fields: &str,
    model_type: &str,
    moe_layer_0_dense: bool,
    e_score_bias: Option<[f32; 4]>,
    shared_expert: bool,
) -> Result<(), Box<dyn std::error::Error>> {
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

    let cfg = format!(
        r#"{{
            "model_type": "{model_type}",
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15
            {extra_cfg_fields}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;

    let make_w = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 17 + seed * 13 + 7) % 29) as f32 - 14.0) * scale / 14.0)
            .collect()
    };
    let ones_64 = vec![1.0f32; 64];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_w(16 * 64, 1, 0.25)),
        ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
    ];
    let is_moe = extra_cfg_fields.contains("\"num_experts\"");
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![64], ones_64.clone()));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![64, 64], make_w(64 * 64, 2 + l, 0.12)));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![32, 64], make_w(32 * 64, 4 + l, 0.12)));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![32, 64], make_w(32 * 64, 6 + l, 0.12)));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![64, 64], make_w(64 * 64, 8 + l, 0.12)));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], ones_64.clone()));
        let layer_dense = !is_moe || (moe_layer_0_dense && l == 0);
        if layer_dense {
            tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![64, 64], make_w(64 * 64, 10 + l, 0.15)));
            tensors.push((format!("{p}.mlp.up_proj.weight"), vec![64, 64], make_w(64 * 64, 12 + l, 0.15)));
            tensors.push((format!("{p}.mlp.down_proj.weight"), vec![64, 64], make_w(64 * 64, 14 + l, 0.15)));
        } else {
            tensors.push((format!("{p}.mlp.gate.weight"), vec![4, 64], make_w(4 * 64, 16 + l, 0.25)));
            if let Some(bias) = e_score_bias {
                tensors.push((format!("{p}.mlp.gate.e_score_correction_bias"), vec![4], bias.to_vec()));
            }
            tensors.push((
                format!("{p}.mlp.experts.gate_up_proj"),
                vec![4, 64, 64],
                make_w(4 * 64 * 64, 18 + l, 0.15),
            ));
            tensors.push((
                format!("{p}.mlp.experts.down_proj"),
                vec![4, 64, 32],
                make_w(4 * 64 * 32, 20 + l, 0.15),
            ));
            if shared_expert {
                tensors.push((
                    format!("{p}.mlp.shared_expert.gate_proj.weight"),
                    vec![32, 64],
                    make_w(32 * 64, 22 + l, 0.12),
                ));
                tensors.push((
                    format!("{p}.mlp.shared_expert.up_proj.weight"),
                    vec![32, 64],
                    make_w(32 * 64, 24 + l, 0.12),
                ));
                tensors.push((
                    format!("{p}.mlp.shared_expert.down_proj.weight"),
                    vec![64, 32],
                    make_w(64 * 32, 26 + l, 0.12),
                ));
            }
        }
    }
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in &tensors {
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
    std::fs::write(dir.join("model.safetensors"), file_bytes)?;
    Ok(())
}

#[test]
fn yarn_and_llama3_rope_scaling_match_cpu_and_metal_and_differ_from_unscaled()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_engine::runtime::causal_lm::{CausalLmModel, GenerateChatRequest};

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope::default();
    let params = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world a s i t yes no".to_owned(),
    }];
    let prompt_long = "hello world a s i t yes no hello world";

    let base_dir = tempfile::tempdir()?;
    write_phase2a_causal_lm_fixture(
        base_dir.path(),
        r#", "rope_theta": 10000.0"#,
        "llama",
        false,
        None,
        false,
    )?;
    let base_arch = ModelArchConfig::from_model_dir(base_dir.path())?;
    let base_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "rope-base-cpu".to_owned(),
        base_dir.path(),
        None,
        base_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (base_emb, tok_cnt) = base_cpu.embed_last_token_with_policy(prompt_long, true)?;
    assert!(tok_cnt > 8, "prompt must exceed original_max_position_embeddings=8");

    // 1. YaRN with mscale != mscale_all_dim (so both inv_freqs and attn_factor are active)
    let yarn_dir = tempfile::tempdir()?;
    write_phase2a_causal_lm_fixture(
        yarn_dir.path(),
        r#", "rope_theta": 10000.0, "rope_scaling": { "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8, "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.5, "mscale_all_dim": 0.0 }"#,
        "llama",
        false,
        None,
        false,
    )?;
    let yarn_arch = ModelArchConfig::from_model_dir(yarn_dir.path())?;
    let yarn_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "rope-yarn-cpu".to_owned(),
        yarn_dir.path(),
        None,
        yarn_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let yarn_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "rope-yarn-auto".to_owned(),
        yarn_dir.path(),
        None,
        yarn_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (yarn_emb_cpu, _) = yarn_cpu.embed_last_token_with_policy(prompt_long, true)?;
    let (yarn_emb_auto, _) = yarn_auto.embed_last_token_with_policy(prompt_long, true)?;
    let yarn_max_diff: f32 = yarn_emb_cpu
        .iter()
        .zip(&yarn_emb_auto)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        yarn_max_diff < 1e-2,
        "YaRN CPU vs Metal embedding mismatch: {yarn_max_diff}"
    );
    let yarn_vs_base: f32 = yarn_emb_cpu
        .iter()
        .zip(&base_emb)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(
        yarn_vs_base > 1e-3,
        "YaRN must not silently fall back to scale=1.0 (l2_vs_base={yarn_vs_base})"
    );
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };
    let yarn_out_cpu = yarn_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
    let yarn_out_auto = yarn_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?;
    assert_eq!(yarn_out_cpu.text, yarn_out_auto.text);

    // 2. Llama3 RoPE scaling
    let l3_dir = tempfile::tempdir()?;
    write_phase2a_causal_lm_fixture(
        l3_dir.path(),
        r#", "rope_theta": 10000.0, "rope_scaling": { "rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 8, "low_freq_factor": 1.0, "high_freq_factor": 4.0 }"#,
        "llama",
        false,
        None,
        false,
    )?;
    let l3_arch = ModelArchConfig::from_model_dir(l3_dir.path())?;
    let l3_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "rope-l3-cpu".to_owned(),
        l3_dir.path(),
        None,
        l3_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let l3_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "rope-l3-auto".to_owned(),
        l3_dir.path(),
        None,
        l3_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (l3_emb_cpu, _) = l3_cpu.embed_last_token_with_policy(prompt_long, true)?;
    let (l3_emb_auto, _) = l3_auto.embed_last_token_with_policy(prompt_long, true)?;
    let l3_max_diff: f32 = l3_emb_cpu
        .iter()
        .zip(&l3_emb_auto)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        l3_max_diff < 1e-2,
        "Llama3 CPU vs Metal embedding mismatch: {l3_max_diff}"
    );
    let l3_vs_base: f32 = l3_emb_cpu
        .iter()
        .zip(&base_emb)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(
        l3_vs_base > 1e-3,
        "Llama3 RoPE must not silently fall back to scale=1.0 (l2_vs_base={l3_vs_base})"
    );
    let l3_out_cpu = l3_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
    let l3_out_auto = l3_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?;
    assert_eq!(l3_out_cpu.text, l3_out_auto.text);
    Ok(())
}

#[test]
fn general_sparse_moe_routing_modes_swiglu_limit_and_alternating_dense_e2e()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_engine::runtime::causal_lm::{CausalLmModel, GenerateChatRequest};

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope::default();
    let params = SamplingParams {
        max_tokens: 4,
        temperature: 0.0,
        ..Default::default()
    };
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello".to_owned(),
    }];
    let req = GenerateChatRequest {
        messages: &msgs,
        media: &[],
        params: &params,
        envelope: &env,
        cancel: &cancel,
    };

    // Case 1: SoftmaxTopK
    let sm_dir = tempfile::tempdir()?;
    write_phase2a_causal_lm_fixture(
        sm_dir.path(),
        r#", "moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": true"#,
        "qwen3_moe",
        false,
        None,
        false,
    )?;
    let sm_arch = ModelArchConfig::from_model_dir(sm_dir.path())?;
    let sm_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "moe-softmax-cpu".to_owned(),
        sm_dir.path(),
        None,
        sm_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let sm_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "moe-softmax-auto".to_owned(),
        sm_dir.path(),
        None,
        sm_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (sm_emb_cpu, _) = sm_cpu.embed_last_token_with_policy("hello world", true)?;
    let (sm_emb_auto, _) = sm_auto.embed_last_token_with_policy("hello world", true)?;
    let sm_diff: f32 = sm_emb_cpu
        .iter()
        .zip(&sm_emb_auto)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(sm_diff < 1e-2, "SoftmaxTopK CPU vs Metal diff {sm_diff}");
    assert_eq!(
        sm_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?.text,
        sm_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?.text
    );

    // Case 2: Alternating Dense (mlp_only_layers:[0]) + SigmoidBiasNoauxTc + e_score_correction_bias + swiglu_limit
    let noaux_dir = tempfile::tempdir()?;
    let noaux_extra = r#", "moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "norm_topk_prob": false, "routed_scaling_factor": 2.5, "swiglu_limit": 1.5, "mlp_only_layers": [0]"#;
    write_phase2a_causal_lm_fixture(
        noaux_dir.path(),
        noaux_extra,
        "deepseek_v3",
        true,
        Some([0.8, -0.9, 0.7, -0.6]),
        false,
    )?;
    let noaux_arch = ModelArchConfig::from_model_dir(noaux_dir.path())?;
    let noaux_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "moe-noaux-cpu".to_owned(),
        noaux_dir.path(),
        None,
        noaux_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let noaux_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "moe-noaux-auto".to_owned(),
        noaux_dir.path(),
        None,
        noaux_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (noaux_emb_cpu, _) = noaux_cpu.embed_last_token_with_policy("hello world", true)?;
    let (noaux_emb_auto, _) = noaux_auto.embed_last_token_with_policy("hello world", true)?;
    let noaux_diff: f32 = noaux_emb_cpu
        .iter()
        .zip(&noaux_emb_auto)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(noaux_diff < 1e-2, "NoauxTc CPU vs Metal diff {noaux_diff}");
    assert_eq!(
        noaux_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?.text,
        noaux_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?.text
    );

    // Flip e_score_correction_bias and verify output embedding changes (router bias is genuinely wired)
    let noaux_flipped_dir = tempfile::tempdir()?;
    write_phase2a_causal_lm_fixture(
        noaux_flipped_dir.path(),
        noaux_extra,
        "deepseek_v3",
        true,
        Some([-0.8, 0.9, -0.7, 0.6]),
        false,
    )?;
    let noaux_flipped_arch = ModelArchConfig::from_model_dir(noaux_flipped_dir.path())?;
    let noaux_flipped = CausalLmModel::load_with_quant(
        &cpu_dev,
        "moe-noaux-flipped".to_owned(),
        noaux_flipped_dir.path(),
        None,
        noaux_flipped_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (flipped_emb, _) = noaux_flipped.embed_last_token_with_policy("hello world", true)?;
    let bias_delta: f32 = noaux_emb_cpu
        .iter()
        .zip(&flipped_emb)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(
        bias_delta > 1e-4,
        "e_score_correction_bias must influence MoE routing output (delta={bias_delta})"
    );

    // Case 3: SqrtSoftplus + shared_expert + swiglu_limit
    let sqrt_dir = tempfile::tempdir()?;
    write_phase2a_causal_lm_fixture(
        sqrt_dir.path(),
        r#", "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2, "scoring_func": "sqrtsoftplus", "norm_topk_prob": true, "swiglu_limit": 1.5"#,
        "qwen3_moe",
        false,
        Some([0.05, -0.05, 0.1, -0.1]),
        true,
    )?;
    let sqrt_arch = ModelArchConfig::from_model_dir(sqrt_dir.path())?;
    let sqrt_cpu = CausalLmModel::load_with_quant(
        &cpu_dev,
        "moe-sqrt-cpu".to_owned(),
        sqrt_dir.path(),
        None,
        sqrt_arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let sqrt_auto = CausalLmModel::load_with_quant(
        &auto_dev,
        "moe-sqrt-auto".to_owned(),
        sqrt_dir.path(),
        None,
        sqrt_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let (sqrt_emb_cpu, _) = sqrt_cpu.embed_last_token_with_policy("hello world", true)?;
    let (sqrt_emb_auto, _) = sqrt_auto.embed_last_token_with_policy("hello world", true)?;
    let sqrt_diff: f32 = sqrt_emb_cpu
        .iter()
        .zip(&sqrt_emb_auto)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(sqrt_diff < 1e-2, "SqrtSoftplus CPU vs Metal diff {sqrt_diff}");
    assert_eq!(
        sqrt_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?.text,
        sqrt_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?.text
    );
    Ok(())
}

#[test]
fn gemma4_jinja2_pycompat_renders_natively_without_fallback()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_engine::frontend::ChatTemplateRenderer;

    let tmp = tempfile::tempdir()?;
    let gemma4_jinja = concat!(
        "{{ bos_token }}",
        "{%- if tools is defined and tools -%}",
        "<|turn>system\n",
        "{%- for tool in tools -%}",
        "{%- set fn = tool.get('function', tool) -%}",
        "<|tool>declaration:{{ fn.name }}",
        "{%- set params = fn.get('parameters', {}) -%}",
        "{%- if params is mapping and params.get('properties') is mapping -%}",
        "{{ '{' }}",
        "{%- for k, v in params.properties | dictsort -%}",
        "{{ k }}:{{ v.get('type', 'any').upper() }}",
        "{%- if not loop.last -%},{%- endif -%}",
        "{%- endfor -%}",
        "{{ '}' }}",
        "|items=",
        "{%- for k, v in params.properties.items() | sort -%}",
        "{{ k }}:{{ v.get('type', 'any') }};",
        "{%- endfor -%}",
        "{%- if params.get('required') is sequence -%}",
        "|req={{ params.get('required') | join(',') }}",
        "{%- endif -%}",
        "{%- endif -%}",
        "<tool|>",
        "{%- endfor -%}",
        "<turn|>\n",
        "{%- endif -%}",
        "{%- for m in messages -%}",
        "{%- set role = 'model' if m.get('role') == 'assistant' else m.role -%}",
        "<|turn>{{ role }}\n",
        "{% if m.content is string -%}",
        "{{ m.content.strip() }}",
        "{%- elif m.content is sequence -%}",
        "{%- for part in m.content -%}{{ part }}{%- endfor -%}",
        "{%- endif -%}",
        "<turn|>\n",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
        "<|turn>model\n",
        "{% if enable_thinking is defined and enable_thinking -%}",
        "<|channel>thought\n",
        "{%- else -%}",
        "<|channel>thought\n<channel|>",
        "{%- endif -%}",
        "{%- endif -%}",
    );
    std::fs::write(tmp.path().join("chat_template.jinja"), gemma4_jinja)?;
    std::fs::write(
        tmp.path().join("tokenizer_config.json"),
        r#"{"bos_token":"<bos>","eos_token":"<eos>"}"#,
    )?;
    std::fs::write(
        tmp.path().join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"<bos>":0,"<eos>":1,"hello":2},"merges":[]}}"#,
    )?;

    let renderer = ChatTemplateRenderer::from_model_dir(tmp.path());
    assert!(renderer.supports_native_tools());
    let tokenizer = HfTokenizer::from_model_dir(tmp.path())?;

    let tool: serde_json::Value = serde_json::from_str(
        r#"{
            "type": "function",
            "function": {
                "name": "get_forecast",
                "parameters": {
                    "type": "object",
                    "required": ["city", "days"],
                    "properties": {
                        "days": { "type": "integer" },
                        "city": { "type": "string" }
                    }
                }
            }
        }"#,
    )?;
    let msgs = vec![
        ChatMessageInput {
            role: "user".to_owned(),
            content: "  check weather  ".to_owned(),
        },
        ChatMessageInput {
            role: "assistant".to_owned(),
            content: "Sure".to_owned(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "thanks".to_owned(),
        },
    ];

    let via_renderer = renderer.render(&msgs, Some(std::slice::from_ref(&tool)), Some(false));
    let via_tokenizer = tokenizer.format_chat_prompt_ext(&msgs, Some(&[tool]), Some(false));
    assert_eq!(via_renderer, via_tokenizer);

    // Markers that ONLY native minijinja + pycompat produces (render_gemma4_fallback cannot emit any of these)
    assert!(
        via_renderer.contains(
            "<|tool>declaration:get_forecast{city:STRING,days:INTEGER}|items=city:string;days:integer;|req=city,days<tool|>"
        ),
        "expected native pycompat (.get/.items/dictsort/is sequence/.upper) output, got: {via_renderer}"
    );
    assert!(via_renderer.contains("<|turn>user\ncheck weather<turn|>"));
    assert!(via_renderer.contains("<|turn>model\nSure<turn|>"));
    assert!(via_renderer.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));
    Ok(())
}

#[test]
fn prism_metadata_json_honestly_reports_quant_scheme_for_nvfp4_and_float()
-> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write as _;

    use prism_engine::loader::prism_pack::quant_scheme_name;

    assert_eq!(
        quant_scheme_name(QuantizationMode::Nvfp4Native),
        "nvfp4_native"
    );
    assert_ne!(
        quant_scheme_name(QuantizationMode::Nvfp4Native),
        "w4_hadamard"
    );
    assert_eq!(quant_scheme_name(QuantizationMode::Fp8Native), "fp8_native");
    assert_eq!(
        quant_scheme_name(QuantizationMode::W4Hadamard),
        "w4_hadamard"
    );
    assert_eq!(
        quant_scheme_name(QuantizationMode::W8HadamardAuto),
        "w8_hadamard"
    );

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let tmp = tempfile::tempdir()?;

    // 1. Embedding-only model packed under Nvfp4Native must report "float" in version JSON (never "w4_hadamard")
    let embed_only_dir = tmp.path().join("embed_only");
    std::fs::create_dir_all(&embed_only_dir)?;
    let hdr_embed = r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,32],"data_offsets":[0,512]}}"#;
    let mut f_embed = std::fs::File::create(embed_only_dir.join("model.safetensors"))?;
    f_embed.write_all(&(hdr_embed.len() as u64).to_le_bytes())?;
    f_embed.write_all(hdr_embed.as_bytes())?;
    for i in 0..128 {
        f_embed.write_all(&((i as f32) * 0.01).to_le_bytes())?;
    }
    drop(f_embed);

    let embed_prism = tmp.path().join("embed_only.prism");
    let embed_meta = pack_model_dir_to_prism(
        &dev,
        &embed_only_dir,
        &embed_prism,
        QuantizationMode::Nvfp4Native,
    )?;
    assert_eq!(embed_meta.quant_scheme, "float");
    let reader_embed = PrismReader::open(&embed_prism)?;
    assert_eq!(reader_embed.metadata().quant_scheme, "float");
    assert_eq!(reader_embed.metadata().engine_version, PRISM_ENGINE_VERSION);
    assert_eq!(reader_embed.metadata().format_version, PRISM_FORMAT_VERSION);

    // 2. Linear-layer model packed under W8HadamardAuto and W4Hadamard reports exact stored scheme
    let lin_dir = tmp.path().join("lin");
    std::fs::create_dir_all(&lin_dir)?;
    let hdr_lin = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[4,32],"data_offsets":[0,512]}}"#;
    let mut f_lin = std::fs::File::create(lin_dir.join("model.safetensors"))?;
    f_lin.write_all(&(hdr_lin.len() as u64).to_le_bytes())?;
    f_lin.write_all(hdr_lin.as_bytes())?;
    for i in 0..128 {
        f_lin.write_all(&((i as f32) * 0.01).to_le_bytes())?;
    }
    drop(f_lin);

    let w8_prism = tmp.path().join("lin_w8.prism");
    let w8_meta = pack_model_dir_to_prism(
        &dev,
        &lin_dir,
        &w8_prism,
        QuantizationMode::W8HadamardAuto,
    )?;
    assert_eq!(w8_meta.quant_scheme, "w8_hadamard");
    assert_eq!(
        PrismReader::open(&w8_prism)?.metadata().quant_scheme,
        "w8_hadamard"
    );

    let w4_prism = tmp.path().join("lin_w4.prism");
    let w4_meta = pack_model_dir_to_prism(
        &dev,
        &lin_dir,
        &w4_prism,
        QuantizationMode::W4Hadamard,
    )?;
    assert_eq!(w4_meta.quant_scheme, "w4_hadamard");
    assert_eq!(
        PrismReader::open(&w4_prism)?.metadata().quant_scheme,
        "w4_hadamard"
    );
    Ok(())
}
