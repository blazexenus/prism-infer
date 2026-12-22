pub mod arbitrator;
pub mod config;
pub mod solver;

pub use arbitrator::{
    ArbitratedDevice, ArbitratorError, EngineTierRole, GlobalMemoryArbitrator, HostMemorySnapshot,
    HugePageAllocationPlan, HugePagePolicy, MemoryLeaseGuard, ResolvedPageSize, ScheduleDecision,
    WorkloadPhase,
};
pub use solver::{
    ActualKvLayout, ColdExpertExecutionMode, ColdExpertPhase, ExpertPrefetchPlan,
    LayerResidencyBreakdown, NvmeIoStrategy, PlacementDecision, PlacementOptions, PlacementTier,
    VramSafetyProfile, compute_safe_vram_budget, compute_wddm_safe_budget,
    resolve_actual_kv_layout, select_cold_expert_execution_mode, solve_placement,
    solve_placement_with_arbitrator, solve_placement_with_host_memory,
    solve_placement_with_options,
};

#[cfg(test)]
mod tests {
    use prism_hal::{HalDevice, HalDeviceInfo, W8GemvShape};
    use prism_protocol::{
        AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec, PRISM_ENGINE_VERSION,
        PRISM_FORMAT_VERSION, PlacementTier, QuantizationMode,
    };

    use super::arbitrator::HostMemorySnapshot;
    use super::config::{ModelArchConfig, ModelFamily};
    use super::solver::{
        NvmeIoStrategy, PlacementOptions, VramSafetyProfile, compute_wddm_safe_budget,
        solve_placement, solve_placement_with_host_memory,
    };
    use crate::loader::prism_pack::{
        DEFAULT_GROUP_SIZE, DEFAULT_WHT_BLOCK_SIZE, PRISM_PAGE_ALIGN, PrismReader,
        PrismWriteTensor, adaptive_hadamard_block, quantize_matrix_w4_hadamard,
        quantize_matrix_w8_hadamard, write_prism_v2,
    };

    #[test]
    fn prism_v2_hadamard_roundtrip_version_json_and_16kb_alignment()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let (out_dim, in_dim) = (32, 128);
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 13) % 19) as f32 - 9.0) * 0.1)
            .collect();

        // Reference FP32 y = W * x
        let mut y_ref = vec![0.0f32; out_dim];
        for r in 0..out_dim {
            let mut sum = 0.0f32;
            for c in 0..in_dim {
                sum += weights[r * in_dim + c] * x[c];
            }
            y_ref[r] = sum;
        }

        // Quantize with WHT rotation and write to 16KB-aligned .prism v2
        let qmat = quantize_matrix_w8_hadamard(
            &dev,
            out_dim,
            in_dim,
            &weights,
            DEFAULT_GROUP_SIZE,
            DEFAULT_WHT_BLOCK_SIZE,
        )?;
        let tmp = tempfile::tempdir()?;
        let prism_path = tmp.path().join("test.prism");
        let written_meta = write_prism_v2(
            &prism_path,
            &[PrismWriteTensor::W8Hadamard {
                name: "proj.weight".to_owned(),
                mat: &qmat,
            }],
        )?;
        assert_eq!(written_meta.engine_version, PRISM_ENGINE_VERSION);
        assert_eq!(written_meta.format_version, PRISM_FORMAT_VERSION);

        let reader = PrismReader::open(&prism_path)?;
        assert_eq!(reader.metadata().engine_version, PRISM_ENGINE_VERSION);
        assert_eq!(reader.metadata().format_version, PRISM_FORMAT_VERSION);
        assert_eq!(reader.metadata().tensor_count, 1);
        let entry = reader.entry("proj.weight").ok_or("missing entry")?;
        assert_eq!(PRISM_PAGE_ALIGN, 16_384);
        assert_eq!(
            entry.data_offset % (PRISM_PAGE_ALIGN as u64),
            0,
            "data_offset must be 16KB page aligned"
        );
        assert_eq!(
            entry.scales_offset % (PRISM_PAGE_ALIGN as u64),
            0,
            "scales_offset must be 16KB page aligned"
        );
        let loaded = reader.read_w8_matrix("proj.weight")?;

        // Rotate input x with the same orthogonal WHT: (W H) (H x) = W x
        let mut x_rot = x.clone();
        dev.wht_block_f32(loaded.wht_block_size, &mut x_rot)?;
        let mut y_q8 = vec![0.0f32; out_dim];
        dev.gemv_w8a32(
            W8GemvShape {
                out_dim,
                in_dim,
                group_size: loaded.group_size,
            },
            &x_rot,
            &loaded.weights_q8,
            &loaded.scales,
            &mut y_q8,
        )?;

        for (r, (a, b)) in y_ref.iter().zip(y_q8.iter()).enumerate() {
            assert!(
                (a - b).abs() < 0.08,
                "row {r} W8 Hadamard error too large: ref={a} got={b}"
            );
        }
        Ok(())
    }

    #[test]
    fn placement_solver_evaluates_qwen3_and_rejects_unknown_arch() -> Result<(), Box<dyn std::error::Error>> {
        let qwen_json = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#;
        let arch = ModelArchConfig::from_json_str(qwen_json)?;
        assert_eq!(arch.family, ModelFamily::Qwen3);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let hw = HardwareConfig::default();
        let spec = ModelSpec {
            id: "qwen3-1.7b".to_owned(),
            aliases: Vec::new(),
            path: "/tmp/qwen3".to_owned(),
            task: Default::default(),
            quantization: Default::default(),
            kv_cache_dtype: KvCacheDtype::default(),
            residency: Default::default(),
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
        let decision = solve_placement(dev.info(), &hw, &spec, &arch);
        assert_eq!(decision.tier, PlacementTier::Optimal);

        let bad = ModelArchConfig::from_json_str(r#"{"model_type":"legacy_rnn","vocab_size":10,"hidden_size":10,"num_hidden_layers":1,"num_attention_heads":1}"#);
        assert!(bad.is_err());
        Ok(())
    }

    #[test]
    fn prism_v2_w4_hadamard_and_adaptive_block_and_auto_routing()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(adaptive_hadamard_block(4096, 128), 128);
        assert_eq!(adaptive_hadamard_block(192, 128), 64);
        assert_eq!(adaptive_hadamard_block(96, 128), 32);
        assert_eq!(adaptive_hadamard_block(50, 128), 1);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let (out_dim, in_dim) = (16, 128);
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.04)
            .collect();
        let q4 = quantize_matrix_w4_hadamard(
            &dev,
            out_dim,
            in_dim,
            &weights,
            DEFAULT_GROUP_SIZE,
            DEFAULT_WHT_BLOCK_SIZE,
        )?;
        let tmp = tempfile::tempdir()?;
        let prism_path = tmp.path().join("w4.prism");
        write_prism_v2(
            &prism_path,
            &[PrismWriteTensor::W4Hadamard {
                name: "w4.weight".to_owned(),
                mat: &q4,
            }],
        )?;
        let loaded = PrismReader::open(&prism_path)?.read_w4_matrix("w4.weight")?;
        assert_eq!(loaded.wht_block_size, 128);
        assert_eq!(loaded.weights_q4_packed.len(), out_dim * (in_dim / 2));

        // Verify 16GB RTX 5080 (NVFP4) vs Legacy GPU (W4Hadamard fallback) on 12B model
        let gemma_12b_json = r#"{
            "model_type": "gemma3",
            "architectures": ["Gemma3ForCausalLM"],
            "vocab_size": 262144,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "max_position_embeddings": 131072
        }"#;
        let arch = ModelArchConfig::from_json_str(gemma_12b_json)?;
        let hw = HardwareConfig::default();
        let mut spec = ModelSpec {
            id: "gemma-4-12b".to_owned(),
            aliases: Vec::new(),
            path: "/tmp/gemma4".to_owned(),
            task: Default::default(),
            quantization: QuantizationMode::Auto,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: Default::default(),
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
        let rtx5080 = HalDeviceInfo {
            abi_version: 200,
            backend: AccelBackend::Cuda,
            total_memory_bytes: 16 * 1024 * 1024 * 1024,
            available_memory_bytes: 15 * 1024 * 1024 * 1024,
            safe_mem_budget_bytes: 14 * 1024 * 1024 * 1024,
            est_bandwidth_gbps: 960.0,
            is_unified_memory: false,
            weight_layout_ver: 2,
            supports_hw_fp8: true,
            supports_hw_nvfp4: true,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: "sm_120".to_owned(),
            device_name: "RTX 5080".to_owned(),
        };
        let dec_5080 = solve_placement(&rtx5080, &hw, &spec, &arch);
        assert_eq!(dec_5080.tier, PlacementTier::Optimal);
        assert_eq!(dec_5080.resolved_quantization, QuantizationMode::Nvfp4Native);

        let mut legacy_gpu = rtx5080;
        legacy_gpu.supports_hw_nvfp4 = false;
        legacy_gpu.arch_tag = "sm_89".to_owned();
        let dec_legacy = solve_placement(&legacy_gpu, &hw, &spec, &arch);
        assert_eq!(dec_legacy.tier, PlacementTier::Optimal);
        assert_eq!(dec_legacy.resolved_quantization, QuantizationMode::W4Hadamard);

        // Explicit Nvfp4Native on legacy GPU must also gracefully fall back to W4Hadamard
        spec.quantization = QuantizationMode::Nvfp4Native;
        let dec_explicit = solve_placement(&legacy_gpu, &hw, &spec, &arch);
        assert_eq!(dec_explicit.resolved_quantization, QuantizationMode::W4Hadamard);
        Ok(())
    }

    #[test]
    fn waterfall_wddm_budget_degraded_ram_and_nvme_async_expert_lru()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Windows WDDM ~88% safe VRAM budget on 16GB RTX 5080 (~14.0 GiB)
        let total_16g = 16 * 1024 * 1024 * 1024_u64;
        let avail_15_5g = total_16g - 512 * 1024 * 1024;
        let wddm_budget = compute_wddm_safe_budget(total_16g, avail_15_5g);
        let ratio = wddm_budget as f64 / total_16g as f64;
        assert!(
            (0.86..=0.89).contains(&ratio),
            "expected ~88% WDDM safe ratio on 16GB GPU, got {ratio:.4}"
        );

        let rtx5080_wddm = HalDeviceInfo {
            abi_version: 200,
            backend: AccelBackend::Cuda,
            total_memory_bytes: total_16g,
            available_memory_bytes: avail_15_5g,
            safe_mem_budget_bytes: wddm_budget,
            est_bandwidth_gbps: 960.0,
            is_unified_memory: false,
            weight_layout_ver: 2,
            supports_hw_fp8: true,
            supports_hw_nvfp4: true,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: "sm_120".to_owned(),
            device_name: "RTX 5080".to_owned(),
        };

        // 2. 35B-A3B MoE on 16GB RTX 5080 -> DegradedRam (backbone on GPU, cold experts in pinned RAM)
        let moe_35b_json = r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 1408,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#;
        let moe_35b = ModelArchConfig::from_json_str(moe_35b_json)?;
        let hw_ram = HardwareConfig {
            radix_l2_pinned_gb: 24,
            moe_pinned_gb: Some(24),
            radix_l3_max_gb: 128,
            nvme_expert_staging_slots: 4,
            ..HardwareConfig::default()
        };
        let mut spec = ModelSpec {
            id: "qwen3-35b-a3b".to_owned(),
            aliases: Vec::new(),
            path: "logical://qwen3-35b-a3b".to_owned(),
            task: Default::default(),
            quantization: QuantizationMode::Auto,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: Default::default(),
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
        let gib = 1024u64 * 1024 * 1024;
        let dec_moe_ram = solve_placement_with_host_memory(
            &rtx5080_wddm,
            &hw_ram,
            &spec,
            &moe_35b,
            PlacementOptions {
                allow_degraded_offload: false,
                platform_override: Some(VramSafetyProfile::WindowsWddm),
            },
            HostMemorySnapshot {
                total_ram_bytes: 64 * gib,
                free_ram_bytes: 48 * gib,
                is_windows: true,
            },
            None,
        );
        assert_eq!(dec_moe_ram.tier, PlacementTier::DegradedRam);
        assert_eq!(dec_moe_ram.resolved_quantization, QuantizationMode::Nvfp4Native);
        assert!(dec_moe_ram.residency.pinned_ram_bytes > 0);
        assert!(dec_moe_ram.residency.gpu_expert_layers > 0);
        assert!(dec_moe_ram.residency.ram_expert_layers > 0);
        assert!(dec_moe_ram.sync_mmap_forbidden);

        // 3. 100B+ MoE exceeding VRAM + Pinned RAM -> DegradedNvme with async LRU prefetch plan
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
        let moe_110b = ModelArchConfig::from_json_str(moe_110b_json)?;
        spec.id = "moe-110b-a4b".to_owned();
        let dec_nvme = solve_placement(&rtx5080_wddm, &hw_ram, &spec, &moe_110b);
        assert_eq!(dec_nvme.tier, PlacementTier::DegradedNvme);
        assert!(dec_nvme.sync_mmap_forbidden);
        let plan = dec_nvme
            .expert_prefetch_plan
            .as_ref()
            .ok_or("expected ExpertPrefetchPlan for DegradedNvme")?;
        assert_eq!(plan.strategy, NvmeIoStrategy::AsyncLruPrefetch);
        assert!(plan.sync_mmap_rejected);
        assert_eq!(plan.staging_slots, 4);
        assert!(plan.prefetch_queue_depth >= 4);
        assert!(plan.lru_cache_capacity_experts > 0);

        // 4. Dense model exceeding VRAM + RAM MUST fuse and reject sync mmap
        let dense_70b_json = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 128256,
            "hidden_size": 8192,
            "intermediate_size": 28672,
            "num_hidden_layers": 80,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#;
        let dense_70b = ModelArchConfig::from_json_str(dense_70b_json)?;
        spec.id = "llama-70b".to_owned();
        let dec_dense_fuse = solve_placement(&rtx5080_wddm, &hw_ram, &spec, &dense_70b);
        assert_eq!(dec_dense_fuse.tier, PlacementTier::Fused);
        assert!(dec_dense_fuse.expert_prefetch_plan.is_none());
        assert!(dec_dense_fuse.sync_mmap_forbidden);
        Ok(())
    }

    #[test]
    fn streaming_prism_packer_manifest_version_json_and_gguf_dir_guard()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;
        use crate::loader::prism_pack::{
            PrismCacheManifest, ensure_or_pack_prism_cache, evict_prism_cache_lru,
        };
        use crate::loader::safetensors::SafeTensorsStore;

        let tmp = tempfile::tempdir()?;
        let model_dir = tmp.path().join("src_model");
        std::fs::create_dir_all(&model_dir)?;
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"qwen3","vocab_size":8,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2}"#,
        )?;
        // Write 1 linear [16, 32] F32 + 1 embed [8, 32] F32 + 1 I64 [4] tensor
        let header = r#"{
            "model.embed_tokens.weight":{"dtype":"F32","shape":[8,32],"data_offsets":[0,1024]},
            "model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[16,32],"data_offsets":[1024,3072]},
            "model.ple.multipliers":{"dtype":"I64","shape":[4],"data_offsets":[3072,3104]}
        }"#;
        let mut st_file = std::fs::File::create(model_dir.join("model.safetensors"))?;
        st_file.write_all(&(header.len() as u64).to_le_bytes())?;
        st_file.write_all(header.as_bytes())?;
        for i in 0..(8 * 32 + 16 * 32) {
            st_file.write_all(&(((i % 13) as f32 - 6.0) * 0.05).to_le_bytes())?;
        }
        for v in [11i64, 23, 37, 41] {
            st_file.write_all(&v.to_le_bytes())?;
        }
        drop(st_file);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cache_dir = tmp.path().join("prism_cache");
        let (prism_path, meta) = ensure_or_pack_prism_cache(
            &dev,
            &model_dir,
            &cache_dir,
            1,
            QuantizationMode::W8HadamardAuto,
        )?;
        assert_eq!(meta.engine_version, PRISM_ENGINE_VERSION);
        assert_eq!(meta.format_version, PRISM_FORMAT_VERSION);
        assert_eq!(meta.quant_scheme, "w8_hadamard");
        assert_eq!(meta.tensor_count, 3);

        // Verify manifest.json carries version metadata
        let manifest_raw = std::fs::read_to_string(cache_dir.join("manifest.json"))?;
        let manifest: PrismCacheManifest = serde_json::from_str(&manifest_raw)?;
        assert_eq!(manifest.engine_version, PRISM_ENGINE_VERSION);
        assert_eq!(manifest.format_version, PRISM_FORMAT_VERSION);
        assert_eq!(manifest.entries.len(), 1);

        // Verify SafeTensorsStore transparently opens the .prism file (including I64 + W8Hadamard)
        let prism_store = SafeTensorsStore::open_file(&prism_path)?;
        let (i64_shape, i64_vals) = prism_store.read_i64("model.ple.multipliers")?;
        assert_eq!(i64_shape, vec![4]);
        assert_eq!(i64_vals, vec![11, 23, 37, 41]);
        let rr = prism_store.open_row_reader("model.embed_tokens.weight")?;
        let mut row0 = vec![0.0f32; 32];
        rr.read_row_into(0, &mut row0)?;
        assert!((row0[0] - (-0.30)).abs() < 1e-5);

        // Verify LRU eviction removes .prism files exceeding budget
        let evicted = evict_prism_cache_lru(&cache_dir, 1)?;
        assert_eq!(evicted, 1);

        // Verify directory with 2 unrelated .gguf files fails fast instead of silently merging
        let bad_gguf_dir = tmp.path().join("ambig_gguf");
        std::fs::create_dir_all(&bad_gguf_dir)?;
        std::fs::write(bad_gguf_dir.join("model_q4.gguf"), b"GGUF")?;
        std::fs::write(bad_gguf_dir.join("model_q8.gguf"), b"GGUF")?;
        assert!(SafeTensorsStore::open_dir(&bad_gguf_dir).is_err());
        Ok(())
    }

    #[test]
    fn placement_honors_actual_kv_width_split_pinned_budgets_and_telemetry_calibration()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::arbitrator::HostMemorySnapshot;
        use super::solver::{
            ColdExpertExecutionMode, ColdExpertPhase, select_cold_expert_execution_mode,
            solve_placement_with_host_memory,
        };

        let moe_35b_json = r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 1408,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#;
        let arch = ModelArchConfig::from_json_str(moe_35b_json)?;
        let gib = 1024 * 1024 * 1024_u64;
        let rtx5080 = HalDeviceInfo {
            abi_version: 200,
            backend: AccelBackend::Cuda,
            total_memory_bytes: 16 * gib,
            available_memory_bytes: 15 * gib,
            safe_mem_budget_bytes: 14 * gib,
            est_bandwidth_gbps: 960.0,
            is_unified_memory: false,
            weight_layout_ver: 2,
            supports_hw_fp8: true,
            supports_hw_nvfp4: true,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: "sm_120".to_owned(),
            device_name: "RTX 5080".to_owned(),
        };
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let spec = ModelSpec {
            id: "qwen3-35b-a3b".to_owned(),
            aliases: Vec::new(),
            path: "logical://qwen3-35b-a3b".to_owned(),
            task: Default::default(),
            quantization: QuantizationMode::Auto,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: Default::default(),
            max_context_len: 8192,
            sla_min_kv_tokens: 8192,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };

        // CPU fallback SequenceKvState allocates 4 bytes/elem (F32) even when Fp8 is requested.
        let cpu_dec = solve_placement_with_host_memory(
            cpu_dev.info(),
            &HardwareConfig::default(),
            &spec,
            &arch,
            PlacementOptions::default(),
            HostMemorySnapshot {
                total_ram_bytes: 64 * gib,
                free_ram_bytes: 48 * gib,
                is_windows: false,
            },
            None,
        );
        assert_eq!(cpu_dec.actual_kv_bytes_per_elem, 4);
        assert_eq!(cpu_dec.kv_scale_bytes_per_head, 0);

        // Windows pinned ceiling enforces min(configured=24 GiB, free=20/2=10 GiB, total=32-8=24 GiB) -> 10 GiB
        let hw_explicit = HardwareConfig {
            l2_kv_pinned_gb: Some(4),
            moe_pinned_gb: Some(24),
            radix_l3_max_gb: 128,
            nvme_expert_staging_slots: 4,
            ..HardwareConfig::default()
        };
        let mut dec = solve_placement_with_host_memory(
            &rtx5080,
            &hw_explicit,
            &spec,
            &arch,
            PlacementOptions {
                allow_degraded_offload: true,
                platform_override: Some(VramSafetyProfile::WindowsWddm),
            },
            HostMemorySnapshot {
                total_ram_bytes: 32 * gib,
                free_ram_bytes: 20 * gib,
                is_windows: true,
            },
            None,
        );
        assert_eq!(dec.actual_kv_bytes_per_elem, 1);
        assert_eq!(dec.kv_scale_bytes_per_head, 0);
        assert_eq!(dec.pinned_moe_budget_bytes, 10 * gib);
        assert_eq!(dec.cold_expert_decode_policy, ColdExpertExecutionMode::CpuSimdInPlace);
        assert_eq!(dec.cold_expert_prefill_policy, ColdExpertExecutionMode::GpuBatchDma);

        // Lock down Int8 -> (1, 2), Fp8 -> (1, 0), Fp16 -> (2, 0) on both CUDA and Metal
        let mut metal_dev = rtx5080.clone();
        metal_dev.backend = AccelBackend::Metal;
        metal_dev.is_unified_memory = true;
        metal_dev.device_name = "Apple M4 Max".to_owned();
        for backend_dev in [&rtx5080, &metal_dev] {
            for (dtype, exp_elem, exp_scale) in [
                (KvCacheDtype::Fp8, 1_u8, 0_u8),
                (KvCacheDtype::Int8, 1_u8, 2_u8),
                (KvCacheDtype::Fp16, 2_u8, 0_u8),
            ] {
                let mut dtype_spec = spec.clone();
                dtype_spec.kv_cache_dtype = dtype;
                let dtype_dec = solve_placement_with_host_memory(
                    backend_dev,
                    &hw_explicit,
                    &dtype_spec,
                    &arch,
                    PlacementOptions {
                        allow_degraded_offload: true,
                        platform_override: None,
                    },
                    HostMemorySnapshot {
                        total_ram_bytes: 32 * gib,
                        free_ram_bytes: 20 * gib,
                        is_windows: backend_dev.backend == AccelBackend::Cuda,
                    },
                    None,
                );
                assert_eq!(
                    (dtype_dec.actual_kv_bytes_per_elem, dtype_dec.kv_scale_bytes_per_head),
                    (exp_elem, exp_scale),
                    "backend={:?} dtype={dtype:?}",
                    backend_dev.backend
                );
            }
        }

        // Phase-aware routing helper
        assert_eq!(
            select_cold_expert_execution_mode(ColdExpertPhase::Decode, 1, 4, true, false, None),
            ColdExpertExecutionMode::CpuSimdInPlace
        );
        assert_eq!(
            select_cold_expert_execution_mode(ColdExpertPhase::Prefill, 16, 4, true, false, None),
            ColdExpertExecutionMode::GpuBatchDma
        );

        // Telemetry feedback anti-thrash calibration
        dec.calibrate_with_telemetry(512 * 1024 * 1024, 0.15, 140.0);
        assert_eq!(dec.measured_cold_read_bytes, 512 * 1024 * 1024);
        assert_eq!(dec.measured_hit_rate_ema, Some(0.15));
        assert_eq!(dec.prefetch_depth, 0);
        Ok(())
    }

    #[test]
    fn budget_overrides_deterministically_drive_fullgpu_to_hostpinned_to_nvme_transitions()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::arbitrator::HostMemorySnapshot;
        use super::solver::{PlacementSolverEnv, solve_placement_with_env};

        let gib = 1024_u64 * 1024 * 1024;
        let mib = 1024_u64 * 1024;
        let gpu = HalDeviceInfo {
            abi_version: 210,
            backend: AccelBackend::Cuda,
            device_name: "RTX 5080".to_owned(),
            total_memory_bytes: 16 * gib,
            available_memory_bytes: 15 * gib,
            safe_mem_budget_bytes: 14 * gib,
            is_unified_memory: false,
            est_bandwidth_gbps: 834.0,
            weight_layout_ver: 2,
            supports_hw_fp8: true,
            supports_hw_nvfp4: true,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: "sm_120".to_owned(),
        };
        let host = HostMemorySnapshot {
            total_ram_bytes: 64 * gib,
            free_ram_bytes: 48 * gib,
            is_windows: false,
        };
        // ~15B total MoE (W4 ≈ 8.5 GiB weights, ~1.3 GiB backbone + KV)
        let arch = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "qwen3_moe",
                "architectures": ["Qwen3MoeForCausalLM"],
                "vocab_size": 151936,
                "hidden_size": 2048,
                "intermediate_size": 2048,
                "moe_intermediate_size": 1024,
                "num_experts": 64,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "max_position_embeddings": 32768
            }"#,
        )?;
        let spec = ModelSpec {
            id: "moe-15b-sim".to_owned(),
            aliases: Vec::new(),
            path: "logical://moe-15b-sim".to_owned(),
            task: Default::default(),
            quantization: QuantizationMode::W4Hadamard,
            kv_cache_dtype: KvCacheDtype::Fp8,
            residency: Default::default(),
            max_context_len: 4096,
            sla_min_kv_tokens: 4096,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let opts = PlacementOptions {
            allow_degraded_offload: true,
            platform_override: Some(VramSafetyProfile::ComputeHeadless),
        };
        let solver_env = PlacementSolverEnv {
            host_memory: host,
            arbitrator_avail_pinned_bytes: None,
            storage_tier: Some(prism_hal::StorageTierKind::NvmeLocal),
        };

        // 1. Generous VRAM override (12 GiB) -> Tier-1 FastVram
        let hw_t1 = HardwareConfig {
            vram_budget_mb: Some(12 * 1024),
            pinned_ram_budget_mb: Some(16 * 1024),
            ..HardwareConfig::default()
        };
        let dec_t1 = solve_placement_with_env(&gpu, &hw_t1, &spec, &arch, opts, solver_env);
        assert_eq!(dec_t1.tier, PlacementTier::Optimal, "reason={}", dec_t1.reason);

        // 2. Tight VRAM override (4 GiB) + generous Pinned RAM (12 GiB) -> Tier-2 RamHybrid
        let hw_t2 = HardwareConfig {
            vram_budget_mb: Some(4 * 1024),
            pinned_ram_budget_mb: Some(12 * 1024),
            ..HardwareConfig::default()
        };
        let dec_t2 = solve_placement_with_env(&gpu, &hw_t2, &spec, &arch, opts, solver_env);
        assert_eq!(dec_t2.tier, PlacementTier::DegradedRam, "reason={}", dec_t2.reason);
        assert!(dec_t2.residency.gpu_resident_bytes <= 4 * 1024 * mib);
        assert_eq!(dec_t2.pinned_moe_budget_bytes, 12 * 1024 * mib);

        // 3. Tight VRAM (2 GiB) + tight Pinned RAM (1 GiB) -> Tier-3A DegradedNvme
        let hw_t3 = HardwareConfig {
            vram_budget_mb: Some(2 * 1024),
            pinned_ram_budget_mb: Some(1024),
            nvme_expert_staging_slots: 8,
            ..HardwareConfig::default()
        };
        let dec_t3 = solve_placement_with_env(&gpu, &hw_t3, &spec, &arch, opts, solver_env);
        assert_eq!(dec_t3.tier, PlacementTier::DegradedNvme, "reason={}", dec_t3.reason);
        assert_eq!(dec_t3.pinned_moe_budget_bytes, 1024 * mib);
        assert!(dec_t3.expert_prefetch_plan.is_some());
        Ok(())
    }
}
