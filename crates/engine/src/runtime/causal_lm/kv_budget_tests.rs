use prism_hal::HalDeviceInfo;
use prism_protocol::{AccelBackend, KvCacheDtype, QuantizationMode};

use super::{CausalLmModel, GpuKvPrefixPool, resolve_effective_max_context_for_info};
use crate::placement::config::ModelArchConfig;

#[test]
fn effective_max_context_respects_physical_kv_dtype_and_vulkan_scale()
-> Result<(), Box<dyn std::error::Error>> {
    let gib = 1024_u64 * 1024 * 1024;
    let arch = ModelArchConfig::from_json_str(
        r#"{
            "model_type": "qwen3",
            "vocab_size": 1000,
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 131072
        }"#,
    )?;
    let make_gpu = |backend: AccelBackend| HalDeviceInfo {
        abi_version: 210,
        backend,
        total_memory_bytes: 16 * gib,
        available_memory_bytes: 15 * gib,
        safe_mem_budget_bytes: 14 * gib,
        est_bandwidth_gbps: 900.0,
        is_unified_memory: false,
        weight_layout_ver: 2,
        supports_hw_fp8: true,
        supports_hw_nvfp4: true,
        supports_w4_kernel: true,
        supports_metal4_tensor_ops: false,
        supports_graph_capture: true,
        arch_tag: String::new(),
        device_name: "test-gpu".to_owned(),
    };
    let cuda = make_gpu(AccelBackend::Cuda);
    let fp16_ctx = resolve_effective_max_context_for_info(
        &cuda,
        &arch,
        QuantizationMode::W4Hadamard,
        KvCacheDtype::Fp16,
        None,
    );
    let fp8_ctx = resolve_effective_max_context_for_info(
        &cuda,
        &arch,
        QuantizationMode::W4Hadamard,
        KvCacheDtype::Fp8,
        None,
    );
    let int8_ctx = resolve_effective_max_context_for_info(
        &cuda,
        &arch,
        QuantizationMode::W4Hadamard,
        KvCacheDtype::Int8,
        None,
    );
    assert!(fp16_ctx < fp8_ctx, "fp16={fp16_ctx} must fit fewer tokens than fp8={fp8_ctx}");
    assert!(int8_ctx <= fp8_ctx);

    let vulkan = make_gpu(AccelBackend::Vulkan);
    let vk_ctx = resolve_effective_max_context_for_info(
        &vulkan,
        &arch,
        QuantizationMode::W4Hadamard,
        KvCacheDtype::Fp16,
        None,
    );
    assert!(vk_ctx <= int8_ctx && vk_ctx > fp16_ctx);
    Ok(())
}

#[test]
fn prefix_snapshot_lookup_runs_while_metal_kv_prefix_locked()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":16,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"max_position_embeddings":64,"tie_word_embeddings":true,"eos_token_id":15}"#,
    )?;
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"<|im_end|>":15},"merges":[]}}"#,
    )?;
    let ones_16 = vec![1.0f32; 16];
    let eye_16: Vec<f32> = (0..16 * 16).map(|i| if i / 16 == i % 16 { 0.1 } else { 0.0 }).collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed = vec![0.01f32; 16 * 16];
    crate::runtime::causal_lm::tests::write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ],
    )?;
    let dev = prism_hal::HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "snap-test".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;
    assert_eq!(model.max_in_flight_requests(), usize::MAX);
    {
        let mut guard = model.metal_kv_prefix.lock().map_err(|_| "lock poisoned")?;
        guard.touch(0, "salt-a".to_owned(), vec![1, 2, 3, 4]);
        model.sync_metal_prefix_snapshot(&guard);
        assert!(model.metal_kv_prefix.try_lock().is_err());
        assert_eq!(model.lookup_metal_prefix_nonblocking("salt-a", &[1, 2, 3, 9]), 3);
        assert_eq!(model.lookup_metal_prefix_nonblocking("salt-a", &[1, 2, 3, 4]), 3);
        assert_eq!(model.lookup_metal_prefix_nonblocking("salt-b", &[1, 2, 3, 9]), 0);
        guard.clear_slot(0);
        model.sync_metal_prefix_snapshot(&guard);
    }
    assert_eq!(model.lookup_metal_prefix_nonblocking("salt-a", &[1, 2, 3, 9]), 0);

    let auto_dev = prism_hal::HalDevice::initialize(AccelBackend::Auto, None)?;
    if auto_dev.backend() == AccelBackend::Metal {
        let auto_arch = ModelArchConfig::from_model_dir(dir)?;
        let auto_model = CausalLmModel::load_with_quant(
            &auto_dev,
            "snap-metal".to_owned(),
            dir,
            None,
            auto_arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        if auto_model.metal_graph.is_some() {
            assert_eq!(
                auto_model.max_in_flight_requests(),
                auto_model.effective_batch_slots()
            );
        }
    }
    let _ = std::mem::size_of::<GpuKvPrefixPool>();
    Ok(())
}

#[test]
fn metal_wave4_pressure_ratio_uses_try_lock_drops_l2_buffers_and_hooks_step_16()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use prism_protocol::EngineSubmitEnvelope;
    use crate::runtime::causal_lm::{
        GenerateChatRequest, InsertMetalGdnAnchorArgs, SamplingParams,
    };
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::scheduler::kv_pool::GdnAnchorBoundary;
    use crate::scheduler::radix::RadixPrefixCache;

    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":16,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"max_position_embeddings":64,"tie_word_embeddings":true,"eos_token_id":15}"#,
    )?;
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"<|im_end|>":15},"merges":[]}}"#,
    )?;
    let ones_16 = vec![1.0f32; 16];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.0 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed = vec![0.01f32; 16 * 16];
    crate::runtime::causal_lm::tests::write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ],
    )?;

    let dev = prism_hal::HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = Arc::new(CausalLmModel::load_with_quant(
        &dev,
        "wave4-pressure-test".to_owned(),
        dir,
        None,
        arch,
        QuantizationMode::Float,
    )?);

    {
        let mut wave4 = model.metal_wave4.lock().map_err(|_| "wave4 poisoned")?;
        wave4.gdn_anchors.insert_anchor(
            InsertMetalGdnAnchorArgs {
                cache_salt: "salt-1",
                model_id: "wave4-pressure-test",
                weight_fingerprint: model.weight_fingerprint(),
                tokens: vec![1, 2, 3, 4],
                gdn_bytes: vec![0xAB; 4096],
                boundary: GdnAnchorBoundary::TurnEnd,
                no_disk_cache: false,
            },
            &dev,
        );
        assert!(wave4.gdn_anchors.total_bytes() >= 4096);
        // While metal_wave4 lock is held by an active GPU step, apply_memory_pressure_ratio must not block.
        assert_eq!(model.apply_memory_pressure_ratio(0.35), 0);
    }

    let freed = model.apply_memory_pressure_ratio(0.35);
    assert!(freed >= 4096, "expected >= 4096 freed bytes, got {freed}");
    {
        let wave4 = model.metal_wave4.lock().map_err(|_| "wave4 poisoned")?;
        assert_eq!(wave4.gdn_anchors.total_bytes(), 0);
    }

    let cpu_steps = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cpu_steps_cb = Arc::clone(&cpu_steps);
    assert!(model.set_step_boundary_yield_hook(Arc::new(move |step_idx| {
        if let Ok(mut g) = cpu_steps_cb.lock() {
            g.push(step_idx);
        }
    })));
    for s in 0..=32u64 {
        model.poll_step_boundary_yield_at(s);
    }
    assert_eq!(
        *cpu_steps.lock().map_err(|_| "cpu steps poisoned")?,
        vec![0, 16, 32]
    );

    let auto_dev = prism_hal::HalDevice::initialize(AccelBackend::Auto, None)?;
    if auto_dev.backend() == AccelBackend::Metal {
        let auto_arch = ModelArchConfig::from_model_dir(dir)?;
        let auto_model = Arc::new(CausalLmModel::load_with_quant(
            &auto_dev,
            "wave4-metal-hook".to_owned(),
            dir,
            None,
            auto_arch,
            QuantizationMode::W8HadamardAuto,
        )?);
        if let Some(graph) = auto_model.metal_graph() {
            let step_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
            let saw_unlocked = Arc::new(AtomicBool::new(true));
            let hook_model = Arc::clone(&auto_model);
            let hook_calls = Arc::clone(&step_calls);
            let hook_unlocked = Arc::clone(&saw_unlocked);
            assert!(auto_model.set_step_boundary_yield_hook(Arc::new(move |step_idx| {
                if hook_model.metal_kv_prefix.try_lock().is_err()
                    || hook_model.metal_wave4.try_lock().is_err()
                {
                    hook_unlocked.store(false, Ordering::Release);
                }
                if let Ok(mut g) = hook_calls.lock() {
                    g.push(step_idx);
                }
            })));

            let radix = RadixPrefixCache::new(auto_dev.clone(), 4, None);
            let cancel = Arc::new(AtomicBool::new(false));
            let msgs = vec![ChatMessageInput {
                role: "user".to_owned(),
                content: "a b".to_owned(),
            }];
            let params = SamplingParams {
                max_tokens: 20,
                temperature: 0.0,
                ..Default::default()
            };
            let env = EngineSubmitEnvelope {
                cache_salt: "step-hook".to_owned(),
                no_disk_cache: false,
                ..Default::default()
            };
            let _ = auto_model.generate_chat(
                &auto_dev,
                &radix,
                &GenerateChatRequest {
                    messages: &msgs,
                    media: &[],
                    params: &params,
                    envelope: &env,
                    cancel: &cancel,
                },
                |_| {},
            )?;
            assert!(saw_unlocked.load(Ordering::Acquire));
            let recorded = step_calls.lock().map_err(|_| "calls poisoned")?.clone();
            assert!(
                recorded.contains(&0),
                "expected step 0 boundary poll, got {recorded:?}"
            );

            // Also verify real MetalSlotSwapPool L2 eviction bytes are released by apply_memory_pressure_ratio.
            {
                let mut wave4 = auto_model.metal_wave4.lock().map_err(|_| "wave4 poisoned")?;
                let _ = wave4.slot_swap.evict_slot_tracked(
                    crate::runtime::causal_lm::generation::async_decode::slot_swap::EvictSlotArgs {
                        graph,
                        device: &auto_dev,
                        slot_idx: 0,
                        cache_salt: "swap-l2-shrink",
                        tokens: &[1, 2, 3, 4],
                        no_disk_cache: false,
                        nvme: None,
                    },
                )?;
            }
            let freed_metal = auto_model.apply_memory_pressure_ratio(0.35);
            assert!(
                freed_metal > 0,
                "expected Metal L2 swap pool bytes freed, got {freed_metal}"
            );
        }
    }
    Ok(())
}
