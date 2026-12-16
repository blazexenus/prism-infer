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
            assert_eq!(auto_model.max_in_flight_requests(), 1);
        }
    }
    let _ = std::mem::size_of::<GpuKvPrefixPool>();
    Ok(())
}
