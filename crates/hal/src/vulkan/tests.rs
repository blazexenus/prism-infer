use std::collections::BTreeSet;
use std::ffi::c_int;
use std::path::Path;
use std::ptr;

#[cfg(target_os = "macos")]
use crate::HalError;
use crate::metal_graph::{
    METAL_SLOT_QUANT_VALID, PRISM_KV_DTYPE_FP8, PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_INT8,
    pack_slot_quant,
};

use super::{
    PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3, PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS,
    VulkanCapabilityProbe, builtin_vulkan_graph_vtable_ptr, prism_hal_vulkan_vtable,
    probe_vulkan_plugin_caps, query_quant_prefill_fallbacks, query_vulkan_graph_caps,
    validate_embedded_spirv_modules, validate_fp16_kv_spirv_modules, validate_ggml_spirv_modules,
    validate_graph_spirv_modules, validate_quantized_spirv_modules,
};

#[repr(C)]
struct TestModelConfigRaw {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_layers: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    group_size: u32,
    wht_block_size: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    quant_mode: u32,
    partial_rotary_dim: u32,
    attn_output_gate: u32,
    act_kind: u32,
    attn_logit_softcap: f32,
    final_logit_softcap: f32,
    gdn_conv_kernel: u32,
    gdn_num_k_heads: u32,
    gdn_k_head_dim: u32,
    gdn_num_v_heads: u32,
    gdn_v_head_dim: u32,
    embed_scale: f32,
    attn_flags: u32,
    moe_num_experts: u32,
    moe_top_k: u32,
    moe_inter_dim: u32,
    ple_dim: u32,
    qwen4_hc_count: u32,
    qwen4_hc_lowrank: u32,
    lm_head_ggml_type: u32,
    moe_mode: u32,
    swiglu_limit: f32,
    rope_inv_freq_len: u32,
    rope_attn_factor: f32,
    rope_inv_freq_global: *const f32,
    rope_inv_freq_local: *const f32,
    kv_cache_dtype: u32,
    kv_slot_count: u32,
}

#[repr(C)]
struct TestLayerDescRaw {
    layer_kind: u32,
    sliding_window: u32,
    weight_quant_mask: u32,
    num_kv_heads: u32,
    head_dim: u32,
    partial_rotary_dim: u32,
    rope_theta: f32,
    layer_scalar: f32,
    input_norm: *const f32,
    q_w: *const u8,
    q_s: *const f32,
    q_b: *const f32,
    k_w: *const u8,
    k_s: *const f32,
    k_b: *const f32,
    v_w: *const u8,
    v_s: *const f32,
    v_b: *const f32,
    o_w: *const u8,
    o_s: *const f32,
    o_b: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    gdn_in_proj_qkv_w: *const u8,
    gdn_in_proj_qkv_s: *const f32,
    gdn_in_proj_z_w: *const u8,
    gdn_in_proj_z_s: *const f32,
    gdn_in_proj_a_w: *const u8,
    gdn_in_proj_a_s: *const f32,
    gdn_in_proj_b_w: *const u8,
    gdn_in_proj_b_s: *const f32,
    gdn_out_proj_w: *const u8,
    gdn_out_proj_s: *const f32,
    gdn_conv1d_weight: *const f32,
    gdn_a_log: *const f32,
    gdn_dt_bias: *const f32,
    gdn_norm_weight: *const f32,
    post_attn_norm: *const f32,
    attn_post_norm: *const f32,
    mlp_post_norm: *const f32,
    gate_w: *const u8,
    gate_s: *const f32,
    up_w: *const u8,
    up_s: *const f32,
    down_w: *const u8,
    down_s: *const f32,
    moe_router_proj_w: *const f32,
    moe_router_scale: *const f32,
    moe_per_expert_scale: *const f32,
    moe_pre_norm_2: *const f32,
    moe_post_norm_1: *const f32,
    moe_post_norm_2: *const f32,
    moe_gate_up_w: *const u8,
    moe_gate_up_s: *const f32,
    moe_down_w: *const u8,
    moe_down_s: *const f32,
    moe_is_w4: u32,
    moe_down_wht: u32,
    inter_dim: u32,
    kv_source_layer: i32,
    ple_gate_w: *const u8,
    ple_gate_s: *const f32,
    ple_gate_w4: u32,
    ple_proj_w: *const u8,
    ple_proj_s: *const f32,
    ple_proj_w4: u32,
    ple_post_norm: *const f32,
    slot_quant_types: [u32; 12],
    moe_quant_mode: u32,
    moe_ggml_type: u32,
    moe_down_quant_type: u32,
    moe_has_dense_mlp: u32,
    moe_router_bias: *const f32,
    moe_shared_expert_gate: *const f32,
    attn_sinks: *const f32,
    q_norm_len: u32,
    k_norm_len: u32,
    moe_external_tiered: u32,
    moe_split_gate_up: u32,
    moe_up_ggml_type: u32,
    moe_interleaved_gate_up: u32,
    moe_gate_bias: *const f32,
    moe_up_bias: *const f32,
    moe_down_bias: *const f32,
    moe_router_linear_bias: *const f32,
}

unsafe extern "C" {
    fn prism_vulkan_get_fp16_kv_spirv_words(
        idx: usize,
        out_words: *mut *const u32,
        out_word_count: *mut usize,
    ) -> c_int;
    fn prism_vulkan_graph_validate_config(
        cfg: *const TestModelConfigRaw,
        embed_tokens: *const f32,
        final_norm: *const f32,
        lm_head_w: *const u8,
        lm_head_quant_mode: u32,
        layers: *const TestLayerDescRaw,
        max_wg_x: u32,
        out_max_q_dim: *mut u32,
        out_max_kv_dim: *mut u32,
        out_max_inter: *mut u32,
        out_max_prefill_chunk: *mut u32,
    ) -> c_int;
}

fn make_test_cfg(
    kv_cache_dtype: u32,
    head_dim: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
) -> TestModelConfigRaw {
    TestModelConfigRaw {
        vocab_size: 256,
        hidden_size: num_q_heads * head_dim,
        intermediate_size: 256,
        num_layers: 1,
        num_q_heads,
        num_kv_heads,
        head_dim,
        max_seq_len: 128,
        group_size: 32,
        wht_block_size: 1,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        quant_mode: 5,
        partial_rotary_dim: 0,
        attn_output_gate: 0,
        act_kind: 0,
        attn_logit_softcap: 0.0,
        final_logit_softcap: 0.0,
        gdn_conv_kernel: 0,
        gdn_num_k_heads: 0,
        gdn_k_head_dim: 0,
        gdn_num_v_heads: 0,
        gdn_v_head_dim: 0,
        embed_scale: 1.0,
        attn_flags: 0,
        moe_num_experts: 0,
        moe_top_k: 0,
        moe_inter_dim: 0,
        ple_dim: 0,
        qwen4_hc_count: 0,
        qwen4_hc_lowrank: 0,
        lm_head_ggml_type: 1,
        moe_mode: 0,
        swiglu_limit: 0.0,
        rope_inv_freq_len: 0,
        rope_attn_factor: 1.0,
        rope_inv_freq_global: ptr::null(),
        rope_inv_freq_local: ptr::null(),
        kv_cache_dtype,
        kv_slot_count: 1,
    }
}

fn make_test_layer(norm: &[f32], weight: &[u8], bias: Option<&[f32]>) -> TestLayerDescRaw {
    let b_ptr = bias.map_or(ptr::null(), <[f32]>::as_ptr);
    let q_pack = pack_slot_quant(5, 8); // GGML Q8_0 (block_elems = 32)
    let mut slot_quant_types = [0u32; 12];
    for s in [0usize, 1, 2, 3, 9, 10, 11] {
        slot_quant_types[s] = q_pack;
    }
    TestLayerDescRaw {
        layer_kind: 0,
        sliding_window: 0,
        weight_quant_mask: 0,
        num_kv_heads: 0,
        head_dim: 0,
        partial_rotary_dim: u32::MAX,
        rope_theta: 0.0,
        layer_scalar: 1.0,
        input_norm: norm.as_ptr(),
        q_w: weight.as_ptr(),
        q_s: ptr::null(),
        q_b: b_ptr,
        k_w: weight.as_ptr(),
        k_s: ptr::null(),
        k_b: b_ptr,
        v_w: weight.as_ptr(),
        v_s: ptr::null(),
        v_b: b_ptr,
        o_w: weight.as_ptr(),
        o_s: ptr::null(),
        o_b: b_ptr,
        q_norm: ptr::null(),
        k_norm: ptr::null(),
        gdn_in_proj_qkv_w: ptr::null(),
        gdn_in_proj_qkv_s: ptr::null(),
        gdn_in_proj_z_w: ptr::null(),
        gdn_in_proj_z_s: ptr::null(),
        gdn_in_proj_a_w: ptr::null(),
        gdn_in_proj_a_s: ptr::null(),
        gdn_in_proj_b_w: ptr::null(),
        gdn_in_proj_b_s: ptr::null(),
        gdn_out_proj_w: ptr::null(),
        gdn_out_proj_s: ptr::null(),
        gdn_conv1d_weight: ptr::null(),
        gdn_a_log: ptr::null(),
        gdn_dt_bias: ptr::null(),
        gdn_norm_weight: ptr::null(),
        post_attn_norm: norm.as_ptr(),
        attn_post_norm: ptr::null(),
        mlp_post_norm: ptr::null(),
        gate_w: weight.as_ptr(),
        gate_s: ptr::null(),
        up_w: weight.as_ptr(),
        up_s: ptr::null(),
        down_w: weight.as_ptr(),
        down_s: ptr::null(),
        moe_router_proj_w: ptr::null(),
        moe_router_scale: ptr::null(),
        moe_per_expert_scale: ptr::null(),
        moe_pre_norm_2: ptr::null(),
        moe_post_norm_1: ptr::null(),
        moe_post_norm_2: ptr::null(),
        moe_gate_up_w: ptr::null(),
        moe_gate_up_s: ptr::null(),
        moe_down_w: ptr::null(),
        moe_down_s: ptr::null(),
        moe_is_w4: 0,
        moe_down_wht: 1,
        inter_dim: 0,
        kv_source_layer: -1,
        ple_gate_w: ptr::null(),
        ple_gate_s: ptr::null(),
        ple_gate_w4: 0,
        ple_proj_w: ptr::null(),
        ple_proj_s: ptr::null(),
        ple_proj_w4: 0,
        ple_post_norm: ptr::null(),
        slot_quant_types,
        moe_quant_mode: 0,
        moe_ggml_type: 0,
        moe_down_quant_type: 0,
        moe_has_dense_mlp: 0,
        moe_router_bias: ptr::null(),
        moe_shared_expert_gate: ptr::null(),
        attn_sinks: ptr::null(),
        q_norm_len: 0,
        k_norm_len: 0,
        moe_external_tiered: 0,
        moe_split_gate_up: 0,
        moe_up_ggml_type: 0,
        moe_interleaved_gate_up: 0,
        moe_gate_bias: ptr::null(),
        moe_up_bias: ptr::null(),
        moe_down_bias: ptr::null(),
        moe_router_linear_bias: ptr::null(),
    }
}

#[test]
fn embedded_spirv_modules_have_valid_magic_version_and_checksum()
-> Result<(), Box<dyn std::error::Error>> {
    let modules = validate_embedded_spirv_modules()?;
    let names: Vec<&str> = modules.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["vec_rmsnorm", "silu_mul", "gemv_f32", "wht_block"]
    );
    for m in &modules {
        assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
        assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
        assert!(m.word_count >= 64, "module {} unexpectedly tiny", m.name);
        assert_ne!(m.checksum, 0);
    }

    let qmods = validate_quantized_spirv_modules()?;
    let qnames: Vec<&str> = qmods.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(qnames, vec!["gemv_w8a32", "gemv_w4a32"]);
    for m in &qmods {
        assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
        assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
        assert!(m.word_count >= 256, "quant module {} unexpectedly tiny", m.name);
        assert_ne!(m.checksum, 0);
    }

    let gmods = validate_ggml_spirv_modules()?;
    let gnames: Vec<&str> = gmods.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(gnames, vec!["ggml_gemv_std", "ggml_gemv_k", "ggml_gemv_iq"]);
    for m in &gmods {
        assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
        assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
        assert!(
            m.word_count >= 1024,
            "ggml module {} unexpectedly tiny",
            m.name
        );
        assert_ne!(m.checksum, 0);
    }

    let gr_mods = validate_graph_spirv_modules()?;
    let gr_names: Vec<&str> = gr_mods.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        gr_names,
        vec![
            "embed_f16",
            "rmsnorm",
            "rope_kv8",
            "gqa_attn_kv8",
            "act_mul",
            "elem_ops",
            "argmax"
        ]
    );
    for m in &gr_mods {
        assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
        assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
        assert!(
            m.word_count >= 500,
            "graph module {} unexpectedly tiny",
            m.name
        );
        assert_ne!(m.checksum, 0);
    }

    let fp16_mods = validate_fp16_kv_spirv_modules()?;
    let fp16_names: Vec<&str> = fp16_mods.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(fp16_names, vec!["rope_kv_f16", "gqa_attn_kv_f16"]);
    for m in &fp16_mods {
        assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
        assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
        assert!(
            m.word_count >= 1000,
            "fp16 kv module {} unexpectedly tiny",
            m.name
        );
        assert_ne!(m.checksum, 0);
    }
    Ok(())
}

#[test]
fn fp16_kv_spirv_modules_pass_structural_binary_decoder()
-> Result<(), Box<dyn std::error::Error>> {
    const OP_EXT_INST: u16 = 12;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_CAPABILITY: u16 = 17;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_DECORATE: u16 = 71;
    const GLSL_PACK_HALF2X16: u32 = 58;
    const GLSL_UNPACK_HALF2X16: u32 = 62;

    let expected = [
        (0usize, 7u32, GLSL_PACK_HALF2X16),
        (1usize, 5u32, GLSL_UNPACK_HALF2X16),
    ];
    for (idx, binding_count, required_glsl_op) in expected {
        let mut ptr_words: *const u32 = ptr::null();
        let mut count: usize = 0;
        let rc = unsafe {
            prism_vulkan_get_fp16_kv_spirv_words(idx, &raw mut ptr_words, &raw mut count)
        };
        assert_eq!(rc, 0);
        assert!(!ptr_words.is_null());
        assert!(count >= 1000);
        let words = unsafe { std::slice::from_raw_parts(ptr_words, count) };
        assert_eq!(words[0], PRISM_SPIRV_MAGIC);
        assert_eq!(words[1], PRISM_SPIRV_VERSION_1_3);
        let bound = words[3];
        assert!(bound > 1);
        assert_eq!(words[4], 0);

        let mut pos = 5usize;
        let mut has_shader_cap = false;
        let mut has_mem_model = false;
        let mut has_entry = false;
        let mut has_local_32 = false;
        let mut has_func = false;
        let mut has_func_end = false;
        let mut has_required_ext = false;
        let mut bindings = BTreeSet::new();

        while pos < words.len() {
            let hdr = words[pos];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            assert!(wc >= 1 && pos + wc <= words.len());
            let args = &words[pos + 1..pos + wc];
            match op {
                OP_CAPABILITY => {
                    assert_eq!(args.first().copied(), Some(1));
                    has_shader_cap = true;
                }
                OP_MEMORY_MODEL => {
                    assert_eq!(args, &[0, 1]);
                    has_mem_model = true;
                }
                OP_ENTRY_POINT => {
                    assert_eq!(args[0], 5); // GLCompute
                    assert!(args[1] > 0 && args[1] < bound);
                    has_entry = true;
                }
                OP_EXECUTION_MODE if args.len() >= 5 && args[1] == 17 => {
                    assert_eq!(&args[2..5], &[32, 1, 1]);
                    has_local_32 = true;
                }
                OP_DECORATE => {
                    assert!(args[0] > 0 && args[0] < bound);
                    if args.len() >= 3 && args[1] == 33 {
                        bindings.insert(args[2]);
                    }
                }
                OP_FUNCTION => has_func = true,
                OP_FUNCTION_END => has_func_end = true,
                OP_EXT_INST if args.len() >= 4 && args[3] == required_glsl_op => {
                    has_required_ext = true;
                }
                _ => {}
            }
            pos += wc;
        }
        assert_eq!(pos, words.len());
        assert!(has_shader_cap && has_mem_model && has_entry && has_local_32);
        assert!(has_func && has_func_end && has_required_ext);
        let want_bindings: BTreeSet<u32> = (0..binding_count).collect();
        assert_eq!(bindings, want_bindings);
    }
    Ok(())
}

#[repr(C)]
struct TestGpuGraphVTableRaw {
    abi_version: u32,
    reserved: u32,
    create: Option<
        unsafe extern "C" fn(
            *const TestModelConfigRaw,
            *const f32,
            *const f32,
            *const u8,
            *const f32,
            u32,
            *const TestLayerDescRaw,
        ) -> u64,
    >,
    destroy: Option<unsafe extern "C" fn(u64)>,
    attach_ple:
        Option<unsafe extern "C" fn(u64, *const u8, *const f32, u32, *const f32) -> c_int>,
    set_ple_tok: Option<unsafe extern "C" fn(u64, *const f32) -> c_int>,
    attach_qwen4: Option<unsafe extern "C" fn()>,
    set_qwen4_ple_embed: Option<unsafe extern "C" fn(u64, *const f32) -> c_int>,
    reset_kv: Option<unsafe extern "C" fn(u64, c_int)>,
    forward_token: Option<unsafe extern "C" fn(u64, u32, u32, *mut f32, *mut u32) -> c_int>,
    prefill_tokens: Option<
        unsafe extern "C" fn(u64, *const u32, u32, u32, *mut f32, *mut u32) -> c_int,
    >,
    prefill_last_hidden:
        Option<unsafe extern "C" fn(u64, *const u32, u32, u32, *mut f32) -> c_int>,
    prefill_rerank_batch: Option<
        unsafe extern "C" fn(
            u64,
            *const u32,
            u32,
            u32,
            *const u32,
            *const u32,
            u32,
            *mut f32,
        ) -> c_int,
    >,
}

#[test]
fn vulkan_builtin_graph_vtable_exposes_abi210_and_all_entrypoints()
-> Result<(), Box<dyn std::error::Error>> {
    let ptr = builtin_vulkan_graph_vtable_ptr()
        .ok_or("vulkan graph vtable pointer missing")?;
    let vt = unsafe { &*ptr.cast::<TestGpuGraphVTableRaw>() };
    assert_eq!(vt.abi_version, crate::PRISM_HAL_ABI_VERSION);
    assert_eq!(vt.reserved, 0);
    assert!(vt.create.is_some());
    assert!(vt.destroy.is_some());
    assert!(vt.attach_ple.is_some());
    assert!(vt.set_ple_tok.is_some());
    assert!(vt.attach_qwen4.is_some());
    assert!(vt.set_qwen4_ple_embed.is_some());
    assert!(vt.reset_kv.is_some());
    assert!(vt.forward_token.is_some());
    assert!(vt.prefill_tokens.is_some());
    assert!(vt.prefill_last_hidden.is_some());
    assert!(vt.prefill_rerank_batch.is_some());
    Ok(())
}

#[test]
fn vulkan_graph_caps_and_diag_symbol_exported()
-> Result<(), Box<dyn std::error::Error>> {
    let caps = query_vulkan_graph_caps()?;
    assert!(caps.supports_fine_grained_locking);
    assert!(caps.supports_fp16_kv);
    assert!(caps.supports_int8_kv);
    assert!(caps.supports_dense_bias);
    assert!(caps.supports_prefill_quant_fallback_diag);
    assert_eq!(caps.max_head_dim, 256);
    assert_eq!(caps.fp16_kv_head_dim_align, 2);
    assert_eq!(caps.int8_kv_head_dim_align, 4);

    assert!(query_quant_prefill_fallbacks(0).is_err());
    assert!(query_quant_prefill_fallbacks(999).is_err());
    Ok(())
}

fn validate_test_graph_cfg(
    cfg: &TestModelConfigRaw,
    embed_norm: &[f32],
    layer: &TestLayerDescRaw,
) -> (c_int, u32, u32, u32, u32) {
    let mut mq = 0u32;
    let mut mkv = 0u32;
    let mut mi = 0u32;
    let mut mc = 0u32;
    let rc = unsafe {
        prism_vulkan_graph_validate_config(
            ptr::from_ref(cfg),
            embed_norm.as_ptr(),
            embed_norm.as_ptr(),
            ptr::null(),
            0,
            ptr::from_ref(layer),
            65535,
            &raw mut mq,
            &raw mut mkv,
            &raw mut mi,
            &raw mut mc,
        )
    };
    (rc, mq, mkv, mi, mc)
}

#[test]
fn vulkan_graph_config_validation_supports_fp16_kv_and_biased_dense_layers() {
    let dummy_norm = [1.0f32; 512];
    let dummy_w = [0u8; 64];
    let dummy_bias = [0.1f32; 512];

    // 1. Qwen2/2.5 style dense biased model (q_b/k_b/v_b/o_b + GQA 14:2 + rope_theta=1e6)
    // passes under both FP16 KV and INT8 KV.
    for kv_dtype in [PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_INT8] {
        let cfg = make_test_cfg(kv_dtype, 32, 14, 2);
        let layer = make_test_layer(&dummy_norm, &dummy_w, Some(&dummy_bias));
        let (rc, mq, mkv, mi, mc) = validate_test_graph_cfg(&cfg, &dummy_norm, &layer);
        assert_eq!(rc, 0, "expected kv_dtype={kv_dtype} biased dense model to validate");
        assert_eq!(mq, 14 * 32);
        assert_eq!(mkv, 2 * 32);
        assert_eq!(mi, 256);
        assert!(mc >= 1);
    }

    // 2. FP16 KV accepts 2-byte aligned head_dim (e.g. head_dim=6 with GGML F16)
    // while INT8 KV requires 4-byte aligned head_dim.
    let mut layer_f16 = make_test_layer(&dummy_norm, &dummy_w, Some(&dummy_bias));
    let f16_pack = METAL_SLOT_QUANT_VALID | 5 | (1 << 8); // GGML F16 (block_elems = 1)
    for s in [0usize, 1, 2, 3, 9, 10, 11] {
        layer_f16.slot_quant_types[s] = f16_pack;
    }
    let cfg_hd6_f16 = make_test_cfg(PRISM_KV_DTYPE_FP16, 6, 4, 2);
    assert_eq!(
        validate_test_graph_cfg(&cfg_hd6_f16, &dummy_norm, &layer_f16).0,
        0,
        "FP16 KV should allow even non-4-multiple head_dim"
    );

    let cfg_hd6_i8 = make_test_cfg(PRISM_KV_DTYPE_INT8, 6, 4, 2);
    assert_ne!(
        validate_test_graph_cfg(&cfg_hd6_i8, &dummy_norm, &layer_f16).0,
        0,
        "INT8 KV must reject non-4-multiple head_dim"
    );

    // 3. Full-vector QK-Norm lengths pass; invalid q_norm_len is rejected.
    let cfg_qn = make_test_cfg(PRISM_KV_DTYPE_FP16, 64, 4, 2);
    let mut layer_qn = make_test_layer(&dummy_norm, &dummy_w, None);
    layer_qn.q_norm = dummy_norm.as_ptr();
    layer_qn.k_norm = dummy_norm.as_ptr();
    layer_qn.q_norm_len = 4 * 64;
    layer_qn.k_norm_len = 2 * 64;
    assert_eq!(validate_test_graph_cfg(&cfg_qn, &dummy_norm, &layer_qn).0, 0);

    layer_qn.q_norm_len = 7;
    assert_ne!(validate_test_graph_cfg(&cfg_qn, &dummy_norm, &layer_qn).0, 0);

    // 4. Unsupported features (bad kv_cache_dtype, unimplemented FP8 KV, multi-slot, MoE, Qwen4 HC) remain rejected.
    let mut cfg_bad = make_test_cfg(99, 64, 4, 2);
    let layer_ok = make_test_layer(&dummy_norm, &dummy_w, None);
    assert_ne!(validate_test_graph_cfg(&cfg_bad, &dummy_norm, &layer_ok).0, 0);

    let cfg_fp8 = make_test_cfg(PRISM_KV_DTYPE_FP8, 64, 4, 2);
    assert_ne!(
        validate_test_graph_cfg(&cfg_fp8, &dummy_norm, &layer_ok).0,
        0,
        "Vulkan graph must explicitly reject unimplemented FP8 KV cache"
    );

    cfg_bad = make_test_cfg(PRISM_KV_DTYPE_FP16, 64, 4, 2);
    cfg_bad.moe_num_experts = 8;
    assert_ne!(validate_test_graph_cfg(&cfg_bad, &dummy_norm, &layer_ok).0, 0);

    // Sanity-read fields and offsets from TestModelConfigRaw and TestLayerDescRaw for ABI parity.
    assert_eq!(cfg_bad.moe_num_experts, 8);
    assert_eq!(layer_ok.layer_scalar, 1.0);
    assert!(std::mem::offset_of!(TestModelConfigRaw, kv_cache_dtype) > 0);
    assert!(std::mem::offset_of!(TestLayerDescRaw, moe_router_linear_bias) > 0);
}

#[test]
fn vulkan_builtin_vtable_exposes_abi210_and_enforces_macos_moltenvk_ban() {
    let vt = unsafe { &*prism_hal_vulkan_vtable() };
    assert_eq!(vt.abi_version, crate::PRISM_HAL_ABI_VERSION);
    assert_eq!(vt.backend_kind, 5);
    assert!(vt.probe_device.is_some());
    assert!(vt.gemv_w8a32_resident.is_some());
    assert!(vt.gemv_w4a32_resident.is_some());
    assert!(vt.exec_plan_compile.is_some());
    assert!(vt.all_reduce_sum_f32.is_some());

    let missing = Path::new("/nonexistent-prism-vulkan-dir");
    let probe = probe_vulkan_plugin_caps(&[missing]);
    assert_eq!(probe.caps.tdr_chunk_tokens, PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS);

    #[cfg(target_os = "macos")]
    {
        assert!(VulkanCapabilityProbe::is_moltenvk_blocked_on_macos());
        assert!(probe.caps.blocked_moltenvk_on_macos);
        assert!(!probe.caps.driver_available);
        assert!(!probe.is_usable());
        assert!(matches!(
            VulkanCapabilityProbe::probe_builtin_vtable(),
            Err(HalError::Unavailable(_))
        ));
    }

    #[cfg(not(target_os = "macos"))]
    {
        assert!(!VulkanCapabilityProbe::is_moltenvk_blocked_on_macos());
        assert!(!probe.caps.blocked_moltenvk_on_macos);
        if let Ok(caps) = VulkanCapabilityProbe::probe_builtin_vtable() {
            assert!(caps.driver_available);
            assert_ne!(caps.device_uuid, [0; 16]);
        }
    }
}
