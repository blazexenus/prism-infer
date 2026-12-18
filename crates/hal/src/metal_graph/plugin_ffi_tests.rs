use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::HalError;
use crate::ffi::{LoadedHalVTable, PrismSampleParamsRaw};

use super::{MetalCausalGraph, MetalSampleParams, PRISM_KV_DTYPE_INT8, PrismGpuGraphVTableRaw};

static MOCK_CALLS: AtomicU32 = AtomicU32::new(0);
static MOCK_LAST_LAYER: AtomicU32 = AtomicU32::new(u32::MAX);
static MOCK_LAST_MROPE: [AtomicU32; 5] = [
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
];
static MOCK_SINGLE_PLE_CALLS: AtomicU32 = AtomicU32::new(0);
static MOCK_1D_EMBED_CALLS: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn mock_forward_embed(
    _handle: u64,
    _embed: *const f32,
    _pos: u32,
    _out_logits: *mut f32,
    out_argmax: *mut u32,
) -> c_int {
    MOCK_1D_EMBED_CALLS.fetch_add(1, Ordering::SeqCst);
    unsafe { *out_argmax = 11 };
    0
}

unsafe extern "C" fn mock_forward_embed_mrope(
    _handle: u64,
    _embed: *const f32,
    _pos: u32,
    t: u32,
    h: u32,
    w: u32,
    s0: u32,
    s1: u32,
    _out_logits: *mut f32,
    out_argmax: *mut u32,
) -> c_int {
    MOCK_CALLS.fetch_add(1, Ordering::SeqCst);
    MOCK_LAST_MROPE[0].store(t, Ordering::SeqCst);
    MOCK_LAST_MROPE[1].store(h, Ordering::SeqCst);
    MOCK_LAST_MROPE[2].store(w, Ordering::SeqCst);
    MOCK_LAST_MROPE[3].store(s0, Ordering::SeqCst);
    MOCK_LAST_MROPE[4].store(s1, Ordering::SeqCst);
    unsafe { *out_argmax = 29 };
    0
}

unsafe extern "C" fn mock_forward_token_sampled(
    _handle: u64,
    token_id: u32,
    pos: u32,
    params: *const PrismSampleParamsRaw,
    out_token: *mut u32,
    out_nan_flag: *mut u8,
) -> c_int {
    let p = unsafe { &*params };
    assert!((p.temperature - 0.5).abs() < 1e-6);
    assert_eq!(p.top_k, 16);
    unsafe {
        *out_token = token_id + pos + 3;
        *out_nan_flag = 0;
    }
    0
}

unsafe extern "C" fn mock_prefill_tokens_ple(
    _handle: u64,
    _token_ids: *const u32,
    _ple: *const f32,
    num_tokens: u32,
    start_pos: u32,
    _out_logits: *mut f32,
    out_argmax: *mut u32,
) -> c_int {
    unsafe { *out_argmax = num_tokens + start_pos + 7 };
    0
}

unsafe extern "C" fn mock_set_qwen4_ple_embed_for_layer(
    _handle: u64,
    layer_idx: u32,
    _ple_embed: *const f32,
) -> c_int {
    MOCK_LAST_LAYER.store(layer_idx, Ordering::SeqCst);
    0
}

unsafe extern "C" fn mock_set_qwen4_ple_embed_single(_handle: u64, _ple_embed: *const f32) -> i32 {
    MOCK_SINGLE_PLE_CALLS.fetch_add(1, Ordering::SeqCst);
    0
}

fn build_plugin_stub(
    lib: LoadedHalVTable,
    vt: &PrismGpuGraphVTableRaw,
    ple_dim: usize,
    qwen4_ple_embed_dim: usize,
) -> MetalCausalGraph {
    MetalCausalGraph {
        handle: 1,
        vocab_size: 64,
        hidden_size: 8,
        max_seq_len: 16,
        num_layers: 4,
        group_size: 4,
        ple_dim,
        qwen4_hc_count: 2,
        qwen4_hc_lowrank: 4,
        has_gdn: false,
        has_sliding_window: false,
        kv_cache_dtype: PRISM_KV_DTYPE_INT8,
        kv_slot_count: 1,
        qwen4_attached: AtomicBool::new(true),
        qwen4_ple_embed_dim: AtomicUsize::new(qwen4_ple_embed_dim),
        plugin: Some((Some(Arc::new(lib)), ptr::from_ref(vt))),
        external_moe_ctx: Mutex::new(None),
    }
}

fn empty_raw_vtable() -> PrismGpuGraphVTableRaw {
    PrismGpuGraphVTableRaw {
        abi_version: crate::ffi::PRISM_HAL_ABI_VERSION,
        reserved: 0,
        create: None,
        destroy: None,
        attach_ple: None,
        set_ple_tok: None,
        attach_qwen4: None,
        set_qwen4_ple_embed: Some(mock_set_qwen4_ple_embed_single),
        reset_kv: None,
        forward_token: None,
        prefill_tokens: None,
        prefill_last_hidden: None,
        prefill_rerank_batch: None,
    }
}

#[test]
fn plugin_mrope_ple_sampling_fail_closed_when_symbols_missing_and_dispatch_when_bound()
-> Result<(), Box<dyn std::error::Error>> {
    let vt = empty_raw_vtable();

    // 1) Missing optional symbols must fail closed (never silently drop 3D M-RoPE or multi-layer PLE)
    let mut missing_lib = LoadedHalVTable::cpu();
    missing_lib.graph_forward_embed_fn = Some(mock_forward_embed);
    let g_missing = build_plugin_stub(missing_lib, &vt, 4, 8);

    assert!(!g_missing.supports_device_sampling());
    assert!(!g_missing.supports_prefill_tokens_ple());

    let embed = [0.25f32; 8];
    let embed_before = MOCK_1D_EMBED_CALLS.load(Ordering::SeqCst);
    assert!(matches!(
        g_missing.forward_embed_mrope(&embed, 2, [1, 3, 7], [2, 2], None),
        Err(HalError::Unavailable(_))
    ));
    assert_eq!(
        MOCK_1D_EMBED_CALLS.load(Ordering::SeqCst),
        embed_before,
        "forward_embed_mrope must not silently degrade 3D coordinates to 1D forward_embed"
    );

    let ple_vec = [0.5f32; 8];
    let single_before = MOCK_SINGLE_PLE_CALLS.load(Ordering::SeqCst);
    assert!(matches!(
        g_missing.set_qwen4_ple_layer_embed(2, &ple_vec),
        Err(HalError::Unavailable(_))
    ));
    assert_eq!(
        MOCK_SINGLE_PLE_CALLS.load(Ordering::SeqCst),
        single_before,
        "layer_idx > 0 must not silently overwrite layer 0 when per-layer symbol is missing"
    );
    g_missing.set_qwen4_ple_layer_embed(0, &ple_vec)?;
    assert_eq!(MOCK_SINGLE_PLE_CALLS.load(Ordering::SeqCst), single_before + 1);

    let sample_params = MetalSampleParams {
        temperature: 0.5,
        top_k: 16,
        ..Default::default()
    };
    assert!(matches!(
        g_missing.forward_token_sampled(5, 1, &sample_params),
        Err(HalError::Unavailable(_))
    ));
    let ple_batch = [0.1f32; 2 * 4 * 4];
    assert!(matches!(
        g_missing.prefill_tokens_ple(&[1, 2], &ple_batch, 0, None),
        Err(HalError::Unavailable(_))
    ));

    // 2) Bound symbols dispatch directly with exact arguments
    let mut bound_lib = LoadedHalVTable::cpu();
    bound_lib.graph_forward_embed_mrope_fn = Some(mock_forward_embed_mrope);
    bound_lib.graph_forward_token_sampled_fn = Some(mock_forward_token_sampled);
    bound_lib.graph_prefill_tokens_ple_fn = Some(mock_prefill_tokens_ple);
    bound_lib.graph_set_qwen4_ple_embed_for_layer_fn = Some(mock_set_qwen4_ple_embed_for_layer);
    let g_bound = build_plugin_stub(bound_lib, &vt, 4, 8);

    assert!(g_bound.supports_device_sampling());
    assert!(g_bound.supports_prefill_tokens_ple());

    let mrope_before = MOCK_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        g_bound.forward_embed_mrope(&embed, 2, [1, 3, 7], [2, 2], None)?,
        29
    );
    assert_eq!(MOCK_CALLS.load(Ordering::SeqCst), mrope_before + 1);
    assert_eq!(MOCK_LAST_MROPE[0].load(Ordering::SeqCst), 1);
    assert_eq!(MOCK_LAST_MROPE[1].load(Ordering::SeqCst), 3);
    assert_eq!(MOCK_LAST_MROPE[2].load(Ordering::SeqCst), 7);
    assert_eq!(MOCK_LAST_MROPE[3].load(Ordering::SeqCst), 2);
    assert_eq!(MOCK_LAST_MROPE[4].load(Ordering::SeqCst), 2);

    g_bound.set_qwen4_ple_layer_embed(3, &ple_vec)?;
    assert_eq!(MOCK_LAST_LAYER.load(Ordering::SeqCst), 3);

    let sampled = g_bound.forward_token_sampled(5, 4, &sample_params)?;
    assert_eq!(sampled.token_id, 12);
    assert!(!sampled.nan_detected);

    assert_eq!(g_bound.prefill_tokens_ple(&[1, 2], &ple_batch, 3, None)?, 12);
    Ok(())
}
