use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::HalError;
use crate::ffi::{
    LoadedHalVTable, PrismPhase2ConfigRaw, PrismPhase2StatusRaw, PrismSampleParamsRaw,
    PrismVarlenBatchDescRaw,
};

use super::{
    MetalCausalGraph, MetalSampleParams, PRISM_KV_BLOCK_SIZE, PRISM_KV_DTYPE_INT8,
    PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF, Phase2Config, PrismGpuGraphVTableRaw, VarlenBatchInput,
    VarlenSeqDesc,
};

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
        has_gpu_ple_table: AtomicBool::new(false),
        has_gpu_embed_ggml: AtomicBool::new(false),
        qwen4_ple_embed_dim: AtomicUsize::new(qwen4_ple_embed_dim),
        qwen4_ple_total_embed_dim: AtomicUsize::new(qwen4_ple_embed_dim),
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

    // 3) Plugin Qwen4 PLE batched prefill (ple_dim == 0, qwen4_ple_total_embed_dim > 0)
    let mut q4_lib = LoadedHalVTable::cpu();
    q4_lib.graph_prefill_tokens_ple_fn = Some(mock_prefill_tokens_ple);
    let g_q4 = build_plugin_stub(q4_lib, &vt, 0, 8);
    assert!(g_q4.supports_prefill_tokens_ple());
    let q4_ple_batch = [0.25f32; 3 * 8];
    assert_eq!(g_q4.prefill_tokens_ple(&[1, 2, 3], &q4_ple_batch, 0, None)?, 10);
    assert!(matches!(
        g_q4.prefill_tokens_ple(&[1, 2, 3], &[0.25f32; 2 * 8], 0, None),
        Err(HalError::InvalidArgument(_))
    ));

    // 4) Plugin GDN state snapshot & restore roundtrip (CUDA multi-turn prefix reuse)
    static MOCK_GDN_STATE: [AtomicU32; 4] = [
        AtomicU32::new(0x1122_3344),
        AtomicU32::new(0x5566_7788),
        AtomicU32::new(0x99AA_BBCC),
        AtomicU32::new(0xDDEE_FF00),
    ];
    unsafe extern "C" fn mock_gdn_state_bytes(_handle: u64, out_bytes: *mut u64) -> i32 {
        if out_bytes.is_null() {
            return -1;
        }
        unsafe { *out_bytes = 16 };
        0
    }
    unsafe extern "C" fn mock_gdn_snapshot(_handle: u64, out_buf: *mut u8, out_len: usize) -> i32 {
        if out_buf.is_null() || out_len < 16 {
            return -1;
        }
        for (i, slot) in MOCK_GDN_STATE.iter().enumerate() {
            let b = slot.load(Ordering::SeqCst).to_le_bytes();
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out_buf.add(i * 4), 4) };
        }
        0
    }
    unsafe extern "C" fn mock_gdn_restore(_handle: u64, in_buf: *const u8, in_len: usize) -> i32 {
        if in_buf.is_null() || in_len < 16 {
            return -1;
        }
        for (i, slot) in MOCK_GDN_STATE.iter().enumerate() {
            let mut b = [0u8; 4];
            unsafe { std::ptr::copy_nonoverlapping(in_buf.add(i * 4), b.as_mut_ptr(), 4) };
            slot.store(u32::from_le_bytes(b), Ordering::SeqCst);
        }
        0
    }

    assert!(matches!(
        g_missing.gdn_state_bytes(),
        Err(HalError::Unavailable(_))
    ));
    let mut gdn_lib = LoadedHalVTable::cpu();
    gdn_lib.graph_gdn_state_bytes_fn = Some(mock_gdn_state_bytes);
    gdn_lib.graph_gdn_snapshot_fn = Some(mock_gdn_snapshot);
    gdn_lib.graph_gdn_restore_fn = Some(mock_gdn_restore);
    let g_gdn = build_plugin_stub(gdn_lib, &vt, 0, 0);
    assert_eq!(g_gdn.gdn_state_bytes()?, 16);
    let mut snap = vec![0u8; 16];
    assert!(matches!(
        g_gdn.gdn_snapshot(&mut snap[..15]),
        Err(HalError::InvalidArgument(_))
    ));
    g_gdn.gdn_snapshot(&mut snap)?;
    MOCK_GDN_STATE[0].store(0, Ordering::SeqCst);
    MOCK_GDN_STATE[3].store(0, Ordering::SeqCst);
    assert!(matches!(
        g_gdn.gdn_restore(&snap[..15]),
        Err(HalError::InvalidArgument(_))
    ));
    g_gdn.gdn_restore(&snap)?;
    assert_eq!(MOCK_GDN_STATE[0].load(Ordering::SeqCst), 0x1122_3344);
    assert_eq!(MOCK_GDN_STATE[3].load(Ordering::SeqCst), 0xDDEE_FF00);

    // 5) Plugin batched decode optional symbol dispatch & -2 -> Unavailable mapping
    unsafe extern "C" fn mock_forward_batch_tokens(
        _handle: u64,
        token_ids: *const u32,
        positions: *const u32,
        kv_slots: *const u32,
        num_tokens: u32,
        _ple_tok_batch_opt: *const f32,
        sample_params_opt: *const PrismSampleParamsRaw,
        _out_logits_opt: *mut f32,
        out_tokens: *mut u32,
    ) -> i32 {
        if !sample_params_opt.is_null() {
            let sp = unsafe { &*sample_params_opt };
            if sp.top_k == 999 {
                return -2;
            }
        }
        for i in 0..(num_tokens as usize) {
            unsafe {
                let tok = *token_ids.add(i);
                let pos = *positions.add(i);
                let slot = *kv_slots.add(i);
                *out_tokens.add(i) = tok + pos + slot * 10;
            }
        }
        0
    }
    assert!(!g_missing.supports_batched_decode());
    let mut out_batch = [0u32; 2];
    let inp1 = super::BatchDecodeInput {
        token_ids: &[1],
        positions: &[0],
        kv_slots: &[0],
        ple_tok_batch: None,
        sample_params: None,
    };
    assert!(matches!(
        g_missing.forward_batch_tokens(&inp1, None, &mut out_batch),
        Err(HalError::Unavailable(_))
    ));
    let mut bat_lib = LoadedHalVTable::cpu();
    bat_lib.graph_forward_batch_tokens_fn = Some(mock_forward_batch_tokens);
    let mut g_bat = build_plugin_stub(bat_lib, &vt, 0, 0);
    g_bat.kv_slot_count = 4;
    assert!(g_bat.supports_batched_decode());
    let inp2 = super::BatchDecodeInput {
        token_ids: &[2, 5],
        positions: &[1, 3],
        kv_slots: &[0, 2],
        ple_tok_batch: None,
        sample_params: None,
    };
    g_bat.forward_batch_tokens(&inp2, None, &mut out_batch)?;
    assert_eq!(out_batch, [3, 28]);
    let sp_unsup = [MetalSampleParams {
        top_k: 999,
        ..Default::default()
    }];
    let inp_unsup = super::BatchDecodeInput {
        token_ids: &[2],
        positions: &[1],
        kv_slots: &[0],
        ple_tok_batch: None,
        sample_params: Some(&sp_unsup),
    };
    assert!(matches!(
        g_bat.forward_batch_tokens(&inp_unsup, None, &mut out_batch),
        Err(HalError::Unavailable(_))
    ));

    // 6) Plugin attach_ple_table optional symbol dispatch (missing -> Ok(false), -2 -> Ok(false), 0 -> Ok(true), -1 -> Err)
    static MOCK_PLE_TABLE_CALLS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn mock_attach_ple_table(
        _handle: u64,
        _table_bytes: *const u8,
        table_byte_len: usize,
        num_rows: u32,
        ggml_type: u32,
        embed_scale: f32,
    ) -> i32 {
        MOCK_PLE_TABLE_CALLS.fetch_add(1, Ordering::SeqCst);
        if ggml_type == 99 {
            return -2;
        }
        if ggml_type == 88 {
            return -1;
        }
        assert_eq!(table_byte_len, 32);
        assert_eq!(num_rows, 4);
        assert!((embed_scale - 2.0).abs() < 1e-6);
        0
    }
    let dummy_tbl = [0u8; 32];
    assert!(!g_missing.has_gpu_ple_table());
    assert!(!g_missing.attach_ple_table(&dummy_tbl, 4, 1, 2.0)?);
    assert!(!g_missing.has_gpu_ple_table());

    let mut ple_tbl_lib = LoadedHalVTable::cpu();
    ple_tbl_lib.graph_attach_ple_table_fn = Some(mock_attach_ple_table);
    let g_ple_tbl = build_plugin_stub(ple_tbl_lib, &vt, 4, 0);
    // Validation checks
    assert!(matches!(
        g_ple_tbl.attach_ple_table(&[], 4, 1, 2.0),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g_ple_tbl.attach_ple_table(&dummy_tbl, 0, 1, 2.0),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g_ple_tbl.attach_ple_table(&dummy_tbl, 4, 1, f32::NAN),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g_bat.attach_ple_table(&dummy_tbl, 4, 1, 2.0),
        Err(HalError::InvalidArgument(_))
    ));
    // Unsupported (-2) keeps fallback cleanly
    let ple_before = MOCK_PLE_TABLE_CALLS.load(Ordering::SeqCst);
    assert!(!g_ple_tbl.attach_ple_table(&dummy_tbl, 4, 99, 2.0)?);
    assert!(!g_ple_tbl.has_gpu_ple_table());
    // Fatal error (-1) surfaces KernelFailed
    assert!(matches!(
        g_ple_tbl.attach_ple_table(&dummy_tbl, 4, 88, 2.0),
        Err(HalError::KernelFailed(_))
    ));
    assert!(!g_ple_tbl.has_gpu_ple_table());
    // Success (0) sets has_gpu_ple_table
    assert!(g_ple_tbl.attach_ple_table(&dummy_tbl, 4, 1, 2.0)?);
    assert!(g_ple_tbl.has_gpu_ple_table());
    assert_eq!(MOCK_PLE_TABLE_CALLS.load(Ordering::SeqCst), ple_before + 3);

    // 6b) Plugin attach_embed_ggml optional symbol dispatch (missing -> Ok(false), -2 -> Ok(false), 0 -> Ok(true), -1 -> Err)
    static MOCK_EMBED_GGML_CALLS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn mock_attach_embed_ggml(
        _handle: u64,
        raw_table: *const u8,
        raw_bytes: usize,
        ggml_type: u32,
        reuse_lm_head: u32,
    ) -> i32 {
        MOCK_EMBED_GGML_CALLS.fetch_add(1, Ordering::SeqCst);
        if ggml_type == 99 {
            return -2;
        }
        if ggml_type == 88 {
            return -1;
        }
        if reuse_lm_head != 0 {
            assert!(raw_table.is_null());
            assert_eq!(raw_bytes, 0);
        } else {
            assert!(!raw_table.is_null());
            assert_eq!(raw_bytes, 32);
        }
        0
    }
    assert!(!g_missing.has_gpu_embed_ggml());
    assert!(!g_missing.attach_embed_ggml(None, 12, true)?);
    assert!(!g_missing.has_gpu_embed_ggml());

    let mut emb_ggml_lib = LoadedHalVTable::cpu();
    emb_ggml_lib.graph_attach_embed_ggml_fn = Some(mock_attach_embed_ggml);
    let g_emb_ggml = build_plugin_stub(emb_ggml_lib, &vt, 0, 0);
    // Validation: reuse_lm_head=false requires non-empty raw_table
    assert!(matches!(
        g_emb_ggml.attach_embed_ggml(None, 12, false),
        Err(HalError::InvalidArgument(_))
    ));
    assert!(matches!(
        g_emb_ggml.attach_embed_ggml(Some(&[]), 12, false),
        Err(HalError::InvalidArgument(_))
    ));
    let emb_before = MOCK_EMBED_GGML_CALLS.load(Ordering::SeqCst);
    assert!(!g_emb_ggml.attach_embed_ggml(None, 99, true)?);
    assert!(!g_emb_ggml.has_gpu_embed_ggml());
    assert!(matches!(
        g_emb_ggml.attach_embed_ggml(Some(&dummy_tbl), 88, false),
        Err(HalError::KernelFailed(_))
    ));
    assert!(!g_emb_ggml.has_gpu_embed_ggml());
    assert!(g_emb_ggml.attach_embed_ggml(None, 12, true)?);
    assert!(g_emb_ggml.has_gpu_embed_ggml());
    assert!(g_emb_ggml.attach_embed_ggml(Some(&dummy_tbl), 8, false)?);
    assert_eq!(MOCK_EMBED_GGML_CALLS.load(Ordering::SeqCst), emb_before + 4);

    // 7) Plugin async device sampling (submit / await / cancel)
    static MOCK_ASYNC_SUBMIT_TOK: AtomicU32 = AtomicU32::new(0);
    static MOCK_ASYNC_CANCEL_CALLS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn mock_submit_token_sampled(
        _handle: u64,
        token_id: u32,
        pos: u32,
        params: *const PrismSampleParamsRaw,
    ) -> i32 {
        let p = unsafe { &*params };
        assert!((p.temperature - 0.5).abs() < 1e-6);
        MOCK_ASYNC_SUBMIT_TOK.store(token_id + pos * 10, Ordering::SeqCst);
        0
    }
    unsafe extern "C" fn mock_await_token_sampled(
        _handle: u64,
        out_token: *mut u32,
        out_nan_flag: *mut u8,
    ) -> i32 {
        let v = MOCK_ASYNC_SUBMIT_TOK.load(Ordering::SeqCst);
        unsafe {
            *out_token = v + 1;
            *out_nan_flag = 0;
        }
        0
    }
    unsafe extern "C" fn mock_cancel_pending_async(_handle: u64) -> i32 {
        MOCK_ASYNC_CANCEL_CALLS.fetch_add(1, Ordering::SeqCst);
        0
    }

    assert!(!g_missing.supports_async_device_sampling());
    assert!(matches!(
        g_missing.submit_token_sampled(3, 1, &sample_params),
        Err(HalError::Unavailable(_))
    ));
    assert!(matches!(
        g_missing.await_token_sampled(),
        Err(HalError::Unavailable(_))
    ));
    assert!(matches!(
        g_missing.cancel_pending_async(),
        Err(HalError::Unavailable(_))
    ));

    // Partial binding (only 2 of 3 symbols) must report supports_async_device_sampling() == false
    let mut partial_async_lib = LoadedHalVTable::cpu();
    partial_async_lib.graph_submit_token_sampled_fn = Some(mock_submit_token_sampled);
    partial_async_lib.graph_await_token_sampled_fn = Some(mock_await_token_sampled);
    let g_partial_async = build_plugin_stub(partial_async_lib, &vt, 0, 0);
    assert!(!g_partial_async.supports_async_device_sampling());

    // Full binding (all 3 symbols)
    let mut async_lib = LoadedHalVTable::cpu();
    async_lib.graph_submit_token_sampled_fn = Some(mock_submit_token_sampled);
    async_lib.graph_await_token_sampled_fn = Some(mock_await_token_sampled);
    async_lib.graph_cancel_pending_async_fn = Some(mock_cancel_pending_async);
    let g_async = build_plugin_stub(async_lib, &vt, 0, 0);
    assert!(g_async.supports_async_device_sampling());
    g_async.submit_token_sampled(7, 2, &sample_params)?;
    let awaited = g_async.await_token_sampled()?;
    assert_eq!(awaited.token_id, 28);
    assert!(!awaited.nan_detected);
    let cancel_before = MOCK_ASYNC_CANCEL_CALLS.load(Ordering::SeqCst);
    g_async.cancel_pending_async()?;
    assert_eq!(
        MOCK_ASYNC_CANCEL_CALLS.load(Ordering::SeqCst),
        cancel_before + 1
    );

    // 8) Plugin Phase 2 optional-symbol dispatch (missing, rc==-2, rc==0, rc==-1 for all 3 symbols)
    unsafe extern "C" fn mock_configure_phase2(
        _handle: u64,
        cfg: *const PrismPhase2ConfigRaw,
        out_status_opt: *mut PrismPhase2StatusRaw,
    ) -> i32 {
        let c = unsafe { &*cfg };
        if c.paged_kv_num_blocks == 2 {
            return -2;
        }
        if c.paged_kv_num_blocks == 3 {
            return -1;
        }
        if !out_status_opt.is_null() {
            unsafe {
                (*out_status_opt).active_flags = c.flags;
                (*out_status_opt).paged_kv_enabled = 1;
                (*out_status_opt).paged_kv_block_size = PRISM_KV_BLOCK_SIZE;
                (*out_status_opt).paged_kv_num_blocks = c.paged_kv_num_blocks;
                (*out_status_opt).weight_repack_active = 1;
                (*out_status_opt).repacked_layer_count = 4;
                (*out_status_opt).varlen_batch_supported = 1;
                (*out_status_opt).repacked_bytes = 4096;
            }
        }
        0
    }
    unsafe extern "C" fn mock_enable_paged_kv(
        _handle: u64,
        _block_size: u32,
        num_physical_blocks: u32,
    ) -> i32 {
        match num_physical_blocks {
            2 => -2,
            3 => -1,
            _ => 0,
        }
    }
    unsafe extern "C" fn mock_forward_varlen_batch(
        _handle: u64,
        desc: *const PrismVarlenBatchDescRaw,
        out_logits_opt: *mut f32,
        out_tokens: *mut u32,
    ) -> i32 {
        let d = unsafe { &*desc };
        let first_tok = unsafe { *d.token_ids };
        if first_tok == 2 {
            return -2;
        }
        if first_tok == 3 {
            return -1;
        }
        for i in 0..(d.num_outputs as usize) {
            unsafe { *out_tokens.add(i) = first_tok + (i as u32) + 10 };
        }
        if !out_logits_opt.is_null() && d.num_outputs > 0 {
            unsafe { *out_logits_opt = 3.5 };
        }
        0
    }

    let p2_cfg_ok = Phase2Config {
        flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
        paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
        paged_kv_num_blocks: 8,
        ..Default::default()
    };
    let p2_seq = [VarlenSeqDesc {
        seq_id: 0,
        token_offset: 0,
        token_count: 2,
        start_pos: 0,
        block_table_offset: 0,
        num_blocks: 1,
    }];
    let p2_blocks = [0u32];
    let p2_pos = [0u32, 1];
    let p2_mask = [false, true];
    let mut p2_out_tok = [0u32; 1];
    let mut p2_out_logits = [0.0f32; 64];
    let mk_varlen = |toks: &'static [u32]| VarlenBatchInput {
        seqs: &p2_seq,
        block_tables: &p2_blocks,
        token_ids: toks,
        positions: &p2_pos,
        output_mask: &p2_mask,
        ple_tok_batch: None,
        sample_params: None,
    };

    // Missing symbol cases
    assert!(matches!(g_missing.configure_phase2(p2_cfg_ok), Err(HalError::Unavailable(_))));
    assert!(!g_missing.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);
    assert!(!g_missing.supports_phase2_varlen());
    assert!(matches!(
        g_missing.forward_varlen_batch(&mk_varlen(&[5, 6]), None, &mut p2_out_tok),
        Err(HalError::Unavailable(_))
    ));

    // Bound symbol cases: rc == -2, rc == -1, rc == 0
    let mut p2_lib = LoadedHalVTable::cpu();
    p2_lib.graph_configure_phase2_fn = Some(mock_configure_phase2);
    p2_lib.graph_enable_paged_kv_fn = Some(mock_enable_paged_kv);
    p2_lib.graph_forward_varlen_batch_fn = Some(mock_forward_varlen_batch);
    let g_p2 = build_plugin_stub(p2_lib, &vt, 0, 0);
    assert!(g_p2.supports_phase2_varlen());

    assert!(matches!(
        g_p2.configure_phase2(Phase2Config { paged_kv_num_blocks: 2, ..p2_cfg_ok }),
        Err(HalError::Unavailable(_))
    ));
    assert!(matches!(
        g_p2.configure_phase2(Phase2Config { paged_kv_num_blocks: 3, ..p2_cfg_ok }),
        Err(HalError::KernelFailed(_))
    ));
    let st = g_p2.configure_phase2(p2_cfg_ok)?;
    assert_eq!(st.active_flags, PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF);
    assert!(st.paged_kv_enabled);
    assert_eq!(st.paged_kv_block_size, PRISM_KV_BLOCK_SIZE);
    assert_eq!(st.paged_kv_num_blocks, 8);
    assert!(st.weight_repack_active);
    assert_eq!(st.repacked_layer_count, 4);
    assert!(st.varlen_batch_supported);
    assert_eq!(st.repacked_bytes, 4096);

    assert!(!g_p2.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 2)?);
    assert!(matches!(g_p2.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 3), Err(HalError::KernelFailed(_))));
    assert!(g_p2.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 8)?);

    assert!(matches!(
        g_p2.forward_varlen_batch(&mk_varlen(&[2, 6]), None, &mut p2_out_tok),
        Err(HalError::Unavailable(_))
    ));
    assert!(matches!(
        g_p2.forward_varlen_batch(&mk_varlen(&[3, 6]), None, &mut p2_out_tok),
        Err(HalError::KernelFailed(_))
    ));
    g_p2.forward_varlen_batch(&mk_varlen(&[5, 6]), Some(&mut p2_out_logits), &mut p2_out_tok)?;
    assert_eq!(p2_out_tok, [15]);
    assert!((p2_out_logits[0] - 3.5).abs() < 1e-6);
    Ok(())
}
