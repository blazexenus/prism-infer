use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use libloading::Library;
use prism_protocol::AccelBackend;

pub const PRISM_HAL_ABI_VERSION: u32 = 210;

pub const HAL_MEMORY_DOMAIN_HOST_RAM: u32 = 0;
pub const HAL_MEMORY_DOMAIN_DEDICATED_VRAM: u32 = 1;
pub const HAL_MEMORY_DOMAIN_UNIFIED_UMA: u32 = 2;

pub const HAL_STATE_GQA_PAGED: u32 = 0;
pub const HAL_STATE_SWA_RING: u32 = 1;
pub const HAL_STATE_LINEAR_RECUR: u32 = 2;
pub const HAL_STATE_MLA_LATENT: u32 = 3;

pub const HAL_VERIFY_MASK_NONE: u32 = 0;
pub const HAL_VERIFY_MASK_CAUSAL: u32 = 1;
pub const HAL_VERIFY_MASK_TREE: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HalDeviceHealthRaw {
    pub temp_celsius: f32,
    pub throttled: u32,
    pub healthy: u32,
    pub reserved: u32,
    pub ecc_uncorrected_errors: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct PrismHalDeviceInfoRaw {
    pub abi_version: u32,
    pub backend_kind: u32,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub safe_mem_budget_bytes: u64,
    pub est_bandwidth_gbps: f64,
    pub is_unified_memory: u32,
    pub weight_layout_ver: u32,
    pub supports_hw_fp8: u32,
    pub supports_hw_nvfp4: u32,
    pub supports_w4_kernel: u32,
    pub supports_metal4_tensor_ops: u32,
    pub supports_graph_capture: u32,
    pub arch_tag: [c_char; 32],
    pub device_name: [c_char; 128],
    pub memory_domain_kind: u32,
    pub numa_node_id: u32,
    pub device_uuid: [u8; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrismExecOpDescRaw {
    pub op_kind: u32,
    pub layer_idx: u32,
    pub flags: u32,
    pub reserved: u32,
    pub param0: u64,
    pub param1: u64,
    pub param2: u64,
    pub param3: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismExecPlanDescRaw {
    pub abi_version: u32,
    pub num_layers: u32,
    pub gemm_crossover: u32,
    pub num_ops: u32,
    pub ops: *const PrismExecOpDescRaw,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismExecStepArgsRaw {
    pub hidden_in: *const f32,
    pub hidden_out: *mut f32,
    pub norm_weight: *const f32,
    pub residual_buf: *const f32,
    pub aux_buf: *mut f32,
    pub dim: u32,
    pub token_count: u32,
    pub eps: f32,
    pub flags: u32,
    pub comm_handle: u64,
    pub out_ops_executed: *mut u64,
}

pub type RopeCachedFn = unsafe extern "C" fn(
    usize,
    usize,
    *const f32,
    *const f32,
    *const f32,
    f32,
    c_int,
    *mut f32,
) -> c_int;

pub type SwigluW8FusedFn = unsafe extern "C" fn(
    usize,
    usize,
    usize,
    usize,
    *const f32,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    *mut f32,
) -> c_int;

#[repr(C)]
pub struct PrismHalVTableRaw {
    pub abi_version: u32,
    pub backend_kind: u32,
    pub probe_device: Option<unsafe extern "C" fn(*mut PrismHalDeviceInfoRaw) -> c_int>,
    pub gemm_f32: Option<
        unsafe extern "C" fn(
            usize,
            usize,
            usize,
            *const f32,
            *const f32,
            *mut f32,
            c_int,
        ) -> c_int,
    >,
    pub gemv_w8a32: Option<
        unsafe extern "C" fn(
            usize,
            usize,
            usize,
            *const f32,
            *const i8,
            *const f32,
            *mut f32,
        ) -> c_int,
    >,
    pub rmsnorm_f32:
        Option<unsafe extern "C" fn(usize, *const f32, *const f32, f32, *mut f32) -> c_int>,
    pub layernorm_f32: Option<
        unsafe extern "C" fn(
            usize,
            *const f32,
            *const f32,
            *const f32,
            f32,
            *mut f32,
        ) -> c_int,
    >,
    pub silu_mul_f32:
        Option<unsafe extern "C" fn(usize, *const f32, *const f32, *mut f32) -> c_int>,
    pub gelu_f32: Option<unsafe extern "C" fn(usize, *const f32, *mut f32) -> c_int>,
    pub softmax_f32: Option<unsafe extern "C" fn(usize, *const f32, *mut f32) -> c_int>,
    pub rope_f32: Option<unsafe extern "C" fn(usize, usize, usize, f32, *mut f32) -> c_int>,
    pub wht_block_f32: Option<unsafe extern "C" fn(usize, usize, *mut f32) -> c_int>,
    pub zero_memory: Option<unsafe extern "C" fn(*mut c_void, usize)>,
    pub register_buffer: Option<unsafe extern "C" fn(*const c_void, usize) -> u64>,
    pub unregister_buffer: Option<unsafe extern "C" fn(u64)>,
    pub gemv_f32_resident:
        Option<unsafe extern "C" fn(usize, usize, *const f32, u64, *mut f32) -> c_int>,
    pub gemv_w8a32_resident: Option<
        unsafe extern "C" fn(usize, usize, usize, *const f32, u64, u64, *mut f32) -> c_int,
    >,
    pub swiglu_w8a32_fused: Option<SwigluW8FusedFn>,
    pub gemv_w4a32: Option<
        unsafe extern "C" fn(
            usize,
            usize,
            usize,
            *const f32,
            *const u8,
            *const f32,
            *mut f32,
        ) -> c_int,
    >,
    pub gemv_w4a32_resident: Option<
        unsafe extern "C" fn(usize, usize, usize, *const f32, u64, u64, *mut f32) -> c_int,
    >,
    pub rope_cached_f32: Option<RopeCachedFn>,
    pub profile_gemm_crossover: Option<unsafe extern "C" fn(*mut i32, *mut f64) -> c_int>,
    pub query_device_health: Option<unsafe extern "C" fn(i32, *mut HalDeviceHealthRaw) -> c_int>,
    pub verify_tree_mask_support: Option<unsafe extern "C" fn(u32) -> c_int>,
    pub comm_generate_uid: Option<unsafe extern "C" fn(*mut u8) -> c_int>,
    pub comm_init_rank:
        Option<unsafe extern "C" fn(*mut u64, i32, *const u8, i32, i32) -> c_int>,
    pub comm_destroy: Option<unsafe extern "C" fn(u64)>,
    pub all_reduce_sum_f32: Option<unsafe extern "C" fn(u64, *mut f32, usize) -> c_int>,
    pub all_gather_f32:
        Option<unsafe extern "C" fn(u64, *const f32, *mut f32, usize) -> c_int>,
    pub exec_plan_compile:
        Option<unsafe extern "C" fn(*const PrismExecPlanDescRaw, *mut u64) -> c_int>,
    pub exec_plan_run: Option<unsafe extern "C" fn(u64, *const PrismExecStepArgsRaw) -> c_int>,
    pub exec_plan_destroy: Option<unsafe extern "C" fn(u64)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismGpuGemvBenchSpecRaw {
    pub quant_mode: u32,
    pub ggml_type: u32,
    pub rows: u32,
    pub cols: u32,
    pub group_size: u32,
    pub slot_weight_bytes: u32,
    pub slot_scale_bytes: u32,
    pub num_slots: u32,
    pub warmup_iters: u32,
    pub measure_iters: u32,
    pub sample_weight_slot: *const u8,
    pub sample_scale_slot: *const u8,
    pub x_vec: *const f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PrismGpuGemvBenchResultRaw {
    pub measured_gbps: f64,
    pub avg_us: f64,
    pub bytes_per_iter: u64,
}

pub type BenchGemvKernelFn =
    unsafe extern "C" fn(*const PrismGpuGemvBenchSpecRaw, *mut PrismGpuGemvBenchResultRaw) -> c_int;


#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismEncoderLayerDescRaw {
    pub struct_size: u32,
    pub is_global: u32,
    pub sliding_window: u32,
    pub inter_dim: u32,
    pub rope_theta: f32,
    pub _pad0: u32,
    pub attn_norm_w: *const f32,
    pub attn_norm_b: *const f32,
    pub qkv_w: *const f32,
    pub qkv_b: *const f32,
    pub o_w: *const f32,
    pub o_b: *const f32,
    pub attn_out_ln_w: *const f32,
    pub attn_out_ln_b: *const f32,
    pub mlp_norm_w: *const f32,
    pub mlp_norm_b: *const f32,
    pub ffn1_w: *const f32,
    pub ffn1_b: *const f32,
    pub ffn2_w: *const f32,
    pub ffn2_b: *const f32,
    pub ffn_out_ln_w: *const f32,
    pub ffn_out_ln_b: *const f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismEncoderModelDescRaw {
    pub struct_size: u32,
    pub abi_version: u32,
    pub arch_kind: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_pos: u32,
    pub type_vocab_size: u32,
    pub eps: f32,
    pub word_emb: *const f32,
    pub pos_emb: *const f32,
    pub type_emb: *const f32,
    pub emb_ln_w: *const f32,
    pub emb_ln_b: *const f32,
    pub final_ln_w: *const f32,
    pub final_ln_b: *const f32,
    pub layers: *const PrismEncoderLayerDescRaw,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismEncoderGraphVTableRaw {
    pub struct_size: u32,
    pub abi_version: u32,
    pub create: Option<unsafe extern "C" fn(*const PrismEncoderModelDescRaw) -> u64>,
    pub destroy: Option<unsafe extern "C" fn(u64)>,
    pub forward_batch: Option<
        unsafe extern "C" fn(
            u64,
            *const u32,
            *const u32,
            *const u32,
            u32,
            u32,
            u32,
            *mut f32,
        ) -> i32,
    >,
}

unsafe extern "C" {
    pub fn prism_hal_cpu_vtable() -> *const PrismHalVTableRaw;
    #[cfg(target_os = "macos")]
    pub fn prism_hal_metal_vtable() -> *const PrismHalVTableRaw;
    #[cfg(target_os = "macos")]
    pub fn prism_metal_encoder_graph_vtable() -> *const PrismEncoderGraphVTableRaw;
    #[cfg(target_os = "macos")]
    pub fn prism_hal_metal_register_nocopy(page_aligned_ptr: *const c_void, aligned_bytes: usize) -> u64;
    #[cfg(target_os = "macos")]
    pub fn prism_metal_measure_decode_floor_gbps(out_gbps: *mut f64) -> c_int;
    #[cfg(target_os = "macos")]
    pub fn prism_metal_bench_gemv_kernel(
        spec: *const PrismGpuGemvBenchSpecRaw,
        out_result: *mut PrismGpuGemvBenchResultRaw,
    ) -> c_int;
    #[cfg(target_os = "macos")]
    pub fn prism_metal_graph_set_external_moe_provider_v2(
        model_handle: u64,
        desc: *const PrismExternalMoeProviderV2Desc,
    ) -> c_int;
    pub fn prism_hal_query_device_health(
        vtable: *const PrismHalVTableRaw,
        dev_id: i32,
        out_health: *mut HalDeviceHealthRaw,
    ) -> c_int;
    pub fn prism_hal_verify_tree_mask_support(
        vtable: *const PrismHalVTableRaw,
        mode: u32,
    ) -> c_int;
}

pub type GraphShadowFn = unsafe extern "C" fn(u64) -> c_int;
pub type GraphCacheStatsFn = unsafe extern "C" fn(u64, *mut u64, *mut u64) -> c_int;
pub type GraphVerifyTokensFn = unsafe extern "C" fn(u64, *const u32, u32, u32, *mut u32) -> c_int;
pub type GraphSelectKvSlotFn = unsafe extern "C" fn(u64, u32) -> i32;
pub type GraphResetKvSlotFn = unsafe extern "C" fn(u64, u32, u32) -> i32;
pub type GraphVerifyTreeTokensFn = unsafe extern "C" fn(
    u64,
    *const u32,
    *const u32,
    *const u64,
    u32,
    u32,
    *mut u32,
    *mut f32,
) -> i32;
pub type GraphForwardEmbedFn = unsafe extern "C" fn(u64, *const f32, u32, *mut f32, *mut u32) -> c_int;
pub type GraphForwardEmbedMropeFn = unsafe extern "C" fn(
    u64,
    *const f32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut f32,
    *mut u32,
) -> c_int;
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismSampleParamsRaw {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub rng_seed: u64,
    pub history_tokens: *const u32,
    pub history_len: u32,
    pub vocab_bitmask: *const u32,
    pub vocab_bitmask_words: u32,
}
pub type GraphForwardTokenSampledFn = unsafe extern "C" fn(
    u64,
    u32,
    u32,
    *const PrismSampleParamsRaw,
    *mut u32,
    *mut u8,
) -> c_int;
pub type GraphPrefillTokensPleFn = unsafe extern "C" fn(
    u64,
    *const u32,
    *const f32,
    u32,
    u32,
    *mut f32,
    *mut u32,
) -> c_int;
pub type GraphSetQwen4PleEmbedForLayerFn = unsafe extern "C" fn(u64, u32, *const f32) -> c_int;
pub type GemvGgmlResidentFn =
    unsafe extern "C" fn(u32, usize, usize, *const f32, u64, *mut f32) -> c_int;
pub type GemvResidentQuantFn =
    unsafe extern "C" fn(usize, usize, usize, *const f32, u64, u64, *mut f32) -> c_int;
pub type SetMoePinnedBudgetFn = unsafe extern "C" fn(u64);
pub type MeasureDecodeFloorGbpsFn = unsafe extern "C" fn(*mut f64) -> c_int;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismExternalExpertSliceRaw {
    pub gate_ptr: *const u8,
    pub gate_bytes: usize,
    pub gate_ggml_type: u32,
    pub up_ptr: *const u8,
    pub up_bytes: usize,
    pub up_ggml_type: u32,
    pub down_ptr: *const u8,
    pub down_bytes: usize,
    pub down_ggml_type: u32,
}

pub const PRISM_EXT_MOE_V2_FLAG_ASYNC_PREFETCH: u32 = 1u32 << 0;

pub type ExternalMoeFetchFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u32,
    u32,
    *mut PrismExternalExpertSliceRaw,
) -> c_int;
pub type ExternalMoeReleaseFn = unsafe extern "C" fn(*mut c_void);
pub type PrismExternalMoePrefetchAsyncFn =
    unsafe extern "C" fn(*mut c_void, u32, *const u32, u32, u32) -> c_int;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismExternalMoeProviderV2Desc {
    pub struct_size: u32,
    pub flags: u32,
    pub fetch_fn: Option<ExternalMoeFetchFn>,
    pub release_fn: Option<ExternalMoeReleaseFn>,
    pub prefetch_async_fn: Option<PrismExternalMoePrefetchAsyncFn>,
    pub user_ctx: *mut c_void,
}

pub type GraphSetExternalMoeProviderFn = unsafe extern "C" fn(
    u64,
    Option<ExternalMoeFetchFn>,
    Option<ExternalMoeReleaseFn>,
    *mut c_void,
) -> c_int;
pub type GraphSetExternalMoeProviderV2Fn =
    unsafe extern "C" fn(u64, *const PrismExternalMoeProviderV2Desc) -> c_int;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismQsaLayerDescRaw {
    pub layer_idx: u32,
    pub hidden_size: u32,
    pub n_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub budget: u32,
    pub compress_ratio: u32,
    pub eps: f32,
    pub q_w: *const u8,
    pub q_s: *const f32,
    pub q_quant_slot: u32,
    pub _pad_q: u32,
    pub k_w: *const u8,
    pub k_s: *const f32,
    pub k_quant_slot: u32,
    pub _pad_k: u32,
    pub weights_w: *const u8,
    pub weights_s: *const f32,
    pub weights_quant_slot: u32,
    pub has_weights_proj: u32,
    pub q_norm: *const f32,
    pub q_norm_len: u32,
    pub k_norm_weight_len: u32,
    pub k_norm_weight: *const f32,
    pub k_norm_bias: *const f32,
    pub k_norm_bias_len: u32,
    pub _pad_tail: u32,
}

pub type GraphAttachQsaLayerFn = unsafe extern "C" fn(u64, *const PrismQsaLayerDescRaw) -> i32;
pub type GraphGdnStateBytesFn = unsafe extern "C" fn(u64, *mut u64) -> i32;
pub type GraphGdnSnapshotFn = unsafe extern "C" fn(u64, *mut u8, usize) -> i32;
pub type GraphGdnRestoreFn = unsafe extern "C" fn(u64, *const u8, usize) -> i32;
pub type GraphKvBlockBytesFn = unsafe extern "C" fn(u64, u32, *mut u64) -> i32;
pub type GraphKvExportBlocksFn =
    unsafe extern "C" fn(u64, u32, u32, *const u32, u32, *mut u8, usize) -> i32;
pub type GraphKvImportBlocksFn =
    unsafe extern "C" fn(u64, u32, u32, *const u32, u32, *const u8, usize) -> i32;
pub type GraphForwardBatchTokensFn = unsafe extern "C" fn(
    u64,
    *const u32,
    *const u32,
    *const u32,
    u32,
    *const f32,
    *const PrismSampleParamsRaw,
    *mut f32,
    *mut u32,
) -> i32;
pub type GraphAttachPleTableFn =
    unsafe extern "C" fn(u64, *const u8, usize, u32, u32, f32) -> i32;
pub type GraphAttachEmbedGgmlFn =
    unsafe extern "C" fn(u64, *const u8, usize, u32, u32) -> i32;
pub type GraphSubmitTokenSampledFn =
    unsafe extern "C" fn(u64, u32, u32, *const PrismSampleParamsRaw) -> i32;
pub type GraphAwaitTokenSampledFn = unsafe extern "C" fn(u64, *mut u32, *mut u8) -> i32;
pub type GraphCancelPendingAsyncFn = unsafe extern "C" fn(u64) -> i32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PrismPhase2ConfigRaw {
    pub struct_size: u32,
    pub flags: u32,
    pub paged_kv_block_size: u32,
    pub paged_kv_num_blocks: u32,
    pub max_varlen_tokens: u32,
    pub max_paged_seqs: u32,
    pub repack_vram_budget_ratio: f32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PrismPhase2StatusRaw {
    pub struct_size: u32,
    pub active_flags: u32,
    pub paged_kv_enabled: u32,
    pub paged_kv_block_size: u32,
    pub paged_kv_num_blocks: u32,
    pub weight_repack_active: u32,
    pub repacked_layer_count: u32,
    pub varlen_batch_supported: u32,
    pub repacked_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PrismVarlenSeqDescRaw {
    pub struct_size: u32,
    pub seq_id: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub start_pos: u32,
    pub block_table_offset: u32,
    pub num_blocks: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismVarlenBatchDescRaw {
    pub struct_size: u32,
    pub num_seqs: u32,
    pub total_tokens: u32,
    pub total_blocks: u32,
    pub num_outputs: u32,
    pub reserved: u32,
    pub seqs: *const PrismVarlenSeqDescRaw,
    pub block_tables: *const u32,
    pub token_ids: *const u32,
    pub positions: *const u32,
    pub output_mask: *const u8,
    pub ple_tok_batch_opt: *const f32,
    pub sample_params_opt: *const PrismSampleParamsRaw,
}

pub type GraphConfigurePhase2Fn = unsafe extern "C" fn(
    u64,
    *const PrismPhase2ConfigRaw,
    *mut PrismPhase2StatusRaw,
) -> i32;
pub type GraphEnablePagedKvFn = unsafe extern "C" fn(u64, u32, u32) -> i32;
pub type GraphForwardVarlenBatchFn = unsafe extern "C" fn(
    u64,
    *const PrismVarlenBatchDescRaw,
    *mut f32,
    *mut u32,
) -> i32;

pub struct LoadedHalVTable {
    pub ptr: *const PrismHalVTableRaw,
    /// Optional out-of-tree Full-GPU Causal Graph vtable (`prism_hal_graph_vtable` symbol).
    pub graph_vtable_ptr: Option<*const c_void>,
    /// Optional GPU-resident Bidirectional Encoder Graph vtable (`prism_hal_encoder_graph_vtable`).
    pub encoder_graph_vtable_ptr: Option<*const PrismEncoderGraphVTableRaw>,
    pub graph_shadow_capture_fn: Option<GraphShadowFn>,
    pub graph_shadow_rollback_fn: Option<GraphShadowFn>,
    pub graph_cache_stats_fn: Option<GraphCacheStatsFn>,
    pub graph_verify_tokens_fn: Option<GraphVerifyTokensFn>,
    pub graph_select_kv_slot_fn: Option<GraphSelectKvSlotFn>,
    pub graph_reset_kv_slot_fn: Option<GraphResetKvSlotFn>,
    pub graph_verify_tree_tokens_fn: Option<GraphVerifyTreeTokensFn>,
    pub graph_forward_embed_fn: Option<GraphForwardEmbedFn>,
    pub graph_forward_embed_mrope_fn: Option<GraphForwardEmbedMropeFn>,
    pub graph_forward_token_sampled_fn: Option<GraphForwardTokenSampledFn>,
    pub graph_prefill_tokens_ple_fn: Option<GraphPrefillTokensPleFn>,
    pub graph_set_qwen4_ple_embed_for_layer_fn: Option<GraphSetQwen4PleEmbedForLayerFn>,
    pub gemv_ggml_resident_fn: Option<GemvGgmlResidentFn>,
    pub gemv_fp8_resident_fn: Option<GemvResidentQuantFn>,
    pub gemv_nvfp4_resident_fn: Option<GemvResidentQuantFn>,
    pub set_moe_pinned_budget_fn: Option<SetMoePinnedBudgetFn>,
    pub measure_decode_floor_gbps_fn: Option<MeasureDecodeFloorGbpsFn>,
    pub bench_gemv_kernel_fn: Option<BenchGemvKernelFn>,
    pub graph_set_external_moe_provider_fn: Option<GraphSetExternalMoeProviderFn>,
    pub graph_set_external_moe_provider_v2_fn: Option<GraphSetExternalMoeProviderV2Fn>,
    pub graph_attach_qsa_layer_fn: Option<GraphAttachQsaLayerFn>,
    pub graph_gdn_state_bytes_fn: Option<GraphGdnStateBytesFn>,
    pub graph_gdn_snapshot_fn: Option<GraphGdnSnapshotFn>,
    pub graph_gdn_restore_fn: Option<GraphGdnRestoreFn>,
    pub graph_kv_block_bytes_fn: Option<GraphKvBlockBytesFn>,
    pub graph_kv_export_blocks_fn: Option<GraphKvExportBlocksFn>,
    pub graph_kv_import_blocks_fn: Option<GraphKvImportBlocksFn>,
    pub graph_forward_batch_tokens_fn: Option<GraphForwardBatchTokensFn>,
    pub graph_attach_ple_table_fn: Option<GraphAttachPleTableFn>,
    pub graph_attach_embed_ggml_fn: Option<GraphAttachEmbedGgmlFn>,
    pub graph_submit_token_sampled_fn: Option<GraphSubmitTokenSampledFn>,
    pub graph_await_token_sampled_fn: Option<GraphAwaitTokenSampledFn>,
    pub graph_cancel_pending_async_fn: Option<GraphCancelPendingAsyncFn>,
    pub graph_configure_phase2_fn: Option<GraphConfigurePhase2Fn>,
    pub graph_enable_paged_kv_fn: Option<GraphEnablePagedKvFn>,
    pub graph_forward_varlen_batch_fn: Option<GraphForwardVarlenBatchFn>,
    /// Heap-owned merged vtable (plugin GPU kernels + CPU host-side elementwise fallbacks).
    _resolved: Option<Box<PrismHalVTableRaw>>,
    /// Keeps dynamically loaded plugin (`dlopen`) alive for the lifetime of `ptr`.
    _plugin_lib: Option<Library>,
}

// SAFETY: PrismHalVTableRaw points to static C vtables or immutable dlopen plugin vtables
// whose functions are thread-safe stateless compute kernels.
unsafe impl Send for LoadedHalVTable {}
unsafe impl Sync for LoadedHalVTable {}

impl LoadedHalVTable {
    pub fn cpu() -> Self {
        let ptr = unsafe { prism_hal_cpu_vtable() };
        Self {
            ptr,
            graph_vtable_ptr: None,
            encoder_graph_vtable_ptr: None,
            graph_shadow_capture_fn: None,
            graph_shadow_rollback_fn: None,
            graph_cache_stats_fn: None,
            graph_verify_tokens_fn: None,
            graph_select_kv_slot_fn: None,
            graph_reset_kv_slot_fn: None,
            graph_verify_tree_tokens_fn: None,
            graph_forward_embed_fn: None,
            graph_forward_embed_mrope_fn: None,
            graph_forward_token_sampled_fn: None,
            graph_prefill_tokens_ple_fn: None,
            graph_set_qwen4_ple_embed_for_layer_fn: None,
            gemv_ggml_resident_fn: None,
            gemv_fp8_resident_fn: None,
            gemv_nvfp4_resident_fn: None,
            set_moe_pinned_budget_fn: None,
            measure_decode_floor_gbps_fn: None,
            bench_gemv_kernel_fn: None,
            graph_set_external_moe_provider_fn: None,
            graph_set_external_moe_provider_v2_fn: None,
            graph_attach_qsa_layer_fn: None,
            graph_gdn_state_bytes_fn: None,
            graph_gdn_snapshot_fn: None,
            graph_gdn_restore_fn: None,
            graph_kv_block_bytes_fn: None,
            graph_kv_export_blocks_fn: None,
            graph_kv_import_blocks_fn: None,
            graph_forward_batch_tokens_fn: None,
            graph_attach_ple_table_fn: None,
            graph_attach_embed_ggml_fn: None,
            graph_submit_token_sampled_fn: None,
            graph_await_token_sampled_fn: None,
            graph_cancel_pending_async_fn: None,
            graph_configure_phase2_fn: None,
            graph_enable_paged_kv_fn: None,
            graph_forward_varlen_batch_fn: None,
            _resolved: None,
            _plugin_lib: None,
        }
    }

    #[cfg(target_os = "macos")]
    pub fn metal() -> Option<Self> {
        let ptr = unsafe { prism_hal_metal_vtable() };
        if ptr.is_null() {
            None
        } else {
            let enc_raw = unsafe { prism_metal_encoder_graph_vtable() };
            let encoder_graph_vtable_ptr = validate_encoder_graph_vtable(enc_raw);
            Some(Self {
                ptr,
                graph_vtable_ptr: None,
                encoder_graph_vtable_ptr,
                graph_shadow_capture_fn: None,
                graph_shadow_rollback_fn: None,
                graph_cache_stats_fn: None,
                graph_verify_tokens_fn: None,
                graph_select_kv_slot_fn: None,
                graph_reset_kv_slot_fn: None,
                graph_verify_tree_tokens_fn: None,
                graph_forward_embed_fn: None,
                graph_forward_embed_mrope_fn: None,
                graph_forward_token_sampled_fn: None,
                graph_prefill_tokens_ple_fn: None,
                graph_set_qwen4_ple_embed_for_layer_fn: None,
                gemv_ggml_resident_fn: None,
                gemv_fp8_resident_fn: None,
                gemv_nvfp4_resident_fn: None,
                set_moe_pinned_budget_fn: None,
                measure_decode_floor_gbps_fn: None,
                bench_gemv_kernel_fn: None,
                graph_set_external_moe_provider_fn: None,
                graph_set_external_moe_provider_v2_fn: None,
                graph_attach_qsa_layer_fn: None,
                graph_gdn_state_bytes_fn: None,
                graph_gdn_snapshot_fn: None,
                graph_gdn_restore_fn: None,
                graph_kv_block_bytes_fn: None,
                graph_kv_export_blocks_fn: None,
                graph_kv_import_blocks_fn: None,
                graph_forward_batch_tokens_fn: None,
                graph_attach_ple_table_fn: None,
                graph_attach_embed_ggml_fn: None,
                graph_submit_token_sampled_fn: None,
                graph_await_token_sampled_fn: None,
                graph_cancel_pending_async_fn: None,
                graph_configure_phase2_fn: None,
                graph_enable_paged_kv_fn: None,
                graph_forward_varlen_batch_fn: None,
                _resolved: None,
                _plugin_lib: None,
            })
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn metal() -> Option<Self> {
        None
    }

    /// Returns the target-platform candidate plugin filenames for an out-of-tree GPU backend.
    pub fn plugin_candidate_filenames(backend: AccelBackend) -> &'static [&'static str] {
        match backend {
            AccelBackend::Cuda => {
                if cfg!(target_os = "windows") {
                    &[
                        "prism_hal_cuda13.dll",
                        "prism_hal_cuda12.dll",
                        "prism_hal_cuda.dll",
                        "libprism_hal_cuda.dll",
                    ]
                } else if cfg!(target_os = "macos") {
                    &["libprism_hal_cuda.dylib"]
                } else {
                    &[
                        "libprism_hal_cuda13.so",
                        "libprism_hal_cuda12.so",
                        "libprism_hal_cuda.so",
                    ]
                }
            }
            AccelBackend::Rocm => {
                if cfg!(target_os = "windows") {
                    &["prism_hal_rocm.dll", "libprism_hal_rocm.dll"]
                } else if cfg!(target_os = "macos") {
                    &["libprism_hal_rocm.dylib"]
                } else {
                    &["libprism_hal_rocm.so"]
                }
            }
            AccelBackend::Cann => {
                if cfg!(target_os = "windows") {
                    &["prism_hal_cann.dll", "libprism_hal_cann.dll"]
                } else if cfg!(target_os = "macos") {
                    &["libprism_hal_cann.dylib"]
                } else {
                    &["libprism_hal_cann.so"]
                }
            }
            AccelBackend::Vulkan => {
                if cfg!(target_os = "windows") {
                    &["prism_hal_vulkan.dll", "libprism_hal_vulkan.dll"]
                } else if cfg!(target_os = "macos") {
                    &["libprism_hal_vulkan.dylib"]
                } else {
                    &["libprism_hal_vulkan.so"]
                }
            }
            AccelBackend::Auto | AccelBackend::Metal | AccelBackend::Cpu => &[],
        }
    }

    /// Scans `plugin_dir` for dynamically loadable GPU plugin files without claiming device availability.
    pub fn discover_plugin_files(plugin_dir: &Path) -> Vec<(AccelBackend, PathBuf)> {
        let mut found = Vec::new();
        for backend in [
            AccelBackend::Cuda,
            AccelBackend::Rocm,
            AccelBackend::Cann,
            AccelBackend::Vulkan,
        ] {
            for name in Self::plugin_candidate_filenames(backend) {
                let candidate = plugin_dir.join(name);
                if candidate.is_file() {
                    found.push((backend, candidate));
                    break;
                }
            }
        }
        found
    }

    /// Searches `search_dirs` (or executable sibling dir when empty) and returns GPU plugins
    /// (`cuda`, `vulkan`, `rocm`, `cann`) that genuinely loaded via `dlopen` AND passed `probe_device`.
    pub fn discover_available_gpu_plugins(search_dirs: &[&Path]) -> Vec<(AccelBackend, PathBuf)> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let mut dirs: Vec<&Path> = search_dirs.to_vec();
        if dirs.is_empty()
            && let Some(ref ed) = exe_dir
        {
            dirs.push(ed.as_path());
        }
        let mut available = Vec::new();
        for backend in [
            AccelBackend::Cuda,
            AccelBackend::Vulkan,
            AccelBackend::Rocm,
            AccelBackend::Cann,
        ] {
            for dir in &dirs {
                let Some(path) = Self::plugin_candidate_filenames(backend)
                    .iter()
                    .map(|name| dir.join(name))
                    .find(|p| p.is_file())
                else {
                    continue;
                };
                if let Ok(loaded) = Self::load_plugin_checked(dir, backend)
                    && crate::probe_vtable(&loaded).is_ok()
                {
                    available.push((backend, path));
                    break;
                }
            }
        }
        available
    }

    /// Dynamically loads an out-of-tree GPU HAL plugin (`{prism_hal_*,libprism_hal_*}.{so,dylib,dll}`).
    /// Any optional host-pointer elementwise slots left `NULL` by the plugin automatically inherit
    /// the statically linked C11 CPU implementation (matching the built-in Metal vtable behavior).
    pub fn load_plugin(plugin_dir: &Path, backend: AccelBackend) -> Option<Self> {
        Self::load_plugin_checked(plugin_dir, backend).ok()
    }

    /// Dynamically loads an out-of-tree GPU HAL plugin, returning a clear diagnostic reason on degradation.
    pub fn load_plugin_checked(plugin_dir: &Path, backend: AccelBackend) -> Result<Self, String> {
        if cfg!(target_os = "macos") && backend == AccelBackend::Vulkan {
            return Err(
                "Vulkan / MoltenVK is prohibited on macOS; use native Metal UMA".to_owned(),
            );
        }
        if backend == AccelBackend::Cuda {
            if cfg!(target_os = "macos") {
                return Err("NVIDIA CUDA is not supported on macOS".to_owned());
            }
            return Self::load_cuda_plugin_checked(plugin_dir);
        }
        let filenames = Self::plugin_candidate_filenames(backend);
        if filenames.is_empty() {
            return Err(format!("{backend:?} is not an out-of-tree plugin backend"));
        }
        let Some(candidate) = filenames
            .iter()
            .map(|name| plugin_dir.join(name))
            .find(|p| p.is_file())
        else {
            return Err(format!(
                "HAL plugin for {backend:?} not found in {} (checked {})",
                plugin_dir.display(),
                filenames.join(", ")
            ));
        };
        Self::load_plugin_file_checked(&candidate, backend)
    }

    fn load_cuda_plugin_checked(plugin_dir: &Path) -> Result<Self, String> {
        let driver_version = probe_nvidia_cuda_driver_version();
        let plan = cuda_plugin_plan_for_driver(driver_version);
        let mut diagnostics = Vec::new();
        for (skipped_name, reason) in &plan.skipped {
            if plugin_dir.join(skipped_name).is_file() {
                diagnostics.push(format!("skipped {skipped_name}: {reason}"));
            }
        }
        for name in &plan.compatible_candidates {
            let candidate = plugin_dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            match Self::load_plugin_file_checked(&candidate, AccelBackend::Cuda) {
                Ok(loaded) => return Ok(loaded),
                Err(err) => diagnostics.push(format!("{name}: {err}")),
            }
        }
        if !diagnostics.is_empty() {
            return Err(format!(
                "no compatible CUDA HAL plugin loaded in {}: {}",
                plugin_dir.display(),
                diagnostics.join("; ")
            ));
        }
        if plan.compatible_candidates.is_empty() {
            let reason = plan
                .skipped
                .first()
                .map(|(_, reason)| reason.clone())
                .unwrap_or_else(|| "no compatible NVIDIA CUDA driver detected".to_owned());
            return Err(reason);
        }
        Err(format!(
            "HAL plugin for Cuda not found in {} (checked {})",
            plugin_dir.display(),
            plan.compatible_candidates.join(", ")
        ))
    }

    /// Dynamically loads a specific out-of-tree GPU HAL plugin file and validates its ABI & backend kind.
    pub fn load_plugin_file_checked(candidate: &Path, backend: AccelBackend) -> Result<Self, String> {
        if cfg!(target_os = "macos") && backend == AccelBackend::Vulkan {
            return Err(
                "Vulkan / MoltenVK is prohibited on macOS; use native Metal UMA".to_owned(),
            );
        }
        if cfg!(target_os = "macos") && backend == AccelBackend::Cuda {
            return Err("NVIDIA CUDA is not supported on macOS".to_owned());
        }
        unsafe {
            let lib = Library::new(candidate).map_err(|err| {
                tracing::debug!(
                    backend = ?backend,
                    path = %candidate.display(),
                    error = %err,
                    "HAL plugin dlopen failed; falling back"
                );
                format!(
                    "failed to load {backend:?} HAL plugin {}: {err}",
                    candidate.display()
                )
            })?;
            let sym: libloading::Symbol<'_, unsafe extern "C" fn() -> *const PrismHalVTableRaw> = lib
                .get(b"prism_hal_plugin_vtable\0")
                .map_err(|err| {
                    format!(
                        "{backend:?} plugin {} missing prism_hal_plugin_vtable: {err}",
                        candidate.display()
                    )
                })?;
            let raw_ptr = sym();
            if raw_ptr.is_null() {
                return Err(format!(
                    "{backend:?} plugin {} returned null vtable",
                    candidate.display()
                ));
            }
            if (*raw_ptr).abi_version != PRISM_HAL_ABI_VERSION {
                return Err(format!(
                    "{backend:?} plugin {} ABI mismatch: expected {}, got {}",
                    candidate.display(),
                    PRISM_HAL_ABI_VERSION,
                    (*raw_ptr).abi_version
                ));
            }
            let reported = decode_backend_kind((*raw_ptr).backend_kind);
            if reported != backend {
                return Err(format!(
                    "HAL plugin {} reported backend {:?}, expected {:?}",
                    candidate.display(),
                    reported,
                    backend
                ));
            }
            let mut merged = Box::new(std::ptr::read(raw_ptr));
            let cpu_ptr = prism_hal_cpu_vtable();
            if !cpu_ptr.is_null() {
                let cpu = &*cpu_ptr;
                merged.rmsnorm_f32 = merged.rmsnorm_f32.or(cpu.rmsnorm_f32);
                merged.layernorm_f32 = merged.layernorm_f32.or(cpu.layernorm_f32);
                merged.silu_mul_f32 = merged.silu_mul_f32.or(cpu.silu_mul_f32);
                merged.gelu_f32 = merged.gelu_f32.or(cpu.gelu_f32);
                merged.softmax_f32 = merged.softmax_f32.or(cpu.softmax_f32);
                merged.rope_f32 = merged.rope_f32.or(cpu.rope_f32);
                merged.rope_cached_f32 = merged.rope_cached_f32.or(cpu.rope_cached_f32);
                merged.wht_block_f32 = merged.wht_block_f32.or(cpu.wht_block_f32);
                merged.zero_memory = merged.zero_memory.or(cpu.zero_memory);
            }
            let graph_vtable_ptr = lib
                .get::<unsafe extern "C" fn() -> *const c_void>(b"prism_hal_graph_vtable\0")
                .ok()
                .and_then(|gsym| {
                    let gptr = gsym();
                    if gptr.is_null() { None } else { Some(gptr) }
                });
            let encoder_graph_vtable_ptr = lib
                .get::<unsafe extern "C" fn() -> *const PrismEncoderGraphVTableRaw>(
                    b"prism_hal_encoder_graph_vtable\0",
                )
                .ok()
                .and_then(|esym| validate_encoder_graph_vtable(esym()));
            let graph_shadow_capture_fn = lib
                .get::<GraphShadowFn>(b"prism_cuda_graph_shadow_capture\0")
                .ok()
                .map(|s| *s);
            let graph_shadow_rollback_fn = lib
                .get::<GraphShadowFn>(b"prism_cuda_graph_shadow_rollback\0")
                .ok()
                .map(|s| *s);
            let graph_cache_stats_fn = lib
                .get::<GraphCacheStatsFn>(b"prism_cuda_graph_cache_stats\0")
                .ok()
                .map(|s| *s);
            let graph_verify_tokens_fn = lib
                .get::<GraphVerifyTokensFn>(b"prism_cuda_graph_verify_tokens\0")
                .ok()
                .map(|s| *s);
            let graph_select_kv_slot_fn = lib
                .get::<GraphSelectKvSlotFn>(b"prism_cuda_graph_select_kv_slot\0")
                .ok()
                .map(|s| *s);
            let graph_reset_kv_slot_fn = lib
                .get::<GraphResetKvSlotFn>(b"prism_cuda_graph_reset_kv_slot\0")
                .ok()
                .map(|s| *s);
            let graph_verify_tree_tokens_fn = lib
                .get::<GraphVerifyTreeTokensFn>(b"prism_cuda_graph_verify_tree_tokens\0")
                .ok()
                .map(|s| *s);
            let graph_forward_embed_fn = lib
                .get::<GraphForwardEmbedFn>(b"prism_cuda_graph_forward_embed\0")
                .ok()
                .map(|s| *s);
            let graph_forward_embed_mrope_fn = lib
                .get::<GraphForwardEmbedMropeFn>(b"prism_cuda_graph_forward_embed_mrope\0")
                .ok()
                .map(|s| *s);
            let graph_forward_token_sampled_fn = lib
                .get::<GraphForwardTokenSampledFn>(b"prism_cuda_graph_forward_token_sampled\0")
                .ok()
                .map(|s| *s);
            let graph_prefill_tokens_ple_fn = lib
                .get::<GraphPrefillTokensPleFn>(b"prism_cuda_graph_prefill_tokens_ple\0")
                .ok()
                .map(|s| *s);
            let graph_set_qwen4_ple_embed_for_layer_fn = lib
                .get::<GraphSetQwen4PleEmbedForLayerFn>(
                    b"prism_cuda_graph_set_qwen4_ple_embed_for_layer\0",
                )
                .ok()
                .map(|s| *s);
            let gemv_ggml_resident_fn = lib
                .get::<GemvGgmlResidentFn>(b"prism_hal_gemv_ggml_resident\0")
                .ok()
                .map(|s| *s);
            let gemv_fp8_resident_fn = lib
                .get::<GemvResidentQuantFn>(b"prism_cuda_dispatch_gemv_fp8\0")
                .ok()
                .map(|s| *s);
            let gemv_nvfp4_resident_fn = lib
                .get::<GemvResidentQuantFn>(b"prism_cuda_dispatch_gemv_nvfp4\0")
                .ok()
                .map(|s| *s);
            let set_moe_pinned_budget_fn = lib
                .get::<SetMoePinnedBudgetFn>(b"prism_cuda_set_moe_pinned_budget_bytes\0")
                .ok()
                .map(|s| *s);
            let measure_decode_floor_gbps_fn = lib
                .get::<MeasureDecodeFloorGbpsFn>(b"prism_cuda_measure_decode_floor_gbps\0")
                .ok()
                .map(|s| *s);
            let bench_gemv_kernel_fn = lib
                .get::<BenchGemvKernelFn>(b"prism_cuda_bench_gemv_kernel\0")
                .ok()
                .map(|s| *s);
            let graph_set_external_moe_provider_fn = lib
                .get::<GraphSetExternalMoeProviderFn>(b"prism_cuda_graph_set_external_moe_provider\0")
                .ok()
                .map(|s| *s);
            let graph_set_external_moe_provider_v2_fn = lib
                .get::<GraphSetExternalMoeProviderV2Fn>(
                    b"prism_cuda_graph_set_external_moe_provider_v2\0",
                )
                .ok()
                .map(|s| *s);
            let graph_attach_qsa_layer_fn = lib
                .get::<GraphAttachQsaLayerFn>(b"prism_cuda_graph_attach_qsa_layer\0")
                .ok()
                .map(|s| *s);
            let graph_gdn_state_bytes_fn = lib
                .get::<GraphGdnStateBytesFn>(b"prism_cuda_graph_gdn_state_bytes\0")
                .ok()
                .map(|s| *s);
            let graph_gdn_snapshot_fn = lib
                .get::<GraphGdnSnapshotFn>(b"prism_cuda_graph_gdn_snapshot\0")
                .ok()
                .map(|s| *s);
            let graph_gdn_restore_fn = lib
                .get::<GraphGdnRestoreFn>(b"prism_cuda_graph_gdn_restore\0")
                .ok()
                .map(|s| *s);
            let graph_kv_block_bytes_fn = lib
                .get::<GraphKvBlockBytesFn>(b"prism_cuda_graph_kv_block_bytes\0")
                .ok()
                .map(|s| *s);
            let graph_kv_export_blocks_fn = lib
                .get::<GraphKvExportBlocksFn>(b"prism_cuda_graph_kv_export_blocks\0")
                .ok()
                .map(|s| *s);
            let graph_kv_import_blocks_fn = lib
                .get::<GraphKvImportBlocksFn>(b"prism_cuda_graph_kv_import_blocks\0")
                .ok()
                .map(|s| *s);
            let graph_forward_batch_tokens_fn = lib
                .get::<GraphForwardBatchTokensFn>(b"prism_cuda_graph_forward_batch_tokens\0")
                .ok()
                .map(|s| *s);
            let graph_attach_ple_table_fn = lib
                .get::<GraphAttachPleTableFn>(b"prism_cuda_graph_attach_ple_table\0")
                .ok()
                .map(|s| *s);
            let graph_attach_embed_ggml_fn = lib
                .get::<GraphAttachEmbedGgmlFn>(b"prism_cuda_graph_attach_embed_ggml\0")
                .ok()
                .map(|s| *s);
            let graph_submit_token_sampled_fn = lib
                .get::<GraphSubmitTokenSampledFn>(b"prism_cuda_graph_submit_token_sampled\0")
                .ok()
                .map(|s| *s);
            let graph_await_token_sampled_fn = lib
                .get::<GraphAwaitTokenSampledFn>(b"prism_cuda_graph_await_token_sampled\0")
                .ok()
                .map(|s| *s);
            let graph_cancel_pending_async_fn = lib
                .get::<GraphCancelPendingAsyncFn>(b"prism_cuda_graph_cancel_pending_async\0")
                .ok()
                .map(|s| *s);
            let graph_configure_phase2_fn = lib
                .get::<GraphConfigurePhase2Fn>(b"prism_cuda_graph_configure_phase2\0")
                .ok()
                .map(|s| *s);
            let graph_enable_paged_kv_fn = lib
                .get::<GraphEnablePagedKvFn>(b"prism_cuda_graph_enable_paged_kv\0")
                .ok()
                .map(|s| *s);
            let graph_forward_varlen_batch_fn = lib
                .get::<GraphForwardVarlenBatchFn>(b"prism_cuda_graph_forward_varlen_batch\0")
                .ok()
                .map(|s| *s);
            let ptr: *const PrismHalVTableRaw = &*merged;
            Ok(Self {
                ptr,
                graph_vtable_ptr,
                encoder_graph_vtable_ptr,
                graph_shadow_capture_fn,
                graph_shadow_rollback_fn,
                graph_cache_stats_fn,
                graph_verify_tokens_fn,
                graph_select_kv_slot_fn,
                graph_reset_kv_slot_fn,
                graph_verify_tree_tokens_fn,
                graph_forward_embed_fn,
                graph_forward_embed_mrope_fn,
                graph_forward_token_sampled_fn,
                graph_prefill_tokens_ple_fn,
                graph_set_qwen4_ple_embed_for_layer_fn,
                gemv_ggml_resident_fn,
                gemv_fp8_resident_fn,
                gemv_nvfp4_resident_fn,
                set_moe_pinned_budget_fn,
                measure_decode_floor_gbps_fn,
                bench_gemv_kernel_fn,
                graph_set_external_moe_provider_fn,
                graph_set_external_moe_provider_v2_fn,
                graph_attach_qsa_layer_fn,
                graph_gdn_state_bytes_fn,
                graph_gdn_snapshot_fn,
                graph_gdn_restore_fn,
                graph_kv_block_bytes_fn,
                graph_kv_export_blocks_fn,
                graph_kv_import_blocks_fn,
                graph_forward_batch_tokens_fn,
                graph_attach_ple_table_fn,
                graph_attach_embed_ggml_fn,
                graph_submit_token_sampled_fn,
                graph_await_token_sampled_fn,
                graph_cancel_pending_async_fn,
                graph_configure_phase2_fn,
                graph_enable_paged_kv_fn,
                graph_forward_varlen_batch_fn,
                _resolved: Some(merged),
                _plugin_lib: Some(lib),
            })
        }
    }

    pub fn vtable(&self) -> Option<&PrismHalVTableRaw> {
        unsafe { self.ptr.as_ref() }
    }
}

pub fn decode_c_str(raw: &[c_char], fallback: &str) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.to_ne_bytes()[0])
        .collect();
    if bytes.is_empty() {
        return fallback.to_owned();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn decode_backend_kind(kind: u32) -> AccelBackend {
    match kind {
        1 => AccelBackend::Metal,
        2 => AccelBackend::Cuda,
        3 => AccelBackend::Rocm,
        4 => AccelBackend::Cann,
        5 => AccelBackend::Vulkan,
        _ => AccelBackend::Cpu,
    }
}

pub use crate::cuda_probe::{
    CudaDriverPluginPlan, CudaSlotFilenames, cuda_plugin_plan_for_driver,
    cuda_plugin_plan_for_driver_os, cuda_slot_filenames_for_os, format_cuda_driver_version,
    probe_cublaslt_library, probe_nvidia_cuda_driver_version,
};

fn validate_encoder_graph_vtable(
    raw: *const PrismEncoderGraphVTableRaw,
) -> Option<*const PrismEncoderGraphVTableRaw> {
    if raw.is_null() {
        return None;
    }
    let vt = unsafe { &*raw };
    if vt.abi_version != PRISM_HAL_ABI_VERSION
        || (vt.struct_size as usize) < std::mem::size_of::<PrismEncoderGraphVTableRaw>()
        || vt.create.is_none()
        || vt.destroy.is_none()
        || vt.forward_batch.is_none()
    {
        return None;
    }
    Some(raw)
}
