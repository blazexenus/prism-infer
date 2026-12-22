//! Safe Rust wrapper over the Full-GPU Single-CommandBuffer Metal Decoder (`prism_hal_metal_graph.m`).

mod async_kv;
#[cfg(test)]
mod batch_decode_tests;
#[cfg(test)]
mod embed_ggml_tests;
mod ext;
mod paged_batch;
#[cfg(test)]
mod plugin_ffi_tests;
mod qsa;
mod sampling;

pub use qsa::MetalQsaLayerRef;

use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::ffi::{LoadedHalVTable, PrismExternalExpertSliceRaw};
use crate::ggml_quant::GgmlQuantKind;
use crate::{HalDevice, HalError};

pub use ext::{
    METAL_MOE_GEMMA4_PARALLEL, METAL_MOE_NONE, METAL_MOE_SIGMOID_BIAS_NOAUX_TC,
    METAL_MOE_SPARSE_SOFTMAX, METAL_MOE_SQRTSOFTPLUS, METAL_QUANT_FP8_E4M3, METAL_QUANT_FP8_UE8M0,
    METAL_QUANT_GGML, METAL_QUANT_NVFP4_E2M1, METAL_QUANT_W4_HADAMARD_128, METAL_QUANT_W8,
    METAL_SLOT_QUANT_VALID, pack_slot_quant,
};
pub use paged_batch::{
    PRISM_KV_BLOCK_SIZE, PRISM_MAX_PAGED_SEQS, PRISM_MAX_VARLEN_TOKENS,
    PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO, PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF, Phase2Config,
    Phase2Status, VarlenBatchInput, VarlenSeqDesc,
};
pub use sampling::{MetalSampleParams, SampledToken};

pub const METAL_ACT_SWIGLU: u32 = 0;
pub const METAL_ACT_GEGLU: u32 = 1;

pub const PRISM_KV_DTYPE_INT8: u32 = 0;
pub const PRISM_KV_DTYPE_FP16: u32 = 1;
pub const PRISM_KV_DTYPE_FP8: u32 = 2;
pub const PRISM_MAX_KV_SLOTS: u32 = 16;
pub const PRISM_MAX_TREE_VERIFY_TOKENS: usize = 16;

/// `attn_flags` bit 4: interleaved RoPE `(2*i, 2*i+1)` for GGUF Llama/Mistral/DeepSeek.
pub const METAL_ATTN_FLAG_INTERLEAVED_ROPE: u32 = 1 << 4;
/// `attn_flags` bit 5: disable Top-K MoE probability renormalization (`norm_topk_prob == false`).
pub const METAL_ATTN_FLAG_MOE_NO_NORM_TOPK: u32 = 1 << 5;
/// `attn_flags` bit 6: GDN V-heads use llama.cpp `_reorder_v_heads` tiled K mapping (`kh = vh % num_k_heads`).
pub const METAL_ATTN_FLAG_GDN_TILED_KH: u32 = 1 << 6;
/// `attn_flags` bit 7: OpenAI `gpt-oss` SwiGLU (`gc * sigmoid(1.702 * gc) * (uc + 1.0)` with clamp).
pub const METAL_ATTN_FLAG_GPT_OSS_SWIGLU: u32 = 1 << 7;
/// `attn_flags` bit 8: allow empty `embed_tokens` (`NULL`) in `create`; caller immediately binds
/// a GPU-resident raw GGML embedding table via [`MetalCausalGraph::attach_embed_ggml`].
pub const METAL_ATTN_FLAG_GGML_EMBED_TABLE: u32 = 1 << 8;

/// Returns `true` when `kind` is supported by the direct GPU GGML embedding table lookup kernels
/// (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
#[must_use]
pub const fn supports_ggml_embed_type(kind: GgmlQuantKind) -> bool {
    matches!(
        kind,
        GgmlQuantKind::F32
            | GgmlQuantKind::F16
            | GgmlQuantKind::Bf16
            | GgmlQuantKind::Q40
            | GgmlQuantKind::Q41
            | GgmlQuantKind::Q50
            | GgmlQuantKind::Q51
            | GgmlQuantKind::Q80
            | GgmlQuantKind::Q2K
            | GgmlQuantKind::Q3K
            | GgmlQuantKind::Q4K
            | GgmlQuantKind::Q5K
            | GgmlQuantKind::Q6K
    )
}

/// Sentinel for `partial_rotary_dim` indicating a NoPE layer (skip RoPE on Q and K).
pub const METAL_PARTIAL_ROTARY_NOPE: u32 = 0xFFFF_FFFE;

const MAX_ATTN_HEAD_DIM: usize = 512;
const MAX_GDN_K_HEAD_DIM: usize = 512;
const MAX_GDN_CONV_KERNEL: usize = 9;
const MAX_QWEN4_HC_LOWRANK: usize = 512;
const MAX_MOE_NUM_EXPERTS: usize = 1024;
const MAX_MOE_TOP_K: usize = 16;

const LAYER_KIND_FULL_ATTN: u32 = 0;
const LAYER_KIND_LINEAR_GDN: u32 = 1;

const SLOT_Q: u32 = 0;
const SLOT_K: u32 = 1;
const SLOT_V: u32 = 2;
const SLOT_O: u32 = 3;
const SLOT_GDN_QKV: u32 = 4;
const SLOT_GDN_Z: u32 = 5;
const SLOT_GDN_A: u32 = 6;
const SLOT_GDN_B: u32 = 7;
const SLOT_GDN_OUT: u32 = 8;
const SLOT_GATE: u32 = 9;
const SLOT_UP: u32 = 10;
const SLOT_DOWN: u32 = 11;

#[derive(Debug, Clone, Copy, Default)]
pub struct MetalGraphConfig<'a> {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub group_size: usize,
    pub wht_block_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub quant_mode: u32,
    pub partial_rotary_dim: u32,
    pub attn_output_gate: u32,
    pub act_kind: u32,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub gdn_conv_kernel: u32,
    pub gdn_num_k_heads: u32,
    pub gdn_k_head_dim: u32,
    pub gdn_num_v_heads: u32,
    pub gdn_v_head_dim: u32,
    pub embed_scale: f32,
    pub attn_flags: u32,
    pub moe_num_experts: u32,
    pub moe_top_k: u32,
    pub moe_inter_dim: u32,
    pub ple_dim: u32,
    pub qwen4_hc_count: u32,
    pub qwen4_hc_lowrank: u32,
    pub moe_mode: u32,
    pub swiglu_limit: f32,
    pub rope_inv_freq_global: Option<&'a [f32]>,
    pub rope_inv_freq_local: Option<&'a [f32]>,
    pub rope_attn_factor: f32,
    pub kv_cache_dtype: u32,
    pub kv_slot_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub enum MetalWeightRef<'a> {
    W8(&'a [i8], &'a [f32]),
    W4(&'a [u8], &'a [f32]),
    Ggml {
        kind: GgmlQuantKind,
        weights: &'a [u8],
    },
    Fp8 {
        weights: &'a [u8],
        scales: &'a [f32],
        ue8m0: bool,
    },
    Nvfp4 {
        weights: &'a [u8],
        scales: &'a [f32],
    },
}

impl MetalWeightRef<'_> {
    pub(super) fn validate(
        self,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        label: &str,
    ) -> Result<(), HalError> {
        match self {
            Self::W8(w, s) => {
                ext::validate_quant_slices(w.len(), s.len(), out_dim, in_dim, group_size, false, label)
            }
            Self::W4(w, s) => {
                ext::validate_quant_slices(w.len(), s.len(), out_dim, in_dim, group_size, true, label)
            }
            Self::Ggml { kind, weights } => {
                ext::validate_ggml_slice(weights.len(), out_dim, in_dim, kind, label)
            }
            Self::Fp8 { weights, scales, .. } => ext::validate_quant_slices(
                weights.len(),
                scales.len(),
                out_dim,
                in_dim,
                group_size,
                false,
                label,
            ),
            Self::Nvfp4 { weights, scales } => ext::validate_quant_slices(
                weights.len(),
                scales.len(),
                out_dim,
                in_dim,
                group_size,
                true,
                label,
            ),
        }
    }

    pub(super) const fn raw_parts(self) -> (*const u8, *const f32, u32) {
        match self {
            Self::W8(w, s) => (w.as_ptr().cast::<u8>(), s.as_ptr(), 1),
            Self::W4(w, s) => (w.as_ptr(), s.as_ptr(), 2),
            Self::Ggml { weights, .. } => (weights.as_ptr(), ptr::null(), 0),
            Self::Fp8 { weights, scales, .. } | Self::Nvfp4 { weights, scales } => {
                (weights.as_ptr(), scales.as_ptr(), 0)
            }
        }
    }

    const fn quant_mode(self) -> u32 {
        match self {
            Self::W8(_, _) => METAL_QUANT_W8,
            Self::W4(_, _) => METAL_QUANT_W4_HADAMARD_128,
            Self::Fp8 { ue8m0: false, .. } => METAL_QUANT_FP8_E4M3,
            Self::Fp8 { ue8m0: true, .. } => METAL_QUANT_FP8_UE8M0,
            Self::Nvfp4 { .. } => METAL_QUANT_NVFP4_E2M1,
            Self::Ggml { .. } => METAL_QUANT_GGML,
        }
    }

    const fn ggml_type_id(self) -> u32 {
        match self {
            Self::Ggml { kind, .. } => kind.ggml_type_id(),
            _ => 0,
        }
    }

    pub(super) const fn slot_quant_code(self) -> u32 {
        pack_slot_quant(self.quant_mode(), self.ggml_type_id())
    }
}

fn qwen4_ple_proj_is_w4(weight: MetalWeightRef<'_>, label: &str) -> Result<u32, HalError> {
    match weight.quant_mode() {
        METAL_QUANT_W4_HADAMARD_128 => Ok(1),
        METAL_QUANT_W8 => Ok(0),
        other => Err(HalError::InvalidArgument(format!(
            "qwen4 PLE {label} unsupported quant_mode {other}; only W4Hadamard/W8Hadamard supported"
        ))),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MetalGdnLayerRef<'a> {
    pub in_proj_qkv: MetalWeightRef<'a>,
    pub in_proj_z: MetalWeightRef<'a>,
    pub in_proj_a: MetalWeightRef<'a>,
    pub in_proj_b: MetalWeightRef<'a>,
    pub out_proj: MetalWeightRef<'a>,
    pub conv1d_weight: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub gdn_norm_weight: &'a [f32],
}

#[derive(Debug, Clone, Copy)]
pub enum MetalLayerKindRef<'a> {
    FullAttention {
        q: MetalWeightRef<'a>,
        q_b: Option<&'a [f32]>,
        k: MetalWeightRef<'a>,
        k_b: Option<&'a [f32]>,
        v: MetalWeightRef<'a>,
        v_b: Option<&'a [f32]>,
        o: MetalWeightRef<'a>,
        o_b: Option<&'a [f32]>,
        q_norm: Option<&'a [f32]>,
        k_norm: Option<&'a [f32]>,
        sliding_window: u32,
        num_kv_heads: u32,
        head_dim: u32,
        partial_rotary_dim: Option<u32>,
        rope_theta: f32,
    },
    LinearAttention(MetalGdnLayerRef<'a>),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MetalGemma4MoeRef<'a> {
    pub router_proj_w: &'a [f32],
    pub router_scale: &'a [f32],
    pub per_expert_scale: &'a [f32],
    pub pre_norm_2: &'a [f32],
    pub post_norm_1: &'a [f32],
    pub post_norm_2: &'a [f32],
    pub gate_up_w: &'a [u8],
    pub gate_up_s: &'a [f32],
    pub down_w: &'a [u8],
    pub down_s: &'a [f32],
    pub is_w4: bool,
    pub down_wht: u32,
    pub router_bias: Option<&'a [f32]>,
    pub shared_expert_gate: Option<&'a [f32]>,
    pub quant_mode: u32,
    pub ggml_type: Option<GgmlQuantKind>,
    pub down_ggml_type: Option<GgmlQuantKind>,
}

/// Raw GGML byte slice view for a single MoE expert (`gate` / optional `up` / `down`).
#[derive(Debug, Clone, Copy)]
pub struct ExternalExpertSlice<'a> {
    pub gate_bytes: &'a [u8],
    pub gate_kind: GgmlQuantKind,
    pub up: Option<(&'a [u8], GgmlQuantKind)>,
    pub down_bytes: &'a [u8],
    pub down_kind: GgmlQuantKind,
}

/// Guard keeping borrowed GGML expert byte slices alive until CUDA DMA upload finishes.
pub trait ExternalExpertBatch: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn slice(&self, idx: usize) -> Option<ExternalExpertSlice<'_>>;
}

/// Host provider invoked by External Tiered/NVMe MoE layers on global VRAM LRU misses
/// and asynchronous expert prefetch hints.
pub trait ExternalMoeProvider: Send + Sync {
    fn fetch_experts(
        &self,
        layer_idx: usize,
        expert_ids: &[u32],
    ) -> Result<Box<dyn ExternalExpertBatch>, HalError>;

    fn prefetch_experts_async(
        &self,
        _layer_idx: usize,
        _expert_ids: &[u32],
        _is_speculative: bool,
    ) {
    }
}

struct ExternalMoeContext {
    provider: Arc<dyn ExternalMoeProvider>,
    active_batch: Mutex<Option<Box<dyn ExternalExpertBatch>>>,
}

/// Optional Phase 2C per-layer metadata (attention sinks, full-vector QK-Norm, and External Tiered MoE).
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalLayerPhase2cExt<'a> {
    pub attn_sinks: Option<&'a [f32]>,
    /// Explicit Q-Norm length (`0` auto-detects per-head `head_dim` vs full-vec `num_q_heads * head_dim`).
    pub q_norm_len: usize,
    /// Explicit K-Norm length (`0` auto-detects per-head `head_dim` vs full-vec `num_kv_heads * head_dim`).
    pub k_norm_len: usize,
    pub moe_external_tiered: bool,
    pub moe_split_gate_up: bool,
    pub moe_ggml_type: Option<GgmlQuantKind>,
    pub moe_up_ggml_type: Option<GgmlQuantKind>,
    pub moe_down_ggml_type: Option<GgmlQuantKind>,
    pub moe_interleaved_gate_up: bool,
    pub moe_router_proj_w: Option<&'a [f32]>,
    pub moe_router_linear_bias: Option<&'a [f32]>,
    pub moe_e_score_correction_bias: Option<&'a [f32]>,
    pub moe_per_expert_scale: Option<&'a [f32]>,
    pub moe_shared_expert_gate: Option<&'a [f32]>,
    pub moe_gate_bias: Option<&'a [f32]>,
    pub moe_up_bias: Option<&'a [f32]>,
    pub moe_down_bias: Option<&'a [f32]>,
}

#[derive(Debug, Clone, Copy)]
pub struct MetalGemma4PleLayerRef<'a> {
    pub gate: MetalWeightRef<'a>,
    pub proj: MetalWeightRef<'a>,
    pub post_norm: &'a [f32],
}

#[derive(Debug, Clone, Copy)]
pub struct MetalQwen4LayerRef<'a> {
    pub attn_hc_norm: &'a [f32],
    pub attn_hc_down: &'a [f32],
    pub attn_hc_up: &'a [f32],
    pub attn_hc_inject: &'a [f32],
    pub mlp_hc_norm: &'a [f32],
    pub mlp_hc_down: &'a [f32],
    pub mlp_hc_up: &'a [f32],
    pub mlp_hc_inject: &'a [f32],
    pub shared_expert_gate: Option<&'a [f32]>,
}

#[derive(Debug, Clone, Copy)]
pub struct MetalQwen4PleRef<'a> {
    pub layer_idx: usize,
    pub embed_dim: usize,
    pub conv_kernel: usize,
    pub conv_dilation: usize,
    pub key_proj: MetalWeightRef<'a>,
    pub value_proj: MetalWeightRef<'a>,
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv1d_weight: &'a [f32],
}

#[derive(Debug, Clone, Copy)]
pub struct MetalGraphLayerRef<'a> {
    pub input_norm: &'a [f32],
    pub kind: MetalLayerKindRef<'a>,
    pub post_attn_norm: &'a [f32],
    pub attn_post_norm: Option<&'a [f32]>,
    pub mlp_post_norm: Option<&'a [f32]>,
    pub layer_scalar: f32,
    pub inter_dim: u32,
    pub kv_source_layer: i32,
    pub moe_has_dense_mlp: bool,
    pub gate: Option<MetalWeightRef<'a>>,
    pub up: Option<MetalWeightRef<'a>>,
    pub down: Option<MetalWeightRef<'a>>,
    pub gemma4_moe: Option<MetalGemma4MoeRef<'a>>,
    pub gemma4_ple: Option<MetalGemma4PleLayerRef<'a>>,
}

#[repr(C)]
pub(super) struct RawModelConfig {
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
pub(super) struct RawLayerDesc {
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

#[repr(C)]
struct RawQwen4LayerDesc {
    attn_hc_norm: *const f32,
    attn_hc_down: *const f32,
    attn_hc_up: *const f32,
    attn_hc_inject: *const f32,
    mlp_hc_norm: *const f32,
    mlp_hc_down: *const f32,
    mlp_hc_up: *const f32,
    mlp_hc_inject: *const f32,
    shared_expert_gate: *const f32,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn prism_metal_graph_create(
        cfg: *const RawModelConfig,
        embed_tokens: *const f32,
        final_norm: *const f32,
        lm_head_w: *const u8,
        lm_head_s: *const f32,
        lm_head_quant_mode: u32,
        layers: *const RawLayerDesc,
    ) -> u64;
    fn prism_metal_graph_destroy(model_handle: u64);
    fn prism_metal_graph_attach_ple(
        model_handle: u64,
        model_proj_w: *const u8,
        model_proj_s: *const f32,
        model_proj_w4: u32,
        proj_norm: *const f32,
    ) -> i32;
    fn prism_metal_graph_set_ple_tok(model_handle: u64, ple_tok_scaled: *const f32) -> i32;
    fn prism_metal_graph_attach_qwen4(
        model_handle: u64,
        final_hc_norm: *const f32,
        final_hc_down: *const f32,
        final_hc_up: *const f32,
        q4_layers: *const RawQwen4LayerDesc,
        ple_layer_idx: i32,
        ple_embed_dim: u32,
        ple_conv_kernel: u32,
        ple_conv_dilation: u32,
        ple_key_w: *const u8,
        ple_key_s: *const f32,
        ple_key_w4: u32,
        ple_val_w: *const u8,
        ple_val_s: *const f32,
        ple_val_w4: u32,
        ple_norm_key: *const f32,
        ple_norm_query: *const f32,
        ple_norm_conv: *const f32,
        ple_conv_w: *const f32,
    ) -> i32;
    fn prism_metal_graph_set_qwen4_ple_embed(model_handle: u64, ple_embed: *const f32) -> i32;
    fn prism_metal_graph_set_qwen4_ple_layer_embed(
        model_handle: u64,
        ple_layer_idx: i32,
        ple_embed: *const f32,
    ) -> i32;
    fn prism_metal_graph_add_qwen4_ple_layer(
        model_handle: u64,
        ple_layer_idx: i32,
        ple_embed_dim: u32,
        ple_conv_kernel: u32,
        ple_conv_dilation: u32,
        ple_key_w: *const u8,
        ple_key_s: *const f32,
        ple_key_w4: u32,
        ple_val_w: *const u8,
        ple_val_s: *const f32,
        ple_val_w4: u32,
        ple_norm_key: *const f32,
        ple_norm_query: *const f32,
        ple_norm_conv: *const f32,
        ple_conv_w: *const f32,
    ) -> i32;
    fn prism_metal_graph_forward_embed_mrope(
        model_handle: u64,
        embed: *const f32,
        pos: u32,
        mrope_t: u32,
        mrope_h: u32,
        mrope_w: u32,
        mrope_s0: u32,
        mrope_s1: u32,
        out_logits: *mut f32,
        out_argmax: *mut u32,
    ) -> i32;
    fn prism_metal_graph_reset_kv(model_handle: u64, secure_zero: i32);
    fn prism_metal_graph_forward_token(
        model_handle: u64,
        token_id: u32,
        pos: u32,
        out_logits: *mut f32,
        out_argmax: *mut u32,
    ) -> i32;
    fn prism_metal_graph_prefill_tokens(
        model_handle: u64,
        token_ids: *const u32,
        num_tokens: u32,
        start_pos: u32,
        out_last_logits: *mut f32,
        out_last_argmax: *mut u32,
    ) -> i32;
    fn prism_metal_graph_prefill_last_hidden(
        model_handle: u64,
        token_ids: *const u32,
        num_tokens: u32,
        start_pos: u32,
        out_last_hidden: *mut f32,
    ) -> i32;
    fn prism_metal_graph_prefill_rerank_batch(
        model_handle: u64,
        prefix_ids: *const u32,
        prefix_len: u32,
        prefix_cached_len: u32,
        doc_token_ids: *const u32,
        doc_offsets: *const u32,
        num_docs: u32,
        out_last_hiddens: *mut f32,
    ) -> i32;
    fn prism_metal_graph_forward_embed(
        model_handle: u64,
        embed: *const f32,
        pos: u32,
        out_logits: *mut f32,
        out_argmax: *mut u32,
    ) -> i32;
    fn prism_metal_graph_verify_tokens(
        model_handle: u64,
        token_ids: *const u32,
        num_tokens: u32,
        start_pos: u32,
        out_argmaxes: *mut u32,
    ) -> i32;
    fn prism_metal_graph_shadow_capture(model_handle: u64) -> i32;
    fn prism_metal_graph_shadow_rollback(model_handle: u64) -> i32;
    fn prism_metal_graph_prefill_tokens_ple(
        model_handle: u64,
        token_ids: *const u32,
        ple_tok_batch: *const f32,
        num_tokens: u32,
        start_pos: u32,
        out_last_logits: *mut f32,
        out_last_argmax: *mut u32,
    ) -> i32;
    fn prism_metal_graph_select_kv_slot(handle: u64, slot_idx: u32) -> i32;
    fn prism_metal_graph_reset_kv_slot(handle: u64, slot_idx: u32, secure_zero: u32) -> i32;
    fn prism_metal_graph_verify_tree_tokens(
        handle: u64,
        token_ids: *const u32,
        positions: *const u32,
        tree_masks: *const u64,
        num_tokens: u32,
        base_pos: u32,
        out_argmaxes: *mut u32,
        out_logits: *mut f32,
    ) -> i32;
    fn prism_metal_graph_forward_token_sampled(
        model_handle: u64,
        token_id: u32,
        pos: u32,
        params: *const sampling::RawSampleParams,
        out_token: *mut u32,
        out_nan_flag: *mut u8,
    ) -> i32;
    fn prism_metal_graph_attach_qsa_layer(
        model_handle: u64,
        desc: *const crate::ffi::PrismQsaLayerDescRaw,
    ) -> i32;
    fn prism_metal_graph_forward_batch_tokens(
        handle: u64,
        token_ids: *const u32,
        positions: *const u32,
        kv_slots: *const u32,
        num_tokens: u32,
        ple_tok_batch_opt: *const f32,
        sample_params_opt: *const crate::ffi::PrismSampleParamsRaw,
        out_logits_opt: *mut f32,
        out_tokens: *mut u32,
    ) -> i32;
    fn prism_metal_graph_attach_ple_table(
        handle: u64,
        table_bytes: *const u8,
        table_byte_len: usize,
        num_rows: u32,
        ggml_type: u32,
        embed_scale: f32,
    ) -> i32;
    fn prism_metal_graph_attach_embed_ggml(
        handle: u64,
        raw_table: *const u8,
        raw_bytes: usize,
        ggml_type: u32,
        reuse_lm_head: u32,
    ) -> i32;
}

type GpuGraphCreateFn = unsafe extern "C" fn(
    cfg: *const RawModelConfig,
    embed_tokens: *const f32,
    final_norm: *const f32,
    lm_head_w: *const u8,
    lm_head_s: *const f32,
    lm_head_quant_mode: u32,
    layers: *const RawLayerDesc,
) -> u64;
type GpuGraphAttachPleFn = unsafe extern "C" fn(
    model_handle: u64,
    model_proj_w: *const u8,
    model_proj_s: *const f32,
    model_proj_w4: u32,
    proj_norm: *const f32,
) -> i32;
type GpuGraphAttachQwen4Fn = unsafe extern "C" fn(
    model_handle: u64,
    final_hc_norm: *const f32,
    final_hc_down: *const f32,
    final_hc_up: *const f32,
    q4_layers: *const RawQwen4LayerDesc,
    ple_layer_idx: i32,
    ple_embed_dim: u32,
    ple_conv_kernel: u32,
    ple_conv_dilation: u32,
    ple_key_w: *const u8,
    ple_key_s: *const f32,
    ple_key_w4: u32,
    ple_val_w: *const u8,
    ple_val_s: *const f32,
    ple_val_w4: u32,
    ple_norm_key: *const f32,
    ple_norm_query: *const f32,
    ple_norm_conv: *const f32,
    ple_conv_w: *const f32,
) -> i32;
type GpuGraphForwardTokenFn = unsafe extern "C" fn(
    model_handle: u64,
    token_id: u32,
    pos: u32,
    out_logits: *mut f32,
    out_argmax: *mut u32,
) -> i32;
type GpuGraphPrefillTokensFn = unsafe extern "C" fn(
    model_handle: u64,
    token_ids: *const u32,
    num_tokens: u32,
    start_pos: u32,
    out_last_logits: *mut f32,
    out_last_argmax: *mut u32,
) -> i32;
type GpuGraphPrefillLastHiddenFn = unsafe extern "C" fn(
    model_handle: u64,
    token_ids: *const u32,
    num_tokens: u32,
    start_pos: u32,
    out_last_hidden: *mut f32,
) -> i32;
type GpuGraphPrefillRerankBatchFn = unsafe extern "C" fn(
    model_handle: u64,
    prefix_ids: *const u32,
    prefix_len: u32,
    prefix_cached_len: u32,
    doc_token_ids: *const u32,
    doc_offsets: *const u32,
    num_docs: u32,
    out_last_hiddens: *mut f32,
) -> i32;

#[repr(C)]
struct PrismGpuGraphVTableRaw {
    abi_version: u32,
    reserved: u32,
    create: Option<GpuGraphCreateFn>,
    destroy: Option<unsafe extern "C" fn(model_handle: u64)>,
    attach_ple: Option<GpuGraphAttachPleFn>,
    set_ple_tok: Option<unsafe extern "C" fn(model_handle: u64, ple_tok_scaled: *const f32) -> i32>,
    attach_qwen4: Option<GpuGraphAttachQwen4Fn>,
    set_qwen4_ple_embed:
        Option<unsafe extern "C" fn(model_handle: u64, ple_embed: *const f32) -> i32>,
    reset_kv: Option<unsafe extern "C" fn(model_handle: u64, secure_zero: i32)>,
    forward_token: Option<GpuGraphForwardTokenFn>,
    prefill_tokens: Option<GpuGraphPrefillTokensFn>,
    prefill_last_hidden: Option<GpuGraphPrefillLastHiddenFn>,
    prefill_rerank_batch: Option<GpuGraphPrefillRerankBatchFn>,
}

unsafe extern "C" fn external_moe_fetch_trampoline(
    user_ctx: *mut c_void,
    layer_idx: u32,
    expert_ids: *const u32,
    num_experts: u32,
    out_slices: *mut PrismExternalExpertSliceRaw,
) -> c_int {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), ()> {
        if user_ctx.is_null() {
            return Err(());
        }
        let count = num_experts as usize;
        if count == 0 {
            return Ok(());
        }
        if expert_ids.is_null() || out_slices.is_null() {
            return Err(());
        }
        // SAFETY: `user_ctx` points to a heap-allocated `ExternalMoeContext` valid until provider replacement or graph drop.
        let ctx = unsafe { &*user_ctx.cast::<ExternalMoeContext>() };
        // SAFETY: Caller passes valid `expert_ids[..count]`.
        let ids = unsafe { std::slice::from_raw_parts(expert_ids, count) };
        let batch = ctx.provider.fetch_experts(layer_idx as usize, ids).map_err(|_| ())?;
        if batch.len() != count {
            return Err(());
        }
        let mut active = ctx.active_batch.lock().map_err(|_| ())?;
        *active = Some(batch);
        let Some(stored) = active.as_ref() else {
            return Err(());
        };
        // SAFETY: Caller passes valid writable `out_slices[..count]`.
        let out = unsafe { std::slice::from_raw_parts_mut(out_slices, count) };
        for (i, dst) in out.iter_mut().enumerate() {
            let Some(slice) = stored.slice(i) else {
                *active = None;
                return Err(());
            };
            *dst = PrismExternalExpertSliceRaw {
                gate_ptr: slice.gate_bytes.as_ptr(),
                gate_bytes: slice.gate_bytes.len(),
                gate_ggml_type: slice.gate_kind.ggml_type_id(),
                up_ptr: slice.up.map_or(ptr::null(), |(u, _)| u.as_ptr()),
                up_bytes: slice.up.map_or(0, |(u, _)| u.len()),
                up_ggml_type: slice.up.map_or(0, |(_, k)| k.ggml_type_id()),
                down_ptr: slice.down_bytes.as_ptr(),
                down_bytes: slice.down_bytes.len(),
                down_ggml_type: slice.down_kind.ggml_type_id(),
            };
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

unsafe extern "C" fn external_moe_release_trampoline(user_ctx: *mut c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if user_ctx.is_null() {
            return;
        }
        // SAFETY: `user_ctx` points to a heap-allocated `ExternalMoeContext` kept alive until stream sync completes.
        let ctx = unsafe { &*user_ctx.cast::<ExternalMoeContext>() };
        if let Ok(mut active) = ctx.active_batch.lock() {
            *active = None;
        }
    }));
}

unsafe extern "C" fn external_moe_prefetch_async_trampoline(
    user_ctx: *mut c_void,
    layer_idx: u32,
    expert_ids: *const u32,
    num_experts: u32,
    is_speculative: u32,
) -> c_int {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), ()> {
        if user_ctx.is_null() {
            return Err(());
        }
        let count = num_experts as usize;
        if count == 0 {
            return Ok(());
        }
        if expert_ids.is_null() {
            return Err(());
        }
        // SAFETY: `user_ctx` points to a heap-allocated `ExternalMoeContext` valid until provider replacement or graph drop.
        let ctx = unsafe { &*user_ctx.cast::<ExternalMoeContext>() };
        // SAFETY: Caller passes valid `expert_ids[..count]`.
        let ids = unsafe { std::slice::from_raw_parts(expert_ids, count) };
        ctx.provider
            .prefetch_experts_async(layer_idx as usize, ids, is_speculative != 0);
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Input batch descriptor for [`MetalCausalGraph::forward_batch_tokens`].
#[derive(Debug, Clone, Copy)]
pub struct BatchDecodeInput<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub kv_slots: &'a [u32],
    pub ple_tok_batch: Option<&'a [f32]>,
    pub sample_params: Option<&'a [MetalSampleParams<'a>]>,
}

/// Persistent Full-GPU Decoder handle (Apple Metal UMA, CUDA/ROCm plugin, or Vulkan Full-Graph).
pub struct MetalCausalGraph {
    handle: u64,
    vocab_size: usize,
    hidden_size: usize,
    max_seq_len: usize,
    num_layers: usize,
    group_size: usize,
    ple_dim: usize,
    qwen4_hc_count: usize,
    qwen4_hc_lowrank: usize,
    has_gdn: bool,
    has_sliding_window: bool,
    kv_cache_dtype: u32,
    kv_slot_count: u32,
    qwen4_attached: AtomicBool,
    has_gpu_ple_table: AtomicBool,
    has_gpu_embed_ggml: AtomicBool,
    qwen4_ple_embed_dim: AtomicUsize,
    qwen4_ple_total_embed_dim: AtomicUsize,
    plugin: Option<(Option<Arc<LoadedHalVTable>>, *const PrismGpuGraphVTableRaw)>,
    external_moe_ctx: Mutex<Option<Box<ExternalMoeContext>>>,
}

// SAFETY: Internal C/CUDA implementation synchronizes all GPU command execution with a mutex.
unsafe impl Send for MetalCausalGraph {}
unsafe impl Sync for MetalCausalGraph {}

pub(super) fn build_raw_model_config(
    cfg: &MetalGraphConfig<'_>,
    lm_head: Option<MetalWeightRef<'_>>,
) -> RawModelConfig {
    let (rope_inv_freq_len, rope_attn_factor, rope_inv_freq_global, rope_inv_freq_local) =
        ext::build_rope_raw_fields(cfg);
    RawModelConfig {
        vocab_size: cfg.vocab_size as u32,
        hidden_size: cfg.hidden_size as u32,
        intermediate_size: cfg.intermediate_size as u32,
        num_layers: cfg.num_layers as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        max_seq_len: cfg.max_seq_len as u32,
        group_size: cfg.group_size as u32,
        wht_block_size: cfg.wht_block_size as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        rope_theta: cfg.rope_theta,
        quant_mode: cfg.quant_mode,
        partial_rotary_dim: cfg.partial_rotary_dim,
        attn_output_gate: cfg.attn_output_gate,
        act_kind: cfg.act_kind,
        attn_logit_softcap: cfg.attn_logit_softcap,
        final_logit_softcap: cfg.final_logit_softcap,
        gdn_conv_kernel: cfg.gdn_conv_kernel,
        gdn_num_k_heads: cfg.gdn_num_k_heads,
        gdn_k_head_dim: cfg.gdn_k_head_dim,
        gdn_num_v_heads: cfg.gdn_num_v_heads,
        gdn_v_head_dim: cfg.gdn_v_head_dim,
        embed_scale: cfg.embed_scale,
        attn_flags: cfg.attn_flags,
        moe_num_experts: cfg.moe_num_experts,
        moe_top_k: cfg.moe_top_k,
        moe_inter_dim: cfg.moe_inter_dim,
        ple_dim: cfg.ple_dim,
        qwen4_hc_count: cfg.qwen4_hc_count,
        qwen4_hc_lowrank: cfg.qwen4_hc_lowrank,
        lm_head_ggml_type: lm_head.map_or(0, MetalWeightRef::ggml_type_id),
        moe_mode: cfg.moe_mode,
        swiglu_limit: cfg.swiglu_limit,
        rope_inv_freq_len,
        rope_attn_factor,
        rope_inv_freq_global,
        rope_inv_freq_local,
        kv_cache_dtype: cfg.kv_cache_dtype,
        kv_slot_count: cfg.kv_slot_count,
    }
}

impl MetalCausalGraph {
    /// Creates a Full-GPU resident decoder using the active `HalDevice` backend
    /// (CUDA/ROCm/Vulkan plugin graph vtable on Windows/Linux, built-in Vulkan C11 graph,
    /// or built-in Metal on macOS).
    pub fn create_for_device(
        device: &HalDevice,
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
    ) -> Result<Self, HalError> {
        Self::create_for_device_inner(device, cfg, embed_tokens, final_norm, lm_head, layers, None)
    }

    /// Creates a Full-GPU or hybrid External-Tiered/NVMe decoder with per-layer Phase 2C extensions
    /// (`attn_sinks`, explicit/full-vector QK-Norm lengths, router/expert biases, interleaved rows,
    /// and `moe_external_tiered`).
    pub fn create_for_device_with_ext(
        device: &HalDevice,
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
        layer_exts: &[MetalLayerPhase2cExt<'_>],
    ) -> Result<Self, HalError> {
        Self::create_for_device_inner(
            device,
            cfg,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            Some(layer_exts),
        )
    }

    fn create_for_device_inner(
        device: &HalDevice,
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
        layer_exts: Option<&[MetalLayerPhase2cExt<'_>]>,
    ) -> Result<Self, HalError> {
        let resolved_vt = device
            .graph_vtable_handle()
            .map(|(lib_arc, raw_vt_ptr)| (Some(lib_arc), raw_vt_ptr))
            .or_else(|| {
                (device.backend() == crate::AccelBackend::Vulkan)
                    .then(crate::vulkan::builtin_vulkan_graph_vtable_ptr)
                    .flatten()
                    .map(|raw_vt_ptr| (None, raw_vt_ptr))
            });
        let requires_external_moe = layer_exts.is_some_and(|exts| exts.iter().any(|e| e.moe_external_tiered));
        if requires_external_moe {
            let has_provider_sym = match resolved_vt.as_ref() {
                Some((lib_opt, _)) => lib_opt.as_ref().is_some_and(|lib| {
                    lib.graph_set_external_moe_provider_v2_fn.is_some()
                        || lib.graph_set_external_moe_provider_fn.is_some()
                }),
                None => cfg!(target_os = "macos") && device.backend() == crate::AccelBackend::Metal,
            };
            if !has_provider_sym {
                return Err(HalError::Unavailable(
                    "external tiered MoE requires CUDA plugin with prism_cuda_graph_set_external_moe_provider or native macOS Metal"
                        .to_owned(),
                ));
            }
        }
        if let Some((lib_arc_opt, raw_vt_ptr)) = resolved_vt {
            validate_graph_inputs_inner(&cfg, embed_tokens, final_norm, lm_head, layers, layer_exts)?;
            let deferred_ggml_embed =
                embed_tokens.is_empty() && (cfg.attn_flags & METAL_ATTN_FLAG_GGML_EMBED_TABLE) != 0;
            if deferred_ggml_embed
                && !lib_arc_opt
                    .as_ref()
                    .is_some_and(|lib| lib.graph_attach_embed_ggml_fn.is_some())
            {
                return Err(HalError::Unavailable(
                    "direct GGML embedding lookup requires plugin export of prism_cuda_graph_attach_embed_ggml"
                        .to_owned(),
                ));
            }
            let effective_kv_slots = if cfg.kv_slot_count <= 1 {
                1
            } else {
                let supports_slots = lib_arc_opt.as_ref().is_some_and(|lib| {
                    lib.graph_select_kv_slot_fn.is_some() && lib.graph_reset_kv_slot_fn.is_some()
                });
                if !supports_slots {
                    return Err(HalError::Unavailable(
                        "multi-slot KV pooling requires plugin export of select_kv_slot and reset_kv_slot"
                            .to_owned(),
                    ));
                }
                cfg.kv_slot_count
            };
            let vt_ptr = raw_vt_ptr.cast::<PrismGpuGraphVTableRaw>();
            let create_fn = unsafe {
                let vt = vt_ptr
                    .as_ref()
                    .ok_or_else(|| HalError::Unavailable("null plugin graph vtable".to_owned()))?;
                if vt.abi_version != crate::ffi::PRISM_HAL_ABI_VERSION {
                    return Err(HalError::Unavailable(format!(
                        "plugin graph ABI mismatch: {}",
                        vt.abi_version
                    )));
                }
                vt.create
                    .ok_or_else(|| HalError::Unavailable("plugin graph create missing".to_owned()))?
            };
            let has_gdn = layers
                .iter()
                .any(|l| matches!(l.kind, MetalLayerKindRef::LinearAttention(_)));
            let has_sliding_window = layers.iter().any(|l| {
                matches!(
                    l.kind,
                    MetalLayerKindRef::FullAttention { sliding_window, .. } if sliding_window > 0
                )
            });
            let raw_cfg = build_raw_model_config(&cfg, lm_head);
            let raw_layers: Vec<RawLayerDesc> = layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    build_raw_layer_desc_inner(
                        Some(&cfg),
                        l,
                        layer_exts.and_then(|s| s.get(idx)),
                    )
                })
                .collect();
            let (lm_w, lm_s, lm_q) = lm_head.map_or((ptr::null(), ptr::null(), 0), |w| {
                let (wp, sp, _) = w.raw_parts();
                (wp, sp, w.quant_mode())
            });
            let embed_ptr = if deferred_ggml_embed {
                ptr::null()
            } else {
                embed_tokens.as_ptr()
            };
            let handle = unsafe {
                create_fn(
                    &raw_cfg,
                    embed_ptr,
                    final_norm.as_ptr(),
                    lm_w,
                    lm_s,
                    lm_q,
                    raw_layers.as_ptr(),
                )
            };
            if handle == 0 {
                return Err(HalError::Unavailable(
                    "failed to create Full-GPU plugin CausalGraph".to_owned(),
                ));
            }
            return Ok(Self {
                handle,
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.hidden_size,
                max_seq_len: cfg.max_seq_len,
                num_layers: cfg.num_layers,
                group_size: cfg.group_size,
                ple_dim: cfg.ple_dim as usize,
                qwen4_hc_count: cfg.qwen4_hc_count as usize,
                qwen4_hc_lowrank: cfg.qwen4_hc_lowrank as usize,
                has_gdn,
                has_sliding_window,
                kv_cache_dtype: cfg.kv_cache_dtype,
                kv_slot_count: effective_kv_slots,
                qwen4_attached: AtomicBool::new(false),
                has_gpu_ple_table: AtomicBool::new(false),
                has_gpu_embed_ggml: AtomicBool::new(false),
                qwen4_ple_embed_dim: AtomicUsize::new(0),
                qwen4_ple_total_embed_dim: AtomicUsize::new(0),
                plugin: Some((lib_arc_opt, vt_ptr)),
                external_moe_ctx: Mutex::new(None),
            });
        }
        Self::create_with_optional_ext(cfg, embed_tokens, final_norm, lm_head, layers, layer_exts)
    }

    #[cfg(target_os = "macos")]
    pub fn create(
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
    ) -> Result<Self, HalError> {
        Self::create_with_optional_ext(cfg, embed_tokens, final_norm, lm_head, layers, None)
    }

    #[cfg(target_os = "macos")]
    fn create_with_optional_ext(
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
        layer_exts: Option<&[MetalLayerPhase2cExt<'_>]>,
    ) -> Result<Self, HalError> {
        validate_graph_inputs_inner(&cfg, embed_tokens, final_norm, lm_head, layers, layer_exts)?;
        let has_gdn = layers
            .iter()
            .any(|l| matches!(l.kind, MetalLayerKindRef::LinearAttention(_)));
        let has_sliding_window = layers.iter().any(|l| {
            matches!(
                l.kind,
                MetalLayerKindRef::FullAttention { sliding_window, .. } if sliding_window > 0
            )
        });
        let raw_cfg = build_raw_model_config(&cfg, lm_head);
        let raw_layers: Vec<RawLayerDesc> = layers
            .iter()
            .enumerate()
            .map(|(idx, l)| {
                build_raw_layer_desc_inner(
                    Some(&cfg),
                    l,
                    layer_exts.and_then(|s| s.get(idx)),
                )
            })
            .collect();
        let (lm_w, lm_s, lm_q) = lm_head.map_or((ptr::null(), ptr::null(), 0), |w| {
            let (wp, sp, _) = w.raw_parts();
            (wp, sp, w.quant_mode())
        });
        let deferred_ggml_embed =
            embed_tokens.is_empty() && (cfg.attn_flags & METAL_ATTN_FLAG_GGML_EMBED_TABLE) != 0;
        let embed_ptr = if deferred_ggml_embed {
            ptr::null()
        } else {
            embed_tokens.as_ptr()
        };
        let handle = unsafe {
            prism_metal_graph_create(
                &raw_cfg,
                embed_ptr,
                final_norm.as_ptr(),
                lm_w,
                lm_s,
                lm_q,
                raw_layers.as_ptr(),
            )
        };
        if handle == 0 {
            return Err(HalError::Unavailable(
                "failed to create MetalCausalGraph on host".to_owned(),
            ));
        }
        Ok(Self {
            handle,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            max_seq_len: cfg.max_seq_len,
            num_layers: cfg.num_layers,
            group_size: cfg.group_size,
            ple_dim: cfg.ple_dim as usize,
            qwen4_hc_count: cfg.qwen4_hc_count as usize,
            qwen4_hc_lowrank: cfg.qwen4_hc_lowrank as usize,
            has_gdn,
            has_sliding_window,
            kv_cache_dtype: cfg.kv_cache_dtype,
            kv_slot_count: cfg.kv_slot_count.max(1),
            qwen4_attached: AtomicBool::new(false),
            has_gpu_ple_table: AtomicBool::new(false),
                has_gpu_embed_ggml: AtomicBool::new(false),
            qwen4_ple_embed_dim: AtomicUsize::new(0),
            qwen4_ple_total_embed_dim: AtomicUsize::new(0),
            plugin: None,
            external_moe_ctx: Mutex::new(None),
        })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn create(
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
    ) -> Result<Self, HalError> {
        Self::create_with_optional_ext(cfg, embed_tokens, final_norm, lm_head, layers, None)
    }

    #[cfg(not(target_os = "macos"))]
    fn create_with_optional_ext(
        cfg: MetalGraphConfig<'_>,
        embed_tokens: &[f32],
        final_norm: &[f32],
        lm_head: Option<MetalWeightRef<'_>>,
        layers: &[MetalGraphLayerRef<'_>],
        layer_exts: Option<&[MetalLayerPhase2cExt<'_>]>,
    ) -> Result<Self, HalError> {
        validate_graph_inputs_inner(&cfg, embed_tokens, final_norm, lm_head, layers, layer_exts)?;
        Err(HalError::Unavailable(
            "MetalCausalGraph requires macOS or a GPU plugin exporting prism_hal_graph_vtable"
                .to_owned(),
        ))
    }

    #[inline]
    fn plugin_vt(&self) -> Option<&PrismGpuGraphVTableRaw> {
        self.plugin.as_ref().and_then(|(_, p)| unsafe { p.as_ref() })
    }

    #[inline]
    fn has_recurrent_state(&self) -> bool {
        self.has_gdn
            || self.qwen4_hc_count > 0
            || self.qwen4_attached.load(Ordering::Acquire)
            || self.is_qsa_attached()
    }

    /// Returns `true` if any layer uses a sliding-window KV ring (`sliding_window > 0`).
    #[must_use]
    pub const fn has_sliding_window(&self) -> bool {
        self.has_sliding_window
    }

    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn kv_slot_count(&self) -> u32 {
        self.kv_slot_count
    }

    #[must_use]
    pub const fn kv_cache_dtype(&self) -> u32 {
        self.kv_cache_dtype
    }

    pub fn attach_ple(
        &self,
        model_proj: MetalWeightRef<'_>,
        proj_norm: &[f32],
    ) -> Result<(), HalError> {
        if self.ple_dim == 0 {
            return Err(HalError::InvalidArgument(
                "attach_ple requires ple_dim > 0".to_owned(),
            ));
        }
        let total_ple = self.num_layers.checked_mul(self.ple_dim).ok_or_else(|| {
            HalError::InvalidArgument("attach_ple num_layers * ple_dim overflow".to_owned())
        })?;
        model_proj.validate(total_ple, self.hidden_size, self.group_size, "ple_model_proj")?;
        if proj_norm.len() < self.ple_dim {
            return Err(HalError::InvalidArgument(
                "metal graph attach_ple proj_norm buffer too small".to_owned(),
            ));
        }
        let (pw, ps, _) = model_proj.raw_parts();
        let w4 = model_proj.slot_quant_code();
        if let Some(vt) = self.plugin_vt() {
            let f = vt
                .attach_ple
                .ok_or_else(|| HalError::Unavailable("plugin attach_ple missing".to_owned()))?;
            let rc = unsafe { f(self.handle, pw, ps, w4, proj_norm.as_ptr()) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("attach_ple failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_attach_ple(self.handle, pw, ps, w4, proj_norm.as_ptr())
            };
            if rc != 0 {
                return Err(HalError::KernelFailed("attach_ple failed".to_owned()));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (pw, ps, w4, proj_norm);
            Err(HalError::Unavailable("MetalCausalGraph requires macOS".to_owned()))
        }
    }

    pub fn set_ple_tok(&self, ple_tok_scaled: &[f32]) -> Result<(), HalError> {
        if self.ple_dim == 0 {
            return Err(HalError::InvalidArgument(
                "set_ple_tok requires ple_dim > 0".to_owned(),
            ));
        }
        let needed = self.num_layers.checked_mul(self.ple_dim).ok_or_else(|| {
            HalError::InvalidArgument("set_ple_tok num_layers * ple_dim overflow".to_owned())
        })?;
        if ple_tok_scaled.len() < needed {
            return Err(HalError::InvalidArgument(
                "metal graph set_ple_tok buffer too small".to_owned(),
            ));
        }
        if let Some(vt) = self.plugin_vt() {
            let f = vt
                .set_ple_tok
                .ok_or_else(|| HalError::Unavailable("plugin set_ple_tok missing".to_owned()))?;
            let rc = unsafe { f(self.handle, ple_tok_scaled.as_ptr()) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("set_ple_tok failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe { prism_metal_graph_set_ple_tok(self.handle, ple_tok_scaled.as_ptr()) };
            if rc != 0 {
                return Err(HalError::KernelFailed("set_ple_tok failed".to_owned()));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = ple_tok_scaled;
            Err(HalError::Unavailable("MetalCausalGraph requires macOS".to_owned()))
        }
    }

    /// Returns `true` when a GPU-resident PLE lookup table has been attached via [`Self::attach_ple_table`].
    #[must_use]
    pub fn has_gpu_ple_table(&self) -> bool {
        self.has_gpu_ple_table.load(Ordering::Acquire)
    }

    /// Attaches a GPU-resident side lookup table (`[num_rows, num_layers * ple_dim]` raw bytes)
    /// for on-GPU dequantization & scaling (`embed_scale`) across B=1, async, prefill, and B>1
    /// batch decode. Returns `Ok(true)` when attached on GPU, `Ok(false)` when unsupported or
    /// memory headroom is insufficient (caller keeps host fallback), or `Err` on invalid inputs /
    /// fatal runtime failure.
    pub fn attach_ple_table(
        &self,
        table_bytes: &[u8],
        num_rows: usize,
        ggml_type: u32,
        embed_scale: f32,
    ) -> Result<bool, HalError> {
        if self.ple_dim == 0 {
            return Err(HalError::InvalidArgument(
                "attach_ple_table requires ple_dim > 0".to_owned(),
            ));
        }
        if num_rows == 0 || table_bytes.is_empty() || !embed_scale.is_finite() {
            return Err(HalError::InvalidArgument(
                "attach_ple_table requires num_rows > 0, non-empty table_bytes, and finite embed_scale"
                    .to_owned(),
            ));
        }
        let num_rows_u32 = u32::try_from(num_rows).map_err(|_| {
            HalError::InvalidArgument("attach_ple_table num_rows exceeds u32::MAX".to_owned())
        })?;
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_attach_ple_table_fn)
            else {
                return Ok(false);
            };
            // SAFETY: Valid plugin graph handle and non-empty `table_bytes` slice.
            let rc = unsafe {
                f(
                    self.handle,
                    table_bytes.as_ptr(),
                    table_bytes.len(),
                    num_rows_u32,
                    ggml_type,
                    embed_scale,
                )
            };
            if rc == 0 {
                self.has_gpu_ple_table.store(true, Ordering::Release);
                return Ok(true);
            }
            if rc == -2 {
                return Ok(false);
            }
            return Err(HalError::KernelFailed(format!(
                "plugin graph_attach_ple_table returned {rc}"
            )));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle and non-empty `table_bytes` slice.
            let rc = unsafe {
                prism_metal_graph_attach_ple_table(
                    self.handle,
                    table_bytes.as_ptr(),
                    table_bytes.len(),
                    num_rows_u32,
                    ggml_type,
                    embed_scale,
                )
            };
            if rc == 0 {
                self.has_gpu_ple_table.store(true, Ordering::Release);
                Ok(true)
            } else if rc == -2 {
                Ok(false)
            } else {
                Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_attach_ple_table returned {rc}"
                )))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (num_rows_u32, ggml_type, embed_scale);
            Ok(false)
        }
    }

    /// Returns `true` once a GPU-resident GGML embedding table has been attached via
    /// [`Self::attach_embed_ggml`].
    #[must_use]
    pub fn has_gpu_embed_ggml(&self) -> bool {
        self.has_gpu_embed_ggml.load(Ordering::Acquire)
    }

    /// Attaches a GPU-resident raw GGML embedding table (`[vocab_size, hidden_size]`), or reuses
    /// the already-uploaded VRAM `lm_head` GGML buffer when `reuse_lm_head` is `true` (zero extra VRAM).
    ///
    /// Returns `Ok(true)` when attached on GPU, `Ok(false)` when unsupported by the active backend
    /// or older ABI 210 plugin, or `Err` on invalid inputs / fatal runtime error.
    pub fn attach_embed_ggml(
        &self,
        raw_table: Option<&[u8]>,
        ggml_type: u32,
        reuse_lm_head: bool,
    ) -> Result<bool, HalError> {
        let (raw_ptr, raw_len) = match raw_table {
            Some(bytes) if !bytes.is_empty() => (bytes.as_ptr(), bytes.len()),
            _ if reuse_lm_head => (ptr::null(), 0usize),
            _ => {
                return Err(HalError::InvalidArgument(
                    "attach_embed_ggml requires non-empty raw_table when reuse_lm_head is false"
                        .to_owned(),
                ));
            }
        };
        let reuse_u32 = u32::from(reuse_lm_head);
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_attach_embed_ggml_fn)
            else {
                return Ok(false);
            };
            // SAFETY: Valid plugin graph handle; `raw_ptr` is either NULL (when `reuse_lm_head`)
            // or points to a live slice of length `raw_len`.
            let rc = unsafe { f(self.handle, raw_ptr, raw_len, ggml_type, reuse_u32) };
            if rc == 0 {
                self.has_gpu_embed_ggml.store(true, Ordering::Release);
                return Ok(true);
            }
            if rc == -2 {
                return Ok(false);
            }
            return Err(HalError::KernelFailed(format!(
                "plugin graph_attach_embed_ggml returned {rc}"
            )));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle; `raw_ptr` is NULL only when `reuse_lm_head != 0`.
            let rc = unsafe {
                prism_metal_graph_attach_embed_ggml(
                    self.handle,
                    raw_ptr,
                    raw_len,
                    ggml_type,
                    reuse_u32,
                )
            };
            if rc == 0 {
                self.has_gpu_embed_ggml.store(true, Ordering::Release);
                Ok(true)
            } else if rc == -2 {
                Ok(false)
            } else {
                Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_attach_embed_ggml returned {rc}"
                )))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (raw_ptr, raw_len, ggml_type, reuse_u32);
            Ok(false)
        }
    }

    pub fn attach_qwen4(
        &self,
        final_hc_norm: &[f32],
        final_hc_down: &[f32],
        final_hc_up: &[f32],
        layers: &[MetalQwen4LayerRef<'_>],
        ple: Option<MetalQwen4PleRef<'_>>,
    ) -> Result<(), HalError> {
        if self.qwen4_hc_count == 0
            || self.qwen4_hc_lowrank == 0
            || self.qwen4_hc_lowrank > MAX_QWEN4_HC_LOWRANK
            || layers.len() != self.num_layers
        {
            return Err(HalError::InvalidArgument(
                "metal graph attach_qwen4 invalid config or layer count".to_owned(),
            ));
        }
        let hc = self.qwen4_hc_count;
        let lr = self.qwen4_hc_lowrank;
        let hc_h = hc.checked_mul(self.hidden_size).ok_or_else(|| {
            HalError::InvalidArgument("attach_qwen4 hc_count * hidden_size overflow".to_owned())
        })?;
        let lr_hc_h = lr.checked_mul(hc_h).ok_or_else(|| {
            HalError::InvalidArgument("attach_qwen4 lowrank * hc * hidden_size overflow".to_owned())
        })?;
        let hc_hc_h = hc.checked_mul(hc_h).ok_or_else(|| {
            HalError::InvalidArgument("attach_qwen4 hc^2 * hidden_size overflow".to_owned())
        })?;
        if final_hc_norm.len() < hc_h
            || final_hc_down.len() < lr_hc_h
            || final_hc_up.len() < lr_hc_h
        {
            return Err(HalError::InvalidArgument(
                "metal graph attach_qwen4 final_hc buffer too small".to_owned(),
            ));
        }
        for l in layers {
            if l.attn_hc_norm.len() < hc_h
                || l.attn_hc_down.len() < lr_hc_h
                || l.attn_hc_up.len() < lr_hc_h
                || l.attn_hc_inject.len() < hc_hc_h
                || l.mlp_hc_norm.len() < hc_h
                || l.mlp_hc_down.len() < lr_hc_h
                || l.mlp_hc_up.len() < lr_hc_h
                || l.mlp_hc_inject.len() < hc_hc_h
                || l.shared_expert_gate.is_some_and(|g| g.len() < self.hidden_size)
            {
                return Err(HalError::InvalidArgument(
                    "metal graph attach_qwen4 layer buffer too small".to_owned(),
                ));
            }
        }
        let ple_ed_usize = if let Some(p) = ple {
            if p.layer_idx >= self.num_layers
                || p.embed_dim == 0
                || p.conv_kernel == 0
                || (p.conv_kernel > 1 && p.conv_dilation == 0)
            {
                return Err(HalError::InvalidArgument(
                    "metal graph attach_qwen4 invalid PLE config".to_owned(),
                ));
            }
            p.key_proj.validate(hc_h, p.embed_dim, self.group_size, "qwen4_ple_key_proj")?;
            p.value_proj.validate(
                self.hidden_size,
                p.embed_dim,
                self.group_size,
                "qwen4_ple_value_proj",
            )?;
            let conv_len = hc_h.checked_mul(p.conv_kernel).ok_or_else(|| {
                HalError::InvalidArgument("attach_qwen4 ple conv1d_weight overflow".to_owned())
            })?;
            if p.norm_key.len() < hc_h
                || p.norm_query.len() < hc_h
                || p.norm_conv.len() < hc_h
                || p.conv1d_weight.len() < conv_len
            {
                return Err(HalError::InvalidArgument(
                    "metal graph attach_qwen4 PLE buffer too small".to_owned(),
                ));
            }
            p.embed_dim
        } else {
            0
        };
        let raw_layers: Vec<RawQwen4LayerDesc> = layers
            .iter()
            .map(|l| RawQwen4LayerDesc {
                attn_hc_norm: l.attn_hc_norm.as_ptr(),
                attn_hc_down: l.attn_hc_down.as_ptr(),
                attn_hc_up: l.attn_hc_up.as_ptr(),
                attn_hc_inject: l.attn_hc_inject.as_ptr(),
                mlp_hc_norm: l.mlp_hc_norm.as_ptr(),
                mlp_hc_down: l.mlp_hc_down.as_ptr(),
                mlp_hc_up: l.mlp_hc_up.as_ptr(),
                mlp_hc_inject: l.mlp_hc_inject.as_ptr(),
                shared_expert_gate: l.shared_expert_gate.map_or(ptr::null(), <[f32]>::as_ptr),
            })
            .collect();
        let (
            ple_idx,
            ple_ed,
            ple_ck,
            ple_cd,
            kw,
            ks,
            kw4,
            vw,
            vs,
            vw4,
            nk,
            nq,
            nc,
            cw,
        ) = if let Some(p) = ple {
            let kw4 = qwen4_ple_proj_is_w4(p.key_proj, "key_proj")?;
            let vw4 = qwen4_ple_proj_is_w4(p.value_proj, "value_proj")?;
            let (kw, ks, _) = p.key_proj.raw_parts();
            let (vw, vs, _) = p.value_proj.raw_parts();
            (
                p.layer_idx as i32,
                p.embed_dim as u32,
                p.conv_kernel as u32,
                p.conv_dilation as u32,
                kw,
                ks,
                kw4,
                vw,
                vs,
                vw4,
                p.norm_key.as_ptr(),
                p.norm_query.as_ptr(),
                p.norm_conv.as_ptr(),
                p.conv1d_weight.as_ptr(),
            )
        } else {
            (
                -1,
                0,
                0,
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
            )
        };
        if let Some(vt) = self.plugin_vt() {
            let f = vt
                .attach_qwen4
                .ok_or_else(|| HalError::Unavailable("plugin attach_qwen4 missing".to_owned()))?;
            let rc = unsafe {
                f(
                    self.handle,
                    final_hc_norm.as_ptr(),
                    final_hc_down.as_ptr(),
                    final_hc_up.as_ptr(),
                    raw_layers.as_ptr(),
                    ple_idx,
                    ple_ed,
                    ple_ck,
                    ple_cd,
                    kw,
                    ks,
                    kw4,
                    vw,
                    vs,
                    vw4,
                    nk,
                    nq,
                    nc,
                    cw,
                )
            };
            return if rc == 0 {
                self.qwen4_attached.store(true, Ordering::Release);
                self.qwen4_ple_embed_dim
                    .store(ple_ed_usize, Ordering::Release);
                self.qwen4_ple_total_embed_dim
                    .store(ple_ed_usize, Ordering::Release);
                Ok(())
            } else {
                Err(HalError::KernelFailed("attach_qwen4 failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_attach_qwen4(
                    self.handle,
                    final_hc_norm.as_ptr(),
                    final_hc_down.as_ptr(),
                    final_hc_up.as_ptr(),
                    raw_layers.as_ptr(),
                    ple_idx,
                    ple_ed,
                    ple_ck,
                    ple_cd,
                    kw,
                    ks,
                    kw4,
                    vw,
                    vs,
                    vw4,
                    nk,
                    nq,
                    nc,
                    cw,
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed("attach_qwen4 failed".to_owned()));
            }
            self.qwen4_attached.store(true, Ordering::Release);
            self.qwen4_ple_embed_dim
                .store(ple_ed_usize, Ordering::Release);
            self.qwen4_ple_total_embed_dim
                .store(ple_ed_usize, Ordering::Release);
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                final_hc_norm,
                final_hc_down,
                final_hc_up,
                raw_layers,
                ple_idx,
                ple_ed,
                ple_ck,
                ple_cd,
                kw,
                ks,
                kw4,
                vw,
                vs,
                vw4,
                nk,
                nq,
                nc,
                cw,
            );
            Err(HalError::Unavailable(
                "MetalCausalGraph requires macOS".to_owned(),
            ))
        }
    }

    /// Attaches an additional Qwen4 Per-Layer Embedding (PLE) layer beyond the first one
    /// so multi-PLE Qwen4 models never drop PLE layers `1..N` on GPU.
    pub fn attach_qwen4_extra_ple(&self, p: MetalQwen4PleRef<'_>) -> Result<(), HalError> {
        if !self.qwen4_attached.load(Ordering::Acquire) {
            return Err(HalError::InvalidArgument(
                "attach_qwen4_extra_ple requires attach_qwen4 first".to_owned(),
            ));
        }
        let hc_h = self
            .qwen4_hc_count
            .checked_mul(self.hidden_size)
            .ok_or_else(|| HalError::InvalidArgument("attach_qwen4_extra_ple overflow".to_owned()))?;
        if p.layer_idx >= self.num_layers
            || p.embed_dim == 0
            || p.conv_kernel == 0
            || (p.conv_kernel > 1 && p.conv_dilation == 0)
        {
            return Err(HalError::InvalidArgument(
                "attach_qwen4_extra_ple invalid PLE config".to_owned(),
            ));
        }
        p.key_proj
            .validate(hc_h, p.embed_dim, self.group_size, "qwen4_ple_key_proj")?;
        p.value_proj.validate(
            self.hidden_size,
            p.embed_dim,
            self.group_size,
            "qwen4_ple_value_proj",
        )?;
        let conv_len = hc_h
            .checked_mul(p.conv_kernel)
            .ok_or_else(|| HalError::InvalidArgument("attach_qwen4_extra_ple conv overflow".to_owned()))?;
        if p.norm_key.len() < hc_h
            || p.norm_query.len() < hc_h
            || p.norm_conv.len() < hc_h
            || p.conv1d_weight.len() < conv_len
        {
            return Err(HalError::InvalidArgument(
                "attach_qwen4_extra_ple buffer too small".to_owned(),
            ));
        }
        let _kw4 = qwen4_ple_proj_is_w4(p.key_proj, "key_proj")?;
        let _vw4 = qwen4_ple_proj_is_w4(p.value_proj, "value_proj")?;
        #[cfg(target_os = "macos")]
        if self.plugin.is_none() {
            let (kw, ks, _) = p.key_proj.raw_parts();
            let (vw, vs, _) = p.value_proj.raw_parts();
            let rc = unsafe {
                prism_metal_graph_add_qwen4_ple_layer(
                    self.handle,
                    p.layer_idx as i32,
                    p.embed_dim as u32,
                    p.conv_kernel as u32,
                    p.conv_dilation as u32,
                    kw,
                    ks,
                    _kw4,
                    vw,
                    vs,
                    _vw4,
                    p.norm_key.as_ptr(),
                    p.norm_query.as_ptr(),
                    p.norm_conv.as_ptr(),
                    p.conv1d_weight.as_ptr(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(
                    "prism_metal_graph_add_qwen4_ple_layer failed".to_owned(),
                ));
            }
            let prev = self.qwen4_ple_embed_dim.load(Ordering::Acquire);
            if p.embed_dim > prev {
                self.qwen4_ple_embed_dim.store(p.embed_dim, Ordering::Release);
            }
            self.qwen4_ple_total_embed_dim
                .fetch_add(p.embed_dim, Ordering::AcqRel);
            return Ok(());
        }
        Err(HalError::Unavailable(
            "multi-layer Qwen4 GPU PLE not supported by plugin".to_owned(),
        ))
    }

    pub fn set_qwen4_ple_embed(&self, ple_embed: &[f32]) -> Result<(), HalError> {
        let ed = self.qwen4_ple_embed_dim.load(Ordering::Acquire);
        if ed == 0 || ple_embed.len() < ed {
            return Err(HalError::InvalidArgument(
                "metal graph set_qwen4_ple_embed PLE not attached or buffer too small".to_owned(),
            ));
        }
        if let Some(vt) = self.plugin_vt() {
            let f = vt.set_qwen4_ple_embed.ok_or_else(|| {
                HalError::Unavailable("plugin set_qwen4_ple_embed missing".to_owned())
            })?;
            let rc = unsafe { f(self.handle, ple_embed.as_ptr()) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed(
                    "set_qwen4_ple_embed failed".to_owned(),
                ))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_set_qwen4_ple_embed(self.handle, ple_embed.as_ptr())
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(
                    "set_qwen4_ple_embed failed".to_owned(),
                ));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = ple_embed;
            Err(HalError::Unavailable(
                "MetalCausalGraph requires macOS".to_owned(),
            ))
        }
    }

    /// Uploads a per-layer Qwen4 n-gram PLE embedding vector for `layer_idx` (supporting multi-PLE checkpoints).
    pub fn set_qwen4_ple_layer_embed(
        &self,
        layer_idx: usize,
        ple_embed: &[f32],
    ) -> Result<(), HalError> {
        if ple_embed.is_empty() || layer_idx >= self.num_layers {
            return Err(HalError::InvalidArgument(
                "set_qwen4_ple_layer_embed invalid layer_idx or empty buffer".to_owned(),
            ));
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            if let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_set_qwen4_ple_embed_for_layer_fn)
            {
                let ed = self.qwen4_ple_embed_dim.load(Ordering::Acquire);
                if ed == 0 || ple_embed.len() < ed {
                    return Err(HalError::InvalidArgument(
                        "set_qwen4_ple_layer_embed PLE not attached or buffer too small".to_owned(),
                    ));
                }
                // SAFETY: Valid plugin graph handle, checked `layer_idx < num_layers`, and `ple_embed.len() >= ed`.
                let rc = unsafe { f(self.handle, layer_idx as u32, ple_embed.as_ptr()) };
                return if rc == 0 {
                    Ok(())
                } else {
                    Err(HalError::KernelFailed(
                        "set_qwen4_ple_layer_embed failed".to_owned(),
                    ))
                };
            }
            if layer_idx > 0 {
                return Err(HalError::Unavailable(
                    "multi-layer Qwen4 PLE unsupported by plugin (missing prism_cuda_graph_set_qwen4_ple_embed_for_layer)"
                        .to_owned(),
                ));
            }
            return self.set_qwen4_ple_embed(ple_embed);
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_set_qwen4_ple_layer_embed(
                    self.handle,
                    layer_idx as i32,
                    ple_embed.as_ptr(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(
                    "set_qwen4_ple_layer_embed failed".to_owned(),
                ));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (layer_idx, ple_embed);
            Err(HalError::Unavailable(
                "MetalCausalGraph requires macOS".to_owned(),
            ))
        }
    }

    pub fn reset_kv(&self, secure_zero: bool) {
        if let Some(vt) = self.plugin_vt() {
            if let Some(f) = vt.reset_kv {
                unsafe { f(self.handle, i32::from(secure_zero)) };
            }
            return;
        }
        #[cfg(target_os = "macos")]
        unsafe {
            prism_metal_graph_reset_kv(self.handle, i32::from(secure_zero));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = secure_zero;
    }

    /// Selects the active KV cache slot `[0..kv_slot_count)` in O(1) without copying or clearing other slots.
    pub fn select_kv_slot(&self, slot_idx: u32) -> Result<(), HalError> {
        if slot_idx >= self.kv_slot_count {
            return Err(HalError::InvalidArgument(format!(
                "kv slot index {slot_idx} >= kv_slot_count {}",
                self.kv_slot_count
            )));
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            if let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_select_kv_slot_fn) {
                let rc = unsafe { f(self.handle, slot_idx) };
                return if rc == 0 {
                    Ok(())
                } else {
                    Err(HalError::KernelFailed("plugin select_kv_slot failed".to_owned()))
                };
            }
            return if slot_idx == 0 {
                Ok(())
            } else {
                Err(HalError::Unavailable(
                    "select_kv_slot symbol missing in plugin".to_owned(),
                ))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe { prism_metal_graph_select_kv_slot(self.handle, slot_idx) };
            if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("metal select_kv_slot failed".to_owned()))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable(
                "select_kv_slot not available on this backend".to_owned(),
            ))
        }
    }

    /// Resets only the specified KV cache slot `[0..kv_slot_count)` (zeroing GPU memory when `secure_zero` is `true`).
    pub fn reset_kv_slot(&self, slot_idx: u32, secure_zero: bool) -> Result<(), HalError> {
        if slot_idx >= self.kv_slot_count {
            return Err(HalError::InvalidArgument(format!(
                "kv slot index {slot_idx} >= kv_slot_count {}",
                self.kv_slot_count
            )));
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            if let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_reset_kv_slot_fn) {
                let rc = unsafe { f(self.handle, slot_idx, u32::from(secure_zero)) };
                return if rc == 0 {
                    Ok(())
                } else {
                    Err(HalError::KernelFailed("plugin reset_kv_slot failed".to_owned()))
                };
            }
            return if slot_idx == 0 {
                self.reset_kv(secure_zero);
                Ok(())
            } else {
                Err(HalError::Unavailable(
                    "reset_kv_slot symbol missing in plugin".to_owned(),
                ))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_reset_kv_slot(self.handle, slot_idx, u32::from(secure_zero))
            };
            if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("metal reset_kv_slot failed".to_owned()))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = secure_zero;
            Err(HalError::Unavailable(
                "reset_kv_slot not available on this backend".to_owned(),
            ))
        }
    }

    /// Runs a single token through ALL layers in 1 GPU stream/CommandBuffer.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, HalError> {
        if pos >= self.max_seq_len || (token_id as usize) >= self.vocab_size {
            return Err(HalError::InvalidArgument(
                "metal graph token_id or pos out of range".to_owned(),
            ));
        }
        if let Some(ref buf) = logits_out
            && buf.len() < self.vocab_size
        {
            return Err(HalError::InvalidArgument(
                "logits_out buffer too small".to_owned(),
            ));
        }
        let mut argmax = 0u32;
        let logits_ptr = logits_out.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr);
        if let Some(vt) = self.plugin_vt() {
            let f = vt
                .forward_token
                .ok_or_else(|| HalError::Unavailable("plugin forward_token missing".to_owned()))?;
            let rc = unsafe { f(self.handle, token_id, pos as u32, logits_ptr, &mut argmax) };
            return if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed(format!(
                    "plugin graph forward_token returned {rc}"
                )))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_forward_token(
                    self.handle,
                    token_id,
                    pos as u32,
                    logits_ptr,
                    &mut argmax,
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_forward_token returned {rc}"
                )));
            }
            Ok(argmax)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (token_id, logits_ptr, argmax);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Returns `true` if the active GPU backend supports single-CommandBuffer GPU-side fused sampling.
    #[must_use]
    pub fn supports_device_sampling(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt
                .as_ref()
                .is_some_and(|lib| lib.graph_forward_token_sampled_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Runs a single token forward pass followed immediately in the same `MTLCommandBuffer` /
    /// `MTLComputeCommandEncoder` by GPU-side fused sampling, returning only the sampled token ID
    /// and a NaN/empty-support flag without copying full-vocabulary logits back to host.
    pub fn forward_token_sampled(
        &self,
        token_id: u32,
        pos: usize,
        params: &MetalSampleParams<'_>,
    ) -> Result<SampledToken, HalError> {
        if let Some(f) = self
            .plugin
            .as_ref()
            .and_then(|(lib_opt, _)| lib_opt.as_ref())
            .and_then(|lib| lib.graph_forward_token_sampled_fn)
        {
            return self.forward_token_sampled_plugin(f, token_id, pos, params);
        }
        sampling::forward_token_sampled_impl(
            self.handle,
            self.max_seq_len,
            self.vocab_size,
            self.plugin.is_some(),
            token_id,
            pos,
            params,
        )
    }

    /// Runs batched prefill on GPU in chunks per single stream/CommandBuffer.
    pub fn prefill_tokens(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        last_logits_out: Option<&mut [f32]>,
    ) -> Result<u32, HalError> {
        if token_ids.is_empty()
            || start_pos
                .checked_add(token_ids.len())
                .is_none_or(|end| end > self.max_seq_len)
            || token_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
        {
            return Err(HalError::InvalidArgument(
                "metal graph prefill out of range".to_owned(),
            ));
        }
        if let Some(ref buf) = last_logits_out
            && buf.len() < self.vocab_size
        {
            return Err(HalError::InvalidArgument(
                "last_logits_out buffer too small".to_owned(),
            ));
        }
        let mut argmax = 0u32;
        let logits_ptr = last_logits_out.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr);
        if let Some(vt) = self.plugin_vt() {
            let f = vt
                .prefill_tokens
                .ok_or_else(|| HalError::Unavailable("plugin prefill_tokens missing".to_owned()))?;
            let rc = unsafe {
                f(
                    self.handle,
                    token_ids.as_ptr(),
                    token_ids.len() as u32,
                    start_pos as u32,
                    logits_ptr,
                    &mut argmax,
                )
            };
            return if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed(format!(
                    "plugin graph prefill_tokens returned {rc}"
                )))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_prefill_tokens(
                    self.handle,
                    token_ids.as_ptr(),
                    token_ids.len() as u32,
                    start_pos as u32,
                    logits_ptr,
                    &mut argmax,
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_prefill_tokens returned {rc}"
                )));
            }
            Ok(argmax)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (token_ids, logits_ptr, argmax);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Runs GPU prefill and writes the `final_norm` hidden vector of the last token into `out_hidden`.
    pub fn prefill_last_hidden(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        out_hidden: &mut [f32],
    ) -> Result<(), HalError> {
        if token_ids.is_empty()
            || start_pos
                .checked_add(token_ids.len())
                .is_none_or(|end| end > self.max_seq_len)
            || token_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
        {
            return Err(HalError::InvalidArgument(
                "metal graph prefill_last_hidden out of range".to_owned(),
            ));
        }
        if out_hidden.len() < self.hidden_size {
            return Err(HalError::InvalidArgument(
                "out_hidden buffer too small".to_owned(),
            ));
        }
        if let Some(vt) = self.plugin_vt() {
            let f = vt.prefill_last_hidden.ok_or_else(|| {
                HalError::Unavailable("plugin prefill_last_hidden missing".to_owned())
            })?;
            let rc = unsafe {
                f(
                    self.handle,
                    token_ids.as_ptr(),
                    token_ids.len() as u32,
                    start_pos as u32,
                    out_hidden.as_mut_ptr(),
                )
            };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed(format!(
                    "plugin graph prefill_last_hidden returned {rc}"
                )))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_prefill_last_hidden(
                    self.handle,
                    token_ids.as_ptr(),
                    token_ids.len() as u32,
                    start_pos as u32,
                    out_hidden.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_prefill_last_hidden returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (token_ids, start_pos, out_hidden);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Runs a single-stream batched Reranker forward: prefills `prefix_ids` once,
    /// then processes all concatenated document suffixes in one batched pass with
    /// block-diagonal causal attention, writing `num_docs * hidden_size` floats into `out_hiddens`.
    pub fn prefill_rerank_batch(
        &self,
        prefix_ids: &[u32],
        prefix_cached_len: usize,
        doc_token_ids: &[u32],
        doc_offsets: &[u32],
        out_hiddens: &mut [f32],
    ) -> Result<(), HalError> {
        let num_docs = doc_offsets.len().saturating_sub(1);
        let valid_offsets = doc_offsets.first() == Some(&0)
            && !doc_offsets.windows(2).any(|w| w[1] <= w[0])
            && doc_offsets
                .last()
                .is_some_and(|&end| (end as usize) <= doc_token_ids.len());
        if prefix_ids.is_empty()
            || prefix_cached_len > prefix_ids.len()
            || doc_token_ids.is_empty()
            || num_docs == 0
            || !valid_offsets
            || prefix_ids
                .len()
                .checked_add(doc_token_ids.len())
                .is_none_or(|tot| tot > self.max_seq_len)
            || prefix_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
            || doc_token_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
            || num_docs
                .checked_mul(self.hidden_size)
                .is_none_or(|need| out_hiddens.len() < need)
        {
            return Err(HalError::InvalidArgument(
                "metal graph prefill_rerank_batch invalid arguments".to_owned(),
            ));
        }
        if let Some(vt) = self.plugin_vt() {
            let f = vt.prefill_rerank_batch.ok_or_else(|| {
                HalError::Unavailable("plugin prefill_rerank_batch missing".to_owned())
            })?;
            let rc = unsafe {
                f(
                    self.handle,
                    prefix_ids.as_ptr(),
                    prefix_ids.len() as u32,
                    prefix_cached_len as u32,
                    doc_token_ids.as_ptr(),
                    doc_offsets.as_ptr(),
                    num_docs as u32,
                    out_hiddens.as_mut_ptr(),
                )
            };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed(format!(
                    "plugin graph prefill_rerank_batch returned {rc}"
                )))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe {
                prism_metal_graph_prefill_rerank_batch(
                    self.handle,
                    prefix_ids.as_ptr(),
                    prefix_ids.len() as u32,
                    prefix_cached_len as u32,
                    doc_token_ids.as_ptr(),
                    doc_offsets.as_ptr(),
                    num_docs as u32,
                    out_hiddens.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_prefill_rerank_batch returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (prefix_ids, prefix_cached_len, doc_token_ids, doc_offsets, out_hiddens);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Runs a single-stream batched last-hidden forward over variable-length independent sequences
    /// (with no shared prefix), writing `num_seqs * hidden_size` floats into `out_hiddens`.
    pub fn prefill_last_hidden_batch(
        &self,
        seq_token_ids: &[u32],
        seq_offsets: &[u32],
        out_hiddens: &mut [f32],
    ) -> Result<(), HalError> {
        let num_seqs = seq_offsets.len().saturating_sub(1);
        let valid_offsets = seq_offsets.first() == Some(&0)
            && !seq_offsets.windows(2).any(|w| w[1] <= w[0])
            && seq_offsets
                .last()
                .is_some_and(|&end| (end as usize) <= seq_token_ids.len());
        let total_tokens = seq_offsets.last().copied().unwrap_or(0) as usize;
        if seq_token_ids.is_empty()
            || num_seqs == 0
            || !valid_offsets
            || total_tokens == 0
            || total_tokens > self.max_seq_len
            || seq_token_ids[..total_tokens]
                .iter()
                .any(|&t| (t as usize) >= self.vocab_size)
            || num_seqs
                .checked_mul(self.hidden_size)
                .is_none_or(|need| out_hiddens.len() < need)
        {
            return Err(HalError::InvalidArgument(
                "metal graph prefill_last_hidden_batch invalid arguments".to_owned(),
            ));
        }
        let dummy_prefix = [0u32; 1];
        if let Some(vt) = self.plugin_vt() {
            let f = vt.prefill_rerank_batch.ok_or_else(|| {
                HalError::Unavailable("plugin prefill_rerank_batch missing".to_owned())
            })?;
            // SAFETY: Valid plugin graph handle, non-null dummy prefix with `prefix_len == 0`,
            // and validated `seq_token_ids`, `seq_offsets`, and `out_hiddens` slices.
            let rc = unsafe {
                f(
                    self.handle,
                    dummy_prefix.as_ptr(),
                    0,
                    0,
                    seq_token_ids.as_ptr(),
                    seq_offsets.as_ptr(),
                    num_seqs as u32,
                    out_hiddens.as_mut_ptr(),
                )
            };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed(format!(
                    "plugin graph prefill_last_hidden_batch returned {rc}"
                )))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle, non-null dummy prefix with `prefix_len == 0`,
            // and validated `seq_token_ids`, `seq_offsets`, and `out_hiddens` slices.
            let rc = unsafe {
                prism_metal_graph_prefill_rerank_batch(
                    self.handle,
                    dummy_prefix.as_ptr(),
                    0,
                    0,
                    seq_token_ids.as_ptr(),
                    seq_offsets.as_ptr(),
                    num_seqs as u32,
                    out_hiddens.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_prefill_rerank_batch (last_hidden_batch) returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (dummy_prefix, seq_token_ids, seq_offsets, out_hiddens);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Returns `true` if the active GPU graph backend supports multi-slot batched decode (`forward_batch_tokens`).
    #[must_use]
    pub fn supports_batched_decode(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt
                .as_ref()
                .is_some_and(|lib| lib.graph_forward_batch_tokens_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Executes a single-pass multi-slot batched decode over `1..=PRISM_MAX_KV_SLOTS` active
    /// sequences in distinct KV slots, reading model weights once across the batch.
    pub fn forward_batch_tokens(
        &self,
        input: &BatchDecodeInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError> {
        let BatchDecodeInput {
            token_ids,
            positions,
            kv_slots,
            ple_tok_batch,
            sample_params,
        } = *input;
        let batch_size = token_ids.len();
        if batch_size == 0 || batch_size > PRISM_MAX_KV_SLOTS as usize {
            return Err(HalError::InvalidArgument(format!(
                "forward_batch_tokens requires 1..={PRISM_MAX_KV_SLOTS} tokens, got {batch_size}"
            )));
        }
        if positions.len() != batch_size
            || kv_slots.len() != batch_size
            || out_tokens.len() < batch_size
        {
            return Err(HalError::InvalidArgument(
                "forward_batch_tokens slice length mismatch".to_owned(),
            ));
        }
        let mut seen_slots = 0u32;
        for i in 0..batch_size {
            let slot = kv_slots[i];
            if slot >= self.kv_slot_count {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens kv_slot {slot} >= kv_slot_count {}",
                    self.kv_slot_count
                )));
            }
            let bit = 1u32 << slot;
            if (seen_slots & bit) != 0 {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens duplicate kv_slot {slot}"
                )));
            }
            seen_slots |= bit;
            if (positions[i] as usize) >= self.max_seq_len {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens position {} >= max_seq_len {}",
                    positions[i], self.max_seq_len
                )));
            }
            if (token_ids[i] as usize) >= self.vocab_size {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens token_id {} >= vocab_size {}",
                    token_ids[i], self.vocab_size
                )));
            }
        }
        let ple_ptr = if let Some(ple) = ple_tok_batch {
            if self.ple_dim == 0 {
                return Err(HalError::InvalidArgument(
                    "forward_batch_tokens ple_tok_batch provided for non-PLE model".to_owned(),
                ));
            }
            let expected = batch_size
                .checked_mul(self.num_layers)
                .and_then(|v| v.checked_mul(self.ple_dim))
                .ok_or_else(|| {
                    HalError::InvalidArgument("forward_batch_tokens PLE size overflow".to_owned())
                })?;
            if ple.len() != expected {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens ple_tok_batch len {} != expected {expected}",
                    ple.len()
                )));
            }
            ple.as_ptr()
        } else {
            ptr::null()
        };
        let mut raw_samples: Vec<crate::ffi::PrismSampleParamsRaw> = Vec::new();
        let sample_ptr = if let Some(params_slice) = sample_params {
            if params_slice.len() != batch_size {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens sample_params len {} != batch_size {batch_size}",
                    params_slice.len()
                )));
            }
            raw_samples.reserve_exact(batch_size);
            for params in params_slice {
                let history_len = async_kv::validate_sample_params(params)?;
                raw_samples.push(async_kv::build_raw_sample_params(
                    self.vocab_size,
                    history_len,
                    params,
                ));
            }
            raw_samples.as_ptr()
        } else {
            ptr::null()
        };
        let logits_ptr = if let Some(buf) = out_logits {
            let need = batch_size.checked_mul(self.vocab_size).ok_or_else(|| {
                HalError::InvalidArgument("forward_batch_tokens logits size overflow".to_owned())
            })?;
            if buf.len() < need {
                return Err(HalError::InvalidArgument(format!(
                    "forward_batch_tokens out_logits len {} < expected {need}",
                    buf.len()
                )));
            }
            buf.as_mut_ptr()
        } else {
            ptr::null_mut()
        };

        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_forward_batch_tokens_fn)
            else {
                return Err(HalError::Unavailable(
                    "forward_batch_tokens symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin graph handle, validated slice pointers/lengths, and
            // `raw_samples` borrows remain live for the duration of the FFI call.
            let rc = unsafe {
                f(
                    self.handle,
                    token_ids.as_ptr(),
                    positions.as_ptr(),
                    kv_slots.as_ptr(),
                    batch_size as u32,
                    ple_ptr,
                    sample_ptr,
                    logits_ptr,
                    out_tokens.as_mut_ptr(),
                )
            };
            return match rc {
                0 => Ok(()),
                -2 => Err(HalError::Unavailable(
                    "plugin graph forward_batch_tokens unsupported for this model".to_owned(),
                )),
                _ => Err(HalError::KernelFailed(format!(
                    "plugin graph forward_batch_tokens returned {rc}"
                ))),
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle, validated slice pointers/lengths, and
            // `raw_samples` borrows remain live for the duration of the FFI call.
            let rc = unsafe {
                prism_metal_graph_forward_batch_tokens(
                    self.handle,
                    token_ids.as_ptr(),
                    positions.as_ptr(),
                    kv_slots.as_ptr(),
                    batch_size as u32,
                    ple_ptr,
                    sample_ptr,
                    logits_ptr,
                    out_tokens.as_mut_ptr(),
                )
            };
            match rc {
                0 => Ok(()),
                -2 => Err(HalError::Unavailable(
                    "metal graph forward_batch_tokens unsupported for this model".to_owned(),
                )),
                _ => Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_forward_batch_tokens returned {rc}"
                ))),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ple_ptr, sample_ptr, logits_ptr, raw_samples);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }
    /// Returns cumulative `(hits, misses)` from the GPU-resident MoE `ExpertCachePool` if active.
    #[must_use]
    pub fn expert_cache_stats(&self) -> Option<(u64, u64)> {
        let (lib_opt, _) = self.plugin.as_ref()?;
        let stats_fn = lib_opt.as_ref()?.graph_cache_stats_fn?;
        let mut hits = 0u64;
        let mut misses = 0u64;
        // SAFETY: Valid plugin graph handle and non-null stack pointers.
        let rc = unsafe { stats_fn(self.handle, &raw mut hits, &raw mut misses) };
        (rc == 0).then_some((hits, misses))
    }

    /// Captures a device-side shadow snapshot of recurrent GDN & Qwen4 PLE state for MTP rollback.
    pub fn capture_state_shadow(&self) -> Result<(), HalError> {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_shadow_capture_fn) else {
                return if self.has_recurrent_state() {
                    Err(HalError::Unavailable(
                        "shadow state capture symbol missing in plugin".to_owned(),
                    ))
                } else {
                    Ok(())
                };
            };
            // SAFETY: Valid plugin graph handle.
            let rc = unsafe { f(self.handle) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("cuda graph shadow capture failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle.
            let rc = unsafe { prism_metal_graph_shadow_capture(self.handle) };
            if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("metal graph shadow capture failed".to_owned()))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            if self.has_recurrent_state() {
                Err(HalError::Unavailable(
                    "shadow state capture not available without GPU plugin".to_owned(),
                ))
            } else {
                Ok(())
            }
        }
    }

    /// Atomically rolls back device-side GDN & Qwen4 PLE state to the last shadow snapshot.
    pub fn rollback_state_shadow(&self) -> Result<(), HalError> {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_shadow_rollback_fn) else {
                return if self.has_recurrent_state() {
                    Err(HalError::Unavailable(
                        "shadow state rollback symbol missing in plugin".to_owned(),
                    ))
                } else {
                    Ok(())
                };
            };
            // SAFETY: Valid plugin graph handle.
            let rc = unsafe { f(self.handle) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("cuda graph shadow rollback failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle.
            let rc = unsafe { prism_metal_graph_shadow_rollback(self.handle) };
            if rc == 0 {
                Ok(())
            } else {
                Err(HalError::KernelFailed("metal graph shadow rollback failed".to_owned()))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            if self.has_recurrent_state() {
                Err(HalError::Unavailable(
                    "shadow state rollback not available without GPU plugin".to_owned(),
                ))
            } else {
                Ok(())
            }
        }
    }
    /// Returns `true` if the active GPU graph backend supports External Tiered/NVMe MoE providers.
    #[must_use]
    pub fn supports_external_moe(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt.as_ref().is_some_and(|lib| {
                lib.graph_set_external_moe_provider_v2_fn.is_some()
                    || lib.graph_set_external_moe_provider_fn.is_some()
            });
        }
        cfg!(target_os = "macos")
    }

    fn invoke_set_external_moe_provider(
        &self,
        fetch_fn: Option<crate::ffi::ExternalMoeFetchFn>,
        release_fn: Option<crate::ffi::ExternalMoeReleaseFn>,
        prefetch_async_fn: Option<crate::ffi::PrismExternalMoePrefetchAsyncFn>,
        raw_ctx: *mut c_void,
    ) -> Result<bool, HalError> {
        let v2_desc = crate::ffi::PrismExternalMoeProviderV2Desc {
            struct_size: std::mem::size_of::<crate::ffi::PrismExternalMoeProviderV2Desc>() as u32,
            flags: if prefetch_async_fn.is_some() {
                crate::ffi::PRISM_EXT_MOE_V2_FLAG_ASYNC_PREFETCH
            } else {
                0
            },
            fetch_fn,
            release_fn,
            prefetch_async_fn,
            user_ctx: raw_ctx,
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            if let Some(set_v2_fn) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_set_external_moe_provider_v2_fn)
            {
                let rc = unsafe { set_v2_fn(self.handle, &raw const v2_desc) };
                if rc != 0 {
                    return Err(HalError::KernelFailed(format!(
                        "prism_cuda_graph_set_external_moe_provider_v2 returned {rc}"
                    )));
                }
                return Ok(true);
            }
            let Some(set_fn) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_set_external_moe_provider_fn)
            else {
                return Ok(false);
            };
            let rc = unsafe { set_fn(self.handle, fetch_fn, release_fn, raw_ctx) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_cuda_graph_set_external_moe_provider returned {rc}"
                )));
            }
            return Ok(true);
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal model handle; C drains pending async work under model mutex.
            let rc = unsafe {
                crate::ffi::prism_metal_graph_set_external_moe_provider_v2(
                    self.handle,
                    &raw const v2_desc,
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_set_external_moe_provider_v2 returned {rc}"
                )));
            }
            Ok(true)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (&v2_desc, fetch_fn, release_fn, prefetch_async_fn, raw_ctx);
            Ok(false)
        }
    }

    /// Registers an [`ExternalMoeProvider`] callback to fetch cold GGML expert slices on
    /// global VRAM LRU cache misses. The provider remains pinned for the lifetime of this graph
    /// until replaced or cleared.
    pub fn set_external_moe_provider(
        &self,
        provider: Arc<dyn ExternalMoeProvider>,
    ) -> Result<(), HalError> {
        let mut ctx_guard = self.external_moe_ctx.lock().map_err(|_| {
            HalError::KernelFailed("external_moe_ctx mutex poisoned".to_owned())
        })?;
        let mut boxed_ctx = Box::new(ExternalMoeContext {
            provider,
            active_batch: Mutex::new(None),
        });
        let raw_ctx = ptr::from_mut(&mut *boxed_ctx).cast::<c_void>();
        // SAFETY: `raw_ctx` remains allocated in `self.external_moe_ctx` across all GPU callbacks
        // until replaced (after stream synchronization inside C) or dropped after destroy.
        let attached = self.invoke_set_external_moe_provider(
            Some(external_moe_fetch_trampoline),
            Some(external_moe_release_trampoline),
            Some(external_moe_prefetch_async_trampoline),
            raw_ctx,
        )?;
        if !attached {
            return Err(HalError::Unavailable(
                "external MoE provider not supported on active GPU backend".to_owned(),
            ));
        }
        *ctx_guard = Some(boxed_ctx);
        Ok(())
    }

    /// Detaches any active [`ExternalMoeProvider`] from the underlying GPU graph.
    pub fn clear_external_moe_provider(&self) -> Result<(), HalError> {
        let mut ctx_guard = self.external_moe_ctx.lock().map_err(|_| {
            HalError::KernelFailed("external_moe_ctx mutex poisoned".to_owned())
        })?;
        // SAFETY: C clears callbacks only after synchronizing the model stream under mutex.
        let _ = self.invoke_set_external_moe_provider(None, None, None, ptr::null_mut())?;
        *ctx_guard = None;
        Ok(())
    }

    /// Returns `true` if the active GPU graph backend supports batched speculative token verification.
    #[must_use]
    pub fn supports_verify_tokens(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt
                .as_ref()
                .is_some_and(|lib| lib.graph_verify_tokens_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Returns `true` if the active GPU graph backend supports `HAL_VERIFY_MASK_TREE` speculative tree verification.
    #[must_use]
    pub fn supports_verify_tree_tokens(&self) -> bool {
        if self.has_recurrent_state() || self.ple_dim > 0 || self.has_sliding_window {
            return false;
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt
                .as_ref()
                .is_some_and(|lib| lib.graph_verify_tree_tokens_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Returns `true` if the active GPU backend supports batched SGMM PLE prefill
    /// (Gemma-4 per-layer embeddings or Qwen4 sparse n-gram PLE).
    #[must_use]
    pub fn supports_prefill_tokens_ple(&self) -> bool {
        let has_gemma4_ple = self.ple_dim > 0;
        let has_q4_ple = self.qwen4_ple_total_embed_dim.load(Ordering::Acquire) > 0;
        if !has_gemma4_ple && !has_q4_ple {
            return false;
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt
                .as_ref()
                .is_some_and(|lib| lib.graph_prefill_tokens_ple_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Batched SGMM prefill for Gemma-4 (`[B, num_layers * ple_dim]`) or Qwen4 PLE
    /// (`[B, sum(qwen4_ple_embed_dim)]`) models.
    pub fn prefill_tokens_ple(
        &self,
        token_ids: &[u32],
        ple_tok_batch: &[f32],
        start_pos: usize,
        out_last_logits: Option<&mut [f32]>,
    ) -> Result<u32, HalError> {
        if token_ids.is_empty() {
            return Err(HalError::InvalidArgument("empty token_ids for prefill_tokens_ple".to_owned()));
        }
        if start_pos
            .checked_add(token_ids.len())
            .is_none_or(|end| end > self.max_seq_len)
            || token_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
        {
            return Err(HalError::InvalidArgument(
                "prefill_tokens_ple token_id or pos out of range".to_owned(),
            ));
        }
        let q4_ple_row = self.qwen4_ple_total_embed_dim.load(Ordering::Acquire);
        let row_elems = if self.ple_dim > 0 {
            self.num_layers
                .checked_mul(self.ple_dim)
                .ok_or_else(|| HalError::InvalidArgument("prefill_tokens_ple size overflow".to_owned()))?
        } else if q4_ple_row > 0 {
            q4_ple_row
        } else {
            return Err(HalError::InvalidArgument(
                "prefill_tokens_ple requires Gemma-4 or Qwen4 PLE configuration".to_owned(),
            ));
        };
        let expected_ple = token_ids
            .len()
            .checked_mul(row_elems)
            .ok_or_else(|| HalError::InvalidArgument("prefill_tokens_ple size overflow".to_owned()))?;
        if ple_tok_batch.len() != expected_ple {
            return Err(HalError::InvalidArgument(format!(
                "prefill_tokens_ple ple_tok_batch len {} != expected {expected_ple}",
                ple_tok_batch.len()
            )));
        }
        if let Some(buf) = out_last_logits.as_ref()
            && buf.len() != self.vocab_size
        {
            return Err(HalError::InvalidArgument(
                "logits buffer length mismatch".to_owned(),
            ));
        }
        let logits_ptr = out_last_logits.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr);
        let mut argmax = 0u32;
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_prefill_tokens_ple_fn)
            else {
                return Err(HalError::Unavailable(
                    "prefill_tokens_ple symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin graph handle and validated slice lengths.
            let rc = unsafe {
                f(
                    self.handle,
                    token_ids.as_ptr(),
                    ple_tok_batch.as_ptr(),
                    token_ids.len() as u32,
                    start_pos as u32,
                    logits_ptr,
                    &raw mut argmax,
                )
            };
            return if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed(
                    "plugin graph prefill_tokens_ple failed".to_owned(),
                ))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle and validated slice lengths.
            let rc = unsafe {
                prism_metal_graph_prefill_tokens_ple(
                    self.handle,
                    token_ids.as_ptr(),
                    ple_tok_batch.as_ptr(),
                    token_ids.len() as u32,
                    start_pos as u32,
                    logits_ptr,
                    &raw mut argmax,
                )
            };
            if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed(
                    "metal graph prefill_tokens_ple failed".to_owned(),
                ))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (logits_ptr, argmax);
            Err(HalError::Unavailable(
                "prefill_tokens_ple not available on this backend".to_owned(),
            ))
        }
    }

    /// Runs a single batched forward pass over `tokens` starting at `start_pos` and returns
    /// greedy argmax predictions for every position `0..tokens.len()`.
    pub fn verify_tokens(&self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>, HalError> {
        if tokens.is_empty() || tokens.len() > 8 {
            return Err(HalError::InvalidArgument(format!(
                "verify_tokens requires 1..=8 tokens, got {}",
                tokens.len()
            )));
        }
        if start_pos
            .checked_add(tokens.len())
            .is_none_or(|end| end > self.max_seq_len)
            || tokens.iter().any(|&t| (t as usize) >= self.vocab_size)
        {
            return Err(HalError::InvalidArgument(
                "metal graph verify_tokens token_id or pos out of range".to_owned(),
            ));
        }
        let mut out = vec![0u32; tokens.len()];
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_verify_tokens_fn) else {
                return Err(HalError::Unavailable("verify_tokens symbol missing in plugin".to_owned()));
            };
            // SAFETY: Valid handle, slice pointers with matching length.
            let rc = unsafe {
                f(
                    self.handle,
                    tokens.as_ptr(),
                    tokens.len() as u32,
                    start_pos as u32,
                    out.as_mut_ptr(),
                )
            };
            return if rc == 0 {
                Ok(out)
            } else {
                Err(HalError::KernelFailed("cuda graph verify_tokens failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle, slice pointers with matching length.
            let rc = unsafe {
                prism_metal_graph_verify_tokens(
                    self.handle,
                    tokens.as_ptr(),
                    tokens.len() as u32,
                    start_pos as u32,
                    out.as_mut_ptr(),
                )
            };
            if rc == 0 {
                Ok(out)
            } else {
                Err(HalError::KernelFailed("metal graph verify_tokens failed".to_owned()))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable("verify_tokens not available on this backend".to_owned()))
        }
    }

    /// Runs a single batched forward pass over a speculative draft tree (`1..=PRISM_MAX_TREE_VERIFY_TOKENS` nodes)
    /// at KV slots `base_pos .. base_pos + token_ids.len()` with per-node RoPE `positions` and ancestor bitmasks
    /// `tree_masks`, returning greedy argmax predictions and optionally full `[num_tokens, vocab_size]` logits.
    pub fn verify_tree_tokens(
        &self,
        token_ids: &[u32],
        positions: &[u32],
        tree_masks: &[u64],
        base_pos: usize,
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>, HalError> {
        if self.has_sliding_window {
            return Err(HalError::Unavailable(
                "verify_tree_tokens does not support sliding-window KV ring layers".to_owned(),
            ));
        }
        if token_ids.is_empty() || token_ids.len() > PRISM_MAX_TREE_VERIFY_TOKENS {
            return Err(HalError::InvalidArgument(format!(
                "verify_tree_tokens requires 1..={PRISM_MAX_TREE_VERIFY_TOKENS} tokens, got {}",
                token_ids.len()
            )));
        }
        if positions.len() != token_ids.len() || tree_masks.len() != token_ids.len() {
            return Err(HalError::InvalidArgument(
                "verify_tree_tokens positions/tree_masks length mismatch".to_owned(),
            ));
        }
        if base_pos
            .checked_add(token_ids.len())
            .is_none_or(|end| end > self.max_seq_len)
            || token_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
        {
            return Err(HalError::InvalidArgument(
                "metal graph verify_tree_tokens token_id or base_pos out of range".to_owned(),
            ));
        }
        if let Some(buf) = out_logits.as_ref() {
            let need = token_ids
                .len()
                .checked_mul(self.vocab_size)
                .ok_or_else(|| HalError::InvalidArgument("verify_tree_tokens logits size overflow".to_owned()))?;
            if buf.len() < need {
                return Err(HalError::InvalidArgument(format!(
                    "verify_tree_tokens out_logits len {} < expected {need}",
                    buf.len()
                )));
            }
        }
        let mut out_argmaxes = vec![0u32; token_ids.len()];
        let logits_ptr = out_logits.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr);
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_verify_tree_tokens_fn) else {
                return Err(HalError::Unavailable(
                    "verify_tree_tokens symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid handle and validated slice pointers/lengths.
            let rc = unsafe {
                f(
                    self.handle,
                    token_ids.as_ptr(),
                    positions.as_ptr(),
                    tree_masks.as_ptr(),
                    token_ids.len() as u32,
                    base_pos as u32,
                    out_argmaxes.as_mut_ptr(),
                    logits_ptr,
                )
            };
            return if rc == 0 {
                Ok(out_argmaxes)
            } else {
                Err(HalError::KernelFailed(
                    "plugin graph verify_tree_tokens failed".to_owned(),
                ))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle and validated slice pointers/lengths.
            let rc = unsafe {
                prism_metal_graph_verify_tree_tokens(
                    self.handle,
                    token_ids.as_ptr(),
                    positions.as_ptr(),
                    tree_masks.as_ptr(),
                    token_ids.len() as u32,
                    base_pos as u32,
                    out_argmaxes.as_mut_ptr(),
                    logits_ptr,
                )
            };
            if rc == 0 {
                Ok(out_argmaxes)
            } else {
                Err(HalError::KernelFailed(
                    "metal graph verify_tree_tokens failed".to_owned(),
                ))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = logits_ptr;
            Err(HalError::Unavailable(
                "verify_tree_tokens not available on this backend".to_owned(),
            ))
        }
    }
    /// Injects a continuous multimodal embedding vector (`embed.len() == hidden_size`)
    /// directly into the GPU causal backbone at `pos`, bypassing discrete token lookup.
    pub fn forward_embed(
        &self,
        embed: &[f32],
        pos: usize,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, HalError> {
        if pos >= self.max_seq_len {
            return Err(HalError::InvalidArgument(format!(
                "forward_embed pos {pos} >= max_seq_len {}",
                self.max_seq_len
            )));
        }
        if embed.len() != self.hidden_size {
            return Err(HalError::InvalidArgument(format!(
                "forward_embed len {} != hidden_size {}",
                embed.len(),
                self.hidden_size
            )));
        }
        let (logits_ptr, mut argmax) = match out_logits {
            Some(buf) => {
                if buf.len() != self.vocab_size {
                    return Err(HalError::InvalidArgument("logits buffer length mismatch".to_owned()));
                }
                (buf.as_mut_ptr(), 0u32)
            }
            None => (ptr::null_mut(), 0u32),
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_forward_embed_fn) else {
                return Err(HalError::Unavailable(
                    "forward_embed symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid handle and validated slice lengths.
            let rc = unsafe { f(self.handle, embed.as_ptr(), pos as u32, logits_ptr, &raw mut argmax) };
            return if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed("cuda graph forward_embed failed".to_owned()))
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle and validated slice lengths.
            let rc = unsafe {
                prism_metal_graph_forward_embed(
                    self.handle,
                    embed.as_ptr(),
                    pos as u32,
                    logits_ptr,
                    &raw mut argmax,
                )
            };
            if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed("metal graph forward_embed failed".to_owned()))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable(
                "forward_embed not yet implemented on this backend".to_owned(),
            ))
        }
    }
    /// Injects a continuous multimodal embedding vector with 3D M-RoPE coordinates `[t, h, w]`
    /// and rotary section pair counts `[s0, s1]` directly into the GPU causal backbone at `pos`.
    pub fn forward_embed_mrope(
        &self,
        embed: &[f32],
        pos: usize,
        mrope_coords: [u32; 3],
        mrope_sections_t_h: [u32; 2],
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, HalError> {
        if (mrope_sections_t_h[0] == 0 && mrope_sections_t_h[1] == 0)
            || (mrope_coords[0] as usize == pos
                && mrope_coords[1] as usize == pos
                && mrope_coords[2] as usize == pos)
        {
            return self.forward_embed(embed, pos, out_logits);
        }
        if pos >= self.max_seq_len {
            return Err(HalError::InvalidArgument(format!(
                "forward_embed_mrope pos {pos} >= max_seq_len {}",
                self.max_seq_len
            )));
        }
        if embed.len() != self.hidden_size {
            return Err(HalError::InvalidArgument(format!(
                "forward_embed_mrope len {} != hidden_size {}",
                embed.len(),
                self.hidden_size
            )));
        }
        if let Some(buf) = out_logits.as_ref()
            && buf.len() != self.vocab_size
        {
            return Err(HalError::InvalidArgument(
                "logits buffer length mismatch".to_owned(),
            ));
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_forward_embed_mrope_fn)
            else {
                return Err(HalError::Unavailable(
                    "forward_embed_mrope symbol missing in plugin (3D M-RoPE unsupported)"
                        .to_owned(),
                ));
            };
            let logits_ptr = out_logits.map_or(ptr::null_mut(), |buf| buf.as_mut_ptr());
            let mut argmax = 0u32;
            // SAFETY: Valid plugin graph handle and validated slice lengths.
            let rc = unsafe {
                f(
                    self.handle,
                    embed.as_ptr(),
                    pos as u32,
                    mrope_coords[0],
                    mrope_coords[1],
                    mrope_coords[2],
                    mrope_sections_t_h[0],
                    mrope_sections_t_h[1],
                    logits_ptr,
                    &raw mut argmax,
                )
            };
            return if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed(
                    "plugin graph forward_embed_mrope failed".to_owned(),
                ))
            };
        }
        #[cfg(target_os = "macos")]
        {
            let logits_ptr = out_logits.map_or(ptr::null_mut(), |buf| buf.as_mut_ptr());
            let mut argmax = 0u32;
            let rc = unsafe {
                prism_metal_graph_forward_embed_mrope(
                    self.handle,
                    embed.as_ptr(),
                    pos as u32,
                    mrope_coords[0],
                    mrope_coords[1],
                    mrope_coords[2],
                    mrope_sections_t_h[0],
                    mrope_sections_t_h[1],
                    logits_ptr,
                    &raw mut argmax,
                )
            };
            if rc == 0 {
                Ok(argmax)
            } else {
                Err(HalError::KernelFailed(
                    "metal graph forward_embed_mrope failed".to_owned(),
                ))
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mrope_coords, mrope_sections_t_h);
            Err(HalError::Unavailable(
                "forward_embed_mrope unsupported on this backend".to_owned(),
            ))
        }
    }
}

impl Drop for MetalCausalGraph {
    fn drop(&mut self) {
        self.unmark_qsa_attached();
        if self.handle != 0 {
            if let Some(vt) = self.plugin_vt() {
                if let Some(f) = vt.destroy {
                    unsafe { f(self.handle) };
                }
            } else {
                #[cfg(target_os = "macos")]
                unsafe {
                    prism_metal_graph_destroy(self.handle);
                }
            }
        }
        if let Ok(mut ctx_guard) = self.external_moe_ctx.lock() {
            *ctx_guard = None;
        }
    }
}

#[cfg(test)]
pub(super) fn validate_graph_inputs(
    cfg: &MetalGraphConfig<'_>,
    embed_tokens: &[f32],
    final_norm: &[f32],
    lm_head: Option<MetalWeightRef<'_>>,
    layers: &[MetalGraphLayerRef<'_>],
) -> Result<(), HalError> {
    validate_graph_inputs_inner(cfg, embed_tokens, final_norm, lm_head, layers, None)
}

#[cfg(test)]
pub(super) fn validate_graph_inputs_with_ext(
    cfg: &MetalGraphConfig<'_>,
    embed_tokens: &[f32],
    final_norm: &[f32],
    lm_head: Option<MetalWeightRef<'_>>,
    layers: &[MetalGraphLayerRef<'_>],
    layer_exts: &[MetalLayerPhase2cExt<'_>],
) -> Result<(), HalError> {
    validate_graph_inputs_inner(
        cfg,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        Some(layer_exts),
    )
}

fn validate_layer_phase2c_ext(
    cfg: &MetalGraphConfig<'_>,
    layer: &MetalGraphLayerRef<'_>,
    ext: &MetalLayerPhase2cExt<'_>,
    h: usize,
) -> Result<(), HalError> {
    if !matches!(layer.kind, MetalLayerKindRef::FullAttention { .. })
        && (ext.attn_sinks.is_some() || ext.q_norm_len != 0 || ext.k_norm_len != 0)
    {
        return Err(HalError::InvalidArgument(
            "metal graph attn_sinks and QK-norm lengths only apply to FullAttention layers"
                .to_owned(),
        ));
    }
    let has_moe_ext = ext.moe_external_tiered
        || ext.moe_split_gate_up
        || ext.moe_interleaved_gate_up
        || ext.moe_router_proj_w.is_some()
        || ext.moe_router_linear_bias.is_some()
        || ext.moe_e_score_correction_bias.is_some()
        || ext.moe_per_expert_scale.is_some()
        || ext.moe_shared_expert_gate.is_some()
        || ext.moe_gate_bias.is_some()
        || ext.moe_up_bias.is_some()
        || ext.moe_down_bias.is_some()
        || ext.moe_ggml_type.is_some()
        || ext.moe_up_ggml_type.is_some()
        || ext.moe_down_ggml_type.is_some();
    if cfg.moe_num_experts == 0 {
        if has_moe_ext {
            return Err(HalError::InvalidArgument(
                "metal graph MoE Phase 2C extensions require moe_num_experts > 0".to_owned(),
            ));
        }
        return Ok(());
    }
    if ext.moe_split_gate_up && ext.moe_interleaved_gate_up {
        return Err(HalError::InvalidArgument(
            "metal graph moe_split_gate_up and moe_interleaved_gate_up are mutually exclusive"
                .to_owned(),
        ));
    }
    let ne = cfg.moe_num_experts as usize;
    let mi = cfg.moe_inter_dim as usize;
    if ext.moe_external_tiered {
        if layer.gemma4_moe.is_some() {
            return Err(HalError::InvalidArgument(
                "metal graph moe_external_tiered cannot coexist with resident gemma4_moe"
                    .to_owned(),
            ));
        }
        if cfg.moe_mode == METAL_MOE_GEMMA4_PARALLEL {
            return Err(HalError::InvalidArgument(
                "metal graph moe_external_tiered does not support METAL_MOE_GEMMA4_PARALLEL"
                    .to_owned(),
            ));
        }
        let Some(router) = ext.moe_router_proj_w else {
            return Err(HalError::InvalidArgument(
                "metal graph moe_external_tiered requires moe_router_proj_w".to_owned(),
            ));
        };
        if router.len() < ne.saturating_mul(h) {
            return Err(HalError::InvalidArgument(
                "metal graph moe_router_proj_w buffer too small".to_owned(),
            ));
        }
        let gu_kind = ext.moe_ggml_type.ok_or_else(|| {
            HalError::InvalidArgument(
                "metal graph moe_external_tiered requires moe_ggml_type".to_owned(),
            )
        })?;
        let up_kind = if ext.moe_split_gate_up {
            ext.moe_up_ggml_type.unwrap_or(gu_kind)
        } else {
            gu_kind
        };
        let dn_kind = ext.moe_down_ggml_type.unwrap_or(gu_kind);
        let _ = gu_kind.row_bytes(h)?;
        if ext.moe_split_gate_up {
            let _ = up_kind.row_bytes(h)?;
        }
        let _ = dn_kind.row_bytes(mi)?;
    } else if layer.gemma4_moe.is_some()
        && (ext.moe_router_proj_w.is_some() || ext.moe_split_gate_up)
    {
        return Err(HalError::InvalidArgument(
            "metal graph resident MoE conflicts with ext router_proj_w or moe_split_gate_up"
                .to_owned(),
        ));
    } else if let Some(router) = ext.moe_router_proj_w
        && router.len() < ne.saturating_mul(h)
    {
        return Err(HalError::InvalidArgument(
            "metal graph moe_router_proj_w buffer too small".to_owned(),
        ));
    }

    let ne_mi = ne.saturating_mul(mi);
    let ne_h = ne.saturating_mul(h);
    if ext.moe_router_linear_bias.is_some_and(|b| b.len() < ne)
        || ext.moe_e_score_correction_bias.is_some_and(|b| b.len() < ne)
        || ext.moe_per_expert_scale.is_some_and(|b| b.len() < ne)
        || ext.moe_shared_expert_gate.is_some_and(|b| b.len() < h)
        || ext.moe_gate_bias.is_some_and(|b| b.len() < ne_mi)
        || ext.moe_up_bias.is_some_and(|b| b.len() < ne_mi)
        || ext.moe_down_bias.is_some_and(|b| b.len() < ne_h)
    {
        return Err(HalError::InvalidArgument(
            "metal graph MoE Phase 2C bias/scale buffer too small".to_owned(),
        ));
    }
    Ok(())
}

fn validate_graph_inputs_inner(
    cfg: &MetalGraphConfig<'_>,
    embed_tokens: &[f32],
    final_norm: &[f32],
    lm_head: Option<MetalWeightRef<'_>>,
    layers: &[MetalGraphLayerRef<'_>],
    layer_exts: Option<&[MetalLayerPhase2cExt<'_>]>,
) -> Result<(), HalError> {
    if cfg.vocab_size == 0
        || cfg.hidden_size == 0
        || cfg.intermediate_size == 0
        || cfg.num_layers == 0
        || cfg.max_seq_len == 0
        || cfg.group_size == 0
        || layers.len() != cfg.num_layers
        || layer_exts.is_some_and(|exts| exts.len() != layers.len())
    {
        return Err(HalError::InvalidArgument(
            "metal graph invalid config dimensions or layer count".to_owned(),
        ));
    }
    if u32::try_from(cfg.vocab_size).is_err()
        || u32::try_from(cfg.hidden_size).is_err()
        || u32::try_from(cfg.intermediate_size).is_err()
        || u32::try_from(cfg.num_layers).is_err()
        || u32::try_from(cfg.num_q_heads).is_err()
        || u32::try_from(cfg.num_kv_heads).is_err()
        || u32::try_from(cfg.head_dim).is_err()
        || u32::try_from(cfg.max_seq_len).is_err()
        || u32::try_from(cfg.group_size).is_err()
        || u32::try_from(cfg.wht_block_size).is_err()
    {
        return Err(HalError::InvalidArgument(
            "metal graph config dimension exceeds u32::MAX".to_owned(),
        ));
    }
    if cfg.quant_mode > METAL_QUANT_GGML || cfg.act_kind > METAL_ACT_GEGLU {
        return Err(HalError::InvalidArgument(
            "metal graph invalid quant_mode or act_kind".to_owned(),
        ));
    }
    if cfg.kv_cache_dtype > PRISM_KV_DTYPE_FP8 || cfg.kv_slot_count > PRISM_MAX_KV_SLOTS {
        return Err(HalError::InvalidArgument(
            "metal graph invalid kv_cache_dtype or kv_slot_count".to_owned(),
        ));
    }
    ext::validate_phase2a_cfg(cfg, layers)?;
    if cfg.head_dim > MAX_ATTN_HEAD_DIM
        || (cfg.gdn_k_head_dim as usize) > MAX_GDN_K_HEAD_DIM
        || (cfg.gdn_conv_kernel as usize) > MAX_GDN_CONV_KERNEL
        || (cfg.qwen4_hc_lowrank as usize) > MAX_QWEN4_HC_LOWRANK
        || (cfg.moe_num_experts as usize) > MAX_MOE_NUM_EXPERTS
        || (cfg.moe_top_k as usize) > MAX_MOE_TOP_K
    {
        return Err(HalError::InvalidArgument(
            "metal graph config exceeds CUDA/Metal fixed kernel limits".to_owned(),
        ));
    }
    if cfg.moe_num_experts > 0
        && (cfg.moe_top_k == 0 || cfg.moe_top_k > cfg.moe_num_experts || cfg.moe_inter_dim == 0)
    {
        return Err(HalError::InvalidArgument(
            "metal graph invalid MoE top_k or moe_inter_dim".to_owned(),
        ));
    }
    if cfg.qwen4_hc_count > 0 && cfg.qwen4_hc_lowrank == 0 {
        return Err(HalError::InvalidArgument(
            "metal graph invalid qwen4_hc_lowrank".to_owned(),
        ));
    }
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let deferred_ggml_embed =
        embed_tokens.is_empty() && (cfg.attn_flags & METAL_ATTN_FLAG_GGML_EMBED_TABLE) != 0;
    if (!deferred_ggml_embed && embed_tokens.len() < cfg.vocab_size.saturating_mul(h))
        || final_norm.len() < h
    {
        return Err(HalError::InvalidArgument(
            "metal graph embed_tokens or final_norm buffer too small".to_owned(),
        ));
    }
    if let Some(lm) = lm_head {
        lm.validate(cfg.vocab_size, h, cfg.group_size, "lm_head")?;
    }

    let has_attn = layers
        .iter()
        .any(|l| matches!(l.kind, MetalLayerKindRef::FullAttention { .. }));
    let has_gdn = layers
        .iter()
        .any(|l| matches!(l.kind, MetalLayerKindRef::LinearAttention(_)));

    if has_attn {
        if cfg.num_q_heads == 0
            || cfg.num_kv_heads == 0
            || cfg.head_dim == 0
            || cfg.head_dim > MAX_ATTN_HEAD_DIM
            || !cfg.head_dim.is_multiple_of(2)
            || !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads)
        {
            return Err(HalError::InvalidArgument(
                "metal graph invalid full-attention head config".to_owned(),
            ));
        }
        if cfg.partial_rotary_dim != METAL_PARTIAL_ROTARY_NOPE {
            let rot = cfg.partial_rotary_dim as usize;
            if rot > 0 && (rot > cfg.head_dim || !rot.is_multiple_of(2)) {
                return Err(HalError::InvalidArgument(
                    "metal graph invalid partial_rotary_dim".to_owned(),
                ));
            }
        }
    }
    if has_gdn {
        let kh = cfg.gdn_num_k_heads as usize;
        let kd = cfg.gdn_k_head_dim as usize;
        let vh = cfg.gdn_num_v_heads as usize;
        let vd = cfg.gdn_v_head_dim as usize;
        if cfg.gdn_conv_kernel == 0
            || (cfg.gdn_conv_kernel as usize) > MAX_GDN_CONV_KERNEL
            || kh == 0
            || kd == 0
            || kd > MAX_GDN_K_HEAD_DIM
            || vh == 0
            || vd == 0
            || !vh.is_multiple_of(kh)
        {
            return Err(HalError::InvalidArgument(
                "metal graph invalid GDN config".to_owned(),
            ));
        }
    }

    let gdn_k_dim = (cfg.gdn_num_k_heads as usize) * (cfg.gdn_k_head_dim as usize);
    let gdn_v_dim = (cfg.gdn_num_v_heads as usize) * (cfg.gdn_v_head_dim as usize);
    let gdn_conv_dim = 2 * gdn_k_dim + gdn_v_dim;

    for (l_idx, layer) in layers.iter().enumerate() {
        let layer_ext = layer_exts.and_then(|s| s.get(l_idx));
        if layer.input_norm.len() < h
            || layer.post_attn_norm.len() < h
            || layer.attn_post_norm.is_some_and(|n| n.len() < h)
            || layer.mlp_post_norm.is_some_and(|n| n.len() < h)
        {
            return Err(HalError::InvalidArgument(
                "metal graph layer norm buffer too small".to_owned(),
            ));
        }
        let l_inter = if layer.inter_dim > 0 {
            layer.inter_dim as usize
        } else {
            inter
        };
        let has_ext_moe = layer_ext.is_some_and(|e| e.moe_external_tiered);
        if !layer.moe_has_dense_mlp && layer.gemma4_moe.is_none() && !has_ext_moe {
            return Err(HalError::InvalidArgument(
                "metal graph layer requires either dense MLP, MoE, or external tiered MoE"
                    .to_owned(),
            ));
        }
        if layer.moe_has_dense_mlp {
            let (Some(gate), Some(up), Some(down)) = (layer.gate, layer.up, layer.down) else {
                return Err(HalError::InvalidArgument(
                    "metal graph layer with moe_has_dense_mlp=true requires gate/up/down"
                        .to_owned(),
                ));
            };
            gate.validate(l_inter, h, cfg.group_size, "gate")?;
            up.validate(l_inter, h, cfg.group_size, "up")?;
            down.validate(h, l_inter, cfg.group_size, "down")?;
        } else if layer.gate.is_some() || layer.up.is_some() || layer.down.is_some() {
            return Err(HalError::InvalidArgument(
                "metal graph layer with moe_has_dense_mlp=false must set gate/up/down to None"
                    .to_owned(),
            ));
        }
        if let Some(ext) = layer_ext {
            validate_layer_phase2c_ext(cfg, layer, ext, h)?;
        }
        match layer.kind {
            MetalLayerKindRef::FullAttention {
                q,
                q_b,
                k,
                k_b,
                v,
                v_b,
                o,
                o_b,
                q_norm,
                k_norm,
                sliding_window,
                num_kv_heads,
                head_dim,
                partial_rotary_dim,
                ..
            } => {
                let l_kv_heads = if num_kv_heads > 0 {
                    num_kv_heads as usize
                } else {
                    cfg.num_kv_heads
                };
                let l_head_dim = if head_dim > 0 {
                    head_dim as usize
                } else {
                    cfg.head_dim
                };
                if l_kv_heads == 0
                    || l_head_dim == 0
                    || l_head_dim > MAX_ATTN_HEAD_DIM
                    || !l_head_dim.is_multiple_of(2)
                    || !cfg.num_q_heads.is_multiple_of(l_kv_heads)
                {
                    return Err(HalError::InvalidArgument(
                        "metal graph invalid per-layer full-attention head config".to_owned(),
                    ));
                }
                if let Some(pr) = partial_rotary_dim
                    && pr != 0
                    && pr != u32::MAX
                    && pr != METAL_PARTIAL_ROTARY_NOPE
                {
                    let r = pr as usize;
                    if r > l_head_dim || !r.is_multiple_of(2) {
                        return Err(HalError::InvalidArgument(
                            "metal graph invalid per-layer partial_rotary_dim".to_owned(),
                        ));
                    }
                }
                if layer.kv_source_layer >= 0 {
                    let Ok(src_idx) = usize::try_from(layer.kv_source_layer) else {
                        return Err(HalError::InvalidArgument(
                            "metal graph negative kv_source_layer".to_owned(),
                        ));
                    };
                    if src_idx >= l_idx {
                        return Err(HalError::InvalidArgument(
                            "metal graph kv_source_layer must be < current layer".to_owned(),
                        ));
                    }
                    let src_layer = &layers[src_idx];
                    if src_layer.kv_source_layer >= 0 {
                        return Err(HalError::InvalidArgument(
                            "metal graph transitive kv_source_layer unsupported".to_owned(),
                        ));
                    }
                    let MetalLayerKindRef::FullAttention {
                        sliding_window: src_sw,
                        num_kv_heads: src_kvh,
                        head_dim: src_hd,
                        ..
                    } = src_layer.kind
                    else {
                        return Err(HalError::InvalidArgument(
                            "metal graph kv_source_layer must reference FullAttention layer"
                                .to_owned(),
                        ));
                    };
                    let eff_src_kvh = if src_kvh > 0 {
                        src_kvh as usize
                    } else {
                        cfg.num_kv_heads
                    };
                    let eff_src_hd = if src_hd > 0 {
                        src_hd as usize
                    } else {
                        cfg.head_dim
                    };
                    if eff_src_kvh != l_kv_heads || eff_src_hd != l_head_dim {
                        return Err(HalError::InvalidArgument(
                            "metal graph kv_source_layer KV shape mismatch".to_owned(),
                        ));
                    }
                    if sliding_window == 0 && src_sw > 0 {
                        return Err(HalError::InvalidArgument(
                            "metal graph global layer cannot share SWA layer KV".to_owned(),
                        ));
                    }
                    if src_sw > 0 && sliding_window > src_sw {
                        return Err(HalError::InvalidArgument(
                            "metal graph SWA layer window exceeds shared KV source window"
                                .to_owned(),
                        ));
                    }
                }
                let l_q_dim = cfg.num_q_heads * l_head_dim;
                let l_q_out_dim = if cfg.attn_output_gate != 0 {
                    l_q_dim * 2
                } else {
                    l_q_dim
                };
                let l_kv_dim = l_kv_heads * l_head_dim;
                q.validate(l_q_out_dim, h, cfg.group_size, "q_proj")?;
                if layer.kv_source_layer < 0 {
                    k.validate(l_kv_dim, h, cfg.group_size, "k_proj")?;
                    v.validate(l_kv_dim, h, cfg.group_size, "v_proj")?;
                }
                o.validate(h, l_q_dim, cfg.group_size, "o_proj")?;
                let mut need_qn = l_head_dim;
                let mut need_kn = l_head_dim;
                if let Some(ext) = layer_ext {
                    if let Some(sinks) = ext.attn_sinks
                        && (sinks.len() < cfg.num_q_heads || sinks.iter().any(|v| v.is_nan()))
                    {
                        return Err(HalError::InvalidArgument(
                            "metal graph attn_sinks length < num_q_heads or contains NaN"
                                .to_owned(),
                        ));
                    }
                    if ext.q_norm_len != 0 {
                        if q_norm.is_none()
                            || (ext.q_norm_len != l_head_dim && ext.q_norm_len != l_q_dim)
                        {
                            return Err(HalError::InvalidArgument(
                                "metal graph invalid q_norm_len for FullAttention".to_owned(),
                            ));
                        }
                        need_qn = ext.q_norm_len;
                    }
                    if ext.k_norm_len != 0 {
                        if k_norm.is_none()
                            || (ext.k_norm_len != l_head_dim && ext.k_norm_len != l_kv_dim)
                        {
                            return Err(HalError::InvalidArgument(
                                "metal graph invalid k_norm_len for FullAttention".to_owned(),
                            ));
                        }
                        need_kn = ext.k_norm_len;
                    }
                }
                if u32::try_from(need_qn).is_err()
                    || u32::try_from(need_kn).is_err()
                    || q_b.is_some_and(|b| b.len() < l_q_out_dim)
                    || k_b.is_some_and(|b| b.len() < l_kv_dim)
                    || v_b.is_some_and(|b| b.len() < l_kv_dim)
                    || o_b.is_some_and(|b| b.len() < h)
                    || q_norm.is_some_and(|n| n.len() < need_qn)
                    || k_norm.is_some_and(|n| n.len() < need_kn)
                {
                    return Err(HalError::InvalidArgument(
                        "metal graph attention bias/norm buffer too small".to_owned(),
                    ));
                }
            }
            MetalLayerKindRef::LinearAttention(gdn) => {
                let vh = cfg.gdn_num_v_heads as usize;
                let vd = cfg.gdn_v_head_dim as usize;
                let ck = cfg.gdn_conv_kernel as usize;
                gdn.in_proj_qkv
                    .validate(gdn_conv_dim, h, cfg.group_size, "gdn_in_proj_qkv")?;
                gdn.in_proj_z
                    .validate(gdn_v_dim, h, cfg.group_size, "gdn_in_proj_z")?;
                gdn.in_proj_a
                    .validate(vh, h, cfg.group_size, "gdn_in_proj_a")?;
                gdn.in_proj_b
                    .validate(vh, h, cfg.group_size, "gdn_in_proj_b")?;
                gdn.out_proj
                    .validate(h, gdn_v_dim, cfg.group_size, "gdn_out_proj")?;
                if gdn.conv1d_weight.len() < gdn_conv_dim.saturating_mul(ck)
                    || gdn.a_log.len() < vh
                    || gdn.dt_bias.len() < vh
                    || gdn.gdn_norm_weight.len() < vd
                {
                    return Err(HalError::InvalidArgument(
                        "metal graph GDN FP32 parameter buffer too small".to_owned(),
                    ));
                }
            }
        }
        if cfg.moe_num_experts > 0
            && let Some(moe) = layer.gemma4_moe
        {
            ext::validate_phase2a_moe(cfg, &moe, h)?;
        }
        if cfg.ple_dim > 0
            && let Some(ple) = layer.gemma4_ple
        {
            ple.gate
                .validate(cfg.ple_dim as usize, h, cfg.group_size, "ple_gate")?;
            ple.proj
                .validate(h, cfg.ple_dim as usize, cfg.group_size, "ple_proj")?;
            if ple.post_norm.len() < h {
                return Err(HalError::InvalidArgument(
                    "metal graph layer ple_post_norm buffer too small".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn build_raw_layer_desc(layer: &MetalGraphLayerRef<'_>) -> RawLayerDesc {
    build_raw_layer_desc_inner(None, layer, None)
}

#[cfg(test)]
pub(super) fn build_raw_layer_desc_with_ext(
    cfg: &MetalGraphConfig<'_>,
    layer: &MetalGraphLayerRef<'_>,
    ext: &MetalLayerPhase2cExt<'_>,
) -> RawLayerDesc {
    build_raw_layer_desc_inner(Some(cfg), layer, Some(ext))
}

fn build_raw_layer_desc_inner(
    cfg: Option<&MetalGraphConfig<'_>>,
    layer: &MetalGraphLayerRef<'_>,
    ext: Option<&MetalLayerPhase2cExt<'_>>,
) -> RawLayerDesc {
    let mut slot_quant_types = [0u32; 12];
    let mut raw_mask = 0u32;
    let ext::MlpAndMoeRaw {
        gate_w,
        gate_s,
        up_w,
        up_s,
        down_w,
        down_s,
        moe_is_w4,
        mut moe_quant_mode,
        mut moe_ggml_type,
        mut moe_down_quant_type,
    } = ext::populate_mlp_and_moe_raw(layer, &mut slot_quant_types, &mut raw_mask);

    if let Some(e) = ext
        && e.moe_external_tiered
    {
        let gu_id = e.moe_ggml_type.map_or(0, GgmlQuantKind::ggml_type_id);
        let dn_id = e.moe_down_ggml_type.map_or(gu_id, GgmlQuantKind::ggml_type_id);
        moe_ggml_type = gu_id;
        moe_quant_mode = pack_slot_quant(METAL_QUANT_GGML, gu_id);
        moe_down_quant_type = pack_slot_quant(METAL_QUANT_GGML, dn_id);
    }

    let moe_router_proj_w = ext
        .and_then(|e| e.moe_router_proj_w)
        .map_or_else(
            || {
                layer
                    .gemma4_moe
                    .map_or(ptr::null(), |m| m.router_proj_w.as_ptr())
            },
            <[f32]>::as_ptr,
        );
    let moe_per_expert_scale = ext
        .and_then(|e| e.moe_per_expert_scale)
        .map_or_else(
            || {
                layer.gemma4_moe.map_or(ptr::null(), |m| {
                    if m.per_expert_scale.is_empty() {
                        ptr::null()
                    } else {
                        m.per_expert_scale.as_ptr()
                    }
                })
            },
            <[f32]>::as_ptr,
        );
    let moe_router_bias = ext
        .and_then(|e| e.moe_e_score_correction_bias)
        .map_or_else(
            || {
                layer
                    .gemma4_moe
                    .and_then(|m| m.router_bias)
                    .map_or(ptr::null(), <[f32]>::as_ptr)
            },
            <[f32]>::as_ptr,
        );
    let moe_shared_expert_gate = ext
        .and_then(|e| e.moe_shared_expert_gate)
        .map_or_else(
            || {
                layer
                    .gemma4_moe
                    .and_then(|m| m.shared_expert_gate)
                    .map_or(ptr::null(), <[f32]>::as_ptr)
            },
            <[f32]>::as_ptr,
        );

    let mut desc = RawLayerDesc {
        layer_kind: LAYER_KIND_FULL_ATTN,
        sliding_window: 0,
        weight_quant_mask: raw_mask,
        num_kv_heads: 0,
        head_dim: 0,
        partial_rotary_dim: u32::MAX,
        rope_theta: 0.0,
        layer_scalar: layer.layer_scalar,
        input_norm: layer.input_norm.as_ptr(),
        q_w: ptr::null(),
        q_s: ptr::null(),
        q_b: ptr::null(),
        k_w: ptr::null(),
        k_s: ptr::null(),
        k_b: ptr::null(),
        v_w: ptr::null(),
        v_s: ptr::null(),
        v_b: ptr::null(),
        o_w: ptr::null(),
        o_s: ptr::null(),
        o_b: ptr::null(),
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
        post_attn_norm: layer.post_attn_norm.as_ptr(),
        attn_post_norm: layer.attn_post_norm.map_or(ptr::null(), <[f32]>::as_ptr),
        mlp_post_norm: layer.mlp_post_norm.map_or(ptr::null(), <[f32]>::as_ptr),
        gate_w,
        gate_s,
        up_w,
        up_s,
        down_w,
        down_s,
        moe_router_proj_w,
        moe_router_scale: layer.gemma4_moe.map_or(ptr::null(), |m| {
            if m.router_scale.is_empty() {
                ptr::null()
            } else {
                m.router_scale.as_ptr()
            }
        }),
        moe_per_expert_scale,
        moe_pre_norm_2: layer.gemma4_moe.map_or(ptr::null(), |m| {
            if m.pre_norm_2.is_empty() {
                ptr::null()
            } else {
                m.pre_norm_2.as_ptr()
            }
        }),
        moe_post_norm_1: layer.gemma4_moe.map_or(ptr::null(), |m| {
            if m.post_norm_1.is_empty() {
                ptr::null()
            } else {
                m.post_norm_1.as_ptr()
            }
        }),
        moe_post_norm_2: layer.gemma4_moe.map_or(ptr::null(), |m| {
            if m.post_norm_2.is_empty() {
                ptr::null()
            } else {
                m.post_norm_2.as_ptr()
            }
        }),
        moe_gate_up_w: layer
            .gemma4_moe
            .map_or(ptr::null(), |m| m.gate_up_w.as_ptr()),
        moe_gate_up_s: layer
            .gemma4_moe
            .map_or(ptr::null(), |m| m.gate_up_s.as_ptr()),
        moe_down_w: layer
            .gemma4_moe
            .map_or(ptr::null(), |m| m.down_w.as_ptr()),
        moe_down_s: layer
            .gemma4_moe
            .map_or(ptr::null(), |m| m.down_s.as_ptr()),
        moe_is_w4,
        moe_down_wht: layer.gemma4_moe.map_or(1, |m| m.down_wht),
        inter_dim: layer.inter_dim,
        kv_source_layer: layer.kv_source_layer,
        ple_gate_w: layer
            .gemma4_ple
            .map_or(ptr::null(), |p| p.gate.raw_parts().0),
        ple_gate_s: layer
            .gemma4_ple
            .map_or(ptr::null(), |p| p.gate.raw_parts().1),
        ple_gate_w4: layer
            .gemma4_ple
            .map_or(0, |p| p.gate.slot_quant_code()),
        ple_proj_w: layer
            .gemma4_ple
            .map_or(ptr::null(), |p| p.proj.raw_parts().0),
        ple_proj_s: layer
            .gemma4_ple
            .map_or(ptr::null(), |p| p.proj.raw_parts().1),
        ple_proj_w4: layer
            .gemma4_ple
            .map_or(0, |p| p.proj.slot_quant_code()),
        ple_post_norm: layer
            .gemma4_ple
            .map_or(ptr::null(), |p| p.post_norm.as_ptr()),
        slot_quant_types,
        moe_quant_mode,
        moe_ggml_type,
        moe_down_quant_type,
        moe_has_dense_mlp: u32::from(layer.moe_has_dense_mlp),
        moe_router_bias,
        moe_shared_expert_gate,
        attn_sinks: ext.and_then(|e| e.attn_sinks).map_or(ptr::null(), <[f32]>::as_ptr),
        q_norm_len: 0,
        k_norm_len: 0,
        moe_external_tiered: u32::from(ext.is_some_and(|e| e.moe_external_tiered)),
        moe_split_gate_up: u32::from(ext.is_some_and(|e| e.moe_split_gate_up)),
        moe_up_ggml_type: ext
            .and_then(|e| e.moe_up_ggml_type)
            .map_or(0, GgmlQuantKind::ggml_type_id),
        moe_interleaved_gate_up: u32::from(ext.is_some_and(|e| e.moe_interleaved_gate_up)),
        moe_gate_bias: ext
            .and_then(|e| e.moe_gate_bias)
            .map_or(ptr::null(), <[f32]>::as_ptr),
        moe_up_bias: ext
            .and_then(|e| e.moe_up_bias)
            .map_or(ptr::null(), <[f32]>::as_ptr),
        moe_down_bias: ext
            .and_then(|e| e.moe_down_bias)
            .map_or(ptr::null(), <[f32]>::as_ptr),
        moe_router_linear_bias: ext
            .and_then(|e| e.moe_router_linear_bias)
            .map_or(ptr::null(), <[f32]>::as_ptr),
    };

    match layer.kind {
        MetalLayerKindRef::FullAttention {
            q,
            q_b,
            k,
            k_b,
            v,
            v_b,
            o,
            o_b,
            q_norm,
            k_norm,
            sliding_window,
            num_kv_heads,
            head_dim,
            partial_rotary_dim,
            rope_theta,
        } => {
            let (qw, qs, qc) = q.raw_parts();
            let (kw, ks, kc) = k.raw_parts();
            let (vw, vs, vc) = v.raw_parts();
            let (ow, os, oc) = o.raw_parts();
            desc.layer_kind = LAYER_KIND_FULL_ATTN;
            desc.sliding_window = sliding_window;
            desc.num_kv_heads = num_kv_heads;
            desc.head_dim = head_dim;
            desc.partial_rotary_dim = partial_rotary_dim.unwrap_or(u32::MAX);
            desc.rope_theta = rope_theta;
            desc.weight_quant_mask |= (qc << (SLOT_Q * 2))
                | (kc << (SLOT_K * 2))
                | (vc << (SLOT_V * 2))
                | (oc << (SLOT_O * 2));
            desc.slot_quant_types[SLOT_Q as usize] = q.slot_quant_code();
            desc.slot_quant_types[SLOT_K as usize] = k.slot_quant_code();
            desc.slot_quant_types[SLOT_V as usize] = v.slot_quant_code();
            desc.slot_quant_types[SLOT_O as usize] = o.slot_quant_code();
            desc.q_w = qw;
            desc.q_s = qs;
            desc.q_b = q_b.map_or(ptr::null(), <[f32]>::as_ptr);
            desc.k_w = kw;
            desc.k_s = ks;
            desc.k_b = k_b.map_or(ptr::null(), <[f32]>::as_ptr);
            desc.v_w = vw;
            desc.v_s = vs;
            desc.v_b = v_b.map_or(ptr::null(), <[f32]>::as_ptr);
            desc.o_w = ow;
            desc.o_s = os;
            desc.o_b = o_b.map_or(ptr::null(), <[f32]>::as_ptr);
            desc.q_norm = q_norm.map_or(ptr::null(), <[f32]>::as_ptr);
            desc.k_norm = k_norm.map_or(ptr::null(), <[f32]>::as_ptr);
            let l_hd = if head_dim > 0 {
                head_dim as usize
            } else {
                cfg.map_or(0, |c| c.head_dim)
            };
            let l_kvh = if num_kv_heads > 0 {
                num_kv_heads as usize
            } else {
                cfg.map_or(0, |c| c.num_kv_heads)
            };
            let l_q_dim = cfg.map_or(0, |c| c.num_q_heads.saturating_mul(l_hd));
            let l_kv_dim = l_kvh.saturating_mul(l_hd);
            if let Some(qn) = q_norm {
                let explicit = ext.map_or(0, |e| e.q_norm_len);
                desc.q_norm_len = if explicit > 0 {
                    explicit as u32
                } else if l_q_dim > 0 && l_hd > 0 && qn.len() == l_q_dim && l_q_dim != l_hd {
                    l_q_dim as u32
                } else {
                    l_hd as u32
                };
            }
            if let Some(kn) = k_norm {
                let explicit = ext.map_or(0, |e| e.k_norm_len);
                desc.k_norm_len = if explicit > 0 {
                    explicit as u32
                } else if l_kv_dim > 0 && l_hd > 0 && kn.len() == l_kv_dim && l_kv_dim != l_hd {
                    l_kv_dim as u32
                } else {
                    l_hd as u32
                };
            }
        }
        MetalLayerKindRef::LinearAttention(gdn) => {
            let (qkvw, qkvs, qkvc) = gdn.in_proj_qkv.raw_parts();
            let (zw, zs, zc) = gdn.in_proj_z.raw_parts();
            let (aw, a_s, ac) = gdn.in_proj_a.raw_parts();
            let (bw, bs, bc) = gdn.in_proj_b.raw_parts();
            let (ow, os, oc) = gdn.out_proj.raw_parts();
            desc.layer_kind = LAYER_KIND_LINEAR_GDN;
            desc.weight_quant_mask |= (qkvc << (SLOT_GDN_QKV * 2))
                | (zc << (SLOT_GDN_Z * 2))
                | (ac << (SLOT_GDN_A * 2))
                | (bc << (SLOT_GDN_B * 2))
                | (oc << (SLOT_GDN_OUT * 2));
            desc.slot_quant_types[SLOT_GDN_QKV as usize] = gdn.in_proj_qkv.slot_quant_code();
            desc.slot_quant_types[SLOT_GDN_Z as usize] = gdn.in_proj_z.slot_quant_code();
            desc.slot_quant_types[SLOT_GDN_A as usize] = gdn.in_proj_a.slot_quant_code();
            desc.slot_quant_types[SLOT_GDN_B as usize] = gdn.in_proj_b.slot_quant_code();
            desc.slot_quant_types[SLOT_GDN_OUT as usize] = gdn.out_proj.slot_quant_code();
            desc.gdn_in_proj_qkv_w = qkvw;
            desc.gdn_in_proj_qkv_s = qkvs;
            desc.gdn_in_proj_z_w = zw;
            desc.gdn_in_proj_z_s = zs;
            desc.gdn_in_proj_a_w = aw;
            desc.gdn_in_proj_a_s = a_s;
            desc.gdn_in_proj_b_w = bw;
            desc.gdn_in_proj_b_s = bs;
            desc.gdn_out_proj_w = ow;
            desc.gdn_out_proj_s = os;
            desc.gdn_conv1d_weight = gdn.conv1d_weight.as_ptr();
            desc.gdn_a_log = gdn.a_log.as_ptr();
            desc.gdn_dt_bias = gdn.dt_bias.as_ptr();
            desc.gdn_norm_weight = gdn.gdn_norm_weight.as_ptr();
        }
    }
    desc
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) enum OwnedWeight {
        W8(Vec<i8>, Vec<f32>, usize, usize, usize),
        W4(Vec<u8>, Vec<f32>, usize, usize, usize),
        Fp8(Vec<u8>, Vec<f32>, usize, usize, usize, bool),
        Nvfp4(Vec<u8>, Vec<f32>, usize, usize, usize),
    }

    impl OwnedWeight {
        pub(super) fn as_ref(&self) -> MetalWeightRef<'_> {
            match self {
                Self::W8(w, s, ..) => MetalWeightRef::W8(w, s),
                Self::W4(w, s, ..) => MetalWeightRef::W4(w, s),
                Self::Fp8(w, s, _, _, _, ue8m0) => MetalWeightRef::Fp8 {
                    weights: w,
                    scales: s,
                    ue8m0: *ue8m0,
                },
                Self::Nvfp4(w, s, ..) => MetalWeightRef::Nvfp4 {
                    weights: w,
                    scales: s,
                },
            }
        }
    }

    fn adaptive_wht_blk(in_dim: usize, max_blk: usize) -> usize {
        if max_blk <= 1 || in_dim == 0 {
            return 1;
        }
        if in_dim.is_multiple_of(max_blk) {
            return max_blk;
        }
        for b in [128usize, 64, 32] {
            if b <= max_blk && in_dim.is_multiple_of(b) {
                return b;
            }
        }
        1
    }

    fn cpu_wht_inplace(blk_sz: usize, data: &mut [f32]) {
        if blk_sz <= 1 || !data.len().is_multiple_of(blk_sz) {
            return;
        }
        let inv = 1.0f32 / (blk_sz as f32).sqrt();
        for blk in data.chunks_exact_mut(blk_sz) {
            let mut step = 1usize;
            while step < blk_sz {
                for i in (0..blk_sz).step_by(step << 1) {
                    for j in i..i + step {
                        let u = blk[j];
                        let v = blk[j + step];
                        blk[j] = u + v;
                        blk[j + step] = u - v;
                    }
                }
                step <<= 1;
            }
            for x in blk.iter_mut() {
                *x *= inv;
            }
        }
    }

    pub(super) fn make_f32_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x ^= x >> 30;
                x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x ^= x >> 27;
                let norm = ((x % 2001) as f32 - 1000.0) / 1000.0;
                norm * scale
            })
            .collect()
    }

    pub(super) fn pack_weight(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        max_wht: usize,
        seed: usize,
        w4: bool,
    ) -> OwnedWeight {
        let raw = make_f32_vec(out_dim * in_dim, seed, 0.4);
        let wht = adaptive_wht_blk(in_dim, max_wht);
        let groups = in_dim.div_ceil(group_size);
        let mut scales = vec![0.0f32; out_dim * groups];
        let q_max = if w4 { 7.0f32 } else { 127.0f32 };
        let row_bytes = if w4 { in_dim.div_ceil(2) } else { in_dim };
        let mut bytes = vec![0u8; out_dim * row_bytes];

        for r in 0..out_dim {
            let mut row = raw[r * in_dim..(r + 1) * in_dim].to_vec();
            cpu_wht_inplace(wht, &mut row);
            let q_row = &mut bytes[r * row_bytes..(r + 1) * row_bytes];
            let s_row = &mut scales[r * groups..(r + 1) * groups];
            for (g, slot) in s_row.iter_mut().enumerate() {
                let st = g * group_size;
                let en = (st + group_size).min(in_dim);
                let max_a = row[st..en].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if max_a > 1e-12 { max_a / q_max } else { 1.0 };
                *slot = sc;
                let inv = 1.0 / sc;
                if w4 {
                    let mut idx = st;
                    while idx < en {
                        let q0 = ((row[idx] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                        let q1 = if idx + 1 < en {
                            ((row[idx + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8
                        } else {
                            8u8
                        };
                        q_row[idx >> 1] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        idx += 2;
                    }
                } else {
                    for j in st..en {
                        q_row[j] = ((row[j] * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                    }
                }
            }
        }
        if w4 {
            OwnedWeight::W4(bytes, scales, out_dim, in_dim, group_size)
        } else {
            let q8: Vec<i8> = bytes.into_iter().map(|b| b as i8).collect();
            OwnedWeight::W8(q8, scales, out_dim, in_dim, group_size)
        }
    }

    fn fp8_e4m3_to_f32_ref(bits: u8) -> f32 {
        let sign = u32::from((bits >> 7) & 1);
        let exp = u32::from((bits >> 3) & 0xF);
        let mant = u32::from(bits & 0x7);
        if exp == 0xF && mant == 0x7 {
            return 0.0;
        }
        if exp == 0 {
            let v = (mant as f32) * 0.001_953_125;
            return if sign != 0 { -v } else { v };
        }
        f32::from_bits((sign << 31) | ((exp + 120) << 23) | (mant << 20))
    }

    fn f32_to_fp8_e4m3_ref(val: f32) -> u8 {
        let sign = if val < 0.0 { 0x80u8 } else { 0u8 };
        let abs_v = val.abs();
        let mut best_code = 0u8;
        let mut best_err = f32::INFINITY;
        for code in 0u8..0x7Fu8 {
            let cand = fp8_e4m3_to_f32_ref(code);
            let err = (abs_v - cand).abs();
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
        if best_code == 0 { 0u8 } else { sign | best_code }
    }

    fn nvfp4_e2m1_to_f32_ref(nib: u8) -> f32 {
        const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = MAG[(nib & 0x7) as usize];
        if (nib & 0x8) != 0 { -v } else { v }
    }

    fn f32_to_nvfp4_e2m1_ref(val: f32) -> u8 {
        const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let abs_v = val.abs();
        let mut best_idx = 0u8;
        let mut best_err = f32::INFINITY;
        for (i, &m) in MAG.iter().enumerate() {
            let err = (abs_v - m).abs();
            if err < best_err {
                best_err = err;
                best_idx = i as u8;
            }
        }
        if best_idx == 0 {
            0u8
        } else if val < 0.0 {
            0x8u8 | best_idx
        } else {
            best_idx
        }
    }

    fn pack_fp8_weight(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        seed: usize,
        ue8m0: bool,
    ) -> OwnedWeight {
        let raw = make_f32_vec(out_dim * in_dim, seed, 0.4);
        let groups = in_dim.div_ceil(group_size);
        let mut scales = vec![0.0f32; out_dim * groups];
        let mut bytes = vec![0u8; out_dim * in_dim];
        for r in 0..out_dim {
            let row = &raw[r * in_dim..(r + 1) * in_dim];
            let q_row = &mut bytes[r * in_dim..(r + 1) * in_dim];
            let s_row = &mut scales[r * groups..(r + 1) * groups];
            for (g, slot) in s_row.iter_mut().enumerate() {
                let st = g * group_size;
                let en = (st + group_size).min(in_dim);
                let max_a = row[st..en].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if max_a > 1e-12 { max_a / 448.0 } else { 1.0 };
                *slot = sc;
                let inv = 1.0 / sc;
                for j in st..en {
                    q_row[j] = f32_to_fp8_e4m3_ref(row[j] * inv);
                }
            }
        }
        OwnedWeight::Fp8(bytes, scales, out_dim, in_dim, group_size, ue8m0)
    }

    fn pack_nvfp4_weight(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        seed: usize,
    ) -> OwnedWeight {
        let raw = make_f32_vec(out_dim * in_dim, seed, 0.4);
        let groups = in_dim.div_ceil(group_size);
        let row_bytes = in_dim.div_ceil(2);
        let mut scales = vec![0.0f32; out_dim * groups];
        let mut bytes = vec![0u8; out_dim * row_bytes];
        for r in 0..out_dim {
            let row = &raw[r * in_dim..(r + 1) * in_dim];
            let q_row = &mut bytes[r * row_bytes..(r + 1) * row_bytes];
            let s_row = &mut scales[r * groups..(r + 1) * groups];
            for (g, slot) in s_row.iter_mut().enumerate() {
                let st = g * group_size;
                let en = (st + group_size).min(in_dim);
                let max_a = row[st..en].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if max_a > 1e-12 { max_a / 6.0 } else { 1.0 };
                *slot = sc;
                let inv = 1.0 / sc;
                let mut idx = st;
                while idx < en {
                    let q0 = f32_to_nvfp4_e2m1_ref(row[idx] * inv);
                    let q1 = if idx + 1 < en {
                        f32_to_nvfp4_e2m1_ref(row[idx + 1] * inv)
                    } else {
                        0u8
                    };
                    q_row[idx >> 1] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    idx += 2;
                }
            }
        }
        OwnedWeight::Nvfp4(bytes, scales, out_dim, in_dim, group_size)
    }

    fn cpu_gemv(w: &OwnedWeight, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        match w {
            OwnedWeight::W8(qw, s, out_d, in_d, gs) => {
                let groups = in_d.div_ceil(*gs);
                (0..*out_d)
                    .map(|r| {
                        let mut acc = 0.0f32;
                        for g in 0..groups {
                            let st = g * gs;
                            let en = (st + gs).min(*in_d);
                            let part: f32 = (st..en).map(|j| f32::from(qw[r * in_d + j]) * x[j]).sum();
                            acc += part * s[r * groups + g];
                        }
                        acc + bias.map_or(0.0, |b| b[r])
                    })
                    .collect()
            }
            OwnedWeight::W4(qw, s, out_d, in_d, gs) => {
                let row_bytes = in_d.div_ceil(2);
                let groups = in_d.div_ceil(*gs);
                (0..*out_d)
                    .map(|r| {
                        let mut acc = 0.0f32;
                        for g in 0..groups {
                            let st = g * gs;
                            let en = (st + gs).min(*in_d);
                            let mut part = 0.0f32;
                            for j in st..en {
                                let b = qw[r * row_bytes + (j >> 1)];
                                let nib = if (j & 1) == 0 { b & 0x0F } else { b >> 4 };
                                part += ((i32::from(nib) - 8) as f32) * x[j];
                            }
                            acc += part * s[r * groups + g];
                        }
                        acc + bias.map_or(0.0, |b| b[r])
                    })
                    .collect()
            }
            OwnedWeight::Fp8(qw, s, out_d, in_d, gs, _) => {
                let groups = in_d.div_ceil(*gs);
                (0..*out_d)
                    .map(|r| {
                        let mut acc = 0.0f32;
                        for g in 0..groups {
                            let st = g * gs;
                            let en = (st + gs).min(*in_d);
                            let part: f32 = (st..en)
                                .map(|j| fp8_e4m3_to_f32_ref(qw[r * in_d + j]) * x[j])
                                .sum();
                            acc += part * s[r * groups + g];
                        }
                        acc + bias.map_or(0.0, |b| b[r])
                    })
                    .collect()
            }
            OwnedWeight::Nvfp4(qw, s, out_d, in_d, gs) => {
                let row_bytes = in_d.div_ceil(2);
                let groups = in_d.div_ceil(*gs);
                (0..*out_d)
                    .map(|r| {
                        let mut acc = 0.0f32;
                        for g in 0..groups {
                            let st = g * gs;
                            let en = (st + gs).min(*in_d);
                            let mut part = 0.0f32;
                            for j in st..en {
                                let b = qw[r * row_bytes + (j >> 1)];
                                let nib = if (j & 1) == 0 { b & 0x0F } else { b >> 4 };
                                part += nvfp4_e2m1_to_f32_ref(nib) * x[j];
                            }
                            acc += part * s[r * groups + g];
                        }
                        acc + bias.map_or(0.0, |b| b[r])
                    })
                    .collect()
            }
        }
    }

    fn cpu_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
        x.iter().zip(w.iter()).map(|(xv, wv)| xv * inv * wv).collect()
    }

    pub(super) struct OwnedAttnLayer {
        input_norm: Vec<f32>,
        q: OwnedWeight,
        q_b: Option<Vec<f32>>,
        k: OwnedWeight,
        k_b: Option<Vec<f32>>,
        v: OwnedWeight,
        v_b: Option<Vec<f32>>,
        o: OwnedWeight,
        o_b: Option<Vec<f32>>,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        sliding_window: u32,
        partial_rotary_dim: Option<u32>,
        post_attn_norm: Vec<f32>,
        gate: OwnedWeight,
        up: OwnedWeight,
        down: OwnedWeight,
    }

    pub(super) struct OwnedGdnLayer {
        input_norm: Vec<f32>,
        in_qkv: OwnedWeight,
        in_z: OwnedWeight,
        in_a: OwnedWeight,
        in_b: OwnedWeight,
        out_proj: OwnedWeight,
        conv1d_weight: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gdn_norm_weight: Vec<f32>,
        post_attn_norm: Vec<f32>,
        gate: OwnedWeight,
        up: OwnedWeight,
        down: OwnedWeight,
    }

    pub(super) enum OwnedLayer {
        Attn(OwnedAttnLayer),
        Gdn(OwnedGdnLayer),
    }

    impl OwnedLayer {
        pub(super) fn as_ref(&self) -> MetalGraphLayerRef<'_> {
            match self {
                Self::Attn(a) => MetalGraphLayerRef {
                    input_norm: &a.input_norm,
                    kind: MetalLayerKindRef::FullAttention {
                        q: a.q.as_ref(),
                        q_b: a.q_b.as_deref(),
                        k: a.k.as_ref(),
                        k_b: a.k_b.as_deref(),
                        v: a.v.as_ref(),
                        v_b: a.v_b.as_deref(),
                        o: a.o.as_ref(),
                        o_b: a.o_b.as_deref(),
                        q_norm: a.q_norm.as_deref(),
                        k_norm: a.k_norm.as_deref(),
                        sliding_window: a.sliding_window,
                        num_kv_heads: 0,
                        head_dim: 0,
                        partial_rotary_dim: a.partial_rotary_dim,
                        rope_theta: 0.0,
                    },
                    post_attn_norm: &a.post_attn_norm,
                    attn_post_norm: None,
                    mlp_post_norm: None,
                    layer_scalar: 1.0,
                    inter_dim: 0,
                    kv_source_layer: -1,
                    moe_has_dense_mlp: true,
                    gate: Some(a.gate.as_ref()),
                    up: Some(a.up.as_ref()),
                    down: Some(a.down.as_ref()),
                    gemma4_moe: None,
                    gemma4_ple: None,
                },
                Self::Gdn(g) => MetalGraphLayerRef {
                    input_norm: &g.input_norm,
                    kind: MetalLayerKindRef::LinearAttention(MetalGdnLayerRef {
                        in_proj_qkv: g.in_qkv.as_ref(),
                        in_proj_z: g.in_z.as_ref(),
                        in_proj_a: g.in_a.as_ref(),
                        in_proj_b: g.in_b.as_ref(),
                        out_proj: g.out_proj.as_ref(),
                        conv1d_weight: &g.conv1d_weight,
                        a_log: &g.a_log,
                        dt_bias: &g.dt_bias,
                        gdn_norm_weight: &g.gdn_norm_weight,
                    }),
                    post_attn_norm: &g.post_attn_norm,
                    attn_post_norm: None,
                    mlp_post_norm: None,
                    layer_scalar: 1.0,
                    inter_dim: 0,
                    kv_source_layer: -1,
                    moe_has_dense_mlp: true,
                    gate: Some(g.gate.as_ref()),
                    up: Some(g.up.as_ref()),
                    down: Some(g.down.as_ref()),
                    gemma4_moe: None,
                    gemma4_ple: None,
                },
            }
        }
    }

    fn run_cpu_reference(
        cfg: &MetalGraphConfig<'_>,
        embed: &[f32],
        final_norm: &[f32],
        lm_head: Option<&OwnedWeight>,
        layers: &[OwnedLayer],
        tokens: &[u32],
    ) -> Vec<f32> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let key_dim = (cfg.gdn_num_k_heads * cfg.gdn_k_head_dim) as usize;
        let val_dim = (cfg.gdn_num_v_heads * cfg.gdn_v_head_dim) as usize;
        let conv_dim = 2 * key_dim + val_dim;
        let state_len = (cfg.gdn_conv_kernel as usize).saturating_sub(1);
        let mut k_caches = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; layers.len()];
        let mut v_caches = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; layers.len()];
        let mut conv_states = vec![vec![0.0f32; conv_dim * state_len]; layers.len()];
        let mut ssm_states = vec![
            vec![0.0f32; (cfg.gdn_num_v_heads * cfg.gdn_k_head_dim * cfg.gdn_v_head_dim) as usize];
            layers.len()
        ];
        let mut last_logits = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = embed[tok as usize * h..(tok as usize + 1) * h].to_vec();
            for (li, layer) in layers.iter().enumerate() {
                match layer {
                    OwnedLayer::Attn(a) => {
                        let mut norm = cpu_rmsnorm(&x, &a.input_norm, cfg.rms_norm_eps);
                        cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut norm);
                        let q_raw = cpu_gemv(&a.q, &norm, a.q_b.as_deref());
                        let (mut q, attn_gate) = if cfg.attn_output_gate != 0 {
                            let mut qv = vec![0.0f32; q_dim];
                            let mut gv = vec![0.0f32; q_dim];
                            for hd in 0..cfg.num_q_heads {
                                let src = &q_raw[hd * cfg.head_dim * 2..(hd + 1) * cfg.head_dim * 2];
                                qv[hd * cfg.head_dim..(hd + 1) * cfg.head_dim]
                                    .copy_from_slice(&src[..cfg.head_dim]);
                                gv[hd * cfg.head_dim..(hd + 1) * cfg.head_dim]
                                    .copy_from_slice(&src[cfg.head_dim..]);
                            }
                            (qv, Some(gv))
                        } else {
                            (q_raw, None)
                        };
                        let mut k = cpu_gemv(&a.k, &norm, a.k_b.as_deref());
                        let v = cpu_gemv(&a.v, &norm, a.v_b.as_deref());

                        let eff_rot_raw = match a.partial_rotary_dim {
                            Some(u32::MAX) | None => cfg.partial_rotary_dim,
                            Some(r) => r,
                        };
                        let is_nope = eff_rot_raw == METAL_PARTIAL_ROTARY_NOPE;
                        let rot = if is_nope {
                            0
                        } else if eff_rot_raw > 0 && (eff_rot_raw as usize) < cfg.head_dim {
                            eff_rot_raw as usize
                        } else {
                            cfg.head_dim
                        };
                        let half_r = rot / 2;
                        for (heads, vec, qk_n) in [
                            (cfg.num_q_heads, &mut q, a.q_norm.as_deref()),
                            (cfg.num_kv_heads, &mut k, a.k_norm.as_deref()),
                        ] {
                            for hd in 0..heads {
                                let sl = &mut vec[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                                if let Some(nw) = qk_n {
                                    let normed = cpu_rmsnorm(sl, nw, cfg.rms_norm_eps);
                                    sl.copy_from_slice(&normed);
                                }
                                if !is_nope {
                                    for i in 0..half_r {
                                        let freq =
                                            1.0 / cfg.rope_theta.powf((2 * i) as f32 / rot as f32);
                                        let ang = pos as f32 * freq;
                                        let (s, c) = ang.sin_cos();
                                        let x0 = sl[i];
                                        let x1 = sl[i + half_r];
                                        sl[i] = x0 * c - x1 * s;
                                        sl[i + half_r] = x0 * s + x1 * c;
                                    }
                                }
                            }
                        }
                        k_caches[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
                        v_caches[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

                        let seq_len = pos + 1;
                        let start_t = if a.sliding_window > 0 && seq_len > a.sliding_window as usize
                        {
                            seq_len - a.sliding_window as usize
                        } else {
                            0
                        };
                        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
                        let heads_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
                        let mut attn_out = vec![0.0f32; q_dim];
                        for hd in 0..cfg.num_q_heads {
                            let kv_h = hd / heads_per_kv;
                            let qv = &q[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                            let mut scores = Vec::with_capacity(seq_len - start_t);
                            for t in start_t..seq_len {
                                let kv = &k_caches[li]
                                    [t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                                let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
                                s *= scale;
                                if cfg.attn_logit_softcap > 0.0 {
                                    s = cfg.attn_logit_softcap * (s / cfg.attn_logit_softcap).tanh();
                                }
                                scores.push(s);
                            }
                            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                            let sum_e: f32 = exps.iter().sum();
                            for (idx, t) in (start_t..seq_len).enumerate() {
                                let p = exps[idx] / sum_e;
                                let vv = &v_caches[li]
                                    [t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                                for d in 0..cfg.head_dim {
                                    attn_out[hd * cfg.head_dim + d] += p * vv[d];
                                }
                            }
                        }
                        if let Some(ref g) = attn_gate {
                            for (o, gv) in attn_out.iter_mut().zip(g.iter()) {
                                *o *= 1.0 / (1.0 + (-gv).exp());
                            }
                        }
                        cpu_wht_inplace(adaptive_wht_blk(q_dim, cfg.wht_block_size), &mut attn_out);
                        let o_out = cpu_gemv(&a.o, &attn_out, a.o_b.as_deref());
                        for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
                            *xv += *ov;
                        }
                    }
                    OwnedLayer::Gdn(g) => {
                        let mut norm = cpu_rmsnorm(&x, &g.input_norm, cfg.rms_norm_eps);
                        cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut norm);
                        let mut qkv = cpu_gemv(&g.in_qkv, &norm, None);
                        let z = cpu_gemv(&g.in_z, &norm, None);
                        let a_val = cpu_gemv(&g.in_a, &norm, None);
                        let b_val = cpu_gemv(&g.in_b, &norm, None);
                        let ck = cfg.gdn_conv_kernel as usize;
                        for c in 0..conv_dim {
                            let x_new = qkv[c];
                            let w = &g.conv1d_weight[c * ck..(c + 1) * ck];
                            let mut sum = x_new * w[ck - 1];
                            if state_len > 0 {
                                let st = &mut conv_states[li][c * state_len..(c + 1) * state_len];
                                for t in 0..state_len {
                                    sum += st[t] * w[t];
                                }
                                for t in 0..state_len - 1 {
                                    st[t] = st[t + 1];
                                }
                                st[state_len - 1] = x_new;
                            }
                            qkv[c] = sum / (1.0 + (-sum).exp());
                        }
                        let kh_cnt = cfg.gdn_num_k_heads as usize;
                        let kd = cfg.gdn_k_head_dim as usize;
                        let vh_cnt = cfg.gdn_num_v_heads as usize;
                        let vd = cfg.gdn_v_head_dim as usize;
                        let hpk = vh_cnt / kh_cnt;
                        let mut gdn_out = vec![0.0f32; val_dim];
                        for vh in 0..vh_cnt {
                            let kh = vh / hpk;
                            let q_sl = &qkv[kh * kd..(kh + 1) * kd];
                            let k_sl = &qkv[key_dim + kh * kd..key_dim + (kh + 1) * kd];
                            let v_sl = &qkv[2 * key_dim + vh * vd..2 * key_dim + (vh + 1) * vd];
                            let sq: f32 = q_sl.iter().map(|v| v * v).sum();
                            let sk: f32 = k_sl.iter().map(|v| v * v).sum();
                            let qs = 1.0 / (sq + 1e-6).sqrt() / (kd as f32).sqrt();
                            let ks = 1.0 / (sk + 1e-6).sqrt();
                            let qh: Vec<f32> = q_sl.iter().map(|v| v * qs).collect();
                            let khv: Vec<f32> = k_sl.iter().map(|v| v * ks).collect();
                            let x_sp = a_val[vh] + g.dt_bias[vh];
                            let sp = if x_sp > 20.0 { x_sp } else { (1.0 + x_sp.exp()).ln() };
                            let decay = (-g.a_log[vh].exp() * sp).exp();
                            let beta = 1.0 / (1.0 + (-b_val[vh]).exp());
                            let s_mat = &mut ssm_states[li][vh * kd * vd..(vh + 1) * kd * vd];
                            for v in 0..vd {
                                let mut kv_mem = 0.0f32;
                                for k in 0..kd {
                                    s_mat[k * vd + v] *= decay;
                                    kv_mem += s_mat[k * vd + v] * khv[k];
                                }
                                let delta = (v_sl[v] - kv_mem) * beta;
                                let mut ov = 0.0f32;
                                for k in 0..kd {
                                    s_mat[k * vd + v] += khv[k] * delta;
                                    ov += s_mat[k * vd + v] * qh[k];
                                }
                                gdn_out[vh * vd + v] = ov;
                            }
                            let oh = &mut gdn_out[vh * vd..(vh + 1) * vd];
                            let normed = cpu_rmsnorm(oh, &g.gdn_norm_weight, cfg.rms_norm_eps);
                            let zh = &z[vh * vd..(vh + 1) * vd];
                            for d in 0..vd {
                                oh[d] = normed[d] * (zh[d] / (1.0 + (-zh[d]).exp()));
                            }
                        }
                        cpu_wht_inplace(adaptive_wht_blk(val_dim, cfg.wht_block_size), &mut gdn_out);
                        let o_out = cpu_gemv(&g.out_proj, &gdn_out, None);
                        for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
                            *xv += *ov;
                        }
                    }
                }
                let (post_n, gate_w, up_w, down_w) = match layer {
                    OwnedLayer::Attn(a) => (&a.post_attn_norm, &a.gate, &a.up, &a.down),
                    OwnedLayer::Gdn(g) => (&g.post_attn_norm, &g.gate, &g.up, &g.down),
                };
                let mut m_norm = cpu_rmsnorm(&x, post_n, cfg.rms_norm_eps);
                cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut m_norm);
                let g_out = cpu_gemv(gate_w, &m_norm, None);
                let u_out = cpu_gemv(up_w, &m_norm, None);
                let mut act: Vec<f32> = g_out
                    .iter()
                    .zip(u_out.iter())
                    .map(|(&gv, &uv)| {
                        let (gc, uc) = if cfg.swiglu_limit > 0.0 {
                            (
                                gv.min(cfg.swiglu_limit),
                                uv.clamp(-cfg.swiglu_limit, cfg.swiglu_limit),
                            )
                        } else {
                            (gv, uv)
                        };
                        if (cfg.attn_flags & METAL_ATTN_FLAG_GPT_OSS_SWIGLU) != 0
                            && cfg.act_kind == METAL_ACT_SWIGLU
                        {
                            let sig = 1.0 / (1.0 + (-1.702_f32 * gc).exp());
                            (gc * sig) * (uc + 1.0)
                        } else {
                            let a = if cfg.act_kind == METAL_ACT_GEGLU {
                                let inner = 0.797_884_6_f32 * (gc + 0.044715f32 * gc * gc * gc);
                                0.5 * gc * (1.0 + inner.tanh())
                            } else {
                                gc / (1.0 + (-gc).exp())
                            };
                            a * uc
                        }
                    })
                    .collect();
                cpu_wht_inplace(
                    adaptive_wht_blk(cfg.intermediate_size, cfg.wht_block_size),
                    &mut act,
                );
                let d_out = cpu_gemv(down_w, &act, None);
                for (xv, dv) in x.iter_mut().zip(d_out.iter()) {
                    *xv += *dv;
                }
            }
            if pos + 1 == tokens.len() {
                let mut fn_x = cpu_rmsnorm(&x, final_norm, cfg.rms_norm_eps);
                last_logits = if let Some(lm) = lm_head {
                    cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut fn_x);
                    cpu_gemv(lm, &fn_x, None)
                } else {
                    (0..cfg.vocab_size)
                        .map(|v| {
                            embed[v * h..(v + 1) * h]
                                .iter()
                                .zip(fn_x.iter())
                                .map(|(e, f)| e * f)
                                .sum()
                        })
                        .collect()
                };
                if cfg.final_logit_softcap > 0.0 {
                    for lv in &mut last_logits {
                        *lv = cfg.final_logit_softcap * (*lv / cfg.final_logit_softcap).tanh();
                    }
                }
            }
        }
        last_logits
    }

    pub(super) fn make_attn_layer(cfg: &MetalGraphConfig<'_>, seed: usize, sw: u32, w4: bool, qk_norm: bool) -> OwnedLayer {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let q_out = if cfg.attn_output_gate != 0 { q_dim * 2 } else { q_dim };
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        OwnedLayer::Attn(OwnedAttnLayer {
            input_norm: vec![1.0f32; h],
            q: pack_weight(q_out, h, cfg.group_size, cfg.wht_block_size, seed + 1, w4),
            q_b: None,
            k: pack_weight(kv_dim, h, cfg.group_size, cfg.wht_block_size, seed + 2, w4),
            k_b: None,
            v: pack_weight(kv_dim, h, cfg.group_size, cfg.wht_block_size, seed + 3, w4),
            v_b: None,
            o: pack_weight(h, q_dim, cfg.group_size, cfg.wht_block_size, seed + 4, w4),
            o_b: None,
            q_norm: qk_norm.then(|| make_f32_vec(cfg.head_dim, seed + 5, 1.0)),
            k_norm: qk_norm.then(|| make_f32_vec(cfg.head_dim, seed + 6, 1.0)),
            sliding_window: sw,
            partial_rotary_dim: None,
            post_attn_norm: vec![1.0f32; h],
            gate: pack_weight(inter, h, cfg.group_size, cfg.wht_block_size, seed + 7, w4),
            up: pack_weight(inter, h, cfg.group_size, cfg.wht_block_size, seed + 8, w4),
            down: pack_weight(h, inter, cfg.group_size, cfg.wht_block_size, seed + 9, w4),
        })
    }

    pub(super) fn make_gdn_layer(cfg: &MetalGraphConfig<'_>, seed: usize, w4: bool) -> OwnedLayer {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let key_dim = (cfg.gdn_num_k_heads * cfg.gdn_k_head_dim) as usize;
        let val_dim = (cfg.gdn_num_v_heads * cfg.gdn_v_head_dim) as usize;
        let conv_dim = 2 * key_dim + val_dim;
        let vh = cfg.gdn_num_v_heads as usize;
        let vd = cfg.gdn_v_head_dim as usize;
        let ck = cfg.gdn_conv_kernel as usize;
        OwnedLayer::Gdn(OwnedGdnLayer {
            input_norm: vec![1.0f32; h],
            in_qkv: pack_weight(conv_dim, h, cfg.group_size, cfg.wht_block_size, seed + 1, w4),
            in_z: pack_weight(val_dim, h, cfg.group_size, cfg.wht_block_size, seed + 2, w4),
            in_a: pack_weight(vh, h, cfg.group_size, cfg.wht_block_size, seed + 3, w4),
            in_b: pack_weight(vh, h, cfg.group_size, cfg.wht_block_size, seed + 4, w4),
            out_proj: pack_weight(h, val_dim, cfg.group_size, cfg.wht_block_size, seed + 5, w4),
            conv1d_weight: make_f32_vec(conv_dim * ck, seed + 6, 0.25),
            a_log: make_f32_vec(vh, seed + 7, 0.5),
            dt_bias: make_f32_vec(vh, seed + 8, 0.3),
            gdn_norm_weight: make_f32_vec(vd, seed + 9, 1.0),
            post_attn_norm: vec![1.0f32; h],
            gate: pack_weight(inter, h, cfg.group_size, cfg.wht_block_size, seed + 10, w4),
            up: pack_weight(inter, h, cfg.group_size, cfg.wht_block_size, seed + 11, w4),
            down: pack_weight(h, inter, cfg.group_size, cfg.wht_block_size, seed + 12, w4),
        })
    }

    fn verify_gpu_vs_cpu(
        cfg: MetalGraphConfig<'_>,
        layers: &[OwnedLayer],
        lm_head: Option<&OwnedWeight>,
        tokens: &[u32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 99, 0.25);
        let final_norm = vec![1.0f32; cfg.hidden_size];
        let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
        let lm_ref = lm_head.map(OwnedWeight::as_ref);
        let graph = match MetalCausalGraph::create(cfg, &embed, &final_norm, lm_ref, &layer_refs) {
            Ok(g) => g,
            Err(HalError::Unavailable(_)) if cfg!(not(target_os = "macos")) => return Ok(()),
            Err(e) => return Err(Box::new(e)),
        };

        let cpu_logits = run_cpu_reference(&cfg, &embed, &final_norm, lm_head, layers, tokens);
        let mut gpu_logits = vec![0.0f32; cfg.vocab_size];
        let gpu_arg = if tokens.len() > 1 {
            let p_len = tokens.len() - 1;
            let _ = graph.prefill_tokens(&tokens[..p_len], 0, None)?;
            graph.forward_token(tokens[p_len], p_len, Some(&mut gpu_logits))?
        } else {
            graph.forward_token(tokens[0], 0, Some(&mut gpu_logits))?
        };
        let gpu_arg2 = {
            graph.reset_kv(true);
            graph.prefill_tokens(tokens, 0, None)?
        };
        assert_eq!(gpu_arg, gpu_arg2, "prefill greedy argmax mismatch");

        let mut gpu_logits_reset = vec![0.0f32; cfg.vocab_size];
        let gpu_arg_reset = {
            graph.reset_kv(false);
            graph.prefill_tokens(tokens, 0, Some(&mut gpu_logits_reset))?
        };
        assert_eq!(gpu_arg, gpu_arg_reset, "reset_kv(false) argmax mismatch");
        for (i, (a, b)) in gpu_logits.iter().zip(gpu_logits_reset.iter()).enumerate() {
            assert!(
                (a - b).abs() < 5e-4,
                "reset_kv(false) logit[{i}] mismatch: forward={a} prefill={b}"
            );
        }

        let cpu_arg = cpu_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32);
        assert_eq!(gpu_arg, cpu_arg, "argmax mismatch: gpu={gpu_arg} cpu={cpu_arg}");
        for (i, (g, c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
            assert!(
                (g - c).abs() < 8.0e-2,
                "logit[{i}] mismatch (GPU KV8 vs CPU FP32): gpu={g} cpu={c}"
            );
        }
        Ok(())
    }

    #[test]
    fn w4_hadamard_and_qwen35_full_attn_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 256,
            intermediate_size: 512,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            partial_rotary_dim: 16,
            attn_output_gate: 1,
            act_kind: METAL_ACT_SWIGLU,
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
            ..Default::default()
        };
        let layers = vec![
            make_attn_layer(&cfg, 10, 0, true, true),
            make_attn_layer(&cfg, 40, 0, true, true),
        ];
        // Test W8 untied lm_head alongside W4 layers (exercises multi-iter W4 & W8 fast paths)
        let lm_w8 = pack_weight(cfg.vocab_size, cfg.hidden_size, cfg.group_size, cfg.wht_block_size, 77, false);
        verify_gpu_vs_cpu(cfg, &layers, Some(&lm_w8), &[1, 5, 11, 2])
    }

    #[test]
    fn w4_fallback_non64_group_and_biases_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 29,
            hidden_size: 96,
            intermediate_size: 160,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 24,
            max_seq_len: 8,
            group_size: 32,
            wht_block_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            partial_rotary_dim: 0,
            attn_output_gate: 0,
            act_kind: METAL_ACT_SWIGLU,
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
            ..Default::default()
        };
        let mut layer = make_attn_layer(&cfg, 88, 0, true, true);
        if let OwnedLayer::Attn(ref mut a) = layer {
            a.q_b = Some(make_f32_vec(cfg.num_q_heads * cfg.head_dim, 91, 0.1));
            a.k_b = Some(make_f32_vec(cfg.num_kv_heads * cfg.head_dim, 92, 0.1));
            a.v_b = Some(make_f32_vec(cfg.num_kv_heads * cfg.head_dim, 93, 0.1));
            a.o_b = Some(make_f32_vec(cfg.hidden_size, 94, 0.1));
        }
        let lm_w4 = pack_weight(cfg.vocab_size, cfg.hidden_size, cfg.group_size, cfg.wht_block_size, 95, true);
        verify_gpu_vs_cpu(cfg, &[layer], Some(&lm_w4), &[4, 17, 28])
    }

    #[test]
    fn gemma4_sliding_window_geglu_softcap_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 40,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            partial_rotary_dim: 0,
            attn_output_gate: 0,
            act_kind: METAL_ACT_GEGLU,
            attn_logit_softcap: 5.0,
            final_logit_softcap: 3.0,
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
            ..Default::default()
        };
        let layers = vec![
            make_attn_layer(&cfg, 20, 2, false, true),
            make_attn_layer(&cfg, 50, 0, false, false),
        ];
        verify_gpu_vs_cpu(cfg, &layers, None, &[3, 7, 15, 2, 9])
    }

    #[test]
    fn qwen35_gdn_hybrid_and_reset_kv_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            partial_rotary_dim: 16,
            attn_output_gate: 1,
            act_kind: METAL_ACT_SWIGLU,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            gdn_conv_kernel: 4,
            gdn_num_k_heads: 2,
            gdn_k_head_dim: 16,
            gdn_num_v_heads: 4,
            gdn_v_head_dim: 16,
            embed_scale: 1.0,
            attn_flags: 0,
            moe_num_experts: 0,
            moe_top_k: 0,
            moe_inter_dim: 0,
            ple_dim: 0,
            qwen4_hc_count: 0,
            qwen4_hc_lowrank: 0,
            ..Default::default()
        };
        let layers = vec![
            make_gdn_layer(&cfg, 30, true),
            make_attn_layer(&cfg, 60, 0, true, true),
        ];
        verify_gpu_vs_cpu(cfg, &layers, None, &[2, 8, 14, 1, 6])
    }

    #[test]
    fn validate_graph_inputs_rejects_kernel_limit_overflows_and_bad_kv_sharing() {
        let base_cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            partial_rotary_dim: 0,
            attn_output_gate: 0,
            act_kind: METAL_ACT_SWIGLU,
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
            ..Default::default()
        };
        let embed = vec![0.0f32; base_cfg.vocab_size * base_cfg.hidden_size];
        let final_norm = vec![1.0f32; base_cfg.hidden_size];
        let l0 = make_attn_layer(&base_cfg, 1, 4, false, false);
        let mut l1 = make_attn_layer(&base_cfg, 20, 0, false, false);
        let l0_ref = l0.as_ref();

        // Global layer (sliding_window = 0) sharing SWA layer (sliding_window = 4) KV must fail
        let mut l1_bad_share = l1.as_ref();
        l1_bad_share.kv_source_layer = 0;
        assert!(matches!(
            validate_graph_inputs(&base_cfg, &embed, &final_norm, None, &[l0_ref, l1_bad_share]),
            Err(HalError::InvalidArgument(_))
        ));

        // Self-reference kv_source_layer == l must fail
        let mut l0_self_share = l0.as_ref();
        l0_self_share.kv_source_layer = 0;
        assert!(matches!(
            validate_graph_inputs(&base_cfg, &embed, &final_norm, None, &[l0_self_share, l1.as_ref()]),
            Err(HalError::InvalidArgument(_))
        ));

        // Fixed kernel limit rejections
        let l_valid = [make_attn_layer(&base_cfg, 1, 0, false, false), make_attn_layer(&base_cfg, 20, 0, false, false)];
        let l_valid_refs = [l_valid[0].as_ref(), l_valid[1].as_ref()];

        for bad_cfg in [
            MetalGraphConfig { gdn_conv_kernel: 10, ..base_cfg },
            MetalGraphConfig { gdn_k_head_dim: 514, ..base_cfg },
            MetalGraphConfig { qwen4_hc_lowrank: 513, ..base_cfg },
            MetalGraphConfig { moe_num_experts: 1025, moe_top_k: 2, moe_inter_dim: 64, ..base_cfg },
            MetalGraphConfig { moe_num_experts: 32, moe_top_k: 17, moe_inter_dim: 64, ..base_cfg },
            MetalGraphConfig { head_dim: 514, ..base_cfg },
        ] {
            assert!(matches!(
                validate_graph_inputs(&bad_cfg, &embed, &final_norm, None, &l_valid_refs),
                Err(HalError::InvalidArgument(_))
            ));
        }
        let _ = &mut l1;

        // Gemma4 / Qwen4 MoE slice validation
        let moe_cfg = MetalGraphConfig {
            moe_num_experts: 4,
            moe_top_k: 2,
            moe_inter_dim: 8,
            ..base_cfg
        };
        let moe_l0 = make_attn_layer(&moe_cfg, 1, 0, false, false);
        let moe_l1 = make_attn_layer(&moe_cfg, 2, 0, false, false);
        let h = moe_cfg.hidden_size;
        let ne = moe_cfg.moe_num_experts as usize;
        let mi = moe_cfg.moe_inter_dim as usize;
        let g_h = h.div_ceil(moe_cfg.group_size);
        let g_m = mi.div_ceil(moe_cfg.group_size);
        let router_proj_w = vec![0.0f32; ne * h];
        let router_scale = vec![1.0f32; h];
        let per_expert_scale = vec![1.0f32; ne];
        let pre_norm_2 = vec![1.0f32; h];
        let post_norm_1 = vec![1.0f32; h];
        let post_norm_2 = vec![1.0f32; h];
        let gate_up_w = vec![0u8; ne * 2 * mi * h.div_ceil(2)];
        let gate_up_s = vec![1.0f32; ne * 2 * mi * g_h];
        let down_w = vec![0u8; ne * h * mi.div_ceil(2)];
        let down_s = vec![1.0f32; ne * h * g_m];
        let ok_moe = MetalGemma4MoeRef {
            router_proj_w: &router_proj_w,
            router_scale: &router_scale,
            per_expert_scale: &per_expert_scale,
            pre_norm_2: &pre_norm_2,
            post_norm_1: &post_norm_1,
            post_norm_2: &post_norm_2,
            gate_up_w: &gate_up_w,
            gate_up_s: &gate_up_s,
            down_w: &down_w,
            down_s: &down_s,
            is_w4: true,
            down_wht: 1,
            ..Default::default()
        };
        let mut moe_l0_ok = moe_l0.as_ref();
        moe_l0_ok.gemma4_moe = Some(ok_moe);
        assert!(validate_graph_inputs(&moe_cfg, &embed, &final_norm, None, &[moe_l0_ok, moe_l1.as_ref()]).is_ok());

        // Short slices on any MoE buffer must be rejected
        let bad_moes = [
            MetalGemma4MoeRef { router_proj_w: &router_proj_w[..ne * h - 1], ..ok_moe },
            MetalGemma4MoeRef { router_scale: &router_scale[..h - 1], ..ok_moe },
            MetalGemma4MoeRef { per_expert_scale: &per_expert_scale[..ne - 1], ..ok_moe },
            MetalGemma4MoeRef { pre_norm_2: &pre_norm_2[..h - 1], ..ok_moe },
            MetalGemma4MoeRef { post_norm_1: &post_norm_1[..h - 1], ..ok_moe },
            MetalGemma4MoeRef { post_norm_2: &post_norm_2[..h - 1], ..ok_moe },
            MetalGemma4MoeRef { gate_up_w: &gate_up_w[..gate_up_w.len() - 1], ..ok_moe },
            MetalGemma4MoeRef { gate_up_s: &gate_up_s[..gate_up_s.len() - 1], ..ok_moe },
            MetalGemma4MoeRef { down_w: &down_w[..down_w.len() - 1], ..ok_moe },
            MetalGemma4MoeRef { down_s: &down_s[..down_s.len() - 1], ..ok_moe },
            MetalGemma4MoeRef { is_w4: false, ..ok_moe },
        ];
        for bad_moe in bad_moes {
            let mut l0_bad = moe_l0.as_ref();
            l0_bad.gemma4_moe = Some(bad_moe);
            assert!(matches!(
                validate_graph_inputs(&moe_cfg, &embed, &final_norm, None, &[l0_bad, moe_l1.as_ref()]),
                Err(HalError::InvalidArgument(_))
            ));
        }

        // Qwen4 MoE (qwen4_hc_count > 0) permits empty optional Gemma4 norm/scale slices, but rejects non-empty short ones
        let q4_moe_cfg = MetalGraphConfig { qwen4_hc_count: 2, qwen4_hc_lowrank: 4, ..moe_cfg };
        let mut l0_q4_ok = moe_l0.as_ref();
        l0_q4_ok.gemma4_moe = Some(MetalGemma4MoeRef {
            router_scale: &[],
            per_expert_scale: &[],
            pre_norm_2: &[],
            post_norm_1: &[],
            post_norm_2: &[],
            ..ok_moe
        });
        assert!(validate_graph_inputs(&q4_moe_cfg, &embed, &final_norm, None, &[l0_q4_ok, moe_l1.as_ref()]).is_ok());

        let mut l0_q4_short = moe_l0.as_ref();
        l0_q4_short.gemma4_moe = Some(MetalGemma4MoeRef {
            router_scale: &router_scale[..1],
            per_expert_scale: &[],
            pre_norm_2: &[],
            post_norm_1: &[],
            post_norm_2: &[],
            ..ok_moe
        });
        assert!(matches!(
            validate_graph_inputs(&q4_moe_cfg, &embed, &final_norm, None, &[l0_q4_short, moe_l1.as_ref()]),
            Err(HalError::InvalidArgument(_))
        ));
    }

    #[test]
    fn metal_graph_ffi_bounds_and_shadow_fail_closed() {
        let g = MetalCausalGraph {
            handle: 0,
            vocab_size: 16,
            hidden_size: 8,
            max_seq_len: 4,
            num_layers: 2,
            group_size: 4,
            ple_dim: 4,
            qwen4_hc_count: 2,
            qwen4_hc_lowrank: 4,
            has_gdn: true,
            has_sliding_window: false,
            kv_cache_dtype: PRISM_KV_DTYPE_INT8,
            kv_slot_count: 1,
            qwen4_attached: AtomicBool::new(false),
            has_gpu_ple_table: AtomicBool::new(false),
                has_gpu_embed_ggml: AtomicBool::new(false),
            qwen4_ple_embed_dim: AtomicUsize::new(0),
            qwen4_ple_total_embed_dim: AtomicUsize::new(0),
            plugin: None,
            external_moe_ctx: Mutex::new(None),
        };

        // shadow capture/rollback on invalid handle or without plugin must fail-closed
        assert!(matches!(
            g.capture_state_shadow(),
            Err(HalError::Unavailable(_) | HalError::KernelFailed(_))
        ));
        assert!(matches!(
            g.rollback_state_shadow(),
            Err(HalError::Unavailable(_) | HalError::KernelFailed(_))
        ));

        // forward_embed bounds
        assert!(matches!(
            g.forward_embed(&[0.0f32; 8], 4, None),
            Err(HalError::InvalidArgument(_))
        ));
        assert!(matches!(
            g.forward_embed(&[0.0f32; 7], 0, None),
            Err(HalError::InvalidArgument(_))
        ));

        // verify_tokens bounds (pos and vocab)
        assert!(matches!(
            g.verify_tokens(&[1, 2], 3),
            Err(HalError::InvalidArgument(_))
        ));
        assert!(matches!(
            g.verify_tokens(&[1, 16], 0),
            Err(HalError::InvalidArgument(_))
        ));

        // attach_ple / set_ple_tok slice length checks
        let small_w = vec![0i8; 10];
        let small_s = vec![1.0f32; 4];
        assert!(matches!(
            g.attach_ple(MetalWeightRef::W8(&small_w, &small_s), &[1.0f32; 4]),
            Err(HalError::InvalidArgument(_))
        ));
        let ok_w = vec![0i8; 8 * 8];
        let ok_s = vec![1.0f32; 8 * 2];
        assert!(matches!(
            g.attach_ple(MetalWeightRef::W8(&ok_w, &ok_s), &[1.0f32; 3]),
            Err(HalError::InvalidArgument(_))
        ));
        assert!(matches!(
            g.set_ple_tok(&[0.0f32; 7]),
            Err(HalError::InvalidArgument(_))
        ));

        // set_qwen4_ple_embed before attach_qwen4 (and with short slice)
        assert!(matches!(
            g.set_qwen4_ple_embed(&[0.0f32; 4]),
            Err(HalError::InvalidArgument(_))
        ));

        // attach_qwen4 slice length checks
        let norm = vec![1.0f32; 16];
        let down = vec![0.0f32; 64];
        let up = vec![0.0f32; 64];
        let inj = vec![0.0f32; 32];
        let q4_layer_bad = MetalQwen4LayerRef {
            attn_hc_norm: &norm[..15],
            attn_hc_down: &down,
            attn_hc_up: &up,
            attn_hc_inject: &inj,
            mlp_hc_norm: &norm,
            mlp_hc_down: &down,
            mlp_hc_up: &up,
            mlp_hc_inject: &inj,
            shared_expert_gate: None,
        };
        let q4_layer_ok = MetalQwen4LayerRef {
            attn_hc_norm: &norm,
            ..q4_layer_bad
        };
        assert!(matches!(
            g.attach_qwen4(&norm, &down, &up, &[q4_layer_bad, q4_layer_ok], None),
            Err(HalError::InvalidArgument(_))
        ));

        // prefill_rerank_batch doc_offsets monotonic & non-empty checks
        let mut out_h = vec![0.0f32; 16];
        assert!(matches!(
            g.prefill_rerank_batch(&[1], 0, &[2, 3], &[0, 0, 2], &mut out_h),
            Err(HalError::InvalidArgument(_))
        ));
        assert!(matches!(
            g.prefill_rerank_batch(&[1], 0, &[2, 3], &[0, 2, 1], &mut out_h),
            Err(HalError::InvalidArgument(_))
        ));
        assert!(matches!(
            g.prefill_rerank_batch(&[1], 0, &[2, 16], &[0, 1, 2], &mut out_h),
            Err(HalError::InvalidArgument(_))
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_forward_embed_verify_tokens_and_shadow_rollback()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            partial_rotary_dim: 16,
            attn_output_gate: 1,
            act_kind: METAL_ACT_SWIGLU,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            gdn_conv_kernel: 4,
            gdn_num_k_heads: 2,
            gdn_k_head_dim: 16,
            gdn_num_v_heads: 4,
            gdn_v_head_dim: 16,
            embed_scale: 1.0,
            attn_flags: 0,
            moe_num_experts: 0,
            moe_top_k: 0,
            moe_inter_dim: 0,
            ple_dim: 0,
            qwen4_hc_count: 0,
            qwen4_hc_lowrank: 0,
            ..Default::default()
        };
        let layers = [
            make_gdn_layer(&cfg, 31, true),
            make_attn_layer(&cfg, 61, 0, true, true),
        ];
        let embed: Vec<f32> = (0..cfg.vocab_size * cfg.hidden_size)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(11)) % 101) as f32 - 50.0) * 0.005)
            .collect();
        let final_norm = vec![1.0f32; cfg.hidden_size];
        let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
        let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

        // 1. Uncaptured rollback must fail-closed
        assert!(matches!(
            graph.rollback_state_shadow(),
            Err(HalError::KernelFailed(_))
        ));
        assert!(graph.supports_verify_tokens());

        // 2. forward_embed matches forward_token numerically on Metal GPU
        let tok0 = 5u32;
        let mut logits_tok = vec![0.0f32; cfg.vocab_size];
        let argmax_tok = graph.forward_token(tok0, 0, Some(&mut logits_tok))?;
        graph.reset_kv(true);
        let tok0_embed = &embed[tok0 as usize * cfg.hidden_size..(tok0 as usize + 1) * cfg.hidden_size];
        let mut logits_emb = vec![0.0f32; cfg.vocab_size];
        let argmax_emb = graph.forward_embed(tok0_embed, 0, Some(&mut logits_emb))?;
        assert_eq!(argmax_tok, argmax_emb);
        let max_diff = logits_tok
            .iter()
            .zip(&logits_emb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // embedF16 stores FP16 while forward_embed takes F32 directly; tolerate FP16 round-trip epsilon.
        assert!(max_diff < 2e-2, "forward_embed vs forward_token max_diff={max_diff}");

        // 3. verify_tokens matches sequential forward_token argmaxes
        graph.reset_kv(true);
        let seq = [3u32, 9, 12, 4];
        let mut seq_argmaxes = Vec::with_capacity(seq.len());
        for (i, &t) in seq.iter().enumerate() {
            seq_argmaxes.push(graph.forward_token(t, i, None)?);
        }
        graph.reset_kv(true);
        let verified = graph.verify_tokens(&seq, 0)?;
        assert_eq!(verified, seq_argmaxes);

        // 4. shadow_capture + speculative step + shadow_rollback restores GDN state exactly
        graph.reset_kv(true);
        let _ = graph.forward_token(2, 0, None)?;
        graph.capture_state_shadow()?;
        let mut logits_before = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(7, 1, Some(&mut logits_before))?;
        // Advance GDN state further with a wrong speculative branch
        let _ = graph.forward_token(15, 2, None)?;
        graph.rollback_state_shadow()?;
        let mut logits_after = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(7, 1, Some(&mut logits_after))?;
        let rollback_diff = logits_before
            .iter()
            .zip(&logits_after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(rollback_diff < 1e-5, "shadow rollback diff={rollback_diff}");
        Ok(())
    }

    #[test]
    fn nope_mixed_layers_with_qknorm_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            partial_rotary_dim: 16,
            attn_output_gate: 0,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };
        let mut l0 = make_attn_layer(&cfg, 101, 0, true, true);
        if let OwnedLayer::Attn(ref mut a) = l0 {
            a.partial_rotary_dim = Some(METAL_PARTIAL_ROTARY_NOPE);
        }
        let l1 = make_attn_layer(&cfg, 202, 0, true, true);
        verify_gpu_vs_cpu(cfg, &[l0, l1], None, &[2, 9, 17, 4, 11])
    }

    #[test]
    fn gpt_oss_dense_swiglu_clamp_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            act_kind: METAL_ACT_SWIGLU,
            attn_flags: METAL_ATTN_FLAG_GPT_OSS_SWIGLU,
            swiglu_limit: 1.5,
            embed_scale: 1.0,
            ..Default::default()
        };
        let layers = [make_attn_layer(&cfg, 303, 0, true, false)];
        verify_gpu_vs_cpu(cfg, &layers, None, &[3, 12, 7])
    }

    #[test]
    fn sparse_moe_shared_expert_gate_and_gpt_oss_swiglu_match_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 24,
            hidden_size: 128,
            intermediate_size: 128,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 8,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            attn_flags: METAL_ATTN_FLAG_GPT_OSS_SWIGLU,
            swiglu_limit: 1.5,
            moe_num_experts: 4,
            moe_top_k: 2,
            moe_inter_dim: 128,
            moe_mode: METAL_MOE_SPARSE_SOFTMAX,
            embed_scale: 1.0,
            ..Default::default()
        };
        let h = cfg.hidden_size;
        let mi = cfg.moe_inter_dim as usize;
        let ne = cfg.moe_num_experts as usize;
        let tk = cfg.moe_top_k as usize;
        let embed = make_f32_vec(cfg.vocab_size * h, 11, 0.2);
        let final_norm = vec![1.0f32; h];
        let attn = match make_attn_layer(&cfg, 20, 0, false, true) {
            OwnedLayer::Attn(a) => a,
            OwnedLayer::Gdn(_) => return Err("unexpected gdn".into()),
        };

        let router_proj_w = make_f32_vec(ne * h, 40, 0.08);
        let shared_gate_w = make_f32_vec(h, 41, 0.12);
        let shared_gate = pack_weight(mi, h, cfg.group_size, cfg.wht_block_size, 42, false);
        let shared_up = pack_weight(mi, h, cfg.group_size, cfg.wht_block_size, 43, false);
        let shared_down = pack_weight(h, mi, cfg.group_size, cfg.wht_block_size, 44, false);

        let gu_experts: Vec<OwnedWeight> = (0..ne)
            .map(|e| pack_weight(2 * mi, h, cfg.group_size, cfg.wht_block_size, 50 + e * 3, false))
            .collect();
        let dn_experts: Vec<OwnedWeight> = (0..ne)
            .map(|e| pack_weight(h, mi, cfg.group_size, cfg.wht_block_size, 51 + e * 3, false))
            .collect();

        let mut gate_up_w = Vec::new();
        let mut gate_up_s = Vec::new();
        for w in &gu_experts {
            let OwnedWeight::W8(qw, qs, ..) = w else {
                return Err("expected w8".into());
            };
            gate_up_w.extend(qw.iter().map(|&v| v as u8));
            gate_up_s.extend_from_slice(qs);
        }
        let mut down_w = Vec::new();
        let mut down_s = Vec::new();
        for w in &dn_experts {
            let OwnedWeight::W8(qw, qs, ..) = w else {
                return Err("expected w8".into());
            };
            down_w.extend(qw.iter().map(|&v| v as u8));
            down_s.extend_from_slice(qs);
        }

        let layer_ref = MetalGraphLayerRef {
            input_norm: &attn.input_norm,
            kind: MetalLayerKindRef::FullAttention {
                q: attn.q.as_ref(),
                q_b: None,
                k: attn.k.as_ref(),
                k_b: None,
                v: attn.v.as_ref(),
                v_b: None,
                o: attn.o.as_ref(),
                o_b: None,
                q_norm: attn.q_norm.as_deref(),
                k_norm: attn.k_norm.as_deref(),
                sliding_window: 0,
                num_kv_heads: 0,
                head_dim: 0,
                partial_rotary_dim: None,
                rope_theta: 0.0,
            },
            post_attn_norm: &attn.post_attn_norm,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: mi as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(shared_gate.as_ref()),
            up: Some(shared_up.as_ref()),
            down: Some(shared_down.as_ref()),
            gemma4_moe: Some(MetalGemma4MoeRef {
                router_proj_w: &router_proj_w,
                gate_up_w: &gate_up_w,
                gate_up_s: &gate_up_s,
                down_w: &down_w,
                down_s: &down_s,
                is_w4: false,
                down_wht: adaptive_wht_blk(mi, cfg.wht_block_size) as u32,
                shared_expert_gate: Some(&shared_gate_w),
                quant_mode: METAL_QUANT_W8,
                ..Default::default()
            }),
            gemma4_ple: None,
        };

        let graph = match MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer_ref]) {
            Ok(g) => g,
            Err(HalError::Unavailable(_)) if cfg!(not(target_os = "macos")) => return Ok(()),
            Err(e) => return Err(Box::new(e)),
        };

        // CPU reference matching decode.rs sparse MoE + shared_expert_gate + gpt-oss SwiGLU
        let tokens = [2u32, 7, 15];
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mut k_cache = vec![0.0f32; cfg.max_seq_len * kv_dim];
        let mut v_cache = vec![0.0f32; cfg.max_seq_len * kv_dim];
        let mut cpu_logits = vec![0.0f32; cfg.vocab_size];

        let act_gpt_oss = |gv: f32, uv: f32| -> f32 {
            let gc = gv.min(cfg.swiglu_limit);
            let uc = uv.clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
            let sig = 1.0 / (1.0 + (-1.702_f32 * gc).exp());
            (gc * sig) * (uc + 1.0)
        };

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = embed[tok as usize * h..(tok as usize + 1) * h].to_vec();
            let mut norm_a = cpu_rmsnorm(&x, &attn.input_norm, cfg.rms_norm_eps);
            cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut norm_a);
            let mut q = cpu_gemv(&attn.q, &norm_a, None);
            let mut k = cpu_gemv(&attn.k, &norm_a, None);
            let v = cpu_gemv(&attn.v, &norm_a, None);
            let half_r = cfg.head_dim / 2;
            for (heads, vec, qk_n) in [
                (cfg.num_q_heads, &mut q, attn.q_norm.as_deref()),
                (cfg.num_kv_heads, &mut k, attn.k_norm.as_deref()),
            ] {
                for hd in 0..heads {
                    let sl = &mut vec[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                    if let Some(nw) = qk_n {
                        let normed = cpu_rmsnorm(sl, nw, cfg.rms_norm_eps);
                        sl.copy_from_slice(&normed);
                    }
                    for i in 0..half_r {
                        let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32);
                        let (s, c) = (pos as f32 * freq).sin_cos();
                        let (x0, x1) = (sl[i], sl[i + half_r]);
                        sl[i] = x0 * c - x1 * s;
                        sl[i + half_r] = x0 * s + x1 * c;
                    }
                }
            }
            k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
            let seq_len = pos + 1;
            let scale = 1.0 / (cfg.head_dim as f32).sqrt();
            let heads_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
            let mut attn_out = vec![0.0f32; q_dim];
            for hd in 0..cfg.num_q_heads {
                let kv_h = hd / heads_per_kv;
                let qv = &q[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                let scores: Vec<f32> = (0..seq_len)
                    .map(|t| {
                        let kv = &k_cache
                            [t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                        qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for (t, &e_v) in exps.iter().enumerate() {
                    let p = e_v / sum_e;
                    let vv = &v_cache
                        [t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                    for d in 0..cfg.head_dim {
                        attn_out[hd * cfg.head_dim + d] += p * vv[d];
                    }
                }
            }
            cpu_wht_inplace(adaptive_wht_blk(q_dim, cfg.wht_block_size), &mut attn_out);
            let o_out = cpu_gemv(&attn.o, &attn_out, None);
            for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
                *xv += *ov;
            }

            let norm_raw = cpu_rmsnorm(&x, &attn.post_attn_norm, cfg.rms_norm_eps);
            let mut norm_wht = norm_raw.clone();
            cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut norm_wht);

            let router_logits: Vec<f32> = (0..ne)
                .map(|e| {
                    router_proj_w[e * h..(e + 1) * h]
                        .iter()
                        .zip(&norm_raw)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect();
            let mx = router_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = router_logits.iter().map(|v| (v - mx).exp()).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>();
            for v in &mut exps {
                *v *= inv_sum;
            }
            let mut used = vec![false; ne];
            let mut picked = Vec::with_capacity(tk);
            for _ in 0..tk {
                let mut best_e = 0usize;
                let mut best_p = f32::NEG_INFINITY;
                for e in 0..ne {
                    if !used[e] && exps[e] > best_p {
                        best_p = exps[e];
                        best_e = e;
                    }
                }
                used[best_e] = true;
                picked.push((best_e, best_p));
            }
            let top_sum: f32 = picked.iter().map(|(_, p)| *p).sum();
            let inv_top = 1.0 / top_sum;

            let mut moe_acc = vec![0.0f32; h];
            for (e, raw_w) in picked {
                let weight = raw_w * inv_top;
                let gu_out = cpu_gemv(&gu_experts[e], &norm_wht, None);
                let mut act: Vec<f32> = (0..mi)
                    .map(|j| act_gpt_oss(gu_out[j], gu_out[mi + j]))
                    .collect();
                cpu_wht_inplace(adaptive_wht_blk(mi, cfg.wht_block_size), &mut act);
                let dn_out = cpu_gemv(&dn_experts[e], &act, None);
                for (m, d) in moe_acc.iter_mut().zip(dn_out.iter()) {
                    *m += weight * d;
                }
            }

            let sg_dot: f32 = shared_gate_w.iter().zip(&norm_raw).map(|(a, b)| a * b).sum();
            let gate_scale = 1.0 / (1.0 + (-sg_dot).exp());
            let sh_g = cpu_gemv(&shared_gate, &norm_wht, None);
            let sh_u = cpu_gemv(&shared_up, &norm_wht, None);
            let mut sh_act: Vec<f32> = sh_g
                .iter()
                .zip(sh_u.iter())
                .map(|(&gv, &uv)| act_gpt_oss(gv, uv))
                .collect();
            cpu_wht_inplace(adaptive_wht_blk(mi, cfg.wht_block_size), &mut sh_act);
            let sh_down = cpu_gemv(&shared_down, &sh_act, None);
            for i in 0..h {
                moe_acc[i] += gate_scale * sh_down[i];
                x[i] += moe_acc[i];
            }

            if pos + 1 == tokens.len() {
                let fn_x = cpu_rmsnorm(&x, &final_norm, cfg.rms_norm_eps);
                for v_idx in 0..cfg.vocab_size {
                    cpu_logits[v_idx] = embed[v_idx * h..(v_idx + 1) * h]
                        .iter()
                        .zip(&fn_x)
                        .map(|(a, b)| a * b)
                        .sum();
                }
            }
        }

        let cpu_arg = cpu_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32);

        let mut gpu_logits = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(tokens[0], 0, None)?;
        let _ = graph.forward_token(tokens[1], 1, None)?;
        let gpu_arg = graph.forward_token(tokens[2], 2, Some(&mut gpu_logits))?;
        assert_eq!(gpu_arg, cpu_arg, "token argmax mismatch");
        for (i, (g, c)) in gpu_logits.iter().zip(&cpu_logits).enumerate() {
            assert!((g - c).abs() < 5e-2, "token logit[{i}] gpu={g} cpu={c}");
        }

        graph.reset_kv(true);
        let mut pf_logits = vec![0.0f32; cfg.vocab_size];
        let pf_arg = graph.prefill_tokens(&tokens, 0, Some(&mut pf_logits))?;
        assert_eq!(pf_arg, cpu_arg, "prefill argmax mismatch");
        for (i, (g, c)) in pf_logits.iter().zip(&cpu_logits).enumerate() {
            assert!((g - c).abs() < 5e-2, "prefill logit[{i}] gpu={g} cpu={c}");
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn fast_ggml_tail_rows_q4k_q6k_q80_q40_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        use crate::ggml_quant::{GgmlQuantKind, gemv_ggml_raw};
        let hidden = 512usize;
        let vocab = 13usize; // non-multiple of 8: exercises 1 full 4-row sg + 1-row tail and 4-row sg + 1-row rem<4
        let eps = 1e-6_f32;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: hidden,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 4,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: eps,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };
        let embed: Vec<f32> = (0..vocab * hidden)
            .map(|i| (((i % 15) as f32) - 7.0) * 0.125)
            .collect();
        let norm_one = vec![1.0_f32; hidden];
        let zero_q4k_h = vec![0_u8; hidden * GgmlQuantKind::Q4K.row_bytes(hidden)?];
        let zero_q4k_kv = vec![0_u8; 128 * GgmlQuantKind::Q4K.row_bytes(hidden)?];
        let zero_layer = MetalGraphLayerRef {
            input_norm: &norm_one,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h },
                q_b: None,
                k: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_kv },
                k_b: None,
                v: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_kv },
                v_b: None,
                o: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h },
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: 2,
                head_dim: 64,
                partial_rotary_dim: None,
                rope_theta: 10000.0,
            },
            post_attn_norm: &norm_one,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: hidden as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h }),
            up: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h }),
            down: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h }),
            gemma4_moe: None,
            gemma4_ple: None,
        };
        let tok = 5usize;
        let ms = embed[tok * hidden..(tok + 1) * hidden]
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            / (hidden as f32);
        let inv = 1.0_f32 / (ms + eps).sqrt();
        let f_norm: Vec<f32> = embed[tok * hidden..(tok + 1) * hidden]
            .iter()
            .map(|&v| v * inv)
            .collect();

        for kind in [
            GgmlQuantKind::Q4K,
            GgmlQuantKind::Q6K,
            GgmlQuantKind::Q80,
            GgmlQuantKind::Q40,
        ] {
            let rb = kind.row_bytes(hidden)?;
            let bb = kind.block_bytes();
            let nb = hidden / kind.block_elems();
            let mut lm_w = vec![0_u8; vocab * rb];
            for (i, b) in lm_w.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(41).wrapping_add(19)) & 0xFF) as u8;
            }
            for r in 0..vocab {
                for b in 0..nb {
                    let blk = &mut lm_w[r * rb + b * bb..r * rb + (b + 1) * bb];
                    match kind {
                        GgmlQuantKind::Q4K => {
                            blk[0] = 0x00;
                            blk[1] = 0x2C;
                            blk[2] = 0x00;
                            blk[3] = 0x28;
                        }
                        GgmlQuantKind::Q6K => {
                            blk[208] = 0x00;
                            blk[209] = 0x2C;
                        }
                        GgmlQuantKind::Q80 | GgmlQuantKind::Q40 => {
                            blk[0] = 0x00;
                            blk[1] = 0x2E;
                        }
                        _ => {}
                    }
                }
            }
            let graph = MetalCausalGraph::create(
                cfg,
                &embed,
                &norm_one,
                Some(MetalWeightRef::Ggml { kind, weights: &lm_w }),
                &[zero_layer],
            )?;
            let mut gpu_logits = vec![0.0_f32; vocab];
            let gpu_arg = graph.forward_token(tok as u32, 0, Some(&mut gpu_logits))?;
            let mut cpu_logits = vec![0.0_f32; vocab];
            gemv_ggml_raw(kind, vocab, hidden, &lm_w, &f_norm, &mut cpu_logits)?;
            let max_diff = gpu_logits
                .iter()
                .zip(&cpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let rel_ok = max_diff < 5e-4 || (max_diff / cpu_logits.iter().map(|v| v.abs()).fold(1.0_f32, f32::max)) < 1e-5;
            assert!(
                rel_ok,
                "fast GGML tail mismatch on {kind:?}: max_diff={max_diff}"
            );
            let mut cpu_arg = 0_u32;
            for (i, &val) in cpu_logits.iter().enumerate() {
                if val > cpu_logits[cpu_arg as usize] {
                    cpu_arg = i as u32;
                }
            }
            assert_eq!(gpu_arg, cpu_arg, "tail argmax mismatch on {kind:?}");
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn tied_large_vocab_w8_metal_quantizes_and_matches_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 32768,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 4,
            group_size: 64,
            wht_block_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };
        let layer = make_attn_layer(&cfg, 707, 0, false, true);
        verify_gpu_vs_cpu(cfg, &[layer], None, &[11, 2001, 19999])
    }

    #[test]
    fn vulkan_builtin_graph_vtable_has_abi210_all_entrypoints_and_clean_stubs()
    -> Result<(), Box<dyn std::error::Error>> {
        let raw_ptr = crate::vulkan::builtin_vulkan_graph_vtable_ptr()
            .ok_or("vulkan builtin graph vtable must be present")?;
        let vt = unsafe { &*raw_ptr.cast::<PrismGpuGraphVTableRaw>() };
        assert_eq!(vt.abi_version, crate::ffi::PRISM_HAL_ABI_VERSION);
        let create_fn = vt.create.ok_or("create missing")?;
        assert!(vt.destroy.is_some());
        let attach_ple_fn = vt.attach_ple.ok_or("attach_ple missing")?;
        assert!(vt.set_ple_tok.is_some());
        assert!(vt.attach_qwen4.is_some());
        assert!(vt.set_qwen4_ple_embed.is_some());
        assert!(vt.reset_kv.is_some());
        assert!(vt.forward_token.is_some());
        assert!(vt.prefill_tokens.is_some());
        assert!(vt.prefill_last_hidden.is_some());
        let prefill_rerank_fn = vt
            .prefill_rerank_batch
            .ok_or("prefill_rerank_batch missing")?;

        let ple_rc = unsafe { attach_ple_fn(0, ptr::null(), ptr::null(), 0, ptr::null()) };
        assert_eq!(ple_rc, -1);
        let rr_rc = unsafe {
            prefill_rerank_fn(
                0,
                ptr::null(),
                0,
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null_mut(),
            )
        };
        assert_eq!(rr_rc, -1);

        #[cfg(target_os = "macos")]
        {
            let h = unsafe {
                create_fn(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                )
            };
            assert_eq!(h, 0);
        }
        let _ = create_fn;
        Ok(())
    }

    #[test]
    fn phase2c_raw_layer_desc_abi_layout_and_field_population()
    -> Result<(), Box<dyn std::error::Error>> {
        let ptr_sz = std::mem::size_of::<*const f32>();
        let slot_off = std::mem::offset_of!(RawLayerDesc, slot_quant_types);
        assert_eq!(std::mem::offset_of!(RawLayerDesc, moe_quant_mode), slot_off + 48);
        assert_eq!(
            std::mem::offset_of!(RawLayerDesc, attn_sinks),
            std::mem::offset_of!(RawLayerDesc, moe_shared_expert_gate) + ptr_sz
        );
        let qn_off = std::mem::offset_of!(RawLayerDesc, q_norm_len);
        assert_eq!(qn_off, std::mem::offset_of!(RawLayerDesc, attn_sinks) + ptr_sz);
        assert_eq!(std::mem::offset_of!(RawLayerDesc, k_norm_len), qn_off + 4);
        assert_eq!(std::mem::offset_of!(RawLayerDesc, moe_external_tiered), qn_off + 8);
        assert_eq!(std::mem::offset_of!(RawLayerDesc, moe_split_gate_up), qn_off + 12);
        assert_eq!(std::mem::offset_of!(RawLayerDesc, moe_up_ggml_type), qn_off + 16);
        assert_eq!(
            std::mem::offset_of!(RawLayerDesc, moe_interleaved_gate_up),
            qn_off + 20
        );
        let gb_off = std::mem::offset_of!(RawLayerDesc, moe_gate_bias);
        assert_eq!(gb_off, qn_off + 24);
        assert_eq!(std::mem::offset_of!(RawLayerDesc, moe_up_bias), gb_off + ptr_sz);
        assert_eq!(
            std::mem::offset_of!(RawLayerDesc, moe_down_bias),
            gb_off + 2 * ptr_sz
        );
        assert_eq!(
            std::mem::offset_of!(RawLayerDesc, moe_router_linear_bias),
            gb_off + 3 * ptr_sz
        );
        assert_eq!(
            std::mem::size_of::<RawLayerDesc>(),
            gb_off + 4 * ptr_sz
        );
        let slice_stride = (ptr_sz + std::mem::size_of::<usize>() + std::mem::size_of::<u32>())
            .next_multiple_of(ptr_sz);
        assert_eq!(
            std::mem::offset_of!(PrismExternalExpertSliceRaw, up_ptr),
            slice_stride
        );
        assert_eq!(
            std::mem::offset_of!(PrismExternalExpertSliceRaw, down_ptr),
            2 * slice_stride
        );
        assert_eq!(
            std::mem::size_of::<PrismExternalExpertSliceRaw>(),
            3 * slice_stride
        );

        let cfg = MetalGraphConfig {
            vocab_size: 16,
            hidden_size: 64,
            intermediate_size: 64,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 8,
            group_size: 32,
            wht_block_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            moe_num_experts: 4,
            moe_top_k: 2,
            moe_inter_dim: 64,
            moe_mode: METAL_MOE_SIGMOID_BIAS_NOAUX_TC,
            ..Default::default()
        };
        let norm = vec![1.0_f32; cfg.hidden_size];
        let q_w = vec![0u8; 4 * 16 * GgmlQuantKind::Q80.row_bytes(cfg.hidden_size)?];
        let kv_w = vec![0u8; 2 * 16 * GgmlQuantKind::Q80.row_bytes(cfg.hidden_size)?];
        let o_w = vec![0u8; cfg.hidden_size * GgmlQuantKind::Q80.row_bytes(4 * 16)?];
        let q_norm_full = vec![1.0_f32; 4 * 16];
        let k_norm_full = vec![1.0_f32; 2 * 16];
        let sinks = vec![0.25_f32; 4];
        let router = vec![0.1_f32; 4 * 64];
        let router_lin_b = vec![0.02_f32; 4];
        let escore_b = vec![0.03_f32; 4];
        let gate_b = vec![0.04_f32; 4 * 64];
        let up_b = vec![0.05_f32; 4 * 64];
        let down_b = vec![0.06_f32; 4 * 64];
        let layer = MetalGraphLayerRef {
            input_norm: &norm,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &q_w,
                },
                q_b: None,
                k: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &kv_w,
                },
                k_b: None,
                v: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &kv_w,
                },
                v_b: None,
                o: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &o_w,
                },
                o_b: None,
                q_norm: Some(&q_norm_full),
                k_norm: Some(&k_norm_full),
                sliding_window: 0,
                num_kv_heads: 0,
                head_dim: 0,
                partial_rotary_dim: None,
                rope_theta: 0.0,
            },
            post_attn_norm: &norm,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: 0,
            kv_source_layer: -1,
            moe_has_dense_mlp: false,
            gate: None,
            up: None,
            down: None,
            gemma4_moe: None,
            gemma4_ple: None,
        };
        let phase2c = MetalLayerPhase2cExt {
            attn_sinks: Some(&sinks),
            q_norm_len: 0,
            k_norm_len: 0,
            moe_external_tiered: true,
            moe_split_gate_up: true,
            moe_ggml_type: Some(GgmlQuantKind::Mxfp4),
            moe_up_ggml_type: Some(GgmlQuantKind::Q80),
            moe_down_ggml_type: Some(GgmlQuantKind::Q6K),
            moe_interleaved_gate_up: false,
            moe_router_proj_w: Some(&router),
            moe_router_linear_bias: Some(&router_lin_b),
            moe_e_score_correction_bias: Some(&escore_b),
            moe_gate_bias: Some(&gate_b),
            moe_up_bias: Some(&up_b),
            moe_down_bias: Some(&down_b),
            ..Default::default()
        };
        let raw = build_raw_layer_desc_with_ext(&cfg, &layer, &phase2c);
        assert_eq!(raw.q_norm_len, 64);
        assert_eq!(raw.k_norm_len, 32);
        assert_eq!(raw.attn_sinks, sinks.as_ptr());
        assert_eq!(raw.moe_external_tiered, 1);
        assert_eq!(raw.moe_split_gate_up, 1);
        assert_eq!(raw.moe_interleaved_gate_up, 0);
        assert_eq!(raw.moe_ggml_type, GgmlQuantKind::Mxfp4.ggml_type_id());
        assert_eq!(raw.moe_up_ggml_type, GgmlQuantKind::Q80.ggml_type_id());
        assert_eq!(
            raw.moe_down_quant_type,
            pack_slot_quant(METAL_QUANT_GGML, GgmlQuantKind::Q6K.ggml_type_id())
        );
        assert_eq!(raw.moe_router_proj_w, router.as_ptr());
        assert_eq!(raw.moe_router_linear_bias, router_lin_b.as_ptr());
        assert_eq!(raw.moe_router_bias, escore_b.as_ptr());
        assert_eq!(raw.moe_gate_bias, gate_b.as_ptr());
        assert_eq!(raw.moe_up_bias, up_b.as_ptr());
        assert_eq!(raw.moe_down_bias, down_b.as_ptr());
        Ok(())
    }

    #[test]
    fn phase2c_ext_validation_handles_external_tiered_and_rejects_invalid()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = MetalGraphConfig {
            vocab_size: 16,
            hidden_size: 256,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 8,
            group_size: 32,
            wht_block_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            attn_flags: METAL_ATTN_FLAG_GPT_OSS_SWIGLU,
            swiglu_limit: 7.0,
            moe_num_experts: 4,
            moe_top_k: 2,
            moe_inter_dim: 256,
            moe_mode: METAL_MOE_SPARSE_SOFTMAX,
            ..Default::default()
        };
        let embed = vec![0.0_f32; cfg.vocab_size * cfg.hidden_size];
        let final_norm = vec![1.0_f32; cfg.hidden_size];
        let norm = vec![1.0_f32; cfg.hidden_size];
        let q_w = vec![0u8; 4 * 16 * GgmlQuantKind::Q80.row_bytes(cfg.hidden_size)?];
        let kv_w = vec![0u8; 2 * 16 * GgmlQuantKind::Q80.row_bytes(cfg.hidden_size)?];
        let o_w = vec![0u8; cfg.hidden_size * GgmlQuantKind::Q80.row_bytes(4 * 16)?];
        let q_norm_full = vec![1.0_f32; 4 * 16];
        let k_norm_full = vec![1.0_f32; 2 * 16];
        let sinks = vec![0.1_f32; 4];
        let router = vec![0.1_f32; 4 * cfg.hidden_size];
        let layer = MetalGraphLayerRef {
            input_norm: &norm,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &q_w,
                },
                q_b: None,
                k: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &kv_w,
                },
                k_b: None,
                v: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &kv_w,
                },
                v_b: None,
                o: MetalWeightRef::Ggml {
                    kind: GgmlQuantKind::Q80,
                    weights: &o_w,
                },
                o_b: None,
                q_norm: Some(&q_norm_full),
                k_norm: Some(&k_norm_full),
                sliding_window: 0,
                num_kv_heads: 0,
                head_dim: 0,
                partial_rotary_dim: None,
                rope_theta: 0.0,
            },
            post_attn_norm: &norm,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: 0,
            kv_source_layer: -1,
            moe_has_dense_mlp: false,
            gate: None,
            up: None,
            down: None,
            gemma4_moe: None,
            gemma4_ple: None,
        };
        let valid_ext = MetalLayerPhase2cExt {
            attn_sinks: Some(&sinks),
            q_norm_len: 4 * 16,
            k_norm_len: 2 * 16,
            moe_external_tiered: true,
            moe_split_gate_up: true,
            moe_ggml_type: Some(GgmlQuantKind::Mxfp4),
            moe_up_ggml_type: Some(GgmlQuantKind::Q4K),
            moe_down_ggml_type: Some(GgmlQuantKind::Q6K),
            moe_router_proj_w: Some(&router),
            ..Default::default()
        };
        assert!(
            validate_graph_inputs_with_ext(&cfg, &embed, &final_norm, None, &[layer], &[valid_ext])
                .is_ok()
        );

        let bad_split_interleaved = MetalLayerPhase2cExt {
            moe_interleaved_gate_up: true,
            ..valid_ext
        };
        assert!(matches!(
            validate_graph_inputs_with_ext(
                &cfg,
                &embed,
                &final_norm,
                None,
                &[layer],
                &[bad_split_interleaved],
            ),
            Err(HalError::InvalidArgument(_))
        ));

        let bad_qn = MetalLayerPhase2cExt {
            q_norm_len: 20,
            ..valid_ext
        };
        assert!(matches!(
            validate_graph_inputs_with_ext(&cfg, &embed, &final_norm, None, &[layer], &[bad_qn]),
            Err(HalError::InvalidArgument(_))
        ));

        let bad_sinks = MetalLayerPhase2cExt {
            attn_sinks: Some(&sinks[..2]),
            ..valid_ext
        };
        assert!(matches!(
            validate_graph_inputs_with_ext(&cfg, &embed, &final_norm, None, &[layer], &[bad_sinks]),
            Err(HalError::InvalidArgument(_))
        ));
        Ok(())
    }

    struct MockExternalBatch {
        gate: Vec<u8>,
        up: Vec<u8>,
        down: Vec<u8>,
        drops: Arc<AtomicUsize>,
    }

    impl ExternalExpertBatch for MockExternalBatch {
        fn len(&self) -> usize {
            1
        }

        fn slice(&self, idx: usize) -> Option<ExternalExpertSlice<'_>> {
            (idx == 0).then_some(ExternalExpertSlice {
                gate_bytes: &self.gate,
                gate_kind: GgmlQuantKind::Mxfp4,
                up: Some((&self.up, GgmlQuantKind::Q80)),
                down_bytes: &self.down,
                down_kind: GgmlQuantKind::Q6K,
            })
        }
    }

    impl Drop for MockExternalBatch {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct MockExternalProvider {
        drops: Arc<AtomicUsize>,
        fail: bool,
    }

    impl ExternalMoeProvider for MockExternalProvider {
        fn fetch_experts(
            &self,
            _layer_idx: usize,
            _expert_ids: &[u32],
        ) -> Result<Box<dyn ExternalExpertBatch>, HalError> {
            if self.fail {
                return Err(HalError::KernelFailed("mock fetch failure".to_owned()));
            }
            Ok(Box::new(MockExternalBatch {
                gate: vec![1u8; 34],
                up: vec![2u8; 68],
                down: vec![3u8; 210],
                drops: Arc::clone(&self.drops),
            }))
        }
    }

    #[test]
    fn external_moe_provider_trampolines_keep_batch_alive_until_release()
    -> Result<(), Box<dyn std::error::Error>> {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut ctx = Box::new(ExternalMoeContext {
            provider: Arc::new(MockExternalProvider {
                drops: Arc::clone(&drops),
                fail: false,
            }),
            active_batch: Mutex::new(None),
        });
        let raw_ctx = ptr::from_mut(&mut *ctx).cast::<c_void>();
        let ids = [7u32];
        let mut slices = [PrismExternalExpertSliceRaw {
            gate_ptr: ptr::null(),
            gate_bytes: 0,
            gate_ggml_type: 0,
            up_ptr: ptr::null(),
            up_bytes: 0,
            up_ggml_type: 0,
            down_ptr: ptr::null(),
            down_bytes: 0,
            down_ggml_type: 0,
        }];
        let rc = unsafe {
            external_moe_fetch_trampoline(raw_ctx, 3, ids.as_ptr(), 1, slices.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert!(!slices[0].gate_ptr.is_null());
        assert_eq!(slices[0].gate_bytes, 34);
        assert_eq!(slices[0].gate_ggml_type, GgmlQuantKind::Mxfp4.ggml_type_id());
        assert!(!slices[0].up_ptr.is_null());
        assert_eq!(slices[0].up_bytes, 68);
        assert_eq!(slices[0].up_ggml_type, GgmlQuantKind::Q80.ggml_type_id());
        assert!(!slices[0].down_ptr.is_null());
        assert_eq!(slices[0].down_bytes, 210);
        assert_eq!(slices[0].down_ggml_type, GgmlQuantKind::Q6K.ggml_type_id());

        unsafe { external_moe_release_trampoline(raw_ctx) };
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let err_ctx = Box::new(ExternalMoeContext {
            provider: Arc::new(MockExternalProvider {
                drops: Arc::clone(&drops),
                fail: true,
            }),
            active_batch: Mutex::new(None),
        });
        let err_raw = ptr::from_mut(Box::leak(err_ctx)).cast::<c_void>();
        let err_rc = unsafe {
            external_moe_fetch_trampoline(err_raw, 0, ids.as_ptr(), 1, slices.as_mut_ptr())
        };
        assert_eq!(err_rc, -1);
        // Reclaim test context explicitly so nothing leaks under sanitizers.
        unsafe { drop(Box::from_raw(err_raw.cast::<ExternalMoeContext>())) };
        Ok(())
    }

    #[test]
    fn external_moe_v2_prefetch_trampoline_and_plugin_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::ffi::{
            ExternalMoeFetchFn, ExternalMoeReleaseFn, PRISM_EXT_MOE_V2_FLAG_ASYNC_PREFETCH,
            PrismExternalMoeProviderV2Desc,
        };

        assert_eq!(
            std::mem::size_of::<PrismExternalMoeProviderV2Desc>(),
            8 + 4 * std::mem::size_of::<*mut c_void>()
        );

        struct PrefetchRecorder {
            events: Mutex<Vec<(usize, Vec<u32>, bool)>>,
            panic_on_prefetch: bool,
        }
        impl ExternalMoeProvider for PrefetchRecorder {
            fn fetch_experts(
                &self,
                _layer_idx: usize,
                _expert_ids: &[u32],
            ) -> Result<Box<dyn ExternalExpertBatch>, HalError> {
                Err(HalError::Unavailable("not called".to_owned()))
            }
            fn prefetch_experts_async(
                &self,
                layer_idx: usize,
                expert_ids: &[u32],
                is_speculative: bool,
            ) {
                if self.panic_on_prefetch {
                    panic!("simulated provider prefetch panic");
                }
                if let Ok(mut guard) = self.events.lock() {
                    guard.push((layer_idx, expert_ids.to_vec(), is_speculative));
                }
            }
        }

        let rec = Arc::new(PrefetchRecorder {
            events: Mutex::new(Vec::new()),
            panic_on_prefetch: false,
        });
        let mut ctx = Box::new(ExternalMoeContext {
            provider: rec.clone(),
            active_batch: Mutex::new(None),
        });
        let raw_ctx = ptr::from_mut(&mut *ctx).cast::<c_void>();
        let ids = [3u32, 9u32];
        assert_eq!(
            unsafe { external_moe_prefetch_async_trampoline(raw_ctx, 5, ids.as_ptr(), 2, 1) },
            0
        );
        assert_eq!(
            unsafe { external_moe_prefetch_async_trampoline(raw_ctx, 2, ids.as_ptr(), 1, 0) },
            0
        );
        assert_eq!(
            unsafe { external_moe_prefetch_async_trampoline(raw_ctx, 2, ptr::null(), 0, 0) },
            0
        );
        assert_eq!(
            unsafe { external_moe_prefetch_async_trampoline(ptr::null_mut(), 2, ids.as_ptr(), 1, 0) },
            -1
        );
        assert_eq!(
            unsafe { external_moe_prefetch_async_trampoline(raw_ctx, 2, ptr::null(), 1, 0) },
            -1
        );
        {
            let events = rec.events.lock().map_err(|_| "poisoned")?;
            assert_eq!(
                *events,
                vec![(5, vec![3, 9], true), (2, vec![3], false)]
            );
        }

        // Panic inside provider callback must be caught before unwinding across FFI boundary.
        let mut panic_ctx = Box::new(ExternalMoeContext {
            provider: Arc::new(PrefetchRecorder {
                events: Mutex::new(Vec::new()),
                panic_on_prefetch: true,
            }),
            active_batch: Mutex::new(None),
        });
        let panic_raw = ptr::from_mut(&mut *panic_ctx).cast::<c_void>();
        assert_eq!(
            unsafe { external_moe_prefetch_async_trampoline(panic_raw, 1, ids.as_ptr(), 2, 1) },
            -1
        );

        // Plugin v2 preference + v1 fallback test without touching Metal C symbols.
        static V2_CALLS: AtomicUsize = AtomicUsize::new(0);
        static V1_CALLS: AtomicUsize = AtomicUsize::new(0);
        static V2_LAST_FLAGS: AtomicUsize = AtomicUsize::new(0);
        static V2_HAS_PREFETCH: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn mock_set_v2(
            _handle: u64,
            desc: *const PrismExternalMoeProviderV2Desc,
        ) -> c_int {
            if desc.is_null() {
                return -1;
            }
            let d = unsafe { &*desc };
            if d.struct_size as usize != std::mem::size_of::<PrismExternalMoeProviderV2Desc>() {
                return -2;
            }
            V2_CALLS.fetch_add(1, Ordering::SeqCst);
            V2_LAST_FLAGS.store(d.flags as usize, Ordering::SeqCst);
            V2_HAS_PREFETCH.store(d.prefetch_async_fn.is_some(), Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn mock_set_v1(
            _handle: u64,
            _fetch: Option<ExternalMoeFetchFn>,
            _release: Option<ExternalMoeReleaseFn>,
            _ctx: *mut c_void,
        ) -> c_int {
            V1_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }

        V2_CALLS.store(0, Ordering::SeqCst);
        V1_CALLS.store(0, Ordering::SeqCst);
        let mut v2_lib = LoadedHalVTable::cpu();
        v2_lib.graph_set_external_moe_provider_fn = Some(mock_set_v1);
        v2_lib.graph_set_external_moe_provider_v2_fn = Some(mock_set_v2);
        let g_v2 = MetalCausalGraph {
            handle: 0,
            vocab_size: 16,
            hidden_size: 16,
            max_seq_len: 32,
            num_layers: 1,
            group_size: 16,
            ple_dim: 0,
            qwen4_hc_count: 0,
            qwen4_hc_lowrank: 0,
            has_gdn: false,
            has_sliding_window: false,
            kv_cache_dtype: PRISM_KV_DTYPE_INT8,
            kv_slot_count: 1,
            qwen4_attached: AtomicBool::new(false),
            has_gpu_ple_table: AtomicBool::new(false),
            has_gpu_embed_ggml: AtomicBool::new(false),
            qwen4_ple_embed_dim: AtomicUsize::new(0),
            qwen4_ple_total_embed_dim: AtomicUsize::new(0),
            plugin: Some((Some(Arc::new(v2_lib)), ptr::null())),
            external_moe_ctx: Mutex::new(None),
        };
        assert!(g_v2.supports_external_moe());
        g_v2.set_external_moe_provider(rec.clone())?;
        assert_eq!(V2_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(V1_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(
            V2_LAST_FLAGS.load(Ordering::SeqCst) as u32,
            PRISM_EXT_MOE_V2_FLAG_ASYNC_PREFETCH
        );
        assert!(V2_HAS_PREFETCH.load(Ordering::SeqCst));
        g_v2.clear_external_moe_provider()?;
        assert_eq!(V2_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(V2_LAST_FLAGS.load(Ordering::SeqCst), 0);
        assert!(!V2_HAS_PREFETCH.load(Ordering::SeqCst));

        // Plugin without v2 symbol falls back cleanly to v1.
        let mut v1_lib = LoadedHalVTable::cpu();
        v1_lib.graph_set_external_moe_provider_fn = Some(mock_set_v1);
        let g_v1 = MetalCausalGraph {
            handle: 0,
            vocab_size: 16,
            hidden_size: 16,
            max_seq_len: 32,
            num_layers: 1,
            group_size: 16,
            ple_dim: 0,
            qwen4_hc_count: 0,
            qwen4_hc_lowrank: 0,
            has_gdn: false,
            has_sliding_window: false,
            kv_cache_dtype: PRISM_KV_DTYPE_INT8,
            kv_slot_count: 1,
            qwen4_attached: AtomicBool::new(false),
            has_gpu_ple_table: AtomicBool::new(false),
            has_gpu_embed_ggml: AtomicBool::new(false),
            qwen4_ple_embed_dim: AtomicUsize::new(0),
            qwen4_ple_total_embed_dim: AtomicUsize::new(0),
            plugin: Some((Some(Arc::new(v1_lib)), ptr::null())),
            external_moe_ctx: Mutex::new(None),
        };
        assert!(g_v1.supports_external_moe());
        g_v1.set_external_moe_provider(rec)?;
        assert_eq!(V1_CALLS.load(Ordering::SeqCst), 1);
        g_v1.clear_external_moe_provider()?;
        assert_eq!(V1_CALLS.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn prism_metal_graph_supports_metal4_tensor_ops() -> i32;
        fn prism_metal_test_set_disable_m4(disable: i32);
        fn prism_metal_test_set_enable_m4_repack_bm16(enable: i32);
        fn prism_metal_test_set_disable_2stage_argmax(disable: i32);
        fn prism_metal_graph_set_external_moe_pool_limit(model_handle: u64, max_slots: u32) -> i32;
    }

    #[cfg(target_os = "macos")]
    static M5_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(target_os = "macos")]
    pub(super) fn lock_m5_gpu_test() -> std::sync::MutexGuard<'static, ()> {
        match M5_GPU_TEST_LOCK.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) struct DisableM4Guard;

    #[cfg(target_os = "macos")]
    impl DisableM4Guard {
        pub(super) fn enter() -> Self {
            unsafe { prism_metal_test_set_disable_m4(1) };
            Self
        }
    }

    #[cfg(target_os = "macos")]
    impl Drop for DisableM4Guard {
        fn drop(&mut self) {
            unsafe { prism_metal_test_set_disable_m4(0) };
        }
    }

    #[cfg(target_os = "macos")]
    struct Disable2StageArgmaxGuard;

    #[cfg(target_os = "macos")]
    impl Disable2StageArgmaxGuard {
        fn enter() -> Self {
            unsafe { prism_metal_test_set_disable_2stage_argmax(1) };
            Self
        }
    }

    #[cfg(target_os = "macos")]
    impl Drop for Disable2StageArgmaxGuard {
        fn drop(&mut self) {
            unsafe { prism_metal_test_set_disable_2stage_argmax(0) };
        }
    }

    #[cfg(target_os = "macos")]
    fn scale_owned_weight(w: &mut OwnedWeight, factor: f32) {
        let scales = match w {
            OwnedWeight::W8(_, s, ..)
            | OwnedWeight::W4(_, s, ..)
            | OwnedWeight::Fp8(_, s, ..)
            | OwnedWeight::Nvfp4(_, s, ..) => s,
        };
        for sv in scales {
            *sv *= factor;
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn pack_layer_with_mode(
        cfg: &MetalGraphConfig<'_>,
        seed: usize,
        quant_mode: u32,
        with_bias: bool,
        weight_scale: f32,
    ) -> OwnedLayer {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let q_out = if cfg.attn_output_gate != 0 { q_dim * 2 } else { q_dim };
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let pack_fn = |out_d: usize, in_d: usize, s: usize| -> OwnedWeight {
            let mut w = match quant_mode {
                METAL_QUANT_W4_HADAMARD_128 => {
                    pack_weight(out_d, in_d, cfg.group_size, cfg.wht_block_size, s, true)
                }
                METAL_QUANT_FP8_E4M3 => pack_fp8_weight(out_d, in_d, cfg.group_size, s, false),
                METAL_QUANT_FP8_UE8M0 => pack_fp8_weight(out_d, in_d, cfg.group_size, s, true),
                METAL_QUANT_NVFP4_E2M1 => pack_nvfp4_weight(out_d, in_d, cfg.group_size, s),
                _ => pack_weight(out_d, in_d, cfg.group_size, cfg.wht_block_size, s, false),
            };
            if (weight_scale - 1.0).abs() > 1e-6 {
                scale_owned_weight(&mut w, weight_scale);
            }
            w
        };
        OwnedLayer::Attn(OwnedAttnLayer {
            input_norm: vec![1.0f32; h],
            q: pack_fn(q_out, h, seed + 1),
            q_b: with_bias.then(|| make_f32_vec(q_out, seed + 21, 0.05)),
            k: pack_fn(kv_dim, h, seed + 2),
            k_b: with_bias.then(|| make_f32_vec(kv_dim, seed + 22, 0.05)),
            v: pack_fn(kv_dim, h, seed + 3),
            v_b: with_bias.then(|| make_f32_vec(kv_dim, seed + 23, 0.05)),
            o: pack_fn(h, q_dim, seed + 4),
            o_b: with_bias.then(|| make_f32_vec(h, seed + 24, 0.05)),
            q_norm: Some(make_f32_vec(cfg.head_dim, seed + 5, 1.0)),
            k_norm: Some(make_f32_vec(cfg.head_dim, seed + 6, 1.0)),
            sliding_window: 0,
            partial_rotary_dim: None,
            post_attn_norm: vec![1.0f32; h],
            gate: pack_fn(inter, h, seed + 7),
            up: pack_fn(inter, h, seed + 8),
            down: pack_fn(h, inter, seed + 9),
        })
    }

    #[cfg(target_os = "macos")]
    fn verify_prefill_and_decode_strict(
        cfg: MetalGraphConfig<'_>,
        layers: &[OwnedLayer],
        lm_head: Option<&OwnedWeight>,
        tokens: &[u32],
        max_tol: f32,
        compare_m4_vs_m3: bool,
        label: &str,
    ) -> Result<(f32, f32), Box<dyn std::error::Error>> {
        let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 99, 0.15);
        let final_norm = vec![1.0f32; cfg.hidden_size];
        let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
        let lm_ref = lm_head.map(OwnedWeight::as_ref);
        let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, lm_ref, &layer_refs)?;

        let cpu_logits = run_cpu_reference(&cfg, &embed, &final_norm, lm_head, layers, tokens);
        let cpu_arg = cpu_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32);

        // 1. Full batched prefill (exercises M4 / sgmm when tokens.len() >= 8)
        let mut pf_logits = vec![0.0f32; cfg.vocab_size];
        let pf_arg = graph.prefill_tokens(tokens, 0, Some(&mut pf_logits))?;
        assert_eq!(pf_arg, cpu_arg, "{label}: prefill argmax gpu={pf_arg} cpu={cpu_arg}");
        let pf_err = pf_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(g, c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        let m4_vs_m3 = if compare_m4_vs_m3 {
            let m4_logits = pf_logits;
            let diff = {
                let _m3 = DisableM4Guard::enter();
                graph.reset_kv(false);
                let mut m3_logits = vec![0.0f32; cfg.vocab_size];
                let m3_arg = graph.prefill_tokens(tokens, 0, Some(&mut m3_logits))?;
                assert_eq!(pf_arg, m3_arg, "{label}: M4 vs M3 argmax mismatch");
                m4_logits
                    .iter()
                    .zip(&m3_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            };
            assert!(
                diff < 1e-3,
                "{label}: M4 vs Metal 3 sgmm diff={diff} >= 1e-3"
            );
            diff
        } else {
            0.0
        };
        assert!(
            pf_err < max_tol,
            "{label}: prefill max_abs_err={pf_err} >= {max_tol}"
        );

        // 2. Prefill [0..N-1] + decode [N-1] (exercises vectorized GEMV decode)
        graph.reset_kv(false);
        let p_len = tokens.len() - 1;
        let _ = graph.prefill_tokens(&tokens[..p_len], 0, None)?;
        let mut dec_logits = vec![0.0f32; cfg.vocab_size];
        let dec_arg = graph.forward_token(tokens[p_len], p_len, Some(&mut dec_logits))?;
        assert_eq!(dec_arg, cpu_arg, "{label}: decode argmax gpu={dec_arg} cpu={cpu_arg}");
        let dec_err = dec_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(g, c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dec_err < max_tol,
            "{label}: decode max_abs_err={dec_err} >= {max_tol}"
        );
        Ok((pf_err.max(dec_err), m4_vs_m3))
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn m5_metal4_tensor_ops_w8_w4_gs128_and_fp8_nvfp4_sgmm_match_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let supports_m4 = unsafe { prism_metal_graph_supports_metal4_tensor_ops() } != 0;

        let tokens64: Vec<u32> = (0u32..64u32).map(|i| (i * 7 + 3) % 48).collect();
        let tokens4: [u32; 4] = [3, 17, 29, 8];

        let run_m64_parity = |cfg: MetalGraphConfig<'_>,
                              layer: &OwnedLayer,
                              lm: &OwnedWeight,
                              name: &str,
                              extra: &str|
         -> Result<(), Box<dyn std::error::Error>> {
            let m4_pair = if supports_m4 {
                Some(verify_prefill_and_decode_strict(
                    cfg,
                    std::slice::from_ref(layer),
                    Some(lm),
                    &tokens64,
                    2e-2,
                    true,
                    &format!("{name}_M64_M4"),
                )?)
            } else {
                None
            };
            let (m3_err, _) = {
                let _m3 = DisableM4Guard::enter();
                verify_prefill_and_decode_strict(
                    cfg,
                    std::slice::from_ref(layer),
                    Some(lm),
                    &tokens64,
                    2e-2,
                    false,
                    &format!("{name}_M64_SGMM"),
                )?
            };
            if let Some((m4_err, m4_vs_m3)) = m4_pair {
                println!(
                    "[PARITY] {name}:{extra} M4 err={m4_err:.6}, sgmm err={m3_err:.6}, m4_vs_m3={m4_vs_m3:.6}"
                );
            } else {
                println!("[PARITY] {name}:{extra} Metal3 sgmm err={m3_err:.6}");
            }
            Ok(())
        };

        // 1. W8 & W4 with group_size = 128 (Metal 4 matmul2d prefill + gs=128 vectorized GEMV decode + Metal 3 sgmm fallback)
        for (w4, name) in [(false, "W8_gs128"), (true, "W4_gs128")] {
            let qmode = if w4 {
                METAL_QUANT_W4_HADAMARD_128
            } else {
                METAL_QUANT_W8
            };
            let cfg = MetalGraphConfig {
                vocab_size: 48,
                hidden_size: 256,
                intermediate_size: 384,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                max_seq_len: 128,
                group_size: 128,
                wht_block_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: qmode,
                act_kind: METAL_ACT_SWIGLU,
                embed_scale: 1.0,
                ..Default::default()
            };
            let layer = pack_layer_with_mode(&cfg, 111, qmode, true, 0.2);
            let mut lm = pack_weight(cfg.vocab_size, cfg.hidden_size, cfg.group_size, cfg.wht_block_size, 199, w4);
            scale_owned_weight(&mut lm, 0.2);
            run_m64_parity(cfg, &layer, &lm, name, " M=64")?;
        }

        // 2. FP8 E4M3 / UE8M0 & NVFP4 E2M1 (gs=16, 64, 128): GEMV decode, M=4 batch, M=64 M4 & Metal 3 sgmm
        for (qmode, gs, name) in [
            (METAL_QUANT_FP8_E4M3, 64usize, "FP8_E4M3_gs64"),
            (METAL_QUANT_FP8_UE8M0, 128usize, "FP8_UE8M0_gs128"),
            (METAL_QUANT_NVFP4_E2M1, 16usize, "NVFP4_gs16"),
            (METAL_QUANT_NVFP4_E2M1, 64usize, "NVFP4_gs64"),
        ] {
            let cfg = MetalGraphConfig {
                vocab_size: 48,
                hidden_size: 128,
                intermediate_size: 256,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 128,
                group_size: gs,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: qmode,
                act_kind: METAL_ACT_SWIGLU,
                embed_scale: 1.0,
                ..Default::default()
            };
            let layer = pack_layer_with_mode(&cfg, 222, qmode, false, 0.25);
            let mut lm = match qmode {
                METAL_QUANT_NVFP4_E2M1 => pack_nvfp4_weight(cfg.vocab_size, cfg.hidden_size, gs, 299),
                _ => pack_fp8_weight(cfg.vocab_size, cfg.hidden_size, gs, 299, qmode == METAL_QUANT_FP8_UE8M0),
            };
            scale_owned_weight(&mut lm, 0.25);
            let (b4_err, _) = verify_prefill_and_decode_strict(
                cfg,
                std::slice::from_ref(&layer),
                Some(&lm),
                &tokens4,
                2e-2,
                false,
                &format!("{name}_M4"),
            )?;
            run_m64_parity(cfg, &layer, &lm, name, &format!(" M=4 err={b4_err:.6}, M=64"))?;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn m5_batched_verify_tokens_single_weight_read_matches_sequential()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        for use_tied in [false, true] {
            let cfg = MetalGraphConfig {
                vocab_size: 48,
                hidden_size: 128,
                intermediate_size: 256,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 32,
                group_size: 64,
                wht_block_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: METAL_QUANT_W4_HADAMARD_128,
                partial_rotary_dim: 16,
                attn_output_gate: 1,
                act_kind: METAL_ACT_SWIGLU,
                final_logit_softcap: 30.0,
                embed_scale: 1.0,
                ..Default::default()
            };
            let layers = [
                pack_layer_with_mode(&cfg, 401, METAL_QUANT_W4_HADAMARD_128, true, 1.0),
                pack_layer_with_mode(&cfg, 501, METAL_QUANT_W8, true, 1.0),
            ];
            let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 77, 0.2);
            let final_norm = vec![1.0f32; cfg.hidden_size];
            let lm = (!use_tied).then(|| {
                pack_weight(cfg.vocab_size, cfg.hidden_size, cfg.group_size, cfg.wht_block_size, 601, true)
            });
            let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
            let graph = MetalCausalGraph::create(
                cfg,
                &embed,
                &final_norm,
                lm.as_ref().map(OwnedWeight::as_ref),
                &layer_refs,
            )?;

            for verify_seq in [&[4u32, 11, 27, 9][..], &[1u32, 5, 19, 31, 42, 7, 14, 2][..]] {
                let prefix = [2u32, 15, 8];
                let _ = graph.prefill_tokens(&prefix, 0, None)?;
                let mut seq_argmax = Vec::with_capacity(verify_seq.len());
                for (i, &t) in verify_seq.iter().enumerate() {
                    seq_argmax.push(graph.forward_token(t, prefix.len() + i, None)?);
                }
                let mut seq_next_logits = vec![0.0f32; cfg.vocab_size];
                let seq_next_arg = graph.forward_token(
                    13,
                    prefix.len() + verify_seq.len(),
                    Some(&mut seq_next_logits),
                )?;

                graph.reset_kv(false);
                let _ = graph.prefill_tokens(&prefix, 0, None)?;
                let batched_argmax = graph.verify_tokens(verify_seq, prefix.len())?;
                assert_eq!(
                    batched_argmax, seq_argmax,
                    "batched verify_tokens(M={}, tied={use_tied}) argmax mismatch",
                    verify_seq.len()
                );

                let mut bat_next_logits = vec![0.0f32; cfg.vocab_size];
                let bat_next_arg = graph.forward_token(
                    13,
                    prefix.len() + verify_seq.len(),
                    Some(&mut bat_next_logits),
                )?;
                assert_eq!(bat_next_arg, seq_next_arg, "post-verify next token argmax mismatch");
                let kv_err = bat_next_logits
                    .iter()
                    .zip(&seq_next_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(kv_err < 2e-2, "post-verify KV parity max_abs_err={kv_err}");
                graph.reset_kv(false);
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn m5_two_stage_parallel_argmax_152k_vocab_and_tie_break()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let vocab = 152_064usize;
        let h = 64usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: h,
            num_layers: 1,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 4,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };
        let mut embed = vec![0.0f32; vocab * h];
        // Token 0 embeds to uniform +1.0 so finalNorm(1.0) -> rmsnorm = +1.0 across all h dims
        embed[..h].fill(1.0);
        let final_norm = vec![1.0f32; h];
        let zero_layer = OwnedLayer::Attn(OwnedAttnLayer {
            input_norm: vec![1.0f32; h],
            q: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
            q_b: None,
            k: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
            k_b: None,
            v: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
            v_b: None,
            o: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
            o_b: None,
            q_norm: None,
            k_norm: None,
            sliding_window: 0,
            partial_rotary_dim: None,
            post_attn_norm: vec![1.0f32; h],
            gate: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
            up: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
            down: OwnedWeight::W8(vec![0i8; h * h], vec![1.0f32; h], h, h, 64),
        });
        let layer_refs = [zero_layer.as_ref()];

        // 1. Tie-breaking across different Stage-1 threadgroups: row 123 vs row 120_500 both equal +127.0 * 64
        let mut lm_w = vec![0i8; vocab * h];
        let lm_s = vec![1.0f32; vocab];
        for r in [123usize, 120_500usize] {
            for j in 0..h {
                lm_w[r * h + j] = 127i8;
            }
        }
        // Make row 152_063 slightly smaller so 123 and 120_500 are the global max tie
        lm_w[152_063 * h] = 64i8;
        let g_tie = MetalCausalGraph::create(
            cfg,
            &embed,
            &final_norm,
            Some(MetalWeightRef::W8(&lm_w, &lm_s)),
            &layer_refs,
        )?;
        let arg_tie = g_tie.forward_token(0, 0, None)?;
        assert_eq!(arg_tie, 123, "2-stage argmax tie-break must pick lowest index 123, got {arg_tie}");

        // 2. Last index 152_063 wins when uniquely largest
        lm_w[123 * h] = 10i8;
        lm_w[120_500 * h] = 10i8;
        for j in 0..h {
            lm_w[152_063 * h + j] = 127i8;
        }
        let g_last = MetalCausalGraph::create(
            cfg,
            &embed,
            &final_norm,
            Some(MetalWeightRef::W8(&lm_w, &lm_s)),
            &layer_refs,
        )?;
        let arg_last = g_last.forward_token(0, 0, None)?;
        assert_eq!(arg_last, 152_063, "2-stage argmax failed for tail index 152_063, got {arg_last}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn m5_simdgroup_parallel_moe_routers_128_experts_match_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let ne = 128usize;
        let tk = 8usize;
        let mi = 64usize;
        let vocab = 16usize;

        for moe_mode in [
            METAL_MOE_GEMMA4_PARALLEL,
            METAL_MOE_SPARSE_SOFTMAX,
            METAL_MOE_SIGMOID_BIAS_NOAUX_TC,
            METAL_MOE_SQRTSOFTPLUS,
        ] {
            let is_g4 = moe_mode == METAL_MOE_GEMMA4_PARALLEL;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: mi,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 8,
                group_size: 64,
                wht_block_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: if is_g4 { METAL_ACT_GEGLU } else { METAL_ACT_SWIGLU },
                moe_num_experts: ne as u32,
                moe_top_k: tk as u32,
                moe_inter_dim: mi as u32,
                moe_mode,
                embed_scale: 1.0,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 17, 0.2);
            let final_norm = vec![1.0f32; h];
            let attn = match make_attn_layer(&cfg, 33, 0, false, true) {
                OwnedLayer::Attn(a) => a,
                OwnedLayer::Gdn(_) => return Err("unexpected gdn".into()),
            };
            let router_proj_w = make_f32_vec(ne * h, 400 + moe_mode as usize, 0.15);
            let mut router_bias = make_f32_vec(ne, 450 + moe_mode as usize, 0.1);
            // Break near-ties among top-K experts across 128 candidates so FP16 router projection matches FP32 selection.
            for e in 0..tk {
                let target = (e * 17 + 3) % ne;
                router_bias[target] += 2.0 + 0.05 * (e as f32);
            }
            let router_scale = vec![1.0f32; h];
            let per_expert_scale = make_f32_vec(ne, 470, 0.5)
                .into_iter()
                .map(|v| v.abs() + 0.25)
                .collect::<Vec<_>>();
            let pre_norm_2 = vec![1.0f32; h];
            let post_norm_1 = vec![1.0f32; h];
            let post_norm_2 = vec![1.0f32; h];
            let mlp_post_norm = vec![1.0f32; h];

            let gu_experts: Vec<OwnedWeight> = (0..ne)
                .map(|e| pack_weight(2 * mi, h, 64, 128, 1000 + e * 2, false))
                .collect();
            let dn_experts: Vec<OwnedWeight> = (0..ne)
                .map(|e| pack_weight(h, mi, 64, 128, 2000 + e * 2, false))
                .collect();
            let mut gate_up_w = Vec::new();
            let mut gate_up_s = Vec::new();
            for w in &gu_experts {
                let OwnedWeight::W8(qw, qs, ..) = w else {
                    return Err("expected w8".into());
                };
                gate_up_w.extend(qw.iter().map(|&v| v as u8));
                gate_up_s.extend_from_slice(qs);
            }
            let mut down_w = Vec::new();
            let mut down_s = Vec::new();
            for w in &dn_experts {
                let OwnedWeight::W8(qw, qs, ..) = w else {
                    return Err("expected w8".into());
                };
                down_w.extend(qw.iter().map(|&v| v as u8));
                down_s.extend_from_slice(qs);
            }

            let dense_gate = pack_weight(mi, h, 64, 128, 91, false);
            let dense_up = pack_weight(mi, h, 64, 128, 92, false);
            let dense_down = pack_weight(h, mi, 64, 128, 93, false);

            let layer_ref = MetalGraphLayerRef {
                input_norm: &attn.input_norm,
                kind: MetalLayerKindRef::FullAttention {
                    q: attn.q.as_ref(),
                    q_b: None,
                    k: attn.k.as_ref(),
                    k_b: None,
                    v: attn.v.as_ref(),
                    v_b: None,
                    o: attn.o.as_ref(),
                    o_b: None,
                    q_norm: attn.q_norm.as_deref(),
                    k_norm: attn.k_norm.as_deref(),
                    sliding_window: 0,
                    num_kv_heads: 0,
                    head_dim: 0,
                    partial_rotary_dim: None,
                    rope_theta: 0.0,
                },
                post_attn_norm: &attn.post_attn_norm,
                attn_post_norm: None,
                mlp_post_norm: is_g4.then_some(&mlp_post_norm[..]),
                layer_scalar: 1.0,
                inter_dim: mi as u32,
                kv_source_layer: -1,
                moe_has_dense_mlp: is_g4,
                gate: is_g4.then_some(dense_gate.as_ref()),
                up: is_g4.then_some(dense_up.as_ref()),
                down: is_g4.then_some(dense_down.as_ref()),
                gemma4_moe: Some(MetalGemma4MoeRef {
                    router_proj_w: &router_proj_w,
                    router_scale: if is_g4 { &router_scale } else { &[] },
                    per_expert_scale: &per_expert_scale,
                    pre_norm_2: if is_g4 { &pre_norm_2 } else { &[] },
                    post_norm_1: if is_g4 { &post_norm_1 } else { &[] },
                    post_norm_2: if is_g4 { &post_norm_2 } else { &[] },
                    gate_up_w: &gate_up_w,
                    gate_up_s: &gate_up_s,
                    down_w: &down_w,
                    down_s: &down_s,
                    is_w4: false,
                    down_wht: adaptive_wht_blk(mi, 128) as u32,
                    router_bias: (!is_g4).then_some(&router_bias[..]),
                    quant_mode: METAL_QUANT_W8,
                    ..Default::default()
                }),
                gemma4_ple: None,
            };

            let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer_ref])?;
            let tok = 5u32;

            // CPU FP32 reference for 1-token forward
            let mut x = embed[tok as usize * h..(tok as usize + 1) * h].to_vec();
            let mut norm_a = cpu_rmsnorm(&x, &attn.input_norm, cfg.rms_norm_eps);
            cpu_wht_inplace(128, &mut norm_a);
            let mut q = cpu_gemv(&attn.q, &norm_a, None);
            let mut k = cpu_gemv(&attn.k, &norm_a, None);
            let v = cpu_gemv(&attn.v, &norm_a, None);
            for (heads, vec, qk_n) in [
                (cfg.num_q_heads, &mut q, attn.q_norm.as_deref()),
                (cfg.num_kv_heads, &mut k, attn.k_norm.as_deref()),
            ] {
                for hd in 0..heads {
                    let sl = &mut vec[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                    if let Some(nw) = qk_n {
                        let normed = cpu_rmsnorm(sl, nw, cfg.rms_norm_eps);
                        sl.copy_from_slice(&normed);
                    }
                }
            }
            let heads_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
            let q_dim = cfg.num_q_heads * cfg.head_dim;
            let mut attn_out = vec![0.0f32; q_dim];
            for hd in 0..cfg.num_q_heads {
                let kv_h = hd / heads_per_kv;
                attn_out[hd * cfg.head_dim..(hd + 1) * cfg.head_dim]
                    .copy_from_slice(&v[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim]);
            }
            cpu_wht_inplace(adaptive_wht_blk(q_dim, 128), &mut attn_out);
            let o_out = cpu_gemv(&attn.o, &attn_out, None);
            for (xv, ov) in x.iter_mut().zip(&o_out) {
                *xv += *ov;
            }

            if is_g4 {
                let mut m_norm = cpu_rmsnorm(&x, &attn.post_attn_norm, cfg.rms_norm_eps);
                cpu_wht_inplace(128, &mut m_norm);
                let g_out = cpu_gemv(&dense_gate, &m_norm, None);
                let u_out = cpu_gemv(&dense_up, &m_norm, None);
                let mut act: Vec<f32> = g_out
                    .iter()
                    .zip(&u_out)
                    .map(|(&gv, &uv)| {
                        let inner = 0.797_884_6_f32 * (gv + 0.044715f32 * gv * gv * gv);
                        0.5 * gv * (1.0 + inner.tanh()) * uv
                    })
                    .collect();
                cpu_wht_inplace(adaptive_wht_blk(mi, 128), &mut act);
                let dense_out = cpu_gemv(&dense_down, &act, None);

                let ss_r: f32 = x.iter().map(|v| v * v).sum();
                let r_scale = 1.0 / ((ss_r / h as f32 + cfg.rms_norm_eps).sqrt() * (h as f32).sqrt());
                let r_in: Vec<f32> = x.iter().zip(&router_scale).map(|(xv, rs)| xv * r_scale * rs).collect();
                let r_logits: Vec<f32> = (0..ne)
                    .map(|e| router_proj_w[e * h..(e + 1) * h].iter().zip(&r_in).map(|(a, b)| a * b).sum())
                    .collect();
                let mx = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs: Vec<f32> = r_logits.iter().map(|v| (v - mx).exp()).collect();
                let inv_s = 1.0 / probs.iter().sum::<f32>();
                for p in &mut probs {
                    *p *= inv_s;
                }
                let mut used = vec![false; ne];
                let mut picked = Vec::with_capacity(tk);
                for _ in 0..tk {
                    let mut be = 0usize;
                    let mut bp = f32::NEG_INFINITY;
                    for e in 0..ne {
                        if !used[e] && probs[e] > bp {
                            bp = probs[e];
                            be = e;
                        }
                    }
                    used[be] = true;
                    picked.push((be, bp));
                }
                let inv_top = 1.0 / picked.iter().map(|(_, p)| *p).sum::<f32>();
                let mut m_in2 = cpu_rmsnorm(&x, &pre_norm_2, cfg.rms_norm_eps);
                cpu_wht_inplace(128, &mut m_in2);
                let mut moe_out = vec![0.0f32; h];
                for (e, pw) in picked {
                    let w = pw * inv_top * per_expert_scale[e];
                    let gu = cpu_gemv(&gu_experts[e], &m_in2, None);
                    let mut act: Vec<f32> = (0..mi)
                        .map(|j| {
                            let gv = gu[j];
                            let inner = 0.797_884_6_f32 * (gv + 0.044715f32 * gv * gv * gv);
                            0.5 * gv * (1.0 + inner.tanh()) * gu[mi + j]
                        })
                        .collect();
                    cpu_wht_inplace(adaptive_wht_blk(mi, 128), &mut act);
                    let dn = cpu_gemv(&dn_experts[e], &act, None);
                    for (m, d) in moe_out.iter_mut().zip(&dn) {
                        *m += w * d;
                    }
                }
                let dn1 = cpu_rmsnorm(&dense_out, &post_norm_1, cfg.rms_norm_eps);
                let dn2 = cpu_rmsnorm(&moe_out, &post_norm_2, cfg.rms_norm_eps);
                let comb: Vec<f32> = dn1.iter().zip(&dn2).map(|(a, b)| a + b).collect();
                let comb_n = cpu_rmsnorm(&comb, &mlp_post_norm, cfg.rms_norm_eps);
                for (xv, cv) in x.iter_mut().zip(&comb_n) {
                    *xv += *cv;
                }
            } else {
                let norm_raw = cpu_rmsnorm(&x, &attn.post_attn_norm, cfg.rms_norm_eps);
                let mut norm_wht = norm_raw.clone();
                cpu_wht_inplace(128, &mut norm_wht);
                let r_logits: Vec<f32> = (0..ne)
                    .map(|e| router_proj_w[e * h..(e + 1) * h].iter().zip(&norm_raw).map(|(a, b)| a * b).sum())
                    .collect();
                let (scores, choice) = match moe_mode {
                    METAL_MOE_SIGMOID_BIAS_NOAUX_TC => {
                        let s: Vec<f32> = r_logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                        let c: Vec<f32> = s.iter().zip(&router_bias).map(|(sv, bv)| sv + bv).collect();
                        (s, c)
                    }
                    METAL_MOE_SQRTSOFTPLUS => {
                        let s: Vec<f32> = r_logits
                            .iter()
                            .map(|&v| {
                                let sp = if v >= 20.0 { v } else { (1.0 + v.exp()).ln() };
                                sp.sqrt()
                            })
                            .collect();
                        let c: Vec<f32> = s.iter().zip(&router_bias).map(|(sv, bv)| sv + bv).collect();
                        (s, c)
                    }
                    _ => {
                        let shifted: Vec<f32> = r_logits.iter().zip(&router_bias).map(|(a, b)| a + b).collect();
                        let mx = shifted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut ex: Vec<f32> = shifted.iter().map(|v| (v - mx).exp()).collect();
                        let inv_s = 1.0 / ex.iter().sum::<f32>();
                        for v in &mut ex {
                            *v *= inv_s;
                        }
                        (ex.clone(), ex)
                    }
                };
                let mut used = vec![false; ne];
                let mut picked = Vec::with_capacity(tk);
                for _ in 0..tk {
                    let mut be = 0usize;
                    let mut bc = f32::NEG_INFINITY;
                    for e in 0..ne {
                        if !used[e] && choice[e] > bc {
                            bc = choice[e];
                            be = e;
                        }
                    }
                    used[be] = true;
                    picked.push((be, scores[be]));
                }
                let inv_top = 1.0 / picked.iter().map(|(_, s)| *s).sum::<f32>();
                let mut moe_out = vec![0.0f32; h];
                for (e, sc) in picked {
                    let w = sc * inv_top * per_expert_scale[e];
                    let gu = cpu_gemv(&gu_experts[e], &norm_wht, None);
                    let mut act: Vec<f32> = (0..mi)
                        .map(|j| {
                            let gv = gu[j];
                            (gv / (1.0 + (-gv).exp())) * gu[mi + j]
                        })
                        .collect();
                    cpu_wht_inplace(adaptive_wht_blk(mi, 128), &mut act);
                    let dn = cpu_gemv(&dn_experts[e], &act, None);
                    for (m, d) in moe_out.iter_mut().zip(&dn) {
                        *m += w * d;
                    }
                }
                for (xv, mv) in x.iter_mut().zip(&moe_out) {
                    *xv += *mv;
                }
            }

            let fn_x = cpu_rmsnorm(&x, &final_norm, cfg.rms_norm_eps);
            let cpu_logits: Vec<f32> = (0..vocab)
                .map(|vi| embed[vi * h..(vi + 1) * h].iter().zip(&fn_x).map(|(a, b)| a * b).sum())
                .collect();
            let cpu_arg = cpu_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i as u32);

            let mut gpu_logits = vec![0.0f32; vocab];
            let gpu_arg = graph.forward_token(tok, 0, Some(&mut gpu_logits))?;
            assert_eq!(gpu_arg, cpu_arg, "MoE mode {moe_mode} argmax mismatch");
            let max_err = gpu_logits
                .iter()
                .zip(&cpu_logits)
                .map(|(g, c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 5e-2,
                "MoE mode {moe_mode} 128-expert max_abs_err={max_err} >= 5e-2"
            );
            println!("[PARITY] MoE mode={moe_mode} (128 experts, top_k=8): max_abs_err={max_err:.6}");
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn pack_bench_weight(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        quant_mode: u32,
        seed: usize,
    ) -> OwnedWeight {
        let groups = in_dim.div_ceil(group_size);
        let scales = vec![0.001f32; out_dim * groups];
        match quant_mode {
            METAL_QUANT_W4_HADAMARD_128 => {
                let row_bytes = in_dim.div_ceil(2);
                let bytes = vec![((seed & 0x7F) as u8) ^ 0x5Au8; out_dim * row_bytes];
                OwnedWeight::W4(bytes, scales, out_dim, in_dim, group_size)
            }
            METAL_QUANT_FP8_E4M3 | METAL_QUANT_FP8_UE8M0 => {
                let bytes = vec![0x34u8; out_dim * in_dim];
                OwnedWeight::Fp8(
                    bytes,
                    scales,
                    out_dim,
                    in_dim,
                    group_size,
                    quant_mode == METAL_QUANT_FP8_UE8M0,
                )
            }
            METAL_QUANT_NVFP4_E2M1 => {
                let row_bytes = in_dim.div_ceil(2);
                let bytes = vec![0x23u8; out_dim * row_bytes];
                OwnedWeight::Nvfp4(bytes, scales, out_dim, in_dim, group_size)
            }
            _ => {
                let qw = vec![((seed & 0x3F) as i8).wrapping_sub(32); out_dim * in_dim];
                OwnedWeight::W8(qw, scales, out_dim, in_dim, group_size)
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn pack_bench_layer(cfg: &MetalGraphConfig<'_>, seed: usize, quant_mode: u32) -> OwnedLayer {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let q_out = if cfg.attn_output_gate != 0 { q_dim * 2 } else { q_dim };
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        OwnedLayer::Attn(OwnedAttnLayer {
            input_norm: vec![1.0f32; h],
            q: pack_bench_weight(q_out, h, cfg.group_size, quant_mode, seed + 1),
            q_b: None,
            k: pack_bench_weight(kv_dim, h, cfg.group_size, quant_mode, seed + 2),
            k_b: None,
            v: pack_bench_weight(kv_dim, h, cfg.group_size, quant_mode, seed + 3),
            v_b: None,
            o: pack_bench_weight(h, q_dim, cfg.group_size, quant_mode, seed + 4),
            o_b: None,
            q_norm: Some(vec![1.0f32; cfg.head_dim]),
            k_norm: Some(vec![1.0f32; cfg.head_dim]),
            sliding_window: 0,
            partial_rotary_dim: None,
            post_attn_norm: vec![1.0f32; h],
            gate: pack_bench_weight(inter, h, cfg.group_size, quant_mode, seed + 7),
            up: pack_bench_weight(inter, h, cfg.group_size, quant_mode, seed + 8),
            down: pack_bench_weight(h, inter, cfg.group_size, quant_mode, seed + 9),
        })
    }

    #[cfg(target_os = "macos")]
    fn greedy_argmax_first(logits: &[f32]) -> u32 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        best_idx as u32
    }

    #[cfg(target_os = "macos")]
    fn assert_logits_finite_and_argmax(logits: &[f32], gpu_arg: u32, label: &str) {
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{label}: non-finite logits detected"
        );
        let cpu_arg = greedy_argmax_first(logits);
        assert_eq!(
            gpu_arg, cpu_arg,
            "{label}: gpu argmax {gpu_arg} != greedy argmax {cpu_arg}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn m5_live_gpu_benchmarks() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let supports_m4 = unsafe { prism_metal_graph_supports_metal4_tensor_ops() } != 0;

        // Benchmark 1: Prefill M=64 (hidden=2048, inter=5632, 4 layers) Metal 4 TensorOps vs Metal 3 sgmm
        let h_bench = 2048usize;
        let inter_bench = 5632usize;
        let vocab_bench = 256usize;
        let tokens64: Vec<u32> = (0u32..64u32).map(|i| i % vocab_bench as u32).collect();
        let embed = make_f32_vec(vocab_bench * h_bench, 701, 0.05);
        let final_norm = vec![1.0f32; h_bench];

        for (qmode, name) in [
            (METAL_QUANT_W4_HADAMARD_128, "W4"),
            (METAL_QUANT_W8, "W8"),
            (METAL_QUANT_FP8_E4M3, "FP8"),
            (METAL_QUANT_NVFP4_E2M1, "NVFP4"),
        ] {
            let cfg = MetalGraphConfig {
                vocab_size: vocab_bench,
                hidden_size: h_bench,
                intermediate_size: inter_bench,
                num_layers: 4,
                num_q_heads: 16,
                num_kv_heads: 4,
                head_dim: 128,
                max_seq_len: 128,
                group_size: 64,
                wht_block_size: if qmode <= METAL_QUANT_W4_HADAMARD_128 { 128 } else { 1 },
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: qmode,
                act_kind: METAL_ACT_SWIGLU,
                embed_scale: 1.0,
                ..Default::default()
            };
            let layers: Vec<OwnedLayer> = (0..4)
                .map(|l| pack_bench_layer(&cfg, 900 + l * 30, qmode))
                .collect();
            let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
            let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;
            let iters = 5u32;

            let run_bench1_pass = |label: &str| -> Result<(f64, u32), Box<dyn std::error::Error>> {
                graph.reset_kv(false);
                let mut logits = vec![0.0f32; vocab_bench];
                let expected_arg = graph.prefill_tokens(&tokens64, 0, Some(&mut logits))?;
                assert_logits_finite_and_argmax(&logits, expected_arg, label);
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    graph.reset_kv(false);
                    let arg = graph.prefill_tokens(&tokens64, 0, None)?;
                    assert_eq!(arg, expected_arg, "{label} timed argmax mismatch");
                }
                Ok((t.elapsed().as_secs_f64() * 1000.0 / f64::from(iters), expected_arg))
            };

            let (m3_ms, m3_arg) = {
                let _m3 = DisableM4Guard::enter();
                run_bench1_pass(&format!("bench1_{name}_M3"))?
            };
            if supports_m4 {
                let (m4_ms, m4_arg) = run_bench1_pass(&format!("bench1_{name}_M4"))?;
                assert_eq!(m4_arg, m3_arg, "bench1_{name}: M4 vs M3 argmax mismatch");
                println!(
                    "[BENCH M5 Pro] Prefill M=64 (4L, H=2048, I=5632, {name}): Metal4={m4_ms:.3} ms vs Metal3_sgmm={m3_ms:.3} ms (speedup={:.2}x)",
                    m3_ms / m4_ms
                );
            } else {
                println!(
                    "[BENCH Metal3] Prefill M=64 (4L, H=2048, I=5632, {name}): Metal3_sgmm={m3_ms:.3} ms"
                );
            }
        }

        // Benchmark 2: Batched verify_tokens (M=4) vs 4x sequential forward_token (4L, H=2048, I=5632, V=32768)
        let v_verify = 32_768usize;
        let cfg_v = MetalGraphConfig {
            vocab_size: v_verify,
            hidden_size: h_bench,
            intermediate_size: inter_bench,
            num_layers: 4,
            num_q_heads: 16,
            num_kv_heads: 4,
            head_dim: 128,
            max_seq_len: 64,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };
        let mut embed_v = vec![0.05f32; v_verify * h_bench];
        for r in 0..v_verify {
            embed_v[r * h_bench + (r % h_bench)] = 0.25;
            embed_v[r * h_bench + ((r * 7) % h_bench)] -= 0.08;
        }
        let layers_v: Vec<OwnedLayer> = (0..4)
            .map(|l| pack_bench_layer(&cfg_v, 950 + l * 30, METAL_QUANT_W4_HADAMARD_128))
            .collect();
        let layer_refs_v: Vec<MetalGraphLayerRef<'_>> = layers_v.iter().map(OwnedLayer::as_ref).collect();
        let graph_v = MetalCausalGraph::create(cfg_v, &embed_v, &final_norm, None, &layer_refs_v)?;
        let verify_seq = [11u32, 23, 37, 51];
        // Warmup + correctness verification
        let ver_args = graph_v.verify_tokens(&verify_seq, 0)?;
        graph_v.reset_kv(false);
        let mut seq_args = Vec::with_capacity(verify_seq.len());
        let mut step_logits = vec![0.0f32; v_verify];
        for (i, &t) in verify_seq.iter().enumerate() {
            let arg = graph_v.forward_token(t, i, Some(&mut step_logits))?;
            assert_logits_finite_and_argmax(&step_logits, arg, &format!("bench2_seq_step{i}"));
            seq_args.push(arg);
        }
        assert_eq!(
            ver_args, seq_args,
            "bench2: verify_tokens argmaxes != sequential forward_token"
        );

        let v_iters = 5u32;
        let tv0 = std::time::Instant::now();
        for _ in 0..v_iters {
            graph_v.reset_kv(false);
            let args = graph_v.verify_tokens(&verify_seq, 0)?;
            assert_eq!(args, ver_args, "bench2: timed verify_tokens argmax mismatch");
        }
        let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0 / f64::from(v_iters);

        let ts0 = std::time::Instant::now();
        for _ in 0..v_iters {
            graph_v.reset_kv(false);
            for (i, &t) in verify_seq.iter().enumerate() {
                let arg = graph_v.forward_token(t, i, None)?;
                assert_eq!(arg, seq_args[i], "bench2: timed forward_token step {i} mismatch");
            }
        }
        let seq_ms = ts0.elapsed().as_secs_f64() * 1000.0 / f64::from(v_iters);
        println!(
            "[BENCH M5 Pro] Speculative Verify M=4 (4L, H=2048, I=5632, V=32768, W4): batched={ver_ms:.3} ms vs 4x_forward_token={seq_ms:.3} ms (speedup={:.2}x)",
            seq_ms / ver_ms
        );

        // Benchmark 3: 2-stage parallel argmax vs 1-TG argmax on 152,064 vocab (H=64, 1L)
        let vocab_arg = 152_064usize;
        let h_arg = 64usize;
        let cfg_a = MetalGraphConfig {
            vocab_size: vocab_arg,
            hidden_size: h_arg,
            intermediate_size: h_arg,
            num_layers: 1,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 8,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };
        let embed_a = make_f32_vec(vocab_arg * h_arg, 777, 0.1);
        let fn_a = vec![1.0f32; h_arg];
        let layer_a = pack_layer_with_mode(&cfg_a, 789, METAL_QUANT_W8, false, 1.0);
        let graph_a = MetalCausalGraph::create(cfg_a, &embed_a, &fn_a, None, &[layer_a.as_ref()])?;
        let a_iters = 20u32;
        let mut logits2 = vec![0.0f32; vocab_arg];
        let arg2 = graph_a.forward_token(1, 0, Some(&mut logits2))?;
        assert_logits_finite_and_argmax(&logits2, arg2, "bench3_2stage");
        let ta0 = std::time::Instant::now();
        for _ in 0..a_iters {
            let arg = graph_a.forward_token(1, 0, None)?;
            assert_eq!(arg, arg2, "bench3_2stage timed argmax mismatch");
        }
        let arg2_ms = ta0.elapsed().as_secs_f64() * 1000.0 / f64::from(a_iters);

        let arg1_ms = {
            let _a1 = Disable2StageArgmaxGuard::enter();
            let mut logits1 = vec![0.0f32; vocab_arg];
            let arg1 = graph_a.forward_token(1, 0, Some(&mut logits1))?;
            assert_logits_finite_and_argmax(&logits1, arg1, "bench3_1tg");
            assert_eq!(arg2, arg1, "bench3: 2-stage argmax != 1-TG argmax");
            let ta1 = std::time::Instant::now();
            for _ in 0..a_iters {
                let arg = graph_a.forward_token(1, 0, None)?;
                assert_eq!(arg, arg1, "bench3_1tg timed argmax mismatch");
            }
            ta1.elapsed().as_secs_f64() * 1000.0 / f64::from(a_iters)
        };
        println!(
            "[BENCH M5 Pro] 152,064-Vocab Forward+Argmax (1L, H=64): 2-stage={arg2_ms:.3} ms vs 1-TG={arg1_ms:.3} ms (speedup={:.2}x)",
            arg1_ms / arg2_ms
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn quantize_fp8_slice_ref(vals: &mut [f32]) {
        for v in vals.iter_mut() {
            let bits = f32_to_fp8_e4m3_ref(*v);
            *v = fp8_e4m3_to_f32_ref(bits);
        }
    }

    #[cfg(target_os = "macos")]
    fn run_cpu_reference_fp8_kv(
        cfg: &MetalGraphConfig<'_>,
        embed: &[f32],
        final_norm: &[f32],
        lm_head: Option<&OwnedWeight>,
        layers: &[OwnedLayer],
        tokens: &[u32],
    ) -> Vec<f32> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mut k_caches = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; layers.len()];
        let mut v_caches = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; layers.len()];
        let mut last_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = embed[tok as usize * h..(tok as usize + 1) * h].to_vec();
            for (li, layer) in layers.iter().enumerate() {
                let OwnedLayer::Attn(a) = layer else { continue; };
                let mut norm = cpu_rmsnorm(&x, &a.input_norm, cfg.rms_norm_eps);
                cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut norm);
                let mut q = cpu_gemv(&a.q, &norm, a.q_b.as_deref());
                let mut k = cpu_gemv(&a.k, &norm, a.k_b.as_deref());
                let mut v = cpu_gemv(&a.v, &norm, a.v_b.as_deref());
                let half_r = cfg.head_dim / 2;
                for (heads, vec, qk_n) in [
                    (cfg.num_q_heads, &mut q, a.q_norm.as_deref()),
                    (cfg.num_kv_heads, &mut k, a.k_norm.as_deref()),
                ] {
                    for hd in 0..heads {
                        let sl = &mut vec[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                        if let Some(nw) = qk_n {
                            let normed = cpu_rmsnorm(sl, nw, cfg.rms_norm_eps);
                            sl.copy_from_slice(&normed);
                        }
                        for i in 0..half_r {
                            let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32);
                            let (s, c) = (pos as f32 * freq).sin_cos();
                            let (x0, x1) = (sl[i], sl[i + half_r]);
                            sl[i] = x0 * c - x1 * s;
                            sl[i + half_r] = x0 * s + x1 * c;
                        }
                    }
                }
                quantize_fp8_slice_ref(&mut k);
                quantize_fp8_slice_ref(&mut v);
                k_caches[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
                v_caches[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
                let scale = 1.0 / (cfg.head_dim as f32).sqrt();
                let heads_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
                let mut attn_out = vec![0.0f32; q_dim];
                for hd in 0..cfg.num_q_heads {
                    let kv_h = hd / heads_per_kv;
                    let qv = &q[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                    let scores: Vec<f32> = (0..=pos)
                        .map(|t| {
                            let kv = &k_caches[li][t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                            qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    for (t, &e) in exps.iter().enumerate() {
                        let p = e / sum_e;
                        let vv = &v_caches[li][t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                        for d in 0..cfg.head_dim {
                            attn_out[hd * cfg.head_dim + d] += p * vv[d];
                        }
                    }
                }
                cpu_wht_inplace(adaptive_wht_blk(q_dim, cfg.wht_block_size), &mut attn_out);
                let o_out = cpu_gemv(&a.o, &attn_out, a.o_b.as_deref());
                for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
                    *xv += *ov;
                }
                let mut m_norm = cpu_rmsnorm(&x, &a.post_attn_norm, cfg.rms_norm_eps);
                cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut m_norm);
                let g_out = cpu_gemv(&a.gate, &m_norm, None);
                let u_out = cpu_gemv(&a.up, &m_norm, None);
                let mut act: Vec<f32> = g_out.iter().zip(u_out.iter()).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                cpu_wht_inplace(adaptive_wht_blk(cfg.intermediate_size, cfg.wht_block_size), &mut act);
                let d_out = cpu_gemv(&a.down, &act, None);
                for (xv, dv) in x.iter_mut().zip(d_out.iter()) {
                    *xv += *dv;
                }
            }
            if pos + 1 == tokens.len() {
                let mut fn_x = cpu_rmsnorm(&x, final_norm, cfg.rms_norm_eps);
                last_logits = if let Some(lm) = lm_head {
                    cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut fn_x);
                    cpu_gemv(lm, &fn_x, None)
                } else {
                    Vec::new()
                };
            }
        }
        last_logits
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hw3_kv_cache_dtypes_prefill_decode_flash_decode_match_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        for (head_dim, hidden_size, label_hd) in [(64usize, 128usize, "hd64"), (128usize, 256usize, "hd128")] {
            for (kv_dtype, max_tol, dtype_name) in [
                (PRISM_KV_DTYPE_INT8, 3e-2_f32, "INT8"),
                (PRISM_KV_DTYPE_FP16, 5e-3_f32, "FP16"),
                (PRISM_KV_DTYPE_FP8, 3e-2_f32, "FP8"),
            ] {
                let cfg = MetalGraphConfig {
                    vocab_size: 48,
                    hidden_size,
                    intermediate_size: 256,
                    num_layers: 2,
                    num_q_heads: hidden_size / head_dim * 2,
                    num_kv_heads: hidden_size / head_dim,
                    head_dim,
                    max_seq_len: 300,
                    group_size: 64,
                    wht_block_size: 128,
                    rms_norm_eps: 1e-6,
                    rope_theta: 10000.0,
                    quant_mode: METAL_QUANT_W8,
                    act_kind: METAL_ACT_SWIGLU,
                    embed_scale: 1.0,
                    kv_cache_dtype: kv_dtype,
                    kv_slot_count: 1,
                    ..Default::default()
                };
                let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 51, 0.12);
                let final_norm = vec![1.0f32; cfg.hidden_size];
                let layer_scale = 0.14 * (128.0 / hidden_size as f32).sqrt();
                let layers = [
                    pack_layer_with_mode(&cfg, 301, METAL_QUANT_W8, true, layer_scale),
                    pack_layer_with_mode(&cfg, 401, METAL_QUANT_W8, true, layer_scale),
                ];
                let mut lm = pack_weight(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    cfg.group_size,
                    cfg.wht_block_size,
                    501,
                    false,
                );
                scale_owned_weight(&mut lm, 0.15 * (128.0 / hidden_size as f32).sqrt());
                let layer_refs: Vec<MetalGraphLayerRef<'_>> =
                    layers.iter().map(OwnedLayer::as_ref).collect();
                let graph = MetalCausalGraph::create(
                    cfg,
                    &embed,
                    &final_norm,
                    Some(lm.as_ref()),
                    &layer_refs,
                )?;
                assert_eq!(graph.kv_cache_dtype(), kv_dtype);

                // 1) Short prefill (10 tokens < 16 -> g_gqa_attention) + decode at pos=10 (<= 256 -> g_gqa_attention)
                let short_tokens: Vec<u32> = (0u32..11u32).map(|i| (i * 5 + 1) % 48).collect();
                let short_cpu =
                    run_cpu_reference(&cfg, &embed, &final_norm, Some(&lm), &layers, &short_tokens);
                let short_cpu_arg = short_cpu
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(i, _)| i as u32);
                let _ = graph.prefill_tokens(&short_tokens[..10], 0, None)?;
                let mut short_gpu = vec![0.0f32; cfg.vocab_size];
                let short_gpu_arg = graph.forward_token(short_tokens[10], 10, Some(&mut short_gpu))?;
                let short_err = short_gpu
                    .iter()
                    .zip(&short_cpu)
                    .map(|(g, c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                if kv_dtype == PRISM_KV_DTYPE_FP8 {
                    let short_fp8_ref = run_cpu_reference_fp8_kv(&cfg, &embed, &final_norm, Some(&lm), &layers, &short_tokens);
                    let short_fp8_err = short_gpu.iter().zip(&short_fp8_ref).map(|(g, c)| (g - c).abs()).fold(0.0f32, f32::max);
                    assert!(short_fp8_err < 1e-2, "{dtype_name}/{label_hd} short_fp8_err={short_fp8_err} >= 1e-2");
                }
                assert_eq!(
                    short_gpu_arg, short_cpu_arg,
                    "{dtype_name}/{label_hd} short argmax mismatch"
                );
                assert!(
                    short_err < max_tol,
                    "{dtype_name}/{label_hd} short max_abs_err={short_err} >= {max_tol}"
                );

                // 2) Long prefill (260 tokens -> g_flash_attn_prefill) + FlashDecoding (cur_seq > 256 -> g_flash_decode_split/reduce)
                graph.reset_kv(false);
                let long_tokens: Vec<u32> = (0u32..264u32).map(|i| (i * 11 + 3) % 48).collect();
                let long_cpu =
                    run_cpu_reference(&cfg, &embed, &final_norm, Some(&lm), &layers, &long_tokens);
                let long_cpu_arg = long_cpu
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(i, _)| i as u32);
                let _ = graph.prefill_tokens(&long_tokens[..260], 0, None)?;
                for (offset, &tok) in long_tokens[260..263].iter().enumerate() {
                    let _ = graph.forward_token(tok, 260 + offset, None)?;
                }
                let mut long_gpu = vec![0.0f32; cfg.vocab_size];
                let long_gpu_arg = graph.forward_token(long_tokens[263], 263, Some(&mut long_gpu))?;
                let long_err = long_gpu
                    .iter()
                    .zip(&long_cpu)
                    .map(|(g, c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                if kv_dtype == PRISM_KV_DTYPE_FP8 {
                    let long_fp8_ref = run_cpu_reference_fp8_kv(&cfg, &embed, &final_norm, Some(&lm), &layers, &long_tokens);
                    let long_fp8_err = long_gpu.iter().zip(&long_fp8_ref).map(|(g, c)| (g - c).abs()).fold(0.0f32, f32::max);
                    assert!(long_fp8_err < 1e-2, "{dtype_name}/{label_hd} long_fp8_err={long_fp8_err} >= 1e-2");
                }
                assert_eq!(
                    long_gpu_arg, long_cpu_arg,
                    "{dtype_name}/{label_hd} flash_decode argmax mismatch"
                );
                assert!(
                    long_err < max_tol,
                    "{dtype_name}/{label_hd} flash_decode max_abs_err={long_err} >= {max_tol}"
                );
                println!(
                    "[HW3 PARITY] kv_cache_dtype={dtype_name} {label_hd}: short_err={short_err:.6}, flash_prefill+flash_decode(seq=264) err={long_err:.6} (< {max_tol})"
                );
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hw3_verify_tree_tokens_branching_and_tree_mask_support()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let dev = crate::HalDevice::initialize(crate::AccelBackend::Metal, None)?;
        assert!(
            dev.verify_tree_mask_support(crate::HalVerifyMaskMode::TreeMask),
            "Metal HalDevice must report HAL_VERIFY_MASK_TREE support"
        );
        assert!(
            dev.supports_multi_slot_kv_graph(),
            "Metal HalDevice must report multi-slot KV graph support"
        );

        for (use_tied, kv_dtype, label) in [
            (false, PRISM_KV_DTYPE_FP16, "untied_FP16"),
            (true, PRISM_KV_DTYPE_INT8, "tied_INT8"),
        ] {
            let cfg = MetalGraphConfig {
                vocab_size: 48,
                hidden_size: 128,
                intermediate_size: 256,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 64,
                group_size: 64,
                wht_block_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: METAL_QUANT_W4_HADAMARD_128,
                partial_rotary_dim: 16,
                attn_output_gate: 1,
                act_kind: METAL_ACT_SWIGLU,
                final_logit_softcap: 30.0,
                embed_scale: 1.0,
                kv_cache_dtype: kv_dtype,
                kv_slot_count: 1,
                ..Default::default()
            };
            let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 71, 0.18);
            let final_norm = vec![1.0f32; cfg.hidden_size];
            let layers = [
                pack_layer_with_mode(&cfg, 601, METAL_QUANT_W4_HADAMARD_128, true, 0.4),
                pack_layer_with_mode(&cfg, 701, METAL_QUANT_W8, true, 0.4),
            ];
            let lm = (!use_tied).then(|| {
                let mut w = pack_weight(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    cfg.group_size,
                    cfg.wht_block_size,
                    801,
                    true,
                );
                scale_owned_weight(&mut w, 0.4);
                w
            });
            let layer_refs: Vec<MetalGraphLayerRef<'_>> =
                layers.iter().map(OwnedLayer::as_ref).collect();
            let graph = MetalCausalGraph::create(
                cfg,
                &embed,
                &final_norm,
                lm.as_ref().map(OwnedWeight::as_ref),
                &layer_refs,
            )?;
            assert!(graph.supports_verify_tree_tokens());

            let prefix = [3u32, 9, 17, 25, 31, 4, 12, 22, 35, 41, 6, 15];
            let base_pos = prefix.len();

            // 5-node branching tree: 0 -> A(1->2) and 0 -> B(3->4)
            let tree_tokens = [7u32, 19, 28, 33, 44];
            let tree_pos = [
                base_pos as u32,
                (base_pos + 1) as u32,
                (base_pos + 2) as u32,
                (base_pos + 1) as u32,
                (base_pos + 2) as u32,
            ];
            let tree_masks = [
                0b0_0001u64, // node 0
                0b0_0011u64, // node 1: 0 -> 1
                0b0_0111u64, // node 2: 0 -> 1 -> 2
                0b0_1001u64, // node 3: 0 -> 3
                0b1_1001u64, // node 4: 0 -> 3 -> 4
            ];

            // Branch A independent causal reference: prefix + [0, 1, 2]
            let _ = graph.prefill_tokens(&prefix, 0, None)?;
            let mut ref_logits = vec![0.0f32; 5 * cfg.vocab_size];
            let mut ref_argmax = [0u32; 5];
            ref_argmax[0] =
                graph.forward_token(tree_tokens[0], base_pos, Some(&mut ref_logits[0..cfg.vocab_size]))?;
            ref_argmax[1] = graph.forward_token(
                tree_tokens[1],
                base_pos + 1,
                Some(&mut ref_logits[cfg.vocab_size..2 * cfg.vocab_size]),
            )?;
            ref_argmax[2] = graph.forward_token(
                tree_tokens[2],
                base_pos + 2,
                Some(&mut ref_logits[2 * cfg.vocab_size..3 * cfg.vocab_size]),
            )?;
            // Post-branch-A follow-up decode token
            let mut ref_follow_logits = vec![0.0f32; cfg.vocab_size];
            let ref_follow_arg = graph.forward_token(11, base_pos + 3, Some(&mut ref_follow_logits))?;

            // Branch B independent causal reference: prefix + [0, 3, 4]
            graph.reset_kv(false);
            let _ = graph.prefill_tokens(&prefix, 0, None)?;
            let _ = graph.forward_token(tree_tokens[0], base_pos, None)?;
            ref_argmax[3] = graph.forward_token(
                tree_tokens[3],
                base_pos + 1,
                Some(&mut ref_logits[3 * cfg.vocab_size..4 * cfg.vocab_size]),
            )?;
            ref_argmax[4] = graph.forward_token(
                tree_tokens[4],
                base_pos + 2,
                Some(&mut ref_logits[4 * cfg.vocab_size..5 * cfg.vocab_size]),
            )?;

            // Batched HAL_VERIFY_MASK_TREE execution in 1 pass
            graph.reset_kv(false);
            let _ = graph.prefill_tokens(&prefix, 0, None)?;
            let mut tree_logits = vec![0.0f32; 5 * cfg.vocab_size];
            let tree_argmax = graph.verify_tree_tokens(
                &tree_tokens,
                &tree_pos,
                &tree_masks,
                base_pos,
                Some(&mut tree_logits),
            )?;
            assert_eq!(tree_argmax.as_slice(), &ref_argmax, "{label}: 5-node tree argmax mismatch");
            let max_tree_diff = tree_logits
                .iter()
                .zip(&ref_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_tree_diff < 2e-2,
                "{label}: 5-node tree logit diff={max_tree_diff} >= 2e-2"
            );

            // Follow-up decode along accepted Branch A (slots base_pos..base_pos+3 already hold 0,1,2)
            let mut post_tree_logits = vec![0.0f32; cfg.vocab_size];
            let post_tree_arg =
                graph.forward_token(11, base_pos + 3, Some(&mut post_tree_logits))?;
            assert_eq!(post_tree_arg, ref_follow_arg, "{label}: post-tree follow argmax mismatch");
            let follow_diff = post_tree_logits
                .iter()
                .zip(&ref_follow_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(follow_diff < 2e-2, "{label}: post-tree follow diff={follow_diff} >= 2e-2");

            // 16-node wide tree (PRISM_MAX_TREE_VERIFY_TOKENS == 16) verifying `!is_tree` flash guard!
            // Tree: 0 -> [1->2->3, 4->5->6, 7->8->9, 10->11->12, 13->14->15]
            let tokens16: Vec<u32> = (0u32..16u32).map(|i| (i * 3 + 5) % 48).collect();
            let pos16: [u32; 16] = [
                base_pos as u32,
                (base_pos + 1) as u32, (base_pos + 2) as u32, (base_pos + 3) as u32,
                (base_pos + 1) as u32, (base_pos + 2) as u32, (base_pos + 3) as u32,
                (base_pos + 1) as u32, (base_pos + 2) as u32, (base_pos + 3) as u32,
                (base_pos + 1) as u32, (base_pos + 2) as u32, (base_pos + 3) as u32,
                (base_pos + 1) as u32, (base_pos + 2) as u32, (base_pos + 3) as u32,
            ];
            let mut masks16 = [0u64; 16];
            masks16[0] = 1u64 << 0;
            for b in 0..5usize {
                let c1 = 1 + b * 3;
                let c2 = c1 + 1;
                let c3 = c1 + 2;
                masks16[c1] = masks16[0] | (1u64 << c1);
                masks16[c2] = masks16[c1] | (1u64 << c2);
                masks16[c3] = masks16[c2] | (1u64 << c3);
            }
            let mut seq16_logits = vec![0.0f32; 16 * cfg.vocab_size];
            let mut seq16_args = [0u32; 16];
            for b in 0..5usize {
                graph.reset_kv(false);
                let _ = graph.prefill_tokens(&prefix, 0, None)?;
                let c1 = 1 + b * 3;
                let c2 = c1 + 1;
                let c3 = c1 + 2;
                let r0 = graph.forward_token(
                    tokens16[0],
                    base_pos,
                    (b == 0).then_some(&mut seq16_logits[0..cfg.vocab_size]),
                )?;
                if b == 0 {
                    seq16_args[0] = r0;
                }
                for (step, node) in [c1, c2, c3].into_iter().enumerate() {
                    seq16_args[node] = graph.forward_token(
                        tokens16[node],
                        base_pos + 1 + step,
                        Some(&mut seq16_logits[node * cfg.vocab_size..(node + 1) * cfg.vocab_size]),
                    )?;
                }
            }
            graph.reset_kv(false);
            let _ = graph.prefill_tokens(&prefix, 0, None)?;
            let mut tree16_logits = vec![0.0f32; 16 * cfg.vocab_size];
            let tree16_args = graph.verify_tree_tokens(
                &tokens16,
                &pos16,
                &masks16,
                base_pos,
                Some(&mut tree16_logits),
            )?;
            assert_eq!(tree16_args.as_slice(), &seq16_args, "{label}: 16-node tree argmax mismatch");
            let max16_diff = tree16_logits
                .iter()
                .zip(&seq16_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max16_diff < 2e-2, "{label}: 16-node tree diff={max16_diff} >= 2e-2");
            println!(
                "[HW3 PARITY] verify_tree_tokens ({label}): M=5 max_diff={max_tree_diff:.6}, follow_diff={follow_diff:.6}, M=16 max_diff={max16_diff:.6}, argmax=EXACT"
            );
        }
        Ok(())
    }

    #[test]
    fn swa_stub_disables_verify_tree_tokens() {
        let g = MetalCausalGraph {
            handle: 0,
            vocab_size: 32,
            hidden_size: 16,
            max_seq_len: 32,
            num_layers: 2,
            group_size: 16,
            ple_dim: 0,
            qwen4_hc_count: 0,
            qwen4_hc_lowrank: 0,
            has_gdn: false,
            has_sliding_window: true,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 1,
            qwen4_attached: AtomicBool::new(false),
            has_gpu_ple_table: AtomicBool::new(false),
                has_gpu_embed_ggml: AtomicBool::new(false),
            qwen4_ple_embed_dim: AtomicUsize::new(0),
            qwen4_ple_total_embed_dim: AtomicUsize::new(0),
            plugin: None,
            external_moe_ctx: Mutex::new(None),
        };
        assert!(g.has_sliding_window());
        assert!(!g.supports_verify_tree_tokens());
        assert!(matches!(
            g.verify_tree_tokens(&[1, 2], &[0, 1], &[1, 3], 0, None),
            Err(HalError::Unavailable(_))
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn swa_layer_rejects_in_place_tree_verify_and_preserves_ring_kv()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            partial_rotary_dim: 0,
            attn_output_gate: 0,
            act_kind: METAL_ACT_SWIGLU,
            final_logit_softcap: 0.0,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 1,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 17, 0.15);
        let final_norm = vec![1.0f32; cfg.hidden_size];
        let l0 = pack_layer_with_mode(&cfg, 101, METAL_QUANT_W8, false, 0.3);
        let mut l1 = pack_layer_with_mode(&cfg, 201, METAL_QUANT_W8, false, 0.3);
        if let OwnedLayer::Attn(ref mut attn) = l1 {
            attn.sliding_window = 4;
        }
        let layers = [l0, l1];
        let layer_refs: Vec<MetalGraphLayerRef<'_>> = layers.iter().map(OwnedLayer::as_ref).collect();
        let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

        assert!(graph.has_sliding_window());
        assert!(!graph.supports_verify_tree_tokens());

        let prefix = [1u32, 2, 3, 4, 5, 6]; // > sliding_window=4
        let _ = graph.prefill_tokens(&prefix, 0, None)?;
        let mut clean_logits = vec![0.0f32; cfg.vocab_size];
        let clean_arg = graph.forward_token(7, prefix.len(), Some(&mut clean_logits))?;

        let tree_tokens = [8u32, 9, 10];
        let tree_pos = [prefix.len() as u32, (prefix.len() + 1) as u32, (prefix.len() + 1) as u32];
        let tree_masks = [0b001u64, 0b011u64, 0b101u64];
        assert!(matches!(
            graph.verify_tree_tokens(&tree_tokens, &tree_pos, &tree_masks, prefix.len(), None),
            Err(HalError::Unavailable(_))
        ));

        // Direct FFI check: Objective-C/Metal layer loop must also reject SWA models.
        let mut ffi_arg = [0u32; 3];
        let ffi_rc = unsafe {
            prism_metal_graph_verify_tree_tokens(
                graph.handle,
                tree_tokens.as_ptr(),
                tree_pos.as_ptr(),
                tree_masks.as_ptr(),
                3,
                prefix.len() as u32,
                ffi_arg.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        assert_ne!(ffi_rc, 0, "prism_metal_graph_verify_tree_tokens must reject SWA layers");

        // Ensure KV state was untouched by the rejected tree_verify call.
        graph.reset_kv(false);
        let _ = graph.prefill_tokens(&prefix, 0, None)?;
        let mut after_logits = vec![0.0f32; cfg.vocab_size];
        let after_arg = graph.forward_token(7, prefix.len(), Some(&mut after_logits))?;
        assert_eq!(clean_arg, after_arg);
        let max_diff = clean_logits
            .iter()
            .zip(&after_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "SWA logits drifted after rejected tree_verify: {max_diff}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qwen4_ple_gpu_reset_and_slot_switch_no_stale_residue()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let hc = 2usize;
        let lr = 4usize;
        let ple_dim = 64usize;
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            partial_rotary_dim: 0,
            attn_output_gate: 0,
            act_kind: METAL_ACT_SWIGLU,
            final_logit_softcap: 0.0,
            embed_scale: 1.0,
            qwen4_hc_count: hc as u32,
            qwen4_hc_lowrank: lr as u32,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 2,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * h, 31, 0.12);
        let final_norm = vec![1.0f32; h];
        let layer = pack_layer_with_mode(&cfg, 301, METAL_QUANT_W8, false, 0.25);
        let layer_refs = [layer.as_ref()];
        let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &layer_refs)?;

        let hc_h = hc * h;
        let hc_norm = vec![1.0f32; hc_h];
        let hc_down = make_f32_vec(lr * hc_h, 302, 0.05);
        let hc_up = make_f32_vec(hc_h * lr, 303, 0.05);
        let hc_inj = make_f32_vec(hc * hc_h, 304, 0.05);
        let q4_layer = MetalQwen4LayerRef {
            attn_hc_norm: &hc_norm,
            attn_hc_down: &hc_down,
            attn_hc_up: &hc_up,
            attn_hc_inject: &hc_inj,
            mlp_hc_norm: &hc_norm,
            mlp_hc_down: &hc_down,
            mlp_hc_up: &hc_up,
            mlp_hc_inject: &hc_inj,
            shared_expert_gate: None,
        };
        let key_proj = pack_weight(hc_h, ple_dim, cfg.group_size, cfg.wht_block_size, 305, false);
        let val_proj = pack_weight(h, ple_dim, cfg.group_size, cfg.wht_block_size, 306, false);
        let norm_key = vec![1.0f32; hc_h];
        let norm_query = vec![1.0f32; hc_h];
        let norm_conv = vec![1.0f32; hc_h];
        let conv_k = 4usize;
        let conv_w = make_f32_vec(hc_h * conv_k, 307, 0.2);
        let ple_ref = MetalQwen4PleRef {
            layer_idx: 0,
            embed_dim: ple_dim,
            conv_kernel: conv_k,
            conv_dilation: 1,
            key_proj: key_proj.as_ref(),
            value_proj: val_proj.as_ref(),
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv1d_weight: &conv_w,
        };
        graph.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], Some(ple_ref))?;

        let ple0 = make_f32_vec(ple_dim, 401, 0.35);
        let ple1 = make_f32_vec(ple_dim, 402, 0.35);
        let ple2 = make_f32_vec(ple_dim, 403, 0.35);
        let ple_pollute = make_f32_vec(ple_dim, 404, 0.9);

        // Baseline clean run on slot 0: pos = 0, 1, 2
        graph.select_kv_slot(0)?;
        graph.set_qwen4_ple_layer_embed(0, &ple0)?;
        let mut ref_pos0 = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(1, 0, Some(&mut ref_pos0))?;
        graph.set_qwen4_ple_layer_embed(0, &ple1)?;
        let _ = graph.forward_token(2, 1, None)?;
        graph.set_qwen4_ple_layer_embed(0, &ple2)?;
        let mut ref_pos2 = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(3, 2, Some(&mut ref_pos2))?;

        // Pollute the conv ring with extra tokens (without calling reset_kv!)
        graph.set_qwen4_ple_layer_embed(0, &ple_pollute)?;
        for p in 3..7 {
            let _ = graph.forward_token(5, p, None)?;
        }

        // Re-running from pos=0 must GPU-reset the entire conv ring & cursor (not just slot 0!)
        graph.set_qwen4_ple_layer_embed(0, &ple0)?;
        let mut got_pos0 = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(1, 0, Some(&mut got_pos0))?;
        let d0 = ref_pos0.iter().zip(&got_pos0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d0 < 1e-5, "pos=0 GPU conv ring reset drifted: {d0}");

        graph.set_qwen4_ple_layer_embed(0, &ple1)?;
        let _ = graph.forward_token(2, 1, None)?;
        graph.set_qwen4_ple_layer_embed(0, &ple2)?;
        let mut got_pos2 = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(3, 2, Some(&mut got_pos2))?;
        let d2 = ref_pos2.iter().zip(&got_pos2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d2 < 1e-5, "post-reset pos=2 conv ring tap residue detected: {d2}");

        // Slot switch + non-zero pos resume must also reset ring without stale residue from slot 0.
        graph.select_kv_slot(1)?;
        graph.reset_kv_slot(1, false)?;
        graph.set_qwen4_ple_layer_embed(0, &ple0)?;
        let _ = graph.forward_token(1, 0, None)?;
        graph.set_qwen4_ple_layer_embed(0, &ple1)?;
        let _ = graph.forward_token(2, 1, None)?;

        // Pollute slot 0 again, then switch back to slot 1 and resume at pos=2.
        graph.select_kv_slot(0)?;
        graph.set_qwen4_ple_layer_embed(0, &ple_pollute)?;
        let _ = graph.forward_token(4, 0, None)?;
        let _ = graph.forward_token(5, 1, None)?;

        graph.select_kv_slot(1)?;
        graph.set_qwen4_ple_layer_embed(0, &ple2)?;
        let mut slot1_resume = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(3, 2, Some(&mut slot1_resume))?;

        // Compare against a clean single-step reset at pos=2 on slot 1
        graph.reset_kv_slot(1, false)?;
        graph.set_qwen4_ple_layer_embed(0, &ple0)?;
        let _ = graph.forward_token(1, 0, None)?;
        graph.set_qwen4_ple_layer_embed(0, &ple1)?;
        let _ = graph.forward_token(2, 1, None)?;
        graph.reset_kv_slot(1, false)?; // clean KV? No, we want KV at 0..2 intact with zeroed ring:
        // Wait: compare against non-contiguous pos=2 after reset on same slot!
        // Since KV at 0..2 was reset above, rebuild KV 0..2 and verify non-contiguous jump resets ring cleanly:
        graph.set_qwen4_ple_layer_embed(0, &ple0)?;
        let _ = graph.forward_token(1, 0, None)?;
        graph.set_qwen4_ple_layer_embed(0, &ple1)?;
        let _ = graph.forward_token(2, 1, None)?;
        // Jump pos=5 -> pos=2 triggers non-contiguous reset (same behavior as slot switch at pos=2)
        graph.set_qwen4_ple_layer_embed(0, &ple_pollute)?;
        let _ = graph.forward_token(6, 5, None)?;
        graph.set_qwen4_ple_layer_embed(0, &ple2)?;
        let mut noncontig_resume = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(3, 2, Some(&mut noncontig_resume))?;
        let d_switch = slot1_resume
            .iter()
            .zip(&noncontig_resume)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d_switch < 1e-5, "slot-switch vs non-contiguous reset drifted: {d_switch}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hw3_multi_slot_kv_switching_zero_corruption()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        for (kv_dtype, dtype_name) in [
            (PRISM_KV_DTYPE_INT8, "INT8"),
            (PRISM_KV_DTYPE_FP16, "FP16"),
            (PRISM_KV_DTYPE_FP8, "FP8"),
        ] {
            let cfg = MetalGraphConfig {
                vocab_size: 48,
                hidden_size: 128,
                intermediate_size: 256,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 128,
                group_size: 64,
                wht_block_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                embed_scale: 1.0,
                kv_cache_dtype: kv_dtype,
                kv_slot_count: 4,
                ..Default::default()
            };
            let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 83, 0.15);
            let final_norm = vec![1.0f32; cfg.hidden_size];
            let layers = [
                pack_layer_with_mode(&cfg, 901, METAL_QUANT_W8, true, 0.2),
                pack_layer_with_mode(&cfg, 951, METAL_QUANT_W8, true, 0.2),
            ];
            let lm = pack_weight(
                cfg.vocab_size,
                cfg.hidden_size,
                cfg.group_size,
                cfg.wht_block_size,
                991,
                false,
            );
            let layer_refs: Vec<MetalGraphLayerRef<'_>> =
                layers.iter().map(OwnedLayer::as_ref).collect();
            let graph = MetalCausalGraph::create(
                cfg,
                &embed,
                &final_norm,
                Some(lm.as_ref()),
                &layer_refs,
            )?;
            assert_eq!(graph.kv_slot_count(), 4);
            assert!(graph.select_kv_slot(4).is_err());
            assert!(graph.reset_kv_slot(4, false).is_err());

            let tenant_a_prefix: Vec<u32> = (0u32..24u32).map(|i| (i * 5 + 2) % 48).collect();
            let tenant_b_prefix: Vec<u32> = (0u32..40u32).map(|i| (i * 9 + 7) % 48).collect();

            // 1) Baseline uninterrupted Tenant A in slot 0
            graph.select_kv_slot(0)?;
            graph.reset_kv_slot(0, true)?;
            let _ = graph.prefill_tokens(&tenant_a_prefix, 0, None)?;
            let _ = graph.forward_token(14, tenant_a_prefix.len(), None)?;
            let mut baseline_logits = vec![0.0f32; cfg.vocab_size];
            let baseline_arg =
                graph.forward_token(29, tenant_a_prefix.len() + 1, Some(&mut baseline_logits))?;

            // 2) Interleaved multi-slot execution: A in slot 0 -> B in slot 1 -> scratch slot 2 + wipe -> back to A in slot 0
            graph.reset_kv_slot(0, true)?;
            let _ = graph.prefill_tokens(&tenant_a_prefix, 0, None)?;
            let _ = graph.forward_token(14, tenant_a_prefix.len(), None)?;

            graph.select_kv_slot(1)?;
            graph.reset_kv_slot(1, false)?;
            let _ = graph.prefill_tokens(&tenant_b_prefix, 0, None)?;
            let mut b_logits = vec![0.0f32; cfg.vocab_size];
            let _ = graph.forward_token(33, tenant_b_prefix.len(), Some(&mut b_logits))?;

            graph.select_kv_slot(2)?;
            let _ = graph.prefill_tokens(&[1, 2, 3, 4], 0, None)?;
            graph.reset_kv_slot(2, true)?;

            graph.select_kv_slot(0)?;
            let mut resumed_logits = vec![0.0f32; cfg.vocab_size];
            let resumed_arg =
                graph.forward_token(29, tenant_a_prefix.len() + 1, Some(&mut resumed_logits))?;
            let max_diff = resumed_logits
                .iter()
                .zip(&baseline_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(resumed_arg, baseline_arg, "{dtype_name}: multi-slot argmax mismatch");
            assert!(
                max_diff == 0.0,
                "{dtype_name}: multi-slot resumed logits differed from uninterrupted baseline by {max_diff}"
            );
            println!(
                "[HW3 PARITY] multi-slot KV (4 slots, {dtype_name}): bit-exact resumed diff={max_diff:.6}, argmax={resumed_arg}"
            );
        }
        Ok(())
    }

    #[test]
    fn fp8_and_nvfp4_reference_pack_and_cpu_gemv_roundtrip() {
        for &val in &[0.0f32, 0.5, -1.5, 3.0, -6.0] {
            let fp8_rt = fp8_e4m3_to_f32_ref(f32_to_fp8_e4m3_ref(val));
            assert!(
                (fp8_rt - val).abs() <= 1e-6,
                "fp8 roundtrip mismatch for {val}: got {fp8_rt}"
            );
            let fp4_rt = nvfp4_e2m1_to_f32_ref(f32_to_nvfp4_e2m1_ref(val));
            assert!(
                (fp4_rt - val).abs() <= 1e-6,
                "nvfp4 roundtrip mismatch for {val}: got {fp4_rt}"
            );
        }

        let out_dim = 4usize;
        let in_dim = 16usize;
        let group_size = 8usize;
        let x = make_f32_vec(in_dim, 77, 1.0);
        let bias = [0.1f32, -0.2, 0.05, 0.3];

        for (ue8m0, seed) in [(false, 11usize), (true, 13usize)] {
            let w = pack_fp8_weight(out_dim, in_dim, group_size, seed, ue8m0);
            assert!(matches!(w.as_ref(), MetalWeightRef::Fp8 { ue8m0: flag, .. } if flag == ue8m0));
            let y = cpu_gemv(&w, &x, Some(&bias));
            assert_eq!(y.len(), out_dim);
            let raw = make_f32_vec(out_dim * in_dim, seed, 0.4);
            for r in 0..out_dim {
                let exact: f32 = (0..in_dim).map(|j| raw[r * in_dim + j] * x[j]).sum::<f32>() + bias[r];
                assert!(y[r].is_finite());
                assert!(
                    (y[r] - exact).abs() < 0.1,
                    "fp8(ue8m0={ue8m0}) row {r} err too large: got {}, exact {exact}",
                    y[r]
                );
            }
        }

        let seed = 17usize;
        let w4 = pack_nvfp4_weight(out_dim, in_dim, group_size, seed);
        assert!(matches!(w4.as_ref(), MetalWeightRef::Nvfp4 { .. }));
        let y4 = cpu_gemv(&w4, &x, Some(&bias));
        assert_eq!(y4.len(), out_dim);
        let raw4 = make_f32_vec(out_dim * in_dim, seed, 0.4);
        for r in 0..out_dim {
            let exact: f32 = (0..in_dim).map(|j| raw4[r * in_dim + j] * x[j]).sum::<f32>() + bias[r];
            assert!(y4[r].is_finite());
            assert!(
                (y4[r] - exact).abs() < 0.35,
                "nvfp4 row {r} err too large: got {}, exact {exact}",
                y4[r]
            );
        }
    }

    #[cfg(target_os = "macos")]
    fn f16_round_ref(x: f32) -> f32 {
        if x == 0.0 || !x.is_finite() {
            return x;
        }
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x7F_FFFF;
        if exp > 15 {
            return f32::from_bits(((sign as u32) << 16) | 0x7F80_0000);
        }
        let h_bits = if exp < -14 {
            let shift = (-14 - exp) + 13;
            if shift > 24 {
                sign
            } else {
                let m = (0x80_0000 | mant) >> shift;
                sign | (m as u16 & 0x03FF)
            }
        } else {
            let round = (mant + 0x1000) >> 13;
            let he = exp + 15 + ((round >> 10) as i32);
            if he >= 31 {
                sign | 0x7C00
            } else {
                sign | ((he as u16) << 10) | (round as u16 & 0x03FF)
            }
        };
        let s32 = ((h_bits as u32) & 0x8000) << 16;
        let e16 = (h_bits >> 10) & 0x1F;
        let m16 = (h_bits & 0x03FF) as u32;
        if e16 == 0 {
            let v = (m16 as f32) * (1.0 / (1 << 24) as f32);
            if s32 != 0 { -v } else { v }
        } else {
            f32::from_bits(s32 | (((e16 as u32) + 112) << 23) | (m16 << 13))
        }
    }

    #[cfg(target_os = "macos")]
    fn make_valid_ggml_tensor(
        kind: GgmlQuantKind,
        rows: usize,
        cols: usize,
        seed: usize,
    ) -> Result<Vec<u8>, HalError> {
        let rb = kind.row_bytes(cols)?;
        let bb = kind.block_bytes();
        let nb = cols / kind.block_elems();
        let mut raw = vec![0u8; rows * rb];
        let scales_f16 = [[0x00u8, 0x30u8], [0x00, 0x34], [0x00, 0xB0], [0x00, 0x2C]];
        for row in 0..rows {
            for b in 0..nb {
                let blk = &mut raw[row * rb + b * bb..row * rb + (b + 1) * bb];
                for (i, byte) in blk.iter_mut().enumerate() {
                    *byte = (((row * 31 + b * 17 + i * 13 + seed) % 211) as u8).wrapping_sub(90);
                }
                let sc = scales_f16[(row + b + seed) % scales_f16.len()];
                match kind {
                    GgmlQuantKind::F32 => {
                        let v = ((((row * 7 + b * 3 + seed) % 19) as f32) - 9.0) * 0.05;
                        blk.copy_from_slice(&v.to_le_bytes());
                    }
                    GgmlQuantKind::Mxfp4 => blk[0] = 124 + ((row + b + seed) % 4) as u8,
                    GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                        blk[0..2].copy_from_slice(&sc);
                        blk[2..4].copy_from_slice(&[0x00, 0x28]);
                    }
                    GgmlQuantKind::Q6K => blk[208..210].copy_from_slice(&sc),
                    GgmlQuantKind::Q80 | GgmlQuantKind::Q40 => blk[0..2].copy_from_slice(&sc),
                    _ => {}
                }
            }
        }
        Ok(raw)
    }

    #[cfg(target_os = "macos")]
    struct F32GgmlMat {
        bytes: Vec<u8>,
        out_dim: usize,
        in_dim: usize,
    }

    #[cfg(target_os = "macos")]
    impl F32GgmlMat {
        fn new(out_dim: usize, in_dim: usize, seed: usize, scale: f32) -> Self {
            let f32s = make_f32_vec(out_dim * in_dim, seed, scale);
            let mut bytes = Vec::with_capacity(f32s.len() * 4);
            for &v in &f32s {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self { bytes, out_dim, in_dim }
        }

        fn empty() -> Self {
            Self {
                bytes: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            }
        }

        fn as_ref(&self) -> MetalWeightRef<'_> {
            MetalWeightRef::Ggml {
                kind: GgmlQuantKind::F32,
                weights: &self.bytes,
            }
        }

        fn cpu_gemv(&self, x: &[f32]) -> Result<Vec<f32>, crate::HalError> {
            let mut out = vec![0.0f32; self.out_dim];
            crate::ggml_quant::gemv_ggml_raw(
                GgmlQuantKind::F32,
                self.out_dim,
                self.in_dim,
                &self.bytes,
                x,
                &mut out,
            )?;
            Ok(out)
        }
    }

    #[cfg(target_os = "macos")]
    struct F32AttnLayer {
        input_norm: Vec<f32>,
        q: F32GgmlMat,
        k: F32GgmlMat,
        v: F32GgmlMat,
        o: F32GgmlMat,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        post_attn_norm: Vec<f32>,
        gate: F32GgmlMat,
        up: F32GgmlMat,
        down: F32GgmlMat,
    }

    #[cfg(target_os = "macos")]
    impl F32AttnLayer {
        fn new(cfg: &MetalGraphConfig<'_>, seed: usize, with_dense_mlp: bool) -> Self {
            Self::new_with_scale(cfg, seed, with_dense_mlp, 0.08)
        }

        fn new_with_scale(
            cfg: &MetalGraphConfig<'_>,
            seed: usize,
            with_dense_mlp: bool,
            scale: f32,
        ) -> Self {
            let h = cfg.hidden_size;
            let inter = cfg.intermediate_size;
            let q_dim = cfg.num_q_heads * cfg.head_dim;
            let kv_dim = cfg.num_kv_heads * cfg.head_dim;
            Self {
                input_norm: vec![1.0f32; h],
                q: F32GgmlMat::new(q_dim, h, seed + 1, scale),
                k: F32GgmlMat::new(kv_dim, h, seed + 2, scale),
                v: F32GgmlMat::new(kv_dim, h, seed + 3, scale),
                o: F32GgmlMat::new(h, q_dim, seed + 4, scale),
                q_norm: None,
                k_norm: None,
                post_attn_norm: vec![1.0f32; h],
                gate: if with_dense_mlp {
                    F32GgmlMat::new(inter, h, seed + 7, scale)
                } else {
                    F32GgmlMat::empty()
                },
                up: if with_dense_mlp {
                    F32GgmlMat::new(inter, h, seed + 8, scale)
                } else {
                    F32GgmlMat::empty()
                },
                down: if with_dense_mlp {
                    F32GgmlMat::new(h, inter, seed + 9, scale)
                } else {
                    F32GgmlMat::empty()
                },
            }
        }

        fn as_layer_ref(&self, with_dense_mlp: bool) -> MetalGraphLayerRef<'_> {
            MetalGraphLayerRef {
                input_norm: &self.input_norm,
                kind: MetalLayerKindRef::FullAttention {
                    q: self.q.as_ref(),
                    q_b: None,
                    k: self.k.as_ref(),
                    k_b: None,
                    v: self.v.as_ref(),
                    v_b: None,
                    o: self.o.as_ref(),
                    o_b: None,
                    q_norm: self.q_norm.as_deref(),
                    k_norm: self.k_norm.as_deref(),
                    sliding_window: 0,
                    num_kv_heads: 0,
                    head_dim: 0,
                    partial_rotary_dim: None,
                    rope_theta: 0.0,
                },
                post_attn_norm: &self.post_attn_norm,
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                inter_dim: 0,
                kv_source_layer: -1,
                moe_has_dense_mlp: with_dense_mlp,
                gate: with_dense_mlp.then(|| self.gate.as_ref()),
                up: with_dense_mlp.then(|| self.up.as_ref()),
                down: with_dense_mlp.then(|| self.down.as_ref()),
                gemma4_moe: None,
                gemma4_ple: None,
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn make_scaled_ext_ggml_tensor(
        kind: GgmlQuantKind,
        rows: usize,
        cols: usize,
        seed: usize,
    ) -> Result<Vec<u8>, HalError> {
        let mut raw = make_valid_ggml_tensor(kind, rows, cols, seed)?;
        let rb = kind.row_bytes(cols)?;
        let bb = kind.block_bytes();
        let nb = cols / kind.block_elems();
        // Keep block scales in O(0.01..0.06) so multi-layer Jacobian matches real GGUF weights.
        let small_f16 = [[0x00u8, 0x18u8], [0x00, 0x1C], [0x00, 0x98], [0x00, 0x14]];
        let q4k_f16 = [[0x00u8, 0x20u8], [0x00, 0x22], [0x00, 0xA0], [0x00, 0x1E]];
        for row in 0..rows {
            for b in 0..nb {
                let blk = &mut raw[row * rb + b * bb..row * rb + (b + 1) * bb];
                let sc = small_f16[(row + b + seed) % small_f16.len()];
                match kind {
                    GgmlQuantKind::Mxfp4 => blk[0] = 120 + ((row + b + seed) % 3) as u8,
                    GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                        blk[0..2].copy_from_slice(&q4k_f16[(row + b + seed) % q4k_f16.len()]);
                        blk[2..4].copy_from_slice(&[0x00, 0x18]);
                    }
                    GgmlQuantKind::Q80 | GgmlQuantKind::Q40 => blk[0..2].copy_from_slice(&sc),
                    GgmlQuantKind::Q6K => blk[208..210].copy_from_slice(&sc),
                    _ => {}
                }
            }
        }
        Ok(raw)
    }

    #[cfg(target_os = "macos")]
    type SyntheticExpertTuple =
        (Vec<u8>, GgmlQuantKind, Vec<u8>, GgmlQuantKind, Vec<u8>, GgmlQuantKind);

    #[cfg(target_os = "macos")]
    #[derive(Clone, Copy)]
    struct Phase2cLayerCpuSpec<'a> {
        attn: &'a F32AttnLayer,
        full_vec_qk_norm: bool,
        attn_sinks: Option<&'a [f32]>,
        moe_router_proj_w: Option<&'a [f32]>,
        moe_router_linear_bias: Option<&'a [f32]>,
        moe_gate_bias: Option<&'a [f32]>,
        moe_up_bias: Option<&'a [f32]>,
        moe_down_bias: Option<&'a [f32]>,
        moe_experts: &'a [SyntheticExpertTuple],
    }

    #[cfg(target_os = "macos")]
    fn run_phase2c_cpu_ref(
        cfg: &MetalGraphConfig<'_>,
        embed: &[f32],
        final_norm: &[f32],
        lm_head: &F32GgmlMat,
        layers: &[Phase2cLayerCpuSpec<'_>],
        tokens: &[u32],
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mi = cfg.moe_inter_dim as usize;
        let tk = cfg.moe_top_k as usize;
        let ne = cfg.moe_num_experts as usize;
        let mut k_caches = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; layers.len()];
        let mut v_caches = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; layers.len()];
        let mut last_logits = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x: Vec<f32> = embed[tok as usize * h..(tok as usize + 1) * h]
                .iter()
                .copied()
                .map(f16_round_ref)
                .collect();
            for (li, spec) in layers.iter().enumerate() {
                let a = spec.attn;
                let mut norm = cpu_rmsnorm(&x, &a.input_norm, cfg.rms_norm_eps);
                cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut norm);
                let mut q = a.q.cpu_gemv(&norm)?;
                let mut k = a.k.cpu_gemv(&norm)?;
                let v = a.v.cpu_gemv(&norm)?;

                if spec.full_vec_qk_norm {
                    if let Some(qn) = a.q_norm.as_deref() {
                        q = cpu_rmsnorm(&q, qn, cfg.rms_norm_eps);
                    }
                    if let Some(kn) = a.k_norm.as_deref() {
                        k = cpu_rmsnorm(&k, kn, cfg.rms_norm_eps);
                    }
                } else {
                    for (heads, vec, qk_n) in [
                        (cfg.num_q_heads, &mut q, a.q_norm.as_deref()),
                        (cfg.num_kv_heads, &mut k, a.k_norm.as_deref()),
                    ] {
                        if let Some(nw) = qk_n {
                            for hd in 0..heads {
                                let sl = &mut vec[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                                let normed = cpu_rmsnorm(sl, nw, cfg.rms_norm_eps);
                                sl.copy_from_slice(&normed);
                            }
                        }
                    }
                }
                let half_r = cfg.head_dim / 2;
                for (heads, vec) in [(cfg.num_q_heads, &mut q), (cfg.num_kv_heads, &mut k)] {
                    for hd in 0..heads {
                        let sl = &mut vec[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                        for i in 0..half_r {
                            let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32);
                            let (s, c) = (pos as f32 * freq).sin_cos();
                            let (x0, x1) = (sl[i], sl[i + half_r]);
                            sl[i] = x0 * c - x1 * s;
                            sl[i + half_r] = x0 * s + x1 * c;
                        }
                    }
                }
                if cfg.kv_cache_dtype == PRISM_KV_DTYPE_FP16 {
                    for i in 0..kv_dim {
                        k_caches[li][pos * kv_dim + i] = f16_round_ref(k[i]);
                        v_caches[li][pos * kv_dim + i] = f16_round_ref(v[i]);
                    }
                } else {
                    k_caches[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
                    v_caches[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
                }

                let scale = 1.0 / (cfg.head_dim as f32).sqrt();
                let heads_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
                let mut attn_out = vec![0.0f32; q_dim];
                for hd in 0..cfg.num_q_heads {
                    let kv_h = hd / heads_per_kv;
                    let qv = &q[hd * cfg.head_dim..(hd + 1) * cfg.head_dim];
                    let mut scores = Vec::with_capacity(pos + 1);
                    for t in 0..=pos {
                        let kv = &k_caches[li]
                            [t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                        let s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        scores.push(s);
                    }
                    let mut max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if let Some(sinks) = spec.attn_sinks {
                        max_s = max_s.max(sinks[hd]);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let mut sum_e: f32 = exps.iter().sum();
                    if let Some(sinks) = spec.attn_sinks {
                        sum_e += (sinks[hd] - max_s).exp();
                    }
                    for t in 0..=pos {
                        let p = exps[t] / sum_e;
                        let vv = &v_caches[li]
                            [t * kv_dim + kv_h * cfg.head_dim..t * kv_dim + (kv_h + 1) * cfg.head_dim];
                        for d in 0..cfg.head_dim {
                            attn_out[hd * cfg.head_dim + d] += p * vv[d];
                        }
                    }
                }
                cpu_wht_inplace(adaptive_wht_blk(q_dim, cfg.wht_block_size), &mut attn_out);
                let o_out = a.o.cpu_gemv(&attn_out)?;
                for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
                    *xv += *ov;
                }

                let m_norm_raw = cpu_rmsnorm(&x, &a.post_attn_norm, cfg.rms_norm_eps);
                if let Some(router_w) = spec.moe_router_proj_w {
                    let mut r_logits = vec![0.0f32; ne];
                    for e in 0..ne {
                        let dot: f32 = (0..h)
                            .map(|j| f16_round_ref(router_w[e * h + j]) * m_norm_raw[j])
                            .sum();
                        let b = spec.moe_router_linear_bias.map_or(0.0, |rb| rb[e]);
                        r_logits[e] = dot + b;
                    }
                    let mx = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<f32> = r_logits.iter().map(|&v| (v - mx).exp()).collect();
                    let s_prob: f32 = probs.iter().sum();
                    for p in &mut probs {
                        *p /= s_prob;
                    }
                    let mut order: Vec<usize> = (0..ne).collect();
                    order.sort_by(|&i, &j| probs[j].total_cmp(&probs[i]).then(i.cmp(&j)));
                    let sel = &order[..tk];
                    let top_sum: f32 = sel.iter().map(|&i| probs[i]).sum();
                    let mut moe_out = vec![0.0f32; h];
                    for &eid in sel {
                        let rw = probs[eid] / top_sum;
                        let (gw, gk, uw, uk, dw, dk) = &spec.moe_experts[eid];
                        let mut g_v = vec![0.0f32; mi];
                        let mut u_v = vec![0.0f32; mi];
                        crate::ggml_quant::gemv_ggml_raw(*gk, mi, h, gw, &m_norm_raw, &mut g_v)?;
                        crate::ggml_quant::gemv_ggml_raw(*uk, mi, h, uw, &m_norm_raw, &mut u_v)?;
                        let mut act = vec![0.0f32; mi];
                        for r in 0..mi {
                            let gv = g_v[r] + spec.moe_gate_bias.map_or(0.0, |b| b[eid * mi + r]);
                            let uv = u_v[r] + spec.moe_up_bias.map_or(0.0, |b| b[eid * mi + r]);
                            let (gc, uc) = if cfg.swiglu_limit > 0.0 {
                                (gv.min(cfg.swiglu_limit), uv.clamp(-cfg.swiglu_limit, cfg.swiglu_limit))
                            } else {
                                (gv, uv)
                            };
                            act[r] = if (cfg.attn_flags & METAL_ATTN_FLAG_GPT_OSS_SWIGLU) != 0 {
                                (gc / (1.0 + (-1.702_f32 * gc).exp())) * (uc + 1.0)
                            } else {
                                (gc / (1.0 + (-gc).exp())) * uc
                            };
                        }
                        let mut d_v = vec![0.0f32; h];
                        crate::ggml_quant::gemv_ggml_raw(*dk, h, mi, dw, &act, &mut d_v)?;
                        for r in 0..h {
                            let db = spec.moe_down_bias.map_or(0.0, |b| b[eid * h + r]);
                            moe_out[r] += rw * (d_v[r] + db);
                        }
                    }
                    for (xv, mv) in x.iter_mut().zip(moe_out.iter()) {
                        *xv += *mv;
                    }
                } else {
                    let mut m_norm = m_norm_raw;
                    cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut m_norm);
                    let g_out = a.gate.cpu_gemv(&m_norm)?;
                    let u_out = a.up.cpu_gemv(&m_norm)?;
                    let mut act: Vec<f32> = g_out
                        .iter()
                        .zip(u_out.iter())
                        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                        .collect();
                    cpu_wht_inplace(adaptive_wht_blk(cfg.intermediate_size, cfg.wht_block_size), &mut act);
                    let d_out = a.down.cpu_gemv(&act)?;
                    for (xv, dv) in x.iter_mut().zip(d_out.iter()) {
                        *xv += *dv;
                    }
                }
            }
            let mut fn_out = cpu_rmsnorm(&x, final_norm, cfg.rms_norm_eps);
            cpu_wht_inplace(adaptive_wht_blk(h, cfg.wht_block_size), &mut fn_out);
            last_logits = lm_head.cpu_gemv(&fn_out)?;
        }
        Ok(last_logits)
    }

    #[cfg(target_os = "macos")]
    type SyntheticExpertVec = Vec<SyntheticExpertTuple>;

    #[cfg(target_os = "macos")]
    struct SyntheticExtMoeProvider {
        experts: Arc<Vec<SyntheticExpertVec>>,
        fetch_calls: AtomicUsize,
        fetched_experts: AtomicUsize,
        fail_fetch: AtomicBool,
    }

    #[cfg(target_os = "macos")]
    struct SyntheticExtBatch {
        experts: Arc<Vec<SyntheticExpertVec>>,
        layer_idx: usize,
        expert_ids: Vec<u32>,
    }

    #[cfg(target_os = "macos")]
    impl ExternalExpertBatch for SyntheticExtBatch {
        fn len(&self) -> usize {
            self.expert_ids.len()
        }

        fn slice(&self, idx: usize) -> Option<ExternalExpertSlice<'_>> {
            let &eid = self.expert_ids.get(idx)?;
            let layer = self.experts.get(self.layer_idx)?;
            let (gw, gk, uw, uk, dw, dk) = layer.get(eid as usize)?;
            Some(ExternalExpertSlice {
                gate_bytes: gw,
                gate_kind: *gk,
                up: Some((uw, *uk)),
                down_bytes: dw,
                down_kind: *dk,
            })
        }
    }

    #[cfg(target_os = "macos")]
    impl ExternalMoeProvider for SyntheticExtMoeProvider {
        fn fetch_experts(
            &self,
            layer_idx: usize,
            expert_ids: &[u32],
        ) -> Result<Box<dyn ExternalExpertBatch>, HalError> {
            if self.fail_fetch.load(Ordering::SeqCst) {
                return Err(HalError::KernelFailed("injected fetch failure".to_owned()));
            }
            let layer = self
                .experts
                .get(layer_idx)
                .ok_or_else(|| HalError::InvalidArgument("bad layer_idx".to_owned()))?;
            for &eid in expert_ids {
                if layer.get(eid as usize).is_none() {
                    return Err(HalError::InvalidArgument("bad expert_id".to_owned()));
                }
            }
            self.fetch_calls.fetch_add(1, Ordering::SeqCst);
            self.fetched_experts.fetch_add(expert_ids.len(), Ordering::SeqCst);
            Ok(Box::new(SyntheticExtBatch {
                experts: Arc::clone(&self.experts),
                layer_idx,
                expert_ids: expert_ids.to_vec(),
            }))
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_full_vec_qk_norm_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let dev = crate::HalDevice::initialize(crate::AccelBackend::Metal, None)?;
        let cfg = MetalGraphConfig {
            vocab_size: 16,
            hidden_size: 128,
            intermediate_size: 128,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            ..Default::default()
        };
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 501, 0.35);
        let final_norm = make_f32_vec(cfg.hidden_size, 502, 0.25)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let lm_head = F32GgmlMat::new(cfg.vocab_size, cfg.hidden_size, 503, 0.12);
        let mut attn = F32AttnLayer::new(&cfg, 510, true);
        attn.q_norm = Some(
            (0..q_dim)
                .map(|i| 0.5 + ((i % 13) as f32) * 0.1)
                .collect(),
        );
        attn.k_norm = Some(
            (0..kv_dim)
                .map(|i| 1.4 - ((i % 11) as f32) * 0.08)
                .collect(),
        );
        let ext = MetalLayerPhase2cExt {
            q_norm_len: q_dim,
            k_norm_len: kv_dim,
            ..Default::default()
        };
        let graph = MetalCausalGraph::create_for_device_with_ext(
            &dev,
            cfg,
            &embed,
            &final_norm,
            Some(lm_head.as_ref()),
            &[attn.as_layer_ref(true)],
            &[ext],
        )?;
        let prefill_toks = [1u32, 5, 3, 9];
        let mut gpu_pf = vec![0.0f32; cfg.vocab_size];
        let _ = graph.prefill_tokens(&prefill_toks, 0, Some(&mut gpu_pf))?;
        let mut gpu_dec = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(7, prefill_toks.len(), Some(&mut gpu_dec))?;

        let cpu_spec = Phase2cLayerCpuSpec {
            attn: &attn,
            full_vec_qk_norm: true,
            attn_sinks: None,
            moe_router_proj_w: None,
            moe_router_linear_bias: None,
            moe_gate_bias: None,
            moe_up_bias: None,
            moe_down_bias: None,
            moe_experts: &[],
        };
        let cpu_pf = run_phase2c_cpu_ref(&cfg, &embed, &final_norm, &lm_head, &[cpu_spec], &prefill_toks)?;
        let cpu_spec2 = Phase2cLayerCpuSpec {
            attn: &attn,
            full_vec_qk_norm: true,
            attn_sinks: None,
            moe_router_proj_w: None,
            moe_router_linear_bias: None,
            moe_gate_bias: None,
            moe_up_bias: None,
            moe_down_bias: None,
            moe_experts: &[],
        };
        let all_toks = [1u32, 5, 3, 9, 7];
        let cpu_dec = run_phase2c_cpu_ref(&cfg, &embed, &final_norm, &lm_head, &[cpu_spec2], &all_toks)?;
        let pf_err = gpu_pf.iter().zip(&cpu_pf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dec_err = gpu_dec.iter().zip(&cpu_dec).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(pf_err < 1e-4, "full-vec QK-norm prefill max diff {pf_err}");
        assert!(dec_err < 1e-4, "full-vec QK-norm decode max diff {dec_err}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_attn_sinks_decode_and_prefill_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let dev = crate::HalDevice::initialize(crate::AccelBackend::Metal, None)?;
        let cfg = MetalGraphConfig {
            vocab_size: 16,
            hidden_size: 128,
            intermediate_size: 128,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 320,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * cfg.hidden_size, 601, 0.35);
        let final_norm = vec![1.0f32; cfg.hidden_size];
        let lm_head = F32GgmlMat::new(cfg.vocab_size, cfg.hidden_size, 602, 0.04);
        let attn = F32AttnLayer::new_with_scale(&cfg, 610, true, 0.05);
        let sinks = [3.0f32, -1.5, 5.5, 0.75];
        let ext = MetalLayerPhase2cExt {
            attn_sinks: Some(&sinks),
            ..Default::default()
        };
        let graph = MetalCausalGraph::create_for_device_with_ext(
            &dev,
            cfg,
            &embed,
            &final_norm,
            Some(lm_head.as_ref()),
            &[attn.as_layer_ref(true)],
            &[ext],
        )?;

        // 1. FlashAttention prefill (batch >= 16 -> g_flash_attn_prefill)
        let pf20: Vec<u32> = (0u32..20u32).map(|i| (i * 5 + 1) % 16).collect();
        let mut gpu_pf = vec![0.0f32; cfg.vocab_size];
        let _ = graph.prefill_tokens(&pf20, 0, Some(&mut gpu_pf))?;
        let cpu_pf = run_phase2c_cpu_ref(
            &cfg,
            &embed,
            &final_norm,
            &lm_head,
            &[Phase2cLayerCpuSpec {
                attn: &attn,
                full_vec_qk_norm: false,
                attn_sinks: Some(&sinks),
                moe_router_proj_w: None,
                moe_router_linear_bias: None,
                moe_gate_bias: None,
                moe_up_bias: None,
                moe_down_bias: None,
                moe_experts: &[],
            }],
            &pf20,
        )?;
        let pf_err = gpu_pf.iter().zip(&cpu_pf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(pf_err < 1e-4, "attn_sinks g_flash_attn_prefill max diff {pf_err}");

        // 2. g_gqa_attention decode (cur_seq = 21 <= 256): populate KV in batch-4 chunks (<8, pure F32 GEMM)
        // so decode attention parity is isolated from M4/SGMM FP16 prefill matmul rounding.
        graph.reset_kv(false);
        for chunk_idx in 0..5 {
            let st = chunk_idx * 4;
            let _ = graph.prefill_tokens(&pf20[st..st + 4], st, None)?;
        }
        let mut toks_21 = pf20.clone();
        toks_21.push(11);
        let mut gpu_gqa = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(11, 20, Some(&mut gpu_gqa))?;
        let cpu_gqa = run_phase2c_cpu_ref(
            &cfg,
            &embed,
            &final_norm,
            &lm_head,
            &[Phase2cLayerCpuSpec {
                attn: &attn,
                full_vec_qk_norm: false,
                attn_sinks: Some(&sinks),
                moe_router_proj_w: None,
                moe_router_linear_bias: None,
                moe_gate_bias: None,
                moe_up_bias: None,
                moe_down_bias: None,
                moe_experts: &[],
            }],
            &toks_21,
        )?;
        let gqa_err = gpu_gqa.iter().zip(&cpu_gqa).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gqa_err < 1e-4, "attn_sinks g_gqa_attention max diff {gqa_err}");

        // Verify sinks actually alter logits compared to no-sink reference
        let cpu_nosink = run_phase2c_cpu_ref(
            &cfg,
            &embed,
            &final_norm,
            &lm_head,
            &[Phase2cLayerCpuSpec {
                attn: &attn,
                full_vec_qk_norm: false,
                attn_sinks: None,
                moe_router_proj_w: None,
                moe_router_linear_bias: None,
                moe_gate_bias: None,
                moe_up_bias: None,
                moe_down_bias: None,
                moe_experts: &[],
            }],
            &toks_21,
        )?;
        let sink_delta = cpu_gqa.iter().zip(&cpu_nosink).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(sink_delta > 0.05, "sinks produced negligible delta {sink_delta}");

        // 3. g_flash_decode_reduce decode (cur_seq = 262 > 256)
        let extra_240: Vec<u32> = (0u32..240u32).map(|i| (i * 3 + 2) % 16).collect();
        for chunk_idx in 0..60 {
            let st = chunk_idx * 4;
            let _ = graph.prefill_tokens(&extra_240[st..st + 4], 21 + st, None)?;
        }
        let mut toks_262 = toks_21;
        toks_262.extend_from_slice(&extra_240);
        toks_262.push(4);
        let mut gpu_fd = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(4, 261, Some(&mut gpu_fd))?;
        let cpu_fd = run_phase2c_cpu_ref(
            &cfg,
            &embed,
            &final_norm,
            &lm_head,
            &[Phase2cLayerCpuSpec {
                attn: &attn,
                full_vec_qk_norm: false,
                attn_sinks: Some(&sinks),
                moe_router_proj_w: None,
                moe_router_linear_bias: None,
                moe_gate_bias: None,
                moe_up_bias: None,
                moe_down_bias: None,
                moe_experts: &[],
            }],
            &toks_262,
        )?;
        let fd_err = gpu_fd.iter().zip(&cpu_fd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(fd_err < 1e-4, "attn_sinks g_flash_decode_reduce max diff {fd_err}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_external_tiered_moe_split_biased_matches_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let dev = crate::HalDevice::initialize(crate::AccelBackend::Metal, None)?;
        let h = 256usize;
        let mi = 256usize;
        let ne = 6usize;
        let tk = 2usize;
        let cfg = MetalGraphConfig {
            vocab_size: 16,
            hidden_size: h,
            intermediate_size: mi,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            attn_flags: METAL_ATTN_FLAG_GPT_OSS_SWIGLU,
            moe_mode: METAL_MOE_SPARSE_SOFTMAX,
            swiglu_limit: 5.5,
            moe_num_experts: ne as u32,
            moe_top_k: tk as u32,
            moe_inter_dim: mi as u32,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * h, 701, 0.3);
        let final_norm = vec![1.0f32; h];
        let lm_head = F32GgmlMat::new(cfg.vocab_size, h, 702, 0.12);

        let attn0 = F32AttnLayer::new(&cfg, 710, false);
        let attn1 = F32AttnLayer::new(&cfg, 720, false);

        let r_proj0 = make_f32_vec(ne * h, 730, 0.25);
        let r_proj1 = make_f32_vec(ne * h, 731, 0.25);
        // Strong router linear bias spread ensures batch tokens route across all 6 experts cleanly.
        let r_lin_b0 = vec![0.35f32, -0.4, 0.15, -0.2, 0.45, -0.1];
        let r_lin_b1 = vec![-0.1f32, 0.3, -0.25, 0.4, -0.3, 0.25];
        let g_bias0 = make_f32_vec(ne * mi, 740, 0.2);
        let u_bias0 = make_f32_vec(ne * mi, 741, 0.2);
        let d_bias0 = make_f32_vec(ne * h, 742, 0.15);
        let g_bias1 = make_f32_vec(ne * mi, 743, 0.2);
        let u_bias1 = make_f32_vec(ne * mi, 744, 0.2);
        let d_bias1 = make_f32_vec(ne * h, 745, 0.15);

        let mut layer0_experts = Vec::with_capacity(ne);
        let mut layer1_experts = Vec::with_capacity(ne);
        for e in 0..ne {
            layer0_experts.push((
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Q4K, mi, h, 800 + e)?,
                GgmlQuantKind::Q4K,
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Q80, mi, h, 820 + e)?,
                GgmlQuantKind::Q80,
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Mxfp4, h, mi, 840 + e)?,
                GgmlQuantKind::Mxfp4,
            ));
            layer1_experts.push((
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Q80, mi, h, 900 + e)?,
                GgmlQuantKind::Q80,
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Mxfp4, mi, h, 920 + e)?,
                GgmlQuantKind::Mxfp4,
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Q4K, h, mi, 940 + e)?,
                GgmlQuantKind::Q4K,
            ));
        }

        let all_experts = Arc::new(vec![layer0_experts, layer1_experts]);

        let ext0 = MetalLayerPhase2cExt {
            moe_external_tiered: true,
            moe_split_gate_up: true,
            moe_ggml_type: Some(GgmlQuantKind::Q4K),
            moe_up_ggml_type: Some(GgmlQuantKind::Q80),
            moe_down_ggml_type: Some(GgmlQuantKind::Mxfp4),
            moe_router_proj_w: Some(&r_proj0),
            moe_router_linear_bias: Some(&r_lin_b0),
            moe_gate_bias: Some(&g_bias0),
            moe_up_bias: Some(&u_bias0),
            moe_down_bias: Some(&d_bias0),
            ..Default::default()
        };
        let ext1 = MetalLayerPhase2cExt {
            moe_external_tiered: true,
            moe_split_gate_up: true,
            moe_ggml_type: Some(GgmlQuantKind::Q80),
            moe_up_ggml_type: Some(GgmlQuantKind::Mxfp4),
            moe_down_ggml_type: Some(GgmlQuantKind::Q4K),
            moe_router_proj_w: Some(&r_proj1),
            moe_router_linear_bias: Some(&r_lin_b1),
            moe_gate_bias: Some(&g_bias1),
            moe_up_bias: Some(&u_bias1),
            moe_down_bias: Some(&d_bias1),
            ..Default::default()
        };
        let graph = MetalCausalGraph::create_for_device_with_ext(
            &dev,
            cfg,
            &embed,
            &final_norm,
            Some(lm_head.as_ref()),
            &[attn0.as_layer_ref(false), attn1.as_layer_ref(false)],
            &[ext0, ext1],
        )?;
        assert!(graph.supports_external_moe());

        // Fail-closed before provider is attached
        let mut dummy_logits = vec![0.0f32; cfg.vocab_size];
        assert!(
            graph.forward_token(0, 0, Some(&mut dummy_logits)).is_err(),
            "missing external MoE provider must fail closed"
        );
        graph.reset_kv(false);

        let provider = Arc::new(SyntheticExtMoeProvider {
            experts: Arc::clone(&all_experts),
            fetch_calls: AtomicUsize::new(0),
            fetched_experts: AtomicUsize::new(0),
            fail_fetch: AtomicBool::new(false),
        });
        graph.set_external_moe_provider(provider.clone())?;

        // Single-token decode
        let mut gpu_dec0 = vec![0.0f32; cfg.vocab_size];
        let gpu_arg0 = graph.forward_token(1, 0, Some(&mut gpu_dec0))?;
        let calls_after_first = provider.fetch_calls.load(Ordering::SeqCst);
        let fetched_after_first = provider.fetched_experts.load(Ordering::SeqCst);
        assert_eq!(calls_after_first, 2);
        assert_eq!(fetched_after_first, 4);

        let cpu_specs = [
            Phase2cLayerCpuSpec {
                attn: &attn0,
                full_vec_qk_norm: false,
                attn_sinks: None,
                moe_router_proj_w: Some(&r_proj0),
                moe_router_linear_bias: Some(&r_lin_b0),
                moe_gate_bias: Some(&g_bias0),
                moe_up_bias: Some(&u_bias0),
                moe_down_bias: Some(&d_bias0),
                moe_experts: &all_experts[0],
            },
            Phase2cLayerCpuSpec {
                attn: &attn1,
                full_vec_qk_norm: false,
                attn_sinks: None,
                moe_router_proj_w: Some(&r_proj1),
                moe_router_linear_bias: Some(&r_lin_b1),
                moe_gate_bias: Some(&g_bias1),
                moe_up_bias: Some(&u_bias1),
                moe_down_bias: Some(&d_bias1),
                moe_experts: &all_experts[1],
            },
        ];
        let cpu_dec0 = run_phase2c_cpu_ref(&cfg, &embed, &final_norm, &lm_head, &cpu_specs, &[1])?;
        let err_dec0 = gpu_dec0.iter().zip(&cpu_dec0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_dec0 < 1e-3, "ext MoE single-token decode max diff {err_dec0}");
        let cpu_arg0 = cpu_dec0
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .ok_or("empty logits")?;
        assert_eq!(gpu_arg0, cpu_arg0);

        // Repeat same token at pos=0 -> must hit LRU cache cleanly (0 extra fetches)
        graph.reset_kv(false);
        let mut gpu_hit = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(1, 0, Some(&mut gpu_hit))?;
        assert_eq!(
            provider.fetch_calls.load(Ordering::SeqCst),
            calls_after_first,
            "repeat token must hit Metal UMA LRU cache without host fetch"
        );
        let err_hit = gpu_hit.iter().zip(&cpu_dec0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_hit < 1e-3);

        // Shrink pool to 3 slots (< 2 * 6 experts) to verify real LRU eviction & multi-wave batch prefill
        let lim_rc = unsafe { prism_metal_graph_set_external_moe_pool_limit(graph.handle, 3) };
        assert_eq!(lim_rc, 0);
        graph.reset_kv(false);
        let pre_fetches = provider.fetched_experts.load(Ordering::SeqCst);
        let pf_toks = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let mut gpu_pf = vec![0.0f32; cfg.vocab_size];
        let _ = graph.prefill_tokens(&pf_toks, 0, Some(&mut gpu_pf))?;
        let post_fetches = provider.fetched_experts.load(Ordering::SeqCst);
        assert!(
            post_fetches > pre_fetches,
            "batch prefill after cache limit must fetch experts"
        );
        let cpu_pf = run_phase2c_cpu_ref(&cfg, &embed, &final_norm, &lm_head, &cpu_specs, &pf_toks)?;
        let err_pf = gpu_pf.iter().zip(&cpu_pf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_pf < 1e-3, "ext MoE batched prefill max diff {err_pf}");

        // Verify LRU eviction forced fresh re-fetch when re-decoding earlier token 1
        graph.reset_kv(false);
        let pre_evict_fetches = provider.fetched_experts.load(Ordering::SeqCst);
        let mut gpu_after_evict = vec![0.0f32; cfg.vocab_size];
        let _ = graph.forward_token(1, 0, Some(&mut gpu_after_evict))?;
        let post_evict_fetches = provider.fetched_experts.load(Ordering::SeqCst);
        assert!(
            post_evict_fetches > pre_evict_fetches,
            "re-decoding token 1 after pool=3 prefill eviction must trigger host re-fetch"
        );
        let err_after_evict = gpu_after_evict
            .iter()
            .zip(&cpu_dec0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_after_evict < 1e-3, "ext MoE post-eviction decode max diff {err_after_evict}");

        // Clear provider and verify fail-closed behavior again
        graph.clear_external_moe_provider()?;
        assert!(graph.forward_token(2, pf_toks.len(), Some(&mut dummy_logits)).is_err());
        Ok(())
    }

    #[test]
    fn qwen4_ple_quant_validation_rejects_unsupported_formats() {
        let w_u8 = [0u8; 64];
        let s_f32 = [1.0f32; 4];
        let w_i8 = [0i8; 64];
        assert_eq!(
            qwen4_ple_proj_is_w4(MetalWeightRef::W8(&w_i8, &s_f32), "key_proj").ok(),
            Some(0)
        );
        assert_eq!(
            qwen4_ple_proj_is_w4(MetalWeightRef::W4(&w_u8, &s_f32), "key_proj").ok(),
            Some(1)
        );
        for bad in [
            MetalWeightRef::Fp8 {
                weights: &w_u8,
                scales: &s_f32,
                ue8m0: false,
            },
            MetalWeightRef::Fp8 {
                weights: &w_u8,
                scales: &s_f32,
                ue8m0: true,
            },
            MetalWeightRef::Nvfp4 {
                weights: &w_u8,
                scales: &s_f32,
            },
            MetalWeightRef::Ggml {
                kind: GgmlQuantKind::Q4K,
                weights: &w_u8,
            },
        ] {
            assert!(
                matches!(
                    qwen4_ple_proj_is_w4(bad, "key_proj"),
                    Err(HalError::InvalidArgument(_))
                ),
                "unsupported Qwen4 PLE quant must be rejected"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qwen4_ple_multi_token_prefill_blocks_single_vec_broadcast_while_single_ok()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let hc = 2usize;
        let lr = 4usize;
        let ple_dim = 64usize;
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            qwen4_hc_count: hc as u32,
            qwen4_hc_lowrank: lr as u32,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 1,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * h, 141, 0.12);
        let final_norm = vec![1.0f32; h];
        let layer = pack_layer_with_mode(&cfg, 142, METAL_QUANT_W8, false, 0.25);
        let graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer.as_ref()])?;

        let hc_h = hc * h;
        let hc_norm = vec![1.0f32; hc_h];
        let hc_down = make_f32_vec(lr * hc_h, 143, 0.05);
        let hc_up = make_f32_vec(hc_h * lr, 144, 0.05);
        let hc_inj = make_f32_vec(hc * hc_h, 145, 0.05);
        let q4_layer = MetalQwen4LayerRef {
            attn_hc_norm: &hc_norm,
            attn_hc_down: &hc_down,
            attn_hc_up: &hc_up,
            attn_hc_inject: &hc_inj,
            mlp_hc_norm: &hc_norm,
            mlp_hc_down: &hc_down,
            mlp_hc_up: &hc_up,
            mlp_hc_inject: &hc_inj,
            shared_expert_gate: None,
        };
        let key_proj = pack_weight(hc_h, ple_dim, cfg.group_size, cfg.wht_block_size, 146, false);
        let val_proj = pack_weight(h, ple_dim, cfg.group_size, cfg.wht_block_size, 147, false);
        let norm_key = vec![1.0f32; hc_h];
        let norm_query = vec![1.0f32; hc_h];
        let norm_conv = vec![1.0f32; hc_h];
        let conv_w = make_f32_vec(hc_h * 2, 148, 0.2);
        let ple_ref = MetalQwen4PleRef {
            layer_idx: 0,
            embed_dim: ple_dim,
            conv_kernel: 2,
            conv_dilation: 1,
            key_proj: key_proj.as_ref(),
            value_proj: val_proj.as_ref(),
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv1d_weight: &conv_w,
        };
        graph.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], Some(ple_ref))?;

        let ple_vec = make_f32_vec(ple_dim, 149, 0.3);
        graph.set_qwen4_ple_layer_embed(0, &ple_vec)?;
        let mut batch_logits = vec![0.0f32; cfg.vocab_size];
        assert!(
            matches!(
                graph.prefill_tokens(&[1, 2], 0, Some(&mut batch_logits)),
                Err(HalError::KernelFailed(_))
            ),
            "Qwen4 PLE must reject multi-token prefill_tokens"
        );
        let mut hidden = vec![0.0f32; h];
        assert!(
            matches!(
                graph.prefill_last_hidden(&[1, 2], 0, &mut hidden),
                Err(HalError::KernelFailed(_))
            ),
            "Qwen4 PLE must reject multi-token prefill_last_hidden"
        );

        graph.reset_kv(false);
        graph.set_qwen4_ple_layer_embed(0, &ple_vec)?;
        let mut single_pf = vec![0.0f32; cfg.vocab_size];
        let arg_pf = graph.prefill_tokens(&[1], 0, Some(&mut single_pf))?;

        graph.reset_kv(false);
        graph.set_qwen4_ple_layer_embed(0, &ple_vec)?;
        let mut single_fw = vec![0.0f32; cfg.vocab_size];
        let arg_fw = graph.forward_token(1, 0, Some(&mut single_fw))?;
        assert_eq!(arg_pf, arg_fw);
        let diff = single_pf
            .iter()
            .zip(&single_fw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "single-token prefill vs forward_token drifted: {diff}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qwen4_single_token_external_tiered_moe_and_per_expert_scale_match_batch()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let dev = crate::HalDevice::initialize(crate::AccelBackend::Metal, None)?;
        let h = 256usize;
        let mi = 256usize;
        let ne = 4usize;
        let tk = 2usize;
        let hc = 2usize;
        let lr = 4usize;
        let cfg = MetalGraphConfig {
            vocab_size: 16,
            hidden_size: h,
            intermediate_size: mi,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            moe_mode: METAL_MOE_SPARSE_SOFTMAX,
            moe_num_experts: ne as u32,
            moe_top_k: tk as u32,
            moe_inter_dim: mi as u32,
            qwen4_hc_count: hc as u32,
            qwen4_hc_lowrank: lr as u32,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * h, 241, 0.25);
        let final_norm = vec![1.0f32; h];
        let lm_head = F32GgmlMat::new(cfg.vocab_size, h, 242, 0.12);
        let attn = F32AttnLayer::new(&cfg, 243, false);
        let r_proj = make_f32_vec(ne * h, 244, 0.25);
        let per_expert_scale = vec![0.4f32, 1.35, 2.25, 0.8];

        let mut layer0_experts = Vec::with_capacity(ne);
        for e in 0..ne {
            layer0_experts.push((
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Q4K, mi, h, 250 + e)?,
                GgmlQuantKind::Q4K,
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Q80, mi, h, 260 + e)?,
                GgmlQuantKind::Q80,
                make_scaled_ext_ggml_tensor(GgmlQuantKind::Mxfp4, h, mi, 270 + e)?,
                GgmlQuantKind::Mxfp4,
            ));
        }
        let all_experts = Arc::new(vec![layer0_experts]);
        let ext = MetalLayerPhase2cExt {
            moe_external_tiered: true,
            moe_split_gate_up: true,
            moe_ggml_type: Some(GgmlQuantKind::Q4K),
            moe_up_ggml_type: Some(GgmlQuantKind::Q80),
            moe_down_ggml_type: Some(GgmlQuantKind::Mxfp4),
            moe_router_proj_w: Some(&r_proj),
            moe_per_expert_scale: Some(&per_expert_scale),
            ..Default::default()
        };
        let graph = MetalCausalGraph::create_for_device_with_ext(
            &dev,
            cfg,
            &embed,
            &final_norm,
            Some(lm_head.as_ref()),
            &[attn.as_layer_ref(false)],
            &[ext],
        )?;
        let hc_h = hc * h;
        let hc_norm = vec![1.0f32; hc_h];
        let hc_down = make_f32_vec(lr * hc_h, 281, 0.04);
        let hc_up = make_f32_vec(hc_h * lr, 282, 0.04);
        let hc_inj = make_f32_vec(hc * hc_h, 283, 0.04);
        let sg_w = make_f32_vec(h, 284, 0.15);
        let q4_layer = MetalQwen4LayerRef {
            attn_hc_norm: &hc_norm,
            attn_hc_down: &hc_down,
            attn_hc_up: &hc_up,
            attn_hc_inject: &hc_inj,
            mlp_hc_norm: &hc_norm,
            mlp_hc_down: &hc_down,
            mlp_hc_up: &hc_up,
            mlp_hc_inject: &hc_inj,
            shared_expert_gate: Some(&sg_w),
        };
        graph.attach_qwen4(&hc_norm, &hc_down, &hc_up, &[q4_layer], None)?;

        let provider = Arc::new(SyntheticExtMoeProvider {
            experts: Arc::clone(&all_experts),
            fetch_calls: AtomicUsize::new(0),
            fetched_experts: AtomicUsize::new(0),
            fail_fetch: AtomicBool::new(false),
        });
        graph.set_external_moe_provider(provider)?;

        let toks = [1u32, 3, 5];
        let mut seq_logits = vec![0.0f32; cfg.vocab_size];
        for (p, &tok) in toks.iter().enumerate() {
            let is_last = p + 1 == toks.len();
            let _ = graph.forward_token(tok, p, is_last.then_some(seq_logits.as_mut_slice()))?;
        }
        graph.reset_kv(false);
        let mut batch_logits = vec![0.0f32; cfg.vocab_size];
        let batch_arg = graph.prefill_tokens(&toks, 0, Some(&mut batch_logits))?;
        let seq_arg = seq_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .ok_or("empty logits")?;
        assert_eq!(batch_arg, seq_arg);
        let diff = seq_logits
            .iter()
            .zip(&batch_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 5e-3,
            "Qwen4 single-token external tiered MoE + per_expert_scale drifted from batch: {diff}"
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qsa_swa_window_budget_matches_dense_swa_when_window_fits_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 128usize;
        let swa = 8usize;
        let cfg = MetalGraphConfig {
            vocab_size: 32,
            hidden_size: h,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            ..Default::default()
        };
        let embed = make_f32_vec(cfg.vocab_size * h, 341, 0.15);
        let final_norm = vec![1.0f32; h];
        let mut layer = pack_layer_with_mode(&cfg, 342, METAL_QUANT_W8, false, 0.25);
        if let OwnedLayer::Attn(ref mut a) = layer {
            a.sliding_window = swa as u32;
        }
        let dense_graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer.as_ref()])?;
        let qsa_graph = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer.as_ref()])?;

        let q_proj = pack_weight(2 * 16, h, cfg.group_size, cfg.wht_block_size, 343, false);
        let k_proj = pack_weight(16, h, cfg.group_size, cfg.wht_block_size, 344, false);
        let w_proj = pack_weight(2, h, cfg.group_size, cfg.wht_block_size, 345, false);
        let q_norm = vec![1.0f32; 16];
        let k_norm_w = vec![1.0f32; 16];
        qsa_graph.attach_qsa_layer(MetalQsaLayerRef {
            layer_idx: 0,
            hidden_size: h,
            n_heads: 2,
            kv_heads: 1,
            head_dim: 16,
            budget: swa,
            compress_ratio: 2,
            eps: cfg.rms_norm_eps,
            q_proj: q_proj.as_ref(),
            k_proj: k_proj.as_ref(),
            weights_proj: Some(w_proj.as_ref()),
            q_norm: Some(&q_norm),
            k_norm_weight: Some(&k_norm_w),
            k_norm_bias: None,
        })?;

        let toks: Vec<u32> = (0..18u32).map(|i| (i * 5 + 1) % 32).collect();
        let mut dense_logits = vec![0.0f32; cfg.vocab_size];
        let mut qsa_logits = vec![0.0f32; cfg.vocab_size];
        let dense_arg = dense_graph.prefill_tokens(&toks, 0, Some(&mut dense_logits))?;
        let qsa_arg = qsa_graph.prefill_tokens(&toks, 0, Some(&mut qsa_logits))?;
        assert_eq!(dense_arg, qsa_arg);
        let diff = dense_logits
            .iter()
            .zip(&qsa_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "QSA+SWA (budget == swa == 8, seq_len == 18) must match dense SWA without wasting budget: {diff}"
        );

        // Also test sparse path (budget=8 < swa=11, compress_ratio=2, seq_len=20 -> start_t=9 non-aligned block boundary).
        let mut layer_odd = pack_layer_with_mode(&cfg, 346, METAL_QUANT_W8, false, 0.25);
        if let OwnedLayer::Attn(ref mut a) = layer_odd {
            a.sliding_window = 11;
        }
        let qsa_odd = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer_odd.as_ref()])?;
        qsa_odd.attach_qsa_layer(MetalQsaLayerRef {
            layer_idx: 0,
            hidden_size: h,
            n_heads: 2,
            kv_heads: 1,
            head_dim: 16,
            budget: 8,
            compress_ratio: 2,
            eps: cfg.rms_norm_eps,
            q_proj: q_proj.as_ref(),
            k_proj: k_proj.as_ref(),
            weights_proj: Some(w_proj.as_ref()),
            q_norm: Some(&q_norm),
            k_norm_weight: Some(&k_norm_w),
            k_norm_bias: None,
        })?;
        let odd_toks: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % 32).collect();
        let mut seq_odd = vec![0.0f32; cfg.vocab_size];
        for (p, &tok) in odd_toks.iter().enumerate() {
            let is_last = p + 1 == odd_toks.len();
            let _ = qsa_odd.forward_token(tok, p, is_last.then_some(seq_odd.as_mut_slice()))?;
        }
        qsa_odd.reset_kv(false);
        let mut batch_odd = vec![0.0f32; cfg.vocab_size];
        let _ = qsa_odd.prefill_tokens(&odd_toks, 0, Some(&mut batch_odd))?;
        let odd_diff = seq_odd
            .iter()
            .zip(&batch_odd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            odd_diff < 5e-3,
            "QSA+SWA sparse odd-boundary (swa=11, budget=8) decode vs prefill drifted: {odd_diff}"
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    struct EnableM4RepackBm16Guard;

    #[cfg(target_os = "macos")]
    impl EnableM4RepackBm16Guard {
        fn set(enable: bool) -> Self {
            unsafe { prism_metal_test_set_enable_m4_repack_bm16(i32::from(enable)) };
            Self
        }
    }

    #[cfg(target_os = "macos")]
    impl Drop for EnableM4RepackBm16Guard {
        fn drop(&mut self) {
            unsafe { prism_metal_test_set_enable_m4_repack_bm16(0) };
        }
    }

    #[cfg(target_os = "macos")]
    fn make_unit_scale_ggml_tensor(
        kind: GgmlQuantKind,
        rows: usize,
        cols: usize,
        seed: usize,
    ) -> Result<Vec<u8>, HalError> {
        let mut raw = make_valid_ggml_tensor(kind, rows, cols, seed)?;
        let rb = kind.row_bytes(cols)?;
        let bb = kind.block_bytes();
        let nb = cols / kind.block_elems();
        // Realistic small FP16 block scales so multi-layer SwiGLU outputs stay O(1..10)
        // matching real LLM weight distributions.
        let small_f16 = [[0x00u8, 0x18u8], [0x00, 0x1C], [0x00, 0x98], [0x00, 0x14]];
        for row in 0..rows {
            for b in 0..nb {
                let blk = &mut raw[row * rb + b * bb..row * rb + (b + 1) * bb];
                let sc = small_f16[(row + b + seed) % small_f16.len()];
                match kind {
                    GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                        blk[0..2].copy_from_slice(&sc);
                        blk[2..4].copy_from_slice(&[0x00, 0x14]);
                    }
                    GgmlQuantKind::Q6K => blk[208..210].copy_from_slice(&sc),
                    GgmlQuantKind::Q80 | GgmlQuantKind::Q40 => blk[0..2].copy_from_slice(&sc),
                    _ => {}
                }
            }
        }
        Ok(raw)
    }

    #[cfg(target_os = "macos")]
    fn strict_max_abs_diff(a: &[f32], b: &[f32], label: &str) -> f32 {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut m = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert!(x.is_finite(), "{label}: non-finite lhs[{i}]={x}");
            assert!(y.is_finite(), "{label}: non-finite rhs[{i}]={y}");
            let d = (x - y).abs();
            if d > m {
                m = d;
            }
        }
        m
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn track2_repack_q6k_q4k_q80_m4_and_q5k_q40_fast_batch_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 256usize;
        let inter = 256usize;
        let vocab = 64usize;
        let q_dim = 256usize;
        let kv_dim = 128usize;

        // 1. Repacked vs non-repacked parity across Q6_K, Q4_K, Q8_0 for B=1, 4, 8, 16 (sgmm & m4_bm16), 32 (m4_bm32 & M3 fallback)
        for kind in [GgmlQuantKind::Q6K, GgmlQuantKind::Q4K, GgmlQuantKind::Q80] {
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: inter,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                max_seq_len: 128,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_GGML,
                act_kind: METAL_ACT_SWIGLU,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 1,
                embed_scale: 1.0,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 1401 + kind as usize, 0.08);
            let final_norm = vec![1.0f32; h];
            let norm = vec![1.0f32; h];
            let lm_w = make_unit_scale_ggml_tensor(kind, vocab, h, 1499)?;
            let make_l = |s: usize| -> Result<_, HalError> {
                Ok((
                    make_unit_scale_ggml_tensor(kind, q_dim, h, s + 1)?,
                    make_unit_scale_ggml_tensor(kind, kv_dim, h, s + 2)?,
                    make_unit_scale_ggml_tensor(kind, kv_dim, h, s + 3)?,
                    make_unit_scale_ggml_tensor(kind, h, q_dim, s + 4)?,
                    make_unit_scale_ggml_tensor(kind, inter, h, s + 5)?,
                    make_unit_scale_ggml_tensor(kind, inter, h, s + 6)?,
                    make_unit_scale_ggml_tensor(kind, h, inter, s + 7)?,
                ))
            };
            let w0 = make_l(1410)?;
            let w1 = make_l(1420)?;
            let refs = [&w0, &w1].map(|w| MetalGraphLayerRef {
                input_norm: &norm,
                kind: MetalLayerKindRef::FullAttention {
                    q: MetalWeightRef::Ggml { kind, weights: &w.0 },
                    q_b: None,
                    k: MetalWeightRef::Ggml { kind, weights: &w.1 },
                    k_b: None,
                    v: MetalWeightRef::Ggml { kind, weights: &w.2 },
                    v_b: None,
                    o: MetalWeightRef::Ggml { kind, weights: &w.3 },
                    o_b: None,
                    q_norm: None,
                    k_norm: None,
                    sliding_window: 0,
                    num_kv_heads: 0,
                    head_dim: 0,
                    partial_rotary_dim: None,
                    rope_theta: 0.0,
                },
                post_attn_norm: &norm,
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                inter_dim: 0,
                kv_source_layer: -1,
                moe_has_dense_mlp: true,
                gate: Some(MetalWeightRef::Ggml { kind, weights: &w.4 }),
                up: Some(MetalWeightRef::Ggml { kind, weights: &w.5 }),
                down: Some(MetalWeightRef::Ggml { kind, weights: &w.6 }),
                gemma4_moe: None,
                gemma4_ple: None,
            });
            let lm_ref = Some(MetalWeightRef::Ggml { kind, weights: &lm_w });
            let g_off = MetalCausalGraph::create(cfg, &embed, &final_norm, lm_ref, &refs)?;
            let st_off = g_off.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
                paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
                paged_kv_num_blocks: 16,
                repack_vram_budget_ratio: 0.5,
                ..Default::default()
            })?;
            assert!(!st_off.weight_repack_active);

            let g_on = MetalCausalGraph::create(cfg, &embed, &final_norm, lm_ref, &refs)?;
            let st_on = g_on.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
                paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
                paged_kv_num_blocks: 16,
                repack_vram_budget_ratio: 0.5,
                ..Default::default()
            })?;
            assert!(st_on.weight_repack_active, "{kind:?} repack must activate");
            assert_eq!(st_on.repacked_layer_count, 2, "{kind:?} both layers must repack");

            // B=1 (GEMV)
            let mut l_off1 = vec![0.0f32; vocab];
            let mut l_on1 = vec![0.0f32; vocab];
            let t_off1 = g_off.forward_token(5, 0, Some(&mut l_off1))?;
            let t_on1 = g_on.forward_token(5, 0, Some(&mut l_on1))?;
            let d1 = strict_max_abs_diff(&l_on1, &l_off1, &format!("{kind:?} B=1"));
            assert!(d1 < 5e-3, "{kind:?} B=1 repack diff={d1}");
            assert_eq!(t_on1, t_off1, "{kind:?} B=1 argmax mismatch");

            // B=4 (zero-spill batch), B=8 (sgmm_bm8), B=16 (sgmm_bm16 & m4_bm16), B=32 (sgmm_bm16 2D / Q4K m4_bm32), B=40 (m4_bm32 for all & M3 fallback)
            for batch_n in [4usize, 8, 16, 32, 40] {
                g_off.reset_kv(false);
                g_on.reset_kv(false);
                let blks: Vec<u32> = (1u32..9u32).collect();
                let toks: Vec<u32> = (0..batch_n).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
                let pos: Vec<u32> = (0..batch_n as u32).collect();
                let mut mask = vec![false; batch_n];
                mask[batch_n - 1] = true;
                let seqs = [VarlenSeqDesc {
                    seq_id: 0,
                    token_offset: 0,
                    token_count: batch_n as u32,
                    start_pos: 0,
                    block_table_offset: 0,
                    num_blocks: blks.len() as u32,
                }];
                let input = VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blks,
                    token_ids: &toks,
                    positions: &pos,
                    output_mask: &mask,
                    ple_tok_batch: None,
                    sample_params: None,
                };
                let mut l_ref = vec![0.0f32; vocab];
                let mut t_ref = [0u32; 1];
                g_off.forward_varlen_batch(&input, Some(&mut l_ref), &mut t_ref)?;

                let mut l_rep = vec![0.0f32; vocab];
                let mut t_rep = [0u32; 1];
                g_on.forward_varlen_batch(&input, Some(&mut l_rep), &mut t_rep)?;
                let diff = strict_max_abs_diff(&l_rep, &l_ref, &format!("{kind:?} B={batch_n}"));
                assert!(diff < 1e-2, "{kind:?} B={batch_n} repack diff={diff}");
                assert_eq!(t_rep, t_ref, "{kind:?} B={batch_n} argmax mismatch");

                if batch_n == 16 {
                    // Explicitly exercise BOTH m4_bm16=1 and sgmm_bm16=0
                    let _g_m4_16 = EnableM4RepackBm16Guard::set(true);
                    g_on.reset_kv(false);
                    let mut l_m4_16 = vec![0.0f32; vocab];
                    let mut t_m4_16 = [0u32; 1];
                    g_on.forward_varlen_batch(&input, Some(&mut l_m4_16), &mut t_m4_16)?;
                    let diff_m4_16 =
                        strict_max_abs_diff(&l_m4_16, &l_ref, &format!("{kind:?} B=16 m4_bm16"));
                    assert!(diff_m4_16 < 1e-2, "{kind:?} B=16 m4_bm16 diff={diff_m4_16}");
                    assert_eq!(t_m4_16, t_ref, "{kind:?} B=16 m4_bm16 argmax mismatch");
                }
                if batch_n == 32 {
                    // Explicitly verify Metal 3 sgmm_bm16 2D-grid fallback for B=32
                    let _m3 = DisableM4Guard::enter();
                    g_on.reset_kv(false);
                    let mut l_m3_32 = vec![0.0f32; vocab];
                    let mut t_m3_32 = [0u32; 1];
                    g_on.forward_varlen_batch(&input, Some(&mut l_m3_32), &mut t_m3_32)?;
                    let diff_m3_32 = strict_max_abs_diff(
                        &l_m3_32,
                        &l_ref,
                        &format!("{kind:?} B=32 M3 sgmm fallback"),
                    );
                    assert!(diff_m3_32 < 1e-2, "{kind:?} B=32 M3 sgmm fallback diff={diff_m3_32}");
                    assert_eq!(t_m3_32, t_ref, "{kind:?} B=32 M3 sgmm fallback argmax mismatch");
                }
            }
        }

        // 2. Q5_K and Q4_0 fast small-batch (B=2..4) parity vs sequential B=1 reference
        for kind in [GgmlQuantKind::Q5K, GgmlQuantKind::Q40] {
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: inter,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                max_seq_len: 32,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_GGML,
                act_kind: METAL_ACT_SWIGLU,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 4,
                embed_scale: 1.0,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 1501 + kind as usize, 0.08);
            let final_norm = vec![1.0f32; h];
            let norm = vec![1.0f32; h];
            let lm_w = make_unit_scale_ggml_tensor(kind, vocab, h, 1599)?;
            let w0 = (
                make_unit_scale_ggml_tensor(kind, q_dim, h, 1511)?,
                make_unit_scale_ggml_tensor(kind, kv_dim, h, 1512)?,
                make_unit_scale_ggml_tensor(kind, kv_dim, h, 1513)?,
                make_unit_scale_ggml_tensor(kind, h, q_dim, 1514)?,
                make_unit_scale_ggml_tensor(kind, inter, h, 1515)?,
                make_unit_scale_ggml_tensor(kind, inter, h, 1516)?,
                make_unit_scale_ggml_tensor(kind, h, inter, 1517)?,
            );
            let lref = MetalGraphLayerRef {
                input_norm: &norm,
                kind: MetalLayerKindRef::FullAttention {
                    q: MetalWeightRef::Ggml { kind, weights: &w0.0 },
                    q_b: None,
                    k: MetalWeightRef::Ggml { kind, weights: &w0.1 },
                    k_b: None,
                    v: MetalWeightRef::Ggml { kind, weights: &w0.2 },
                    v_b: None,
                    o: MetalWeightRef::Ggml { kind, weights: &w0.3 },
                    o_b: None,
                    q_norm: None,
                    k_norm: None,
                    sliding_window: 0,
                    num_kv_heads: 0,
                    head_dim: 0,
                    partial_rotary_dim: None,
                    rope_theta: 0.0,
                },
                post_attn_norm: &norm,
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                inter_dim: 0,
                kv_source_layer: -1,
                moe_has_dense_mlp: true,
                gate: Some(MetalWeightRef::Ggml { kind, weights: &w0.4 }),
                up: Some(MetalWeightRef::Ggml { kind, weights: &w0.5 }),
                down: Some(MetalWeightRef::Ggml { kind, weights: &w0.6 }),
                gemma4_moe: None,
                gemma4_ple: None,
            };
            let g_seq = MetalCausalGraph::create(
                cfg,
                &embed,
                &final_norm,
                Some(MetalWeightRef::Ggml { kind, weights: &lm_w }),
                &[lref],
            )?;
            let g_bat = MetalCausalGraph::create(
                cfg,
                &embed,
                &final_norm,
                Some(MetalWeightRef::Ggml { kind, weights: &lm_w }),
                &[lref],
            )?;
            let toks = [3u32, 11, 27, 45];
            for b in [2usize, 3, 4] {
                g_seq.reset_kv(false);
                g_bat.reset_kv(false);
                let mut ref_logits = vec![0.0f32; b * vocab];
                let mut ref_toks = vec![0u32; b];
                for s in 0..b {
                    g_seq.select_kv_slot(s as u32)?;
                    ref_toks[s] = g_seq.forward_token(
                        toks[s],
                        0,
                        Some(&mut ref_logits[s * vocab..(s + 1) * vocab]),
                    )?;
                }
                let slots: Vec<u32> = (0..b as u32).collect();
                let pos = vec![0u32; b];
                let mut bat_logits = vec![0.0f32; b * vocab];
                let mut bat_toks = vec![0u32; b];
                g_bat.forward_batch_tokens(
                    &BatchDecodeInput {
                        token_ids: &toks[..b],
                        positions: &pos,
                        kv_slots: &slots,
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    Some(&mut bat_logits),
                    &mut bat_toks,
                )?;
                let diff = bat_logits
                    .iter()
                    .zip(&ref_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff < 5e-3, "{kind:?} fast batch B={b} diff={diff}");
                assert_eq!(bat_toks, ref_toks, "{kind:?} fast batch B={b} argmax mismatch");
            }
        }

        // 3. Repack budget skip-not-abort: oversized layer 0 MLP must NOT block layer 1 repack
        {
            let big_inter = 8192usize;
            let small_inter = 256usize;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: big_inter,
                num_layers: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                max_seq_len: 32,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_GGML,
                act_kind: METAL_ACT_SWIGLU,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 1,
                embed_scale: 1.0,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 1601, 0.08);
            let final_norm = vec![1.0f32; h];
            let norm = vec![1.0f32; h];
            let kind = GgmlQuantKind::Q6K;
            let w0 = (
                make_valid_ggml_tensor(kind, q_dim, h, 1611)?,
                make_valid_ggml_tensor(kind, kv_dim, h, 1612)?,
                make_valid_ggml_tensor(kind, kv_dim, h, 1613)?,
                make_valid_ggml_tensor(kind, h, q_dim, 1614)?,
                make_valid_ggml_tensor(kind, big_inter, h, 1615)?,
                make_valid_ggml_tensor(kind, big_inter, h, 1616)?,
                make_valid_ggml_tensor(kind, h, big_inter, 1617)?,
            );
            let w1 = (
                make_valid_ggml_tensor(kind, q_dim, h, 1621)?,
                make_valid_ggml_tensor(kind, kv_dim, h, 1622)?,
                make_valid_ggml_tensor(kind, kv_dim, h, 1623)?,
                make_valid_ggml_tensor(kind, h, q_dim, 1624)?,
                make_valid_ggml_tensor(kind, small_inter, h, 1625)?,
                make_valid_ggml_tensor(kind, small_inter, h, 1626)?,
                make_valid_ggml_tensor(kind, h, small_inter, 1627)?,
            );
            let refs = [
                MetalGraphLayerRef {
                    input_norm: &norm,
                    kind: MetalLayerKindRef::FullAttention {
                        q: MetalWeightRef::Ggml { kind, weights: &w0.0 },
                        q_b: None,
                        k: MetalWeightRef::Ggml { kind, weights: &w0.1 },
                        k_b: None,
                        v: MetalWeightRef::Ggml { kind, weights: &w0.2 },
                        v_b: None,
                        o: MetalWeightRef::Ggml { kind, weights: &w0.3 },
                        o_b: None,
                        q_norm: None,
                        k_norm: None,
                        sliding_window: 0,
                        num_kv_heads: 0,
                        head_dim: 0,
                        partial_rotary_dim: None,
                        rope_theta: 0.0,
                    },
                    post_attn_norm: &norm,
                    attn_post_norm: None,
                    mlp_post_norm: None,
                    layer_scalar: 1.0,
                    inter_dim: big_inter as u32,
                    kv_source_layer: -1,
                    moe_has_dense_mlp: true,
                    gate: Some(MetalWeightRef::Ggml { kind, weights: &w0.4 }),
                    up: Some(MetalWeightRef::Ggml { kind, weights: &w0.5 }),
                    down: Some(MetalWeightRef::Ggml { kind, weights: &w0.6 }),
                    gemma4_moe: None,
                    gemma4_ple: None,
                },
                MetalGraphLayerRef {
                    input_norm: &norm,
                    kind: MetalLayerKindRef::FullAttention {
                        q: MetalWeightRef::Ggml { kind, weights: &w1.0 },
                        q_b: None,
                        k: MetalWeightRef::Ggml { kind, weights: &w1.1 },
                        k_b: None,
                        v: MetalWeightRef::Ggml { kind, weights: &w1.2 },
                        v_b: None,
                        o: MetalWeightRef::Ggml { kind, weights: &w1.3 },
                        o_b: None,
                        q_norm: None,
                        k_norm: None,
                        sliding_window: 0,
                        num_kv_heads: 0,
                        head_dim: 0,
                        partial_rotary_dim: None,
                        rope_theta: 0.0,
                    },
                    post_attn_norm: &norm,
                    attn_post_norm: None,
                    mlp_post_norm: None,
                    layer_scalar: 1.0,
                    inter_dim: small_inter as u32,
                    kv_source_layer: -1,
                    moe_has_dense_mlp: true,
                    gate: Some(MetalWeightRef::Ggml { kind, weights: &w1.4 }),
                    up: Some(MetalWeightRef::Ggml { kind, weights: &w1.5 }),
                    down: Some(MetalWeightRef::Ggml { kind, weights: &w1.6 }),
                    gemma4_moe: None,
                    gemma4_ple: None,
                },
            ];
            let g_tight = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            // Tiny ratio (~1-2 MiB on 32-64 GiB UMA): layer 0 gateUpW (~3.5 MiB) exceeds budget and is skipped,
            // while layer 0 attn + layer 1 attn/MLP still repack!
            let st_tight = g_tight.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
                repack_vram_budget_ratio: 4e-5,
                ..Default::default()
            })?;
            assert!(st_tight.weight_repack_active);
            assert_eq!(
                st_tight.repacked_layer_count, 2,
                "oversized tensor in layer 0 must be skipped without blocking layer 1 repack"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn track2_paged_varlen_fa2_and_splitk_dual_mode_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let vocab = 48usize;

        // Mode A: Tiled FA2 Prefill (max_seq_toks >= 16) across hd=64/128, SWA, softcap, sinks, INT8/FP16/FP8
        for (head_dim, num_q, num_kv) in [(64usize, 4usize, 2usize), (128usize, 4usize, 2usize)] {
            for kv_dtype in [PRISM_KV_DTYPE_INT8, PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_FP8] {
                let h = 256usize;
                let inter = 256usize;
                let cfg = MetalGraphConfig {
                    vocab_size: vocab,
                    hidden_size: h,
                    intermediate_size: inter,
                    num_layers: 1,
                    num_q_heads: num_q,
                    num_kv_heads: num_kv,
                    head_dim,
                    max_seq_len: 128,
                    group_size: 64,
                    wht_block_size: 1,
                    rms_norm_eps: 1e-6,
                    rope_theta: 10_000.0,
                    quant_mode: METAL_QUANT_W8,
                    act_kind: METAL_ACT_SWIGLU,
                    attn_logit_softcap: 25.0,
                    embed_scale: 1.0,
                    kv_cache_dtype: kv_dtype,
                    kv_slot_count: 3,
                    ..Default::default()
                };
                let embed = make_f32_vec(vocab * h, 1701 + head_dim + kv_dtype as usize, 0.15);
                let final_norm = vec![1.0f32; h];
                let mut layer = pack_layer_with_mode(&cfg, 1710 + head_dim, METAL_QUANT_W8, false, 0.25);
                if let OwnedLayer::Attn(ref mut a) = layer {
                    a.sliding_window = 24;
                }
                let sinks = make_f32_vec(num_q, 1720, 0.8);
                let ext = MetalLayerPhase2cExt {
                    attn_sinks: Some(&sinks),
                    ..Default::default()
                };
                let g_ref = MetalCausalGraph::create_with_optional_ext(
                    cfg,
                    &embed,
                    &final_norm,
                    None,
                    &[layer.as_ref()],
                    Some(&[ext]),
                )?;
                let g_var = MetalCausalGraph::create_with_optional_ext(
                    cfg,
                    &embed,
                    &final_norm,
                    None,
                    &[layer.as_ref()],
                    Some(&[ext]),
                )?;
                assert!(g_var.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 32)?);

                let seq0: Vec<u32> = (0..36).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
                let seq1: Vec<u32> = (0..29).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
                let seq2: Vec<u32> = (0..16).map(|i| ((i * 11 + 2) % vocab) as u32).collect();

                let mut ref_logits = vec![vec![0.0f32; vocab]; 3];
                let mut ref_toks = [0u32; 3];
                for (si, seq) in [&seq0, &seq1, &seq2].iter().enumerate() {
                    g_ref.select_kv_slot(si as u32)?;
                    for (p, &t) in seq.iter().enumerate() {
                        let is_last = p + 1 == seq.len();
                        let out = g_ref.forward_token(
                            t,
                            p,
                            is_last.then_some(ref_logits[si].as_mut_slice()),
                        )?;
                        if is_last {
                            ref_toks[si] = out;
                        }
                    }
                }

                // Warmup seq1[0..10] and seq2[0..15], then ragged mixed batch:
                // seq0: len=36 (pos 0..35), seq1: len=19 (pos 10..28), seq2: len=1 (pos 15) -> hits FA2!
                let blk0 = [1u32, 2, 3];
                let blk1 = [4u32, 5];
                let blk2 = [6u32];
                {
                    let mut bt = Vec::new();
                    bt.extend_from_slice(&blk1);
                    bt.extend_from_slice(&blk2);
                    let mut tids = Vec::new();
                    tids.extend_from_slice(&seq1[..10]);
                    tids.extend_from_slice(&seq2[..15]);
                    let mut pos = Vec::new();
                    pos.extend(0u32..10u32);
                    pos.extend(0u32..15u32);
                    let mask = vec![false; tids.len()];
                    let seqs = [
                        VarlenSeqDesc {
                            seq_id: 1,
                            token_offset: 0,
                            token_count: 10,
                            start_pos: 0,
                            block_table_offset: 0,
                            num_blocks: blk1.len() as u32,
                        },
                        VarlenSeqDesc {
                            seq_id: 2,
                            token_offset: 10,
                            token_count: 15,
                            start_pos: 0,
                            block_table_offset: blk1.len() as u32,
                            num_blocks: blk2.len() as u32,
                        },
                    ];
                    let mut no_out: [u32; 0] = [];
                    g_var.forward_varlen_batch(
                        &VarlenBatchInput {
                            seqs: &seqs,
                            block_tables: &bt,
                            token_ids: &tids,
                            positions: &pos,
                            output_mask: &mask,
                            ple_tok_batch: None,
                            sample_params: None,
                        },
                        None,
                        &mut no_out,
                    )?;
                }
                let mut bt = Vec::new();
                let bt0 = bt.len() as u32;
                bt.extend_from_slice(&blk0);
                let bt1 = bt.len() as u32;
                bt.extend_from_slice(&blk1);
                let bt2 = bt.len() as u32;
                bt.extend_from_slice(&blk2);
                let mut tids = Vec::new();
                let mut pos = Vec::new();
                let mut mask = Vec::new();
                tids.extend_from_slice(&seq0);
                pos.extend(0u32..36u32);
                mask.extend(std::iter::repeat_n(false, 35));
                mask.push(true);
                let off1 = tids.len() as u32;
                tids.extend_from_slice(&seq1[10..]);
                pos.extend(10u32..29u32);
                mask.extend(std::iter::repeat_n(false, 18));
                mask.push(true);
                let off2 = tids.len() as u32;
                tids.push(seq2[15]);
                pos.push(15);
                mask.push(true);

                let seqs = [
                    VarlenSeqDesc {
                        seq_id: 0,
                        token_offset: 0,
                        token_count: 36,
                        start_pos: 0,
                        block_table_offset: bt0,
                        num_blocks: blk0.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 1,
                        token_offset: off1,
                        token_count: 19,
                        start_pos: 10,
                        block_table_offset: bt1,
                        num_blocks: blk1.len() as u32,
                    },
                    VarlenSeqDesc {
                        seq_id: 2,
                        token_offset: off2,
                        token_count: 1,
                        start_pos: 15,
                        block_table_offset: bt2,
                        num_blocks: blk2.len() as u32,
                    },
                ];
                let mut out_logits = vec![0.0f32; 3 * vocab];
                let mut out_toks = [0u32; 3];
                g_var.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &seqs,
                        block_tables: &bt,
                        token_ids: &tids,
                        positions: &pos,
                        output_mask: &mask,
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    Some(&mut out_logits),
                    &mut out_toks,
                )?;
                let tol = if kv_dtype == PRISM_KV_DTYPE_FP8 { 5e-2 } else { 2e-2 };
                for si in 0..3 {
                    let diff = strict_max_abs_diff(
                        &out_logits[si * vocab..(si + 1) * vocab],
                        &ref_logits[si],
                        &format!("Paged Varlen FA2 hd={head_dim} kv={kv_dtype} seq{si}"),
                    );
                    assert!(
                        diff < tol,
                        "Paged Varlen FA2 hd={head_dim} kv={kv_dtype} seq{si} diff={diff} >= {tol}"
                    );
                    assert_eq!(
                        out_toks[si], ref_toks[si],
                        "Paged Varlen FA2 hd={head_dim} kv={kv_dtype} seq{si} argmax mismatch"
                    );
                }
            }
        }

        // Mode B: Split-K Flash-Decode (max_seq_toks < 16 && max_kv_end >= 256 && q_heads*total_tokens <= 256)
        // Covers hd=64 (scalar loop), hd=128 (float4 loop), hd=256 (float4 2-elem loop) across INT8/FP16/FP8 with SWA+softcap+sinks
        for (head_dim, kv_dtype) in [
            (64usize, PRISM_KV_DTYPE_INT8),
            (128usize, PRISM_KV_DTYPE_FP16),
            (256usize, PRISM_KV_DTYPE_FP8),
        ] {
            let h = 256usize;
            let inter = 256usize;
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: inter,
                num_layers: 1,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim,
                max_seq_len: 384,
                group_size: 64,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_W8,
                act_kind: METAL_ACT_SWIGLU,
                attn_logit_softcap: 30.0,
                embed_scale: 1.0,
                kv_cache_dtype: kv_dtype,
                kv_slot_count: 2,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 1801 + head_dim, 0.12);
            let final_norm = vec![1.0f32; h];
            let mut layer = pack_layer_with_mode(&cfg, 1810 + head_dim, METAL_QUANT_W8, false, 0.2);
            if let OwnedLayer::Attn(ref mut a) = layer {
                a.sliding_window = 270;
            }
            let sinks = make_f32_vec(4, 1820, 0.6);
            let ext = MetalLayerPhase2cExt {
                attn_sinks: Some(&sinks),
                ..Default::default()
            };
            let g_ref = MetalCausalGraph::create_with_optional_ext(
                cfg,
                &embed,
                &final_norm,
                None,
                &[layer.as_ref()],
                Some(&[ext]),
            )?;
            let g_var = MetalCausalGraph::create_with_optional_ext(
                cfg,
                &embed,
                &final_norm,
                None,
                &[layer.as_ref()],
                Some(&[ext]),
            )?;
            assert!(g_var.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 48)?);

            let seq0: Vec<u32> = (0..281).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
            let seq1: Vec<u32> = (0..311).map(|i| ((i * 7 + 3) % vocab) as u32).collect();

            // Reference: prefill prefix + decode final token on each slot
            let mut ref_logits = [vec![0.0f32; vocab], vec![0.0f32; vocab]];
            let mut ref_toks = [0u32; 2];
            for (si, seq) in [&seq0, &seq1].iter().enumerate() {
                g_ref.select_kv_slot(si as u32)?;
                let _ = g_ref.prefill_tokens(&seq[..seq.len() - 1], 0, None)?;
                ref_toks[si] = g_ref.forward_token(
                    *seq.last().ok_or("empty")?,
                    seq.len() - 1,
                    Some(&mut ref_logits[si]),
                )?;
            }

            // Varlen prefix prefill for each slot separately (<= 512 tokens per varlen call)
            let blk0: Vec<u32> = (1u32..19u32).collect();
            let blk1: Vec<u32> = (19u32..39u32).collect();
            let mut bt = Vec::new();
            let bt0 = bt.len() as u32;
            bt.extend_from_slice(&blk0);
            let bt1 = bt.len() as u32;
            bt.extend_from_slice(&blk1);
            for (si, (seq_slice, bt_off, n_blks)) in [
                (&seq0[..280], bt0, blk0.len() as u32),
                (&seq1[..310], bt1, blk1.len() as u32),
            ]
            .into_iter()
            .enumerate()
            {
                let pos: Vec<u32> = (0u32..seq_slice.len() as u32).collect();
                let mask = vec![false; seq_slice.len()];
                let seqs = [VarlenSeqDesc {
                    seq_id: si as u32,
                    token_offset: 0,
                    token_count: seq_slice.len() as u32,
                    start_pos: 0,
                    block_table_offset: bt_off,
                    num_blocks: n_blks,
                }];
                let mut no_out: [u32; 0] = [];
                g_var.forward_varlen_batch(
                    &VarlenBatchInput {
                        seqs: &seqs,
                        block_tables: &bt,
                        token_ids: seq_slice,
                        positions: &pos,
                        output_mask: &mask,
                        ple_tok_batch: None,
                        sample_params: None,
                    },
                    None,
                    &mut no_out,
                )?;
            }
            // Pure decode step: total_tokens=2, max_seq_toks=1, max_kv_end=311 >= 256, q_heads*2=8 <= 256 -> Split-K!
            let dec_tids = [seq0[280], seq1[310]];
            let dec_pos = [280u32, 310u32];
            let dec_mask = [true, true];
            let dec_seqs = [
                VarlenSeqDesc {
                    seq_id: 0,
                    token_offset: 0,
                    token_count: 1,
                    start_pos: 280,
                    block_table_offset: bt0,
                    num_blocks: blk0.len() as u32,
                },
                VarlenSeqDesc {
                    seq_id: 1,
                    token_offset: 1,
                    token_count: 1,
                    start_pos: 310,
                    block_table_offset: bt1,
                    num_blocks: blk1.len() as u32,
                },
            ];
            let mut out_logits = vec![0.0f32; 2 * vocab];
            let mut out_toks = [0u32; 2];
            g_var.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &dec_seqs,
                    block_tables: &bt,
                    token_ids: &dec_tids,
                    positions: &dec_pos,
                    output_mask: &dec_mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                Some(&mut out_logits),
                &mut out_toks,
            )?;
            for si in 0..2 {
                let diff = out_logits[si * vocab..(si + 1) * vocab]
                    .iter()
                    .zip(&ref_logits[si])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-2,
                    "Paged Varlen Split-K hd={head_dim} kv={kv_dtype} seq{si} diff={diff}"
                );
                assert_eq!(
                    out_toks[si], ref_toks[si],
                    "Paged Varlen Split-K hd={head_dim} kv={kv_dtype} seq{si} argmax mismatch"
                );
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn track2_2d_batched_argmax_and_sampling_with_inline_softcap()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let vocab = 2048usize;
        let h = 128usize;
        let inter = 256usize;
        let c = 32usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: inter,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 16,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W8,
            act_kind: METAL_ACT_SWIGLU,
            final_logit_softcap: 20.0,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 16,
            ..Default::default()
        };
        let embed = make_f32_vec(vocab * h, 1901, 0.25);
        let final_norm = vec![1.0f32; h];
        let layer = pack_layer_with_mode(&cfg, 1911, METAL_QUANT_W8, false, 0.35);

        let g_ref = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer.as_ref()])?;
        let g_var = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer.as_ref()])?;
        assert!(g_var.enable_paged_kv(PRISM_KV_BLOCK_SIZE, (c + 2) as u32)?);

        let toks: Vec<u32> = (0..c).map(|i| ((i * 53 + 7) % vocab) as u32).collect();
        let pos = vec![0u32; c];
        let mask = vec![true; c];
        let blks: Vec<u32> = (1u32..=(c as u32)).collect();
        let seqs: Vec<VarlenSeqDesc> = (0..c as u32)
            .map(|i| VarlenSeqDesc {
                seq_id: i,
                token_offset: i,
                token_count: 1,
                start_pos: 0,
                block_table_offset: i,
                num_blocks: 1,
            })
            .collect();

        // 1. 2D Batched Argmax: inline softcap (out_logits=None) vs materialized softcap (out_logits=Some) vs fallback
        let mut mat_logits = vec![0.0f32; c * vocab];
        let mut arg_mat = vec![0u32; c];
        g_var.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs,
                block_tables: &blks,
                token_ids: &toks,
                positions: &pos,
                output_mask: &mask,
                ple_tok_batch: None,
                sample_params: None,
            },
            Some(&mut mat_logits),
            &mut arg_mat,
        )?;

        let mut arg_inline = vec![0u32; c];
        g_var.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs,
                block_tables: &blks,
                token_ids: &toks,
                positions: &pos,
                output_mask: &mask,
                ple_tok_batch: None,
                sample_params: None,
            },
            None,
            &mut arg_inline,
        )?;
        assert_eq!(
            arg_inline, arg_mat,
            "2D batched argmax inline softcap must match materialized softcap across c=32"
        );

        let mut arg_fallback = vec![0u32; c];
        {
            let _dis = Disable2StageArgmaxGuard::enter();
            g_var.forward_varlen_batch(
                &VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blks,
                    token_ids: &toks,
                    positions: &pos,
                    output_mask: &mask,
                    ple_tok_batch: None,
                    sample_params: None,
                },
                None,
                &mut arg_fallback,
            )?;
        }
        assert_eq!(arg_fallback, arg_mat, "2D batched argmax must match fallback path");

        // 2. 2D Batched Heterogeneous Sampling (c=32 varlen + c=16 batch_decode) with inline softcap
        let words = vocab.div_ceil(32);
        let histories: Vec<Vec<u32>> = (0..c)
            .map(|i| vec![((i * 19 + 3) % vocab) as u32, arg_mat[i]])
            .collect();
        let bitmasks: Vec<Vec<u32>> = (0..c)
            .map(|i| {
                let mut bm = vec![0u32; words];
                // Allow a distinct subset of 64 tokens per row
                for k in 0..64 {
                    let tid = (i * 41 + k * 7) % vocab;
                    bm[tid / 32] |= 1u32 << (tid % 32);
                }
                bm
            })
            .collect();
        let params: Vec<MetalSampleParams<'_>> = (0..c)
            .map(|i| MetalSampleParams {
                temperature: if i % 4 == 0 { 0.0 } else { 0.75 + 0.05 * ((i % 5) as f32) },
                top_p: if i % 3 == 0 { 0.9 } else { 1.0 },
                min_p: if i % 5 == 0 { 0.05 } else { 0.0 },
                top_k: if i % 2 == 0 { 16 } else { 0 },
                repetition_penalty: if i % 2 == 1 { 1.35 } else { 1.0 },
                frequency_penalty: if i % 3 == 1 { 0.2 } else { 0.0 },
                rng_seed: 0x1234_5678_9abc_def0u64.wrapping_add(i as u64 * 97),
                history_tokens: &histories[i],
                vocab_bitmask: (i % 4 == 2).then_some(bitmasks[i].as_slice()),
            })
            .collect();

        // Single-token sampled reference on g_ref (which computes exact same logits at pos=0)
        let mut ref_sampled = vec![0u32; c];
        for i in 0..c {
            g_ref.reset_kv(false);
            ref_sampled[i] = g_ref.forward_token_sampled(toks[i], 0, &params[i])?.token_id;
        }

        // 2a. Varlen 2D sampled with inline softcap (out_logits = None)
        let mut var_sampled_inline = vec![0u32; c];
        g_var.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs,
                block_tables: &blks,
                token_ids: &toks,
                positions: &pos,
                output_mask: &mask,
                ple_tok_batch: None,
                sample_params: Some(&params),
            },
            None,
            &mut var_sampled_inline,
        )?;
        // 2b. Varlen 2D sampled with materialized softcap (out_logits = Some)
        let mut var_sampled_mat = vec![0u32; c];
        let mut tmp_logits = vec![0.0f32; c * vocab];
        g_var.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs,
                block_tables: &blks,
                token_ids: &toks,
                positions: &pos,
                output_mask: &mask,
                ple_tok_batch: None,
                sample_params: Some(&params),
            },
            Some(&mut tmp_logits),
            &mut var_sampled_mat,
        )?;
        assert_eq!(
            var_sampled_inline, var_sampled_mat,
            "2D batched sampling inline softcap must match materialized softcap"
        );
        // Verify bitmask constraint honored for every masked row and exact match with single-token reference on greedy rows
        for i in 0..c {
            if let Some(bm) = params[i].vocab_bitmask {
                let tid = var_sampled_inline[i] as usize;
                assert_ne!(
                    (bm[tid / 32] >> (tid % 32)) & 1u32,
                    0,
                    "row {i} sampled disallowed token {tid}"
                );
            }
            if params[i].temperature == 0.0 {
                assert_eq!(
                    var_sampled_inline[i], ref_sampled[i],
                    "2D varlen greedy sampling row {i} must match single-token forward_token_sampled"
                );
            }
        }
        // Stochastic rows: verify bit-exact parity between 2D batch_decode (c=16) and 2D varlen (c=16)
        // AND verify at least 90% exact match vs single-token FP32 GEMV (minor CDF boundary flips come only from FP16 vs FP32 matmul ~1e-4)
        let exact_matches = var_sampled_inline
            .iter()
            .zip(&ref_sampled)
            .filter(|(a, b)| a == b)
            .count();
        assert!(
            exact_matches >= c - 3,
            "too many stochastic CDF boundary diffs vs single-token FP32 reference: {exact_matches}/{c}"
        );

        // 2c. Static batch_decode (c=16) 2D batched sampling with inline softcap vs varlen (c=16) bit-for-bit
        let g_bat = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &[layer.as_ref()])?;
        let slots16: Vec<u32> = (0..16u32).collect();
        let mut bat_sampled = vec![0u32; 16];
        g_bat.forward_batch_tokens(
            &BatchDecodeInput {
                token_ids: &toks[..16],
                positions: &pos[..16],
                kv_slots: &slots16,
                ple_tok_batch: None,
                sample_params: Some(&params[..16]),
            },
            None,
            &mut bat_sampled,
        )?;
        let mut var16_sampled = vec![0u32; 16];
        g_var.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs[..16],
                block_tables: &blks[..16],
                token_ids: &toks[..16],
                positions: &pos[..16],
                output_mask: &mask[..16],
                ple_tok_batch: None,
                sample_params: Some(&params[..16]),
            },
            None,
            &mut var16_sampled,
        )?;
        assert_eq!(
            bat_sampled, var16_sampled,
            "2D batch_decode sampling (c=16) must match 2D varlen sampling (c=16) bit-for-bit"
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn track2_small_op_fusions_dual_norm_wht128_gather_and_postnorm_chain()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let vocab = 64usize;
        let h = 256usize;
        let inter = 256usize;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: inter,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 32,
            group_size: 64,
            wht_block_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quant_mode: METAL_QUANT_W4_HADAMARD_128,
            act_kind: METAL_ACT_GEGLU,
            embed_scale: 1.0,
            kv_cache_dtype: PRISM_KV_DTYPE_FP16,
            kv_slot_count: 4,
            ..Default::default()
        };
        let embed = make_f32_vec(vocab * h, 2001, 0.15);
        let final_norm = make_f32_vec(h, 2002, 0.4).into_iter().map(|v| v.abs() + 0.5).collect::<Vec<_>>();
        let lm_w4 = pack_weight(vocab, h, cfg.group_size, 128, 2003, true);

        // Layer 0: mixed W4-Hadamard-128 + W8 (triggers single-pass prepare_norm_dual + wht128_simd)
        // Layer 1: pure W4-Hadamard-128
        // Both layers have attn_post_norm + mlp_post_norm + layer_scalar (triggers g_rmsnorm_add_and_next_norm_wht)
        let mut l0 = match pack_layer_with_mode(&cfg, 2010, METAL_QUANT_W4_HADAMARD_128, false, 0.25) {
            OwnedLayer::Attn(a) => a,
            OwnedLayer::Gdn(_) => return Err("unexpected gdn".into()),
        };
        l0.v = pack_weight(2 * 64, h, cfg.group_size, 1, 2015, false); // W8 mixed with W4 Q/K
        l0.up = pack_weight(inter, h, cfg.group_size, 1, 2016, false); // W8 mixed with W4 Gate
        let l1 = match pack_layer_with_mode(&cfg, 2020, METAL_QUANT_W4_HADAMARD_128, false, 0.25) {
            OwnedLayer::Attn(a) => a,
            OwnedLayer::Gdn(_) => return Err("unexpected gdn".into()),
        };
        let apn0: Vec<f32> = make_f32_vec(h, 2030, 0.3).into_iter().map(|v| v.abs() + 0.6).collect();
        let mpn0: Vec<f32> = make_f32_vec(h, 2031, 0.3).into_iter().map(|v| v.abs() + 0.6).collect();
        let apn1: Vec<f32> = make_f32_vec(h, 2032, 0.3).into_iter().map(|v| v.abs() + 0.6).collect();
        let mpn1: Vec<f32> = make_f32_vec(h, 2033, 0.3).into_iter().map(|v| v.abs() + 0.6).collect();

        fn make_ref<'a>(
            a: &'a OwnedAttnLayer,
            apn: &'a [f32],
            mpn: &'a [f32],
            inter: usize,
            sc: f32,
        ) -> MetalGraphLayerRef<'a> {
            MetalGraphLayerRef {
                input_norm: &a.input_norm,
                kind: MetalLayerKindRef::FullAttention {
                    q: a.q.as_ref(),
                    q_b: None,
                    k: a.k.as_ref(),
                    k_b: None,
                    v: a.v.as_ref(),
                    v_b: None,
                    o: a.o.as_ref(),
                    o_b: None,
                    q_norm: a.q_norm.as_deref(),
                    k_norm: a.k_norm.as_deref(),
                    sliding_window: 0,
                    num_kv_heads: 0,
                    head_dim: 0,
                    partial_rotary_dim: None,
                    rope_theta: 0.0,
                },
                post_attn_norm: &a.post_attn_norm,
                attn_post_norm: Some(apn),
                mlp_post_norm: Some(mpn),
                layer_scalar: sc,
                inter_dim: inter as u32,
                kv_source_layer: -1,
                moe_has_dense_mlp: true,
                gate: Some(a.gate.as_ref()),
                up: Some(a.up.as_ref()),
                down: Some(a.down.as_ref()),
                gemma4_moe: None,
                gemma4_ple: None,
            }
        }
        let refs = [
            make_ref(&l0, &apn0, &mpn0, inter, 0.8),
            make_ref(&l1, &apn1, &mpn1, inter, 0.75),
        ];

        let g_seq = MetalCausalGraph::create(cfg, &embed, &final_norm, Some(lm_w4.as_ref()), &refs)?;
        let g_var = MetalCausalGraph::create(cfg, &embed, &final_norm, Some(lm_w4.as_ref()), &refs)?;
        let g_bat = MetalCausalGraph::create(cfg, &embed, &final_norm, Some(lm_w4.as_ref()), &refs)?;
        assert!(g_var.enable_paged_kv(PRISM_KV_BLOCK_SIZE, 16)?);

        // Ragged 2-seq varlen batch: seq0 len=5 (only last token outputs -> exercises g_rmsnorm_gather + inline wht128),
        // seq1 len=3 (only last token outputs)
        let s0 = [2u32, 9, 17, 25, 41];
        let s1 = [5u32, 13, 33];
        let mut ref0 = vec![0.0f32; vocab];
        let mut ref1 = vec![0.0f32; vocab];
        let mut rtok0 = 0u32;
        let mut rtok1 = 0u32;
        g_seq.select_kv_slot(0)?;
        for (p, &t) in s0.iter().enumerate() {
            rtok0 = g_seq.forward_token(t, p, (p + 1 == s0.len()).then_some(ref0.as_mut_slice()))?;
        }
        g_seq.select_kv_slot(1)?;
        for (p, &t) in s1.iter().enumerate() {
            rtok1 = g_seq.forward_token(t, p, (p + 1 == s1.len()).then_some(ref1.as_mut_slice()))?;
        }

        let bt = [1u32, 2u32];
        let tids: Vec<u32> = s0.iter().chain(&s1).copied().collect();
        let pos: Vec<u32> = (0u32..5u32).chain(0u32..3u32).collect();
        let mask = [false, false, false, false, true, false, false, true];
        let seqs = [
            VarlenSeqDesc {
                seq_id: 0,
                token_offset: 0,
                token_count: 5,
                start_pos: 0,
                block_table_offset: 0,
                num_blocks: 1,
            },
            VarlenSeqDesc {
                seq_id: 1,
                token_offset: 5,
                token_count: 3,
                start_pos: 0,
                block_table_offset: 1,
                num_blocks: 1,
            },
        ];
        let mut var_logits = vec![0.0f32; 2 * vocab];
        let mut var_toks = [0u32; 2];
        g_var.forward_varlen_batch(
            &VarlenBatchInput {
                seqs: &seqs,
                block_tables: &bt,
                token_ids: &tids,
                positions: &pos,
                output_mask: &mask,
                ple_tok_batch: None,
                sample_params: None,
            },
            Some(&mut var_logits),
            &mut var_toks,
        )?;
        let d0 = strict_max_abs_diff(&var_logits[..vocab], &ref0, "fused varlen seq0");
        let d1 = strict_max_abs_diff(&var_logits[vocab..], &ref1, "fused varlen seq1");
        assert!(d0 < 1e-2, "fused varlen seq0 diff={d0}");
        assert!(d1 < 1e-2, "fused varlen seq1 diff={d1}");
        assert_eq!(var_toks, [rtok0, rtok1]);

        // Also test batch_decode (c=4) with the same fused post-norm + mixed W4/W8 graph
        let btoks = [4u32, 12, 28, 55];
        let mut seq_b = vec![0.0f32; 4 * vocab];
        let mut seq_btoks = [0u32; 4];
        g_seq.reset_kv(false);
        for s in 0..4 {
            g_seq.select_kv_slot(s as u32)?;
            seq_btoks[s] = g_seq.forward_token(
                btoks[s],
                0,
                Some(&mut seq_b[s * vocab..(s + 1) * vocab]),
            )?;
        }
        let mut bat_b = vec![0.0f32; 4 * vocab];
        let mut bat_btoks = [0u32; 4];
        g_bat.forward_batch_tokens(
            &BatchDecodeInput {
                token_ids: &btoks,
                positions: &[0, 0, 0, 0],
                kv_slots: &[0, 1, 2, 3],
                ple_tok_batch: None,
                sample_params: None,
            },
            Some(&mut bat_b),
            &mut bat_btoks,
        )?;
        let db = bat_b.iter().zip(&seq_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(db < 5e-3, "fused batch_decode diff={db}");
        assert_eq!(bat_btoks, seq_btoks);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "Empirical Apple M5 Pro microbenchmark: run explicitly with --ignored --nocapture"]
    fn track2_m5_repack_m4_bm16_vs_sgmm_bm16_benchmark()
    -> Result<(), Box<dyn std::error::Error>> {
        let _lock = lock_m5_gpu_test();
        let h = 2560usize;
        let inter = 10240usize;
        let vocab = 128usize;
        let num_layers = 4usize;
        let q_dim = 2048usize;
        let kv_dim = 512usize;
        let iters = 12usize;

        for kind in [GgmlQuantKind::Q4K, GgmlQuantKind::Q80, GgmlQuantKind::Q6K] {
            let cfg = MetalGraphConfig {
                vocab_size: vocab,
                hidden_size: h,
                intermediate_size: inter,
                num_layers,
                num_q_heads: 8,
                num_kv_heads: 2,
                head_dim: 256,
                max_seq_len: 128,
                group_size: 32,
                wht_block_size: 1,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                quant_mode: METAL_QUANT_GGML,
                act_kind: METAL_ACT_SWIGLU,
                kv_cache_dtype: PRISM_KV_DTYPE_FP16,
                kv_slot_count: 16,
                embed_scale: 1.0,
                ..Default::default()
            };
            let embed = make_f32_vec(vocab * h, 2101 + kind as usize, 0.05);
            let final_norm = vec![1.0f32; h];
            let norm = vec![1.0f32; h];
            let mut layer_weights = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let s = 2110 + l * 10;
                layer_weights.push((
                    make_valid_ggml_tensor(kind, q_dim, h, s + 1)?,
                    make_valid_ggml_tensor(kind, kv_dim, h, s + 2)?,
                    make_valid_ggml_tensor(kind, kv_dim, h, s + 3)?,
                    make_valid_ggml_tensor(kind, h, q_dim, s + 4)?,
                    make_valid_ggml_tensor(kind, inter, h, s + 5)?,
                    make_valid_ggml_tensor(kind, inter, h, s + 6)?,
                    make_valid_ggml_tensor(kind, h, inter, s + 7)?,
                ));
            }
            let refs: Vec<MetalGraphLayerRef<'_>> = layer_weights
                .iter()
                .map(|w| MetalGraphLayerRef {
                    input_norm: &norm,
                    kind: MetalLayerKindRef::FullAttention {
                        q: MetalWeightRef::Ggml { kind, weights: &w.0 },
                        q_b: None,
                        k: MetalWeightRef::Ggml { kind, weights: &w.1 },
                        k_b: None,
                        v: MetalWeightRef::Ggml { kind, weights: &w.2 },
                        v_b: None,
                        o: MetalWeightRef::Ggml { kind, weights: &w.3 },
                        o_b: None,
                        q_norm: None,
                        k_norm: None,
                        sliding_window: 0,
                        num_kv_heads: 0,
                        head_dim: 0,
                        partial_rotary_dim: None,
                        rope_theta: 0.0,
                    },
                    post_attn_norm: &norm,
                    attn_post_norm: None,
                    mlp_post_norm: None,
                    layer_scalar: 1.0,
                    inter_dim: 0,
                    kv_source_layer: -1,
                    moe_has_dense_mlp: true,
                    gate: Some(MetalWeightRef::Ggml { kind, weights: &w.4 }),
                    up: Some(MetalWeightRef::Ggml { kind, weights: &w.5 }),
                    down: Some(MetalWeightRef::Ggml { kind, weights: &w.6 }),
                    gemma4_moe: None,
                    gemma4_ple: None,
                })
                .collect();

            let g = MetalCausalGraph::create(cfg, &embed, &final_norm, None, &refs)?;
            let st = g.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
                paged_kv_block_size: PRISM_KV_BLOCK_SIZE,
                paged_kv_num_blocks: 64,
                repack_vram_budget_ratio: 0.5,
                ..Default::default()
            })?;
            assert!(st.weight_repack_active);

            let bench_b = |g: &MetalCausalGraph, b: usize| -> Result<f64, Box<dyn std::error::Error>> {
                let blks: Vec<u32> = (1u32..=(b as u32)).collect();
                let toks: Vec<u32> = (0..b).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
                let pos = vec![0u32; b];
                let mask = vec![true; b];
                let seqs: Vec<VarlenSeqDesc> = (0..b as u32)
                    .map(|i| VarlenSeqDesc {
                        seq_id: i,
                        token_offset: i,
                        token_count: 1,
                        start_pos: 0,
                        block_table_offset: i,
                        num_blocks: 1,
                    })
                    .collect();
                let input = VarlenBatchInput {
                    seqs: &seqs,
                    block_tables: &blks,
                    token_ids: &toks,
                    positions: &pos,
                    output_mask: &mask,
                    ple_tok_batch: None,
                    sample_params: None,
                };
                let mut out_toks = vec![0u32; b];
                // Warmup
                for _ in 0..3 {
                    g.forward_varlen_batch(&input, None, &mut out_toks)?;
                }
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    g.forward_varlen_batch(&input, None, &mut out_toks)?;
                }
                Ok(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64))
            };

            // B=12 and B=16: sgmm_bm16 vs m4_bm16
            for b in [12usize, 16usize] {
                let ms_sgmm = {
                    let _g0 = EnableM4RepackBm16Guard::set(false);
                    bench_b(&g, b)?
                };
                let ms_m4 = {
                    let _g1 = EnableM4RepackBm16Guard::set(true);
                    bench_b(&g, b)?
                };
                println!(
                    "[M5 BENCH] {kind:?} B={b:2}: sgmm_bm16={ms_sgmm:.3}ms vs m4_bm16={ms_m4:.3}ms (speedup={:.2}x)",
                    ms_sgmm / ms_m4
                );
            }
            // B=32: repacked m4_bm32 vs repacked M3 sgmm fallback vs non-repacked m4
            let ms_rep_m4_32 = bench_b(&g, 32)?;
            let ms_rep_m3_32 = {
                let _m3 = DisableM4Guard::enter();
                bench_b(&g, 32)?
            };
            let _ = g.configure_phase2(Phase2Config {
                flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
                ..Default::default()
            })?;
            let ms_raw_m4_32 = bench_b(&g, 32)?;
            println!(
                "[M5 BENCH] {kind:?} B=32: repacked_m4_bm32={ms_rep_m4_32:.3}ms vs repacked_m3_sgmm={ms_rep_m3_32:.3}ms vs raw_m4={ms_raw_m4_32:.3}ms (vs raw={:.2}x)",
                ms_raw_m4_32 / ms_rep_m4_32
            );
        }
        Ok(())
    }
}
