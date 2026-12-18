//! Full-GPU MetalCausalGraph bridge validation and construction.

mod kv_slot_budget;
mod moe_pack;

use std::sync::Arc;

use prism_hal::metal_graph::{
    ExternalExpertBatch, ExternalExpertSlice, ExternalMoeProvider, METAL_ACT_GEGLU,
    METAL_ACT_SWIGLU, METAL_ATTN_FLAG_GDN_TILED_KH, METAL_ATTN_FLAG_GPT_OSS_SWIGLU,
    METAL_ATTN_FLAG_INTERLEAVED_ROPE, METAL_ATTN_FLAG_MOE_NO_NORM_TOPK, METAL_MOE_GEMMA4_PARALLEL,
    METAL_MOE_NONE, METAL_MOE_SIGMOID_BIAS_NOAUX_TC, METAL_MOE_SPARSE_SOFTMAX,
    METAL_MOE_SQRTSOFTPLUS, METAL_PARTIAL_ROTARY_NOPE, METAL_QUANT_FP8_E4M3, METAL_QUANT_FP8_UE8M0,
    METAL_QUANT_GGML, METAL_QUANT_NVFP4_E2M1, METAL_QUANT_W4_HADAMARD_128, METAL_QUANT_W8,
    MetalCausalGraph, MetalGdnLayerRef, MetalGemma4MoeRef, MetalGemma4PleLayerRef,
    MetalGraphConfig, MetalGraphLayerRef, MetalLayerKindRef, MetalLayerPhase2cExt,
    MetalQsaLayerRef, MetalQwen4LayerRef, MetalQwen4PleRef, MetalWeightRef, PRISM_KV_DTYPE_FP8,
    PRISM_KV_DTYPE_FP16, PRISM_KV_DTYPE_INT8,
};
use prism_hal::{GgmlQuantKind, HalDevice, HalError};
use prism_protocol::{AccelBackend, KvCacheDtype, QuantizationMode};

use crate::placement::config::{ModelArchConfig, MoeRoutingKind};
use crate::loader::prism_pack::{
    QuantizedW4Matrix, QuantizedW8Matrix, adaptive_hadamard_block, quantize_matrix_w4_hadamard,
    quantize_matrix_w8_hadamard,
};
use crate::scheduler::expert_cache::tiered::CachedGgufExpert;
use crate::runtime::linear::{LinearLayer, LinearStorage};

use super::ops::is_geglu_act;
use super::qwen4::{Qwen4ModelState, Qwen4QsaIndexer};
use super::types::{
    CausalLayer, DenseMlp, GdnDims, Gemma4PleModel, LayerAttention, MlpBlock, NvmeExpertPager,
    NvmePagedMoeMeta,
};

use self::kv_slot_budget::resolve_metal_kv_slot_count;
use self::moe_pack::{build_rope_tables, pack_all_moe_layers};

pub(super) struct WeightMetaSummary {
    pub(super) group_size: Option<usize>,
    pub(super) wht_block_size: Option<usize>,
    pub(super) in_dim: usize,
    pub(super) is_w4: bool,
    pub(super) quant_mode: u32,
}

fn linear_weight_ref(
    layer: &LinearLayer,
    allow_bias: bool,
) -> Option<(MetalWeightRef<'_>, WeightMetaSummary)> {
    if !allow_bias && layer.bias.is_some() {
        return None;
    }
    match &layer.storage {
        LinearStorage::W8Hadamard { mat, .. } => Some((
            MetalWeightRef::W8(&mat.weights_q8, &mat.scales),
            WeightMetaSummary {
                group_size: Some(mat.group_size),
                wht_block_size: Some(mat.wht_block_size),
                in_dim: mat.in_dim,
                is_w4: false,
                quant_mode: METAL_QUANT_W8,
            },
        )),
        LinearStorage::W4Hadamard { mat, .. } => Some((
            MetalWeightRef::W4(&mat.weights_q4_packed, &mat.scales),
            WeightMetaSummary {
                group_size: Some(mat.group_size),
                wht_block_size: Some(mat.wht_block_size),
                in_dim: mat.in_dim,
                is_w4: true,
                quant_mode: METAL_QUANT_W4_HADAMARD_128,
            },
        )),
        LinearStorage::GgmlQuant { view, .. } => Some((
            MetalWeightRef::Ggml {
                kind: view.kind,
                weights: view.as_bytes(),
            },
            WeightMetaSummary {
                group_size: None,
                wht_block_size: None,
                in_dim: view.in_dim,
                is_w4: false,
                quant_mode: METAL_QUANT_GGML,
            },
        )),
        LinearStorage::Fp8 { mat, .. } => Some((
            MetalWeightRef::Fp8 {
                weights: &mat.weights,
                scales: &mat.scales,
                ue8m0: mat.ue8m0,
            },
            WeightMetaSummary {
                group_size: Some(mat.group_size),
                wht_block_size: None,
                in_dim: mat.in_dim,
                is_w4: false,
                quant_mode: if mat.ue8m0 {
                    METAL_QUANT_FP8_UE8M0
                } else {
                    METAL_QUANT_FP8_E4M3
                },
            },
        )),
        LinearStorage::Nvfp4 { mat, .. } => Some((
            MetalWeightRef::Nvfp4 {
                weights: &mat.weights,
                scales: &mat.scales,
            },
            WeightMetaSummary {
                group_size: Some(mat.group_size),
                wht_block_size: None,
                in_dim: mat.in_dim,
                is_w4: false,
                quant_mode: METAL_QUANT_NVFP4_E2M1,
            },
        )),
        LinearStorage::F32 { .. } => None,
    }
}

fn qwen4_ple_weight_ref(layer: &LinearLayer) -> Option<MetalWeightRef<'_>> {
    let (w_ref, meta) = linear_weight_ref(layer, false)?;
    if matches!(
        meta.quant_mode,
        METAL_QUANT_W4_HADAMARD_128 | METAL_QUANT_W8
    ) {
        Some(w_ref)
    } else {
        tracing::warn!(
            quant_mode = meta.quant_mode,
            "Qwen4 PLE GPU projection supports only W4Hadamard/W8Hadamard; falling back to CPU"
        );
        None
    }
}

enum QsaStagedWeight<'a> {
    Borrowed(MetalWeightRef<'a>),
    F32Bytes(Vec<u8>),
}

impl QsaStagedWeight<'_> {
    fn as_ref(&self) -> MetalWeightRef<'_> {
        match self {
            Self::Borrowed(w) => *w,
            Self::F32Bytes(b) => MetalWeightRef::Ggml { kind: GgmlQuantKind::F32, weights: b },
        }
    }
}

fn qsa_linear_f32(layer: &LinearLayer) -> Option<(usize, &[f32])> {
    match &layer.storage {
        LinearStorage::F32 { out_dim, in_dim, weights, .. }
            if *out_dim > 0 && *in_dim > 0 && weights.len() == out_dim.saturating_mul(*in_dim) =>
        {
            Some((*in_dim, weights.as_slice()))
        }
        _ => None,
    }
}

fn check_qsa_indexer_weights(
    qsa: &Qwen4QsaIndexer,
    hidden_size: usize,
    track_meta: &mut impl FnMut(WeightMetaSummary) -> Option<()>,
) -> Option<()> {
    if qsa.hidden_size() != hidden_size {
        return None;
    }
    for layer in [Some(qsa.q_proj()), Some(qsa.k_proj()), qsa.weights_proj()].into_iter().flatten() {
        if layer.bias.is_some() {
            return None;
        }
        let meta = if let Some((_, m)) = linear_weight_ref(layer, false) {
            m
        } else {
            let (in_dim, _) = qsa_linear_f32(layer)?;
            WeightMetaSummary {
                group_size: None, wht_block_size: None, in_dim, is_w4: false, quant_mode: METAL_QUANT_GGML,
            }
        };
        track_meta(meta)?;
    }
    Some(())
}

fn stage_qsa_weight(layer: &LinearLayer) -> Option<QsaStagedWeight<'_>> {
    if layer.bias.is_some() {
        return None;
    }
    if let Some((w_ref, _)) = linear_weight_ref(layer, false) {
        return Some(QsaStagedWeight::Borrowed(w_ref));
    }
    let (_, weights) = qsa_linear_f32(layer)?;
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(weights));
    weights.iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
    Some(QsaStagedWeight::F32Bytes(bytes))
}

#[derive(Debug, Clone, Copy)]
struct ExternalMoeLayerMeta {
    split_gate_up: bool,
    gate_kind: GgmlQuantKind,
    up_kind: Option<GgmlQuantKind>,
    down_kind: GgmlQuantKind,
}

struct ResolvedGgufExternalBatch {
    experts: Vec<CachedGgufExpert>,
    split_gate_up: bool,
    up_kind: Option<GgmlQuantKind>,
}

impl ExternalExpertBatch for ResolvedGgufExternalBatch {
    fn len(&self) -> usize {
        self.experts.len()
    }

    fn slice(&self, idx: usize) -> Option<ExternalExpertSlice<'_>> {
        let exp = self.experts.get(idx)?;
        let up = if self.split_gate_up {
            let up_kind = exp.up_kind.or(self.up_kind)?;
            let up_bytes = exp.up_slice();
            if up_bytes.is_empty() {
                return None;
            }
            Some((up_bytes, up_kind))
        } else {
            None
        };
        Some(ExternalExpertSlice {
            gate_bytes: exp.gate_slice(),
            gate_kind: exp.gate_kind,
            up,
            down_bytes: exp.down_slice(),
            down_kind: exp.down_kind,
        })
    }
}

struct NvmeTieredExternalMoeProvider {
    pager: Arc<NvmeExpertPager>,
    layers: Vec<Option<ExternalMoeLayerMeta>>,
}

impl ExternalMoeProvider for NvmeTieredExternalMoeProvider {
    fn fetch_experts(
        &self,
        layer_idx: usize,
        expert_ids: &[u32],
    ) -> Result<Box<dyn ExternalExpertBatch>, HalError> {
        let layer_meta = self
            .layers
            .get(layer_idx)
            .copied()
            .flatten()
            .ok_or_else(|| {
                HalError::InvalidArgument(format!(
                    "layer {layer_idx} is not registered as an external tiered MoE layer"
                ))
            })?;
        let layer_u16 = u16::try_from(layer_idx).map_err(|_| {
            HalError::InvalidArgument(format!("layer_idx {layer_idx} exceeds u16::MAX"))
        })?;
        let mut ids_u16 = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            let eid_u16 = u16::try_from(eid).map_err(|_| {
                HalError::InvalidArgument(format!("expert_id {eid} exceeds u16::MAX"))
            })?;
            ids_u16.push(eid_u16);
        }

        let experts = if self.pager.mmap_fallback.is_some() {
            self.pager
                .resolve_layer_experts(layer_u16, &ids_u16)
                .map_err(|e| HalError::KernelFailed(e.to_string()))?
        } else {
            let resolved = {
                let mut pool = self.pager.pool.lock().map_err(|_| {
                    HalError::KernelFailed("nvme expert pool lock poisoned".to_owned())
                })?;
                pool.resolve_gguf_experts_step(layer_u16, &ids_u16)
                    .map_err(|e| HalError::KernelFailed(e.to_string()))?
            };
            let out = resolved
                .into_iter()
                .zip(ids_u16.iter())
                .map(|(opt, &eid)| {
                    opt.ok_or_else(|| {
                        HalError::InvalidArgument(format!(
                            "missing Direct-IO GGUF expert ({layer_u16}, {eid})"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if !ids_u16.is_empty()
                && let Ok(mut pool) = self.pager.pool.try_lock()
                && let Some(next_layer) = pool.next_moe_layer_after(layer_idx)
            {
                let _ = pool.prefetch_gguf_layer_hot_experts(next_layer);
            }
            out
        };

        for (exp_idx, exp) in experts.iter().enumerate() {
            if exp.gate_kind != layer_meta.gate_kind || exp.down_kind != layer_meta.down_kind {
                tracing::debug!(
                    layer_idx,
                    exp_idx,
                    expected_gate = ?layer_meta.gate_kind,
                    actual_gate = ?exp.gate_kind,
                    "external MoE expert quant kind differs from layer metadata"
                );
            }
            if layer_meta.split_gate_up && exp.up_slice().is_empty() {
                return Err(HalError::InvalidArgument(format!(
                    "split GGUF expert ({layer_u16}, {}) missing up projection bytes",
                    ids_u16[exp_idx]
                )));
            }
        }

        Ok(Box::new(ResolvedGgufExternalBatch {
            experts,
            split_gate_up: layer_meta.split_gate_up,
            up_kind: layer_meta.up_kind,
        }))
    }
}

pub(super) struct MetalGraphBuildInputs<'a> {
    pub(super) device: &'a HalDevice,
    pub(super) arch: &'a ModelArchConfig,
    pub(super) embed_tokens: &'a [f32],
    pub(super) final_norm: &'a [f32],
    pub(super) lm_head: Option<&'a LinearLayer>,
    pub(super) gemma4_ple: Option<&'a Gemma4PleModel>,
    pub(super) qwen4: Option<&'a Qwen4ModelState>,
    pub(super) layers: &'a mut [CausalLayer],
    pub(super) nvme_pager: Option<&'a Arc<NvmeExpertPager>>,
    pub(super) quant: QuantizationMode,
    pub(super) kv_cache_dtype: KvCacheDtype,
    pub(super) max_seq_len: usize,
}

struct SparseMoePreflight<'a> {
    backend: AccelBackend,
    arch: &'a ModelArchConfig,
    routing_kind: MoeRoutingKind,
    router: &'a LinearLayer,
    e_score_correction_bias: Option<&'a [f32]>,
    shared_expert: Option<&'a DenseMlp>,
    shared_expert_gate: Option<&'a LinearLayer>,
    nvme_paged: Option<&'a NvmePagedMoeMeta>,
    top_k: usize,
}

fn validate_sparse_moe_preflight(args: SparseMoePreflight<'_>) -> Option<()> {
    let SparseMoePreflight {
        backend,
        arch,
        routing_kind,
        router,
        e_score_correction_bias,
        shared_expert,
        shared_expert_gate,
        nvme_paged,
        top_k,
    } = args;
    let valid_shared_gate = shared_expert_gate.is_none_or(|sg| {
        sg.bias.is_none()
            && matches!(
                &sg.storage,
                LinearStorage::F32 { weights, .. } if weights.len() == arch.hidden_size
            )
    });
    let router_bias_conflict = !matches!(backend, AccelBackend::Cuda | AccelBackend::Metal)
        && routing_kind != MoeRoutingKind::SoftmaxTopK
        && router.bias.is_some()
        && e_score_correction_bias.is_some();
    let LinearStorage::F32 {
        weights: router_w, ..
    } = &router.storage
    else {
        return None;
    };
    if !valid_shared_gate || router_bias_conflict {
        return None;
    }
    if let Some(paged) = nvme_paged {
        if !matches!(backend, AccelBackend::Cuda | AccelBackend::Metal)
            || paged.num_experts == 0
            || paged.inter_dim == 0
            || top_k == 0
            || top_k > paged.num_experts
            || router_w.len() < paged.num_experts.saturating_mul(arch.hidden_size)
        {
            return None;
        }
        paged.gate_kind.row_bytes(arch.hidden_size).ok()?;
        if paged.split_gate_up {
            paged
                .up_kind
                .unwrap_or(paged.gate_kind)
                .row_bytes(arch.hidden_size)
                .ok()?;
        }
        paged.down_kind.row_bytes(paged.inter_dim).ok()?;
    }
    if let Some(sh) = shared_expert {
        linear_weight_ref(&sh.gate_proj, false)?;
        linear_weight_ref(&sh.up_proj, false)?;
        linear_weight_ref(&sh.down_proj, false)?;
    }
    Some(())
}

struct SparseMoeLayerWiring<'a> {
    backend: AccelBackend,
    hidden_size: usize,
    router: &'a LinearLayer,
    e_score_correction_bias: Option<&'a [f32]>,
    shared_expert_gate: Option<&'a LinearLayer>,
    nvme_paged: Option<&'a NvmePagedMoeMeta>,
    packed_opt: &'a Option<self::moe_pack::PackedMoeLayer>,
    uniform_expert_scale: &'a [f32],
}

fn wire_sparse_moe_layer<'a>(
    args: SparseMoeLayerWiring<'a>,
    layer_ext: &mut MetalLayerPhase2cExt<'a>,
) -> Option<(Option<MetalGemma4MoeRef<'a>>, Option<ExternalMoeLayerMeta>)> {
    let SparseMoeLayerWiring {
        backend,
        hidden_size,
        router,
        e_score_correction_bias,
        shared_expert_gate,
        nvme_paged,
        packed_opt,
        uniform_expert_scale,
    } = args;
    let LinearStorage::F32 {
        weights: router_w, ..
    } = &router.storage
    else {
        return None;
    };
    let shared_gate_ref = shared_expert_gate.and_then(|sg| {
        if let LinearStorage::F32 { weights, .. } = &sg.storage
            && weights.len() == hidden_size
        {
            Some(weights.as_slice())
        } else {
            None
        }
    });
    if let Some(paged) = nvme_paged {
        layer_ext.moe_external_tiered = true;
        layer_ext.moe_split_gate_up = paged.split_gate_up;
        layer_ext.moe_ggml_type = Some(paged.gate_kind);
        layer_ext.moe_up_ggml_type = paged.up_kind;
        layer_ext.moe_down_ggml_type = Some(paged.down_kind);
        layer_ext.moe_interleaved_gate_up = paged.interleaved_gate_up;
        layer_ext.moe_router_proj_w = Some(router_w);
        layer_ext.moe_router_linear_bias = router.bias.as_deref();
        layer_ext.moe_e_score_correction_bias = e_score_correction_bias;
        layer_ext.moe_per_expert_scale =
            (!uniform_expert_scale.is_empty()).then_some(uniform_expert_scale);
        layer_ext.moe_shared_expert_gate = shared_gate_ref;
        layer_ext.moe_gate_bias = paged.gate_bias.as_deref();
        layer_ext.moe_up_bias = paged.up_bias.as_deref();
        layer_ext.moe_down_bias = paged.down_bias.as_deref();
        let meta = ExternalMoeLayerMeta {
            split_gate_up: paged.split_gate_up,
            gate_kind: paged.gate_kind,
            up_kind: paged.up_kind,
            down_kind: paged.down_kind,
        };
        return Some((None, Some(meta)));
    }
    let packed = packed_opt.as_ref()?;
    let (ggml_type, down_ggml_type) = packed.layout.ggml_types();
    let router_bias = if matches!(backend, AccelBackend::Cuda | AccelBackend::Metal) {
        layer_ext.moe_router_linear_bias = router.bias.as_deref();
        layer_ext.moe_e_score_correction_bias = e_score_correction_bias;
        None
    } else {
        e_score_correction_bias.or(router.bias.as_deref())
    };
    Some((
        Some(MetalGemma4MoeRef {
            router_proj_w: router_w,
            router_scale: &[],
            per_expert_scale: uniform_expert_scale,
            pre_norm_2: &[],
            post_norm_1: &[],
            post_norm_2: &[],
            gate_up_w: &packed.gate_up_w,
            gate_up_s: &packed.gate_up_s,
            down_w: &packed.down_w,
            down_s: &packed.down_s,
            is_w4: packed.layout.is_w4(),
            down_wht: packed.layout.down_wht(),
            router_bias,
            shared_expert_gate: shared_gate_ref,
            quant_mode: packed.layout.quant_mode(),
            ggml_type,
            down_ggml_type,
        }),
        None,
    ))
}

fn collect_nvme_moe_dims(layers: &[CausalLayer]) -> Option<(u32, u32, u32)> {
    let mut num_experts = 0u32;
    let mut top_k = 0u32;
    let mut inter_dim = 0u32;
    for l in layers {
        let (paged, l_tk) = match &l.mlp {
            MlpBlock::Dense(_) => continue,
            MlpBlock::Gemma4ParallelMoe(_) => return None,
            MlpBlock::FusedSparseMoe(m) => (m.nvme_paged.as_ref()?, m.top_k),
            MlpBlock::SparseMoe(m) => (m.nvme_paged.as_ref()?, m.top_k),
        };
        let l_ne = u32::try_from(paged.num_experts).ok()?;
        let l_tk = u32::try_from(l_tk).ok()?;
        let l_mi = u32::try_from(paged.inter_dim).ok()?;
        if l_ne == 0 || l_tk == 0 || l_tk > l_ne || l_mi == 0 {
            return None;
        }
        if num_experts == 0 {
            num_experts = l_ne;
            top_k = l_tk;
            inter_dim = l_mi;
        } else if num_experts != l_ne || top_k != l_tk || inter_dim != l_mi {
            return None;
        }
    }
    (num_experts > 0).then_some((num_experts, top_k, inter_dim))
}

pub(super) fn try_build_metal_graph(inputs: MetalGraphBuildInputs<'_>) -> Option<MetalCausalGraph> {
    let MetalGraphBuildInputs {
        device,
        arch,
        embed_tokens,
        final_norm,
        lm_head,
        gemma4_ple,
        qwen4,
        layers,
        nvme_pager,
        quant,
        kv_cache_dtype,
        max_seq_len,
    } = inputs;
    let is_qwen4_hc = arch.is_qwen4 && qwen4.is_some();
    if !matches!(
        device.backend(),
        AccelBackend::Metal | AccelBackend::Cuda | AccelBackend::Vulkan
    ) || super::frontier_wiring::uses_frontier_cpu_path_arch_for_backend(
        arch,
        layers,
        device.backend(),
    ) || arch.head_dim == 0
        || arch.head_dim > 512
        || !arch.head_dim.is_multiple_of(2)
    {
        return None;
    }

    let has_nvme_paged = layers.iter().any(|l| match &l.mlp {
        MlpBlock::FusedSparseMoe(m) => m.nvme_paged.is_some(),
        MlpBlock::SparseMoe(m) => m.nvme_paged.is_some(),
        MlpBlock::Dense(_) | MlpBlock::Gemma4ParallelMoe(_) => false,
    });
    if has_nvme_paged
        && (!matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
            || nvme_pager.is_none())
    {
        return None;
    }

    if device.backend() == AccelBackend::Vulkan {
        let is_ggml_proj =
            |l: &LinearLayer| matches!(l.storage, LinearStorage::GgmlQuant { .. });
        let is_vulkan_dense_ggml = !arch.is_qwen4
            && gemma4_ple.is_none()
            && qwen4.is_none()
            && !arch.attn_output_gate
            && arch.hidden_size.is_multiple_of(2)
            && arch.head_dim <= 256
            && arch.head_dim.is_multiple_of(4)
            && (arch.rope_attn_factor() - 1.0).abs() <= 1e-5
            && lm_head.is_none_or(|lm| lm.bias.is_none() && is_ggml_proj(lm))
            && layers.iter().all(|l| {
                let attn_ok = match &l.attn {
                    LayerAttention::FullAttn(a) => {
                        a.kv_source_layer.is_none()
                            && a.head_dim > 0
                            && a.head_dim <= 256
                            && a.head_dim.is_multiple_of(4)
                            && is_ggml_proj(&a.q_proj)
                            && a.k_proj.as_ref().is_some_and(|k| {
                                is_ggml_proj(k) && is_ggml_proj(a.v_proj.as_ref().unwrap_or(k))
                            })
                            && is_ggml_proj(&a.o_proj)
                    }
                    LayerAttention::LinearGdn(_)
                    | LayerAttention::Mla(_)
                    | LayerAttention::Mamba2(_) => false,
                };
                let mlp_ok = match &l.mlp {
                    MlpBlock::Dense(d) => {
                        d.gate_proj.bias.is_none()
                            && d.up_proj.bias.is_none()
                            && d.down_proj.bias.is_none()
                            && is_ggml_proj(&d.gate_proj)
                            && is_ggml_proj(&d.up_proj)
                            && is_ggml_proj(&d.down_proj)
                    }
                    MlpBlock::Gemma4ParallelMoe(_)
                    | MlpBlock::FusedSparseMoe(_)
                    | MlpBlock::SparseMoe(_) => false,
                };
                attn_ok && mlp_ok
            });
        if !is_vulkan_dense_ggml {
            return None;
        }
    }

    let routing_kind = if arch.router_score_func_sigmoid
        && arch.moe_routing_kind == MoeRoutingKind::SoftmaxTopK
    {
        MoeRoutingKind::SigmoidBiasNoauxTc
    } else {
        arch.moe_routing_kind
    };
    let is_linear_rope = arch
        .rope_type
        .as_deref()
        .is_some_and(|rt| rt.eq_ignore_ascii_case("linear"));

    // Preflight read-only compatibility check across all layers BEFORE mutating any resident buffers
    // or packing MoE experts, so returning `None` never leaves `layers` partially drained.
    for l in layers.iter() {
        let check_dense = |d: &DenseMlp| -> Option<()> {
            linear_weight_ref(&d.gate_proj, false)?;
            linear_weight_ref(&d.up_proj, false)?;
            linear_weight_ref(&d.down_proj, false)?;
            Some(())
        };
        match &l.mlp {
            MlpBlock::Dense(d) => check_dense(d)?,
            MlpBlock::Gemma4ParallelMoe(m) => {
                if !matches!(m.router_proj.storage, LinearStorage::F32 { .. }) {
                    return None;
                }
                check_dense(&m.dense)?;
            }
            MlpBlock::FusedSparseMoe(m) => validate_sparse_moe_preflight(SparseMoePreflight {
                backend: device.backend(),
                arch,
                routing_kind,
                router: &m.router,
                e_score_correction_bias: m.e_score_correction_bias.as_deref(),
                shared_expert: m.shared_expert.as_ref(),
                shared_expert_gate: m.shared_expert_gate.as_ref(),
                nvme_paged: m.nvme_paged.as_ref(),
                top_k: m.top_k,
            })?,
            MlpBlock::SparseMoe(m) => validate_sparse_moe_preflight(SparseMoePreflight {
                backend: device.backend(),
                arch,
                routing_kind,
                router: &m.router,
                e_score_correction_bias: m.e_score_correction_bias.as_deref(),
                shared_expert: m.shared_expert.as_ref(),
                shared_expert_gate: m.shared_expert_gate.as_ref(),
                nvme_paged: m.nvme_paged.as_ref(),
                top_k: m.top_k,
            })?,
        }
        match &l.attn {
            LayerAttention::FullAttn(attn) => {
                if attn.attn_output_gate != arch.attn_output_gate
                    || !attn.rope_theta.is_finite()
                    || !attn.rope_scale.is_finite()
                    || (is_linear_rope && (attn.rope_scale - 1.0).abs() > 1e-6)
                {
                    return None;
                }
                if let Some(sinks) = &attn.attn_sinks
                    && (!matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
                        || (sinks.len() != 1 && sinks.len() < arch.num_attention_heads)
                        || sinks.iter().any(|v| !v.is_finite()))
                {
                    return None;
                }
                let l_q_dim = arch.num_attention_heads.saturating_mul(attn.head_dim);
                let l_kv_dim = attn.num_kv_heads.saturating_mul(attn.head_dim);
                let full_q_norm = attn
                    .q_norm
                    .as_ref()
                    .is_some_and(|qn| qn.len() == l_q_dim && l_q_dim != attn.head_dim);
                let full_k_norm = attn
                    .k_norm
                    .as_ref()
                    .is_some_and(|kn| kn.len() == l_kv_dim && l_kv_dim != attn.head_dim);
                if (full_q_norm || full_k_norm)
                    && !matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
                {
                    return None;
                }
                linear_weight_ref(&attn.q_proj, true)?;
                if attn.kv_source_layer.is_none() {
                    let k_layer = attn.k_proj.as_ref()?;
                    linear_weight_ref(k_layer, true)?;
                    linear_weight_ref(attn.v_proj.as_ref().unwrap_or(k_layer), true)?;
                }
                linear_weight_ref(&attn.o_proj, true)?;
                if let Some(qsa) = attn.qsa_indexer.as_deref() {
                    if !matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
                        || !arch.rms_norm_eps.is_finite()
                        || arch.rms_norm_eps <= 0.0
                    {
                        return None;
                    }
                    check_qsa_indexer_weights(qsa, arch.hidden_size, &mut |_| Some(()))?;
                }
            }
            LayerAttention::LinearGdn(gdn) => {
                linear_weight_ref(&gdn.in_proj_qkv, false)?;
                linear_weight_ref(&gdn.in_proj_z, false)?;
                linear_weight_ref(&gdn.in_proj_a, false)?;
                linear_weight_ref(&gdn.in_proj_b, false)?;
                linear_weight_ref(&gdn.out_proj, false)?;
            }
            LayerAttention::Mla(_) | LayerAttention::Mamba2(_) => return None,
        }
    }

    let (moe_num_experts, moe_top_k, moe_inter_dim, packed_moe_layers, packed_metas) =
        if has_nvme_paged {
            let (ne, tk, mi) = collect_nvme_moe_dims(layers)?;
            (ne, tk, mi, (0..layers.len()).map(|_| None).collect(), Vec::new())
        } else {
            let packed_moe = pack_all_moe_layers(layers)?;
            (
                packed_moe.num_experts,
                packed_moe.top_k,
                packed_moe.inter_dim,
                packed_moe.layers,
                packed_moe.metas,
            )
        };
    let uniform_expert_scale = if !is_qwen4_hc
        && !arch.enable_moe_block
        && moe_num_experts > 0
        && arch.routed_scaling_factor.is_finite()
        && arch.routed_scaling_factor > 0.0
        && (arch.routed_scaling_factor - 1.0).abs() > 1e-6
    {
        vec![arch.routed_scaling_factor; moe_num_experts as usize]
    } else {
        Vec::new()
    };

    // On discrete-VRAM CUDA/Vulkan GPUs (e.g. 16 GB WDDM), release per-layer resident buffers
    // before Full-GPU graph allocates VRAM so peak load memory stays 1x (not 2x),
    // leaving full headroom for native KV8 context and graph buffers.
    if matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Vulkan) {
        for l in layers.iter_mut() {
            match &mut l.attn {
                LayerAttention::FullAttn(a) => {
                    a.q_proj.release_resident();
                    if let Some(k) = a.k_proj.as_mut() {
                        k.release_resident();
                    }
                    if let Some(v) = a.v_proj.as_mut() {
                        v.release_resident();
                    }
                    a.o_proj.release_resident();
                    if let Some(qsa) = a.qsa_indexer.as_deref_mut() {
                        qsa.release_resident();
                    }
                }
                LayerAttention::LinearGdn(g) => {
                    g.in_proj_qkv.release_resident();
                    g.in_proj_z.release_resident();
                    g.in_proj_a.release_resident();
                    g.in_proj_b.release_resident();
                    g.out_proj.release_resident();
                }
                LayerAttention::Mla(_) | LayerAttention::Mamba2(_) => {}
            }
            match &mut l.mlp {
                MlpBlock::Dense(d) => {
                    d.gate_proj.release_resident();
                    d.up_proj.release_resident();
                    d.down_proj.release_resident();
                }
                MlpBlock::Gemma4ParallelMoe(moe) => {
                    moe.dense.gate_proj.release_resident();
                    moe.dense.up_proj.release_resident();
                    moe.dense.down_proj.release_resident();
                    for exp in &mut moe.experts {
                        exp.gate_up_proj.release_resident();
                        exp.down_proj.release_resident();
                    }
                }
                MlpBlock::FusedSparseMoe(moe) => {
                    if let Some(sh) = moe.shared_expert.as_mut() {
                        sh.gate_proj.release_resident();
                        sh.up_proj.release_resident();
                        sh.down_proj.release_resident();
                    }
                    for exp in &mut moe.experts {
                        exp.gate_up_proj.release_resident();
                        exp.down_proj.release_resident();
                    }
                }
                MlpBlock::SparseMoe(moe) => {
                    if let Some(sh) = moe.shared_expert.as_mut() {
                        sh.gate_proj.release_resident();
                        sh.up_proj.release_resident();
                        sh.down_proj.release_resident();
                    }
                    for exp in &mut moe.experts {
                        exp.gate_proj.release_resident();
                        exp.up_proj.release_resident();
                        exp.down_proj.release_resident();
                    }
                }
            }
            if let Some(ple) = l.gemma4_ple.as_mut() {
                ple.per_layer_input_gate.release_resident();
                ple.per_layer_projection.release_resident();
            }
        }
    }

    let mut layer_refs = Vec::with_capacity(layers.len());
    let mut layer_exts = Vec::with_capacity(layers.len());
    let mut provider_layers: Vec<Option<ExternalMoeLayerMeta>> = Vec::with_capacity(layers.len());
    let broadcast_sinks: Vec<Option<Vec<f32>>> = layers
        .iter()
        .map(|l| match &l.attn {
            LayerAttention::FullAttn(a) => a.attn_sinks.as_ref().and_then(|s| {
                (s.len() == 1 && arch.num_attention_heads > 1)
                    .then(|| vec![s[0]; arch.num_attention_heads])
            }),
            _ => None,
        })
        .collect();
    let dummy_norm = vec![1.0f32; arch.hidden_size];
    let mut group_size: Option<usize> = None;
    let mut max_wht_block = 1usize;
    let mut wht_metas: Vec<(usize, usize)> = Vec::new();
    let mut gdn_dims: Option<GdnDims> = None;
    let mut first_quant_mode: Option<u32> = None;
    let mut any_w4 = matches!(
        quant,
        QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native
    );

    let mut track_meta = |meta: WeightMetaSummary| -> Option<()> {
        if let Some(gs) = meta.group_size {
            match group_size {
                Some(prev) if prev != gs => return None,
                None => group_size = Some(gs),
                _ => {}
            }
        }
        if let Some(wht) = meta.wht_block_size {
            max_wht_block = max_wht_block.max(wht);
            wht_metas.push((meta.in_dim, wht));
        }
        if meta.is_w4 {
            any_w4 = true;
        }
        if first_quant_mode.is_none() {
            first_quant_mode = Some(meta.quant_mode);
        }
        Some(())
    };
    for meta in packed_metas {
        track_meta(meta)?;
    }

    for (idx, l) in layers.iter().enumerate() {
        let dense_opt = match &l.mlp {
            MlpBlock::Dense(d) => Some(d),
            MlpBlock::Gemma4ParallelMoe(m) => Some(&m.dense),
            MlpBlock::FusedSparseMoe(m) => m.shared_expert.as_ref(),
            MlpBlock::SparseMoe(m) => m.shared_expert.as_ref(),
        };
        let (moe_has_dense_mlp, gate_ref, up_ref, down_ref, l_inter_dim) =
            if let Some(dense) = dense_opt {
                let (gr, gm) = linear_weight_ref(&dense.gate_proj, false)?;
                track_meta(gm)?;
                let (ur, um) = linear_weight_ref(&dense.up_proj, false)?;
                track_meta(um)?;
                let (dr, dm) = linear_weight_ref(&dense.down_proj, false)?;
                track_meta(dm)?;
                (
                    true,
                    Some(gr),
                    Some(ur),
                    Some(dr),
                    dense.gate_proj.out_dim() as u32,
                )
            } else {
                (false, None, None, None, 0u32)
            };

        let kind = match &l.attn {
            LayerAttention::FullAttn(attn) => {
                let (q_ref, q_m) = linear_weight_ref(&attn.q_proj, true)?;
                track_meta(q_m)?;
                let (k_ref, k_b, v_ref, v_b) = if attn.kv_source_layer.is_some() {
                    (q_ref, None, q_ref, None)
                } else {
                    let k_layer = attn.k_proj.as_ref()?;
                    let (kr, km) = linear_weight_ref(k_layer, true)?;
                    track_meta(km)?;
                    let v_layer = attn.v_proj.as_ref().unwrap_or(k_layer);
                    let (vr, vm) = linear_weight_ref(v_layer, true)?;
                    track_meta(vm)?;
                    (kr, k_layer.bias.as_deref(), vr, v_layer.bias.as_deref())
                };
                let (o_ref, o_m) = linear_weight_ref(&attn.o_proj, true)?;
                track_meta(o_m)?;
                if let Some(qsa) = attn.qsa_indexer.as_deref() {
                    check_qsa_indexer_weights(qsa, arch.hidden_size, &mut track_meta)?;
                }
                MetalLayerKindRef::FullAttention {
                    q: q_ref,
                    q_b: attn.q_proj.bias.as_deref(),
                    k: k_ref,
                    k_b,
                    v: v_ref,
                    v_b,
                    o: o_ref,
                    o_b: attn.o_proj.bias.as_deref(),
                    q_norm: attn.q_norm.as_deref(),
                    k_norm: attn.k_norm.as_deref(),
                    sliding_window: if arch.is_sliding_attention_layer(idx) {
                        arch.sliding_window.unwrap_or(0) as u32
                    } else {
                        0
                    },
                    num_kv_heads: attn.num_kv_heads as u32,
                    head_dim: attn.head_dim as u32,
                    partial_rotary_dim: Some(if attn.is_nope {
                        METAL_PARTIAL_ROTARY_NOPE
                    } else if attn.rotary_dim >= attn.head_dim {
                        0
                    } else {
                        attn.rotary_dim as u32
                    }),
                    rope_theta: attn.rope_theta,
                }
            }
            LayerAttention::LinearGdn(gdn) => {
                if let Some(prev) = gdn_dims
                    && (prev.conv_kernel != gdn.dims.conv_kernel
                        || prev.num_k_heads != gdn.dims.num_k_heads
                        || prev.k_head_dim != gdn.dims.k_head_dim
                        || prev.num_v_heads != gdn.dims.num_v_heads
                        || prev.v_head_dim != gdn.dims.v_head_dim)
                {
                    return None;
                }
                gdn_dims = Some(gdn.dims);
                let (qkv_ref, qkv_m) = linear_weight_ref(&gdn.in_proj_qkv, false)?;
                track_meta(qkv_m)?;
                let (z_ref, z_m) = linear_weight_ref(&gdn.in_proj_z, false)?;
                track_meta(z_m)?;
                let (a_ref, a_m) = linear_weight_ref(&gdn.in_proj_a, false)?;
                track_meta(a_m)?;
                let (b_ref, b_m) = linear_weight_ref(&gdn.in_proj_b, false)?;
                track_meta(b_m)?;
                let (out_ref, out_m) = linear_weight_ref(&gdn.out_proj, false)?;
                track_meta(out_m)?;
                MetalLayerKindRef::LinearAttention(MetalGdnLayerRef {
                    in_proj_qkv: qkv_ref,
                    in_proj_z: z_ref,
                    in_proj_a: a_ref,
                    in_proj_b: b_ref,
                    out_proj: out_ref,
                    conv1d_weight: &gdn.conv1d_weight,
                    a_log: &gdn.a_log,
                    dt_bias: &gdn.dt_bias,
                    gdn_norm_weight: &gdn.norm_weight,
                })
            }
            LayerAttention::Mla(_) | LayerAttention::Mamba2(_) => return None,
        };

        let mut layer_ext = MetalLayerPhase2cExt::default();
        if let LayerAttention::FullAttn(attn) = &l.attn
            && matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
        {
            if let Some(bc) = &broadcast_sinks[idx] {
                layer_ext.attn_sinks = Some(bc.as_slice());
            } else if let Some(sinks) = &attn.attn_sinks {
                layer_ext.attn_sinks = Some(sinks.as_slice());
            }
            let l_q_dim = arch.num_attention_heads.saturating_mul(attn.head_dim);
            let l_kv_dim = attn.num_kv_heads.saturating_mul(attn.head_dim);
            if let Some(qn) = &attn.q_norm
                && qn.len() == l_q_dim
                && l_q_dim != attn.head_dim
            {
                layer_ext.q_norm_len = l_q_dim;
            }
            if let Some(kn) = &attn.k_norm
                && kn.len() == l_kv_dim
                && l_kv_dim != attn.head_dim
            {
                layer_ext.k_norm_len = l_kv_dim;
            }
        }

        let mut ext_provider_meta: Option<ExternalMoeLayerMeta> = None;
        let gemma4_moe = match (&l.mlp, &packed_moe_layers[idx]) {
            (MlpBlock::Gemma4ParallelMoe(moe), Some(packed)) => {
                let LinearStorage::F32 {
                    weights: router_w, ..
                } = &moe.router_proj.storage
                else {
                    return None;
                };
                let (ggml_type, down_ggml_type) = packed.layout.ggml_types();
                Some(MetalGemma4MoeRef {
                    router_proj_w: router_w,
                    router_scale: &moe.router_scale,
                    per_expert_scale: &moe.per_expert_scale,
                    pre_norm_2: &moe.pre_ff_norm_2,
                    post_norm_1: &moe.post_ff_norm_1,
                    post_norm_2: &moe.post_ff_norm_2,
                    gate_up_w: &packed.gate_up_w,
                    gate_up_s: &packed.gate_up_s,
                    down_w: &packed.down_w,
                    down_s: &packed.down_s,
                    is_w4: packed.layout.is_w4(),
                    down_wht: packed.layout.down_wht(),
                    router_bias: None,
                    shared_expert_gate: None,
                    quant_mode: packed.layout.quant_mode(),
                    ggml_type,
                    down_ggml_type,
                })
            }
            (MlpBlock::FusedSparseMoe(moe), packed_opt) => {
                let (gm, ext_meta) = wire_sparse_moe_layer(
                    SparseMoeLayerWiring {
                        backend: device.backend(),
                        hidden_size: arch.hidden_size,
                        router: &moe.router,
                        e_score_correction_bias: moe.e_score_correction_bias.as_deref(),
                        shared_expert_gate: moe.shared_expert_gate.as_ref(),
                        nvme_paged: moe.nvme_paged.as_ref(),
                        packed_opt,
                        uniform_expert_scale: &uniform_expert_scale,
                    },
                    &mut layer_ext,
                )?;
                ext_provider_meta = ext_meta;
                gm
            }
            (MlpBlock::SparseMoe(moe), packed_opt) => {
                let (gm, ext_meta) = wire_sparse_moe_layer(
                    SparseMoeLayerWiring {
                        backend: device.backend(),
                        hidden_size: arch.hidden_size,
                        router: &moe.router,
                        e_score_correction_bias: moe.e_score_correction_bias.as_deref(),
                        shared_expert_gate: moe.shared_expert_gate.as_ref(),
                        nvme_paged: moe.nvme_paged.as_ref(),
                        packed_opt,
                        uniform_expert_scale: &uniform_expert_scale,
                    },
                    &mut layer_ext,
                )?;
                ext_provider_meta = ext_meta;
                gm
            }
            _ => None,
        };
        layer_exts.push(layer_ext);
        provider_layers.push(ext_provider_meta);

        let gemma4_ple_layer = if let Some(lple) = &l.gemma4_ple {
            let (pg_ref, pg_m) = linear_weight_ref(&lple.per_layer_input_gate, false)?;
            track_meta(pg_m)?;
            let (pp_ref, pp_m) = linear_weight_ref(&lple.per_layer_projection, false)?;
            track_meta(pp_m)?;
            Some(MetalGemma4PleLayerRef {
                gate: pg_ref,
                proj: pp_ref,
                post_norm: &lple.post_per_layer_input_norm,
            })
        } else {
            None
        };
        let kv_source_layer = match &l.attn {
            LayerAttention::FullAttn(a) => a.kv_source_layer.map_or(-1, |s| s as i32),
            _ => -1,
        };

        layer_refs.push(MetalGraphLayerRef {
            input_norm: if l.input_norm.is_empty() {
                &dummy_norm
            } else {
                &l.input_norm
            },
            kind,
            post_attn_norm: if l.post_attn_norm.is_empty() {
                &dummy_norm
            } else {
                &l.post_attn_norm
            },
            attn_post_norm: l.attn_post_norm.as_deref(),
            mlp_post_norm: l.mlp_post_norm.as_deref(),
            layer_scalar: l.layer_scalar,
            inter_dim: l_inter_dim,
            kv_source_layer,
            moe_has_dense_mlp,
            gate: gate_ref,
            up: up_ref,
            down: down_ref,
            gemma4_moe,
            gemma4_ple: gemma4_ple_layer,
        });
    }

    let (explicit_lm_ref, explicit_lm_meta) = match lm_head {
        Some(layer) => {
            let (w_ref, w_m) = linear_weight_ref(layer, false)?;
            (Some(w_ref), Some(w_m))
        }
        None => (None, None),
    };
    if let Some(meta) = explicit_lm_meta {
        track_meta(meta)?;
    }
    let (tied_w8, tied_w4): (Option<QuantizedW8Matrix>, Option<QuantizedW4Matrix>) =
        if lm_head.is_none() && arch.vocab_size >= 1024 {
            let gs = group_size.unwrap_or(64);
            let wht = adaptive_hadamard_block(arch.hidden_size, max_wht_block);
            if any_w4 && wht > 1 {
                let w4 = match quantize_matrix_w4_hadamard(
                    device,
                    arch.vocab_size,
                    arch.hidden_size,
                    embed_tokens,
                    gs,
                    wht,
                ) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        tracing::warn!(error = %err, "tied lm_head W4 quantization failed; falling back to FP16 tied head");
                        None
                    }
                };
                (None, w4)
            } else if device.backend() == AccelBackend::Vulkan
                || (device.backend() == AccelBackend::Metal && arch.vocab_size >= 32768 && wht == 1)
            {
                // Metal quantizes unrotated tied embed_tokens directly on GPU; Vulkan Graph reuses `embed_f16` (ABI_F16).
                (None, None)
            } else {
                let w8 = match quantize_matrix_w8_hadamard(
                    device,
                    arch.vocab_size,
                    arch.hidden_size,
                    embed_tokens,
                    gs,
                    wht,
                ) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        tracing::warn!(error = %err, "tied lm_head W8 quantization failed; falling back to FP16 tied head");
                        None
                    }
                };
                (w8, None)
            }
        } else {
            (None, None)
        };
    let lm_head_ref = explicit_lm_ref
        .or_else(|| {
            tied_w4
                .as_ref()
                .map(|m| MetalWeightRef::W4(&m.weights_q4_packed, &m.scales))
        })
        .or_else(|| {
            tied_w8
                .as_ref()
                .map(|m| MetalWeightRef::W8(&m.weights_q8, &m.scales))
        });

    for (in_dim, actual_wht) in wht_metas {
        if adaptive_hadamard_block(in_dim, max_wht_block) != actual_wht {
            return None;
        }
    }

    let quant_mode = match first_quant_mode {
        Some(METAL_QUANT_W8) if any_w4 => METAL_QUANT_W4_HADAMARD_128,
        Some(m) => m,
        None if any_w4 => METAL_QUANT_W4_HADAMARD_128,
        None => METAL_QUANT_W8,
    };
    let act_kind = if is_geglu_act(&arch.hidden_act) {
        METAL_ACT_GEGLU
    } else {
        METAL_ACT_SWIGLU
    };
    let moe_mode = if moe_num_experts == 0 {
        METAL_MOE_NONE
    } else if arch.enable_moe_block {
        METAL_MOE_GEMMA4_PARALLEL
    } else {
        match routing_kind {
            MoeRoutingKind::SoftmaxTopK => METAL_MOE_SPARSE_SOFTMAX,
            MoeRoutingKind::SigmoidBiasNoauxTc => METAL_MOE_SIGMOID_BIAS_NOAUX_TC,
            MoeRoutingKind::SqrtSoftplus => METAL_MOE_SQRTSOFTPLUS,
        }
    };
    let kv_cache_dtype_raw = match kv_cache_dtype {
        KvCacheDtype::Int8 => PRISM_KV_DTYPE_INT8,
        KvCacheDtype::Fp16 => PRISM_KV_DTYPE_FP16,
        KvCacheDtype::Fp8 => PRISM_KV_DTYPE_FP8,
    };
    let slots_compatible =
        device.supports_multi_slot_kv_graph() && gdn_dims.is_none() && qwen4.is_none();
    let info = device.info();
    let safe_budget = if info.safe_mem_budget_bytes > 0 {
        info.safe_mem_budget_bytes
    } else {
        info.total_memory_bytes
    };
    let kv_slot_count = resolve_metal_kv_slot_count(
        arch,
        layers,
        kv_cache_dtype,
        max_seq_len,
        safe_budget,
        slots_compatible,
    );

    let rope_tables = build_rope_tables(arch, layers, max_seq_len.max(1));
    let cfg = MetalGraphConfig {
        vocab_size: arch.vocab_size,
        hidden_size: arch.hidden_size,
        intermediate_size: arch.intermediate_size.max(moe_inter_dim as usize).max(1),
        num_layers: arch.num_hidden_layers,
        num_q_heads: arch.num_attention_heads,
        num_kv_heads: arch.num_key_value_heads,
        head_dim: arch.head_dim,
        max_seq_len: max_seq_len.max(1),
        group_size: group_size.unwrap_or(64),
        wht_block_size: max_wht_block,
        rms_norm_eps: arch.rms_norm_eps,
        rope_theta: arch.rope_theta,
        quant_mode,
        partial_rotary_dim: arch.rotary_dim() as u32,
        attn_output_gate: u32::from(arch.attn_output_gate),
        act_kind,
        attn_logit_softcap: arch.attn_logit_softcapping.unwrap_or(0.0),
        final_logit_softcap: arch.final_logit_softcapping.unwrap_or(0.0),
        gdn_conv_kernel: gdn_dims.map_or(0, |d| d.conv_kernel as u32),
        gdn_num_k_heads: gdn_dims.map_or(0, |d| d.num_k_heads as u32),
        gdn_k_head_dim: gdn_dims.map_or(0, |d| d.k_head_dim as u32),
        gdn_num_v_heads: gdn_dims.map_or(0, |d| d.num_v_heads as u32),
        gdn_v_head_dim: gdn_dims.map_or(0, |d| d.v_head_dim as u32),
        embed_scale: arch.embed_scale(),
        attn_flags: {
            let mut flags = 0u32;
            if arch.is_gemma4 {
                flags |= 1u32 | 2u32; // v_norm + attn_scale=1.0
                if arch
                    .rope_type
                    .as_deref()
                    .is_some_and(|t| t.eq_ignore_ascii_case("proportional"))
                {
                    flags |= 4u32;
                }
            }
            if arch.gdn_output_gate_sigmoid {
                flags |= 8u32;
            }
            if arch.rope_interleaved {
                flags |= METAL_ATTN_FLAG_INTERLEAVED_ROPE;
            }
            if !arch.norm_topk_prob {
                flags |= METAL_ATTN_FLAG_MOE_NO_NORM_TOPK;
            }
            if arch.gdn_v_heads_tiled {
                flags |= METAL_ATTN_FLAG_GDN_TILED_KH;
            }
            if arch.is_gpt_oss {
                flags |= METAL_ATTN_FLAG_GPT_OSS_SWIGLU;
            }
            flags
        },
        moe_num_experts,
        moe_top_k,
        moe_inter_dim,
        ple_dim: gemma4_ple.map_or(0, |p| p.ple_dim as u32),
        qwen4_hc_count: qwen4.map_or(0, |q| q.hc_count as u32),
        qwen4_hc_lowrank: qwen4.map_or(0, |q| q.final_mixer.input_mix_down.out_dim() as u32),
        moe_mode,
        swiglu_limit: arch
            .swiglu_limit
            .unwrap_or(if arch.is_gpt_oss { 7.0 } else { 0.0 }),
        rope_inv_freq_global: rope_tables.global.as_deref(),
        rope_inv_freq_local: rope_tables.local.as_deref(),
        rope_attn_factor: rope_tables.attn_factor,
        kv_cache_dtype: kv_cache_dtype_raw,
        kv_slot_count,
    };

    let final_norm_ref = if final_norm.is_empty() {
        &dummy_norm
    } else {
        final_norm
    };
    let use_ext_api = matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
        || layer_exts.iter().any(|e| {
            e.attn_sinks.is_some()
                || e.q_norm_len != 0
                || e.k_norm_len != 0
                || e.moe_external_tiered
                || e.moe_split_gate_up
                || e.moe_interleaved_gate_up
                || e.moe_router_proj_w.is_some()
                || e.moe_router_linear_bias.is_some()
                || e.moe_e_score_correction_bias.is_some()
                || e.moe_per_expert_scale.is_some()
                || e.moe_shared_expert_gate.is_some()
                || e.moe_gate_bias.is_some()
                || e.moe_up_bias.is_some()
                || e.moe_down_bias.is_some()
                || e.moe_ggml_type.is_some()
                || e.moe_up_ggml_type.is_some()
                || e.moe_down_ggml_type.is_some()
        });
    let create_res = if use_ext_api {
        MetalCausalGraph::create_for_device_with_ext(
            device,
            cfg,
            embed_tokens,
            final_norm_ref,
            lm_head_ref,
            &layer_refs,
            &layer_exts,
        )
    } else {
        MetalCausalGraph::create_for_device(
            device,
            cfg,
            embed_tokens,
            final_norm_ref,
            lm_head_ref,
            &layer_refs,
        )
    };
    let built = match create_res {
        Ok(g) => {
            if has_nvme_paged {
                let pager = nvme_pager?;
                if !g.supports_external_moe() {
                    tracing::warn!(
                        "GPU graph backend does not support external tiered MoE; falling back to CPU"
                    );
                    return None;
                }
                let provider = Arc::new(NvmeTieredExternalMoeProvider {
                    pager: Arc::clone(pager),
                    layers: provider_layers,
                });
                if let Err(err) = g.set_external_moe_provider(provider) {
                    tracing::warn!(
                        error = %err,
                        "failed to register ExternalMoeProvider; falling back to CPU"
                    );
                    return None;
                }
            }
            if let Some(ple) = gemma4_ple {
                let (mp_ref, _) = linear_weight_ref(&ple.per_layer_model_projection, false)?;
                g.attach_ple(mp_ref, &ple.per_layer_projection_norm).ok()?;
            }
            if let Some(q4) = qwen4 {
                fn f32_slice(l: &LinearLayer) -> Option<&[f32]> {
                    match &l.storage {
                        LinearStorage::F32 { weights, .. } => Some(weights.as_slice()),
                        _ => None,
                    }
                }
                let mut q4_layer_refs = Vec::with_capacity(layers.len());
                for (idx, l) in layers.iter().enumerate() {
                    let ahc = &q4.attn_hcs[idx];
                    let mhc = &q4.mlp_hcs[idx];
                    let sg = match &l.mlp {
                        MlpBlock::FusedSparseMoe(m) => {
                            m.shared_expert_gate.as_ref().and_then(f32_slice)
                        }
                        _ => None,
                    };
                    q4_layer_refs.push(MetalQwen4LayerRef {
                        attn_hc_norm: &ahc.hc_norm,
                        attn_hc_down: f32_slice(&ahc.input_mix_down)?,
                        attn_hc_up: f32_slice(&ahc.input_mix_up)?,
                        attn_hc_inject: f32_slice(ahc.block_inject.as_ref()?)?,
                        mlp_hc_norm: &mhc.hc_norm,
                        mlp_hc_down: f32_slice(&mhc.input_mix_down)?,
                        mlp_hc_up: f32_slice(&mhc.input_mix_up)?,
                        mlp_hc_inject: f32_slice(mhc.block_inject.as_ref()?)?,
                        shared_expert_gate: sg,
                    });
                }
                let q4_ple_ref = if let Some(ple) = q4.ple_layers.first() {
                    let kr = qwen4_ple_weight_ref(&ple.key_proj)?;
                    let vr = qwen4_ple_weight_ref(&ple.value_proj)?;
                    Some(MetalQwen4PleRef {
                        layer_idx: ple.layer_idx,
                        embed_dim: ple.ple_embed_dim,
                        conv_kernel: ple.conv_kernel,
                        conv_dilation: ple.conv_dilation,
                        key_proj: kr,
                        value_proj: vr,
                        norm_key: &ple.norm_key,
                        norm_query: &ple.norm_query,
                        norm_conv: &ple.norm_conv,
                        conv1d_weight: &ple.conv1d_weight,
                    })
                } else {
                    None
                };
                g.attach_qwen4(
                    &q4.final_mixer.hc_norm,
                    f32_slice(&q4.final_mixer.input_mix_down)?,
                    f32_slice(&q4.final_mixer.input_mix_up)?,
                    &q4_layer_refs,
                    q4_ple_ref,
                )
                .ok()?;
                for ple in q4.ple_layers.iter().skip(1) {
                    let kr = qwen4_ple_weight_ref(&ple.key_proj)?;
                    let vr = qwen4_ple_weight_ref(&ple.value_proj)?;
                    g.attach_qwen4_extra_ple(MetalQwen4PleRef {
                        layer_idx: ple.layer_idx,
                        embed_dim: ple.ple_embed_dim,
                        conv_kernel: ple.conv_kernel,
                        conv_dilation: ple.conv_dilation,
                        key_proj: kr,
                        value_proj: vr,
                        norm_key: &ple.norm_key,
                        norm_query: &ple.norm_query,
                        norm_conv: &ple.norm_conv,
                        conv1d_weight: &ple.conv1d_weight,
                    })
                    .ok()?;
                }
            }
            for (idx, l) in layers.iter().enumerate() {
                let LayerAttention::FullAttn(attn) = &l.attn else { continue };
                let Some(qsa) = attn.qsa_indexer.as_deref() else { continue };
                if !g.supports_qsa() {
                    tracing::warn!(layer_idx = idx, "backend missing QSA support; falling back to CPU");
                    return None;
                }
                let (sq, sk) = (stage_qsa_weight(qsa.q_proj())?, stage_qsa_weight(qsa.k_proj())?);
                let sw = match qsa.weights_proj() {
                    Some(wp) => Some(stage_qsa_weight(wp)?),
                    None => None,
                };
                let qsa_ref = MetalQsaLayerRef {
                    layer_idx: idx, hidden_size: qsa.hidden_size(), n_heads: qsa.n_heads(),
                    kv_heads: qsa.kv_heads(), head_dim: qsa.head_dim(), budget: qsa.budget(),
                    compress_ratio: qsa.compress_ratio(), eps: arch.rms_norm_eps,
                    q_proj: sq.as_ref(), k_proj: sk.as_ref(),
                    weights_proj: sw.as_ref().map(QsaStagedWeight::as_ref),
                    q_norm: qsa.q_norm(), k_norm_weight: qsa.k_norm_weight(), k_norm_bias: qsa.k_norm_bias(),
                };
                if let Err(err) = g.attach_qsa_layer(qsa_ref) {
                    tracing::warn!(layer_idx = idx, error = %err, "QSA GPU attach failed; fallback to CPU");
                    return None;
                }
            }
            tracing::info!(
                layers = arch.num_hidden_layers,
                max_seq = cfg.max_seq_len,
                wht_block = max_wht_block,
                quant_mode = cfg.quant_mode,
                gdn_layers = gdn_dims.is_some(),
                qsa_layers = layers
                    .iter()
                    .any(|l| matches!(&l.attn, LayerAttention::FullAttn(a) if a.qsa_indexer.is_some())),
                external_tiered_moe = has_nvme_paged,
                "Full-GPU MetalCausalGraph resident decoder initialized"
            );
            Some(g)
        }
        Err(e) => {
            tracing::warn!(error = %e, "MetalCausalGraph unavailable; falling back to hybrid CPU/Metal path");
            None
        }
    };
    drop(layer_exts);
    drop(layer_refs);
    if built.is_some() && moe_num_experts > 0 {
        for l in layers.iter_mut() {
            match &mut l.mlp {
                MlpBlock::Gemma4ParallelMoe(moe) => moe.experts.clear(),
                MlpBlock::FusedSparseMoe(moe) => moe.experts.clear(),
                MlpBlock::SparseMoe(moe) => moe.experts.clear(),
                MlpBlock::Dense(_) => {}
            }
        }
    }
    built
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::tokenizer::ChatMessageInput;

    fn write_tok(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, "d": 7,
                    " ": 8, "x": 9, "y": 10, "z": 11, "<think>": 12, "</think>": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        Ok(())
    }

    #[test]
    fn smollm3_nope_and_qwen35_shared_gate_run_on_metal_graph_with_cpu_parity()
    -> Result<(), Box<dyn std::error::Error>> {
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

        // 1. SmolLM3 mixed RoPE + NoPE runs on MetalCausalGraph and matches CPU.
        let tmp_smol = tempfile::tempdir()?;
        write_tok(tmp_smol.path())?;
        let smol_cfg = r#"{
            "model_type": "smollm3",
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "no_rope_layers": [1, 0],
            "rope_theta": 500000.0
        }"#;
        std::fs::write(tmp_smol.path().join("config.json"), smol_cfg)?;
        let ones_64 = vec![1.0f32; 64];
        let mut smol_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_f32(16 * 64, 1, 0.04)),
            ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
        ];
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            smol_tensors.push((format!("{p}.input_layernorm.weight"), vec![64], ones_64.clone()));
            smol_tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![64, 64], make_f32(64 * 64, 2 + l, 0.03)));
            smol_tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![32, 64], make_f32(32 * 64, 4 + l, 0.03)));
            smol_tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![32, 64], make_f32(32 * 64, 6 + l, 0.03)));
            smol_tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![64, 64], make_f32(64 * 64, 8 + l, 0.03)));
            smol_tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![64], ones_64.clone()));
            smol_tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![128, 64], make_f32(128 * 64, 10 + l, 0.03)));
            smol_tensors.push((format!("{p}.mlp.up_proj.weight"), vec![128, 64], make_f32(128 * 64, 12 + l, 0.03)));
            smol_tensors.push((format!("{p}.mlp.down_proj.weight"), vec![64, 128], make_f32(64 * 128, 14 + l, 0.03)));
        }
        let borrowed_smol: Vec<(&str, Vec<usize>, Vec<f32>)> = smol_tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_safetensors(&tmp_smol.path().join("model.safetensors"), &borrowed_smol)?;
        let smol_arch = ModelArchConfig::from_model_dir(tmp_smol.path())?;
        let smol_cpu = CausalLmModel::load_with_quant(
            &cpu_dev,
            "smol-cpu".to_owned(),
            tmp_smol.path(),
            None,
            smol_arch.clone(),
            QuantizationMode::W8HadamardAuto,
        )?;
        let smol_auto = CausalLmModel::load_with_quant(
            &auto_dev,
            "smol-auto".to_owned(),
            tmp_smol.path(),
            None,
            smol_arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        if auto_dev.backend() == AccelBackend::Metal {
            assert!(smol_auto.metal_graph.is_some(), "SmolLM3 NoPE must run on MetalCausalGraph");
        }
        assert_eq!(
            smol_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?.text,
            smol_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?.text
        );

        // 2. Qwen3.5 MoE with shared_expert_gate runs on MetalCausalGraph and matches CPU.
        let tmp_q35 = tempfile::tempdir()?;
        write_tok(tmp_q35.path())?;
        let q35_cfg = r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 32,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "num_experts": 4,
            "num_experts_per_tok": 2
        }"#;
        std::fs::write(tmp_q35.path().join("config.json"), q35_cfg)?;
        let q35_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_f32(16 * 64, 21, 0.04)),
            ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
            ("model.layers.0.input_layernorm.weight".to_owned(), vec![64], ones_64.clone()),
            ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 22, 0.03)),
            ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 23, 0.03)),
            ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 24, 0.03)),
            ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 25, 0.03)),
            ("model.layers.0.post_attention_layernorm.weight".to_owned(), vec![64], ones_64),
            ("model.layers.0.mlp.gate.weight".to_owned(), vec![4, 64], make_f32(4 * 64, 26, 0.05)),
            ("model.layers.0.mlp.experts.gate_up_proj".to_owned(), vec![4, 64, 64], make_f32(4 * 64 * 64, 27, 0.04)),
            ("model.layers.0.mlp.experts.down_proj".to_owned(), vec![4, 64, 32], make_f32(4 * 64 * 32, 28, 0.04)),
            ("model.layers.0.mlp.shared_expert.gate_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 29, 0.04)),
            ("model.layers.0.mlp.shared_expert.up_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 30, 0.04)),
            ("model.layers.0.mlp.shared_expert.down_proj.weight".to_owned(), vec![64, 32], make_f32(64 * 32, 31, 0.04)),
            ("model.layers.0.mlp.shared_expert_gate.weight".to_owned(), vec![1, 64], make_f32(64, 32, 0.25)),
        ];
        let borrowed_q35: Vec<(&str, Vec<usize>, Vec<f32>)> = q35_tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_safetensors(&tmp_q35.path().join("model.safetensors"), &borrowed_q35)?;
        let q35_arch = ModelArchConfig::from_model_dir(tmp_q35.path())?;
        let q35_cpu = CausalLmModel::load_with_quant(
            &cpu_dev,
            "q35-cpu".to_owned(),
            tmp_q35.path(),
            None,
            q35_arch.clone(),
            QuantizationMode::W8HadamardAuto,
        )?;
        let q35_auto = CausalLmModel::load_with_quant(
            &auto_dev,
            "q35-auto".to_owned(),
            tmp_q35.path(),
            None,
            q35_arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        if auto_dev.backend() == AccelBackend::Metal {
            assert!(
                q35_auto.metal_graph.is_some(),
                "Qwen3.5 MoE with shared_expert_gate must run on MetalCausalGraph"
            );
        }
        assert_eq!(
            q35_cpu.generate_chat(&cpu_dev, &radix, &req, |_| {})?.text,
            q35_auto.generate_chat(&auto_dev, &radix, &req, |_| {})?.text
        );
        Ok(())
    }

    #[test]
    fn nvme_tiered_external_moe_provider_resolves_split_and_fused_and_errors_on_missing()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::collections::HashMap;
        use std::io::Write;
        use std::sync::Mutex;

        use prism_hal::metal_graph::ExternalMoeProvider;
        use prism_hal::{AsyncStorageEngine, GgmlQuantKind};

        use super::{ExternalMoeLayerMeta, NvmeTieredExternalMoeProvider};
        use crate::scheduler::expert_cache::ExpertKey;
        use crate::scheduler::expert_cache::tiered::{
            GgufExpertDiskEntry, GgufTensorDiskSpan, NvmeExpertBacking, TieredExpertPool,
        };
        use crate::runtime::causal_lm::types::NvmeExpertPager;

        let tmp = tempfile::tempdir()?;
        let shard_path = tmp.path().join("ext_moe_shard.gguf");
        let mut payload = Vec::new();
        let mut push_chunk = |fill: u8, len: usize| -> (u64, Vec<u8>) {
            let off = payload.len() as u64;
            let bytes: Vec<u8> = (0..len)
                .map(|i| fill.wrapping_add((i % 29) as u8))
                .collect();
            payload.extend_from_slice(&bytes);
            (off, bytes)
        };
        // Layer 0 (split): expert 0 (256B), expert 1 (256B)
        let (l0_e0_g_off, l0_e0_g) = push_chunk(10, 96);
        let (l0_e0_u_off, l0_e0_u) = push_chunk(20, 64);
        let (l0_e0_d_off, l0_e0_d) = push_chunk(30, 96);
        let (l0_e1_g_off, l0_e1_g) = push_chunk(40, 96);
        let (l0_e1_u_off, l0_e1_u) = push_chunk(50, 64);
        let (l0_e1_d_off, l0_e1_d) = push_chunk(60, 96);
        // Layer 1 (fused): expert 0 (288B)
        let (l1_e0_g_off, l1_e0_g) = push_chunk(70, 192);
        let (l1_e0_d_off, l1_e0_d) = push_chunk(80, 96);
        std::fs::File::create(&shard_path)?.write_all(&payload)?;

        let make_span = |off: u64, len: usize, kind: GgmlQuantKind| GgufTensorDiskSpan {
            shard_path: shard_path.clone(),
            file_offset: off,
            byte_len: len,
            quant_kind: kind,
            out_dim: 16,
            in_dim: 32,
        };
        let mut entries = HashMap::new();
        entries.insert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 0,
            },
            GgufExpertDiskEntry {
                gate: make_span(l0_e0_g_off, l0_e0_g.len(), GgmlQuantKind::Mxfp4),
                up: Some(make_span(l0_e0_u_off, l0_e0_u.len(), GgmlQuantKind::Q4K)),
                down: make_span(l0_e0_d_off, l0_e0_d.len(), GgmlQuantKind::Q6K),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        entries.insert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 1,
            },
            GgufExpertDiskEntry {
                gate: make_span(l0_e1_g_off, l0_e1_g.len(), GgmlQuantKind::Mxfp4),
                up: Some(make_span(l0_e1_u_off, l0_e1_u.len(), GgmlQuantKind::Q4K)),
                down: make_span(l0_e1_d_off, l0_e1_d.len(), GgmlQuantKind::Q6K),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        entries.insert(
            ExpertKey {
                layer_idx: 1,
                expert_id: 0,
            },
            GgufExpertDiskEntry {
                gate: make_span(l1_e0_g_off, l1_e0_g.len(), GgmlQuantKind::Mxfp4),
                up: None,
                down: make_span(l1_e0_d_off, l1_e0_d.len(), GgmlQuantKind::Q6K),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, engine)?;
        // Tight 520B budget fits layer 0's 2 experts (512B); fetching layer 1 (288B) evicts from LRU.
        let pool = TieredExpertPool::with_nvme_byte_budget(0, 520, 0, backing);
        let pager = Arc::new(NvmeExpertPager {
            pool: Mutex::new(pool),
            mmap_fallback: None,
            ram_budget_bytes: 520,
        });
        let provider = NvmeTieredExternalMoeProvider {
            pager: Arc::clone(&pager),
            layers: vec![
                Some(ExternalMoeLayerMeta {
                    split_gate_up: true,
                    gate_kind: GgmlQuantKind::Mxfp4,
                    up_kind: Some(GgmlQuantKind::Q4K),
                    down_kind: GgmlQuantKind::Q6K,
                }),
                Some(ExternalMoeLayerMeta {
                    split_gate_up: false,
                    gate_kind: GgmlQuantKind::Mxfp4,
                    up_kind: None,
                    down_kind: GgmlQuantKind::Q6K,
                }),
            ],
        };

        let batch0 = provider.fetch_experts(0, &[0, 1])?;
        assert_eq!(batch0.len(), 2);
        assert!(!batch0.is_empty());
        let s0 = batch0.slice(0).ok_or("missing batch0 slice 0")?;
        assert_eq!(s0.gate_bytes, l0_e0_g.as_slice());
        assert_eq!(s0.gate_kind, GgmlQuantKind::Mxfp4);
        assert_eq!(s0.up, Some((l0_e0_u.as_slice(), GgmlQuantKind::Q4K)));
        assert_eq!(s0.down_bytes, l0_e0_d.as_slice());
        assert_eq!(s0.down_kind, GgmlQuantKind::Q6K);
        assert!(batch0.slice(2).is_none());

        let batch1 = provider.fetch_experts(1, &[0])?;
        assert_eq!(batch1.len(), 1);
        let f0 = batch1.slice(0).ok_or("missing batch1 slice 0")?;
        assert_eq!(f0.gate_bytes, l1_e0_g.as_slice());
        assert_eq!(f0.gate_kind, GgmlQuantKind::Mxfp4);
        assert!(f0.up.is_none());
        assert_eq!(f0.down_bytes, l1_e0_d.as_slice());
        assert_eq!(f0.down_kind, GgmlQuantKind::Q6K);

        // Even after pool LRU eviction, `batch0` must keep its backing bytes alive until drop.
        let s1_still_alive = batch0.slice(1).ok_or("batch0 slice 1 dropped early")?;
        assert_eq!(s1_still_alive.gate_bytes, l0_e1_g.as_slice());
        assert_eq!(
            s1_still_alive.up,
            Some((l0_e1_u.as_slice(), GgmlQuantKind::Q4K))
        );
        assert_eq!(s1_still_alive.down_bytes, l0_e1_d.as_slice());
        drop(batch0);
        drop(batch1);

        assert!(provider.fetch_experts(99, &[0]).is_err());
        assert!(provider.fetch_experts(0, &[99]).is_err());
        Ok(())
    }
}
