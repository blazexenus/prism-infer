//! MoE and Dense MLP Safetensors/GGUF loading with native FP8/NVFP4/MXFP4 3D expert support
//! and alternating Dense/MoE layer dispatch via `arch.is_layer_moe(layer_idx)`.

use std::collections::HashMap;

use prism_hal::{GgmlQuantKind, HalDevice};
use prism_protocol::{PlacementTier, QuantizationMode};
use rayon::prelude::*;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::placement::solver::PlacementDecision;
use crate::loader::safetensors::{SafeDtype, SafeTensorsStore};
use crate::scheduler::expert_cache::ExpertKey;
use crate::scheduler::expert_cache::tiered::{GgufExpertDiskEntry, GgufTensorDiskSpan};
use crate::runtime::linear::LinearLayer;

use super::super::qwen4::load_fused_3d_experts;
use super::super::types::{
    DenseMlp, FusedExpertMlp, FusedSparseMoeMlp, Gemma4ParallelMoeMlp, GgufExpertMmapMeta,
    MlpBlock, NvmePagedMoeMeta, SparseMoeMlp,
};
use super::{load_linear_with_resident, opt_read_f32, read_norm_weight, should_eager_register_resident};

#[derive(Default)]
pub(super) struct NvmeGgufExpertCollector {
    pub(super) disk_entries: HashMap<ExpertKey, GgufExpertDiskEntry>,
    pub(super) mmap_entries: HashMap<ExpertKey, GgufExpertMmapMeta>,
}

pub(super) fn load_f32_linear(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let bias = opt_read_f32(store, &format!("{prefix}.bias"))?;
    let (shape, weights) = store.read_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    LinearLayer::from_f32(
        device,
        shape[0],
        shape[1],
        weights,
        bias,
        QuantizationMode::Float,
    )
}

fn load_dense_mlp(
    store: &SafeTensorsStore,
    device: &HalDevice,
    p: &str,
    quant: QuantizationMode,
) -> Result<MlpBlock, InferError> {
    let gu_weight_name = format!("{p}.mlp.gate_up_proj.weight");
    if !store.contains(&format!("{p}.mlp.gate_proj.weight")) && store.contains(&gu_weight_name) {
        let gu_shape = store.tensor_shape(&gu_weight_name)?;
        if gu_shape.len() != 2 || !gu_shape[0].is_multiple_of(2) {
            return Err(InferError::InvalidArtifact(format!(
                "expected even 2D weight for {gu_weight_name}, got {gu_shape:?}"
            )));
        }
        let inter = gu_shape[0] / 2;
        let in_dim = gu_shape[1];
        let half_elems = inter.checked_mul(in_dim).ok_or_else(|| {
            InferError::InvalidArtifact(format!(
                "gate_up_proj slice size overflow on '{gu_weight_name}'"
            ))
        })?;
        let (gate_b, up_b) = match opt_read_f32(store, &format!("{p}.mlp.gate_up_proj.bias"))? {
            Some(b) => {
                if b.len() != gu_shape[0] {
                    return Err(InferError::InvalidArtifact(format!(
                        "fused gate_up_proj bias len {} != expected {}",
                        b.len(),
                        gu_shape[0]
                    )));
                }
                (Some(b[..inter].to_vec()), Some(b[inter..].to_vec()))
            }
            None => (None, None),
        };
        let gate_proj = {
            let gate_w = store.read_f32_slice(&gu_weight_name, 0, half_elems)?;
            LinearLayer::from_f32(device, inter, in_dim, gate_w, gate_b, quant)?
        };
        let up_proj = {
            let up_w = store.read_f32_slice(&gu_weight_name, half_elems, half_elems)?;
            LinearLayer::from_f32(device, inter, in_dim, up_w, up_b, quant)?
        };
        let down_proj = load_linear_with_resident(store, device, &format!("{p}.mlp.down_proj"), quant, should_eager_register_resident(device))?;
        return Ok(MlpBlock::Dense(DenseMlp {
            gate_proj,
            up_proj,
            down_proj,
        }));
    }
    Ok(MlpBlock::Dense(DenseMlp {
        gate_proj: load_linear_with_resident(store, device, &format!("{p}.mlp.gate_proj"), quant, should_eager_register_resident(device))?,
        up_proj: load_linear_with_resident(store, device, &format!("{p}.mlp.up_proj"), quant, should_eager_register_resident(device))?,
        down_proj: load_linear_with_resident(store, device, &format!("{p}.mlp.down_proj"), quant, should_eager_register_resident(device))?,
    }))
}

fn load_optional_shared_expert(
    store: &SafeTensorsStore,
    device: &HalDevice,
    p: &str,
    quant: QuantizationMode,
) -> Result<Option<DenseMlp>, InferError> {
    let base = if store.contains(&format!("{p}.mlp.shared_expert.gate_proj.weight")) {
        format!("{p}.mlp.shared_expert")
    } else if store.contains(&format!("{p}.mlp.shared_experts.gate_proj.weight")) {
        format!("{p}.mlp.shared_experts")
    } else {
        return Ok(None);
    };
    Ok(Some(DenseMlp {
        gate_proj: load_linear_with_resident(store, device, &format!("{base}.gate_proj"), quant, should_eager_register_resident(device))?,
        up_proj: load_linear_with_resident(store, device, &format!("{base}.up_proj"), quant, should_eager_register_resident(device))?,
        down_proj: load_linear_with_resident(store, device, &format!("{base}.down_proj"), quant, should_eager_register_resident(device))?,
    }))
}

fn load_optional_shared_expert_gate(
    store: &SafeTensorsStore,
    device: &HalDevice,
    p: &str,
) -> Result<Option<LinearLayer>, InferError> {
    let prefix = if store.contains(&format!("{p}.mlp.shared_expert_gate.weight")) {
        format!("{p}.mlp.shared_expert_gate")
    } else if store.contains(&format!("{p}.mlp.shared_experts_gate.weight")) {
        format!("{p}.mlp.shared_experts_gate")
    } else {
        return Ok(None);
    };
    let weight_name = format!("{prefix}.weight");
    let bias = opt_read_f32(store, &format!("{prefix}.bias"))?;
    let (shape, weights) = store.read_f32(&weight_name)?;
    let (out_dim, in_dim) = match shape.as_slice() {
        [cols] => (1, *cols),
        [rows, cols] => (*rows, *cols),
        _ => {
            return Err(InferError::InvalidArtifact(format!(
                "expected 1D or 2D weight for {weight_name}, got {shape:?}"
            )));
        }
    };
    Ok(Some(LinearLayer::from_f32(
        device,
        out_dim,
        in_dim,
        weights,
        bias,
        QuantizationMode::Float,
    )?))
}

struct Expert3dSlice<'a> {
    tensor_name: &'a str,
    expert_idx: usize,
    out_dim: usize,
    logical_in_dim: usize,
    bias: Option<Vec<f32>>,
    quant: QuantizationMode,
}

fn load_3d_expert_linear_with_bias(
    store: &SafeTensorsStore,
    device: &HalDevice,
    spec: Expert3dSlice<'_>,
) -> Result<LinearLayer, InferError> {
    if let Some(view) = store.ggml_3d_expert_view(spec.tensor_name, spec.expert_idx) {
        return Ok(LinearLayer::from_ggml_view_with_resident(device, view, spec.bias, should_eager_register_resident(device)));
    }
    if let Some(view) = store.native_quant_3d_expert_view(spec.tensor_name, spec.expert_idx)? {
        return Ok(LinearLayer::from_native_quant_view(device, view, spec.bias));
    }
    let elems = spec.out_dim * spec.logical_in_dim;
    let w = store.read_f32_slice(spec.tensor_name, spec.expert_idx * elems, elems)?;
    LinearLayer::from_f32(
        device,
        spec.out_dim,
        spec.logical_in_dim,
        w,
        spec.bias,
        spec.quant,
    )
}

fn load_3d_expert_linear(
    store: &SafeTensorsStore,
    device: &HalDevice,
    tensor_name: &str,
    expert_idx: usize,
    out_dim: usize,
    logical_in_dim: usize,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    load_3d_expert_linear_with_bias(
        store,
        device,
        Expert3dSlice {
            tensor_name,
            expert_idx,
            out_dim,
            logical_in_dim,
            bias: None,
            quant,
        },
    )
}

fn logical_3d_dims(store: &SafeTensorsStore, name: &str) -> Result<(usize, usize, usize), InferError> {
    let meta = store
        .meta(name)
        .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
    if meta.shape.len() != 3 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 3D expert tensor for '{name}', got {:?}",
            meta.shape
        )));
    }
    let logical_in = if meta.dtype == SafeDtype::U8 {
        meta.shape[2].saturating_mul(2)
    } else {
        meta.shape[2]
    };
    Ok((meta.shape[0], meta.shape[1], logical_in))
}

fn load_fused_3d_experts_native_or_f32(
    store: &SafeTensorsStore,
    device: &HalDevice,
    gate_up_name: &str,
    down_name: &str,
    quant: QuantizationMode,
) -> Result<Vec<FusedExpertMlp>, InferError> {
    let has_native = store.ggml_3d_expert_view(gate_up_name, 0).is_some()
        || store.ggml_3d_expert_view(down_name, 0).is_some()
        || store.native_quant_3d_expert_view(gate_up_name, 0)?.is_some()
        || store.native_quant_3d_expert_view(down_name, 0)?.is_some();
    if !has_native {
        return load_fused_3d_experts(store, device, gate_up_name, down_name, quant);
    }
    let (num_experts, gu_out, gu_in) = logical_3d_dims(store, gate_up_name)?;
    let (dn_experts, dn_out, dn_in) = logical_3d_dims(store, down_name)?;
    if num_experts != dn_experts {
        return Err(InferError::InvalidArtifact(format!(
            "3D expert count mismatch: '{gate_up_name}' ({num_experts}) != '{down_name}' ({dn_experts})"
        )));
    }
    (0..num_experts)
        .into_par_iter()
        .map(|e| {
            Ok(FusedExpertMlp {
                gate_up_proj: load_3d_expert_linear(
                    store,
                    device,
                    gate_up_name,
                    e,
                    gu_out,
                    gu_in,
                    quant,
                )?,
                down_proj: load_3d_expert_linear(
                    store,
                    device,
                    down_name,
                    e,
                    dn_out,
                    dn_in,
                    quant,
                )?,
            })
        })
        .collect()
}

fn slice_expert_bias(all: &Option<Vec<f32>>, e: usize, dim: usize) -> Option<Vec<f32>> {
    let v = all.as_ref()?;
    let start = e.checked_mul(dim)?;
    let end = start.checked_add(dim)?;
    (end <= v.len()).then(|| v[start..end].to_vec())
}

fn try_collect_nvme_gguf_split_experts(
    store: &SafeTensorsStore,
    layer_idx: usize,
    p: &str,
    collector: &mut NvmeGgufExpertCollector,
) -> Result<Option<NvmePagedMoeMeta>, InferError> {
    if !store.is_gguf() {
        return Ok(None);
    }
    let layer_u16 = u16::try_from(layer_idx).map_err(|_| {
        InferError::InvalidArtifact(format!("layer_idx {layer_idx} exceeds u16::MAX"))
    })?;
    let gate_name = format!("{p}.mlp.experts.gate_proj");
    let up_name = format!("{p}.mlp.experts.up_proj");
    let down_name = format!("{p}.mlp.experts.down_proj");
    let (num_exp, inter_dim, in_dim) = logical_3d_dims(store, &gate_name)?;
    let (up_exp, up_inter, up_in) = logical_3d_dims(store, &up_name)?;
    let (dn_exp, dn_out, dn_in) = logical_3d_dims(store, &down_name)?;
    if num_exp != up_exp
        || num_exp != dn_exp
        || inter_dim != up_inter
        || in_dim != up_in
        || dn_in != inter_dim
    {
        return Err(InferError::InvalidArtifact(format!(
            "split 3D MoE shape mismatch at {p}"
        )));
    }
    if num_exp == 0 || num_exp > usize::from(u16::MAX) + 1 {
        return Ok(None);
    }

    let mut staged_disk: Vec<(ExpertKey, GgufExpertDiskEntry)> = Vec::with_capacity(num_exp);
    let mut staged_mmap: Vec<(ExpertKey, GgufExpertMmapMeta)> = Vec::with_capacity(num_exp);

    let gate_bias_all = opt_read_f32(store, &format!("{gate_name}.bias"))?;
    let up_bias_all = opt_read_f32(store, &format!("{up_name}.bias"))?;
    let down_bias_all = opt_read_f32(store, &format!("{down_name}.bias"))?;

    let mut sample_bytes = 0u64;
    let mut gate_kind: Option<GgmlQuantKind> = None;
    let mut up_kind: Option<GgmlQuantKind> = None;
    let mut down_kind: Option<GgmlQuantKind> = None;
    for e in 0..num_exp {
        let Some(gate_span) = store.gguf_expert_shard_span(&gate_name, e) else {
            return Ok(None);
        };
        let Some(up_span) = store.gguf_expert_shard_span(&up_name, e) else {
            return Ok(None);
        };
        let Some(down_span) = store.gguf_expert_shard_span(&down_name, e) else {
            return Ok(None);
        };
        if e == 0 {
            sample_bytes = (gate_span.byte_len as u64)
                .saturating_add(up_span.byte_len as u64)
                .saturating_add(down_span.byte_len as u64);
            gate_kind = Some(gate_span.quant_kind);
            up_kind = Some(up_span.quant_kind);
            down_kind = Some(down_span.quant_kind);
        }
        let expert_id = u16::try_from(e).map_err(|_| {
            InferError::InvalidArtifact(format!("expert index {e} exceeds u16::MAX"))
        })?;
        let key = ExpertKey {
            layer_idx: layer_u16,
            expert_id,
        };
        let entry = GgufExpertDiskEntry {
            gate: GgufTensorDiskSpan::from(gate_span),
            up: Some(GgufTensorDiskSpan::from(up_span)),
            down: GgufTensorDiskSpan::from(down_span),
            gate_bias: slice_expert_bias(&gate_bias_all, e, inter_dim),
            up_bias: slice_expert_bias(&up_bias_all, e, inter_dim),
            down_bias: slice_expert_bias(&down_bias_all, e, dn_out),
        };
        staged_mmap.push((
            key,
            GgufExpertMmapMeta {
                gate_tensor: gate_name.clone(),
                up_tensor: Some(up_name.clone()),
                down_tensor: down_name.clone(),
                entry: entry.clone(),
            },
        ));
        staged_disk.push((key, entry));
    }

    store.advise_dontneed_tensor(&gate_name);
    store.advise_dontneed_tensor(&up_name);
    store.advise_dontneed_tensor(&down_name);

    for (k, v) in staged_disk {
        collector.disk_entries.insert(k, v);
    }
    for (k, v) in staged_mmap {
        collector.mmap_entries.insert(k, v);
    }

    let (Some(gate_kind), Some(up_kind), Some(down_kind)) = (gate_kind, up_kind, down_kind) else {
        return Ok(None);
    };
    let gate_bias = gate_bias_all.filter(|b| b.len() >= num_exp.saturating_mul(inter_dim));
    let up_bias = up_bias_all.filter(|b| b.len() >= num_exp.saturating_mul(inter_dim));
    let down_bias = down_bias_all.filter(|b| b.len() >= num_exp.saturating_mul(dn_out));

    Ok(Some(NvmePagedMoeMeta {
        layer_idx: layer_u16,
        num_experts: num_exp,
        inter_dim,
        in_dim,
        out_dim: dn_out,
        sample_bytes,
        split_gate_up: true,
        gate_kind,
        up_kind: Some(up_kind),
        down_kind,
        interleaved_gate_up: false,
        gate_bias,
        up_bias,
        down_bias,
    }))
}

fn try_collect_nvme_gguf_fused_experts(
    store: &SafeTensorsStore,
    layer_idx: usize,
    gate_up_name: &str,
    down_name: &str,
    collector: &mut NvmeGgufExpertCollector,
) -> Result<Option<NvmePagedMoeMeta>, InferError> {
    if !store.is_gguf() {
        return Ok(None);
    }
    let layer_u16 = u16::try_from(layer_idx).map_err(|_| {
        InferError::InvalidArtifact(format!("layer_idx {layer_idx} exceeds u16::MAX"))
    })?;
    let (num_exp, gu_out, gu_in) = logical_3d_dims(store, gate_up_name)?;
    let (dn_exp, dn_out, _dn_in) = logical_3d_dims(store, down_name)?;
    if num_exp != dn_exp {
        return Err(InferError::InvalidArtifact(format!(
            "3D expert count mismatch: '{gate_up_name}' ({num_exp}) != '{down_name}' ({dn_exp})"
        )));
    }
    if num_exp == 0 || num_exp > usize::from(u16::MAX) + 1 || !gu_out.is_multiple_of(2) {
        return Ok(None);
    }

    let gate_up_bias_all = opt_read_f32(store, &format!("{gate_up_name}.bias"))?;
    let down_bias_all = opt_read_f32(store, &format!("{down_name}.bias"))?;

    let mut staged_disk: Vec<(ExpertKey, GgufExpertDiskEntry)> = Vec::with_capacity(num_exp);
    let mut staged_mmap: Vec<(ExpertKey, GgufExpertMmapMeta)> = Vec::with_capacity(num_exp);
    let mut sample_bytes = 0u64;
    let mut gate_kind: Option<GgmlQuantKind> = None;
    let mut down_kind: Option<GgmlQuantKind> = None;

    for e in 0..num_exp {
        let Some(gu_span) = store.gguf_expert_shard_span(gate_up_name, e) else {
            return Ok(None);
        };
        let Some(down_span) = store.gguf_expert_shard_span(down_name, e) else {
            return Ok(None);
        };
        if e == 0 {
            sample_bytes = (gu_span.byte_len as u64).saturating_add(down_span.byte_len as u64);
            gate_kind = Some(gu_span.quant_kind);
            down_kind = Some(down_span.quant_kind);
        }
        let expert_id = u16::try_from(e).map_err(|_| {
            InferError::InvalidArtifact(format!("expert index {e} exceeds u16::MAX"))
        })?;
        let key = ExpertKey {
            layer_idx: layer_u16,
            expert_id,
        };
        let entry = GgufExpertDiskEntry {
            gate: GgufTensorDiskSpan::from(gu_span),
            up: None,
            down: GgufTensorDiskSpan::from(down_span),
            gate_bias: slice_expert_bias(&gate_up_bias_all, e, gu_out),
            up_bias: None,
            down_bias: slice_expert_bias(&down_bias_all, e, dn_out),
        };
        staged_mmap.push((
            key,
            GgufExpertMmapMeta {
                gate_tensor: gate_up_name.to_owned(),
                up_tensor: None,
                down_tensor: down_name.to_owned(),
                entry: entry.clone(),
            },
        ));
        staged_disk.push((key, entry));
    }

    store.advise_dontneed_tensor(gate_up_name);
    store.advise_dontneed_tensor(down_name);

    for (k, v) in staged_disk {
        collector.disk_entries.insert(k, v);
    }
    for (k, v) in staged_mmap {
        collector.mmap_entries.insert(k, v);
    }

    let (Some(gate_kind), Some(down_kind)) = (gate_kind, down_kind) else {
        return Ok(None);
    };
    let inter_dim = gu_out / 2;
    let (fused_gate_bias, fused_up_bias) = if let Some(all) = gate_up_bias_all.as_ref()
        && all.len() >= num_exp.saturating_mul(gu_out)
    {
        let mut gb = Vec::with_capacity(num_exp * inter_dim);
        let mut ub = Vec::with_capacity(num_exp * inter_dim);
        for e in 0..num_exp {
            let base = e * gu_out;
            gb.extend_from_slice(&all[base..base + inter_dim]);
            ub.extend_from_slice(&all[base + inter_dim..base + gu_out]);
        }
        (Some(gb), Some(ub))
    } else {
        (None, None)
    };
    let down_bias = down_bias_all.filter(|b| b.len() >= num_exp.saturating_mul(dn_out));

    Ok(Some(NvmePagedMoeMeta {
        layer_idx: layer_u16,
        num_experts: num_exp,
        inter_dim,
        in_dim: gu_in,
        out_dim: dn_out,
        sample_bytes,
        split_gate_up: false,
        gate_kind,
        up_kind: None,
        down_kind,
        interleaved_gate_up: false,
        gate_bias: fused_gate_bias,
        up_bias: fused_up_bias,
        down_bias,
    }))
}

fn load_split_3d_experts(
    store: &SafeTensorsStore,
    device: &HalDevice,
    p: &str,
    quant: QuantizationMode,
) -> Result<Vec<DenseMlp>, InferError> {
    let gate_name = format!("{p}.mlp.experts.gate_proj");
    let up_name = format!("{p}.mlp.experts.up_proj");
    let down_name = format!("{p}.mlp.experts.down_proj");
    let (num_exp, inter_dim, in_dim) = logical_3d_dims(store, &gate_name)?;
    let (up_exp, up_inter, up_in) = logical_3d_dims(store, &up_name)?;
    let (dn_exp, dn_out, dn_in) = logical_3d_dims(store, &down_name)?;
    if num_exp != up_exp || num_exp != dn_exp || inter_dim != up_inter || in_dim != up_in {
        return Err(InferError::InvalidArtifact(format!(
            "split 3D MoE shape mismatch at {p}"
        )));
    }
    let gate_bias_all = opt_read_f32(store, &format!("{gate_name}.bias"))?;
    let up_bias_all = opt_read_f32(store, &format!("{up_name}.bias"))?;
    let down_bias_all = opt_read_f32(store, &format!("{down_name}.bias"))?;
    (0..num_exp)
        .into_par_iter()
        .map(|e| {
            Ok(DenseMlp {
                gate_proj: load_3d_expert_linear_with_bias(
                    store,
                    device,
                    Expert3dSlice {
                        tensor_name: &gate_name,
                        expert_idx: e,
                        out_dim: inter_dim,
                        logical_in_dim: in_dim,
                        bias: slice_expert_bias(&gate_bias_all, e, inter_dim),
                        quant,
                    },
                )?,
                up_proj: load_3d_expert_linear_with_bias(
                    store,
                    device,
                    Expert3dSlice {
                        tensor_name: &up_name,
                        expert_idx: e,
                        out_dim: inter_dim,
                        logical_in_dim: in_dim,
                        bias: slice_expert_bias(&up_bias_all, e, inter_dim),
                        quant,
                    },
                )?,
                down_proj: load_3d_expert_linear_with_bias(
                    store,
                    device,
                    Expert3dSlice {
                        tensor_name: &down_name,
                        expert_idx: e,
                        out_dim: dn_out,
                        logical_in_dim: dn_in,
                        bias: slice_expert_bias(&down_bias_all, e, dn_out),
                        quant,
                    },
                )?,
            })
        })
        .collect()
}

pub(super) struct LoadMlpCtx<'a> {
    pub(super) store: &'a SafeTensorsStore,
    pub(super) device: &'a HalDevice,
    pub(super) arch: &'a ModelArchConfig,
    pub(super) layer_idx: usize,
    pub(super) p: &'a str,
    pub(super) quant: QuantizationMode,
    pub(super) placement: &'a PlacementDecision,
}

pub(super) fn load_safetensors_mlp(
    ctx: LoadMlpCtx<'_>,
    nvme_collector: &mut NvmeGgufExpertCollector,
) -> Result<MlpBlock, InferError> {
    let LoadMlpCtx {
        store,
        device,
        arch,
        layer_idx,
        p,
        quant,
        placement,
    } = ctx;
    if !arch.is_layer_moe(layer_idx) {
        return load_dense_mlp(store, device, p, quant);
    }

    if arch.enable_moe_block && store.contains(&format!("{p}.experts.gate_up_proj")) {
        let unit = arch.unit_offset_rmsnorm;
        let dense = DenseMlp {
            gate_proj: load_linear_with_resident(store, device, &format!("{p}.mlp.gate_proj"), quant, should_eager_register_resident(device))?,
            up_proj: load_linear_with_resident(store, device, &format!("{p}.mlp.up_proj"), quant, should_eager_register_resident(device))?,
            down_proj: load_linear_with_resident(store, device, &format!("{p}.mlp.down_proj"), quant, should_eager_register_resident(device))?,
        };
        let post_ff_norm_1 = read_norm_weight(
            store,
            &format!("{p}.post_feedforward_layernorm_1.weight"),
            unit,
        )?;
        let pre_ff_norm_2 = read_norm_weight(
            store,
            &format!("{p}.pre_feedforward_layernorm_2.weight"),
            unit,
        )?;
        let post_ff_norm_2 = read_norm_weight(
            store,
            &format!("{p}.post_feedforward_layernorm_2.weight"),
            unit,
        )?;
        let router_proj = load_f32_linear(store, device, &format!("{p}.router.proj"))?;
        let (_, router_scale) = store.read_f32(&format!("{p}.router.scale"))?;
        let (_, per_expert_scale) = store.read_f32(&format!("{p}.router.per_expert_scale"))?;
        let experts = load_fused_3d_experts_native_or_f32(
            store,
            device,
            &format!("{p}.experts.gate_up_proj"),
            &format!("{p}.experts.down_proj"),
            quant,
        )?;
        let top_k = arch.num_experts_per_tok.clamp(1, experts.len());
        return Ok(MlpBlock::Gemma4ParallelMoe(Gemma4ParallelMoeMlp {
            dense,
            post_ff_norm_1,
            pre_ff_norm_2,
            post_ff_norm_2,
            router_proj,
            router_scale,
            per_expert_scale,
            experts,
            top_k,
        }));
    }

    if store.contains(&format!("{p}.mlp.experts.gate_up_proj")) {
        let router = load_f32_linear(store, device, &format!("{p}.mlp.gate"))?;
        let e_score_correction_bias =
            opt_read_f32(store, &format!("{p}.mlp.gate.e_score_correction_bias"))?;
        let gate_up_name = format!("{p}.mlp.experts.gate_up_proj");
        let down_name = format!("{p}.mlp.experts.down_proj");
        let shared_expert = load_optional_shared_expert(store, device, p, quant)?;
        let shared_expert_gate = load_optional_shared_expert_gate(store, device, p)?;
        if placement.tier == PlacementTier::DegradedNvme
            && let Some(paged) = try_collect_nvme_gguf_fused_experts(
                store,
                layer_idx,
                &gate_up_name,
                &down_name,
                nvme_collector,
            )?
        {
            let top_k = arch.num_experts_per_tok.clamp(1, paged.num_experts.max(1));
            return Ok(MlpBlock::FusedSparseMoe(FusedSparseMoeMlp {
                router,
                e_score_correction_bias,
                experts: Vec::new(),
                nvme_paged: Some(paged),
                shared_expert,
                shared_expert_gate,
                top_k,
                norm_topk_prob: arch.norm_topk_prob,
            }));
        }
        let experts = load_fused_3d_experts_native_or_f32(
            store,
            device,
            &gate_up_name,
            &down_name,
            quant,
        )?;
        let top_k = arch.num_experts_per_tok.clamp(1, experts.len().max(1));
        return Ok(MlpBlock::FusedSparseMoe(FusedSparseMoeMlp {
            router,
            e_score_correction_bias,
            experts,
            nvme_paged: None,
            shared_expert,
            shared_expert_gate,
            top_k,
            norm_topk_prob: arch.norm_topk_prob,
        }));
    }

    if store.contains(&format!("{p}.mlp.experts.gate_proj")) {
        let router = load_f32_linear(store, device, &format!("{p}.mlp.gate"))?;
        let e_score_correction_bias =
            opt_read_f32(store, &format!("{p}.mlp.gate.e_score_correction_bias"))?;
        let shared_expert = load_optional_shared_expert(store, device, p, quant)?;
        let shared_expert_gate = load_optional_shared_expert_gate(store, device, p)?;
        if placement.tier == PlacementTier::DegradedNvme
            && let Some(paged) =
                try_collect_nvme_gguf_split_experts(store, layer_idx, p, nvme_collector)?
        {
            let top_k = arch.num_experts_per_tok.clamp(1, paged.num_experts.max(1));
            return Ok(MlpBlock::SparseMoe(SparseMoeMlp {
                router,
                e_score_correction_bias,
                experts: Vec::new(),
                nvme_paged: Some(paged),
                shared_expert,
                shared_expert_gate,
                top_k,
                norm_topk_prob: arch.norm_topk_prob,
            }));
        }
        let experts = load_split_3d_experts(store, device, p, quant)?;
        let top_k = arch.num_experts_per_tok.clamp(1, experts.len().max(1));
        return Ok(MlpBlock::SparseMoe(SparseMoeMlp {
            router,
            e_score_correction_bias,
            experts,
            nvme_paged: None,
            shared_expert,
            shared_expert_gate,
            top_k,
            norm_topk_prob: arch.norm_topk_prob,
        }));
    }

    if store.contains(&format!("{p}.mlp.gate.weight")) {
        let router = load_f32_linear(store, device, &format!("{p}.mlp.gate"))?;
        let e_score_correction_bias =
            opt_read_f32(store, &format!("{p}.mlp.gate.e_score_correction_bias"))?;
        let mut experts = Vec::with_capacity(arch.num_experts);
        for e in 0..arch.num_experts {
            let ep = format!("{p}.mlp.experts.{e}");
            experts.push(DenseMlp {
                gate_proj: load_linear_with_resident(store, device, &format!("{ep}.gate_proj"), quant, should_eager_register_resident(device))?,
                up_proj: load_linear_with_resident(store, device, &format!("{ep}.up_proj"), quant, should_eager_register_resident(device))?,
                down_proj: load_linear_with_resident(store, device, &format!("{ep}.down_proj"), quant, should_eager_register_resident(device))?,
            });
        }
        let shared_expert = load_optional_shared_expert(store, device, p, quant)?;
        let shared_expert_gate = load_optional_shared_expert_gate(store, device, p)?;
        let top_k = arch.num_experts_per_tok.clamp(1, arch.num_experts.max(1));
        return Ok(MlpBlock::SparseMoe(SparseMoeMlp {
            router,
            e_score_correction_bias,
            experts,
            nvme_paged: None,
            shared_expert,
            shared_expert_gate,
            top_k,
            norm_topk_prob: arch.norm_topk_prob,
        }));
    }

    load_dense_mlp(store, device, p, quant)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::causal_lm::types::MlpBlock;
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::linear::LinearStorage;
    use crate::runtime::tokenizer::ChatMessageInput;

    fn write_mixed_native_quant_model(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        let cfg = r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 16,
            "hidden_size": 32,
            "intermediate_size": 32,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "scoring_func": "softmax"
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
                    "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, "d": 7,
                    " ": 8, "x": 9, "y": 10, "z": 11, "<think>": 12, "</think>": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let mut payload = Vec::<u8>::new();
        let mut entries = Vec::<String>::new();
        fn push_raw(
            payload: &mut Vec<u8>,
            entries: &mut Vec<String>,
            name: &str,
            dtype: &str,
            shape: &[usize],
            bytes: &[u8],
        ) {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{shape_str}],"data_offsets":[{start},{end}]}}"#
            ));
        }
        fn push_f32(
            payload: &mut Vec<u8>,
            entries: &mut Vec<String>,
            name: &str,
            shape: &[usize],
            vals: &[f32],
        ) {
            let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            push_raw(payload, entries, name, "F32", shape, &bytes);
        }

        let embed: Vec<f32> = (0..16)
            .flat_map(|r| {
                (0..32).map(move |c| {
                    (((r * 19 + c * 7 + ((r * c) % 5) + 3) % 29) as f32 - 14.0) * 0.025
                })
            })
            .collect();
        push_f32(&mut payload, &mut entries, "model.embed_tokens.weight", &[16, 32], &embed);
        let ones32 = [1.0f32; 32];
        push_f32(&mut payload, &mut entries, "model.norm.weight", &[32], &ones32);
        push_f32(&mut payload, &mut entries, "model.layers.0.input_layernorm.weight", &[32], &ones32);
        push_f32(&mut payload, &mut entries, "model.layers.0.post_attention_layernorm.weight", &[32], &ones32);
        let gate_w: Vec<f32> = (0..2 * 32)
            .map(|i| (((i * 7 + 1) % 11) as f32 - 5.0) * 0.02)
            .collect();
        push_f32(&mut payload, &mut entries, "model.layers.0.mlp.gate.weight", &[2, 32], &gate_w);

        // Attention projections in native FP8 E4M3 with UE8M0 group=32 scales
        let fp8_codes = [0x38u8, 0x3cu8, 0x40, 0xb8, 0xbc, 0x34, 0xb4];
        for (p_idx, (proj, rows, cols)) in [
            ("q_proj", 32usize, 32usize),
            ("k_proj", 16, 32),
            ("v_proj", 16, 32),
            ("o_proj", 32, 32),
        ]
        .into_iter()
        .enumerate()
        {
            let w_bytes: Vec<u8> = (0..rows * cols)
                .map(|i| fp8_codes[(i * 3 + p_idx * 5) % fp8_codes.len()])
                .collect();
            let s_bytes: Vec<u8> = (0..rows)
                .map(|r| 125u8 + ((r + p_idx) % 3) as u8) // 0.25, 0.5, 1.0
                .collect();
            push_raw(
                &mut payload,
                &mut entries,
                &format!("model.layers.0.self_attn.{proj}.weight"),
                "F8_E4M3",
                &[rows, cols],
                &w_bytes,
            );
            push_raw(
                &mut payload,
                &mut entries,
                &format!("model.layers.0.self_attn.{proj}.weight_scale_inv"),
                "F8_E8M0",
                &[rows, 1],
                &s_bytes,
            );
        }

        // 3D fused experts in native NVFP4 E2M1 (packed U8) with F32 group=32 scales
        let nvfp4_pairs = [0x21u8, 0x93, 0x1a, 0x4b, 0x32, 0x84];
        let gu_bytes: Vec<u8> = (0..2 * 64 * 16)
            .map(|i| nvfp4_pairs[(i * 5 + 1) % nvfp4_pairs.len()])
            .collect();
        let gu_scales: Vec<f32> = (0..2 * 64)
            .map(|i| 0.125 * ((i % 4) + 1) as f32)
            .collect();
        push_raw(
            &mut payload,
            &mut entries,
            "model.layers.0.mlp.experts.gate_up_proj",
            "U8",
            &[2, 64, 16],
            &gu_bytes,
        );
        push_f32(
            &mut payload,
            &mut entries,
            "model.layers.0.mlp.experts.gate_up_proj_scale",
            &[2, 64, 1],
            &gu_scales,
        );
        let dn_bytes: Vec<u8> = (0..2 * 32 * 16)
            .map(|i| nvfp4_pairs[(i * 3 + 2) % nvfp4_pairs.len()])
            .collect();
        let dn_scales: Vec<f32> = (0..2 * 32)
            .map(|i| 0.125 * (((i + 1) % 4) + 1) as f32)
            .collect();
        push_raw(
            &mut payload,
            &mut entries,
            "model.layers.0.mlp.experts.down_proj",
            "U8",
            &[2, 32, 16],
            &dn_bytes,
        );
        push_f32(
            &mut payload,
            &mut entries,
            "model.layers.0.mlp.experts.down_proj_scale",
            &[2, 32, 1],
            &dn_scales,
        );

        let header = format!("{{{}}}", entries.join(","));
        let mut f = File::create(dir.join("model.safetensors"))?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        f.write_all(&payload)?;
        Ok(())
    }

    #[test]
    fn loads_native_fp8_2d_and_nvfp4_3d_experts_directly_and_matches_cpu_and_metal()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        write_mixed_native_quant_model(tmp.path())?;
        let arch = ModelArchConfig::from_model_dir(tmp.path())?;

        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cpu_model = CausalLmModel::load_with_quant(
            &cpu_dev,
            "native-quant-cpu".to_owned(),
            tmp.path(),
            None,
            arch.clone(),
            QuantizationMode::Auto,
        )?;
        match &cpu_model.layers[0].attn {
            crate::runtime::causal_lm::types::LayerAttention::FullAttn(a) => {
                assert!(matches!(a.q_proj.storage, LinearStorage::Fp8 { .. }));
                let k_proj = a.k_proj.as_ref().ok_or("missing k_proj")?;
                assert!(matches!(k_proj.storage, LinearStorage::Fp8 { .. }));
            }
            _ => return Err("expected FullAttn".into()),
        }
        match &cpu_model.layers[0].mlp {
            MlpBlock::FusedSparseMoe(moe) => {
                assert!(matches!(
                    moe.experts[0].gate_up_proj.storage,
                    LinearStorage::Nvfp4 { .. }
                ));
                assert!(matches!(
                    moe.experts[0].down_proj.storage,
                    LinearStorage::Nvfp4 { .. }
                ));
            }
            _ => return Err("expected FusedSparseMoe".into()),
        }

        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let auto_model = CausalLmModel::load_with_quant(
            &auto_dev,
            "native-quant-auto".to_owned(),
            tmp.path(),
            None,
            arch,
            QuantizationMode::Auto,
        )?;
        if auto_dev.backend() == AccelBackend::Metal {
            assert!(
                auto_model.metal_graph.is_some(),
                "Native FP8 + NVFP4 3D MoE checkpoint must build MetalCausalGraph"
            );
        }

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
        let cpu_out = cpu_model.generate_chat(&cpu_dev, &radix, &req, |_| {})?;
        let auto_out = auto_model.generate_chat(&auto_dev, &radix, &req, |_| {})?;
        assert_eq!(cpu_out.text, auto_out.text);
        Ok(())
    }

    #[test]
    fn fused_dense_gate_up_proj_streaming_matches_full_tensor_slice_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let st_path = tmp.path().join("dense_gu.safetensors");
        let inter = 32usize;
        let in_dim = 32usize;
        let gu_vals: Vec<f32> = (0..(2 * inter) * in_dim)
            .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.03125)
            .collect();
        let gu_bias: Vec<f32> = (0..2 * inter)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.0625)
            .collect();
        let down_vals: Vec<f32> = (0..in_dim * inter)
            .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.015625)
            .collect();

        let write_map = |path: &std::path::Path,
                         tensors: &[(&str, &[usize], &[f32])]|
         -> Result<(), Box<dyn std::error::Error>> {
            let mut payload = Vec::new();
            let mut entries = Vec::new();
            for &(name, shape, vals) in tensors {
                let start = payload.len();
                for &v in vals {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                let end = payload.len();
                let shape_str = shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                entries.push(format!(
                    r#""{name}":{{"dtype":"F32","shape":[{shape_str}],"data_offsets":[{start},{end}]}}"#
                ));
            }
            let header = format!("{{{}}}", entries.join(","));
            let mut f = File::create(path)?;
            f.write_all(&(header.len() as u64).to_le_bytes())?;
            f.write_all(header.as_bytes())?;
            f.write_all(&payload)?;
            Ok(())
        };

        write_map(
            &st_path,
            &[
                ("model.layers.0.mlp.gate_up_proj.weight", &[2 * inter, in_dim], &gu_vals),
                ("model.layers.0.mlp.gate_up_proj.bias", &[2 * inter], &gu_bias),
                ("model.layers.0.mlp.down_proj.weight", &[in_dim, inter], &down_vals),
            ],
        )?;

        let store = crate::loader::safetensors::SafeTensorsStore::open_file(&st_path)?;
        let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let (_, full_w) = store.read_f32("model.layers.0.mlp.gate_up_proj.weight")?;
        let (_, full_b) = store.read_f32("model.layers.0.mlp.gate_up_proj.bias")?;

        for quant in [QuantizationMode::Float, QuantizationMode::W8HadamardAuto] {
            let MlpBlock::Dense(mlp) =
                super::load_dense_mlp(&store, &device, "model.layers.0", quant)?
            else {
                return Err("expected Dense MlpBlock".into());
            };
            let exp_gate = crate::runtime::linear::LinearLayer::from_f32(
                &device,
                inter,
                in_dim,
                full_w[..inter * in_dim].to_vec(),
                Some(full_b[..inter].to_vec()),
                quant,
            )?;
            let exp_up = crate::runtime::linear::LinearLayer::from_f32(
                &device,
                inter,
                in_dim,
                full_w[inter * in_dim..].to_vec(),
                Some(full_b[inter..].to_vec()),
                quant,
            )?;

            assert_eq!(
                mlp.gate_proj.bias.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
                exp_gate.bias.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
            );
            assert_eq!(
                mlp.up_proj.bias.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
                exp_up.bias.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
            );

            match (&mlp.gate_proj.storage, &exp_gate.storage) {
                (LinearStorage::F32 { weights: aw, .. }, LinearStorage::F32 { weights: ew, .. }) => {
                    assert_eq!(
                        aw.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ew.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
                (
                    LinearStorage::W8Hadamard { mat: am, .. },
                    LinearStorage::W8Hadamard { mat: em, .. },
                ) => {
                    assert_eq!(am.weights_q8, em.weights_q8);
                    assert_eq!(
                        am.scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        em.scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
                other => return Err(format!("unexpected gate_proj storage pair: {other:?}").into()),
            }
            match (&mlp.up_proj.storage, &exp_up.storage) {
                (LinearStorage::F32 { weights: aw, .. }, LinearStorage::F32 { weights: ew, .. }) => {
                    assert_eq!(
                        aw.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ew.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
                (
                    LinearStorage::W8Hadamard { mat: am, .. },
                    LinearStorage::W8Hadamard { mat: em, .. },
                ) => {
                    assert_eq!(am.weights_q8, em.weights_q8);
                    assert_eq!(
                        am.scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        em.scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
                other => return Err(format!("unexpected up_proj storage pair: {other:?}").into()),
            }
        }

        // Validation guard: odd out_dim fails cleanly
        let bad_path = tmp.path().join("bad_gu.safetensors");
        let odd_vals = vec![0.0f32; 3 * in_dim];
        write_map(
            &bad_path,
            &[("model.layers.0.mlp.gate_up_proj.weight", &[3, in_dim], &odd_vals)],
        )?;
        let bad_store = crate::loader::safetensors::SafeTensorsStore::open_file(&bad_path)?;
        let err = super::load_dense_mlp(&bad_store, &device, "model.layers.0", QuantizationMode::Float);
        assert!(matches!(err, Err(crate::error::InferError::InvalidArtifact(_))));

        Ok(())
    }
}
