//! Tiered/NVMe paged MoE Expert Union resolution and batched row evaluation helpers.

use std::collections::BTreeMap;

use prism_hal::{HalDevice, gemv_ggml_raw};

use crate::error::InferError;
use crate::runtime::linear::LinearLayer;
use crate::scheduler::expert_cache::ExpertKey;
use crate::scheduler::expert_cache::tiered::CachedGgufExpert;

use super::super::ops::safe_sigmoid;
use super::super::types::{
    DecodeScratch, DenseMlp, FusedSparseMoeMlp, NvmeExpertPager, SparseMoeMlp,
};
use super::{
    DenseBatchArgs, MlpBatchCfg, MoeBatchCtx, apply_mlp_act_dispatch, deduplicate_expert_union,
    filter_hot_experts, forward_dense_expert_single, forward_dense_mlp_batch,
    forward_fused_expert_single, resolve_expert_union_tiered, select_moe_experts,
};

fn add_opt_bias(y: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (yv, &bv) in y.iter_mut().zip(b.iter()) {
            *yv += bv;
        }
    }
}

fn forward_cached_gguf_expert_row(
    device: &HalDevice,
    expert: &CachedGgufExpert,
    cfg: MlpBatchCfg<'_>,
    x_row: &[f32],
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let inter = if let Some(up_kind) = expert.up_kind {
        let inter = expert.gate_out_dim;
        gemv_ggml_raw(
            expert.gate_kind,
            inter,
            expert.gate_in_dim,
            expert.gate_slice(),
            x_row,
            &mut scratch.gate[..inter],
        )?;
        add_opt_bias(&mut scratch.gate[..inter], expert.gate_bias.as_deref());
        gemv_ggml_raw(
            up_kind,
            expert.up_out_dim,
            expert.up_in_dim,
            expert.up_slice(),
            x_row,
            &mut scratch.up[..inter],
        )?;
        add_opt_bias(&mut scratch.up[..inter], expert.up_bias.as_deref());
        apply_mlp_act_dispatch(
            device,
            cfg.is_geglu,
            cfg.swiglu_limit,
            cfg.is_gpt_oss,
            &scratch.gate[..inter],
            &scratch.up[..inter],
            &mut scratch.act[..inter],
        )?;
        inter
    } else {
        let gu_dim = expert.gate_out_dim;
        let inter = gu_dim / 2;
        gemv_ggml_raw(
            expert.gate_kind,
            gu_dim,
            expert.gate_in_dim,
            expert.gate_slice(),
            x_row,
            &mut scratch.gate_up[..gu_dim],
        )?;
        add_opt_bias(&mut scratch.gate_up[..gu_dim], expert.gate_bias.as_deref());
        apply_mlp_act_dispatch(
            device,
            cfg.is_geglu,
            cfg.swiglu_limit,
            cfg.is_gpt_oss,
            &scratch.gate_up[..inter],
            &scratch.gate_up[inter..gu_dim],
            &mut scratch.act[..inter],
        )?;
        inter
    };
    gemv_ggml_raw(
        expert.down_kind,
        expert.down_out_dim,
        expert.down_in_dim,
        expert.down_slice(),
        &scratch.act[..inter],
        &mut scratch.down[..expert.down_out_dim],
    )?;
    add_opt_bias(
        &mut scratch.down[..expert.down_out_dim],
        expert.down_bias.as_deref(),
    );
    Ok(())
}

fn resolve_paged_moe_union(
    nvme_pager: Option<&NvmeExpertPager>,
    layer_idx: u16,
    routed_per_token: &[Vec<u16>],
    batch_tokens: usize,
) -> Result<(BTreeMap<u16, CachedGgufExpert>, u64), InferError> {
    let pager = nvme_pager.ok_or_else(|| {
        InferError::InvalidRequest(format!(
            "layer {layer_idx} has NVMe-paged MoE experts but model NvmeExpertPager is missing"
        ))
    })?;
    let preview = deduplicate_expert_union(layer_idx, routed_per_token);
    if preview.union_expert_ids.is_empty() {
        return Ok((BTreeMap::new(), 0));
    }

    let mut experts = BTreeMap::new();
    if pager.mmap_fallback.is_some() {
        let loaded = pager.resolve_layer_experts(layer_idx, &preview.union_expert_ids)?;
        for (&eid, exp) in preview.union_expert_ids.iter().zip(loaded) {
            experts.insert(eid, exp);
        }
        let mut pool = pager.pool.lock().map_err(|_| {
            InferError::InvalidRequest("nvme expert pool lock poisoned".to_owned())
        })?;
        let (step, report) =
            resolve_expert_union_tiered(&mut pool, layer_idx, routed_per_token, batch_tokens, 1)?;
        pool.release_step_pins(step.pin_handle);
        return Ok((experts, report.cold_read_bytes_saved));
    }

    let (report, missing) = {
        let mut pool = pager.pool.lock().map_err(|_| {
            InferError::InvalidRequest("nvme expert pool lock poisoned".to_owned())
        })?;
        let (step, report) =
            resolve_expert_union_tiered(&mut pool, layer_idx, routed_per_token, batch_tokens, 1)?;
        pool.release_step_pins(step.pin_handle);
        let mut missing = Vec::new();
        for &eid in &report.batch.union_expert_ids {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            if let Some(cached) = pool.get_cached_gguf_expert(key) {
                experts.insert(eid, cached);
            } else {
                missing.push(eid);
            }
        }
        (report, missing)
    };
    if !missing.is_empty() {
        let fallback_loaded = pager.resolve_layer_experts(layer_idx, &missing)?;
        for (eid, exp) in missing.into_iter().zip(fallback_loaded) {
            experts.insert(eid, exp);
        }
    }
    Ok((experts, report.cold_read_bytes_saved))
}

fn lookup_ram_cached_paged_experts(
    nvme_pager: Option<&NvmeExpertPager>,
    layer_idx: u16,
    selected: &[(usize, f32)],
    norm_topk_prob: bool,
    routed_scale: f32,
) -> Result<Vec<(CachedGgufExpert, f32)>, InferError> {
    let Some(pager) = nvme_pager else {
        return Ok(Vec::new());
    };
    let mut pool = pager.pool.lock().map_err(|_| {
        InferError::InvalidRequest("nvme expert pool lock poisoned".to_owned())
    })?;
    let mut hits: Vec<(CachedGgufExpert, f32)> = Vec::new();
    for &(eid, w) in selected {
        let key = ExpertKey {
            layer_idx,
            expert_id: eid as u16,
        };
        if let Some(cached) = pool.get_cached_gguf_expert(key) {
            hits.push((cached, w));
        }
    }
    if norm_topk_prob && !hits.is_empty() {
        let sum: f32 = hits.iter().map(|(_, w)| *w).sum::<f32>().max(1e-8);
        let eff_scale = if routed_scale.is_finite() && routed_scale > 0.0 {
            routed_scale
        } else {
            1.0
        };
        for (_, w) in &mut hits {
            *w = (*w / sum) * eff_scale;
        }
    }
    Ok(hits)
}

fn add_shared_expert_batch(
    device: &HalDevice,
    shared: Option<&DenseMlp>,
    shared_gate: Option<&LinearLayer>,
    ctx: MoeBatchCtx<'_>,
    out: &mut [f32],
) -> Result<(), InferError> {
    let Some(shared) = shared else {
        return Ok(());
    };
    let mut sh_out = vec![0.0f32; ctx.seq * ctx.h];
    forward_dense_mlp_batch(
        device,
        DenseBatchArgs {
            seq: ctx.seq,
            gemm_crossover: ctx.gemm_crossover,
            is_geglu: ctx.cfg.is_geglu,
            swiglu_limit: ctx.cfg.swiglu_limit,
            is_gpt_oss: ctx.cfg.is_gpt_oss,
        },
        shared,
        ctx.norm_x,
        &mut sh_out,
    )?;
    let mut gate_scales = vec![1.0f32; ctx.seq];
    if let Some(sg) = shared_gate {
        sg.forward_batch_with_crossover(
            device,
            ctx.seq,
            ctx.gemm_crossover,
            ctx.norm_x,
            &mut gate_scales,
        )?;
        for g in &mut gate_scales {
            *g = safe_sigmoid(*g);
        }
    }
    for s in 0..ctx.seq {
        let gs = gate_scales[s];
        let dst = &mut out[s * ctx.h..(s + 1) * ctx.h];
        let src = &sh_out[s * ctx.h..(s + 1) * ctx.h];
        for i in 0..ctx.h {
            dst[i] += gs * src[i];
        }
    }
    Ok(())
}

struct PagedMoeBatchPlan {
    layer_idx: u16,
    norm_topk_prob: bool,
    selected_per_tok: Vec<Vec<(usize, f32)>>,
    routed_ids: Vec<Vec<u16>>,
}

fn forward_paged_moe_batch_rows(
    device: &HalDevice,
    plan: PagedMoeBatchPlan,
    ctx: MoeBatchCtx<'_>,
    scratch: &mut DecodeScratch,
    out: &mut [f32],
    cold_bytes_saved: Option<&mut u64>,
) -> Result<(), InferError> {
    let MoeBatchCtx {
        seq,
        h,
        norm_x,
        nvme_pager,
        cfg,
        ..
    } = ctx;
    let PagedMoeBatchPlan {
        layer_idx,
        norm_topk_prob,
        selected_per_tok,
        routed_ids,
    } = plan;
    if cfg.hot_filter.is_some() {
        for (s, selected) in selected_per_tok.iter().enumerate() {
            let x_row = &norm_x[s * h..(s + 1) * h];
            let out_row = &mut out[s * h..(s + 1) * h];
            let cached = lookup_ram_cached_paged_experts(
                nvme_pager,
                layer_idx,
                selected,
                norm_topk_prob,
                cfg.routed_scale,
            )?;
            for (expert, weight) in cached {
                forward_cached_gguf_expert_row(device, &expert, cfg, x_row, scratch)?;
                for (dst, &sv) in out_row.iter_mut().zip(scratch.down.iter()).take(h) {
                    *dst += weight * sv;
                }
            }
        }
        return Ok(());
    }
    let (resolved_map, saved) = resolve_paged_moe_union(nvme_pager, layer_idx, &routed_ids, seq)?;
    if let Some(acc_saved) = cold_bytes_saved {
        *acc_saved = acc_saved.saturating_add(saved);
    }
    for (s, selected) in selected_per_tok.into_iter().enumerate() {
        let x_row = &norm_x[s * h..(s + 1) * h];
        let out_row = &mut out[s * h..(s + 1) * h];
        for (exp_idx, weight) in selected {
            let eid = exp_idx as u16;
            let expert = resolved_map.get(&eid).ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "missing paged expert ({layer_idx}, {eid}) in union map"
                ))
            })?;
            forward_cached_gguf_expert_row(device, expert, cfg, x_row, scratch)?;
            for (dst, &sv) in out_row.iter_mut().zip(scratch.down.iter()).take(h) {
                *dst += weight * sv;
            }
        }
    }
    Ok(())
}

struct BatchRouteCfg<'a> {
    router: &'a LinearLayer,
    bias: Option<&'a [f32]>,
    n_exp: usize,
    top_k: usize,
    norm_topk_prob: bool,
}

struct BatchMoeRoutes {
    selected_per_tok: Vec<Vec<(usize, f32)>>,
    routed_ids: Vec<Vec<u16>>,
}

fn select_batch_moe_routes(
    device: &HalDevice,
    route_cfg: BatchRouteCfg<'_>,
    ctx: MoeBatchCtx<'_>,
    mut routed_log: Option<&mut Vec<Vec<u16>>>,
) -> Result<BatchMoeRoutes, InferError> {
    let BatchRouteCfg {
        router,
        bias,
        n_exp,
        top_k,
        norm_topk_prob,
    } = route_cfg;
    let mut router_logits = vec![0.0f32; ctx.seq * n_exp];
    router.forward_batch_with_crossover(
        device,
        ctx.seq,
        ctx.gemm_crossover,
        ctx.norm_x,
        &mut router_logits,
    )?;
    let mut selected_per_tok = Vec::with_capacity(ctx.seq);
    let mut routed_ids = Vec::with_capacity(ctx.seq);
    for s in 0..ctx.seq {
        let selected = select_moe_experts(
            device,
            ctx.cfg.routing_kind,
            bias,
            top_k,
            norm_topk_prob,
            ctx.cfg.routed_scale,
            &router_logits[s * n_exp..(s + 1) * n_exp],
        )?;
        let ids: Vec<u16> = selected.iter().map(|&(e, _)| e as u16).collect();
        if let Some(log) = routed_log.as_deref_mut() {
            log.push(ids.clone());
        }
        routed_ids.push(ids);
        selected_per_tok.push(selected);
    }
    Ok(BatchMoeRoutes {
        selected_per_tok,
        routed_ids,
    })
}

pub(super) fn forward_sparse_moe_batch(
    device: &HalDevice,
    moe: &SparseMoeMlp,
    ctx: MoeBatchCtx<'_>,
    scratch: &mut DecodeScratch,
    out: &mut [f32],
    routed_log: Option<&mut Vec<Vec<u16>>>,
    cold_bytes_saved: Option<&mut u64>,
) -> Result<(), InferError> {
    let n_exp = moe
        .nvme_paged
        .as_ref()
        .map_or(moe.experts.len(), |p| p.num_experts);
    let BatchMoeRoutes {
        selected_per_tok,
        routed_ids,
    } = select_batch_moe_routes(
        device,
        BatchRouteCfg {
            router: &moe.router,
            bias: moe.e_score_correction_bias.as_deref(),
            n_exp,
            top_k: moe.top_k,
            norm_topk_prob: moe.norm_topk_prob,
        },
        ctx,
        routed_log,
    )?;
    out.fill(0.0);

    if let Some(paged) = &moe.nvme_paged {
        forward_paged_moe_batch_rows(
            device,
            PagedMoeBatchPlan {
                layer_idx: paged.layer_idx,
                norm_topk_prob: moe.norm_topk_prob,
                selected_per_tok,
                routed_ids,
            },
            ctx,
            scratch,
            out,
            cold_bytes_saved,
        )?;
    } else {
        for (s, selected) in selected_per_tok.into_iter().enumerate() {
            let active = filter_hot_experts(
                ctx.layer_idx,
                selected,
                ctx.cfg.hot_filter,
                moe.norm_topk_prob,
                ctx.cfg.routed_scale,
            );
            let x_row = &ctx.norm_x[s * ctx.h..(s + 1) * ctx.h];
            let out_row = &mut out[s * ctx.h..(s + 1) * ctx.h];
            for (exp_idx, weight) in active {
                forward_dense_expert_single(
                    device,
                    &moe.experts[exp_idx],
                    ctx.cfg.is_geglu,
                    ctx.cfg.swiglu_limit,
                    ctx.cfg.is_gpt_oss,
                    x_row,
                    scratch,
                )?;
                for (dst, &sv) in out_row.iter_mut().zip(scratch.down.iter()).take(ctx.h) {
                    *dst += weight * sv;
                }
            }
        }
    }

    add_shared_expert_batch(
        device,
        moe.shared_expert.as_ref(),
        moe.shared_expert_gate.as_ref(),
        ctx,
        out,
    )
}

pub(super) fn forward_fused_sparse_moe_batch(
    device: &HalDevice,
    moe: &FusedSparseMoeMlp,
    ctx: MoeBatchCtx<'_>,
    scratch: &mut DecodeScratch,
    out: &mut [f32],
    routed_log: Option<&mut Vec<Vec<u16>>>,
    cold_bytes_saved: Option<&mut u64>,
) -> Result<(), InferError> {
    let n_exp = moe
        .nvme_paged
        .as_ref()
        .map_or(moe.experts.len(), |p| p.num_experts);
    let BatchMoeRoutes {
        selected_per_tok,
        routed_ids,
    } = select_batch_moe_routes(
        device,
        BatchRouteCfg {
            router: &moe.router,
            bias: moe.e_score_correction_bias.as_deref(),
            n_exp,
            top_k: moe.top_k,
            norm_topk_prob: moe.norm_topk_prob,
        },
        ctx,
        routed_log,
    )?;
    out.fill(0.0);

    if let Some(paged) = &moe.nvme_paged {
        forward_paged_moe_batch_rows(
            device,
            PagedMoeBatchPlan {
                layer_idx: paged.layer_idx,
                norm_topk_prob: moe.norm_topk_prob,
                selected_per_tok,
                routed_ids,
            },
            ctx,
            scratch,
            out,
            cold_bytes_saved,
        )?;
    } else {
        for (s, selected) in selected_per_tok.into_iter().enumerate() {
            let active = filter_hot_experts(
                ctx.layer_idx,
                selected,
                ctx.cfg.hot_filter,
                moe.norm_topk_prob,
                ctx.cfg.routed_scale,
            );
            let x_row = &ctx.norm_x[s * ctx.h..(s + 1) * ctx.h];
            let out_row = &mut out[s * ctx.h..(s + 1) * ctx.h];
            for (exp_idx, weight) in active {
                forward_fused_expert_single(
                    device,
                    &moe.experts[exp_idx],
                    ctx.cfg.is_geglu,
                    ctx.cfg.swiglu_limit,
                    ctx.cfg.is_gpt_oss,
                    x_row,
                    scratch,
                )?;
                for (dst, &sv) in out_row.iter_mut().zip(scratch.down.iter()).take(ctx.h) {
                    *dst += weight * sv;
                }
            }
        }
    }

    add_shared_expert_batch(
        device,
        moe.shared_expert.as_ref(),
        moe.shared_expert_gate.as_ref(),
        ctx,
        out,
    )
}
