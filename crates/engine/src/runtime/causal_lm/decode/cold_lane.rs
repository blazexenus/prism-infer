//! Cold MoE expert dispatch lane selection (`HostStageZeroCopy`, `CpuSimdNumaInPlace`,
//! `CeDmaLayerMajorBatch`) and per-step `PlacementDecision` telemetry calibration.

use prism_hal::{GgmlQuantKind, HalDevice, gemv_ggml_raw};

use crate::error::InferError;
use crate::scheduler::expert_cache::ExpertKey;
use crate::scheduler::expert_cache::tiered::{CachedGgufExpert, ColdExpertDispatchLane};
use crate::scheduler::telemetry::global_telemetry;

use super::super::CausalLmModel;
use super::super::types::NvmeExpertPager;

pub(super) struct ResolvedPagedStep {
    pub(super) experts: Vec<CachedGgufExpert>,
    pub(super) cold_lane: ColdExpertDispatchLane,
}

pub(super) struct GgmlProjArgs<'a> {
    pub(super) kind: GgmlQuantKind,
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
    pub(super) raw_weights: &'a [u8],
}

pub(super) fn resolve_paged_experts_with_lane(
    pager: Option<&NvmeExpertPager>,
    layer_idx: u16,
    selected: &[(usize, f32)],
) -> Result<ResolvedPagedStep, InferError> {
    let pager = pager.ok_or_else(|| {
        InferError::InvalidRequest(format!(
            "layer {layer_idx} has NVMe-paged MoE experts but model NvmeExpertPager is missing"
        ))
    })?;
    let expert_ids: Vec<u16> = selected
        .iter()
        .map(|&(exp_idx, _)| {
            u16::try_from(exp_idx).map_err(|_| {
                InferError::InvalidArtifact(format!("expert index {exp_idx} exceeds u16::MAX"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let (stats_before, cold_lane) = {
        let pool = pager.pool.lock().map_err(|_| {
            InferError::InvalidRequest("nvme expert pool lock poisoned".to_owned())
        })?;
        let stats = pool.snapshot_stats();
        let all_in_ram = !expert_ids.is_empty()
            && expert_ids.iter().all(|&eid| {
                pool.ram_contains(ExpertKey {
                    layer_idx,
                    expert_id: eid,
                })
            });
        let vram_miss_count = expert_ids
            .iter()
            .filter(|&&eid| {
                !pool.vram_pool().contains(ExpertKey {
                    layer_idx,
                    expert_id: eid,
                })
            })
            .count();
        let lane = pool.route_cold_lane(vram_miss_count, 1, all_in_ram, false);
        (stats, lane)
    };

    let experts = pager.resolve_layer_experts(layer_idx, &expert_ids)?;

    if let Ok(pool) = pager.pool.lock() {
        let stats_after = pool.snapshot_stats();
        let hits_before = stats_before.tier1_hits.saturating_add(stats_before.tier2_hits);
        let hits_after = stats_after.tier1_hits.saturating_add(stats_after.tier2_hits);
        let delta_hits = hits_after.saturating_sub(hits_before);
        let delta_misses = stats_after
            .tier3_nvme_reads
            .saturating_sub(stats_before.tier3_nvme_reads);
        let delta_cold_bytes = stats_after
            .nvme_bytes_read
            .saturating_sub(stats_before.nvme_bytes_read);
        if delta_hits > 0 || delta_misses > 0 || delta_cold_bytes > 0 {
            global_telemetry().record_expert_cache_with_cold_bytes(
                delta_hits,
                delta_misses,
                delta_cold_bytes,
            );
        }
    }

    Ok(ResolvedPagedStep { experts, cold_lane })
}

pub(super) fn forward_ggml_proj_on_lane(
    device: &HalDevice,
    lane: ColdExpertDispatchLane,
    proj: GgmlProjArgs<'_>,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), InferError> {
    match lane {
        ColdExpertDispatchLane::CpuSimdNumaInPlace => {
            device.gemv_ggml_cpu_simd(
                proj.kind,
                proj.out_dim,
                proj.in_dim,
                proj.raw_weights,
                x,
                y,
            )?;
            Ok(())
        }
        ColdExpertDispatchLane::HostStageZeroCopy
        | ColdExpertDispatchLane::CeDmaLayerMajorBatch => {
            if device.supports_ggml_resident()
                && let Some(buf) = device.register_u8_buffer(proj.raw_weights)
                && device
                    .gemv_ggml_resident(proj.kind, proj.out_dim, proj.in_dim, x, &buf, y)
                    .is_ok()
            {
                return Ok(());
            }
            gemv_ggml_raw(proj.kind, proj.out_dim, proj.in_dim, proj.raw_weights, x, y)?;
            Ok(())
        }
    }
}

impl CausalLmModel {
    pub(super) fn snapshot_paged_pool_ops(&self) -> u64 {
        let Some(pager) = self.nvme_pager.as_deref() else {
            return 0;
        };
        let Ok(pool) = pager.pool.lock() else {
            return 0;
        };
        let stats = pool.snapshot_stats();
        stats
            .tier1_hits
            .saturating_add(stats.tier2_hits)
            .saturating_add(stats.tier3_nvme_reads)
    }

    pub(super) fn calibrate_paged_step_telemetry(&self, ops_before: u64, observed_ms: f64) {
        let Some(pager) = self.nvme_pager.as_deref() else {
            return;
        };
        let Ok(pool) = pager.pool.lock() else {
            return;
        };
        let stats = pool.snapshot_stats();
        let hits = stats.tier1_hits.saturating_add(stats.tier2_hits);
        let total_ops = hits.saturating_add(stats.tier3_nvme_reads);
        if total_ops <= ops_before {
            return;
        }
        let hit_rate_ema = hits as f64 / total_ops as f64;
        let cold_read_bytes = stats.nvme_bytes_read;
        drop(pool);
        self.calibrate_placement_with_telemetry(cold_read_bytes, hit_rate_ema, observed_ms);
    }
}
