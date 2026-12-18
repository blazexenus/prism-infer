//! Cold MoE expert dispatch lane selection (`HostStageZeroCopy`, `CpuSimdNumaInPlace`,
//! `CeDmaLayerMajorBatch`) and per-step `PlacementDecision` telemetry calibration.

use prism_hal::{HalDevice, gemv_ggml_raw};

use crate::error::InferError;
use crate::scheduler::expert_cache::ExpertKey;
use crate::scheduler::expert_cache::tiered::{CachedGgufExpert, ColdExpertDispatchLane, TieredExpertPool};
use crate::scheduler::telemetry::global_telemetry;

use super::super::CausalLmModel;
use super::super::types::{NvmeExpertPager, NvmeMmapFallback};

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

use prism_hal::GgmlQuantKind;

fn resolve_layer_experts_locked(
    pool: &mut TieredExpertPool,
    mmap_fallback: Option<&NvmeMmapFallback>,
    layer_idx: u16,
    expert_ids: &[u16],
) -> Result<Vec<CachedGgufExpert>, InferError> {
    if let Some(fallback) = mmap_fallback {
        let mut out = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            if let Some(hit) = pool.get_cached_gguf_expert(key) {
                out.push(hit);
                continue;
            }
            let meta = fallback.entries.get(&key).ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "missing mmap fallback GGUF expert ({layer_idx}, {eid})"
                ))
            })?;
            let gate_view = fallback
                .gguf
                .raw_3d_expert_view(&meta.gate_tensor, usize::from(eid))
                .ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "missing GGUF 3D view '{}' for expert {eid}",
                        meta.gate_tensor
                    ))
                })?;
            let up_view = match &meta.up_tensor {
                Some(up_t) => Some(
                    fallback
                        .gguf
                        .raw_3d_expert_view(up_t, usize::from(eid))
                        .ok_or_else(|| {
                            InferError::InvalidArtifact(format!(
                                "missing GGUF 3D view '{up_t}' for expert {eid}"
                            ))
                        })?,
                ),
                None => None,
            };
            let down_view = fallback
                .gguf
                .raw_3d_expert_view(&meta.down_tensor, usize::from(eid))
                .ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "missing GGUF 3D view '{}' for expert {eid}",
                        meta.down_tensor
                    ))
                })?;
            let up_bytes = up_view.as_ref().map_or(&[][..], |v| v.as_bytes());
            let cached = pool.insert_gguf_expert_cached(
                key,
                &meta.entry,
                gate_view.as_bytes(),
                up_bytes,
                down_view.as_bytes(),
            )?;
            fallback.gguf.advise_dontneed_tensor(&meta.gate_tensor);
            if let Some(up_t) = &meta.up_tensor {
                fallback.gguf.advise_dontneed_tensor(up_t);
            }
            fallback.gguf.advise_dontneed_tensor(&meta.down_tensor);
            out.push(cached);
        }
        return Ok(out);
    }

    let resolved = pool.resolve_gguf_experts_step(layer_idx, expert_ids)?;
    resolved
        .into_iter()
        .zip(expert_ids.iter())
        .map(|(opt, &eid)| {
            opt.ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "failed to resolve Direct-IO GGUF expert ({layer_idx}, {eid})"
                ))
            })
        })
        .collect()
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

    // Acquire `pager.pool` once so lane routing, expert resolution, and delta telemetry
    // observe a single consistent pool state without cross-thread stat skew or 3x lock round-trips.
    let (experts, cold_lane, delta_hits, delta_misses, delta_cold_bytes) = {
        let mut pool = pager.pool.lock().map_err(|_| {
            InferError::InvalidRequest("nvme expert pool lock poisoned".to_owned())
        })?;
        let stats_before = pool.snapshot_stats();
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
        let experts = resolve_layer_experts_locked(
            &mut pool,
            pager.mmap_fallback.as_ref(),
            layer_idx,
            &expert_ids,
        )?;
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
        (experts, lane, delta_hits, delta_misses, delta_cold_bytes)
    };

    if delta_hits > 0 || delta_misses > 0 || delta_cold_bytes > 0 {
        global_telemetry().record_expert_cache_with_cold_bytes(
            delta_hits,
            delta_misses,
            delta_cold_bytes,
        );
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
        ColdExpertDispatchLane::CpuSimdNumaInPlace
        | ColdExpertDispatchLane::HostStageZeroCopy
        | ColdExpertDispatchLane::CeDmaLayerMajorBatch => {
            // Execute directly via C11 SIMD / raw scalar GEMV without per-step transient
            // `register_u8_buffer` GPU buffer allocation/teardown in concurrent decode hot loops.
            if device
                .gemv_ggml_cpu_simd(
                    proj.kind,
                    proj.out_dim,
                    proj.in_dim,
                    proj.raw_weights,
                    x,
                    y,
                )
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
