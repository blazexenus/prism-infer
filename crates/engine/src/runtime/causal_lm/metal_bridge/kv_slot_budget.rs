//! Physical KV layout slot-budget resolution for MetalCausalGraph multi-slot pools.

use std::sync::OnceLock;

use prism_hal::GgmlQuantKind;
use prism_hal::metal_graph::{PRISM_KV_BLOCK_SIZE, PRISM_MAX_PAGED_SEQS};
use prism_protocol::KvCacheDtype;

use crate::placement::config::ModelArchConfig;

use super::super::types::{CausalLayer, GdnLayer, LayerAttention};

pub(super) const fn metal_kv_physical_bytes_layout(kv_cache_dtype: KvCacheDtype) -> (u64, u64) {
    match kv_cache_dtype {
        KvCacheDtype::Fp16 => (2, 0),
        KvCacheDtype::Fp8 => (1, 0),
        KvCacheDtype::Int8 => (1, 2),
    }
}

pub(super) fn parse_weight_repack_off(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let t = v.trim();
        t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off")
    })
}

pub(super) fn resolve_weight_repack_off_from_env() -> bool {
    // Cached process-level override (`PRISM_WEIGHT_REPACK=0|false|off`).
    // `clippy.toml` disallows `std::env::var` in library crates; `OnceLock` ensures at most one scan.
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let val = std::env::vars_os().find_map(|(k, v)| {
            (k == "PRISM_WEIGHT_REPACK").then(|| v.to_string_lossy().into_owned())
        });
        parse_weight_repack_off(val.as_deref())
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct WeightBytesBreakdown {
    q6k_bytes: u64,
    other_bytes: u64,
}

impl WeightBytesBreakdown {
    const fn total(self) -> u64 {
        self.q6k_bytes.saturating_add(self.other_bytes)
    }

    /// Estimates repacked resident weight VRAM: `Q6_K` expands by `+37%` (unpacked int8 + half scales),
    /// while `Q4_K`/`Q8_0` and other formats expand by at most `+12%`.
    const fn repacked_bytes(self) -> u64 {
        let q6k_repacked = self.q6k_bytes.saturating_mul(137) / 100;
        let other_repacked = self.other_bytes.saturating_mul(112) / 100;
        q6k_repacked.saturating_add(other_repacked)
    }

    fn add(&mut self, rhs: Self) {
        self.q6k_bytes = self.q6k_bytes.saturating_add(rhs.q6k_bytes);
        self.other_bytes = self.other_bytes.saturating_add(rhs.other_bytes);
    }
}

fn linear_storage_breakdown(layer: &crate::runtime::linear::LinearLayer) -> WeightBytesBreakdown {
    use crate::runtime::linear::LinearStorage;
    match &layer.storage {
        LinearStorage::GgmlQuant { view, .. } => {
            let b = view.as_bytes().len() as u64;
            if view.kind == GgmlQuantKind::Q6K {
                WeightBytesBreakdown {
                    q6k_bytes: b,
                    other_bytes: 0,
                }
            } else {
                WeightBytesBreakdown {
                    q6k_bytes: 0,
                    other_bytes: b,
                }
            }
        }
        LinearStorage::W4Hadamard { mat, .. } => WeightBytesBreakdown {
            q6k_bytes: 0,
            other_bytes: (mat.weights_q4_packed.len() + mat.scales.len() * 2) as u64,
        },
        LinearStorage::W8Hadamard { mat, .. } => WeightBytesBreakdown {
            q6k_bytes: 0,
            other_bytes: (mat.weights_q8.len() + mat.scales.len() * 2) as u64,
        },
        LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => WeightBytesBreakdown {
            q6k_bytes: 0,
            other_bytes: (mat.weights.len() + mat.scales.len() * 2) as u64,
        },
        LinearStorage::F32 { weights, .. } => WeightBytesBreakdown {
            q6k_bytes: 0,
            other_bytes: (weights.len() * 4) as u64,
        },
    }
}

fn estimate_resident_weight_breakdown(layers: &[CausalLayer]) -> WeightBytesBreakdown {
    let mut total = WeightBytesBreakdown::default();
    for l in layers {
        match &l.mlp {
            crate::runtime::causal_lm::types::MlpBlock::Dense(d) => {
                total.add(linear_storage_breakdown(&d.gate_proj));
                total.add(linear_storage_breakdown(&d.up_proj));
                total.add(linear_storage_breakdown(&d.down_proj));
            }
            crate::runtime::causal_lm::types::MlpBlock::Gemma4ParallelMoe(moe) => {
                total.add(linear_storage_breakdown(&moe.dense.gate_proj));
                total.add(linear_storage_breakdown(&moe.dense.up_proj));
                total.add(linear_storage_breakdown(&moe.dense.down_proj));
                for e in &moe.experts {
                    total.add(linear_storage_breakdown(&e.gate_up_proj));
                    total.add(linear_storage_breakdown(&e.down_proj));
                }
            }
            crate::runtime::causal_lm::types::MlpBlock::FusedSparseMoe(moe) => {
                if let Some(s) = &moe.shared_expert {
                    total.add(linear_storage_breakdown(&s.gate_proj));
                    total.add(linear_storage_breakdown(&s.up_proj));
                    total.add(linear_storage_breakdown(&s.down_proj));
                }
                for e in &moe.experts {
                    total.add(linear_storage_breakdown(&e.gate_up_proj));
                    total.add(linear_storage_breakdown(&e.down_proj));
                }
            }
            crate::runtime::causal_lm::types::MlpBlock::SparseMoe(moe) => {
                if let Some(s) = &moe.shared_expert {
                    total.add(linear_storage_breakdown(&s.gate_proj));
                    total.add(linear_storage_breakdown(&s.up_proj));
                    total.add(linear_storage_breakdown(&s.down_proj));
                }
                for e in &moe.experts {
                    total.add(linear_storage_breakdown(&e.gate_proj));
                    total.add(linear_storage_breakdown(&e.up_proj));
                    total.add(linear_storage_breakdown(&e.down_proj));
                }
            }
        }
        match &l.attn {
            LayerAttention::FullAttn(a) => {
                total.add(linear_storage_breakdown(&a.q_proj));
                if let Some(k) = &a.k_proj {
                    total.add(linear_storage_breakdown(k));
                }
                if let Some(v) = &a.v_proj {
                    total.add(linear_storage_breakdown(v));
                }
                total.add(linear_storage_breakdown(&a.o_proj));
            }
            LayerAttention::LinearGdn(g) => {
                total.add(linear_storage_breakdown(&g.in_proj_qkv));
                total.add(linear_storage_breakdown(&g.in_proj_z));
                total.add(linear_storage_breakdown(&g.out_proj));
            }
            _ => {}
        }
    }
    total
}

pub(super) fn estimate_resident_weight_bytes(layers: &[CausalLayer]) -> u64 {
    estimate_resident_weight_breakdown(layers).total()
}

fn gdn_layer_state_bytes(gdn: &GdnLayer) -> u64 {
    let d = gdn.dims;
    let conv_bytes = (d.conv_kernel as u64)
        .saturating_mul(d.conv_dim() as u64)
        .saturating_mul(4);
    let ssm_bytes = (d.num_v_heads as u64)
        .saturating_mul(d.k_head_dim as u64)
        .saturating_mul(d.v_head_dim as u64)
        .saturating_mul(4);
    conv_bytes.saturating_add(ssm_bytes)
}

fn full_attn_per_token_kv_bytes(layers: &[CausalLayer], kv_cache_dtype: KvCacheDtype) -> u64 {
    let (elem_bytes, scale_bytes_per_head) = metal_kv_physical_bytes_layout(kv_cache_dtype);
    let mut total: u64 = 0;
    for l in layers {
        if let LayerAttention::FullAttn(attn) = &l.attn
            && attn.kv_source_layer.is_none()
        {
            let kvh = attn.num_kv_heads as u64;
            let hd = attn.head_dim as u64;
            let per_tok = 2u64
                .saturating_mul(kvh)
                .saturating_mul(
                    hd.saturating_mul(elem_bytes)
                        .saturating_add(scale_bytes_per_head),
                );
            total = total.saturating_add(per_tok);
        }
    }
    total
}

fn swa_and_global_kv_bytes_per_slot(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    kv_cache_dtype: KvCacheDtype,
    eff_max_seq: u64,
) -> (u64, u64) {
    let (elem_bytes, scale_bytes_per_head) = metal_kv_physical_bytes_layout(kv_cache_dtype);
    let mut swa_static_per_slot: u64 = 0;
    let mut global_per_tok: u64 = 0;
    for (idx, l) in layers.iter().enumerate() {
        if let LayerAttention::FullAttn(attn) = &l.attn
            && attn.kv_source_layer.is_none()
        {
            let sw = attn.sliding_window.unwrap_or_else(|| {
                if attn.is_sliding || arch.is_sliding_attention_layer(idx) {
                    arch.sliding_window.unwrap_or(0)
                } else {
                    0
                }
            });
            let kvh = attn.num_kv_heads as u64;
            let hd = attn.head_dim as u64;
            let per_tok = 2u64.saturating_mul(kvh).saturating_mul(
                hd.saturating_mul(elem_bytes)
                    .saturating_add(scale_bytes_per_head),
            );
            if sw > 0 {
                let swa_cap = (sw as u64).saturating_add(512).min(eff_max_seq).max(1);
                swa_static_per_slot =
                    swa_static_per_slot.saturating_add(swa_cap.saturating_mul(per_tok));
            } else {
                global_per_tok = global_per_tok.saturating_add(per_tok);
            }
        }
    }
    (swa_static_per_slot, global_per_tok)
}

pub(super) fn resolve_metal_kv_slot_count(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    kv_cache_dtype: KvCacheDtype,
    max_seq_len: usize,
    safe_budget: u64,
    slots_compatible: bool,
) -> u32 {
    if !slots_compatible || safe_budget == 0 {
        return 1;
    }
    let eff_max_seq = max_seq_len.max(1) as u64;
    let (elem_bytes, scale_bytes_per_head) = metal_kv_physical_bytes_layout(kv_cache_dtype);
    let mut per_slot_kv_bytes: u64 = 0;
    for (idx, l) in layers.iter().enumerate() {
        match &l.attn {
            LayerAttention::FullAttn(attn) if attn.kv_source_layer.is_none() => {
                let sw = attn.sliding_window.unwrap_or_else(|| {
                    if attn.is_sliding || arch.is_sliding_attention_layer(idx) {
                        arch.sliding_window.unwrap_or(0)
                    } else {
                        0
                    }
                });
                let cap = if sw > 0 {
                    (sw as u64).saturating_add(512).min(eff_max_seq)
                } else {
                    eff_max_seq
                };
                let kvh = attn.num_kv_heads as u64;
                let hd = attn.head_dim as u64;
                let per_tok = 2u64
                    .saturating_mul(kvh)
                    .saturating_mul(
                        hd.saturating_mul(elem_bytes)
                            .saturating_add(scale_bytes_per_head),
                    );
                per_slot_kv_bytes = per_slot_kv_bytes.saturating_add(cap.saturating_mul(per_tok));
            }
            LayerAttention::LinearGdn(gdn) => {
                let d = gdn.dims;
                let conv_bytes = (d.conv_kernel as u64)
                    .saturating_mul(d.conv_dim() as u64)
                    .saturating_mul(4);
                let ssm_bytes = (d.num_v_heads as u64)
                    .saturating_mul(d.k_head_dim as u64)
                    .saturating_mul(d.v_head_dim as u64)
                    .saturating_mul(4);
                per_slot_kv_bytes = per_slot_kv_bytes
                    .saturating_add(conv_bytes)
                    .saturating_add(ssm_bytes);
            }
            _ => {}
        }
    }
    let est_weight_bytes = estimate_resident_weight_bytes(layers);
    // When resident model weights already consume >85% of safe GPU budget (partial host offload),
    // keep a single KV slot so maximum VRAM stays available for resident Dense/MoE layers.
    if est_weight_bytes > safe_budget.saturating_mul(85) / 100 {
        return 1;
    }
    let kv_budget = safe_budget.saturating_mul(25) / 100;
    let max_slots = prism_hal::metal_graph::PRISM_MAX_KV_SLOTS;
    if per_slot_kv_bytes == 0 {
        1
    } else if per_slot_kv_bytes.saturating_mul(u64::from(max_slots)) <= kv_budget {
        max_slots
    } else if per_slot_kv_bytes.saturating_mul(8) <= kv_budget {
        8
    } else if per_slot_kv_bytes.saturating_mul(4) <= kv_budget {
        4
    } else if per_slot_kv_bytes.saturating_mul(2) <= kv_budget {
        2
    } else {
        1
    }
}

/// Resolves multi-slot KV/GDN capacity when Paged KV is eligible (`!has_qsa && slots_compatible`).
///
/// Applies universally across all model families (Llama, Gemma, Mistral, DeepSeek, Qwen dense/MoE/hybrid):
/// when Paged KV is active, pooled physical blocks replace static Full-Attn KV buffers, so this
/// physical memory ledger accounts for resident weights (exact `+37%` for `Q6_K`, `+12%` for other
/// repacked formats, or unexpanded resident bytes when weight repack is off for external tiered MoE),
/// GDN recurrent states, SWA static ring buffers, minimum Paged KV working pool, and a 1536 MiB
/// WDDM/WSL2 safety reserve on discrete GPUs (0 on Metal UMA where `safe_budget` already reserves
/// OS headroom) before unlocking up to `PRISM_MAX_KV_SLOTS` (16).
pub(super) struct PagedKvSlotLedgerInput<'a> {
    pub arch: &'a ModelArchConfig,
    pub layers: &'a [CausalLayer],
    pub kv_cache_dtype: KvCacheDtype,
    pub max_seq_len: usize,
    pub safe_budget: u64,
    pub slots_compatible: bool,
    pub paged_kv_candidate: bool,
    pub extra_weight_bytes: u64,
    pub extra_q6k_weight_bytes: u64,
    pub is_unified_memory: bool,
    pub has_external_tiered_moe: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
fn static_kv_per_slot_bytes_for_slots(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    kv_cache_dtype: KvCacheDtype,
    eff_max_seq: u64,
    kv_slots: u32,
) -> u64 {
    let (elem_bytes, scale_bytes_per_head) = metal_kv_physical_bytes_layout(kv_cache_dtype);
    let max_init_cap: u64 = if kv_slots >= 8 {
        512
    } else if kv_slots >= 2 {
        1024
    } else {
        4096
    };
    let mut static_kv_per_slot_bytes: u64 = 0;
    for (idx, l) in layers.iter().enumerate() {
        if let LayerAttention::FullAttn(attn) = &l.attn
            && attn.kv_source_layer.is_none()
        {
            let sw = attn.sliding_window.unwrap_or_else(|| {
                if attn.is_sliding || arch.is_sliding_attention_layer(idx) {
                    arch.sliding_window.unwrap_or(0)
                } else {
                    0
                }
            });
            // Mirror C++ `cuda_graph_runtime.cuh` & `cuda_graph_upload.cuh` exactly:
            // SWA layers never clamp below `min(sw, max_seq_len)`; non-SWA uses compact `max_init_cap`.
            let init_cap = if sw > 0 {
                (sw as u64).saturating_add(512).min(eff_max_seq)
            } else {
                eff_max_seq.min(max_init_cap)
            }
            .max(1);
            let kvh = attn.num_kv_heads as u64;
            let hd = attn.head_dim as u64;
            let per_tok = 2u64.saturating_mul(kvh).saturating_mul(
                hd.saturating_mul(elem_bytes)
                    .saturating_add(scale_bytes_per_head),
            );
            static_kv_per_slot_bytes =
                static_kv_per_slot_bytes.saturating_add(init_cap.saturating_mul(per_tok));
        }
    }
    static_kv_per_slot_bytes
}

pub(super) fn resolve_metal_kv_slot_count_for_paged(input: &PagedKvSlotLedgerInput<'_>) -> u32 {
    let arch = input.arch;
    let layers = input.layers;
    let kv_cache_dtype = input.kv_cache_dtype;
    let max_seq_len = input.max_seq_len;
    let safe_budget = input.safe_budget;
    let slots_compatible = input.slots_compatible;
    let paged_kv_candidate = input.paged_kv_candidate;
    let base_slots = resolve_metal_kv_slot_count(
        arch,
        layers,
        kv_cache_dtype,
        max_seq_len,
        safe_budget,
        slots_compatible,
    );
    if !paged_kv_candidate || !slots_compatible || safe_budget == 0 {
        return base_slots;
    }
    let max_slots = prism_hal::metal_graph::PRISM_MAX_KV_SLOTS;
    if base_slots >= max_slots {
        return base_slots;
    }

    let gdn_per_seq_bytes: u64 = layers
        .iter()
        .filter_map(|l| match &l.attn {
            LayerAttention::LinearGdn(gdn) => Some(gdn_layer_state_bytes(gdn)),
            _ => None,
        })
        .sum();

    let mut weights = estimate_resident_weight_breakdown(layers);
    weights.q6k_bytes = weights.q6k_bytes.saturating_add(input.extra_q6k_weight_bytes);
    weights.other_bytes = weights
        .other_bytes
        .saturating_add(input.extra_weight_bytes.saturating_sub(input.extra_q6k_weight_bytes));
    let est_weight_bytes = weights.total();
    // Standard full-resident models keep the 85% weight ceiling; external tiered MoE models
    // keep cold experts on disk/host RAM and disable weight repacking, so budget directly against
    // actual remaining resident headroom instead of hard-capping at 1 slot.
    if !input.has_external_tiered_moe && est_weight_bytes > safe_budget.saturating_mul(85) / 100 {
        return base_slots;
    }
    let resident_weight_bytes = if input.has_external_tiered_moe {
        est_weight_bytes
    } else {
        weights.repacked_bytes()
    };

    let eff_max_seq = max_seq_len.max(1) as u64;
    // Paged KV replaces static Full-Attn KV buffers, so only count SWA static rings +
    // GDN recurrent state + Paged KV working pool (avoid double-charging static Full-Attn KV).
    let (swa_static_per_slot_bytes, global_per_tok_kv_bytes) =
        swa_and_global_kv_bytes_per_slot(arch, layers, kv_cache_dtype, eff_max_seq);
    let min_paged_kv_per_seq_bytes =
        global_per_tok_kv_bytes.saturating_mul(eff_max_seq.min(2048));
    // Matches `WDDM_MIN_RESERVE_BYTES` (1536 MiB) in `prism_hal_cuda_plugin.cu` & `cuda_graph_runtime.cuh`.
    // On Metal UMA (`is_unified_memory`), `safe_budget` already reserves OS headroom, so do not
    // deduct the Windows/WSL2 WDDM reserve.
    const WDDM_SAFETY_RESERVE_BYTES: u64 = 1536 * 1024 * 1024;
    let safety_reserve = if input.is_unified_memory {
        0
    } else {
        WDDM_SAFETY_RESERVE_BYTES
    };
    if resident_weight_bytes.saturating_add(safety_reserve) >= safe_budget {
        return 1;
    }

    let mut chosen = base_slots;
    for cand in [max_slots, 8, 4, 2] {
        if cand <= chosen {
            break;
        }
        let slots = u64::from(cand);
        let total_needed = resident_weight_bytes
            .saturating_add(slots.saturating_mul(gdn_per_seq_bytes))
            .saturating_add(slots.saturating_mul(swa_static_per_slot_bytes))
            .saturating_add(slots.saturating_mul(min_paged_kv_per_seq_bytes))
            .saturating_add(safety_reserve);
        if total_needed <= safe_budget {
            chosen = cand;
            break;
        }
    }

    // For external tiered MoE under tight resident headroom, allow an elastic shared Paged KV
    // working floor (512 tok/seq) to unlock 4-8 concurrent slots when actual balance permits.
    if input.has_external_tiered_moe && chosen < 4 {
        let elastic_paged_per_seq =
            global_per_tok_kv_bytes.saturating_mul(eff_max_seq.min(512));
        for cand in [8, 4, 2] {
            if cand <= chosen {
                break;
            }
            let slots = u64::from(cand);
            let total_needed = resident_weight_bytes
                .saturating_add(slots.saturating_mul(gdn_per_seq_bytes))
                .saturating_add(slots.saturating_mul(swa_static_per_slot_bytes))
                .saturating_add(slots.saturating_mul(elastic_paged_per_seq))
                .saturating_add(safety_reserve);
            if total_needed <= safe_budget {
                chosen = cand;
                break;
            }
        }
    }
    chosen
}

pub(super) struct PagedKvBlockBudgetInput<'a> {
    pub layers: &'a [CausalLayer],
    pub kv_cache_dtype: KvCacheDtype,
    pub max_seq_len: usize,
    pub safe_budget: u64,
    pub slots_compatible: bool,
    pub extra_weight_bytes: u64,
    pub is_unified_memory: bool,
    pub has_external_tiered_moe: bool,
}

/// Computes the physical 16-token KV block capacity from the KV budget (or remaining resident
/// headroom for external tiered MoE models), allowing up to 64 logical sequences to share pooled
/// blocks instead of static full-context slots.
pub(super) fn resolve_metal_paged_kv_block_count_with_budget(
    input: &PagedKvBlockBudgetInput<'_>,
) -> u32 {
    if !input.slots_compatible || input.safe_budget == 0 {
        return 0;
    }
    let est_weight_bytes = estimate_resident_weight_bytes(input.layers);
    let per_tok_kv_bytes = full_attn_per_token_kv_bytes(input.layers, input.kv_cache_dtype);
    let per_block_bytes = per_tok_kv_bytes.saturating_mul(u64::from(PRISM_KV_BLOCK_SIZE));
    if per_block_bytes == 0 {
        return 0;
    }
    let gdn_per_seq_bytes: u64 = input
        .layers
        .iter()
        .filter_map(|l| match &l.attn {
            LayerAttention::LinearGdn(gdn) => Some(gdn_layer_state_bytes(gdn)),
            _ => None,
        })
        .sum();
    let default_kv_budget = input.safe_budget.saturating_mul(25) / 100;
    let kv_budget = if input.has_external_tiered_moe {
        const WDDM_SAFETY_RESERVE_BYTES: u64 = 1536 * 1024 * 1024;
        let safety_reserve = if input.is_unified_memory {
            0
        } else {
            WDDM_SAFETY_RESERVE_BYTES
        };
        let resident_weights = est_weight_bytes.saturating_add(input.extra_weight_bytes);
        let remaining = input
            .safe_budget
            .saturating_sub(resident_weights)
            .saturating_sub(safety_reserve);
        if remaining == 0 {
            return 0;
        }
        default_kv_budget.min(remaining.saturating_mul(60) / 100)
    } else {
        if est_weight_bytes > input.safe_budget.saturating_mul(85) / 100 {
            return 0;
        }
        default_kv_budget
    };
    let gdn_reserve = gdn_per_seq_bytes
        .saturating_mul(u64::from(PRISM_MAX_PAGED_SEQS))
        .min(kv_budget / 2);
    let avail_kv_budget = kv_budget.saturating_sub(gdn_reserve);
    let budget_blocks = avail_kv_budget / per_block_bytes;
    let blocks_per_full_seq =
        (input.max_seq_len.max(1) as u64).div_ceil(u64::from(PRISM_KV_BLOCK_SIZE));
    let max_logical_blocks = u64::from(PRISM_MAX_PAGED_SEQS).saturating_mul(blocks_per_full_seq);
    budget_blocks
        .min(max_logical_blocks)
        .min(u64::from(u32::MAX)) as u32
}

/// Computes the physical 16-token KV block capacity from the 25% KV VRAM budget,
/// allowing 32-64 logical sequences to share pooled blocks instead of 16 static full-context slots.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn resolve_metal_paged_kv_block_count(
    layers: &[CausalLayer],
    kv_cache_dtype: KvCacheDtype,
    max_seq_len: usize,
    safe_budget: u64,
    slots_compatible: bool,
) -> u32 {
    resolve_metal_paged_kv_block_count_with_budget(&PagedKvBlockBudgetInput {
        layers,
        kv_cache_dtype,
        max_seq_len,
        safe_budget,
        slots_compatible,
        extra_weight_bytes: 0,
        is_unified_memory: false,
        has_external_tiered_moe: false,
    })
}

/// Resolves maximum concurrent logical sequences (`1..=PRISM_MAX_PAGED_SEQS`).
pub(super) fn resolve_metal_paged_max_seqs(
    num_physical_blocks: u32,
    paged_kv_enabled: bool,
    fallback_kv_slots: u32,
) -> u32 {
    if paged_kv_enabled && num_physical_blocks > 0 {
        num_physical_blocks
            .clamp(1, PRISM_MAX_PAGED_SEQS)
            .max(fallback_kv_slots.max(1))
            .min(PRISM_MAX_PAGED_SEQS)
    } else {
        fallback_kv_slots.max(1)
    }
}

#[cfg(test)]
mod tests {
    use prism_protocol::KvCacheDtype;

    use super::{metal_kv_physical_bytes_layout, resolve_metal_kv_slot_count};
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::types::{
        CausalLayer, DenseMlp, FullAttnLayer, LayerAttention, MlpBlock,
    };
    use crate::runtime::linear::{LinearLayer, LinearStorage};

    #[test]
    fn kv_cache_dtype_slot_sizing_respects_physical_layout_and_25pct_budget() {
        assert_eq!(metal_kv_physical_bytes_layout(KvCacheDtype::Fp8), (1, 0));
        assert_eq!(metal_kv_physical_bytes_layout(KvCacheDtype::Int8), (1, 2));
        assert_eq!(metal_kv_physical_bytes_layout(KvCacheDtype::Fp16), (2, 0));

        let dummy_lin = || LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; 4],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        let layer = CausalLayer {
            input_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            skip_mlp: false,
            gemma4_ple: None,
            attn: LayerAttention::FullAttn(FullAttnLayer {
                q_proj: dummy_lin(),
                k_proj: Some(dummy_lin()),
                v_proj: Some(dummy_lin()),
                o_proj: dummy_lin(),
                q_norm: None,
                k_norm: None,
                attn_sinks: None,
                qsa_indexer: None,
                kv_source_layer: None,
                num_kv_heads: 4,
                head_dim: 128,
                rotary_dim: 128,
                is_nope: false,
                is_sliding: false,
                sliding_window: None,
                attn_output_gate: false,
                rope_theta: 10_000.0,
                rope_scale: 1.0,
            }),
            mlp: MlpBlock::Dense(DenseMlp {
                gate_proj: dummy_lin(),
                up_proj: dummy_lin(),
                down_proj: dummy_lin(),
            }),
        };
        let layers = [layer];
        let arch = ModelArchConfig::default();
        let max_seq = 1000usize;
        let budget = 10_000_000_u64;
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp8, max_seq, budget, true),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, max_seq, budget, true),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp16, max_seq, budget, true),
            1
        );
        assert_eq!(
            resolve_metal_kv_slot_count(
                &arch,
                &layers,
                KvCacheDtype::Fp16,
                max_seq,
                16_384_000,
                true,
            ),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(
                &arch,
                &layers,
                KvCacheDtype::Fp8,
                max_seq,
                budget,
                false,
            ),
            1
        );
        // Exact 4 / 8 / 16 slot boundaries for Fp8 (`per_slot_kv_bytes = 1_024_000`, 25% budget):
        // 4 slots need 4_096_000 -> safe_budget >= 16_384_000
        // 8 slots need 8_192_000 -> safe_budget >= 32_768_000
        // 16 slots need 16_384_000 -> safe_budget >= 65_536_000
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp8, max_seq, 16_384_000, true),
            4
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp8, max_seq, 32_768_000, true),
            8
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Fp8, max_seq, 65_536_000, true),
            prism_hal::metal_graph::PRISM_MAX_KV_SLOTS
        );
    }

    #[test]
    fn kv_slot_budget_accounts_for_gdn_state_bytes_and_tight_vram_weights() {
        use crate::runtime::causal_lm::types::{GdnDims, GdnLayer};

        let dummy_lin = |weight_elems: usize| LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; weight_elems],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        let gdn_dims = GdnDims {
            conv_kernel: 4,
            num_k_heads: 8,
            k_head_dim: 128,
            num_v_heads: 16,
            v_head_dim: 128,
        };
        // conv_dim = 2 * (8 * 128) + (16 * 128) = 4096
        // conv_bytes = 4 * 4096 * 4 = 65_536
        // ssm_bytes = 16 * 128 * 128 * 4 = 1_048_576
        // total per-slot GDN state = 1_114_112 bytes
        let gdn_layer = CausalLayer {
            input_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            skip_mlp: false,
            gemma4_ple: None,
            attn: LayerAttention::LinearGdn(GdnLayer {
                slot: 0,
                dims: gdn_dims,
                in_proj_qkv: dummy_lin(4),
                in_proj_z: dummy_lin(4),
                in_proj_a: dummy_lin(4),
                in_proj_b: dummy_lin(4),
                out_proj: dummy_lin(4),
                conv1d_weight: Vec::new(),
                a_log: Vec::new(),
                dt_bias: Vec::new(),
                norm_weight: Vec::new(),
            }),
            mlp: MlpBlock::Dense(DenseMlp {
                gate_proj: dummy_lin(4),
                up_proj: dummy_lin(4),
                down_proj: dummy_lin(4),
            }),
        };
        let arch = ModelArchConfig::default();
        let layers = [gdn_layer];
        let per_slot = 65_536_u64 + 1_048_576_u64;
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, 4096, per_slot * 4, true),
            1
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, 4096, per_slot * 8, true),
            2
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, 4096, per_slot * 16, true),
            4
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, 4096, per_slot * 32, true),
            8
        );
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, 4096, per_slot * 64, true),
            prism_hal::metal_graph::PRISM_MAX_KV_SLOTS
        );

        // Tight-VRAM offload (>85% resident weights) stays capped at 1 slot.
        let heavy_layer = CausalLayer {
            input_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            skip_mlp: false,
            gemma4_ple: None,
            attn: LayerAttention::LinearGdn(GdnLayer {
                slot: 0,
                dims: gdn_dims,
                in_proj_qkv: dummy_lin(5_000_000), // 20 MB
                in_proj_z: dummy_lin(4),
                in_proj_a: dummy_lin(4),
                in_proj_b: dummy_lin(4),
                out_proj: dummy_lin(4),
                conv1d_weight: Vec::new(),
                a_log: Vec::new(),
                dt_bias: Vec::new(),
                norm_weight: Vec::new(),
            }),
            mlp: MlpBlock::Dense(DenseMlp {
                gate_proj: dummy_lin(4),
                up_proj: dummy_lin(4),
                down_proj: dummy_lin(4),
            }),
        };
        assert_eq!(
            resolve_metal_kv_slot_count(
                &arch,
                &[heavy_layer],
                KvCacheDtype::Int8,
                4096,
                22_000_000,
                true,
            ),
            1
        );
    }

    #[test]
    fn paged_kv_block_budget_scales_to_64_seqs_and_parses_weight_repack_env() {
        use super::{
            parse_weight_repack_off, resolve_metal_paged_kv_block_count,
            resolve_metal_paged_max_seqs,
        };
        assert!(!parse_weight_repack_off(None));
        assert!(!parse_weight_repack_off(Some("1")));
        assert!(!parse_weight_repack_off(Some("auto")));
        assert!(parse_weight_repack_off(Some("0")));
        assert!(parse_weight_repack_off(Some("false")));
        assert!(parse_weight_repack_off(Some("FALSE")));

        let dummy_lin = || LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; 4],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        let layer = CausalLayer {
            input_norm: Vec::new(),
            post_attn_norm: Vec::new(),
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            skip_mlp: false,
            gemma4_ple: None,
            attn: LayerAttention::FullAttn(FullAttnLayer {
                q_proj: dummy_lin(),
                k_proj: Some(dummy_lin()),
                v_proj: Some(dummy_lin()),
                o_proj: dummy_lin(),
                q_norm: None,
                k_norm: None,
                attn_sinks: None,
                qsa_indexer: None,
                kv_source_layer: None,
                num_kv_heads: 4,
                head_dim: 128,
                rotary_dim: 128,
                is_nope: false,
                is_sliding: false,
                sliding_window: None,
                attn_output_gate: false,
                rope_theta: 10_000.0,
                rope_scale: 1.0,
            }),
            mlp: MlpBlock::Dense(DenseMlp {
                gate_proj: dummy_lin(),
                up_proj: dummy_lin(),
                down_proj: dummy_lin(),
            }),
        };
        // 1 layer, 4 kv_heads * 128 head_dim, Fp8 -> 1024 bytes/tok -> 16384 bytes/block.
        // 16 MiB safe budget -> 4 MiB KV budget -> 256 physical blocks; max_seq=4096.
        // Static slots for 4096 tokens (~4.19 MB/slot) would be capped at 1 slot,
        // while Paged KV unlocks 256 blocks across up to 64 concurrent logical sequences!
        let blocks = resolve_metal_paged_kv_block_count(
            &[layer],
            KvCacheDtype::Fp8,
            4096,
            16 * 1024 * 1024,
            true,
        );
        assert_eq!(blocks, 256);
        assert_eq!(resolve_metal_paged_max_seqs(blocks, true, 1), 64);
        assert_eq!(resolve_metal_paged_max_seqs(blocks, false, 1), 1);
    }

    #[test]
    fn qwen35_4b_gdn_unlocks_16_slots_on_16gb_gpu_and_respects_tight_vram() {
        use super::{
            PagedKvSlotLedgerInput, resolve_metal_kv_slot_count_for_paged,
            resolve_metal_paged_kv_block_count,
            resolve_metal_paged_max_seqs,
        };
        use crate::runtime::causal_lm::types::{GdnDims, GdnLayer};

        let dummy_lin = || LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; 4],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        let gdn_dims = GdnDims {
            conv_kernel: 4,
            num_k_heads: 16,
            k_head_dim: 128,
            num_v_heads: 32,
            v_head_dim: 128,
        };
        // Qwen3.5-4B hybrid topology: 24 GDN layers + 8 FullAttn layers (kv_heads=4, head_dim=256).
        let mut layers = Vec::with_capacity(32);
        for i in 0..32 {
            let attn = if (i + 1) % 4 == 0 {
                LayerAttention::FullAttn(FullAttnLayer {
                    q_proj: dummy_lin(),
                    k_proj: Some(dummy_lin()),
                    v_proj: Some(dummy_lin()),
                    o_proj: dummy_lin(),
                    q_norm: None,
                    k_norm: None,
                    attn_sinks: None,
                    qsa_indexer: None,
                    kv_source_layer: None,
                    num_kv_heads: 4,
                    head_dim: 256,
                    rotary_dim: 256,
                    is_nope: false,
                    is_sliding: false,
                    sliding_window: None,
                    attn_output_gate: true,
                    rope_theta: 10_000_000.0,
                    rope_scale: 1.0,
                })
            } else {
                LayerAttention::LinearGdn(GdnLayer {
                    slot: i,
                    dims: gdn_dims,
                    in_proj_qkv: dummy_lin(),
                    in_proj_z: dummy_lin(),
                    in_proj_a: dummy_lin(),
                    in_proj_b: dummy_lin(),
                    out_proj: dummy_lin(),
                    conv1d_weight: Vec::new(),
                    a_log: Vec::new(),
                    dt_bias: Vec::new(),
                    norm_weight: Vec::new(),
                })
            };
            layers.push(CausalLayer {
                input_norm: Vec::new(),
                post_attn_norm: Vec::new(),
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                skip_mlp: false,
                gemma4_ple: None,
                attn,
                mlp: MlpBlock::Dense(DenseMlp {
                    gate_proj: dummy_lin(),
                    up_proj: dummy_lin(),
                    down_proj: dummy_lin(),
                }),
            });
        }

        let arch = ModelArchConfig::default();
        let safe_budget_16gb: u64 = 14 * 1024 * 1024 * 1024; // 14.0 GiB safe budget on 16 GB RTX 5080
        let weights_4b: u64 = 3 * 1024 * 1024 * 1024; // ~3.0 GiB Q4_K_M + embed/lm_head
        let max_seq = 16_384usize;

        // Legacy static full-context 25% rule caps Qwen3.5-4B at 8 slots at max_seq=16384.
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, max_seq, safe_budget_16gb, true),
            8
        );
        // With Paged KV eligible, the explicit VRAM ledger safely unlocks 16 slots on 16 GB VRAM.
        let slots_int8 = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: max_seq,
            safe_budget: safe_budget_16gb,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: weights_4b,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: false,
            has_external_tiered_moe: false,
        });
        assert_eq!(slots_int8, 16);
        let blocks = resolve_metal_paged_kv_block_count(
            &layers,
            KvCacheDtype::Int8,
            max_seq,
            safe_budget_16gb,
            true,
        );
        assert!(blocks >= 2048);
        assert_eq!(
            resolve_metal_paged_max_seqs(blocks, true, slots_int8).min(slots_int8),
            16
        );

        // FP16 KV on 16 GB VRAM also fits 16 slots comfortably (~9.5 GB <= 14.0 GiB).
        let slots_fp16 = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Fp16,
            max_seq_len: max_seq,
            safe_budget: safe_budget_16gb,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: weights_4b,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: false,
            has_external_tiered_moe: false,
        });
        assert_eq!(slots_fp16, 16);

        // When Paged KV is disabled (e.g. QSA), stays at conservative static base count (8).
        assert_eq!(
            resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
                arch: &arch,
                layers: &layers,
                kv_cache_dtype: KvCacheDtype::Int8,
                max_seq_len: max_seq,
                safe_budget: safe_budget_16gb,
                slots_compatible: true,
                paged_kv_candidate: false,
                extra_weight_bytes: weights_4b,
                extra_q6k_weight_bytes: 0,
                is_unified_memory: false,
                has_external_tiered_moe: false,
            }),
            8
        );

        // Heavy 14B-scale GDN weights (~10.0 GiB) on 14.0 GiB safe budget must NOT unlock 16 (prevents WDDM OOM).
        let weights_14b: u64 = 10 * 1024 * 1024 * 1024;
        let slots_14b = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: max_seq,
            safe_budget: safe_budget_16gb,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: weights_14b,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: false,
            has_external_tiered_moe: false,
        });
        assert_eq!(slots_14b, 8);
    }

    #[test]
    fn universal_paged_ledger_unlocks_pure_full_attn_and_accounts_q6k_and_swa_init_cap() {
        use super::{PagedKvSlotLedgerInput, resolve_metal_kv_slot_count_for_paged};

        let dummy_lin = || LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; 4],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        // Pure FullAttn model (Llama-3-8B-like: 32 layers, kv_heads=8, head_dim=128, zero GDN layers).
        let layers: Vec<CausalLayer> = (0..32)
            .map(|_| CausalLayer {
                input_norm: Vec::new(),
                post_attn_norm: Vec::new(),
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                skip_mlp: false,
                gemma4_ple: None,
                attn: LayerAttention::FullAttn(FullAttnLayer {
                    q_proj: dummy_lin(),
                    k_proj: Some(dummy_lin()),
                    v_proj: Some(dummy_lin()),
                    o_proj: dummy_lin(),
                    q_norm: None,
                    k_norm: None,
                    attn_sinks: None,
                    qsa_indexer: None,
                    kv_source_layer: None,
                    num_kv_heads: 8,
                    head_dim: 128,
                    rotary_dim: 128,
                    is_nope: false,
                    is_sliding: false,
                    sliding_window: None,
                    attn_output_gate: false,
                    rope_theta: 500_000.0,
                    rope_scale: 1.0,
                }),
                mlp: MlpBlock::Dense(DenseMlp {
                    gate_proj: dummy_lin(),
                    up_proj: dummy_lin(),
                    down_proj: dummy_lin(),
                }),
            })
            .collect();
        let arch = ModelArchConfig::default();
        let safe_budget_16gb: u64 = 14 * 1024 * 1024 * 1024;
        let weights_8b: u64 = 5 * 1024 * 1024 * 1024;
        let max_seq = 32_768usize;

        // Legacy static 25% rule caps 32-layer FullAttn at 1 slot at 32K context.
        assert_eq!(
            resolve_metal_kv_slot_count(&arch, &layers, KvCacheDtype::Int8, max_seq, safe_budget_16gb, true),
            1
        );
        // Universal physical VRAM ledger unlocks 16 slots even with zero GDN layers!
        let unlocked = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: max_seq,
            safe_budget: safe_budget_16gb,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: weights_8b,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: false,
            has_external_tiered_moe: false,
        });
        assert_eq!(unlocked, 16);

        // Q6_K +37% expansion vs +12% reduces safe slots when near VRAM boundary.
        let boundary_weights: u64 = 9_200 * 1024 * 1024;
        let slots_q4k = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: max_seq,
            safe_budget: safe_budget_16gb,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: boundary_weights,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: false,
            has_external_tiered_moe: false,
        });
        let slots_q6k = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: max_seq,
            safe_budget: safe_budget_16gb,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: boundary_weights,
            extra_q6k_weight_bytes: boundary_weights,
            is_unified_memory: false,
            has_external_tiered_moe: false,
        });
        assert!(
            slots_q4k > slots_q6k,
            "Q6_K (+37%) must budget conservatively vs Q4_K (+12%): q4k={slots_q4k}, q6k={slots_q6k}"
        );

        // SWA static KV initial capacity must stay >= min(sliding_window, max_seq_len) even at 16 slots.
        let swa_arch = ModelArchConfig {
            sliding_window: Some(4096),
            layer_types: vec!["sliding_attention".to_owned()],
            ..ModelArchConfig::default()
        };
        let swa_static_16 = super::static_kv_per_slot_bytes_for_slots(
            &swa_arch,
            &layers[..1],
            KvCacheDtype::Fp8,
            32_768,
            16,
        );
        // 1 layer, 8 kv_heads * 128 head_dim * 2 (K+V) * 1B = 2048 B/tok; sw=4096 -> (4096+512)*2048 = 9_437_184 B
        assert!(
            swa_static_16 >= 4096 * 2048,
            "SWA static KV cap must not clamp below sliding_window at 16 slots: got {swa_static_16}"
        );
    }

    #[test]
    fn uma_and_external_tiered_moe_unlock_multi_slot_and_paged_blocks_without_wddm_penalty() {
        use super::{
            PagedKvBlockBudgetInput, PagedKvSlotLedgerInput,
            resolve_metal_kv_slot_count_for_paged, resolve_metal_paged_kv_block_count_with_budget,
        };

        let dummy_lin = || LinearLayer {
            storage: LinearStorage::F32 {
                weights: vec![0.0; 4],
                out_dim: 2,
                in_dim: 2,
                resident: None,
            },
            bias: None,
        };
        let layers: Vec<CausalLayer> = (0..32)
            .map(|_| CausalLayer {
                input_norm: Vec::new(),
                post_attn_norm: Vec::new(),
                attn_post_norm: None,
                mlp_post_norm: None,
                layer_scalar: 1.0,
                skip_mlp: false,
                gemma4_ple: None,
                attn: LayerAttention::FullAttn(FullAttnLayer {
                    q_proj: dummy_lin(),
                    k_proj: Some(dummy_lin()),
                    v_proj: Some(dummy_lin()),
                    o_proj: dummy_lin(),
                    q_norm: None,
                    k_norm: None,
                    attn_sinks: None,
                    qsa_indexer: None,
                    kv_source_layer: None,
                    num_kv_heads: 4,
                    head_dim: 128,
                    rotary_dim: 128,
                    is_nope: false,
                    is_sliding: false,
                    sliding_window: None,
                    attn_output_gate: false,
                    rope_theta: 500_000.0,
                    rope_scale: 1.0,
                }),
                mlp: MlpBlock::Dense(DenseMlp {
                    gate_proj: dummy_lin(),
                    up_proj: dummy_lin(),
                    down_proj: dummy_lin(),
                }),
            })
            .collect();
        let arch = ModelArchConfig::default();
        let gib = 1024_u64 * 1024 * 1024;
        // 16 GiB UMA budget with 11.5 GiB resident weights (~72%):
        // WDDM would deduct 1.5 GiB safety reserve; Metal UMA does not, unlocking 16 slots cleanly.
        let safe_budget = 16 * gib;
        let resident_weights = 11 * gib + 512 * 1024 * 1024;
        let slots_uma = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: 32_768,
            safe_budget,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: resident_weights,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: true,
            has_external_tiered_moe: false,
        });
        assert_eq!(slots_uma, 16);

        // External tiered MoE model whose resident attn+embed+shared weights occupy 88% of safe_budget
        // (14.1 GiB / 16 GiB): old >85% cutoff forced 1 slot and 0 blocks; new balance ledger unlocks >= 8 slots
        // and allocates non-zero Paged KV physical blocks.
        let offload_resident = 14 * gib + 100 * 1024 * 1024;
        let slots_offload = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: 32_768,
            safe_budget,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: offload_resident,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: true,
            has_external_tiered_moe: true,
        });
        assert!(
            slots_offload >= 8,
            "external tiered MoE with ~1.9 GiB remaining UMA headroom should unlock >= 8 slots, got {slots_offload}"
        );
        let blocks_offload = resolve_metal_paged_kv_block_count_with_budget(
            &PagedKvBlockBudgetInput {
                layers: &layers,
                kv_cache_dtype: KvCacheDtype::Int8,
                max_seq_len: 32_768,
                safe_budget,
                slots_compatible: true,
                extra_weight_bytes: offload_resident,
                is_unified_memory: true,
                has_external_tiered_moe: true,
            },
        );
        assert!(
            blocks_offload >= 1024,
            "external tiered MoE with remaining UMA headroom should allocate >= 1024 paged KV blocks, got {blocks_offload}"
        );

        // Exhausted memory balance (resident >= safe_budget) must safely stay at 1 slot & 0 blocks.
        let slots_oom = resolve_metal_kv_slot_count_for_paged(&PagedKvSlotLedgerInput {
            arch: &arch,
            layers: &layers,
            kv_cache_dtype: KvCacheDtype::Int8,
            max_seq_len: 32_768,
            safe_budget,
            slots_compatible: true,
            paged_kv_candidate: true,
            extra_weight_bytes: safe_budget,
            extra_q6k_weight_bytes: 0,
            is_unified_memory: true,
            has_external_tiered_moe: true,
        });
        assert_eq!(slots_oom, 1);
        let blocks_oom = resolve_metal_paged_kv_block_count_with_budget(
            &PagedKvBlockBudgetInput {
                layers: &layers,
                kv_cache_dtype: KvCacheDtype::Int8,
                max_seq_len: 32_768,
                safe_budget,
                slots_compatible: true,
                extra_weight_bytes: safe_budget,
                is_unified_memory: true,
                has_external_tiered_moe: true,
            },
        );
        assert_eq!(blocks_oom, 0);
    }
}
