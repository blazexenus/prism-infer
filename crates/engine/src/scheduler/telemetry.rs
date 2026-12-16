//! L3 Lock-Free Telemetry Collector (`docs/infer/01` & `03` §3.3).
//!
//! Tracks hot-path throughput, MTP speculative acceptance, MoE ExpertCachePool
//! hit rates, and vendor vs. fallback kernel dispatch ratios using `AtomicU64`
//! with `Ordering::Relaxed` (zero contention on decode hot paths).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use prism_hal::DecodeFloorReport;
use serde::Serialize;

const EMA_UNINITIALIZED: u64 = u64::MAX;
const BYTES_PER_GB_F64: f64 = 1_000_000_000.0;

/// Radix prefix cache storage tier for `prism_infer_radix_cache_hits_tokens_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadixCacheTier {
    L1Gpu,
    L2Pinned,
    L3Nvme,
}

impl RadixCacheTier {
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::L1Gpu => "l1_gpu",
            Self::L2Pinned => "l2_pinned",
            Self::L3Nvme => "l3_nvme",
        }
    }
}

const TTFT_BUCKET_BOUNDS_US: [u64; 11] = [
    5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
    10_000_000,
];
const TTFT_BUCKET_LABELS: [&str; 11] = [
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10",
];
const TTFT_BUCKET_LEN: usize = 12;

const TPOT_BUCKET_BOUNDS_US: [u64; 10] = [
    2_000, 5_000, 10_000, 20_000, 35_000, 50_000, 100_000, 250_000, 500_000, 1_000_000,
];
const TPOT_BUCKET_LABELS: [&str; 10] = [
    "0.002", "0.005", "0.01", "0.02", "0.035", "0.05", "0.1", "0.25", "0.5", "1",
];
const TPOT_BUCKET_LEN: usize = 11;

/// Snapshot of lock-free engine telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub mtp_draft_tokens_total: u64,
    pub mtp_accepted_tokens_total: u64,
    pub spec_drafted_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_verify_steps: u64,
    pub spec_verify_time_us: u64,
    pub spec_cold_read_bytes_saved: u64,
    pub spec_naive_cold_read_bytes: u64,
    pub decode_floor_measured_bps: u64,
    pub decode_floor_hardware_bps: u64,
    pub has_decode_floor: bool,
    pub expert_cache_hits_total: u64,
    pub expert_cache_misses_total: u64,
    pub cold_read_bytes_total: u64,
    pub expert_cache_hit_rate_ema_bps: u64,
    pub has_expert_cache_ema: bool,
    pub vendor_gemm_dispatches_total: u64,
    pub fallback_gemm_dispatches_total: u64,
    pub state_pool_blocks_used: u64,
    pub state_pool_blocks_total: u64,
    pub radix_cache_hits_l1_gpu_tokens_total: u64,
    pub radix_cache_hits_l2_pinned_tokens_total: u64,
    pub radix_cache_hits_l3_nvme_tokens_total: u64,
    pub lifo_preemptions_total: u64,
    pub spec_draft_degradations_total: u64,
    pub ttft_ms_sum: u64,
    pub ttft_samples: u64,
    pub ttft_max_ms: u64,
    pub ttft_p50_us: u64,
    pub ttft_p95_us: u64,
    pub ttft_p99_us: u64,
    pub ttft_buckets: [u64; TTFT_BUCKET_LEN],
    pub tpot_us_sum: u64,
    pub tpot_samples: u64,
    pub tpot_max_us: u64,
    pub tpot_p50_us: u64,
    pub tpot_p95_us: u64,
    pub tpot_p99_us: u64,
    pub tpot_buckets: [u64; TPOT_BUCKET_LEN],
}

/// JSON-serializable structured view of [`TelemetrySnapshot`] for `/dashboard/api/snapshot` & `/v1/models`.
#[derive(Debug, Clone, Serialize)]
pub struct TelemetryStructuredSummary {
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub mtp_accept_rate: f64,
    pub spec_avg_accept_len: f64,
    pub expert_cache_hit_rate: f64,
    pub expert_cache_hit_rate_ema: f64,
    pub cold_read_bytes_total: u64,
    pub ttft_samples: u64,
    pub ttft_avg_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub tpot_samples: u64,
    pub tpot_avg_ms: f64,
    pub tpot_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub tpot_p99_ms: f64,
}

impl TelemetrySnapshot {
    #[must_use]
    pub fn mtp_accept_rate(&self) -> f64 {
        if self.mtp_draft_tokens_total == 0 {
            0.0
        } else {
            self.mtp_accepted_tokens_total as f64 / self.mtp_draft_tokens_total as f64
        }
    }

    #[must_use]
    pub fn expert_cache_hit_rate(&self) -> f64 {
        let total = self.expert_cache_hits_total + self.expert_cache_misses_total;
        if total == 0 {
            0.0
        } else {
            self.expert_cache_hits_total as f64 / total as f64
        }
    }

    #[must_use]
    pub fn expert_cache_hit_rate_ema(&self) -> f64 {
        if !self.has_expert_cache_ema {
            0.0
        } else {
            self.expert_cache_hit_rate_ema_bps as f64 / 10_000.0
        }
    }

    #[must_use]
    pub fn avg_ttft_ms(&self) -> f64 {
        if self.ttft_samples == 0 {
            0.0
        } else {
            self.ttft_ms_sum as f64 / self.ttft_samples as f64
        }
    }

    #[must_use]
    pub fn avg_tpot_ms(&self) -> f64 {
        if self.tpot_samples == 0 {
            0.0
        } else {
            (self.tpot_us_sum as f64 / self.tpot_samples as f64) / 1000.0
        }
    }

    #[must_use]
    pub fn ttft_p50_ms(&self) -> f64 {
        self.ttft_p50_us as f64 / 1000.0
    }

    #[must_use]
    pub fn ttft_p95_ms(&self) -> f64 {
        self.ttft_p95_us as f64 / 1000.0
    }

    #[must_use]
    pub fn ttft_p99_ms(&self) -> f64 {
        self.ttft_p99_us as f64 / 1000.0
    }

    #[must_use]
    pub fn tpot_p50_ms(&self) -> f64 {
        self.tpot_p50_us as f64 / 1000.0
    }

    #[must_use]
    pub fn tpot_p95_ms(&self) -> f64 {
        self.tpot_p95_us as f64 / 1000.0
    }

    #[must_use]
    pub fn tpot_p99_ms(&self) -> f64 {
        self.tpot_p99_us as f64 / 1000.0
    }

    #[must_use]
    pub fn structured_summary(&self) -> TelemetryStructuredSummary {
        TelemetryStructuredSummary {
            prefill_tokens_total: self.prefill_tokens_total,
            decode_tokens_total: self.decode_tokens_total,
            mtp_accept_rate: self.mtp_accept_rate(),
            spec_avg_accept_len: self.spec_avg_accept_len(),
            expert_cache_hit_rate: self.expert_cache_hit_rate(),
            expert_cache_hit_rate_ema: self.expert_cache_hit_rate_ema(),
            cold_read_bytes_total: self.cold_read_bytes_total,
            ttft_samples: self.ttft_samples,
            ttft_avg_ms: self.avg_ttft_ms(),
            ttft_p50_ms: self.ttft_p50_ms(),
            ttft_p95_ms: self.ttft_p95_ms(),
            ttft_p99_ms: self.ttft_p99_ms(),
            tpot_samples: self.tpot_samples,
            tpot_avg_ms: self.avg_tpot_ms(),
            tpot_p50_ms: self.tpot_p50_ms(),
            tpot_p95_ms: self.tpot_p95_ms(),
            tpot_p99_ms: self.tpot_p99_ms(),
        }
    }

    /// Mean accepted draft tokens per speculative verification round (`0.0` when no rounds recorded).
    #[must_use]
    pub fn spec_avg_accept_len(&self) -> f64 {
        if self.spec_verify_steps == 0 {
            0.0
        } else {
            self.spec_accepted_tokens as f64 / self.spec_verify_steps as f64
        }
    }

    /// Cold-read reduction multiplier `naive_bytes / actual_union_bytes` (`>= 1.0`, or `0.0` if unset).
    #[must_use]
    pub fn spec_cold_read_reduction_ratio(&self) -> f64 {
        if self.spec_naive_cold_read_bytes == 0 {
            return 0.0;
        }
        let actual = self
            .spec_naive_cold_read_bytes
            .saturating_sub(self.spec_cold_read_bytes_saved);
        if actual == 0 {
            self.spec_naive_cold_read_bytes as f64
        } else {
            self.spec_naive_cold_read_bytes as f64 / actual as f64
        }
    }

    /// Measured decode bandwidth in GB/s recorded via [`TelemetryCollector::record_decode_floor`].
    #[must_use]
    pub fn decode_floor_measured_gbps(&self) -> f64 {
        self.decode_floor_measured_bps as f64 / BYTES_PER_GB_F64
    }

    /// Hardware decode bandwidth floor in GB/s recorded via [`TelemetryCollector::record_decode_floor`].
    #[must_use]
    pub fn decode_floor_hardware_gbps(&self) -> f64 {
        self.decode_floor_hardware_bps as f64 / BYTES_PER_GB_F64
    }

    /// Ratio `measured_gbps / hardware_floor_gbps` (`0.0` if no valid floor has been recorded).
    #[must_use]
    pub fn decode_floor_efficiency_ratio(&self) -> f64 {
        if !self.has_decode_floor || self.decode_floor_hardware_bps == 0 {
            0.0
        } else {
            self.decode_floor_measured_bps as f64 / self.decode_floor_hardware_bps as f64
        }
    }
}

/// Global lock-free telemetry collector shared across L1/L3/L4.
#[derive(Debug, Default)]
pub struct TelemetryCollector {
    prefill_tokens_total: AtomicU64,
    decode_tokens_total: AtomicU64,
    mtp_draft_tokens_total: AtomicU64,
    mtp_accepted_tokens_total: AtomicU64,
    spec_drafted_tokens: AtomicU64,
    spec_accepted_tokens: AtomicU64,
    spec_verify_steps: AtomicU64,
    spec_verify_time_us: AtomicU64,
    spec_cold_read_bytes_saved: AtomicU64,
    spec_naive_cold_read_bytes: AtomicU64,
    decode_floor_measured_bps: AtomicU64,
    decode_floor_hardware_bps: AtomicU64,
    expert_cache_hits_total: AtomicU64,
    expert_cache_misses_total: AtomicU64,
    cold_read_bytes_total: AtomicU64,
    expert_cache_hit_rate_ema_bps: AtomicU64,
    vendor_gemm_dispatches_total: AtomicU64,
    fallback_gemm_dispatches_total: AtomicU64,
    state_pool_blocks_used: AtomicU64,
    state_pool_blocks_total: AtomicU64,
    radix_cache_hits_l1_gpu_tokens_total: AtomicU64,
    radix_cache_hits_l2_pinned_tokens_total: AtomicU64,
    radix_cache_hits_l3_nvme_tokens_total: AtomicU64,
    lifo_preemptions_total: AtomicU64,
    spec_draft_degradations_total: AtomicU64,
    model_expert_cache_hit_ratios: Mutex<BTreeMap<String, f64>>,
    kernel_dispatches_by_path: Mutex<BTreeMap<String, u64>>,
    ttft_ms_sum: AtomicU64,
    ttft_samples: AtomicU64,
    ttft_max_ms: AtomicU64,
    ttft_buckets: [AtomicU64; TTFT_BUCKET_LEN],
    tpot_us_sum: AtomicU64,
    tpot_samples: AtomicU64,
    tpot_max_us: AtomicU64,
    tpot_buckets: [AtomicU64; TPOT_BUCKET_LEN],
}

impl TelemetryCollector {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prefill_tokens_total: AtomicU64::new(0),
            decode_tokens_total: AtomicU64::new(0),
            mtp_draft_tokens_total: AtomicU64::new(0),
            mtp_accepted_tokens_total: AtomicU64::new(0),
            spec_drafted_tokens: AtomicU64::new(0),
            spec_accepted_tokens: AtomicU64::new(0),
            spec_verify_steps: AtomicU64::new(0),
            spec_verify_time_us: AtomicU64::new(0),
            spec_cold_read_bytes_saved: AtomicU64::new(0),
            spec_naive_cold_read_bytes: AtomicU64::new(0),
            decode_floor_measured_bps: AtomicU64::new(0),
            decode_floor_hardware_bps: AtomicU64::new(0),
            expert_cache_hits_total: AtomicU64::new(0),
            expert_cache_misses_total: AtomicU64::new(0),
            cold_read_bytes_total: AtomicU64::new(0),
            expert_cache_hit_rate_ema_bps: AtomicU64::new(EMA_UNINITIALIZED),
            vendor_gemm_dispatches_total: AtomicU64::new(0),
            fallback_gemm_dispatches_total: AtomicU64::new(0),
            state_pool_blocks_used: AtomicU64::new(0),
            state_pool_blocks_total: AtomicU64::new(0),
            radix_cache_hits_l1_gpu_tokens_total: AtomicU64::new(0),
            radix_cache_hits_l2_pinned_tokens_total: AtomicU64::new(0),
            radix_cache_hits_l3_nvme_tokens_total: AtomicU64::new(0),
            lifo_preemptions_total: AtomicU64::new(0),
            spec_draft_degradations_total: AtomicU64::new(0),
            model_expert_cache_hit_ratios: Mutex::new(BTreeMap::new()),
            kernel_dispatches_by_path: Mutex::new(BTreeMap::new()),
            ttft_ms_sum: AtomicU64::new(0),
            ttft_samples: AtomicU64::new(0),
            ttft_max_ms: AtomicU64::new(0),
            ttft_buckets: [const { AtomicU64::new(0) }; TTFT_BUCKET_LEN],
            tpot_us_sum: AtomicU64::new(0),
            tpot_samples: AtomicU64::new(0),
            tpot_max_us: AtomicU64::new(0),
            tpot_buckets: [const { AtomicU64::new(0) }; TPOT_BUCKET_LEN],
        }
    }

    pub fn record_prefill_tokens(&self, count: u64) {
        self.prefill_tokens_total.fetch_add(count, Ordering::Relaxed);
    }

    pub fn record_decode_tokens(&self, count: u64) {
        self.decode_tokens_total.fetch_add(count, Ordering::Relaxed);
    }

    pub fn record_mtp_step(&self, drafted: u64, accepted: u64) {
        self.mtp_draft_tokens_total.fetch_add(drafted, Ordering::Relaxed);
        self.mtp_accepted_tokens_total.fetch_add(accepted, Ordering::Relaxed);
    }

    /// Records one `Prism-SpecOffload` verification round (drafted/accepted tokens and verify latency).
    pub fn record_spec_step(&self, drafted: u64, accepted: u64, verify_time_us: u64) {
        if drafted > 0 {
            self.spec_drafted_tokens.fetch_add(drafted, Ordering::Relaxed);
        }
        if accepted > 0 {
            self.spec_accepted_tokens.fetch_add(accepted, Ordering::Relaxed);
        }
        self.spec_verify_steps.fetch_add(1, Ordering::Relaxed);
        if verify_time_us > 0 {
            self.spec_verify_time_us.fetch_add(verify_time_us, Ordering::Relaxed);
        }
    }

    /// Records Expert Union cold-read byte savings vs naive per-token reads.
    pub fn record_spec_cold_read_savings(&self, saved_bytes: u64, naive_bytes: u64) {
        if saved_bytes > 0 {
            self.spec_cold_read_bytes_saved
                .fetch_add(saved_bytes, Ordering::Relaxed);
        }
        if naive_bytes > 0 {
            self.spec_naive_cold_read_bytes
                .fetch_add(naive_bytes, Ordering::Relaxed);
        }
    }

    /// Records the latest [`DecodeFloorReport`] into the hardware decode floor ledger.
    pub fn record_decode_floor(&self, report: DecodeFloorReport) {
        let measured_bps = gbps_to_bps_u64(report.measured_gbps);
        let floor_bps = gbps_to_bps_u64(report.hardware_floor_gbps);
        self.decode_floor_measured_bps.store(measured_bps, Ordering::Relaxed);
        self.decode_floor_hardware_bps.store(floor_bps, Ordering::Relaxed);
    }

    pub fn record_expert_cache(&self, hits: u64, misses: u64) {
        self.record_expert_cache_with_cold_bytes(hits, misses, 0);
    }

    pub fn record_cold_read_bytes(&self, bytes: u64) {
        if bytes > 0 {
            self.cold_read_bytes_total.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub fn record_expert_cache_with_cold_bytes(&self, hits: u64, misses: u64, cold_bytes: u64) {
        if hits > 0 {
            self.expert_cache_hits_total.fetch_add(hits, Ordering::Relaxed);
        }
        if misses > 0 {
            self.expert_cache_misses_total.fetch_add(misses, Ordering::Relaxed);
        }
        if cold_bytes > 0 {
            self.cold_read_bytes_total.fetch_add(cold_bytes, Ordering::Relaxed);
        }
        let total = hits.saturating_add(misses);
        if let Some(raw_bps) = hits.saturating_mul(10_000).checked_div(total) {
            let sample_bps = raw_bps.min(10_000);
            let mut cur = self.expert_cache_hit_rate_ema_bps.load(Ordering::Relaxed);
            loop {
                let next = if cur == EMA_UNINITIALIZED {
                    sample_bps
                } else {
                    (cur.saturating_mul(3).saturating_add(sample_bps)) / 4
                };
                match self.expert_cache_hit_rate_ema_bps.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
        }
    }

    pub fn record_gemm_dispatch(&self, vendor: bool) {
        if vendor {
            self.vendor_gemm_dispatches_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.fallback_gemm_dispatches_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records the live KV/state pool block occupancy (`used` / `total`).
    pub fn record_state_pool_blocks(&self, used: u64, total: u64) {
        self.state_pool_blocks_used.store(used, Ordering::Relaxed);
        self.state_pool_blocks_total.store(total, Ordering::Relaxed);
    }

    /// Records Radix prefix cache hit tokens for a specific storage tier.
    pub fn record_radix_cache_hits(&self, tier: RadixCacheTier, tokens: u64) {
        if tokens == 0 {
            return;
        }
        match tier {
            RadixCacheTier::L1Gpu => {
                self.radix_cache_hits_l1_gpu_tokens_total
                    .fetch_add(tokens, Ordering::Relaxed);
            }
            RadixCacheTier::L2Pinned => {
                self.radix_cache_hits_l2_pinned_tokens_total
                    .fetch_add(tokens, Ordering::Relaxed);
            }
            RadixCacheTier::L3Nvme => {
                self.radix_cache_hits_l3_nvme_tokens_total
                    .fetch_add(tokens, Ordering::Relaxed);
            }
        }
    }

    /// Records LIFO preemption events executed under memory pressure.
    pub fn record_lifo_preemptions(&self, count: u64) {
        if count > 0 {
            self.lifo_preemptions_total.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Records a per-model MoE expert cache hit ratio in `[0.0, 1.0]`.
    pub fn record_model_expert_cache_hit_ratio(&self, model_id: &str, hit_ratio: f64) {
        let clamped = if hit_ratio.is_finite() {
            hit_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sanitized = sanitize_prom_label(model_id);
        let mut guard = self
            .model_expert_cache_hit_ratios
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(sanitized, clamped);
    }

    /// Removes a per-model MoE expert cache hit ratio gauge when a model is unloaded.
    pub fn remove_model_expert_cache_hit_ratio(&self, model_id: &str) {
        let sanitized = sanitize_prom_label(model_id);
        let mut guard = self
            .model_expert_cache_hit_ratios
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(&sanitized);
    }

    /// Returns a cloned snapshot of per-model expert cache hit ratios.
    #[must_use]
    pub fn model_expert_cache_hit_ratios(&self) -> BTreeMap<String, f64> {
        self.model_expert_cache_hit_ratios
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Records kernel dispatches by execution path label (e.g. `vendor`, `fallback`, `metal_graph`).
    pub fn record_kernel_dispatch(&self, path: &str, count: u64) {
        if count == 0 {
            return;
        }
        match path {
            "vendor" => {
                self.vendor_gemm_dispatches_total
                    .fetch_add(count, Ordering::Relaxed);
            }
            "fallback" => {
                self.fallback_gemm_dispatches_total
                    .fetch_add(count, Ordering::Relaxed);
            }
            other => {
                let sanitized = sanitize_prom_label(other);
                let mut guard = self
                    .kernel_dispatches_by_path
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let entry = guard.entry(sanitized).or_insert(0);
                *entry = entry.saturating_add(count);
            }
        }
    }

    /// Records an explicit speculative draft source degradation (e.g. `eagle3_tree` -> `prompt_lookup`).
    pub fn record_spec_draft_degradation(&self) {
        self.spec_draft_degradations_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_ttft_ms(&self, ms: u64) {
        self.ttft_ms_sum.fetch_add(ms, Ordering::Relaxed);
        self.ttft_samples.fetch_add(1, Ordering::Relaxed);
        self.ttft_max_ms.fetch_max(ms, Ordering::Relaxed);
        let us = ms.saturating_mul(1_000);
        let bucket = bucket_index(us, &TTFT_BUCKET_BOUNDS_US);
        self.ttft_buckets[bucket].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tpot_us(&self, us: u64) {
        self.tpot_us_sum.fetch_add(us, Ordering::Relaxed);
        self.tpot_samples.fetch_add(1, Ordering::Relaxed);
        self.tpot_max_us.fetch_max(us, Ordering::Relaxed);
        let bucket = bucket_index(us, &TPOT_BUCKET_BOUNDS_US);
        self.tpot_buckets[bucket].fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> TelemetrySnapshot {
        let raw_ema = self.expert_cache_hit_rate_ema_bps.load(Ordering::Relaxed);
        let floor_hw = self.decode_floor_hardware_bps.load(Ordering::Relaxed);
        let ttft_max_ms = self.ttft_max_ms.load(Ordering::Relaxed);
        let tpot_max_us = self.tpot_max_us.load(Ordering::Relaxed);
        let mut ttft_buckets = [0u64; TTFT_BUCKET_LEN];
        for (dst, src) in ttft_buckets.iter_mut().zip(self.ttft_buckets.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        let mut tpot_buckets = [0u64; TPOT_BUCKET_LEN];
        for (dst, src) in tpot_buckets.iter_mut().zip(self.tpot_buckets.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        let ttft_max_us = ttft_max_ms.saturating_mul(1_000);
        TelemetrySnapshot {
            prefill_tokens_total: self.prefill_tokens_total.load(Ordering::Relaxed),
            decode_tokens_total: self.decode_tokens_total.load(Ordering::Relaxed),
            mtp_draft_tokens_total: self.mtp_draft_tokens_total.load(Ordering::Relaxed),
            mtp_accepted_tokens_total: self.mtp_accepted_tokens_total.load(Ordering::Relaxed),
            spec_drafted_tokens: self.spec_drafted_tokens.load(Ordering::Relaxed),
            spec_accepted_tokens: self.spec_accepted_tokens.load(Ordering::Relaxed),
            spec_verify_steps: self.spec_verify_steps.load(Ordering::Relaxed),
            spec_verify_time_us: self.spec_verify_time_us.load(Ordering::Relaxed),
            spec_cold_read_bytes_saved: self.spec_cold_read_bytes_saved.load(Ordering::Relaxed),
            spec_naive_cold_read_bytes: self.spec_naive_cold_read_bytes.load(Ordering::Relaxed),
            decode_floor_measured_bps: self.decode_floor_measured_bps.load(Ordering::Relaxed),
            decode_floor_hardware_bps: floor_hw,
            has_decode_floor: floor_hw > 0,
            expert_cache_hits_total: self.expert_cache_hits_total.load(Ordering::Relaxed),
            expert_cache_misses_total: self.expert_cache_misses_total.load(Ordering::Relaxed),
            cold_read_bytes_total: self.cold_read_bytes_total.load(Ordering::Relaxed),
            expert_cache_hit_rate_ema_bps: if raw_ema == EMA_UNINITIALIZED {
                0
            } else {
                raw_ema
            },
            has_expert_cache_ema: raw_ema != EMA_UNINITIALIZED,
            vendor_gemm_dispatches_total: self.vendor_gemm_dispatches_total.load(Ordering::Relaxed),
            fallback_gemm_dispatches_total: self.fallback_gemm_dispatches_total.load(Ordering::Relaxed),
            state_pool_blocks_used: self.state_pool_blocks_used.load(Ordering::Relaxed),
            state_pool_blocks_total: self.state_pool_blocks_total.load(Ordering::Relaxed),
            radix_cache_hits_l1_gpu_tokens_total: self
                .radix_cache_hits_l1_gpu_tokens_total
                .load(Ordering::Relaxed),
            radix_cache_hits_l2_pinned_tokens_total: self
                .radix_cache_hits_l2_pinned_tokens_total
                .load(Ordering::Relaxed),
            radix_cache_hits_l3_nvme_tokens_total: self
                .radix_cache_hits_l3_nvme_tokens_total
                .load(Ordering::Relaxed),
            lifo_preemptions_total: self.lifo_preemptions_total.load(Ordering::Relaxed),
            spec_draft_degradations_total: self.spec_draft_degradations_total.load(Ordering::Relaxed),
            ttft_ms_sum: self.ttft_ms_sum.load(Ordering::Relaxed),
            ttft_samples: self.ttft_samples.load(Ordering::Relaxed),
            ttft_max_ms,
            ttft_p50_us: histogram_quantile_us(&ttft_buckets, &TTFT_BUCKET_BOUNDS_US, ttft_max_us, 0.50),
            ttft_p95_us: histogram_quantile_us(&ttft_buckets, &TTFT_BUCKET_BOUNDS_US, ttft_max_us, 0.95),
            ttft_p99_us: histogram_quantile_us(&ttft_buckets, &TTFT_BUCKET_BOUNDS_US, ttft_max_us, 0.99),
            ttft_buckets,
            tpot_us_sum: self.tpot_us_sum.load(Ordering::Relaxed),
            tpot_samples: self.tpot_samples.load(Ordering::Relaxed),
            tpot_max_us,
            tpot_p50_us: histogram_quantile_us(&tpot_buckets, &TPOT_BUCKET_BOUNDS_US, tpot_max_us, 0.50),
            tpot_p95_us: histogram_quantile_us(&tpot_buckets, &TPOT_BUCKET_BOUNDS_US, tpot_max_us, 0.95),
            tpot_p99_us: histogram_quantile_us(&tpot_buckets, &TPOT_BUCKET_BOUNDS_US, tpot_max_us, 0.99),
            tpot_buckets,
        }
    }

    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let s = self.snapshot();
        let mut out = format!(
            "# HELP prism_infer_tokens_total Total tokens processed by phase.\n\
             # TYPE prism_infer_tokens_total counter\n\
             prism_infer_tokens_total{{phase=\"prefill\"}} {}\n\
             prism_infer_tokens_total{{phase=\"decode\"}} {}\n\
             # HELP prism_infer_mtp_accept_rate Native MTP speculative acceptance ratio.\n\
             # TYPE prism_infer_mtp_accept_rate gauge\n\
             prism_infer_mtp_accept_rate {:.4}\n\
             # HELP prism_infer_spec_drafted_tokens_total Total speculative draft tokens proposed.\n\
             # TYPE prism_infer_spec_drafted_tokens_total counter\n\
             prism_infer_spec_drafted_tokens_total {}\n\
             # HELP prism_infer_spec_accepted_tokens_total Total speculative draft tokens accepted.\n\
             # TYPE prism_infer_spec_accepted_tokens_total counter\n\
             prism_infer_spec_accepted_tokens_total {}\n\
             # HELP prism_infer_spec_avg_accept_len Mean accepted draft tokens per verification step.\n\
             # TYPE prism_infer_spec_avg_accept_len gauge\n\
             prism_infer_spec_avg_accept_len {:.4}\n\
             # HELP prism_infer_spec_verify_time_us_total Cumulative speculative verification time in microseconds.\n\
             # TYPE prism_infer_spec_verify_time_us_total counter\n\
             prism_infer_spec_verify_time_us_total {}\n\
             # HELP prism_infer_spec_cold_read_bytes_saved_total Cold expert read bytes saved by Expert Union deduplication.\n\
             # TYPE prism_infer_spec_cold_read_bytes_saved_total counter\n\
             prism_infer_spec_cold_read_bytes_saved_total {}\n\
             # HELP prism_infer_spec_cold_read_reduction_ratio Cold-read byte reduction factor from Expert Union deduplication.\n\
             # TYPE prism_infer_spec_cold_read_reduction_ratio gauge\n\
             prism_infer_spec_cold_read_reduction_ratio {:.4}\n\
             # HELP prism_infer_decode_floor_measured_gbps Measured decode bandwidth in GB/s.\n\
             # TYPE prism_infer_decode_floor_measured_gbps gauge\n\
             prism_infer_decode_floor_measured_gbps {:.4}\n\
             # HELP prism_infer_decode_floor_hardware_gbps Hardware memory bandwidth floor in GB/s.\n\
             # TYPE prism_infer_decode_floor_hardware_gbps gauge\n\
             prism_infer_decode_floor_hardware_gbps {:.4}\n\
             # HELP prism_infer_decode_floor_efficiency_ratio Ratio of measured decode bandwidth to hardware floor.\n\
             # TYPE prism_infer_decode_floor_efficiency_ratio gauge\n\
             prism_infer_decode_floor_efficiency_ratio {:.4}\n\
             # HELP prism_infer_expert_cache_hit_rate MoE VRAM ExpertCachePool hit ratio.\n\
             # TYPE prism_infer_expert_cache_hit_rate gauge\n\
             prism_infer_expert_cache_hit_rate {:.4}\n\
             # HELP prism_infer_expert_cache_hit_rate_ema MoE VRAM ExpertCachePool smoothed hit rate EMA.\n\
             # TYPE prism_infer_expert_cache_hit_rate_ema gauge\n\
             prism_infer_expert_cache_hit_rate_ema {:.4}\n\
             # HELP prism_infer_cold_read_bytes_total Total MoE expert cold-read bytes fetched on cache misses.\n\
             # TYPE prism_infer_cold_read_bytes_total counter\n\
             prism_infer_cold_read_bytes_total {}\n\
             # HELP prism_infer_gemm_dispatches_total GEMM dispatches by vendor vs fallback path.\n\
             # TYPE prism_infer_gemm_dispatches_total counter\n\
             prism_infer_gemm_dispatches_total{{path=\"vendor\"}} {}\n\
             prism_infer_gemm_dispatches_total{{path=\"fallback\"}} {}\n\
             # HELP prism_infer_kernel_dispatches_total Kernel dispatches by execution path.\n\
             # TYPE prism_infer_kernel_dispatches_total counter\n\
             prism_infer_kernel_dispatches_total{{path=\"vendor\"}} {}\n\
             prism_infer_kernel_dispatches_total{{path=\"fallback\"}} {}\n\
             # HELP prism_infer_state_pool_blocks_used Number of KV/state pool blocks currently in use.\n\
             # TYPE prism_infer_state_pool_blocks_used gauge\n\
             prism_infer_state_pool_blocks_used {}\n\
             # HELP prism_infer_state_pool_blocks_total Total capacity of KV/state pool blocks.\n\
             # TYPE prism_infer_state_pool_blocks_total gauge\n\
             prism_infer_state_pool_blocks_total {}\n\
             # HELP prism_infer_radix_cache_hits_tokens_total Total Radix prefix cache hit tokens by storage tier.\n\
             # TYPE prism_infer_radix_cache_hits_tokens_total counter\n\
             prism_infer_radix_cache_hits_tokens_total{{tier=\"l1_gpu\"}} {}\n\
             prism_infer_radix_cache_hits_tokens_total{{tier=\"l2_pinned\"}} {}\n\
             prism_infer_radix_cache_hits_tokens_total{{tier=\"l3_nvme\"}} {}\n\
             # HELP prism_infer_lifo_preemptions_total Total LIFO request preemptions triggered under memory pressure.\n\
             # TYPE prism_infer_lifo_preemptions_total counter\n\
             prism_infer_lifo_preemptions_total {}\n\
             # HELP prism_infer_spec_draft_degradations_total Explicit speculative draft source degradations.\n\
             # TYPE prism_infer_spec_draft_degradations_total counter\n\
             prism_infer_spec_draft_degradations_total {}\n\
             # HELP prism_infer_ttft_avg_ms Running average time-to-first-token in milliseconds.\n\
             # TYPE prism_infer_ttft_avg_ms gauge\n\
             prism_infer_ttft_avg_ms {:.2}\n\
             # HELP prism_infer_tpot_avg_ms Running average time-per-output-token in milliseconds.\n\
             # TYPE prism_infer_tpot_avg_ms gauge\n\
             prism_infer_tpot_avg_ms {:.3}\n",
            s.prefill_tokens_total,
            s.decode_tokens_total,
            s.mtp_accept_rate(),
            s.spec_drafted_tokens,
            s.spec_accepted_tokens,
            s.spec_avg_accept_len(),
            s.spec_verify_time_us,
            s.spec_cold_read_bytes_saved,
            s.spec_cold_read_reduction_ratio(),
            s.decode_floor_measured_gbps(),
            s.decode_floor_hardware_gbps(),
            s.decode_floor_efficiency_ratio(),
            s.expert_cache_hit_rate(),
            s.expert_cache_hit_rate_ema(),
            s.cold_read_bytes_total,
            s.vendor_gemm_dispatches_total,
            s.fallback_gemm_dispatches_total,
            s.vendor_gemm_dispatches_total,
            s.fallback_gemm_dispatches_total,
            s.state_pool_blocks_used,
            s.state_pool_blocks_total,
            s.radix_cache_hits_l1_gpu_tokens_total,
            s.radix_cache_hits_l2_pinned_tokens_total,
            s.radix_cache_hits_l3_nvme_tokens_total,
            s.lifo_preemptions_total,
            s.spec_draft_degradations_total,
            s.avg_ttft_ms(),
            s.avg_tpot_ms(),
        );
        {
            let extra_paths = self
                .kernel_dispatches_by_path
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (path, count) in extra_paths.iter() {
                out.push_str(&format!(
                    "prism_infer_kernel_dispatches_total{{path=\"{path}\"}} {count}\n"
                ));
            }
        }
        out.push_str(
            "# HELP prism_infer_expert_cache_hit_ratio MoE expert cache hit ratio per model.\n\
             # TYPE prism_infer_expert_cache_hit_ratio gauge\n",
        );
        {
            let per_model = self
                .model_expert_cache_hit_ratios
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (model, ratio) in per_model.iter() {
                out.push_str(&format!(
                    "prism_infer_expert_cache_hit_ratio{{model=\"{model}\"}} {ratio:.4}\n"
                ));
            }
        }
        append_prometheus_histogram(
            &mut out,
            "prism_infer_ttft_seconds",
            "Time to first token in seconds.",
            &TTFT_BUCKET_LABELS,
            &s.ttft_buckets,
            s.ttft_ms_sum as f64 / 1000.0,
            s.ttft_samples,
        );
        append_prometheus_histogram(
            &mut out,
            "prism_infer_tpot_seconds",
            "Time per output token in seconds.",
            &TPOT_BUCKET_LABELS,
            &s.tpot_buckets,
            s.tpot_us_sum as f64 / 1_000_000.0,
            s.tpot_samples,
        );
        out
    }
}

fn sanitize_prom_label(raw: &str) -> String {
    raw.chars()
        .filter(|c| !matches!(c, '"' | '\\' | '\n' | '\r'))
        .collect()
}

fn bucket_index(value_us: u64, bounds_us: &[u64]) -> usize {
    for (idx, &bound) in bounds_us.iter().enumerate() {
        if value_us <= bound {
            return idx;
        }
    }
    bounds_us.len()
}

fn histogram_quantile_us(
    buckets: &[u64],
    bounds_us: &[u64],
    max_observed_us: u64,
    quantile: f64,
) -> u64 {
    let total: u64 = buckets.iter().sum();
    if total == 0 {
        return 0;
    }
    let q = quantile.clamp(0.0, 1.0);
    let rank = q * total as f64;
    let mut cum = 0u64;
    for (idx, &cnt) in buckets.iter().enumerate() {
        let prev_cum = cum;
        cum = cum.saturating_add(cnt);
        if (cum as f64) >= rank {
            let prev_bound = if idx == 0 {
                0.0
            } else {
                bounds_us[idx - 1] as f64
            };
            let upper_bound = if idx < bounds_us.len() {
                bounds_us[idx] as f64
            } else {
                let last = *bounds_us.last().unwrap_or(&0) as f64;
                (max_observed_us as f64).max(last)
            };
            let bucket_count = (cnt as f64).max(1.0);
            let frac = ((rank - prev_cum as f64) / bucket_count).clamp(0.0, 1.0);
            return (prev_bound + frac * (upper_bound - prev_bound)).round() as u64;
        }
    }
    max_observed_us
}

fn append_prometheus_histogram(
    out: &mut String,
    name: &str,
    help: &str,
    labels: &[&str],
    buckets: &[u64],
    sum_seconds: f64,
    total_count: u64,
) {
    out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
    let mut cum = 0u64;
    for (label, &cnt) in labels.iter().zip(buckets.iter()) {
        cum = cum.saturating_add(cnt);
        out.push_str(&format!("{name}_bucket{{le=\"{label}\"}} {cum}\n"));
    }
    let inf_count = cum.saturating_add(*buckets.last().unwrap_or(&0)).max(total_count);
    out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {inf_count}\n"));
    out.push_str(&format!("{name}_sum {sum_seconds:.6}\n"));
    out.push_str(&format!("{name}_count {total_count}\n"));
}

fn gbps_to_bps_u64(gbps: f64) -> u64 {
    if !gbps.is_finite() || gbps <= 0.0 {
        return 0;
    }
    let scaled = (gbps * BYTES_PER_GB_F64).round();
    if !scaled.is_finite() || scaled <= 0.0 {
        0
    } else if scaled >= (u64::MAX as f64) {
        u64::MAX
    } else {
        scaled as u64
    }
}

/// Process-wide singleton telemetry collector for `prism`.
pub fn global_telemetry() -> &'static TelemetryCollector {
    static TELEMETRY: TelemetryCollector = TelemetryCollector::new();
    &TELEMETRY
}

#[cfg(test)]
mod tests {
    use super::TelemetryCollector;

    #[test]
    fn tracks_cold_read_bytes_and_hit_rate_ema_accurately() {
        let tc = TelemetryCollector::new();
        assert!(!tc.snapshot().has_expert_cache_ema);
        assert_eq!(tc.snapshot().cold_read_bytes_total, 0);

        // First step: 3 hits, 1 miss -> 0.75 (7500 bps)
        tc.record_expert_cache_with_cold_bytes(3, 1, 4096);
        let s1 = tc.snapshot();
        assert!(s1.has_expert_cache_ema);
        assert_eq!(s1.cold_read_bytes_total, 4096);
        assert!((s1.expert_cache_hit_rate_ema() - 0.75).abs() < 1e-6);

        // Second step: 0 hits, 4 misses -> 0.0 sample; EMA = 0.75 * 0.75 + 0.25 * 0.0 = 0.5625
        tc.record_expert_cache_with_cold_bytes(0, 4, 16_384);
        let s2 = tc.snapshot();
        assert_eq!(s2.cold_read_bytes_total, 20_480);
        assert!((s2.expert_cache_hit_rate_ema() - 0.5625).abs() < 1e-4);

        let prom = tc.render_prometheus();
        assert!(prom.contains("prism_infer_cold_read_bytes_total 20480"));
        assert!(prom.contains("prism_infer_expert_cache_hit_rate_ema 0.5625"));
    }

    #[test]
    fn tracks_spec_offload_metrics_and_decode_floor_ledger() {
        use prism_hal::DecodeFloorReport;

        let tc = TelemetryCollector::new();
        tc.record_spec_step(4, 3, 120);
        tc.record_spec_step(4, 1, 80);
        tc.record_spec_cold_read_savings(60_000, 100_000);
        tc.record_decode_floor(DecodeFloorReport::new(36.0, 48.0));

        let snap = tc.snapshot();
        assert_eq!(snap.spec_drafted_tokens, 8);
        assert_eq!(snap.spec_accepted_tokens, 4);
        assert_eq!(snap.spec_verify_steps, 2);
        assert_eq!(snap.spec_verify_time_us, 200);
        assert!((snap.spec_avg_accept_len() - 2.0).abs() < 1e-6);
        assert_eq!(snap.spec_cold_read_bytes_saved, 60_000);
        assert!((snap.spec_cold_read_reduction_ratio() - 2.5).abs() < 1e-6);
        assert!((snap.decode_floor_efficiency_ratio() - 0.75).abs() < 1e-6);

        let prom = tc.render_prometheus();
        assert!(prom.contains("prism_infer_spec_drafted_tokens_total 8"));
        assert!(prom.contains("prism_infer_spec_accepted_tokens_total 4"));
        assert!(prom.contains("prism_infer_spec_avg_accept_len 2.0000"));
        assert!(prom.contains("prism_infer_spec_cold_read_reduction_ratio 2.5000"));
        assert!(prom.contains("prism_infer_decode_floor_efficiency_ratio 0.7500"));
    }

    #[test]
    fn computes_ttft_tpot_quantiles_and_prometheus_histograms() {
        let tc = TelemetryCollector::new();
        for ms in [10u64, 20, 30, 40, 50, 60, 70, 80, 90, 500] {
            tc.record_ttft_ms(ms);
        }
        for us in [4_000u64, 6_000, 8_000, 12_000, 15_000, 20_000, 30_000, 40_000, 45_000, 200_000] {
            tc.record_tpot_us(us);
        }
        let snap = tc.snapshot();
        assert!(snap.ttft_p50_ms() >= 40.0 && snap.ttft_p50_ms() <= 100.0);
        assert!(snap.ttft_p99_ms() >= snap.ttft_p95_ms());
        assert!(snap.ttft_p99_ms() >= 250.0);
        assert!(snap.tpot_p99_ms() >= snap.tpot_p95_ms());
        assert!(snap.tpot_p99_ms() >= 100.0);

        let summary = snap.structured_summary();
        assert_eq!(summary.ttft_samples, 10);
        assert_eq!(summary.tpot_samples, 10);

        let prom = tc.render_prometheus();
        assert!(prom.contains("prism_infer_ttft_seconds_bucket{le=\"0.05\"}"));
        assert!(prom.contains("prism_infer_ttft_seconds_bucket{le=\"+Inf\"} 10"));
        assert!(prom.contains("prism_infer_ttft_seconds_count 10"));
        assert!(prom.contains("prism_infer_tpot_seconds_bucket{le=\"0.02\"}"));
        assert!(prom.contains("prism_infer_tpot_seconds_bucket{le=\"+Inf\"} 10"));
        assert!(prom.contains("prism_infer_tpot_seconds_count 10"));
    }

    #[test]
    fn renders_state_pool_radix_tiers_lifo_per_model_expert_ratio_and_kernel_dispatches() {
        use super::RadixCacheTier;

        let tc = TelemetryCollector::new();
        tc.record_state_pool_blocks(12, 64);
        tc.record_radix_cache_hits(RadixCacheTier::L1Gpu, 128);
        tc.record_radix_cache_hits(RadixCacheTier::L2Pinned, 256);
        tc.record_radix_cache_hits(RadixCacheTier::L3Nvme, 512);
        tc.record_lifo_preemptions(3);
        tc.record_model_expert_cache_hit_ratio("qwen3-moe", 0.875);
        tc.record_gemm_dispatch(true);
        tc.record_gemm_dispatch(false);
        tc.record_kernel_dispatch("metal_graph", 7);

        let prom = tc.render_prometheus();
        assert!(prom.contains("prism_infer_state_pool_blocks_used 12"));
        assert!(prom.contains("prism_infer_state_pool_blocks_total 64"));
        assert!(prom.contains("prism_infer_radix_cache_hits_tokens_total{tier=\"l1_gpu\"} 128"));
        assert!(prom.contains("prism_infer_radix_cache_hits_tokens_total{tier=\"l2_pinned\"} 256"));
        assert!(prom.contains("prism_infer_radix_cache_hits_tokens_total{tier=\"l3_nvme\"} 512"));
        assert!(prom.contains("prism_infer_lifo_preemptions_total 3"));
        assert!(prom.contains("prism_infer_expert_cache_hit_ratio{model=\"qwen3-moe\"} 0.8750"));
        assert!(prom.contains("prism_infer_gemm_dispatches_total{path=\"vendor\"} 1"));
        assert!(prom.contains("prism_infer_gemm_dispatches_total{path=\"fallback\"} 1"));
        assert!(prom.contains("prism_infer_kernel_dispatches_total{path=\"vendor\"} 1"));
        assert!(prom.contains("prism_infer_kernel_dispatches_total{path=\"fallback\"} 1"));
        assert!(prom.contains("prism_infer_kernel_dispatches_total{path=\"metal_graph\"} 7"));

        tc.remove_model_expert_cache_hit_ratio("qwen3-moe");
        assert!(!tc.render_prometheus().contains("qwen3-moe"));
    }
}
