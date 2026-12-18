//! L3 Lock-Free Telemetry Collector (`docs/infer/01` & `03` §3.3).
//!
//! Tracks hot-path throughput, MTP speculative acceptance, MoE ExpertCachePool
//! hit rates, and vendor vs. fallback kernel dispatch ratios using `AtomicU64`
//! with `Ordering::Relaxed` (zero contention on decode hot paths).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use prism_hal::DecodeFloorReport;
use serde::Serialize;


mod buckets;

use self::buckets::{
    MetricsBucket, TPOT_BUCKET_LABELS, TPOT_BUCKET_LEN, TTFT_BUCKET_LABELS, TTFT_BUCKET_LEN,
    append_prometheus_histogram,
    gbps_to_bps_u64, sanitize_prom_label,
};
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

/// Global lock-free telemetry collector shared across L1/L3/L4 with optional per-model buckets.
#[derive(Debug, Default)]
pub struct TelemetryCollector {
    global: MetricsBucket,
    spec_drafted_tokens: AtomicU64,
    spec_accepted_tokens: AtomicU64,
    spec_verify_steps: AtomicU64,
    spec_verify_time_us: AtomicU64,
    spec_cold_read_bytes_saved: AtomicU64,
    spec_naive_cold_read_bytes: AtomicU64,
    decode_floor_measured_bps: AtomicU64,
    decode_floor_hardware_bps: AtomicU64,
    vendor_gemm_dispatches_total: AtomicU64,
    fallback_gemm_dispatches_total: AtomicU64,
    spec_draft_degradations_total: AtomicU64,
    model_expert_cache_hit_ratios: Mutex<BTreeMap<String, f64>>,
    kernel_dispatches_by_path: Mutex<BTreeMap<String, u64>>,
    model_buckets: Mutex<BTreeMap<String, Arc<MetricsBucket>>>,
}

impl TelemetryCollector {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            global: MetricsBucket::new(),
            spec_drafted_tokens: AtomicU64::new(0),
            spec_accepted_tokens: AtomicU64::new(0),
            spec_verify_steps: AtomicU64::new(0),
            spec_verify_time_us: AtomicU64::new(0),
            spec_cold_read_bytes_saved: AtomicU64::new(0),
            spec_naive_cold_read_bytes: AtomicU64::new(0),
            decode_floor_measured_bps: AtomicU64::new(0),
            decode_floor_hardware_bps: AtomicU64::new(0),
            vendor_gemm_dispatches_total: AtomicU64::new(0),
            fallback_gemm_dispatches_total: AtomicU64::new(0),
            spec_draft_degradations_total: AtomicU64::new(0),
            model_expert_cache_hit_ratios: Mutex::new(BTreeMap::new()),
            kernel_dispatches_by_path: Mutex::new(BTreeMap::new()),
            model_buckets: Mutex::new(BTreeMap::new()),
        }
    }

    fn model_bucket(&self, model_id: &str) -> Arc<MetricsBucket> {
        let key = sanitize_prom_label(model_id);
        let mut guard = self
            .model_buckets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(MetricsBucket::new())),
        )
    }

    /// Registers a per-model telemetry bucket (idempotent).
    pub fn register_model_telemetry(&self, model_id: &str) {
        let _ = self.model_bucket(model_id);
    }

    /// Removes all per-model telemetry state when a model is unloaded.
    pub fn remove_model_telemetry(&self, model_id: &str) {
        let key = sanitize_prom_label(model_id);
        {
            let mut guard = self
                .model_buckets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.remove(&key);
        }
        self.remove_model_expert_cache_hit_ratio(model_id);
    }

    pub fn record_prefill_tokens(&self, count: u64) {
        self.global.record_prefill_tokens(count);
    }

    pub fn record_model_prefill_tokens(&self, model_id: &str, count: u64) {
        self.global.record_prefill_tokens(count);
        self.model_bucket(model_id).record_prefill_tokens(count);
    }

    pub fn record_decode_tokens(&self, count: u64) {
        self.global.record_decode_tokens(count);
    }

    pub fn record_model_decode_tokens(&self, model_id: &str, count: u64) {
        self.global.record_decode_tokens(count);
        self.model_bucket(model_id).record_decode_tokens(count);
    }

    pub fn record_mtp_step(&self, drafted: u64, accepted: u64) {
        self.global.record_mtp_step(drafted, accepted);
    }

    pub fn record_model_mtp_step(&self, model_id: &str, drafted: u64, accepted: u64) {
        self.global.record_mtp_step(drafted, accepted);
        self.model_bucket(model_id).record_mtp_step(drafted, accepted);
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
        self.global.record_cold_read_bytes(bytes);
    }

    pub fn record_expert_cache_with_cold_bytes(&self, hits: u64, misses: u64, cold_bytes: u64) {
        self.global
            .record_expert_cache_with_cold_bytes(hits, misses, cold_bytes);
    }

    pub fn record_model_expert_cache_with_cold_bytes(
        &self,
        model_id: &str,
        hits: u64,
        misses: u64,
        cold_bytes: u64,
    ) {
        self.global
            .record_expert_cache_with_cold_bytes(hits, misses, cold_bytes);
        let bucket = self.model_bucket(model_id);
        bucket.record_expert_cache_with_cold_bytes(hits, misses, cold_bytes);
        let snap = bucket.snapshot();
        self.record_model_expert_cache_hit_ratio(model_id, snap.expert_cache_hit_rate());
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
        self.global.record_state_pool_blocks(used, total);
    }

    /// Records per-model KV/state pool block occupancy (`used` / `total`).
    pub fn record_model_state_pool_blocks(&self, model_id: &str, used: u64, total: u64) {
        self.model_bucket(model_id)
            .record_state_pool_blocks(used, total);
    }

    /// Records Radix prefix cache hit tokens for a specific storage tier.
    pub fn record_radix_cache_hits(&self, tier: RadixCacheTier, tokens: u64) {
        self.global.record_radix_cache_hits(tier, tokens);
    }

    /// Records per-model Radix prefix cache hit tokens for a specific storage tier.
    pub fn record_model_radix_cache_hits(&self, model_id: &str, tier: RadixCacheTier, tokens: u64) {
        self.global.record_radix_cache_hits(tier, tokens);
        self.model_bucket(model_id)
            .record_radix_cache_hits(tier, tokens);
    }

    /// Records LIFO preemption events executed under memory pressure.
    pub fn record_lifo_preemptions(&self, count: u64) {
        self.global.record_lifo_preemptions(count);
    }

    /// Records per-model LIFO preemption events executed under memory pressure.
    pub fn record_model_lifo_preemptions(&self, model_id: &str, count: u64) {
        self.global.record_lifo_preemptions(count);
        self.model_bucket(model_id).record_lifo_preemptions(count);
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
        self.global.record_ttft_ms(ms);
    }

    pub fn record_model_ttft_ms(&self, model_id: &str, ms: u64) {
        self.global.record_ttft_ms(ms);
        self.model_bucket(model_id).record_ttft_ms(ms);
    }

    pub fn record_tpot_us(&self, us: u64) {
        self.global.record_tpot_us(us);
    }

    pub fn record_model_tpot_us(&self, model_id: &str, us: u64) {
        self.global.record_tpot_us(us);
        self.model_bucket(model_id).record_tpot_us(us);
    }

    #[must_use]
    pub fn snapshot(&self) -> TelemetrySnapshot {
        let mut snap = self.global.snapshot();
        let floor_hw = self.decode_floor_hardware_bps.load(Ordering::Relaxed);
        snap.spec_drafted_tokens = self.spec_drafted_tokens.load(Ordering::Relaxed);
        snap.spec_accepted_tokens = self.spec_accepted_tokens.load(Ordering::Relaxed);
        snap.spec_verify_steps = self.spec_verify_steps.load(Ordering::Relaxed);
        snap.spec_verify_time_us = self.spec_verify_time_us.load(Ordering::Relaxed);
        snap.spec_cold_read_bytes_saved = self.spec_cold_read_bytes_saved.load(Ordering::Relaxed);
        snap.spec_naive_cold_read_bytes = self.spec_naive_cold_read_bytes.load(Ordering::Relaxed);
        snap.decode_floor_measured_bps = self.decode_floor_measured_bps.load(Ordering::Relaxed);
        snap.decode_floor_hardware_bps = floor_hw;
        snap.has_decode_floor = floor_hw > 0;
        snap.vendor_gemm_dispatches_total = self.vendor_gemm_dispatches_total.load(Ordering::Relaxed);
        snap.fallback_gemm_dispatches_total = self.fallback_gemm_dispatches_total.load(Ordering::Relaxed);
        snap.spec_draft_degradations_total = self.spec_draft_degradations_total.load(Ordering::Relaxed);
        snap
    }

    /// Returns a point-in-time [`TelemetrySnapshot`] for a specific sanitized `model_id`, if tracked.
    #[must_use]
    pub fn model_snapshot(&self, model_id: &str) -> Option<TelemetrySnapshot> {
        let key = sanitize_prom_label(model_id);
        let bucket = {
            let guard = self
                .model_buckets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get(&key).map(Arc::clone)?
        };
        Some(bucket.snapshot())
    }

    /// Returns point-in-time [`TelemetrySnapshot`]s keyed by sanitized `model_id`.
    #[must_use]
    pub fn model_snapshots(&self) -> BTreeMap<String, TelemetrySnapshot> {
        let buckets: Vec<(String, Arc<MetricsBucket>)> = {
            let guard = self
                .model_buckets
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect()
        };
        buckets
            .into_iter()
            .map(|(k, b)| (k, b.snapshot()))
            .collect()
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

/// Process-wide singleton telemetry collector for `prism`.
pub fn global_telemetry() -> &'static TelemetryCollector {
    static TELEMETRY: TelemetryCollector = TelemetryCollector::new();
    &TELEMETRY
}


#[cfg(test)]
mod tests;
