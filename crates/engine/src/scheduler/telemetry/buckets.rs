//! Lock-free telemetry bucket storage and latency histogram helpers.

use std::sync::atomic::{AtomicU64, Ordering};

use super::{BYTES_PER_GB_F64, EMA_UNINITIALIZED, RadixCacheTier, TelemetrySnapshot};

pub(super) const TTFT_BUCKET_BOUNDS_US: [u64; 11] = [
    5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
    10_000_000,
];
pub(super) const TTFT_BUCKET_LABELS: [&str; 11] = [
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10",
];
pub(super) const TTFT_BUCKET_LEN: usize = 12;

pub(super) const TPOT_BUCKET_BOUNDS_US: [u64; 10] = [
    2_000, 5_000, 10_000, 20_000, 35_000, 50_000, 100_000, 250_000, 500_000, 1_000_000,
];
pub(super) const TPOT_BUCKET_LABELS: [&str; 10] = [
    "0.002", "0.005", "0.01", "0.02", "0.035", "0.05", "0.1", "0.25", "0.5", "1",
];
pub(super) const TPOT_BUCKET_LEN: usize = 11;

#[derive(Debug, Default)]
pub(super) struct MetricsBucket {
    prefill_tokens_total: AtomicU64,
    decode_tokens_total: AtomicU64,
    mtp_draft_tokens_total: AtomicU64,
    mtp_accepted_tokens_total: AtomicU64,
    expert_cache_hits_total: AtomicU64,
    expert_cache_misses_total: AtomicU64,
    cold_read_bytes_total: AtomicU64,
    expert_cache_hit_rate_ema_bps: AtomicU64,
    state_pool_blocks_used: AtomicU64,
    state_pool_blocks_total: AtomicU64,
    radix_cache_hits_l1_gpu_tokens_total: AtomicU64,
    radix_cache_hits_l2_pinned_tokens_total: AtomicU64,
    radix_cache_hits_l3_nvme_tokens_total: AtomicU64,
    lifo_preemptions_total: AtomicU64,
    ttft_ms_sum: AtomicU64,
    ttft_samples: AtomicU64,
    ttft_max_ms: AtomicU64,
    ttft_buckets: [AtomicU64; TTFT_BUCKET_LEN],
    tpot_us_sum: AtomicU64,
    tpot_samples: AtomicU64,
    tpot_max_us: AtomicU64,
    tpot_buckets: [AtomicU64; TPOT_BUCKET_LEN],
}

impl MetricsBucket {
    pub(super) const fn new() -> Self {
        Self {
            prefill_tokens_total: AtomicU64::new(0),
            decode_tokens_total: AtomicU64::new(0),
            mtp_draft_tokens_total: AtomicU64::new(0),
            mtp_accepted_tokens_total: AtomicU64::new(0),
            expert_cache_hits_total: AtomicU64::new(0),
            expert_cache_misses_total: AtomicU64::new(0),
            cold_read_bytes_total: AtomicU64::new(0),
            expert_cache_hit_rate_ema_bps: AtomicU64::new(EMA_UNINITIALIZED),
            state_pool_blocks_used: AtomicU64::new(0),
            state_pool_blocks_total: AtomicU64::new(0),
            radix_cache_hits_l1_gpu_tokens_total: AtomicU64::new(0),
            radix_cache_hits_l2_pinned_tokens_total: AtomicU64::new(0),
            radix_cache_hits_l3_nvme_tokens_total: AtomicU64::new(0),
            lifo_preemptions_total: AtomicU64::new(0),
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

    pub(super) fn record_prefill_tokens(&self, count: u64) {
        self.prefill_tokens_total.fetch_add(count, Ordering::Relaxed);
    }

    pub(super) fn record_decode_tokens(&self, count: u64) {
        self.decode_tokens_total.fetch_add(count, Ordering::Relaxed);
    }

    pub(super) fn record_mtp_step(&self, drafted: u64, accepted: u64) {
        self.mtp_draft_tokens_total.fetch_add(drafted, Ordering::Relaxed);
        self.mtp_accepted_tokens_total.fetch_add(accepted, Ordering::Relaxed);
    }

    pub(super) fn record_cold_read_bytes(&self, bytes: u64) {
        if bytes > 0 {
            self.cold_read_bytes_total.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn record_expert_cache_with_cold_bytes(&self, hits: u64, misses: u64, cold_bytes: u64) {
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

    pub(super) fn record_state_pool_blocks(&self, used: u64, total: u64) {
        self.state_pool_blocks_used.store(used, Ordering::Relaxed);
        self.state_pool_blocks_total.store(total, Ordering::Relaxed);
    }

    pub(super) fn record_radix_cache_hits(&self, tier: RadixCacheTier, tokens: u64) {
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

    pub(super) fn record_lifo_preemptions(&self, count: u64) {
        if count > 0 {
            self.lifo_preemptions_total.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(super) fn record_ttft_ms(&self, ms: u64) {
        self.ttft_ms_sum.fetch_add(ms, Ordering::Relaxed);
        self.ttft_samples.fetch_add(1, Ordering::Relaxed);
        self.ttft_max_ms.fetch_max(ms, Ordering::Relaxed);
        let us = ms.saturating_mul(1_000);
        let bucket = bucket_index(us, &TTFT_BUCKET_BOUNDS_US);
        self.ttft_buckets[bucket].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_tpot_us(&self, us: u64) {
        self.tpot_us_sum.fetch_add(us, Ordering::Relaxed);
        self.tpot_samples.fetch_add(1, Ordering::Relaxed);
        self.tpot_max_us.fetch_max(us, Ordering::Relaxed);
        let bucket = bucket_index(us, &TPOT_BUCKET_BOUNDS_US);
        self.tpot_buckets[bucket].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn snapshot(&self) -> TelemetrySnapshot {
        let raw_ema = self.expert_cache_hit_rate_ema_bps.load(Ordering::Relaxed);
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
            expert_cache_hits_total: self.expert_cache_hits_total.load(Ordering::Relaxed),
            expert_cache_misses_total: self.expert_cache_misses_total.load(Ordering::Relaxed),
            cold_read_bytes_total: self.cold_read_bytes_total.load(Ordering::Relaxed),
            expert_cache_hit_rate_ema_bps: if raw_ema == EMA_UNINITIALIZED {
                0
            } else {
                raw_ema
            },
            has_expert_cache_ema: raw_ema != EMA_UNINITIALIZED,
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
            ..TelemetrySnapshot::default()
        }
    }
}

pub(super) fn sanitize_prom_label(raw: &str) -> String {
    raw.chars()
        .filter(|c| !matches!(c, '"' | '\\' | '\n' | '\r'))
        .collect()
}

pub(super) fn bucket_index(value_us: u64, bounds_us: &[u64]) -> usize {
    for (idx, &bound) in bounds_us.iter().enumerate() {
        if value_us <= bound {
            return idx;
        }
    }
    bounds_us.len()
}

pub(super) fn histogram_quantile_us(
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

pub(super) fn append_prometheus_histogram(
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

pub(super) fn gbps_to_bps_u64(gbps: f64) -> u64 {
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
