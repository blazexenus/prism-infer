//! Server-side periodic resource sampling (250ms) and Prometheus disk-read parsing for `prism bench`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prism_engine::facade::InProcessEngine;
use prism_engine::scheduler::telemetry::global_telemetry;
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use crate::domain::DevicesHealthzResponse;

use super::super::client::PrismHttpClient;
use super::bench_modes::BenchHttpClient;

const HTTP_RESOURCE_SAMPLE_INTERVAL_MS: u64 = 250;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HttpServerSample {
    pub(super) vram_used_bytes: Option<u64>,
    pub(super) process_rss_bytes: Option<u64>,
    pub(super) process_open_fds: Option<u64>,
}

impl HttpServerSample {
    #[must_use]
    pub(super) fn from_healthz(dto: &DevicesHealthzResponse) -> Self {
        let vram_used_bytes = (!dto.devices.is_empty())
            .then(|| dto.devices.iter().map(|d| d.vram_used_bytes).sum());
        Self {
            vram_used_bytes,
            process_rss_bytes: dto.process_rss_bytes,
            process_open_fds: dto.process_open_fds,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HttpMetricsSample {
    pub(super) physical_disk_read_bytes: Option<u64>,
    pub(super) process_rss_bytes: Option<u64>,
    pub(super) process_open_fds: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HttpResourceSummary {
    pub(super) peak_vram_bytes: Option<u64>,
    pub(super) peak_rss_bytes: Option<u64>,
    pub(super) peak_open_fds: Option<u64>,
    pub(super) physical_disk_read_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct HttpPeakResources {
    peak_vram_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
    peak_open_fds: Option<u64>,
}

impl HttpPeakResources {
    fn record_device_sample(&mut self, sample: HttpServerSample) {
        self.peak_vram_bytes = max_opt(self.peak_vram_bytes, sample.vram_used_bytes);
        self.peak_rss_bytes = max_opt(self.peak_rss_bytes, sample.process_rss_bytes);
        self.peak_open_fds = max_opt(self.peak_open_fds, sample.process_open_fds);
    }

    fn record_metrics_fallback(&mut self, sample: HttpMetricsSample) {
        self.peak_rss_bytes = max_opt(self.peak_rss_bytes, sample.process_rss_bytes);
        self.peak_open_fds = max_opt(self.peak_open_fds, sample.process_open_fds);
    }
}

#[must_use]
pub(super) fn max_opt(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn parse_prom_u64(raw: &str) -> Option<u64> {
    if let Ok(v) = raw.parse::<u64>() {
        return Some(v);
    }
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as u64)
}

fn parse_prom_sample_line(line: &str) -> Option<(&str, u64)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    if let Some(brace_open) = trimmed.find('{') {
        let brace_close = trimmed.rfind('}')?;
        if brace_close < brace_open {
            return None;
        }
        let name = trimmed[..brace_open].trim();
        let val_token = trimmed[brace_close + 1..].split_whitespace().next()?;
        Some((name, parse_prom_u64(val_token)?))
    } else {
        let mut parts = trimmed.split_whitespace();
        let name = parts.next()?;
        let val_token = parts.next()?;
        Some((name, parse_prom_u64(val_token)?))
    }
}

/// Parses server `/metrics` exposition text for disk-read byte counters and process gauges.
#[must_use]
pub(super) fn parse_prometheus_metrics_sample(prom_text: &str) -> HttpMetricsSample {
    let mut nvme_read: Option<u64> = None;
    let mut cold_read: Option<u64> = None;
    let mut process_rss_bytes: Option<u64> = None;
    let mut process_open_fds: Option<u64> = None;

    for line in prom_text.lines() {
        let Some((name, val)) = parse_prom_sample_line(line) else {
            continue;
        };
        match name {
            "prism_nvme_kv_bytes_read_total" => {
                nvme_read = Some(nvme_read.unwrap_or(0).saturating_add(val));
            }
            "prism_infer_cold_read_bytes_total" => {
                cold_read = Some(cold_read.unwrap_or(0).saturating_add(val));
            }
            "prism_infer_process_rss_bytes" => {
                process_rss_bytes = max_opt(process_rss_bytes, Some(val));
            }
            "prism_infer_process_open_fds" => {
                process_open_fds = max_opt(process_open_fds, Some(val));
            }
            _ => {}
        }
    }

    let physical_disk_read_bytes = (nvme_read.is_some() || cold_read.is_some())
        .then(|| nvme_read.unwrap_or(0).saturating_add(cold_read.unwrap_or(0)));

    HttpMetricsSample {
        physical_disk_read_bytes,
        process_rss_bytes,
        process_open_fds,
    }
}

/// Samples cumulative NVMe KV + MoE cold-read bytes for local in-process benchmarks.
#[must_use]
pub(super) fn sample_in_process_disk_read_bytes(engine: &InProcessEngine) -> u64 {
    let nvme = engine.pool().radix().nvme_bytes_read();
    let cold = global_telemetry().snapshot().cold_read_bytes_total;
    nvme.saturating_add(cold)
}

#[derive(Clone)]
pub(super) enum BenchProbeClient {
    Bench(BenchHttpClient),
    Prism(PrismHttpClient),
}

impl BenchProbeClient {
    async fn sample_devices(&self) -> Option<HttpServerSample> {
        match self {
            Self::Bench(c) => c.query_server_sample().await,
            Self::Prism(c) => c
                .healthz_devices()
                .await
                .ok()
                .map(|(_, dto)| HttpServerSample::from_healthz(&dto)),
        }
    }

    async fn sample_metrics(&self) -> Option<HttpMetricsSample> {
        let text = match self {
            Self::Bench(c) => c.query_metrics_text().await?,
            Self::Prism(c) => c.metrics_text().await.ok()?,
        };
        Some(parse_prometheus_metrics_sample(&text))
    }
}

/// Background 250ms HTTP server resource monitor covering VRAM, RSS, open FDs, and disk reads.
pub(super) struct HttpResourceMonitor {
    probe: BenchProbeClient,
    peaks: Arc<Mutex<HttpPeakResources>>,
    start_disk_read_bytes: Option<u64>,
    stop: Arc<AtomicBool>,
    notify: Arc<Notify>,
    handle: Option<JoinHandle<()>>,
}

impl HttpResourceMonitor {
    pub(super) async fn start(probe: BenchProbeClient) -> Self {
        let mut initial_peaks = HttpPeakResources::default();
        if let Some(sample) = probe.sample_devices().await {
            initial_peaks.record_device_sample(sample);
        }
        let start_metrics = probe.sample_metrics().await;
        if let Some(m) = start_metrics {
            initial_peaks.record_metrics_fallback(m);
        }
        let start_disk_read_bytes = start_metrics.and_then(|m| m.physical_disk_read_bytes);

        let peaks = Arc::new(Mutex::new(initial_peaks));
        let stop = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());

        let bg_probe = probe.clone();
        let bg_peaks = Arc::clone(&peaks);
        let bg_stop = Arc::clone(&stop);
        let bg_notify = Arc::clone(&notify);
        let handle = tokio::spawn(async move {
            let mut ticker =
                tokio::time::interval(Duration::from_millis(HTTP_RESOURCE_SAMPLE_INTERVAL_MS));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                if bg_stop.load(Ordering::Acquire) {
                    break;
                }
                tokio::select! {
                    _ = ticker.tick() => {
                        if bg_stop.load(Ordering::Acquire) {
                            break;
                        }
                        if let Some(sample) = bg_probe.sample_devices().await
                            && let Ok(mut guard) = bg_peaks.lock()
                        {
                            guard.record_device_sample(sample);
                        }
                    }
                    () = bg_notify.notified() => {
                        if bg_stop.load(Ordering::Acquire) {
                            break;
                        }
                    }
                }
            }
        });

        Self {
            probe,
            peaks,
            start_disk_read_bytes,
            stop,
            notify,
            handle: Some(handle),
        }
    }

    pub(super) async fn finish(mut self) -> HttpResourceSummary {
        self.stop.store(true, Ordering::Release);
        self.notify.notify_waiters();
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
        if let Some(sample) = self.probe.sample_devices().await
            && let Ok(mut guard) = self.peaks.lock()
        {
            guard.record_device_sample(sample);
        }
        let end_metrics = self.probe.sample_metrics().await;
        if let Some(m) = end_metrics
            && let Ok(mut guard) = self.peaks.lock()
        {
            guard.record_metrics_fallback(m);
        }
        let end_disk_read_bytes = end_metrics.and_then(|m| m.physical_disk_read_bytes);
        let physical_disk_read_bytes = match (self.start_disk_read_bytes, end_disk_read_bytes) {
            (Some(start), Some(end)) => Some(end.saturating_sub(start)),
            _ => None,
        };
        let snapshot = self.peaks.lock().map(|g| *g).unwrap_or_default();
        HttpResourceSummary {
            peak_vram_bytes: snapshot.peak_vram_bytes,
            peak_rss_bytes: snapshot.peak_rss_bytes,
            peak_open_fds: snapshot.peak_open_fds,
            physical_disk_read_bytes,
        }
    }
}

impl Drop for HttpResourceMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.notify.notify_waiters();
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}
