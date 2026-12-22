//! Table/CSV rendering, L3 Decode Floor DTO mapping, and percentile aggregation for `prism bench`.

use std::fmt::Write as _;

use prism_hal::{DecodeFloorLedger, KernelFloorEntry};
use serde::Serialize;

use super::super::format::{MonoStyle, format_bytes, render_table};
use super::{BenchMode, BenchReport, BenchRunSample, BenchTask};

/// Serializable DTO mirroring [`prism_hal::KernelFloorEntry`] without loss.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct KernelFloorEntryDto {
    pub(crate) backend: String,
    pub(crate) op: String,
    pub(crate) quant: String,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) bytes_moved_per_iter: u64,
    pub(crate) measured_gbps: f64,
    pub(crate) floor_gbps: f64,
    pub(crate) efficiency_pct: f64,
    pub(crate) below_floor_gate: bool,
    pub(crate) gap_gbps: f64,
    pub(crate) avg_us: f64,
}

impl From<KernelFloorEntry> for KernelFloorEntryDto {
    fn from(entry: KernelFloorEntry) -> Self {
        Self {
            backend: entry.backend,
            op: entry.op,
            quant: entry.quant,
            rows: entry.rows,
            cols: entry.cols,
            bytes_moved_per_iter: entry.bytes_moved_per_iter,
            measured_gbps: entry.measured_gbps,
            floor_gbps: entry.floor_gbps,
            efficiency_pct: entry.efficiency_pct,
            below_floor_gate: entry.below_floor_gate,
            gap_gbps: entry.gap_gbps,
            avg_us: entry.avg_us,
        }
    }
}

/// Serializable DTO mirroring [`prism_hal::DecodeFloorLedger`] for `--mode decode-floor`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct DecodeFloorReportDto {
    pub(crate) backend: String,
    pub(crate) device_name: String,
    pub(crate) hardware_floor_gbps: f64,
    pub(crate) host_floor_gbps: f64,
    pub(crate) floor_gate_pct: f64,
    pub(crate) passing_count: usize,
    pub(crate) below_gate_count: usize,
    pub(crate) host_os: &'static str,
    pub(crate) host_arch: &'static str,
    pub(crate) entries: Vec<KernelFloorEntryDto>,
}

impl From<DecodeFloorLedger> for DecodeFloorReportDto {
    fn from(ledger: DecodeFloorLedger) -> Self {
        Self {
            backend: ledger.backend,
            device_name: ledger.device_name,
            hardware_floor_gbps: ledger.hardware_floor_gbps,
            host_floor_gbps: ledger.host_floor_gbps,
            floor_gate_pct: ledger.floor_gate_pct,
            passing_count: ledger.passing_count,
            below_gate_count: ledger.below_gate_count,
            host_os: std::env::consts::OS,
            host_arch: std::env::consts::ARCH,
            entries: ledger
                .entries
                .into_iter()
                .map(KernelFloorEntryDto::from)
                .collect(),
        }
    }
}

#[must_use]
pub(crate) fn format_bench_table(style: MonoStyle, report: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} {}  route={}  task={}  mode={}  concurrency={}  warmup={}  runs={}  host={}/{}",
        style.bold("prism bench"),
        style.bold(&report.model),
        report.route,
        report.task.as_str(),
        report.mode.as_str(),
        report.concurrency,
        report.warmup,
        report.runs,
        report.host_os,
        report.host_arch
    );

    if report.task.is_generative() {
        let rows: Vec<Vec<String>> = report
            .samples
            .iter()
            .map(|s| {
                vec![
                    s.run.to_string(),
                    s.prompt_tokens.to_string(),
                    s.cached_tokens.to_string(),
                    s.completion_tokens.to_string(),
                    format!("{:.2} ms", s.ttft_ms),
                    format!("{:.2} ms", s.tpot_ms),
                    if s.cancelled {
                        "cancelled".to_owned()
                    } else {
                        format!("{:.1} tok/s", s.decode_tok_s)
                    },
                ]
            })
            .collect();
        out.push_str(&render_table(
            &["RUN", "PROMPT", "CACHED", "GEN", "TTFT", "TPOT", "THROUGHPUT"],
            &rows,
            &[true, true, true, true, true, true, true],
            style,
        ));
        let _ = writeln!(
            out,
            "Summary: qps={:.2}  avg_ttft={:.2} ms  p50_ttft={:.2} ms  p95_ttft={:.2} ms  p99_ttft={:.2} ms  \
             avg_tpot={:.2} ms  p95_tpot={:.2} ms  p99_tpot={:.2} ms  avg_decode={:.1} tok/s  \
             total_throughput={:.1} tok/s  prefix_hit={:.1}%  cached_tokens={}  cancelled={}",
            report.qps,
            report.avg_ttft_ms,
            report.p50_ttft_ms,
            report.p95_ttft_ms,
            report.p99_ttft_ms,
            report.avg_tpot_ms,
            report.p95_tpot_ms,
            report.p99_tpot_ms,
            report.avg_decode_tok_s,
            report.total_throughput_tok_s,
            report.avg_prefix_hit_ratio * 100.0,
            report.cached_tokens,
            report.cancelled_count
        );
    } else {
        let rows: Vec<Vec<String>> = report
            .samples
            .iter()
            .map(|s| {
                vec![
                    s.run.to_string(),
                    s.prompt_tokens.to_string(),
                    format!("{:.2} ms", s.elapsed_ms),
                ]
            })
            .collect();
        out.push_str(&render_table(
            &["RUN", "PROMPT_TOKENS", "LATENCY"],
            &rows,
            &[true, true, true],
            style,
        ));
        let _ = writeln!(
            out,
            "Summary: qps={:.2} req/s  avg_latency={:.2} ms  p50_latency={:.2} ms  p95_latency={:.2} ms  p99_latency={:.2} ms",
            report.qps,
            report.avg_latency_ms,
            report.p50_latency_ms,
            report.p95_latency_ms,
            report.p99_latency_ms
        );
    }

    if report.peak_vram_bytes.is_some()
        || report.peak_rss_bytes.is_some()
        || report.peak_open_fds.is_some()
        || report.physical_disk_read_bytes.is_some()
    {
        let vram = report
            .peak_vram_bytes
            .map_or_else(|| "-".to_owned(), format_bytes);
        let rss = report
            .peak_rss_bytes
            .map_or_else(|| "-".to_owned(), format_bytes);
        let fds = report
            .peak_open_fds
            .map_or_else(|| "-".to_owned(), |v| v.to_string());
        let disk = report
            .physical_disk_read_bytes
            .map_or_else(|| "-".to_owned(), format_bytes);
        let _ = writeln!(
            out,
            "Resources: peak_vram={vram}  peak_rss={rss}  peak_open_fds={fds}  physical_disk_read={disk}"
        );
    }

    out
}

#[must_use]
pub(crate) fn format_decode_floor_table(
    style: MonoStyle,
    report: &DecodeFloorReportDto,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}  mode=decode-floor  backend={}  device={}  host={}/{}",
        style.bold("prism bench"),
        style.bold(&report.backend),
        report.device_name,
        report.host_os,
        report.host_arch
    );
    let _ = writeln!(
        out,
        "Floors: hardware_floor={:.2} GB/s  host_floor={:.2} GB/s  gate={:.1}%  passing={}  below_gate={}",
        report.hardware_floor_gbps,
        report.host_floor_gbps,
        report.floor_gate_pct,
        report.passing_count,
        report.below_gate_count
    );

    let rows: Vec<Vec<String>> = report
        .entries
        .iter()
        .map(|e| {
            vec![
                e.backend.clone(),
                e.op.clone(),
                e.quant.clone(),
                format!("{}x{}", e.rows, e.cols),
                format!("{:.2} GB/s", e.measured_gbps),
                format!("{:.2} GB/s", e.floor_gbps),
                format!("{:.1}%", e.efficiency_pct),
                format!("{:.2} GB/s", e.gap_gbps),
                format!("{:.1} us", e.avg_us),
                if e.below_floor_gate {
                    "BELOW".to_owned()
                } else {
                    "PASS".to_owned()
                },
            ]
        })
        .collect();

    out.push_str(&render_table(
        &[
            "BACKEND",
            "OP",
            "QUANT",
            "SHAPE",
            "MEASURED",
            "FLOOR",
            "EFFICIENCY",
            "GAP",
            "AVG_US",
            "GATE",
        ],
        &rows,
        &[false, false, false, true, true, true, true, true, true, false],
        style,
    ));
    out
}

pub(crate) fn csv_escape(raw: &str) -> String {
    if raw.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", raw.replace('"', "\"\""))
    } else {
        raw.to_owned()
    }
}

fn opt_u64_csv(v: Option<u64>) -> String {
    v.map_or_else(String::new, |n| n.to_string())
}

#[must_use]
pub(crate) fn render_bench_csv(report: &BenchReport) -> String {
    let mut out = String::from(
        "model,route,task,mode,run,prompt_tokens,cached_tokens,completion_tokens,ttft_ms,tpot_ms,elapsed_ms,decode_tok_s,cancelled,peak_vram_bytes,peak_rss_bytes,peak_open_fds,physical_disk_read_bytes,host_os,host_arch\n",
    );
    let model = csv_escape(&report.model);
    let route = csv_escape(report.route);
    let task = report.task.as_str();
    let mode = report.mode.as_str();
    let vram = opt_u64_csv(report.peak_vram_bytes);
    let rss = opt_u64_csv(report.peak_rss_bytes);
    let fds = opt_u64_csv(report.peak_open_fds);
    let disk = opt_u64_csv(report.physical_disk_read_bytes);
    let host_os = csv_escape(report.host_os);
    let host_arch = csv_escape(report.host_arch);
    for s in &report.samples {
        let _ = writeln!(
            out,
            "{model},{route},{task},{mode},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{vram},{rss},{fds},{disk},{host_os},{host_arch}",
            s.run,
            s.prompt_tokens,
            s.cached_tokens,
            s.completion_tokens,
            s.ttft_ms,
            s.tpot_ms,
            s.elapsed_ms,
            s.decode_tok_s,
            s.cancelled,
        );
    }
    out
}

#[must_use]
pub(crate) fn render_decode_floor_csv(report: &DecodeFloorReportDto) -> String {
    let mut out = String::from(
        "backend,device_name,host_os,host_arch,hardware_floor_gbps,host_floor_gbps,floor_gate_pct,entry_backend,op,quant,rows,cols,bytes_moved_per_iter,measured_gbps,floor_gbps,efficiency_pct,below_floor_gate,gap_gbps,avg_us\n",
    );
    let backend = csv_escape(&report.backend);
    let device = csv_escape(&report.device_name);
    let host_os = csv_escape(report.host_os);
    let host_arch = csv_escape(report.host_arch);
    for e in &report.entries {
        let _ = writeln!(
            out,
            "{backend},{device},{host_os},{host_arch},{:.3},{:.3},{:.2},{},{},{},{},{},{},{:.3},{:.3},{:.2},{},{:.3},{:.3}",
            report.hardware_floor_gbps,
            report.host_floor_gbps,
            report.floor_gate_pct,
            csv_escape(&e.backend),
            csv_escape(&e.op),
            csv_escape(&e.quant),
            e.rows,
            e.cols,
            e.bytes_moved_per_iter,
            e.measured_gbps,
            e.floor_gbps,
            e.efficiency_pct,
            e.below_floor_gate,
            e.gap_gbps,
            e.avg_us
        );
    }
    out
}

pub(crate) fn percentile_of(values: &[f64], pct: usize) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(f64::total_cmp);
    let idx = ((finite.len().saturating_sub(1)) * pct) / 100;
    finite.get(idx).copied().unwrap_or(0.0)
}

pub(crate) struct BenchSummaryMeta<'a> {
    pub(crate) model_id: &'a str,
    pub(crate) route: &'static str,
    pub(crate) task: BenchTask,
    pub(crate) mode: BenchMode,
    pub(crate) concurrency: usize,
    pub(crate) warmup: usize,
    pub(crate) wall_elapsed_ms: f64,
    pub(crate) peak_vram_bytes: Option<u64>,
    pub(crate) peak_rss_bytes: Option<u64>,
    pub(crate) peak_open_fds: Option<u64>,
    pub(crate) physical_disk_read_bytes: Option<u64>,
}

pub(crate) fn summarize_bench(
    meta: BenchSummaryMeta<'_>,
    samples: Vec<BenchRunSample>,
) -> BenchReport {
    let model_id = meta.model_id;
    let route = meta.route;
    let task = meta.task;
    let mode = meta.mode;
    let concurrency = meta.concurrency;
    let warmup = meta.warmup;
    let wall_elapsed_ms = meta.wall_elapsed_ms;
    let peak_vram_bytes = meta.peak_vram_bytes;
    let peak_rss_bytes = meta.peak_rss_bytes;
    let peak_open_fds = meta.peak_open_fds;
    let physical_disk_read_bytes = meta.physical_disk_read_bytes;
    let cancelled_count = samples.iter().filter(|s| s.cancelled).count() as u64;
    let cached_tokens: u64 = samples.iter().map(|s| s.cached_tokens as u64).sum();
    let completed: Vec<&BenchRunSample> = samples.iter().filter(|s| !s.cancelled).collect();
    let completed_count = completed.len();
    let n = completed_count.max(1) as f64;

    let avg_latency_ms = if completed_count > 0 {
        completed.iter().map(|s| s.elapsed_ms).sum::<f64>() / n
    } else {
        0.0
    };
    let avg_ttft_ms = if completed_count > 0 {
        completed.iter().map(|s| s.ttft_ms).sum::<f64>() / n
    } else {
        0.0
    };
    let avg_tpot_ms = if completed_count > 0 {
        completed.iter().map(|s| s.tpot_ms).sum::<f64>() / n
    } else {
        0.0
    };
    let avg_decode_tok_s = if completed_count > 0 {
        completed.iter().map(|s| s.decode_tok_s).sum::<f64>() / n
    } else {
        0.0
    };
    let avg_prefix_hit_ratio = if completed_count > 0 {
        completed
            .iter()
            .map(|s| {
                if s.prompt_tokens > 0 {
                    (s.cached_tokens as f64 / s.prompt_tokens as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .sum::<f64>()
            / n
    } else {
        0.0
    };
    let total_completion: usize = completed.iter().map(|s| s.completion_tokens).sum();
    let total_throughput_tok_s = if wall_elapsed_ms > 0.0 {
        (total_completion as f64) / (wall_elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let qps = if wall_elapsed_ms > 0.0 {
        (completed_count as f64) / (wall_elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let latencies: Vec<f64> = completed.iter().map(|s| s.elapsed_ms).collect();
    let ttfts: Vec<f64> = completed.iter().map(|s| s.ttft_ms).collect();
    let tpots: Vec<f64> = completed.iter().map(|s| s.tpot_ms).collect();

    BenchReport {
        model: model_id.to_owned(),
        route,
        task,
        mode,
        concurrency,
        warmup,
        runs: samples.len(),
        qps,
        avg_latency_ms,
        p50_latency_ms: percentile_of(&latencies, 50),
        p95_latency_ms: percentile_of(&latencies, 95),
        p99_latency_ms: percentile_of(&latencies, 99),
        avg_ttft_ms,
        p50_ttft_ms: percentile_of(&ttfts, 50),
        p95_ttft_ms: percentile_of(&ttfts, 95),
        p99_ttft_ms: percentile_of(&ttfts, 99),
        avg_tpot_ms,
        p95_tpot_ms: percentile_of(&tpots, 95),
        p99_tpot_ms: percentile_of(&tpots, 99),
        avg_decode_tok_s,
        total_throughput_tok_s,
        avg_prefix_hit_ratio,
        cached_tokens,
        cancelled_count,
        peak_vram_bytes,
        peak_rss_bytes,
        peak_open_fds,
        physical_disk_read_bytes,
        host_os: std::env::consts::OS,
        host_arch: std::env::consts::ARCH,
        samples,
    }
}
