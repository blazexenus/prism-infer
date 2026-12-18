//! Table/CSV rendering and percentile aggregation for `prism bench`.

use super::super::CliContext;
use super::super::format::{format_bytes, render_table};
use super::{BenchMode, BenchReport, BenchRunSample, BenchTask};

pub(crate) fn render_bench_table(ctx: &CliContext, report: &BenchReport) {
    let style = ctx.style();
    println!(
        "{} {}  route={}  task={}  mode={}  concurrency={}  warmup={}  runs={}",
        style.bold("prism bench"),
        style.bold(&report.model),
        report.route,
        report.task.as_str(),
        report.mode.as_str(),
        report.concurrency,
        report.warmup,
        report.runs
    );

    if report.task == BenchTask::Chat {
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
        print!(
            "{}",
            render_table(
                &["RUN", "PROMPT", "CACHED", "GEN", "TTFT", "TPOT", "THROUGHPUT"],
                &rows,
                &[true, true, true, true, true, true, true],
                style,
            )
        );
        println!(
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
        print!(
            "{}",
            render_table(
                &["RUN", "PROMPT_TOKENS", "LATENCY"],
                &rows,
                &[true, true, true],
                style,
            )
        );
        println!(
            "Summary: qps={:.2} req/s  avg_latency={:.2} ms  p50_latency={:.2} ms  p95_latency={:.2} ms  p99_latency={:.2} ms",
            report.qps,
            report.avg_latency_ms,
            report.p50_latency_ms,
            report.p95_latency_ms,
            report.p99_latency_ms
        );
    }

    if report.peak_vram_bytes.is_some() || report.peak_rss_bytes.is_some() {
        let vram = report
            .peak_vram_bytes
            .map_or_else(|| "-".to_owned(), format_bytes);
        let rss = report
            .peak_rss_bytes
            .map_or_else(|| "-".to_owned(), format_bytes);
        println!("Memory:  peak_vram={vram}  peak_rss={rss}");
    }
}

pub(crate) fn csv_escape(raw: &str) -> String {
    if raw.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", raw.replace('"', "\"\""))
    } else {
        raw.to_owned()
    }
}

#[must_use]
pub(crate) fn render_bench_csv(report: &BenchReport) -> String {
    let mut out = String::from(
        "model,route,task,mode,run,prompt_tokens,cached_tokens,completion_tokens,ttft_ms,tpot_ms,elapsed_ms,decode_tok_s,cancelled\n",
    );
    let model = csv_escape(&report.model);
    let route = csv_escape(report.route);
    let task = report.task.as_str();
    let mode = report.mode.as_str();
    for s in &report.samples {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{}\n",
            model,
            route,
            task,
            mode,
            s.run,
            s.prompt_tokens,
            s.cached_tokens,
            s.completion_tokens,
            s.ttft_ms,
            s.tpot_ms,
            s.elapsed_ms,
            s.decode_tok_s,
            s.cancelled
        ));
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
}

pub(crate) fn summarize_bench(meta: BenchSummaryMeta<'_>, samples: Vec<BenchRunSample>) -> BenchReport {
    let model_id = meta.model_id;
    let route = meta.route;
    let task = meta.task;
    let mode = meta.mode;
    let concurrency = meta.concurrency;
    let warmup = meta.warmup;
    let wall_elapsed_ms = meta.wall_elapsed_ms;
    let peak_vram_bytes = meta.peak_vram_bytes;
    let peak_rss_bytes = meta.peak_rss_bytes;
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
        samples,
    }
}
