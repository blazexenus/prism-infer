//! Prometheus `/metrics` exposition rendering with `{model,node}` labels and complete `HELP`/`TYPE`.

use std::fmt::Write as _;

use prism_engine::scheduler::telemetry::global_telemetry;

use crate::adapter::http::AppState;

use super::{build_devices_healthz_payload, refresh_supervisors};

fn sanitize_prom_label(raw: &str) -> String {
    raw.chars()
        .filter(|c| !matches!(c, '"' | '\\' | '\n' | '\r'))
        .collect()
}

pub(super) fn render_metrics(state: &AppState) -> String {
    refresh_supervisors(state);
    let payload = build_devices_healthz_payload(state);
    let conc = &payload.concurrency;
    let model_states = state.pool.list_states();
    let node_label = {
        let sanitized = sanitize_prom_label(&state.pool.device().info().device_name);
        if sanitized.is_empty() {
            "local".to_owned()
        } else {
            sanitized
        }
    };
    let model_label = match model_states.as_slice() {
        [] => "none".to_owned(),
        [single] => sanitize_prom_label(&single.model_id),
        _ => "all".to_owned(),
    };

    let mut out = String::with_capacity(2048);
    out.push_str("# HELP prism_infer_active_requests Currently executing inference requests.\n");
    out.push_str("# TYPE prism_infer_active_requests gauge\n");
    let _ = writeln!(out, "prism_infer_active_requests {}", conc.active_requests);
    out.push_str("# HELP prism_infer_max_concurrency Configured max concurrent requests.\n");
    out.push_str("# TYPE prism_infer_max_concurrency gauge\n");
    let _ = writeln!(out, "prism_infer_max_concurrency {}", conc.max_concurrency);
    out.push_str("# HELP prism_infer_requests_total Total inference requests handled.\n");
    out.push_str("# TYPE prism_infer_requests_total counter\n");
    let _ = writeln!(
        out,
        "prism_infer_requests_total{{status=\"completed\"}} {}",
        conc.completed_requests
    );
    let _ = writeln!(
        out,
        "prism_infer_requests_total{{status=\"aborted\"}} {}",
        conc.aborted_requests
    );
    out.push_str("# HELP prism_infer_device_temp_celsius Device temperature in Celsius.\n");
    out.push_str("# TYPE prism_infer_device_temp_celsius gauge\n");
    out.push_str("# HELP prism_infer_device_vram_used_bytes Device VRAM used in bytes.\n");
    out.push_str("# TYPE prism_infer_device_vram_used_bytes gauge\n");
    out.push_str("# HELP prism_infer_device_vram_total_bytes Device VRAM total in bytes.\n");
    out.push_str("# TYPE prism_infer_device_vram_total_bytes gauge\n");
    out.push_str("# HELP prism_infer_device_ecc_uncorrected_total Uncorrected ECC memory errors reported by device.\n");
    out.push_str("# TYPE prism_infer_device_ecc_uncorrected_total counter\n");
    for d in &payload.devices {
        let _ = writeln!(
            out,
            "prism_infer_device_temp_celsius{{device_id=\"{}\"}} {:.2}",
            d.device_id, d.temp_celsius
        );
        let _ = writeln!(
            out,
            "prism_infer_device_vram_used_bytes{{device_id=\"{}\"}} {}",
            d.device_id, d.vram_used_bytes
        );
        let _ = writeln!(
            out,
            "prism_infer_device_vram_total_bytes{{device_id=\"{}\"}} {}",
            d.device_id, d.vram_total_bytes
        );
        let _ = writeln!(
            out,
            "prism_infer_device_ecc_uncorrected_total{{device_id=\"{}\",model=\"{model_label}\",node=\"{node_label}\"}} {}",
            d.device_id, d.ecc_uncorrected_errors
        );
    }
    out.push_str("# HELP prism_infer_model_ready Model readiness gauge (1=ready, 0=not ready).\n");
    out.push_str("# TYPE prism_infer_model_ready gauge\n");
    for m in &model_states {
        let ready = usize::from(m.runtime_status == prism_protocol::EngineRuntimeStatus::Ready);
        let safe_id = sanitize_prom_label(&m.model_id);
        let _ = writeln!(
            out,
            "prism_infer_model_ready{{model_id=\"{safe_id}\",placement_tier=\"{:?}\"}} {ready}",
            m.placement_tier
        );
    }
    out.push_str("# HELP prism_infer_queued_requests Number of inference requests currently queued in LpmDispatchQueue.\n");
    out.push_str("# TYPE prism_infer_queued_requests gauge\n");
    let _ = writeln!(
        out,
        "prism_infer_queued_requests{{model=\"{model_label}\",node=\"{node_label}\"}} {}",
        conc.queued_requests
    );
    out.push_str("# HELP prism_active_decode_seqs Currently active decoding sequences across loaded causal models.\n");
    out.push_str("# TYPE prism_active_decode_seqs gauge\n");
    let _ = writeln!(out, "prism_active_decode_seqs {}", conc.active_decode_seqs);
    out.push_str("# HELP prism_lpm_dispatched_total Total inference requests admitted through LpmDispatchQueue.\n");
    out.push_str("# TYPE prism_lpm_dispatched_total counter\n");
    let _ = writeln!(out, "prism_lpm_dispatched_total {}", conc.lpm_dispatched_total);
    out.push_str("# HELP prism_lpm_prefix_clustered_total Requests dispatched with LPM prefix or cache-salt clustering.\n");
    out.push_str("# TYPE prism_lpm_prefix_clustered_total counter\n");
    let _ = writeln!(
        out,
        "prism_lpm_prefix_clustered_total {}",
        conc.lpm_prefix_clustered_total
    );
    out.push_str("# HELP prism_lpm_admission_paused Whether low-priority admission is paused by memory pressure watermarks (1=paused, 0=open).\n");
    out.push_str("# TYPE prism_lpm_admission_paused gauge\n");
    let _ = writeln!(
        out,
        "prism_lpm_admission_paused {}",
        u8::from(conc.admission_paused)
    );
    out.push_str("# HELP prism_lpm_preemption_events_total Memory pressure preemption or admission-pause transition events.\n");
    out.push_str("# TYPE prism_lpm_preemption_events_total counter\n");
    let _ = writeln!(
        out,
        "prism_lpm_preemption_events_total {}",
        conc.preemption_events
    );
    let radix = state.pool.radix();
    out.push_str("# HELP prism_nvme_kv_bytes_written_total Total bytes written to the L3 NVMe KV tier.\n");
    out.push_str("# TYPE prism_nvme_kv_bytes_written_total counter\n");
    let _ = writeln!(
        out,
        "prism_nvme_kv_bytes_written_total {}",
        radix.nvme_bytes_written()
    );
    out.push_str("# HELP prism_nvme_kv_bytes_read_total Total bytes read back from the L3 NVMe KV tier.\n");
    out.push_str("# TYPE prism_nvme_kv_bytes_read_total counter\n");
    let _ = writeln!(
        out,
        "prism_nvme_kv_bytes_read_total {}",
        radix.nvme_bytes_read()
    );
    out.push_str("# HELP prism_nvme_kv_evictions_total Total KV blocks evicted from the L3 NVMe KV tier.\n");
    out.push_str("# TYPE prism_nvme_kv_evictions_total counter\n");
    let _ = writeln!(
        out,
        "prism_nvme_kv_evictions_total {}",
        radix.nvme_eviction_count()
    );
    let vegas = state.enterprise.vegas.snapshot();
    out.push_str("# HELP prism_infer_vegas_batch_cwnd Vegas congestion window for batch lane.\n");
    out.push_str("# TYPE prism_infer_vegas_batch_cwnd gauge\n");
    let _ = writeln!(out, "prism_infer_vegas_batch_cwnd {}", vegas.batch_cwnd);
    out.push_str("# HELP prism_infer_vegas_active_batch Active requests in batch lane.\n");
    out.push_str("# TYPE prism_infer_vegas_active_batch gauge\n");
    let _ = writeln!(out, "prism_infer_vegas_active_batch {}", vegas.active_batch);
    let ec = state.enterprise.exact_cache.snapshot();
    out.push_str("# HELP prism_infer_exact_cache_hits_total Deterministic ExactCache hits.\n");
    out.push_str("# TYPE prism_infer_exact_cache_hits_total counter\n");
    let _ = writeln!(out, "prism_infer_exact_cache_hits_total {}", ec.hits);
    out.push_str("# HELP prism_infer_exact_cache_misses_total Deterministic ExactCache misses.\n");
    out.push_str("# TYPE prism_infer_exact_cache_misses_total counter\n");
    let _ = writeln!(out, "prism_infer_exact_cache_misses_total {}", ec.misses);
    out.push_str("# HELP prism_infer_exact_cache_hit_ratio Deterministic ExactCache hit ratio.\n");
    out.push_str("# TYPE prism_infer_exact_cache_hit_ratio gauge\n");
    let _ = writeln!(out, "prism_infer_exact_cache_hit_ratio {:.4}", ec.hit_ratio);
    let sp = state.enterprise.spillover.snapshot();
    out.push_str("# HELP prism_infer_spillover_requests_total Requests forwarded via Local-First spillover.\n");
    out.push_str("# TYPE prism_infer_spillover_requests_total counter\n");
    let _ = writeln!(
        out,
        "prism_infer_spillover_requests_total {}",
        sp.requests_forwarded
    );
    out.push_str("# HELP prism_infer_spillover_rejected_confidential_total Confidential requests blocked from spillover.\n");
    out.push_str("# TYPE prism_infer_spillover_rejected_confidential_total counter\n");
    let _ = writeln!(
        out,
        "prism_infer_spillover_rejected_confidential_total {}",
        sp.requests_rejected_confidential
    );

    append_telemetry_with_labels(
        &mut out,
        &global_telemetry().render_prometheus(),
        &model_label,
        &node_label,
    );
    out
}

fn append_telemetry_with_labels(
    out: &mut String,
    prom_text: &str,
    model_label: &str,
    node_label: &str,
) {
    for line in prom_text.lines() {
        if let Some(val) = line.strip_prefix("prism_infer_state_pool_blocks_used ") {
            let _ = writeln!(
                out,
                "prism_infer_state_pool_blocks_used{{model=\"{model_label}\",node=\"{node_label}\"}} {}",
                val.trim()
            );
            continue;
        }
        if let Some(val) = line.strip_prefix("prism_infer_state_pool_blocks_total ") {
            let _ = writeln!(
                out,
                "prism_infer_state_pool_blocks_total{{model=\"{model_label}\",node=\"{node_label}\"}} {}",
                val.trim()
            );
            continue;
        }
        if line.starts_with("prism_infer_radix_cache_hits_tokens_total{")
            && let Some(brace_end) = line.find("} ")
        {
            let prefix = &line[..brace_end];
            let rest = &line[brace_end + 2..];
            let _ = writeln!(
                out,
                "{prefix},model=\"{model_label}\",node=\"{node_label}\"}} {rest}"
            );
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
}
