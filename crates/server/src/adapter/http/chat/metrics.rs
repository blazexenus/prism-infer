//! Prometheus `/metrics` exposition rendering with `{model,node}` labels and complete `HELP`/`TYPE`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use prism_engine::scheduler::telemetry::{TelemetrySnapshot, global_telemetry};
use prism_protocol::ReconcileModelState;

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
        if sanitized.is_empty() { "local".to_owned() } else { sanitized }
    };
    let model_labels: Vec<String> = model_states
        .iter()
        .map(|m| sanitize_prom_label(&m.model_id))
        .collect();
    let active_labels: Vec<&str> = if model_labels.is_empty() {
        vec!["none"]
    } else {
        model_labels.iter().map(String::as_str).collect()
    };

    let mut out = String::with_capacity(4096);
    out.push_str("# HELP prism_infer_active_requests Currently executing inference requests.\n");
    out.push_str("# TYPE prism_infer_active_requests gauge\n");
    let _ = writeln!(out, "prism_infer_active_requests {}", conc.active_requests);
    out.push_str("# HELP prism_infer_max_concurrency Configured max concurrent requests.\n");
    out.push_str("# TYPE prism_infer_max_concurrency gauge\n");
    let _ = writeln!(out, "prism_infer_max_concurrency {}", conc.max_concurrency);
    out.push_str("# HELP prism_infer_requests_total Total inference requests handled.\n");
    out.push_str("# TYPE prism_infer_requests_total counter\n");
    let _ = writeln!(out, "prism_infer_requests_total{{status=\"completed\"}} {}", conc.completed_requests);
    let _ = writeln!(out, "prism_infer_requests_total{{status=\"aborted\"}} {}", conc.aborted_requests);
    out.push_str("# HELP prism_infer_device_temp_celsius Device temperature in Celsius.\n");
    out.push_str("# TYPE prism_infer_device_temp_celsius gauge\n");
    out.push_str("# HELP prism_infer_device_vram_used_bytes Device VRAM used in bytes.\n");
    out.push_str("# TYPE prism_infer_device_vram_used_bytes gauge\n");
    out.push_str("# HELP prism_infer_device_vram_total_bytes Device VRAM total in bytes.\n");
    out.push_str("# TYPE prism_infer_device_vram_total_bytes gauge\n");
    out.push_str("# HELP prism_infer_device_ecc_uncorrected_total Uncorrected ECC memory errors reported by device.\n");
    out.push_str("# TYPE prism_infer_device_ecc_uncorrected_total counter\n");
    for d in &payload.devices {
        let _ = writeln!(out, "prism_infer_device_temp_celsius{{device_id=\"{}\"}} {:.2}", d.device_id, d.temp_celsius);
        let _ = writeln!(out, "prism_infer_device_vram_used_bytes{{device_id=\"{}\"}} {}", d.device_id, d.vram_used_bytes);
        let _ = writeln!(out, "prism_infer_device_vram_total_bytes{{device_id=\"{}\"}} {}", d.device_id, d.vram_total_bytes);
        for label in &active_labels {
            let _ = writeln!(
                out,
                "prism_infer_device_ecc_uncorrected_total{{device_id=\"{}\",model=\"{label}\",node=\"{node_label}\"}} {}",
                d.device_id, d.ecc_uncorrected_errors
            );
        }
    }
    out.push_str("# HELP prism_infer_model_ready Model readiness gauge (1=ready, 0=not ready).\n");
    out.push_str("# TYPE prism_infer_model_ready gauge\n");
    for m in &model_states {
        let ready = usize::from(m.runtime_status == prism_protocol::EngineRuntimeStatus::Ready);
        let safe_id = sanitize_prom_label(&m.model_id);
        let _ = writeln!(out, "prism_infer_model_ready{{model_id=\"{safe_id}\",placement_tier=\"{:?}\"}} {ready}", m.placement_tier);
    }
    append_per_model_pool_metrics(&mut out, state, &model_states, &node_label);

    out.push_str("# HELP prism_infer_queued_requests Number of inference requests currently queued in LpmDispatchQueue.\n");
    out.push_str("# TYPE prism_infer_queued_requests gauge\n");
    for label in &active_labels {
        let _ = writeln!(out, "prism_infer_queued_requests{{model=\"{label}\",node=\"{node_label}\"}} {}", conc.queued_requests);
    }
    out.push_str("# HELP prism_active_decode_seqs Currently active decoding sequences across loaded causal models.\n");
    out.push_str("# TYPE prism_active_decode_seqs gauge\n");
    let _ = writeln!(out, "prism_active_decode_seqs {}", conc.active_decode_seqs);
    out.push_str("# HELP prism_lpm_dispatched_total Total inference requests admitted through LpmDispatchQueue.\n");
    out.push_str("# TYPE prism_lpm_dispatched_total counter\n");
    let _ = writeln!(out, "prism_lpm_dispatched_total {}", conc.lpm_dispatched_total);
    out.push_str("# HELP prism_lpm_prefix_clustered_total Requests dispatched with LPM prefix or cache-salt clustering.\n");
    out.push_str("# TYPE prism_lpm_prefix_clustered_total counter\n");
    let _ = writeln!(out, "prism_lpm_prefix_clustered_total {}", conc.lpm_prefix_clustered_total);
    out.push_str("# HELP prism_lpm_admission_paused Whether low-priority admission is paused by memory pressure watermarks (1=paused, 0=open).\n");
    out.push_str("# TYPE prism_lpm_admission_paused gauge\n");
    let _ = writeln!(out, "prism_lpm_admission_paused {}", u8::from(conc.admission_paused));
    out.push_str("# HELP prism_lpm_preemption_events_total Memory pressure preemption or admission-pause transition events.\n");
    out.push_str("# TYPE prism_lpm_preemption_events_total counter\n");
    let _ = writeln!(out, "prism_lpm_preemption_events_total {}", conc.preemption_events);
    let radix = state.pool.radix();
    out.push_str("# HELP prism_nvme_kv_bytes_written_total Total bytes written to the L3 NVMe KV tier.\n");
    out.push_str("# TYPE prism_nvme_kv_bytes_written_total counter\n");
    let _ = writeln!(out, "prism_nvme_kv_bytes_written_total {}", radix.nvme_bytes_written());
    out.push_str("# HELP prism_nvme_kv_bytes_read_total Total bytes read back from the L3 NVMe KV tier.\n");
    out.push_str("# TYPE prism_nvme_kv_bytes_read_total counter\n");
    let _ = writeln!(out, "prism_nvme_kv_bytes_read_total {}", radix.nvme_bytes_read());
    out.push_str("# HELP prism_nvme_kv_evictions_total Total KV blocks evicted from the L3 NVMe KV tier.\n");
    out.push_str("# TYPE prism_nvme_kv_evictions_total counter\n");
    let _ = writeln!(out, "prism_nvme_kv_evictions_total {}", radix.nvme_eviction_count());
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
    let _ = writeln!(out, "prism_infer_spillover_requests_total {}", sp.requests_forwarded);
    out.push_str("# HELP prism_infer_spillover_rejected_confidential_total Confidential requests blocked from spillover.\n");
    out.push_str("# TYPE prism_infer_spillover_rejected_confidential_total counter\n");
    let _ = writeln!(out, "prism_infer_spillover_rejected_confidential_total {}", sp.requests_rejected_confidential);
    if let Some(rss_bytes) = payload.process_rss_bytes {
        out.push_str("# HELP prism_infer_process_rss_bytes Current resident set size of the prism server process in bytes.\n");
        out.push_str("# TYPE prism_infer_process_rss_bytes gauge\n");
        let _ = writeln!(out, "prism_infer_process_rss_bytes {rss_bytes}");
    }
    if let Some(open_fds) = payload.process_open_fds {
        out.push_str("# HELP prism_infer_process_open_fds Current number of open file descriptors in the prism server process.\n");
        out.push_str("# TYPE prism_infer_process_open_fds gauge\n");
        let _ = writeln!(out, "prism_infer_process_open_fds {open_fds}");
    }

    let tc = global_telemetry();
    let per_model_snaps = tc.model_snapshots();
    let pool_blocks_total = state
        .pool
        .granule_pool()
        .lock()
        .ok()
        .map_or(0, |gp| gp.stats().max_total_granules as u64);
    append_telemetry_with_labels(&mut out, &tc.render_prometheus(), &model_labels, &per_model_snaps, pool_blocks_total, &node_label);
    append_per_model_telemetry_series(&mut out, &model_labels, &per_model_snaps, &node_label);
    out
}

fn append_per_model_pool_metrics(
    out: &mut String,
    state: &AppState,
    model_states: &[ReconcileModelState],
    node_label: &str,
) {
    if model_states.is_empty() {
        return;
    }
    out.push_str("# HELP prism_infer_model_est_tpot_ms Estimated or observed time-per-output-token per model in milliseconds.\n");
    out.push_str("# TYPE prism_infer_model_est_tpot_ms gauge\n");
    for m in model_states {
        let safe_id = sanitize_prom_label(&m.model_id);
        let _ = writeln!(out, "prism_infer_model_est_tpot_ms{{model=\"{safe_id}\",node=\"{node_label}\"}} {:.3}", m.est_tpot_ms);
    }
    out.push_str("# HELP prism_infer_model_state_pool_usage_ratio State/Radix pool usage ratio associated with each model.\n");
    out.push_str("# TYPE prism_infer_model_state_pool_usage_ratio gauge\n");
    for m in model_states {
        let safe_id = sanitize_prom_label(&m.model_id);
        let _ = writeln!(out, "prism_infer_model_state_pool_usage_ratio{{model=\"{safe_id}\",node=\"{node_label}\"}} {:.4}", m.state_pool_usage_ratio);
    }

    let mut residency_rows = Vec::new();
    let mut expert_rows = Vec::new();
    for m in model_states {
        let safe_id = sanitize_prom_label(&m.model_id);
        if let Some(pd) = state.pool.placement_decision(&m.model_id) {
            residency_rows.push((safe_id.clone(), pd.residency));
        }
        if let Some(ec) = state.pool.model_expert_cache_metrics(&m.model_id) {
            expert_rows.push((safe_id, ec));
        }
    }
    if !residency_rows.is_empty() {
        out.push_str("# HELP prism_infer_model_residency_bytes Planned weight residency bytes per model and memory tier.\n");
        out.push_str("# TYPE prism_infer_model_residency_bytes gauge\n");
        for (safe_id, res) in &residency_rows {
            for (tier, bytes) in [
                ("gpu", res.gpu_resident_bytes),
                ("pinned_ram", res.pinned_ram_bytes),
                ("nvme", res.nvme_expert_bytes),
            ] {
                let _ = writeln!(out, "prism_infer_model_residency_bytes{{model=\"{safe_id}\",tier=\"{tier}\",node=\"{node_label}\"}} {bytes}");
            }
        }
    }
    if !expert_rows.is_empty() {
        type ExpertField = (&'static str, &'static str, &'static str, fn(&prism_engine::runtime::pool::ModelExpertCacheMetrics) -> u64);
        let families: [ExpertField; 5] = [
            ("prism_infer_model_expert_cache_hits_total", "MoE expert cache hits per model.", "counter", |e| e.hits),
            ("prism_infer_model_expert_cache_misses_total", "MoE expert cache misses per model.", "counter", |e| e.misses),
            ("prism_infer_model_expert_cache_cold_read_bytes_total", "MoE cold read bytes per model.", "counter", |e| e.cold_read_bytes),
            ("prism_infer_model_expert_cache_resident_bytes", "Resident MoE expert cache bytes per model.", "gauge", |e| e.resident_bytes),
            ("prism_infer_model_expert_cache_budget_bytes", "Configured MoE expert cache budget bytes per model.", "gauge", |e| e.budget_bytes),
        ];
        for (name, help, kind, pick) in families {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
            for (safe_id, ec) in &expert_rows {
                let _ = writeln!(out, "{name}{{model=\"{safe_id}\",node=\"{node_label}\"}} {}", pick(ec));
            }
        }
    }
}

fn append_telemetry_with_labels(
    out: &mut String,
    prom_text: &str,
    model_labels: &[String],
    per_model_snaps: &BTreeMap<String, TelemetrySnapshot>,
    pool_blocks_total: u64,
    node_label: &str,
) {
    for line in prom_text.lines() {
        if let Some(val) = line.strip_prefix("prism_infer_state_pool_blocks_used ") {
            emit_model_u64(out, "prism_infer_state_pool_blocks_used", model_labels, node_label, |label| {
                if model_labels.len() == 1 {
                    per_model_snaps.get(label).filter(|ms| ms.state_pool_blocks_total > 0 || ms.state_pool_blocks_used > 0).map_or_else(|| val.trim().parse().unwrap_or(0), |ms| ms.state_pool_blocks_used)
                } else {
                    per_model_snaps.get(label).map_or(0, |ms| ms.state_pool_blocks_used)
                }
            }, val.trim());
            continue;
        }
        if let Some(val) = line.strip_prefix("prism_infer_state_pool_blocks_total ") {
            emit_model_u64(out, "prism_infer_state_pool_blocks_total", model_labels, node_label, |label| {
                if model_labels.len() == 1 {
                    per_model_snaps.get(label).filter(|ms| ms.state_pool_blocks_total > 0).map_or_else(|| val.trim().parse().unwrap_or(0), |ms| ms.state_pool_blocks_total)
                } else {
                    per_model_snaps.get(label).filter(|ms| ms.state_pool_blocks_total > 0).map_or(pool_blocks_total, |ms| ms.state_pool_blocks_total)
                }
            }, val.trim());
            continue;
        }
        if line.starts_with("prism_infer_radix_cache_hits_tokens_total{")
            && let Some(brace_end) = line.find("} ")
        {
            let prefix = &line[..brace_end];
            let rest = line[brace_end + 2..].trim();
            if model_labels.is_empty() {
                let _ = writeln!(out, "{prefix},model=\"none\",node=\"{node_label}\"}} {rest}");
            } else {
                for label in model_labels {
                    let per_model = per_model_snaps.get(label).and_then(|ms| radix_hits_for_prefix(ms, prefix));
                    let count = if model_labels.len() == 1 {
                        per_model.filter(|&v| v > 0).unwrap_or_else(|| rest.parse().unwrap_or(0))
                    } else {
                        per_model.unwrap_or(0)
                    };
                    let _ = writeln!(out, "{prefix},model=\"{label}\",node=\"{node_label}\"}} {count}");
                }
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
}

fn emit_model_u64<F>(
    out: &mut String,
    metric: &str,
    model_labels: &[String],
    node_label: &str,
    pick: F,
    empty_val: &str,
) where
    F: Fn(&str) -> u64,
{
    if model_labels.is_empty() {
        let _ = writeln!(out, "{metric}{{model=\"none\",node=\"{node_label}\"}} {empty_val}");
    } else {
        for label in model_labels {
            let _ = writeln!(out, "{metric}{{model=\"{label}\",node=\"{node_label}\"}} {}", pick(label));
        }
    }
}

fn radix_hits_for_prefix(ms: &TelemetrySnapshot, prefix: &str) -> Option<u64> {
    if prefix.contains("tier=\"l1_gpu\"") {
        Some(ms.radix_cache_hits_l1_gpu_tokens_total)
    } else if prefix.contains("tier=\"l2_pinned\"") {
        Some(ms.radix_cache_hits_l2_pinned_tokens_total)
    } else if prefix.contains("tier=\"l3_nvme\"") {
        Some(ms.radix_cache_hits_l3_nvme_tokens_total)
    } else {
        None
    }
}

fn append_per_model_telemetry_series(
    out: &mut String,
    model_labels: &[String],
    per_model_snaps: &BTreeMap<String, TelemetrySnapshot>,
    node_label: &str,
) {
    let entries: Vec<(&str, &TelemetrySnapshot)> = model_labels
        .iter()
        .filter_map(|label| per_model_snaps.get(label).map(|snap| (label.as_str(), snap)))
        .collect();
    if entries.is_empty() {
        return;
    }
    out.push_str("# HELP prism_infer_model_tokens_total Total tokens processed per model and phase.\n# TYPE prism_infer_model_tokens_total counter\n");
    for (label, snap) in &entries {
        let _ = writeln!(out, "prism_infer_model_tokens_total{{phase=\"prefill\",model=\"{label}\",node=\"{node_label}\"}} {}", snap.prefill_tokens_total);
        let _ = writeln!(out, "prism_infer_model_tokens_total{{phase=\"decode\",model=\"{label}\",node=\"{node_label}\"}} {}", snap.decode_tokens_total);
    }
    out.push_str("# HELP prism_infer_model_ttft_avg_ms Running average time-to-first-token per model in milliseconds.\n# TYPE prism_infer_model_ttft_avg_ms gauge\n");
    for (label, snap) in &entries {
        let _ = writeln!(out, "prism_infer_model_ttft_avg_ms{{model=\"{label}\",node=\"{node_label}\"}} {:.2}", snap.avg_ttft_ms());
    }
    out.push_str("# HELP prism_infer_model_tpot_avg_ms Running average time-per-output-token per model in milliseconds.\n# TYPE prism_infer_model_tpot_avg_ms gauge\n");
    for (label, snap) in &entries {
        let _ = writeln!(out, "prism_infer_model_tpot_avg_ms{{model=\"{label}\",node=\"{node_label}\"}} {:.3}", snap.avg_tpot_ms());
    }
    out.push_str("# HELP prism_infer_model_cold_read_bytes_total Total MoE expert cold-read bytes per model.\n# TYPE prism_infer_model_cold_read_bytes_total counter\n");
    for (label, snap) in &entries {
        let _ = writeln!(out, "prism_infer_model_cold_read_bytes_total{{model=\"{label}\",node=\"{node_label}\"}} {}", snap.cold_read_bytes_total);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use prism_engine::runtime::pool::ModelPool;
    use prism_engine::scheduler::telemetry::{RadixCacheTier, global_telemetry};
    use prism_hal::HalDevice;
    use prism_protocol::{
        AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind, QuantizationMode,
        ResidencyMode,
    };

    use super::*;

    fn on_demand_spec(id: &str) -> ModelSpec {
        ModelSpec {
            id: id.to_owned(),
            aliases: Vec::new(),
            path: format!("/nonexistent/{id}"),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::Float,
            kv_cache_dtype: KvCacheDtype::Fp16,
            residency: ResidencyMode::OnDemand,
            max_context_len: 128,
            sla_min_kv_tokens: 128,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        }
    }

    #[test]
    fn render_metrics_emits_distinct_model_labels_without_collapsing_to_all()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let empty_state = AppState::new(Arc::clone(&pool), 2, 8, 2_000);
        let empty_prom = render_metrics(&empty_state);
        assert!(empty_prom.contains("model=\"none\""));
        assert!(!empty_prom.contains("model=\"all\""));

        pool.load_model(on_demand_spec("model-a"), None);
        pool.load_model(on_demand_spec("model-b"), None);

        let tc = global_telemetry();
        tc.record_model_prefill_tokens("model-a", 111);
        tc.record_model_decode_tokens("model-a", 22);
        tc.record_model_ttft_ms("model-a", 12);
        tc.record_model_tpot_us("model-a", 4_000);
        tc.record_model_state_pool_blocks("model-a", 3, 32);
        tc.record_model_radix_cache_hits("model-a", RadixCacheTier::L1Gpu, 64);

        tc.record_model_prefill_tokens("model-b", 333);
        tc.record_model_decode_tokens("model-b", 44);
        tc.record_model_ttft_ms("model-b", 28);
        tc.record_model_tpot_us("model-b", 9_000);
        tc.record_model_state_pool_blocks("model-b", 7, 32);
        tc.record_model_radix_cache_hits("model-b", RadixCacheTier::L1Gpu, 128);

        let multi_state = AppState::new(pool, 2, 8, 2_000);
        let prom = render_metrics(&multi_state);

        tc.remove_model_telemetry("model-a");
        tc.remove_model_telemetry("model-b");

        assert!(!prom.contains("model=\"all\""));
        for needle in [
            "prism_infer_model_ready{model_id=\"model-a\"",
            "prism_infer_model_ready{model_id=\"model-b\"",
            "prism_infer_queued_requests{model=\"model-a\",node=",
            "prism_infer_queued_requests{model=\"model-b\",node=",
            "prism_infer_device_ecc_uncorrected_total{device_id=\"0\",model=\"model-a\",node=",
            "prism_infer_device_ecc_uncorrected_total{device_id=\"0\",model=\"model-b\",node=",
            "prism_infer_state_pool_blocks_used{model=\"model-a\",node=",
            "prism_infer_state_pool_blocks_used{model=\"model-b\",node=",
            "prism_infer_radix_cache_hits_tokens_total{tier=\"l1_gpu\",model=\"model-a\",node=",
            "prism_infer_radix_cache_hits_tokens_total{tier=\"l1_gpu\",model=\"model-b\",node=",
            "prism_infer_model_tokens_total{phase=\"prefill\",model=\"model-a\",node=",
            "prism_infer_model_tokens_total{phase=\"prefill\",model=\"model-b\",node=",
            "prism_infer_model_est_tpot_ms{model=\"model-a\",node=",
            "prism_infer_model_est_tpot_ms{model=\"model-b\",node=",
        ] {
            assert!(prom.contains(needle), "missing {needle}");
        }
        #[cfg(unix)]
        {
            assert!(
                prom.contains("# TYPE prism_infer_process_rss_bytes gauge\nprism_infer_process_rss_bytes "),
                "missing prism_infer_process_rss_bytes gauge in /metrics"
            );
            assert!(
                prom.contains("# TYPE prism_infer_process_open_fds gauge\nprism_infer_process_open_fds "),
                "missing prism_infer_process_open_fds gauge in /metrics"
            );
        }
        Ok(())
    }
}
