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

#[test]
fn tracks_isolated_per_model_telemetry_buckets_and_global_aggregates()
-> Result<(), Box<dyn std::error::Error>> {
    use super::RadixCacheTier;

    let tc = TelemetryCollector::new();
    tc.record_model_prefill_tokens("model-a", 120);
    tc.record_model_decode_tokens("model-a", 30);
    tc.record_model_ttft_ms("model-a", 15);
    tc.record_model_tpot_us("model-a", 8_000);
    tc.record_model_state_pool_blocks("model-a", 4, 32);
    tc.record_model_radix_cache_hits("model-a", RadixCacheTier::L1Gpu, 64);

    tc.record_model_prefill_tokens("model-b", 240);
    tc.record_model_decode_tokens("model-b", 60);
    tc.record_model_ttft_ms("model-b", 45);
    tc.record_model_tpot_us("model-b", 20_000);
    tc.record_model_state_pool_blocks("model-b", 12, 32);
    tc.record_model_radix_cache_hits("model-b", RadixCacheTier::L2Pinned, 128);

    let snap_a = tc.model_snapshot("model-a").ok_or("missing model-a snapshot")?;
    let snap_b = tc.model_snapshot("model-b").ok_or("missing model-b snapshot")?;
    assert_eq!(snap_a.prefill_tokens_total, 120);
    assert_eq!(snap_a.decode_tokens_total, 30);
    assert_eq!(snap_a.state_pool_blocks_used, 4);
    assert_eq!(snap_a.radix_cache_hits_l1_gpu_tokens_total, 64);
    assert_eq!(snap_a.radix_cache_hits_l2_pinned_tokens_total, 0);
    assert!((snap_a.avg_ttft_ms() - 15.0).abs() < 1e-6);

    assert_eq!(snap_b.prefill_tokens_total, 240);
    assert_eq!(snap_b.decode_tokens_total, 60);
    assert_eq!(snap_b.state_pool_blocks_used, 12);
    assert_eq!(snap_b.radix_cache_hits_l1_gpu_tokens_total, 0);
    assert_eq!(snap_b.radix_cache_hits_l2_pinned_tokens_total, 128);
    assert!((snap_b.avg_ttft_ms() - 45.0).abs() < 1e-6);

    let global = tc.snapshot();
    assert_eq!(global.prefill_tokens_total, 360);
    assert_eq!(global.decode_tokens_total, 90);
    assert_eq!(global.ttft_samples, 2);
    assert_eq!(global.tpot_samples, 2);

    tc.remove_model_telemetry("model-a");
    assert!(tc.model_snapshot("model-a").is_none());
    assert!(tc.model_snapshot("model-b").is_some());
    Ok(())
}
