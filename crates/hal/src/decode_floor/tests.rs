use super::*;

#[test]
fn cpu_tier_a_decode_floor_ledger_covers_all_six_ggml_kernels_and_sorts_by_gap()
-> Result<(), Box<dyn std::error::Error>> {
    let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let ledger = cpu.measure_tier_a_decode_floor_ledger()?;

    assert_eq!(ledger.backend, "cpu");
    assert!(!ledger.device_name.is_empty());
    assert_eq!(ledger.floor_gate_pct, DECODE_FLOOR_GATE_PCT);
    assert!(ledger.host_floor_gbps.is_finite() && ledger.host_floor_gbps > 0.0);
    assert!(ledger.hardware_floor_gbps.is_finite() && ledger.hardware_floor_gbps > 0.0);
    assert_eq!(ledger.entries.len(), 6);
    assert_eq!(ledger.passing_count + ledger.below_gate_count, ledger.entries.len());

    let expected_quants = ["Q4_K", "Q6_K", "Q8_0", "Q4_0", "IQ4_XS", "MXFP4"];
    for quant in expected_quants {
        assert!(
            ledger
                .entries
                .iter()
                .any(|e| e.backend == "cpu_simd" && e.quant == quant),
            "missing cpu_simd entry for {quant}"
        );
    }

    for entry in &ledger.entries {
        assert_eq!(entry.op, "gemv");
        assert_eq!(entry.rows, BENCH_ROWS);
        assert_eq!(entry.cols, BENCH_COLS);
        assert!(entry.bytes_moved_per_iter > 0);
        assert!(entry.measured_gbps.is_finite() && entry.measured_gbps > 0.0);
        assert!(entry.floor_gbps.is_finite() && entry.floor_gbps > 0.0);
        assert!(entry.efficiency_pct.is_finite() && entry.efficiency_pct > 0.0);
        assert!(entry.avg_us.is_finite() && entry.avg_us > 0.0);
        assert_eq!(entry.below_floor_gate, entry.efficiency_pct < DECODE_FLOOR_GATE_PCT);
    }

    for pair in ledger.entries.windows(2) {
        assert!(
            pair[0].gap_gbps >= pair[1].gap_gbps,
            "entries must be sorted by gap_gbps descending: {} < {}",
            pair[0].gap_gbps,
            pair[1].gap_gbps
        );
    }

    Ok(())
}

#[test]
fn auto_device_decode_floor_and_tier_a_ledger_complete_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let auto = HalDevice::initialize(AccelBackend::Auto, None)?;
    let floor_gbps = auto.measure_decode_floor_gbps()?;
    assert!(floor_gbps.is_finite() && floor_gbps > 0.0, "floor_gbps={floor_gbps}");

    let ledger = auto.measure_tier_a_decode_floor_ledger()?;
    eprintln!(
        "=== DecodeFloorLedger backend={} device='{}' hw_floor={:.2} GB/s host_floor={:.2} GB/s gate={:.1}% pass={} below={} ===",
        ledger.backend,
        ledger.device_name,
        ledger.hardware_floor_gbps,
        ledger.host_floor_gbps,
        ledger.floor_gate_pct,
        ledger.passing_count,
        ledger.below_gate_count
    );
    for entry in &ledger.entries {
        eprintln!(
            "  {:<8} {:<12} {:>7.2} GB/s / {:>6.2} GB/s ({:>5.1}%) gap={:>6.2} GB/s avg={:>7.1} us bytes={} {}",
            entry.backend,
            entry.quant,
            entry.measured_gbps,
            entry.floor_gbps,
            entry.efficiency_pct,
            entry.gap_gbps,
            entry.avg_us,
            entry.bytes_moved_per_iter,
            if entry.below_floor_gate { "BELOW" } else { "PASS" }
        );
    }
    assert!(ledger.hardware_floor_gbps.is_finite() && ledger.hardware_floor_gbps > 0.0);
    assert!(ledger.host_floor_gbps.is_finite() && ledger.host_floor_gbps > 0.0);
    assert_eq!(ledger.passing_count + ledger.below_gate_count, ledger.entries.len());

    if auto.backend() == AccelBackend::Metal {
        let metal_entries: Vec<&KernelFloorEntry> = ledger
            .entries
            .iter()
            .filter(|e| e.backend == "metal")
            .collect();
        assert!(
            metal_entries.len() >= 10,
            "expected 10 Metal Tier-A entries, got {}",
            metal_entries.len()
        );
        for expected in [
            "Q4_K",
            "Q6_K",
            "Q8_0",
            "Q4_0",
            "IQ4_XS",
            "MXFP4",
            "W4_HADAMARD",
            "W8_HADAMARD",
            "FP8",
            "NVFP4",
        ] {
            assert!(
                metal_entries.iter().any(|e| e.quant == expected),
                "missing metal entry for {expected}"
            );
        }
    }

    for pair in ledger.entries.windows(2) {
        assert!(pair[0].gap_gbps >= pair[1].gap_gbps);
    }

    Ok(())
}

unsafe extern "C" fn mock_cuda_device_bench_blackwell(
    spec: *const crate::ffi::PrismGpuGemvBenchSpecRaw,
    out: *mut crate::ffi::PrismGpuGemvBenchResultRaw,
) -> std::ffi::c_int {
    let Some(s) = (unsafe { spec.as_ref() }) else {
        return -1;
    };
    let Some(o) = (unsafe { out.as_mut() }) else {
        return -1;
    };
    if s.rows != BENCH_ROWS as u32
        || s.cols != BENCH_COLS as u32
        || s.num_slots < 8
        || s.warmup_iters == 0
        || s.measure_iters == 0
        || s.sample_weight_slot.is_null()
        || s.x_vec.is_null()
    {
        return -1;
    }
    // Validate CUDA production group size & f16 scale byte contracts.
    let expected_scale_bytes = match s.quant_mode {
        PRISM_METAL_QUANT_GGML => 0u32,
        PRISM_METAL_QUANT_W4_HADAMARD_128 | PRISM_METAL_QUANT_W8 => {
            if s.group_size != CUDA_DP4A_GROUP_SIZE as u32 {
                return -1;
            }
            s.rows * (s.cols / CUDA_DP4A_GROUP_SIZE as u32) * 2
        }
        PRISM_METAL_QUANT_FP8_E4M3 => s.rows * (s.cols / FP8_GROUP_SIZE as u32) * 2,
        PRISM_METAL_QUANT_NVFP4_E2M1 => s.rows * (s.cols / NVFP4_GROUP_SIZE as u32) * 2,
        _ => return -2,
    };
    if s.slot_scale_bytes != expected_scale_bytes {
        return -1;
    }
    let bytes_per_iter = u64::from(s.slot_weight_bytes)
        + u64::from(s.slot_scale_bytes)
        + (u64::from(s.rows) + u64::from(s.cols)) * 4;
    let simulated_gbps = match s.quant_mode {
        PRISM_METAL_QUANT_NVFP4_E2M1 => 740.0,
        PRISM_METAL_QUANT_W4_HADAMARD_128 => 700.0,
        _ => 640.0,
    };
    let secs_per_iter = (bytes_per_iter as f64) / (simulated_gbps * 1e9);
    o.bytes_per_iter = bytes_per_iter;
    o.measured_gbps = simulated_gbps;
    o.avg_us = secs_per_iter * 1e6;
    0
}

unsafe extern "C" fn mock_cuda_device_bench_ada_no_nvfp4(
    spec: *const crate::ffi::PrismGpuGemvBenchSpecRaw,
    out: *mut crate::ffi::PrismGpuGemvBenchResultRaw,
) -> std::ffi::c_int {
    let Some(s) = (unsafe { spec.as_ref() }) else {
        return -1;
    };
    if s.quant_mode == PRISM_METAL_QUANT_NVFP4_E2M1 {
        return -2;
    }
    unsafe { mock_cuda_device_bench_blackwell(spec, out) }
}

#[test]
fn simulated_cuda_device_only_bench_covers_all_tier_a_and_skips_unsupported_sm()
-> Result<(), Box<dyn std::error::Error>> {
    let x = build_input_vector(BENCH_COLS);
    let floor = 800.0;

    let blackwell = measure_device_bench_tier_a(
        DeviceBenchProfile {
            backend: "cuda",
            w4_w8_group_size: CUDA_DP4A_GROUP_SIZE,
            fp8_nvfp4_f16_scales: true,
            bench_fn: mock_cuda_device_bench_blackwell,
        },
        floor,
        &x,
    )?;
    assert_eq!(blackwell.len(), 10, "expected all 10 CUDA Tier-A formats");
    let nvfp4 = blackwell
        .iter()
        .find(|e| e.quant == "NVFP4")
        .ok_or("missing NVFP4 entry")?;
    assert!(!nvfp4.below_floor_gate);
    assert!((nvfp4.efficiency_pct - 92.5).abs() < 0.01);
    let q4k = blackwell
        .iter()
        .find(|e| e.quant == "Q4_K")
        .ok_or("missing Q4_K entry")?;
    assert!(q4k.below_floor_gate);
    assert!((q4k.efficiency_pct - 80.0).abs() < 0.01);

    let ada = measure_device_bench_tier_a(
        DeviceBenchProfile {
            backend: "cuda",
            w4_w8_group_size: CUDA_DP4A_GROUP_SIZE,
            fp8_nvfp4_f16_scales: true,
            bench_fn: mock_cuda_device_bench_ada_no_nvfp4,
        },
        floor,
        &x,
    )?;
    assert_eq!(ada.len(), 9, "Ada sm_89 must cleanly skip NVFP4 (-2)");
    assert!(!ada.iter().any(|e| e.quant == "NVFP4"));
    Ok(())
}
