//! L3 Tier-A per-kernel `Decode Floor` hardware streaming bandwidth microbenchmark ledger.
//!
//! Measures true cache-evicted streaming memory bandwidth for both host RAM (`cpu_simd`) and the
//! active GPU accelerator (`metal` / `cuda` / `vulkan`), then compares each Tier-A production GEMV
//! kernel against the `85.0%` hardware decode floor gate.

use std::time::Instant;

use prism_protocol::AccelBackend;

use crate::ggml_quant::GgmlQuantKind;
use crate::storage_io::measure_host_bandwidth_floor_gbps;
use crate::{HalDevice, HalError, W8GemvShape};

/// Minimum percentage of the hardware streaming read floor required to pass the L3 decode gate.
pub const DECODE_FLOOR_GATE_PCT: f64 = 85.0;

const FLOOR_GATE_RATIO: f64 = DECODE_FLOOR_GATE_PCT / 100.0;
const HOST_FLOOR_PROBE_BYTES: usize = 64 * 1024 * 1024;
const BENCH_ROWS: usize = 4096;
const BENCH_COLS: usize = 4096;
const CPU_ROTATING_POOL_TARGET_BYTES: usize = 64 * 1024 * 1024;
const CPU_WARMUP_ITERS: usize = 2;
const CPU_MEASURE_ITERS: usize = 8;
const GPU_ROTATING_POOL_TARGET_BYTES: usize = 128 * 1024 * 1024;
const GPU_WARMUP_ITERS: usize = 4;
const GPU_MEASURE_ITERS: usize = 16;

const W4_W8_GROUP_SIZE: usize = 128;
const CUDA_DP4A_GROUP_SIZE: usize = 64;
const FP8_GROUP_SIZE: usize = 128;
const NVFP4_GROUP_SIZE: usize = 16;

const TIER_A_GGML_KINDS: [(GgmlQuantKind, &str); 6] = [
    (GgmlQuantKind::Q4K, "Q4_K"),
    (GgmlQuantKind::Q6K, "Q6_K"),
    (GgmlQuantKind::Q80, "Q8_0"),
    (GgmlQuantKind::Q40, "Q4_0"),
    (GgmlQuantKind::Iq4Xs, "IQ4_XS"),
    (GgmlQuantKind::Mxfp4, "MXFP4"),
];

const PRISM_METAL_QUANT_W8: u32 = 0;
const PRISM_METAL_QUANT_W4_HADAMARD_128: u32 = 1;
const PRISM_METAL_QUANT_FP8_E4M3: u32 = 2;
const PRISM_METAL_QUANT_NVFP4_E2M1: u32 = 4;
const PRISM_METAL_QUANT_GGML: u32 = 5;

/// Single kernel entry in an L3 Tier-A decode floor microbenchmark ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelFloorEntry {
    pub backend: String,
    pub op: String,
    pub quant: String,
    pub rows: usize,
    pub cols: usize,
    pub bytes_moved_per_iter: u64,
    pub measured_gbps: f64,
    pub floor_gbps: f64,
    pub efficiency_pct: f64,
    pub below_floor_gate: bool,
    pub gap_gbps: f64,
    pub avg_us: f64,
}

struct KernelFloorSample<'a> {
    backend: &'a str,
    op: &'a str,
    quant: &'a str,
    rows: usize,
    cols: usize,
    bytes_moved_per_iter: u64,
    measured_gbps: f64,
    floor_gbps: f64,
    avg_us: f64,
}

impl KernelFloorEntry {
    #[must_use]
    fn from_sample(sample: KernelFloorSample<'_>) -> Self {
        let safe_measured = if sample.measured_gbps.is_finite() && sample.measured_gbps > 0.0 {
            sample.measured_gbps
        } else {
            0.0
        };
        let safe_floor = if sample.floor_gbps.is_finite() && sample.floor_gbps > 0.0 {
            sample.floor_gbps
        } else {
            0.0
        };
        let efficiency_pct = if safe_floor > 0.0 {
            (safe_measured / safe_floor) * 100.0
        } else {
            0.0
        };
        let below_floor_gate = efficiency_pct < DECODE_FLOOR_GATE_PCT;
        let gap_gbps = (FLOOR_GATE_RATIO * safe_floor - safe_measured).max(0.0);
        let safe_avg_us = if sample.avg_us.is_finite() && sample.avg_us > 0.0 {
            sample.avg_us
        } else {
            0.0
        };
        Self {
            backend: sample.backend.to_owned(),
            op: sample.op.to_owned(),
            quant: sample.quant.to_owned(),
            rows: sample.rows,
            cols: sample.cols,
            bytes_moved_per_iter: sample.bytes_moved_per_iter,
            measured_gbps: safe_measured,
            floor_gbps: safe_floor,
            efficiency_pct,
            below_floor_gate,
            gap_gbps,
            avg_us: safe_avg_us,
        }
    }
}

/// Complete L3 Tier-A per-kernel decode bandwidth ledger sorted by largest floor gap first.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeFloorLedger {
    pub backend: String,
    pub device_name: String,
    pub hardware_floor_gbps: f64,
    pub floor_gate_pct: f64,
    pub host_floor_gbps: f64,
    pub entries: Vec<KernelFloorEntry>,
    pub passing_count: usize,
    pub below_gate_count: usize,
}

fn backend_label(backend: AccelBackend) -> &'static str {
    match backend {
        AccelBackend::Metal => "metal",
        AccelBackend::Cuda => "cuda",
        AccelBackend::Vulkan => "vulkan",
        AccelBackend::Rocm => "rocm",
        AccelBackend::Cann => "cann",
        AccelBackend::Cpu => "cpu",
        AccelBackend::Auto => "auto",
    }
}

fn build_input_vector(cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|i| (((i % 15) as f32) - 7.0) * 0.0625)
        .collect()
}

fn build_ggml_weight_slot(
    kind: GgmlQuantKind,
    rows: usize,
    cols: usize,
    seed: usize,
) -> Result<Vec<u8>, HalError> {
    let rb = kind.row_bytes(cols)?;
    let bb = kind.block_bytes();
    let nb = cols / kind.block_elems();
    let total_bytes = rows
        .checked_mul(rb)
        .ok_or_else(|| HalError::InvalidArgument("GGML weight slot byte overflow".to_owned()))?;
    let mut raw = vec![0_u8; total_bytes];
    for (idx, byte) in raw.iter_mut().enumerate() {
        *byte = ((idx.wrapping_mul(37).wrapping_add(seed)) & 0xFF) as u8;
    }
    for r in 0..rows {
        let row_base = r * rb;
        for b in 0..nb {
            let blk = &mut raw[row_base + b * bb..row_base + (b + 1) * bb];
            patch_ggml_block_header(kind, blk, r, b);
        }
    }
    Ok(raw)
}

fn patch_ggml_block_header(kind: GgmlQuantKind, blk: &mut [u8], row: usize, blk_idx: usize) {
    match kind {
        GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
            blk[0] = 0x00;
            blk[1] = 0x2C;
            blk[2] = 0x00;
            blk[3] = 0x28;
        }
        GgmlQuantKind::Q6K => {
            blk[208] = 0x00;
            blk[209] = 0x2C;
        }
        GgmlQuantKind::Q40 | GgmlQuantKind::Q80 | GgmlQuantKind::Iq4Xs => {
            blk[0] = 0x00;
            blk[1] = 0x2E;
        }
        GgmlQuantKind::Mxfp4 => {
            blk[0] = 123_u8.wrapping_add(((row + blk_idx) % 3) as u8);
        }
        _ => {}
    }
}

fn build_packed_nibble_slot(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let bytes = rows.saturating_mul(cols.div_ceil(2));
    (0..bytes)
        .map(|i| ((i.wrapping_mul(29).wrapping_add(seed)) & 0xFF) as u8)
        .collect()
}

fn build_w8_slot(rows: usize, cols: usize, seed: usize) -> Vec<i8> {
    let len = rows.saturating_mul(cols);
    (0..len)
        .map(|i| (((i.wrapping_mul(31).wrapping_add(seed)) % 127) as i8).wrapping_sub(63))
        .collect()
}

fn build_fp8_e4m3_slot(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    // Valid finite FP8 E4M3 codes (mantissa/exponent in normal range, avoiding NaN 0x7F/0xFF).
    let len = rows.saturating_mul(cols);
    (0..len)
        .map(|i| {
            let sign = (((i + seed) & 1) as u8) << 7;
            let mag = 0x20_u8.wrapping_add(((i.wrapping_mul(19) + seed) % 0x28) as u8);
            sign | mag
        })
        .collect()
}

fn build_f32_scales(rows: usize, cols: usize, group_size: usize) -> Vec<f32> {
    let count = rows.saturating_mul(cols.div_ceil(group_size));
    (0..count)
        .map(|i| 0.03125_f32 + ((i % 7) as f32) * 0.0078125_f32)
        .collect()
}

fn build_f16_scale_bytes(rows: usize, cols: usize, group_size: usize) -> Vec<u8> {
    let count = rows.saturating_mul(cols.div_ceil(group_size));
    let mut out = Vec::with_capacity(count.saturating_mul(2));
    // Valid small positive FP16 values around 0.03125..0.0625 (0x2800..0x2C00).
    for i in 0..count {
        let bits = 0x2800_u16.wrapping_add(((i % 16) as u16) << 6);
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn compute_rotating_slot_count(slot_bytes: usize, target_bytes: usize, min_slots: usize, max_slots: usize) -> usize {
    if slot_bytes == 0 {
        return min_slots;
    }
    target_bytes.div_ceil(slot_bytes).clamp(min_slots, max_slots)
}

fn measure_cpu_simd_tier_a(
    device: &HalDevice,
    host_floor_gbps: f64,
    x: &[f32],
) -> Result<Vec<KernelFloorEntry>, HalError> {
    let mut entries = Vec::with_capacity(TIER_A_GGML_KINDS.len());
    let mut y = vec![0.0_f32; BENCH_ROWS];
    let x_bytes = x.len().saturating_mul(std::mem::size_of::<f32>());
    let y_bytes = y.len().saturating_mul(std::mem::size_of::<f32>());

    for (idx, &(kind, label)) in TIER_A_GGML_KINDS.iter().enumerate() {
        let template = build_ggml_weight_slot(kind, BENCH_ROWS, BENCH_COLS, 11 + idx * 7)?;
        let slot_bytes = template.len();
        let num_slots = compute_rotating_slot_count(
            slot_bytes,
            CPU_ROTATING_POOL_TARGET_BYTES,
            4,
            8,
        );
        let mut slots = Vec::with_capacity(num_slots);
        for s in 0..num_slots {
            let mut copy = template.clone();
            // Touch first/mid/last page distinctly to prevent OS copy-on-write sharing.
            let salt = ((s * 53 + idx * 17) | 1) as u8;
            if let Some(last) = copy.last_mut() {
                *last ^= salt & 0x0F;
            }
            slots.push(copy);
        }

        for it in 0..CPU_WARMUP_ITERS {
            let slot = &slots[it % num_slots];
            device.gemv_ggml_cpu_simd(kind, BENCH_ROWS, BENCH_COLS, slot, x, &mut y)?;
            std::hint::black_box(y[0]);
        }

        let started = Instant::now();
        for it in 0..CPU_MEASURE_ITERS {
            let slot = &slots[(CPU_WARMUP_ITERS + it) % num_slots];
            device.gemv_ggml_cpu_simd(kind, BENCH_ROWS, BENCH_COLS, slot, x, &mut y)?;
            std::hint::black_box(y[0]);
        }
        let elapsed_secs = started.elapsed().as_secs_f64();
        if !y[0].is_finite() {
            return Err(HalError::KernelFailed(format!(
                "cpu_simd {label} produced non-finite output"
            )));
        }
        if !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
            return Err(HalError::KernelFailed(format!(
                "cpu_simd {label} recorded invalid elapsed time: {elapsed_secs}"
            )));
        }

        let bytes_moved = (slot_bytes + x_bytes + y_bytes) as u64;
        let total_bytes = (bytes_moved as f64) * (CPU_MEASURE_ITERS as f64);
        let measured_gbps = (total_bytes / elapsed_secs) / 1_000_000_000.0;
        let avg_us = (elapsed_secs * 1_000_000.0) / (CPU_MEASURE_ITERS as f64);
        entries.push(KernelFloorEntry::from_sample(KernelFloorSample {
            backend: "cpu_simd",
            op: "gemv",
            quant: label,
            rows: BENCH_ROWS,
            cols: BENCH_COLS,
            bytes_moved_per_iter: bytes_moved,
            measured_gbps,
            floor_gbps: host_floor_gbps,
            avg_us,
        }));
    }

    Ok(entries)
}

struct DeviceBenchProfile {
    backend: &'static str,
    w4_w8_group_size: usize,
    fp8_nvfp4_f16_scales: bool,
    bench_fn: crate::ffi::BenchGemvKernelFn,
}

fn run_device_gemv_bench(
    bench_fn: crate::ffi::BenchGemvKernelFn,
    quant_mode: u32,
    ggml_type: u32,
    group_size: usize,
    weight_slot: &[u8],
    scale_slot: Option<&[u8]>,
    x: &[f32],
) -> Result<crate::ffi::PrismGpuGemvBenchResultRaw, HalError> {
    let slot_weight_bytes = u32::try_from(weight_slot.len())
        .map_err(|_| HalError::InvalidArgument("GPU weight slot exceeds u32".to_owned()))?;
    let slot_scale_bytes = match scale_slot {
        Some(s) => u32::try_from(s.len())
            .map_err(|_| HalError::InvalidArgument("GPU scale slot exceeds u32".to_owned()))?,
        None => 0,
    };
    let per_slot = weight_slot
        .len()
        .saturating_add(scale_slot.map_or(0, <[u8]>::len));
    let num_slots = compute_rotating_slot_count(
        per_slot,
        GPU_ROTATING_POOL_TARGET_BYTES,
        8,
        16,
    );
    let spec = crate::ffi::PrismGpuGemvBenchSpecRaw {
        quant_mode,
        ggml_type,
        rows: BENCH_ROWS as u32,
        cols: BENCH_COLS as u32,
        group_size: group_size as u32,
        slot_weight_bytes,
        slot_scale_bytes,
        num_slots: num_slots as u32,
        warmup_iters: GPU_WARMUP_ITERS as u32,
        measure_iters: GPU_MEASURE_ITERS as u32,
        sample_weight_slot: weight_slot.as_ptr(),
        sample_scale_slot: scale_slot.map_or(std::ptr::null(), <[u8]>::as_ptr),
        x_vec: x.as_ptr(),
    };
    let mut result = crate::ffi::PrismGpuGemvBenchResultRaw::default();
    let rc = unsafe { bench_fn(&spec, &mut result) };
    if rc == -2 {
        return Err(HalError::Unavailable(
            "GPU GEMV kernel unavailable for requested format".to_owned(),
        ));
    }
    if rc != 0 {
        return Err(HalError::KernelFailed(format!(
            "device bench_gemv_kernel failed with rc={rc}"
        )));
    }
    Ok(result)
}

fn measure_device_bench_tier_a(
    profile: DeviceBenchProfile,
    hardware_floor_gbps: f64,
    x: &[f32],
) -> Result<Vec<KernelFloorEntry>, HalError> {
    let mut entries = Vec::with_capacity(TIER_A_GGML_KINDS.len() + 4);

    for (idx, &(kind, label)) in TIER_A_GGML_KINDS.iter().enumerate() {
        let weight_slot = build_ggml_weight_slot(kind, BENCH_ROWS, BENCH_COLS, 101 + idx * 13)?;
        match run_device_gemv_bench(
            profile.bench_fn,
            PRISM_METAL_QUANT_GGML,
            kind.ggml_type_id(),
            profile.w4_w8_group_size,
            &weight_slot,
            None,
            x,
        ) {
            Ok(res) => entries.push(KernelFloorEntry::from_sample(KernelFloorSample {
                backend: profile.backend,
                op: "gemv",
                quant: label,
                rows: BENCH_ROWS,
                cols: BENCH_COLS,
                bytes_moved_per_iter: res.bytes_per_iter,
                measured_gbps: res.measured_gbps,
                floor_gbps: hardware_floor_gbps,
                avg_us: res.avg_us,
            })),
            Err(HalError::Unavailable(_)) => {}
            Err(err) => return Err(err),
        }
    }

    let half_scales = build_f16_scale_bytes(BENCH_ROWS, BENCH_COLS, profile.w4_w8_group_size);
    let w4_slot = build_packed_nibble_slot(BENCH_ROWS, BENCH_COLS, 41);
    match run_device_gemv_bench(
        profile.bench_fn,
        PRISM_METAL_QUANT_W4_HADAMARD_128,
        0,
        profile.w4_w8_group_size,
        &w4_slot,
        Some(&half_scales),
        x,
    ) {
        Ok(res) => entries.push(KernelFloorEntry::from_sample(KernelFloorSample {
            backend: profile.backend,
            op: "gemv",
            quant: "W4_HADAMARD",
            rows: BENCH_ROWS,
            cols: BENCH_COLS,
            bytes_moved_per_iter: res.bytes_per_iter,
            measured_gbps: res.measured_gbps,
            floor_gbps: hardware_floor_gbps,
            avg_us: res.avg_us,
        })),
        Err(HalError::Unavailable(_)) => {}
        Err(err) => return Err(err),
    }

    let w8_i8 = build_w8_slot(BENCH_ROWS, BENCH_COLS, 53);
    let w8_bytes: Vec<u8> = w8_i8.iter().map(|&v| v as u8).collect();
    match run_device_gemv_bench(
        profile.bench_fn,
        PRISM_METAL_QUANT_W8,
        0,
        profile.w4_w8_group_size,
        &w8_bytes,
        Some(&half_scales),
        x,
    ) {
        Ok(res) => entries.push(KernelFloorEntry::from_sample(KernelFloorSample {
            backend: profile.backend,
            op: "gemv",
            quant: "W8_HADAMARD",
            rows: BENCH_ROWS,
            cols: BENCH_COLS,
            bytes_moved_per_iter: res.bytes_per_iter,
            measured_gbps: res.measured_gbps,
            floor_gbps: hardware_floor_gbps,
            avg_us: res.avg_us,
        })),
        Err(HalError::Unavailable(_)) => {}
        Err(err) => return Err(err),
    }

    let fp8_scales = if profile.fp8_nvfp4_f16_scales {
        build_f16_scale_bytes(BENCH_ROWS, BENCH_COLS, FP8_GROUP_SIZE)
    } else {
        f32_slice_to_le_bytes(&build_f32_scales(BENCH_ROWS, BENCH_COLS, FP8_GROUP_SIZE))
    };
    let fp8_slot = build_fp8_e4m3_slot(BENCH_ROWS, BENCH_COLS, 67);
    match run_device_gemv_bench(
        profile.bench_fn,
        PRISM_METAL_QUANT_FP8_E4M3,
        0,
        FP8_GROUP_SIZE,
        &fp8_slot,
        Some(&fp8_scales),
        x,
    ) {
        Ok(res) => entries.push(KernelFloorEntry::from_sample(KernelFloorSample {
            backend: profile.backend,
            op: "gemv",
            quant: "FP8",
            rows: BENCH_ROWS,
            cols: BENCH_COLS,
            bytes_moved_per_iter: res.bytes_per_iter,
            measured_gbps: res.measured_gbps,
            floor_gbps: hardware_floor_gbps,
            avg_us: res.avg_us,
        })),
        Err(HalError::Unavailable(_)) => {}
        Err(err) => return Err(err),
    }

    let nvfp4_scales = if profile.fp8_nvfp4_f16_scales {
        build_f16_scale_bytes(BENCH_ROWS, BENCH_COLS, NVFP4_GROUP_SIZE)
    } else {
        f32_slice_to_le_bytes(&build_f32_scales(BENCH_ROWS, BENCH_COLS, NVFP4_GROUP_SIZE))
    };
    let nvfp4_slot = build_packed_nibble_slot(BENCH_ROWS, BENCH_COLS, 79);
    match run_device_gemv_bench(
        profile.bench_fn,
        PRISM_METAL_QUANT_NVFP4_E2M1,
        0,
        NVFP4_GROUP_SIZE,
        &nvfp4_slot,
        Some(&nvfp4_scales),
        x,
    ) {
        Ok(res) => entries.push(KernelFloorEntry::from_sample(KernelFloorSample {
            backend: profile.backend,
            op: "gemv",
            quant: "NVFP4",
            rows: BENCH_ROWS,
            cols: BENCH_COLS,
            bytes_moved_per_iter: res.bytes_per_iter,
            measured_gbps: res.measured_gbps,
            floor_gbps: hardware_floor_gbps,
            avg_us: res.avg_us,
        })),
        Err(HalError::Unavailable(_)) => {}
        Err(err) => return Err(err),
    }

    Ok(entries)
}

fn time_resident_loop<F>(
    backend: &str,
    quant: &str,
    bytes_moved: u64,
    floor_gbps: f64,
    num_slots: usize,
    mut run_iter: F,
) -> Result<Option<KernelFloorEntry>, HalError>
where
    F: FnMut(usize) -> Result<f32, HalError>,
{
    for it in 0..GPU_WARMUP_ITERS {
        match run_iter(it % num_slots) {
            Ok(sample) => {
                std::hint::black_box(sample);
            }
            Err(HalError::Unavailable(_)) => return Ok(None),
            Err(err) => return Err(err),
        }
    }

    let started = Instant::now();
    let mut last_sample = 0.0_f32;
    for it in 0..GPU_MEASURE_ITERS {
        last_sample = run_iter((GPU_WARMUP_ITERS + it) % num_slots)?;
        std::hint::black_box(last_sample);
    }
    let elapsed_secs = started.elapsed().as_secs_f64();
    if !last_sample.is_finite() || !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
        return Err(HalError::KernelFailed(format!(
            "{backend} {quant} produced invalid timing or non-finite output"
        )));
    }
    let total_bytes = (bytes_moved as f64) * (GPU_MEASURE_ITERS as f64);
    let measured_gbps = (total_bytes / elapsed_secs) / 1_000_000_000.0;
    let avg_us = (elapsed_secs * 1_000_000.0) / (GPU_MEASURE_ITERS as f64);
    Ok(Some(KernelFloorEntry::from_sample(KernelFloorSample {
        backend,
        op: "gemv",
        quant,
        rows: BENCH_ROWS,
        cols: BENCH_COLS,
        bytes_moved_per_iter: bytes_moved,
        measured_gbps,
        floor_gbps,
        avg_us,
    })))
}

fn measure_resident_gpu_tier_a(
    device: &HalDevice,
    hardware_floor_gbps: f64,
    x: &[f32],
) -> Result<Vec<KernelFloorEntry>, HalError> {
    let backend = backend_label(device.backend());
    let mut entries = Vec::new();
    let mut y = vec![0.0_f32; BENCH_ROWS];
    let io_bytes = (BENCH_COLS + BENCH_ROWS).saturating_mul(std::mem::size_of::<f32>());

    if device.supports_ggml_resident() {
        for (idx, &(kind, label)) in TIER_A_GGML_KINDS.iter().enumerate() {
            let slot_data = build_ggml_weight_slot(kind, BENCH_ROWS, BENCH_COLS, 211 + idx * 19)?;
            let num_slots = compute_rotating_slot_count(
                slot_data.len(),
                GPU_ROTATING_POOL_TARGET_BYTES,
                4,
                8,
            );
            let mut bufs = Vec::with_capacity(num_slots);
            for _ in 0..num_slots {
                let Some(buf) = device.register_u8_buffer(&slot_data) else {
                    break;
                };
                bufs.push(buf);
            }
            if bufs.is_empty() {
                continue;
            }
            let bytes_moved = (slot_data.len() + io_bytes) as u64;
            let active_slots = bufs.len();
            if let Some(entry) = time_resident_loop(
                backend,
                label,
                bytes_moved,
                hardware_floor_gbps,
                active_slots,
                |slot| {
                    device.gemv_ggml_resident(kind, BENCH_ROWS, BENCH_COLS, x, &bufs[slot], &mut y)?;
                    Ok(y[0])
                },
            )? {
                entries.push(entry);
            }
        }
    }

    let scales_128 = build_f32_scales(BENCH_ROWS, BENCH_COLS, W4_W8_GROUP_SIZE);
    let shape_128 = W8GemvShape {
        out_dim: BENCH_ROWS,
        in_dim: BENCH_COLS,
        group_size: W4_W8_GROUP_SIZE,
    };
    let scales_128_bytes = scales_128.len().saturating_mul(std::mem::size_of::<f32>());

    let w4_slot = build_packed_nibble_slot(BENCH_ROWS, BENCH_COLS, 41);
    let w4_slots = compute_rotating_slot_count(
        w4_slot.len() + scales_128_bytes,
        GPU_ROTATING_POOL_TARGET_BYTES,
        4,
        8,
    );
    let mut w4_pairs = Vec::with_capacity(w4_slots);
    for _ in 0..w4_slots {
        if let (Some(wb), Some(sb)) = (
            device.register_u8_buffer(&w4_slot),
            device.register_f32_buffer(&scales_128),
        ) {
            w4_pairs.push((wb, sb));
        }
    }
    if !w4_pairs.is_empty() {
        let bytes_moved = (w4_slot.len() + scales_128_bytes + io_bytes) as u64;
        if let Some(entry) = time_resident_loop(
            backend,
            "W4_HADAMARD",
            bytes_moved,
            hardware_floor_gbps,
            w4_pairs.len(),
            |slot| {
                let (wb, sb) = &w4_pairs[slot];
                device.gemv_w4a32_resident(shape_128, x, wb, sb, &mut y)?;
                Ok(y[0])
            },
        )? {
            entries.push(entry);
        }
    }
    drop(w4_pairs);

    let w8_slot = build_w8_slot(BENCH_ROWS, BENCH_COLS, 53);
    let w8_slots = compute_rotating_slot_count(
        w8_slot.len() + scales_128_bytes,
        GPU_ROTATING_POOL_TARGET_BYTES,
        4,
        8,
    );
    let mut w8_pairs = Vec::with_capacity(w8_slots);
    for _ in 0..w8_slots {
        if let (Some(wb), Some(sb)) = (
            device.register_i8_buffer(&w8_slot),
            device.register_f32_buffer(&scales_128),
        ) {
            w8_pairs.push((wb, sb));
        }
    }
    if !w8_pairs.is_empty() {
        let bytes_moved = (w8_slot.len() + scales_128_bytes + io_bytes) as u64;
        if let Some(entry) = time_resident_loop(
            backend,
            "W8_HADAMARD",
            bytes_moved,
            hardware_floor_gbps,
            w8_pairs.len(),
            |slot| {
                let (wb, sb) = &w8_pairs[slot];
                device.gemv_w8a32_resident(shape_128, x, wb, sb, &mut y)?;
                Ok(y[0])
            },
        )? {
            entries.push(entry);
        }
    }
    drop(w8_pairs);

    if device.supports_fp8_resident() {
        let fp8_scales = build_f32_scales(BENCH_ROWS, BENCH_COLS, FP8_GROUP_SIZE);
        let fp8_scale_bytes = fp8_scales.len().saturating_mul(std::mem::size_of::<f32>());
        let fp8_shape = W8GemvShape {
            out_dim: BENCH_ROWS,
            in_dim: BENCH_COLS,
            group_size: FP8_GROUP_SIZE,
        };
        let fp8_slot = build_fp8_e4m3_slot(BENCH_ROWS, BENCH_COLS, 67);
        let fp8_slots = compute_rotating_slot_count(
            fp8_slot.len() + fp8_scale_bytes,
            GPU_ROTATING_POOL_TARGET_BYTES,
            4,
            8,
        );
        let mut fp8_pairs = Vec::with_capacity(fp8_slots);
        for _ in 0..fp8_slots {
            if let (Some(wb), Some(sb)) = (
                device.register_u8_buffer(&fp8_slot),
                device.register_f32_buffer(&fp8_scales),
            ) {
                fp8_pairs.push((wb, sb));
            }
        }
        if !fp8_pairs.is_empty() {
            let bytes_moved = (fp8_slot.len() + fp8_scale_bytes + io_bytes) as u64;
            if let Some(entry) = time_resident_loop(
                backend,
                "FP8",
                bytes_moved,
                hardware_floor_gbps,
                fp8_pairs.len(),
                |slot| {
                    let (wb, sb) = &fp8_pairs[slot];
                    device.gemv_fp8_resident(fp8_shape, x, wb, sb, &mut y)?;
                    Ok(y[0])
                },
            )? {
                entries.push(entry);
            }
        }
    }

    if device.supports_nvfp4_resident() {
        let nvfp4_scales = build_f32_scales(BENCH_ROWS, BENCH_COLS, NVFP4_GROUP_SIZE);
        let nvfp4_scale_bytes = nvfp4_scales.len().saturating_mul(std::mem::size_of::<f32>());
        let nvfp4_slot = build_packed_nibble_slot(BENCH_ROWS, BENCH_COLS, 79);
        let nvfp4_shape = W8GemvShape {
            out_dim: BENCH_ROWS,
            in_dim: BENCH_COLS,
            group_size: NVFP4_GROUP_SIZE,
        };
        let nvfp4_slots = compute_rotating_slot_count(
            nvfp4_slot.len() + nvfp4_scale_bytes,
            GPU_ROTATING_POOL_TARGET_BYTES,
            4,
            8,
        );
        let mut nvfp4_pairs = Vec::with_capacity(nvfp4_slots);
        for _ in 0..nvfp4_slots {
            if let (Some(wb), Some(sb)) = (
                device.register_u8_buffer(&nvfp4_slot),
                device.register_f32_buffer(&nvfp4_scales),
            ) {
                nvfp4_pairs.push((wb, sb));
            }
        }
        if !nvfp4_pairs.is_empty() {
            let bytes_moved = (nvfp4_slot.len() + nvfp4_scale_bytes + io_bytes) as u64;
            if let Some(entry) = time_resident_loop(
                backend,
                "NVFP4",
                bytes_moved,
                hardware_floor_gbps,
                nvfp4_pairs.len(),
                |slot| {
                    let (wb, sb) = &nvfp4_pairs[slot];
                    device.gemv_nvfp4_resident(nvfp4_shape, x, wb, sb, &mut y)?;
                    Ok(y[0])
                },
            )? {
                entries.push(entry);
            }
        }
    }

    Ok(entries)
}

impl HalDevice {
    /// Measures the L3 Tier-A per-kernel decode bandwidth floor ledger across CPU SIMD golden
    /// GGML formats and the active GPU backend's native quantized GEMV kernels.
    pub fn measure_tier_a_decode_floor_ledger(&self) -> Result<DecodeFloorLedger, HalError> {
        let host_floor_gbps = measure_host_bandwidth_floor_gbps(HOST_FLOOR_PROBE_BYTES);
        if !host_floor_gbps.is_finite() || host_floor_gbps <= 0.0 {
            return Err(HalError::KernelFailed(format!(
                "host bandwidth floor measurement failed: {host_floor_gbps}"
            )));
        }

        let hardware_floor_gbps = if self.backend() == AccelBackend::Cpu {
            host_floor_gbps
        } else {
            self.measure_decode_floor_gbps()?
        };

        let x = build_input_vector(BENCH_COLS);
        let mut entries = measure_cpu_simd_tier_a(self, host_floor_gbps, &x)?;

        match self.backend() {
            AccelBackend::Metal => {
                #[cfg(target_os = "macos")]
                {
                    let mut metal_entries = measure_device_bench_tier_a(
                        DeviceBenchProfile {
                            backend: "metal",
                            w4_w8_group_size: W4_W8_GROUP_SIZE,
                            fp8_nvfp4_f16_scales: false,
                            bench_fn: crate::ffi::prism_metal_bench_gemv_kernel,
                        },
                        hardware_floor_gbps,
                        &x,
                    )?;
                    entries.append(&mut metal_entries);
                }
            }
            AccelBackend::Cuda
            | AccelBackend::Vulkan
            | AccelBackend::Rocm
            | AccelBackend::Cann => {
                let mut gpu_entries = if let Some(bench_fn) = self.vtable.bench_gemv_kernel_fn {
                    measure_device_bench_tier_a(
                        DeviceBenchProfile {
                            backend: backend_label(self.backend()),
                            w4_w8_group_size: CUDA_DP4A_GROUP_SIZE,
                            fp8_nvfp4_f16_scales: true,
                            bench_fn,
                        },
                        hardware_floor_gbps,
                        &x,
                    )?
                } else {
                    measure_resident_gpu_tier_a(self, hardware_floor_gbps, &x)?
                };
                entries.append(&mut gpu_entries);
            }
            AccelBackend::Cpu | AccelBackend::Auto => {}
        }

        entries.sort_by(|a, b| {
            b.gap_gbps
                .total_cmp(&a.gap_gbps)
                .then_with(|| a.efficiency_pct.total_cmp(&b.efficiency_pct))
                .then_with(|| a.backend.cmp(&b.backend))
                .then_with(|| a.quant.cmp(&b.quant))
        });

        let passing_count = entries.iter().filter(|e| !e.below_floor_gate).count();
        let below_gate_count = entries.len().saturating_sub(passing_count);

        Ok(DecodeFloorLedger {
            backend: backend_label(self.backend()).to_owned(),
            device_name: self.info().device_name.clone(),
            hardware_floor_gbps,
            floor_gate_pct: DECODE_FLOOR_GATE_PCT,
            host_floor_gbps,
            entries,
            passing_count,
            below_gate_count,
        })
    }
}

#[cfg(test)]
mod tests;
