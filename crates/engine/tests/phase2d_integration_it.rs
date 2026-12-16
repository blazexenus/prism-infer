//! Phase 2D Engine Black-Box Integration Tests:
//! 1. ABI 210 `ExecPlan` (MLA + Mamba-2 + TP=2) compilation/execution on real C11 `prism_exec_runtime.c` + 2-rank `HalCommGroup` collectives.
//! 2. Vulkan embedded SPIR-V 1.3 verification, macOS MoltenVK ban, and truthful empty-dir plugin inventory.
//! 3. Native OS memory-pressure probe, hysteresis controller (`Normal -> Warning -> Critical -> Normal`), and `GranulePool` + `TieredExpertPool` + `SequenceKvState` yield/recovery.
//! 4. `PiiRedactor` + `RedactStreamRestorer` adversarial chunking and `ExactCache` tenant/salt/fingerprint isolation.
//! 5. Offline bundle `pull_model_file` SHA-256 atomic write/reject.

use prism_engine::loader::pull::{PullRequest, pull_model_file};
use prism_engine::placement::arbitrator::{
    GranuleKind, GranulePool, MemoryPressureYieldConfig, MemoryPressureYieldController,
    YieldDecision,
};
use prism_engine::placement::config::ModelArchConfig;
use prism_engine::policy::exact_cache::{CachedPayload, ExactCache, ExactCacheKey};
use prism_engine::policy::pii::{PiiRedactor, RedactStreamRestorer};
use prism_engine::runtime::exec_plan::{ExecOp, ExecPlan};
use prism_engine::scheduler::expert_cache::{ExpertKey, TieredExpertPool};
use prism_engine::scheduler::kv_pool::SequenceKvState;
use prism_hal::vulkan::{PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3};
use prism_hal::{
    HalCommGroup, HalDevice, HalError, HalExecOpKind, HalExecStepArgs, OsMemoryPressureLevel,
    OsMemoryPressureSnapshot, PRISM_HAL_ABI_VERSION, PRISM_STORAGE_ALIGN_BYTES,
    VulkanCapabilityProbe, discover_available_gpu_plugins, probe_backend_plugin_inventory,
    probe_os_memory_pressure, probe_vulkan_plugin_caps, validate_embedded_spirv_modules,
};
use prism_protocol::{AccelBackend, ExactCacheStatus, ModelPullSource};
use sha2::{Digest, Sha256};

type TestResult = Result<(), Box<dyn std::error::Error>>;
type RankStepOutput = Result<(u64, [f32; 4], [f32; 4], [f32; 8]), HalError>;

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[test]
fn phase2d_abi210_exec_plan_and_tp_all_reduce() -> TestResult {
    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;

    // Hybrid Mamba-2 (layer 0 = 'M') + MLA/DSA (layer 1 = '*') with TP=2.
    let arch_json = r#"{
        "model_type": "nemotron_mla_hybrid",
        "vocab_size": 32000,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "hybrid_override_pattern": "M*",
        "ssm_state_size": 64,
        "mamba_num_heads": 16,
        "mamba_head_dim": 32,
        "kv_lora_rank": 128,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 64,
        "index_topk": 256,
        "rms_norm_eps": 1e-6
    }"#;
    let arch = ModelArchConfig::from_json_str(arch_json)?;
    let plan = ExecPlan::compile_for_device_tp(&arch, &device, 1, false, 2);

    assert_eq!(plan.tp_size, 2);
    assert!(plan.ops.iter().any(|op| matches!(
        op,
        ExecOp::Mamba2SsmStep {
            layer_idx: 0,
            ssm_state_size: 64,
            ssm_num_heads: 16,
            ssm_head_dim: 32,
        }
    )));
    assert!(plan.ops.iter().any(|op| matches!(
        op,
        ExecOp::MlaAttentionStep {
            layer_idx: 1,
            kv_lora_rank: 128,
            qk_rope_head_dim: 32,
            index_topk: 256,
        }
    )));
    assert_eq!(
        plan.ops
            .iter()
            .filter(|op| matches!(op, ExecOp::AllReduceSum { tp_size: 2, .. }))
            .count(),
        4
    );

    let hal_desc = plan.to_hal_plan_desc();
    assert_eq!(hal_desc.abi_version, PRISM_HAL_ABI_VERSION);
    assert_eq!(hal_desc.abi_version, 210);
    assert_eq!(hal_desc.ops.len(), plan.ops.len());
    assert!(
        hal_desc
            .ops
            .iter()
            .any(|op| op.op_kind == HalExecOpKind::Mamba2SsmStep && op.param0 == 64)
    );
    assert!(
        hal_desc
            .ops
            .iter()
            .any(|op| op.op_kind == HalExecOpKind::MlaAttentionStep && op.param0 == 128)
    );
    assert!(
        hal_desc
            .ops
            .iter()
            .any(|op| op.op_kind == HalExecOpKind::AllReduceSum && op.param0 == 2)
    );

    let compiled_full = plan.compile_on_device(&device)?;
    assert_eq!(compiled_full.num_layers(), 2);
    assert_eq!(compiled_full.num_ops(), plan.ops.len());

    // Plans containing unimplemented C runtime ops (Mamba2SsmStep / MlaAttentionStep) must fail-fast.
    let single_comm = HalCommGroup::init_single(&device)?;
    let mut fail_out = [0.0_f32; 4];
    let fail_res = compiled_full.run(&mut HalExecStepArgs {
        hidden_in: Some(&[1.0_f32, 0.0, 0.0, 0.0]),
        hidden_out: &mut fail_out,
        norm_weight: Some(&[1.0_f32; 4]),
        residual_buf: Some(&[1.5_f32, -0.5, 2.0, 0.25]),
        aux_buf: None,
        dim: 4,
        token_count: 1,
        eps: 1e-6,
        comm_group: Some(&single_comm),
    });
    assert!(
        matches!(fail_res, Err(HalError::Unavailable(_))),
        "unimplemented ExecPlan ops must fail-fast, got {fail_res:?}"
    );

    // Filter to implemented C runtime ops (RmsNorm, ActMulQuant, AllReduceSum, LmHeadLogits)
    // and execute multi-rank (TP=2) real cross-thread collectives through C11 `prism_exec_runtime.c`.
    let mut runnable_desc = hal_desc.clone();
    runnable_desc.ops.retain(|op| {
        matches!(
            op.op_kind,
            HalExecOpKind::RmsNorm
                | HalExecOpKind::ActMulQuant
                | HalExecOpKind::HyperConnInject
                | HalExecOpKind::AllReduceSum
                | HalExecOpKind::LmHeadLogits
        )
    });
    let expected_ops = runnable_desc.ops.len();
    let compiled = prism_hal::CompiledExecPlan::compile(&device, &runnable_desc)?;
    assert_eq!(compiled.num_ops(), expected_ops);

    let uid = device.generate_comm_uid()?;
    let comm0 = HalCommGroup::init_rank(&device, 2, uid, 0, 0)?;
    let comm1 = HalCommGroup::init_rank(&device, 2, uid, 1, 0)?;

    let weight = [1.0_f32; 4];
    let residual_up = [1.5_f32, -0.5, 2.0, 0.25];
    let x0 = [1.0_f32, 0.0, 0.0, 0.0];
    let x1 = [0.0_f32, 2.0, 0.0, 0.0];

    let (t0_res, t1_res) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| -> RankStepOutput {
            let mut out = [0.0_f32; 4];
            let executed = compiled.run(&mut HalExecStepArgs {
                hidden_in: Some(&x0),
                hidden_out: &mut out,
                norm_weight: Some(&weight),
                residual_buf: Some(&residual_up),
                aux_buf: None,
                dim: 4,
                token_count: 1,
                eps: 1e-6,
                comm_group: Some(&comm0),
            })?;
            let mut ar_buf = [1.25_f32, -2.5, 3.75, 4.0];
            comm0.all_reduce_sum(&mut ar_buf)?;
            let mut gathered = [0.0_f32; 8];
            comm0.all_gather(&[1.25_f32, -2.5, 3.75, 4.0], &mut gathered)?;
            Ok((executed, out, ar_buf, gathered))
        });
        let h1 = scope.spawn(|| -> RankStepOutput {
            let mut out = [0.0_f32; 4];
            let executed = compiled.run(&mut HalExecStepArgs {
                hidden_in: Some(&x1),
                hidden_out: &mut out,
                norm_weight: Some(&weight),
                residual_buf: Some(&residual_up),
                aux_buf: None,
                dim: 4,
                token_count: 1,
                eps: 1e-6,
                comm_group: Some(&comm1),
            })?;
            let mut ar_buf = [10.0_f32, 20.0, 30.0, 40.0];
            comm1.all_reduce_sum(&mut ar_buf)?;
            let mut gathered = [0.0_f32; 8];
            comm1.all_gather(&[10.0_f32, 20.0, 30.0, 40.0], &mut gathered)?;
            Ok((executed, out, ar_buf, gathered))
        });
        (h0.join(), h1.join())
    });

    let (ops0, out0, ar0, g0) = t0_res.map_err(|_| "rank 0 thread panicked")??;
    let (ops1, out1, ar1, g1) = t1_res.map_err(|_| "rank 1 thread panicked")??;

    assert!(ops0 > 0);
    assert_eq!(ops0 as usize, expected_ops);
    assert_eq!(ops1 as usize, expected_ops);
    assert_eq!(out0, out1, "TP=2 AllReduce must synchronize identical outputs");
    assert!(out0.iter().all(|v| v.is_finite()));

    // Reference simulation of C runtime ops (RmsNorm + AllReduceSum + RmsNorm + SiLU*up + AllReduceSum per layer).
    let mut ref0 = x0;
    let mut ref1 = x1;
    let mut tmp = [0.0_f32; 4];
    for layer in 0..2usize {
        let _ = layer;
        device.rmsnorm_f32(&ref0, &weight, 1e-6, &mut tmp)?;
        ref0 = tmp;
        device.rmsnorm_f32(&ref1, &weight, 1e-6, &mut tmp)?;
        ref1 = tmp;
        for i in 0..4 {
            let sum = ref0[i] + ref1[i];
            ref0[i] = sum;
            ref1[i] = sum;
        }
        device.rmsnorm_f32(&ref0, &weight, 1e-6, &mut tmp)?;
        device.silu_mul_f32(&tmp, &residual_up, &mut ref0)?;
        device.rmsnorm_f32(&ref1, &weight, 1e-6, &mut tmp)?;
        device.silu_mul_f32(&tmp, &residual_up, &mut ref1)?;
        for i in 0..4 {
            let sum = ref0[i] + ref1[i];
            ref0[i] = sum;
            ref1[i] = sum;
        }
    }
    for (got, exp) in out0.iter().zip(ref0.iter()) {
        assert!(
            (got - exp).abs() < 1e-4,
            "ExecPlan numerical transform mismatch: got {got}, expected {exp}"
        );
    }

    // Direct AllReduceSum + AllGather exact verification
    let expected_sum = [11.25_f32, 17.5, 33.75, 44.0];
    let expected_gather = [1.25_f32, -2.5, 3.75, 4.0, 10.0, 20.0, 30.0, 40.0];
    assert_eq!(ar0, expected_sum);
    assert_eq!(ar1, expected_sum);
    assert_eq!(g0, expected_gather);
    assert_eq!(g1, expected_gather);

    Ok(())
}

#[test]
fn phase2d_vulkan_spirv_and_plugin_inventory() -> TestResult {
    let spirv_modules = validate_embedded_spirv_modules()?;
    assert_eq!(spirv_modules.len(), 4);
    let names: Vec<&str> = spirv_modules.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["vec_rmsnorm", "silu_mul", "gemv_f32", "wht_block"]
    );
    for module in &spirv_modules {
        assert_eq!(module.magic, PRISM_SPIRV_MAGIC);
        assert_eq!(module.magic, 0x0723_0203);
        assert_eq!(module.version, PRISM_SPIRV_VERSION_1_3);
        assert!(module.word_count >= 64);
        assert_ne!(module.checksum, 0);
    }

    let empty_dir = tempfile::tempdir()?;
    let vulkan_probe = probe_vulkan_plugin_caps(&[empty_dir.path()]);

    #[cfg(target_os = "macos")]
    {
        assert!(VulkanCapabilityProbe::is_moltenvk_blocked_on_macos());
        assert!(vulkan_probe.caps.blocked_moltenvk_on_macos);
        assert!(!vulkan_probe.caps.driver_available);
        assert!(!vulkan_probe.is_usable());
        assert!(matches!(
            VulkanCapabilityProbe::probe_builtin_vtable(),
            Err(HalError::Unavailable(_))
        ));
    }
    #[cfg(not(target_os = "macos"))]
    {
        assert!(!VulkanCapabilityProbe::is_moltenvk_blocked_on_macos());
        assert!(!vulkan_probe.caps.blocked_moltenvk_on_macos);
    }

    assert!(discover_available_gpu_plugins(&[empty_dir.path()]).is_empty());
    let inventory = probe_backend_plugin_inventory(&[empty_dir.path()]);
    assert_eq!(inventory.gpu_plugins.len(), 4);
    assert_eq!(inventory.coproc_plugins.len(), 7);
    assert_eq!(inventory.loaded_gpu_count(), 0);
    assert_eq!(inventory.loaded_coproc_count(), 0);
    for gpu in &inventory.gpu_plugins {
        assert!(!gpu.loaded);
        assert!(gpu.discovered_path.is_none());
        assert!(gpu.device_info.is_none());
        assert!(gpu.diagnostic.is_some());
    }
    for coproc in &inventory.coproc_plugins {
        assert!(!coproc.loaded);
        assert!(coproc.discovered_path.is_none());
        assert!(coproc.caps.is_none());
        assert!(coproc.diagnostic.is_some());
    }

    Ok(())
}

fn synthetic_pressure(
    level: OsMemoryPressureLevel,
    low_memory_signaled: bool,
) -> OsMemoryPressureSnapshot {
    OsMemoryPressureSnapshot {
        level,
        available_bytes: 2 * 1024 * 1024 * 1024,
        total_bytes: 16 * 1024 * 1024 * 1024,
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled,
        source_tag: "synthetic_test".to_owned(),
    }
}

#[test]
fn phase2d_os_pressure_hysteresis_and_granule_pool_yield() -> TestResult {
    // 1. Live OS memory pressure probe must report non-zero RAM and real platform source_tag.
    let live = probe_os_memory_pressure()?;
    assert!(live.total_bytes > 0);
    assert!(!live.source_tag.is_empty());
    #[cfg(target_os = "macos")]
    assert!(
        live.source_tag.starts_with("macos_"),
        "unexpected macOS source_tag: {}",
        live.source_tag
    );
    #[cfg(target_os = "linux")]
    assert!(
        live.source_tag.starts_with("linux_"),
        "unexpected Linux source_tag: {}",
        live.source_tag
    );
    #[cfg(target_os = "windows")]
    assert!(
        live.source_tag.starts_with("windows_"),
        "unexpected Windows source_tag: {}",
        live.source_tag
    );

    // 2. Coordinate GranulePool + MemoryPressureYieldController + TieredExpertPool + SequenceKvState.
    let mut granule_pool = GranulePool::new(100);
    granule_pool.acquire_granules(GranuleKind::KvSlab, 60)?;
    granule_pool.acquire_granules(GranuleKind::MoeExpertSlot, 40)?;

    let mut experts = TieredExpertPool::new(2, 6, PRISM_STORAGE_ALIGN_BYTES as u64);
    let hot_a = ExpertKey { layer_idx: 0, expert_id: 0 };
    let hot_b = ExpertKey { layer_idx: 0, expert_id: 1 };
    let cold_1 = ExpertKey { layer_idx: 0, expert_id: 2 };
    let cold_2 = ExpertKey { layer_idx: 0, expert_id: 3 };
    let cold_3 = ExpertKey { layer_idx: 0, expert_id: 4 };
    let cold_4 = ExpertKey { layer_idx: 0, expert_id: 5 };
    let payload = [0xAB_u8; 4096];

    // Pin hot_a & hot_b in Tier-1 VRAM and keep a cold set in Tier-2 RAM.
    let (_res_v, pin_handle) = experts.vram_pool_mut().resolve_topk_pinned(0, &[0, 1]);
    for k in [hot_a, hot_b, cold_1, cold_2, cold_3, cold_4] {
        experts.insert_ram_expert(k, 0, &payload[..1024], &payload[..1024], &payload[..1024])?;
    }
    let ram_before = experts.ram_resident_count();
    assert_eq!(ram_before, 6);

    // Allocate 2-layer SequenceKvState (max_seq=64 => 4 blocks/layer => 8 blocks total) and write 20 active tokens (2 active blocks/layer).
    let mut kv = SequenceKvState::allocate(2, 64, 8, false);
    let k_vec = [1.25_f32; 8];
    let v_vec = [-0.75_f32; 8];
    for pos in 0..20usize {
        let k_step: Vec<f32> = k_vec.iter().map(|&v| v + pos as f32).collect();
        let v_step: Vec<f32> = v_vec.iter().map(|&v| v - pos as f32).collect();
        for layer in &mut kv.layers {
            layer.append(&k_step, &v_step)?;
        }
    }
    let active_blocks_baseline = kv.total_active_blocks();
    let kv_bytes_baseline = kv.used_bytes();
    assert_eq!(active_blocks_baseline, 4);
    assert_eq!(kv.free_block_count(), 4);

    let mut ctrl = MemoryPressureYieldController::new(
        granule_pool.max_total_bytes(),
        MemoryPressureYieldConfig {
            normal_ratio: 1.00,
            warning_ratio: 0.70,
            critical_ratio: 0.35,
            cooldown_ms: 5_000,
            recovery_step: 0.35,
        },
    );

    // Normal baseline -> Hold
    let (d_norm, reclaim_norm) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
        0,
        &mut granule_pool,
    );
    assert_eq!(d_norm, YieldDecision::Hold);
    assert_eq!(reclaim_norm, (0, 0));

    // Warning -> immediate shrink to 0.70: MoE cold slots reclaimed first (0 KV, 30 MoE)
    let (d_warn, reclaim_warn) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Warning, false),
        1_000,
        &mut granule_pool,
    );
    let warn_ratio = match d_warn {
        YieldDecision::Shrink {
            target_ratio,
            level: OsMemoryPressureLevel::Warning,
            reclaim_bytes,
        } => {
            assert!(reclaim_bytes > 0);
            target_ratio
        }
        other => return Err(format!("expected Warning Shrink, got {other:?}").into()),
    };
    assert_eq!(reclaim_warn, (0, 30));
    assert_eq!(
        granule_pool.release_granules(GranuleKind::MoeExpertSlot, reclaim_warn.1),
        30
    );
    let freed_experts_warn = experts.apply_memory_pressure_ratio(warn_ratio);
    assert!(freed_experts_warn > 0);
    assert!(experts.ram_resident_count() < ram_before);
    assert!(experts.vram_pool().is_key_pinned(hot_a));
    assert!(experts.vram_pool().is_key_pinned(hot_b));
    assert_eq!(kv.total_active_blocks(), active_blocks_baseline);

    // Critical -> immediate shrink to 0.35: remaining 10 MoE + 25 KV reclaimed; inactive KV free blocks shrink while active KV stays intact
    let (d_crit, reclaim_crit) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Critical, true),
        2_000,
        &mut granule_pool,
    );
    let crit_ratio = match d_crit {
        YieldDecision::Shrink {
            target_ratio,
            level: OsMemoryPressureLevel::Critical,
            ..
        } => target_ratio,
        other => return Err(format!("expected Critical Shrink, got {other:?}").into()),
    };
    assert_eq!(reclaim_crit, (25, 10));
    granule_pool.release_granules(GranuleKind::MoeExpertSlot, reclaim_crit.1);
    granule_pool.release_granules(GranuleKind::KvSlab, reclaim_crit.0);
    assert_eq!(granule_pool.used_granules(), 35);

    let _ = experts.apply_memory_pressure_ratio(crit_ratio);
    // Pinned hot experts in VRAM MUST NOT be evicted even under Critical pressure.
    assert!(experts.vram_pool().is_key_pinned(hot_a));
    assert!(experts.vram_pool().is_key_pinned(hot_b));
    let freed_kv = kv.shrink_free_blocks_to(0);
    assert!(freed_kv > 0);
    assert!(kv.used_bytes() < kv_bytes_baseline);
    assert_eq!(kv.free_block_count(), 0);
    assert_eq!(kv.total_active_blocks(), active_blocks_baseline);
    assert_eq!(kv.seq_len(), 20);
    // Verify active KV token payloads remain bitwise untouched after shrink!
    for pos in 0..20usize {
        let expected_k: Vec<f32> = k_vec.iter().map(|&v| v + pos as f32).collect();
        let expected_v: Vec<f32> = v_vec.iter().map(|&v| v - pos as f32).collect();
        assert_eq!(kv.layers[0].key_at(pos), expected_k.as_slice());
        assert_eq!(kv.layers[0].val_at(pos), expected_v.as_slice());
    }

    // Short-term Normal return inside cooldown window -> MUST Hold (no thrash).
    for ts in [3_000_u64, 5_000, 6_999] {
        let (d, _) = ctrl.evaluate_and_apply_granules(
            &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
            ts,
            &mut granule_pool,
        );
        assert_eq!(d, YieldDecision::Hold);
    }

    // Brief Warning jitter at t=7_000 resets cooldown timer cleanly.
    let (d_jit, _) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Warning, false),
        7_000,
        &mut granule_pool,
    );
    assert_eq!(d_jit, YieldDecision::Hold);
    let (d_reset, _) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
        7_500,
        &mut granule_pool,
    );
    assert_eq!(d_reset, YieldDecision::Hold);
    let (d_pre, _) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
        12_499,
        &mut granule_pool,
    );
    assert_eq!(d_pre, YieldDecision::Hold);

    // Past cooldown (7_500 + 5_000 = 12_500) -> step 1 recovery to 0.70
    let (d_rec1, _) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
        12_500,
        &mut granule_pool,
    );
    assert!(matches!(
        d_rec1,
        YieldDecision::Recover { target_ratio } if (target_ratio - 0.70).abs() < 1e-9
    ));
    assert_eq!(granule_pool.effective_ceiling_granules(), 70);

    // Another cooldown window brings ratio smoothly from 0.70 -> 1.00.
    let (d_mid, _) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
        15_000,
        &mut granule_pool,
    );
    assert_eq!(d_mid, YieldDecision::Hold);
    let (d_rec2, _) = ctrl.evaluate_and_apply_granules(
        &synthetic_pressure(OsMemoryPressureLevel::Normal, false),
        17_500,
        &mut granule_pool,
    );
    assert!(matches!(
        d_rec2,
        YieldDecision::Recover { target_ratio } if (target_ratio - 1.00).abs() < 1e-9
    ));
    assert_eq!(granule_pool.effective_ceiling_granules(), 100);

    let full_expert_bytes = experts.full_budget_bytes();
    assert_eq!(experts.restore_budget_bytes(full_expert_bytes), full_expert_bytes);
    kv.restore_max_seq_len(64);
    assert_eq!(kv.used_bytes(), kv_bytes_baseline);

    experts.vram_pool_mut().release_step_pins(pin_handle);
    Ok(())
}

#[test]
fn phase2d_pii_redactor_and_exact_cache_isolation() -> TestResult {
    // 1. PiiRedactor + RedactStreamRestorer across adversarial 1-char and split-placeholder SSE chunks
    let redactor = PiiRedactor::new();
    let mut session = redactor.start_session();
    let sensitive_input = concat!(
        "Caller 13800138000 (ID 11010119900101123X) sent sk-proj-secret1234567890 ",
        "from 192.168.10.55 and 10.0.0.42 (public 8.8.8.8)."
    );
    let masked = session.redact_text(sensitive_input);
    assert!(!masked.contains("13800138000"));
    assert!(!masked.contains("11010119900101123X"));
    assert!(!masked.contains("sk-proj-secret1234567890"));
    assert!(!masked.contains("192.168.10.55"));
    assert!(!masked.contains("10.0.0.42"));
    assert!(masked.contains("8.8.8.8"));
    assert!(masked.contains("[[PII_PHONE_1]]"));
    assert!(masked.contains("[[PII_ID_1]]"));
    assert!(masked.contains("[[PII_SECRET_1]]"));
    assert!(masked.contains("[[PII_IP_1]]"));
    assert!(masked.contains("[[PII_IP_2]]"));

    // 1-char streaming restoration with decoy brackets
    let stream_text = format!("Echo [hdr] {masked} [[decoy]] end [tail");
    let expected_text = format!("Echo [hdr] {sensitive_input} [[decoy]] end [tail");
    let mut restorer = RedactStreamRestorer::new();
    let mut restored_1char = String::new();
    for ch in stream_text.chars() {
        let mut buf = [0_u8; 4];
        restored_1char.push_str(&restorer.push(ch.encode_utf8(&mut buf), &session));
    }
    restored_1char.push_str(&restorer.finish());
    assert_eq!(restored_1char, expected_text);

    // Explicit cuts inside placeholder delimiters
    let mut restorer_split = RedactStreamRestorer::new();
    let split_chunks = [
        "P=[",
        "[PII_",
        "PHONE_",
        "1]",
        "] ID=[",
        "[PII_ID_1]",
        "] KEY=[[PII_SECRET",
        "_1]] IP=[[PII_IP_1]]",
    ];
    let mut restored_split = String::new();
    for c in split_chunks {
        restored_split.push_str(&restorer_split.push(c, &session));
    }
    restored_split.push_str(&restorer_split.finish());
    assert_eq!(
        restored_split,
        "P=13800138000 ID=11010119900101123X KEY=sk-proj-secret1234567890 IP=192.168.10.55"
    );

    // 2. ExactCache strict isolation by (cache_salt, model_id, weight_fingerprint)
    let cache = ExactCache::new(4);
    let req_hash = ExactCache::hash_parts(&[b"chat", b"deterministic-prompt"]);
    let key_a = ExactCacheKey {
        cache_salt: "tenant-alpha".to_owned(),
        model_id: "qwen3-32b".to_owned(),
        weight_fingerprint: "sha256-v1".to_owned(),
        request_hash: req_hash,
    };
    assert_eq!(cache.get(&key_a, true, false).0, ExactCacheStatus::Miss);
    cache.insert(
        key_a.clone(),
        CachedPayload {
            content_type: "application/json",
            body: br#"{"tenant":"alpha"}"#.to_vec(),
        },
        true,
        false,
    );
    assert_eq!(cache.get(&key_a, true, false).0, ExactCacheStatus::Hit);

    // Different cache_salt, model_id, or weight_fingerprint MUST NOT cross-hit
    let diff_salt = ExactCacheKey {
        cache_salt: "tenant-beta".to_owned(),
        ..key_a.clone()
    };
    let diff_model = ExactCacheKey {
        model_id: "qwen3-72b".to_owned(),
        ..key_a.clone()
    };
    let diff_fp = ExactCacheKey {
        weight_fingerprint: "sha256-v2".to_owned(),
        ..key_a.clone()
    };
    assert_eq!(cache.get(&diff_salt, true, false).0, ExactCacheStatus::Miss);
    assert_eq!(cache.get(&diff_model, true, false).0, ExactCacheStatus::Miss);
    assert_eq!(cache.get(&diff_fp, true, false).0, ExactCacheStatus::Miss);
    // Confidential request bypasses cache even on exact key match
    assert_eq!(cache.get(&key_a, true, true).0, ExactCacheStatus::Bypass);
    Ok(())
}

#[tokio::test]
async fn phase2d_offline_bundle_pull_sha256_verification() -> TestResult {
    // OfflineBundle pull_model_file atomic write + SHA-256 tamper Fail-Fast with zero .part residue
    let tmp = tempfile::tempdir()?;
    let bundle_dir = tmp.path().join("offline_bundle");
    let out_ok = tmp.path().join("pull_ok");
    let out_bad = tmp.path().join("pull_bad");
    std::fs::create_dir_all(&bundle_dir)?;

    let weights_payload = b"PRISM_V3_SYNTHETIC_WEIGHTS_BLOB_2D";
    let expected_sha = sha256_hex(weights_payload);
    std::fs::write(bundle_dir.join("model.prism"), weights_payload)?;
    std::fs::write(
        bundle_dir.join("SHA256SUMS"),
        format!("{expected_sha}  model.prism\n"),
    )?;

    let ok_report = pull_model_file(PullRequest {
        source: ModelPullSource::OfflineBundle,
        repo: bundle_dir.to_string_lossy().into_owned(),
        file: "model.prism".to_owned(),
        out_dir: out_ok.clone(),
        sha256: None,
        revision: None,
    })
    .await?;
    assert!(ok_report.verified);
    assert_eq!(ok_report.sha256, expected_sha);
    assert_eq!(std::fs::read(out_ok.join("model.prism"))?, weights_payload);
    assert!(!out_ok.join("model.prism.part").exists());

    // Tampered explicit SHA-256 must fail fast and leave neither final file nor .part residue
    let bad_err = pull_model_file(PullRequest {
        source: ModelPullSource::OfflineBundle,
        repo: bundle_dir.to_string_lossy().into_owned(),
        file: "model.prism".to_owned(),
        out_dir: out_bad.clone(),
        sha256: Some("a".repeat(64)),
        revision: None,
    })
    .await
    .err()
    .ok_or("tampered sha256 must fail")?;
    assert!(matches!(
        bad_err,
        prism_engine::error::InferError::InvalidArtifact(_)
    ));
    assert!(!out_bad.join("model.prism").exists());
    assert!(!out_bad.join("model.prism.part").exists());
    Ok(())
}
