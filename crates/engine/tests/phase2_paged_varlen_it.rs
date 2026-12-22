//! Phase 2 Integration Tests:
//! 1. CoW reference-counted physical blocks & tenant-isolated prefix sharing (`GranulePagedKvAllocator`).
//! 2. 32–64 concurrent logical sequence scaling breaking the 16-slot ceiling.
//! 3. Unified mixed Prefill + Decode coalescing via `VarlenBatchCoordinator` (`forward_varlen_batch`)
//!    and automatic `HalError::Unavailable` fallback to legacy kernels.
//! 4. `PRISM_WEIGHT_REPACK=0` / `"false"` vs default AUTO plumbing & real Metal fallback.

#[path = "phase2_paged_varlen/helpers.rs"]
mod helpers;

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use prism_engine::error::InferError;
use prism_engine::placement::config::ModelArchConfig;
use prism_engine::runtime::causal_lm::{
    CausalLmModel, StepPriority, VarlenBatchCoordinator, VarlenStepTicket, VarlenTicketKind,
};
use prism_engine::scheduler::kv_pool::{
    GranulePagedKvAllocator, PagedKvLayout, ZERO_PADDING_BLOCK_ID, compute_prefix_block_hashes,
};
use prism_engine::scheduler::{
    ChunkedPrefillConfig, ContinuousBatchConfig, ContinuousBatchPlanner, QueuedRequest,
    RequestPriority,
};
use prism_hal::HalDevice;
use prism_hal::metal_graph::{
    PRISM_MAX_PAGED_SEQS, PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
    PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF,
};
use prism_protocol::{AccelBackend, QuantizationMode};

use self::helpers::{MockVarlenBackend, TestResult, write_tiny_qwen3_dir};

#[test]
fn cow_prefix_sharing_across_8_plus_concurrent_requests_and_tenant_isolation() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(2, 4, 0);
    let mut alloc = GranulePagedKvAllocator::with_total_blocks(64, layout, dev)?;

    let sys_prompt: Vec<u32> = (100..132).collect();
    let hashes = compute_prefix_block_hashes(&sys_prompt);
    assert_eq!(hashes.len(), 2);

    alloc.allocate_sequence(1, "tenant:alpha", 36, false)?;
    alloc.write_token_kv(1, 0, 5, &[1.5; 4], &[2.5; 4])?;
    alloc.write_token_kv(1, 1, 20, &[3.5; 4], &[4.5; 4])?;
    assert_eq!(alloc.register_prefix_blocks(1, &hashes)?, 2);

    let b0 = alloc.sequence_block_table(1).and_then(|t| t.physical_block(0)).ok_or("b0")?;
    let b1 = alloc.sequence_block_table(1).and_then(|t| t.physical_block(1)).ok_or("b1")?;
    assert_eq!((alloc.ref_count(b0), alloc.ref_count(b1)), (1, 1));

    // 10 additional concurrent requests share the 2 prefix blocks via O(1) refcount bumps.
    for req_id in 2..=11_u64 {
        alloc.allocate_sequence(req_id, "tenant:alpha", 0, false)?;
        assert_eq!(alloc.share_prefix_blocks(req_id, "tenant:alpha", &hashes)?, 2);
        alloc.ensure_tokens_capacity(req_id, 36)?;
        let tbl = alloc.sequence_block_table(req_id).ok_or("missing shared table")?;
        assert_eq!((tbl.physical_block(0), tbl.physical_block(1)), (Some(b0), Some(b1)));
        assert_eq!(tbl.logical_blocks(), 3);
    }
    assert_eq!((alloc.ref_count(b0), alloc.ref_count(b1)), (11, 11));
    assert_eq!(alloc.stats().used_blocks, 13);
    assert_eq!(alloc.cow_stats().shared_physical_blocks, 2);

    // CoW write on sequence 2 isolates mutation without corrupting sharers.
    alloc.write_token_kv(2, 0, 5, &[9.0; 4], &[8.0; 4])?;
    let b0_cow = alloc.sequence_block_table(2).and_then(|t| t.physical_block(0)).ok_or("cow")?;
    assert_ne!(b0_cow, b0);
    assert_eq!((alloc.ref_count(b0), alloc.ref_count(b0_cow)), (10, 1));
    assert_eq!(alloc.read_token_kv(1, 0, 5)?, ([1.5; 4].as_slice(), [2.5; 4].as_slice()));
    assert_eq!(alloc.read_token_kv(2, 0, 5)?, ([9.0; 4].as_slice(), [8.0; 4].as_slice()));

    // Tenant isolation & no_disk_cache hard lock.
    alloc.allocate_sequence(20, "tenant:beta", 0, false)?;
    assert_eq!(alloc.share_prefix_blocks(20, "tenant:beta", &hashes)?, 0);
    assert!(alloc.share_prefix_blocks(20, "tenant:alpha", &hashes).is_err());

    alloc.allocate_sequence(21, "tenant:alpha", 32, true)?;
    assert_eq!(alloc.share_prefix_blocks(21, "tenant:alpha", &hashes)?, 0);
    assert_eq!(alloc.register_prefix_blocks(21, &hashes)?, 0);

    for req_id in 2..=11_u64 {
        alloc.release_sequence(req_id);
    }
    assert_eq!((alloc.ref_count(b0), alloc.ref_count(b1)), (1, 1));
    for id in [1_u64, 20, 21] {
        alloc.release_sequence(id);
    }
    assert_eq!((alloc.ref_count(b0), alloc.ref_count(b1)), (0, 0));
    assert_eq!(alloc.free_block_count(), alloc.total_writable_blocks());
    assert_eq!(alloc.cow_stats().prefix_cached_blocks, 0);
    Ok(())
}

#[test]
fn paged_kv_admits_48_concurrent_sequences_breaking_16_slot_ceiling() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(32, 1024, 0);
    let mut kv = GranulePagedKvAllocator::with_device_resident_blocks(256, layout, dev)?;
    let mut planner = ContinuousBatchPlanner::new(ContinuousBatchConfig::new(
        PRISM_MAX_PAGED_SEQS as usize,
        ChunkedPrefillConfig::new(64, 10.0, 0.1),
    ))?;

    let shared_sys: Vec<u32> = (10..42).collect();
    let hashes = compute_prefix_block_hashes(&shared_sys);

    let seed_prompt: Vec<u32> = shared_sys.iter().copied().chain(200..208).collect();
    planner.enqueue(
        QueuedRequest {
            request_id: 1,
            priority: RequestPriority::Normal,
            cache_salt: "tenant:scale64".to_owned(),
            model_id: "m".to_owned(),
            prompt_tokens: seed_prompt,
            matched_prefix_len: 0,
            enqueue_step: 0,
            no_disk_cache: false,
        },
        8,
    )?;
    planner.admit_ready_requests(&mut kv)?;
    planner.sync_prefilled_tokens(1, 40, &mut kv)?;
    assert_eq!(kv.register_prefix_blocks(1, &hashes)?, 2);

    for id in 2..=48_u64 {
        let prompt: Vec<u32> = shared_sys
            .iter()
            .copied()
            .chain((0..8).map(|k| 1000 + (id as u32) * 16 + k))
            .collect();
        planner.enqueue(
            QueuedRequest {
                request_id: id,
                priority: RequestPriority::Normal,
                cache_salt: "tenant:scale64".to_owned(),
                model_id: "m".to_owned(),
                prompt_tokens: prompt,
                matched_prefix_len: 0,
                enqueue_step: 1,
                no_disk_cache: false,
            },
            8,
        )?;
        planner.admit_ready_requests(&mut kv)?;
        assert_eq!(kv.share_prefix_blocks(id, "tenant:scale64", &hashes)?, 2);
        planner.sync_prefilled_tokens(id, 40, &mut kv)?;
    }

    assert_eq!(planner.active_count(), 48);
    let step = planner.plan_step(&mut kv)?;
    assert_eq!(step.decode_steps.len(), 48);
    for d in &step.decode_steps {
        assert!(!d.block_table.physical_blocks().contains(&ZERO_PADDING_BLOCK_ID));
        assert_eq!(d.block_table.logical_blocks(), 3);
    }
    assert_eq!(kv.stats().used_blocks, 50);

    for id in 1..=48_u64 {
        assert!(planner.cancel_request(id, &mut kv));
    }
    assert_eq!(planner.active_count(), 0);
    assert_eq!(kv.stats().used_blocks, 0);
    assert_eq!(kv.cow_stats().total_block_refs, 0);
    Ok(())
}

#[test]
fn varlen_batch_coalesces_mixed_prefill_and_decode_and_falls_back_cleanly() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let mut kv = GranulePagedKvAllocator::with_device_resident_blocks(
        64,
        PagedKvLayout::new(2, 64, 0),
        dev,
    )?;
    let sys_prefix: Vec<u32> = (1..=16).collect();
    let hashes = compute_prefix_block_hashes(&sys_prefix);

    kv.allocate_sequence(1, "t", 20, false)?;
    kv.register_prefix_blocks(1, &hashes)?;
    let shared_b0 = kv.sequence_block_table(1).and_then(|t| t.physical_block(0)).ok_or("b0")? as u32;
    for id in 2..=6_u64 {
        kv.allocate_sequence(id, "t", 0, false)?;
        assert_eq!(kv.share_prefix_blocks(id, "t", &hashes)?, 1);
        kv.ensure_tokens_capacity(id, 24)?;
    }

    let backend = Arc::new(MockVarlenBackend::new(false));
    let coord = Arc::new(VarlenBatchCoordinator::new(true));
    let cancel = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(6));

    let mut handles = Vec::with_capacity(6);
    for idx in 0..6usize {
        let (b, c, bar, can) = (
            Arc::clone(&backend),
            Arc::clone(&coord),
            Arc::clone(&barrier),
            Arc::clone(&cancel),
        );
        let table: Vec<u32> = kv
            .sequence_block_table((idx + 1) as u64)
            .ok_or("missing table")?
            .physical_blocks()
            .iter()
            .map(|&p| p as u32)
            .collect();
        assert_eq!(table[0], shared_b0);
        handles.push(thread::spawn(move || {
            let _part = c.enter_participant();
            bar.wait();
            let is_decode = idx < 4;
            c.submit_and_wait_with_backend(
                b.as_ref(),
                |_| Ok::<(), InferError>(()),
                &can,
                VarlenStepTicket {
                    req_id: (idx + 1) as u64,
                    seq_id: idx,
                    slot_idx: idx,
                    kind: if is_decode {
                        VarlenTicketKind::Decode
                    } else {
                        VarlenTicketKind::PrefillChunk
                    },
                    priority: StepPriority::Normal,
                    start_pos: if is_decode { 18 } else { 16 },
                    tokens: if is_decode { vec![(idx + 5) as u32] } else { vec![10, 11, 12, 13, 14] },
                    block_table: table,
                    emit_final_output: true,
                    wants_logits: !is_decode,
                    vocab_size: 32,
                    ple_batch: None,
                    sample_params: None,
                },
            )
        }));
    }

    for (idx, h) in handles.into_iter().enumerate() {
        let out = h.join().map_err(|_| "worker panicked")??;
        assert!(out.used_varlen_kernel);
        if idx < 4 {
            assert_eq!((out.consumed_tokens, out.next_token), (1, Some((idx as u32 + 6) % 32)));
        } else {
            assert_eq!((out.consumed_tokens, out.next_token), (5, Some(15)));
            assert_eq!(out.logits.as_ref().map(Vec::len), Some(32));
        }
    }
    let stats = coord.stats();
    assert!(stats.varlen_steps_total >= 1);
    assert!(stats.mixed_prefill_decode_steps_total >= 1);
    assert_eq!((stats.decode_tokens_total, stats.prefill_tokens_total), (4, 10));
    let batches = backend.recorded_varlen.lock().map_err(|_| "lock poisoned")?;
    assert!(batches.iter().any(|b| {
        let has_mixed = b.seqs.iter().any(|s| s.token_count == 1)
            && b.seqs.iter().any(|s| s.token_count > 1);
        let tok_sum: usize = b.seqs.iter().map(|s| s.token_count as usize).sum();
        let decode_first = b
            .seqs
            .windows(2)
            .all(|w| !(w[0].token_count > 1 && w[1].token_count == 1));
        has_mixed
            && decode_first
            && tok_sum == b.token_ids.len()
            && b.output_mask.len() == b.token_ids.len()
            && b.block_tables.contains(&shared_b0)
    }));
    drop(batches);

    // Budget enforcement: > PRISM_MAX_VARLEN_TOKENS (512) prefill slice is capped cleanly at 512.
    let over_budget_out = coord.submit_and_wait_with_backend(
        backend.as_ref(),
        |_| Ok::<(), InferError>(()),
        &cancel,
        VarlenStepTicket {
            req_id: 99,
            seq_id: 0,
            slot_idx: 0,
            kind: VarlenTicketKind::PrefillChunk,
            priority: StepPriority::Normal,
            start_pos: 0,
            tokens: vec![7; 600],
            block_table: (1..=38_u32).collect(),
            emit_final_output: true,
            wants_logits: false,
            vocab_size: 32,
            ple_batch: None,
            sample_params: None,
        },
    )?;
    assert_eq!(over_budget_out.consumed_tokens, 512);
    assert_eq!(over_budget_out.next_token, None);

    // Part B: HalError::Unavailable automatic fallback verification.
    let fb_backend = Arc::new(MockVarlenBackend::new(true));
    let fb_coord = Arc::new(VarlenBatchCoordinator::new(true));
    let fb_barrier = Arc::new(Barrier::new(3));
    let fb_handles: Vec<_> = (0..3usize)
        .map(|idx| {
            let (b, c, bar, can) = (
                Arc::clone(&fb_backend),
                Arc::clone(&fb_coord),
                Arc::clone(&fb_barrier),
                Arc::clone(&cancel),
            );
            thread::spawn(move || {
                let _part = c.enter_participant();
                bar.wait();
                let is_decode = idx < 2;
                c.submit_and_wait_with_backend(
                    b.as_ref(),
                    |_| Ok::<(), InferError>(()),
                    &can,
                    VarlenStepTicket {
                        req_id: (idx + 1) as u64,
                        seq_id: idx,
                        slot_idx: idx,
                        kind: if is_decode {
                            VarlenTicketKind::Decode
                        } else {
                            VarlenTicketKind::PrefillChunk
                        },
                        priority: StepPriority::Normal,
                        start_pos: 0,
                        tokens: if is_decode { vec![3] } else { vec![5, 6, 7] },
                        block_table: vec![1],
                        emit_final_output: true,
                        wants_logits: false,
                        vocab_size: 32,
                        ple_batch: None,
                        sample_params: None,
                    },
                )
            })
        })
        .collect();
    for h in fb_handles {
        let out = h.join().map_err(|_| "fb worker panicked")??;
        assert!(!out.used_varlen_kernel);
    }
    assert!(!fb_coord.is_active());
    assert!(fb_coord.stats().fallback_steps_total >= 1);
    assert!(fb_backend.fallback_batch_calls.load(Ordering::Acquire) >= 1);
    assert!(fb_backend.fallback_prefill_calls.load(Ordering::Acquire) >= 1);
    Ok(())
}

#[test]
fn weight_repack_env_plumbing_and_real_metal_phase2_fallback() -> TestResult {
    let is_child_off = std::env::vars_os().any(|(k, v)| {
        k == "PRISM_WEIGHT_REPACK" && (v == "0" || v.eq_ignore_ascii_case("false"))
    });
    let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if dev.backend() != AccelBackend::Metal {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let model = CausalLmModel::load_with_quant(
        &dev,
        "p2-env-it".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    let st = model.phase2_status();
    assert!(st.paged_kv_num_blocks > 0);

    if is_child_off {
        assert!(st.weight_repack_off_requested);
        assert_ne!(st.configured_flags & PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF, 0);
        return Ok(());
    }

    assert!(!st.weight_repack_off_requested);
    assert_eq!(st.configured_flags, PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO);

    if let Some(graph) = model.metal_graph() {
        let coord = VarlenBatchCoordinator::new(true);
        let cancel = AtomicBool::new(false);
        let out = coord.submit_and_wait_with_backend(
            graph,
            |_| Ok::<(), InferError>(()),
            &cancel,
            VarlenStepTicket {
                req_id: 1,
                seq_id: 0,
                slot_idx: 0,
                kind: VarlenTicketKind::PrefillChunk,
                priority: StepPriority::Normal,
                start_pos: 0,
                tokens: vec![0, 1, 2],
                block_table: vec![1],
                emit_final_output: true,
                wants_logits: false,
                vocab_size: 32,
                ple_batch: None,
                sample_params: None,
            },
        )?;
        if model.phase2_status().varlen_batch_supported {
            assert!(out.used_varlen_kernel);
            assert!(coord.is_active());
        } else {
            assert!(!out.used_varlen_kernel);
            assert!(!coord.is_active());
        }
    }

    let exe = std::env::current_exe()?;
    for val in ["0", "false"] {
        let out = Command::new(&exe)
            .arg("--exact")
            .arg("weight_repack_env_plumbing_and_real_metal_phase2_fallback")
            .env("PRISM_WEIGHT_REPACK", val)
            .output()?;
        assert!(
            out.status.success(),
            "subprocess with PRISM_WEIGHT_REPACK={val} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(())
}

#[test]
fn bind_retained_prefix_blocks_evicts_old_prefix_key_on_partial_tail_overwrite() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(2, 4, 0);
    let mut alloc = GranulePagedKvAllocator::with_total_blocks(32, layout, dev)?;

    let tokens: Vec<u32> = (10..42).collect();
    let hashes = compute_prefix_block_hashes(&tokens);
    assert_eq!(hashes.len(), 2);

    alloc.allocate_sequence(1, "tenant:ret", 32, false)?;
    assert_eq!(alloc.register_prefix_blocks(1, &hashes)?, 2);
    assert_eq!(alloc.matching_prefix_blocks("tenant:ret", &hashes, false), 2);

    let detached = alloc
        .detach_sequence_blocks(1)
        .ok_or("expected detached blocks")?;
    assert_eq!(detached.len(), 2);

    // Bind 20 tokens (partial = 4 into tail block 1 with ref_count == 1):
    // block 0 stays indexed, while tail block 1 is reserved for overwrite and must be evicted from prefix_index.
    alloc.allocate_sequence(2, "tenant:ret", 0, false)?;
    let bound = alloc.bind_retained_prefix_blocks(2, &detached, 20)?;
    assert_eq!(bound, 20);
    assert_eq!(alloc.matching_prefix_blocks("tenant:ret", &hashes, false), 1);

    alloc.release_sequence(2);
    assert_eq!(alloc.free_block_count(), alloc.total_writable_blocks());
    Ok(())
}
