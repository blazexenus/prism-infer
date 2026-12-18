use prism_hal::{HalDevice, OsMemoryPressureLevel, OsMemoryPressureSnapshot};
use prism_protocol::AccelBackend;

use super::{ContinuousBatchConfig, ContinuousBatchPlanner, SequenceExecPhase};
use crate::placement::arbitrator::{
    GranulePool, MemoryPressureYieldConfig, MemoryPressureYieldController, YieldDecision,
};
use crate::scheduler::core::{
    ChunkedPrefillConfig, PreemptionAction, PrefillMode, QueuedRequest, RequestPriority,
};
use crate::scheduler::kv_pool::{GranulePagedKvAllocator, PagedKvLayout, ZERO_PADDING_BLOCK_ID};

fn make_req(id: u64, priority: RequestPriority, prompt_len: usize, no_disk: bool) -> QueuedRequest {
    QueuedRequest {
        request_id: id,
        priority,
        cache_salt: format!("t:{id}"),
        model_id: "m1".to_owned(),
        prompt_tokens: (1..=prompt_len as u32).collect(),
        matched_prefix_len: 0,
        enqueue_step: 0,
        no_disk_cache: no_disk,
    }
}

#[test]
fn continuous_batch_mixed_chunked_prefill_and_multi_decode_with_block_tables()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(1, 2, 16);
    let mut kv = GranulePagedKvAllocator::with_total_blocks(32, layout, dev)?;
    let cfg = ContinuousBatchConfig::new(4, ChunkedPrefillConfig::new(128, 10.0, 0.1));
    let mut planner = ContinuousBatchPlanner::new(cfg)?;

    planner.enqueue(make_req(1, RequestPriority::Normal, 16, false), 4)?;
    planner.enqueue(make_req(2, RequestPriority::Normal, 16, false), 4)?;
    let p0 = planner.plan_step(&mut kv)?;
    assert_eq!(p0.prefill_mode, PrefillMode::Solo);
    assert_eq!(p0.prefill_steps.len(), 2);
    assert!(p0.decode_steps.is_empty());
    planner.commit_step(&p0, &[], &mut kv);

    planner.enqueue(make_req(3, RequestPriority::Normal, 128, false), 4)?;
    let p1 = planner.plan_step(&mut kv)?;
    assert_eq!(p1.prefill_mode, PrefillMode::Piggyback);
    assert_eq!(p1.decode_steps.len(), 2);
    assert_eq!(p1.prefill_steps.len(), 1);
    assert_eq!(p1.prefill_steps[0].request_id, 3);
    assert_eq!(p1.prefill_steps[0].chunk_len, 64);
    assert!(!p1.decode_steps[0].block_table.physical_blocks().contains(&ZERO_PADDING_BLOCK_ID));
    assert!(!p1.prefill_steps[0].block_table.physical_blocks().contains(&ZERO_PADDING_BLOCK_ID));
    planner.commit_step(&p1, &[], &mut kv);
    Ok(())
}

#[test]
fn continuous_batch_executes_pressure_yield_swap_pinned_and_recompute_transitions()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(1, 2, 8);
    let block_bytes = layout.block_bytes()? as u64;
    let mut granule_pool = GranulePool::with_granule_bytes(16, block_bytes); // 15 writable blocks
    let mut kv = GranulePagedKvAllocator::from_granule_pool(&granule_pool, layout, dev)?;
    let mut yield_ctrl = MemoryPressureYieldController::new(
        granule_pool.max_total_bytes(),
        MemoryPressureYieldConfig {
            cooldown_ms: 1_000,
            ..Default::default()
        },
    );
    let cfg = ContinuousBatchConfig::new(4, ChunkedPrefillConfig::new(128, 10.0, 0.1));
    let mut planner = ContinuousBatchPlanner::new(cfg)?;

    // Seq 1 (High, 48 tok = 3 blk), Seq 2 (Low, 48 tok = 3 blk -> SwapToPinnedRam),
    // Seq 3 (Low, 32 tok = 2 blk, rem 10 <= 32 + no_disk_cache -> Recompute).
    planner.enqueue(make_req(1, RequestPriority::High, 48, false), 64)?;
    planner.enqueue(make_req(2, RequestPriority::Low, 48, false), 64)?;
    planner.enqueue(make_req(3, RequestPriority::Low, 32, true), 10)?;
    let p0 = planner.plan_step(&mut kv)?;
    planner.commit_step(&p0, &[], &mut kv);
    assert_eq!(kv.used_blocks(), 8);

    let crit = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Critical,
        available_bytes: 0,
        total_bytes: granule_pool.max_total_bytes(),
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: true,
        source_tag: "test".to_owned(),
    };
    let p1 = planner.plan_step_with_pressure(&mut kv, &crit, 100, &mut yield_ctrl, &mut granule_pool)?;
    assert!(matches!(p1.yield_decision, Some(YieldDecision::Shrink { .. })));
    assert!(p1.admission_paused);
    assert!(p1.preemptions.iter().any(|e| {
        e.request_id == 3 && e.action == PreemptionAction::Recompute && e.volatile_zeroed
    }));
    assert!(
        p1.preemptions
            .iter()
            .any(|e| e.request_id == 2 && e.action == PreemptionAction::SwapToPinnedRam)
    );
    assert_eq!(planner.sequence_state(2).map(|s| s.phase), Some(SequenceExecPhase::SwappedPinned));
    assert!(planner.sequence_state(3).is_none());
    assert_eq!(planner.waiting_count(), 1);
    planner.commit_step(&p1, &[], &mut kv);

    let norm = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Normal,
        available_bytes: granule_pool.max_total_bytes(),
        total_bytes: granule_pool.max_total_bytes(),
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: false,
        source_tag: "test".to_owned(),
    };
    let p_wait = planner.plan_step_with_pressure(&mut kv, &norm, 200, &mut yield_ctrl, &mut granule_pool)?;
    planner.commit_step(&p_wait, &[], &mut kv);
    for step in 0..4u64 {
        let pr = planner.plan_step_with_pressure(
            &mut kv,
            &norm,
            1_500 + step * 1_100,
            &mut yield_ctrl,
            &mut granule_pool,
        )?;
        planner.commit_step(&pr, &[], &mut kv);
    }
    assert_eq!(planner.sequence_state(2).map(|s| s.phase), Some(SequenceExecPhase::Decoding));
    assert!(planner.cancel_request(2, &mut kv));
    Ok(())
}

#[test]
fn continuous_batch_per_request_step_planning_syncs_prefix_and_commits_multi_token_decode()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(1, 2, 16);
    let mut kv = GranulePagedKvAllocator::with_total_blocks(32, layout, dev)?;
    let cfg = ContinuousBatchConfig::new(4, ChunkedPrefillConfig::new(256, 10.0, 0.1));
    let mut planner = ContinuousBatchPlanner::new(cfg)?;

    planner.enqueue(make_req(10, RequestPriority::Low, 128, false), 8)?;
    planner.enqueue(make_req(11, RequestPriority::High, 16, false), 4)?;
    let admitted = planner.admit_ready_requests(&mut kv)?;
    assert_eq!(admitted, vec![11, 10]);

    // Prefix hit fast-forwards seq 11 directly into Decoding while seq 10 remains Prefilling.
    planner.sync_prefilled_tokens(11, 16, &mut kv)?;
    assert_eq!(planner.sequence_state(11).map(|s| s.phase), Some(SequenceExecPhase::Decoding));
    assert_eq!(planner.sequence_state(10).map(|s| s.phase), Some(SequenceExecPhase::Prefilling));

    // Planning step for seq 10 sees active decoder 11 and switches chunk sizing to Piggyback.
    let plan_10 = planner.plan_step_for_request(10, &mut kv)?;
    assert_eq!(plan_10.prefill_mode, PrefillMode::Piggyback);
    assert_eq!(plan_10.prefill_steps.len(), 1);
    assert_eq!(plan_10.prefill_steps[0].request_id, 10);
    assert!(plan_10.decode_steps.is_empty());
    planner.commit_step(&plan_10, &[], &mut kv);

    // Multi-token speculative decode acceptance finishes seq 11 at max_new_tokens=4 cleanly.
    assert!(!planner.commit_decoded_tokens(11, 3, false, &mut kv)?);
    assert!(planner.sequence_state(11).is_some());
    assert!(planner.commit_decoded_tokens(11, 1, false, &mut kv)?);
    assert!(planner.sequence_state(11).is_none());

    // Cancelling seq 10 frees remaining KV blocks.
    assert!(planner.cancel_request(10, &mut kv));
    assert_eq!(kv.used_blocks(), 0);
    Ok(())
}
