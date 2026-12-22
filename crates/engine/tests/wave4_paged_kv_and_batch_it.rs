//! Wave 4 Integration Tests:
//! 1. `GranulePagedKvAllocator` Block 0 padding + L2 Pinned RAM swap + L3 NVMe spill/restore
//!    + `no_disk_cache=true` zero-disk guarantee + Metal slot L2/L3 roundtrip.
//! 2. `ContinuousBatchPlanner` `B>1` mixed chunked-prefill + multi-sequence decode
//!    + `SwapToPinnedRam` preemption roundtrip + `CausalLmModel::continuous_batch_planner()`.
//! 3. 1-Step async Metal decode vs sync parity + mid-decode cancellation drain.
//! 4. Hybrid GDN multi-turn anchor checkpoint hit after trailing token divergence.

#[path = "wave4_paged_kv_and_batch/fixtures.rs"]
mod fixtures;
#[path = "wave4_paged_kv_and_batch/metal_cases.rs"]
mod metal_cases;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use prism_engine::placement::arbitrator::{
    GranuleKind, GranulePool, MemoryPressureYieldConfig, MemoryPressureYieldController,
    YieldDecision,
};
use prism_engine::runtime::causal_lm::{
    GenerateChatRequest, InsertMetalGdnAnchorArgs, MetalGdnAnchorCache, SamplingParams,
};
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::scheduler::kv_pool::{
    GdnAnchorBoundary, GranulePagedKvAllocator, KV_BLOCK_SIZE, PagedKvLayout, ZERO_PADDING_BLOCK_ID,
};
use prism_engine::scheduler::nvme_kv::NvmeKvTierPool;
use prism_engine::scheduler::radix::RadixPrefixCache;
use prism_engine::scheduler::{
    ChunkedPrefillConfig, ContinuousBatchConfig, ContinuousBatchPlanner, PreemptionAction,
    PrefillMode, QueuedRequest, RequestPriority, SequenceExecPhase,
};
use prism_hal::{HalDevice, OsMemoryPressureLevel, OsMemoryPressureSnapshot};
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

use self::fixtures::{
    TestResult, load_model_for_test, write_tiny_gdn_hybrid_model, write_tiny_qwen3_model,
};
use self::metal_cases::{
    verify_async_metal_decode_parity_and_cancel, verify_metal_slot_l2_l3_roundtrip_and_6_tenant_reload,
};

#[test]
fn paged_kv_block_zero_l2_pinned_l3_nvme_and_no_disk_cache_guarantees() -> TestResult {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(2, 4, 8);
    let block_bytes = layout.block_bytes()? as u64;
    let mut pool = GranulePool::with_granule_bytes(8, block_bytes);
    let mut alloc = GranulePagedKvAllocator::from_granule_pool(&pool, layout, dev.clone())?;
    assert_eq!(alloc.total_blocks(), 8);
    assert!(alloc.zero_padding_block().iter().all(|&v| v == 0.0));
    assert!(alloc.write_block_mut(ZERO_PADDING_BLOCK_ID).is_err());

    pool.acquire_granules(GranuleKind::MoeExpertSlot, 2)?;
    alloc.apply_granule_pool_ceiling(&pool);
    assert_eq!(alloc.effective_writable_blocks(), 5);

    let table = alloc.allocate_sequence(1, "tenant:alpha", KV_BLOCK_SIZE + 2, false)?;
    assert_eq!(table.logical_blocks(), 2);
    assert!(!table.physical_blocks().contains(&ZERO_PADDING_BLOCK_ID));
    assert_eq!(table.padded_blocks(4)[2..], [0, 0]);
    alloc.write_token_kv(1, 1, KV_BLOCK_SIZE + 1, &[2.5, -1.0, 4.0, 0.5], &[9.0, 8.0, 7.0, 6.0])?;

    assert_eq!(alloc.swap_out_to_pinned_ram(1)?, 2);
    assert_eq!(alloc.free_block_count(), 5);
    assert_eq!(alloc.swap_in_from_pinned_ram(1)?, 2);
    assert_eq!(
        alloc.read_token_kv(1, 1, KV_BLOCK_SIZE + 1)?,
        ([2.5, -1.0, 4.0, 0.5].as_slice(), [9.0, 8.0, 7.0, 6.0].as_slice())
    );

    let tmp = tempfile::tempdir()?;
    let nvme_dir = tmp.path().join("nvme-l3");
    let nvme = NvmeKvTierPool::new(nvme_dir.clone(), 128 * 1024, dev)?;
    assert_eq!(alloc.spill_sequence_to_nvme(1, &nvme)?, 2);
    assert!(nvme.bytes_written() > 0);
    assert_eq!(alloc.free_block_count(), 5);
    assert_eq!(alloc.restore_sequence_from_nvme(1, &nvme)?, 2);
    assert_eq!(
        alloc.read_token_kv(1, 1, KV_BLOCK_SIZE + 1)?,
        ([2.5, -1.0, 4.0, 0.5].as_slice(), [9.0, 8.0, 7.0, 6.0].as_slice())
    );

    let nvme_written_before = nvme.bytes_written();
    alloc.allocate_sequence(2, "tenant:secret", 4, true)?;
    let phys_secret = alloc
        .sequence_block_table(2)
        .and_then(|t| t.physical_block(0))
        .ok_or("missing secret block")?;
    alloc.write_token_kv(2, 0, 2, &[42.0, 13.0, -7.0, 99.0], &[1.0, 2.0, 3.0, 4.0])?;
    assert_eq!(alloc.swap_out_to_pinned_ram(2)?, 1);
    assert!(alloc.read_block(phys_secret)?.iter().all(|&v| v == 0.0));
    assert!(alloc.spill_sequence_to_nvme(2, &nvme).is_err());
    assert_eq!(nvme.bytes_written(), nvme_written_before);
    assert_eq!(nvme.rejected_writes(), 1);
    assert_eq!(nvme.used_bytes_sync(), 0);

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if auto_dev.backend() == AccelBackend::Metal {
        verify_metal_slot_l2_l3_roundtrip_and_6_tenant_reload(&auto_dev, tmp.path(), &nvme_dir, &nvme)?;
    }
    Ok(())
}

#[test]
fn continuous_batch_planner_mixed_prefill_decode_and_swap_preemption_roundtrip() -> TestResult {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_model(tmp.path(), 128)?;
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cpu_model = load_model_for_test(&cpu_dev, tmp.path(), "cb-cpu", QuantizationMode::Float, 128)?;
    assert_eq!(cpu_model.max_in_flight_requests(), usize::MAX);
    assert!(cpu_model.effective_batch_slots() > 1);
    let _model_planner = cpu_model.continuous_batch_planner()?;

    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if auto_dev.backend() == AccelBackend::Metal {
        let m_model = load_model_for_test(&auto_dev, tmp.path(), "cb-metal", QuantizationMode::W8HadamardAuto, 128)?;
        if let Some(g) = m_model.metal_graph() {
            let expected_slots = if m_model.phase2_status().paged_kv_enabled {
                m_model.phase2_status().max_paged_seqs as usize
            } else {
                g.kv_slot_count() as usize
            };
            assert_eq!(m_model.effective_batch_slots(), expected_slots);
            assert_eq!(
                m_model.max_in_flight_requests(),
                m_model.effective_batch_slots()
            );
            assert!(m_model.max_in_flight_requests() >= 1);
            let _m_planner = m_model.continuous_batch_planner()?;
        }
    }

    let layout = PagedKvLayout::new(1, 2, 8);
    let block_bytes = layout.block_bytes()? as u64;
    let mut granule_pool = GranulePool::with_granule_bytes(20, block_bytes);
    let mut kv = GranulePagedKvAllocator::from_granule_pool(&granule_pool, layout, cpu_dev)?;
    let mut yield_ctrl = MemoryPressureYieldController::new(
        granule_pool.max_total_bytes(),
        MemoryPressureYieldConfig { cooldown_ms: 500, ..Default::default() },
    );
    let mut planner = ContinuousBatchPlanner::new(ContinuousBatchConfig::new(
        4,
        ChunkedPrefillConfig::new(128, 10.0, 0.1),
    ))?;

    let mk_req = |id: u64, priority: RequestPriority, len: usize, no_disk: bool| QueuedRequest {
        request_id: id,
        priority,
        cache_salt: format!("cb:{id}"),
        model_id: "cb-cpu".to_owned(),
        prompt_tokens: (1..=len as u32).collect(),
        matched_prefix_len: 0,
        enqueue_step: 0,
        no_disk_cache: no_disk,
    };

    planner.enqueue(mk_req(1, RequestPriority::High, 48, false), 64)?;
    planner.enqueue(mk_req(2, RequestPriority::Low, 48, false), 64)?;
    planner.enqueue(mk_req(3, RequestPriority::Low, 32, true), 10)?;
    let step0 = planner.plan_step(&mut kv)?;
    assert_eq!(step0.prefill_mode, PrefillMode::Solo);
    assert_eq!(step0.prefill_steps.len(), 3);
    assert!(!step0.prefill_steps[1].block_table.physical_blocks().contains(&ZERO_PADDING_BLOCK_ID));
    kv.write_token_kv(2, 0, 17, &[7.25, -3.5], &[1.5, 8.5])?;
    planner.commit_step(&step0, &[], &mut kv);

    planner.enqueue(mk_req(4, RequestPriority::Normal, 16, false), 16)?;
    let step1 = planner.plan_step(&mut kv)?;
    assert_eq!(step1.prefill_mode, PrefillMode::Piggyback);
    assert_eq!(step1.decode_steps.len(), 3);
    assert_eq!(step1.prefill_steps.len(), 1);
    planner.commit_step(&step1, &[], &mut kv);

    let crit = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Critical,
        available_bytes: 0,
        total_bytes: granule_pool.max_total_bytes(),
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: true,
        source_tag: "test-crit".to_owned(),
    };
    let step2 = planner.plan_step_with_pressure(&mut kv, &crit, 100, &mut yield_ctrl, &mut granule_pool)?;
    assert!(matches!(step2.yield_decision, Some(YieldDecision::Shrink { .. })));
    assert!(step2.preemptions.iter().any(|p| p.request_id == 3 && p.action == PreemptionAction::Recompute && p.volatile_zeroed));
    assert!(step2.preemptions.iter().any(|p| p.request_id == 2 && p.action == PreemptionAction::SwapToPinnedRam));
    assert_eq!(planner.sequence_state(2).map(|s| s.phase), Some(SequenceExecPhase::SwappedPinned));
    planner.commit_step(&step2, &[], &mut kv);

    let norm = OsMemoryPressureSnapshot {
        level: OsMemoryPressureLevel::Normal,
        available_bytes: granule_pool.max_total_bytes(),
        total_bytes: granule_pool.max_total_bytes(),
        psi_some_avg10: 0.0,
        psi_full_avg10: 0.0,
        low_memory_signaled: false,
        source_tag: "test-norm".to_owned(),
    };
    for idx in 0..8u64 {
        let st = planner.plan_step_with_pressure(&mut kv, &norm, 700 + idx * 600, &mut yield_ctrl, &mut granule_pool)?;
        planner.commit_step(&st, &[], &mut kv);
    }
    assert_eq!(planner.sequence_state(2).map(|s| s.phase), Some(SequenceExecPhase::Decoding));
    assert_eq!(kv.read_token_kv(2, 0, 17)?, ([7.25, -3.5].as_slice(), [1.5, 8.5].as_slice()));
    assert!(planner.cancel_request(2, &mut kv));
    Ok(())
}

#[test]
fn async_metal_decode_matches_sync_bit_exact_and_drains_cancellation() -> TestResult {
    verify_async_metal_decode_parity_and_cancel()
}

#[test]
fn hybrid_gdn_multiturn_anchor_cache_hits_after_trailing_token_divergence() -> TestResult {
    let tmp = tempfile::tempdir()?;
    write_tiny_gdn_hybrid_model(tmp.path())?;
    let backend = if cfg!(target_os = "macos") {
        AccelBackend::Metal
    } else {
        AccelBackend::Cpu
    };
    let dev = HalDevice::initialize(backend, None)?;
    let model = load_model_for_test(&dev, tmp.path(), "gdn-w4", QuantizationMode::W4Hadamard, 256)?;

    let mut cache = MetalGdnAnchorCache::new(64 * 1024);
    cache.insert_anchor(
        InsertMetalGdnAnchorArgs {
            cache_salt: "s1",
            model_id: "qwen3.5",
            weight_fingerprint: "fp1",
            tokens: vec![29, 0, 1, 31],
            gdn_bytes: vec![0xAA; 64],
            boundary: GdnAnchorBoundary::TurnEnd,
            no_disk_cache: false,
        },
        &dev,
    );
    cache.insert_anchor(
        InsertMetalGdnAnchorArgs {
            cache_salt: "s1",
            model_id: "qwen3.5",
            weight_fingerprint: "fp1",
            tokens: vec![29, 0, 1, 31, 26, 29, 30, 26],
            gdn_bytes: vec![0xBB; 64],
            boundary: GdnAnchorBoundary::SystemPromptEnd,
            no_disk_cache: false,
        },
        &dev,
    );
    cache.insert_anchor(
        InsertMetalGdnAnchorArgs {
            cache_salt: "s1",
            model_id: "qwen3.5",
            weight_fingerprint: "fp1",
            tokens: vec![29, 0, 1, 31, 26, 29, 30, 26, 27, 26, 5, 6],
            gdn_bytes: vec![0xCC; 64],
            boundary: GdnAnchorBoundary::TurnEnd,
            no_disk_cache: false,
        },
        &dev,
    );
    cache.insert_anchor(
        InsertMetalGdnAnchorArgs {
            cache_salt: "s1",
            model_id: "qwen3.5",
            weight_fingerprint: "fp1",
            tokens: vec![9, 9, 9],
            gdn_bytes: vec![0xFF; 64],
            boundary: GdnAnchorBoundary::TurnEnd,
            no_disk_cache: true,
        },
        &dev,
    );
    assert_eq!(cache.len(), 3);
    let turn2_prompt = vec![29, 0, 1, 31, 26, 29, 30, 26, 28, 26, 10, 11];
    let hit = cache
        .match_longest_strict_prefix("s1", "qwen3.5", "fp1", &turn2_prompt)
        .ok_or("expected strict-prefix anchor hit after trailing <think> divergence")?;
    assert_eq!(hit.tokens.len(), 8);
    assert_eq!(hit.gdn_bytes[0], 0xBB);
    assert!(cache.match_longest_strict_prefix("s1", "qwen3.5", "fp2", &turn2_prompt).is_none());
    cache.purge_salt("s1", &dev);
    assert!(cache.is_empty());

    let radix = RadixPrefixCache::new(dev.clone(), 8, None);
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams { max_tokens: 4, temperature: 0.0, ..Default::default() };
    let env = EngineSubmitEnvelope { cache_salt: "gdn-think-salt".to_owned(), no_disk_cache: false, ..Default::default() };
    let msgs_t1 = vec![
        ChatMessageInput { role: "system".to_owned(), content: "a b c d e f g h".to_owned() },
        ChatMessageInput { role: "user".to_owned(), content: "i j k l m n o p".to_owned() },
    ];
    let prep_t1 = model.prepare_chat(&msgs_t1, false, None, None, Some(false))?;
    let t1_prompt_len = prep_t1.tokens().len();
    let t1_out = model.generate_prepared_chat(
        &GenerateChatRequest { messages: &msgs_t1, media: &[], params: &params, envelope: &env, cancel: &cancel },
        None,
        prep_t1,
        None,
        &radix,
        |_| {},
    )?;
    assert_eq!(t1_out.radix_hit_tokens, 0);

    if dev.backend() == AccelBackend::Metal {
        for k in 0..4usize {
            let other_msgs = vec![ChatMessageInput { role: "user".to_owned(), content: format!("q r s t {}", (b'u' + k as u8) as char) }];
            let other_env = EngineSubmitEnvelope { cache_salt: format!("evict-gdn-{k}"), no_disk_cache: false, ..Default::default() };
            let _ = model.generate_chat(&dev, &radix, &GenerateChatRequest { messages: &other_msgs, media: &[], params: &params, envelope: &other_env, cancel: &cancel }, |_| {})?;
        }
    }

    let mut msgs_t2 = msgs_t1.clone();
    msgs_t2.push(ChatMessageInput { role: "assistant".to_owned(), content: t1_out.text });
    msgs_t2.push(ChatMessageInput { role: "user".to_owned(), content: "u v w x".to_owned() });
    let prep_t2 = model.prepare_chat(&msgs_t2, false, None, None, Some(false))?;
    let t2_out = model.generate_prepared_chat(
        &GenerateChatRequest { messages: &msgs_t2, media: &[], params: &params, envelope: &env, cancel: &cancel },
        None,
        prep_t2,
        None,
        &radix,
        |_| {},
    )?;
    assert!(
        t2_out.radix_hit_tokens > 0 && t2_out.radix_hit_tokens < t1_prompt_len,
        "Turn 2 must hit pre-<think> GDN anchor after trailing template divergence (got hit={} vs t1_prompt_len={})",
        t2_out.radix_hit_tokens,
        t1_prompt_len
    );
    assert!(
        t2_out.radix_hit_tokens * 100 >= t1_prompt_len * 70,
        "expected >=70% GDN anchor prefix hit rate (got {}/{})",
        t2_out.radix_hit_tokens,
        t1_prompt_len
    );
    let prep_cold = model.prepare_chat(&msgs_t2, false, None, None, Some(false))?;
    let cold_env = EngineSubmitEnvelope { cache_salt: "gdn-cold-ref".to_owned(), no_disk_cache: true, ..Default::default() };
    let cold_t2 = model.generate_prepared_chat(
        &GenerateChatRequest { messages: &msgs_t2, media: &[], params: &params, envelope: &cold_env, cancel: &cancel },
        None,
        prep_cold,
        None,
        &radix,
        |_| {},
    )?;
    assert_eq!(t2_out.text, cold_t2.text, "GDN restored Turn 2 must match cold baseline bit-exact");
    Ok(())
}
