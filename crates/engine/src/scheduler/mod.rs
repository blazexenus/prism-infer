pub mod core;
pub mod dispatch;
pub mod expert_cache;
pub mod kv_pool;
pub mod nvme_kv;
pub mod radix;
pub mod telemetry;

pub use core::*;
pub use dispatch::*;
pub use kv_pool::{
    BlockTable, CowPrefixStats, GranulePagedKvAllocator, PagedKvLayout, PagedKvStats,
    ZERO_PADDING_BLOCK_ID, compute_prefix_block_hashes,
};

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::AccelBackend;

    use super::kv_pool::{
        GdnAnchorBoundary, GdnAnchorStore, GdnLayerSpec, GdnLayerState, KV_BLOCK_SIZE,
        LayerKvCache, RecurrentStatePool, RecurrentStateSlot, SequenceKvState,
    };
    use super::radix::{RadixPrefixCache, mix_media_frame_salt};
    use super::core::{
        ActiveSequenceInfo, ChunkedPrefillConfig, ChunkedPrefillController, LpmWaitQueue,
        PreemptionAction, PreemptionPolicy, PrefillMode, PromptLookupSpeculator, QueuedRequest,
        RequestPriority,
    };

    #[test]
    fn radix_cache_isolates_salts_and_enforces_no_disk_cache_hard_lock()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let tmp = tempfile::tempdir()?;
        let l3_dir = tmp.path().join("radix-l3");
        let cache = RadixPrefixCache::new(dev.clone(), 16, Some(l3_dir.clone()));

        let tokens = vec![101, 202, 303];
        let snap = vec![1.0, 2.0, 3.0, 4.0];

        // Insert confidential entry with no_disk_cache = true
        cache.insert_prefix("org:1:ws:2:rank:20", "qwen3", tokens.clone(), snap.clone(), true);

        // Exact salt hits
        let hit = cache.match_prefix("org:1:ws:2:rank:20", "qwen3", &[101, 202, 303, 404], true);
        assert_eq!(hit.map(|(n, _)| n), Some(3));

        // Cross-tenant or cross-rank salt MUST MISS
        assert!(cache.match_prefix("org:1:ws:3:rank:20", "qwen3", &tokens, true).is_none());
        assert!(cache.match_prefix("org:1:ws:2:rank:10", "qwen3", &tokens, false).is_none());

        // Verify nothing was written to L3 NVMe directory
        assert!(!l3_dir.exists() || std::fs::read_dir(&l3_dir)?.next().is_none());

        // SequenceKvState secure zero on release
        let mut kv = SequenceKvState::allocate(2, 8, 4, true);
        kv.layers[0].append(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0])?;
        kv.release(&dev);
        assert_eq!(kv.seq_len(), 0);
        assert!(kv.layers[0].k.iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[test]
    fn lpm_wait_queue_clusters_prefixes_respects_priority_and_ages_starved_requests() {
        let mut queue = LpmWaitQueue::new(4);

        // Low priority with long prefix, Normal with shorter prefix, Normal with longer prefix, High
        queue.push(QueuedRequest {
            request_id: 1,
            priority: RequestPriority::Low,
            cache_salt: "t1".to_owned(),
            model_id: "m1".to_owned(),
            prompt_tokens: vec![1, 2, 3, 4, 5],
            matched_prefix_len: 5,
            enqueue_step: 0,
            no_disk_cache: false,
        });
        queue.push(QueuedRequest {
            request_id: 2,
            priority: RequestPriority::Normal,
            cache_salt: "t1".to_owned(),
            model_id: "m1".to_owned(),
            prompt_tokens: vec![1, 2, 9],
            matched_prefix_len: 2,
            enqueue_step: 1,
            no_disk_cache: false,
        });
        queue.push(QueuedRequest {
            request_id: 3,
            priority: RequestPriority::Normal,
            cache_salt: "t1".to_owned(),
            model_id: "m1".to_owned(),
            prompt_tokens: vec![1, 2, 3, 4],
            matched_prefix_len: 4,
            enqueue_step: 2,
            no_disk_cache: false,
        });
        queue.push(QueuedRequest {
            request_id: 4,
            priority: RequestPriority::High,
            cache_salt: "t1".to_owned(),
            model_id: "m1".to_owned(),
            prompt_tokens: vec![7, 8],
            matched_prefix_len: 0,
            enqueue_step: 3,
            no_disk_cache: false,
        });

        // At step 3: High (id=4) pops first, then Normal with LPM=4 (id=3) before Normal LPM=2 (id=2).
        assert_eq!(queue.pop_next(3).map(|r| r.request_id), Some(4));
        assert_eq!(queue.pop_next(3).map(|r| r.request_id), Some(3));

        // Enqueue a fresh Normal request at step 4; Low request (enqueue_step=0) aged 4 steps -> Normal!
        // Between Normal(id=1, LPM=5, enqueue=0) and Normal(id=2, LPM=2, enqueue=1), id=1 wins.
        assert_eq!(queue.pop_next(4).map(|r| r.request_id), Some(1));
        assert_eq!(queue.pop_next(4).map(|r| r.request_id), Some(2));
        assert!(queue.is_empty());
    }

    #[test]
    fn chunked_prefill_solo_and_piggyback_64_aligned_budgets() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut ctrl = ChunkedPrefillController::new(ChunkedPrefillConfig::new(
            2048, // max_prefill_chunk
            10.0, // initial_tpot_ms => 10 * 1.5 = 15.0 ms (lower clamp)
            0.05, // prefill_ms_per_tok => 15.0 / 0.05 = 300 => floor_64 = 256
        ))?;

        // Solo mode uses hardware max_prefill_chunk (2048)
        let solo = ctrl.plan_chunk(0, 4096);
        assert_eq!(solo.mode, PrefillMode::Solo);
        assert_eq!(solo.chunk_tokens, 2048);

        // Piggyback mode at 10ms TPOT => clamped 15ms / 0.05 = 300 => 256 aligned, minus decode slots
        assert_eq!(ctrl.piggyback_chunk_size(), 256);
        let piggy = ctrl.plan_chunk(4, 1000);
        assert_eq!(piggy.mode, PrefillMode::Piggyback);
        assert_eq!(piggy.chunk_tokens, 192); // (256 - 4) aligned down to 64 = 192

        // EMA upward to 50ms => 50 * 1.5 = 75ms clamped to 60ms => 60 / 0.05 = 1200 => 1152
        for _ in 0..32 {
            ctrl.observe_decode_latency_ms(50.0);
        }
        assert!((ctrl.piggyback_budget_ms() - 60.0).abs() < 1e-3);
        assert_eq!(ctrl.piggyback_chunk_size(), 1152);

        // Small remaining budget < 64 triggers starvation guard every 4th step
        let mut tight = ChunkedPrefillController::new(ChunkedPrefillConfig::new(128, 8.0, 0.2))?;
        assert_eq!(tight.piggyback_chunk_size(), 64); // 15ms / 0.2 = 75 => 64
        for step in 1..=3 {
            let d = tight.plan_chunk(8, 256);
            assert_eq!(d.chunk_tokens, 0, "step {step} should defer");
            assert!(!d.starved_override);
        }
        let d4 = tight.plan_chunk(8, 256);
        assert_eq!(d4.chunk_tokens, 64);
        assert!(d4.starved_override);
        Ok(())
    }

    #[test]
    fn preemption_policy_protects_high_priority_and_uses_lifo_with_budget_action() {
        let mut policy = PreemptionPolicy::default(); // swap_min_remaining_tokens = 32
        let active = vec![
            ActiveSequenceInfo {
                request_id: 10,
                priority: RequestPriority::High,
                admitted_seq: 1,
                allocated_blocks: 40,
                remaining_decode_tokens: 128,
                no_disk_cache: false,
            },
            ActiveSequenceInfo {
                request_id: 20,
                priority: RequestPriority::Low,
                admitted_seq: 2,
                allocated_blocks: 10,
                remaining_decode_tokens: 128,
                no_disk_cache: true,
            },
            ActiveSequenceInfo {
                request_id: 30,
                priority: RequestPriority::Low,
                admitted_seq: 5, // younger Low request => LIFO victim #1
                allocated_blocks: 10,
                remaining_decode_tokens: 12, // <= 32 => Recompute
                no_disk_cache: true,
            },
            ActiveSequenceInfo {
                request_id: 40,
                priority: RequestPriority::Normal,
                admitted_seq: 6,
                allocated_blocks: 12,
                remaining_decode_tokens: 64,
                no_disk_cache: false,
            },
        ];

        // total_blocks = 1000, active = 4 => trigger_free = max(8, 20) = 20, resume_free = 20 + 50 = 70
        let plan = policy.evaluate(5, 1000, 32, &active);
        assert!(plan.admission_paused);
        assert_eq!(plan.watermarks.trigger_free_blocks, 20);
        assert_eq!(plan.watermarks.resume_free_blocks, 70);
        assert_eq!(plan.victims.len(), 2);

        // Victim 1: youngest Low (id=30), small remaining budget => Recompute
        assert_eq!(plan.victims[0].request_id, 30);
        assert_eq!(plan.victims[0].action, PreemptionAction::Recompute);
        assert!(plan.victims[0].requires_volatile_zero);

        // Victim 2: older Low (id=20), large remaining budget => SwapToPinnedRam
        assert_eq!(plan.victims[1].request_id, 20);
        assert_eq!(plan.victims[1].action, PreemptionAction::SwapToPinnedRam);
        assert!(plan.victims[1].requires_volatile_zero);

        // Hysteresis keeps admission paused at free=30 (< resume_free=70), resumes at free=70
        let mid = policy.evaluate(30, 1000, 32, &active);
        assert!(mid.admission_paused);
        assert!(mid.victims.is_empty());
        let resumed = policy.evaluate(70, 1000, 32, &active);
        assert!(!resumed.admission_paused);
    }

    #[test]
    fn prompt_lookup_speculator_drafts_and_verifies_ngrams() -> Result<(), Box<dyn std::error::Error>>
    {
        let spec = PromptLookupSpeculator::new(2, 4)?;
        assert!(PromptLookupSpeculator::should_enable(2, 16));
        assert!(!PromptLookupSpeculator::should_enable(8, 16));

        let context = vec![10, 20, 30, 40, 50, 60, 20, 30, 40];
        let draft = spec.propose_draft(&context, 4);
        assert_eq!(draft, vec![50, 60, 20, 30]);

        let ver = spec.verify_draft(&draft, &[50, 60, 99, 100]);
        assert_eq!(ver.accepted_count, 2);
        assert_eq!(ver.committed_tokens, vec![50, 60, 99]);

        let all_ok = spec.verify_draft(&draft, &[50, 60, 20, 30, 77]);
        assert_eq!(all_ok.accepted_count, 4);
        assert_eq!(all_ok.committed_tokens, vec![50, 60, 20, 30, 77]);

        // SuffixDecoding frequency-ranking + 2-branch tree drafting
        let freq_ctx = vec![
            1, 2, 10, 20, 30,
            1, 2, 10, 20, 30,
            1, 2, 10, 40, 50,
            1, 2, 10, 40, 50,
            1, 2, 99, 88, 77,
            1, 2,
        ];
        let ranked = spec.propose_suffix_draft(&freq_ctx, 3);
        assert_eq!(ranked, vec![10, 40, 50]);
        let tree = spec.propose_suffix_tree(&freq_ctx, 6);
        assert!(tree.is_multi_branch());
        assert!(tree.len() <= 8);
        assert_eq!(tree.parent_indices[0], -1);
        assert_eq!(tree.tokens[0], 10);
        Ok(())
    }

    #[test]
    fn swa_ring_kv_and_gdn_sparse_anchor_checkpoint_with_volatile_zero()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

        // SWA ring mode: window=4 => 1 physical block of 16, retains last 4 tokens
        let mut swa = LayerKvCache::try_new_sliding_window(64, 2, 4)?;
        assert_eq!(swa.block_size(), KV_BLOCK_SIZE);
        assert_eq!(swa.allocated_blocks(), 1);
        for step in 0..6u32 {
            let v = step as f32 + 1.0;
            swa.append(&[v, v * 10.0], &[v * 100.0, v * 1000.0])?;
        }
        assert_eq!(swa.seq_len, 6);
        assert_eq!(swa.retained_tokens(), 4);
        assert_eq!(swa.window_start(), 2);
        assert!(swa.try_key_at(0).is_none());
        assert!(swa.try_key_at(1).is_none());
        assert_eq!(swa.try_key_at(2), Some([3.0, 30.0].as_slice()));
        assert_eq!(swa.try_key_at(5), Some([6.0, 60.0].as_slice()));

        // GDN RecurrentStateSlot + Sparse Anchor Checkpointing + volatile zero on release
        let gdn_spec = GdnLayerSpec {
            conv_dim: 4,
            conv_kernel: 3,
            num_v_heads: 2,
            k_head_dim: 2,
            v_head_dim: 2,
        };
        let mut pool = RecurrentStatePool::new(2, 1, gdn_spec);
        let slot = pool
            .acquire(true)
            .ok_or_else(|| std::io::Error::other("missing GDN slot"))?;
        assert!(slot.should_capture_anchor(16, None).is_none());
        assert_eq!(
            slot.should_capture_anchor(16, Some(GdnAnchorBoundary::SystemPromptEnd)),
            Some(GdnAnchorBoundary::SystemPromptEnd)
        );
        assert_eq!(
            slot.should_capture_anchor(2048, None),
            Some(GdnAnchorBoundary::IntervalStep)
        );

        slot.layers[0].conv_state.fill(3.5);
        slot.layers[0].ssm_state.fill(7.25);
        let anchor = slot.capture_anchor(16, GdnAnchorBoundary::SystemPromptEnd);

        let mut store = GdnAnchorStore::new(2);
        let prefix_tokens: Vec<u32> = (1..=16).collect();
        store.insert_anchor("org:1:rank:20", "qwen3.5", prefix_tokens, anchor, &dev);

        let mut slot2 = RecurrentStateSlot::new(1, 1, gdn_spec, true);
        let full_prompt: Vec<u32> = (1..=20).collect();
        let hit = store
            .find_nearest_ancestor("org:1:rank:20", "qwen3.5", &full_prompt)
            .ok_or_else(|| std::io::Error::other("expected GDN anchor hit"))?;
        let restored_pos = slot2.restore_anchor(hit)?;
        assert_eq!(restored_pos, 16);
        assert!(slot2.layers[0].conv_state.iter().all(|&x| x == 3.5));
        assert!(slot2.layers[0].ssm_state.iter().all(|&x| x == 7.25));

        let gdn_layer = GdnLayerState::new(4, 3, 2, 2, 2);
        assert_eq!(gdn_layer.conv_state.len(), 12);
        assert_eq!(gdn_layer.ssm_state.len(), 8);

        slot2.release(&dev);
        assert!(slot2.layers[0].conv_state.iter().all(|&x| x == 0.0));
        assert!(slot2.layers[0].ssm_state.iter().all(|&x| x == 0.0));
        pool.release(0, &dev);
        assert_eq!(pool.free_slots(), 2);
        store.purge_salt("org:1:rank:20", &dev);
        assert!(store.is_empty());
        Ok(())
    }

    #[test]
    fn mix_media_frame_salt_isolates_multimodal_radix_prefixes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cache = RadixPrefixCache::new(dev, 16, None);
        let base_salt = "org:1:ws:2:rank:10";

        // Empty media slice leaves salt unchanged
        assert_eq!(mix_media_frame_salt(base_salt, &[]), base_salt);

        let img_a = [0x11_u8; 32];
        let img_b = [0x22_u8; 32];
        let salt_a = mix_media_frame_salt(base_salt, &[img_a]);
        let salt_b = mix_media_frame_salt(base_salt, &[img_b]);
        let salt_ab = mix_media_frame_salt(base_salt, &[img_a, img_b]);
        let salt_ba = mix_media_frame_salt(base_salt, &[img_b, img_a]);

        assert_ne!(salt_a, base_salt);
        assert_ne!(salt_a, salt_b);
        assert_ne!(salt_ab, salt_ba);

        let tokens = vec![10, 20, 30, 40];
        let snap = vec![1.0_f32; 8];
        cache.insert_prefix(&salt_a, "qwen3-vl", tokens.clone(), snap, false);

        assert_eq!(
            cache.match_prefix(&salt_a, "qwen3-vl", &[10, 20, 30, 40, 50], false).map(|(n, _)| n),
            Some(4)
        );
        assert!(cache.match_prefix(&salt_b, "qwen3-vl", &tokens, false).is_none());
        assert!(cache.match_prefix(base_salt, "qwen3-vl", &tokens, false).is_none());
        Ok(())
    }

    #[test]
    fn telemetry_collector_and_expert_cache_pool_track_hits_and_lru_eviction() {
        use super::expert_cache::{ExpertCachePool, ExpertKey, ExpertResidency};
        use super::telemetry::TelemetryCollector;

        let tc = TelemetryCollector::new();
        tc.record_prefill_tokens(1024);
        tc.record_decode_tokens(64);
        tc.record_mtp_step(4, 3);
        tc.record_gemm_dispatch(true);
        tc.record_ttft_ms(42);
        tc.record_tpot_us(12_500);
        let snap = tc.snapshot();
        assert_eq!(snap.prefill_tokens_total, 1024);
        assert!((snap.mtp_accept_rate() - 0.75).abs() < 1e-6);
        assert!((snap.avg_tpot_ms() - 12.5).abs() < 1e-6);
        let prom = tc.render_prometheus();
        assert!(prom.contains("prism_infer_mtp_accept_rate 0.7500"));
        assert!(prom.contains("prism_infer_gemm_dispatches_total{path=\"vendor\"} 1"));

        let mut pool = ExpertCachePool::new(3);
        let r1 = pool.resolve_topk(0, &[1, 2]);
        assert_eq!(r1, vec![
            ExpertResidency::Promoted { slot_idx: 0, evicted: None },
            ExpertResidency::Promoted { slot_idx: 1, evicted: None },
        ]);
        let r2 = pool.resolve_topk(0, &[2, 3]);
        assert_eq!(r2, vec![
            ExpertResidency::VramHit { slot_idx: 1 },
            ExpertResidency::Promoted { slot_idx: 2, evicted: None },
        ]);
        // Expert 1 is oldest LRU (tick 1), so promoting expert 4 evicts (0, 1)
        let r3 = pool.resolve_topk(0, &[2, 4]);
        assert_eq!(r3, vec![
            ExpertResidency::VramHit { slot_idx: 1 },
            ExpertResidency::Promoted {
                slot_idx: 0,
                evicted: Some(ExpertKey { layer_idx: 0, expert_id: 1 }),
            },
        ]);
        assert_eq!(pool.resident_count(), 3);
    }

    #[test]
    fn gdn_shadow_checkpoint_atomically_rolls_back_rejected_mtp_draft()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let gdn_spec = GdnLayerSpec {
            conv_dim: 4,
            conv_kernel: 3,
            num_v_heads: 2,
            k_head_dim: 2,
            v_head_dim: 2,
        };
        let mut slot = RecurrentStateSlot::new(0, 2, gdn_spec, true);
        slot.token_pos = 128;
        slot.layers[0].conv_state.fill(1.25);
        slot.layers[1].ssm_state.fill(2.5);

        let mut shadow = slot.capture_shadow();
        // Simulate speculative draft mutating recurrent state
        slot.token_pos = 131;
        slot.layers[0].conv_state.fill(99.0);
        slot.layers[1].ssm_state.fill(-42.0);

        // Draft rejected -> atomic rollback restores exact pre-speculation state
        slot.rollback_shadow(&shadow)?;
        assert_eq!(slot.token_pos, 128);
        assert!(slot.layers[0].conv_state.iter().all(|&v| (v - 1.25).abs() < 1e-6));
        assert!(slot.layers[1].ssm_state.iter().all(|&v| (v - 2.5).abs() < 1e-6));

        shadow.secure_zero(&dev);
        assert!(shadow.layers[0].conv_state.iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[test]
    fn hybrid_swa_global_snapshot_restore_l3_nvme_prefix_and_high_livelock_breaker()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

        // 1. Hybrid SWA (window=3) + Global KV snapshot & restore when tokens (5) > window (3)
        let mut kv = SequenceKvState::allocate_hybrid(16, 2, &[Some(3), None], false);
        for step in 0..5usize {
            let f = (step + 1) as f32;
            kv.layers[0].append(&[f, f * 2.0], &[f * 3.0, f * 4.0])?;
            kv.layers[1].append(&[f * 10.0, f * 20.0], &[f * 30.0, f * 40.0])?;
        }
        let snap = kv.snapshot_prefix(5);
        let mut restored = SequenceKvState::allocate_hybrid(16, 2, &[Some(3), None], false);
        restored.restore_prefix(5, &snap)?;
        assert_eq!(restored.seq_len(), 5);
        assert_eq!(restored.layers[0].window_start(), 2);
        for pos in 2..5 {
            assert_eq!(restored.layers[0].key_at(pos), kv.layers[0].key_at(pos));
            assert_eq!(restored.layers[0].val_at(pos), kv.layers[0].val_at(pos));
        }
        for pos in 0..5 {
            assert_eq!(restored.layers[1].key_at(pos), kv.layers[1].key_at(pos));
        }

        // 2. Radix L3 NVMe spill hits on longer prompt prefix AND purge_salt deletes disk files
        let tmp = tempfile::tempdir()?;
        let nvme_dir = tmp.path().join("nvme-tier");
        // 1 MB RAM cap -> 262,144 floats; insert 200,000 + 200,000 floats to force first prefix onto L3 disk
        let radix = RadixPrefixCache::with_nvme_limit(
            dev,
            1,
            Some(nvme_dir.clone()),
            16 * 1024 * 1024,
        );
        radix.insert_prefix("tenant:nvme", "m1", vec![1, 2, 3, 4], vec![7.0f32; 200_000], false);
        radix.insert_prefix("tenant:other", "m1", vec![9, 9, 9], vec![3.0f32; 200_000], false);
        assert!(radix.l3_disk_used_bytes() > 0);

        // Querying a LONGER prompt `[1, 2, 3, 4, 5, 6]` must hit the L3 NVMe prefix `[1, 2, 3, 4]`!
        let l3_hit = radix.match_prefix("tenant:nvme", "m1", &[1, 2, 3, 4, 5, 6], false);
        assert_eq!(l3_hit.as_ref().map(|(len, _)| *len), Some(4));
        assert_eq!(l3_hit.map(|(_, v)| v.len()), Some(200_000));

        // Purging `tenant:nvme` must delete its backing L3 NVMe `.nvkv` file!
        radix.purge_salt("tenant:nvme");
        assert_eq!(radix.l3_disk_used_bytes(), 0);
        assert!(radix.match_prefix("tenant:nvme", "m1", &[1, 2, 3, 4, 5], false).is_none());

        // 3. All-High priority flood under memory pressure preempts younger High to break livelock
        let mut policy = PreemptionPolicy::default();
        let all_high = vec![
            ActiveSequenceInfo {
                request_id: 1,
                priority: RequestPriority::High,
                admitted_seq: 1,
                allocated_blocks: 20,
                remaining_decode_tokens: 64,
                no_disk_cache: false,
            },
            ActiveSequenceInfo {
                request_id: 2,
                priority: RequestPriority::High,
                admitted_seq: 2,
                allocated_blocks: 20,
                remaining_decode_tokens: 64,
                no_disk_cache: false,
            },
        ];
        let plan = policy.evaluate(0, 100, 32, &all_high);
        assert_eq!(plan.victims.len(), 1);
        assert_eq!(plan.victims[0].request_id, 2, "younger High sequence must yield to leader #1");
        Ok(())
    }
}
