use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use prism_hal::{AlignedIoBuffer, AsyncStorageEngine, GgmlQuantKind, PRISM_STORAGE_ALIGN_BYTES};

use super::{
    AsyncGgufPrefetcher, ExpertKey, GgufExpertDiskEntry, GgufTensorDiskSpan, NvmeExpertBacking,
    PREFETCH_COMPLETED_CAPACITY, TieredExpertPool,
};

#[test]
fn pause_and_cancel_read_ahead_purges_buffers_and_drop_exits_fast()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let shard = tmp.path().join("prefetch_yield_cancel.gguf");
    let each_bytes = 64 * 1024usize;
    let mut blob = Vec::new();
    let mut entries = HashMap::new();
    for layer_idx in 0..2u16 {
        for eid in 0..3u16 {
            let mut mk = |fill: u8| -> GgufTensorDiskSpan {
                let off = blob.len() as u64;
                blob.extend(std::iter::repeat_n(fill, each_bytes));
                GgufTensorDiskSpan {
                    shard_path: shard.clone(),
                    file_offset: off,
                    byte_len: each_bytes,
                    quant_kind: GgmlQuantKind::Q4K,
                    out_dim: 64,
                    in_dim: 64,
                }
            };
            let fill = ((layer_idx as u8) << 4) | (eid as u8 + 1);
            entries.insert(
                ExpertKey {
                    layer_idx,
                    expert_id: eid,
                },
                GgufExpertDiskEntry {
                    gate: mk(fill),
                    up: Some(mk(fill.wrapping_add(1))),
                    down: mk(fill.wrapping_add(2)),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            );
        }
    }
    std::fs::write(&shard, &blob)?;

    let engine = Arc::new(AsyncStorageEngine::new()?);
    let backing = NvmeExpertBacking::open_gguf_shards(entries, Arc::clone(&engine))?;
    // 64 MiB max budget simulating real desktop GGUF NvmeExpertPager config (`vram_slots = 0`).
    let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 64 * 1024 * 1024, 0, backing);

    // Record layer-1 hot experts (0, 1) so lookahead prefetch targets layer 1, then demand-read layer 0.
    let _ = pool.resolve_gguf_experts_step(1, &[0, 1])?;
    pool.shrink_to_budget_bytes(0);
    let _ = pool.restore_budget_bytes(64 * 1024 * 1024);
    let _ = pool.resolve_gguf_experts_step(0, &[0])?;

    let submitted = pool.prefetch_gguf_layer_hot_experts(1);
    assert!(submitted >= 1);

    // Wait briefly until prefetcher completes into its completed buffer queue.
    let deadline = Instant::now() + Duration::from_secs(3);
    while pool.prefetch_completed_bytes() == 0 && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(
        pool.prefetch_completed_bytes() > 0,
        "expected completed prefetch bytes before pause"
    );

    // Tier-1 memory pressure pause & cancel must drop unconsumed buffers and pause ReadAhead.
    let dropped_bytes = pool.pause_and_cancel_read_ahead();
    assert!(pool.is_read_ahead_paused());
    assert!(dropped_bytes > 0);
    assert_eq!(pool.prefetch_completed_bytes(), 0);
    assert_eq!(pool.in_flight_gguf_prefetch_count(), 0);
    assert!(engine.scheduler().is_read_ahead_paused());

    // While paused, prefetch submissions and lookahead calls are strictly skipped.
    assert_eq!(pool.prefetch_gguf_layer_hot_experts(1), 0);
    assert_eq!(pool.prefetch_layer_lookahead(1, &[2])?, 0);
    assert_eq!(pool.prefetch_io_errors(), 0);
    assert!(!pool.is_lookahead_degraded());

    // Resume unblocks ReadAhead on both pool and AsyncStorageEngine scheduler.
    pool.resume_read_ahead();
    assert!(!pool.is_read_ahead_paused());
    assert!(!engine.scheduler().is_read_ahead_paused());
    assert!(pool.prefetch_gguf_layer_hot_experts(1) >= 1);

    // Verify AsyncGgufPrefetcher::drop() cancels/purges without blocking when full.
    let shard_entries = HashMap::from([(
        ExpertKey {
            layer_idx: 0,
            expert_id: 0,
        },
        GgufExpertDiskEntry {
            gate: GgufTensorDiskSpan {
                shard_path: shard.clone(),
                file_offset: 0,
                byte_len: each_bytes,
                quant_kind: GgmlQuantKind::Q4K,
                out_dim: 64,
                in_dim: 64,
            },
            up: None,
            down: GgufTensorDiskSpan {
                shard_path: shard,
                file_offset: each_bytes as u64,
                byte_len: each_bytes,
                quant_kind: GgmlQuantKind::Q4K,
                out_dim: 64,
                in_dim: 64,
            },
            gate_bias: None,
            up_bias: None,
            down_bias: None,
        },
    )]);
    let drop_backing = Arc::new(NvmeExpertBacking::open_gguf_shards(shard_entries, engine)?);
    let prefetcher = AsyncGgufPrefetcher::spawn().ok_or("spawn prefetcher")?;
    let keys = vec![ExpertKey {
        layer_idx: 0,
        expert_id: 0,
    }];
    for _ in 0..PREFETCH_COMPLETED_CAPACITY {
        let _ = prefetcher.try_submit(Arc::clone(&drop_backing), keys.clone(), each_bytes * 2);
    }
    let t_drop = Instant::now();
    drop(prefetcher);
    assert!(
        t_drop.elapsed() < Duration::from_secs(1),
        "AsyncGgufPrefetcher::drop blocked too long: {:?}",
        t_drop.elapsed()
    );
    Ok(())
}

#[test]
fn tiered_pool_partial_ram_budget_reclaims_physical_bytes_and_separates_logical_vram()
-> Result<(), Box<dyn std::error::Error>> {
    // Part A: Pure Tier-2 RAM byte budget (vram_slots=0, bytes_per_expert=0) with 64 MiB ceiling
    // and 4 MiB populated RAM buffers: Warning (0.50) must physically drop >= 2 MiB instead of 0!
    let mut ram_only = TieredExpertPool::new_with_ram_byte_budget(0, 64 * 1024 * 1024, 0);
    let chunk = vec![0xA5_u8; 80 * 1024];
    // Each insert allocates PRISM_STORAGE_ALIGN_BYTES-aligned slice covering 240 KiB -> ~256 KiB.
    for eid in 0..16u16 {
        ram_only.insert_ram_expert(
            ExpertKey {
                layer_idx: 0,
                expert_id: eid,
            },
            12,
            &chunk,
            &chunk,
            &chunk,
        )?;
    }
    let initial_resident = ram_only.ram_resident_bytes();
    assert!(initial_resident >= 3 * 1024 * 1024);

    let out1 = ram_only.apply_memory_pressure_ratio_detailed(0.50);
    let after_50 = ram_only.ram_resident_bytes();
    assert!(out1.physical_ram_freed_bytes > 0);
    assert_eq!(out1.logical_vram_evicted_bytes, 0);
    assert_eq!(initial_resident.saturating_sub(after_50), out1.physical_ram_freed_bytes);
    assert!(after_50 <= initial_resident / 2);
    assert!(ram_only.is_read_ahead_paused());

    // Calling the exact same ratio again must stay idempotent rather than compounding shrink.
    let out_repeat = ram_only.apply_memory_pressure_ratio_detailed(0.50);
    assert_eq!(out_repeat.physical_ram_freed_bytes, 0);
    assert_eq!(ram_only.ram_resident_bytes(), after_50);

    // Escalating to 0.25 drops down from baseline proportionally without holding shared handles.
    let out2 = ram_only.apply_memory_pressure_ratio_detailed(0.25);
    assert!(out2.physical_ram_freed_bytes > 0);
    assert!(ram_only.ram_resident_bytes() <= initial_resident / 4);

    // Recovery back to 1.0 clears pause & baseline and restores 64 MiB budget.
    let out_rec = ram_only.apply_memory_pressure_ratio_detailed(1.0);
    assert_eq!(out_rec.physical_ram_freed_bytes, 0);
    assert!(!ram_only.is_read_ahead_paused());
    assert_eq!(ram_only.ram_byte_budget(), Some(64 * 1024 * 1024));

    // Part B: Verify `Arc::try_unwrap` refuses to claim physical_ram_freed_bytes when an external
    // consumer still holds an `Arc<AlignedIoBuffer>` clone, preferring `strong_count == 1` entries first.
    let mut shared_pool = TieredExpertPool::new_with_ram_byte_budget(1, 8 * PRISM_STORAGE_ALIGN_BYTES, PRISM_STORAGE_ALIGN_BYTES as u64);
    let payload = vec![0x33_u8; 256];
    let k_shared = ExpertKey {
        layer_idx: 0,
        expert_id: 0,
    };
    let k_owned = ExpertKey {
        layer_idx: 0,
        expert_id: 1,
    };
    shared_pool.insert_ram_expert(k_shared, 12, &payload, &payload, &payload)?;
    shared_pool.insert_ram_expert(k_owned, 12, &payload, &payload, &payload)?;
    let retained_arc: Option<Arc<AlignedIoBuffer>> =
        shared_pool.ram_slots.get(&k_shared).map(|e| Arc::clone(&e.buffer));
    assert!(retained_arc.is_some());

    // Shrink by 50% (from 2*16KiB -> 1*16KiB): must evict `k_owned` (strong_count==1) first!
    let mixed = shared_pool.apply_memory_pressure_ratio_detailed(0.50);
    assert_eq!(mixed.physical_ram_freed_bytes, PRISM_STORAGE_ALIGN_BYTES);
    assert!(!shared_pool.ram_contains(k_owned));
    assert!(shared_pool.ram_contains(k_shared));

    // Shrink to 0%: `k_shared` slot is removed from pool, but physical_ram_freed_bytes stays 0
    // because `retained_arc` still owns the underlying allocation.
    let pinned_out = shared_pool.apply_memory_pressure_ratio_detailed(0.0);
    assert!(!shared_pool.ram_contains(k_shared));
    assert_eq!(pinned_out.physical_ram_freed_bytes, 0);
    drop(retained_arc);
    Ok(())
}
