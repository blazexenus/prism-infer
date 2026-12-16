use prism_hal::HalDevice;
use prism_protocol::AccelBackend;

use crate::scheduler::kv_pool::{
    GdnAnchorBoundary, GdnAnchorSnapshot, GdnLayerState, SequenceKvState,
};

use super::{RadixPrefixCache, gdn_anchor_physical_bytes};

#[test]
fn block_aligned_common_prefix_split_hits_ram_and_nvme_and_prefers_longer_match()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let tmp = tempfile::tempdir()?;
    let mut kv = SequenceKvState::allocate(2, 64, 4, false);
    for step in 0..40usize {
        for layer in &mut kv.layers {
            layer.append(&[step as f32; 4], &[(step * 2) as f32; 4])?;
        }
    }
    let snap_40 = kv.snapshot_prefix(40);
    let tokens_a: Vec<u32> = (1..=40).collect();
    // Diverge at index 35 -> aligned down to 32 (2 * 16 blocks).
    let mut query_b: Vec<u32> = (1..=35).collect();
    query_b.extend_from_slice(&[901, 902, 903, 904, 905]);

    let cache = RadixPrefixCache::new(dev.clone(), 4, None);
    cache.insert_prefix_versioned("s", "m", "fp", tokens_a, snap_40, false);
    assert_eq!(cache.cached_prefix_len("s", "m", "fp", &query_b, false), 32);

    let (hit_len, hit_snap) = cache
        .match_prefix_versioned("s", "m", "fp", &query_b, false)
        .ok_or("expected 32-token split hit")?;
    assert_eq!(hit_len, 32);
    let mut restored = SequenceKvState::allocate(2, 64, 4, false);
    restored.restore_prefix(hit_len, &hit_snap)?;
    for pos in 0..32 {
        assert_eq!(restored.layers[0].key_at(pos), kv.layers[0].key_at(pos));
        assert_eq!(restored.layers[1].val_at(pos), kv.layers[1].val_at(pos));
    }

    // Shorter full match (20) loses to 32-token split; longer full match (35) beats 32-token split.
    let snap_20 = kv.snapshot_prefix(20);
    cache.insert_prefix_versioned("s", "m", "fp", (1..=20).collect(), snap_20, false);
    assert_eq!(cache.cached_prefix_len("s", "m", "fp", &query_b, false), 32);

    let snap_35 = kv.snapshot_prefix(35);
    cache.insert_prefix_versioned("s", "m", "fp", (1..=35).collect(), snap_35, false);
    assert_eq!(cache.cached_prefix_len("s", "m", "fp", &query_b, false), 35);
    let (full_len, _) = cache
        .match_prefix_versioned("s", "m", "fp", &query_b, false)
        .ok_or("expected 35-token full hit")?;
    assert_eq!(full_len, 35);

    // L3 NVMe disk spill + block-aligned split reload
    let mut big_kv = SequenceKvState::allocate(2, 128, 800, false);
    for step in 0..70usize {
        for layer in &mut big_kv.layers {
            layer.append(&[step as f32; 800], &[(step + 10) as f32; 800])?;
        }
    }
    // 70 * 800 * 2 * 2 = 224,000 floats -> two entries exceed 1 MiB (262,144 floats)
    let nvme_cache = RadixPrefixCache::with_nvme_limit(
        dev,
        1,
        Some(tmp.path().to_path_buf()),
        8 * 1024 * 1024,
    );
    let doc_a: Vec<u32> = (1..=70).collect();
    nvme_cache.insert_prefix("t1", "m", doc_a, big_kv.snapshot_prefix(70), false);
    nvme_cache.insert_prefix("t2", "m", (100..=169).collect(), big_kv.snapshot_prefix(70), false);
    assert!(nvme_cache.l3_disk_used_bytes() > 0);

    let mut doc_b: Vec<u32> = (1..=68).collect();
    doc_b.extend_from_slice(&[999, 998]);
    assert_eq!(nvme_cache.cached_prefix_len("t1", "m", "", &doc_b, false), 64);
    let (disk_hit, disk_snap) = nvme_cache
        .match_prefix("t1", "m", &doc_b, false)
        .ok_or("expected 64-token L3 NVMe split hit")?;
    assert_eq!(disk_hit, 64);
    let mut restored_big = SequenceKvState::allocate(2, 128, 800, false);
    restored_big.restore_prefix(disk_hit, &disk_snap)?;
    assert_eq!(restored_big.layers[0].key_at(63), big_kv.layers[0].key_at(63));
    Ok(())
}

#[test]
fn histate_gdn_anchor_eviction_deprioritizes_superseded_intermediate_anchors()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let make_snap = |val: f32, pos: usize| {
        let mut layer = GdnLayerState::new(16, 4, 4, 8, 8);
        layer.conv_state.fill(val);
        layer.ssm_state.fill(val);
        GdnAnchorSnapshot {
            token_pos: pos,
            boundary: GdnAnchorBoundary::TurnEnd,
            layers: vec![layer],
            no_disk_cache: false,
            last_used_seq: 0,
        }
    };
    let t1 = vec![1, 2, 3, 4];
    let t2 = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let other = vec![10, 20, 30, 40];
    let third = vec![50, 60, 70, 80];
    let per_entry = gdn_anchor_physical_bytes(&t2, &make_snap(1.0, 8));
    let budget = per_entry * 3;
    let cache = RadixPrefixCache::new(dev, 1, None).with_gdn_anchor_budget_bytes(budget);

    cache.insert_gdn_anchor_versioned("s", "qwen3.5", "fp", t1, make_snap(1.0, 4));
    cache.insert_gdn_anchor_versioned("s", "qwen3.5", "fp", other, make_snap(2.0, 4));
    cache.insert_gdn_anchor_versioned("s", "qwen3.5", "fp", t2, make_snap(3.0, 8));
    // Touch `t1` so its `last_used_seq` is newer than `other`, yet `t1` is superseded by `t2`.
    let _ = cache.match_gdn_anchor_versioned("s", "qwen3.5", "fp", &[1, 2, 3, 4, 99]);

    // Inserting `third` forces 1 eviction: `t1` (superseded intermediate) MUST be evicted before `other` (active tip).
    cache.insert_gdn_anchor_versioned("s", "qwen3.5", "fp", third, make_snap(4.0, 4));
    assert_eq!(cache.gdn_anchor_count(), 3);
    assert!(
        cache
            .match_gdn_anchor_versioned("s", "qwen3.5", "fp", &[1, 2, 3, 4, 99])
            .is_none(),
        "superseded intermediate anchor must be evicted first"
    );
    assert!(
        cache
            .match_gdn_anchor_versioned("s", "qwen3.5", "fp", &[10, 20, 30, 40, 50])
            .is_some(),
        "active session tip anchor must survive superseded eviction"
    );
    assert!(
        cache
            .match_gdn_anchor_versioned("s", "qwen3.5", "fp", &[1, 2, 3, 4, 5, 6, 7, 8, 9])
            .is_some(),
        "newest session tip anchor must remain resident"
    );
    Ok(())
}
