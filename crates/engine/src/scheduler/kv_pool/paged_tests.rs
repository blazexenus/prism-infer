use prism_hal::HalDevice;
use prism_protocol::AccelBackend;

use super::{GranulePagedKvAllocator, PagedKvLayout, ZERO_PADDING_BLOCK_ID};
use crate::placement::arbitrator::GranulePool;
use crate::scheduler::kv_pool::KV_BLOCK_SIZE;
use crate::scheduler::nvme_kv::NvmeKvTierPool;

#[test]
fn block_zero_is_permanently_reserved_and_granule_pool_sizes_allocator()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(2, 4, 8);
    let block_bytes = layout.block_bytes()? as u64;
    let pool = GranulePool::with_granule_bytes(6, block_bytes);
    let mut alloc = GranulePagedKvAllocator::from_granule_pool(&pool, layout, dev)?;

    assert_eq!(alloc.total_blocks(), 6);
    assert_eq!(alloc.total_writable_blocks(), 5);
    assert_eq!(alloc.free_block_count(), 5);
    assert!(alloc.zero_padding_block().iter().all(|&v| v == 0.0));
    assert!(alloc.write_block_mut(ZERO_PADDING_BLOCK_ID).is_err());

    let t1 = alloc.allocate_sequence(1, "tenant:a", KV_BLOCK_SIZE + 1, false)?;
    assert_eq!(t1.logical_blocks(), 2);
    assert!(!t1.physical_blocks().contains(&ZERO_PADDING_BLOCK_ID));
    assert_eq!(t1.padded_blocks(4)[2..], [0, 0]);
    assert_eq!(alloc.free_block_count(), 3);

    alloc.write_token_kv(1, 1, KV_BLOCK_SIZE, &[9.0; 4], &[8.0; 4])?;
    let (k, v) = alloc.read_token_kv(1, 1, KV_BLOCK_SIZE)?;
    assert_eq!(k, [9.0; 4]);
    assert_eq!(v, [8.0; 4]);
    assert_eq!(alloc.release_sequence(1), 2);
    assert_eq!(alloc.free_block_count(), 5);
    Ok(())
}

#[test]
fn l2_pinned_ram_swap_and_l3_nvme_spill_roundtrip_and_enforce_no_disk_cache()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(1, 2, 4);
    let mut alloc = GranulePagedKvAllocator::with_total_blocks(5, layout, dev.clone())?;

    alloc.allocate_sequence(10, "t1", 18, false)?;
    alloc.write_token_kv(10, 0, 17, &[3.25, -1.5], &[7.5, 4.0])?;
    assert_eq!(alloc.swap_out_to_pinned_ram(10)?, 2);
    assert_eq!(alloc.free_block_count(), 4);
    assert_eq!(alloc.available_pinned_blocks(), 2);
    assert_eq!(alloc.swap_in_from_pinned_ram(10)?, 2);
    assert_eq!(
        alloc.read_token_kv(10, 0, 17)?,
        ([3.25, -1.5].as_slice(), [7.5, 4.0].as_slice())
    );

    let tmp = tempfile::tempdir()?;
    let nvme_dir = tmp.path().join("paged-nvme");
    let nvme = NvmeKvTierPool::new(nvme_dir.clone(), 64 * 1024, dev)?;
    assert_eq!(alloc.spill_sequence_to_nvme(10, &nvme)?, 2);
    assert!(nvme.bytes_written() > 0);
    assert_eq!(alloc.free_block_count(), 4);
    assert_eq!(alloc.restore_sequence_from_nvme(10, &nvme)?, 2);
    assert_eq!(
        alloc.read_token_kv(10, 0, 17)?,
        ([3.25, -1.5].as_slice(), [7.5, 4.0].as_slice())
    );

    let nvme_before = nvme.bytes_written();
    alloc.allocate_sequence(20, "secret", 4, true)?;
    let phys_id = alloc
        .sequence_block_table(20)
        .and_then(|t| t.physical_block(0))
        .ok_or("missing block")?;
    alloc.write_token_kv(20, 0, 0, &[42.0, 99.0], &[-7.0, 13.0])?;
    assert_eq!(alloc.swap_out_to_pinned_ram(20)?, 1);
    assert!(alloc.read_block(phys_id)?.iter().all(|&v| v == 0.0));
    assert_eq!(alloc.swap_in_from_pinned_ram(20)?, 1);
    let phys_after = alloc
        .sequence_block_table(20)
        .and_then(|t| t.physical_block(0))
        .ok_or("missing block after swap in")?;
    assert!(alloc.spill_sequence_to_nvme(20, &nvme).is_err());
    assert_eq!(nvme.bytes_written(), nvme_before);
    assert_eq!(nvme.rejected_writes(), 1);
    assert!(alloc.read_block(phys_after)?.iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn granule_pool_moe_sharing_and_pinned_drop_zeroing_enforce_ceilings()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::placement::arbitrator::GranuleKind;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layout = PagedKvLayout::new(1, 2, 2);
    let block_bytes = layout.block_bytes()? as u64;
    let mut pool = GranulePool::with_granule_bytes(6, block_bytes);
    let mut alloc = GranulePagedKvAllocator::from_granule_pool(&pool, layout, dev)?;

    pool.acquire_granules(GranuleKind::MoeExpertSlot, 2)?;
    alloc.apply_granule_pool_ceiling(&pool);
    assert_eq!(alloc.effective_writable_blocks(), 3);
    alloc.allocate_sequence(30, "s", 16, true)?;
    alloc.write_token_kv(30, 0, 0, &[5.0, 6.0], &[7.0, 8.0])?;
    assert_eq!(alloc.swap_out_to_pinned_ram(30)?, 1);
    // Dropping allocator with active pinned no_disk_cache sequence must succeed cleanly
    drop(alloc);
    Ok(())
}
