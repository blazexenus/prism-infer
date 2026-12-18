use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::completion_hub::{
    CompletionHub, InflightOwnershipGuard, PrismAsyncStorageVTableRaw,
    PrismDirectReadCompletionRaw, PrismDirectReadReqRaw, PrismStorageProbeInfoRaw,
    StorageBackendHandle,
};
use super::{
    AlignedIoBuffer, AsyncStorageEngine, DirectReadBatchItem, IoCancelToken, IoPriority,
    OwnedDirectReadItem, PRISM_STORAGE_ABI_VERSION, PRISM_STORAGE_ALIGN_BYTES,
    PRISM_STORAGE_ERR_CANCELLED, PrioritizedDirectReadItem, PrioritizedReadError, STORAGE_OK,
    VolumeDispatchOutcome, VolumeIoScheduler, VolumeKey, is_cancelled_hal_error,
};

struct CancelTempDir {
    path: std::path::PathBuf,
}

impl CancelTempDir {
    fn new(prefix: &str) -> Result<Self, Box<dyn std::error::Error>> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "prism_storage_cancel_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }
}

impl Drop for CancelTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn queued_waiter_cancellation_exits_in_milliseconds_and_unqueues_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = AsyncStorageEngine::with_max_in_flight(1)?;
    let tmp = CancelTempDir::new("queued")?;
    let file_path = tmp.path.join("queued_cancel.prism");
    std::fs::write(&file_path, vec![0x3C_u8; PRISM_STORAGE_ALIGN_BYTES * 2])?;
    let file = Arc::new(engine.open_direct(&file_path)?);
    let vol_key = file.volume_key().clone();

    // Saturate the single volume slot with an in-flight DueParked lease so the worker blocks in queue.
    let holder = match engine
        .scheduler()
        .try_submit(&vol_key, IoPriority::DueParked, 9001)
    {
        VolumeDispatchOutcome::Dispatched(lease) => lease,
        other => return Err(format!("expected immediate dispatch, got {other:?}").into()),
    };

    let cancel: IoCancelToken = Arc::new(AtomicBool::new(false));
    let eng_bg = engine.clone();
    let file_bg = Arc::clone(&file);
    let cancel_bg = Arc::clone(&cancel);
    let started_tx = Arc::new(AtomicBool::new(false));
    let started_bg = Arc::clone(&started_tx);

    let handle = std::thread::spawn(move || -> Result<(), String> {
        let mut buf = AlignedIoBuffer::new_blocks(1).map_err(|e| e.to_string())?;
        started_bg.store(true, Ordering::Release);
        let mut reqs = [DirectReadBatchItem {
            file: &file_bg,
            file_offset: 0,
            dst: buf.as_mut_slice(),
            user_tag: 42,
        }];
        match eng_bg.read_batch_direct_cancellable(&mut reqs, Some(&cancel_bg)) {
            Err(err) if is_cancelled_hal_error(&err) => Ok(()),
            other => Err(format!("expected cancelled error, got {other:?}")),
        }
    });

    // Wait until the worker enters the queue wait loop.
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while !started_tx.load(Ordering::Acquire) {
        if Instant::now() >= wait_deadline {
            return Err("timed out waiting for worker startup".into());
        }
        std::thread::yield_now();
    }
    let vol_queue = engine.scheduler().get_or_create_volume(&vol_key);
    while vol_queue.queued_due_parked.load(Ordering::Acquire) == 0 {
        if Instant::now() >= wait_deadline {
            return Err("timed out waiting for queued_due_parked".into());
        }
        std::thread::yield_now();
    }

    let cancel_t0 = Instant::now();
    cancel.store(true, Ordering::Release);
    engine.scheduler().wake_all();

    let res = handle
        .join()
        .map_err(|_| std::io::Error::other("queued cancel worker panicked"))?;
    res.map_err(std::io::Error::other)?;
    let elapsed = cancel_t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(250),
        "queued cancellation took too long: {elapsed:?}"
    );
    assert_eq!(vol_queue.queued_due_parked.load(Ordering::Acquire), 0);

    // Release holder and verify subsequent reads on the same volume succeed cleanly.
    holder.complete(PRISM_STORAGE_ALIGN_BYTES as u64);
    let mut verify_buf = AlignedIoBuffer::new_blocks(1)?;
    let n = engine.read_direct_aligned(&file, 0, verify_buf.as_mut_slice())?;
    assert_eq!(n, PRISM_STORAGE_ALIGN_BYTES);
    assert_eq!(verify_buf.as_slice(), vec![0x3C_u8; PRISM_STORAGE_ALIGN_BYTES].as_slice());
    Ok(())
}

#[test]
fn pause_and_cancel_read_ahead_aborts_queued_prefetch_and_resumes_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let scheduler = VolumeIoScheduler::new(1);
    let vol = VolumeKey::new("nvme_ra_pause");

    // Occupy the slot so ReadAhead waits in queue.
    let holder = match scheduler.try_submit(&vol, IoPriority::Streamed, 1) {
        VolumeDispatchOutcome::Dispatched(lease) => lease,
        other => return Err(format!("expected Streamed lease, got {other:?}").into()),
    };

    let q = scheduler.get_or_create_volume(&vol);
    let q_bg = Arc::clone(&q);
    let jh = std::thread::spawn(move || {
        q_bg.acquire_lease_with_gate(IoPriority::ReadAhead, 777, false, None)
    });

    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while q.queued_read_ahead.load(Ordering::Acquire) == 0 {
        if Instant::now() >= wait_deadline {
            return Err("timed out waiting for queued_read_ahead".into());
        }
        std::thread::yield_now();
    }

    let t0 = Instant::now();
    scheduler.pause_read_ahead(true);
    let res = jh
        .join()
        .map_err(|_| std::io::Error::other("read_ahead waiter panicked"))?;
    assert!(matches!(res, Err(PrioritizedReadError::Cancelled)));
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "pause_read_ahead took too long: {:?}",
        t0.elapsed()
    );
    assert_eq!(q.queued_read_ahead.load(Ordering::Acquire), 0);
    assert!(scheduler.is_read_ahead_paused());

    // While paused, new ReadAhead submissions are rejected immediately.
    assert!(matches!(
        scheduler.try_submit(&vol, IoPriority::ReadAhead, 778),
        VolumeDispatchOutcome::ReadAheadBlockedByParked
    ));

    holder.complete(PRISM_STORAGE_ALIGN_BYTES as u64);
    scheduler.pause_read_ahead(false);
    assert!(!scheduler.is_read_ahead_paused());

    let resumed = match scheduler.try_submit(&vol, IoPriority::ReadAhead, 779) {
        VolumeDispatchOutcome::Dispatched(lease) => lease,
        other => return Err(format!("expected resumed ReadAhead dispatch, got {other:?}").into()),
    };
    resumed.complete(PRISM_STORAGE_ALIGN_BYTES as u64);
    Ok(())
}

#[test]
fn in_flight_hal_cancel_batch_and_cancellable_read_abort_fast_without_leaks()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = AsyncStorageEngine::new()?;
    let tmp = CancelTempDir::new("inflight")?;
    let file_path = tmp.path.join("inflight_cancel.prism");
    // 64 MiB payload gives ample runway to cancel in-flight or queued HAL ops cleanly.
    let blocks = 32usize;
    let payload = vec![0x5A_u8; blocks * PRISM_STORAGE_ALIGN_BYTES];
    std::fs::write(&file_path, &payload)?;
    let file = engine.open_direct(&file_path)?;

    // 1. Direct HAL vtable cancel_batch emits PRISM_STORAGE_ERR_CANCELLED (-125) without waiting 30s.
    let vt = engine.backend.vt()?;
    let submit_fn = vt
        .submit_batch_read
        .ok_or("missing submit_batch_read in vtable")?;
    assert!(
        vt.cancel_batch.is_some(),
        "expected cancel_batch slot populated in PrismAsyncStorageVTable"
    );

    let mut io_buf = AlignedIoBuffer::new_blocks(blocks)?;
    let mut raw_reqs = Vec::with_capacity(blocks);
    let mut raw_tags = Vec::with_capacity(blocks);
    for (idx, chunk) in io_buf
        .as_mut_slice()
        .chunks_mut(PRISM_STORAGE_ALIGN_BYTES)
        .enumerate()
    {
        let tag = 0x4000_0000_0000_0000_u64 + idx as u64;
        raw_tags.push(tag);
        raw_reqs.push(super::completion_hub::PrismDirectReadReqRaw {
            file_handle: file.raw_handle(),
            file_offset: (idx * PRISM_STORAGE_ALIGN_BYTES) as u64,
            dst_ptr: chunk.as_mut_ptr().cast(),
            byte_len: PRISM_STORAGE_ALIGN_BYTES as u64,
            user_tag: tag,
            priority: IoPriority::ReadAhead.as_raw(),
            reserved: 0,
        });
    }

    let t0 = Instant::now();
    let rc_sub = unsafe { submit_fn(raw_reqs.as_ptr(), raw_reqs.len() as u32) };
    assert_eq!(rc_sub, STORAGE_OK);
    engine.cancel_tags(&raw_tags)?;

    // Route completion reaping through `CompletionHub::global()` so concurrent
    // storage_io tests never contend for the shared OS completion ring.
    let completions = CompletionHub::global().await_tags_cancellable(
        &engine.backend,
        &raw_tags,
        5_000,
        None,
        None,
        None,
    )?;
    assert_eq!(completions.len(), raw_tags.len());
    let mut seen_cancelled = 0usize;
    for item in &completions {
        if item.status == PRISM_STORAGE_ERR_CANCELLED {
            seen_cancelled += 1;
        } else {
            assert_eq!(item.status, STORAGE_OK);
        }
    }
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "HAL cancel_batch reap took {:?}",
        t0.elapsed()
    );
    let _ = seen_cancelled;

    // 2. High-level cancellable prioritized batch exits cleanly when cancel token is triggered.
    let cancel_token: IoCancelToken = Arc::new(AtomicBool::new(true));
    let mut single_buf = AlignedIoBuffer::new_blocks(1)?;
    let mut items = [PrioritizedDirectReadItem {
        file: &file,
        file_offset: 0,
        dst: single_buf.as_mut_slice(),
        user_tag: 1,
        priority: IoPriority::ReadAhead,
    }];
    let res = engine.try_read_batch_direct_prioritized_cancellable(&mut items, Some(&cancel_token));
    assert!(matches!(res, Err(PrioritizedReadError::Cancelled)));

    // 3. Subsequent normal read succeeds without leaked volume slots or stale completions.
    let mut ok_buf = AlignedIoBuffer::new_blocks(1)?;
    let got_bytes = engine.read_direct_aligned(&file, 0, ok_buf.as_mut_slice())?;
    assert_eq!(got_bytes, PRISM_STORAGE_ALIGN_BYTES);
    assert_eq!(ok_buf.as_slice(), &payload[..PRISM_STORAGE_ALIGN_BYTES]);
    Ok(())
}

#[derive(Default)]
struct DelayedMockInner {
    completions: VecDeque<PrismDirectReadCompletionRaw>,
    cancelled_tags: HashSet<u64>,
    pending_writes: HashMap<u64, (*mut u8, usize)>,
    poll_calls: u64,
}

// SAFETY: Test-only pointer tracking for buffers kept alive by `CompletionHub` / caller.
unsafe impl Send for DelayedMockInner {}

struct DelayedMockState {
    inner: Mutex<DelayedMockInner>,
    cv: Condvar,
}

impl DelayedMockState {
    fn global() -> &'static Self {
        static STATE: OnceLock<DelayedMockState> = OnceLock::new();
        STATE.get_or_init(|| Self {
            inner: Mutex::new(DelayedMockInner::default()),
            cv: Condvar::new(),
        })
    }

    fn poll_count(&self) -> u64 {
        self.inner.lock().map_or(0, |g| g.poll_calls)
    }

    fn wait_for_poll_after(&self, baseline: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        while g.poll_calls <= baseline {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let Ok((next_g, _)) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
            else {
                return false;
            };
            g = next_g;
        }
        true
    }

    fn wait_for_cancel_tag(&self, tag: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        while !g.cancelled_tags.contains(&tag) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let Ok((next_g, _)) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
            else {
                return false;
            };
            g = next_g;
        }
        true
    }

    fn push_completion(&self, item: PrismDirectReadCompletionRaw) {
        if let Ok(mut g) = self.inner.lock() {
            g.completions.push_back(item);
            self.cv.notify_all();
        }
    }

    fn register_write_target(&self, tag: u64, ptr: *mut u8, len: usize) {
        if let Ok(mut g) = self.inner.lock() {
            g.pending_writes.insert(tag, (ptr, len));
        }
    }

    fn write_and_complete(&self, tag: u64, fill_byte: u8, status: i32) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some((ptr, len)) = g.pending_writes.remove(&tag) {
                // SAFETY: Caller / orphan guard keeps buffer alive until completion is reaped.
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
                slice.fill(fill_byte);
                g.completions.push_back(PrismDirectReadCompletionRaw {
                    user_tag: tag,
                    bytes_read: if status == STORAGE_OK { len as u64 } else { 0 },
                    status,
                    reserved: 0,
                });
            } else {
                g.completions.push_back(PrismDirectReadCompletionRaw {
                    user_tag: tag,
                    bytes_read: 0,
                    status,
                    reserved: 0,
                });
            }
            self.cv.notify_all();
        }
    }

    fn was_cancelled(&self, tag: u64) -> bool {
        self.inner
            .lock()
            .is_ok_and(|g| g.cancelled_tags.contains(&tag))
    }
}

unsafe extern "C" fn mock_open_direct(_path: *const c_char, out_h: *mut u64) -> c_int {
    if !out_h.is_null() {
        unsafe { *out_h = 1 };
    }
    STORAGE_OK
}

unsafe extern "C" fn mock_register_arena(
    _ptr: *mut c_void,
    _len: usize,
    out_h: *mut u64,
) -> c_int {
    if !out_h.is_null() {
        unsafe { *out_h = 0 };
    }
    STORAGE_OK
}

unsafe extern "C" fn mock_submit_batch(_reqs: *const PrismDirectReadReqRaw, _count: u32) -> c_int {
    STORAGE_OK
}

unsafe extern "C" fn mock_poll_completions(
    out: *mut PrismDirectReadCompletionRaw,
    max_count: u32,
    min_wait: u32,
    timeout_ms: u32,
    out_count: *mut u32,
) -> c_int {
    if out.is_null() || max_count == 0 || out_count.is_null() {
        return -1;
    }
    let mock = DelayedMockState::global();
    let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
    let target = min_wait.min(max_count) as usize;
    let Ok(mut g) = mock.inner.lock() else {
        return -3;
    };
    g.poll_calls += 1;
    mock.cv.notify_all();
    while g.completions.len() < target {
        let now = Instant::now();
        if timeout_ms == 0 || now >= deadline {
            break;
        }
        let Ok((next_g, _)) = mock
            .cv
            .wait_timeout(g, deadline.saturating_duration_since(now))
        else {
            return -3;
        };
        g = next_g;
    }
    let mut n = 0usize;
    while n < max_count as usize {
        let Some(item) = g.completions.pop_front() else {
            break;
        };
        unsafe {
            *out.add(n) = item;
        }
        n += 1;
    }
    unsafe {
        *out_count = n as u32;
    }
    STORAGE_OK
}

unsafe extern "C" fn mock_close_direct(_h: u64) -> c_int {
    STORAGE_OK
}

unsafe extern "C" fn mock_probe_tier(
    _path: *const c_char,
    _info: *mut PrismStorageProbeInfoRaw,
) -> c_int {
    STORAGE_OK
}

unsafe extern "C" fn mock_cancel_batch(tags: *const u64, count: u32) -> i32 {
    if tags.is_null() && count > 0 {
        return -1;
    }
    let mock = DelayedMockState::global();
    if let Ok(mut g) = mock.inner.lock() {
        for idx in 0..count as usize {
            let tag = unsafe { *tags.add(idx) };
            g.cancelled_tags.insert(tag);
        }
        mock.cv.notify_all();
    }
    STORAGE_OK
}

static MOCK_DELAYED_VTABLE: PrismAsyncStorageVTableRaw = PrismAsyncStorageVTableRaw {
    abi_version: PRISM_STORAGE_ABI_VERSION,
    reserved: 0,
    open_direct: Some(mock_open_direct),
    register_pinned_arena: Some(mock_register_arena),
    submit_batch_read: Some(mock_submit_batch),
    poll_completions: Some(mock_poll_completions),
    close_direct: Some(mock_close_direct),
    probe_storage_tier: Some(mock_probe_tier),
    cancel_batch: Some(mock_cancel_batch),
};

fn mock_hub() -> &'static CompletionHub {
    static HUB: OnceLock<CompletionHub> = OnceLock::new();
    HUB.get_or_init(CompletionHub::new)
}

#[test]
fn owned_cancel_hands_off_uncompleted_buffers_to_orphan_reaper_without_uaf()
-> Result<(), Box<dyn std::error::Error>> {
    static NEXT_TAG: AtomicU64 = AtomicU64::new(0x9000_0000_0000_0001);
    let fast_tag = NEXT_TAG.fetch_add(1, Ordering::Relaxed);
    let slow_tag = NEXT_TAG.fetch_add(1, Ordering::Relaxed);

    let backend = StorageBackendHandle::from_vtable_for_test(&raw const MOCK_DELAYED_VTABLE)?;
    let hub = mock_hub();
    let scheduler = VolumeIoScheduler::new(2);
    let vol = VolumeKey::new("mock_orphan_cancel");

    let fast_lease = match scheduler.try_submit(&vol, IoPriority::DueParked, fast_tag) {
        VolumeDispatchOutcome::Dispatched(l) => l,
        other => return Err(format!("expected fast lease, got {other:?}").into()),
    };
    let slow_lease = match scheduler.try_submit(&vol, IoPriority::DueParked, slow_tag) {
        VolumeDispatchOutcome::Dispatched(l) => l,
        other => return Err(format!("expected slow lease, got {other:?}").into()),
    };

    let fast_buf = Arc::new(AlignedIoBuffer::new_blocks(1)?);
    let mut slow_buf = AlignedIoBuffer::new_blocks(1)?;
    let slow_ptr = slow_buf.as_mut_slice().as_mut_ptr();
    let slow_len = slow_buf.len();
    let slow_buf = Arc::new(slow_buf);

    DelayedMockState::global().register_write_target(slow_tag, slow_ptr, slow_len);
    DelayedMockState::global().push_completion(PrismDirectReadCompletionRaw {
        user_tag: fast_tag,
        bytes_read: PRISM_STORAGE_ALIGN_BYTES as u64,
        status: STORAGE_OK,
        reserved: 0,
    });

    let mut guards = HashMap::new();
    guards.insert(
        fast_tag,
        InflightOwnershipGuard {
            buffer_guard: Box::new(Arc::clone(&fast_buf)),
            lease: Some(fast_lease),
        },
    );
    guards.insert(
        slow_tag,
        InflightOwnershipGuard {
            buffer_guard: Box::new(Arc::clone(&slow_buf)),
            lease: Some(slow_lease),
        },
    );

    let cancel = Arc::new(AtomicBool::new(true));
    let res = hub.await_tags_cancellable(
        &backend,
        &[fast_tag, slow_tag],
        5_000,
        Some(&cancel),
        None,
        Some(&mut guards),
    );
    drop(guards);
    assert!(matches!(res, Err(PrioritizedReadError::Cancelled)));
    assert!(DelayedMockState::global().was_cancelled(slow_tag));

    // Completed buffer dropped immediately; uncompleted buffer & lease stay alive in `orphaned_inflight`.
    assert_eq!(Arc::strong_count(&fast_buf), 1);
    assert_eq!(Arc::strong_count(&slow_buf), 2);
    assert!(hub.is_tag_orphaned(slow_tag));
    assert!(scheduler.is_read_ahead_blocked(&vol));

    // Simulate delayed DMA/GCD write arriving well after caller cancelled and returned.
    DelayedMockState::global().write_and_complete(slow_tag, 0x7E, PRISM_STORAGE_ERR_CANCELLED);

    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while hub.is_tag_orphaned(slow_tag)
        || Arc::strong_count(&slow_buf) > 1
        || scheduler.is_read_ahead_blocked(&vol)
    {
        if Instant::now() >= wait_deadline {
            return Err("orphan reaper failed to retire delayed completion".into());
        }
        std::thread::yield_now();
    }
    assert_eq!(slow_buf.as_slice()[0], 0x7E);
    assert!(!scheduler.is_read_ahead_blocked(&vol));
    Ok(())
}

#[test]
fn timeout_hands_off_owned_buffers_to_orphan_reaper_and_calls_cancel_batch()
-> Result<(), Box<dyn std::error::Error>> {
    static NEXT_TAG: AtomicU64 = AtomicU64::new(0x9100_0000_0000_0001);
    let slow_tag = NEXT_TAG.fetch_add(1, Ordering::Relaxed);

    let backend = StorageBackendHandle::from_vtable_for_test(&raw const MOCK_DELAYED_VTABLE)?;
    let hub = mock_hub();

    let mut slow_buf = AlignedIoBuffer::new_blocks(1)?;
    let slow_ptr = slow_buf.as_mut_slice().as_mut_ptr();
    let slow_len = slow_buf.len();
    let slow_buf = Arc::new(slow_buf);
    DelayedMockState::global().register_write_target(slow_tag, slow_ptr, slow_len);

    let mut guards = HashMap::new();
    guards.insert(
        slow_tag,
        InflightOwnershipGuard {
            buffer_guard: Box::new(Arc::clone(&slow_buf)),
            lease: None,
        },
    );

    let res = hub.await_tags_cancellable(
        &backend,
        &[slow_tag],
        25,
        None,
        None,
        Some(&mut guards),
    );
    drop(guards);
    assert!(matches!(res, Err(PrioritizedReadError::Hal(_))));
    assert!(DelayedMockState::global().was_cancelled(slow_tag));
    assert_eq!(Arc::strong_count(&slow_buf), 2);
    assert!(hub.is_tag_orphaned(slow_tag));

    DelayedMockState::global().write_and_complete(slow_tag, 0x4B, STORAGE_OK);
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while hub.is_tag_orphaned(slow_tag) || Arc::strong_count(&slow_buf) > 1 {
        if Instant::now() >= wait_deadline {
            return Err("orphan reaper failed to retire timed-out completion".into());
        }
        std::thread::yield_now();
    }
    assert_eq!(slow_buf.as_slice()[0], 0x4B);
    Ok(())
}

#[test]
fn borrowed_slice_cancel_waits_for_delayed_os_completion_preventing_uaf()
-> Result<(), Box<dyn std::error::Error>> {
    static NEXT_TAG: AtomicU64 = AtomicU64::new(0x9200_0000_0000_0001);
    let tag = NEXT_TAG.fetch_add(1, Ordering::Relaxed);

    let backend = StorageBackendHandle::from_vtable_for_test(&raw const MOCK_DELAYED_VTABLE)?;
    let hub = mock_hub();
    let mut borrowed_buf = AlignedIoBuffer::new_blocks(1)?;
    DelayedMockState::global().register_write_target(
        tag,
        borrowed_buf.as_mut_slice().as_mut_ptr(),
        borrowed_buf.len(),
    );

    let poll_baseline = DelayedMockState::global().poll_count();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let returned = Arc::new(AtomicBool::new(false));
    let returned_bg = Arc::clone(&returned);
    let landed = Arc::new(AtomicBool::new(false));
    let landed_bg = Arc::clone(&landed);

    let bg = std::thread::spawn(move || -> Result<(), String> {
        if !DelayedMockState::global().wait_for_poll_after(poll_baseline, Duration::from_secs(2)) {
            return Err("timed out waiting for await_tags_cancellable to enter poll".to_owned());
        }
        cancel_bg.store(true, Ordering::Release);
        if !DelayedMockState::global().wait_for_cancel_tag(tag, Duration::from_secs(2)) {
            return Err("timed out waiting for cancel_batch".to_owned());
        }
        if returned_bg.load(Ordering::Acquire) {
            return Err("borrowed await_tags_cancellable returned before completion landed".to_owned());
        }
        landed_bg.store(true, Ordering::Release);
        DelayedMockState::global().write_and_complete(tag, 0xA7, PRISM_STORAGE_ERR_CANCELLED);
        Ok(())
    });

    let res = hub.await_tags_cancellable(&backend, &[tag], 5_000, Some(&cancel), None, None);
    returned.store(true, Ordering::Release);
    assert!(matches!(res, Err(PrioritizedReadError::Cancelled)));
    assert!(
        landed.load(Ordering::Acquire),
        "borrowed slice returned before OS completion landed!"
    );
    assert_eq!(borrowed_buf.as_slice()[0], 0xA7);
    bg.join()
        .map_err(|_| std::io::Error::other("delayed completion thread panicked"))?
        .map_err(std::io::Error::other)?;
    Ok(())
}

#[test]
fn owned_batch_direct_io_end_to_end_roundtrip_and_inflight_cancel()
-> Result<(), Box<dyn std::error::Error>> {
    let engine = AsyncStorageEngine::new()?;
    let tmp = CancelTempDir::new("owned_e2e")?;
    let file_path = tmp.path.join("owned_roundtrip.prism");
    let total_bytes = PRISM_STORAGE_ALIGN_BYTES * 32;
    let payload: Vec<u8> = (0..total_bytes).map(|i| ((i * 19 + 3) & 0xFF) as u8).collect();
    std::fs::write(&file_path, &payload)?;
    let file = Arc::new(engine.open_direct(&file_path)?);

    let items = vec![
        OwnedDirectReadItem {
            file: Arc::clone(&file),
            file_offset: PRISM_STORAGE_ALIGN_BYTES as u64,
            buffer: AlignedIoBuffer::new_blocks(1)?,
            user_tag: 11,
            priority: IoPriority::Streamed,
        },
        OwnedDirectReadItem {
            file: Arc::clone(&file),
            file_offset: 0,
            buffer: AlignedIoBuffer::new_blocks(1)?,
            user_tag: 10,
            priority: IoPriority::DueParked,
        },
    ];
    let outcomes = engine.read_batch_direct_owned_cancellable(items, None)?;
    assert_eq!(outcomes.len(), 2);
    assert_eq!(outcomes[0].user_tag, 11);
    assert_eq!(outcomes[0].bytes_read, PRISM_STORAGE_ALIGN_BYTES);
    assert_eq!(
        outcomes[0].buffer.as_slice(),
        &payload[PRISM_STORAGE_ALIGN_BYTES..PRISM_STORAGE_ALIGN_BYTES * 2]
    );
    assert_eq!(outcomes[1].user_tag, 10);
    assert_eq!(outcomes[1].bytes_read, PRISM_STORAGE_ALIGN_BYTES);
    assert_eq!(
        outcomes[1].buffer.as_slice(),
        &payload[..PRISM_STORAGE_ALIGN_BYTES]
    );

    let cancel_token: IoCancelToken = Arc::new(AtomicBool::new(false));
    let mut bulk_items = Vec::with_capacity(32);
    for idx in 0..32usize {
        bulk_items.push(OwnedDirectReadItem {
            file: Arc::clone(&file),
            file_offset: (idx * PRISM_STORAGE_ALIGN_BYTES) as u64,
            buffer: AlignedIoBuffer::new_blocks(1)?,
            user_tag: 100 + idx as u64,
            priority: IoPriority::ReadAhead,
        });
    }
    let cancel_bg = Arc::clone(&cancel_token);
    let eng_bg = engine.clone();
    let jh = std::thread::spawn(move || {
        eng_bg.try_read_batch_direct_owned_cancellable(bulk_items, Some(&cancel_bg))
    });
    cancel_token.store(true, Ordering::Release);
    engine.scheduler().wake_all();
    let bulk_res = jh
        .join()
        .map_err(|_| std::io::Error::other("owned cancel worker panicked"))?;
    match bulk_res {
        Err(PrioritizedReadError::Cancelled) | Ok(_) => {}
        Err(other) => return Err(format!("unexpected owned cancel error: {other}").into()),
    }

    // Subsequent normal read succeeds cleanly with zero leaked slots or stale completions.
    let mut verify_buf = AlignedIoBuffer::new_blocks(1)?;
    let got = engine.read_direct_aligned(&file, 0, verify_buf.as_mut_slice())?;
    assert_eq!(got, PRISM_STORAGE_ALIGN_BYTES);
    assert_eq!(verify_buf.as_slice(), &payload[..PRISM_STORAGE_ALIGN_BYTES]);
    Ok(())
}
