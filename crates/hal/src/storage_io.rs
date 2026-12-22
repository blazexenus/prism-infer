//! Safe Rust wrapper for cross-platform Async Direct-IO HAL (`PrismAsyncStorageVTable`, ABI 210).
//!
//! Bypasses OS page caches (`F_NOCACHE` + `MTLIOCommandQueue` on macOS,
//! `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP on Windows, `io_uring` + `O_DIRECT` on Linux),
//! enforces 16 KiB block/pointer/offset alignment (`PRISM_STORAGE_ALIGN_BYTES`), probes physical
//! storage tiers (`NvmeLocal`, `SataSsd`, `HddRotational`, `NetworkShare`), schedules per-volume
//! 3-tier I/O priorities (`DueParked > Streamed > ReadAhead`) with a hard parked gate, accounts
//! lock-free 3-segment latency telemetry via [`StorageIoStats`], and provides a host RAM bandwidth
//! floor micro-probe ([`measure_host_bandwidth_floor_gbps`]).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CString, c_void};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::HalError;
use crate::ffi::decode_c_str;

#[cfg(test)]
mod cancel_tests;
mod completion_hub;

use completion_hub::{
    CompletionHub, InflightOwnershipGuard, PrismDirectReadReqRaw, PrismStorageProbeInfoRaw,
    StorageBackendHandle, SubmitBatchReadFn,
};

/// ABI version shared with `csrc/prism_async_storage.h`.
pub const PRISM_STORAGE_ABI_VERSION: u32 = 210;

/// Required alignment (bytes) for Direct-IO offsets, read lengths, and host buffers (16 KiB).
pub const PRISM_STORAGE_ALIGN_BYTES: usize = 16_384;

/// C-ABI negative status code emitted when an in-flight Direct-IO read is cancelled (`-ECANCELED`).
pub const PRISM_STORAGE_ERR_CANCELLED: i32 = -125;

/// Cooperative atomic cancellation flag passed into cancellable Direct-IO calls.
pub type IoCancelToken = Arc<AtomicBool>;

const STORAGE_OK: i32 = 0;
const STORAGE_ERR_UNALIGNED: i32 = -2;
const STORAGE_ERR_NOT_FOUND: i32 = -6;
const CANCELLED_ERR_MSG: &str = "direct-IO operation cancelled";
const DEFAULT_POLL_TIMEOUT_MS: u32 = 30_000;
const CANCEL_POLL_STEP_MS: u32 = 5;
const CANCEL_REAP_BUDGET_MS: u64 = 50;
const DEFAULT_MAX_IN_FLIGHT_PER_VOLUME: usize = 32;
const MIN_BANDWIDTH_FLOOR_BYTES: usize = 64 * 1024 * 1024;
const BANDWIDTH_PROBE_CHUNKS: usize = 8;
const BANDWIDTH_PROBE_PASSES: usize = 3;

/// 3-tier Direct-IO scheduling priority (`PrismIoPriority`, ABI 200).
///
/// Ordering reflects scheduling urgency: `DueParked > Streamed > ReadAhead`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum IoPriority {
    /// Current-step parked read blocking active decode progress (highest priority).
    #[default]
    DueParked = 0,
    /// Prompt-group conveyor streamed prefill/batch read (medium priority).
    Streamed = 1,
    /// Speculative or predictive read-ahead prefetch (lowest; blocked whenever `DueParked` is active).
    ReadAhead = 2,
}

impl IoPriority {
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::DueParked),
            1 => Some(Self::Streamed),
            2 => Some(Self::ReadAhead),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DueParked => "due_parked",
            Self::Streamed => "streamed",
            Self::ReadAhead => "read_ahead",
        }
    }
}

impl PartialOrd for IoPriority {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IoPriority {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Lower C-ABI numeric discriminant (0 = DueParked) represents strictly higher priority.
        other.as_raw().cmp(&self.as_raw())
    }
}

/// Canonical identifier of a physical storage volume used for per-volume I/O scheduling.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VolumeKey(String);

impl VolumeKey {
    /// Constructs a [`VolumeKey`] from an explicit string identifier.
    #[must_use]
    pub fn new(key: impl Into<String>) -> Self {
        let s = key.into();
        if s.is_empty() {
            Self("default_volume".to_owned())
        } else {
            Self(s)
        }
    }

    /// Derives a deterministic [`VolumeKey`] from a filesystem path or network URI.
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        derive_volume_key(path)
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VolumeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for VolumeKey {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for VolumeKey {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

/// Physical storage tier classification returned by [`AsyncStorageEngine::probe_path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum StorageTierKind {
    NvmeLocal = 0,
    SataSsd = 1,
    HddRotational = 2,
    NetworkShare = 3,
    #[default]
    Unknown = 4,
}

impl StorageTierKind {
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::NvmeLocal,
            1 => Self::SataSsd,
            2 => Self::HddRotational,
            3 => Self::NetworkShare,
            _ => Self::Unknown,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NvmeLocal => "nvme_local",
            Self::SataSsd => "sata_ssd",
            Self::HddRotational => "hdd_rotational",
            Self::NetworkShare => "network_share",
            Self::Unknown => "unknown",
        }
    }

    /// Returns `true` when online random expert paging (`DegradedNvme`) is physically permissible.
    #[must_use]
    pub const fn supports_online_expert_paging(self) -> bool {
        matches!(self, Self::NvmeLocal | Self::SataSsd)
    }

    /// Returns `true` for rotational HDDs or network mounts (`SMB`/`NFS`/`AFP`) where random paging stalls.
    #[must_use]
    pub const fn requires_offline_batch_or_nvme_sync(self) -> bool {
        matches!(self, Self::HddRotational | Self::NetworkShare)
    }
}

/// Hardware storage probe snapshot for a target file or directory path.
#[derive(Debug, Clone, PartialEq)]
pub struct StorageProbeInfo {
    pub tier_kind: StorageTierKind,
    pub sector_size_bytes: u32,
    pub est_seq_read_mbps: f64,
    pub supports_direct_io: bool,
    pub supports_direct_storage: bool,
    pub is_rotational: bool,
    pub is_network_mount: bool,
    pub fs_type: String,
}

/// Real physical Direct-IO and 3-segment latency telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StorageIoStats {
    pub physical_bytes_read: u64,
    pub read_ops: u64,
    pub total_read_ns: u64,
    /// Actual OS / NVMe device execution duration (nanoseconds).
    pub device_time_ns: u64,
    /// Time `DueParked` / `Streamed` requests waited behind in-flight `ReadAhead` I/O (nanoseconds).
    pub behind_read_ahead_ns: u64,
    /// Time requests waited behind active `DueParked` I/O (nanoseconds).
    pub behind_due_ns: u64,
    /// Count of `ReadAhead` dispatches gated by active or queued `DueParked` requests.
    pub read_ahead_blocked_count: u64,
    pub avg_bandwidth_mbps: f64,
}

/// Hardware memory bandwidth floor comparison report for Phase 2B/2D decode ledgers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeFloorReport {
    pub measured_gbps: f64,
    pub hardware_floor_gbps: f64,
    pub efficiency_ratio: f64,
}

impl DecodeFloorReport {
    /// Builds a [`DecodeFloorReport`] from observed decode bandwidth and measured RAM floor.
    #[must_use]
    pub fn new(measured_gbps: f64, hardware_floor_gbps: f64) -> Self {
        let safe_measured = if measured_gbps.is_finite() && measured_gbps >= 0.0 {
            measured_gbps
        } else {
            0.0
        };
        let safe_floor = if hardware_floor_gbps.is_finite() && hardware_floor_gbps > 0.0 {
            hardware_floor_gbps
        } else {
            0.0
        };
        let efficiency_ratio = if safe_floor > 0.0 {
            safe_measured / safe_floor
        } else {
            0.0
        };
        Self {
            measured_gbps: safe_measured,
            hardware_floor_gbps: safe_floor,
            efficiency_ratio,
        }
    }

    /// Probes the host RAM floor using `buffer_bytes` and pairs it with `measured_gbps`.
    #[must_use]
    pub fn probe_with_measured(measured_gbps: f64, buffer_bytes: usize) -> Self {
        let floor = measure_host_bandwidth_floor_gbps(buffer_bytes);
        Self::new(measured_gbps, floor)
    }

    /// Computes a [`DecodeFloorReport`] from active bytes streamed per decoded token and tok/s.
    #[must_use]
    pub fn from_decode_throughput(
        active_bytes_per_token: u64,
        tokens_per_sec: f64,
        hardware_floor_gbps: f64,
    ) -> Self {
        let measured_gbps = if tokens_per_sec.is_finite() && tokens_per_sec > 0.0 {
            ((active_bytes_per_token as f64) * tokens_per_sec) / 1_000_000_000.0
        } else {
            0.0
        };
        Self::new(measured_gbps, hardware_floor_gbps)
    }
}

/// Measures the true host RAM bandwidth floor (GB/s) via a rotating cache-eviction sweep.
///
/// Enforces a minimum `64 MiB` working set (`>= 4x L2` / SLC) with explicit per-page touch
/// initialization so kernel zero-page CoW and CPU caches are bypassed.
#[must_use]
pub fn measure_host_bandwidth_floor_gbps(buffer_bytes: usize) -> f64 {
    let chunk_align = 4096usize.saturating_mul(BANDWIDTH_PROBE_CHUNKS);
    let target_bytes = buffer_bytes.max(MIN_BANDWIDTH_FLOOR_BYTES);
    let total_bytes = target_bytes
        .checked_next_multiple_of(chunk_align)
        .unwrap_or(MIN_BANDWIDTH_FLOOR_BYTES);

    let mut arena = Vec::<u8>::new();
    if arena.try_reserve_exact(total_bytes).is_err() {
        return 0.0;
    }
    arena.resize(total_bytes, 0);

    // Dirty every 4 KiB page with distinct non-zero values to defeat zero-page CoW and compression.
    for (page_idx, page) in arena.chunks_mut(4096).enumerate() {
        page[0] = ((page_idx.wrapping_mul(37) ^ 0x5A) | 1) as u8;
        if page.len() > 2048 {
            page[2048] = ((page_idx.wrapping_mul(17) ^ 0xA5) | 1) as u8;
        }
    }

    let half_bytes = total_bytes / 2;
    let half_chunks = BANDWIDTH_PROBE_CHUNKS / 2;
    let chunk_bytes = half_bytes / half_chunks;
    let (left, right) = arena.split_at_mut(half_bytes);

    // Single warmup sweep to stabilize TLB and allocator pages before measurement.
    right.copy_from_slice(left);
    std::hint::black_box(right[0]);

    let started = Instant::now();
    for pass in 0..BANDWIDTH_PROBE_PASSES {
        for step in 0..half_chunks {
            let src_idx = (step + pass) % half_chunks;
            let dst_idx = (step * 3 + pass) % half_chunks;
            let s_off = src_idx * chunk_bytes;
            let d_off = dst_idx * chunk_bytes;
            if pass % 2 == 0 {
                right[d_off..d_off + chunk_bytes]
                    .copy_from_slice(&left[s_off..s_off + chunk_bytes]);
            } else {
                left[d_off..d_off + chunk_bytes]
                    .copy_from_slice(&right[s_off..s_off + chunk_bytes]);
            }
        }
        std::hint::black_box(left[pass % left.len()]);
        std::hint::black_box(right[(pass * 4096) % right.len()]);
    }
    let elapsed_secs = started.elapsed().as_secs_f64();
    if !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
        return 0.0;
    }

    // Each pass reads `half_bytes` and writes `half_bytes` across DRAM (`2 * half_bytes`).
    let total_transferred_bytes = (BANDWIDTH_PROBE_PASSES as f64) * (half_bytes as f64) * 2.0;
    let gbps = total_transferred_bytes / (elapsed_secs * 1_000_000_000.0);
    if gbps.is_finite() && gbps > 0.0 {
        gbps
    } else {
        0.0
    }
}

/// Completion result for one request in [`AsyncStorageEngine::read_batch_direct`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectReadOutcome {
    pub user_tag: u64,
    pub bytes_read: usize,
}

/// Safe mutable read target passed into [`AsyncStorageEngine::read_batch_direct`].
pub struct DirectReadBatchItem<'a> {
    pub file: &'a DirectIoFile,
    pub file_offset: u64,
    pub dst: &'a mut [u8],
    pub user_tag: u64,
}

impl<'a> DirectReadBatchItem<'a> {
    /// Attaches an explicit [`IoPriority`] for prioritized Direct-IO dispatch.
    #[must_use]
    pub fn with_priority(self, priority: IoPriority) -> PrioritizedDirectReadItem<'a> {
        PrioritizedDirectReadItem {
            file: self.file,
            file_offset: self.file_offset,
            dst: self.dst,
            user_tag: self.user_tag,
            priority,
        }
    }
}

/// Prioritized safe mutable read target passed into [`AsyncStorageEngine::read_batch_direct_prioritized`].
pub struct PrioritizedDirectReadItem<'a> {
    pub file: &'a DirectIoFile,
    pub file_offset: u64,
    pub dst: &'a mut [u8],
    pub user_tag: u64,
    pub priority: IoPriority,
}

/// Owned 16 KiB-aligned target buffer item for cancellable Direct-IO with orphan-safe handoff.
pub struct OwnedDirectReadItem {
    pub file: Arc<DirectIoFile>,
    pub file_offset: u64,
    pub buffer: AlignedIoBuffer,
    pub user_tag: u64,
    pub priority: IoPriority,
}

/// Completion result returning ownership of [`AlignedIoBuffer`] after Direct-IO completes.
#[derive(Debug)]
pub struct OwnedDirectReadOutcome {
    pub user_tag: u64,
    pub bytes_read: usize,
    pub buffer: AlignedIoBuffer,
}

/// Returns `true` when `err` represents a cancelled Direct-IO operation.
#[must_use]
pub fn is_cancelled_hal_error(err: &HalError) -> bool {
    matches!(err, HalError::KernelFailed(msg) if msg.contains(CANCELLED_ERR_MSG))
}

/// Error returned by non-blocking prioritized dispatch when the Hard Parked Gate blocks `ReadAhead`,
/// or when cooperative cancellation aborts a Direct-IO operation.
#[derive(Debug, Error)]
pub enum PrioritizedReadError {
    #[error("read-ahead dispatch blocked on volume because a DueParked request is active or queued")]
    ReadAheadBlockedByParked,
    #[error("direct-IO operation cancelled")]
    Cancelled,
    #[error(transparent)]
    Hal(#[from] HalError),
}

/// Metadata ticket returned when an I/O request is queued inside [`VolumeIoScheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledIoTicket {
    pub ticket_id: u64,
    pub volume_key: VolumeKey,
    pub priority: IoPriority,
    pub user_tag: u64,
}

/// Outcome of submitting a request to [`VolumeIoScheduler`].
#[derive(Debug)]
pub enum VolumeDispatchOutcome {
    /// Request acquired an active concurrency slot immediately and holds an [`IoLease`].
    Dispatched(IoLease),
    /// Request was queued in its tier queue on the target volume.
    Queued(ScheduledIoTicket),
    /// `ReadAhead` dispatch was strictly blocked by an active or queued `DueParked` request.
    ReadAheadBlockedByParked,
}

/// RAII lease representing one in-flight I/O operation on a storage volume.
///
/// Dropping a lease without calling [`IoLease::complete`] releases the volume concurrency slot
/// cleanly without recording completed bytes.
pub struct IoLease {
    ticket_id: u64,
    user_tag: u64,
    priority: IoPriority,
    dispatched_at: Instant,
    queue: Arc<VolumeQueue>,
    finished: bool,
}

impl fmt::Debug for IoLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IoLease")
            .field("ticket_id", &self.ticket_id)
            .field("user_tag", &self.user_tag)
            .field("priority", &self.priority)
            .field("volume_key", &self.queue.volume_key)
            .finish()
    }
}

impl IoLease {
    #[must_use]
    pub const fn ticket_id(&self) -> u64 {
        self.ticket_id
    }

    #[must_use]
    pub const fn user_tag(&self) -> u64 {
        self.user_tag
    }

    #[must_use]
    pub const fn priority(&self) -> IoPriority {
        self.priority
    }

    #[must_use]
    pub fn volume_key(&self) -> &VolumeKey {
        &self.queue.volume_key
    }

    /// Marks the leased device operation complete, recording `device_time_ns`, bytes read, and ops lock-free.
    pub fn complete(mut self, bytes_read: u64) {
        let device_ns = self.dispatched_at.elapsed().as_nanos().max(1) as u64;
        self.queue
            .record_completion_stats(bytes_read, 1, device_ns);
        self.queue.finish_in_flight(self.ticket_id, self.priority);
        self.finished = true;
    }

    /// Marks the leased device operation complete without incrementing `read_ops`/`bytes_read`
    /// (used when batch-level byte stats are updated separately).
    fn finish_with_device_time_only(mut self) {
        let device_ns = self.dispatched_at.elapsed().as_nanos().max(1) as u64;
        self.queue.record_device_time_only(device_ns);
        self.queue.finish_in_flight(self.ticket_id, self.priority);
        self.finished = true;
    }
}

impl Drop for IoLease {
    fn drop(&mut self) {
        if !self.finished {
            self.queue.finish_in_flight(self.ticket_id, self.priority);
            self.finished = true;
        }
    }
}

#[derive(Default)]
struct StorageStatsInner {
    physical_bytes_read: AtomicU64,
    read_ops: AtomicU64,
    total_read_ns: AtomicU64,
    device_time_ns: AtomicU64,
    behind_read_ahead_ns: AtomicU64,
    behind_due_ns: AtomicU64,
    read_ahead_blocked_count: AtomicU64,
}

impl StorageStatsInner {
    fn snapshot(&self) -> StorageIoStats {
        let physical_bytes_read = self.physical_bytes_read.load(Ordering::Relaxed);
        let read_ops = self.read_ops.load(Ordering::Relaxed);
        let total_read_ns = self.total_read_ns.load(Ordering::Relaxed);
        let device_time_ns = self.device_time_ns.load(Ordering::Relaxed);
        let behind_read_ahead_ns = self.behind_read_ahead_ns.load(Ordering::Relaxed);
        let behind_due_ns = self.behind_due_ns.load(Ordering::Relaxed);
        let read_ahead_blocked_count = self.read_ahead_blocked_count.load(Ordering::Relaxed);
        let avg_bandwidth_mbps = if physical_bytes_read > 0 && total_read_ns > 0 {
            let mib = (physical_bytes_read as f64) / (1024.0 * 1024.0);
            let secs = (total_read_ns as f64) / 1_000_000_000.0;
            mib / secs
        } else {
            0.0
        };
        StorageIoStats {
            physical_bytes_read,
            read_ops,
            total_read_ns,
            device_time_ns,
            behind_read_ahead_ns,
            behind_due_ns,
            read_ahead_blocked_count,
            avg_bandwidth_mbps,
        }
    }
}

#[derive(Debug, Clone)]
struct QueuedIoEntry {
    ticket_id: u64,
    priority: IoPriority,
    user_tag: u64,
    enqueued_at: Instant,
    ra_active_at_enq: u64,
    due_active_at_enq: u64,
}

#[derive(Default)]
struct VolumeQueueInner {
    due_parked: VecDeque<QueuedIoEntry>,
    streamed: VecDeque<QueuedIoEntry>,
    read_ahead: VecDeque<QueuedIoEntry>,
    in_flight: HashSet<u64>,
    in_flight_meta: HashMap<u64, (IoPriority, u64)>,
    ra_window_start: Option<Instant>,
    cumulative_ra_active_ns: u64,
    due_window_start: Option<Instant>,
    cumulative_due_active_ns: u64,
}

impl VolumeQueueInner {
    fn current_ra_active_ns(&self, now: Instant) -> u64 {
        let open_ns = self
            .ra_window_start
            .map_or(0, |s| now.saturating_duration_since(s).as_nanos() as u64);
        self.cumulative_ra_active_ns.saturating_add(open_ns)
    }

    fn current_due_active_ns(&self, now: Instant) -> u64 {
        let open_ns = self
            .due_window_start
            .map_or(0, |s| now.saturating_duration_since(s).as_nanos() as u64);
        self.cumulative_due_active_ns.saturating_add(open_ns)
    }

    fn on_enter_in_flight(&mut self, priority: IoPriority, now: Instant) {
        match priority {
            IoPriority::DueParked => {
                if self.due_window_start.is_none() {
                    self.due_window_start = Some(now);
                }
            }
            IoPriority::ReadAhead => {
                if self.ra_window_start.is_none() {
                    self.ra_window_start = Some(now);
                }
            }
            IoPriority::Streamed => {}
        }
    }

    fn on_exit_in_flight(
        &mut self,
        priority: IoPriority,
        remaining_same_priority: u64,
        now: Instant,
    ) {
        if remaining_same_priority > 0 {
            return;
        }
        match priority {
            IoPriority::DueParked => {
                if let Some(start) = self.due_window_start.take() {
                    let delta = now.saturating_duration_since(start).as_nanos() as u64;
                    self.cumulative_due_active_ns =
                        self.cumulative_due_active_ns.saturating_add(delta);
                }
            }
            IoPriority::ReadAhead => {
                if let Some(start) = self.ra_window_start.take() {
                    let delta = now.saturating_duration_since(start).as_nanos() as u64;
                    self.cumulative_ra_active_ns =
                        self.cumulative_ra_active_ns.saturating_add(delta);
                }
            }
            IoPriority::Streamed => {}
        }
    }
}

struct VolumeQueue {
    volume_key: VolumeKey,
    max_in_flight: usize,
    read_ahead_paused: Arc<AtomicBool>,
    read_ahead_cancel_gen: Arc<AtomicU64>,
    in_flight_due_parked: AtomicU64,
    in_flight_streamed: AtomicU64,
    in_flight_read_ahead: AtomicU64,
    queued_due_parked: AtomicU64,
    queued_streamed: AtomicU64,
    queued_read_ahead: AtomicU64,
    stats: Arc<StorageStatsInner>,
    global_stats: Arc<StorageStatsInner>,
    inner: Mutex<VolumeQueueInner>,
    cv: Condvar,
}

impl VolumeQueue {
    fn new(
        volume_key: VolumeKey,
        max_in_flight: usize,
        global_stats: Arc<StorageStatsInner>,
        read_ahead_paused: Arc<AtomicBool>,
        read_ahead_cancel_gen: Arc<AtomicU64>,
    ) -> Self {
        Self {
            volume_key,
            max_in_flight: max_in_flight.max(1),
            read_ahead_paused,
            read_ahead_cancel_gen,
            in_flight_due_parked: AtomicU64::new(0),
            in_flight_streamed: AtomicU64::new(0),
            in_flight_read_ahead: AtomicU64::new(0),
            queued_due_parked: AtomicU64::new(0),
            queued_streamed: AtomicU64::new(0),
            queued_read_ahead: AtomicU64::new(0),
            stats: Arc::new(StorageStatsInner::default()),
            global_stats,
            inner: Mutex::new(VolumeQueueInner::default()),
            cv: Condvar::new(),
        }
    }

    fn is_read_ahead_paused(&self) -> bool {
        self.read_ahead_paused.load(Ordering::Acquire)
    }

    fn current_ra_gen(&self) -> u64 {
        self.read_ahead_cancel_gen.load(Ordering::Acquire)
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, VolumeQueueInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn has_active_or_queued_due_locked(&self, inner: &VolumeQueueInner) -> bool {
        self.in_flight_due_parked.load(Ordering::Relaxed) > 0 || !inner.due_parked.is_empty()
    }

    fn record_read_ahead_blocked(&self) {
        self.stats
            .read_ahead_blocked_count
            .fetch_add(1, Ordering::Relaxed);
        self.global_stats
            .read_ahead_blocked_count
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_wait_segments(&self, behind_ra_ns: u64, behind_due_ns: u64) {
        if behind_ra_ns > 0 {
            self.stats
                .behind_read_ahead_ns
                .fetch_add(behind_ra_ns, Ordering::Relaxed);
            self.global_stats
                .behind_read_ahead_ns
                .fetch_add(behind_ra_ns, Ordering::Relaxed);
        }
        if behind_due_ns > 0 {
            self.stats
                .behind_due_ns
                .fetch_add(behind_due_ns, Ordering::Relaxed);
            self.global_stats
                .behind_due_ns
                .fetch_add(behind_due_ns, Ordering::Relaxed);
        }
    }

    fn record_completion_stats(&self, bytes_read: u64, ops: u64, device_ns: u64) {
        self.stats
            .physical_bytes_read
            .fetch_add(bytes_read, Ordering::Relaxed);
        self.global_stats
            .physical_bytes_read
            .fetch_add(bytes_read, Ordering::Relaxed);
        self.stats.read_ops.fetch_add(ops, Ordering::Relaxed);
        self.global_stats
            .read_ops
            .fetch_add(ops, Ordering::Relaxed);
        self.record_device_time_only(device_ns);
    }

    fn record_device_time_only(&self, device_ns: u64) {
        self.stats
            .device_time_ns
            .fetch_add(device_ns, Ordering::Relaxed);
        self.global_stats
            .device_time_ns
            .fetch_add(device_ns, Ordering::Relaxed);
    }

    fn increment_in_flight(&self, priority: IoPriority) {
        match priority {
            IoPriority::DueParked => {
                self.in_flight_due_parked.fetch_add(1, Ordering::Relaxed);
            }
            IoPriority::Streamed => {
                self.in_flight_streamed.fetch_add(1, Ordering::Relaxed);
            }
            IoPriority::ReadAhead => {
                self.in_flight_read_ahead.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn decrement_in_flight(&self, priority: IoPriority) -> u64 {
        let prev = match priority {
            IoPriority::DueParked => self.in_flight_due_parked.fetch_sub(1, Ordering::Relaxed),
            IoPriority::Streamed => self.in_flight_streamed.fetch_sub(1, Ordering::Relaxed),
            IoPriority::ReadAhead => self.in_flight_read_ahead.fetch_sub(1, Ordering::Relaxed),
        };
        prev.saturating_sub(1)
    }

    fn increment_queued(&self, priority: IoPriority) {
        match priority {
            IoPriority::DueParked => {
                self.queued_due_parked.fetch_add(1, Ordering::Relaxed);
            }
            IoPriority::Streamed => {
                self.queued_streamed.fetch_add(1, Ordering::Relaxed);
            }
            IoPriority::ReadAhead => {
                self.queued_read_ahead.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn decrement_queued(&self, priority: IoPriority) {
        match priority {
            IoPriority::DueParked => {
                self.queued_due_parked.fetch_sub(1, Ordering::Relaxed);
            }
            IoPriority::Streamed => {
                self.queued_streamed.fetch_sub(1, Ordering::Relaxed);
            }
            IoPriority::ReadAhead => {
                self.queued_read_ahead.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    fn promote_entry_locked(
        self: &Arc<Self>,
        inner: &mut VolumeQueueInner,
        entry: QueuedIoEntry,
        now: Instant,
    ) -> IoLease {
        self.decrement_queued(entry.priority);
        let wait_ns = now.saturating_duration_since(entry.enqueued_at).as_nanos() as u64;
        let ra_overlap = inner
            .current_ra_active_ns(now)
            .saturating_sub(entry.ra_active_at_enq);
        let due_overlap = inner
            .current_due_active_ns(now)
            .saturating_sub(entry.due_active_at_enq);

        let behind_ra = if entry.priority == IoPriority::ReadAhead {
            0
        } else {
            ra_overlap.min(wait_ns)
        };
        let behind_due = due_overlap.min(wait_ns.saturating_sub(behind_ra));
        self.record_wait_segments(behind_ra, behind_due);

        inner.in_flight.insert(entry.ticket_id);
        inner
            .in_flight_meta
            .insert(entry.ticket_id, (entry.priority, entry.user_tag));
        self.increment_in_flight(entry.priority);
        inner.on_enter_in_flight(entry.priority, now);

        IoLease {
            ticket_id: entry.ticket_id,
            user_tag: entry.user_tag,
            priority: entry.priority,
            dispatched_at: now,
            queue: Arc::clone(self),
            finished: false,
        }
    }

    fn try_submit(
        self: &Arc<Self>,
        priority: IoPriority,
        user_tag: u64,
        allow_defer_read_ahead: bool,
    ) -> VolumeDispatchOutcome {
        let mut inner = self.lock_inner();
        let now = Instant::now();
        let paused_ra = priority == IoPriority::ReadAhead && self.is_read_ahead_paused();
        let blocked_by_due =
            priority == IoPriority::ReadAhead && self.has_active_or_queued_due_locked(&inner);

        if paused_ra || blocked_by_due {
            self.record_read_ahead_blocked();
            if paused_ra || !allow_defer_read_ahead {
                return VolumeDispatchOutcome::ReadAheadBlockedByParked;
            }
        }

        let ticket_id = NEXT_SCHEDULE_TICKET.fetch_add(1, Ordering::Relaxed);
        let can_dispatch_now = !blocked_by_due
            && inner.in_flight.len() < self.max_in_flight
            && match priority {
                IoPriority::DueParked => inner.due_parked.is_empty(),
                IoPriority::Streamed => inner.due_parked.is_empty() && inner.streamed.is_empty(),
                IoPriority::ReadAhead => {
                    inner.due_parked.is_empty()
                        && inner.streamed.is_empty()
                        && inner.read_ahead.is_empty()
                }
            };

        if can_dispatch_now {
            inner.in_flight.insert(ticket_id);
            inner
                .in_flight_meta
                .insert(ticket_id, (priority, user_tag));
            self.increment_in_flight(priority);
            inner.on_enter_in_flight(priority, now);
            return VolumeDispatchOutcome::Dispatched(IoLease {
                ticket_id,
                user_tag,
                priority,
                dispatched_at: now,
                queue: Arc::clone(self),
                finished: false,
            });
        }

        let entry = QueuedIoEntry {
            ticket_id,
            priority,
            user_tag,
            enqueued_at: now,
            ra_active_at_enq: inner.current_ra_active_ns(now),
            due_active_at_enq: inner.current_due_active_ns(now),
        };
        match priority {
            IoPriority::DueParked => inner.due_parked.push_back(entry),
            IoPriority::Streamed => inner.streamed.push_back(entry),
            IoPriority::ReadAhead => inner.read_ahead.push_back(entry),
        }
        self.increment_queued(priority);

        VolumeDispatchOutcome::Queued(ScheduledIoTicket {
            ticket_id,
            volume_key: self.volume_key.clone(),
            priority,
            user_tag,
        })
    }

    fn dispatch_next(self: &Arc<Self>) -> Result<Option<IoLease>, PrioritizedReadError> {
        let mut inner = self.lock_inner();
        if inner.in_flight.len() >= self.max_in_flight {
            return Ok(None);
        }
        let now = Instant::now();
        if let Some(entry) = inner.due_parked.pop_front() {
            return Ok(Some(self.promote_entry_locked(&mut inner, entry, now)));
        }
        if let Some(entry) = inner.streamed.pop_front() {
            return Ok(Some(self.promote_entry_locked(&mut inner, entry, now)));
        }
        if !inner.read_ahead.is_empty() {
            if self.is_read_ahead_paused() || self.has_active_or_queued_due_locked(&inner) {
                self.record_read_ahead_blocked();
                return Err(PrioritizedReadError::ReadAheadBlockedByParked);
            }
            if let Some(entry) = inner.read_ahead.pop_front() {
                return Ok(Some(self.promote_entry_locked(&mut inner, entry, now)));
            }
        }
        Ok(None)
    }

    fn remove_queued_ticket_locked(
        &self,
        inner: &mut VolumeQueueInner,
        priority: IoPriority,
        ticket_id: u64,
    ) -> bool {
        let queue = match priority {
            IoPriority::DueParked => &mut inner.due_parked,
            IoPriority::Streamed => &mut inner.streamed,
            IoPriority::ReadAhead => &mut inner.read_ahead,
        };
        if let Some(pos) = queue.iter().position(|item| item.ticket_id == ticket_id) {
            let _ = queue.remove(pos);
            self.decrement_queued(priority);
            true
        } else {
            false
        }
    }

    fn acquire_lease_blocking(self: &Arc<Self>, priority: IoPriority, user_tag: u64) -> IoLease {
        match self.acquire_lease_with_gate(priority, user_tag, false, None) {
            Ok(lease) => lease,
            Err(_) => {
                // Only `ReadAhead` with `fail_fast_read_ahead == true` or paused can return `Err`; retry once without gate abort.
                let mut inner = self.lock_inner();
                let now = Instant::now();
                let ticket_id = NEXT_SCHEDULE_TICKET.fetch_add(1, Ordering::Relaxed);
                inner.in_flight.insert(ticket_id);
                inner
                    .in_flight_meta
                    .insert(ticket_id, (priority, user_tag));
                self.increment_in_flight(priority);
                inner.on_enter_in_flight(priority, now);
                IoLease {
                    ticket_id,
                    user_tag,
                    priority,
                    dispatched_at: now,
                    queue: Arc::clone(self),
                    finished: false,
                }
            }
        }
    }

    fn acquire_lease_with_gate(
        self: &Arc<Self>,
        priority: IoPriority,
        user_tag: u64,
        fail_fast_read_ahead: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<IoLease, PrioritizedReadError> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(PrioritizedReadError::Cancelled);
        }
        let ra_gen_at_entry = self.current_ra_gen();
        let mut inner = self.lock_inner();
        let now = Instant::now();
        if priority == IoPriority::ReadAhead {
            if self.is_read_ahead_paused() {
                self.record_read_ahead_blocked();
                return Err(if fail_fast_read_ahead {
                    PrioritizedReadError::ReadAheadBlockedByParked
                } else {
                    PrioritizedReadError::Cancelled
                });
            }
            if self.has_active_or_queued_due_locked(&inner) {
                self.record_read_ahead_blocked();
                if fail_fast_read_ahead {
                    return Err(PrioritizedReadError::ReadAheadBlockedByParked);
                }
            }
        }

        let ticket_id = NEXT_SCHEDULE_TICKET.fetch_add(1, Ordering::Relaxed);
        let entry = QueuedIoEntry {
            ticket_id,
            priority,
            user_tag,
            enqueued_at: now,
            ra_active_at_enq: inner.current_ra_active_ns(now),
            due_active_at_enq: inner.current_due_active_ns(now),
        };
        match priority {
            IoPriority::DueParked => inner.due_parked.push_back(entry),
            IoPriority::Streamed => inner.streamed.push_back(entry),
            IoPriority::ReadAhead => inner.read_ahead.push_back(entry),
        }
        self.increment_queued(priority);

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                let _ = self.remove_queued_ticket_locked(&mut inner, priority, ticket_id);
                return Err(PrioritizedReadError::Cancelled);
            }
            if priority == IoPriority::ReadAhead {
                let ra_cancelled = self.current_ra_gen() != ra_gen_at_entry;
                let ra_paused = self.is_read_ahead_paused();
                if ra_cancelled || ra_paused {
                    let _ = self.remove_queued_ticket_locked(&mut inner, priority, ticket_id);
                    if ra_paused {
                        self.record_read_ahead_blocked();
                    }
                    return Err(if ra_paused && fail_fast_read_ahead {
                        PrioritizedReadError::ReadAheadBlockedByParked
                    } else {
                        PrioritizedReadError::Cancelled
                    });
                }
                if fail_fast_read_ahead && self.has_active_or_queued_due_locked(&inner) {
                    let _ = self.remove_queued_ticket_locked(&mut inner, priority, ticket_id);
                    self.record_read_ahead_blocked();
                    return Err(PrioritizedReadError::ReadAheadBlockedByParked);
                }
            }

            let is_runnable_head = inner.in_flight.len() < self.max_in_flight
                && match priority {
                    IoPriority::DueParked => inner
                        .due_parked
                        .front()
                        .is_some_and(|head| head.ticket_id == ticket_id),
                    IoPriority::Streamed => {
                        inner.due_parked.is_empty()
                            && inner
                                .streamed
                                .front()
                                .is_some_and(|head| head.ticket_id == ticket_id)
                    }
                    IoPriority::ReadAhead => {
                        !self.is_read_ahead_paused()
                            && !self.has_active_or_queued_due_locked(&inner)
                            && inner.streamed.is_empty()
                            && inner
                                .read_ahead
                                .front()
                                .is_some_and(|head| head.ticket_id == ticket_id)
                    }
                };

            if is_runnable_head {
                let popped = match priority {
                    IoPriority::DueParked => inner.due_parked.pop_front(),
                    IoPriority::Streamed => inner.streamed.pop_front(),
                    IoPriority::ReadAhead => inner.read_ahead.pop_front(),
                };
                if let Some(matched) = popped {
                    return Ok(self.promote_entry_locked(&mut inner, matched, Instant::now()));
                }
            }

            inner = if cancel.is_some() || priority == IoPriority::ReadAhead {
                self.cv
                    .wait_timeout(inner, Duration::from_millis(1))
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            } else {
                self.cv
                    .wait(inner)
                    .unwrap_or_else(PoisonError::into_inner)
            };
        }
    }

    fn finish_in_flight(&self, ticket_id: u64, priority: IoPriority) {
        let mut inner = self.lock_inner();
        let now = Instant::now();
        if inner.in_flight.remove(&ticket_id) {
            let _ = inner.in_flight_meta.remove(&ticket_id);
            let remaining = self.decrement_in_flight(priority);
            inner.on_exit_in_flight(priority, remaining, now);
            self.cv.notify_all();
        }
    }
}

/// Per-volume 3-tier Direct-IO scheduler (`DueParked > Streamed > ReadAhead`) with Hard Parked Gate
/// and lock-free atomic 3-segment latency telemetry.
pub struct VolumeIoScheduler {
    max_in_flight_per_volume: usize,
    volumes: RwLock<HashMap<VolumeKey, Arc<VolumeQueue>>>,
    global_stats: Arc<StorageStatsInner>,
    read_ahead_paused: Arc<AtomicBool>,
    read_ahead_cancel_gen: Arc<AtomicU64>,
}

impl fmt::Debug for VolumeIoScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VolumeIoScheduler")
            .field("max_in_flight_per_volume", &self.max_in_flight_per_volume)
            .field("read_ahead_paused", &self.is_read_ahead_paused())
            .field("stats", &self.stats())
            .finish()
    }
}

impl VolumeIoScheduler {
    /// Creates a new per-volume scheduler allowing up to `max_in_flight_per_volume` active ops per volume.
    #[must_use]
    pub fn new(max_in_flight_per_volume: usize) -> Self {
        Self::with_global_stats(
            max_in_flight_per_volume,
            Arc::new(StorageStatsInner::default()),
        )
    }

    fn with_global_stats(
        max_in_flight_per_volume: usize,
        global_stats: Arc<StorageStatsInner>,
    ) -> Self {
        Self {
            max_in_flight_per_volume: max_in_flight_per_volume.max(1),
            volumes: RwLock::new(HashMap::new()),
            global_stats,
            read_ahead_paused: Arc::new(AtomicBool::new(false)),
            read_ahead_cancel_gen: Arc::new(AtomicU64::new(0)),
        }
    }

    fn get_or_create_volume(&self, volume_key: &VolumeKey) -> Arc<VolumeQueue> {
        {
            let guard = self.volumes.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(q) = guard.get(volume_key) {
                return Arc::clone(q);
            }
        }
        let mut guard = self
            .volumes
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(
            guard
                .entry(volume_key.clone())
                .or_insert_with(|| {
                    Arc::new(VolumeQueue::new(
                        volume_key.clone(),
                        self.max_in_flight_per_volume,
                        Arc::clone(&self.global_stats),
                        Arc::clone(&self.read_ahead_paused),
                        Arc::clone(&self.read_ahead_cancel_gen),
                    ))
                }),
        )
    }

    /// Pauses or resumes `IoPriority::ReadAhead` dispatches across all volumes.
    ///
    /// When `paused == true`, immediately cancels and drains all queued `ReadAhead` entries.
    pub fn pause_read_ahead(&self, paused: bool) {
        self.read_ahead_paused.store(paused, Ordering::Release);
        if paused {
            let _ = self.cancel_all_read_ahead();
        } else {
            self.wake_all();
        }
    }

    /// Returns `true` when `ReadAhead` prefetches are currently paused (e.g. during memory yield).
    #[must_use]
    pub fn is_read_ahead_paused(&self) -> bool {
        self.read_ahead_paused.load(Ordering::Acquire)
    }

    /// Drains all queued `IoPriority::ReadAhead` requests across all volumes and returns the
    /// `user_tag`s of both drained and currently in-flight `ReadAhead` requests for HAL cancellation.
    pub fn cancel_all_read_ahead(&self) -> Vec<u64> {
        self.read_ahead_cancel_gen.fetch_add(1, Ordering::Release);
        let vols: Vec<Arc<VolumeQueue>> = {
            let guard = self.volumes.read().unwrap_or_else(PoisonError::into_inner);
            guard.values().cloned().collect()
        };
        let mut cancelled_tags = Vec::new();
        for vol in vols {
            let mut inner = vol.lock_inner();
            for entry in inner.read_ahead.drain(..) {
                vol.decrement_queued(IoPriority::ReadAhead);
                cancelled_tags.push(entry.user_tag);
            }
            for &(prio, tag) in inner.in_flight_meta.values() {
                if prio == IoPriority::ReadAhead {
                    cancelled_tags.push(tag);
                }
            }
            vol.cv.notify_all();
        }
        cancelled_tags
    }

    /// Wakes all threads currently waiting in per-volume lease queues (e.g. after setting a cancel flag).
    pub fn wake_all(&self) {
        let vols: Vec<Arc<VolumeQueue>> = {
            let guard = self.volumes.read().unwrap_or_else(PoisonError::into_inner);
            guard.values().cloned().collect()
        };
        for vol in vols {
            vol.cv.notify_all();
        }
    }

    /// Submits a request to `volume_key`.
    ///
    /// If `priority == IoPriority::ReadAhead` while any `DueParked` request is active or queued
    /// on `volume_key`, immediately increments `read_ahead_blocked_count` lock-free and returns
    /// [`VolumeDispatchOutcome::ReadAheadBlockedByParked`].
    pub fn try_submit(
        &self,
        volume_key: &VolumeKey,
        priority: IoPriority,
        user_tag: u64,
    ) -> VolumeDispatchOutcome {
        self.get_or_create_volume(volume_key)
            .try_submit(priority, user_tag, false)
    }

    /// Submits a request to `volume_key`, deferring `ReadAhead` inside the volume queue when a
    /// `DueParked` request is active/queued (and incrementing `read_ahead_blocked_count`) so it
    /// automatically dispatches once all `DueParked` and `Streamed` work completes.
    pub fn enqueue_deferred(
        &self,
        volume_key: &VolumeKey,
        priority: IoPriority,
        user_tag: u64,
    ) -> VolumeDispatchOutcome {
        self.get_or_create_volume(volume_key)
            .try_submit(priority, user_tag, true)
    }

    /// Attempts to dispatch the highest-priority queued request on `volume_key`.
    ///
    /// Returns `Err(PrioritizedReadError::ReadAheadBlockedByParked)` if only `ReadAhead` work is
    /// queued while a `DueParked` request is still in-flight or queued on that volume.
    pub fn dispatch_next(
        &self,
        volume_key: &VolumeKey,
    ) -> Result<Option<IoLease>, PrioritizedReadError> {
        self.get_or_create_volume(volume_key).dispatch_next()
    }

    /// Blocking lease acquisition used by synchronous batch APIs (`read_batch_direct_prioritized`).
    pub fn acquire_lease_blocking(
        &self,
        volume_key: &VolumeKey,
        priority: IoPriority,
        user_tag: u64,
    ) -> IoLease {
        self.get_or_create_volume(volume_key)
            .acquire_lease_blocking(priority, user_tag)
    }

    /// Lock-free check returning `true` when `ReadAhead` is currently gated by `DueParked` on `volume_key`.
    #[must_use]
    pub fn is_read_ahead_blocked(&self, volume_key: &VolumeKey) -> bool {
        let guard = self.volumes.read().unwrap_or_else(PoisonError::into_inner);
        guard.get(volume_key).is_some_and(|vol| {
            vol.in_flight_due_parked.load(Ordering::Acquire) > 0
                || vol.queued_due_parked.load(Ordering::Acquire) > 0
        })
    }

    /// Returns lock-free cumulative telemetry across all volumes managed by this scheduler.
    #[must_use]
    pub fn stats(&self) -> StorageIoStats {
        self.global_stats.snapshot()
    }

    /// Returns lock-free telemetry for a specific `volume_key`, if observed.
    #[must_use]
    pub fn volume_stats(&self, volume_key: &VolumeKey) -> Option<StorageIoStats> {
        let guard = self.volumes.read().unwrap_or_else(PoisonError::into_inner);
        guard.get(volume_key).map(|v| v.stats.snapshot())
    }

    /// Returns snapshots of all registered volumes and their lock-free telemetry.
    #[must_use]
    pub fn all_volume_stats(&self) -> Vec<(VolumeKey, StorageIoStats)> {
        let guard = self.volumes.read().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .map(|(k, v)| (k.clone(), v.stats.snapshot()))
            .collect()
    }
}

// FFI structs, backend handle, and completion hub live in `completion_hub.rs`.

/// 16 KiB-aligned host staging buffer for zero-copy / unbuffered Direct-IO reads.
pub struct AlignedIoBuffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
    registered: Option<(Arc<StorageBackendHandle>, u64)>,
}

// SAFETY: `AlignedIoBuffer` owns an exclusive heap allocation with no thread affinity.
unsafe impl Send for AlignedIoBuffer {}
unsafe impl Sync for AlignedIoBuffer {}

impl AlignedIoBuffer {
    /// Allocates a zero-initialized host buffer aligned to [`PRISM_STORAGE_ALIGN_BYTES`] (16 KiB).
    ///
    /// Backing capacity is rounded up to a 16 KiB multiple while `len()` preserves `byte_len`.
    pub fn new(byte_len: usize) -> Result<Self, HalError> {
        if byte_len == 0 {
            return Err(HalError::InvalidArgument(
                "AlignedIoBuffer requires byte_len > 0".to_owned(),
            ));
        }
        let backing_len = byte_len
            .checked_next_multiple_of(PRISM_STORAGE_ALIGN_BYTES)
            .ok_or_else(|| {
                HalError::InvalidArgument("AlignedIoBuffer byte_len overflow".to_owned())
            })?;
        let layout = Layout::from_size_align(backing_len, PRISM_STORAGE_ALIGN_BYTES)
            .map_err(|e| HalError::InvalidArgument(format!("invalid aligned layout: {e}")))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            HalError::KernelFailed(format!(
                "AlignedIoBuffer failed to allocate {backing_len} bytes at 16KiB alignment"
            ))
        })?;
        Ok(Self {
            ptr,
            len: byte_len,
            layout,
            registered: None,
        })
    }

    /// Allocates `blocks * PRISM_STORAGE_ALIGN_BYTES` bytes.
    pub fn new_blocks(blocks: usize) -> Result<Self, HalError> {
        let bytes = blocks
            .checked_mul(PRISM_STORAGE_ALIGN_BYTES)
            .ok_or_else(|| HalError::InvalidArgument("AlignedIoBuffer blocks overflow".to_owned()))?;
        Self::new(bytes)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.layout.size()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn is_16kb_aligned(&self) -> bool {
        (self.ptr.as_ptr() as usize).is_multiple_of(PRISM_STORAGE_ALIGN_BYTES)
    }

    #[must_use]
    pub fn arena_handle(&self) -> Option<u64> {
        self.registered.as_ref().map(|(_, h)| *h)
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Deref for AlignedIoBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedIoBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Drop for AlignedIoBuffer {
    fn drop(&mut self) {
        if let Some((backend, handle)) = self.registered.take() {
            backend.unregister_arena(handle);
        }
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

impl fmt::Debug for AlignedIoBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedIoBuffer")
            .field("len", &self.len)
            .field("capacity", &self.layout.size())
            .field("aligned_16kb", &self.is_16kb_aligned())
            .field("arena_handle", &self.arena_handle())
            .finish()
    }
}

/// RAII handle to an open Direct-IO file (`close_direct` invoked automatically on drop).
pub struct DirectIoFile {
    file_handle: u64,
    path: PathBuf,
    volume_key: VolumeKey,
    file_len: u64,
    backend: Arc<StorageBackendHandle>,
}

impl DirectIoFile {
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn volume_key(&self) -> &VolumeKey {
        &self.volume_key
    }

    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    #[must_use]
    pub const fn raw_handle(&self) -> u64 {
        self.file_handle
    }
}

impl Drop for DirectIoFile {
    fn drop(&mut self) {
        if self.file_handle != 0 {
            self.backend.close_file(self.file_handle);
            self.file_handle = 0;
        }
    }
}

impl fmt::Debug for DirectIoFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectIoFile")
            .field("path", &self.path)
            .field("volume_key", &self.volume_key)
            .field("file_len", &self.file_len)
            .field("file_handle", &self.file_handle)
            .finish()
    }
}

struct OwnedRequestGuard {
    _file: Arc<DirectIoFile>,
    buffer: AlignedIoBuffer,
}

enum BatchTarget<'a> {
    Borrowed {
        file: &'a DirectIoFile,
        dst: &'a mut [u8],
    },
    Owned {
        file: Option<Arc<DirectIoFile>>,
        buffer: Option<AlignedIoBuffer>,
    },
}

impl BatchTarget<'_> {
    fn file_ref(&self) -> Option<&DirectIoFile> {
        match self {
            Self::Borrowed { file, .. } => Some(file),
            Self::Owned { file, .. } => file.as_deref(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed { dst, .. } => dst,
            Self::Owned {
                buffer: Some(buf), ..
            } => buf.as_slice(),
            Self::Owned { buffer: None, .. } => &[],
        }
    }
}

struct IndexedBatchItem<'a> {
    orig_idx: usize,
    file_offset: u64,
    target: BatchTarget<'a>,
    user_tag: u64,
    priority: IoPriority,
}

struct BatchOutputSlot {
    outcome: DirectReadOutcome,
    buffer: Option<AlignedIoBuffer>,
}

#[derive(Default)]
struct TierBatchState {
    reqs: Vec<PrismDirectReadReqRaw>,
    tags: Vec<u64>,
    caller_meta: Vec<(usize, u64, VolumeKey)>,
    leases: Vec<IoLease>,
    owned_guards: Option<HashMap<u64, InflightOwnershipGuard>>,
}

/// Thread-safe asynchronous Direct-IO storage engine (`ABI 200`).
#[derive(Clone)]
pub struct AsyncStorageEngine {
    backend: Arc<StorageBackendHandle>,
    stats: Arc<StorageStatsInner>,
    scheduler: Arc<VolumeIoScheduler>,
}

impl fmt::Debug for AsyncStorageEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncStorageEngine")
            .field("stats", &self.stats())
            .finish()
    }
}

impl AsyncStorageEngine {
    /// Initializes the platform native `PrismAsyncStorage` engine.
    pub fn new() -> Result<Self, HalError> {
        Self::with_max_in_flight(DEFAULT_MAX_IN_FLIGHT_PER_VOLUME)
    }

    /// Initializes the native engine with an explicit per-volume concurrency cap.
    pub fn with_max_in_flight(max_in_flight_per_volume: usize) -> Result<Self, HalError> {
        let backend = StorageBackendHandle::get_native()?;
        let stats = Arc::new(StorageStatsInner::default());
        let scheduler = Arc::new(VolumeIoScheduler::with_global_stats(
            max_in_flight_per_volume,
            Arc::clone(&stats),
        ));
        Ok(Self {
            backend,
            stats,
            scheduler,
        })
    }

    /// Returns a reference to the per-volume 3-tier [`VolumeIoScheduler`].
    #[must_use]
    pub fn scheduler(&self) -> &Arc<VolumeIoScheduler> {
        &self.scheduler
    }

    /// Probes the storage tier, block alignment, and direct-storage support for `path`.
    pub fn probe_path(&self, path: &Path) -> Result<StorageProbeInfo, HalError> {
        if let Some(hinted) = probe_network_uri_hint(path) {
            return Ok(hinted);
        }
        let path_cstr = path_to_cstring(path)?;
        let probe_fn = self.backend.vt()?.probe_storage_tier.ok_or_else(|| {
            HalError::Unavailable("PrismAsyncStorage probe_storage_tier missing".to_owned())
        })?;
        let mut raw = PrismStorageProbeInfoRaw::default();
        let rc = unsafe { probe_fn(path_cstr.as_ptr(), &raw mut raw) };
        if rc != STORAGE_OK {
            return Err(map_storage_err("probe_storage_tier", rc));
        }
        Ok(StorageProbeInfo {
            tier_kind: StorageTierKind::from_raw(raw.tier_kind),
            sector_size_bytes: raw.sector_size_bytes,
            est_seq_read_mbps: raw.est_seq_read_mbps,
            supports_direct_io: raw.supports_direct_io != 0,
            supports_direct_storage: raw.supports_direct_storage != 0,
            is_rotational: raw.is_rotational != 0,
            is_network_mount: raw.is_network_mount != 0,
            fs_type: decode_c_str(&raw.fs_type, "unknown"),
        })
    }

    /// Convenience static probe without retaining engine statistics.
    pub fn probe_path_tier(path: &Path) -> Result<StorageProbeInfo, HalError> {
        if let Some(hinted) = probe_network_uri_hint(path) {
            return Ok(hinted);
        }
        Self::new()?.probe_path(path)
    }

    /// Opens `path` for unbuffered Direct-IO (`O_RDONLY | F_NOCACHE` / `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`).
    pub fn open_direct(&self, path: &Path) -> Result<DirectIoFile, HalError> {
        let path_cstr = path_to_cstring(path)?;
        let open_fn = self.backend.vt()?.open_direct.ok_or_else(|| {
            HalError::Unavailable("PrismAsyncStorage open_direct missing".to_owned())
        })?;
        let file_len = std::fs::metadata(path)
            .map_err(|e| HalError::InvalidArgument(format!("open_direct stat {}: {e}", path.display())))?
            .len();
        let mut handle: u64 = 0;
        let rc = unsafe { open_fn(path_cstr.as_ptr(), &raw mut handle) };
        if rc != STORAGE_OK || handle == 0 {
            return Err(map_storage_err("open_direct", rc));
        }
        Ok(DirectIoFile {
            file_handle: handle,
            path: path.to_path_buf(),
            volume_key: VolumeKey::from_path(path),
            file_len,
            backend: Arc::clone(&self.backend),
        })
    }

    /// Registers an [`AlignedIoBuffer`] as a zero-copy/pinned staging arena with the backend.
    pub fn register_pinned_arena(&self, buf: &mut AlignedIoBuffer) -> Result<u64, HalError> {
        if let Some((existing_backend, existing_handle)) = &buf.registered {
            if Arc::ptr_eq(existing_backend, &self.backend) {
                return Ok(*existing_handle);
            }
            return Err(HalError::InvalidArgument(
                "AlignedIoBuffer is already registered with another AsyncStorageEngine".to_owned(),
            ));
        }
        if !buf.is_16kb_aligned() || !buf.capacity().is_multiple_of(PRISM_STORAGE_ALIGN_BYTES) {
            return Err(HalError::InvalidArgument(
                "AlignedIoBuffer must be 16KiB aligned to register as pinned arena".to_owned(),
            ));
        }
        let reg_fn = self.backend.vt()?.register_pinned_arena.ok_or_else(|| {
            HalError::Unavailable("PrismAsyncStorage register_pinned_arena missing".to_owned())
        })?;
        let mut arena_handle: u64 = 0;
        let rc = unsafe {
            reg_fn(
                buf.ptr.as_ptr().cast::<c_void>(),
                buf.capacity(),
                &raw mut arena_handle,
            )
        };
        if rc != STORAGE_OK || arena_handle == 0 {
            return Err(map_storage_err("register_pinned_arena", rc));
        }
        buf.registered = Some((Arc::clone(&self.backend), arena_handle));
        Ok(arena_handle)
    }

    /// Pauses or resumes `IoPriority::ReadAhead` across the per-volume scheduler and
    /// cancels any queued or in-flight `ReadAhead` reads when `paused == true`.
    pub fn pause_read_ahead(&self, paused: bool) {
        self.scheduler.read_ahead_paused.store(paused, Ordering::Release);
        if paused {
            let _ = self.cancel_all_read_ahead();
        } else {
            self.scheduler.wake_all();
        }
    }

    /// Cancels all queued and in-flight `IoPriority::ReadAhead` requests across volumes and HAL.
    pub fn cancel_all_read_ahead(&self) -> usize {
        let tags = self.scheduler.cancel_all_read_ahead();
        let count = tags.len();
        let _ = self.backend.cancel_batch(&tags);
        CompletionHub::global().notify_all();
        count
    }

    /// Cancels a batch of raw `user_tag`s at the OS async Direct-IO HAL boundary.
    pub fn cancel_tags(&self, user_tags: &[u64]) -> Result<(), HalError> {
        self.backend.cancel_batch(user_tags)?;
        CompletionHub::global().notify_all();
        Ok(())
    }

    /// Executes an asynchronous batch of 16 KiB-aligned Direct-IO reads at `IoPriority::DueParked`
    /// and returns outcomes in matching order while updating [`StorageIoStats`].
    pub fn read_batch_direct(
        &self,
        items: &mut [DirectReadBatchItem<'_>],
    ) -> Result<Vec<DirectReadOutcome>, HalError> {
        self.read_batch_direct_cancellable(items, None)
    }

    /// Cancellable variant of [`Self::read_batch_direct`].
    pub fn read_batch_direct_cancellable(
        &self,
        items: &mut [DirectReadBatchItem<'_>],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<DirectReadOutcome>, HalError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut prioritized = Vec::with_capacity(items.len());
        for item in items.iter_mut() {
            let dst_len = item.dst.len();
            let dst_ptr = item.dst.as_mut_ptr();
            // SAFETY: Each entry borrows a disjoint mutable slice from `items` for the scope of
            // `read_batch_direct_prioritized_cancellable`, before returning and dropping `prioritized`.
            let dst_reborrow = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len) };
            prioritized.push(PrioritizedDirectReadItem {
                file: item.file,
                file_offset: item.file_offset,
                dst: dst_reborrow,
                user_tag: item.user_tag,
                priority: IoPriority::DueParked,
            });
        }
        self.read_batch_direct_prioritized_cancellable(&mut prioritized, cancel)
    }

    /// Executes a mixed-priority batch strictly ordered by `DueParked > Streamed > ReadAhead`,
    /// deferring `ReadAhead` until active `DueParked` operations on the same volume drain.
    pub fn read_batch_direct_prioritized(
        &self,
        items: &mut [PrioritizedDirectReadItem<'_>],
    ) -> Result<Vec<DirectReadOutcome>, HalError> {
        self.read_batch_direct_prioritized_cancellable(items, None)
    }

    /// Cancellable variant of [`Self::read_batch_direct_prioritized`].
    pub fn read_batch_direct_prioritized_cancellable(
        &self,
        items: &mut [PrioritizedDirectReadItem<'_>],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<DirectReadOutcome>, HalError> {
        self.execute_prioritized_batch(items, false, cancel)
            .map_err(map_prioritized_err_to_hal)
    }

    /// Non-blocking prioritized batch submission that immediately fails with
    /// [`PrioritizedReadError::ReadAheadBlockedByParked`] if any `ReadAhead` item targets a volume
    /// with active or queued `DueParked` I/O.
    pub fn try_read_batch_direct_prioritized(
        &self,
        items: &mut [PrioritizedDirectReadItem<'_>],
    ) -> Result<Vec<DirectReadOutcome>, PrioritizedReadError> {
        self.try_read_batch_direct_prioritized_cancellable(items, None)
    }

    /// Cancellable variant of [`Self::try_read_batch_direct_prioritized`].
    pub fn try_read_batch_direct_prioritized_cancellable(
        &self,
        items: &mut [PrioritizedDirectReadItem<'_>],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<DirectReadOutcome>, PrioritizedReadError> {
        self.execute_prioritized_batch(items, true, cancel)
    }

    /// Owned-buffer cancellable prioritized read batch (`DueParked > Streamed > ReadAhead`).
    ///
    /// On early cancel or timeout, uncompleted destination buffers and volume leases are handed
    /// off to [`CompletionHub`] so they are only dropped after the OS completes or aborts I/O.
    pub fn read_batch_direct_owned_cancellable(
        &self,
        items: Vec<OwnedDirectReadItem>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<OwnedDirectReadOutcome>, HalError> {
        self.execute_owned_batch(items, false, cancel)
            .map_err(map_prioritized_err_to_hal)
    }

    /// Non-blocking owned-buffer cancellable prioritized read batch.
    pub fn try_read_batch_direct_owned_cancellable(
        &self,
        items: Vec<OwnedDirectReadItem>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<OwnedDirectReadOutcome>, PrioritizedReadError> {
        self.execute_owned_batch(items, true, cancel)
    }

    fn execute_prioritized_batch(
        &self,
        items: &mut [PrioritizedDirectReadItem<'_>],
        fail_fast_on_parked_gate: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<DirectReadOutcome>, PrioritizedReadError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut indexed: Vec<IndexedBatchItem<'_>> = Vec::with_capacity(items.len());
        for (idx, item) in items.iter_mut().enumerate() {
            let dst_len = item.dst.len();
            let dst_ptr = item.dst.as_mut_ptr();
            // SAFETY: Disjoint mutable slices from `items`, consumed within this function scope.
            let dst_reborrow = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len) };
            indexed.push(IndexedBatchItem {
                orig_idx: idx,
                file_offset: item.file_offset,
                target: BatchTarget::Borrowed {
                    file: item.file,
                    dst: dst_reborrow,
                },
                user_tag: item.user_tag,
                priority: item.priority,
            });
        }
        let slots = self.execute_indexed_batch(&mut indexed, false, fail_fast_on_parked_gate, cancel)?;
        Ok(slots.into_iter().map(|s| s.outcome).collect())
    }

    fn execute_owned_batch(
        &self,
        items: Vec<OwnedDirectReadItem>,
        fail_fast_on_parked_gate: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<OwnedDirectReadOutcome>, PrioritizedReadError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut indexed: Vec<IndexedBatchItem<'_>> = items
            .into_iter()
            .enumerate()
            .map(|(idx, item)| IndexedBatchItem {
                orig_idx: idx,
                file_offset: item.file_offset,
                target: BatchTarget::Owned {
                    file: Some(item.file),
                    buffer: Some(item.buffer),
                },
                user_tag: item.user_tag,
                priority: item.priority,
            })
            .collect();
        let slots = self.execute_indexed_batch(&mut indexed, true, fail_fast_on_parked_gate, cancel)?;
        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
            let buffer = slot.buffer.ok_or_else(|| {
                PrioritizedReadError::Hal(HalError::KernelFailed(
                    "missing owned Direct-IO buffer after completion".to_owned(),
                ))
            })?;
            out.push(OwnedDirectReadOutcome {
                user_tag: slot.outcome.user_tag,
                bytes_read: slot.outcome.bytes_read,
                buffer,
            });
        }
        Ok(out)
    }

    fn execute_indexed_batch(
        &self,
        indexed: &mut [IndexedBatchItem<'_>],
        is_owned: bool,
        fail_fast_on_parked_gate: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<BatchOutputSlot>, PrioritizedReadError> {
        if indexed.is_empty() {
            return Ok(Vec::new());
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(PrioritizedReadError::Cancelled);
        }

        for item in indexed.iter() {
            let file = item.target.file_ref().ok_or_else(|| {
                PrioritizedReadError::Hal(HalError::InvalidArgument(
                    "DirectIoFile missing in batch item".to_owned(),
                ))
            })?;
            if !Arc::ptr_eq(&file.backend, &self.backend) {
                return Err(PrioritizedReadError::Hal(HalError::InvalidArgument(
                    "DirectIoFile belongs to a different AsyncStorageEngine".to_owned(),
                )));
            }
            validate_aligned_read(item.file_offset, item.target.as_slice())?;
        }

        if fail_fast_on_parked_gate {
            for item in indexed.iter() {
                if item.priority == IoPriority::ReadAhead {
                    let Some(file) = item.target.file_ref() else {
                        continue;
                    };
                    let vol_key = file.volume_key();
                    let batch_has_due = indexed.iter().any(|other| {
                        other.priority == IoPriority::DueParked
                            && other
                                .target
                                .file_ref()
                                .is_some_and(|f| f.volume_key() == vol_key)
                    });
                    if self.scheduler.is_read_ahead_paused()
                        || batch_has_due
                        || self.scheduler.is_read_ahead_blocked(vol_key)
                    {
                        self.scheduler
                            .get_or_create_volume(vol_key)
                            .record_read_ahead_blocked();
                        return Err(PrioritizedReadError::ReadAheadBlockedByParked);
                    }
                }
            }
        }

        let mut outcomes: Vec<Option<BatchOutputSlot>> = (0..indexed.len()).map(|_| None).collect();
        let submit_fn = self
            .backend
            .vt()?
            .submit_batch_read
            .ok_or_else(|| {
                HalError::Unavailable("PrismAsyncStorage submit_batch_read missing".to_owned())
            })?;

        let max_per_vol = self.scheduler.max_in_flight_per_volume;
        for tier in [
            IoPriority::DueParked,
            IoPriority::Streamed,
            IoPriority::ReadAhead,
        ] {
            let ra_gen_at_tier = self.scheduler.read_ahead_cancel_gen.load(Ordering::Acquire);
            let mut batch_state = TierBatchState {
                owned_guards: is_owned.then(HashMap::new),
                ..TierBatchState::default()
            };
            let mut held_per_vol: HashMap<VolumeKey, usize> = HashMap::new();

            for item in indexed.iter_mut() {
                if item.priority != tier {
                    continue;
                }
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(PrioritizedReadError::Cancelled);
                }
                let vol_key = item
                    .target
                    .file_ref()
                    .ok_or_else(|| {
                        PrioritizedReadError::Hal(HalError::InvalidArgument(
                            "DirectIoFile missing in batch item".to_owned(),
                        ))
                    })?
                    .volume_key()
                    .clone();
                if held_per_vol.get(&vol_key).copied().unwrap_or(0) >= max_per_vol {
                    self.flush_scheduled_tier_batch(
                        submit_fn,
                        tier,
                        ra_gen_at_tier,
                        cancel,
                        &mut batch_state,
                        &mut outcomes,
                    )?;
                    held_per_vol.clear();
                }

                let internal_tag = NEXT_IO_TAG.fetch_add(1, Ordering::Relaxed);
                let vol_queue = self.scheduler.get_or_create_volume(&vol_key);
                let lease = vol_queue.acquire_lease_with_gate(
                    tier,
                    internal_tag,
                    fail_fast_on_parked_gate,
                    cancel,
                )?;

                *held_per_vol.entry(vol_key.clone()).or_insert(0) += 1;
                let (file_handle, dst_ptr, byte_len) = match &mut item.target {
                    BatchTarget::Borrowed { file, dst } => (
                        file.file_handle,
                        dst.as_mut_ptr().cast::<c_void>(),
                        dst.len() as u64,
                    ),
                    BatchTarget::Owned { file, buffer } => {
                        let f_ref = file.as_ref().ok_or_else(|| {
                            PrioritizedReadError::Hal(HalError::InvalidArgument(
                                "owned DirectIoFile missing".to_owned(),
                            ))
                        })?;
                        let b_mut = buffer.as_mut().ok_or_else(|| {
                            PrioritizedReadError::Hal(HalError::InvalidArgument(
                                "owned AlignedIoBuffer missing".to_owned(),
                            ))
                        })?;
                        (
                            f_ref.file_handle,
                            b_mut.as_mut_slice().as_mut_ptr().cast::<c_void>(),
                            b_mut.len() as u64,
                        )
                    }
                };
                batch_state.reqs.push(PrismDirectReadReqRaw {
                    file_handle,
                    file_offset: item.file_offset,
                    dst_ptr,
                    byte_len,
                    user_tag: internal_tag,
                    priority: tier.as_raw(),
                    reserved: 0,
                });
                batch_state.tags.push(internal_tag);
                batch_state
                    .caller_meta
                    .push((item.orig_idx, item.user_tag, vol_key));
                if let Some(guards) = batch_state.owned_guards.as_mut() {
                    if let BatchTarget::Owned { file, buffer } = &mut item.target
                        && let (Some(f), Some(b)) = (file.take(), buffer.take())
                    {
                        guards.insert(
                            internal_tag,
                            InflightOwnershipGuard {
                                buffer_guard: Box::new(OwnedRequestGuard {
                                    _file: f,
                                    buffer: b,
                                }),
                                lease: Some(lease),
                            },
                        );
                    }
                } else {
                    batch_state.leases.push(lease);
                }
            }

            if !batch_state.reqs.is_empty() {
                self.flush_scheduled_tier_batch(
                    submit_fn,
                    tier,
                    ra_gen_at_tier,
                    cancel,
                    &mut batch_state,
                    &mut outcomes,
                )?;
            }
        }

        let mut final_outcomes = Vec::with_capacity(outcomes.len());
        for maybe in outcomes {
            let outcome = maybe.ok_or_else(|| {
                PrioritizedReadError::Hal(HalError::KernelFailed(
                    "missing Direct-IO outcome slot after batch execution".to_owned(),
                ))
            })?;
            final_outcomes.push(outcome);
        }
        Ok(final_outcomes)
    }

    fn flush_scheduled_tier_batch(
        &self,
        submit_fn: SubmitBatchReadFn,
        tier: IoPriority,
        ra_gen_at_tier: u64,
        cancel: Option<&AtomicBool>,
        batch: &mut TierBatchState,
        outcomes: &mut [Option<BatchOutputSlot>],
    ) -> Result<(), PrioritizedReadError> {
        if batch.reqs.is_empty() {
            return Ok(());
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(PrioritizedReadError::Cancelled);
        }
        let req_count = u32::try_from(batch.reqs.len()).map_err(|_| {
            PrioritizedReadError::Hal(HalError::InvalidArgument(
                "read_batch_direct batch exceeds u32::MAX".to_owned(),
            ))
        })?;
        let batch_started = Instant::now();
        let rc = unsafe { submit_fn(batch.reqs.as_ptr(), req_count) };
        if rc != STORAGE_OK {
            return Err(PrioritizedReadError::Hal(map_storage_err(
                "submit_batch_read",
                rc,
            )));
        }

        let ra_guard = (tier == IoPriority::ReadAhead).then_some((
            &*self.scheduler.read_ahead_cancel_gen,
            ra_gen_at_tier,
            &*self.scheduler.read_ahead_paused,
        ));
        let completions = CompletionHub::global().await_tags_cancellable(
            &self.backend,
            &batch.tags,
            DEFAULT_POLL_TIMEOUT_MS,
            cancel,
            ra_guard,
            batch.owned_guards.as_mut(),
        )?;
        let batch_elapsed_ns = batch_started.elapsed().as_nanos().max(1) as u64;

        let mut borrowed_leases = batch.leases.drain(..);
        for (idx, (comp, (orig_idx, caller_tag, vol_key))) in completions
            .into_iter()
            .zip(batch.caller_meta.drain(..))
            .enumerate()
        {
            let internal_tag = batch.tags[idx];
            let (lease, recovered_buf) = if let Some(guards) = batch.owned_guards.as_mut() {
                let mut g = guards.remove(&internal_tag).ok_or_else(|| {
                    PrioritizedReadError::Hal(HalError::KernelFailed(
                        "missing owned guard for completed tag".to_owned(),
                    ))
                })?;
                let l = g.lease.take();
                let owned_req = g
                    .buffer_guard
                    .downcast::<OwnedRequestGuard>()
                    .map_err(|_| {
                        PrioritizedReadError::Hal(HalError::KernelFailed(
                            "unexpected owned guard type".to_owned(),
                        ))
                    })?;
                (l, Some(owned_req.buffer))
            } else {
                (borrowed_leases.next(), None)
            };

            if comp.status == PRISM_STORAGE_ERR_CANCELLED {
                return Err(PrioritizedReadError::Cancelled);
            }
            if comp.status != STORAGE_OK {
                return Err(PrioritizedReadError::Hal(map_storage_err(
                    "read_batch_direct_completion",
                    comp.status,
                )));
            }
            let bytes_usize = usize::try_from(comp.bytes_read).map_err(|_| {
                PrioritizedReadError::Hal(HalError::KernelFailed(
                    "Direct-IO bytes_read exceeds usize::MAX".to_owned(),
                ))
            })?;

            let vol_queue = self.scheduler.get_or_create_volume(&vol_key);
            vol_queue
                .stats
                .physical_bytes_read
                .fetch_add(comp.bytes_read, Ordering::Relaxed);
            vol_queue.stats.read_ops.fetch_add(1, Ordering::Relaxed);
            self.stats
                .physical_bytes_read
                .fetch_add(comp.bytes_read, Ordering::Relaxed);
            self.stats.read_ops.fetch_add(1, Ordering::Relaxed);
            if let Some(l) = lease {
                l.finish_with_device_time_only();
            }

            outcomes[orig_idx] = Some(BatchOutputSlot {
                outcome: DirectReadOutcome {
                    user_tag: caller_tag,
                    bytes_read: bytes_usize,
                },
                buffer: recovered_buf,
            });
        }
        drop(borrowed_leases);

        self.stats
            .total_read_ns
            .fetch_add(batch_elapsed_ns, Ordering::Relaxed);
        batch.reqs.clear();
        batch.tags.clear();
        if let Some(guards) = batch.owned_guards.as_mut() {
            guards.clear();
        }
        Ok(())
    }

    /// Convenience helper for reading a single 16 KiB-aligned slice directly from `file`.
    pub fn read_direct_aligned(
        &self,
        file: &DirectIoFile,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, HalError> {
        let mut items = [DirectReadBatchItem {
            file,
            file_offset,
            dst,
            user_tag: 0,
        }];
        let outcomes = self.read_batch_direct(&mut items)?;
        Ok(outcomes.first().map_or(0, |o| o.bytes_read))
    }

    /// Returns cumulative physical Direct-IO statistics observed across all volumes.
    #[must_use]
    pub fn stats(&self) -> StorageIoStats {
        self.stats.snapshot()
    }

    /// Returns lock-free per-volume telemetry for `volume_key`, if any I/O has occurred on it.
    #[must_use]
    pub fn volume_stats(&self, volume_key: &VolumeKey) -> Option<StorageIoStats> {
        self.scheduler.volume_stats(volume_key)
    }

    /// Returns lock-free telemetry snapshots for all active storage volumes.
    #[must_use]
    pub fn all_volume_stats(&self) -> Vec<(VolumeKey, StorageIoStats)> {
        self.scheduler.all_volume_stats()
    }
}

static NEXT_IO_TAG: AtomicU64 = AtomicU64::new(1);
static NEXT_SCHEDULE_TICKET: AtomicU64 = AtomicU64::new(1);

fn derive_volume_key(path: &Path) -> VolumeKey {
    let raw = path.to_string_lossy();
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("smb://")
        || lower.starts_with("cifs://")
        || lower.starts_with("nfs://")
        || lower.starts_with("afp://")
        || (raw.starts_with("\\\\") && !raw.starts_with("\\\\?\\") && !raw.starts_with("\\\\.\\"))
    {
        return VolumeKey::new(format!("net:{lower}"));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut cursor = Some(path);
        for _ in 0..64 {
            let Some(cand) = cursor else {
                break;
            };
            if let Ok(meta) = std::fs::metadata(cand) {
                return VolumeKey::new(format!("unix_dev:{}", meta.dev()));
            }
            cursor = cand.parent().filter(|p| !p.as_os_str().is_empty());
        }
        if let Ok(meta) = std::fs::metadata(".") {
            return VolumeKey::new(format!("unix_dev:{}", meta.dev()));
        }
    }

    #[cfg(windows)]
    {
        let mut cursor = Some(path);
        for _ in 0..64 {
            let Some(cand) = cursor else {
                break;
            };
            if let Ok(canon) = std::fs::canonicalize(cand)
                && let Some(std::path::Component::Prefix(prefix)) = canon.components().next()
            {
                return VolumeKey::new(format!(
                    "win_vol:{}",
                    prefix.as_os_str().to_string_lossy().to_ascii_lowercase()
                ));
            }
            cursor = cand.parent().filter(|p| !p.as_os_str().is_empty());
        }
        if let Some(std::path::Component::Prefix(prefix)) = path.components().next() {
            return VolumeKey::new(format!(
                "win_vol:{}",
                prefix.as_os_str().to_string_lossy().to_ascii_lowercase()
            ));
        }
    }

    VolumeKey::new("default_volume")
}

fn validate_aligned_read(file_offset: u64, dst: &[u8]) -> Result<(), HalError> {
    let align_u64 = PRISM_STORAGE_ALIGN_BYTES as u64;
    if dst.is_empty() {
        return Err(HalError::InvalidArgument(
            "Direct-IO read buffer length must be > 0".to_owned(),
        ));
    }
    if !file_offset.is_multiple_of(align_u64) {
        return Err(HalError::InvalidArgument(format!(
            "Direct-IO unaligned file_offset {file_offset} (must be multiple of {PRISM_STORAGE_ALIGN_BYTES})"
        )));
    }
    if !dst.len().is_multiple_of(PRISM_STORAGE_ALIGN_BYTES) {
        return Err(HalError::InvalidArgument(format!(
            "Direct-IO unaligned byte_len {} (must be multiple of {PRISM_STORAGE_ALIGN_BYTES})",
            dst.len()
        )));
    }
    let addr = dst.as_ptr() as usize;
    if !addr.is_multiple_of(PRISM_STORAGE_ALIGN_BYTES) {
        return Err(HalError::InvalidArgument(format!(
            "Direct-IO unaligned destination pointer 0x{addr:x} (must be {PRISM_STORAGE_ALIGN_BYTES}-byte aligned)"
        )));
    }
    Ok(())
}

fn probe_network_uri_hint(path: &Path) -> Option<StorageProbeInfo> {
    let raw = path.to_string_lossy();
    let lower = raw.to_ascii_lowercase();
    let is_unc = lower.starts_with("\\\\?\\unc\\")
        || (raw.starts_with("\\\\")
            && !raw.starts_with("\\\\?\\")
            && !raw.starts_with("\\\\.\\"));
    let is_net_uri = lower.starts_with("smb://")
        || lower.starts_with("cifs://")
        || lower.starts_with("nfs://")
        || lower.starts_with("afp://");
    if !is_unc && !is_net_uri {
        return None;
    }
    let fs_type = if lower.starts_with("nfs://") {
        "nfs"
    } else if lower.starts_with("afp://") {
        "afpfs"
    } else {
        "smbfs"
    };
    Some(StorageProbeInfo {
        tier_kind: StorageTierKind::NetworkShare,
        sector_size_bytes: 4096,
        est_seq_read_mbps: 150.0,
        supports_direct_io: false,
        supports_direct_storage: false,
        is_rotational: false,
        is_network_mount: true,
        fs_type: fs_type.to_owned(),
    })
}

fn path_to_cstring(path: &Path) -> Result<CString, HalError> {
    let s = path.to_str().ok_or_else(|| {
        HalError::InvalidArgument(format!("non-UTF-8 path: {}", path.display()))
    })?;
    CString::new(s).map_err(|_| {
        HalError::InvalidArgument(format!("path contains interior NUL byte: {}", path.display()))
    })
}

fn map_prioritized_err_to_hal(err: PrioritizedReadError) -> HalError {
    match err {
        PrioritizedReadError::Hal(e) => e,
        PrioritizedReadError::Cancelled => HalError::KernelFailed(CANCELLED_ERR_MSG.to_owned()),
        PrioritizedReadError::ReadAheadBlockedByParked => {
            HalError::KernelFailed("unexpected ReadAhead block in deferring mode".to_owned())
        }
    }
}

fn map_storage_err(op: &'static str, code: i32) -> HalError {
    match code {
        PRISM_STORAGE_ERR_CANCELLED => {
            HalError::KernelFailed(format!("{CANCELLED_ERR_MSG} ({op})"))
        }
        STORAGE_ERR_UNALIGNED => HalError::InvalidArgument(format!(
            "{op} failed: unaligned offset/length/buffer (requires {PRISM_STORAGE_ALIGN_BYTES}B alignment)"
        )),
        STORAGE_ERR_NOT_FOUND => HalError::InvalidArgument(format!("{op} failed: path or handle not found")),
        -1 => HalError::InvalidArgument(format!("{op} failed: invalid argument")),
        -4 => HalError::Unavailable(format!("{op} unsupported on current storage backend")),
        _ => HalError::KernelFailed(format!("{op} failed with storage HAL status {code}")),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use super::{
        AlignedIoBuffer, AsyncStorageEngine, DecodeFloorReport, DirectReadBatchItem, IoPriority,
        PRISM_STORAGE_ABI_VERSION, PRISM_STORAGE_ALIGN_BYTES, PrioritizedDirectReadItem,
        PrioritizedReadError, PrismDirectReadReqRaw, STORAGE_ERR_UNALIGNED, StorageTierKind,
        VolumeDispatchOutcome, VolumeIoScheduler, VolumeKey, measure_host_bandwidth_floor_gbps,
    };

    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(prefix: &str) -> Result<Self, Box<dyn std::error::Error>> {
            static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "prism_storage_test_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&dir)?;
            Ok(Self { path: dir })
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn aligned_batch_direct_io_roundtrip_and_stats_accounting()
    -> Result<(), Box<dyn std::error::Error>> {
        let engine = AsyncStorageEngine::new()?;
        let tmp = TestTempDir::new("roundtrip")?;
        let file_path = tmp.path().join("expert_blocks.prism");

        // Write 4 x 16 KiB deterministic blocks (64 KiB total).
        let block_count = 4usize;
        let total_bytes = block_count * PRISM_STORAGE_ALIGN_BYTES;
        let mut expected = vec![0u8; total_bytes];
        for (idx, b) in expected.iter_mut().enumerate() {
            *b = ((idx * 37 + (idx >> 14) * 13) & 0xFF) as u8;
        }
        {
            let mut f = std::fs::File::create(&file_path)?;
            f.write_all(&expected)?;
            f.sync_all()?;
        }

        let probe = engine.probe_path(&file_path)?;
        assert_ne!(probe.tier_kind, StorageTierKind::NetworkShare);
        assert!(!probe.is_network_mount);
        #[cfg(target_os = "macos")]
        {
            assert!(
                matches!(
                    probe.tier_kind,
                    StorageTierKind::NvmeLocal | StorageTierKind::SataSsd
                ),
                "expected local SSD/NVMe tier on macOS, got {:?}",
                probe.tier_kind
            );
            assert!(probe.supports_direct_io);
            assert!(!probe.is_rotational);
        }

        let direct_file = engine.open_direct(&file_path)?;
        assert_eq!(direct_file.file_len(), total_bytes as u64);
        assert!(!direct_file.volume_key().as_str().is_empty());

        let mut arena_buf = AlignedIoBuffer::new_blocks(block_count)?;
        assert!(arena_buf.is_16kb_aligned());
        let arena_handle = engine.register_pinned_arena(&mut arena_buf)?;
        assert_ne!(arena_handle, 0);

        // Split into 2 disjoint 16 KiB slices reading out-of-order blocks (block 3 and block 1).
        let (first_half, second_half) =
            arena_buf.as_mut_slice().split_at_mut(PRISM_STORAGE_ALIGN_BYTES * 2);
        let (slot_a, _) = first_half.split_at_mut(PRISM_STORAGE_ALIGN_BYTES);
        let (slot_b, _) = second_half.split_at_mut(PRISM_STORAGE_ALIGN_BYTES);

        let outcomes = {
            let mut batch = [
                DirectReadBatchItem {
                    file: &direct_file,
                    file_offset: (3 * PRISM_STORAGE_ALIGN_BYTES) as u64,
                    dst: slot_a,
                    user_tag: 103,
                },
                DirectReadBatchItem {
                    file: &direct_file,
                    file_offset: PRISM_STORAGE_ALIGN_BYTES as u64,
                    dst: slot_b,
                    user_tag: 101,
                },
            ];
            engine.read_batch_direct(&mut batch)?
        };
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].user_tag, 103);
        assert_eq!(outcomes[0].bytes_read, PRISM_STORAGE_ALIGN_BYTES);
        assert_eq!(outcomes[1].user_tag, 101);
        assert_eq!(outcomes[1].bytes_read, PRISM_STORAGE_ALIGN_BYTES);

        assert_eq!(
            &arena_buf.as_slice()[..PRISM_STORAGE_ALIGN_BYTES],
            &expected[3 * PRISM_STORAGE_ALIGN_BYTES..4 * PRISM_STORAGE_ALIGN_BYTES]
        );
        assert_eq!(
            &arena_buf.as_slice()[2 * PRISM_STORAGE_ALIGN_BYTES..3 * PRISM_STORAGE_ALIGN_BYTES],
            &expected[PRISM_STORAGE_ALIGN_BYTES..2 * PRISM_STORAGE_ALIGN_BYTES]
        );

        let stats = engine.stats();
        assert_eq!(stats.physical_bytes_read, (2 * PRISM_STORAGE_ALIGN_BYTES) as u64);
        assert_eq!(stats.read_ops, 2);
        assert!(stats.total_read_ns > 0);
        assert!(stats.device_time_ns > 0);
        assert!(stats.avg_bandwidth_mbps > 0.0);

        let vol_stats = engine
            .volume_stats(direct_file.volume_key())
            .ok_or("missing per-volume telemetry snapshot")?;
        assert_eq!(vol_stats.physical_bytes_read, (2 * PRISM_STORAGE_ALIGN_BYTES) as u64);
        assert_eq!(vol_stats.read_ops, 2);
        assert!(vol_stats.device_time_ns > 0);

        // Single convenience read on block 0 adds another 16 KiB to physical stats.
        let mut single_buf = AlignedIoBuffer::new_blocks(1)?;
        let n = engine.read_direct_aligned(&direct_file, 0, single_buf.as_mut_slice())?;
        assert_eq!(n, PRISM_STORAGE_ALIGN_BYTES);
        assert_eq!(single_buf.as_slice(), &expected[..PRISM_STORAGE_ALIGN_BYTES]);

        let stats_after = engine.stats();
        assert_eq!(
            stats_after.physical_bytes_read,
            (3 * PRISM_STORAGE_ALIGN_BYTES) as u64
        );
        assert_eq!(stats_after.read_ops, 3);
        Ok(())
    }

    #[test]
    fn unaligned_offset_length_and_pointer_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let engine = AsyncStorageEngine::new()?;
        let tmp = TestTempDir::new("unaligned")?;
        let file_path = tmp.path().join("align_check.bin");
        std::fs::write(&file_path, vec![0xAB_u8; PRISM_STORAGE_ALIGN_BYTES * 2])?;

        let direct_file = engine.open_direct(&file_path)?;
        let mut aligned_buf = AlignedIoBuffer::new_blocks(2)?;

        // 1. Unaligned file offset rejected by safe wrapper
        let err_off = engine.read_direct_aligned(
            &direct_file,
            512,
            &mut aligned_buf.as_mut_slice()[..PRISM_STORAGE_ALIGN_BYTES],
        );
        assert!(err_off.is_err());

        // 2. Unaligned byte length rejected by safe wrapper
        let mut short_aligned_ptr = AlignedIoBuffer::new(4096)?;
        let err_len = engine.read_direct_aligned(&direct_file, 0, short_aligned_ptr.as_mut_slice());
        assert!(err_len.is_err());

        // 3. Unaligned destination pointer rejected by safe wrapper
        let err_ptr = engine.read_direct_aligned(
            &direct_file,
            0,
            &mut aligned_buf.as_mut_slice()[512..512 + PRISM_STORAGE_ALIGN_BYTES],
        );
        assert!(err_ptr.is_err());

        // 4. Native C/Obj-C vtable itself rejects unaligned offset, length, & invalid priority directly
        let vt = engine.backend.vt()?;
        assert_eq!(vt.abi_version, PRISM_STORAGE_ABI_VERSION);
        let submit_fn = vt
            .submit_batch_read
            .ok_or("missing submit_batch_read in vtable")?;

        let bad_offset_req = PrismDirectReadReqRaw {
            file_handle: direct_file.raw_handle(),
            file_offset: 4096,
            dst_ptr: aligned_buf.as_mut_slice().as_mut_ptr().cast(),
            byte_len: PRISM_STORAGE_ALIGN_BYTES as u64,
            user_tag: 1,
            priority: IoPriority::DueParked.as_raw(),
            reserved: 0,
        };
        let rc_off = unsafe { submit_fn(&raw const bad_offset_req, 1) };
        assert_eq!(rc_off, STORAGE_ERR_UNALIGNED);

        let bad_len_req = PrismDirectReadReqRaw {
            file_handle: direct_file.raw_handle(),
            file_offset: 0,
            dst_ptr: aligned_buf.as_mut_slice().as_mut_ptr().cast(),
            byte_len: 4096,
            user_tag: 2,
            priority: IoPriority::Streamed.as_raw(),
            reserved: 0,
        };
        let rc_len = unsafe { submit_fn(&raw const bad_len_req, 1) };
        assert_eq!(rc_len, STORAGE_ERR_UNALIGNED);

        let bad_prio_req = PrismDirectReadReqRaw {
            file_handle: direct_file.raw_handle(),
            file_offset: 0,
            dst_ptr: aligned_buf.as_mut_slice().as_mut_ptr().cast(),
            byte_len: PRISM_STORAGE_ALIGN_BYTES as u64,
            user_tag: 3,
            priority: 99,
            reserved: 0,
        };
        let rc_prio = unsafe { submit_fn(&raw const bad_prio_req, 1) };
        assert_eq!(rc_prio, -1);

        assert_eq!(engine.stats().physical_bytes_read, 0);
        Ok(())
    }

    #[test]
    fn probe_path_classifies_local_and_network_paths() -> Result<(), Box<dyn std::error::Error>> {
        let engine = AsyncStorageEngine::new()?;

        let smb_probe = engine.probe_path(Path::new("smb://nas.local/models/moe.prism"))?;
        assert_eq!(smb_probe.tier_kind, StorageTierKind::NetworkShare);
        assert!(smb_probe.is_network_mount);
        assert!(!smb_probe.supports_direct_io);
        assert!(smb_probe.tier_kind.requires_offline_batch_or_nvme_sync());

        let unc_probe = engine.probe_path(Path::new(r"\\nas-server\cold-models\qwen.gguf"))?;
        assert_eq!(unc_probe.tier_kind, StorageTierKind::NetworkShare);
        assert!(unc_probe.is_network_mount);

        let tmp = TestTempDir::new("probe")?;
        let future_file = tmp.path().join("nonexistent_subdir_file.prism");
        let local_probe = engine.probe_path(&future_file)?;
        assert!(!local_probe.is_network_mount);
        #[cfg(target_os = "macos")]
        {
            assert!(
                matches!(
                    local_probe.tier_kind,
                    StorageTierKind::NvmeLocal | StorageTierKind::SataSsd
                ),
                "expected local SSD/NVMe tier on macOS, got {:?}",
                local_probe.tier_kind
            );
            assert!(local_probe.tier_kind.supports_online_expert_paging());
            assert!(!local_probe.fs_type.is_empty());
            assert!(local_probe.sector_size_bytes >= 512);
        }
        Ok(())
    }

    #[test]
    fn concurrent_batch_reads_and_eof_tail_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let engine = AsyncStorageEngine::new()?;
        let tmp = TestTempDir::new("concurrent")?;
        let file_path = tmp.path().join("concurrent_tail.prism");

        // 2 full 16 KiB blocks + 1234 trailing bytes (tests F_NOCACHE/pread EOF short-read path)
        let total_bytes = PRISM_STORAGE_ALIGN_BYTES * 2 + 1234;
        let payload: Vec<u8> = (0..total_bytes)
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();
        std::fs::write(&file_path, &payload)?;

        // Partial EOF tail read into a 16 KiB aligned buffer
        {
            let f = engine.open_direct(&file_path)?;
            let mut tail_buf = AlignedIoBuffer::new_blocks(1)?;
            let tail_offset = (PRISM_STORAGE_ALIGN_BYTES * 2) as u64;
            let got = engine.read_direct_aligned(&f, tail_offset, tail_buf.as_mut_slice())?;
            assert_eq!(got, 1234);
            assert_eq!(
                &tail_buf.as_slice()[..1234],
                &payload[PRISM_STORAGE_ALIGN_BYTES * 2..]
            );
        }

        // 4 concurrent worker threads reading overlapping file regions via shared engine
        let file_arc = std::sync::Arc::new(engine.open_direct(&file_path)?);
        let expected_arc = std::sync::Arc::new(payload);
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let eng = engine.clone();
            let f = std::sync::Arc::clone(&file_arc);
            let exp = std::sync::Arc::clone(&expected_arc);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                let mut buf = AlignedIoBuffer::new_blocks(2).map_err(|e| e.to_string())?;
                let (s0, s1) = buf.as_mut_slice().split_at_mut(PRISM_STORAGE_ALIGN_BYTES);
                let mut reqs = [
                    DirectReadBatchItem {
                        file: &f,
                        file_offset: 0,
                        dst: s0,
                        user_tag: (tid as u64) * 10 + 1,
                    },
                    DirectReadBatchItem {
                        file: &f,
                        file_offset: PRISM_STORAGE_ALIGN_BYTES as u64,
                        dst: s1,
                        user_tag: (tid as u64) * 10 + 2,
                    },
                ];
                let out = eng.read_batch_direct(&mut reqs).map_err(|e| e.to_string())?;
                if out.len() != 2
                    || out[0].bytes_read != PRISM_STORAGE_ALIGN_BYTES
                    || out[1].bytes_read != PRISM_STORAGE_ALIGN_BYTES
                {
                    return Err("unexpected concurrent read_batch_direct outcome".to_owned());
                }
                if buf.as_slice()[..PRISM_STORAGE_ALIGN_BYTES * 2]
                    != exp[..PRISM_STORAGE_ALIGN_BYTES * 2]
                {
                    return Err("concurrent read payload mismatch".to_owned());
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res.map_err(std::io::Error::other)?,
                Err(_) => return Err("worker thread panicked".into()),
            }
        }

        let stats = engine.stats();
        assert_eq!(
            stats.physical_bytes_read,
            (1234 + 4 * 2 * PRISM_STORAGE_ALIGN_BYTES) as u64
        );
        assert_eq!(stats.read_ops, 9);
        Ok(())
    }

    #[test]
    fn volume_scheduler_due_parked_strictly_preempts_streamed_and_read_ahead()
    -> Result<(), Box<dyn std::error::Error>> {
        assert!(IoPriority::DueParked > IoPriority::Streamed);
        assert!(IoPriority::Streamed > IoPriority::ReadAhead);
        assert_eq!(IoPriority::DueParked.as_raw(), 0);
        assert_eq!(IoPriority::Streamed.as_raw(), 1);
        assert_eq!(IoPriority::ReadAhead.as_raw(), 2);

        let scheduler = VolumeIoScheduler::new(1);
        let vol = VolumeKey::new("nvme_slot_0");

        // Occupy the single in-flight concurrency slot with a Streamed transfer.
        let holder = match scheduler.try_submit(&vol, IoPriority::Streamed, 100) {
            VolumeDispatchOutcome::Dispatched(lease) => lease,
            other => return Err(format!("expected immediate dispatch, got {other:?}").into()),
        };

        // Enqueue in reverse priority order: ReadAhead first, then Streamed, then DueParked.
        assert!(matches!(
            scheduler.enqueue_deferred(&vol, IoPriority::ReadAhead, 201),
            VolumeDispatchOutcome::Queued(_)
        ));
        assert!(matches!(
            scheduler.enqueue_deferred(&vol, IoPriority::Streamed, 202),
            VolumeDispatchOutcome::Queued(_)
        ));
        assert!(matches!(
            scheduler.enqueue_deferred(&vol, IoPriority::DueParked, 203),
            VolumeDispatchOutcome::Queued(_)
        ));
        assert!(matches!(
            scheduler.enqueue_deferred(&vol, IoPriority::DueParked, 204),
            VolumeDispatchOutcome::Queued(_)
        ));

        // Release holder and verify strict preemption order: DueParked(203, 204) -> Streamed(202) -> ReadAhead(201).
        holder.complete(16_384);

        let first = scheduler
            .dispatch_next(&vol)?
            .ok_or("expected DueParked 203")?;
        assert_eq!(first.priority(), IoPriority::DueParked);
        assert_eq!(first.user_tag(), 203);
        first.complete(16_384);

        let second = scheduler
            .dispatch_next(&vol)?
            .ok_or("expected DueParked 204")?;
        assert_eq!(second.priority(), IoPriority::DueParked);
        assert_eq!(second.user_tag(), 204);
        second.complete(16_384);

        let third = scheduler
            .dispatch_next(&vol)?
            .ok_or("expected Streamed 202")?;
        assert_eq!(third.priority(), IoPriority::Streamed);
        assert_eq!(third.user_tag(), 202);
        third.complete(16_384);

        let fourth = scheduler
            .dispatch_next(&vol)?
            .ok_or("expected ReadAhead 201")?;
        assert_eq!(fourth.priority(), IoPriority::ReadAhead);
        assert_eq!(fourth.user_tag(), 201);
        fourth.complete(16_384);

        assert!(scheduler.dispatch_next(&vol)?.is_none());
        Ok(())
    }

    #[test]
    fn hard_parked_gate_blocks_all_read_ahead_per_volume_and_resumes_after_due_completes()
    -> Result<(), Box<dyn std::error::Error>> {
        // Multi-slot volume (4 concurrent slots) so blocking proves the Hard Parked Gate,
        // NOT concurrency saturation.
        let scheduler = VolumeIoScheduler::new(4);
        let vol_hot = VolumeKey::new("nvme0");
        let vol_other = VolumeKey::new("nvme1");

        let due_lease = match scheduler.try_submit(&vol_hot, IoPriority::DueParked, 1) {
            VolumeDispatchOutcome::Dispatched(lease) => lease,
            other => return Err(format!("expected due_lease dispatch, got {other:?}").into()),
        };
        assert!(scheduler.is_read_ahead_blocked(&vol_hot));
        assert!(!scheduler.is_read_ahead_blocked(&vol_other));

        // 3 slots remain idle on `vol_hot`, yet new ReadAhead dispatches MUST be 100% blocked.
        for tag in 10..13 {
            let res = scheduler.try_submit(&vol_hot, IoPriority::ReadAhead, tag);
            assert!(
                matches!(res, VolumeDispatchOutcome::ReadAheadBlockedByParked),
                "expected ReadAheadBlockedByParked for tag {tag}, got {res:?}"
            );
        }

        // Deferred ReadAhead is queued and counted, and dispatch_next keeps it strictly blocked.
        let deferred = scheduler.enqueue_deferred(&vol_hot, IoPriority::ReadAhead, 20);
        assert!(matches!(deferred, VolumeDispatchOutcome::Queued(_)));
        let gated_err = scheduler.dispatch_next(&vol_hot);
        assert!(matches!(
            gated_err,
            Err(PrioritizedReadError::ReadAheadBlockedByParked)
        ));

        // Independent volume `vol_other` MUST remain completely unblocked.
        let other_ra = match scheduler.try_submit(&vol_other, IoPriority::ReadAhead, 99) {
            VolumeDispatchOutcome::Dispatched(lease) => lease,
            other => return Err(format!("expected vol_other ReadAhead dispatch, got {other:?}").into()),
        };
        other_ra.complete(16_384);

        let stats_mid = scheduler
            .volume_stats(&vol_hot)
            .ok_or("missing vol_hot stats")?;
        assert_eq!(stats_mid.read_ahead_blocked_count, 5);
        assert_eq!(scheduler.stats().read_ahead_blocked_count, 5);

        // Once DueParked completes, ReadAhead resumes immediately.
        due_lease.complete(16_384);
        assert!(!scheduler.is_read_ahead_blocked(&vol_hot));

        let resumed = scheduler
            .dispatch_next(&vol_hot)?
            .ok_or("expected deferred ReadAhead 20 to resume immediately")?;
        assert_eq!(resumed.priority(), IoPriority::ReadAhead);
        assert_eq!(resumed.user_tag(), 20);
        resumed.complete(16_384);

        let immediate = match scheduler.try_submit(&vol_hot, IoPriority::ReadAhead, 21) {
            VolumeDispatchOutcome::Dispatched(lease) => lease,
            other => return Err(format!("expected unblocked ReadAhead 21, got {other:?}").into()),
        };
        immediate.complete(16_384);

        Ok(())
    }

    #[test]
    fn three_segment_lock_free_latency_accounting_records_device_behind_ra_and_behind_due()
    -> Result<(), Box<dyn std::error::Error>> {
        let scheduler = VolumeIoScheduler::new(1);
        let vol = VolumeKey::new("nvme_telemetry");

        // 1. In-flight ReadAhead occupies device for ~5 ms while DueParked arrives and waits behind it.
        let ra_lease = match scheduler.try_submit(&vol, IoPriority::ReadAhead, 1) {
            VolumeDispatchOutcome::Dispatched(lease) => lease,
            other => return Err(format!("expected initial ReadAhead dispatch, got {other:?}").into()),
        };

        std::thread::sleep(Duration::from_millis(2));
        assert!(matches!(
            scheduler.enqueue_deferred(&vol, IoPriority::DueParked, 2),
            VolumeDispatchOutcome::Queued(_)
        ));
        assert!(matches!(
            scheduler.enqueue_deferred(&vol, IoPriority::DueParked, 3),
            VolumeDispatchOutcome::Queued(_)
        ));
        std::thread::sleep(Duration::from_millis(4));

        // Finish ReadAhead -> records device_time_ns.
        ra_lease.complete(16_384);

        // Dispatch first DueParked -> waited behind ReadAhead (`behind_read_ahead_ns > 0`).
        let due_1 = scheduler
            .dispatch_next(&vol)?
            .ok_or("expected DueParked 2")?;
        let mid_stats = scheduler
            .volume_stats(&vol)
            .ok_or("missing volume stats after due_1 dispatch")?;
        assert!(
            mid_stats.behind_read_ahead_ns > 0,
            "expected behind_read_ahead_ns > 0, got {}",
            mid_stats.behind_read_ahead_ns
        );
        assert!(mid_stats.device_time_ns > 0);

        // Hold DueParked 2 on device for ~5 ms while DueParked 3 waits behind it.
        std::thread::sleep(Duration::from_millis(5));
        due_1.complete(16_384);

        let due_2 = scheduler
            .dispatch_next(&vol)?
            .ok_or("expected DueParked 3")?;
        due_2.complete(16_384);

        let final_vol = scheduler
            .volume_stats(&vol)
            .ok_or("missing final volume telemetry")?;
        let final_global = scheduler.stats();

        assert_eq!(final_vol.read_ops, 3);
        assert_eq!(final_vol.physical_bytes_read, 3 * 16_384);
        assert!(final_vol.device_time_ns >= 5_000_000);
        assert!(final_vol.behind_read_ahead_ns > 0);
        assert!(final_vol.behind_due_ns > 0);
        assert_eq!(final_global.device_time_ns, final_vol.device_time_ns);
        assert_eq!(
            final_global.behind_read_ahead_ns,
            final_vol.behind_read_ahead_ns
        );
        assert_eq!(final_global.behind_due_ns, final_vol.behind_due_ns);

        // Also verify real AsyncStorageEngine end-to-end mixed-priority batch & non-blocking gate.
        let engine = AsyncStorageEngine::with_max_in_flight(1)?;
        let tmp = TestTempDir::new("prioritized_io")?;
        let file_path = tmp.path().join("prioritized.prism");
        let payload = vec![0x5C_u8; PRISM_STORAGE_ALIGN_BYTES * 3];
        std::fs::write(&file_path, &payload)?;
        let file = engine.open_direct(&file_path)?;

        let mut buf = AlignedIoBuffer::new_blocks(3)?;
        let (s0, rest) = buf.as_mut_slice().split_at_mut(PRISM_STORAGE_ALIGN_BYTES);
        let (s1, s2) = rest.split_at_mut(PRISM_STORAGE_ALIGN_BYTES);

        // Mixed batch with DueParked + ReadAhead must fail fast on non-blocking try_read_batch_direct_prioritized.
        let blocked = {
            let mut reqs = [
                PrioritizedDirectReadItem {
                    file: &file,
                    file_offset: 0,
                    dst: s0,
                    user_tag: 1,
                    priority: IoPriority::DueParked,
                },
                PrioritizedDirectReadItem {
                    file: &file,
                    file_offset: PRISM_STORAGE_ALIGN_BYTES as u64,
                    dst: s1,
                    user_tag: 2,
                    priority: IoPriority::ReadAhead,
                },
            ];
            engine.try_read_batch_direct_prioritized(&mut reqs)
        };
        assert!(matches!(
            blocked,
            Err(PrioritizedReadError::ReadAheadBlockedByParked)
        ));
        assert!(engine.stats().read_ahead_blocked_count >= 1);

        // Deferring prioritized batch executes DueParked -> Streamed -> ReadAhead and preserves order.
        let mut mixed_reqs = [
            PrioritizedDirectReadItem {
                file: &file,
                file_offset: (PRISM_STORAGE_ALIGN_BYTES * 2) as u64,
                dst: s2,
                user_tag: 30,
                priority: IoPriority::ReadAhead,
            },
            PrioritizedDirectReadItem {
                file: &file,
                file_offset: PRISM_STORAGE_ALIGN_BYTES as u64,
                dst: s1,
                user_tag: 20,
                priority: IoPriority::Streamed,
            },
            PrioritizedDirectReadItem {
                file: &file,
                file_offset: 0,
                dst: s0,
                user_tag: 10,
                priority: IoPriority::DueParked,
            },
        ];
        let outcomes = engine.read_batch_direct_prioritized(&mut mixed_reqs)?;
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0].user_tag, 30);
        assert_eq!(outcomes[1].user_tag, 20);
        assert_eq!(outcomes[2].user_tag, 10);
        assert_eq!(buf.as_slice(), &payload[..]);
        assert!(engine.stats().device_time_ns > 0);
        assert_eq!(engine.all_volume_stats().len(), 1);

        // Multiple same-tier items in one batch on a max_in_flight=1 engine must chunk & complete without deadlocking.
        let mut buf2 = AlignedIoBuffer::new_blocks(2)?;
        let (p0, p1) = buf2.as_mut_slice().split_at_mut(PRISM_STORAGE_ALIGN_BYTES);
        let mut same_tier_pair = [
            DirectReadBatchItem {
                file: &file,
                file_offset: 0,
                dst: p0,
                user_tag: 101,
            },
            DirectReadBatchItem {
                file: &file,
                file_offset: PRISM_STORAGE_ALIGN_BYTES as u64,
                dst: p1,
                user_tag: 102,
            },
        ];
        let pair_out = engine.read_batch_direct(&mut same_tier_pair)?;
        assert_eq!(pair_out.len(), 2);
        assert_eq!(pair_out[0].user_tag, 101);
        assert_eq!(pair_out[1].user_tag, 102);
        assert_eq!(
            buf2.as_slice(),
            &payload[..PRISM_STORAGE_ALIGN_BYTES * 2]
        );
        Ok(())
    }

    #[test]
    fn hardware_decode_floor_probe_returns_finite_positive_gbps() {
        let floor_gbps = measure_host_bandwidth_floor_gbps(64 * 1024 * 1024);
        assert!(
            floor_gbps.is_finite() && floor_gbps > 0.0,
            "expected finite positive RAM floor GB/s, got {floor_gbps}"
        );

        let report = DecodeFloorReport::new(floor_gbps * 0.5, floor_gbps);
        assert!(report.efficiency_ratio.is_finite());
        assert!((report.efficiency_ratio - 0.5).abs() < 1e-9);

        let zero_guard = DecodeFloorReport::new(25.0, 0.0);
        assert_eq!(zero_guard.efficiency_ratio, 0.0);

        let from_tok = DecodeFloorReport::from_decode_throughput(1_000_000_000, 25.0, 50.0);
        assert!((from_tok.measured_gbps - 25.0).abs() < 1e-9);
        assert!((from_tok.efficiency_ratio - 0.5).abs() < 1e-9);
    }
}
