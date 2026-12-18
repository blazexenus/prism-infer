use std::any::Any;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{
    CANCEL_POLL_STEP_MS, CANCEL_REAP_BUDGET_MS, IoLease, PRISM_STORAGE_ABI_VERSION,
    PrioritizedReadError, STORAGE_OK, StorageTierKind, map_storage_err,
};
use crate::HalError;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct PrismStorageProbeInfoRaw {
    pub(super) abi_version: u32,
    pub(super) tier_kind: u32,
    pub(super) sector_size_bytes: u32,
    pub(super) supports_direct_io: u32,
    pub(super) supports_direct_storage: u32,
    pub(super) is_rotational: u32,
    pub(super) is_network_mount: u32,
    pub(super) reserved: u32,
    pub(super) est_seq_read_mbps: f64,
    pub(super) fs_type: [c_char; 32],
}

impl Default for PrismStorageProbeInfoRaw {
    fn default() -> Self {
        Self {
            abi_version: 0,
            tier_kind: StorageTierKind::Unknown.as_raw(),
            sector_size_bytes: 4096,
            supports_direct_io: 0,
            supports_direct_storage: 0,
            is_rotational: 0,
            is_network_mount: 0,
            reserved: 0,
            est_seq_read_mbps: 0.0,
            fs_type: [0; 32],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct PrismDirectReadReqRaw {
    pub(super) file_handle: u64,
    pub(super) file_offset: u64,
    pub(super) dst_ptr: *mut c_void,
    pub(super) byte_len: u64,
    pub(super) user_tag: u64,
    pub(super) priority: u32,
    pub(super) reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrismDirectReadCompletionRaw {
    pub(super) user_tag: u64,
    pub(super) bytes_read: u64,
    pub(super) status: i32,
    pub(super) reserved: u32,
}

pub(super) type OpenDirectFn = unsafe extern "C" fn(*const c_char, *mut u64) -> c_int;
pub(super) type RegisterArenaFn = unsafe extern "C" fn(*mut c_void, usize, *mut u64) -> c_int;
pub(super) type SubmitBatchReadFn = unsafe extern "C" fn(*const PrismDirectReadReqRaw, u32) -> c_int;
pub(super) type PollCompletionsFn =
    unsafe extern "C" fn(*mut PrismDirectReadCompletionRaw, u32, u32, u32, *mut u32) -> c_int;
pub(super) type CloseDirectFn = unsafe extern "C" fn(u64) -> c_int;
pub(super) type ProbeStorageTierFn =
    unsafe extern "C" fn(*const c_char, *mut PrismStorageProbeInfoRaw) -> c_int;
pub(super) type CancelBatchFn = unsafe extern "C" fn(*const u64, u32) -> i32;

#[repr(C)]
pub(super) struct PrismAsyncStorageVTableRaw {
    pub(super) abi_version: u32,
    pub(super) reserved: u32,
    pub(super) open_direct: Option<OpenDirectFn>,
    pub(super) register_pinned_arena: Option<RegisterArenaFn>,
    pub(super) submit_batch_read: Option<SubmitBatchReadFn>,
    pub(super) poll_completions: Option<PollCompletionsFn>,
    pub(super) close_direct: Option<CloseDirectFn>,
    pub(super) probe_storage_tier: Option<ProbeStorageTierFn>,
    pub(super) cancel_batch: Option<CancelBatchFn>,
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
unsafe extern "C" {
    fn prism_hal_async_storage_vtable() -> *const PrismAsyncStorageVTableRaw;
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
unsafe fn prism_hal_async_storage_vtable() -> *const PrismAsyncStorageVTableRaw {
    std::ptr::null()
}

pub(super) struct StorageBackendHandle {
    vtable: *const PrismAsyncStorageVTableRaw,
}

// SAFETY: `vtable` points to the static immutable `PrismAsyncStorageVTable` returned by
// `prism_hal_async_storage_vtable()`, and all OS backend functions are thread-safe.
unsafe impl Send for StorageBackendHandle {}
unsafe impl Sync for StorageBackendHandle {}

impl StorageBackendHandle {
    pub(super) fn get_native() -> Result<Arc<Self>, HalError> {
        let ptr = unsafe { prism_hal_async_storage_vtable() };
        let vt = unsafe { ptr.as_ref() }.ok_or_else(|| {
            HalError::Unavailable("PrismAsyncStorage backend unavailable on this OS".to_owned())
        })?;
        if vt.abi_version != PRISM_STORAGE_ABI_VERSION {
            return Err(HalError::Unavailable(format!(
                "PrismAsyncStorage ABI mismatch: expected {PRISM_STORAGE_ABI_VERSION}, got {}",
                vt.abi_version
            )));
        }
        if vt.open_direct.is_none()
            || vt.register_pinned_arena.is_none()
            || vt.submit_batch_read.is_none()
            || vt.poll_completions.is_none()
            || vt.close_direct.is_none()
            || vt.probe_storage_tier.is_none()
        {
            return Err(HalError::Unavailable(
                "PrismAsyncStorage vtable missing required function slot".to_owned(),
            ));
        }
        Ok(Arc::new(Self { vtable: ptr }))
    }

    pub(super) fn vt(&self) -> Result<&PrismAsyncStorageVTableRaw, HalError> {
        unsafe { self.vtable.as_ref() }.ok_or_else(|| {
            HalError::Unavailable("PrismAsyncStorage vtable pointer is null".to_owned())
        })
    }

    pub(super) fn close_file(&self, handle: u64) {
        if handle == 0 {
            return;
        }
        if let Ok(vt) = self.vt()
            && let Some(close_fn) = vt.close_direct
        {
            let _ = unsafe { close_fn(handle) };
        }
    }

    pub(super) fn unregister_arena(&self, mut handle: u64) {
        if handle == 0 {
            return;
        }
        if let Ok(vt) = self.vt()
            && let Some(reg_fn) = vt.register_pinned_arena
        {
            let _ = unsafe { reg_fn(std::ptr::null_mut(), 0, &raw mut handle) };
        }
    }

    pub(super) fn cancel_batch(&self, user_tags: &[u64]) -> Result<(), HalError> {
        if user_tags.is_empty() {
            return Ok(());
        }
        let Some(cancel_fn) = self.vt()?.cancel_batch else {
            return Ok(());
        };
        let count = u32::try_from(user_tags.len()).unwrap_or(u32::MAX);
        let rc = unsafe { cancel_fn(user_tags.as_ptr(), count) };
        if rc != STORAGE_OK {
            return Err(map_storage_err("cancel_batch", rc));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn from_vtable_for_test(
        vtable: *const PrismAsyncStorageVTableRaw,
    ) -> Result<Arc<Self>, HalError> {
        let vt = unsafe { vtable.as_ref() }.ok_or_else(|| {
            HalError::Unavailable("test PrismAsyncStorage vtable pointer is null".to_owned())
        })?;
        if vt.abi_version != PRISM_STORAGE_ABI_VERSION {
            return Err(HalError::Unavailable(format!(
                "test PrismAsyncStorage ABI mismatch: expected {PRISM_STORAGE_ABI_VERSION}, got {}",
                vt.abi_version
            )));
        }
        if vt.open_direct.is_none()
            || vt.register_pinned_arena.is_none()
            || vt.submit_batch_read.is_none()
            || vt.poll_completions.is_none()
            || vt.close_direct.is_none()
            || vt.probe_storage_tier.is_none()
        {
            return Err(HalError::Unavailable(
                "test PrismAsyncStorage vtable missing required function slot".to_owned(),
            ));
        }
        Ok(Arc::new(Self { vtable }))
    }
}

pub(super) struct InflightOwnershipGuard {
    // Drop `lease` before `buffer_guard` so volume scheduler slots and gates are released
    // before observers notice the buffer ownership handle dropping.
    pub(super) lease: Option<IoLease>,
    pub(super) buffer_guard: Box<dyn Any + Send>,
}

#[derive(Default)]
struct CompletionHubState {
    completed: HashMap<u64, PrismDirectReadCompletionRaw>,
    orphaned_inflight: HashMap<u64, InflightOwnershipGuard>,
    polling: bool,
    reaper_running: bool,
}

struct CompletionHubInner {
    state: Mutex<CompletionHubState>,
    cv: Condvar,
}

pub(super) struct CompletionHub {
    inner: Arc<CompletionHubInner>,
}

fn ingest_completions_locked(
    state: &mut CompletionHubState,
    items: &[PrismDirectReadCompletionRaw],
    retired_guards: &mut Vec<InflightOwnershipGuard>,
) {
    for item in items {
        if let Some(orphan) = state.orphaned_inflight.remove(&item.user_tag) {
            retired_guards.push(orphan);
        } else {
            state.completed.insert(item.user_tag, *item);
        }
    }
}

fn run_orphan_reaper(
    inner: &CompletionHubInner,
    _backend_keepalive: &Arc<StorageBackendHandle>,
    poll_fn: PollCompletionsFn,
) {
    let mut scratch = [PrismDirectReadCompletionRaw::default(); 64];
    loop {
        let mut retired = Vec::new();
        let guard = match inner.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.orphaned_inflight.is_empty() {
            let mut g = guard;
            g.reaper_running = false;
            inner.cv.notify_all();
            return;
        }
        if guard.polling {
            let (next_g, _) = match inner.cv.wait_timeout(guard, Duration::from_millis(10)) {
                Ok(res) => res,
                Err(poisoned) => poisoned.into_inner(),
            };
            drop(next_g);
            continue;
        }
        let mut g = guard;
        g.polling = true;
        drop(g);

        let mut count: u32 = 0;
        let rc = unsafe {
            poll_fn(
                scratch.as_mut_ptr(),
                scratch.len() as u32,
                1,
                20,
                &raw mut count,
            )
        };

        let mut guard = match inner.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.polling = false;
        if rc != STORAGE_OK {
            guard.reaper_running = false;
            inner.cv.notify_all();
            return;
        }
        let valid = (count as usize).min(scratch.len());
        ingest_completions_locked(&mut guard, &scratch[..valid], &mut retired);
        let done = guard.orphaned_inflight.is_empty();
        if done {
            guard.reaper_running = false;
        }
        inner.cv.notify_all();
        drop(guard);
        drop(retired);
        if done {
            return;
        }
    }
}

fn ensure_orphan_reaper_locked(
    inner: &Arc<CompletionHubInner>,
    state: &mut CompletionHubState,
    backend: &Arc<StorageBackendHandle>,
    poll_fn: PollCompletionsFn,
) {
    if state.orphaned_inflight.is_empty() || state.reaper_running {
        return;
    }
    state.reaper_running = true;
    let hub_inner = Arc::clone(inner);
    let backend_keepalive = Arc::clone(backend);
    let spawn_res = std::thread::Builder::new()
        .name("prism-io-orphan-reaper".to_owned())
        .spawn(move || {
            run_orphan_reaper(&hub_inner, &backend_keepalive, poll_fn);
        });
    if spawn_res.is_err() {
        state.reaper_running = false;
    }
}

struct EarlyExitArgs<'a> {
    backend: &'a Arc<StorageBackendHandle>,
    poll_fn: PollCompletionsFn,
    tags: &'a [u64],
    early_err: PrioritizedReadError,
    do_bounded_reap: bool,
    poll_failed: bool,
    step_ms: u32,
    owned_guards: Option<&'a mut HashMap<u64, InflightOwnershipGuard>>,
}

impl CompletionHub {
    pub(super) fn new() -> Self {
        Self {
            inner: Arc::new(CompletionHubInner {
                state: Mutex::new(CompletionHubState::default()),
                cv: Condvar::new(),
            }),
        }
    }

    pub(super) fn global() -> &'static Self {
        static HUB: OnceLock<CompletionHub> = OnceLock::new();
        HUB.get_or_init(Self::new)
    }

    pub(super) fn notify_all(&self) {
        self.inner.cv.notify_all();
    }

    #[cfg(test)]
    pub(super) fn is_tag_orphaned(&self, tag: u64) -> bool {
        self.inner
            .state
            .lock()
            .is_ok_and(|g| g.orphaned_inflight.contains_key(&tag))
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, CompletionHubState>, HalError> {
        self.inner
            .state
            .lock()
            .map_err(|_| HalError::KernelFailed("storage completion lock poisoned".to_owned()))
    }

    fn poll_and_ingest<'a>(
        &'a self,
        mut guard: MutexGuard<'a, CompletionHubState>,
        poll_fn: PollCompletionsFn,
        step_ms: u32,
        scratch: &mut [PrismDirectReadCompletionRaw; 64],
    ) -> Result<MutexGuard<'a, CompletionHubState>, HalError> {
        if guard.polling {
            let (next_guard, _) = self
                .inner
                .cv
                .wait_timeout(guard, Duration::from_millis(u64::from(step_ms)))
                .map_err(|_| {
                    HalError::KernelFailed("storage completion condvar poisoned".to_owned())
                })?;
            return Ok(next_guard);
        }

        guard.polling = true;
        drop(guard);

        let mut count: u32 = 0;
        let rc = unsafe {
            poll_fn(
                scratch.as_mut_ptr(),
                scratch.len() as u32,
                1,
                step_ms,
                &raw mut count,
            )
        };

        let mut guard = self.lock_state()?;
        guard.polling = false;
        if rc != STORAGE_OK {
            self.inner.cv.notify_all();
            return Err(map_storage_err("poll_completions", rc));
        }

        let valid = (count as usize).min(scratch.len());
        let mut retired = Vec::new();
        ingest_completions_locked(&mut guard, &scratch[..valid], &mut retired);
        self.inner.cv.notify_all();
        if !retired.is_empty() {
            drop(guard);
            drop(retired);
            guard = self.lock_state()?;
        }
        Ok(guard)
    }

    fn reap_bounded_for_cancel(
        &self,
        poll_fn: PollCompletionsFn,
        tags: &[u64],
        budget: Duration,
    ) {
        let deadline = Instant::now() + budget;
        let mut scratch = [PrismDirectReadCompletionRaw::default(); 64];
        let Ok(mut guard) = self.lock_state() else {
            return;
        };
        loop {
            let now = Instant::now();
            if tags.iter().all(|t| guard.completed.contains_key(t)) || now >= deadline {
                return;
            }
            let remain_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, 2) as u32;
            guard = match self.poll_and_ingest(guard, poll_fn, remain_ms, &mut scratch) {
                Ok(g) => g,
                Err(_) => return,
            };
        }
    }

    fn reap_until_all_landed(
        &self,
        poll_fn: PollCompletionsFn,
        tags: &[u64],
        step_ms: u32,
    ) -> Result<(), HalError> {
        let mut scratch = [PrismDirectReadCompletionRaw::default(); 64];
        let mut guard = self.lock_state()?;
        loop {
            if tags.iter().all(|t| guard.completed.contains_key(t)) {
                for t in tags {
                    let _ = guard.completed.remove(t);
                }
                self.inner.cv.notify_all();
                return Ok(());
            }
            guard = self.poll_and_ingest(guard, poll_fn, step_ms, &mut scratch)?;
        }
    }

    fn handle_early_exit(&self, mut args: EarlyExitArgs<'_>) -> PrioritizedReadError {
        let EarlyExitArgs {
            backend,
            poll_fn,
            tags,
            early_err,
            do_bounded_reap,
            poll_failed,
            step_ms,
            ref mut owned_guards,
        } = args;
        let guard = match self.lock_state() {
            Ok(g) => g,
            Err(e) => return PrioritizedReadError::Hal(e),
        };
        let pending: Vec<u64> = tags
            .iter()
            .copied()
            .filter(|t| !guard.completed.contains_key(t))
            .collect();
        let can_orphan_all = owned_guards
            .as_ref()
            .is_some_and(|map| pending.iter().all(|t| map.contains_key(t)));
        drop(guard);

        if !pending.is_empty() {
            let _ = backend.cancel_batch(&pending);
        }

        if can_orphan_all {
            if do_bounded_reap && !poll_failed && !pending.is_empty() {
                self.reap_bounded_for_cancel(
                    poll_fn,
                    tags,
                    Duration::from_millis(CANCEL_REAP_BUDGET_MS),
                );
            }
            let Ok(mut guard) = self.lock_state() else {
                return early_err;
            };
            let mut completed_guards = Vec::new();
            for &t in tags {
                if guard.completed.remove(&t).is_some() {
                    if let Some(g) = owned_guards.as_mut().and_then(|m| m.remove(&t)) {
                        completed_guards.push(g);
                    }
                } else if let Some(g) = owned_guards.as_mut().and_then(|m| m.remove(&t)) {
                    guard.orphaned_inflight.insert(t, g);
                }
            }
            ensure_orphan_reaper_locked(&self.inner, &mut guard, backend, poll_fn);
            self.inner.cv.notify_all();
            drop(guard);
            drop(completed_guards);
            return early_err;
        }

        if poll_failed {
            if let Ok(mut guard) = self.lock_state() {
                for t in tags {
                    let _ = guard.completed.remove(t);
                }
                self.inner.cv.notify_all();
            }
            return early_err;
        }

        if let Err(poll_err) = self.reap_until_all_landed(poll_fn, tags, step_ms) {
            return PrioritizedReadError::Hal(poll_err);
        }
        early_err
    }

    pub(super) fn await_tags_cancellable(
        &self,
        backend: &Arc<StorageBackendHandle>,
        tags: &[u64],
        timeout_ms: u32,
        cancel: Option<&AtomicBool>,
        ra_guard: Option<(&AtomicU64, u64, &AtomicBool)>,
        mut owned_guards: Option<&mut HashMap<u64, InflightOwnershipGuard>>,
    ) -> Result<Vec<PrismDirectReadCompletionRaw>, PrioritizedReadError> {
        if tags.is_empty() {
            return Ok(Vec::new());
        }
        let poll_fn = backend.vt()?.poll_completions.ok_or_else(|| {
            HalError::Unavailable("PrismAsyncStorage poll_completions missing".to_owned())
        })?;
        let is_cancelled = || {
            cancel.is_some_and(|c| c.load(Ordering::Acquire))
                || ra_guard.is_some_and(|(gen_ref, expected_gen, paused_ref)| {
                    gen_ref.load(Ordering::Acquire) != expected_gen
                        || paused_ref.load(Ordering::Acquire)
                })
        };
        let poll_step_ms = if cancel.is_some() || ra_guard.is_some() {
            CANCEL_POLL_STEP_MS
        } else {
            50
        };
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        let mut scratch = [PrismDirectReadCompletionRaw::default(); 64];

        let mut guard = self.lock_state()?;

        loop {
            if is_cancelled() {
                drop(guard);
                return Err(self.handle_early_exit(EarlyExitArgs {
                    backend,
                    poll_fn,
                    tags,
                    early_err: PrioritizedReadError::Cancelled,
                    do_bounded_reap: true,
                    poll_failed: false,
                    step_ms: poll_step_ms,
                    owned_guards: owned_guards.as_deref_mut(),
                }));
            }

            if tags.iter().all(|t| guard.completed.contains_key(t)) {
                let mut out = Vec::with_capacity(tags.len());
                for t in tags {
                    if let Some(c) = guard.completed.remove(t) {
                        out.push(c);
                    }
                }
                return Ok(out);
            }

            let now = Instant::now();
            if now >= deadline {
                drop(guard);
                return Err(self.handle_early_exit(EarlyExitArgs {
                    backend,
                    poll_fn,
                    tags,
                    early_err: PrioritizedReadError::Hal(HalError::KernelFailed(
                        "async direct-IO poll timed out awaiting completions".to_owned(),
                    )),
                    do_bounded_reap: false,
                    poll_failed: false,
                    step_ms: poll_step_ms,
                    owned_guards: owned_guards.as_deref_mut(),
                }));
            }

            let remain = deadline.saturating_duration_since(now);
            let wait_step = remain
                .min(Duration::from_millis(u64::from(poll_step_ms)))
                .as_millis()
                .clamp(1, u128::from(poll_step_ms)) as u32;

            guard = match self.poll_and_ingest(guard, poll_fn, wait_step, &mut scratch) {
                Ok(g) => g,
                Err(poll_err) => {
                    return Err(self.handle_early_exit(EarlyExitArgs {
                        backend,
                        poll_fn,
                        tags,
                        early_err: PrioritizedReadError::Hal(poll_err),
                        do_bounded_reap: false,
                        poll_failed: true,
                        step_ms: poll_step_ms,
                        owned_guards: owned_guards.as_deref_mut(),
                    }));
                }
            };
        }
    }
}
