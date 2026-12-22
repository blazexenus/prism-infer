use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use prism_hal::IoPriority;

use super::{
    ExpertKey, LoadedNvmeExpert, NvmeExpertBacking, PREFETCH_COMPLETED_CAPACITY,
    PREFETCH_QUEUE_CAPACITY, ReadMissesError,
};

/// Physical vs metadata-only breakdown returned by [`super::TieredExpertPool::apply_memory_pressure_ratio_detailed`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TieredPressureShrinkOutcome {
    pub physical_ram_freed_bytes: usize,
    pub logical_vram_evicted_bytes: usize,
    pub prefetch_buffers_dropped_bytes: usize,
}

pub(super) struct PrefetchBatchReq {
    pub(super) epoch: u64,
    pub(super) backing: Arc<NvmeExpertBacking>,
    pub(super) keys: Vec<ExpertKey>,
    pub(super) expected_bytes: usize,
    pub(super) is_speculative: bool,
    pub(super) cancel_flag: Arc<AtomicBool>,
}

pub(super) struct PrefetchBatchDone {
    pub(super) epoch: u64,
    pub(super) keys: Vec<ExpertKey>,
    pub(super) result: Result<Vec<LoadedNvmeExpert>, ReadMissesError>,
}

#[derive(Default)]
pub(super) struct PrefetchQueueState {
    pub(super) pending_exact: VecDeque<PrefetchBatchReq>,
    pub(super) pending_speculative: VecDeque<PrefetchBatchReq>,
    pub(super) active_keys: Vec<ExpertKey>,
    pub(super) in_flight_batches: usize,
    pub(super) in_flight_bytes: usize,
    pub(super) completed: Vec<PrefetchBatchDone>,
    pub(super) completed_bytes: usize,
}

impl PrefetchQueueState {
    fn contains_in_flight_key(&self, key: ExpertKey) -> bool {
        self.active_keys.contains(&key)
            || self.pending_exact.iter().any(|req| req.keys.contains(&key))
            || self
                .pending_speculative
                .iter()
                .any(|req| req.keys.contains(&key))
    }

    fn promote_matching_speculative(&mut self, keys: &[ExpertKey]) -> bool {
        let mut promoted = false;
        let mut remaining = VecDeque::with_capacity(self.pending_speculative.len());
        while let Some(mut req) = self.pending_speculative.pop_front() {
            if req.keys.iter().any(|k| keys.contains(k)) {
                req.is_speculative = false;
                self.pending_exact.push_front(req);
                promoted = true;
            } else {
                remaining.push_back(req);
            }
        }
        self.pending_speculative = remaining;
        promoted
    }
}

pub(super) struct AsyncGgufPrefetcher {
    pub(super) state: Arc<Mutex<PrefetchQueueState>>,
    cv_worker: Arc<Condvar>,
    cv_done: Arc<Condvar>,
    cancel_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
    shutdown_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncGgufPrefetcher {
    pub(super) fn spawn() -> Option<Self> {
        let state = Arc::new(Mutex::new(PrefetchQueueState::default()));
        let cv_worker = Arc::new(Condvar::new());
        let cv_done = Arc::new(Condvar::new());
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let pause_flag = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let state_worker = Arc::clone(&state);
        let cv_worker_bg = Arc::clone(&cv_worker);
        let cv_done_bg = Arc::clone(&cv_done);
        let pause_worker = Arc::clone(&pause_flag);
        let shutdown_worker = Arc::clone(&shutdown_flag);
        let handle = std::thread::Builder::new()
            .name("prism-nvme-prefetch".to_owned())
            .spawn(move || {
                loop {
                    let req = {
                        let mut guard = state_worker
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        loop {
                            if shutdown_worker.load(Ordering::Acquire) {
                                guard.pending_exact.clear();
                                guard.pending_speculative.clear();
                                guard.active_keys.clear();
                                guard.in_flight_batches = 0;
                                guard.in_flight_bytes = 0;
                                cv_done_bg.notify_all();
                                return;
                            }
                            if let Some(next_req) = guard
                                .pending_exact
                                .pop_front()
                                .or_else(|| guard.pending_speculative.pop_front())
                            {
                                if next_req.cancel_flag.load(Ordering::Acquire)
                                    || (next_req.is_speculative
                                        && pause_worker.load(Ordering::Acquire))
                                {
                                    guard.in_flight_batches =
                                        guard.in_flight_batches.saturating_sub(1);
                                    guard.in_flight_bytes = guard
                                        .in_flight_bytes
                                        .saturating_sub(next_req.expected_bytes);
                                    if guard.completed.len() < PREFETCH_COMPLETED_CAPACITY
                                        && !next_req.cancel_flag.load(Ordering::Acquire)
                                    {
                                        guard.completed.push(PrefetchBatchDone {
                                            epoch: next_req.epoch,
                                            keys: next_req.keys,
                                            result: Err(ReadMissesError::Cancelled),
                                        });
                                    }
                                    cv_done_bg.notify_all();
                                    continue;
                                }
                                guard.active_keys = next_req.keys.clone();
                                break next_req;
                            }
                            guard = cv_worker_bg
                                .wait(guard)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                    };

                    let (io_priority, fail_fast_on_parked) = if req.is_speculative {
                        (IoPriority::ReadAhead, true)
                    } else {
                        (IoPriority::DueParked, false)
                    };
                    let result = req.backing.read_misses_direct(
                        &req.keys,
                        io_priority,
                        fail_fast_on_parked,
                        10_000,
                        Some(&req.cancel_flag),
                    );

                    let cancelled = shutdown_worker.load(Ordering::Acquire)
                        || req.cancel_flag.load(Ordering::Acquire)
                        || (req.is_speculative && pause_worker.load(Ordering::Acquire))
                        || matches!(result, Err(ReadMissesError::Cancelled));
                    if cancelled {
                        drop(result);
                        let mut guard = state_worker
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.active_keys.clear();
                        guard.in_flight_batches = guard.in_flight_batches.saturating_sub(1);
                        guard.in_flight_bytes =
                            guard.in_flight_bytes.saturating_sub(req.expected_bytes);
                        if !shutdown_worker.load(Ordering::Acquire)
                            && (!req.is_speculative
                                || guard.completed.len() < PREFETCH_COMPLETED_CAPACITY)
                        {
                            guard.completed.push(PrefetchBatchDone {
                                epoch: req.epoch,
                                keys: req.keys,
                                result: Err(ReadMissesError::Cancelled),
                            });
                        }
                        cv_done_bg.notify_all();
                        continue;
                    }

                    let actual_bytes = match &result {
                        Ok(items) => items.iter().map(|i| i.payload.buffer.as_slice().len()).sum(),
                        Err(_) => 0,
                    };
                    let mut guard = state_worker
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.active_keys.clear();
                    guard.in_flight_batches = guard.in_flight_batches.saturating_sub(1);
                    guard.in_flight_bytes =
                        guard.in_flight_bytes.saturating_sub(req.expected_bytes);
                    if !req.is_speculative || guard.completed.len() < PREFETCH_COMPLETED_CAPACITY {
                        guard.completed_bytes =
                            guard.completed_bytes.saturating_add(actual_bytes);
                        guard.completed.push(PrefetchBatchDone {
                            epoch: req.epoch,
                            keys: req.keys,
                            result,
                        });
                    } else {
                        tracing::warn!(
                            capacity = PREFETCH_COMPLETED_CAPACITY,
                            dropped_bytes = actual_bytes,
                            "dropping completed GGUF prefetch batch because completed queue reached capacity"
                        );
                    }
                    cv_done_bg.notify_all();
                }
            })
            .ok()?;
        Some(Self {
            state,
            cv_worker,
            cv_done,
            cancel_flag,
            pause_flag,
            shutdown_flag,
            worker: Some(handle),
        })
    }

    #[cfg(test)]
    pub(super) fn try_submit(
        &self,
        backing: Arc<NvmeExpertBacking>,
        keys: Vec<ExpertKey>,
        expected_bytes: usize,
    ) -> bool {
        self.try_submit_with_epoch(backing, keys, expected_bytes, 0)
    }

    pub(super) fn try_submit_with_epoch(
        &self,
        backing: Arc<NvmeExpertBacking>,
        keys: Vec<ExpertKey>,
        expected_bytes: usize,
        epoch: u64,
    ) -> bool {
        self.try_submit_with_priority(backing, keys, expected_bytes, epoch, true)
    }

    /// Submits a prefetch batch with explicit priority:
    /// `is_speculative == false` (same-layer exact miss) jumps ahead of `is_speculative == true`
    /// (cross-layer lookahead) in the worker queue.
    pub(super) fn try_submit_with_priority(
        &self,
        backing: Arc<NvmeExpertBacking>,
        keys: Vec<ExpertKey>,
        expected_bytes: usize,
        epoch: u64,
        is_speculative: bool,
    ) -> bool {
        if self.shutdown_flag.load(Ordering::Acquire) {
            return false;
        }
        if is_speculative && self.pause_flag.load(Ordering::Acquire) {
            return false;
        }
        let Ok(mut guard) = self.state.lock() else {
            return false;
        };
        if is_speculative {
            let pending_total = guard
                .pending_exact
                .len()
                .saturating_add(guard.pending_speculative.len());
            if pending_total >= PREFETCH_QUEUE_CAPACITY
                || guard.completed.len() >= PREFETCH_COMPLETED_CAPACITY
                || guard
                    .completed
                    .len()
                    .saturating_add(guard.in_flight_batches)
                    >= PREFETCH_COMPLETED_CAPACITY
            {
                return false;
            }
        } else {
            let exact_cap = PREFETCH_QUEUE_CAPACITY.saturating_mul(2);
            if guard.pending_exact.len() >= exact_cap {
                return false;
            }
        }

        let req = PrefetchBatchReq {
            epoch,
            backing,
            keys,
            expected_bytes,
            is_speculative,
            cancel_flag: Arc::clone(&self.cancel_flag),
        };
        if is_speculative {
            guard.pending_speculative.push_back(req);
        } else {
            guard.pending_exact.push_back(req);
        }
        guard.in_flight_batches = guard.in_flight_batches.saturating_add(1);
        guard.in_flight_bytes = guard.in_flight_bytes.saturating_add(expected_bytes);
        self.cv_worker.notify_one();
        true
    }

    /// Blocks via condition variable (zero sleep polling) until every key in `keys` that is
    /// currently pending or actively reading in the worker finishes, then drains completed batches.
    pub(super) fn wait_for_in_flight_matching(&self, keys: &[ExpertKey]) -> Vec<PrefetchBatchDone> {
        if keys.is_empty() {
            return self.drain_completed();
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.promote_matching_speculative(keys) {
            self.cv_worker.notify_one();
        }
        while !self.shutdown_flag.load(Ordering::Acquire)
            && keys.iter().any(|&k| guard.contains_in_flight_key(k))
        {
            guard = self
                .cv_done
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.completed_bytes = 0;
        std::mem::take(&mut guard.completed)
    }

    pub(super) fn cancel_and_purge(&self) -> usize {
        self.pause_flag.store(true, Ordering::Release);
        self.cancel_flag.store(true, Ordering::Release);
        let (dropped, dropped_bytes) = {
            let Ok(mut guard) = self.state.lock() else {
                return 0;
            };
            let dropped_exact = guard.pending_exact.len();
            let dropped_exact_bytes: usize = guard
                .pending_exact
                .drain(..)
                .map(|r| r.expected_bytes)
                .sum();
            let dropped_spec = guard.pending_speculative.len();
            let dropped_spec_bytes: usize = guard
                .pending_speculative
                .drain(..)
                .map(|r| r.expected_bytes)
                .sum();
            guard.in_flight_batches = guard
                .in_flight_batches
                .saturating_sub(dropped_exact.saturating_add(dropped_spec));
            guard.in_flight_bytes = guard
                .in_flight_bytes
                .saturating_sub(dropped_exact_bytes.saturating_add(dropped_spec_bytes));
            let bytes = guard.completed_bytes;
            guard.completed_bytes = 0;
            self.cv_done.notify_all();
            (std::mem::take(&mut guard.completed), bytes)
        };
        drop(dropped);
        dropped_bytes
    }

    pub(super) fn resume(&mut self) {
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.pause_flag.store(false, Ordering::Release);
    }

    pub(super) fn drain_completed(&self) -> Vec<PrefetchBatchDone> {
        let Ok(mut guard) = self.state.lock() else {
            return Vec::new();
        };
        guard.completed_bytes = 0;
        std::mem::take(&mut guard.completed)
    }

    pub(super) fn pending_bytes(&self) -> (usize, usize) {
        let Ok(guard) = self.state.lock() else {
            return (0, 0);
        };
        (guard.in_flight_bytes, guard.completed_bytes)
    }

    pub(super) fn completed_len(&self) -> usize {
        self.state.lock().map_or(0, |guard| guard.completed.len())
    }
}

impl Drop for AsyncGgufPrefetcher {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.pause_flag.store(true, Ordering::Release);
        self.cancel_flag.store(true, Ordering::Release);
        let dropped = self
            .state
            .lock()
            .map(|mut guard| {
                guard.pending_exact.clear();
                guard.pending_speculative.clear();
                guard.completed_bytes = 0;
                std::mem::take(&mut guard.completed)
            })
            .unwrap_or_default();
        drop(dropped);
        self.cv_worker.notify_all();
        self.cv_done.notify_all();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
