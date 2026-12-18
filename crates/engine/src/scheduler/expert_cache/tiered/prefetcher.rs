use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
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
    pub(super) cancel_flag: Arc<AtomicBool>,
}

pub(super) struct PrefetchBatchDone {
    pub(super) epoch: u64,
    pub(super) keys: Vec<ExpertKey>,
    pub(super) result: Result<Vec<LoadedNvmeExpert>, ReadMissesError>,
}

#[derive(Default)]
pub(super) struct PrefetchQueueState {
    pub(super) in_flight_batches: usize,
    pub(super) in_flight_bytes: usize,
    pub(super) completed: Vec<PrefetchBatchDone>,
    pub(super) completed_bytes: usize,
}

pub(super) struct AsyncGgufPrefetcher {
    req_tx: Option<SyncSender<PrefetchBatchReq>>,
    pub(super) state: Arc<Mutex<PrefetchQueueState>>,
    cancel_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
    shutdown_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncGgufPrefetcher {
    pub(super) fn spawn() -> Option<Self> {
        let (req_tx, req_rx) = mpsc::sync_channel::<PrefetchBatchReq>(PREFETCH_QUEUE_CAPACITY);
        let state = Arc::new(Mutex::new(PrefetchQueueState::default()));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let pause_flag = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let state_worker = Arc::clone(&state);
        let pause_worker = Arc::clone(&pause_flag);
        let shutdown_worker = Arc::clone(&shutdown_flag);
        let handle = std::thread::Builder::new()
            .name("prism-nvme-prefetch".to_owned())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    if shutdown_worker.load(Ordering::Acquire) {
                        if let Ok(mut guard) = state_worker.lock() {
                            guard.in_flight_batches = guard.in_flight_batches.saturating_sub(1);
                            guard.in_flight_bytes =
                                guard.in_flight_bytes.saturating_sub(req.expected_bytes);
                        }
                        break;
                    }
                    if req.cancel_flag.load(Ordering::Acquire) || pause_worker.load(Ordering::Acquire) {
                        if let Ok(mut guard) = state_worker.lock() {
                            guard.in_flight_batches = guard.in_flight_batches.saturating_sub(1);
                            guard.in_flight_bytes =
                                guard.in_flight_bytes.saturating_sub(req.expected_bytes);
                            if guard.completed.len() < PREFETCH_COMPLETED_CAPACITY
                                && !req.cancel_flag.load(Ordering::Acquire)
                            {
                                guard.completed.push(PrefetchBatchDone {
                                    epoch: req.epoch,
                                    keys: req.keys,
                                    result: Err(ReadMissesError::Cancelled),
                                });
                            }
                        }
                        continue;
                    }
                    let result = req.backing.read_misses_direct(
                        &req.keys,
                        IoPriority::ReadAhead,
                        true,
                        10_000,
                        Some(&req.cancel_flag),
                    );
                    if shutdown_worker.load(Ordering::Acquire)
                        || req.cancel_flag.load(Ordering::Acquire)
                        || pause_worker.load(Ordering::Acquire)
                        || matches!(result, Err(ReadMissesError::Cancelled))
                    {
                        drop(result);
                        if let Ok(mut guard) = state_worker.lock() {
                            guard.in_flight_batches = guard.in_flight_batches.saturating_sub(1);
                            guard.in_flight_bytes =
                                guard.in_flight_bytes.saturating_sub(req.expected_bytes);
                            if !shutdown_worker.load(Ordering::Acquire)
                                && guard.completed.len() < PREFETCH_COMPLETED_CAPACITY
                            {
                                guard.completed.push(PrefetchBatchDone {
                                    epoch: req.epoch,
                                    keys: req.keys,
                                    result: Err(ReadMissesError::Cancelled),
                                });
                            }
                        }
                        continue;
                    }
                    let actual_bytes = match &result {
                        Ok(items) => items.iter().map(|i| i.payload.buffer.as_slice().len()).sum(),
                        Err(_) => 0,
                    };
                    if let Ok(mut guard) = state_worker.lock() {
                        guard.in_flight_batches = guard.in_flight_batches.saturating_sub(1);
                        guard.in_flight_bytes =
                            guard.in_flight_bytes.saturating_sub(req.expected_bytes);
                        if guard.completed.len() < PREFETCH_COMPLETED_CAPACITY {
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
                    }
                }
            })
            .ok()?;
        Some(Self {
            req_tx: Some(req_tx),
            state,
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
        if self.pause_flag.load(Ordering::Acquire) || self.shutdown_flag.load(Ordering::Acquire) {
            return false;
        }
        let Some(tx) = &self.req_tx else {
            return false;
        };
        let Ok(mut guard) = self.state.lock() else {
            return false;
        };
        if guard.completed.len() >= PREFETCH_COMPLETED_CAPACITY
            || guard
                .completed
                .len()
                .saturating_add(guard.in_flight_batches)
                >= PREFETCH_COMPLETED_CAPACITY
        {
            return false;
        }
        match tx.try_send(PrefetchBatchReq {
            epoch,
            backing,
            keys,
            expected_bytes,
            cancel_flag: Arc::clone(&self.cancel_flag),
        }) {
            Ok(()) => {
                guard.in_flight_batches = guard.in_flight_batches.saturating_add(1);
                guard.in_flight_bytes = guard.in_flight_bytes.saturating_add(expected_bytes);
                true
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
        }
    }

    pub(super) fn cancel_and_purge(&self) -> usize {
        self.pause_flag.store(true, Ordering::Release);
        self.cancel_flag.store(true, Ordering::Release);
        let (dropped, dropped_bytes) = {
            let Ok(mut guard) = self.state.lock() else {
                return 0;
            };
            let bytes = guard.completed_bytes;
            guard.completed_bytes = 0;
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
                guard.completed_bytes = 0;
                std::mem::take(&mut guard.completed)
            })
            .unwrap_or_default();
        drop(dropped);
        self.req_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
