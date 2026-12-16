//! Concurrency slot accounting and immediate HTTP/SSE disconnect cancellation guards.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};

use axum::response::sse::Event;
use futures::Stream;
use prism_engine::scheduler::LpmDispatchPermit;
use tokio_stream::wrappers::ReceiverStream;

use crate::adapter::http::AppState;
use crate::domain::ConcurrencySnapshot;
use crate::infra::supervisor::ShmRequestLease;

struct RequestTrackerCounters {
    active_requests: AtomicUsize,
    open_http_streams: AtomicUsize,
    total_requests: AtomicU64,
    completed_requests: AtomicU64,
    aborted_requests: AtomicU64,
}

pub struct RequestTracker {
    counters: Arc<RequestTrackerCounters>,
    max_waiting_requests: usize,
}

impl RequestTracker {
    pub fn new(max_waiting_requests: usize) -> Self {
        Self {
            counters: Arc::new(RequestTrackerCounters {
                active_requests: AtomicUsize::new(0),
                open_http_streams: AtomicUsize::new(0),
                total_requests: AtomicU64::new(0),
                completed_requests: AtomicU64::new(0),
                aborted_requests: AtomicU64::new(0),
            }),
            max_waiting_requests,
        }
    }

    pub(crate) fn begin_request(
        &self,
        shm_lease: ShmRequestLease,
        cancel: Arc<AtomicBool>,
        permit: LpmDispatchPermit,
    ) -> (HttpCancelGuard, WorkerSlotGuard) {
        self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
        self.counters.active_requests.fetch_add(1, Ordering::AcqRel);
        self.counters.open_http_streams.fetch_add(1, Ordering::AcqRel);
        let shared = Arc::new(RequestOutcomeState {
            cancel,
            outcome_recorded: AtomicBool::new(false),
            counters: Arc::clone(&self.counters),
        });
        (
            HttpCancelGuard {
                shared: Arc::clone(&shared),
                finished: false,
            },
            WorkerSlotGuard {
                shared,
                permit,
                _shm_lease: shm_lease,
            },
        )
    }

    pub fn snapshot(&self, state: &AppState) -> ConcurrencySnapshot {
        let lpm = state.dispatcher.snapshot();
        ConcurrencySnapshot {
            max_concurrency: state.max_concurrency,
            available_permits: lpm.available_slots,
            active_requests: self.counters.active_requests.load(Ordering::Acquire),
            open_http_streams: self.counters.open_http_streams.load(Ordering::Acquire),
            queued_requests: lpm.waiting_requests,
            max_waiting_requests: self.max_waiting_requests,
            total_requests: self.counters.total_requests.load(Ordering::Acquire),
            completed_requests: self.counters.completed_requests.load(Ordering::Acquire),
            aborted_requests: self.counters.aborted_requests.load(Ordering::Acquire),
            active_decode_seqs: state.pool.total_active_decode_seqs(),
            lpm_dispatched_total: lpm.dispatched_total,
            lpm_prefix_clustered_total: lpm.prefix_clustered_dispatches,
            admission_paused: lpm.admission_paused,
            preemption_events: lpm.preemption_events,
        }
    }
}

struct RequestOutcomeState {
    cancel: Arc<AtomicBool>,
    outcome_recorded: AtomicBool,
    counters: Arc<RequestTrackerCounters>,
}

impl RequestOutcomeState {
    fn record_completed(&self) {
        if !self.outcome_recorded.swap(true, Ordering::AcqRel) {
            self.counters.completed_requests.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_aborted(&self) {
        self.cancel.store(true, Ordering::Release);
        if !self.outcome_recorded.swap(true, Ordering::AcqRel) {
            self.counters.aborted_requests.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Drops immediately on HTTP/SSE disconnect to trip cancellation in `<1ms`.
pub(crate) struct HttpCancelGuard {
    shared: Arc<RequestOutcomeState>,
    finished: bool,
}

impl HttpCancelGuard {
    pub(crate) fn mark_finished(&mut self) {
        self.finished = true;
        self.shared.record_completed();
    }
}

impl Drop for HttpCancelGuard {
    fn drop(&mut self) {
        self.shared
            .counters
            .open_http_streams
            .fetch_sub(1, Ordering::AcqRel);
        if !self.finished {
            self.shared.record_aborted();
        }
    }
}

/// Holds the LPM dispatch permit & SHM request lease until worker completion or unwind.
pub(crate) struct WorkerSlotGuard {
    shared: Arc<RequestOutcomeState>,
    permit: LpmDispatchPermit,
    _shm_lease: ShmRequestLease,
}

impl WorkerSlotGuard {
    pub(crate) fn progress(&self) -> prism_engine::scheduler::DecodeProgress {
        self.permit.progress()
    }

    pub(crate) fn cancel_flag(&self) -> &Arc<AtomicBool> {
        &self.shared.cancel
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.shared.cancel.load(Ordering::Acquire)
    }

    pub(crate) fn mark_completed(&self) {
        self.shared.record_completed();
    }

    pub(crate) fn mark_aborted(&self) {
        self.shared.record_aborted();
    }
}

impl Drop for WorkerSlotGuard {
    fn drop(&mut self) {
        if !self.shared.outcome_recorded.swap(true, Ordering::AcqRel) {
            self.shared.cancel.store(true, Ordering::Release);
            self.shared
                .counters
                .aborted_requests
                .fetch_add(1, Ordering::Relaxed);
        }
        self.shared
            .counters
            .active_requests
            .fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) struct CancellableSseStream {
    pub(crate) inner: ReceiverStream<Result<Event, Infallible>>,
    pub(crate) http_guard: HttpCancelGuard,
}

impl Stream for CancellableSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            self.http_guard.mark_finished();
        }
        poll
    }
}
