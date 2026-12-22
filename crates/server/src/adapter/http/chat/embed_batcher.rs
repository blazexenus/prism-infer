//! Lightweight zero-wait opportunistic micro-batcher for `/v1/embeddings`.
//!
//! Coalesces concurrent embedding HTTP requests targeting the same `(model_id, no_disk_cache)`
//! into unified GPU `embed_batch_with_policy` calls without adding artificial delay to `c=1`
//! requests:
//! - When traffic is sequential (`last_batch_reqs <= 1`), the first item dispatches immediately
//!   (`0.0 ms` wait). While it executes on the GPU, any concurrent arrivals naturally queue in
//!   the channel and are drained together via `try_recv()` the instant the GPU completes.
//! - When recent traffic was concurrent (`last_batch_reqs > 1`), a sub-millisecond adaptive
//!   coalesce window (with early flush at `>= 8` texts or `>= 4096` chars) allows all in-flight
//!   workers to merge into a single GPU batch.
//! - On any batch-level error, automatically falls back to per-request execution so one invalid
//!   or over-length input never fails healthy peer requests.
//! - Idle lane workers exit cleanly without holding strong references to model weights.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use prism_engine::error::InferError;
use prism_engine::runtime::pool::ModelPool;
use prism_hal::HalError;
use tokio::sync::{mpsc, oneshot};

use super::retrieval::RetrievalEngine;

const DEFAULT_MAX_BATCH_TEXTS: usize = 32;
const DEFAULT_MAX_BATCH_CHARS: usize = 32_768;
const DEFAULT_EARLY_FLUSH_TEXTS: usize = 8;
const DEFAULT_EARLY_FLUSH_CHARS: usize = 4_096;
const DEFAULT_COALESCE_WINDOW: Duration = Duration::from_micros(800);
const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_LANE_QUEUE_CAPACITY: usize = 256;

type EmbedBatchOutput = Vec<(Vec<f32>, usize)>;
type EmbedBatchResult = Result<EmbedBatchOutput, InferError>;

/// Batch execution backend abstraction (production `RetrievalEngine` or test stub).
pub(crate) trait EmbedBatchExecutor: Send + Sync + 'static {
    fn execute_batch(&self, texts: &[String], no_disk_cache: bool) -> EmbedBatchResult;

    fn as_any(&self) -> &dyn Any;

    fn same_instance(&self, _other: &dyn EmbedBatchExecutor) -> bool {
        false
    }
}

struct RetrievalBatchExecutor {
    engine: RetrievalEngine,
    pool: Arc<ModelPool>,
}

impl EmbedBatchExecutor for RetrievalBatchExecutor {
    fn execute_batch(&self, texts: &[String], no_disk_cache: bool) -> EmbedBatchResult {
        self.engine
            .embed_batch_with_policy(&self.pool, texts, no_disk_cache)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn same_instance(&self, other: &dyn EmbedBatchExecutor) -> bool {
        let Some(rhs) = other.as_any().downcast_ref::<Self>() else {
            return false;
        };
        match (&self.engine, &rhs.engine) {
            (RetrievalEngine::Causal(a), RetrievalEngine::Causal(b)) => Arc::ptr_eq(a, b),
            (RetrievalEngine::Encoder(a), RetrievalEngine::Encoder(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EmbedMicroBatcherConfig {
    pub(crate) max_batch_texts: usize,
    pub(crate) max_batch_chars: usize,
    pub(crate) early_flush_texts: usize,
    pub(crate) early_flush_chars: usize,
    pub(crate) coalesce_window: Duration,
    pub(crate) idle_timeout: Duration,
    pub(crate) lane_queue_capacity: usize,
}

impl Default for EmbedMicroBatcherConfig {
    fn default() -> Self {
        Self {
            max_batch_texts: DEFAULT_MAX_BATCH_TEXTS,
            max_batch_chars: DEFAULT_MAX_BATCH_CHARS,
            early_flush_texts: DEFAULT_EARLY_FLUSH_TEXTS,
            early_flush_chars: DEFAULT_EARLY_FLUSH_CHARS,
            coalesce_window: DEFAULT_COALESCE_WINDOW,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            lane_queue_capacity: DEFAULT_LANE_QUEUE_CAPACITY,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BatchKey {
    model_id: String,
    no_disk_cache: bool,
    executor_id: usize,
}

struct QueuedEmbed {
    texts: Vec<String>,
    char_len: usize,
    executor: Arc<dyn EmbedBatchExecutor>,
    cancel: Arc<AtomicBool>,
    reply_tx: oneshot::Sender<EmbedBatchResult>,
}

impl QueuedEmbed {
    fn is_cancelled(&self) -> bool {
        self.reply_tx.is_closed() || self.cancel.load(Ordering::Acquire)
    }
}

struct LaneHandle {
    id: u64,
    tx: mpsc::Sender<QueuedEmbed>,
}

#[derive(Clone, Copy)]
enum BatchInstant {
    Real(tokio::time::Instant),
    #[cfg(test)]
    Fake(Duration),
}

#[cfg(test)]
struct FakeClock {
    now_nanos: AtomicU64,
    batches_finished: std::sync::atomic::AtomicUsize,
    idle_after_batch: std::sync::atomic::AtomicUsize,
    changed: tokio::sync::Notify,
    state_changed: tokio::sync::Notify,
}

#[cfg(test)]
impl FakeClock {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            now_nanos: AtomicU64::new(0),
            batches_finished: std::sync::atomic::AtomicUsize::new(0),
            idle_after_batch: std::sync::atomic::AtomicUsize::new(0),
            changed: tokio::sync::Notify::new(),
            state_changed: tokio::sync::Notify::new(),
        })
    }

    fn now(&self) -> Duration {
        Duration::from_nanos(self.now_nanos.load(Ordering::Acquire))
    }

    fn advance(&self, delta: Duration) {
        let add = u64::try_from(delta.as_nanos()).unwrap_or(u64::MAX);
        self.now_nanos.fetch_add(add, Ordering::AcqRel);
        self.changed.notify_waiters();
    }

    fn mark_batch_finished(&self) {
        self.batches_finished.fetch_add(1, Ordering::AcqRel);
    }

    fn mark_wait_entered(&self) {
        let finished = self.batches_finished.load(Ordering::Acquire);
        self.idle_after_batch.store(finished, Ordering::Release);
        self.state_changed.notify_waiters();
    }

    async fn wait_idle_after_batch(&self, expected_batches: usize) {
        loop {
            let notified = self.state_changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.idle_after_batch.load(Ordering::Acquire) >= expected_batches {
                return;
            }
            notified.await;
        }
    }
}

#[derive(Clone)]
enum BatchClock {
    Real,
    #[cfg(test)]
    Fake(Arc<FakeClock>),
}

impl BatchClock {
    fn now(&self) -> BatchInstant {
        match self {
            Self::Real => BatchInstant::Real(tokio::time::Instant::now()),
            #[cfg(test)]
            Self::Fake(fc) => BatchInstant::Fake(fc.now()),
        }
    }

    fn elapsed(&self, since: BatchInstant) -> Duration {
        match (self, since) {
            (Self::Real, BatchInstant::Real(t0)) => {
                tokio::time::Instant::now().saturating_duration_since(t0)
            }
            #[cfg(test)]
            (Self::Fake(fc), BatchInstant::Fake(t0)) => fc.now().saturating_sub(t0),
            #[cfg(test)]
            _ => Duration::ZERO,
        }
    }

    fn add_duration(base: BatchInstant, delta: Duration) -> BatchInstant {
        match base {
            BatchInstant::Real(t) => BatchInstant::Real(t + delta),
            #[cfg(test)]
            BatchInstant::Fake(d) => BatchInstant::Fake(d.saturating_add(delta)),
        }
    }

    fn mark_batch_finished(&self) {
        #[cfg(test)]
        if let Self::Fake(fc) = self {
            fc.mark_batch_finished();
        }
    }

    async fn recv_until(
        &self,
        rx: &mut mpsc::Receiver<QueuedEmbed>,
        deadline: BatchInstant,
    ) -> Result<Option<QueuedEmbed>, ()> {
        match (self, deadline) {
            (Self::Real, BatchInstant::Real(dl)) => {
                tokio::time::timeout_at(dl, rx.recv()).await.map_err(|_| ())
            }
            #[cfg(test)]
            (Self::Fake(fc), BatchInstant::Fake(dl)) => loop {
                let notified = fc.changed.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if fc.now() >= dl {
                    return Err(());
                }
                fc.mark_wait_entered();
                tokio::select! {
                    biased;
                    msg = rx.recv() => return Ok(msg),
                    () = &mut notified => {}
                }
            },
            #[cfg(test)]
            _ => Ok(rx.recv().await),
        }
    }
}

struct EmbedMicroBatcherInner {
    lanes: Arc<Mutex<HashMap<BatchKey, LaneHandle>>>,
    next_lane_id: AtomicU64,
    cfg: EmbedMicroBatcherConfig,
    clock: BatchClock,
}

/// Shared `/v1/embeddings` dynamic micro-batcher mounted on `AppState`.
#[derive(Clone)]
pub(crate) struct EmbedMicroBatcher {
    inner: Arc<EmbedMicroBatcherInner>,
}

impl Default for EmbedMicroBatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbedMicroBatcher {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_config(EmbedMicroBatcherConfig::default())
    }

    #[must_use]
    pub(crate) fn with_config(cfg: EmbedMicroBatcherConfig) -> Self {
        Self::with_config_and_clock(cfg, BatchClock::Real)
    }

    fn with_config_and_clock(cfg: EmbedMicroBatcherConfig, clock: BatchClock) -> Self {
        Self {
            inner: Arc::new(EmbedMicroBatcherInner {
                lanes: Arc::new(Mutex::new(HashMap::new())),
                next_lane_id: AtomicU64::new(1),
                cfg,
                clock,
            }),
        }
    }

    /// Submits an embedding request backed by a live `RetrievalEngine` into the per-model
    /// micro-batcher lane.
    pub(super) async fn submit_retrieval(
        &self,
        model_id: String,
        no_disk_cache: bool,
        engine: RetrievalEngine,
        pool: Arc<ModelPool>,
        texts: Vec<String>,
        cancel: Arc<AtomicBool>,
    ) -> EmbedBatchResult {
        let executor_id = retrieval_engine_identity(&engine);
        let executor: Arc<dyn EmbedBatchExecutor> = Arc::new(RetrievalBatchExecutor { engine, pool });
        self.submit_with_executor(model_id, no_disk_cache, executor_id, executor, texts, cancel)
            .await
    }

    pub(crate) async fn submit_with_executor(
        &self,
        model_id: String,
        no_disk_cache: bool,
        executor_id: usize,
        executor: Arc<dyn EmbedBatchExecutor>,
        texts: Vec<String>,
        cancel: Arc<AtomicBool>,
    ) -> EmbedBatchResult {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if cancel.load(Ordering::Acquire) {
            return Err(InferError::Cancelled);
        }

        let char_len: usize = texts.iter().map(String::len).sum();
        let (reply_tx, reply_rx) = oneshot::channel();
        let cancel_for_wait = Arc::clone(&cancel);
        let mut item = QueuedEmbed {
            texts,
            char_len,
            executor,
            cancel,
            reply_tx,
        };
        let key = BatchKey {
            model_id,
            no_disk_cache,
            executor_id,
        };

        let mut sent = false;
        for _ in 0..4u8 {
            let tx = self.get_or_spawn_lane(key.clone());
            match tx.try_send(item) {
                Ok(()) => {
                    sent = true;
                    break;
                }
                Err(mpsc::error::TrySendError::Full(_)) => {
                    return Err(InferError::TooManyRequests(
                        "embedding micro-batcher lane queue is full".to_owned(),
                    ));
                }
                Err(mpsc::error::TrySendError::Closed(returned)) => {
                    item = returned;
                }
            }
        }
        if !sent {
            return Err(InferError::Io(std::io::Error::other(
                "embedding micro-batcher lane dispatch retries exhausted",
            )));
        }

        match reply_rx.await {
            Ok(res) => res,
            Err(_) => {
                if cancel_for_wait.load(Ordering::Acquire) {
                    Err(InferError::Cancelled)
                } else {
                    Err(InferError::Io(std::io::Error::other(
                        "embedding micro-batcher worker dropped response channel",
                    )))
                }
            }
        }
    }

    fn get_or_spawn_lane(&self, key: BatchKey) -> mpsc::Sender<QueuedEmbed> {
        let mut guard = self
            .inner
            .lanes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = guard.get(&key)
            && !existing.tx.is_closed()
        {
            return existing.tx.clone();
        }

        let lane_id = self.inner.next_lane_id.fetch_add(1, Ordering::Relaxed);
        let cap = self.inner.cfg.lane_queue_capacity.max(1);
        let (tx, rx) = mpsc::channel(cap);
        guard.insert(
            key.clone(),
            LaneHandle {
                id: lane_id,
                tx: tx.clone(),
            },
        );
        drop(guard);

        let lanes = Arc::clone(&self.inner.lanes);
        let cfg = self.inner.cfg;
        let clock = self.inner.clock.clone();
        tokio::spawn(run_lane_worker(key, lane_id, rx, lanes, cfg, clock));
        tx
    }

    #[cfg(test)]
    fn active_lane_count(&self) -> usize {
        self.inner
            .lanes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    #[cfg(test)]
    fn lane_queued_count(&self, model_id: &str, no_disk_cache: bool, executor_id: usize) -> usize {
        let key = BatchKey {
            model_id: model_id.to_owned(),
            no_disk_cache,
            executor_id,
        };
        let guard = self
            .inner
            .lanes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .get(&key)
            .map_or(0, |h| h.tx.max_capacity().saturating_sub(h.tx.capacity()))
    }
}

fn retrieval_engine_identity(engine: &RetrievalEngine) -> usize {
    match engine {
        RetrievalEngine::Causal(m) => Arc::as_ptr(m) as usize,
        RetrievalEngine::Encoder(m) => Arc::as_ptr(m) as usize,
    }
}

fn drain_ready_items(
    rx: &mut mpsc::Receiver<QueuedEmbed>,
    batch: &mut Vec<QueuedEmbed>,
    batch_texts: &mut usize,
    batch_chars: &mut usize,
    pending_overflow: &mut Option<QueuedEmbed>,
    cfg: EmbedMicroBatcherConfig,
) {
    while pending_overflow.is_none()
        && *batch_texts < cfg.max_batch_texts
        && *batch_chars < cfg.max_batch_chars
    {
        match rx.try_recv() {
            Ok(item) => {
                if item.is_cancelled() {
                    continue;
                }
                if batch_texts.saturating_add(item.texts.len()) <= cfg.max_batch_texts
                    && batch_chars.saturating_add(item.char_len) <= cfg.max_batch_chars
                {
                    *batch_texts = batch_texts.saturating_add(item.texts.len());
                    *batch_chars = batch_chars.saturating_add(item.char_len);
                    batch.push(item);
                } else {
                    *pending_overflow = Some(item);
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

async fn run_lane_worker(
    key: BatchKey,
    lane_id: u64,
    mut rx: mpsc::Receiver<QueuedEmbed>,
    lanes: Arc<Mutex<HashMap<BatchKey, LaneHandle>>>,
    cfg: EmbedMicroBatcherConfig,
    clock: BatchClock,
) {
    let mut pending_overflow: Option<QueuedEmbed> = None;
    let mut last_batch_reqs: usize = 0;
    let mut last_batch_finished_at: Option<BatchInstant> = None;

    loop {
        let first = 'wait_first: loop {
            if let Some(item) = pending_overflow.take() {
                if !item.is_cancelled() {
                    break 'wait_first item;
                }
                continue;
            }
            let idle_deadline = BatchClock::add_duration(clock.now(), cfg.idle_timeout);
            match clock.recv_until(&mut rx, idle_deadline).await {
                Ok(Some(item)) => {
                    if !item.is_cancelled() {
                        break 'wait_first item;
                    }
                }
                Ok(None) => return,
                Err(()) => {
                    let mut guard = lanes.lock().unwrap_or_else(PoisonError::into_inner);
                    if guard.get(&key).is_some_and(|h| h.id == lane_id) {
                        guard.remove(&key);
                    }
                    drop(guard);
                    rx.close();
                    loop {
                        match rx.try_recv() {
                            Ok(item) if !item.is_cancelled() => break 'wait_first item,
                            Ok(_) => continue,
                            Err(_) => return,
                        }
                    }
                }
            }
        };

        if let Some(finished_at) = last_batch_finished_at {
            let stale_after = cfg.coalesce_window.saturating_mul(2);
            if clock.elapsed(finished_at) > stale_after {
                last_batch_reqs = 0;
            }
        }

        let mut batch = Vec::with_capacity(cfg.max_batch_texts.min(32));
        let mut batch_texts = first.texts.len();
        let mut batch_chars = first.char_len;
        batch.push(first);

        // Immediately pack all already-queued concurrent requests (0.0 ms wait).
        drain_ready_items(
            &mut rx,
            &mut batch,
            &mut batch_texts,
            &mut batch_chars,
            &mut pending_overflow,
            cfg,
        );

        // Adaptive sub-ms coalesce window ONLY after a recent concurrent batch (`last_batch_reqs > 1`),
        // keeping isolated `c=1` strictly at 0.0 ms added latency while packing sustained bursts.
        if last_batch_reqs > 1
            && pending_overflow.is_none()
            && batch_texts < cfg.early_flush_texts
            && batch_chars < cfg.early_flush_chars
            && !cfg.coalesce_window.is_zero()
        {
            let deadline = BatchClock::add_duration(clock.now(), cfg.coalesce_window);
            while pending_overflow.is_none()
                && batch_texts < cfg.early_flush_texts
                && batch_chars < cfg.early_flush_chars
            {
                match clock.recv_until(&mut rx, deadline).await {
                    Ok(Some(item)) => {
                        if item.is_cancelled() {
                            continue;
                        }
                        if batch_texts.saturating_add(item.texts.len()) <= cfg.max_batch_texts
                            && batch_chars.saturating_add(item.char_len) <= cfg.max_batch_chars
                        {
                            batch_texts = batch_texts.saturating_add(item.texts.len());
                            batch_chars = batch_chars.saturating_add(item.char_len);
                            batch.push(item);
                            drain_ready_items(
                                &mut rx,
                                &mut batch,
                                &mut batch_texts,
                                &mut batch_chars,
                                &mut pending_overflow,
                                cfg,
                            );
                        } else {
                            pending_overflow = Some(item);
                            break;
                        }
                    }
                    Ok(None) | Err(()) => break,
                }
            }
        }

        last_batch_reqs = batch.len();
        let no_disk_cache = key.no_disk_cache;

        let _ = tokio::task::spawn_blocking(move || {
            execute_merged_batch(batch, no_disk_cache);
        })
        .await;
        last_batch_finished_at = Some(clock.now());
        clock.mark_batch_finished();
    }
}

fn executors_match(a: &Arc<dyn EmbedBatchExecutor>, b: &Arc<dyn EmbedBatchExecutor>) -> bool {
    Arc::ptr_eq(a, b) || a.same_instance(b.as_ref())
}

fn is_deterministic_input_error(err: &InferError) -> bool {
    matches!(
        err,
        InferError::InvalidRequest(_) | InferError::ContextLengthExceeded { .. }
    )
}

fn clone_hal_error(err: &HalError) -> HalError {
    match err {
        HalError::InvalidArgument(s) => HalError::InvalidArgument(s.clone()),
        HalError::KernelFailed(s) => HalError::KernelFailed(s.clone()),
        HalError::Unavailable(s) => HalError::Unavailable(s.clone()),
        HalError::Shm(s) => HalError::Shm(s.clone()),
    }
}

fn clone_infer_error_for_fanout(err: &InferError) -> InferError {
    match err {
        InferError::Io(e) => InferError::Io(std::io::Error::new(e.kind(), e.to_string())),
        InferError::Json(e) => InferError::InvalidRequest(format!("JSON error: {e}")),
        InferError::Hal(e) => InferError::Hal(clone_hal_error(e)),
        InferError::UnsupportedArchitecture(s) => InferError::UnsupportedArchitecture(s.clone()),
        InferError::InvalidArtifact(s) => InferError::InvalidArtifact(s.clone()),
        InferError::ModelNotFound(s) => InferError::ModelNotFound(s.clone()),
        InferError::InvalidRequest(s) => InferError::InvalidRequest(s.clone()),
        InferError::ContextLengthExceeded {
            prompt_tokens,
            max_model_len,
        } => InferError::ContextLengthExceeded {
            prompt_tokens: *prompt_tokens,
            max_model_len: *max_model_len,
        },
        InferError::TooManyRequests(s) => InferError::TooManyRequests(s.clone()),
        InferError::PlacementFused(s) => InferError::PlacementFused(s.clone()),
        InferError::Cancelled => InferError::Cancelled,
    }
}

fn execute_merged_batch(batch: Vec<QueuedEmbed>, no_disk_cache: bool) {
    let active: Vec<QueuedEmbed> = batch.into_iter().filter(|it| !it.is_cancelled()).collect();
    if active.is_empty() {
        return;
    }

    // Partition by live executor instance (`Arc::ptr_eq` / `same_instance`) to guarantee
    // ABA pointer reuse or colliding `executor_id` values can never cross-execute models.
    let mut groups: Vec<Vec<QueuedEmbed>> = Vec::with_capacity(1);
    for item in active {
        if let Some(group) = groups
            .iter_mut()
            .find(|g| executors_match(&g[0].executor, &item.executor))
        {
            group.push(item);
        } else {
            groups.push(vec![item]);
        }
    }

    for group in groups {
        execute_same_instance_group(group, no_disk_cache);
    }
}

fn execute_same_instance_group(active: Vec<QueuedEmbed>, no_disk_cache: bool) {
    if active.len() == 1 {
        if let Some(item) = active.into_iter().next() {
            let res = item.executor.execute_batch(&item.texts, no_disk_cache);
            let _ = item.reply_tx.send(res);
        }
        return;
    }

    let total_texts: usize = active.iter().map(|it| it.texts.len()).sum();
    let mut combined = Vec::with_capacity(total_texts);
    let mut spans = Vec::with_capacity(active.len());
    for item in &active {
        spans.push(item.texts.len());
        combined.extend(item.texts.iter().cloned());
    }

    let batch_res = active[0].executor.execute_batch(&combined, no_disk_cache);
    match batch_res {
        Ok(outputs) if outputs.len() == total_texts => {
            let mut out_iter = outputs.into_iter();
            for (item, count) in active.into_iter().zip(spans) {
                let slice: Vec<(Vec<f32>, usize)> = out_iter.by_ref().take(count).collect();
                if !item.is_cancelled() {
                    let _ = item.reply_tx.send(Ok(slice));
                }
            }
        }
        Ok(outputs) => {
            let msg = format!(
                "embedding batch output length mismatch: got {}, expected {total_texts}",
                outputs.len()
            );
            for item in active {
                if !item.is_cancelled() {
                    let _ = item
                        .reply_tx
                        .send(Err(InferError::Io(std::io::Error::other(msg.clone()))));
                }
            }
        }
        Err(err) if is_deterministic_input_error(&err) => {
            for item in active {
                if item.is_cancelled() {
                    continue;
                }
                let res = item.executor.execute_batch(&item.texts, no_disk_cache);
                let _ = item.reply_tx.send(res);
            }
        }
        Err(err) => {
            // Propagate non-input errors (GPU OOM, HAL kernel failure, device faults) directly
            // without triggering an N-times per-item retry storm.
            for item in active {
                if item.is_cancelled() {
                    continue;
                }
                let _ = item.reply_tx.send(Err(clone_infer_error_for_fanout(&err)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::time::Duration;

    use prism_engine::error::InferError;
    use prism_hal::HalError;
    use tokio::sync::Notify;

    use super::{
        BatchClock, EmbedBatchExecutor, EmbedMicroBatcher, EmbedMicroBatcherConfig, FakeClock,
    };

    struct BlockingGate {
        entered: Notify,
        released: Mutex<bool>,
        cvar: Condvar,
    }

    impl BlockingGate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                entered: Notify::new(),
                released: Mutex::new(false),
                cvar: Condvar::new(),
            })
        }

        fn wait_on_blocking_thread(&self) {
            self.entered.notify_one();
            let mut guard = self
                .released
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            while !*guard {
                guard = self
                    .cvar
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn release(&self) {
            let mut guard = self
                .released
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *guard = true;
            self.cvar.notify_all();
        }
    }

    enum MockFailureMode {
        None,
        BadToken(String),
        GpuOomOnBatch,
    }

    struct MockEmbedExecutor {
        tag: f32,
        batch_calls: AtomicUsize,
        executed_texts: Mutex<Vec<String>>,
        first_call_gate: Option<Arc<BlockingGate>>,
        failure_mode: MockFailureMode,
    }

    impl MockEmbedExecutor {
        fn new(
            first_call_gate: Option<Arc<BlockingGate>>,
            failure_mode: MockFailureMode,
        ) -> Self {
            Self::with_tag(1.0, first_call_gate, failure_mode)
        }

        fn with_tag(
            tag: f32,
            first_call_gate: Option<Arc<BlockingGate>>,
            failure_mode: MockFailureMode,
        ) -> Self {
            Self {
                tag,
                batch_calls: AtomicUsize::new(0),
                executed_texts: Mutex::new(Vec::new()),
                first_call_gate,
                failure_mode,
            }
        }

        fn calls(&self) -> usize {
            self.batch_calls.load(Ordering::Acquire)
        }

        fn seen_texts(&self) -> Vec<String> {
            self.executed_texts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }
    }

    impl EmbedBatchExecutor for MockEmbedExecutor {
        fn execute_batch(
            &self,
            texts: &[String],
            _no_disk_cache: bool,
        ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
            let call_num = self.batch_calls.fetch_add(1, Ordering::AcqRel);
            if call_num == 0
                && let Some(gate) = &self.first_call_gate
            {
                gate.wait_on_blocking_thread();
            }
            {
                let mut seen = self
                    .executed_texts
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                seen.extend(texts.iter().cloned());
            }
            match &self.failure_mode {
                MockFailureMode::None => {}
                MockFailureMode::BadToken(bad) if texts.iter().any(|t| t == bad) => {
                    return Err(InferError::ContextLengthExceeded {
                        prompt_tokens: 9999,
                        max_model_len: 512,
                    });
                }
                MockFailureMode::BadToken(_) => {}
                MockFailureMode::GpuOomOnBatch if call_num > 0 => {
                    return Err(InferError::Hal(HalError::KernelFailed(
                        "CUDA out of memory".to_owned(),
                    )));
                }
                MockFailureMode::GpuOomOnBatch => {}
            }
            Ok(texts
                .iter()
                .map(|t| (vec![t.len() as f32, self.tag], t.len().max(1)))
                .collect())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    async fn wait_until_queued(
        batcher: &EmbedMicroBatcher,
        model_id: &str,
        no_disk_cache: bool,
        exec_id: usize,
        expected: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        for _ in 0..1024 {
            if batcher.lane_queued_count(model_id, no_disk_cache, exec_id) >= expected {
                return Ok(());
            }
            tokio::task::yield_now().await;
        }
        Err(format!(
            "timed out yielding for {expected} queued items (got {})",
            batcher.lane_queued_count(model_id, no_disk_cache, exec_id)
        )
        .into())
    }

    #[tokio::test]
    async fn concurrent_8_requests_coalesce_into_exact_2_batch_calls()
    -> Result<(), Box<dyn std::error::Error>> {
        let batcher = EmbedMicroBatcher::new();
        let gate = BlockingGate::new();
        let exec = Arc::new(MockEmbedExecutor::new(
            Some(Arc::clone(&gate)),
            MockFailureMode::None,
        ));
        let exec_id = Arc::as_ptr(&exec) as usize;

        // First request enters GPU execution and pauses deterministically on `gate`.
        let b0 = batcher.clone();
        let e0: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let mut handles = Vec::with_capacity(8);
        handles.push(tokio::spawn(async move {
            b0.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e0,
                vec!["prompt-00".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        }));
        gate.entered.notified().await;

        // Queue 7 concurrent peers while batch #1 is executing.
        for i in 1..8usize {
            let b = batcher.clone();
            let e: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
            let text = format!("prompt-{i:02}");
            handles.push(tokio::spawn(async move {
                b.submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e,
                    vec![text],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
            }));
        }
        wait_until_queued(&batcher, "bge-m3", false, exec_id, 7).await?;
        gate.release();

        for (i, h) in handles.into_iter().enumerate() {
            let out = h.await??;
            assert_eq!(out.len(), 1);
            let expected = format!("prompt-{i:02}");
            assert_eq!(out[0].0[0], expected.len() as f32);
            assert_eq!(out[0].1, expected.len());
        }

        assert_eq!(
            exec.calls(),
            2,
            "1 lead + 7 queued concurrent requests must coalesce into exact 2 GPU batch calls"
        );
        Ok(())
    }

    #[tokio::test]
    async fn single_request_dispatches_with_zero_wait_and_stale_burst_resets()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = EmbedMicroBatcherConfig {
            coalesce_window: Duration::from_millis(250),
            idle_timeout: Duration::from_secs(30),
            ..EmbedMicroBatcherConfig::default()
        };
        let clock = FakeClock::new();
        let batcher = EmbedMicroBatcher::with_config_and_clock(cfg, BatchClock::Fake(Arc::clone(&clock)));
        let gate = BlockingGate::new();
        let exec = Arc::new(MockEmbedExecutor::new(
            Some(Arc::clone(&gate)),
            MockFailureMode::None,
        ));
        let exec_id = Arc::as_ptr(&exec) as usize;

        // First trigger a concurrent batch (2 items in batch #2 -> last_batch_reqs = 2).
        let b0 = batcher.clone();
        let e0: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let lead = tokio::spawn(async move {
            b0.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e0,
                vec!["lead".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });
        gate.entered.notified().await;

        let mut burst = Vec::new();
        for text in ["p1", "p2"] {
            let b = batcher.clone();
            let e: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
            let s = text.to_owned();
            burst.push(tokio::spawn(async move {
                b.submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e,
                    vec![s],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
            }));
        }
        wait_until_queued(&batcher, "bge-m3", false, exec_id, 2).await?;
        gate.release();
        assert_eq!(lead.await??.len(), 1);
        for h in burst {
            assert_eq!(h.await??.len(), 1);
        }
        assert_eq!(exec.calls(), 2);

        // Deterministically wait until the lane worker has finished both batches, recorded
        // `last_batch_finished_at` at t=0, and parked on the idle `recv_until`.
        clock.wait_idle_after_batch(2).await;

        // Advance virtual clock past 2 * coalesce_window (500ms) while staying under idle_timeout (30s).
        clock.advance(Duration::from_millis(600));

        // If stale burst had NOT been reset, the lane worker would block forever waiting on FakeClock
        // to advance by 250ms! Completing immediately with 0 virtual-clock advance proves zero wait.
        let started = clock.now();
        let exec_dyn: Arc<dyn EmbedBatchExecutor> =
            Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let out = batcher
            .submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                exec_dyn,
                vec!["hello".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await?;
        let elapsed = clock.now().saturating_sub(started);

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0[0], 5.0);
        assert_eq!(exec.calls(), 3);
        assert_eq!(
            elapsed,
            Duration::ZERO,
            "isolated c=1 after stale burst gap must bypass coalesce_window (250ms), took {elapsed:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn single_bad_item_error_is_isolated_from_peer_requests()
    -> Result<(), Box<dyn std::error::Error>> {
        let batcher = EmbedMicroBatcher::new();
        let gate = BlockingGate::new();
        let exec = Arc::new(MockEmbedExecutor::new(
            Some(Arc::clone(&gate)),
            MockFailureMode::BadToken("TOO_LONG_BAD_INPUT".to_owned()),
        ));
        let exec_id = Arc::as_ptr(&exec) as usize;

        let b0 = batcher.clone();
        let e0: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let lead = tokio::spawn(async move {
            b0.submit_with_executor(
                "bge-m3".to_owned(),
                true,
                exec_id,
                e0,
                vec!["lead-ok".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });
        gate.entered.notified().await;

        let payloads = ["good-a", "TOO_LONG_BAD_INPUT", "good-b", "good-c"];
        let mut peer_handles = Vec::with_capacity(payloads.len());
        for text in payloads {
            let b = batcher.clone();
            let e: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
            let s = text.to_owned();
            peer_handles.push(tokio::spawn(async move {
                b.submit_with_executor(
                    "bge-m3".to_owned(),
                    true,
                    exec_id,
                    e,
                    vec![s],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
            }));
        }
        wait_until_queued(&batcher, "bge-m3", true, exec_id, payloads.len()).await?;
        gate.release();

        assert_eq!(lead.await??.len(), 1);

        let mut results = Vec::with_capacity(peer_handles.len());
        for h in peer_handles {
            results.push(h.await?);
        }
        let mut iter = results.into_iter();
        assert_eq!(iter.next().transpose()?.map(|v| v.len()), Some(1));
        assert!(matches!(
            iter.next(),
            Some(Err(InferError::ContextLengthExceeded { .. }))
        ));
        assert_eq!(iter.next().transpose()?.map(|v| v.len()), Some(1));
        assert_eq!(iter.next().transpose()?.map(|v| v.len()), Some(1));
        Ok(())
    }

    #[tokio::test]
    async fn gpu_oom_error_propagates_without_per_item_retry_storm()
    -> Result<(), Box<dyn std::error::Error>> {
        let batcher = EmbedMicroBatcher::new();
        let gate = BlockingGate::new();
        let exec = Arc::new(MockEmbedExecutor::new(
            Some(Arc::clone(&gate)),
            MockFailureMode::GpuOomOnBatch,
        ));
        let exec_id = Arc::as_ptr(&exec) as usize;

        let b0 = batcher.clone();
        let e0: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let lead = tokio::spawn(async move {
            b0.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e0,
                vec!["lead-ok".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });
        gate.entered.notified().await;

        let mut peers = Vec::with_capacity(4);
        for i in 0..4usize {
            let b = batcher.clone();
            let e: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
            peers.push(tokio::spawn(async move {
                b.submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e,
                    vec![format!("oom-{i}")],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
            }));
        }
        wait_until_queued(&batcher, "bge-m3", false, exec_id, 4).await?;
        gate.release();

        assert_eq!(lead.await??.len(), 1);
        for h in peers {
            let res = h.await?;
            assert!(
                matches!(res, Err(InferError::Hal(HalError::KernelFailed(_)))),
                "expected direct HAL error propagation, got {res:?}"
            );
        }
        // Call 0 = lead, Call 1 = 4-item merged batch (OOM). Must NOT retry 4 more times!
        assert_eq!(exec.calls(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_requests_are_skipped_without_executing()
    -> Result<(), Box<dyn std::error::Error>> {
        let batcher = EmbedMicroBatcher::new();
        let gate = BlockingGate::new();
        let exec = Arc::new(MockEmbedExecutor::new(
            Some(Arc::clone(&gate)),
            MockFailureMode::None,
        ));
        let exec_id = Arc::as_ptr(&exec) as usize;

        // 1. Pre-cancelled request is rejected immediately without entering GPU batch.
        let pre_cancel = Arc::new(AtomicBool::new(true));
        let e_pre: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let pre_res = batcher
            .submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e_pre,
                vec!["never-run-pre".to_owned()],
                pre_cancel,
            )
            .await;
        assert!(matches!(pre_res, Err(InferError::Cancelled)));

        // 2. Request dropped while queued behind an active batch is skipped before GPU execution.
        let b_lead = batcher.clone();
        let e_lead: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let lead = tokio::spawn(async move {
            b_lead
                .submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e_lead,
                    vec!["active-lead".to_owned()],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
        });
        gate.entered.notified().await;

        let b_drop = batcher.clone();
        let e_drop: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let dropped_handle = tokio::spawn(async move {
            b_drop
                .submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e_drop,
                    vec!["dropped-while-queued".to_owned()],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
        });
        wait_until_queued(&batcher, "bge-m3", false, exec_id, 1).await?;
        dropped_handle.abort();
        let _ = dropped_handle.await;

        let b_tail = batcher.clone();
        let e_tail: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let tail = tokio::spawn(async move {
            b_tail
                .submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e_tail,
                    vec!["alive-tail".to_owned()],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
        });
        wait_until_queued(&batcher, "bge-m3", false, exec_id, 2).await?;
        gate.release();

        assert_eq!(lead.await??.len(), 1);
        assert_eq!(tail.await??.len(), 1);

        let seen = exec.seen_texts();
        assert!(seen.iter().any(|t| t == "active-lead"));
        assert!(seen.iter().any(|t| t == "alive-tail"));
        assert!(!seen.iter().any(|t| t == "never-run-pre"));
        assert!(!seen.iter().any(|t| t == "dropped-while-queued"));
        Ok(())
    }

    #[tokio::test]
    async fn bounded_queue_returns_backpressure_when_saturated()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = EmbedMicroBatcherConfig {
            lane_queue_capacity: 2,
            ..EmbedMicroBatcherConfig::default()
        };
        let batcher = EmbedMicroBatcher::with_config(cfg);
        let gate = BlockingGate::new();
        let exec = Arc::new(MockEmbedExecutor::new(
            Some(Arc::clone(&gate)),
            MockFailureMode::None,
        ));
        let exec_id = Arc::as_ptr(&exec) as usize;

        let b0 = batcher.clone();
        let e0: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let lead = tokio::spawn(async move {
            b0.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e0,
                vec!["lead".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });
        gate.entered.notified().await;

        let mut queued = Vec::new();
        for i in 0..2usize {
            let b = batcher.clone();
            let e: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
            queued.push(tokio::spawn(async move {
                b.submit_with_executor(
                    "bge-m3".to_owned(),
                    false,
                    exec_id,
                    e,
                    vec![format!("q-{i}")],
                    Arc::new(AtomicBool::new(false)),
                )
                .await
            }));
        }
        wait_until_queued(&batcher, "bge-m3", false, exec_id, 2).await?;

        let e_over: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let overflow_res = batcher
            .submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e_over,
                vec!["overflow".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await;
        assert!(
            matches!(overflow_res, Err(InferError::TooManyRequests(_))),
            "expected TooManyRequests backpressure when bounded lane queue is full, got {overflow_res:?}"
        );

        gate.release();
        assert_eq!(lead.await??.len(), 1);
        for h in queued {
            assert_eq!(h.await??.len(), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn distinct_executors_with_colliding_id_never_cross_execute()
    -> Result<(), Box<dyn std::error::Error>> {
        let batcher = EmbedMicroBatcher::new();
        let gate = BlockingGate::new();
        let exec_a = Arc::new(MockEmbedExecutor::with_tag(
            11.0,
            Some(Arc::clone(&gate)),
            MockFailureMode::None,
        ));
        let exec_b = Arc::new(MockEmbedExecutor::with_tag(
            22.0,
            None,
            MockFailureMode::None,
        ));
        let shared_id = 0xDEAD_BEEFusize;

        let b0 = batcher.clone();
        let ea0: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec_a) as Arc<dyn EmbedBatchExecutor>;
        let lead = tokio::spawn(async move {
            b0.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                shared_id,
                ea0,
                vec!["lead-a".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });
        gate.entered.notified().await;

        let ba = batcher.clone();
        let ea: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec_a) as Arc<dyn EmbedBatchExecutor>;
        let req_a = tokio::spawn(async move {
            ba.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                shared_id,
                ea,
                vec!["item-a".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });

        let bb = batcher.clone();
        let eb: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec_b) as Arc<dyn EmbedBatchExecutor>;
        let req_b = tokio::spawn(async move {
            bb.submit_with_executor(
                "bge-m3".to_owned(),
                false,
                shared_id,
                eb,
                vec!["item-b".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await
        });

        wait_until_queued(&batcher, "bge-m3", false, shared_id, 2).await?;
        gate.release();

        let out_lead = lead.await??;
        let out_a = req_a.await??;
        let out_b = req_b.await??;
        assert_eq!(out_lead[0].0[1], 11.0);
        assert_eq!(out_a[0].0[1], 11.0);
        assert_eq!(out_b[0].0[1], 22.0);
        assert!(exec_a.seen_texts().iter().all(|t| t != "item-b"));
        assert_eq!(exec_b.seen_texts(), vec!["item-b".to_owned()]);
        Ok(())
    }

    #[tokio::test]
    async fn idle_lane_exits_and_respawns_cleanly() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = EmbedMicroBatcherConfig {
            idle_timeout: Duration::from_millis(30),
            ..EmbedMicroBatcherConfig::default()
        };
        let clock = FakeClock::new();
        let batcher = EmbedMicroBatcher::with_config_and_clock(cfg, BatchClock::Fake(Arc::clone(&clock)));
        let exec = Arc::new(MockEmbedExecutor::new(None, MockFailureMode::None));
        let exec_id = Arc::as_ptr(&exec) as usize;

        let e1: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let out1 = batcher
            .submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e1,
                vec!["first".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await?;
        assert_eq!(out1.len(), 1);
        assert_eq!(batcher.active_lane_count(), 1);

        // Wait deterministically until the lane worker finishes batch #1 and enters idle `recv_until`.
        clock.wait_idle_after_batch(1).await;
        clock.advance(Duration::from_millis(35));
        for _ in 0..64 {
            if batcher.active_lane_count() == 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(batcher.active_lane_count(), 0);

        let e2: Arc<dyn EmbedBatchExecutor> = Arc::clone(&exec) as Arc<dyn EmbedBatchExecutor>;
        let out2 = batcher
            .submit_with_executor(
                "bge-m3".to_owned(),
                false,
                exec_id,
                e2,
                vec!["second".to_owned()],
                Arc::new(AtomicBool::new(false)),
            )
            .await?;
        assert_eq!(out2.len(), 1);
        assert_eq!(exec.calls(), 2);
        Ok(())
    }
}
