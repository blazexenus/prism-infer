//! Background worker lifecycle and cooperative cancellation for local JSONL `/v1/batches`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use prism_engine::error::InferError;
use prism_engine::runtime::pool::ModelPool;
use prism_engine::scheduler::{VegasBatchLease, VegasTtftController};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;

use super::executors::execute_batch_item;
use super::types::{BatchInputLine, BatchLineError, BatchLineResponse, BatchOutputLine};
use super::{
    ActiveCancelEntry, BatchManager, BatchWorkerMetrics, cluster, finalize_batch_file_meta,
    write_json_atomic, write_owner_sidecar,
};
use crate::app::dispatch::unix_now_secs;
use crate::domain::BatchObject;
use crate::infra::enterprise::api_keys::ApiKeyLease;

const MAX_PER_BATCH_CONCURRENCY: usize = 4;
const BACKGROUND_PAUSE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

pub(super) struct BatchJobArgs {
    pub(super) root: PathBuf,
    pub(super) batch: BatchObject,
    pub(super) input_path: PathBuf,
    pub(super) output_file_id: String,
    pub(super) error_file_id: String,
    pub(super) owner_scope: Option<String>,
    pub(super) pool: Arc<ModelPool>,
    pub(super) concurrency: Arc<Semaphore>,
    pub(super) vegas: Arc<VegasTtftController>,
    pub(super) api_key_lease: Option<ApiKeyLease>,
    pub(super) pii_redaction: bool,
    pub(super) cancel_flag: Arc<AtomicBool>,
    pub(super) cancel_notify: Arc<Notify>,
    pub(super) cancels: Arc<Mutex<HashMap<String, ActiveCancelEntry>>>,
    pub(super) worker_metrics: Arc<BatchWorkerMetrics>,
}

struct WorkerActiveGuard(Arc<BatchWorkerMetrics>);

impl WorkerActiveGuard {
    fn enter(metrics: Arc<BatchWorkerMetrics>) -> Self {
        metrics.record_worker_enter();
        Self(metrics)
    }
}

impl Drop for WorkerActiveGuard {
    fn drop(&mut self) {
        self.0.record_worker_exit();
    }
}

#[derive(Clone)]
struct ItemExecCtx {
    pool: Arc<ModelPool>,
    concurrency: Arc<Semaphore>,
    vegas: Arc<VegasTtftController>,
    cancel: Arc<AtomicBool>,
    notify: Arc<Notify>,
    metrics: Arc<BatchWorkerMetrics>,
    pii_redaction: bool,
}

enum TaskOutcome {
    Completed(String, serde_json::Value, usize),
    Failed(String, String),
    Cancelled,
    SemaphoreClosed,
}

struct BatchTaskCompletion {
    seq_idx: usize,
    line_idx: u64,
    outcome: TaskOutcome,
}

struct BatchExecutionCleanup {
    root: PathBuf,
    meta_path: PathBuf,
    output_file_id: String,
    out_path: PathBuf,
    error_file_id: String,
    err_path: PathBuf,
    owner_scope: Option<String>,
    out_writer: Option<File>,
    err_writer: Option<File>,
    api_key_lease: Option<ApiKeyLease>,
    cancels: Arc<Mutex<HashMap<String, ActiveCancelEntry>>>,
    worker_metrics: Arc<BatchWorkerMetrics>,
}

impl BatchExecutionCleanup {
    fn open_err_writer(&mut self) -> Option<&mut File> {
        if self.err_writer.is_none() {
            let _ = write_owner_sidecar(
                &BatchManager::file_owner_path(&self.root, &self.error_file_id),
                self.owner_scope.as_deref(),
            );
            self.err_writer = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.err_path)
                .ok();
        }
        self.err_writer.as_mut()
    }

    fn finish(mut self, batch: &mut BatchObject, status: &str) {
        for w in [self.out_writer.take(), self.err_writer.take()].into_iter().flatten() {
            let mut f = w;
            let _ = f.flush();
        }
        drop(self.api_key_lease.take());
        let guard = self.cancels.lock().ok();
        batch.status = status.to_owned();
        if status == "cancelled" {
            batch.cancelled_at = Some(unix_now_secs());
        } else if status == "completed" {
            batch.completed_at = Some(unix_now_secs());
            self.worker_metrics.completed_batches.fetch_add(1, Ordering::Relaxed);
        }
        if batch.request_counts.failed == 0 {
            batch.error_file_id = None;
            for p in [
                &self.err_path,
                &BatchManager::file_owner_path(&self.root, &self.error_file_id),
                &BatchManager::file_meta_path(&self.root, &self.error_file_id),
            ] {
                let _ = std::fs::remove_file(p);
            }
        } else {
            batch.error_file_id = Some(self.error_file_id.clone());
            finalize_batch_file_meta(&self.root, &self.error_file_id, &self.err_path, self.owner_scope.as_deref());
        }
        finalize_batch_file_meta(&self.root, &self.output_file_id, &self.out_path, self.owner_scope.as_deref());
        let _ = write_json_atomic(&self.meta_path, batch);
        if let Some(mut map) = guard {
            map.remove(&batch.id);
        }
    }
}

fn write_jsonl_line(writer: Option<&mut File>, rec: &BatchOutputLine) {
    if let (Some(w), Ok(line_json)) = (writer, serde_json::to_string(rec)) {
        let _ = writeln!(w, "{line_json}");
        let _ = w.flush();
    }
}

fn persist_progress_meta(
    cancels: &Mutex<HashMap<String, ActiveCancelEntry>>,
    meta_path: &Path,
    batch: &mut BatchObject,
    cancel_flag: &AtomicBool,
    target_status: &str,
) -> bool {
    let _guard = cancels.lock().ok();
    if cancel_flag.load(Ordering::Acquire) {
        if matches!(batch.status.as_str(), "validating" | "in_progress") {
            batch.status = "cancelling".to_owned();
        }
        let _ = write_json_atomic(meta_path, batch);
        return false;
    }
    batch.status = target_status.to_owned();
    let _ = write_json_atomic(meta_path, batch);
    true
}

fn record_item_completion(
    item: BatchTaskCompletion,
    cleanup: &mut BatchExecutionCleanup,
    batch: &mut BatchObject,
    cancel_flag: &AtomicBool,
) {
    let id = format!("batch_req_{}", item.line_idx);
    match item.outcome {
        TaskOutcome::Completed(custom_id, body, total_tokens) => {
            if let Some(ref lease) = cleanup.api_key_lease {
                lease.record_tokens(total_tokens as u64);
            }
            batch.request_counts.completed = batch.request_counts.completed.saturating_add(1);
            let rec = BatchOutputLine {
                id,
                custom_id,
                response: Some(BatchLineResponse { status_code: 200, body }),
                error: None,
            };
            write_jsonl_line(cleanup.out_writer.as_mut(), &rec);
        }
        TaskOutcome::Failed(custom_id, message) => {
            batch.request_counts.failed = batch.request_counts.failed.saturating_add(1);
            batch.error_file_id = Some(cleanup.error_file_id.clone());
            let rec = BatchOutputLine {
                id,
                custom_id,
                response: None,
                error: Some(BatchLineError { code: "batch_item_failed", message }),
            };
            write_jsonl_line(cleanup.open_err_writer(), &rec);
        }
        TaskOutcome::Cancelled | TaskOutcome::SemaphoreClosed => return,
    }
    let _ = persist_progress_meta(&cleanup.cancels, &cleanup.meta_path, batch, cancel_flag, "in_progress");
}

struct BatchFlushContext<'a> {
    completed_buf: &'a mut BTreeMap<usize, BatchTaskCompletion>,
    next_flush_idx: &'a mut usize,
    cleanup: &'a mut BatchExecutionCleanup,
    batch: &'a mut BatchObject,
    cancel_flag: &'a AtomicBool,
}

fn flush_contiguous_completions(
    completed_buf: &mut BTreeMap<usize, BatchTaskCompletion>,
    next_flush_idx: &mut usize,
    cleanup: &mut BatchExecutionCleanup,
    batch: &mut BatchObject,
    cancel_flag: &AtomicBool,
) {
    while let Some(item) = completed_buf.remove(next_flush_idx) {
        *next_flush_idx = next_flush_idx.saturating_add(1);
        record_item_completion(item, cleanup, batch, cancel_flag);
    }
}

fn record_failed_item_and_flush(
    flush: BatchFlushContext<'_>,
    seq_idx: usize,
    line_idx: u64,
    custom_id: String,
    message: String,
) {
    flush.completed_buf.insert(
        seq_idx,
        BatchTaskCompletion {
            seq_idx,
            line_idx,
            outcome: TaskOutcome::Failed(custom_id, message),
        },
    );
    flush_contiguous_completions(
        flush.completed_buf,
        flush.next_flush_idx,
        flush.cleanup,
        flush.batch,
        flush.cancel_flag,
    );
}

fn handle_worker_join_error(
    task_meta: Option<(usize, u64, String)>,
    join_err: &tokio::task::JoinError,
    flush: BatchFlushContext<'_>,
) {
    if let Some((seq_idx, line_idx, custom_id)) = task_meta {
        record_failed_item_and_flush(
            flush,
            seq_idx,
            line_idx,
            custom_id,
            format!("worker join error: {join_err}"),
        );
    } else {
        flush.batch.request_counts.failed = flush.batch.request_counts.failed.saturating_add(1);
        let _ = persist_progress_meta(
            &flush.cleanup.cancels,
            &flush.cleanup.meta_path,
            flush.batch,
            flush.cancel_flag,
            "in_progress",
        );
    }
}

async fn wait_while_background_paused(ctx: &ItemExecCtx) -> bool {
    while ctx.pool.is_background_work_paused() {
        if ctx.cancel.load(Ordering::Acquire) {
            return false;
        }
        let cancelled_wait = ctx.notify.notified();
        tokio::pin!(cancelled_wait);
        cancelled_wait.as_mut().enable();
        tokio::select! {
            () = tokio::time::sleep(BACKGROUND_PAUSE_POLL_INTERVAL) => {}
            () = cancelled_wait => return false,
        }
    }
    !ctx.cancel.load(Ordering::Acquire)
}

async fn acquire_unpaused_slots(
    ctx: &ItemExecCtx,
) -> Result<(Option<VegasBatchLease>, OwnedSemaphorePermit), TaskOutcome> {
    loop {
        if !wait_while_background_paused(ctx).await {
            return Err(TaskOutcome::Cancelled);
        }
        let vegas_lease = match ctx.vegas.acquire_batch_lane_notified(&ctx.cancel, &ctx.notify).await {
            Ok(lease) => lease,
            Err(InferError::Cancelled) => return Err(TaskOutcome::Cancelled),
            Err(_) => None,
        };
        if ctx.cancel.load(Ordering::Acquire) {
            return Err(TaskOutcome::Cancelled);
        }
        if ctx.pool.is_background_work_paused() {
            drop(vegas_lease);
            continue;
        }
        let cancelled_wait = ctx.notify.notified();
        tokio::pin!(cancelled_wait);
        cancelled_wait.as_mut().enable();
        let permit = tokio::select! {
            res = Arc::clone(&ctx.concurrency).acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => return Err(TaskOutcome::SemaphoreClosed),
            },
            () = cancelled_wait => return Err(TaskOutcome::Cancelled),
        };
        if ctx.cancel.load(Ordering::Acquire) {
            drop((permit, vegas_lease));
            return Err(TaskOutcome::Cancelled);
        }
        if ctx.pool.is_background_work_paused() {
            drop((permit, vegas_lease));
            continue;
        }
        return Ok((vegas_lease, permit));
    }
}

async fn execute_one_item_task(
    ctx: ItemExecCtx,
    seq_idx: usize,
    line_idx: u64,
    endpoint: String,
    item: BatchInputLine,
) -> BatchTaskCompletion {
    let (vegas_lease, permit) = match acquire_unpaused_slots(&ctx).await {
        Ok(slots) => slots,
        Err(outcome) => return BatchTaskCompletion { seq_idx, line_idx, outcome },
    };

    let cid = item.custom_id;
    let body = item.body;
    let res = tokio::task::spawn_blocking(move || {
        let _vegas_lease = vegas_lease;
        let _permit = permit;
        let _active_guard = WorkerActiveGuard::enter(ctx.metrics);
        execute_batch_item(&ctx.pool, &endpoint, body, ctx.pii_redaction, &ctx.cancel)
    })
    .await;
    let outcome = match res {
        Ok(Ok((out_body, total_tokens))) => TaskOutcome::Completed(cid, out_body, total_tokens),
        Ok(Err(InferError::Cancelled)) => TaskOutcome::Cancelled,
        Ok(Err(e)) => TaskOutcome::Failed(cid, e.to_string()),
        Err(e) => TaskOutcome::Failed(cid, format!("worker join error: {e}")),
    };
    BatchTaskCompletion { seq_idx, line_idx, outcome }
}

pub(super) async fn run_batch_job(args: BatchJobArgs) {
    let mut batch = args.batch;
    let meta_path = BatchManager::batch_meta_path(&args.root, &batch.id);
    let out_path = BatchManager::file_data_path(&args.root, &args.output_file_id);
    let err_path = BatchManager::file_data_path(&args.root, &args.error_file_id);
    let _ = write_owner_sidecar(
        &BatchManager::file_owner_path(&args.root, &args.output_file_id),
        args.owner_scope.as_deref(),
    );
    let out_writer = OpenOptions::new().create(true).write(true).truncate(true).open(&out_path).ok();
    let mut cleanup = BatchExecutionCleanup {
        root: args.root,
        meta_path,
        output_file_id: args.output_file_id,
        out_path,
        error_file_id: args.error_file_id,
        err_path,
        owner_scope: args.owner_scope,
        out_writer,
        err_writer: None,
        api_key_lease: args.api_key_lease,
        cancels: args.cancels,
        worker_metrics: Arc::clone(&args.worker_metrics),
    };
    let item_ctx = ItemExecCtx {
        pool: args.pool,
        concurrency: Arc::clone(&args.concurrency),
        vegas: args.vegas,
        cancel: Arc::clone(&args.cancel_flag),
        notify: Arc::clone(&args.cancel_notify),
        metrics: args.worker_metrics,
        pii_redaction: args.pii_redaction,
    };

    if !persist_progress_meta(&cleanup.cancels, &cleanup.meta_path, &mut batch, &item_ctx.cancel, "in_progress") {
        cleanup.finish(&mut batch, "cancelled");
        return;
    }
    let Ok(clustered_plan) = cluster::index_and_cluster_batch_lines(&args.input_path) else {
        cleanup.finish(&mut batch, "failed");
        return;
    };
    let Ok(mut in_file) = File::open(&args.input_path) else {
        cleanup.finish(&mut batch, "failed");
        return;
    };

    // Static per-batch task cap; actual GPU/CPU slot acquisition dynamically contends on shared `args.concurrency`.
    let mut join_set: JoinSet<BatchTaskCompletion> = JoinSet::new();
    let mut pending_tasks: HashMap<tokio::task::Id, (usize, u64, String)> = HashMap::new();
    let mut completed_buf: BTreeMap<usize, BatchTaskCompletion> = BTreeMap::new();
    let mut plan_iter = clustered_plan.into_iter().peekable();
    let mut next_seq_idx = 0usize;
    let mut next_flush_idx = 0usize;
    let mut aborted_by_semaphore = false;

    while (plan_iter.peek().is_some() || !join_set.is_empty())
        && !item_ctx.cancel.load(Ordering::Acquire)
        && !aborted_by_semaphore
    {
        while !item_ctx.cancel.load(Ordering::Acquire)
            && join_set.len() < MAX_PER_BATCH_CONCURRENCY
            && let Some(entry) = plan_iter.next()
        {
            let line_idx = entry.line_idx;
            let raw_line = match cluster::read_indexed_line(&mut in_file, &entry) {
                Ok(line) => line,
                Err(e) => {
                    let seq_idx = next_seq_idx;
                    next_seq_idx = next_seq_idx.saturating_add(1);
                    record_failed_item_and_flush(
                        BatchFlushContext {
                            completed_buf: &mut completed_buf,
                            next_flush_idx: &mut next_flush_idx,
                            cleanup: &mut cleanup,
                            batch: &mut batch,
                            cancel_flag: &item_ctx.cancel,
                        },
                        seq_idx,
                        line_idx,
                        format!("line_{line_idx}"),
                        format!("failed to read batch input line: {e}"),
                    );
                    continue;
                }
            };
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let seq_idx = next_seq_idx;
            next_seq_idx = next_seq_idx.saturating_add(1);
            match serde_json::from_str::<BatchInputLine>(trimmed) {
                Ok(item) => {
                    let endpoint = item
                        .url
                        .clone()
                        .filter(|u| !u.trim().is_empty())
                        .unwrap_or_else(|| batch.endpoint.clone());
                    let custom_id = item.custom_id.clone();
                    let abort_handle = join_set.spawn(execute_one_item_task(
                        item_ctx.clone(),
                        seq_idx,
                        line_idx,
                        endpoint,
                        item,
                    ));
                    pending_tasks.insert(abort_handle.id(), (seq_idx, line_idx, custom_id));
                }
                Err(e) => {
                    record_failed_item_and_flush(
                        BatchFlushContext {
                            completed_buf: &mut completed_buf,
                            next_flush_idx: &mut next_flush_idx,
                            cleanup: &mut cleanup,
                            batch: &mut batch,
                            cancel_flag: &item_ctx.cancel,
                        },
                        seq_idx,
                        line_idx,
                        format!("line_{line_idx}"),
                        format!("invalid jsonl line: {e}"),
                    );
                }
            }
        }
        if item_ctx.cancel.load(Ordering::Acquire) || join_set.is_empty() {
            break;
        }
        let cancelled_wait = item_ctx.notify.notified();
        tokio::pin!(cancelled_wait);
        cancelled_wait.as_mut().enable();
        tokio::select! {
            Some(joined) = join_set.join_next() => match joined {
                Ok(item) => {
                    pending_tasks.retain(|_, (s, _, _)| *s != item.seq_idx);
                    match item.outcome {
                        TaskOutcome::Cancelled => break,
                        TaskOutcome::SemaphoreClosed => {
                            aborted_by_semaphore = true;
                            break;
                        }
                        _ if item_ctx.cancel.load(Ordering::Acquire) => {
                            if matches!(item.outcome, TaskOutcome::Completed(..)) {
                                completed_buf.insert(item.seq_idx, item);
                            }
                            break;
                        }
                        _ => {
                            completed_buf.insert(item.seq_idx, item);
                            flush_contiguous_completions(
                                &mut completed_buf, &mut next_flush_idx, &mut cleanup, &mut batch, &item_ctx.cancel,
                            );
                        }
                    }
                }
                Err(join_err) => {
                    let task_meta = pending_tasks.remove(&join_err.id());
                    if item_ctx.cancel.load(Ordering::Acquire) {
                        break;
                    }
                    handle_worker_join_error(
                        task_meta,
                        &join_err,
                        BatchFlushContext {
                            completed_buf: &mut completed_buf,
                            next_flush_idx: &mut next_flush_idx,
                            cleanup: &mut cleanup,
                            batch: &mut batch,
                            cancel_flag: &item_ctx.cancel,
                        },
                    );
                }
            },
            () = cancelled_wait => break,
        }
    }

    // Drain any already-spawned in-flight tasks before transitioning terminal status.
    while let Some(joined) = join_set.join_next().await {
        if let Ok(item) = joined && matches!(item.outcome, TaskOutcome::Completed(..)) {
            completed_buf.insert(item.seq_idx, item);
        }
    }

    if item_ctx.cancel.load(Ordering::Acquire) {
        for item in completed_buf.into_values() {
            if matches!(item.outcome, TaskOutcome::Completed(..)) {
                record_item_completion(item, &mut cleanup, &mut batch, &item_ctx.cancel);
            }
        }
        cleanup.finish(&mut batch, "cancelled");
        return;
    }

    flush_contiguous_completions(&mut completed_buf, &mut next_flush_idx, &mut cleanup, &mut batch, &item_ctx.cancel);
    for item in completed_buf.into_values() {
        record_item_completion(item, &mut cleanup, &mut batch, &item_ctx.cancel);
    }
    cleanup.finish(&mut batch, if aborted_by_semaphore { "failed" } else { "completed" });
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::domain::BatchRequestCounts;

    fn test_batch_object(id: &str, status: &str) -> BatchObject {
        BatchObject {
            id: id.to_owned(), object: "batch".to_owned(), endpoint: "/v1/chat/completions".to_owned(),
            input_file_id: "file_1".to_owned(), completion_window: "24h".to_owned(), status: status.to_owned(),
            output_file_id: None, error_file_id: None, created_at: 1, completed_at: None, cancelled_at: None,
            request_counts: BatchRequestCounts { total: 1, completed: 0, failed: 0 }, metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn persist_progress_meta_never_reverts_cancelling_to_in_progress()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let meta_path = tmp.path().join("batch_1.meta.json");
        let cancels = Mutex::new(HashMap::new());
        let cancel_flag = AtomicBool::new(true);
        let mut batch = test_batch_object("batch_1", "cancelling");
        assert!(!persist_progress_meta(&cancels, &meta_path, &mut batch, &cancel_flag, "in_progress"));
        assert_eq!(batch.status, "cancelling");
        let persisted: BatchObject = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
        assert_eq!(persisted.status, "cancelling");
        Ok(())
    }

    #[tokio::test]
    async fn batch_worker_yields_when_background_work_paused_and_resumes_after_recovery()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_engine::scheduler::{VegasTtftConfig, VegasTtftController};
        use prism_hal::{HalDevice, OsMemoryPressureLevel, OsMemoryPressureSnapshot};
        use prism_protocol::{AccelBackend, HardwareConfig};

        let tmp = tempfile::tempdir()?;
        let root = tmp.path().to_path_buf();
        std::fs::create_dir_all(BatchManager::files_dir(&root))?;
        std::fs::create_dir_all(BatchManager::batches_dir(&root))?;
        let input_path = root.join("files").join("in_pause.jsonl");
        std::fs::write(&input_path, br#"{"custom_id":"c1","body":{"model":"missing-model","messages":[{"role":"user","content":"hi"}]}}"#)?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let total_ram = 16 * 1024 * 1024 * 1024u64;
        let mk_snap = |level, available_bytes| OsMemoryPressureSnapshot {
            level, available_bytes, total_bytes: total_ram, psi_full_avg10: 0.0,
            psi_some_avg10: if level == OsMemoryPressureLevel::Normal { 0.0 } else { 15.0 },
            low_memory_signaled: false, source_tag: "worker_pause_test".to_owned(),
        };
        let _ = pool.evaluate_memory_pressure_snapshot_with_outcome(&mk_snap(OsMemoryPressureLevel::Warning, total_ram / 5), 1_000);
        assert!(pool.is_background_work_paused());

        let concurrency = Arc::new(Semaphore::new(2));
        let worker_metrics = Arc::new(BatchWorkerMetrics::default());
        let meta_path = BatchManager::batch_meta_path(&root, "batch_pause");
        let mut job = tokio::spawn(run_batch_job(BatchJobArgs {
            root, batch: test_batch_object("batch_pause", "validating"), input_path,
            output_file_id: "file_out".to_owned(), error_file_id: "file_err".to_owned(), owner_scope: None,
            pool: Arc::clone(&pool), concurrency: Arc::clone(&concurrency),
            vegas: Arc::new(VegasTtftController::new(VegasTtftConfig::default())?),
            api_key_lease: None, pii_redaction: false, cancel_flag: Arc::new(AtomicBool::new(false)),
            cancel_notify: Arc::new(Notify::new()), cancels: Arc::new(Mutex::new(HashMap::new())),
            worker_metrics: Arc::clone(&worker_metrics),
        }));

        assert!(tokio::time::timeout(std::time::Duration::from_millis(35), &mut job).await.is_err());
        assert_eq!(concurrency.available_permits(), 2);
        assert_eq!(worker_metrics.snapshot().active_workers, 0);
        assert_eq!(worker_metrics.snapshot().completed_batches, 0);

        let healthy = mk_snap(OsMemoryPressureLevel::Normal, total_ram / 2);
        let mut t = 2_000u64;
        while pool.is_background_work_paused() && t < 50_000 {
            let _ = pool.evaluate_memory_pressure_snapshot_with_outcome(&healthy, t);
            t += 5_500;
        }
        assert!(!pool.is_background_work_paused());

        tokio::time::timeout(std::time::Duration::from_secs(5), job).await??;
        let final_meta: BatchObject = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
        assert_eq!(final_meta.status, "completed");
        assert_eq!(worker_metrics.snapshot().completed_batches, 1);
        Ok(())
    }

    #[tokio::test]
    async fn worker_recovers_from_read_line_error_and_join_error_without_stalling_flush_window()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().to_path_buf();
        std::fs::create_dir_all(BatchManager::files_dir(&root))?;
        std::fs::create_dir_all(BatchManager::batches_dir(&root))?;

        let truncated_path = root.join("files").join("truncated.jsonl");
        std::fs::write(&truncated_path, b"{}")?;
        let mut truncated_file = File::open(&truncated_path)?;
        let bad_entry = cluster::IndexedBatchLine {
            line_idx: 1,
            offset: 100,
            len: 32,
        };
        let read_err = cluster::read_indexed_line(&mut truncated_file, &bad_entry)
            .err()
            .ok_or("expected read_indexed_line failure on out-of-bounds offset")?;

        let mut batch = test_batch_object("batch_err_window", "in_progress");
        batch.request_counts.total = 3;
        let output_file_id = "file_out_err".to_owned();
        let error_file_id = "file_err_err".to_owned();
        let out_path = BatchManager::file_data_path(&root, &output_file_id);
        let err_path = BatchManager::file_data_path(&root, &error_file_id);
        let meta_path = BatchManager::batch_meta_path(&root, &batch.id);
        let out_writer = OpenOptions::new().create(true).write(true).truncate(true).open(&out_path).ok();
        let mut cleanup = BatchExecutionCleanup {
            root,
            meta_path,
            output_file_id,
            out_path: out_path.clone(),
            error_file_id,
            err_path: err_path.clone(),
            owner_scope: None,
            out_writer,
            err_writer: None,
            api_key_lease: None,
            cancels: Arc::new(Mutex::new(HashMap::new())),
            worker_metrics: Arc::new(BatchWorkerMetrics::default()),
        };
        let cancel_flag = AtomicBool::new(false);
        let mut completed_buf: BTreeMap<usize, BatchTaskCompletion> = BTreeMap::new();
        let mut next_flush_idx = 0usize;

        // Seq 2 finishes out-of-order first; it must remain buffered until Seq 0 and Seq 1 fail.
        completed_buf.insert(
            2,
            BatchTaskCompletion {
                seq_idx: 2,
                line_idx: 3,
                outcome: TaskOutcome::Completed("c3".to_owned(), serde_json::Value::Null, 5),
            },
        );

        // Seq 0 fails in `read_indexed_line` -> must advance `next_flush_idx` from 0 to 1.
        record_failed_item_and_flush(
            BatchFlushContext {
                completed_buf: &mut completed_buf,
                next_flush_idx: &mut next_flush_idx,
                cleanup: &mut cleanup,
                batch: &mut batch,
                cancel_flag: &cancel_flag,
            },
            0,
            bad_entry.line_idx,
            format!("line_{}", bad_entry.line_idx),
            format!("failed to read batch input line: {read_err}"),
        );
        assert_eq!(next_flush_idx, 1);
        assert_eq!(batch.request_counts.failed, 1);
        assert_eq!(batch.request_counts.completed, 0);

        // Seq 1 panics inside JoinSet -> `handle_worker_join_error` resolves `seq_idx=1` via task Id
        // and flushes BOTH Seq 1 (failed) AND buffered Seq 2 (completed)!
        let mut join_set: JoinSet<BatchTaskCompletion> = JoinSet::new();
        let mut pending_tasks: HashMap<tokio::task::Id, (usize, u64, String)> = HashMap::new();
        let handle = join_set.spawn(async move {
            panic!("simulated worker panic for join error test");
        });
        pending_tasks.insert(handle.id(), (1, 2, "c2_panic".to_owned()));
        let joined = join_set
            .join_next()
            .await
            .ok_or("expected joined task result")?;
        let join_err = joined.err().ok_or("expected JoinError from panicked task")?;
        let task_meta = pending_tasks.remove(&join_err.id());
        handle_worker_join_error(
            task_meta,
            &join_err,
            BatchFlushContext {
                completed_buf: &mut completed_buf,
                next_flush_idx: &mut next_flush_idx,
                cleanup: &mut cleanup,
                batch: &mut batch,
                cancel_flag: &cancel_flag,
            },
        );

        assert_eq!(next_flush_idx, 3);
        assert!(completed_buf.is_empty());
        assert_eq!(batch.request_counts.failed, 2);
        assert_eq!(batch.request_counts.completed, 1);
        assert_eq!(
            batch.request_counts.completed + batch.request_counts.failed,
            batch.request_counts.total
        );
        cleanup.finish(&mut batch, "completed");
        let err_lines = std::fs::read_to_string(&err_path)?;
        assert_eq!(err_lines.lines().count(), 2);
        assert!(err_lines.contains("c2_panic"));
        let out_lines = std::fs::read_to_string(&out_path)?;
        assert_eq!(out_lines.lines().count(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn batch_worker_does_not_permanently_clamp_concurrency_when_permits_initially_exhausted()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_engine::scheduler::{VegasTtftConfig, VegasTtftController};
        use prism_hal::HalDevice;
        use prism_protocol::{AccelBackend, HardwareConfig};

        let tmp = tempfile::tempdir()?;
        let root = tmp.path().to_path_buf();
        std::fs::create_dir_all(BatchManager::files_dir(&root))?;
        std::fs::create_dir_all(BatchManager::batches_dir(&root))?;
        let input_path = root.join("files").join("in_zero_permits.jsonl");
        let lines = concat!(
            "{\"custom_id\":\"c1\",\"body\":{\"model\":\"missing-model\",\"messages\":[{\"role\":\"user\",\"content\":\"1\"}]}}\n",
            "{\"custom_id\":\"c2\",\"body\":{\"model\":\"missing-model\",\"messages\":[{\"role\":\"user\",\"content\":\"2\"}]}}\n",
            "{\"custom_id\":\"c3\",\"body\":{\"model\":\"missing-model\",\"messages\":[{\"role\":\"user\",\"content\":\"3\"}]}}\n",
            "{\"custom_id\":\"c4\",\"body\":{\"model\":\"missing-model\",\"messages\":[{\"role\":\"user\",\"content\":\"4\"}]}}\n"
        );
        std::fs::write(&input_path, lines)?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let concurrency = Arc::new(Semaphore::new(4));
        // Exhaust ALL permits before `run_batch_job` starts so `available_permits() == 0`.
        let held_permits = Arc::clone(&concurrency).acquire_many_owned(4).await?;
        assert_eq!(concurrency.available_permits(), 0);

        let worker_metrics = Arc::new(BatchWorkerMetrics::default());
        let meta_path = BatchManager::batch_meta_path(&root, "batch_zero_permits");
        let mut batch = test_batch_object("batch_zero_permits", "validating");
        batch.request_counts.total = 4;

        let mut job = tokio::spawn(run_batch_job(BatchJobArgs {
            root,
            batch,
            input_path,
            output_file_id: "file_out_zp".to_owned(),
            error_file_id: "file_err_zp".to_owned(),
            owner_scope: None,
            pool,
            concurrency: Arc::clone(&concurrency),
            vegas: Arc::new(VegasTtftController::new(VegasTtftConfig::default())?),
            api_key_lease: None,
            pii_redaction: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            cancel_notify: Arc::new(Notify::new()),
            cancels: Arc::new(Mutex::new(HashMap::new())),
            worker_metrics,
        }));

        // Wait until `run_batch_job` transitions to `in_progress` and enters the loop while permits == 0.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut ticker = tokio::time::interval(std::time::Duration::from_millis(5));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            if let Ok(raw) = std::fs::read(&meta_path)
                && let Ok(meta) = serde_json::from_slice::<BatchObject>(&raw)
                && meta.status == "in_progress"
            {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err("batch did not enter in_progress while permits exhausted".into());
            }
            ticker.tick().await;
        }
        assert!(tokio::time::timeout(std::time::Duration::from_millis(20), &mut job).await.is_err());

        drop(held_permits);
        tokio::time::timeout(std::time::Duration::from_secs(5), job).await??;
        let final_meta: BatchObject = serde_json::from_slice(&std::fs::read(&meta_path)?)?;
        assert_eq!(final_meta.status, "completed");
        assert_eq!(
            final_meta.request_counts.completed + final_meta.request_counts.failed,
            final_meta.request_counts.total
        );
        assert_eq!(final_meta.request_counts.total, 4);
        Ok(())
    }
}
