//! Zero-database local JSONL `/v1/files` and `/v1/batches` engine backed by `enterprise.batch_dir`.
//!
//! Executes batch lines sequentially via [`ModelPool`] (honoring `--mode offline-batch` when
//! active and throttling under [`VegasTtftController`] `RequestLane::Batch`), with local JSONL
//! + metadata JSON persistence and cooperative cancellation (framework-agnostic).

#[path = "batches/anthropic.rs"]
mod anthropic;
#[path = "batches/cluster.rs"]
mod cluster;
#[path = "batches/executors.rs"]
mod executors;
#[path = "batches/simple_executors.rs"]
mod simple_executors;
#[path = "batches/types.rs"]
mod types;
#[path = "batches/worker.rs"]
mod worker;

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use prism_engine::runtime::pool::ModelPool;
use prism_engine::scheduler::VegasTtftController;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, Semaphore};

use crate::app::dispatch::unix_now_secs;
use crate::domain::{
    BatchObject, BatchRequestCounts, CreateBatchRequest, FileDeletedResponse, FileObject,
    ServerError,
};
use crate::infra::enterprise::api_keys::ApiKeyLease;

static BATCH_ID_SEQ: AtomicU64 = AtomicU64::new(1);

type ActiveCancelEntry = (Arc<AtomicBool>, Arc<Notify>);

/// Point-in-time concurrency and recovery metrics across [`BatchManager`] worker tasks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchWorkerStats {
    pub active_workers: usize,
    pub peak_concurrent_workers: usize,
    pub completed_batches: u64,
    pub recovered_batches: usize,
}

#[derive(Debug, Default)]
struct BatchWorkerMetrics {
    active_workers: AtomicUsize,
    peak_concurrent_workers: AtomicUsize,
    completed_batches: AtomicU64,
    recovered_batches: AtomicUsize,
}

impl BatchWorkerMetrics {
    fn record_worker_enter(&self) {
        let cur = self.active_workers.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self
            .peak_concurrent_workers
            .fetch_max(cur, Ordering::AcqRel);
    }

    fn record_worker_exit(&self) {
        self.active_workers.fetch_sub(1, Ordering::AcqRel);
    }

    fn snapshot(&self) -> BatchWorkerStats {
        BatchWorkerStats {
            active_workers: self.active_workers.load(Ordering::Acquire),
            peak_concurrent_workers: self.peak_concurrent_workers.load(Ordering::Acquire),
            completed_batches: self.completed_batches.load(Ordering::Acquire),
            recovered_batches: self.recovered_batches.load(Ordering::Acquire),
        }
    }
}

/// Tenant access context derived from optional API key authentication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantAccess {
    pub scope: Option<String>,
    pub is_admin: bool,
}

impl TenantAccess {
    #[must_use]
    pub fn from_lease(lease: Option<&ApiKeyLease>) -> Self {
        match lease {
            None => Self {
                scope: None,
                is_admin: false,
            },
            Some(lease) => Self {
                scope: Some(lease.scope().to_owned()),
                is_admin: lease.role() == prism_protocol::ApiKeyRole::Admin,
            },
        }
    }

    #[must_use]
    pub fn open() -> Self {
        Self {
            scope: None,
            is_admin: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OwnerSidecar {
    owner_scope: Option<String>,
}

/// Runtime execution dependencies passed when scheduling a background local batch job.
pub struct BatchDispatchContext {
    pub pool: Arc<ModelPool>,
    pub concurrency: Arc<Semaphore>,
    pub vegas: Arc<VegasTtftController>,
    pub api_key_lease: Option<ApiKeyLease>,
    pub pii_redaction: bool,
}

/// RAII temporary upload file handle inside `batch_dir/files/` that cleans up on drop unless committed.
pub struct TempUploadFile {
    path: PathBuf,
    file: Option<File>,
    committed: bool,
}

impl TempUploadFile {
    /// Returns a mutable reference to the underlying open file handle for streaming writes.
    pub fn file_mut(&mut self) -> Result<&mut File, ServerError> {
        self.file
            .as_mut()
            .ok_or_else(|| ServerError::Io(std::io::Error::other("temporary upload file already closed")))
    }
}

impl Drop for TempUploadFile {
    fn drop(&mut self) {
        drop(self.file.take());
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Manages local JSONL files and async batch jobs without any SQL database.
#[derive(Debug, Clone)]
pub struct BatchManager {
    root_dir: Option<PathBuf>,
    active_cancels: Arc<Mutex<HashMap<String, ActiveCancelEntry>>>,
    worker_metrics: Arc<BatchWorkerMetrics>,
}

impl BatchManager {
    #[must_use]
    pub fn new(batch_dir: Option<&str>) -> Self {
        let root_dir = batch_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let recovered = root_dir.as_deref().map_or(0, reconcile_stale_batches);
        let worker_metrics = Arc::new(BatchWorkerMetrics::default());
        worker_metrics
            .recovered_batches
            .store(recovered, Ordering::Release);
        Self {
            root_dir,
            active_cancels: Arc::new(Mutex::new(HashMap::new())),
            worker_metrics,
        }
    }

    #[must_use]
    pub fn worker_stats(&self) -> BatchWorkerStats {
        self.worker_metrics.snapshot()
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.root_dir.is_some()
    }

    fn require_dir(&self) -> Result<&Path, ServerError> {
        self.root_dir.as_deref().ok_or_else(|| {
            ServerError::BatchNotConfigured(
                "local batch storage is disabled: configure [enterprise].batch_dir in engine.toml"
                    .to_owned(),
            )
        })
    }

    pub(self) fn files_dir(root: &Path) -> PathBuf {
        root.join("files")
    }

    pub(self) fn batches_dir(root: &Path) -> PathBuf {
        root.join("batches")
    }

    pub(self) fn file_meta_path(root: &Path, id: &str) -> PathBuf {
        Self::files_dir(root).join(format!("{id}.meta.json"))
    }

    pub(self) fn file_data_path(root: &Path, id: &str) -> PathBuf {
        Self::files_dir(root).join(format!("{id}.jsonl"))
    }

    pub(self) fn file_owner_path(root: &Path, id: &str) -> PathBuf {
        Self::files_dir(root).join(format!("{id}.owner.json"))
    }

    pub(self) fn batch_meta_path(root: &Path, id: &str) -> PathBuf {
        Self::batches_dir(root).join(format!("{id}.meta.json"))
    }

    pub(self) fn batch_owner_path(root: &Path, id: &str) -> PathBuf {
        Self::batches_dir(root).join(format!("{id}.owner.json"))
    }

    pub fn store_file(
        &self,
        filename: &str,
        purpose: &str,
        bytes: &[u8],
        access: &TenantAccess,
    ) -> Result<FileObject, ServerError> {
        let root = self.require_dir()?;
        let files_dir = Self::files_dir(root);
        std::fs::create_dir_all(&files_dir)?;

        let file_id = next_id("file");
        let data_path = Self::file_data_path(root, &file_id);
        let owner_path = Self::file_owner_path(root, &file_id);
        let meta_path = Self::file_meta_path(root, &file_id);

        std::fs::write(&data_path, bytes)?;
        let obj = FileObject {
            id: file_id,
            object: "file".to_owned(),
            bytes: bytes.len() as u64,
            created_at: unix_now_secs(),
            filename: filename.to_owned(),
            purpose: purpose.to_owned(),
            status: "processed".to_owned(),
        };
        if let Err(err) = write_owner_sidecar(&owner_path, access.scope.as_deref()) {
            let _ = std::fs::remove_file(&data_path);
            return Err(err.into());
        }
        if let Err(err) = write_json_atomic(&meta_path, &obj) {
            let _ = std::fs::remove_file(&data_path);
            let _ = std::fs::remove_file(&owner_path);
            return Err(err.into());
        }
        Ok(obj)
    }

    pub fn get_file(
        &self,
        file_id: &str,
        access: &TenantAccess,
    ) -> Result<FileObject, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(file_id)?;
        let path = Self::file_meta_path(root, file_id);
        let obj = read_json::<FileObject>(&path).ok_or_else(|| ServerError::NotFound {
            code: "file_not_found",
            message: format!("file '{file_id}' not found"),
        })?;
        let owner_scope = read_owner_scope(&Self::file_owner_path(root, file_id));
        if !is_owner_allowed(owner_scope.as_deref(), access) {
            return Err(ServerError::NotFound {
                code: "file_not_found",
                message: format!("file '{file_id}' not found"),
            });
        }
        Ok(obj)
    }

    pub fn begin_temp_upload(&self) -> Result<TempUploadFile, ServerError> {
        let root = self.require_dir()?;
        let files_dir = Self::files_dir(root);
        std::fs::create_dir_all(&files_dir)?;
        let temp_id = next_id(".upload");
        let temp_path = files_dir.join(format!("{temp_id}.tmp"));
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp_path)?;
        Ok(TempUploadFile {
            path: temp_path,
            file: Some(file),
            committed: false,
        })
    }

    pub fn commit_temp_upload(
        &self,
        mut temp: TempUploadFile,
        filename: &str,
        purpose: &str,
        bytes: u64,
        access: &TenantAccess,
    ) -> Result<FileObject, ServerError> {
        let root = self.require_dir()?;
        if let Some(mut f) = temp.file.take() {
            f.flush()?;
        }
        let file_id = next_id("file");
        let data_path = Self::file_data_path(root, &file_id);
        let owner_path = Self::file_owner_path(root, &file_id);
        let meta_path = Self::file_meta_path(root, &file_id);
        std::fs::rename(&temp.path, &data_path)?;
        temp.committed = true;

        let obj = FileObject {
            id: file_id,
            object: "file".to_owned(),
            bytes,
            created_at: unix_now_secs(),
            filename: filename.to_owned(),
            purpose: purpose.to_owned(),
            status: "processed".to_owned(),
        };
        if let Err(err) = write_owner_sidecar(&owner_path, access.scope.as_deref()) {
            let _ = std::fs::remove_file(&data_path);
            return Err(err.into());
        }
        if let Err(err) = write_json_atomic(&meta_path, &obj) {
            let _ = std::fs::remove_file(&data_path);
            let _ = std::fs::remove_file(&owner_path);
            return Err(err.into());
        }
        Ok(obj)
    }

    pub fn list_files(&self, access: &TenantAccess) -> Result<Vec<FileObject>, ServerError> {
        let root = self.require_dir()?;
        let files_dir = Self::files_dir(root);
        if !files_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut items = Vec::new();
        for entry in std::fs::read_dir(&files_dir)? {
            let entry = entry?;
            let path = entry.path();
            let is_meta = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".meta.json"));
            if is_meta && let Some(obj) = read_json::<FileObject>(&path) {
                let owner_scope = read_owner_scope(&Self::file_owner_path(root, &obj.id));
                if is_owner_allowed(owner_scope.as_deref(), access) {
                    items.push(obj);
                }
            }
        }
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.id.cmp(&b.id)));
        Ok(items)
    }

    pub fn delete_file(
        &self,
        file_id: &str,
        access: &TenantAccess,
    ) -> Result<FileDeletedResponse, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(file_id)?;
        let meta_path = Self::file_meta_path(root, file_id);
        let data_path = Self::file_data_path(root, file_id);
        let owner_path = Self::file_owner_path(root, file_id);
        if !meta_path.exists() && !data_path.exists() {
            return Err(ServerError::NotFound {
                code: "file_not_found",
                message: format!("file '{file_id}' not found"),
            });
        }
        let owner_scope = read_owner_scope(&owner_path);
        if !is_owner_allowed(owner_scope.as_deref(), access) {
            return Err(ServerError::NotFound {
                code: "file_not_found",
                message: format!("file '{file_id}' not found"),
            });
        }
        for p in [&meta_path, &data_path, &owner_path] {
            match std::fs::remove_file(p) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(FileDeletedResponse {
            id: file_id.to_owned(),
            object: "file",
            deleted: true,
        })
    }

    pub fn resolve_file_data_path(
        &self,
        file_id: &str,
        access: &TenantAccess,
    ) -> Result<PathBuf, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(file_id)?;
        let path = Self::file_data_path(root, file_id);
        let owner_scope = read_owner_scope(&Self::file_owner_path(root, file_id));
        if !path.is_file() || !is_owner_allowed(owner_scope.as_deref(), access) {
            return Err(ServerError::NotFound {
                code: "file_not_found",
                message: format!("file '{file_id}' not found"),
            });
        }
        Ok(path)
    }

    pub fn list_batches(&self, access: &TenantAccess) -> Result<Vec<BatchObject>, ServerError> {
        let root = self.require_dir()?;
        let batches_dir = Self::batches_dir(root);
        if !batches_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut items = Vec::new();
        for entry in std::fs::read_dir(&batches_dir)? {
            let entry = entry?;
            let path = entry.path();
            let is_meta = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".meta.json"));
            if is_meta && let Some(obj) = read_json::<BatchObject>(&path) {
                let owner_scope = read_owner_scope(&Self::batch_owner_path(root, &obj.id));
                if is_owner_allowed(owner_scope.as_deref(), access) {
                    items.push(obj);
                }
            }
        }
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.id.cmp(&b.id)));
        Ok(items)
    }

    pub fn create_batch(
        &self,
        req: CreateBatchRequest,
        ctx: BatchDispatchContext,
        access: &TenantAccess,
    ) -> Result<BatchObject, ServerError> {
        let root = self.require_dir()?.to_path_buf();
        validate_safe_id(&req.input_file_id)?;
        if !matches!(
            req.endpoint.as_str(),
            "/v1/chat/completions"
                | "/v1/embeddings"
                | "/v1/rerank"
                | "/v1/responses"
                | "/v1/messages"
        ) {
            return Err(ServerError::BadRequest {
                code: "unsupported_batch_endpoint",
                message: format!("unsupported batch endpoint '{}'", req.endpoint),
            });
        }
        let input_path = Self::file_data_path(&root, &req.input_file_id);
        let input_owner = read_owner_scope(&Self::file_owner_path(&root, &req.input_file_id));
        if !input_path.is_file() || !is_owner_allowed(input_owner.as_deref(), access) {
            return Err(ServerError::NotFound {
                code: "input_file_not_found",
                message: format!("input file '{}' not found", req.input_file_id),
            });
        }

        let batches_dir = Self::batches_dir(&root);
        let files_dir = Self::files_dir(&root);
        std::fs::create_dir_all(&batches_dir)?;
        std::fs::create_dir_all(&files_dir)?;

        let total_lines = count_nonempty_lines(&input_path).unwrap_or(0);
        let batch_id = next_id("batch");
        let output_file_id = format!("file_out_{batch_id}");
        let error_file_id = format!("file_err_{batch_id}");
        let batch = BatchObject {
            id: batch_id.clone(),
            object: "batch".to_owned(),
            endpoint: req.endpoint.clone(),
            input_file_id: req.input_file_id.clone(),
            completion_window: req
                .completion_window
                .unwrap_or_else(|| "24h".to_owned()),
            status: "validating".to_owned(),
            output_file_id: Some(output_file_id.clone()),
            error_file_id: None,
            created_at: unix_now_secs(),
            completed_at: None,
            cancelled_at: None,
            request_counts: BatchRequestCounts {
                total: total_lines,
                completed: 0,
                failed: 0,
            },
            metadata: req.metadata.unwrap_or_default(),
        };
        let owner_scope = input_owner.or_else(|| access.scope.clone());
        let batch_owner_path = Self::batch_owner_path(&root, &batch_id);
        let batch_meta_path = Self::batch_meta_path(&root, &batch_id);
        write_owner_sidecar(&batch_owner_path, owner_scope.as_deref())?;
        if let Err(err) = write_json_atomic(&batch_meta_path, &batch) {
            let _ = std::fs::remove_file(&batch_owner_path);
            return Err(err.into());
        }

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        if let Ok(mut guard) = self.active_cancels.lock() {
            guard.insert(
                batch_id.clone(),
                (Arc::clone(&cancel_flag), Arc::clone(&cancel_notify)),
            );
        }

        let cancels = Arc::clone(&self.active_cancels);
        let worker_metrics = Arc::clone(&self.worker_metrics);
        let initial_batch = batch.clone();
        tokio::spawn(async move {
            worker::run_batch_job(worker::BatchJobArgs {
                root,
                batch: initial_batch,
                input_path,
                output_file_id,
                error_file_id,
                owner_scope,
                pool: ctx.pool,
                concurrency: ctx.concurrency,
                vegas: ctx.vegas,
                api_key_lease: ctx.api_key_lease,
                pii_redaction: ctx.pii_redaction,
                cancel_flag,
                cancel_notify,
                cancels,
                worker_metrics,
            })
            .await;
        });

        Ok(batch)
    }

    pub fn get_batch(
        &self,
        batch_id: &str,
        access: &TenantAccess,
    ) -> Result<BatchObject, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(batch_id)?;
        let batch = read_json::<BatchObject>(&Self::batch_meta_path(root, batch_id)).ok_or_else(
            || ServerError::NotFound {
                code: "batch_not_found",
                message: format!("batch '{batch_id}' not found"),
            },
        )?;
        let owner_scope = read_owner_scope(&Self::batch_owner_path(root, batch_id));
        if !is_owner_allowed(owner_scope.as_deref(), access) {
            return Err(ServerError::NotFound {
                code: "batch_not_found",
                message: format!("batch '{batch_id}' not found"),
            });
        }
        Ok(batch)
    }

    pub fn cancel_batch(
        &self,
        batch_id: &str,
        access: &TenantAccess,
    ) -> Result<BatchObject, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(batch_id)?;
        let meta_path = Self::batch_meta_path(root, batch_id);
        let initial_batch: BatchObject =
            read_json(&meta_path).ok_or_else(|| ServerError::NotFound {
                code: "batch_not_found",
                message: format!("batch '{batch_id}' not found"),
            })?;
        let owner_scope = read_owner_scope(&Self::batch_owner_path(root, batch_id));
        if !is_owner_allowed(owner_scope.as_deref(), access) {
            return Err(ServerError::NotFound {
                code: "batch_not_found",
                message: format!("batch '{batch_id}' not found"),
            });
        }
        if let Ok(guard) = self.active_cancels.lock() {
            let mut batch = read_json::<BatchObject>(&meta_path).unwrap_or(initial_batch);
            if let Some((flag, notify)) = guard.get(batch_id) {
                flag.store(true, Ordering::Release);
                notify.notify_waiters();
                if matches!(batch.status.as_str(), "validating" | "in_progress") {
                    batch.status = "cancelling".to_owned();
                    let _ = write_json_atomic(&meta_path, &batch);
                }
                return Ok(batch);
            }
            if !matches!(batch.status.as_str(), "completed" | "failed" | "cancelled") {
                batch.status = "cancelled".to_owned();
                batch.cancelled_at = Some(unix_now_secs());
                let _ = write_json_atomic(&meta_path, &batch);
            }
            return Ok(batch);
        }
        Ok(initial_batch)
    }
}

fn reconcile_stale_batches(root: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(BatchManager::batches_dir(root)) else {
        return 0;
    };
    let mut recovered = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".meta.json")) {
            continue;
        }
        let Some(mut batch) = read_json::<BatchObject>(&path) else {
            continue;
        };
        if !matches!(batch.status.as_str(), "cancelling" | "in_progress" | "validating") {
            continue;
        }
        let owner_scope = read_owner_scope(&BatchManager::batch_owner_path(root, &batch.id));
        if let Some(ref out_id) = batch.output_file_id {
            let out_data = BatchManager::file_data_path(root, out_id);
            if out_data.is_file() {
                let completed_lines = count_nonempty_lines(&out_data).unwrap_or(0);
                batch.request_counts.completed = batch.request_counts.completed.max(completed_lines);
                finalize_batch_file_meta(root, out_id, &out_data, owner_scope.as_deref());
            }
        }
        let err_id = batch.error_file_id.clone().unwrap_or_else(|| format!("file_err_{}", batch.id));
        let err_data = BatchManager::file_data_path(root, &err_id);
        if err_data.is_file() {
            let err_lines = count_nonempty_lines(&err_data).unwrap_or(0);
            if err_lines > 0 && batch.status != "cancelling" {
                batch.request_counts.failed = batch.request_counts.failed.max(err_lines);
                batch.error_file_id = Some(err_id.clone());
                finalize_batch_file_meta(root, &err_id, &err_data, owner_scope.as_deref());
            } else if err_lines == 0 {
                let _ = std::fs::remove_file(&err_data);
                if batch.status == "cancelling" {
                    batch.error_file_id = None;
                }
            }
        }
        let now = unix_now_secs();
        batch.metadata.insert("recovered_at".to_owned(), now.to_string());
        batch.metadata.insert(
            "recovered_completed_lines".to_owned(),
            batch.request_counts.completed.to_string(),
        );
        batch.metadata.insert(
            "recovered_failed_lines".to_owned(),
            batch.request_counts.failed.to_string(),
        );
        if batch.status == "cancelling" {
            batch.status = "cancelled".to_owned();
            batch.cancelled_at = batch.cancelled_at.or(Some(now));
        } else {
            batch.status = "failed".to_owned();
            batch.metadata.insert(
                "failure_reason".to_owned(),
                "interrupted by server restart before batch completion".to_owned(),
            );
        }
        if write_json_atomic(&path, &batch).is_ok() {
            recovered = recovered.saturating_add(1);
        }
    }
    recovered
}

fn finalize_batch_file_meta(
    root: &Path,
    file_id: &str,
    data_path: &Path,
    owner_scope: Option<&str>,
) {
    let bytes = std::fs::metadata(data_path).map_or(0, |m| m.len());
    let obj = FileObject {
        id: file_id.to_owned(),
        object: "file".to_owned(),
        bytes,
        created_at: unix_now_secs(),
        filename: format!("{file_id}.jsonl"),
        purpose: "batch_output".to_owned(),
        status: "processed".to_owned(),
    };
    let _ = write_owner_sidecar(&BatchManager::file_owner_path(root, file_id), owner_scope);
    let _ = write_json_atomic(&BatchManager::file_meta_path(root, file_id), &obj);
}

fn is_owner_allowed(owner_scope: Option<&str>, access: &TenantAccess) -> bool {
    if access.is_admin {
        return true;
    }
    match access.scope.as_deref() {
        Some(caller_scope) => owner_scope == Some(caller_scope),
        None => true,
    }
}

fn read_owner_scope(path: &Path) -> Option<String> {
    read_json::<OwnerSidecar>(path).and_then(|s| s.owner_scope)
}

fn write_owner_sidecar(path: &Path, owner_scope: Option<&str>) -> std::io::Result<()> {
    write_json_atomic(
        path,
        &OwnerSidecar {
            owner_scope: owner_scope.map(str::to_owned),
        },
    )
}

fn validate_safe_id(id: &str) -> Result<(), ServerError> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(ServerError::BadRequest {
            code: "invalid_identifier",
            message: format!("invalid identifier '{id}'"),
        });
    }
    Ok(())
}

fn next_id(prefix: &str) -> String {
    let seq = BATCH_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{}_{seq}", unix_now_secs())
}

fn count_nonempty_lines(path: &Path) -> std::io::Result<u64> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut count = 0u64;
    for line in reader.lines() {
        if !line?.trim().is_empty() {
            count += 1;
        }
    }
    Ok(count)
}

fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    let data = serde_json::to_vec_pretty(val)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp_path, data)?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Option<T> {
    let raw = std::fs::read(path).ok()?;
    serde_json::from_slice(&raw).ok()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use prism_engine::scheduler::{RequestLane, VegasTtftConfig};
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, HardwareConfig};

    use super::*;

    #[test]
    fn batch_manager_unconfigured_returns_not_configured()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = BatchManager::new(None);
        assert!(!mgr.is_enabled());
        let err = mgr
            .store_file("test.jsonl", "batch", b"{}\n", &TenantAccess::open())
            .err()
            .ok_or("expected BatchNotConfigured when batch_dir is unset")?;
        assert!(matches!(err, ServerError::BatchNotConfigured(_)));
        Ok(())
    }

    #[test]
    fn batch_manager_reconciles_stale_batches_and_lists_by_tenant()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        std::fs::create_dir_all(BatchManager::batches_dir(root))?;

        let make_batch = |id: &str, status: &str, created_at: u64| BatchObject {
            id: id.to_owned(),
            object: "batch".to_owned(),
            endpoint: "/v1/chat/completions".to_owned(),
            input_file_id: "file_1".to_owned(),
            completion_window: "24h".to_owned(),
            status: status.to_owned(),
            output_file_id: None,
            error_file_id: None,
            created_at,
            completed_at: None,
            cancelled_at: None,
            request_counts: BatchRequestCounts::default(),
            metadata: BTreeMap::new(),
        };

        write_json_atomic(
            &BatchManager::batch_meta_path(root, "b_cancelling"),
            &make_batch("b_cancelling", "cancelling", 10),
        )?;
        write_owner_sidecar(&BatchManager::batch_owner_path(root, "b_cancelling"), Some("t1"))?;

        write_json_atomic(
            &BatchManager::batch_meta_path(root, "b_prog"),
            &make_batch("b_prog", "in_progress", 20),
        )?;
        write_owner_sidecar(&BatchManager::batch_owner_path(root, "b_prog"), Some("t1"))?;

        write_json_atomic(
            &BatchManager::batch_meta_path(root, "b_val"),
            &make_batch("b_val", "validating", 30),
        )?;
        write_owner_sidecar(&BatchManager::batch_owner_path(root, "b_val"), Some("t2"))?;

        write_json_atomic(
            &BatchManager::batch_meta_path(root, "b_done"),
            &make_batch("b_done", "completed", 40),
        )?;

        let mgr = BatchManager::new(Some(&root.to_string_lossy()));
        let t1 = TenantAccess {
            scope: Some("t1".to_owned()),
            is_admin: false,
        };
        let b_c = mgr.get_batch("b_cancelling", &t1)?;
        assert_eq!(b_c.status, "cancelled");
        assert!(b_c.cancelled_at.is_some());

        let b_p = mgr.get_batch("b_prog", &t1)?;
        assert_eq!(b_p.status, "failed");
        assert!(b_p.metadata.get("failure_reason").is_some_and(|r| r.contains("restart")));

        let t2 = TenantAccess {
            scope: Some("t2".to_owned()),
            is_admin: false,
        };
        let b_v = mgr.get_batch("b_val", &t2)?;
        assert_eq!(b_v.status, "failed");
        assert!(b_v.metadata.get("failure_reason").is_some_and(|r| r.contains("restart")));

        let admin = TenantAccess {
            scope: Some("ops".to_owned()),
            is_admin: true,
        };
        let listed_t1 = mgr.list_batches(&t1)?;
        assert_eq!(listed_t1.len(), 2);
        assert_eq!(listed_t1[0].id, "b_prog");
        let listed_admin = mgr.list_batches(&admin)?;
        assert_eq!(listed_admin.len(), 4);
        assert_eq!(mgr.get_batch("b_done", &admin)?.status, "completed");
        Ok(())
    }

    #[tokio::test]
    async fn cancelling_inflight_batch_never_increments_failed_or_sets_error_file_id()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let mgr = BatchManager::new(Some(&tmp.path().to_string_lossy()));
        let access = TenantAccess::open();
        let input = br#"{"custom_id":"c1","body":{"model":"missing-model","messages":[{"role":"user","content":"hi"}]}}"#;
        let file = mgr.store_file("in.jsonl", "batch", input, &access)?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let vegas = Arc::new(VegasTtftController::new(VegasTtftConfig {
            max_batch_concurrency: 1,
            initial_batch_concurrency: 1,
            ..VegasTtftConfig::default()
        })?);
        let held = vegas.try_acquire_lane(RequestLane::Batch)?;

        let created = mgr.create_batch(
            CreateBatchRequest {
                input_file_id: file.id,
                endpoint: "/v1/chat/completions".to_owned(),
                completion_window: None,
                metadata: None,
            },
            BatchDispatchContext {
                pool,
                concurrency: Arc::new(Semaphore::new(1)),
                vegas: Arc::clone(&vegas),
                api_key_lease: None,
                pii_redaction: false,
            },
            &access,
        )?;
        assert!(created.error_file_id.is_none());

        // Wait until worker enters in_progress while waiting on held Vegas batch lane.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let b = mgr.get_batch(&created.id, &access)?;
            if b.status == "in_progress" {
                break;
            }
            if std::time::Instant::now() >= deadline {
                return Err(format!("timed out waiting for in_progress: {b:?}").into());
            }
            tokio::task::yield_now().await;
        }

        let cancelling = mgr.cancel_batch(&created.id, &access)?;
        assert!(matches!(cancelling.status.as_str(), "cancelling" | "cancelled"));
        drop(held);

        let end_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let b = mgr.get_batch(&created.id, &access)?;
            if b.status == "cancelled" {
                assert_eq!(b.request_counts.failed, 0);
                assert!(b.error_file_id.is_none(), "cancelled batch must not attach error_file_id: {b:?}");
                break;
            }
            assert_ne!(b.status, "failed", "cancelled batch regressed to failed: {b:?}");
            if std::time::Instant::now() >= end_deadline {
                return Err(format!("timed out waiting for cancelled: {b:?}").into());
            }
            tokio::task::yield_now().await;
        }
        Ok(())
    }
}
