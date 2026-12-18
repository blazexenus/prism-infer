//! Infrastructure implementations for Studio model directory scanning and async pull/pack jobs.
//!
//! Strictly unidirectional: must not depend on `axum` or `crate::adapter`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use prism_engine::error::InferError;
use prism_engine::loader::prism_pack::{
    PackOptions, PackProgress, pack_model_dir_to_prism_with_options,
};
use prism_engine::loader::pull::{
    DEFAULT_READ_IDLE_TIMEOUT_SECS, PullOptions, PullProgress, PullRequest,
    pull_model_file_with_options,
};
use prism_engine::runtime::pool::ModelPool;

use crate::app::studio::{
    MAX_STUDIO_JOBS, ModelDirectoryScanner, StudioJobStore, infer_suggested_task,
    sanitize_model_id,
};
use crate::domain::{
    ScanModelsResponse, ScannedModelEntry, ScannedModelFormat, ServerError, StartPackJobRequest,
    StartPullJobRequest, StudioJobKind, StudioJobListResponse, StudioJobRecord, StudioJobStatus,
};

/// Filesystem implementation of [`ModelDirectoryScanner`].
#[derive(Debug, Default, Clone, Copy)]
pub struct FsModelScanner;

impl ModelDirectoryScanner for FsModelScanner {
    fn scan_models(
        &self,
        root_dir: &Path,
        max_depth: u32,
    ) -> Result<ScanModelsResponse, ServerError> {
        if !root_dir.exists() || !root_dir.is_dir() {
            return Err(ServerError::BadRequest {
                code: "invalid_scan_dir",
                message: format!(
                    "scan directory does not exist or is not a directory: {}",
                    root_dir.display()
                ),
            });
        }
        let canonical_root = root_dir
            .canonicalize()
            .unwrap_or_else(|_| root_dir.to_path_buf());
        let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
        let mut queue: VecDeque<(PathBuf, u32)> = VecDeque::new();
        visited_dirs.insert(canonical_root.clone());
        queue.push_back((canonical_root.clone(), 0));

        let mut entries = Vec::new();
        while let Some((dir, depth)) = queue.pop_front() {
            let Ok(read_dir) = std::fs::read_dir(&dir) else {
                continue;
            };
            let dir_name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_owned();

            let mut subdirs = Vec::new();
            let mut has_config_json = false;
            let mut safetensors_files: Vec<(PathBuf, u64)> = Vec::new();
            let mut prism_files: Vec<(PathBuf, u64)> = Vec::new();
            let mut gguf_files: Vec<(PathBuf, String, u64)> = Vec::new();

            for item in read_dir.flatten() {
                let Ok(ft) = item.file_type() else {
                    continue;
                };
                if ft.is_symlink() {
                    continue;
                }
                let path = item.path();
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if fname.starts_with('.') {
                    continue;
                }
                if ft.is_dir() {
                    subdirs.push(path);
                    continue;
                }
                if !ft.is_file() {
                    continue;
                }
                let size_bytes = item.metadata().map_or(0, |m| m.len());
                if fname.eq_ignore_ascii_case("config.json") {
                    has_config_json = true;
                    continue;
                }
                let fname_owned = fname.to_owned();
                let Some(ext) = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                else {
                    continue;
                };
                if ext == "safetensors" {
                    safetensors_files.push((path, size_bytes));
                } else if ext == "prism" {
                    prism_files.push((path, size_bytes));
                } else if ext == "gguf" && !is_gguf_sidecar_filename(&fname_owned) {
                    gguf_files.push((path, fname_owned, size_bytes));
                }
            }

            let is_safetensors_dir = has_config_json && !safetensors_files.is_empty();
            if is_safetensors_dir {
                let total_bytes: u64 = safetensors_files.iter().map(|(_, sz)| *sz).sum();
                let id_source = if dir_name.is_empty() {
                    "safetensors-model"
                } else {
                    dir_name.as_str()
                };
                entries.push(ScannedModelEntry {
                    suggested_id: sanitize_model_id(id_source),
                    path: dir.display().to_string(),
                    format: ScannedModelFormat::Safetensors,
                    size_bytes: total_bytes,
                    suggested_task: infer_suggested_task(id_source),
                });
            }

            for (prism_path, size_bytes) in prism_files {
                let stem = prism_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("prism-model");
                entries.push(ScannedModelEntry {
                    suggested_id: sanitize_model_id(stem),
                    path: prism_path.display().to_string(),
                    format: ScannedModelFormat::Prism,
                    size_bytes,
                    suggested_task: infer_suggested_task(&format!("{dir_name} {stem}")),
                });
            }

            collect_gguf_entries(
                &dir,
                &dir_name,
                is_safetensors_dir,
                gguf_files,
                &mut entries,
            );

            if !is_safetensors_dir && depth < max_depth {
                subdirs.sort();
                for sub in subdirs {
                    let canonical_sub = sub.canonicalize().unwrap_or(sub);
                    if visited_dirs.insert(canonical_sub.clone()) {
                        queue.push_back((canonical_sub, depth + 1));
                    }
                }
            }
        }

        entries.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.suggested_id.cmp(&b.suggested_id)));
        Ok(ScanModelsResponse {
            root_dir: canonical_root.display().to_string(),
            entries,
        })
    }
}

fn is_gguf_sidecar_filename(name: &str) -> bool {
    let fname = name.to_ascii_lowercase();
    fname.starts_with("mmproj")
        || fname.contains("-mmproj")
        || fname.contains("_mmproj")
        || fname.starts_with("mtp-")
        || fname.starts_with("mtp_")
        || fname.starts_with("eagle")
        || fname.contains("-eagle")
        || fname.contains("_eagle")
        || fname.starts_with("draft-")
        || fname.starts_with("draft_")
        || fname.starts_with("dflash")
        || fname.contains("-dflash")
        || fname.contains("_dflash")
}

fn parse_gguf_split_stem(stem: &str) -> Option<(&str, usize, usize)> {
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, part_str) = before_of.rsplit_once('-')?;
    if prefix.is_empty() || part_str.len() != 5 || !part_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let part = part_str.parse::<usize>().ok()?;
    let total = total_str.parse::<usize>().ok()?;
    if part == 0 || total == 0 || part > total {
        return None;
    }
    Some((prefix, part, total))
}

struct GgufGroup {
    display_prefix: String,
    shards: Vec<(PathBuf, u64)>,
}

fn collect_gguf_entries(
    dir: &Path,
    dir_name: &str,
    has_safetensors: bool,
    gguf_files: Vec<(PathBuf, String, u64)>,
    out: &mut Vec<ScannedModelEntry>,
) {
    let mut split_groups: BTreeMap<(String, usize), GgufGroup> = BTreeMap::new();
    let mut standalone: Vec<(PathBuf, String, u64)> = Vec::new();

    for (path, fname, size_bytes) in gguf_files {
        let stem_owned = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&fname)
            .to_owned();
        if let Some((prefix, _part, total)) = parse_gguf_split_stem(&stem_owned)
            && total > 1
        {
            let key = (prefix.to_ascii_lowercase(), total);
            let grp = split_groups.entry(key).or_insert_with(|| GgufGroup {
                display_prefix: prefix.to_owned(),
                shards: Vec::new(),
            });
            grp.shards.push((path, size_bytes));
            continue;
        }
        standalone.push((path, stem_owned, size_bytes));
    }

    let sole_split_in_dir = !has_safetensors && standalone.is_empty() && split_groups.len() == 1;
    for (_, mut grp) in split_groups {
        grp.shards.sort_by(|a, b| a.0.cmp(&b.0));
        let total_bytes: u64 = grp.shards.iter().map(|(_, sz)| *sz).sum();
        let entry_path = if sole_split_in_dir {
            dir.display().to_string()
        } else if let Some((first, _)) = grp.shards.first() {
            first.display().to_string()
        } else {
            continue;
        };
        let task_hint = format!("{dir_name} {}", grp.display_prefix);
        out.push(ScannedModelEntry {
            suggested_id: sanitize_model_id(&grp.display_prefix),
            path: entry_path,
            format: ScannedModelFormat::Gguf,
            size_bytes: total_bytes,
            suggested_task: infer_suggested_task(&task_hint),
        });
    }

    for (path, stem, size_bytes) in standalone {
        let task_hint = format!("{dir_name} {stem}");
        out.push(ScannedModelEntry {
            suggested_id: sanitize_model_id(&stem),
            path: path.display().to_string(),
            format: ScannedModelFormat::Gguf,
            size_bytes,
            suggested_task: infer_suggested_task(&task_hint),
        });
    }
}

#[derive(Clone, Default)]
struct JobControl {
    cancel: Arc<AtomicBool>,
    abort: Option<tokio::task::AbortHandle>,
}

/// Zero-database, thread-safe in-memory job runner retaining the most recent 64 pull/pack jobs.
#[derive(Clone)]
pub struct InMemoryJobRunner {
    pool: Arc<ModelPool>,
    jobs: Arc<Mutex<VecDeque<StudioJobRecord>>>,
    controls: Arc<Mutex<HashMap<String, JobControl>>>,
    seq: Arc<AtomicU64>,
}

impl InMemoryJobRunner {
    #[must_use]
    pub fn new(pool: Arc<ModelPool>) -> Self {
        Self {
            pool,
            jobs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STUDIO_JOBS))),
            controls: Arc::new(Mutex::new(HashMap::new())),
            seq: Arc::new(AtomicU64::new(1)),
        }
    }

    fn next_job_id(&self, kind: StudioJobKind) -> (String, u64) {
        let now_ms = unix_now_ms();
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let prefix = match kind {
            StudioJobKind::Pull => "pull",
            StudioJobKind::Pack => "pack",
        };
        (format!("job-{prefix}-{now_ms}-{seq}"), now_ms)
    }

    fn insert_job(&self, record: StudioJobRecord, cancel: Arc<AtomicBool>) {
        {
            let mut ctrl_guard = self.controls.lock().unwrap_or_else(PoisonError::into_inner);
            ctrl_guard.insert(
                record.id.clone(),
                JobControl {
                    cancel,
                    abort: None,
                },
            );
        }
        let mut evicted_ids = Vec::new();
        {
            let mut guard = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            guard.push_front(record);
            while guard.len() > MAX_STUDIO_JOBS {
                if let Some(old) = guard.pop_back() {
                    evicted_ids.push(old.id);
                }
            }
        }
        if !evicted_ids.is_empty() {
            let mut ctrl_guard = self.controls.lock().unwrap_or_else(PoisonError::into_inner);
            for id in evicted_ids {
                ctrl_guard.remove(&id);
            }
        }
    }

    fn attach_abort_handle(&self, job_id: &str, abort_handle: tokio::task::AbortHandle) {
        let mut ctrl_guard = self.controls.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ctrl) = ctrl_guard.get_mut(job_id)
            && !ctrl.cancel.load(Ordering::Acquire)
        {
            ctrl.abort = Some(abort_handle);
        } else {
            abort_handle.abort();
        }
    }

    fn remove_control(&self, job_id: &str) {
        let mut ctrl_guard = self.controls.lock().unwrap_or_else(PoisonError::into_inner);
        ctrl_guard.remove(job_id);
    }

    fn update_job_if_active<F>(&self, job_id: &str, update: F)
    where
        F: FnOnce(&mut StudioJobRecord),
    {
        let mut guard = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(rec) = guard.iter_mut().find(|j| j.id == job_id) {
            if matches!(
                rec.status,
                StudioJobStatus::Completed | StudioJobStatus::Failed | StudioJobStatus::Cancelled
            ) {
                return;
            }
            update(rec);
            rec.updated_at_unix_ms = unix_now_ms();
        }
    }

    fn mark_job_cancelled(&self, job_id: &str) {
        self.update_job_if_active(job_id, |rec| {
            rec.status = StudioJobStatus::Cancelled;
            if !rec.summary.starts_with("cancelled:") {
                rec.summary = format!("cancelled: {}", rec.summary);
            }
        });
    }
}

fn compute_progress_pct(processed: u64, total: u64) -> u8 {
    if total == 0 {
        return 0;
    }
    let raw = processed.saturating_mul(100).checked_div(total).unwrap_or(0).min(99);
    u8::try_from(raw).unwrap_or(99)
}

impl StudioJobStore for InMemoryJobRunner {
    fn list_jobs(&self) -> StudioJobListResponse {
        let guard = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        StudioJobListResponse {
            jobs: guard.iter().cloned().collect(),
        }
    }

    fn get_job(&self, job_id: &str) -> Option<StudioJobRecord> {
        let guard = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().find(|j| j.id == job_id).cloned()
    }

    fn start_pull_job(&self, req: StartPullJobRequest) -> Result<StudioJobRecord, ServerError> {
        let handle = tokio::runtime::Handle::try_current().map_err(|e| ServerError::BadRequest {
            code: "runtime_unavailable",
            message: format!("tokio runtime unavailable for studio pull job: {e}"),
        })?;

        let (job_id, now_ms) = self.next_job_id(StudioJobKind::Pull);
        let summary = format!(
            "pull {}:{} ({})",
            req.repo.trim(),
            req.file.trim(),
            req.source.as_str()
        );
        let initial = StudioJobRecord {
            id: job_id.clone(),
            kind: StudioJobKind::Pull,
            status: StudioJobStatus::Queued,
            summary,
            progress_pct: Some(0),
            bytes_processed: None,
            total_bytes: None,
            output_path: None,
            error: None,
            created_at_unix_ms: now_ms,
            updated_at_unix_ms: now_ms,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.insert_job(initial.clone(), Arc::clone(&cancel));

        let runner = self.clone();
        let spawn_job_id = job_id.clone();
        let join = handle.spawn(async move {
            if cancel.load(Ordering::Acquire) {
                runner.mark_job_cancelled(&spawn_job_id);
                runner.remove_control(&spawn_job_id);
                return;
            }
            runner.update_job_if_active(&spawn_job_id, |rec| {
                rec.status = StudioJobStatus::Running;
            });
            let pull_req = PullRequest {
                source: req.source,
                repo: req.repo,
                file: req.file,
                out_dir: PathBuf::from(req.out_dir),
                sha256: req.sha256,
                revision: req.revision,
            };
            let progress_runner = runner.clone();
            let progress_job_id = spawn_job_id.clone();
            let pull_opts = PullOptions {
                read_idle_timeout: Duration::from_secs(DEFAULT_READ_IDLE_TIMEOUT_SECS),
                progress: Some(Arc::new(move |prog: PullProgress| {
                    progress_runner.update_job_if_active(&progress_job_id, |rec| {
                        rec.bytes_processed = Some(prog.downloaded_bytes);
                        if let Some(total) = prog.total_bytes {
                            rec.total_bytes = Some(total);
                            rec.progress_pct =
                                Some(compute_progress_pct(prog.downloaded_bytes, total));
                        }
                    });
                })),
                cancel: Some(Arc::clone(&cancel)),
            };
            match pull_model_file_with_options(&pull_req, None, pull_opts).await {
                Ok(report) => {
                    if !cancel.load(Ordering::Acquire) {
                        runner.update_job_if_active(&spawn_job_id, |rec| {
                            rec.status = StudioJobStatus::Completed;
                            rec.progress_pct = Some(100);
                            rec.bytes_processed = Some(report.bytes_written);
                            rec.total_bytes = Some(report.bytes_written);
                            rec.output_path = Some(report.output_path.clone());
                            rec.summary = format!(
                                "pulled {}:{} ({} bytes, verified={})",
                                report.repo, report.file, report.bytes_written, report.verified
                            );
                        });
                    }
                }
                Err(InferError::Cancelled) => {
                    runner.mark_job_cancelled(&spawn_job_id);
                }
                Err(err) => {
                    if cancel.load(Ordering::Acquire) {
                        runner.mark_job_cancelled(&spawn_job_id);
                    } else {
                        runner.update_job_if_active(&spawn_job_id, |rec| {
                            rec.status = StudioJobStatus::Failed;
                            rec.error = Some(err.to_string());
                        });
                    }
                }
            }
            runner.remove_control(&spawn_job_id);
        });
        self.attach_abort_handle(&job_id, join.abort_handle());

        Ok(initial)
    }

    fn start_pack_job(&self, req: StartPackJobRequest) -> Result<StudioJobRecord, ServerError> {
        let handle = tokio::runtime::Handle::try_current().map_err(|e| ServerError::BadRequest {
            code: "runtime_unavailable",
            message: format!("tokio runtime unavailable for studio pack job: {e}"),
        })?;

        let (job_id, now_ms) = self.next_job_id(StudioJobKind::Pack);
        let output_path_str = req.output_path.trim().to_owned();
        let model_dir_path = PathBuf::from(req.model_dir.trim());
        let out_path_buf = PathBuf::from(&output_path_str);
        let summary = format!("pack {} -> {}", model_dir_path.display(), output_path_str);
        let initial = StudioJobRecord {
            id: job_id.clone(),
            kind: StudioJobKind::Pack,
            status: StudioJobStatus::Queued,
            summary,
            progress_pct: Some(0),
            bytes_processed: None,
            total_bytes: None,
            output_path: Some(output_path_str.clone()),
            error: None,
            created_at_unix_ms: now_ms,
            updated_at_unix_ms: now_ms,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.insert_job(initial.clone(), Arc::clone(&cancel));

        let runner = self.clone();
        let pool = Arc::clone(&self.pool);
        let spawn_job_id = job_id.clone();
        let cancel_blocking = Arc::clone(&cancel);
        handle.spawn(async move {
            if cancel.load(Ordering::Acquire) {
                runner.mark_job_cancelled(&spawn_job_id);
                runner.remove_control(&spawn_job_id);
                return;
            }
            runner.update_job_if_active(&spawn_job_id, |rec| {
                rec.status = StudioJobStatus::Running;
            });
            let progress_runner = runner.clone();
            let progress_job_id = spawn_job_id.clone();
            let pack_res = tokio::task::spawn_blocking(move || {
                let pack_opts = PackOptions {
                    progress: Some(Arc::new(move |prog: PackProgress| {
                        progress_runner.update_job_if_active(&progress_job_id, |rec| {
                            rec.bytes_processed = Some(prog.bytes_processed);
                            rec.total_bytes = Some(prog.total_bytes);
                            rec.progress_pct = Some(compute_progress_pct(
                                prog.bytes_processed,
                                prog.total_bytes,
                            ));
                        });
                    })),
                    cancel: Some(cancel_blocking),
                };
                pack_model_dir_to_prism_with_options(
                    pool.device(),
                    &model_dir_path,
                    &out_path_buf,
                    req.quantization,
                    pack_opts,
                )
            })
            .await;

            match pack_res {
                Ok(Ok(meta)) => {
                    if !cancel.load(Ordering::Acquire) {
                        runner.update_job_if_active(&spawn_job_id, |rec| {
                            rec.status = StudioJobStatus::Completed;
                            rec.progress_pct = Some(100);
                            if rec.total_bytes.is_some() {
                                rec.bytes_processed = rec.total_bytes;
                            }
                            rec.output_path = Some(output_path_str);
                            rec.summary = format!(
                                "packed .prism v{} ({}, {} tensors)",
                                meta.format_version, meta.quant_scheme, meta.tensor_count
                            );
                        });
                    }
                }
                Ok(Err(InferError::Cancelled)) => {
                    runner.mark_job_cancelled(&spawn_job_id);
                }
                Ok(Err(err)) => {
                    if cancel.load(Ordering::Acquire) {
                        runner.mark_job_cancelled(&spawn_job_id);
                    } else {
                        runner.update_job_if_active(&spawn_job_id, |rec| {
                            rec.status = StudioJobStatus::Failed;
                            rec.error = Some(err.to_string());
                        });
                    }
                }
                Err(join_err) => {
                    if cancel.load(Ordering::Acquire) {
                        runner.mark_job_cancelled(&spawn_job_id);
                    } else {
                        runner.update_job_if_active(&spawn_job_id, |rec| {
                            rec.status = StudioJobStatus::Failed;
                            rec.error = Some(format!("pack worker join error: {join_err}"));
                        });
                    }
                }
            }
            runner.remove_control(&spawn_job_id);
        });

        Ok(initial)
    }

    fn cancel_job(&self, job_id: &str) -> Result<StudioJobRecord, ServerError> {
        let updated = {
            let mut guard = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            let rec = guard
                .iter_mut()
                .find(|j| j.id == job_id)
                .ok_or_else(|| ServerError::NotFound {
                    code: "studio_job_not_found",
                    message: format!("studio job '{job_id}' not found"),
                })?;
            if matches!(
                rec.status,
                StudioJobStatus::Completed | StudioJobStatus::Failed | StudioJobStatus::Cancelled
            ) {
                return Ok(rec.clone());
            }
            rec.status = StudioJobStatus::Cancelled;
            rec.summary = format!("cancelled: {}", rec.summary);
            rec.updated_at_unix_ms = unix_now_ms();
            rec.clone()
        };
        let removed_ctrl = {
            let mut ctrl_guard = self.controls.lock().unwrap_or_else(PoisonError::into_inner);
            ctrl_guard.remove(job_id)
        };
        if let Some(ctrl) = removed_ctrl {
            ctrl.cancel.store(true, Ordering::Release);
            if let Some(abort) = ctrl.abort {
                abort.abort();
            }
        }
        Ok(updated)
    }
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests;
