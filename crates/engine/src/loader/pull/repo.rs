//! Multi-file repository pull and remote/offline tree enumeration.

use std::path::PathBuf;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use prism_protocol::ModelPullSource;
use serde::{Deserialize, Serialize};

use crate::error::InferError;

use super::{
    DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_READ_IDLE_TIMEOUT_SECS, PullOptions, PullProgress,
    PullReport, PullRequest, build_get_request, check_cancelled, effective_base_url, effective_revision,
    ensure_rustls_provider, parse_auth_header, pull_model_file_inner, select_repo_files,
    validate_repo_id,
};

/// Request parameters for pulling a single file or a multi-file model repository.
#[derive(Debug, Clone)]
pub struct PullRepoRequest {
    pub source: ModelPullSource,
    pub repo: String,
    pub file: Option<String>,
    pub out_dir: PathBuf,
    pub sha256: Option<String>,
    pub revision: Option<String>,
    pub endpoint_override: Option<String>,
}

/// Incremental multi-file repository pull progress snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoPullProgress {
    pub file_index: usize,
    pub file_count: usize,
    pub current_file: String,
    pub file_downloaded_bytes: u64,
    pub file_total_bytes: Option<u64>,
    pub overall_downloaded_bytes: u64,
    pub overall_total_bytes: Option<u64>,
}

/// Execution options for [`pull_repo_with_options`].
#[derive(Clone, Default)]
pub struct PullRepoOptions {
    pub pull_options: PullOptions,
    pub repo_progress: Option<Arc<dyn Fn(RepoPullProgress) + Send + Sync>>,
}

impl std::fmt::Debug for PullRepoOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PullRepoOptions")
            .field("pull_options", &self.pull_options)
            .field("has_repo_progress", &self.repo_progress.is_some())
            .finish()
    }
}

/// Structured summary emitted after pulling one or more files from a model repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PullRepoReport {
    pub source: ModelPullSource,
    pub repo: String,
    pub revision: String,
    pub out_dir: String,
    pub total_bytes_written: u64,
    pub files: Vec<PullReport>,
}

/// Remote or offline repository tree file entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoTreeEntry {
    pub path: String,
    pub size_bytes: Option<u64>,
}

/// Resolves effective endpoint base URL override with precedence:
/// `--mirror` override > `HF_ENDPOINT` env (for HuggingFace/HF-Mirror) > source default.
#[must_use]
pub fn resolve_endpoint_override(
    mirror_override: Option<&str>,
    hf_endpoint_env: Option<&str>,
    source: ModelPullSource,
) -> Option<String> {
    if let Some(mirror) = mirror_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(mirror.trim_end_matches('/').to_owned());
    }
    if matches!(
        source,
        ModelPullSource::HuggingFace | ModelPullSource::HfMirror
    ) && let Some(hf_endpoint) = hf_endpoint_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(hf_endpoint.trim_end_matches('/').to_owned());
    }
    None
}

/// Pulls either a single exact file or a full/filtered model repository (`--file` omitted or quant/glob filter).
pub async fn pull_repo_with_options(
    req: &PullRepoRequest,
    bearer_token: Option<&str>,
    opts: PullRepoOptions,
) -> Result<PullRepoReport, InferError> {
    check_cancelled(&opts.pull_options)?;
    let endpoint_override = req
        .endpoint_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let rev_label = effective_revision(req.source, req.revision.as_deref()).to_owned();

    if is_exact_single_file_spec(req.file.as_deref(), req.sha256.as_deref()) {
        let single_file = req.file.as_deref().map(str::trim).unwrap_or_default().to_owned();
        let single_req = PullRequest {
            source: req.source,
            repo: req.repo.clone(),
            file: single_file.clone(),
            out_dir: req.out_dir.clone(),
            sha256: req.sha256.clone(),
            revision: req.revision.clone(),
        };
        let inner_opts = wrap_single_file_progress(
            &opts,
            0,
            1,
            &single_file,
            0,
            None,
        );
        let report = pull_model_file_inner(
            &single_req,
            endpoint_override,
            bearer_token,
            inner_opts,
        )
        .await?;
        let total_bytes_written = report.bytes_written;
        return Ok(PullRepoReport {
            source: req.source,
            repo: req.repo.clone(),
            revision: rev_label,
            out_dir: req.out_dir.to_string_lossy().into_owned(),
            total_bytes_written,
            files: vec![report],
        });
    }

    let tree = list_repo_tree(
        req.source,
        &req.repo,
        req.revision.as_deref(),
        endpoint_override,
        bearer_token,
    )
    .await?;
    let filter = req.file.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let selected = select_repo_files(&tree, filter)?;

    let overall_total_bytes = if selected.iter().all(|e| e.size_bytes.is_some()) {
        Some(selected.iter().filter_map(|e| e.size_bytes).sum())
    } else {
        None
    };

    let file_count = selected.len();
    let mut completed_bytes = 0u64;
    let mut reports = Vec::with_capacity(file_count);
    let mut total_bytes_written = 0u64;

    for (idx, entry) in selected.iter().enumerate() {
        check_cancelled(&opts.pull_options)?;
        let file_req = PullRequest {
            source: req.source,
            repo: req.repo.clone(),
            file: entry.path.clone(),
            out_dir: req.out_dir.clone(),
            sha256: None,
            revision: req.revision.clone(),
        };
        let file_opts = wrap_single_file_progress(
            &opts,
            idx,
            file_count,
            &entry.path,
            completed_bytes,
            overall_total_bytes,
        );
        let report =
            pull_model_file_inner(&file_req, endpoint_override, bearer_token, file_opts).await?;
        let file_size = entry.size_bytes.unwrap_or(report.bytes_written);
        completed_bytes = completed_bytes.saturating_add(file_size);
        total_bytes_written = total_bytes_written.saturating_add(report.bytes_written);
        reports.push(report);
    }

    Ok(PullRepoReport {
        source: req.source,
        repo: req.repo.clone(),
        revision: rev_label,
        out_dir: req.out_dir.to_string_lossy().into_owned(),
        total_bytes_written,
        files: reports,
    })
}

fn wrap_single_file_progress(
    opts: &PullRepoOptions,
    file_index: usize,
    file_count: usize,
    current_file: &str,
    completed_bytes_before: u64,
    overall_total_bytes: Option<u64>,
) -> PullOptions {
    let base_progress = opts.pull_options.progress.clone();
    let repo_progress = opts.repo_progress.clone();
    let file_name = current_file.to_owned();
    let progress: Option<Arc<dyn Fn(PullProgress) + Send + Sync>> =
        if base_progress.is_some() || repo_progress.is_some() {
            Some(Arc::new(move |p: PullProgress| {
                let overall_downloaded = completed_bytes_before.saturating_add(p.downloaded_bytes);
                if let Some(cb) = &base_progress {
                    cb(PullProgress {
                        downloaded_bytes: overall_downloaded,
                        total_bytes: overall_total_bytes.or(p.total_bytes),
                    });
                }
                if let Some(rcb) = &repo_progress {
                    rcb(RepoPullProgress {
                        file_index: file_index + 1,
                        file_count,
                        current_file: file_name.clone(),
                        file_downloaded_bytes: p.downloaded_bytes,
                        file_total_bytes: p.total_bytes,
                        overall_downloaded_bytes: overall_downloaded,
                        overall_total_bytes,
                    });
                }
            }))
        } else {
            None
        };
    PullOptions {
        read_idle_timeout: opts.pull_options.read_idle_timeout,
        progress,
        cancel: opts.pull_options.cancel.clone(),
    }
}

fn is_exact_single_file_spec(file: Option<&str>, sha256: Option<&str>) -> bool {
    let Some(raw) = file.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if sha256.is_some() {
        return true;
    }
    if raw.contains('*') || raw.contains('?') {
        return false;
    }
    if raw.contains('/') {
        return true;
    }
    let lower = raw.to_ascii_lowercase();
    const EXACT_EXTS: &[&str] = &[
        ".gguf",
        ".prism",
        ".safetensors",
        ".json",
        ".bin",
        ".model",
        ".txt",
        ".jinja",
        ".pt",
        ".pth",
        ".tiktoken",
        ".md",
    ];
    EXACT_EXTS.iter().any(|ext| lower.ends_with(ext))
}

#[derive(Debug, Deserialize)]
struct HfLfsMeta {
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntryDto {
    #[serde(rename = "type", default)]
    kind: String,
    path: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfsMeta>,
}

#[derive(Debug, Deserialize)]
struct ModelScopeFileDto {
    #[serde(rename = "Path", alias = "path", default)]
    path: Option<String>,
    #[serde(rename = "Name", alias = "name", default)]
    name: Option<String>,
    #[serde(rename = "Type", alias = "type", default)]
    kind: Option<String>,
    #[serde(rename = "Size", alias = "size", default)]
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ModelScopeFilesDataDto {
    #[serde(rename = "Files", alias = "files", default)]
    files: Vec<ModelScopeFileDto>,
}

#[derive(Debug, Deserialize)]
struct ModelScopeTreeEnvelopeDto {
    #[serde(rename = "Data", alias = "data", default)]
    data: Option<ModelScopeFilesDataDto>,
}

fn parse_next_link_header(headers: &reqwest::header::HeaderMap, base: &str) -> Option<String> {
    let raw = headers.get(reqwest::header::LINK)?.to_str().ok()?;
    for part in raw.split(',') {
        let mut segments = part.split(';');
        let url_part = segments.next()?.trim();
        let is_next = segments.any(|s| s.trim().eq_ignore_ascii_case("rel=\"next\""));
        if is_next && url_part.starts_with('<') && url_part.ends_with('>') {
            let inner = &url_part[1..url_part.len() - 1];
            if inner.starts_with("http://") || inner.starts_with("https://") {
                return Some(inner.to_owned());
            }
            if inner.starts_with('/') {
                return Some(format!("{}{}", base.trim_end_matches('/'), inner));
            }
        }
    }
    None
}

/// Enumerates repository files from HuggingFace, HF-Mirror, ModelScope, or an offline directory bundle.
pub async fn list_repo_tree(
    source: ModelPullSource,
    repo: &str,
    revision: Option<&str>,
    base_url_override: Option<&str>,
    bearer_token: Option<&str>,
) -> Result<Vec<RepoTreeEntry>, InferError> {
    if source == ModelPullSource::OfflineBundle {
        return list_offline_bundle_tree(Path::new(repo));
    }
    let repo_clean = validate_repo_id(repo)?;
    let rev = effective_revision(source, revision);
    let base = effective_base_url(source, base_url_override)?;
    let auth_header = parse_auth_header(bearer_token)?;
    ensure_rustls_provider();
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
        .timeout(Duration::from_secs(DEFAULT_READ_IDLE_TIMEOUT_SECS))
        .build()
        .map_err(|e| InferError::InvalidArtifact(format!("failed to build HTTP client: {e}")))?;

    match source {
        ModelPullSource::HuggingFace | ModelPullSource::HfMirror => {
            let mut next_url = Some(format!(
                "{base}/api/models/{repo_clean}/tree/{rev}?recursive=true"
            ));
            let mut out = Vec::new();
            let mut pages = 0usize;
            while let Some(url) = next_url.take() {
                pages += 1;
                if pages > 16 {
                    break;
                }
                let resp = build_get_request(&client, &url, auth_header.as_ref())
                    .send()
                    .await
                    .map_err(|e| {
                        InferError::InvalidArtifact(format!(
                            "failed to fetch repository tree '{url}': {e}"
                        ))
                    })?;
                let status = resp.status();
                if !status.is_success() {
                    return Err(InferError::InvalidArtifact(format!(
                        "failed to list repository files at '{url}': HTTP {status}"
                    )));
                }
                let link_next = parse_next_link_header(resp.headers(), base);
                let items: Vec<HfTreeEntryDto> = resp.json().await.map_err(|e| {
                    InferError::InvalidArtifact(format!(
                        "invalid repository tree JSON from '{url}': {e}"
                    ))
                })?;
                for item in items {
                    if item.kind.is_empty() || item.kind == "file" {
                        out.push(RepoTreeEntry {
                            path: item.path,
                            size_bytes: item.size.or_else(|| item.lfs.and_then(|l| l.size)),
                        });
                    }
                }
                next_url = link_next;
            }
            Ok(out)
        }
        ModelPullSource::ModelScope => {
            let url = format!(
                "{base}/api/v1/models/{repo_clean}/repo/files?Revision={rev}&Recursive=True"
            );
            let resp = build_get_request(&client, &url, auth_header.as_ref())
                .send()
                .await
                .map_err(|e| {
                    InferError::InvalidArtifact(format!(
                        "failed to fetch ModelScope repository tree '{url}': {e}"
                    ))
                })?;
            let status = resp.status();
            if !status.is_success() {
                return Err(InferError::InvalidArtifact(format!(
                    "failed to list ModelScope repository files at '{url}': HTTP {status}"
                )));
            }
            let body = resp.bytes().await.map_err(|e| {
                InferError::InvalidArtifact(format!(
                    "failed to read ModelScope repository response from '{url}': {e}"
                ))
            })?;
            let files = if let Ok(env) = serde_json::from_slice::<ModelScopeTreeEnvelopeDto>(&body)
                && let Some(data) = env.data
            {
                data.files
            } else {
                serde_json::from_slice::<Vec<ModelScopeFileDto>>(&body).map_err(|e| {
                    InferError::InvalidArtifact(format!(
                        "invalid ModelScope repository tree JSON from '{url}': {e}"
                    ))
                })?
            };
            let mut out = Vec::new();
            for item in files {
                if let Some(kind) = item.kind.as_deref()
                    && !kind.eq_ignore_ascii_case("blob")
                    && !kind.eq_ignore_ascii_case("file")
                {
                    continue;
                }
                if let Some(rel_path) = item.path.or(item.name) {
                    out.push(RepoTreeEntry {
                        path: rel_path,
                        size_bytes: item.size,
                    });
                }
            }
            Ok(out)
        }
        ModelPullSource::OfflineBundle => unreachable!(),
    }
}

fn list_offline_bundle_tree(bundle_dir: &Path) -> Result<Vec<RepoTreeEntry>, InferError> {
    if !bundle_dir.is_dir() {
        return Err(InferError::InvalidArtifact(format!(
            "offline bundle directory '{}' does not exist",
            bundle_dir.display()
        )));
    }
    let mut out = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(bundle_dir.to_path_buf());
    while let Some(dir) = queue.pop_front() {
        let entries = std::fs::read_dir(&dir)?;
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            if ft.is_dir() {
                queue.push_back(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Ok(rel) = path.strip_prefix(bundle_dir) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let lower = rel_str.to_ascii_lowercase();
            if lower.ends_with(".part")
                || lower.ends_with(".part.meta")
                || lower.ends_with(".sha256")
                || lower == "sha256sums"
                || lower == "sha256sums.txt"
            {
                continue;
            }
            let size_bytes = entry.metadata().map(|m| m.len()).ok();
            out.push(RepoTreeEntry {
                path: rel_str,
                size_bytes,
            });
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}
