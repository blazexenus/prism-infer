//! Four-source model weight pull & SHA-256 verification (`ModelScope`, `HF-Mirror`, `HuggingFace`, `OfflineBundle`).
//!
//! Supports HTTP `Range: bytes=<offset>-` + `If-Range` validated resume into `.part` temporary files
//! with `.part.meta` sidecar metadata, idle read timeouts, progress callbacks, cooperative cancellation,
//! atomic rename after cryptographic SHA-256 verification, and offline bundle manifest verification.


mod repo;

pub use repo::{
    PullRepoOptions, PullRepoReport, PullRepoRequest, RepoPullProgress, RepoTreeEntry,
    list_repo_tree, pull_repo_with_options, resolve_endpoint_override,
};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;

use prism_protocol::ModelPullSource;
use reqwest::header::{
    AUTHORIZATION, CONTENT_RANGE, ETAG, HeaderValue, IF_RANGE, LAST_MODIFIED, RANGE,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::InferError;

const IO_BUF_BYTES: usize = 64 * 1024;
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_READ_IDLE_TIMEOUT_SECS: u64 = 60;
const MODELSCOPE_BASE_URL: &str = "https://modelscope.cn";
const HF_MIRROR_BASE_URL: &str = "https://hf-mirror.com";
const HUGGINGFACE_BASE_URL: &str = "https://huggingface.co";

static RUSTLS_PROVIDER_INIT: Once = Once::new();

/// Installs `rustls::crypto::ring::default_provider()` once per process (idempotent).
pub fn ensure_rustls_provider() {
    RUSTLS_PROVIDER_INIT.call_once(|| {
        #[expect(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// Request parameters for pulling and verifying a single model weight/config artifact.
#[derive(Debug, Clone)]
pub struct PullRequest {
    pub source: ModelPullSource,
    pub repo: String,
    pub file: String,
    pub out_dir: PathBuf,
    pub sha256: Option<String>,
    pub revision: Option<String>,
}

/// Incremental progress snapshot emitted during model artifact retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PullProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

/// Execution options controlling stream read idle timeouts, progress reporting, and cancellation.
#[derive(Clone)]
pub struct PullOptions {
    pub read_idle_timeout: Duration,
    pub progress: Option<Arc<dyn Fn(PullProgress) + Send + Sync>>,
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            read_idle_timeout: Duration::from_secs(DEFAULT_READ_IDLE_TIMEOUT_SECS),
            progress: None,
            cancel: None,
        }
    }
}

impl std::fmt::Debug for PullOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PullOptions")
            .field("read_idle_timeout", &self.read_idle_timeout)
            .field("has_progress", &self.progress.is_some())
            .field("cancel", &self.cancel)
            .finish()
    }
}

/// Structured report emitted on stdout as JSON after a verified pull.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PullReport {
    pub source: ModelPullSource,
    pub repo: String,
    pub file: String,
    pub output_path: String,
    pub sha256: String,
    pub bytes_written: u64,
    pub resumed_from_bytes: u64,
    pub verified: bool,
}


#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PartMeta {
    etag: Option<String>,
    last_modified: Option<String>,
    total_bytes: Option<u64>,
    url: String,
}

enum PartMetaState {
    Absent,
    Valid(PartMeta),
    Corrupt,
}

/// Parses `--source` CLI value into [`ModelPullSource`].
pub fn parse_pull_source(raw: &str) -> Result<ModelPullSource, InferError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "modelscope" | "ms" => Ok(ModelPullSource::ModelScope),
        "hf-mirror" | "hf_mirror" | "hfmirror" => Ok(ModelPullSource::HfMirror),
        "huggingface" | "hugging-face" | "hugging_face" | "hf" => Ok(ModelPullSource::HuggingFace),
        "offline" | "offline-bundle" | "offline_bundle" => Ok(ModelPullSource::OfflineBundle),
        other => Err(InferError::InvalidRequest(format!(
            "unsupported pull source '{other}' (expected modelscope, hf-mirror, huggingface, or offline)"
        ))),
    }
}

/// Executes a pull against the default public mirror or local offline bundle.
pub async fn pull_model_file(req: PullRequest) -> Result<PullReport, InferError> {
    pull_model_file_with_options(&req, None, PullOptions::default()).await
}

/// Executes a pull with an optional HTTP base URL override (primarily for tests/private mirrors).
pub async fn pull_model_file_with_base_url(
    req: PullRequest,
    base_url_override: Option<&str>,
) -> Result<PullReport, InferError> {
    pull_model_file_inner(&req, base_url_override, None, PullOptions::default()).await
}

/// Executes a pull against the default source with an optional HTTP Bearer token.
pub async fn pull_model_file_with_auth(
    req: PullRequest,
    auth_token: Option<&str>,
) -> Result<PullReport, InferError> {
    pull_model_file_with_options(&req, auth_token, PullOptions::default()).await
}

/// Executes a pull with optional HTTP Bearer authentication token and execution options.
pub async fn pull_model_file_with_options(
    req: &PullRequest,
    bearer_token: Option<&str>,
    opts: PullOptions,
) -> Result<PullReport, InferError> {
    pull_model_file_inner(req, None, bearer_token, opts).await
}

/// Executes a pull with optional HTTP base URL override, Bearer token, and execution options.
pub async fn pull_model_file_with_base_url_and_options(
    req: &PullRequest,
    base_url_override: Option<&str>,
    bearer_token: Option<&str>,
    opts: PullOptions,
) -> Result<PullReport, InferError> {
    pull_model_file_inner(req, base_url_override, bearer_token, opts).await
}


async fn pull_model_file_inner(
    req: &PullRequest,
    base_url_override: Option<&str>,
    bearer_token: Option<&str>,
    opts: PullOptions,
) -> Result<PullReport, InferError> {
    check_cancelled(&opts)?;
    let auth_header = parse_auth_header(bearer_token)?;
    let rel_file = sanitize_relative_path(&req.file)?;
    let normalized_file = rel_file.to_string_lossy().replace('\\', "/");
    let expected_sha = req
        .sha256
        .as_deref()
        .map(normalize_sha256_hex)
        .transpose()?;

    if req.repo.trim().is_empty() {
        return Err(InferError::InvalidRequest(
            "pull --repo must not be empty".to_owned(),
        ));
    }

    std::fs::create_dir_all(&req.out_dir)?;
    let final_path = req.out_dir.join(&rel_file);
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    match req.source {
        ModelPullSource::OfflineBundle => pull_from_offline_bundle(
            req,
            &rel_file,
            &normalized_file,
            &final_path,
            expected_sha,
            &opts,
        ),
        ModelPullSource::ModelScope
        | ModelPullSource::HfMirror
        | ModelPullSource::HuggingFace => {
            let url = build_remote_url(
                req.source,
                &req.repo,
                &normalized_file,
                req.revision.as_deref(),
                base_url_override,
            )?;
            pull_from_http(
                req,
                &normalized_file,
                &url,
                &final_path,
                expected_sha.as_deref(),
                auth_header.as_ref(),
                &opts,
            )
            .await
        }
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
}

fn check_cancelled(opts: &PullOptions) -> Result<(), InferError> {
    if is_cancelled(opts.cancel.as_deref()) {
        return Err(InferError::Cancelled);
    }
    Ok(())
}

fn emit_progress(opts: &PullOptions, downloaded_bytes: u64, total_bytes: Option<u64>) {
    if let Some(cb) = opts.progress.as_ref() {
        cb(PullProgress {
            downloaded_bytes,
            total_bytes,
        });
    }
}

fn parse_auth_header(auth_token: Option<&str>) -> Result<Option<HeaderValue>, InferError> {
    let Some(token) = auth_token.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(None);
    };
    let mut value = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
        InferError::InvalidRequest("pull auth_token contains invalid HTTP header bytes".to_owned())
    })?;
    value.set_sensitive(true);
    Ok(Some(value))
}

fn sanitize_relative_path(raw: &str) -> Result<PathBuf, InferError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InferError::InvalidRequest(
            "pull --file must not be empty".to_owned(),
        ));
    }
    let candidate = Path::new(trimmed);
    let mut clean = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(InferError::InvalidRequest(format!(
                    "unsafe pull file path '{trimmed}'"
                )));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(InferError::InvalidRequest(format!(
            "invalid pull file path '{trimmed}'"
        )));
    }
    Ok(clean)
}

fn normalize_sha256_hex(raw: &str) -> Result<String, InferError> {
    let hex = raw.trim().to_ascii_lowercase();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(InferError::InvalidRequest(format!(
            "invalid sha256 digest '{raw}' (expected 64 hex chars)"
        )));
    }
    Ok(hex)
}

fn effective_revision(source: ModelPullSource, revision: Option<&str>) -> &str {
    let default_rev = match source {
        ModelPullSource::ModelScope => "master",
        ModelPullSource::HfMirror | ModelPullSource::HuggingFace => "main",
        ModelPullSource::OfflineBundle => "local",
    };
    revision
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_rev)
}

fn validate_repo_id(repo: &str) -> Result<&str, InferError> {
    let repo_clean = repo.trim().trim_matches('/');
    if repo_clean.is_empty() || repo_clean.contains("..") {
        return Err(InferError::InvalidRequest(format!(
            "invalid repository identifier '{repo}'"
        )));
    }
    Ok(repo_clean)
}

fn effective_base_url(
    source: ModelPullSource,
    base_url_override: Option<&str>,
) -> Result<&str, InferError> {
    if source == ModelPullSource::OfflineBundle {
        return Err(InferError::InvalidRequest(
            "offline source does not use remote URLs".to_owned(),
        ));
    }
    let base = base_url_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(match source {
            ModelPullSource::ModelScope => MODELSCOPE_BASE_URL,
            ModelPullSource::HfMirror => HF_MIRROR_BASE_URL,
            ModelPullSource::HuggingFace => HUGGINGFACE_BASE_URL,
            ModelPullSource::OfflineBundle => "",
        })
        .trim_end_matches('/');
    Ok(base)
}

fn build_remote_url(
    source: ModelPullSource,
    repo: &str,
    rel_file: &str,
    revision: Option<&str>,
    base_url_override: Option<&str>,
) -> Result<String, InferError> {
    let repo_clean = validate_repo_id(repo)?;
    let rev = effective_revision(source, revision);
    let base = effective_base_url(source, base_url_override)?;
    let file_clean = rel_file.trim_start_matches('/');
    Ok(match source {
        ModelPullSource::ModelScope => {
            format!("{base}/models/{repo_clean}/resolve/{rev}/{file_clean}")
        }
        ModelPullSource::HfMirror | ModelPullSource::HuggingFace => {
            format!("{base}/{repo_clean}/resolve/{rev}/{file_clean}")
        }
        ModelPullSource::OfflineBundle => String::new(),
    })
}


fn is_companion_model_file(rel_path: &str) -> bool {
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_ascii_lowercase();
    const COMPANION_NAMES: &[&str] = &[
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "image_processor_config.json",
        "chat_template.jinja",
        "chat_template.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "params.json",
        "added_tokens.json",
    ];
    COMPANION_NAMES.contains(&fname.as_str()) || is_mmproj_gguf(&fname)
}

fn is_mmproj_gguf(fname_lower: &str) -> bool {
    fname_lower.ends_with(".gguf")
        && (fname_lower.starts_with("mmproj")
            || fname_lower.contains("-mmproj")
            || fname_lower.contains("_mmproj"))
}

fn is_weight_file(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.ends_with(".safetensors") || lower.ends_with(".gguf") || lower.ends_with(".prism")
}

fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    let mut dp = vec![vec![false; t.len() + 1]; p.len() + 1];
    dp[0][0] = true;
    for i in 1..=p.len() {
        if p[i - 1] == '*' {
            dp[i][0] = dp[i - 1][0];
        }
    }
    for i in 1..=p.len() {
        for j in 1..=t.len() {
            if p[i - 1] == '*' {
                dp[i][j] = dp[i - 1][j] || dp[i][j - 1];
            } else if p[i - 1] == '?' || p[i - 1] == t[j - 1] {
                dp[i][j] = dp[i - 1][j - 1];
            }
        }
    }
    dp[p.len()][t.len()]
}

fn matches_file_filter(filter: &str, rel_path: &str) -> bool {
    let pat = filter.trim();
    if pat.is_empty() {
        return true;
    }
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path);
    if pat.contains('*') || pat.contains('?') {
        return glob_match_ci(pat, rel_path) || glob_match_ci(pat, fname);
    }
    let pat_lower = pat.to_ascii_lowercase();
    fname.to_ascii_lowercase().contains(&pat_lower)
        || rel_path.to_ascii_lowercase().contains(&pat_lower)
}

/// Filters repository tree entries down to model weights (`*.safetensors` / `*.gguf` / `*.prism`)
/// plus companion config/tokenizer/preprocessor/`mmproj` files, validating relative paths.
pub fn select_repo_files(
    entries: &[RepoTreeEntry],
    file_filter: Option<&str>,
) -> Result<Vec<RepoTreeEntry>, InferError> {
    let active_filter = file_filter.map(str::trim).filter(|s| !s.is_empty());
    let mut selected = Vec::new();
    let mut filter_matched_primary = false;

    for entry in entries {
        let Ok(clean) = sanitize_relative_path(&entry.path) else {
            continue;
        };
        let normalized = clean.to_string_lossy().replace('\\', "/");
        let is_companion = is_companion_model_file(&normalized);
        let is_weight = is_weight_file(&normalized);
        if !is_companion && !is_weight {
            continue;
        }
        if let Some(filter) = active_filter {
            let fname_lower = Path::new(&normalized)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&normalized)
                .to_ascii_lowercase();
            let is_mmproj = is_mmproj_gguf(&fname_lower);
            if is_companion && !is_mmproj {
                selected.push(RepoTreeEntry {
                    path: normalized,
                    size_bytes: entry.size_bytes,
                });
                continue;
            }
            if is_mmproj {
                if matches_file_filter(filter, &normalized) {
                    filter_matched_primary = true;
                }
                selected.push(RepoTreeEntry {
                    path: normalized,
                    size_bytes: entry.size_bytes,
                });
                continue;
            }
            if matches_file_filter(filter, &normalized) {
                filter_matched_primary = true;
                selected.push(RepoTreeEntry {
                    path: normalized,
                    size_bytes: entry.size_bytes,
                });
            }
        } else {
            selected.push(RepoTreeEntry {
                path: normalized,
                size_bytes: entry.size_bytes,
            });
        }
    }

    if let Some(filter) = active_filter
        && !filter_matched_primary
    {
        return Err(InferError::InvalidArtifact(format!(
            "no weight files matching '{filter}' found in repository"
        )));
    }
    if selected.is_empty() {
        return Err(InferError::InvalidArtifact(
            "no downloadable model weights or config files found in repository".to_owned(),
        ));
    }
    selected.sort_by(|a, b| a.path.cmp(&b.path));
    selected.dedup_by(|a, b| a.path == b.path);
    Ok(selected)
}

fn part_file_path(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn part_meta_file_path(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part.meta");
    PathBuf::from(os)
}

fn read_part_meta_state(meta_path: &Path) -> PartMetaState {
    match std::fs::read(meta_path) {
        Ok(raw) => match serde_json::from_slice::<PartMeta>(&raw) {
            Ok(meta) => PartMetaState::Valid(meta),
            Err(_) => PartMetaState::Corrupt,
        },
        Err(err) if err.kind() == ErrorKind::NotFound => PartMetaState::Absent,
        Err(_) => PartMetaState::Corrupt,
    }
}

fn write_part_meta(meta_path: &Path, meta: &PartMeta) -> Result<(), InferError> {
    let bytes = serde_json::to_vec(meta)?;
    std::fs::write(meta_path, bytes)?;
    Ok(())
}

fn cleanup_part_files(part_path: &Path, part_meta_path: &Path) {
    let _ = std::fs::remove_file(part_path);
    let _ = std::fs::remove_file(part_meta_path);
}

fn prepare_resume_state(
    part_path: &Path,
    part_meta_path: &Path,
    url: &str,
) -> (u64, Option<PartMeta>, Option<String>) {
    let existing_len = std::fs::metadata(part_path).map_or(0, |m| m.len());
    if existing_len == 0 {
        let _ = std::fs::remove_file(part_meta_path);
        return (0, None, None);
    }

    match read_part_meta_state(part_meta_path) {
        PartMetaState::Absent => (existing_len, None, None),
        PartMetaState::Corrupt => {
            cleanup_part_files(part_path, part_meta_path);
            (0, None, None)
        }
        PartMetaState::Valid(meta) => {
            if meta.url != url {
                cleanup_part_files(part_path, part_meta_path);
                return (0, None, None);
            }
            let validator = meta
                .etag
                .as_deref()
                .or(meta.last_modified.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(val) = validator else {
                cleanup_part_files(part_path, part_meta_path);
                return (0, None, None);
            };
            if HeaderValue::from_str(val).is_err() {
                cleanup_part_files(part_path, part_meta_path);
                return (0, None, None);
            }
            let owned = val.to_owned();
            (existing_len, Some(meta), Some(owned))
        }
    }
}

fn header_str(val: Option<&HeaderValue>) -> Option<String> {
    val?.to_str()
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn validators_match(
    meta: &PartMeta,
    resp_etag: Option<&str>,
    resp_last_modified: Option<&str>,
    resp_total: Option<u64>,
) -> bool {
    if let (Some(expected), Some(actual)) = (meta.etag.as_deref(), resp_etag)
        && expected != actual
    {
        return false;
    }
    if let (Some(expected), Some(actual)) = (meta.last_modified.as_deref(), resp_last_modified)
        && expected != actual
    {
        return false;
    }
    if let (Some(expected), Some(actual)) = (meta.total_bytes, resp_total)
        && expected != actual
    {
        return false;
    }
    true
}

fn compute_file_sha256(path: &Path) -> Result<(String, u64), InferError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_BUF_BYTES];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    Ok((hex_encode(&hasher.finalize()), total))
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn build_get_request(
    client: &reqwest::Client,
    url: &str,
    auth_header: Option<&HeaderValue>,
) -> reqwest::RequestBuilder {
    let mut http_req = client.get(url);
    if let Some(auth) = auth_header {
        http_req = http_req.header(AUTHORIZATION, auth.clone());
    }
    http_req
}

async fn pull_from_http(
    req: &PullRequest,
    normalized_file: &str,
    url: &str,
    final_path: &Path,
    expected_sha: Option<&str>,
    auth_header: Option<&HeaderValue>,
    opts: &PullOptions,
) -> Result<PullReport, InferError> {
    let part_path = part_file_path(final_path);
    let part_meta_path = part_meta_file_path(final_path);

    if let Some(expected) = expected_sha
        && final_path.is_file()
    {
        let (actual, size) = compute_file_sha256(final_path)?;
        if actual == expected {
            cleanup_part_files(&part_path, &part_meta_path);
            emit_progress(opts, size, Some(size));
            return Ok(PullReport {
                source: req.source,
                repo: req.repo.clone(),
                file: normalized_file.to_owned(),
                output_path: final_path.to_string_lossy().into_owned(),
                sha256: actual,
                bytes_written: size,
                resumed_from_bytes: size,
                verified: true,
            });
        }
    }

    check_cancelled(opts)?;
    ensure_rustls_provider();
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
        .build()
        .map_err(|e| InferError::InvalidArtifact(format!("failed to build HTTP client: {e}")))?;

    let (existing_len, existing_meta, if_range_val) =
        prepare_resume_state(&part_path, &part_meta_path, url);

    let mut http_req = build_get_request(&client, url, auth_header);
    if existing_len > 0 {
        http_req = http_req.header(RANGE, format!("bytes={existing_len}-"));
        if let Some(validator) = if_range_val.as_deref() {
            http_req = http_req.header(IF_RANGE, validator);
        }
    }

    check_cancelled(opts)?;
    let resp = http_req
        .send()
        .await
        .map_err(|e| InferError::InvalidArtifact(format!("failed to download '{url}': {e}")))?;
    check_cancelled(opts)?;

    let status = resp.status();
    let resp_etag = header_str(resp.headers().get(ETAG));
    let resp_last_modified = header_str(resp.headers().get(LAST_MODIFIED));

    let resumed_from_bytes = if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE
        && existing_len > 0
    {
        let remote_total = parse_content_range_total(resp.headers().get(CONTENT_RANGE));
        let matches_size = match expected_sha {
            Some(_) => remote_total.is_none_or(|t| t == existing_len),
            None => remote_total == Some(existing_len),
        };
        let matches_meta = existing_meta.as_ref().is_none_or(|meta| {
            validators_match(
                meta,
                resp_etag.as_deref(),
                resp_last_modified.as_deref(),
                remote_total,
            )
        });
        if matches_size && matches_meta {
            emit_progress(opts, existing_len, Some(existing_len));
            existing_len
        } else {
            drop(resp);
            download_full_to_part(
                &client,
                url,
                &part_path,
                &part_meta_path,
                auth_header,
                opts,
            )
            .await?;
            0
        }
    } else if status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0 {
        let range_start = parse_content_range_start(resp.headers().get(CONTENT_RANGE));
        let remote_total = parse_content_range_total(resp.headers().get(CONTENT_RANGE));
        let matches_meta = existing_meta.as_ref().is_none_or(|meta| {
            validators_match(
                meta,
                resp_etag.as_deref(),
                resp_last_modified.as_deref(),
                remote_total,
            )
        });
        if range_start == Some(existing_len) && matches_meta {
            let total_bytes = remote_total
                .or_else(|| {
                    resp.content_length()
                        .map(|rem| existing_len.saturating_add(rem))
                })
                .or_else(|| existing_meta.as_ref().and_then(|m| m.total_bytes));
            let updated_meta = PartMeta {
                etag: resp_etag.or_else(|| existing_meta.as_ref().and_then(|m| m.etag.clone())),
                last_modified: resp_last_modified
                    .or_else(|| existing_meta.as_ref().and_then(|m| m.last_modified.clone())),
                total_bytes,
                url: url.to_owned(),
            };
            write_part_meta(&part_meta_path, &updated_meta)?;
            emit_progress(opts, existing_len, total_bytes);
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)?;
            stream_resp_into_file(resp, url, &mut file, existing_len, total_bytes, opts).await?;
            existing_len
        } else {
            drop(resp);
            download_full_to_part(
                &client,
                url,
                &part_path,
                &part_meta_path,
                auth_header,
                opts,
            )
            .await?;
            0
        }
    } else if status.is_success() {
        stream_resp_to_new_part(resp, url, &part_path, &part_meta_path, opts).await?;
        0
    } else {
        cleanup_part_files(&part_path, &part_meta_path);
        return Err(InferError::InvalidArtifact(format!(
            "download failed for '{url}': HTTP {status}"
        )));
    };

    check_cancelled(opts)?;
    let (actual_sha, total_bytes) = compute_file_sha256(&part_path)?;
    if let Some(expected) = expected_sha
        && actual_sha != expected
    {
        cleanup_part_files(&part_path, &part_meta_path);
        return Err(InferError::InvalidArtifact(format!(
            "sha256 mismatch for '{normalized_file}': expected {expected}, got {actual_sha}"
        )));
    }

    std::fs::rename(&part_path, final_path)?;
    let _ = std::fs::remove_file(&part_meta_path);
    Ok(PullReport {
        source: req.source,
        repo: req.repo.clone(),
        file: normalized_file.to_owned(),
        output_path: final_path.to_string_lossy().into_owned(),
        sha256: actual_sha,
        bytes_written: total_bytes,
        resumed_from_bytes,
        verified: expected_sha.is_some(),
    })
}

fn parse_content_range_start(header_val: Option<&HeaderValue>) -> Option<u64> {
    let raw = header_val?.to_str().ok()?.trim();
    let rest = raw.strip_prefix("bytes ")?.trim();
    let (range_part, _) = rest.split_once('/')?;
    let (start_str, _) = range_part.split_once('-')?;
    start_str.trim().parse::<u64>().ok()
}

fn parse_content_range_total(header_val: Option<&HeaderValue>) -> Option<u64> {
    let raw = header_val?.to_str().ok()?.trim();
    let rest = raw.strip_prefix("bytes ")?.trim();
    let (_, total_str) = rest.split_once('/')?;
    let total_clean = total_str.trim();
    if total_clean == "*" {
        return None;
    }
    total_clean.parse::<u64>().ok()
}

async fn download_full_to_part(
    client: &reqwest::Client,
    url: &str,
    part_path: &Path,
    part_meta_path: &Path,
    auth_header: Option<&HeaderValue>,
    opts: &PullOptions,
) -> Result<(), InferError> {
    check_cancelled(opts)?;
    let resp = build_get_request(client, url, auth_header)
        .send()
        .await
        .map_err(|e| InferError::InvalidArtifact(format!("failed to download '{url}': {e}")))?;
    check_cancelled(opts)?;
    let status = resp.status();
    if !status.is_success() {
        cleanup_part_files(part_path, part_meta_path);
        return Err(InferError::InvalidArtifact(format!(
            "download failed for '{url}': HTTP {status}"
        )));
    }
    stream_resp_to_new_part(resp, url, part_path, part_meta_path, opts).await
}

async fn stream_resp_to_new_part(
    resp: reqwest::Response,
    url: &str,
    part_path: &Path,
    part_meta_path: &Path,
    opts: &PullOptions,
) -> Result<(), InferError> {
    let meta = PartMeta {
        etag: header_str(resp.headers().get(ETAG)),
        last_modified: header_str(resp.headers().get(LAST_MODIFIED)),
        total_bytes: resp.content_length(),
        url: url.to_owned(),
    };
    let total_bytes = meta.total_bytes;
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(part_path)?;
    write_part_meta(part_meta_path, &meta)?;
    stream_resp_into_file(resp, url, &mut file, 0, total_bytes, opts).await
}

async fn stream_resp_into_file(
    mut resp: reqwest::Response,
    url: &str,
    file: &mut File,
    initial_bytes: u64,
    total_bytes: Option<u64>,
    opts: &PullOptions,
) -> Result<(), InferError> {
    let mut downloaded_bytes = initial_bytes;
    loop {
        if is_cancelled(opts.cancel.as_deref()) {
            let _ = file.flush();
            return Err(InferError::Cancelled);
        }
        let chunk_opt = match tokio::time::timeout(opts.read_idle_timeout, resp.chunk()).await {
            Ok(Ok(chunk)) => chunk,
            Ok(Err(e)) => {
                let _ = file.flush();
                return Err(InferError::InvalidArtifact(format!(
                    "stream read error from '{url}': {e}"
                )));
            }
            Err(_) => {
                let _ = file.flush();
                return Err(InferError::InvalidArtifact(format!(
                    "stream read idle timeout after {}ms from '{url}'",
                    opts.read_idle_timeout.as_millis()
                )));
            }
        };
        let Some(chunk) = chunk_opt else {
            break;
        };
        if !chunk.is_empty() {
            file.write_all(&chunk)?;
            downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);
            emit_progress(opts, downloaded_bytes, total_bytes);
        }
        if is_cancelled(opts.cancel.as_deref()) {
            let _ = file.flush();
            return Err(InferError::Cancelled);
        }
    }
    file.flush()?;
    if initial_bytes == 0 && downloaded_bytes == 0 {
        emit_progress(opts, 0, total_bytes);
    }
    Ok(())
}

fn pull_from_offline_bundle(
    req: &PullRequest,
    rel_file: &Path,
    normalized_file: &str,
    final_path: &Path,
    explicit_sha: Option<String>,
    opts: &PullOptions,
) -> Result<PullReport, InferError> {
    check_cancelled(opts)?;
    let bundle_dir = Path::new(&req.repo);
    if !bundle_dir.is_dir() {
        return Err(InferError::InvalidArtifact(format!(
            "offline bundle directory '{}' does not exist",
            bundle_dir.display()
        )));
    }
    let src_path = bundle_dir.join(rel_file);
    if !src_path.is_file() {
        return Err(InferError::InvalidArtifact(format!(
            "offline bundle artifact '{}' not found",
            src_path.display()
        )));
    }

    let manifest_sha = lookup_offline_manifest_sha256(bundle_dir, normalized_file)?;
    if let (Some(exp), Some(man)) = (&explicit_sha, &manifest_sha)
        && exp != man
    {
        return Err(InferError::InvalidArtifact(format!(
            "explicit --sha256 ({exp}) conflicts with offline bundle manifest ({man}) for '{normalized_file}'"
        )));
    }
    let expected_sha = explicit_sha.or(manifest_sha);

    let src_len = std::fs::metadata(&src_path).map(|m| m.len()).ok();
    let part_path = part_file_path(final_path);
    let copy_res = (|| -> Result<(String, u64), InferError> {
        let mut src = File::open(&src_path)?;
        let mut dst = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&part_path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; IO_BUF_BYTES];
        let mut total = 0u64;
        loop {
            check_cancelled(opts)?;
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            dst.write_all(&buf[..n])?;
            total = total.saturating_add(n as u64);
            emit_progress(opts, total, src_len);
        }
        dst.flush()?;
        Ok((hex_encode(&hasher.finalize()), total))
    })();

    let (actual_sha, bytes_written) = match copy_res {
        Ok(res) => res,
        Err(err) => {
            let _ = std::fs::remove_file(&part_path);
            return Err(err);
        }
    };

    if let Some(expected) = &expected_sha
        && &actual_sha != expected
    {
        let _ = std::fs::remove_file(&part_path);
        return Err(InferError::InvalidArtifact(format!(
            "offline sha256 mismatch for '{normalized_file}': expected {expected}, got {actual_sha}"
        )));
    }

    std::fs::rename(&part_path, final_path)?;
    Ok(PullReport {
        source: req.source,
        repo: req.repo.clone(),
        file: normalized_file.to_owned(),
        output_path: final_path.to_string_lossy().into_owned(),
        sha256: actual_sha,
        bytes_written,
        resumed_from_bytes: 0,
        verified: expected_sha.is_some(),
    })
}

fn lookup_offline_manifest_sha256(
    bundle_dir: &Path,
    normalized_file: &str,
) -> Result<Option<String>, InferError> {
    let sidecar_path = bundle_dir.join(format!("{normalized_file}.sha256"));
    if sidecar_path.is_file() {
        let raw = std::fs::read_to_string(&sidecar_path)?;
        if let Some(first_tok) = raw.split_whitespace().next() {
            return Ok(Some(normalize_sha256_hex(first_tok)?));
        }
    }

    for candidate in ["SHA256SUMS", "sha256sums.txt"] {
        let manifest_path = bundle_dir.join(candidate);
        if !manifest_path.is_file() {
            continue;
        }
        let raw = std::fs::read_to_string(&manifest_path)?;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.splitn(2, |c: char| c.is_ascii_whitespace());
            let Some(digest_raw) = parts.next() else {
                continue;
            };
            let Some(name_raw) = parts.next() else {
                continue;
            };
            let name_clean = name_raw
                .trim()
                .trim_start_matches('*')
                .trim_start_matches("./")
                .replace('\\', "/");
            if name_clean == normalized_file {
                return Ok(Some(normalize_sha256_hex(digest_raw)?));
            }
        }
    }
    Ok(None)
}


#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_resume;
#[cfg(test)]
mod tests_repo;
