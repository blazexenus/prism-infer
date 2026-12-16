//! Four-source model weight pull & SHA-256 verification (`ModelScope`, `HF-Mirror`, `HuggingFace`, `OfflineBundle`).
//!
//! Supports HTTP `Range: bytes=<offset>-` resume into `.part` temporary files with atomic rename
//! after cryptographic SHA-256 verification, and offline bundle manifest verification.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Once;
use std::time::Duration;

use futures::StreamExt;
use prism_protocol::ModelPullSource;
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, HeaderValue, RANGE};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::InferError;

const IO_BUF_BYTES: usize = 64 * 1024;
const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 600;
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
    pull_model_file_with_options(req, None, None).await
}

/// Executes a pull with an optional HTTP base URL override (primarily for tests/private mirrors).
pub async fn pull_model_file_with_base_url(
    req: PullRequest,
    base_url_override: Option<&str>,
) -> Result<PullReport, InferError> {
    pull_model_file_with_options(req, base_url_override, None).await
}

/// Executes a pull against the default source with an optional HTTP Bearer token.
pub async fn pull_model_file_with_auth(
    req: PullRequest,
    auth_token: Option<&str>,
) -> Result<PullReport, InferError> {
    pull_model_file_with_options(req, None, auth_token).await
}

/// Executes a pull with optional HTTP base URL override and HTTP Bearer authentication token.
pub async fn pull_model_file_with_options(
    req: PullRequest,
    base_url_override: Option<&str>,
    auth_token: Option<&str>,
) -> Result<PullReport, InferError> {
    let auth_header = parse_auth_header(auth_token)?;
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
            &req,
            &rel_file,
            &normalized_file,
            &final_path,
            expected_sha,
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
                &req,
                &normalized_file,
                &url,
                &final_path,
                expected_sha.as_deref(),
                auth_header.as_ref(),
            )
            .await
        }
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

fn build_remote_url(
    source: ModelPullSource,
    repo: &str,
    rel_file: &str,
    revision: Option<&str>,
    base_url_override: Option<&str>,
) -> Result<String, InferError> {
    let repo_clean = repo.trim().trim_matches('/');
    if repo_clean.is_empty() || repo_clean.contains("..") {
        return Err(InferError::InvalidRequest(format!(
            "invalid repository identifier '{repo}'"
        )));
    }
    let default_rev = match source {
        ModelPullSource::ModelScope => "master",
        ModelPullSource::HfMirror | ModelPullSource::HuggingFace => "main",
        ModelPullSource::OfflineBundle => {
            return Err(InferError::InvalidRequest(
                "offline source does not use remote URLs".to_owned(),
            ));
        }
    };
    let rev = revision
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_rev);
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

fn part_file_path(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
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
) -> Result<PullReport, InferError> {
    if let Some(expected) = expected_sha
        && final_path.is_file()
    {
        let (actual, size) = compute_file_sha256(final_path)?;
        if actual == expected {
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

    ensure_rustls_provider();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(DEFAULT_HTTP_TIMEOUT_SECS))
        .build()
        .map_err(|e| InferError::InvalidArtifact(format!("failed to build HTTP client: {e}")))?;

    let part_path = part_file_path(final_path);
    let existing_len = std::fs::metadata(&part_path).map_or(0, |m| m.len());

    let mut http_req = build_get_request(&client, url, auth_header);
    if existing_len > 0 {
        http_req = http_req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let resp = http_req.send().await.map_err(|e| {
        InferError::InvalidArtifact(format!("failed to download '{url}': {e}"))
    })?;
    let status = resp.status();

    let resumed_from_bytes = if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE
        && existing_len > 0
    {
        let remote_total = parse_content_range_total(resp.headers().get(CONTENT_RANGE));
        let matches_existing = match expected_sha {
            Some(_) => remote_total.is_none_or(|t| t == existing_len),
            None => remote_total == Some(existing_len),
        };
        if matches_existing {
            existing_len
        } else {
            drop(resp);
            download_full_to_part(&client, url, &part_path, auth_header).await?;
            0
        }
    } else if status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0 {
        let range_start = parse_content_range_start(resp.headers().get(CONTENT_RANGE));
        if range_start == Some(existing_len) {
            let mut file = OpenOptions::new().create(true).append(true).open(&part_path)?;
            let mut stream = resp.bytes_stream();
            while let Some(chunk_res) = stream.next().await {
                let chunk = chunk_res.map_err(|e| {
                    InferError::InvalidArtifact(format!("stream read error from '{url}': {e}"))
                })?;
                file.write_all(&chunk)?;
            }
            file.flush()?;
            existing_len
        } else {
            drop(resp);
            download_full_to_part(&client, url, &part_path, auth_header).await?;
            0
        }
    } else if status.is_success() {
        stream_resp_to_new_part(resp, url, &part_path).await?;
        0
    } else {
        let _ = std::fs::remove_file(&part_path);
        return Err(InferError::InvalidArtifact(format!(
            "download failed for '{url}': HTTP {status}"
        )));
    };

    let (actual_sha, total_bytes) = compute_file_sha256(&part_path)?;
    if let Some(expected) = expected_sha
        && actual_sha != expected
    {
        let _ = std::fs::remove_file(&part_path);
        return Err(InferError::InvalidArtifact(format!(
            "sha256 mismatch for '{normalized_file}': expected {expected}, got {actual_sha}"
        )));
    }

    std::fs::rename(&part_path, final_path)?;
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
    auth_header: Option<&HeaderValue>,
) -> Result<(), InferError> {
    let resp = build_get_request(client, url, auth_header)
        .send()
        .await
        .map_err(|e| InferError::InvalidArtifact(format!("failed to download '{url}': {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        let _ = std::fs::remove_file(part_path);
        return Err(InferError::InvalidArtifact(format!(
            "download failed for '{url}': HTTP {status}"
        )));
    }
    stream_resp_to_new_part(resp, url, part_path).await
}

async fn stream_resp_to_new_part(
    resp: reqwest::Response,
    url: &str,
    part_path: &Path,
) -> Result<(), InferError> {
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(part_path)?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| {
            InferError::InvalidArtifact(format!("stream read error from '{url}': {e}"))
        })?;
        file.write_all(&chunk)?;
    }
    file.flush()?;
    Ok(())
}

fn pull_from_offline_bundle(
    req: &PullRequest,
    rel_file: &Path,
    normalized_file: &str,
    final_path: &Path,
    explicit_sha: Option<String>,
) -> Result<PullReport, InferError> {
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
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            dst.write_all(&buf[..n])?;
            total = total.saturating_add(n as u64);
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
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_http_mock<F>(handler: F) -> std::io::Result<(String, tokio::task::JoinHandle<()>)>
    where
        F: Fn(&str, &str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let handler = std::sync::Arc::new(handler);
        let join = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let handler = std::sync::Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = [0_u8; 4096];
                    let Ok(n) = stream.read(&mut buf).await else {
                        return;
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req.lines();
                    let first = lines.next().unwrap_or_default();
                    let path = first.split_whitespace().nth(1).unwrap_or("/");
                    let range_hdr = lines
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.trim().eq_ignore_ascii_case("range").then(|| v.trim())
                        })
                        .unwrap_or("");
                    let (status, headers, body) = handler(path, range_hdr);
                    let reason = match status {
                        200 => "OK",
                        206 => "Partial Content",
                        416 => "Range Not Satisfiable",
                        _ => "Not Found",
                    };
                    let mut resp = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                        body.len()
                    );
                    for (k, v) in headers {
                        resp.push_str(&format!("{k}: {v}\r\n"));
                    }
                    resp.push_str("\r\n");
                    let _ = stream.write_all(resp.as_bytes()).await;
                    if !body.is_empty() {
                        let _ = stream.write_all(&body).await;
                    }
                });
            }
        });
        Ok((format!("http://{addr}"), join))
    }

    #[test]
    fn offline_bundle_verifies_sha256sums_and_deletes_temp_on_mismatch()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let bundle = tmp.path().join("bundle");
        let out_ok = tmp.path().join("out_ok");
        let out_bad = tmp.path().join("out_bad");
        std::fs::create_dir_all(&bundle)?;

        let payload = b"prism-v3-offline-weights-payload";
        let expected_sha = hex_encode(&Sha256::digest(payload));
        std::fs::write(bundle.join("model.prism"), payload)?;
        std::fs::write(
            bundle.join("SHA256SUMS"),
            format!("{expected_sha}  model.prism\n"),
        )?;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let report = rt.block_on(pull_model_file(PullRequest {
            source: ModelPullSource::OfflineBundle,
            repo: bundle.to_string_lossy().into_owned(),
            file: "model.prism".to_owned(),
            out_dir: out_ok.clone(),
            sha256: None,
            revision: None,
        }))?;
        assert!(report.verified);
        assert_eq!(report.sha256, expected_sha);
        assert_eq!(std::fs::read(out_ok.join("model.prism"))?, payload);

        // Wrong explicit sha256 must fail fast and delete .part + not write final file.
        let bad_sha = "0".repeat(64);
        let err = rt
            .block_on(pull_model_file(PullRequest {
                source: ModelPullSource::OfflineBundle,
                repo: bundle.to_string_lossy().into_owned(),
                file: "model.prism".to_owned(),
                out_dir: out_bad.clone(),
                sha256: Some(bad_sha),
                revision: None,
            }))
            .err()
            .ok_or("wrong sha256 must fail")?;
        assert!(matches!(err, InferError::InvalidArtifact(_)));
        assert!(!out_bad.join("model.prism").exists());
        assert!(!out_bad.join("model.prism.part").exists());

        // Path traversal must be rejected.
        let traversal = rt.block_on(pull_model_file(PullRequest {
            source: ModelPullSource::OfflineBundle,
            repo: bundle.to_string_lossy().into_owned(),
            file: "../escape.prism".to_owned(),
            out_dir: out_ok,
            sha256: None,
            revision: None,
        }));
        assert!(matches!(traversal, Err(InferError::InvalidRequest(_))));
        Ok(())
    }

    #[tokio::test]
    async fn http_pull_supports_range_resume_and_rejects_corrupted_sha256()
    -> Result<(), Box<dyn std::error::Error>> {
        let full_payload: Vec<u8> = b"0123456789abcdef-prism-modelscope-resume-test".to_vec();
        let full_sha = hex_encode(&Sha256::digest(&full_payload));
        let payload_for_route = full_payload.clone();

        let (base_url, server) = spawn_http_mock(move |path, range| {
            if path != "/models/org/repo/resolve/master/weights.prism" {
                return (404, Vec::new(), Vec::new());
            }
            if let Some(start_str) = range
                .strip_prefix("bytes=")
                .and_then(|s| s.strip_suffix('-'))
                && let Ok(offset) = start_str.parse::<usize>()
            {
                if offset < payload_for_route.len() {
                    let content_range = format!(
                        "bytes {}-{}/{}",
                        offset,
                        payload_for_route.len() - 1,
                        payload_for_route.len()
                    );
                    return (
                        206,
                        vec![("Content-Range".to_owned(), content_range)],
                        payload_for_route[offset..].to_vec(),
                    );
                }
                return (
                    416,
                    vec![(
                        "Content-Range".to_owned(),
                        format!("bytes */{}", payload_for_route.len()),
                    )],
                    Vec::new(),
                );
            }
            (200, Vec::new(), payload_for_route.clone())
        })
        .await?;

        let tmp = tempfile::tempdir()?;
        let out_dir = tmp.path().join("resumed");
        std::fs::create_dir_all(&out_dir)?;
        // Pre-seed partial .part file to force Range resume from byte 16.
        std::fs::write(out_dir.join("weights.prism.part"), &full_payload[..16])?;

        let report = pull_model_file_with_base_url(
            PullRequest {
                source: ModelPullSource::ModelScope,
                repo: "org/repo".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_dir.clone(),
                sha256: Some(full_sha.clone()),
                revision: None,
            },
            Some(&base_url),
        )
        .await?;
        assert!(report.verified);
        assert_eq!(report.resumed_from_bytes, 16);
        assert_eq!(report.bytes_written, full_payload.len() as u64);
        assert_eq!(std::fs::read(out_dir.join("weights.prism"))?, full_payload);
        assert!(!out_dir.join("weights.prism.part").exists());

        // Corrupted expected sha256 must delete .part and leave no final file.
        let out_bad = tmp.path().join("bad");
        let err = pull_model_file_with_base_url(
            PullRequest {
                source: ModelPullSource::ModelScope,
                repo: "org/repo".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_bad.clone(),
                sha256: Some("f".repeat(64)),
                revision: None,
            },
            Some(&base_url),
        )
        .await
        .err()
        .ok_or("mismatched sha256 must fail")?;
        assert!(matches!(err, InferError::InvalidArtifact(_)));
        assert!(!out_bad.join("weights.prism").exists());
        assert!(!out_bad.join("weights.prism.part").exists());

        // 416 without sha256 when Content-Range total matches existing_len -> completes cleanly.
        let out_416_ok = tmp.path().join("r416_ok");
        std::fs::create_dir_all(&out_416_ok)?;
        std::fs::write(out_416_ok.join("weights.prism.part"), &full_payload)?;
        let r416_ok = pull_model_file_with_base_url(
            PullRequest {
                source: ModelPullSource::ModelScope,
                repo: "org/repo".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_416_ok.clone(),
                sha256: None,
                revision: None,
            },
            Some(&base_url),
        )
        .await?;
        assert_eq!(r416_ok.resumed_from_bytes, full_payload.len() as u64);
        assert_eq!(std::fs::read(out_416_ok.join("weights.prism"))?, full_payload);

        // 416 without sha256 when .part is larger than remote Content-Range -> truncates & re-downloads.
        let out_416_stale = tmp.path().join("r416_stale");
        std::fs::create_dir_all(&out_416_stale)?;
        let mut oversized = full_payload.clone();
        oversized.extend_from_slice(b"-stale-garbage");
        std::fs::write(out_416_stale.join("weights.prism.part"), &oversized)?;
        let r416_stale = pull_model_file_with_base_url(
            PullRequest {
                source: ModelPullSource::ModelScope,
                repo: "org/repo".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_416_stale.clone(),
                sha256: None,
                revision: None,
            },
            Some(&base_url),
        )
        .await?;
        assert_eq!(r416_stale.resumed_from_bytes, 0);
        assert_eq!(
            std::fs::read(out_416_stale.join("weights.prism"))?,
            full_payload
        );

        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn http_pull_206_mismatched_content_range_truncates_and_redownloads()
    -> Result<(), Box<dyn std::error::Error>> {
        let full_payload: Vec<u8> = b"abcdefghijklmnopqrstuvwxyz0123456789".to_vec();
        let full_sha = hex_encode(&Sha256::digest(&full_payload));
        let payload_clone = full_payload.clone();

        let (base_url, server) = spawn_http_mock(move |path, range| {
            if path != "/org/repo/resolve/main/model.prism" {
                return (404, Vec::new(), Vec::new());
            }
            if !range.is_empty() {
                return (
                    206,
                    vec![(
                        "Content-Range".to_owned(),
                        format!("bytes 0-{}/{}", payload_clone.len() - 1, payload_clone.len()),
                    )],
                    payload_clone.clone(),
                );
            }
            (200, Vec::new(), payload_clone.clone())
        })
        .await?;

        let tmp = tempfile::tempdir()?;
        let out_dir = tmp.path().join("mismatch206");
        std::fs::create_dir_all(&out_dir)?;
        std::fs::write(out_dir.join("model.prism.part"), &full_payload[..10])?;

        let report = pull_model_file_with_base_url(
            PullRequest {
                source: ModelPullSource::HfMirror,
                repo: "org/repo".to_owned(),
                file: "model.prism".to_owned(),
                out_dir: out_dir.clone(),
                sha256: Some(full_sha),
                revision: None,
            },
            Some(&base_url),
        )
        .await?;
        assert!(report.verified);
        assert_eq!(report.resumed_from_bytes, 0);
        assert_eq!(std::fs::read(out_dir.join("model.prism"))?, full_payload);

        server.abort();
        Ok(())
    }

    async fn spawn_http_mock_with_headers<F>(
        handler: F,
    ) -> std::io::Result<(String, tokio::task::JoinHandle<()>)>
    where
        F: Fn(&str, &str, &str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let handler = std::sync::Arc::new(handler);
        let join = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let handler = std::sync::Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = [0_u8; 4096];
                    let Ok(n) = stream.read(&mut buf).await else {
                        return;
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req.lines();
                    let first = lines.next().unwrap_or_default();
                    let path = first.split_whitespace().nth(1).unwrap_or("/");
                    let mut range_hdr = "";
                    let mut auth_hdr = "";
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("range") {
                                range_hdr = v.trim();
                            } else if k.trim().eq_ignore_ascii_case("authorization") {
                                auth_hdr = v.trim();
                            }
                        }
                    }
                    let (status, headers, body) = handler(path, range_hdr, auth_hdr);
                    let reason = match status {
                        200 => "OK",
                        206 => "Partial Content",
                        401 => "Unauthorized",
                        416 => "Range Not Satisfiable",
                        _ => "Not Found",
                    };
                    let mut resp = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                        body.len()
                    );
                    for (k, v) in headers {
                        resp.push_str(&format!("{k}: {v}\r\n"));
                    }
                    resp.push_str("\r\n");
                    let _ = stream.write_all(resp.as_bytes()).await;
                    if !body.is_empty() {
                        let _ = stream.write_all(&body).await;
                    }
                });
            }
        });
        Ok((format!("http://{addr}"), join))
    }

    #[test]
    fn parse_pull_source_and_huggingface_url_mapping() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(parse_pull_source("huggingface")?, ModelPullSource::HuggingFace);
        assert_eq!(parse_pull_source("hugging_face")?, ModelPullSource::HuggingFace);
        assert_eq!(parse_pull_source("hugging-face")?, ModelPullSource::HuggingFace);
        assert_eq!(parse_pull_source(" HF ")?, ModelPullSource::HuggingFace);
        assert_eq!(parse_pull_source("modelscope")?, ModelPullSource::ModelScope);
        assert_eq!(parse_pull_source("hf-mirror")?, ModelPullSource::HfMirror);
        assert_eq!(parse_pull_source("offline")?, ModelPullSource::OfflineBundle);
        assert!(matches!(
            parse_pull_source("unknown-source"),
            Err(InferError::InvalidRequest(_))
        ));

        let default_url = build_remote_url(
            ModelPullSource::HuggingFace,
            "Qwen/Qwen3-8B-GGUF",
            "qwen3-8b-q4_k_m.gguf",
            None,
            None,
        )?;
        assert_eq!(
            default_url,
            "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/qwen3-8b-q4_k_m.gguf"
        );

        let rev_url = build_remote_url(
            ModelPullSource::HuggingFace,
            "/Qwen/Qwen3-8B-GGUF/",
            "subdir/model.prism",
            Some("v1.0.0"),
            Some("https://mirror.example.test/"),
        )?;
        assert_eq!(
            rev_url,
            "https://mirror.example.test/Qwen/Qwen3-8B-GGUF/resolve/v1.0.0/subdir/model.prism"
        );
        Ok(())
    }

    #[tokio::test]
    async fn http_pull_huggingface_sends_bearer_token_without_leaking_to_report()
    -> Result<(), Box<dyn std::error::Error>> {
        let full_payload: Vec<u8> = b"huggingface-private-weight-payload".to_vec();
        let full_sha = hex_encode(&Sha256::digest(&full_payload));
        let payload_clone = full_payload.clone();
        let observed_auths = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let observed_auths_srv = std::sync::Arc::clone(&observed_auths);

        let (base_url, server) = spawn_http_mock_with_headers(move |path, range, auth| {
            if let Ok(mut guard) = observed_auths_srv.lock() {
                guard.push(auth.to_owned());
            }
            if path != "/org/private-model/resolve/main/weights.prism" {
                return (404, Vec::new(), Vec::new());
            }
            if auth != "Bearer hf_secret_token_123" {
                return (401, Vec::new(), Vec::new());
            }
            if !range.is_empty() {
                return (
                    416,
                    vec![(
                        "Content-Range".to_owned(),
                        format!("bytes */{}", payload_clone.len()),
                    )],
                    Vec::new(),
                );
            }
            (200, Vec::new(), payload_clone.clone())
        })
        .await?;

        let tmp = tempfile::tempdir()?;
        let out_dir = tmp.path().join("hf_ok");
        let report = pull_model_file_with_options(
            PullRequest {
                source: ModelPullSource::HuggingFace,
                repo: "org/private-model".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_dir.clone(),
                sha256: Some(full_sha.clone()),
                revision: None,
            },
            Some(&base_url),
            Some("hf_secret_token_123"),
        )
        .await?;
        assert!(report.verified);
        assert_eq!(report.source, ModelPullSource::HuggingFace);
        assert_eq!(report.sha256, full_sha);
        assert_eq!(std::fs::read(out_dir.join("weights.prism"))?, full_payload);
        let report_debug = format!("{report:?}");
        assert!(!report_debug.contains("hf_secret_token_123"));
        let report_json = serde_json::to_string(&report)?;
        assert!(!report_json.contains("hf_secret_token_123"));

        // Stale .part triggering 416 -> download_full_to_part must also carry Bearer token.
        let out_retry = tmp.path().join("hf_retry");
        std::fs::create_dir_all(&out_retry)?;
        let mut stale = full_payload.clone();
        stale.extend_from_slice(b"-stale");
        std::fs::write(out_retry.join("weights.prism.part"), &stale)?;
        let retry_report = pull_model_file_with_options(
            PullRequest {
                source: ModelPullSource::HuggingFace,
                repo: "org/private-model".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_retry.clone(),
                sha256: None,
                revision: None,
            },
            Some(&base_url),
            Some("hf_secret_token_123"),
        )
        .await?;
        assert_eq!(retry_report.resumed_from_bytes, 0);
        assert_eq!(std::fs::read(out_retry.join("weights.prism"))?, full_payload);

        // Blank auth token must NOT emit Authorization header (server returns 401).
        let out_unauth = tmp.path().join("hf_unauth");
        let unauth_err = pull_model_file_with_options(
            PullRequest {
                source: ModelPullSource::HuggingFace,
                repo: "org/private-model".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: out_unauth,
                sha256: None,
                revision: None,
            },
            Some(&base_url),
            Some("   "),
        )
        .await
        .err()
        .ok_or("missing auth token must trigger 401")?;
        assert!(matches!(unauth_err, InferError::InvalidArtifact(_)));

        let auths = observed_auths
            .lock()
            .map_err(|_| "mutex poisoned")?
            .clone();
        assert_eq!(
            auths,
            vec![
                "Bearer hf_secret_token_123",
                "Bearer hf_secret_token_123",
                "Bearer hf_secret_token_123",
                "",
            ]
        );

        // Invalid header chars in pull_model_file_with_auth must fail fast without leaking token.
        let bad_token_err = pull_model_file_with_auth(
            PullRequest {
                source: ModelPullSource::HuggingFace,
                repo: "org/private-model".to_owned(),
                file: "weights.prism".to_owned(),
                out_dir: tmp.path().join("hf_bad_hdr"),
                sha256: None,
                revision: None,
            },
            Some("bad\ntoken"),
        )
        .await
        .err()
        .ok_or("newline in token must fail")?;
        assert!(matches!(bad_token_err, InferError::InvalidRequest(_)));
        assert!(!bad_token_err.to_string().contains("bad\ntoken"));

        server.abort();
        Ok(())
    }
}
