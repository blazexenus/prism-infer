use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

pub(super) async fn spawn_http_mock<F>(handler: F) -> std::io::Result<(String, tokio::task::JoinHandle<()>)>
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
    let report = pull_model_file_with_base_url_and_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/private-model".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: out_dir.clone(),
            sha256: Some(full_sha.clone()),
            revision: None,
        },
        Some(&base_url),
        Some("hf_secret_token_123"),
        PullOptions::default(),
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
    let retry_report = pull_model_file_with_base_url_and_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/private-model".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: out_retry.clone(),
            sha256: None,
            revision: None,
        },
        Some(&base_url),
        Some("hf_secret_token_123"),
        PullOptions::default(),
    )
    .await?;
    assert_eq!(retry_report.resumed_from_bytes, 0);
    assert_eq!(std::fs::read(out_retry.join("weights.prism"))?, full_payload);

    // Blank auth token must NOT emit Authorization header (server returns 401).
    let out_unauth = tmp.path().join("hf_unauth");
    let unauth_err = pull_model_file_with_base_url_and_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/private-model".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: out_unauth,
            sha256: None,
            revision: None,
        },
        Some(&base_url),
        Some("   "),
        PullOptions::default(),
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
