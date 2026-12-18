use super::tests::spawn_http_mock;
use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[tokio::test]
async fn http_pull_206_etag_mismatch_truncates_and_redownloads()
-> Result<(), Box<dyn std::error::Error>> {
    let new_payload: Vec<u8> = b"etag-changed-on-206-must-truncate-and-redownload".to_vec();
    let new_sha = hex_encode(&Sha256::digest(&new_payload));
    let old_etag = "\"etag-old\"".to_owned();
    let new_etag = "\"etag-new\"".to_owned();

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");

    let payload_srv = new_payload.clone();
    let new_etag_srv = new_etag.clone();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let payload_srv = payload_srv.clone();
            let new_etag_srv = new_etag_srv.clone();
            tokio::spawn(async move {
                let mut buf = [0_u8; 4096];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let mut range_hdr = String::new();
                for line in req.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("range")
                    {
                        range_hdr = v.trim().to_owned();
                    }
                }

                if let Some(offset) = range_hdr
                    .strip_prefix("bytes=")
                    .and_then(|s| s.strip_suffix('-'))
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    // Misbehaving server returns 206 even though ETag changed.
                    let body = &payload_srv[offset..];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        offset,
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        new_etag_srv
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.write_all(body).await;
                    return;
                }

                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len(),
                    new_etag_srv
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.write_all(&payload_srv).await;
            });
        }
    });

    let tmp = tempfile::tempdir()?;
    let out_dir = tmp.path().join("etag_206_mismatch");
    std::fs::create_dir_all(&out_dir)?;

    let expected_url = format!("{base_url}/org/repo/resolve/main/weights.prism");
    std::fs::write(out_dir.join("weights.prism.part"), b"STALE-OLD-BYTES-")?;
    write_part_meta(
        &out_dir.join("weights.prism.part.meta"),
        &PartMeta {
            etag: Some(old_etag),
            last_modified: None,
            total_bytes: Some(new_payload.len() as u64),
            url: expected_url,
        },
    )?;

    let report = pull_model_file_with_base_url_and_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/repo".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: out_dir.clone(),
            sha256: Some(new_sha),
            revision: None,
        },
        Some(&base_url),
        None,
        PullOptions::default(),
    )
    .await?;

    assert!(report.verified);
    assert_eq!(report.resumed_from_bytes, 0);
    assert_eq!(std::fs::read(out_dir.join("weights.prism"))?, new_payload);
    assert!(!out_dir.join("weights.prism.part").exists());
    assert!(!out_dir.join("weights.prism.part.meta").exists());

    server.abort();
    Ok(())
}

#[test]
fn resolve_endpoint_override_respects_mirror_over_hf_endpoint() {
    assert_eq!(
        resolve_endpoint_override(
            Some("https://mirror.local/"),
            Some("https://hf.env.local/"),
            ModelPullSource::HuggingFace,
        ),
        Some("https://mirror.local".to_owned())
    );
    assert_eq!(
        resolve_endpoint_override(
            None,
            Some("https://hf.env.local/"),
            ModelPullSource::HuggingFace,
        ),
        Some("https://hf.env.local".to_owned())
    );
    assert_eq!(
        resolve_endpoint_override(
            None,
            Some("https://hf.env.local/"),
            ModelPullSource::ModelScope,
        ),
        None
    );
    assert_eq!(
        resolve_endpoint_override(
            Some("https://ms.mirror/"),
            None,
            ModelPullSource::ModelScope,
        ),
        Some("https://ms.mirror".to_owned())
    );
}

#[test]
fn select_repo_files_filters_companions_weights_quants_and_rejects_traversal()
-> Result<(), Box<dyn std::error::Error>> {
    let tree = vec![
        RepoTreeEntry { path: "../evil.gguf".to_owned(), size_bytes: Some(10) },
        RepoTreeEntry { path: "README.md".to_owned(), size_bytes: Some(100) },
        RepoTreeEntry { path: "config.json".to_owned(), size_bytes: Some(50) },
        RepoTreeEntry { path: "tokenizer.json".to_owned(), size_bytes: Some(60) },
        RepoTreeEntry { path: "tokenizer_config.json".to_owned(), size_bytes: Some(40) },
        RepoTreeEntry { path: "generation_config.json".to_owned(), size_bytes: Some(30) },
        RepoTreeEntry { path: "preprocessor_config.json".to_owned(), size_bytes: Some(20) },
        RepoTreeEntry { path: "mmproj-model-f16.gguf".to_owned(), size_bytes: Some(200) },
        RepoTreeEntry { path: "qwen3-Q4_K_M.gguf".to_owned(), size_bytes: Some(1000) },
        RepoTreeEntry { path: "qwen3-Q8_0.gguf".to_owned(), size_bytes: Some(2000) },
    ];

    let all = select_repo_files(&tree, None)?;
    let paths: Vec<&str> = all.iter().map(|e| e.path.as_str()).collect();
    assert!(!paths.contains(&"README.md"));
    assert!(!paths.iter().any(|p| p.contains("evil")));
    assert!(paths.contains(&"config.json"));
    assert!(paths.contains(&"tokenizer.json"));
    assert!(paths.contains(&"mmproj-model-f16.gguf"));
    assert!(paths.contains(&"qwen3-Q4_K_M.gguf"));
    assert!(paths.contains(&"qwen3-Q8_0.gguf"));

    let q4 = select_repo_files(&tree, Some("Q4_K_M"))?;
    let q4_paths: Vec<&str> = q4.iter().map(|e| e.path.as_str()).collect();
    assert!(q4_paths.contains(&"qwen3-Q4_K_M.gguf"));
    assert!(q4_paths.contains(&"mmproj-model-f16.gguf"));
    assert!(q4_paths.contains(&"config.json"));
    assert!(!q4_paths.contains(&"qwen3-Q8_0.gguf"));

    assert!(select_repo_files(&tree, Some("Q99_NONE")).is_err());
    Ok(())
}

#[tokio::test]
async fn pull_repo_hf_and_modelscope_pull_shards_companions_and_report_progress()
-> Result<(), Box<dyn std::error::Error>> {
    let files_map = Arc::new(std::collections::HashMap::from([
        ("config.json".to_owned(), br#"{"model_type":"qwen3"}"#.to_vec()),
        ("tokenizer.json".to_owned(), br#"{"version":"1.0"}"#.to_vec()),
        ("mmproj-f16.gguf".to_owned(), b"MMPROJ".to_vec()),
        ("model-Q4_K_M.gguf".to_owned(), b"GGUF_Q4_WEIGHTS".to_vec()),
        ("model-Q8_0.gguf".to_owned(), b"GGUF_Q8_WEIGHTS".to_vec()),
        ("README.md".to_owned(), b"ignored".to_vec()),
    ]));
    let map_srv = Arc::clone(&files_map);

    let (base_url, server) = spawn_http_mock(move |path, _range| {
        if path.starts_with("/api/models/org/qwen-gguf/tree/main") {
            let body = br#"[
                {"type":"file","path":"config.json","size":22},
                {"type":"file","path":"tokenizer.json","size":17},
                {"type":"file","path":"mmproj-f16.gguf","size":6},
                {"type":"file","path":"model-Q4_K_M.gguf","size":15},
                {"type":"file","path":"model-Q8_0.gguf","size":15},
                {"type":"file","path":"README.md","size":7}
            ]"#
            .to_vec();
            return (200, Vec::new(), body);
        }
        if path.starts_with("/api/v1/models/org/qwen-gguf/repo/files") {
            let body = br#"{"Data":{"Files":[
                {"Path":"config.json","Type":"blob","Size":22},
                {"Path":"model-Q4_K_M.gguf","Type":"blob","Size":15},
                {"Path":"model-Q8_0.gguf","Type":"blob","Size":15}
            ]}}"#
            .to_vec();
            return (200, Vec::new(), body);
        }
        if let Some(rel) = path.strip_prefix("/org/qwen-gguf/resolve/main/")
            && let Some(data) = map_srv.get(rel)
        {
            return (200, Vec::new(), data.clone());
        }
        if let Some(rel) = path.strip_prefix("/models/org/qwen-gguf/resolve/master/")
            && let Some(data) = map_srv.get(rel)
        {
            return (200, Vec::new(), data.clone());
        }
        (404, Vec::new(), Vec::new())
    })
    .await?;

    let tmp = tempfile::tempdir()?;
    let hf_out = tmp.path().join("hf_repo");
    let events = Arc::new(std::sync::Mutex::new(Vec::<RepoPullProgress>::new()));
    let events_cb = Arc::clone(&events);

    let hf_report = pull_repo_with_options(
        &PullRepoRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/qwen-gguf".to_owned(),
            file: None,
            out_dir: hf_out.clone(),
            sha256: None,
            revision: None,
            endpoint_override: Some(base_url.clone()),
        },
        None,
        PullRepoOptions {
            pull_options: PullOptions::default(),
            repo_progress: Some(Arc::new(move |p| {
                if let Ok(mut g) = events_cb.lock() {
                    g.push(p);
                }
            })),
        },
    )
    .await?;
    assert_eq!(hf_report.files.len(), 5);
    assert!(hf_out.join("config.json").is_file());
    assert!(hf_out.join("tokenizer.json").is_file());
    assert!(hf_out.join("mmproj-f16.gguf").is_file());
    assert!(hf_out.join("model-Q4_K_M.gguf").is_file());
    assert!(hf_out.join("model-Q8_0.gguf").is_file());
    assert!(!hf_out.join("README.md").exists());
    let recorded = events.lock().map_err(|_| "mutex poisoned")?.clone();
    assert!(!recorded.is_empty());
    assert_eq!(
        recorded.last().map(|p| p.overall_downloaded_bytes),
        Some(hf_report.total_bytes_written)
    );

    let ms_out = tmp.path().join("ms_q4");
    let ms_report = pull_repo_with_options(
        &PullRepoRequest {
            source: ModelPullSource::ModelScope,
            repo: "org/qwen-gguf".to_owned(),
            file: Some("Q4_K_M".to_owned()),
            out_dir: ms_out.clone(),
            sha256: None,
            revision: None,
            endpoint_override: Some(base_url),
        },
        None,
        PullRepoOptions::default(),
    )
    .await?;
    assert_eq!(ms_report.files.len(), 2);
    assert!(ms_out.join("config.json").is_file());
    assert!(ms_out.join("model-Q4_K_M.gguf").is_file());
    assert!(!ms_out.join("model-Q8_0.gguf").exists());

    server.abort();
    Ok(())
}
