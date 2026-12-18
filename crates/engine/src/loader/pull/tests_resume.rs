use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[tokio::test]
async fn http_pull_if_range_hit_resumes_206_and_cleans_part_meta()
-> Result<(), Box<dyn std::error::Error>> {
    let full_payload: Vec<u8> = b"0123456789abcdef-if-range-hit-payload-end".to_vec();
    let full_sha = hex_encode(&Sha256::digest(&full_payload));
    let etag_v1 = "\"etag-v1\"".to_owned();
    let observed_if_ranges = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");

    let payload_srv = full_payload.clone();
    let etag_srv = etag_v1.clone();
    let obs_srv = Arc::clone(&observed_if_ranges);
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let payload_srv = payload_srv.clone();
            let etag_srv = etag_srv.clone();
            let obs_srv = Arc::clone(&obs_srv);
            tokio::spawn(async move {
                let mut buf = [0_u8; 4096];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let mut range_hdr = String::new();
                let mut if_range_hdr = String::new();
                for line in req.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("range") {
                            range_hdr = v.trim().to_owned();
                        } else if k.trim().eq_ignore_ascii_case("if-range") {
                            if_range_hdr = v.trim().to_owned();
                        }
                    }
                }
                if let Ok(mut guard) = obs_srv.lock() {
                    guard.push(if_range_hdr.clone());
                }

                if let Some(offset) = range_hdr
                    .strip_prefix("bytes=")
                    .and_then(|s| s.strip_suffix('-'))
                    .and_then(|s| s.parse::<usize>().ok())
                    && if_range_hdr == etag_srv
                    && offset < payload_srv.len()
                {
                    let body = &payload_srv[offset..];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        offset,
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        etag_srv
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.write_all(body).await;
                    return;
                }

                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len(),
                    etag_srv
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.write_all(&payload_srv).await;
            });
        }
    });

    let tmp = tempfile::tempdir()?;
    let out_dir = tmp.path().join("if_range_hit");
    std::fs::create_dir_all(&out_dir)?;

    let expected_url = format!("{base_url}/org/repo/resolve/main/weights.prism");
    std::fs::write(out_dir.join("weights.prism.part"), &full_payload[..16])?;
    write_part_meta(
        &out_dir.join("weights.prism.part.meta"),
        &PartMeta {
            etag: Some(etag_v1.clone()),
            last_modified: None,
            total_bytes: Some(full_payload.len() as u64),
            url: expected_url,
        },
    )?;

    let report = pull_model_file_with_base_url_and_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/repo".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: out_dir.clone(),
            sha256: Some(full_sha),
            revision: None,
        },
        Some(&base_url),
        None,
        PullOptions::default(),
    )
    .await?;

    assert!(report.verified);
    assert_eq!(report.resumed_from_bytes, 16);
    assert_eq!(report.bytes_written, full_payload.len() as u64);
    assert_eq!(std::fs::read(out_dir.join("weights.prism"))?, full_payload);
    assert!(!out_dir.join("weights.prism.part").exists());
    assert!(!out_dir.join("weights.prism.part.meta").exists());

    let seen = observed_if_ranges
        .lock()
        .map_err(|_| "mutex poisoned")?
        .clone();
    assert_eq!(seen, vec![etag_v1]);

    server.abort();
    Ok(())
}

#[tokio::test]
async fn http_pull_if_range_miss_returns_200_truncates_and_rewrites_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let new_payload: Vec<u8> = b"new-model-weights-v2-completely-replaced".to_vec();
    let new_sha = hex_encode(&Sha256::digest(&new_payload));
    let old_etag = "\"etag-v1\"".to_owned();
    let new_etag = "\"etag-v2\"".to_owned();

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
                let mut if_range_hdr = String::new();
                for line in req.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("if-range")
                    {
                        if_range_hdr = v.trim().to_owned();
                    }
                }

                // Server rejects stale If-Range by returning full 200 OK with new ETag.
                assert_ne!(if_range_hdr, new_etag_srv);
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
    let out_dir = tmp.path().join("if_range_miss");
    std::fs::create_dir_all(&out_dir)?;

    let expected_url = format!("{base_url}/org/repo/resolve/main/weights.prism");
    // Write stale junk bytes from an older version longer/different than v2 prefix.
    std::fs::write(
        out_dir.join("weights.prism.part"),
        b"STALE-OLD-JUNK-PREFIX-MUST-BE-TRUNCATED",
    )?;
    write_part_meta(
        &out_dir.join("weights.prism.part.meta"),
        &PartMeta {
            etag: Some(old_etag),
            last_modified: None,
            total_bytes: Some(128),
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
    assert_eq!(report.bytes_written, new_payload.len() as u64);
    assert_eq!(std::fs::read(out_dir.join("weights.prism"))?, new_payload);
    assert!(!out_dir.join("weights.prism.part").exists());
    assert!(!out_dir.join("weights.prism.part.meta").exists());

    server.abort();
    Ok(())
}

#[tokio::test]
async fn http_pull_stream_idle_timeout_fails_fast_and_preserves_part_for_resume()
-> Result<(), Box<dyn std::error::Error>> {
    let full_payload: Vec<u8> = b"first-half-chunk--second-half-chunk".to_vec();
    let full_sha = hex_encode(&Sha256::digest(&full_payload));
    let split_at = 18usize;
    let etag_v1 = "\"stream-v1\"".to_owned();

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");

    let (hold_tx, _hold_rx) = tokio::sync::watch::channel(false);
    let payload_srv = full_payload.clone();
    let etag_srv = etag_v1.clone();
    let server = tokio::spawn(async move {
        let mut hold_rx = hold_tx.subscribe();
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let payload_srv = payload_srv.clone();
            let etag_srv = etag_srv.clone();
            let mut rx = hold_rx.clone();
            tokio::spawn(async move {
                let mut buf = [0_u8; 4096];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let mut range_hdr = String::new();
                let mut if_range_hdr = String::new();
                for line in req.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("range") {
                            range_hdr = v.trim().to_owned();
                        } else if k.trim().eq_ignore_ascii_case("if-range") {
                            if_range_hdr = v.trim().to_owned();
                        }
                    }
                }

                if let Some(offset) = range_hdr
                    .strip_prefix("bytes=")
                    .and_then(|s| s.strip_suffix('-'))
                    .and_then(|s| s.parse::<usize>().ok())
                    && if_range_hdr == etag_srv
                {
                    let body = &payload_srv[offset..];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        offset,
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        etag_srv
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.write_all(body).await;
                    return;
                }

                // Initial request: send headers + first half, then stall indefinitely until dropped.
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len(),
                    etag_srv
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.write_all(&payload_srv[..split_at]).await;
                let _ = stream.flush().await;
                let _ = rx.changed().await;
            });
            hold_rx = hold_rx.clone();
        }
    });

    let tmp = tempfile::tempdir()?;
    let out_dir = tmp.path().join("idle_timeout");
    let req = PullRequest {
        source: ModelPullSource::HuggingFace,
        repo: "org/repo".to_owned(),
        file: "weights.prism".to_owned(),
        out_dir: out_dir.clone(),
        sha256: Some(full_sha),
        revision: None,
    };

    let err = pull_model_file_with_base_url_and_options(
        &req,
        Some(&base_url),
        None,
        PullOptions {
            read_idle_timeout: Duration::from_millis(150),
            progress: None,
            cancel: None,
        },
    )
    .await
    .err()
    .ok_or("stalled stream must hit idle timeout")?;
    assert!(matches!(err, InferError::InvalidArtifact(_)));
    assert!(err.to_string().contains("idle timeout"));
    assert!(!out_dir.join("weights.prism").exists());
    assert_eq!(
        std::fs::read(out_dir.join("weights.prism.part"))?,
        &full_payload[..split_at]
    );
    assert!(out_dir.join("weights.prism.part.meta").exists());

    // Subsequent pull resumes cleanly via If-Range + 206 and removes sidecar files.
    let report = pull_model_file_with_base_url_and_options(
        &req,
        Some(&base_url),
        None,
        PullOptions {
            read_idle_timeout: Duration::from_millis(500),
            progress: None,
            cancel: None,
        },
    )
    .await?;
    assert!(report.verified);
    assert_eq!(report.resumed_from_bytes, split_at as u64);
    assert_eq!(std::fs::read(out_dir.join("weights.prism"))?, full_payload);
    assert!(!out_dir.join("weights.prism.part").exists());
    assert!(!out_dir.join("weights.prism.part.meta").exists());

    server.abort();
    Ok(())
}

#[tokio::test]
async fn http_pull_reports_monotonic_progress_and_supports_cancellation()
-> Result<(), Box<dyn std::error::Error>> {
    let full_payload: Vec<u8> = b"chunk-1-payload--chunk-2-payload--chunk-3-payload".to_vec();
    let full_sha = hex_encode(&Sha256::digest(&full_payload));
    let etag_v1 = "\"prog-v1\"".to_owned();

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");

    let (chunk_gate_tx, chunk_gate_rx) = tokio::sync::mpsc::channel::<()>(4);
    let gate_rx = Arc::new(tokio::sync::Mutex::new(chunk_gate_rx));
    let payload_srv = full_payload.clone();
    let etag_srv = etag_v1.clone();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let payload_srv = payload_srv.clone();
            let etag_srv = etag_srv.clone();
            let gate_rx = Arc::clone(&gate_rx);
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
                    let body = &payload_srv[offset..];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        offset,
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        etag_srv
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.write_all(body).await;
                    return;
                }

                // Send chunked transfer encoding gated by channel so each chunk is delivered separately.
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len(),
                    etag_srv
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.flush().await;
                for piece in payload_srv.chunks(17) {
                    let mut rx = gate_rx.lock().await;
                    if rx.recv().await.is_none() {
                        break;
                    }
                    drop(rx);
                    if stream.write_all(piece).await.is_err() {
                        break;
                    }
                    let _ = stream.flush().await;
                }
            });
        }
    });

    let tmp = tempfile::tempdir()?;

    // 1. Pre-cancelled request via pull_model_file_with_options fails immediately.
    let pre_cancel = Arc::new(AtomicBool::new(true));
    let pre_err = pull_model_file_with_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/repo".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: tmp.path().join("pre_cancel"),
            sha256: None,
            revision: None,
        },
        None,
        PullOptions {
            read_idle_timeout: Duration::from_secs(5),
            progress: None,
            cancel: Some(pre_cancel),
        },
    )
    .await
    .err()
    .ok_or("pre-cancelled pull must fail")?;
    assert!(matches!(pre_err, InferError::Cancelled));

    // 2. Monotonic progress callbacks across multiple chunks.
    let out_prog = tmp.path().join("progress");
    let events = Arc::new(std::sync::Mutex::new(Vec::<PullProgress>::new()));
    let events_cb = Arc::clone(&events);
    let gate_tx_clone = chunk_gate_tx.clone();
    let progress_cb: Arc<dyn Fn(PullProgress) + Send + Sync> = Arc::new(move |p| {
        if let Ok(mut guard) = events_cb.lock() {
            guard.push(p);
        }
        let _ = gate_tx_clone.try_send(());
    });
    // Release the first chunk to start the stream.
    chunk_gate_tx.send(()).await?;

    let report = pull_model_file_with_base_url_and_options(
        &PullRequest {
            source: ModelPullSource::HuggingFace,
            repo: "org/repo".to_owned(),
            file: "weights.prism".to_owned(),
            out_dir: out_prog.clone(),
            sha256: Some(full_sha.clone()),
            revision: None,
        },
        Some(&base_url),
        None,
        PullOptions {
            read_idle_timeout: Duration::from_secs(5),
            progress: Some(progress_cb),
            cancel: None,
        },
    )
    .await?;
    assert!(report.verified);
    assert_eq!(std::fs::read(out_prog.join("weights.prism"))?, full_payload);
    let recorded = events.lock().map_err(|_| "mutex poisoned")?.clone();
    assert!(recorded.len() >= 2, "expected multiple progress events, got {recorded:?}");
    assert!(recorded.windows(2).all(|w| w[0].downloaded_bytes < w[1].downloaded_bytes));
    assert_eq!(
        recorded.last().copied(),
        Some(PullProgress {
            downloaded_bytes: full_payload.len() as u64,
            total_bytes: Some(full_payload.len() as u64),
        })
    );

    // 3. Mid-stream cooperative cancellation via AtomicBool preserves .part/.part.meta and resumes.
    let out_cancel = tmp.path().join("mid_cancel");
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_cb_flag = Arc::clone(&cancel_flag);
    let cancel_events = Arc::new(std::sync::Mutex::new(Vec::<PullProgress>::new()));
    let cancel_events_cb = Arc::clone(&cancel_events);
    let cancel_progress: Arc<dyn Fn(PullProgress) + Send + Sync> = Arc::new(move |p| {
        if let Ok(mut guard) = cancel_events_cb.lock() {
            guard.push(p);
        }
        cancel_cb_flag.store(true, Ordering::Release);
    });
    // Drain any leftover tokens in gate before releasing one chunk.
    let _ = chunk_gate_tx.send(()).await;
    let cancel_req = PullRequest {
        source: ModelPullSource::HuggingFace,
        repo: "org/repo".to_owned(),
        file: "weights.prism".to_owned(),
        out_dir: out_cancel.clone(),
        sha256: Some(full_sha),
        revision: None,
    };
    let cancel_err = pull_model_file_with_base_url_and_options(
        &cancel_req,
        Some(&base_url),
        None,
        PullOptions {
            read_idle_timeout: Duration::from_secs(5),
            progress: Some(cancel_progress),
            cancel: Some(cancel_flag),
        },
    )
    .await
    .err()
    .ok_or("mid-stream cancel must return InferError::Cancelled")?;
    assert!(matches!(cancel_err, InferError::Cancelled));
    assert!(!out_cancel.join("weights.prism").exists());
    assert!(out_cancel.join("weights.prism.part").exists());
    assert!(out_cancel.join("weights.prism.part.meta").exists());

    let resume_report = pull_model_file_with_base_url_and_options(
        &cancel_req,
        Some(&base_url),
        None,
        PullOptions::default(),
    )
    .await?;
    assert!(resume_report.verified);
    assert!(resume_report.resumed_from_bytes > 0);
    assert_eq!(
        std::fs::read(out_cancel.join("weights.prism"))?,
        full_payload
    );
    assert!(!out_cancel.join("weights.prism.part").exists());
    assert!(!out_cancel.join("weights.prism.part.meta").exists());

    server.abort();
    Ok(())
}
