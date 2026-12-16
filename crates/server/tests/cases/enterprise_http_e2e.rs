use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::http::StatusCode;
use axum::routing::post;
use prism_engine::scheduler::RequestLane;
use prism_protocol::{ApiKeyRole, EnterpriseConfig, SpilloverConfig, StaticApiKeyConfig};
use prism_server::adapter::http::{AppState, build_router};
use prism_server::domain::{BatchObject, FileObject, ServerError, SpilloverTrigger};
use prism_server::infra::enterprise::EnterpriseRuntime;
use prism_server::infra::enterprise::spillover::SpilloverClient;
use serde::Serialize;
use tokio::net::TcpListener;

use crate::common::{TestResult, load_tiny_pool, sha256_hex, write_tiny_qwen3_dir};

#[derive(Serialize)]
struct ChatMessageDto<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct ChatPayloadDto<'a> {
    model: &'a str,
    messages: Vec<ChatMessageDto<'a>>,
    max_tokens: usize,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
}

#[derive(Serialize)]
struct FileUploadDto<'a> {
    filename: &'a str,
    purpose: &'a str,
    content: String,
}

#[derive(Serialize)]
struct CreateBatchDto<'a> {
    input_file_id: &'a str,
    endpoint: &'a str,
}

#[derive(Serialize)]
struct BatchJobLineDto<'a> {
    custom_id: &'a str,
    body: ChatPayloadDto<'a>,
}

#[tokio::test]
async fn phase2d_enterprise_http_audit_dashboard_and_auth() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    let pool = load_tiny_pool(&model_dir, "p2d-qwen")?;

    let valid_key = "p2d-secret-key-001";
    let inf_key = "p2d-inference-key-003";
    let ops_key = "p2d-ops-key-002";
    let cfg = EnterpriseConfig {
        audit_headers: true,
        pii_redaction: true,
        exact_cache_mb: 4,
        batch_dir: None,
        vegas_ttft_control: true,
        spillover: SpilloverConfig::default(),
        api_keys: vec![
            StaticApiKeyConfig {
                key_sha256: sha256_hex(valid_key.as_bytes()),
                role: ApiKeyRole::Inference,
                scope: "p2d-qa".to_owned(),
                rpm_limit: 3,
                tpm_limit: 100_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            },
            StaticApiKeyConfig {
                key_sha256: sha256_hex(inf_key.as_bytes()),
                role: ApiKeyRole::Inference,
                scope: "p2d-inf".to_owned(),
                rpm_limit: 20,
                tpm_limit: 100_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            },
            StaticApiKeyConfig {
                key_sha256: sha256_hex(ops_key.as_bytes()),
                role: ApiKeyRole::Admin,
                scope: "p2d-ops".to_owned(),
                rpm_limit: 20,
                tpm_limit: 100_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            },
        ],
        studio_allowed_roots: Vec::new(),
    };
    let state = AppState::with_enterprise(pool, 4, 16, 5_000, EnterpriseRuntime::new(cfg, None, 4));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    let base = format!("http://{addr}");
    prism_engine::loader::pull::ensure_rustls_provider();
    let client = reqwest::Client::new();

    let chat_payload = ChatPayloadDto {
        model: "p2d-qwen",
        messages: vec![ChatMessageDto {
            role: "user",
            content: "hello world",
        }],
        max_tokens: 3,
        temperature: 0.0,
        seed: Some(7),
    };

    // 1. Invalid / missing API key -> 401
    let unauth = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", "Bearer wrong-key")
        .json(&chat_payload)
        .send()
        .await?;
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Valid key #1 (Miss) + audit headers (X-Prism-Zeroized: false, X-Prism-Disk-Write-Bytes: 0)
    let ok1 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {valid_key}"))
        .header("X-Prism-Cache-Salt", "p2d-salt")
        .json(&chat_payload)
        .send()
        .await?;
    assert_eq!(ok1.status(), StatusCode::OK);
    assert_eq!(
        ok1.headers().get("x-prism-zeroized").and_then(|v| v.to_str().ok()),
        Some("false")
    );
    assert_eq!(
        ok1.headers()
            .get("x-prism-disk-write-bytes")
            .and_then(|v| v.to_str().ok()),
        Some("0")
    );
    assert_eq!(
        ok1.headers()
            .get("x-prism-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );

    // 3. Valid key #2 (Hit)
    let ok2 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {valid_key}"))
        .header("X-Prism-Cache-Salt", "p2d-salt")
        .json(&chat_payload)
        .send()
        .await?;
    assert_eq!(ok2.status(), StatusCode::OK);
    assert_eq!(
        ok2.headers()
            .get("x-prism-cache-status")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );

    // 4. Valid key #3 with X-Prism-No-Disk-Cache: true -> Bypass + X-Prism-Zeroized: true
    let ok3 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {valid_key}"))
        .header("X-Prism-Cache-Salt", "p2d-salt")
        .header("X-Prism-No-Disk-Cache", "true")
        .json(&chat_payload)
        .send()
        .await?;
    assert_eq!(ok3.status(), StatusCode::OK);
    assert_eq!(
        ok3.headers().get("x-prism-zeroized").and_then(|v| v.to_str().ok()),
        Some("true")
    );
    assert_eq!(
        ok3.headers()
            .get("x-prism-disk-write-bytes")
            .and_then(|v| v.to_str().ok()),
        Some("0")
    );

    // 5. Request #4 exceeds rpm_limit=3 -> 429 + Retry-After
    let rate_limited = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {valid_key}"))
        .json(&chat_payload)
        .send()
        .await?;
    assert_eq!(rate_limited.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(rate_limited.headers().get("retry-after").is_some());

    // 6. Auth required on /dashboard/api/snapshot, /metrics, /v1/models, /admin/v1/topology;
    //    static /dashboard, /assets/*, and GET / redirect remain accessible without auth.
    for protected in [
        "/dashboard/api/snapshot",
        "/metrics",
        "/v1/models",
        "/admin/v1/topology",
    ] {
        let unauth_resp = client.get(format!("{base}{protected}")).send().await?;
        assert_eq!(
            unauth_resp.status(),
            StatusCode::UNAUTHORIZED,
            "expected 401 on unauthenticated {protected}"
        );
    }

    let no_redirect_client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let root_resp = no_redirect_client.get(format!("{base}/")).send().await?;
    assert_eq!(root_resp.status(), StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(
        root_resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/dashboard")
    );

    let dash_resp = client.get(format!("{base}/dashboard")).send().await?;
    assert_eq!(dash_resp.status(), StatusCode::OK);
    let ct = dash_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    assert!(ct.contains("text/html"), "unexpected content-type: {ct}");
    let dash_html = dash_resp.text().await?;
    assert!(dash_html.contains("prism-infer"));
    #[cfg(feature = "embed-web-ui")]
    assert!(dash_html.contains("id=\"root\""));
    #[cfg(not(feature = "embed-web-ui"))]
    {
        assert!(dash_html.contains("Telemetry Dashboard"));
        assert!(dash_html.contains("/dashboard/api/snapshot"));
    }

    let nested_spa = client
        .get(format!("{base}/dashboard/models/p2d-qwen"))
        .send()
        .await?;
    assert_eq!(nested_spa.status(), StatusCode::OK);

    let missing_nested_asset = client
        .get(format!("{base}/dashboard/nested/route/assets/missing-index.js"))
        .send()
        .await?;
    assert_eq!(missing_nested_asset.status(), StatusCode::NOT_FOUND);

    let missing_root_asset = client
        .get(format!("{base}/assets/missing-index.js"))
        .send()
        .await?;
    assert_eq!(missing_root_asset.status(), StatusCode::NOT_FOUND);

    // Role check: inference key cannot access /admin/v1/* (403), admin key can (200)
    let inf_models = client
        .get(format!("{base}/v1/models"))
        .header("Authorization", format!("Bearer {inf_key}"))
        .send()
        .await?;
    assert_eq!(inf_models.status(), StatusCode::OK);
    let inf_admin = client
        .get(format!("{base}/admin/v1/topology"))
        .header("Authorization", format!("Bearer {inf_key}"))
        .send()
        .await?;
    assert_eq!(inf_admin.status(), StatusCode::FORBIDDEN);
    let ops_admin = client
        .get(format!("{base}/admin/v1/topology"))
        .header("Authorization", format!("Bearer {ops_key}"))
        .send()
        .await?;
    assert_eq!(ops_admin.status(), StatusCode::OK);

    let snap_resp = client
        .get(format!("{base}/dashboard/api/snapshot"))
        .header("Authorization", format!("Bearer {ops_key}"))
        .send()
        .await?;
    assert_eq!(snap_resp.status(), StatusCode::OK);
    let snap_json: serde_json::Value = snap_resp.json().await?;
    assert!(snap_json.get("engine_version").is_some());
    assert!(snap_json.get("tiers").is_some());
    assert!(snap_json.get("telemetry").is_some());
    assert!(snap_json.get("vegas").is_some());
    assert_eq!(
        snap_json
            .pointer("/exact_cache/hits")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );

    let metrics_resp = client
        .get(format!("{base}/metrics"))
        .header("Authorization", format!("Bearer {ops_key}"))
        .send()
        .await?;
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_txt = metrics_resp.text().await?;
    assert!(metrics_txt.contains("prism_infer_ttft_seconds_bucket"));
    assert!(metrics_txt.contains("prism_infer_tpot_seconds_bucket"));
    assert!(metrics_txt.contains("prism_infer_exact_cache_hits_total 1"));

    server.abort();
    Ok(())
}

#[tokio::test]
async fn phase2d_enterprise_spillover_fail_closed_security() -> TestResult {
    let upstream_hits = Arc::new(AtomicUsize::new(0));
    let hits_for_route = Arc::clone(&upstream_hits);
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let hits = Arc::clone(&hits_for_route);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, r#"{"id":"upstream-ok"}"#)
            }
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await?;
    let up_addr = up_listener.local_addr()?;
    let up_server = tokio::spawn(async move {
        let _ = axum::serve(up_listener, upstream_app).await;
    });

    let spillover = SpilloverClient::new(
        SpilloverConfig {
            enabled: true,
            base_url: format!("http://{up_addr}"),
            api_key_env: String::new(),
            timeout_ms: 5_000,
        },
        Some("spillover-token".to_owned()),
    );

    let blocked = spillover
        .try_forward(
            SpilloverTrigger::QueueSaturated,
            true,
            false,
            "/v1/chat/completions",
            br#"{"model":"qwen3","messages":[]}"#,
            false,
        )
        .await
        .err()
        .ok_or("no_disk_cache=true must Fail-Closed with 403")?;
    assert!(
        matches!(blocked, ServerError::SpilloverBlocked { status_code: 403, .. }),
        "unexpected error: {blocked}"
    );
    assert_eq!(
        upstream_hits.load(Ordering::SeqCst),
        0,
        "confidential request must NEVER leave the host"
    );
    assert_eq!(spillover.snapshot().requests_rejected_confidential, 1);

    // Non-confidential spillover succeeds
    let forwarded = spillover
        .try_forward(
            SpilloverTrigger::WakeWindowTimeout,
            false,
            false,
            "/v1/chat/completions",
            br#"{"model":"qwen3","messages":[]}"#,
            false,
        )
        .await
        .map_err(|_| "non-confidential spillover should forward")?
        .ok_or("expected upstream response")?;
    assert_eq!(forwarded.status_code, 200);
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 1);

    up_server.abort();
    Ok(())
}

#[tokio::test]
async fn phase2d_enterprise_local_batches_http_and_confidential_reject() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches_root");
    std::fs::create_dir_all(&model_dir)?;
    write_tiny_qwen3_dir(&model_dir)?;
    let pool = load_tiny_pool(&model_dir, "batch-qwen")?;

    let cfg = EnterpriseConfig {
        audit_headers: true,
        pii_redaction: false,
        exact_cache_mb: 0,
        batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
        vegas_ttft_control: true,
        spillover: SpilloverConfig::default(),
        api_keys: Vec::new(),
        studio_allowed_roots: Vec::new(),
    };
    let state = AppState::with_enterprise(pool, 1, 8, 5_000, EnterpriseRuntime::new(cfg, None, 1));
    let vegas_ctrl = Arc::clone(&state.enterprise.vegas);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    let base = format!("http://{addr}");
    prism_engine::loader::pull::ensure_rustls_provider();
    let client = reqwest::Client::new();

    // X-Prism-No-Disk-Cache: true MUST reject /v1/files & /v1/batches disk persistence with 403
    let conf_file = client
        .post(format!("{base}/v1/files"))
        .header("X-Prism-No-Disk-Cache", "true")
        .json(&FileUploadDto {
            filename: "secret.jsonl",
            purpose: "batch",
            content: "{}\n".to_owned(),
        })
        .send()
        .await?;
    assert_eq!(conf_file.status(), StatusCode::FORBIDDEN);

    let conf_batch = client
        .post(format!("{base}/v1/batches"))
        .header("X-Prism-No-Disk-Cache", "true")
        .json(&CreateBatchDto {
            input_file_id: "file_dummy",
            endpoint: "/v1/chat/completions",
        })
        .send()
        .await?;
    assert_eq!(conf_batch.status(), StatusCode::FORBIDDEN);

    // Upload real JSONL file
    let job_line = serde_json::to_string(&BatchJobLineDto {
        custom_id: "req-cancel-1",
        body: ChatPayloadDto {
            model: "batch-qwen",
            messages: vec![ChatMessageDto {
                role: "user",
                content: "hello",
            }],
            max_tokens: 2,
            temperature: 0.0,
            seed: None,
        },
    })?;
    let up_resp = client
        .post(format!("{base}/v1/files"))
        .json(&FileUploadDto {
            filename: "cancel_test.jsonl",
            purpose: "batch",
            content: format!("{job_line}\n"),
        })
        .send()
        .await?;
    assert_eq!(up_resp.status(), StatusCode::OK);
    let uploaded: FileObject = up_resp.json().await?;
    assert!(batch_dir.join("files").join(format!("{}.jsonl", uploaded.id)).is_file());

    // Hold the single Vegas batch window slot so the spawned batch job stays paused in `in_progress`
    let held_batch_lease = vegas_ctrl.try_acquire_lane(RequestLane::Batch)?;
    let create_resp = client
        .post(format!("{base}/v1/batches"))
        .json(&CreateBatchDto {
            input_file_id: &uploaded.id,
            endpoint: "/v1/chat/completions",
        })
        .send()
        .await?;
    assert_eq!(create_resp.status(), StatusCode::OK);
    let created: BatchObject = create_resp.json().await?;
    assert_eq!(created.status, "validating");

    // Wait briefly for worker task to transition to in_progress (blocked on held_batch_lease)
    let start_wait = Instant::now();
    loop {
        let polled: BatchObject = client
            .get(format!("{base}/v1/batches/{}", created.id))
            .send()
            .await?
            .json()
            .await?;
        if polled.status == "in_progress" {
            break;
        }
        if start_wait.elapsed() > Duration::from_secs(3) {
            return Err(format!("batch failed to enter in_progress: {polled:?}").into());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Cancel via /v1/batches/{id}/cancel
    let cancel_resp = client
        .post(format!("{base}/v1/batches/{}/cancel", created.id))
        .send()
        .await?;
    assert_eq!(cancel_resp.status(), StatusCode::OK);
    let cancelling: BatchObject = cancel_resp.json().await?;
    assert!(
        cancelling.status == "cancelling" || cancelling.status == "cancelled",
        "unexpected cancel status: {}",
        cancelling.status
    );

    drop(held_batch_lease);

    // Poll until terminal `cancelled` state is persisted on disk
    let cancel_deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let polled: BatchObject = client
            .get(format!("{base}/v1/batches/{}", created.id))
            .send()
            .await?
            .json()
            .await?;
        if polled.status == "cancelled" {
            assert!(polled.cancelled_at.is_some());
            assert_eq!(polled.request_counts.completed, 0);
            break;
        }
        if Instant::now() >= cancel_deadline {
            return Err(format!("batch did not transition to cancelled: {polled:?}").into());
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    server.abort();
    Ok(())
}
