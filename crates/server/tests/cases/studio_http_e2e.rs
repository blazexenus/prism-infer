use std::time::{Duration, Instant};

use axum::http::StatusCode;
use prism_protocol::{
    ApiKeyRole, EngineRuntimeStatus, EnterpriseConfig, KvCacheDtype, ModelPullSource, ModelSpec,
    ModelTaskKind, QuantizationMode, ReconcileModelState, ReconcileModelTarget,
    ReconcileModelsRequest, ResidencyMode, ResidencySwitchRequest, SpilloverConfig,
    StaticApiKeyConfig,
};
use prism_server::adapter::http::openapi::build_openapi_json;
use prism_server::adapter::http::{AppState, build_router};
use prism_server::domain::{
    ScanModelsRequest, ScanModelsResponse, ScannedModelFormat, StartPackJobRequest,
    StartPullJobRequest, StudioJobKind, StudioJobListResponse, StudioJobRecord, StudioJobStatus,
    StudioRuntimeOverviewResponse, UnloadModelResponse,
};
use prism_server::infra::enterprise::EnterpriseRuntime;
use tokio::net::TcpListener;

use crate::common::{TestResult, load_tiny_pool, sha256_hex, write_tiny_qwen3_dir};

#[tokio::test]
async fn studio_control_plane_scan_runtime_jobs_and_openapi_e2e() -> TestResult {
    prism_engine::loader::pull::ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let active_model_dir = tmp.path().join("active-qwen");
    std::fs::create_dir_all(&active_model_dir)?;
    write_tiny_qwen3_dir(&active_model_dir)?;
    let pool = load_tiny_pool(&active_model_dir, "studio-qwen")?;

    let scan_root = tmp.path().join("scan-root");
    let st_dir = scan_root.join("bge-embed-small");
    let gguf_split_dir = scan_root.join("qwen3-vl-8b");
    std::fs::create_dir_all(&st_dir)?;
    std::fs::create_dir_all(&gguf_split_dir)?;

    write_tiny_qwen3_dir(&st_dir)?;
    let st_size = std::fs::metadata(st_dir.join("model.safetensors"))?.len();

    std::fs::write(scan_root.join("qwen3-4b.gguf"), vec![0x47_u8; 128])?;
    std::fs::write(scan_root.join("mmproj-vision.gguf"), vec![0x4D_u8; 64])?;
    std::fs::write(scan_root.join("bge-rerank-v2.prism"), vec![0x50_u8; 256])?;

    std::fs::write(
        gguf_split_dir.join("qwen3-vl-8b-00001-of-00002.gguf"),
        vec![0x47_u8; 300],
    )?;
    std::fs::write(
        gguf_split_dir.join("qwen3-vl-8b-00002-of-00002.gguf"),
        vec![0x47_u8; 200],
    )?;
    std::fs::write(
        gguf_split_dir.join("mmproj-qwen3-vl.gguf"),
        vec![0x4D_u8; 99],
    )?;

    let admin_key = "studio-admin-secret";
    let inference_key = "studio-inference-secret";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            api_keys: vec![
                StaticApiKeyConfig {
                    key_sha256: sha256_hex(admin_key.as_bytes()),
                    role: ApiKeyRole::Admin,
                    scope: "studio-admin".to_owned(),
                    rpm_limit: 120,
                    tpm_limit: 0,
                    max_concurrency: 8,
                    daily_token_limit: 0,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex(inference_key.as_bytes()),
                    role: ApiKeyRole::Inference,
                    scope: "studio-infer".to_owned(),
                    rpm_limit: 120,
                    tpm_limit: 0,
                    max_concurrency: 8,
                    daily_token_limit: 0,
                },
            ],
            spillover: SpilloverConfig::default(),
            ..Default::default()
        },
        None,
        4,
    );
    let state = AppState::with_enterprise(pool, 2, 16, 5_000, ent);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1. Auth guard, role enforcement & CORS/cross-origin protection on Studio routes
    let unauth = client.get(format!("{base}/admin/v1/studio/runtime")).send().await?;
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let inf_models = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(inference_key)
        .send()
        .await?;
    assert_eq!(inf_models.status(), StatusCode::OK);

    let inf_runtime = client
        .get(format!("{base}/admin/v1/studio/runtime"))
        .bearer_auth(inference_key)
        .send()
        .await?;
    assert_eq!(inf_runtime.status(), StatusCode::FORBIDDEN);
    let inf_runtime_body: serde_json::Value = inf_runtime.json().await?;
    assert_eq!(
        inf_runtime_body.pointer("/error/code").and_then(serde_json::Value::as_str),
        Some("insufficient_api_key_role")
    );

    let inf_scan = client
        .post(format!("{base}/admin/v1/studio/scan-models"))
        .bearer_auth(inference_key)
        .json(&ScanModelsRequest {
            dir: scan_root.to_string_lossy().into_owned(),
            max_depth: Some(1),
        })
        .send()
        .await?;
    assert_eq!(inf_scan.status(), StatusCode::FORBIDDEN);

    let evil_preflight = client
        .request(
            reqwest::Method::OPTIONS,
            format!("{base}/admin/v1/studio/scan-models"),
        )
        .header("Origin", "https://evil.example")
        .header("Access-Control-Request-Method", "POST")
        .send()
        .await?;
    assert!(
        evil_preflight
            .headers()
            .get("access-control-allow-origin")
            .is_none()
    );

    let tauri_preflight = client
        .request(
            reqwest::Method::OPTIONS,
            format!("{base}/admin/v1/studio/scan-models"),
        )
        .header("Origin", "tauri://localhost")
        .header("Access-Control-Request-Method", "POST")
        .send()
        .await?;
    assert_eq!(
        tauri_preflight
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("tauri://localhost")
    );

    let evil_scan = client
        .post(format!("{base}/admin/v1/studio/scan-models"))
        .bearer_auth(admin_key)
        .header("Origin", "https://evil.example")
        .json(&ScanModelsRequest {
            dir: scan_root.to_string_lossy().into_owned(),
            max_depth: Some(1),
        })
        .send()
        .await?;
    assert_eq!(evil_scan.status(), StatusCode::FORBIDDEN);
    assert!(
        evil_scan
            .headers()
            .get("access-control-allow-origin")
            .is_none()
    );
    let evil_scan_body: serde_json::Value = evil_scan.json().await?;
    assert_eq!(
        evil_scan_body.pointer("/error/code").and_then(serde_json::Value::as_str),
        Some("cross_origin_admin_blocked")
    );

    let cross_site_runtime = client
        .get(format!("{base}/admin/v1/studio/runtime"))
        .bearer_auth(admin_key)
        .header("Sec-Fetch-Site", "cross-site")
        .send()
        .await?;
    assert_eq!(cross_site_runtime.status(), StatusCode::FORBIDDEN);

    // 2. GET /admin/v1/studio/runtime
    let runtime_resp = client
        .get(format!("{base}/admin/v1/studio/runtime"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(runtime_resp.status(), StatusCode::OK);
    let runtime: StudioRuntimeOverviewResponse = runtime_resp.json().await?;
    assert_eq!(runtime.engine_version, prism_protocol::PRISM_ENGINE_VERSION);
    assert_eq!(runtime.format_version, prism_protocol::PRISM_FORMAT_VERSION);
    assert_eq!(runtime.models.len(), 1);
    assert_eq!(runtime.models[0].model_id, "studio-qwen");
    assert_eq!(runtime.loaded_specs.len(), 1);
    assert_eq!(runtime.loaded_specs[0].id, "studio-qwen");
    assert_eq!(
        runtime.loaded_specs[0].path,
        active_model_dir.to_string_lossy().as_ref()
    );

    // 2b. POST /admin/v1/models/load increments pool WITHOUT unloading existing CLI/studio-qwen model
    let second_spec = ModelSpec {
        id: "studio-qwen-2".to_owned(),
        aliases: Vec::new(),
        path: st_dir.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 128,
        sla_min_kv_tokens: 128,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    };
    let load_resp = client
        .post(format!("{base}/admin/v1/models/load"))
        .bearer_auth(admin_key)
        .json(&ReconcileModelTarget {
            model_id: second_spec.id.clone(),
            spec: second_spec.clone(),
        })
        .send()
        .await?;
    assert_eq!(load_resp.status(), StatusCode::OK);
    let loaded_state: ReconcileModelState = load_resp.json().await?;
    assert_eq!(loaded_state.model_id, "studio-qwen-2");
    assert_eq!(loaded_state.runtime_status, EngineRuntimeStatus::Ready);

    let runtime_after_load: StudioRuntimeOverviewResponse = client
        .get(format!("{base}/admin/v1/studio/runtime"))
        .bearer_auth(admin_key)
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(runtime_after_load.models.len(), 2);
    assert_eq!(runtime_after_load.loaded_specs.len(), 2);
    assert!(
        runtime_after_load
            .loaded_specs
            .iter()
            .any(|s| s.id == "studio-qwen")
    );
    assert!(
        runtime_after_load
            .loaded_specs
            .iter()
            .any(|s| s.id == "studio-qwen-2" && s.path == second_spec.path)
    );

    // 2c. DELETE /admin/v1/models/{model_id} removes only target model & returns 404 for unknown
    let unauth_del = client
        .delete(format!("{base}/admin/v1/models/studio-qwen-2"))
        .send()
        .await?;
    assert_eq!(unauth_del.status(), StatusCode::UNAUTHORIZED);

    let del_missing = client
        .delete(format!("{base}/admin/v1/models/does-not-exist"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(del_missing.status(), StatusCode::NOT_FOUND);

    let del_resp = client
        .delete(format!("{base}/admin/v1/models/studio-qwen-2"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(del_resp.status(), StatusCode::OK);
    let unloaded: UnloadModelResponse = del_resp.json().await?;
    assert_eq!(unloaded.model_id, "studio-qwen-2");
    assert!(unloaded.unloaded);

    let runtime_after_unload: StudioRuntimeOverviewResponse = client
        .get(format!("{base}/admin/v1/studio/runtime"))
        .bearer_auth(admin_key)
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(runtime_after_unload.models.len(), 1);
    assert_eq!(runtime_after_unload.models[0].model_id, "studio-qwen");
    assert_eq!(runtime_after_unload.loaded_specs.len(), 1);
    assert_eq!(runtime_after_unload.loaded_specs[0].id, "studio-qwen");

    // 3. POST /admin/v1/studio/scan-models
    let scan_resp = client
        .post(format!("{base}/admin/v1/studio/scan-models"))
        .bearer_auth(admin_key)
        .json(&ScanModelsRequest {
            dir: scan_root.to_string_lossy().into_owned(),
            max_depth: Some(3),
        })
        .send()
        .await?;
    assert_eq!(scan_resp.status(), StatusCode::OK);
    let scan: ScanModelsResponse = scan_resp.json().await?;
    assert_eq!(scan.entries.len(), 4, "entries: {:?}", scan.entries);
    assert!(
        !scan.entries.iter().any(|e| e.path.contains("mmproj")),
        "mmproj sidecars must never be listed as standalone models: {:?}",
        scan.entries
    );

    let gguf_single = scan
        .entries
        .iter()
        .find(|e| e.suggested_id == "qwen3-4b")
        .ok_or("missing single gguf entry")?;
    assert_eq!(gguf_single.format, ScannedModelFormat::Gguf);
    assert_eq!(gguf_single.size_bytes, 128);
    assert_eq!(gguf_single.suggested_task, ModelTaskKind::Chat);

    let gguf_split = scan
        .entries
        .iter()
        .find(|e| e.suggested_id == "qwen3-vl-8b")
        .ok_or("missing split gguf entry")?;
    assert_eq!(gguf_split.format, ScannedModelFormat::Gguf);
    assert_eq!(gguf_split.size_bytes, 500);
    assert_eq!(gguf_split.suggested_task, ModelTaskKind::ChatMultimodal);

    let st_entry = scan
        .entries
        .iter()
        .find(|e| e.suggested_id == "bge-embed-small")
        .ok_or("missing safetensors entry")?;
    assert_eq!(st_entry.format, ScannedModelFormat::Safetensors);
    assert_eq!(st_entry.size_bytes, st_size);
    assert_eq!(st_entry.suggested_task, ModelTaskKind::Embedding);

    let prism_entry = scan
        .entries
        .iter()
        .find(|e| e.suggested_id == "bge-rerank-v2")
        .ok_or("missing prism entry")?;
    assert_eq!(prism_entry.format, ScannedModelFormat::Prism);
    assert_eq!(prism_entry.size_bytes, 256);
    assert_eq!(prism_entry.suggested_task, ModelTaskKind::Rerank);

    // 4. GET /admin/v1/studio/jobs & 404 on unknown job
    let list_initial: StudioJobListResponse = client
        .get(format!("{base}/admin/v1/studio/jobs"))
        .bearer_auth(admin_key)
        .send()
        .await?
        .json()
        .await?;
    assert!(list_initial.jobs.is_empty());

    let missing_job = client
        .get(format!("{base}/admin/v1/studio/jobs/job-missing"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(missing_job.status(), StatusCode::NOT_FOUND);

    let cancel_missing = client
        .post(format!("{base}/admin/v1/studio/jobs/job-missing/cancel"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(cancel_missing.status(), StatusCode::NOT_FOUND);

    // 5. POST /admin/v1/studio/jobs/pack & poll until completed
    let packed_out = tmp.path().join("packed").join("qwen-tiny.prism");
    let pack_resp = client
        .post(format!("{base}/admin/v1/studio/jobs/pack"))
        .bearer_auth(admin_key)
        .json(&StartPackJobRequest {
            model_dir: st_dir.to_string_lossy().into_owned(),
            output_path: packed_out.to_string_lossy().into_owned(),
            quantization: QuantizationMode::Float,
        })
        .send()
        .await?;
    assert_eq!(pack_resp.status(), StatusCode::ACCEPTED);
    let created_job: StudioJobRecord = pack_resp.json().await?;
    assert_eq!(created_job.kind, StudioJobKind::Pack);

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let job_resp = client
            .get(format!("{base}/admin/v1/studio/jobs/{}", created_job.id))
            .bearer_auth(admin_key)
            .send()
            .await?;
        assert_eq!(job_resp.status(), StatusCode::OK);
        let rec: StudioJobRecord = job_resp.json().await?;
        if rec.status == StudioJobStatus::Completed {
            assert_eq!(rec.progress_pct, Some(100));
            assert!(packed_out.is_file(), "packed .prism output must exist");
            break;
        }
        if rec.status == StudioJobStatus::Failed {
            return Err(format!("pack job failed unexpectedly: {:?}", rec.error).into());
        }
        if Instant::now() >= deadline {
            return Err(format!("pack job timed out: {rec:?}").into());
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let list_after: StudioJobListResponse = client
        .get(format!("{base}/admin/v1/studio/jobs"))
        .bearer_auth(admin_key)
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(list_after.jobs.len(), 1);
    assert_eq!(list_after.jobs[0].id, created_job.id);

    let cancel_completed = client
        .post(format!("{base}/admin/v1/studio/jobs/{}/cancel", created_job.id))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(cancel_completed.status(), StatusCode::OK);
    let cancel_rec: StudioJobRecord = cancel_completed.json().await?;
    assert_eq!(cancel_rec.status, StudioJobStatus::Completed);

    // 5b. GET /metrics & GET /dashboard/api/snapshot expose LPM + NVMe + active decode telemetry
    let metrics_resp = client
        .get(format!("{base}/metrics"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = metrics_resp.text().await?;
    for metric_name in [
        "prism_lpm_prefix_clustered_total",
        "prism_lpm_admission_paused",
        "prism_active_decode_seqs",
        "prism_nvme_kv_bytes_written_total",
        "prism_nvme_kv_bytes_read_total",
        "prism_nvme_kv_evictions_total",
    ] {
        assert!(
            metrics_text.contains(metric_name),
            "GET /metrics missing expected metric {metric_name}"
        );
    }

    let snap_resp = client
        .get(format!("{base}/dashboard/api/snapshot"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(snap_resp.status(), StatusCode::OK);
    let snap_json: serde_json::Value = snap_resp.json().await?;
    let conc_obj = snap_json
        .get("concurrency")
        .and_then(serde_json::Value::as_object)
        .ok_or("dashboard snapshot missing concurrency object")?;
    for field in [
        "active_decode_seqs",
        "lpm_dispatched_total",
        "lpm_prefix_clustered_total",
        "admission_paused",
        "preemption_events",
    ] {
        assert!(
            conc_obj.contains_key(field),
            "dashboard concurrency snapshot missing field {field}"
        );
    }

    // 6. OpenAPI 3.1 export completeness
    let openapi_raw = build_openapi_json()?;
    let doc: serde_json::Value = serde_json::from_str(&openapi_raw)?;
    let version = doc
        .get("openapi")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    assert!(
        version.starts_with("3.1"),
        "expected OpenAPI 3.1.x, got {version}"
    );
    let paths = doc
        .get("paths")
        .and_then(serde_json::Value::as_object)
        .ok_or("missing openapi paths object")?;
    for required_path in [
        "/healthz",
        "/healthz/devices",
        "/metrics",
        "/dashboard/api/snapshot",
        "/v1/models",
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/responses",
        "/v1/files",
        "/v1/files/{id}",
        "/v1/files/{id}/content",
        "/v1/batches",
        "/v1/batches/{id}",
        "/v1/batches/{id}/cancel",
        "/admin/v1/topology",
        "/admin/v1/models/reconcile",
        "/admin/v1/models/load",
        "/admin/v1/models/{model_id}",
        "/admin/v1/models/{model_id}/residency",
        "/admin/v1/studio/runtime",
        "/admin/v1/studio/scan-models",
        "/admin/v1/studio/jobs",
        "/admin/v1/studio/jobs/{job_id}",
        "/admin/v1/studio/jobs/{job_id}/cancel",
        "/admin/v1/studio/jobs/pull",
        "/admin/v1/studio/jobs/pack",
    ] {
        assert!(
            paths.contains_key(required_path),
            "OpenAPI spec missing required path {required_path}"
        );
    }

    server.abort();
    Ok(())
}

fn sample_admin_model_spec(id: &str, path: &std::path::Path) -> ModelSpec {
    ModelSpec {
        id: id.to_owned(),
        aliases: Vec::new(),
        path: path.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 128,
        sla_min_kv_tokens: 128,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    }
}

async fn assert_blocked_remote_admin(resp: reqwest::Response, label: &str) -> TestResult {
    assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{label} must return 403");
    let body: serde_json::Value = resp.json().await?;
    assert_eq!(
        body.pointer("/error/code").and_then(serde_json::Value::as_str),
        Some("unauthenticated_remote_admin_blocked"),
        "{label} unexpected error payload: {body}"
    );
    Ok(())
}

async fn assert_all_mutating_admin_routes_blocked(
    client: &reqwest::Client,
    base: &str,
    allowed_root: &std::path::Path,
    allowed_model: &std::path::Path,
) -> TestResult {
    let scan_blocked = client
        .post(format!("{base}/admin/v1/studio/scan-models"))
        .json(&ScanModelsRequest {
            dir: allowed_root.to_string_lossy().into_owned(),
            max_depth: Some(1),
        })
        .send()
        .await?;
    assert_blocked_remote_admin(scan_blocked, "POST /admin/v1/studio/scan-models").await?;

    let pull_blocked = client
        .post(format!("{base}/admin/v1/studio/jobs/pull"))
        .json(&StartPullJobRequest {
            source: ModelPullSource::ModelScope,
            repo: "Qwen/Qwen3-0.6B".to_owned(),
            file: "model.safetensors".to_owned(),
            out_dir: allowed_root.to_string_lossy().into_owned(),
            sha256: None,
            revision: None,
        })
        .send()
        .await?;
    assert_blocked_remote_admin(pull_blocked, "POST /admin/v1/studio/jobs/pull").await?;

    let pack_blocked = client
        .post(format!("{base}/admin/v1/studio/jobs/pack"))
        .json(&StartPackJobRequest {
            model_dir: allowed_model.to_string_lossy().into_owned(),
            output_path: allowed_root.join("out.prism").to_string_lossy().into_owned(),
            quantization: QuantizationMode::Float,
        })
        .send()
        .await?;
    assert_blocked_remote_admin(pack_blocked, "POST /admin/v1/studio/jobs/pack").await?;

    let cancel_blocked = client
        .post(format!("{base}/admin/v1/studio/jobs/job-missing/cancel"))
        .send()
        .await?;
    assert_blocked_remote_admin(cancel_blocked, "POST /admin/v1/studio/jobs/{id}/cancel").await?;

    let load_blocked = client
        .post(format!("{base}/admin/v1/models/load"))
        .json(&ReconcileModelTarget {
            model_id: "m1".to_owned(),
            spec: sample_admin_model_spec("m1", allowed_model),
        })
        .send()
        .await?;
    assert_blocked_remote_admin(load_blocked, "POST /admin/v1/models/load").await?;

    let reconcile_blocked = client
        .post(format!("{base}/admin/v1/models/reconcile"))
        .json(&ReconcileModelsRequest {
            models: vec![ReconcileModelTarget {
                model_id: "base-qwen".to_owned(),
                spec: sample_admin_model_spec("base-qwen", allowed_model),
            }],
        })
        .send()
        .await?;
    assert_blocked_remote_admin(reconcile_blocked, "POST /admin/v1/models/reconcile").await?;

    let unload_blocked = client
        .delete(format!("{base}/admin/v1/models/base-qwen"))
        .send()
        .await?;
    assert_blocked_remote_admin(unload_blocked, "DELETE /admin/v1/models/{id}").await?;

    let residency_blocked = client
        .post(format!("{base}/admin/v1/models/base-qwen/residency"))
        .json(&ResidencySwitchRequest {
            residency: ResidencyMode::OnDemand,
            reason: "unauth-remote-test".to_owned(),
        })
        .send()
        .await?;
    assert_blocked_remote_admin(
        residency_blocked,
        "POST /admin/v1/models/{id}/residency",
    )
    .await?;

    Ok(())
}

#[tokio::test]
async fn studio_allowed_roots_and_remote_unauthenticated_guard_e2e() -> TestResult {
    prism_engine::loader::pull::ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let allowed_root = tmp.path().join("allowed");
    let outside_root = tmp.path().join("outside");
    let allowed_model = allowed_root.join("tiny-model");
    let outside_model = outside_root.join("secret-model");
    std::fs::create_dir_all(&allowed_model)?;
    std::fs::create_dir_all(&outside_model)?;
    write_tiny_qwen3_dir(&allowed_model)?;
    write_tiny_qwen3_dir(&outside_model)?;

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside_root, allowed_root.join("escape-link"))?;
    }

    let client = reqwest::Client::new();

    // Part A: Non-loopback listener with no API keys and empty studio_allowed_roots blocks all mutating/scanning admin routes
    let pool_a = load_tiny_pool(&allowed_model, "base-qwen")?;
    let state_a = AppState::with_enterprise(
        pool_a,
        2,
        8,
        5_000,
        EnterpriseRuntime::disabled_or_default(2),
    )
    .with_server_security(Vec::new(), true);
    let listener_a = TcpListener::bind("127.0.0.1:0").await?;
    let addr_a = listener_a.local_addr()?;
    let server_a = tokio::spawn(async move {
        let _ = axum::serve(listener_a, build_router(state_a)).await;
    });
    let base_a = format!("http://{addr_a}");
    assert_all_mutating_admin_routes_blocked(&client, &base_a, &allowed_root, &allowed_model).await?;
    server_a.abort();

    // Part B: Non-loopback listener with no API keys STILL fails closed (403) even when studio_allowed_roots is configured
    let pool_b = load_tiny_pool(&allowed_model, "base-qwen")?;
    let ent_b = EnterpriseRuntime::new(
        EnterpriseConfig {
            studio_allowed_roots: vec![allowed_root.to_string_lossy().into_owned()],
            ..Default::default()
        },
        None,
        2,
    );
    let state_b = AppState::with_enterprise(pool_b, 2, 8, 5_000, ent_b)
        .with_server_security(vec!["https://studio.internal".to_owned()], true);
    let listener_b = TcpListener::bind("127.0.0.1:0").await?;
    let addr_b = listener_b.local_addr()?;
    let server_b = tokio::spawn(async move {
        let _ = axum::serve(listener_b, build_router(state_b)).await;
    });
    let base_b = format!("http://{addr_b}");

    let cors_ok = client
        .request(
            reqwest::Method::OPTIONS,
            format!("{base_b}/admin/v1/studio/runtime"),
        )
        .header("Origin", "https://studio.internal")
        .header("Access-Control-Request-Method", "GET")
        .send()
        .await?;
    assert_eq!(
        cors_ok
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.internal")
    );

    assert_all_mutating_admin_routes_blocked(&client, &base_b, &allowed_root, &allowed_model).await?;
    server_b.abort();

    // Part C: Configured Admin API Key + studio_allowed_roots allows sandboxed admin operations and enforces role + path containment
    let admin_key = "remote-admin-secret";
    let inference_key = "remote-infer-secret";
    let pool_c = load_tiny_pool(&allowed_model, "base-qwen")?;
    let ent_c = EnterpriseRuntime::new(
        EnterpriseConfig {
            api_keys: vec![
                StaticApiKeyConfig {
                    key_sha256: sha256_hex(admin_key.as_bytes()),
                    role: ApiKeyRole::Admin,
                    scope: "remote-admin".to_owned(),
                    rpm_limit: 120,
                    tpm_limit: 0,
                    max_concurrency: 8,
                    daily_token_limit: 0,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex(inference_key.as_bytes()),
                    role: ApiKeyRole::Inference,
                    scope: "remote-infer".to_owned(),
                    rpm_limit: 120,
                    tpm_limit: 0,
                    max_concurrency: 8,
                    daily_token_limit: 0,
                },
            ],
            studio_allowed_roots: vec![allowed_root.to_string_lossy().into_owned()],
            ..Default::default()
        },
        None,
        4,
    );
    let state_c = AppState::with_enterprise(pool_c, 2, 8, 5_000, ent_c)
        .with_server_security(vec!["https://studio.internal".to_owned()], true);
    let listener_c = TcpListener::bind("127.0.0.1:0").await?;
    let addr_c = listener_c.local_addr()?;
    let server_c = tokio::spawn(async move {
        let _ = axum::serve(listener_c, build_router(state_c)).await;
    });
    let base_c = format!("http://{addr_c}");

    let unauth_scan = client
        .post(format!("{base_c}/admin/v1/studio/scan-models"))
        .json(&ScanModelsRequest {
            dir: allowed_root.to_string_lossy().into_owned(),
            max_depth: Some(1),
        })
        .send()
        .await?;
    assert_eq!(unauth_scan.status(), StatusCode::UNAUTHORIZED);

    let infer_unload = client
        .delete(format!("{base_c}/admin/v1/models/base-qwen"))
        .bearer_auth(inference_key)
        .send()
        .await?;
    assert_eq!(infer_unload.status(), StatusCode::FORBIDDEN);
    let infer_unload_body: serde_json::Value = infer_unload.json().await?;
    assert_eq!(
        infer_unload_body
            .pointer("/error/code")
            .and_then(serde_json::Value::as_str),
        Some("insufficient_api_key_role")
    );

    let scan_ok = client
        .post(format!("{base_c}/admin/v1/studio/scan-models"))
        .bearer_auth(admin_key)
        .json(&ScanModelsRequest {
            dir: allowed_root.to_string_lossy().into_owned(),
            max_depth: Some(2),
        })
        .send()
        .await?;
    assert_eq!(scan_ok.status(), StatusCode::OK);

    let scan_outside = client
        .post(format!("{base_c}/admin/v1/studio/scan-models"))
        .bearer_auth(admin_key)
        .json(&ScanModelsRequest {
            dir: outside_root.to_string_lossy().into_owned(),
            max_depth: Some(1),
        })
        .send()
        .await?;
    assert_eq!(scan_outside.status(), StatusCode::FORBIDDEN);
    let scan_outside_body: serde_json::Value = scan_outside.json().await?;
    assert_eq!(
        scan_outside_body
            .pointer("/error/code")
            .and_then(serde_json::Value::as_str),
        Some("path_outside_allowed_roots")
    );

    #[cfg(unix)]
    {
        let scan_symlink = client
            .post(format!("{base_c}/admin/v1/studio/scan-models"))
            .bearer_auth(admin_key)
            .json(&ScanModelsRequest {
                dir: allowed_root.join("escape-link").to_string_lossy().into_owned(),
                max_depth: Some(1),
            })
            .send()
            .await?;
        assert_eq!(scan_symlink.status(), StatusCode::FORBIDDEN);
    }

    let pull_offline_outside = client
        .post(format!("{base_c}/admin/v1/studio/jobs/pull"))
        .bearer_auth(admin_key)
        .json(&StartPullJobRequest {
            source: ModelPullSource::OfflineBundle,
            repo: outside_root.to_string_lossy().into_owned(),
            file: "model.safetensors".to_owned(),
            out_dir: allowed_root.join("downloads").to_string_lossy().into_owned(),
            sha256: None,
            revision: None,
        })
        .send()
        .await?;
    assert_eq!(pull_offline_outside.status(), StatusCode::FORBIDDEN);

    let pack_traversal_out = client
        .post(format!("{base_c}/admin/v1/studio/jobs/pack"))
        .bearer_auth(admin_key)
        .json(&StartPackJobRequest {
            model_dir: allowed_model.to_string_lossy().into_owned(),
            output_path: allowed_root
                .join("new_sub")
                .join("..")
                .join("..")
                .join("outside.prism")
                .to_string_lossy()
                .into_owned(),
            quantization: QuantizationMode::Float,
        })
        .send()
        .await?;
    assert_eq!(pack_traversal_out.status(), StatusCode::FORBIDDEN);

    let pull_ok = client
        .post(format!("{base_c}/admin/v1/studio/jobs/pull"))
        .bearer_auth(admin_key)
        .json(&StartPullJobRequest {
            source: ModelPullSource::ModelScope,
            repo: "Qwen/Qwen3-0.6B".to_owned(),
            file: "model.safetensors".to_owned(),
            out_dir: allowed_root.join("new_downloads").to_string_lossy().into_owned(),
            sha256: None,
            revision: None,
        })
        .send()
        .await?;
    assert_eq!(pull_ok.status(), StatusCode::ACCEPTED);
    let job: StudioJobRecord = pull_ok.json().await?;
    let cancel_ok = client
        .post(format!("{base_c}/admin/v1/studio/jobs/{}/cancel", job.id))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(cancel_ok.status(), StatusCode::OK);

    let pack_ok = client
        .post(format!("{base_c}/admin/v1/studio/jobs/pack"))
        .bearer_auth(admin_key)
        .json(&StartPackJobRequest {
            model_dir: allowed_model.to_string_lossy().into_owned(),
            output_path: allowed_root.join("packed-remote.prism").to_string_lossy().into_owned(),
            quantization: QuantizationMode::Float,
        })
        .send()
        .await?;
    assert_eq!(pack_ok.status(), StatusCode::ACCEPTED);
    let pack_job: StudioJobRecord = pack_ok.json().await?;
    let _ = client
        .post(format!("{base_c}/admin/v1/studio/jobs/{}/cancel", pack_job.id))
        .bearer_auth(admin_key)
        .send()
        .await?;

    let load_outside = client
        .post(format!("{base_c}/admin/v1/models/load"))
        .bearer_auth(admin_key)
        .json(&ReconcileModelTarget {
            model_id: "outside".to_owned(),
            spec: sample_admin_model_spec("outside", &outside_model),
        })
        .send()
        .await?;
    assert_eq!(load_outside.status(), StatusCode::FORBIDDEN);

    let reconcile_outside = client
        .post(format!("{base_c}/admin/v1/models/reconcile"))
        .bearer_auth(admin_key)
        .json(&ReconcileModelsRequest {
            models: vec![ReconcileModelTarget {
                model_id: "outside".to_owned(),
                spec: sample_admin_model_spec("outside", &outside_model),
            }],
        })
        .send()
        .await?;
    assert_eq!(reconcile_outside.status(), StatusCode::FORBIDDEN);

    let load_inside = client
        .post(format!("{base_c}/admin/v1/models/load"))
        .bearer_auth(admin_key)
        .json(&ReconcileModelTarget {
            model_id: "remote-qwen".to_owned(),
            spec: sample_admin_model_spec("remote-qwen", &allowed_model),
        })
        .send()
        .await?;
    assert_eq!(load_inside.status(), StatusCode::OK);

    let residency_ok = client
        .post(format!("{base_c}/admin/v1/models/remote-qwen/residency"))
        .bearer_auth(admin_key)
        .json(&ResidencySwitchRequest {
            residency: ResidencyMode::OnDemand,
            reason: "admin-key-ok".to_owned(),
        })
        .send()
        .await?;
    assert_eq!(residency_ok.status(), StatusCode::OK);

    let unload_ok = client
        .delete(format!("{base_c}/admin/v1/models/remote-qwen"))
        .bearer_auth(admin_key)
        .send()
        .await?;
    assert_eq!(unload_ok.status(), StatusCode::OK);

    let reconcile_ok = client
        .post(format!("{base_c}/admin/v1/models/reconcile"))
        .bearer_auth(admin_key)
        .json(&ReconcileModelsRequest {
            models: vec![ReconcileModelTarget {
                model_id: "base-qwen".to_owned(),
                spec: sample_admin_model_spec("base-qwen", &allowed_model),
            }],
        })
        .send()
        .await?;
    assert_eq!(reconcile_ok.status(), StatusCode::OK);

    server_c.abort();
    Ok(())
}
