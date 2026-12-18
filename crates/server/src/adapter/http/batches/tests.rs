use super::*;
use crate::adapter::http::build_router;
use crate::domain::{BatchObject, FileObject};
use crate::infra::enterprise::EnterpriseRuntime;
use crate::infra::enterprise::batches::{BatchManager, TenantAccess};
use prism_engine::runtime::pool::ModelPool;
use prism_engine::scheduler::RequestLane;
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, ApiKeyRole, EnterpriseConfig, HardwareConfig, KvCacheDtype, ModelSpec,
    ModelTaskKind, QuantizationMode, ResidencyMode, StaticApiKeyConfig,
};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[test]
fn batch_manager_unconfigured_returns_501_and_multipart_parses_file()
-> Result<(), Box<dyn std::error::Error>> {
    let mgr = BatchManager::new(None);
    assert!(!mgr.is_enabled());
    let err = mgr
        .store_file("test.jsonl", "batch", b"{}\n", &TenantAccess::open())
        .err()
        .ok_or("expected 501 when batch_dir is unset")?;
    assert_eq!(server_error_response(err).status(), StatusCode::NOT_IMPLEMENTED);

    let boundary = "----PrismBoundary123";
    let body = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"purpose\"\r\n\r\n\
         batch\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"reqs.jsonl\"\r\n\
         Content-Type: application/jsonl\r\n\r\n\
         {{\"custom_id\":\"1\",\"body\":{{}}}}\n\r\n\
         --{boundary}--\r\n"
    );
    let (fname, purpose, data) = parse_multipart_file(body.as_bytes(), boundary)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    assert_eq!(fname, "reqs.jsonl");
    assert_eq!(purpose, "batch");
    assert_eq!(data, b"{\"custom_id\":\"1\",\"body\":{}}\n");
    Ok(())
}

fn write_tiny_batch_model_dir(model_dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(model_dir)?;
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(model_dir.join("config.json"), cfg)?;
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(model_dir.join("tokenizer.json"), tok)?;

    let ones_16 = vec![1.0f32; 16];
    let ones_8 = vec![1.0f32; 8];
    let eye_16: Vec<f32> = (0..16 * 16)
        .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 8 * 16];
    let mlp_up = vec![0.02f32; 32 * 16];
    let mlp_down = vec![0.02f32; 16 * 32];
    let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let tensors = [
        ("model.embed_tokens.weight", vec![16, 16], embed),
        ("model.norm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
        ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
        ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
        ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
        ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
        ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
        ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
        ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
        ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
        ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
    ];
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in &tensors {
        let start = payload.len() as u64;
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len() as u64;
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
        entry.insert(
            "shape".to_owned(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![start.into(), end.into()]),
        );
        header.insert((*name).to_owned(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(model_dir.join("model.safetensors"), file_bytes)?;
    Ok(())
}

fn tiny_model_spec(id: &str, model_dir: &std::path::Path) -> ModelSpec {
    ModelSpec {
        id: id.to_owned(),
        aliases: Vec::new(),
        path: model_dir.to_string_lossy().into_owned(),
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

fn sha256_hex_str(raw: &str) -> String {
    let digest = Sha256::digest(raw.as_bytes());
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in digest.as_slice() {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

async fn test_http_call(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    auth: &str,
    body: Option<&str>,
) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr).await?;
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {auth}\r\nConnection: close\r\n\r\n"
        ),
    };
    stream.write_all(req.as_bytes()).await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, b) = text.split_once("\r\n\r\n").ok_or("missing split")?;
    let code: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .ok_or("missing status")?
        .parse()?;
    Ok((code, b.to_owned()))
}

async fn wait_for_batch_completion(
    addr: std::net::SocketAddr,
    batch_id: &str,
    auth: &str,
) -> Result<BatchObject, Box<dyn std::error::Error>> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut ticker = tokio::time::interval(std::time::Duration::from_millis(10));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        let (c_poll, b_txt) =
            test_http_call(addr, "GET", &format!("/v1/batches/{batch_id}"), auth, None).await?;
        assert_eq!(c_poll, 200, "unexpected poll body: {b_txt}");
        let polled: BatchObject = serde_json::from_str(&b_txt)?;
        if polled.status == "completed" {
            return Ok(polled);
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!("batch did not complete: {polled:?}").into());
        }
    }
}

#[tokio::test]
async fn batch_responses_schema_400_json_and_vegas_notify_work_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches");
    write_tiny_batch_model_dir(&model_dir)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let st = pool.load_model(tiny_model_spec("batch-qwen", &model_dir), None);
    assert_eq!(st.runtime_status, prism_protocol::EngineRuntimeStatus::Ready);

    let key_secret = "batch-test-secret";
    let poll_secret = "batch-poll-secret";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            pii_redaction: true,
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            vegas_ttft_control: true,
            api_keys: vec![
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(key_secret),
                    role: ApiKeyRole::Inference,
                    scope: "batch-qa".to_owned(),
                    rpm_limit: 50,
                    tpm_limit: 1,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(poll_secret),
                    role: ApiKeyRole::Inference,
                    scope: "batch-qa".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
            ],
            ..Default::default()
        },
        None,
        1,
    );
    let state = AppState::with_enterprise(pool, 1, 8, 2_000, ent);
    let vegas_ref = Arc::clone(&state.enterprise.vegas);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let (code_bad, bad_body) =
        test_http_call(addr, "POST", "/v1/batches", key_secret, Some("{bad")).await?;
    assert_eq!(code_bad, 400);
    let bad_val: serde_json::Value = serde_json::from_str(&bad_body)?;
    assert!(bad_val.get("error").is_some());

    let line = serde_json::to_string(&serde_json::Map::from_iter([
        ("custom_id".to_owned(), serde_json::Value::String("resp-1".to_owned())),
        (
            "body".to_owned(),
            serde_json::from_str::<serde_json::Value>(
                r#"{"model":"batch-qwen","input":"hello 13800138000","max_output_tokens":3,"temperature":0.0}"#,
            )?,
        ),
    ]))?;
    let up_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("resp.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String(format!("{line}\n"))),
    ]))?;
    let (c_up, up_body) =
        test_http_call(addr, "POST", "/v1/files", key_secret, Some(&up_payload)).await?;
    assert_eq!(c_up, 200);
    let uploaded: FileObject = serde_json::from_str(&up_body)?;

    let held = vegas_ref.try_acquire_lane(RequestLane::Batch)?;
    let create_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("input_file_id".to_owned(), serde_json::Value::String(uploaded.id)),
        ("endpoint".to_owned(), serde_json::Value::String("/v1/responses".to_owned())),
    ]))?;
    let (c_batch, batch_body) =
        test_http_call(addr, "POST", "/v1/batches", key_secret, Some(&create_payload)).await?;
    assert_eq!(c_batch, 200);
    let batch_obj: BatchObject = serde_json::from_str(&batch_body)?;
    let throttle_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while vegas_ref.snapshot().batch_throttled_total == 0 {
        if std::time::Instant::now() >= throttle_deadline {
            return Err("batch worker did not enter throttled wait before deadline".into());
        }
        tokio::task::yield_now().await;
    }
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        vegas_ref.snapshot().batch_throttled_total,
        1,
        "Notify must not busy-poll inflate batch_throttled_total: {}",
        vegas_ref.snapshot().batch_throttled_total
    );
    drop(held);

    let polled = wait_for_batch_completion(addr, &batch_obj.id, poll_secret).await?;
    assert_eq!(polled.request_counts.completed, 1);
    let out_id = polled.output_file_id.ok_or("missing output_file_id")?;
    let (c_out, out_txt) = test_http_call(
        addr,
        "GET",
        &format!("/v1/files/{out_id}/content"),
        poll_secret,
        None,
    )
    .await?;
    assert_eq!(c_out, 200);
    assert!(out_txt.contains("\"object\":\"response\""));
    assert!(out_txt.contains("\"output_text\""));

    let (c_tpm, _) = test_http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        key_secret,
        Some(r#"{"model":"batch-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#),
    )
    .await?;
    assert_eq!(c_tpm, 429);

    server.abort();
    Ok(())
}

#[tokio::test]
async fn batch_messages_endpoint_api_key_concurrency_and_model_clustering()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches");
    write_tiny_batch_model_dir(&model_dir)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(tiny_model_spec("model-alpha", &model_dir), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );
    assert_eq!(
        pool.load_model(tiny_model_spec("model-beta", &model_dir), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let limited_key = "batch-conc-1-secret";
    let poll_key = "batch-conc-poll-secret";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            pii_redaction: true,
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            vegas_ttft_control: true,
            api_keys: vec![
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(limited_key),
                    role: ApiKeyRole::Inference,
                    scope: "limited-1".to_owned(),
                    rpm_limit: 50,
                    tpm_limit: 100_000,
                    max_concurrency: 1,
                    daily_token_limit: 1_000_000,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(poll_key),
                    role: ApiKeyRole::Admin,
                    scope: "poll-admin".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
            ],
            ..Default::default()
        },
        None,
        2,
    );
    let state = AppState::with_enterprise(pool, 2, 8, 2_000, ent);
    let vegas_ref = Arc::clone(&state.enterprise.vegas);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let msg_lines = [
        serde_json::to_string(&serde_json::Map::from_iter([
            ("custom_id".to_owned(), serde_json::Value::String("a1".to_owned())),
            (
                "body".to_owned(),
                serde_json::from_str::<serde_json::Value>(
                    r#"{"model":"model-alpha","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0.0,"thinking":{"type":"disabled"}}"#,
                )?,
            ),
        ]))?,
        serde_json::to_string(&serde_json::Map::from_iter([
            ("custom_id".to_owned(), serde_json::Value::String("b1".to_owned())),
            (
                "body".to_owned(),
                serde_json::from_str::<serde_json::Value>(
                    r#"{"model":"model-beta","messages":[{"role":"user","content":"world"}],"max_tokens":2,"temperature":0.0}"#,
                )?,
            ),
        ]))?,
        serde_json::to_string(&serde_json::Map::from_iter([
            ("custom_id".to_owned(), serde_json::Value::String("a2".to_owned())),
            (
                "body".to_owned(),
                serde_json::from_str::<serde_json::Value>(
                    r#"{"model":"model-alpha","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0.0}"#,
                )?,
            ),
        ]))?,
    ]
    .join("\n");

    let up_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("messages.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String(format!("{msg_lines}\n"))),
    ]))?;
    let (c_up, up_body) =
        test_http_call(addr, "POST", "/v1/files", limited_key, Some(&up_payload)).await?;
    assert_eq!(c_up, 200);
    let uploaded: FileObject = serde_json::from_str(&up_body)?;

    let held = vegas_ref.try_acquire_lane(RequestLane::Batch)?;
    let create_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("input_file_id".to_owned(), serde_json::Value::String(uploaded.id.clone())),
        ("endpoint".to_owned(), serde_json::Value::String("/v1/messages".to_owned())),
    ]))?;
    let (c_batch, batch_body) =
        test_http_call(addr, "POST", "/v1/batches", limited_key, Some(&create_payload)).await?;
    assert_eq!(c_batch, 200);
    let batch_obj: BatchObject = serde_json::from_str(&batch_body)?;

    // While background batch job runs, the API key's max_concurrency=1 lease MUST remain held.
    let (c_dup_batch, dup_body) =
        test_http_call(addr, "POST", "/v1/batches", limited_key, Some(&create_payload)).await?;
    assert_eq!(c_dup_batch, 429, "expected 429 while batch active: {dup_body}");
    let (c_chat_blocked, chat_blocked_body) = test_http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        limited_key,
        Some(r#"{"model":"model-alpha","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#),
    )
    .await?;
    assert_eq!(
        c_chat_blocked, 429,
        "expected 429 on chat while batch holds concurrency=1: {chat_blocked_body}"
    );

    drop(held);

    let polled = wait_for_batch_completion(addr, &batch_obj.id, poll_key).await?;
    assert_eq!(polled.request_counts.completed, 3);
    assert_eq!(polled.request_counts.failed, 0);
    let out_id = polled.output_file_id.ok_or("missing output_file_id")?;

    // Once batch completed, the held API key concurrency slot must be released.
    let (c_after, after_body) = test_http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        limited_key,
        Some(r#"{"model":"model-alpha","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#),
    )
    .await?;
    assert_eq!(c_after, 200, "expected 200 after batch released lease: {after_body}");

    let (c_out, out_txt) = test_http_call(
        addr,
        "GET",
        &format!("/v1/files/{out_id}/content"),
        poll_key,
        None,
    )
    .await?;
    assert_eq!(c_out, 200);
    let mut custom_ids = Vec::new();
    for line in out_txt.lines().filter(|l| !l.trim().is_empty()) {
        let rec: serde_json::Value = serde_json::from_str(line)?;
        assert_eq!(rec["response"]["status_code"].as_u64(), Some(200));
        assert_eq!(rec["response"]["body"]["type"].as_str(), Some("message"));
        assert_eq!(rec["response"]["body"]["role"].as_str(), Some("assistant"));
        assert!(rec["response"]["body"]["usage"]["input_tokens"].is_u64());
        assert!(rec["response"]["body"]["usage"]["output_tokens"].is_u64());
        if let Some(cid) = rec["custom_id"].as_str() {
            custom_ids.push(cid.to_owned());
        }
    }
    assert_eq!(
        custom_ids,
        vec!["a1", "a2", "b1"],
        "batch items must execute clustered by model_id"
    );

    server.abort();
    Ok(())
}

#[tokio::test]
async fn files_get_list_delete_and_streaming_multipart_upload_with_size_cap()
-> Result<(), Box<dyn std::error::Error>> {
    use axum::http::{Method, Request};
    use futures::stream;
    use tower::ServiceExt;

    let tmp = tempfile::tempdir()?;
    let batch_dir = tmp.path().join("batches");
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            ..Default::default()
        },
        None,
        1,
    );
    let state = AppState::with_enterprise(pool, 1, 4, 1_000, ent).with_body_limits(512, 4096);
    let router = build_router(state);

    // 1. Empty GET /v1/files returns {"object":"list","data":[]}
    let empty_list_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/files")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(empty_list_resp.status(), StatusCode::OK);
    let empty_bytes = axum::body::to_bytes(empty_list_resp.into_body(), 1024 * 64).await?;
    let empty_json: serde_json::Value = serde_json::from_slice(&empty_bytes)?;
    assert_eq!(empty_json["object"].as_str(), Some("list"));
    assert_eq!(empty_json["data"].as_array().map(Vec::len), Some(0));

    // 2. Streaming multipart upload split into tiny 5-byte chunks (simulating chunked HTTP body)
    let boundary = "----StreamBound987";
    let payload_content = "{\"custom_id\":\"m1\",\"body\":{}}\n".repeat(40);
    let multipart_body = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"purpose\"\r\n\r\n\
         batch\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"streamed.jsonl\"\r\n\
         Content-Type: application/jsonl\r\n\r\n\
         {payload_content}\r\n\
         --{boundary}--\r\n"
    );
    let chunks: Vec<Result<Bytes, std::io::Error>> = multipart_body
        .as_bytes()
        .chunks(5)
        .map(|c| Ok(Bytes::copy_from_slice(c)))
        .collect();
    let streamed_body = Body::from_stream(stream::iter(chunks));
    let upload_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(streamed_body)?,
        )
        .await?;
    assert_eq!(upload_resp.status(), StatusCode::OK);
    let up_bytes = axum::body::to_bytes(upload_resp.into_body(), 1024 * 64).await?;
    let uploaded: FileObject = serde_json::from_slice(&up_bytes)?;
    assert_eq!(uploaded.filename, "streamed.jsonl");
    assert_eq!(uploaded.purpose, "batch");
    assert_eq!(uploaded.bytes, payload_content.len() as u64);

    // 3. Verify GET /v1/files lists it and GET /v1/files/{id}/content matches byte-for-byte
    let list_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/files")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_json: serde_json::Value =
        serde_json::from_slice(&axum::body::to_bytes(list_resp.into_body(), 1024 * 64).await?)?;
    assert_eq!(list_json["data"].as_array().map(Vec::len), Some(1));
    assert_eq!(list_json["data"][0]["id"].as_str(), Some(uploaded.id.as_str()));

    let content_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/v1/files/{}/content", uploaded.id))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(content_resp.status(), StatusCode::OK);
    let fetched = axum::body::to_bytes(content_resp.into_body(), 1024 * 64).await?;
    assert_eq!(fetched.as_ref(), payload_content.as_bytes());

    // 4. Chunked multipart exceeding max_file_upload_bytes (4096) rejects 413 without leaving orphan temp files
    let oversized_chunks: Vec<Result<Bytes, std::io::Error>> = (0..10)
        .map(|_| Ok(Bytes::from(vec![b'x'; 512])))
        .collect();
    let over_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from_stream(stream::iter(oversized_chunks)))?,
        )
        .await?;
    assert_eq!(over_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // 5. DELETE /v1/files/{id} removes metadata and content; subsequent GET returns 404
    let del_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri(format!("/v1/files/{}", uploaded.id))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(del_resp.status(), StatusCode::OK);
    let del_json: serde_json::Value =
        serde_json::from_slice(&axum::body::to_bytes(del_resp.into_body(), 1024 * 64).await?)?;
    assert_eq!(del_json["id"].as_str(), Some(uploaded.id.as_str()));
    assert_eq!(del_json["object"].as_str(), Some("file"));
    assert_eq!(del_json["deleted"].as_bool(), Some(true));

    let after_del = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/v1/files/{}", uploaded.id))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(after_del.status(), StatusCode::NOT_FOUND);

    let after_list = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/files")
                .body(Body::empty())?,
        )
        .await?;
    let after_json: serde_json::Value =
        serde_json::from_slice(&axum::body::to_bytes(after_list.into_body(), 1024 * 64).await?)?;
    assert_eq!(after_json["data"].as_array().map(Vec::len), Some(0));

    let files_dir = batch_dir.join("files");
    for entry in std::fs::read_dir(files_dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".tmp"), "orphan temp file remained: {name}");
    }
    Ok(())
}

#[tokio::test]
async fn files_and_batches_enforce_tenant_isolation_and_fail_closed_remote_auth()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches");
    write_tiny_batch_model_dir(&model_dir)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let st = pool.load_model(tiny_model_spec("iso-qwen", &model_dir), None);
    assert_eq!(st.runtime_status, prism_protocol::EngineRuntimeStatus::Ready);

    // 1. Non-loopback listener without api_keys must fail-closed with 403 on all /v1/files* and /v1/batches*.
    let remote_ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            ..Default::default()
        },
        None,
        1,
    );
    let remote_state = AppState::with_enterprise(Arc::clone(&pool), 1, 4, 2_000, remote_ent)
        .with_server_security(Vec::new(), true);
    let remote_listener = TcpListener::bind("127.0.0.1:0").await?;
    let remote_addr = remote_listener.local_addr()?;
    let remote_server = tokio::spawn(async move {
        let _ = axum::serve(remote_listener, build_router(remote_state)).await;
    });

    for (method, path, body) in [
        ("GET", "/v1/files", None),
        (
            "POST",
            "/v1/files",
            Some(r#"{"filename":"a.jsonl","purpose":"batch","content":"{}"}"#),
        ),
        ("GET", "/v1/files/file_1", None),
        ("GET", "/v1/files/file_1/content", None),
        ("DELETE", "/v1/files/file_1", None),
        (
            "POST",
            "/v1/batches",
            Some(r#"{"input_file_id":"file_1","endpoint":"/v1/chat/completions"}"#),
        ),
        ("GET", "/v1/batches/batch_1", None),
        ("POST", "/v1/batches/batch_1/cancel", None),
    ] {
        let (code, resp_body) = test_http_call(remote_addr, method, path, "unused", body).await?;
        assert_eq!(code, 403, "{method} {path} must fail-closed on non-loopback without auth: {resp_body}");
        assert!(
            resp_body.contains("unauthenticated_remote_files_blocked"),
            "{method} {path} unexpected error body: {resp_body}"
        );
    }
    remote_server.abort();

    // 2. Multi-tenant isolation across Tenant A, Tenant B (Inference), and Admin.
    let key_a = "tenant-a-secret";
    let key_b = "tenant-b-secret";
    let key_admin = "tenant-admin-secret";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            vegas_ttft_control: true,
            api_keys: vec![
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(key_a),
                    role: ApiKeyRole::Inference,
                    scope: "tenant-a".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(key_b),
                    role: ApiKeyRole::Inference,
                    scope: "tenant-b".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(key_admin),
                    role: ApiKeyRole::Admin,
                    scope: "ops-admin".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
            ],
            ..Default::default()
        },
        None,
        1,
    );
    let state = AppState::with_enterprise(pool, 1, 4, 2_000, ent);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let line = serde_json::to_string(&serde_json::Map::from_iter([
        ("custom_id".to_owned(), serde_json::Value::String("iso-1".to_owned())),
        (
            "body".to_owned(),
            serde_json::from_str::<serde_json::Value>(
                r#"{"model":"iso-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.0}"#,
            )?,
        ),
    ]))?;
    let up_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("tenant-a.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String(format!("{line}\n"))),
    ]))?;
    let (c_up, up_body) = test_http_call(addr, "POST", "/v1/files", key_a, Some(&up_payload)).await?;
    assert_eq!(c_up, 200, "tenant A upload failed: {up_body}");
    let file_a: FileObject = serde_json::from_str(&up_body)?;

    // Verify FileObject JSON contract did not leak owner_scope
    let up_json: serde_json::Value = serde_json::from_str(&up_body)?;
    assert!(up_json.get("owner_scope").is_none());

    let create_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("input_file_id".to_owned(), serde_json::Value::String(file_a.id.clone())),
        ("endpoint".to_owned(), serde_json::Value::String("/v1/chat/completions".to_owned())),
    ]))?;
    let (c_b_create, b_create_body) =
        test_http_call(addr, "POST", "/v1/batches", key_b, Some(&create_payload)).await?;
    assert_eq!(c_b_create, 404, "tenant B must not create batch from tenant A file: {b_create_body}");

    let (c_a_create, a_create_body) =
        test_http_call(addr, "POST", "/v1/batches", key_a, Some(&create_payload)).await?;
    assert_eq!(c_a_create, 200, "tenant A batch create failed: {a_create_body}");
    let batch_a: BatchObject = serde_json::from_str(&a_create_body)?;
    let completed_a = wait_for_batch_completion(addr, &batch_a.id, key_a).await?;
    let out_id = completed_a.output_file_id.clone().ok_or("missing output_file_id")?;

    // Tenant B cannot list, inspect, download, or delete Tenant A's input or output files.
    let (c_b_list, b_list_body) = test_http_call(addr, "GET", "/v1/files", key_b, None).await?;
    assert_eq!(c_b_list, 200);
    let b_list: serde_json::Value = serde_json::from_str(&b_list_body)?;
    assert_eq!(b_list["data"].as_array().map(Vec::len), Some(0));

    for path in [
        format!("/v1/files/{}", file_a.id),
        format!("/v1/files/{}/content", file_a.id),
        format!("/v1/files/{out_id}"),
        format!("/v1/files/{out_id}/content"),
        format!("/v1/batches/{}", batch_a.id),
    ] {
        let (code, body) = test_http_call(addr, "GET", &path, key_b, None).await?;
        assert_eq!(code, 404, "tenant B GET {path} must return 404: {body}");
    }

    let (c_b_del, b_del_body) =
        test_http_call(addr, "DELETE", &format!("/v1/files/{}", file_a.id), key_b, None).await?;
    assert_eq!(c_b_del, 404, "tenant B DELETE must return 404: {b_del_body}");

    let (c_b_cancel, b_cancel_body) = test_http_call(
        addr,
        "POST",
        &format!("/v1/batches/{}/cancel", batch_a.id),
        key_b,
        None,
    )
    .await?;
    assert_eq!(c_b_cancel, 404, "tenant B cancel must return 404: {b_cancel_body}");

    // Tenant A still owns its files and output file.
    let (c_a_get, _) = test_http_call(addr, "GET", &format!("/v1/files/{}", file_a.id), key_a, None).await?;
    assert_eq!(c_a_get, 200);
    let (c_a_out, _) = test_http_call(addr, "GET", &format!("/v1/files/{out_id}/content"), key_a, None).await?;
    assert_eq!(c_a_out, 200);

    // Admin role can list and access all tenants' files and batches.
    let (c_adm_list, adm_list_body) = test_http_call(addr, "GET", "/v1/files", key_admin, None).await?;
    assert_eq!(c_adm_list, 200);
    let adm_list: serde_json::Value = serde_json::from_str(&adm_list_body)?;
    assert!(
        adm_list["data"]
            .as_array()
            .is_some_and(|arr| arr.len() >= 2),
        "admin must see tenant A files: {adm_list}"
    );
    let (c_adm_batch, _) =
        test_http_call(addr, "GET", &format!("/v1/batches/{}", batch_a.id), key_admin, None).await?;
    assert_eq!(c_adm_batch, 200);

    server.abort();
    Ok(())
}

#[tokio::test]
async fn streaming_multipart_handles_param_order_missing_boundary_eof_and_duplicate_file()
-> Result<(), Box<dyn std::error::Error>> {
    use axum::http::{Method, Request};
    use tower::ServiceExt;

    let tmp = tempfile::tempdir()?;
    let batch_dir = tmp.path().join("batches");
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            ..Default::default()
        },
        None,
        1,
    );
    let state = AppState::with_enterprise(pool, 1, 4, 1_000, ent);
    let router = build_router(state);

    // 1. filename before name, unquoted parameters, mixed-case parameter keys
    let boundary = "----ParamOrderBound";
    let reversed_body = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; NAME=purpose\r\n\r\n\
         fine-tune\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; filename=\"reversed.jsonl\"; NAME=file\r\n\r\n\
         {{\"ok\":true}}\n\r\n\
         --{boundary}--\r\n"
    );
    let (fname, purpose, bytes) = parse_multipart_file(reversed_body.as_bytes(), boundary)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    assert_eq!(fname, "reversed.jsonl");
    assert_eq!(purpose, "fine-tune");
    assert_eq!(bytes, b"{\"ok\":true}\n");

    // 2. Duplicate name="file" field overwrites safely without NUL sparse padding
    let dup_body = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"first.jsonl\"\r\n\r\n\
         12345678901234567890\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"second.jsonl\"\r\n\r\n\
         abcde\r\n\
         --{boundary}--\r\n"
    );
    let (dup_fname, _, dup_bytes) = parse_multipart_file(dup_body.as_bytes(), boundary)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    assert_eq!(dup_fname, "second.jsonl");
    assert_eq!(dup_bytes, b"abcde");

    // 3. Truncated multipart in StreamFilePart and BufferFieldPart both return error
    let trunc_file = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"cut.jsonl\"\r\n\r\n\
         partial-content"
    );
    let err_file = parse_multipart_file(trunc_file.as_bytes(), boundary)
        .err()
        .ok_or("expected EOF error for truncated file part")?;
    assert!(err_file.contains("unexpected EOF before closing multipart boundary"));

    let trunc_field = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"purpose\"\r\n\r\n\
         batch"
    );
    let err_field = parse_multipart_file(trunc_field.as_bytes(), boundary)
        .err()
        .ok_or("expected EOF error for truncated field part")?;
    assert!(err_field.contains("unexpected EOF before closing multipart boundary"));

    // 4. HTTP POST /v1/files with multipart/form-data missing boundary= returns 400
    let missing_boundary_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(header::CONTENT_TYPE, "multipart/form-data")
                .body(Body::from("{}\n"))?,
        )
        .await?;
    assert_eq!(missing_boundary_resp.status(), StatusCode::BAD_REQUEST);

    // 5. HTTP POST /v1/files with truncated multipart returns 400
    let trunc_http_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(trunc_field))?,
        )
        .await?;
    assert_eq!(trunc_http_resp.status(), StatusCode::BAD_REQUEST);
    Ok(())
}

#[tokio::test]
async fn get_batches_lists_tenant_scoped_batches_and_openapi_includes_route()
-> Result<(), Box<dyn std::error::Error>> {
    use axum::http::{Method, Request};
    use tower::ServiceExt;

    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches");
    write_tiny_batch_model_dir(&model_dir)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(tiny_model_spec("batch-list-qwen", &model_dir), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let key_a = "list-a-secret";
    let key_b = "list-b-secret";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            api_keys: vec![
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(key_a),
                    role: ApiKeyRole::Inference,
                    scope: "scope-a".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
                StaticApiKeyConfig {
                    key_sha256: sha256_hex_str(key_b),
                    role: ApiKeyRole::Inference,
                    scope: "scope-b".to_owned(),
                    rpm_limit: 0,
                    tpm_limit: 100_000,
                    max_concurrency: 4,
                    daily_token_limit: 1_000_000,
                },
            ],
            ..Default::default()
        },
        None,
        1,
    );
    let state = AppState::with_enterprise(pool, 1, 4, 2_000, ent);
    let batch_mgr = Arc::clone(&state.enterprise.batches);
    let router = build_router(state);

    let line = serde_json::to_string(&serde_json::Map::from_iter([
        ("custom_id".to_owned(), serde_json::Value::String("p1".to_owned())),
        (
            "body".to_owned(),
            serde_json::from_str::<serde_json::Value>(
                r#"{"model":"batch-list-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.0,"presence_penalty":0.1,"logit_bias":{"11":0.5},"logprobs":true,"top_logprobs":2,"parallel_tool_calls":false,"tool_choice":"auto","prediction":{"type":"content","content":"yes"},"prompt_cache_key":"b-pck"}"#,
            )?,
        ),
    ]))?;
    let up_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("chat_parity.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String(format!("{line}
"))),
    ]))?;
    let up_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(header::AUTHORIZATION, format!("Bearer {key_a}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(up_payload))?,
        )
        .await?;
    assert_eq!(up_resp.status(), StatusCode::OK);
    let uploaded: FileObject =
        serde_json::from_slice(&axum::body::to_bytes(up_resp.into_body(), 64 * 1024).await?)?;

    let create_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("input_file_id".to_owned(), serde_json::Value::String(uploaded.id)),
        ("endpoint".to_owned(), serde_json::Value::String("/v1/chat/completions".to_owned())),
    ]))?;
    let create_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/batches")
                .header(header::AUTHORIZATION, format!("Bearer {key_a}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(create_payload))?,
        )
        .await?;
    assert_eq!(create_resp.status(), StatusCode::OK);
    let batch: BatchObject =
        serde_json::from_slice(&axum::body::to_bytes(create_resp.into_body(), 64 * 1024).await?)?;

    // Wait for completion via internal BatchManager (avoid burning HTTP RPM limit in tight polling),
    // then verify HTTP GET /v1/batches/{id} + output logprobs.
    let tenant_a_access = crate::infra::enterprise::batches::TenantAccess {
        scope: Some("scope-a".to_owned()),
        is_admin: false,
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let obj = batch_mgr.get_batch(&batch.id, &tenant_a_access)?;
        if obj.status == "completed" {
            break;
        }
        assert_ne!(obj.status, "failed", "batch failed unexpectedly: {obj:?}");
        if std::time::Instant::now() >= deadline {
            return Err(format!("batch did not complete: {obj:?}").into());
        }
        tokio::task::yield_now().await;
    }
    let get_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/v1/batches/{}", batch.id))
                .header(header::AUTHORIZATION, format!("Bearer {key_a}"))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(get_resp.status(), StatusCode::OK);
    let completed: BatchObject =
        serde_json::from_slice(&axum::body::to_bytes(get_resp.into_body(), 64 * 1024).await?)?;
    assert_eq!(completed.request_counts.completed, 1);
    let out_id = completed.output_file_id.ok_or("missing output_file_id")?;
    let out_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/v1/files/{out_id}/content"))
                .header(header::AUTHORIZATION, format!("Bearer {key_a}"))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(out_resp.status(), StatusCode::OK);
    let out_bytes = axum::body::to_bytes(out_resp.into_body(), 64 * 1024).await?;
    let out_rec: serde_json::Value = serde_json::from_slice(&out_bytes)?;
    assert_eq!(out_rec["response"]["status_code"].as_u64(), Some(200));
    assert!(out_rec["response"]["body"]["choices"][0]["logprobs"]["content"].is_array());

    // Tenant A sees its batch via GET /v1/batches; Tenant B sees empty list.
    let list_a = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/batches")
                .header(header::AUTHORIZATION, format!("Bearer {key_a}"))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(list_a.status(), StatusCode::OK);
    let list_a_json: serde_json::Value =
        serde_json::from_slice(&axum::body::to_bytes(list_a.into_body(), 64 * 1024).await?)?;
    assert_eq!(list_a_json["object"].as_str(), Some("list"));
    assert_eq!(list_a_json["data"].as_array().map(Vec::len), Some(1));
    assert_eq!(list_a_json["data"][0]["id"].as_str(), Some(batch.id.as_str()));

    let list_b = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/batches")
                .header(header::AUTHORIZATION, format!("Bearer {key_b}"))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(list_b.status(), StatusCode::OK);
    let list_b_json: serde_json::Value =
        serde_json::from_slice(&axum::body::to_bytes(list_b.into_body(), 64 * 1024).await?)?;
    assert_eq!(list_b_json["data"].as_array().map(Vec::len), Some(0));

    let openapi = crate::adapter::http::openapi::build_openapi_json()?;
    let openapi_val: serde_json::Value = serde_json::from_str(&openapi)?;
    assert!(openapi_val["paths"]["/v1/batches"]["get"].is_object());
    assert!(openapi_val["components"]["schemas"]["BatchListResponse"].is_object());
    Ok(())
}

#[tokio::test]
async fn files_json_upload_enforces_max_body_bytes_and_content_streams_large_files()
-> Result<(), Box<dyn std::error::Error>> {
    use axum::http::{Method, Request};
    use tower::ServiceExt;

    let tmp = tempfile::tempdir()?;
    let batch_dir = tmp.path().join("batches");
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            ..Default::default()
        },
        None,
        1,
    );
    let state = AppState::with_enterprise(pool, 1, 4, 1_000, ent).with_body_limits(128, 2 * 1024 * 1024);
    let router = build_router(state);

    // 1. application/json > json_limit (1 MiB clamp) is rejected 413 with multipart hint
    let big_json = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("big.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String("x".repeat(1024 * 1024 + 256))),
    ]))?;
    let json_rej = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(big_json))?,
        )
        .await?;
    assert_eq!(json_rej.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let rej_txt = String::from_utf8(axum::body::to_bytes(json_rej.into_body(), 16 * 1024).await?.to_vec())?;
    assert!(rej_txt.contains("multipart/form-data"), "unexpected 413 body: {rej_txt}");

    // 2. Raw JSONL > 64 KiB streams to disk and streams back via GET /v1/files/{id}/content
    let large_payload = "{\"custom_id\":\"stream\"}\n".repeat(6_000);
    assert!(large_payload.len() > 128 * 1024);
    let up_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/files")
                .header(header::CONTENT_TYPE, "application/jsonl")
                .body(Body::from(large_payload.clone()))?,
        )
        .await?;
    assert_eq!(up_resp.status(), StatusCode::OK);
    let uploaded: FileObject =
        serde_json::from_slice(&axum::body::to_bytes(up_resp.into_body(), 64 * 1024).await?)?;

    let dl_resp = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/v1/files/{}/content", uploaded.id))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(dl_resp.status(), StatusCode::OK);
    let dl_bytes = axum::body::to_bytes(dl_resp.into_body(), 512 * 1024).await?;
    assert_eq!(dl_bytes.as_ref(), large_payload.as_bytes());
    Ok(())
}

#[tokio::test]
async fn batch_executes_bounded_concurrently_preserving_clustered_jsonl_order()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches");
    write_tiny_batch_model_dir(&model_dir)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(tiny_model_spec("conc-batch-qwen", &model_dir), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let key = "conc-batch-key";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            vegas_ttft_control: true,
            api_keys: vec![StaticApiKeyConfig {
                key_sha256: sha256_hex_str(key),
                role: ApiKeyRole::Admin,
                scope: "conc-scope".to_owned(),
                rpm_limit: 0,
                tpm_limit: 1_000_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            }],
            ..Default::default()
        },
        None,
        6,
    );
    let state = AppState::with_enterprise(pool, 6, 32, 2_000, ent);
    let batch_mgr = Arc::clone(&state.enterprise.batches);
    let vegas_ref = Arc::clone(&state.enterprise.vegas);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let total_items = 8usize;
    let mut lines = Vec::with_capacity(total_items);
    for idx in 0..total_items {
        let body_val = serde_json::from_str::<serde_json::Value>(
            r#"{"model":"conc-batch-qwen","messages":[{"role":"user","content":"hello world hello world"}],"max_tokens":20,"temperature":0.0}"#,
        )?;
        lines.push(serde_json::to_string(&serde_json::Map::from_iter([
            ("custom_id".to_owned(), serde_json::Value::String(format!("item-{idx}"))),
            ("body".to_owned(), body_val),
        ]))?);
    }
    let up_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("conc.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String(format!("{}\n", lines.join("\n")))),
    ]))?;
    let (c_up, up_body) = test_http_call(addr, "POST", "/v1/files", key, Some(&up_payload)).await?;
    assert_eq!(c_up, 200, "upload failed: {up_body}");
    let uploaded: FileObject = serde_json::from_str(&up_body)?;

    let create_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("input_file_id".to_owned(), serde_json::Value::String(uploaded.id)),
        ("endpoint".to_owned(), serde_json::Value::String("/v1/chat/completions".to_owned())),
    ]))?;
    let (c_batch, batch_body) =
        test_http_call(addr, "POST", "/v1/batches", key, Some(&create_payload)).await?;
    assert_eq!(c_batch, 200, "create failed: {batch_body}");
    let batch_obj: BatchObject = serde_json::from_str(&batch_body)?;

    let polled = wait_for_batch_completion(addr, &batch_obj.id, key).await?;
    assert_eq!(polled.request_counts.total, total_items as u64);
    assert_eq!(polled.request_counts.completed, total_items as u64);
    assert_eq!(polled.request_counts.failed, 0);
    assert!(polled.error_file_id.is_none());

    let worker_stats = batch_mgr.worker_stats();
    assert_eq!(worker_stats.active_workers, 0);
    assert!(
        worker_stats.peak_concurrent_workers >= 2 && worker_stats.peak_concurrent_workers <= 4,
        "expected bounded multi-worker concurrency in [2, 4], got {worker_stats:?}"
    );
    assert_eq!(vegas_ref.snapshot().active_batch, 0);

    let out_id = polled.output_file_id.ok_or("missing output_file_id")?;
    let (c_out, out_txt) =
        test_http_call(addr, "GET", &format!("/v1/files/{out_id}/content"), key, None).await?;
    assert_eq!(c_out, 200);
    let mut parsed_ids = Vec::new();
    for line in out_txt.lines().filter(|l| !l.trim().is_empty()) {
        let rec: serde_json::Value = serde_json::from_str(line)?;
        assert_eq!(rec["response"]["status_code"].as_u64(), Some(200));
        parsed_ids.push(
            rec["custom_id"]
                .as_str()
                .ok_or("missing custom_id")?
                .to_owned(),
        );
    }
    let expected_ids: Vec<String> = (0..total_items).map(|i| format!("item-{i}")).collect();
    assert_eq!(parsed_ids, expected_ids);

    server.abort();
    Ok(())
}

#[tokio::test]
async fn batch_concurrent_cancel_halts_pending_and_writes_zero_failed()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("model");
    let batch_dir = tmp.path().join("batches");
    write_tiny_batch_model_dir(&model_dir)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(tiny_model_spec("cancel-batch-qwen", &model_dir), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let key = "conc-cancel-key";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            vegas_ttft_control: true,
            api_keys: vec![StaticApiKeyConfig {
                key_sha256: sha256_hex_str(key),
                role: ApiKeyRole::Admin,
                scope: "conc-cancel".to_owned(),
                rpm_limit: 0,
                tpm_limit: 1_000_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            }],
            ..Default::default()
        },
        None,
        4,
    );
    let state = AppState::with_enterprise(pool, 4, 32, 2_000, ent);
    let batch_mgr = Arc::clone(&state.enterprise.batches);
    let vegas_ref = Arc::clone(&state.enterprise.vegas);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let total_items = 12usize;
    let mut lines = Vec::with_capacity(total_items);
    for idx in 0..total_items {
        let body_val = serde_json::from_str::<serde_json::Value>(
            r#"{"model":"cancel-batch-qwen","messages":[{"role":"user","content":"hello world hello world"}],"max_tokens":24,"temperature":0.0}"#,
        )?;
        lines.push(serde_json::to_string(&serde_json::Map::from_iter([
            ("custom_id".to_owned(), serde_json::Value::String(format!("c-{idx}"))),
            ("body".to_owned(), body_val),
        ]))?);
    }
    let up_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("filename".to_owned(), serde_json::Value::String("conc_cancel.jsonl".to_owned())),
        ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
        ("content".to_owned(), serde_json::Value::String(format!("{}\n", lines.join("\n")))),
    ]))?;
    let (c_up, up_body) = test_http_call(addr, "POST", "/v1/files", key, Some(&up_payload)).await?;
    assert_eq!(c_up, 200);
    let uploaded: FileObject = serde_json::from_str(&up_body)?;

    let create_payload = serde_json::to_string(&serde_json::Map::from_iter([
        ("input_file_id".to_owned(), serde_json::Value::String(uploaded.id)),
        ("endpoint".to_owned(), serde_json::Value::String("/v1/chat/completions".to_owned())),
    ]))?;
    let (c_batch, batch_body) =
        test_http_call(addr, "POST", "/v1/batches", key, Some(&create_payload)).await?;
    assert_eq!(c_batch, 200);
    let batch_obj: BatchObject = serde_json::from_str(&batch_body)?;

    let start_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let stats = batch_mgr.worker_stats();
        if stats.active_workers >= 1 || stats.peak_concurrent_workers >= 1 {
            break;
        }
        if std::time::Instant::now() >= start_deadline {
            return Err("batch workers never became active".into());
        }
        tokio::task::yield_now().await;
    }

    let (c_cancel, cancel_body) = test_http_call(
        addr,
        "POST",
        &format!("/v1/batches/{}/cancel", batch_obj.id),
        key,
        None,
    )
    .await?;
    assert_eq!(c_cancel, 200, "cancel call failed: {cancel_body}");

    let end_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let final_batch = loop {
        let (c_get, b_txt) =
            test_http_call(addr, "GET", &format!("/v1/batches/{}", batch_obj.id), key, None)
                .await?;
        assert_eq!(c_get, 200);
        let b: BatchObject = serde_json::from_str(&b_txt)?;
        if b.status == "cancelled" {
            break b;
        }
        assert_ne!(b.status, "failed", "cancelled batch must never fail: {b:?}");
        if std::time::Instant::now() >= end_deadline {
            return Err(format!("timed out waiting for cancelled: {b:?}").into());
        }
        tokio::task::yield_now().await;
    };

    assert_eq!(final_batch.request_counts.failed, 0);
    assert!(final_batch.error_file_id.is_none());
    assert_eq!(batch_mgr.worker_stats().active_workers, 0);
    assert_eq!(vegas_ref.snapshot().active_batch, 0);

    if let Some(out_id) = final_batch.output_file_id {
        let (c_out, out_txt) =
            test_http_call(addr, "GET", &format!("/v1/files/{out_id}/content"), key, None)
                .await?;
        assert_eq!(c_out, 200);
        let valid_lines: Vec<serde_json::Value> = out_txt
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(serde_json::from_str)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(valid_lines.len() as u64, final_batch.request_counts.completed);
    }

    server.abort();
    Ok(())
}

#[test]
fn restart_recovery_recounts_partial_jsonl_finalizes_file_meta_and_is_idempotent()
-> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    use crate::domain::BatchRequestCounts;

    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let batches_dir = root.join("batches");
    let files_dir = root.join("files");
    std::fs::create_dir_all(&batches_dir)?;
    std::fs::create_dir_all(&files_dir)?;

    let owner_bytes = br#"{"owner_scope":"scope-r"}"#;
    let batch_id = "b_partial_crash";
    let out_id = format!("file_out_{batch_id}");
    let err_id = format!("file_err_{batch_id}");
    let mut stale = BatchObject {
        id: batch_id.to_owned(),
        object: "batch".to_owned(),
        endpoint: "/v1/chat/completions".to_owned(),
        input_file_id: "file_in_1".to_owned(),
        completion_window: "24h".to_owned(),
        status: "in_progress".to_owned(),
        output_file_id: Some(out_id.clone()),
        error_file_id: None,
        created_at: 100,
        completed_at: None,
        cancelled_at: None,
        request_counts: BatchRequestCounts {
            total: 4,
            completed: 0,
            failed: 0,
        },
        metadata: BTreeMap::new(),
    };
    std::fs::write(batches_dir.join(format!("{batch_id}.owner.json")), owner_bytes)?;
    std::fs::write(
        batches_dir.join(format!("{batch_id}.meta.json")),
        serde_json::to_vec_pretty(&stale)?,
    )?;
    std::fs::write(
        files_dir.join(format!("{out_id}.jsonl")),
        "{\"id\":\"batch_req_1\",\"custom_id\":\"c1\"}\n\n{\"id\":\"batch_req_2\",\"custom_id\":\"c2\"}\n",
    )?;
    std::fs::write(
        files_dir.join(format!("{err_id}.jsonl")),
        "{\"id\":\"batch_req_3\",\"custom_id\":\"c3\"}\n",
    )?;

    // Also simulate a `cancelling` batch with 1 partial output line and an empty 0-byte error file.
    let cancel_id = "b_cancel_crash";
    let cancel_out = format!("file_out_{cancel_id}");
    let cancel_err = format!("file_err_{cancel_id}");
    stale.id = cancel_id.to_owned();
    stale.status = "cancelling".to_owned();
    stale.output_file_id = Some(cancel_out.clone());
    stale.error_file_id = Some(cancel_err.clone());
    std::fs::write(batches_dir.join(format!("{cancel_id}.owner.json")), owner_bytes)?;
    std::fs::write(
        batches_dir.join(format!("{cancel_id}.meta.json")),
        serde_json::to_vec_pretty(&stale)?,
    )?;
    std::fs::write(
        files_dir.join(format!("{cancel_out}.jsonl")),
        "{\"id\":\"batch_req_1\",\"custom_id\":\"x1\"}\n",
    )?;
    std::fs::write(files_dir.join(format!("{cancel_err}.jsonl")), "")?;

    let mgr = BatchManager::new(Some(&root.to_string_lossy()));
    assert_eq!(mgr.worker_stats().recovered_batches, 2);

    let access = TenantAccess {
        scope: Some("scope-r".to_owned()),
        is_admin: false,
    };
    let rec_prog = mgr.get_batch(batch_id, &access)?;
    assert_eq!(rec_prog.status, "failed");
    assert_eq!(rec_prog.request_counts.completed, 2);
    assert_eq!(rec_prog.request_counts.failed, 1);
    assert_eq!(rec_prog.error_file_id.as_deref(), Some(err_id.as_str()));
    assert_eq!(
        rec_prog.metadata.get("recovered_completed_lines").map(String::as_str),
        Some("2")
    );
    assert_eq!(
        rec_prog.metadata.get("recovered_failed_lines").map(String::as_str),
        Some("1")
    );
    assert!(rec_prog.metadata.contains_key("recovered_at"));
    assert_eq!(mgr.get_file(&out_id, &access)?.status, "processed");
    assert_eq!(mgr.get_file(&err_id, &access)?.status, "processed");

    let rec_cancel = mgr.get_batch(cancel_id, &access)?;
    assert_eq!(rec_cancel.status, "cancelled");
    assert_eq!(rec_cancel.request_counts.completed, 1);
    assert_eq!(rec_cancel.request_counts.failed, 0);
    assert!(rec_cancel.error_file_id.is_none());
    assert!(!files_dir.join(format!("{cancel_err}.jsonl")).exists());

    // Second restart reconciliation is idempotent.
    let mgr_again = BatchManager::new(Some(&root.to_string_lossy()));
    assert_eq!(mgr_again.worker_stats().recovered_batches, 0);
    assert_eq!(mgr_again.get_batch(batch_id, &access)?.request_counts.completed, 2);
    Ok(())
}
