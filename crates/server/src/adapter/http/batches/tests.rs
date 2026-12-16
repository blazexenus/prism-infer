use super::*;
use crate::adapter::http::build_router;
use crate::domain::{BatchObject, FileObject};
use crate::infra::enterprise::EnterpriseRuntime;
use crate::infra::enterprise::batches::BatchManager;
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
        .store_file("test.jsonl", "batch", b"{}\n")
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
    loop {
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
        tokio::task::yield_now().await;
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
                    scope: "batch-poll".to_owned(),
                    rpm_limit: 100,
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
                    role: ApiKeyRole::Inference,
                    scope: "poll-unrestricted".to_owned(),
                    rpm_limit: 100,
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
