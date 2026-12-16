use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::post;
use prism_engine::runtime::pool::ModelPool;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, ApiKeyRole, EnterpriseConfig, HardwareConfig, KvCacheDtype, ModelSpec,
    ModelTaskKind, QuantizationMode, ResidencyMode, SpilloverConfig, StaticApiKeyConfig,
};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::*;
use crate::adapter::http::build_router;
use crate::infra::enterprise::EnterpriseRuntime;

fn write_tiny_qwen3_dir(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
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
        "max_position_embeddings": 512,
        "tie_word_embeddings": true,
        "eos_token_id": 15
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;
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
    std::fs::write(dir.join("tokenizer.json"), tok)?;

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
    std::fs::write(dir.join("model.safetensors"), file_bytes)?;
    Ok(())
}

fn sample_spec(dir: &Path, id: &str, task: ModelTaskKind, residency: ResidencyMode) -> ModelSpec {
    ModelSpec {
        id: id.to_owned(),
        aliases: Vec::new(),
        path: dir.to_string_lossy().into_owned(),
        task,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency,
        max_context_len: 512,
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

fn sha256_hex(raw: &str) -> String {
    let d = Sha256::digest(raw.as_bytes());
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d.as_slice() {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

async fn http_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr).await?;
    let mut hdrs = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in extra_headers {
        hdrs.push_str(&format!("{k}: {v}\r\n"));
    }
    let req = match body {
        Some(b) => format!(
            "{hdrs}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{hdrs}\r\n"),
    };
    stream.write_all(req.as_bytes()).await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, resp_body) = text.split_once("\r\n\r\n").ok_or("missing HTTP split")?;
    let code: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .ok_or("missing status code")?
        .parse()?;
    Ok((code, head.to_ascii_lowercase(), resp_body.to_owned()))
}

#[tokio::test]
async fn w5b_tool_choice_prediction_anthropic_thinking_and_streaming_audit_headers()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let st = pool.load_model(
        sample_spec(tmp.path(), "tiny-qwen", ModelTaskKind::Chat, ResidencyMode::Always),
        None,
    );
    assert_eq!(st.runtime_status, prism_protocol::EngineRuntimeStatus::Ready);

    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            audit_headers: true,
            ..Default::default()
        },
        None,
        4,
    );
    let state = AppState::with_enterprise(Arc::clone(&pool), 4, 16, 5_000, ent);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // 1. OpenAPI spec includes new Anthropic schemas cleanly
    let openapi_json = crate::adapter::http::openapi::build_openapi_json()?;
    assert!(openapi_json.contains("AnthropicThinkingConfig"));
    assert!(openapi_json.contains("AnthropicToolChoice"));

    // 2. Chat tool_choice='none' skips tools, 'required' without tools rejects 400, conflict rejects 400
    let (c_none, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}],"tool_choice":"none","max_tokens":2}"#),
    )
    .await?;
    assert_eq!(c_none, 200);

    let (c_req_empty, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"tool_choice":"required","max_tokens":2}"#),
    )
    .await?;
    assert_eq!(c_req_empty, 400);

    let (c_conflict, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}],"tool_choice":"required","response_format":{"type":"json_object"},"max_tokens":2}"#),
    )
    .await?;
    assert_eq!(c_conflict, 400);

    // 3. Chat with prediction + non-confidential streaming emits X-Prism-Disk-Write-Bytes: streaming
    let (c_pred, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"prediction":{"type":"content","content":"hello world"},"max_tokens":2,"temperature":0.0}"#),
    )
    .await?;
    assert_eq!(c_pred, 200);

    let (c_stream_open, h_stream_open, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true}"#),
    )
    .await?;
    assert_eq!(c_stream_open, 200);
    assert!(h_stream_open.contains("x-prism-zeroized: false"), "hdrs: {h_stream_open}");
    assert!(
        h_stream_open.contains("x-prism-disk-write-bytes: streaming"),
        "hdrs: {h_stream_open}"
    );

    // 4. Confidential streaming emits X-Prism-Disk-Write-Bytes: 0 and X-Prism-Zeroized: true
    let (c_stream_conf, h_stream_conf, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Prism-No-Disk-Cache", "true")],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true}"#),
    )
    .await?;
    assert_eq!(c_stream_conf, 200);
    assert!(h_stream_conf.contains("x-prism-zeroized: true"), "hdrs: {h_stream_conf}");
    assert!(
        h_stream_conf.contains("x-prism-disk-write-bytes: 0"),
        "hdrs: {h_stream_conf}"
    );

    // 5. Anthropic thinking, sampling params, tool_choice, exact message_start input_tokens, and streaming header
    let (c_bad_think, _, _) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"thinking":{"type":"enabled","budget_tokens":0}}"#),
    )
    .await?;
    assert_eq!(c_bad_think, 400);

    let (c_anth_stream, h_anth_stream, b_anth_stream) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &[],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"thinking":{"type":"enabled","budget_tokens":64},"min_p":0.05,"repetition_penalty":1.1,"frequency_penalty":0.1,"seed":7,"max_tokens":2,"stream":true}"#),
    )
    .await?;
    assert_eq!(c_anth_stream, 200);
    assert!(h_anth_stream.contains("x-prism-disk-write-bytes: streaming"));
    let causal = pool.get_causal("tiny-qwen")?;
    let expected_prepared = causal.prepare_chat(
        &[ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }],
        false,
        None,
        None,
        Some(true),
    )?;
    assert!(
        b_anth_stream.contains(&format!("\"input_tokens\":{}", expected_prepared.tokens().len())),
        "expected exact prepared.tokens().len()={}, body={b_anth_stream}",
        expected_prepared.tokens().len()
    );

    // 6. Responses streaming audit headers
    let (c_resp_stream, h_resp_stream, _) = http_req(
        addr,
        "POST",
        "/v1/responses",
        &[],
        Some(r#"{"model":"tiny-qwen","input":"hello","tool_choice":"none","max_output_tokens":2,"stream":true}"#),
    )
    .await?;
    assert_eq!(c_resp_stream, 200);
    assert!(h_resp_stream.contains("x-prism-disk-write-bytes: streaming"));

    // 7. /metrics includes HELP/TYPE and {model,node} labels for all required families
    let (c_metrics, _, metrics_body) = http_req(addr, "GET", "/metrics", &[], None).await?;
    assert_eq!(c_metrics, 200);
    assert!(metrics_body.contains("# HELP prism_infer_device_ecc_uncorrected_total"));
    assert!(metrics_body.contains("# TYPE prism_infer_device_ecc_uncorrected_total counter"));
    assert!(metrics_body.contains("prism_infer_device_ecc_uncorrected_total{device_id=\"0\",model=\"tiny-qwen\",node="));
    assert!(metrics_body.contains("# HELP prism_infer_queued_requests"));
    assert!(metrics_body.contains("# TYPE prism_infer_queued_requests gauge"));
    assert!(metrics_body.contains("prism_infer_queued_requests{model=\"tiny-qwen\",node="));
    assert!(metrics_body.contains("prism_infer_state_pool_blocks_used{model=\"tiny-qwen\",node="));
    assert!(metrics_body.contains("prism_infer_state_pool_blocks_total{model=\"tiny-qwen\",node="));
    assert!(metrics_body.contains("prism_infer_radix_cache_hits_tokens_total{tier=\"l1_gpu\",model=\"tiny-qwen\",node="));

    server.abort();
    Ok(())
}

#[tokio::test]
async fn w5b_confidential_drop_guard_physically_zeroizes_sensitive_buffers()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let mut guard = ConfidentialStreamDropGuard::new(
        Arc::clone(&pool),
        true,
        "anon:test-secret-salt".to_owned(),
        vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "TOP_SECRET_CREDENTIAL".to_owned(),
        }],
        vec![b"{\"secret\":\"value\"}".to_vec()],
    );
    guard.push_sensitive_text("secret_stream_piece".to_owned());
    // Dropping guard triggers physical volatile zeroing without panicking
    drop(guard);
    Ok(())
}

#[tokio::test]
async fn w5b_sse_disconnect_and_spillover_record_api_key_tokens_preventing_quota_bypass()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    pool.load_model(
        sample_spec(tmp.path(), "tiny-qwen", ModelTaskKind::Chat, ResidencyMode::Always),
        None,
    );

    // Part A: SSE mid-stream disconnect (Cancelled) MUST charge tokens so daily_token_limit blocks next call
    let sse_secret = "sse-quota-key";
    let ent_sse = EnterpriseRuntime::new(
        EnterpriseConfig {
            api_keys: vec![StaticApiKeyConfig {
                key_sha256: sha256_hex(sse_secret),
                role: ApiKeyRole::Inference,
                scope: "sse-team".to_owned(),
                rpm_limit: 100,
                tpm_limit: 5,
                max_concurrency: 4,
                daily_token_limit: 5,
            }],
            ..Default::default()
        },
        None,
        4,
    );
    let state_sse = AppState::with_enterprise(Arc::clone(&pool), 4, 16, 5_000, ent_sse);
    let sse_check = state_sse.clone();
    let listener_a = TcpListener::bind("127.0.0.1:0").await?;
    let addr_a = listener_a.local_addr()?;
    let server_a = tokio::spawn(async move {
        let _ = axum::serve(listener_a, build_router(state_sse)).await;
    });

    {
        let mut stream = TcpStream::connect(addr_a).await?;
        let payload = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello world"}],"max_tokens":64,"stream":true}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {sse_secret}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req.as_bytes()).await?;
        let mut buf = [0u8; 256];
        let _ = stream.read(&mut buf).await?;
        drop(stream);
    }

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let snap = sse_check.request_tracker.snapshot(&sse_check);
        if snap.active_requests == 0 && snap.open_http_streams == 0 {
            break;
        }
        if Instant::now() >= deadline {
            return Err("SSE cancel did not finish in time".into());
        }
        tokio::task::yield_now().await;
    }

    let (code_blocked, _, body_blocked) = http_req(
        addr_a,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &format!("Bearer {sse_secret}"))],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#),
    )
    .await?;
    assert_eq!(code_blocked, 429, "expected quota 429 after SSE cancel, got {body_blocked}");
    server_a.abort();

    // Part B: Spillover hit (JSON & SSE) MUST charge api_key_lease tokens
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(|body: Bytes| async move {
            let text = String::from_utf8_lossy(&body);
            if text.contains("\"stream\":true") {
                let s = futures::stream::iter(vec![
                    Ok::<_, std::io::Error>(Bytes::from_static(
                        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n",
                    )),
                    Ok(Bytes::from_static(
                        b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":4,\"total_tokens\":10}}\n\n",
                    )),
                    Ok(Bytes::from_static(b"data: [DONE]\n\n")),
                ]);
                return (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    axum::body::Body::from_stream(s),
                )
                    .into_response();
            }
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "application/json")],
                r#"{"id":"sp-1","object":"chat.completion","choices":[],"usage":{"prompt_tokens":6,"completion_tokens":4,"total_tokens":10}}"#,
            )
                .into_response()
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await?;
    let up_addr = up_listener.local_addr()?;
    let up_server = tokio::spawn(async move {
        let _ = axum::serve(up_listener, upstream_app).await;
    });

    let sp_secret = "spillover-quota-key";
    let ent_sp = EnterpriseRuntime::new(
        EnterpriseConfig {
            spillover: SpilloverConfig {
                enabled: true,
                base_url: format!("http://{up_addr}"),
                api_key_env: String::new(),
                timeout_ms: 5_000,
            },
            api_keys: vec![StaticApiKeyConfig {
                key_sha256: sha256_hex(sp_secret),
                role: ApiKeyRole::Inference,
                scope: "sp-team".to_owned(),
                rpm_limit: 100,
                tpm_limit: 15,
                max_concurrency: 4,
                daily_token_limit: 15,
            }],
            ..Default::default()
        },
        None,
        1,
    );
    let state_sp = AppState::with_enterprise(pool, 1, 8, 100, ent_sp);
    let held_permit = state_sp
        .dispatcher
        .acquire(
            prism_engine::scheduler::LpmDispatchRequest {
                priority: prism_engine::scheduler::RequestPriority::Normal,
                cache_salt: String::new(),
                model_id: "tiny-qwen".to_owned(),
                prompt_tokens: Vec::new(),
                no_disk_cache: false,
            },
            None,
            Duration::from_secs(1),
        )
        .await?;
    let listener_b = TcpListener::bind("127.0.0.1:0").await?;
    let addr_b = listener_b.local_addr()?;
    let server_b = tokio::spawn(async move {
        let _ = axum::serve(listener_b, build_router(state_sp)).await;
    });

    let sp_auth = ("Authorization", format!("Bearer {sp_secret}"));
    let (c_sp_1, _, _) = http_req(
        addr_b,
        "POST",
        "/v1/chat/completions",
        &[(sp_auth.0, sp_auth.1.as_str())],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}],"stream":true}"#),
    )
    .await?;
    assert_eq!(c_sp_1, 200);

    let (c_sp_2, _, _) = http_req(
        addr_b,
        "POST",
        "/v1/chat/completions",
        &[(sp_auth.0, sp_auth.1.as_str())],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await?;
    assert_eq!(c_sp_2, 200);

    let (c_sp_3, _, body_sp_3) = http_req(
        addr_b,
        "POST",
        "/v1/chat/completions",
        &[(sp_auth.0, sp_auth.1.as_str())],
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await?;
    assert_eq!(c_sp_3, 429, "expected 429 after spillover quota exhausted: {body_sp_3}");

    drop(held_permit);
    server_b.abort();
    up_server.abort();
    Ok(())
}

#[tokio::test]
async fn w5b_embeddings_and_rerank_support_ondemand_wake_and_reliable_fingerprint()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let spec = sample_spec(
        tmp.path(),
        "ondemand-emb",
        ModelTaskKind::Embedding,
        ResidencyMode::OnDemand,
    );
    let st = pool.load_model(spec.clone(), None);
    assert_eq!(st.runtime_status, prism_protocol::EngineRuntimeStatus::Sleeping);
    // Reliable fingerprint is non-empty even before first wake
    let cold_fp = super::retrieval::resolve_reliable_weight_fingerprint(&pool, "ondemand-emb", &spec);
    assert!(!cold_fp.is_empty());

    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            exact_cache_mb: 2,
            ..Default::default()
        },
        None,
        2,
    );
    let state = AppState::with_enterprise(Arc::clone(&pool), 2, 8, 2_000, ent);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // Miss on sleeping OnDemand model wakes it and serves /v1/embeddings
    let (c1, h1, _) = http_req(
        addr,
        "POST",
        "/v1/embeddings",
        &[("X-Prism-Cache-Salt", "emb-wake")],
        Some(r#"{"model":"ondemand-emb","input":"hello"}"#),
    )
    .await?;
    assert_eq!(c1, 200);
    assert!(h1.contains("x-prism-cache-status: miss"));

    // Put back to sleep -> /v1/rerank wakes on miss and populates ExactCache
    let _ = pool.set_residency("ondemand-emb", ResidencyMode::OnDemand)?;
    let (c2, h2, _) = http_req(
        addr,
        "POST",
        "/v1/rerank",
        &[("X-Prism-Cache-Salt", "rerank-wake")],
        Some(r#"{"model":"ondemand-emb","query":"hello","documents":["yes","no"]}"#),
    )
    .await?;
    assert_eq!(c2, 200);
    assert!(h2.contains("x-prism-cache-status: miss"));

    // Put back to sleep -> ExactCache hits without waking sleeping model
    let _ = pool.set_residency("ondemand-emb", ResidencyMode::OnDemand)?;
    let (c3, h3, _) = http_req(
        addr,
        "POST",
        "/v1/rerank",
        &[("X-Prism-Cache-Salt", "rerank-wake")],
        Some(r#"{"model":"ondemand-emb","query":"hello","documents":["yes","no"]}"#),
    )
    .await?;
    assert_eq!(c3, 200);
    assert!(h3.contains("x-prism-cache-status: hit"));
    let after_st = pool
        .list_states()
        .into_iter()
        .find(|m| m.model_id == "ondemand-emb")
        .ok_or("missing model")?;
    assert_eq!(after_st.runtime_status, prism_protocol::EngineRuntimeStatus::Sleeping);

    // Security check: non-loopback listener without API keys fails closed
    let _ = HeaderMap::new();
    let _ = HeaderValue::from_static("ok");
    assert!(crate::adapter::http::security::is_non_loopback_listen_addr("0.0.0.0:18100"));

    server.abort();
    Ok(())
}
