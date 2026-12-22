use std::path::Path;

use prism_engine::runtime::pool::ModelPool;
use prism_hal::{HalDevice, HalDeviceHealth};
use prism_protocol::{
    AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind, QuantizationMode,
    ResidencyMode,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::*;
use crate::adapter::http::build_router;
use crate::infra::supervisor::{
    DeviceHealthGuard, DeviceHealthThresholds, ShmSupervisor, ShmSupervisorConfig, ShmWorkerState,
};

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
        "max_position_embeddings": 128,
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

fn load_tiny_pool(dir: &Path, model_id: &str) -> Result<Arc<ModelPool>, Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    let spec = ModelSpec {
        id: model_id.to_owned(),
        aliases: Vec::new(),
        path: dir.to_string_lossy().into_owned(),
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
    let st = pool.load_model(spec, None);
    if st.runtime_status != prism_protocol::EngineRuntimeStatus::Ready {
        return Err(format!("failed to load tiny pool: {}", st.message).into());
    }
    Ok(pool)
}

async fn http_roundtrip(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr).await?;
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    };
    stream.write_all(req.as_bytes()).await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, resp_body) = text.split_once("\r\n\r\n").ok_or("missing HTTP header split")?;
    let status_line = head.lines().next().ok_or("missing status line")?;
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("missing status code")?
        .parse()?;
    Ok((code, head.to_ascii_lowercase(), resp_body.to_owned()))
}

#[tokio::test]
async fn healthz_devices_and_fail_closed_gate_work_across_thermal_ecc_and_shm()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let pool = load_tiny_pool(tmp.path(), "tiny-qwen")?;

    let hg = Arc::new(DeviceHealthGuard::with_devices(
        &[0],
        DeviceHealthThresholds {
            probe_interval_ms: 60_000,
            ..DeviceHealthThresholds::default()
        },
    ));
    hg.evaluate_health(
        0,
        Ok(HalDeviceHealth {
            temp_celsius: 52.0,
            ecc_uncorrected_errors: 0,
            vram_used_bytes: 512,
            vram_total_bytes: 8192,
            throttled: false,
            healthy: true,
        }),
    );
    let sup = Arc::new(ShmSupervisor::new(ShmSupervisorConfig {
        heartbeat_timeout: Duration::from_millis(2_000),
        recovery_deadline: Duration::from_millis(3_000),
        shm_ring_bytes: 4096,
    }));
    sup.register_worker("w0", 0, vec!["tiny-qwen".to_owned()])?;
    sup.register_worker("w1", 0, vec!["healthy-other".to_owned()])?;

    let state = AppState::with_supervisor(pool, 4, 32, 5_000, Arc::clone(&hg), Arc::clone(&sup));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let (code, _, body) = http_roundtrip(addr, "GET", "/healthz/devices", None).await?;
    assert_eq!(code, 200);
    let snap: DevicesHealthzResponse = serde_json::from_str(&body)?;
    assert_eq!(snap.status, SupervisorOverallStatus::Healthy);
    assert!(snap.dispatchable);
    assert_eq!(snap.shm_supervisor.total_workers, 2);

    let (heal_release_tx, heal_release_rx) = std::sync::mpsc::channel::<()>();
    let heal_gate = std::sync::Mutex::new(Some(heal_release_rx));
    sup.set_recovery_callback(Arc::new(move |_| {
        if let Ok(mut guard) = heal_gate.lock()
            && let Some(rx) = guard.take()
        {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
        Ok(())
    }));

    sup.report_device_lost("w0", "simulated HAL_ERR_DEVICE_LOST");
    let lease_other = sup.bind_request_cancel(
        Some("healthy-other"),
        Some(&hg),
        Arc::new(AtomicBool::new(false)),
    )?;
    drop(lease_other);

    let chat_req = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#;
    let (code_lost, headers_lost, _) =
        http_roundtrip(addr, "POST", "/v1/chat/completions", Some(chat_req)).await?;
    assert_eq!(code_lost, 503);
    assert!(headers_lost.contains("retry-after: 2"));
    let _ = heal_release_tx.send(());

    let heal_deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let (code_healed, _, healed_body) =
            http_roundtrip(addr, "GET", "/healthz/devices", None).await?;
        let healed_snap: DevicesHealthzResponse = serde_json::from_str(&healed_body)?;
        let w0 = healed_snap
            .shm_supervisor
            .workers
            .iter()
            .find(|w| w.worker_id == "w0")
            .ok_or("missing w0")?;
        if code_healed == 200 && w0.state == ShmWorkerState::Healthy && w0.generation == 2 {
            assert_eq!(healed_snap.shm_supervisor.recovery_success_total, 1);
            break;
        }
        if Instant::now() >= heal_deadline {
            return Err(format!("w0 did not heal within 3s: {healed_snap:?}").into());
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let (code_ok, _, _) =
        http_roundtrip(addr, "POST", "/v1/chat/completions", Some(chat_req)).await?;
    assert_eq!(code_ok, 200);

    hg.evaluate_health(
        0,
        Ok(HalDeviceHealth {
            temp_celsius: 60.0,
            ecc_uncorrected_errors: 1,
            vram_used_bytes: 512,
            vram_total_bytes: 8192,
            throttled: false,
            healthy: true,
        }),
    );
    let (code_ecc, headers_ecc, body_ecc) =
        http_roundtrip(addr, "GET", "/healthz/devices", None).await?;
    assert_eq!(code_ecc, 503);
    assert!(headers_ecc.contains("retry-after: 2"));
    let ecc_snap: DevicesHealthzResponse = serde_json::from_str(&body_ecc)?;
    assert_eq!(ecc_snap.quarantined_device_count, 1);
    let (code_chat_ecc, chat_hdrs, _) =
        http_roundtrip(addr, "POST", "/v1/chat/completions", Some(chat_req)).await?;
    assert_eq!(code_chat_ecc, 503);
    assert!(chat_hdrs.contains("retry-after: 2"));

    server.abort();
    Ok(())
}

#[tokio::test]
async fn high_concurrency_and_mid_sse_disconnect_release_all_slots_with_zero_leaks()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let pool = load_tiny_pool(tmp.path(), "tiny-qwen")?;

    let state = AppState::new(pool, 8, 64, 5_000);
    let state_check = state.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let mut tasks = Vec::new();
    for idx in 0..60usize {
        tasks.push(tokio::spawn(async move {
            let mut stream = TcpStream::connect(addr).await?;
            if idx % 3 == 0 {
                let payload = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"max_tokens":100,"stream":true}"#;
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
                    payload.len()
                );
                stream.write_all(req.as_bytes()).await?;
                let mut buf = [0u8; 64];
                let _ = stream.read(&mut buf).await;
                drop(stream);
            } else if idx % 3 == 1 {
                let payload = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":false}"#;
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                stream.write_all(req.as_bytes()).await?;
                let mut raw = Vec::new();
                let _ = stream.read_to_end(&mut raw).await;
            } else {
                let payload = r#"{"model":"tiny-qwen","input":["hello","world"]}"#;
                let req = format!(
                    "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                stream.write_all(req.as_bytes()).await?;
                let mut raw = Vec::new();
                let _ = stream.read_to_end(&mut raw).await;
            }
            Ok::<(), std::io::Error>(())
        }));
    }
    for t in tasks {
        let _ = t.await;
    }

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let snap = state_check.request_tracker.snapshot(&state_check);
        if snap.active_requests == 0
            && snap.open_http_streams == 0
            && snap.available_permits == snap.max_concurrency
            && state_check.shm_supervisor.active_request_leases() == 0
        {
            assert_eq!(snap.queued_requests, 0);
            assert_eq!(snap.total_requests, 60);
            assert_eq!(snap.completed_requests + snap.aborted_requests, 60);
            assert!(snap.aborted_requests > 0);
            break;
        }
        if Instant::now() >= deadline {
            return Err(format!("slot/lease leak after cancellation: {snap:?}").into());
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    server.abort();
    Ok(())
}

#[tokio::test]
async fn gateway_metrics_topology_residency_and_responses_endpoints()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_tiny_qwen3_dir(tmp.path())?;
    let pool = load_tiny_pool(tmp.path(), "tiny-qwen")?;

    let state = AppState::new(pool, 4, 8, 2_000);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    async fn http_call(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> Result<String, std::io::Error> {
        let mut stream = TcpStream::connect(addr).await?;
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
        };
        stream.write_all(req.as_bytes()).await?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await?;
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    let metrics = http_call(addr, "GET", "/metrics", None).await?;
    assert!(metrics.starts_with("HTTP/1.1 200"));
    assert!(metrics.contains("prism_infer_active_requests"));
    assert!(metrics.contains("prism_infer_model_ready{model_id=\"tiny-qwen\""));

    let topo = http_call(addr, "GET", "/admin/v1/topology", None).await?;
    assert!(topo.starts_with("HTTP/1.1 200"));
    assert!(topo.contains("\"total_memory_bytes\""));
    assert!(topo.contains("\"engine_version\""));
    assert!(topo.contains(&format!(
        "\"format_version\":{}",
        prism_protocol::PRISM_FORMAT_VERSION
    )));
    assert!(topo.contains("\"exec_plan\""));
    assert!(topo.contains("\"tiny-qwen\""));

    let healthz = http_call(addr, "GET", "/healthz", None).await?;
    assert!(healthz.starts_with("HTTP/1.1 200"));
    assert!(healthz.contains("\"engine_version\""));
    assert!(healthz.contains(&format!(
        "\"format_version\":{}",
        prism_protocol::PRISM_FORMAT_VERSION
    )));

    let res_ok = http_call(addr, "GET", "/admin/v1/models/tiny-qwen/residency", None).await?;
    assert!(res_ok.starts_with("HTTP/1.1 200"));
    assert!(res_ok.contains("\"placement_tier\""));

    let res_404 = http_call(addr, "GET", "/admin/v1/models/missing/residency", None).await?;
    assert!(res_404.starts_with("HTTP/1.1 404"));

    let models = http_call(addr, "GET", "/v1/models", None).await?;
    assert!(models.starts_with("HTTP/1.1 200"));
    assert!(models.contains("\"runtime_status\""));
    assert!(models.contains("\"placement_tier\""));

    let resp = http_call(
        addr,
        "POST",
        "/v1/responses",
        Some(r#"{"model":"tiny-qwen","input":"hello","max_output_tokens":4,"temperature":0.0,"min_p":0.05,"frequency_penalty":0.1}"#),
    )
    .await?;
    assert!(resp.starts_with("HTTP/1.1 200"));
    assert!(resp.contains("\"object\":\"response\""));
    assert!(resp.contains("\"output_text\""));

    let resp_sse = http_call(
        addr,
        "POST",
        "/v1/responses",
        Some(r#"{"model":"tiny-qwen","input":"hello","max_output_tokens":4,"temperature":0.0,"stream":true}"#),
    )
    .await?;
    assert!(resp_sse.starts_with("HTTP/1.1 200"));
    assert!(resp_sse.contains("event: response.created"));
    assert!(resp_sse.contains("event: response.completed"));

    // Verify stop sequence hit returns 200 OK (non-stream) and [DONE] (stream), never 408!
    let base_chat = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"seed":7}"#),
    )
    .await?;
    assert!(base_chat.starts_with("HTTP/1.1 200"));
    let (_, base_json_str) = base_chat.split_once("\r\n\r\n").ok_or("missing split")?;
    let base_val: serde_json::Value = serde_json::from_str(base_json_str)?;
    let generated = base_val["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    if let Some(first_ch) = generated.chars().next() {
        let stop_tok = first_ch.to_string();
        let stop_body = serde_json::to_string(&serde_json::Map::from_iter([
            ("model".to_owned(), serde_json::Value::String("tiny-qwen".to_owned())),
            (
                "messages".to_owned(),
                serde_json::Value::Array(vec![serde_json::Map::from_iter([
                    ("role".to_owned(), serde_json::Value::String("user".to_owned())),
                    ("content".to_owned(), serde_json::Value::String("hello".to_owned())),
                ])
                .into()]),
            ),
            ("max_tokens".to_owned(), serde_json::Value::from(4)),
            ("temperature".to_owned(), serde_json::Value::from(0.0)),
            ("seed".to_owned(), serde_json::Value::from(7)),
            ("stop".to_owned(), serde_json::Value::Array(vec![stop_tok.clone().into()])),
        ]))?;
        let stop_non_stream = http_call(addr, "POST", "/v1/chat/completions", Some(&stop_body)).await?;
        assert!(stop_non_stream.starts_with("HTTP/1.1 200"), "got: {stop_non_stream}");
        assert!(stop_non_stream.contains("\"finish_reason\":\"stop\""));

        let stop_stream_body = serde_json::to_string(&serde_json::Map::from_iter([
            ("model".to_owned(), serde_json::Value::String("tiny-qwen".to_owned())),
            (
                "messages".to_owned(),
                serde_json::Value::Array(vec![serde_json::Map::from_iter([
                    ("role".to_owned(), serde_json::Value::String("user".to_owned())),
                    ("content".to_owned(), serde_json::Value::String("hello".to_owned())),
                ])
                .into()]),
            ),
            ("max_tokens".to_owned(), serde_json::Value::from(4)),
            ("temperature".to_owned(), serde_json::Value::from(0.0)),
            ("seed".to_owned(), serde_json::Value::from(7)),
            ("stream".to_owned(), serde_json::Value::Bool(true)),
            ("stop".to_owned(), serde_json::Value::Array(vec![stop_tok.clone().into()])),
        ]))?;
        let stop_stream =
            http_call(addr, "POST", "/v1/chat/completions", Some(&stop_stream_body)).await?;
        assert!(stop_stream.starts_with("HTTP/1.1 200"));
        assert!(stop_stream.contains("\"finish_reason\":\"stop\""));
        assert!(stop_stream.contains("data: [DONE]"));

        let anth_stop_body = serde_json::to_string(&serde_json::Map::from_iter([
            ("model".to_owned(), serde_json::Value::String("tiny-qwen".to_owned())),
            (
                "messages".to_owned(),
                serde_json::Value::Array(vec![serde_json::Map::from_iter([
                    ("role".to_owned(), serde_json::Value::String("user".to_owned())),
                    ("content".to_owned(), serde_json::Value::String("hello".to_owned())),
                ])
                .into()]),
            ),
            ("max_tokens".to_owned(), serde_json::Value::from(4)),
            ("temperature".to_owned(), serde_json::Value::from(0.0)),
            ("stop_sequences".to_owned(), serde_json::Value::Array(vec![stop_tok.into()])),
        ]))?;
        let anth_stop = http_call(addr, "POST", "/v1/messages", Some(&anth_stop_body)).await?;
        assert!(anth_stop.starts_with("HTTP/1.1 200"), "got: {anth_stop}");
        assert!(anth_stop.contains("\"stop_reason\":\"stop_sequence\""));
    }

    let anth = http_call(
        addr,
        "POST",
        "/v1/messages",
        Some(r#"{"model":"tiny-qwen","system":"You are concise.","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0}"#),
    )
    .await?;
    assert!(anth.starts_with("HTTP/1.1 200"));
    assert!(anth.contains("\"type\":\"message\""));
    assert!(anth.contains("\"stop_reason\""));

    let anth_sse = http_call(
        addr,
        "POST",
        "/v1/messages",
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"max_tokens":4,"temperature":0.0,"stream":true}"#),
    )
    .await?;
    assert!(anth_sse.starts_with("HTTP/1.1 200"));
    assert!(anth_sse.contains("event: message_start"));
    assert!(anth_sse.contains("event: message_stop"));

    // Text-only tiny-qwen has no registered vision encoder -> fail-closed 400 on image payloads.
    let oai_mm = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"tiny-qwen","messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}],"max_tokens":4,"temperature":0.0}"#),
    )
    .await?;
    assert!(oai_mm.starts_with("HTTP/1.1 400"));
    assert!(oai_mm.contains("no multimodal encoder registered"));

    server.abort();
    Ok(())
}

#[cfg(test)]
mod enterprise_and_spillover_http_tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, header};
    use axum::response::IntoResponse;
    use axum::routing::post;
    use futures::StreamExt;
    use prism_engine::policy::pii::PiiRedactor;
    use prism_engine::runtime::pool::ModelPool;
    use prism_hal::HalDevice;
    use prism_protocol::{
        AccelBackend, ApiKeyRole, EnterpriseConfig, HardwareConfig, KvCacheDtype, ModelSpec,
        ModelTaskKind, QuantizationMode, ResidencyMode, SpilloverConfig, StaticApiKeyConfig,
    };
    use sha2::{Digest, Sha256};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use crate::adapter::http::{AppState, build_router, spillover_forwarded_to_response};
    use crate::domain::{BatchObject, FileObject, SpilloverTrigger};
    use crate::infra::enterprise::EnterpriseRuntime;
    use crate::infra::enterprise::spillover::SpilloverClient;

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
            "max_position_embeddings": 128,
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

    fn load_tiny_pool(dir: &Path, model_id: &str) -> Result<Arc<ModelPool>, Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let st = pool.load_model(
            ModelSpec {
                id: model_id.to_owned(),
                aliases: Vec::new(),
                path: dir.to_string_lossy().into_owned(),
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
            },
            None,
        );
        if st.runtime_status != prism_protocol::EngineRuntimeStatus::Ready {
            return Err(format!("model load failed: {}", st.message).into());
        }
        Ok(pool)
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
    async fn end_to_end_enterprise_audit_cache_auth_dashboard_and_batches()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let model_dir = tmp.path().join("model");
        let batch_dir = tmp.path().join("batches");
        std::fs::create_dir_all(&model_dir)?;
        write_tiny_qwen3_dir(&model_dir)?;
        let pool = load_tiny_pool(&model_dir, "tiny-qwen")?;

        let api_secret = "enterprise-key-01";
        let cfg = EnterpriseConfig {
            audit_headers: true,
            pii_redaction: true,
            exact_cache_mb: 4,
            batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
            vegas_ttft_control: true,
            spillover: SpilloverConfig::default(),
            api_keys: vec![StaticApiKeyConfig {
                key_sha256: sha256_hex(api_secret),
                role: ApiKeyRole::Inference,
                scope: "qa-team".to_owned(),
                rpm_limit: 50,
                tpm_limit: 100_000,
                max_concurrency: 4,
                daily_token_limit: 1_000_000,
            }],
            studio_allowed_roots: Vec::new(),
        };
        let state = AppState::with_enterprise(pool, 4, 16, 5_000, EnterpriseRuntime::new(cfg, None, 4));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let chat_body = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello 13800138000"}],"max_tokens":3,"temperature":0.0,"seed":1}"#;
        let (code_unauth, _, _) =
            http_req(addr, "POST", "/v1/chat/completions", &[], Some(chat_body)).await?;
        assert_eq!(code_unauth, 401);

        let auth_hdr = ("Authorization", "Bearer enterprise-key-01");

        let (code_miss, hdr_miss, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &[auth_hdr, ("X-Prism-Cache-Salt", "tenant-1")],
            Some(chat_body),
        )
        .await?;
        assert_eq!(code_miss, 200);
        assert!(hdr_miss.contains("x-prism-cache-status: miss"));
        assert!(hdr_miss.contains("x-prism-zeroized: false"));
        assert!(hdr_miss.contains("x-prism-disk-write-bytes: 0"));

        let (code_hit, hdr_hit, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &[auth_hdr, ("X-Prism-Cache-Salt", "tenant-1")],
            Some(chat_body),
        )
        .await?;
        assert_eq!(code_hit, 200);
        assert!(hdr_hit.contains("x-prism-cache-status: hit"));

        let (code_other_salt, hdr_other_salt, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &[auth_hdr, ("X-Prism-Cache-Salt", "tenant-2")],
            Some(chat_body),
        )
        .await?;
        assert_eq!(code_other_salt, 200);
        assert!(hdr_other_salt.contains("x-prism-cache-status: miss"));

        let (code_conf, hdr_conf, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &[
                auth_hdr,
                ("X-Prism-Cache-Salt", "tenant-1"),
                ("X-Prism-No-Disk-Cache", "true"),
            ],
            Some(chat_body),
        )
        .await?;
        assert_eq!(code_conf, 200);
        assert!(hdr_conf.contains("x-prism-cache-status: bypass"));
        assert!(hdr_conf.contains("x-prism-zeroized: true"));
        assert!(hdr_conf.contains("x-prism-disk-write-bytes: 0"));

        let anth_body = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0.0}"#;
        let (code_anth, hdr_anth, _) = http_req(
            addr,
            "POST",
            "/v1/messages",
            &[("x-api-key", api_secret), ("X-Prism-No-Disk-Cache", "true")],
            Some(anth_body),
        )
        .await?;
        assert_eq!(code_anth, 200);
        assert!(hdr_anth.contains("x-prism-zeroized: true"));
        assert!(hdr_anth.contains("x-prism-disk-write-bytes: 0"));

        let (code_root, hdr_root, _) = http_req(addr, "GET", "/", &[], None).await?;
        assert_eq!(code_root, 307);
        assert!(hdr_root.contains("location: /dashboard"));

        let (code_dash_unauth, _, dash_html) = http_req(addr, "GET", "/dashboard", &[], None).await?;
        assert_eq!(code_dash_unauth, 200);
        #[cfg(feature = "embed-web-ui")]
        assert!(dash_html.contains("prism-infer") && dash_html.contains("root"));
        #[cfg(not(feature = "embed-web-ui"))]
        assert!(dash_html.contains("Telemetry Dashboard"));

        let (code_nested_missing_js, _, _) = http_req(
            addr,
            "GET",
            "/dashboard/nested/route/assets/missing-chunk.js",
            &[],
            None,
        )
        .await?;
        assert_eq!(code_nested_missing_js, 404);

        let (code_snap_unauth, _, _) =
            http_req(addr, "GET", "/dashboard/api/snapshot", &[], None).await?;
        assert_eq!(code_snap_unauth, 401);

        let (code_snap, _, snap_json) =
            http_req(addr, "GET", "/dashboard/api/snapshot", &[auth_hdr], None).await?;
        assert_eq!(code_snap, 200);
        assert!(snap_json.contains("\"exact_cache\""));
        assert!(snap_json.contains("\"vegas\""));
        assert!(snap_json.contains("\"ttft_p99_ms\""));

        let (code_metrics, _, metrics_txt) =
            http_req(addr, "GET", "/metrics", &[auth_hdr], None).await?;
        assert_eq!(code_metrics, 200);
        assert!(metrics_txt.contains("prism_infer_ttft_seconds_bucket"));
        assert!(metrics_txt.contains("prism_infer_tpot_seconds_bucket"));
        assert!(metrics_txt.contains("prism_infer_exact_cache_hits_total 1"));

        let (code_models, _, models_json) =
            http_req(addr, "GET", "/v1/models", &[auth_hdr], None).await?;
        assert_eq!(code_models, 200);
        assert!(models_json.contains("\"telemetry\""));

        let (code_conf_file, _, _) = http_req(
            addr,
            "POST",
            "/v1/files",
            &[auth_hdr, ("X-Prism-No-Disk-Cache", "true")],
            Some(r#"{"filename":"b.jsonl","purpose":"batch","content":"{}"}"#),
        )
        .await?;
        assert_eq!(code_conf_file, 403);

        let batch_line = serde_json::to_string(&serde_json::Map::from_iter([
            ("custom_id".to_owned(), serde_json::Value::String("item-1".to_owned())),
            (
                "body".to_owned(),
                serde_json::from_str::<serde_json::Value>(chat_body)?,
            ),
        ]))?;
        let upload_payload = serde_json::to_string(&serde_json::Map::from_iter([
            ("filename".to_owned(), serde_json::Value::String("jobs.jsonl".to_owned())),
            ("purpose".to_owned(), serde_json::Value::String("batch".to_owned())),
            ("content".to_owned(), serde_json::Value::String(format!("{batch_line}\n"))),
        ]))?;
        let (code_up, _, up_body) =
            http_req(addr, "POST", "/v1/files", &[auth_hdr], Some(&upload_payload)).await?;
        assert_eq!(code_up, 200);
        let uploaded: FileObject = serde_json::from_str(&up_body)?;

        let create_batch_payload = serde_json::to_string(&serde_json::Map::from_iter([
            ("input_file_id".to_owned(), serde_json::Value::String(uploaded.id)),
            ("endpoint".to_owned(), serde_json::Value::String("/v1/chat/completions".to_owned())),
        ]))?;
        let (code_batch, _, batch_body) = http_req(
            addr,
            "POST",
            "/v1/batches",
            &[auth_hdr],
            Some(&create_batch_payload),
        )
        .await?;
        assert_eq!(code_batch, 200);
        let created_batch: BatchObject = serde_json::from_str(&batch_body)?;

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let (_, _, b_json) = http_req(
                addr,
                "GET",
                &format!("/v1/batches/{}", created_batch.id),
                &[auth_hdr],
                None,
            )
            .await?;
            let polled: BatchObject = serde_json::from_str(&b_json)?;
            if polled.status == "completed" {
                assert_eq!(polled.request_counts.completed, 1);
                assert_eq!(polled.request_counts.failed, 0);
                let out_id = polled.output_file_id.ok_or("missing output_file_id")?;
                let (c_out, _, out_txt) = http_req(
                    addr,
                    "GET",
                    &format!("/v1/files/{out_id}/content"),
                    &[auth_hdr],
                    None,
                )
                .await?;
                assert_eq!(c_out, 200);
                assert!(out_txt.contains("\"custom_id\":\"item-1\""));
                break;
            }
            if Instant::now() >= deadline {
                return Err(format!("batch did not complete in time: {polled:?}").into());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn end_to_end_spillover_blocks_confidential_and_forwards_when_model_sleeping_fails_local()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        write_tiny_qwen3_dir(tmp.path())?;
        let pool = load_tiny_pool(tmp.path(), "tiny-qwen")?;

        let upstream_app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/json")],
                    r#"{"id":"spilled-1","object":"chat.completion","choices":[]}"#,
                )
            }),
        );
        let up_listener = TcpListener::bind("127.0.0.1:0").await?;
        let up_addr = up_listener.local_addr()?;
        let up_server = tokio::spawn(async move {
            let _ = axum::serve(up_listener, upstream_app).await;
        });

        let cfg = EnterpriseConfig {
            spillover: SpilloverConfig {
                enabled: true,
                base_url: format!("http://{up_addr}"),
                api_key_env: String::new(),
                timeout_ms: 5_000,
            },
            ..EnterpriseConfig::default()
        };
        let state = AppState::with_enterprise(pool, 1, 8, 100, EnterpriseRuntime::new(cfg, None, 1));
        let held_permit = state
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

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let body = r#"{"model":"tiny-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;

        let (code_conf, hdr_conf, _) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("X-Prism-No-Disk-Cache", "true")],
            Some(body),
        )
        .await?;
        assert_eq!(code_conf, 403);
        assert!(hdr_conf.contains("x-prism-zeroized: true"));

        let (code_sp, hdr_sp, resp_sp) =
            http_req(addr, "POST", "/v1/chat/completions", &[], Some(body)).await?;
        assert_eq!(code_sp, 200);
        assert!(hdr_sp.contains("x-prism-spillover: true"));
        assert!(resp_sp.contains("spilled-1"));

        drop(held_permit);
        server.abort();
        up_server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn spillover_blocks_confidential_requests_and_forwards_non_confidential()
    -> Result<(), Box<dyn std::error::Error>> {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|headers: HeaderMap, body: Bytes| async move {
                let auth = headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                let echoed = format!("{{\"auth\":\"{auth}\",\"bytes\":{}}}", body.len());
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/json")],
                    echoed,
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = SpilloverClient::new(
            SpilloverConfig {
                enabled: true,
                base_url: format!("http://{addr}"),
                api_key_env: "PRISM_SPILLOVER_KEY".to_owned(),
                timeout_ms: 5_000,
            },
            Some("fallback-secret".to_owned()),
        );

        let blocked_err = client
            .try_forward(
                SpilloverTrigger::QueueSaturated,
                true,
                false,
                "/v1/chat/completions",
                br#"{"model":"qwen3"}"#,
                false,
            )
            .await
            .err()
            .ok_or("confidential request must be blocked")?;
        assert_eq!(
            crate::adapter::http::server_error_response(blocked_err).status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(client.snapshot().requests_rejected_confidential, 1);
        assert_eq!(client.snapshot().requests_forwarded, 0);

        let mid_stream = client
            .try_forward(
                SpilloverTrigger::QueueSaturated,
                false,
                true,
                "/v1/chat/completions",
                br#"{"model":"qwen3"}"#,
                false,
            )
            .await
            .map_err(|_| "should return Ok(None)")?;
        assert!(mid_stream.is_none());

        let ok_fwd = client
            .try_forward(
                SpilloverTrigger::WakeWindowTimeout,
                false,
                false,
                "/v1/chat/completions",
                br#"{"model":"qwen3"}"#,
                false,
            )
            .await
            .map_err(|_| "should succeed")?
            .ok_or("expected upstream response")?;
        let ok_resp = spillover_forwarded_to_response(ok_fwd);
        assert_eq!(ok_resp.status(), StatusCode::OK);
        assert_eq!(
            ok_resp
                .headers()
                .get("x-prism-spillover")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        let body_bytes = axum::body::to_bytes(ok_resp.into_body(), 1024 * 64).await?;
        let text = String::from_utf8_lossy(&body_bytes);
        assert!(text.contains("Bearer fallback-secret"));
        assert_eq!(client.snapshot().requests_forwarded, 1);

        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn spillover_restores_pii_in_non_streaming_json_and_streaming_sse()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut sess = PiiRedactor::new().start_session();
        let masked_phone = sess.redact_text("13800138000");
        let masked_secret = sess.redact_text("Bearer tok_secret_123456");
        assert!(masked_phone.contains("[[PII_PHONE_1]]"));
        assert!(masked_secret.contains("[[PII_SECRET_1]]"));

        let app = Router::new().route(
            "/v1/chat/completions",
            post(|body: Bytes| async move {
                let text = String::from_utf8_lossy(&body);
                if text.contains("\"stream\":true") {
                    let s = futures::stream::iter(vec![
                        Ok::<_, std::io::Error>(Bytes::from_static(
                            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Call [[PII_\"}}]}\n\n",
                        )),
                        Ok(Bytes::from_static(
                            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PHONE_1]]\"}}]}\n\n",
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
                    format!(
                        "{{\"id\":\"spilled-pii\",\"choices\":[{{\"message\":{{\"content\":\"{masked_phone} {masked_secret}\"}}}}]}}"
                    ),
                )
                    .into_response()
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = SpilloverClient::new(
            SpilloverConfig {
                enabled: true,
                base_url: format!("http://{addr}"),
                api_key_env: String::new(),
                timeout_ms: 5_000,
            },
            None,
        );

        let mut sess_json = PiiRedactor::new().start_session();
        let _ = sess_json.redact_text("13800138000");
        let _ = sess_json.redact_text("Bearer tok_secret_123456");
        let fwd_json = client
            .try_forward_with_pii(
                SpilloverTrigger::QueueSaturated,
                false,
                false,
                "/v1/chat/completions",
                br#"{"model":"qwen3","stream":false}"#,
                false,
                Some(sess_json),
            )
            .await
            .map_err(|_| "json spillover failed")?
            .ok_or("expected json response")?;
        let resp_json = spillover_forwarded_to_response(fwd_json);
        let json_bytes = axum::body::to_bytes(resp_json.into_body(), 1024 * 64).await?;
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes)?;
        let content = parsed["choices"][0]["message"]["content"]
            .as_str()
            .ok_or("missing restored content")?;
        assert_eq!(content, "13800138000 Bearer tok_secret_123456");

        let mut sess_sse = PiiRedactor::new().start_session();
        let _ = sess_sse.redact_text("13800138000");
        let fwd_sse = client
            .try_forward_with_pii(
                SpilloverTrigger::QueueSaturated,
                false,
                false,
                "/v1/chat/completions",
                br#"{"model":"qwen3","stream":true}"#,
                false,
                Some(sess_sse),
            )
            .await
            .map_err(|_| "sse spillover failed")?
            .ok_or("expected sse response")?;
        let resp_sse = spillover_forwarded_to_response(fwd_sse);
        let sse_bytes = axum::body::to_bytes(resp_sse.into_body(), 1024 * 64).await?;
        let sse_text = String::from_utf8_lossy(&sse_bytes);
        assert!(sse_text.contains("13800138000"), "got: {sse_text}");
        assert!(!sse_text.contains("[[PII_PHONE_1]]"), "got: {sse_text}");
        assert!(sse_text.contains("data: [DONE]"));

        server.abort();
        let _ = axum::body::Body::empty().into_data_stream().next().await;
        Ok(())
    }
}
