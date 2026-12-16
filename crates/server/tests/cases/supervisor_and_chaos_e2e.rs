use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use prism_engine::runtime::pool::ModelPool;
use prism_hal::{HalDevice, HalDeviceHealth};
use prism_protocol::{
    AccelBackend, EngineRuntimeStatus, HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind,
    QuantizationMode, ResidencyMode,
};
use prism_server::adapter::http::{AppState, build_router};
use prism_server::domain::{DeviceHealthStatus, QuarantineReason, ShmWorkerState};
use prism_server::infra::supervisor::{
    DeviceHealthGuard, DeviceHealthThresholds, ShmSupervisor, ShmSupervisorConfig,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::common::TestResult;

fn write_synthetic_qwen3_e2e_checkpoint(dir: &Path) -> TestResult {
    let cfg = r#"{
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 1024,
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
                "h": 0, "e": 1, "l": 2, "o": 3, "你好": 4, "世界": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_32 = vec![1.0f32; 32];
    let ones_8 = vec![1.0f32; 8];
    let eye_32: Vec<f32> = (0..32 * 32)
        .map(|i| if i / 32 == i % 32 { 0.1 } else { 0.01 })
        .collect();
    let kv_w = vec![0.02f32; 16 * 32];
    let mlp_up = vec![0.02f32; 64 * 32];
    let mlp_down = vec![0.02f32; 32 * 64];
    let embed: Vec<f32> = (0..16 * 32).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
    let tensors = [
        ("model.embed_tokens.weight", vec![16, 32], embed),
        ("model.norm.weight", vec![32], ones_32.clone()),
        ("model.layers.0.input_layernorm.weight", vec![32], ones_32.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![32, 32], eye_32.clone()),
        ("model.layers.0.self_attn.k_proj.weight", vec![16, 32], kv_w.clone()),
        ("model.layers.0.self_attn.v_proj.weight", vec![16, 32], kv_w),
        ("model.layers.0.self_attn.o_proj.weight", vec![32, 32], eye_32),
        ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
        ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
        ("model.layers.0.post_attention_layernorm.weight", vec![32], ones_32),
        ("model.layers.0.mlp.gate_proj.weight", vec![64, 32], mlp_up.clone()),
        ("model.layers.0.mlp.up_proj.weight", vec![64, 32], mlp_up),
        ("model.layers.0.mlp.down_proj.weight", vec![32, 64], mlp_down),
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

fn default_test_spec(model_id: &str, path: &Path, quant: QuantizationMode) -> ModelSpec {
    ModelSpec {
        id: model_id.to_owned(),
        aliases: vec!["qwen-alias".to_owned()],
        path: path.to_string_lossy().into_owned(),
        task: ModelTaskKind::Chat,
        quantization: quant,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 1024,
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

#[test]
fn device_health_quarantine_and_shm_supervisor_concurrent_recovery_are_idempotent() -> TestResult {
    let guard = DeviceHealthGuard::with_devices(&[0, 1], DeviceHealthThresholds::default());
    let ok_h = HalDeviceHealth {
        temp_celsius: 62.0,
        ecc_uncorrected_errors: 0,
        vram_used_bytes: 1024,
        vram_total_bytes: 16 * 1024,
        throttled: false,
        healthy: true,
    };
    guard.evaluate_health(0, Ok(ok_h));
    guard.evaluate_health(1, Ok(ok_h));
    assert_eq!(guard.select_healthy_device()?, 0);

    // ECC error immediately quarantines device 0 Fail-Closed.
    let ecc_rec = guard.evaluate_health(
        0,
        Ok(HalDeviceHealth {
            ecc_uncorrected_errors: 1,
            ..ok_h
        }),
    );
    assert_eq!(ecc_rec.status, DeviceHealthStatus::Quarantined);
    assert_eq!(
        ecc_rec.quarantine_reason,
        Some(QuarantineReason::EccUncorrectedError)
    );
    assert_eq!(guard.select_healthy_device()?, 1);

    // Over-temp quarantines device 1 -> all devices quarantined -> Fail-Closed error.
    guard.evaluate_health(
        1,
        Ok(HalDeviceHealth {
            temp_celsius: 92.0,
            ..ok_h
        }),
    );
    assert!(guard.select_healthy_device().is_err());

    // ShmSupervisor concurrent recovery TOCTOU check: 8 threads racing recover_worker("w0")
    // must heal w0 EXACTLY ONCE (generation == 2, recovery_success_total == 1) within 3s.
    let sup = Arc::new(ShmSupervisor::new(ShmSupervisorConfig {
        heartbeat_timeout: Duration::from_millis(30),
        recovery_deadline: Duration::from_secs(3),
        shm_ring_bytes: 4096,
    }));
    sup.register_worker("w0", 0, vec!["m0".to_owned()])?;
    sup.report_device_lost("w0", "simulated crash");

    let start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..8 {
        let s = Arc::clone(&sup);
        handles.push(std::thread::spawn(move || s.recover_worker("w0")));
    }
    for h in handles {
        let _ = h.join();
    }
    assert!(start.elapsed() < Duration::from_secs(3));
    let snap = sup.snapshot();
    assert_eq!(snap.recovery_success_total, 1, "TOCTOU double-heal detected");
    assert_eq!(snap.workers[0].state, ShmWorkerState::Healthy);
    assert_eq!(snap.workers[0].generation, 2);
    Ok(())
}

#[tokio::test]
async fn fifty_concurrent_mixed_requests_with_random_cancel_leak_zero_leases() -> TestResult {
    let model_tmp = tempfile::tempdir()?;
    let nvme_tmp = tempfile::tempdir()?;
    write_synthetic_qwen3_e2e_checkpoint(model_tmp.path())?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let hw = HardwareConfig {
        accel_backend: AccelBackend::Cpu,
        radix_l2_pinned_gb: 1,
        radix_l3_nvme_dir: nvme_tmp.path().to_string_lossy().into_owned(),
        radix_l3_max_gb: 1,
        prism_cache_dir: String::new(),
        prism_max_disk_gb: 0,
        ..HardwareConfig::default()
    };
    let pool = Arc::new(ModelPool::new(dev, hw));
    let load_st = pool.load_model(
        default_test_spec("e2e-qwen", model_tmp.path(), QuantizationMode::Float),
        None,
    );
    assert_eq!(load_st.runtime_status, EngineRuntimeStatus::Ready, "{}", load_st.message);

    let state = AppState::new(Arc::clone(&pool), 8, 64, 10_000);
    let state_check = state.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let mut tasks = Vec::with_capacity(50);
    for idx in 0..50usize {
        tasks.push(tokio::spawn(async move {
            let mut stream = TcpStream::connect(addr).await?;
            match idx % 5 {
                0 => {
                    let body = r#"{"model":"e2e-qwen","messages":[{"role":"user","content":"你好世界"}],"max_tokens":48,"stream":true}"#;
                    let req = format!(
                        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Prism-No-Disk-Cache: 1\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(req.as_bytes()).await?;
                    let mut buf = [0u8; 48];
                    let _ = stream.read(&mut buf).await;
                    drop(stream);
                }
                1 => {
                    let body = r#"{"model":"e2e-qwen","messages":[{"role":"user","content":"hello"}],"max_tokens":48,"stream":true}"#;
                    let req = format!(
                        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Prism-No-Disk-Cache: 1\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(req.as_bytes()).await?;
                    let mut buf = [0u8; 48];
                    let _ = stream.read(&mut buf).await;
                    drop(stream);
                }
                2 => {
                    let body = r#"{"model":"qwen-alias","input":"hello","max_output_tokens":3,"stream":true}"#;
                    let req = format!(
                        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Prism-No-Disk-Cache: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(req.as_bytes()).await?;
                    let mut raw = Vec::new();
                    stream.read_to_end(&mut raw).await?;
                    let txt = String::from_utf8_lossy(&raw);
                    assert!(txt.starts_with("HTTP/1.1 200"), "responses failed: {txt}");
                    assert!(txt.contains("event: response.completed"));
                }
                3 => {
                    let body = r#"{"model":"e2e-qwen","input":["hello","你好"],"dimensions":16}"#;
                    let req = format!(
                        "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Prism-No-Disk-Cache: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(req.as_bytes()).await?;
                    let mut raw = Vec::new();
                    stream.read_to_end(&mut raw).await?;
                    let txt = String::from_utf8_lossy(&raw);
                    assert!(txt.starts_with("HTTP/1.1 200"), "embeddings failed: {txt}");
                }
                _ => {
                    let body = r#"{"model":"e2e-qwen","query":"hello","documents":["yes","no"],"top_n":1}"#;
                    let req = format!(
                        "POST /v1/rerank HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Prism-No-Disk-Cache: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(req.as_bytes()).await?;
                    let mut raw = Vec::new();
                    stream.read_to_end(&mut raw).await?;
                    let txt = String::from_utf8_lossy(&raw);
                    assert!(txt.starts_with("HTTP/1.1 200"), "rerank failed: {txt}");
                    assert!(txt.contains("\"usage\""));
                }
            }
            Ok::<(), std::io::Error>(())
        }));
    }
    for t in tasks {
        t.await??;
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let snap = state_check.request_tracker.snapshot(&state_check);
        if snap.active_requests == 0
            && snap.open_http_streams == 0
            && snap.available_permits == snap.max_concurrency
            && state_check.shm_supervisor.active_request_leases() == 0
        {
            assert_eq!(snap.queued_requests, 0);
            assert_eq!(snap.total_requests, 50);
            assert_eq!(snap.completed_requests + snap.aborted_requests, 50);
            assert!(snap.aborted_requests > 0, "SSE disconnects must trigger cancellation");
            break;
        }
        if Instant::now() >= deadline {
            return Err(format!("slot/lease leak after 50-request chaos E2E: {snap:?}").into());
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let mut nvme_files = 0usize;
    for entry in std::fs::read_dir(nvme_tmp.path())? {
        let p = entry?.path();
        if p.is_file() {
            nvme_files += 1;
        }
    }
    assert_eq!(nvme_files, 0, "no_disk_cache=true must never write NVMe files");

    server.abort();
    Ok(())
}
