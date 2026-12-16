#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use prism_desktop::DesktopError;
use prism_desktop::DesktopRuntime;
use prism_desktop::diagnostics::build_diagnostics_json;
use prism_desktop::http_ipc::{HttpIpcFrame, HttpIpcRequest};
use prism_desktop::studio_config::{
    ConnectionMode, HardwarePreferences, ThemePreference, load_preferences,
};
use prism_desktop::tcp_bridge::{LocalHttpBridge, default_local_studio_cors_origins};
use prism_engine::loader::pull::ensure_rustls_provider;
use prism_protocol::AccelBackend;
use prism_server::domain::{ScanModelsRequest, ScanModelsResponse, StudioRuntimeOverviewResponse};
use reqwest::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_REQUEST_HEADERS,
    ACCESS_CONTROL_REQUEST_METHOD, ORIGIN,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

fn collect_response_from_frames(
    frames: &[HttpIpcFrame],
) -> Result<(u16, Vec<u8>), Box<dyn std::error::Error>> {
    let Some(HttpIpcFrame::Head { status, .. }) = frames.first() else {
        return Err("expected first frame to be HttpIpcFrame::Head".into());
    };
    if !matches!(frames.last(), Some(HttpIpcFrame::End)) {
        return Err("expected final frame to be HttpIpcFrame::End".into());
    }
    let mut body = Vec::new();
    for frame in frames.iter().skip(1) {
        match frame {
            HttpIpcFrame::Chunk { data } => body.extend_from_slice(data),
            HttpIpcFrame::End => break,
            HttpIpcFrame::Head { .. } => return Err("unexpected duplicate Head frame".into()),
            HttpIpcFrame::Error { code, message } => {
                return Err(format!("unexpected Error frame ({code}): {message}").into());
            }
        }
    }
    Ok((*status, body))
}

async fn run_ipc(
    runtime: &DesktopRuntime,
    request_id: &str,
    method: &str,
    uri: &str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
) -> Result<(u16, Vec<u8>), Box<dyn std::error::Error>> {
    let frames = Arc::new(Mutex::new(Vec::<HttpIpcFrame>::new()));
    let sink = Arc::clone(&frames);
    let req = HttpIpcRequest {
        request_id: request_id.to_owned(),
        method: method.to_owned(),
        uri: uri.to_owned(),
        headers,
        body,
    };
    runtime
        .gateway
        .execute(req, move |frame| {
            let mut guard = sink
                .lock()
                .map_err(|_| prism_desktop::DesktopError::TcpBridge("frame lock poisoned".into()))?;
            guard.push(frame);
            Ok(())
        })
        .await?;
    let collected = frames
        .lock()
        .map_err(|_| "frame lock poisoned")?
        .clone();
    collect_response_from_frames(&collected)
}

#[tokio::test]
async fn desktop_ipc_gateway_streams_head_chunk_end_for_health_runtime_and_scan()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("studio.toml");
    let runtime = DesktopRuntime::initialize(config_path)?;

    // 1. Zero-port GET /healthz
    let (status, health_bytes) =
        run_ipc(&runtime, "req-healthz", "GET", "/healthz", Vec::new(), Vec::new()).await?;
    assert_eq!(status, 200);
    let health_json: serde_json::Value = serde_json::from_slice(&health_bytes)?;
    assert_eq!(
        health_json.get("status").and_then(serde_json::Value::as_str),
        Some("ok")
    );

    // 2. Zero-port GET /admin/v1/studio/runtime
    let (rt_status, rt_bytes) = run_ipc(
        &runtime,
        "req-runtime",
        "GET",
        "/admin/v1/studio/runtime",
        Vec::new(),
        Vec::new(),
    )
    .await?;
    assert_eq!(rt_status, 200);
    let overview: StudioRuntimeOverviewResponse = serde_json::from_slice(&rt_bytes)?;
    assert!(!overview.engine_version.is_empty());
    assert_eq!(overview.format_version, 3);

    // 3. Zero-port POST /admin/v1/studio/scan-models
    let scan_dir = tmp.path().join("models");
    std::fs::create_dir_all(&scan_dir)?;
    std::fs::write(scan_dir.join("tiny-q4.gguf"), b"GGUF")?;

    let scan_req = ScanModelsRequest {
        dir: scan_dir.display().to_string(),
        max_depth: Some(2),
    };
    let (scan_status, scan_bytes) = run_ipc(
        &runtime,
        "req-scan",
        "POST",
        "/admin/v1/studio/scan-models",
        vec![("content-type".to_owned(), "application/json".to_owned())],
        serde_json::to_vec(&scan_req)?,
    )
    .await?;
    assert_eq!(scan_status, 200);
    let scan_res: ScanModelsResponse = serde_json::from_slice(&scan_bytes)?;
    assert_eq!(scan_res.entries.len(), 1);
    assert_eq!(scan_res.entries[0].suggested_id, "tiny-q4");

    let prefs = runtime.gateway.preferences();
    assert_eq!(prefs.recent_scan_dirs.len(), 1);

    // 4. Diagnostics snapshot redacts in-memory remote API key
    let secret_token = "prism-test-token-never-export";
    runtime.gateway.set_connection_mode(
        ConnectionMode::RemoteDaemon,
        Some("https://example.invalid:8443".to_owned()),
        Some(secret_token.to_owned()),
    )?;
    let diag_json = build_diagnostics_json(&runtime.gateway, &runtime.bridge)?;
    assert!(!diag_json.contains(secret_token));
    assert!(diag_json.contains("remote_api_key_configured"));

    // Switch back to LocalEngine
    runtime
        .gateway
        .set_connection_mode(ConnectionMode::LocalEngine, None, None)?;
    assert_eq!(
        runtime.runtime_state().connection_mode,
        ConnectionMode::LocalEngine
    );
    Ok(())
}

#[tokio::test]
async fn local_http_bridge_binds_ephemeral_port_serves_healthz_and_stops_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let runtime = DesktopRuntime::initialize(tmp.path().join("studio.toml"))?;

    assert!(!runtime.bridge.status().running);

    let started = runtime.bridge.start("127.0.0.1:0").await?;
    assert!(started.running);
    let listen_addr = started
        .listen_addr
        .ok_or("expected bound listen_addr when bridge is running")?;
    let parsed_addr: SocketAddr = listen_addr.parse()?;

    let client = reqwest::Client::new();
    let url = format!("http://{parsed_addr}/healthz");
    let resp = client.get(&url).send().await?;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    let stopped = runtime.bridge.stop().await;
    assert!(!stopped.running);
    assert!(stopped.listen_addr.is_none());

    let post_stop = tokio::net::TcpStream::connect(parsed_addr).await;
    assert!(post_stop.is_err());
    Ok(())
}

#[tokio::test]
async fn local_http_bridge_loopback_allows_runtime_while_non_loopback_blocks_unauthenticated_scan()
-> Result<(), Box<dyn std::error::Error>> {
    ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let runtime = DesktopRuntime::initialize(tmp.path().join("studio.toml"))?;
    let client = reqwest::Client::new();

    // 1. Loopback bridge allows /admin/v1/studio/runtime
    let started = runtime.bridge.start("127.0.0.1:0").await?;
    let loopback_addr = started
        .listen_addr
        .ok_or("expected loopback listen_addr when bridge is running")?;
    let runtime_resp = client
        .get(format!("http://{loopback_addr}/admin/v1/studio/runtime"))
        .send()
        .await?;
    assert_eq!(runtime_resp.status(), reqwest::StatusCode::OK);
    let _ = runtime.bridge.stop().await;

    // 2. Non-loopback security guard blocks unauthenticated /admin/v1/studio/scan-models with 403
    let guarded_bridge = LocalHttpBridge::new(
        runtime
            .gateway
            .app_state()
            .clone()
            .with_server_security(Vec::new(), true),
    );
    let guarded_started = guarded_bridge.start("127.0.0.1:0").await?;
    let guarded_addr = guarded_started
        .listen_addr
        .ok_or("expected guarded listen_addr when bridge is running")?;
    let scan_req = ScanModelsRequest {
        dir: tmp.path().display().to_string(),
        max_depth: Some(1),
    };
    let scan_resp = client
        .post(format!("http://{guarded_addr}/admin/v1/studio/scan-models"))
        .json(&scan_req)
        .send()
        .await?;
    assert_eq!(scan_resp.status(), reqwest::StatusCode::FORBIDDEN);
    let _ = guarded_bridge.stop().await;
    Ok(())
}

#[tokio::test]
async fn hardware_config_persists_validates_and_tracks_restart_required()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("studio.toml");
    // Backward compatibility: older studio.toml without [hardware] section.
    std::fs::write(
        &config_path,
        "connection_mode = \"local_engine\"\nlocal_http_listen = \"127.0.0.1:18100\"\nauto_start_http = false\ntheme = \"system\"\n",
    )?;

    let runtime = DesktopRuntime::initialize(config_path.clone())?;
    let initial_state = runtime.runtime_state();
    assert!(!initial_state.hardware_restart_required);
    assert_eq!(
        initial_state.preferences.hardware,
        HardwarePreferences::default()
    );

    // Invalid vram_utilization_cap values must be rejected with InvalidInput.
    for bad_cap in [1.5_f64, 0.0_f64] {
        let invalid = HardwarePreferences {
            vram_utilization_cap: bad_cap,
            ..HardwarePreferences::default()
        };
        let err = runtime.gateway.set_hardware_config(invalid);
        assert!(
            matches!(err, Err(DesktopError::InvalidInput(_))),
            "expected InvalidInput for vram_utilization_cap={bad_cap}"
        );
    }

    // Valid modification persists to disk and marks hardware_restart_required = true.
    let updated = HardwarePreferences {
        accel_backend: AccelBackend::Cpu,
        vram_utilization_cap: 0.75,
        radix_l2_pinned_gb: 12,
        prism_cache_dir: "  /tmp/prism-desktop-cache  ".to_owned(),
        hal_plugin_dir: "  /tmp/prism-desktop-hal  ".to_owned(),
    };
    let restart_required = runtime.gateway.set_hardware_config(updated)?;
    assert!(restart_required);
    assert!(runtime.runtime_state().hardware_restart_required);

    let reloaded = load_preferences(&config_path)?;
    assert_eq!(reloaded.hardware.accel_backend, AccelBackend::Cpu);
    assert!((reloaded.hardware.vram_utilization_cap - 0.75).abs() < f64::EPSILON);
    assert_eq!(reloaded.hardware.radix_l2_pinned_gb, 12);
    assert_eq!(
        reloaded.hardware.prism_cache_dir,
        "/tmp/prism-desktop-cache"
    );
    assert_eq!(reloaded.hardware.hal_plugin_dir, "/tmp/prism-desktop-hal");

    // Diagnostics snapshot includes non-secret hardware preferences summary.
    let diag_json = build_diagnostics_json(&runtime.gateway, &runtime.bridge)?;
    assert!(diag_json.contains("hardware_restart_required"));
    assert!(diag_json.contains("/tmp/prism-desktop-cache"));

    // Reverting back to boot-time hardware config clears hardware_restart_required.
    let reverted = runtime
        .gateway
        .set_hardware_config(HardwarePreferences::default())?;
    assert!(!reverted);
    assert!(!runtime.runtime_state().hardware_restart_required);
    Ok(())
}

#[tokio::test]
async fn remote_daemon_unreachable_returns_actionable_error_classification()
-> Result<(), Box<dyn std::error::Error>> {
    ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let runtime = DesktopRuntime::initialize(tmp.path().join("studio.toml"))?;

    // Allocate an ephemeral port and immediately drop the listener so connection is refused.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let closed_addr = listener.local_addr()?;
    drop(listener);

    runtime.gateway.set_connection_mode(
        ConnectionMode::RemoteDaemon,
        Some(format!("http://{closed_addr}")),
        None,
    )?;

    let frames = Arc::new(Mutex::new(Vec::<HttpIpcFrame>::new()));
    let sink = Arc::clone(&frames);
    let req = HttpIpcRequest {
        request_id: "req-remote-refused".to_owned(),
        method: "GET".to_owned(),
        uri: "/healthz".to_owned(),
        headers: Vec::new(),
        body: Vec::new(),
    };
    let result = runtime
        .gateway
        .execute(req, move |frame| {
            let mut guard = sink
                .lock()
                .map_err(|_| DesktopError::TcpBridge("frame lock poisoned".into()))?;
            guard.push(frame);
            Ok(())
        })
        .await;
    assert!(matches!(
        result,
        Err(DesktopError::HttpIpc {
            code: "remote_unreachable",
            ..
        })
    ));

    let collected = frames.lock().map_err(|_| "frame lock poisoned")?.clone();
    assert!(matches!(
        collected.as_slice(),
        [HttpIpcFrame::Error { code, message }]
            if code == "remote_unreachable" && message.contains("Cannot connect to remote daemon")
    ));
    Ok(())
}

#[test]
fn concurrent_studio_toml_writes_preserve_updates_without_corruption_or_temp_leaks()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("studio.toml");
    let runtime = Arc::new(DesktopRuntime::initialize(config_path.clone())?);
    let barrier = Arc::new(Barrier::new(6));

    let rt1 = Arc::clone(&runtime);
    let b1 = Arc::clone(&barrier);
    let t1 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b1.wait();
        for iter in 0..12 {
            let theme = if iter % 2 == 0 {
                ThemePreference::Light
            } else {
                ThemePreference::Dark
            };
            rt1.gateway.set_theme(theme)?;
        }
        Ok(())
    });

    let rt2 = Arc::clone(&runtime);
    let b2 = Arc::clone(&barrier);
    let t2 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b2.wait();
        for iter in 0..12 {
            rt2.gateway.set_auto_start_http(iter % 2 == 1)?;
        }
        Ok(())
    });

    let rt3 = Arc::clone(&runtime);
    let b3 = Arc::clone(&barrier);
    let t3 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b3.wait();
        for iter in 0..12 {
            let port = 18988 + iter;
            rt3.gateway
                .set_local_http_listen(format!("127.0.0.1:{port}"))?;
        }
        Ok(())
    });

    let rt4 = Arc::clone(&runtime);
    let b4 = Arc::clone(&barrier);
    let t4 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b4.wait();
        for iter in 0..12 {
            let hw = HardwarePreferences {
                accel_backend: if iter % 2 == 0 {
                    AccelBackend::Auto
                } else {
                    AccelBackend::Cpu
                },
                vram_utilization_cap: if iter % 2 == 0 { 0.85 } else { 0.75 },
                radix_l2_pinned_gb: 8 + (iter as u64 % 5),
                prism_cache_dir: format!("/tmp/prism-concurrent-cache-{iter}"),
                hal_plugin_dir: format!("/tmp/prism-concurrent-hal-{iter}"),
            };
            rt4.gateway.set_hardware_config(hw)?;
        }
        Ok(())
    });

    let rt5 = Arc::clone(&runtime);
    let b5 = Arc::clone(&barrier);
    let t5 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b5.wait();
        for iter in 0..12 {
            let mode = if iter % 2 == 0 {
                ConnectionMode::LocalEngine
            } else {
                ConnectionMode::RemoteDaemon
            };
            rt5.gateway.set_connection_mode(
                mode,
                Some("https://remote.invalid:8443".to_owned()),
                Some("ephemeral-secret-never-on-disk".to_owned()),
            )?;
        }
        Ok(())
    });

    let read_path = config_path.clone();
    let b6 = Arc::clone(&barrier);
    let t6 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b6.wait();
        for _ in 0..24 {
            let _ = load_preferences(&read_path)?;
        }
        Ok(())
    });

    for (name, handle) in [
        ("theme", t1),
        ("auto_start", t2),
        ("listen", t3),
        ("hardware", t4),
        ("connection", t5),
        ("reader", t6),
    ] {
        handle
            .join()
            .map_err(|_| format!("{name} thread panicked"))??;
    }

    let mem = runtime.gateway.preferences();
    let disk = load_preferences(&config_path)?;
    assert_eq!(mem, disk);
    assert_eq!(disk.theme, ThemePreference::Dark);
    assert!(disk.auto_start_http);
    assert_eq!(disk.local_http_listen, "127.0.0.1:18999");
    assert_eq!(disk.hardware.accel_backend, AccelBackend::Cpu);
    assert!((disk.hardware.vram_utilization_cap - 0.75).abs() < f64::EPSILON);
    assert_eq!(disk.hardware.radix_l2_pinned_gb, 9);
    assert_eq!(
        disk.hardware.prism_cache_dir,
        "/tmp/prism-concurrent-cache-11"
    );
    assert_eq!(disk.hardware.hal_plugin_dir, "/tmp/prism-concurrent-hal-11");
    assert_eq!(disk.connection_mode, ConnectionMode::RemoteDaemon);
    assert_eq!(
        disk.remote_base_url.as_deref(),
        Some("https://remote.invalid:8443")
    );

    let raw_toml = std::fs::read_to_string(&config_path)?;
    assert!(!raw_toml.contains("ephemeral-secret-never-on-disk"));

    let files: Vec<String> = std::fs::read_dir(tmp.path())?
        .filter_map(|entry| {
            entry
                .ok()
                .and_then(|e| e.file_name().into_string().ok())
        })
        .collect();
    assert_eq!(files, vec!["studio.toml".to_owned()]);
    Ok(())
}

#[tokio::test]
async fn abort_request_cancels_in_flight_stream_and_ignores_empty_or_unknown_ids()
-> Result<(), Box<dyn std::error::Error>> {
    ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let runtime = Arc::new(DesktopRuntime::initialize(tmp.path().join("studio.toml"))?);

    assert!(!runtime.gateway.abort_request(""));
    assert!(!runtime.gateway.abort_request("   "));
    assert!(!runtime.gateway.abort_request("unknown-request-id"));

    // 1. Mid-stream SSE cancellation via abort_request
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let stream_addr = listener.local_addr()?;
    let release_stream = Arc::new(Notify::new());
    let release_stream_srv = Arc::clone(&release_stream);
    let server_task = tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = [0_u8; 2048];
            let _ = socket.read(&mut buf).await;
            let sse_chunk = "data: {\"chunk\":1}\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
                sse_chunk.len(),
                sse_chunk
            );
            let _ = socket.write_all(resp.as_bytes()).await;
            let _ = socket.flush().await;
            release_stream_srv.notified().await;
        }
    });

    runtime.gateway.set_connection_mode(
        ConnectionMode::RemoteDaemon,
        Some(format!("http://{stream_addr}")),
        None,
    )?;

    let frames = Arc::new(Mutex::new(Vec::<HttpIpcFrame>::new()));
    let frames_sink = Arc::clone(&frames);
    let chunk_seen = Arc::new(Notify::new());
    let chunk_seen_cb = Arc::clone(&chunk_seen);
    let gw = Arc::clone(&runtime);
    let exec_handle = tokio::spawn(async move {
        let req = HttpIpcRequest {
            request_id: "req-abort-mid-stream".to_owned(),
            method: "POST".to_owned(),
            uri: "/v1/chat/completions".to_owned(),
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: b"{}".to_vec(),
        };
        gw.gateway
            .execute(req, move |frame| {
                let is_chunk = matches!(frame, HttpIpcFrame::Chunk { .. });
                let mut guard = frames_sink
                    .lock()
                    .map_err(|_| DesktopError::TcpBridge("frame lock poisoned".into()))?;
                guard.push(frame);
                drop(guard);
                if is_chunk {
                    chunk_seen_cb.notify_one();
                }
                Ok(())
            })
            .await
    });

    tokio::time::timeout(Duration::from_secs(5), chunk_seen.notified()).await?;
    assert!(runtime.gateway.abort_request("req-abort-mid-stream"));
    assert!(!runtime.gateway.abort_request("req-abort-mid-stream"));

    tokio::time::timeout(Duration::from_secs(5), exec_handle).await???;
    release_stream.notify_one();
    let _ = tokio::time::timeout(Duration::from_secs(5), server_task).await;

    let collected = frames.lock().map_err(|_| "frame lock poisoned")?.clone();
    assert!(matches!(collected.first(), Some(HttpIpcFrame::Head { status: 200, .. })));
    assert!(collected.iter().any(|f| matches!(f, HttpIpcFrame::Chunk { .. })));
    assert!(matches!(collected.last(), Some(HttpIpcFrame::End)));
    assert!(!collected.iter().any(|f| matches!(f, HttpIpcFrame::Error { .. })));

    // 2. Pre-header cancellation before remote server responds
    let pre_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let pre_addr = pre_listener.local_addr()?;
    let accepted = Arc::new(Notify::new());
    let accepted_srv = Arc::clone(&accepted);
    let release_pre = Arc::new(Notify::new());
    let release_pre_srv = Arc::clone(&release_pre);
    let pre_server_task = tokio::spawn(async move {
        if let Ok((_socket, _)) = pre_listener.accept().await {
            accepted_srv.notify_one();
            release_pre_srv.notified().await;
        }
    });

    runtime.gateway.set_connection_mode(
        ConnectionMode::RemoteDaemon,
        Some(format!("http://{pre_addr}")),
        None,
    )?;

    let pre_frames = Arc::new(Mutex::new(Vec::<HttpIpcFrame>::new()));
    let pre_sink = Arc::clone(&pre_frames);
    let gw_pre = Arc::clone(&runtime);
    let pre_exec_handle = tokio::spawn(async move {
        let req = HttpIpcRequest {
            request_id: "req-abort-pre-headers".to_owned(),
            method: "GET".to_owned(),
            uri: "/healthz".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
        };
        gw_pre
            .gateway
            .execute(req, move |frame| {
                let mut guard = pre_sink
                    .lock()
                    .map_err(|_| DesktopError::TcpBridge("frame lock poisoned".into()))?;
                guard.push(frame);
                Ok(())
            })
            .await
    });

    tokio::time::timeout(Duration::from_secs(5), accepted.notified()).await?;
    assert!(runtime.gateway.abort_request("req-abort-pre-headers"));
    tokio::time::timeout(Duration::from_secs(5), pre_exec_handle).await???;
    release_pre.notify_one();
    let _ = tokio::time::timeout(Duration::from_secs(5), pre_server_task).await;

    let pre_collected = pre_frames.lock().map_err(|_| "frame lock poisoned")?.clone();
    assert!(matches!(pre_collected.as_slice(), [HttpIpcFrame::End]));
    Ok(())
}

#[tokio::test]
async fn local_http_bridge_enforces_cors_preflight_tauri_and_admin_origin_guards()
-> Result<(), Box<dyn std::error::Error>> {
    ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let runtime = DesktopRuntime::initialize(tmp.path().join("studio.toml"))?;
    let client = reqwest::Client::new();

    // 1. Default Studio dev CORS origins + preflight + Tauri WebView origin + untrusted blocking
    let default_origins = default_local_studio_cors_origins();
    let dev_origin = default_origins
        .iter()
        .find(|o| o.contains("5173"))
        .map(String::as_str)
        .ok_or("expected http://localhost:5173 or http://127.0.0.1:5173 in default CORS origins")?;

    let started = runtime.bridge.start("127.0.0.1:0").await?;
    let addr = started
        .listen_addr
        .ok_or("expected listen_addr when default bridge is running")?;

    let preflight = client
        .request(
            reqwest::Method::OPTIONS,
            format!("http://{addr}/v1/chat/completions"),
        )
        .header(ORIGIN, dev_origin)
        .header(ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .header(
            ACCESS_CONTROL_REQUEST_HEADERS,
            "authorization, x-prism-cache-salt, x-prism-no-disk-cache",
        )
        .send()
        .await?;
    assert_eq!(preflight.status(), reqwest::StatusCode::OK);
    assert_eq!(
        preflight
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some(dev_origin)
    );
    let allow_headers = preflight
        .headers()
        .get(ACCESS_CONTROL_ALLOW_HEADERS)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    assert!(allow_headers.contains("x-prism-cache-salt"));
    assert!(allow_headers.contains("x-prism-no-disk-cache"));

    let tauri_resp = client
        .get(format!("http://{addr}/healthz"))
        .header(ORIGIN, "tauri://localhost")
        .send()
        .await?;
    assert_eq!(tauri_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        tauri_resp
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("tauri://localhost")
    );

    let untrusted_health = client
        .get(format!("http://{addr}/healthz"))
        .header(ORIGIN, "https://untrusted.example")
        .send()
        .await?;
    assert_eq!(untrusted_health.status(), reqwest::StatusCode::OK);
    assert!(
        untrusted_health
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );

    let untrusted_admin = client
        .get(format!("http://{addr}/admin/v1/studio/runtime"))
        .header(ORIGIN, "https://untrusted.example")
        .send()
        .await?;
    assert_eq!(untrusted_admin.status(), reqwest::StatusCode::FORBIDDEN);

    let cross_site_admin = client
        .get(format!("http://{addr}/admin/v1/studio/runtime"))
        .header("sec-fetch-site", "cross-site")
        .send()
        .await?;
    assert_eq!(cross_site_admin.status(), reqwest::StatusCode::FORBIDDEN);
    let _ = runtime.bridge.stop().await;

    // 2. Explicit custom CORS origins (with trailing slash normalization & dynamic update)
    let custom_bridge = LocalHttpBridge::with_cors_allowed_origins(
        runtime.gateway.app_state().clone(),
        vec!["https://studio.internal:8443/".to_owned()],
    );
    custom_bridge.set_cors_allowed_origins(vec![
        "https://studio.internal:8443/".to_owned(),
        "https://studio.internal:8443".to_owned(),
        "http://127.0.0.1:19000".to_owned(),
    ]);
    assert_eq!(
        custom_bridge.cors_allowed_origins(),
        vec![
            "https://studio.internal:8443".to_owned(),
            "http://127.0.0.1:19000".to_owned(),
        ]
    );

    let custom_started = custom_bridge.start("127.0.0.1:0").await?;
    let custom_addr = custom_started
        .listen_addr
        .ok_or("expected listen_addr when custom bridge is running")?;

    let allowed_custom = client
        .get(format!("http://{custom_addr}/admin/v1/studio/runtime"))
        .header(ORIGIN, "https://studio.internal:8443")
        .send()
        .await?;
    assert_eq!(allowed_custom.status(), reqwest::StatusCode::OK);
    assert_eq!(
        allowed_custom
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.internal:8443")
    );

    let disallowed_default = client
        .get(format!("http://{custom_addr}/healthz"))
        .header(ORIGIN, dev_origin)
        .send()
        .await?;
    assert!(
        disallowed_default
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
    let _ = custom_bridge.stop().await;
    Ok(())
}

#[test]
fn resource_hal_discovery_prefers_bundled_resource_hal_dir() -> Result<(), Box<dyn std::error::Error>>
{
    let tmp = tempfile::tempdir()?;
    let resource_dir = tmp.path().join("resources");
    let resource_hal_dir = resource_dir.join("hal");
    let exe_dir = tmp.path().join("bin");
    let exe_hal_dir = exe_dir.join("hal");
    let env_dir = tmp.path().join("env-hal");
    let explicit_dir = tmp.path().join("explicit-hal");

    std::fs::create_dir_all(&resource_hal_dir)?;
    std::fs::create_dir_all(&exe_hal_dir)?;
    std::fs::create_dir_all(&env_dir)?;
    std::fs::create_dir_all(&explicit_dir)?;

    let vulkan_plugin = prism_server::app::config::hal_plugin_filename(AccelBackend::Vulkan)
        .ok_or("expected platform HAL plugin filename for Vulkan")?;

    // 1. When resource dirs are empty of plugins, exe_dir/hal wins over exe_dir and env_hal_dir.
    std::fs::write(env_dir.join(vulkan_plugin), b"hal")?;
    std::fs::write(exe_dir.join(vulkan_plugin), b"hal")?;
    std::fs::write(exe_hal_dir.join(vulkan_plugin), b"hal")?;

    let vulkan_prefs = HardwarePreferences {
        accel_backend: AccelBackend::Vulkan,
        ..HardwarePreferences::default()
    };
    let picked_exe_hal = vulkan_prefs.to_hardware_config_with_resource_discovery(
        Some(&exe_dir),
        Some(&resource_dir),
        Some(&env_dir),
    );
    assert_eq!(picked_exe_hal.hal_plugin_dir, exe_hal_dir.to_string_lossy());

    // 2. Plugin inside resource_dir beats exe_dir/hal.
    std::fs::write(resource_dir.join(vulkan_plugin), b"hal")?;
    let picked_resource = vulkan_prefs.to_hardware_config_with_resource_discovery(
        Some(&exe_dir),
        Some(&resource_dir),
        Some(&env_dir),
    );
    assert_eq!(picked_resource.hal_plugin_dir, resource_dir.to_string_lossy());

    // 3. Bundled plugin inside resource_dir/hal takes top discovery precedence.
    std::fs::write(resource_hal_dir.join(vulkan_plugin), b"hal")?;
    let picked_resource_hal = vulkan_prefs.to_hardware_config_with_resource_discovery(
        Some(&exe_dir),
        Some(&resource_dir),
        Some(&env_dir),
    );
    assert_eq!(
        picked_resource_hal.hal_plugin_dir,
        resource_hal_dir.to_string_lossy()
    );

    // 4. Explicit hal_plugin_dir still overrides resource_dir/hal.
    let explicit_prefs = HardwarePreferences {
        accel_backend: AccelBackend::Vulkan,
        hal_plugin_dir: explicit_dir.to_string_lossy().into_owned(),
        ..HardwarePreferences::default()
    };
    let picked_explicit = explicit_prefs.to_hardware_config_with_resource_discovery(
        Some(&exe_dir),
        Some(&resource_dir),
        Some(&env_dir),
    );
    assert_eq!(picked_explicit.hal_plugin_dir, explicit_dir.to_string_lossy());

    // 5. Auto backend also discovers bundled CUDA13 / target-OS plugin files in resource_dir/hal.
    let auto_resource_dir = tmp.path().join("auto-resources");
    let auto_resource_hal_dir = auto_resource_dir.join("hal");
    std::fs::create_dir_all(&auto_resource_hal_dir)?;
    let cuda_bundled_plugin = if cfg!(target_os = "windows") {
        "prism_hal_cuda13.dll"
    } else if cfg!(target_os = "macos") {
        "libprism_hal_cuda.dylib"
    } else {
        "libprism_hal_cuda13.so"
    };
    std::fs::write(auto_resource_hal_dir.join(cuda_bundled_plugin), b"hal")?;

    let auto_prefs = HardwarePreferences::default();
    let picked_auto = auto_prefs.to_hardware_config_with_resource_discovery(
        Some(&exe_dir),
        Some(&auto_resource_dir),
        Some(&env_dir),
    );
    assert_eq!(
        picked_auto.hal_plugin_dir,
        auto_resource_hal_dir.to_string_lossy()
    );
    Ok(())
}
