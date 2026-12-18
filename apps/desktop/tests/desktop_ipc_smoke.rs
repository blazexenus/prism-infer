#![forbid(unsafe_code)]

use std::future::IntoFuture;
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::{Arc, Barrier, OnceLock};
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use prism_desktop::DesktopError;
use prism_desktop::DesktopRuntime;
use prism_desktop::config_store::ensure_rustls_provider;
use prism_desktop::diagnostics::build_diagnostics_json;
use prism_desktop::sidecar::{
    SidecarLaunchOptions, SidecarStateKind, SidecarUpstream, generate_256bit_hex_token,
    resolve_sidecar_bin, sidecar_binary_filename,
};
use prism_desktop::studio_config::{
    ConnectionMode, HardwarePreferences, ThemePreference, load_preferences,
};
use prism_desktop::tcp_bridge::{
    LocalHttpBridge, default_local_studio_cors_origins, is_non_loopback_listen_addr,
};
use prism_protocol::{AccelBackend, PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION};
use reqwest::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_REQUEST_HEADERS,
    ACCESS_CONTROL_REQUEST_METHOD, AUTHORIZATION, ORIGIN,
};
use tempfile::TempDir;
use tokio::sync::oneshot;

const MOCK_SIDECAR_SOURCE: &str = r##"#![forbid(unsafe_code)]
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn parse_content_length(headers: &str) -> usize {
    for line in headers.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                if let Ok(len) = v.trim().parse::<usize>() {
                    return len;
                }
            }
        }
    }
    0
}

fn extract_bearer(headers: &str) -> Option<String> {
    for line in headers.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("authorization") {
                let trimmed = v.trim();
                if let Some((scheme, tok)) = trimmed.split_once(' ') {
                    if scheme.eq_ignore_ascii_case("bearer") {
                        return Some(tok.trim().to_owned());
                    }
                }
            }
        }
    }
    None
}

fn write_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_conn(
    mut stream: TcpStream,
    admin_keys: Arc<Vec<String>>,
    inference_keys: Arc<Vec<String>>,
    config_path: PathBuf,
) {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0_u8; 2048];
    let header_end = loop {
        match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
            }
            Err(_) => return,
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let content_len = parse_content_length(&head);
    while buf.len() < header_end + content_len {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => break,
        }
    }
    let body_len = buf.len().saturating_sub(header_end);
    let first_line = head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");

    if path == "/healthz" {
        write_json(&mut stream, "200 OK", r#"{"status":"ok"}"#);
        return;
    }

    let (authorized, is_admin_role) = if admin_keys.is_empty() && inference_keys.is_empty() {
        (true, true)
    } else if let Some(tok) = extract_bearer(&head) {
        if admin_keys.iter().any(|k| k == &tok) {
            (true, true)
        } else if inference_keys.iter().any(|k| k == &tok) {
            (true, false)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };
    if !authorized {
        write_json(
            &mut stream,
            "401 Unauthorized",
            r#"{"error":{"message":"unauthorized","type":"authentication_error"}}"#,
        );
        return;
    }

    if path.starts_with("/admin/v1/") && !is_admin_role {
        write_json(
            &mut stream,
            "403 Forbidden",
            r#"{"error":{"message":"insufficient role","type":"permission_error","code":"insufficient_api_key_role"}}"#,
        );
        return;
    }

    if path == "/test/crash" {
        eprintln!("HAL fatal GPU driver fault: simulated sidecar crash");
        let _ = std::io::stderr().flush();
        write_json(&mut stream, "200 OK", r#"{"crashing":true}"#);
        std::process::exit(42);
    }

    if path == "/v1/models" && method == "GET" {
        write_json(&mut stream, "200 OK", r#"{"object":"list","data":[]}"#);
        return;
    }

    if path == "/admin/v1/studio/runtime" && method == "GET" {
        let cfg_exists = config_path.is_file();
        let body = format!(r#"{{"engine_version":"0.1.0-alpha2","format_version":3,"config_present":{cfg_exists}}}"#);
        write_json(&mut stream, "200 OK", &body);
        return;
    }

    if path == "/dashboard/api/snapshot" && method == "GET" {
        write_json(&mut stream, "200 OK", r#"{"active_requests":0}"#);
        return;
    }

    if path == "/v1/files" && method == "POST" {
        let body = format!(r#"{{"id":"file-test","bytes":{body_len}}}"#);
        write_json(&mut stream, "200 OK", &body);
        return;
    }

    if path == "/v1/chat/completions" && method == "POST" {
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(headers.as_bytes());
        let _ = stream.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n");
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        return;
    }

    write_json(&mut stream, "404 Not Found", r#"{"error":{"message":"not found"}}"#);
}

fn read_non_empty_env(name: &str) -> Option<String> {
    std::env::vars()
        .find_map(|(k, v)| (k == name && !v.trim().is_empty()).then_some(v))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut tcp = String::from("127.0.0.1:18100");
    let mut admin_keys: Vec<String> = Vec::new();
    let mut inference_keys: Vec<String> = Vec::new();
    let mut config_path = PathBuf::new();
    let mut no_auto_config = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tcp" if i + 1 < args.len() => {
                tcp = args[i + 1].clone();
                i += 2;
            }
            "--api-key" | "--api-key-role" => {
                eprintln!("forbidden plaintext key CLI argument: {}", args[i]);
                std::process::exit(4);
            }
            "--config" if i + 1 < args.len() => {
                config_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--no-auto-config" => {
                no_auto_config = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    if let Some(admin) = read_non_empty_env("PRISM_ADMIN_API_KEY") {
        if args.iter().any(|arg| arg.contains(&admin)) {
            eprintln!("admin token leaked into argv");
            std::process::exit(5);
        }
        admin_keys.push(admin);
    }
    if let Some(inf) = read_non_empty_env("PRISM_INFERENCE_API_KEY") {
        if args.iter().any(|arg| arg.contains(&inf)) {
            eprintln!("inference token leaked into argv");
            std::process::exit(6);
        }
        inference_keys.push(inf);
    }
    if !no_auto_config {
        eprintln!("expected --no-auto-config flag");
        std::process::exit(2);
    }
    if let Ok(raw_cfg) = std::fs::read_to_string(&config_path) {
        if raw_cfg.contains("uds_path = \"") {
            for line in raw_cfg.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("uds_path = \"") {
                    if let Some(uds) = rest.strip_suffix('"') {
                        if !uds.is_empty() {
                            let _ = std::fs::write(uds, b"mock-uds-marker");
                        }
                    }
                }
            }
        }
    }

    // Exit cleanly if parent closes stdin pipe (orphan prevention test support).
    std::thread::spawn(|| {
        let mut reader = BufReader::new(std::io::stdin());
        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line) {
            if n == 0 {
                std::process::exit(0);
            }
            line.clear();
        }
        std::process::exit(0);
    });

    let listener = match TcpListener::bind(&tcp) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("failed to bind {tcp}: {err}");
            std::process::exit(3);
        }
    };
    let admin = Arc::new(admin_keys);
    let infer = Arc::new(inference_keys);
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let a = Arc::clone(&admin);
            let f = Arc::clone(&infer);
            let cfg = config_path.clone();
            std::thread::spawn(move || handle_conn(stream, a, f, cfg));
        }
    }
}
"##;

static MOCK_SIDECAR_DIR: OnceLock<(TempDir, PathBuf)> = OnceLock::new();

fn compile_mock_sidecar() -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Some((_, bin)) = MOCK_SIDECAR_DIR.get() {
        return Ok(bin.clone());
    }
    let dir = tempfile::tempdir()?;
    let src_path = dir.path().join("mock_prism.rs");
    let bin_path = dir.path().join(sidecar_binary_filename());
    std::fs::write(&src_path, MOCK_SIDECAR_SOURCE)?;

    let rustc = std::env::vars_os().find_map(|(k, v)| (k == "RUSTC" && !v.is_empty()).then_some(v)).unwrap_or_else(|| "rustc".into());
    let output = StdCommand::new(rustc)
        .arg("--edition=2024")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "failed to compile mock sidecar with rustc: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let _ = MOCK_SIDECAR_DIR.set((dir, bin_path.clone()));
    Ok(bin_path)
}

fn read_process_cmdline(pid: u32) -> Result<String, Box<dyn std::error::Error>> {
    #[cfg(unix)]
    {
        let out = StdCommand::new("ps")
            .args(["-p", &pid.to_string(), "-o", "args="])
            .output()?;
        if !out.status.success() {
            return Err(format!("ps failed for pid {pid}: {}", out.status).into());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
    #[cfg(windows)]
    {
        let ps_cmd = format!(
            "(Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\").CommandLine"
        );
        let out = StdCommand::new("powershell")
            .args(["-NoProfile", "-Command", &ps_cmd])
            .output()?;
        if !out.status.success() {
            return Err(format!("powershell process query failed for pid {pid}: {}", out.status).into());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

fn find_real_prism_binary() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let env_bin = std::env::vars_os()
        .find_map(|(k, v)| (k == "PRISM_SIDECAR_BIN" && !v.is_empty()).then(|| PathBuf::from(v)));
    let resolved = resolve_sidecar_bin(exe_dir.as_deref(), None, None, env_bin.as_deref()).ok()?;
    let is_cargo_target = resolved
        .components()
        .any(|c| c.as_os_str() == "target")
        || env_bin.as_deref() == Some(resolved.as_path());
    is_cargo_target.then_some(resolved)
}

#[test]
fn sidecar_binary_discovery_follows_resource_env_target_and_path_precedence()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let bin_name = sidecar_binary_filename();

    let resource_dir = tmp.path().join("resources");
    let resource_sidecar_dir = resource_dir.join("sidecar");
    let exe_dir = tmp.path().join("exe");
    let env_dir = tmp.path().join("env");
    let override_dir = tmp.path().join("override");
    let target_debug_dir = tmp.path().join("target").join("debug");

    for d in [
        &resource_dir,
        &resource_sidecar_dir,
        &exe_dir,
        &env_dir,
        &override_dir,
        &target_debug_dir,
    ] {
        std::fs::create_dir_all(d)?;
    }

    let make_exec = |p: &Path| -> Result<(), Box<dyn std::error::Error>> {
        std::fs::write(p, b"#!/bin/sh\nexit 0\n")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    };

    let target_bin = target_debug_dir.join(bin_name);
    let env_bin = env_dir.join(bin_name);
    let exe_bin = exe_dir.join(bin_name);
    let res_sidecar_bin = resource_sidecar_dir.join(bin_name);
    let res_bin = resource_dir.join(bin_name);
    let override_bin = override_dir.join(bin_name);

    make_exec(&target_bin)?;
    // 1. Target sibling discovered when resource/exe/env are absent
    let found_target = resolve_sidecar_bin(
        Some(&target_debug_dir.join("deps")),
        Some(&resource_dir),
        None,
        None,
    )?;
    assert_eq!(found_target, target_bin);

    // 2. PRISM_SIDECAR_BIN overrides target/{debug,release}
    make_exec(&env_bin)?;
    let found_env = resolve_sidecar_bin(
        Some(&target_debug_dir.join("deps")),
        Some(&resource_dir),
        None,
        Some(&env_bin),
    )?;
    assert_eq!(found_env, env_bin);

    // 3. exe_dir sibling overrides PRISM_SIDECAR_BIN
    make_exec(&exe_bin)?;
    let found_exe = resolve_sidecar_bin(
        Some(&exe_dir),
        Some(&resource_dir),
        None,
        Some(&env_bin),
    )?;
    assert_eq!(found_exe, exe_bin);

    // 4. resource_dir/sidecar beats exe_dir, and resource_dir beats resource_dir/sidecar
    make_exec(&res_sidecar_bin)?;
    let found_res_sidecar = resolve_sidecar_bin(
        Some(&exe_dir),
        Some(&resource_dir),
        None,
        Some(&env_bin),
    )?;
    assert_eq!(found_res_sidecar, res_sidecar_bin);

    make_exec(&res_bin)?;
    let found_res = resolve_sidecar_bin(
        Some(&exe_dir),
        Some(&resource_dir),
        None,
        Some(&env_bin),
    )?;
    assert_eq!(found_res, res_bin);

    // 5. Explicit override beats everything
    make_exec(&override_bin)?;
    let found_override = resolve_sidecar_bin(
        Some(&exe_dir),
        Some(&resource_dir),
        Some(&override_bin),
        Some(&env_bin),
    )?;
    assert_eq!(found_override, override_bin);
    Ok(())
}

#[tokio::test]
async fn sidecar_lifecycle_real_process_auth_crash_isolation_and_restart()
-> Result<(), Box<dyn std::error::Error>> {
    let mock_bin = compile_mock_sidecar()?;
    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("studio.toml");

    let runtime = DesktopRuntime::initialize_with_options(
        config_path.clone(),
        SidecarLaunchOptions {
            sidecar_bin_override: Some(mock_bin),
            startup_timeout: Duration::from_secs(10),
            ..SidecarLaunchOptions::default()
        },
    )?;

    let ext_key = runtime
        .sidecar
        .set_external_bridge_enabled(true)?
        .ok_or("expected external bridge bearer key")?;

    let started = runtime.start().await?;
    assert_eq!(started.status, SidecarStateKind::Running);
    assert_eq!(started.restart_count, 0);
    assert!(!started.hardware_restart_required);
    let pid_1 = started.pid.ok_or("expected sidecar PID")?;
    assert!(pid_1 > 0);
    #[cfg(unix)]
    assert!(started.uds_path.is_some());

    let conn = runtime.get_sidecar_connection().await?;
    assert_eq!(conn.status, SidecarStateKind::Running);
    assert_eq!(conn.session_token.len(), 64);
    assert!(conn.base_url.starts_with("http://127.0.0.1:"));

    let cmdline = read_process_cmdline(pid_1)?;
    assert!(!cmdline.contains("--api-key"));
    assert!(!cmdline.contains(&conn.session_token));
    assert!(!cmdline.contains(&ext_key));

    ensure_rustls_provider();
    let client = reqwest::Client::new();

    // 1. Unauthenticated /admin/v1/studio/runtime fails with 401; Bearer session_token succeeds; ext_key gets 403.
    let unauth_resp = client
        .get(format!("{}/admin/v1/studio/runtime", conn.base_url))
        .send()
        .await?;
    assert_eq!(unauth_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let ext_models_resp = client
        .get(format!("{}/v1/models", conn.base_url))
        .bearer_auth(&ext_key)
        .send()
        .await?;
    assert_eq!(ext_models_resp.status(), reqwest::StatusCode::OK);

    let ext_admin_resp = client
        .get(format!("{}/admin/v1/studio/runtime", conn.base_url))
        .bearer_auth(&ext_key)
        .send()
        .await?;
    assert_eq!(ext_admin_resp.status(), reqwest::StatusCode::FORBIDDEN);
    let ext_admin_err: serde_json::Value = ext_admin_resp.json().await?;
    assert_eq!(
        ext_admin_err["error"]["code"].as_str(),
        Some("insufficient_api_key_role")
    );

    let auth_resp = client
        .get(format!("{}/admin/v1/studio/runtime", conn.base_url))
        .bearer_auth(&conn.session_token)
        .send()
        .await?;
    assert_eq!(auth_resp.status(), reqwest::StatusCode::OK);
    let rt_json: serde_json::Value = auth_resp.json().await?;
    assert_eq!(rt_json["config_present"].as_bool(), Some(true));

    // 2. Generated sidecar.engine.toml exists and contains zero secrets.
    let sidecar_toml_path = runtime.config_store.sidecar_engine_toml_path();
    let sidecar_toml_raw = std::fs::read_to_string(&sidecar_toml_path)?;
    assert!(!sidecar_toml_raw.contains(&conn.session_token));
    assert!(!sidecar_toml_raw.contains(&ext_key));
    assert!(sidecar_toml_raw.contains("[hardware]"));

    // 3. Binary / multipart attachment upload goes straight over HTTP without JSON array bloat.
    let payload = vec![0xAB_u8; 256 * 1024];
    let upload_resp = client
        .post(format!("{}/v1/files", conn.base_url))
        .bearer_auth(&conn.session_token)
        .body(payload.clone())
        .send()
        .await?;
    assert_eq!(upload_resp.status(), reqwest::StatusCode::OK);
    let upload_json: serde_json::Value = upload_resp.json().await?;
    assert_eq!(upload_json["bytes"].as_u64(), Some(payload.len() as u64));

    // 4. Native SSE streaming works directly against Sidecar.
    let sse_resp = client
        .post(format!("{}/v1/chat/completions", conn.base_url))
        .bearer_auth(&conn.session_token)
        .body("{}")
        .send()
        .await?;
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    let sse_text = sse_resp.text().await?;
    assert!(sse_text.contains("data: [DONE]"));

    // 5. Hardware config change sets hardware_restart_required = true; restart_sidecar clears it.
    let restart_req = runtime.config_store.set_hardware_config(HardwarePreferences {
        accel_backend: AccelBackend::Cpu,
        vram_utilization_cap: 0.75,
        radix_l2_pinned_gb: 12,
        prism_cache_dir: "/tmp/prism-sidecar-cache".to_owned(),
        hal_plugin_dir: "/tmp/prism-sidecar-hal".to_owned(),
    })?;
    assert!(restart_req);
    assert!(runtime.runtime_state().hardware_restart_required);

    let restarted = runtime.restart_sidecar().await?;
    assert_eq!(restarted.status, SidecarStateKind::Running);
    assert_eq!(restarted.restart_count, 1);
    assert!(!restarted.hardware_restart_required);
    assert!(!runtime.runtime_state().hardware_restart_required);
    let conn_after_restart = runtime.get_sidecar_connection().await?;
    assert_ne!(conn_after_restart.session_token, conn.session_token);

    // 6. Sidecar crash is isolated: GUI runtime stays healthy, records exit code & stderr tail.
    let _ = client
        .post(format!("{}/test/crash", conn_after_restart.base_url))
        .bearer_auth(&conn_after_restart.session_token)
        .send()
        .await;

    let mut crashed_snap = runtime.sidecar.status_snapshot();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    let mut poll_interval = tokio::time::interval(Duration::from_millis(25));
    poll_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    poll_interval.tick().await;
    while crashed_snap.status != SidecarStateKind::Crashed
        && tokio::time::Instant::now() < deadline
    {
        poll_interval.tick().await;
        crashed_snap = runtime.sidecar.status_snapshot();
    }
    assert_eq!(crashed_snap.status, SidecarStateKind::Crashed);
    assert_eq!(crashed_snap.last_exit_code, Some(42));
    assert!(
        crashed_snap
            .stderr_tail
            .iter()
            .any(|line| line.contains("HAL fatal GPU driver fault"))
    );

    // Diagnostics export works even while Sidecar is crashed and never leaks session_token or ext_key.
    let diag_json = build_diagnostics_json(&runtime).await?;
    assert!(!diag_json.contains(&conn_after_restart.session_token));
    assert!(!diag_json.contains(&ext_key));
    assert!(diag_json.contains("HAL fatal GPU driver fault"));

    // 7. One-click recovery via restart_sidecar restores Running state.
    let recovered = runtime.restart_sidecar().await?;
    assert_eq!(recovered.status, SidecarStateKind::Running);
    assert_eq!(recovered.restart_count, 2);

    // 8. Graceful shutdown stops child and cleans up UDS socket.
    runtime.shutdown().await;
    let stopped = runtime.sidecar.status_snapshot();
    assert_eq!(stopped.status, SidecarStateKind::Stopped);
    if let Some(ref uds) = recovered.uds_path {
        assert!(!Path::new(uds).exists(), "UDS socket must be cleaned up on shutdown");
    }
    Ok(())
}

#[tokio::test]
async fn real_prism_binary_sidecar_e2e_when_present() -> Result<(), Box<dyn std::error::Error>> {
    let Some(prism_bin) = find_real_prism_binary() else {
        eprintln!(
            "skipping real_prism_binary_sidecar_e2e_when_present: `prism` binary not built in target/{{debug,release}}; run `cargo build -p prism-server --bin prism` or `cargo nextest run --workspace` to exercise it"
        );
        return Ok(());
    };

    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("studio.toml");
    let runtime = DesktopRuntime::initialize_with_options(
        config_path,
        SidecarLaunchOptions {
            sidecar_bin_override: Some(prism_bin),
            startup_timeout: Duration::from_secs(20),
            ..SidecarLaunchOptions::default()
        },
    )?;

    // Ensure CPU backend in studio.toml for deterministic CI/headless execution.
    let _ = runtime.config_store.set_hardware_config(HardwarePreferences {
        accel_backend: AccelBackend::Cpu,
        ..HardwarePreferences::default()
    })?;
    // Inject a 256-bit external bridge key via PRISM_INFERENCE_API_KEY env var (never via argv).
    let ext_key = runtime
        .sidecar
        .set_external_bridge_enabled(true)?
        .ok_or("expected external bridge bearer key")?;

    let started = runtime.start().await?;
    assert_eq!(started.status, SidecarStateKind::Running);
    let sidecar_pid = started.pid.ok_or("expected live prism sidecar PID")?;
    let cmdline = read_process_cmdline(sidecar_pid)?;
    assert!(!cmdline.contains("--api-key"));

    let conn = runtime.get_sidecar_connection().await?;
    assert_eq!(conn.external_bridge_bearer_key.as_deref(), Some(ext_key.as_str()));
    assert!(!cmdline.contains(&conn.session_token));
    assert!(!cmdline.contains(&ext_key));

    ensure_rustls_provider();
    let client = reqwest::Client::new();

    // 1. /healthz returns 200 OK
    let health = client.get(format!("{}/healthz", conn.base_url)).send().await?;
    assert_eq!(health.status(), reqwest::StatusCode::OK);

    // 2. /v1/models accepts ext_key (200), while /admin/v1/studio/runtime accepts session_token (200) and rejects ext_key (403)
    let unauth = client
        .get(format!("{}/admin/v1/studio/runtime", conn.base_url))
        .send()
        .await?;
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    let ext_models = client
        .get(format!("{}/v1/models", conn.base_url))
        .bearer_auth(&ext_key)
        .send()
        .await?;
    assert_eq!(ext_models.status(), reqwest::StatusCode::OK);

    let auth_session = client
        .get(format!("{}/admin/v1/studio/runtime", conn.base_url))
        .bearer_auth(&conn.session_token)
        .send()
        .await?;
    assert_eq!(auth_session.status(), reqwest::StatusCode::OK);
    let overview: serde_json::Value = auth_session.json().await?;
    assert_eq!(
        overview["engine_version"].as_str(),
        Some(PRISM_ENGINE_VERSION)
    );
    assert_eq!(
        overview["format_version"].as_u64(),
        Some(u64::from(PRISM_FORMAT_VERSION))
    );

    let auth_ext = client
        .get(format!("{}/admin/v1/studio/runtime", conn.base_url))
        .bearer_auth(&ext_key)
        .send()
        .await?;
    assert_eq!(auth_ext.status(), reqwest::StatusCode::FORBIDDEN);
    let auth_ext_err: serde_json::Value = auth_ext.json().await?;
    assert_eq!(
        auth_ext_err["error"]["code"].as_str(),
        Some("insufficient_api_key_role")
    );

    // 3. Tauri WebView CORS preflight works directly against Sidecar
    let preflight = client
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/v1/chat/completions", conn.base_url),
        )
        .header(ORIGIN, "tauri://localhost")
        .header(ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .header(
            ACCESS_CONTROL_REQUEST_HEADERS,
            "authorization, content-type, x-prism-cache-salt",
        )
        .send()
        .await?;
    assert_eq!(preflight.status(), reqwest::StatusCode::OK);
    assert_eq!(
        preflight
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("tauri://localhost")
    );

    // 4. Real /admin/v1/studio/scan-models against live `prism serve` sidecar
    let scan_dir = tmp.path().join("models");
    std::fs::create_dir_all(&scan_dir)?;
    std::fs::write(scan_dir.join("tiny-q4.gguf"), b"GGUF")?;
    let scan_payload = serde_json::Map::from_iter([
        (
            "dir".to_owned(),
            serde_json::Value::String(scan_dir.display().to_string()),
        ),
        (
            "max_depth".to_owned(),
            serde_json::Value::Number(serde_json::Number::from(2_u64)),
        ),
    ]);
    let scan_resp = client
        .post(format!("{}/admin/v1/studio/scan-models", conn.base_url))
        .bearer_auth(&conn.session_token)
        .json(&scan_payload)
        .send()
        .await?;
    assert_eq!(scan_resp.status(), reqwest::StatusCode::OK);
    let scan_json: serde_json::Value = scan_resp.json().await?;
    assert_eq!(
        scan_json["entries"][0]["suggested_id"].as_str(),
        Some("tiny-q4")
    );

    // 5. Real multipart /v1/files upload reaches Sidecar handler (501 batch_dir not configured, not 401/403/415)
    let boundary = "prismtestboundary123456";
    let multipart_body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"batch.jsonl\"\r\nContent-Type: application/jsonl\r\n\r\n{{\"custom_id\":\"1\"}}\n\r\n--{boundary}--\r\n"
    );
    let upload = client
        .post(format!("{}/v1/files", conn.base_url))
        .bearer_auth(&conn.session_token)
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(multipart_body)
        .send()
        .await?;
    assert_eq!(upload.status(), reqwest::StatusCode::NOT_IMPLEMENTED);

    runtime.shutdown().await;
    assert_eq!(runtime.sidecar.status_snapshot().status, SidecarStateKind::Stopped);
    Ok(())
}

#[tokio::test]
async fn local_http_bridge_loopback_and_non_loopback_bearer_key_enforces_auth_and_cors()
-> Result<(), Box<dyn std::error::Error>> {
    let session_tok = generate_256bit_hex_token()?;
    let ext_key = generate_256bit_hex_token()?;

    let expected_session = session_tok.clone();
    let expected_ext = ext_key.clone();
    let expected_models_session = session_tok.clone();
    let expected_models_ext = ext_key.clone();
    let upstream_app = Router::new()
        .route("/healthz", get(|| async { Json(serde_json::Value::from(serde_json::Map::from_iter([("status".to_owned(), serde_json::Value::String("ok".to_owned()))]))) }))
        .route(
            "/v1/models",
            get(move |headers: HeaderMap| {
                let s = expected_models_session.clone();
                let e = expected_models_ext.clone();
                async move {
                    let ok = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.strip_prefix("Bearer "))
                        .is_some_and(|tok| tok == s || tok == e);
                    if ok {
                        (StatusCode::OK, Json(serde_json::Value::from(serde_json::Map::from_iter([("object".to_owned(), serde_json::Value::String("list".to_owned()))])))).into_response()
                    } else {
                        StatusCode::UNAUTHORIZED.into_response()
                    }
                }
            }),
        )
        .route(
            "/admin/v1/studio/runtime",
            get(move |headers: HeaderMap| {
                let s = expected_session.clone();
                let e = expected_ext.clone();
                async move {
                    let bearer = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.strip_prefix("Bearer "));
                    if bearer == Some(s.as_str()) {
                        (StatusCode::OK, Json(serde_json::Map::from_iter([("ok".to_owned(), serde_json::Value::Bool(true))]))).into_response()
                    } else if bearer == Some(e.as_str()) {
                        StatusCode::FORBIDDEN.into_response()
                    } else {
                        StatusCode::UNAUTHORIZED.into_response()
                    }
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let upstream_addr = listener.local_addr()?;
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, upstream_app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .into_future()
            .await;
    });

    ensure_rustls_provider();
    let client = reqwest::Client::new();

    // 1. Loopback bridge injects session_token automatically for local clients and enforces CORS/origin guards.
    let loopback_bridge = LocalHttpBridge::new()?;
    loopback_bridge.set_upstream(Some(SidecarUpstream {
        base_url: format!("http://{upstream_addr}"),
        session_token: session_tok.clone(),
        external_bridge_bearer_key: None,
    }));
    let started = loopback_bridge.start("127.0.0.1:0").await?;
    let addr = started.listen_addr.ok_or("expected loopback bridge addr")?;

    let default_origins = default_local_studio_cors_origins();
    let test_origin = if cfg!(debug_assertions) {
        default_origins
            .iter()
            .find(|o| o.contains("5173"))
            .map(String::as_str)
            .ok_or("expected 5173 dev origin")?
    } else {
        assert!(default_origins.is_empty());
        "tauri://localhost"
    };

    let preflight = client
        .request(
            reqwest::Method::OPTIONS,
            format!("http://{addr}/v1/chat/completions"),
        )
        .header(ORIGIN, test_origin)
        .header(ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .header(
            ACCESS_CONTROL_REQUEST_HEADERS,
            "authorization, x-prism-cache-salt, x-prism-no-disk-cache",
        )
        .send()
        .await?;
    assert_eq!(preflight.status(), reqwest::StatusCode::OK);
    let allow_headers = preflight
        .headers()
        .get(ACCESS_CONTROL_ALLOW_HEADERS)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    assert!(allow_headers.contains("x-prism-cache-salt"));
    assert!(allow_headers.contains("x-prism-no-disk-cache"));

    // Unauthenticated local curl works on loopback bridge
    let local_runtime = client
        .get(format!("http://{addr}/admin/v1/studio/runtime"))
        .send()
        .await?;
    assert_eq!(local_runtime.status(), reqwest::StatusCode::OK);

    // Cross-site & untrusted origin blocked on /admin/v1/*
    let cross_site = client
        .get(format!("http://{addr}/admin/v1/studio/runtime"))
        .header("sec-fetch-site", "cross-site")
        .send()
        .await?;
    assert_eq!(cross_site.status(), reqwest::StatusCode::FORBIDDEN);

    let untrusted_origin = client
        .get(format!("http://{addr}/admin/v1/studio/runtime"))
        .header(ORIGIN, "https://untrusted.example")
        .send()
        .await?;
    assert_eq!(untrusted_origin.status(), reqwest::StatusCode::FORBIDDEN);
    let _ = loopback_bridge.stop().await;

    // 2. Non-loopback bridge fails closed when no external bearer key is set,
    //    and enforces exact 256-bit external_bridge_bearer_key when configured.
    assert!(is_non_loopback_listen_addr("0.0.0.0:18100"));
    let guarded_bridge = LocalHttpBridge::with_forced_non_loopback_security(Vec::new())?;
    guarded_bridge.set_upstream(Some(SidecarUpstream {
        base_url: format!("http://{upstream_addr}"),
        session_token: session_tok.clone(),
        external_bridge_bearer_key: None,
    }));
    let guarded_started = guarded_bridge.start("127.0.0.1:0").await?;
    let guarded_addr = guarded_started.listen_addr.ok_or("expected guarded addr")?;

    let no_key_resp = client
        .get(format!("http://{guarded_addr}/admin/v1/studio/runtime"))
        .send()
        .await?;
    assert_eq!(no_key_resp.status(), reqwest::StatusCode::FORBIDDEN);

    // Configure external_bridge_bearer_key -> missing/wrong key gets 401/403, valid key gets 200.
    guarded_bridge.set_upstream(Some(SidecarUpstream {
        base_url: format!("http://{upstream_addr}"),
        session_token: session_tok.clone(),
        external_bridge_bearer_key: Some(ext_key.clone()),
    }));
    let wrong_key_resp = client
        .get(format!("http://{guarded_addr}/admin/v1/studio/runtime"))
        .bearer_auth("wrong-key")
        .send()
        .await?;
    assert_eq!(wrong_key_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let ok_models_resp = client
        .get(format!("http://{guarded_addr}/v1/models"))
        .bearer_auth(&ext_key)
        .send()
        .await?;
    assert_eq!(ok_models_resp.status(), reqwest::StatusCode::OK);

    let blocked_admin_ext = client
        .get(format!("http://{guarded_addr}/admin/v1/studio/runtime"))
        .bearer_auth(&ext_key)
        .send()
        .await?;
    assert_eq!(blocked_admin_ext.status(), reqwest::StatusCode::FORBIDDEN);
    let blocked_admin_json: serde_json::Value = blocked_admin_ext.json().await?;
    assert_eq!(
        blocked_admin_json["error"]["code"].as_str(),
        Some("insufficient_api_key_role")
    );

    let blocked_admin_session = client
        .get(format!("http://{guarded_addr}/admin/v1/studio/runtime"))
        .bearer_auth(&session_tok)
        .send()
        .await?;
    assert_eq!(
        blocked_admin_session.status(),
        reqwest::StatusCode::UNAUTHORIZED
    );

    let _ = guarded_bridge.stop().await;
    let _ = tx.send(());
    Ok(())
}

#[tokio::test]
async fn remote_daemon_proxy_streams_sse_and_classifies_unreachable_without_leaking_key()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let config_path = tmp.path().join("studio.toml");
    let runtime = DesktopRuntime::initialize(config_path.clone())?;

    let expected_remote_key = "prism-remote-secret-never-leak";
    let remote_app = Router::new().route(
        "/v1/chat/completions",
        post({
            let expected = expected_remote_key.to_owned();
            move |headers: HeaderMap| {
                let expected = expected.clone();
                async move {
                    let ok = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|v| v == format!("Bearer {expected}"));
                    if !ok {
                        return StatusCode::UNAUTHORIZED.into_response();
                    }
                    (
                        StatusCode::OK,
                        [(reqwest::header::CONTENT_TYPE, "text/event-stream")],
                        "data: {\"ok\":true}\n\ndata: [DONE]\n\n",
                    )
                        .into_response()
                }
            }
        }),
    );
    let remote_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let remote_addr = remote_listener.local_addr()?;
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(remote_listener, remote_app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .into_future()
            .await;
    });

    runtime
        .set_connection_mode(
            ConnectionMode::RemoteDaemon,
            Some(format!("http://{remote_addr}")),
            Some(expected_remote_key.to_owned()),
        )
        .await?;

    let conn = runtime.get_sidecar_connection().await?;
    assert_eq!(conn.connection_mode, ConnectionMode::RemoteDaemon);
    let proxy_url = conn
        .remote_proxy_base_url
        .ok_or("expected remote_proxy_base_url in RemoteDaemon mode")?;

    ensure_rustls_provider();
    let client = reqwest::Client::new();
    // Unauthenticated call to local remote proxy is rejected
    let unauth = client
        .post(format!("{proxy_url}/v1/chat/completions"))
        .body("{}")
        .send()
        .await?;
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Authenticated call with session_token streams SSE using in-memory remote_api_key
    let ok_resp = client
        .post(format!("{proxy_url}/v1/chat/completions"))
        .bearer_auth(&conn.session_token)
        .body("{}")
        .send()
        .await?;
    assert_eq!(ok_resp.status(), reqwest::StatusCode::OK);
    let text = ok_resp.text().await?;
    assert!(text.contains("data: [DONE]"));

    // Diagnostics & studio.toml never leak remote_api_key
    let diag_json = build_diagnostics_json(&runtime).await?;
    assert!(!diag_json.contains(expected_remote_key));
    assert!(!diag_json.contains(&conn.session_token));
    let studio_toml = std::fs::read_to_string(&config_path)?;
    assert!(!studio_toml.contains(expected_remote_key));

    // Closed remote port returns 502 remote_unreachable
    let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let closed_addr = closed_listener.local_addr()?;
    drop(closed_listener);
    runtime
        .set_connection_mode(
            ConnectionMode::RemoteDaemon,
            Some(format!("http://{closed_addr}")),
            None,
        )
        .await?;
    let err_resp = client
        .post(format!("{proxy_url}/v1/chat/completions"))
        .bearer_auth(&conn.session_token)
        .body("{}")
        .send()
        .await?;
    assert_eq!(err_resp.status(), reqwest::StatusCode::BAD_GATEWAY);
    let err_json: serde_json::Value = err_resp.json().await?;
    assert_eq!(err_json["error"]["code"].as_str(), Some("remote_unreachable"));

    runtime.shutdown().await;
    let _ = tx.send(());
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
            rt1.config_store.set_theme(theme)?;
        }
        Ok(())
    });

    let rt2 = Arc::clone(&runtime);
    let b2 = Arc::clone(&barrier);
    let t2 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b2.wait();
        for iter in 0..12 {
            rt2.config_store.set_auto_start_http(iter % 2 == 1)?;
        }
        Ok(())
    });

    let rt3 = Arc::clone(&runtime);
    let b3 = Arc::clone(&barrier);
    let t3 = std::thread::spawn(move || -> Result<(), DesktopError> {
        b3.wait();
        for iter in 0..12 {
            let port = 18988 + iter;
            rt3.config_store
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
            rt4.config_store.set_hardware_config(hw)?;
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
            rt5.config_store.set_connection_mode(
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

    let mem = runtime.config_store.preferences();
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

    let vulkan_plugin = prism_desktop::studio_config::hal_plugin_filename(AccelBackend::Vulkan)
        .ok_or("expected platform HAL plugin filename for Vulkan")?;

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

    std::fs::write(resource_dir.join(vulkan_plugin), b"hal")?;
    let picked_resource = vulkan_prefs.to_hardware_config_with_resource_discovery(
        Some(&exe_dir),
        Some(&resource_dir),
        Some(&env_dir),
    );
    assert_eq!(picked_resource.hal_plugin_dir, resource_dir.to_string_lossy());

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
