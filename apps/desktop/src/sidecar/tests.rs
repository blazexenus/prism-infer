use super::*;

#[test]
fn csprng_256bit_hex_tokens_are_unique_64_char_hex() -> Result<(), Box<dyn std::error::Error>> {
    let a = generate_256bit_hex_token()?;
    let b = generate_256bit_hex_token()?;
    assert_eq!(a.len(), 64);
    assert_eq!(b.len(), 64);
    assert!(a.bytes().all(|ch| matches!(ch, b'0'..=b'9' | b'a'..=b'f')));
    assert!(b.bytes().all(|ch| matches!(ch, b'0'..=b'9' | b'a'..=b'f')));
    assert_ne!(a, b);
    Ok(())
}

#[test]
fn debug_formatting_redacts_session_and_bridge_secrets() {
    let secret_session = "deadbeef".repeat(8);
    let secret_bridge = "cafebabe".repeat(8);
    let snap = SidecarStatusSnapshot {
        status: SidecarStateKind::Running,
        pid: Some(1234),
        base_url: Some("http://127.0.0.1:18100".to_owned()),
        uds_path: None,
        restart_count: 1,
        last_exit_code: None,
        last_exit_reason: None,
        stderr_tail: Vec::new(),
        hardware_restart_required: false,
        external_bridge_bearer_key: Some(secret_bridge.clone()),
    };
    let conn = SidecarConnectionInfo {
        base_url: "http://127.0.0.1:18100".to_owned(),
        session_token: secret_session.clone(),
        status: SidecarStateKind::Running,
        restart_count: 1,
        last_exit_reason: None,
        external_bridge_bearer_key: Some(secret_bridge.clone()),
        uds_path: None,
        connection_mode: ConnectionMode::LocalEngine,
        remote_proxy_base_url: None,
    };
    let dbg_snap = format!("{snap:?}");
    let dbg_conn = format!("{conn:?}");
    assert!(!dbg_snap.contains(&secret_bridge));
    assert!(!dbg_conn.contains(&secret_session));
    assert!(!dbg_conn.contains(&secret_bridge));
}

#[test]
fn default_sidecar_cors_origins_preserves_tauri_and_loopback_matrix() {
    let origins = default_sidecar_cors_origins();
    assert_eq!(origins.len(), 9);
    assert_eq!(origins[0], "tauri://localhost");
    assert_eq!(origins[1], "http://tauri.localhost");
    assert_eq!(origins[2], "https://tauri.localhost");
    assert!(origins.iter().any(|o| o == "http://localhost:5173"));
    assert!(origins.iter().any(|o| o == "http://127.0.0.1:4173"));
}
