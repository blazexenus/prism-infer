use std::future::IntoFuture;

use axum::Json;
use axum::Router;
use axum::http::HeaderMap;
use axum::routing::{get, post};
use reqwest::header::{ACCESS_CONTROL_ALLOW_ORIGIN, AUTHORIZATION, ORIGIN};
use serde::Serialize;
use tokio::sync::oneshot;

use super::*;

#[derive(Serialize)]
struct HealthDto {
    status: &'static str,
}

#[derive(Serialize)]
struct RuntimeDto {
    authorized_header_present: bool,
}

#[derive(Serialize)]
struct ScanDto {
    entries: Vec<String>,
}

async fn spawn_mock_upstream() -> Result<(String, oneshot::Sender<()>), Box<dyn std::error::Error>> {
    let app = Router::new()
        .route("/healthz", get(|| async { Json(HealthDto { status: "ok" }) }))
        .route(
            "/admin/v1/studio/runtime",
            get(|headers: HeaderMap| async move {
                let has_auth = headers.get(AUTHORIZATION).is_some();
                Json(RuntimeDto {
                    authorized_header_present: has_auth,
                })
            }),
        )
        .route(
            "/admin/v1/studio/scan-models",
            post(|| async { Json(ScanDto { entries: Vec::new() }) }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .into_future()
            .await;
    });
    Ok((format!("http://{addr}"), tx))
}

#[test]
fn non_loopback_address_detection_is_fail_closed() {
    assert!(!is_non_loopback_listen_addr("127.0.0.1:18100"));
    assert!(!is_non_loopback_listen_addr("[::1]:18100"));
    assert!(!is_non_loopback_listen_addr("localhost:18100"));
    assert!(is_non_loopback_listen_addr("0.0.0.0:18100"));
    assert!(is_non_loopback_listen_addr("192.168.1.10:18100"));
    assert!(is_non_loopback_listen_addr("unparseable-host"));
}

#[tokio::test]
async fn local_http_bridge_allows_default_studio_dev_origins_and_custom_origins()
-> Result<(), Box<dyn std::error::Error>> {
    let (upstream_url, shutdown_tx) = spawn_mock_upstream().await?;
    let bridge = LocalHttpBridge::new()?;
    bridge.set_upstream(Some(SidecarUpstream {
        base_url: upstream_url.clone(),
        session_token: "test-session-token".to_owned(),
        external_bridge_bearer_key: None,
    }));

    let status = bridge.start("127.0.0.1:0").await?;
    let addr = status
        .listen_addr
        .ok_or("expected listen_addr on running bridge")?;
    let client = reqwest::Client::new();

    let default_origins = default_local_studio_cors_origins();
    let dev_origin = default_origins
        .first()
        .map(String::as_str)
        .ok_or("expected default local Studio CORS origin")?;
    let allowed_resp = client
        .get(format!("http://{addr}/healthz"))
        .header(ORIGIN, dev_origin)
        .send()
        .await?;
    assert_eq!(allowed_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        allowed_resp
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some(dev_origin)
    );

    let blocked_resp = client
        .get(format!("http://{addr}/healthz"))
        .header(ORIGIN, "https://untrusted.example")
        .send()
        .await?;
    assert!(
        blocked_resp
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
    let _ = bridge.stop().await;

    let custom_bridge = LocalHttpBridge::with_cors_allowed_origins(vec![
        "https://studio.local:8443/".to_owned(),
    ])?;
    custom_bridge.set_upstream(Some(SidecarUpstream {
        base_url: upstream_url,
        session_token: "test-session-token".to_owned(),
        external_bridge_bearer_key: None,
    }));
    assert_eq!(
        custom_bridge.cors_allowed_origins(),
        vec!["https://studio.local:8443"]
    );
    let custom_status = custom_bridge.start("127.0.0.1:0").await?;
    let custom_addr = custom_status
        .listen_addr
        .ok_or("expected listen_addr on custom bridge")?;
    let custom_resp = client
        .get(format!("http://{custom_addr}/healthz"))
        .header(ORIGIN, "https://studio.local:8443")
        .send()
        .await?;
    assert_eq!(
        custom_resp
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.local:8443")
    );
    let _ = custom_bridge.stop().await;
    let _ = shutdown_tx.send(());
    Ok(())
}
