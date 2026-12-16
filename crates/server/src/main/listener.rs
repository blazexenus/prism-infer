//! TCP and Unix-domain socket listener binding, `0600` permissions, and graceful drain.

#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;

use prism_server::adapter::cli::CliError;
#[cfg(unix)]
use prism_server::domain::ServerError;

#[cfg(unix)]
pub(crate) struct UdsSocketGuard {
    path: PathBuf,
}

#[cfg(unix)]
impl Drop for UdsSocketGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(unix)]
pub(crate) fn bind_unix_listener(
    path: &Path,
) -> Result<(tokio::net::UnixListener, UdsSocketGuard), CliError> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(ServerError::Config(format!(
                    "refusing to overwrite non-socket file at server.uds_path '{}'",
                    path.display()
                ))
                .into());
            }
            if std::os::unix::net::UnixStream::connect(path).is_ok() {
                return Err(ServerError::Config(format!(
                    "server.uds_path '{}' is already in use by an active listener",
                    path.display()
                ))
                .into());
            }
            std::fs::remove_file(path)?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }

    let listener = tokio::net::UnixListener::bind(path)?;
    let guard = UdsSocketGuard {
        path: path.to_path_buf(),
    };
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok((listener, guard))
}

pub(crate) async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %err, "failed to install Ctrl+C signal handler");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to install SIGTERM signal handler");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

pub(crate) async fn serve_with_graceful_drain<F>(
    listener: tokio::net::TcpListener,
    #[cfg(unix)] uds_listener: Option<tokio::net::UnixListener>,
    router: axum::Router,
    drain_timeout_secs: u64,
    shutdown: F,
) -> Result<(), CliError>
where
    F: std::future::Future<Output = ()>,
{
    use std::future::IntoFuture;

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let tcp_rx = shutdown_rx.clone();
    let tcp_serve = axum::serve(listener, router.clone())
        .with_graceful_shutdown(async move {
            let mut rx = tcp_rx;
            let _ = rx.wait_for(|&stopped| stopped).await;
        })
        .into_future();

    #[cfg(unix)]
    let serve_fut = async move {
        if let Some(uds) = uds_listener {
            let uds_rx = shutdown_rx;
            let uds_serve = axum::serve(uds, router)
                .with_graceful_shutdown(async move {
                    let mut rx = uds_rx;
                    let _ = rx.wait_for(|&stopped| stopped).await;
                })
                .into_future();
            tokio::try_join!(tcp_serve, uds_serve).map(|((), ())| ())
        } else {
            tcp_serve.await
        }
    };
    #[cfg(not(unix))]
    let serve_fut = tcp_serve;

    let mut serve_fut = std::pin::pin!(serve_fut);
    tokio::select! {
        res = &mut serve_fut => {
            res?;
        }
        () = shutdown => {
            tracing::info!(
                drain_timeout_secs,
                "shutdown signal received, draining active requests"
            );
            let _ = shutdown_tx.send(true);
            match tokio::time::timeout(
                std::time::Duration::from_secs(drain_timeout_secs),
                &mut serve_fut,
            )
            .await
            {
                Ok(res) => res?,
                Err(_) => {
                    tracing::warn!(
                        drain_timeout_secs,
                        "graceful drain timeout elapsed, forcing shutdown"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;

    use prism_engine::runtime::pool::ModelPool;
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, HardwareConfig};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;
    use prism_server::adapter::http::{AppState, build_router};

    #[tokio::test]
    async fn unix_uds_listener_sets_0600_cleans_stale_socket_and_drains_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let regular_file = tmp.path().join("not-a-socket.txt");
        std::fs::write(&regular_file, b"keep-me")?;
        assert!(bind_unix_listener(&regular_file).is_err());
        assert_eq!(std::fs::read(&regular_file)?, b"keep-me");

        let sock_path = tmp.path().join("nested").join("prism.sock");
        std::fs::create_dir_all(sock_path.parent().ok_or("missing parent")?)?;
        let stale_listener = std::os::unix::net::UnixListener::bind(&sock_path)?;
        drop(stale_listener);
        assert!(sock_path.exists());

        let (uds_listener, uds_guard) = bind_unix_listener(&sock_path)?;
        let mode = std::fs::metadata(&sock_path)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let tcp_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
        let router = build_router(AppState::new(pool, 1, 4, 1_000));
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();

        let server_task = tokio::spawn(async move {
            let _guard = uds_guard;
            serve_with_graceful_drain(
                tcp_listener,
                Some(uds_listener),
                router,
                2,
                async move {
                    let _ = rx.await;
                },
            )
            .await
        });

        let mut stream = tokio::net::UnixStream::connect(&sock_path).await?;
        stream
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await?;
        let text = String::from_utf8_lossy(&raw);
        assert!(text.starts_with("HTTP/1.1 200 OK"), "unexpected UDS response: {text}");

        let _ = tx.send(());
        let serve_res = server_task.await?;
        assert!(serve_res.is_ok(), "graceful drain failed: {serve_res:?}");
        assert!(!sock_path.exists(), "UDS socket file must be removed on shutdown");
        Ok(())
    }
}
