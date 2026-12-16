use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, RunEvent, State};
use tauri_plugin_dialog::DialogExt;
use tokio::sync::oneshot;

use crate::DesktopRuntimeState;
use crate::diagnostics::build_diagnostics_json;
use crate::http_ipc::{HttpIpcFrame, HttpIpcRequest};
use crate::studio_config::{
    ConnectionMode, DesktopPreferences, HardwarePreferences, ThemePreference,
    default_studio_config_path,
};
use crate::tcp_bridge::LocalHttpBridgeStatus;
use crate::{DesktopError, DesktopRuntime};

const STUDIO_CONFIG_FILENAME: &str = "studio.toml";

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_http_ipc(
    req: HttpIpcRequest,
    on_frame: Channel<HttpIpcFrame>,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<(), String> {
    state
        .gateway
        .execute(req, |frame| {
            on_frame.send(frame).map_err(|err| DesktopError::HttpIpc {
                code: "ipc_channel_send_failed",
                message: format!("failed to send HttpIpcFrame on Tauri channel: {err}"),
            })
        })
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_http_abort(request_id: String, state: State<'_, Arc<DesktopRuntime>>) -> bool {
    state.gateway.abort_request(&request_id)
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_desktop_state(state: State<'_, Arc<DesktopRuntime>>) -> DesktopRuntimeState {
    state.runtime_state()
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_connection_mode(
    mode: ConnectionMode,
    remote_base_url: Option<String>,
    remote_api_key: Option<String>,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    state
        .gateway
        .set_connection_mode(mode, remote_base_url, remote_api_key)
        .map_err(|err| err.to_string())?;
    Ok(state.runtime_state())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_toggle_local_http(
    enable: bool,
    listen_addr: Option<String>,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<LocalHttpBridgeStatus, String> {
    if !enable {
        return Ok(state.bridge.stop().await);
    }

    let effective_listen = match listen_addr
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(addr) => {
            state
                .gateway
                .set_local_http_listen(addr.to_owned())
                .map_err(|err| err.to_string())?;
            addr.to_owned()
        }
        None => state.gateway.preferences().local_http_listen,
    };

    state
        .bridge
        .start(&effective_listen)
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_theme(
    theme: ThemePreference,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopPreferences, String> {
    state
        .gateway
        .set_theme(theme)
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_hardware_config(
    hardware: HardwarePreferences,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    state
        .gateway
        .set_hardware_config(hardware)
        .map_err(|err| err.to_string())?;
    Ok(state.runtime_state())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_auto_start_http(
    enabled: bool,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    state
        .gateway
        .set_auto_start_http(enabled)
        .map_err(|err| err.to_string())?;
    Ok(state.runtime_state())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_pick_directory(
    title: Option<String>,
    app: AppHandle,
) -> Result<Option<String>, String> {
    let (tx, rx) = oneshot::channel::<Option<String>>();
    let mut dialog = app.dialog().file();
    if let Some(ref t) = title
        && !t.trim().is_empty()
    {
        dialog = dialog.set_title(t.trim());
    }
    dialog.pick_folder(move |picked| {
        let path_str = picked.and_then(|fp| fp.into_path().ok()).map(|p| p.display().to_string());
        let _ = tx.send(path_str);
    });
    rx.await
        .map_err(|err| format!("directory picker cancelled unexpectedly: {err}"))
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_pick_file(
    title: Option<String>,
    extensions: Option<Vec<String>>,
    app: AppHandle,
) -> Result<Option<String>, String> {
    let (tx, rx) = oneshot::channel::<Option<String>>();
    let mut dialog = app.dialog().file();
    if let Some(ref t) = title
        && !t.trim().is_empty()
    {
        dialog = dialog.set_title(t.trim());
    }
    if let Some(ref exts) = extensions {
        let cleaned: Vec<&str> = exts
            .iter()
            .map(|e| e.trim().trim_start_matches('.'))
            .filter(|e| !e.is_empty())
            .collect();
        if !cleaned.is_empty() {
            dialog = dialog.add_filter("Allowed Files", &cleaned);
        }
    }
    dialog.pick_file(move |picked| {
        let path_str = picked.and_then(|fp| fp.into_path().ok()).map(|p| p.display().to_string());
        let _ = tx.send(path_str);
    });
    rx.await
        .map_err(|err| format!("file picker cancelled unexpectedly: {err}"))
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_export_diagnostics(state: State<'_, Arc<DesktopRuntime>>) -> Result<String, String> {
    build_diagnostics_json(&state.gateway, &state.bridge).map_err(|err| err.to_string())
}

/// Launches the Tauri 2 desktop shell and binds all `prism_*` IPC commands.
pub fn run_desktop_shell() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let app_result = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let config_path = app.path().app_config_dir().map_or_else(
                |_| default_studio_config_path(),
                |dir| dir.join(STUDIO_CONFIG_FILENAME),
            );
            let resource_dir = app.path().resource_dir().ok();
            let runtime = Arc::new(
                DesktopRuntime::initialize_with_resource_dir(config_path, resource_dir)
                    .map_err(|err| std::io::Error::other(err.to_string()))?,
            );
            let runtime_for_sup = Arc::clone(&runtime);
            tauri::async_runtime::spawn(async move {
                runtime_for_sup.ensure_supervisor_started();
            });
            let prefs = runtime.gateway.preferences();
            if prefs.auto_start_http {
                let bridge = Arc::clone(&runtime.bridge);
                let listen_addr = prefs.local_http_listen;
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = bridge.start(&listen_addr).await {
                        tracing::warn!(listen = %listen_addr, error = %err, "auto_start_http failed");
                    }
                });
            }
            app.manage(runtime);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            prism_http_ipc,
            prism_http_abort,
            prism_desktop_state,
            prism_set_connection_mode,
            prism_toggle_local_http,
            prism_set_theme,
            prism_set_hardware_config,
            prism_set_auto_start_http,
            prism_pick_directory,
            prism_pick_file,
            prism_export_diagnostics,
        ])
        .build(tauri::generate_context!());

    let app = match app_result {
        Ok(app) => app,
        Err(err) => {
            tracing::error!(error = %err, "failed to initialize Prism Infer Tauri desktop shell");
            std::process::exit(1);
        }
    };

    let shutting_down = Arc::new(AtomicBool::new(false));
    app.run(move |app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit)
            && !shutting_down.swap(true, Ordering::SeqCst)
        {
            let runtime = Arc::clone(&*app_handle.state::<Arc<DesktopRuntime>>());
            runtime.shutdown();
            tauri::async_runtime::block_on(async move {
                let _ = runtime.bridge.stop().await;
            });
        }
    });
}
