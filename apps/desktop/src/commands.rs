use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tauri::{AppHandle, Manager, RunEvent, State, WebviewWindow};
use tauri_plugin_dialog::DialogExt;
use tokio::sync::oneshot;

use crate::diagnostics::build_diagnostics_json;
use crate::sidecar::{SidecarConnectionInfo, SidecarStatusSnapshot};
use crate::studio_config::{
    ConnectionMode, DesktopPreferences, HardwarePreferences, ThemePreference,
    default_studio_config_path,
};
use crate::tcp_bridge::LocalHttpBridgeStatus;
use crate::{DesktopRuntime, DesktopRuntimeState};

const STUDIO_CONFIG_FILENAME: &str = "studio.toml";
const MAIN_WINDOW_LABEL: &str = "main";

fn ensure_main_window(window: &WebviewWindow) -> Result<(), String> {
    if window.label() != MAIN_WINDOW_LABEL {
        return Err(format!(
            "desktop command is restricted to the '{}' window",
            MAIN_WINDOW_LABEL
        ));
    }
    Ok(())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_desktop_state(
    window: WebviewWindow,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    ensure_main_window(&window)?;
    Ok(state.runtime_state())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_set_connection_mode(
    window: WebviewWindow,
    mode: ConnectionMode,
    remote_base_url: Option<String>,
    remote_api_key: Option<String>,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    ensure_main_window(&window)?;
    state
        .set_connection_mode(mode, remote_base_url, remote_api_key)
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_toggle_local_http(
    window: WebviewWindow,
    enable: bool,
    listen_addr: Option<String>,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<LocalHttpBridgeStatus, String> {
    ensure_main_window(&window)?;
    state
        .toggle_local_http(enable, listen_addr)
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_theme(
    window: WebviewWindow,
    theme: ThemePreference,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopPreferences, String> {
    ensure_main_window(&window)?;
    state
        .config_store
        .set_theme(theme)
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_hardware_config(
    window: WebviewWindow,
    hardware: HardwarePreferences,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    ensure_main_window(&window)?;
    state
        .config_store
        .set_hardware_config(hardware)
        .map_err(|err| err.to_string())?;
    Ok(state.runtime_state())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_set_auto_start_http(
    window: WebviewWindow,
    enabled: bool,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<DesktopRuntimeState, String> {
    ensure_main_window(&window)?;
    state
        .config_store
        .set_auto_start_http(enabled)
        .map_err(|err| err.to_string())?;
    Ok(state.runtime_state())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_record_scan_dir(
    window: WebviewWindow,
    dir: String,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<(), String> {
    ensure_main_window(&window)?;
    state.config_store.record_scan_dir(&dir);
    Ok(())
}

#[tauri::command(rename_all = "snake_case")]
pub fn prism_sidecar_status(
    window: WebviewWindow,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<SidecarStatusSnapshot, String> {
    ensure_main_window(&window)?;
    Ok(state.sidecar.status_snapshot())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_restart_sidecar(
    window: WebviewWindow,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<SidecarStatusSnapshot, String> {
    ensure_main_window(&window)?;
    state
        .restart_sidecar()
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_get_sidecar_connection(
    window: WebviewWindow,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<SidecarConnectionInfo, String> {
    ensure_main_window(&window)?;
    state
        .get_sidecar_connection()
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_pick_directory(
    window: WebviewWindow,
    title: Option<String>,
    app: AppHandle,
) -> Result<Option<String>, String> {
    ensure_main_window(&window)?;
    let (tx, rx) = oneshot::channel::<Option<String>>();
    let mut dialog = app.dialog().file();
    if let Some(ref t) = title
        && !t.trim().is_empty()
    {
        dialog = dialog.set_title(t.trim());
    }
    dialog.pick_folder(move |picked| {
        let path_str = picked
            .and_then(|fp| fp.into_path().ok())
            .map(|p| p.display().to_string());
        let _ = tx.send(path_str);
    });
    rx.await
        .map_err(|err| format!("directory picker cancelled unexpectedly: {err}"))
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_pick_file(
    window: WebviewWindow,
    title: Option<String>,
    extensions: Option<Vec<String>>,
    app: AppHandle,
) -> Result<Option<String>, String> {
    ensure_main_window(&window)?;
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
        let path_str = picked
            .and_then(|fp| fp.into_path().ok())
            .map(|p| p.display().to_string());
        let _ = tx.send(path_str);
    });
    rx.await
        .map_err(|err| format!("file picker cancelled unexpectedly: {err}"))
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_save_file(
    window: WebviewWindow,
    title: Option<String>,
    default_name: Option<String>,
    extensions: Option<Vec<String>>,
    app: AppHandle,
) -> Result<Option<String>, String> {
    ensure_main_window(&window)?;
    let (tx, rx) = oneshot::channel::<Option<String>>();
    let mut dialog = app.dialog().file();
    if let Some(ref t) = title
        && !t.trim().is_empty()
    {
        dialog = dialog.set_title(t.trim());
    }
    if let Some(ref name) = default_name
        && !name.trim().is_empty()
    {
        dialog = dialog.set_file_name(name.trim());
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
    dialog.save_file(move |picked| {
        let path_str = picked
            .and_then(|fp| fp.into_path().ok())
            .map(|p| p.display().to_string());
        let _ = tx.send(path_str);
    });
    rx.await
        .map_err(|err| format!("save file dialog cancelled unexpectedly: {err}"))
}

#[tauri::command(rename_all = "snake_case")]
pub async fn prism_export_diagnostics(
    window: WebviewWindow,
    state: State<'_, Arc<DesktopRuntime>>,
) -> Result<String, String> {
    ensure_main_window(&window)?;
    build_diagnostics_json(&state)
        .await
        .map_err(|err| err.to_string())
}

/// Launches the Tauri 2 desktop shell supervising the standalone `prism serve` sidecar.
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
            let runtime_for_boot = Arc::clone(&runtime);
            tauri::async_runtime::spawn(async move {
                if let Err(err) = runtime_for_boot.start().await {
                    tracing::error!(error = %err, "initial prism sidecar startup failed; GUI remains active for recovery");
                }
            });
            app.manage(runtime);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            prism_desktop_state,
            prism_set_connection_mode,
            prism_toggle_local_http,
            prism_set_theme,
            prism_set_hardware_config,
            prism_set_auto_start_http,
            prism_record_scan_dir,
            prism_sidecar_status,
            prism_restart_sidecar,
            prism_get_sidecar_connection,
            prism_pick_directory,
            prism_pick_file,
            prism_save_file,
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
            tauri::async_runtime::block_on(async move {
                runtime.shutdown().await;
            });
        }
    });
}
