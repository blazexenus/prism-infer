use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::DesktopError;

#[cfg(unix)]
static UDS_SEQ: AtomicU64 = AtomicU64::new(0);

#[must_use]
pub fn sidecar_binary_filename() -> &'static str {
    if cfg!(windows) {
        "prism.exe"
    } else {
        "prism"
    }
}

pub(super) fn current_exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

pub(super) fn read_non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::vars_os()
        .find_map(|(k, v)| (k == key && !v.is_empty()).then(|| PathBuf::from(v)))
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(path) {
            return (meta.permissions().mode() & 0o111) != 0;
        }
        false
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolves the `prism` sidecar executable in strict precedence:
/// 1. Tauri `resource_dir` / `resource_dir/sidecar` / `exe_dir` sibling `prism` (`prism.exe`)
/// 2. Explicit `override_bin` / `PRISM_SIDECAR_BIN`
/// 3. Cargo sibling `target/{debug,release}/prism` (`CARGO_TARGET_DIR` or ancestor `target`)
/// 4. `PATH` lookup
pub fn resolve_sidecar_bin(
    exe_dir: Option<&Path>,
    resource_dir: Option<&Path>,
    override_bin: Option<&Path>,
    env_bin: Option<&Path>,
) -> Result<PathBuf, DesktopError> {
    let bin_name = sidecar_binary_filename();

    if let Some(explicit) = override_bin.filter(|p| !p.as_os_str().is_empty()) {
        if is_executable_file(explicit) {
            return Ok(explicit.to_path_buf());
        }
        return Err(DesktopError::Sidecar(format!(
            "configured sidecar binary override is missing or not executable: {}",
            explicit.display()
        )));
    }

    let mut bundled_candidates = Vec::new();
    if let Some(res) = resource_dir.filter(|p| !p.as_os_str().is_empty()) {
        bundled_candidates.push(res.join(bin_name));
        bundled_candidates.push(res.join("sidecar").join(bin_name));
    }
    if let Some(exe) = exe_dir.filter(|p| !p.as_os_str().is_empty()) {
        bundled_candidates.push(exe.join(bin_name));
    }
    for candidate in bundled_candidates {
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }

    if let Some(env_path) = env_bin.filter(|p| !p.as_os_str().is_empty()) {
        if is_executable_file(env_path) {
            return Ok(env_path.to_path_buf());
        }
        return Err(DesktopError::Sidecar(format!(
            "PRISM_SIDECAR_BIN points to missing or non-executable file: {}",
            env_path.display()
        )));
    }

    let mut target_candidates = Vec::new();
    if let Some(exe) = exe_dir.filter(|p| !p.as_os_str().is_empty()) {
        if let Some(parent) = exe.parent() {
            target_candidates.push(parent.join(bin_name));
        }
        for ancestor in exe.ancestors() {
            if ancestor.file_name().is_some_and(|n| n == "target") {
                target_candidates.push(ancestor.join("debug").join(bin_name));
                target_candidates.push(ancestor.join("release").join(bin_name));
                break;
            }
        }
    }
    if let Some(cargo_target) = read_non_empty_env_path("CARGO_TARGET_DIR") {
        target_candidates.push(cargo_target.join("debug").join(bin_name));
        target_candidates.push(cargo_target.join("release").join(bin_name));
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let target_dir = ancestor.join("target");
            if target_dir.is_dir() {
                target_candidates.push(target_dir.join("debug").join(bin_name));
                target_candidates.push(target_dir.join("release").join(bin_name));
                break;
            }
        }
    }
    for candidate in target_candidates {
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }

    if let Some(path_env) = read_non_empty_env_path("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join(bin_name);
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
        }
    }

    Err(DesktopError::Sidecar(format!(
        "could not locate '{bin_name}' sidecar executable in resource dir, exe dir, PRISM_SIDECAR_BIN, target/{{debug,release}}, or PATH"
    )))
}

pub(super) fn allocate_ephemeral_loopback_port() -> Result<u16, DesktopError> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|err| {
        DesktopError::Sidecar(format!("failed to probe ephemeral loopback port: {err}"))
    })?;
    let port = listener
        .local_addr()
        .map_err(|err| DesktopError::Sidecar(format!("failed to inspect ephemeral port: {err}")))?
        .port();
    drop(listener);
    Ok(port)
}

#[cfg(unix)]
pub(super) fn allocate_unix_socket_path() -> Option<PathBuf> {
    let seq = UDS_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let filename = format!("prism-sc-{pid}-{seq}.sock");
    let temp_candidate = std::env::temp_dir().join(&filename);
    if temp_candidate.as_os_str().len() < 96 {
        return Some(temp_candidate);
    }
    let fallback = PathBuf::from("/tmp").join(filename);
    (fallback.as_os_str().len() < 96).then_some(fallback)
}

#[cfg(not(unix))]
pub(super) fn allocate_unix_socket_path() -> Option<PathBuf> {
    None
}

pub(super) fn remove_uds_if_present(path: Option<&Path>) {
    if let Some(p) = path
        && p.exists()
    {
        let _ = std::fs::remove_file(p);
    }
}
