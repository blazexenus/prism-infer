use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_protocol::{AccelBackend, HardwareConfig, ServerConfig};
use serde::{Deserialize, Serialize};

use crate::DesktopError;

static TMP_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

pub const DEFAULT_LISTEN_HOST: &str = "127.0.0.1";
pub const DEFAULT_LISTEN_PORT: u16 = 18100;
pub const MAX_RECENT_SCAN_DIRS: usize = 8;
pub const DEFAULT_VRAM_UTILIZATION_CAP: f64 = 0.92;
pub const MIN_VRAM_UTILIZATION_CAP: f64 = 0.2;
pub const MAX_VRAM_UTILIZATION_CAP: f64 = 0.98;
pub const DEFAULT_RADIX_L2_PINNED_GB: u64 = 8;

const STUDIO_APP_DIR_NAME: &str = "prism-infer";
const STUDIO_CONFIG_FILENAME: &str = "studio.toml";
const HAL_SUBDIR_NAME: &str = "hal";

/// Active connection target for the Prism desktop shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionMode {
    #[default]
    LocalEngine,
    RemoteDaemon,
}

/// UI monochrome surface theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemePreference {
    #[default]
    System,
    Light,
    Dark,
}

/// Persisted hardware & cache preferences stored under `[hardware]` in `studio.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwarePreferences {
    #[serde(default)]
    pub accel_backend: AccelBackend,
    #[serde(default = "default_vram_utilization_cap")]
    pub vram_utilization_cap: f64,
    #[serde(default = "default_radix_l2_pinned_gb")]
    pub radix_l2_pinned_gb: u64,
    #[serde(default)]
    pub prism_cache_dir: String,
    #[serde(default)]
    pub hal_plugin_dir: String,
}

impl Default for HardwarePreferences {
    fn default() -> Self {
        Self {
            accel_backend: AccelBackend::Auto,
            vram_utilization_cap: default_vram_utilization_cap(),
            radix_l2_pinned_gb: default_radix_l2_pinned_gb(),
            prism_cache_dir: String::new(),
            hal_plugin_dir: String::new(),
        }
    }
}

impl HardwarePreferences {
    /// Maps persisted desktop hardware preferences onto `prism_protocol::HardwareConfig`.
    #[must_use]
    pub fn to_hardware_config(&self) -> HardwareConfig {
        let mut cfg = HardwareConfig {
            accel_backend: self.accel_backend,
            vram_utilization_cap: self.vram_utilization_cap,
            radix_l2_pinned_gb: self.radix_l2_pinned_gb,
            ..HardwareConfig::default()
        };
        let cache_dir = self.prism_cache_dir.trim();
        if !cache_dir.is_empty() {
            cfg.prism_cache_dir = cache_dir.to_owned();
        }
        let plugin_dir = self.hal_plugin_dir.trim();
        if !plugin_dir.is_empty() {
            cfg.hal_plugin_dir = plugin_dir.to_owned();
        }
        cfg
    }

    /// Maps persisted desktop hardware preferences onto `prism_protocol::HardwareConfig`,
    /// dynamically discovering the HAL plugin directory
    /// (`explicit config -> resource_dir/hal -> resource_dir -> exe_dir/hal -> exe_dir -> PRISM_HAL_DIR -> system default`)
    /// when `hal_plugin_dir` is empty.
    #[must_use]
    pub fn to_hardware_config_with_resource_discovery(
        &self,
        exe_dir: Option<&Path>,
        resource_dir: Option<&Path>,
        env_hal_dir: Option<&Path>,
    ) -> HardwareConfig {
        let mut cfg = self.to_hardware_config();
        if !self.hal_plugin_dir.trim().is_empty() {
            return cfg;
        }

        let mut candidates: Vec<PathBuf> = Vec::with_capacity(6);
        if let Some(res) = resource_dir.filter(|p| !p.as_os_str().is_empty()) {
            candidates.push(res.join(HAL_SUBDIR_NAME));
            candidates.push(res.to_path_buf());
        }
        if let Some(exe) = exe_dir.filter(|p| !p.as_os_str().is_empty()) {
            candidates.push(exe.join(HAL_SUBDIR_NAME));
            candidates.push(exe.to_path_buf());
        }
        if let Some(env_dir) = env_hal_dir.filter(|p| !p.as_os_str().is_empty()) {
            candidates.push(env_dir.to_path_buf());
        }
        let default_dir = Path::new(prism_protocol::DEFAULT_HAL_PLUGIN_DIR);
        if !default_dir.as_os_str().is_empty() {
            candidates.push(default_dir.to_path_buf());
        }

        let resolved = candidates
            .iter()
            .find(|dir| dir_has_any_hal_plugin(dir, self.accel_backend))
            .cloned()
            .or_else(|| candidates.into_iter().find(|dir| dir.is_dir()));

        if let Some(dir) = resolved {
            cfg.hal_plugin_dir = dir.to_string_lossy().into_owned();
        }
        cfg
    }

    /// Maps persisted desktop hardware preferences onto `prism_protocol::HardwareConfig`,
    /// dynamically discovering the HAL plugin directory (`explicit config -> exe_dir/hal -> exe_dir -> PRISM_HAL_DIR -> system default`)
    /// when `hal_plugin_dir` is empty.
    #[must_use]
    pub fn to_hardware_config_with_discovery(
        &self,
        exe_dir: Option<&Path>,
        env_hal_dir: Option<&Path>,
    ) -> HardwareConfig {
        self.to_hardware_config_with_resource_discovery(exe_dir, None, env_hal_dir)
    }
}

/// Returns the primary HAL plugin filename for `backend` on the current platform.
#[must_use]
pub fn hal_plugin_filename(backend: AccelBackend) -> Option<&'static str> {
    let suffix = match backend {
        AccelBackend::Cuda => "cuda",
        AccelBackend::Rocm => "rocm",
        AccelBackend::Cann => "cann",
        AccelBackend::Vulkan => "vulkan",
        AccelBackend::Auto | AccelBackend::Metal | AccelBackend::Cpu => return None,
    };
    Some(if cfg!(target_os = "windows") {
        match suffix {
            "cuda" => "prism_hal_cuda.dll",
            "rocm" => "prism_hal_rocm.dll",
            "cann" => "prism_hal_cann.dll",
            _ => "prism_hal_vulkan.dll",
        }
    } else if cfg!(target_os = "macos") {
        match suffix {
            "cuda" => "libprism_hal_cuda.dylib",
            "rocm" => "libprism_hal_rocm.dylib",
            "cann" => "libprism_hal_cann.dylib",
            _ => "libprism_hal_vulkan.dylib",
        }
    } else {
        match suffix {
            "cuda" => "libprism_hal_cuda.so",
            "rocm" => "libprism_hal_rocm.so",
            "cann" => "libprism_hal_cann.so",
            _ => "libprism_hal_vulkan.so",
        }
    })
}

fn extra_hal_plugin_filenames(backend: AccelBackend) -> &'static [&'static str] {
    match backend {
        AccelBackend::Cuda => {
            if cfg!(target_os = "windows") {
                &[
                    "prism_hal_cuda13.dll",
                    "prism_hal_cuda12.dll",
                    "libprism_hal_cuda.dll",
                ]
            } else if cfg!(target_os = "macos") {
                &[]
            } else {
                &["libprism_hal_cuda13.so", "libprism_hal_cuda12.so"]
            }
        }
        AccelBackend::Rocm if cfg!(target_os = "windows") => &["libprism_hal_rocm.dll"],
        AccelBackend::Cann if cfg!(target_os = "windows") => &["libprism_hal_cann.dll"],
        AccelBackend::Vulkan if cfg!(target_os = "windows") => &["libprism_hal_vulkan.dll"],
        _ => &[],
    }
}

fn dir_has_any_hal_plugin(dir: &Path, backend: AccelBackend) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let backends: &[AccelBackend] = match backend {
        AccelBackend::Auto => &[
            AccelBackend::Cuda,
            AccelBackend::Rocm,
            AccelBackend::Cann,
            AccelBackend::Vulkan,
        ],
        _ => std::slice::from_ref(&backend),
    };
    backends.iter().any(|&b| {
        hal_plugin_filename(b).is_some_and(|fname| dir.join(fname).is_file())
            || extra_hal_plugin_filenames(b)
                .iter()
                .any(|fname| dir.join(fname).is_file())
    })
}

/// Minimal persisted desktop preferences stored in OS `app_config_dir/studio.toml`.
///
/// Strictly forbids unknown fields and never stores plaintext API keys or chat history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesktopPreferences {
    #[serde(default)]
    pub connection_mode: ConnectionMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_base_url: Option<String>,
    #[serde(default = "default_local_http_listen")]
    pub local_http_listen: String,
    #[serde(default)]
    pub auto_start_http: bool,
    #[serde(default)]
    pub theme: ThemePreference,
    #[serde(default)]
    pub recent_scan_dirs: Vec<String>,
    #[serde(default)]
    pub hardware: HardwarePreferences,
}

impl Default for DesktopPreferences {
    fn default() -> Self {
        Self {
            connection_mode: ConnectionMode::LocalEngine,
            remote_base_url: None,
            local_http_listen: default_local_http_listen(),
            auto_start_http: false,
            theme: ThemePreference::System,
            recent_scan_dirs: Vec::new(),
            hardware: HardwarePreferences::default(),
        }
    }
}

#[derive(Serialize)]
struct SidecarEngineToml<'a> {
    server: &'a ServerConfig,
    hardware: &'a HardwareConfig,
}

/// Builds a secret-free `engine.toml` document for the managed `prism serve` sidecar.
pub fn build_sidecar_engine_toml(
    hardware: &HardwareConfig,
    listen_addr: &str,
    uds_path: Option<&str>,
    cors_allowed_origins: &[String],
) -> Result<String, DesktopError> {
    let server = ServerConfig {
        listen: listen_addr.trim().to_owned(),
        uds_path: uds_path.unwrap_or("").trim().to_owned(),
        cors_allowed_origins: cors_allowed_origins.to_vec(),
        ..ServerConfig::default()
    };
    let doc = SidecarEngineToml {
        server: &server,
        hardware,
    };
    toml::to_string_pretty(&doc)
        .map_err(|err| DesktopError::Config(format!("failed to serialize sidecar engine.toml: {err}")))
}

/// Atomically writes the generated secret-free sidecar `engine.toml` to `path`.
pub fn write_sidecar_engine_toml(
    path: &Path,
    hardware: &HardwareConfig,
    listen_addr: &str,
    uds_path: Option<&str>,
    cors_allowed_origins: &[String],
) -> Result<(), DesktopError> {
    let serialized =
        build_sidecar_engine_toml(hardware, listen_addr, uds_path, cors_allowed_origins)?;
    atomic_write_string(path, "sidecar.engine.toml", &serialized)
}

#[must_use]
pub const fn default_vram_utilization_cap() -> f64 {
    DEFAULT_VRAM_UTILIZATION_CAP
}

#[must_use]
pub const fn default_radix_l2_pinned_gb() -> u64 {
    DEFAULT_RADIX_L2_PINNED_GB
}

/// Validates desktop hardware preferences (ensuring `vram_utilization_cap` is finite and in `0.2..=0.98`).
pub fn validate_hardware_preferences(hw: &HardwarePreferences) -> Result<(), DesktopError> {
    if !hw.vram_utilization_cap.is_finite()
        || !(MIN_VRAM_UTILIZATION_CAP..=MAX_VRAM_UTILIZATION_CAP).contains(&hw.vram_utilization_cap)
    {
        return Err(DesktopError::InvalidInput(format!(
            "vram_utilization_cap must be between {MIN_VRAM_UTILIZATION_CAP} and {MAX_VRAM_UTILIZATION_CAP}, got {}",
            hw.vram_utilization_cap
        )));
    }
    Ok(())
}

#[must_use]
pub fn default_local_http_listen() -> String {
    format!("{DEFAULT_LISTEN_HOST}:{DEFAULT_LISTEN_PORT}")
}

/// Resolves the OS-standard `studio.toml` path without writing to the install directory.
#[must_use]
pub fn default_studio_config_path() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join(STUDIO_APP_DIR_NAME).join(STUDIO_CONFIG_FILENAME)
}

/// Normalizes preferences in-place (listen address fallback + deduped recent scan dirs capped at 8).
pub fn normalize_preferences(prefs: &mut DesktopPreferences) {
    if prefs.local_http_listen.trim().is_empty() {
        prefs.local_http_listen = default_local_http_listen();
    } else {
        prefs.local_http_listen = prefs.local_http_listen.trim().to_owned();
    }

    prefs.remote_base_url = prefs
        .remote_base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_owned());

    let mut deduped: Vec<String> = Vec::with_capacity(MAX_RECENT_SCAN_DIRS);
    for raw in &prefs.recent_scan_dirs {
        let clean = raw.trim();
        if clean.is_empty() || deduped.iter().any(|existing| existing == clean) {
            continue;
        }
        deduped.push(clean.to_owned());
        if deduped.len() >= MAX_RECENT_SCAN_DIRS {
            break;
        }
    }
    prefs.recent_scan_dirs = deduped;
    prefs.hardware.prism_cache_dir = prefs.hardware.prism_cache_dir.trim().to_owned();
    prefs.hardware.hal_plugin_dir = prefs.hardware.hal_plugin_dir.trim().to_owned();
}

/// Validates and normalizes a remote `prism` base URL (`http://` or `https://`, no embedded credentials).
pub fn validate_remote_base_url(raw: &str) -> Result<String, DesktopError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(DesktopError::InvalidInput(
            "remote_base_url cannot be empty".to_owned(),
        ));
    }
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|err| DesktopError::InvalidInput(format!("invalid remote_base_url: {err}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(DesktopError::InvalidInput(
            "remote_base_url must use http:// or https://".to_owned(),
        ));
    }
    if !parsed.has_host() {
        return Err(DesktopError::InvalidInput(
            "remote_base_url must include a valid host".to_owned(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(DesktopError::InvalidInput(
            "remote_base_url must not embed credentials".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(DesktopError::InvalidInput(
            "remote_base_url must not contain query parameters or fragments".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Extracts a sanitized `scheme://host[:port]` label for diagnostics without path/query/userinfo.
#[must_use]
pub fn sanitize_remote_host_label(raw: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(raw.trim()).ok()?;
    let host = parsed.host_str()?;
    Some(match parsed.port() {
        Some(port) => format!("{}://{host}:{port}", parsed.scheme()),
        None => format!("{}://{host}", parsed.scheme()),
    })
}

/// Prepends `dir` to `recent_scan_dirs`, deduplicating and capping at [`MAX_RECENT_SCAN_DIRS`].
pub fn record_recent_scan_dir(prefs: &mut DesktopPreferences, dir: &str) {
    let clean = dir.trim();
    if clean.is_empty() {
        return;
    }
    prefs.recent_scan_dirs.retain(|existing| existing != clean);
    prefs.recent_scan_dirs.insert(0, clean.to_owned());
    prefs.recent_scan_dirs.truncate(MAX_RECENT_SCAN_DIRS);
}

/// Loads `studio.toml` from `path`, returning defaults if the file does not exist yet.
pub fn load_preferences(path: &Path) -> Result<DesktopPreferences, DesktopError> {
    if !path.exists() {
        return Ok(DesktopPreferences::default());
    }
    let raw = std::fs::read_to_string(path)?;
    let mut prefs: DesktopPreferences = toml::from_str(&raw)
        .map_err(|err| DesktopError::Config(format!("invalid studio.toml: {err}")))?;
    normalize_preferences(&mut prefs);
    validate_hardware_preferences(&prefs.hardware)?;
    if let Some(ref remote) = prefs.remote_base_url {
        let normalized = validate_remote_base_url(remote)?;
        prefs.remote_base_url = Some(normalized);
    }
    Ok(prefs)
}

/// Persists `studio.toml` cleanly into `path` (creates parent directories as needed).
pub fn save_preferences(path: &Path, prefs: &DesktopPreferences) -> Result<(), DesktopError> {
    let mut normalized = prefs.clone();
    normalize_preferences(&mut normalized);
    validate_hardware_preferences(&normalized.hardware)?;
    if let Some(ref remote) = normalized.remote_base_url {
        let valid = validate_remote_base_url(remote)?;
        normalized.remote_base_url = Some(valid);
    }
    let serialized = toml::to_string_pretty(&normalized)
        .map_err(|err| DesktopError::Config(format!("failed to serialize studio.toml: {err}")))?;
    atomic_write_string(path, STUDIO_CONFIG_FILENAME, &serialized)
}

fn atomic_write_string(
    path: &Path,
    default_filename: &str,
    content: &str,
) -> Result<(), DesktopError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let seq = TMP_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(default_filename);
    let tmp_name = format!("{file_name}.tmp.{pid}.{seq}");
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    if let Err(err) = std::fs::write(&tmp_path, content) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_roundtrip_and_reject_unknown_fields() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg_path = tmp.path().join("nested").join("studio.toml");
        assert_eq!(load_preferences(&cfg_path)?, DesktopPreferences::default());

        let mut prefs = DesktopPreferences {
            connection_mode: ConnectionMode::RemoteDaemon,
            remote_base_url: Some(format!("https://{DEFAULT_LISTEN_HOST}:8443/")),
            local_http_listen: format!("{DEFAULT_LISTEN_HOST}:18200"),
            auto_start_http: true,
            theme: ThemePreference::Dark,
            recent_scan_dirs: vec![],
            hardware: HardwarePreferences {
                accel_backend: AccelBackend::Cpu,
                vram_utilization_cap: 0.85,
                radix_l2_pinned_gb: 16,
                prism_cache_dir: "  /tmp/prism-cache  ".to_owned(),
                hal_plugin_dir: "  /opt/prism-hal  ".to_owned(),
            },
        };
        for idx in 0..12 {
            record_recent_scan_dir(&mut prefs, &format!("/models/dir-{idx}"));
        }
        save_preferences(&cfg_path, &prefs)?;

        let loaded = load_preferences(&cfg_path)?;
        assert_eq!(loaded.connection_mode, ConnectionMode::RemoteDaemon);
        assert_eq!(
            loaded.remote_base_url.as_deref(),
            Some(format!("https://{DEFAULT_LISTEN_HOST}:8443").as_str())
        );
        assert_eq!(loaded.recent_scan_dirs.len(), MAX_RECENT_SCAN_DIRS);
        assert_eq!(loaded.recent_scan_dirs[0], "/models/dir-11");
        assert_eq!(loaded.hardware.accel_backend, AccelBackend::Cpu);
        assert!((loaded.hardware.vram_utilization_cap - 0.85).abs() < f64::EPSILON);
        assert_eq!(loaded.hardware.radix_l2_pinned_gb, 16);
        assert_eq!(loaded.hardware.prism_cache_dir, "/tmp/prism-cache");
        assert_eq!(loaded.hardware.hal_plugin_dir, "/opt/prism-hal");

        std::fs::write(&cfg_path, "unknown_key = true\n")?;
        assert!(load_preferences(&cfg_path).is_err());
        Ok(())
    }

    #[test]
    fn legacy_studio_toml_without_hardware_loads_defaults() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp = tempfile::tempdir()?;
        let cfg_path = tmp.path().join("studio.toml");
        std::fs::write(
            &cfg_path,
            "connection_mode = \"local_engine\"\nlocal_http_listen = \"127.0.0.1:18100\"\nauto_start_http = false\ntheme = \"dark\"\n",
        )?;
        let loaded = load_preferences(&cfg_path)?;
        assert_eq!(loaded.theme, ThemePreference::Dark);
        assert_eq!(loaded.hardware, HardwarePreferences::default());
        Ok(())
    }

    #[test]
    fn hardware_preferences_rejects_invalid_vram_utilization_cap() {
        for bad_cap in [0.0, 0.19, 0.99, 1.5, -0.5, f64::NAN, f64::INFINITY] {
            let hw = HardwarePreferences {
                vram_utilization_cap: bad_cap,
                ..HardwarePreferences::default()
            };
            let err = validate_hardware_preferences(&hw);
            assert!(
                matches!(err, Err(DesktopError::InvalidInput(_))),
                "expected InvalidInput for cap={bad_cap}"
            );
        }
        let ok = HardwarePreferences {
            vram_utilization_cap: 0.98,
            ..HardwarePreferences::default()
        };
        assert!(validate_hardware_preferences(&ok).is_ok());
    }

    #[test]
    fn hardware_preferences_maps_to_hardware_config() {
        let default_hw = HardwarePreferences::default().to_hardware_config();
        assert_eq!(default_hw, HardwareConfig::default());

        let custom = HardwarePreferences {
            accel_backend: AccelBackend::Vulkan,
            vram_utilization_cap: 0.80,
            radix_l2_pinned_gb: 24,
            prism_cache_dir: "/data/prism-cache".to_owned(),
            hal_plugin_dir: "/opt/hal-plugins".to_owned(),
        }
        .to_hardware_config();
        assert_eq!(custom.accel_backend, AccelBackend::Vulkan);
        assert!((custom.vram_utilization_cap - 0.80).abs() < f64::EPSILON);
        assert_eq!(custom.radix_l2_pinned_gb, 24);
        assert_eq!(custom.prism_cache_dir, "/data/prism-cache");
        assert_eq!(custom.hal_plugin_dir, "/opt/hal-plugins");
    }

    #[test]
    fn hal_plugin_discovery_resolves_env_exe_and_explicit_override()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let exe_dir = tmp.path().join("bin");
        let env_dir = tmp.path().join("env-hal");
        let explicit_dir = tmp.path().join("explicit-hal");
        std::fs::create_dir_all(&exe_dir)?;
        std::fs::create_dir_all(&env_dir)?;
        std::fs::create_dir_all(&explicit_dir)?;

        let plugin_name = hal_plugin_filename(AccelBackend::Vulkan)
            .ok_or("expected platform HAL plugin filename for Vulkan")?;

        std::fs::write(env_dir.join(plugin_name), b"hal")?;
        let prefs = HardwarePreferences {
            accel_backend: AccelBackend::Vulkan,
            ..HardwarePreferences::default()
        };
        let resolved_env = prefs.to_hardware_config_with_discovery(Some(&exe_dir), Some(&env_dir));
        assert_eq!(resolved_env.hal_plugin_dir, env_dir.to_string_lossy());

        std::fs::write(exe_dir.join(plugin_name), b"hal")?;
        let resolved_exe = prefs.to_hardware_config_with_discovery(Some(&exe_dir), Some(&env_dir));
        assert_eq!(resolved_exe.hal_plugin_dir, exe_dir.to_string_lossy());

        let override_prefs = HardwarePreferences {
            accel_backend: AccelBackend::Vulkan,
            hal_plugin_dir: explicit_dir.to_string_lossy().into_owned(),
            ..HardwarePreferences::default()
        };
        let resolved_override =
            override_prefs.to_hardware_config_with_discovery(Some(&exe_dir), Some(&env_dir));
        assert_eq!(
            resolved_override.hal_plugin_dir,
            explicit_dir.to_string_lossy()
        );
        Ok(())
    }

    #[test]
    fn remote_url_validation_enforces_scheme_and_no_credentials() {
        assert!(validate_remote_base_url("ftp://example.invalid:9000").is_err());
        assert!(validate_remote_base_url("https://user:pass@example.invalid").is_err());
        assert!(validate_remote_base_url("https://example.invalid?x=1").is_err());
        let ok = validate_remote_base_url(&format!("http://{DEFAULT_LISTEN_HOST}:18100/"));
        assert!(ok.is_ok());
    }

    #[test]
    fn concurrent_save_preferences_uses_unique_temp_files_without_collision()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg_path = std::sync::Arc::new(tmp.path().join("studio.toml"));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::with_capacity(8);

        for idx in 0..8 {
            let path = std::sync::Arc::clone(&cfg_path);
            let gate = std::sync::Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                gate.wait();
                for iter in 0..10 {
                    let prefs = DesktopPreferences {
                        theme: if (idx + iter) % 2 == 0 {
                            ThemePreference::Dark
                        } else {
                            ThemePreference::Light
                        },
                        auto_start_http: (idx + iter) % 3 == 0,
                        ..DesktopPreferences::default()
                    };
                    save_preferences(&path, &prefs)?;
                }
                Ok::<(), DesktopError>(())
            }));
        }

        for handle in handles {
            handle
                .join()
                .map_err(|_| "concurrent save_preferences thread panicked")??;
        }

        let loaded = load_preferences(&cfg_path)?;
        assert!(matches!(
            loaded.theme,
            ThemePreference::Dark | ThemePreference::Light
        ));
        let leftover_tmps = std::fs::read_dir(tmp.path())?
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(leftover_tmps, 0);
        Ok(())
    }
}
