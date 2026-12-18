use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once, RwLock};

use crate::DesktopError;
use crate::studio_config::{
    ConnectionMode, DesktopPreferences, HardwarePreferences, ThemePreference, load_preferences,
    record_recent_scan_dir, save_preferences, validate_hardware_preferences,
    validate_remote_base_url,
};

static RUSTLS_PROVIDER_INIT: Once = Once::new();

/// Installs `rustls::crypto::ring::default_provider()` once per process (idempotent).
pub fn ensure_rustls_provider() {
    RUSTLS_PROVIDER_INIT.call_once(|| {
        #[expect(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// Thread-safe store managing `studio.toml`, boot-time hardware tracking, and in-memory secrets.
pub struct DesktopConfigStore {
    config_path: PathBuf,
    boot_hardware: RwLock<HardwarePreferences>,
    preferences: RwLock<DesktopPreferences>,
    remote_api_key: RwLock<Option<String>>,
}

impl fmt::Debug for DesktopConfigStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DesktopConfigStore")
            .field("config_path", &self.config_path)
            .field("has_remote_api_key", &self.has_remote_api_key())
            .finish_non_exhaustive()
    }
}

impl DesktopConfigStore {
    /// Loads `studio.toml` from `config_path` and initializes the in-memory config store.
    pub fn load(config_path: PathBuf) -> Result<Arc<Self>, DesktopError> {
        let prefs = load_preferences(&config_path)?;
        let boot_hardware = prefs.hardware.clone();
        Ok(Arc::new(Self {
            config_path,
            boot_hardware: RwLock::new(boot_hardware),
            preferences: RwLock::new(prefs),
            remote_api_key: RwLock::new(None),
        }))
    }

    #[must_use]
    pub fn config_path(&self) -> &Path {
        &self.config_path
    }

    /// Returns the path used for the generated secret-free sidecar `engine.toml`.
    #[must_use]
    pub fn sidecar_engine_toml_path(&self) -> PathBuf {
        match self.config_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join("sidecar.engine.toml"),
            _ => PathBuf::from("sidecar.engine.toml"),
        }
    }

    #[must_use]
    pub fn preferences(&self) -> DesktopPreferences {
        match self.preferences.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    #[must_use]
    pub fn has_remote_api_key(&self) -> bool {
        match self.remote_api_key.read() {
            Ok(guard) => guard.as_deref().is_some_and(|s| !s.is_empty()),
            Err(poisoned) => poisoned
                .into_inner()
                .as_deref()
                .is_some_and(|s| !s.is_empty()),
        }
    }

    #[must_use]
    pub fn remote_api_key(&self) -> Option<String> {
        match self.remote_api_key.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    #[must_use]
    pub fn is_hardware_restart_required(&self) -> bool {
        let boot = match self.boot_hardware.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        self.preferences().hardware != boot
    }

    /// Records the hardware config currently active in the running sidecar,
    /// clearing `hardware_restart_required` if persisted preferences match.
    pub fn mark_hardware_booted(&self, hardware: &HardwarePreferences) {
        match self.boot_hardware.write() {
            Ok(mut guard) => *guard = hardware.clone(),
            Err(poisoned) => *poisoned.into_inner() = hardware.clone(),
        }
    }

    /// Switches between `LocalEngine` and `RemoteDaemon`, persisting non-secret prefs to `studio.toml`
    /// and holding any optional `remote_api_key` strictly in memory.
    pub fn set_connection_mode(
        &self,
        mode: ConnectionMode,
        remote_base_url: Option<String>,
        remote_api_key: Option<String>,
    ) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences_with(
            |next| {
                let previous_url = next.remote_base_url.clone();

                if let Some(raw_url) = remote_base_url {
                    let trimmed = raw_url.trim();
                    if trimmed.is_empty() {
                        next.remote_base_url = None;
                    } else {
                        next.remote_base_url = Some(validate_remote_base_url(trimmed)?);
                    }
                }

                if mode == ConnectionMode::RemoteDaemon {
                    let url = next.remote_base_url.as_deref().ok_or_else(|| {
                        DesktopError::InvalidInput(
                            "remote_base_url is required when switching to remote_daemon mode"
                                .to_owned(),
                        )
                    })?;
                    next.remote_base_url = Some(validate_remote_base_url(url)?);
                }

                next.connection_mode = mode;
                Ok(previous_url != next.remote_base_url)
            },
            |_saved, url_changed| match remote_api_key {
                Some(raw_key) => {
                    let trimmed = raw_key.trim();
                    let next_key = (!trimmed.is_empty()).then(|| trimmed.to_owned());
                    self.write_remote_api_key(next_key);
                }
                None if url_changed => {
                    self.write_remote_api_key(None);
                }
                None => {}
            },
        )
    }

    /// Updates `theme` preference and persists `studio.toml`.
    pub fn set_theme(&self, theme: ThemePreference) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences(|next| {
            next.theme = theme;
            Ok(())
        })
    }

    /// Updates persisted `local_http_listen` address in `studio.toml`.
    pub fn set_local_http_listen(
        &self,
        listen_addr: String,
    ) -> Result<DesktopPreferences, DesktopError> {
        let trimmed = listen_addr.trim();
        if trimmed.is_empty() {
            return Err(DesktopError::InvalidInput(
                "local_http_listen cannot be empty".to_owned(),
            ));
        }
        let owned = trimmed.to_owned();
        self.update_preferences(|next| {
            next.local_http_listen = owned;
            Ok(())
        })
    }

    /// Validates and persists hardware preferences in `studio.toml`.
    ///
    /// Returns `true` when the saved configuration differs from the active sidecar hardware config.
    pub fn set_hardware_config(
        &self,
        mut hardware: HardwarePreferences,
    ) -> Result<bool, DesktopError> {
        hardware.prism_cache_dir = hardware.prism_cache_dir.trim().to_owned();
        hardware.hal_plugin_dir = hardware.hal_plugin_dir.trim().to_owned();
        validate_hardware_preferences(&hardware)?;

        let saved = self.update_preferences(|next| {
            next.hardware = hardware;
            Ok(())
        })?;

        let boot = match self.boot_hardware.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        Ok(saved.hardware != boot)
    }

    /// Updates `auto_start_http` preference in `studio.toml`.
    pub fn set_auto_start_http(&self, enabled: bool) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences(|next| {
            next.auto_start_http = enabled;
            Ok(())
        })
    }

    /// Records a recently scanned model directory in `studio.toml`.
    pub fn record_scan_dir(&self, dir: &str) {
        if let Err(err) = self.update_preferences(|next| {
            record_recent_scan_dir(next, dir);
            Ok(())
        }) {
            tracing::warn!(error = %err, "failed to persist recent_scan_dirs to studio.toml");
        }
    }

    fn update_preferences(
        &self,
        mutate: impl FnOnce(&mut DesktopPreferences) -> Result<(), DesktopError>,
    ) -> Result<DesktopPreferences, DesktopError> {
        self.update_preferences_with(mutate, |_, ()| {})
    }

    fn update_preferences_with<R>(
        &self,
        mutate: impl FnOnce(&mut DesktopPreferences) -> Result<R, DesktopError>,
        on_committed: impl FnOnce(&DesktopPreferences, R),
    ) -> Result<DesktopPreferences, DesktopError> {
        let mut guard = match self.preferences.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut next = guard.clone();
        let outcome = mutate(&mut next)?;
        save_preferences(&self.config_path, &next)?;
        *guard = next.clone();
        on_committed(&next, outcome);
        Ok(next)
    }

    fn write_remote_api_key(&self, key: Option<String>) {
        match self.remote_api_key.write() {
            Ok(mut guard) => *guard = key,
            Err(poisoned) => *poisoned.into_inner() = key,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::DesktopConfigStore;
    use crate::studio_config::{ThemePreference, load_preferences};

    #[test]
    fn concurrent_preference_updates_do_not_overwrite_each_other()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg_path = tmp.path().join("studio.toml");
        let store = DesktopConfigStore::load(cfg_path.clone())?;

        let barrier = Arc::new(Barrier::new(4));
        let s1 = Arc::clone(&store);
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            s1.set_theme(ThemePreference::Dark)
        });

        let s2 = Arc::clone(&store);
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            b2.wait();
            s2.set_auto_start_http(true)
        });

        let s3 = Arc::clone(&store);
        let b3 = Arc::clone(&barrier);
        let t3 = std::thread::spawn(move || {
            b3.wait();
            s3.set_local_http_listen("127.0.0.1:18999".to_owned())
        });

        let s4 = Arc::clone(&store);
        let b4 = Arc::clone(&barrier);
        let t4 = std::thread::spawn(move || {
            b4.wait();
            s4.record_scan_dir("/tmp/concurrent-scan-dir");
        });

        t1.join().map_err(|_| "theme thread panicked")??;
        t2.join().map_err(|_| "auto_start thread panicked")??;
        t3.join().map_err(|_| "listen thread panicked")??;
        t4.join().map_err(|_| "scan thread panicked")?;

        let mem = store.preferences();
        let disk = load_preferences(&cfg_path)?;
        assert_eq!(mem, disk);
        assert_eq!(disk.theme, ThemePreference::Dark);
        assert!(disk.auto_start_http);
        assert_eq!(disk.local_http_listen, "127.0.0.1:18999");
        assert_eq!(disk.recent_scan_dirs, vec!["/tmp/concurrent-scan-dir"]);
        Ok(())
    }
}
