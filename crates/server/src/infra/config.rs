//! Official `toml` configuration parser, JSON Schema exporter, and sanitized `check-config` checker.

use std::path::{Path, PathBuf};

use prism_protocol::{ApiKeyRole, EnterpriseConfig, StaticApiKeyConfig, WorkerIsolation};
use sha2::{Digest, Sha256};

use crate::app::config::{ServerConfigLoader, build_sanitized_config_report};
use crate::domain::{ConfigCheckReport, EngineConfigDoc, ParsedEngineToml, ServerError};

/// Advisory emitted when `hardware.worker_isolation = "subprocess_shm"` is active in 0.1.0.
pub const SUBPROCESS_SHM_ADVISORY: &str = "worker_isolation=subprocess_shm runs in-process with SHM health supervision in 0.1.0; child-process spawning is scheduled for v0.2";
const ENV_ADMIN_API_KEY_SCOPE: &str = "env-admin";

/// TOML-backed implementation of [`ServerConfigLoader`] using the official `toml` crate.
#[derive(Debug, Default, Clone, Copy)]
pub struct TomlConfigLoader;

impl ServerConfigLoader for TomlConfigLoader {
    fn load_from_str(&self, raw: &str) -> Result<ParsedEngineToml, ServerError> {
        parse_engine_toml(raw)
    }

    fn load_from_file(&self, path: &Path) -> Result<ParsedEngineToml, ServerError> {
        load_engine_toml_file(path)
    }
}

/// Strictly parses `engine.toml` using the official `toml` crate (`deny_unknown_fields` on [`EngineConfigDoc`]).
pub fn parse_engine_toml(input: &str) -> Result<ParsedEngineToml, ServerError> {
    let raw_table: toml::Table =
        toml::from_str(input).map_err(|e| ServerError::Config(format!("invalid TOML syntax: {e}")))?;
    let explicit_hal_plugin_dir = raw_table
        .get("hardware")
        .and_then(toml::Value::as_table)
        .and_then(|hw| hw.get("hal_plugin_dir"))
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let doc: EngineConfigDoc = toml::from_str(input)
        .map_err(|e| ServerError::Config(format!("invalid engine.toml schema: {e}")))?;
    #[cfg(not(unix))]
    if !doc.server.uds_path.trim().is_empty() {
        return Err(ServerError::Config(
            "server.uds_path is only supported on Unix platforms; configure server.listen instead"
                .to_owned(),
        ));
    }
    let models = doc.models.into_vec();
    for model in &models {
        prism_engine::runtime::causal_lm::CausalLmModel::parse_draft_limit(&model.mtp_steps)
            .map_err(|err| ServerError::Config(format!("model '{}': {err}", model.id)))?;
    }
    Ok(ParsedEngineToml {
        server: doc.server,
        hardware: doc.hardware,
        explicit_hal_plugin_dir,
        models,
        enterprise: doc.enterprise,
    })
}

/// Loads and strictly validates an `engine.toml` file from disk.
pub fn load_engine_toml_file(path: &Path) -> Result<ParsedEngineToml, ServerError> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        ServerError::Config(format!("failed to read config '{}': {e}", path.display()))
    })?;
    parse_engine_toml(&raw)
}

/// Returns an explicit advisory string when `worker_isolation = "subprocess_shm"` is configured.
#[must_use]
pub fn worker_isolation_advisory(parsed: &ParsedEngineToml) -> Option<&'static str> {
    (parsed.hardware.worker_isolation == WorkerIsolation::SubprocessShm)
        .then_some(SUBPROCESS_SHM_ADVISORY)
}

fn sha256_hex_lower(raw: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(raw);
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn normalize_sha256_hex(raw: &str) -> Result<String, ServerError> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ServerError::Config(
            "PRISM_ADMIN_API_KEY_SHA256 must be a 64-character hexadecimal SHA-256 digest"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn upsert_admin_digest(enterprise: &mut EnterpriseConfig, digest_hex: String) -> Option<String> {
    let prefix = format!("{}...", &digest_hex[..8]);
    if let Some(existing) = enterprise
        .api_keys
        .iter_mut()
        .find(|k| k.key_sha256.trim().eq_ignore_ascii_case(&digest_hex))
    {
        if existing.role == ApiKeyRole::Admin {
            return None;
        }
        existing.role = ApiKeyRole::Admin;
        return Some(prefix);
    }
    enterprise.api_keys.push(StaticApiKeyConfig {
        key_sha256: digest_hex,
        role: ApiKeyRole::Admin,
        scope: ENV_ADMIN_API_KEY_SCOPE.to_owned(),
        rpm_limit: 0,
        tpm_limit: 0,
        max_concurrency: 0,
        daily_token_limit: 0,
    });
    Some(prefix)
}

/// Injects `role = "admin"` API keys from startup env values without logging or persisting plaintext.
///
/// Returns sanitized `key_sha256_prefix` strings for newly injected/promoted entries.
pub fn inject_env_admin_api_keys(
    enterprise: &mut EnterpriseConfig,
    admin_api_key: Option<&str>,
    admin_api_key_sha256: Option<&str>,
) -> Result<Vec<String>, ServerError> {
    let mut injected_prefixes = Vec::new();
    if let Some(raw_sha256) = admin_api_key_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let normalized = normalize_sha256_hex(raw_sha256)?;
        if let Some(prefix) = upsert_admin_digest(enterprise, normalized) {
            injected_prefixes.push(prefix);
        }
    }
    if let Some(raw_key) = admin_api_key.map(str::trim).filter(|s| !s.is_empty()) {
        let digest = sha256_hex_lower(raw_key.as_bytes());
        if let Some(prefix) = upsert_admin_digest(enterprise, digest) {
            injected_prefixes.push(prefix);
        }
    }
    Ok(injected_prefixes)
}

/// Validates an `engine.toml` file and returns a sanitized report without plaintext secrets.
pub fn check_config_file(path: &Path) -> Result<ConfigCheckReport, ServerError> {
    let parsed = TomlConfigLoader.load_from_file(path)?;
    if let Some(advisory) = worker_isolation_advisory(&parsed) {
        tracing::warn!(
            config = %path.display(),
            worker_isolation = ?parsed.hardware.worker_isolation,
            "{advisory}"
        );
    }
    Ok(build_sanitized_config_report(&parsed))
}

/// Generates a JSON Schema for [`EngineConfigDoc`] via `schemars`.
pub fn generate_config_json_schema() -> Result<serde_json::Value, ServerError> {
    let schema = schemars::schema_for!(EngineConfigDoc);
    Ok(serde_json::to_value(schema)?)
}

#[cfg(test)]
#[path = "config/tests.rs"]
mod tests;
