//! Pure in-memory static API Key authentication & lightweight RPM/TPM/concurrency/daily-token limiter.
//!
//! Zero database and zero HTTP framework dependencies.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use prism_protocol::{ApiKeyRole, StaticApiKeyConfig};
use sha2::{Digest, Sha256};

pub use crate::domain::{ApiKeyRejection, ApiKeyRejectionKind};

const WINDOW_SECS: usize = 60;
const SECS_PER_DAY: u64 = 86_400;

#[derive(Debug, Clone, Copy, Default)]
struct WindowBucket {
    epoch_sec: u64,
    requests: u32,
    tokens: u64,
}

#[derive(Debug)]
struct KeyState {
    config: StaticApiKeyConfig,
    digest: [u8; 32],
    active_concurrency: u32,
    window: [WindowBucket; WINDOW_SECS],
    day_index: u64,
    day_tokens: u64,
}

impl KeyState {
    fn from_config(config: StaticApiKeyConfig) -> Option<Self> {
        let digest = parse_sha256_bytes(&config.key_sha256)?;
        Some(Self {
            config,
            digest,
            active_concurrency: 0,
            window: [WindowBucket::default(); WINDOW_SECS],
            day_index: 0,
            day_tokens: 0,
        })
    }

    fn window_totals(&mut self, now_sec: u64) -> (u32, u64) {
        let mut rpm = 0u32;
        let mut tpm = 0u64;
        for b in &mut self.window {
            if b.epoch_sec == 0 || now_sec.saturating_sub(b.epoch_sec) >= WINDOW_SECS as u64 {
                *b = WindowBucket::default();
            } else {
                rpm = rpm.saturating_add(b.requests);
                tpm = tpm.saturating_add(b.tokens);
            }
        }
        (rpm, tpm)
    }

    fn ensure_day(&mut self, now_sec: u64) {
        let day = now_sec / SECS_PER_DAY;
        if self.day_index != day {
            self.day_index = day;
            self.day_tokens = 0;
        }
    }

    fn record_request(&mut self, now_sec: u64) {
        let slot = (now_sec as usize) % WINDOW_SECS;
        let b = &mut self.window[slot];
        if b.epoch_sec != now_sec {
            *b = WindowBucket {
                epoch_sec: now_sec,
                requests: 1,
                tokens: 0,
            };
        } else {
            b.requests = b.requests.saturating_add(1);
        }
    }

    fn record_tokens(&mut self, now_sec: u64, tokens: u64) {
        if tokens == 0 {
            return;
        }
        let slot = (now_sec as usize) % WINDOW_SECS;
        let b = &mut self.window[slot];
        if b.epoch_sec != now_sec {
            *b = WindowBucket {
                epoch_sec: now_sec,
                requests: 0,
                tokens,
            };
        } else {
            b.tokens = b.tokens.saturating_add(tokens);
        }
        self.ensure_day(now_sec);
        self.day_tokens = self.day_tokens.saturating_add(tokens);
    }
}

#[derive(Debug)]
struct LimiterInner {
    keys: Vec<KeyState>,
    index_by_digest: HashMap<[u8; 32], usize>,
}

/// RAII lease holding one active concurrency slot for a validated static API key.
#[derive(Debug)]
pub struct ApiKeyLease {
    key_idx: usize,
    role: ApiKeyRole,
    scope: String,
    inner: Arc<Mutex<LimiterInner>>,
}

impl ApiKeyLease {
    #[must_use]
    pub const fn key_index(&self) -> usize {
        self.key_idx
    }

    #[must_use]
    pub const fn role(&self) -> ApiKeyRole {
        self.role
    }

    #[must_use]
    pub fn scope(&self) -> &str {
        &self.scope
    }

    /// Charges actual prompt + completion tokens into the 60s TPM and daily token windows.
    pub fn record_tokens(&self, tokens: u64) {
        self.record_tokens_at(tokens, unix_now_secs());
    }

    fn record_tokens_at(&self, tokens: u64, now_sec: u64) {
        if tokens == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(st) = guard.keys.get_mut(self.key_idx)
        {
            st.record_tokens(now_sec, tokens);
        }
    }
}

impl Drop for ApiKeyLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(st) = guard.keys.get_mut(self.key_idx)
        {
            st.active_concurrency = st.active_concurrency.saturating_sub(1);
        }
    }
}

/// Pure in-memory static API Key verifier and sliding-window rate limiter.
#[derive(Debug, Clone)]
pub struct ApiKeyLimiter {
    enabled: bool,
    malformed_entries: usize,
    inner: Arc<Mutex<LimiterInner>>,
}

impl ApiKeyLimiter {
    #[must_use]
    pub fn new(configs: &[StaticApiKeyConfig]) -> Self {
        if configs.is_empty() {
            return Self {
                enabled: false,
                malformed_entries: 0,
                inner: Arc::new(Mutex::new(LimiterInner {
                    keys: Vec::new(),
                    index_by_digest: HashMap::new(),
                })),
            };
        }
        let mut keys = Vec::with_capacity(configs.len());
        let mut index_by_digest = HashMap::with_capacity(configs.len());
        let mut malformed_entries = 0usize;
        for cfg in configs {
            if let Some(st) = KeyState::from_config(cfg.clone()) {
                let idx = keys.len();
                index_by_digest.insert(st.digest, idx);
                keys.push(st);
            } else {
                malformed_entries = malformed_entries.saturating_add(1);
                tracing::error!(
                    scope = %cfg.scope,
                    key_len = cfg.key_sha256.trim().len(),
                    "ignoring malformed enterprise.api_keys entry: key_sha256 must be 64 hex characters"
                );
            }
        }
        Self {
            enabled: true,
            malformed_entries,
            inner: Arc::new(Mutex::new(LimiterInner {
                keys,
                index_by_digest,
            })),
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn malformed_entries(&self) -> usize {
        self.malformed_entries
    }

    /// Charges token usage directly against a validated key index (used by async batch jobs).
    pub fn record_tokens_for_key(&self, key_idx: usize, tokens: u64) {
        if !self.enabled || tokens == 0 {
            return;
        }
        let now_sec = unix_now_secs();
        if let Ok(mut guard) = self.inner.lock()
            && let Some(st) = guard.keys.get_mut(key_idx)
        {
            st.record_tokens(now_sec, tokens);
        }
    }

    /// Authenticates `token` and checks RPM/TPM/concurrency/daily-token limits.
    /// Returns `Ok(None)` immediately when `api_keys` config is empty.
    pub fn authorize(&self, token: Option<&str>) -> Result<Option<ApiKeyLease>, ApiKeyRejection> {
        self.authorize_at(token, unix_now_secs())
    }

    fn authorize_at(
        &self,
        token: Option<&str>,
        now_sec: u64,
    ) -> Result<Option<ApiKeyLease>, ApiKeyRejection> {
        if !self.enabled {
            return Ok(None);
        }
        let Some(raw) = token.map(str::trim).filter(|s| !s.is_empty()) else {
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::MissingApiKey,
                None,
                "missing Bearer API key".to_owned(),
            ));
        };
        let digest: [u8; 32] = Sha256::digest(raw.as_bytes()).into();

        let Ok(mut guard) = self.inner.lock() else {
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::LimiterUnavailable,
                None,
                "api key limiter lock poisoned".to_owned(),
            ));
        };

        let matched_idx = guard
            .index_by_digest
            .iter()
            .find_map(|(k, &idx)| ct_eq_32(k, &digest).then_some(idx));
        let Some(key_idx) = matched_idx else {
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::InvalidApiKey,
                None,
                "invalid API key".to_owned(),
            ));
        };

        let st = &mut guard.keys[key_idx];
        st.ensure_day(now_sec);
        let (rpm, tpm) = st.window_totals(now_sec);

        if st.config.max_concurrency > 0 && st.active_concurrency >= st.config.max_concurrency {
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::ConcurrencyLimitExceeded,
                Some("1".to_owned()),
                format!(
                    "max concurrency {} exceeded for scope '{}'",
                    st.config.max_concurrency, st.config.scope
                ),
            ));
        }
        if st.config.rpm_limit > 0 && rpm >= st.config.rpm_limit {
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::RpmLimitExceeded,
                Some("5".to_owned()),
                format!(
                    "RPM limit {} exceeded for scope '{}'",
                    st.config.rpm_limit, st.config.scope
                ),
            ));
        }
        if st.config.tpm_limit > 0 && tpm >= st.config.tpm_limit {
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::TpmLimitExceeded,
                Some("10".to_owned()),
                format!(
                    "TPM limit {} exceeded for scope '{}'",
                    st.config.tpm_limit, st.config.scope
                ),
            ));
        }
        if st.config.daily_token_limit > 0 && st.day_tokens >= st.config.daily_token_limit {
            let secs_left = SECS_PER_DAY - (now_sec % SECS_PER_DAY);
            return Err(ApiKeyRejection::new(
                ApiKeyRejectionKind::DailyTokenLimitExceeded,
                Some(secs_left.max(1).to_string()),
                format!(
                    "daily token limit {} exceeded for scope '{}'",
                    st.config.daily_token_limit, st.config.scope
                ),
            ));
        }

        st.active_concurrency = st.active_concurrency.saturating_add(1);
        st.record_request(now_sec);
        let scope = st.config.scope.clone();
        let role = st.config.role;
        Ok(Some(ApiKeyLease {
            key_idx,
            role,
            scope,
            inner: Arc::clone(&self.inner),
        }))
    }
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn parse_sha256_bytes(raw: &str) -> Option<[u8; 32]> {
    let s = raw.trim();
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let byte_str = &s[i * 2..i * 2 + 2];
        *slot = u8::from_str_radix(byte_str, 16).ok()?;
    }
    Some(out)
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_hex(raw: &str) -> String {
        let d = Sha256::digest(raw.as_bytes());
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in d.as_slice() {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0F) as usize] as char);
        }
        s
    }

    #[test]
    fn empty_api_keys_is_zero_overhead_passthrough() -> Result<(), Box<dyn std::error::Error>> {
        let limiter = ApiKeyLimiter::new(&[]);
        assert!(!limiter.is_enabled());
        assert!(limiter.authorize(None).map_err(|e| e.message)?.is_none());
        Ok(())
    }

    #[test]
    fn enforces_sha256_auth_rpm_tpm_concurrency_and_daily_limits()
    -> Result<(), Box<dyn std::error::Error>> {
        let secret = "prism-team-a-secret";
        let limiter = ApiKeyLimiter::new(&[StaticApiKeyConfig {
            key_sha256: sha256_hex(secret),
            role: ApiKeyRole::Inference,
            scope: "team-a".to_owned(),
            rpm_limit: 2,
            tpm_limit: 100,
            max_concurrency: 1,
            daily_token_limit: 150,
        }]);
        assert!(limiter.is_enabled());

        let missing = limiter.authorize_at(None, 1_000_000).err().ok_or("expected 401")?;
        assert_eq!(missing.status_code, 401);
        let wrong = limiter
            .authorize_at(Some("wrong-key"), 1_000_000)
            .err()
            .ok_or("expected 401")?;
        assert_eq!(wrong.status_code, 401);

        let l1 = limiter
            .authorize_at(Some(secret), 1_000_000)
            .map_err(|e| e.message)?
            .ok_or("expected lease")?;
        assert_eq!(l1.scope(), "team-a");
        assert_eq!(l1.role(), ApiKeyRole::Inference);
        let conc_err = limiter
            .authorize_at(Some(secret), 1_000_000)
            .err()
            .ok_or("expected concurrency 429")?;
        assert_eq!(conc_err.status_code, 429);
        assert!(conc_err.retry_after.is_some());

        l1.record_tokens_at(80, 1_000_000);
        drop(l1);

        let l2 = limiter
            .authorize_at(Some(secret), 1_000_010)
            .map_err(|e| e.message)?
            .ok_or("expected lease 2")?;
        l2.record_tokens_at(80, 1_000_010);
        drop(l2);

        let rpm_err = limiter
            .authorize_at(Some(secret), 1_000_020)
            .err()
            .ok_or("expected rpm 429")?;
        assert_eq!(rpm_err.status_code, 429);
        assert_eq!(rpm_err.code, "rpm_limit_exceeded");

        let daily_err = limiter
            .authorize_at(Some(secret), 1_000_070)
            .err()
            .ok_or("expected daily 429")?;
        assert_eq!(daily_err.status_code, 429);
        assert_eq!(daily_err.code, "daily_token_limit_exceeded");
        Ok(())
    }

    #[test]
    fn malformed_sha256_entry_is_counted_and_never_grants_access()
    -> Result<(), Box<dyn std::error::Error>> {
        let limiter = ApiKeyLimiter::new(&[StaticApiKeyConfig {
            key_sha256: "not-a-64-char-hex-digest".to_owned(),
            scope: "broken".to_owned(),
            ..Default::default()
        }]);
        assert!(limiter.is_enabled());
        assert_eq!(limiter.malformed_entries(), 1);
        let rej = limiter
            .authorize_at(Some("anything"), 1_000_000)
            .err()
            .ok_or("malformed key config must fail closed")?;
        assert_eq!(rej.status_code, 401);
        Ok(())
    }
}
