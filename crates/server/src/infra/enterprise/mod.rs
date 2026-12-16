//! Standalone zero-database enterprise runtime bundle (framework-agnostic infra state).
//!
//! Coordinates static API key rate limiting, PII redaction, deterministic ExactCache,
//! Vegas TTFT dual-lane congestion control, local JSONL batches, and Local-First spillover.

pub mod api_keys;
pub mod batches;
pub mod spillover;

use std::sync::Arc;
use std::time::Instant;

use prism_engine::policy::exact_cache::ExactCache;
use prism_engine::policy::pii::{PiiRedactor, RedactSession};
use prism_engine::scheduler::VegasTtftController;
use prism_protocol::EnterpriseConfig;

use self::api_keys::ApiKeyLimiter;
use self::batches::BatchManager;
use self::spillover::SpilloverClient;

pub const HEADER_PRISM_ZEROIZED: &str = "x-prism-zeroized";
pub const HEADER_PRISM_DISK_WRITE_BYTES: &str = "x-prism-disk-write-bytes";
pub const HEADER_PRISM_CACHE_STATUS: &str = "x-prism-cache-status";
pub const HEADER_PRISM_LANE: &str = "x-prism-lane";
pub const HEADER_PRISM_PRIORITY: &str = "x-prism-priority";

/// Runtime state for all standalone enterprise features (zero Axum / DB dependencies).
#[derive(Clone)]
pub struct EnterpriseRuntime {
    pub config: EnterpriseConfig,
    pub api_keys: Arc<ApiKeyLimiter>,
    pub pii: PiiRedactor,
    pub exact_cache: Arc<ExactCache>,
    pub vegas: Arc<VegasTtftController>,
    pub batches: Arc<BatchManager>,
    pub spillover: Arc<SpilloverClient>,
    pub started_at: Instant,
}

impl EnterpriseRuntime {
    #[must_use]
    pub fn new(
        config: EnterpriseConfig,
        spillover_api_key: Option<String>,
        max_concurrency: usize,
    ) -> Self {
        let api_keys = Arc::new(ApiKeyLimiter::new(&config.api_keys));
        let exact_cache = Arc::new(ExactCache::new(config.exact_cache_mb));
        let vegas = Arc::new(VegasTtftController::with_enabled(
            config.vegas_ttft_control,
            max_concurrency,
        ));
        let batches = Arc::new(BatchManager::new(config.normalized_batch_dir()));
        let spillover = Arc::new(SpilloverClient::new(
            config.spillover.clone(),
            spillover_api_key,
        ));
        Self {
            config,
            api_keys,
            pii: PiiRedactor::new(),
            exact_cache,
            vegas,
            batches,
            spillover,
            started_at: Instant::now(),
        }
    }

    #[must_use]
    pub fn disabled_or_default(max_concurrency: usize) -> Self {
        Self::new(EnterpriseConfig::default(), None, max_concurrency)
    }
}

/// Redacts all string leaves inside a JSON body using `session` (used only when PII + spillover both trigger).
#[must_use]
pub fn redact_json_bytes_for_spillover(raw: &[u8], session: Option<&mut RedactSession>) -> Vec<u8> {
    let Some(sess) = session else {
        return raw.to_vec();
    };
    let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return raw.to_vec();
    };
    redact_json_value_strings(&mut val, sess);
    serde_json::to_vec(&val).unwrap_or_else(|_| raw.to_vec())
}

fn redact_json_value_strings(val: &mut serde_json::Value, sess: &mut RedactSession) {
    match val {
        serde_json::Value::String(s) => *s = sess.redact_text(s),
        serde_json::Value::Array(arr) => {
            for item in arr {
                redact_json_value_strings(item, sess);
            }
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if k != "model" && k != "role" && k != "type" {
                    redact_json_value_strings(v, sess);
                }
            }
        }
        _ => {}
    }
}
