//! Pure-Rust inference submission policies: deterministic ExactCache, PII redaction,
//! cache-salt normalization, and multimodal request attachment bounds.

pub mod exact_cache;
pub mod pii;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use prism_protocol::{EngineSubmitEnvelope, ModelSpec};

use crate::error::InferError;
use crate::runtime::vision::{MAX_IMAGES_PER_REQUEST_DEFAULT, MediaAttachment};

static ANON_SALT_COUNTER: AtomicU64 = AtomicU64::new(1);
static ENTROPY_SEED_SEQ: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

/// Generates a per-request non-zero mixing entropy seed when the caller omits `seed`.
#[must_use]
pub fn next_entropy_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seq = ENTROPY_SEED_SEQ
        .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
        .rotate_left(17);
    let mut z = nanos ^ seq;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Normalizes an [`EngineSubmitEnvelope`] at the engine ingress boundary (shared by HTTP & `InProcessEngine`).
///
/// Whenever `cache_salt` is empty or whitespace-only, assigns a unique one-shot ephemeral
/// anonymous salt that is never reused across requests, preventing cross-client KV/GDN cache
/// contamination. Non-empty `cache_salt` strings are preserved verbatim as opaque identifiers.
#[must_use]
pub fn normalize_submit_envelope(mut env: EngineSubmitEnvelope) -> EngineSubmitEnvelope {
    if env.cache_salt.trim().is_empty() {
        let seq = ANON_SALT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let entropy = next_entropy_seed();
        env.cache_salt = format!("anon:{}:{seq}:{entropy:016x}", std::process::id());
    }
    env
}

/// Enforces per-request multimodal attachment caps configured on [`ModelSpec`] (or workspace default).
pub fn validate_request_media_limit(
    media: &[MediaAttachment],
    spec: Option<&ModelSpec>,
) -> Result<(), InferError> {
    let max_images = spec
        .and_then(|s| s.mm_max_images_per_req)
        .map(|n| n as usize)
        .unwrap_or(MAX_IMAGES_PER_REQUEST_DEFAULT);
    if media.len() > max_images {
        return Err(InferError::InvalidRequest(format!(
            "too many media attachments in request ({} > max {max_images})",
            media.len(),
        )));
    }
    Ok(())
}
