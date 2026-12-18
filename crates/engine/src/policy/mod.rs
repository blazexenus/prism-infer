//! Pure-Rust inference submission policies: deterministic ExactCache, PII redaction,
//! cache-salt normalization, and multimodal request attachment bounds.

pub mod exact_cache;
pub mod pii;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use prism_protocol::{DefaultSaltPolicy, EngineSubmitEnvelope, ModelSpec};

use crate::error::InferError;
use crate::runtime::vision::{MAX_IMAGES_PER_REQUEST_DEFAULT, MediaAttachment};

static ANON_SALT_COUNTER: AtomicU64 = AtomicU64::new(1);
static ENTROPY_SEED_SEQ: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

/// Origin classification of a resolved prefix-cache isolation salt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSaltSource {
    ExplicitHeader,
    PromptCacheKey,
    AnthropicCacheControl,
    LoopbackShared,
    ApiKeyScoped,
    RequestLocal,
}

/// Inputs to the §3.1 prefix-cache salt priority resolver.
#[derive(Debug, Clone, Copy, Default)]
pub struct CacheSaltInput<'a> {
    pub explicit_salt: Option<&'a str>,
    pub prompt_cache_key: Option<&'a str>,
    pub anthropic_cache_control_scope: Option<&'a str>,
    pub default_policy: DefaultSaltPolicy,
    pub api_key_scope: Option<&'a str>,
    pub api_keys_enabled: bool,
    pub is_non_loopback: bool,
    pub no_disk_cache: bool,
}

/// Resolved prefix-cache salt together with reuse eligibility and provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCacheSalt {
    pub salt: String,
    pub reusable: bool,
    pub source: CacheSaltSource,
}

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

fn next_ephemeral_salt() -> String {
    let seq = ANON_SALT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let entropy = next_entropy_seed();
    format!("anon:{}:{seq}:{entropy:016x}", std::process::id())
}

fn non_empty_trimmed(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

/// Resolves the effective prefix-cache salt per the §3.1 priority and tenant-isolation rules.
#[must_use]
pub fn resolve_cache_salt(input: &CacheSaltInput<'_>) -> ResolvedCacheSalt {
    let api_scope = non_empty_trimmed(input.api_key_scope);

    // 1. Explicit non-empty X-Prism-Cache-Salt has highest priority, always namespaced under `exp:`
    // and bound to the caller's API key scope when API keys are enabled.
    if let Some(explicit) = non_empty_trimmed(input.explicit_salt) {
        let salt = match (input.api_keys_enabled, api_scope) {
            (true, Some(scope)) => format!("key:{scope}:exp:{explicit}"),
            _ => format!("exp:{explicit}"),
        };
        return ResolvedCacheSalt {
            salt,
            reusable: true,
            source: CacheSaltSource::ExplicitHeader,
        };
    }

    // 2. High-sensitivity hard lock: when no_disk_cache is enabled without an explicit header,
    // unconditionally isolate to a one-shot RequestLocal salt.
    if input.no_disk_cache {
        return ResolvedCacheSalt {
            salt: next_ephemeral_salt(),
            reusable: false,
            source: CacheSaltSource::RequestLocal,
        };
    }

    // 3. Explicit prompt_cache_key, tenant-scoped when API keys are enabled.
    // On non-loopback listeners without API key auth, isolate to RequestLocal so untrusted
    // clients cannot collide on shared prompt_cache_key strings.
    if let Some(pck) = non_empty_trimmed(input.prompt_cache_key) {
        if !input.api_keys_enabled && input.is_non_loopback {
            return ResolvedCacheSalt {
                salt: next_ephemeral_salt(),
                reusable: false,
                source: CacheSaltSource::RequestLocal,
            };
        }
        let salt = match (input.api_keys_enabled, api_scope) {
            (true, Some(scope)) => format!("key:{scope}:pck:{pck}"),
            _ => format!("pck:{pck}"),
        };
        return ResolvedCacheSalt {
            salt,
            reusable: true,
            source: CacheSaltSource::PromptCacheKey,
        };
    }

    // 4. Anthropic cache_control scope, tenant-scoped when API keys are enabled.
    // On non-loopback listeners without API key auth, isolate to RequestLocal so shared
    // scopes such as `ephemeral` cannot collide across clients.
    if let Some(acc) = non_empty_trimmed(input.anthropic_cache_control_scope) {
        if !input.api_keys_enabled && input.is_non_loopback {
            return ResolvedCacheSalt {
                salt: next_ephemeral_salt(),
                reusable: false,
                source: CacheSaltSource::RequestLocal,
            };
        }
        let salt = match (input.api_keys_enabled, api_scope) {
            (true, Some(scope)) => format!("key:{scope}:acc:{acc}"),
            _ => format!("acc:{acc}"),
        };
        return ResolvedCacheSalt {
            salt,
            reusable: true,
            source: CacheSaltSource::AnthropicCacheControl,
        };
    }

    // 5. Fallback to default_policy with non-loopback and API-key isolation guards.
    match input.default_policy {
        DefaultSaltPolicy::RequestLocal => ResolvedCacheSalt {
            salt: next_ephemeral_salt(),
            reusable: false,
            source: CacheSaltSource::RequestLocal,
        },
        DefaultSaltPolicy::ApiKeyScoped => match api_scope {
            Some(scope) => ResolvedCacheSalt {
                salt: format!("apikey:{scope}"),
                reusable: true,
                source: CacheSaltSource::ApiKeyScoped,
            },
            None => ResolvedCacheSalt {
                salt: next_ephemeral_salt(),
                reusable: false,
                source: CacheSaltSource::RequestLocal,
            },
        },
        DefaultSaltPolicy::LoopbackShared => {
            if input.api_keys_enabled {
                if let Some(scope) = api_scope {
                    return ResolvedCacheSalt {
                        salt: format!("apikey:{scope}"),
                        reusable: true,
                        source: CacheSaltSource::ApiKeyScoped,
                    };
                }
                return ResolvedCacheSalt {
                    salt: next_ephemeral_salt(),
                    reusable: false,
                    source: CacheSaltSource::RequestLocal,
                };
            }
            if !input.is_non_loopback {
                return ResolvedCacheSalt {
                    salt: "loopback:shared".to_owned(),
                    reusable: true,
                    source: CacheSaltSource::LoopbackShared,
                };
            }
            ResolvedCacheSalt {
                salt: next_ephemeral_salt(),
                reusable: false,
                source: CacheSaltSource::RequestLocal,
            }
        }
    }
}

/// Normalizes an [`EngineSubmitEnvelope`] at the engine ingress boundary (shared by HTTP & `InProcessEngine`).
///
/// Whenever `cache_salt` is empty or whitespace-only, assigns a unique one-shot ephemeral
/// anonymous salt that is never reused across requests, preventing cross-client KV/GDN cache
/// contamination. Non-empty `cache_salt` strings are preserved verbatim as opaque identifiers.
#[must_use]
pub fn normalize_submit_envelope(mut env: EngineSubmitEnvelope) -> EngineSubmitEnvelope {
    if env.cache_salt.trim().is_empty() {
        env.cache_salt = next_ephemeral_salt();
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

#[cfg(test)]
mod tests {
    use prism_protocol::DefaultSaltPolicy;

    use super::{CacheSaltInput, CacheSaltSource, resolve_cache_salt};

    #[test]
    fn explicit_header_overrides_all_other_inputs_including_no_disk_cache() {
        let res = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("tenant-custom-salt"),
            prompt_cache_key: Some("pck-1"),
            anthropic_cache_control_scope: Some("ephemeral"),
            default_policy: DefaultSaltPolicy::RequestLocal,
            api_key_scope: Some("org-a"),
            api_keys_enabled: true,
            is_non_loopback: true,
            no_disk_cache: true,
        });
        assert_eq!(res.source, CacheSaltSource::ExplicitHeader);
        assert!(res.reusable);
        assert_eq!(res.salt, "key:org-a:exp:tenant-custom-salt");

        let unscoped = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("  tenant-custom-salt  "),
            ..Default::default()
        });
        assert_eq!(unscoped.source, CacheSaltSource::ExplicitHeader);
        assert!(unscoped.reusable);
        assert_eq!(unscoped.salt, "exp:tenant-custom-salt");

        // Whitespace-only explicit salt is ignored.
        let blank = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("   \t"),
            prompt_cache_key: Some("pck-1"),
            default_policy: DefaultSaltPolicy::LoopbackShared,
            ..Default::default()
        });
        assert_eq!(blank.source, CacheSaltSource::PromptCacheKey);
        assert_eq!(blank.salt, "pck:pck-1");
    }

    #[test]
    fn no_disk_cache_hard_lock_forces_unique_request_local_without_explicit_header() {
        let input = CacheSaltInput {
            explicit_salt: None,
            prompt_cache_key: Some("shared-pck"),
            anthropic_cache_control_scope: Some("shared-acc"),
            default_policy: DefaultSaltPolicy::LoopbackShared,
            api_key_scope: Some("tenant-1"),
            api_keys_enabled: true,
            is_non_loopback: false,
            no_disk_cache: true,
        };
        let a = resolve_cache_salt(&input);
        let b = resolve_cache_salt(&input);
        assert_eq!(a.source, CacheSaltSource::RequestLocal);
        assert_eq!(b.source, CacheSaltSource::RequestLocal);
        assert!(!a.reusable);
        assert!(!b.reusable);
        assert_ne!(a.salt, b.salt);
    }

    #[test]
    fn prompt_cache_key_and_anthropic_cache_control_isolate_by_api_key_scope() {
        let pck_scoped = resolve_cache_salt(&CacheSaltInput {
            prompt_cache_key: Some(" sess-42 "),
            anthropic_cache_control_scope: Some("ephemeral"),
            api_key_scope: Some("key-alpha"),
            api_keys_enabled: true,
            ..Default::default()
        });
        assert_eq!(pck_scoped.source, CacheSaltSource::PromptCacheKey);
        assert!(pck_scoped.reusable);
        assert_eq!(pck_scoped.salt, "key:key-alpha:pck:sess-42");

        let pck_unscoped = resolve_cache_salt(&CacheSaltInput {
            prompt_cache_key: Some("sess-42"),
            api_key_scope: Some("key-alpha"),
            api_keys_enabled: false,
            ..Default::default()
        });
        assert_eq!(pck_unscoped.source, CacheSaltSource::PromptCacheKey);
        assert_eq!(pck_unscoped.salt, "pck:sess-42");

        let acc_scoped = resolve_cache_salt(&CacheSaltInput {
            prompt_cache_key: Some("   "),
            anthropic_cache_control_scope: Some("org"),
            api_key_scope: Some("key-beta"),
            api_keys_enabled: true,
            ..Default::default()
        });
        assert_eq!(acc_scoped.source, CacheSaltSource::AnthropicCacheControl);
        assert!(acc_scoped.reusable);
        assert_eq!(acc_scoped.salt, "key:key-beta:acc:org");

        let acc_unscoped = resolve_cache_salt(&CacheSaltInput {
            anthropic_cache_control_scope: Some("org"),
            api_keys_enabled: false,
            ..Default::default()
        });
        assert_eq!(acc_unscoped.source, CacheSaltSource::AnthropicCacheControl);
        assert_eq!(acc_unscoped.salt, "acc:org");
    }

    #[test]
    fn default_policies_enforce_tenant_and_non_loopback_defenses() {
        let req_local = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::RequestLocal,
            api_key_scope: Some("key-1"),
            api_keys_enabled: true,
            ..Default::default()
        });
        assert_eq!(req_local.source, CacheSaltSource::RequestLocal);
        assert!(!req_local.reusable);

        let key_scoped = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::ApiKeyScoped,
            api_key_scope: Some("key-1"),
            ..Default::default()
        });
        assert_eq!(key_scoped.source, CacheSaltSource::ApiKeyScoped);
        assert!(key_scoped.reusable);
        assert_eq!(key_scoped.salt, "apikey:key-1");

        let key_scoped_missing = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::ApiKeyScoped,
            api_key_scope: None,
            ..Default::default()
        });
        assert_eq!(key_scoped_missing.source, CacheSaltSource::RequestLocal);
        assert!(!key_scoped_missing.reusable);

        // LoopbackShared with api_keys_enabled downgrades to ApiKeyScoped.
        let lb_with_keys = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::LoopbackShared,
            api_key_scope: Some("tenant-z"),
            api_keys_enabled: true,
            is_non_loopback: true,
            ..Default::default()
        });
        assert_eq!(lb_with_keys.source, CacheSaltSource::ApiKeyScoped);
        assert!(lb_with_keys.reusable);
        assert_eq!(lb_with_keys.salt, "apikey:tenant-z");

        // LoopbackShared with !api_keys_enabled && !is_non_loopback shares loopback:shared.
        let lb_shared = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::LoopbackShared,
            api_keys_enabled: false,
            is_non_loopback: false,
            ..Default::default()
        });
        assert_eq!(lb_shared.source, CacheSaltSource::LoopbackShared);
        assert!(lb_shared.reusable);
        assert_eq!(lb_shared.salt, "loopback:shared");

        // Non-loopback without key never shares cache.
        let non_lb = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::LoopbackShared,
            api_keys_enabled: false,
            is_non_loopback: true,
            ..Default::default()
        });
        assert_eq!(non_lb.source, CacheSaltSource::RequestLocal);
        assert!(!non_lb.reusable);
    }

    #[test]
    fn non_loopback_without_api_keys_isolates_prompt_cache_key_and_anthropic_scope_to_request_local() {
        let pck_input = CacheSaltInput {
            prompt_cache_key: Some("shared-pck"),
            default_policy: DefaultSaltPolicy::LoopbackShared,
            api_keys_enabled: false,
            is_non_loopback: true,
            ..Default::default()
        };
        let pck_a = resolve_cache_salt(&pck_input);
        let pck_b = resolve_cache_salt(&pck_input);
        assert_eq!(pck_a.source, CacheSaltSource::RequestLocal);
        assert_eq!(pck_b.source, CacheSaltSource::RequestLocal);
        assert!(!pck_a.reusable);
        assert!(!pck_b.reusable);
        assert!(pck_a.salt.starts_with("anon:"));
        assert!(pck_b.salt.starts_with("anon:"));
        assert_ne!(pck_a.salt, pck_b.salt);

        let acc_input = CacheSaltInput {
            anthropic_cache_control_scope: Some("ephemeral"),
            default_policy: DefaultSaltPolicy::LoopbackShared,
            api_keys_enabled: false,
            is_non_loopback: true,
            ..Default::default()
        };
        let acc_a = resolve_cache_salt(&acc_input);
        let acc_b = resolve_cache_salt(&acc_input);
        assert_eq!(acc_a.source, CacheSaltSource::RequestLocal);
        assert_eq!(acc_b.source, CacheSaltSource::RequestLocal);
        assert!(!acc_a.reusable);
        assert!(!acc_b.reusable);
        assert!(acc_a.salt.starts_with("anon:"));
        assert!(acc_b.salt.starts_with("anon:"));
        assert_ne!(acc_a.salt, acc_b.salt);
    }

    #[test]
    fn explicit_header_prevents_namespace_spoofing_and_cross_tenant_collision() {
        let team_a_shared = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("shared-session"),
            api_key_scope: Some("team-a"),
            api_keys_enabled: true,
            is_non_loopback: true,
            ..Default::default()
        });
        let team_b_shared = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("shared-session"),
            api_key_scope: Some("team-b"),
            api_keys_enabled: true,
            is_non_loopback: true,
            ..Default::default()
        });
        assert_eq!(team_a_shared.salt, "key:team-a:exp:shared-session");
        assert_eq!(team_b_shared.salt, "key:team-b:exp:shared-session");
        assert_ne!(team_a_shared.salt, team_b_shared.salt);

        let team_a_default = resolve_cache_salt(&CacheSaltInput {
            default_policy: DefaultSaltPolicy::ApiKeyScoped,
            api_key_scope: Some("team-a"),
            api_keys_enabled: true,
            ..Default::default()
        });
        let team_b_spoof_apikey = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("apikey:team-a"),
            api_key_scope: Some("team-b"),
            api_keys_enabled: true,
            ..Default::default()
        });
        assert_eq!(team_a_default.salt, "apikey:team-a");
        assert_eq!(team_b_spoof_apikey.salt, "key:team-b:exp:apikey:team-a");
        assert_ne!(team_b_spoof_apikey.salt, team_a_default.salt);

        let team_a_pck = resolve_cache_salt(&CacheSaltInput {
            prompt_cache_key: Some("sess"),
            api_key_scope: Some("team-a"),
            api_keys_enabled: true,
            ..Default::default()
        });
        let team_b_spoof_pck = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("key:team-a:pck:sess"),
            api_key_scope: Some("team-b"),
            api_keys_enabled: true,
            ..Default::default()
        });
        assert_ne!(team_b_spoof_pck.salt, team_a_pck.salt);

        let loopback_spoof = resolve_cache_salt(&CacheSaltInput {
            explicit_salt: Some("apikey:team-a"),
            api_keys_enabled: false,
            ..Default::default()
        });
        assert_eq!(loopback_spoof.salt, "exp:apikey:team-a");
        assert_ne!(loopback_spoof.salt, team_a_default.salt);
    }
}
