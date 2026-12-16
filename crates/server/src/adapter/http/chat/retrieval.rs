//! OnDemand sleep/wake resolution and deterministic weight fingerprinting for `/v1/embeddings` and `/v1/rerank`.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use axum::response::Response;
use prism_engine::error::InferError;
use prism_engine::policy::exact_cache::ExactCache;
use prism_engine::policy::pii::RedactSession;
use prism_engine::runtime::causal_lm::CausalLmModel;
use prism_engine::runtime::encoder::BertEncoderModel;
use prism_engine::runtime::pool::ModelPool;
use prism_protocol::{EngineRuntimeStatus, EngineSubmitEnvelope, ModelSpec};

use crate::adapter::http::{AppState, error_response, spillover_or_err_with_pii};
use crate::domain::SpilloverTrigger;
use crate::infra::enterprise::api_keys::ApiKeyLease;

/// Holds a live awake engine reference for the duration of an embedding/rerank request so
/// `OnDemand` idle-unload (`Arc::strong_count > 1`) cannot sleep it mid-execution.
pub(super) enum RetrievalEngine {
    Causal(Arc<CausalLmModel>),
    Encoder(Arc<BertEncoderModel>),
}

impl RetrievalEngine {
    pub(super) fn embed_text_with_policy(
        &self,
        pool: &ModelPool,
        text: &str,
        no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        match self {
            Self::Causal(m) => m.embed_last_token_with_policy(text, no_disk_cache),
            Self::Encoder(m) => m.embed(pool.device(), text, None),
        }
    }

    pub(super) fn rerank_documents_batch_with_policy(
        &self,
        pool: &ModelPool,
        query: &str,
        documents: &[String],
        no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        match self {
            Self::Causal(m) => m.rerank_batch_yes_no_with_policy(query, documents, no_disk_cache),
            Self::Encoder(m) => {
                let mut scores = Vec::with_capacity(documents.len());
                let mut total_toks = 0usize;
                for doc in documents {
                    let (score, toks) = m.rerank_score(pool.device(), query, doc)?;
                    scores.push(score);
                    total_toks = total_toks.saturating_add(toks);
                }
                Ok((scores, total_toks))
            }
        }
    }
}

/// Resolves a deterministic weight fingerprint even for `BertEncoderModel` or never-woken `OnDemand` models.
pub(super) fn resolve_reliable_weight_fingerprint(
    pool: &ModelPool,
    model_id: &str,
    spec: &ModelSpec,
) -> String {
    if let Some(fp) = pool.weight_fingerprint(model_id)
        && !fp.trim().is_empty()
    {
        return fp;
    }

    let mut parts: Vec<Vec<u8>> = vec![
        b"prism-retrieval-fp-v1".to_vec(),
        spec.id.as_bytes().to_vec(),
        spec.path.as_bytes().to_vec(),
        format!(
            "{:?}:{:?}:{}:{:?}",
            spec.quantization, spec.kv_cache_dtype, spec.max_context_len, spec.default_dimensions
        )
        .into_bytes(),
    ];

    if let Some(meta) = pool.artifact_metadata(model_id) {
        parts.push(
            format!(
                "art:{}:{}:{}:{}:{}",
                meta.source_sha256,
                meta.quant_scheme,
                meta.tensor_count,
                meta.weight_layout_ver,
                meta.hal_arch_tag
            )
            .into_bytes(),
        );
    }

    let base_path = Path::new(&spec.path);
    push_path_metadata(&mut parts, base_path);
    if base_path.is_dir() {
        for name in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model.prism",
        ] {
            push_path_metadata(&mut parts, &base_path.join(name));
        }
    }

    let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    format!("fp:{}", ExactCache::hash_parts(&slices))
}

fn push_path_metadata(parts: &mut Vec<Vec<u8>>, path: &Path) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let modified_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    parts.push(format!("{file_name}:{}:{modified_nanos}", meta.len()).into_bytes());
}

fn resolve_any_retrieval_engine(
    pool: &ModelPool,
    model_id: &str,
) -> Result<RetrievalEngine, InferError> {
    match pool.get_causal(model_id) {
        Ok(m) => Ok(RetrievalEngine::Causal(m)),
        Err(InferError::InvalidRequest(msg)) if msg.contains("is an encoder model") => {
            pool.get_encoder(model_id).map(RetrievalEngine::Encoder)
        }
        Err(e) => Err(e),
    }
}

pub(super) async fn resolve_retrieval_with_spillover(
    state: &AppState,
    model_id: &str,
    envelope: &EngineSubmitEnvelope,
    endpoint_path: &str,
    outbound_json: &[u8],
    pii_session: &mut Option<RedactSession>,
    api_key_lease: &mut Option<ApiKeyLease>,
) -> Result<RetrievalEngine, Response> {
    let model_state = state
        .pool
        .list_states()
        .into_iter()
        .find(|m| m.model_id == model_id);

    if state.enterprise.spillover.is_enabled()
        && let Some(st) = model_state.as_ref()
    {
        if st.runtime_status == EngineRuntimeStatus::Starting {
            if let Some(resp) = spillover_or_err_with_pii(
                state,
                SpilloverTrigger::WakeWindowTimeout,
                envelope.no_disk_cache,
                endpoint_path,
                outbound_json,
                false,
                pii_session.take(),
                api_key_lease,
            )
            .await?
            {
                return Err(resp);
            }
        } else if st.runtime_status == EngineRuntimeStatus::Sleeping {
            let pool = Arc::clone(&state.pool);
            let id = model_id.to_owned();
            let wake_timeout = Duration::from_millis(state.queue_timeout_ms.min(2_000));
            let wake_res = tokio::time::timeout(
                wake_timeout,
                tokio::task::spawn_blocking(move || resolve_any_retrieval_engine(&pool, &id)),
            )
            .await;
            match wake_res {
                Ok(Ok(Ok(engine))) => return Ok(engine),
                Ok(Ok(Err(e))) if matches!(e, InferError::PlacementFused(_)) => {
                    if let Some(resp) = spillover_or_err_with_pii(
                        state,
                        SpilloverTrigger::WakeWindowTimeout,
                        envelope.no_disk_cache,
                        endpoint_path,
                        outbound_json,
                        false,
                        pii_session.take(),
                        api_key_lease,
                    )
                    .await?
                    {
                        return Err(resp);
                    }
                    return Err(error_response(e));
                }
                Ok(Ok(Err(e))) => return Err(error_response(e)),
                Ok(Err(e)) => {
                    return Err(error_response(InferError::InvalidRequest(format!(
                        "wake worker join error: {e}"
                    ))));
                }
                Err(_) => {
                    if let Some(resp) = spillover_or_err_with_pii(
                        state,
                        SpilloverTrigger::WakeWindowTimeout,
                        envelope.no_disk_cache,
                        endpoint_path,
                        outbound_json,
                        false,
                        pii_session.take(),
                        api_key_lease,
                    )
                    .await?
                    {
                        return Err(resp);
                    }
                    return Err(error_response(InferError::TooManyRequests(format!(
                        "model '{model_id}' wake window timed out"
                    ))));
                }
            }
        }
    }

    let result = if model_state.is_some_and(|st| st.runtime_status == EngineRuntimeStatus::Sleeping) {
        let pool = Arc::clone(&state.pool);
        let id = model_id.to_owned();
        tokio::task::spawn_blocking(move || resolve_any_retrieval_engine(&pool, &id))
            .await
            .map_err(|err| {
                error_response(InferError::InvalidRequest(format!(
                    "wake worker failed: {err}"
                )))
            })?
    } else {
        resolve_any_retrieval_engine(&state.pool, model_id)
    };

    match result {
        Ok(engine) => Ok(engine),
        Err(e @ InferError::PlacementFused(_)) => {
            if let Some(resp) = spillover_or_err_with_pii(
                state,
                SpilloverTrigger::WakeWindowTimeout,
                envelope.no_disk_cache,
                endpoint_path,
                outbound_json,
                false,
                pii_session.take(),
                api_key_lease,
            )
            .await?
            {
                return Err(resp);
            }
            Err(error_response(e))
        }
        Err(e) => Err(error_response(e)),
    }
}
