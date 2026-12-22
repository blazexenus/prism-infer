//! Zero-copy in-process engine facade for Apple Silicon UMA / Desktop (`WorkerIsolation::InProcess`).
//!
//! Exposes direct Rust calls to `ModelPool` without HTTP/JSON serialization or TCP sockets.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use prism_hal::{HalDevice, HalDeviceInfo};
use prism_protocol::{
    EngineRuntimeStatus, EngineSubmitEnvelope, EnterpriseConfig, ExactCacheStatus, HardwareConfig,
    ModelSpec, ReconcileModelState, ReconcileModelTarget, ResidencyMode,
};
use serde::{Deserialize, Serialize};

use crate::error::InferError;
use crate::frontend::StructuredGrammarPlan;
use crate::policy::exact_cache::{CachedPayload, ExactCache, ExactCacheKey};
use crate::policy::pii::{PiiRedactor, RedactStreamRestorer};
use crate::policy::{normalize_submit_envelope, validate_request_media_limit};
use crate::scheduler::telemetry::{TelemetryStructuredSummary, global_telemetry};
use crate::runtime::causal_lm::{
    GenerateChatRequest, GenerationOutput, PreparedChat, SamplingParams,
};
use crate::runtime::pool::ModelPool;
use crate::runtime::tokenizer::{ChatMessageInput, StructuredChatMessage};
use crate::runtime::vision::{MediaAttachment, mix_media_attachments_salt};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedChatOutput {
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: String,
    radix_hit_tokens: usize,
}

fn apply_envelope_sampling_overrides(
    base: &SamplingParams,
    envelope: &EngineSubmitEnvelope,
) -> SamplingParams {
    let mut out = base.clone();
    if let Some(top_k) = envelope.top_k {
        out.top_k = top_k as usize;
    }
    if let Some(min_p) = envelope.min_p {
        out.min_p = min_p;
    }
    if let Some(rep) = envelope.repetition_penalty {
        out.repetition_penalty = rep;
    }
    out
}

fn hash_in_process_chat_request(
    messages: &[ChatMessageInput],
    media: &[MediaAttachment],
    params: &SamplingParams,
    envelope: &EngineSubmitEnvelope,
    pii_redaction: bool,
) -> String {
    let mut parts: Vec<Vec<u8>> = Vec::with_capacity(messages.len() * 2 + media.len() + 12);
    parts.push(b"in_process_chat".to_vec());
    for m in messages {
        parts.push(m.role.as_bytes().to_vec());
        parts.push(m.content.as_bytes().to_vec());
    }
    parts.push((media.len() as u64).to_le_bytes().to_vec());
    for att in media {
        parts.push(att.mime_type.as_bytes().to_vec());
        parts.push(att.sha256.to_vec());
    }
    parts.push((params.max_tokens as u64).to_le_bytes().to_vec());
    parts.push(params.temperature.to_bits().to_le_bytes().to_vec());
    parts.push(params.top_p.to_bits().to_le_bytes().to_vec());
    parts.push((params.top_k as u64).to_le_bytes().to_vec());
    parts.push(params.min_p.to_bits().to_le_bytes().to_vec());
    parts.push(params.repetition_penalty.to_bits().to_le_bytes().to_vec());
    parts.push(params.frequency_penalty.to_bits().to_le_bytes().to_vec());
    parts.push(params.seed.to_le_bytes().to_vec());
    parts.push(vec![
        u8::from(pii_redaction),
        envelope.enable_thinking.map_or(2, u8::from),
    ]);
    parts.push(
        envelope
            .reasoning_effort
            .as_deref()
            .unwrap_or_default()
            .as_bytes()
            .to_vec(),
    );
    let slices: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    ExactCache::hash_parts(&slices)
}

#[derive(Clone)]
pub struct InProcessEngine {
    pool: Arc<ModelPool>,
    enterprise: EnterpriseConfig,
    exact_cache: Arc<ExactCache>,
}

impl InProcessEngine {
    pub fn initialize(hardware: HardwareConfig) -> Result<Self, InferError> {
        Self::initialize_with_enterprise(hardware, EnterpriseConfig::default())
    }

    pub fn initialize_with_enterprise(
        hardware: HardwareConfig,
        enterprise: EnterpriseConfig,
    ) -> Result<Self, InferError> {
        Self::initialize_with_run_mode(hardware, enterprise, prism_protocol::RunMode::OnlineServe)
    }

    pub fn initialize_with_run_mode(
        hardware: HardwareConfig,
        enterprise: EnterpriseConfig,
        run_mode: prism_protocol::RunMode,
    ) -> Result<Self, InferError> {
        let plugin_dir = if hardware.hal_plugin_dir.trim().is_empty() {
            None
        } else {
            Some(Path::new(hardware.hal_plugin_dir.as_str()))
        };
        let device = HalDevice::initialize(hardware.accel_backend, plugin_dir)?;
        let exact_cache = Arc::new(ExactCache::new(enterprise.exact_cache_mb));
        Ok(Self {
            pool: Arc::new(ModelPool::with_run_mode(device, hardware, run_mode)),
            enterprise,
            exact_cache,
        })
    }

    #[must_use]
    pub const fn enterprise_config(&self) -> &EnterpriseConfig {
        &self.enterprise
    }

    #[must_use]
    pub fn exact_cache(&self) -> &ExactCache {
        &self.exact_cache
    }

    #[must_use]
    pub fn telemetry_summary(&self) -> TelemetryStructuredSummary {
        global_telemetry().snapshot().structured_summary()
    }

    #[must_use]
    pub fn pool(&self) -> Arc<ModelPool> {
        Arc::clone(&self.pool)
    }

    pub fn device_info(&self) -> &HalDeviceInfo {
        self.pool.device().info()
    }

    pub fn load_model(&self, spec: ModelSpec, prism_override: Option<&Path>) -> ReconcileModelState {
        self.pool.load_model(spec, prism_override)
    }

    pub fn reconcile(&self, targets: Vec<ReconcileModelTarget>) -> Vec<ReconcileModelState> {
        self.pool.reconcile(targets)
    }

    pub fn set_residency(
        &self,
        model_id: &str,
        residency: ResidencyMode,
    ) -> Result<ReconcileModelState, InferError> {
        self.pool.set_residency(model_id, residency)
    }

    pub fn list_models(&self) -> Vec<ReconcileModelState> {
        self.pool.list_states()
    }

    /// Prepares structured chat messages (supporting `name`, `tool_call_id`,
    /// `reasoning_content`, and `tool_calls`) via the target model's Jinja `chat_template`.
    pub fn prepare_chat_structured(
        &self,
        model_id: &str,
        messages: &[StructuredChatMessage],
        has_media: bool,
        grammar: Option<&StructuredGrammarPlan>,
        tools: Option<&[serde_json::Value]>,
        explicit_thinking: Option<bool>,
    ) -> Result<PreparedChat, InferError> {
        let model = self.pool.get_causal(model_id)?;
        model.prepare_chat_structured(messages, has_media, grammar, tools, explicit_thinking)
    }

    pub fn chat<F>(
        &self,
        model_id: &str,
        messages: &[ChatMessageInput],
        params: &SamplingParams,
        envelope: &EngineSubmitEnvelope,
        cancel: &Arc<AtomicBool>,
        on_delta: F,
    ) -> Result<GenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let req = GenerateChatRequest {
            messages,
            media: &[],
            params,
            envelope,
            cancel,
        };
        self.chat_with_request(model_id, &req, on_delta)
    }

    /// Executes multimodal chat generation directly against the in-process model pool.
    pub fn chat_with_request<F>(
        &self,
        model_id: &str,
        req: &GenerateChatRequest<'_>,
        mut on_delta: F,
    ) -> Result<GenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let spec = self.pool.model_spec(model_id);
        validate_request_media_limit(req.media, spec.as_ref())?;
        let mut normalized_envelope = normalize_submit_envelope(req.envelope.clone());
        if !req.media.is_empty() {
            mix_media_attachments_salt(&mut normalized_envelope, req.media);
        }
        let effective_params = apply_envelope_sampling_overrides(req.params, &normalized_envelope);
        let cache_eligible = effective_params.temperature.abs() <= f32::EPSILON
            && !req.cancel.load(Ordering::Acquire);

        let (cache_key, cache_status) = if let Some(spec_ref) = spec.as_ref()
            && let Some(weight_fp) = self.pool.weight_fingerprint(model_id)
            && !self.pool.list_states().into_iter().any(|m| {
                m.model_id == spec_ref.id && m.runtime_status == EngineRuntimeStatus::Failed
            }) {
            let key = ExactCacheKey {
                cache_salt: normalized_envelope.cache_salt.clone(),
                model_id: model_id.to_owned(),
                weight_fingerprint: weight_fp,
                request_hash: hash_in_process_chat_request(
                    req.messages,
                    req.media,
                    &effective_params,
                    &normalized_envelope,
                    self.enterprise.pii_redaction,
                ),
            };
            let (status, cached_hit) =
                self.exact_cache
                    .get(&key, cache_eligible, normalized_envelope.no_disk_cache);
            if let Some(hit) = cached_hit
                && let Ok(cached) = serde_json::from_slice::<CachedChatOutput>(&hit.body)
            {
                if !cached.text.is_empty() {
                    on_delta(&cached.text);
                }
                return Ok(GenerationOutput {
                    text: cached.text,
                    prompt_tokens: cached.prompt_tokens,
                    completion_tokens: cached.completion_tokens,
                    finish_reason: cached.finish_reason,
                    radix_hit_tokens: cached.radix_hit_tokens,
                    disk_write_bytes: 0,
                });
            }
            (Some(key), status)
        } else {
            (None, ExactCacheStatus::Bypass)
        };

        let model = self.pool.get_causal(model_id)?;
        let out = if !self.enterprise.pii_redaction {
            let effective_req = GenerateChatRequest {
                messages: req.messages,
                media: req.media,
                params: &effective_params,
                envelope: &normalized_envelope,
                cancel: req.cancel,
            };
            model.generate_chat(
                self.pool.device(),
                self.pool.radix(),
                &effective_req,
                on_delta,
            )?
        } else {
            let mut sess = PiiRedactor::new().start_session();
            let redacted_msgs: Vec<ChatMessageInput> = req
                .messages
                .iter()
                .map(|m| ChatMessageInput {
                    role: m.role.clone(),
                    content: sess.redact_text(&m.content),
                })
                .collect();
            let effective_req = GenerateChatRequest {
                messages: &redacted_msgs,
                media: req.media,
                params: &effective_params,
                envelope: &normalized_envelope,
                cancel: req.cancel,
            };
            let mut restorer = RedactStreamRestorer::new();
            let mut out = model.generate_chat(
                self.pool.device(),
                self.pool.radix(),
                &effective_req,
                |piece| {
                    let restored = restorer.push(piece, &sess);
                    if !restored.is_empty() {
                        on_delta(&restored);
                    }
                },
            )?;
            let tail = restorer.finish();
            if !tail.is_empty() {
                on_delta(&tail);
            }
            out.text = sess.restore_text(&out.text);
            out
        };

        if cache_status == ExactCacheStatus::Miss
            && let Some(key) = cache_key
            && let Ok(body) = serde_json::to_vec(&CachedChatOutput {
                text: out.text.clone(),
                prompt_tokens: out.prompt_tokens,
                completion_tokens: out.completion_tokens,
                finish_reason: out.finish_reason.clone(),
                radix_hit_tokens: out.radix_hit_tokens,
            })
        {
            self.exact_cache.insert(
                key,
                CachedPayload {
                    content_type: "application/json",
                    body,
                },
                cache_eligible,
                normalized_envelope.no_disk_cache,
            );
        }
        Ok(out)
    }

    pub fn embed(
        &self,
        model_id: &str,
        text: &str,
        dimensions: Option<usize>,
    ) -> Result<(Vec<f32>, usize), InferError> {
        self.embed_with_envelope(
            model_id,
            text,
            dimensions,
            &EngineSubmitEnvelope::default(),
        )
    }

    pub fn embed_with_envelope(
        &self,
        model_id: &str,
        text: &str,
        dimensions: Option<usize>,
        envelope: &EngineSubmitEnvelope,
    ) -> Result<(Vec<f32>, usize), InferError> {
        let Some(spec) = self.pool.model_spec(model_id) else {
            return Err(InferError::ModelNotFound(model_id.to_owned()));
        };
        if let Some(st) = self
            .pool
            .list_states()
            .into_iter()
            .find(|m| m.model_id == spec.id)
            && st.runtime_status == EngineRuntimeStatus::Failed
        {
            return Err(InferError::InvalidRequest(format!(
                "model '{model_id}' is not ready: {}",
                st.message
            )));
        }
        let effective_envelope = normalize_submit_envelope(envelope.clone());
        let effective_dims = dimensions.or_else(|| spec.default_dimensions.map(|d| d as usize));
        let weight_fp = self.pool.weight_fingerprint(model_id).unwrap_or_default();
        let dims_bytes = effective_dims.unwrap_or(0).to_le_bytes();
        let cache_key = ExactCacheKey {
            cache_salt: effective_envelope.cache_salt.clone(),
            model_id: model_id.to_owned(),
            weight_fingerprint: weight_fp,
            request_hash: ExactCache::hash_parts(&[
                b"in_process_embed",
                text.as_bytes(),
                &dims_bytes,
                &[u8::from(self.enterprise.pii_redaction)],
            ]),
        };
        let (cache_status, cached_hit) =
            self.exact_cache
                .get(&cache_key, true, effective_envelope.no_disk_cache);
        if let Some(hit) = cached_hit
            && let Ok(cached) = serde_json::from_slice::<(Vec<f32>, usize)>(&hit.body)
        {
            return Ok(cached);
        }

        let effective_text = if self.enterprise.pii_redaction {
            let mut sess = PiiRedactor::new().start_session();
            sess.redact_text(text)
        } else {
            text.to_owned()
        };
        let (mut vec, toks) = self.pool.embed_text_with_policy(
            model_id,
            &effective_text,
            effective_envelope.no_disk_cache,
        )?;
        if let Some(d) = effective_dims
            && d > 0
            && d < vec.len()
        {
            vec.truncate(d);
            crate::runtime::encoder::l2_normalize_slice(&mut vec);
        }
        let result = (vec, toks);
        if cache_status == ExactCacheStatus::Miss
            && let Ok(body) = serde_json::to_vec(&result)
        {
            self.exact_cache.insert(
                cache_key,
                CachedPayload {
                    content_type: "application/json",
                    body,
                },
                true,
                effective_envelope.no_disk_cache,
            );
        }
        Ok(result)
    }

    pub fn embed_batch(
        &self,
        model_id: &str,
        texts: &[String],
        dimensions: Option<usize>,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        self.embed_batch_with_envelope(
            model_id,
            texts,
            dimensions,
            &EngineSubmitEnvelope::default(),
        )
    }

    pub fn embed_batch_with_policy(
        &self,
        model_id: &str,
        texts: &[String],
        dimensions: Option<usize>,
        no_disk_cache: bool,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        let envelope = EngineSubmitEnvelope {
            no_disk_cache,
            ..Default::default()
        };
        self.embed_batch_with_envelope(model_id, texts, dimensions, &envelope)
    }

    pub fn embed_batch_with_envelope(
        &self,
        model_id: &str,
        texts: &[String],
        dimensions: Option<usize>,
        envelope: &EngineSubmitEnvelope,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return self
                .embed_with_envelope(model_id, &texts[0], dimensions, envelope)
                .map(|r| vec![r]);
        }
        let Some(spec) = self.pool.model_spec(model_id) else {
            return Err(InferError::ModelNotFound(model_id.to_owned()));
        };
        if let Some(st) = self
            .pool
            .list_states()
            .into_iter()
            .find(|m| m.model_id == spec.id)
            && st.runtime_status == EngineRuntimeStatus::Failed
        {
            return Err(InferError::InvalidRequest(format!(
                "model '{model_id}' is not ready: {}",
                st.message
            )));
        }
        let effective_envelope = normalize_submit_envelope(envelope.clone());
        let effective_dims = dimensions.or_else(|| spec.default_dimensions.map(|d| d as usize));
        let weight_fp = self.pool.weight_fingerprint(model_id).unwrap_or_default();
        let dims_bytes = effective_dims.unwrap_or(0).to_le_bytes();

        let mut results: Vec<Option<(Vec<f32>, usize)>> = vec![None; texts.len()];
        let mut miss_indices = Vec::new();
        let mut miss_keys = Vec::new();
        let mut miss_texts = Vec::new();
        let mut pii_sess = self
            .enterprise
            .pii_redaction
            .then(|| PiiRedactor::new().start_session());

        for (idx, text) in texts.iter().enumerate() {
            let cache_key = ExactCacheKey {
                cache_salt: effective_envelope.cache_salt.clone(),
                model_id: model_id.to_owned(),
                weight_fingerprint: weight_fp.clone(),
                request_hash: ExactCache::hash_parts(&[
                    b"in_process_embed",
                    text.as_bytes(),
                    &dims_bytes,
                    &[u8::from(self.enterprise.pii_redaction)],
                ]),
            };
            let (cache_status, cached_hit) =
                self.exact_cache
                    .get(&cache_key, true, effective_envelope.no_disk_cache);
            if let Some(hit) = cached_hit
                && let Ok(cached) = serde_json::from_slice::<(Vec<f32>, usize)>(&hit.body)
            {
                results[idx] = Some(cached);
                continue;
            }
            let effective_text = if let Some(sess) = pii_sess.as_mut() {
                sess.redact_text(text)
            } else {
                text.clone()
            };
            miss_indices.push(idx);
            miss_keys.push((cache_status, cache_key));
            miss_texts.push(effective_text);
        }

        if !miss_texts.is_empty() {
            let computed = self.pool.embed_batch_with_policy(
                model_id,
                &miss_texts,
                effective_envelope.no_disk_cache,
            )?;
            for ((idx, (cache_status, cache_key)), (mut vec, toks)) in
                miss_indices.into_iter().zip(miss_keys).zip(computed)
            {
                if let Some(d) = effective_dims
                    && d > 0
                    && d < vec.len()
                {
                    vec.truncate(d);
                    crate::runtime::encoder::l2_normalize_slice(&mut vec);
                }
                let result = (vec, toks);
                if cache_status == ExactCacheStatus::Miss
                    && let Ok(body) = serde_json::to_vec(&result)
                {
                    self.exact_cache.insert(
                        cache_key,
                        CachedPayload {
                            content_type: "application/json",
                            body,
                        },
                        true,
                        effective_envelope.no_disk_cache,
                    );
                }
                results[idx] = Some(result);
            }
        }

        Ok(results.into_iter().flatten().collect())
    }

    pub fn rerank(
        &self,
        model_id: &str,
        query: &str,
        document: &str,
    ) -> Result<(f32, usize), InferError> {
        self.rerank_with_envelope(
            model_id,
            query,
            document,
            &EngineSubmitEnvelope::default(),
        )
    }

    pub fn rerank_with_envelope(
        &self,
        model_id: &str,
        query: &str,
        document: &str,
        envelope: &EngineSubmitEnvelope,
    ) -> Result<(f32, usize), InferError> {
        let Some(spec) = self.pool.model_spec(model_id) else {
            return Err(InferError::ModelNotFound(model_id.to_owned()));
        };
        if let Some(st) = self
            .pool
            .list_states()
            .into_iter()
            .find(|m| m.model_id == spec.id)
            && st.runtime_status == EngineRuntimeStatus::Failed
        {
            return Err(InferError::InvalidRequest(format!(
                "model '{model_id}' is not ready: {}",
                st.message
            )));
        }
        let effective_envelope = normalize_submit_envelope(envelope.clone());
        let weight_fp = self.pool.weight_fingerprint(model_id).unwrap_or_default();
        let cache_key = ExactCacheKey {
            cache_salt: effective_envelope.cache_salt.clone(),
            model_id: model_id.to_owned(),
            weight_fingerprint: weight_fp,
            request_hash: ExactCache::hash_parts(&[
                b"in_process_rerank",
                query.as_bytes(),
                document.as_bytes(),
                &[u8::from(self.enterprise.pii_redaction)],
            ]),
        };
        let (cache_status, cached_hit) =
            self.exact_cache
                .get(&cache_key, true, effective_envelope.no_disk_cache);
        if let Some(hit) = cached_hit
            && let Ok(cached) = serde_json::from_slice::<(f32, usize)>(&hit.body)
        {
            return Ok(cached);
        }

        let (effective_query, effective_doc) = if self.enterprise.pii_redaction {
            let mut sess = PiiRedactor::new().start_session();
            (sess.redact_text(query), sess.redact_text(document))
        } else {
            (query.to_owned(), document.to_owned())
        };
        let result = self.pool.rerank_document_with_policy(
            model_id,
            &effective_query,
            &effective_doc,
            effective_envelope.no_disk_cache,
        )?;
        if cache_status == ExactCacheStatus::Miss
            && let Ok(body) = serde_json::to_vec(&result)
        {
            self.exact_cache.insert(
                cache_key,
                CachedPayload {
                    content_type: "application/json",
                    body,
                },
                true,
                effective_envelope.no_disk_cache,
            );
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::vision::{MAX_IMAGES_PER_REQUEST_DEFAULT, MediaAttachment, MediaKind};

    #[test]
    fn in_process_chat_with_media_enforces_image_limit_and_chat_delegates()
    -> Result<(), Box<dyn std::error::Error>> {
        let engine = InProcessEngine::initialize(HardwareConfig::default())?;
        let cancel = Arc::new(AtomicBool::new(false));
        let params = SamplingParams::default();
        let envelope = EngineSubmitEnvelope::default();
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hi".to_owned(),
        }];

        let att = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
        let too_many = vec![att; MAX_IMAGES_PER_REQUEST_DEFAULT + 1];
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &too_many,
            params: &params,
            envelope: &envelope,
            cancel: &cancel,
        };
        let err = engine
            .chat_with_request("missing", &req, |_| {})
            .err()
            .ok_or("exceeding image limit must fail")?;
        assert!(matches!(err, InferError::InvalidRequest(_)));

        let missing_err = engine
            .chat("missing", &msgs, &params, &envelope, &cancel, |_| {})
            .err()
            .ok_or("missing model must return ModelNotFound")?;
        assert!(matches!(missing_err, InferError::ModelNotFound(_)));
        Ok(())
    }

    #[test]
    fn in_process_normalizes_empty_salts_to_ephemeral_and_preserves_explicit_salts()
    -> Result<(), Box<dyn std::error::Error>> {
        let norm_a = normalize_submit_envelope(EngineSubmitEnvelope::default());
        let norm_b = normalize_submit_envelope(EngineSubmitEnvelope {
            cache_salt: "   ".to_owned(),
            ..Default::default()
        });
        assert!(norm_a.cache_salt.starts_with("anon:"));
        assert!(norm_b.cache_salt.starts_with("anon:"));
        assert_ne!(norm_a.cache_salt, norm_b.cache_salt);

        let explicit = normalize_submit_envelope(EngineSubmitEnvelope {
            cache_salt: "opaque-client-bucket/42".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        });
        assert_eq!(explicit.cache_salt, "opaque-client-bucket/42");

        // End-to-end InProcessEngine isolation test: empty salt must NOT cross-hit Radix across calls,
        // while identical explicit opaque salt DOES hit on a follow-up turn.
        let tmp = tempfile::tempdir()?;
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(tmp.path().join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(tmp.path().join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let tensors = [
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ];
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(tmp.path().join("model.safetensors"), file_bytes)?;

        let engine = InProcessEngine::initialize(HardwareConfig {
            accel_backend: prism_protocol::AccelBackend::Cpu,
            l2_kv_pinned_gb: Some(1),
            radix_l3_nvme_dir: String::new(),
            ..Default::default()
        })?;
        let state = engine.load_model(
            ModelSpec {
                id: "tiny-inproc".to_owned(),
                aliases: Vec::new(),
                path: tmp.path().to_string_lossy().into_owned(),
                task: prism_protocol::ModelTaskKind::Chat,
                quantization: prism_protocol::QuantizationMode::Float,
                kv_cache_dtype: prism_protocol::KvCacheDtype::Fp16,
                residency: ResidencyMode::Always,
                max_context_len: 128,
                sla_min_kv_tokens: 128,
                sla_target_tpot_ms: 50,
                hard_fuse_tpot_ms: 500,
                mtp_steps: "auto".to_owned(),
                default_dimensions: None,
                idle_unload_secs: None,
                mm_max_images_per_req: None,
                mm_max_pixels: None,
                defaults: Default::default(),
            },
            None,
        );
        assert_eq!(
            state.runtime_status,
            prism_protocol::EngineRuntimeStatus::Ready
        );

        let cancel = Arc::new(AtomicBool::new(false));
        let params = SamplingParams {
            max_tokens: 2,
            temperature: 0.0,
            ..Default::default()
        };
        let msgs_turn1 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }];
        let anon_env = EngineSubmitEnvelope::default();
        let out_anon_1 = engine.chat("tiny-inproc", &msgs_turn1, &params, &anon_env, &cancel, |_| {})?;
        assert_eq!(out_anon_1.radix_hit_tokens, 0);

        let msgs_turn2 = vec![
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            },
            ChatMessageInput {
                role: "assistant".to_owned(),
                content: out_anon_1.text.clone(),
            },
            ChatMessageInput {
                role: "user".to_owned(),
                content: "world".to_owned(),
            },
        ];
        // Second anonymous call MUST get a fresh ephemeral salt -> 0 Radix hit!
        let out_anon_2 = engine.chat("tiny-inproc", &msgs_turn2, &params, &anon_env, &cancel, |_| {})?;
        assert_eq!(out_anon_2.radix_hit_tokens, 0);

        // Explicit opaque salt preserves verbatim and hits on follow-up turn.
        let explicit_env = EngineSubmitEnvelope {
            cache_salt: "opaque-inproc-tenant#1".to_owned(),
            ..Default::default()
        };
        let out_exp_1 =
            engine.chat("tiny-inproc", &msgs_turn1, &params, &explicit_env, &cancel, |_| {})?;
        let msgs_exp_2 = vec![
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            },
            ChatMessageInput {
                role: "assistant".to_owned(),
                content: out_exp_1.text.clone(),
            },
            ChatMessageInput {
                role: "user".to_owned(),
                content: "world".to_owned(),
            },
        ];
        let out_exp_2 =
            engine.chat("tiny-inproc", &msgs_exp_2, &params, &explicit_env, &cancel, |_| {})?;
        assert!(out_exp_2.radix_hit_tokens >= out_exp_1.prompt_tokens);
        Ok(())
    }

    #[test]
    fn in_process_parity_exact_cache_pii_redaction_sampling_and_mm_limit()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(tmp.path().join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(tmp.path().join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let tensors = [
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ];
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(tmp.path().join("model.safetensors"), file_bytes)?;

        let engine = InProcessEngine::initialize_with_enterprise(
            HardwareConfig {
                accel_backend: prism_protocol::AccelBackend::Cpu,
                l2_kv_pinned_gb: Some(1),
                radix_l3_nvme_dir: String::new(),
                ..Default::default()
            },
            EnterpriseConfig {
                pii_redaction: true,
                exact_cache_mb: 2,
                ..Default::default()
            },
        )?;
        let st = engine.load_model(
            ModelSpec {
                id: "tiny-parity".to_owned(),
                aliases: Vec::new(),
                path: tmp.path().to_string_lossy().into_owned(),
                task: prism_protocol::ModelTaskKind::Chat,
                quantization: prism_protocol::QuantizationMode::Float,
                kv_cache_dtype: prism_protocol::KvCacheDtype::Fp16,
                residency: ResidencyMode::Always,
                max_context_len: 1024,
                sla_min_kv_tokens: 1024,
                sla_target_tpot_ms: 50,
                hard_fuse_tpot_ms: 500,
                mtp_steps: "auto".to_owned(),
                default_dimensions: None,
                idle_unload_secs: None,
                mm_max_images_per_req: Some(1),
                mm_max_pixels: None,
                defaults: Default::default(),
            },
            None,
        );
        assert_eq!(st.runtime_status, EngineRuntimeStatus::Ready);

        // 1. ModelSpec.mm_max_images_per_req = Some(1) rejects 2 images
        let cancel = Arc::new(AtomicBool::new(false));
        let params = SamplingParams {
            max_tokens: 2,
            temperature: 0.0,
            ..Default::default()
        };
        let env = EngineSubmitEnvelope {
            cache_salt: "parity-salt".to_owned(),
            top_k: Some(10),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            enable_thinking: Some(false),
            reasoning_effort: Some("low".to_owned()),
            ..Default::default()
        };
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello 13800138000".to_owned(),
        }];
        let att = MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA");
        let two_images = vec![att.clone(), att];
        let mm_req = GenerateChatRequest {
            messages: &msgs,
            media: &two_images,
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        assert!(matches!(
            engine.chat_with_request("tiny-parity", &mm_req, |_| {}),
            Err(InferError::InvalidRequest(_))
        ));

        // 2. Sampling override forwarding + chat ExactCache miss -> hit + no_disk_cache bypass
        let eff = apply_envelope_sampling_overrides(&params, &env);
        assert_eq!(eff.top_k, 10);
        assert!((eff.min_p - 0.05).abs() < 1e-6);
        assert!((eff.repetition_penalty - 1.1).abs() < 1e-6);

        let mut streamed_1 = String::new();
        let chat_1 = engine.chat("tiny-parity", &msgs, &params, &env, &cancel, |s| {
            streamed_1.push_str(s);
        })?;
        assert_eq!(engine.exact_cache().snapshot().misses, 1);
        let mut streamed_2 = String::new();
        let chat_2 = engine.chat("tiny-parity", &msgs, &params, &env, &cancel, |s| {
            streamed_2.push_str(s);
        })?;
        assert_eq!(engine.exact_cache().snapshot().hits, 1);
        assert_eq!(chat_1.text, chat_2.text);
        assert_eq!(streamed_1, streamed_2);

        let bypass_env = EngineSubmitEnvelope {
            no_disk_cache: true,
            ..env.clone()
        };
        let _ = engine.chat("tiny-parity", &msgs, &params, &bypass_env, &cancel, |_| {})?;
        assert_eq!(engine.exact_cache().snapshot().bypasses, 1);

        // 3. embed_with_envelope: PII redaction + ExactCache miss -> hit + bypass
        let (e1, _) = engine.embed_with_envelope("tiny-parity", "call 13800138000", Some(8), &env)?;
        let (e_masked, _) =
            engine.embed_with_envelope("tiny-parity", "call [[PII_PHONE_1]]", Some(8), &env)?;
        assert_eq!(e1, e_masked);
        assert_eq!(engine.exact_cache().snapshot().misses, 3);
        let (e1_hit, _) =
            engine.embed_with_envelope("tiny-parity", "call 13800138000", Some(8), &env)?;
        assert_eq!(e1, e1_hit);
        assert_eq!(engine.exact_cache().snapshot().hits, 2);

        // 4. rerank_with_envelope: PII redaction + ExactCache miss -> hit
        let (r1, _) = engine.rerank_with_envelope(
            "tiny-parity",
            "find 13800138000",
            "doc 13800138000",
            &env,
        )?;
        let (r_masked, _) = engine.rerank_with_envelope(
            "tiny-parity",
            "find [[PII_PHONE_1]]",
            "doc [[PII_PHONE_1]]",
            &env,
        )?;
        assert!((r1 - r_masked).abs() < 1e-6);
        let (r1_hit, _) = engine.rerank_with_envelope(
            "tiny-parity",
            "find 13800138000",
            "doc 13800138000",
            &env,
        )?;
        assert!((r1 - r1_hit).abs() < 1e-6);
        assert_eq!(engine.exact_cache().snapshot().hits, 3);
        Ok(())
    }

    #[test]
    fn in_process_prepare_chat_structured_renders_structured_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, "d": 7,
                    "r": 8, "t": 9, "k": 10, " ": 11, ":": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}{% if m.reasoning_content %}:{{ m.reasoning_content }}{% endif %}{% if m.tool_call_id %}:{{ m.tool_call_id }}{% endif %}\n{% endfor %}"}"#,
        )?;
        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let w16_16 = vec![0.02f32; 16 * 16];
        let w8_16 = vec![0.02f32; 8 * 16];
        let w32_16 = vec![0.02f32; 32 * 16];
        let w16_32 = vec![0.02f32; 16 * 32];
        let tensors = [
            ("model.embed_tokens.weight", vec![16, 16], w16_16.clone()),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], w16_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], w8_16.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], w8_16),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], w16_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], w32_16.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], w32_16),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], w16_32),
        ];
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes)?;

        let engine = InProcessEngine::initialize(HardwareConfig {
            accel_backend: prism_protocol::AccelBackend::Cpu,
            ..Default::default()
        })?;
        let state = engine.load_model(
            ModelSpec {
                id: "tiny-structured".to_owned(),
                aliases: Vec::new(),
                path: dir.to_string_lossy().into_owned(),
                task: prism_protocol::ModelTaskKind::Chat,
                quantization: prism_protocol::QuantizationMode::Float,
                kv_cache_dtype: prism_protocol::KvCacheDtype::Fp16,
                residency: ResidencyMode::Always,
                max_context_len: 64,
                sla_min_kv_tokens: 64,
                sla_target_tpot_ms: 50,
                hard_fuse_tpot_ms: 500,
                mtp_steps: "auto".to_owned(),
                default_dimensions: None,
                idle_unload_secs: None,
                mm_max_images_per_req: None,
                mm_max_pixels: None,
                defaults: Default::default(),
            },
            None,
        );
        assert_eq!(state.runtime_status, EngineRuntimeStatus::Ready);

        let msgs = vec![
            StructuredChatMessage {
                role: "assistant".to_owned(),
                content: "ok".to_owned(),
                reasoning_content: Some("abc".to_owned()),
                ..Default::default()
            },
            StructuredChatMessage {
                role: "tool".to_owned(),
                content: "ok".to_owned(),
                tool_call_id: Some("call".to_owned()),
                ..Default::default()
            },
        ];
        let prep =
            engine.prepare_chat_structured("tiny-structured", &msgs, false, None, None, None)?;
        let model = engine.pool().get_causal("tiny-structured")?;
        let decoded = model.tokenizer.decode(prep.tokens());
        assert!(
            decoded.contains("abc"),
            "expected reasoning_content in rendered prompt: {decoded}"
        );
        assert!(
            decoded.contains("call"),
            "expected tool_call_id in rendered prompt: {decoded}"
        );
        Ok(())
    }
}
