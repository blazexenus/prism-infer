//! Anthropic Messages API (`/v1/messages`) compatibility handler for `prism`.
//!
//! Supports Claude Code / Cursor / OpenCode / Cline clients with both non-streaming JSON
//! and Anthropic-spec Server-Sent Events (`message_start`, `content_block_start`,
//! `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`),
//! plus `<tool_call>` -> `tool_use` content block extraction.

#[path = "anthropic/schema.rs"]
mod schema;
#[path = "anthropic/sse.rs"]
mod sse;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use prism_engine::error::InferError;
use prism_engine::frontend::StructuredGrammarPlan;
use prism_engine::policy::exact_cache::{ExactCache, ExactCacheKey};
use prism_engine::policy::pii::RedactStreamRestorer;
use prism_engine::policy::validate_request_media_limit;
use prism_engine::runtime::causal_lm::GenerateChatRequest;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::runtime::vision::{MediaAttachment, MediaKind, mix_media_attachments_salt};
use prism_protocol::{EngineRuntimeStatus, ExactCacheStatus, ModelTaskKind};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::adapter::http::chat::{
    acquire_infer_slot_with_spillover, extract_submit_envelope, parse_json_bytes,
    resolve_causal_with_spillover,
};
use crate::adapter::http::{
    AppState, CancellableSseStream, ConfidentialStreamDropGuard, SSE_CHANNEL_CAPACITY,
    attach_streaming_inference_headers, authorize_headers, cached_hit_response, error_response,
    finish_json_response,
};
use crate::app::dispatch::{
    canonical_json_bytes, extract_cached_total_tokens, next_scoped_id, redact_chat_messages,
    resolve_sampling_params, restore_tool_calls,
};
use crate::domain::{ApiErrorEnvelope, SamplingOverrides};
use crate::infra::enterprise::redact_json_bytes_for_spillover;

pub(crate) use self::schema::{
    AnthropicThinkingConfig, AnthropicToolChoice, AnthropicToolChoiceObject,
    AnthropicToolChoiceString,
};
pub(crate) use self::sse::{AnthropicContentBlockOut, AnthropicUsage};
use self::sse::{AnthropicSseEmitter, map_stop_reason};

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub(crate) enum AnthropicSystemPrompt {
    Text(String),
    Blocks(Vec<AnthropicContentBlockIn>),
}

impl AnthropicSystemPrompt {
    fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Blocks(blocks) => blocks
                .into_iter()
                .filter_map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub(crate) enum AnthropicMessageContentIn {
    Text(String),
    Blocks(Vec<AnthropicContentBlockIn>),
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicImageSource {
    #[serde(default)]
    media_type: String,
    #[serde(default)]
    data: String,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicContentBlockIn {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    content: Option<serde_json::Value>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    input: Option<serde_json::Value>,
    #[serde(default)]
    source: Option<AnthropicImageSource>,
}

const MAX_TOOL_RESULT_DEPTH: usize = 8;

fn push_image_source(
    src: AnthropicImageSource,
    texts: &mut Vec<String>,
    media: &mut Vec<MediaAttachment>,
) {
    let attachment = match src.url.as_deref().map(str::trim).filter(|u| !u.is_empty()) {
        Some(url) => MediaAttachment::from_image_uri(url),
        None => MediaAttachment::from_base64(MediaKind::Image, src.media_type, src.data),
    };
    media.push(attachment);
    texts.push("<|image_pad|>".to_owned());
}

fn collect_block_in(
    block: AnthropicContentBlockIn,
    texts: &mut Vec<String>,
    media: &mut Vec<MediaAttachment>,
    depth: usize,
) {
    match block.kind.as_str() {
        "text" | "" => {
            if let Some(t) = block.text {
                texts.push(t);
            }
        }
        "image" => {
            if let Some(src) = block.source {
                push_image_source(src, texts, media);
            }
        }
        "tool_use" => {
            let mut payload = serde_json::Map::new();
            payload.insert(
                "name".to_owned(),
                serde_json::Value::String(block.name.unwrap_or_default()),
            );
            payload.insert(
                "arguments".to_owned(),
                block.input.unwrap_or(serde_json::Value::Null),
            );
            if let Ok(serialized) = serde_json::to_string(&serde_json::Value::Object(payload)) {
                texts.push(format!("<tool_call>{serialized}</tool_call>"));
            }
        }
        "tool_result" => {
            if let Some(v) = block.content {
                collect_tool_result_value(v, texts, media, depth + 1);
            }
        }
        _ => {
            if let Some(t) = block.text {
                texts.push(t);
            }
        }
    }
}

fn collect_tool_result_value(
    value: serde_json::Value,
    texts: &mut Vec<String>,
    media: &mut Vec<MediaAttachment>,
    depth: usize,
) {
    match value {
        serde_json::Value::String(s) => texts.push(s),
        serde_json::Value::Null => {}
        serde_json::Value::Array(items) if depth < MAX_TOOL_RESULT_DEPTH => {
            for item in items {
                collect_tool_result_value(item, texts, media, depth + 1);
            }
        }
        serde_json::Value::Object(map) if depth < MAX_TOOL_RESULT_DEPTH => {
            let is_block = map
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|t| matches!(t, "text" | "image" | "tool_use" | "tool_result"));
            let obj_val = serde_json::Value::Object(map);
            if is_block
                && let Ok(block) = serde_json::from_value::<AnthropicContentBlockIn>(obj_val.clone())
            {
                collect_block_in(block, texts, media, depth);
            } else {
                texts.push(obj_val.to_string());
            }
        }
        other => texts.push(other.to_string()),
    }
}

impl AnthropicMessageContentIn {
    fn into_text_and_media(self) -> (String, Vec<MediaAttachment>) {
        match self {
            Self::Text(s) => (s, Vec::new()),
            Self::Blocks(blocks) => {
                let mut texts = Vec::new();
                let mut media = Vec::new();
                for b in blocks {
                    collect_block_in(b, &mut texts, &mut media, 0);
                }
                (texts.join("\n"), media)
            }
        }
    }
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicMessageIn {
    role: String,
    content: AnthropicMessageContentIn,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicToolDef {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicMessagesRequest {
    model: String,
    messages: Vec<AnthropicMessageIn>,
    #[serde(default)]
    system: Option<AnthropicSystemPrompt>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Vec<AnthropicToolDef>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
}

#[derive(Debug, Serialize, utoipa::ToSchema)]
pub(crate) struct AnthropicMessagesResponse {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<AnthropicContentBlockOut>,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

struct PreparedAnthropicCall {
    model_name: String,
    messages: Vec<ChatMessageInput>,
    media_attachments: Vec<MediaAttachment>,
    sampling_overrides: SamplingOverrides,
    stop_sequences: Vec<String>,
    native_tools: Vec<serde_json::Value>,
    is_stream: bool,
}

fn anthropic_tools_to_openai_json(tools: &[AnthropicToolDef]) -> Vec<serde_json::Value> {
    tools
        .iter()
        .map(|t| {
            let mut func = serde_json::Map::new();
            func.insert("name".to_owned(), serde_json::Value::String(t.name.clone()));
            if let Some(desc) = &t.description {
                func.insert(
                    "description".to_owned(),
                    serde_json::Value::String(desc.clone()),
                );
            }
            func.insert(
                "parameters".to_owned(),
                t.input_schema.clone().unwrap_or_else(|| {
                    let mut m = serde_json::Map::new();
                    m.insert(
                        "type".to_owned(),
                        serde_json::Value::String("object".to_owned()),
                    );
                    serde_json::Value::Object(m)
                }),
            );
            let mut outer = serde_json::Map::new();
            outer.insert(
                "type".to_owned(),
                serde_json::Value::String("function".to_owned()),
            );
            outer.insert("function".to_owned(), serde_json::Value::Object(func));
            serde_json::Value::Object(outer)
        })
        .collect()
}

fn build_chat_messages(
    req: AnthropicMessagesRequest,
    openai_tools_json: Vec<serde_json::Value>,
    supports_native_tools: bool,
    tools_disabled: bool,
    thinking_budget: Option<usize>,
) -> PreparedAnthropicCall {
    let mut messages = Vec::new();
    let mut media_attachments = Vec::new();
    let mut system_parts = Vec::new();
    if let Some(sys) = req.system {
        let txt = sys.into_text();
        if !txt.trim().is_empty() {
            system_parts.push(txt);
        }
    }
    let native_tools = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else if supports_native_tools {
        openai_tools_json
    } else {
        let mut tool_desc = String::from(
            "Available tools (invoke using <tool_call>{\"name\":...,\"arguments\":...}</tool_call>):\n",
        );
        for t in &req.tools {
            tool_desc.push_str(&format!("- {}", t.name));
            if let Some(d) = &t.description {
                tool_desc.push_str(&format!(": {d}"));
            }
            if let Some(schema) = &t.input_schema {
                tool_desc.push_str(&format!(" | schema: {schema}"));
            }
            tool_desc.push('\n');
        }
        system_parts.push(tool_desc);
        Vec::new()
    };
    if !system_parts.is_empty() {
        messages.push(ChatMessageInput {
            role: "system".to_owned(),
            content: system_parts.join("\n\n"),
        });
    }
    for m in req.messages {
        let (content, media) = m.content.into_text_and_media();
        media_attachments.extend(media);
        messages.push(ChatMessageInput { role: m.role, content });
    }
    let default_max_tokens = thinking_budget.map_or(1024, |b| 1024usize.max(b.saturating_add(256)));
    let sampling_overrides = SamplingOverrides {
        max_tokens: req.max_tokens,
        default_max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        frequency_penalty: req.frequency_penalty,
        seed: req.seed,
    };
    PreparedAnthropicCall {
        model_name: req.model,
        messages,
        media_attachments,
        sampling_overrides,
        stop_sequences: req.stop_sequences,
        native_tools,
        is_stream: req.stream,
    }
}

#[utoipa::path(
    post,
    path = "/v1/messages",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = AnthropicMessagesRequest,
    responses(
        (status = 200, description = "Anthropic Messages API response (or SSE stream when stream=true)", body = AnthropicMessagesResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope),
        (status = 404, description = "Model not found", body = ApiErrorEnvelope),
        (status = 429, description = "Rate limit or queue capacity exceeded", body = ApiErrorEnvelope),
        (status = 503, description = "Service or device unavailable", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers(&state, &headers) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: AnthropicMessagesRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let (explicit_thinking, thinking_budget) = match req.thinking {
        Some(cfg) => match cfg.resolve() {
            Ok((enabled, budget)) => (Some(enabled), budget),
            Err(e) => return error_response(e),
        },
        None => (None, None),
    };
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .is_some_and(AnthropicToolChoice::is_none);
    let openai_tools_json = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else {
        anthropic_tools_to_openai_json(&req.tools)
    };
    let grammar_plan = match StructuredGrammarPlan::from_tool_choice(
        req.tool_choice.as_ref().map(AnthropicToolChoice::as_constraint),
        &openai_tools_json,
        explicit_thinking,
    ) {
        Ok(plan) => plan,
        Err(e) => return error_response(e),
    };
    let mut envelope = extract_submit_envelope(&headers);
    let mut pii_session = state
        .enterprise
        .config
        .pii_redaction
        .then(|| state.enterprise.pii.start_session());
    let outbound_json = if state.enterprise.config.pii_redaction && state.enterprise.spillover.is_enabled() {
        redact_json_bytes_for_spillover(&body, pii_session.as_mut())
    } else {
        body.to_vec()
    };

    let spec = state.pool.model_spec(&req.model);
    let canonical_body = canonical_json_bytes(&body);
    let request_hash = ExactCache::hash_parts(&[
        b"messages",
        &canonical_body,
        &[u8::from(state.enterprise.config.pii_redaction)],
    ]);

    let mut prechecked_cache: Option<(ExactCacheKey, ExactCacheStatus)> = None;
    if let Some(spec_ref) = spec.as_ref()
        && matches!(
            spec_ref.task,
            ModelTaskKind::Chat | ModelTaskKind::ChatMultimodal
        )
        && !req.stream
        && !envelope.no_disk_cache
        && state.enterprise.exact_cache.is_enabled()
        && state.pool.list_states().into_iter().any(|m| {
            m.model_id == spec_ref.id && m.runtime_status == EngineRuntimeStatus::Sleeping
        })
        && req
            .temperature
            .unwrap_or(spec_ref.defaults.temperature)
            .abs()
            <= f32::EPSILON
        && let Some(weight_fp) = state.pool.weight_fingerprint(&req.model)
    {
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: req.model.clone(),
            weight_fingerprint: weight_fp,
            request_hash: request_hash.clone(),
        };
        let (status, cached_hit) =
            state
                .enterprise
                .exact_cache
                .get(&key, true, envelope.no_disk_cache);
        if let Some(hit) = cached_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, envelope.no_disk_cache);
        }
        prechecked_cache = Some((key, status));
    }

    let model = match resolve_causal_with_spillover(
        &state,
        &req.model,
        &envelope,
        "/v1/messages",
        &outbound_json,
        true,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let PreparedAnthropicCall {
        model_name,
        mut messages,
        media_attachments,
        sampling_overrides,
        stop_sequences,
        native_tools,
        is_stream,
    } = build_chat_messages(
        req,
        openai_tools_json,
        model.tokenizer.supports_native_tools(),
        tools_disabled,
        thinking_budget,
    );
    if let Err(e) = validate_request_media_limit(&media_attachments, spec.as_ref()) {
        return error_response(e);
    }
    redact_chat_messages(&mut messages, pii_session.as_mut());
    let params = resolve_sampling_params(sampling_overrides, spec.as_ref(), &model);
    mix_media_attachments_salt(&mut envelope, &media_attachments);

    let cache_eligible = !is_stream && params.temperature.abs() <= f32::EPSILON;
    let (cache_key, cache_status) = if let Some((key, status)) = prechecked_cache {
        (key, status)
    } else {
        let weight_fp = model.weight_fingerprint().to_owned();
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
            weight_fingerprint: weight_fp,
            request_hash,
        };
        let (status, cached_hit) =
            state
                .enterprise
                .exact_cache
                .get(&key, cache_eligible, envelope.no_disk_cache);
        if let Some(hit) = cached_hit {
            if let Some(lease) = api_key_lease {
                lease.record_tokens(extract_cached_total_tokens(&hit.body));
            }
            return cached_hit_response(&state, hit, envelope.no_disk_cache);
        }
        (key, status)
    };

    let prepared = match model.prepare_chat(
        &messages,
        !media_attachments.is_empty(),
        grammar_plan.as_ref(),
        Some(&native_tools),
        explicit_thinking,
    ) {
        Ok(prompt) if headers.get("x-prism-cache-salt")
            .and_then(|value| value.to_str().ok()).is_some_and(|s| !s.trim().is_empty()) => prompt,
        Ok(prompt) => prompt.request_local(),
        Err(err) => return error_response(err),
    };
    let slot = match acquire_infer_slot_with_spillover(
        &state,
        &headers,
        &model_name,
        Some((&model, &prepared, params.max_tokens)),
        &envelope,
        "/v1/messages",
        &outbound_json,
        true,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let (_, msg_id) = next_scoped_id("msg", '_');
    let pool = Arc::clone(&state.pool);
    let audit_headers = state.enterprise.config.audit_headers;
    let no_disk_cache = envelope.no_disk_cache;

    if is_stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let (http_guard, worker_guard) =
            state
                .request_tracker
                .begin_request(slot.shm_lease, slot.cancel, slot.permit);
        let vegas = Arc::clone(&state.enterprise.vegas);
        let vegas_lease = slot.vegas_lease;
        let lane = slot.lane;
        let req_start = slot.req_start;
        let exact_input_tokens = {
            let exact = prepared.tokens().len();
            if exact > 0 {
                exact
            } else {
                model.estimate_chat_prompt_tokens(&messages)
            }
        };
        let mut drop_guard = ConfidentialStreamDropGuard::new(
            Arc::clone(&pool),
            no_disk_cache,
            envelope.cache_salt.clone(),
            messages,
            vec![outbound_json],
        );

        tokio::task::spawn_blocking(move || {
            let _vegas_lease = vegas_lease;
            if worker_guard.is_cancelled() {
                if let Some(lease) = api_key_lease {
                    lease.record_tokens(exact_input_tokens as u64);
                }
                worker_guard.mark_aborted();
                return;
            }
            let mut emitter = AnthropicSseEmitter::new(msg_id, model_name, |ev, payload| {
                tx.blocking_send(Ok(Event::default().event(ev).data(payload)))
                    .is_ok()
            });
            if !emitter.emit_message_start(exact_input_tokens) {
                if let Some(lease) = api_key_lease {
                    lease.record_tokens(exact_input_tokens as u64);
                }
                worker_guard.mark_aborted();
                return;
            }

            let mut parser = prepared.parser(stop_sequences);
            let mut content_restorer = RedactStreamRestorer::new();
            let mut reasoning_restorer = RedactStreamRestorer::new();
            let mut ttft_recorded = false;
            let mut emitted_pieces = 0usize;
            let mut streamed_text = String::new();
            let track_stream_tokens = api_key_lease.is_some();
            let cancel_flag = worker_guard.cancel_flag();
            let stop_abort = AtomicBool::new(false);
            let gen_req = GenerateChatRequest {
                messages: &drop_guard.messages,
                media: &media_attachments,
                params: &params,
                envelope: &envelope,
                cancel: cancel_flag,
            };

            let out = model.generate_prepared_chat(
                &gen_req,
                grammar_plan.as_ref(),
                prepared.with_progress(worker_guard.progress()),
                Some(&stop_abort),
                pool.radix(),
                |piece| {
                    if !ttft_recorded {
                        ttft_recorded = true;
                        vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    if !piece.is_empty() {
                        emitted_pieces = emitted_pieces.saturating_add(1);
                        if track_stream_tokens {
                            streamed_text.push_str(piece);
                        }
                    }
                    let mut delta = parser.push(piece);
                    if let Some(sess) = pii_session.as_ref() {
                        if !delta.content.is_empty() {
                            delta.content = content_restorer.push(&delta.content, sess);
                        }
                        if !delta.reasoning_content.is_empty() {
                            delta.reasoning_content =
                                reasoning_restorer.push(&delta.reasoning_content, sess);
                        }
                        restore_tool_calls(&mut delta.tool_calls, Some(sess));
                    }
                    let hit_stop = delta.hit_stop;
                    if !emitter.emit_delta(delta) {
                        cancel_flag.store(true, Ordering::Release);
                        return;
                    }
                    if hit_stop {
                        stop_abort.store(true, Ordering::Release);
                    }
                },
            );
            let mut tail = parser.finish();
            if let Some(sess) = pii_session.as_ref() {
                let mut c_tail = content_restorer.push(&tail.content, sess);
                c_tail.push_str(&content_restorer.finish());
                tail.content = c_tail;
                let mut r_tail = reasoning_restorer.push(&tail.reasoning_content, sess);
                r_tail.push_str(&reasoning_restorer.finish());
                tail.reasoning_content = r_tail;
                restore_tool_calls(&mut tail.tool_calls, Some(sess));
            }
            let _ = emitter.emit_delta(tail);
            match out {
                Ok(o) => {
                    if let Some(lease) = api_key_lease {
                        lease.record_tokens((o.prompt_tokens + o.completion_tokens) as u64);
                    }
                    emitter.emit_finish(
                        &o.finish_reason,
                        o.completion_tokens,
                        parser.is_stopped(),
                        parser.matched_stop_sequence().map(str::to_owned),
                    );
                    worker_guard.mark_completed();
                }
                Err(InferError::Cancelled) => {
                    if let Some(lease) = api_key_lease {
                        let completion_tokens = if streamed_text.is_empty() {
                            emitted_pieces
                        } else {
                            model
                                .tokenizer
                                .encode(&streamed_text, false)
                                .len()
                                .max(usize::from(emitted_pieces > 0))
                        };
                        lease.record_tokens((exact_input_tokens + completion_tokens) as u64);
                    }
                    worker_guard.mark_aborted();
                }
                Err(err) => {
                    if (ttft_recorded || emitted_pieces > 0)
                        && let Some(lease) = api_key_lease
                    {
                        let completion_tokens = if streamed_text.is_empty() {
                            emitted_pieces
                        } else {
                            model
                                .tokenizer
                                .encode(&streamed_text, false)
                                .len()
                                .max(usize::from(emitted_pieces > 0))
                        };
                        lease.record_tokens((exact_input_tokens + completion_tokens) as u64);
                    }
                    emitter.emit_error("api_error", &err.to_string());
                    worker_guard.mark_aborted();
                }
            }
            drop_guard.push_sensitive_text(streamed_text);
            drop(drop_guard);
        });

        let stream = CancellableSseStream {
            inner: ReceiverStream::new(rx),
            http_guard,
        };
        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_streaming_inference_headers(
            &mut resp,
            audit_headers,
            no_disk_cache,
            ExactCacheStatus::Bypass,
        );
        return resp;
    }

    let (mut http_guard, worker_guard) =
        state
            .request_tracker
            .begin_request(slot.shm_lease, slot.cancel, slot.permit);
    let vegas = Arc::clone(&state.enterprise.vegas);
    let vegas_lease = slot.vegas_lease;
    let lane = slot.lane;
    let req_start = slot.req_start;
    let res = tokio::task::spawn_blocking(move || {
        let _vegas_lease = vegas_lease;
        if worker_guard.is_cancelled() {
            worker_guard.mark_aborted();
            return Err(InferError::Cancelled);
        }
        let mut parser = prepared.parser(stop_sequences);
        let mut reasoning = String::new();
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        let mut ttft_recorded = false;
        let cancel_flag = worker_guard.cancel_flag();
        let stop_abort = AtomicBool::new(false);
        let gen_req = GenerateChatRequest {
            messages: &messages,
            media: &media_attachments,
            params: &params,
            envelope: &envelope,
            cancel: cancel_flag,
        };

        let out = match model.generate_prepared_chat(
            &gen_req,
            grammar_plan.as_ref(),
            prepared.with_progress(worker_guard.progress()),
            Some(&stop_abort),
            pool.radix(),
            |piece| {
                if !ttft_recorded {
                    ttft_recorded = true;
                    vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                }
                let delta = parser.push(piece);
                reasoning.push_str(&delta.reasoning_content);
                text.push_str(&delta.content);
                tool_calls.extend(delta.tool_calls);
                if delta.hit_stop {
                    stop_abort.store(true, Ordering::Release);
                }
            },
        ) {
            Ok(o) => o,
            Err(e) => {
                worker_guard.mark_aborted();
                return Err(e);
            }
        };
        if !ttft_recorded {
            vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
        }
        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        text.push_str(&tail.content);
        tool_calls.extend(tail.tool_calls);
        if let Some(sess) = pii_session.as_ref() {
            reasoning = sess.restore_text(&reasoning);
            text = sess.restore_text(&text);
            restore_tool_calls(&mut tool_calls, Some(sess));
        }
        let hit_stop_seq = parser.is_stopped();
        let matched_stop = parser.matched_stop_sequence().map(str::to_owned);
        worker_guard.mark_completed();
        Ok::<_, InferError>((out, reasoning, text, tool_calls, hit_stop_seq, matched_stop))
    })
    .await;

    http_guard.mark_finished();
    match res {
        Ok(Ok((out, reasoning, text, tool_calls, hit_stop_seq, matched_stop))) => {
            let total_tokens = out.prompt_tokens + out.completion_tokens;
            if let Some(lease) = api_key_lease {
                lease.record_tokens(total_tokens as u64);
            }
            let disk_write_bytes = if no_disk_cache {
                0
            } else {
                out.disk_write_bytes
            };
            let has_tools = !tool_calls.is_empty();
            let mut blocks = Vec::new();
            if !reasoning.is_empty() {
                blocks.push(AnthropicContentBlockOut::Thinking {
                    thinking: reasoning,
                });
            }
            if !text.is_empty() || (!has_tools && blocks.is_empty()) {
                blocks.push(AnthropicContentBlockOut::Text { text });
            }
            for tc in tool_calls {
                let input = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                    .unwrap_or(serde_json::Value::String(tc.function.arguments));
                blocks.push(AnthropicContentBlockOut::ToolUse {
                    id: next_scoped_id("toolu", '_').1,
                    name: tc.function.name,
                    input,
                });
            }
            let dto = AnthropicMessagesResponse {
                id: msg_id,
                kind: "message",
                role: "assistant",
                model: model_name,
                content: blocks,
                stop_reason: map_stop_reason(&out.finish_reason, has_tools, hit_stop_seq),
                stop_sequence: if has_tools { None } else { matched_stop },
                usage: AnthropicUsage {
                    input_tokens: out.prompt_tokens,
                    output_tokens: out.completion_tokens,
                },
            };
            let Ok(bytes) = serde_json::to_vec(&dto) else {
                return error_response(InferError::InvalidRequest(
                    "failed to serialize anthropic response".to_owned(),
                ));
            };
            finish_json_response(
                &state,
                bytes,
                Some(cache_key),
                cache_eligible,
                cache_status,
                no_disk_cache,
                disk_write_bytes,
            )
        }
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_content_extracts_base64_and_url_media_attachments()
    -> Result<(), Box<dyn std::error::Error>> {
        let json = r#"[
            {"type":"text","text":"inspect"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
            {"type":"image","source":{"type":"url","url":"data:image/jpeg;base64,BBBB"}}
        ]"#;
        let content: AnthropicMessageContentIn = serde_json::from_str(json)?;
        let (text, media) = content.into_text_and_media();
        assert_eq!(text, "inspect\n<|image_pad|>\n<|image_pad|>");
        assert_eq!(media.len(), 2);
        assert_eq!(
            media[0],
            MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA")
        );
        assert_eq!(
            media[1],
            MediaAttachment::from_image_uri("data:image/jpeg;base64,BBBB")
        );
        Ok(())
    }

    #[test]
    fn anthropic_tool_result_recursively_parses_text_and_image_arrays()
    -> Result<(), Box<dyn std::error::Error>> {
        let json = r#"[
            {
                "type":"tool_result",
                "content":[
                    {"type":"text","text":"screen:"},
                    {"type":"image","source":{"type":"base64","media_type":"image/png","data":"CCCC"}},
                    {"type":"tool_result","content":[{"type":"image","source":{"type":"url","url":"data:image/webp;base64,DDDD"}}]},
                    {"ok":true}
                ]
            }
        ]"#;
        let content: AnthropicMessageContentIn = serde_json::from_str(json)?;
        let (text, media) = content.into_text_and_media();
        assert_eq!(text, "screen:\n<|image_pad|>\n<|image_pad|>\n{\"ok\":true}");
        assert_eq!(media.len(), 2);
        assert_eq!(
            media[0],
            MediaAttachment::from_base64(MediaKind::Image, "image/png", "CCCC")
        );
        assert_eq!(
            media[1],
            MediaAttachment::from_image_uri("data:image/webp;base64,DDDD")
        );
        Ok(())
    }

    #[test]
    fn anthropic_tool_use_escapes_special_characters_as_valid_json()
    -> Result<(), Box<dyn std::error::Error>> {
        let json = r#"[
            {
                "type":"tool_use",
                "name":"quote\"\\name",
                "input":{"cmd":"echo \"hi\"\nnext"}
            }
        ]"#;
        let content: AnthropicMessageContentIn = serde_json::from_str(json)?;
        let (text, _) = content.into_text_and_media();
        let inner = text
            .strip_prefix("<tool_call>")
            .and_then(|s| s.strip_suffix("</tool_call>"))
            .ok_or("missing tool_call tags")?;
        let parsed: serde_json::Value = serde_json::from_str(inner)?;
        assert_eq!(parsed["name"].as_str(), Some("quote\"\\name"));
        assert_eq!(parsed["arguments"]["cmd"].as_str(), Some("echo \"hi\"\nnext"));
        Ok(())
    }
}
