//! Anthropic Messages API (`/v1/messages`) compatibility handler for `prism`.
//!
//! Supports Claude Code / Cursor / OpenCode / Cline clients with both non-streaming JSON
//! and Anthropic-spec Server-Sent Events (`message_start`, `content_block_start`,
//! `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`),
//! plus `<tool_call>` -> `tool_use` content block extraction.

#[path = "anthropic/convert.rs"]
mod convert;
#[path = "anthropic/schema.rs"]
mod schema;
#[path = "anthropic/sse.rs"]
mod sse;

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use prism_engine::error::InferError;
use prism_engine::frontend::StructuredGrammarPlan;
use prism_engine::policy::exact_cache::{ExactCache, ExactCacheKey};
use prism_engine::policy::pii::RedactStreamRestorer;
use prism_engine::policy::validate_request_media_limit;
use prism_engine::runtime::causal_lm::{GenerateChatRequest, SamplingExtensions};
use prism_engine::runtime::tokenizer::StructuredChatMessage;
use prism_engine::runtime::vision::mix_media_attachments_salt;
use prism_protocol::{EngineRuntimeStatus, ExactCacheStatus, ModelTaskKind};
use serde::Serialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub(crate) use self::convert::{
    AnthropicCacheControl, AnthropicContentBlockIn, AnthropicImageSource,
    AnthropicMessageContentIn, AnthropicMessageIn, AnthropicMessagesRequest,
    AnthropicSystemPrompt, AnthropicToolDef,
};
use self::convert::{
    ParsedAnthropicBody, anthropic_tools_to_openai_json, build_fallback_tool_prompt,
    parse_anthropic_body, request_has_ephemeral_cache_control,
};
pub(crate) use self::schema::{
    AnthropicThinkingConfig, AnthropicToolChoice, AnthropicToolChoiceObject,
    AnthropicToolChoiceString,
};
pub(crate) use self::sse::{AnthropicContentBlockOut, AnthropicUsage};
use self::sse::{
    AnthropicSseEmitter, build_anthropic_usage, compute_thinking_signature, map_stop_reason,
};
use crate::adapter::http::chat::{
    acquire_infer_slot_with_spillover, parse_json_bytes_for, resolve_causal_with_spillover,
    resolve_submit_envelope,
};
use crate::adapter::http::{
    AppState, CancellableSseStream, ConfidentialStreamDropGuard, SSE_CHANNEL_CAPACITY,
    attach_streaming_inference_headers, authorize_headers_for, cached_hit_response,
    classify_infer_error, error_response_for, finish_json_response,
};
use crate::app::dispatch::{
    canonical_json_bytes, extract_cached_total_tokens, fallback_flatten_structured_tools,
    next_scoped_id, redact_chat_messages, reject_remote_media_urls, resolve_sampling_params,
    restore_tool_calls, structured_to_chat_inputs,
};
use crate::infra::enterprise::redact_json_bytes_for_spillover;

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub(crate) struct AnthropicErrorBody {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) message: String,
}

#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub(crate) struct AnthropicErrorEnvelope {
    #[serde(rename = "type")]
    pub(crate) kind: &'static str,
    pub(crate) error: AnthropicErrorBody,
}

pub(crate) const fn map_anthropic_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "api_error",
    }
}

pub(crate) fn build_anthropic_error_response(
    status: StatusCode,
    retry_after: Option<&str>,
    message: String,
) -> Response {
    let body = AnthropicErrorEnvelope {
        kind: "error",
        error: AnthropicErrorBody {
            kind: map_anthropic_error_type(status).to_owned(),
            message,
        },
    };
    let mut resp = (status, Json(body)).into_response();
    if let Some(secs) = retry_after
        && let Ok(val) = HeaderValue::from_str(secs)
    {
        resp.headers_mut().insert(header::RETRY_AFTER, val);
    }
    resp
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

#[utoipa::path(
    post,
    path = "/v1/messages",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = AnthropicMessagesRequest,
    responses(
        (status = 200, description = "Anthropic Messages API response (or SSE stream when stream=true)", body = AnthropicMessagesResponse),
        (status = 400, description = "Invalid request", body = AnthropicErrorEnvelope),
        (status = 401, description = "Unauthorized", body = AnthropicErrorEnvelope),
        (status = 403, description = "Forbidden", body = AnthropicErrorEnvelope),
        (status = 404, description = "Model not found", body = AnthropicErrorEnvelope),
        (status = 429, description = "Rate limit or queue capacity exceeded", body = AnthropicErrorEnvelope),
        (status = 500, description = "Internal server error", body = AnthropicErrorEnvelope),
        (status = 503, description = "Service or device unavailable", body = AnthropicErrorEnvelope)
    )
)]
pub(crate) async fn handle_anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers_for(&state, &headers, true) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: AnthropicMessagesRequest = match parse_json_bytes_for(&body, true) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let (explicit_thinking, thinking_budget) = match req.thinking {
        Some(cfg) => match cfg.resolve() {
            Ok((enabled, budget)) => (Some(enabled), budget),
            Err(e) => return error_response_for(true, e),
        },
        None => (None, None),
    };
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .is_some_and(AnthropicToolChoice::is_none);
    let allow_parallel = req
        .tool_choice
        .as_ref()
        .is_none_or(AnthropicToolChoice::allow_parallel_tool_use);
    let openai_tools_json = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else {
        anthropic_tools_to_openai_json(&req.tools)
    };
    let fallback_tool_prompt =
        (!tools_disabled && !req.tools.is_empty()).then(|| build_fallback_tool_prompt(&req.tools));
    let grammar_plan = match StructuredGrammarPlan::from_request_with_tool_choice_with_parallel(
        None,
        req.tool_choice.as_ref().map(AnthropicToolChoice::as_constraint),
        &openai_tools_json,
        explicit_thinking,
        allow_parallel,
    ) {
        Ok(plan) => plan,
        Err(e) => return error_response_for(true, e),
    };
    let has_cache_control = request_has_ephemeral_cache_control(&req);
    let acc_scope = has_cache_control.then_some("ephemeral");
    let spec = state.pool.model_spec(&req.model);
    let parsed = parse_anthropic_body(req, thinking_budget);
    if let Err(e) = reject_remote_media_urls(&parsed.media_attachments)
        .and_then(|()| validate_request_media_limit(&parsed.media_attachments, spec.as_ref()))
    {
        return error_response_for(true, e);
    }

    let (mut envelope, resolved_salt) = resolve_submit_envelope(
        &state,
        &headers,
        api_key_lease.as_ref(),
        None,
        acc_scope,
    );
    mix_media_attachments_salt(&mut envelope, &parsed.media_attachments);
    let mut pii_session = state
        .enterprise
        .config
        .pii_redaction
        .then(|| state.enterprise.pii.start_session());
    let outbound_json =
        if state.enterprise.config.pii_redaction && state.enterprise.spillover.is_enabled() {
            redact_json_bytes_for_spillover(&body, pii_session.as_mut())
        } else {
            body.to_vec()
        };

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
        && !parsed.is_stream
        && !envelope.no_disk_cache
        && resolved_salt.reusable
        && state.enterprise.exact_cache.is_enabled()
        && state.pool.list_states().into_iter().any(|m| {
            m.model_id == spec_ref.id && m.runtime_status == EngineRuntimeStatus::Sleeping
        })
        && parsed
            .sampling_overrides
            .temperature
            .unwrap_or(spec_ref.defaults.temperature)
            .abs()
            <= f32::EPSILON
        && let Some(weight_fp) = state.pool.weight_fingerprint(&parsed.model_name)
    {
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: parsed.model_name.clone(),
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
        &parsed.model_name,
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
    let ParsedAnthropicBody {
        model_name,
        system_text,
        user_messages,
        media_attachments,
        sampling_overrides,
        stop_sequences,
        is_stream,
    } = parsed;
    let supports_native = model.tokenizer.supports_native_tools();
    let mut system_parts = Vec::new();
    if let Some(sys) = system_text {
        system_parts.push(sys);
    }
    let native_tools = if tools_disabled || openai_tools_json.is_empty() {
        Vec::new()
    } else if supports_native {
        openai_tools_json
    } else {
        if let Some(prompt) = fallback_tool_prompt {
            system_parts.push(prompt);
        }
        Vec::new()
    };
    let mut messages =
        Vec::with_capacity(user_messages.len() + usize::from(!system_parts.is_empty()));
    if !system_parts.is_empty() {
        messages.push(StructuredChatMessage {
            role: "system".to_owned(),
            content: system_parts.join("\n\n"),
            ..Default::default()
        });
    }
    messages.extend(user_messages);
    redact_chat_messages(&mut messages, pii_session.as_mut());
    if !supports_native {
        fallback_flatten_structured_tools(&mut messages);
    }
    let params = resolve_sampling_params(sampling_overrides, spec.as_ref(), &model);

    let cache_eligible =
        resolved_salt.reusable && !is_stream && params.temperature.abs() <= f32::EPSILON;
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

    let mut prepared = match model.prepare_chat_structured(
        &messages,
        !media_attachments.is_empty(),
        grammar_plan.as_ref(),
        Some(&native_tools),
        explicit_thinking,
    ) {
        Ok(prompt) if resolved_salt.reusable => prompt,
        Ok(prompt) => prompt.request_local(),
        Err(err) => return error_response_for(true, err),
    };
    if let Some(budget) = thinking_budget {
        prepared = prepared.with_sampling_extensions(SamplingExtensions {
            thinking_budget: Some(u32::try_from(budget).unwrap_or(u32::MAX)),
            ..Default::default()
        });
    }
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
        let legacy_messages = structured_to_chat_inputs(&messages);
        let exact_input_tokens = {
            let exact = prepared.tokens().len();
            if exact > 0 {
                exact
            } else {
                model.estimate_chat_prompt_tokens(&legacy_messages)
            }
        };
        let mut extra_sensitive = vec![outbound_json];
        if no_disk_cache {
            for m in &messages {
                if let Some(rc) = m.reasoning_content.as_ref().filter(|s| !s.is_empty()) {
                    extra_sensitive.push(rc.as_bytes().to_vec());
                }
            }
        }
        let mut drop_guard = ConfidentialStreamDropGuard::new(
            Arc::clone(&pool),
            no_disk_cache,
            envelope.cache_salt.clone(),
            legacy_messages,
            extra_sensitive,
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
            match out {
                Ok(o) => {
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
                    if let Some(lease) = api_key_lease {
                        lease.record_tokens((o.prompt_tokens + o.completion_tokens) as u64);
                    }
                    let usage = build_anthropic_usage(
                        o.prompt_tokens,
                        o.completion_tokens,
                        o.radix_hit_tokens,
                        resolved_salt.reusable,
                        has_cache_control,
                    );
                    emitter.emit_finish(
                        &o.finish_reason,
                        usage,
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
                    let (status, _, _, _) = classify_infer_error(&err);
                    emitter.emit_error(map_anthropic_error_type(status), &err.to_string());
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
        let legacy_messages = structured_to_chat_inputs(&messages);
        let gen_req = GenerateChatRequest {
            messages: &legacy_messages,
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
                let signature = compute_thinking_signature(&reasoning);
                blocks.push(AnthropicContentBlockOut::Thinking {
                    thinking: reasoning,
                    signature,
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
                usage: build_anthropic_usage(
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.radix_hit_tokens,
                    resolved_salt.reusable,
                    has_cache_control,
                ),
            };
            let Ok(bytes) = serde_json::to_vec(&dto) else {
                return error_response_for(
                    true,
                    InferError::InvalidRequest("failed to serialize anthropic response".to_owned()),
                );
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
        Ok(Err(e)) => error_response_for(true, e),
        Err(e) => error_response_for(
            true,
            InferError::InvalidRequest(format!("worker join error: {e}")),
        ),
    }
}
