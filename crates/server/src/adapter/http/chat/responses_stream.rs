//! OpenAI Responses API (`/v1/responses`) HTTP handler & SSE stream accumulator.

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
use prism_engine::runtime::causal_lm::GenerateChatRequest;
use prism_engine::runtime::tokenizer::StructuredChatMessage;
use prism_engine::runtime::vision::mix_media_attachments_salt;
use prism_protocol::{EngineRuntimeStatus, ExactCacheStatus, ModelTaskKind};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::responses_acc::{self, ResponsesStreamAccumulator, ResponsesStreamEvent};
use super::{
    acquire_infer_slot_with_spillover, collect_structured_extra_sensitive, parse_json_bytes,
    resolve_causal_with_spillover, resolve_submit_envelope, tool_choice_constraint,
};
use crate::adapter::http::{
    AppState, CancellableSseStream, ConfidentialStreamDropGuard, SSE_CHANNEL_CAPACITY,
    attach_streaming_inference_headers, authorize_headers, cached_hit_response,
    classify_infer_error, error_response,
};
use crate::app::dispatch::{
    canonical_json_bytes, collect_messages_and_media,
    extract_cached_total_tokens, fallback_flatten_structured_tools,
    inject_openai_tools_into_messages, next_scoped_id, redact_chat_messages,
    resolve_sampling_params, restore_tool_calls, structured_to_chat_inputs,
};
use crate::domain::{
    ApiErrorEnvelope, ResponsesApiRequest, ResponsesApiResponse, ResponsesInputDto,
    ResponsesInputTokensDetails,
    ResponsesOutputTokensDetails, ResponsesUsageStats, SamplingOverrides,
    StopSequencesDto, ToolChoice,
};
use crate::infra::enterprise::redact_json_bytes_for_spillover;

#[utoipa::path(
    post,
    path = "/v1/responses",
    tag = "inference",
    security(("bearer_auth" = [])),
    request_body = ResponsesApiRequest,
    responses(
        (status = 200, description = "OpenAI Responses API payload", body = ResponsesApiResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 401, description = "Unauthorized", body = ApiErrorEnvelope)
    )
)]
pub(crate) async fn handle_responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut api_key_lease = match authorize_headers(&state, &headers) {
        Ok(lease) => lease,
        Err(resp) => return resp,
    };
    let req: ResponsesApiRequest = match parse_json_bytes(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let explicit_thinking = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .map(|e| !e.eq_ignore_ascii_case("none"));
    let format_dto = req
        .response_format
        .or_else(|| req.text.and_then(|t| t.format));
    let allow_parallel = req.parallel_tool_calls.unwrap_or(true);
    let grammar_plan = match StructuredGrammarPlan::from_request_with_tool_choice_with_parallel(
        format_dto.as_ref(),
        tool_choice_constraint(req.tool_choice.as_ref()),
        &req.tools,
        explicit_thinking,
        allow_parallel,
    ) {
        Ok(plan) => plan,
        Err(e) => return error_response(e),
    };
    let tools_disabled = req.tool_choice.as_ref().is_some_and(ToolChoice::is_none);

    let (mut envelope, resolved_salt) = resolve_submit_envelope(
        &state,
        &headers,
        api_key_lease.as_ref(),
        req.prompt_cache_key.as_deref(),
        None,
    );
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

    let spec = state.pool.model_spec(&req.model);
    let mut messages = Vec::new();
    if let Some(sys) = req.instructions
        && !sys.trim().is_empty()
    {
        messages.push(StructuredChatMessage {
            role: "system".to_owned(),
            content: sys,
            ..Default::default()
        });
    }
    let media_attachments = match req.input {
        ResponsesInputDto::Text(text) => {
            messages.push(StructuredChatMessage {
                role: "user".to_owned(),
                content: text,
                ..Default::default()
            });
            Vec::new()
        }
        ResponsesInputDto::Messages(list) => {
            match collect_messages_and_media(list, spec.as_ref(), &mut messages) {
                Ok(media) => media,
                Err(e) => return error_response(e),
            }
        }
    };
    redact_chat_messages(&mut messages, pii_session.as_mut());
    mix_media_attachments_salt(&mut envelope, &media_attachments);
    let stop_sequences = req
        .stop
        .map(StopSequencesDto::into_vec)
        .unwrap_or_default();

    let canonical_body = canonical_json_bytes(&body);
    let request_hash = ExactCache::hash_parts(&[
        b"responses",
        &canonical_body,
        &[u8::from(state.enterprise.config.pii_redaction)],
    ]);
    let model_name = req.model.clone();

    let mut prechecked_cache: Option<(ExactCacheKey, ExactCacheStatus)> = None;
    if let Some(spec_ref) = spec.as_ref()
        && matches!(
            spec_ref.task,
            ModelTaskKind::Chat | ModelTaskKind::ChatMultimodal
        )
        && !req.stream
        && !envelope.no_disk_cache
        && resolved_salt.reusable
        && state.enterprise.exact_cache.is_enabled()
        && state.pool.list_states().into_iter().any(|m| {
            m.model_id == spec_ref.id && m.runtime_status == EngineRuntimeStatus::Sleeping
        })
        && req
            .temperature
            .unwrap_or(spec_ref.defaults.temperature)
            .abs()
            <= f32::EPSILON
        && let Some(weight_fp) = state.pool.weight_fingerprint(&model_name)
    {
        let key = ExactCacheKey {
            cache_salt: envelope.cache_salt.clone(),
            model_id: model_name.clone(),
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
        "/v1/responses",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };

    let supports_native = model.tokenizer.supports_native_tools();
    if !supports_native {
        fallback_flatten_structured_tools(&mut messages);
    }
    let native_tools = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else if supports_native {
        req.tools
    } else {
        inject_openai_tools_into_messages(&req.tools, &mut messages);
        Vec::new()
    };

    let params = resolve_sampling_params(
        SamplingOverrides {
            max_tokens: req.max_output_tokens,
            default_max_tokens: 512,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            seed: req.seed,
        },
        spec.as_ref(),
        &model,
    );

    let cache_eligible =
        resolved_salt.reusable && !req.stream && params.temperature.abs() <= f32::EPSILON;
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

    let prepared = match model.prepare_chat_structured(
        &messages,
        !media_attachments.is_empty(),
        grammar_plan.as_ref(),
        Some(&native_tools),
        explicit_thinking,
    ) {
        Ok(prompt) if resolved_salt.reusable => prompt,
        Ok(prompt) => prompt.request_local(),
        Err(err) => return error_response(err),
    };
    let slot = match acquire_infer_slot_with_spillover(
        &state,
        &headers,
        &model_name,
        Some((&model, &prepared, params.max_tokens)),
        &envelope,
        "/v1/responses",
        &outbound_json,
        false,
        &mut pii_session,
        &mut api_key_lease,
    )
    .await
    {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    let (created_at, resp_id) = next_scoped_id("resp", '-');
    let (_, msg_id) = next_scoped_id("msg", '-');
    let pool = Arc::clone(&state.pool);
    let audit_headers = state.enterprise.config.audit_headers;
    let no_disk_cache = envelope.no_disk_cache;

    if req.stream {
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
        let prompt_tokens_for_quota = {
            let exact = prepared.tokens().len();
            if exact > 0 {
                exact
            } else {
                model.estimate_chat_prompt_tokens(&legacy_messages)
            }
        };
        let mut extra_sensitive = vec![outbound_json];
        collect_structured_extra_sensitive(&messages, no_disk_cache, &mut extra_sensitive);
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
                    lease.record_tokens(prompt_tokens_for_quota as u64);
                }
                worker_guard.mark_aborted();
                return;
            }
            let send_ev = |ev: &ResponsesStreamEvent| -> bool {
                let Ok(payload) = serde_json::to_string(ev) else {
                    return false;
                };
                tx.blocking_send(Ok(Event::default().event(ev.event_name()).data(payload)))
                    .is_ok()
            };
            let initial = ResponsesApiResponse {
                id: resp_id.clone(),
                object: "response",
                created_at,
                status: "in_progress",
                model: model_name.clone(),
                output: Vec::new(),
                output_text: String::new(),
                usage: ResponsesUsageStats {
                    input_tokens: 0,
                    output_tokens: 0,
                    total_tokens: 0,
                    input_tokens_details: None,
                    output_tokens_details: None,
                },
            };
            if !send_ev(&ResponsesStreamEvent::Created {
                response: initial.clone(),
            }) || !send_ev(&ResponsesStreamEvent::InProgress { response: initial })
            {
                if let Some(lease) = api_key_lease {
                    lease.record_tokens(prompt_tokens_for_quota as u64);
                }
                worker_guard.mark_aborted();
                return;
            }

            let mut parser = prepared.parser(stop_sequences);
            let mut content_restorer = RedactStreamRestorer::new();
            let mut reasoning_restorer = RedactStreamRestorer::new();
            let mut acc = ResponsesStreamAccumulator::new(msg_id);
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
                        if !delta.reasoning_content.is_empty() {
                            delta.reasoning_content =
                                reasoning_restorer.push(&delta.reasoning_content, sess);
                        }
                        if !delta.content.is_empty() {
                            delta.content = content_restorer.push(&delta.content, sess);
                        }
                        restore_tool_calls(&mut delta.tool_calls, Some(sess));
                    }
                    let hit_stop = delta.hit_stop;
                    if !acc.push_delta(delta, &mut |ev| send_ev(ev)) {
                        cancel_flag.store(true, Ordering::Release);
                        return;
                    }
                    if hit_stop {
                        stop_abort.store(true, Ordering::Release);
                    }
                },
            );

            match out {
                Ok(done) => {
                    let mut tail = parser.finish();
                    if let Some(sess) = pii_session.as_ref() {
                        let mut r_tail = reasoning_restorer.push(&tail.reasoning_content, sess);
                        r_tail.push_str(&reasoning_restorer.finish());
                        tail.reasoning_content = r_tail;
                        let mut c_tail = content_restorer.push(&tail.content, sess);
                        c_tail.push_str(&content_restorer.finish());
                        tail.content = c_tail;
                        restore_tool_calls(&mut tail.tool_calls, Some(sess));
                    }
                    let _ = acc.push_delta(tail, &mut |ev| send_ev(ev));
                    if let Some(lease) = api_key_lease {
                        lease.record_tokens((done.prompt_tokens + done.completion_tokens) as u64);
                    }
                    acc.finish(&mut |ev| send_ev(ev));
                    let reasoning_tokens = if acc.full_reasoning.is_empty() {
                        0
                    } else {
                        model
                            .tokenizer
                            .encode(&acc.full_reasoning, false)
                            .len()
                            .max(usize::from(done.completion_tokens > 0))
                            .min(done.completion_tokens)
                    };
                    let completed = ResponsesApiResponse {
                        id: resp_id,
                        object: "response",
                        created_at,
                        status: "completed",
                        model: model_name,
                        output: std::mem::take(&mut acc.finalized_output),
                        output_text: acc.full_content.clone(),
                        usage: ResponsesUsageStats {
                            input_tokens: done.prompt_tokens,
                            output_tokens: done.completion_tokens,
                            total_tokens: done.prompt_tokens + done.completion_tokens,
                            input_tokens_details: Some(ResponsesInputTokensDetails {
                                cached_tokens: done.radix_hit_tokens,
                            }),
                            output_tokens_details: Some(ResponsesOutputTokensDetails {
                                reasoning_tokens,
                            }),
                        },
                    };
                    let _ = send_ev(&ResponsesStreamEvent::Completed {
                        response: completed,
                    });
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
                        lease.record_tokens((prompt_tokens_for_quota + completion_tokens) as u64);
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
                        lease.record_tokens((prompt_tokens_for_quota + completion_tokens) as u64);
                    }
                    let (_, kind, code, _) = classify_infer_error(&err);
                    let _ = send_ev(&ResponsesStreamEvent::Error {
                        code: code.or(Some(kind)),
                        message: err.to_string(),
                    });
                    worker_guard.mark_aborted();
                }
            }
            drop_guard.push_sensitive_text(streamed_text);
            drop_guard.push_sensitive_text(acc.full_reasoning);
            drop_guard.push_sensitive_text(acc.full_content);
            drop_guard.push_sensitive_text(acc.active_reasoning_text);
            drop_guard.push_sensitive_text(acc.active_message_text);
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

    responses_acc::execute_responses_non_streaming(responses_acc::ResponsesNonStreamCtx {
        state,
        model,
        prepared,
        grammar_plan,
        messages,
        media_attachments,
        params,
        envelope,
        stop_sequences,
        pii_session,
        slot,
        api_key_lease,
        model_name,
        resp_id,
        msg_id,
        created_at,
        cache_key,
        cache_eligible,
        cache_status,
    })
    .await
}
