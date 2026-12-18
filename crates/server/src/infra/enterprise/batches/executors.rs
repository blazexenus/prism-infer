//! Per-endpoint local execution paths for `/v1/batches` items.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use prism_engine::error::InferError;
use prism_engine::frontend::{StructuredGrammarPlan, ToolChoiceConstraint};
use prism_engine::policy::pii::RedactSession;
use prism_engine::runtime::causal_lm::{GenerateChatRequest, SamplingExtensions, TokenLogprob};
use prism_engine::runtime::pool::ModelPool;
use prism_engine::runtime::tokenizer::{ChatMessageInput, HfTokenizer, StructuredChatMessage};
use prism_engine::runtime::vision::mix_media_attachments_salt;
use prism_protocol::EngineSubmitEnvelope;

use super::simple_executors::{execute_batch_embeddings, execute_batch_rerank};
use super::types::{
    BatchChatAssistantMsg, BatchChatBody, BatchChatChoice, BatchChatResp, BatchResponsesBody,
    BatchUsage,
};
use super::{anthropic, next_id};
use crate::app::dispatch::{
    build_responses_output_items, collect_messages_and_media, fallback_flatten_structured_tools,
    inject_openai_tools_into_messages, next_scoped_id, redact_chat_messages,
    resolve_openai_finish_reason, resolve_sampling_params, restore_tool_calls,
    structured_to_chat_inputs,
};
use crate::domain::{
    ChatChoiceLogprobs, ChatTokenLogprob, ChatTopLogprob, ResponsesApiResponse,
    ResponsesInputDto, ResponsesInputTokensDetails, ResponsesOutputTokensDetails,
    ResponsesUsageStats, SamplingOverrides, StopSequencesDto, ToolChoice, ToolChoiceMode,
};

fn tool_choice_to_constraint(choice: Option<&ToolChoice>) -> Option<ToolChoiceConstraint<'_>> {
    choice.map(|c| match c {
        ToolChoice::Mode(ToolChoiceMode::Auto) => ToolChoiceConstraint::Auto,
        ToolChoice::Mode(ToolChoiceMode::None) => ToolChoiceConstraint::None,
        ToolChoice::Mode(ToolChoiceMode::Required) => ToolChoiceConstraint::Required,
        ToolChoice::ChatFunction(named) => ToolChoiceConstraint::Named(named.function.name.as_str()),
        ToolChoice::ResponsesFunction(named) => ToolChoiceConstraint::Named(named.name.as_str()),
    })
}

fn build_batch_sampling_extensions(
    presence_penalty: Option<f32>,
    logit_bias: Option<&HashMap<String, f32>>,
    logprobs: Option<bool>,
    top_logprobs: Option<u8>,
) -> Result<(SamplingExtensions, bool), InferError> {
    if let Some(p) = presence_penalty
        && !p.is_finite()
    {
        return Err(InferError::InvalidRequest(
            "presence_penalty must be a finite number".to_owned(),
        ));
    }
    let mut parsed_bias = HashMap::new();
    if let Some(raw_map) = logit_bias {
        for (raw_id, &bias) in raw_map {
            let token_id = raw_id.trim().parse::<u32>().map_err(|_| {
                InferError::InvalidRequest(format!(
                    "invalid logit_bias token id '{raw_id}': expected unsigned integer"
                ))
            })?;
            if !bias.is_finite() {
                return Err(InferError::InvalidRequest(format!(
                    "invalid logit_bias value for token '{raw_id}': must be finite"
                )));
            }
            parsed_bias.insert(token_id, bias);
        }
    }
    if let Some(n) = top_logprobs
        && n > 20
    {
        return Err(InferError::InvalidRequest(
            "top_logprobs must be between 0 and 20".to_owned(),
        ));
    }
    if logprobs == Some(false) && top_logprobs.is_some() {
        return Err(InferError::InvalidRequest(
            "top_logprobs requires logprobs=true".to_owned(),
        ));
    }
    let enable_logprobs = logprobs.unwrap_or(false) || top_logprobs.is_some();
    let ext = SamplingExtensions {
        presence_penalty: presence_penalty.unwrap_or(0.0),
        logit_bias: parsed_bias,
        logprobs: enable_logprobs,
        top_logprobs: if enable_logprobs {
            top_logprobs.unwrap_or(0)
        } else {
            0
        },
        thinking_budget: None,
    };
    Ok((ext, enable_logprobs))
}

fn has_non_default_ext(ext: &SamplingExtensions) -> bool {
    ext.presence_penalty.abs() > f32::EPSILON
        || !ext.logit_bias.is_empty()
        || ext.logprobs
        || ext.top_logprobs > 0
        || ext.thinking_budget.is_some()
}

fn drain_batch_logprobs(
    sink: Option<&Arc<Mutex<Vec<TokenLogprob>>>>,
    tokenizer: &HfTokenizer,
) -> Option<ChatChoiceLogprobs> {
    let sink = sink?;
    let guard = sink.lock().ok()?;
    if guard.is_empty() {
        return None;
    }
    let content = guard
        .iter()
        .map(|lp| {
            let token = tokenizer.decode(&[lp.token_id]);
            let bytes = Some(token.as_bytes().to_vec());
            let top_logprobs = lp
                .top_logprobs
                .iter()
                .map(|e| {
                    let t = tokenizer.decode(&[e.token_id]);
                    let b = Some(t.as_bytes().to_vec());
                    ChatTopLogprob {
                        token: t,
                        logprob: e.logprob,
                        bytes: b,
                    }
                })
                .collect();
            ChatTokenLogprob {
                token,
                logprob: lp.logprob,
                bytes,
                top_logprobs,
            }
        })
        .collect();
    Some(ChatChoiceLogprobs { content })
}

pub(super) fn execute_batch_item(
    pool: &ModelPool,
    endpoint: &str,
    body: serde_json::Value,
    pii_redaction: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<(serde_json::Value, usize), InferError> {
    match endpoint {
        "/v1/messages" => anthropic::execute_anthropic_batch_item(
            pool,
            body,
            pii_redaction,
            cancel,
            format!("batch:{}", next_id("req")),
        ),
        "/v1/chat/completions" => execute_batch_chat(pool, body, pii_redaction, cancel),
        "/v1/responses" => execute_batch_responses(pool, body, pii_redaction, cancel),
        "/v1/embeddings" => execute_batch_embeddings(pool, body, pii_redaction),
        "/v1/rerank" => execute_batch_rerank(pool, body, pii_redaction),
        other => Err(InferError::InvalidRequest(format!(
            "unsupported batch item endpoint '{other}'"
        ))),
    }
}

fn execute_batch_chat(
    pool: &ModelPool,
    body: serde_json::Value,
    pii_redaction: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<(serde_json::Value, usize), InferError> {
    let req: BatchChatBody = serde_json::from_value(body)?;
    let (sampling_ext, enable_logprobs) = build_batch_sampling_extensions(
        req.presence_penalty,
        req.logit_bias.as_ref(),
        req.logprobs,
        req.top_logprobs,
    )?;
    let explicit_thinking = req.enable_thinking.or_else(|| {
        req.reasoning_effort
            .as_deref()
            .map(|e| !e.eq_ignore_ascii_case("none"))
    });
    let allow_parallel = req.parallel_tool_calls.unwrap_or(true);
    let grammar_plan = StructuredGrammarPlan::from_request_with_tool_choice_with_parallel(
        req.response_format.as_ref(),
        tool_choice_to_constraint(req.tool_choice.as_ref()),
        &req.tools,
        explicit_thinking,
        allow_parallel,
    )?;
    let tools_disabled = req.tool_choice.as_ref().is_some_and(ToolChoice::is_none);
    let model = pool.get_causal(&req.model)?;
    let spec = pool.model_spec(&req.model);
    let mut pii_session = pii_redaction.then(RedactSession::new);
    let mut messages = Vec::with_capacity(
        req.messages.len() + usize::from(!tools_disabled && !req.tools.is_empty()),
    );
    let media_attachments = collect_messages_and_media(req.messages, spec.as_ref(), &mut messages)?;
    redact_chat_messages(&mut messages, pii_session.as_mut());
    let predicted_text = req.prediction.map(|pred| {
        let raw = pred.content.into_text();
        if let Some(sess) = pii_session.as_mut() {
            sess.redact_text(&raw)
        } else {
            raw
        }
    });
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
            max_tokens: req.max_tokens,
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
    let pck = req
        .prompt_cache_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut envelope = EngineSubmitEnvelope {
        cache_salt: pck.map_or_else(|| format!("batch:{}", next_id("req")), |k| format!("pck:{k}")),
        no_disk_cache: false,
        priority: -10,
        ..Default::default()
    };
    mix_media_attachments_salt(&mut envelope, &media_attachments);
    let stop_sequences = req
        .stop
        .map(StopSequencesDto::into_vec)
        .unwrap_or_default();
    let mut prepared = model.prepare_chat_structured(
        &messages,
        !media_attachments.is_empty(),
        grammar_plan.as_ref(),
        Some(&native_tools),
        explicit_thinking,
    )?;
    if pck.is_none() {
        prepared = prepared.request_local();
    }
    if has_non_default_ext(&sampling_ext) {
        prepared = prepared.with_sampling_extensions(sampling_ext);
    }
    let logprob_sink = enable_logprobs.then(|| Arc::new(Mutex::new(Vec::new())));
    if let Some(sink) = &logprob_sink {
        prepared = prepared.with_logprob_sink(Arc::clone(sink));
    }
    if let Some(pred_text) = predicted_text.as_deref().filter(|s| !s.is_empty()) {
        let pred_tokens = model.tokenizer.encode(pred_text, false);
        if !pred_tokens.is_empty() {
            prepared = prepared.with_predicted_tokens(pred_tokens);
        }
    }
    let mut parser = prepared.parser(stop_sequences);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let stop_abort = AtomicBool::new(false);
    let legacy_messages: Vec<ChatMessageInput> = structured_to_chat_inputs(&messages);
    let gen_req = GenerateChatRequest {
        messages: &legacy_messages,
        media: &media_attachments,
        params: &params,
        envelope: &envelope,
        cancel,
    };

    let out = model.generate_prepared_chat(
        &gen_req,
        grammar_plan.as_ref(),
        prepared,
        Some(&stop_abort),
        pool.radix(),
        |piece| {
            let d = parser.push(piece);
            content.push_str(&d.content);
            reasoning.push_str(&d.reasoning_content);
            tool_calls.extend(d.tool_calls);
            if d.hit_stop {
                stop_abort.store(true, Ordering::Release);
            }
        },
    )?;
    let tail = parser.finish();
    content.push_str(&tail.content);
    reasoning.push_str(&tail.reasoning_content);
    tool_calls.extend(tail.tool_calls);
    if let Some(sess) = pii_session.as_ref() {
        content = sess.restore_text(&content);
        reasoning = sess.restore_text(&reasoning);
        restore_tool_calls(&mut tool_calls, Some(sess));
    }
    let finish_reason =
        resolve_openai_finish_reason(!tool_calls.is_empty(), parser.is_stopped(), out.finish_reason);
    let choice_logprobs = drain_batch_logprobs(logprob_sink.as_ref(), &model.tokenizer);
    let total_tokens = out.prompt_tokens + out.completion_tokens;
    let resp = BatchChatResp {
        id: next_id("chatcmpl"),
        object: "chat.completion",
        model: req.model,
        choices: vec![BatchChatChoice {
            index: 0,
            message: BatchChatAssistantMsg {
                role: "assistant",
                content,
                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            },
            finish_reason,
            logprobs: choice_logprobs,
        }],
        usage: BatchUsage {
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.completion_tokens,
            total_tokens,
        },
    };
    Ok((serde_json::to_value(resp)?, total_tokens))
}

fn execute_batch_responses(
    pool: &ModelPool,
    body: serde_json::Value,
    pii_redaction: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<(serde_json::Value, usize), InferError> {
    let req: BatchResponsesBody = serde_json::from_value(body)?;
    let explicit_thinking = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .map(|e| !e.eq_ignore_ascii_case("none"));
    let format_dto = req
        .response_format
        .or_else(|| req.text.and_then(|t| t.format));
    let allow_parallel = req.parallel_tool_calls.unwrap_or(true);
    let grammar_plan = StructuredGrammarPlan::from_request_with_tool_choice_with_parallel(
        format_dto.as_ref(),
        tool_choice_to_constraint(req.tool_choice.as_ref()),
        &req.tools,
        explicit_thinking,
        allow_parallel,
    )?;
    let tools_disabled = req.tool_choice.as_ref().is_some_and(ToolChoice::is_none);
    let model = pool.get_causal(&req.model)?;
    let spec = pool.model_spec(&req.model);
    let mut pii_session = pii_redaction.then(RedactSession::new);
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
    let media_attachments = match (req.input, req.messages) {
        (Some(ResponsesInputDto::Text(text)), _) => {
            messages.push(StructuredChatMessage {
                role: "user".to_owned(),
                content: text,
                ..Default::default()
            });
            Vec::new()
        }
        (Some(ResponsesInputDto::Messages(list)), _) | (None, Some(list)) => {
            collect_messages_and_media(list, spec.as_ref(), &mut messages)?
        }
        (None, None) => {
            return Err(InferError::InvalidRequest(
                "/v1/responses batch item requires 'input' or 'messages'".to_owned(),
            ));
        }
    };
    redact_chat_messages(&mut messages, pii_session.as_mut());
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
            max_tokens: req.max_output_tokens.or(req.max_tokens),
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
    let mut envelope = EngineSubmitEnvelope {
        cache_salt: format!("batch:{}", next_id("req")),
        no_disk_cache: false,
        priority: -10,
        ..Default::default()
    };
    mix_media_attachments_salt(&mut envelope, &media_attachments);
    let stop_sequences = req
        .stop
        .map(StopSequencesDto::into_vec)
        .unwrap_or_default();
    let prepared = model
        .prepare_chat_structured(
            &messages,
            !media_attachments.is_empty(),
            grammar_plan.as_ref(),
            Some(&native_tools),
            explicit_thinking,
        )?
        .request_local();
    let mut parser = prepared.parser(stop_sequences);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let stop_abort = AtomicBool::new(false);
    let legacy_messages: Vec<ChatMessageInput> = structured_to_chat_inputs(&messages);
    let gen_req = GenerateChatRequest {
        messages: &legacy_messages,
        media: &media_attachments,
        params: &params,
        envelope: &envelope,
        cancel,
    };

    let out = model.generate_prepared_chat(
        &gen_req,
        grammar_plan.as_ref(),
        prepared,
        Some(&stop_abort),
        pool.radix(),
        |piece| {
            let d = parser.push(piece);
            reasoning.push_str(&d.reasoning_content);
            content.push_str(&d.content);
            tool_calls.extend(d.tool_calls);
            if d.hit_stop {
                stop_abort.store(true, Ordering::Release);
            }
        },
    )?;
    let tail = parser.finish();
    reasoning.push_str(&tail.reasoning_content);
    content.push_str(&tail.content);
    tool_calls.extend(tail.tool_calls);
    if let Some(sess) = pii_session.as_ref() {
        reasoning = sess.restore_text(&reasoning);
        content = sess.restore_text(&content);
        restore_tool_calls(&mut tool_calls, Some(sess));
    }
    let (created_at, resp_id) = next_scoped_id("resp", '-');
    let (_, msg_id) = next_scoped_id("msg", '-');
    let reasoning_tokens = if reasoning.is_empty() {
        0
    } else {
        model
            .tokenizer
            .encode(&reasoning, false)
            .len()
            .max(usize::from(out.completion_tokens > 0))
            .min(out.completion_tokens)
    };
    let output = build_responses_output_items(&msg_id, &reasoning, &content, tool_calls);
    let total_tokens = out.prompt_tokens + out.completion_tokens;
    let dto = ResponsesApiResponse {
        id: resp_id,
        object: "response",
        created_at,
        status: "completed",
        model: req.model,
        output,
        output_text: content,
        usage: ResponsesUsageStats {
            input_tokens: out.prompt_tokens,
            output_tokens: out.completion_tokens,
            total_tokens,
            input_tokens_details: Some(ResponsesInputTokensDetails {
                cached_tokens: out.radix_hit_tokens,
            }),
            output_tokens_details: Some(ResponsesOutputTokensDetails { reasoning_tokens }),
        },
    };
    Ok((serde_json::to_value(dto)?, total_tokens))
}

