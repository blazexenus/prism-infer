//! Local batch item executor for Anthropic `/v1/messages`.

#[path = "anthropic_convert.rs"]
mod convert;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use prism_engine::error::InferError;
use prism_engine::frontend::StructuredGrammarPlan;
use prism_engine::policy::pii::RedactSession;
use prism_engine::policy::validate_request_media_limit;
use prism_engine::runtime::causal_lm::{GenerateChatRequest, SamplingExtensions};
use prism_engine::runtime::tokenizer::{ChatMessageInput, StructuredChatMessage};
use prism_engine::runtime::vision::mix_media_attachments_salt;
use prism_protocol::EngineSubmitEnvelope;

use self::convert::{
    BatchAnthropicBlockOut, BatchAnthropicBody, BatchAnthropicResp, BatchAnthropicToolChoice,
    BatchAnthropicUsage, compute_thinking_signature, map_stop_reason,
    push_anthropic_message_structured, tools_to_openai_json,
};
use crate::app::dispatch::{
    fallback_flatten_structured_tools, next_scoped_id, redact_chat_messages,
    reject_remote_media_urls, resolve_sampling_params, restore_tool_calls,
    structured_to_chat_inputs,
};
use crate::domain::SamplingOverrides;

pub(super) fn execute_anthropic_batch_item(
    pool: &prism_engine::runtime::pool::ModelPool,
    body: serde_json::Value,
    pii_redaction: bool,
    cancel: &Arc<AtomicBool>,
    cache_salt: String,
) -> Result<(serde_json::Value, usize), InferError> {
    let req: BatchAnthropicBody = serde_json::from_value(body)?;
    let (explicit_thinking, thinking_budget) = match req.thinking {
        Some(cfg) => {
            let (enabled, budget) = cfg.resolve()?;
            (Some(enabled), budget)
        }
        None => (None, None),
    };
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .is_some_and(BatchAnthropicToolChoice::is_none);
    let openai_tools_json = if tools_disabled || req.tools.is_empty() {
        Vec::new()
    } else {
        tools_to_openai_json(&req.tools)
    };
    let allow_parallel = req
        .tool_choice
        .as_ref()
        .is_none_or(BatchAnthropicToolChoice::allow_parallel_tool_use);
    let grammar_plan = StructuredGrammarPlan::from_request_with_tool_choice_with_parallel(
        None,
        req.tool_choice
            .as_ref()
            .map(BatchAnthropicToolChoice::as_constraint),
        &openai_tools_json,
        explicit_thinking,
        allow_parallel,
    )?;

    let model = pool.get_causal(&req.model)?;
    let spec = pool.model_spec(&req.model);
    let mut pii_session = pii_redaction.then(RedactSession::new);
    let supports_native_tools = model.tokenizer.supports_native_tools();

    let mut messages = Vec::with_capacity(req.messages.len() + 1);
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
        messages.push(StructuredChatMessage {
            role: "system".to_owned(),
            content: system_parts.join("\n\n"),
            ..Default::default()
        });
    }
    for m in req.messages {
        push_anthropic_message_structured(m, &mut messages, &mut media_attachments);
    }
    reject_remote_media_urls(&media_attachments)?;
    validate_request_media_limit(&media_attachments, spec.as_ref())?;
    redact_chat_messages(&mut messages, pii_session.as_mut());
    if !supports_native_tools {
        fallback_flatten_structured_tools(&mut messages);
    }

    let default_max_tokens = thinking_budget.map_or(1024, |b| 1024usize.max(b.saturating_add(256)));
    let params = resolve_sampling_params(
        SamplingOverrides {
            max_tokens: req.max_tokens,
            default_max_tokens,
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
        cache_salt,
        no_disk_cache: false,
        priority: -10,
        ..Default::default()
    };
    mix_media_attachments_salt(&mut envelope, &media_attachments);

    let mut prepared = model
        .prepare_chat_structured(
            &messages,
            !media_attachments.is_empty(),
            grammar_plan.as_ref(),
            Some(&native_tools),
            explicit_thinking,
        )?
        .request_local();
    if let Some(budget) = thinking_budget {
        prepared = prepared.with_sampling_extensions(SamplingExtensions {
            thinking_budget: Some(u32::try_from(budget).unwrap_or(u32::MAX)),
            ..Default::default()
        });
    }
    let mut parser = prepared.parser(req.stop_sequences);
    let mut reasoning = String::new();
    let mut text = String::new();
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
            text.push_str(&d.content);
            tool_calls.extend(d.tool_calls);
            if d.hit_stop {
                stop_abort.store(true, Ordering::Release);
            }
        },
    )?;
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
    let has_tools = !tool_calls.is_empty();
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        let signature = compute_thinking_signature(&reasoning);
        blocks.push(BatchAnthropicBlockOut::Thinking {
            thinking: reasoning,
            signature,
        });
    }
    if !text.is_empty() || (!has_tools && blocks.is_empty()) {
        blocks.push(BatchAnthropicBlockOut::Text { text });
    }
    for tc in tool_calls {
        let input = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
            .unwrap_or(serde_json::Value::String(tc.function.arguments));
        blocks.push(BatchAnthropicBlockOut::ToolUse {
            id: next_scoped_id("toolu", '_').1,
            name: tc.function.name,
            input,
        });
    }
    let total_tokens = out.prompt_tokens + out.completion_tokens;
    let resp = BatchAnthropicResp {
        id: next_scoped_id("msg", '_').1,
        kind: "message",
        role: "assistant",
        model: req.model,
        content: blocks,
        stop_reason: map_stop_reason(&out.finish_reason, has_tools, hit_stop_seq),
        stop_sequence: if has_tools { None } else { matched_stop },
        usage: BatchAnthropicUsage {
            input_tokens: out.prompt_tokens,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            output_tokens: out.completion_tokens,
        },
    };
    Ok((serde_json::to_value(resp)?, total_tokens))
}
