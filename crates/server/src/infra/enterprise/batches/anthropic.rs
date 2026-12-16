//! Local batch item executor for Anthropic `/v1/messages`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use prism_engine::error::InferError;
use prism_engine::frontend::{StructuredGrammarPlan, ToolChoiceConstraint};
use prism_engine::policy::pii::RedactSession;
use prism_engine::policy::validate_request_media_limit;
use prism_engine::runtime::causal_lm::GenerateChatRequest;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::runtime::vision::{MediaAttachment, MediaKind, mix_media_attachments_salt};
use prism_protocol::EngineSubmitEnvelope;
use serde::{Deserialize, Serialize};

use crate::app::dispatch::{
    next_scoped_id, redact_chat_messages, resolve_sampling_params, restore_tool_calls,
};
use crate::domain::SamplingOverrides;

const MAX_TOOL_RESULT_DEPTH: usize = 8;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BatchAnthropicSystemPrompt {
    Text(String),
    Blocks(Vec<BatchAnthropicContentBlockIn>),
}

impl BatchAnthropicSystemPrompt {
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

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BatchAnthropicMessageContentIn {
    Text(String),
    Blocks(Vec<BatchAnthropicContentBlockIn>),
}

#[derive(Debug, Deserialize)]
struct BatchAnthropicImageSource {
    #[serde(default)]
    media_type: String,
    #[serde(default)]
    data: String,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BatchAnthropicContentBlockIn {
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
    source: Option<BatchAnthropicImageSource>,
}

#[derive(Debug, Deserialize)]
struct BatchAnthropicMessageIn {
    role: String,
    content: BatchAnthropicMessageContentIn,
}

#[derive(Debug, Deserialize)]
struct BatchAnthropicToolDef {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum BatchAnthropicToolChoiceString {
    Auto,
    Any,
    None,
    Required,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BatchAnthropicToolChoiceObject {
    Auto {},
    Any {},
    Required {},
    None {},
    Tool { name: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
enum BatchAnthropicToolChoice {
    Object(BatchAnthropicToolChoiceObject),
    String(BatchAnthropicToolChoiceString),
}

impl BatchAnthropicToolChoice {
    fn as_constraint(&self) -> ToolChoiceConstraint<'_> {
        match self {
            Self::String(BatchAnthropicToolChoiceString::Auto)
            | Self::Object(BatchAnthropicToolChoiceObject::Auto {}) => ToolChoiceConstraint::Auto,
            Self::String(BatchAnthropicToolChoiceString::None)
            | Self::Object(BatchAnthropicToolChoiceObject::None {}) => ToolChoiceConstraint::None,
            Self::String(
                BatchAnthropicToolChoiceString::Any | BatchAnthropicToolChoiceString::Required,
            )
            | Self::Object(
                BatchAnthropicToolChoiceObject::Any {}
                | BatchAnthropicToolChoiceObject::Required {},
            ) => ToolChoiceConstraint::Required,
            Self::Object(BatchAnthropicToolChoiceObject::Tool { name }) => {
                ToolChoiceConstraint::Named(name.as_str())
            }
        }
    }

    const fn is_none(&self) -> bool {
        matches!(
            self,
            Self::String(BatchAnthropicToolChoiceString::None)
                | Self::Object(BatchAnthropicToolChoiceObject::None {})
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BatchAnthropicThinkingConfig {
    Enabled {
        #[serde(default)]
        budget_tokens: Option<usize>,
    },
    Disabled {},
}

impl BatchAnthropicThinkingConfig {
    fn resolve(self) -> Result<(bool, Option<usize>), InferError> {
        match self {
            Self::Enabled { budget_tokens } => {
                if budget_tokens == Some(0) {
                    return Err(InferError::InvalidRequest(
                        "thinking.budget_tokens must be greater than 0 when thinking.type='enabled'"
                            .to_owned(),
                    ));
                }
                Ok((true, budget_tokens))
            }
            Self::Disabled {} => Ok((false, None)),
        }
    }
}

#[derive(Debug, Deserialize)]
struct BatchAnthropicBody {
    model: String,
    messages: Vec<BatchAnthropicMessageIn>,
    #[serde(default)]
    system: Option<BatchAnthropicSystemPrompt>,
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
    tools: Vec<BatchAnthropicToolDef>,
    #[serde(default)]
    tool_choice: Option<BatchAnthropicToolChoice>,
    #[serde(default)]
    thinking: Option<BatchAnthropicThinkingConfig>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum BatchAnthropicBlockOut {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "thinking")]
    Thinking { thinking: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

#[derive(Debug, Serialize)]
struct BatchAnthropicUsage {
    input_tokens: usize,
    output_tokens: usize,
}

#[derive(Debug, Serialize)]
struct BatchAnthropicResp {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<BatchAnthropicBlockOut>,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
    usage: BatchAnthropicUsage,
}

fn push_image_source(
    src: BatchAnthropicImageSource,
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
    block: BatchAnthropicContentBlockIn,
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
                && let Ok(block) =
                    serde_json::from_value::<BatchAnthropicContentBlockIn>(obj_val.clone())
            {
                collect_block_in(block, texts, media, depth);
            } else {
                texts.push(obj_val.to_string());
            }
        }
        other => texts.push(other.to_string()),
    }
}

impl BatchAnthropicMessageContentIn {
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

fn tools_to_openai_json(tools: &[BatchAnthropicToolDef]) -> Vec<serde_json::Value> {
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

fn map_stop_reason(finish_reason: &str, has_tool_use: bool, hit_stop_seq: bool) -> &'static str {
    if has_tool_use {
        "tool_use"
    } else if hit_stop_seq {
        "stop_sequence"
    } else if finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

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
    let grammar_plan = StructuredGrammarPlan::from_tool_choice(
        req.tool_choice
            .as_ref()
            .map(BatchAnthropicToolChoice::as_constraint),
        &openai_tools_json,
        explicit_thinking,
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
        messages.push(ChatMessageInput {
            role: "system".to_owned(),
            content: system_parts.join("\n\n"),
        });
    }
    for m in req.messages {
        let (content, media) = m.content.into_text_and_media();
        media_attachments.extend(media);
        messages.push(ChatMessageInput {
            role: m.role,
            content,
        });
    }
    validate_request_media_limit(&media_attachments, spec.as_ref())?;
    redact_chat_messages(&mut messages, pii_session.as_mut());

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

    let prepared = model
        .prepare_chat(
            &messages,
            !media_attachments.is_empty(),
            grammar_plan.as_ref(),
            Some(&native_tools),
            explicit_thinking,
        )?
        .request_local();
    let mut parser = prepared.parser(req.stop_sequences);
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    let stop_abort = AtomicBool::new(false);
    let gen_req = GenerateChatRequest {
        messages: &messages,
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
        blocks.push(BatchAnthropicBlockOut::Thinking {
            thinking: reasoning,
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
            output_tokens: out.completion_tokens,
        },
    };
    Ok((serde_json::to_value(resp)?, total_tokens))
}
