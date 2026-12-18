//! Anthropic Messages API request DTOs and structured `tool_use` / `tool_result` conversion.

use prism_engine::runtime::tokenizer::StructuredChatMessage;
use prism_engine::runtime::vision::{MediaAttachment, MediaKind};
use serde::Deserialize;

use super::schema::{AnthropicThinkingConfig, AnthropicToolChoice};
use crate::app::dispatch::anthropic_tool_call_json;
use crate::domain::SamplingOverrides;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize, utoipa::ToSchema)]
pub(crate) struct AnthropicCacheControl {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ttl: Option<String>,
}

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
    pub(crate) media_type: String,
    #[serde(default)]
    pub(crate) data: String,
    #[serde(default)]
    pub(crate) url: Option<String>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicContentBlockIn {
    #[serde(rename = "type", default)]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) id: Option<String>,
    #[serde(default)]
    pub(crate) tool_use_id: Option<String>,
    #[serde(default)]
    pub(crate) text: Option<String>,
    #[serde(default)]
    pub(crate) thinking: Option<String>,
    #[serde(default)]
    #[expect(dead_code)]
    pub(crate) signature: Option<String>,
    #[serde(default)]
    pub(crate) content: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) input: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) source: Option<AnthropicImageSource>,
    #[serde(default)]
    pub(crate) cache_control: Option<AnthropicCacheControl>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicMessageIn {
    pub(crate) role: String,
    pub(crate) content: AnthropicMessageContentIn,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicToolDef {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: Option<String>,
    #[serde(default)]
    pub(crate) input_schema: Option<serde_json::Value>,
    #[serde(default)]
    pub(crate) cache_control: Option<AnthropicCacheControl>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub(crate) struct AnthropicMessagesRequest {
    pub(crate) model: String,
    pub(crate) messages: Vec<AnthropicMessageIn>,
    #[serde(default)]
    pub(crate) system: Option<AnthropicSystemPrompt>,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) min_p: Option<f32>,
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) stop_sequences: Vec<String>,
    #[serde(default)]
    pub(crate) stream: bool,
    #[serde(default)]
    pub(crate) tools: Vec<AnthropicToolDef>,
    #[serde(default)]
    pub(crate) tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub(crate) thinking: Option<AnthropicThinkingConfig>,
}

pub(super) struct ParsedAnthropicBody {
    pub(super) model_name: String,
    pub(super) system_text: Option<String>,
    pub(super) user_messages: Vec<StructuredChatMessage>,
    pub(super) media_attachments: Vec<MediaAttachment>,
    pub(super) sampling_overrides: SamplingOverrides,
    pub(super) stop_sequences: Vec<String>,
    pub(super) is_stream: bool,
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

fn collect_nested_block(
    block: AnthropicContentBlockIn,
    texts: &mut Vec<String>,
    thinking_parts: &mut Vec<String>,
    media: &mut Vec<MediaAttachment>,
    depth: usize,
) {
    match block.kind.as_str() {
        "text" | "" => {
            if let Some(t) = block.text {
                texts.push(t);
            }
        }
        "thinking" => {
            if let Some(t) = block.thinking.or(block.text)
                && !t.is_empty()
            {
                thinking_parts.push(t);
            }
        }
        "image" => {
            if let Some(src) = block.source {
                push_image_source(src, texts, media);
            }
        }
        "tool_use" => {
            let tc = anthropic_tool_call_json(block.id, block.name, block.input);
            if let Ok(serialized) = serde_json::to_string(&tc) {
                texts.push(format!("<tool_call>{serialized}</tool_call>"));
            }
        }
        "tool_result" => {
            if let Some(v) = block.content {
                collect_tool_result_value(v, texts, thinking_parts, media, depth + 1);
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
    thinking_parts: &mut Vec<String>,
    media: &mut Vec<MediaAttachment>,
    depth: usize,
) {
    match value {
        serde_json::Value::String(s) => texts.push(s),
        serde_json::Value::Null => {}
        serde_json::Value::Array(items) if depth < MAX_TOOL_RESULT_DEPTH => {
            for item in items {
                collect_tool_result_value(item, texts, thinking_parts, media, depth + 1);
            }
        }
        serde_json::Value::Object(map) if depth < MAX_TOOL_RESULT_DEPTH => {
            let is_block = map
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|t| {
                    matches!(t, "text" | "image" | "tool_use" | "tool_result" | "thinking")
                });
            let obj_val = serde_json::Value::Object(map);
            if is_block
                && let Ok(block) = serde_json::from_value::<AnthropicContentBlockIn>(obj_val.clone())
            {
                collect_nested_block(block, texts, thinking_parts, media, depth);
            } else {
                texts.push(obj_val.to_string());
            }
        }
        other => texts.push(other.to_string()),
    }
}

pub(super) fn push_anthropic_message_structured(
    msg: AnthropicMessageIn,
    out_messages: &mut Vec<StructuredChatMessage>,
    media_out: &mut Vec<MediaAttachment>,
) {
    let role = msg.role;
    match msg.content {
        AnthropicMessageContentIn::Text(s) => {
            out_messages.push(StructuredChatMessage {
                role,
                content: s,
                ..Default::default()
            });
        }
        AnthropicMessageContentIn::Blocks(blocks) => {
            let mut texts = Vec::new();
            let mut thinking_parts = Vec::new();
            let mut tool_calls = Vec::new();
            let mut emitted_any = false;

            let flush_pending = |role: &str,
                                 texts: &mut Vec<String>,
                                 thinking_parts: &mut Vec<String>,
                                 tool_calls: &mut Vec<serde_json::Value>,
                                 out: &mut Vec<StructuredChatMessage>,
                                 emitted: &mut bool| {
                if !texts.is_empty() || !thinking_parts.is_empty() || !tool_calls.is_empty() {
                    out.push(StructuredChatMessage {
                        role: role.to_owned(),
                        content: std::mem::take(texts).join("\n"),
                        reasoning_content: (!thinking_parts.is_empty())
                            .then(|| std::mem::take(thinking_parts).join("\n")),
                        tool_calls: (!tool_calls.is_empty()).then(|| std::mem::take(tool_calls)),
                        ..Default::default()
                    });
                    *emitted = true;
                }
            };

            for block in blocks {
                match block.kind.as_str() {
                    "tool_use" if role == "assistant" => {
                        tool_calls.push(anthropic_tool_call_json(
                            block.id,
                            block.name,
                            block.input,
                        ));
                    }
                    "tool_result" => {
                        flush_pending(
                            &role,
                            &mut texts,
                            &mut thinking_parts,
                            &mut tool_calls,
                            out_messages,
                            &mut emitted_any,
                        );
                        let tool_call_id = block.tool_use_id.filter(|s| !s.trim().is_empty());
                        let mut tr_texts = Vec::new();
                        let mut tr_thinking = Vec::new();
                        if let Some(v) = block.content {
                            collect_tool_result_value(v, &mut tr_texts, &mut tr_thinking, media_out, 1);
                        }
                        out_messages.push(StructuredChatMessage {
                            role: "tool".to_owned(),
                            content: tr_texts.join("\n"),
                            tool_call_id,
                            reasoning_content: (!tr_thinking.is_empty())
                                .then(|| tr_thinking.join("\n")),
                            ..Default::default()
                        });
                        emitted_any = true;
                    }
                    _ => collect_nested_block(block, &mut texts, &mut thinking_parts, media_out, 0),
                }
            }

            flush_pending(
                &role,
                &mut texts,
                &mut thinking_parts,
                &mut tool_calls,
                out_messages,
                &mut emitted_any,
            );
            if !emitted_any {
                out_messages.push(StructuredChatMessage {
                    role,
                    ..Default::default()
                });
            }
        }
    }
}

fn is_ephemeral_cache_control(cc: Option<&AnthropicCacheControl>) -> bool {
    cc.is_some_and(|c| c.kind.eq_ignore_ascii_case("ephemeral"))
}

fn value_has_ephemeral_cache_control(val: &serde_json::Value, depth: usize) -> bool {
    if depth >= MAX_TOOL_RESULT_DEPTH {
        return false;
    }
    match val {
        serde_json::Value::Array(items) => items
            .iter()
            .any(|v| value_has_ephemeral_cache_control(v, depth + 1)),
        serde_json::Value::Object(map) => {
            if map
                .get("cache_control")
                .and_then(|cc| cc.get("type"))
                .and_then(serde_json::Value::as_str)
                .is_some_and(|t| t.eq_ignore_ascii_case("ephemeral"))
            {
                return true;
            }
            map.get("content")
                .is_some_and(|c| value_has_ephemeral_cache_control(c, depth + 1))
        }
        _ => false,
    }
}

pub(super) fn request_has_ephemeral_cache_control(req: &AnthropicMessagesRequest) -> bool {
    if let Some(AnthropicSystemPrompt::Blocks(blocks)) = req.system.as_ref()
        && blocks
            .iter()
            .any(|b| is_ephemeral_cache_control(b.cache_control.as_ref()))
    {
        return true;
    }
    if req
        .tools
        .iter()
        .any(|t| is_ephemeral_cache_control(t.cache_control.as_ref()))
    {
        return true;
    }
    req.messages.iter().any(|m| {
        let AnthropicMessageContentIn::Blocks(blocks) = &m.content else {
            return false;
        };
        blocks.iter().any(|b| {
            is_ephemeral_cache_control(b.cache_control.as_ref())
                || b.content
                    .as_ref()
                    .is_some_and(|v| value_has_ephemeral_cache_control(v, 0))
        })
    })
}

pub(super) fn build_fallback_tool_prompt(tools: &[AnthropicToolDef]) -> String {
    let mut tool_desc = String::from(
        "Available tools (invoke using <tool_call>{\"name\":...,\"arguments\":...}</tool_call>):\n",
    );
    for t in tools {
        tool_desc.push_str(&format!("- {}", t.name));
        if let Some(d) = &t.description {
            tool_desc.push_str(&format!(": {d}"));
        }
        if let Some(schema) = &t.input_schema {
            tool_desc.push_str(&format!(" | schema: {schema}"));
        }
        tool_desc.push('\n');
    }
    tool_desc
}

pub(super) fn anthropic_tools_to_openai_json(tools: &[AnthropicToolDef]) -> Vec<serde_json::Value> {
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

pub(super) fn parse_anthropic_body(
    req: AnthropicMessagesRequest,
    thinking_budget: Option<usize>,
) -> ParsedAnthropicBody {
    let system_text = req
        .system
        .map(AnthropicSystemPrompt::into_text)
        .filter(|t| !t.trim().is_empty());
    let mut user_messages = Vec::with_capacity(req.messages.len());
    let mut media_attachments = Vec::new();
    for m in req.messages {
        push_anthropic_message_structured(m, &mut user_messages, &mut media_attachments);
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
    ParsedAnthropicBody {
        model_name: req.model,
        system_text,
        user_messages,
        media_attachments,
        sampling_overrides,
        stop_sequences: req.stop_sequences,
        is_stream: req.stream,
    }
}

#[cfg(test)]
#[path = "convert_tests.rs"]
mod tests;
