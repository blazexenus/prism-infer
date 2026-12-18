//! Anthropic `/v1/messages` batch DTOs and structured message/tool conversion.

use prism_engine::error::InferError;
use prism_engine::frontend::ToolChoiceConstraint;
use prism_engine::runtime::tokenizer::StructuredChatMessage;
use prism_engine::runtime::vision::{MediaAttachment, MediaKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::app::dispatch::anthropic_tool_call_json;

const MAX_TOOL_RESULT_DEPTH: usize = 8;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum BatchAnthropicSystemPrompt {
    Text(String),
    Blocks(Vec<BatchAnthropicContentBlockIn>),
}

impl BatchAnthropicSystemPrompt {
    pub(super) fn into_text(self) -> String {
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
pub(super) enum BatchAnthropicMessageContentIn {
    Text(String),
    Blocks(Vec<BatchAnthropicContentBlockIn>),
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchAnthropicImageSource {
    #[serde(default)]
    pub(super) media_type: String,
    #[serde(default)]
    pub(super) data: String,
    #[serde(default)]
    pub(super) url: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchAnthropicContentBlockIn {
    #[serde(rename = "type", default)]
    pub(super) kind: String,
    #[serde(default)]
    pub(super) id: Option<String>,
    #[serde(default)]
    pub(super) tool_use_id: Option<String>,
    #[serde(default)]
    pub(super) text: Option<String>,
    #[serde(default)]
    pub(super) thinking: Option<String>,
    #[serde(default)]
    pub(super) content: Option<serde_json::Value>,
    #[serde(default)]
    pub(super) name: Option<String>,
    #[serde(default)]
    pub(super) input: Option<serde_json::Value>,
    #[serde(default)]
    pub(super) source: Option<BatchAnthropicImageSource>,
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchAnthropicMessageIn {
    pub(super) role: String,
    pub(super) content: BatchAnthropicMessageContentIn,
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchAnthropicToolDef {
    pub(super) name: String,
    #[serde(default)]
    pub(super) description: Option<String>,
    #[serde(default)]
    pub(super) input_schema: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum BatchAnthropicToolChoiceString {
    Auto,
    Any,
    None,
    Required,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum BatchAnthropicToolChoiceObject {
    Auto {
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
    Any {
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
    Required {
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
    None {},
    Tool {
        name: String,
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub(super) enum BatchAnthropicToolChoice {
    Object(BatchAnthropicToolChoiceObject),
    String(BatchAnthropicToolChoiceString),
}

impl BatchAnthropicToolChoice {
    pub(super) fn as_constraint(&self) -> ToolChoiceConstraint<'_> {
        match self {
            Self::String(BatchAnthropicToolChoiceString::Auto)
            | Self::Object(BatchAnthropicToolChoiceObject::Auto { .. }) => {
                ToolChoiceConstraint::Auto
            }
            Self::String(BatchAnthropicToolChoiceString::None)
            | Self::Object(BatchAnthropicToolChoiceObject::None {}) => ToolChoiceConstraint::None,
            Self::String(
                BatchAnthropicToolChoiceString::Any | BatchAnthropicToolChoiceString::Required,
            )
            | Self::Object(
                BatchAnthropicToolChoiceObject::Any { .. }
                | BatchAnthropicToolChoiceObject::Required { .. },
            ) => ToolChoiceConstraint::Required,
            Self::Object(BatchAnthropicToolChoiceObject::Tool { name, .. }) => {
                ToolChoiceConstraint::Named(name.as_str())
            }
        }
    }

    pub(super) const fn is_none(&self) -> bool {
        matches!(
            self,
            Self::String(BatchAnthropicToolChoiceString::None)
                | Self::Object(BatchAnthropicToolChoiceObject::None {})
        )
    }

    pub(super) const fn allow_parallel_tool_use(&self) -> bool {
        !matches!(
            self,
            Self::Object(
                BatchAnthropicToolChoiceObject::Auto {
                    disable_parallel_tool_use: Some(true),
                } | BatchAnthropicToolChoiceObject::Any {
                    disable_parallel_tool_use: Some(true),
                } | BatchAnthropicToolChoiceObject::Required {
                    disable_parallel_tool_use: Some(true),
                } | BatchAnthropicToolChoiceObject::Tool {
                    disable_parallel_tool_use: Some(true),
                    ..
                }
            )
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum BatchAnthropicThinkingConfig {
    Enabled {
        #[serde(default)]
        budget_tokens: Option<usize>,
    },
    Disabled {},
}

impl BatchAnthropicThinkingConfig {
    pub(super) fn resolve(self) -> Result<(bool, Option<usize>), InferError> {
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
pub(super) struct BatchAnthropicBody {
    pub(super) model: String,
    pub(super) messages: Vec<BatchAnthropicMessageIn>,
    #[serde(default)]
    pub(super) system: Option<BatchAnthropicSystemPrompt>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    #[serde(default)]
    pub(super) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) stop_sequences: Vec<String>,
    #[serde(default)]
    pub(super) tools: Vec<BatchAnthropicToolDef>,
    #[serde(default)]
    pub(super) tool_choice: Option<BatchAnthropicToolChoice>,
    #[serde(default)]
    pub(super) thinking: Option<BatchAnthropicThinkingConfig>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum BatchAnthropicBlockOut {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "thinking")]
    Thinking { thinking: String, signature: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

#[derive(Debug, Serialize)]
pub(super) struct BatchAnthropicUsage {
    pub(super) input_tokens: usize,
    pub(super) cache_creation_input_tokens: usize,
    pub(super) cache_read_input_tokens: usize,
    pub(super) output_tokens: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchAnthropicResp {
    pub(super) id: String,
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) role: &'static str,
    pub(super) model: String,
    pub(super) content: Vec<BatchAnthropicBlockOut>,
    pub(super) stop_reason: &'static str,
    pub(super) stop_sequence: Option<String>,
    pub(super) usage: BatchAnthropicUsage,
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

fn collect_nested_block(
    block: BatchAnthropicContentBlockIn,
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
                && let Ok(block) =
                    serde_json::from_value::<BatchAnthropicContentBlockIn>(obj_val.clone())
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
    msg: BatchAnthropicMessageIn,
    out_messages: &mut Vec<StructuredChatMessage>,
    media_out: &mut Vec<MediaAttachment>,
) {
    let role = msg.role;
    match msg.content {
        BatchAnthropicMessageContentIn::Text(s) => {
            out_messages.push(StructuredChatMessage {
                role,
                content: s,
                ..Default::default()
            });
        }
        BatchAnthropicMessageContentIn::Blocks(blocks) => {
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

pub(super) fn compute_thinking_signature(thinking: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hasher = Sha256::new();
    hasher.update(b"prism-thinking-v1:");
    hasher.update(thinking.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(super) fn tools_to_openai_json(tools: &[BatchAnthropicToolDef]) -> Vec<serde_json::Value> {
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

pub(super) fn map_stop_reason(
    finish_reason: &str,
    has_tool_use: bool,
    hit_stop_seq: bool,
) -> &'static str {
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
