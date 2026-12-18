//! Anthropic Messages API response & Server-Sent Events (SSE) serialization helpers.

use serde::Serialize;
use sha2::{Digest, Sha256};

use prism_engine::frontend::ParsedStreamDelta;

use crate::app::dispatch::next_scoped_id;

/// Computes a deterministic SHA-256 hex signature for Anthropic thinking blocks.
#[must_use]
pub(crate) fn compute_thinking_signature(thinking: &str) -> String {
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

/// Computes semantically consistent Anthropic usage breakdown (`input + cache_creation + cache_read == prompt_tokens`).
#[must_use]
pub(crate) fn build_anthropic_usage(
    prompt_tokens: usize,
    output_tokens: usize,
    radix_hit_tokens: usize,
    cache_reusable: bool,
    has_cache_control: bool,
) -> AnthropicUsage {
    if !cache_reusable {
        return AnthropicUsage {
            input_tokens: prompt_tokens,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            output_tokens,
        };
    }
    let cache_read_input_tokens = radix_hit_tokens.min(prompt_tokens);
    let cache_creation_input_tokens = if has_cache_control {
        prompt_tokens.saturating_sub(cache_read_input_tokens)
    } else {
        0
    };
    let input_tokens = prompt_tokens
        .saturating_sub(cache_read_input_tokens)
        .saturating_sub(cache_creation_input_tokens);
    AnthropicUsage {
        input_tokens,
        cache_creation_input_tokens,
        cache_read_input_tokens,
        output_tokens,
    }
}

#[derive(Debug, Serialize, utoipa::ToSchema)]
#[serde(tag = "type")]
pub(crate) enum AnthropicContentBlockOut {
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

#[derive(Debug, Clone, Copy, Serialize, utoipa::ToSchema)]
pub(crate) struct AnthropicUsage {
    pub(crate) input_tokens: usize,
    pub(crate) cache_creation_input_tokens: usize,
    pub(crate) cache_read_input_tokens: usize,
    pub(crate) output_tokens: usize,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum SseEvent<'a> {
    #[serde(rename = "message_start")]
    MessageStart { message: SseMessageHeader<'a> },
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        index: usize,
        content_block: AnthropicContentBlockOut,
    },
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta { index: usize, delta: SseDelta },
    #[serde(rename = "content_block_stop")]
    ContentBlockStop { index: usize },
    #[serde(rename = "message_delta")]
    MessageDelta {
        delta: SseStopDelta,
        usage: SseOutputUsage,
    },
    #[serde(rename = "message_stop")]
    MessageStop,
    #[serde(rename = "error")]
    Error { error: SseErrorBody<'a> },
}

#[derive(Debug, Serialize)]
struct SseErrorBody<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    message: &'a str,
}

impl SseEvent<'_> {
    const fn event_name(&self) -> &'static str {
        match self {
            Self::MessageStart { .. } => "message_start",
            Self::ContentBlockStart { .. } => "content_block_start",
            Self::ContentBlockDelta { .. } => "content_block_delta",
            Self::ContentBlockStop { .. } => "content_block_stop",
            Self::MessageDelta { .. } => "message_delta",
            Self::MessageStop => "message_stop",
            Self::Error { .. } => "error",
        }
    }
}

#[derive(Debug, Serialize)]
struct SseMessageHeader<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: &'a str,
    content: Vec<AnthropicContentBlockOut>,
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum SseDelta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature { signature: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
}

#[derive(Debug, Serialize)]
struct SseStopDelta {
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

#[derive(Debug, Serialize)]
struct SseOutputUsage {
    input_tokens: usize,
    cache_creation_input_tokens: usize,
    cache_read_input_tokens: usize,
    output_tokens: usize,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
}

pub(super) struct AnthropicSseEmitter<F> {
    msg_id: String,
    model: String,
    next_index: usize,
    active: Option<(usize, ActiveBlockKind)>,
    thinking_buf: String,
    has_tool_use: bool,
    emit: F,
}

impl<F: FnMut(&str, String) -> bool> AnthropicSseEmitter<F> {
    pub(super) fn new(msg_id: String, model: String, emit: F) -> Self {
        Self {
            msg_id,
            model,
            next_index: 0,
            active: None,
            thinking_buf: String::new(),
            has_tool_use: false,
            emit,
        }
    }

    fn send(&mut self, event: &SseEvent<'_>) -> bool {
        let Ok(payload) = serde_json::to_string(event) else {
            return false;
        };
        (self.emit)(event.event_name(), payload)
    }

    pub(super) fn emit_message_start(&mut self, input_tokens: usize) -> bool {
        let ev = SseEvent::MessageStart {
            message: SseMessageHeader {
                id: &self.msg_id,
                kind: "message",
                role: "assistant",
                model: &self.model,
                content: Vec::new(),
                stop_reason: None,
                stop_sequence: None,
                usage: AnthropicUsage {
                    input_tokens,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                    output_tokens: 0,
                },
            },
        };
        let ev_name = ev.event_name();
        let Ok(payload) = serde_json::to_string(&ev) else {
            return false;
        };
        (self.emit)(ev_name, payload)
    }

    fn close_active(&mut self) -> bool {
        if let Some((index, kind)) = self.active.take() {
            if kind == ActiveBlockKind::Thinking {
                let sig = compute_thinking_signature(&self.thinking_buf);
                self.thinking_buf.clear();
                if !self.send(&SseEvent::ContentBlockDelta {
                    index,
                    delta: SseDelta::Signature { signature: sig },
                }) {
                    return false;
                }
            }
            return self.send(&SseEvent::ContentBlockStop { index });
        }
        true
    }

    fn ensure_block(&mut self, kind: ActiveBlockKind) -> Option<usize> {
        if let Some((idx, cur)) = self.active {
            if cur == kind {
                return Some(idx);
            }
            if !self.close_active() {
                return None;
            }
        }
        let index = self.next_index;
        self.next_index += 1;
        let content_block = match kind {
            ActiveBlockKind::Thinking => AnthropicContentBlockOut::Thinking {
                thinking: String::new(),
                signature: String::new(),
            },
            ActiveBlockKind::Text => AnthropicContentBlockOut::Text {
                text: String::new(),
            },
        };
        if !self.send(&SseEvent::ContentBlockStart {
            index,
            content_block,
        }) {
            return None;
        }
        self.active = Some((index, kind));
        Some(index)
    }

    pub(super) fn emit_delta(&mut self, delta: ParsedStreamDelta) -> bool {
        if !delta.reasoning_content.is_empty() {
            let Some(index) = self.ensure_block(ActiveBlockKind::Thinking) else {
                return false;
            };
            self.thinking_buf.push_str(&delta.reasoning_content);
            if !self.send(&SseEvent::ContentBlockDelta {
                index,
                delta: SseDelta::Thinking {
                    thinking: delta.reasoning_content,
                },
            }) {
                return false;
            }
        }
        if !delta.content.is_empty() {
            let Some(index) = self.ensure_block(ActiveBlockKind::Text) else {
                return false;
            };
            if !self.send(&SseEvent::ContentBlockDelta {
                index,
                delta: SseDelta::Text {
                    text: delta.content,
                },
            }) {
                return false;
            }
        }
        if !delta.tool_calls.is_empty() {
            if !self.close_active() {
                return false;
            }
            self.has_tool_use = true;
            for tc in delta.tool_calls {
                let index = self.next_index;
                self.next_index += 1;
                let id = next_scoped_id("toolu", '_').1;
                if !self.send(&SseEvent::ContentBlockStart {
                    index,
                    content_block: AnthropicContentBlockOut::ToolUse {
                        id,
                        name: tc.function.name,
                        input: serde_json::Value::Object(serde_json::Map::new()),
                    },
                }) {
                    return false;
                }
                if !self.send(&SseEvent::ContentBlockDelta {
                    index,
                    delta: SseDelta::InputJson {
                        partial_json: tc.function.arguments,
                    },
                }) {
                    return false;
                }
                if !self.send(&SseEvent::ContentBlockStop { index }) {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn emit_finish(
        &mut self,
        finish_reason: &str,
        usage: AnthropicUsage,
        hit_stop_seq: bool,
        stop_sequence: Option<String>,
    ) {
        if self.next_index == 0 {
            let _ = self.ensure_block(ActiveBlockKind::Text);
        }
        let _ = self.close_active();
        let _ = self.send(&SseEvent::MessageDelta {
            delta: SseStopDelta {
                stop_reason: map_stop_reason(finish_reason, self.has_tool_use, hit_stop_seq),
                stop_sequence: if self.has_tool_use {
                    None
                } else {
                    stop_sequence
                },
            },
            usage: SseOutputUsage {
                input_tokens: usage.input_tokens,
                cache_creation_input_tokens: usage.cache_creation_input_tokens,
                cache_read_input_tokens: usage.cache_read_input_tokens,
                output_tokens: usage.output_tokens,
            },
        });
        let _ = self.send(&SseEvent::MessageStop);
    }

    pub(super) fn emit_error(&mut self, kind: &str, message: &str) {
        let _ = self.send(&SseEvent::Error {
            error: SseErrorBody { kind, message },
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use prism_engine::frontend::StreamingDeltaParser;

    #[test]
    fn sse_emitter_streams_thinking_text_tool_use_and_stop_sequence()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut events: Vec<(String, serde_json::Value)> = Vec::new();
        let mut emitter =
            AnthropicSseEmitter::new("msg_1".to_owned(), "qwen3".to_owned(), |ev, data| {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&data) {
                    events.push((ev.to_owned(), v));
                }
                true
            });
        assert!(emitter.emit_message_start(17));

        let mut parser = StreamingDeltaParser::new(vec!["STOP_NOW".to_owned()]);
        let cancel = Arc::new(AtomicBool::new(false));
        for piece in [
            "<think>plan",
            "</think>hi ",
            "<tool_call>{\"name\":\"ping\",\"arguments\":{\"n\":1}}</tool_call>",
            "tailSTOP_NOWignored",
        ] {
            let delta = parser.push(piece);
            let hit = delta.hit_stop;
            assert!(emitter.emit_delta(delta));
            if hit {
                cancel.store(true, Ordering::Release);
            }
        }
        let tail = parser.finish();
        assert!(emitter.emit_delta(tail));
        emitter.emit_finish(
            "stop",
            AnthropicUsage {
                input_tokens: 17,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens: 4,
            },
            parser.is_stopped(),
            parser.matched_stop_sequence().map(str::to_owned),
        );

        assert!(cancel.load(Ordering::Acquire));
        assert!(events.iter().any(|(e, v)| {
            e == "message_start" && v["message"]["usage"]["input_tokens"] == 17
        }));
        assert!(events.iter().any(|(e, v)| {
            e == "content_block_delta" && v["delta"]["type"] == "thinking_delta"
        }));
        assert!(events.iter().any(|(e, v)| {
            e == "content_block_delta"
                && v["delta"]["type"] == "signature_delta"
                && v["delta"]["signature"].as_str().is_some_and(|s| s.len() == 64)
        }));
        assert!(events.iter().any(|(e, v)| {
            e == "content_block_delta" && v["delta"]["type"] == "text_delta"
        }));
        assert!(events.iter().any(|(e, v)| {
            e == "content_block_start" && v["content_block"]["type"] == "tool_use"
        }));
        assert!(events.iter().any(|(e, v)| {
            e == "content_block_delta" && v["delta"]["type"] == "input_json_delta"
        }));
        assert_eq!(events.last().map(|(e, _)| e.as_str()), Some("message_stop"));

        // Separate run without tool_use verifying stop_reason == "stop_sequence" & stop_sequence
        let mut stop_events: Vec<(String, serde_json::Value)> = Vec::new();
        let mut stop_em =
            AnthropicSseEmitter::new("msg_2".to_owned(), "qwen3".to_owned(), |ev, data| {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&data) {
                    stop_events.push((ev.to_owned(), v));
                }
                true
            });
        let mut p2 = StreamingDeltaParser::new(vec!["HALT".to_owned()]);
        assert!(stop_em.emit_message_start(9));
        assert!(stop_em.emit_delta(p2.push("abcHALTdef")));
        assert!(stop_em.emit_delta(p2.finish()));
        stop_em.emit_finish(
            "stop",
            AnthropicUsage {
                input_tokens: 9,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens: 2,
            },
            p2.is_stopped(),
            p2.matched_stop_sequence().map(str::to_owned),
        );
        stop_em.emit_error("api_error", "boom");
        drop(stop_em);
        assert!(stop_events.iter().any(|(e, v)| {
            e == "message_delta"
                && v["delta"]["stop_reason"] == "stop_sequence"
                && v["delta"]["stop_sequence"] == "HALT"
        }));
        assert!(stop_events.iter().any(|(e, v)| {
            e == "error" && v["error"]["type"] == "api_error" && v["error"]["message"] == "boom"
        }));
        Ok(())
    }
}
