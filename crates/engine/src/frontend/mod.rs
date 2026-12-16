//! L1 Frontend Processing:
//! - Official `minijinja` HuggingFace `chat_template` renderer (with `<think>` auto-toggle)
//! - UTF-8 character-level streaming holdback parser (`<think>`, `<tool_call>`, `stop` sequences)
//! - Official `llguidance` JSON Schema grammar validation & delayed activation helper
//! - Bounded waiting queue guard (`429 Too Many Requests` backpressure)

mod tool_grammar;

pub use tool_grammar::ToolChoiceConstraint;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use llguidance::api::TopLevelGrammar;
use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, Error as MiniJinjaError, ErrorKind as MiniJinjaErrorKind, Value};
use serde::{Deserialize, Serialize};

use crate::error::InferError;
use crate::runtime::tokenizer::ChatMessageInput;

/// OpenAI `response_format` subset supported by L1.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormatDto {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaSpecDto>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaSpecDto {
    #[serde(default)]
    pub name: String,
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

/// Validated `llguidance` grammar handle with `<think>` two-phase delayed activation state.
#[derive(Debug, Clone)]
pub struct StructuredGrammarPlan {
    pub grammar: TopLevelGrammar,
    /// When `true`, mask activation waits until `</think>` is emitted.
    pub delay_until_think_close: bool,
    pub auto_disable_thinking: bool,
}

impl StructuredGrammarPlan {
    /// Validates `response_format` at L1 ingress (Fail-Fast `400 Bad Request` on invalid schema)
    /// and resolves `<think>` interaction policy per `docs/infer/01-gateway-and-contracts.md`.
    pub fn from_request(
        response_format: Option<&ResponseFormatDto>,
        explicit_thinking: Option<bool>,
    ) -> Result<Option<Self>, InferError> {
        let Some(rf) = response_format else {
            return Ok(None);
        };
        let mut schema_value = match rf.kind.as_str() {
            "text" => return Ok(None),
            "json_object" => {
                let mut obj = serde_json::Map::new();
                obj.insert(
                    "type".to_owned(),
                    serde_json::Value::String("object".to_owned()),
                );
                serde_json::Value::Object(obj)
            }
            "json_schema" => {
                let spec = rf.json_schema.as_ref().ok_or_else(|| {
                    InferError::InvalidRequest(
                        "response_format.type='json_schema' requires json_schema.schema".to_owned(),
                    )
                })?;
                if !spec.schema.is_object() {
                    return Err(InferError::InvalidRequest(
                        "response_format.json_schema.schema must be a JSON object".to_owned(),
                    ));
                }
                spec.schema.clone()
            }
            other => {
                return Err(InferError::InvalidRequest(format!(
                    "unsupported response_format.type '{other}'"
                )));
            }
        };

        // Disable unconstrained whitespace loops (`\n  \n  ...`) under greedy decoding unless
        // the caller explicitly configured `x-guidance`.
        if let Some(obj) = schema_value.as_object_mut()
            && !obj.contains_key("x-guidance")
        {
            let mut xg = serde_json::Map::new();
            xg.insert(
                "whitespace_flexible".to_owned(),
                serde_json::Value::Bool(false),
            );
            obj.insert("x-guidance".to_owned(), serde_json::Value::Object(xg));
        }

        let grammar = TopLevelGrammar::from_json_schema(schema_value);
        // Validate grammar serializes cleanly for llguidance runtime.
        serde_json::to_string(&grammar).map_err(|e| {
            InferError::InvalidRequest(format!("invalid llguidance json_schema: {e}"))
        })?;

        let delay_until_think_close = matches!(explicit_thinking, Some(true));
        let auto_disable_thinking = !delay_until_think_close;
        Ok(Some(Self {
            grammar,
            delay_until_think_close,
            auto_disable_thinking,
        }))
    }
}

/// Official `minijinja` HuggingFace `chat_template` renderer.
#[derive(Debug, Clone)]
pub struct ChatTemplateRenderer {
    template: Option<String>,
    compiled: std::sync::OnceLock<Result<Environment<'static>, Arc<minijinja::Error>>>,
    bos_token: String,
    eos_token: String,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigPartial {
    #[serde(default)]
    chat_template: Option<ChatTemplateField>,
    #[serde(default)]
    bos_token: Option<TokenField>,
    #[serde(default)]
    eos_token: Option<TokenField>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ChatTemplateField {
    Single(String),
    Named(Vec<NamedChatTemplate>),
}

#[derive(Debug, Deserialize)]
struct NamedChatTemplate {
    name: String,
    template: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TokenField {
    Text(String),
    Object { content: String },
}

impl TokenField {
    fn into_string(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Object { content } => content,
        }
    }
}

impl ChatTemplateRenderer {
    pub fn from_model_dir(model_dir: &Path) -> Self {
        let mut template = std::fs::read_to_string(model_dir.join("chat_template.jinja"))
            .or_else(|_| {
                std::fs::read_to_string(model_dir.join("tokenizer-compat").join("chat_template.jinja"))
            })
            .ok();
        let mut bos_token = String::new();
        let mut eos_token = String::new();

        if let Ok(raw) = std::fs::read_to_string(model_dir.join("tokenizer_config.json"))
            && let Ok(cfg) = serde_json::from_str::<TokenizerConfigPartial>(&raw)
        {
            if template.is_none() {
                template = cfg.chat_template.and_then(|f| match f {
                    ChatTemplateField::Single(s) => Some(s),
                    ChatTemplateField::Named(list) => list
                        .iter()
                        .find(|t| t.name == "default")
                        .or_else(|| list.first())
                        .map(|t| t.template.clone()),
                });
            }
            if let Some(bos) = cfg.bos_token {
                bos_token = bos.into_string();
            }
            if let Some(eos) = cfg.eos_token {
                eos_token = eos.into_string();
            }
        }
        Self {
            template,
            compiled: std::sync::OnceLock::new(),
            bos_token,
            eos_token,
        }
    }

    pub fn from_template_str(template: &str) -> Self {
        Self {
            template: Some(template.to_owned()),
            compiled: std::sync::OnceLock::new(),
            bos_token: String::new(),
            eos_token: String::new(),
        }
    }

    /// Returns `true` when the model's `chat_template` natively references `tools`.
    #[must_use]
    pub fn supports_native_tools(&self) -> bool {
        self.template
            .as_deref()
            .is_some_and(|tpl| tpl.contains("tools"))
    }

    /// Renders chat messages using official `minijinja`, falling back to ChatML when absent.
    pub fn render(
        &self,
        messages: &[ChatMessageInput],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: Option<bool>,
    ) -> String {
        if let Some(tpl) = &self.template {
            match self.render_minijinja(tpl, messages, tools, enable_thinking) {
                Ok(mut rendered) => {
                    if enable_thinking == Some(false) {
                        if rendered.ends_with("<think>\n") {
                            rendered.push_str("</think>\n");
                        } else if rendered.ends_with("<think>") {
                            rendered.push_str("\n</think>\n");
                        }
                    }
                    return rendered;
                }
                Err(err) => {
                    tracing::debug!(error = %err, "minijinja chat_template render failed; using architectural fallback");
                    if tpl.contains("<|turn>model") {
                        return render_gemma4_fallback(
                            &self.bos_token,
                            messages,
                            enable_thinking,
                        );
                    }
                }
            }
        }
        render_chatml_fallback(messages, enable_thinking)
    }

    fn render_minijinja(
        &self,
        tpl: &str,
        messages: &[ChatMessageInput],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: Option<bool>,
    ) -> Result<String, Arc<minijinja::Error>> {
        // A one-off source must neither reuse nor replace the model's compiled template.
        let transient = std::sync::OnceLock::new();
        let compiled = if self.template.as_deref() == Some(tpl) {
            &self.compiled
        } else {
            &transient
        };
        let env = compiled.get_or_init(|| {
            let mut env = Environment::new();
            env.set_syntax(
                SyntaxConfig::builder()
                    .trim_blocks(true)
                    .lstrip_blocks(true)
                    .build()?,
            );
            minijinja_contrib::add_to_environment(&mut env);
            env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
            env.add_function("raise_exception", raise_exception);
            env.add_function("strftime_now", strftime_now);
            // HF generation blocks annotate training masks. For inference keep their
            // contents and exact whitespace controls, including assistant history.
            let source = tpl.replace("{%- generation -%}", "{%- if true -%}")
                .replace("{%- endgeneration -%}", "{%- endif -%}")
                .replace("{% generation %}", "{% if true %}")
                .replace("{% endgeneration %}", "{% endif %}");
            env.add_template_owned("chat", source)?;
            Ok(env)
        }).as_ref().map_err(Clone::clone)?;
        let tmpl = env.get_template("chat")?;

        let msg_values: Vec<Value> = messages
            .iter()
            .map(|m| {
                let mut map = BTreeMap::new();
                map.insert("role".to_owned(), Value::from(m.role.as_str()));
                map.insert("content".to_owned(), Value::from(m.content.as_str()));
                Value::from(map)
            })
            .collect();

        let mut ctx = BTreeMap::<String, Value>::new();
        ctx.insert("messages".to_owned(), Value::from(msg_values));
        ctx.insert("add_generation_prompt".to_owned(), Value::from(true));
        ctx.insert("bos_token".to_owned(), Value::from(self.bos_token.as_str()));
        ctx.insert("eos_token".to_owned(), Value::from(self.eos_token.as_str()));
        if let Some(t) = tools {
            let tool_vals: Vec<Value> = t.iter().map(json_to_minijinja_value).collect();
            ctx.insert("tools".to_owned(), Value::from(tool_vals));
        }
        if let Some(think) = enable_thinking {
            ctx.insert("enable_thinking".to_owned(), Value::from(think));
            if !think && tpl.contains("reasoning_effort") {
                ctx.insert("reasoning_effort".to_owned(), Value::from("low"));
            }
        }
        tmpl.render(Value::from(ctx)).map_err(Arc::new)
    }
}

fn raise_exception(msg: String) -> Result<String, MiniJinjaError> {
    Err(MiniJinjaError::new(
        MiniJinjaErrorKind::InvalidOperation,
        msg,
    ))
}

fn strftime_now(fmt: String) -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format_unix_utc(secs, &fmt)
}

fn format_unix_utc(unix_secs: u64, fmt: &str) -> String {
    const MONTHS_FULL: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ];
    const MONTHS_ABBR: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    // Howard Hinnant's civil-from-days algorithm (UTC).
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    let m_idx = (month.saturating_sub(1) as usize).min(11);

    let mut out = String::with_capacity(fmt.len() + 8);
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c == '%'
            && let Some(spec) = chars.next()
        {
            match spec {
                'Y' => out.push_str(&format!("{year:04}")),
                'm' => out.push_str(&format!("{month:02}")),
                'd' => out.push_str(&format!("{day:02}")),
                'H' => out.push_str(&format!("{hour:02}")),
                'M' => out.push_str(&format!("{min:02}")),
                'S' => out.push_str(&format!("{sec:02}")),
                'B' => out.push_str(MONTHS_FULL[m_idx]),
                'b' => out.push_str(MONTHS_ABBR[m_idx]),
                '%' => out.push('%'),
                other => {
                    out.push('%');
                    out.push(other);
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn json_to_minijinja_value(v: &serde_json::Value) -> Value {
    match v {
        serde_json::Value::Null => Value::from(()),
        serde_json::Value::Bool(b) => Value::from(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(u) = n.as_u64() {
                Value::from(u)
            } else {
                Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => Value::from(s.as_str()),
        serde_json::Value::Array(arr) => {
            let items: Vec<Value> = arr.iter().map(json_to_minijinja_value).collect();
            Value::from(items)
        }
        serde_json::Value::Object(obj) => {
            let mut map = BTreeMap::new();
            for (k, val) in obj {
                map.insert(k.clone(), json_to_minijinja_value(val));
            }
            Value::from(map)
        }
    }
}

fn render_gemma4_fallback(
    bos_token: &str,
    messages: &[ChatMessageInput],
    enable_thinking: Option<bool>,
) -> String {
    let mut out = String::new();
    if !bos_token.is_empty() {
        out.push_str(bos_token);
    } else {
        out.push_str("<bos>");
    }
    let mut sys_buf = String::new();
    for msg in messages {
        if msg.role == "system" {
            if !sys_buf.is_empty() {
                sys_buf.push('\n');
            }
            sys_buf.push_str(&msg.content);
            continue;
        }
        let role = if msg.role == "assistant" {
            "model"
        } else {
            msg.role.as_str()
        };
        out.push_str("<|turn>");
        out.push_str(role);
        out.push('\n');
        if role == "user" && !sys_buf.is_empty() {
            out.push_str(&sys_buf);
            out.push_str("\n\n");
            sys_buf.clear();
        }
        out.push_str(&msg.content);
        out.push_str("<turn|>\n");
    }
    out.push_str("<|turn>model\n");
    if !matches!(enable_thinking, Some(true)) {
        out.push_str("<|channel>thought\n<channel|>");
    }
    out
}

fn render_chatml_fallback(
    messages: &[ChatMessageInput],
    enable_thinking: Option<bool>,
) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if matches!(enable_thinking, Some(false)) {
        out.push_str("<think>\n\n</think>\n");
    }
    out
}

/// Parsed structured tool call emitted from `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    #[serde(skip_serializing, default)]
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ParsedToolFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolFunction {
    pub name: String,
    pub arguments: String,
}

/// Incremental output chunk emitted by `StreamingDeltaParser`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedStreamDelta {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub hit_stop: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Normal,
    Thinking { close_tag: &'static str },
    ToolCall { kind: ToolSyntaxKind },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolSyntaxKind {
    XmlTag,
    LlamaPythonTag,
    MistralJsonArray,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const GEMMA4_THINK_OPEN_NL: &str = "<|channel>thought\n";
const GEMMA4_THINK_OPEN: &str = "<|channel>thought";
const GEMMA4_THINK_CLOSE: &str = "<channel|>";
const HARMONY_THINK_OPEN: &str = "<|channel|>analysis<|message|>";
const HARMONY_THINK_CLOSE: &str = "<|end|><|start|>assistant<|channel|>final<|message|>";
const HARMONY_FINAL_OPEN: &str = "<|channel|>final<|message|>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const LLAMA_PYTHON_TAG: &str = "<|python_tag|>";
const LLAMA_EOM_CLOSE: &str = "<|eom_id|>";
const MISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS]";

const NORMAL_HOLD_TAGS: [&str; 8] = [
    THINK_OPEN,
    GEMMA4_THINK_OPEN_NL,
    GEMMA4_THINK_OPEN,
    HARMONY_THINK_OPEN,
    HARMONY_FINAL_OPEN,
    TOOL_OPEN,
    LLAMA_PYTHON_TAG,
    MISTRAL_TOOL_CALLS,
];

/// Multi-family UTF-8 character-level streaming holdback parser for reasoning
/// (`<think>...</think>`, Gemma-4 `<|channel>thought...<channel|>`) and tool calls
/// (`<tool_call>...</tool_call>`, Llama `<|python_tag|>`, Mistral `[TOOL_CALLS]`), plus `stop` sequences.
pub struct StreamingDeltaParser {
    mode: ParserMode,
    buf: String,
    tool_buf: String,
    stop_sequences: Vec<String>,
    matched_stop: Option<String>,
    tool_call_seq: usize,
    thinking_closed: bool,
    stopped: bool,
}

impl StreamingDeltaParser {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            mode: ParserMode::Normal,
            buf: String::new(),
            tool_buf: String::new(),
            stop_sequences: filtered,
            matched_stop: None,
            tool_call_seq: 0,
            thinking_closed: false,
            stopped: false,
        }
    }

    /// Some templates put the opening marker in the prompt, before the first generated token.
    pub fn for_prompt(stop_sequences: Vec<String>, prompt: &str) -> Self {
        let mut parser = Self::new(stop_sequences);
        let suffix = prompt.trim_end();
        if suffix.ends_with(THINK_OPEN) {
            parser.mode = ParserMode::Thinking { close_tag: THINK_CLOSE };
        } else if suffix.ends_with(GEMMA4_THINK_OPEN) {
            parser.mode = ParserMode::Thinking { close_tag: GEMMA4_THINK_CLOSE };
        }
        parser
    }

    pub const fn thinking_closed(&self) -> bool {
        self.thinking_closed
    }

    pub const fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn matched_stop_sequence(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Feeds an incremental decoded UTF-8 piece and emits safe, non-prefix deltas.
    pub fn push(&mut self, piece: &str) -> ParsedStreamDelta {
        let mut out = ParsedStreamDelta::default();
        if self.stopped || piece.is_empty() {
            out.hit_stop = self.stopped;
            return out;
        }
        self.buf.push_str(piece);
        self.drain(&mut out, false);
        out
    }

    /// Flushes remaining buffered text at EOS (emits any unmatched partial prefixes).
    pub fn finish(&mut self) -> ParsedStreamDelta {
        let mut out = ParsedStreamDelta::default();
        if self.stopped {
            out.hit_stop = true;
            return out;
        }
        self.drain(&mut out, true);
        if !self.tool_buf.is_empty() {
            let kind = match self.mode {
                ParserMode::ToolCall { kind } => kind,
                _ => ToolSyntaxKind::XmlTag,
            };
            let before_calls = out.tool_calls.len();
            self.finalize_tool_call(kind, &mut out);
            self.mode = ParserMode::Normal;
            if out.tool_calls.len() == before_calls {
                tracing::warn!("unclosed tool call degraded to plain content");
            }
        }
        out
    }

    fn drain(&mut self, out: &mut ParsedStreamDelta, flush: bool) {
        loop {
            if self.buf.is_empty() {
                break;
            }
            // 1. Check stop sequences first in Normal/Thinking mode.
            if !matches!(self.mode, ParserMode::ToolCall { .. })
                && let Some((pos, len)) = find_earliest_match(&self.buf, &self.stop_sequences)
            {
                let before = self.buf[..pos].to_owned();
                let matched = self.buf[pos..pos + len].to_owned();
                self.emit_segment(&before, out);
                self.buf.clear();
                self.stopped = true;
                self.matched_stop = Some(matched);
                out.hit_stop = true;
                break;
            }

            // 2. Check active control tags for current mode.
            match self.mode {
                ParserMode::Normal => {
                    if let Some((pos, tag_len, next_mode)) = find_earliest_open_tag(&self.buf, flush) {
                        let before = self.buf[..pos].to_owned();
                        out.content.push_str(&before);
                        self.buf.drain(..pos + tag_len);
                        self.mode = next_mode;
                        continue;
                    }
                }
                ParserMode::Thinking { close_tag } => {
                    if let Some(pos) = self.buf.find(close_tag) {
                        let before = self.buf[..pos].to_owned();
                        out.reasoning_content.push_str(&before);
                        self.buf.drain(..pos + close_tag.len());
                        self.mode = ParserMode::Normal;
                        self.thinking_closed = true;
                        continue;
                    }
                }
                ParserMode::ToolCall { kind } => match kind {
                    ToolSyntaxKind::XmlTag => {
                        if let Some(pos) = self.buf.find(TOOL_CLOSE) {
                            self.tool_buf.push_str(&self.buf[..pos]);
                            self.buf.drain(..pos + TOOL_CLOSE.len());
                            self.finalize_tool_call(kind, out);
                            self.mode = ParserMode::Normal;
                            continue;
                        }
                        if let Some(pos) = self.buf.find(TOOL_OPEN) {
                            self.tool_buf.push_str(&self.buf[..pos]);
                            self.buf.drain(..pos + TOOL_OPEN.len());
                            self.finalize_tool_call(kind, out);
                            continue;
                        }
                    }
                    ToolSyntaxKind::LlamaPythonTag => {
                        let close_match = self
                            .buf
                            .find(LLAMA_EOM_CLOSE)
                            .map(|p| (p, LLAMA_EOM_CLOSE.len()))
                            .or_else(|| self.buf.find(TOOL_CLOSE).map(|p| (p, TOOL_CLOSE.len())));
                        if let Some((pos, clen)) = close_match {
                            self.tool_buf.push_str(&self.buf[..pos]);
                            self.buf.drain(..pos + clen);
                            self.finalize_tool_call(kind, out);
                            self.mode = ParserMode::Normal;
                            continue;
                        }
                    }
                    ToolSyntaxKind::MistralJsonArray => {
                        let combined = format!("{}{}", self.tool_buf, self.buf);
                        let trimmed = combined.trim_start();
                        if !trimmed.is_empty() && !trimmed.starts_with('[') {
                            out.content.push_str(MISTRAL_TOOL_CALLS);
                            self.tool_buf.clear();
                            self.buf = combined;
                            self.mode = ParserMode::Normal;
                            continue;
                        }
                        if let Some(end_byte) = find_complete_json_array_end(&combined) {
                            let already = self.tool_buf.len();
                            if end_byte >= already {
                                let take_from_buf = end_byte - already;
                                self.tool_buf.push_str(&self.buf[..take_from_buf]);
                                self.buf.drain(..take_from_buf);
                                self.finalize_tool_call(kind, out);
                                self.mode = ParserMode::Normal;
                                continue;
                            }
                        }
                    }
                },
            }

            // 3. Emit safe prefix while holding back any trailing partial tag / stop prefix.
            let holdback_bytes = if flush {
                0
            } else {
                self.compute_holdback_bytes()
            };
            let emit_len = self.buf.len().saturating_sub(holdback_bytes);
            if emit_len == 0 {
                break;
            }
            let mut safe_len = emit_len;
            while safe_len > 0 && !self.buf.is_char_boundary(safe_len) {
                safe_len -= 1;
            }
            if safe_len == 0 {
                break;
            }
            let chunk: String = self.buf.drain(..safe_len).collect();
            self.emit_segment(&chunk, out);
            if flush {
                break;
            }
        }
    }

    fn emit_segment(&mut self, text: &str, out: &mut ParsedStreamDelta) {
        if text.is_empty() {
            return;
        }
        match self.mode {
            ParserMode::Normal => out.content.push_str(text),
            ParserMode::Thinking { .. } => out.reasoning_content.push_str(text),
            ParserMode::ToolCall { .. } => self.tool_buf.push_str(text),
        }
    }

    fn compute_holdback_bytes(&self) -> usize {
        let mut max_keep = 0usize;
        match self.mode {
            ParserMode::Normal => {
                for tag in NORMAL_HOLD_TAGS {
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, tag));
                }
                for s in &self.stop_sequences {
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, s));
                }
            }
            ParserMode::Thinking { close_tag } => {
                max_keep = max_keep.max(longest_suffix_prefix(&self.buf, close_tag));
                for s in &self.stop_sequences {
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, s));
                }
            }
            ParserMode::ToolCall { kind } => match kind {
                ToolSyntaxKind::XmlTag => {
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, TOOL_CLOSE));
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, TOOL_OPEN));
                }
                ToolSyntaxKind::LlamaPythonTag => {
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, LLAMA_EOM_CLOSE));
                    max_keep = max_keep.max(longest_suffix_prefix(&self.buf, TOOL_CLOSE));
                }
                ToolSyntaxKind::MistralJsonArray => {
                    max_keep = self.buf.len();
                }
            },
        }
        max_keep
    }

    fn finalize_tool_call(&mut self, kind: ToolSyntaxKind, out: &mut ParsedStreamDelta) {
        let raw = self.tool_buf.trim().to_owned();
        self.tool_buf.clear();
        #[derive(Deserialize)]
        struct RawToolPayload {
            name: String,
            #[serde(default, alias = "parameters")]
            arguments: serde_json::Value,
        }

        if kind == ToolSyntaxKind::MistralJsonArray
            && let Ok(list) = serde_json::from_str::<Vec<RawToolPayload>>(&raw)
            && !list.is_empty()
            && list.iter().all(|item| !item.name.is_empty())
        {
            for item in list {
                self.push_parsed_tool(item.name, item.arguments, out);
            }
            return;
        }

        match serde_json::from_str::<RawToolPayload>(&raw) {
            Ok(parsed) if !parsed.name.is_empty() => {
                self.push_parsed_tool(parsed.name, parsed.arguments, out);
            }
            _ => {
                // Malformed payload inside tool tag: degrade gracefully to content (never 500).
                tracing::warn!("malformed tool call payload degraded to plain content");
                match kind {
                    ToolSyntaxKind::XmlTag => {
                        out.content.push_str(TOOL_OPEN);
                        out.content.push_str(&raw);
                        out.content.push_str(TOOL_CLOSE);
                    }
                    ToolSyntaxKind::LlamaPythonTag => {
                        out.content.push_str(LLAMA_PYTHON_TAG);
                        out.content.push_str(&raw);
                    }
                    ToolSyntaxKind::MistralJsonArray => {
                        out.content.push_str(MISTRAL_TOOL_CALLS);
                        out.content.push_str(&raw);
                    }
                }
            }
        }
    }

    fn push_parsed_tool(
        &mut self,
        name: String,
        arguments_val: serde_json::Value,
        out: &mut ParsedStreamDelta,
    ) {
        self.tool_call_seq += 1;
        let index = self.tool_call_seq - 1;
        let arguments = match arguments_val {
            serde_json::Value::String(s) => s,
            serde_json::Value::Null => "{}".to_owned(),
            other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_owned()),
        };
        out.tool_calls.push(ParsedToolCall {
            index,
            id: format!("call_{}", self.tool_call_seq),
            kind: "function",
            function: ParsedToolFunction { name, arguments },
        });
    }
}

fn find_earliest_open_tag(buf: &str, flush: bool) -> Option<(usize, usize, ParserMode)> {
    let mut best: Option<(usize, usize, ParserMode)> = None;
    let mut consider = |pos: usize, len: usize, mode: ParserMode| {
        if best.is_none_or(|(bp, bl, _)| pos < bp || (pos == bp && len > bl)) {
            best = Some((pos, len, mode));
        }
    };

    if let Some(p) = buf.find(THINK_OPEN) {
        consider(
            p,
            THINK_OPEN.len(),
            ParserMode::Thinking {
                close_tag: THINK_CLOSE,
            },
        );
    }
    if let Some(p) = buf.find(HARMONY_THINK_OPEN) {
        consider(
            p,
            HARMONY_THINK_OPEN.len(),
            ParserMode::Thinking {
                close_tag: HARMONY_THINK_CLOSE,
            },
        );
    }
    if let Some(p) = buf.find(HARMONY_FINAL_OPEN) {
        consider(p, HARMONY_FINAL_OPEN.len(), ParserMode::Normal);
    }
    if let Some(p) = buf.find(GEMMA4_THINK_OPEN_NL) {
        consider(
            p,
            GEMMA4_THINK_OPEN_NL.len(),
            ParserMode::Thinking {
                close_tag: GEMMA4_THINK_CLOSE,
            },
        );
    } else if let Some(p) = buf.find(GEMMA4_THINK_OPEN) {
        // Wait for optional `\n` right after `<|channel>thought` unless another char already arrived or flushing.
        if flush || p + GEMMA4_THINK_OPEN.len() < buf.len() {
            consider(
                p,
                GEMMA4_THINK_OPEN.len(),
                ParserMode::Thinking {
                    close_tag: GEMMA4_THINK_CLOSE,
                },
            );
        }
    }
    if let Some(p) = buf.find(TOOL_OPEN) {
        consider(
            p,
            TOOL_OPEN.len(),
            ParserMode::ToolCall {
                kind: ToolSyntaxKind::XmlTag,
            },
        );
    }
    if let Some(p) = buf.find(LLAMA_PYTHON_TAG) {
        consider(
            p,
            LLAMA_PYTHON_TAG.len(),
            ParserMode::ToolCall {
                kind: ToolSyntaxKind::LlamaPythonTag,
            },
        );
    }
    if let Some(p) = buf.find(MISTRAL_TOOL_CALLS) {
        consider(
            p,
            MISTRAL_TOOL_CALLS.len(),
            ParserMode::ToolCall {
                kind: ToolSyntaxKind::MistralJsonArray,
            },
        );
    }
    best
}

fn find_complete_json_array_end(s: &str) -> Option<usize> {
    let trimmed_offset = s.len() - s.trim_start().len();
    let rest = &s[trimmed_offset..];
    if !rest.starts_with('[') {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, ch) in rest.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(trimmed_offset + i + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

fn find_earliest_match(haystack: &str, needles: &[String]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for needle in needles {
        if let Some(pos) = haystack.find(needle.as_str()) {
            let cand = (pos, needle.len());
            if best.is_none_or(|b| cand.0 < b.0) {
                best = Some(cand);
            }
        }
    }
    best
}

/// Returns the byte length of the longest proper prefix of `needle` that is a suffix of `buf`.
fn longest_suffix_prefix(buf: &str, needle: &str) -> usize {
    let max_len = buf.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = buf.len() - len;
        if buf.is_char_boundary(start)
            && needle.is_char_boundary(len)
            && buf[start..] == needle[..len]
        {
            return len;
        }
    }
    0
}

/// Bounded waiting queue counter enforcing `max_waiting_requests` (`429 Too Many Requests`).
#[derive(Debug, Clone)]
pub struct BoundedWaitQueue {
    waiting: Arc<AtomicUsize>,
    max_waiting: usize,
}

pub struct WaitQueueGuard {
    waiting: Arc<AtomicUsize>,
}

impl Drop for WaitQueueGuard {
    fn drop(&mut self) {
        self.waiting.fetch_sub(1, Ordering::AcqRel);
    }
}

impl BoundedWaitQueue {
    pub fn new(max_waiting: usize) -> Self {
        Self {
            waiting: Arc::new(AtomicUsize::new(0)),
            max_waiting: max_waiting.max(1),
        }
    }

    pub fn try_enter(&self) -> Result<WaitQueueGuard, InferError> {
        let prev = self.waiting.fetch_add(1, Ordering::AcqRel);
        if prev >= self.max_waiting {
            self.waiting.fetch_sub(1, Ordering::AcqRel);
            return Err(InferError::TooManyRequests(format!(
                "waiting queue full ({}/{})",
                prev, self.max_waiting
            )));
        }
        Ok(WaitQueueGuard {
            waiting: Arc::clone(&self.waiting),
        })
    }

    pub fn current_waiting(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BoundedWaitQueue, ChatTemplateRenderer, JsonSchemaSpecDto, ResponseFormatDto,
        StreamingDeltaParser, StructuredGrammarPlan,
    };
    use crate::runtime::tokenizer::ChatMessageInput;

    #[test]
    fn minijinja_renders_hf_chat_template_with_thinking_toggle() {
        let tpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n{% endif %}{% endif %}";
        let renderer = ChatTemplateRenderer::from_template_str(tpl);
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hi".to_owned(),
        }];
        let rendered = renderer.render(&msgs, None, Some(false));
        assert!(rendered.contains("<|im_start|>user\nhi<|im_end|>"));
        assert!(rendered.ends_with("<think>\n\n</think>\n"));
    }

    #[test]
    fn minijinja_renders_gemma4_pycompat_constructs_without_fallback() {
        let tpl = concat!(
            "{{ bos_token }}",
            "{%- if tools is defined and tools -%}",
            "<|turn>system\n",
            "{%- for tool in tools -%}",
            "{%- set fn = tool.get('function', tool) -%}",
            "<|tool>declaration:{{ fn.name }}",
            "{%- set params = fn.get('parameters', {}) -%}",
            "{%- if params is mapping and params.get('properties') is mapping -%}",
            "{{ '{' }}",
            "{%- for k, v in params.properties | dictsort -%}",
            "{{ k }}:{{ v.get('type', 'any').upper() }}",
            "{%- if not loop.last -%},{%- endif -%}",
            "{%- endfor -%}",
            "{{ '}' }}",
            "{%- endif -%}",
            "<tool|>",
            "{%- endfor -%}",
            "<turn|>\n",
            "{%- endif -%}",
            "{%- for m in messages -%}",
            "{%- set role = 'model' if m.get('role') == 'assistant' else m.role -%}",
            "<|turn>{{ role }}\n",
            "{% if m.content is string -%}",
            "{{ m.content.strip() }}",
            "{%- elif m.content is sequence or m.content is iterable -%}",
            "{%- for part in m.content -%}{{ part }}{%- endfor -%}",
            "{%- else -%}",
            "{{ raise_exception('unsupported content type') }}",
            "{%- endif -%}",
            "<turn|>\n",
            "{% endfor -%}",
            "{%- if add_generation_prompt -%}",
            "<|turn>model\n",
            "{% if enable_thinking is defined and enable_thinking -%}",
            "<|channel>thought\n",
            "{%- else -%}",
            "<|channel>thought\n<channel|>",
            "{%- endif -%}",
            "{%- endif -%}",
        );
        let renderer = ChatTemplateRenderer::from_template_str(tpl);
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "  hello gemma4  ".to_owned(),
        }];
        let tool: serde_json::Value = serde_json::from_str(
            r#"{"type":"function","function":{"name":"lookup_weather","parameters":{"type":"object","properties":{"unit":{"type":"string"},"city":{"type":"string"}}}}}"#,
        )
        .unwrap_or_else(|e| panic!("parse tool json failed: {e}"));
        let direct = renderer
            .render_minijinja(tpl, &msgs, Some(std::slice::from_ref(&tool)), Some(false))
            .unwrap_or_else(|e| panic!("render_minijinja failed: {e:?}"));
        assert_eq!(
            renderer.render(&msgs, Some(std::slice::from_ref(&tool)), Some(false)),
            direct
        );
        let rendered = direct;
        assert!(
            rendered.contains("<|tool>declaration:lookup_weather{city:STRING,unit:STRING}<tool|>"),
            "expected native minijinja rendering with dictsort/.get()/.upper(), got: {rendered}"
        );
        assert!(
            rendered.contains("<|turn>user\nhello gemma4<turn|>"),
            "expected .strip() via pycompat, got: {rendered}"
        );
        assert!(rendered.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));

        // Verify direct render_minijinja also handles dict .items() cleanly.
        let items_tpl = "{% for k, v in tools[0].function.parameters.properties.items() | sort %}{{ k }}={{ v.get('type') }};{% endfor %}";
        let items_tool: serde_json::Value = serde_json::from_str(
            r#"{"function":{"parameters":{"properties":{"b":{"type":"integer"},"a":{"type":"string"}}}}}"#,
        )
        .unwrap_or_else(|e| panic!("parse items_tool json failed: {e}"));
        let items_rendered = renderer
            .render_minijinja(items_tpl, &msgs, Some(&[items_tool]), None)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(items_rendered, "a=string;b=integer;");
        assert_eq!(
            renderer.render(&msgs, Some(std::slice::from_ref(&tool)), Some(false)),
            rendered
        );
    }

    #[test]
    fn generation_mask_template_supports_reused_thinking_modes() {
        let renderer = ChatTemplateRenderer::from_template_str(
            "history {%- generation -%}turn{%- endgeneration -%}{% if enable_thinking %}on{% else %}off{% endif %}"
        );
        assert_eq!(renderer.render(&[], None, Some(false)), "historyturnoff");
        assert_eq!(renderer.render(&[], None, Some(true)), "historyturnon");
    }

    #[test]
    fn template_started_reasoning_stays_out_of_visible_text() {
        let mut parser = StreamingDeltaParser::for_prompt(Vec::new(), "assistant\n<think>\n");
        let delta = parser.push("analysis</think>42");
        let tail = parser.finish();
        assert_eq!(delta.reasoning_content + &tail.reasoning_content, "analysis");
        assert_eq!(delta.content + &tail.content, "42");
        assert!(parser.thinking_closed());
    }

    #[test]
    fn streaming_parser_splits_think_tool_call_and_stop_across_tokens() {
        let mut p = StreamingDeltaParser::new(vec!["STOP_HERE".to_owned()]);
        let d1 = p.push("<thi");
        assert!(d1.content.is_empty() && d1.reasoning_content.is_empty());
        let d2 = p.push("nk>思考中</thi");
        assert_eq!(d2.reasoning_content, "思考中");
        let d3 = p.push("nk>你好<tool_");
        assert!(p.thinking_closed());
        assert_eq!(d3.content, "你好");
        let d4 = p.push("call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>");
        assert_eq!(d4.tool_calls.len(), 1);
        assert_eq!(d4.tool_calls[0].function.name, "get_time");
        let d5 = p.push("尾声STOP_");
        assert_eq!(d5.content, "尾声");
        let d6 = p.push("HERE被截断");
        assert!(d6.hit_stop);
        assert_eq!(p.matched_stop_sequence(), Some("STOP_HERE"));
        assert!(d6.content.is_empty());

        // Gemma-4 <|channel>thought...<channel|> + Mistral [TOOL_CALLS] + Llama <|python_tag|>
        let mut p_g4 = StreamingDeltaParser::new(Vec::new());
        let g1 = p_g4.push("<|channel>thought\n深度推理<chan");
        assert_eq!(g1.reasoning_content, "深度推理");
        let g2 = p_g4.push("nel|>答案[TOOL_CALLS][{\"name\":\"search\",\"arguments\":{\"q\":\"prism\"}}]完成");
        assert_eq!(g2.content, "答案完成");
        assert_eq!(g2.tool_calls.len(), 1);
        assert_eq!(g2.tool_calls[0].function.name, "search");

        let mut p_llama = StreamingDeltaParser::new(Vec::new());
        let _ = p_llama.push("<|python_tag|>{\"name\":\"calc\",\"parameters\":{\"x\":7}}<|eom_id|>");
        let l_tail = p_llama.finish();
        assert!(l_tail.content.is_empty());
    }

    #[test]
    fn malformed_tool_call_degrades_gracefully_to_content() {
        let mut p = StreamingDeltaParser::new(Vec::new());
        let d = p.push("<tool_call>{bad json}</tool_call>");
        assert!(d.tool_calls.is_empty());
        assert_eq!(d.content, "<tool_call>{bad json}</tool_call>");
    }

    #[test]
    fn mistral_tool_calls_non_bracket_prose_degrades_immediately_without_buffering_until_eos() {
        let mut p = StreamingDeltaParser::new(Vec::new());
        let d1 = p.push("[TOOL_CALLS] ");
        assert!(d1.content.is_empty());
        let d2 = p.push("sorry, I cannot invoke tools right now.");
        assert!(d2.tool_calls.is_empty());
        assert_eq!(d2.content, "[TOOL_CALLS] sorry, I cannot invoke tools right now.");
        let d3 = p.push(" More prose.");
        assert_eq!(d3.content, " More prose.");
        let tail = p.finish();
        assert!(tail.content.is_empty());

        let mut p_multi = StreamingDeltaParser::new(Vec::new());
        let dm = p_multi.push(
            "[TOOL_CALLS][{\"name\":\"a\",\"arguments\":{}},{\"name\":\"b\",\"arguments\":{}}]",
        );
        assert_eq!(dm.tool_calls.len(), 2);
        assert_eq!(dm.tool_calls[0].index, 0);
        assert_eq!(dm.tool_calls[1].index, 1);
    }

    #[test]
    fn llguidance_plan_resolves_think_policy_and_rejects_bad_schema() {
        let mut schema = serde_json::Map::new();
        schema.insert("type".to_owned(), serde_json::Value::String("object".to_owned()));
        let rf = ResponseFormatDto {
            kind: "json_schema".to_owned(),
            json_schema: Some(JsonSchemaSpecDto {
                name: "reply".to_owned(),
                schema: serde_json::Value::Object(schema),
                strict: Some(true),
            }),
        };
        let plan_auto = StructuredGrammarPlan::from_request(Some(&rf), None)
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("expected plan"));
        assert!(plan_auto.auto_disable_thinking);
        assert!(!plan_auto.delay_until_think_close);

        let plan_think = StructuredGrammarPlan::from_request(Some(&rf), Some(true))
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("expected plan"));
        assert!(plan_think.delay_until_think_close);

        let bad_rf = ResponseFormatDto {
            kind: "json_schema".to_owned(),
            json_schema: None,
        };
        assert!(StructuredGrammarPlan::from_request(Some(&bad_rf), None).is_err());
    }

    #[test]
    fn bounded_wait_queue_rejects_overflow_and_releases_on_drop() {
        let q = BoundedWaitQueue::new(2);
        let g1 = q.try_enter().unwrap_or_else(|e| panic!("{e}"));
        let _g2 = q.try_enter().unwrap_or_else(|e| panic!("{e}"));
        assert!(q.try_enter().is_err());
        drop(g1);
        assert!(q.try_enter().is_ok());
    }

    #[test]
    fn chat_template_supports_strftime_now_harmony_and_minimax_disable_thinking() {
        assert_eq!(super::format_unix_utc(0, "%Y-%m-%d %H:%M:%S"), "1970-01-01 00:00:00");
        assert_eq!(super::format_unix_utc(1_735_689_600, "%Y-%m-%d %B %b"), "2025-01-01 January Jan");

        let harmony_tpl = concat!(
            "<|start|>system<|message|>Current date: {{ strftime_now('%Y-%m-%d') }}\n",
            "{% if reasoning_effort is not defined %}{% set reasoning_effort = 'medium' %}{% endif %}",
            "Reasoning: {{ reasoning_effort }}<|end|>",
            "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}",
            "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
        );
        let renderer = ChatTemplateRenderer::from_template_str(harmony_tpl);
        let msgs = [ChatMessageInput {
            role: "user".to_owned(),
            content: "hi".to_owned(),
        }];
        let rendered_low = renderer.render(&msgs, None, Some(false));
        assert!(
            rendered_low.starts_with("<|start|>system<|message|>Current date: 20"),
            "strftime_now must render without falling back to ChatML: {rendered_low}"
        );
        assert!(rendered_low.contains("Reasoning: low<|end|>"));
        assert!(rendered_low.ends_with("<|start|>assistant"));
        assert!(!rendered_low.contains("<|im_start|>"));

        let rendered_default = renderer.render(&msgs, None, None);
        assert!(rendered_default.contains("Reasoning: medium<|end|>"));

        let minimax_tpl = "{% for m in messages %}]~b]{{ m.role }}\n{{ m.content }}[e~[\n{% endfor %}{% if add_generation_prompt %}]~b]ai\n<think>\n{% endif %}";
        let mm = ChatTemplateRenderer::from_template_str(minimax_tpl);
        assert!(mm.render(&msgs, None, Some(false)).ends_with("<think>\n</think>\n"));
        assert!(mm.render(&msgs, None, Some(true)).ends_with("<think>\n"));

        let mut parser = StreamingDeltaParser::new(Vec::new());
        let d1 = parser.push("<|channel|>analysis<|message|>23*19=437");
        let d2 = parser.push("<|end|><|start|>assistant<|channel|>final<|message|>444");
        let tail = parser.finish();
        assert_eq!(d1.reasoning_content + &d2.reasoning_content + &tail.reasoning_content, "23*19=437");
        assert_eq!(d1.content + &d2.content + &tail.content, "444");
        assert!(parser.thinking_closed());
    }
}
