//! Pure request normalization, sampling parameter resolution, and response projection helpers
//! shared by HTTP handlers and background batch execution (zero `axum` / `infra` dependencies).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use prism_engine::error::InferError;
use prism_engine::frontend::ParsedToolCall;
use prism_engine::policy::next_entropy_seed;
use prism_engine::policy::pii::RedactSession;
use prism_engine::policy::validate_request_media_limit;
use prism_engine::runtime::causal_lm::{CausalLmModel, PreparedChat, SamplingParams};
use prism_engine::runtime::tokenizer::{ChatMessageInput, StructuredChatMessage};
use prism_engine::runtime::vision::{MediaAttachment, MediaKind, is_supported_audio_mime};
use prism_engine::scheduler::{LpmDispatchRequest, RequestPriority};
use prism_protocol::{EngineSubmitEnvelope, ModelDefaults, ModelSpec};

use crate::domain::{
    ChatMessageDto, ResponsesOutputContent, ResponsesOutputItem, ResponsesSummaryText,
    SamplingOverrides,
};

static REQUEST_ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[must_use]
pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[must_use]
pub fn next_scoped_id(prefix: &str, sep: char) -> (u64, String) {
    let created = unix_now_secs();
    let seq = REQUEST_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    (created, format!("{prefix}{sep}{created}{sep}{seq}"))
}

/// Maps an envelope integer priority into a scheduler [`RequestPriority`] tier.
#[must_use]
pub const fn map_envelope_priority(priority: i32) -> RequestPriority {
    if priority < 0 {
        RequestPriority::Low
    } else if priority > 0 {
        RequestPriority::High
    } else {
        RequestPriority::Normal
    }
}

/// Returns the per-model in-flight concurrency cap when constrained below `usize::MAX`.
#[must_use]
pub fn model_in_flight_cap(model: &CausalLmModel) -> Option<usize> {
    let cap = model.max_in_flight_requests();
    (cap < usize::MAX).then_some(cap.max(1))
}

/// Builds an [`LpmDispatchRequest`] and optional per-model cap for HTTP/batch admission.
#[must_use]
pub fn build_lpm_dispatch_request(
    model_id: &str,
    envelope: &EngineSubmitEnvelope,
    prompt: Option<(&Arc<CausalLmModel>, &PreparedChat, usize)>,
) -> (LpmDispatchRequest, Option<usize>) {
    let req = LpmDispatchRequest {
        priority: map_envelope_priority(envelope.priority),
        cache_salt: envelope.cache_salt.clone(),
        model_id: prompt.map_or_else(
            || model_id.to_owned(),
            |(m, _, _)| format!("{}:{}", m.model_id, m.weight_fingerprint()),
        ),
        prompt_tokens: prompt.map_or_else(Vec::new, |(_, p, _)| p.tokens().to_vec()),
        no_disk_cache: envelope.no_disk_cache,
    };
    let model_cap = prompt.and_then(|(m, _, _)| model_in_flight_cap(m));
    (req, model_cap)
}

#[must_use]
pub fn resolve_sampling_params(
    ov: SamplingOverrides,
    spec: Option<&ModelSpec>,
    model: &CausalLmModel,
) -> SamplingParams {
    let base_defaults = ModelDefaults::default();
    let spec_def = spec.map(|s| &s.defaults);
    let gen_def = &model.gen_defaults;

    let temperature = ov
        .temperature
        .or_else(|| spec_def.and_then(ModelDefaults::explicit_temperature))
        .or(gen_def.temperature)
        .unwrap_or_else(|| spec_def.map_or(base_defaults.temperature, |sd| sd.temperature));
    let top_p = ov
        .top_p
        .or_else(|| spec_def.and_then(ModelDefaults::explicit_top_p))
        .or(gen_def.top_p)
        .unwrap_or_else(|| spec_def.map_or(base_defaults.top_p, |sd| sd.top_p));
    let top_k = ov
        .top_k
        .or_else(|| spec_def.and_then(ModelDefaults::explicit_top_k).map(|k| k as usize))
        .or(gen_def.top_k)
        .unwrap_or_else(|| spec_def.map_or(base_defaults.top_k as usize, |sd| sd.top_k as usize));
    let repetition_penalty = ov
        .repetition_penalty
        .or_else(|| spec_def.and_then(ModelDefaults::explicit_repetition_penalty))
        .or(gen_def.repetition_penalty)
        .unwrap_or_else(|| {
            spec_def.map_or(base_defaults.repetition_penalty, |sd| sd.repetition_penalty)
        });

    let requested_max = ov
        .max_tokens
        .or(gen_def.max_new_tokens)
        .unwrap_or(ov.default_max_tokens)
        .max(1);
    let spec_cap = spec_def
        .map(|sd| sd.max_tokens_limit as usize)
        .filter(|&c| c > 0)
        .unwrap_or(usize::MAX);
    let ctx_cap = model.effective_max_context_len().saturating_sub(1).max(1);
    let max_tokens = requested_max.min(spec_cap).min(ctx_cap).max(1);

    SamplingParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        min_p: ov.min_p.unwrap_or(0.0),
        repetition_penalty,
        frequency_penalty: ov.frequency_penalty.unwrap_or(0.0),
        seed: ov.seed.unwrap_or_else(next_entropy_seed),
    }
}

fn is_data_uri(s: &str) -> bool {
    s.get(..5).is_some_and(|head| head.eq_ignore_ascii_case("data:"))
}

fn has_uri_scheme(s: &str) -> bool {
    let Some((scheme, _)) = s.split_once(':') else {
        return false;
    };
    !scheme.is_empty()
        && scheme.bytes().enumerate().all(|(idx, b)| {
            if idx == 0 {
                b.is_ascii_alphabetic()
            } else {
                b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')
            }
        })
}

/// Rejects remote `http(s)://` and any non-`data:` URI media sources at gateway admission.
pub fn reject_remote_media_urls(media: &[MediaAttachment]) -> Result<(), InferError> {
    for att in media {
        let trimmed = att.source.trim();
        let non_data_scheme = !trimmed.is_empty()
            && !is_data_uri(trimmed)
            && (has_uri_scheme(trimmed) || trimmed.contains("://"));
        if att.is_remote_url() || non_data_scheme {
            return Err(InferError::InvalidRequest(
                "remote http(s):// and non-data URI media URLs are not supported in prism-infer; inline media bytes as a base64 data URI"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

pub fn collect_messages_and_media(
    dtos: Vec<ChatMessageDto>,
    spec: Option<&ModelSpec>,
    out_messages: &mut Vec<StructuredChatMessage>,
) -> Result<Vec<MediaAttachment>, InferError> {
    let mut media = Vec::new();
    for m in dtos {
        let (content, attachments) = m.content.into_text_and_media();
        reject_remote_media_urls(&attachments)?;
        for att in &attachments {
            if att.kind == MediaKind::Audio && !is_supported_audio_mime(&att.mime_type) {
                return Err(InferError::InvalidRequest(format!("unsupported input_audio MIME type '{}'", att.mime_type)));
            }
        }
        media.extend(attachments);
        out_messages.push(StructuredChatMessage {
            role: m.role,
            content,
            name: m.name,
            tool_call_id: m.tool_call_id,
            reasoning_content: m.reasoning_content,
            tool_calls: (!m.tool_calls.is_empty()).then_some(m.tool_calls),
        });
    }
    validate_request_media_limit(&media, spec)?;
    Ok(media)
}

/// Flattens structured `tool_calls` and `tool` role metadata into inline `<tool_call>` / `[tool:...]`
/// text for templates that do not declare native `tools` support.
pub fn fallback_flatten_structured_tools(messages: &mut [StructuredChatMessage]) {
    for msg in messages {
        if let Some(calls) = msg.tool_calls.take() {
            for tc in &calls {
                let func = tc.get("function").unwrap_or(tc);
                let name = func
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let raw_args = func.get("arguments");
                let args_val = match raw_args {
                    Some(serde_json::Value::String(s)) => {
                        serde_json::from_str::<serde_json::Value>(s)
                            .unwrap_or_else(|_| serde_json::Value::String(s.clone()))
                    }
                    Some(other) => other.clone(),
                    None => serde_json::Value::Object(serde_json::Map::new()),
                };
                if !name.is_empty() {
                    let mut payload = serde_json::Map::new();
                    payload.insert("name".to_owned(), serde_json::Value::String(name.to_owned()));
                    payload.insert("arguments".to_owned(), args_val);
                    if let Ok(serialized) = serde_json::to_string(&serde_json::Value::Object(payload))
                    {
                        if !msg.content.is_empty() {
                            msg.content.push('\n');
                        }
                        msg.content.push_str("<tool_call>");
                        msg.content.push_str(&serialized);
                        msg.content.push_str("</tool_call>");
                    }
                }
            }
        }
        if msg.role == "tool"
            && let Some(tool_name) = msg.name.as_deref()
            && !tool_name.is_empty()
            && !msg.content.starts_with('[')
        {
            msg.content = format!("[tool:{tool_name}] {}", msg.content);
        }
    }
}

/// Resolves OpenAI `finish_reason` giving tool calls priority over stop sequences/length.
#[must_use]
pub fn resolve_openai_finish_reason(has_tool_calls: bool, parser_stopped: bool, engine_finish_reason: String) -> String {
    if has_tool_calls { "tool_calls".to_owned() } else if parser_stopped { "stop".to_owned() } else { engine_finish_reason }
}

/// Converts an Anthropic `tool_use` block into an OpenAI function `tool_calls` JSON entry.
#[must_use]
pub fn anthropic_tool_call_json(id: Option<String>, name: Option<String>, input: Option<serde_json::Value>) -> serde_json::Value {
    let call_id = id.filter(|v| !v.trim().is_empty()).unwrap_or_else(|| next_scoped_id("toolu", '_').1);
    let args = match input { Some(serde_json::Value::String(s)) => s, Some(serde_json::Value::Null) | None => "{}".to_owned(), Some(v) => serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_owned()) };
    serde_json::Value::Object(serde_json::Map::from_iter([
        ("id".to_owned(), serde_json::Value::String(call_id)),
        ("type".to_owned(), serde_json::Value::String("function".to_owned())),
        ("function".to_owned(), serde_json::Value::Object(serde_json::Map::from_iter([("name".to_owned(), serde_json::Value::String(name.unwrap_or_default())), ("arguments".to_owned(), serde_json::Value::String(args))]))),
    ]))
}

/// Projects [`StructuredChatMessage`] slice into [`ChatMessageInput`] for legacy APIs and drop guards.
#[must_use]
pub fn structured_to_chat_inputs(messages: &[StructuredChatMessage]) -> Vec<ChatMessageInput> {
    messages
        .iter()
        .map(|m| ChatMessageInput {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect()
}

pub fn inject_openai_tools_into_messages(
    tools: &[serde_json::Value],
    messages: &mut Vec<StructuredChatMessage>,
) {
    if tools.is_empty() {
        return;
    }
    let mut block = String::from(
        "Available tools (when you need a tool, invoke it strictly using <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>):\n",
    );
    for t in tools {
        let func = t.get("function").unwrap_or(t);
        let name = func
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("tool");
        let desc = func
            .get("description")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let params = func
            .get("parameters")
            .and_then(|v| serde_json::to_string(v).ok())
            .unwrap_or_else(|| "{}".to_owned());
        block.push_str(&format!("- {name}: {desc} | parameters: {params}\n"));
    }
    if let Some(sys) = messages.first_mut().filter(|m| m.role == "system") {
        if !sys.content.is_empty() {
            sys.content.push_str("\n\n");
        }
        sys.content.push_str(&block);
    } else {
        messages.insert(
            0,
            StructuredChatMessage {
                role: "system".to_owned(),
                content: block,
                ..Default::default()
            },
        );
    }
}

pub fn redact_chat_messages(
    messages: &mut [StructuredChatMessage],
    session: Option<&mut RedactSession>,
) {
    let Some(sess) = session else {
        return;
    };
    for msg in messages {
        msg.content = sess.redact_text(&msg.content);
        if let Some(rc) = msg.reasoning_content.as_mut() {
            *rc = sess.redact_text(rc);
        }
        if let Some(calls) = msg.tool_calls.as_mut() {
            for call in calls {
                redact_json_value_leaf_strings(call, sess);
            }
        }
    }
}

fn redact_json_value_leaf_strings(val: &mut serde_json::Value, sess: &mut RedactSession) {
    match val {
        serde_json::Value::String(s) => *s = sess.redact_text(s),
        serde_json::Value::Array(arr) => {
            for item in arr {
                redact_json_value_leaf_strings(item, sess);
            }
        }
        serde_json::Value::Object(map) => {
            for v in map.values_mut() {
                redact_json_value_leaf_strings(v, sess);
            }
        }
        _ => {}
    }
}

fn canonicalize_json_value(val: serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.into_iter().map(canonicalize_json_value).collect())
        }
        serde_json::Value::Object(map) => {
            let mut pairs: Vec<(String, serde_json::Value)> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_json_value(v)))
                .collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = serde_json::Map::new();
            for (k, v) in pairs {
                sorted.insert(k, v);
            }
            serde_json::Value::Object(sorted)
        }
        other => other,
    }
}

#[must_use]
pub fn canonical_json_bytes(raw: &[u8]) -> Vec<u8> {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return raw.to_vec();
    };
    let canonical = canonicalize_json_value(val);
    serde_json::to_vec(&canonical).unwrap_or_else(|_| raw.to_vec())
}

#[must_use]
pub fn extract_cached_total_tokens(body: &[u8]) -> u64 {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return 0;
    };
    let Some(usage) = val.get("usage") else {
        return 0;
    };
    if let Some(total) = usage.get("total_tokens").and_then(serde_json::Value::as_u64) {
        return total;
    }
    let input = usage
        .get("input_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let cache_create = usage
        .get("cache_creation_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let cache_read = usage
        .get("cache_read_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let output = usage
        .get("output_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    input
        .saturating_add(cache_create)
        .saturating_add(cache_read)
        .saturating_add(output)
}

fn restore_json_value_leaf_strings(val: &mut serde_json::Value, sess: &RedactSession) {
    match val {
        serde_json::Value::String(s) => *s = sess.restore_text(s),
        serde_json::Value::Array(arr) => {
            for item in arr {
                restore_json_value_leaf_strings(item, sess);
            }
        }
        serde_json::Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                restore_json_value_leaf_strings(&mut v, sess);
                map.insert(sess.restore_text(&k), v);
            }
        }
        _ => {}
    }
}

pub fn restore_tool_calls(tool_calls: &mut [ParsedToolCall], session: Option<&RedactSession>) {
    let Some(sess) = session else {
        return;
    };
    for tc in tool_calls {
        if !sess.has_redactions() || !tc.function.arguments.contains("[[PII_") {
            continue;
        }
        if let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&tc.function.arguments) {
            restore_json_value_leaf_strings(&mut val, sess);
            if let Ok(encoded) = serde_json::to_string(&val) {
                tc.function.arguments = encoded;
                continue;
            }
        }
        tc.function.arguments = sess.restore_text(&tc.function.arguments);
    }
}

#[must_use]
pub fn build_responses_output_items(
    msg_id: &str,
    reasoning: &str,
    content: &str,
    tool_calls: Vec<ParsedToolCall>,
) -> Vec<ResponsesOutputItem> {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(ResponsesOutputItem::Reasoning {
            id: next_scoped_id("rs", '_').1,
            status: "completed",
            summary: vec![ResponsesSummaryText {
                kind: "summary_text",
                text: reasoning.to_owned(),
            }],
        });
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(ResponsesOutputItem::Message {
            id: msg_id.to_owned(),
            role: "assistant",
            status: "completed",
            content: vec![ResponsesOutputContent {
                kind: "output_text",
                text: content.to_owned(),
            }],
        });
    }
    for tc in tool_calls {
        let fc_id = next_scoped_id("fc", '_').1;
        output.push(ResponsesOutputItem::FunctionCall {
            id: fc_id,
            call_id: tc.id,
            name: tc.function.name,
            arguments: tc.function.arguments,
            status: "completed",
        });
    }
    output
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use prism_engine::placement::config::ModelArchConfig;
    use prism_engine::runtime::causal_lm::CausalLmModel;
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, ModelDefaults, ModelSpec, QuantizationMode};

    use super::resolve_sampling_params;
    use crate::domain::SamplingOverrides;

    fn build_tiny_causal_model(
        dir: &Path,
        generation_config_json: Option<&str>,
    ) -> Result<CausalLmModel, Box<dyn std::error::Error>> {
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "yes": 11, "no": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        if let Some(gen_cfg) = generation_config_json {
            std::fs::write(dir.join("generation_config.json"), gen_cfg)?;
        }

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let tensors = [
            ("model.embed_tokens.weight", vec![16, 16], embed),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
        ];
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes)?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let model = CausalLmModel::load(
            &dev,
            "tiny-sampling".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::Float,
        )?;
        Ok(model)
    }

    fn empty_overrides() -> SamplingOverrides {
        SamplingOverrides {
            max_tokens: None,
            default_max_tokens: 512,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            seed: Some(42),
        }
    }

    #[test]
    fn resolve_sampling_params_enforces_http_over_explicit_model_defaults_over_generation_config()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let model = build_tiny_causal_model(
            tmp.path(),
            Some(
                r#"{
                    "temperature": 0.8,
                    "top_p": 0.85,
                    "top_k": 50,
                    "repetition_penalty": 1.25,
                    "max_new_tokens": 64
                }"#,
            ),
        )?;

        // 1. Explicit [models.defaults] matching system defaults (0.6/0.95/20/1.05) MUST NOT be overridden by generation_config.json
        let explicit_same_as_default_toml = r#"
[[models]]
id = "tiny-sampling"
path = "/models/tiny"

[models.defaults]
temperature = 0.6
top_p = 0.95
top_k = 20
repetition_penalty = 1.05
"#;
        let parsed = crate::infra::config::parse_engine_toml(explicit_same_as_default_toml)?;
        let spec_explicit = parsed.models.first().ok_or("missing model spec")?;
        let params_explicit =
            resolve_sampling_params(empty_overrides(), Some(spec_explicit), &model);
        assert!((params_explicit.temperature - 0.6).abs() < 1e-6);
        assert!((params_explicit.top_p - 0.95).abs() < 1e-6);
        assert_eq!(params_explicit.top_k, 20);
        assert!((params_explicit.repetition_penalty - 1.05).abs() < 1e-6);
        assert_eq!(params_explicit.max_tokens, 64);

        // 2. Omitted [models.defaults] fields fall back to generation_config.json; partially explicit fields win
        let partial_toml = r#"
[[models]]
id = "tiny-sampling"
path = "/models/tiny"

[models.defaults]
temperature = 0.6
"#;
        let parsed_partial = crate::infra::config::parse_engine_toml(partial_toml)?;
        let spec_partial = parsed_partial.models.first().ok_or("missing partial spec")?;
        let params_partial =
            resolve_sampling_params(empty_overrides(), Some(spec_partial), &model);
        assert!((params_partial.temperature - 0.6).abs() < 1e-6);
        assert!((params_partial.top_p - 0.85).abs() < 1e-6);
        assert_eq!(params_partial.top_k, 50);
        assert!((params_partial.repetition_penalty - 1.25).abs() < 1e-6);

        // 3. Unconfigured ModelSpec falls back to generation_config.json
        let unconfigured_spec = ModelSpec {
            id: "tiny-sampling".to_owned(),
            aliases: Vec::new(),
            path: "/models/tiny".to_owned(),
            task: Default::default(),
            quantization: QuantizationMode::Float,
            kv_cache_dtype: Default::default(),
            residency: Default::default(),
            max_context_len: 128,
            sla_min_kv_tokens: 128,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 250,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: ModelDefaults::default(),
        };
        let params_gen =
            resolve_sampling_params(empty_overrides(), Some(&unconfigured_spec), &model);
        assert!((params_gen.temperature - 0.8).abs() < 1e-6);
        assert!((params_gen.top_p - 0.85).abs() < 1e-6);
        assert_eq!(params_gen.top_k, 50);
        assert!((params_gen.repetition_penalty - 1.25).abs() < 1e-6);

        // 4. HTTP request overrides take top precedence over both [models.defaults] and generation_config.json
        let http_ov = SamplingOverrides {
            max_tokens: Some(32),
            temperature: Some(0.15),
            top_p: Some(0.55),
            top_k: Some(5),
            repetition_penalty: Some(1.4),
            ..empty_overrides()
        };
        let params_http = resolve_sampling_params(http_ov, Some(spec_explicit), &model);
        assert!((params_http.temperature - 0.15).abs() < 1e-6);
        assert!((params_http.top_p - 0.55).abs() < 1e-6);
        assert_eq!(params_http.top_k, 5);
        assert!((params_http.repetition_penalty - 1.4).abs() < 1e-6);
        assert_eq!(params_http.max_tokens, 32);

        // 5. Missing generation_config.json and unset [models.defaults] falls back to system defaults
        let tmp_no_gen = tempfile::tempdir()?;
        let model_no_gen = build_tiny_causal_model(tmp_no_gen.path(), None)?;
        let params_sys =
            resolve_sampling_params(empty_overrides(), Some(&unconfigured_spec), &model_no_gen);
        assert!((params_sys.temperature - 0.6).abs() < 1e-6);
        assert!((params_sys.top_p - 0.95).abs() < 1e-6);
        assert_eq!(params_sys.top_k, 20);
        assert!((params_sys.repetition_penalty - 1.05).abs() < 1e-6);
        assert_eq!(params_sys.max_tokens, 127);

        Ok(())
    }
}
