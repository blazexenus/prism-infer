use std::path::Path;
use std::sync::Arc;

use axum::http::{HeaderMap, HeaderValue};
use prism_engine::policy::CacheSaltSource;
use prism_engine::runtime::pool::ModelPool;
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, ApiKeyRole, DefaultSaltPolicy, EnterpriseConfig, HardwareConfig, KvCacheDtype,
    ModelSpec, ModelTaskKind, QuantizationMode, ResidencyMode, SpilloverConfig, StaticApiKeyConfig,
};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::*;
use crate::adapter::http::build_router;
use crate::infra::enterprise::EnterpriseRuntime;

fn write_rich_qwen3_dir(dir: &Path, task: ModelTaskKind) -> Result<(), Box<dyn std::error::Error>> {
    // Vocab size 64 covering JSON, lowercase, digits, <think>, </think>, <tool_call>, </tool_call>, <|im_start|>, <|im_end|>
    let base_tokens = [
        "{", "}", "\"", ":", ",", "[", "]", " ", "\n", "a", "b", "c", "d", "e", "f", "g", "h", "i",
        "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "0",
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "_", "-", ".", "/", "=", "+", "*", "?", "!",
        "(", ")", "<", ">", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>",
        "<|im_end|>", "yes", "no",
    ];
    let vocab_size = base_tokens.len();
    assert_eq!(vocab_size, 66);

    let mut vocab = serde_json::Map::new();
    for (idx, tok) in base_tokens.iter().enumerate() {
        vocab.insert((*tok).to_owned(), serde_json::Value::from(idx as u64));
    }
    let added = [
        (58, "<think>"),
        (59, "</think>"),
        (60, "<tool_call>"),
        (61, "</tool_call>"),
        (62, "<|im_start|>"),
        (63, "<|im_end|>"),
    ];
    let added_tokens: Vec<serde_json::Value> = added
        .iter()
        .map(|(id, content)| {
            let mut m = serde_json::Map::new();
            m.insert("id".to_owned(), serde_json::Value::from(*id as u64));
            m.insert("content".to_owned(), serde_json::Value::String((*content).to_owned()));
            m.insert("special".to_owned(), serde_json::Value::Bool(true));
            serde_json::Value::Object(m)
        })
        .collect();

    let mut model_obj = serde_json::Map::new();
    model_obj.insert("type".to_owned(), serde_json::Value::String("BPE".to_owned()));
    model_obj.insert("vocab".to_owned(), serde_json::Value::Object(vocab));
    model_obj.insert("merges".to_owned(), serde_json::Value::Array(Vec::new()));

    let mut tok_root = serde_json::Map::new();
    tok_root.insert("added_tokens".to_owned(), serde_json::Value::Array(added_tokens));
    tok_root.insert("model".to_owned(), serde_json::Value::Object(model_obj));
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::Value::Object(tok_root))?,
    )?;

    let template = "{% if tools is defined %}<tools>{{ tools | length }}</tools>{% endif %}\
{% for m in messages %}<|im_start|>{{ m.role }}\n\
{% if m.reasoning_content is defined %}<think>{{ m.reasoning_content }}</think>{% endif %}\
{% if m.tool_call_id is defined %}[call_id={{ m.tool_call_id }}]{% endif %}\
{{ m.content }}\
{% if m.tool_calls is defined %}<calls>{{ m.tool_calls | length }}</calls>{% endif %}\
<|im_end|>\n{% endfor %}<|im_start|>assistant\n\
{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n{% else %}<think>\n{% endif %}";
    let mut tok_cfg = serde_json::Map::new();
    tok_cfg.insert("chat_template".to_owned(), serde_json::Value::String(template.to_owned()));
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&serde_json::Value::Object(tok_cfg))?,
    )?;

    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": {vocab_size},
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 512,
            "tie_word_embeddings": true,
            "eos_token_id": 63
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;

    let make = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 13 + seed * 29 + 3) % 23) as f32 - 11.0) * scale / 11.0)
            .collect()
    };
    let ones_32 = vec![1.0f32; 32];
    let ones_8 = vec![1.0f32; 8];
    let tensors = [
        ("model.embed_tokens.weight", vec![vocab_size, 32], make(vocab_size * 32, 1, 0.05)),
        ("model.norm.weight", vec![32], ones_32.clone()),
        ("model.layers.0.input_layernorm.weight", vec![32], ones_32.clone()),
        ("model.layers.0.self_attn.q_proj.weight", vec![32, 32], make(32 * 32, 2, 0.03)),
        ("model.layers.0.self_attn.k_proj.weight", vec![16, 32], make(16 * 32, 3, 0.03)),
        ("model.layers.0.self_attn.v_proj.weight", vec![16, 32], make(16 * 32, 4, 0.03)),
        ("model.layers.0.self_attn.o_proj.weight", vec![32, 32], make(32 * 32, 5, 0.03)),
        ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
        ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
        ("model.layers.0.post_attention_layernorm.weight", vec![32], ones_32),
        ("model.layers.0.mlp.gate_proj.weight", vec![64, 32], make(64 * 32, 6, 0.03)),
        ("model.layers.0.mlp.up_proj.weight", vec![64, 32], make(64 * 32, 7, 0.03)),
        ("model.layers.0.mlp.down_proj.weight", vec![32, 64], make(32 * 64, 8, 0.03)),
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

    let _ = task;
    Ok(())
}

fn spec_for(dir: &Path, id: &str, task: ModelTaskKind) -> ModelSpec {
    ModelSpec {
        id: id.to_owned(),
        aliases: Vec::new(),
        path: dir.to_string_lossy().into_owned(),
        task,
        quantization: QuantizationMode::Float,
        kv_cache_dtype: KvCacheDtype::Fp16,
        residency: ResidencyMode::Always,
        max_context_len: 512,
        sla_min_kv_tokens: 128,
        sla_target_tpot_ms: 50,
        hard_fuse_tpot_ms: 500,
        mtp_steps: "auto".to_owned(),
        default_dimensions: None,
        idle_unload_secs: None,
        mm_max_images_per_req: None,
        mm_max_pixels: None,
        defaults: Default::default(),
    }
}

fn sha256_hex_str(raw: &str) -> String {
    let d = Sha256::digest(raw.as_bytes());
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d.as_slice() {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

async fn http_call(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr).await?;
    let mut hdrs = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in extra_headers {
        hdrs.push_str(&format!("{k}: {v}\r\n"));
    }
    let req = match body {
        Some(b) => format!(
            "{hdrs}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{hdrs}\r\n"),
    };
    stream.write_all(req.as_bytes()).await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, resp_body) = text.split_once("\r\n\r\n").ok_or("missing HTTP split")?;
    let code: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .ok_or("missing status code")?
        .parse()?;
    Ok((code, head.to_ascii_lowercase(), resp_body.to_owned()))
}

fn parse_sse_data_jsons(raw_sse: &str) -> Vec<(Option<String>, serde_json::Value)> {
    let mut out = Vec::new();
    let mut current_event: Option<String> = None;
    for line in raw_sse.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            current_event = None;
            continue;
        }
        if let Some(ev) = trimmed.strip_prefix("event:") {
            current_event = Some(ev.trim().to_owned());
            continue;
        }
        if let Some(data) = trimmed.strip_prefix("data:") {
            let payload = data.trim_start();
            if payload == "[DONE]" {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
                out.push((current_event.clone(), val));
            }
        }
    }
    out
}

#[tokio::test]
async fn a2_cache_salt_priority_loopback_shared_and_no_disk_cache_hard_lock()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_rich_qwen3_dir(tmp.path(), ModelTaskKind::Chat)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(spec_for(tmp.path(), "qwen-cache", ModelTaskKind::Chat), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    // 1. Unit check of resolve_submit_envelope priority and hard locks
    let state_default = AppState::new(Arc::clone(&pool), 2, 8, 2_000);
    assert_eq!(state_default.default_salt_policy, DefaultSaltPolicy::LoopbackShared);

    let mut hdrs_exp = HeaderMap::new();
    hdrs_exp.insert("x-prism-cache-salt", HeaderValue::from_static("explicit-1"));
    hdrs_exp.insert("x-prism-no-disk-cache", HeaderValue::from_static("true"));
    let (env_exp, res_exp) =
        resolve_submit_envelope(&state_default, &hdrs_exp, None, Some("pck-a"), Some("ephemeral"));
    assert_eq!(res_exp.source, CacheSaltSource::ExplicitHeader);
    assert!(res_exp.reusable);
    assert_eq!(env_exp.cache_salt, "exp:explicit-1");

    let mut hdrs_nodisk = HeaderMap::new();
    hdrs_nodisk.insert("x-prism-no-disk-cache", HeaderValue::from_static("true"));
    let (env_nd1, res_nd1) =
        resolve_submit_envelope(&state_default, &hdrs_nodisk, None, Some("pck-a"), Some("ephemeral"));
    let (env_nd2, res_nd2) =
        resolve_submit_envelope(&state_default, &hdrs_nodisk, None, Some("pck-a"), Some("ephemeral"));
    assert_eq!(res_nd1.source, CacheSaltSource::RequestLocal);
    assert!(!res_nd1.reusable);
    assert!(!res_nd2.reusable);
    assert_ne!(env_nd1.cache_salt, env_nd2.cache_salt);

    let (env_pck, res_pck) =
        resolve_submit_envelope(&state_default, &HeaderMap::new(), None, Some("pck-a"), Some("ephemeral"));
    assert_eq!(res_pck.source, CacheSaltSource::PromptCacheKey);
    assert!(res_pck.reusable);
    assert_eq!(env_pck.cache_salt, "pck:pck-a");

    let (env_lb, res_lb) =
        resolve_submit_envelope(&state_default, &HeaderMap::new(), None, None, None);
    assert_eq!(res_lb.source, CacheSaltSource::LoopbackShared);
    assert!(res_lb.reusable);
    assert_eq!(env_lb.cache_salt, "loopback:shared");

    // 2. HTTP E2E: default LoopbackShared hits on turn 2; X-Prism-No-Disk-Cache never hits
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state_default)).await;
    });

    let body = r#"{"model":"qwen-cache","messages":[{"role":"user","content":"hello world this is a longer prompt for radix block alignment a b c d e f g h i j k l"}],"max_tokens":2,"temperature":0.0,"seed":1}"#;
    let (c1, _, b1) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(body)).await?;
    assert_eq!(c1, 200);
    let v1: serde_json::Value = serde_json::from_str(&b1)?;
    assert_eq!(v1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let (c2, _, b2) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(body)).await?;
    assert_eq!(c2, 200);
    let v2: serde_json::Value = serde_json::from_str(&b2)?;
    assert!(
        v2["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "expected LoopbackShared cache hit on 2nd request: {v2}"
    );

    // X-Prism-No-Disk-Cache: true without explicit salt MUST NOT hit loopback:shared
    let (c_nd, _, b_nd) = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Prism-No-Disk-Cache", "true")],
        Some(body),
    )
    .await?;
    assert_eq!(c_nd, 200);
    let v_nd: serde_json::Value = serde_json::from_str(&b_nd)?;
    assert_eq!(
        v_nd["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
        "X-Prism-No-Disk-Cache without explicit salt must isolate to request_local: {v_nd}"
    );

    // prompt_cache_key isolates distinct keys and hits identical key
    let pck_a = r#"{"model":"qwen-cache","messages":[{"role":"user","content":"hello world this is a longer prompt for radix block alignment a b c d e f g h i j k l"}],"prompt_cache_key":"tenant-pck-a","max_tokens":2,"temperature":0.0,"seed":1}"#;
    let (_, _, p1) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(pck_a)).await?;
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&p1)?["usage"]["prompt_tokens_details"]["cached_tokens"],
        0
    );
    let (_, _, p2) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(pck_a)).await?;
    assert!(
        serde_json::from_str::<serde_json::Value>(&p2)?["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0)
    );

    server.abort();
    Ok(())
}

#[tokio::test]
async fn a2_anthropic_messages_budget_signature_parallel_cache_control_and_error_envelope()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_rich_qwen3_dir(tmp.path(), ModelTaskKind::Chat)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(spec_for(tmp.path(), "claude-qwen", ModelTaskKind::Chat), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    // 1. Open server testing thinking budget, signature, disable_parallel_tool_use, cache_control, 400/404
    let open_state = AppState::new(Arc::clone(&pool), 2, 8, 2_000)
        .with_default_salt_policy(DefaultSaltPolicy::RequestLocal);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(open_state)).await;
    });

    // A. budget_tokens + non-streaming signature + cache_control
    let req_t1 = r#"{
        "model": "claude-qwen",
        "system": [{"type": "text", "text": "you are helpful system prompt a b c d e f g h i j k l", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "plan carefully a b c d e f g h i j k l", "cache_control": {"type": "ephemeral"}}]}
        ],
        "thinking": {"type": "enabled", "budget_tokens": 2},
        "max_tokens": 8,
        "temperature": 0.0,
        "seed": 1
    }"#;
    let (c1, _, b1) = http_call(addr, "POST", "/v1/messages", &[], Some(req_t1)).await?;
    assert_eq!(c1, 200, "got: {b1}");
    let v1: serde_json::Value = serde_json::from_str(&b1)?;
    let blocks = v1["content"].as_array().ok_or("missing content blocks")?;
    let thinking_blk = blocks
        .iter()
        .find(|b| b["type"] == "thinking")
        .ok_or("expected thinking block")?;
    let sig = thinking_blk["signature"]
        .as_str()
        .ok_or("missing thinking signature")?;
    assert_eq!(sig.len(), 64, "expected sha256 hex signature: {thinking_blk}");
    let thinking_txt = thinking_blk["thinking"].as_str().unwrap_or("");
    let causal = pool.get_causal("claude-qwen")?;
    assert_eq!(
        causal.tokenizer.encode(thinking_txt, false).len(),
        2,
        "budget_tokens=2 must cap thinking to 2 tokens: {thinking_txt:?}"
    );
    assert!(
        blocks.iter().any(|b| b["type"] == "text" && !b["text"].as_str().unwrap_or("").is_empty()),
        "expected non-empty prose text after thinking budget closed: {v1}"
    );
    // cache_control Turn 1: cache_creation_input_tokens > 0, cache_read_input_tokens == 0, input_tokens == 0
    assert!(v1["usage"]["cache_creation_input_tokens"].as_u64().is_some_and(|n| n > 0));
    assert_eq!(v1["usage"]["cache_read_input_tokens"].as_u64(), Some(0));
    assert_eq!(v1["usage"]["input_tokens"].as_u64(), Some(0));

    // B. Multi-turn roundtrip passing back "thinking" block with signature + cache_control Turn 2 hit!
    let req_t2 = format!(
        r#"{{
            "model": "claude-qwen",
            "system": [{{"type": "text", "text": "you are helpful system prompt a b c d e f g h i j k l", "cache_control": {{"type": "ephemeral"}}}}],
            "messages": [
                {{"role": "user", "content": [{{"type": "text", "text": "plan carefully a b c d e f g h i j k l", "cache_control": {{"type": "ephemeral"}}}}]}},
                {{"role": "assistant", "content": [{{"type": "thinking", "thinking": {}, "signature": "{sig}"}}, {{"type": "text", "text": "done"}}]}},
                {{"role": "user", "content": "next turn"}}
            ],
            "thinking": {{"type": "enabled", "budget_tokens": 2}},
            "max_tokens": 6,
            "temperature": 0.0,
            "seed": 1
        }}"#,
        serde_json::to_string(thinking_txt)?
    );
    let (c2, _, b2) = http_call(addr, "POST", "/v1/messages", &[], Some(&req_t2)).await?;
    assert_eq!(c2, 200, "got: {b2}");
    let v2: serde_json::Value = serde_json::from_str(&b2)?;
    assert!(
        v2["usage"]["cache_read_input_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "even under RequestLocal policy, cache_control Turn 2 must hit radix cache: {v2}"
    );

    // C. Streaming /v1/messages emits signature_delta + cache_read_input_tokens
    let req_stream = r#"{
        "model": "claude-qwen",
        "system": [{"type": "text", "text": "you are helpful system prompt a b c d e f g h i j k l", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "plan carefully a b c d e f g h i j k l", "cache_control": {"type": "ephemeral"}}]}
        ],
        "thinking": {"type": "enabled", "budget_tokens": 2},
        "max_tokens": 8,
        "temperature": 0.0,
        "seed": 1,
        "stream": true
    }"#;
    let (cs, _, bs) = http_call(addr, "POST", "/v1/messages", &[], Some(req_stream)).await?;
    assert_eq!(cs, 200);
    let sse_evs = parse_sse_data_jsons(&bs);
    assert!(
        sse_evs.iter().any(|(ev, v)| {
            ev.as_deref() == Some("content_block_delta")
                && v["delta"]["type"] == "signature_delta"
                && v["delta"]["signature"].as_str() == Some(sig)
        }),
        "expected matching signature_delta in Anthropic SSE: {bs}"
    );
    assert!(
        sse_evs.iter().any(|(ev, v)| {
            ev.as_deref() == Some("message_delta")
                && v["usage"]["cache_read_input_tokens"].as_u64().is_some_and(|n| n > 0)
        }),
        "expected cache_read_input_tokens in message_delta: {bs}"
    );

    // D. disable_parallel_tool_use: true enforces single tool call
    let req_single_tool = r#"{
        "model": "claude-qwen",
        "messages": [{"role": "user", "content": "call ping"}],
        "tools": [{"name": "ping", "description": "ping", "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}}],
        "tool_choice": {"type": "any", "disable_parallel_tool_use": true},
        "thinking": {"type": "disabled"},
        "max_tokens": 96,
        "temperature": 0.0
    }"#;
    let (ct, _, bt) = http_call(addr, "POST", "/v1/messages", &[], Some(req_single_tool)).await?;
    assert_eq!(ct, 200, "got: {bt}");
    let vt: serde_json::Value = serde_json::from_str(&bt)?;
    let tool_uses: Vec<&serde_json::Value> = vt["content"]
        .as_array()
        .ok_or("missing content")?
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .collect();
    assert_eq!(tool_uses.len(), 1, "expected strictly 1 tool_use: {vt}");
    assert_eq!(tool_uses[0]["name"].as_str(), Some("ping"));
    assert_eq!(vt["stop_reason"].as_str(), Some("tool_use"));

    // E. Anthropic HTTP error envelopes: 400 (bad JSON + remote URL) & 404 (missing model)
    for (bad_body, expected_code, expected_type) in [
        ("{invalid", 400u16, "invalid_request_error"),
        (
            r#"{"model":"claude-qwen","messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}"#,
            400,
            "invalid_request_error",
        ),
        (
            r#"{"model":"missing-model","messages":[{"role":"user","content":"hi"}]}"#,
            404,
            "not_found_error",
        ),
    ] {
        let (code, _, resp_body) =
            http_call(addr, "POST", "/v1/messages", &[], Some(bad_body)).await?;
        assert_eq!(code, expected_code, "body: {resp_body}");
        let err: serde_json::Value = serde_json::from_str(&resp_body)?;
        assert_eq!(err["type"].as_str(), Some("error"), "resp: {err}");
        assert_eq!(err["error"]["type"].as_str(), Some(expected_type), "resp: {err}");
        assert!(err["error"]["message"].as_str().is_some_and(|m| !m.is_empty()));
    }
    server.abort();

    // 2. Auth/401, RateLimit/429, Spillover Confidential/403 envelopes on /v1/messages
    let secret = "anth-key-1";
    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            spillover: SpilloverConfig {
                enabled: true,
                base_url: "http://127.0.0.1:9".to_owned(),
                api_key_env: String::new(),
                timeout_ms: 100,
            },
            api_keys: vec![StaticApiKeyConfig {
                key_sha256: sha256_hex_str(secret),
                role: ApiKeyRole::Inference,
                scope: "anth-team".to_owned(),
                rpm_limit: 1,
                tpm_limit: 100_000,
                max_concurrency: 1,
                daily_token_limit: 1_000_000,
            }],
            ..Default::default()
        },
        None,
        1,
    );
    let auth_state = AppState::with_enterprise(Arc::clone(&pool), 1, 8, 100, ent);
    let held_permit = auth_state
        .dispatcher
        .acquire(
            prism_engine::scheduler::LpmDispatchRequest {
                priority: prism_engine::scheduler::RequestPriority::Normal,
                cache_salt: String::new(),
                model_id: "claude-qwen".to_owned(),
                prompt_tokens: Vec::new(),
                no_disk_cache: false,
            },
            None,
            std::time::Duration::from_secs(1),
        )
        .await?;
    let listener2 = TcpListener::bind("127.0.0.1:0").await?;
    let addr2 = listener2.local_addr()?;
    let server2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, build_router(auth_state)).await;
    });

    let simple_req = r#"{"model":"claude-qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
    let (c401, _, b401) = http_call(addr2, "POST", "/v1/messages", &[], Some(simple_req)).await?;
    assert_eq!(c401, 401);
    let e401: serde_json::Value = serde_json::from_str(&b401)?;
    assert_eq!(e401["type"], "error");
    assert_eq!(e401["error"]["type"], "authentication_error");

    let (c403, _, b403) = http_call(
        addr2,
        "POST",
        "/v1/messages",
        &[("x-api-key", secret), ("X-Prism-No-Disk-Cache", "true")],
        Some(simple_req),
    )
    .await?;
    assert_eq!(c403, 403);
    let e403: serde_json::Value = serde_json::from_str(&b403)?;
    assert_eq!(e403["type"], "error");
    assert_eq!(e403["error"]["type"], "permission_error");

    let (c429, _, b429) = http_call(
        addr2,
        "POST",
        "/v1/messages",
        &[("x-api-key", secret)],
        Some(simple_req),
    )
    .await?;
    assert_eq!(c429, 429);
    let e429: serde_json::Value = serde_json::from_str(&b429)?;
    assert_eq!(e429["type"], "error");
    assert_eq!(e429["error"]["type"], "rate_limit_error");

    drop(held_permit);
    server2.abort();
    Ok(())
}

#[tokio::test]
async fn a2_openai_chat_structured_remote_media_tool_deltas_sampling_and_grammar()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_rich_qwen3_dir(tmp.path(), ModelTaskKind::Chat)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(spec_for(tmp.path(), "oai-qwen", ModelTaskKind::Chat), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let state = AppState::new(Arc::clone(&pool), 2, 8, 2_000);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // 1. Remote http(s):// media URL rejected early with 400 (even with nonexistent model)
    for (endpoint, payload) in [
        (
            "/v1/chat/completions",
            r#"{"model":"does-not-exist","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/img.png"}}]}]}"#,
        ),
        (
            "/v1/responses",
            r#"{"model":"does-not-exist","input":[{"role":"user","content":[{"type":"input_image","image_url":"http://example.com/img.png"}]}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"does-not-exist","messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/img.png"}}]}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"does-not-exist","messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"file:///etc/passwd"}}]}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"does-not-exist","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"ftp://evil.example/img.png"}}]}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"does-not-exist","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]}"#,
        ),
    ] {
        let (code, _, body) = http_call(addr, "POST", endpoint, &[], Some(payload)).await?;
        assert_eq!(code, 400, "{endpoint} should reject invalid media early before model lookup: {body}");
    }

    // 2. StructuredChatMessage fields (tool_call_id, reasoning_content, tool_calls) flow to minijinja
    let structured_req = r#"{
        "model": "oai-qwen",
        "messages": [
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": "", "reasoning_content": "need tool", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "ping", "content": "ok"}
        ],
        "enable_thinking": false,
        "max_tokens": 2,
        "temperature": 0.0
    }"#;
    let (c_struct, _, b_struct) =
        http_call(addr, "POST", "/v1/chat/completions", &[], Some(structured_req)).await?;
    assert_eq!(c_struct, 200, "structured req failed: {b_struct}");
    let v_struct: serde_json::Value = serde_json::from_str(&b_struct)?;
    let causal = pool.get_causal("oai-qwen")?;
    let expected_prep = causal.prepare_chat_structured(
        &[
            StructuredChatMessage {
                role: "user".to_owned(),
                content: "check".to_owned(),
                ..Default::default()
            },
            StructuredChatMessage {
                role: "assistant".to_owned(),
                content: String::new(),
                reasoning_content: Some("need tool".to_owned()),
                tool_calls: Some(vec![serde_json::from_str(
                    r#"{"id":"c1","type":"function","function":{"name":"ping","arguments":"{}"}}"#,
                )?]),
                ..Default::default()
            },
            StructuredChatMessage {
                role: "tool".to_owned(),
                content: "ok".to_owned(),
                name: Some("ping".to_owned()),
                tool_call_id: Some("c1".to_owned()),
                ..Default::default()
            },
        ],
        false,
        None,
        None,
        Some(false),
    )?;
    assert_eq!(
        v_struct["usage"]["prompt_tokens"].as_u64(),
        Some(expected_prep.tokens().len() as u64),
        "expected structured template token count to match prepare_chat_structured"
    );

    // 3. Streaming incremental tool_calls deltas (first packet id/type/name + ""; follow-up index + arguments only)
    let tool_stream_req = r#"{
        "model": "oai-qwen",
        "messages": [{"role": "user", "content": "call lookup"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "parallel_tool_calls": false,
        "enable_thinking": false,
        "stream": true,
        "max_tokens": 96,
        "temperature": 0.0
    }"#;
    let (cts, _, bts) =
        http_call(addr, "POST", "/v1/chat/completions", &[], Some(tool_stream_req)).await?;
    assert_eq!(cts, 200);
    let chunks = parse_sse_data_jsons(&bts);
    let mut tool_deltas = Vec::new();
    for (_, c) in &chunks {
        if let Some(arr) = c["choices"]
            .get(0)
            .and_then(|ch| ch["delta"]["tool_calls"].as_array())
        {
            tool_deltas.extend(arr.iter().cloned());
        }
    }
    assert!(
        tool_deltas.len() >= 2,
        "expected header chunk + >=1 argument delta chunk, got {tool_deltas:?}"
    );
    assert_eq!(tool_deltas[0]["index"], 0);
    assert!(tool_deltas[0]["id"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(tool_deltas[0]["type"].as_str(), Some("function"));
    assert_eq!(tool_deltas[0]["function"]["name"].as_str(), Some("lookup"));
    assert_eq!(tool_deltas[0]["function"]["arguments"].as_str(), Some(""));
    let mut reassembled_args = String::new();
    for delta in &tool_deltas[1..] {
        assert_eq!(delta["index"], 0);
        assert!(delta.get("id").is_none(), "non-first delta must omit id: {delta}");
        assert!(delta.get("type").is_none(), "non-first delta must omit type: {delta}");
        assert!(
            delta["function"].get("name").is_none(),
            "non-first delta must omit function.name: {delta}"
        );
        let piece = delta["function"]["arguments"]
            .as_str()
            .ok_or("missing argument delta")?;
        reassembled_args.push_str(piece);
    }
    assert!(
        serde_json::from_str::<serde_json::Value>(&reassembled_args).is_ok(),
        "reassembled tool arguments must be valid JSON: {reassembled_args:?}"
    );

    // 4. logit_bias (valid + 400 invalid), presence_penalty, logprobs + top_logprobs (non-stream + stream)
    let (c_bad_bias, _, _) = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"oai-qwen","messages":[{"role":"user","content":"hi"}],"logit_bias":{"not_an_id":1.0}}"#),
    )
    .await?;
    assert_eq!(c_bad_bias, 400);

    let (c_bad_lp, _, _) = http_call(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"oai-qwen","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":25}"#),
    )
    .await?;
    assert_eq!(c_bad_lp, 400);

    // Token 9 is "a" in write_rich_qwen3_dir
    let lp_req = r#"{
        "model": "oai-qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": false,
        "logit_bias": {"9": 50.0},
        "presence_penalty": 0.2,
        "logprobs": true,
        "top_logprobs": 3,
        "max_tokens": 3,
        "temperature": 0.0
    }"#;
    let (c_lp, _, b_lp) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(lp_req)).await?;
    assert_eq!(c_lp, 200, "got: {b_lp}");
    let v_lp: serde_json::Value = serde_json::from_str(&b_lp)?;
    assert_eq!(v_lp["choices"][0]["message"]["content"].as_str(), Some("aaa"));
    let lp_content = v_lp["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or("missing choices[0].logprobs.content")?;
    assert_eq!(lp_content.len(), 3);
    for entry in lp_content {
        assert_eq!(entry["token"].as_str(), Some("a"));
        assert!(entry["logprob"].as_f64().is_some_and(|v| v <= 0.0));
        assert!(entry["bytes"].as_array().is_some_and(|b| b == &[97]));
        assert_eq!(entry["top_logprobs"].as_array().map(Vec::len), Some(3));
    }

    let lp_stream_req = r#"{
        "model": "oai-qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": false,
        "logit_bias": {"9": 50.0},
        "logprobs": true,
        "top_logprobs": 2,
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": true
    }"#;
    let (c_lps, _, b_lps) =
        http_call(addr, "POST", "/v1/chat/completions", &[], Some(lp_stream_req)).await?;
    assert_eq!(c_lps, 200);
    let lp_chunks = parse_sse_data_jsons(&b_lps);
    let streamed_lp_count: usize = lp_chunks
        .iter()
        .filter_map(|(_, c)| {
            c["choices"]
                .get(0)
                .and_then(|ch| ch["logprobs"]["content"].as_array())
                .map(Vec::len)
        })
        .sum();
    assert_eq!(streamed_lp_count, 2, "expected 2 streamed token logprobs: {b_lps}");

    // 5. Free grammars: regex, lark, gbnf
    for (rf_json, check) in [
        (r#"{"type":"regex","regex":"b+"}"#, "b"),
        (r#"{"type":"lark","lark":"start: \"c\"+"}"#, "c"),
        (r#"{"type":"gbnf","gbnf":"root ::= \"d\"+"}"#, "d"),
    ] {
        let g_req = format!(
            r#"{{"model":"oai-qwen","messages":[{{"role":"user","content":"go"}}],"enable_thinking":false,"response_format":{rf_json},"max_tokens":3,"temperature":0.0}}"#
        );
        let (cg, _, bg) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(&g_req)).await?;
        assert_eq!(cg, 200, "grammar {rf_json} failed: {bg}");
        let vg: serde_json::Value = serde_json::from_str(&bg)?;
        let out_txt = vg["choices"][0]["message"]["content"]
            .as_str()
            .ok_or("missing content")?;
        assert!(
            !out_txt.is_empty() && out_txt.chars().all(|ch| ch.to_string() == check),
            "expected repeated {check} for {rf_json}, got {out_txt:?}"
        );
    }

    server.abort();
    Ok(())
}

#[tokio::test]
async fn a2_responses_lifecycle_embeddings_base64_and_rerank_return_documents()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let chat_dir = tmp.path().join("chat");
    let emb_dir = tmp.path().join("emb");
    std::fs::create_dir_all(&chat_dir)?;
    std::fs::create_dir_all(&emb_dir)?;
    write_rich_qwen3_dir(&chat_dir, ModelTaskKind::Chat)?;
    write_rich_qwen3_dir(&emb_dir, ModelTaskKind::Embedding)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(spec_for(&chat_dir, "resp-qwen", ModelTaskKind::Chat), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );
    assert_eq!(
        pool.load_model(spec_for(&emb_dir, "emb-qwen", ModelTaskKind::Embedding), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let state = AppState::new(Arc::clone(&pool), 2, 8, 2_000);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // 1. /v1/responses streaming lifecycle with tool call + text + reasoning
    let resp_stream_req = r#"{
        "model": "resp-qwen",
        "input": "call ping",
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}],
        "tool_choice": "required",
        "max_output_tokens": 96,
        "temperature": 0.0,
        "stream": true
    }"#;
    let (cr, _, br) = http_call(addr, "POST", "/v1/responses", &[], Some(resp_stream_req)).await?;
    assert_eq!(cr, 200);
    let evs = parse_sse_data_jsons(&br);
    let ev_names: Vec<&str> = evs.iter().filter_map(|(n, _)| n.as_deref()).collect();
    for required in [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ] {
        assert!(
            ev_names.contains(&required),
            "missing Responses lifecycle event {required} in {ev_names:?}"
        );
    }
    let delta_idx = ev_names
        .iter()
        .position(|&n| n == "response.function_call_arguments.delta")
        .ok_or("missing delta")?;
    let done_idx = ev_names
        .iter()
        .position(|&n| n == "response.function_call_arguments.done")
        .ok_or("missing done")?;
    assert!(delta_idx < done_idx, "arguments.delta must precede arguments.done");

    // Streaming message text lifecycle (content_part.added + output_text.delta + content_part.done)
    let resp_text_stream = r#"{
        "model": "resp-qwen",
        "input": "say hello text only",
        "reasoning": {"effort": "none"},
        "max_output_tokens": 6,
        "temperature": 0.0,
        "stream": true
    }"#;
    let (crt, _, brt) =
        http_call(addr, "POST", "/v1/responses", &[], Some(resp_text_stream)).await?;
    assert_eq!(crt, 200);
    let text_evs = parse_sse_data_jsons(&brt);
    let text_names: Vec<&str> = text_evs.iter().filter_map(|(n, _)| n.as_deref()).collect();
    assert!(text_names.contains(&"response.content_part.added"));
    assert!(text_names.contains(&"response.output_text.delta"));
    assert!(text_names.contains(&"response.content_part.done"));

    // Streaming reasoning Turn 1 warms prefix cache & reports reasoning_tokens > 0
    let resp_reasoning_stream = r#"{
        "model": "resp-qwen",
        "input": "say hello a b c d e f g h i j k l",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 6,
        "temperature": 0.0,
        "stream": true
    }"#;
    let (crr, _, brr) =
        http_call(addr, "POST", "/v1/responses", &[], Some(resp_reasoning_stream)).await?;
    assert_eq!(crr, 200);
    let reason_evs = parse_sse_data_jsons(&brr);
    let reason_names: Vec<&str> = reason_evs.iter().filter_map(|(n, _)| n.as_deref()).collect();
    assert!(reason_names.contains(&"response.reasoning_summary_text.delta"));
    let completed_ev = reason_evs
        .iter()
        .find(|(n, _)| n.as_deref() == Some("response.completed"))
        .map(|(_, v)| v)
        .ok_or("missing response.completed")?;
    assert!(completed_ev["response"]["usage"]["input_tokens_details"]["cached_tokens"].is_u64());
    assert!(
        completed_ev["response"]["usage"]["output_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "expected reasoning_tokens > 0 in response.completed: {completed_ev}"
    );

    // Non-streaming /v1/responses Turn 2 verifies cached_tokens > 0 & reasoning_tokens > 0
    let resp_non_stream = r#"{
        "model": "resp-qwen",
        "input": "say hello a b c d e f g h i j k l",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 6,
        "temperature": 0.0
    }"#;
    let (crns, _, brns) =
        http_call(addr, "POST", "/v1/responses", &[], Some(resp_non_stream)).await?;
    assert_eq!(crns, 200);
    let vrns: serde_json::Value = serde_json::from_str(&brns)?;
    assert!(
        vrns["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "expected cached_tokens > 0 on Turn 2: {vrns}"
    );
    assert!(
        vrns["usage"]["output_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "expected reasoning_tokens > 0: {vrns}"
    );

    // 2. /v1/embeddings encoding_format = float vs base64 (and 400 on invalid)
    let (ce_bad, _, _) = http_call(
        addr,
        "POST",
        "/v1/embeddings",
        &[],
        Some(r#"{"model":"emb-qwen","input":"hello","encoding_format":"int8"}"#),
    )
    .await?;
    assert_eq!(ce_bad, 400);

    let (ce_f, _, be_f) = http_call(
        addr,
        "POST",
        "/v1/embeddings",
        &[],
        Some(r#"{"model":"emb-qwen","input":"hello","encoding_format":"float"}"#),
    )
    .await?;
    assert_eq!(ce_f, 200);
    let vf: serde_json::Value = serde_json::from_str(&be_f)?;
    let floats: Vec<f32> = vf["data"][0]["embedding"]
        .as_array()
        .ok_or("missing float embedding")?
        .iter()
        .filter_map(|x| x.as_f64().map(|v| v as f32))
        .collect();

    let (ce_b, _, be_b) = http_call(
        addr,
        "POST",
        "/v1/embeddings",
        &[],
        Some(r#"{"model":"emb-qwen","input":"hello","encoding_format":"base64"}"#),
    )
    .await?;
    assert_eq!(ce_b, 200);
    let vb: serde_json::Value = serde_json::from_str(&be_b)?;
    let b64_str = vb["data"][0]["embedding"]
        .as_str()
        .ok_or("expected base64 string embedding")?;
    let raw_bytes = base64::engine::general_purpose::STANDARD.decode(b64_str)?;
    assert_eq!(raw_bytes.len(), floats.len() * 4);
    let (chunks, rem) = raw_bytes.as_chunks::<4>();
    assert!(rem.is_empty());
    let decoded_floats: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    assert_eq!(decoded_floats, floats);

    // 3. /v1/rerank return_documents = true vs omitted
    let (cr_no, _, br_no) = http_call(
        addr,
        "POST",
        "/v1/rerank",
        &[],
        Some(r#"{"model":"emb-qwen","query":"hello","documents":["doc alpha","doc beta"]}"#),
    )
    .await?;
    assert_eq!(cr_no, 200, "rerank no-return_documents failed: {br_no}");
    let vr_no: serde_json::Value = serde_json::from_str(&br_no)?;
    assert!(vr_no["results"][0].get("document").is_none());

    let (cr_yes, _, br_yes) = http_call(
        addr,
        "POST",
        "/v1/rerank",
        &[],
        Some(r#"{"model":"emb-qwen","query":"hello","documents":["doc alpha","doc beta"],"return_documents":true}"#),
    )
    .await?;
    assert_eq!(cr_yes, 200, "rerank return_documents=true failed: {br_yes}");
    let vr_yes: serde_json::Value = serde_json::from_str(&br_yes)?;
    for item in vr_yes["results"].as_array().ok_or("missing results")? {
        let idx = item["index"].as_u64().ok_or("missing index")? as usize;
        let expected_doc = if idx == 0 { "doc alpha" } else { "doc beta" };
        assert_eq!(item["document"]["text"].as_str(), Some(expected_doc));
    }

    server.abort();
    Ok(())
}

#[tokio::test]
async fn request_local_never_writes_exact_cache_and_audio_mime_validates_400()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_rich_qwen3_dir(tmp.path(), ModelTaskKind::Chat)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(dev, HardwareConfig::default()));
    assert_eq!(
        pool.load_model(spec_for(tmp.path(), "qwen-p1", ModelTaskKind::Chat), None)
            .runtime_status,
        prism_protocol::EngineRuntimeStatus::Ready
    );

    let ent = EnterpriseRuntime::new(
        EnterpriseConfig {
            exact_cache_mb: 16,
            audit_headers: true,
            ..Default::default()
        },
        None,
        2,
    );
    let state = AppState::with_enterprise(Arc::clone(&pool), 2, 8, 2_000, ent)
        .with_default_salt_policy(DefaultSaltPolicy::RequestLocal);
    let exact_cache_ref = Arc::clone(&state.enterprise.exact_cache);

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // 1. RequestLocal on Chat, Responses, and Anthropic Messages must bypass and never write ExactCache.
    let chat_body = r#"{"model":"qwen-p1","messages":[{"role":"user","content":"hello cache test"}],"max_tokens":2,"temperature":0.0,"seed":1}"#;
    let (c_chat, h_chat, _) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(chat_body)).await?;
    assert_eq!(c_chat, 200);
    assert!(h_chat.contains("x-prism-cache-status: bypass"), "expected bypass: {h_chat}");

    let resp_body = r#"{"model":"qwen-p1","input":"hello cache test","max_output_tokens":2,"temperature":0.0,"parallel_tool_calls":false,"seed":1}"#;
    let (c_resp, h_resp, _) = http_call(addr, "POST", "/v1/responses", &[], Some(resp_body)).await?;
    assert_eq!(c_resp, 200);
    assert!(h_resp.contains("x-prism-cache-status: bypass"), "expected bypass: {h_resp}");

    let msg_body = r#"{"model":"qwen-p1","messages":[{"role":"user","content":"hello cache test"}],"max_tokens":2,"temperature":0.0,"seed":1}"#;
    let (c_msg, h_msg, _) = http_call(addr, "POST", "/v1/messages", &[], Some(msg_body)).await?;
    assert_eq!(c_msg, 200);
    assert!(h_msg.contains("x-prism-cache-status: bypass"), "expected bypass: {h_msg}");
    assert_eq!(exact_cache_ref.snapshot().entries, 0);

    // 2. Unsupported input_audio MIME returns 400 upfront on /v1/chat/completions & /v1/responses
    let bad_audio = r#"{"model":"qwen-p1","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"mid"}}]}],"max_tokens":2}"#;
    let (c_bad_a, _, b_bad_a) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(bad_audio)).await?;
    assert_eq!(c_bad_a, 400, "expected 400 for audio/mid: {b_bad_a}");
    assert!(b_bad_a.contains("unsupported input_audio MIME type"), "got: {b_bad_a}");

    let bad_audio_resp = r#"{"model":"qwen-p1","input":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"video/mp4"}}]}],"max_output_tokens":2}"#;
    let (c_bad_r, _, b_bad_r) = http_call(addr, "POST", "/v1/responses", &[], Some(bad_audio_resp)).await?;
    assert_eq!(c_bad_r, 400, "expected 400 for video/mp4: {b_bad_r}");

    // 3. OpenAI finish_reason priority & classify_infer_error unit assertions
    use crate::adapter::http::anthropic::map_anthropic_error_type;
    use crate::adapter::http::classify_infer_error;
    use crate::app::dispatch::resolve_openai_finish_reason;
    use prism_engine::error::InferError;

    assert_eq!(resolve_openai_finish_reason(true, true, "stop".to_owned()), "tool_calls");
    assert_eq!(resolve_openai_finish_reason(false, true, "length".to_owned()), "stop");
    assert_eq!(resolve_openai_finish_reason(false, false, "length".to_owned()), "length");

    let (st_ctx, kind_ctx, code_ctx, _) = classify_infer_error(&InferError::ContextLengthExceeded { prompt_tokens: 10, max_model_len: 8 });
    assert_eq!(kind_ctx, "invalid_request_error");
    assert_eq!(code_ctx, Some("context_length_exceeded"));
    assert_eq!(map_anthropic_error_type(st_ctx), "invalid_request_error");

    let (st_rl, kind_rl, code_rl, _) = classify_infer_error(&InferError::TooManyRequests("busy".to_owned()));
    assert_eq!(kind_rl, "rate_limit_error");
    assert_eq!(code_rl, Some("queue_full"));
    assert_eq!(map_anthropic_error_type(st_rl), "rate_limit_error");

    let (st_nf, kind_nf, _, _) = classify_infer_error(&InferError::ModelNotFound("x".to_owned()));
    assert_eq!(kind_nf, "model_not_found");
    assert_eq!(map_anthropic_error_type(st_nf), "not_found_error");

    server.abort();
    Ok(())
}
