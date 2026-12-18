use std::path::Path;
use std::sync::Arc;

use axum::http::StatusCode;
use prism_engine::runtime::pool::ModelPool;
use prism_hal::HalDevice;
use prism_protocol::{
    AccelBackend, DefaultSaltPolicy, EngineRuntimeStatus, EnterpriseConfig, HardwareConfig,
    KvCacheDtype, ModelSpec, ModelTaskKind, QuantizationMode, ResidencyMode, SpilloverConfig,
};
use prism_server::adapter::http::{AppState, build_router};
use prism_server::domain::FileObject;
use prism_server::infra::enterprise::EnterpriseRuntime;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;

use crate::common::TestResult;

const EOS_TOKEN_ID: u32 = 31;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChatMessageDto {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct StreamOptionsDto {
    include_usage: bool,
}

#[derive(Debug, Serialize)]
struct ChatCompletionReqDto<'a> {
    model: &'a str,
    messages: &'a [ChatMessageDto],
    stream: bool,
    max_tokens: usize,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptionsDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    padding: Option<String>,
}

#[derive(Debug, Serialize)]
struct AnthropicMessageDto<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Serialize)]
struct AnthropicMessagesReqDto<'a> {
    model: &'a str,
    messages: &'a [AnthropicMessageDto<'a>],
    max_tokens: usize,
    temperature: f32,
    stream: bool,
}

#[derive(Debug, Serialize)]
struct FileUploadReqDto<'a> {
    filename: &'a str,
    purpose: &'a str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ErrorBodyDto {
    message: String,
    #[serde(rename = "type")]
    kind: String,
    code: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelopeDto {
    error: ErrorBodyDto,
}

#[derive(Debug, Deserialize)]
struct SseDeltaDto {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SseChoiceDto {
    delta: SseDeltaDto,
}

#[derive(Debug, Deserialize)]
struct PromptTokensDetailsDto {
    cached_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct SseUsageDto {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: Option<PromptTokensDetailsDto>,
}

#[derive(Debug, Deserialize)]
struct SseChunkDto {
    choices: Vec<SseChoiceDto>,
    usage: Option<SseUsageDto>,
}

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * scale / 14.0)
        .collect()
}

fn make_vocab_embeddings(vocab: usize, hidden: usize, seed: usize) -> Vec<f32> {
    let mut embed = vec![0.0_f32; vocab * hidden];
    for tok in 0..vocab {
        for dim in 0..hidden {
            let phase = ((tok * 7 + dim * 3 + seed) % 13) as f32 - 6.0;
            let base = if tok >= 28 {
                -0.08 + phase * 0.002
            } else {
                let cluster = if (dim % 4) == (tok % 4) { 0.06 } else { -0.01 };
                cluster + phase * 0.008 + ((tok as f32) * 0.0015)
            };
            embed[tok * hidden + dim] = base;
        }
    }
    embed
}

fn write_qwen3_test_model(dir: &Path, max_pos: usize) -> TestResult {
    let vocab = 32_usize;
    let hidden = 32_usize;
    let inter = 64_usize;
    let layers = 2_usize;
    let heads = 4_usize;
    let kv_heads = 2_usize;
    let head_dim = 8_usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let tok = r#"{
        "added_tokens": [
            {"id": 28, "content": "<think>", "special": true},
            {"id": 29, "content": "</think>", "special": true},
            {"id": 30, "content": "<|im_start|>", "special": true},
            {"id": 31, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
                "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
                "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
                "y": 24, "z": 25, " ": 26, "\n": 27,
                "<think>": 28, "</think>": 29, "<|im_start|>": 30, "<|im_end|>": 31
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "max_position_embeddings": {max_pos},
            "tie_word_embeddings": true,
            "eos_token_id": {EOS_TOKEN_ID}
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;

    let ones_h = vec![1.0_f32; hidden];
    let ones_hd = vec![1.0_f32; head_dim];
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            vec![vocab, hidden],
            make_vocab_embeddings(vocab, hidden, 3),
        ),
        ("model.norm.weight".to_owned(), vec![hidden], ones_h.clone()),
    ];
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), vec![hidden], ones_h.clone()));
        tensors.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, hidden],
            make_f32(q_dim * hidden, 10 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden],
            make_f32(kv_dim * hidden, 12 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden],
            make_f32(kv_dim * hidden, 14 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![hidden, q_dim],
            make_f32(hidden * q_dim, 16 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.self_attn.q_norm.weight"),
            vec![head_dim],
            ones_hd.clone(),
        ));
        tensors.push((
            format!("{p}.self_attn.k_norm.weight"),
            vec![head_dim],
            ones_hd.clone(),
        ));
        tensors.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            ones_h.clone(),
        ));
        tensors.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            make_f32(inter * hidden, 18 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, hidden],
            make_f32(inter * hidden, 20 + l * 7, 0.04),
        ));
        tensors.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![hidden, inter],
            make_f32(hidden * inter, 22 + l * 7, 0.04),
        ));
    }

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
        header.insert(name.clone(), serde_json::Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), file_bytes)?;
    Ok(())
}

fn load_qwen3_pool(
    dir: &Path,
    model_id: &str,
    max_context_len: u32,
) -> Result<Arc<ModelPool>, Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(
        dev,
        HardwareConfig {
            accel_backend: AccelBackend::Cpu,
            prism_cache_dir: String::new(),
            prism_max_disk_gb: 0,
            ..HardwareConfig::default()
        },
    ));
    let st = pool.load_model(
        ModelSpec {
            id: model_id.to_owned(),
            aliases: Vec::new(),
            path: dir.to_string_lossy().into_owned(),
            task: ModelTaskKind::Chat,
            quantization: QuantizationMode::Float,
            kv_cache_dtype: KvCacheDtype::Fp16,
            residency: ResidencyMode::Always,
            max_context_len,
            sla_min_kv_tokens: max_context_len,
            sla_target_tpot_ms: 50,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        },
        None,
    );
    if st.runtime_status != EngineRuntimeStatus::Ready {
        return Err(format!("model load failed: {}", st.message).into());
    }
    Ok(pool)
}

async fn spawn_server(
    state: AppState,
) -> Result<(String, tokio::task::JoinHandle<()>), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    Ok((format!("http://{addr}"), handle))
}

async fn send_sse_chat(
    client: &reqwest::Client,
    base: &str,
    salt: Option<&str>,
    model: &str,
    messages: &[ChatMessageDto],
) -> Result<(String, SseUsageDto), Box<dyn std::error::Error>> {
    let payload = ChatCompletionReqDto {
        model,
        messages,
        stream: true,
        max_tokens: 3,
        temperature: 0.0,
        seed: Some(7),
        stream_options: Some(StreamOptionsDto {
            include_usage: true,
        }),
        padding: None,
    };
    let mut req = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&payload);
    if let Some(s) = salt {
        req = req.header("X-Prism-Cache-Salt", s);
    }
    let resp = req.send().await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    assert!(
        content_type.contains("text/event-stream"),
        "expected text/event-stream, got {content_type}"
    );
    let body = resp.text().await?;

    let mut content = String::new();
    let mut usage: Option<SseUsageDto> = None;
    let mut saw_done = false;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let chunk: SseChunkDto = serde_json::from_str(data)?;
        for choice in chunk.choices {
            if let Some(piece) = choice.delta.content {
                content.push_str(&piece);
            }
        }
        if let Some(u) = chunk.usage {
            usage = Some(u);
        }
    }

    assert!(saw_done, "SSE stream did not terminate with [DONE]: {body}");
    let final_usage = usage.ok_or("SSE stream omitted final usage chunk")?;
    Ok((content, final_usage))
}

#[tokio::test]
async fn http_context_length_exceeded_returns_400_across_endpoints() -> TestResult {
    prism_engine::loader::pull::ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("ctx-model");
    std::fs::create_dir_all(&model_dir)?;
    write_qwen3_test_model(&model_dir, 64)?;
    let pool = load_qwen3_pool(&model_dir, "ctx-qwen", 64)?;

    let state = AppState::new(pool, 2, 8, 5_000);
    let (base, server) = spawn_server(state).await?;
    let client = reqwest::Client::new();

    // Positive control: short prompt (< 64 tokens) succeeds on both endpoints.
    let short_msgs = vec![ChatMessageDto {
        role: "user".to_owned(),
        content: "a b c d".to_owned(),
    }];
    let ok_chat = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&ChatCompletionReqDto {
            model: "ctx-qwen",
            messages: &short_msgs,
            stream: false,
            max_tokens: 2,
            temperature: 0.0,
            seed: Some(7),
            stream_options: None,
            padding: None,
        })
        .send()
        .await?;
    assert_eq!(ok_chat.status(), StatusCode::OK);

    let short_anth = [AnthropicMessageDto {
        role: "user",
        content: "a b c d",
    }];
    let ok_anth = client
        .post(format!("{base}/v1/messages"))
        .json(&AnthropicMessagesReqDto {
            model: "ctx-qwen",
            messages: &short_anth,
            max_tokens: 2,
            temperature: 0.0,
            stream: false,
        })
        .send()
        .await?;
    assert_eq!(ok_anth.status(), StatusCode::OK);

    // Oversized prompt (>= 64 tokens): must return 400 with error.code == "context_length_exceeded".
    let oversized_text = "a b c d ".repeat(14);
    let over_msgs = vec![ChatMessageDto {
        role: "user".to_owned(),
        content: oversized_text.clone(),
    }];

    for stream in [false, true] {
        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&ChatCompletionReqDto {
                model: "ctx-qwen",
                messages: &over_msgs,
                stream,
                max_tokens: 2,
                temperature: 0.0,
                seed: Some(7),
                stream_options: None,
                padding: None,
            })
            .send()
            .await?;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "/v1/chat/completions (stream={stream}) must return 400 on ContextLengthExceeded"
        );
        let err: ErrorEnvelopeDto = resp.json().await?;
        assert_eq!(err.error.code.as_deref(), Some("context_length_exceeded"));
        assert_eq!(err.error.kind, "invalid_request_error");
        assert!(!err.error.message.is_empty());
    }

    let over_anth = [AnthropicMessageDto {
        role: "user",
        content: &oversized_text,
    }];
    for stream in [false, true] {
        let resp = client
            .post(format!("{base}/v1/messages"))
            .json(&AnthropicMessagesReqDto {
                model: "ctx-qwen",
                messages: &over_anth,
                max_tokens: 2,
                temperature: 0.0,
                stream,
            })
            .send()
            .await?;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "/v1/messages (stream={stream}) must return 400 on ContextLengthExceeded"
        );
        let err_val: serde_json::Value = resp.json().await?;
        assert_eq!(err_val["type"].as_str(), Some("error"));
        assert_eq!(err_val["error"]["type"].as_str(), Some("invalid_request_error"));
        assert!(
            err_val["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty())
        );
    }

    server.abort();
    Ok(())
}

#[tokio::test]
async fn http_configurable_default_body_limit_and_files_separate_cap() -> TestResult {
    prism_engine::loader::pull::ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("limit-model");
    let batch_dir = tmp.path().join("batches");
    std::fs::create_dir_all(&model_dir)?;
    write_qwen3_test_model(&model_dir, 128)?;
    let pool = load_qwen3_pool(&model_dir, "limit-qwen", 128)?;
    let client = reqwest::Client::new();

    // 1. Default router (32 MiB JSON / 256 MiB /v1/files) accepts a > 2 MiB valid JSON payload.
    let default_state = AppState::new(Arc::clone(&pool), 2, 8, 5_000);
    assert_eq!(default_state.max_body_bytes, 32 * 1024 * 1024);
    assert_eq!(default_state.max_file_upload_bytes, 256 * 1024 * 1024);
    let (default_base, default_server) = spawn_server(default_state).await?;

    let small_msgs = vec![ChatMessageDto {
        role: "user".to_owned(),
        content: "a b c".to_owned(),
    }];
    let over_2mib_payload = ChatCompletionReqDto {
        model: "limit-qwen",
        messages: &small_msgs,
        stream: false,
        max_tokens: 2,
        temperature: 0.0,
        seed: Some(1),
        stream_options: None,
        padding: Some("p".repeat(2 * 1024 * 1024 + 4096)),
    };
    let over_2mib_bytes = serde_json::to_vec(&over_2mib_payload)?;
    assert!(over_2mib_bytes.len() > 2 * 1024 * 1024);
    let default_resp = client
        .post(format!("{default_base}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(over_2mib_bytes)
        .send()
        .await?;
    assert_ne!(default_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(default_resp.status(), StatusCode::OK);
    default_server.abort();

    // 2. Custom body limits: 4096 bytes for general JSON, 32768 bytes for /v1/files.
    let cfg = EnterpriseConfig {
        audit_headers: false,
        pii_redaction: false,
        exact_cache_mb: 0,
        batch_dir: Some(batch_dir.to_string_lossy().into_owned()),
        vegas_ttft_control: false,
        spillover: SpilloverConfig::default(),
        api_keys: Vec::new(),
        studio_allowed_roots: Vec::new(),
    };
    let custom_state = AppState::with_enterprise(pool, 2, 8, 5_000, EnterpriseRuntime::new(cfg, None, 2))
        .with_body_limits(4096, 32768);
    let (custom_base, custom_server) = spawn_server(custom_state).await?;

    // Within 4096 bytes -> 200 OK
    let small_chat_bytes = serde_json::to_vec(&ChatCompletionReqDto {
        model: "limit-qwen",
        messages: &small_msgs,
        stream: false,
        max_tokens: 2,
        temperature: 0.0,
        seed: Some(2),
        stream_options: None,
        padding: None,
    })?;
    assert!(small_chat_bytes.len() <= 4096);
    let small_chat_resp = client
        .post(format!("{custom_base}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(small_chat_bytes)
        .send()
        .await?;
    assert_eq!(small_chat_resp.status(), StatusCode::OK);

    // > 4096 bytes on /v1/chat/completions -> 413 Payload Too Large
    let over_4k_chat_bytes = serde_json::to_vec(&ChatCompletionReqDto {
        model: "limit-qwen",
        messages: &small_msgs,
        stream: false,
        max_tokens: 2,
        temperature: 0.0,
        seed: Some(3),
        stream_options: None,
        padding: Some("x".repeat(4600)),
    })?;
    assert!(over_4k_chat_bytes.len() > 4096);
    let reject_chat_resp = client
        .post(format!("{custom_base}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(over_4k_chat_bytes)
        .send()
        .await?;
    assert_eq!(reject_chat_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // > 4096 bytes and <= 32768 bytes on /v1/files -> accepted (200 OK)
    let allowed_file_bytes = serde_json::to_vec(&FileUploadReqDto {
        filename: "within_file_cap.jsonl",
        purpose: "batch",
        content: format!("{{\"note\":\"{}\"}}\n", "f".repeat(8192)),
    })?;
    assert!(allowed_file_bytes.len() > 4096 && allowed_file_bytes.len() <= 32768);
    let allowed_file_resp = client
        .post(format!("{custom_base}/v1/files"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(allowed_file_bytes)
        .send()
        .await?;
    assert_eq!(allowed_file_resp.status(), StatusCode::OK);
    let uploaded: FileObject = allowed_file_resp.json().await?;
    assert!(uploaded.bytes > 8192);

    // > 32768 bytes on /v1/files -> 413 Payload Too Large
    let oversized_file_bytes = serde_json::to_vec(&FileUploadReqDto {
        filename: "over_file_cap.jsonl",
        purpose: "batch",
        content: format!("{{\"note\":\"{}\"}}\n", "g".repeat(36_000)),
    })?;
    assert!(oversized_file_bytes.len() > 32768);
    let reject_file_resp = client
        .post(format!("{custom_base}/v1/files"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(oversized_file_bytes)
        .send()
        .await?;
    assert_eq!(reject_file_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    custom_server.abort();
    Ok(())
}

#[tokio::test]
async fn http_ten_turn_sse_multiturn_prefix_cache_and_tenant_isolation() -> TestResult {
    prism_engine::loader::pull::ensure_rustls_provider();
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("multiturn-model");
    std::fs::create_dir_all(&model_dir)?;
    write_qwen3_test_model(&model_dir, 512)?;
    let pool = load_qwen3_pool(&model_dir, "mt-qwen", 512)?;

    let state = AppState::new(Arc::clone(&pool), 2, 16, 5_000);
    let (base, server) = spawn_server(state).await?;
    let client = reqwest::Client::new();

    let mut history: Vec<ChatMessageDto> = Vec::with_capacity(20);
    let mut prev_cached = 0_usize;
    let mut prev_prompt = 0_usize;
    let mut turn10_prompt_messages: Option<Vec<ChatMessageDto>> = None;

    for turn in 0..10_usize {
        let user_letter = (b'a' + (turn % 26) as u8) as char;
        history.push(ChatMessageDto {
            role: "user".to_owned(),
            content: format!("{user_letter} {}", "c d e f ".repeat(2)),
        });
        if turn == 9 {
            turn10_prompt_messages = Some(history.clone());
        }

        let (assistant_text, usage) =
            send_sse_chat(&client, &base, Some("session-alpha"), "mt-qwen", &history).await?;
        assert!(
            !assistant_text.is_empty(),
            "turn {} produced empty assistant content",
            turn + 1
        );
        assert!(usage.completion_tokens > 0);
        assert_eq!(
            usage.total_tokens,
            usage.prompt_tokens + usage.completion_tokens
        );
        assert!(
            usage.prompt_tokens > prev_prompt,
            "turn {}: prompt_tokens {} did not grow over {prev_prompt}",
            turn + 1,
            usage.prompt_tokens
        );
        prev_prompt = usage.prompt_tokens;

        let cached_tokens = usage
            .prompt_tokens_details
            .as_ref()
            .ok_or("missing prompt_tokens_details in SSE usage")?
            .cached_tokens;
        if turn == 0 {
            assert_eq!(cached_tokens, 0, "Turn 1 cold request must have 0 cached_tokens");
        } else {
            assert!(
                cached_tokens > prev_cached,
                "Turn {}: expected monotonic cached_tokens > {prev_cached}, got {cached_tokens}",
                turn + 1
            );
            assert!(
                cached_tokens < usage.prompt_tokens,
                "Turn {}: cached_tokens ({cached_tokens}) must stay below prompt_tokens ({})",
                turn + 1,
                usage.prompt_tokens
            );
            prev_cached = cached_tokens;
        }

        history.push(ChatMessageDto {
            role: "assistant".to_owned(),
            content: assistant_text,
        });
    }

    let turn10_msgs = turn10_prompt_messages.ok_or("missing Turn 10 prompt snapshot")?;

    // Under default LoopbackShared policy, omitting X-Prism-Cache-Salt never leaks session-alpha
    // (attempt 1 cached_tokens == 0), while attempt 2 hits loopback:shared (cached_tokens > 0).
    let (_, lb_1_usage) =
        send_sse_chat(&client, &base, None, "mt-qwen", &turn10_msgs).await?;
    let lb_1_cached = lb_1_usage
        .prompt_tokens_details
        .as_ref()
        .ok_or("missing prompt_tokens_details on loopback attempt 1")?
        .cached_tokens;
    assert_eq!(
        lb_1_cached, 0,
        "loopback attempt 1 without X-Prism-Cache-Salt must not leak session-alpha's cache"
    );
    let (_, lb_2_usage) =
        send_sse_chat(&client, &base, None, "mt-qwen", &turn10_msgs).await?;
    let lb_2_cached = lb_2_usage
        .prompt_tokens_details
        .as_ref()
        .ok_or("missing prompt_tokens_details on loopback attempt 2")?
        .cached_tokens;
    assert!(
        lb_2_cached > 0,
        "loopback attempt 2 under default LoopbackShared policy must hit prefix cache"
    );

    // Under explicit RequestLocal policy, anonymous requests remain strictly uncached (cached_tokens == 0).
    let rl_state = AppState::new(Arc::clone(&pool), 2, 16, 5_000)
        .with_default_salt_policy(DefaultSaltPolicy::RequestLocal);
    let (rl_base, rl_server) = spawn_server(rl_state).await?;
    for attempt in 1..=2 {
        let (_, anon_usage) =
            send_sse_chat(&client, &rl_base, None, "mt-qwen", &turn10_msgs).await?;
        let anon_cached = anon_usage
            .prompt_tokens_details
            .as_ref()
            .ok_or("missing prompt_tokens_details on request-local response")?
            .cached_tokens;
        assert_eq!(
            anon_cached, 0,
            "RequestLocal attempt {attempt} without X-Prism-Cache-Salt must have cached_tokens == 0"
        );
    }
    rl_server.abort();

    // Distinct cache salt `session-beta` must be strictly isolated from `session-alpha`.
    let (beta_t1_text, beta_t1_usage) =
        send_sse_chat(&client, &base, Some("session-beta"), "mt-qwen", &turn10_msgs).await?;
    let beta_t1_cached = beta_t1_usage
        .prompt_tokens_details
        .as_ref()
        .ok_or("missing prompt_tokens_details on session-beta response")?
        .cached_tokens;
    assert_eq!(
        beta_t1_cached, 0,
        "session-beta must not reuse session-alpha prefix cache"
    );

    // Confirm session-beta builds its own isolated cache while session-alpha retains its own.
    let mut beta_follow_up = turn10_msgs;
    beta_follow_up.push(ChatMessageDto {
        role: "assistant".to_owned(),
        content: beta_t1_text,
    });
    beta_follow_up.push(ChatMessageDto {
        role: "user".to_owned(),
        content: "x y z".to_owned(),
    });
    let (_, beta_t2_usage) = send_sse_chat(
        &client,
        &base,
        Some("session-beta"),
        "mt-qwen",
        &beta_follow_up,
    )
    .await?;
    let beta_t2_cached = beta_t2_usage
        .prompt_tokens_details
        .as_ref()
        .ok_or("missing prompt_tokens_details on session-beta follow-up")?
        .cached_tokens;
    assert!(
        beta_t2_cached > 0,
        "session-beta Turn 2 should hit its own isolated prefix cache"
    );

    history.push(ChatMessageDto {
        role: "user".to_owned(),
        content: "w v u".to_owned(),
    });
    let (_, alpha_t11_usage) =
        send_sse_chat(&client, &base, Some("session-alpha"), "mt-qwen", &history).await?;
    let alpha_t11_cached = alpha_t11_usage
        .prompt_tokens_details
        .as_ref()
        .ok_or("missing prompt_tokens_details on session-alpha Turn 11")?
        .cached_tokens;
    assert!(
        alpha_t11_cached > prev_cached,
        "session-alpha Turn 11 cached_tokens ({alpha_t11_cached}) should continue growing past Turn 10 ({prev_cached})"
    );

    server.abort();
    Ok(())
}
