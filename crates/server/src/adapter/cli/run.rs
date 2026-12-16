//! `prism run` single-shot inference command and shared turn execution helpers.

use std::io::{IsTerminal, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::Args;
use prism_engine::facade::InProcessEngine;
use prism_engine::runtime::causal_lm::SamplingParams;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_protocol::{EngineSubmitEnvelope, ModelTaskKind};
use serde::Serialize;
use tokio::sync::mpsc;

use crate::app::config::{parse_backend, parse_quantization};

use super::client::PrismHttpClient;
use super::client_dto::{
    ChatClientRequest, ClientChatMessage, ClientEnvelopeHeaders, ClientStreamOptions,
    StreamChatSummary, StreamDelta,
};
use super::format::{MonoStyle, print_json};
use super::{ChatParamsArgs, CliContext, CliError, CliExitCode, ResolvedTarget};

const DEFAULT_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path.
    pub target: String,
    /// Prompt text (if omitted, reads from piped stdin).
    pub prompt: Vec<String>,
    #[command(flatten)]
    pub chat: ChatParamsArgs,
}

#[derive(Debug, Clone, Args)]
pub struct ChatArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path.
    pub target: String,
    #[command(flatten)]
    pub chat: ChatParamsArgs,
}

#[derive(Debug, Clone, Serialize)]
struct RunJsonOutput {
    model: String,
    route: &'static str,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    finish_reason: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    elapsed_ms: f64,
    tokens_per_sec: f64,
}

#[derive(Debug, Clone)]
pub(super) struct MutableParams {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub enable_thinking: Option<bool>,
    pub cache_salt: Option<String>,
    pub no_disk_cache: bool,
}

impl MutableParams {
    pub(super) fn from_args(args: &ChatParamsArgs) -> Self {
        Self {
            temperature: args.temperature,
            top_p: args.top_p,
            top_k: args.top_k,
            min_p: args.min_p,
            repeat_penalty: args.repeat_penalty,
            max_tokens: args.max_tokens,
            seed: args.seed,
            enable_thinking: args.enable_thinking(),
            cache_salt: args.cache_salt.clone(),
            no_disk_cache: args.no_disk_cache,
        }
    }

    fn to_sampling_params(&self) -> SamplingParams {
        let mut s = SamplingParams {
            max_tokens: self.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            ..SamplingParams::default()
        };
        if let Some(t) = self.temperature {
            s.temperature = t;
        }
        if let Some(p) = self.top_p {
            s.top_p = p;
        }
        if let Some(k) = self.top_k {
            s.top_k = k;
        }
        if let Some(mp) = self.min_p {
            s.min_p = mp;
        }
        if let Some(rp) = self.repeat_penalty {
            s.repetition_penalty = rp;
        }
        if let Some(seed) = self.seed {
            s.seed = seed;
        }
        s
    }

    fn to_envelope(&self) -> EngineSubmitEnvelope {
        EngineSubmitEnvelope {
            cache_salt: self.cache_salt.clone().unwrap_or_default(),
            no_disk_cache: self.no_disk_cache,
            enable_thinking: self.enable_thinking,
            top_k: self.top_k.and_then(|v| u32::try_from(v).ok()),
            min_p: self.min_p,
            repetition_penalty: self.repeat_penalty,
            ..EngineSubmitEnvelope::default()
        }
    }

    fn to_client_envelope(&self) -> ClientEnvelopeHeaders {
        ClientEnvelopeHeaders {
            cache_salt: self.cache_salt.clone(),
            no_disk_cache: self.no_disk_cache,
        }
    }
}

pub(super) enum TurnOutcome {
    Completed {
        content: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: Option<f64>,
        elapsed_ms: f64,
    },
    Interrupted {
        partial_content: String,
    },
}

pub async fn execute_run(ctx: &CliContext, args: RunArgs) -> Result<(), CliError> {
    let prompt = resolve_run_prompt(&args.prompt)?;
    let params = MutableParams::from_args(&args.chat);
    let mut messages = Vec::new();
    if let Some(sys) = args.chat.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        messages.push(ClientChatMessage {
            role: "system".to_owned(),
            content: sys.to_owned(),
        });
    }
    messages.push(ClientChatMessage {
        role: "user".to_owned(),
        content: prompt,
    });

    let style = ctx.style();
    let stream = !ctx.json && !args.chat.no_stream;
    match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let backend = parse_backend(&args.chat.backend)?;
            let quant = parse_quantization(&args.chat.quantization)?;
            let (engine, model_id) = ctx.init_in_process(
                &local,
                backend,
                ModelTaskKind::Chat,
                quant,
                args.chat.max_model_len,
            )?;
            let outcome =
                run_in_process_turn(&engine, &model_id, &messages, &params, stream, style).await?;
            finish_single_run(ctx, style, &model_id, "in_process", stream, outcome)
        }
        ResolvedTarget::Http { model_id, .. } => {
            let client = ctx.http_client()?;
            let outcome =
                run_http_turn(&client, &model_id, &messages, &params, stream, style).await?;
            finish_single_run(ctx, style, &model_id, "http", stream, outcome)
        }
    }
}

fn finish_single_run(
    ctx: &CliContext,
    style: MonoStyle,
    model_id: &str,
    route: &'static str,
    streamed: bool,
    outcome: TurnOutcome,
) -> Result<(), CliError> {
    match outcome {
        TurnOutcome::Interrupted { .. } => {
            println!();
            Err(CliError::interrupted("interrupted by user"))
        }
        TurnOutcome::Completed {
            content,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
            ..
        } => {
            if ctx.json {
                let tok_s = if elapsed_ms > 0.0 {
                    (completion_tokens as f64) / (elapsed_ms / 1000.0)
                } else {
                    0.0
                };
                print_json(&RunJsonOutput {
                    model: model_id.to_owned(),
                    route,
                    content,
                    reasoning_content: None,
                    finish_reason: "stop".to_owned(),
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    elapsed_ms,
                    tokens_per_sec: tok_s,
                })?;
            } else {
                if !streamed && !content.is_empty() {
                    println!("{content}");
                }
                if ctx.use_ansi && elapsed_ms > 0.0 {
                    let tok_s = (completion_tokens as f64) / (elapsed_ms / 1000.0);
                    let stats = format!(
                        "\n[{prompt_tokens} prompt + {completion_tokens} completion tokens · {elapsed_ms:.1} ms · {tok_s:.1} tok/s]"
                    );
                    println!("{}", style.dim(&stats));
                }
            }
            Ok(())
        }
    }
}

pub(super) async fn run_in_process_turn(
    engine: &InProcessEngine,
    model_id: &str,
    messages: &[ClientChatMessage],
    params: &MutableParams,
    stream: bool,
    _style: MonoStyle,
) -> Result<TurnOutcome, CliError> {
    let eng = engine.clone();
    let mid = model_id.to_owned();
    let msgs: Vec<ChatMessageInput> = messages
        .iter()
        .map(|m| ChatMessageInput {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect();
    let sampling = params.to_sampling_params();
    let envelope = params.to_envelope();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();

    let started = Instant::now();
    let mut handle = tokio::task::spawn_blocking(move || {
        eng.chat(&mid, &msgs, &sampling, &envelope, &worker_cancel, |piece| {
            let _ = tx.send(piece.to_owned());
        })
    });

    let mut ttft_ms: Option<f64> = None;
    let mut partial = String::new();
    let mut interrupted = false;
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    loop {
        tokio::select! {
            maybe_piece = rx.recv() => {
                match maybe_piece {
                    Some(piece) => {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        partial.push_str(&piece);
                        if stream {
                            print!("{piece}");
                            let _ = std::io::stdout().flush();
                        }
                    }
                    None => break,
                }
            }
            _ = &mut ctrl_c, if !interrupted => {
                interrupted = true;
                cancel.store(true, Ordering::Release);
            }
        }
    }

    let out = (&mut handle)
        .await
        .map_err(|e| CliError::runtime(format!("inference worker failed: {e}")))?;
    if stream && !partial.is_empty() && !interrupted {
        println!();
    }
    if interrupted {
        return Ok(TurnOutcome::Interrupted {
            partial_content: partial,
        });
    }
    let done = out?;
    if stream && partial.is_empty() && !done.text.is_empty() {
        println!("{}", done.text);
    }
    Ok(TurnOutcome::Completed {
        content: done.text,
        prompt_tokens: done.prompt_tokens,
        completion_tokens: done.completion_tokens,
        ttft_ms,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

pub(super) async fn run_http_turn(
    client: &PrismHttpClient,
    model_id: &str,
    messages: &[ClientChatMessage],
    params: &MutableParams,
    stream: bool,
    style: MonoStyle,
) -> Result<TurnOutcome, CliError> {
    let envelope = params.to_client_envelope();
    if !stream {
        let req = build_http_request(model_id, messages, params, false);
        let started = Instant::now();
        let resp = client.chat_completion(&req, &envelope).await?;
        let content = resp
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .unwrap_or_default();
        return Ok(TurnOutcome::Completed {
            content,
            prompt_tokens: resp.usage.prompt_tokens,
            completion_tokens: resp.usage.completion_tokens,
            ttft_ms: None,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let req = build_http_request(model_id, messages, params, true);
    let cancel = Arc::new(AtomicBool::new(false));
    let sig_cancel = Arc::clone(&cancel);
    let sig_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            sig_cancel.store(true, Ordering::Release);
        }
    });

    let mut in_thinking = false;
    let stream_res = client
        .chat_completion_stream(&req, &envelope, &cancel, |delta| match delta {
            StreamDelta::Reasoning(r) => {
                if !in_thinking {
                    in_thinking = true;
                    print!("{}", style.dim("<think>\n"));
                }
                print!("{}", style.dim(r));
                let _ = std::io::stdout().flush();
            }
            StreamDelta::Content(c) => {
                if in_thinking {
                    in_thinking = false;
                    print!("{}", style.dim("\n</think>\n"));
                }
                print!("{c}");
                let _ = std::io::stdout().flush();
            }
        })
        .await;
    sig_task.abort();

    match stream_res {
        Ok(StreamChatSummary {
            content,
            prompt_tokens,
            completion_tokens,
            ttft_ms,
            elapsed_ms,
            ..
        }) => {
            if !content.is_empty() || in_thinking {
                println!();
            }
            Ok(TurnOutcome::Completed {
                content,
                prompt_tokens,
                completion_tokens,
                ttft_ms,
                elapsed_ms,
            })
        }
        Err(err) if err.code == CliExitCode::Interrupted => Ok(TurnOutcome::Interrupted {
            partial_content: String::new(),
        }),
        Err(err) => Err(err),
    }
}

fn build_http_request(
    model_id: &str,
    messages: &[ClientChatMessage],
    params: &MutableParams,
    stream: bool,
) -> ChatClientRequest {
    ChatClientRequest {
        model: model_id.to_owned(),
        messages: messages.to_vec(),
        stream,
        max_tokens: params.max_tokens,
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        min_p: params.min_p,
        repetition_penalty: params.repeat_penalty,
        seed: params.seed,
        enable_thinking: params.enable_thinking,
        stream_options: stream.then_some(ClientStreamOptions {
            include_usage: true,
        }),
    }
}

fn resolve_run_prompt(positional: &[String]) -> Result<String, CliError> {
    if !positional.is_empty() {
        let joined = positional.join(" ");
        if !joined.trim().is_empty() {
            return Ok(joined);
        }
    }
    if !std::io::stdin().is_terminal() {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        if !buf.trim().is_empty() {
            return Ok(buf);
        }
    }
    Err(CliError::usage(
        "prompt is required (pass prompt text, pipe via stdin, or use `prism chat`)",
    ))
}
