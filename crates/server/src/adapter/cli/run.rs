//! `prism run` single-shot inference command and shared turn execution helpers.


#[path = "run_http.rs"]
mod run_http;
#[path = "run_media.rs"]
mod run_media;
#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::Args;
use prism_engine::facade::InProcessEngine;
use prism_engine::frontend::{ResponseFormatDto, StructuredGrammarPlan};
use prism_engine::runtime::vision::MediaAttachment;
use prism_engine::policy::normalize_submit_envelope;
use prism_engine::runtime::causal_lm::{GenerateChatRequest, SamplingParams};
use prism_engine::runtime::tokenizer::{ChatMessageInput, StructuredChatMessage};
use prism_protocol::{EngineSubmitEnvelope, KvCacheDtype, ModelTaskKind};
use serde::Serialize;
use tokio::sync::mpsc;

use crate::app::config::{parse_backend, parse_quantization};
use crate::domain::ResponseFormatSchemaDto;

use super::client_dto::{
    ClientEnvelopeHeaders, RichClientChatMessage,
};
use super::format::{MonoStyle, print_json};
use super::{ChatParamsArgs, CliContext, CliError, ResolvedTarget};
use self::run_http::resolve_run_prompt;
pub(super) use self::run_http::run_http_turn;
use self::run_media::{build_user_message, load_media_attachments, parse_json_schema_arg};

const DEFAULT_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path.
    pub target: String,
    /// Prompt text (if omitted, reads from `--prompt-file` or piped stdin).
    pub prompt: Vec<String>,
    /// Read prompt text from a UTF-8 file instead of positional arguments.
    #[arg(long = "prompt-file", value_name = "PATH", conflicts_with = "prompt")]
    pub prompt_file: Option<PathBuf>,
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
pub(super) struct ParsedResponseFormat {
    pub engine: ResponseFormatDto,
    pub http: ResponseFormatSchemaDto,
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
    pub response_format: Option<ParsedResponseFormat>,
}

impl MutableParams {
    pub(super) fn from_args(args: &ChatParamsArgs) -> Result<Self, CliError> {
        let response_format = parse_json_schema_arg(args.json_schema.as_deref())?;
        Ok(Self {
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
            response_format,
        })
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
        reasoning_content: Option<String>,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: Option<f64>,
        elapsed_ms: f64,
    },
    Interrupted {
        partial_content: String,
    },
}

#[derive(Debug)]
enum InProcDelta {
    Reasoning(String),
    Content(String),
}

pub async fn execute_run(ctx: &CliContext, args: RunArgs) -> Result<(), CliError> {
    let prompt = resolve_run_prompt(&args.prompt, args.prompt_file.as_deref())?;
    let params = MutableParams::from_args(&args.chat)?;
    let loaded_media = load_media_attachments(&args.chat.images, &args.chat.audio)?;
    let mut messages = Vec::new();
    if let Some(sys) = args
        .chat
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        messages.push(RichClientChatMessage::text("system", sys));
    }
    messages.push(build_user_message(prompt, &loaded_media));

    let style = ctx.style();
    let stream = !ctx.json && !args.chat.no_stream;
    let task_kind = if loaded_media.is_empty() {
        ModelTaskKind::Chat
    } else {
        ModelTaskKind::ChatMultimodal
    };
    let raw_media: Vec<MediaAttachment> = loaded_media.into_iter().map(|m| m.attachment).collect();

    match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let backend = parse_backend(&args.chat.backend)?;
            let quant = parse_quantization(&args.chat.quantization)?;
            let kv_dtype = KvCacheDtype::from(args.chat.kv_cache_dtype);
            let (engine, model_id) = ctx.init_in_process_with_kv_dtype(
                &local,
                backend,
                task_kind,
                quant,
                kv_dtype,
                args.chat.max_model_len,
            )?;
            let outcome = run_in_process_turn_with_media(
                &engine,
                &model_id,
                &messages,
                &raw_media,
                &params,
                stream,
                style,
            )
            .await?;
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
            reasoning_content,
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
                    reasoning_content,
                    finish_reason: "stop".to_owned(),
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    elapsed_ms,
                    tokens_per_sec: tok_s,
                })?;
            } else {
                if !streamed {
                    if let Some(ref reasoning) = reasoning_content
                        && !reasoning.is_empty()
                    {
                        println!(
                            "{}\n{}\n{}",
                            style.dim("<think>"),
                            style.dim(reasoning),
                            style.dim("</think>")
                        );
                    }
                    if !content.is_empty() {
                        println!("{content}");
                    }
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
    messages: &[RichClientChatMessage],
    params: &MutableParams,
    stream: bool,
    style: MonoStyle,
) -> Result<TurnOutcome, CliError> {
    run_in_process_turn_with_media(engine, model_id, messages, &[], params, stream, style).await
}

pub(super) async fn run_in_process_turn_with_media(
    engine: &InProcessEngine,
    model_id: &str,
    messages: &[RichClientChatMessage],
    media: &[MediaAttachment],
    params: &MutableParams,
    stream: bool,
    style: MonoStyle,
) -> Result<TurnOutcome, CliError> {
    let eng = engine.clone();
    let mid = model_id.to_owned();
    let structured_msgs: Vec<StructuredChatMessage> = messages
        .iter()
        .map(|m| StructuredChatMessage {
            role: m.role.clone(),
            content: m.text_for_in_process(),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        })
        .collect();
    let legacy_msgs: Vec<ChatMessageInput> = structured_msgs
        .iter()
        .map(|m| ChatMessageInput {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect();
    let media_vec = media.to_vec();
    let sampling = params.to_sampling_params();
    let envelope = normalize_submit_envelope(params.to_envelope());
    let response_format = params
        .response_format
        .as_ref()
        .map(|rf| rf.engine.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let (tx, mut rx) = mpsc::unbounded_channel::<InProcDelta>();

    let started = Instant::now();
    let mut handle = tokio::task::spawn_blocking(move || {
        let model = eng.pool().get_causal(&mid)?;
        let grammar_plan = StructuredGrammarPlan::from_request(
            response_format.as_ref(),
            envelope.enable_thinking,
        )?;
        let prepared = model.prepare_chat_structured(
            &structured_msgs,
            !media_vec.is_empty(),
            grammar_plan.as_ref(),
            None,
            envelope.enable_thinking,
        )?;
        let mut parser = prepared.parser(Vec::new());
        let gen_req = GenerateChatRequest {
            messages: &legacy_msgs,
            media: &media_vec,
            params: &sampling,
            envelope: &envelope,
            cancel: &worker_cancel,
        };
        let out = model.generate_prepared_chat(
            &gen_req,
            grammar_plan.as_ref(),
            prepared,
            None,
            eng.pool().radix(),
            |piece| {
                let delta = parser.push(piece);
                if !delta.reasoning_content.is_empty() {
                    let _ = tx.send(InProcDelta::Reasoning(delta.reasoning_content));
                }
                if !delta.content.is_empty() {
                    let _ = tx.send(InProcDelta::Content(delta.content));
                }
            },
        )?;
        let tail = parser.finish();
        if !tail.reasoning_content.is_empty() {
            let _ = tx.send(InProcDelta::Reasoning(tail.reasoning_content));
        }
        if !tail.content.is_empty() {
            let _ = tx.send(InProcDelta::Content(tail.content));
        }
        Ok::<_, prism_engine::error::InferError>(out)
    });

    let mut ttft_ms: Option<f64> = None;
    let mut content_acc = String::new();
    let mut reasoning_acc = String::new();
    let mut in_thinking = false;
    let mut interrupted = false;
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    loop {
        tokio::select! {
            maybe_delta = rx.recv() => {
                match maybe_delta {
                    Some(InProcDelta::Reasoning(r)) => {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        reasoning_acc.push_str(&r);
                        if stream {
                            if !in_thinking {
                                in_thinking = true;
                                print!("{}", style.dim("<think>\n"));
                            }
                            print!("{}", style.dim(&r));
                            let _ = std::io::stdout().flush();
                        }
                    }
                    Some(InProcDelta::Content(c)) => {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        content_acc.push_str(&c);
                        if stream {
                            if in_thinking {
                                in_thinking = false;
                                print!("{}", style.dim("\n</think>\n"));
                            }
                            print!("{c}");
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
    if stream && (!content_acc.is_empty() || in_thinking) && !interrupted {
        println!();
    }
    if interrupted {
        return Ok(TurnOutcome::Interrupted {
            partial_content: content_acc,
        });
    }
    let done = out?;
    let final_content = if content_acc.is_empty() && reasoning_acc.is_empty() {
        done.text
    } else {
        content_acc
    };
    let final_reasoning = (!reasoning_acc.is_empty()).then_some(reasoning_acc);
    Ok(TurnOutcome::Completed {
        content: final_content,
        reasoning_content: final_reasoning,
        prompt_tokens: done.prompt_tokens,
        completion_tokens: done.completion_tokens,
        ttft_ms,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

