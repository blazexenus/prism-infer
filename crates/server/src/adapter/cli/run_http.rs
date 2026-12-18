//! HTTP turn execution and prompt resolution helpers for `prism run` and `prism chat`.

use std::io::{IsTerminal, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::super::{CliError, CliExitCode};
use super::super::client::PrismHttpClient;
use super::super::client_dto::{
    ClientStreamOptions, RichChatClientRequest, RichClientChatMessage, StreamChatSummary,
    StreamDelta,
};
use super::super::format::MonoStyle;
use super::{MutableParams, TurnOutcome};

pub(crate) async fn run_http_turn(
    client: &PrismHttpClient,
    model_id: &str,
    messages: &[RichClientChatMessage],
    params: &MutableParams,
    stream: bool,
    style: MonoStyle,
) -> Result<TurnOutcome, CliError> {
    let envelope = params.to_client_envelope();
    if !stream {
        let req = build_http_request(model_id, messages, params, false);
        let started = Instant::now();
        let resp = client.chat_completion_payload(&req, &envelope).await?;
        let first_choice = resp.choices.first();
        let content = first_choice
            .map(|c| c.message.content.clone())
            .unwrap_or_default();
        let reasoning_content = first_choice
            .and_then(|c| c.message.reasoning_content.clone())
            .filter(|s| !s.is_empty());
        return Ok(TurnOutcome::Completed {
            content,
            reasoning_content,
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
        .chat_completion_stream_payload(&req, &envelope, &cancel, |delta| match delta {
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
            reasoning_content,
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
                reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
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

pub(super) fn build_http_request(
    model_id: &str,
    messages: &[RichClientChatMessage],
    params: &MutableParams,
    stream: bool,
) -> RichChatClientRequest {
    RichChatClientRequest {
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
        response_format: params
            .response_format
            .as_ref()
            .map(|rf| rf.http.clone()),
        stream_options: stream.then_some(ClientStreamOptions {
            include_usage: true,
        }),
    }
}

pub(crate) fn resolve_run_prompt(
    positional: &[String],
    prompt_file: Option<&Path>,
) -> Result<String, CliError> {
    if let Some(path) = prompt_file {
        let content = std::fs::read_to_string(path).map_err(|e| {
            CliError::usage(format!(
                "failed to read --prompt-file '{}': {e}",
                path.display()
            ))
        })?;
        if content.trim().is_empty() {
            return Err(CliError::usage(format!(
                "--prompt-file '{}' is empty",
                path.display()
            )));
        }
        return Ok(content);
    }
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
        "prompt is required (pass prompt text, --prompt-file <PATH>, pipe via stdin, or use `prism chat`)",
    ))
}
