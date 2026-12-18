//! Interactive zero-disk-history `rustyline` REPL (`prism chat`).


#[path = "repl_export.rs"]
mod repl_export;
#[cfg(test)]
#[path = "repl_tests.rs"]
mod tests;

use std::path::Path;

use prism_engine::facade::InProcessEngine;
use prism_protocol::{KvCacheDtype, ModelTaskKind, QuantizationMode};
use rustyline::error::ReadlineError;
use rustyline::history::MemHistory;

use crate::app::config::{build_cli_model_spec, parse_backend, parse_quantization};

use super::client::PrismHttpClient;
use super::client_dto::RichClientChatMessage;
use super::format::MonoStyle;
use super::run::{
    ChatArgs, MutableParams, TurnOutcome, run_http_turn, run_in_process_turn,
};
use super::{CliContext, CliError, ResolvedTarget, detect_local_model_path};

const REPL_PROMPT: &str = "> ";
const REPL_CONT_PROMPT: &str = "... ";

#[derive(Debug, Default)]
struct SessionStats {
    turns: usize,
    total_prompt_tokens: usize,
    total_completion_tokens: usize,
    last_ttft_ms: Option<f64>,
    last_elapsed_ms: Option<f64>,
    last_decode_tok_s: Option<f64>,
}

enum ChatBackend {
    InProcess {
        engine: InProcessEngine,
        model_id: String,
        kv_cache_dtype: KvCacheDtype,
        quantization: QuantizationMode,
        max_model_len: Option<u32>,
    },
    Http {
        client: PrismHttpClient,
        model_id: String,
    },
}

impl ChatBackend {
    fn model_id(&self) -> &str {
        match self {
            Self::InProcess { model_id, .. } | Self::Http { model_id, .. } => model_id,
        }
    }
}

use self::repl_export::{RecordedTurn, SaveFormat, apply_param_updates, export_chat_history};

pub async fn execute_chat(ctx: &CliContext, args: ChatArgs) -> Result<(), CliError> {
    let style = ctx.style();
    let mut backend = match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let accel = parse_backend(&args.chat.backend)?;
            let quant = parse_quantization(&args.chat.quantization)?;
            let kv_dtype = KvCacheDtype::from(args.chat.kv_cache_dtype);
            let (engine, model_id) = ctx.init_in_process_with_kv_dtype(
                &local,
                accel,
                ModelTaskKind::Chat,
                quant,
                kv_dtype,
                args.chat.max_model_len,
            )?;
            ChatBackend::InProcess {
                engine,
                model_id,
                kv_cache_dtype: kv_dtype,
                quantization: quant,
                max_model_len: args.chat.max_model_len,
            }
        }
        ResolvedTarget::Http { model_id, .. } => {
            let client = ctx.http_client()?;
            let _ = client.healthz().await?;
            ChatBackend::Http { client, model_id }
        }
    };

    let model_label = match &backend {
        ChatBackend::InProcess { model_id, .. } => format!("{model_id} (in-process)"),
        ChatBackend::Http { client, model_id } => format!("{model_id} ({})", client.base_url()),
    };
    println!(
        "{} {}",
        style.bold("prism chat"),
        style.dim(&format!(
            "· {model_label} · /help for commands, \"\"\" for multiline"
        ))
    );

    let rl_cfg = rustyline::Config::builder().auto_add_history(true).build();
    let mem_history = MemHistory::with_config(&rl_cfg);
    let mut rl = rustyline::Editor::<(), MemHistory>::with_history(rl_cfg, mem_history)
        .map_err(|e| CliError::runtime(format!("failed to initialize REPL editor: {e}")))?;

    let initial_params = MutableParams::from_args(&args.chat)?;
    let mut params = initial_params.clone();
    let mut system_prompt = args
        .chat
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut history: Vec<RecordedTurn> = Vec::new();
    let mut stats = SessionStats::default();

    loop {
        let prompt_str = style.bold(REPL_PROMPT);
        let (next_rl, read_res) = tokio::task::spawn_blocking(move || {
            let res = rl.readline(&prompt_str);
            (rl, res)
        })
        .await
        .map_err(|e| CliError::runtime(format!("REPL task join failed: {e}")))?;
        rl = next_rl;

        let line = match read_res {
            Ok(l) => l,
            Err(ReadlineError::Interrupted) => {
                println!("{}", style.dim("^C"));
                continue;
            }
            Err(ReadlineError::Eof) => break,
            Err(err) => return Err(CliError::runtime(format!("REPL input error: {err}"))),
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let input = if let Some(after_open) = trimmed.strip_prefix("\"\"\"") {
            match read_multiline(&mut rl, after_open, style).await? {
                Some(Some(block)) => block,
                Some(None) => continue,
                None => break,
            }
        } else if trimmed.starts_with('/') {
            let mut session = ReplSessionState {
                system_prompt: &mut system_prompt,
                history: &mut history,
                params: &mut params,
                initial_params: &initial_params,
                stats: &stats,
            };
            if !handle_slash_command(trimmed, &mut backend, &mut session, style).await
            {
                break;
            }
            continue;
        } else {
            line
        };

        if input.trim().is_empty() {
            continue;
        }

        history.push(RecordedTurn {
            message: RichClientChatMessage::text("user", input),
            reasoning_content: None,
        });
        let mut req_msgs = Vec::with_capacity(history.len() + 1);
        if let Some(sys) = &system_prompt {
            req_msgs.push(RichClientChatMessage::text("system", sys.clone()));
        }
        req_msgs.extend(history.iter().map(|t| t.message.clone()));

        let outcome = match &backend {
            ChatBackend::InProcess {
                engine, model_id, ..
            } => run_in_process_turn(engine, model_id, &req_msgs, &params, true, style).await?,
            ChatBackend::Http { client, model_id } => {
                run_http_turn(client, model_id, &req_msgs, &params, true, style).await?
            }
        };

        match outcome {
            TurnOutcome::Interrupted { partial_content } => {
                println!("\n{}", style.dim("[interrupted]"));
                if partial_content.trim().is_empty() {
                    let _ = history.pop();
                } else {
                    history.push(RecordedTurn {
                        message: RichClientChatMessage::text("assistant", partial_content),
                        reasoning_content: None,
                    });
                }
            }
            TurnOutcome::Completed {
                content,
                reasoning_content,
                prompt_tokens,
                completion_tokens,
                ttft_ms,
                elapsed_ms,
                ..
            } => {
                history.push(RecordedTurn {
                    message: RichClientChatMessage::text("assistant", content),
                    reasoning_content,
                });
                stats.turns += 1;
                stats.total_prompt_tokens += prompt_tokens;
                stats.total_completion_tokens += completion_tokens;
                stats.last_ttft_ms = ttft_ms;
                stats.last_elapsed_ms = Some(elapsed_ms);
                stats.last_decode_tok_s = (elapsed_ms > 0.0)
                    .then(|| (completion_tokens as f64) / (elapsed_ms / 1000.0));
            }
        }
    }
    Ok(())
}

async fn read_multiline(
    rl: &mut rustyline::Editor<(), MemHistory>,
    first_rest: &str,
    style: MonoStyle,
) -> Result<Option<Option<String>>, CliError> {
    if let Some(idx) = first_rest.find("\"\"\"") {
        return Ok(Some(Some(first_rest[..idx].to_owned())));
    }
    let mut lines = Vec::new();
    if !first_rest.is_empty() {
        lines.push(first_rest.to_owned());
    }
    loop {
        let mut owned = std::mem::replace(
            rl,
            rustyline::Editor::<(), MemHistory>::with_history(
                rustyline::Config::builder().auto_add_history(true).build(),
                MemHistory::new(),
            )
            .map_err(|e| CliError::runtime(format!("REPL swap failed: {e}")))?,
        );
        let cont_prompt = style.dim(REPL_CONT_PROMPT);
        let (back, res) = tokio::task::spawn_blocking(move || {
            let r = owned.readline(&cont_prompt);
            (owned, r)
        })
        .await
        .map_err(|e| CliError::runtime(format!("REPL task join failed: {e}")))?;
        *rl = back;

        match res {
            Ok(next_line) => {
                if let Some(idx) = next_line.find("\"\"\"") {
                    let prefix = &next_line[..idx];
                    if !prefix.is_empty() {
                        lines.push(prefix.to_owned());
                    }
                    return Ok(Some(Some(lines.join("\n"))));
                }
                lines.push(next_line);
            }
            Err(ReadlineError::Interrupted) => {
                println!("{}", style.dim("[multiline cancelled]"));
                return Ok(Some(None));
            }
            Err(ReadlineError::Eof) => return Ok(None),
            Err(err) => return Err(CliError::runtime(format!("REPL input error: {err}"))),
        }
    }
}

struct ReplSessionState<'a> {
    system_prompt: &'a mut Option<String>,
    history: &'a mut Vec<RecordedTurn>,
    params: &'a mut MutableParams,
    initial_params: &'a MutableParams,
    stats: &'a SessionStats,
}

async fn handle_slash_command(
    cmd_line: &str,
    backend: &mut ChatBackend,
    session: &mut ReplSessionState<'_>,
    style: MonoStyle,
) -> bool {
    let system_prompt = &mut *session.system_prompt;
    let history = &mut *session.history;
    let params = &mut *session.params;
    let initial_params = session.initial_params;
    let stats = session.stats;
    let mut parts = cmd_line.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().map(str::trim).unwrap_or("");

    match cmd {
        "/exit" | "/quit" => return false,
        "/help" => {
            println!("{}", style.bold("REPL commands:"));
            println!("  /help                 Show this help");
            println!("  /clear                Clear conversation history");
            println!("  /model [ID|PATH]      Show/list available models or switch target model");
            println!("  /save <PATH>          Export session history (.md or .json)");
            println!("  /system [TEXT|clear]  Show, set, or clear system prompt");
            println!("  /think [on|off|auto]  Toggle or set thinking mode");
            println!("  /params [reset|k=v]   Show or update sampling parameters");
            println!("  /stats                Show session token & latency metrics");
            println!("  /exit                 Exit REPL");
            println!("  \"\"\"                   Start/end multiline input block");
        }
        "/clear" => {
            history.clear();
            println!("{}", style.dim("conversation history cleared"));
        }
        "/model" => {
            handle_model_command(arg, backend, style).await;
        }
        "/save" => {
            if arg.is_empty() {
                println!("usage: /save <path.md|path.json>");
            } else {
                match export_chat_history(
                    Path::new(arg),
                    backend.model_id(),
                    system_prompt.as_deref(),
                    history,
                ) {
                    Ok((fmt, count)) => {
                        let label = match fmt {
                            SaveFormat::Json => "JSON",
                            SaveFormat::Markdown => "Markdown",
                        };
                        println!(
                            "{}",
                            style.dim(&format!("saved {count} message(s) as {label} to {arg}"))
                        );
                    }
                    Err(err) => println!("failed to save session: {err}"),
                }
            }
        }
        "/system" => {
            if arg.is_empty() {
                println!("system: {}", system_prompt.as_deref().unwrap_or("<none>"));
            } else if arg.eq_ignore_ascii_case("clear") || arg.eq_ignore_ascii_case("off") {
                *system_prompt = None;
                println!("{}", style.dim("system prompt cleared"));
            } else {
                *system_prompt = Some(arg.to_owned());
                println!("{}", style.dim("system prompt updated"));
            }
        }
        "/think" => {
            params.enable_thinking = match arg.to_ascii_lowercase().as_str() {
                "" => Some(!params.enable_thinking.unwrap_or(false)),
                "on" | "true" | "1" => Some(true),
                "off" | "false" | "0" => Some(false),
                "auto" => None,
                other => {
                    println!("unknown /think option '{other}' (expected on|off|auto)");
                    return true;
                }
            };
            println!("think: {:?}", params.enable_thinking);
        }
        "/params" => {
            if arg.is_empty() {
                println!(
                    "temperature={:?} top_p={:?} top_k={:?} min_p={:?} repeat_penalty={:?} max_tokens={:?} seed={:?} think={:?}",
                    params.temperature,
                    params.top_p,
                    params.top_k,
                    params.min_p,
                    params.repeat_penalty,
                    params.max_tokens,
                    params.seed,
                    params.enable_thinking
                );
            } else if arg.eq_ignore_ascii_case("reset") {
                *params = initial_params.clone();
                println!("{}", style.dim("sampling parameters reset"));
            } else {
                apply_param_updates(arg, params);
            }
        }
        "/stats" => {
            println!(
                "turns={} prompt_tokens={} completion_tokens={} last_ttft_ms={:.1?} last_elapsed_ms={:.1?} last_decode_tok_s={:.1?}",
                stats.turns,
                stats.total_prompt_tokens,
                stats.total_completion_tokens,
                stats.last_ttft_ms,
                stats.last_elapsed_ms,
                stats.last_decode_tok_s
            );
        }
        other => println!("unknown command '{other}' (type /help)"),
    }
    true
}

async fn handle_model_command(arg: &str, backend: &mut ChatBackend, style: MonoStyle) {
    match backend {
        ChatBackend::Http { client, model_id } => {
            let list = match client.list_models().await {
                Ok(l) => l,
                Err(err) => {
                    println!("failed to query daemon models: {err}");
                    return;
                }
            };
            if arg.is_empty() {
                println!("current model: {}", style.bold(model_id));
                if list.data.is_empty() {
                    println!("available models: <none>");
                } else {
                    for m in &list.data {
                        let marker = if m.id == *model_id { "*" } else { " " };
                        println!(
                            "  {marker} {}  ({:?}, {})",
                            m.id,
                            m.runtime_status,
                            m.active_backend.as_str()
                        );
                    }
                }
                return;
            }
            if list.data.iter().any(|m| m.id == arg) {
                *model_id = arg.to_owned();
                println!("{}", style.dim(&format!("switched model to {model_id}")));
            } else {
                let known: Vec<&str> = list.data.iter().map(|m| m.id.as_str()).collect();
                println!(
                    "model '{arg}' is not loaded on daemon (available: {})",
                    if known.is_empty() {
                        "<none>".to_owned()
                    } else {
                        known.join(", ")
                    }
                );
            }
        }
        ChatBackend::InProcess {
            engine,
            model_id,
            kv_cache_dtype,
            quantization,
            max_model_len,
        } => {
            let loaded = engine.list_models();
            if arg.is_empty() {
                println!("current model: {} (in-process)", style.bold(model_id));
                for m in &loaded {
                    let marker = if m.model_id == *model_id { "*" } else { " " };
                    println!("  {marker} {}  ({:?})", m.model_id, m.runtime_status);
                }
                return;
            }
            if loaded.iter().any(|m| m.model_id == arg) {
                *model_id = arg.to_owned();
                println!("{}", style.dim(&format!("switched model to {model_id}")));
                return;
            }
            if let Some(local) = detect_local_model_path(Path::new(arg)) {
                let mut spec = build_cli_model_spec(
                    &local.model_path,
                    Some(local.model_id.clone()),
                    ModelTaskKind::Chat,
                    *quantization,
                    max_model_len.unwrap_or(0),
                );
                spec.kv_cache_dtype = *kv_cache_dtype;
                let state = engine.load_model(spec, local.prism_override.as_deref());
                if state.runtime_status == prism_protocol::EngineRuntimeStatus::Failed {
                    println!("failed to load model '{}': {}", arg, state.message);
                } else {
                    *model_id = state.model_id.clone();
                    println!("{}", style.dim(&format!("switched model to {model_id}")));
                }
            } else {
                println!("model '{arg}' not found in loaded pool or local filesystem");
            }
        }
    }
}

