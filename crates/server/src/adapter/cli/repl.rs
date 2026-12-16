//! Interactive zero-disk-history `rustyline` REPL (`prism chat`).

use prism_engine::facade::InProcessEngine;
use prism_protocol::ModelTaskKind;
use rustyline::error::ReadlineError;
use rustyline::history::MemHistory;

use crate::app::config::{parse_backend, parse_quantization};

use super::client::PrismHttpClient;
use super::client_dto::ClientChatMessage;
use super::format::MonoStyle;
use super::run::{
    ChatArgs, MutableParams, TurnOutcome, run_http_turn, run_in_process_turn,
};
use super::{CliContext, CliError, ResolvedTarget};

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
    },
    Http {
        client: PrismHttpClient,
        model_id: String,
    },
}

pub async fn execute_chat(ctx: &CliContext, args: ChatArgs) -> Result<(), CliError> {
    let style = ctx.style();
    let backend = match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let accel = parse_backend(&args.chat.backend)?;
            let quant = parse_quantization(&args.chat.quantization)?;
            let (engine, model_id) = ctx.init_in_process(
                &local,
                accel,
                ModelTaskKind::Chat,
                quant,
                args.chat.max_model_len,
            )?;
            ChatBackend::InProcess { engine, model_id }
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

    let initial_params = MutableParams::from_args(&args.chat);
    let mut params = initial_params.clone();
    let mut system_prompt = args
        .chat
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut history: Vec<ClientChatMessage> = Vec::new();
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
            if !handle_slash_command(
                trimmed,
                &mut system_prompt,
                &mut history,
                &mut params,
                &initial_params,
                &stats,
                style,
            ) {
                break;
            }
            continue;
        } else {
            line
        };

        if input.trim().is_empty() {
            continue;
        }

        history.push(ClientChatMessage {
            role: "user".to_owned(),
            content: input,
        });
        let mut req_msgs = Vec::with_capacity(history.len() + 1);
        if let Some(sys) = &system_prompt {
            req_msgs.push(ClientChatMessage {
                role: "system".to_owned(),
                content: sys.clone(),
            });
        }
        req_msgs.extend(history.iter().cloned());

        let outcome = match &backend {
            ChatBackend::InProcess { engine, model_id } => {
                run_in_process_turn(engine, model_id, &req_msgs, &params, true, style).await?
            }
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
                    history.push(ClientChatMessage {
                        role: "assistant".to_owned(),
                        content: partial_content,
                    });
                }
            }
            TurnOutcome::Completed {
                content,
                prompt_tokens,
                completion_tokens,
                ttft_ms,
                elapsed_ms,
            } => {
                history.push(ClientChatMessage {
                    role: "assistant".to_owned(),
                    content,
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

fn handle_slash_command(
    cmd_line: &str,
    system_prompt: &mut Option<String>,
    history: &mut Vec<ClientChatMessage>,
    params: &mut MutableParams,
    initial_params: &MutableParams,
    stats: &SessionStats,
    style: MonoStyle,
) -> bool {
    let mut parts = cmd_line.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().map(str::trim).unwrap_or("");

    match cmd {
        "/exit" | "/quit" => return false,
        "/help" => {
            println!("{}", style.bold("REPL commands:"));
            println!("  /help                 Show this help");
            println!("  /clear                Clear conversation history");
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

fn apply_param_updates(arg: &str, params: &mut MutableParams) {
    for token in arg.split_whitespace() {
        let Some((k, v)) = token.split_once('=') else {
            println!("invalid param '{token}' (expected key=value)");
            continue;
        };
        match k.trim() {
            "temp" | "temperature" => match v.parse::<f32>() {
                Ok(val) if val.is_finite() && val >= 0.0 => params.temperature = Some(val),
                _ => println!("invalid temperature '{v}'"),
            },
            "top_p" => match v.parse::<f32>() {
                Ok(val) if val.is_finite() && val > 0.0 && val <= 1.0 => params.top_p = Some(val),
                _ => println!("invalid top_p '{v}'"),
            },
            "top_k" => match v.parse::<usize>() {
                Ok(val) => params.top_k = Some(val),
                _ => println!("invalid top_k '{v}'"),
            },
            "min_p" => match v.parse::<f32>() {
                Ok(val) if val.is_finite() && (0.0..=1.0).contains(&val) => params.min_p = Some(val),
                _ => println!("invalid min_p '{v}'"),
            },
            "repeat_penalty" | "repetition_penalty" => match v.parse::<f32>() {
                Ok(val) if val.is_finite() && val > 0.0 => params.repeat_penalty = Some(val),
                _ => println!("invalid repeat_penalty '{v}'"),
            },
            "max_tokens" => match v.parse::<usize>() {
                Ok(val) if val > 0 => params.max_tokens = Some(val),
                _ => println!("invalid max_tokens '{v}'"),
            },
            "seed" => match v.parse::<u64>() {
                Ok(val) => params.seed = Some(val),
                _ => println!("invalid seed '{v}'"),
            },
            other => println!("unknown param '{other}'"),
        }
    }
}
