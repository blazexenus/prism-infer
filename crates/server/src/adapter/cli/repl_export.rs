//! Chat history export (`json`/`markdown`) and `/set` parameter update helpers for `prism chat`.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use super::super::CliError;
use super::super::client_dto::RichClientChatMessage;
use super::super::run::MutableParams;

#[derive(Debug, Clone)]
pub(crate) struct RecordedTurn {
    pub(crate) message: RichClientChatMessage,
    pub(crate) reasoning_content: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SavedMessageJson {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SavedSessionJson {
    model: String,
    exported_at_unix_secs: u64,
    turns: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_prompt: Option<String>,
    messages: Vec<SavedMessageJson>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SaveFormat {
    Json,
    Markdown,
}

pub(crate) fn export_chat_history(
    path: &Path,
    model_id: &str,
    system_prompt: Option<&str>,
    history: &[RecordedTurn],
) -> Result<(SaveFormat, usize), CliError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let fmt = match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("json") => SaveFormat::Json,
        _ => SaveFormat::Markdown,
    };
    let rendered = match fmt {
        SaveFormat::Json => {
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let messages: Vec<SavedMessageJson> = history
                .iter()
                .map(|t| SavedMessageJson {
                    role: t.message.role.clone(),
                    content: t.message.display_text(),
                    reasoning_content: t.reasoning_content.clone(),
                })
                .collect();
            let doc = SavedSessionJson {
                model: model_id.to_owned(),
                exported_at_unix_secs: now_secs,
                turns: history.iter().filter(|t| t.message.role == "assistant").count(),
                system_prompt: system_prompt.map(str::to_owned),
                messages,
            };
            format!("{}\n", serde_json::to_string_pretty(&doc)?)
        }
        SaveFormat::Markdown => render_chat_markdown(model_id, system_prompt, history),
    };
    std::fs::write(path, rendered)?;
    Ok((fmt, history.len()))
}

pub(crate) fn render_chat_markdown(
    model_id: &str,
    system_prompt: Option<&str>,
    history: &[RecordedTurn],
) -> String {
    let mut out = String::new();
    out.push_str("# Prism Chat Session\n\n");
    out.push_str(&format!("- Model: `{model_id}`\n"));
    out.push_str(&format!("- Messages: {}\n\n", history.len()));
    if let Some(sys) = system_prompt {
        out.push_str("## System\n\n");
        out.push_str(sys);
        out.push_str("\n\n");
    }
    for turn in history {
        let heading = match turn.message.role.as_str() {
            "user" => "User",
            "assistant" => "Assistant",
            other => other,
        };
        out.push_str(&format!("## {heading}\n\n"));
        if let Some(ref reasoning) = turn.reasoning_content
            && !reasoning.is_empty()
        {
            out.push_str("<details>\n<summary>Thinking</summary>\n\n");
            out.push_str(reasoning);
            out.push_str("\n\n</details>\n\n");
        }
        out.push_str(&turn.message.display_text());
        out.push_str("\n\n");
    }
    out
}

pub(crate) fn apply_param_updates(arg: &str, params: &mut MutableParams) {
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
