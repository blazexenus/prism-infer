//! `prism embed` and `prism rerank` retrieval subcommands (hybrid HTTP / InProcess).

use std::io::{IsTerminal, Read};

use clap::Args;
use prism_protocol::{EngineSubmitEnvelope, ModelTaskKind};

use crate::app::config::{parse_backend, parse_quantization};

use super::client_dto::{
    ClientEnvelopeHeaders, EmbedClientItem, EmbedClientRequest, EmbedClientResponse,
    EmbedUsageClientDto, RerankClientRequest, RerankClientResponse, RerankResultClientItem,
};
use super::format::{print_json, render_table};
use super::{CliContext, CliError, ResolvedTarget};

const PREVIEW_DIMS: usize = 6;
const DOC_PREVIEW_CHARS: usize = 64;

#[derive(Debug, Clone, Args)]
pub struct EmbedArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path.
    pub target: String,
    /// Input text(s) to embed (reads stdin when omitted).
    pub input: Vec<String>,
    /// Optional Matryoshka output vector dimension truncation.
    #[arg(long)]
    pub dimensions: Option<usize>,
    /// Hardware acceleration backend for local in-process runs.
    #[arg(long, default_value = "auto")]
    pub backend: String,
    /// Quantization mode for local in-process runs.
    #[arg(long, default_value = "auto")]
    pub quantization: String,
    /// Disable L3 disk cache for this request.
    #[arg(long, default_value_t = false)]
    pub no_disk_cache: bool,
}

#[derive(Debug, Clone, Args)]
pub struct RerankArgs {
    /// Model ID on daemon or local `.gguf` / `.prism` / Safetensors path.
    pub target: String,
    /// Query string to score documents against.
    #[arg(long)]
    pub query: String,
    /// Candidate documents (if omitted, reads newline-delimited documents from stdin).
    pub documents: Vec<String>,
    /// Optional limit on top-scoring documents returned.
    #[arg(long)]
    pub top_n: Option<usize>,
    /// Hardware acceleration backend for local in-process runs.
    #[arg(long, default_value = "auto")]
    pub backend: String,
    /// Quantization mode for local in-process runs.
    #[arg(long, default_value = "auto")]
    pub quantization: String,
    /// Disable L3 disk cache for this request.
    #[arg(long, default_value_t = false)]
    pub no_disk_cache: bool,
}

pub async fn execute_embed(ctx: &CliContext, args: EmbedArgs) -> Result<(), CliError> {
    let inputs = resolve_embed_inputs(&args.input)?;
    let resp = match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let accel = parse_backend(&args.backend)?;
            let quant = parse_quantization(&args.quantization)?;
            let (engine, model_id) = ctx.init_in_process(
                &local,
                accel,
                ModelTaskKind::Embedding,
                quant,
                None,
            )?;
            let dims = args.dimensions;
            let no_disk = args.no_disk_cache;
            tokio::task::spawn_blocking(move || {
                let env = EngineSubmitEnvelope {
                    no_disk_cache: no_disk,
                    ..EngineSubmitEnvelope::default()
                };
                let mut items = Vec::with_capacity(inputs.len());
                let mut total_tokens = 0usize;
                for (index, text) in inputs.iter().enumerate() {
                    let (embedding, toks) =
                        engine.embed_with_envelope(&model_id, text, dims, &env)?;
                    total_tokens += toks;
                    items.push(EmbedClientItem {
                        object: "embedding".to_owned(),
                        index,
                        embedding,
                    });
                }
                Ok::<_, CliError>(EmbedClientResponse {
                    object: "list".to_owned(),
                    model: model_id,
                    data: items,
                    usage: EmbedUsageClientDto {
                        prompt_tokens: total_tokens,
                        total_tokens,
                    },
                })
            })
            .await
            .map_err(|e| CliError::runtime(format!("embed worker join error: {e}")))??
        }
        ResolvedTarget::Http { model_id, .. } => {
            let client = ctx.http_client()?;
            client
                .embed(
                    &EmbedClientRequest {
                        model: model_id,
                        input: inputs,
                        dimensions: args.dimensions,
                    },
                    &ClientEnvelopeHeaders {
                        cache_salt: None,
                        no_disk_cache: args.no_disk_cache,
                    },
                )
                .await?
        }
    };

    if ctx.json {
        return print_json(&resp);
    }

    let style = ctx.style();
    let rows: Vec<Vec<String>> = resp
        .data
        .iter()
        .map(|item| {
            let preview: Vec<String> = item
                .embedding
                .iter()
                .take(PREVIEW_DIMS)
                .map(|v| format!("{v:.4}"))
                .collect();
            let suffix = if item.embedding.len() > PREVIEW_DIMS {
                ", ..."
            } else {
                ""
            };
            vec![
                item.index.to_string(),
                item.embedding.len().to_string(),
                format!("[{}{}]", preview.join(", "), suffix),
            ]
        })
        .collect();
    println!(
        "{} {} · prompt_tokens={}",
        style.bold("prism embed"),
        style.bold(&resp.model),
        resp.usage.prompt_tokens
    );
    print!(
        "{}",
        render_table(
            &["INDEX", "DIMS", "VECTOR_PREVIEW"],
            &rows,
            &[true, true, false],
            style,
        )
    );
    Ok(())
}

pub async fn execute_rerank(ctx: &CliContext, args: RerankArgs) -> Result<(), CliError> {
    if args.query.trim().is_empty() {
        return Err(CliError::usage("--query must not be empty"));
    }
    let docs = resolve_rerank_docs(&args.documents)?;
    let query = args.query;
    let top_n = args.top_n;

    let resp = match ctx.resolve_target(&args.target) {
        ResolvedTarget::InProcess(local) => {
            let accel = parse_backend(&args.backend)?;
            let quant = parse_quantization(&args.quantization)?;
            let (engine, model_id) = ctx.init_in_process(
                &local,
                accel,
                ModelTaskKind::Rerank,
                quant,
                None,
            )?;
            let q_clone = query.clone();
            let docs_clone = docs.clone();
            let no_disk = args.no_disk_cache;
            tokio::task::spawn_blocking(move || {
                let env = EngineSubmitEnvelope {
                    no_disk_cache: no_disk,
                    ..EngineSubmitEnvelope::default()
                };
                let mut results = Vec::with_capacity(docs_clone.len());
                let mut total_tokens = 0usize;
                for (index, doc) in docs_clone.iter().enumerate() {
                    let (score, toks) =
                        engine.rerank_with_envelope(&model_id, &q_clone, doc, &env)?;
                    if !score.is_finite() {
                        return Err(CliError::runtime(format!(
                            "rerank produced non-finite score for document {index}"
                        )));
                    }
                    total_tokens += toks;
                    results.push(RerankResultClientItem {
                        index,
                        relevance_score: score,
                    });
                }
                results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
                if let Some(n) = top_n
                    && n > 0
                    && n < results.len()
                {
                    results.truncate(n);
                }
                Ok::<_, CliError>(RerankClientResponse {
                    model: model_id,
                    results,
                    usage: EmbedUsageClientDto {
                        prompt_tokens: total_tokens,
                        total_tokens,
                    },
                })
            })
            .await
            .map_err(|e| CliError::runtime(format!("rerank worker join error: {e}")))??
        }
        ResolvedTarget::Http { model_id, .. } => {
            let client = ctx.http_client()?;
            client
                .rerank(
                    &RerankClientRequest {
                        model: model_id,
                        query,
                        documents: docs.clone(),
                        top_n,
                    },
                    &ClientEnvelopeHeaders {
                        cache_salt: None,
                        no_disk_cache: args.no_disk_cache,
                    },
                )
                .await?
        }
    };

    if ctx.json {
        return print_json(&resp);
    }

    let style = ctx.style();
    let rows: Vec<Vec<String>> = resp
        .results
        .iter()
        .enumerate()
        .map(|(rank, item)| {
            let doc_preview = docs
                .get(item.index)
                .map(|d| truncate_chars(d, DOC_PREVIEW_CHARS))
                .unwrap_or_default();
            vec![
                (rank + 1).to_string(),
                item.index.to_string(),
                format!("{:.6}", item.relevance_score),
                doc_preview,
            ]
        })
        .collect();
    println!(
        "{} {} · prompt_tokens={}",
        style.bold("prism rerank"),
        style.bold(&resp.model),
        resp.usage.prompt_tokens
    );
    print!(
        "{}",
        render_table(
            &["RANK", "DOC_IDX", "SCORE", "DOCUMENT"],
            &rows,
            &[true, true, true, false],
            style,
        )
    );
    Ok(())
}

fn resolve_embed_inputs(positional: &[String]) -> Result<Vec<String>, CliError> {
    if !positional.is_empty() {
        return Ok(positional.to_vec());
    }
    if !std::io::stdin().is_terminal() {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            return Ok(vec![trimmed.to_owned()]);
        }
    }
    Err(CliError::usage(
        "at least one input text is required (pass positional text or pipe stdin)",
    ))
}

fn resolve_rerank_docs(positional: &[String]) -> Result<Vec<String>, CliError> {
    if !positional.is_empty() {
        return Ok(positional.to_vec());
    }
    if !std::io::stdin().is_terminal() {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        let docs: Vec<String> = buf
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        if !docs.is_empty() {
            return Ok(docs);
        }
    }
    Err(CliError::usage(
        "at least one document is required (pass positional docs or newline-delimited stdin)",
    ))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let single_line = s.replace(['\r', '\n'], " ");
    let mut chars = single_line.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}
