//! Zero-database local JSONL `/v1/files` and `/v1/batches` engine backed by `enterprise.batch_dir`.
//!
//! Executes batch lines sequentially via [`ModelPool`] (honoring `--mode offline-batch` when
//! active and throttling under [`VegasTtftController`] `RequestLane::Batch`), with local JSONL
//! + metadata JSON persistence and cooperative cancellation (framework-agnostic).

#[path = "batches/anthropic.rs"]
mod anthropic;
#[path = "batches/cluster.rs"]
mod cluster;

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use prism_engine::error::InferError;
use prism_engine::frontend::{
    ParsedToolCall, ResponseFormatDto, StructuredGrammarPlan,
};
use prism_engine::policy::pii::RedactSession;
use prism_engine::runtime::causal_lm::GenerateChatRequest;
use prism_engine::runtime::encoder::l2_normalize_slice;
use prism_engine::runtime::pool::ModelPool;
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::runtime::vision::mix_media_attachments_salt;
use prism_engine::scheduler::VegasTtftController;
use prism_protocol::EngineSubmitEnvelope;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, Semaphore};

use crate::app::dispatch::{
    build_responses_output_items, collect_messages_and_media, inject_openai_tools_into_messages,
    next_scoped_id, redact_chat_messages, resolve_sampling_params, restore_tool_calls,
    unix_now_secs,
};
use crate::domain::{
    BatchObject, BatchRequestCounts, ChatMessageDto, CreateBatchRequest, FileObject,
    ResponsesApiResponse, ResponsesInputDto, ResponsesReasoningDto, ResponsesTextConfigDto,
    ResponsesUsageStats, SamplingOverrides, ServerError, StopSequencesDto,
};
use crate::infra::enterprise::api_keys::ApiKeyLease;

static BATCH_ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Deserialize)]
struct BatchInputLine {
    custom_id: String,
    #[serde(default)]
    url: Option<String>,
    body: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct BatchOutputLine {
    id: String,
    custom_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    response: Option<BatchLineResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<BatchLineError>,
}

#[derive(Debug, Serialize)]
struct BatchLineResponse {
    status_code: u16,
    body: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct BatchLineError {
    code: &'static str,
    message: String,
}

#[derive(Debug, Deserialize)]
struct BatchChatBody {
    model: String,
    messages: Vec<ChatMessageDto>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopSequencesDto>,
    #[serde(default)]
    response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    tools: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct BatchResponsesBody {
    model: String,
    #[serde(default)]
    input: Option<ResponsesInputDto>,
    #[serde(default)]
    messages: Option<Vec<ChatMessageDto>>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopSequencesDto>,
    #[serde(default)]
    tools: Vec<serde_json::Value>,
    #[serde(default)]
    response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    text: Option<ResponsesTextConfigDto>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoningDto>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BatchEmbeddingInput {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct BatchEmbeddingBody {
    model: String,
    input: BatchEmbeddingInput,
    #[serde(default)]
    dimensions: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct BatchRerankBody {
    model: String,
    query: String,
    documents: Vec<String>,
    #[serde(default)]
    top_n: Option<usize>,
}

#[derive(Debug, Serialize)]
struct BatchChatChoice {
    index: usize,
    message: BatchChatAssistantMsg,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct BatchChatAssistantMsg {
    role: &'static str,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ParsedToolCall>>,
}

#[derive(Debug, Serialize)]
struct BatchUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct BatchChatResp {
    id: String,
    object: &'static str,
    model: String,
    choices: Vec<BatchChatChoice>,
    usage: BatchUsage,
}

#[derive(Debug, Serialize)]
struct BatchEmbedItem {
    object: &'static str,
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct BatchEmbedResp {
    object: &'static str,
    model: String,
    data: Vec<BatchEmbedItem>,
    usage: BatchUsage,
}

#[derive(Debug, Serialize)]
struct BatchRerankItem {
    index: usize,
    relevance_score: f32,
}

#[derive(Debug, Serialize)]
struct BatchRerankResp {
    model: String,
    results: Vec<BatchRerankItem>,
    usage: BatchUsage,
}

type ActiveCancelEntry = (Arc<AtomicBool>, Arc<Notify>);

/// Runtime execution dependencies passed when scheduling a background local batch job.
pub struct BatchDispatchContext {
    pub pool: Arc<ModelPool>,
    pub concurrency: Arc<Semaphore>,
    pub vegas: Arc<VegasTtftController>,
    pub api_key_lease: Option<ApiKeyLease>,
    pub pii_redaction: bool,
}

/// Manages local JSONL files and async batch jobs without any SQL database.
#[derive(Debug, Clone)]
pub struct BatchManager {
    root_dir: Option<PathBuf>,
    active_cancels: Arc<Mutex<HashMap<String, ActiveCancelEntry>>>,
}

impl BatchManager {
    #[must_use]
    pub fn new(batch_dir: Option<&str>) -> Self {
        let root_dir = batch_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Self {
            root_dir,
            active_cancels: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.root_dir.is_some()
    }

    fn require_dir(&self) -> Result<&Path, ServerError> {
        self.root_dir.as_deref().ok_or_else(|| {
            ServerError::BatchNotConfigured(
                "local batch storage is disabled: configure [enterprise].batch_dir in engine.toml"
                    .to_owned(),
            )
        })
    }

    fn files_dir(root: &Path) -> PathBuf {
        root.join("files")
    }

    fn batches_dir(root: &Path) -> PathBuf {
        root.join("batches")
    }

    fn file_meta_path(root: &Path, id: &str) -> PathBuf {
        Self::files_dir(root).join(format!("{id}.meta.json"))
    }

    fn file_data_path(root: &Path, id: &str) -> PathBuf {
        Self::files_dir(root).join(format!("{id}.jsonl"))
    }

    fn batch_meta_path(root: &Path, id: &str) -> PathBuf {
        Self::batches_dir(root).join(format!("{id}.meta.json"))
    }

    pub fn store_file(
        &self,
        filename: &str,
        purpose: &str,
        bytes: &[u8],
    ) -> Result<FileObject, ServerError> {
        let root = self.require_dir()?;
        let files_dir = Self::files_dir(root);
        std::fs::create_dir_all(&files_dir)?;

        let file_id = next_id("file");
        let data_path = Self::file_data_path(root, &file_id);
        let meta_path = Self::file_meta_path(root, &file_id);

        std::fs::write(&data_path, bytes)?;
        let obj = FileObject {
            id: file_id,
            object: "file".to_owned(),
            bytes: bytes.len() as u64,
            created_at: unix_now_secs(),
            filename: filename.to_owned(),
            purpose: purpose.to_owned(),
            status: "processed".to_owned(),
        };
        write_json_atomic(&meta_path, &obj)?;
        Ok(obj)
    }

    pub fn get_file(&self, file_id: &str) -> Result<FileObject, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(file_id)?;
        let path = Self::file_meta_path(root, file_id);
        read_json(&path).ok_or_else(|| ServerError::NotFound {
            code: "file_not_found",
            message: format!("file '{file_id}' not found"),
        })
    }

    pub fn read_file_content(&self, file_id: &str) -> Result<Vec<u8>, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(file_id)?;
        let path = Self::file_data_path(root, file_id);
        std::fs::read(&path).map_err(|_| ServerError::NotFound {
            code: "file_not_found",
            message: format!("file '{file_id}' not found"),
        })
    }

    pub fn create_batch(
        &self,
        req: CreateBatchRequest,
        ctx: BatchDispatchContext,
    ) -> Result<BatchObject, ServerError> {
        let root = self.require_dir()?.to_path_buf();
        validate_safe_id(&req.input_file_id)?;
        if !matches!(
            req.endpoint.as_str(),
            "/v1/chat/completions"
                | "/v1/embeddings"
                | "/v1/rerank"
                | "/v1/responses"
                | "/v1/messages"
        ) {
            return Err(ServerError::BadRequest {
                code: "unsupported_batch_endpoint",
                message: format!("unsupported batch endpoint '{}'", req.endpoint),
            });
        }
        let input_path = Self::file_data_path(&root, &req.input_file_id);
        if !input_path.is_file() {
            return Err(ServerError::NotFound {
                code: "input_file_not_found",
                message: format!("input file '{}' not found", req.input_file_id),
            });
        }

        let batches_dir = Self::batches_dir(&root);
        let files_dir = Self::files_dir(&root);
        std::fs::create_dir_all(&batches_dir)?;
        std::fs::create_dir_all(&files_dir)?;

        let total_lines = count_nonempty_lines(&input_path).unwrap_or(0);
        let batch_id = next_id("batch");
        let output_file_id = format!("file_out_{batch_id}");
        let error_file_id = format!("file_err_{batch_id}");
        let batch = BatchObject {
            id: batch_id.clone(),
            object: "batch".to_owned(),
            endpoint: req.endpoint.clone(),
            input_file_id: req.input_file_id.clone(),
            completion_window: req
                .completion_window
                .unwrap_or_else(|| "24h".to_owned()),
            status: "validating".to_owned(),
            output_file_id: Some(output_file_id.clone()),
            error_file_id: Some(error_file_id.clone()),
            created_at: unix_now_secs(),
            completed_at: None,
            cancelled_at: None,
            request_counts: BatchRequestCounts {
                total: total_lines,
                completed: 0,
                failed: 0,
            },
            metadata: req.metadata.unwrap_or_default(),
        };
        write_json_atomic(&Self::batch_meta_path(&root, &batch_id), &batch)?;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        if let Ok(mut guard) = self.active_cancels.lock() {
            guard.insert(
                batch_id.clone(),
                (Arc::clone(&cancel_flag), Arc::clone(&cancel_notify)),
            );
        }

        let cancels = Arc::clone(&self.active_cancels);
        let initial_batch = batch.clone();
        tokio::spawn(async move {
            run_batch_job(BatchJobArgs {
                root,
                batch: initial_batch,
                input_path,
                output_file_id,
                error_file_id,
                pool: ctx.pool,
                concurrency: ctx.concurrency,
                vegas: ctx.vegas,
                api_key_lease: ctx.api_key_lease,
                pii_redaction: ctx.pii_redaction,
                cancel_flag,
                cancel_notify,
                cancels,
            })
            .await;
        });

        Ok(batch)
    }

    pub fn get_batch(&self, batch_id: &str) -> Result<BatchObject, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(batch_id)?;
        read_json(&Self::batch_meta_path(root, batch_id)).ok_or_else(|| ServerError::NotFound {
            code: "batch_not_found",
            message: format!("batch '{batch_id}' not found"),
        })
    }

    pub fn cancel_batch(&self, batch_id: &str) -> Result<BatchObject, ServerError> {
        let root = self.require_dir()?;
        validate_safe_id(batch_id)?;
        let meta_path = Self::batch_meta_path(root, batch_id);
        let mut batch: BatchObject =
            read_json(&meta_path).ok_or_else(|| ServerError::NotFound {
                code: "batch_not_found",
                message: format!("batch '{batch_id}' not found"),
            })?;
        if let Ok(guard) = self.active_cancels.lock()
            && let Some((flag, notify)) = guard.get(batch_id)
        {
            flag.store(true, Ordering::Release);
            notify.notify_waiters();
            if matches!(batch.status.as_str(), "validating" | "in_progress") {
                batch.status = "cancelling".to_owned();
                let _ = write_json_atomic(&meta_path, &batch);
            }
            return Ok(batch);
        }
        if !matches!(batch.status.as_str(), "completed" | "failed" | "cancelled") {
            batch.status = "cancelled".to_owned();
            batch.cancelled_at = Some(unix_now_secs());
            let _ = write_json_atomic(&meta_path, &batch);
        }
        Ok(batch)
    }
}

struct BatchJobArgs {
    root: PathBuf,
    batch: BatchObject,
    input_path: PathBuf,
    output_file_id: String,
    error_file_id: String,
    pool: Arc<ModelPool>,
    concurrency: Arc<Semaphore>,
    vegas: Arc<VegasTtftController>,
    api_key_lease: Option<ApiKeyLease>,
    pii_redaction: bool,
    cancel_flag: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    cancels: Arc<Mutex<HashMap<String, ActiveCancelEntry>>>,
}

struct BatchExecutionCleanup {
    root: PathBuf,
    meta_path: PathBuf,
    output_file_id: String,
    out_path: PathBuf,
    error_file_id: String,
    err_path: PathBuf,
    out_writer: Option<File>,
    err_writer: Option<File>,
    api_key_lease: Option<ApiKeyLease>,
    cancels: Arc<Mutex<HashMap<String, ActiveCancelEntry>>>,
}

impl BatchExecutionCleanup {
    fn finish(mut self, batch: &mut BatchObject, status: &str) {
        if let Some(mut w) = self.out_writer.take() {
            let _ = w.flush();
        }
        if let Some(mut w) = self.err_writer.take() {
            let _ = w.flush();
        }
        drop(self.api_key_lease.take());
        batch.status = status.to_owned();
        if status == "cancelled" {
            batch.cancelled_at = Some(unix_now_secs());
        } else if status == "completed" {
            batch.completed_at = Some(unix_now_secs());
        }
        let _ = write_json_atomic(&self.meta_path, batch);
        finalize_batch_file_meta(&self.root, &self.output_file_id, &self.out_path);
        finalize_batch_file_meta(&self.root, &self.error_file_id, &self.err_path);
        cleanup_cancel_entry(&self.cancels, &batch.id);
    }
}

async fn run_batch_job(args: BatchJobArgs) {
    let BatchJobArgs {
        root,
        mut batch,
        input_path,
        output_file_id,
        error_file_id,
        pool,
        concurrency,
        vegas,
        api_key_lease,
        pii_redaction,
        cancel_flag,
        cancel_notify,
        cancels,
    } = args;
    let meta_path = BatchManager::batch_meta_path(&root, &batch.id);
    let out_path = BatchManager::file_data_path(&root, &output_file_id);
    let err_path = BatchManager::file_data_path(&root, &error_file_id);

    batch.status = "in_progress".to_owned();
    let _ = write_json_atomic(&meta_path, &batch);

    let out_writer = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&out_path)
        .ok();
    let err_writer = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&err_path)
        .ok();
    let mut cleanup = BatchExecutionCleanup {
        root,
        meta_path,
        output_file_id,
        out_path,
        error_file_id,
        err_path,
        out_writer,
        err_writer,
        api_key_lease,
        cancels,
    };

    let Ok(clustered_plan) = cluster::index_and_cluster_batch_lines(&input_path) else {
        cleanup.finish(&mut batch, "failed");
        return;
    };
    let Ok(mut in_file) = File::open(&input_path) else {
        cleanup.finish(&mut batch, "failed");
        return;
    };

    for entry in clustered_plan {
        if cancel_flag.load(Ordering::Acquire) {
            cleanup.finish(&mut batch, "cancelled");
            return;
        }
        let Ok(raw_line) = cluster::read_indexed_line(&mut in_file, &entry) else {
            continue;
        };
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_idx = entry.line_idx;

        let parsed_line: Result<BatchInputLine, _> = serde_json::from_str(trimmed);
        let outcome = match parsed_line {
            Ok(item) => {
                let vegas_lease = match vegas
                    .acquire_batch_lane_notified(&cancel_flag, &cancel_notify)
                    .await
                {
                    Ok(lease) => lease,
                    Err(InferError::Cancelled) => {
                        cleanup.finish(&mut batch, "cancelled");
                        return;
                    }
                    Err(_) => None,
                };
                if cancel_flag.load(Ordering::Acquire) {
                    drop(vegas_lease);
                    cleanup.finish(&mut batch, "cancelled");
                    return;
                }

                let cancelled_wait = cancel_notify.notified();
                tokio::pin!(cancelled_wait);
                cancelled_wait.as_mut().enable();
                let permit = tokio::select! {
                    res = Arc::clone(&concurrency).acquire_owned() => match res {
                        Ok(p) => p,
                        Err(_) => {
                            drop(vegas_lease);
                            cleanup.finish(&mut batch, "failed");
                            return;
                        }
                    },
                    () = cancelled_wait => {
                        drop(vegas_lease);
                        cleanup.finish(&mut batch, "cancelled");
                        return;
                    }
                };

                let endpoint = item
                    .url
                    .clone()
                    .filter(|u| !u.trim().is_empty())
                    .unwrap_or_else(|| batch.endpoint.clone());
                let pool_c = Arc::clone(&pool);
                let cancel_c = Arc::clone(&cancel_flag);
                let cid = item.custom_id.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let _vegas_lease = vegas_lease;
                    let _permit = permit;
                    execute_batch_item(&pool_c, &endpoint, item.body, pii_redaction, &cancel_c)
                })
                .await;
                match res {
                    Ok(Ok((body_val, total_tokens))) => Ok((cid, body_val, total_tokens)),
                    Ok(Err(e)) => Err((cid, e.to_string())),
                    Err(e) => Err((cid, format!("worker join error: {e}"))),
                }
            }
            Err(e) => Err((format!("line_{line_idx}"), format!("invalid jsonl line: {e}"))),
        };

        match outcome {
            Ok((custom_id, body, total_tokens)) => {
                if let Some(ref lease) = cleanup.api_key_lease {
                    lease.record_tokens(total_tokens as u64);
                }
                batch.request_counts.completed = batch.request_counts.completed.saturating_add(1);
                let rec = BatchOutputLine {
                    id: format!("batch_req_{line_idx}"),
                    custom_id,
                    response: Some(BatchLineResponse {
                        status_code: 200,
                        body,
                    }),
                    error: None,
                };
                if let (Some(w), Ok(line_json)) =
                    (&mut cleanup.out_writer, serde_json::to_string(&rec))
                {
                    let _ = writeln!(w, "{line_json}");
                }
            }
            Err((custom_id, message)) => {
                batch.request_counts.failed = batch.request_counts.failed.saturating_add(1);
                let rec = BatchOutputLine {
                    id: format!("batch_req_{line_idx}"),
                    custom_id,
                    response: None,
                    error: Some(BatchLineError {
                        code: "batch_item_failed",
                        message,
                    }),
                };
                if let (Some(w), Ok(line_json)) =
                    (&mut cleanup.err_writer, serde_json::to_string(&rec))
                {
                    let _ = writeln!(w, "{line_json}");
                }
            }
        }
        let _ = write_json_atomic(&cleanup.meta_path, &batch);
    }

    let final_status = if cancel_flag.load(Ordering::Acquire) {
        "cancelled"
    } else {
        "completed"
    };
    cleanup.finish(&mut batch, final_status);
}

fn execute_batch_item(
    pool: &ModelPool,
    endpoint: &str,
    body: serde_json::Value,
    pii_redaction: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<(serde_json::Value, usize), InferError> {
    match endpoint {
        "/v1/messages" => anthropic::execute_anthropic_batch_item(
            pool,
            body,
            pii_redaction,
            cancel,
            format!("batch:{}", next_id("req")),
        ),
        "/v1/chat/completions" => {
            let req: BatchChatBody = serde_json::from_value(body)?;
            let explicit_thinking = req.enable_thinking.or_else(|| {
                req.reasoning_effort
                    .as_deref()
                    .map(|e| !e.eq_ignore_ascii_case("none"))
            });
            let grammar_plan =
                StructuredGrammarPlan::from_request(req.response_format.as_ref(), explicit_thinking)?;
            let model = pool.get_causal(&req.model)?;
            let spec = pool.model_spec(&req.model);
            let mut pii_session = pii_redaction.then(RedactSession::new);
            let mut messages =
                Vec::with_capacity(req.messages.len() + usize::from(!req.tools.is_empty()));
            let media_attachments =
                collect_messages_and_media(req.messages, spec.as_ref(), &mut messages)?;
            redact_chat_messages(&mut messages, pii_session.as_mut());
            let native_tools = if model.tokenizer.supports_native_tools() && !req.tools.is_empty() {
                req.tools
            } else {
                inject_openai_tools_into_messages(&req.tools, &mut messages);
                Vec::new()
            };
            let params = resolve_sampling_params(
                SamplingOverrides {
                    max_tokens: req.max_tokens,
                    default_max_tokens: 512,
                    temperature: req.temperature,
                    top_p: req.top_p,
                    top_k: req.top_k,
                    min_p: req.min_p,
                    repetition_penalty: req.repetition_penalty,
                    frequency_penalty: req.frequency_penalty,
                    seed: req.seed,
                },
                spec.as_ref(),
                &model,
            );
            let mut envelope = EngineSubmitEnvelope {
                cache_salt: format!("batch:{}", next_id("req")),
                no_disk_cache: false,
                priority: -10,
                ..Default::default()
            };
            mix_media_attachments_salt(&mut envelope, &media_attachments);
            let stop_sequences = req
                .stop
                .map(StopSequencesDto::into_vec)
                .unwrap_or_default();
            let prepared = model.prepare_chat(
                &messages, !media_attachments.is_empty(), grammar_plan.as_ref(), Some(&native_tools), explicit_thinking,
            )?.request_local();
            let mut parser = prepared.parser(stop_sequences);
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut tool_calls = Vec::new();
            let stop_abort = AtomicBool::new(false);
            let gen_req = GenerateChatRequest {
                messages: &messages,
                media: &media_attachments,
                params: &params,
                envelope: &envelope,
                cancel,
            };

            let mut out = model.generate_prepared_chat(
                &gen_req,
                grammar_plan.as_ref(),
                prepared,
                Some(&stop_abort),
                pool.radix(),
                |piece| {
                    let d = parser.push(piece);
                    content.push_str(&d.content);
                    reasoning.push_str(&d.reasoning_content);
                    tool_calls.extend(d.tool_calls);
                    if d.hit_stop {
                        stop_abort.store(true, Ordering::Release);
                    }
                },
            )?;
            let tail = parser.finish();
            content.push_str(&tail.content);
            reasoning.push_str(&tail.reasoning_content);
            tool_calls.extend(tail.tool_calls);
            if let Some(sess) = pii_session.as_ref() {
                content = sess.restore_text(&content);
                reasoning = sess.restore_text(&reasoning);
                restore_tool_calls(&mut tool_calls, Some(sess));
            }
            if parser.is_stopped() {
                out.finish_reason = "stop".to_owned();
            } else if !tool_calls.is_empty() {
                out.finish_reason = "tool_calls".to_owned();
            }
            let total_tokens = out.prompt_tokens + out.completion_tokens;
            let resp = BatchChatResp {
                id: next_id("chatcmpl"),
                object: "chat.completion",
                model: req.model,
                choices: vec![BatchChatChoice {
                    index: 0,
                    message: BatchChatAssistantMsg {
                        role: "assistant",
                        content,
                        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                    },
                    finish_reason: out.finish_reason,
                }],
                usage: BatchUsage {
                    prompt_tokens: out.prompt_tokens,
                    completion_tokens: out.completion_tokens,
                    total_tokens,
                },
            };
            Ok((serde_json::to_value(resp)?, total_tokens))
        }
        "/v1/responses" => {
            let req: BatchResponsesBody = serde_json::from_value(body)?;
            let explicit_thinking = req
                .reasoning
                .as_ref()
                .and_then(|r| r.effort.as_deref())
                .map(|e| !e.eq_ignore_ascii_case("none"));
            let format_dto = req
                .response_format
                .or_else(|| req.text.and_then(|t| t.format));
            let grammar_plan =
                StructuredGrammarPlan::from_request(format_dto.as_ref(), explicit_thinking)?;
            let model = pool.get_causal(&req.model)?;
            let spec = pool.model_spec(&req.model);
            let mut pii_session = pii_redaction.then(RedactSession::new);
            let mut messages = Vec::new();
            if let Some(sys) = req.instructions
                && !sys.trim().is_empty()
            {
                messages.push(ChatMessageInput {
                    role: "system".to_owned(),
                    content: sys,
                });
            }
            let media_attachments = match (req.input, req.messages) {
                (Some(ResponsesInputDto::Text(text)), _) => {
                    messages.push(ChatMessageInput {
                        role: "user".to_owned(),
                        content: text,
                    });
                    Vec::new()
                }
                (Some(ResponsesInputDto::Messages(list)), _) | (None, Some(list)) => {
                    collect_messages_and_media(list, spec.as_ref(), &mut messages)?
                }
                (None, None) => {
                    return Err(InferError::InvalidRequest(
                        "/v1/responses batch item requires 'input' or 'messages'".to_owned(),
                    ));
                }
            };
            redact_chat_messages(&mut messages, pii_session.as_mut());
            let native_tools = if model.tokenizer.supports_native_tools() && !req.tools.is_empty() {
                req.tools
            } else {
                inject_openai_tools_into_messages(&req.tools, &mut messages);
                Vec::new()
            };
            let params = resolve_sampling_params(
                SamplingOverrides {
                    max_tokens: req.max_output_tokens.or(req.max_tokens),
                    default_max_tokens: 512,
                    temperature: req.temperature,
                    top_p: req.top_p,
                    top_k: req.top_k,
                    min_p: req.min_p,
                    repetition_penalty: req.repetition_penalty,
                    frequency_penalty: req.frequency_penalty,
                    seed: req.seed,
                },
                spec.as_ref(),
                &model,
            );
            let mut envelope = EngineSubmitEnvelope {
                cache_salt: format!("batch:{}", next_id("req")),
                no_disk_cache: false,
                priority: -10,
                ..Default::default()
            };
            mix_media_attachments_salt(&mut envelope, &media_attachments);
            let stop_sequences = req
                .stop
                .map(StopSequencesDto::into_vec)
                .unwrap_or_default();
            let prepared = model.prepare_chat(
                &messages, !media_attachments.is_empty(), grammar_plan.as_ref(), Some(&native_tools), explicit_thinking,
            )?.request_local();
            let mut parser = prepared.parser(stop_sequences);
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls = Vec::new();
            let stop_abort = AtomicBool::new(false);
            let gen_req = GenerateChatRequest {
                messages: &messages,
                media: &media_attachments,
                params: &params,
                envelope: &envelope,
                cancel,
            };

            let out = model.generate_prepared_chat(
                &gen_req,
                grammar_plan.as_ref(),
                prepared,
                Some(&stop_abort),
                pool.radix(),
                |piece| {
                    let d = parser.push(piece);
                    reasoning.push_str(&d.reasoning_content);
                    content.push_str(&d.content);
                    tool_calls.extend(d.tool_calls);
                    if d.hit_stop {
                        stop_abort.store(true, Ordering::Release);
                    }
                },
            )?;
            let tail = parser.finish();
            reasoning.push_str(&tail.reasoning_content);
            content.push_str(&tail.content);
            tool_calls.extend(tail.tool_calls);
            if let Some(sess) = pii_session.as_ref() {
                reasoning = sess.restore_text(&reasoning);
                content = sess.restore_text(&content);
                restore_tool_calls(&mut tool_calls, Some(sess));
            }
            let (created_at, resp_id) = next_scoped_id("resp", '-');
            let (_, msg_id) = next_scoped_id("msg", '-');
            let output = build_responses_output_items(&msg_id, &reasoning, &content, tool_calls);
            let total_tokens = out.prompt_tokens + out.completion_tokens;
            let dto = ResponsesApiResponse {
                id: resp_id,
                object: "response",
                created_at,
                status: "completed",
                model: req.model,
                output,
                output_text: content,
                usage: ResponsesUsageStats {
                    input_tokens: out.prompt_tokens,
                    output_tokens: out.completion_tokens,
                    total_tokens,
                },
            };
            Ok((serde_json::to_value(dto)?, total_tokens))
        }
        "/v1/embeddings" => {
            let req: BatchEmbeddingBody = serde_json::from_value(body)?;
            let mut inputs = match req.input {
                BatchEmbeddingInput::One(s) => vec![s],
                BatchEmbeddingInput::Many(v) => v,
            };
            if pii_redaction {
                let mut sess = RedactSession::new();
                for text in &mut inputs {
                    *text = sess.redact_text(text);
                }
            }
            let mut items = Vec::with_capacity(inputs.len());
            let mut total = 0usize;
            for (idx, text) in inputs.into_iter().enumerate() {
                let (mut vec, toks) = pool.embed_text_with_policy(&req.model, &text, false)?;
                if let Some(d) = req.dimensions
                    && d > 0
                    && d < vec.len()
                {
                    vec.truncate(d);
                    l2_normalize_slice(&mut vec);
                }
                total += toks;
                items.push(BatchEmbedItem {
                    object: "embedding",
                    index: idx,
                    embedding: vec,
                });
            }
            let resp = BatchEmbedResp {
                object: "list",
                model: req.model,
                data: items,
                usage: BatchUsage {
                    prompt_tokens: total,
                    completion_tokens: 0,
                    total_tokens: total,
                },
            };
            Ok((serde_json::to_value(resp)?, total))
        }
        "/v1/rerank" => {
            let req: BatchRerankBody = serde_json::from_value(body)?;
            let (query, docs) = if pii_redaction {
                let mut sess = RedactSession::new();
                let q = sess.redact_text(&req.query);
                let ds = req
                    .documents
                    .iter()
                    .map(|d| sess.redact_text(d))
                    .collect::<Vec<_>>();
                (q, ds)
            } else {
                (req.query, req.documents)
            };
            let (scores, toks) =
                pool.rerank_documents_batch_with_policy(&req.model, &query, &docs, false)?;
            let mut results: Vec<BatchRerankItem> = scores
                .into_iter()
                .enumerate()
                .map(|(index, relevance_score)| BatchRerankItem {
                    index,
                    relevance_score,
                })
                .collect();
            results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
            if let Some(n) = req.top_n
                && n > 0
                && n < results.len()
            {
                results.truncate(n);
            }
            let resp = BatchRerankResp {
                model: req.model,
                results,
                usage: BatchUsage {
                    prompt_tokens: toks,
                    completion_tokens: 0,
                    total_tokens: toks,
                },
            };
            Ok((serde_json::to_value(resp)?, toks))
        }
        other => Err(InferError::InvalidRequest(format!(
            "unsupported batch item endpoint '{other}'"
        ))),
    }
}

fn finalize_batch_file_meta(root: &Path, file_id: &str, data_path: &Path) {
    let bytes = std::fs::metadata(data_path).map_or(0, |m| m.len());
    let obj = FileObject {
        id: file_id.to_owned(),
        object: "file".to_owned(),
        bytes,
        created_at: unix_now_secs(),
        filename: format!("{file_id}.jsonl"),
        purpose: "batch_output".to_owned(),
        status: "processed".to_owned(),
    };
    let _ = write_json_atomic(&BatchManager::file_meta_path(root, file_id), &obj);
}

fn cleanup_cancel_entry(cancels: &Mutex<HashMap<String, ActiveCancelEntry>>, batch_id: &str) {
    if let Ok(mut guard) = cancels.lock() {
        guard.remove(batch_id);
    }
}

fn validate_safe_id(id: &str) -> Result<(), ServerError> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(ServerError::BadRequest {
            code: "invalid_identifier",
            message: format!("invalid identifier '{id}'"),
        });
    }
    Ok(())
}

fn next_id(prefix: &str) -> String {
    let seq = BATCH_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{}_{seq}", unix_now_secs())
}

fn count_nonempty_lines(path: &Path) -> std::io::Result<u64> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut count = 0u64;
    for line in reader.lines() {
        if !line?.trim().is_empty() {
            count += 1;
        }
    }
    Ok(count)
}

fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    let data = serde_json::to_vec_pretty(val)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp_path, data)?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Option<T> {
    let raw = std::fs::read(path).ok()?;
    serde_json::from_slice(&raw).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_manager_unconfigured_returns_not_configured()
    -> Result<(), Box<dyn std::error::Error>> {
        let mgr = BatchManager::new(None);
        assert!(!mgr.is_enabled());
        let err = mgr
            .store_file("test.jsonl", "batch", b"{}\n")
            .err()
            .ok_or("expected BatchNotConfigured when batch_dir is unset")?;
        assert!(matches!(err, ServerError::BatchNotConfigured(_)));
        Ok(())
    }
}
