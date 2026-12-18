//! Internal request/response DTOs for local JSONL batch execution.

use std::collections::HashMap;

use prism_engine::frontend::{ParsedToolCall, ResponseFormatDto};
use serde::{Deserialize, Serialize};

use crate::domain::{
    ChatChoiceLogprobs, ChatMessageDto, PredictionConfig, ResponsesInputDto,
    ResponsesReasoningDto, ResponsesTextConfigDto, StopSequencesDto, ToolChoice,
};

#[derive(Debug, Deserialize)]
pub(super) struct BatchInputLine {
    pub(super) custom_id: String,
    #[serde(default)]
    pub(super) url: Option<String>,
    pub(super) body: serde_json::Value,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchOutputLine {
    pub(super) id: String,
    pub(super) custom_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) response: Option<BatchLineResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) error: Option<BatchLineError>,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchLineResponse {
    pub(super) status_code: u16,
    pub(super) body: serde_json::Value,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchLineError {
    pub(super) code: &'static str,
    pub(super) message: String,
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchChatBody {
    pub(super) model: String,
    pub(super) messages: Vec<ChatMessageDto>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    #[serde(default)]
    pub(super) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) stop: Option<StopSequencesDto>,
    #[serde(default)]
    pub(super) response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    pub(super) enable_thinking: Option<bool>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<String>,
    #[serde(default)]
    pub(super) tools: Vec<serde_json::Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<ToolChoice>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) prediction: Option<PredictionConfig>,
    #[serde(default)]
    pub(super) prompt_cache_key: Option<String>,
    #[serde(default)]
    pub(super) presence_penalty: Option<f32>,
    #[serde(default)]
    pub(super) logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub(super) logprobs: Option<bool>,
    #[serde(default)]
    pub(super) top_logprobs: Option<u8>,
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchResponsesBody {
    pub(super) model: String,
    #[serde(default)]
    pub(super) input: Option<ResponsesInputDto>,
    #[serde(default)]
    pub(super) messages: Option<Vec<ChatMessageDto>>,
    #[serde(default)]
    pub(super) instructions: Option<String>,
    #[serde(default)]
    pub(super) max_output_tokens: Option<usize>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    #[serde(default)]
    pub(super) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) stop: Option<StopSequencesDto>,
    #[serde(default)]
    pub(super) tools: Vec<serde_json::Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<ToolChoice>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) response_format: Option<ResponseFormatDto>,
    #[serde(default)]
    pub(super) text: Option<ResponsesTextConfigDto>,
    #[serde(default)]
    pub(super) reasoning: Option<ResponsesReasoningDto>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum BatchEmbeddingInput {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchEmbeddingBody {
    pub(super) model: String,
    pub(super) input: BatchEmbeddingInput,
    #[serde(default)]
    pub(super) dimensions: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(super) struct BatchRerankBody {
    pub(super) model: String,
    pub(super) query: String,
    pub(super) documents: Vec<String>,
    #[serde(default)]
    pub(super) top_n: Option<usize>,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchChatChoice {
    pub(super) index: usize,
    pub(super) message: BatchChatAssistantMsg,
    pub(super) finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) logprobs: Option<ChatChoiceLogprobs>,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchChatAssistantMsg {
    pub(super) role: &'static str,
    pub(super) content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tool_calls: Option<Vec<ParsedToolCall>>,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchUsage {
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchChatResp {
    pub(super) id: String,
    pub(super) object: &'static str,
    pub(super) model: String,
    pub(super) choices: Vec<BatchChatChoice>,
    pub(super) usage: BatchUsage,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchEmbedItem {
    pub(super) object: &'static str,
    pub(super) index: usize,
    pub(super) embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchEmbedResp {
    pub(super) object: &'static str,
    pub(super) model: String,
    pub(super) data: Vec<BatchEmbedItem>,
    pub(super) usage: BatchUsage,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchRerankItem {
    pub(super) index: usize,
    pub(super) relevance_score: f32,
}

#[derive(Debug, Serialize)]
pub(super) struct BatchRerankResp {
    pub(super) model: String,
    pub(super) results: Vec<BatchRerankItem>,
    pub(super) usage: BatchUsage,
}

