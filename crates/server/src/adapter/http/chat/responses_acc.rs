//! OpenAI Responses API SSE event framing and stream output-item accumulator.

use serde::Serialize;

use super::split_utf8_chunks;
use crate::app::dispatch::next_scoped_id;
use crate::domain::{
    ResponsesApiResponse, ResponsesOutputContent, ResponsesOutputItem, ResponsesSummaryText,
};

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub(super) enum ResponsesStreamEvent {
    #[serde(rename = "response.created")]
    Created { response: ResponsesApiResponse },
    #[serde(rename = "response.in_progress")]
    InProgress { response: ResponsesApiResponse },
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        output_index: usize,
        item: ResponsesOutputItem,
    },
    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        output_index: usize,
        item: ResponsesOutputItem,
    },
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        item_id: String,
        output_index: usize,
        content_index: usize,
        part: ResponsesOutputContent,
    },
    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        item_id: String,
        output_index: usize,
        content_index: usize,
        part: ResponsesOutputContent,
    },
    #[serde(rename = "response.reasoning_summary_text.delta")]
    ReasoningDelta {
        item_id: String,
        output_index: usize,
        summary_index: usize,
        delta: String,
    },
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        item_id: String,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallDone {
        item_id: String,
        output_index: usize,
        call_id: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "response.completed")]
    Completed { response: ResponsesApiResponse },
    #[serde(rename = "error")]
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        code: Option<&'static str>,
        message: String,
    },
}

impl ResponsesStreamEvent {
    pub(super) const fn event_name(&self) -> &'static str {
        match self {
            Self::Created { .. } => "response.created",
            Self::InProgress { .. } => "response.in_progress",
            Self::OutputItemAdded { .. } => "response.output_item.added",
            Self::OutputItemDone { .. } => "response.output_item.done",
            Self::ContentPartAdded { .. } => "response.content_part.added",
            Self::ContentPartDone { .. } => "response.content_part.done",
            Self::ReasoningDelta { .. } => "response.reasoning_summary_text.delta",
            Self::OutputTextDelta { .. } => "response.output_text.delta",
            Self::FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
            Self::FunctionCallDone { .. } => "response.function_call_arguments.done",
            Self::Completed { .. } => "response.completed",
            Self::Error { .. } => "error",
        }
    }
}

pub(super) struct ResponsesStreamAccumulator {
    first_msg_id: Option<String>,
    pub(super) full_reasoning: String,
    pub(super) active_reasoning_text: String,
    pub(super) full_content: String,
    pub(super) active_message_text: String,
    next_output_index: usize,
    active_reasoning: Option<(usize, String)>,
    active_message: Option<(usize, String)>,
    has_emitted_message: bool,
    has_tool_call: bool,
    pub(super) finalized_output: Vec<ResponsesOutputItem>,
}

impl ResponsesStreamAccumulator {
    pub(super) fn new(first_msg_id: String) -> Self {
        Self {
            first_msg_id: Some(first_msg_id),
            full_reasoning: String::new(),
            active_reasoning_text: String::new(),
            full_content: String::new(),
            active_message_text: String::new(),
            next_output_index: 0,
            active_reasoning: None,
            active_message: None,
            has_emitted_message: false,
            has_tool_call: false,
            finalized_output: Vec::new(),
        }
    }

    fn close_active_reasoning(
        &mut self,
        send_ev: &mut impl FnMut(&ResponsesStreamEvent) -> bool,
    ) -> bool {
        let Some((idx, item_id)) = self.active_reasoning.take() else {
            return true;
        };
        let block_text = std::mem::take(&mut self.active_reasoning_text);
        let item = ResponsesOutputItem::Reasoning {
            id: item_id,
            status: "completed",
            summary: vec![ResponsesSummaryText {
                kind: "summary_text",
                text: block_text,
            }],
        };
        self.finalized_output.push(item.clone());
        send_ev(&ResponsesStreamEvent::OutputItemDone {
            output_index: idx,
            item,
        })
    }

    fn close_active_message(
        &mut self,
        send_ev: &mut impl FnMut(&ResponsesStreamEvent) -> bool,
    ) -> bool {
        let Some((idx, item_id)) = self.active_message.take() else {
            return true;
        };
        let block_text = std::mem::take(&mut self.active_message_text);
        let part = ResponsesOutputContent {
            kind: "output_text",
            text: block_text,
        };
        if !send_ev(&ResponsesStreamEvent::ContentPartDone {
            item_id: item_id.clone(),
            output_index: idx,
            content_index: 0,
            part: part.clone(),
        }) {
            return false;
        }
        let item = ResponsesOutputItem::Message {
            id: item_id,
            role: "assistant",
            status: "completed",
            content: vec![part],
        };
        self.finalized_output.push(item.clone());
        send_ev(&ResponsesStreamEvent::OutputItemDone {
            output_index: idx,
            item,
        })
    }

    pub(super) fn push_delta(
        &mut self,
        delta: prism_engine::frontend::ParsedStreamDelta,
        send_ev: &mut impl FnMut(&ResponsesStreamEvent) -> bool,
    ) -> bool {
        if !delta.reasoning_content.is_empty() {
            if !self.close_active_message(send_ev) {
                return false;
            }
            let (out_idx, cur_rs_id) = match self.active_reasoning.as_ref() {
                Some((idx, id)) => (*idx, id.clone()),
                None => {
                    let idx = self.next_output_index;
                    self.next_output_index += 1;
                    let id = next_scoped_id("rs", '_').1;
                    self.active_reasoning = Some((idx, id.clone()));
                    if !send_ev(&ResponsesStreamEvent::OutputItemAdded {
                        output_index: idx,
                        item: ResponsesOutputItem::Reasoning {
                            id: id.clone(),
                            status: "in_progress",
                            summary: Vec::new(),
                        },
                    }) {
                        return false;
                    }
                    (idx, id)
                }
            };
            self.full_reasoning.push_str(&delta.reasoning_content);
            self.active_reasoning_text.push_str(&delta.reasoning_content);
            if !send_ev(&ResponsesStreamEvent::ReasoningDelta {
                item_id: cur_rs_id,
                output_index: out_idx,
                summary_index: 0,
                delta: delta.reasoning_content,
            }) {
                return false;
            }
        }
        if !delta.content.is_empty() {
            if !self.close_active_reasoning(send_ev) {
                return false;
            }
            let (out_idx, cur_msg_id) = match self.active_message.as_ref() {
                Some((idx, id)) => (*idx, id.clone()),
                None => {
                    let idx = self.next_output_index;
                    self.next_output_index += 1;
                    let id = self
                        .first_msg_id
                        .take()
                        .unwrap_or_else(|| next_scoped_id("msg", '-').1);
                    self.has_emitted_message = true;
                    self.active_message = Some((idx, id.clone()));
                    if !send_ev(&ResponsesStreamEvent::OutputItemAdded {
                        output_index: idx,
                        item: ResponsesOutputItem::Message {
                            id: id.clone(),
                            role: "assistant",
                            status: "in_progress",
                            content: Vec::new(),
                        },
                    }) {
                        return false;
                    }
                    if !send_ev(&ResponsesStreamEvent::ContentPartAdded {
                        item_id: id.clone(),
                        output_index: idx,
                        content_index: 0,
                        part: ResponsesOutputContent {
                            kind: "output_text",
                            text: String::new(),
                        },
                    }) {
                        return false;
                    }
                    (idx, id)
                }
            };
            self.full_content.push_str(&delta.content);
            self.active_message_text.push_str(&delta.content);
            if !send_ev(&ResponsesStreamEvent::OutputTextDelta {
                item_id: cur_msg_id,
                output_index: out_idx,
                content_index: 0,
                delta: delta.content,
            }) {
                return false;
            }
        }
        if !delta.tool_calls.is_empty() {
            self.has_tool_call = true;
            if !self.close_active_reasoning(send_ev) || !self.close_active_message(send_ev) {
                return false;
            }
            for tc in delta.tool_calls {
                let fc_id = next_scoped_id("fc", '_').1;
                let fc_idx = self.next_output_index;
                self.next_output_index += 1;
                if !send_ev(&ResponsesStreamEvent::OutputItemAdded {
                    output_index: fc_idx,
                    item: ResponsesOutputItem::FunctionCall {
                        id: fc_id.clone(),
                        call_id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        arguments: String::new(),
                        status: "in_progress",
                    },
                }) {
                    return false;
                }
                for arg_slice in split_utf8_chunks(&tc.function.arguments, 32) {
                    if !send_ev(&ResponsesStreamEvent::FunctionCallArgumentsDelta {
                        item_id: fc_id.clone(),
                        output_index: fc_idx,
                        delta: arg_slice,
                    }) {
                        return false;
                    }
                }
                if !send_ev(&ResponsesStreamEvent::FunctionCallDone {
                    item_id: fc_id.clone(),
                    output_index: fc_idx,
                    call_id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    arguments: tc.function.arguments.clone(),
                }) {
                    return false;
                }
                let done_item = ResponsesOutputItem::FunctionCall {
                    id: fc_id,
                    call_id: tc.id,
                    name: tc.function.name,
                    arguments: tc.function.arguments,
                    status: "completed",
                };
                self.finalized_output.push(done_item.clone());
                if !send_ev(&ResponsesStreamEvent::OutputItemDone {
                    output_index: fc_idx,
                    item: done_item,
                }) {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn finish(&mut self, send_ev: &mut impl FnMut(&ResponsesStreamEvent) -> bool) {
        let _ = self.close_active_reasoning(send_ev);
        if !self.has_emitted_message && !self.has_tool_call {
            let idx = self.next_output_index;
            self.next_output_index += 1;
            let empty_msg_id = self
                .first_msg_id
                .take()
                .unwrap_or_else(|| next_scoped_id("msg", '-').1);
            self.has_emitted_message = true;
            self.active_message = Some((idx, empty_msg_id.clone()));
            let _ = send_ev(&ResponsesStreamEvent::OutputItemAdded {
                output_index: idx,
                item: ResponsesOutputItem::Message {
                    id: empty_msg_id.clone(),
                    role: "assistant",
                    status: "in_progress",
                    content: Vec::new(),
                },
            });
            let _ = send_ev(&ResponsesStreamEvent::ContentPartAdded {
                item_id: empty_msg_id,
                output_index: idx,
                content_index: 0,
                part: ResponsesOutputContent {
                    kind: "output_text",
                    text: String::new(),
                },
            });
        }
        let _ = self.close_active_message(send_ev);
    }
}

pub(super) struct ResponsesNonStreamCtx {
    pub(super) state: crate::adapter::http::AppState,
    pub(super) model: std::sync::Arc<prism_engine::runtime::causal_lm::CausalLmModel>,
    pub(super) prepared: prism_engine::runtime::causal_lm::PreparedChat,
    pub(super) grammar_plan: Option<prism_engine::frontend::StructuredGrammarPlan>,
    pub(super) messages: Vec<prism_engine::runtime::tokenizer::StructuredChatMessage>,
    pub(super) media_attachments: Vec<prism_engine::runtime::vision::MediaAttachment>,
    pub(super) params: prism_engine::runtime::causal_lm::SamplingParams,
    pub(super) envelope: prism_protocol::EngineSubmitEnvelope,
    pub(super) stop_sequences: Vec<String>,
    pub(super) pii_session: Option<prism_engine::policy::pii::RedactSession>,
    pub(super) slot: super::AcquiredInferSlot,
    pub(super) api_key_lease: Option<crate::infra::enterprise::api_keys::ApiKeyLease>,
    pub(super) model_name: String,
    pub(super) resp_id: String,
    pub(super) msg_id: String,
    pub(super) created_at: u64,
    pub(super) cache_key: prism_engine::policy::exact_cache::ExactCacheKey,
    pub(super) cache_eligible: bool,
    pub(super) cache_status: prism_protocol::ExactCacheStatus,
}

pub(super) async fn execute_responses_non_streaming(ctx: ResponsesNonStreamCtx) -> axum::response::Response {
    let ResponsesNonStreamCtx {
        state, model, prepared, grammar_plan, messages, media_attachments, params, envelope,
        stop_sequences, pii_session, slot, api_key_lease, model_name, resp_id, msg_id,
        created_at, cache_key, cache_eligible, cache_status,
    } = ctx;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use prism_engine::error::InferError;
    use prism_engine::runtime::causal_lm::GenerateChatRequest;
    use crate::adapter::http::{error_response, finish_json_response};
    use crate::app::dispatch::{build_responses_output_items, restore_tool_calls, structured_to_chat_inputs};
    use crate::domain::{ResponsesInputTokensDetails, ResponsesOutputTokensDetails, ResponsesUsageStats};

    let no_disk_cache = envelope.no_disk_cache;
    let pool = Arc::clone(&state.pool);
    let (mut http_guard, worker_guard) =
        state
            .request_tracker
            .begin_request(slot.shm_lease, slot.cancel, slot.permit);
    let vegas = Arc::clone(&state.enterprise.vegas);
    let vegas_lease = slot.vegas_lease;
    let lane = slot.lane;
    let req_start = slot.req_start;
    let res = tokio::task::spawn_blocking(move || {
        let _vegas_lease = vegas_lease;
        if worker_guard.is_cancelled() {
            worker_guard.mark_aborted();
            return Err(InferError::Cancelled);
        }
        let mut parser = prepared.parser(stop_sequences);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut ttft_recorded = false;
        let cancel_flag = worker_guard.cancel_flag();
        let stop_abort = AtomicBool::new(false);
        let legacy_messages = structured_to_chat_inputs(&messages);
        let gen_req = GenerateChatRequest {
            messages: &legacy_messages,
            media: &media_attachments,
            params: &params,
            envelope: &envelope,
            cancel: cancel_flag,
        };

        let out = match model.generate_prepared_chat(
            &gen_req,
            grammar_plan.as_ref(),
            prepared.with_progress(worker_guard.progress()),
            Some(&stop_abort),
            pool.radix(),
            |piece| {
                if !ttft_recorded {
                    ttft_recorded = true;
                    vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
                }
                let delta = parser.push(piece);
                reasoning.push_str(&delta.reasoning_content);
                content.push_str(&delta.content);
                tool_calls.extend(delta.tool_calls);
                if delta.hit_stop {
                    stop_abort.store(true, Ordering::Release);
                }
            },
        ) {
            Ok(o) => o,
            Err(e) => {
                worker_guard.mark_aborted();
                return Err(e);
            }
        };
        if !ttft_recorded {
            vegas.observe_ttft_ms(lane, req_start.elapsed().as_secs_f64() * 1000.0);
        }
        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        content.push_str(&tail.content);
        tool_calls.extend(tail.tool_calls);
        if let Some(sess) = pii_session.as_ref() {
            reasoning = sess.restore_text(&reasoning);
            content = sess.restore_text(&content);
            restore_tool_calls(&mut tool_calls, Some(sess));
        }
        let reasoning_tokens = if reasoning.is_empty() {
            0
        } else {
            model
                .tokenizer
                .encode(&reasoning, false)
                .len()
                .max(usize::from(out.completion_tokens > 0))
                .min(out.completion_tokens)
        };
        worker_guard.mark_completed();
        Ok::<_, InferError>((out, reasoning, reasoning_tokens, content, tool_calls))
    })
    .await;

    http_guard.mark_finished();
    match res {
        Ok(Ok((out, reasoning, reasoning_tokens, content, tool_calls))) => {
            let total_tokens = out.prompt_tokens + out.completion_tokens;
            if let Some(lease) = api_key_lease {
                lease.record_tokens(total_tokens as u64);
            }
            let disk_write_bytes = if no_disk_cache {
                0
            } else {
                out.disk_write_bytes
            };
            let output = build_responses_output_items(&msg_id, &reasoning, &content, tool_calls);
            let dto = ResponsesApiResponse {
                id: resp_id,
                object: "response",
                created_at,
                status: "completed",
                model: model_name,
                output,
                output_text: content,
                usage: ResponsesUsageStats {
                    input_tokens: out.prompt_tokens,
                    output_tokens: out.completion_tokens,
                    total_tokens,
                    input_tokens_details: Some(ResponsesInputTokensDetails {
                        cached_tokens: out.radix_hit_tokens,
                    }),
                    output_tokens_details: Some(ResponsesOutputTokensDetails { reasoning_tokens }),
                },
            };
            let Ok(bytes) = serde_json::to_vec(&dto) else {
                return error_response(InferError::InvalidRequest(
                    "failed to serialize responses payload".to_owned(),
                ));
            };
            finish_json_response(
                &state,
                bytes,
                Some(cache_key),
                cache_eligible,
                cache_status,
                no_disk_cache,
                disk_write_bytes,
            )
        }
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(InferError::InvalidRequest(format!("worker join error: {e}"))),
    }
}



#[cfg(test)]
#[path = "responses_acc_tests.rs"]
mod tests;
