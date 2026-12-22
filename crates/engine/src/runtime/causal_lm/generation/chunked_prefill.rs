//! Chunked cancellable Metal prefill helpers and parity/cancel/snapshot tests.

use std::sync::atomic::{AtomicBool, Ordering};

use prism_hal::metal_graph::MetalCausalGraph;
use prism_protocol::AccelBackend;

use crate::error::InferError;
use crate::scheduler::{ChunkedPrefillConfig, ChunkedPrefillController};

use super::super::CausalLmModel;
use super::super::qwen4::Qwen4PleLayer;
use super::super::types::Gemma4PleModel;
use super::interleave::{StepAcquireArgs, StepPriority};
use super::varlen_batch::{VarlenStepTicket, VarlenTicketKind};

pub(super) struct MetalChunkPrefillArgs<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) req_id: u64,
    pub(super) slot_idx: usize,
    pub(super) priority: StepPriority,
    pub(super) slot_dirtied: &'a mut bool,
    pub(super) tokens: &'a [u32],
    pub(super) start_pos: usize,
    pub(super) emit_final_logits: bool,
    pub(super) logits: &'a mut [f32],
    pub(super) ple: Option<&'a Gemma4PleModel>,
    pub(super) q4_ple: Option<(&'a [Qwen4PleLayer], &'a mut [Vec<u32>])>,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
    pub(super) use_varlen: bool,
}

impl CausalLmModel {
    /// Builds a hardware- and placement-calibrated [`ChunkedPrefillConfig`] from live model metrics
    /// (observed/estimated TPOT, execution backend, GEMM crossover, and context limit).
    pub(in super::super) fn resolve_chunked_prefill_config(&self) -> ChunkedPrefillConfig {
        const CHUNK_ALIGN: usize = 64;
        const MIN_TPOT_MS: f64 = 5.0;
        const MAX_TPOT_MS: f64 = 200.0;
        const MIN_MS_PER_TOK: f64 = 0.01;
        const MAX_MS_PER_TOK: f64 = 50.0;

        let placement = self.effective_placement_decision();
        let observed_ms = self.observed_decode_tpot_us() as f64 / 1_000.0;
        let initial_tpot_ms = if observed_ms.is_finite() && observed_ms > 0.0 {
            observed_ms.clamp(MIN_TPOT_MS, MAX_TPOT_MS)
        } else if placement.est_tpot_ms.is_finite() && placement.est_tpot_ms > 0.0 {
            placement.est_tpot_ms.clamp(MIN_TPOT_MS, MAX_TPOT_MS)
        } else {
            (self.prefill_us_per_tok / 1_000.0 * 40.0).clamp(MIN_TPOT_MS, MAX_TPOT_MS)
        };

        let ms_per_tok = (self.prefill_us_per_tok / 1_000.0).clamp(MIN_MS_PER_TOK, MAX_MS_PER_TOK);
        let raw_cap = match self.active_execution_backend() {
            AccelBackend::Metal | AccelBackend::Cuda | AccelBackend::Rocm => 256usize,
            AccelBackend::Vulkan | AccelBackend::Cann => 256usize,
            AccelBackend::Cpu | AccelBackend::Auto => {
                self.gemm_crossover.saturating_mul(32).clamp(64, 256)
            }
        };
        let ctx_aligned = (self.effective_max_context_len() / CHUNK_ALIGN) * CHUNK_ALIGN;
        let max_prefill_chunk = if ctx_aligned >= CHUNK_ALIGN {
            raw_cap.min(ctx_aligned)
        } else {
            CHUNK_ALIGN
        };
        let mut cfg = ChunkedPrefillConfig::new(max_prefill_chunk, initial_tpot_ms, ms_per_tok);
        cfg.cancel_budget_ms = Some(5.0);
        cfg
    }

    pub(super) fn build_metal_prefill_controller(&self) -> Result<ChunkedPrefillController, InferError> {
        let mut ctrl = ChunkedPrefillController::new(self.resolve_chunked_prefill_config())?;
        let observed_us = self.observed_decode_tpot_us();
        if observed_us > 0 {
            ctrl.observe_decode_latency_ms(observed_us as f64 / 1_000.0);
        }
        Ok(ctrl)
    }

    pub(super) fn prefill_metal_chunked(
        &self,
        prefill_ctrl: &mut ChunkedPrefillController,
        mut args: MetalChunkPrefillArgs<'_>,
    ) -> Result<u32, InferError> {
        let mut offset = 0usize;
        let mut last_id = 0u32;
        while offset < args.tokens.len() {
            if args.cancel.load(Ordering::Acquire)
                || args.stop_abort.is_some_and(|s| s.load(Ordering::Acquire))
            {
                return Err(InferError::Cancelled);
            }
            let pending = args.tokens.len() - offset;
            let (chunk_len, step_plan) = self.step_coordinator.plan_prefill_chunk(
                args.req_id,
                prefill_ctrl,
                self.active_decode_seqs(),
                pending,
            )?;
            let chunk_len = chunk_len.max(1).min(pending);
            let end = offset + chunk_len;
            let is_last_chunk = end == args.tokens.len();
            let chunk = &args.tokens[offset..end];
            let chunk_pos = args.start_pos + offset;

            if args.use_varlen && self.varlen_batch.is_active() {
                let (q4_layers, q4_prevs): (&[Qwen4PleLayer], &[Vec<u32>]) = match args.q4_ple.as_ref() {
                    Some((layers, prevs)) => (layers, prevs),
                    None => (&[], &[]),
                };
                let gemma4_row_len = args
                    .ple
                    .map_or(0, |p| self.arch.num_hidden_layers * p.ple_dim);
                let ple_batch = super::metal_prefill::build_staged_chunk_ple_batch(
                    args.ple,
                    gemma4_row_len,
                    q4_layers,
                    q4_prevs,
                    chunk,
                    args.graph.has_gpu_ple_table(),
                )?;
                let block_table = self
                    .step_coordinator
                    .block_table_u32_for_request(args.req_id, chunk_pos + chunk_len)?;
                *args.slot_dirtied = true;
                let outcome = self.varlen_batch.submit_and_wait_with_backend(
                    args.graph,
                    |prio| {
                        self.step_coordinator.acquire_step_token(StepAcquireArgs {
                            req_id: args.req_id,
                            slot_idx: args.slot_idx,
                            priority: prio,
                            urgent_cleanup: false,
                            check_stop_abort: true,
                            graph: args.graph,
                            metal_kv_prefix: &self.metal_kv_prefix,
                            metal_prefix_snapshot: &self.metal_prefix_snapshot,
                            cancel: args.cancel,
                            stop_abort: args.stop_abort,
                        })
                    },
                    args.cancel,
                    VarlenStepTicket {
                        req_id: args.req_id,
                        seq_id: args.slot_idx,
                        slot_idx: args.slot_idx,
                        kind: VarlenTicketKind::PrefillChunk,
                        priority: args.priority,
                        start_pos: chunk_pos,
                        tokens: chunk.to_vec(),
                        block_table,
                        emit_final_output: is_last_chunk,
                        wants_logits: is_last_chunk && args.emit_final_logits,
                        vocab_size: self.arch.vocab_size,
                        ple_batch,
                        sample_params: None,
                    },
                )?;
                let consumed = outcome.consumed_tokens.max(1).min(chunk_len);
                // Commit ONLY the actually consumed prefix into `q4_ple_prevs` so partial
                // varlen consumption never drifts the n-gram window on subsequent chunks.
                if let Some((_, q4_prevs)) = args.q4_ple.as_mut() {
                    super::metal_prefill::advance_q4_ple_prevs(q4_prevs, &chunk[..consumed]);
                }
                if consumed == chunk_len && is_last_chunk {
                    if args.emit_final_logits
                        && let Some(src_logits) = outcome.logits.as_deref()
                        && args.logits.len() >= src_logits.len()
                    {
                        args.logits[..src_logits.len()].copy_from_slice(src_logits);
                    }
                    if let Some(tok) = outcome.next_token {
                        last_id = tok;
                    }
                }
                self.step_coordinator.commit_prefill_chunk(
                    args.req_id,
                    step_plan,
                    consumed,
                    chunk_pos + consumed,
                );
                offset += consumed;
                continue;
            }

            let step_permit = self.step_coordinator.acquire_step_token(StepAcquireArgs {
                req_id: args.req_id,
                slot_idx: args.slot_idx,
                priority: args.priority,
                urgent_cleanup: false,
                check_stop_abort: true,
                graph: args.graph,
                metal_kv_prefix: &self.metal_kv_prefix,
                metal_prefix_snapshot: &self.metal_prefix_snapshot,
                cancel: args.cancel,
                stop_abort: args.stop_abort,
            })?;
            let out_logits = if is_last_chunk && args.emit_final_logits {
                Some(&mut *args.logits)
            } else {
                None
            };
            *args.slot_dirtied = true;
            last_id = if let Some(ple_model) = args.ple {
                if args.graph.has_gpu_ple_table() {
                    args.graph.prefill_tokens(chunk, chunk_pos, out_logits)?
                } else {
                    let ple_batch =
                        build_gemma4_ple_batch(ple_model, self.arch.num_hidden_layers, chunk)?;
                    args.graph
                        .prefill_tokens_ple(chunk, &ple_batch, chunk_pos, out_logits)?
                }
            } else if let Some((q4_layers, q4_prevs)) = args.q4_ple.as_mut() {
                let mut staged_prevs: Vec<Vec<u32>> = q4_prevs.to_vec();
                let ple_batch = build_qwen4_ple_batch(q4_layers, &mut staged_prevs, chunk)?;
                let tok = args
                    .graph
                    .prefill_tokens_ple(chunk, &ple_batch, chunk_pos, out_logits)?;
                super::metal_prefill::advance_q4_ple_prevs(q4_prevs, chunk);
                tok
            } else {
                args.graph.prefill_tokens(chunk, chunk_pos, out_logits)?
            };
            drop(step_permit);
            self.step_coordinator.commit_prefill_chunk(
                args.req_id,
                step_plan,
                chunk_len,
                chunk_pos + chunk_len,
            );
            offset = end;
        }
        Ok(last_id)
    }
}

fn build_gemma4_ple_batch(
    ple: &Gemma4PleModel,
    num_hidden_layers: usize,
    tokens: &[u32],
) -> Result<Vec<f32>, InferError> {
    let row_len = num_hidden_layers * ple.ple_dim;
    let max_tid = ple.embed_tokens_per_layer.rows().saturating_sub(1);
    let ple_scale = (ple.ple_dim as f32).sqrt();
    let mut ple_batch = vec![0.0f32; tokens.len() * row_len];
    for (i, &tok) in tokens.iter().enumerate() {
        let row = &mut ple_batch[i * row_len..(i + 1) * row_len];
        ple.embed_tokens_per_layer
            .read_row_into((tok as usize).min(max_tid), row)?;
        for v in row.iter_mut() {
            *v *= ple_scale;
        }
    }
    Ok(ple_batch)
}

fn build_qwen4_ple_batch(
    layers: &[Qwen4PleLayer],
    prevs: &mut [Vec<u32>],
    tokens: &[u32],
) -> Result<Vec<f32>, InferError> {
    let row_len: usize = layers.iter().map(|l| l.ple_embed_dim).sum();
    let mut ple_batch = vec![0.0f32; tokens.len() * row_len];
    let mut col = 0usize;
    for (layer, prev) in layers.iter().zip(prevs.iter_mut()) {
        layer.lookup_ngram_embed_batch(tokens, prev, &mut ple_batch, row_len, col)?;
        col += layer.ple_embed_dim;
    }
    Ok(ple_batch)
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "macos")]
    use std::sync::Arc;
    #[cfg(target_os = "macos")]
    use std::sync::atomic::AtomicBool;

    use prism_hal::HalDevice;
    #[cfg(target_os = "macos")]
    use prism_protocol::EngineSubmitEnvelope;
    use prism_protocol::{AccelBackend, QuantizationMode};

    #[cfg(target_os = "macos")]
    use crate::error::InferError;
    use crate::placement::config::ModelArchConfig;
    #[cfg(target_os = "macos")]
    use crate::runtime::causal_lm::{GenerateChatRequest, SamplingParams};
    use crate::runtime::causal_lm::CausalLmModel;
    use crate::runtime::causal_lm::tests::{make_f32, write_safetensors};
    #[cfg(target_os = "macos")]
    use crate::runtime::tokenizer::ChatMessageInput;
    #[cfg(target_os = "macos")]
    use crate::scheduler::radix::RadixPrefixCache;
    #[cfg(target_os = "macos")]
    use crate::scheduler::{PrefixLookup, QueuedRequest, RequestPriority};

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_graph_chunked_prefill_parity_cancel_and_nonblocking_prefix_snapshot()
    -> Result<(), Box<dyn std::error::Error>> {
        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        assert_eq!(
            auto_dev.backend(),
            AccelBackend::Metal,
            "expected Metal backend on macOS for metal_graph chunked prefill test"
        );
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 256,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, " ": 4, "w": 5, "r": 6, "d": 7,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        let ones_64 = vec![1.0f32; 64];
        let ones_16 = vec![1.0f32; 16];
        let owned_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".to_owned(), vec![16, 64], make_f32(16 * 64, 1, 0.03)),
            ("model.norm.weight".to_owned(), vec![64], ones_64.clone()),
            ("model.layers.0.input_layernorm.weight".to_owned(), vec![64], ones_64.clone()),
            ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 2, 0.02)),
            ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 3, 0.02)),
            ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![32, 64], make_f32(32 * 64, 4, 0.02)),
            ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![64, 64], make_f32(64 * 64, 5, 0.02)),
            ("model.layers.0.self_attn.q_norm.weight".to_owned(), vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.k_norm.weight".to_owned(), vec![16], ones_16),
            ("model.layers.0.post_attention_layernorm.weight".to_owned(), vec![64], ones_64),
            ("model.layers.0.mlp.gate_proj.weight".to_owned(), vec![128, 64], make_f32(128 * 64, 6, 0.02)),
            ("model.layers.0.mlp.up_proj.weight".to_owned(), vec![128, 64], make_f32(128 * 64, 7, 0.02)),
            ("model.layers.0.mlp.down_proj.weight".to_owned(), vec![64, 128], make_f32(64 * 128, 8, 0.02)),
        ];
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = owned_tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

        let arch = ModelArchConfig::from_model_dir(dir)?;
        let cpu_model = CausalLmModel::load_with_quant(
            &cpu_dev,
            "chunk-cpu".to_owned(),
            dir,
            None,
            arch.clone(),
            QuantizationMode::W8HadamardAuto,
        )?;
        let metal_model = CausalLmModel::load_with_quant(
            &auto_dev,
            "chunk-metal".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        assert!(metal_model.metal_graph.is_some());

        let long_msg = "hello world ".repeat(12);
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: long_msg,
        }];
        let radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
        let env = EngineSubmitEnvelope {
            cache_salt: "chunk-salt".to_owned(),
            ..Default::default()
        };
        let params = SamplingParams {
            max_tokens: 3,
            temperature: 0.0,
            ..Default::default()
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let cpu_out = cpu_model.generate_chat(&cpu_dev, &radix, &req, |_| {})?;

        let prepared = metal_model.prepare_chat(&msgs, false, None, None, None)?;
        let prompt_tokens = prepared.tokens().to_vec();
        assert!(prompt_tokens.len() > 64);

        let metal_out = {
            let _decode_guard = metal_model.enter_decode_guard();
            metal_model.generate_prepared_chat(&req, None, prepared, None, &radix, |_| {})?
        };
        assert_eq!(cpu_out.text, metal_out.text);

        {
            let _held = metal_model.metal_kv_prefix.lock().map_err(|_| "lock poisoned")?;
            let queued = QueuedRequest {
                request_id: 1,
                priority: RequestPriority::Normal,
                cache_salt: "chunk-salt".to_owned(),
                model_id: "chunk-metal".to_owned(),
                prompt_tokens: prompt_tokens.clone(),
                matched_prefix_len: 0,
                enqueue_step: 0,
                no_disk_cache: false,
            };
            let matched = metal_model.matched_tokens(&radix, &queued);
            assert_eq!(matched, prompt_tokens.len().saturating_sub(1));
        }

        let stop_abort = AtomicBool::new(true);
        let prepared_abort = metal_model.prepare_chat(&msgs, false, None, None, None)?;
        let abort_res = metal_model.generate_prepared_chat(
            &req,
            None,
            prepared_abort,
            Some(&stop_abort),
            &radix,
            |_| {},
        );
        assert!(matches!(abort_res, Err(InferError::Cancelled)));

        let cancel_req = Arc::new(AtomicBool::new(true));
        let req_cancelled = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel_req,
        };
        let prepared_cancel = metal_model.prepare_chat(&msgs, false, None, None, None)?;
        let cancel_res = metal_model.generate_prepared_chat(
            &req_cancelled,
            None,
            prepared_cancel,
            None,
            &radix,
            |_| {},
        );
        assert!(matches!(cancel_res, Err(InferError::Cancelled)));
        // Pre-admission cancellation must preserve prior completed turns' resident cache (`slot 0`).
        assert_eq!(
            metal_model.lookup_metal_prefix_nonblocking("chunk-salt", &prompt_tokens),
            prompt_tokens.len().saturating_sub(1)
        );

        // In-flight cancellation after acquiring `"chunk-salt"`'s slot must scrub the dirtied slot to 0.
        let inflight_cancel = Arc::new(AtomicBool::new(false));
        let req_inflight = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &inflight_cancel,
        };
        let prepared_inflight = metal_model.prepare_chat(&msgs, false, None, None, None)?;
        let inflight_flag = Arc::clone(&inflight_cancel);
        let inflight_res = metal_model.generate_prepared_chat(
            &req_inflight,
            None,
            prepared_inflight,
            None,
            &radix,
            move |_| {
                inflight_flag.store(true, std::sync::atomic::Ordering::Release);
            },
        );
        assert!(matches!(inflight_res, Err(InferError::Cancelled)));
        assert_eq!(metal_model.lookup_metal_prefix_nonblocking("chunk-salt", &prompt_tokens), 0);
        Ok(())
    }

    #[test]
    fn resolve_chunked_prefill_config_derives_hardware_and_placement_bounds()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 256,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [{"id": 15, "content": "<|im_end|>", "special": true}],
            "model": {"type": "BPE", "vocab": {"h": 0, "<|im_end|>": 15}, "merges": []}
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let mat16 = make_f32(16 * 16, 1, 0.02);
        let kv = make_f32(8 * 16, 2, 0.02);
        let up = make_f32(32 * 16, 3, 0.02);
        let dn = make_f32(16 * 32, 4, 0.02);
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight", vec![16, 16], mat16.clone()),
            ("model.norm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], mat16.clone()),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv.clone()),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], mat16),
            ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
            ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
            ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
            ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], up.clone()),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 16], up),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 32], dn),
        ];
        write_safetensors(&dir.join("model.safetensors"), &borrowed)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let model = CausalLmModel::load_with_quant(
            &cpu_dev,
            "cfg-check".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::Float,
        )?;
        let prefill_cfg = model.resolve_chunked_prefill_config();
        assert!(prefill_cfg.max_prefill_chunk >= 64 && prefill_cfg.max_prefill_chunk <= 256);
        assert_eq!(prefill_cfg.max_prefill_chunk % 64, 0);
        assert!(prefill_cfg.initial_tpot_ms >= 5.0 && prefill_cfg.initial_tpot_ms <= 200.0);
        assert!(prefill_cfg.prefill_ms_per_tok > 0.0);
        model.continuous_batch_planner()?;
        Ok(())
    }
}
