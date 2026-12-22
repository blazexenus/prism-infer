//! Multi-slot coordinated Metal prefill phases (Gemma4 PLE, MRoPE multimodal, Qwen4 PLE, GDN anchors).

use std::sync::atomic::Ordering;

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::scheduler::kv_pool::GdnAnchorBoundary;

use super::chunked_prefill::MetalChunkPrefillArgs;
use super::metal_decode::MetalDecodeScratch;
use super::metal_loop::{MetalGraphRunCtx, MetalStepTarget};
use super::super::CausalLmModel;
use super::super::qwen4::Qwen4PleLayer;
use super::super::types::Gemma4PleModel;

pub(super) fn advance_q4_ple_prevs(prevs: &mut [Vec<u32>], tokens: &[u32]) {
    if tokens.is_empty() {
        return;
    }
    for prev in prevs {
        let win = prev.len();
        if win == 0 {
            continue;
        }
        if tokens.len() >= win {
            prev.copy_from_slice(&tokens[tokens.len() - win..]);
        } else {
            let keep = win - tokens.len();
            prev.copy_within(tokens.len().., 0);
            prev[keep..].copy_from_slice(tokens);
        }
    }
}

pub(super) fn build_staged_chunk_ple_batch(
    gemma4_ple: Option<&Gemma4PleModel>,
    gemma4_row_len: usize,
    q4_ple_layers: &[Qwen4PleLayer],
    q4_ple_prevs: &[Vec<u32>],
    tokens: &[u32],
    has_gpu_ple_table: bool,
) -> Result<Option<Vec<f32>>, InferError> {
    if let Some(ple) = gemma4_ple
        && !has_gpu_ple_table
    {
        let max_tid = ple.embed_tokens_per_layer.rows().saturating_sub(1);
        let scale = ple.embed_scale();
        let mut out = vec![0.0f32; tokens.len() * gemma4_row_len];
        for (i, &tok) in tokens.iter().enumerate() {
            let row = &mut out[i * gemma4_row_len..(i + 1) * gemma4_row_len];
            ple.embed_tokens_per_layer
                .read_row_into((tok as usize).min(max_tid), row)?;
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
        return Ok(Some(out));
    }
    if !q4_ple_layers.is_empty() {
        let row_len: usize = q4_ple_layers.iter().map(|l| l.ple_embed_dim).sum();
        let mut out = vec![0.0f32; tokens.len() * row_len];
        let mut col = 0usize;
        for (layer, prev) in q4_ple_layers.iter().zip(q4_ple_prevs.iter()) {
            let mut staged_prev = prev.clone();
            layer.lookup_ngram_embed_batch(tokens, &mut staged_prev, &mut out, row_len, col)?;
            col += layer.ple_embed_dim;
        }
        return Ok(Some(out));
    }
    Ok(None)
}

pub(super) struct PleUploadState<'a> {
    gemma4_ple: Option<&'a Gemma4PleModel>,
    ple_tok_buf: Option<Vec<f32>>,
    q4_ple_layers: &'a [Qwen4PleLayer],
    q4_ple_prevs: Vec<Vec<u32>>,
    q4_ple_bufs: Vec<Vec<f32>>,
}

impl<'a> PleUploadState<'a> {
    pub(super) fn new(
        model: &'a CausalLmModel,
        prompt_ids: &[u32],
        radix_hit_tokens: usize,
    ) -> Self {
        let q4_ple_layers = model
            .qwen4
            .as_ref()
            .map_or(&[][..], |q| q.ple_layers.as_slice());
        let q4_ple_prevs = q4_ple_layers
            .iter()
            .map(|p| {
                let win = p.ngram_size.saturating_sub(1);
                let mut prev = vec![p.eos_token_id; win];
                if win > 0 && radix_hit_tokens > 0 {
                    let prefix = &prompt_ids[..radix_hit_tokens];
                    let take = prefix.len().min(win);
                    prev[win - take..].copy_from_slice(&prefix[prefix.len() - take..]);
                }
                prev
            })
            .collect();
        let q4_ple_bufs = q4_ple_layers
            .iter()
            .map(|p| vec![0.0f32; p.ple_embed_dim])
            .collect();
        Self {
            gemma4_ple: model.gemma4_ple.as_ref(),
            ple_tok_buf: model
                .gemma4_ple
                .as_ref()
                .map(|p| vec![0.0f32; model.arch.num_hidden_layers * p.ple_dim]),
            q4_ple_layers,
            q4_ple_prevs,
            q4_ple_bufs,
        }
    }

    pub(super) fn has_q4_ple(&self) -> bool {
        !self.q4_ple_layers.is_empty()
    }

    pub(super) fn q4_ple_parts_mut(&mut self) -> Option<(&'a [Qwen4PleLayer], &mut [Vec<u32>])> {
        if self.q4_ple_layers.is_empty() {
            None
        } else {
            Some((self.q4_ple_layers, &mut self.q4_ple_prevs))
        }
    }

    pub(super) fn compute_gemma4_ple_vec(&mut self, tok_id: u32) -> Result<Option<Vec<f32>>, InferError> {
        let (Some(ple), Some(buf)) = (self.gemma4_ple, self.ple_tok_buf.as_mut()) else {
            return Ok(None);
        };
        let tid = (tok_id as usize).min(ple.embed_tokens_per_layer.rows().saturating_sub(1));
        ple.embed_tokens_per_layer.read_row_into(tid, buf)?;
        let scale = ple.embed_scale();
        for v in buf.iter_mut() {
            *v *= scale;
        }
        Ok(Some(buf.clone()))
    }

    /// Computes a single-token PLE row vector without mutating `q4_ple_prevs`.
    ///
    /// - Gemma-4 PLE (when `!has_gpu_ple_table`): `[num_layers * ple_dim]`
    /// - Qwen4 `q4_ple`: `[sum(ple_embed_dim)]` computed from a staged copy of `q4_ple_prevs`
    ///
    /// Call [`Self::commit_step_ple_token`] ONLY after the GPU step completes so cancellation or
    /// fallback paths never drift `q4_ple_prevs`.
    pub(super) fn compute_step_ple_vec(
        &mut self,
        token_id: u32,
        has_gpu_ple_table: bool,
    ) -> Result<Option<Vec<f32>>, InferError> {
        if self.gemma4_ple.is_some() && !has_gpu_ple_table {
            return self.compute_gemma4_ple_vec(token_id);
        }
        if !self.q4_ple_layers.is_empty() {
            let total_dim: usize = self.q4_ple_layers.iter().map(|l| l.ple_embed_dim).sum();
            let mut out = Vec::with_capacity(total_dim);
            for ((ple, prev), buf) in self
                .q4_ple_layers
                .iter()
                .zip(self.q4_ple_prevs.iter())
                .zip(self.q4_ple_bufs.iter_mut())
            {
                let mut staged_prev = prev.clone();
                ple.lookup_ngram_embed(token_id, &mut staged_prev, buf)?;
                out.extend_from_slice(buf);
            }
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// Commits one completed decode token into `q4_ple_prevs` after a successful step.
    pub(super) fn commit_step_ple_token(&mut self, token_id: u32) {
        advance_q4_ple_prevs(&mut self.q4_ple_prevs, &[token_id]);
    }

    pub(super) fn upload(
        &mut self,
        graph: &MetalCausalGraph,
        tok_id: u32,
        force_host_gemma4: bool,
    ) -> Result<(), InferError> {
        if (force_host_gemma4 || !graph.has_gpu_ple_table())
            && let (Some(ple), Some(buf)) = (self.gemma4_ple, self.ple_tok_buf.as_mut())
        {
            let tid = (tok_id as usize).min(ple.embed_tokens_per_layer.rows().saturating_sub(1));
            ple.embed_tokens_per_layer.read_row_into(tid, buf)?;
            let scale = ple.embed_scale();
            for v in buf.iter_mut() {
                *v *= scale;
            }
            graph.set_ple_tok(buf)?;
        }
        for ((ple, prev), buf) in self
            .q4_ple_layers
            .iter()
            .zip(self.q4_ple_prevs.iter_mut())
            .zip(self.q4_ple_bufs.iter_mut())
        {
            ple.lookup_ngram_embed(tok_id, prev, buf)?;
            graph.set_qwen4_ple_layer_embed(ple.layer_idx, buf)?;
        }
        Ok(())
    }
}

pub(super) struct PrefillPhaseConfig<'a> {
    pub(super) radix_hit_tokens: usize,
    pub(super) greedy_gpu: bool,
    pub(super) has_gdn: bool,
    pub(super) has_mrope: bool,
    pub(super) mrope_sec: [u32; 2],
    pub(super) gdn_checkpoints: &'a [(usize, GdnAnchorBoundary)],
    pub(super) use_varlen: bool,
}

impl CausalLmModel {
    pub(super) fn run_metal_prefill_phase(
        &self,
        run: &MetalGraphRunCtx<'_>,
        step: MetalStepTarget<'_>,
        cfg: PrefillPhaseConfig<'_>,
        scratch: &mut MetalDecodeScratch<'_>,
    ) -> Result<u32, InferError> {
        let graph = run.graph;
        let prompt_ids = &run.prepared.prompt_ids;
        let rem = &prompt_ids[cfg.radix_hit_tokens..];
        let has_media = run.prepared.has_media();
        let has_q4_ple = self
            .qwen4
            .as_ref()
            .is_some_and(|q| !q.ple_layers.is_empty());
        let mut prefill_ctrl = self.build_metal_prefill_controller()?;

        if !has_media
            && !has_q4_ple
            && self.gemma4_ple.is_some()
            && (graph.has_gpu_ple_table() || graph.supports_prefill_tokens_ple())
        {
            let ple = self.gemma4_ple.as_ref().ok_or_else(|| {
                InferError::InvalidArtifact("missing gemma4_ple state".to_owned())
            })?;
            return self.prefill_metal_chunked(
                &mut prefill_ctrl,
                MetalChunkPrefillArgs {
                    graph,
                    req_id: step.req_id,
                    slot_idx: step.slot_idx,
                    priority: step.priority,
                    slot_dirtied: scratch.slot_dirtied,
                    tokens: rem,
                    start_pos: cfg.radix_hit_tokens,
                    emit_final_logits: !cfg.greedy_gpu,
                    logits: scratch.logits,
                    ple: Some(ple),
                    q4_ple: None,
                    cancel: step.cancel,
                    stop_abort: step.stop_abort,
                    use_varlen: cfg.use_varlen,
                },
            );
        }

        if !has_media
            && has_q4_ple
            && (graph.supports_prefill_tokens_ple()
                || (cfg.use_varlen && self.varlen_batch.is_active()))
        {
            let chunk_args = MetalChunkPrefillArgs {
                graph,
                req_id: step.req_id,
                slot_idx: step.slot_idx,
                priority: step.priority,
                slot_dirtied: scratch.slot_dirtied,
                tokens: rem,
                start_pos: cfg.radix_hit_tokens,
                emit_final_logits: !cfg.greedy_gpu,
                logits: scratch.logits,
                ple: None,
                q4_ple: scratch.ple.q4_ple_parts_mut(),
                cancel: step.cancel,
                stop_abort: step.stop_abort,
                use_varlen: cfg.use_varlen,
            };
            return if !cfg.gdn_checkpoints.is_empty() {
                self.prefill_metal_with_gdn_checkpoints(
                    &mut prefill_ctrl,
                    chunk_args,
                    prompt_ids,
                    cfg.gdn_checkpoints,
                    run.effective_salt,
                )
            } else {
                self.prefill_metal_chunked(&mut prefill_ctrl, chunk_args)
            };
        }

        if has_media || self.gemma4_ple.is_some() || has_q4_ple {
            let zero_ple_tok = self
                .gemma4_ple
                .as_ref()
                .map(|p| vec![0.0f32; self.arch.num_hidden_layers * p.ple_dim]);
            let zero_q4_ples: Vec<(usize, Vec<f32>)> = self
                .qwen4
                .as_ref()
                .map_or(&[][..], |q| q.ple_layers.as_slice())
                .iter()
                .map(|p| (p.layer_idx, vec![0.0f32; p.ple_embed_dim]))
                .collect();
            let mut last_id = 0u32;
            let can_batch_text = !cfg.has_mrope
                && (!cfg.has_gdn || cfg.gdn_checkpoints.is_empty())
                && ((self.gemma4_ple.is_none() && !has_q4_ple)
                    || graph.has_gpu_ple_table()
                    || (cfg.use_varlen && self.varlen_batch.is_active())
                    || graph.supports_prefill_tokens_ple());
            let mut i = 0usize;
            while i < rem.len() {
                if step.cancel.load(Ordering::Acquire)
                    || step.stop_abort.is_some_and(|s| s.load(Ordering::Acquire))
                {
                    return Err(InferError::Cancelled);
                }
                let pos = cfg.radix_hit_tokens + i;
                if let Some(vis_vec) = run.prepared.embedding_at(pos) {
                    let _step_permit = step.acquire(self, true)?;
                    *scratch.slot_dirtied = true;
                    let is_last = i + 1 == rem.len();
                    let out_logits = if is_last && !cfg.greedy_gpu {
                        Some(&mut scratch.logits[..])
                    } else {
                        None
                    };
                    if let Some(zeros) = &zero_ple_tok {
                        graph.set_ple_tok(zeros)?;
                    }
                    for (layer_idx, zeros) in &zero_q4_ples {
                        graph.set_qwen4_ple_layer_embed(*layer_idx, zeros)?;
                    }
                    last_id = if cfg.has_mrope
                        && let Some([ct, ch, cw]) = run.prepared.position_3d_at(pos)
                    {
                        graph.forward_embed_mrope(
                            vis_vec,
                            pos,
                            [ct.max(0) as u32, ch.max(0) as u32, cw.max(0) as u32],
                            cfg.mrope_sec,
                            out_logits,
                        )?
                    } else {
                        graph.forward_embed(vis_vec, pos, out_logits)?
                    };
                    drop(_step_permit);
                    let _ = self.step_coordinator.sync_prefilled_tokens(step.req_id, pos + 1);
                    i += 1;
                } else if can_batch_text {
                    let mut end = i + 1;
                    while end < rem.len()
                        && run.prepared.embedding_at(cfg.radix_hit_tokens + end).is_none()
                    {
                        end += 1;
                    }
                    let seg = &rem[i..end];
                    let is_last = end == rem.len();
                    last_id = self.prefill_metal_chunked(
                        &mut prefill_ctrl,
                        MetalChunkPrefillArgs {
                            graph,
                            req_id: step.req_id,
                            slot_idx: step.slot_idx,
                            priority: step.priority,
                            slot_dirtied: scratch.slot_dirtied,
                            tokens: seg,
                            start_pos: pos,
                            emit_final_logits: is_last && !cfg.greedy_gpu,
                            logits: scratch.logits,
                            ple: self.gemma4_ple.as_ref(),
                            q4_ple: scratch.ple.q4_ple_parts_mut(),
                    cancel: step.cancel,
                    stop_abort: step.stop_abort,
                    use_varlen: cfg.use_varlen,
                },
            )?;
            i = end;
                } else {
                    let _step_permit = step.acquire(self, true)?;
                    *scratch.slot_dirtied = true;
                    let tok = rem[i];
                    let is_last = i + 1 == rem.len();
                    let out_logits = if is_last && !cfg.greedy_gpu {
                        Some(&mut scratch.logits[..])
                    } else {
                        None
                    };
                    let use_mrope_embed =
                        cfg.has_mrope && run.prepared.position_3d_at(pos).is_some();
                    scratch.ple.upload(graph, tok, use_mrope_embed)?;
                    last_id = if cfg.has_mrope
                        && let Some([ct, ch, cw]) = run.prepared.position_3d_at(pos)
                    {
                        self.token_scaled_embed(tok, scratch.mrope_tok_emb);
                        graph.forward_embed_mrope(
                            scratch.mrope_tok_emb,
                            pos,
                            [ct.max(0) as u32, ch.max(0) as u32, cw.max(0) as u32],
                            cfg.mrope_sec,
                            out_logits,
                        )?
                    } else {
                        graph.forward_token(tok, pos, out_logits)?
                    };
                    if let Some(&(_, boundary)) =
                        cfg.gdn_checkpoints.iter().find(|&&(cp, _)| cp == pos + 1)
                    {
                        self.capture_metal_gdn_anchor(
                            graph,
                            run.effective_salt,
                            &prompt_ids[..pos + 1],
                            boundary,
                            run.req.envelope.no_disk_cache,
                        )?;
                    }
                    drop(_step_permit);
                    let _ = self.step_coordinator.sync_prefilled_tokens(step.req_id, pos + 1);
                    i += 1;
                }
            }
            return Ok(last_id);
        }

        let chunk_args = MetalChunkPrefillArgs {
            graph,
            req_id: step.req_id,
            slot_idx: step.slot_idx,
            priority: step.priority,
            slot_dirtied: scratch.slot_dirtied,
            tokens: rem,
            start_pos: cfg.radix_hit_tokens,
            emit_final_logits: !cfg.greedy_gpu,
            logits: scratch.logits,
            ple: None,
            q4_ple: None,
            cancel: step.cancel,
            stop_abort: step.stop_abort,
            use_varlen: cfg.use_varlen,
        };
        if !cfg.gdn_checkpoints.is_empty() {
            self.prefill_metal_with_gdn_checkpoints(
                &mut prefill_ctrl,
                chunk_args,
                prompt_ids,
                cfg.gdn_checkpoints,
                run.effective_salt,
            )
        } else {
            self.prefill_metal_chunked(&mut prefill_ctrl, chunk_args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::advance_q4_ple_prevs;

    #[test]
    fn advance_q4_ple_prevs_handles_partial_consumed_and_exact_windows() {
        let eos = 999u32;
        let mut prevs = vec![vec![eos, eos, eos], vec![eos], vec![]];
        // Partial prefill consumed 2 of 5 tokens: [10, 11]
        advance_q4_ple_prevs(&mut prevs, &[10, 11]);
        assert_eq!(prevs[0], vec![eos, 10, 11]);
        assert_eq!(prevs[1], vec![11]);
        assert!(prevs[2].is_empty());

        // Remaining 3 tokens consumed: [12, 13, 14]
        advance_q4_ple_prevs(&mut prevs, &[12, 13, 14]);
        assert_eq!(prevs[0], vec![12, 13, 14]);
        assert_eq!(prevs[1], vec![14]);

        // Single decode token commit: 15
        advance_q4_ple_prevs(&mut prevs, &[15]);
        assert_eq!(prevs[0], vec![13, 14, 15]);
        assert_eq!(prevs[1], vec![15]);

        // Empty slice is a no-op (cancel/rollback safety).
        advance_q4_ple_prevs(&mut prevs, &[]);
        assert_eq!(prevs[0], vec![13, 14, 15]);
        assert_eq!(prevs[1], vec![15]);
    }
}
