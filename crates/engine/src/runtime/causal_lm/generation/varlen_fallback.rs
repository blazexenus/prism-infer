//! Varlen batch packing, `VarlenBatchBackend` dispatch, and legacy fallback execution.

use std::cmp::Reverse;

use prism_hal::HalError;
use prism_hal::metal_graph::{
    BatchDecodeInput, MetalCausalGraph, MetalSampleParams, PRISM_KV_BLOCK_SIZE,
    PRISM_MAX_PAGED_SEQS, PRISM_MAX_VARLEN_TOKENS, VarlenBatchInput, VarlenSeqDesc,
};

use crate::error::InferError;

use super::batch_decode::OwnedSampleParams;
use super::varlen_batch::{
    DrainedSlice, PendingVarlenTicket, VarlenStepOutcome, VarlenTicketKind,
};

/// Backend execution abstraction for Phase 2 varlen batching and legacy fallback.
pub trait VarlenBatchBackend: Send + Sync {
    fn supports_varlen(&self) -> bool;
    fn kv_slot_count(&self) -> usize;
    fn forward_varlen_batch(
        &self,
        input: &VarlenBatchInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError>;
    fn fallback_batch_decode(
        &self,
        input: &BatchDecodeInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError>;
    fn fallback_single_decode(
        &self,
        slot_idx: usize,
        token_id: u32,
        pos: usize,
        ple_tok: Option<&[f32]>,
        sample_params: Option<&MetalSampleParams<'_>>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, InferError>;
    fn fallback_prefill_chunk(
        &self,
        slot_idx: usize,
        tokens: &[u32],
        start_pos: usize,
        ple_batch: Option<&[f32]>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, InferError>;
}

impl VarlenBatchBackend for MetalCausalGraph {
    fn supports_varlen(&self) -> bool {
        self.supports_phase2_varlen()
    }

    fn kv_slot_count(&self) -> usize {
        MetalCausalGraph::kv_slot_count(self) as usize
    }

    fn forward_varlen_batch(
        &self,
        input: &VarlenBatchInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError> {
        MetalCausalGraph::forward_varlen_batch(self, input, out_logits, out_tokens)
    }

    fn fallback_batch_decode(
        &self,
        input: &BatchDecodeInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError> {
        self.forward_batch_tokens(input, out_logits, out_tokens)
    }

    fn fallback_single_decode(
        &self,
        slot_idx: usize,
        token_id: u32,
        pos: usize,
        ple_tok: Option<&[f32]>,
        sample_params: Option<&MetalSampleParams<'_>>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, InferError> {
        let hw_slot = slot_idx % (MetalCausalGraph::kv_slot_count(self) as usize).max(1);
        self.select_kv_slot(hw_slot as u32)?;
        if let Some(ple) = ple_tok {
            self.set_ple_tok(ple)?;
        }
        if let Some(sp) = sample_params {
            let sampled = self.forward_token_sampled(token_id, pos, sp)?;
            if sampled.nan_detected {
                return Err(InferError::InvalidArtifact(
                    "numerical divergence: device sampler reported no finite allowed logit"
                        .to_owned(),
                ));
            }
            Ok(sampled.token_id)
        } else {
            Ok(self.forward_token(token_id, pos, out_logits)?)
        }
    }

    fn fallback_prefill_chunk(
        &self,
        slot_idx: usize,
        tokens: &[u32],
        start_pos: usize,
        ple_batch: Option<&[f32]>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, InferError> {
        let hw_slot = slot_idx % (MetalCausalGraph::kv_slot_count(self) as usize).max(1);
        self.select_kv_slot(hw_slot as u32)?;
        if let Some(ple) = ple_batch {
            Ok(self.prefill_tokens_ple(tokens, ple, start_pos, out_logits)?)
        } else {
            Ok(self.prefill_tokens(tokens, start_pos, out_logits)?)
        }
    }
}

pub(super) struct BatchExecReport {
    pub(super) outcomes: Vec<Result<VarlenStepOutcome, InferError>>,
    pub(super) used_varlen_kernel: bool,
    pub(super) total_tokens: usize,
    pub(super) decode_tokens: usize,
    pub(super) prefill_tokens: usize,
}

pub(super) fn drain_mixed_varlen_batch(
    pending: &mut Vec<PendingVarlenTicket>,
    leader_ticket_id: u64,
) -> Vec<DrainedSlice> {
    let max_seqs = PRISM_MAX_PAGED_SEQS as usize;
    let max_tokens = PRISM_MAX_VARLEN_TOKENS as usize;
    let mut drained = Vec::with_capacity(pending.len().min(max_seqs));
    let mut seen_seqs = 0_u64;
    let mut used_tokens = 0usize;
    let mut want_ple: Option<bool> = None;

    if let Some(pos) = pending.iter().position(|t| t.ticket_id == leader_ticket_id) {
        let first = pending.remove(pos);
        if first.ticket.seq_id < max_seqs {
            let take = first.ticket.tokens.len().min(max_tokens);
            let emit = first.ticket.emit_final_output && take == first.ticket.tokens.len();
            seen_seqs |= 1_u64 << first.ticket.seq_id;
            used_tokens += take;
            want_ple = Some(first.ticket.ple_batch.is_some());
            drained.push(DrainedSlice {
                ticket_id: first.ticket_id,
                ticket: first.ticket,
                take_len: take,
                emit_output: emit,
            });
        } else {
            pending.insert(pos, first);
        }
    }

    let mut remaining = Vec::new();
    let mut candidates: Vec<PendingVarlenTicket> = std::mem::take(pending);
    candidates.sort_by_key(|p| {
        let kind_rank = match p.ticket.kind {
            VarlenTicketKind::Decode => 0_u8,
            VarlenTicketKind::PrefillChunk => 1_u8,
        };
        (kind_rank, Reverse(p.ticket.priority), p.ticket_id)
    });

    for item in candidates {
        let seq_ok =
            item.ticket.seq_id < max_seqs && (seen_seqs & (1_u64 << item.ticket.seq_id)) == 0;
        let ple_ok = want_ple.is_none_or(|w| w == item.ticket.ple_batch.is_some());
        let rem_toks = max_tokens.saturating_sub(used_tokens);
        if drained.len() < max_seqs && seq_ok && ple_ok && rem_toks > 0 {
            let take = item.ticket.tokens.len().min(rem_toks);
            let emit = item.ticket.emit_final_output && take == item.ticket.tokens.len();
            seen_seqs |= 1_u64 << item.ticket.seq_id;
            used_tokens += take;
            want_ple = Some(item.ticket.ple_batch.is_some());
            drained.push(DrainedSlice {
                ticket_id: item.ticket_id,
                ticket: item.ticket,
                take_len: take,
                emit_output: emit,
            });
        } else {
            remaining.push(item);
        }
    }
    *pending = remaining;
    drained.sort_by_key(|d| {
        let kind_rank = match d.ticket.kind {
            VarlenTicketKind::Decode => 0_u8,
            VarlenTicketKind::PrefillChunk => 1_u8,
        };
        (kind_rank, Reverse(d.ticket.priority), d.ticket_id)
    });
    drained
}

pub(super) fn run_varlen_or_fallback<B: VarlenBatchBackend + ?Sized>(
    backend: &B,
    varlen_active: bool,
    on_unavailable: impl FnOnce(),
    drained: &[DrainedSlice],
) -> BatchExecReport {
    let total_tokens: usize = drained.iter().map(|d| d.take_len).sum();
    let decode_tokens: usize = drained
        .iter()
        .filter(|d| d.ticket.kind == VarlenTicketKind::Decode)
        .map(|d| d.take_len)
        .sum();
    let prefill_tokens = total_tokens.saturating_sub(decode_tokens);

    if !varlen_active || !backend.supports_varlen() {
        return BatchExecReport {
            outcomes: execute_fallback_slices(backend, drained),
            used_varlen_kernel: false,
            total_tokens,
            decode_tokens,
            prefill_tokens,
        };
    }

    let mut seqs = Vec::with_capacity(drained.len());
    let mut block_tables = Vec::new();
    let mut token_ids = Vec::with_capacity(total_tokens);
    let mut positions = Vec::with_capacity(total_tokens);
    let mut output_mask = Vec::with_capacity(total_tokens);
    let has_ple = drained[0].ticket.ple_batch.is_some();
    let mut ple_tok_batch = Vec::new();
    let (mut output_count, mut any_sampled, mut any_wants_logits) = (0usize, false, false);

    for d in drained {
        let tok_off = token_ids.len() as u32;
        let blk_off = block_tables.len() as u32;
        let req_blocks = (d.ticket.start_pos + d.take_len).div_ceil(PRISM_KV_BLOCK_SIZE as usize);
        let take_blocks = d.ticket.block_table.len().min(req_blocks.max(1));
        block_tables.extend_from_slice(&d.ticket.block_table[..take_blocks]);
        token_ids.extend_from_slice(&d.ticket.tokens[..d.take_len]);
        for i in 0..d.take_len {
            positions.push((d.ticket.start_pos + i) as u32);
            output_mask.push(d.emit_output && i + 1 == d.take_len);
        }
        if d.emit_output {
            output_count += 1;
            any_sampled |= d.ticket.sample_params.is_some();
            any_wants_logits |= d.ticket.wants_logits;
        }
        if has_ple && let Some(ple) = d.ticket.ple_batch.as_deref() {
            let row_len = ple.len() / d.ticket.tokens.len().max(1);
            ple_tok_batch.extend_from_slice(&ple[..d.take_len * row_len]);
        }
        seqs.push(VarlenSeqDesc {
            seq_id: d.ticket.seq_id as u32,
            token_offset: tok_off,
            token_count: d.take_len as u32,
            start_pos: d.ticket.start_pos as u32,
            block_table_offset: blk_off,
            num_blocks: take_blocks as u32,
        });
    }

    let sample_params = if any_sampled && output_count > 0 {
        Some(
            drained
                .iter()
                .filter(|d| d.emit_output)
                .map(|d| {
                    d.ticket
                        .sample_params
                        .as_ref()
                        .map_or_else(MetalSampleParams::default, OwnedSampleParams::as_metal_params)
                })
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };

    let vocab_size = drained.iter().filter(|d| d.ticket.wants_logits).map(|d| d.ticket.vocab_size).max().unwrap_or(0);
    let mut out_logits = if any_wants_logits && output_count > 0 {
        vec![0.0_f32; output_count * vocab_size]
    } else {
        Vec::new()
    };
    let mut out_tokens = vec![0_u32; output_count];
    let input = VarlenBatchInput {
        seqs: &seqs,
        block_tables: &block_tables,
        token_ids: &token_ids,
        positions: &positions,
        output_mask: &output_mask,
        ple_tok_batch: has_ple.then_some(ple_tok_batch.as_slice()),
        sample_params: sample_params.as_deref(),
    };
    let logits_opt = (!out_logits.is_empty()).then_some(out_logits.as_mut_slice());
    match backend.forward_varlen_batch(&input, logits_opt, &mut out_tokens) {
        Ok(()) => {
            let mut outcomes = Vec::with_capacity(drained.len());
            let mut out_idx = 0usize;
            for d in drained {
                if d.emit_output {
                    let tok = out_tokens[out_idx];
                    let logits = (d.ticket.wants_logits && !out_logits.is_empty()).then(|| {
                        out_logits[out_idx * vocab_size..(out_idx + 1) * vocab_size].to_vec()
                    });
                    out_idx += 1;
                    outcomes.push(Ok(VarlenStepOutcome {
                        consumed_tokens: d.take_len,
                        next_token: Some(tok),
                        logits,
                        used_varlen_kernel: true,
                    }));
                } else {
                    outcomes.push(Ok(VarlenStepOutcome {
                        consumed_tokens: d.take_len,
                        next_token: None,
                        logits: None,
                        used_varlen_kernel: true,
                    }));
                }
            }
            BatchExecReport {
                outcomes,
                used_varlen_kernel: true,
                total_tokens,
                decode_tokens,
                prefill_tokens,
            }
        }
        Err(HalError::Unavailable(_)) => {
            on_unavailable();
            BatchExecReport {
                outcomes: execute_fallback_slices(backend, drained),
                used_varlen_kernel: false,
                total_tokens,
                decode_tokens,
                prefill_tokens,
            }
        }
        Err(err) => {
            let msg = err.to_string();
            BatchExecReport {
                outcomes: (0..drained.len())
                    .map(|_| Err(InferError::Hal(HalError::KernelFailed(msg.clone()))))
                    .collect(),
                used_varlen_kernel: false,
                total_tokens,
                decode_tokens,
                prefill_tokens,
            }
        }
    }
}

pub(super) fn execute_fallback_slices<B: VarlenBatchBackend + ?Sized>(
    backend: &B,
    drained: &[DrainedSlice],
) -> Vec<Result<VarlenStepOutcome, InferError>> {
    let mut results: Vec<Option<Result<VarlenStepOutcome, InferError>>> =
        (0..drained.len()).map(|_| None).collect();
    let max_static = backend.kv_slot_count();

    let mut seen_slots = 0_u32;
    let mut batch_idx = Vec::new();
    for (idx, d) in drained.iter().enumerate() {
        if d.ticket.kind == VarlenTicketKind::Decode
            && d.take_len == 1
            && !d.ticket.wants_logits
            && d.ticket.slot_idx < max_static
            && max_static <= 32
            && (seen_slots & (1_u32 << d.ticket.slot_idx)) == 0
        {
            seen_slots |= 1_u32 << d.ticket.slot_idx;
            batch_idx.push(idx);
        }
    }
    if batch_idx.len() >= 2 {
        let mut token_ids = Vec::with_capacity(batch_idx.len());
        let mut positions = Vec::with_capacity(batch_idx.len());
        let mut kv_slots = Vec::with_capacity(batch_idx.len());
        let has_ple = drained[batch_idx[0]].ticket.ple_batch.is_some();
        let mut ple_buf = Vec::new();
        let any_sampled = batch_idx
            .iter()
            .any(|&i| drained[i].ticket.sample_params.is_some());
        let mut sample_params = Vec::new();
        for &i in &batch_idx {
            let t = &drained[i].ticket;
            token_ids.push(t.tokens[0]);
            positions.push(t.start_pos as u32);
            kv_slots.push(t.slot_idx as u32);
            if has_ple && let Some(p) = t.ple_batch.as_deref() {
                ple_buf.extend_from_slice(p);
            }
            if any_sampled {
                sample_params.push(
                    t.sample_params
                        .as_ref()
                        .map_or_else(MetalSampleParams::default, OwnedSampleParams::as_metal_params),
                );
            }
        }
        let mut out_tokens = vec![0_u32; batch_idx.len()];
        let batch_input = BatchDecodeInput {
            token_ids: &token_ids,
            positions: &positions,
            kv_slots: &kv_slots,
            ple_tok_batch: has_ple.then_some(ple_buf.as_slice()),
            sample_params: any_sampled.then_some(sample_params.as_slice()),
        };
        if backend
            .fallback_batch_decode(&batch_input, None, &mut out_tokens)
            .is_ok()
        {
            for (pos_idx, &orig_idx) in batch_idx.iter().enumerate() {
                results[orig_idx] = Some(Ok(VarlenStepOutcome {
                    consumed_tokens: 1,
                    next_token: Some(out_tokens[pos_idx]),
                    logits: None,
                    used_varlen_kernel: false,
                }));
            }
        }
    }

    for (idx, d) in drained.iter().enumerate() {
        if results[idx].is_some() {
            continue;
        }
        let mut logits_buf = if d.emit_output && d.ticket.wants_logits && d.ticket.vocab_size > 0 {
            Some(vec![0.0_f32; d.ticket.vocab_size])
        } else {
            None
        };
        let res = match d.ticket.kind {
            VarlenTicketKind::Decode => {
                let sp = d
                    .ticket
                    .sample_params
                    .as_ref()
                    .map(OwnedSampleParams::as_metal_params);
                backend
                    .fallback_single_decode(
                        d.ticket.slot_idx,
                        d.ticket.tokens[0],
                        d.ticket.start_pos,
                        d.ticket.ple_batch.as_deref(),
                        sp.as_ref(),
                        logits_buf.as_deref_mut(),
                    )
                    .map(|tok| VarlenStepOutcome {
                        consumed_tokens: 1,
                        next_token: Some(tok),
                        logits: logits_buf,
                        used_varlen_kernel: false,
                    })
            }
            VarlenTicketKind::PrefillChunk => {
                let ple_slice = d.ticket.ple_batch.as_deref().map(|p| {
                    let row_len = p.len() / d.ticket.tokens.len().max(1);
                    &p[..d.take_len * row_len]
                });
                backend
                    .fallback_prefill_chunk(
                        d.ticket.slot_idx,
                        &d.ticket.tokens[..d.take_len],
                        d.ticket.start_pos,
                        ple_slice,
                        logits_buf.as_deref_mut(),
                    )
                    .map(|tok| VarlenStepOutcome {
                        consumed_tokens: d.take_len,
                        next_token: d.emit_output.then_some(tok),
                        logits: logits_buf,
                        used_varlen_kernel: false,
                    })
            }
        };
        results[idx] = Some(res);
    }

    results
        .into_iter()
        .map(|r| {
            r.unwrap_or_else(|| {
                Err(InferError::InvalidRequest(
                    "missing varlen fallback outcome".to_owned(),
                ))
            })
        })
        .collect()
}
