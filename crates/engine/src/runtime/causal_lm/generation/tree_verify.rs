//! Speculative tree verification helper for `MetalCausalGraph::verify_tree_tokens`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::runtime::tokenizer::{HfTokenizer, IncrementalUtf8Decoder};
use crate::scheduler::{
    PromptLookupSpeculator, SpeculativeStepBudgetController, SuffixDraftTree,
};

use super::super::spec_offload::{SpecOffloadConfig, propose_predicted_output_draft};
use super::StopTokenSet;

pub(super) struct TreeVerifyStepArgs<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) tree: &'a SuffixDraftTree,
    pub(super) sampled: u32,
    pub(super) pos: usize,
    pub(super) max_gen: usize,
    pub(super) has_shadow_state: bool,
    pub(super) has_sliding_window: bool,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) tokenizer: &'a HfTokenizer,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
}

pub(super) struct TreeVerifyStepOutcome {
    pub(super) accepted_drafts: usize,
    pub(super) total_nodes_committed: usize,
    pub(super) next_id: u32,
    pub(super) hit_eos: bool,
    pub(super) rolled_back: bool,
    pub(super) verify_us: u64,
}

pub(super) struct LinearVerifyStepArgs<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) draft: &'a [u32],
    pub(super) sampled: u32,
    pub(super) pos: usize,
    pub(super) has_shadow_state: bool,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) tokenizer: &'a HfTokenizer,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
}

pub(super) fn try_verify_linear_tokens_metal<F>(
    args: LinearVerifyStepArgs<'_>,
    generated_ids: &mut Vec<u32>,
    spec_context: &mut Vec<u32>,
    kv_tokens: &mut Vec<u32>,
    utf8_dec: &mut IncrementalUtf8Decoder,
    emitted_text: &mut String,
    on_delta: &mut F,
) -> Result<Option<TreeVerifyStepOutcome>, InferError>
where
    F: FnMut(&str),
{
    let LinearVerifyStepArgs {
        graph,
        draft,
        sampled,
        pos,
        has_shadow_state,
        stop_tokens,
        tokenizer,
        cancel,
        stop_abort,
    } = args;
    if cancel.load(Ordering::Acquire) {
        return Err(InferError::Cancelled);
    }
    if draft.is_empty() || stop_abort.is_some_and(|s| s.load(Ordering::Acquire)) {
        return Ok(None);
    }
    let mut verify_in = Vec::with_capacity(1 + draft.len());
    verify_in.push(sampled);
    verify_in.extend_from_slice(draft);
    if has_shadow_state {
        graph.capture_state_shadow()?;
    }
    let t_ver = Instant::now();
    let Ok(preds) = graph.verify_tokens(&verify_in, pos) else {
        if has_shadow_state {
            let _ = graph.rollback_state_shadow();
        }
        return Ok(None);
    };
    let verify_us = t_ver.elapsed().as_micros() as u64;
    if cancel.load(Ordering::Acquire) {
        if has_shadow_state {
            let _ = graph.rollback_state_shadow();
        }
        return Err(InferError::Cancelled);
    }
    kv_tokens.push(sampled);
    let mut accepted = 0usize;
    let mut hit_eos = false;
    for (k, &d_tok) in draft.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            if has_shadow_state {
                let _ = graph.rollback_state_shadow();
            }
            return Err(InferError::Cancelled);
        }
        if preds[k] != d_tok {
            break;
        }
        if stop_tokens.is_stop(d_tok) {
            hit_eos = true;
            break;
        }
        accepted += 1;
        kv_tokens.push(d_tok);
        generated_ids.push(d_tok);
        spec_context.push(d_tok);
        let d_delta = utf8_dec.push_token(tokenizer, d_tok);
        if !d_delta.is_empty() {
            on_delta(&d_delta);
            emitted_text.push_str(&d_delta);
        }
    }
    let rolled_back = accepted < draft.len();
    if rolled_back && has_shadow_state {
        graph.rollback_state_shadow()?;
        for (idx, &tok) in verify_in[..1 + accepted].iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(InferError::Cancelled);
            }
            let _ = graph.forward_token(tok, pos + idx, None)?;
        }
    }
    Ok(Some(TreeVerifyStepOutcome {
        accepted_drafts: accepted,
        total_nodes_committed: 1 + accepted,
        next_id: preds[accepted],
        hit_eos,
        rolled_back,
        verify_us,
    }))
}

fn validate_tree_verify_node_count(tree_len: usize) -> Result<usize, InferError> {
    let total_nodes = tree_len.saturating_add(1);
    if total_nodes > 64 {
        return Err(InferError::InvalidRequest(format!(
            "speculative tree verify total_nodes {total_nodes} exceeds u64 mask width 64"
        )));
    }
    Ok(total_nodes)
}

pub(super) fn try_verify_suffix_tree_metal<F>(
    args: TreeVerifyStepArgs<'_>,
    generated_ids: &mut Vec<u32>,
    spec_context: &mut Vec<u32>,
    kv_tokens: &mut Vec<u32>,
    utf8_dec: &mut IncrementalUtf8Decoder,
    emitted_text: &mut String,
    on_delta: &mut F,
) -> Result<Option<TreeVerifyStepOutcome>, InferError>
where
    F: FnMut(&str),
{
    let TreeVerifyStepArgs {
        graph,
        tree,
        sampled,
        pos,
        max_gen,
        has_shadow_state,
        has_sliding_window,
        stop_tokens,
        tokenizer,
        cancel,
        stop_abort,
    } = args;
    if cancel.load(Ordering::Acquire) {
        return Err(InferError::Cancelled);
    }
    let total_nodes = validate_tree_verify_node_count(tree.len())?;
    if has_sliding_window
        || !graph.supports_verify_tree_tokens()
        || tree.is_empty()
        || stop_abort.is_some_and(|s| s.load(Ordering::Acquire))
    {
        return Ok(None);
    }
    let mut tree_tokens = Vec::with_capacity(total_nodes);
    tree_tokens.push(sampled);
    tree_tokens.extend_from_slice(&tree.tokens);

    let mut parents = Vec::with_capacity(total_nodes);
    parents.push(None);
    for &p in &tree.parent_indices {
        parents.push(Some(if p < 0 { 0 } else { (p as usize) + 1 }));
    }

    let mut depths = vec![0u32; total_nodes];
    let mut positions = vec![pos as u32; total_nodes];
    let mut tree_masks = vec![0u64; total_nodes];
    tree_masks[0] = 1u64;
    for i in 1..total_nodes {
        let p = parents[i].unwrap_or(0);
        depths[i] = depths[p] + 1;
        positions[i] = (pos as u32) + depths[i];
        tree_masks[i] = tree_masks[p] | (1u64 << i);
    }

    if has_shadow_state {
        graph.capture_state_shadow()?;
    }
    let t_ver = Instant::now();
    let Ok(preds) = graph.verify_tree_tokens(&tree_tokens, &positions, &tree_masks, pos, None)
    else {
        if has_shadow_state {
            let _ = graph.rollback_state_shadow();
        }
        return Ok(None);
    };
    let verify_us = t_ver.elapsed().as_micros() as u64;
    if cancel.load(Ordering::Acquire) {
        if has_shadow_state {
            let _ = graph.rollback_state_shadow();
        }
        return Err(InferError::Cancelled);
    }

    kv_tokens.push(sampled);
    let mut accepted_nodes = vec![0usize];
    let mut hit_eos = false;
    let mut cur = 0usize;
    while generated_ids.len() < max_gen {
        if cancel.load(Ordering::Acquire) {
            if has_shadow_state {
                let _ = graph.rollback_state_shadow();
            }
            return Err(InferError::Cancelled);
        }
        let expected = preds[cur];
        let next_child = (cur + 1..total_nodes)
            .find(|&c| parents[c] == Some(cur) && tree_tokens[c] == expected);
        let Some(child) = next_child else {
            break;
        };
        if stop_tokens.is_stop(expected) {
            hit_eos = true;
            break;
        }
        accepted_nodes.push(child);
        kv_tokens.push(expected);
        generated_ids.push(expected);
        spec_context.push(expected);
        let d_delta = utf8_dec.push_token(tokenizer, expected);
        if !d_delta.is_empty() {
            on_delta(&d_delta);
            emitted_text.push_str(&d_delta);
        }
        cur = child;
    }

    let accepted_drafts = accepted_nodes.len() - 1;
    let is_contiguous = accepted_nodes.iter().enumerate().all(|(idx, &n)| idx == n);
    let rolled_back = accepted_drafts < tree.len() || !is_contiguous;
    if rolled_back {
        if has_shadow_state {
            graph.rollback_state_shadow()?;
            for (idx, &node_idx) in accepted_nodes.iter().enumerate() {
                if cancel.load(Ordering::Acquire) {
                    return Err(InferError::Cancelled);
                }
                let _ = graph.forward_token(tree_tokens[node_idx], pos + idx, None)?;
            }
        } else if !is_contiguous {
            let first_div = accepted_nodes
                .iter()
                .enumerate()
                .find(|&(idx, &n)| idx != n)
                .map_or(accepted_nodes.len(), |(idx, _)| idx);
            for (idx, &node_idx) in accepted_nodes.iter().enumerate().skip(first_div) {
                if cancel.load(Ordering::Acquire) {
                    return Err(InferError::Cancelled);
                }
                let _ = graph.forward_token(tree_tokens[node_idx], pos + idx, None)?;
            }
        }
    }

    Ok(Some(TreeVerifyStepOutcome {
        accepted_drafts,
        total_nodes_committed: accepted_nodes.len(),
        next_id: preds[cur],
        hit_eos,
        rolled_back,
        verify_us,
    }))
}

pub(super) struct SpecDraftPickParams {
    pub(super) gemm_crossover: usize,
    pub(super) rem_gen: usize,
    pub(super) rem_ctx: usize,
    pub(super) can_tree_verify: bool,
    pub(super) has_predicted_tokens: bool,
}

pub(super) enum SpecDraftProposal {
    None,
    Linear(Vec<u32>),
    Tree(SuffixDraftTree),
}

pub(super) struct SpecVerifyExecArgs<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) proposal: &'a SpecDraftProposal,
    pub(super) sampled: u32,
    pub(super) pos: usize,
    pub(super) max_gen: usize,
    pub(super) has_shadow_state: bool,
    pub(super) has_sliding_window: bool,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) tokenizer: &'a HfTokenizer,
    pub(super) cancel: &'a AtomicBool,
    pub(super) stop_abort: Option<&'a AtomicBool>,
}

pub(super) struct SpecVerifyEmitState<'a> {
    pub(super) generated_ids: &'a mut Vec<u32>,
    pub(super) spec_context: &'a mut Vec<u32>,
    pub(super) kv_tokens: &'a mut Vec<u32>,
    pub(super) utf8_dec: &'a mut IncrementalUtf8Decoder,
    pub(super) emitted_text: &'a mut String,
}

pub(super) fn dispatch_metal_spec_verify_step<F>(
    args: SpecVerifyExecArgs<'_>,
    emit: SpecVerifyEmitState<'_>,
    on_delta: &mut F,
) -> Result<(usize, Option<TreeVerifyStepOutcome>), InferError>
where
    F: FnMut(&str),
{
    match args.proposal {
        SpecDraftProposal::Tree(tree) => Ok((
            tree.len(),
            try_verify_suffix_tree_metal(
                TreeVerifyStepArgs {
                    graph: args.graph,
                    tree,
                    sampled: args.sampled,
                    pos: args.pos,
                    max_gen: args.max_gen,
                    has_shadow_state: args.has_shadow_state,
                    has_sliding_window: args.has_sliding_window,
                    stop_tokens: args.stop_tokens,
                    tokenizer: args.tokenizer,
                    cancel: args.cancel,
                    stop_abort: args.stop_abort,
                },
                emit.generated_ids,
                emit.spec_context,
                emit.kv_tokens,
                emit.utf8_dec,
                emit.emitted_text,
                on_delta,
            )?,
        )),
        SpecDraftProposal::Linear(linear_draft) => Ok((
            linear_draft.len(),
            try_verify_linear_tokens_metal(
                LinearVerifyStepArgs {
                    graph: args.graph,
                    draft: linear_draft,
                    sampled: args.sampled,
                    pos: args.pos,
                    has_shadow_state: args.has_shadow_state,
                    stop_tokens: args.stop_tokens,
                    tokenizer: args.tokenizer,
                    cancel: args.cancel,
                    stop_abort: args.stop_abort,
                },
                emit.generated_ids,
                emit.spec_context,
                emit.kv_tokens,
                emit.utf8_dec,
                emit.emitted_text,
                on_delta,
            )?,
        )),
        SpecDraftProposal::None => Ok((0, None)),
    }
}

pub(super) fn choose_metal_spec_draft(
    spec_cfg: &SpecOffloadConfig,
    budget_ctrl: &mut SpeculativeStepBudgetController,
    speculator: Option<&PromptLookupSpeculator>,
    spec_context: &[u32],
    generated_ids: &[u32],
    forced_used: &mut bool,
    pick: SpecDraftPickParams,
) -> SpecDraftProposal {
    let budget = if pick.rem_gen >= 2 && pick.rem_ctx >= 1 {
        budget_ctrl
            .recommend_budget(
                1,
                pick.gemm_crossover.max(4),
                spec_cfg.vram_utilization_hint,
                spec_cfg.admission_paused,
                pick.rem_gen,
                pick.rem_ctx + 1,
            )
            .draft_tokens
            .min(pick.rem_gen - 1)
            .min(pick.rem_ctx)
            .min(7)
    } else {
        0
    };
    if budget == 0 {
        return SpecDraftProposal::None;
    }
    if let Some(forced) = spec_cfg.forced_draft_tokens.as_ref()
        && !*forced_used
        && !forced.is_empty()
    {
        *forced_used = true;
        return SpecDraftProposal::Linear(forced[..forced.len().min(budget)].to_vec());
    }
    if pick.has_predicted_tokens {
        let draft = propose_predicted_output_draft(
            speculator,
            spec_context,
            generated_ids,
            spec_cfg.predicted_tokens.as_deref(),
            budget,
        );
        return if draft.is_empty() {
            SpecDraftProposal::None
        } else {
            SpecDraftProposal::Linear(draft)
        };
    }
    let Some(spec) = speculator else {
        return SpecDraftProposal::None;
    };
    let tree = spec.propose_suffix_tree(spec_context, budget);
    if pick.can_tree_verify
        && tree.is_multi_branch()
        && tree.len() < prism_hal::metal_graph::PRISM_MAX_TREE_VERIFY_TOKENS
    {
        return SpecDraftProposal::Tree(tree);
    }
    let linear = if tree.is_multi_branch() {
        primary_linear_draft(&tree)
    } else {
        tree.tokens
    };
    if linear.is_empty() {
        SpecDraftProposal::None
    } else {
        SpecDraftProposal::Linear(linear)
    }
}

fn primary_linear_draft(tree: &SuffixDraftTree) -> Vec<u32> {
    let mut out = Vec::with_capacity(tree.tokens.len());
    for (idx, &tok) in tree.tokens.iter().enumerate() {
        let expected_parent = if idx == 0 { -1 } else { (idx - 1) as i32 };
        if tree.parent_indices.get(idx).copied() != Some(expected_parent) {
            break;
        }
        out.push(tok);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_verify_node_count_rejects_above_64() {
        assert!(matches!(validate_tree_verify_node_count(0), Ok(1)));
        assert!(matches!(validate_tree_verify_node_count(63), Ok(64)));
        let err = validate_tree_verify_node_count(64);
        assert!(matches!(err, Err(InferError::InvalidRequest(_))));
        let err_max = validate_tree_verify_node_count(usize::MAX);
        assert!(matches!(err_max, Err(InferError::InvalidRequest(_))));
    }
}
