//! Speculative tree verification helper for `MetalCausalGraph::verify_tree_tokens`.

use std::time::Instant;

use prism_hal::metal_graph::MetalCausalGraph;

use crate::error::InferError;
use crate::runtime::tokenizer::{HfTokenizer, IncrementalUtf8Decoder};
use crate::scheduler::SuffixDraftTree;

use super::StopTokenSet;

pub(super) struct TreeVerifyStepArgs<'a> {
    pub(super) graph: &'a MetalCausalGraph,
    pub(super) tree: &'a SuffixDraftTree,
    pub(super) sampled: u32,
    pub(super) pos: usize,
    pub(super) max_gen: usize,
    pub(super) has_gdn: bool,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) tokenizer: &'a HfTokenizer,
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
    pub(super) has_gdn: bool,
    pub(super) stop_tokens: &'a StopTokenSet<'a>,
    pub(super) tokenizer: &'a HfTokenizer,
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
        has_gdn,
        stop_tokens,
        tokenizer,
    } = args;
    if draft.is_empty() {
        return Ok(None);
    }
    let mut verify_in = Vec::with_capacity(1 + draft.len());
    verify_in.push(sampled);
    verify_in.extend_from_slice(draft);
    if has_gdn {
        graph.capture_state_shadow()?;
    }
    let t_ver = Instant::now();
    let Ok(preds) = graph.verify_tokens(&verify_in, pos) else {
        if has_gdn {
            let _ = graph.rollback_state_shadow();
        }
        return Ok(None);
    };
    let verify_us = t_ver.elapsed().as_micros() as u64;
    kv_tokens.push(sampled);
    let mut accepted = 0usize;
    let mut hit_eos = false;
    for (k, &d_tok) in draft.iter().enumerate() {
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
    if rolled_back && has_gdn {
        graph.rollback_state_shadow()?;
        for (idx, &tok) in verify_in[..1 + accepted].iter().enumerate() {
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
        has_gdn,
        stop_tokens,
        tokenizer,
    } = args;
    let total_nodes = 1 + tree.len();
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

    if has_gdn {
        graph.capture_state_shadow()?;
    }
    let t_ver = Instant::now();
    let Ok(preds) = graph.verify_tree_tokens(&tree_tokens, &positions, &tree_masks, pos, None)
    else {
        if has_gdn {
            let _ = graph.rollback_state_shadow();
        }
        return Ok(None);
    };
    let verify_us = t_ver.elapsed().as_micros() as u64;

    kv_tokens.push(sampled);
    let mut accepted_nodes = vec![0usize];
    let mut hit_eos = false;
    let mut cur = 0usize;
    while generated_ids.len() < max_gen {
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
        if has_gdn {
            graph.rollback_state_shadow()?;
            for (idx, &node_idx) in accepted_nodes.iter().enumerate() {
                let _ = graph.forward_token(tree_tokens[node_idx], pos + idx, None)?;
            }
        } else if !is_contiguous {
            let first_div = accepted_nodes
                .iter()
                .enumerate()
                .find(|&(idx, &n)| idx != n)
                .map_or(accepted_nodes.len(), |(idx, _)| idx);
            for (idx, &node_idx) in accepted_nodes.iter().enumerate().skip(first_div) {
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
