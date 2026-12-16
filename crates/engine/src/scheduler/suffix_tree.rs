//! SuffixDecoding frequency-ranked & compact 2-branch speculative tree drafter.

/// Maximum number of nodes in a compact SuffixDecoding speculative draft tree.
pub const MAX_SUFFIX_TREE_NODES: usize = 8;

/// Compact speculative draft tree emitted by SuffixDecoding frequency-ranked lookup.
///
/// `tokens[0]` is the root draft token (`parent_indices[0] == -1`) and every subsequent
/// node `i > 0` satisfies `0 <= parent_indices[i] < i as i32`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SuffixDraftTree {
    pub tokens: Vec<u32>,
    pub parent_indices: Vec<i32>,
}

impl SuffixDraftTree {
    /// Returns the number of draft nodes in this tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` when the tree contains no draft tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Returns `true` when the tree contains a root and at least two divergent branches.
    #[must_use]
    pub fn is_multi_branch(&self) -> bool {
        self.tokens.len() >= 3
            && self.parent_indices.len() == self.tokens.len()
            && self.parent_indices[0] == -1
            && self
                .parent_indices
                .iter()
                .enumerate()
                .skip(1)
                .any(|(i, &p)| p >= 0 && (p as usize) < i && (p as usize) != i - 1)
    }
}

struct SuffixTrieNode {
    token: u32,
    freq: usize,
    last_start: usize,
    children: Vec<usize>,
}

fn build_longest_suffix_trie(
    context: &[u32],
    min_ngram: usize,
    max_ngram: usize,
    horizon: usize,
) -> Option<Vec<SuffixTrieNode>> {
    let top_n = max_ngram.min(context.len() - 1);
    for n in (min_ngram..=top_n).rev() {
        let needle = &context[context.len() - n..];
        let mut nodes: Vec<SuffixTrieNode> = Vec::new();
        for start in 0..(context.len() - n) {
            if &context[start..start + n] != needle {
                continue;
            }
            if nodes.is_empty() {
                nodes.push(SuffixTrieNode {
                    token: 0,
                    freq: 0,
                    last_start: 0,
                    children: Vec::new(),
                });
            }
            nodes[0].freq += 1;
            nodes[0].last_start = nodes[0].last_start.max(start);
            let tail_start = start + n;
            let tail_end = (tail_start + horizon).min(context.len());
            let mut cur = 0usize;
            for &tok in &context[tail_start..tail_end] {
                let child_idx = if let Some(&existing) =
                    nodes[cur].children.iter().find(|&&c| nodes[c].token == tok)
                {
                    existing
                } else {
                    let idx = nodes.len();
                    nodes.push(SuffixTrieNode {
                        token: tok,
                        freq: 0,
                        last_start: 0,
                        children: Vec::new(),
                    });
                    nodes[cur].children.push(idx);
                    idx
                };
                nodes[child_idx].freq += 1;
                nodes[child_idx].last_start = nodes[child_idx].last_start.max(start);
                cur = child_idx;
            }
        }
        if !nodes.is_empty() {
            for i in 0..nodes.len() {
                let mut children = std::mem::take(&mut nodes[i].children);
                children.sort_by(|&a, &b| {
                    (nodes[b].freq, nodes[b].last_start)
                        .cmp(&(nodes[a].freq, nodes[a].last_start))
                });
                nodes[i].children = children;
            }
            return Some(nodes);
        }
    }
    None
}

pub(super) fn propose_suffix_draft_impl(
    context: &[u32],
    min_ngram: usize,
    max_ngram: usize,
    max_draft: usize,
) -> Vec<u32> {
    if max_draft == 0 || context.len() <= min_ngram {
        return Vec::new();
    }
    let Some(trie) = build_longest_suffix_trie(context, min_ngram, max_ngram, max_draft) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(max_draft);
    let mut cur = 0usize;
    while out.len() < max_draft {
        let Some(&best) = trie[cur].children.first() else {
            break;
        };
        out.push(trie[best].token);
        cur = best;
    }
    out
}

pub(super) fn propose_suffix_tree_impl(
    context: &[u32],
    min_ngram: usize,
    max_ngram: usize,
    max_tokens: usize,
) -> SuffixDraftTree {
    let cap = max_tokens.min(MAX_SUFFIX_TREE_NODES);
    if cap == 0 || context.len() <= min_ngram {
        return SuffixDraftTree::default();
    }
    let Some(trie) = build_longest_suffix_trie(context, min_ngram, max_ngram, cap) else {
        return SuffixDraftTree::default();
    };

    let mut primary = Vec::with_capacity(cap);
    let mut cur = 0usize;
    while primary.len() < cap {
        let Some(&best) = trie[cur].children.first() else {
            break;
        };
        primary.push(best);
        cur = best;
    }
    if primary.is_empty() {
        return SuffixDraftTree::default();
    }

    let mut best_split: Option<(usize, usize)> = None;
    if cap >= 3 && primary.len() >= 2 {
        for (depth, &p_node) in primary.iter().enumerate().take(primary.len() - 1) {
            let Some(&alt) = trie[p_node].children.get(1) else {
                continue;
            };
            if trie[alt].freq.saturating_mul(4) < trie[p_node].freq {
                continue;
            }
            let prefix_len = depth + 1;
            if cap.saturating_sub(prefix_len) < 2 {
                continue;
            }
            let replace = match best_split {
                None => true,
                Some((_, prev_alt)) => {
                    (trie[alt].freq, trie[alt].last_start)
                        > (trie[prev_alt].freq, trie[prev_alt].last_start)
                }
            };
            if replace {
                best_split = Some((depth, alt));
            }
        }
    }

    if let Some((depth, alt_start)) = best_split {
        let prefix_len = depth + 1;
        let rem = cap - prefix_len;
        let mut alt_chain = vec![alt_start];
        let mut a_cur = alt_start;
        while alt_chain.len() < rem {
            let Some(&next_a) = trie[a_cur].children.first() else {
                break;
            };
            alt_chain.push(next_a);
            a_cur = next_a;
        }
        let primary_tail = &primary[depth + 1..];
        let mut b2_take = (rem / 2).min(alt_chain.len()).max(1);
        let b1_take = (rem - b2_take).min(primary_tail.len()).max(1);
        b2_take = b2_take.max((rem - b1_take).min(alt_chain.len()));

        let total = prefix_len + b1_take + b2_take;
        let mut tokens = Vec::with_capacity(total);
        let mut parent_indices = Vec::with_capacity(total);
        for (i, &node_idx) in primary[..prefix_len].iter().enumerate() {
            tokens.push(trie[node_idx].token);
            parent_indices.push(if i == 0 { -1 } else { (i - 1) as i32 });
        }
        for (j, &node_idx) in primary_tail[..b1_take].iter().enumerate() {
            let parent = if j == 0 { depth } else { tokens.len() - 1 };
            tokens.push(trie[node_idx].token);
            parent_indices.push(parent as i32);
        }
        for (j, &node_idx) in alt_chain[..b2_take].iter().enumerate() {
            let parent = if j == 0 { depth } else { tokens.len() - 1 };
            tokens.push(trie[node_idx].token);
            parent_indices.push(parent as i32);
        }
        return SuffixDraftTree {
            tokens,
            parent_indices,
        };
    }

    let tokens = primary.iter().map(|&idx| trie[idx].token).collect();
    let parent_indices = (0..primary.len())
        .map(|i| if i == 0 { -1 } else { (i - 1) as i32 })
        .collect();
    SuffixDraftTree {
        tokens,
        parent_indices,
    }
}
