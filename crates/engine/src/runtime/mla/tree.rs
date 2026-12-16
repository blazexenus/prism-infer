//! EAGLE-3 speculative tree verification mask aligned with HAL mask modes and 3D positions.

use prism_hal::{HalDevice, HalPosition3D, HalVerifyMaskMode};

use crate::error::InferError;

/// Outcome of verifying an EAGLE-3 speculative draft tree against target predictions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    pub accepted_nodes: Vec<usize>,
    pub committed_tokens: Vec<u32>,
}

/// EAGLE-3 tree verification mask builder aligned with `HalVerifyMaskMode` and `HalPosition3D`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyMask {
    parents: Vec<Option<usize>>,
    depths: Vec<usize>,
    binary_mask: Vec<u8>,
    mode: HalVerifyMaskMode,
}

impl TreeVerifyMask {
    /// Builds a tree verification mask from topologically sorted `parents` (`parents[0] == None`).
    pub fn from_parents(parents: &[Option<usize>]) -> Result<Self, InferError> {
        let len = parents.len();
        if len == 0 || parents[0].is_some() {
            return Err(InferError::InvalidRequest(
                "TreeVerifyMask requires non-empty parents with root parent None".to_owned(),
            ));
        }
        let mut depths = vec![0usize; len];
        let mut is_linear_chain = true;

        for (idx, parent) in parents.iter().enumerate().skip(1) {
            let p = parent.ok_or_else(|| {
                InferError::InvalidRequest(format!("TreeVerifyMask node {idx} missing parent"))
            })?;
            if p >= idx {
                return Err(InferError::InvalidRequest(format!(
                    "TreeVerifyMask node {idx} parent {p} violates topological order"
                )));
            }
            if p != idx - 1 {
                is_linear_chain = false;
            }
            depths[idx] = depths[p] + 1;
        }

        let mut binary_mask = vec![0u8; len * len];
        for i in 0..len {
            let mut cur = Some(i);
            while let Some(anc) = cur {
                binary_mask[i * len + anc] = 1;
                cur = parents[anc];
            }
        }

        let mode = if len == 1 {
            HalVerifyMaskMode::None
        } else if is_linear_chain {
            HalVerifyMaskMode::Causal
        } else {
            HalVerifyMaskMode::TreeMask
        };

        Ok(Self {
            parents: parents.to_vec(),
            depths,
            binary_mask,
            mode,
        })
    }

    pub const fn mode(&self) -> HalVerifyMaskMode {
        self.mode
    }

    pub fn tree_len(&self) -> usize {
        self.parents.len()
    }

    pub fn depths(&self) -> &[usize] {
        &self.depths
    }

    pub fn binary_mask(&self) -> &[u8] {
        &self.binary_mask
    }

    pub fn is_ancestor(&self, query_node: usize, key_node: usize) -> bool {
        let len = self.parents.len();
        query_node < len && key_node < len && self.binary_mask[query_node * len + key_node] == 1
    }

    /// Converts the `[tree_len, tree_len]` mask into additive attention bias (`0.0` or `-inf`).
    pub fn additive_mask(&self) -> Vec<f32> {
        self.binary_mask
            .iter()
            .map(|&allow| if allow == 1 { 0.0 } else { f32::NEG_INFINITY })
            .collect()
    }

    /// Builds the `[tree_len, prefix_len + tree_len]` verification mask against committed KV.
    pub fn full_verify_mask(&self, prefix_len: usize) -> Vec<f32> {
        let len = self.parents.len();
        let cols = prefix_len + len;
        let mut out = vec![0.0_f32; len * cols];
        for i in 0..len {
            for j in 0..len {
                if self.binary_mask[i * len + j] == 0 {
                    out[i * cols + prefix_len + j] = f32::NEG_INFINITY;
                }
            }
        }
        out
    }

    /// Generates `[3, tree_len]` `HalPosition3D` coordinates offset from `base_pos`.
    pub fn position_ids_3d(&self, base_pos: i32) -> Result<HalPosition3D, InferError> {
        let positions: Vec<i32> = self
            .depths
            .iter()
            .map(|&d| {
                i32::try_from(d)
                    .ok()
                    .and_then(|di| base_pos.checked_add(di))
                    .ok_or_else(|| InferError::InvalidRequest("tree position overflow".to_owned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(HalPosition3D::from_text(&positions)?)
    }

    /// Queries the HAL backend to confirm support for this mask's `HalVerifyMaskMode`.
    pub fn is_supported_by_hal(&self, device: &HalDevice) -> bool {
        device.verify_tree_mask_support(self.mode)
    }

    /// Walks the longest accepted path from root `0` where child `draft_tokens[c] == target_next_tokens[cur]`.
    pub fn verify_against_target(
        &self,
        draft_tokens: &[u32],
        target_next_tokens: &[u32],
    ) -> Result<TreeVerifyOutcome, InferError> {
        let len = self.parents.len();
        if draft_tokens.len() != len || target_next_tokens.len() != len {
            return Err(InferError::InvalidRequest(
                "TreeVerifyMask token slice length mismatch".to_owned(),
            ));
        }
        let mut accepted_nodes = vec![0usize];
        let mut committed_tokens = Vec::new();
        let mut cur = 0usize;
        loop {
            let expected = target_next_tokens[cur];
            committed_tokens.push(expected);
            let next_child = (cur + 1..len)
                .find(|&child| self.parents[child] == Some(cur) && draft_tokens[child] == expected);
            match next_child {
                Some(child) => {
                    accepted_nodes.push(child);
                    cur = child;
                }
                None => break,
            }
        }
        Ok(TreeVerifyOutcome {
            accepted_nodes,
            committed_tokens,
        })
    }
}
